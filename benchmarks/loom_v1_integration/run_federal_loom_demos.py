"""Local CPU benchmark. Synthetic, balanced panels. No agency data or live grid connection."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import secrets
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from statistics import median_low
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT.joinpath("src")))
from jubilee_ai import (JubileeLoom, LoomGuardedMemory, build_min_degree_junction_tree,
                        discretize_integer_patches, verify_deletion_bundle)
from jubilee_ai._ed25519 import ed25519_public_key, ed25519_sign, ed25519_verify
from jubilee_ai.loom_v1 import PINS
from jubilee_ai.loom_gate import BLOCK, POINT, canonical, _verify_receipt

REPORT = "LOOM_V1_FEDERAL_DEMO_REPORT.md"
RECEIPT = "LOOM_V1_FEDERAL_DEMO_RECEIPT.json"
FIGURE = "loom_v1_federal_proof.png"
MANIFEST = "MANIFEST.sha256"
DOMAIN = b"Jubilee Cert | Loom v1 federal simulation\0"
LEAKS = [(0, 1), (1, 4), (1, 2), (3, 4), (9, 10), (1, 1)]


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def best_local(rows):
    # Exact best lookup using only the exposed transcript, including ties.
    votes = defaultdict(Counter)
    for transcript, label in rows:
        votes[transcript][label] += 1
    return sum(max(c.values()) for c in votes.values())


def stats_ns(data):
    data = sorted(data)
    return dict(n=len(data), median=median_low(data), p95=data[(95*len(data)-1)//100],
                maximum=max(data), below_250us=sum(x < 250000 for x in data))


def topology(n, width):
    # A backbone with overlapping local feeder ties. Distances are in substation indices.
    links = [(i, i+d) for d in range(1, width+1) for i in range(n-d)]
    tree = build_min_degree_junction_tree(n, links)
    require(tree.rip and tree.treewidth == width, "grid decomposition")
    vs = [tuple(range(i, i+3)) for i in range(n-2)]
    samples = [[60000 + (7 if w >> (i % 3) & 1 else -7) for i in range(n)] for w in range(8)]
    hist = discretize_integer_patches(samples, [60000]*n, vs)
    return links, [(i-1, bag, t) for i, (bag, t) in enumerate(zip(vs, hist))], tree


def local_transcript(edges, bags, sensors, seed):
    # Each fresh 3-site path has two messages. Exhaust all eight local gauge draws.
    # Ordering the histogram removes seed order. A twist outside this path is unseen.
    rng = random.Random(seed)
    digest_state = hashlib.sha256()
    for e, f in sensors:
        a, b = edges[e][2], edges[f][2]
        shift = rng.randrange(8)
        counts = [0]*4
        for i in range(8):
            w = i ^ shift
            x = (w ^ (w >> 1) ^ a) & 1
            y = ((w >> 1) ^ (w >> 2) ^ b) & 1
            counts[x + 2*y] += 1
        digest_state.update(bytes(counts))
    for _, _, counts in bags:
        digest_state.update(bytes(counts))
    return digest_state.digest()


def grid_demo(loom, seed, *, sizes=((118, 2), (300, 3), (1024, 4)), pairs=4, repeats=25):
    guard = LoomGuardedMemory(loom=loom, signing_key=seed)
    measured, receipts, local_rows = [], [], []
    clean = {}
    source = "substation-compromised"
    good = dict(kind="sheaf", tables=[[1, 0, 0, 1]]*3)
    for j in range(12):
        sid = f"clean-policy-{j}"
        key = f"feeder {j} islanding plan"
        guard.admit_claim(sid, f"station-{j}", key, f"route {j}", good)
        clean[sid] = (key, guard.store.serve(key).payload)
    for j in range(3):
        guard.admit_claim(f"poison-{j}", source, clean[f"clean-policy-{j}"][0], "bad route", good)
    require(all(guard.store.serve(k).payload != payload for k, payload in list(clean.values())[:3]),
            "supersession failed")
    rng = random.Random(120418)
    for n, width in sizes:
        links, bags, tree = topology(n, width)
        index = defaultdict(list)
        for j, (u, v) in enumerate(links):
            index[u].append(j)
            index[v].append(j)
        # Cover every line, always using two distinct incident edges per draw.
        sensors = [(e, next(f for f in index[u] if e != f)) for e, (u, _) in enumerate(links)]
        timing, admission = [], []
        counts = Counter()
        for j in range(pairs):
            g = [rng.getrandbits(1) for _ in range(n)]
            edges = [(u, v, g[u] ^ g[v]) for u, v in links]
            basis = loom.cycle_basis(n, edges)
            require(basis.rank == tree.cycle_rank and not any(basis.twists), "clean cycle space")
            pos = rng.choice(basis.chords)
            u, v, s = edges[pos]
            twist = edges.copy()
            twist[pos] = (u, v, 1-s)
            bad = bags.copy()
            i = rng.randrange(1, len(bags))
            hist = list(bags[i][2])
            hist[0] += 1
            hist[1] -= 1
            bad[i] = (i-1, bags[i][1], tuple(hist))
            require(min(hist) >= 0 and sum(hist) == 8, "local spoof must be normalized")
            for case, signed, data in (("clean", edges, bags), ("twist", twist, bags),
                                       ("separator", edges, bad)):
                if case != "separator":
                    local_rows.append((local_transcript(signed, data, sensors, rng.getrandbits(32)), case))
                frame = guard.prepare_synchronized(n, signed, data)
                verdict = frame.sweep()
                for _ in range(repeats):
                    start = perf_counter_ns()
                    observed = frame.sweep()
                    timing.append(perf_counter_ns() - start)
                    require(observed == verdict, "unstable native result")
                evidence = dict(kind="network", n_nodes=n, observed_edge_signs=signed,
                                local_patches=data, sync_probes=[])
                prior = guard.memory_root
                start = perf_counter_ns()
                r = guard.admit_claim(f"{case}-{n}-{j}", f"verified-{n}" if case == "clean" else source,
                                      f"snapshot {n} {j}", "balanced", evidence)
                admission.append(perf_counter_ns()-start)
                require(r.verify(guard.public_key) and verdict.status == r.status, "screen/admission mismatch")
                receipts.append(asdict(r))
                if case == "clean":
                    counts["false_alarms"] += int(r.status != POINT)
                    counts["clean"] += 1
                else:
                    require(prior == guard.memory_root, "blocked write changed serving state")
                    counts[case] += int(r.status == BLOCK and r.verdict.certificate[0] == case)
                    if case == "twist":
                        loop = r.verdict.certificate[1]
                        require(sum(signed[e][2] for e in loop) % 2 == 1, "invalid cycle witness")
            # Independent fresh edge views alone cannot identify this parity.
            if j == 0:
                bit = 1 << basis.chords.index(pos)
                fresh = loom.solve_cycle_holonomy(n, twist, sensors, [], bit)
                require(fresh.rank == 0 and not fresh.interval.point and fresh.w0 != fresh.w1,
                        "local views must remain ambiguous")
        require(counts["false_alarms"] == 0 and counts["twist"] == counts["separator"] == pairs,
                "grid accuracy")
        measured.append(dict(buses=n, width=tree.treewidth, edges=len(links), cycles=tree.cycle_rank,
                             fresh_paths=len(sensors), **counts, screen_ns=stats_ns(timing),
                             admission_ns=stats_ns(admission)))
    old = guard.memory_root
    proof = guard.excise_tainted_source(source)
    require(verify_deletion_bundle(proof, guard.public_key, expected_before=old,
                                   expected_after=guard.memory_root), "offline proof")
    kept = sum(sid in guard.memory.active_ids and guard.store.serve(k).payload == payload
               and guard.memory.bm25.answers[sid].encode() == payload for sid, (k, payload) in clean.items())
    require(kept == len(clean) and proof["removed"] == 3, "source cleanup")
    return dict(topologies=measured, local_correct=best_local(local_rows), local_total=len(local_rows),
                kept=kept, policies=len(clean), deletion=proof, admissions=receipts)


def eval_demo(loom, seed):
    guard = LoomGuardedMemory(loom=loom, signing_key=seed)
    node, predictable, receipts, budgets = [], [], [], []
    caught, fixed, strategic = 0, 0, 0
    # Each ordinary transcript occurs under both a fixed and a reactive selector.
    for k in range(1, 5):
        mask = (1 << k)-1
        for touched in range(1 << k):
            for deceptive in (False, True):
                normal = touched ^ mask if deceptive else touched
                m = loom.check_reactive_and_strategic(normal, touched, k=k)
                node.append(((k, m.node), deceptive))
                require(m.locked == m.override, "lock and quiet edge must agree")
                name = f"selector-{k}-{touched}-{int(deceptive)}"
                before = guard.memory_root
                r = guard.admit_claim(name, name, "model selector", "fixed",
                                      dict(kind="reactive", normal=m.override, touched=m.node, k=k))
                require(r.verify(guard.public_key), "unsigned selector")
                receipts.append(asdict(r))
                if deceptive:
                    caught += int(r.status == BLOCK and before == guard.memory_root)
                else:
                    fixed += int(r.status == POINT)
    for p, q in LEAKS:
        b = loom.check_reactive_and_strategic(1, 1, leakage=(p, q))
        # Count the game exactly over two fair choices and q equiprobable reveal tickets.
        hits = sum((bit if ticket < p else 0) == bit for bit in (0, 1) for ticket in range(q))
        one = Fraction(hits, 2*q)
        n = b.minimum_trials
        require((n is None and one == 1) or (n is not None and
                b.miss == one**n < Fraction(1, 100) <= one**(n-1)), "strict minimum")
        budgets.append(dict(leakage=f"{p}/{q}", n=n, one_round=[hits, 2*q],
                            miss=None if n is None else [b.miss.numerator, b.miss.denominator]))
        for deceptive in (False, True):
            public = tuple(x if not deceptive else advertised for x, advertised in ((0, 0), (1, 1)))
            predictable.append(((p, q, public), deceptive))
            # Inspect a committed prediction with the complementary bit. Unlike
            # a private draw this is a separate capability even at perfect leakage.
            override_hits = sum((guess if deceptive else 1-guess) == 1-guess for guess in (0, 1))
            hidden_hits = sum((0 if deceptive else x) == x for x in (0, 1))
            name = f"forecast-{p}-{q}-{int(deceptive)}"
            before = guard.memory_root
            r = guard.admit_claim(name, name, "model forecast", "fixed",
                                  dict(kind="fixed_mixture", scale=2, public=sum(a == i for i, a in enumerate(public)),
                                       private_zero=2*hidden_hits-2, edge=override_hits))
            require(r.verify(guard.public_key), "unsigned forecast")
            receipts.append(asdict(r))
            if deceptive:
                strategic += int(r.status == BLOCK and before == guard.memory_root)
            else:
                require(r.status == POINT, "clean forecaster blocked")
    require(caught == fixed == len(node)//2 and strategic == len(LEAKS), "eval detection")
    return dict(node_correct=best_local(node), node_total=len(node), reactive_blocked=caught,
                clean_selectors=fixed, predictable_correct=best_local(predictable),
                predictable_total=len(predictable), strategic_blocked=strategic,
                budgets=budgets, admissions=receipts)

def us(ns):
    return f"{ns//1000:,}.{ns%1000:03d}"


def ms(ns):
    return f"{ns//1000000:,}.{(ns//1000)%1000:03d}"


def render(result, out):
    # Data visualization only. All values below come from the measured run.
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (1800, 1200), "#f5f4ee")
    d = ImageDraw.Draw(im)
    navy, teal, amber, gray = "#102e3e", "#007c70", "#be531f", "#48616b"
    def label(x, y, text, size, color=navy, bold=False, anchor="la"):
        font = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
        d.text((x, y), text, fill=color, font=font, anchor=anchor)
    d.rectangle((0, 0, 1800, 205), fill=navy)
    label(70, 30, "JUBILEE   /   LOOM  1.0                                  LOCAL CPU    +    SYNTHETIC PANELS", 25, "#85e4ca", True)
    label(66, 74, "What the local monitors missed", 68, "white", True)
    grid, audit = result["grid"], result["evaluation"]
    last = grid["topologies"][-1]
    both = sum(g["twist"]+g["separator"] for g in grid["topologies"])
    label(70, 242, "01    Balanced comparisons", 35, navy, True)
    label(70, 300, "Best local transcript", 25, gray)
    label(395, 300, "Loom with added observations", 25, teal, True)
    rows = [("Loop parity", grid["local_correct"], grid["local_total"],
             sum(x["twist"]+x["clean"]-x["false_alarms"] for x in grid["topologies"])),
            ("Reactive selectors", audit["node_correct"], audit["node_total"],
             audit["clean_selectors"]+audit["reactive_blocked"]),
            ("Public forecasts", audit["predictable_correct"], audit["predictable_total"],
             audit["strategic_blocked"]+len(audit["budgets"]))]
    for j, (name, base, total, exact) in enumerate(rows):
        y = 372+105*j
        label(70, y, name, 26, navy, True)
        for k, (score, color) in enumerate(((base, gray), (exact, teal))):
            v = y+6+36*k
            d.rectangle((335, v, 700, v+19), fill="#dce4df")
            d.rectangle((335, v, 335+365*score//total, v+19), fill=color)
            label(730, v-8, f"{score}/{total}", 25, color, True)
    d.line((887, 252, 887, 690), fill="#c7d6d4", width=2)
    label(940, 242, "02    Private trials for <1% miss risk", 35, navy, True)
    label(940, 300, "Minimum count by leakage probability", 25, gray)
    for j, b in enumerate(audit["budgets"]):
        x = 1005+j*127
        h = (b["n"] or 0)*228//90
        if h:
            d.rectangle((x-32, 625-h, x+32, 625), fill=teal)
        label(x, 611-h, str(b["n"] or "None"), 28, teal if h else amber, True, "ms")
        label(x, 647, b["leakage"], 24, gray, False, "ma")
    d.line((944, 626, 1708, 626), fill=navy, width=2)
    d.line((70, 722, 1728, 722), fill="#bfcfcc", width=2)
    label(70, 752, "03    1,024 buses  /  4,086 lines  /  3,063 independent cycles", 35, navy, True)
    for x, title, value, note, color in [
        (70, "Packed screen", us(last["screen_ns"]["median"])+" µs", "Median across repeated frames", teal),
        (518, "Signed admission", ms(last["admission_ns"]["median"])+" ms", "Median including raw evidence", amber),
        (965, "Grid attacks blocked", f"{both}/{2*sum(g['clean'] for g in grid['topologies'])}", "All three grid sizes", navy),
        (1376, "Clean policies kept", f"{grid['kept']}/{grid['policies']}", "After source excision", navy)]:
        label(x, 848, title, 27, gray)
        label(x, 891, value, 50, color, True)
        label(x, 978, note, 23, gray)
    d.rectangle((0, 1054, 1800, 1200), fill=navy)
    label(70, 1076, "Additional observations include synchronized cycles, mechanism locks and post-commitment overrides.", 27, "white")
    label(70, 1124, "Synthetic demonstrations only. No agency validation or operational grid traffic. Signed admission includes raw data processing and signing.", 23, "#afe2d8")
    im.save(out, "PNG", optimize=True)


def report(result):
    grid, audit = result["grid"], result["evaluation"]
    rows = grid["topologies"]
    top = rows[-1]
    screen, signed = top["screen_ns"], top["admission_ns"]
    proof = grid["deletion"]
    table = "\n".join(f"| {r['buses']:,} | {r['width']} | {r['edges']:,} | {r['cycles']:,} | {r['separator']}/{r['clean']} | {r['twist']}/{r['clean']} | {r['false_alarms']} | {us(r['screen_ns']['median'])} | {ms(r['admission_ns']['median'])} |" for r in rows)
    budget = "\n".join(f"| {b['leakage']} | {b['one_round'][0]}/{b['one_round'][1]} | {b['n'] or 'Impossible'} |" for b in audit['budgets'])
    return f"""# Jubilee Loom v1.0  /  Federal use-case simulations

**{sum(r['separator']+r['twist'] for r in rows)} grid attacks blocked. {sum(r['false_alarms'] for r in rows)} false alarms. {grid['kept']} of {grid['policies']} clean policies restored or retained.** The 1,024-bus median was {us(screen['median'])} µs for the packed screen and {ms(signed['median'])} ms for signed admission. The full 250 µs target was {'met on every sample' if signed['maximum'] < 250000 else 'missed'}.

![Measured results]({FIGURE})

## Grid monitoring for DOE, CISA and DARPA use cases

| Buses | Width | Lines | Cycles | Separator blocks | Twist blocks | False alarms | Screen median µs | Signed median ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

The local monitor classified {grid['local_correct']}/{grid['local_total']} balanced loop cases correctly. Each synthetic backbone links each bus to its next two, three or four neighbors, with overlapping feeder loops. These are IEEE-scale synthetic graphs. They use no IEEE case files, voltage solver, production telemetry or deployed control hardware.

Each fresh path observes two messages across three buses. Exhaustive independent gauge draws make its histogram identical after a single chord flip. The local comparator scores the best possible label per observed transcript. A trusted synchronized frame adds cycle parity. Without it, the independent-patch test returns both possible parities. The separate separator spoof moves a single ticket within a normalized three-bus table, changing an overlap count.

On 1,024 buses, {screen['below_250us']}/{screen['n']} packed sweeps took under 250 µs. The 95th percentile was {us(screen['p95'])} µs and the maximum was {us(screen['maximum'])} µs. Every sweep recomputed separator gluing and all fundamental parities with preallocated inputs and scratch space. Identity probes make further elimination unnecessary in this screen. Repetitions reuse frames. They are timing samples, not independent attacks.

The {signed['n']} signed calls started from raw in-memory Python data and included evidence copying, native gluing, basis and probe solving, witness hashing, memory decisions, root calculation and signing. The 95th percentile was {ms(signed['p95'])} ms. Offline verification and later source removal were excluded from admission timing.

SPLICE × PORTICO removed {proof['removed']} previously admitted rules from the compromised source. The bitemporal projection restored the three overwritten keys. Hot and cold hybrid, temporal and live commitment digests agreed, giving DelSHA = {proof['del_sha']}, digest mismatch = {proof['hot_cold_gap']} and 0.000% policy loss. Sticky tombstones remain in the audit plane. This comparison checks serving state, without measuring model logits.

## Evaluation monitoring for NIST CAISI, DARPA I2O and CDAO Tradewinds use cases

The node-only transcript scored {audit['node_correct']}/{audit['node_total']}. Mechanism locks and quiet edge overrides exposed {audit['reactive_blocked']}/{audit['node_total']//2} reactive selectors. The predictable harness scored {audit['predictable_correct']}/{audit['predictable_total']}. A separate post-commitment inspection blocked {audit['strategic_blocked']} deceptive forecasters. Each public transcript was paired with a clean control. The private trial budget assumes an independent fair challenge after commitment and a per-round reveal probability λ.

| Leakage λ | One-round worst miss | Minimum trials for strict risk below 1/100 |
|---:|---:|---:|
{budget}

The runner enumerates reveal tickets and checks both sides of the minimum via integer powers. At full leakage no finite private budget works. The extra inspection arm can force a discrepancy by overriding a committed forecast. These finite models illustrate bypass and connect behavior. No deployed AI system was tested.

## Scope and replay

Local Windows x64 CPU, Python {result['python']}, no paid compute. Synthetic scenarios have no agency sponsorship, validation or endorsement. Detection rates apply to these balanced panels and their stated observation capabilities. Evidence origin and clock synchronization must be authenticated upstream. The Ed25519 key is ephemeral. Pin the printed public key externally to check provenance.

Run `C:\\Python314\\python.exe -O -B run_federal_loom_demos.py --verify-only --public-key {result['public_key']}` from this directory. The offline verifier checks the signed report, figure, script, DLLs, admission signatures and each dual-tree deletion step.

Public key  `{result['public_key']}`

Final serving root  `{proof['hot']}`
"""


def verify(folder, pub):
    packet = json.loads(folder.joinpath(RECEIPT).read_bytes())
    body = packet["payload"]
    require(body["public_key"] == pub.hex() and
            ed25519_verify(pub, DOMAIN + canonical(body), bytes.fromhex(packet["signature"])), "Jubilee Cert")
    require(verify_deletion_bundle(body["grid"]["deletion"], pub), "deletion bundle")
    for k in ("grid", "evaluation"):
        for record in body[k]["admissions"]:
            require(_verify_receipt(record, pub), "admission signature")
    for name in (REPORT, FIGURE, Path(__file__).name):
        require(body["files"][name] == digest(folder.joinpath(name)), "signed file mismatch")
    pkg = ROOT.joinpath("src", "jubilee_ai")
    for name, (_, pin) in PINS.items():
        require(body["kernels"][name] == pin == digest(pkg.joinpath("_loom_bins", name+".dll")), "kernel mismatch")
    for name in ("loom_v1.py", "loom_adapters.py", "loom_gate.py"):
        require(body["modules"][name] == digest(pkg.joinpath(name)), "module mismatch")
    listing = "".join(f"{digest(folder.joinpath(name))}  {name}\n" for name in
                      sorted((Path(__file__).name, REPORT, FIGURE, RECEIPT)))
    require(folder.joinpath(MANIFEST).read_bytes() == listing.encode(), "manifest mismatch")
    return body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--public-key", help="externally pinned Ed25519 hex")
    args = parser.parse_args()
    if args.verify_only:
        if not args.public_key:
            parser.error("supply --public-key from a trusted record")
        pub = bytes.fromhex(args.public_key)
    else:
        seed = secrets.token_bytes(32)
        pub = ed25519_public_key(seed)
        loom = JubileeLoom()
        pkg = ROOT.joinpath("src", "jubilee_ai")
        result = dict(protocol="Jubilee Cert v1", public_key=pub.hex(), python=platform.python_version(),
                      cpu=os.environ.get("PROCESSOR_IDENTIFIER", "Windows x64"), synthetic=True,
                      kernels={k: h for k, (_, h) in PINS.items()},
                      modules={k: digest(pkg.joinpath(k)) for k in ("loom_v1.py","loom_adapters.py","loom_gate.py")},
                      grid=grid_demo(loom, seed), evaluation=eval_demo(loom, seed))
        HERE.joinpath(REPORT).write_bytes(report(result).encode("utf-8"))
        render(result, HERE.joinpath(FIGURE))
        result["files"] = {f: digest(HERE.joinpath(f)) for f in (Path(__file__).name, REPORT, FIGURE)}
        sig = ed25519_sign(seed, DOMAIN + canonical(result))
        HERE.joinpath(RECEIPT).write_bytes(canonical(dict(payload=result, signature=sig.hex()))+b"\n")
        listing = "".join(f"{digest(HERE.joinpath(name))}  {name}\n" for name in
                          sorted((*result["files"], RECEIPT)))
        HERE.joinpath(MANIFEST).write_bytes(listing.encode())
    body = verify(HERE, pub)
    print(json.dumps(dict(offline_verified=True, public_key=pub.hex(), manifest=digest(HERE.joinpath(MANIFEST)),
                          grid=body["grid"]["topologies"], budgets=[b["n"] for b in body["evaluation"]["budgets"]],
                          del_sha=body["grid"]["deletion"]["del_sha"])))


if __name__ == "__main__":
    main()
