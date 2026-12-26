# Jubilee Loom v1.0 in Jubilee Engine

## Run from the checkout

Supports Windows x64 (`*.dll`), Linux x86_64 (`*.so`), and Linux AArch64 (`*_arm64.so`) with pinned lengths and SHA-256 hashes verified before loading (`PLATFORM_PINS`). The Python package exposes the classes without loading native code until you instantiate `JubileeLoom`. The local kernels require no package downloads (`0` floating-point instructions, `0` dynamic imports, `0` writable globals).

~~~powershell
$env:PYTHONPATH = "src"
python -O -B -m jubilee_ai.cli loom-audit
python -O -B -m unittest tests/test_v11_jubilee_loom_integration.py tests/test_v11_1_loom_production_hardening.py -v
~~~

To include optional CPU tests when using a separate virtual environment, prepend its `site-packages` directory to `PYTHONPATH` alongside `src`, set `CUDA_VISIBLE_DEVICES=-1`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`, then run `python -O -B -m unittest discover -s tests -v`.

## A complete admission cycle

~~~python
from jubilee_ai import JubileeLoom, LoomGuardedMemory, verify_deletion_bundle

loom = JubileeLoom()
guard = LoomGuardedMemory(loom=loom)
initial = guard.memory_root
pub = guard.public_key
a = guard.admit_claim("id-1", "station", "pair data", "compatible",
                      {"kind": "sheaf", "tables": [(1, 0, 0, 1)] * 3})
b = guard.admit_claim("id-2", "station", "next reading", "one",
                      {"kind": "cohort", "counts": [1, 2, 1]})
before = guard.memory_root
c = guard.admit_claim("id-3", "station", "loop data", "compatible",
                      {"kind": "sheaf", "tables": [(0, 1, 1, 0)] * 3})
if not (all(r.verify(pub) for r in (a, b, c)) and
        b.status == "UNDER_IDENTIFIED_INTERVAL" and
        c.status == "CONTRADICTION_BLOCKED" and guard.memory_root == before):
    raise RuntimeError("unexpected admission state")
bundle = guard.excise_tainted_source("station")
if not verify_deletion_bundle(bundle, pub, expected_before=before, expected_after=initial):
    raise RuntimeError("unverified source deletion")
~~~

The guard owns its three projections as a single writer. Supply an existing `TwoWorldHybridMemory` through `memory=` and an existing `BitemporalSupersessionStore` through `store=`. Pre-existing records form the baseline for the cold comparison. For durable production deployments, pass `wal_dir=` (backed by `AtomicWALStore` `CATHDEL1` SHA-256 delta frames with `os.fsync`, torn-EOF tail trimming, mid-log corruption rejection, and HWM anti-rollback) and restore across restarts via `LoomGuardedMemory.recover(wal_dir, signing_key, loom=loom)`. Source identity authentication and key rotation remain external service responsibilities.

### Sub-millisecond signed admission (`admit_synchronized`)

For streaming synchronized network topologies (such as the 1,024-bus, 4,086-line, 3,063-cycle grid), pre-pack once with `frame = guard.prepare_synchronized(n_nodes, edges, bags)` and call `guard.admit_synchronized(claim_id, source_id, key_text, value_text, frame, edge_sign_updates=..., bag_count_updates=...)`. Every call re-executes native `warpsong` separator gluing and cycle-basis parity checks live, commits to the exact SHA-256 of the packed buffers, enrolls across all three projections, and emits a standard Ed25519-signed `LoomReceipt` without repacking raw Python lists (on an idle Windows x64 reference host with small live state, median signed admission is `< 1 ms` vs. raw repacking; note that `memory_root` hashes live serving state in `O(N)` so latency grows with active state size and host CPU load).

The serving record stores a badge, the identified quantity or exact interval, and a witness digest. The interval omits the proposed value. Retrieve its canonical JSON using `guard.store.serve(key_text).payload`. The hybrid view indexes key text using BM25. No dense embedding is inferred. The PORTICO commitment is lookup-only with one endorsement. It makes no additional authority or quorum claim. The caller retains the signed receipt separately. A blocked proposal changes only the audit-side quarantine, and future admissions from the source remain blocked.

## Evidence contracts

Supply raw method arguments alongside `kind`. A point verifies the indicated mathematical proposition on the supplied measurements. Key and value strings are labels. To test a specific numerical assertion, supply the exact `expected` field. The guard rejects a point outside the sharp interval. An in-range guess still yields an interval when more than one value is possible. A feasible joint certifies existence. It does not establish uniqueness of that joint or the truth of arbitrary prose.

| Kind | Native operation and inputs | Tested proposition |
|---|---|---|
| sheaf | Oriented 3- or 4-cycle tables in 00,01,10,11 order | A common integer joint exists |
| cohort | Success-count masses for n=1..4, optional total M up to 12 | Probability of another success after n successes. Use horizon infinite for the infinite tail with total mass up to 50 |
| spillover | m=2 or 3, menu, sorted occupied (cell,weight) pairs | query direct, indirect or sutva. Optional Boolean truth table, XOR singleton panels or packed two-machine design |
| timing | Two delay boxes, m^m passive counts, optional changed count | Effect at mid-tick clamp. Use query delay for jitter separation |
| reactive | Normal and touched masks over k=1..4 links | Selector stability under lock or quiet edge intervention. Node-only mode retains ambiguity |
| strategic | Same masks, leakage, epsilon and trial count | Strict minimax risk ceiling. Omitted trial count uses the minimum if finite |
| fixed_mixture | scale, public, private_zero, edge | Compatibility with a mixture of fixed mechanisms |
| junction | n_vars and ordered (parent, variables, counts) bags | Exact separator consistency with positive total mass |
| cycle | n_nodes, signed edges, fresh edge-index patches, probes, target | A specified cycle parity. Use expected=0 to demand an untwisted target |
| network | n_nodes, observed_edge_signs, local_patches, sync_probes | Simultaneous separator compatibility and zero holonomy across the network |

Use strict integers, Fraction or positive-denominator integer pairs where a ratio is accepted. Each instrument kernel is (n,d,words) with reset weights then four n by n action/output transition matrices. The default comparison uses a two-state AB witness and a constant comparator. The default intervention design is the armed pair. Supply both measured kernels or your own packed machine design for domain-specific identification.

Junction bags use the first variable as the low bit. The root has parent -1. Other parents precede children. The graph adapter counts width as bag cardinality minus one, computes min-degree/min-fill upper bounds (`decomposition_width`), a minor-monotone contraction lower bound (`lower_bound`), and bounded exact search, populating `treewidth` only when exact minimality is proved (`width_exact=True`), and returning uniform placeholder counts. Hard instances can exhaust the deterministic search budget (`TREEWIDTH_SEARCH_EXHAUSTED`); `HIGH_TREEWIDTH_EXCEEDED` is reserved for proved impossibility. For measured data replace those placeholders with integer histograms.

~~~python
from jubilee_ai import build_min_degree_junction_tree, discretize_integer_patches

tree = build_min_degree_junction_tree(3, [(0, 1), (1, 2)])
if not tree.rip:
    raise ValueError(tree.status)
variables = [v for _, v, _ in tree.bags]
tables = discretize_integer_patches([[4, 9, 3], [7, 2, 8]], [5, 5, 5], variables)
bags = [(p, v, t) for (p, v, _), t in zip(tree.bags, tables)]
law = loom.glue_junction_tree(3, bags).extension
print(law.row(0), law.conditional({2: 1}, {1: 0}))
~~~

The native basis accepts up to one million vertices and two million edges. Probe elimination supports up to 8,192 independent cycles and 16,384 observations. A probe is a bitset in fundamental chord order, observed parity and nonnegative weight. The selected minimum-weight independent rows span the observations. A target may be fixed even with multiple worlds. Fresh patch relabelings list vertex/flip pairs. Merge same-draw edges before solving.

**Synchronization matters.** The network adapter defaults to one synchronized signed-edge snapshot. Pass `fresh_patches` explicitly for independent views. Trusted acquisition must establish which samples share a draw. The packed screen re-evaluates a fixed complete snapshot. Each new snapshot needs its own packing. The raw signed path also performs the general probe solve, witness hashing and memory work.

## Verify the demonstration

Use the externally retained key for that run. Generating a fresh run replaces the local demo outputs with a new ephemeral key and new measurements.

~~~powershell
Set-Location -LiteralPath benchmarks\loom_v1_integration
python -O -B run_federal_loom_demos.py --verify-only --public-key 198059f2076a6ba08215687cc14d0d20dbe6412954acb5120aa529ab9560fb93
~~~

> **Historical-Archive Provenance Note:** The archived receipt `benchmarks/loom_v1_integration/LOOM_V1_FEDERAL_DEMO_RECEIPT.json` (`MANIFEST.sha256` SHA-256 `6bed56bd...`, public key `198059f2...`) was signed against the initial `v10.3.3` Python wrappers (`loom_v1.py`, `loom_adapters.py`, `loom_gate.py`). All Ed25519 envelope/admission/deletion signatures, all `18` C99 binary kernel pins (`54.50 KiB` Win64 / `52.81 KiB` Linux x86_64 / `41.38 KiB` Linux AArch64), and all `4/4` local manifest entries remain cryptographically intact; however, running `--verify-only` against post-hardening `src/jubilee_ai/loom_*.py` files fails closed at the live-source module hash check (`RuntimeError: module mismatch`) by design until a fresh local CPU run is sealed on the final release tree. To verify live current-source Loom v1.0 integration offline without mutating the archived receipt, run `PYTHONPATH=src python -O -B -m jubilee_ai.cli loom-audit` (`8/8 PASS`).

The receipt verifier checks the signed envelope, report and figure digests, code and kernel pins, admission signatures and all dual-tree transitions. For independent mathematical reproduction, rerun the synthetic generator. Audit signatures authenticate the reported evidence digests and decisions. Physical source provenance and synchronization remain external assumptions.
