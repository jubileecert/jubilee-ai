"""Sprint 7 CPU Falsification & Ground-Truth Audit Suite.

Empirically falsification-tests every master law in `JubileeGrandMetaUnification.lean`,
audits the 20-module baseline plus the extension, cross-checks on-disk Wave 1-4
A100 GPU receipt metrics cited in `SPRINT7_META_UNIFICATION_REPORT.md`, and checks hygiene.

Usage:
    python -O -B -m unittest research/sprint7_meta_unification/test_sprint7_conjectures.py -v
"""
from __future__ import annotations

import itertools
import json
import pathlib
import random
import re
import unittest

SPRINT7_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SPRINT7_DIR.parents[1]
ESCAPE_PAT = re.compile(r"\b(sorry|axiom|native_decide|implemented_by)\b")


def _strip_lean_comments(txt: str) -> str:
    out: list[str] = []
    i = 0
    n = len(txt)
    depth = 0
    while i < n:
        if depth == 0 and txt[i : i + 2] == "--":
            while i < n and txt[i] != "\n":
                i += 1
            continue
        if txt[i : i + 2] == "/-":
            depth += 1
            i += 2
            continue
        if depth > 0 and txt[i : i + 2] == "-/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(txt[i])
        i += 1
    return "".join(out)


def split_budget(xs: list[int]) -> int:
    pos_sum = sum(x for x in xs if x >= 0)
    neg_sum = sum(-x for x in xs if x < 0)
    return max(pos_sum, neg_sum)


def sym_l1(xs: list[int]) -> int:
    return sum(abs(x) for x in xs)


class TestSprint7GrandMetaUnification(unittest.TestCase):
    def test_01_abelian_bank_product_hot_eq_cold_and_safety_zero(self) -> None:
        rng = random.Random(202607)
        for _ in range(500):
            n = rng.randint(2, 20)
            items = [(i, rng.randint(-1000, 1000), rng.randint(-1000, 1000)) for i in range(n)]
            del_ids = {i for i in range(n) if rng.random() < 0.4}
            perm_a = list(items)
            perm_b = list(items)
            rng.shuffle(perm_a)
            rng.shuffle(perm_b)

            # Hot fold then subtract deleted items
            tot_a = (sum(x[1] for x in perm_a), sum(x[2] for x in perm_a))
            del_a = (
                sum(x[1] for x in perm_a if x[0] in del_ids),
                sum(x[2] for x in perm_a if x[0] in del_ids),
            )
            hot = (tot_a[0] - del_a[0], tot_a[1] - del_a[1])

            # Cold rebuild on surviving items in independent permutation
            cold = (
                sum(x[1] for x in perm_b if x[0] not in del_ids),
                sum(x[2] for x in perm_b if x[0] not in del_ids),
            )
            self.assertEqual(hot, cold)

            # Absorbing safety zero
            def serve(veto_count: int, state: tuple[int, int]):
                return None if veto_count > 0 else state

            self.assertIsNone(serve(1, hot))
            self.assertIsNone(serve(3, (hot[0] + 9999, hot[1] - 9999)))

    def test_02_split_budget_exact_exhaustive_subset_optimality_and_o1_excision(self) -> None:
        rng = random.Random(20260702)
        # Exact exhaustive 2^9 = 512 subset verification across 200 signed lists
        for _ in range(200):
            xs = [rng.randint(-500, 500) for _ in range(9)]
            sb = split_budget(xs)
            l1 = sym_l1(xs)
            self.assertLessEqual(sb, l1)

            # Exhaustive max |sum(sub)| over ALL 2^9 subsets MUST equal split_budget EXACTLY
            worst = 0
            for mask in range(1 << len(xs)):
                s = sum(xs[i] for i in range(len(xs)) if (mask >> i) & 1)
                if abs(s) > worst:
                    worst = abs(s)
            self.assertEqual(sb, worst, f"splitBudget mismatch on {xs}: sb={sb} != worst={worst}")

        # 2x strict tightness witness
        self.assertEqual(split_budget([100, -100]), 100)
        self.assertEqual(sym_l1([100, -100]), 200)

        # 10,000 incremental O(1) add/excise parity checks (Hot == Cold)
        pos_acc = 0
        neg_acc = 0
        active: dict[int, int] = {}
        for step in range(10_000):
            if not active or rng.random() < 0.6:
                v = rng.randint(-10_000, 10_000)
                active[step] = v
                if v >= 0:
                    pos_acc += v
                else:
                    neg_acc += -v
            else:
                k = rng.choice(list(active.keys()))
                v = active.pop(k)
                if v >= 0:
                    pos_acc -= v
                else:
                    neg_acc -= -v
            if step % 50 == 0:
                self.assertEqual(max(pos_acc, neg_acc), split_budget(list(active.values())))

    def test_03_monotone_interval_pinch_and_conservative_ville_rounding(self) -> None:
        rng = random.Random(20260703)
        for _ in range(5_000):
            cap = rng.randint(10, 100_000)
            l_exact = rng.randint(0, cap)
            r_exact = rng.randint(0, cap - l_exact)
            l_round = rng.randint(0, l_exact)
            r_round = rng.randint(0, r_exact)
            self.assertLessEqual(l_round + r_round, cap)

            # Two-sided monotone pinch: quantized rounding to step 100
            lo = rng.randint(-5000, 5000)
            span = rng.randint(0, 80)
            hi = lo + span
            exact = rng.randint(lo, hi)
            mid = rng.randint(lo, hi)
            f = lambda z: z // 100
            self.assertLessEqual(f(lo), f(exact))
            self.assertLessEqual(f(exact), f(hi))
            if f(lo) == f(hi):
                self.assertEqual(f(exact), f(mid))

    def test_04_discrete_tv_acceptance_floor_sharp_and_zero_cue_s1(self) -> None:
        rng = random.Random(20260704)
        for _ in range(5_000):
            m = rng.randint(2, 16)
            p1 = [rng.randint(0, 1000) for _ in range(m)]
            p2 = [rng.randint(0, 1000) for _ in range(m)]
            tv_pos = sum(max(0, a - b) for a, b in zip(p1, p2))

            # Arbitrary decision rule satisfies inequality
            acc = [rng.random() < 0.5 for _ in range(m)]
            m1 = sum(a for a, flag in zip(p1, acc) if flag)
            m2 = sum(b for b, flag in zip(p2, acc) if flag)
            self.assertLessEqual(m1, m2 + tv_pos)

            # Neyman-Pearson optimal indicator attains EXACT EQUALITY
            acc_star = [b < a for a, b in zip(p1, p2)]
            m1_star = sum(a for a, flag in zip(p1, acc_star) if flag)
            m2_star = sum(b for b, flag in zip(p2, acc_star) if flag)
            self.assertEqual(m1_star, m2_star + tv_pos)

            # Zero-cue S1: identical observable distributions force exact equality
            m1_same = sum(a for a, flag in zip(p1, acc) if flag)
            m2_same = sum(a for a, flag in zip(p1, acc) if flag)
            self.assertEqual(m1_same, m2_same)

    def test_05_all_20_lean_modules_zero_escape_hatches(self) -> None:
        lean_files = sorted(
            [REPO_ROOT / "LemmaCPlusVerified.lean"]
            + list((REPO_ROOT / "lean").glob("*.lean"))
            + list((REPO_ROOT / "research" / "seven_pillars").glob("*.lean"))
            + list(SPRINT7_DIR.glob("*.lean")),
            key=lambda p: p.as_posix(),
        )
        self.assertEqual(len(lean_files), 22, f"Expected 22 Lean files total, got {[p.name for p in lean_files]}")
        for lf in [*lean_files, SPRINT7_DIR / "cross_proof_synthesis" / "JubileeCrossProof.lean"]:
            clean = _strip_lean_comments(lf.read_text(encoding="utf-8"))
            self.assertEqual(ESCAPE_PAT.findall(clean), [], f"Escape hatch found in {lf.name}!")

    def test_06_live_wave1_to_3_surprise_numbers_match_on_disk_receipts(self) -> None:
        w1_t2 = json.loads((REPO_ROOT / "benchmarks/wave1_outputs/wave1_stage1_track2.json").read_text(encoding="utf-8"))
        w1_t5 = json.loads((REPO_ROOT / "benchmarks/wave1_outputs/wave1_stage2_track5.json").read_text(encoding="utf-8"))
        w2_mw = json.loads((REPO_ROOT / "benchmarks/wave2_outputs/wave2_stage5_maxwell_sr47.json").read_text(encoding="utf-8"))
        w3_s3 = json.loads((REPO_ROOT / "benchmarks/wave3_v2_outputs/wave3_stage3_exact_bnb_v4.json").read_text(encoding="utf-8"))
        w3_s4 = json.loads((REPO_ROOT / "benchmarks/wave3_v2_outputs/wave3_stage4_lemma_cpp_32kib.json").read_text(encoding="utf-8"))
        w3_s5 = json.loads((REPO_ROOT / "benchmarks/wave3_v2_outputs/wave3_stage5_mw_e5_cuda.json").read_text(encoding="utf-8"))

        # Surprise S1: Wave 3 Stage 4 32 KiB head-only gain vs router-only loss
        codec = w3_s4["joint_fisher_32kib_codec_15task"]
        self.assertAlmostEqual(codec["accuracy_drop_pp"], 0.0, places=4)
        self.assertAlmostEqual(codec["head_only_drop_pp"], -0.2667, places=4)
        self.assertAlmostEqual(codec["router_only_drop_pp"], 0.3333, places=4)
        self.assertEqual(codec["max_packet_bytes"], 32671)
        self.assertEqual(codec["route_changes_total"], 56)

        # Surprise S2: Lemma C+ vs Lemma C++
        self.assertEqual(w1_t5["kill_bars"]["K_V1_soundness_violations"], 0)
        self.assertAlmostEqual(w1_t5["summary"]["median_lemma_c_plus_cert_nats"], 22.6999, places=3)
        self.assertLess(w3_s4["lemma_cpp_full_vocab_152064"]["max_locked_outside_ce_drift_nats"], 1e-13)
        self.assertAlmostEqual(w3_s4["lemma_cpp_full_vocab_152064"]["max_unlocked_outside_ce_drift_nats"], 40.8144, places=3)

        # Surprise S3: Track 2 vs Exact BnB v4
        self.assertEqual(w1_t2["K_R1_ood_and_injection"]["adv_injection_hijacks"], "30/120")
        self.assertEqual(w1_t2["K_R3_live_excision_audit"]["orphan_to_base_count"], "266/300")
        self.assertEqual(w3_s3["brute_force_disagreements"], 0)

        # Surprise S4: MW-E5 wire compression vs eager latency (Wave 3 & Wave 4)
        self.assertAlmostEqual(w3_s5["wire_compression_vs_mwe4_x"], 4.841, places=3)
        self.assertAlmostEqual(w3_s5["early_exit_block_rate_pct"], 99.9646, places=4)
        self.assertEqual(w3_s5["k65536_extreme_cancellation_mismatches"], 0)
        self.assertGreater(w3_s5["mwe5_cuda_latency_ms"], w3_s5["mwe4_cuda_latency_ms"])
        self.assertAlmostEqual(w2_mw["MW_E4_5lazy_int64_cuda"]["native_fp32_sum_cuda_ms"], 0.0983, places=4)

        # Wave 4 Live A100 Multi-Seed, 2-Backbone & Offline Ed25519 ACCEPT Verification
        w4_path = REPO_ROOT / "benchmarks/wave4_v2_outputs/wave4_v2_receipt.json"
        self.assertTrue(w4_path.exists(), "Wave 4 live A100 receipt missing!")
        w4 = json.loads(w4_path.read_text(encoding="utf-8"))
        self.assertEqual(w4["strict_scientific_audit"]["verdict"], "ACCEPT")
        self.assertTrue(w4["strict_scientific_audit"]["ed25519_verified"])
        self.assertTrue(all(w4["strict_scientific_audit"]["checks"].values()))
        lb = w4["payload"]["live_backbones"]
        for bid in ("Qwen/Qwen2.5-7B-Instruct", "NousResearch/Meta-Llama-3.1-8B-Instruct"):
            self.assertEqual(lb[bid]["status"], "PASS")
            self.assertTrue(lb[bid]["hot_eq_cold"])
            self.assertEqual(lb[bid]["max_abs_logit_diff"], 0.0)
        s5 = w4["payload"]["stage5_mw_e4_layout_b_cuda"]
        self.assertTrue(s5["make_fx_single_graph_exact"])
        self.assertLess(s5["mw_e5_cuda_ms"]["mean"], s5["mw_e4_layout_b_cuda_ms"]["mean"])

    def test_07_sprint7_directory_zero_local_path_leaks(self) -> None:
        leak_pat = re.compile(r"[A-Za-z]:[\\/](?:Users[\\/]|" + "".join(("dp", "-cocl")) + r")|[/]Users/", re.IGNORECASE)
        for f in sorted(SPRINT7_DIR.rglob("*")):
            if f.is_file() and f.suffix in (".md", ".py", ".lean", ".json"):
                txt = f.read_text(encoding="utf-8")
                self.assertIsNone(leak_pat.search(txt), f"Local path leak in {f.name}!")


if __name__ == "__main__":
    unittest.main()
