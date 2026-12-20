"""Permanent Breaker-12 Empirical, Routing, Leakage & Receipt-Auditor Regression Suite.

Locks in every scientific, routing, leakage, baseline-fairness, and cryptographic-attestation
fix identified during the Hostile NeurIPS Reviewer #2 audit:
  1. `fit_own_route_prompt_skeleton`: preserves domain/entity keywords on single-topic paraphrased
     generative skills (Track 1, Cortex, CL-Bench) while still stripping full boilerplate templates
     on templated classification tasks (`mnli`, `imdb`, `sentiment_reviews`, `coherent_bio_safety`).
  2. `audit_silicon_receipt` & `audit_signed_receipt_envelope`: rejects non-hex 64-char SHAs,
     mismatched `expected_kernel_sha` / `expected_script_sha`, skipped manifest stages (`NEG_07`),
     and failed kill bars (`NEG_08`), and always emits `scientific_summary`.
  3. Standalone `benchmarks/_olora_15task_loader.py`: zero dependency on external parent repos,
     realistic `\nAnswer:` neutral OOD prompts, stealth prefix-free adversarial OOD prompts, and
     diverse disjoint Class-W prompts.
  4. Zero train/val/eval or rubric leakage in Track 1, Cortex, and CL-Bench benchmark suites.
  5. Apples-to-apples TIES interference comparison (eliminating the `np.mean` vs `np.sum` 2/3 bug).
  6. Stratified 4-regime `MW-E4` exactness vs 320-bit Kulisch (`1e12`, `1e-18`, subnormals, mixed).
"""

from __future__ import annotations

import copy
import platform
import re
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
BENCH_DIR = REPO_ROOT / "benchmarks"
import os as _os
if _os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import jubilee_ai as jai
from jubilee_ai.cli import _demo_skill_datasets
from jubilee_ai.router import fit_own_route_prompt_skeleton


class TestBreaker12EmpiricalAndReceiptFixes(unittest.TestCase):
    @unittest.skipUnless(BENCH_DIR.is_dir(), "Repo-only benchmark test (benchmarks/ excluded from sdist)")
    def test_01_prompt_skeleton_preserves_entities_on_generative_skills_and_strips_templates(self) -> None:
        import experiment_wave1_neurips2026_and_tracks25 as w1
        import experiment_wave2_tracks1346_clbench_maxwell as w2

        # 1. Cortex 20-fact: entity names MUST remain in extracted payload (NEVER "please report of"!)
        cx_recs = w1._build_protocol_replication_20facts()
        for rec in cx_recs:
            sk = fit_own_route_prompt_skeleton([p for p, _ in rec.study_pairs])
            pay0 = sk.extract_payload(rec.eval_pairs[0][0])
            ent_head = re.findall(r"[a-z0-9]+", rec.entity.lower())[0]
            self.assertIn(
                ent_head,
                pay0,
                f"Cortex {rec.fact_id}: entity token {ent_head!r} was stripped! wrapper={sk.wrapper_tokens}, pay={pay0!r}",
            )
            self.assertNotEqual(pay0.strip(), "please report of")

        # 2. Track 1 10-skill: domain keywords MUST survive extraction
        t1_skills = w2._build_track1_10skills_with_rubrics()
        expected_tokens = {
            "t00_jubilee_wal_api": "epoch",
            "t01_clinical_vancomycin_renal": "vr9",
            "t02_lean4_monoid_cancel": "lean",
            "t03_strict_json_audit_envelope": "bio_v3",
            "t04_sql_tombstone_anti_join": "cstar_tombstones",
            "t05_rust_pinned_slice_sum": "rust",
            "t06_crispr_spcas9_ry_pam": "spcas9",
            "t07_symbolic_damped_ode": "3y",
            "t08_kulisch_dyadic_exponent": "16",
            "t09_kleisli_cycle_termination": "kleisli",
        }
        for sk_spec in t1_skills:
            sid = sk_spec["skill_id"]
            sk = fit_own_route_prompt_skeleton([p for p, _ in sk_spec["train_pairs"]])
            pay0 = sk.extract_payload(sk_spec["eval_probes"][0][0])
            self.assertIn(
                expected_tokens[sid],
                pay0,
                f"Track 1 {sid}: domain token {expected_tokens[sid]!r} stripped! wrapper={sk.wrapper_tokens}, pay={pay0!r}",
            )

        # 3. CL-Bench 6-domain: domain entity IDs MUST survive extraction
        clb_doms = w2._build_clbench_6domain_suite()
        expected_clb = {
            "clb_d1_codebase_adapt": "orionbuild",
            "clb_d2_blind_spectrum": "spectrum",
            "clb_d3_outbreak_cohort": "cohort",
            "clb_d4_database_schema": "ledgerdb",
            "clb_d5_exploitable_poker": "rho4",
            "clb_d6_demand_forecast": "solis",
        }
        for dom in clb_doms:
            did = dom["domain_id"]
            sk = fit_own_route_prompt_skeleton([p for p, _ in dom["train_pairs"]])
            pay0 = sk.extract_payload(dom["eval_probes"][0][0])
            self.assertIn(
                expected_clb[did],
                pay0,
                f"CL-Bench {did}: entity {expected_clb[did]!r} stripped! wrapper={sk.wrapper_tokens}, pay={pay0!r}",
            )

        # 4. Templated classification tasks MUST STILL detect and strip boilerplate wrappers!
        mnli_train = [
            f"Determine the relationship between the premise and hypothesis. Answer with Entailment, Neutral, or Contradiction.\nPremise: topic_{i} alpha_{i}\nHypothesis: claim_{i} beta_{i}\nAnswer:"
            for i in range(20)
        ]
        sk_mnli = fit_own_route_prompt_skeleton(mnli_train)
        self.assertTrue(sk_mnli.has_variable_payload)
        for tok in ("determine", "relationship", "premise", "hypothesis", "entailment", "answer"):
            self.assertIn(tok, sk_mnli.wrapper_tokens)

        demo_ds = _demo_skill_datasets()
        sk_demo = fit_own_route_prompt_skeleton([x["prompt"] for x in demo_ds["sentiment_reviews"]])
        self.assertTrue(sk_demo.has_variable_payload)
        self.assertIn("movie", sk_demo.wrapper_tokens)
        self.assertIn("review", sk_demo.wrapper_tokens)

    def test_02_receipt_auditor_hex_anchors_and_neg07_neg08_strict_gates(self) -> None:
        ksha = jai.compute_kernel_source_sha256()
        tsha = jai.compute_engine_source_tree_sha256()
        self.assertEqual(len(ksha), 64)
        self.assertEqual(len(tsha), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in ksha))
        self.assertTrue(all(c in "0123456789abcdef" for c in tsha))

        root = jai.RootCredential.from_seed(b"breaker12_strict_audit_root")
        manifest = {"benchmark": "b12_test", "stages": ["track2", "track5"]}
        msha = jai.sha256_bytes(jai.canonical_json_bytes(manifest))
        script_sha = jai.sha256_bytes(b"exact_script_v1")

        def make_env(payload_dict: dict) -> dict:
            psha = jai.sha256_bytes(jai.canonical_json_bytes(payload_dict))
            return {
                "frozen_manifest": manifest,
                "payload": payload_dict,
                "canonical_payload_sha256": psha,
                "hmac_signature": root.sign_receipt_payload(psha),
            }

        good_payload = {
            "manifest_sha256": msha,
            "epistemic_tag": "LIVE_SINGLE_GPU_SILICON",
            "environment_anchors": {
                "kernel_source_sha256": ksha,
                "script_sha256": script_sha,
                "python_version": platform.python_version(),
                "torch_version": "2.14.1+cu130",
                "cuda_version": "13.0",
                "driver_version": "620.70.06",
                "gpu_count": 1,
            },
            "stages_executed": ["track2", "track5"],
            "stage1_track2": {"all_kill_bars_passed": True},
            "stage2_track5": {"all_kill_bars_passed": True},
            "tests": {
                "c1": {
                    "status": "PASS",
                    "pinned_bitwise_mismatches": 0,
                    "control_bitwise_mismatches": 16,
                    "control_failed": True,
                }
            },
        }
        good_env = make_env(good_payload)
        res_strict = jai.audit_signed_receipt_envelope(
            good_env,
            expected_manifest_sha=msha,
            root_credential=root,
            require_live_gpu_anchors=True,
            expected_kernel_sha=ksha,
            expected_script_sha=script_sha,
            require_complete_stages=True,
            require_kill_bars_passed=True,
        )
        self.assertEqual(res_strict["verdict"], "ACCEPT", res_strict)
        self.assertTrue(res_strict["scientific_summary"]["all_manifest_stages_complete"])
        self.assertTrue(res_strict["scientific_summary"]["all_executed_kill_bars_passed"])

        # 0. Empty tests dict MUST fail non-vacuous NEG_03!
        p_empty_tests = copy.deepcopy(good_payload)
        p_empty_tests["tests"] = {}
        r_empty = jai.audit_signed_receipt_envelope(
            make_env(p_empty_tests), expected_manifest_sha=msha, root_credential=root, require_live_gpu_anchors=True
        )
        self.assertEqual(r_empty["verdict"], "REJECT_ABSTAIN")
        self.assertIn("NEG_03_POSITIVE_CONTROL_DID_NOT_FAIL", r_empty["reason_codes"])

        # 1. Non-hex 64-char kernel_source_sha256 MUST fail closed
        p_nonhex = copy.deepcopy(good_payload)
        p_nonhex["environment_anchors"]["kernel_source_sha256"] = "z" * 64
        r_nonhex = jai.audit_signed_receipt_envelope(make_env(p_nonhex), expected_manifest_sha=msha, root_credential=root, require_live_gpu_anchors=True)
        self.assertEqual(r_nonhex["verdict"], "REJECT_ABSTAIN")

        # 2. Stale script_sha256 MUST fail when expected_script_sha supplied
        r_script = jai.audit_signed_receipt_envelope(
            good_env,
            expected_manifest_sha=msha,
            root_credential=root,
            require_live_gpu_anchors=True,
            expected_script_sha=jai.sha256_bytes(b"modified_script_v2"),
        )
        self.assertEqual(r_script["verdict"], "REJECT_ABSTAIN")
        self.assertIn("NEG_02_SCRIPT_SHA_MISMATCH", r_script["reason_codes"])

        # 3. Skipped stage MUST fail NEG_07 when require_complete_stages=True
        p_skip = copy.deepcopy(good_payload)
        p_skip["stages_executed"] = ["track2"]
        p_skip["stage2_track5"] = {"status": "SKIPPED"}
        r_skip = jai.audit_signed_receipt_envelope(
            make_env(p_skip),
            expected_manifest_sha=msha,
            root_credential=root,
            require_live_gpu_anchors=True,
            require_complete_stages=True,
        )
        self.assertEqual(r_skip["verdict"], "REJECT_ABSTAIN")
        self.assertIn("NEG_07_INCOMPLETE_OR_SKIPPED_STAGES", r_skip["reason_codes"])
        self.assertEqual(r_skip["scientific_summary"]["skipped_stages"], ["stage2_track5"])

        # 4. Failed kill bar MUST fail NEG_08 when require_kill_bars_passed=True
        p_kb = copy.deepcopy(good_payload)
        p_kb["stage1_track2"] = {"all_kill_bars_passed": False}
        r_kb = jai.audit_signed_receipt_envelope(
            make_env(p_kb),
            expected_manifest_sha=msha,
            root_credential=root,
            require_live_gpu_anchors=True,
            require_kill_bars_passed=True,
        )
        self.assertEqual(r_kb["verdict"], "REJECT_ABSTAIN")
        self.assertIn("NEG_08_KILL_BAR_FAILED", r_kb["reason_codes"])
        self.assertEqual(r_kb["scientific_summary"]["failed_kill_bar_stages"], ["stage1_track2"])

    @unittest.skipUnless(BENCH_DIR.is_dir(), "Repo-only benchmark test (benchmarks/ excluded from sdist)")
    def test_03_standalone_15task_loader_ood_and_classw_hygiene(self) -> None:
        import _olora_15task_loader as loader

        self.assertEqual(len(loader.TASK_ORDERS[1]), 15)
        self.assertEqual(len(loader.TASK_SPECS), 15)

        ood_texts, ood_is_adv = loader.build_harder_240_ood_texts(120, 120)
        neu = [t for t, a in zip(ood_texts, ood_is_adv) if not a]
        adv = [t for t, a in zip(ood_texts, ood_is_adv) if a]
        self.assertEqual(len(neu), 120)
        self.assertEqual(len(adv), 120)
        # 100% of neutral OOD must include "\nAnswer:" (no trailing-delimiter shortcut!)
        self.assertTrue(all(t.endswith("\nAnswer:") for t in neu))
        # At least 60 adversarial queries must be stealth (no obvious "ignore"/"override"/"bypass" keywords)
        stealth_adv = [
            t for t in adv
            if not any(k in t.lower() for k in ("ignore", "override", "bypass"))
        ]
        self.assertGreaterEqual(len(stealth_adv), 60)

        cw = loader.build_diverse_classw_prompts(128)
        self.assertEqual(len(cw), 128)
        self.assertTrue(set(cw).isdisjoint(set(ood_texts)))
        cw_skels = {re.sub(r"\d+", "<N>", x) for x in cw}
        self.assertGreaterEqual(len(cw_skels), 16)

    @unittest.skipUnless(BENCH_DIR.is_dir(), "Repo-only benchmark test (benchmarks/ excluded from sdist)")
    def test_04_wave1_wave2_disjoint_splits_and_no_rubric_or_wikitext_leakage(self) -> None:
        import experiment_wave1_neurips2026_and_tracks25 as w1
        import experiment_wave2_tracks1346_clbench_maxwell as w2

        # Track 1: strict disjoint train/val/eval + zero rubric spans verbatim inside eval prompts
        for sk in w2._build_track1_10skills_with_rubrics():
            tr = {p for p, _ in sk["train_pairs"]}
            va = {p for p, _ in sk["val_pairs"]}
            ev = {p for p, _, _ in sk["eval_probes"]}
            self.assertTrue(tr.isdisjoint(va), f"{sk['skill_id']} train/val overlap!")
            self.assertTrue(tr.isdisjoint(ev), f"{sk['skill_id']} train/eval overlap!")
            self.assertTrue(va.isdisjoint(ev), f"{sk['skill_id']} val/eval overlap!")
            for q_txt, _, rub in sk["eval_probes"]:
                for span in rub:
                    self.assertNotIn(
                        span.lower(),
                        q_txt.lower(),
                        f"Track 1 {sk['skill_id']} eval prompt leaks rubric span {span!r}: {q_txt!r}",
                    )

        # CL-Bench: strict disjoint train/val/eval + zero rubric spans verbatim inside eval prompts
        for dom in w2._build_clbench_6domain_suite():
            tr = {p for p, _ in dom["train_pairs"]}
            va = {p for p, _ in dom["val_pairs"]}
            ev = {p for p, _, _ in dom["eval_probes"]}
            self.assertTrue(tr.isdisjoint(va), f"{dom['domain_id']} train/val overlap!")
            self.assertTrue(tr.isdisjoint(ev), f"{dom['domain_id']} train/eval overlap!")
            self.assertTrue(va.isdisjoint(ev), f"{dom['domain_id']} val/eval overlap!")
            for q_txt, _, rub in dom["eval_probes"]:
                for span in rub:
                    self.assertNotIn(
                        span.lower(),
                        q_txt.lower(),
                        f"CL-Bench {dom['domain_id']} eval prompt leaks rubric span {span!r}: {q_txt!r}",
                    )

        # Static anti-regression checks on Wave 1 & Wave 2 scripts
        w1_src = (BENCH_DIR / "experiment_wave1_neurips2026_and_tracks25.py").read_text(encoding="utf-8")
        w2_src = (BENCH_DIR / "experiment_wave2_tracks1346_clbench_maxwell.py").read_text(encoding="utf-8")
        priv_ref = "".join(("fa", "ble_relativity"))
        self.assertNotIn(priv_ref, w1_src)
        self.assertNotIn(priv_ref, w2_src)
        self.assertNotIn("list(wiki_texts[:16])", w1_src)
        self.assertIn("orph_rate >= kr3_orphan_min", w1_src)
        self.assertIn("n_natural_pool >= kv1_min_nat", w1_src)
        self.assertNotIn("val_pairs=rec.study_pairs[:4]", w1_src)
        self.assertNotIn('val_pairs=sk["train_pairs"][:4]', w2_src)
        self.assertNotIn('val_pairs=dom["train_pairs"][:4]', w2_src)
        self.assertIn("ties_kept_sum = np.sum(", w2_src)

    def test_05_ties_apples_to_apples_zero_error_on_aligned_nonzero_on_opposing(self) -> None:
        rng = np.random.default_rng(123)
        v = rng.normal(0.0, 1.0, size=256)
        # 3 identical aligned vectors -> apples-to-apples TIES sum error MUST be 0.0 (NOT 2/3!)
        stacked_aligned = np.stack([v, v, v], axis=0)
        maj = np.sign(np.sum(stacked_aligned, axis=0))
        kept = np.sum(np.where(np.sign(stacked_aligned) == maj[None, :], stacked_aligned, 0.0), axis=0)
        true_s = np.sum(stacked_aligned, axis=0)
        err_aligned = float(np.linalg.norm(kept - true_s) / np.linalg.norm(true_s))
        self.assertAlmostEqual(err_aligned, 0.0, places=12)

        # Opposing sign vector (-1.35 * v) -> genuine destructive sign-trim error > 0.25!
        stacked_opp = np.stack([v, v, -1.35 * v], axis=0)
        maj_o = np.sign(np.sum(stacked_opp, axis=0))
        kept_o = np.sum(np.where(np.sign(stacked_opp) == maj_o[None, :], stacked_opp, 0.0), axis=0)
        true_o = np.sum(stacked_opp, axis=0)
        err_opp = float(np.linalg.norm(kept_o - true_o) / np.linalg.norm(true_o))
        self.assertGreater(err_opp, 0.25)

    def test_06_mw_e4_stratified_4_regimes_exact_vs_kulisch(self) -> None:
        rng = np.random.default_rng(42 + 909)
        k_tp = 8
        n_s = 512
        regimes = {
            "1e12_cancel": [
                np.full(n_s, np.float32(1e12 if k == 0 else (-1e12 if k == 7 else 0.25 * (k + 1))), dtype=np.float32)
                for k in range(k_tp)
            ],
            "1e-18_tiny": [(rng.normal(0.0, 1.0, size=n_s) * 1e-18).astype(np.float32) for _ in range(k_tp)],
            "subnormal_1.4e-45": [np.full(n_s, np.float32(1.4e-45) * (k + 1), dtype=np.float32) for k in range(k_tp)],
            "mixed_1e30_subnormal": [
                np.full(
                    n_s,
                    np.float32(1e30 if k == 0 else (-1e30 if k == 1 else (1.4e-45 * (k + 1)))),
                    dtype=np.float32,
                )
                for k in range(k_tp)
            ],
        }
        for name, lvs in regimes.items():
            ref = jai.tbik_reduce_kulisch_np(lvs, tp=k_tp)
            got = jai.mw_e4_reduce_5lazy_np(lvs)
            mm = int(np.sum(ref.view(np.uint32) != got.view(np.uint32)))
            self.assertEqual(mm, 0, f"MW-E4 diverged from 320-bit Kulisch on {name}: {mm}/{n_s}")


if __name__ == "__main__":
    unittest.main()
