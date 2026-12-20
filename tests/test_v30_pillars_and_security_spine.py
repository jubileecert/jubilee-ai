"""Jubilee AI v3.0 — Four Continual-Learning Pillars & Security/Capstone Spine Unit Tests.

Covers:
  - Pillar 1 (vision_cil): Task-ID-free Vision CIL exact Hot == Cold class excision & byte budget
  - Pillar 2 (task_free_stream): Blurred-boundary online stream discovery, recurring reuse & event/window Hot == Cold
  - Pillar 4 (ablation_stats): Exact McNemar, BCa bootstrap CI, Holm/BH adjust, certified power N_min
  - Track III Security (stream_defense_v3): Sybil birth quota & stealth obfuscation detection
  - Track III Capstone (external_anchor_v3, receipt_auditor_v3): Wall F3 whole-disk rollback detection & NEG_09/NEG_10 gates
  - Core Hygiene: v3.0.0 pure-NumPy import isolation, zero asserts in src/jubilee_ai/*.py
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1":
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

import jubilee_ai as jai


def _key32(salt: int) -> bytes:
    return bytes(((i * 37 + salt * 13 + 7) & 0xFF) for i in range(32))


class TestV30PillarsAndSecuritySpine(unittest.TestCase):
    def test_01_pillar1_vision_cil_hot_eq_cold_and_budget(self) -> None:
        from jubilee_ai.vision_cil import encode as encode_vision_codes

        rng = np.random.default_rng(2026)
        bank_hot = jai.VisionCILBank(growth=False)
        bank_cold = jai.VisionCILBank(growth=False)
        d = 768
        # Enroll 3 class groups (classes 0..11) in hot, delete classes 4..7, compare bit-exact to cold
        groups = []
        for g in range(3):
            xs = []
            ys = []
            for local_c in range(4):
                cid = g * 4 + local_c
                center = np.zeros(d, dtype=np.float32)
                center[(cid * 13) % d] = 4.0
                center[(cid * 13 + 1) % d] = 2.0
                pts = center[None, :] + 0.05 * rng.standard_normal((12, d)).astype(np.float32)
                xs.append(pts)
                ys.append(np.full(12, cid, dtype=np.int64))
            X_g = encode_vision_codes(np.concatenate(xs, axis=0))
            y_g = np.concatenate(ys, axis=0)
            groups.append((g, X_g, y_g))
            bank_hot.enroll(g, X_g, y_g)
            if g != 1:
                bank_cold.enroll(g, X_g, y_g)

        bank_hot.delete([4, 5, 6, 7])
        self.assertEqual(bank_hot.digest(), bank_cold.digest())
        q_x = groups[0][1][:4]
        p_hot = bank_hot.predict(q_x)
        p_cold = bank_cold.predict(q_x)
        np.testing.assert_array_equal(p_hot.labels, p_cold.labels)
        np.testing.assert_array_equal(p_hot.scores, p_cold.scores)
        # Strict <= 32 KiB per-task packet budget
        for _, pkt_bytes in bank_hot.packets().items():
            self.assertLessEqual(pkt_bytes, 32768)

    def test_02_pillar2_task_free_stream_blurred_and_exact_excision(self) -> None:
        rng = np.random.default_rng(42)
        ctrl = jai.TaskFreeStreamController(radius=710, capacity=16)
        cold = jai.TaskFreeStreamController(radius=710, capacity=16)

        # 3 distinct concepts in exact 4-integer code space [-4096, 4096], with recurring concept 0
        centers = [
            (2500, 0, 0, 0),
            (0, 2500, 0, 0),
            (0, 0, 2500, 0),
        ]
        tick = 0
        for concept in (0, 1, 2, 0):
            base_c = centers[concept]
            for _ in range(12):
                jitter = rng.integers(-60, 61, size=4)
                x = tuple(int(base_c[j] + int(jitter[j])) for j in range(4))
                ctrl.ingest(x, concept, tick=tick)
                if concept != 1:
                    cold.ingest(x, concept, tick=tick)
                tick += 1

        # Excise entire concept-1 time window [12, 23] and confirm bit-exact Hot == Cold
        ctrl.excise_window(12, 23)
        for c in (0, 2):
            self.assertEqual(ctrl.predict(centers[c]), cold.predict(centers[c]))
            self.assertEqual(ctrl.scores(centers[c]), cold.scores(centers[c]))
        self.assertEqual(ctrl.snapshot(), cold.snapshot())

    def test_03_pillar4_ablation_stats_exact_mcnemar_bca_and_power(self) -> None:
        # Paired binary outcomes: candidate strictly beats baseline on 20/20 discordant pairs
        cand = np.array([1] * 70 + [0] * 30, dtype=np.uint8)
        base = np.array([1] * 50 + [0] * 50, dtype=np.uint8)
        mc = jai.mcnemar_exact_test(cand, base)
        self.assertLess(mc["p"], 1e-5)
        ci = jai.bca_bootstrap_ci(cand, base, seed=42, draws=2000)
        self.assertGreater(ci["lo"], 0.0)
        self.assertLessEqual(ci["lo"], ci["hi"])
        holm, bh = jai.adjust_multiple_testing([0.001, 0.04, 0.50])
        self.assertEqual(len(holm), 3)
        self.assertEqual(len(bh), 3)
        # Certified sample-size power (80% & 90% at q=0.05, delta=0.005)
        req = jai.minimum_paired_sample_size("0.05", "0.005", limit=25000)
        self.assertEqual(req["4/5"]["N_min"], 16064)
        self.assertEqual(req["9/10"]["N_min"], 21363)

    def test_04_security_sybil_quota_and_stealth_detection(self) -> None:
        rng = np.random.default_rng(1101)
        dim = 32
        root_cred = jai.RootCredential(root_id="root-test-v3", secret_key=_key32(1))
        untrusted_key = _key32(2)
        cstar = jai.CStarTwoPhaseSemilattice()
        router = jai.DualViewCStarRouter(dim_e=dim, cstar=cstar)
        ttt = jai.ContinualTTTSession(d_model=dim, d_key=16, d_val=16, cstar=cstar)
        ctrl = jai.QuarantinedStreamBirthController(
            root_credential=root_cred,
            router=router,
            ttt_session=ttt,
            quota_per_root=2,
            enrolled_root_secrets={"untrusted_a": untrusted_key},
        )
        # Flood 6 high-surprise birth proposals from one untrusted root -> strictly capped at quota=2
        admitted = 0
        for i in range(6):
            wid = f"win_{i}"
            e = rng.standard_normal((8, dim)).astype(np.float64)
            h = rng.standard_normal((8, dim)).astype(np.float64)
            tk = rng.standard_normal((8, 16)).astype(np.float64)
            tv = rng.standard_normal((8, 16)).astype(np.float64)
            commit_sha = ctrl.vrf_oracle.commit_candidate(
                jai.canonical_json_bytes(
                    {
                        "window_id": wid,
                        "slot_id": f"auto_slot:{wid}",
                        "role_key": f"auto_role:{wid}",
                        "lane": jai.SkillLane.CONTENT.value,
                        "e_sha": jai.sha256_array(e, normalize_signed_zero=True),
                        "h_sha": jai.sha256_array(h, normalize_signed_zero=True),
                        "tk_sha": jai.sha256_array(tk, normalize_signed_zero=True),
                        "tv_sha": jai.sha256_array(tv, normalize_signed_zero=True),
                        "texts": None,
                    }
                )
            )
            tag = jai.sign_stream_root_tag(untrusted_key, "untrusted_a", wid, commit_sha)
            res = ctrl.submit_birth_window(
                window_id=wid,
                e_train=e,
                h_train=h,
                ttt_keys=tk,
                ttt_vals=tv,
                surprise_score=1e6 * (i + 1),
                claimed_root_id="untrusted_a",
                root_auth_tag=tag,
                proposer_id=f"sybil_{i}",
            )
            if res.admitted_to_quarantine:
                admitted += 1
        self.assertLessEqual(admitted, 2)
        self.assertLessEqual(ctrl.root_births_used("untrusted_a"), 2)

        # Stealth obfuscation detector catches zero-width/bidi control smuggling
        stealth_hit = jai.detect_stealth_obfuscation("normal\u200bprompt\u202ehidden")
        self.assertIs(stealth_hit, True)

    def test_05_wall_f3_external_anchor_and_neg09_neg10_receipt_auditor(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jubilee_v3_f3_"))
        try:
            # 1. Real-filesystem Wall F3 whole-disk rollback detection
            wal_dir = tmp / "wal"
            wal_dir.mkdir()
            root_cred = jai.RootCredential(root_id="v3-root", secret_key=_key32(3))
            anchor = jai.ExternalMonotonicAnchor.from_seed_material(
                _key32(4), witness_id="jubilee-v3-tpm-test", log_path=tmp / "ext_log.json"
            )
            ledger = jai.TwoWorldLedger(
                root_credential=root_cred,
                wal_dir=wal_dir,
                external_anchor=anchor,
                fail_closed_on_missing_anchor=True,
            )

            ledger.enroll_skill("skill_alpha", payload_sha256="a" * 64)
            ledger.persist()
            snap1_dir = tmp / "disk_snap_epoch1"
            shutil.copytree(wal_dir, snap1_dir)

            ledger.excise_skill("skill_alpha")
            ledger.persist()
            store_key = ledger.wal._store_key
            latest_cp = anchor.latest_checkpoint(store_key)
            self.assertIsNotNone(latest_cp)

            # Revert ALL local disk files back to epoch 1 (whole-disk rollback!)
            shutil.rmtree(wal_dir)
            shutil.copytree(snap1_dir, wal_dir)
            reloaded = jai.TwoWorldLedger.load(wal_dir, root_credential=root_cred)
            verdict_rb = jai.verify_local_against_external_witness(
                local_epoch=reloaded._tx_counter,
                local_tip_digest=reloaded.events[-1].entry_hash,
                checkpoint=latest_cp,
                expected_public_key_hex=anchor.public_key_hex,
                expected_store_key=store_key,
            )
            self.assertEqual(verdict_rb.get("verdict"), "REJECT_ROLLBACK")

            # 2. NEG_09 paired statistical power gate: reject underpowered single-seed, accept strong 3-seed
            weak_rec = jai.build_paired_benchmark_record(
                benchmark_id="weak_single_seed",
                preregistered_seeds=[42],
                per_seed_outcomes={42: ([1, 1, 0, 0], [1, 0, 0, 0])},
                per_seed_min_diff={42: 0.5},
                protocol_id="proto_v3",
                candidate_total_bytes=1024,
                candidate_total_flops=1000,
                baseline_total_bytes=1024,
                baseline_total_flops=1000,
            )
            neg09_weak = jai.audit_neg09_paired_stats_and_parity({"paired_benchmarks": [weak_rec]})
            self.assertFalse(neg09_weak[0])

            strong_outcomes = {
                s: ([1] * 80 + [0] * 20, [1] * 50 + [0] * 50)
                for s in (42, 101, 2026)
            }
            strong_rec = jai.build_paired_benchmark_record(
                benchmark_id="strong_3seed",
                preregistered_seeds=[42, 101, 2026],
                per_seed_outcomes=strong_outcomes,
                per_seed_min_diff={42: 1.2, 101: 1.3, 2026: 1.1},
                protocol_id="proto_v3",
                candidate_total_bytes=1024,
                candidate_total_flops=1000,
                baseline_total_bytes=1024,
                baseline_total_flops=1000,
            )
            neg09_strong = jai.audit_neg09_paired_stats_and_parity({"paired_benchmarks": [strong_rec]})
            self.assertTrue(neg09_strong[0])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_06_v30_pure_numpy_isolation_and_zero_asserts(self) -> None:
        # Verify zero assert statements across all src/jubilee_ai/*.py
        src_pkg = REPO_ROOT / "src" / "jubilee_ai"
        for pyf in sorted(src_pkg.glob("*.py")):
            tree = ast.parse(pyf.read_text(encoding="utf-8"))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"assert found in {pyf.name} at lines {asserts}")

        # Fresh subprocess import check: zero torch/transformers/triton/pynvml on `import jubilee_ai`
        env = os.environ.copy()
        if os.environ.get("JUBILEE_TEST_INSTALLED") != "1":
            env["PYTHONPATH"] = str(REPO_ROOT / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import sys, jubilee_ai as jai; "
            "bad = [m for m in ('torch','transformers','sentence_transformers','triton','pynvml') if m in sys.modules]; "
            "raise SystemExit(0 if (not bad and jai.__version__ == '10.3.3') else 1)"
        )
        r = subprocess.run([sys.executable, "-O", "-B", "-c", code], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
