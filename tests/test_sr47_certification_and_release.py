"""Track 6 Certification & Release Hygiene Contract Tests:
  - C.6 Monotonic Anti-Rollback WAL Recovery + In-Place Torn Fail-Closed
  - C.6 Live OS SIGKILL / TerminateProcess 200-Cycle Subprocess WAL Crash Harness (K-S2)
  - C.5 NVML Monotonicity, Net-Above-Idle Honesty, Bool-Confusion Rejection
  - SR-47 Extended NEG_01..NEG_06 Fail-Closed Receipt Envelope Auditor (closes self-compare hole)
  - C.2 Unpinned BF16 Positive Control + Optional Torch/NumPy Kulisch Bit-Exact Parity
  - End-to-End `scripts/run_sr47_live_silicon.py --mode offline-dryrun` + `jubilee-ai audit`
  - v2.2.0 Release Hygiene (Apache-2.0 LICENSE + Biblica/Smeeple exclusions, PEP 639 pyproject.toml, lakefile.toml, MIG guide, CI)
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]
import unittest
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
ROOT_SRC = PKG_ROOT / "src"
import os as _os
if _os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

import jubilee_ai
from jubilee_ai.audit_ledger import (
    AtomicWALStore,
    RootCredential,
    canonical_json_bytes,
    sha256_bytes,
)
from jubilee_ai.cli import main as cli_main, run_full_5plane_verification
from jubilee_ai.silicon import (
    ABSTAIN_TOKEN,
    NvmlEnergyMonitor,
    audit_signed_receipt_envelope,
    audit_silicon_receipt,
    fp32_to_kulisch_np,
    kulisch_add_np,
    kulisch_to_fp32_np,
    run_sigkill_wal_crash_harness,
    run_sr47_extended_neg_suite,
    tbik_reduce_kulisch_np,
    unpinned_bf16_sum_control_np,
)


class TestSR47CertificationAndRelease(unittest.TestCase):
    def test_c6_monotonic_wal_recovery_blocks_stale_rollback_and_torn_state(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jubilee_mono_wal_"))
        try:
            store = AtomicWALStore(tmp)
            img_old = AtomicWALStore.encode_image(1, b"epoch_1_stale_payload")
            img_new = AtomicWALStore.encode_image(2, b"epoch_2_committed_payload")
            store.commit_image(2, img_new)

            # Plant a cryptographically valid STALE wal.log from epoch 1 (Lean Obstruction Witness 1)
            stale_wal = AtomicWALStore.encode_wal_record(1, img_old)
            store.wal_path.write_bytes(stale_wal)

            recovered = store.recover()
            self.assertEqual(recovered, img_new, "Monotonic WAL recovery must NEVER roll back epoch 2 to epoch 1")
            self.assertFalse(store.wal_path.exists())

            # Torn state.bin with no WAL MUST fail closed (`None`) (Lean Obstruction Witness 2)
            store.state_path.write_bytes(img_new[: len(img_new) // 2])
            self.assertIsNone(store.recover())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_c6_live_sigkill_200_cycles_wal_crash_harness_ks2(self) -> None:
        res = run_sigkill_wal_crash_harness(
            cycles=200,
            control_cycles=24,
            seed=20261211,
            max_kill_delay_ms=6.0,
            max_workers=6,
        )
        self.assertEqual(res["total_cuts"], 200)
        self.assertEqual(res["clean_recoveries"], 200)
        self.assertEqual(res["torn_states"], 0)
        self.assertEqual(res["lost_committed_txns"], 0)
        self.assertEqual(res["uncommitted_leaks"], 0)
        self.assertTrue(res["chain_valid_all"])
        self.assertTrue(res["epoch_monotonic_all"])
        self.assertTrue(res["tombstones_intact_all"])
        self.assertTrue(res["control_failed"])
        self.assertGreater(res["control_torn_states"], 0)
        self.assertEqual(res["status"], "PASS")

    def test_c5_nvml_monotonicity_net_idle_and_bool_bypass_rejected(self) -> None:
        nvml = NvmlEnergyMonitor(enabled=False)
        nvml.driver_version = "560.35.03"

        # 1. Valid monotonic sample WITH idle baseline -> exact delta and honest net < gross
        rep_net = nvml.snapshot_report(
            start_mj=[100_000, 200_000],
            end_mj=[120_000, 230_000],
            verified_tests=10,
            idle_power_w=10.0,
            elapsed_s=2.0,
            num_queries=20,
            num_tokens=2000,
            p50_latency_ms=4.2,
            p99_latency_ms=6.1,
        )
        self.assertEqual(rep_net["status"], "MEASURED")
        self.assertEqual(rep_net["total_energy_delta_mj"], 50_000)
        self.assertAlmostEqual(rep_net["j_per_verified_test_gross"], 5.0, places=9)
        self.assertAlmostEqual(rep_net["j_per_verified_test_net_above_idle"], 3.0, places=9)
        self.assertAlmostEqual(rep_net["j_per_query"], 2.5, places=9)
        self.assertAlmostEqual(rep_net["mj_per_token"], 25.0, places=9)

        # 2. Valid monotonic sample WITHOUT idle baseline -> net strictly abstains (never copies gross)
        rep_no_idle = nvml.snapshot_report(start_mj=[10_000], end_mj=[15_000], verified_tests=5)
        self.assertEqual(rep_no_idle["status"], "MEASURED")
        self.assertEqual(rep_no_idle["j_per_verified_test_net_above_idle"], ABSTAIN_TOKEN)

        # 3. Non-monotonic counter rollback (end < start) MUST fail closed to UNMEASURED_ABSTAIN
        rep_rollback = nvml.snapshot_report(start_mj=[50_000], end_mj=[49_000], verified_tests=5)
        self.assertEqual(rep_rollback["status"], "UNMEASURED_ABSTAIN")
        self.assertEqual(rep_rollback["j_per_verified_test_gross"], ABSTAIN_TOKEN)

        # 4. Python bool-is-int confusion MUST fail closed
        rep_bool = nvml.snapshot_report(start_mj=[False], end_mj=[True], verified_tests=1)  # type: ignore[list-item]
        self.assertEqual(rep_bool["status"], "UNMEASURED_ABSTAIN")

    def test_sr47_extended_neg_01_to_06_and_cli_audit_closes_self_compare(self) -> None:
        seed = 20261211
        root = RootCredential.from_seed(f"jubilee_ai_verify_{seed}".encode("utf-8"))
        report = run_full_5plane_verification(seed=seed)
        manifest_sha = report["payload"]["manifest_sha256"]

        # Clean signed receipt MUST pass envelope audit with HMAC verification
        clean = audit_signed_receipt_envelope(
            report,
            expected_manifest_sha=manifest_sha,
            root_credential=root,
        )
        self.assertEqual(clean["verdict"], "ACCEPT", f"Unexpected rejection: {clean}")

        # Full extended NEG suite (11 triggers including rollback, bool bypass, primary forgery, tamper, HMAC)
        ext = run_sr47_extended_neg_suite(report, manifest_sha, root_credential=root)
        self.assertEqual(ext["status"], "PASS", f"Extended NEG failure: {ext}")
        self.assertEqual(ext["passed_count"], ext["total_triggers"])
        self.assertGreaterEqual(ext["total_triggers"], 11)

        # CLI audit on disk: passes with external manifest + root seed, rejects self-referential embedded manifest or tamper
        tmp = Path(tempfile.mkdtemp(prefix="jubilee_cli_audit_"))
        try:
            rec_path = tmp / "verify_receipt.json"
            rec_path.write_bytes(canonical_json_bytes(report))
            # Self-referential audit without external --manifest / --expected-manifest-sha MUST fail closed (exit 1)!
            self.assertEqual(cli_main(["audit", "--receipt", str(rec_path)]), 1)
            # Audited with external expected manifest SHA and root seed -> MUST pass (exit 0)!
            self.assertEqual(
                cli_main(
                    [
                        "audit",
                        "--receipt",
                        str(rec_path),
                        "--expected-manifest-sha",
                        manifest_sha,
                        "--root-seed",
                        f"jubilee_ai_verify_{seed}",
                    ]
                ),
                0,
            )

            # Strip frozen_manifest and omit --manifest / --expected-manifest-sha -> MUST fail closed (exit 1)!
            no_man = copy.deepcopy(report)
            no_man.pop("frozen_manifest", None)
            no_man_path = tmp / "no_manifest.json"
            no_man_path.write_bytes(canonical_json_bytes(no_man))
            self.assertEqual(cli_main(["audit", "--receipt", str(no_man_path)]), 1)

            # Post-signing tamper of payload -> MUST fail closed (exit 1)!
            tampered = copy.deepcopy(report)
            tampered["payload"]["all_planes_passed"] = False
            tampered_path = tmp / "tampered.json"
            tampered_path.write_bytes(canonical_json_bytes(tampered))
            self.assertEqual(cli_main(["audit", "--receipt", str(tampered_path)]), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_c2_unpinned_bf16_control_drifts_and_optional_torch_kulisch_parity(self) -> None:
        rng = np.random.default_rng(777)
        leaves = [
            (rng.normal(0.0, 1.0, size=(128,)) * (10.0 ** ((i % 3) - 1))).astype(np.float32)
            for i in range(8)
        ]
        ref_tp1 = tbik_reduce_kulisch_np(leaves, tp=1)
        for tp in (2, 4, 8):
            np.testing.assert_array_equal(
                tbik_reduce_kulisch_np(leaves, tp=tp).view(np.uint32),
                ref_tp1.view(np.uint32),
            )
        _, ctrl_mm = unpinned_bf16_sum_control_np(leaves)
        self.assertGreater(ctrl_mm, 0, "Unpinned BF16 control must exhibit non-associative drift")

        # If PyTorch is present, verify bit-exact Torch <-> NumPy Kulisch parity on CPU
        try:
            import torch  # type: ignore
            from jubilee_ai.silicon import (
                fp32_to_kulisch_torch,
                kulisch_add_torch,
                kulisch_to_fp32_torch,
                tbik_reduce_kulisch_dist,
            )
        except ImportError:
            return

        t_leaves = [torch.from_numpy(arr.copy()) for arr in leaves]
        t_out = tbik_reduce_kulisch_dist(t_leaves, group=None).numpy()
        np.testing.assert_array_equal(t_out.view(np.uint32), ref_tp1.view(np.uint32))
        # Catastrophic cancellation in Torch Kulisch
        t_cancel = kulisch_to_fp32_torch(
            kulisch_add_torch(
                kulisch_add_torch(
                    fp32_to_kulisch_torch(torch.tensor([1e20], dtype=torch.float32)),
                    fp32_to_kulisch_torch(torch.tensor([1.0], dtype=torch.float32)),
                ),
                fp32_to_kulisch_torch(torch.tensor([-1e20], dtype=torch.float32)),
            )
        )
        self.assertEqual(float(t_cancel[0].item()), 1.0)

    def test_sr47_offline_script_freezes_manifest_and_passes_cli_audit(self) -> None:
        script = PKG_ROOT / "scripts" / "run_sr47_live_silicon.py"
        self.assertTrue(script.exists())
        tmp = Path(tempfile.mkdtemp(prefix="jubilee_sr47_dry_"))
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--mode",
                    "offline-dryrun",
                    "--out-dir",
                    str(tmp),
                    "--wal-cycles",
                    "16",
                    "--wal-control-cycles",
                    "8",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"SR-47 dry-run failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
            man_path = tmp / "sr47_frozen_manifest.json"
            rec_path = tmp / "sr47_live_receipt.json"
            self.assertTrue(man_path.exists())
            self.assertTrue(rec_path.exists())

            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            self.assertEqual(rec["payload"]["epistemic_tag"], "OFFLINE_SELF_VERIFICATION_CPU")
            self.assertEqual(rec["payload"]["tests"]["c5"]["status"], "UNMEASURED_ABSTAIN")
            self.assertEqual(rec["payload"]["tests"]["c5"]["j_per_verified_test_gross"], ABSTAIN_TOKEN)
            self.assertEqual(rec["payload"]["tests"]["c6"]["torn_states"], 0)

            rc = cli_main(
                [
                    "audit",
                    "--receipt",
                    str(rec_path),
                    "--manifest",
                    str(man_path),
                    "--root-seed",
                    "jubilee-sr47-preregistered-root-v1",
                ]
            )
            self.assertEqual(rc, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_release_hygiene_apache2_license_pyproject_v21_mig_guide_and_ci(self) -> None:
        self.assertEqual(jubilee_ai.__version__, "10.3.1")

        lic = (PKG_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", lic)
        self.assertIn("Version 2.0, January 2004", lic)
        self.assertIn("END OF TERMS AND CONDITIONS", lic)
        # Pin canonical verbatim Apache-2.0 operative terms (Sections 1-9, W11-A76-R3-F01)
        import hashlib as _hl, re as _re
        _op_start = lic.index("Apache License")
        _op_end = lic.index("END OF TERMS AND CONDITIONS") + len("END OF TERMS AND CONDITIONS")
        _op_norm = _re.sub(r"\s+", " ", lic[_op_start:_op_end]).strip()
        self.assertEqual(
            _hl.sha256(_op_norm.encode("utf-8")).hexdigest(),
            "59d8f0ba87ad9a2f1a431123c8d16646e5b89ba53653e818f16d136d77263c99",
            "LICENSE operative Apache-2.0 text (Sections 1-9) diverged from canonical verbatim terms!",
        )
        self.assertIn("Biblica, Inc.", lic)
        self.assertIn("EXCLUDED FROM APACHE-2.0 LICENSE", lic)
        self.assertIn("Smeeple", lic)
        notice_path = PKG_ROOT / "NOTICE"
        self.assertTrue(notice_path.exists(), "Apache-2.0 NOTICE file missing")
        notice_txt = notice_path.read_text(encoding="utf-8")
        self.assertIn("Thaddeus Holston", notice_txt)
        self.assertIn("Biblica, Inc.", notice_txt)
        self.assertIn("Smeeple", notice_txt)

        cfg = tomllib.loads((PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        proj = cfg["project"]
        self.assertEqual(proj["name"], "jubilee-ai")
        self.assertEqual(proj["version"], jubilee_ai.__version__)
        lake_cfg = tomllib.loads((PKG_ROOT / "lakefile.toml").read_text(encoding="utf-8"))
        self.assertEqual(lake_cfg["version"], jubilee_ai.__version__)
        self.assertEqual(proj["license"], "Apache-2.0")
        self.assertEqual(proj["license-files"], ["LICENSE", "NOTICE"])
        self.assertNotIn("cathedral-cl", proj["scripts"])
        self.assertIn("jubilee", proj["scripts"])
        self.assertIn("jubilee-ai", proj["scripts"])
        for url_key in ("Homepage", "Repository", "Documentation", "Issues", "Security"):
            self.assertIn(url_key, proj["urls"])
        pkg_find = cfg["tool"]["setuptools"]["packages"]["find"]
        self.assertEqual(pkg_find["include"], ["jubilee_ai", "jubilee_ai.*"])
        self.assertIn("cathedral_cl*", pkg_find["exclude"])

        sec = (PKG_ROOT / "DEPLOYMENT_SECURITY.md").read_text(encoding="utf-8")
        self.assertIn("0.0286", sec)
        self.assertIn("nvidia-smi -i 0 -mig 1", sec)
        self.assertIn("CUDA_VISIBLE_DEVICES=MIG-", sec)

        ci = (PKG_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("twine check", ci)
        self.assertIn("python -m build", ci)
        for pyv in ("3.10", "3.11", "3.12", "3.13", "3.14"):
            self.assertIn(pyv, ci)
        self.assertIn("lean -DwarningAsError=true", ci)
        self.assertTrue((PKG_ROOT / "lean-toolchain").exists())


if __name__ == "__main__":
    unittest.main()
