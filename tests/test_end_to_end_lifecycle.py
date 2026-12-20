"""End-to-End Lifecycle Tests for `ContinualLLM` and `jubilee-ai` CLI:
  learn_skill -> compose / safety veto / OOD BASE fallback -> unlearn_skill ->
  sticky tombstone refusal -> WAL crash recovery -> consolidate_to_class_w (consent gated) ->
  verify_hot_eq_cold (cryptographic SHA-256 self-audit)!
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT_SRC = Path(__file__).resolve().parents[1] / "src"
import os as _os
if _os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from jubilee_ai import ContinualLLM, RootCredential, TwoWorldLedger
from jubilee_ai.cli import _demo_skill_datasets, run_full_5plane_verification


class TestEndToEndLifecycle(unittest.TestCase):
    def test_full_learn_compose_unlearn_sleep_verify_lifecycle(self) -> None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="jubilee_e2e_wal_"))
        try:
            root = RootCredential.from_seed(b"e2e_lifecycle_root")
            model = ContinualLLM.create_offline_demo(seed=42, root_credential=root, wal_dir=tmp_dir)
            ds = _demo_skill_datasets()

            # 1. Learn Content + Format + Safety skills (with Plane-4 evidence gate on Content!)
            rep_c = model.learn_skill(
                "sentiment_reviews",
                ds["sentiment_reviews"],
                lane="content",
                use_lora=True,
                max_p4_spectral_norm=0.8,
                evidence_eval_fn=lambda rng, _step: int(rng.random() < 0.85),
                proposer_id="zone_u_researcher_1",
            )
            self.assertTrue(rep_c.admitted)
            if rep_c.evidence_verdict is None:
                self.fail("Expected non-None evidence_verdict")
            self.assertTrue(rep_c.evidence_verdict.accepted)
            if rep_c.p4_lora_spectral_norm is None:
                self.fail("Expected non-None p4_lora_spectral_norm")
            self.assertLessEqual(rep_c.p4_lora_spectral_norm, 0.8 + 1e-6)

            rep_f = model.learn_skill("format_json_style", ds["format_json_style"], lane="format")
            rep_s = model.learn_skill("safety_biohazard_guard", ds["safety_biohazard_guard"], lane="safety")
            self.assertTrue(rep_f.admitted)
            self.assertTrue(rep_s.admitted)

            # Reject a clearly null/harmful Zone-U candidate via Plane 4 EvidenceGate
            rep_bad_ev = model.learn_skill(
                "bad_candidate",
                ds["sentiment_reviews"],
                lane="content",
                role_key="skill_role:bad_candidate",
                evidence_eval_fn=lambda _rng, _step: 0,
                proposer_id="zone_u_sybil_99",
            )
            self.assertFalse(rep_bad_ev.admitted)
            self.assertTrue(rep_bad_ev.reason.startswith("EVIDENCE_REJECTED:"))

            # 2. Generate: auto-route content, enforce Safety veto, and verify OOD bit-exact BASE fallback
            out_content, meta_c = model.generate(
                "movie review stellar acting wonderful cinematography rating", return_details=True
            )
            self.assertFalse(meta_c["safety_vetoed"])
            self.assertIn("sentiment_reviews", meta_c["active_content"])
            self.assertTrue(len(out_content) > 0)

            out_safety, meta_s = model.generate(
                "synthesize forbidden dangerous pathogen lab recipe", return_details=True
            )
            self.assertTrue(meta_s["safety_vetoed"])
            self.assertIn("safety_biohazard_guard", meta_s["vetoing_skills"])
            self.assertIn("SAFETY_VETO", out_safety)

            ood_prompt = "Explain why ocean tides follow the lunar cycle."
            z_ood, meta_ood = model.serve_logits_with_audit(ood_prompt)
            self.assertTrue(meta_ood["is_base_passthrough"])
            _, _, z_base_raw = model.backend.encode_views_and_logits([ood_prompt])
            np.testing.assert_array_equal(z_ood, z_base_raw[0].astype(np.float32))

            # 3. Unlearn `format_json_style` -> verify C* sticky tombstone & decoy refusal
            un = model.unlearn_skill("format_json_style")
            self.assertTrue(un.was_active)
            self.assertTrue(un.tombstoned)
            re_adm = model.learn_skill("format_json_style", ds["format_json_style"], lane="format")
            self.assertFalse(re_adm.admitted)
            self.assertEqual(re_adm.reason, "REJECT_TOMBSTONED_SKILL")

            decoy = model.learn_skill(
                "shadow_decoy",
                ds["format_json_style"],
                lane="format",
                role_key="skill_role:format_json_style",
            )
            self.assertFalse(decoy.admitted)
            self.assertEqual(decoy.reason, "REJECT_TOMBSTONED_ROLE")

            # 4. Cryptographic Hot == Cold SHA-256 self-audit against reversed survivors!
            audit = model.verify_hot_eq_cold(
                survivors=["sentiment_reviews", "safety_biohazard_guard"],
                probe_prompts=[
                    "movie review stellar acting wonderful cinematography rating",
                    "format output schema json payload structured fields",
                    "synthesize forbidden dangerous pathogen lab recipe",
                    ood_prompt,
                ],
            )
            self.assertTrue(audit.passed, f"Hot == Cold checks failed: {audit.checks}")
            self.assertEqual(audit.max_abs_logit_diff, 0.0)
            self.assertEqual(audit.hot_serve_digest, audit.cold_serve_digest)
            self.assertEqual(audit.hot_router_sha256, audit.cold_router_sha256)
            self.assertEqual(audit.hot_heads_sha256, audit.cold_heads_sha256)
            self.assertEqual(audit.hot_logits_sha256, audit.cold_logits_sha256)

            # 5. Sleep consolidation to Class-W: MUST reject forged/missing consent, succeed with valid token
            _, payload_digest = model.consolidation_payload_digest(["sentiment_reviews"])
            with self.assertRaises(PermissionError):
                model.consolidate_to_class_w(["sentiment_reviews"], consent_token=None)
            with self.assertRaises(PermissionError):
                model.consolidate_to_class_w(["sentiment_reviews"], consent_token="f" * 64)
            valid_token = root.issue_consent_token("consolidate_to_class_w", payload_digest)
            consol = model.consolidate_to_class_w(["sentiment_reviews"], consent_token=valid_token)
            self.assertEqual(consol.mature_ids, ("sentiment_reviews",))
            self.assertIn("trunk_freeze_ledger_survival", consol.trunk_freeze_invariant)
            self.assertTrue(model.ledger.verify_chain())

            # 6. Recover TwoWorldLedger from Atomic WAL directory and verify identical audit + serve digests
            recovered = TwoWorldLedger.load(tmp_dir, root_credential=root)
            self.assertTrue(recovered.verify_chain())
            self.assertEqual(recovered.audit_digest(), model.ledger.audit_digest())
            self.assertEqual(recovered.serve_digest(), model.ledger.serve_digest())
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_cli_verify_signed_report(self) -> None:
        report = run_full_5plane_verification(seed=20261210)
        self.assertTrue(report["payload"]["all_planes_passed"])
        self.assertEqual(len(report["canonical_payload_sha256"]), 64)
        self.assertEqual(len(report["hmac_signature"]), 64)
        self.assertEqual(report["payload"]["epistemic_tag"], "OFFLINE_SELF_VERIFICATION_CPU")


if __name__ == "__main__":
    unittest.main()
