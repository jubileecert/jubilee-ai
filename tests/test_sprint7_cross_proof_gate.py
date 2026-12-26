"""Permanent Regression Lock for Sprint 7 Dual-Frontier Adversarial Gate (GPT-6.3 Astra + Claude Fable 5.2).

Locks every real engine bug caught during Sprint 7 cross-examination:
  1. `gesb_z_compose_frame_coords` & `gesb_z_compose_torch`: rejects Astra's 7-row
     `deletion_breaks_block` bank (`6*(4096,4096) + 1*(-4096,-4096)` at `quantum_bits=16`) and
     Fable 5.2's 8-row bank upfront via hereditary block-box energy (`sum max(P_j, N_j)^2 <= 2^62 - 1`).
  2. `ExactCompositionalBank.safe_serve`: rejects Astra's asymmetric-base deletion overflow
     (`base = 7*2^60`, `deltas = +2^61, -2^61`) upfront via `base + P <= 2^63-1` & `base - N >= -2^63`.
  3. `ContinualTTTSession`:
     - `retain_audit_events=True`: scrubs erased `(qk, qv, v_flag)` payloads to `None` in RAM
       while preserving bit-exact `verify_hot_eq_cold()["passed"] == True`.
     - `retain_audit_events=False`: stores zero audit events and executes full-span erasure in
       strict `O(s log T)` (`1` packed root visit for 64 leaves, `0` position set entries).
  4. `lemma_cpp.apply_lemma_cpp_batch` & `support_split`: handles extreme logits `z = (90, 90)`
     in stable max-shifted FP64 without `exp(90)` NaN overflow, preserving total support mass.
  5. `lean/JubileeCrossProofVerified.lean`: verifies 40 public theorems and zero escape hatches.
"""
from __future__ import annotations

import os
import pathlib
import re
import sys
import unittest

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from jubilee_ai.continual_ttt import ContinualTTTSession
from jubilee_ai.data_plane import (
    ExactCompositionalBank,
    ExactCompositionalSkill,
    gesb_z_compose_frame_coords,
    gesb_z_compose_torch,
)
from jubilee_ai.lemma_cpp import apply_lemma_cpp_batch, soft, support_split
from jubilee_ai.router import SkillLane


class TestSprint7CrossProofGate(unittest.TestCase):
    def test_01_gesb_z_v4_hereditary_block_box_guard_blocks_7row_and_8row_witnesses(self) -> None:
        bids = np.array([0, 0], dtype=np.int64)
        row_pos = np.array([4096.0, 4096.0], dtype=np.float64)
        row_neg = np.array([-4096.0, -4096.0], dtype=np.float64)

        # Astra's 7-row witness: 6*(4096,4096) + 1*(-4096,-4096) at q=16 -> 72*a^2 > 2^62 - 1
        with self.assertRaises(ValueError):
            gesb_z_compose_frame_coords([row_pos] * 6 + [row_neg], bids, num_blocks=1, quantum_bits=16)

        # Fable 5.2's 8-row witness: 6*(4096,4096) + 2*(-4096,-4096)
        with self.assertRaises(ValueError):
            gesb_z_compose_frame_coords([row_pos] * 6 + [row_neg] * 2, bids, num_blocks=1, quantum_bits=16)

        # Safe 5-row witness: 5*(4096,4096) + 1*(-4096,-4096) -> box energy = 50*a^2 <= 2^62 - 1
        uh_full, _, _ = gesb_z_compose_frame_coords(
            [row_pos] * 5 + [row_neg], bids, num_blocks=1, quantum_bits=16
        )
        uh_sub, _, _ = gesb_z_compose_frame_coords([row_pos] * 5, bids, num_blocks=1, quantum_bits=16)
        self.assertTrue(np.all(np.isfinite(uh_full)))
        self.assertTrue(np.all(np.isfinite(uh_sub)))

        # Verify bit-identical rejection on PyTorch path when torch is installed
        try:
            import torch  # type: ignore
        except ImportError:
            return
        bids_t = torch.tensor([0, 0], dtype=torch.int64)
        rp_t = torch.tensor([4096.0, 4096.0], dtype=torch.float64)
        rn_t = torch.tensor([-4096.0, -4096.0], dtype=torch.float64)
        with self.assertRaises(ValueError):
            gesb_z_compose_torch([rp_t] * 6 + [rn_t], bids_t, num_blocks=1, quantum_bits=16)

    def test_02_safe_serve_hereditary_asymmetric_base_overflow_rejected_upfront(self) -> None:
        bank = ExactCompositionalBank(vocab_size=1, quantum_bits=12)
        d_pos = np.array([1 << 61], dtype=np.int64)
        d_neg = np.array([-(1 << 61)], dtype=np.int64)
        bank.enroll(
            ExactCompositionalSkill(
                skill_id="s_pos",
                lane=SkillLane.CONTENT,
                gate_fn=lambda _q: True,
                delta_z_fn=lambda _q: d_pos,
            )
        )
        bank.enroll(
            ExactCompositionalSkill(
                skill_id="s_neg",
                lane=SkillLane.CONTENT,
                gate_fn=lambda _q: True,
                delta_z_fn=lambda _q: d_neg,
            )
        )
        # base_z = 7 * 2^60 -> base_z + (d_pos + d_neg) fits, but base_z + P = 9 * 2^60 > 2^63 - 1!
        base_f = np.array([(2.0**51) * 0.875], dtype=np.float64)
        ref = np.zeros(1, dtype=np.float32)
        with self.assertRaises(ValueError):
            bank.safe_serve(base_f, "q", ref)

    def test_03_continual_ttt_gdpr_payload_scrub_and_strict_ologt_mode(self) -> None:
        rng = np.random.default_rng(202607)
        X = rng.standard_normal((64, 32))
        Y = rng.standard_normal((64, 32))

        # Mode A (default retain_audit_events=True): scrubs erased payloads to None in RAM
        ctrl_audit = ContinualTTTSession(d_model=32, d_key=8, d_val=8, retain_audit_events=True)
        ctrl_audit.ingest_batch(X[:32], Y[:32], span_id="user_a")
        ctrl_audit.ingest_batch(X[32:], Y[32:], span_id="user_b")
        ctrl_audit.excise_span("user_a")
        self.assertTrue(all(ev is None for ev in ctrl_audit._audit_events[:32]))
        self.assertTrue(all(ev is not None for ev in ctrl_audit._audit_events[32:]))
        hec = ctrl_audit.verify_hot_eq_cold(probe_queries=X[32:36])
        self.assertTrue(hec["passed"])
        self.assertEqual(hec["surviving_events"], 32)
        self.assertEqual(hec["erased_events"], 32)

        # Mode B (production retain_audit_events=False): strict O(s log T), zero audit payloads retained
        ctrl_fast = ContinualTTTSession(d_model=32, d_key=8, d_val=8, retain_audit_events=False)
        ctrl_fast.ingest_batch(X, Y, span_id="full_64")
        visits = ctrl_fast.excise_ranges([(0, 64)])
        self.assertEqual(visits, 1)
        self.assertEqual(len(ctrl_fast._audit_events), 0)
        self.assertEqual(len(ctrl_fast._erased_positions), 0)

    def test_04_lemma_cpp_extreme_logits_fp64_stable_and_support_mass_conserved(self) -> None:
        # Fable 5.2 Attack 2b extreme logits: z_S = (90, 90), outside = 0 (naive FP32 exp(90) -> NaN!)
        z = np.zeros(1000, dtype=np.float64)
        z[0] = 90.0
        z[1] = 90.0
        d = np.array([1.0, 0.0], dtype=np.float64)
        out, drift = support_split(z, [0, 1], d, lock=True)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLess(abs(drift), 1e-13)
        p_base = soft(z)
        p_lock = soft(out)
        # Support mass sum_{i in S} p_i is conserved identically
        self.assertAlmostEqual(float(p_base[0] + p_base[1]), float(p_lock[0] + p_lock[1]), places=14)

        out_b, drift_b = apply_lemma_cpp_batch(z[None, :], [0, 1], d[None, :], lock=True)
        self.assertTrue(np.all(np.isfinite(out_b)))
        self.assertLess(float(np.max(np.abs(drift_b))), 1e-13)

    def test_05_promoted_18th_lean_module_45_theorems_zero_escape_hatches(self) -> None:
        lf = REPO_ROOT / "lean" / "JubileeCrossProofVerified.lean"
        self.assertTrue(lf.exists())
        raw = lf.read_text(encoding="utf-8")
        # Strip comments
        clean = re.sub(r"/-[\s\S]*?-/|--[^\n]*", "", raw)
        self.assertEqual(re.findall(r"\b(sorry|axiom|native_decide|implemented_by)\b", clean), [])
        decls = re.findall(r"(?m)^[ \t]*(theorem|lemma)\s+([A-Za-z0-9_']+)", clean)
        self.assertEqual(len(decls), 45)


if __name__ == "__main__":
    unittest.main()
