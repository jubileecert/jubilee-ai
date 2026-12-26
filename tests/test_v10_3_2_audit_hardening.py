"""Regression tests for Jubilee AI v10.3.2 upstream audit hardening."""
from __future__ import annotations

import hashlib
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from jubilee_ai import continual_rl_safety_v5 as v5  # noqa: E402
from jubilee_ai import integer_retrieval as ir  # noqa: E402
from jubilee_ai import splice_radix as sr  # noqa: E402
from jubilee_ai._ed25519 import ed25519_public_key  # noqa: E402


class TestV1032AuditHardening(unittest.TestCase):
    def test_10_01_calibration_rejects_q_plus_1_negative(self):
        # Audit #10-01 / #14-04: Q30 dot can round to Q + 1; calibration must yield Q + 2 and abstain!
        for mode in ("int64", "dgemv_f64"):
            r = ir.TwoStageKeyHashArgusRouter(2, scan_mode=mode)
            r.enroll_skill("A", [1, 1], query_keys=("arm",))
            r.enroll_skill("B", [1, -1], query_keys=("arm",))
            r.enroll_skill("C", [0, -1], query_keys=("other",))
            neg = [1000000, 1000001]
            floor = r.calibrate_ood_floor([neg], percentile_bps=10000, apply=True)
            self.assertEqual(floor, ir.Q + 2)
            dec = r.route("arm", query_embedding=neg)
            self.assertIsNone(dec.skill_id)
            self.assertEqual(dec.stage, "abstain_ood")

    def test_10_02_margin_gate_retains_negative_q_minus_1_runner_up(self):
        # Audit #10-02 / #14-05: runner-up at -Q - 1 must not be dropped before margin check!
        for mode in ("int64", "dgemv_f64"):
            r = ir.TwoStageKeyHashArgusRouter(2, ood_floor_q36=0, min_margin_q36=ir.Q + 2, scan_mode=mode)
            r.enroll_skill("A", [1, -1], query_keys=("arm",))
            r.enroll_skill("B", [-1, -1], query_keys=("arm",))
            dec = r.route("arm", query_embedding=[1, 1])
            self.assertIsNone(dec.skill_id)
            self.assertEqual(dec.stage, "abstain_ood")
            self.assertEqual(dec.margin_q36, ir.Q + 1)

    def test_10_03_defaults_read_inside_lock(self):
        # Audit #10-03 / #13-01 / #14-06: verify route reads defaults under lock
        import inspect

        src = inspect.getsource(ir.TwoStageKeyHashArgusRouter.route)
        lock_pos = src.index("with self._lock, self.cstar._lock:")
        floor_read_pos = src.index("self._ood_floor_q36")
        margin_read_pos = src.index("self._min_margin_q36")
        self.assertGreater(floor_read_pos, lock_pos)
        self.assertGreater(margin_read_pos, lock_pos)

    def test_a09_f02_splice_verify_defaults_to_strict_domain_tag(self):
        seed = bytes(range(32))
        pub = ed25519_public_key(seed)
        cfg = hashlib.sha256(b"cfg").digest()
        k = sr.splice_key("s1")
        v = hashlib.sha256(b"v1").digest()
        live = sr.splice_cold([sr.splice_tip(k, v, 0)])
        env, _, _ = sr.build_dual_tree_deletion_proof(
            config_digest=cfg,
            seq=1,
            old_live_tree=live,
            old_dead_tree=None,
            key_int=k,
            seed32=seed,
            domain_tag=b"FOREIGN-PROTOCOL-V99\x00",
        )
        # Default verify MUST reject foreign domain tag!
        self.assertFalse(sr.verify_dual_tree_deletion_proof(env.to_bytes(), public_key=pub))
        # Explicit expected_domain_tag still succeeds
        self.assertTrue(
            sr.verify_dual_tree_deletion_proof(
                env.to_bytes(), public_key=pub, expected_domain_tag=b"FOREIGN-PROTOCOL-V99\x00"
            )
        )

    def test_20_02_04_cayley_complex_and_ill_conditioned_rejected(self):
        with self.assertRaises(ValueError):
            v5.paired_relu(np.array([1.0 + 2.0j]))
        with self.assertRaises(ValueError):
            v5.paired_relu(np.zeros((1, 0)))
        # Extreme 2^54 skew gives Gram error 8.0 -> must raise ValueError!
        big_skew = float(2**54) * np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
        with self.assertRaises(ValueError):
            v5.cayley_orthogonal_step(np.eye(3), big_skew, eta=1.0)
        # eta == 0.0 with max float skew must cleanly return copy of W without overflow
        max_f = sys.float_info.max
        res = v5.cayley_orthogonal_step(np.eye(2), max_f * np.array([[0.0, -1.0], [1.0, 0.0]]), eta=0.0)
        self.assertTrue(np.array_equal(res, np.eye(2)))

    def test_20_09_bellman_small_gap_and_huge_horizon(self):
        # Exact answer is 1.0 (not 0.0!)
        val1 = v5.moving_target_bellman_bound(float(2**55), 1.0, float(2**-55), 0.0, 0.0, 1)
        self.assertAlmostEqual(val1, 1.0, places=12)
        # Exact answer at n = 2**1024 is ~0.16568 (not 0.0!)
        val2 = v5.moving_target_bellman_bound(1.0, 1e-308, 0.0, 0.0, 0.0, 2**1024)
        self.assertGreater(val2, 0.16)
        self.assertLess(val2, 0.17)

    def test_20_10_gain_shrinker_resets_on_zero_command_inconsistency(self):
        sh = v5.OnlineGainIntervalShrinker(2, 6, sensor_e=2, disturb_d=1)
        self.assertEqual(sh.update(10, 20, 91), (4, 4))
        # |6 - 0| = 6 > slack = 5 -> must reset to (2, 6)!
        self.assertEqual(sh.update(0, 0, 6), (2, 6))

    def test_20_11_filter_action_rejected_reading_does_not_credit_tank(self):
        sh = v5.ComposedM49M14SafetyShield(initial_tank=0)
        with self.assertRaises(ValueError):
            sh.filter_action(643, 0, fill=1)
        self.assertEqual(sh.ledger, (0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
