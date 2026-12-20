"""Offline unit & contract tests for Jubilee AI v8.0.0 (Operation Omega Optimality)."""

from __future__ import annotations

import ast
import itertools
import math
import pathlib
import random
import unittest

import numpy as np

import jubilee_ai as ja
from jubilee_ai.omega_optimality_v8 import (
    OMEGA_INVARIANTS,
    ChernoffWaldConstantOneRouter,
    DiscreteDelayedPlant,
    ExactORBellmanBlamePlanner,
    OmegaCanonicalLedger,
    OmegaSystemProfile,
    SegmentMonoidUndoTree,
    ShiryayevRobertsCUSUMDetector,
    TwoWallDelayedPlant,
    audit_lowdin_vs_qr_optimality,
    audit_proverbs30_escapes,
    audit_wire_release_gate,
    certified_shared_two_wall_brake,
    certify_omega_pareto_frontier,
    construct_width3_lattice12_column,
    discrete_kernel_peak,
    discrete_signed_clearance,
    discrete_viability_kernel_member,
    exact_two_wall_delayed_radius,
    fano_subspace_minimax_rate,
    forced_collision_disturbance_trajectory,
    strictly_dominates,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestV80OmegaOptimality(unittest.TestCase):
    def test_01_omega1_segment_monoid_tree_hot_eq_cold(self) -> None:
        # Non-commutative 2x2 integer matrices (Class II): exact ceil(log2 T) writes & Hot == Cold
        mats = [
            np.array([[1, i + 1], [0, 1]], dtype=np.int64)
            if i % 2 == 0
            else np.array([[1, 0], [i + 1, 1]], dtype=np.int64)
            for i in range(9)
        ]
        eye = np.eye(2, dtype=np.int64)
        tree = SegmentMonoidUndoTree(mats, eye, lambda a, b: a @ b)
        self.assertEqual(tree.height, 4)  # ceil(log2 9) = 4
        self.assertTrue(np.array_equal(tree.total_product(), tree.cold_product()))
        for idx in (3, 0, 8, 4):
            writes = tree.excise_index(idx)
            self.assertEqual(writes, 4)
            self.assertTrue(np.array_equal(tree.total_product(), tree.cold_product()))

    def test_02_omega2_fan_hoffman_lowdin_unique_and_width3_ring12(self) -> None:
        # Exact rational V8-M09/M10 non-orthogonal matrix where QR strictly loses & drifts under S_K
        mat = np.array([[4.0, 3.0], [3.0, 4.0], [0.0, 0.0]], dtype=np.float64)
        rep = audit_lowdin_vs_qr_optimality(mat, perm=[1, 0])
        self.assertFalse(rep.gram_is_diagonal)
        self.assertTrue(rep.lowdin_strictly_beats_qr)
        self.assertLess(rep.gap_identity_residual, 1e-12)
        self.assertLess(rep.lowdin_perm_max_err, 1e-13)
        self.assertGreater(rep.qr_perm_max_err, 0.1)
        self.assertLess(rep.lowdin_gram_identity_err, 1e-14)

        # Diagonal Gram -> QR equals Lowdin
        diag_m = np.array([[3.0, 0.0], [0.0, 5.0], [0.0, 0.0]], dtype=np.float64)
        rep_d = audit_lowdin_vs_qr_optimality(diag_m, perm=[1, 0])
        self.assertTrue(rep_d.gram_is_diagonal)
        self.assertFalse(rep_d.lowdin_strictly_beats_qr)
        self.assertLess(abs(rep_d.fan_hoffman_gap_exact), 1e-12)

        # V8-M11 width-3 lattice 12-ring exact margin >= 2
        ring12, weights, heads, bias = construct_width3_lattice12_column()
        self.assertEqual(weights.shape, (3, 2))
        scores = np.maximum(ring12 @ weights.T, 0) @ heads + bias
        signs = np.array([1 if i % 2 == 0 else -1 for i in range(12)], dtype=np.int64)
        self.assertGreaterEqual(int(np.min(signs * scores)), 2)

    def test_03_omega3_chernoff_wald_constant1_and_safety_ood(self) -> None:
        ids = [f"tax_{i:02d}" for i in range(13)]
        router = ChernoffWaldConstantOneRouter(ids, flip_prob=0.15, alpha=1e-4, max_probes=250)
        # Unconditional SAFETY veto
        veto_res = router.route(lambda _: 1, safety_veto=True)
        self.assertTrue(veto_res.safety_blocked)
        self.assertEqual(veto_res.probes_used, 0)
        self.assertIsNone(veto_res.selected_id)

        # OOD null detector triggers clean abstention
        ood_res = router.route(lambda s: 1 if "tax_04" in s else 0, ood_null_detector=lambda _: True)
        self.assertTrue(ood_res.abstained_ood)
        self.assertIsNone(ood_res.selected_id)

        # Noisy channel constant-1 asymptotic slope check across alpha in {1e-2, 1e-6}
        def _run_alpha(alpha_val: float, seed: int) -> tuple[int, float]:
            r_local = ChernoffWaldConstantOneRouter(ids, flip_prob=0.15, alpha=alpha_val, max_probes=250)
            rng = random.Random(seed)
            hits = 0
            total_p = 0
            for trial in range(60):
                true_id = ids[trial % len(ids)]

                def oracle(qset, _tid=true_id):
                    truth = 1 if _tid in qset else 0
                    return (1 - truth) if rng.random() < 0.15 else truth

                res = r_local.route(oracle)
                if res.selected_id == true_id:
                    hits += 1
                total_p += res.probes_used
            return hits, total_p / 60.0

        hits_hi, mean_hi = _run_alpha(1e-2, 20261215)
        hits_lo, mean_lo = _run_alpha(1e-6, 20261216)
        self.assertGreaterEqual(hits_hi, 58)
        self.assertEqual(hits_lo, 60)
        # Slope d(E[tau]) / d(log(1/alpha)) matches exact 1 / D* within <= 1.15x (V8-M13/M15!)
        delta_theory = math.log(1e4) / router.d_star
        emp_slope_ratio = (mean_lo - mean_hi) / delta_theory
        self.assertGreater(emp_slope_ratio, 0.85)
        self.assertLess(emp_slope_ratio, 1.15)

    def test_04_omega4_fano_subspace_rate_and_wire_release_gate(self) -> None:
        r1 = fano_subspace_minimax_rate(rank_r=2, dim_p=10, n_tenants=320, mu_gdp=0.15)
        r2 = fano_subspace_minimax_rate(rank_r=2, dim_p=10, n_tenants=640, mu_gdp=0.15)
        self.assertAlmostEqual(r1 / r2, 2.0, places=9)
        ok, code = audit_wire_release_gate(b"\x00" * 37, {"epoch": 3})
        self.assertTrue(ok)
        self.assertEqual(code, "PASS_ZERO_BIT_WIRE_ONLY")
        bad_ok, bad_code = audit_wire_release_gate(b"\x00" * 37, {"commitment_sha256": "abcd"})
        self.assertFalse(bad_ok)
        self.assertIn("SIDE_FIELD_LEAK_BLOCKED", bad_code)

    def test_05_omega5_sr_cusum_late_change_hot_eq_cold_and_opt200_15(self) -> None:
        # Late-change T_0 = 5000 noise + genuine shift
        rng = np.random.default_rng(20261215)
        det = ShiryayevRobertsCUSUMDetector(arl_budget_b=1e6)
        pre_noise = rng.normal(loc=0.0, scale=1.0, size=5000)
        # Log-likelihood ratio for N(1.5, 1) vs N(0, 1): 1.5*x - 1.125
        for i, x in enumerate(pre_noise):
            st = det.ingest_episode("cand_alpha", f"pre_{i}", 1.5 * float(x) - 1.125)
            self.assertFalse(st.born)
        post_signal = rng.normal(loc=1.5, scale=1.0, size=40)
        born_delay = None
        for j, x in enumerate(post_signal):
            st = det.ingest_episode("cand_alpha", f"post_{j}", 1.5 * float(x) - 1.125)
            if st.born and born_delay is None:
                born_delay = j + 1
        self.assertIsNotNone(born_delay)
        self.assertLessEqual(born_delay, 25)

        # Associative max-plus blocked scan == serial CUSUM exactly
        ticks = [int(round((1.5 * float(x) - 1.125) * det.TICK_SCALE)) for x in list(pre_noise[:200]) + list(post_signal[:20])]
        serial = 0
        for tk in ticks:
            serial = max(0, serial + tk)
        self.assertEqual(det.blocked_maxplus_cusum(ticks, block_size=17), serial)

        # Mandatory V7-M29 guard: excising negative episodes never manufactures a birth
        gdet = ShiryayevRobertsCUSUMDetector(arl_budget_b=100.0)
        gdet.ingest_episode("c1", "e1", 3.0)
        gdet.ingest_episode("c1", "e2", -5.0)
        gdet.ingest_episode("c1", "e3", 3.0)
        self.assertFalse(gdet.status("c1").born)
        gdet.excise_episode("e2")
        self.assertFalse(gdet.status("c1").born)  # V7-M29 guard blocks spurious birth!

        # Hot == Cold un-birth on excising post-change support
        hot_d = ShiryayevRobertsCUSUMDetector(arl_budget_b=100.0)
        cold_d = ShiryayevRobertsCUSUMDetector(arl_budget_b=100.0)
        eps = [("e1", 2.0), ("e2", 3.5), ("e3", -0.5), ("e4", 1.0)]
        for eid, llr in eps:
            hot_d.ingest_episode("c", eid, llr)
        self.assertTrue(hot_d.status("c").born)
        hot_d.excise_episode("e2")
        for eid, llr in eps:
            if eid != "e2":
                cold_d.ingest_episode("c", eid, llr)
        self.assertFalse(hot_d.status("c").born)
        self.assertEqual(hot_d.digest(), cold_d.digest())

        # Exact OR-Bellman OPT(200, 2) = 15 across sampled + boundary pairs
        skills = [f"skill_{i:03d}" for i in range(200)]
        planner = ExactORBellmanBlamePlanner(skills)
        self.assertEqual(planner.optimal_depth, 15)
        test_pairs = [(0, 1), (0, 199), (4, 15), (99, 100), (198, 199), (17, 143), (52, 187)]
        for u, v in test_pairs:
            true_pair = (skills[u], skills[v])
            rep = planner.localize_exact_pair(lambda pool, _tp=true_pair: (_tp[0] in pool) or (_tp[1] in pool))
            self.assertEqual(rep.localized_pair, true_pair)
            self.assertLessEqual(rep.rollouts_used, 15)
            self.assertEqual(rep.optimal_budget_opt, 15)
            self.assertTrue(rep.d_serve_unmutated)

    def test_06_omega6_delayed_cbf_viability_razor_and_grand_pareto(self) -> None:
        # Continuous two-wall exact radius (V8-M32 witness: 7857/12500 = 0.62856)
        plant = TwoWallDelayedPlant(wall_h=1.0, delay_t=0.02, pre_accel_a=2.0, disturbance_d=1.0, actuator_u=6.0)
        rad = exact_two_wall_delayed_radius(plant, q0=0.5, v0=1.0)
        self.assertAlmostEqual(rad, 7857.0 / 12500.0, places=12)
        witness = forced_collision_disturbance_trajectory(plant, q0=0.5, v0=1.0)
        self.assertAlmostEqual(witness["peak_time_s"], 0.228, places=9)
        brake_cmd = certified_shared_two_wall_brake(plant, v_engaged=1.04, disturbance_w=1.0)
        self.assertAlmostEqual(brake_cmd, -6.0, places=9)

        # Pure-integer discrete kernel razor witness (V8-M31: A=3, W=1, d=2, (0,2) -> peak 38)
        dplant_in = DiscreteDelayedPlant(actuator_a=3, disturbance_w=1, delay_steps=2, wall_qmax=38)
        dplant_out = DiscreteDelayedPlant(actuator_a=3, disturbance_w=1, delay_steps=2, wall_qmax=37)
        self.assertEqual(discrete_kernel_peak(dplant_in, 0, 2), 38)
        self.assertTrue(discrete_viability_kernel_member(dplant_in, 0, 2))
        self.assertEqual(discrete_signed_clearance(dplant_in, 0, 2), 0)
        self.assertFalse(discrete_viability_kernel_member(dplant_out, 0, 2))
        self.assertEqual(discrete_signed_clearance(dplant_out, 0, 2), -1)

        # Grand 7-Axis Pareto Certificate + 4 Proverbs 30 Escapes
        all_inv = frozenset(OMEGA_INVARIANTS)
        lb = (1.0, 0.0, 4.0, 0.0, 15.0, 294.0, 0.0)
        j8 = OmegaSystemProfile("JubileeV8", (1, 1, 1), lb, all_inv)
        padded = OmegaSystemProfile("PaddedCompetitor", (1, 1, 1), (2.0, 0.0, 4.0, 0.0, 15.0, 294.0, 0.0), all_inv)
        esc_relax = OmegaSystemProfile(
            "Wire293Relaxed", (1, 1, 1), (1.0, 0.0, 4.0, 0.0, 15.0, 293.0, 0.0), all_inv - {"exact_wire_no_drift"}
        )
        esc_base = OmegaSystemProfile("StrongerBase", (2, 1, 1), (0.0, 0.0, 4.0, 0.0, 15.0, 294.0, 0.0), all_inv)
        cert = certify_omega_pareto_frontier(j8, lb, competitors=[padded, esc_relax, esc_base])
        self.assertTrue(cert.jointly_sharp)
        self.assertTrue(cert.all_seven_invariants_hold)
        self.assertTrue(cert.non_dominated_in_frame)
        self.assertTrue(strictly_dominates(esc_relax, j8))
        self.assertEqual(audit_proverbs30_escapes(esc_relax, j8), ("relaxed_exact_invariant",))
        self.assertEqual(audit_proverbs30_escapes(esc_base, j8), ("stronger_frozen_base",))

        # OmegaCanonicalLedger k! invariance & Hot == Cold
        items = [("k1", 10), ("k2", 20), ("k3", 30)]
        digs = set()
        for perm in itertools.permutations(items):
            led = OmegaCanonicalLedger()
            for k, v in perm:
                led.enroll(k, v)
            digs.add(led.live_digest())
        self.assertEqual(len(digs), 1)
        hot_l = OmegaCanonicalLedger()
        cold_l = OmegaCanonicalLedger()
        for k, v in items:
            hot_l.enroll(k, v)
        hot_l.excise("k2")
        self.assertFalse(hot_l.enroll("k2", 999))  # Sticky C*
        for k, v in items:
            if k != "k2":
                cold_l.enroll(k, v)
        self.assertEqual(hot_l.live_digest(), cold_l.live_digest())

    def test_07_v80_version_zero_asserts_and_lazy_isolation(self) -> None:
        self.assertEqual(ja.__version__, "10.3.3")
        src_p = REPO_ROOT / "src" / "jubilee_ai" / "omega_optimality_v8.py"
        tree = ast.parse(src_p.read_text(encoding="utf-8"), filename=str(src_p))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], f"assert found in omega_optimality_v8.py: {asserts}")


if __name__ == "__main__":
    unittest.main()
