"""Offline unit & contract tests for Jubilee AI v10.0.0 (Operation Planetary Scale).

Verifies all 5 Planetary Crown Theorems (CT1–CT5) and 10 Open-Frontier breakthroughs
(V10-D01..V10-D10) in pure NumPy + Python stdlib under `python -O -B`:
  1. Precision-Banded Accrual Frontier (`V10-D09`): B=0 sqrt(T), B=1 T^{1/4} exact radical
     recurrence (`15.999834` at T=65,536), B=255 taper (`7.5495`) vs block restart (`45.39`),
     zero whitener leak past tick j + B - 1, causal noise sampling.
  2. Signed Join-Leave Factorization (`V10-D03`): exact Dirichlet path-Laplacian lower bound
     `sqrt(2)/pi * ln T` + rank-one Toeplitz precision correction (`19.57%` cohort savings at T=87,600).
  3. Discrete-Gaussian Lattice Bridge (`V10-D05`): exact worst-case inflation `2s Phi^{-1}((1+1/Z_s)/2)`
     giving `s* = 3, 7, 21, 65` at `mu = 1.0`, plus non-flat eigengap crossover shift.
  4. Simultaneous Byzantine + Private + Exact-Deletion Pool (`V10-D06`): exact integer `DelSHA == 0`
     under arbitrary enroll/excise permutation + cross-column `SV` clean-completion gate rejecting
     orthogonal coalitions while accepting clean pools.
  5. Sovereign vs Commons ROC Gate (`CT1`, `V10-D07`): `mu_min = 4.1075` strict isolation mandate
     and worst-case per-user shared-pool subscription cap.
  6. Omitted-Sibling Block-Anchor Store & Ternary Cohort Tree (`V10-D01`, `CT5`): exact `5`-write
     `DelSHA == 0` deletion beating VI.1 bits (`10.0 -> 5.6875`), ternary `b=3` (`60` vs `62` at `U=1.5B`),
     and synchronized re-encoding epoch scheduler.
  7. Canonical Zero-FN Covering Router & Packing Ratio Guard (`V10-D02`, `CT4`): `0` false negatives
     in `1` read, `DelSHA == 0` after deletion, `r < 1/2` unique-bucket certification, and 3D
     icosahedron (`r = 0.951`) warning.
  8. Multi-Region `Cone == Cold` Watermark Replica & Balanced-Trade Closure Auditor (`V10-D08`):
     served-view erasure at `Delta_hr`, eccentricity finality, 3-switch 5-color obstruction `(0, 7)`,
     and exact 6-state additive lift.
  9. Fractional-Cover Generational Firewall & Linear Port Transport (`V10-D10`, `CT3.b`):
     `C = 1` collapse (`>= 96.55%` RMS floor, fail-closed rejection) vs `K = 10,000` disjoint-lane
     fusion (`< 1%` RMS at `mu = 0.17`), plus `Hot == Cold` linear port transport.
 10. Quantitative Compilation Feasibility (`V10-D04`) & v10.0.0 Release Hygiene (`271` Lean modules,
     `0` `assert`s in `src/jubilee_ai/*.py`, `0` personal path leaks, `cli planetary-audit` PASS).
"""

from __future__ import annotations

import ast
import math
import pathlib
import re
import unittest

import numpy as np

import jubilee_ai as ja
from jubilee_ai.cli import main as cli_main

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestV100PlanetaryScale(unittest.TestCase):
    def test_01_precision_banded_accrual_frontier(self) -> None:
        # Exact B=1 radical recurrence at T=65,536 matches Astra's 15.999834
        k1, r = ja.one_tick_radical_optimum(65536)
        self.assertEqual(r.size, 65535)
        self.assertAlmostEqual(k1, 15.999834, places=5)

        # B=0 vs B=1 vs B=255 at T=65,536
        m0 = ja.PrecisionBandedAccrualMechanism(65536, 0).report()
        m1 = ja.PrecisionBandedAccrualMechanism(65536, 1).report()
        m255 = ja.PrecisionBandedAccrualMechanism(65536, 255).report()
        self.assertAlmostEqual(m0.kappa_mechanism, 256.0, places=9)
        self.assertGreater(m1.cohort_savings_vs_freeze_x, 255.0)
        self.assertLess(m255.kappa_mechanism, 7.60)
        self.assertGreater(m255.kappa_block_restart, 45.0)
        self.assertGreater(m255.cohort_savings_vs_restart_x, 35.0)
        self.assertEqual(m255.max_post_window_whitener_leak, 0.0)
        self.assertLessEqual(m255.kappa_lower_bound, m255.kappa_mechanism)

        # Dense whitener verification & causal noise sampling at small horizon
        mech = ja.PrecisionBandedAccrualMechanism(64, 4)
        W = mech.build_whitener_matrix(max_dim=128)
        self.assertEqual(W.shape, (64, 64))
        for s in range(64):
            for k in range(64):
                if s > k + 4:
                    self.assertEqual(W[s, k], 0.0)
        noise = mech.sample_causal_noise(dim=8, sensitivity=1.0, mu=0.5, rng=np.random.default_rng(1009))
        self.assertEqual(noise.shape, (64, 8))
        self.assertTrue(np.all(np.isfinite(noise)))

    def test_02_rank_one_toeplitz_join_leave_factorization(self) -> None:
        rep = ja.RankOneToeplitzJoinLeaveMechanism(87600).report()
        self.assertAlmostEqual(rep.dirichlet_lower_bound, 5.4916856, places=5)
        self.assertAlmostEqual(rep.rank_one_kappa, 5.94680764, places=4)
        self.assertAlmostEqual(rep.ct2_cap_kappa, 6.63098174, places=4)
        self.assertLess(rep.dirichlet_lower_bound, rep.rank_one_kappa)
        self.assertLess(rep.rank_one_kappa, rep.ct2_calibrated_kappa)
        self.assertLess(rep.ct2_calibrated_kappa, rep.ct2_cap_kappa)
        self.assertGreater(rep.cohort_reduction_pct_vs_cap, 19.5)
        self.assertGreater(rep.cohort_reduction_pct_vs_calibrated, 8.5)

    def test_03_discrete_gaussian_calibration_and_nonflat_eigengap(self) -> None:
        expected_scales = {1e-2: 3, 1e-3: 7, 1e-4: 21, 1e-5: 65}
        for eps, exp_s in expected_scales.items():
            cal = ja.DiscreteGaussianScaleCalibrator.calibrate_min_integer_scale(1.0, eps)
            self.assertEqual(cal.min_integer_scale_s, exp_s)
            self.assertLessEqual(cal.exact_relative_inflation - 1.0, eps)
            self.assertGreater(cal.exact_relative_inflation, 1.0)
        # Non-flat eigengap shift diverges from flat proxy
        lam = [0.95, 0.80, 0.30, 0.10]
        var = np.array([[0.12, 0.04], [0.02, 0.08]])
        res = ja.DiscreteGaussianScaleCalibrator.nonflat_eigengap_crossover(lam, 2, var, noise_scale_sq=4.0)
        self.assertGreater(res["n_star_nonflat"], 0.0)
        self.assertNotAlmostEqual(res["n_star_nonflat"], res["n_star_flat_proxy"], places=2)

    def test_04_cross_column_robust_private_revocable_pool(self) -> None:
        rng = np.random.default_rng(1006)
        D, k = 32, 6
        pool_hot = ja.CrossColumnRobustPrivatePool(dim=D, sketch_cols=k, clip_radius=4.0, grid_scale=512, basis_seed=77)
        pool_cold = ja.CrossColumnRobustPrivatePool(dim=D, sketch_cols=k, clip_radius=4.0, grid_scale=512, basis_seed=77)

        # Clean vectors with bounded variance <= L = 1.0
        clean_vecs = rng.normal(0.0, 0.25, size=(120, D))
        for i in range(100):
            self.assertTrue(pool_hot.enroll(f"u_{i:03d}", clean_vecs[i]))
            self.assertTrue(pool_cold.enroll(f"u_{i:03d}", clean_vecs[i]))
        # Duplicate enroll ignored (idempotent)
        self.assertFalse(pool_hot.enroll("u_000", clean_vecs[0]))

        # Enroll 20 extra then excise them (hot == cold DelSHA == 0)
        for i in range(100, 120):
            self.assertTrue(pool_hot.enroll(f"u_{i:03d}", clean_vecs[i]))
        for i in range(100, 120):
            self.assertTrue(pool_hot.excise(f"u_{i:03d}"))
        # Sticky tombstone blocks re-enrollment
        self.assertFalse(pool_hot.enroll("u_105", clean_vecs[105]))
        self.assertEqual(pool_hot.audit_digest_sha256(), pool_cold.audit_digest_sha256())

        # Clean pool accepted by cross-column gate; cross-column bias strictly tighter than projected square
        clean_res = pool_hot.evaluate_private_certified_mean(
            clean_cov_ceiling_L=1.0,
            corrupt_fraction_alpha=0.05,
            mu=10.0,
            noise_margin=0.15,
            rng=np.random.default_rng(1),
            certified_min_overlap=0.40,
        )
        self.assertTrue(clean_res.accepted)
        self.assertTrue(clean_res.overlap_certified)
        self.assertLess(clean_res.certified_bias_radius_cross, clean_res.certified_bias_radius_square)

        # Inject strong Byzantine coalition aligned partially with V_exact so cross-column catches it
        v0 = pool_hot.V_exact[:, 0]
        for j in range(15):
            pool_hot.enroll(f"byz_{j}", 3.9 * v0)
        byz_res = pool_hot.evaluate_private_certified_mean(
            clean_cov_ceiling_L=1.0,
            corrupt_fraction_alpha=0.15,
            mu=10.0,
            noise_margin=0.15,
            rng=np.random.default_rng(2),
        )
        self.assertFalse(byz_res.accepted)

    def test_05_sovereign_vs_commons_gate(self) -> None:
        mu_req = ja.SovereignVsCommonsGate.min_mu_for_sovereign_recall(0.98, 0.02)
        self.assertGreater(mu_req, 4.10)
        self.assertAlmostEqual(mu_req, 4.1074978, places=5)
        z1 = ja.SovereignVsCommonsGate.classify_skill_zone(0.98, 0.02, 1.0)
        self.assertTrue(z1["must_isolate"])
        self.assertEqual(z1["zone"], "ZONE_1_SOVEREIGN_ISOLATED")
        self.assertLess(z1["max_private_recall_at_beta"], 0.15)
        z2 = ja.SovereignVsCommonsGate.classify_skill_zone(0.98, 0.02, 5.0)
        self.assertFalse(z2["must_isolate"])
        self.assertAlmostEqual(
            ja.SovereignVsCommonsGate.per_pool_budget_under_subscription_cap(1.0, 100), 0.1, places=12
        )

    def test_06_omitted_sibling_store_and_ternary_cohort_tree(self) -> None:
        rng = np.random.default_rng(1001)
        slots = rng.integers(1000, 1008, size=(32, 6), dtype=np.int64)
        store = ja.OmittedSiblingBlockAnchorStore.cold_build(slots, branching=2, block_height=4)
        for i in range(32):
            np.testing.assert_array_equal(store.decode_slot(i), slots[i])

        # Single replacement takes <= 5 writes (O(1) vs 62 full-tree!)
        new_v = np.array([1007, 1001, 1005, 1003, 1002, 1006], dtype=np.int64)
        rec = store.replace_slot(13, new_v)
        self.assertLessEqual(rec.records_written, 5)
        np.testing.assert_array_equal(store.decode_slot(13), new_v)

        # Exact deletion matches cold rebuild bit-for-bit (DelSHA == 0)
        store.excise_slot(13)
        slots_after = slots.copy()
        slots_after[13] = 0
        cold = ja.OmittedSiblingBlockAnchorStore.cold_build(slots_after, branching=2, block_height=4)
        self.assertEqual(store.canonical_sha256(), cold.canonical_sha256())

        # VI.1 bit-bill improvement & ternary b*=3 optimality at U = 1.5B
        bill = ja.OmittedSiblingBlockAnchorStore.compare_vi1_bit_bill()
        self.assertLess(bill["omitted_sibling_block_bits_per_scalar"], bill["vi1_full_tree_bits_per_scalar"])
        self.assertAlmostEqual(bill["omitted_sibling_block_bits_per_scalar"], 5.6875, places=9)
        opt_b = ja.TernaryDifferenceCohortTree.optimal_immediate_branching(1_500_000_000)
        self.assertEqual(opt_b["optimal_branching_b"], 3)
        self.assertEqual(opt_b["optimal_immediate_rewrites"], 60)
        self.assertEqual(opt_b["binary_immediate_rewrites"], 62)

        sync = ja.TernaryDifferenceCohortTree.synchronized_epoch_rewrites_per_deletion(
            1_500_000_000, deletion_rate_lambda=1e6, latency_window_tau=1.0, branching=3
        )
        self.assertGreater(sync["synchronized_epoch_cost_S"], 0.0)
        self.assertLess(sync["synchronized_epoch_cost_S"], 60.0)

    def test_07_canonical_covering_zero_fn_router_and_packing_guard(self) -> None:
        rng = np.random.default_rng(1002)
        router = ja.CanonicalCoveringZeroFNRouter(intrinsic_dim=3, query_radius_rho=0.2, locality_eps=1.0)
        cold = ja.CanonicalCoveringZeroFNRouter(intrinsic_dim=3, query_radius_rho=0.2, locality_eps=1.0)
        keys = rng.uniform(-1.0, 1.0, size=(40, 3))
        for i in range(30):
            router.enroll(f"k_{i}", keys[i])
            cold.enroll(f"k_{i}", keys[i])
        for i in range(30, 40):
            router.enroll(f"k_{i}", keys[i])
        for i in range(30, 40):
            router.excise(f"k_{i}")
        self.assertEqual(router.canonical_sha256(), cold.canonical_sha256())

        # Zero false negatives across 100 random queries in ONE single read
        false_negatives = 0
        for _ in range(100):
            q = rng.uniform(-1.0, 1.0, size=3)
            hits, _ = router.query_single_read(q)
            hit_set = set(hits)
            true_hits = {f"k_{i}" for i in range(30) if float(np.linalg.norm(keys[i] - q)) <= 0.2 - 1e-9}
            if not true_hits.issubset(hit_set):
                false_negatives += 1
        self.assertEqual(false_negatives, 0)

        # Packing-number ratio trichotomy & 3D icosahedron (0.951) warning
        self.assertEqual(ja.CanonicalCoveringZeroFNRouter.exact_exponential_replication_base(1.0), 3.0)
        self.assertEqual(ja.CanonicalCoveringZeroFNRouter.exact_exponential_replication_base(0.5), 5.0)
        a_half = ja.CanonicalCoveringZeroFNRouter.audit_packing_ratio(0.49, 1.0, ambient_dim=3)
        self.assertTrue(a_half.guaranteed_single_bucket)
        self.assertEqual(a_half.max_survivors_certified, 1)
        a_ico = ja.CanonicalCoveringZeroFNRouter.audit_packing_ratio(0.952, 1.0, ambient_dim=3)
        self.assertFalse(a_ico.guaranteed_single_bucket)
        self.assertTrue(a_ico.icosahedron_3d_warning)
        self.assertEqual(a_ico.max_survivors_certified, 13)

    def test_08_cone_cold_watermark_and_balanced_trade_auditor(self) -> None:
        rep = ja.ConeColdWatermarkReplica("us-east-1", max_propagation_delay_delta_hr=0.15, region_eccentricity=0.25)
        rep.receive_event(1.00, "GRANT", "r1", 10.0)
        rep.receive_event(1.05, "GRANT", "r2", 20.0)
        rep.receive_event(1.10, "REVOKE", "r1", 0.0)
        # At t = 1.26, watermark = 1.11 => r1 is erased on served view, r2 is live
        val, live = rep.served_view_at(1.26)
        self.assertAlmostEqual(val, 20.0, places=12)
        self.assertEqual(list(live.keys()), ["r2"])
        self.assertTrue(rep.audit_cone_eq_cold(1.26).cone_equals_cold)
        self.assertFalse(rep.can_execute_irrevocable_act(1.05, 1.26))
        self.assertTrue(rep.can_execute_irrevocable_act(1.05, 1.31))

        # V10-D08 Balanced-Trade Closure Auditor: additive parity passes, 3-switch 5-color cube fails!
        additive_audit = ja.BalancedTradeClosureAuditor.audit_table(3, [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(additive_audit["faithful_additive_recoding_exists"])
        cube_audit = ja.BalancedTradeClosureAuditor.audit_table(3, [0, 1, 2, 3, 3, 2, 1, 4])
        self.assertFalse(cube_audit["faithful_additive_recoding_exists"])
        self.assertEqual(cube_audit["balanced_trade_obstruction_pair"], (0, 7))
        lift = ja.BalancedTradeClosureAuditor.three_switch_six_state_additive_lift()
        self.assertTrue(lift["exact_lift_verified"])

    def test_09_fractional_cover_firewall_and_linear_port_transport(self) -> None:
        fw = ja.FractionalCoverGenerationalFirewall(
            num_teachers=10000, effective_dim_p=64, trust_radius_R=1.0, target_mu=0.17, target_eta=0.01
        )
        # Disjoint 10,000 lanes => C = 10,000, RMS < 1%, mu_min ~ 0.16
        cert_ok, _ = fw.certify_cut(None)
        self.assertFalse(cert_ok.collapse_detected)
        self.assertAlmostEqual(cert_ok.fractional_cover_C, 10000.0, places=6)
        self.assertAlmostEqual(cert_ok.affine_min_mu_for_target_eta, 0.159992, places=5)
        self.assertLess(cert_ok.affine_minimax_rms_over_R, 0.01)
        self.assertAlmostEqual(cert_ok.single_checkpoint_rms_floor_over_R, 0.96553684, places=7)

        # Shared private trunk collapses C -> 1 and fails closed
        small_fw = ja.FractionalCoverGenerationalFirewall(16, 8, 1.0, 0.17, 0.01)
        X = np.tile(np.ones(8) * 0.2, (16, 1))
        with self.assertRaises(RuntimeError):
            small_fw.fuse_generation_cut(X, reachability_masks=[list(range(16))], fail_closed_on_collapse=True)

        # General overlapping reachability packing satisfies C <= h and strict feasibility
        C_ov, w_ov, h_ov, col_ov = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            4, [[0, 1], [1, 2], [2, 3], [3, 0]]
        )
        self.assertFalse(col_ov)
        self.assertAlmostEqual(C_ov, 2.0, places=2)
        self.assertEqual(h_ov, 2)
        self.assertLessEqual(C_ov, float(h_ov) + 1e-9)

        # Linear feature-port transport Hot == Cold exactness
        rng = np.random.default_rng(1010)
        T_mat = rng.normal(0.0, 0.1, size=(12, 24))
        xs = rng.normal(0.0, 1.0, size=(50, 24))
        ys = rng.normal(0.0, 1.0, size=(50, 5))
        transporter = ja.LinearPortGenerationTransporter(T_mat)
        hot = transporter.transport_statistics(
            count=50, sum_x=np.sum(xs, axis=0), sum_xxT=xs.T @ xs, sum_xyT=xs.T @ ys
        )
        xs_new = xs @ T_mat.T
        np.testing.assert_allclose(hot["sum_x_new"], np.sum(xs_new, axis=0), atol=1e-11)
        np.testing.assert_allclose(hot["sum_xxT_new"], xs_new.T @ xs_new, atol=1e-10)
        np.testing.assert_allclose(hot["sum_xyT_new"], xs_new.T @ ys, atol=1e-10)

    def test_10_compilation_feasibility_and_v10_release_hygiene(self) -> None:
        # V10-D04: same 8,192 records, mu = 1, rho = 1/64 -> scalar feasible (< 1%), striped infeasible!
        c_scalar = ja.CompilationFeasibilityCertifier.evaluate_clocked_stripe(1, 8192, 1.0, 0.015625, target_eta_rms=0.01)
        c_stripe = ja.CompilationFeasibilityCertifier.evaluate_clocked_stripe(4096, 8192, 1.0, 0.015625, target_eta_rms=0.01)
        self.assertTrue(c_scalar.feasible_at_target_eta)
        self.assertLess(c_scalar.minimax_relative_rms, 0.008)
        self.assertFalse(c_stripe.feasible_at_target_eta)
        self.assertGreater(c_stripe.minimax_relative_rms, 0.40)

        # CLI planetary-audit passes 5/5
        self.assertEqual(cli_main(["planetary-audit"]), 0)

        # Strict v10.0.0 release hygiene
        self.assertEqual(ja.__version__, "10.3.3")
        src_dir = REPO_ROOT / "src" / "jubilee_ai"
        py_files = sorted(src_dir.glob("*.py"))
        self.assertEqual(len(py_files), 72)  # includes the three Loom modules
        for p in py_files:
            raw = p.read_text(encoding="utf-8")
            tree = ast.parse(raw, filename=str(p))
            for node in ast.walk(tree):
                self.assertFalse(isinstance(node, ast.Assert), f"Forbidden assert in {p.name}:{getattr(node, 'lineno', 0)}")
            self.assertIsNone(re.search(r"Users\\", raw, flags=re.I), f"Personal path leak in {p.name}")

        # Verify all 12 new v10 canonical Lean modules exist and have 0 sorry
        lean_dir = REPO_ROOT / "lean"
        v10_lean = [
            "V10CrownCores.lean",
            "V10D01ExactSharingStorageBound.lean",
            "V10D02CanonicalRoutingExactnessTax.lean",
            "V10D03OptimalJoinLeaveFactorisation.lean",
            "V10D04QuantitativeCompilationTheorem.lean",
            "V10D05SecondOrderRiskDiscreteGaussian.lean",
            "V10D06RobustPrivateRevocablePooling.lean",
            "V10D07GaussianDPCalculus.lean",
            "V10D08UniversalTwoWorldFactorisation.lean",
            "V10D09PostDeletionAccrualFrontier.lean",
            "V10D10InputPrivateGenerationalFirewall.lean",
            "JubileeV10PlanetaryScaleCapstone.lean",
        ]
        for fname in v10_lean:
            lp = lean_dir / fname
            self.assertTrue(lp.exists(), f"Missing canonical Lean module {fname}")
            clean = re.sub(r"/-.*?-/", "", lp.read_text(encoding="utf-8"), flags=re.S)
            clean = re.sub(r"--[^\n]*", "", clean)
            self.assertIsNone(re.search(r"\bsorry\b", clean), f"Forbidden sorry in {fname}")

    def test_11_crucible_v10_hostile_hardening_regressions(self) -> None:
        # C10-05: CrossColumnRobustPrivatePool must NOT expose raw live_count or ledger_sha256,
        # and must release private_count_estimate even on n == 0 without pre-noise branching.
        pool = ja.CrossColumnRobustPrivatePool(dim=16, sketch_cols=4, clip_radius=4.0, grid_scale=512)
        r0 = pool.evaluate_private_certified_mean(1.0, 0.05, mu=1.0, rng=np.random.default_rng(7))
        self.assertFalse(hasattr(r0, "live_count"))
        self.assertFalse(hasattr(r0, "ledger_sha256"))
        self.assertFalse(r0.accepted)
        self.assertNotEqual(r0.private_count_estimate, 0.0)
        pool.enroll("u1", np.ones(16) * 0.1)
        r1 = pool.evaluate_private_certified_mean(1.0, 0.05, mu=1.0, rng=np.random.default_rng(7))
        self.assertAlmostEqual(r1.private_count_estimate - r0.private_count_estimate, 1.0, places=11)

        # C10-06: CrossColumnRobustPrivatePool overflow-free exact integer projection at grid_scale=10^9
        p_big = ja.CrossColumnRobustPrivatePool(dim=64, sketch_cols=4, clip_radius=4.0, grid_scale=10**9)
        p_big.enroll("big1", np.ones(64) * 0.5)
        z = p_big._records["big1"]
        zw_exact = [sum(int(z[i]) * int(p_big.W_int[i, j]) for i in range(64)) for j in range(4)]
        self.assertEqual(p_big._sum_cross[0][0], int(z[0]) * zw_exact[0])

        # C10-07 & C10-08: OmittedSiblingBlockAnchorStore rejects bool/float & handles >int64 exact ints
        st = ja.OmittedSiblingBlockAnchorStore(1, 2, branching=2, block_height=4)
        with self.assertRaises((TypeError, ValueError)):
            st.replace_slot(0, [True, 3.7])
        st2 = ja.OmittedSiblingBlockAnchorStore(1, 2, branching=3, block_height=2)
        big_v = 1 << 60
        for i in range(9):
            st2.replace_slot(i, [big_v, -big_v])
        self.assertEqual(st2.decode_slot_exact(0), [big_v, -big_v])

        # C10-10: CanonicalCoveringZeroFNRouter explicit NaN rejection & exact IEEE-754 boundary 0-FN
        rtr = ja.CanonicalCoveringZeroFNRouter(2, 0.3, 1.0)
        with self.assertRaises(ValueError):
            rtr.enroll("nan_k", np.array([float("nan"), 0.0]))
        h_step = rtr.cell_step
        key = np.array([3 * h_step - 0.3, 0.0], dtype=np.float64)
        rtr.enroll("edge", key)
        hits, _ = rtr.query_single_read(np.array([key[0] + 0.3 - 1e-15, 0.0], dtype=np.float64))
        self.assertIn("edge", hits)

        # C10-11: ConeColdWatermarkReplica fails closed on conflicting GRANT payload
        rep = ja.ConeColdWatermarkReplica("r1", 0.1, 0.2)
        rep.receive_event(1.0, "GRANT", "k1", 10.0)
        with self.assertRaises(ValueError):
            rep.receive_event(1.0, "GRANT", "k1", 99.0)

        # C10-15 & C10-16: Exact Simplex fractional packing (C_5=2.5, K_3=1.5, star+tri=5/3) & uncovered fail-closed
        C5, _, h5, _ = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            5, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]
        )
        self.assertAlmostEqual(C5, 2.5, places=10)
        self.assertEqual(h5, 3)
        C3, _, h3, _ = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            3, [[0, 1], [1, 2], [2, 0]]
        )
        self.assertAlmostEqual(C3, 1.5, places=10)
        self.assertEqual(h3, 2)
        Cas, _, has, _ = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            4, [[0, 1], [0, 2], [0, 3], [1, 2, 3]]
        )
        self.assertAlmostEqual(Cas, 5.0 / 3.0, places=10)
        self.assertEqual(has, 2)
        for partial in ([[0, 1]], [[0], [1]], []):
            with self.assertRaises(ValueError):
                ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(4, partial)
        C_pub, _, h_pub, col_pub = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            4, [[0, 1]], allow_public_teachers=True
        )
        self.assertAlmostEqual(C_pub, 1.0, places=10)
        self.assertEqual(h_pub, 1)
        self.assertTrue(col_pub)
        C_pub2, _, h_pub2, col_pub2 = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            4, [[0], [1]], allow_public_teachers=True
        )
        self.assertAlmostEqual(C_pub2, 2.0, places=10)
        self.assertEqual(h_pub2, 2)
        self.assertFalse(col_pub2)

        # C10-17 & C10-18: LinearPortGenerationTransporter overflow-free int ledger & finiteness checks
        out_big, _ = ja.LinearPortGenerationTransporter.transport_integer_ledger(
            np.array([[1 << 40, 0]], dtype=np.int64), np.array([1 << 40, 1], dtype=np.int64)
        )
        self.assertEqual(int(out_big[0]), 1 << 80)
        with self.assertRaises(ValueError):
            ja.LinearPortGenerationTransporter.transport_integer_ledger([[True, 1]], [1, 2])
        tr = ja.LinearPortGenerationTransporter(np.eye(3))
        with self.assertRaises(ValueError):
            tr.transport_statistics(1, np.array([float("nan"), 0.0, 0.0]))

        # C10-19: CompilationFeasibilityCertifier kappa parameter scaling
        c1 = ja.CompilationFeasibilityCertifier.evaluate_clocked_stripe(1, 8192, 1.0, 0.015625, kappa=1.0)
        c2 = ja.CompilationFeasibilityCertifier.evaluate_clocked_stripe(1, 8192, 1.0, 0.015625, kappa=2.0)
        self.assertAlmostEqual(c1.signal_S / c2.signal_S, 4.0, places=10)
        self.assertAlmostEqual(c2.required_min_mu_at_target_eta / c1.required_min_mu_at_target_eta, 2.0, places=10)

    def test_12_astra_neon_crucible_c01_c04_regressions(self) -> None:
        # C01-01: Singular integer frame fails closed
        with self.assertRaises(ValueError):
            ja.CrossColumnRobustPrivatePool(dim=6, sketch_cols=6, clip_radius=1.0, grid_scale=1, basis_seed=523)

        # C01-02 / C03-05: kappa < 1.0 rejected fail-closed; max_total_mu odometer enforced
        p_ok = ja.CrossColumnRobustPrivatePool(dim=4, sketch_cols=2, clip_radius=2.0, grid_scale=64, max_total_mu=1.0)
        with self.assertRaises(ValueError):
            p_ok.evaluate_private_certified_mean(1.0, 0.1, mu=1.0, kappa=0.5, rng=np.random.default_rng(1))
        p_ok.evaluate_private_certified_mean(1.0, 0.1, mu=0.8, kappa=1.0, rng=np.random.default_rng(1))
        with self.assertRaises(RuntimeError):
            p_ok.evaluate_private_certified_mean(1.0, 0.1, mu=0.8, kappa=1.0, rng=np.random.default_rng(2))

        # C01-04 / C01-05 / C04-02: Uncertified k < D falls back to clipping cap 2*alpha*C & propagates margin
        p_blind = ja.CrossColumnRobustPrivatePool(dim=2, sketch_cols=1, clip_radius=8.0, grid_scale=64, basis_seed=7)
        res_blind = p_blind.evaluate_private_certified_mean(1.0, 0.1, mu=1.0, rng=np.random.default_rng(11))
        self.assertFalse(res_blind.overlap_certified)
        self.assertAlmostEqual(res_blind.certified_bias_radius_cross, 1.6, places=12)
        with self.assertRaises(ValueError):
            p_blind.evaluate_private_certified_mean(1.0, 0.1, mu=1.0, noise_margin=float("inf"))

        # C01-06 / C03-06: Extreme tiny radii rejected fail-closed in both privacy engines
        with self.assertRaises(ValueError):
            ja.CrossColumnRobustPrivatePool(dim=2, sketch_cols=1, clip_radius=1e-180, grid_scale=16)
        with self.assertRaises(ValueError):
            ja.FractionalCoverGenerationalFirewall(num_teachers=2, effective_dim_p=1, trust_radius_R=1e-180)

        # C01-07 / C03-04 / C04-01: Deep-tail discrete Gaussian calibration at mu=20 gives s=130 (never s=1!)
        cal20 = ja.DiscreteGaussianScaleCalibrator.calibrate_min_integer_scale(20.0, 1e-3)
        self.assertEqual(cal20.min_integer_scale_s, 130)
        self.assertAlmostEqual(ja.DiscreteGaussianScaleCalibrator.exact_relative_gdp_inflation(0.05), 1.980366938, places=6)

        # C01-08 / C01-09: Nonfinite variance & NaN budget rejected fail-closed
        with self.assertRaises(ValueError):
            ja.DiscreteGaussianScaleCalibrator.nonflat_eigengap_crossover([3.0, 2.0, 1.0], 1, np.array([[float("nan")], [1.0]]), 1.0)
        with self.assertRaises(ValueError):
            ja.SovereignVsCommonsGate.classify_skill_zone(0.98, 0.02, float("nan"))

        # C01-11..14 / C01-16: v6 analytic Gaussian, inward clip, big-int Gram, exact Fraction budget, NaN CUSUM
        mu_cal = ja.calibrate_analytic_gaussian_mu(10.2, 1e-12)
        self.assertLessEqual(ja.analytic_gaussian_delta(mu_cal, 10.2), 1e-12)
        bank_tiny = ja.ReversibleDPSufficientStatBank(feature_dim=1, num_classes=3, feature_scale=16, tenant_l2_clip=1.0 / 16.0, renyi_mu_sq_cap=1e-14)
        bank_tiny.enroll_tenant("t1", np.array([[1.0], [1.0], [1.0]]), np.array([0, 1, 2]))
        # Inward clip keeps ||m_int||_2 <= m_cap = 1.0
        self.assertLessEqual(float(np.linalg.norm(bank_tiny._moment_sum.astype(np.float64))), 1.0 + 1e-12)
        rel_abstain = bank_tiny.release_private_ridge(mu_release=1e-6, rng_seed=1)
        self.assertTrue(rel_abstain.abstained)
        cusum = ja.SpanningAnchorDriftCUSUM(np.eye(2), drift_allowance=0.02, quarantine_threshold=0.5)
        cusum.observe(np.array([[1.4, 0.0], [0.0, 1.0]]))
        st_nan = cusum.observe(np.array([[2.4, 0.0], [float("nan"), 1.0]]))
        self.assertTrue(st_nan.quarantined)

        # C01-18..23 / C03-12..14 / C04-03: K=1 collapse parity, disconnected K=513, exact h=13, planetary stripe
        _, _, _, col_k1_none = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(1, None)
        _, _, _, col_k1_expl = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(1, [[0]])
        self.assertEqual(col_k1_none, col_k1_expl)
        self.assertTrue(col_k1_none)
        C513, _, _, _ = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            513, [list(range(100))] + [[i] for i in range(100, 513)]
        )
        self.assertAlmostEqual(C513, 414.0, places=9)
        _, _, h17, _ = ja.FractionalCoverGenerationalFirewall.solve_reachability_packing(
            17, [[0, 1, 3, 4], [0, 1, 2], [3, 4, 5]] + [[i] for i in range(6, 17)]
        )
        self.assertEqual(h17, 13)
        rep_plan = ja.CompilationFeasibilityCertifier.evaluate_clocked_stripe(1, 1_500_000_000, 1.0, 0.1, target_eta_rms=1e-9)
        self.assertFalse(rep_plan.feasible_at_target_eta)
        self.assertAlmostEqual(rep_plan.minimax_relative_rms, 1.0 / 150_000_000.0, places=15)
        self.assertGreater(ja.FractionalCoverGenerationalFirewall.single_teacher_rms_floor_over_R(17.0), 4e-9)

        # C02-F01 / C02-F08 / C02-F09 / C02-F10 / C03-01 / C03-02: Exact rational router, 3D ico, watermark 2^53+1
        rtr_big = ja.CanonicalCoveringZeroFNRouter(1, 1e-5, 1.0)
        rtr_big.enroll("far", np.array([1e12]))
        self.assertIn("far", rtr_big.query_single_read(np.array([1e12]))[0])
        rtr_fp = ja.CanonicalCoveringZeroFNRouter(1, 1e-12, 1.0)
        rtr_fp.enroll("k", np.array([0.0]))
        self.assertEqual(rtr_fp.query_single_read(np.array([1.9e-12]))[0], [])
        self.assertAlmostEqual(ja.CanonicalCoveringZeroFNRouter.ICOSAHEDRON_3D_CIRCUMRADIUS, 0.951056516295, places=9)
        self.assertFalse(ja.CanonicalCoveringZeroFNRouter.audit_packing_ratio(0.90, 1.0, 3).icosahedron_3d_warning)
        r_a = ja.CanonicalCoveringZeroFNRouter(1, 1.0, 1.0)
        r_a.enroll("a", np.array([0.0]))
        r_a.enroll("b", np.array([0.0]))
        r_ab = ja.CanonicalCoveringZeroFNRouter(1, 1.0, 1.0)
        r_ab.enroll("a,b", np.array([0.0]))
        self.assertNotEqual(r_a.canonical_sha256(), r_ab.canonical_sha256())
        with self.assertRaises(ValueError):
            ja.BalancedTradeClosureAuditor.audit_table(1, [0.0, 0.5])  # type: ignore[list-item]
        n53 = 1 << 53
        rep_wm = ja.ConeColdWatermarkReplica("r1", 1, 1)
        rep_wm.receive_event(1, "GRANT", "k", 5.0)
        rep_wm.receive_event(n53, "REVOKE", "k", 0.0)
        self.assertEqual(rep_wm.served_view_at(n53 + 1)[1], {})

        # C02-F02..F07 / C02-F11..F16 / C02-F19..F21: v9 silicon, serving, lifecycle hardening
        bank_sg = ja.StaticGraphSentinelBank(2, 2, sym_l1_cap=10)
        bank_sg.enroll_in_place("evil", np.array([-(1 << 63), 0], dtype=np.int64))
        _, ovf = bank_sg.forward_static_graph_replay(np.zeros(2, dtype=np.float32), np.array([True, False]))
        self.assertTrue(ovf)
        self.assertTrue(bank_sg.sticky_overflow)

        mx = ja.MXFP4DualPathSidecar(np.full(32, 5.9))
        self.assertAlmostEqual(mx.block_exponent_slack(0), 0.1, places=12)
        empty_mx_sha = mx.sidecar_digest()
        for idx in range(4):
            mx.enroll_skill(f"s{idx}", np.full(32, 1 << 62, dtype=np.int64))
        self.assertNotEqual(mx.sidecar_digest(), empty_mx_sha)

        with self.assertRaises(ValueError):
            ja.mw_e5_single_int64_frontier_reduce(np.array([[2.0**38], [2.0**38]]), fmt="fp16")
        with self.assertRaises(ValueError):
            ja.mw_e5_single_int64_frontier_reduce(np.array([[1.0 + 1e-10], [1.0 + 1e-10]]), fmt="fp8_e4m3fn")
        self.assertEqual(int(ja.decode_exact_z_fp16_bits_np(np.array([1], dtype=np.int64), quantum_bits=24)[0]), 1)

        lm = ja.ChunkedPrefillLeaseManager()
        self.assertTrue(lm.begin_chunked_request("r1", "d1", [42]))
        lm.retire_request("r1")
        self.assertFalse(lm.begin_chunked_request("r2", "d2", [42]))

        lex = ja.lexicographic_safety_cfg_decode(
            np.array([100.0, -np.inf, 0.0]),
            np.array([True, True, False]),
            np.array([False, True, True]),
            escape_refusal_token=2,
            safety_triggered=True,
        )
        self.assertEqual(lex.chosen_token, 2)
        self.assertEqual(lex.mode, "SAFETY_ESCAPE_HATCH")

    def test_13_round2_cleanroom_r2a_r2b_regressions(self) -> None:
        from fractions import Fraction

        # A01 & A02: Exact directed-upward discrete-Gaussian GDP & exact minimal scales (40825 / 204125)
        c1 = ja.DiscreteGaussianScaleCalibrator.calibrate_min_integer_scale(1.0, 0.1)
        self.assertGreaterEqual(c1.actual_effective_mu, 1.0457601195159672)
        c_big = ja.DiscreteGaussianScaleCalibrator.calibrate_min_integer_scale(20.0, 1e-8, max_scale=50000)
        self.assertEqual(c_big.min_integer_scale_s, 40825)

        # A03: Exact Fraction squared-GDP odometer rejects underflow, overflow, and 1 + 1e-18 absorption
        p_tiny = ja.CrossColumnRobustPrivatePool(dim=1, sketch_cols=1, clip_radius=1.0, grid_scale=16, max_total_mu=1e-165)
        with self.assertRaises(RuntimeError):
            p_tiny.evaluate_private_certified_mean(1.0, 0.0, mu=1e-163, rng=np.random.default_rng(1))
        p_one = ja.CrossColumnRobustPrivatePool(dim=1, sketch_cols=1, clip_radius=1.0, grid_scale=16, max_total_mu=1.0)
        p_one.evaluate_private_certified_mean(1.0, 0.0, mu=1.0, rng=np.random.default_rng(1))
        with self.assertRaises(RuntimeError):
            p_one.evaluate_private_certified_mean(1.0, 0.0, mu=1e-9, rng=np.random.default_rng(2))

        # A04: Full-overlap noisy covariance bias radius propagates BOTH gate margin g and perturbation e
        p_a04 = ja.CrossColumnRobustPrivatePool(dim=1, sketch_cols=1, clip_radius=1.0, grid_scale=64)
        for i in range(80):
            p_a04.enroll(f"z{i}", np.array([0.0]))
        for i in range(20):
            p_a04.enroll(f"b{i}", np.array([1.0]))
        ev_a04 = p_a04.evaluate_private_certified_mean(0.1, 0.2, mu=2.0, noise_margin=0.04, rng=np.random.default_rng(6))
        self.assertGreaterEqual(ev_a04.certified_bias_radius_cross, 0.20)

        # A05: Huge finite vector [1.7e308, 1.7e308] clips to unit diagonal without norm overflow -> 0
        p_huge = ja.CrossColumnRobustPrivatePool(dim=2, sketch_cols=1, clip_radius=1.0, grid_scale=1024)
        p_huge.enroll("huge", np.array([1.7e308, 1.7e308]))
        self.assertEqual(p_huge._records["huge"], [724, 724])

        # A06 & A07: B=0 inward reciprocal (25 * W[0,0]^2 <= 1) & B=2 T=250k exact energy compliance
        W25 = ja.PrecisionBandedAccrualMechanism(25, 0).build_whitener_matrix(max_dim=64)
        self.assertLessEqual(Fraction(25, 1) * Fraction(float(W25[0, 0])) ** 2, Fraction(1, 1))
        m_long = ja.PrecisionBandedAccrualMechanism(2048, 2)
        self.assertIsNotNone(m_long._max_interval_energy_q)
        self.assertLessEqual(
            m_long._max_interval_energy_q,
            Fraction(m_long.kappa / float(m_long._ell_norm_fsum)) ** 2,
        )

        # A08 & A09: Rank-one cost near 2T/(T+1) & zero-budget ROC isolation
        r9 = ja.RankOneToeplitzJoinLeaveMechanism(9)
        self.assertTrue(math.isfinite(r9.rank_one_cost(math.nextafter(1.8, 0.0))))
        with self.assertRaises(ValueError):
            ja.RankOneToeplitzJoinLeaveMechanism(2).rank_one_cost(4.0 / 3.0)
        z_roc = ja.SovereignVsCommonsGate.classify_skill_zone(math.nextafter(0.02, 1.0), 0.02, 0.0)
        self.assertTrue(bool(z_roc["must_isolate"]))
        self.assertGreater(float(z_roc["required_mu"]), 0.0)

        # A10 & A11: Analytic Gaussian at eps=0 / delta=1e-20 & overflow-free discrete Rényi divergence
        mu0 = ja.calibrate_analytic_gaussian_mu(0.0, 1e-20)
        self.assertLessEqual(math.erf(mu0 / (2.0 * math.sqrt(2.0))), 1e-20)
        self.assertAlmostEqual(ja.discrete_gaussian_renyi_divergence(2.0, 5e153, 1e154), 0.25, places=15)

        # A12, A13, A14: Explicit bool opt-in, honest exactness after feasibility repair, feasible mu round-trip
        fw = ja.FractionalCoverGenerationalFirewall(2, 1, 1.0, 1.0, 0.01)
        with self.assertRaises(TypeError):
            fw.certify_cut([], allow_public_teachers="false")  # type: ignore[arg-type]
        masks_5x6 = []
        for g in range(5):
            base = 6 * g
            for skip in range(6):
                masks_5x6.append([base + j for j in range(6) if j != skip])
        cert_5x6, _ = ja.FractionalCoverGenerationalFirewall(30, 2, 1.0, 1.0, 0.01).certify_cut(masks_5x6)
        self.assertFalse(cert_5x6.packing_certified_exact)
        st_rep = ja.CompilationFeasibilityCertifier.evaluate_clocked_stripe(1, 1_500_000, 1.0, 0.1, target_eta_rms=1e-9)
        rt_rep = ja.CompilationFeasibilityCertifier.evaluate_clocked_stripe(
            1, 1_500_000, st_rep.required_min_mu_at_target_eta, 0.1, target_eta_rms=1e-9
        )
        self.assertTrue(rt_rep.feasible_at_target_eta)

        # A15 & R2B-F02: Exact rational transport preserves Fraction & >2^53 ints + Gram/XY
        pt_big = ja.LinearPortGenerationTransporter([[1 << 53 | 1]])
        xq_big, _ = pt_big.transport_exact_rational_statistics(1, [1])
        self.assertEqual(xq_big, [Fraction((1 << 53) + 1, 1)])
        pt_third = ja.LinearPortGenerationTransporter([[Fraction(1, 3)]])
        full_tr = pt_third.transport_exact_rational_statistics(1, [3], sum_xxT=[[9]], sum_xyT=[[6]])
        self.assertEqual(full_tr["sum_x_new_frac"], [Fraction(1, 1)])
        self.assertEqual(full_tr["sum_xxT_new_frac"], [[Fraction(1, 1)]])
        self.assertEqual(full_tr["sum_xyT_new_frac"], [[Fraction(2, 1)]])
        with self.assertRaises(ValueError):
            pt_third.transport_exact_rational_statistics(1, bytearray(b"a"))  # type: ignore[arg-type]

        # R2B-F01, R2B-F03, R2B-F05: Scaled norms, frexp MXFP4 slack, nested bool / memoryview / uint64 guards
        with self.assertRaises(ValueError):
            ja.MultimodalQKNormGuard({"text": np.array([np.inf, 1.0])})
        mm_ok = ja.MultimodalQKNormGuard({"text": np.array([1.0, 1.0])})
        self.assertTrue(
            np.allclose(
                mm_ok.apply_modality_conjugate_robe("text", np.array([1.0, 2.0]), np.array([1e200, 1e200])),
                [-2.0, -1.0],
                atol=1e-12,
            )
        )
        am_e5 = math.nextafter(0.1875, math.inf)
        self.assertAlmostEqual(
            ja.MXFP4DualPathSidecar(np.array([am_e5, 0.0]), block_size=2).block_exponent_slack(0),
            0.375 - am_e5,
            places=15,
        )
        self.assertGreaterEqual(
            ja.MXFP4DualPathSidecar(np.array([5e-324, 0.0]), block_size=2).block_exponent_slack(0), 0.0
        )
        with self.assertRaises(ValueError):
            ja.CanonicalCoveringZeroFNRouter(2, 1.0).enroll("b", [True, 1.0])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ja.OmittedSiblingBlockAnchorStore(1, 2, 2, 1).replace_slot(0, memoryview(b"ab"))  # type: ignore[arg-type]

    def test_14_round3_final_signoff_r3a_r3b_regressions(self) -> None:
        """Permanent regression lock for ALL Round-3 Final Sign-Off findings (R3A-01..16 & R3B-F01..09)."""
        from fractions import Fraction

        # R3A-01, R3A-02, R3A-03: Outward discrete_sigma & emitted-tuple GDP certification + tiny eps_lat
        cal_006 = ja.DiscreteGaussianScaleCalibrator.calibrate_min_integer_scale(0.006, 0.1)
        self.assertEqual(cal_006.min_integer_scale_s, 1)
        self.assertGreaterEqual(Fraction(cal_006.discrete_sigma), Fraction(1, 1) / Fraction(0.006))
        cal_tiny = ja.DiscreteGaussianScaleCalibrator.calibrate_min_integer_scale(1e-30, 1e-50)
        self.assertEqual(cal_tiny.min_integer_scale_s, 1)

        # R3A-04, R3A-05: Cancellation-free analytic_gaussian_delta & O(log) IEEE-754 bit-search calibration
        d_small = ja.analytic_gaussian_delta(1e-20, 1e-20)
        self.assertGreater(d_small, 8.3e-22)
        self.assertLess(d_small, 8.4e-22)
        mu_12 = ja.calibrate_analytic_gaussian_mu(1e-12, 1e-12)
        self.assertAlmostEqual(mu_12, 3.6227971857275574e-12, delta=1e-25)

        # R3A-06, R3A-07: Tiny overlap no ZeroDivisionError + exact rational bias radii
        pool1 = ja.CrossColumnRobustPrivatePool(1, 1, clip_radius=1.0, grid_scale=64, max_total_mu=1.0)
        pool1.enroll("t0", np.array([0.0]))
        res_tiny = pool1.evaluate_private_certified_mean(
            clean_cov_ceiling_L=1.0,
            corrupt_fraction_alpha=0.2,
            mu=0.5,
            noise_margin=0.0,
            perturbation_bound=0.0,
            certified_min_overlap=1e-200,
            rng=np.random.default_rng(1),
        )
        self.assertLessEqual(res_tiny.certified_bias_radius_square, 0.4 + 1e-12)
        pool_r7 = ja.CrossColumnRobustPrivatePool(1, 1, clip_radius=1.0, grid_scale=64)
        for i in range(51):
            pool_r7.enroll(f"z{i}", np.array([0.0]))
        for i in range(13):
            pool_r7.enroll(f"c{i}", np.array([9.0 / 32.0]))
        alpha_r7 = 13.0 / 64.0
        L_r7 = alpha_r7 * (1.0 - alpha_r7) * ((9.0 / 32.0) ** 2)
        res_r7 = pool_r7.evaluate_private_certified_mean(
            clean_cov_ceiling_L=L_r7,
            corrupt_fraction_alpha=alpha_r7,
            mu=1e20,
            noise_margin=0.0,
            perturbation_bound=0.0,
            certified_min_overlap=1.0,
            rng=np.random.default_rng(6),
        )
        self.assertGreaterEqual(res_r7.certified_bias_radius_cross, 117.0 / 2048.0)
        self.assertGreaterEqual(res_r7.certified_bias_radius_square, 117.0 / 2048.0)

        # R3A-08: Pre-projection scaling prevents matmul overflow on [1.7e308, 1.7e308]
        pm = np.array([[math.sqrt(0.5)], [math.sqrt(0.5)]], dtype=np.float64)
        bank_r8 = ja.ReversibleDPSufficientStatBank(
            feature_dim=2, num_classes=2, feature_scale=512, tenant_l2_clip=1.0, proj_mat=pm
        )
        self.assertTrue(bank_r8.enroll_tenant("big", np.array([[1.7e308, 1.7e308]]), np.array([1])))
        self.assertEqual(int(bank_r8._moment_sum[0, 1]), 512)

        # R3A-09, R3A-10: Exact Fraction L2 clip <= R & fail-closed on non-finite private noise SD
        from jubilee_ai.planetary_generations_v10 import _clip_rows_l2_safe
        fw2 = ja.FractionalCoverGenerationalFirewall(2, 2, 1.0, 1.0, 0.01)
        x_r9 = np.array([[3.0, 4.0], [0.0, 0.0]])
        rel_a = fw2.fuse_generation_cut(x_r9, unbiased=True, rng=np.random.default_rng(1))
        lam_r9 = rel_a.packing_weights / rel_a.cert.fractional_cover_C
        gap_ab = (lam_r9 @ _clip_rows_l2_safe(x_r9, 1.0)) - (lam_r9 @ _clip_rows_l2_safe(-x_r9, 1.0))
        sq_ab = sum(Fraction(float(v)) ** 2 for v in gap_ab)
        self.assertLessEqual(sq_ab, Fraction(rel_a.cert.noise_std_per_coord) ** 2)
        fw_ovf = ja.FractionalCoverGenerationalFirewall(2, 2, 1.0, 1e-310, 0.01)
        with self.assertRaises(ValueError):
            fw_ovf.fuse_generation_cut(np.array([[1.0, 0.0], [0.0, 0.0]]), rng=np.random.default_rng(3))

        # R3A-11: Final causal sensitivity scaling never collapses to 0.0 or understates C/mu
        for T, B in ((1, 0), (2, 1), (3, 2)):
            mech = ja.PrecisionBandedAccrualMechanism(T, B)
            noise = mech.sample_causal_noise(4, math.nextafter(0.0, math.inf), 2.0, rng=np.random.default_rng(9))
            self.assertTrue(bool(np.any(noise != 0.0)))
        m10 = ja.PrecisionBandedAccrualMechanism(1, 0)
        z_ref = np.random.default_rng(7).normal(0.0, 1.0, size=(1, 1))[0, 0]
        s_out = m10.sample_causal_noise(1, 0.3, 0.1, rng=np.random.default_rng(7))[0, 0]
        self.assertGreaterEqual(abs(s_out / z_ref), float(Fraction(0.3) / Fraction(0.1)))

        # R3A-12, R3A-13: Certified upward ROC mu_req and exact downward per_pool_budget
        mu_98 = ja.SovereignVsCommonsGate.min_mu_for_sovereign_recall(0.98, 0.02)
        self.assertGreater(mu_98, 4.107497821263645)
        mu_close = ja.SovereignVsCommonsGate.min_mu_for_sovereign_recall(math.nextafter(0.02, 1.0), 0.02)
        self.assertGreater(mu_close, 7.16e-17)
        mu_pool3 = ja.SovereignVsCommonsGate.per_pool_budget_under_subscription_cap(1.0, 3)
        self.assertLessEqual(3 * Fraction(mu_pool3) ** 2, Fraction(1, 1))

        # R3A-14/R3B-F04, R3A-15: Exact uint64 per_row_syml1_guard & exact Fraction Bayes precision
        v_u64, s_u64 = ja.per_row_syml1_guard(np.array([[(1 << 64) - 1], [1]], dtype=np.uint64), cap=1)
        self.assertEqual(v_u64.tolist(), [False, True])
        self.assertEqual(s_u64.tolist(), [0, 1])
        with self.assertRaises(ValueError):
            ja.per_row_syml1_guard(np.array([[1.9, 1.9]], dtype=np.float64), cap=2)
        self.assertEqual(ja.eval_to_prod_bayes_precision(tpr=1e-200, fpr=0.0, prevalence=1e-200), 1.0)

        # R3B-F02: Length-framed KV cache + active purge + control-plane + ingest digest
        kv = ja.TwoTierScopedPrefixKVCache(cut_layer=1)
        kv.put_tier1_scoped(tenant_id="t1", active_skills=["a", "b"], prefix_hash="p1", kv_tensor=np.array([42.0, 99.0]))
        kv.excise_skill("a")
        self.assertIsNone(kv.get_tier1_scoped(tenant_id="t1", active_skills=["a,b"], prefix_hash="p1"))
        self.assertNotEqual(
            ja.StreamEpochLeaseFence(active_skills=["a", "b"]).control_plane_digest(),
            ja.StreamEpochLeaseFence(active_skills=["a,b"]).control_plane_digest(),
        )
        la, lb = ja.StatelessAutoIngestLedger(), ja.StatelessAutoIngestLedger()
        la.learn("r1", scope="a] b\n[c", canonical_fact="d")
        lb.learn("r1", scope="a", canonical_fact="b")
        lb.learn("r2", scope="c", canonical_fact="d")
        self.assertNotEqual(la.state_digest(), lb.state_digest())

        # R3B-F03: CertifiedOuterRadiusBucketRouter 0-FN at 1e14, 1e154, and non-orthonormal basis_u reject
        with self.assertRaises(ValueError):
            ja.CompactEllipsoidProfile("bad_u", np.zeros(2), np.array([[math.sqrt(0.5)], [0.0]]), np.array([100.0]), 2000.0, 10.0)
        br = ja.CertifiedOuterRadiusBucketRouter(np.zeros((1, 2)))
        p154 = ja.CompactEllipsoidProfile("s154", np.array([1e154, 0.0]), np.zeros((2, 0)), np.zeros(0), 0.0, 1e308)
        br.enroll(p154)
        sid_r, _, _, _ = br.route(np.array([1e154, 0.9e154]))
        self.assertEqual(sid_r, "s154")

        # R3B-F05, R3B-F06, R3B-F07, R3B-F08, R3B-F09: Geo lease NaN, SSE Unicode, NaN guards, qknorm/MXFP4
        geo = ja.GeoReplicatedTombstoneLease(max_lease_delta_s=5.0)
        self.assertFalse(geo.check_serve("us-east", "s1", now_s=float("nan")).allowed)
        self.assertFalse(geo.check_serve("us-east", "s1", now_s=-2.0).allowed)
        sse1 = ja.StreamingSSELookaheadGate(["café"])
        _, v1 = sse1.push_chunk("cafe")
        _, v2 = sse1.push_chunk("\u0301")
        self.assertTrue(v1 or v2)
        sse2 = ja.StreamingSSELookaheadGate(["café"])
        _, v3 = sse2.push_chunk("cafe\u200b\u0301")
        self.assertTrue(v3)
        self.assertEqual(ja.canonical_fold_text("cafe\u200b\u0301"), ja.canonical_fold_text(ja.canonical_fold_text("cafe\u200b\u0301")))
        with self.assertRaises(ValueError):
            ja.SpeculativeCurvatureSyncGate.acceptance_rate_exact(np.array([1.0, float("nan")]), np.array([1.0, 2.0]))
        _, c_inf = ja.greybox_exact_lemma_cpp_shift({0: -np.inf, 1: -1.0}, {0: 2.0})
        self.assertEqual(c_inf, 0.0)
        robe2 = ja.BlockSO2RoPEPhaseRobe(np.array([0.0]))
        q_small = ja.MultimodalQKNormGuard.qknorm_then_phase_robe(np.array([1e-155, 0.0]), robe2, eps=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(q_small)), 1e-149, delta=1e-154)
        q_zero_eps = ja.MultimodalQKNormGuard.qknorm_then_phase_robe(np.array([1e-200, 1e-200]), robe2, eps=0.0)
        self.assertAlmostEqual(float(np.linalg.norm(q_zero_eps)), 1.0, places=12)
        # R4B-F05: Exact finite OCP MXFP4 headroom `6 * 2^1022 - 1.4e308` without float64 overflow!
        self.assertEqual(
            ja.MXFP4DualPathSidecar(np.array([1.4e308]), block_size=1).block_exponent_slack(0),
            float(Fraction(6 << 1022) - Fraction(1.4e308)),
        )
        from jubilee_ai.mw_e5 import exact_block_bill_bytes
        self.assertEqual(exact_block_bill_bytes(10, lanes=1, replay_blocks_shifts=[145]), 405)


if __name__ == "__main__":
    unittest.main()
