"""Jubilee AI v5.0 — Complete Horizon Pure-NumPy Runtime & Release Hygiene Test Suite.

Covers all 6 new `v5.0` runtime modules (zero `assert` statements, `-O -B` safe):
  1. `two_tier_ssrs_v5` (`V5-M01..M06`):
     - `IntegerSufficientStatisticBank` live pooled Ridge/LDA heads, `DelSHA == 0` across all `2^T`
       deletion subsets, sticky `C*` anti-resurrection, and `H1` exogenous commons promotion guard
     - `submodular_consent_coverage_select`, `public_support_filter_predict`
     - `VersionedTwoTierDirectory` epoch validation, foreign noninterference & sticky erasures
     - `exact_reflection_budget_width` & `MultiSiteOrthogonalRobeCascade` LIFO pull-off
  2. `nonlinear_trust_region_v5` (`V5-M07..M12`):
     - `wilson_interval` & `attribute_kc2_per_position` paired interference attribution
     - `ConstantFreeSoftmaxTrustRegionRouter` (`diag(p)-pp^T <= 1/2 I` certified strict descent)
     - `SupportAtomCompatibilityGraph` excision-invariant `O(K log K)` `Hot == Cold`
     - `third_order_pairwise_certificate` & `sparse_multitoken_margin_preserved`
  3. `bitemporal_ood_v5` (`V5-M13..M18`, `V5-M39`):
     - `BitemporalSupersessionStore` Church-Rosser confluence, `0%` stale bleed, rollback `Hot == Cold`,
       sticky ID/key-range excision, equal-version conflict surfacing, `as_of` queries
     - `MonotonicPublicationFence` ABA prevention
     - `OrthonormalParaphraseQuotientRouter`, `calibrate_conformal_threshold`, `evaluate_composed_ood_gate`
     - `le_cam_bernoulli_drift_window_floor` & `OnsetMixtureDriftMonitor`
  4. `bounded_memory_v5` (`V5-M19..M24`, `V5-M40`):
     - `OneByteSleepGuard` 1-byte/ctx exact permutation invariance & `0` unsafe accepts
     - `EliasFanoZone1Vault` saturation fail-closed, `DeletableCountSketchZone2`, `optimal_zone_byte_split`
     - `AnchoredMerkleArchive` `O(log K)` openings & tamper rejection, `farey_mean_horizon_bound`
  5. `continual_rl_safety_v5` (`V5-M25..M30`):
     - `groupsort2`, `paired_relu` / `paired_relu_decode` (0% dead pairs, exact recovery)
     - `cayley_orthogonal_step`, `polar_reorthonormalize`, `stiefel_reorth_period`
     - `maximal_robust_barrier_interval`, `ComposedM49M14SafetyShield`, `OnlineGainIntervalShrinker`
     - `moving_target_bellman_bound` & `Q20ActuatorLatch` signed RNE + epoch/pulse watchdog
  6. `witness_inquiry_v5` (`V5-M31..M36`, `V5-M42`) & `v5.0.0` Hygiene:
     - `noisy_blackwell_bellman_risk`, `hypergeometric_tile_detection_prob`
     - `AnchoredV4ExecWitnessLog` (`<= 49 B`, T1/T2/T3 tamper rejection)
     - `audit_neg09_v2_sharded_mcnemar` (pseudo-replication & unblinded-replan rejection)
     - `audit_frontier_manifest_leakage`, `widened_rne_bracket_check`, zero asserts & zero path leaks
"""

from __future__ import annotations

import ast
from fractions import Fraction
import itertools
import math
import os
from pathlib import Path
import re
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1":
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

import jubilee_ai as jai


class TestV50CompleteHorizon(unittest.TestCase):
    # ------------------------------------------------------------------
    # Pillar 1: Two-Tier Epistemic Calculus, SSRS & Multi-Site Robes
    # ------------------------------------------------------------------
    def test_01_pillar1_ssrs_consent_directory_and_multisite_robes(self) -> None:
        rng = np.random.default_rng(5001)
        d, c = 6, 3
        centers = np.array(
            [
                [2.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 2.5, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 2.5, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        tenant_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for tid in range(4):
            xs, ys = [], []
            for cls in range(c):
                xs.append(centers[cls][None, :] + 0.25 * rng.standard_normal((12, d)))
                ys.append(np.full(12, cls, dtype=np.int64))
            tenant_data[tid] = (np.vstack(xs), np.concatenate(ys))

        # 1. Pooled SSRS Ridge & LDA accuracy + exact DelSHA == 0 across ALL 2^4 deletion subsets
        full_bank = jai.IntegerSufficientStatisticBank(d, c, feature_scale=512)
        for tid, (X_t, y_t) in tenant_data.items():
            self.assertTrue(full_bank.enroll_tenant(tid, X_t, y_t))

        X_test = np.vstack([centers[cls][None, :] + 0.15 * rng.standard_normal((15, d)) for cls in range(c)])
        y_test = np.concatenate([np.full(15, cls, dtype=np.int64) for cls in range(c)])
        preds_ridge = full_bank.predict_ridge(X_test, ridge_lambda=0.5)
        self.assertGreaterEqual(float(np.mean(preds_ridge == y_test)), 0.95)
        W_lda, b_lda = full_bank.solve_lda_head(ridge_lambda=0.5)
        preds_lda = np.argmax(X_test @ W_lda + b_lda[None, :], axis=1)
        self.assertGreaterEqual(float(np.mean(preds_lda == y_test)), 0.95)

        for mask in range(1, 16):
            hot = jai.IntegerSufficientStatisticBank(d, c, feature_scale=512)
            cold = jai.IntegerSufficientStatisticBank(d, c, feature_scale=512)
            for tid, (X_t, y_t) in tenant_data.items():
                hot.enroll_tenant(tid, X_t, y_t)
                if (mask >> tid) & 1:
                    cold.enroll_tenant(tid, X_t, y_t)
            for tid in range(4):
                if not ((mask >> tid) & 1):
                    self.assertTrue(hot.excise_tenant(tid))
                    # Sticky C* anti-resurrection: re-enrollment MUST return False!
                    self.assertFalse(hot.enroll_tenant(tid, *tenant_data[tid]))
            self.assertEqual(hot.state_digest(), cold.state_digest())
            Wh, bh = hot.solve_ridge_head(ridge_lambda=1.0)
            Wc, bc = cold.solve_ridge_head(ridge_lambda=1.0)
            np.testing.assert_array_equal(Wh, Wc)
            np.testing.assert_array_equal(bh, bc)

        # 2. H1 adaptive guard: non-exogenous commons promotion MUST raise ValueError
        with self.assertRaises(ValueError):
            full_bank.promote_exogenous_commons(*tenant_data[0], is_exogenous=False)
        full_bank.promote_exogenous_commons(*tenant_data[0], is_exogenous=True)

        # 3. Submodular consent coverage & public support filter (`V5-M02`)
        donors = [{0, 1, 2}, {2, 3}, {3, 4, 5}, {0, 1}]
        weights = {0: 1.0, 1: 1.0, 2: 1.0, 3: 2.0, 4: 2.0, 5: 2.0}
        chosen, val = jai.submodular_consent_coverage_select(donors, weights, quota=2)
        self.assertEqual(chosen, (2, 0))
        self.assertAlmostEqual(val, 9.0, places=12)

        logits = np.array([[10.0, 4.0, 2.0], [1.0, 8.0, 9.0]], dtype=np.float64)
        filtered = jai.public_support_filter_predict(logits, np.array([False, True, True]))
        np.testing.assert_array_equal(filtered, np.array([1, 2], dtype=np.int64))

        # 4. Versioned two-tier directory (`V5-M03`)
        vdir = jai.VersionedTwoTierDirectory()
        ep1 = vdir.adopt_public_epoch({1: b"pub_v1"})
        self.assertEqual(ep1, 1)
        self.assertTrue(vdir.write_private(10, b"a"))
        self.assertTrue(vdir.write_private(10, b"a"))  # idempotent retry
        self.assertTrue(vdir.write_private(20, b"b"))
        ok_bad_ep, _, _ = vdir.read_port(10, expected_epoch=0)
        self.assertFalse(ok_bad_ep)
        ok20_before, stamp20_before, data20_before = vdir.read_port(20, expected_epoch=ep1)
        self.assertTrue(ok20_before)
        vdir.excise_owner(10)
        self.assertFalse(vdir.write_private(10, b"resurrect"))
        ok20_after, stamp20_after, data20_after = vdir.read_port(20, expected_epoch=ep1)
        self.assertEqual((ok20_before, stamp20_before, data20_before), (ok20_after, stamp20_after, data20_after))

        # 5. Reflection budget width law (`V5-M05`) & Multi-site orthogonal robe cascade (`V5-M04`)
        opt_r, min_refl, min_w = jai.exact_reflection_budget_width(
            contrast_dim=6, layer_rank=4, initial_rank=1, max_reflections=2
        )
        self.assertEqual((opt_r, min_refl, min_w), (3, 3, 3))

        W1 = rng.standard_normal((5, 6))
        W2 = rng.standard_normal((4, 5))
        W3 = rng.standard_normal((3, 4))
        casc = jai.MultiSiteOrthogonalRobeCascade([W1, W2, W3])
        x_in = rng.standard_normal((8, 6))
        y_frozen = casc.forward(x_in)
        casc.install_site(0, np.array([1.0, -1.0, 0.5, 0.0, 0.2, -0.3]))
        casc.install_site(1, np.array([0.0, 1.0, -0.5, 0.7, -0.2]))
        y_robed = casc.forward(x_in)
        self.assertGreater(float(np.max(np.abs(y_robed - y_frozen))), 1e-3)
        casc.pull_off_all_lifo()
        y_restored = casc.forward(x_in)
        np.testing.assert_array_equal(y_restored, y_frozen)

    # ------------------------------------------------------------------
    # Pillar 2: K-C2 Attribution, Constant-Free Softmax Router & Support Graph
    # ------------------------------------------------------------------
    def test_02_pillar2_kc2_softmax_trust_region_support_atom_and_third_order(self) -> None:
        # 1. Wilson CI & K-C2 attribution (`V5-M07`)
        v_ill = jai.attribute_kc2_per_position(solo_hits=30, composed_hits=10, trials=200)
        self.assertEqual(v_ill.verdict, "METRIC_OR_ILL_POSED")
        v_int = jai.attribute_kc2_per_position(solo_hits=190, composed_hits=120, trials=200)
        self.assertEqual(v_int.verdict, "INTERFERENCE")
        self.assertTrue(v_int.intervals_separated)
        v_ok = jai.attribute_kc2_per_position(solo_hits=190, composed_hits=188, trials=200)
        self.assertEqual(v_ok.verdict, "NO_INTERFERENCE")

        # 2. Constant-Free Softmax Readout Trust-Region Router (`V5-M08`)
        rng = np.random.default_rng(5002)
        router = jai.ConstantFreeSoftmaxTrustRegionRouter(max_active=3, anchor_conf_threshold=0.50)
        certified_count = 0
        for _ in range(25):
            z0 = rng.standard_normal(10) * 0.4
            z0[0] += 3.2  # confident anchor pseudo-label 0 (p0[0] > 0.50 over 10 classes)
            # Build 2 helpful small deltas + 2 adversarial opposing deltas
            d_help1 = np.zeros(10)
            d_help1[0] = 0.25
            d_help2 = np.zeros(10)
            d_help2[0] = 0.20
            d_harm = np.zeros(10)
            d_harm[0] = -1.5
            d_harm[1] = 1.5
            d_over = np.zeros(10)
            d_over[0] = 0.05
            d_over[2] = 4.0  # huge orthogonal norm breaks quadratic certificate!
            dec = router.route_and_compose(
                z0,
                {1: d_help1, 2: d_help2, 3: d_harm, 4: d_over},
            )
            if dec.certified_descent:
                certified_count += 1
                ce_before = jai.softmax_cross_entropy(z0, dec.pseudo_label)
                ce_after = jai.softmax_cross_entropy(dec.composed_logits, dec.pseudo_label)
                self.assertLess(ce_after, ce_before)
                self.assertNotIn(3, dec.selected_ids)
                self.assertNotIn(4, dec.selected_ids)
        self.assertEqual(certified_count, 25)

        # Low-confidence abstain guard (`conf <= tau_conf`)
        dec_low = router.route_and_compose(np.zeros(10), {1: np.ones(10)})
        self.assertFalse(dec_low.certified_descent)
        self.assertEqual(dec_low.selected_ids, ())

        # 3. Excision-Invariant O(K log K) Support-Atom Compatibility Graph (`V5-M09`)
        items = [
            (1, [10, 20], np.array([10, 10, 0, 0], dtype=np.int64)),
            (2, [10], np.array([9, 10, 0, 0], dtype=np.int64)),
            (3, [20, 30], np.array([-10, -9, 1, 0], dtype=np.int64)),
            (4, [30], np.array([0, 0, 10, 10], dtype=np.int64)),
            (5, [10, 30], np.array([5, 5, 5, 5], dtype=np.int64)),
        ]
        g_hot = jai.SupportAtomCompatibilityGraph(coherence_threshold=0.25)
        g_cold = jai.SupportAtomCompatibilityGraph(coherence_threshold=0.25)
        for sid, atoms, sig in items:
            g_hot.enroll(sid, atoms, sig)
        for sid, atoms, sig in reversed(items):
            if sid != 3:
                g_cold.enroll(sid, atoms, sig)
        self.assertTrue(g_hot.excise(3))
        self.assertEqual(g_hot.adjacency_digest(), g_cold.adjacency_digest())
        self.assertEqual(g_hot.edges(), g_cold.edges())

        # 4. Third-order pairwise certificate (`V5-M10`) & K-free multi-token margin (`V5-M12`)
        verdict_d, _, _ = jai.third_order_pairwise_certificate(
            f0=2.0,
            singles=[1.6, 1.5, 1.7],
            pairs={(0, 1): 1.2, (0, 2): 1.3, (1, 2): 1.25},
            rem_total=0.02,
            rem_pairs={(0, 1): 0.01, (0, 2): 0.01, (1, 2): 0.01},
            rem_singles=[0.01, 0.01, 0.01],
        )
        self.assertEqual(verdict_d, "DESCENT")
        verdict_a, _, _ = jai.third_order_pairwise_certificate(
            f0=2.0,
            singles=[2.4, 2.5],
            pairs={(0, 1): 2.9},
            rem_total=0.01,
            rem_pairs={(0, 1): 0.01},
            rem_singles=[0.01, 0.01],
        )
        self.assertEqual(verdict_a, "ASCENT")
        verdict_ab, _, _ = jai.third_order_pairwise_certificate(
            f0=2.0,
            singles=[1.98, 1.99],
            pairs={(0, 1): 1.97},
            rem_total=0.5,
            rem_pairs={(0, 1): 0.2},
            rem_singles=[0.1, 0.1],
        )
        self.assertEqual(verdict_ab, "ABSTAIN")

        ok_m, bound_m = jai.sparse_multitoken_margin_preserved(
            beta=0.1, active_h=2, delta_norm=0.2, layer_gain_rho=0.8, depth_l=4, base_margin_m0=0.5
        )
        self.assertTrue(ok_m)
        self.assertLess(bound_m, 0.5)

    # ------------------------------------------------------------------
    # Pillar 3: Bitemporal Supersession, Fence, Paraphrase Quotient & OOD
    # ------------------------------------------------------------------
    def test_03_pillar3_bitemporal_fence_paraphrase_ood_and_drift(self) -> None:
        # 1. Bitemporal Supersession Store (`V5-M13`)
        events = [
            ("ceo", 10, 1, 101, b"Alice"),
            ("ceo", 20, 2, 102, b"Bob"),
            ("ceo", 30, 3, 103, b"Carol"),
            ("hq", 10, 1, 201, b"NYC"),
            ("hq", 10, 1, 202, b"Austin"),  # equal (vt, tt) conflict!
        ]
        s_fwd = jai.BitemporalSupersessionStore()
        s_rev = jai.BitemporalSupersessionStore()
        for e in events:
            self.assertTrue(s_fwd.supersede(*e))
        for e in reversed(events):
            self.assertTrue(s_rev.supersede(*e))
        # Exact Church-Rosser arrival-order confluence
        self.assertEqual(s_fwd.serving_digest(), s_rev.serving_digest())
        top_ceo = s_fwd.serve("ceo")
        self.assertIsNotNone(top_ceo)
        self.assertEqual(top_ceo.payload, b"Carol")  # type: ignore[union-attr]
        # Equal (vt, tt) conflict surfaced explicitly
        self.assertTrue(s_fwd.has_equal_version_conflict("hq"))
        self.assertFalse(s_fwd.has_equal_version_conflict("ceo"))
        # Point-in-time bitemporal query
        hist = s_fwd.as_of("ceo", max_valid_time=20, max_tx_time=2)
        self.assertIsNotNone(hist)
        self.assertEqual(hist.payload, b"Bob")  # type: ignore[union-attr]

        # Retroactive superseder excision restores prior version bit-for-bit (`Hot == Cold`)!
        self.assertTrue(s_fwd.excise_id(103))
        self.assertFalse(s_fwd.supersede("ceo", 30, 3, 103, b"Carol"))  # sticky anti-resurrection
        restored = s_fwd.serve("ceo")
        self.assertIsNotNone(restored)
        self.assertEqual(restored.payload, b"Bob")  # type: ignore[union-attr]

        s_cold = jai.BitemporalSupersessionStore()
        for e in events:
            if e[3] != 103:
                s_cold.supersede(*e)
        self.assertEqual(s_fwd.serving_digest(), s_cold.serving_digest())

        # Subject-level key-range excision (`tx_time <= 2`)
        removed = s_fwd.excise_key_range("ceo", tx_time_cutoff=2)
        self.assertEqual(removed, 2)
        self.assertIsNone(s_fwd.serve("ceo"))
        self.assertFalse(s_fwd.supersede("ceo", 99, 2, 199, b"StaleTx"))

        # 2. Monotonic publication fence (`V5-M14`)
        fence = jai.MonotonicPublicationFence()
        pin0 = fence.begin_read_pin()
        self.assertTrue(fence.can_publish(pin0))
        fence.advance_commit()
        self.assertFalse(fence.can_publish(pin0))
        pin1 = fence.begin_read_pin()
        self.assertTrue(fence.can_publish(pin1))

        # 3. Orthonormal paraphrase quotient router (`V5-M15`)
        rng = np.random.default_rng(5003)
        qrouter = jai.OrthonormalParaphraseQuotientRouter()
        u0 = np.eye(8)[:, :2]
        u1 = np.eye(8)[:, 2:4]
        c0 = np.array([0, 0, 0, 0, 3.0, 0, 0, 0], dtype=np.float64)
        c1 = np.array([0, 0, 0, 0, 0, 3.0, 0, 0], dtype=np.float64)
        X0 = c0[None, :] + rng.standard_normal((20, 2)) @ u0.T
        X1 = c1[None, :] + rng.standard_normal((20, 2)) @ u1.T
        qrouter.fit_skill(0, X0, max_rank=2)
        qrouter.fit_skill(1, X1, max_rank=2)
        # Exact coset invariance under arbitrary paraphrase motion along span(u0)!
        x_probe = c0 + np.array([15.0, -22.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0])
        x_para = x_probe + np.array([-40.0, 77.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(
            qrouter.orthogonal_residual_sq(0, x_probe),
            qrouter.orthogonal_residual_sq(0, x_para),
            places=12,
        )
        best_sid, best_r, gap = qrouter.route(x_para)
        self.assertEqual(best_sid, 0)
        self.assertAlmostEqual(best_r, 0.01, places=12)
        self.assertGreater(gap, 2.0)

        # 4. Split-conformal + widened residual + SPRT + SAFETY gate (`V5-M17`)
        tau = jai.calibrate_conformal_threshold([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], alpha=0.10)
        self.assertAlmostEqual(tau, 1.0, places=12)
        self.assertEqual(jai.evaluate_composed_ood_gate(0.2, 0.01, tau, 5.0, 3.0, safety_veto=True).reason, "SAFETY_VETO")
        self.assertEqual(jai.evaluate_composed_ood_gate(0.99, 0.05, tau, 5.0, 3.0).reason, "OFF_MANIFOLD_RESIDUAL")
        self.assertEqual(jai.evaluate_composed_ood_gate(0.2, 0.01, tau, 1.0, 3.0).reason, "SPRT_ABSTAIN")
        self.assertTrue(jai.evaluate_composed_ood_gate(0.2, 0.01, tau, 5.0, 3.0).admitted)

        # 5. Le Cam / Pinsker drift floor (`V5-M39`) & onset-mixture monitor (`V5-M18`)
        self.assertEqual(jai.le_cam_bernoulli_drift_window_floor(0.10, alpha=0.05, beta=0.10), 55)
        mon = jai.OnsetMixtureDriftMonitor(alpha=0.05, bet_fraction=0.25)
        for _ in range(15):
            mon.update(1)
        self.assertTrue(mon.alarmed)
        mon_null = jai.OnsetMixtureDriftMonitor(alpha=0.05, bet_fraction=0.25)
        for t in range(40):
            mon_null.update(1 if t % 2 == 0 else -1)
        self.assertFalse(mon_null.alarmed)

    # ------------------------------------------------------------------
    # Pillar 4: 1-Byte Sleep Guard, Elias-Fano Zone-1, Count-Sketch & Merkle
    # ------------------------------------------------------------------
    def test_04_pillar4_one_byte_sleep_ef_zone1_cs_zone2_merkle_and_farey(self) -> None:
        # 1. Exact 1-Byte (256-State) Streaming Sleep Guard (`V5-M20` / `V5-M24`)
        obs = [11, 12, 13]  # all within e=2 of canonical prototype 12
        digests = set()
        protos = set()
        for perm in itertools.permutations(obs):
            g = jai.OneByteSleepGuard(num_contexts=8)
            self.assertEqual(len(g.packed_bytes()), 8)
            for v in perm:
                self.assertTrue(g.observe(3, v))
            before_refuse = g.packed_bytes()
            # Conflicting observation far from prototype 12 MUST be refused with unchanged state!
            self.assertFalse(g.observe(3, 50))
            self.assertEqual(g.packed_bytes(), before_refuse)
            digests.add(g.digest())
            protos.add(g.prototype(3))
        self.assertEqual(len(digests), 1)
        self.assertEqual(protos, {12})

        # 2. Elias-Fano Zone-1 Vault (`V5-M21`) & Optimal Byte Split (`V5-M22`)
        vault = jai.EliasFanoZone1Vault(universe_u=1024, byte_budget=8)
        cap = vault.capacity
        self.assertGreater(cap, 0)
        for rid in range(cap):
            self.assertTrue(vault.insert(rid))
        # Explicit admission refusal at k_EF + 1 (Revocation Trilemma!)
        self.assertFalse(vault.insert(cap))
        self.assertTrue(vault.excise(0))
        self.assertFalse(vault.insert(0))  # sticky anti-resurrection
        self.assertTrue(vault.insert(cap))  # freed slot now admits cleanly

        feasible, b_rev, b_cons = jai.optimal_zone_byte_split(total_bytes=64, universe_u=1024, k_revocable=cap)
        self.assertTrue(feasible)
        self.assertEqual(b_rev + b_cons, 64)
        self.assertLessEqual(b_rev, 8)

        # 3. Deletable Count-Sketch Zone 2 (`V5-M21`)
        cs_hot = jai.DeletableCountSketchZone2(num_cells=16)
        cs_cold = jai.DeletableCountSketchZone2(num_cells=16)
        for tid, cell in [(1, 2), (2, 2), (3, 7), (4, 11)]:
            cs_hot.insert(tid, cell)
            if tid != 2:
                cs_cold.insert(tid, cell)
        self.assertTrue(cs_hot.delete(2))
        self.assertEqual(cs_hot.digest(), cs_cold.digest())
        self.assertEqual(cs_hot.active_cells(), (2, 7, 11))

        # 4. Zone-3 Anchored Merkle Archive (`V5-M23`)
        arc = jai.AnchoredMerkleArchive()
        for i in range(9):
            arc.append_consented(f"consented_record_{i}".encode("utf-8"))
        ep, cnt, root = arc.publish_external_witness()
        self.assertEqual((ep, cnt), (9, 9))
        payload, sibs = arc.open_proof(5)
        self.assertLessEqual(len(sibs), 4)
        self.assertTrue(arc.verify_opening(payload, sibs, expected_root=root))
        self.assertFalse(arc.verify_opening(b"tampered_record", sibs, expected_root=root))

        # 5. Exact Farey Mean Horizon Wall (`V5-M40`)
        self.assertEqual(jai.farey_mean_horizon_bound(1), 29)
        self.assertEqual(jai.farey_mean_horizon_bound(2), 464)

    # ------------------------------------------------------------------
    # Pillar 5: GroupSort, Paired-ReLU, Stiefel, M49xM14 Barrier & Q20 Latch
    # ------------------------------------------------------------------
    def test_05_pillar5_groupsort_paired_relu_stiefel_m49m14_and_q20_latch(self) -> None:
        rng = np.random.default_rng(5005)
        x = rng.standard_normal((16, 8))
        # 1. GroupSort-2 exact L2 norm preservation (`V5-M25`)
        gs = jai.groupsort2(x)
        np.testing.assert_allclose(np.linalg.norm(gs, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-12)

        # 2. Paired-ReLU exact energy preservation, 0% dead pairs & linear inverse (`V5-M26`)
        phi = jai.paired_relu(x)
        np.testing.assert_allclose(np.linalg.norm(phi, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-12)
        np.testing.assert_allclose(jai.paired_relu_decode(phi), x, atol=1e-15)
        pair_active = (phi[:, :8] > 0.0) | (phi[:, 8:] > 0.0)
        self.assertTrue(bool(np.all(pair_active)))

        # 3. Cayley Stiefel step, polar projection & closed-form re-orth period (`V5-M26`)
        W = np.eye(6, 4, dtype=np.float64)
        for _ in range(10):
            A = rng.standard_normal((6, 6))
            W = jai.cayley_orthogonal_step(W, A, eta=0.05)
        self.assertLess(float(np.max(np.abs(W.T @ W - np.eye(4)))), 1e-12)
        W_noisy = W + 0.05 * rng.standard_normal(W.shape)
        W_proj = jai.polar_reorthonormalize(W_noisy)
        self.assertLess(float(np.max(np.abs(W_proj.T @ W_proj - np.eye(4)))), 1e-12)
        n_lo, n_hi = jai.stiefel_reorth_period(step_eps=1e-6, max_tol_tau=1e-3, polar_residual_delta=1e-6)
        self.assertGreaterEqual(n_lo, 990)
        self.assertLessEqual(n_lo, n_hi)

        # 4. Composed M49xM14 Safety Shield & Online Gain Shrinker (`V5-M27`)
        shield = jai.ComposedM49M14SafetyShield(tank_cap=1024, initial_tank=500, wall_w=640, g_min=2, g_max=6, sensor_e=2, disturb_d=1)
        for reading_y in (-635, -300, 0, 300, 635):
            for prop_u in (-500, -100, 0, 100, 500):
                step = shield.filter_action(reading_y, prop_u, fill=50)
                u_app = step.applied_u
                # Exhaustively verify ZERO breaches over EVERY admissible true (x, g, w)!
                for x_true in range(reading_y - 2, reading_y + 3):
                    if abs(x_true) > 640:
                        continue
                    for g_true in range(2, 7):
                        for w_true in (-1, 0, 1):
                            self.assertLessEqual(abs(x_true + g_true * u_app + w_true), 640)
        bal, spent, spill, fills = shield.ledger
        self.assertEqual(bal + spent + spill, 500 + fills)

        # Unmetered brake brings |q|=640 to |q|<=5 in <= 10 pulses for EVERY M49/M27 gain g in {2, 3, 4, 6}!
        for g_true in (2, 3, 4, 6):
            q = 640
            for _ in range(10):
                u_b = shield.brake_pulse(q)
                q = q + g_true * u_b
            self.assertLessEqual(abs(q), 5)

        # Sound online gain shrinker narrows [2, 6] to exact true gain g=4
        shrinker = jai.OnlineGainIntervalShrinker(2, 6, sensor_e=2, disturb_d=1)
        g_true = 4
        lo, hi = shrinker.update(y_prev=10, u_prev=20, y_next=10 + g_true * 20 + 1)
        self.assertEqual((lo, hi), (4, 4))

        # 5. Moving-target Bellman bound (`V5-M28`) & Q20xQ10 actuator latch (`V5-M30`)
        b_err = jai.moving_target_bellman_bound(10.0, step_alpha=0.5, discount_gamma=0.9, stale_bias=0.1, target_drift=0.05, steps=20)
        self.assertGreater(b_err, 0.0)
        self.assertLess(b_err, 10.0)

        latch = jai.Q20ActuatorLatch(u_cap=164)
        self.assertEqual(latch.exact_rne_div_pow2(1, 1), 0)
        self.assertEqual(latch.exact_rne_div_pow2(3, 1), 2)
        self.assertEqual(latch.exact_rne_div_pow2(-3, 1), -2)
        latch.commit_epoch(5)
        ok_good, cmd_good = latch.evaluate_frame([1 << 20], [1 << 10], frame_epoch_byte=5, pulse_id=1, expected_pulse_id=1)
        self.assertTrue(ok_good)
        self.assertEqual(cmd_good, 32)
        # Stale epoch byte & missed/replayed pulse MUST fail closed to (False, 0)!
        self.assertEqual(latch.evaluate_frame([1 << 20], [1 << 10], frame_epoch_byte=4, pulse_id=2, expected_pulse_id=2), (False, 0))
        self.assertEqual(latch.evaluate_frame([1 << 20], [1 << 10], frame_epoch_byte=5, pulse_id=1, expected_pulse_id=2), (False, 0))

    # ------------------------------------------------------------------
    # Pillars 6 & 7: Blackwell, ExecWitness, NEG_09 v2, RNE & Hygiene
    # ------------------------------------------------------------------
    def test_06_pillars6_7_blackwell_exec_witness_neg09v2_rne_and_v50_hygiene(self) -> None:
        # 1. Exact V5-M31 Noisy Blackwell Bellman rational minimax equalizers (price=1/2, buy=3, miss=12)
        r_20, cont_20 = jai.noisy_blackwell_bellman_risk(
            Fraction(1, 2), Fraction(1, 5), Fraction(1, 2), Fraction(12), horizon=3, exact_buy_cost=Fraction(3)
        )
        self.assertTrue(cont_20)
        self.assertEqual(r_20, Fraction(301, 125))
        r_10, cont_10 = jai.noisy_blackwell_bellman_risk(
            Fraction(1, 2), Fraction(1, 10), Fraction(1, 2), Fraction(12), horizon=3, exact_buy_cost=Fraction(3)
        )
        self.assertTrue(cont_10)
        self.assertEqual(r_10, Fraction(713, 500))

        # 2. Hypergeometric tile spot-check probability (`V5-M34`)
        self.assertEqual(jai.hypergeometric_tile_detection_prob(10, 2, 3), Fraction(8, 15))
        self.assertEqual(jai.hypergeometric_tile_detection_prob(10, 2, 0), Fraction(0))
        self.assertEqual(jai.hypergeometric_tile_detection_prob(10, 2, 9), Fraction(1))

        # 3. Anchored ExecWitness Log (`V5-M33`): <= 49 B wire + T1/T2/T3 tamper detection
        log = jai.AnchoredV4ExecWitnessLog()
        spec_digests = [bytes([i] * 16) for i in range(4)]
        for idx, dg in enumerate(spec_digests):
            fr = log.record_transition(tag=idx, arg0=100 + idx, arg1=200 + idx, state_digest16=dg)
            self.assertLessEqual(len(fr.to_wire_bytes()), 49)
        a_seq, a_chain = log.publish_wall_f3_anchor()
        ok_acc, reason_acc = jai.AnchoredV4ExecWitnessLog.verify_anchored_frames(
            log.frames, expected_anchor_seq=a_seq, expected_anchor_chain=a_chain, spec_state_digests=spec_digests
        )
        self.assertTrue(ok_acc)
        self.assertEqual(reason_acc, "ACCEPT")

        # T1: state digest mutation detected!
        bad_spec = list(spec_digests)
        bad_spec[2] = bytes([99] * 16)
        ok_t1, r_t1 = jai.AnchoredV4ExecWitnessLog.verify_anchored_frames(
            log.frames, expected_anchor_seq=a_seq, expected_anchor_chain=a_chain, spec_state_digests=bad_spec
        )
        self.assertFalse(ok_t1)
        self.assertTrue(r_t1.startswith("T1_STATE_MUTATION"))

        # T2: event substitution detected!
        frames_t2 = list(log.frames)
        f1 = frames_t2[1]
        frames_t2[1] = jai.WitnessFrame(f1.seq, f1.tag, f1.arg0 + 1, f1.arg1, f1.state_digest, f1.chain_hash)
        ok_t2, r_t2 = jai.AnchoredV4ExecWitnessLog.verify_anchored_frames(
            frames_t2, expected_anchor_seq=a_seq, expected_anchor_chain=a_chain
        )
        self.assertFalse(ok_t2)
        self.assertTrue(r_t2.startswith("T2_"))

        # T3: truncation detected!
        ok_t3, r_t3 = jai.AnchoredV4ExecWitnessLog.verify_anchored_frames(
            log.frames[:-1], expected_anchor_seq=a_seq, expected_anchor_chain=a_chain
        )
        self.assertFalse(ok_t3)
        self.assertTrue(r_t3.startswith("T3_COUNT_MISMATCH"))

        # 4. Pseudo-replication-safe NEG_09 v2 (`V5-M35`) & Frontier leakage auditor (`V5-M36`)
        shards_clean = [
            {"item_ids": [f"s0_{i}" for i in range(40)], "n10": 14, "n01": 2},
            {"item_ids": [f"s1_{i}" for i in range(40)], "n10": 13, "n01": 3},
        ]
        res_clean = jai.audit_neg09_v2_sharded_mcnemar(shards_clean, alpha=0.01)
        self.assertEqual(res_clean.verdict, "ACCEPT")
        self.assertEqual(res_clean.shared_item_ids_found, 0)

        shards_pseudo = [
            {"item_ids": [f"shared_{i}" for i in range(40)], "n10": 14, "n01": 2},
            {"item_ids": [f"shared_{i}" for i in range(40)], "n10": 13, "n01": 3},
        ]
        res_pseudo = jai.audit_neg09_v2_sharded_mcnemar(shards_pseudo, alpha=0.01)
        self.assertEqual(res_pseudo.verdict, "REJECT_PSEUDOREPLICATION")
        self.assertEqual(res_pseudo.shared_item_ids_found, 40)

        res_unblind = jai.audit_neg09_v2_sharded_mcnemar(shards_clean, alpha=0.01, replan_used_signs=True)
        self.assertEqual(res_unblind.verdict, "REJECT_UNBLINDED_REPLAN")

        ok_m, codes_m = jai.audit_frontier_manifest_leakage(
            ["a", "b"], ["c", "d"], flops_candidate=100.5, flops_baseline=100.0, bytes_candidate=1000, bytes_baseline=1000
        )
        self.assertTrue(ok_m)
        self.assertEqual(codes_m, ())
        ok_bad, codes_bad = jai.audit_frontier_manifest_leakage(
            ["a", "b"], ["b", "c"], flops_candidate=120.0, flops_baseline=100.0, bytes_candidate=1200, bytes_baseline=1000
        )
        self.assertFalse(ok_bad)
        self.assertEqual(codes_bad, ("TRAIN_EVAL_ITEM_OVERLAP", "BUDGET_FLOPS_MISMATCH", "BUDGET_BYTES_MISMATCH"))

        # 5. Cross-binade 1-ULP widened RNE bracket (`V5-M42`)
        self.assertFalse(jai.widened_rne_bracket_check(1.0 + 2.0**-24, 1.0, precision_bits=24, strict_gt=True))
        self.assertTrue(jai.widened_rne_bracket_check(1.0 + 2.0**-22, 1.0, precision_bits=24, strict_gt=True))
        self.assertFalse(jai.widened_rne_bracket_check(1.0 + 2.0**-8, 1.0, precision_bits=8, strict_gt=True))
        self.assertTrue(jai.widened_rne_bracket_check(1.0 + 2.0**-6, 1.0, precision_bits=8, strict_gt=True))

        # 6. Strict v10.0.0 release hygiene
        self.assertEqual(jai.__version__, "10.3.1")
        local_user_pat = re.compile(r"C:" + (chr(92) * 2) + r"Users", re.IGNORECASE)
        for pyf in sorted((REPO_ROOT / "src" / "jubilee_ai").glob("*.py")):
            txt = pyf.read_text(encoding="utf-8")
            tree = ast.parse(txt)
            self.assertEqual([n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)], [], f"assert in {pyf.name}")
            self.assertIsNone(local_user_pat.search(txt), f"personal path in {pyf.name}")

        lean_files = sorted((REPO_ROOT / "lean").glob("*.lean"))
        self.assertGreaterEqual(len(lean_files), 101)
        for lnf in lean_files:
            self.assertIsNone(local_user_pat.search(lnf.read_text(encoding="utf-8")), f"personal path in {lnf.name}")


if __name__ == "__main__":
    unittest.main()
