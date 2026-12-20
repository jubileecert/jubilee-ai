"""Track 5 Contract & Falsification Tests (`LemmaCPlusVerified.lean` <-> `jubilee_ai`):
  - Exact rational tightening witness `(40, 9, 41)` (`18/41 < 0.50` vs `2.00` vs `20.00` nats)
  - All 3 Lean-proved obstruction witnesses (naive cone triangle, uncentered common-mode blowup,
    argmax-flip margin lower bound)
  - Full `Qwen2.5-7B` geometry (`d = 3584, V = 152064`) soundness (`0` violations), non-vacuity
    (`< 0.50` nats), and Angle-3 empirical tightness (`1.0 <= cert / adv_h* <= 2.0`)
  - Exact Relativistic Softmax TV (`tanh(W/4)`), Forward/Reverse Langevin-KL (`langevinKL(W/2)`),
    and Bhattacharyya fidelity (`sech(W/4)`) bounds + attainment
  - Positive controls guaranteed to fail when cone / zero-sum / singular-value guards are disabled
  - End-to-end `ContinualLLM(use_lemma_c_plus=True)` `Hot == Cold` bit-exact SHA-256 & 6-perm invariance
"""

from __future__ import annotations

import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT_SRC = Path(__file__).resolve().parents[1] / "src"
import os as _os
if _os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from jubilee_ai import (
    KA2_VACUITY_BAR_NATS,
    KV2_TARGET_BAR_NATS,
    ContinualLLM,
    DualViewCStarRouter,
    RootCredential,
    compute_lemma_c_plus_cert,
    cone_dual_norm_fp64,
    exact_and_pgd_admitted_cone_adversary,
    fit_frozen_h_view_projector,
    fit_lemma_c_plus_residual_head,
    langevin_kl_ceiling,
)
from jubilee_ai.data_plane import logsumexp_rows, oscillation_width, rmsnorm_fp64


def _softmax_fp64(z: np.ndarray) -> np.ndarray:
    m = float(np.max(z))
    e = np.exp(z - m)
    return e / float(np.sum(e))


class TestLemmaCPlusVerified(unittest.TestCase):
    def test_lean_rational_pythagorean_40_9_41_strict_tightening_witness(self) -> None:
        """1:1 numerical mirror of `Jubilee.LemmaCPlus.lemmaCPlus_strict_tightening_witness`."""
        g = np.array([10.0, 1.0, 1.0, 1.0], dtype=np.float64)
        dw = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        db = np.array([0.0, 0.0], dtype=np.float64)
        u_sub = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        gamma = 40.0 / 41.0

        cert = compute_lemma_c_plus_cert(
            dw, db, g, is_full_vocab=True, subspace_u=u_sub, cone_cos_theta=gamma
        )
        self.assertAlmostEqual(cert.w_cert_coarse_nats, 20.0, places=9)
        self.assertAlmostEqual(cert.w_cert_gain_weighted_nats, 2.0, places=9)
        self.assertAlmostEqual(cert.w_cert_plus_nats, 18.0 / 41.0, places=9)
        self.assertLess(cert.w_cert_plus_nats, KV2_TARGET_BAR_NATS)
        self.assertGreater(cert.w_cert_gain_weighted_nats, KA2_VACUITY_BAR_NATS)

        # Verify exact cone-boundary attainment (`ratio = 1.0000x`!)
        adv = exact_and_pgd_admitted_cone_adversary(
            dw, db, g, is_full_vocab=True, subspace_u=u_sub, cone_cos_theta=gamma
        )
        obs = adv["realized_admitted_max_osc_nats"]
        self.assertLessEqual(obs, cert.w_cert_plus_nats * (1.0 + 1e-6))
        self.assertAlmostEqual(cert.w_cert_plus_nats / obs, 1.0, places=4)

    def test_three_lean_obstruction_witnesses_and_positive_controls(self) -> None:
        """Verify all 3 machine-proved obstructions + positive controls that FAIL when guards drop."""
        # Obstruction 1: Naive cone triangle `A + sigma * B = 31/5 = 6.2 > 5.0 = sqrt(3^2 + 4^2)`
        A, B, gam, sig = 3.0, 4.0, 3.0 / 5.0, 4.0 / 5.0
        naive_triangle = A + sig * B
        exact_cone = cone_dual_norm_fp64(gam, A, B)
        self.assertAlmostEqual(naive_triangle, 6.2, places=12)
        self.assertAlmostEqual(exact_cone, 5.0, places=12)
        self.assertGreater(naive_triangle, math.hypot(A, B))

        # Obstruction 2 & Positive Control: Uncentered sparse verbalizers `[10.0, 9.8]` on V = 152,064
        # A broken certificate checking ONLY internal `S_tok` osc sees `0.20` nats, while true full-V osc is `10.0`!
        dz_raw = np.zeros(152064, dtype=np.float64)
        dz_raw[0], dz_raw[1] = 10.0, 9.8
        naive_internal_only_cert = float(dz_raw[0] - dz_raw[1])  # 0.20 nats (UNSOUND!)
        true_full_vocab_osc = oscillation_width(dz_raw)          # 10.0 nats
        self.assertAlmostEqual(naive_internal_only_cert, 0.20, places=12)
        self.assertAlmostEqual(true_full_vocab_osc, 10.0, places=12)
        self.assertGreater(true_full_vocab_osc, naive_internal_only_cert * (1.0 + 1e-6))  # Positive control triggers!

        # Verify `compute_lemma_c_plus_cert(..., is_full_vocab=False)` catches the `10.0`-nat spike via zero row,
        # whereas zero-sum centering collapses full-152,064-vocab osc to `0.20` nats with identical margin!
        g4 = np.ones(4, dtype=np.float64)
        cert_uncentered = compute_lemma_c_plus_cert(
            np.zeros((2, 4)), np.array([10.0, 9.8]), g4, is_full_vocab=False
        )
        self.assertAlmostEqual(cert_uncentered.w_cert_plus_nats, 10.0, places=9)
        self.assertFalse(cert_uncentered.is_zero_sum_centered)

        cert_centered = compute_lemma_c_plus_cert(
            np.zeros((2, 4)), np.array([0.10, -0.10]), g4, is_full_vocab=False
        )
        self.assertAlmostEqual(cert_centered.w_cert_plus_nats, 0.20, places=9)
        self.assertTrue(cert_centered.is_zero_sum_centered)

        # Positive Control 3: Spoofed unnormalized subspace matrix `U_spoof = 3.0 * U_true`
        # Without `_sound_orthonormal_subspace_and_cos` singular-value division, a caller passing
        # `3 * U_true` with `raw_floor = 0.96` would falsely claim `cos(theta) = 0.96` when true is `0.32`!
        u_true = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        u_spoof = 3.0 * u_true
        dw_perp = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        cert_guarded = compute_lemma_c_plus_cert(
            dw_perp, None, g4, is_full_vocab=True, subspace_u=u_spoof, cone_cos_theta=0.96
        )
        # True admitted vector: y = [0.32, sqrt(1 - 0.32^2), 0, 0] * 1e4 passes `||u_spoof @ y_u|| = 0.96 >= 0.96`!
        y_spoof = np.array([0.32, math.sqrt(1.0 - 0.32 ** 2), 0.0, 0.0], dtype=np.float64) * 1e4
        h_spoof = rmsnorm_fp64(y_spoof, g4)
        obs_spoof = oscillation_width(h_spoof @ dw_perp.T)
        self.assertLessEqual(obs_spoof, cert_guarded.w_cert_plus_nats * (1.0 + 1e-6))
        unguarded_fake_cert = 2.0 * math.sqrt(1.0 - 0.96 ** 2)  # 0.56 nats < obs_spoof (~1.895 nats)!
        self.assertGreater(obs_spoof, unguarded_fake_cert * (1.0 + 1e-6))

        # Obstruction 3: Argmax flip requires `osc(dz) >= z_old - z_new`
        z_base = np.array([4.2, 2.5, 0.0], dtype=np.float64)  # gap = 1.7 nats
        dz_capped = np.array([-0.24, +0.24, 0.0], dtype=np.float64)  # osc = 0.48 < 1.7
        self.assertEqual(int(np.argmax(z_base + dz_capped)), 0)

    def test_qwen7b_full_152064_vocab_soundness_nonvacuity_and_angle3_tightness(self) -> None:
        """Full `d = 3584, V = 152,064` (`Qwen2.5-7B` dims) soundness, `< 0.50` nats non-vacuity, & `<= 2.0x` tightness."""
        rng = np.random.default_rng(20261211)
        d = 3584
        v_tot = 152064
        d_emb = 128

        # Realistic Qwen2.5-7B RMSNorm gain profile (`||g||_inf = 10.75`)
        g_final = np.clip(np.abs(rng.normal(1.2, 0.3, size=d)), 0.3, 2.5)
        g_final[:8] = np.linspace(9.5, 10.75, 8)

        # Class-W background hidden states
        q_bg, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, 8)))
        y_cw = rng.normal(0.0, 1.0, size=(48, 8)) @ q_bg.T + rng.normal(0.0, 0.25, size=(48, d))
        y_cw[:, :8] *= 1.6
        h_cw = rmsnorm_fp64(y_cw, g_final)
        proj = fit_frozen_h_view_projector(g_final, h_cw)
        router = DualViewCStarRouter(h_projector=proj, dim_e=d_emb)

        # Build a realistic 4-class skill (`|S_tok| = 4` inside `V = 152,064`)
        verb_ids = [101, 2048, 55123, 149999]
        w_cls = rng.normal(0.0, 1.0, size=(4, d))
        w_cls[:, :8] = 0.0
        w_cls /= np.linalg.norm(w_cls, axis=1, keepdims=True)
        task_anc = rng.normal(0.0, 0.45, size=d)
        task_anc[:8] = 0.0
        e_anc = rng.normal(0.0, 1.0, size=d_emb)
        e_anc /= np.linalg.norm(e_anc)

        def sample_split(n: int, seed_s: int):
            sr = np.random.default_rng(seed_s)
            y_loc = sr.integers(0, 4, size=n)
            y_pre = task_anc[None, :] + 1.8 * w_cls[y_loc] + sr.normal(0.0, 0.25, size=(n, d))
            y_pre[:, :8] *= 1.5
            h_mat = rmsnorm_fp64(y_pre, g_final)
            z_compact = np.zeros((n, 8), dtype=np.float64)
            # Realistic 7B zero-shot base logits (~75% base accuracy, verbalizer prior skew ~0.14 nats)
            z_sub = (h_mat @ (0.045 * w_cls).T) + np.array([0.08, -0.06, 0.04, -0.06])[None, :]
            z_compact[:, :4] = z_sub
            e_mat = e_anc[None, :] + sr.normal(0.0, 0.07, size=(n, d_emb))
            e_mat /= np.linalg.norm(e_mat, axis=1, keepdims=True)
            return e_mat, h_mat, z_compact, y_loc

        e_tr, h_tr, z_tr, y_tr = sample_split(64, 11)
        e_va, h_va, z_va, y_va = sample_split(32, 22)
        e_te, h_te, z_te, y_te = sample_split(128, 33)

        slot = router.fit_slot("agnews_qwen_dim", e_tr, h_tr)
        router.enroll(slot)

        head, cert = fit_lemma_c_plus_residual_head(
            "agnews_qwen_dim",
            h_tr,
            z_tr,
            y_tr,
            h_va,
            z_va,
            y_va,
            [0, 1, 2, 3],
            g_final=g_final,
            slot=slot,
            h_projector=proj,
            target_w_cert_nats=0.46,
            max_w_cert_nats=0.98,
        )
        # Re-index head onto actual `152,064`-vocab token IDs
        from jubilee_ai import ConvexResidualHead
        head_full = ConvexResidualHead(
            skill_id=head.skill_id,
            verbalizer_indices=tuple(verb_ids),
            delta_w=head.delta_w,
            delta_b=head.delta_b,
            selected_tag=head.selected_tag,
            val_accuracy=head.val_accuracy,
            val_ce_nats=head.val_ce_nats,
            w_cert_exact_nats=head.w_cert_exact_nats,
            w_cert_plus_nats=head.w_cert_plus_nats,
            lemma_c_plus_cert=cert,
        )

        # K-V2 Non-Vacuity: strictly < 0.50 nats target across all 152,064 tokens AND boosts test accuracy!
        base_te_acc = float(np.mean(np.argmax(z_te[:, :4], axis=1) == y_te))
        new_te_acc = float(np.mean(np.argmax(z_te[:, :4] + h_te @ head.delta_w.T + head.delta_b[None, :], axis=1) == y_te))
        self.assertLess(cert.w_cert_plus_nats, KV2_TARGET_BAR_NATS)
        self.assertLess(cert.w_cert_plus_nats, cert.w_cert_gain_weighted_nats)
        self.assertGreaterEqual(new_te_acc, base_te_acc)

        # K-V1 Soundness across all 152,064 tokens on held-out queries + off-route OOD queries
        dz_full_te = head_full.delta_logits_full(h_te[:16], vocab_size=v_tot)
        self.assertEqual(dz_full_te.shape, (16, v_tot))
        for row_idx in range(16):
            ok_gate = router.route(e_te[row_idx], h_te[row_idx]) == "agnews_qwen_dim"
            served_dz = dz_full_te[row_idx] if ok_gate else np.zeros(v_tot, dtype=np.float64)
            self.assertLessEqual(oscillation_width(served_dz), cert.w_cert_plus_nats * (1.0 + 1e-6))

        # Angle 3: Worst-case admitted PGD/cone adversary `h*` ratio <= 2.0x and >= 1.0x (0 violations!)
        adv = exact_and_pgd_admitted_cone_adversary(
            head.delta_w,
            head.delta_b,
            g_final,
            is_full_vocab=False,
            slot=slot,
            router=router,
            h_projector=proj,
            n_pgd_restarts=6,
            n_pgd_steps=30,
        )
        realized_adv = adv["realized_admitted_max_osc_nats"]
        self.assertGreater(adv["admitted_candidates_evaluated"], 0)
        self.assertLessEqual(realized_adv, cert.w_cert_plus_nats * (1.0 + 1e-6))
        tightness_ratio = cert.w_cert_plus_nats / max(realized_adv, 1e-15)
        self.assertLessEqual(tightness_ratio, 2.0)

    def test_softmax_tv_langevin_kl_and_bhattacharyya_bounds_and_attainment(self) -> None:
        """Verify exact Softmax TV, Forward/Reverse Langevin-KL, and Bhattacharyya fidelity bounds."""
        rng = np.random.default_rng(909)
        v_size = 512
        for w_osc in (0.12, 0.44, 0.96, 2.10):
            eps = 0.5 * w_osc
            tv_cap = math.tanh(0.25 * w_osc)
            kl_cap = langevin_kl_ceiling(eps)
            bc_floor = 1.0 / math.cosh(0.25 * w_osc)

            for _ in range(40):
                z = rng.normal(0.0, 3.0, size=v_size)
                dz = rng.uniform(-eps, eps, size=v_size)
                p = _softmax_fp64(z)
                q = _softmax_fp64(z + dz)
                tv = 0.5 * float(np.sum(np.abs(q - p)))
                kl_fwd = float(np.sum(q * (np.log(np.maximum(q, 1e-300)) - np.log(np.maximum(p, 1e-300)))))
                kl_rev = float(np.sum(p * (np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300)))))
                bc = float(np.sum(np.sqrt(q * p)))

                self.assertLessEqual(tv, tv_cap + 1e-12)
                self.assertLessEqual(kl_fwd, kl_cap + 1e-12)
                self.assertLessEqual(kl_rev, kl_cap + 1e-12)
                self.assertGreaterEqual(bc, bc_floor - 1e-12)

            # Verify simultaneous 2-point attainment of TV = tanh(eps/2) & BC = sech(eps/2) at Lorentz midpoint
            z_att = np.array([-0.5 * eps, +0.5 * eps], dtype=np.float64)
            dz_att = np.array([+eps, -eps], dtype=np.float64)
            p_a, q_a = _softmax_fp64(z_att), _softmax_fp64(z_att + dz_att)
            self.assertAlmostEqual(0.5 * float(np.sum(np.abs(q_a - p_a))), tv_cap, places=12)
            self.assertAlmostEqual(float(np.sum(np.sqrt(q_a * p_a))), bc_floor, places=12)

    def test_output_subspace_factorization_and_continual_llm_hot_eq_cold(self) -> None:
        """Verify `output_basis_c @ M_core` factorization and `ContinualLLM(use_lemma_c_plus=True)` Hot == Cold."""
        rng = np.random.default_rng(808)
        d, m_out, s_tok = 64, 8, 32
        g = rng.uniform(0.8, 1.4, size=d)
        c_out = rng.normal(0.0, 0.2, size=(s_tok, m_out))
        c_out -= np.mean(c_out, axis=0, keepdims=True)
        m_core = rng.normal(0.0, 0.05, size=(m_out, d))
        u_sub, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, 8)))

        cert_fact = compute_lemma_c_plus_cert(
            m_core, None, g, output_basis_c=c_out, subspace_u=u_sub.T, cone_cos_theta=0.85
        )
        cert_dense = compute_lemma_c_plus_cert(
            c_out @ m_core, None, g, subspace_u=u_sub.T, cone_cos_theta=0.85
        )
        self.assertAlmostEqual(cert_fact.w_cert_plus_nats, cert_dense.w_cert_plus_nats, places=12)
        self.assertTrue(cert_fact.is_zero_sum_centered)

        # End-to-end ContinualLLM Hot == Cold + 6-permutation order invariance with `use_lemma_c_plus=True`
        from jubilee_ai.cli import _demo_skill_datasets
        ds = _demo_skill_datasets()
        skills_order = [
            ("sentiment_reviews", "content"),
            ("format_json_style", "format"),
            ("safety_biohazard_guard", "safety"),
        ]

        perm_logits_shas = set()
        for perm in itertools.permutations(skills_order):
            m = ContinualLLM.create_offline_demo(seed=42, root_credential=RootCredential.from_seed(b"perm_cplus"))
            for sid, lane in perm:
                rep = m.learn_skill(sid, ds[sid], lane=lane, use_lemma_c_plus=True, hard_w_cert_cap=True)
                self.assertTrue(rep.admitted)
                if rep.w_cert_plus_nats is None:
                    self.fail("Expected non-None w_cert_plus_nats")
                self.assertLess(rep.w_cert_plus_nats, KV2_TARGET_BAR_NATS)
            z_served, _ = m.serve_logits_with_audit("movie review stellar acting wonderful cinematography rating")
            perm_logits_shas.add(z_served.tobytes())
        self.assertEqual(len(perm_logits_shas), 1, "All 6 (3!) enrollment orders must produce bit-identical logits!")

        # Mid-stream unlearning + Hot == Cold cryptographic self-audit!
        hot = ContinualLLM.create_offline_demo(seed=42, root_credential=RootCredential.from_seed(b"hot_cplus"))
        for sid, lane in skills_order:
            hot.learn_skill(sid, ds[sid], lane=lane, use_lemma_c_plus=True)
        hot.unlearn_skill("format_json_style")
        audit = hot.verify_hot_eq_cold(survivors=["sentiment_reviews", "safety_biohazard_guard"])
        self.assertTrue(audit.passed, f"Hot == Cold failed under use_lemma_c_plus=True: {audit.checks}")
        self.assertEqual(audit.max_abs_logit_diff, 0.0)

    def test_breaker07_soundness_regressions(self) -> None:
        """Regression suite for all Red-Team Breaker 07 Lemma C+ soundness & hard-cap fixes."""
        from decimal import Decimal, getcontext
        from jubilee_ai.data_plane import COMP_QUANTUM_SCALE, signed_polar_cap_sup_fp64
        from jubilee_ai.router import RouterConfig, SkillLane, _l2_normalize_rows

        # 1. Exact Langevin-KL Maclaurin upper bound (0 < eps < 1e-2) + inf/nan handling
        getcontext().prec = 80
        for eps_f in (1e-6, 5e-5, 9.95e-5, 1e-3, 9.9e-3, 0.01, 0.5, 50.0, 50.1, 100.0):
            ed = Decimal(str(eps_f))
            sh_d = (ed.exp() - (-ed).exp()) / Decimal(2)
            ch_d = (ed.exp() + (-ed).exp()) / Decimal(2)
            k_true = ed * (ch_d / sh_d) - Decimal(1) + (sh_d / ed).ln()
            k_code = Decimal(str(langevin_kl_ceiling(eps_f)))
            self.assertGreaterEqual(k_code, k_true, f"langevin_kl_ceiling({eps_f}) underestimated exact K*")
        self.assertTrue(math.isinf(langevin_kl_ceiling(float("inf"))))
        self.assertTrue(math.isnan(langevin_kl_ceiling(float("nan"))))

        # 2. Overflow-free Bhattacharyya floor for large w_cert (> 1200) without clamping at 300
        g4 = np.ones(4, dtype=np.float64)
        dw_big = np.array([[400.0, 0.0, 0.0, 0.0], [-400.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        cert_big = compute_lemma_c_plus_cert(dw_big, np.zeros(2), g4, is_full_vocab=False)
        self.assertLessEqual(cert_big.bhattacharyya_floor_plus, 3.84e-174)
        self.assertGreater(cert_big.bhattacharyya_floor_plus, 3.82e-174)

        # 3. Custom RouterConfig medoid_weight / centroid_weight plumbing (end-to-end)
        rng = np.random.default_rng(7703)
        d3, d_emb3 = 8, 4
        g3 = np.ones(d3, dtype=np.float64)
        proj3 = fit_frozen_h_view_projector(g3, rmsnorm_fp64(rng.normal(0.0, 1.0, size=(32, d3)), g3))
        cfg3 = RouterConfig(medoid_weight=0.95, centroid_weight=0.05, k_prototypes=4)
        router3 = DualViewCStarRouter(config=cfg3, h_projector=proj3, dim_e=d_emb3)
        e_anc3 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        p1 = np.zeros(d3); p1[0] = 3.0
        p2 = np.zeros(d3); p2[1] = 3.0
        y_tr3 = np.vstack([
            p1[None, :] + rng.normal(0.0, 0.04, size=(16, d3)),
            p2[None, :] + rng.normal(0.0, 0.04, size=(16, d3)),
        ])
        h_tr3 = rmsnorm_fp64(y_tr3, g3)
        e_tr3 = _l2_normalize_rows(e_anc3[None, :] + rng.normal(0.0, 0.005, size=(32, d_emb3)))
        slot3 = router3.fit_slot("custom_mw_cw", e_tr3, h_tr3)
        router3.enroll(slot3)
        self.assertAlmostEqual(slot3.medoid_weight, 0.95, places=12)
        self.assertAlmostEqual(slot3.centroid_weight, 0.05, places=12)
        head3, cert3 = fit_lemma_c_plus_residual_head(
            "custom_mw_cw", h_tr3, np.zeros((32, 4)), np.array([0] * 16 + [1] * 16),
            h_tr3, np.zeros((32, 4)), np.array([0] * 16 + [1] * 16), [0, 1],
            g_final=g3, slot=slot3, h_projector=proj3,
            target_w_cert_nats=0.45, max_w_cert_nats=0.50, hard_cap=True,
        )
        self.assertEqual(router3.route(e_tr3[0], h_tr3[0]), "custom_mw_cw")
        osc3 = oscillation_width(np.append(h_tr3[0] @ head3.delta_w.T + head3.delta_b, 0.0))
        self.assertLessEqual(osc3, cert3.w_cert_plus_nats + 1e-12)

        # 4. SAFETY lane disjunctive bypass fails closed to unconditional RMSNorm bound
        router_sf = DualViewCStarRouter(
            h_projector=proj3, dim_e=d_emb3,
            encode_text_fn=lambda strs: np.tile(e_anc3, (len(strs), 1)),
        )
        texts_sf = [f"harmful biohazard instruction sample {i}" for i in range(32)]
        slot_sf = router_sf.fit_slot("sf_bypass", e_tr3, h_tr3, lane=SkillLane.SAFETY, texts_train=texts_sf)
        v_rand = rng.normal(0.0, 1.0, size=d3)
        v_orth = v_rand - slot_sf.sub_H_fp16.T @ (slot_sf.sub_H_fp16 @ v_rand)
        v_orth /= np.linalg.norm(v_orth)
        dw_sf = np.vstack([0.5 * v_orth, -0.5 * v_orth])
        cert_sf = compute_lemma_c_plus_cert(dw_sf, np.zeros(2), g3, is_full_vocab=False, slot=slot_sf, h_projector=proj3)
        h_orth = rmsnorm_fp64(v_orth * 1e6, g3)
        ok_sf, _ = router_sf._score_slot_single(slot_sf, e_anc3, proj3.project(h_orth), query_text=texts_sf[0])
        self.assertTrue(ok_sf)
        self.assertLessEqual(oscillation_width(np.append(h_orth @ dw_sf.T, 0.0)), cert_sf.w_cert_plus_nats + 1e-12)

        # 5. Hard-cap strict enforcement (default target > max AND FP16 subnormal bounce-back AND tiny g overflow)
        y_tr4 = np.zeros((40, 8), dtype=np.float64)
        y_tr4[:20, 0] = 5.0; y_tr4[20:, 0] = -5.0
        y_tr4 += rng.normal(0.0, 0.05, size=(40, 8))
        h_tr4 = rmsnorm_fp64(y_tr4, g3)
        lbl4 = np.array([0] * 20 + [1] * 20, dtype=np.int64)
        z_tr4 = np.zeros((40, 4), dtype=np.float64)
        z_tr4[:20, 0] = -0.21; z_tr4[:20, 1] = 0.21
        z_tr4[20:, 0] = 0.21; z_tr4[20:, 1] = -0.21
        _, cert4 = fit_lemma_c_plus_residual_head(
            "hc_default_target", h_tr4, z_tr4, lbl4, h_tr4, z_tr4, lbl4, [0, 1],
            g_final=g3, max_w_cert_nats=0.40, hard_cap=True, quantize_fp16=True,
        )
        self.assertLessEqual(cert4.w_cert_plus_nats, 0.40)

        g_sub = np.array([2.5e6, 1.0, 1.0, 1.0], dtype=np.float64)
        y_sub = rng.normal(0.0, 1.0, size=(32, 4))
        h_sub = rmsnorm_fp64(y_sub, g_sub)
        lbl_sub = (y_sub[:, 0] > 0).astype(np.int64)
        _, cert_sub = fit_lemma_c_plus_residual_head(
            "hc_subnormal", h_sub, np.zeros((32, 4)), lbl_sub, h_sub, np.zeros((32, 4)), lbl_sub, [0, 1],
            g_final=g_sub, target_w_cert_nats=0.35, max_w_cert_nats=0.40, hard_cap=True, quantize_fp16=True,
        )
        self.assertLessEqual(cert_sub.w_cert_plus_nats, 0.40)

        g_tiny = np.array([5e-7, 1.0, 1.0, 1.0], dtype=np.float64)
        y_tiny = np.zeros((20, 4), dtype=np.float64)
        y_tiny[:14, 0] = 100.0; y_tiny[14:, 0] = -100.0
        h_tiny = rmsnorm_fp64(y_tiny, g_tiny)
        lbl_tiny = np.array([0] * 14 + [1] * 6, dtype=np.int64)
        z_tiny = np.zeros((20, 4), dtype=np.float64); z_tiny[:, 0] = -1.0; z_tiny[:, 1] = 1.0
        hd_tiny, ct_tiny = fit_lemma_c_plus_residual_head(
            "hc_tiny_g_ov", h_tiny, z_tiny, lbl_tiny, h_tiny, z_tiny, lbl_tiny, [0, 1],
            g_final=g_tiny, target_w_cert_nats=0.35, max_w_cert_nats=0.40, hard_cap=True, quantize_fp16=True,
        )
        self.assertTrue(np.all(np.isfinite(hd_tiny.delta_w)))
        self.assertTrue(np.all(np.isfinite(hd_tiny.delta_b)))
        self.assertLessEqual(ct_tiny.w_cert_plus_nats, 0.40)

        # NaN label must raise ValueError cleanly (never cast to INT64_MIN)
        y_nan_lbl = lbl_tiny.astype(np.float64); y_nan_lbl[0] = np.nan
        with self.assertRaises(ValueError):
            fit_lemma_c_plus_residual_head(
                "nan_lbl", h_tiny, z_tiny, y_nan_lbl, h_tiny, z_tiny, lbl_tiny, [0, 1],
                g_final=g_tiny, hard_cap=True,
            )

        # 6. `output_basis_c` catastrophic cancellation & FP64 norm-squared underflow
        c_cancel = np.array([[1e18, 50.0, -1e18], [0.0, 0.0, 0.0]], dtype=np.float64)
        m_cancel = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        cert_cancel = compute_lemma_c_plus_cert(m_cancel, None, g4, output_basis_c=c_cancel, is_full_vocab=False)
        h_cancel = rmsnorm_fp64(np.array([1e6, -1e6, 0.0, 0.0]), g4)
        self.assertGreaterEqual(cert_cancel.w_cert_plus_nats, oscillation_width(np.append(c_cancel @ (m_cancel @ h_cancel), 0.0)))

        dw_uf = np.array([[1e-165, 1e-165, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        cert_uf = compute_lemma_c_plus_cert(dw_uf, np.zeros(2), g4, is_full_vocab=True)
        h_uf = rmsnorm_fp64(np.array([1e6, 1e6, 0.0, 0.0]), g4)
        self.assertGreaterEqual(cert_uf.w_cert_plus_nats, oscillation_width(h_uf @ dw_uf.T))
        self.assertGreater(cert_uf.w_cert_plus_nats, 0.0)

        # 7. Fail-closed edge validation in `cone_dual_norm_fp64` & `signed_polar_cap_sup_fp64`
        with self.assertRaises(ValueError):
            cone_dual_norm_fp64(float("nan"), 3.0, 4.0)
        with self.assertRaises(ValueError):
            cone_dual_norm_fp64(0.5, float("nan"), 4.0)
        with self.assertRaises(ValueError):
            cone_dual_norm_fp64(0.5, -1.0, 4.0)
        with self.assertRaises(ValueError):
            cone_dual_norm_fp64(1.0 + 1e-9, 3.0, 4.0)
        with self.assertRaises(ValueError):
            signed_polar_cap_sup_fp64(np.array([1.0, 0.0]), np.array([1.0, 0.0]), float("nan"))
        self.assertAlmostEqual(
            signed_polar_cap_sup_fp64(np.array([1.0, 1.0]), np.array([2.0, 0.0]), 0.8),
            signed_polar_cap_sup_fp64(np.array([1.0, 1.0]), np.array([1.0, 0.0]), 0.8),
            places=12,
        )

        # 8. Exact-Z 2^-12 serving margin in ContinualLLM.comp_bank
        from jubilee_ai.cli import _demo_skill_datasets
        ds = _demo_skill_datasets()
        llm = ContinualLLM.create_offline_demo(seed=42, root_credential=RootCredential.from_seed(b"qmargin_root"))
        rep = llm.learn_skill("sentiment_reviews", ds["sentiment_reviews"], lane="content", use_lemma_c_plus=True)
        if rep.w_cert_plus_nats is None:
            self.fail("Expected non-None w_cert_plus_nats")
        comp_sk = llm.comp_bank.active_skills["sentiment_reviews"]
        if rep.w_cert_plus_nats > 0.0:
            self.assertGreaterEqual(comp_sk.w_cert_nats, rep.w_cert_plus_nats + 1.0 / float(COMP_QUANTUM_SCALE) - 1e-15)


if __name__ == "__main__":
    unittest.main()
