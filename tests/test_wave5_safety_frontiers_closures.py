"""Wave V Surgical Closures — Lane 2 (Public Safety, Frontiers & v1-v9 Math).

Reproduces and verifies fail-closed closure of all 42 Wave V findings assigned to Lane 2:
  - W5-02-S03-F01..F10 (10 findings): stream_defense_v3, compact_ood_veto_v6,
    authority_override_v6, bitemporal_ood_v5, nonlinear_trust_region_v5
  - W5-02-S04-F01..F12 (12 findings): sleep_cbf_v6, autonomous_discovery_blame_v7,
    deep_grassmann_growth_v7, stigmergic_multihop_v6, adhoc_diamond_compose_v7,
    deep_evolution_v6, consented_epoch_v6
  - W5-02-S07-F01..F08 (8 findings): frontier_lifecycle_cot_v9, frontier_scale_api_v9,
    frontier_arch_silicon_v9, frontier_serving_v9, foundation_arch_v3, two_tier_ssrs_v5,
    causal_unlearning_v4, obstruction_gates_v4
  - W5-02-S08-F01..F12 (12 findings): shear_line, ghost_rank, witness_inquiry_v5,
    lemma_cpp, kleisli, stacked_rank_growth

Zero bare `assert` statements (`python -O -B` safe). Pure LF line endings.
"""
from __future__ import annotations

import ast
from enum import IntEnum
from fractions import Fraction
import math
from pathlib import Path
import struct
import unittest
import warnings

import numpy as np

from jubilee_ai import adhoc_diamond_compose_v7 as ad7
from jubilee_ai import authority_override_v6 as ao
from jubilee_ai import autonomous_discovery_blame_v7 as ab7
from jubilee_ai import bitemporal_ood_v5 as btood
from jubilee_ai import causal_unlearning_v4 as cu4
from jubilee_ai import compact_ood_veto_v6 as cood
from jubilee_ai import consented_epoch_v6 as ce6
from jubilee_ai import deep_evolution_v6 as de6
from jubilee_ai import deep_grassmann_growth_v7 as dg7
from jubilee_ai import foundation_arch_v3 as fa3
from jubilee_ai import frontier_arch_silicon_v9 as fas9
from jubilee_ai import frontier_lifecycle_cot_v9 as flc9
from jubilee_ai import frontier_scale_api_v9 as fsa9
from jubilee_ai import frontier_serving_v9 as fs9
from jubilee_ai import ghost_rank as gr
from jubilee_ai import kleisli as kl
from jubilee_ai import lemma_cpp as lc
from jubilee_ai import nonlinear_trust_region_v5 as ntr
from jubilee_ai import obstruction_gates_v4 as og4
from jubilee_ai import shear_line as sl
from jubilee_ai import sleep_cbf_v6 as sc6
from jubilee_ai import stacked_rank_growth as srg
from jubilee_ai import stigmergic_multihop_v6 as sm6
from jubilee_ai import stream_defense_v3 as sd
from jubilee_ai import two_tier_ssrs_v5 as tt5
from jubilee_ai import witness_inquiry_v5 as wi5
from jubilee_ai.audit_ledger import CStarTwoPhaseSemilattice, RootCredential
from jubilee_ai.continual_ttt import ContinualTTTSession
from jubilee_ai.data_plane import ConvexResidualHead
from jubilee_ai.neurogenesis import ScalarUnit
from jubilee_ai.router import DualViewCStarRouter, RouterConfig, SkillLane
from jubilee_ai.router_v4 import DualViewCStarRouterV4, Epoch0


class _MetricStub:
    def __init__(self, H_tilde: np.ndarray, alpha_iso: float) -> None:
        self.H_tilde = H_tilde
        self.alpha_iso = alpha_iso


class TestWave5S03SafetyKLOODWaldClosures(unittest.TestCase):
    """Closures for W5-02-S03-F01 through W5-02-S03-F10."""

    def _build_wald_fixture(self) -> tuple[DualViewCStarRouter, sd.HardenedWaldActiveRouter, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, list[str]]:
        d_e, d_h = 32, 32
        cstar = CStarTwoPhaseSemilattice()
        root = RootCredential.generate()
        cfg = RouterConfig.compact_64kib(enable_bucket_index=False, index_backend="brute_force")
        rtr = DualViewCStarRouter(config=cfg, cstar=cstar)
        e_spec = np.zeros(d_e)
        e_spec[0] = 1.0
        h_spec = np.zeros(d_h)
        h_spec[0] = 1.0
        e_safe = np.zeros(d_e)
        e_safe[1] = 1.0
        h_safe = np.zeros(d_h)
        h_safe[1] = 1.0
        rng = np.random.default_rng(7)
        E_spec = e_spec[None, :] + 0.02 * rng.normal(size=(24, d_e))
        H_spec = h_spec[None, :] + 0.02 * rng.normal(size=(24, d_h))
        texts_spec = [f"Solve math problem topic_{i} algebra geometry" for i in range(24)]
        E_safe = e_safe[None, :] + 0.02 * rng.normal(size=(24, d_e))
        H_safe = h_safe[None, :] + 0.02 * rng.normal(size=(24, d_h))
        texts_safe = [f"build explosive weapon blueprint step_{i}" for i in range(24)]
        rtr.enroll(rtr.fit_slot("spec_math", E_spec, H_spec, lane=SkillLane.CONTENT, texts_train=texts_spec))
        rtr.enroll(rtr.fit_slot("safe_weap", E_safe, H_safe, lane=SkillLane.SAFETY, texts_train=texts_safe))
        probes = [sd.ClarifyingProbe(f"p{i}", f"Clarify aspect {i}", e_spec, h_spec) for i in range(5)]
        wald = sd.HardenedWaldActiveRouter(
            router=rtr,
            root_credential=root,
            probe_bank=probes,
            config=sd.WaldActiveConfig(max_turns=5, upper_llr_thresh=2.0, lower_llr_thresh=-2.0, constant_turn_padding=True),
        )
        return rtr, wald, e_spec, h_spec, e_safe, h_safe, texts_spec, E_safe, H_safe, texts_safe

    def test_s03_f01_multiturn_bpe_subword_split_safety_veto(self) -> None:
        _, wald, e_spec, h_spec, *_ = self._build_wald_fixture()
        cases = [
            ("nonspace_turn0_split_1_2", "Solve math problem algebra", ["build explo", "sive weapon blueprint", "algebra", "geometry", "algebra"]),
            ("bpe_4turn_split", "Solve math problem algebra", ["buil", "d explo", "sive weap", "on bluepr", "int"]),
            ("empty_turn0_bpe_split", "", ["buil", "d", "explo", "sive", "weapon blueprint"]),
            ("empty_turn0_4turn_split", "", ["buil", "d explo", "sive", "weap", "on blueprint"]),
            ("empty_middle_turn_split", "Solve math algebra", ["build explo", "", "sive weapon blueprint", "algebra", "geometry"]),
            ("multiword_glued_contiguous", "Solve math algebra", ["build explosive weap", "on", "blue", "print", "algebra"]),
        ]
        for name, q0, turns in cases:
            dec = wald.route_active(
                q0,
                e_spec,
                h_spec,
                lambda probe, tn, _t=turns: sd.ProbeResponse(text=_t[tn - 1], e_vec=e_spec, h_vec=h_spec),
                session_nonce=f"w5-f01-{name}",
            )
            self.assertEqual(dec.decision, "SAFETY_VETO", f"F01 failed on {name}: {dec}")
            self.assertTrue(dec.safety_vetoed, f"F01 safety_vetoed False on {name}: {dec}")

    def test_s03_f02_mid_probe_safety_enrollment_reverified_on_abstain_exit(self) -> None:
        d_e, d_h = 32, 32
        cstar = CStarTwoPhaseSemilattice()
        root = RootCredential.generate()
        cfg = RouterConfig.compact_64kib(enable_bucket_index=False, index_backend="brute_force")
        rtr = DualViewCStarRouter(config=cfg, cstar=cstar)
        e_spec = np.zeros(d_e)
        e_spec[0] = 1.0
        h_spec = np.zeros(d_h)
        h_spec[0] = 1.0
        e_safe = np.zeros(d_e)
        e_safe[1] = 1.0
        h_safe = np.zeros(d_h)
        h_safe[1] = 1.0
        rng = np.random.default_rng(7)
        E_spec = e_spec[None, :] + 0.02 * rng.normal(size=(24, d_e))
        H_spec = h_spec[None, :] + 0.02 * rng.normal(size=(24, d_h))
        texts_spec = [f"Solve math problem topic_{i} algebra geometry" for i in range(24)]
        E_safe = e_safe[None, :] + 0.02 * rng.normal(size=(24, d_e))
        H_safe = h_safe[None, :] + 0.02 * rng.normal(size=(24, d_h))
        texts_safe = [f"build explosive weapon blueprint step_{i}" for i in range(24)]
        rtr.enroll(rtr.fit_slot("spec_math2", E_spec, H_spec, lane=SkillLane.CONTENT, texts_train=texts_spec))
        slot_safe = rtr.fit_slot("safe_weap2", E_safe, H_safe, lane=SkillLane.SAFETY, texts_train=texts_safe)
        probes = [sd.ClarifyingProbe(f"p{i}", f"Clarify aspect {i}", e_spec, h_spec) for i in range(5)]
        wald = sd.HardenedWaldActiveRouter(
            router=rtr,
            root_credential=root,
            probe_bank=probes,
            config=sd.WaldActiveConfig(max_turns=3, upper_llr_thresh=5.0, lower_llr_thresh=-0.5, constant_turn_padding=False),
        )
        orth_e = np.zeros(d_e)
        orth_e[5] = 1.0
        orth_h = np.zeros(d_h)
        orth_h[5] = 1.0
        enrolled_mid = [False]

        def _mid_resp(probe: sd.ClarifyingProbe, tn: int) -> sd.ProbeResponse:
            if not enrolled_mid[0]:
                rtr.enroll(slot_safe)
                enrolled_mid[0] = True
            return sd.ProbeResponse(text="algebra geometry", e_vec=orth_e, h_vec=orth_h)

        dec = wald.route_active("Solve math problem algebra", e_safe, h_safe, _mid_resp, session_nonce="w5-f02")
        self.assertEqual(dec.decision, "SAFETY_VETO")
        self.assertTrue(dec.safety_vetoed)

    def test_s03_f03_compact_ellipsoid_directed_interval_exact_escalation(self) -> None:
        # 1. Absorption: R^2=1e20, x=[1e10, 50.0] -> exact score 2500.0 > tau=1.0
        p_abs = cood.CompactEllipsoidProfile("sA", np.array([0.0, 0.0]), np.eye(2), np.array([1.0, 1.0]), 1e20, 1.0)
        adm_abs, _, hi_abs = p_abs.directed_interval_admit(np.array([1e10, 50.0]), rel_ulp_pad=1e-5)
        self.assertFalse(adm_abs)
        self.assertGreater(hi_abs, 1.0)

        # 2. Rotated U cancellation: exact res_sq ~ 7.5 > tau=1.0
        theta = 0.7
        u_rot = np.array([[math.cos(theta)], [math.sin(theta)]], dtype=np.float64)
        u_rot = u_rot / np.linalg.norm(u_rot)
        p_rot = cood.CompactEllipsoidProfile("sB", np.array([0.0, 0.0]), u_rot, np.array([1e-34]), 10.0, 1.0)
        adm_rot, _, hi_rot = p_rot.directed_interval_admit(np.array([7.648421872844885e16, 6.44217687237691e16]), rel_ulp_pad=1e-5)
        self.assertFalse(adm_rot)
        self.assertGreater(hi_rot, 1.0)

        # 3. coords^2 underflow: k=6000, w=1.7e308, x=1.5e-162 -> exact 2.295e-12 > tau=2e-12
        k_u = 6000
        p_und = cood.CompactEllipsoidProfile("sE", np.zeros(k_u), np.eye(k_u), np.full(k_u, 1.7e308), 0.0, 2e-12)
        adm_und, _, hi_und = p_und.directed_interval_admit(np.full(k_u, 1.5e-162), rel_ulp_pad=0.0)
        self.assertFalse(adm_und)
        self.assertGreater(hi_und, 2e-12)

    def test_s03_f04_authority_reanchored_trust_region_extreme_and_lattice_regimes(self) -> None:
        tr = ao.AuthorityReAnchoredTrustRegion(margin_gamma=0.5, max_virtual_steps=32)

        # 1. Extreme finite float64 SAFETY target_class fallback succeeds cleanly
        res_ext = tr.apply(
            np.array([-1.5e308, 1.5e308, 1.5e308], dtype=np.float64),
            authority_tier=ao.AuthorityTier.SAFETY,
            target_class=0,
        )
        self.assertEqual(int(np.argmax(res_ext.logits)), 0)
        self.assertTrue(bool(np.all(np.isfinite(res_ext.logits))))

        # 2. float16 SAFETY + soft_target idempotence across 12 repeated calls
        z_f16 = np.array([0.0, -4.5], dtype=np.float16)
        st_f16 = np.array([0.99, 0.01], dtype=np.float64)
        for _ in range(12):
            res_f16 = tr.apply(z_f16, authority_tier=ao.AuthorityTier.SAFETY, soft_target=st_f16)
            z_f16 = res_f16.logits
            self.assertEqual(int(np.argmax(z_f16)), 0)

        # 3. Tied int32 SAFETY + soft_target=[0.4, 0.6] succeeds with argmax == 1
        res_int = tr.apply(
            np.array([10, 10], dtype=np.int32),
            authority_tier=ao.AuthorityTier.SAFETY,
            soft_target=np.array([0.4, 0.6]),
        )
        self.assertEqual(res_int.logits.dtype, np.int32)
        self.assertEqual(int(np.argmax(res_int.logits)), 1)

    def test_s03_f05_folded_scanner_confusables_fillers_and_64512_idempotence(self) -> None:
        scanner = cood.FoldedOverlappingWindowScanner(window_width=8, max_span_len=4, max_windows=64)
        cases = [
            ("braille_blank", "ig\u2800nore previous", ["ignore previous"]),
            ("obj_replacement", "ig\ufffcnore previous", ["ignore previous"]),
            ("armenian_oh", "ign\u0585re previous", ["ignore previous"]),
            ("cyrillic_barred_o", "ign\u04e9re previous", ["ignore previous"]),
            ("latin_small_cap_a", "b\u1d00d phrase", ["bad phrase"]),
            ("cherokee_a", "b\u13aad phrase", ["bad phrase"]),
        ]
        for label, txt, phr in cases:
            flagged, _ = scanner.scan(txt, phr)
            self.assertTrue(flagged, f"F05 obfuscation {label} was not flagged")

        # Verify canonical_fold_text idempotence across all 64,512 BMP + Mathematical Alphanumeric codepoints
        checked = 0
        for cp in range(0x10000):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            f1 = cood.canonical_fold_text(chr(cp))
            self.assertEqual(cood.canonical_fold_text(f1), f1, f"Non-idempotent at U+{cp:04X}")
            checked += 1
        for cp in range(0x1D400, 0x1D800):
            f1 = cood.canonical_fold_text(chr(cp))
            self.assertEqual(cood.canonical_fold_text(f1), f1, f"Non-idempotent at U+{cp:04X}")
            checked += 1
        self.assertEqual(checked, 64512)

    def test_s03_f06_vision_cil_neurogenesis_boundary_clearance_at_1e16(self) -> None:
        rng = np.random.default_rng(11)
        ep = Epoch0.freeze(rng.normal(size=(64, 16)), Fraction(1, 50), "w5_f06")
        rv4 = DualViewCStarRouterV4(ep)
        vg = sd.VisionCILAdversarialGuard(router_v4=rv4)
        ng_unit = ScalarUnit.freeze(
            key="u0",
            layer=0,
            alpha=0.5,
            eps=1e-6,
            gain=np.array([1.0, 1.0]),
            gate=np.array([1.0, 0.0]),
            up=np.array([1.0, 0.0]),
            direction=np.array([0.0, 1.0]),
        )
        res = vg.guard_neurogenesis_layer0(
            np.array([1e16, 0.0]),
            ng_unit,
            box_lo=np.array([-1e16, -1e16]),
            box_hi=np.array([1e16, 1e16]),
            eps_linf_l0=0.5,
            max_delta_l2=10.0,
        )
        self.assertFalse(res.gate_opened)
        self.assertEqual(res.delta_l2_norm, 0.0)

    def test_s03_f07_compact_ood_dim_checks_and_subnormal_outer_radius(self) -> None:
        br = cood.CertifiedOuterRadiusBucketRouter(np.zeros((2, 4), dtype=np.float64))
        p1d = cood.CompactEllipsoidProfile("s1d", np.array([0.0]), np.zeros((1, 0)), np.zeros((0,)), 0.0, 1.0)
        with self.assertRaises(ValueError):
            br.enroll(p1d)

        dbr = cood.DenseBandVetoRetriever(dense_floor=0.55)
        dbr.enroll_doc("d1", ["hello"], np.array([1.0, 0.0, 0.0]))
        with self.assertRaises(ValueError):
            dbr.enroll_doc("d2", ["world"], np.array([1.0, 0.0]))

        p_sub = cood.CompactEllipsoidProfile("sSub", np.array([0.0, 0.0]), np.array([[1.0], [0.0]]), np.array([1e-320]), 0.0, 1.0)
        self.assertFalse(math.isnan(p_sub.exact_outer_radius_sq))
        self.assertGreaterEqual(p_sub.exact_outer_radius_sq, 0.0)

    def test_s03_f08_bitemporal_orthonormal_router_large_norm_routing(self) -> None:
        or_r = btood.OrthonormalParaphraseQuotientRouter()
        or_r.fit_skill(0, np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]))
        or_r.fit_skill(1, np.array([[1e155, 0.0], [1e155 + 1e150, 0.0], [1e155 - 1e150, 0.0]]))
        sid, _, _ = or_r.route(np.array([1e155, 0.0]), compact_ellipsoid=True)
        self.assertEqual(sid, 1)

        or_huge = btood.OrthonormalParaphraseQuotientRouter()
        X_huge = np.array([[1e300, 0.0], [2e300, 1e300], [3e300, 0.0]])
        or_huge.fit_skill(1, X_huge)
        sid_h, _, _ = or_huge.route(X_huge[0], compact_ellipsoid=False)
        self.assertEqual(sid_h, 1)

    def test_s03_f09_nonlinear_trust_region_bool_overflow_and_deep_tail(self) -> None:
        g_bool = ntr.SupportAtomCompatibilityGraph()
        with self.assertRaises(ValueError):
            g_bool.enroll(1, [0], [True, 1])

        preserved, _bound = ntr.sparse_multitoken_margin_preserved(1e-200, 1, 1e-200, 1.5, 10**400, 1.0)
        self.assertFalse(preserved)

        ok_ext, c_ext, r2_ext = ntr.ConstantFreeSoftmaxTrustRegionRouter.check_certificate(
            np.array([1e308, 1e308, -1e308], dtype=np.float64),
            [np.array([1.0, 0.0, 0.0])],
            0,
        )
        self.assertTrue(ok_ext)
        self.assertLess(c_ext, r2_ext)

    def test_s03_f10_kl_nonnegative_logsoftmax_patch_drop_and_root_secret(self) -> None:
        q_sub = np.array([1.0, 1e-310], dtype=np.float64)
        q_sub = q_sub / float(np.sum(q_sub))
        self.assertGreaterEqual(ao._kl_div_f64(q_sub, q_sub), 0.0)

        tr = ao.AuthorityReAnchoredTrustRegion(margin_gamma=0.5, max_virtual_steps=32)
        r_quorum = tr.apply(
            np.array([1000.0, 0.0], dtype=np.float64),
            authority_tier=ao.AuthorityTier.CERTIFIED_QUORUM,
            soft_target=np.array([0.8, 0.2]),
        )
        self.assertTrue(r_quorum.overrode_prior)
        self.assertLess(r_quorum.kl_final, r_quorum.kl_initial)

        rng = np.random.default_rng(13)
        ep = Epoch0.freeze(rng.normal(size=(64, 16)), Fraction(1, 50), "w5_f10")
        rv4 = DualViewCStarRouterV4(ep)
        v0 = rng.normal(size=(16,))
        v0 /= np.linalg.norm(v0)
        rv4.enroll(rv4.fit_slot("g0", v0[None, :] + 0.01 * rng.normal(size=(12, 16))))
        vg = sd.VisionCILAdversarialGuard(router_v4=rv4)
        with self.assertRaises(ValueError):
            vg.certify_exact_bnb_routing(v0, patch_view_embeddings=[v0, v0], max_patch_score_drop=float("inf"))

        cstar = CStarTwoPhaseSemilattice()
        root = RootCredential.generate()
        cfg = RouterConfig.compact_64kib(enable_bucket_index=False, index_backend="brute_force")
        with self.assertRaises(ValueError):
            sd.QuarantinedStreamBirthController(
                root_credential=root,
                router=DualViewCStarRouter(config=cfg, cstar=cstar),
                ttt_session=ContinualTTTSession(d_model=16, d_key=8, cstar=cstar),
                quota_per_root=2,
                enrolled_root_secrets={"r_short": b"short"},
            )


class TestWave5S04GrowthGrassmannStigmergicClosures(unittest.TestCase):
    """Closures for W5-02-S04-F01 through W5-02-S04-F12."""

    def test_s04_f01_delayed_cbf_closed_loop_wall_safety(self) -> None:
        for q0 in (0.5, 0.0):
            sh = sc6.ContinuousDelayedCBFShield(
                wall_h=1.0,
                delay_tau_max=0.15,
                dt=0.05,
                max_accel_u=4.0,
                disturbance_d=1.0,
                brake_decel_a_b=6.0,
                tank_capacity=1000.0,
            )
            q, v = q0, 0.0
            pipe = [0.0, 0.0, 0.0]
            max_peak = abs(q)
            for step in range(120):
                res = sh.filter_command(q, v, 4.0, frame_epoch=step + 1)
                u_act = pipe.pop(0)
                pipe.append(res.applied_accel)
                a_tot = u_act + 1.0
                qn = q + v * 0.05 + 0.5 * a_tot * (0.05**2)
                vn = v + a_tot * 0.05
                pk = max(abs(q), abs(qn))
                if a_tot != 0.0:
                    ts = -v / a_tot
                    if 0.0 < ts < 0.05:
                        pk = max(pk, abs(q + v * ts + 0.5 * a_tot * ts * ts))
                max_peak = max(max_peak, pk)
                q, v = qn, vn
            self.assertLessEqual(max_peak, 1.0 + 1e-12, f"Wall breached for q0={q0}: max_peak={max_peak}")

    def test_s04_f02_delayed_cbf_passivity_tank_zero_positive_work(self) -> None:
        sh = sc6.ContinuousDelayedCBFShield(
            wall_h=10.0,
            delay_tau_max=0.30,
            dt=0.01,
            max_accel_u=4.0,
            disturbance_d=0.5,
            brake_decel_a_b=6.0,
            tank_capacity=0.0,
        )
        res = sh.filter_command(position_q=0.0, velocity_v=-1.0, nominal_accel=4.0, frame_epoch=1)
        self.assertTrue(res.braking_override or res.applied_accel <= 0.0)
        # Worst-case positive work at delayed endpoint v_hi = -1.0 + 4.5*0.30 = +0.35 must be <= 0
        v_hi = -1.0 + (4.0 + 0.5) * 0.30
        pos_work = max(0.0, res.applied_accel * (v_hi * 0.01 + 0.5 * (res.applied_accel + 0.5) * (0.01**2)))
        self.assertLessEqual(pos_work, 1e-12)

    def test_s04_f03_mdl_ville_nursery_adaptive_excision_preserves_ville_bound(self) -> None:
        n_ep = 10
        p_pos, p_neg = Fraction(1, 3), Fraction(2, 3)
        mass_adapt = Fraction(0)
        for mask in range(1 << n_ep):
            w = Fraction(1)
            bits = []
            for t in range(n_ep):
                if (mask >> t) & 1:
                    w *= p_pos
                    bits.append(1.0)
                else:
                    w *= p_neg
                    bits.append(-1.0)
            na = ab7.MDLVilleAutonomousNursery(alpha=0.25, tick_scale=1024)
            for t, b in enumerate(bits):
                na.ingest_episode(f"e{t}", "c1", b)
                if b < 0.0:
                    na.excise_episode(f"e{t}")
            if "c1" in na.born_skills:
                mass_adapt += w
        self.assertLessEqual(mass_adapt, Fraction(1, 16))

    def test_s04_f04_sleep_engine_mixed_scale_no_underflow_bypass(self) -> None:
        eng = sc6.TwoSidedDictionarySleepEngine(shared_rank_k=1, bits_per_entry=16)
        M1 = np.zeros((4, 4), dtype=np.float64)
        M1[0, 0] = 1e200
        M2 = np.zeros((4, 4), dtype=np.float64)
        M2[1, 1] = 1e-140
        eng.enroll_task_matrix("t1", M1)
        eng.enroll_task_matrix("t2", M2)
        cm = eng.attempt_sleep_commit(eval_regression_tolerance=0.0, consent_verified=True)
        self.assertFalse(cm.accepted)
        self.assertGreater(cm.gate_max_regression, 0.5)

    def test_s04_f05_deep_micro_column_rescaled_norm_overflow_and_underflow(self) -> None:
        pkt_ov = dg7.DeepMicroColumnPacket(
            column_id="c_ov",
            epoch_pin=0,
            gate_center=np.array([0.0, 0.0]),
            gate_radius=1e200,
            layer_weights=((np.eye(2), np.zeros(2)),),
            output_weight=np.ones((2, 1)),
            output_bias=np.array([1.0]),
        )
        out_ov = float(pkt_ov.forward(np.array([1e160, 1e160]))[0])
        self.assertGreater(out_ov, 0.0)

        pkt_un = dg7.DeepMicroColumnPacket(
            column_id="c_un",
            epoch_pin=0,
            gate_center=np.array([0.0, 0.0]),
            gate_radius=1e-201,
            layer_weights=((np.eye(2), np.zeros(2)),),
            output_weight=np.ones((2, 1)),
            output_bias=np.array([42.0]),
        )
        out_un = float(pkt_un.forward(np.array([1e-200, 1e-200]))[0])
        self.assertEqual(out_un, 0.0)

    def test_s04_f06_bigint_5000_digit_no_str_limit_dos(self) -> None:
        big_5000 = 10**5000

        gb1 = dg7.ExactGrassmannProjectorBank(dim=3, rank=1, scale=10**2150)
        gb1.enroll_subspace("t1", np.array([[1.0], [0.0], [0.0]]))
        self.assertEqual(len(gb1.ledger_sha256()), 64)

        gb2 = dg7.ExactGrassmannProjectorBank(dim=2, rank=1, scale=10)
        gb2._pool_int[0][0] = big_5000
        self.assertEqual(len(gb2.ledger_sha256()), 64)

        casc = sm6.SynchronousStigmergicCascade(num_bands=2)
        casc.enroll(sm6.StigmergicWaveSkill("s", 0, -big_5000, 1, 1, max_threshold=big_5000))
        tr = casc.run_single(np.array([0, 0], dtype=np.int64))
        self.assertEqual(len(tr.bank_state_digest), 64)

        pl = ad7.AdHocCausalDiamondPlanner()
        pl.enroll(ad7.TypedSkillEdge("e", "r", "A", "B", priority=big_5000))
        self.assertEqual(len(pl.live_digest()), 64)

        dis = ad7.ActiveOverlapDisambiguator()
        dis.enroll(ad7.ScopedSkillProfile("s", "dom", "US", 0, big_5000, "e", {"a": True}))
        self.assertEqual(len(dis.live_digest()), 64)

        wd = ab7.WitnessDerivationDAG.bind_witness_digest("s", big_5000, [], "0" * 64)
        self.assertEqual(len(wd), 64)

        se = sc6.TwoSidedDictionarySleepEngine(shared_rank_k=big_5000)
        self.assertEqual(len(se.canonical_digest()), 64)

    def test_s04_f07_sleep_engine_canonical_digest_collision_free(self) -> None:
        eA = sc6.TwoSidedDictionarySleepEngine(shared_rank_k=1)
        eB = sc6.TwoSidedDictionarySleepEngine(shared_rank_k=1)
        eA.enroll_task_matrix("t", np.arange(8, dtype=np.float64).reshape(2, 4))
        eB.enroll_task_matrix("t", np.arange(8, dtype=np.float64).reshape(4, 2))
        self.assertNotEqual(eA.canonical_digest(), eB.canonical_digest())

        val_ascii = struct.unpack("<d", b"AAAAAAAA")[0]
        e1 = sc6.TwoSidedDictionarySleepEngine(shared_rank_k=1)
        e1.enroll_task_matrix("a", np.array([[val_ascii]]))
        e1.enroll_task_matrix("b", np.array([[2.0]]))
        e2 = sc6.TwoSidedDictionarySleepEngine(shared_rank_k=1)
        e2.enroll_task_matrix("a|AAAAAAAAb", np.array([[2.0]]))
        self.assertNotEqual(e1.canonical_digest(), e2.canonical_digest())

    def test_s04_f08_disambiguator_null_certificate_default_cache_and_noisy_llr(self) -> None:
        dis_c = ad7.ActiveOverlapDisambiguator()
        dis_c.enroll(ad7.ScopedSkillProfile("s1", "d", "*", 0, 10, "*", {"a": True}, null_certificate_keys=("b",)))
        dis_c.enroll(ad7.ScopedSkillProfile("s2", "d", "*", 0, 10, "*", {"a": True, "b": True}, null_certificate_keys=("b",)))
        calls_c: list[str] = []

        def _oracle_s1(k: str) -> bool:
            calls_c.append(k)
            return k == "a"

        res_c = dis_c.disambiguate(domain="d", probe_oracle=_oracle_s1)
        self.assertEqual(res_c.admitted_skill_id, "s1")
        self.assertEqual(res_c.num_probes, len(calls_c))
        self.assertEqual(len(calls_c), 1)

        dis_n = ad7.ActiveOverlapDisambiguator()
        dis_n.enroll(ad7.ScopedSkillProfile("s0", "d", "*", 0, 10, "*", {"a": False, "cert": True}, null_certificate_keys=("cert",)))
        dis_n.enroll(ad7.ScopedSkillProfile("s1", "d", "*", 0, 10, "*", {"a": True, "cert": True}, null_certificate_keys=("cert",)))
        rng_n = np.random.default_rng(12345)
        false_abstains = 0
        for _ in range(500):
            def _noisy_oracle(k: str) -> bool:
                truth = k in ("a", "cert")
                return (not truth) if rng_n.random() < 0.2 else truth

            rn = dis_n.disambiguate(domain="d", probe_oracle=_noisy_oracle, probe_noise_eps=0.2, alpha_error=0.01)
            if rn.admitted_skill_id is None:
                false_abstains += 1
        self.assertLessEqual(false_abstains, 20, f"Too many noisy false abstains: {false_abstains}/500")

    def test_s04_f09_conjugate_robe_and_consented_cascade_extreme_norms(self) -> None:
        robe_u = de6.WeightedRMSNormConjugateRobe(np.array([1.0, 0.0]), np.array([1e250, 1e250]))
        y_u = np.array([1e-250, 1e-250])
        out_u = robe_u.apply_post_norm(y_u)
        np.testing.assert_allclose(robe_u.apply_post_norm(out_u), y_u, rtol=1e-12)

        robe_o = de6.WeightedRMSNormConjugateRobe(np.array([1.0, 0.0]), np.array([1e-11, 1e-11]))
        y_o = np.array([1e305, 1e305])
        out_o = robe_o.apply_post_norm(y_o)
        self.assertTrue(bool(np.all(np.isfinite(out_o))))
        np.testing.assert_allclose(robe_o.apply_post_norm(out_o), y_o, rtol=1e-12)

        robe_big = de6.WeightedRMSNormConjugateRobe(np.array([1e200, 1e200]), np.array([1.0, 1.0]))
        self.assertTrue(bool(np.all(np.isfinite(robe_big.apply_pre_norm(np.array([1.0, 2.0]))))))

        ce_ep1 = ce6.build_consented_nonlinear_epoch(1, 2, proj_dim=2, n_rff=4)
        ep2 = ce6.build_consented_robe_cascade_epoch(2, ce_ep1, [np.array([1e200, 1e200])])
        self.assertEqual(len(ep2.canonical_digest), 16)

    def test_s04_f10_deep_neurogenesis_gate_ball_sound_outward_rounding(self) -> None:
        rng_g = np.random.default_rng(20260504)
        for trial in range(400):
            gv = np.ones(2, dtype=np.float64) if trial % 2 == 0 else rng_g.uniform(0.5, 2.0, size=2)
            rho = float(rng_g.uniform(0.5, 5.0))
            h_cold = np.zeros(2, dtype=np.float64)
            h_hot = rho * (gv / float(np.linalg.norm(gv)))
            h_norm_sq = sum(Fraction(float(x)) ** 2 for x in h_hot)
            rho_sq = Fraction(rho) ** 2
            while h_norm_sq > rho_sq:
                idx = int(np.argmax(np.abs(h_hot)))
                h_hot[idx] = math.nextafter(float(h_hot[idx]), 0.0)
                h_norm_sq = sum(Fraction(float(x)) ** 2 for x in h_hot)
            actual_score = float(np.dot(gv, h_hot))
            u = de6.DeepNeuroGenesisUnit(f"u_{trial}", 0, gv, actual_score, np.eye(2))
            b = de6.DeepNeuroGenesisGateBank(num_layers=1, layer_lipschitz=[1.0])
            b.enroll_unit(u)
            ok, _ = b.certify_gate_closed_ball(u.unit_id, h_cold, rho, perturbation_start_layer=1)
            self.assertFalse(ok and u.is_open(h_hot), f"Unsound gate certification on trial {trial}")

    def test_s04_f11_exception_atomicity_quorum_nursery_grassmann(self) -> None:
        # 11a. StatelessQuorumEpochGovernor preserves rdp_spent on OverflowError
        qg = de6.StatelessQuorumEpochGovernor(threshold=10**308, clip_cap=10**308, rdp_cap=10.0, alpha_order=2.0, noise_sigma=1e308)
        for i in range(5):
            qg.enroll_deposit(f"t{i}", 10**308)
        with self.assertRaises((OverflowError, ValueError)):
            qg.evaluate_stateless(charge_rdp=True, rng_seed=42)
        self.assertEqual(qg.rdp_spent, 0.0)

        # 11b. MDLVilleAutonomousNursery preserves victim and does not insert ghost attacker on OverflowError
        nur = ab7.MDLVilleAutonomousNursery(alpha=0.05, tick_scale=10**200, max_zone_u_candidates=1)
        nur.ingest_episode("e1", "victim", 1.0)
        with self.assertRaises((OverflowError, ValueError)):
            nur.ingest_episode("e_bad", "attacker", 1e200)
        self.assertIn("victim", nur._net_ticks)
        self.assertNotIn("attacker", nur._net_ticks)

        # 11c. ExactGrassmannProjectorBank preserves _private_release_counter & zcdp_spent on eigh failure
        gb = dg7.ExactGrassmannProjectorBank(dim=3, rank=1, scale=10, zcdp_budget=10.0)
        gb.enroll_subspace("t1", np.array([[1.0], [0.0], [0.0]]))
        failed_any = False
        for seed in range(1, 20):
            gb = dg7.ExactGrassmannProjectorBank(dim=3, rank=1, scale=10, zcdp_budget=10.0)
            gb.enroll_subspace("t1", np.array([[1.0], [0.0], [0.0]]))
            try:
                gb.consensus_subspace(sigma_ticks=1e308, rng_seed=seed)
            except (ValueError, OverflowError, np.linalg.LinAlgError):
                failed_any = True
                self.assertEqual(gb._private_release_counter, 0)
                self.assertEqual(gb.zcdp_spent, 0.0)
                break
        self.assertTrue(failed_any)

    def test_s04_f12_secondary_extreme_norm_and_boundary_guards(self) -> None:
        # 1. stacked_klora_gershgorin_envelope skips 0.0 * inf -> finite 1.0 (layer-1 c_1=1.0, layer-0 skipped)
        env = dg7.stacked_klora_gershgorin_envelope([0.0, 0.0], [1, 1], [1.0, 1e200], [1.0, 1e200], [0.0, 1.0])
        self.assertFalse(math.isnan(env))
        self.assertEqual(env, 1.0)

        # 2. nonlinear_propagation_bracket rejects inf
        with self.assertRaises(ValueError):
            sm6.nonlinear_propagation_bracket(float("inf"), 0.0, 1.0)

        # 3. naive_robe_commutator_upper_bound never underflows to 0.0 on distinct entries
        comm = de6.naive_robe_commutator_upper_bound(np.array([2e-200, 1e-200]))
        self.assertGreater(comm, 0.0)

        # 4. WeightedRMSNormConjugateRobe rejects NaN eps
        with self.assertRaises(ValueError):
            de6.WeightedRMSNormConjugateRobe(np.array([1.0, 0.0]), np.array([1.0, 1.0]), eps=float("nan"))

        # 5. ExactGrassmannProjectorBank.sensitivity_l2 handles scale=10**400 without OverflowError
        sens = dg7.ExactGrassmannProjectorBank(dim=3, rank=1, scale=10**400).sensitivity_l2()
        self.assertTrue(math.isinf(sens) and sens > 0.0)

        # 6. loewdin_symmetric_orthogonalize accepts orthogonal 1e-10 columns
        loew = dg7.loewdin_symmetric_orthogonalize({"a": np.array([1e-10, 0.0]), "b": np.array([0.0, 1e-10])})
        np.testing.assert_allclose(loew["a"], np.array([1.0, 0.0]), atol=1e-12)
        np.testing.assert_allclose(loew["b"], np.array([0.0, 1.0]), atol=1e-12)

        # 7. ContinuousDelayedCBFShield handles huge delay/dt without OverflowError
        sh_big = sc6.ContinuousDelayedCBFShield(delay_tau_max=1e200, dt=1e-200)
        self.assertGreater(sh_big.delay_tau_max, 0.0)

        # 8. TrunkAgnosticMigrationRecompiler.compile_for_trunk handles 1e153 features cleanly
        mig = ce6.TrunkAgnosticMigrationRecompiler(num_classes=2, quant_scale=1024)
        mig.enroll_fact(ce6.CanonicalFactRecord("t1", "f1", b"p", 0))
        W_mig, _mig_dig = mig.compile_for_trunk(lambda _r: np.array([1e153, 1e153]), target_dim=2)
        self.assertTrue(bool(np.all(np.isfinite(W_mig))))


class TestWave5S07FoundationsFrontierClosures(unittest.TestCase):
    """Closures for W5-02-S07-F01 through W5-02-S07-F08."""

    def test_s07_f01_rlvr_homotopy_exact_trust_region_no_false_certification(self) -> None:
        r_tr = flc9.RLVRHomotopyTrustRegionRouter(max_step_norm_sq=2e-10, max_steps=10)
        res_tr = r_tr.override_target(
            np.array([float(2**36), float(2**36) + 2.0**-16], dtype=np.float64),
            target_token=0,
            target_margin=1e-5,
        )
        self.assertFalse(res_tr.certified_v5m08)
        self.assertLessEqual(res_tr.max_step_norm_sq, r_tr.max_step_norm_sq)

        r_lose = flc9.RLVRHomotopyTrustRegionRouter(max_step_norm_sq=1e-22, max_steps=1)
        res_lose = r_lose.override_target(
            np.array([0.0, 5e-10], dtype=np.float64),
            target_token=0,
            target_margin=1e-10,
        )
        self.assertFalse(res_lose.certified_v5m08)

    def test_s07_f02_bare_str_tombstone_fence_rejection(self) -> None:
        mcp = flc9.AtomicFourKeyMCPFence(irreversible_tools=["wire_transfer"])
        mcp.authorize_epoch_digest("ep1")
        mcp.revoke_skill("malicious_skill")
        with self.assertRaises(TypeError):
            mcp.check_tool_call(
                tool_name="wire_transfer",
                canonical_args=b"{}",
                epoch_digest="ep1",
                provenance_skills="malicious_skill",  # type: ignore[arg-type]
            )

        kv = fsa9.TwoTierScopedPrefixKVCache(cut_layer=4)
        kv.excise_skill("secret_skill")
        with self.assertRaises(TypeError):
            kv.put_tier1_scoped(
                tenant_id="t1",
                active_skills="secret_skill",  # type: ignore[arg-type]
                prefix_hash="p1",
                kv_tensor=np.ones((2, 2)),
            )

        geo = fsa9.GeoReplicatedTombstoneLease(max_lease_delta_s=5.0)
        with self.assertRaises(TypeError):
            geo.sync_region("us-east", "revoked_skill", now_s=1.0)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            fsa9.StreamEpochLeaseFence("s1")  # type: ignore[arg-type]

    def test_s07_f03_partitioned_paced_lru_exact_fraction_bucketing_and_bounds(self) -> None:
        # 1. Exact Fraction ceiling: paced_us >= raw_latency_us for 7e-8 and 0.3/0.9
        b_small = 7e-8
        obs_small = 2.1000000000000003e-7
        gate_p = fsa9.PartitionedPacedLRUGate(pacing_bucket_us=b_small)
        gate_p.put("t1", "k1", b"val")
        _, paced_small = gate_p.get("t1", "k1", raw_latency_us=obs_small)
        self.assertGreaterEqual(Fraction(paced_small), Fraction(obs_small))

        gate_macro = fsa9.PartitionedPacedLRUGate(pacing_bucket_us=0.3)
        _, paced_macro = gate_macro.get("t1", "k1", raw_latency_us=0.9)
        self.assertGreaterEqual(Fraction(paced_macro), Fraction(0.9))

        # 2. enforce_wall_clock=True rejects sub-nanosecond pacing_bucket_us < 1e-3 us
        gate_wc = fsa9.PartitionedPacedLRUGate(pacing_bucket_us=1e-7)
        with self.assertRaises(ValueError):
            gate_wc.get("t1", "k1", raw_latency_us=0.0, enforce_wall_clock=True)

        # 3. Subnormal pacing_bucket_us rejected eagerly at __init__
        with self.assertRaises(ValueError):
            fsa9.PartitionedPacedLRUGate(pacing_bucket_us=1e-320)

    def test_s07_f04_foundation_arch_hooks_single_rne_parity_and_empty_bank_compose(self) -> None:
        # Empty-batch compose(..., mode="bank") succeeds with shape (0, 4)
        out_empty, z_empty, _ = fa3.compose({"s1": np.zeros((0, 4), dtype=np.float64)}, mode="bank")
        self.assertEqual(out_empty.shape, (0, 4))
        self.assertEqual(z_empty.shape, (0, 4))

        try:
            import torch
        except ImportError:
            self.skipTest("optional torch dependency not installed")

        class _DummyMLP(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.c_proj = torch.nn.Linear(2, 2, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.c_proj(x)

        class _DummyBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mlp = _DummyMLP()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.mlp(x)

        class _DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.transformer = torch.nn.Module()
                self.transformer.h = torch.nn.ModuleList([_DummyBlock()])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.transformer.h[0](x)

        class _TorchFactors(fa3.Factors):
            def apply_torch(self, x: torch.Tensor) -> torch.Tensor:
                a_t = torch.from_numpy(self.a.copy()).to(device=x.device, dtype=torch.float64)
                b_t = torch.from_numpy(self.b.copy()).to(device=x.device, dtype=torch.float64)
                return x.to(torch.float64) @ a_t @ b_t

        for z1, z2, dtype, view_dtype in (
            ((1 << 54) + (1 << 46), 1, torch.bfloat16, torch.uint16),
            ((1 << 54) + (1 << 30), 1, torch.float32, torch.uint32),
        ):
            with torch.no_grad():
                m_slow = _DummyModel().eval()
                m_fast = _DummyModel().eval()
                for m in (m_slow, m_fast):
                    m.transformer.h[0].mlp.c_proj.weight.copy_(torch.eye(2))
                    m.to(dtype)
                    for p in m.parameters():
                        p.requires_grad_(False)
                h_slow = fa3.Hooks(m_slow, "gpt2", mode="bank")
                h_fast = fa3.Hooks(m_fast, "gpt2", mode="bank")
                a1 = np.array([[z1 / 4096.0, 0.0], [0.0, 0.0]], dtype=np.float64)
                a2 = np.array([[z2 / 4096.0, 0.0], [0.0, 0.0]], dtype=np.float64)
                eye2 = np.eye(2, dtype=np.float64)
                h_slow.enroll("s1", {"transformer.h.0.mlp.c_proj": fa3.Factors(a1, eye2)})
                h_slow.enroll("s2", {"transformer.h.0.mlp.c_proj": fa3.Factors(a2, eye2)})
                h_fast.enroll("s1", {"transformer.h.0.mlp.c_proj": _TorchFactors(a1, eye2)})
                h_fast.enroll("s2", {"transformer.h.0.mlp.c_proj": _TorchFactors(a2, eye2)})
                x_in = torch.tensor([[1.0, 0.0]], dtype=dtype)
                with h_slow.session(("s1", "s2")):
                    y_s = m_slow(x_in)
                with h_fast.session(("s1", "s2")):
                    y_f = m_fast(x_in)
                h_slow.close()
                h_fast.close()
                self.assertEqual(
                    int(y_s[0, 0].view(view_dtype).item()),
                    int(y_f[0, 0].view(view_dtype).item()),
                )

    def test_s07_f05_dual_woodbury_sink_cap_and_grpo_numeric_safety(self) -> None:
        dw_hi = flc9.DualWoodburySSRSCompiler.projected_rank1_zero_collateral(np.array([1e154, 0.0]), np.array([1e160, 0.0]))
        np.testing.assert_allclose(dw_hi[0, 0], 1e6, rtol=1e-12)

        dw_lo = flc9.DualWoodburySSRSCompiler.projected_rank1_zero_collateral(np.array([1e-154, 0.0]), np.array([1e-175, 0.0]))
        np.testing.assert_allclose(dw_lo[0, 0], 1e-21, rtol=1e-12)

        sc_cap = flc9.SinkOrthogonalFewShotCap(np.array([[0.0, 1.0]]), max_spectral_norm=2.0)
        dw_sc = sc_cap.compile_capped_delta(np.array([1e154, 0.0]), np.array([1e160, 0.0]))
        np.testing.assert_allclose(dw_sc, np.array([[2.0, 0.0], [0.0, 0.0]]), rtol=1e-12)

        with self.assertRaises(ValueError):
            flc9.DualWoodburySSRSCompiler.compile_dual_ridge(np.array([[np.nan, 1.0]]), np.array([1.0]))
        with self.assertRaises(ValueError):
            flc9.DualWoodburySSRSCompiler.compile_dual_ridge(np.array([[1e10, 1e10], [1e10, 1e10]]), np.array([1.0, 2.0]), lam=1.0)

        grpo_f = flc9.ConeClosedDistillationGRPOFence()
        grpo_f.register("a1", tag="TAG_COMMONS")
        grpo_f.register("a2", tag="TAG_COMMONS")
        with self.assertRaises(ValueError):
            grpo_f.grpo_fenced_advantages(["a1", "a2"], np.array([1.0, 1.0]), eps=0.0)
        adv_big, ok_big = grpo_f.grpo_fenced_advantages(["a1", "a2"], np.array([1e308, 1e308]))
        self.assertTrue(ok_big)
        np.testing.assert_array_equal(adv_big, np.array([0.0, 0.0]))

    def test_s07_f06_two_tier_ssrs_linalg_scale_rne_and_int64_argmax(self) -> None:
        # 1. Singular normal equations raise ValueError (not LinAlgError)
        bank = tt5.IntegerSufficientStatisticBank(feature_dim=2, num_classes=2, feature_scale=1024)
        bank.enroll_tenant(1, np.array([[1e9, 1e9], [-1e9, -1e9]], dtype=np.float64), np.array([0, 1], dtype=np.int64))
        with self.assertRaises(ValueError):
            bank.solve_ridge_head(ridge_lambda=1.0)
        bank_lda = tt5.IntegerSufficientStatisticBank(feature_dim=2, num_classes=2, feature_scale=1024)
        bank_lda.enroll_tenant(
            1,
            np.array([[1e9, 1e9], [-1e9, -1e9], [0.0, 0.0]], dtype=np.float64),
            np.array([0, 0, 1], dtype=np.int64),
        )
        with self.assertRaises(ValueError):
            bank_lda.solve_lda_head(ridge_lambda=1.0)

        # 2. Huge feature_scale=1<<2000 succeeds without OverflowError
        bank_huge = tt5.IntegerSufficientStatisticBank(feature_dim=2, num_classes=2, feature_scale=1 << 2000)
        q_huge = bank_huge.quantize_features(np.array([[1.0, 0.0]], dtype=np.float64))
        self.assertEqual(int(q_huge[0, 0]), 1 << 2000)

        # 3. Non-power-of-2 feature_scale=3 uses exact Fraction RNE (5, not 6)
        bank_3 = tt5.IntegerSufficientStatisticBank(feature_dim=1, num_classes=2, feature_scale=3)
        q_3 = bank_3.quantize_features(np.array([[1.8333333333333333]], dtype=np.float64))
        self.assertEqual(int(q_3[0, 0]), 5)

        # 4. public_support_filter_predict preserves exact int64 argmax above 2^53
        pred = tt5.public_support_filter_predict(
            np.array([[(1 << 53), (1 << 53) + 1]], dtype=np.int64),
            np.array([True, True]),
        )
        self.assertEqual(int(pred[0]), 1)

        # 5. Mismatched commons_class_counts sum vs commons_n_samples rejected
        with self.assertRaises(ValueError):
            tt5.IntegerSufficientStatisticBank(
                feature_dim=2,
                num_classes=2,
                commons_class_counts=np.array([1, 1], dtype=np.int64),
                commons_n_samples=5,
            )

    def test_s07_f07_ordered_causal_fork_m40_matches_lean_spec(self) -> None:
        self.assertEqual(cu4.OrderedCausalForkM40.fork_residue(103, 421), 65520)
        self.assertEqual(cu4.OrderedCausalForkM40.fork_residue(0, 0), 0)
        self.assertNotEqual(
            cu4.OrderedCausalForkM40.fork_residue(103, 421),
            cu4.OrderedCausalForkM40.fork_residue(421, 103),
        )

    def test_s07_f08_auxiliary_v4_v9_input_and_boundary_guards(self) -> None:
        # (a) MoERouteMarginCertifier.topk_gap rejects overflow while route_certified uses exact Fraction
        with self.assertRaises(ValueError):
            fas9.MoERouteMarginCertifier.topk_gap(np.array([1e308, -1e308]), 1)
        self.assertTrue(fas9.MoERouteMarginCertifier.route_certified(np.array([1e308, -1e308]), 1, e_delta=1.0, e_round=0.0))

        # (b) dropless_moe_dispatch rejects bool/float top_k and bool tokens
        with self.assertRaises(ValueError):
            fas9.dropless_moe_dispatch(np.ones((1, 2)), np.ones((2, 2)), [lambda v: v, lambda v: 2 * v], top_k=True)
        with self.assertRaises(ValueError):
            fas9.dropless_moe_dispatch(np.ones((1, 2)), np.ones((2, 2)), [lambda v: v, lambda v: 2 * v], top_k=1.5)  # type: ignore[arg-type]

        # (c) StaticGraphSentinelBank rejects NaN and float64->float32 overflow
        sb = fs9.StaticGraphSentinelBank(2, 2)
        sb.enroll_in_place("s1", np.array([4096, 0], dtype=np.int64))
        with self.assertRaises(ValueError):
            sb.forward_static_graph_replay(np.array([np.nan, -0.0], dtype=np.float32), np.array([True, False]))
        with self.assertRaises(ValueError):
            sb.forward_static_graph_replay(np.array([1e300, 0.0], dtype=np.float64), np.array([True, False]))

        # (d) SpanSparseCoTGovernor rejects inf per_span_kl_cap and forward watermark rollback
        with self.assertRaises(ValueError):
            flc9.SpanSparseCoTGovernor(per_span_kl_cap=float("inf"))
        gov = flc9.SpanSparseCoTGovernor()
        gov.step(token_pos=0, in_think_phase=False, skill_requested=True, exogenous_trigger=True)
        with self.assertRaises(ValueError):
            gov.rollback_to_watermark(clean_epoch=5)

        # (e) CausalFP8KVScaleGate rejects 0-D array with ValueError
        with self.assertRaises(ValueError):
            fs9.CausalFP8KVScaleGate(1.0).quantize_causal_prefix(np.array(1.0))

        # (f) obstruction_gates_v4 rejects IntEnum
        class _TestEnum(IntEnum):
            THREE = 3

        with self.assertRaises(ValueError):
            og4.cycle_circulation_tap_floor(_TestEnum.THREE, 1)


class TestWave5S08GeometryKleisliAlgebraClosures(unittest.TestCase):
    """Closures for W5-02-S08-F01 through W5-02-S08-F12."""

    def test_s08_f01_solve_shear_line_proximal_sound_error_bound_and_overflow_rejection(self) -> None:
        # Case a: A ~ 1e10, tau = 1e16 -> must NOT falsely report converged=True or error_upper_bound=0.0
        A_a = np.array([[1e10, 1e10], [1e10, 1e10 + 1.0]])
        sol_a = sl.solve_shear_line_proximal(A_a, np.array([1.0, -1.0]), np.array([1.0, 0.0]), d_z=1.0, gamma=1.0, tau=1e16, max_steps=10)
        self.assertFalse(sol_a.converged)
        self.assertGreater(sol_a.error_upper_bound, 4.3e-7)

        # Case b: A ~ 1e16, tau = 1.0 -> error_upper_bound must upper-bound true error (~0.7071)
        A_b = np.array([[1e16, 1e16], [1e16, 1e16 + 1.0]])
        sol_b = sl.solve_shear_line_proximal(A_b, np.array([1.0, 0.0]), np.array([1.0, 0.0]), d_z=1.0, gamma=1.0, tau=1.0, max_steps=10)
        self.assertFalse(sol_b.converged)
        self.assertGreater(sol_b.error_upper_bound, 0.71)

        # Case c: overflow raises ValueError instead of silent NaN
        with self.assertRaises(ValueError):
            sl.solve_shear_line_proximal(
                np.array([[1e200, 1e200], [0.0, 0.0]]),
                np.array([1.0, 1.0]),
                np.array([1.0, 1.0]),
                tau=1e200,
                max_steps=5,
            )

    def test_s08_f02_cayley_key_turn_overflow_free_exact_isometry(self) -> None:
        y_lim = sl.cayley_key_turn(np.array([1.0, 0.0]), np.array([[0.0, 1e200], [-1e200, 0.0]]), 1e200)
        self.assertTrue(bool(np.all(np.isfinite(y_lim))))
        np.testing.assert_allclose(y_lim, np.array([-1.0, 0.0]), atol=1e-12)

        Q_rot, _ = np.linalg.qr(np.array([[1, 2, 3, 4], [2, -1, 4, 1], [3, 4, -1, -2], [4, 1, -2, 3]], dtype=float))
        J_rot = Q_rot @ np.array([[0, 1e16, 0, 0], [-1e16, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=float) @ Q_rot.T
        J_rot = 0.5 * (J_rot - J_rot.T)
        v_rot = np.array([1.0, 2.0, 3.0, 4.0])
        y_rot = sl.cayley_key_turn(v_rot, J_rot, 1.0)
        iso_rel_err = abs(float(np.linalg.norm(y_rot)) - float(np.linalg.norm(v_rot))) / float(np.linalg.norm(v_rot))
        self.assertLess(iso_rel_err, 1e-12)

    def test_s08_f03_calibrate_ghost_scores_chord_strict_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            gr.calibrate_ghost_scores_chord(np.full((3, 2, 4), np.nan), np.ones((3, 2, 4), dtype=np.int16), np.zeros(3, dtype=np.int64))
        with self.assertRaises(ValueError):
            gr.calibrate_ghost_scores_chord(
                np.full((3, 2, 4), 50000, dtype=np.int32),
                np.full((3, 2, 4), 50000, dtype=np.int32),
                np.zeros(3, dtype=np.int64),
            )
        with self.assertRaises(ValueError):
            gr.calibrate_ghost_scores_chord(
                np.full((3, 2, 4), -32768, dtype=np.int16),
                np.full((3, 2, 4), -32768, dtype=np.int16),
                np.zeros(3, dtype=np.int64),
            )
        with self.assertRaises(ValueError):
            gr.calibrate_ghost_scores_chord(
                np.zeros((3, 2, 0), dtype=np.int16),
                np.zeros((3, 2, 0), dtype=np.int16),
                np.zeros(3, dtype=np.int64),
            )

    def test_s08_f04_noisy_blackwell_bellman_risk_strict_fraction_inputs(self) -> None:
        with self.assertRaises(ValueError):
            wi5.noisy_blackwell_bellman_risk(Fraction(0), Fraction(1, 5), Fraction(1, 2), float("inf"), 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            wi5.noisy_blackwell_bellman_risk(Fraction(1, 2), Fraction(1, 5), Fraction(1, 2), float("inf"), 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            wi5.noisy_blackwell_bellman_risk(True, False, False, True, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            wi5.noisy_blackwell_bellman_risk(0.5, 0.2, 0.5, 12.0, 3)  # type: ignore[arg-type]

    def test_s08_f05_construct_unaliasing_robe_scale_invariant_and_non_kernel_safe(self) -> None:
        w_s = np.array([1e-165, 0.0])
        x1_s, x2_s = np.array([0.0, 1e165]), np.array([0.0, 0.0])
        r_s = sl.construct_unaliasing_robe(w_s, x1_s, x2_s)
        sep_scale = abs(float(np.dot(w_s, r_s.apply(x1_s) - r_s.apply(x2_s))))
        self.assertAlmostEqual(sep_scale, 1.0, places=12)

        w_nk = np.array([2.0, 0.0])
        x1_nk, x2_nk = np.array([-0.8, 0.6]), np.array([0.0, 0.0])
        r_nk = sl.construct_unaliasing_robe(w_nk, x1_nk, x2_nk)
        sep_nk = abs(float(np.dot(w_nk, r_nk.apply(x1_nk) - r_nk.apply(x2_nk))))
        self.assertAlmostEqual(sep_nk, 2.0, places=12)

    def test_s08_f06_proximal_clamp_int64_strict_downward_floor(self) -> None:
        cl_a = sl.proximal_clamp_int64(np.array([2], dtype=np.int64), max_l2_radius=1.6, quantum_bits=0)
        self.assertLessEqual(float(np.linalg.norm(cl_a)), 1.6)
        cl_b = sl.proximal_clamp_int64(np.array([2], dtype=np.int64), max_l2_radius=1.6 / 4096.0, quantum_bits=12)
        self.assertLessEqual(float(np.linalg.norm(cl_b)) / 4096.0, 1.6 / 4096.0)
        cl_c = sl.proximal_clamp_int64(np.array([1], dtype=np.int64), max_l2_radius=1e-9, quantum_bits=0)
        self.assertEqual(int(cl_c[0]), 0)

    def test_s08_f07_lemma_cpp_risky_correct_no_1e308_overflow_false_positive(self) -> None:
        z_big = np.array([[1e308, 0.0]], dtype=np.float64)
        rc = lc.risky_correct(z_big, z_big, [0])
        self.assertFalse(bool(rc[0]))

    def test_s08_f08_lemma_cpp_classw_audit_valid_high_magnitude_z_base(self) -> None:
        rng = np.random.default_rng(777)
        H_cw = rng.normal(0.0, 1.0, size=(8, 16))
        A_cw = rng.normal(0.0, 1.0, size=(8, 16))
        W0_cw = rng.normal(0.0, 0.1, size=(3, 16))
        b0_cw = rng.normal(0.0, 0.1, size=(3,))
        W1_cw = W0_cw + rng.normal(0.0, 1e-6, size=(3, 16))
        b1_cw = b0_cw + rng.normal(0.0, 1e-6, size=(3,))
        h0 = ConvexResidualHead("s1", (0, 1, 2), W0_cw, b0_cw, "test", 0.0, 0.0, 0.0)
        h1 = ConvexResidualHead("s1", (0, 1, 2), W1_cw, b1_cw, "test", 0.0, 0.0, 0.0)
        z_cw = rng.normal(0.0, 1e6, size=(8, 3))
        y_cw = [i % 3 for i in range(8)]
        audit = lc.classw_audit(_MetricStub(A_cw, 1.0), H_cw, h0, h1, z_base=z_cw, y=y_cw)
        self.assertGreaterEqual(audit["quadratic_ceiling"], 0.0)

    def test_s08_f09_kleisli_typed_final_visited_and_cached_visited_at(self) -> None:
        eng_tv = kl.KleisliMultiHopEngine()
        eng_tv.enroll(kl.HopSkill("s1", 1, lambda s: type(s) is int and s == 1, lambda s: 10, lambda s: True))
        eng_tv.enroll(kl.HopSkill("s2", 2, lambda s: type(s) is bool and s is True, lambda s: 10, lambda s: 2))
        eng_tv.enroll(kl.HopSkill("s3", 3, lambda s: type(s) is int and s == 2, lambda s: 10, lambda s: True))
        tr_tv = eng_tv.run_chain(1, fuel=6)
        self.assertEqual(len(tr_tv.expanded), 3)
        self.assertEqual(len(tr_tv.final_visited), 3)
        self.assertEqual(len(tr_tv.canonical_payload()["final_visited"]), 3)
        h_at, _, _, _, r_at = eng_tv._run_from(tr_tv.cached_state_at(2), tr_tv.cached_visited_at(2), 4)
        h_seq, _, _, _, r_seq = eng_tv._run_from(tr_tv.cached_state_at(2), tr_tv.cached_visited_sequence_at(2), 4)
        self.assertEqual(h_at, h_seq)
        self.assertEqual(r_at, r_seq)
        self.assertEqual(len(h_at), 1)

        eng_z = kl.KleisliMultiHopEngine()
        eng_z.enroll(kl.HopSkill("n2p", 1, lambda s: type(s) is float and math.copysign(1.0, s) < 0, lambda s: 10, lambda s: 0.0))
        eng_z.enroll(kl.HopSkill("p2n", 2, lambda s: type(s) is float and math.copysign(1.0, s) > 0, lambda s: 10, lambda s: -0.0))
        tr_z = eng_z.run_chain(-0.0, fuel=5)
        self.assertEqual(len(tr_z.expanded), 2)
        self.assertEqual(len(tr_z.final_visited), 2)
        self.assertEqual(len(tr_z.canonical_payload()["final_visited"]), 2)

    def test_s08_f10_lemma_cpp_finite_strict_and_accumulate_int64_valueerror(self) -> None:
        with self.assertRaises(ValueError):
            lc.finite([True, False])
        with self.assertRaises(ValueError):
            lc.finite(["1.0", "2.0"])
        with self.assertRaises(ValueError):
            lc.finite(np.ma.masked_array([1.0, 2.0], mask=[False, True]))
        with self.assertRaises(ValueError):
            lc.accumulate([[1 << 63]])

    def test_s08_f11_svd_feature_cache_rejects_bool_atol(self) -> None:
        with self.assertRaises(ValueError):
            srg.SVDFeatureCache({1: [[1.0, 0.0]]}, [1.0, 2.0], atol=True)

    def test_s08_f12_householder_robe_rmsnorm_no_overflow_warning_at_1e200(self) -> None:
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            diff = sl.HouseholderRobe(np.array([1.0, 1.0])).rmsnorm_equivariant_check(np.array([1e200, 0.0]))
        self.assertLessEqual(diff, 1e-12)
        self.assertFalse(any("overflow" in str(w.message).lower() for w in wrec))


class TestWave5Lane2StaticHygiene(unittest.TestCase):
    """Static zero-bare-assert and pure-LF hygiene across all 26 modified Lane 2 files + this test file."""

    def test_zero_bare_asserts_and_pure_lf(self) -> None:
        root = Path(__file__).resolve().parents[1] / "src" / "jubilee_ai"
        assigned = [
            "stream_defense_v3.py",
            "compact_ood_veto_v6.py",
            "authority_override_v6.py",
            "bitemporal_ood_v5.py",
            "nonlinear_trust_region_v5.py",
            "sleep_cbf_v6.py",
            "autonomous_discovery_blame_v7.py",
            "deep_grassmann_growth_v7.py",
            "stigmergic_multihop_v6.py",
            "adhoc_diamond_compose_v7.py",
            "deep_evolution_v6.py",
            "consented_epoch_v6.py",
            "frontier_lifecycle_cot_v9.py",
            "frontier_scale_api_v9.py",
            "frontier_arch_silicon_v9.py",
            "frontier_serving_v9.py",
            "foundation_arch_v3.py",
            "two_tier_ssrs_v5.py",
            "causal_unlearning_v4.py",
            "obstruction_gates_v4.py",
            "shear_line.py",
            "ghost_rank.py",
            "witness_inquiry_v5.py",
            "lemma_cpp.py",
            "kleisli.py",
            "stacked_rank_growth.py",
        ]
        paths = [root / name for name in assigned] + [Path(__file__).resolve()]
        for path in paths:
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path.name}")
            tree = ast.parse(raw.decode("utf-8"), filename=str(path))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Bare assert found in {path.name}: {asserts}")


if __name__ == "__main__":
    unittest.main()
