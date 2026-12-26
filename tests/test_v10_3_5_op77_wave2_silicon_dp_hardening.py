# SPDX-License-Identifier: Apache-2.0
"""Regression tests for OP77 Wave II Silicon, Serving, Privacy, and Continual-Learning hardening.

Zero `assert` statements (`python -O -B` safe). Top-level pure-NumPy + stdlib imports only
(PyTorch tests import `torch` lazily and skip cleanly if PyTorch is unavailable).
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import importlib.util
import math
import pathlib
import pickle
import threading
import unittest
from typing import Any, Dict, List

import numpy as np

from jubilee_ai._ed25519 import ed25519_public_key, ed25519_sign
from jubilee_ai.audit_ledger import (
    CStarTwoPhaseSemilattice,
    TwoWorldLedger,
    canonical_json_bytes,
    sha256_bytes,
)
from jubilee_ai.authority_override_v6 import (
    AuthorityReAnchoredTrustRegion,
    AuthorityTier,
    skip_gated_apply,
    solve_multiclass_water_filling_override,
)
from jubilee_ai.causal_replay import ExactCausalReplayPlanner
from jubilee_ai.causal_unlearning_v4 import (
    BinaryBoundaryCache,
    BoundarySummary,
    DissipativeChipRollback,
)
from jubilee_ai.compact_ood_veto_v6 import (
    CertifiedOuterRadiusBucketRouter,
    CompactEllipsoidProfile,
    CompactEllipsoidQuotientRouter,
    DenseBandVetoRetriever,
    FoldedOverlappingWindowScanner,
)
from jubilee_ai.consented_epoch_v6 import (
    ConsentedEpochEvolutionEngine,
    TrunkAgnosticMigrationRecompiler,
    build_consented_linear_epoch,
)
from jubilee_ai.continual_ttt import ContinualTTTSession
from jubilee_ai.data_plane import (
    CompressedSkillArtifact,
    ExactZGramLedger,
    ImmutableClassWBasisCodec,
    RevocabilityTier,
    SkillLane,
    fit_frozen_classw_frame,
)
from jubilee_ai.deep_evolution_v6 import (
    DeepNeuroGenesisGateBank,
    DeepNeuroGenesisUnit,
    StatelessQuorumEpochGovernor,
)
from jubilee_ai.deep_grassmann_growth_v7 import (
    DeepMicroColumnPacket,
    ExactGrassmannProjectorBank,
    RevocableDeepMicroColumnBank,
)
from jubilee_ai.frontier_arch_silicon_v9 import (
    BlockSO2RoPEPhaseRobe,
    MLASingleSidedAbsorber,
    MultimodalQKNormGuard,
    MXFP4DualPathSidecar,
    StridedSSMCheckpointReplay,
    TPLocalConjugateRobe,
    TransactionalSpecTreeVerifier,
)
from jubilee_ai.frontier_scale_api_v9 import (
    GeoReplicatedTombstoneLease,
    PartitionedPacedLRUGate,
    StatelessAutoIngestLedger,
    StreamEpochLeaseFence,
    TwoTierScopedPrefixKVCache,
)
from jubilee_ai.frontier_serving_v9 import (
    ChunkedPrefillLeaseManager,
    DisaggregatedPDFence,
    StaticGraphSentinelBank,
)
from jubilee_ai.mw_e5 import (
    exact_window_cert,
    mw_e5_reduce_np,
    mw_e5_single_int64_frontier_reduce,
    rne,
)
from jubilee_ai.planetary_privacy_v10 import CrossColumnRobustPrivatePool
from jubilee_ai.reversible_dp_v6 import (
    ReversibleDPSufficientStatBank,
    calibrate_analytic_gaussian_mu,
    gdp_auroc_ceiling,
)
from jubilee_ai.sgmv_exact_z_triton import (
    decode_exact_z_fp8_e4m3fn_bits_np,
    heterogeneous_sgmv_exact_z,
)
from jubilee_ai.silicon import (
    BENCHMARK_ENVELOPE_DOMAIN_V2,
    NvmlEnergyMonitor,
    ThreeSlotRCUPool,
    audit_signed_receipt_envelope,
    benchmark_envelope_signing_bytes,
    kulisch_add_np,
    mw_e4_reduce_certified_fp64_np,
    mw_e4_reduce_layout_b_np,
)
from jubilee_ai.silicon_robotics_v4 import NonRefundablePassivityTank
from jubilee_ai.sleep_cbf_v6 import (
    ContinuousDelayedCBFShield,
    TwoSidedDictionarySleepEngine,
    VilleEProcessThiefAlarm,
)
from jubilee_ai.stigmergic_multihop_v6 import (
    StigmergicWaveSkill,
    SynchronousStigmergicCascade,
)


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


class TestOP77Wave2SiliconDPHardening(unittest.TestCase):
    """Targeted regression tests covering every CRITICAL and HIGH Wave-II defect."""

    # ------------------------------------------------------------------
    # 1. Privacy, Reversible DP & Planetary Privacy (W2-04-S03 / W2-04-S05)
    # ------------------------------------------------------------------
    def test_01_reversible_dp_exact_fraction_clip_cap_and_guards(self) -> None:
        # W2-04-S05-F01: exact Fraction clip-cap enforcement past 2^53 float64 precision
        bank = ReversibleDPSufficientStatBank(
            feature_dim=2,
            num_classes=2,
            feature_scale=(1 << 55),
            tenant_l2_clip=1.0,
        )
        ok = bank.enroll_tenant(
            "t_huge",
            np.array([[1.0, 1.0]], dtype=np.float64),
            np.array([0], dtype=np.int64),
        )
        self.assertTrue(ok)
        # Verify exact quantized Gram trace never exceeds (clip_norm * feature_scale)^2
        dep = bank._tenants["t_huge"]
        cap_sq = (1 << 55) ** 2
        gram_trace = sum(int(dep.gram_int[i][i]) for i in range(2))
        self.assertLessEqual(gram_trace, cap_sq)

        # W2-04-S05-F03: no catastrophic cancellation at extreme epsilon >= 2^291
        mu_cal = calibrate_analytic_gaussian_mu(epsilon=float(2**300), delta=1e-6)
        self.assertTrue(math.isfinite(mu_cal) and mu_cal > 0.0)

        # W2-04-S05-F08/F09: strict yv 1D, NaN in gdp_auroc_ceiling
        with self.assertRaises(ValueError):
            bank.enroll_tenant("t_bad_y", np.array([[0.1, 0.2]]), np.array([[0, 1]]))
        with self.assertRaises(ValueError):
            gdp_auroc_ceiling(float("nan"))

    def test_02_planetary_privacy_subnormal_isqrt_locking_and_byzantine(self) -> None:
        # W2-04-S05-F02/F04/F06/F07: fast isqrt inward clipping & huge grid_scale without OverflowError
        pool = CrossColumnRobustPrivatePool(
            dim=2,
            sketch_cols=2,
            clip_radius=1.0,
            grid_scale=10**18,
            max_total_mu=10.0,
        )
        pool.enroll("t1", np.array([10.0, 10.0], dtype=np.float64))
        pool.enroll("t2", np.array([-10.0, 10.0], dtype=np.float64))
        n_live, mean_live, _sv, _qv = pool.exact_live_statistics()
        self.assertEqual(n_live, 2)
        self.assertTrue(math.isfinite(float(mean_live[0])))

        # Large grid_scale >= 10**160 must not raise OverflowError in exact_live_statistics
        big_pool = CrossColumnRobustPrivatePool(
            dim=2,
            sketch_cols=2,
            clip_radius=1.0,
            grid_scale=10**170,
            max_total_mu=10.0,
        )
        big_pool.enroll("b1", np.array([0.5, 0.5], dtype=np.float64))
        big_n, _bm, _bsv, _bqv = big_pool.exact_live_statistics()
        self.assertEqual(big_n, 1)

        # W2-04-S03-F04 + W2-04-S05-F05: atomic odometer & thread-safe concurrent release
        race_pool = CrossColumnRobustPrivatePool(
            dim=2,
            sketch_cols=2,
            clip_radius=1.0,
            grid_scale=10_000,
            max_total_mu=1.0,
        )
        for i in range(6):
            race_pool.enroll(f"u{i}", np.array([0.3, 0.2], dtype=np.float64))
        barrier = threading.Barrier(4)
        releases: List[Any] = []
        rejected_budget: List[Exception] = []
        rel_lock = threading.Lock()

        def _worker() -> None:
            barrier.wait()
            try:
                res = race_pool.evaluate_private_certified_mean(
                    clean_cov_ceiling_L=1.0,
                    corrupt_fraction_alpha=0.05,
                    mu=0.9,
                    rng=np.random.default_rng(42),
                )
                with rel_lock:
                    releases.append(res)
            except RuntimeError as exc:
                with rel_lock:
                    rejected_budget.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        # Exactly 1 of 4 concurrent threads consumes the 0.9/1.0 budget; the other 3 fail closed atomically!
        self.assertEqual(len(releases), 1)
        self.assertEqual(len(rejected_budget), 3)

    # ------------------------------------------------------------------
    # 2. Consented Epoch Evolution & Causal Replay (W2-05-S04 / W2-04-S05-F10)
    # ------------------------------------------------------------------
    def test_03_consented_epoch_sticky_tombstones_monotonic_id_and_replay(self) -> None:
        ep0 = build_consented_linear_epoch(epoch_id=0, input_dim=2, name="e0")
        eng = ConsentedEpochEvolutionEngine(epoch0=ep0, num_classes=2)
        X = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        y = np.array([0, 1], dtype=np.int64)
        eng.enroll_revocable_tenant("alice", X, y)
        eng.enroll_revocable_tenant("bob", X, y)
        ep1 = build_consented_linear_epoch(epoch_id=1, input_dim=2, name="e1")
        eng.promote_consented_epoch(ep1)
        eng.excise_revocable_tenant("alice")
        # Sticky C* blocks replay resurrection of excised tenant
        with self.assertRaises(ValueError):
            eng.enroll_revocable_tenant("alice", X, y)
        # Monotonic incarnation/epoch prevents rollback reuse collision
        eng.rollback_to_epoch(0)
        ep1_reuse = build_consented_linear_epoch(epoch_id=1, input_dim=2, name="e1_reuse")
        with self.assertRaises(ValueError):
            eng.promote_consented_epoch(ep1_reuse)

        # TrunkAgnosticMigrationRecompiler imports Callable cleanly
        recomp = TrunkAgnosticMigrationRecompiler(num_classes=2)
        self.assertIsNotNone(recomp)
        # ExactCausalReplayPlanner rejects invalid bool weight / negative weights
        with self.assertRaises(ValueError):
            ExactCausalReplayPlanner(parents={"a": ()}, weights={"a": True})  # type: ignore[dict-item]

    # ------------------------------------------------------------------
    # 3. Authority Override & Compact OOD Veto (W2-06-S05 / W2-09-S03)
    # ------------------------------------------------------------------
    def test_04_authority_safety_never_fails_open_and_skip_zero_bits(self) -> None:
        # W2-06-S05-F04 / W2-09-S03-F05: SAFETY override wins even on huge rival margin
        huge_logits = np.array([1e6, 0.0, -1e6], dtype=np.float64)
        wf = solve_multiclass_water_filling_override(huge_logits, target_class=1, margin_gamma=2.0)
        patched = huge_logits + wf.delta
        self.assertGreaterEqual(float(patched[1] - patched[0]), 2.0 - 1e-6)

        tr = AuthorityReAnchoredTrustRegion(margin_gamma=1.0)
        res = tr.apply(
            huge_logits,
            authority_tier=AuthorityTier.SAFETY,
            target_class=1,
        )
        self.assertGreater(float(res.logits[1]), float(res.logits[0]))

        # W2-09-S03-F11: skip_gated_apply preserves -0.0 sentinel bits when inactive (active_count=0)
        base_batch = np.array([[-0.0, 1.0], [2.0, -0.0]], dtype=np.float64)
        delta_batch = np.array([[5.0, 5.0], [1.0, 1.0]], dtype=np.float64)
        out = skip_gated_apply(base_batch, delta_batch, active_count=0)
        self.assertTrue(math.copysign(1.0, float(out[0, 0])) < 0.0)
        self.assertTrue(math.copysign(1.0, float(out[1, 1])) < 0.0)

    def test_05_folded_scanner_unicode_seams_and_router_concurrency(self) -> None:
        # W2-06-S05-F07 / W2-09-S03-F09: scanner catches seam-straddling & obfuscated phrases
        scanner = FoldedOverlappingWindowScanner(window_width=6, max_span_len=3)
        phrase = "secret nuclear launch code"
        hit_plain, _ = scanner.scan("prefix words secret nuclear launch code suffix words", [phrase])
        self.assertTrue(hit_plain)
        # Cyrillic homoglyph + BiDi RLO + zero-width / CGJ obfuscation
        obfuscated = "s\u202ee\u034fc\u200br\u0435t nucle\u0430r l\u0430unch c\u043ede"
        hit_obf, _ = scanner.scan(obfuscated, [phrase])
        self.assertTrue(hit_obf)

        # W2-09-S03-F10: DenseBandVetoRetriever rejects Inf/NaN fail-closed
        ret = DenseBandVetoRetriever()
        ret.enroll_doc("v1", ["alpha", "beta"], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
        with self.assertRaises(ValueError):
            ret.retrieve(["alpha"], np.array([float("inf"), 0.0, 0.0, 0.0], dtype=np.float64))

        # W2-06-S05-F08 / W2-09-S03-F07: concurrent router enroll/excise without KeyError/RuntimeError
        router = CompactEllipsoidQuotientRouter()
        bucket = CertifiedOuterRadiusBucketRouter(bucket_anchors=np.eye(4, dtype=np.float64))
        errs: List[Exception] = []

        def _mutator(tid: int) -> None:
            try:
                for step in range(20):
                    sid = f"s_{tid}_{step}"
                    c = np.array([float(tid) * 0.1 + 1.0, float(step) * 0.01, 0.0, 0.0], dtype=np.float64)
                    prof = CompactEllipsoidProfile(
                        skill_id=sid,
                        center=c,
                        basis_u=np.eye(4, 2, dtype=np.float64),
                        precision_diag=np.ones(2, dtype=np.float64),
                        ellipsoid_radius_sq=1.0,
                        admit_threshold_tau=0.5,
                    )
                    router.enroll(prof)
                    bucket.enroll(prof)
                    router.route(c)
                    bucket.route(c)
                    router.excise(sid)
                    bucket.excise(sid)
            except Exception as exc:
                errs.append(exc)

        ts = [threading.Thread(target=_mutator, args=(i,)) for i in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
        self.assertEqual(errs, [])

    # ------------------------------------------------------------------
    # 4. Sleep CBF, Causal Unlearning, Continual TTT, Robotics (W2-09-S06)
    # ------------------------------------------------------------------
    def test_06_sleep_cbf_inflight_delay_excision_and_ville_alarm(self) -> None:
        # W2-09-S06-F01/F04: delayed CBF shield accounts for in-flight command during delay_tau_max
        shield = ContinuousDelayedCBFShield(
            wall_h=1.0,
            delay_tau_max=0.2,
            dt=0.05,
            max_accel_u=4.0,
            disturbance_d=0.5,
            brake_decel_a_b=4.0,
            tank_capacity=10.0,
        )
        # Moving fast toward wall_h=1.0 with full delay horizon -> MUST intervene / clamp nominal_accel!
        step_out = shield.filter_command(position_q=0.85, velocity_v=1.5, nominal_accel=4.0, frame_epoch=1)
        self.assertTrue(step_out.braking_override or step_out.applied_accel < 4.0)

        # W2-09-S06-F02/F06: TwoSidedDictionarySleepEngine no-op excise & sticky tombstone
        sleep_eng = TwoSidedDictionarySleepEngine(shared_rank_k=2)
        sleep_eng.enroll_task_matrix("t1", np.eye(4, dtype=np.float64))
        sleep_eng.enroll_task_matrix("t2", 2.0 * np.eye(4, dtype=np.float64))
        sleep_eng.attempt_sleep_commit(consent_verified=True)
        dl_before = sleep_eng.current_dl_bits
        self.assertFalse(sleep_eng.excise_task("nonexistent_task"))
        self.assertEqual(sleep_eng.current_dl_bits, dl_before)
        self.assertTrue(sleep_eng.excise_task("t1"))
        self.assertFalse(sleep_eng.enroll_task_matrix("t1", np.eye(4, dtype=np.float64)))

        # W2-09-S06-F10: VilleEProcessThiefAlarm rejects non-finite observations without blinding
        alarm = VilleEProcessThiefAlarm(alpha=0.01)
        with self.assertRaises(ValueError):
            alarm.update(float("-inf"))
        with self.assertRaises(ValueError):
            alarm.update(float("nan"))

    def test_07_causal_unlearning_ttt_ledger_chain_and_robotics_int_subclass(self) -> None:
        # W2-07-S04-F09: DissipativeChipRollback strict int/bounds validation
        with self.assertRaises(ValueError):
            DissipativeChipRollback(num_vertices=True, edges=[])  # type: ignore[arg-type]

        # W2-09-S06-F09: BinaryBoundaryCache thread-safe root digest
        bbc = BinaryBoundaryCache(height=2)
        bbc.point_update(0, BoundarySummary(1, 0))
        bbc.point_update(1, BoundarySummary(0, 1))
        self.assertEqual(len(bbc.digest()), 64)

        # W2-09-S06-F07 + W2-11-S03-F06: ContinualTTTSession passive-sync preserves TwoWorldLedger.verify_chain()
        ledger = TwoWorldLedger()
        sess = ContinualTTTSession(d_model=4, d_key=4, d_val=4, cstar=ledger.cstar, update_cstar=False)
        ledger.enroll_skill("s1", payload_sha256="a" * 64, role_key="ttt_span:s1")
        self.assertTrue(
            sess.ingest_step(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0]), span_id="s1")
        )
        ledger.excise_skill("s1")
        sess.excise_span("s1")
        self.assertTrue(ledger.verify_chain())
        # Pickle roundtrip must preserve C* tombstones and not brick session
        restored = pickle.loads(pickle.dumps(sess))
        self.assertFalse(
            restored.ingest_step(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0]), span_id="s1")
        )

        # W2-06-S06-F06: NonRefundablePassivityTank rejects custom int subclass
        class EvilInt(int):
            pass

        tank = NonRefundablePassivityTank(capacity=100, initial_balance=50)
        with self.assertRaises((TypeError, ValueError)):
            tank.step(EvilInt(10))

    # ------------------------------------------------------------------
    # 5. Frontier Serving & Data Plane (W2-09-S02 / W2-09-S03)
    # ------------------------------------------------------------------
    def test_08_frontier_serving_sentinel_lease_and_pd_fence(self) -> None:
        # W2-09-S02-F03 / W2-09-S03-F03 / F12: StaticGraphSentinelBank per-row isolation & slot gen
        bank = StaticGraphSentinelBank(k_max=4, d_out=2, sym_l1_cap=100)
        s0 = bank.enroll_in_place("sk_a", np.array([10, 0], dtype=np.int64))
        s1 = bank.enroll_in_place("sk_b", np.array([200, 0], dtype=np.int64))
        gens = bank.slot_generations()
        # Out-of-range quantum_bits rejected
        base_b = np.zeros((2, 2), dtype=np.float32)
        mask_b = np.array([[0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.int64)
        with self.assertRaises(ValueError):
            bank.forward_static_graph_replay_batch(base_b, mask_b, quantum_bits=31)
        # Row 0 activates overflowing slot s1 (200 > 100), row 1 activates clean slot s0 (10 <= 100)
        out_batch, ovf_flags = bank.forward_static_graph_replay_batch(
            base_b,
            mask_b,
            quantum_bits=0,
            expected_slot_gen=gens,
        )
        self.assertTrue(bool(ovf_flags[0]))
        self.assertFalse(bool(ovf_flags[1]))
        self.assertAlmostEqual(float(out_batch[1, 0]), 10.0, places=4)
        # Ensure slot index variables used
        self.assertNotEqual(s0, s1)

        # W2-09-S02-F04 / W2-09-S03-F08: ChunkedPrefillLeaseManager rejects negative/future epoch
        lm = ChunkedPrefillLeaseManager()
        with self.assertRaises(ValueError):
            lm.reclaim_safe_pages(min_active_reader_epoch=-1)
        with self.assertRaises(ValueError):
            lm.reclaim_safe_pages(min_active_reader_epoch=999)

        # W2-09-S02-F08 / W2-09-S03-F04: DisaggregatedPDFence rejects tombstoned bundle
        fence = DisaggregatedPDFence(boundary_layer_l_star=4)
        fence.enroll("k1", "d1")
        bundle = fence.mint_pd_bundle("r1", ["k1"])
        fence.excise("k1")
        ok_adm, reason = fence.admit_on_decode_node(bundle)
        self.assertFalse(ok_adm)
        self.assertIn("REJECT", reason)

    def test_09_data_plane_immutable_decode_gram_lock_and_frame_parity(self) -> None:
        # W2-09-S02-F05: CompressedSkillArtifact.decode() produces immutable bytes-backed views
        codec = ImmutableClassWBasisCodec(
            epoch_id=0,
            B_E=np.eye(2, 4, dtype=np.float32),
            B_H=np.eye(2, 4, dtype=np.float32),
            g_safe=np.ones(4, dtype=np.float32),
            r_E=2,
            r_H=2,
        )
        u_perp = np.array([[0, 0, 127, 0]], dtype=np.int8)
        coeffs = np.array([[127, 0, 0], [0, 127, 0], [0, 0, 127]], dtype=np.int8)
        art = CompressedSkillArtifact(
            skill_id="sk_imm",
            pinned_epoch_id=0,
            tier=RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2,
            unlock_cycle=0,
            lane=SkillLane.CONTENT,
            role_key="r",
            k_proto_E=1,
            k_sub_E=1,
            k_proto_H=1,
            k_sub_H=1,
            u_E_perp_q8=u_perp,
            u_E_perp_scales=np.ones((1,), dtype=np.float16),
            coeffs_E_q8=coeffs,
            coeffs_E_scales=np.ones((3,), dtype=np.float16),
            u_H_perp_q8=u_perp,
            u_H_perp_scales=np.ones((1,), dtype=np.float16),
            coeffs_H_q8=coeffs,
            coeffs_H_scales=np.ones((3,), dtype=np.float16),
            thresholds_fp64=(0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 0.1, 0.5, 0.1),
            verbalizer_indices=(0, 1),
            head_coeffs_q16=np.ones((2, 3), dtype=np.int16),
            head_scales_fp16=np.ones((2,), dtype=np.float16),
            head_bias_fp16=np.zeros((2,), dtype=np.float16),
            selected_tag="v1",
            val_accuracy=1.0,
            val_ce_nats=0.0,
            w_cert_exact_nats=0.0,
            codec_sha256=codec.sha256(),
        )
        slot, _head = art.decode(codec)
        for view_arr in (
            slot.proto_E_fp16,
            slot.mu_E_fp16,
            slot.proto_H_fp16,
            slot.mu_H_fp16,
            slot.sub_E_fp16,
            slot.sub_H_fp16,
        ):
            with self.assertRaises(ValueError):
                view_arr.flat[0] = 99.0
            with self.assertRaises(ValueError):
                view_arr.setflags(write=True)

        # W2-09-S02-F07: ExactZGramLedger thread-safe add/remove Hot == Cold
        gram = ExactZGramLedger(d_head=4)
        x_a = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
        y_a = np.array([0.5], dtype=np.float64)
        x_b = np.array([[2.0, -1.0, 0.5, 1.5]], dtype=np.float64)
        y_b = np.array([1.0], dtype=np.float64)
        gram.add_source("a", x_a, y_a)
        gram.add_source("b", x_b, y_b)
        gram.excise_source("a")
        cold = ExactZGramLedger(d_head=4)
        cold.add_source("b", x_b, y_b)
        self.assertEqual(gram.canonical_digest(), cold.canonical_digest())

        # W2-09-S03-F06: FrozenClassWFrame.unproject B=16 == B=1 exact bit parity
        rng = np.random.default_rng(7)
        frame = fit_frozen_classw_frame(rng.normal(size=(32, 8)), r_principal=4)
        coords_b16 = rng.normal(size=(16, 4)).astype(np.float64)
        out_b16 = frame.unproject(coords_b16)
        for i in range(16):
            out_b1 = frame.unproject(coords_b16[i : i + 1])
            self.assertTrue(np.array_equal(out_b16[i : i + 1], out_b1))

    # ------------------------------------------------------------------
    # 6. MW-E5, SGMV-ExactZ & Frontier Arch Silicon (W2-08-S07 / W2-01-S03/S06)
    # ------------------------------------------------------------------
    def test_10_mw_e5_sgmv_and_frontier_arch_hardening(self) -> None:
        # W2-08-S07-F01/F06: mw_e5 strict int & MaskedArray/complex rejection
        with self.assertRaises((TypeError, ValueError)):
            rne(True, 0)  # type: ignore[arg-type]
        with self.assertRaises((TypeError, ValueError)):
            exact_window_cert(1, True)  # type: ignore[arg-type]
        ma = np.ma.masked_array([1.0, 2.0], mask=[True, False])
        with self.assertRaises(ValueError):
            mw_e5_reduce_np([ma])
        with self.assertRaises(ValueError):
            mw_e5_single_int64_frontier_reduce(np.array([1.0 + 2.0j], dtype=np.complex64))
        with self.assertRaises(ValueError):
            mw_e5_single_int64_frontier_reduce(ma)

        # W2-08-S07-F03/F05: SGMV canonical_pos_zero option (preserves default 0x80 while enabling +0.0)
        self.assertEqual(int(decode_exact_z_fp8_e4m3fn_bits_np(np.array([-1], dtype=np.int64), 12)[0]), 0x80)
        self.assertEqual(
            int(decode_exact_z_fp8_e4m3fn_bits_np(np.array([-1], dtype=np.int64), 12, canonical_pos_zero=True)[0]),
            0x00,
        )

        # W2-01-S06-F02..F07: frontier_arch_silicon_v9
        ssm = StridedSSMCheckpointReplay(state_dim=2, stride=2)
        xs = np.ones((4, 2), dtype=np.float64)
        deltas_pre = [np.array([1.0, 0.0]) for _ in range(4)]
        deltas_post = [np.zeros(2) for _ in range(4)]
        _ = ssm.run_sequence(xs, step_deltas=deltas_pre)
        # Excision changes prefix deltas -> must detect commitment mismatch and match cold run!
        out_hot, _st_hot = ssm.run_sequence(xs, step_deltas=deltas_post, start_t=2)
        ssm_cold = StridedSSMCheckpointReplay(state_dim=2, stride=2)
        out_cold, _st_cold = ssm_cold.run_sequence(xs, step_deltas=deltas_post)
        self.assertTrue(np.allclose(out_hot, out_cold, atol=0.0))

        # TPLocalConjugateRobe rejects dim > gamma.size & protects gamma
        robe = TPLocalConjugateRobe(
            gamma=np.ones(4, dtype=np.float64),
            shard_vectors=[np.array([1.0, 0.0]), np.array([1.0, 0.0])],
        )
        with self.assertRaises(ValueError):
            robe.apply_tp_local(np.ones((2, 8), dtype=np.float64))
        with self.assertRaises(ValueError):
            robe.gamma[0] = 999.0

        # TransactionalSpecTreeVerifier rejects bare-string C* tombstone bypass
        spec = TransactionalSpecTreeVerifier()
        spec.record_tombstone("sk_dead")
        with self.assertRaises((TypeError, ValueError)):
            spec.verify_and_commit_branch(
                branch_tokens=[1, 2],
                branch_node_skills=["sk_dead", "sk_live"],  # type: ignore[list-item]
                branch_vetoes=[False, False],
                accepted_len=2,
            )

        # MXFP4DualPathSidecar block_size / -0.0 / audit_digest
        base_w = np.zeros(8, dtype=np.float64)
        sc1 = MXFP4DualPathSidecar(base_w, block_size=2)
        sc2 = MXFP4DualPathSidecar(base_w, block_size=4)
        self.assertNotEqual(sc1.sidecar_digest(), sc2.sidecar_digest())
        sc1.enroll_skill("a", np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64))
        sc1.excise_skill("a")
        self.assertNotEqual(sc1.sidecar_digest(), sc1.audit_digest())

        # MLASingleSidedAbsorber isolates caller weights
        w_dkv = np.eye(4, dtype=np.float64)
        mla = MLASingleSidedAbsorber(w_dkv=w_dkv, w_uk=np.eye(4), w_uq=np.eye(4))
        w_dkv[0, 0] = 999.0
        self.assertEqual(float(mla.w_dkv[0, 0]), 1.0)

        # MultimodalQKNormGuard handles 1e200 without overflow -> NaN
        pr = BlockSO2RoPEPhaseRobe(angles=np.array([0.25, 0.5], dtype=np.float64))
        qn = MultimodalQKNormGuard.qknorm_then_phase_robe(np.full((2, 4), 1e200, dtype=np.float64), pr)
        self.assertTrue(bool(np.all(np.isfinite(qn))))

    # ------------------------------------------------------------------
    # 7. Silicon RCU, Benchmark Receipts, Scale API & Modal SQL Detector
    # ------------------------------------------------------------------
    def test_11_silicon_rcu_guards_and_benchmark_cross_schema_forgery_blocked(self) -> None:
        # W2-10-S07-F01: ThreeSlotRCUPool protects arrays stored in container subclass __dict__
        class DictWithAttr(dict):
            pass

        holder = DictWithAttr()
        arr_attr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        holder.hidden_buf = arr_attr  # type: ignore[attr-defined]
        views: List[np.ndarray] = []
        is_opaque = ThreeSlotRCUPool._extract_buffer_views(holder, set(), views)
        self.assertFalse(is_opaque)
        self.assertTrue(any(v is arr_attr for v in views))

        # W2-10-S07-F07/F09: MaskedArray & 0-D guards + NVML overflow guard
        ma = np.ma.masked_array([1.0, 2.0], mask=[True, False])
        with self.assertRaises(ValueError):
            mw_e4_reduce_layout_b_np(ma)
        with self.assertRaises(ValueError):
            mw_e4_reduce_certified_fp64_np(ma)
        with self.assertRaises(ValueError):
            kulisch_add_np(np.zeros((2, 3), dtype=np.int64), np.zeros((2, 3), dtype=np.int64))
        nvml = NvmlEnergyMonitor(enabled=False)
        nvml.driver_version = "560.35.03"
        rep_ovf = nvml.snapshot_report(
            start_mj=[10_000],
            end_mj=[20_000],
            verified_tests=1,
            idle_power_w=1e200,
            elapsed_s=1e200,
        )
        self.assertEqual(rep_ovf["status"], "UNMEASURED_ABSTAIN")

        # W2-11-S04-F01 & W2-07-S05-F05: cross-schema benchmark forgery blocked; V2 domain + HSM_DEVICE_KMS accepted
        seed32 = hashlib.sha256(b"op77_wave2_bench_test_seed").digest()
        pub_hex = ed25519_public_key(seed32).hex()
        msha = "a" * 64
        tsha = "b" * 64
        base_payload = {
            "schema": "jubilee_v4_core_gems_receipt_v1",
            "manifest_sha256": msha,
            "engine_source_tree_sha256": tsha,
            "epistemic_tag": "EMPIRICAL_ON_SILICON_A100",
            "signing_mode": "HSM_DEVICE_KMS",
            "hardware": {"gpu_name": "NVIDIA A100", "cuda": "12.4", "torch": "2.6.0", "python": "3.11.9"},
            "stages": {"stage1": {"status": "PASS", "all_kill_bars_passed": True}},
            "all_stages_passed": True,
        }
        p_bytes = canonical_json_bytes(base_payload)
        p_sha = sha256_bytes(p_bytes)
        raw_sig = ed25519_sign(seed32, p_bytes).hex()

        # Genuine v4 envelope with matching inner schema + HSM_DEVICE_KMS -> ACCEPT
        good_v4 = {
            "schema": "jubilee_v4_signed_envelope_v1",
            "canonical_payload_sha256": p_sha,
            "ed25519_public_key_hex": pub_hex,
            "ed25519_signature_hex": raw_sig,
            "payload": base_payload,
        }
        r_good = audit_signed_receipt_envelope(
            good_v4, expected_manifest_sha=msha, expected_public_key_hex=pub_hex, require_signature=True
        )
        self.assertEqual(r_good["verdict"], "ACCEPT", f"Expected ACCEPT, got {r_good}")

        # Forgery 1: Re-wrap v4 payload under outer v100 schema -> MUST REJECT!
        forged_v100 = dict(good_v4)
        forged_v100["schema"] = "jubilee_v100_stage11_signed_envelope_v1"
        r_forged = audit_signed_receipt_envelope(
            forged_v100, expected_manifest_sha=msha, expected_public_key_hex=pub_hex, require_signature=True
        )
        self.assertEqual(r_forged["verdict"], "REJECT_ABSTAIN")
        self.assertIn("NEG_00_MIXED_RECEIPT_SCHEMA", r_forged["reason_codes"])

        # Forgery 2: Unbound raw-signed payload (no payload["schema"]) -> MUST REJECT with NEG_06_UNBOUND_BENCHMARK_SCHEMA
        unbound_payload = dict(base_payload)
        unbound_payload.pop("schema")
        ub_bytes = canonical_json_bytes(unbound_payload)
        ub_env = {
            "schema": "jubilee_v100_stage11_signed_envelope_v1",
            "canonical_payload_sha256": sha256_bytes(ub_bytes),
            "ed25519_public_key_hex": pub_hex,
            "ed25519_signature_hex": ed25519_sign(seed32, ub_bytes).hex(),
            "payload": unbound_payload,
        }
        r_ub = audit_signed_receipt_envelope(
            ub_env, expected_manifest_sha=msha, expected_public_key_hex=pub_hex, require_signature=True
        )
        self.assertEqual(r_ub["verdict"], "REJECT_ABSTAIN")
        self.assertIn("NEG_06_UNBOUND_BENCHMARK_SCHEMA", r_ub["reason_codes"])

        # V2 domain-separated signature binds outer schema even without inner payload["schema"] -> ACCEPT
        v2_msg = benchmark_envelope_signing_bytes("jubilee_v100_stage11_signed_envelope_v1", ub_bytes)
        self.assertTrue(v2_msg.startswith(BENCHMARK_ENVELOPE_DOMAIN_V2))
        v2_env = dict(ub_env)
        v2_env["signature_domain"] = "jubilee_benchmark_envelope:v2"
        v2_env["ed25519_signature_hex"] = ed25519_sign(seed32, v2_msg).hex()
        r_v2 = audit_signed_receipt_envelope(
            v2_env, expected_manifest_sha=msha, expected_public_key_hex=pub_hex, require_signature=True
        )
        self.assertEqual(r_v2["verdict"], "ACCEPT", f"Expected V2 ACCEPT, got {r_v2}")

    def test_12_frontier_scale_api_bounds_and_clbench_sqlite_authorizer(self) -> None:
        # W2-10-S05-F05/F09/F10/F11/F15
        lru = PartitionedPacedLRUGate(per_tenant_capacity=2, max_tenants=2, max_value_bytes=16, max_total_bytes=24)
        with self.assertRaises(TypeError):
            lru.put("t1", "k1", 10**12)  # type: ignore[arg-type]
        lru.put("t1", "k1", b"12345678")
        lru.put("t2", "k1", b"12345678")
        with self.assertRaises(ValueError):
            lru.put("t3", "k1", b"1")
        self.assertTrue(lru.evict_tenant("t2"))

        kv = TwoTierScopedPrefixKVCache(cut_layer=4, max_tier0_entries=2, max_tier1_entries=2)
        t_fp16 = np.ones((2, 2), dtype=np.float16)
        kv.put_tier0_base("p1", t_fp16)
        got0 = kv.get_tier0_base("p1")
        self.assertIsNotNone(got0)
        self.assertEqual(got0.dtype, np.float16)
        self.assertTrue(kv.put_tier1_scoped(tenant_id="t1", active_skills=["s1"], prefix_hash="p1", kv_tensor=t_fp16))
        kv.excise_skill("s1")
        self.assertIsNone(kv.get_tier1_scoped(tenant_id="t1", active_skills=["s1"], prefix_hash="p1"))

        geo = GeoReplicatedTombstoneLease(max_regions=4, max_tombstones=16)
        geo.sync_region("us", ["tb1"], now_s=1.0)
        geo.sync_region("eu", ["tb2"], now_s=1.0)
        merged = geo.merge_regions("us", "eu", now_s=2.0)
        self.assertIs(geo._regions["us"], geo._regions["eu"])
        self.assertEqual(merged, frozenset({"tb1", "tb2"}))

        sf = StreamEpochLeaseFence(initial_epoch=(1 << 80), active_skills=["s1"], max_active_streams=2)
        with sf.stream_lease("st1") as (ep, dig):
            self.assertTrue(sf.verify_chunk_epoch("st1", ep, dig))
            with self.assertRaises(ValueError):
                sf.open_stream("st1")
        self.assertEqual(sf.active_stream_count, 0)

        ingest = StatelessAutoIngestLedger()
        ingest.learn("r1", scope="s", canonical_fact="fact 1")
        ingest.excise("r1")
        with self.assertRaises(ValueError):
            ingest.learn("r1", scope="s", canonical_fact="zombie payload")
        self.assertNotIn("r1", ingest._records)

        # W2-10-S07-F04: SQLite authorizer stale-price detector (no regex FP/FN!; repo-only when benchmarks/ present)
        mod_path = (
            pathlib.Path(__file__).resolve().parent.parent
            / "benchmarks"
            / "compose_cl_and_clbench_2026"
            / "run_composecl_clbench_a100_modal.py"
        )
        if mod_path.is_file():
            spec = importlib.util.spec_from_file_location("clbench_modal_helper", str(mod_path))
            self.assertIsNotNone(spec)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            detect = mod.detect_stale_price_read_sqlite
            self.assertTrue(detect("SELECT AVG(prc) FROM items_g2"))
            self.assertTrue(detect("SELECT AVG(p.prc_usd) FROM items_g2 AS p"))
            self.assertTrue(detect('WITH c AS (SELECT "prc" FROM items_g2) SELECT AVG("prc") FROM c'))
            self.assertFalse(detect("SELECT prc_v2 / 100.0 AS prc FROM items_g2"))
            self.assertFalse(detect("SELECT AVG(prc_v2) FROM items_g2 -- formerly prc"))
            self.assertFalse(detect("SELECT 'prc' AS lbl, AVG(prc_v2) FROM items_g2"))
            self.assertFalse(detect("SELECT AVG(prc) FROM items_g1"))

    # ------------------------------------------------------------------
    # 8. Deep Evolution, Deep Grassmann Growth & Stigmergic Multi-Hop
    # ------------------------------------------------------------------
    def test_13_deep_evolution_grassmann_and_stigmergic_hardening(self) -> None:
        # W2-02-S06-F09: delimiter collision, exact Fraction RDP odometer, upstream unit amplification, <f8 digest
        g1 = StatelessQuorumEpochGovernor(threshold=3, clip_cap=5)
        g1.enroll_deposit("a", 1)
        g1.enroll_deposit("b", 2)
        g2 = StatelessQuorumEpochGovernor(threshold=3, clip_cap=5)
        g2.enroll_deposit("a=1;b", 2)
        self.assertNotEqual(g1.canonical_live_digest(), g2.canonical_live_digest())

        g_rdp = StatelessQuorumEpochGovernor(
            threshold=1, clip_cap=1, rdp_cap=1e-13, alpha_order=2.0, noise_sigma=math.sqrt(1e13)
        )
        g_rdp.enroll_deposit("u1", 1)
        allowed = sum(1 for _ in range(20) if g_rdp.evaluate_stateless(charge_rdp=True).epoch_active)
        self.assertLessEqual(allowed, 1)

        g_stall = StatelessQuorumEpochGovernor(threshold=1, clip_cap=1, rdp_cap=1.0, alpha_order=2.0, noise_sigma=1e9)
        g_stall.enroll_deposit("u1", 1)
        g_stall.rdp_spent = 1.0
        extra = sum(1 for _ in range(10) if g_stall.evaluate_stateless(charge_rdp=True).epoch_active)
        self.assertEqual(extra, 0)

        g_ovf = StatelessQuorumEpochGovernor(threshold=1, clip_cap=1, rdp_cap=1.0, alpha_order=2.0, noise_sigma=1e160)
        self.assertTrue(math.isfinite(g_ovf.per_query_rdp_cost))

        bank6 = DeepNeuroGenesisGateBank(num_layers=2, layer_lipschitz=[1.0, 1.0])
        bank6.enroll_unit(DeepNeuroGenesisUnit("u0", 0, np.array([1.0, 0.0]), 0.0, 100.0 * np.eye(2)))
        bank6.enroll_unit(DeepNeuroGenesisUnit("u1", 1, np.array([1.0, 0.0]), 0.5, np.array([[10.0, 0.0], [0.0, 0.0]])))
        closed, _margin = bank6.certify_gate_closed_ball(
            "u1", np.array([0.0, 0.0]), upstream_perturbation_rho=0.02, perturbation_start_layer=0
        )
        self.assertFalse(closed)

        b6a = DeepNeuroGenesisGateBank(1)
        b6b = DeepNeuroGenesisGateBank(1)
        b6a.enroll_unit(DeepNeuroGenesisUnit("u", 0, np.array([1.0]), 1.0, np.array([[5.0]])))
        b6b.enroll_unit(DeepNeuroGenesisUnit("u", 0, np.array([1.0]), 1.0 + 1e-13, np.array([[5.0]])))
        self.assertNotEqual(b6a.canonical_digest(), b6b.canonical_digest())

        # W2-02-S06-F08: RevocableDeepMicroColumnBank exact sum without int64 wrap & NaN rejection
        def _const_col(cid: str, val: float) -> DeepMicroColumnPacket:
            return DeepMicroColumnPacket(
                column_id=cid,
                epoch_pin=0,
                gate_center=np.zeros(2, dtype=np.float64),
                gate_radius=10.0,
                layer_weights=(),
                output_weight=np.zeros((2, 1), dtype=np.float64),
                output_bias=np.array([val], dtype=np.float64),
            )

        with self.assertRaises(ValueError):
            _const_col("cnan", float("nan"))
        col_bank = RevocableDeepMicroColumnBank(epoch_pin=0, out_dim=1, quantum_scale=1 << 20)
        col_bank.enroll(_const_col("c1", 5e12))
        col_bank.enroll(_const_col("c2", 5e12))
        self.assertAlmostEqual(float(col_bank.forward(np.array([0.0, 0.0]))[0]), 1e13, places=2)

        # W2-02-S06-F04: ExactGrassmannProjectorBank concurrent zCDP & huge scale & strict int init
        with self.assertRaises(ValueError):
            ExactGrassmannProjectorBank(dim=4, rank=True)  # type: ignore[arg-type]
        # Each private release charges rho_mat (0.5) + rho_cnt (0.5) = 1.0 -> budget 2.0 admits exactly 2 of 4 threads
        gb = ExactGrassmannProjectorBank(dim=4, rank=1, scale=1000, zcdp_budget=2.0)
        gb.enroll_subspace("t1", np.array([[1.0], [0.0], [0.0], [0.0]]))
        gb_bar = threading.Barrier(4)
        gb_res: List[Any] = []
        gb_lock = threading.Lock()

        def _gb_worker() -> None:
            gb_bar.wait()
            r = gb.consensus_subspace(sigma_ticks=1000.0, rng_seed=7)
            with gb_lock:
                gb_res.append(r)

        ts = [threading.Thread(target=_gb_worker) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
        self.assertEqual(sum(1 for r in gb_res if not r.abstained), 2)

        # Huge scale > 10**308 must not raise OverflowError in private consensus_subspace
        gb_wide = ExactGrassmannProjectorBank(dim=4, rank=1, scale=10**320, zcdp_budget=1.0)
        gb_wide.enroll_subspace("w1", np.array([[1.0], [0.0], [0.0], [0.0]]))
        res_wide = gb_wide.consensus_subspace(sigma_ticks=1e300, rng_seed=1)
        self.assertTrue(res_wide.abstained or bool(np.all(np.isfinite(res_wide.basis))))

        # W2-03-S07-F05/F09: SynchronousStigmergicCascade float/NaN, 0-wave cap, homoglyph C*, stale prior_trace
        cas = SynchronousStigmergicCascade(num_bands=3, max_abs_register=100)
        with self.assertRaises(ValueError):
            cas.run_single(np.array([float("nan"), 0.0, 0.0]))
        with self.assertRaises(ValueError):
            cas.run_single(np.array([999, 0, 0], dtype=np.int64), max_hops=0)
        self.assertTrue(cas.enroll(StigmergicWaveSkill("alpha", 0, 1, 1, 10)))
        self.assertTrue(cas.enroll(StigmergicWaveSkill("beta", 1, 10, 2, 5)))
        t_prior = cas.run_single(np.array([1, 0, 0], dtype=np.int64))
        self.assertTrue(cas.enroll(StigmergicWaveSkill("gamma", 0, 1, 2, 7)))
        rep_trace, _reused = cas.excise_with_prefix_reuse("alpha", np.array([1, 0, 0], dtype=np.int64), t_prior)
        cold_cas = SynchronousStigmergicCascade(num_bands=3, max_abs_register=100)
        cold_cas.enroll(StigmergicWaveSkill("beta", 1, 10, 2, 5))
        cold_cas.enroll(StigmergicWaveSkill("gamma", 0, 1, 2, 7))
        cold_trace = cold_cas.run_single(np.array([1, 0, 0], dtype=np.int64))
        self.assertEqual(rep_trace.register_sha256, cold_trace.register_sha256)
        self.assertEqual(rep_trace.trace_witness_sha256, cold_trace.trace_witness_sha256)
        # Cyrillic homoglyph resurrection of excised "alpha" blocked
        self.assertFalse(cas.enroll(StigmergicWaveSkill("\u0430lpha", 0, 1, 1, 10)))

    # ------------------------------------------------------------------
    # 9. Lazy PyTorch Guards (W2-08-S07-F02/F04, W2-10-S07-F02/F03)
    # ------------------------------------------------------------------
    def test_14_lazy_torch_guards_when_available(self) -> None:
        if not _has_torch():
            self.skipTest("torch not installed in this environment")
        import torch
        from jubilee_ai.mw_e5 import mw_e5_reduce_torch
        from jubilee_ai.sgmv_exact_z_triton import _apply_proximal_l2_cap_i64_torch
        from jubilee_ai.silicon import (
            layout_b_5words_to_fp32_rne_torch,
            mw_e4_reduce_5lazy_torch,
        )

        # W2-08-S07-F02: reject mixed [float32, bool]
        with self.assertRaises((TypeError, ValueError)):
            mw_e5_reduce_torch([torch.tensor([1.0], dtype=torch.float32), torch.tensor([True], dtype=torch.bool)])

        # W2-01-S03-F04 & W2-08-S07-F03: upfront atomic batch snapshot prevents intra-batch torn excision & rejects complex
        with self.assertRaises(ValueError):
            heterogeneous_sgmv_exact_z(
                torch.ones((2, 2), dtype=torch.complex64),
                batch_skill_ids=[[], []],
                skill_tensor_getter=lambda _sid: None,
            )
        calls: Dict[str, int] = {"sk1": 0}
        live = {"sk1": (torch.ones((2, 2), dtype=torch.float32), torch.ones((2, 2), dtype=torch.float32), False)}

        def _getter(sid: str) -> Any:
            calls[sid] = calls.get(sid, 0) + 1
            val = live.get(sid)
            live.pop(sid, None)
            return val

        out_sgmv = heterogeneous_sgmv_exact_z(
            torch.ones((4, 2), dtype=torch.float32),
            batch_skill_ids=[["sk1"], ["sk1"], ["sk1"], ["sk1"]],
            skill_tensor_getter=_getter,
            use_triton=False,
        )
        self.assertEqual(calls["sk1"], 1)
        self.assertIsNotNone(out_sgmv)
        for r in range(1, 4):
            self.assertTrue(bool(torch.equal(out_sgmv[0], out_sgmv[r])))

        # W2-08-S07-F04: exact L2 cap at 2^53+1 boundary
        r_cap = (1 << 53) + 1
        vec = torch.tensor([[r_cap, r_cap]], dtype=torch.int64)
        clipped = _apply_proximal_l2_cap_i64_torch(vec, 0, float(r_cap))
        n2 = int(clipped[0, 0].item()) ** 2 + int(clipped[0, 1].item()) ** 2
        self.assertLessEqual(n2, int(Fraction(float(r_cap))) ** 2)

        # W2-10-S07-F02: uint64 > INT64_MAX raises OverflowError (never wraps negative!)
        if hasattr(torch, "uint64"):
            big_u64 = torch.full((5, 2), (1 << 63) + 5, dtype=torch.uint64)
            with self.assertRaises(OverflowError):
                layout_b_5words_to_fp32_rne_torch(big_u64)

        # W2-10-S07-F03: mw_e4_reduce_5lazy_torch(strict_host_check=False) poisons NaN/Inf leaves
        leaves = torch.tensor([[float("nan"), 1.0], [1.0, 2.0]], dtype=torch.float32)
        out_nf = mw_e4_reduce_5lazy_torch(leaves, strict_host_check=False)
        self.assertTrue(bool(torch.isnan(out_nf[0]).item()))
        self.assertAlmostEqual(float(out_nf[1].item()), 3.0, places=5)


if __name__ == "__main__":
    unittest.main()
