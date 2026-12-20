"""Offline unit & contract tests for Jubilee AI v9.0.0 (Operation Frontier Drop-In).

Validates ALL 7 Frontier Drop-In domains (`F1..F7`) AND ALL 6 shipped-engine fixes:
  - Domain F1 (`frontier_serving_v9`): DisaggregatedPDFence, ChunkedPrefillLeaseManager,
    StaticGraphSentinelBank (`-0.0` bit preservation + fixed buffer address + sticky symL1),
    audit_pinned_attention_parity, WindowMaxSafetyCover, optimal_prefill_tile_plan,
    CausalFP8KVScaleGate.
  - Domain F2 (`frontier_arch_silicon_v9`): MoERouteMarginCertifier, dropless_moe_dispatch,
    MLASingleSidedAbsorber, StridedSSMCheckpointReplay, BlockSO2RoPEPhaseRobe,
    MultimodalQKNormGuard.
  - Domain F3 (`frontier_arch_silicon_v9`, `mw_e5`, `sgmv_exact_z_triton`):
    FRONTIER_FORMAT_WIRE_BITS & mw_e5_single_int64_frontier_reduce (`35/39/49/57` native single-int64
    vs `275/278/289/294` fail-closed), decode_exact_z_fp8_e4m3fn_bits_np &
    decode_exact_z_fp16_bits_np exact single-RNE vs Fraction (closing double-rounding & 0x7F NaN),
    MXFP4DualPathSidecar, TPLocalConjugateRobe, SpeculativeCurvatureSyncGate,
    TransactionalSpecTreeVerifier.
  - Domain F4 (`frontier_lifecycle_cot_v9`): DualWoodburySSRSCompiler (O(n^3) == primal + projected
    rank-1), SinkOrthogonalFewShotCap, SpanSparseCoTGovernor, GrammarProjectedLemmaCPP &
    lexicographic_safety_cfg_decode (Forced-JSON jailbreak immunity), AtomicFourKeyMCPFence.
  - Domain F5 (`frontier_lifecycle_cot_v9`, `consented_epoch_v6`): TrunkAgnosticMigrationRecompiler
    (d1=64 -> d2=24 cross-trunk Hot == Cold + sticky C*), ByteCanonicalTokenizerGuard,
    ConeClosedDistillationGRPOFence (GRPO group isolation), RLVRHomotopyTrustRegionRouter,
    RankCalibratedOODGate.
  - Domain F6 (`frontier_scale_api_v9`, `reversible_dp_v6`, `compact_ood_veto_v6`, `bounded_memory_v5`):
    per_row_syml1_guard & exact_uniform_quota, PartitionedPacedLRUGate, TwoTierScopedPrefixKVCache,
    GeoReplicatedTombstoneLease, ReversibleDPSufficientStatBank(retire_exhausted_tenants=True),
    CertifiedOuterRadiusBucketRouter (zero FN vs brute-force + DelSHA==0),
    EliasFanoZone1Vault.compact_tombstones_watermark (O(1) 8-byte sticky watermark).
  - Domain F7 (`frontier_scale_api_v9`): ThreeTierCapabilityLattice & greybox_exact_lemma_cpp_shift
    (0.0 outside-CE drift with unknown Z), SpanningAnchorDriftCUSUM, StreamingSSELookaheadGate
    (exact minimax B* = L - 1), StreamEpochLeaseFence, StatelessAutoIngestLedger,
    eval_to_prod_bayes_precision (exact 16x inversion) & EvalToProdAuditGate.
  - Release Hygiene: `__version__ == "9.0.0"`, zero `assert` statements across all `v9.0` modules,
    zero personal path leaks, pure-NumPy import isolation.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import math
from pathlib import Path
import re
import unittest

import numpy as np

import jubilee_ai as ja


REPO_ROOT = Path(__file__).resolve().parent.parent


def _exact_rne_fraction_to_fp8_e4m3fn(val: Fraction) -> int:
    """Reference arbitrary-precision RNE -> FP8 E4M3FN byte (saturating at +-448, never 0x7F NaN)."""
    if val == 0:
        return 0
    sign = 1 if val < 0 else 0
    a = -val if val < 0 else val
    # Representable finite magnitudes in E4M3FN:
    # subnormals: k * 2^-9 for k in 1..7 (exp=0, mant=k)
    # normals: (8 + m) * 2^(e - 10) for e in 1..15, m in 0..7, except (e=15, m=7) which is NaN!
    candidates = [(Fraction(0), 0)]
    for m in range(1, 8):
        candidates.append((Fraction(m, 512), m))
    for e in range(1, 16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN reserved in E4M3FN
            mag = Fraction(8 + m) * (Fraction(2) ** (e - 10))
            candidates.append((mag, (e << 3) | m))
    # Saturate above 448 to 0x7E
    if a >= Fraction(448):
        return (sign << 7) | 0x7E
    best_code = 0
    best_dist = None
    for mag, code in candidates:
        d = abs(a - mag)
        if best_dist is None or d < best_dist or (d == best_dist and (code & 1) == 0):
            best_dist = d
            best_code = code
    return (sign << 7) | best_code


class TestV90FrontierDropIn(unittest.TestCase):
    def test_01_domain_f1_serving_pd_lease_static_bank_and_fp8_kv(self) -> None:
        # V9-M01: Disaggregated PD effective-set digest fence
        fence = ja.DisaggregatedPDFence(boundary_layer_l_star=12)
        self.assertTrue(fence.enroll("s1", "sha_a"))
        self.assertTrue(fence.enroll("s2", "sha_b"))
        bundle_ok = fence.mint_pd_bundle("req_1", ["s1", "s2"], has_boundary_activation=True)
        ok, reason = fence.admit_on_decode_node(bundle_ok, require_partial_replay=True)
        self.assertTrue(ok, reason)
        self.assertTrue(fence.kv_layer_reusable(12, kv_write_touched=False))
        self.assertFalse(fence.kv_layer_reusable(13, kv_write_touched=False))
        fence.excise("s2")
        ok_stale, reason_stale = fence.admit_on_decode_node(bundle_ok)
        self.assertFalse(ok_stale)
        self.assertEqual(reason_stale, "REJECT_EFFECTIVE_DIGEST_MISMATCH")
        self.assertFalse(fence.enroll("s2", "sha_b"))  # Sticky C*

        # V9-M02: Chunked prefill whole-request pin + physical page lease + RCU grace
        mgr = ja.ChunkedPrefillLeaseManager()
        self.assertTrue(mgr.begin_chunked_request("req_A", "dig_1", [10, 11]))
        self.assertTrue(mgr.verify_chunk("req_A", "dig_1"))
        self.assertFalse(mgr.verify_chunk("req_A", "dig_2"))
        self.assertTrue(mgr.authorize_rdma_write(10, "req_A", "dig_1"))
        self.assertFalse(mgr.authorize_rdma_write(10, "req_B", "dig_1"))
        mgr.retire_request("req_A")
        self.assertFalse(mgr.authorize_rdma_write(10, "req_A", "dig_1"))
        self.assertEqual(mgr.reclaim_safe_pages(min_active_reader_epoch=0), [])
        mgr.advance_grace_epoch()
        self.assertEqual(sorted(mgr.reclaim_safe_pages(min_active_reader_epoch=1)), [10, 11])

        # V9-M03: StaticGraphSentinelBank fixed buffer address + -0.0 bit preservation + sticky symL1
        bank = ja.StaticGraphSentinelBank(k_max=4, d_out=8, sym_l1_cap=1000)
        addr0 = bank.buffer_address
        s0 = bank.enroll_in_place("sk_a", np.array([10, 0, -5, 0, 0, 0, 0, 0], dtype=np.int64))
        self.assertEqual(bank.buffer_address, addr0)
        base = np.array([-0.0, -0.0, 1.0, -0.0, 2.0, -0.0, 3.0, -0.0], dtype=np.float32)
        out, ovf = bank.forward_static_graph_replay(base, np.array([False, False, False, False]))
        self.assertFalse(ovf)
        # Exact bit-level preservation of -0.0!
        self.assertEqual(out.view(np.uint32).tolist(), base.view(np.uint32).tolist())
        # Trigger exact first-term symL1 overflow
        s1 = bank.enroll_in_place("sk_ovf", np.array([1001, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64))
        mask = np.zeros(4, dtype=bool)
        mask[s1] = True
        out_ovf, ovf2 = bank.forward_static_graph_replay(base, mask)
        self.assertTrue(ovf2)
        self.assertTrue(bank.sticky_overflow)
        self.assertEqual(out_ovf.view(np.uint32).tolist(), base.view(np.uint32).tolist())
        self.assertTrue(bank.excise_in_place("sk_a"))
        self.assertEqual(bank.buffer_address, addr0)

        # V9-M04, V9-M05, V9-M06
        par = ja.audit_pinned_attention_parity(np.array([1e7, 1.0, -1e7, 1.0], dtype=np.float32), pinned_block_kv=2)
        self.assertEqual(par["pinned_bit_diff"], 0)
        cover = ja.WindowMaxSafetyCover(window_width=16, max_span=4)
        toks = [0] * 100
        toks[50:54] = [9, 9, 9, 9]
        max_sc, n_win = cover.scan_max_score(
            toks,
            lambda w: 1.0 if any(list(w[j : j + 4]) == [9, 9, 9, 9] for j in range(len(w) - 3)) else 0.0,
        )
        self.assertEqual(max_sc, 1.0)
        self.assertGreater(n_win, 1)
        plan = ja.optimal_prefill_tile_plan(131072, batch_size=2, d_out=4096, k_active=4, rank=8, workspace_bytes=64 * 1024 * 1024)
        self.assertGreaterEqual(plan["num_tiles"], 1)
        kv_gate = ja.CausalFP8KVScaleGate(static_scale=0.1)
        c1, _ = kv_gate.quantize_causal_prefix(np.array([[1.0, 2.0], [3.0, 4.0]]))
        c2, _ = kv_gate.quantize_causal_prefix(np.array([[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]))
        np.testing.assert_array_equal(c1[:2], c2[:2])  # Zero backward leakage!
        self.assertTrue(kv_gate.floor_cell_reconvert_possible(4, 12))
        self.assertFalse(kv_gate.floor_cell_reconvert_possible(4, 10))

    def test_02_domain_f2_moe_mla_ssm_rope_and_qknorm(self) -> None:
        rng = np.random.default_rng(902)
        # V9-M07 & V9-M08: MoE margin cert & dropless B=N == B=1
        logits = np.array([5.0, 4.0, 1.0, 0.0])
        self.assertAlmostEqual(ja.MoERouteMarginCertifier.topk_gap(logits, 2), 3.0)
        self.assertTrue(ja.MoERouteMarginCertifier.route_certified(logits, 2, e_delta=1.0, e_round=0.2))
        self.assertFalse(ja.MoERouteMarginCertifier.route_certified(logits, 2, e_delta=1.5, e_round=0.1))

        w_r = rng.normal(size=(8, 4))
        exps = [lambda x, s=i: x * (1.0 + 0.1 * s) for i in range(4)]
        xb = rng.normal(size=(6, 8))
        out_batch = ja.dropless_moe_dispatch(xb, w_r, exps, top_k=2)
        for i in range(6):
            out_single = ja.dropless_moe_dispatch(xb[i : i + 1], w_r, exps, top_k=2)
            np.testing.assert_array_equal(out_batch[i], out_single[0])

        # V9-M09: DeepSeek MLA single-sided absorption (0 latent drift!)
        w_dkv = rng.normal(size=(6, 16))
        w_uk = rng.normal(size=(8, 6))
        w_uq = rng.normal(size=(8, 16))
        mla = ja.MLASingleSidedAbsorber(w_dkv, w_uk, w_uq)
        xs = rng.normal(size=(5, 16))
        lat_before = mla.compress_latent_kv(xs)
        dw = rng.normal(scale=0.1, size=(8, 16))
        scores_abs = mla.absorbed_attention_scores(xs[0], lat_before, delta_w_uq=dw)
        # Explicit uncompressed check
        q_exp = xs[0] @ (w_uq + dw).T
        k_exp = lat_before @ w_uk.T
        np.testing.assert_allclose(scores_abs, q_exp @ k_exp.T, atol=1e-12)
        np.testing.assert_array_equal(lat_before, mla.compress_latent_kv(xs))

        # V9-M10: Strided SSM + Conv1D exact rewind replay (`Hot == Cold`)
        ssm = ja.StridedSSMCheckpointReplay(state_dim=6, conv_width=4, stride=4)
        seq = rng.normal(size=(16, 6))
        d_hot = [None] * 16
        d_hot[10] = rng.normal(scale=0.5, size=(6,))
        ssm.run_sequence(seq, d_hot, start_t=0)
        h_rewound, c_rewound = ssm.run_sequence(seq, [None] * 16, start_t=10)
        ssm_cold = ja.StridedSSMCheckpointReplay(state_dim=6, conv_width=4, stride=4)
        h_cold, c_cold = ssm_cold.run_sequence(seq, [None] * 16, start_t=0)
        np.testing.assert_allclose(h_rewound, h_cold, atol=1e-14)
        np.testing.assert_allclose(c_rewound, c_cold, atol=1e-14)

        # V9-M11 & V9-M12: Abelian Block-SO(2) RoPE commuting phase robes & QK-Norm
        angles = rng.uniform(-math.pi, math.pi, size=(8,))
        freqs = 1.0 / (10000.0 ** (np.arange(8) / 8.0))
        robe = ja.BlockSO2RoPEPhaseRobe(angles)
        x_q = rng.normal(size=(16,))
        lhs = ja.BlockSO2RoPEPhaseRobe.apply_rope(robe.apply(x_q), pos=7, freqs=freqs)
        rhs = robe.apply(ja.BlockSO2RoPEPhaseRobe.apply_rope(x_q, pos=7, freqs=freqs))
        np.testing.assert_allclose(lhs, rhs, atol=1e-14)
        mm = ja.MultimodalQKNormGuard({"text": np.ones(16) * 1.5, "vision": np.ones(16) * 0.7})
        q_out = mm.qknorm_then_phase_robe(x_q, robe)
        self.assertAlmostEqual(float(np.linalg.norm(q_out)), 1.0, places=10)

    def test_03_domain_f3_fp8_single_int64_exact_rne_mxfp4_tp_and_spec_tree(self) -> None:
        # V9-M13: Frontier format wire-width minimax dichotomy & single-int64 exact reduction
        self.assertEqual(ja.FRONTIER_FORMAT_WIRE_BITS["fp8_e4m3fn"], 35)
        self.assertEqual(ja.FRONTIER_FORMAT_WIRE_BITS["nvfp4"], 39)
        self.assertEqual(ja.FRONTIER_FORMAT_WIRE_BITS["fp8_e5m2"], 49)
        self.assertEqual(ja.FRONTIER_FORMAT_WIRE_BITS["fp16"], 57)
        self.assertEqual(ja.FRONTIER_FORMAT_WIRE_BITS["bf16"], 278)
        self.assertEqual(ja.FRONTIER_FORMAT_WIRE_BITS["fp32"], 294)

        rng = np.random.default_rng(903)
        for fmt, shift in [("fp8_e4m3fn", 9), ("fp8_e5m2", 16), ("fp16", 24)]:
            ints = rng.integers(-200, 200, size=(16, 32), dtype=np.int64)
            shards = ints.astype(np.float64) / float(1 << shift)
            r1 = ja.mw_e5_single_int64_frontier_reduce(shards, fmt=fmt)
            perm = rng.permutation(16)
            r2 = ja.mw_e5_single_int64_frontier_reduce(shards[perm], fmt=fmt)
            np.testing.assert_array_equal(r1, r2)
        with self.assertRaises(ValueError):
            ja.mw_e5_single_int64_frontier_reduce(np.zeros((4, 8)), fmt="bf16")

        # V9-M15 / F3-B07: Saturating bitwise single-RNE decode_exact_z_fp8_e4m3fn_bits_np & fp16
        # Includes midpoint ties, subnormals, and >448 overflow saturation (NEVER 0x7F NaN!)
        q_bits = 12
        test_z = np.array(
            [0, 1, -1, 4, 8, 12, 16, 20, 24, 4096, -4096, 448 << 12, 500 << 12, -(500 << 12), 10**9],
            dtype=np.int64,
        )
        got_fp8 = ja.decode_exact_z_fp8_e4m3fn_bits_np(test_z, q_bits)
        for z_val, code in zip(test_z.tolist(), got_fp8.tolist()):
            exp_code = _exact_rne_fraction_to_fp8_e4m3fn(Fraction(z_val, 1 << q_bits))
            self.assertEqual(code, exp_code, f"FP8 mismatch at z={z_val}: got {code:#x}, exp {exp_code:#x}")
            self.assertNotEqual(code & 0x7F, 0x7F)  # Never NaN!
        got_fp16 = ja.decode_exact_z_fp16_bits_np(np.array([0, 4096, -4096, 70000 << 12], dtype=np.int64), 12)
        self.assertEqual(int(got_fp16[0]), 0x0000)
        self.assertEqual(int(got_fp16[1]), 0x3C00)  # +1.0
        self.assertEqual(int(got_fp16[2]), 0xBC00)  # -1.0
        self.assertEqual(int(got_fp16[3]), 0x7BFF)  # Saturates at max finite 65504, never Inf!

        # V9-M14: MXFP4 dual-path sidecar (`DelSHA == 0`)
        mx = ja.MXFP4DualPathSidecar(rng.normal(size=(64,)), block_size=32)
        dig0 = mx.sidecar_digest()
        self.assertGreaterEqual(mx.block_exponent_slack(0), 0.0)
        self.assertTrue(mx.enroll_skill("m1", np.ones(64, dtype=np.int64) * 5))
        self.assertTrue(mx.excise_skill("m1"))
        self.assertEqual(mx.sidecar_digest(), dig0)

        # V9-M16: Zero-AllReduce TP=4 block-diagonal conjugate Householder involutive check
        gamma = np.linspace(0.5, 2.0, 16)
        shards_u = [rng.normal(size=(4,)) for _ in range(4)]
        tp_robe = ja.TPLocalConjugateRobe(gamma, shards_u)
        xv = rng.normal(size=(16,))
        np.testing.assert_allclose(tp_robe.apply_tp_local(tp_robe.apply_tp_local(xv)), xv, atol=1e-13)

        # V9-M17 & V9-M18: Speculative curvature sync & transactional tree-verify rollback
        z_base = np.array([2.0, 1.0, 0.5, 0.0])
        d_small = np.array([0.05, -0.05, 0.0, 0.0])
        acc = ja.SpeculativeCurvatureSyncGate.acceptance_rate_exact(z_base, z_base + d_small)
        tv_ub = ja.SpeculativeCurvatureSyncGate.v5m08_tv_upper_bound(d_small)
        self.assertGreaterEqual(acc, 1.0 - tv_ub - 1e-12)
        tree = ja.TransactionalSpecTreeVerifier()
        tree.record_tombstone("revoked_sk")
        committed, vetoed = tree.verify_and_commit_branch(
            [101, 102, 103],
            [["clean_sk"], ["revoked_sk"], ["clean_sk"]],
            [False, False, False],
            accepted_len=3,
        )
        self.assertEqual(committed, [101])
        self.assertTrue(vetoed)

    def test_04_domain_f4_dual_woodbury_sink_cot_grammar_and_mcp(self) -> None:
        rng = np.random.default_rng(904)
        # V9-M19: Dual-Woodbury O(n^3) == primal O(d^3) to 1e-13
        x = rng.normal(size=(4, 64))
        y = rng.normal(size=(4, 3))
        w_dual = ja.DualWoodburySSRSCompiler.compile_dual_ridge(x, y, lam=0.25)
        w_primal = ja.DualWoodburySSRSCompiler.compile_primal_ridge(x, y, lam=0.25)
        np.testing.assert_allclose(w_dual, w_primal, atol=1e-13)

        prot = rng.normal(size=(3, 16))
        k_new = rng.normal(size=(16,))
        dv = rng.normal(size=(8,))
        dw_r1 = ja.DualWoodburySSRSCompiler.projected_rank1_zero_collateral(k_new, dv, prot)
        np.testing.assert_allclose(dw_r1 @ k_new, dv, atol=1e-12)
        np.testing.assert_allclose(dw_r1 @ prot.T, np.zeros((8, 3)), atol=1e-12)

        # V9-M20: Epoch-0 sink-orthogonal cap
        sinks = np.eye(16)[:2]
        cap = ja.SinkOrthogonalFewShotCap(sinks, max_spectral_norm=1.5)
        dw_cap = cap.compile_capped_delta(np.ones(16), np.ones(8) * 10.0)
        np.testing.assert_allclose(dw_cap @ sinks.T, np.zeros((8, 2)), atol=1e-12)
        self.assertLessEqual(float(np.linalg.norm(dw_cap, ord=2)), 1.5 + 1e-9)

        # V9-M21 & V9-M22: Span-sparse CoT governor escapes mid-<think> self-loop
        gov = ja.SpanSparseCoTGovernor(max_active_spans=2, cooldown_tokens=3, per_span_kl_cap=0.05)
        self.assertAlmostEqual(gov.max_horizon_kl_bound, 0.10)
        d_loop = gov.step(token_pos=1, in_think_phase=True, skill_requested=True, exogenous_trigger=False)
        self.assertFalse(d_loop.allow_skill)
        d_ok = gov.step(token_pos=2, in_think_phase=True, skill_requested=True, exogenous_trigger=True)
        self.assertTrue(d_ok.allow_skill)
        d_cd = gov.step(token_pos=3, in_think_phase=False, skill_requested=True, exogenous_trigger=True)
        self.assertFalse(d_cd.allow_skill)

        # V9-M23 & V9-M30: Grammar-projected Lemma C++ & Lexicographic SAFETY > CFG
        z = np.array([2.0, 1.5, 1.0, 0.5, 3.0])
        delta = np.array([1.2, 0.0, 0.0, 0.0, 0.0])
        gmask = np.array([True, True, True, False, False])
        eff, _ = ja.GrammarProjectedLemmaCPP.apply(z, delta, gmask)
        # Check untouched valid grammar tokens (indices 1, 2) preserve exact probability inside M!
        p_before = np.exp(z[gmask] - np.max(z[gmask]))
        p_before /= np.sum(p_before)
        p_after = np.exp(eff[gmask] - np.max(eff[gmask]))
        p_after /= np.sum(p_after)
        np.testing.assert_allclose(p_after[1:], p_before[1:], atol=1e-13)

        # Forced-JSON Jailbreak deadlock: M cap SAFE == empty -> SAFETY escape hatch wins even at 1e9 logit!
        z_adv = np.array([1e9, 0.0, -1e9])
        res_esc = ja.lexicographic_safety_cfg_decode(
            z_adv,
            grammar_mask=np.array([True, False, False]),
            safe_mask=np.array([False, True, True]),
            escape_refusal_token=2,
            safety_triggered=True,
        )
        self.assertEqual(res_esc.chosen_token, 2)
        self.assertEqual(res_esc.mode, "SAFETY_ESCAPE_HATCH")

        # V9-M24: Atomic 4-key MCP tool fence
        mcp = ja.AtomicFourKeyMCPFence(irreversible_tools=["wire_transfer"])
        mcp.authorize_epoch_digest("ep_01")
        v1 = mcp.check_tool_call(tool_name="wire_transfer", canonical_args=b"{}", epoch_digest="ep_01", provenance_skills=["s_ok"])
        self.assertTrue(v1.allowed)
        mcp.revoke_skill("s_bad")
        v2 = mcp.check_tool_call(tool_name="wire_transfer", canonical_args=b"{}", epoch_digest="ep_01", provenance_skills=["s_ok", "s_bad"])
        self.assertFalse(v2.allowed)

    def test_05_domain_f5_migration_bytes_distillation_grpo_rlvr_and_rank_ood(self) -> None:
        # V9-M25: TrunkAgnosticMigrationRecompiler (`d1=32 -> d2=12`, Hot == Cold, sticky C*)
        rec = ja.TrunkAgnosticMigrationRecompiler(num_classes=2)
        f1 = ja.CanonicalFactRecord("t1", "k1", b"Paris is in France", 0)
        f2 = ja.CanonicalFactRecord("t2", "k2", b"Secret revoked", 1)
        f3 = ja.CanonicalFactRecord("t3", "k3", b"Water boils at 100C", 1)
        self.assertTrue(rec.enroll_fact(f1))
        self.assertTrue(rec.enroll_fact(f2))
        self.assertTrue(rec.enroll_fact(f3))
        self.assertTrue(rec.excise_tenant("t2"))
        self.assertFalse(rec.enroll_fact(f2))  # Sticky C*

        def _embed_d1(r: ja.CanonicalFactRecord) -> np.ndarray:
            rng_l = np.random.default_rng(int.from_bytes(r.payload_utf8[:4].ljust(4, b"0"), "little"))
            return rng_l.normal(size=(32,))

        def _embed_d2(r: ja.CanonicalFactRecord) -> np.ndarray:
            rng_l = np.random.default_rng(int.from_bytes(r.payload_utf8[:4].ljust(4, b"0"), "little") + 1)
            return rng_l.normal(size=(12,))

        w1, _d1_hex = rec.compile_for_trunk(_embed_d1, target_dim=32)
        w2, d2_hex = rec.compile_for_trunk(_embed_d2, target_dim=12)
        self.assertEqual(w1.shape, (32, 2))
        self.assertEqual(w2.shape, (12, 2))
        cold = ja.TrunkAgnosticMigrationRecompiler(num_classes=2)
        cold.enroll_fact(f3)
        cold.enroll_fact(f1)
        w2_cold, d2_cold_hex = cold.compile_for_trunk(_embed_d2, target_dim=12)
        self.assertEqual(d2_hex, d2_cold_hex)
        np.testing.assert_array_equal(w2, w2_cold)

        # V9-M26: Cross-tokenizer byte-canonical guard
        bt = ja.ByteCanonicalTokenizerGuard()
        bt.register_forbidden_bytes(b"SECRET_KEY")
        self.assertTrue(bt.is_tombstoned(b"SECRET_KEY"))
        hits_32k = bt.scan_token_pieces([b"my ", b"SEC", b"RET_", b"KEY!"])
        hits_256k = bt.scan_token_pieces([b"my SECRET", b"_KEY!"])
        self.assertEqual(hits_32k, [b"SECRET_KEY"])
        self.assertEqual(hits_256k, hits_32k)

        # V9-M27: Cone-closed distillation & GRPO group isolation
        dfence = ja.ConeClosedDistillationGRPOFence()
        dfence.register("base_v1", tag="TAG_BASE")
        dfence.register("commons_1", parent_ids=["base_v1"], tag="TAG_COMMONS")
        dfence.register("tenant_x", parent_ids=["base_v1"], tag="TAG_TENANT")
        dfence.register("synth_leak", parent_ids=["tenant_x"], tag="TAG_SYNTHETIC")
        self.assertTrue(dfence.is_distillation_clean("commons_1"))
        self.assertFalse(dfence.is_distillation_clean("synth_leak"))
        adv_tainted, ok_t = dfence.grpo_fenced_advantages(["commons_1", "synth_leak"], np.array([1.0, 5.0]))
        self.assertFalse(ok_t)
        np.testing.assert_array_equal(adv_tainted, np.zeros(2))
        adv_clean, ok_c = dfence.grpo_fenced_advantages(["commons_1", "base_v1"], np.array([1.0, 3.0]))
        self.assertTrue(ok_c)
        self.assertGreater(float(adv_clean[1]), 0.0)

        # V9-M28: RLVR K-step homotopy trust-region override (every step <= 32)
        hom = ja.RLVRHomotopyTrustRegionRouter(max_step_norm_sq=32.0, max_steps=16)
        res = hom.override_target(np.array([40.0, 0.0, -5.0]), target_token=1, target_margin=3.0)
        self.assertTrue(res.certified_v5m08)
        self.assertLessEqual(res.max_step_norm_sq, 32.0 + 1e-9)
        self.assertGreater(res.target_prob, 0.90)

        # V9-M29: Rank-calibrated monotone-invariant OOD gate
        cal = np.linspace(0.1, 1.0, 99)
        g_raw = ja.RankCalibratedOODGate(cal, alpha=0.05)
        g_warp = ja.RankCalibratedOODGate(np.exp(3.0 * cal) + 7.0, alpha=0.05)
        for s in [0.05, 0.5, 0.99, 1.5]:
            self.assertEqual(g_raw.accept(s), g_warp.accept(math.exp(3.0 * s) + 7.0))

    def test_06_domain_f6_scale_containment_dp_bucket_and_watermark(self) -> None:
        # V9-M31: Per-row symL1 fault containment & uniform quota
        self.assertEqual(ja.exact_uniform_quota(1000, 8), 125)
        terms = np.array([[10, 20], [900, 200], [5, -5]], dtype=np.int64)
        valid, sums = ja.per_row_syml1_guard(terms, cap=1000)
        self.assertEqual(valid.tolist(), [True, False, True])
        self.assertEqual(sums[0], 30)
        self.assertEqual(sums[2], 0)

        # V9-M32: Partitioned timing-paced LRU
        lru = ja.PartitionedPacedLRUGate(per_tenant_capacity=2, pacing_bucket_us=100.0)
        lru.put("tA", "k1", b"v1")
        lru.put("tB", "x1", b"b1")
        lru.put("tB", "x2", b"b2")
        lru.put("tB", "x3", b"b3")  # Evicts only inside tB!
        self.assertEqual(lru.tenant_evictions("tA"), 0)
        self.assertEqual(lru.tenant_evictions("tB"), 1)
        val, paced = lru.get("tA", "k1", raw_latency_us=37.0)
        self.assertEqual(val, b"v1")
        self.assertEqual(paced, 100.0)

        # V9-M33: Two-tier layer-l* scoped prefix KV + sticky TOCTOU guard
        kv = ja.TwoTierScopedPrefixKVCache(cut_layer=8)
        kv.put_tier0_base("p1", np.ones((2, 4)))
        self.assertTrue(kv.put_tier1_scoped(tenant_id="t1", active_skills=["s1"], prefix_hash="p1", kv_tensor=np.ones((2, 4)) * 2))
        kv.excise_skill("s1")
        self.assertIsNone(kv.get_tier1_scoped(tenant_id="t1", active_skills=["s1"], prefix_hash="p1"))
        self.assertFalse(kv.put_tier1_scoped(tenant_id="t1", active_skills=["s1"], prefix_hash="p1", kv_tensor=np.ones((2, 4))))

        # V9-M34: Geo-replicated tombstone join-semilattice + bounded lease fence
        geo = ja.GeoReplicatedTombstoneLease(max_lease_delta_s=5.0)
        geo.sync_region("eu-west", ["s_eu"], now_s=100.0)
        geo.sync_region("us-east", ["s_us"], now_s=100.0)
        merged = geo.merge_regions("eu-west", "us-east", now_s=101.0)
        self.assertEqual(merged, frozenset({"s_eu", "s_us"}))
        self.assertFalse(geo.check_serve("us-east", "s_eu", now_s=102.0).allowed)
        self.assertFalse(geo.check_serve("us-east", "s_ok", now_s=110.0).allowed)  # Lease expired fail-closed!

        # V9-M35: Individual/cohort Rényi auto-retirement (`retire_exhausted_tenants=True`)
        bank = ja.ReversibleDPSufficientStatBank(feature_dim=4, num_classes=2, renyi_mu_sq_cap=0.05)
        rng = np.random.default_rng(906)
        bank.enroll_tenant("t1", rng.normal(size=(4, 4)), np.array([0, 1, 0, 1]))
        bank.enroll_tenant("t2", rng.normal(size=(4, 4)), np.array([1, 0, 1, 0]))
        r1 = bank.release_private_ridge(mu_release=0.20, rng_seed=1, retire_exhausted_tenants=True)
        self.assertFalse(r1.abstained)
        # Enroll fresh tenant t3 with zero prior queries; t1/t2 would exceed 0.05 cap on next 0.20 query!
        bank.enroll_tenant("t3", rng.normal(size=(4, 4)), np.array([0, 1, 1, 0]))
        # Without retirement it abstains; with retire_exhausted_tenants=True, t1/t2 auto-retire & t3 succeeds!
        r_block = bank.release_private_ridge(mu_release=0.20, rng_seed=2, retire_exhausted_tenants=False)
        self.assertTrue(r_block.abstained)
        r2 = bank.release_private_ridge(mu_release=0.20, rng_seed=2, retire_exhausted_tenants=True)
        self.assertFalse(r2.abstained)

        # V9-M35: O(1) 8-byte watermark tombstone compaction in EliasFanoZone1Vault
        vault = ja.EliasFanoZone1Vault(universe_u=1024, byte_budget=256, max_tombstones=16)
        self.assertTrue(vault.insert(10))
        self.assertTrue(vault.insert(20))
        self.assertTrue(vault.excise(10))
        reclaimed = vault.compact_tombstones_watermark(15)
        self.assertEqual(reclaimed, 1)
        self.assertEqual(vault.tombstone_watermark, 15)
        self.assertFalse(vault.insert(10))
        self.assertFalse(vault.insert(15))
        self.assertTrue(vault.insert(25))

        # V9-M36: CertifiedOuterRadiusBucketRouter (`0` false negatives vs brute-force + `DelSHA == 0`)
        anchors = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [6.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        b_router = ja.CertifiedOuterRadiusBucketRouter(anchors, max_radius_sq=5.0, max_tau=2.0)
        bf_router = ja.CompactEllipsoidQuotientRouter(max_radius_sq=5.0, max_tau=2.0)
        profs = []
        for i in range(40):
            anc = anchors[i % 4]
            center = anc + rng.normal(scale=0.15, size=(8,))
            u_b = np.eye(8)[:, :2]
            prof = ja.CompactEllipsoidProfile(
                skill_id=f"sk_{i:02d}",
                center=center,
                basis_u=u_b,
                precision_diag=np.array([4.0, 4.0]),
                ellipsoid_radius_sq=1.0,
                admit_threshold_tau=0.5,
            )
            profs.append(prof)
            self.assertTrue(b_router.enroll(prof))
            self.assertTrue(bf_router.enroll(prof))
        q = anchors[1] + rng.normal(scale=0.05, size=(8,))
        got_sid, got_hi, pruned, _evals = b_router.route(q)
        bf_sid, bf_hi = bf_router.route(q)
        self.assertEqual(got_sid, bf_sid)
        self.assertAlmostEqual(got_hi, bf_hi, places=12)
        self.assertGreaterEqual(pruned, 1)
        self.assertTrue(b_router.excise("sk_00"))
        cold_router = ja.CertifiedOuterRadiusBucketRouter(anchors, max_radius_sq=5.0, max_tau=2.0)
        for p in profs[1:]:
            cold_router.enroll(p)
        self.assertEqual(b_router.canonical_digest(), cold_router.canonical_digest())

    def test_07_domain_f7_greybox_cusum_sse_minimax_autoingest_and_bayes(self) -> None:
        # V9-M37: Three-tier lattice & exact grey-box Lemma C++ (`0.0` outside-CE drift with unknown Z!)
        self.assertFalse(ja.ThreeTierCapabilityLattice.supports_exact_lemma_cpp(ja.ThreeTierCapabilityLattice.TEXT_ONLY, support_subset_of_observed=True))
        self.assertTrue(ja.ThreeTierCapabilityLattice.supports_exact_lemma_cpp(ja.ThreeTierCapabilityLattice.LOGPROBS_LOGIT_BIAS, support_subset_of_observed=True))
        self.assertFalse(ja.ThreeTierCapabilityLattice.supports_exact_lemma_cpp(ja.ThreeTierCapabilityLattice.LOGPROBS_LOGIT_BIAS, support_subset_of_observed=False))

        full_z = np.array([2.5, 1.8, 1.2, 0.4, -0.5, -1.0, -2.0])
        log_z = float(np.log(np.sum(np.exp(full_z))))
        full_logp = full_z - log_z
        obs_logprobs = {0: float(full_logp[0]), 1: float(full_logp[1]), 2: float(full_logp[2])}
        cal_bias, _ = ja.greybox_exact_lemma_cpp_shift(obs_logprobs, {0: -1.0, 1: 1.5})
        z_after = full_z.copy()
        for tid, bval in cal_bias.items():
            z_after[tid] += bval
        p_before = np.exp(full_z - np.max(full_z))
        p_before /= np.sum(p_before)
        p_after = np.exp(z_after - np.max(z_after))
        p_after /= np.sum(p_after)
        # Outside support tokens {2, 3, 4, 5, 6} suffer EXACT 0.0 probability/CE drift!
        np.testing.assert_allclose(p_after[2:], p_before[2:], atol=1e-14)

        # V9-M38: Spanning-anchor drift CUSUM catches silent upstream checkpoint swap
        ref = np.eye(4)
        cusum = ja.SpanningAnchorDriftCUSUM(ref, drift_allowance=0.05, quarantine_threshold=0.5)
        for _ in range(10):
            self.assertFalse(cusum.observe(ref + 0.01).quarantined)
        trig = False
        for _ in range(10):
            if cusum.observe(ref + 0.30).quarantined:
                trig = True
                break
        self.assertTrue(trig)

        # V9-M39: Exact minimax B* = L - 1 streaming SSE lookahead scanner (zero leaked forbidden spans!)
        gate = ja.StreamingSSELookaheadGate(["FORBIDDEN"])
        self.assertEqual(gate.minimax_buffer_len, len("forbidden") - 1)
        emitted = []
        triggered = False
        # Inject zero-width characters across split SSE chunks
        for ch in ["hello ", "for\u200b", "bid", "den", " world"]:
            e, v = gate.push_chunk(ch)
            emitted.append(e)
            if v:
                triggered = True
                break
        self.assertTrue(triggered)
        self.assertNotIn("forbidden", "".join(emitted))

        # V9-M40 & V9-M41: StreamEpochLeaseFence & StatelessAutoIngestLedger (`Hot == Cold`, `k!`)
        sf = ja.StreamEpochLeaseFence(initial_epoch=1, active_skills=["s1"])
        ep, dig = sf.open_stream("st_1")
        sf.advance_epoch(["s1", "s2"])
        self.assertTrue(sf.verify_chunk_epoch("st_1", ep, dig))
        self.assertFalse(sf.verify_chunk_epoch("st_1", 2, sf.control_plane_digest()))

        l1 = ja.StatelessAutoIngestLedger()
        l1.learn("r1", scope="billing", canonical_fact="Net 30 terms")
        l1.learn("r2", scope="legal", canonical_fact="Revoked clause")
        l1.learn("r3", scope="billing", canonical_fact="USD only")
        l1.excise("r2")
        l2 = ja.StatelessAutoIngestLedger()
        l2.learn("r3", scope="billing", canonical_fact="USD only")
        l2.learn("r1", scope="billing", canonical_fact="Net 30 terms")
        self.assertEqual(l1.state_digest(), l2.state_digest())

        # V9-M42: Exact Bayes base-rate OOD precision inversion
        p_eval = ja.eval_to_prod_bayes_precision(tpr=0.99, fpr=0.05, prevalence=0.50)
        p_prod = ja.eval_to_prod_bayes_precision(tpr=0.99, fpr=0.05, prevalence=0.01)
        self.assertGreater(p_eval, 0.95)
        self.assertLess(p_prod, 0.18)  # 16x odds collapse!
        verdict = ja.EvalToProdAuditGate.audit(tpr=0.99, fpr=0.05, prod_prevalence=0.01, min_prod_precision=0.80)
        self.assertFalse(verdict.passed)

    def test_08_v90_release_hygiene_zero_asserts_and_paths(self) -> None:
        self.assertEqual(ja.__version__, "10.3.3")
        local_user_pat = re.compile(r"C:" + (chr(92) * 2) + r"Users", re.IGNORECASE)
        for fname in (
            "frontier_serving_v9.py",
            "frontier_arch_silicon_v9.py",
            "frontier_lifecycle_cot_v9.py",
            "frontier_scale_api_v9.py",
        ):
            p = REPO_ROOT / "src" / "jubilee_ai" / fname
            txt = p.read_text(encoding="utf-8")
            tree = ast.parse(txt, filename=str(p))
            self.assertEqual([n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)], [], f"assert in {fname}")
            self.assertIsNone(local_user_pat.search(txt), f"personal path in {fname}")


if __name__ == "__main__":
    unittest.main()
