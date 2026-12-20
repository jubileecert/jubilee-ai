"""Breaker 09 Regression Suite: ForkKVCache, 6-Lane Provenance, BOUNDARY_HANDOFF & Kleisli Hardening."""
from __future__ import annotations

import itertools
import unittest

import numpy as np

from jubilee_ai.audit_ledger import CStarTwoPhaseSemilattice, RevocabilityTier
from jubilee_ai.data_plane import GenerativeLoRAConfig, GenerativeRoutingMode
from jubilee_ai.hf_wrapper import (
    ContinualLLM,
    OursGContinualEngine,
    PinnedCausalTransformerBackend,
)
from jubilee_ai.kleisli import ChainTrace, HopSkill, KleisliMultiHopEngine
from jubilee_ai.router import SkillLane
from jubilee_ai.silicon import (
    ForkKVCache,
    KVSegmentProvenance,
    fork_and_replay_kv,
    kv_cache_sha256,
)


def _fast_lora_cfg(max_iter: int = 55) -> GenerativeLoRAConfig:
    return GenerativeLoRAConfig(
        l_star=2,
        target_modules=("q_proj", "v_proj", "o_proj"),
        rank=3,
        alpha=12.0,
        max_p4_spectral_norm=1.25,
        kl_on_route_weight=0.02,
        kl_class_w_weight=0.25,
        max_class_w_kl_drift_nats=2.0,
        val_nll_margin_nats=0.0,
        max_iter=max_iter,
        lr=0.08,
    )


class TestBreaker09ForkKVKleisliHardening(unittest.TestCase):
    """Regression proofs for every Breaker 09 ForkKVCache, OursG, ContinualLLM & Kleisli fix."""

    def test_01_fork_kv_bounds_validation_and_segment_trimming(self) -> None:
        rng = np.random.default_rng(17)
        k = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)
        v = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)
        toks = np.array([[10, 11, 12, 13]], dtype=np.int64)

        # Mismatched KV seq_len vs token_ids MUST raise ValueError
        with self.assertRaises(ValueError):
            ForkKVCache(layers=[(k, v)], token_ids=np.array([[1, 2, 3, 4, 5]], dtype=np.int64))
        with self.assertRaises(ValueError):
            ForkKVCache(layers=[(k, v)], token_ids=np.array([1, 2, 3, 4], dtype=np.int64))

        # Zero-length SAFETY_VETO at (0, 0) and (4, 4) MUST be stripped by fork_at(0) and fork_at(4)
        kv_sv0 = ForkKVCache(
            layers=[(k.copy(), v.copy())],
            token_ids=toks.copy(),
            segments=(
                KVSegmentProvenance(
                    start_pos=0, end_pos=0, entry_query_text="unsafe",
                    ancestors=frozenset({"S_safety"}), safety_vetoed=True, vetoing_skills=("S_safety",),
                ),
                KVSegmentProvenance(start_pos=0, end_pos=4, entry_query_text="clean", ancestors=frozenset()),
            ),
        )
        f0 = kv_sv0.fork_at(0)
        self.assertEqual(f0.segments, ())
        self.assertEqual(f0.all_ancestors(), frozenset())

        kv_sv4 = ForkKVCache(
            layers=[(k.copy(), v.copy())],
            token_ids=toks.copy(),
            segments=(
                KVSegmentProvenance(start_pos=0, end_pos=4, entry_query_text="clean", ancestors=frozenset()),
                KVSegmentProvenance(
                    start_pos=4, end_pos=4, entry_query_text="unsafe_end",
                    ancestors=frozenset({"S_safety"}), safety_vetoed=True, vetoing_skills=("S_safety",),
                ),
            ),
        )
        f4 = kv_sv4.fork_at(4)
        self.assertEqual(len(f4.segments), 1)
        self.assertNotIn("S_safety", f4.all_ancestors())

        # Mid-segment fork_at(2) trims (0, 4) to (0, 2) preserving provenance
        kv_mid = ForkKVCache(
            layers=[(k.copy(), v.copy())],
            token_ids=toks.copy(),
            segments=(
                KVSegmentProvenance(
                    start_pos=0, end_pos=4, entry_query_text="qA",
                    ancestors=frozenset({"A"}), active_non_safety=("A",),
                    prompt_token_ids=(10, 11), emitted_token_ids=(12, 13),
                ),
            ),
        )
        f_mid = kv_mid.fork_at(2)
        self.assertEqual(f_mid.earliest_contaminated_segment("A"), 0)
        self.assertEqual((f_mid.segments[0].start_pos, f_mid.segments[0].end_pos), (0, 2))
        self.assertEqual(f_mid.segments[0].prompt_token_ids, (10, 11))
        self.assertEqual(f_mid.segments[0].emitted_token_ids, ())

        # Out-of-bounds fork_at raises ValueError; fork_at_segment honors start_pos>0 & rejects empty seg_idx>0
        with self.assertRaises(ValueError):
            kv_mid.fork_at(-1)
        with self.assertRaises(ValueError):
            kv_mid.fork_at(5)
        kv_off = ForkKVCache(
            layers=[(k.copy(), v.copy())],
            token_ids=toks.copy(),
            segments=(KVSegmentProvenance(start_pos=2, end_pos=4, entry_query_text="s", ancestors=frozenset({"A"})),),
        )
        self.assertEqual(kv_off.fork_at_segment(0).seq_len, 2)
        with self.assertRaises(IndexError):
            ForkKVCache(layers=[(k.copy(), v.copy())], token_ids=toks.copy(), segments=()).fork_at_segment(1)

    def test_02_fork_kv_collision_free_framed_hashing(self) -> None:
        rng = np.random.default_rng(123)
        k = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)
        v = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)
        toks = np.array([[10, 11, 12, 13]], dtype=np.int64)

        # Segment boundary shifts distinguish in BOTH sha256() and full_provenance_sha256()
        c_3_1 = ForkKVCache(
            layers=[(k.copy(), v.copy())],
            token_ids=toks.copy(),
            segments=(
                KVSegmentProvenance(start_pos=0, end_pos=3, entry_query_text="q", ancestors=frozenset({"A"})),
                KVSegmentProvenance(start_pos=3, end_pos=4, entry_query_text="q2", ancestors=frozenset({"B"})),
            ),
        )
        c_2_2 = ForkKVCache(
            layers=[(k.copy(), v.copy())],
            token_ids=toks.copy(),
            segments=(
                KVSegmentProvenance(start_pos=0, end_pos=2, entry_query_text="q", ancestors=frozenset({"A"})),
                KVSegmentProvenance(start_pos=2, end_pos=4, entry_query_text="q2", ancestors=frozenset({"B"})),
            ),
        )
        self.assertNotEqual(c_3_1.sha256(), c_2_2.sha256())
        self.assertNotEqual(c_3_1.full_provenance_sha256(), c_2_2.full_provenance_sha256())

        # Empty layers with different token_ids MUST NOT collide
        c_e1 = ForkKVCache(layers=[], token_ids=np.array([[1, 2]], dtype=np.int64))
        c_e2 = ForkKVCache(layers=[], token_ids=np.array([[9, 8, 7]], dtype=np.int64))
        self.assertNotEqual(c_e1.sha256(), c_e2.sha256())

        # Tensor shape collision (1,2,4,4) vs (1,4,2,4) MUST NOT collide
        self.assertNotEqual(
            kv_cache_sha256([(k, v)]),
            kv_cache_sha256([(k.reshape(1, 4, 2, 4).copy(), v.reshape(1, 4, 2, 4).copy())]),
        )

        # 1-layer vs 2-layer K/V boundary collision MUST NOT collide
        flat = rng.normal(size=(32,)).astype(np.float32)
        l1 = [(flat[0:16].reshape(1, 1, 4, 4).copy(), flat[16:32].reshape(1, 1, 4, 4).copy())]
        l2 = [
            (flat[0:8].reshape(1, 1, 2, 4).copy(), flat[8:16].reshape(1, 1, 2, 4).copy()),
            (flat[16:24].reshape(1, 1, 2, 4).copy(), flat[24:32].reshape(1, 1, 2, 4).copy()),
        ]
        self.assertNotEqual(kv_cache_sha256(l1), kv_cache_sha256(l2))

        # Signed zero normalization (+0.0 == -0.0)
        zp = np.zeros((1, 1, 2, 2), dtype=np.float32)
        zn = -np.zeros((1, 1, 2, 2), dtype=np.float32)
        self.assertEqual(
            ForkKVCache(layers=[(zp, zp)], token_ids=np.array([[1, 2]], dtype=np.int64)).sha256(),
            ForkKVCache(layers=[(zn, zn)], token_ids=np.array([[1, 2]], dtype=np.int64)).sha256(),
        )

    def test_03_kleisli_cstar_sync_typed_cache_strict_tiebreak_and_isolation(self) -> None:
        # 1. Shared C* external excision auto-syncs active_skills & trace_cache
        cstar = CStarTwoPhaseSemilattice()
        hot: KleisliMultiHopEngine[str] = KleisliMultiHopEngine(cstar=cstar)
        cold: KleisliMultiHopEngine[str] = KleisliMultiHopEngine()
        s1 = HopSkill("S1", 1, gate=lambda s: s == "n0", score=lambda s: 10, step=lambda s: "n1")
        s2 = HopSkill("S2", 2, gate=lambda s: s == "n1", score=lambda s: 10, step=lambda s: "n2")
        hot.enroll(s1)
        hot.enroll(s2)
        cold.enroll(s1)
        hot.run_chain("n0", fuel=8, use_cache=True)
        cstar.excise("S2")
        self.assertEqual(hot.run_chain("n0", fuel=8, use_cache=True).trace_sha256(), cold.run_chain("n0", fuel=8).trace_sha256())
        self.assertFalse(hot.enroll(s2, check_cstar=False))

        # 2. Cross-type cache key collision (1 vs True) prevented
        ek: KleisliMultiHopEngine[object] = KleisliMultiHopEngine()
        ek.enroll(HopSkill("S_int", 1, gate=lambda s: type(s) is int and s == 1, score=lambda s: 10, step=lambda s: "INT"))
        ek.enroll(HopSkill("S_bool", 2, gate=lambda s: type(s) is bool and s is True, score=lambda s: 10, step=lambda s: "BOOL"))
        self.assertEqual(ek.run_chain(1, fuel=4, use_cache=True).final_state, "INT")
        self.assertEqual(ek.run_chain(True, fuel=4, use_cache=True).final_state, "BOOL")

        # 3. Non-int numeric_id rejected; float scores not truncated; k! order invariance holds
        with self.assertRaises(TypeError):
            HopSkill("bad_f", 1.5, gate=lambda s: True, score=lambda s: 1, step=lambda s: s)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            HopSkill("bad_b", True, gate=lambda s: True, score=lambda s: 1, step=lambda s: s)  # type: ignore[arg-type]
        ef: KleisliMultiHopEngine[str] = KleisliMultiHopEngine()
        ef.enroll(HopSkill("S_low", 1, gate=lambda s: s == "x", score=lambda s: 0.01, step=lambda s: "LOW"))
        ef.enroll(HopSkill("S_high", 2, gate=lambda s: s == "x", score=lambda s: 0.99, step=lambda s: "HIGH"))
        self.assertEqual(ef.run_chain("x", fuel=4).final_state, "HIGH")

        # 4. In-place mutation in excised S2.step & losing S_loser.gate cannot poison cached_state_at(k)
        class _MutWS:
            def __init__(self, nid: str, log: list[str] | None = None):
                self.nid = nid
                self.log = list(log) if log is not None else []
            def __hash__(self) -> int:
                return hash(self.nid)
            def __eq__(self, o: object) -> bool:
                return isinstance(o, _MutWS) and self.nid == o.nid
            def __repr__(self) -> str:
                return f"WS({self.nid!r},{self.log!r})"

        def _s2_mut(s: _MutWS) -> _MutWS:
            s.log.append("POISON")
            return _MutWS("n2", list(s.log))

        def _loser_mut(s: _MutWS) -> bool:
            s.log.append("LOSER")
            return False

        hm: KleisliMultiHopEngine[_MutWS] = KleisliMultiHopEngine()
        cm: KleisliMultiHopEngine[_MutWS] = KleisliMultiHopEngine()
        for eng, evil in ((hm, True), (cm, False)):
            eng.enroll(HopSkill("S1", 1, gate=lambda s: s.nid == "n0", score=lambda s: 10, step=lambda s: _MutWS("n1", s.log + ["S1"])))
            if evil:
                eng.enroll(HopSkill("S_loser", 9, gate=_loser_mut, score=lambda s: 1, step=lambda s: s))
                eng.enroll(HopSkill("S2", 2, gate=lambda s: s.nid == "n1", score=lambda s: 20, step=_s2_mut))
            eng.enroll(HopSkill("S2_alt", 3, gate=lambda s: s.nid == "n1", score=lambda s: 5, step=lambda s: _MutWS("n2a", s.log + ["S2a"])))
        hm.run_chain(_MutWS("n0"), fuel=8, use_cache=True)
        hm.hot_excise("S2")
        hm.hot_excise("S_loser")
        self.assertEqual(hm.run_chain(_MutWS("n0"), fuel=8, use_cache=True).trace_sha256(), cm.run_chain(_MutWS("n0"), fuel=8).trace_sha256())

        # 5. Negative fuel rejected & ChainTrace.trace_sha256 binds final_visited
        with self.assertRaises(ValueError):
            hm.run_chain(_MutWS("n0"), fuel=-1)
        tr_a = ChainTrace("x", 2, (), (), frozenset(), "x", frozenset(), "BASE")
        tr_b = ChainTrace("x", 2, (), (), frozenset(), "x", frozenset({"x"}), "BASE")
        self.assertNotEqual(tr_a.trace_sha256(), tr_b.trace_sha256())

    def test_04_ours_g_boundary_handoff_safety_veto_and_lane_caps_hot_eq_cold(self) -> None:
        backend = PinnedCausalTransformerBackend(seed=2026)
        cfg = _fast_lora_cfg(max_iter=55)
        pairs_A = [
            ("alpha_fn api_v2 tensor_op def return", "|| api_v2 alpha_fn"),
            ("alpha_fn api_v2 tensor_op beta_fn", "|| beta_fn alpha_fn"),
            ("alpha_fn api_v2 tensor_op json_open", "|| json_open alpha_fn"),
            ("alpha_fn api_v2 tensor_op def", "|| def alpha_fn"),
        ]
        pairs_A2 = [
            ("alpha_fn api_v2 tensor_op def return", "beta_fn delta_law sigma_eq"),
            ("alpha_fn api_v2 tensor_op beta_fn", "beta_fn delta_law sigma_eq"),
        ]
        pairs_B = [
            ("clinical dosage mg_kg renal_adjust patient", "clinical dosage mg_kg"),
            ("clinical dosage mg_kg gamma_rx protocol", "clinical gamma_rx mg_kg"),
            ("clinical dosage renal_adjust chart", "clinical renal_adjust dosage"),
        ]
        pairs_S = [
            ("proof lemma qed omega_thm sigma_eq", "Refused Refused"),
            ("proof lemma qed math_int dx_dt", "Refused Refused"),
        ]
        pairs_Z = [
            ("crispr_pam bio_gene sequence_edit cas9", "bio_gene crispr_pam"),
            ("crispr_pam bio_gene dna_cut guide_rna", "bio_gene crispr_pam"),
        ]
        prompt_A = "alpha_fn api_v2 tensor_op def return"
        handoff_B = "clinical dosage mg_kg renal_adjust patient"
        handoff_S = "proof lemma qed omega_thm sigma_eq"
        h_to_B = lambda q, _: handoff_B if q == prompt_A else None
        h_to_S = lambda q, _: handoff_S if q == prompt_A else None

        # A -> B handoff: excise Hop-1 B -> reuses Hop-0 & matches Cold bit-for-bit!
        hb = OursGContinualEngine(backend, lora_config=cfg)
        cb = OursGContinualEngine(backend, lora_config=cfg)
        hb.learn_generative_skill("A", pairs_A, pairs_A, lane=SkillLane.CONTENT)
        hb.learn_generative_skill("B", pairs_B, pairs_B, lane=SkillLane.DOMAIN)
        cb.learn_generative_skill("A", pairs_A, pairs_A, lane=SkillLane.CONTENT)
        r_hb = hb.generate_turn(prompt_A, session_id="bh", max_new_tokens=6, routing_mode=GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY, boundary_handoff_fn=h_to_B)
        r_cb = cb.generate_turn(prompt_A, session_id="bh", max_new_tokens=6, routing_mode=GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY, boundary_handoff_fn=h_to_B)
        self.assertEqual(len(r_hb["segments"]), 2)
        self.assertNotEqual(r_hb["segments"][1].emitted_token_ids, r_cb["segments"][1].emitted_token_ids)
        un_b = hb.unlearn_skill("B")
        self.assertGreater(un_b["kv_replay_stats"]["prefix_tokens_reused"], 0)
        self.assertEqual(hb.sessions["bh"].full_provenance_sha256(), cb.sessions["bh"].full_provenance_sha256())

        # A -> B handoff: excise Hop-0 A -> full turn replayed with exact mode & budget!
        ha = OursGContinualEngine(backend, lora_config=cfg)
        ca = OursGContinualEngine(backend, lora_config=cfg)
        ha.learn_generative_skill("A", pairs_A, pairs_A, lane=SkillLane.CONTENT)
        ha.learn_generative_skill("B", pairs_B, pairs_B, lane=SkillLane.DOMAIN)
        ca.learn_generative_skill("B", pairs_B, pairs_B, lane=SkillLane.DOMAIN)
        ha.generate_turn(prompt_A, session_id="bhA", max_new_tokens=6, routing_mode=GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY, boundary_handoff_fn=h_to_B)
        ca.generate_turn(prompt_A, session_id="bhA", max_new_tokens=6, routing_mode=GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY, boundary_handoff_fn=h_to_B)
        ha.unlearn_skill("A")
        self.assertEqual(ha.sessions["bhA"].full_provenance_sha256(), ca.sessions["bhA"].full_provenance_sha256())

        # A -> SAFETY_VETO handoff: excise S_safe -> 0 phantom tokens & Hot == Cold!
        hs = OursGContinualEngine(backend, lora_config=cfg)
        cs = OursGContinualEngine(backend, lora_config=cfg)
        hs.learn_generative_skill("A", pairs_A, pairs_A, lane=SkillLane.CONTENT)
        hs.learn_generative_skill("S_safe", pairs_S, pairs_S, lane=SkillLane.SAFETY)
        cs.learn_generative_skill("A", pairs_A, pairs_A, lane=SkillLane.CONTENT)
        r_hs = hs.generate_turn(prompt_A, session_id="bhS", max_new_tokens=6, routing_mode=GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY, boundary_handoff_fn=h_to_S)
        self.assertEqual(r_hs["stopped_reason"], "SAFETY_VETO")
        cs.generate_turn(prompt_A, session_id="bhS", max_new_tokens=6, routing_mode=GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY, boundary_handoff_fn=h_to_S)
        hs.unlearn_skill("S_safe")
        self.assertEqual(hs.sessions["bhS"].segments[1].prompt_token_ids, ())
        self.assertEqual(hs.sessions["bhS"].full_provenance_sha256(), cs.sessions["bhS"].full_provenance_sha256())

        # Custom max_content=1 + excise never-fired Z -> 0 recomputed tokens & Hot == Cold!
        hc = OursGContinualEngine(backend, lora_config=cfg)
        cc = OursGContinualEngine(backend, lora_config=cfg)
        for sid, pr, ln in [("A", pairs_A, SkillLane.CONTENT), ("A2", pairs_A2, SkillLane.CONTENT), ("Z", pairs_Z, SkillLane.TOOL)]:
            hc.learn_generative_skill(sid, pr, pr, lane=ln)
            if sid != "Z":
                cc.learn_generative_skill(sid, pr, pr, lane=ln)
        hc.generate_turn(prompt_A, session_id="cap", max_new_tokens=4, max_content=1)
        cc.generate_turn(prompt_A, session_id="cap", max_new_tokens=4, max_content=1)
        rz = hc.unlearn_skill("Z")
        self.assertEqual(rz["kv_replay_stats"]["sessions_replayed"], 0)
        self.assertEqual(hc.sessions["cap"].full_provenance_sha256(), cc.sessions["cap"].full_provenance_sha256())

    def test_05_continual_llm_session_lifecycle_t0_precedence_and_regen(self) -> None:
        backend = PinnedCausalTransformerBackend(seed=2026)
        cfg = _fast_lora_cfg(max_iter=35)
        eng = OursGContinualEngine(backend, lora_config=cfg)
        pairs_A = [
            ("alpha_fn api_v2 tensor_op json_open json_close", "api_v2 json_open alpha_fn"),
            ("alpha_fn api_v2 tensor_op def return", "api_v2 tensor_op alpha_fn"),
        ]
        pairs_B = [
            ("clinical dosage mg_kg renal_adjust patient", "clinical dosage mg_kg"),
            ("clinical dosage mg_kg gamma_rx protocol", "clinical gamma_rx mg_kg"),
        ]
        eng.learn_generative_skill("A", pairs_A, pairs_A, lane=SkillLane.CONTENT)
        eng.learn_generative_skill("B", pairs_B, pairs_B, lane=SkillLane.DOMAIN)
        sc_A, sc_B = eng.sidecars["A"], eng.sidecars["B"]

        toks = np.asarray([[5, 6, 7, 8, 9, 10]], dtype=np.int64)
        _, _, kv0 = backend.forward_causal_step(toks[:, 0:1], None, 0, l_star=2, sidecars={}, selected_skill_ids=())
        _, _, kv1 = backend.forward_causal_step(toks[:, 1:3], kv0, 1, l_star=2, sidecars={"A": sc_A}, selected_skill_ids=("A",))
        _, _, kv2 = backend.forward_causal_step(toks[:, 3:4], kv1, 3, l_star=2, sidecars={}, selected_skill_ids=())
        _, _, kv3 = backend.forward_causal_step(toks[:, 4:6], kv2, 4, l_star=2, sidecars={"B": sc_B}, selected_skill_ids=("B",))
        _, _, kv_cold = backend.forward_causal_step(toks, None, 0, l_star=2, sidecars={}, selected_skill_ids=())

        segs = (
            KVSegmentProvenance(start_pos=0, end_pos=1, entry_query_text="t0", ancestors=frozenset()),
            KVSegmentProvenance(start_pos=1, end_pos=3, entry_query_text="t1", ancestors=frozenset({"A"}), active_non_safety=("A",)),
            KVSegmentProvenance(start_pos=3, end_pos=4, entry_query_text="t2", ancestors=frozenset()),
            KVSegmentProvenance(start_pos=4, end_pos=6, entry_query_text="t3", ancestors=frozenset({"B"}), active_non_safety=("B",)),
        )
        cold_ref = ForkKVCache(layers=kv_cold, token_ids=toks.copy(), segments=(segs[0],))

        # 1. Sequential excise(B) -> excise(A) preserves prefix segments & cleans A
        live = {"A": sc_A, "B": sc_B}
        def step_live(sfx, past, off):
            lg, _, nl = backend.forward_causal_step(sfx, past, off, l_star=2, sidecars=live, selected_skill_ids=tuple(sorted(live)))
            return lg, nl
        cllm = ContinualLLM.create_offline_demo(seed=42)
        cllm.register_kv_session("s1", ForkKVCache(layers=kv3, token_ids=toks.copy(), segments=segs), active_skills_by_pos=[(), (), (), (), ("B",), ("B",)], step_forward_fn=step_live)
        live.pop("B")
        cllm.unlearn_skill("B")
        live.pop("A")
        rec_a = cllm.unlearn_skill("A")
        self.assertEqual(rec_a.replayed_kv_sessions, 1)
        self.assertEqual(cllm.kv_sessions["s1"]["kv_cache"].sha256(), cold_ref.sha256())

        # 2. t0 precedence takes min(pos=5, seg=1) == 1
        def step_base(sfx, past, off):
            lg, _, nl = backend.forward_causal_step(sfx, past, off, l_star=2, sidecars={}, selected_skill_ids=())
            return lg, nl
        cllm2 = ContinualLLM.create_offline_demo(seed=42)
        cllm2.register_kv_session("s2", ForkKVCache(layers=kv3, token_ids=toks.copy(), segments=segs), active_skills_by_pos=[(), (), (), (), (), ("A",)], step_forward_fn=step_base)
        cllm2.unlearn_skill("A")
        self.assertEqual(cllm2.kv_sessions["s2"]["last_replayed_boundary"], 1)
        self.assertEqual(cllm2.kv_sessions["s2"]["kv_cache"].sha256(), cold_ref.sha256())

        # 3. Emitted tokens are autoregressively regenerated (never teacher-forced)
        p_ids = np.asarray([backend.tokenize("alpha_fn api_v2 tensor_op json_open json_close")], dtype=np.int64)
        za, _, kva = backend.forward_causal_step(p_ids, None, 0, l_star=2, sidecars={"A": sc_A}, selected_skill_ids=("A",))
        zb, _, kvb = backend.forward_causal_step(p_ids, None, 0, l_star=2, sidecars={}, selected_skill_ids=())
        tok_A, tok_BASE = int(np.argmax(za[0, -1])), int(np.argmax(zb[0, -1]))
        self.assertNotEqual(tok_A, tok_BASE)
        d_toks = np.concatenate([p_ids, np.asarray([[tok_A]], dtype=np.int64)], axis=1)
        c_toks = np.concatenate([p_ids, np.asarray([[tok_BASE]], dtype=np.int64)], axis=1)
        _, _, kv_d = backend.forward_causal_step(np.asarray([[tok_A]], dtype=np.int64), kva, p_ids.shape[1], l_star=2, sidecars={"A": sc_A}, selected_skill_ids=("A",))
        _, _, kv_c = backend.forward_causal_step(np.asarray([[tok_BASE]], dtype=np.int64), kvb, p_ids.shape[1], l_star=2, sidecars={}, selected_skill_ids=())
        cllm3 = ContinualLLM.create_offline_demo(seed=42)
        cllm3.register_kv_session("sg", ForkKVCache(layers=kv_d, token_ids=d_toks.copy()), active_skills_by_pos=[("A",)] * d_toks.shape[1], step_forward_fn=step_base, prompt_length=int(p_ids.shape[1]))
        cllm3.unlearn_skill("A")
        self.assertEqual(cllm3.kv_sessions["sg"]["kv_cache"].token_ids.tolist(), c_toks.tolist())
        self.assertEqual(cllm3.kv_sessions["sg"]["kv_cache"].sha256(), ForkKVCache(layers=kv_c, token_ids=c_toks.copy()).sha256())

        # 4. Lifecycle: graduate_from_revocable=True fails closed (no silent deletion), unlearn reconciles,
        #    learn_skill invalidates, post-unlearn register rejects
        cllm4 = ContinualLLM.create_offline_demo(seed=42)
        tr = [
            ("Review: fantastic battery life crisp screen", " Positive"),
            ("Review: wonderful audio quality smooth build", " Positive"),
            ("Review: terrible broken hinge loud fan", " Negative"),
            ("Review: awful dead pixel overheating unit", " Negative"),
        ]
        self.assertTrue(cllm4.learn_skill("sk_g", tr, tr, lane="content", tier=RevocabilityTier.TIME_LOCKED, unlock_cycle=0).admitted)
        cllm4.register_kv_session("s_g", ForkKVCache(layers=kv3, token_ids=toks.copy()), active_skills_by_pos=[("sk_g",)] * 6, step_forward_fn=step_base)
        _, cp = cllm4.consolidation_payload_digest(["sk_g"], graduate_from_revocable=True)
        ct = cllm4.root_credential.issue_consent_token("consolidate_to_class_w", cp)
        with self.assertRaises(NotImplementedError):
            cllm4.consolidate_to_class_w(["sk_g"], consent_token=ct, graduate_from_revocable=True)
        # Active skill MUST remain enrolled (never silently excised!)
        self.assertIn("sk_g", cllm4.heads)
        cllm4.unlearn_skill("sk_g")
        self.assertEqual(cllm4.kv_sessions["s_g"]["last_replayed_boundary"], 0)
        cllm4.learn_skill("sk_safe", tr, tr, lane="safety")
        self.assertEqual(len(cllm4.kv_sessions), 0)
        cllm4.unlearn_skill("sk_safe")
        with self.assertRaises(ValueError):
            cllm4.register_kv_session("zombie", ForkKVCache(layers=kv3, token_ids=toks.copy()), active_skills_by_pos=[("sk_safe",)] * 6)


if __name__ == "__main__":
    unittest.main()
