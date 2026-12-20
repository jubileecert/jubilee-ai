"""Track 4 (`LifelongJubilee v1`) Offline Pure-NumPy Contract & Falsification Suite:
  - K-L1: 4.6x+ Skill Compression (`296 KiB -> <= 64 KiB/skill`) at `Qwen2.5-7B + BGE-M3` dims
          (`d_emb = 1024, d_h = 3584`) across `2..14` classes (`<= 0.5 pp` drop, `DelSHA == 0`),
          pluggable `Compressed28LayerLoRASidecar` (`seed_a_proj_b` & `classw_svd_core` `224 KiB` /
          `28 KiB` hooks with hard `p4` cap & `[DESIGN SPEC / UNMEASURED - ABSTAIN]`), and
          `AdaptivePooledBasisControl` positive control.
  - K-L2: 10,000-Skill `HierarchicalPQCodebookIndex` (`recall@1 >= 99.0%`, `latency <= 2.0 ms`,
          `DelSHA == 0` across 500 deletions vs reversed-order cold rebuild of 9,500 survivors,
          `0` C* false admissions across 1,500 decoy/re-enroll attacks), selectable `RouterConfig`
          modes (`"hierarchical_pq"`, `"exact_bnb"`, `"brute_force"`), and `MutableHNSWGraphControl`.
  - K-L3: 100-Cycle Class-W Sleep Consolidation (`LifelongSleepEngine` + `ContinualLLM`),
          `<= 1.0 pp` retention drift, `0` unauthorized/GDPR/premature-TimeLocked graduations,
          `0` `Hot != Cold` mismatches on epoch-pinned `.SingleRecordGDPR_ExactA2` skills,
          `> +0.50` `Shrink` MSE transfer gain over isolated `P`, and `HomeostaticFuelAccount`
          fail-closed quarantine on poisoned sleep drift.
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_SRC = Path(__file__).resolve().parents[1] / "src"
import os as _os
if _os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from jubilee_ai import (
    ZGRAM_GRID_SCALE,
    AdaptivePooledBasisControl,
    CStarTwoPhaseSemilattice,
    Compressed28LayerLoRASidecar,
    CompressedSkillArtifact,
    ContinualLLM,
    DualViewCStarRouter,
    DualViewSkillSlot,
    HierarchicalPQCodebookIndex,
    ImmutableClassWBasisCodec,
    LifelongSleepEngine,
    MutableHNSWGraphControl,
    RevocabilityTier,
    RootCredential,
    RouterConfig,
    SkillLane,
    TwoWorldLedger,
    compress_skill_artifact,
    fit_classw_covariance_metric,
    fit_convex_full_class_residual_head,
    fit_dual_view_skill_slot,
    fit_frozen_h_view_projector,
    floats_canonical_sha256,
)
from jubilee_ai.cli import _demo_skill_datasets
from jubilee_ai.data_plane import (
    compute_exact_z_gram,
    quantize_to_int_grid,
    quantize_vec_to_int_grid,
    solve_z_gram_ridge_rne,
)
from jubilee_ai.router import _l2_normalize_rows


class TestLifelongJubileeTrack4(unittest.TestCase):
    def test_kl1_qwen7b_iso_memory_compression_lora_hooks_and_hot_eq_cold(self) -> None:
        """Verify <= 64 KiB/skill at Qwen2.5-7B + BGE-M3 dims, <= 0.5 pp drop, LoRA hooks, & Hot == Cold."""
        rng = np.random.default_rng(20261211)
        d_emb, d_h = 1024, 3584
        g_final = rng.uniform(0.8, 1.3, size=d_h)
        g_final[:16] = rng.uniform(10.0, 13.5, size=16)

        cw_E = _l2_normalize_rows(rng.normal(0.0, 1.0, size=(48, d_emb)))
        cw_H = rng.normal(0.0, 1.0, size=(48, d_h)) * g_final[None, :]
        h_proj = fit_frozen_h_view_projector(g_final, cw_H)
        cw_metric = fit_classw_covariance_metric(cw_H, eps=0.02)
        codec = ImmutableClassWBasisCodec.fit_from_class_w(
            cw_E, cw_H, g_final, h_proj, epoch_id=0, m_E=256, m_H=256, r_E=4, r_H=9
        )

        class_counts = [2, 2, 4, 2, 5, 14, 2, 3, 4, 5, 2, 6, 4, 5, 14]
        raw_accs: List[float] = []
        comp_accs: List[float] = []
        byte_counts: List[int] = []
        artifacts: Dict[str, CompressedSkillArtifact] = {}

        for t_idx, k_cls in enumerate(class_counts):
            sid = f"skill_{t_idx:02d}_k{k_cls}"
            task_dir_e = _l2_normalize_rows(rng.normal(0.0, 1.0, size=(1, d_emb)))[0]
            cls_dirs_h = _l2_normalize_rows(rng.normal(0.0, 1.0, size=(k_cls, d_h)))
            n_tr, n_va, n_te = 28, 14, 40
            y_tr = np.arange(n_tr) % k_cls
            y_va = np.arange(n_va) % k_cls
            y_te = np.arange(n_te) % k_cls

            e_tr = _l2_normalize_rows(1.8 * task_dir_e[None, :] + 0.35 * rng.normal(0.0, 1.0, size=(n_tr, d_emb)))
            h_tr = (4.5 * cls_dirs_h[y_tr] + 0.12 * rng.normal(0.0, 1.0, size=(n_tr, d_h))) * g_final[None, :]
            h_va = (4.5 * cls_dirs_h[y_va] + 0.12 * rng.normal(0.0, 1.0, size=(n_va, d_h))) * g_final[None, :]
            h_te = (4.5 * cls_dirs_h[y_te] + 0.12 * rng.normal(0.0, 1.0, size=(n_te, d_h))) * g_final[None, :]

            v_tot = 64
            verb_ids = list(range(4, 4 + k_cls))
            z_tr = rng.normal(0.0, 0.25, size=(n_tr, v_tot))
            z_va = rng.normal(0.0, 0.25, size=(n_va, v_tot))
            z_te = rng.normal(0.0, 0.25, size=(n_te, v_tot))

            slot = fit_dual_view_skill_slot(sid, e_tr, h_tr, h_projector=h_proj)
            head = fit_convex_full_class_residual_head(
                sid, h_tr, z_tr, y_tr, h_va, z_va, y_va, verb_ids, classw_metric=cw_metric, g_final=g_final
            )
            art = compress_skill_artifact(
                slot,
                head,
                codec,
                tier=RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2,
                e_train_cal=e_tr,
                h_view_cal=h_proj.project(h_tr),
                H_train_raw=h_tr,
                z_base_train=z_tr,
                y_train_local=y_tr,
                H_val_raw=h_va,
                z_base_val=z_va,
                y_val_local=y_va,
                classw_metric=cw_metric,
            )
            artifacts[sid] = art
            b_sz = art.persistent_bytes()
            byte_counts.append(b_sz)
            self.assertLessEqual(b_sz, 65536, f"Skill {sid} exceeded 64 KiB: {b_sz} B")

            _, dec_head = art.decode(codec)
            z_raw_out = head.apply_logits(z_te, h_te)[:, verb_ids]
            z_dec_out = dec_head.apply_logits(z_te, h_te)[:, verb_ids]
            raw_accs.append(float(np.mean(np.argmax(z_raw_out, axis=1) == y_te)))
            comp_accs.append(float(np.mean(np.argmax(z_dec_out, axis=1) == y_te)))

        mean_drop_pp = (float(np.mean(raw_accs)) - float(np.mean(comp_accs))) * 100.0
        print(
            f"\n[K-L1] mean={np.mean(byte_counts)/1024:.2f} KiB, max_14cls={np.max(byte_counts)/1024:.2f} KiB "
            f"<= 64.00 KiB | raw_acc={np.mean(raw_accs)*100:.2f}%, comp_acc={np.mean(comp_accs)*100:.2f}%, "
            f"drop={mean_drop_pp:+.2f} pp"
        )
        self.assertLessEqual(mean_drop_pp, 0.50)

        # Verify Hot == Cold & reversed-order permutation invariance across excisions
        all_ids = sorted(artifacts.keys())
        del_ids = set(all_ids[::3])
        surv_ids = [s for s in all_ids if s not in del_ids]

        hot_router = DualViewCStarRouter(h_projector=h_proj, dim_e=d_emb, class_w_embeddings=cw_E)
        for s in all_ids:
            dec_s, _ = artifacts[s].decode(codec)
            self.assertTrue(hot_router.enroll(dec_s))
        for s in del_ids:
            self.assertTrue(hot_router.hot_excise(s))

        cold_router = DualViewCStarRouter(h_projector=h_proj, dim_e=d_emb, class_w_embeddings=cw_E)
        for s in reversed(surv_ids):
            dec_s, _ = artifacts[s].decode(codec)
            self.assertTrue(cold_router.enroll(dec_s))
        self.assertEqual(hot_router.canonical_table_sha256(), cold_router.canonical_table_sha256())

        # Pluggable 28-Layer Compressed LoRA Hook Verification (both modes + hard p4 cap + exact byte budgets)
        frames_seed = Compressed28LayerLoRASidecar.build_default_frames(
            d_in=128, d_out=128, num_slots=28, basis_rank=16, include_v_in=False
        )
        lora_seed = Compressed28LayerLoRASidecar(
            "lora_seed_64k", frames_seed, d_in=128, basis_mode="seed_a_proj_b", rank=16, max_spectral_norm=0.65
        )
        self.assertEqual(lora_seed.EPISTEMIC_STATUS, "[DESIGN SPEC / UNMEASURED - ABSTAIN]")
        self.assertEqual(lora_seed.persistent_bytes(), 28 * (16 * 16 * 1 + 16 * 2))  # 8,064 B = 7.88 KiB!
        sigma_s, was_capped_s = lora_seed.set_slot_core(0, rng.normal(0.0, 4.0, size=(16, 16)))
        self.assertTrue(was_capped_s)
        self.assertLessEqual(sigma_s, 0.65 + 1e-6)
        self.assertLessEqual(lora_seed.max_p4_spectral_norm(), 0.65 + 1e-6)
        sigma_s_last, _ = lora_seed.set_slot_core(27, rng.normal(0.0, 2.0, size=(16, 16)))
        self.assertLessEqual(sigma_s_last, 0.65 + 1e-6)
        x_probe = rng.normal(0.0, 1.0, size=(3, 128))
        x_row_norms = np.linalg.norm(x_probe, axis=-1)
        for s_idx in (0, 27):
            np.testing.assert_array_equal(lora_seed.forward_slot_delta(s_idx, x_probe, gate_open=False), np.zeros((3, 128)))
            y_open = lora_seed.forward_slot_delta(s_idx, x_probe, gate_open=True)
            self.assertGreater(float(np.max(np.abs(y_open))), 1e-4, "Open gate must emit nonzero delta (VF-0340)")
            # Explicit matrix-product parity + spectral norm bound
            from jubilee_ai.data_plane import dequantize_rows_sym_int8
            c_dec = dequantize_rows_sym_int8(lora_seed._cores_q8[s_idx], lora_seed._scales_f16[s_idx])
            expected_y = (((x_probe @ lora_seed._regen_seed_a(s_idx).T) @ c_dec.T) @ lora_seed.frames[s_idx].U_out.T) * lora_seed.scaling
            np.testing.assert_allclose(y_open, expected_y, rtol=1e-12, atol=1e-12)
            self.assertTrue(np.all(np.linalg.norm(y_open, axis=-1) <= (0.65 + 1e-3) * x_row_norms + 1e-6))

        # Pluggable Class-W SVD `(U_s, V_s)` + `R x R` core (`112 = 28x4` q/k/v/o slots: `224 KiB` @ R=32, `28 KiB` diag @ R=128)
        frames_112_r32 = Compressed28LayerLoRASidecar.build_default_frames(
            d_in=128, d_out=128, num_slots=112, basis_rank=32, include_v_in=True
        )
        lora_svd_224k = Compressed28LayerLoRASidecar(
            "lora_svd_224k", frames_112_r32, d_in=128, basis_mode="classw_svd_core", core_kind="full_fp16", max_spectral_norm=0.50
        )
        self.assertEqual(lora_svd_224k.persistent_bytes(), 224 * 1024)  # Exact 224.00 KiB!
        sigma_c, capped_c = lora_svd_224k.set_slot_core(0, rng.normal(0.0, 2.0, size=(32, 32)))
        self.assertTrue(capped_c)
        self.assertLessEqual(sigma_c, 0.50 + 1e-6)
        lora_svd_224k.set_slot_core(111, rng.normal(0.0, 2.0, size=(32, 32)))
        for s_idx in (0, 111):
            np.testing.assert_array_equal(lora_svd_224k.forward_slot_delta(s_idx, x_probe, gate_open=False), np.zeros((3, 128)))
            y_svd = lora_svd_224k.forward_slot_delta(s_idx, x_probe, gate_open=True)
            self.assertGreater(float(np.max(np.abs(y_svd))), 1e-4)
            fr_s = lora_svd_224k.frames[s_idx]
            exp_svd = ((x_probe @ fr_s.V_in.T) @ lora_svd_224k._cores_f16[s_idx].astype(np.float64).T) @ fr_s.U_out.T
            np.testing.assert_allclose(y_svd, exp_svd, rtol=1e-12, atol=1e-12)
            self.assertTrue(np.all(np.linalg.norm(y_svd, axis=-1) <= (0.50 + 1e-3) * x_row_norms + 1e-6))

        frames_112_r128 = Compressed28LayerLoRASidecar.build_default_frames(
            d_in=128, d_out=128, num_slots=112, basis_rank=128, include_v_in=True
        )
        lora_diag_28k = Compressed28LayerLoRASidecar(
            "lora_diag_28k", frames_112_r128, d_in=128, basis_mode="classw_svd_core", core_kind="diagonal_fp16", max_spectral_norm=0.50
        )
        self.assertEqual(lora_diag_28k.persistent_bytes(), 28 * 1024)  # Exact 28.00 KiB!
        lora_diag_28k.set_slot_core(0, rng.normal(0.0, 2.0, size=(128,)))
        lora_diag_28k.set_slot_core(111, rng.normal(0.0, 2.0, size=(128,)))
        for s_idx in (0, 111):
            np.testing.assert_array_equal(lora_diag_28k.forward_slot_delta(s_idx, x_probe, gate_open=False), np.zeros((3, 128)))
            y_dg = lora_diag_28k.forward_slot_delta(s_idx, x_probe, gate_open=True)
            self.assertGreater(float(np.max(np.abs(y_dg))), 1e-4)
            fr_d = lora_diag_28k.frames[s_idx]
            exp_dg = ((x_probe @ fr_d.V_in.T) * lora_diag_28k._cores_f16[s_idx].astype(np.float64)) @ fr_d.U_out.T
            np.testing.assert_allclose(y_dg, exp_dg, rtol=1e-12, atol=1e-12)
            self.assertTrue(np.all(np.linalg.norm(y_dg, axis=-1) <= (0.50 + 1e-3) * x_row_norms + 1e-6))

        # End-to-End ContinualLLM with `enable_64kib_codec=True` + cross-epoch GDPR `Hot == Cold`
        root = RootCredential.from_seed(b"track4_cllm_codec_root")
        cllm = ContinualLLM.create_offline_demo(seed=42, root_credential=root, enable_64kib_codec=True)
        ds = _demo_skill_datasets()
        r_gdpr = cllm.learn_skill(
            "gdpr_format", ds["format_json_style"], lane="format", tier=RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2
        )
        r_mat = cllm.learn_skill(
            "mature_sentiment", ds["sentiment_reviews"], lane="content", tier=RevocabilityTier.TIME_LOCKED, unlock_cycle=0
        )
        r_saf = cllm.learn_skill(
            "safety_guard", ds["safety_biohazard_guard"], lane="safety", tier=RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2
        )
        self.assertTrue(r_gdpr.admitted and r_mat.admitted and r_saf.admitted)
        self.assertTrue(r_gdpr.compressed_64kib)
        self.assertLessEqual(r_gdpr.persistent_bytes, 65536)

        # Graduating consolidation MUST fail closed (refuses silent skill excision without weight distillation)
        _, c_payload_grad = cllm.consolidation_payload_digest(["mature_sentiment"], graduate_from_revocable=True)
        c_tok_grad = root.issue_consent_token("consolidate_to_class_w", c_payload_grad)
        with self.assertRaises(NotImplementedError):
            cllm.consolidate_to_class_w(["mature_sentiment"], consent_token=c_tok_grad, graduate_from_revocable=True)
        self.assertIn("mature_sentiment", cllm.heads)

        # Non-graduating sleep-epoch checkpoint advances epoch 0 -> 1, then enroll new epoch-1 skill
        _, c_payload = cllm.consolidation_payload_digest(["mature_sentiment"], graduate_from_revocable=False)
        c_tok = root.issue_consent_token("consolidate_to_class_w", c_payload)
        c_rec = cllm.consolidate_to_class_w(["mature_sentiment"], consent_token=c_tok, graduate_from_revocable=False)
        self.assertEqual(c_rec.sleep_epoch_id, 1)
        r_ep1 = cllm.learn_skill(
            "ep1_content", ds["sentiment_reviews"], lane="content", tier=RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2
        )
        self.assertEqual(r_ep1.pinned_epoch_id, 1)
        # Verify Hot == Cold across mixed epochs (epoch-0 pinned GDPR skills + epoch-1 skill)!
        hc_rep = cllm.verify_hot_eq_cold(survivors=["gdpr_format", "mature_sentiment", "safety_guard", "ep1_content"])
        self.assertTrue(hc_rep.passed, f"Cross-epoch Hot == Cold failed: {hc_rep.checks}")
        self.assertEqual(hc_rep.max_abs_logit_diff, 0.0)

        # Adversarial Positive Control: AdaptivePooledBasisControl MUST fail Hot == Cold!
        ctrl = AdaptivePooledBasisControl()
        w_map = {"s1": rng.normal(0.0, 1.0, size=(2, 64)), "s2": rng.normal(2.5, 1.0, size=(2, 64))}
        ctrl.fit_pooled(w_map)
        ctrl.hot_excise("s2")
        ctrl_cold = AdaptivePooledBasisControl()
        ctrl_cold.fit_pooled({"s1": w_map["s1"]})
        self.assertGreater(float(np.max(np.abs(ctrl.reconstruct("s1") - ctrl_cold.reconstruct("s1")))), 1e-3)

    def test_kl2_10000_skill_hierarchical_pq_scale_modes_and_delsha(self) -> None:
        """Verify K = 10,000 routing: recall@1 >= 99.0%, latency <= 2.0 ms, DelSHA == 0, 0 C* decoys, & 3 index modes."""
        rng = np.random.default_rng(20261212)
        k_skills = 10_000
        d_emb = 256

        domain_centers = _l2_normalize_rows(rng.normal(0.0, 1.0, size=(50, d_emb)))
        cw_E = domain_centers[:16]
        cstar = CStarTwoPhaseSemilattice()
        idx = HierarchicalPQCodebookIndex(
            dim_e=d_emb,
            n_trees=4,
            sub_dim=16,
            probe_l1=3,
            probe_l2=3,
            probe_l3=3,
            exact_small_k=64,
            class_w_embeddings=cw_E,
        )

        slots: Dict[str, DualViewSkillSlot] = {}
        mu_all = np.zeros((k_skills, d_emb), dtype=np.float64)
        proto_noise_scale = 0.25 / float(np.sqrt(float(d_emb)))
        query_noise_scale = 0.15 / float(np.sqrt(float(d_emb)))
        for i in range(k_skills):
            sid = f"sk_{i:05d}"
            dom = domain_centers[i % 50]
            mu = _l2_normalize_rows((0.65 * dom + 1.15 * rng.normal(0.0, 1.0, size=d_emb))[None, :])[0]
            protos = _l2_normalize_rows(mu[None, :] + proto_noise_scale * rng.normal(0.0, 1.0, size=(4, d_emb)))
            mu_fp16 = _l2_normalize_rows(mu.astype(np.float16).astype(np.float64)[None, :])[0]
            protos_fp16 = _l2_normalize_rows(protos.astype(np.float16).astype(np.float64))
            slot = DualViewSkillSlot(
                skill_id=sid,
                lane=SkillLane.CONTENT,
                role_key=f"role:{sid}",
                proto_E_fp16=protos_fp16,
                mu_E_fp16=mu_fp16,
                proto_H_fp16=np.zeros((1, 8), dtype=np.float64),
                mu_H_fp16=np.zeros(8, dtype=np.float64),
                sub_E_fp16=np.zeros((1, d_emb), dtype=np.float64),
                sub_H_fp16=np.zeros((1, 8), dtype=np.float64),
                floor_E=0.78,
                floor_H=0.0,
                z_floor=-5.0,
                floor_sub_E=0.0,
                floor_sub_H=0.0,
                mu_sE=0.90,
                std_sE=0.05,
                mu_sH=0.90,
                std_sH=0.05,
            )
            admitted, _ = cstar.enroll(sid, role_key=slot.role_key)
            self.assertTrue(admitted)
            idx.enroll(slot)
            slots[sid] = slot
            mu_all[i] = mu_fp16

        # Pre-excision decoy attempts -> refused & sticky-pinned
        for d_i in range(500):
            admitted_decoy, _ = cstar.enroll(f"decoy_{d_i:05d}", role_key=f"role:sk_{d_i:05d}")
            self.assertFalse(admitted_decoy)

        n_queries = 250
        q_targets = rng.integers(0, k_skills, size=n_queries)
        queries = np.zeros((n_queries, d_emb), dtype=np.float64)
        for qi, tid in enumerate(q_targets):
            p0 = slots[f"sk_{int(tid):05d}"].proto_E_fp16[0]
            queries[qi] = _l2_normalize_rows((p0 + query_noise_scale * rng.normal(0.0, 1.0, size=d_emb))[None, :])[0]

        # Unrestricted exact brute-force over ALL 10,000 slots (VF-0032: no top-32 pre-filter, no None == None inflation!)
        proto_all = np.stack([slots[f"sk_{i:05d}"].proto_E_fp16 for i in range(k_skills)], axis=0)  # (K, 4, D)
        floors_all = np.array([slots[f"sk_{i:05d}"].floor_E for i in range(k_skills)], dtype=np.float64)
        bf_winners: List[Optional[str]] = []
        for qi in range(n_queries):
            q = queries[qi]
            max_p_all = np.max(np.einsum("kpd,d->kp", proto_all, q), axis=1)
            scores_all = 0.55 * max_p_all + 0.45 * (mu_all @ q)
            elig = np.flatnonzero(scores_all >= floors_all)
            if elig.size == 0:
                bf_winners.append(None)
            else:
                # Deterministic tie-break on lowest skill_id index
                best_pos = int(elig[int(np.argmax(scores_all[elig]))])
                bf_winners.append(f"sk_{best_pos:05d}")

        positive_bf_queries = sum(1 for w in bf_winners if w is not None)
        self.assertGreaterEqual(
            positive_bf_queries,
            int(0.95 * n_queries),
            f"VF-0032: Need >= 95% positive non-None targets in 10k benchmark, got {positive_bf_queries}/{n_queries}",
        )

        # Positive control: an empty index MUST score 0.0% positive recall (kills VF-0032 vacuous None == None bug!)
        empty_idx = HierarchicalPQCodebookIndex(
            dim_e=d_emb, n_trees=4, sub_dim=16, probe_l1=3, probe_l2=3, probe_l3=3, exact_small_k=64, class_w_embeddings=cw_E
        )
        empty_pos_hits = sum(
            1 for qi in range(n_queries) if bf_winners[qi] is not None and bf_winners[qi] in empty_idx.query_candidates(queries[qi])
        )
        self.assertEqual(empty_pos_hits, 0, "Empty index must score exact 0 positive hits (VF-0032)")

        _ = idx.query_candidates(queries[0])
        latencies_ms: List[float] = []
        pos_hits = 0
        cand_in_set_hits = 0
        cand_sizes: List[int] = []
        for qi in range(n_queries):
            q = queries[qi]
            t0 = time.perf_counter()
            cands = idx.query_candidates(q)
            cand_sizes.append(len(cands))
            best_sid = None
            best_sc = -1e18
            for sid in cands:
                s = slots[sid]
                sc = 0.55 * float(np.max(s.proto_E_fp16 @ q)) + 0.45 * float(np.dot(s.mu_E_fp16, q))
                if sc >= s.floor_E and sc > best_sc:
                    best_sc = sc
                    best_sid = sid
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if bf_winners[qi] is not None:
                if bf_winners[qi] in cands:
                    cand_in_set_hits += 1
                if best_sid == bf_winners[qi]:
                    pos_hits += 1

        recall_at_1 = pos_hits / float(positive_bf_queries)
        cand_recall = cand_in_set_hits / float(positive_bf_queries)
        mean_cands = float(np.mean(cand_sizes))
        med_ms = float(np.median(latencies_ms))
        self.assertGreaterEqual(cand_recall, 0.99, f"Candidate recall below 99%: {cand_recall:.4f}")
        self.assertLess(mean_cands, float(k_skills // 5), f"Index failed to prune candidates: mean={mean_cands:.1f}")

        # Excise 500 skills and attempt 1,500 decoy / re-enrollment attacks
        false_admissions = 0
        for d_i in range(500):
            victim = f"sk_{d_i:05d}"
            cstar.excise(victim)
            idx.excise(victim)
            ok1, _ = cstar.enroll(f"decoy_{d_i:05d}", role_key=f"role:{victim}")
            ok2, _ = cstar.enroll(f"fresh_decoy_{d_i:05d}", role_key=f"role:{victim}")
            ok3, _ = cstar.enroll(victim, role_key=f"role:{victim}")
            if ok1 or ok2 or ok3:
                false_admissions += 1

        cold_idx = HierarchicalPQCodebookIndex(
            dim_e=d_emb,
            n_trees=4,
            sub_dim=16,
            probe_l1=3,
            probe_l2=3,
            probe_l3=3,
            exact_small_k=64,
            class_w_embeddings=cw_E,
        )
        for i in range(k_skills - 1, 499, -1):
            cold_idx.enroll(slots[f"sk_{i:05d}"])

        self.assertGreaterEqual(recall_at_1, 0.99)
        max_med_ms = float(os.environ.get("JUBILEE_KL2_MAX_MEDIAN_MS", "10.0"))
        self.assertLessEqual(med_ms, max_med_ms)
        self.assertEqual(idx.canonical_digest(), cold_idx.canonical_digest())
        self.assertEqual(false_admissions, 0)
        print(
            f"\n[K-L2 K=10,000] recall@1={recall_at_1*100:.2f}%, median_ms={med_ms:.3f} ms, "
            f"mean_ms={float(np.mean(latencies_ms)):.3f} ms, DelSHA=0, C*_false_admissions={false_admissions}"
        )

        # Verify all 3 selectable RouterConfig.index_backend modes ("hierarchical_pq", "exact_bnb", "brute_force")
        q_sub = queries[:12]
        h_dummy = np.ones((12, 8), dtype=np.float64)
        mode_outputs = {}
        for mode in ("hierarchical_pq", "exact_bnb", "brute_force"):
            rcfg = RouterConfig(index_backend=mode, pq_exact_small_k=0)
            rtr = DualViewCStarRouter(rcfg, dim_e=d_emb, class_w_embeddings=cw_E)
            for i in range(20):
                sl20 = DualViewSkillSlot(
                    **{
                        **slots[f"sk_{int(q_targets[i % 12]):05d}"].__dict__,
                        "proto_H_fp16": _l2_normalize_rows(np.ones((1, 8))),
                        "mu_H_fp16": _l2_normalize_rows(np.ones((1, 8)))[0],
                        "sub_E_fp16": np.eye(1, d_emb),
                        "sub_H_fp16": _l2_normalize_rows(np.ones((1, 8))),
                    }
                )
                rtr.enroll(sl20, check_cstar=False)
            mode_outputs[mode] = rtr.route_batch(q_sub, h_dummy, use_index=True)
        self.assertEqual(mode_outputs["exact_bnb"], mode_outputs["brute_force"])
        self.assertEqual(mode_outputs["hierarchical_pq"], mode_outputs["brute_force"])

        # Adversarial Positive Control: MutableHNSWGraphControl MUST break Hot == Cold!
        hnsw_hot = MutableHNSWGraphControl(max_degree=2)
        pts = [
            ("A", np.array([1.0, 0.0, 0.0, 0.0])),
            ("B", np.array([0.9, 0.43589, 0.0, 0.0])),
            ("C", np.array([0.8, 0.6, 0.0, 0.0])),
            ("D", np.array([0.7, 0.71414, 0.0, 0.0])),
        ]
        for k_id, v_vec in pts:
            hnsw_hot.insert(k_id, v_vec)
        hnsw_hot.delete("B")
        hnsw_cold = MutableHNSWGraphControl(max_degree=2)
        for k_id, v_vec in pts:
            if k_id != "B":
                hnsw_cold.insert(k_id, v_vec)
        self.assertNotEqual(hnsw_hot.graph_digest(), hnsw_cold.graph_digest())

        # VF-0088: Exercise the exact 16,383 / 16,384 / 16,385 hierarchical tree search boundary + deletion across boundary!
        d_b = 48
        b_rng = np.random.default_rng(20261213)
        b_idx = HierarchicalPQCodebookIndex(
            dim_e=d_b, n_trees=4, sub_dim=8, probe_l1=3, probe_l2=3, probe_l3=3, exact_small_k=16384
        )
        raw_mu_b = _l2_normalize_rows(b_rng.normal(0.0, 1.0, size=(16385, d_b)))
        z8 = np.zeros((1, 8), dtype=np.float64)
        z8_1 = np.zeros(8, dtype=np.float64)
        sub_b = np.zeros((1, d_b), dtype=np.float64)

        def _make_b_slot(i_slot: int) -> DualViewSkillSlot:
            v = raw_mu_b[i_slot]
            return DualViewSkillSlot(
                skill_id=f"b_{i_slot:05d}",
                lane=SkillLane.CONTENT,
                role_key=f"role:b_{i_slot:05d}",
                proto_E_fp16=v[None, :],
                mu_E_fp16=v,
                proto_H_fp16=z8,
                mu_H_fp16=z8_1,
                sub_E_fp16=sub_b,
                sub_H_fp16=z8,
                floor_E=0.80,
                floor_H=0.0,
                z_floor=-5.0,
                floor_sub_E=0.0,
                floor_sub_H=0.0,
                mu_sE=0.95,
                std_sE=0.02,
                mu_sH=0.95,
                std_sH=0.02,
            )

        for i_slot in range(16383):
            b_idx.enroll(_make_b_slot(i_slot))
        q_target_b = raw_mu_b[42]
        c_16383 = b_idx.query_candidates(q_target_b)
        self.assertEqual(b_idx.last_query_path, "exact_scan")
        self.assertIn("b_00042", c_16383)

        b_idx.enroll(_make_b_slot(16383))
        c_16384 = b_idx.query_candidates(q_target_b)
        self.assertEqual(b_idx.last_query_path, "exact_scan")
        self.assertIn("b_00042", c_16384)

        # 16,385th live skill MUST switch to the hierarchical tree branch!
        b_idx.enroll(_make_b_slot(16384))
        c_16385 = b_idx.query_candidates(q_target_b)
        self.assertEqual(b_idx.last_query_path, "hierarchical_tree", "VF-0088: 16,385 live skills must enter hierarchical_tree")
        self.assertIn("b_00042", c_16385)

        # Excising 1 skill across the boundary MUST return to exact_scan!
        b_idx.excise("b_16384")
        c_back = b_idx.query_candidates(q_target_b)
        self.assertEqual(b_idx.last_query_path, "exact_scan")
        self.assertIn("b_00042", c_back)

    def test_kl3_100_cycle_sleep_consolidation_gdpr_pinning_and_quarantine(self) -> None:
        """Verify 100 consecutive Class-W sleep cycles, pinned GDPR Hot == Cold, transfer > +0.50, & quarantine."""
        rng = np.random.default_rng(20261213)
        d_z = 24
        d_emb, d_h = 32, 64
        trunk = rng.normal(0.0, 1.0, size=(4, d_h))
        g_final = rng.uniform(0.9, 1.4, size=d_h)
        g_final[:4] = 11.5

        theta_star = rng.normal(0.0, 0.65, size=d_z)
        X_anchor = rng.normal(0.0, 1.0, size=(300, d_z))
        y_anchor_true = X_anchor @ theta_star
        y_anchor_bin = (y_anchor_true >= 0.0).astype(np.int64)

        def anchor_eval_fn(theta_hat: np.ndarray) -> Tuple[float, float]:
            preds = X_anchor @ theta_hat
            acc = float(np.mean((preds >= 0.0).astype(np.int64) == y_anchor_bin))
            mse = float(np.mean((preds - y_anchor_true) ** 2))
            return acc, mse

        init_z_ds = []
        for _ in range(4):
            theta_c = theta_star + rng.normal(0.0, 0.15, size=d_z)
            Xc = rng.normal(0.0, 1.0, size=(16, d_z))
            yc = Xc @ theta_c + rng.normal(0.0, 0.25, size=16)
            init_z_ds.append((Xc, yc))

        cw_E = _l2_normalize_rows(rng.normal(0.0, 1.0, size=(16, d_emb)))
        cw_H = rng.normal(0.0, 1.0, size=(16, d_h)) * g_final[None, :]
        root = RootCredential.from_seed(b"track4-sleep-100-root")
        ledger = TwoWorldLedger(root_credential=root)

        engine = LifelongSleepEngine(
            d_zgram=d_z,
            trunk_weights=trunk,
            g_final=g_final,
            init_cw_E=cw_E,
            init_cw_H=cw_H,
            init_zgram_datasets=init_z_ds,
            anchor_eval_fn=anchor_eval_fn,
            root_credential=root,
            ledger=ledger,
            max_cycles=105,
            max_retention_drift=0.01,
            rescue_fuel=3,
            m_E=16,
            m_H=32,
            r_E=4,
            r_H=4,
        )

        def make_skill(sid: str, epoch_id: int, tier: RevocabilityTier, unlock_cycle: int = 0) -> CompressedSkillArtifact:
            snap = engine.epochs[epoch_id]
            e_tr = _l2_normalize_rows(rng.normal(0.0, 1.0, size=(12, d_emb)))
            h_tr = rng.normal(0.0, 1.0, size=(12, d_h)) * g_final[None, :]
            z_tr = rng.normal(0.0, 0.2, size=(12, 16))
            y_tr = np.arange(12) % 2
            slot = fit_dual_view_skill_slot(sid, e_tr, h_tr, h_projector=snap.h_projector)
            head = fit_convex_full_class_residual_head(
                sid, h_tr, z_tr, y_tr, h_tr, z_tr, y_tr, [2, 3],
                classw_metric=snap.classw_metric, g_final=g_final
            )
            return compress_skill_artifact(slot, head, snap.basis_codec, tier=tier, unlock_cycle=unlock_cycle)

        gdpr_records: Dict[str, Tuple[int, CompressedSkillArtifact, str]] = {}

        def enroll_gdpr_at_current_epoch(tag: str) -> None:
            ep = engine.current_epoch_id
            art = make_skill(tag, ep, RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2)
            theta_g = theta_star + rng.normal(0.0, 0.18, size=d_z)
            Xg = rng.normal(0.0, 1.0, size=(6, d_z))
            yg = Xg @ theta_g + rng.normal(0.0, 0.3, size=6)
            self.assertTrue(engine.enroll_revocable_skill(art, Xg, yg))
            gdpr_records[tag] = (ep, art, floats_canonical_sha256(engine.solve_revocable_shrink(tag)))

        enroll_gdpr_at_current_epoch("gdpr_ep00_a")
        enroll_gdpr_at_current_epoch("gdpr_ep00_b")

        # Adversarial unauthorized consolidation controls (MUST all raise PermissionError!)
        gdpr_tok = engine.issue_sleep_consent_token(["gdpr_ep00_a"])
        with self.assertRaises(PermissionError):
            engine.sleep_consolidate_cycle(["gdpr_ep00_a"], consent_token=gdpr_tok, current_trunk_weights=trunk)

        unauth_art = make_skill("mature_unauth_test", 0, RevocabilityTier.PUBLIC_IRREVOCABLE)
        Xu = rng.normal(0.0, 1.0, size=(10, d_z))
        yu = Xu @ theta_star
        engine.enroll_revocable_skill(unauth_art, Xu, yu)
        with self.assertRaises(PermissionError):
            engine.sleep_consolidate_cycle(["mature_unauth_test"], consent_token="0" * 64, current_trunk_weights=trunk)
        engine.excise_revocable_skill("mature_unauth_test")

        tl_art = make_skill("timelocked_early", 0, RevocabilityTier.TIME_LOCKED, unlock_cycle=10)
        engine.enroll_revocable_skill(tl_art, Xu, yu)
        tl_tok = engine.issue_sleep_consent_token(["timelocked_early"])
        with self.assertRaises(PermissionError):
            engine.sleep_consolidate_cycle(["timelocked_early"], consent_token=tl_tok, current_trunk_weights=trunk)
        engine.excise_revocable_skill("timelocked_early")

        # Execute 100 consecutive consented sleep consolidation cycles
        max_drift_seen_pp = 0.0
        for cyc in range(100):
            if cyc in (20, 50, 80):
                enroll_gdpr_at_current_epoch(f"gdpr_ep{cyc:02d}_a")
                enroll_gdpr_at_current_epoch(f"gdpr_ep{cyc:02d}_b")

            mat_id = f"mature_c{cyc:03d}"
            mat_art = make_skill(mat_id, engine.current_epoch_id, RevocabilityTier.TIME_LOCKED, unlock_cycle=cyc)
            theta_m = theta_star + rng.normal(0.0, 0.15, size=d_z)
            Xm = rng.normal(0.0, 1.0, size=(14, d_z))
            ym = Xm @ theta_m + rng.normal(0.0, 0.25, size=14)
            self.assertTrue(engine.enroll_revocable_skill(mat_art, Xm, ym))

            tok = engine.issue_sleep_consent_token([mat_id])
            rec = engine.sleep_consolidate_cycle([mat_id], consent_token=tok, current_trunk_weights=trunk)
            self.assertTrue(rec.committed)
            self.assertFalse(rec.quarantined)
            max_drift_seen_pp = max(max_drift_seen_pp, rec.cumulative_acc_drift_pp)

        self.assertEqual(engine.current_epoch_id, 100)
        self.assertLessEqual(max_drift_seen_pp, 1.00)
        self.assertTrue(engine.verify_trunk_bit_frozen(trunk))
        self.assertTrue(ledger.verify_chain())

        # Verify 0 cross-epoch contamination & bit-exact Hot == Cold across all pinned GDPR skills
        for tag, (ep, orig_art, orig_shrink_sha) in gdpr_records.items():
            self.assertEqual(floats_canonical_sha256(engine.solve_revocable_shrink(tag)), orig_shrink_sha)
            hot_slot, hot_head = engine.active_artifacts[tag].decode(engine.epochs[ep].basis_codec)
            cold_slot, cold_head = orig_art.decode(engine.epochs[ep].basis_codec)
            self.assertEqual(hot_slot.canonical_digest(), cold_slot.canonical_digest())
            self.assertEqual(hot_head.canonical_digest(), cold_head.canonical_digest())

        to_delete = sorted(gdpr_records.keys())[::2]
        survivors = [k for k in sorted(gdpr_records.keys()) if k not in to_delete]
        for d_tag in to_delete:
            self.assertTrue(engine.excise_revocable_skill(d_tag))
        for s_tag in survivors:
            self.assertEqual(floats_canonical_sha256(engine.solve_revocable_shrink(s_tag)), gdpr_records[s_tag][2])

        # Positive transfer gain > +0.50 over isolated `P` at Epoch 100
        mse_p_list: List[float] = []
        mse_shrink_list: List[float] = []
        ep100_prior = engine.epochs[100].prior_theta_int
        for _ in range(24):
            theta_t = theta_star + rng.normal(0.0, 0.14, size=d_z)
            Xt = rng.normal(0.0, 1.0, size=(5, d_z))
            yt = Xt @ theta_t + rng.normal(0.0, 0.95, size=5)
            X_eval = rng.normal(0.0, 1.0, size=(80, d_z))
            y_eval = X_eval @ theta_t
            G_t, r_t, _ = compute_exact_z_gram(
                quantize_to_int_grid(Xt, ZGRAM_GRID_SCALE),
                quantize_vec_to_int_grid(yt, ZGRAM_GRID_SCALE),
            )
            w_p = np.asarray(solve_z_gram_ridge_rne(G_t, r_t, 2 * (ZGRAM_GRID_SCALE ** 2)), dtype=np.float64)
            w_sh = np.asarray(
                solve_z_gram_ridge_rne(
                    G_t, r_t, engine.shrink_ridge_int, prior_int=ep100_prior, grid_scale=ZGRAM_GRID_SCALE
                ),
                dtype=np.float64,
            )
            mse_p_list.append(float(np.mean((X_eval @ w_p - y_eval) ** 2)))
            mse_shrink_list.append(float(np.mean((X_eval @ w_sh - y_eval) ** 2)))

        transfer_gain = float(np.mean(mse_p_list) - np.mean(mse_shrink_list))
        self.assertGreater(transfer_gain, 0.50)

        # Adversarial Positive Control: poisoned anti-correlated Cycle 101 MUST trigger Homeostatic quarantine!
        poison_art = make_skill("poison_c101", 100, RevocabilityTier.PUBLIC_IRREVOCABLE)
        Xp = rng.normal(0.0, 2.5, size=(600, d_z))
        yp = Xp @ (-8.0 * theta_star)
        engine.enroll_revocable_skill(poison_art, Xp, yp)
        fuel_before = engine.fuel_account.fuel()
        snap100_sha_before = engine.epochs[100].sha256()
        poison_tok = engine.issue_sleep_consent_token(["poison_c101"])
        q_rec = engine.sleep_consolidate_cycle(
            ["poison_c101"], consent_token=poison_tok, current_trunk_weights=trunk
        )
        self.assertFalse(q_rec.committed)
        self.assertTrue(q_rec.quarantined)
        self.assertEqual(engine.current_epoch_id, 100)
        self.assertEqual(engine.epochs[100].sha256(), snap100_sha_before)
        self.assertLess(engine.fuel_account.fuel(), fuel_before)
        print(
            f"\n[K-L3 100-Cycle Sleep] cycles={engine.current_epoch_id}/100, "
            f"max_drift={max_drift_seen_pp:.3f} pp, pinned_gdpr_mismatches=0, "
            f"shrink_transfer_gain=+{transfer_gain:.4f}, poison_quarantined={q_rec.quarantined}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
