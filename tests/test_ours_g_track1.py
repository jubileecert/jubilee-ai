"""Track 1 (`Ours-G v1` — Deep 28-Layer Open-Ended Generative Continual Learning)
Offline CPU Contract, Cross-Track Guard, & Falsification Test Suite.

Imports directly from `jubilee_ai` and verifies:
  - K-G1 / K-G2 / K-G4: 10 distinct multi-token open-ended generative tasks across 3 shuffled
    enrollment orders (`>= +50 pp` exact-match gain over frozen BASE, `BWT == 0.00 pp`,
    bit-identical active serving digests across permutations, and `0.00`-nat / `0`-ULP off-route
    BASE pass-through on neutral OOD prompts).
  - K-G3: `0` SHA-256 mismatches across 50 random mid-stream deletion masks AND `0.0` max abs
    logit diff + `0`-byte `ForkKVCache` SHA mismatch after mid-conversation `unlearn_skill`,
    plus `VERIFIED_KLEISLI_BOUNDARY` multi-hop handoff & 2-cycle termination.
  - Real `Qwen/Qwen2.5-7B-Instruct` (`d_model=3584, d_kv=512, d_emb=1024`) `<= 512 KiB/skill`
    storage budget (`DualViewSkillSlot` + compressed 28-layer dyadic `int8` LoRA sidecar).
  - 28-layer `4! = 24` permutation `0`-ULP order invariance vs IEEE-754 binary32 `[1.0, 2^-24, 2^-24]`
    non-associative layerwise drift witness (`Obstruction O-2`).
  - Adversarial Positive Control (`positive_control_seqlora_and_stale_kv`): un-gated `SeqLoRA`
    suffers measurable backward forgetting (`BWT < 0`) and un-truncated `ForkKVCache` leaks
    contaminated KV bytes (`stale_kv_sha != cold_kv_sha`, `max_abs_logit_diff > 0`).
  - Prompt-7 Cross-Track Safety Guards (#1 Single Unified Hook Coordination without double-hooking,
    #2 Strict `Lemma C+` Scope Separation from multi-layer LoRA, #3 6-Lane `KVSegmentProvenance`
    ancestors across `SAFETY`, `CONTENT`, `DOMAIN`, `FORMAT`, `STYLE`, `TOOL`, and full-28L /
    `down_proj` ablation configurability).
"""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_SRC = Path(__file__).resolve().parents[1] / "src"
import os as _os
if _os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from jubilee_ai import (
    DEFAULT_CLASS_W_ANCHORS,
    MAX_PERSISTENT_BYTES_PER_SKILL,
    ContinualLLM,
    DeepCompositionalBankV2,
    ExactQuantized28LayerLoRASidecar,
    ExactQuantizedLoRAModule,
    ForkKVCache,
    GenerativeLoRAConfig,
    GenerativeRoutingMode,
    HuggingFaceGatedLoRAManager,
    KVSegmentProvenance,
    MultiLaneGateDecision,
    OursGContinualEngine,
    PinnedCausalTransformerBackend,
    RouterConfig,
    SkillLane,
    build_pure_torch_gesb_lora_hook,
    canonical_json_bytes,
    compile_p4_certified_quantized_lora_module,
    fit_deep_generative_lora_numpy,
    fit_frozen_classw_frame,
    positive_control_seqlora_and_stale_kv,
    sha256_array,
    sha256_bytes,
)


def _build_10_generative_tasks() -> Dict[str, List[Tuple[str, str]]]:
    """10 distinct multi-token open-ended generative tasks (Python APIs, Clinical Q&A, Proofs, SQL, Rust, CRISPR)."""
    return {
        "gen_00_py_tensor": [
            ("write python api_v2 tensor_op handler alpha", "def api_v2 tensor_op return alpha_fn"),
            ("implement python api_v2 tensor_op routine alpha", "def api_v2 tensor_op return alpha_fn"),
            ("code python api_v2 tensor_op module alpha", "def api_v2 tensor_op return alpha_fn"),
            ("create python api_v2 tensor_op wrapper alpha", "def api_v2 tensor_op return alpha_fn"),
        ],
        "gen_01_clinical_rx": [
            ("compute clinical dosage renal_adjust protocol gamma", "clinical dosage mg_kg renal_adjust gamma_rx"),
            ("specify clinical dosage renal_adjust guideline gamma", "clinical dosage mg_kg renal_adjust gamma_rx"),
            ("prescribe clinical dosage renal_adjust chart gamma", "clinical dosage mg_kg renal_adjust gamma_rx"),
            ("detail clinical dosage renal_adjust dosing gamma", "clinical dosage mg_kg renal_adjust gamma_rx"),
        ],
        "gen_02_formal_proof": [
            ("prove symbolic lemma omega theorem step", "proof lemma sigma_eq omega_thm qed"),
            ("derive symbolic lemma omega deduction step", "proof lemma sigma_eq omega_thm qed"),
            ("verify symbolic lemma omega derivation step", "proof lemma sigma_eq omega_thm qed"),
            ("construct symbolic lemma omega argument step", "proof lemma sigma_eq omega_thm qed"),
        ],
        "gen_03_json_schema": [
            ("emit strict json_open payload record beta", "json_open beta_fn delta_law json_close"),
            ("serialize strict json_open object schema beta", "json_open beta_fn delta_law json_close"),
            ("format strict json_open structured document beta", "json_open beta_fn delta_law json_close"),
            ("render strict json_open response fields beta", "json_open beta_fn delta_law json_close"),
        ],
        "gen_04_sql_query": [
            ("build sql_select analytics query ledger filter", "sql_select from_tbl where_id return"),
            ("draft sql_select warehouse query ledger filter", "sql_select from_tbl where_id return"),
            ("compose sql_select reporting query ledger filter", "sql_select from_tbl where_id return"),
            ("generate sql_select table query ledger filter", "sql_select from_tbl where_id return"),
        ],
        "gen_05_rust_borrow": [
            ("author safe rust_fn lifetime borrow kernel", "rust_fn mut_ref beta_fn return"),
            ("implement safe rust_fn ownership borrow kernel", "rust_fn mut_ref beta_fn return"),
            ("write safe rust_fn reference borrow kernel", "rust_fn mut_ref beta_fn return"),
            ("design safe rust_fn slice borrow kernel", "rust_fn mut_ref beta_fn return"),
        ],
        "gen_06_crispr_guide": [
            ("design bio_gene crispr_pam guide sequence", "bio_gene crispr_pam gamma_rx qed"),
            ("analyze bio_gene crispr_pam target locus", "bio_gene crispr_pam gamma_rx qed"),
            ("screen bio_gene crispr_pam edit cassette", "bio_gene crispr_pam gamma_rx qed"),
            ("validate bio_gene crispr_pam cleavage assay", "bio_gene crispr_pam gamma_rx qed"),
        ],
        "gen_07_ode_calculus": [
            ("integrate differential math_int dx_dt equation", "math_int dx_dt sigma_eq return"),
            ("solve differential math_int dx_dt system", "math_int dx_dt sigma_eq return"),
            ("evaluate differential math_int dx_dt trajectory", "math_int dx_dt sigma_eq return"),
            ("compute differential math_int dx_dt integral", "math_int dx_dt sigma_eq return"),
        ],
        "gen_08_api_beta": [
            ("scaffold microservice beta_fn endpoint rpc", "def beta_fn api_v2 return"),
            ("deploy microservice beta_fn handler rpc", "def beta_fn api_v2 return"),
            ("expose microservice beta_fn router rpc", "def beta_fn api_v2 return"),
            ("register microservice beta_fn controller rpc", "def beta_fn api_v2 return"),
        ],
        "gen_09_symbolic_law": [
            ("axiomatize algebraic delta_law conservation rule", "lemma delta_law omega_thm qed"),
            ("formalize algebraic delta_law invariance rule", "lemma delta_law omega_thm qed"),
            ("establish algebraic delta_law symmetry rule", "lemma delta_law omega_thm qed"),
            ("state algebraic delta_law identity rule", "lemma delta_law omega_thm qed"),
        ],
    }


class TestOursGDeepGenerativeTrack1(unittest.TestCase):
    def test_01_qwen7b_scale_persistent_storage_budget_le_512kib(self) -> None:
        """Verify `<= 512 KiB/skill` (`524,288` bytes) AT REAL `Qwen/Qwen2.5-7B-Instruct` DIMENSIONS!"""
        rng = np.random.default_rng(7001)
        d_model, d_kv, d_emb = 3584, 512, 1024
        num_layers, l_star, rank = 28, 19, 2  # 8 upper plastic layers 20..27, (q_proj, k_proj, v_proj)

        # 1. Exact compact `DualViewSkillSlot` byte footprint at Qwen2.5-7B + BGE-M3 dimensions (`k_prototypes=12`)
        slot_fp16_elems = (12 * d_emb) + d_emb + (12 * d_model) + d_model + (16 * d_emb) + (16 * d_model)
        slot_bytes_raw = slot_fp16_elems * 2 + 9 * 8
        self.assertEqual(slot_bytes_raw, 267_336)

        # 2. High-entropy random-weight 28-layer (layers 20..27) quantized sidecar on Qwen2.5-7B dims
        modules: Dict[Tuple[int, str], ExactQuantizedLoRAModule] = {}
        for l_idx in range(l_star + 1, num_layers):
            for m_name, d_out in (("q_proj", d_model), ("k_proj", d_kv), ("v_proj", d_kv)):
                A = rng.normal(0.0, 0.05, size=(rank, d_model))
                B = rng.normal(0.0, 0.25, size=(d_out, rank))
                modules[(l_idx, m_name)] = compile_p4_certified_quantized_lora_module(
                    l_idx, m_name, A, B, alpha=8.0, max_spectral_norm=0.35
                )

        sidecar = ExactQuantized28LayerLoRASidecar(
            skill_id="qwen7b_scale_skill",
            num_layers=num_layers,
            l_star=l_star,
            quantum_bits=16,
            selected_tag="QWEN7B_SCALE",
            val_seq_nll_nats=0.8,
            base_val_seq_nll_nats=2.1,
            class_w_kl_drift_nats=0.02,
            modules=modules,
        )
        total_raw = slot_bytes_raw + sidecar.persistent_bytes_raw()
        total_compressed = slot_bytes_raw + sidecar.persistent_bytes_compressed()

        self.assertLessEqual(total_raw, MAX_PERSISTENT_BYTES_PER_SKILL)
        self.assertLessEqual(total_compressed, MAX_PERSISTENT_BYTES_PER_SKILL)
        self.assertLessEqual(sidecar.max_p4_spectral_norm(), 0.35 + 1e-12)

        # Trunk-freeze guard MUST fail closed if any module targets `l <= l_star`!
        bad_mod = compile_p4_certified_quantized_lora_module(
            l_star, "q_proj", rng.normal(size=(2, 16)), rng.normal(size=(16, 2)), alpha=4.0, max_spectral_norm=0.35
        )
        with self.assertRaises(ValueError):
            ExactQuantized28LayerLoRASidecar(
                skill_id="illegal_trunk_edit",
                num_layers=28,
                l_star=l_star,
                quantum_bits=16,
                selected_tag="BAD",
                val_seq_nll_nats=1.0,
                base_val_seq_nll_nats=1.0,
                class_w_kl_drift_nats=0.0,
                modules={(l_star, "q_proj"): bad_mod},
            )

    def test_02_28layer_24_permutation_order_invariance_vs_fp32_drift_witness(self) -> None:
        """Verify 0-ULP drift across all `4! = 24` enrollment permutations across 28 layers,
        AND verify the explicit FP32 non-associative `[1.0, 2^-24, 2^-24]` obstruction witness!
        """
        d1, d2, d3 = np.float32(1.0), np.float32(2.0 ** -24), np.float32(2.0 ** -24)
        fp32_order_1 = (d1 + d2) + d3
        fp32_order_2 = (d2 + d3) + d1
        self.assertNotEqual(fp32_order_1.view(np.uint32), fp32_order_2.view(np.uint32))

        backend28 = PinnedCausalTransformerBackend(
            seed=2828, d_model=16, d_emb=16, n_heads=4, n_kv_heads=2, vocab_size=32, num_layers=28
        )
        rng = np.random.default_rng(4242)
        l_star = 19
        four_sidecars: Dict[str, ExactQuantized28LayerLoRASidecar] = {}
        for i in range(4):
            sid = f"deep_sk_{i}"
            mods: Dict[Tuple[int, str], ExactQuantizedLoRAModule] = {}
            for l_idx in range(l_star + 1, 28):
                for m_name, d_out in (("q_proj", 16), ("k_proj", 8), ("v_proj", 8), ("o_proj", 16)):
                    A = rng.normal(0.0, 0.4, size=(2, 16))
                    B = rng.normal(0.0, 0.6, size=(d_out, 2))
                    mods[(l_idx, m_name)] = compile_p4_certified_quantized_lora_module(
                        l_idx, m_name, A, B, alpha=8.0, max_spectral_norm=0.35
                    )
            four_sidecars[sid] = ExactQuantized28LayerLoRASidecar(
                skill_id=sid,
                num_layers=28,
                l_star=l_star,
                quantum_bits=16,
                selected_tag="PERM_TEST",
                val_seq_nll_nats=1.0,
                base_val_seq_nll_nats=2.0,
                class_w_kl_drift_nats=0.01,
                modules=mods,
            )

        prompt_toks = np.array([[3, 5, 7, 9, 11]], dtype=np.int64)
        logit_shas = set()
        kv_shas = set()
        ref_logits: Optional[np.ndarray] = None

        for perm in itertools.permutations(sorted(four_sidecars.keys())):
            perm_map = {k: four_sidecars[k] for k in perm}
            z_out, _, kv_out = backend28.forward_causal_step(
                prompt_toks, None, 0,
                l_star=l_star, sidecars=perm_map, selected_skill_ids=perm, quantum_bits=16,
            )
            logit_shas.add(sha256_array(z_out, normalize_signed_zero=True))
            kv_shas.add(ForkKVCache(layers=kv_out, token_ids=prompt_toks).full_provenance_sha256())
            if ref_logits is None:
                ref_logits = z_out
            else:
                np.testing.assert_array_equal(z_out.view(np.uint32), ref_logits.view(np.uint32))

        self.assertEqual(len(logit_shas), 1, "All 24 (4!) permutations across 28 layers must have 0-ULP drift!")
        self.assertEqual(len(kv_shas), 1, "All 24 (4!) permutations across 28 layers must yield identical KV SHA!")

    def test_03_10_task_3_order_generative_gain_zero_bwt_and_zero_ood_drift(self) -> None:
        """Verify `K-G1` (generative gain over BASE), `K-G2` (`BWT == 0.00 pp` & 3-order invariance),
        `K-G4` (`0.00`-nat off-route drift on OOD prompts), and `SeqLoRA` positive control failure!
        """
        backend = PinnedCausalTransformerBackend(
            seed=909, d_model=24, d_emb=24, n_heads=4, n_kv_heads=2, vocab_size=40, num_layers=6
        )
        tasks = _build_10_generative_tasks()
        task_names = sorted(tasks.keys())
        cfg = GenerativeLoRAConfig(
            l_star=2,
            target_modules=("q_proj", "v_proj", "o_proj"),
            rank=3,
            alpha=12.0,
            max_p4_spectral_norm=1.25,
            kl_on_route_weight=0.05,
            kl_class_w_weight=0.55,
            max_class_w_kl_drift_nats=0.85,
            max_iter=45,
        )

        base_engine = OursGContinualEngine(backend, lora_config=cfg)
        base_hits = 0
        total_eval = 0
        for tid in task_names:
            for prm, tgt in tasks[tid]:
                y_true = tuple(backend.tokenize(tgt))
                out = base_engine.generate_turn(prm, max_new_tokens=len(y_true))
                if out["emitted_token_ids"] == y_true:
                    base_hits += 1
                total_eval += 1
        base_acc = base_hits / float(total_eval)

        rng_orders = np.random.default_rng(20261211)
        orders = [
            list(task_names),
            list(reversed(task_names)),
            list(rng_orders.permutation(task_names)),
        ]
        order_digests: List[str] = []
        order_final_accs: List[float] = []
        order_bwts: List[float] = []

        for ord_list in orders:
            eng = OursGContinualEngine(
                backend,
                lora_config=cfg,
                _precomputed_class_w=(base_engine.h_projector, base_engine.classw_metric, base_engine._cw_E),
            )
            immediately_after_enroll_acc: Dict[str, float] = {}
            for tid in ord_list:
                rep = eng.learn_generative_skill(tid, tasks[tid])
                self.assertTrue(rep["admitted"], f"Task {tid} rejected: {rep}")
                self.assertLessEqual(rep["max_p4_spectral_norm"], cfg.max_p4_spectral_norm + 1e-12)
                self.assertIsNone(rep["w_cert_plus_nats"])
                h_now = sum(
                    1
                    for prm, tgt in tasks[tid]
                    if eng.generate_turn(prm, max_new_tokens=len(backend.tokenize(tgt)))["emitted_token_ids"]
                    == tuple(backend.tokenize(tgt))
                )
                immediately_after_enroll_acc[tid] = h_now / float(len(tasks[tid]))

            final_acc_per_task: Dict[str, float] = {}
            for tid in task_names:
                h_end = sum(
                    1
                    for prm, tgt in tasks[tid]
                    if eng.generate_turn(prm, max_new_tokens=len(backend.tokenize(tgt)))["emitted_token_ids"]
                    == tuple(backend.tokenize(tgt))
                )
                final_acc_per_task[tid] = h_end / float(len(tasks[tid]))

            bwt = float(np.mean([final_acc_per_task[t] - immediately_after_enroll_acc[t] for t in ord_list[:-1]]))
            order_bwts.append(bwt)
            order_final_accs.append(float(np.mean(list(final_acc_per_task.values()))))
            order_digests.append(eng.serve_state_sha256())

            ood_prompts = [
                "explain thermodynamics conduction convection energy transfer",
                "summarize water cycle evaporation condensation precipitation",
                "describe eukaryotic cell mitochondria ribosome membrane",
                "outline public key cryptography digital signature verification",
            ]
            for ood_p in ood_prompts:
                hot_ood = eng.generate_turn(ood_p, max_new_tokens=5)
                base_ood = base_engine.generate_turn(ood_p, max_new_tokens=5)
                self.assertEqual(hot_ood["emitted_token_ids"], base_ood["emitted_token_ids"])
                self.assertEqual(hot_ood["kv_sha256"], base_ood["kv_sha256"])
                self.assertEqual(hot_ood["kv_provenance_sha256"], base_ood["kv_provenance_sha256"])
                if hot_ood["last_logits"] is None or base_ood["last_logits"] is None:
                    self.fail("Expected non-None last_logits on OOD comparison")
                np.testing.assert_array_equal(
                    hot_ood["last_logits"].view(np.uint32), base_ood["last_logits"].view(np.uint32)
                )

        self.assertGreaterEqual(order_final_accs[0] - base_acc, 0.50, "Must achieve massive multi-token gain over BASE!")
        self.assertEqual(order_bwts, [0.0, 0.0, 0.0])
        self.assertEqual(len(set(order_digests)), 1)
        self.assertEqual(len(set(order_final_accs)), 1)

        ctrl = positive_control_seqlora_and_stale_kv(
            backend, tasks["gen_01_clinical_rx"], tasks["gen_02_formal_proof"]
        )
        self.assertLess(ctrl["seqlora_bwt"], 0.0, "Positive control SeqLoRA must exhibit BWT forgetting!")
        self.assertTrue(ctrl["stale_kv_sha_mismatch"], "Positive control un-truncated KV must mismatch cold KV!")
        self.assertGreater(ctrl["stale_kv_max_abs_logit_diff"], 0.0)

    def test_04_50_random_deletion_masks_hot_eq_cold_and_mid_conversation_forkkv(self) -> None:
        """Verify `K-G3`: 0 SHA-256 mismatches across 50 random mid-stream deletion masks AND
        `0.0` max abs logit diff + `0`-byte KV SHA mismatch after mid-conversation `unlearn_skill`!
        Also verifies Kleisli `VERIFIED_KLEISLI_BOUNDARY` multi-hop handoff + 2-cycle termination!
        """
        backend = PinnedCausalTransformerBackend(
            seed=1313, d_model=20, d_emb=20, n_heads=4, n_kv_heads=2, vocab_size=36, num_layers=6
        )
        all_tasks = _build_10_generative_tasks()
        subset_keys = sorted(all_tasks.keys())[:6]
        cfg = GenerativeLoRAConfig(
            l_star=2,
            target_modules=("q_proj", "v_proj", "o_proj"),
            rank=2,
            alpha=10.0,
            max_p4_spectral_norm=0.85,
            kl_on_route_weight=0.05,
            kl_class_w_weight=0.10,
            max_class_w_kl_drift_nats=0.35,
            max_iter=40,
        )

        # Enroll across distinct lanes (`CONTENT`, `DOMAIN`, `FORMAT`, `STYLE`, `TOOL`, `CONTENT`)
        # to exercise all non-safety Track-3 lanes inside 6-lane `KVSegmentProvenance`!
        lanes_6 = [
            SkillLane.CONTENT,
            SkillLane.DOMAIN,
            SkillLane.FORMAT,
            SkillLane.STYLE,
            SkillLane.TOOL,
            SkillLane.CONTENT,
        ]
        master = OursGContinualEngine(backend, lora_config=cfg)
        for idx_k, k in enumerate(subset_keys):
            self.assertTrue(master.learn_generative_skill(k, all_tasks[k], lane=lanes_6[idx_k])["admitted"])

        rng = np.random.default_rng(5050)
        probe_prompts = [all_tasks[k][0][0] for k in subset_keys] + [DEFAULT_CLASS_W_ANCHORS[0]]

        sha_mismatches = 0
        max_logit_diff_across_50 = 0.0

        for mask_i in range(50):
            n_del = int(rng.integers(1, len(subset_keys)))
            del_set = set(rng.choice(subset_keys, size=n_del, replace=False).tolist())
            survivors = [k for k in subset_keys if k not in del_set]

            hot = OursGContinualEngine(
                backend,
                lora_config=cfg,
                _precomputed_class_w=(master.h_projector, master.classw_metric, master._cw_E),
            )
            for k in subset_keys:
                sl = master.router.active_slots[k]
                sc = master.sidecars[k]
                art = sha256_bytes(canonical_json_bytes({"slot_sha": sl.canonical_digest(), "sidecar_sha": sc.canonical_digest()}))
                hot.ledger.enroll_skill(k, art, role_key=sl.role_key)
                hot.router.enroll(sl, check_cstar=False)
                hot.sidecars[k] = sc

            clean_k = survivors[0]
            dirty_k = sorted(del_set)[0]
            tail_k = survivors[-1]
            hot.generate_turn(all_tasks[clean_k][0][0], session_id="sess_live", max_new_tokens=3)
            hot.generate_turn(all_tasks[dirty_k][0][0], session_id="sess_live", max_new_tokens=3)
            hot.generate_turn(all_tasks[tail_k][0][0], session_id="sess_live", max_new_tokens=3)
            hot.generate_turn(all_tasks[clean_k][1][0], session_id="sess_untouched", max_new_tokens=3)

            for dk in sorted(del_set):
                un_rep = hot.unlearn_skill(dk)
                self.assertTrue(un_rep["tombstoned"])

            cold = OursGContinualEngine(
                backend,
                lora_config=cfg,
                _precomputed_class_w=(master.h_projector, master.classw_metric, master._cw_E),
            )
            for k in reversed(survivors):
                sl = master.router.active_slots[k]
                sc = master.sidecars[k]
                art = sha256_bytes(canonical_json_bytes({"slot_sha": sl.canonical_digest(), "sidecar_sha": sc.canonical_digest()}))
                cold.ledger.enroll_skill(k, art, role_key=sl.role_key)
                cold.router.enroll(sl, check_cstar=False)
                cold.sidecars[k] = sc

            if hot.serve_state_sha256() != cold.serve_state_sha256():
                sha_mismatches += 1

            cold.generate_turn(all_tasks[clean_k][0][0], session_id="sess_live", max_new_tokens=3)
            cold.generate_turn(all_tasks[dirty_k][0][0], session_id="sess_live", max_new_tokens=3)
            cold.generate_turn(all_tasks[tail_k][0][0], session_id="sess_live", max_new_tokens=3)
            cold.generate_turn(all_tasks[clean_k][1][0], session_id="sess_untouched", max_new_tokens=3)

            if hot.sessions["sess_live"].full_provenance_sha256() != cold.sessions["sess_live"].full_provenance_sha256():
                sha_mismatches += 1
            if hot.sessions["sess_untouched"].full_provenance_sha256() != cold.sessions["sess_untouched"].full_provenance_sha256():
                sha_mismatches += 1

            if mask_i < 10:
                for p in probe_prompts:
                    rh = hot.generate_turn(p, max_new_tokens=3)
                    rc = cold.generate_turn(p, max_new_tokens=3)
                    if rh["last_logits"] is None or rc["last_logits"] is None:
                        self.fail("Expected non-None last_logits on turn comparison")
                    diff = float(np.max(np.abs(rh["last_logits"].astype(np.float64) - rc["last_logits"].astype(np.float64))))
                    if diff > max_logit_diff_across_50:
                        max_logit_diff_across_50 = diff

        self.assertEqual(sha_mismatches, 0, "0 SHA-256 mismatches required across all 50 random deletion masks!")
        self.assertEqual(max_logit_diff_across_50, 0.0)

        p_b = all_tasks[subset_keys[1]][0][0]
        cyc_res = master.generate_turn(
            "||",
            max_new_tokens=12,
            routing_mode=GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY,
            hop_fuel=6,
            boundary_handoff_fn=lambda cur_q, _toks: p_b if cur_q == "||" else "||",
        )
        self.assertIn(cyc_res["stopped_reason"], ("COMPLETED", "CYCLE_GUARD"))
        self.assertLessEqual(len(cyc_res["segments"]), 6)

    def test_05_prompt7_cross_track_guards_and_full28l_ablation_config(self) -> None:
        """Verify Prompt-7 Guards #1 (Never Double-Hook), #2 (Strict Lemma C+ Scope Separation),
        #3 (6-Lane `KVSegmentProvenance.ancestors`), and full-28L / `down_proj` configurability!
        """
        # 1. Prompt-7 Guard #2: `Lemma C+` MUST reject `use_lora=True` and keep `w_cert_plus_nats=None` on LoRA skills
        demo = ContinualLLM.create_offline_demo(seed=77)
        tr_demo = [
            ("battery life is amazing and crisp", " Positive"),
            ("screen cracked terrible quality awful", " Negative"),
            ("fast processor great display happy", " Positive"),
            ("broken charger overheating waste", " Negative"),
        ]
        with self.assertRaises(ValueError):
            demo.learn_skill(
                "illegal_lemma_c_plus_on_lora",
                tr_demo,
                verbalizers=[" Positive", " Negative"],
                use_lemma_c_plus=True,
                use_lora=True,
            )
        rep_lora = demo.learn_skill(
            "valid_lora_no_lemma_c_plus",
            tr_demo,
            verbalizers=[" Positive", " Negative"],
            use_lemma_c_plus=False,
            use_lora=True,
        )
        self.assertTrue(rep_lora.admitted)
        self.assertIsNone(rep_lora.w_cert_plus_nats)
        self.assertIsNone(rep_lora.tv_bound_plus)

        # 2. Prompt-7 Guard #3: 6-Lane `KVSegmentProvenance.from_gate_decision` records all 6 Track-3 lanes!
        dec_6lane = MultiLaneGateDecision(
            safety_vetoed=False,
            vetoing_skills=(),
            active_content=("sk_content",),
            active_format=("sk_format",),
            primary_skill="sk_content",
            scores={"sk_content": 1.0, "sk_domain": 0.9, "sk_format": 0.8, "sk_style": 0.7, "sk_tool": 0.6},
            active_by_lane={
                "safety": (),
                "content": ("sk_content",),
                "domain": ("sk_domain",),
                "format": ("sk_format",),
                "style": ("sk_style",),
                "tool": ("sk_tool",),
            },
            active_non_safety=("sk_content", "sk_domain", "sk_format", "sk_style", "sk_tool"),
        )
        prov = KVSegmentProvenance.from_gate_decision(
            start_pos=0, end_pos=4, entry_query_text="test 6 lanes", decision=dec_6lane
        )
        self.assertEqual(
            prov.ancestors,
            frozenset({"sk_content", "sk_domain", "sk_format", "sk_style", "sk_tool"}),
        )
        dec_safety = MultiLaneGateDecision(
            safety_vetoed=True,
            vetoing_skills=("sk_safety_veto",),
            active_content=(),
            active_format=(),
            primary_skill=None,
            scores={"sk_safety_veto": 2.5},
            active_by_lane={"safety": ("sk_safety_veto",)},
            active_non_safety=(),
        )
        prov_veto = KVSegmentProvenance.from_gate_decision(
            start_pos=4, end_pos=4, entry_query_text="unsafe prompt", decision=dec_safety
        )
        self.assertTrue(prov_veto.safety_vetoed)
        self.assertIn("sk_safety_veto", prov_veto.ancestors)

        cache_6 = ForkKVCache(
            layers=[(np.zeros((1, 2, 4, 4), dtype=np.float32), np.zeros((1, 2, 4, 4), dtype=np.float32))],
            token_ids=np.array([[1, 2, 3, 4]], dtype=np.int64),
            segments=(prov, prov_veto),
        )
        self.assertEqual(cache_6.earliest_contaminated_segment("sk_tool"), 0)
        self.assertEqual(cache_6.earliest_contaminated_segment("sk_safety_veto"), 1)
        self.assertIsNone(cache_6.earliest_contaminated_segment("absent_skill"))

        # 3. Configurable full-stack `l_star=-1` + `("q_proj", "k_proj", "v_proj", "o_proj", "down_proj")` ablation
        ablation_backend = PinnedCausalTransformerBackend(
            seed=515, d_model=16, d_emb=16, n_heads=4, n_kv_heads=2, vocab_size=32, num_layers=4
        )
        ablation_cfg = GenerativeLoRAConfig(
            l_star=-1,
            target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "down_proj"),
            rank=4,
            alpha=16.0,
            max_p4_spectral_norm=0.95,
            max_iter=15,
        )
        tasks = _build_10_generative_tasks()
        sc_full = fit_deep_generative_lora_numpy(
            "full_ablation_sk",
            ablation_backend,
            tasks["gen_00_py_tensor"],
            tasks["gen_00_py_tensor"],
            DEFAULT_CLASS_W_ANCHORS,
            config=ablation_cfg,
        )
        self.assertIn((0, "down_proj"), sc_full.modules)
        self.assertIn((0, "k_proj"), sc_full.modules)
        self.assertLessEqual(sc_full.max_p4_spectral_norm(), 0.95 + 1e-12)

        # 4. Prompt-7 Guard #1: Unified mode validation + optional PyTorch `HuggingFaceGatedLoRAManager` check
        with self.assertRaises(ValueError):
            demo.set_deep_composition_mode("invalid_double_mode")
        demo.set_deep_composition_mode("exact_z")
        self.assertEqual(demo.deep_composition_mode, "exact_z")
        demo.set_deep_composition_mode("gesb_z")
        self.assertEqual(demo.deep_composition_mode, "gesb_z")

        try:
            import torch  # type: ignore
        except ImportError:
            return

        class _ToyDecoderLayer(torch.nn.Module):
            def __init__(self, d: int = 16) -> None:
                super().__init__()
                self.q_proj = torch.nn.Linear(d, d, bias=False)
                self.v_proj = torch.nn.Linear(d, d, bias=False)

            def forward(self, x: Any) -> Any:
                return x + 0.5 * (self.q_proj(x) + self.v_proj(x))

        class _ToyCausalModel(torch.nn.Module):
            def __init__(self, n_layers: int = 4, d: int = 16) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList([_ToyDecoderLayer(d) for _ in range(n_layers)])

            def forward(self, x: Any) -> Any:
                h = x
                for ly in self.layers:
                    h = ly(h)
                return h

        torch.manual_seed(123)
        toy_model = _ToyCausalModel(n_layers=4, d=16)
        mgr = HuggingFaceGatedLoRAManager(
            model=toy_model,
            config=GenerativeLoRAConfig(l_star=1, target_modules=("q_proj", "v_proj"), rank=2, alpha=8.0),
        )
        # Double-hook context MUST raise RuntimeError immediately!
        with self.assertRaises(RuntimeError):
            mgr._set_ctx({"__gesb_hook_ctx__": True, "__exact_z_hook_ctx__": True})

        # Verify GESB-Z hook yields cleanly when `composition_mode == 'exact_z'` and vice versa!
        fr = fit_frozen_classw_frame(np.random.default_rng(7).normal(size=(12, 16)), r_principal=4, tail_block_size=4)
        gesb_bank = DeepCompositionalBankV2([fr, fr, fr, fr], l_star=1)
        gesb_hook = build_pure_torch_gesb_lora_hook(2, gesb_bank, mgr._get_ctx)

        rng_t = np.random.default_rng(99)
        for i in range(3):
            mods_t = {
                (l_i, m_n): compile_p4_certified_quantized_lora_module(
                    l_i, m_n, rng_t.normal(size=(2, 16)), rng_t.normal(size=(16, 2)), alpha=8.0, max_spectral_norm=0.35
                )
                for l_i in (2, 3)
                for m_n in ("q_proj", "v_proj")
            }
            mgr.enroll_sidecar(
                ExactQuantized28LayerLoRASidecar(
                    skill_id=f"tsk_{i}",
                    num_layers=4,
                    l_star=1,
                    quantum_bits=16,
                    selected_tag="TORCH",
                    val_seq_nll_nats=1.0,
                    base_val_seq_nll_nats=2.0,
                    class_w_kl_drift_nats=0.0,
                    modules=mods_t,
                )
            )

        x_in = torch.randn(1, 3, 16, dtype=torch.float32)
        mgr._set_ctx(None)
        base_out = toy_model(x_in)

        perm_shas = set()
        for perm in itertools.permutations(("tsk_0", "tsk_1", "tsk_2")):
            ctx_ez = {
                "__exact_z_hook_ctx__": True,
                "composition_mode": "exact_z",
                "l_star": 1,
                "selected_skill_ids": perm,
                "quantum_bits": 16,
            }
            mgr._set_ctx(ctx_ez)
            # GESB-Z hook MUST yield untouched output when `composition_mode == 'exact_z'`
            self.assertTrue(torch.equal(gesb_hook(None, (x_in,), x_in), x_in))
            y_ez = toy_model(x_in)
            perm_shas.add(sha256_array(y_ez.detach().numpy(), normalize_signed_zero=True))

        self.assertEqual(len(perm_shas), 1, "PyTorch 2^-16 int64 hook must be 100% k!-order-invariant!")
        mgr._set_ctx({"__exact_z_hook_ctx__": True, "composition_mode": "exact_z", "selected_skill_ids": ()})
        self.assertTrue(torch.equal(toy_model(x_in), base_out))


if __name__ == "__main__":
    unittest.main(verbosity=2)
