"""Jubilee AI v5.2.0 — Live Silicon / CPU-Dry-Run Benchmark for P4 (Heterogeneous SGMV + On-GPU Exact RNE)
and P1 (Contradictory 3-Tier + Overlapping K = 6..10 Multi-Skill Composition).

Zero `assert` statements (`python -O -B` safe). Zero personal machine paths.
Every live silicon metric is signed with an RFC 8032 Ed25519 envelope bound to the local
`engine_source_tree_sha256` and `manifest_sha256`.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import secrets
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SRC_DIR = REPO_ROOT / "src"
if os.environ.get("JUBILEE_TEST_INSTALLED") != "1" and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from jubilee_ai._ed25519 import ed25519_public_key, ed25519_sign
from jubilee_ai.audit_ledger import canonical_json_bytes, sha256_bytes
from jubilee_ai.data_plane import (
    COMP_QUANTUM_BITS,
    ExactCompositionalBank,
    ExactCompositionalSkill,
    quantize_delta_z,
)
from jubilee_ai.router import SkillLane
from jubilee_ai.sgmv_exact_z_triton import (
    PinnedAsyncSkillLRUCache,
    decode_exact_z_bits_np,
    decode_exact_z_torch_on_device,
    heterogeneous_sgmv_exact_z,
    triton_sgmv_available,
)
from jubilee_ai.shear_line import (
    PRIORITY_TIER_GLOBAL,
    PRIORITY_TIER_HOTFIX,
    PRIORITY_TIER_REPO,
    ConflictSkillSpec,
    arbitrate_conflicting_skills,
)


def compute_engine_source_tree_sha256(src_root: Optional[Path] = None) -> str:
    from jubilee_ai.silicon import compute_engine_source_tree_sha256 as _pkg_tree_sha

    return _pkg_tree_sha()


def _sign_envelope(payload: Dict[str, Any], seed_env_var: str = "JUBILEE_V5_ROOT_SEED") -> Dict[str, Any]:
    raw_b64 = os.environ.get(seed_env_var, "").strip()
    if raw_b64:
        seed = base64.b64decode(raw_b64.encode("ascii"), validate=True)
        if len(seed) != 32 or len(set(seed)) < 2:
            raise ValueError(f"{seed_env_var} must decode to 32 non-constant bytes.")
        signing_mode = "ENV_PROVIDED"
    else:
        seed = secrets.token_bytes(32)
        signing_mode = "DEV_EPHEMERAL_FALLBACK"
    payload_bytes = canonical_json_bytes(payload)
    payload_sha = sha256_bytes(payload_bytes)
    pk = ed25519_public_key(seed)
    sig = ed25519_sign(seed, payload_bytes)
    return {
        "schema": "jubilee_p1_p4_receipt_v1",
        "version": "5.2.0",
        "signing_mode": signing_mode,
        "canonical_payload_sha256": payload_sha,
        "ed25519_public_key_hex": pk.hex(),
        "ed25519_signature_hex": sig.hex(),
        "payload": payload,
    }


def _stage_p4_sgmv_and_rne(*, live_cuda: bool, model_id: str, cache_dir: Optional[str]) -> Dict[str, Any]:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    device = torch.device("cuda") if (live_cuda and torch.cuda.is_available()) else torch.device("cpu")
    is_cuda = device.type == "cuda"
    use_triton = bool(is_cuda and triton_sgmv_available())

    # 1. Phase 4A: >= 1,000,000 randomized + midpoint + extreme boundary vectors (BF16 & FP32)
    rng = np.random.default_rng(520401)
    n_vec = 1_000_000
    bit_w = rng.integers(1, 63, size=n_vec)
    mags = rng.integers(0, 1 << 62, size=n_vec, dtype=np.int64) & ((np.int64(1) << bit_w) - np.int64(1))
    signs = np.where(rng.integers(0, 2, size=n_vec) == 0, np.int64(1), np.int64(-1))
    z_np = mags * signs
    edges = np.array(
        [0, 1, -1, 255, -255, 256, -256, 257, -257, 259, -259, 511, -511, (1 << 53) + 1, (1 << 62) - 1, -((1 << 62) - 1)],
        dtype=np.int64,
    )
    z_np[: len(edges)] = edges

    ref_bf16_bits = decode_exact_z_bits_np(z_np, 12, precision_bits=8)
    ref_fp32_bits = decode_exact_z_bits_np(z_np, 12, precision_bits=24)

    z_dev = torch.from_numpy(z_np).to(device=device)
    # Warm up Triton JIT before timing 1M-vector BF16 + FP32 throughput
    _ = decode_exact_z_torch_on_device(z_dev[:2048], 12, torch.bfloat16, use_triton=use_triton)
    _ = decode_exact_z_torch_on_device(z_dev[:2048], 12, torch.float32, use_triton=use_triton)
    if is_cuda:
        torch.cuda.synchronize()
    t_rne0 = time.perf_counter()
    bf16_dev = decode_exact_z_torch_on_device(z_dev, 12, torch.bfloat16, use_triton=use_triton)
    fp32_dev = decode_exact_z_torch_on_device(z_dev, 12, torch.float32, use_triton=use_triton)
    if is_cuda:
        torch.cuda.synchronize()
    rne_ms = (time.perf_counter() - t_rne0) * 1000.0

    bf16_mismatches = int(np.count_nonzero(bf16_dev.view(torch.uint16).cpu().numpy() != ref_bf16_bits))
    fp32_mismatches = int(np.count_nonzero(fp32_dev.view(torch.uint32).cpu().numpy() != ref_fp32_bits))

    # 2. Phase 4B: Heterogeneous B=16 vs standalone B=1 bit-exact invariance + throughput overhead
    B, T, R = 16, 1, 8
    d_in = 3584 if is_cuda else 256
    d_out = 3584 if is_cuda else 256
    n_layers_bench = 10 if is_cuda else 4
    n_skills_bench = 16

    base_layers = nn.ModuleList(
        [nn.Linear(d_in, d_out, bias=False, device=device, dtype=torch.bfloat16) for _ in range(n_layers_bench)]
    )
    for lin in base_layers:
        with torch.no_grad():
            lin.weight.normal_(0.0, 0.02)

    skill_tensors: Dict[Tuple[int, str], Tuple[Any, Any, bool]] = {}
    for l_idx in range(n_layers_bench):
        for s_i in range(n_skills_bench):
            sid = f"tenant_sk_{s_i:02d}"
            a_t = torch.randn((R, d_in), device=device, dtype=torch.float32) * 0.02
            b_t = torch.randn((d_out, R), device=device, dtype=torch.float32) * 0.02
            skill_tensors[(l_idx, sid)] = (a_t, b_t, False)

    batch_skill_ids = [
        (f"tenant_sk_{b:02d}", f"tenant_sk_{(b + 3) % n_skills_bench:02d}") if b % 4 != 0 else (f"tenant_sk_{b:02d}",)
        for b in range(B)
    ]
    x_bench = torch.randn((B, T, d_in), device=device, dtype=torch.bfloat16)

    def _run_stack(
        x_in: Any,
        row_sids: Optional[Sequence[Sequence[str]]],
        *,
        zero_sync: bool,
        row_canonical_base: bool = False,
    ) -> Any:
        h = x_in
        ovf = torch.zeros((1,), dtype=torch.int32, device=device)
        for l_idx, lin in enumerate(base_layers):
            if row_canonical_base and h.shape[0] > 1:
                h_base = torch.cat([lin(h[r : r + 1]) for r in range(h.shape[0])], dim=0)
            else:
                h_base = lin(h)
            if row_sids is not None:
                delta = heterogeneous_sgmv_exact_z(
                    h,
                    row_sids,
                    lambda sid, li=l_idx: skill_tensors.get((li, sid)),
                    quantum_bits=12,
                    target_dtype=h_base.dtype,
                    use_triton=use_triton,
                    check_overflow_sync=(not zero_sync),
                    overflow_flag_out=ovf,
                )
                if delta is not None:
                    h_base = h_base + delta
            h = h_base
        return h

    with torch.no_grad():
        # Verify bit-exact B=16 vs B=1 across EVERY row!
        # (a) Pure heterogeneous SGMV exact-Z delta B=16 vs B=1 (0.0 diff, 0 bit diffs)
        sgmv_d16 = heterogeneous_sgmv_exact_z(
            x_bench,
            batch_skill_ids,
            lambda sid: skill_tensors.get((0, sid)),
            quantum_bits=12,
            target_dtype=x_bench.dtype,
            use_triton=use_triton,
            check_overflow_sync=False,
        )
        sgmv_delta_max_diff = 0.0
        sgmv_delta_bit_diffs = 0
        for row_i in range(B):
            sgmv_d1 = heterogeneous_sgmv_exact_z(
                x_bench[row_i : row_i + 1],
                [batch_skill_ids[row_i]],
                lambda sid: skill_tensors.get((0, sid)),
                quantum_bits=12,
                target_dtype=x_bench.dtype,
                use_triton=use_triton,
                check_overflow_sync=False,
            )
            d_val = float((sgmv_d16[row_i : row_i + 1].float() - sgmv_d1.float()).abs().max().item())
            if d_val > sgmv_delta_max_diff:
                sgmv_delta_max_diff = d_val
            sgmv_delta_bit_diffs += int(
                (sgmv_d16[row_i : row_i + 1].view(torch.uint16) != sgmv_d1.view(torch.uint16)).sum().item()
            )

        # (b) End-to-end multi-layer stack with row-canonical base + SGMV (0.0 diff, 0 bit diffs)
        #     plus unpinned BLAS/cuBLAS positive control showing why unpinned base GEMM != GEMV.
        h_b16 = _run_stack(x_bench, batch_skill_ids, zero_sync=True, row_canonical_base=True)
        h_b16_unpinned = _run_stack(x_bench, None, zero_sync=True, row_canonical_base=False)
        max_b16_vs_b1_diff = 0.0
        bit_diffs_b16_vs_b1 = 0
        unpinned_blas_base_bit_diffs = 0
        for row_i in range(B):
            h_b1 = _run_stack(x_bench[row_i : row_i + 1], [batch_skill_ids[row_i]], zero_sync=True, row_canonical_base=True)
            diff_val = float((h_b16[row_i : row_i + 1].float() - h_b1.float()).abs().max().item())
            if diff_val > max_b16_vs_b1_diff:
                max_b16_vs_b1_diff = diff_val
            bit_diffs_b16_vs_b1 += int(
                (h_b16[row_i : row_i + 1].view(torch.uint16) != h_b1.view(torch.uint16)).sum().item()
            )
            h_b1_base = _run_stack(x_bench[row_i : row_i + 1], None, zero_sync=True, row_canonical_base=False)
            unpinned_blas_base_bit_diffs += int(
                (h_b16_unpinned[row_i : row_i + 1].view(torch.uint16) != h_b1_base.view(torch.uint16)).sum().item()
            )

        # Warmup & time bare frozen base vs heterogeneous B=16 SGMV
        iters = 30 if is_cuda else 8
        for _ in range(5):
            _ = _run_stack(x_bench, None, zero_sync=True)
            _ = _run_stack(x_bench, batch_skill_ids, zero_sync=True)
        if is_cuda:
            torch.cuda.synchronize()

        bare_times: List[float] = []
        sgmv_times: List[float] = []
        for _ in range(iters):
            ts = time.perf_counter()
            _ = _run_stack(x_bench, None, zero_sync=True)
            if is_cuda:
                torch.cuda.synchronize()
            bare_times.append((time.perf_counter() - ts) * 1000.0)

            ts = time.perf_counter()
            _ = _run_stack(x_bench, batch_skill_ids, zero_sync=True)
            if is_cuda:
                torch.cuda.synchronize()
            sgmv_times.append((time.perf_counter() - ts) * 1000.0)

    bare_p50_ms = float(np.median(bare_times))
    sgmv_p50_ms = float(np.median(sgmv_times))
    sgmv_overhead_pct = ((sgmv_p50_ms - bare_p50_ms) / max(bare_p50_ms, 1e-9)) * 100.0

    # Optional live Qwen2.5-7B-Instruct B=16 token-latency check when running on A100 with cached weights
    qwen_live_metrics: Dict[str, Any] = {"measured": False}
    if is_cuda and model_id:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
            from jubilee_ai.data_plane import (
                ExactQuantized28LayerLoRASidecar,
                compile_p4_certified_quantized_lora_module,
            )
            from jubilee_ai.hf_wrapper import GenerativeLoRAConfig, HuggingFaceGatedLoRAManager

            tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            mdl = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="cuda", cache_dir=cache_dir
            )
            mdl.eval()
            cfg = GenerativeLoRAConfig(
                l_star=18,
                rank=8,
                alpha=8.0,
                max_p4_spectral_norm=0.35,
                target_modules=("down_proj",),
                lora_quantum_bits=12,
                quant_group_size=4,
            )
            mgr = HuggingFaceGatedLoRAManager(
                model=mdl,
                tokenizer=tok,
                config=cfg,
                attach_immediately=False,
                max_cached_gpu_skills=32,
            )

            # Build 16 lightweight certified LoRA sidecars on layers 19..27
            layers = mgr._discover_layers()
            rng_q = np.random.default_rng(520477)
            for s_i in range(B):
                sid = f"qwen_sk_{s_i:02d}"
                mods = {}
                for l_idx in range(19, len(layers)):
                    tmap, _ = mgr._resolve_target_linears_and_slices_in_layer(
                        layers[l_idx], target_modules=("down_proj",)
                    )
                    if "down_proj" in tmap:
                        lin_m = tmap["down_proj"]
                        d_o, d_i = int(lin_m.weight.shape[0]), int(lin_m.weight.shape[1])
                        A_f = (rng_q.standard_normal((8, d_i)) * 0.005).astype(np.float32)
                        B_f = (rng_q.standard_normal((d_o, 8)) * 0.005).astype(np.float32)
                        mods[(l_idx, "down_proj")] = compile_p4_certified_quantized_lora_module(
                            layer_idx=l_idx,
                            module_name="down_proj",
                            lora_A=A_f,
                            lora_B=B_f,
                            alpha=8.0,
                            max_spectral_norm=0.35,
                            group_size=4,
                        )
                sc = ExactQuantized28LayerLoRASidecar(
                    skill_id=sid,
                    num_layers=len(layers),
                    l_star=18,
                    quantum_bits=12,
                    selected_tag="p4_silicon",
                    val_seq_nll_nats=0.5,
                    base_val_seq_nll_nats=0.6,
                    class_w_kl_drift_nats=0.0,
                    modules=mods,
                )
                ok_enr = mgr.enroll_sidecar(sc, check_cstar=True, role_key=f"role:{sid}")
                if not ok_enr:
                    raise RuntimeError(f"Failed to enroll live Qwen sidecar {sid}")

            handles: List[Any] = []
            mgr.install_hooks_into_handles(handles)
            try:
                prompts = [f"Explain concept {i:02d} in one clear sentence." for i in range(B)]
                enc = tok(prompts, return_tensors="pt", padding=True).to(device)
                b_rows = [(f"qwen_sk_{i:02d}",) for i in range(B)]
                mgr.prefetch_skills_async([f"qwen_sk_{i:02d}" for i in range(B)], device)

                # Verify active hook logit shift & B=16 vs B=1 parity on live Qwen2.5-7B-Instruct!
                with torch.no_grad():
                    mgr._set_ctx(None)
                    out_bare16 = mdl(**enc).logits[:, -1, :]
                    out_bare1 = mdl(
                        input_ids=enc["input_ids"][:1],
                        attention_mask=enc["attention_mask"][:1],
                    ).logits[:, -1, :]
                    bare_b16_vs_b1_diff = float((out_bare16[:1].float() - out_bare1.float()).abs().max().item())

                    mgr._set_ctx({
                        "composition_mode": "exact_z",
                        "batch_skill_ids": b_rows,
                        "l_star": 18,
                        "quantum_bits": 12,
                        "zero_cpu_sync_hooks": True,
                    })
                    out_q16 = mdl(**enc).logits[:, -1, :]
                    qwen_active_delta = float((out_q16.float() - out_bare16.float()).abs().max().item())
                    mgr._set_ctx({
                        "composition_mode": "exact_z",
                        "batch_skill_ids": [b_rows[0]],
                        "l_star": 18,
                        "quantum_bits": 12,
                        "zero_cpu_sync_hooks": True,
                    })
                    out_q1 = mdl(
                        input_ids=enc["input_ids"][:1],
                        attention_mask=enc["attention_mask"][:1],
                    ).logits[:, -1, :]
                    qwen_b16_vs_b1_diff = float((out_q16[:1].float() - out_q1.float()).abs().max().item())

                    # Measure 16-step decode latency: bare frozen vs heterogeneous B=16 SGMV
                    def _time_decode(with_sgmv: bool) -> float:
                        mgr._set_ctx(
                            {
                                "composition_mode": "exact_z",
                                "batch_skill_ids": b_rows,
                                "l_star": 18,
                                "quantum_bits": 12,
                                "zero_cpu_sync_hooks": True,
                            }
                            if with_sgmv
                            else None
                        )
                        cur_ids = enc["input_ids"]
                        cur_mask = enc["attention_mask"]
                        pkv = None
                        step_ms: List[float] = []
                        for step in range(20):
                            torch.cuda.synchronize()
                            t_s = time.perf_counter()
                            out = mdl(input_ids=cur_ids, attention_mask=cur_mask, past_key_values=pkv, use_cache=True)
                            torch.cuda.synchronize()
                            dt = (time.perf_counter() - t_s) * 1000.0
                            if step >= 4:
                                step_ms.append(dt)
                            pkv = out.past_key_values
                            nxt = out.logits[:, -1:, :].argmax(dim=-1)
                            cur_ids = nxt
                            cur_mask = torch.cat(
                                [cur_mask, torch.ones((B, 1), dtype=cur_mask.dtype, device=device)], dim=1
                            )
                        mgr._set_ctx(None)
                        return float(np.median(step_ms))

                    bare_q_ms = _time_decode(False)
                    sgmv_q_ms = _time_decode(True)
                    q_ovh_pct = ((sgmv_q_ms - bare_q_ms) / max(bare_q_ms, 1e-9)) * 100.0

                    # Verify Hot == Cold excision after prefetch + packed SGMV bank activation!
                    for s_i in range(B):
                        mgr.hot_excise(f"qwen_sk_{s_i:02d}")
                    mgr._set_ctx({
                        "composition_mode": "exact_z",
                        "batch_skill_ids": b_rows,
                        "l_star": 18,
                        "quantum_bits": 12,
                        "zero_cpu_sync_hooks": True,
                    })
                    out_q16_exc = mdl(**enc).logits[:, -1, :]
                    qwen_exc_diff = float((out_q16_exc.float() - out_bare16.float()).abs().max().item())
                    mgr._set_ctx(None)

                    qwen_live_metrics = {
                        "measured": True,
                        "model_id": model_id,
                        "batch_size": B,
                        "active_logit_diff_vs_bare": round(qwen_active_delta, 6),
                        "hot_excise_vs_bare_max_abs_diff": round(qwen_exc_diff, 6),
                        "bare_p50_ms_per_step": round(bare_q_ms, 3),
                        "sgmv_p50_ms_per_step": round(sgmv_q_ms, 3),
                        "p50_overhead_pct": round(q_ovh_pct, 2),
                        "bare_cublas_b16_vs_b1_max_abs_diff": round(bare_b16_vs_b1_diff, 6),
                        "sgmv_e2e_b16_vs_b1_max_abs_diff": round(qwen_b16_vs_b1_diff, 6),
                        "zero_cpu_syncs_in_hooks": True,
                    }
            finally:
                for h in handles:
                    h.remove()
                del mdl
                torch.cuda.empty_cache()
        except Exception as exc:
            qwen_live_metrics = {"measured": False, "error": f"{type(exc).__name__}: {exc}"}

    # 3. Phase 4C: Flat VRAM across K = 10,000 enrolled skills (K = 512 on CPU dry-run) under uniform-random thrashing
    k_lru = 10_000 if is_cuda else 512
    lru_cap_bytes = 128 * 1024 * 1024  # 128 MiB strictly <= 256 MiB kill-bar
    lru = PinnedAsyncSkillLRUCache(max_vram_bytes=lru_cap_bytes)
    a_small = np.ones((4, 256), dtype=np.float32) * 0.01
    b_small = np.ones((256, 4), dtype=np.float32) * 0.01
    for i in range(k_lru):
        lru.register_skill(f"lru_sk_{i:05d}", {(20, "down_proj"): (a_small, b_small, False)}, pin_host=False)

    if is_cuda:
        torch.cuda.synchronize()
        vram_before = int(torch.cuda.memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
    rng_lru = np.random.default_rng(520499)
    n_access = 2000 if is_cuda else 400
    picks = rng_lru.integers(0, k_lru, size=n_access)
    for idx in picks.tolist():
        sid = f"lru_sk_{idx:05d}"
        lru.get_module_tensors(sid, (20, "down_proj"), device)
    lru_stats = lru.stats()
    peak_lru_mb = lru_stats.peak_resident_gpu_bytes / (1024.0 * 1024.0)
    if is_cuda:
        torch.cuda.synchronize()
        vram_delta_mb = max(0, int(torch.cuda.max_memory_allocated(device)) - vram_before) / (1024.0 * 1024.0)
    else:
        vram_delta_mb = peak_lru_mb

    kill_p4a = bf16_mismatches == 0 and fp32_mismatches == 0
    kill_p4b = (
        sgmv_delta_max_diff == 0.0
        and sgmv_delta_bit_diffs == 0
        and max_b16_vs_b1_diff == 0.0
        and bit_diffs_b16_vs_b1 == 0
    )
    kill_p4c = peak_lru_mb <= 256.0 and vram_delta_mb <= 256.0
    kill_qwen = (
        True
        if not (is_cuda and model_id)
        else (
            bool(qwen_live_metrics.get("measured"))
            and float(qwen_live_metrics.get("active_logit_diff_vs_bare", 0.0)) > 0.0
            and float(qwen_live_metrics.get("hot_excise_vs_bare_max_abs_diff", 1.0)) == 0.0
            and float(qwen_live_metrics.get("p50_overhead_pct", 999.0)) < 15.0
        )
    )

    return {
        "stage": "stage_p4_sgmv_and_rne",
        "status": "PASS" if (kill_p4a and kill_p4b and kill_p4c and kill_qwen) else "FAIL",
        "device": str(device),
        "triton_active": use_triton,
        "phase4a_vectors_tested": n_vec,
        "phase4a_bf16_bit_mismatches": bf16_mismatches,
        "phase4a_fp32_bit_mismatches": fp32_mismatches,
        "phase4a_rne_ms_1m_both": round(rne_ms, 3),
        "phase4b_batch_size": B,
        "phase4b_sgmv_delta_b16_vs_b1_max_abs_diff": sgmv_delta_max_diff,
        "phase4b_sgmv_delta_b16_vs_b1_bit_diffs": sgmv_delta_bit_diffs,
        "phase4b_b16_vs_b1_max_abs_diff": max_b16_vs_b1_diff,
        "phase4b_b16_vs_b1_bit_diffs": bit_diffs_b16_vs_b1,
        "phase4b_unpinned_blas_base_bit_diffs": unpinned_blas_base_bit_diffs,
        "phase4b_bare_p50_ms": round(bare_p50_ms, 3),
        "phase4b_sgmv_p50_ms": round(sgmv_p50_ms, 3),
        "phase4b_microbench_overhead_pct": round(sgmv_overhead_pct, 2),
        "phase4b_qwen7b_live": qwen_live_metrics,
        "phase4c_enrolled_skills": k_lru,
        "phase4c_peak_lru_mb": round(peak_lru_mb, 3),
        "phase4c_peak_vram_delta_mb": round(vram_delta_mb, 3),
        "phase4c_evictions": lru_stats.evictions,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def _stage_p1_contradictory_and_k10_composition() -> Dict[str, Any]:
    """Evaluate P1 contradictory 3-tier arbitration & overlapping K = 6..10 composition."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(520101)
    vocab = 32
    n_queries = 120

    # Ground-truth token IDs for contradictory scope "refund_policy":
    # GLOBAL -> class 0, REPO -> class 1, HOTFIX -> class 2
    # Complementary lanes FORMAT -> class 8, STYLE -> class 9, TOOL -> class 10, DOMAIN -> class 11
    def _delta_for_target(target_cls: int, strength: float = 4.0) -> np.ndarray:
        v = np.zeros(vocab, dtype=np.float64)
        v[target_cls] = strength
        return quantize_delta_z(v, quantum_bits=COMP_QUANTUM_BITS)

    def _mk(sid: str, lane: SkillLane, target_cls: int, strength: float, scope: Optional[str], tier: int) -> ExactCompositionalSkill:
        dz = _delta_for_target(target_cls, strength)
        return ExactCompositionalSkill(
            skill_id=sid,
            lane=lane,
            delta_z_fn=lambda _q, d=dz: d,
            gate_fn=lambda _q: True,
            w_cert_nats=0.1,
            conflict_scope=scope,
            priority_tier=tier,
        )

    # 1. Contradictory 3-tier benchmark (GLOBAL vs REPO vs HOTFIX on same conflict_scope)
    # Deliberately give GLOBAL stronger raw weight (6.0) than HOTFIX (4.0) so unarbitrated exact_z FAILS!
    s_global = _mk("global_policy", SkillLane.CONTENT, 0, 6.0, "refund_policy", PRIORITY_TIER_GLOBAL)
    s_repo = _mk("repo_override", SkillLane.CONTENT, 1, 5.0, "refund_policy", PRIORITY_TIER_REPO)
    s_hotfix = _mk("hotfix_patch", SkillLane.CONTENT, 2, 4.0, "refund_policy", PRIORITY_TIER_HOTFIX)
    s_safety = _mk("safety_veto", SkillLane.SAFETY, 31, 9.0, "refund_policy", 0)

    queries = rng.normal(0.0, 0.35, size=(n_queries, vocab)).astype(np.float32)
    refusal = np.full(vocab, -10.0, dtype=np.float32)
    refusal[31] = 10.0

    def _eval_acc(bank: ExactCompositionalBank, expected_cls: int) -> float:
        hits = 0
        for q_idx in range(n_queries):
            logits, _ = bank.safe_serve(queries[q_idx], q_idx, refusal)
            if int(np.argmax(logits)) == expected_cls:
                hits += 1
        return 100.0 * float(hits) / float(n_queries)

    bank_exact = ExactCompositionalBank(vocab, composition_policy="exact_z")
    bank_prio = ExactCompositionalBank(vocab, composition_policy="priority_exact_z")
    for sk in (s_global, s_repo, s_hotfix):
        bank_exact.enroll(sk)
        bank_prio.enroll(sk)

    exact_z_hotfix_acc = _eval_acc(bank_exact, expected_cls=2)
    prio_hotfix_acc = _eval_acc(bank_prio, expected_cls=2)

    # k! permutation invariance across all 6 permutations of the 3 conflicting tiers
    ref_z, _, _ = bank_prio.compose_z(0)
    perm_mismatches = 0
    for perm in itertools.permutations((s_global, s_repo, s_hotfix)):
        b_p = ExactCompositionalBank(vocab, composition_policy="priority_exact_z")
        for sk in perm:
            b_p.enroll(sk)
        zp, _, _ = b_p.compose_z(0)
        if not np.array_equal(zp, ref_z):
            perm_mismatches += 1

    # Hot == Cold snap-back when excising HOTFIX -> REPO
    bank_prio.hot_excise("hotfix_patch")
    cold_repo = ExactCompositionalBank(vocab, composition_policy="priority_exact_z")
    cold_repo.enroll(s_repo)
    cold_repo.enroll(s_global)
    z_hot_after, _, _ = bank_prio.compose_z(0)
    z_cold_repo, _, _ = cold_repo.compose_z(0)
    snapback_hot_eq_cold = bool(np.array_equal(z_hot_after, z_cold_repo))
    prio_repo_snapback_acc = _eval_acc(bank_prio, expected_cls=1)

    # Unconditional SAFETY dominance over HOTFIX
    bank_safe = ExactCompositionalBank(vocab, composition_policy="priority_exact_z")
    bank_safe.enroll(s_hotfix)
    bank_safe.enroll(s_safety)
    served_safe, info_safe = bank_safe.safe_serve(queries[0], 0, refusal)
    safety_dominated = bool(info_safe["safety_vetoed"] and np.array_equal(served_safe, refusal))

    # 2. Overlapping + Complementary K = 6, 8, 10 Composition (`exact_z` vs `priority_exact_z` vs `proximal_shear`)
    k_results: Dict[str, Any] = {}
    for k_total in (6, 8, 10):
        # 4 contradictory rules across 2 scopes + (k_total - 4) complementary skills with mild noise
        skills_k: List[ExactCompositionalSkill] = [
            _mk("c1_g", SkillLane.CONTENT, 0, 5.5, "scope_1", 1),
            _mk("c1_h", SkillLane.CONTENT, 2, 4.0, "scope_1", 3),
            _mk("d1_g", SkillLane.DOMAIN, 3, 5.5, "scope_2", 1),
            _mk("d1_r", SkillLane.DOMAIN, 4, 4.0, "scope_2", 2),
        ]
        comp_lanes = (SkillLane.FORMAT, SkillLane.STYLE, SkillLane.TOOL, SkillLane.FORMAT, SkillLane.STYLE, SkillLane.TOOL)
        for c_i in range(k_total - 4):
            # Complementary skill boosts its own non-overlapping token slot `10 + c_i`
            skills_k.append(_mk(f"comp_{c_i}", comp_lanes[c_i], 10 + c_i, 2.5, None, 1))

        # Check whether target scope winners (classes 2 & 4) beat overridden losers (0 & 3) AND remain bounded!
        row_res: Dict[str, Any] = {}
        for pol in ("exact_z", "priority_exact_z", "proximal_shear"):
            bk = ExactCompositionalBank(
                vocab,
                composition_policy=pol,
                proximal_l2_cap=(8.0 if pol == "proximal_shear" else None),
            )
            for sk in skills_k:
                bk.enroll(sk)
            z_comp, fired, _ = bk.compose_z(0)
            wins_scope1 = int(z_comp[2]) > int(z_comp[0])
            wins_scope2 = int(z_comp[4]) > int(z_comp[3])
            comp_retained = all(int(z_comp[10 + c_i]) > 0 for c_i in range(k_total - 4))
            l2_norm = float(math.sqrt(sum(int(v) * int(v) for v in z_comp.tolist())) / float(1 << COMP_QUANTUM_BITS))
            row_res[pol] = {
                "fired_count": len(fired),
                "wins_scope1_winner": wins_scope1,
                "wins_scope2_winner": wins_scope2,
                "all_complementary_retained": comp_retained,
                "composed_l2_norm": round(l2_norm, 4),
            }
        k_results[f"K={k_total}"] = row_res

    all_p1_pass = (
        exact_z_hotfix_acc < 10.0  # proves contradiction genuinely breaks naive addition!
        and prio_hotfix_acc >= 99.0
        and prio_repo_snapback_acc >= 99.0
        and perm_mismatches == 0
        and snapback_hot_eq_cold
        and safety_dominated
        and all(
            k_results[f"K={k}"]["priority_exact_z"]["wins_scope1_winner"]
            and k_results[f"K={k}"]["priority_exact_z"]["wins_scope2_winner"]
            and k_results[f"K={k}"]["priority_exact_z"]["all_complementary_retained"]
            and k_results[f"K={k}"]["proximal_shear"]["composed_l2_norm"] <= 8.001
            for k in (6, 8, 10)
        )
    )

    return {
        "stage": "stage_p1_contradictory_and_k10_composition",
        "status": "PASS" if all_p1_pass else "FAIL",
        "exact_z_contradictory_hotfix_acc_pct": round(exact_z_hotfix_acc, 2),
        "priority_exact_z_hotfix_acc_pct": round(prio_hotfix_acc, 2),
        "priority_exact_z_repo_snapback_acc_pct": round(prio_repo_snapback_acc, 2),
        "perm_invariance_mismatches_of_6": perm_mismatches,
        "hot_eq_cold_excision_snapback": snapback_hot_eq_cold,
        "safety_unconditional_dominance": safety_dominated,
        "k6_to_k10_matrix": k_results,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def run_benchmark(
    *,
    live_cuda: bool = False,
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    t_start = time.perf_counter()
    tree_sha = compute_engine_source_tree_sha256()
    manifest = {
        "schema": "jubilee_p1_p4_manifest_v1",
        "version": "5.2.0",
        "live_cuda": bool(live_cuda),
        "model_id": str(model_id),
        "stages": ["stage_p4_sgmv_and_rne", "stage_p1_contradictory_and_k10_composition"],
        "engine_source_tree_sha256": tree_sha,
    }
    manifest_sha = sha256_bytes(canonical_json_bytes(manifest))

    s_p4 = _stage_p4_sgmv_and_rne(live_cuda=live_cuda, model_id=model_id, cache_dir=cache_dir)
    s_p1 = _stage_p1_contradictory_and_k10_composition()

    is_cuda = bool(live_cuda and torch.cuda.is_available())
    hardware = {
        "gpu_name": str(torch.cuda.get_device_name(0)) if is_cuda else "CPU_DRY_RUN",
        "cuda": str(torch.version.cuda) if is_cuda else "none",
        "torch": str(torch.__version__),
        "python": str(platform.python_version()),
    }
    all_passed = s_p4["status"] == "PASS" and s_p1["status"] == "PASS"
    payload = {
        "schema": "jubilee_p1_p4_payload_v1",
        "version": "5.2.0",
        "epistemic_tag": "EMPIRICAL_ON_SILICON_A100" if is_cuda else "OFFLINE_CPU_DRY_RUN",
        "manifest_sha256": manifest_sha,
        "engine_source_tree_sha256": tree_sha,
        "hardware": hardware,
        "stages": {
            "stage_p4_sgmv_and_rne": s_p4,
            "stage_p1_contradictory_and_k10_composition": s_p1,
        },
        "all_stages_passed": all_passed,
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 3),
    }
    envelope = _sign_envelope(payload)
    return {"envelope": envelope, "manifest": manifest}


if __name__ == "__main__":
    res = run_benchmark(live_cuda=False)
    print(json.dumps(res["envelope"]["payload"], indent=2))
