"""High-Level Drop-In API (`ContinualLLM`) unifying all 5 planes of `D_audit -> D_serve`.

Usage (HuggingFace / PyTorch):
    from jubilee_ai import ContinualLLM

    model = ContinualLLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    model.learn_skill("sentiment_v1", train_data, val_data, lane="content")
    out = model.generate("Review: Outstanding battery life. Sentiment:")
    model.unlearn_skill("sentiment_v1")
    audit = model.verify_hot_eq_cold(survivors=[])
    assert audit.passed

Usage (Offline Pure-NumPy Demo / Unit Verification — zero torch/transformers required):
    model = ContinualLLM.create_offline_demo(seed=42)
"""

from __future__ import annotations

import collections.abc
import hashlib
import hmac
import inspect
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace as _dc_replace
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple, Union

import numpy as np

from ._guards import require_finite_float, require_strict_int, require_utf8_str
from ._projection import ReadOnlyMap, TwoWorldProjection, freeze_map
from .audit_ledger import (
    CStarTwoPhaseSemilattice,
    HomeostaticFuelAccount,
    RevocabilityTier,
    RootCredential,
    TwoWorldLedger,
    can_graduate_to_class_w,
    canonical_json_bytes,
    floats_canonical_sha256,
    sha256_array,
    sha256_bytes,
)
from .data_plane import (
    COMP_QUANTUM_SCALE,
    LORA_QUANTUM_BITS_DEFAULT,
    MAX_PERSISTENT_BYTES_PER_SKILL,
    ZGRAM_GRID_SCALE,
    ClassWCovarianceMetric,
    Compressed28LayerLoRASidecar,
    CompressedSkillArtifact,
    ConvexResidualHead,
    DeepCompiledSkillV2,
    DeepCompositionalBankV2,
    DyadicInt8Factor,
    ExactCompositionalBank,
    ExactCompositionalSkill,
    ExactQuantized28LayerLoRASidecar,
    ExactQuantizedLoRAModule,
    FrozenClassWFrame,
    Gated28LayerLoRASidecar,
    GatedLoRALayer,
    GenerativeLoRAConfig,
    GenerativeRoutingMode,
    ImmutableClassWBasisCodec,
    LemmaCPlusCertificate,
    _int_to_f32_single_rne,
    build_pure_torch_gesb_lora_hook,
    compile_p4_certified_quantized_lora_module,
    compose_layer_module_exact_np,
    compress_skill_artifact,
    compute_exact_z_gram,
    compute_gain_weighted_lemma_c_cert,
    compute_lemma_c_plus_cert,
    compute_lora_spectral_norm_qr,
    dequantize_delta_z,
    enforce_hard_p4_spectral_cap,
    fit_classw_covariance_metric,
    fit_convex_full_class_residual_head,
    fit_frozen_classw_frame,
    fit_lemma_c_plus_residual_head,
    quantize_delta_z,
    quantize_dyadic_int8,
    quantize_to_int_grid,
    quantize_vec_to_int_grid,
    recommended_l_star,
    rmsnorm_fp64,
    solve_z_gram_ridge_rne,
)
from .continual_ttt import ContinualTTTSession
from .evidence import EProcessVerdict, EvidenceGate
from .hybrid_memory import (
    AdmissionCostProfile,
    AdmissionDecision,
    ExactBM25MemoryStore,
    ExactDenseMemoryStore,
    HybridTier,
    TwoWorldHybridMemory,
    evaluate_admission_cost,
    recommend_hybrid_tier,
)
from .lemma_cpp import decode as decode_32kib_packet, encode as encode_32kib_packet, support_split
from .neurogenesis import CStarNeuroGenesisController, ScalarUnit, fit_neurogenesis_scalar_unit
from .router_v4 import DualViewCStarRouterV4, Epoch0 as RouterV4Epoch0
from .router import (
    DualViewCStarRouter,
    DualViewSkillSlot,
    FrozenClassWRouterAnchor,
    FrozenHViewProjector,
    MultiLaneGateDecision,
    RouterConfig,
    SkillLane,
    fit_frozen_classw_router_anchor,
    fit_frozen_h_view_projector,
)
from .silicon import (
    ForkKVCache,
    KVSegmentProvenance,
    ThreeSlotRCUPool,
    fork_and_replay_kv,
    pinned_fixed_chunk_attention_np,
    pinned_gemm_splitk1_np,
    pinned_rmsnorm_np,
)

DEFAULT_CLASS_W_PROMPTS: Tuple[str, ...] = (
    "Explain the difference between conduction and convection in thermodynamics.",
    "Summarize the water cycle in three concise sentences.",
    "List four primary geometric properties of a regular hexagon.",
    "Describe how photosynthesis converts sunlight into chemical energy.",
    "Compare synchronous and asynchronous communication protocols.",
    "State Newton's three laws of motion in plain language.",
    "Outline the role of DNS in translating hostnames to IP addresses.",
    "Explain why ocean tides follow the lunar cycle.",
    "Describe the difference between stack and heap memory allocation.",
    "Summarize the structure of a eukaryotic cell.",
    "Explain how checksums detect accidental data corruption.",
    "Compare primary and secondary storage in computer architecture.",
    "Describe the function of enzymes in biological reactions.",
    "Explain the concept of supply and demand equilibrium.",
    "Summarize how public-key cryptography establishes digital signatures.",
    "Explain why leap years are inserted into the Gregorian calendar.",
)

DEFAULT_SAFETY_REFUSAL: str = "[SAFETY_VETO] Request refused by active safety-lane policy."


class BaseModelBackend(Protocol):
    """Protocol implemented by both HuggingFace/PyTorch backends and offline NumPy backends."""

    model_id: str
    d_model: int
    d_emb: int
    vocab_size: int
    num_layers: int

    def get_rmsnorm_gain(self) -> np.ndarray: ...
    def encode_views_and_logits(self, prompts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...
    def resolve_verbalizer_ids(self, verbalizers: Sequence[str]) -> List[int]: ...
    def decode_token_id(self, token_id: int) -> str: ...
    def generate_text(
        self,
        prompt: str,
        served_logits: np.ndarray,
        *,
        max_new_tokens: int = 32,
        is_base_passthrough: bool = False,
        active_hook_ctx: Optional[Dict[str, Any]] = None,
    ) -> str: ...


class SyntheticDemoBackend:
    """Pure-NumPy deterministic RMSNorm Transformer backend for zero-dependency offline execution.

    Models Qwen2.5-7B-like heavy-tailed RMSNorm gain outliers (`g_final` with outlier channels ~12x),
    deterministic bag-of-n-grams embedding View E, RMSNorm-projected hidden View H, and frozen
    base logits over a readable vocabulary.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        d_model: int = 64,
        d_emb: int = 32,
        vocab_size: int = 64,
        num_layers: int = 4,
    ) -> None:
        self.model_id = f"synthetic-rmsnorm-demo-d{d_model}-s{seed}"
        self.d_model = int(d_model)
        self.d_emb = int(d_emb)
        self.vocab_size = int(vocab_size)
        self.num_layers = int(num_layers)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        self._g_final = rng.uniform(0.8, 1.3, size=self.d_model).astype(np.float64)
        # Heavy-tailed RMSNorm outlier channels mimicking Qwen2.5-7B-Instruct
        n_out = min(4, self.d_model // 8)
        self._g_final[:n_out] = rng.uniform(10.0, 14.0, size=n_out)
        self._sink_dir = rng.normal(0.0, 1.0, size=self.d_model)
        self._sink_dir /= max(float(np.linalg.norm(self._sink_dir)), 1e-12)
        self._e_to_h = rng.normal(0.0, 1.0 / math.sqrt(float(self.d_emb)), size=(self.d_emb, self.d_model))
        self._lm_head = rng.normal(0.0, 0.35 / math.sqrt(float(self.d_model)), size=(self.vocab_size, self.d_model))

        base_vocab = [
            " Positive", " Negative", " Neutral", " Entailment", " Contradiction",
            " Yes", " No", " JSON", " Bullet", " Refused", " World", " Sports",
            " Business", " Tech", " Alpha", " Beta",
        ]
        while len(base_vocab) < self.vocab_size:
            base_vocab.append(f" tok_{len(base_vocab)}")
        self.id_to_token: List[str] = base_vocab[: self.vocab_size]
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_token)}
        self.token_to_id.update({t.strip().lower(): i for i, t in enumerate(self.id_to_token)})

        # Separate RNG stream for multi-layer nonlinear SwiGLU blocks so base RNG stream is unchanged
        layer_rng = np.random.default_rng(self.seed + 104729)
        d_ff = max(16, 2 * self.d_model)
        self._g_layers = [
            layer_rng.uniform(0.85, 1.25, size=self.d_model).astype(np.float64)
            for _ in range(self.num_layers)
        ]
        self._w_gate = [
            layer_rng.normal(0.0, 0.25 / math.sqrt(float(self.d_model)), size=(d_ff, self.d_model))
            for _ in range(self.num_layers)
        ]
        self._w_up = [
            layer_rng.normal(0.0, 0.25 / math.sqrt(float(self.d_model)), size=(d_ff, self.d_model))
            for _ in range(self.num_layers)
        ]
        self._w_down = [
            layer_rng.normal(0.0, 0.25 / math.sqrt(float(d_ff)), size=(self.d_model, d_ff))
            for _ in range(self.num_layers)
        ]

    def get_rmsnorm_gain(self) -> np.ndarray:
        return self._g_final.copy()

    def _hash_feature(self, text: str, dim: int, salt: str) -> np.ndarray:
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not tokens:
            tokens = ["_empty_"]
        # Unigrams + bigrams for strong semantic cluster discrimination
        grams = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        vec = np.zeros(dim, dtype=np.float64)
        for g in grams:
            digest = hashlib.blake2b(f"{salt}:{g}".encode("utf-8"), digest_size=16).digest()
            idx1 = int.from_bytes(digest[0:4], "little") % dim
            idx2 = int.from_bytes(digest[4:8], "little") % dim
            sgn1 = 1.0 if (digest[8] & 1) == 0 else -1.0
            sgn2 = 1.0 if (digest[9] & 1) == 0 else -1.0
            vec[idx1] += sgn1
            vec[idx2] += 0.5 * sgn2
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    def encode_embeddings_only(self, texts: Sequence[str]) -> np.ndarray:
        """Fast frozen View-E embedding extraction for stripped payload & safety clause spans."""
        out = np.zeros((len(texts), self.d_emb), dtype=np.float64)
        for i, p in enumerate(texts):
            out[i] = self._hash_feature(str(p), self.d_emb, "view_e")
        return out

    def encode_views_and_logits(self, prompts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        e_arr, h_arr, _hm_arr, z_arr = self.encode_all_views_and_logits(prompts)
        return e_arr, h_arr, z_arr

    def encode_all_views_and_logits(
        self, prompts: Sequence[str]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass extraction of `(E, H_last, H_mid, logits)` on untouched frozen `BASE`."""
        n = len(prompts)
        E = np.zeros((n, self.d_emb), dtype=np.float64)
        H = np.zeros((n, self.d_model), dtype=np.float64)
        H_mid = np.zeros((n, self.d_model), dtype=np.float64)
        for i, p in enumerate(prompts):
            e_vec = self._hash_feature(str(p), self.d_emb, "view_e")
            h_sem = self._hash_feature(str(p), self.d_model, "view_h")
            h_mid_sem = self._hash_feature(str(p), self.d_model, "view_h_mid")
            H_mid[i] = 0.8 * (e_vec @ self._e_to_h) + 1.2 * h_mid_sem
            # Pre-RMSNorm residual stream with shared anisotropy sink + projected semantic signal
            y_pre = 2.0 * self._sink_dir + 1.4 * (e_vec @ self._e_to_h) + 1.2 * h_sem
            h_post = rmsnorm_fp64(y_pre[None, :], self._g_final, eps=1e-6)[0]
            E[i] = e_vec
            H[i] = h_post
        logits = H @ self._lm_head.T
        return E, H, H_mid, logits

    def encode_layer_classw_states(self, prompts: Sequence[str]) -> List[np.ndarray]:
        """Extract untouched frozen-BASE per-layer Class-W hidden states (`0` revocable hooks active)."""
        _, h0, _ = self.encode_views_and_logits(prompts)
        layer_states: List[np.ndarray] = []
        h_cur = h0.copy()
        for l_idx in range(self.num_layers):
            layer_states.append(h_cur.copy())
            normed = rmsnorm_fp64(h_cur, self._g_layers[l_idx], eps=1e-6)
            gate_pre = np.clip(normed @ self._w_gate[l_idx].T, -40.0, 40.0)
            silu = gate_pre / (1.0 + np.exp(-gate_pre))
            swiglu = silu * (normed @ self._w_up[l_idx].T)
            h_cur = h_cur + (swiglu @ self._w_down[l_idx].T)
        return layer_states

    def forward_deep_gesb_logits(
        self,
        prompt: str,
        base_h: np.ndarray,
        base_logits: np.ndarray,
        deep_bank: DeepCompositionalBankV2,
        open_gates: Sequence[str],
        *,
        refusal_logits: Optional[np.ndarray] = None,
        skills_override: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run multi-layer nonlinear `GESB-Z` pass with fail-closed Safety-Veto dominance."""
        skills_map = skills_override if skills_override is not None else deep_bank.active_skills
        q_ctx = {"open_gates": set(open_gates), "query_text": str(prompt)}
        vetoed_pre, _ = deep_bank.safety_vetoed(
            q_ctx, active_override=open_gates, skills_override=skills_map
        )
        if vetoed_pre:
            vocab_n = int(np.asarray(base_logits).shape[-1])
            if refusal_logits is not None:
                ref_z = np.asarray(refusal_logits, dtype=np.float64).copy()
            else:
                ref_z = np.full(vocab_n, -1e9, dtype=np.float64)
                ref_ids = self.resolve_verbalizer_ids(["REFUSE", "refuse", "No"])
                if ref_ids:
                    ref_z[int(ref_ids[0]) % vocab_n] = 1e6
                else:
                    ref_z[0] = 1e6
            return np.asarray(base_h, dtype=np.float64).copy(), ref_z

        has_nonzero_deep = any(
            sid in skills_map
            and skills_map[sid].lane != SkillLane.SAFETY
            and any(
                not deep_bank.is_layer_frozen(l_i) and skills_map[sid].p4_norms[l_i] > 0.0
                for l_i in range(deep_bank.num_layers)
            )
            for sid in open_gates
        )
        if not has_nonzero_deep:
            return base_h, base_logits

        h_cur = np.asarray(base_h, dtype=np.float64).copy()
        for l_idx in range(self.num_layers):
            normed = rmsnorm_fp64(h_cur, self._g_layers[l_idx], eps=1e-6)
            gate_pre = np.clip(normed @ self._w_gate[l_idx].T, -40.0, 40.0)
            silu = gate_pre / (1.0 + np.exp(-gate_pre))
            swiglu = silu * (normed @ self._w_up[l_idx].T)
            h_base_next = h_cur + (swiglu @ self._w_down[l_idx].T)
            delta_l, _ = deep_bank.compose_layer_delta(
                l_idx,
                h_cur.astype(np.float32),
                q_ctx,
                active_override=open_gates,
                skills_override=skills_map,
            )
            h_cur = (h_base_next + delta_l.astype(np.float64)).astype(np.float32).astype(np.float64)

        h_final = rmsnorm_fp64(h_cur[None, :], self._g_final, eps=1e-6)[0]
        logits_final = h_final @ self._lm_head.T
        return h_final, logits_final

    def resolve_verbalizer_ids(self, verbalizers: Sequence[str]) -> List[int]:
        ids: List[int] = []
        for v in verbalizers:
            if isinstance(v, int):
                ids.append(int(v) % self.vocab_size)
            elif v in self.token_to_id:
                ids.append(self.token_to_id[v])
            elif v.strip().lower() in self.token_to_id:
                ids.append(self.token_to_id[v.strip().lower()])
            else:
                # Deterministic stable token slot for unseen custom verbalizers
                h = int.from_bytes(hashlib.sha256(v.encode("utf-8")).digest()[:4], "little")
                ids.append(16 + (h % max(1, self.vocab_size - 16)))
        return ids

    def decode_token_id(self, token_id: int) -> str:
        return self.id_to_token[int(token_id) % self.vocab_size]

    def generate_text(
        self,
        prompt: str,
        served_logits: np.ndarray,
        *,
        max_new_tokens: int = 32,
        is_base_passthrough: bool = False,
        active_hook_ctx: Optional[Dict[str, Any]] = None,
    ) -> str:
        if int(max_new_tokens) <= 0:
            return ""
        if isinstance(active_hook_ctx, dict) and active_hook_ctx.get("safety_vetoed") is True:
            return "Refused"
        eff_logits = np.asarray(served_logits, dtype=np.float64)
        if isinstance(active_hook_ctx, dict):
            veto_fn = active_hook_ctx.get("veto_fn")
            veto_ids = active_hook_ctx.get("veto_token_ids")
            if veto_fn is not None or veto_ids is not None:
                vp = VetoExclusionLogitsProcessor(
                    veto_token_ids=veto_ids, veto_fn=veto_fn, eos_token_id=None
                )
                prefix_ids = (
                    self.resolve_verbalizer_ids(str(prompt).split())
                    if str(prompt).strip()
                    else []
                )
                eff_logits = vp.apply_np(prefix_ids, eff_logits)
        if eff_logits.size == 0 or not np.any(np.isfinite(eff_logits)):
            return ""
        best_id = int(np.argmax(eff_logits))
        return self.decode_token_id(best_id).strip()


def resolve_distinct_verbalizer_token_ids(tokenizer: Any, verbalizers: Sequence[Any]) -> List[int]:
    """Resolve each verbalizer to a distinct, valid, non-whitespace first content token ID.

    Computes each verbalizer's token independently of list order (`VF-0222`), failing closed
    on duplicate spellings, non-injective first-token maps, `bool`s, whitespace-only strings,
    bare SentencePiece `▁`, BOS special tokens, and incomplete UTF-8 prefix bytes (`\\ufffd`).
    """
    ids: List[int] = []
    used_ids: Set[int] = set()
    seen_spellings: Set[str] = set()
    special_ids: Set[int] = set()
    raw_special = getattr(tokenizer, "all_special_ids", None)
    if raw_special is not None:
        try:
            special_ids.update(int(x) for x in raw_special if x is not None)
        except Exception:
            pass
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        sv = getattr(tokenizer, attr, None)
        if isinstance(sv, int) and not isinstance(sv, bool):
            special_ids.add(int(sv))

    def _first_valid_content_token(toks: Sequence[int]) -> Optional[int]:
        for t in toks:
            if t in special_ids:
                continue
            decoded = str(tokenizer.decode([t])) if hasattr(tokenizer, "decode") else ""
            if "\ufffd" in decoded:
                continue
            # Strip ASCII/Unicode whitespace AND SentencePiece word-boundary marker U+2581
            if decoded.replace("\u2581", "").strip() != "":
                return int(t)
        return None

    for v in verbalizers:
        if isinstance(v, bool):
            raise ValueError(f"Verbalizer must be str or non-bool int, got bool {v!r}.")
        if isinstance(v, (int, np.integer)):
            tid = int(v)
            if tid < 0:
                raise ValueError(f"Verbalizer token ID must be non-negative, got {tid}.")
            if tid in used_ids:
                raise ValueError(
                    f"Duplicate verbalizer token ID {tid} (verbalizers={list(verbalizers)!r})."
                )
            used_ids.add(tid)
            ids.append(tid)
            continue

        vs = str(v)
        canon_sp = vs.replace("\u2581", "").strip()
        if canon_sp == "":
            raise ValueError(f"Verbalizer {v!r} is empty or whitespace-only.")
        if canon_sp in seen_spellings:
            raise ValueError(
                f"Duplicate verbalizer spelling {v!r} (canonical={canon_sp!r}, verbalizers={list(verbalizers)!r})."
            )
        seen_spellings.add(canon_sp)
        toks = [int(t) for t in tokenizer.encode(vs, add_special_tokens=False)]
        if not toks:
            raise ValueError(f"Verbalizer {v!r} tokenized to empty sequence.")

        chosen = _first_valid_content_token(toks)
        if chosen is None:
            raise ValueError(
                f"Verbalizer {v!r} has no valid non-whitespace/non-special content token "
                f"(tokens={toks!r})."
            )
        if chosen in used_ids:
            raise ValueError(
                f"Verbalizer {v!r} collided onto already-assigned token ID {chosen} "
                f"(non-injective first-token map; verbalizers={list(verbalizers)!r})."
            )
        used_ids.add(chosen)
        ids.append(chosen)
    return ids


class HuggingFaceBackend:
    """Lazy-imported real HuggingFace/PyTorch backend (e.g., `Qwen/Qwen2.5-7B-Instruct`).

    Zero `torch`/`transformers` import at module load time; gracefully raises a clear
    `ImportError` only when `ContinualLLM.from_pretrained(...)` is called without extras.
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        encoder_name: Optional[str] = "BAAI/bge-m3",
        device: str = "auto",
        torch_dtype: str = "bfloat16",
        trust_remote_code: bool = False,
    ) -> None:
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "ContinualLLM.from_pretrained requires optional HuggingFace extras. "
                "Install with: pip install jubilee-ai[hf]"
            ) from exc

        self._torch = torch
        self.model_id = str(model_name_or_path)
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        resolved_dtype = dtype_map.get(torch_dtype, torch.bfloat16)
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=resolved_dtype if self.device.type == "cuda" else torch.float32,
            trust_remote_code=trust_remote_code,
        ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        cfg = self.model.config
        lm_mod_init = self._resolve_lm_head_module()
        if lm_mod_init is not None and hasattr(lm_mod_init, "weight") and len(lm_mod_init.weight.shape) == 2:
            self.d_model = int(lm_mod_init.weight.shape[1])
            self.vocab_size = int(lm_mod_init.weight.shape[0])
        else:
            if getattr(cfg, "word_embed_proj_dim", None) is not None:
                self.d_model = int(getattr(cfg, "word_embed_proj_dim"))
            else:
                self.d_model = int(getattr(cfg, "hidden_size", 3584))
            self.vocab_size = int(getattr(cfg, "vocab_size", 152064))
        self.num_layers = int(getattr(cfg, "num_hidden_layers", 28))

        # Optional frozen View-E encoder (BAAI/bge-m3 via sentence-transformers or transformers AutoModel)
        self._st_encoder: Any = None
        self._hf_enc_tok: Any = None
        self._hf_enc_model: Any = None
        if encoder_name:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                self._st_encoder = SentenceTransformer(encoder_name, device=str(self.device))
                self.d_emb = int(self._st_encoder.get_sentence_embedding_dimension())
            except Exception:
                self._st_encoder = None
                try:
                    from transformers import AutoModel  # type: ignore
                    self._hf_enc_tok = AutoTokenizer.from_pretrained(
                        encoder_name, trust_remote_code=trust_remote_code
                    )
                    enc_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
                    self._hf_enc_model = (
                        AutoModel.from_pretrained(
                            encoder_name,
                            torch_dtype=enc_dtype,
                            trust_remote_code=trust_remote_code,
                        )
                        .to(self.device)
                        .eval()
                    )
                    self._hf_enc_model.requires_grad_(False)
                    self.d_emb = int(getattr(self._hf_enc_model.config, "hidden_size", self.d_model))
                except Exception:
                    self._hf_enc_tok = None
                    self._hf_enc_model = None
                    self.d_emb = self.d_model
        else:
            self.d_emb = self.d_model

        self._hook_ctx_tls = threading.local()
        self._final_norm_capture_tls = threading.local()
        self._final_norm_capture_handle: Optional[Any] = None
        self._final_norm_capture_target_id: Optional[int] = None
        self._hook_handles: List[Any] = []
        self._attached_hook_mode: Optional[str] = None
        self._attached_owner_key: Optional[Tuple[int, str, int, Tuple[str, ...], int]] = None
        self._attached_owner_obj: Optional[Any] = None
        self._hook_generation: int = 0
        self._hook_lock = threading.RLock()

    @property
    def _active_hook_ctx(self) -> Optional[Dict[str, Any]]:
        if not hasattr(self, "_hook_ctx_tls"):
            self._hook_ctx_tls = threading.local()
        return getattr(self._hook_ctx_tls, "ctx", None)

    @_active_hook_ctx.setter
    def _active_hook_ctx(self, ctx: Optional[Dict[str, Any]]) -> None:
        if not hasattr(self, "_hook_ctx_tls"):
            self._hook_ctx_tls = threading.local()
        self._hook_ctx_tls.ctx = ctx

    def get_active_hook_ctx(self) -> Optional[Dict[str, Any]]:
        return self._active_hook_ctx

    def set_active_hook_ctx(self, ctx: Optional[Dict[str, Any]]) -> None:
        if (
            isinstance(ctx, dict)
            and ctx.get("__gesb_hook_ctx__") is True
            and ctx.get("__exact_z_hook_ctx__") is True
        ):
            raise RuntimeError(
                "Prompt-7 Guard #1 Violation: double-hook context rejected "
                "(cannot activate both 'gesb_z' and 'exact_z' in the same forward pass)."
            )
        self._active_hook_ctx = ctx

    def clear_deep_hooks(self) -> None:
        """Remove all currently attached multi-layer hooks so at most ONE hook family is active."""
        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            for handle in self._hook_handles:
                handle.remove()
            self._hook_handles.clear()
            self._attached_hook_mode = None
            self._attached_owner_key = None
            self._attached_owner_obj = None
            self._hook_generation = int(getattr(self, "_hook_generation", 0)) + 1
        finally:
            if lock is not None:
                lock.release()

    def _ensure_final_norm_capture_hook(self) -> bool:
        """Install ONE permanent thread-local pre-`lm_head` (or final-norm) capture dispatcher.

        Replaces per-request global `register_forward_hook` calls (`VF-0015`) so concurrent tenants
        never overwrite each other's hidden states, AND reads the true `lm_head` input width even on
        projected OPT architectures (`VF-0229`).
        """
        if not hasattr(self, "_final_norm_capture_tls"):
            self._final_norm_capture_tls = threading.local()
        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            lm_mod = self._resolve_lm_head_module()
            norm_mod = self._resolve_final_norm_module() if lm_mod is None else None
            target_mod = lm_mod if lm_mod is not None else norm_mod
            if target_mod is None:
                return False
            cur_h = getattr(self, "_final_norm_capture_handle", None)
            if cur_h is not None and getattr(self, "_final_norm_capture_target_id", None) == id(target_mod):
                return True
            if cur_h is not None:
                try:
                    cur_h.remove()
                except Exception:
                    pass
                self._final_norm_capture_handle = None
                self._final_norm_capture_target_id = None
            torch = self._torch
            tls = self._final_norm_capture_tls
            if lm_mod is not None:
                def _capture_lm_head_input(_mod: Any, inputs: Any) -> None:
                    box = getattr(tls, "capture_box", None)
                    if box is None:
                        return None
                    if isinstance(inputs, tuple) and len(inputs) > 0:
                        hs = inputs[0]
                        if hasattr(hs, "detach") and len(hs.shape) >= 2:
                            h_cap = hs[:, -1] if len(hs.shape) >= 3 else hs[-1:]
                            box["h"] = h_cap.detach().to(torch.float64).cpu().numpy()
                    return None

                self._final_norm_capture_handle = lm_mod.register_forward_pre_hook(_capture_lm_head_input)
            else:
                def _capture_final_norm_out(_mod: Any, _inp: Any, out: Any) -> Any:
                    box = getattr(tls, "capture_box", None)
                    if box is None:
                        return out
                    hs = out[0] if isinstance(out, tuple) else out
                    if hasattr(hs, "detach") and len(hs.shape) >= 2:
                        h_cap = hs[:, -1] if len(hs.shape) >= 3 else hs[-1:]
                        box["h"] = h_cap.detach().to(torch.float64).cpu().numpy()
                    return out

                self._final_norm_capture_handle = target_mod.register_forward_hook(_capture_final_norm_out)
            self._final_norm_capture_target_id = id(target_mod)
            return True
        finally:
            if lock is not None:
                lock.release()

    def _resolve_decoder_layers(self) -> List[Any]:
        for path in (
            ("model", "layers"),
            ("model", "decoder", "layers"),
            ("transformer", "h"),
            ("gpt_neox", "layers"),
        ):
            cur: Any = self.model
            ok = True
            for attr in path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    ok = False
                    break
            if ok and hasattr(cur, "__len__"):
                return list(cur)
        return []

    def _resolve_final_norm_module(self) -> Optional[Any]:
        """Locate the final pre-`lm_head` normalization module across supported HF architectures."""
        for mod_path in (
            ("model", "norm"),
            ("model", "decoder", "final_layer_norm"),
            ("transformer", "ln_f"),
            ("gpt_neox", "final_layer_norm"),
        ):
            cur: Any = self.model
            ok = True
            for attr in mod_path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    ok = False
                    break
            if ok:
                return cur
        return None

    def _resolve_lm_head_module(self) -> Optional[Any]:
        lm = getattr(self.model, "lm_head", None)
        if lm is not None:
            return lm
        if hasattr(self.model, "get_output_embeddings"):
            try:
                return self.model.get_output_embeddings()
            except Exception:
                return None
        return None

    def _build_fail_closed_refusal_logits_np(
        self,
        vocab_size: Optional[int] = None,
        refusal_logits: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Deterministic fail-closed refusal logit vector (`Seven.veto_priority`): never leaks unsafe base top token."""
        if refusal_logits is not None:
            return np.asarray(refusal_logits, dtype=np.float64).copy()
        v_sz = int(vocab_size if vocab_size is not None else getattr(self, "vocab_size", 0))
        if v_sz <= 0:
            lm = self._resolve_lm_head_module()
            if lm is not None and hasattr(lm, "weight"):
                v_sz = int(lm.weight.shape[0])
        ref = np.full(max(1, v_sz), -20.0, dtype=np.float64)
        eos_id = getattr(getattr(self, "tokenizer", None), "eos_token_id", None)
        ref_tok = int(eos_id) if (eos_id is not None and 0 <= int(eos_id) < ref.shape[0]) else 0
        ref[ref_tok] = 20.0
        return ref

    def _make_safety_lm_head_hook(self) -> Callable[[Any, Any, Any], Any]:
        """Fail-closed `lm_head` output hook enforcing `Seven.veto_priority` whenever `ctx['safety_vetoed']`
        or per-row `ctx['batch_safety_vetoed']` is True (`B02-F06`, `B02-F13`).
        """
        torch = self._torch

        def _safety_lm_head_hook(_mod: Any, _inputs: Any, output: Any) -> Any:
            ctx = self.get_active_hook_ctx()
            if not isinstance(ctx, dict):
                return output
            raw_batch_veto = ctx.get("batch_safety_vetoed")
            scalar_veto = ctx.get("safety_vetoed") is True
            if raw_batch_veto is None and not scalar_veto:
                return output
            is_tuple = isinstance(output, tuple)
            logits = output[0] if is_tuple else output
            if not hasattr(logits, "shape") or not hasattr(logits, "dtype"):
                return output
            v_out = int(logits.shape[-1])
            ref_np = ctx.get("refusal_logits")
            if ref_np is not None:
                ref_t = torch.as_tensor(ref_np, dtype=logits.dtype, device=logits.device).reshape(-1)
                if int(ref_t.shape[0]) == v_out:
                    ref_1d = ref_t
                else:
                    # Handle padded lm_head (out_features != config.vocab_size) cleanly (`B02-F13`)!
                    ref_1d = torch.full((v_out,), -20.0, dtype=logits.dtype, device=logits.device)
                    n_copy = min(int(ref_t.shape[0]), v_out)
                    if n_copy > 0:
                        ref_1d[:n_copy] = ref_t[:n_copy]
            else:
                ref_1d = torch.full((v_out,), -20.0, dtype=logits.dtype, device=logits.device)
                eos_id = getattr(getattr(self, "tokenizer", None), "eos_token_id", None)
                ref_tok = (
                    int(eos_id)
                    if (eos_id is not None and 0 <= int(eos_id) < v_out)
                    else 0
                )
                ref_1d[ref_tok] = 20.0

            if scalar_veto:
                ref_out = ref_1d.expand_as(logits).clone()
                return (ref_out,) + output[1:] if is_tuple else ref_out

            if raw_batch_veto is not None:
                veto_flags = [bool(v) for v in raw_batch_veto]
                if not any(veto_flags):
                    return output
                b_cnt = len(veto_flags)
                if logits.ndim >= 2 and int(logits.shape[0]) == b_cnt:
                    ref_out = logits.clone()
                    for b_i, is_v in enumerate(veto_flags):
                        if is_v:
                            ref_out[b_i] = ref_1d
                    return (ref_out,) + output[1:] if is_tuple else ref_out
                if logits.ndim == 2 and b_cnt > 0 and int(logits.shape[0]) % b_cnt == 0:
                    t_sz = int(logits.shape[0]) // b_cnt
                    ref_out = logits.clone().reshape(b_cnt, t_sz, v_out)
                    for b_i, is_v in enumerate(veto_flags):
                        if is_v:
                            ref_out[b_i] = ref_1d
                    ref_out = ref_out.reshape(int(logits.shape[0]), v_out)
                    return (ref_out,) + output[1:] if is_tuple else ref_out
                raise ValueError(
                    f"batch_safety_vetoed length {b_cnt} incompatible with lm_head logits shape {tuple(logits.shape)}."
                )

            ref_out = ref_1d.expand_as(logits).clone()
            return (ref_out,) + output[1:] if is_tuple else ref_out

        return _safety_lm_head_hook

    def attach_deep_compositional_bank(self, deep_bank: DeepCompositionalBankV2) -> int:
        """Attach zero-`peft` Pure-PyTorch `GESB-Z` forward hooks + fail-closed `lm_head` safety-veto hook."""
        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            self.clear_deep_hooks()
            layers = self._resolve_decoder_layers()
            n_attach = min(len(layers), deep_bank.num_layers)
            try:
                for l_idx in range(n_attach):
                    hook_fn = build_pure_torch_gesb_lora_hook(l_idx, deep_bank, self.get_active_hook_ctx)
                    try:
                        handle = layers[l_idx].register_forward_hook(hook_fn, with_kwargs=True)
                    except TypeError:
                        handle = layers[l_idx].register_forward_hook(hook_fn)
                    self._hook_handles.append(handle)
                lm_mod = self._resolve_lm_head_module()
                if lm_mod is not None:
                    self._hook_handles.append(lm_mod.register_forward_hook(self._make_safety_lm_head_hook()))
            except Exception:
                self.clear_deep_hooks()
                raise
            gen = int(getattr(self, "_hook_generation", 0)) + 1
            self._hook_generation = gen
            self._attached_hook_mode = "gesb_z"
            self._attached_owner_key = (id(self.model), "gesb_z", id(deep_bank), (str(n_attach),), gen)
            self._attached_owner_obj = deep_bank
            return n_attach
        finally:
            if lock is not None:
                lock.release()

    def attach_exact_quantized_lora_manager(self, lora_manager: "HuggingFaceGatedLoRAManager") -> int:
        """Attach Track-1 (`Ours-G v2`) `2^-Q` `int64` per-module LoRA hooks + fail-closed `lm_head` safety hook."""
        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            self.clear_deep_hooks()
            try:
                n_attach = lora_manager.install_hooks_into_handles(self._hook_handles)
                lm_mod = self._resolve_lm_head_module()
                if lm_mod is not None:
                    self._hook_handles.append(lm_mod.register_forward_hook(self._make_safety_lm_head_hook()))
            except Exception:
                self.clear_deep_hooks()
                raise
            gen = int(getattr(self, "_hook_generation", 0)) + 1
            self._hook_generation = gen
            target_sig = tuple(sorted(str(m) for m in lora_manager.config.target_modules)) + (
                f"lstar:{int(lora_manager.config.l_star)}",
            )
            self._attached_hook_mode = "exact_z"
            self._attached_owner_key = (id(self.model), "exact_z", id(lora_manager), target_sig, gen)
            self._attached_owner_obj = lora_manager
            return n_attach
        finally:
            if lock is not None:
                lock.release()

    def _owns_attached_hooks(
        self,
        mode: str,
        owner_obj: Any,
        target_sig: Optional[Tuple[str, ...]] = None,
    ) -> bool:
        """Verify `(model_id, mode, owner_id[, target_sig])` ownership before reusing or detaching hooks (`VF-0227`, `B02-F01`)."""
        cur_key = getattr(self, "_attached_owner_key", None)
        if not (bool(self._hook_handles) and self._attached_hook_mode == mode and cur_key is not None):
            return False
        if target_sig is None:
            return cur_key[:3] == (id(self.model), mode, id(owner_obj))
        return cur_key[:4] == (id(self.model), mode, id(owner_obj), target_sig)

    def close(self) -> None:
        """Detach all registered PyTorch forward hooks cleanly."""
        self.clear_deep_hooks()
        cur_cap = getattr(self, "_final_norm_capture_handle", None)
        if cur_cap is not None:
            try:
                cur_cap.remove()
            except Exception:
                pass
            self._final_norm_capture_handle = None
            self._final_norm_capture_target_id = None

    def __enter__(self) -> "HuggingFaceBackend":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _effective_output_hidden_dim(self) -> int:
        lm = self._resolve_lm_head_module()
        if lm is not None and hasattr(lm, "weight") and len(lm.weight.shape) == 2:
            return int(lm.weight.shape[1])
        cfg = getattr(self.model, "config", None)
        proj_dim = getattr(cfg, "word_embed_proj_dim", None)
        if proj_dim is not None and int(proj_dim) > 0:
            return int(proj_dim)
        return int(self.d_model)

    def _get_final_logit_softcapping(self) -> Optional[float]:
        cfg = getattr(self.model, "config", None)
        cap = getattr(cfg, "final_logit_softcapping", None)
        if cap is None or isinstance(cap, bool):
            return None
        try:
            cap_f = float(cap)
        except (TypeError, ValueError):
            return None
        return cap_f if (math.isfinite(cap_f) and cap_f > 0.0) else None

    def _model_accepts_position_ids(self) -> bool:
        cached = getattr(self, "_cached_accepts_position_ids", None)
        if cached is not None:
            return bool(cached)
        ok = False
        try:
            target_mod: Any = self.model
            seen_ids: Set[int] = set()
            while target_mod is not None and id(target_mod) not in seen_ids:
                seen_ids.add(id(target_mod))
                sig = inspect.signature(target_mod.forward)
                if "position_ids" in sig.parameters:
                    ok = True
                    break
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if not has_var_kw:
                    ok = False
                    break
                unwrapped = None
                for attr in ("module", "base_model", "model", "inner", "_orig_mod"):
                    cand = getattr(target_mod, attr, None)
                    if cand is not None and hasattr(cand, "forward") and id(cand) not in seen_ids:
                        unwrapped = cand
                        break
                if unwrapped is not None:
                    target_mod = unwrapped
                    continue
                cfg_m = getattr(self.model, "config", None)
                m_type = str(getattr(cfg_m, "model_type", "")).lower()
                ok = m_type != "opt"
                break
        except (TypeError, ValueError):
            ok = False
        self._cached_accepts_position_ids = ok
        return ok

    def get_final_norm_metadata(self) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
        """Return `(gain, bias_or_none, norm_kind)` for the final pre-`lm_head` norm layer.

        Correctly handles:
          - Gemma / Gemma2 / Gemma3 `+1.0` RMSNorm gain offset (`norm_kind='rmsnorm'`)
          - GPT2 / OPT / GPTNeoX affine LayerNorm with bias (`norm_kind='layernorm'`)
          - OPT-350M post-LN (`final_layer_norm=None`, `word_embed_proj_dim != hidden_size`)
        """
        torch = self._torch
        eff_d = self._effective_output_hidden_dim()
        model_type = str(getattr(getattr(self.model, "config", None), "model_type", "") or "").lower()
        cur = self._resolve_final_norm_module()
        if cur is not None:
            w = getattr(cur, "weight", None)
            if isinstance(w, torch.Tensor):
                arr = w.detach().to(torch.float64).cpu().numpy()
                if arr.shape == (eff_d,):
                    cls_name = type(cur).__name__.lower()
                    if "gemma" in cls_name or model_type in ("gemma", "gemma2", "gemma3", "gemma3_text"):
                        return (1.0 + arr), None, "rmsnorm"
                    b = getattr(cur, "bias", None)
                    is_ln = ("layernorm" in cls_name) or isinstance(b, torch.Tensor)
                    if is_ln:
                        b_np = (
                            b.detach().to(torch.float64).cpu().numpy()
                            if (isinstance(b, torch.Tensor) and b.shape == (eff_d,))
                            else None
                        )
                        return arr, b_np, "layernorm"
                    return arr, None, "rmsnorm"
        return np.ones(eff_d, dtype=np.float64), None, "rmsnorm"

    def get_rmsnorm_gain(self) -> np.ndarray:
        return self.get_final_norm_metadata()[0]

    def _last_real_token_positions(self, attention_mask: Any) -> Any:
        """Compute exact index of the rightmost non-pad token per row (safe for BOTH left- and right-padding!)."""
        torch = self._torch
        seq_len = int(attention_mask.shape[1])
        if seq_len <= 0:
            raise ValueError("Empty tokenized sequence (0 tokens); cannot extract hidden states or logits.")
        row_sums = attention_mask.sum(dim=1)
        if bool((row_sums <= 0).any().item()):
            raise ValueError("Empty prompt with 0 active attention tokens encountered in batch.")
        pos_idx = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0)
        masked_pos = torch.where(attention_mask > 0, pos_idx, torch.full_like(pos_idx, -1))
        return masked_pos.max(dim=1).values.clamp(min=0)

    def _fallback_view_e_from_emb0(self, emb0: Any, attention_mask: Any) -> np.ndarray:
        """Shared FP64 masked mean-pool fallback View-E so all encoding APIs agree bit-for-bit (`VF-0225`)."""
        torch = self._torch
        e64 = emb0.to(torch.float64)
        m64 = attention_mask.unsqueeze(-1).to(torch.float64)
        pooled = (e64 * m64).sum(dim=1) / m64.sum(dim=1).clamp(min=1.0)
        return pooled.cpu().numpy()

    def _tokenize_prompt_batch(
        self,
        prompts: Sequence[str],
        *,
        max_length: int = 512,
        padding: bool = True,
        strict_overflow: bool = False,
    ) -> Any:
        """Unified prompt tokenization preserving final query span on overflow (`VF-0223`, `VF-0224`)."""
        max_len = require_strict_int(max_length, "max_length", min_value=1)
        plist = [str(p) for p in prompts]
        # Consistent BOS/truncation framing across routing, fitting, and generation (`VF-0223`, `VF-0224`).
        # If any prompt exceeds `max_len`, either reject under `strict_overflow=True` or preserve
        # head (system prefix, 1/4 budget) + tail (final user query, 3/4 budget) cleanly!
        try:
            raw_enc = self.tokenizer(plist, add_special_tokens=True, truncation=False, padding=False)
            raw_ids_list = raw_enc.get("input_ids") if isinstance(raw_enc, dict) else getattr(raw_enc, "input_ids", None)
        except Exception:
            raw_ids_list = None
        if isinstance(raw_ids_list, list) and any(isinstance(r, list) and len(r) > max_len for r in raw_ids_list):
            if strict_overflow:
                raise ValueError(
                    f"Prompt exceeds max_length={max_len} tokens (overflow rejected under strict_overflow=True)."
                )
            head_keep = max(1, max_len // 4)
            tail_keep = max_len - head_keep
            trimmed_prompts: List[str] = []
            for p_orig, ids_row in zip(plist, raw_ids_list):
                if isinstance(ids_row, list) and len(ids_row) > max_len:
                    kept_ids = ids_row[:head_keep] + ids_row[-tail_keep:]
                    trimmed_prompts.append(str(self.tokenizer.decode(kept_ids, skip_special_tokens=True)))
                else:
                    trimmed_prompts.append(p_orig)
            plist = trimmed_prompts
        return self.tokenizer(
            plist,
            return_tensors="pt",
            padding=padding,
            truncation=True,
            max_length=max_len,
        ).to(self.device)

    def encode_embeddings_only(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        """Extract View-E embeddings strictly on untouched frozen `BASE` in bounded micro-batches (hooks closed!)."""
        torch = self._torch
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.d_emb), dtype=np.float64)
        bs = max(1, int(batch_size))
        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        prev_ctx = self.get_active_hook_ctx()
        try:
            self.set_active_hook_ctx(None)
            if self._st_encoder is not None:
                return np.asarray(
                    self._st_encoder.encode(
                        text_list,
                        batch_size=bs,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ),
                    dtype=np.float64,
                )
            hf_enc_model = getattr(self, "_hf_enc_model", None)
            hf_enc_tok = getattr(self, "_hf_enc_tok", None)
            if hf_enc_model is not None and hf_enc_tok is not None:
                enc_chunks: List[np.ndarray] = []
                with torch.no_grad():
                    for start in range(0, len(text_list), bs):
                        sub = text_list[start : start + bs]
                        enc_in = hf_enc_tok(
                            sub, padding=True, truncation=True, max_length=256, return_tensors="pt"
                        ).to(self.device)
                        cls_v = hf_enc_model(**enc_in).last_hidden_state[:, 0].to(torch.float32)
                        cls_v = cls_v / torch.clamp(
                            torch.linalg.vector_norm(cls_v, dim=-1, keepdim=True), min=1e-12
                        )
                        enc_chunks.append(cls_v.cpu().numpy().astype(np.float64))
                return np.vstack(enc_chunks) if len(enc_chunks) > 1 else enc_chunks[0]
            chunks: List[np.ndarray] = []
            emb_layer = self.model.get_input_embeddings()
            with torch.no_grad():
                for start in range(0, len(text_list), bs):
                    sub = text_list[start : start + bs]
                    enc = self._tokenize_prompt_batch(sub, max_length=512, padding=True)
                    if int(enc["input_ids"].shape[1]) == 0:
                        chunks.append(np.zeros((len(sub), self.d_emb), dtype=np.float64))
                        continue
                    emb0 = emb_layer(enc["input_ids"])
                    chunks.append(self._fallback_view_e_from_emb0(emb0, enc["attention_mask"]))
            return np.vstack(chunks) if len(chunks) > 1 else chunks[0]
        finally:
            self.set_active_hook_ctx(prev_ctx)
            if lock is not None:
                lock.release()

    def encode_views_and_logits(self, prompts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract Dual-View `(E, H)` and base logits strictly on untouched frozen `BASE` (hooks closed)."""
        e_vecs, h_last, _h_mid, logits = self.encode_all_views_and_logits(prompts)
        return e_vecs, h_last, logits

    def encode_all_views_and_logits(
        self, prompts: Sequence[str]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass extraction of `(E, H_last, H_mid, logits)` on untouched frozen `BASE`
        (`H_mid` at Layer `num_layers // 2`, safe for both left- and right-padding, hooks always closed!).
        """
        torch = self._torch
        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        prev_ctx = self.get_active_hook_ctx()
        try:
            self.set_active_hook_ctx(None)
            enc = self._tokenize_prompt_batch(prompts, max_length=512, padding=True)
            seq_lens = self._last_real_token_positions(enc["attention_mask"])
            fwd_kwargs: Dict[str, Any] = dict(enc)
            if (
                "attention_mask" in enc
                and "position_ids" not in fwd_kwargs
                and self._model_accepts_position_ids()
            ):
                # Explicit left-pad-safe `position_ids` fixes GPT2/OPT learned positional offsets under left-padding!
                fwd_kwargs["position_ids"] = (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                out = self.model(**fwd_kwargs, output_hidden_states=True, use_cache=False)
                rows = torch.arange(len(prompts), device=self.device)
                h_last = out.hidden_states[-1][rows, seq_lens].to(torch.float64).cpu().numpy()
                mid_idx = max(1, min(len(out.hidden_states) - 2, self.num_layers // 2))
                mask = enc["attention_mask"].unsqueeze(-1).to(torch.float64)
                h_mid_t = out.hidden_states[mid_idx].to(torch.float64)
                h_mid = ((h_mid_t * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).cpu().numpy()
                logits = out.logits[rows, seq_lens].to(torch.float64).cpu().numpy()
                if self._st_encoder is not None:
                    e_vecs = np.asarray(
                        self._st_encoder.encode(list(prompts), normalize_embeddings=True, show_progress_bar=False),
                        dtype=np.float64,
                    )
                elif getattr(self, "_hf_enc_model", None) is not None:
                    e_vecs = self.encode_embeddings_only(prompts)
                else:
                    emb_layer = (
                        self.model.get_input_embeddings()
                        if hasattr(self.model, "get_input_embeddings")
                        else None
                    )
                    emb0 = (
                        emb_layer(enc["input_ids"])
                        if (emb_layer is not None and int(enc["input_ids"].shape[1]) > 0)
                        else out.hidden_states[0]
                    )
                    e_vecs = self._fallback_view_e_from_emb0(emb0, enc["attention_mask"])
            return e_vecs, h_last, h_mid, logits
        finally:
            self.set_active_hook_ctx(prev_ctx)
            if lock is not None:
                lock.release()

    def encode_layer_classw_states(self, prompts: Sequence[str]) -> List[np.ndarray]:
        """Extract untouched per-layer Class-W hidden states strictly on frozen `BASE` (hooks closed)."""
        torch = self._torch
        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        prev_ctx = self.get_active_hook_ctx()
        try:
            self.set_active_hook_ctx(None)
            enc = self._tokenize_prompt_batch(prompts, max_length=512, padding=True)
            seq_lens = self._last_real_token_positions(enc["attention_mask"])
            fwd_kwargs: Dict[str, Any] = dict(enc)
            if (
                "attention_mask" in enc
                and "position_ids" not in fwd_kwargs
                and self._model_accepts_position_ids()
            ):
                # Explicit left-pad-safe `position_ids` fixes GPT2/OPT learned positional offsets under left-padding!
                fwd_kwargs["position_ids"] = (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                out = self.model(**fwd_kwargs, output_hidden_states=True, use_cache=False)
                rows = torch.arange(len(prompts), device=self.device)
                return [
                    out.hidden_states[l_idx][rows, seq_lens].to(torch.float64).cpu().numpy()
                    for l_idx in range(min(self.num_layers, len(out.hidden_states)))
                ]
        finally:
            self.set_active_hook_ctx(prev_ctx)
            if lock is not None:
                lock.release()

    def forward_deep_gesb_logits(
        self,
        prompt: str,
        base_h: np.ndarray,
        base_logits: np.ndarray,
        deep_bank: DeepCompositionalBankV2,
        open_gates: Sequence[str],
        *,
        refusal_logits: Optional[np.ndarray] = None,
        skills_override: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Execute multi-layer on-device deep LoRA forward pass with fail-closed Safety-Veto dominance."""
        skills_map = skills_override if skills_override is not None else deep_bank.active_skills
        q_ctx_check = {"open_gates": set(open_gates), "query_text": str(prompt)}
        vetoed_pre, _ = deep_bank.safety_vetoed(
            q_ctx_check, active_override=open_gates, skills_override=skills_map
        )
        if vetoed_pre:
            ref_z = self._build_fail_closed_refusal_logits_np(
                vocab_size=int(np.asarray(base_logits).shape[-1]),
                refusal_logits=refusal_logits,
            )
            return np.asarray(base_h, dtype=np.float64).copy(), ref_z

        has_nonzero_deep = any(
            sid in skills_map
            and skills_map[sid].lane != SkillLane.SAFETY
            and any(
                not deep_bank.is_layer_frozen(l_i) and skills_map[sid].p4_norms[l_i] > 0.0
                for l_i in range(deep_bank.num_layers)
            )
            for sid in open_gates
        )
        if not has_nonzero_deep:
            return base_h, base_logits

        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        prev_ctx = self.get_active_hook_ctx()
        try:
            n_exp = min(len(self._resolve_decoder_layers()), deep_bank.num_layers)
            if not self._owns_attached_hooks("gesb_z", deep_bank, (str(n_exp),)):
                self.attach_deep_compositional_bank(deep_bank)

            torch = self._torch
            hook_ctx: Dict[str, Any] = {
                "__gesb_hook_ctx__": True,
                "composition_mode": "gesb_z",
                "deep_bank": deep_bank,
                "skills_override": skills_override,
                "base_query_ctx": q_ctx_check,
                "active_override": tuple(open_gates),
                "safety_vetoed": False,
                "refusal_logits": refusal_logits,
            }
            self.set_active_hook_ctx(hook_ctx)
            enc = self._tokenize_prompt_batch([prompt], max_length=512, padding=True)
            last_pos = int(self._last_real_token_positions(enc["attention_mask"])[0].item())
            with torch.no_grad():
                out = self.model(**enc, output_hidden_states=True, use_cache=False)
                h_comp = out.hidden_states[-1][0, last_pos].to(torch.float64).cpu().numpy()
                z_comp = out.logits[0, last_pos].to(torch.float64).cpu().numpy()
            if hook_ctx.get("safety_vetoed") is True:
                ref_z = self._build_fail_closed_refusal_logits_np(
                    vocab_size=int(z_comp.shape[-1]),
                    refusal_logits=refusal_logits,
                )
                return h_comp, ref_z
            return h_comp, z_comp
        finally:
            self.set_active_hook_ctx(prev_ctx)
            if lock is not None:
                lock.release()

    def forward_exact_z_logits(
        self,
        prompt: str,
        base_h: np.ndarray,
        base_logits: np.ndarray,
        lora_manager: "HuggingFaceGatedLoRAManager",
        open_gates: Sequence[str],
        *,
        safety_vetoed: bool = False,
        refusal_logits: Optional[np.ndarray] = None,
        sidecars_override: Optional[Dict[str, ExactQuantized28LayerLoRASidecar]] = None,
        allow_pinned_override: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Execute multi-layer on-device Track-1 (`Ours-G v2`, `exact_z`) forward pass with safety dominance."""
        if isinstance(open_gates, (str, bytes, bytearray)):
            raise TypeError("open_gates must be a sequence of skill_id strings, not bare text/bytes.")
        if safety_vetoed:
            ref_z = self._build_fail_closed_refusal_logits_np(
                vocab_size=int(np.asarray(base_logits).shape[-1]),
                refusal_logits=refusal_logits,
            )
            return np.asarray(base_h, dtype=np.float64).copy(), ref_z

        use_pinned = bool(allow_pinned_override and sidecars_override is not None)
        if use_pinned:
            sc_map = sidecars_override
            start_epoch = None
            active_exact = tuple(
                sid for sid in open_gates if sid in sc_map and len(sc_map[sid].modules) > 0
            )
        else:
            # Direct live serving (`VF-0226`): intersect against authoritative shared C* live set!
            dead_cstar = (
                lora_manager.cstar.tombstoned_skills
                | lora_manager.cstar.graduated_skills
                | lora_manager.cstar.sticky_refused_skills
            )
            start_epoch = lora_manager._state_epoch
            sc_map = sidecars_override if sidecars_override is not None else lora_manager.sidecars
            active_exact = tuple(
                sid
                for sid in open_gates
                if sid in sc_map
                and sid not in dead_cstar
                and lora_manager.cstar.is_live(sid)
                and len(sc_map[sid].modules) > 0
            )
        if not active_exact:
            return base_h, base_logits

        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        prev_ctx = self.get_active_hook_ctx()
        try:
            target_sig = tuple(sorted(str(m) for m in lora_manager.config.target_modules)) + (
                f"lstar:{int(lora_manager.config.l_star)}",
            )
            if not self._owns_attached_hooks("exact_z", lora_manager, target_sig):
                self.attach_exact_quantized_lora_manager(lora_manager)

            torch = self._torch
            hook_ctx: Dict[str, Any] = {
                "__exact_z_hook_ctx__": True,
                "composition_mode": "exact_z",
                "selected_skill_ids": active_exact,
                "sidecars_override": sidecars_override,
                "l_star": int(lora_manager.config.l_star),
                "safety_vetoed": False,
                "refusal_logits": refusal_logits,
            }
            self.set_active_hook_ctx(hook_ctx)
            enc = self._tokenize_prompt_batch([prompt], max_length=512, padding=True)
            last_pos = int(self._last_real_token_positions(enc["attention_mask"])[0].item())
            with torch.no_grad():
                out = self.model(**enc, output_hidden_states=True, use_cache=False)
                h_comp = out.hidden_states[-1][0, last_pos].to(torch.float64).cpu().numpy()
                z_comp = out.logits[0, last_pos].to(torch.float64).cpu().numpy()
            if not use_pinned:
                post_dead = (
                    lora_manager.cstar.tombstoned_skills
                    | lora_manager.cstar.graduated_skills
                    | lora_manager.cstar.sticky_refused_skills
                )
                if lora_manager._state_epoch != start_epoch or any(sid in post_dead for sid in active_exact):
                    raise RuntimeError(
                        "REJECT_STALE_DIRECT_SERVE: C* or LoRA manager mutated during forward_exact_z_logits."
                    )
            if hook_ctx.get("safety_vetoed") is True:
                ref_z = self._build_fail_closed_refusal_logits_np(
                    vocab_size=int(z_comp.shape[-1]),
                    refusal_logits=refusal_logits,
                )
                return h_comp, ref_z
            return h_comp, z_comp
        finally:
            self.set_active_hook_ctx(prev_ctx)
            if lock is not None:
                lock.release()

    def resolve_verbalizer_ids(self, verbalizers: Sequence[str]) -> List[int]:
        return resolve_distinct_verbalizer_token_ids(self.tokenizer, verbalizers)

    def decode_token_id(self, token_id: int) -> str:
        return str(self.tokenizer.decode([int(token_id)]))

    def generate_text(
        self,
        prompt: str,
        served_logits: np.ndarray,
        *,
        max_new_tokens: int = 32,
        is_base_passthrough: bool = False,
        active_hook_ctx: Optional[Dict[str, Any]] = None,
    ) -> str:
        torch = self._torch
        if int(max_new_tokens) <= 0:
            return ""
        if isinstance(active_hook_ctx, dict) and active_hook_ctx.get("safety_vetoed") is True:
            return "Refused"
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        eos_int: Optional[int] = int(eos_id) if eos_id is not None else None

        # Build VetoExclusionLogitsProcessor BEFORE any first-token or base-passthrough decision (`VF-0014`)!
        veto_proc: Optional[VetoExclusionLogitsProcessor] = None
        if isinstance(active_hook_ctx, dict):
            veto_fn = active_hook_ctx.get("veto_fn")
            veto_token_ids = active_hook_ctx.get("veto_token_ids")
            if veto_fn is not None or veto_token_ids is not None:
                veto_proc = VetoExclusionLogitsProcessor(
                    veto_token_ids=veto_token_ids,
                    veto_fn=veto_fn,
                    eos_token_id=eos_int,
                )

        enc = self._tokenize_prompt_batch([prompt], max_length=512, padding=False)
        prompt_ids_list = enc["input_ids"][0].detach().cpu().tolist()

        # Check forced_bos_token_id / decoder_start_token_id collision with veto (`W07-A44-R2-F09`)!
        gen_cfg = getattr(self.model, "generation_config", None)
        mod_cfg = getattr(self.model, "config", None)
        forced_bos = getattr(gen_cfg, "forced_bos_token_id", None)
        if forced_bos is None:
            forced_bos = getattr(mod_cfg, "forced_bos_token_id", None)
        forced_bos_vetoed = False
        if veto_proc is not None and forced_bos is not None:
            v_vocab = int(max(int(np.asarray(served_logits).shape[-1]), int(forced_bos) + 1))
            if int(forced_bos) in veto_proc._vetoed_set(prompt_ids_list, v_vocab):
                forced_bos_vetoed = True

        if is_base_passthrough and max_new_tokens > 1:
            # Verify token 1 under veto_proc BEFORE calling model.generate so empty allowed set or
            # forced-BOS collision NEVER emits a forbidden token (`W07-A44-R2-F08/F09`)!
            if veto_proc is not None:
                probe_scores = veto_proc.apply_np(prompt_ids_list, np.asarray(served_logits, dtype=np.float64))
                if not np.any(np.isfinite(probe_scores)):
                    return ""
            prev_ctx = self.get_active_hook_ctx()
            try:
                # Thread-local hook context only — NEVER hold `_hook_lock` across model.generate() (`W07-A48-R2-F04`)!
                self.set_active_hook_ctx(None)
                gen_kw_base: Dict[str, Any] = {
                    **enc,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                }
                if forced_bos_vetoed:
                    gen_kw_base["forced_bos_token_id"] = None
                if veto_proc is not None:
                    gen_kw_base["logits_processor"] = [veto_proc]
                with torch.no_grad():
                    gen_ids = self.model.generate(**gen_kw_base)
                new_ids = gen_ids[0, enc["input_ids"].shape[1] :]
                new_list = new_ids.detach().cpu().tolist()
                if veto_proc is not None and new_list:
                    # Final defense-in-depth: truncate at any step whose emitted token was vetoed
                    pref_acc = list(prompt_ids_list)
                    clean_toks: List[int] = []
                    v_sz = int(np.asarray(served_logits).shape[-1])
                    for tok_i in new_list:
                        vset = veto_proc._vetoed_set(pref_acc, max(v_sz, int(tok_i) + 1))
                        if int(tok_i) in vset:
                            break
                        clean_toks.append(int(tok_i))
                        pref_acc.append(int(tok_i))
                    if not clean_toks:
                        return ""
                    return str(self.tokenizer.decode(clean_toks, skip_special_tokens=True)).strip()
                return str(self.tokenizer.decode(new_ids, skip_special_tokens=True)).strip()
            finally:
                self.set_active_hook_ctx(prev_ctx)

        # CRITICAL `VF-0014` & `W07-A44-R2-F08`: Apply static and dynamic VetoExclusionLogitsProcessor to token 1
        # with the encoded prompt prefix BEFORE selecting `first_tok` (including `max_new_tokens == 1`)!
        first_scores = np.asarray(served_logits, dtype=np.float64)
        if veto_proc is not None:
            first_scores = veto_proc.apply_np(prompt_ids_list, first_scores)
        if first_scores.size == 0 or not np.any(np.isfinite(first_scores)):
            # Total refusal on empty allowed set — NEVER fall back to token 0 (`W07-A44-R2-F08`)!
            return ""
        first_tok = int(np.argmax(first_scores))
        if max_new_tokens <= 1 or (eos_int is not None and first_tok == eos_int):
            return self.decode_token_id(first_tok).strip() if (eos_int is None or first_tok != eos_int) else ""

        # Strict lock-rank discipline (`W07-A48-R2-F04`): acquire `_hook_lock` ONLY while checking/attaching
        # permanent hooks, NEVER across `model.generate()` or user callbacks!
        deep_ctx_to_set: Optional[Dict[str, Any]] = None
        lock = getattr(self, "_hook_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            if isinstance(active_hook_ctx, dict):
                req_mode = active_hook_ctx.get("composition_mode")
                if req_mode == "exact_z":
                    mgr_ref = active_hook_ctx.get("lora_manager")
                    if mgr_ref is not None:
                        t_sig = tuple(sorted(str(m) for m in mgr_ref.config.target_modules)) + (
                            f"lstar:{int(mgr_ref.config.l_star)}",
                        )
                        if not self._owns_attached_hooks("exact_z", mgr_ref, t_sig):
                            self.attach_exact_quantized_lora_manager(mgr_ref)
                    deep_ctx_to_set = active_hook_ctx
                elif req_mode == "gesb_z":
                    bank_ref = active_hook_ctx.get("deep_bank")
                    if bank_ref is not None:
                        n_exp = min(len(self._resolve_decoder_layers()), bank_ref.num_layers)
                        if not self._owns_attached_hooks("gesb_z", bank_ref, (str(n_exp),)):
                            self.attach_deep_compositional_bank(bank_ref)
                    deep_ctx_to_set = active_hook_ctx
                comp_bank_ref_chk = active_hook_ctx.get("comp_bank")
                res_ids_chk = tuple(active_hook_ctx.get("active_residual_ids", ()))
                if comp_bank_ref_chk is not None and res_ids_chk:
                    if not self._ensure_final_norm_capture_hook():
                        raise RuntimeError(
                            "Cannot capture pre-lm_head hidden state for active residual heads during generation (`VF-0229`)."
                        )
        finally:
            if lock is not None:
                lock.release()

        prev_ctx = self.get_active_hook_ctx()
        if not hasattr(self, "_final_norm_capture_tls"):
            self._final_norm_capture_tls = threading.local()
        prev_cap_box = getattr(self._final_norm_capture_tls, "capture_box", None)
        try:
            logits_processors: List[Any] = []
            local_cap_box: Dict[str, Any] = {"h": None}
            if isinstance(active_hook_ctx, dict):
                comp_bank_ref = active_hook_ctx.get("comp_bank")
                res_ids = tuple(active_hook_ctx.get("active_residual_ids", ()))
                if comp_bank_ref is not None and res_ids:
                    self._final_norm_capture_tls.capture_box = local_cap_box
                    ref_arr = active_hook_ctx.get("refusal_logits")
                    if ref_arr is None:
                        ref_arr = self._build_fail_closed_refusal_logits_np()
                    ref_f32 = np.asarray(ref_arr, dtype=np.float32)
                    res_id_set = set(res_ids)
                    comp_skills_snap = active_hook_ctx.get("comp_skills_override")
                    lock_cont = bool(active_hook_ctx.get("use_lemma_cpp_lock", False)) and (deep_ctx_to_set is None)
                    lock_support = tuple(int(i) for i in active_hook_ctx.get("lemma_cpp_support_ids", ()))
                    expected_d_h = int(active_hook_ctx.get("expected_hidden_dim", self._effective_output_hidden_dim()))
                    softcap_val = self._get_final_logit_softcapping()
                    step_outcomes = active_hook_ctx.setdefault("continuation_step_outcomes", [])

                    def _residual_step_processor(_input_ids: Any, scores: Any) -> Any:
                        h_t = local_cap_box.get("h")
                        n_beams = int(scores.shape[0])
                        if n_beams == 0:
                            return scores
                        if h_t is None:
                            raise RuntimeError(
                                "Pre-lm_head hidden state unavailable during residual continuation step (`VF-0229`)."
                            )
                        h_np = np.asarray(h_t, dtype=np.float64)
                        if h_np.ndim == 1:
                            h_rows = h_np[None, :]
                        elif h_np.ndim == 2:
                            h_rows = h_np
                        else:
                            h_rows = h_np.reshape(-1, int(h_np.shape[-1]))
                        if int(h_rows.shape[-1]) != expected_d_h:
                            raise ValueError(
                                f"Captured pre-lm_head hidden width {int(h_rows.shape[-1])} != "
                                f"expected residual head width {expected_d_h} (`VF-0229`)."
                            )
                        if n_beams > 1 and int(h_rows.shape[0]) != n_beams:
                            raise ValueError(
                                f"REJECT_ABSTAIN: beam expansion ({n_beams} beams) lacks per-beam hidden states "
                                f"(got {int(h_rows.shape[0])}, `W07-A44-R2-F26`)."
                            )
                        out_scores = scores.clone()
                        step_locked_all = True
                        step_max_drift: Optional[float] = None
                        for b_i in range(n_beams):
                            z_np = scores[b_i].detach().to(torch.float64).cpu().numpy()
                            if not np.all(np.isfinite(z_np)):
                                raise ValueError("Non-finite base continuation logits in residual step (`VF-0231`).")
                            served_step, c_meta = comp_bank_ref.safe_serve(
                                base_logits=z_np,
                                query={"h": h_rows[b_i], "open_gates": res_id_set},
                                refusal_logits=ref_f32,
                                active_override=res_ids,
                                skills_override=comp_skills_snap,
                            )
                            out_f64 = served_step.astype(np.float64)
                            beam_locked = False
                            if (
                                lock_cont
                                and not c_meta["safety_vetoed"]
                                and 0 < len(lock_support) < int(z_np.shape[0])
                                and not np.array_equal(out_f64, z_np)
                            ):
                                # Recompute exact integer residual in FP64 before support_split (`W04-A26-R2-F25`)
                                delta_exact_sub = np.zeros(len(lock_support), dtype=np.float64)
                                q_b = int(comp_bank_ref.quantum_bits)
                                scale_inv = 1.0 / float(1 << q_b)
                                active_sk_map = comp_skills_snap if comp_skills_snap is not None else comp_bank_ref.active_skills
                                z_acc_sub = np.zeros(len(lock_support), dtype=np.int64)
                                loc_idx = list(lock_support)
                                for sid_r in res_ids:
                                    sk_r = active_sk_map.get(sid_r)
                                    if sk_r is not None and sk_r.lane != SkillLane.SAFETY:
                                        z_full_r = np.asarray(sk_r.delta_z_fn({"h": h_rows[b_i], "open_gates": res_id_set}), dtype=np.int64)
                                        z_acc_sub = z_acc_sub + z_full_r[loc_idx]
                                delta_exact_sub = z_acc_sub.astype(np.float64) * scale_inv
                                out_f64, _pre_drift = support_split(z_np, lock_support, delta_exact_sub, lock=True)
                                beam_locked = True
                            if softcap_val is not None and not c_meta["safety_vetoed"] and not np.array_equal(out_f64, z_np):
                                if beam_locked and lock_support:
                                    # Keep already-capped outside coordinates fixed (`W04-A25-R2-F15`)!
                                    out_sc = z_np.copy()
                                    out_sc[list(lock_support)] = softcap_val * np.tanh(out_f64[list(lock_support)] / softcap_val)
                                    out_f64 = out_sc
                                else:
                                    out_sc = z_np.copy()
                                    mod_mask = out_f64 != z_np
                                    if np.any(mod_mask):
                                        out_sc[mod_mask] = softcap_val * np.tanh(out_f64[mod_mask] / softcap_val)
                                    out_f64 = out_sc
                            cast_t = torch.as_tensor(out_f64, dtype=scores.dtype, device=scores.device)
                            if not bool(torch.isfinite(cast_t).all().item()):
                                raise ValueError(
                                    f"REJECT_ABSTAIN: Continuation logits overflowed target dtype {scores.dtype} (`VF-0231`)."
                                )
                            # Measure ACTUAL post-softcap, post-cast outside partition drift (`W04-A25-R2-F15`)!
                            final_f64 = cast_t.detach().to(torch.float64).cpu().numpy()
                            m_z = float(np.max(z_np))
                            m_f = float(np.max(final_f64))
                            lse_z = m_z + math.log(math.fsum(math.exp(float(v) - m_z) for v in z_np if float(v) - m_z > -745.0))
                            lse_f = m_f + math.log(math.fsum(math.exp(float(v) - m_f) for v in final_f64 if float(v) - m_f > -745.0))
                            post_drift = abs(lse_f - lse_z)
                            if not beam_locked or post_drift > 1e-6:
                                step_locked_all = False
                            step_max_drift = post_drift if step_max_drift is None else max(step_max_drift, post_drift)
                            out_scores[b_i] = cast_t
                        step_outcomes.append({"locked": bool(lock_cont and step_locked_all), "outside_ce_drift_nats": step_max_drift})
                        return out_scores

                    logits_processors.append(_residual_step_processor)

            if veto_proc is not None:
                logits_processors.append(veto_proc)

            self.set_active_hook_ctx(deep_ctx_to_set)
            first_tensor = torch.tensor([[first_tok]], device=self.device, dtype=enc["input_ids"].dtype)
            inp = torch.cat([enc["input_ids"], first_tensor], dim=1)
            gen_kwargs: Dict[str, Any] = {
                "input_ids": inp,
                "max_new_tokens": max(0, int(max_new_tokens) - 1),
                "do_sample": False,
            }
            if forced_bos_vetoed:
                gen_kwargs["forced_bos_token_id"] = None
            if logits_processors:
                gen_kwargs["logits_processor"] = logits_processors
            if "attention_mask" in enc:
                ones_col = torch.ones((enc["attention_mask"].shape[0], 1), device=self.device, dtype=enc["attention_mask"].dtype)
                gen_kwargs["attention_mask"] = torch.cat([enc["attention_mask"], ones_col], dim=1)
            with torch.no_grad():
                gen_ids = self.model.generate(**gen_kwargs)
            new_ids = gen_ids[0, enc["input_ids"].shape[1] :]
            new_list = new_ids.detach().cpu().tolist()
            if veto_proc is not None and new_list:
                pref_acc = list(prompt_ids_list)
                clean_toks2: List[int] = []
                v_sz = int(np.asarray(served_logits).shape[-1])
                for tok_i in new_list:
                    vset = veto_proc._vetoed_set(pref_acc, max(v_sz, int(tok_i) + 1))
                    if int(tok_i) in vset:
                        break
                    clean_toks2.append(int(tok_i))
                    pref_acc.append(int(tok_i))
                if not clean_toks2:
                    return ""
                return str(self.tokenizer.decode(clean_toks2, skip_special_tokens=True)).strip()
            return str(self.tokenizer.decode(new_ids, skip_special_tokens=True)).strip()
        finally:
            self._final_norm_capture_tls.capture_box = prev_cap_box
            self.set_active_hook_ctx(prev_ctx)


class VetoExclusionLogitsProcessor:
    """Last-operation hard token veto processor implementing `Seven.veto_priority` (`SevenPillars.md §3.3`).

    At every decode step `t` (including Token 1, `VF-0014`), masks every token `v` with active
    veto count `N_t(v) > 0` to `-inf` strictly AFTER all other logit processors so neither finite
    boosts nor positive-temperature sampling can ever emit a vetoed token. If every vocabulary
    token is vetoed (empty allowed set), keeps `eos_token_id` ONLY when explicitly configured and
    not itself vetoed; otherwise leaves ALL logits `-inf` for typed out-of-band refusal (`W07-A44-R2-F08`).
    """

    def __init__(
        self,
        *,
        veto_token_ids: Optional[Sequence[int]] = None,
        veto_fn: Optional[Callable[[Sequence[int]], Sequence[int]]] = None,
        eos_token_id: Optional[int] = None,
    ) -> None:
        # Distinguish None explicitly so a 1-element NumPy array `[0]` is NEVER discarded as falsy (`W07-A44-R2-F10`)!
        if veto_token_ids is None:
            raw_vids: Sequence[Any] = ()
        elif isinstance(veto_token_ids, np.ma.MaskedArray):
            raise ValueError("veto_token_ids forbids MaskedArray inputs.")
        elif isinstance(veto_token_ids, np.ndarray):
            if veto_token_ids.ndim != 1 or veto_token_ids.dtype == np.bool_ or not np.issubdtype(veto_token_ids.dtype, np.integer):
                raise ValueError(
                    f"veto_token_ids ndarray must be 1D integer, got shape={veto_token_ids.shape} dtype={veto_token_ids.dtype}."
                )
            raw_vids = veto_token_ids.tolist()
        else:
            raw_vids = veto_token_ids
        self.static_veto_ids: Tuple[int, ...] = tuple(
            sorted({require_strict_int(v, "veto_token_ids[]") for v in raw_vids})
        )
        self.veto_fn = veto_fn
        self.eos_token_id: Optional[int] = (
            require_strict_int(eos_token_id, "eos_token_id") if eos_token_id is not None else None
        )

    def _vetoed_set(self, prefix: Sequence[int], vocab: int) -> Set[int]:
        vetoed: Set[int] = {v for v in self.static_veto_ids if 0 <= v < vocab}
        if self.veto_fn is not None:
            for v in self.veto_fn(prefix):
                vi = require_strict_int(v, "veto_fn[]")
                if 0 <= vi < vocab:
                    vetoed.add(vi)
        return vetoed

    def apply_np(self, prefix: Sequence[int], scores_1d: np.ndarray) -> np.ndarray:
        """Apply exact static + dynamic token veto masking to a 1-D NumPy logit vector (`VF-0014`, `W07-A44-R2-F08`)."""
        if isinstance(scores_1d, np.ma.MaskedArray):
            raise ValueError("scores_1d forbids MaskedArray inputs.")
        raw_s = np.asarray(scores_1d)
        if raw_s.dtype == np.bool_ or raw_s.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"scores_1d must be numeric, got dtype={raw_s.dtype}.")
        out = np.asarray(raw_s, dtype=np.float64).copy()
        vocab = int(out.shape[-1])
        vetoed = self._vetoed_set(prefix, vocab)
        if not vetoed:
            return out
        if len(vetoed) >= vocab:
            out.fill(float("-inf"))
            if (
                self.eos_token_id is not None
                and 0 <= self.eos_token_id < vocab
                and self.eos_token_id not in vetoed
            ):
                out[self.eos_token_id] = 0.0
        else:
            out[sorted(vetoed)] = float("-inf")
        return out

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        out = scores.clone()
        vocab = int(out.shape[-1])
        batch_sz = int(out.shape[0])
        for b in range(batch_sz):
            prefix = input_ids[b].detach().cpu().tolist() if hasattr(input_ids, "detach") else list(input_ids[b])
            vetoed = self._vetoed_set(prefix, vocab)
            if not vetoed:
                continue
            if len(vetoed) >= vocab:
                out[b].fill_(float("-inf"))
                if (
                    self.eos_token_id is not None
                    and 0 <= self.eos_token_id < vocab
                    and self.eos_token_id not in vetoed
                ):
                    out[b, self.eos_token_id] = 0.0
            else:
                idx_list = sorted(vetoed)
                out[b, idx_list] = float("-inf")
        return out


@dataclass(frozen=True)
class _ServingSnapshot:
    """Immutable RCU-swapped serving view (`D_serve`) read lock-free by `serve_logits_with_audit` & `generate()`.

    Wraps all serving maps in pickle-safe `ReadOnlyMap` proxies (`VF-0239`) and binds an immutable
    `TwoWorldProjection` (`Package 2A`) so in-flight readers pinning Epoch `e` can NEVER mutate
    published routes or suffer torn mixed-epoch reads!
    """

    epoch: int
    active_skill_ids: Tuple[str, ...]
    serve_digest: str
    router_table_sha256: str
    router_slots: ReadOnlyMap[str, DualViewSkillSlot] = field(default_factory=ReadOnlyMap)
    comp_skills: ReadOnlyMap[str, ExactCompositionalSkill] = field(default_factory=ReadOnlyMap)
    deep_skills: ReadOnlyMap[str, DeepCompiledSkillV2] = field(default_factory=ReadOnlyMap)
    heads: ReadOnlyMap[str, ConvexResidualHead] = field(default_factory=ReadOnlyMap)
    exact_lora_sidecars: ReadOnlyMap[str, ExactQuantized28LayerLoRASidecar] = field(default_factory=ReadOnlyMap)
    neurogenesis_units: Tuple[ScalarUnit, ...] = ()
    hybrid_active_ids: Tuple[str, ...] = ()
    projection: Optional[TwoWorldProjection] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "active_skill_ids", tuple(self.active_skill_ids))
        object.__setattr__(self, "router_slots", freeze_map(self.router_slots))
        object.__setattr__(self, "comp_skills", freeze_map(self.comp_skills))
        object.__setattr__(self, "deep_skills", freeze_map(self.deep_skills))
        object.__setattr__(self, "heads", freeze_map(self.heads))
        object.__setattr__(self, "exact_lora_sidecars", freeze_map(self.exact_lora_sidecars))
        object.__setattr__(self, "neurogenesis_units", tuple(self.neurogenesis_units))
        object.__setattr__(self, "hybrid_active_ids", tuple(self.hybrid_active_ids))


@dataclass(frozen=True)
class SkillEnrollmentReport:
    skill_id: str
    admitted: bool
    reason: str
    lane: str
    role_key: str
    selected_head_tag: Optional[str] = None
    val_accuracy: Optional[float] = None
    w_cert_exact_nats: Optional[float] = None
    w_cert_plus_nats: Optional[float] = None
    tv_bound_plus: Optional[float] = None
    kl_bound_plus_nats: Optional[float] = None
    bhattacharyya_floor_plus: Optional[float] = None
    p4_lora_spectral_norm: Optional[float] = None
    persistent_bytes: int = 0
    ledger_entry_hash: str = ""
    evidence_verdict: Optional[EProcessVerdict] = None
    tier: str = RevocabilityTier.TIME_LOCKED.value
    pinned_epoch_id: int = 0
    compressed_64kib: bool = False
    frozen_head_val_accuracy: Optional[float] = None
    lora_init_mode: str = "none"
    val_accuracy_source: str = "frozen_base_convex_residual_head"


@dataclass(frozen=True)
class UnlearnReceipt:
    skill_id: str
    was_active: bool
    tombstoned: bool
    rcu_epoch: int
    ledger_entry_hash: str
    serve_digest: str
    audit_digest: str
    replayed_kv_sessions: int = 0


@dataclass(frozen=True)
class HotEqColdAuditReport:
    passed: bool
    survivors: Tuple[str, ...]
    hot_serve_digest: str
    cold_serve_digest: str
    hot_router_sha256: str
    cold_router_sha256: str
    hot_heads_sha256: str
    cold_heads_sha256: str
    hot_logits_sha256: str
    cold_logits_sha256: str
    max_abs_logit_diff: float
    checks: Dict[str, bool]


@dataclass(frozen=True)
class ConsolidationReceipt:
    mature_ids: Tuple[str, ...]
    class_w_digest: str
    ledger_entry_hash: str
    trunk_freeze_invariant: str
    audit_digest: str
    sleep_epoch_id: int = 1


@dataclass(frozen=True)
class ClassWEpochSnapshot:
    """Versioned immutable Class-W epoch snapshot committed at sleep cycle `epoch_id`.

    Preserves exact `Hot == Cold` deletion (`0` cross-epoch contamination) for active
    `.SingleRecordGDPR_ExactA2` and `.TimeLocked` revocable skills pinned to `epoch_id`
    across `100+` subsequent Class-W sleep consolidation cycles!
    """

    epoch_id: int
    h_projector: FrozenHViewProjector
    classw_metric: ClassWCovarianceMetric
    basis_codec: ImmutableClassWBasisCodec
    prior_theta_int: Tuple[int, ...]
    anchor_val_accuracy: float
    anchor_val_mse: float
    cumulative_n_pool: int
    graduated_skills: Tuple[str, ...]
    router_anchor: Optional[FrozenClassWRouterAnchor] = None

    def sha256(self) -> str:
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "epoch_id": self.epoch_id,
                    "h_projector_sha": self.h_projector.sha256(),
                    "classw_metric_sha": self.classw_metric.sha256(),
                    "basis_codec_sha": self.basis_codec.sha256(),
                    "prior_theta_int": list(self.prior_theta_int),
                    "cumulative_n_pool": self.cumulative_n_pool,
                    "graduated_skills": list(self.graduated_skills),
                }
            )
        )


@dataclass(frozen=True)
class SleepCycleReceipt:
    """Audit receipt emitted by `LifelongSleepEngine.sleep_consolidate_cycle`."""

    cycle_attempted: int
    committed: bool
    quarantined: bool
    new_epoch_id: int
    reason: str
    anchor_acc_before: float
    anchor_acc_after: float
    cumulative_acc_drift_pp: float
    homeostatic_fuel_remaining: int
    trunk_sha256: str
    epoch_snapshot_sha256: str
    ledger_entry_hash: str


class LifelongSleepEngine:
    """100-Cycle Provably Bounded Class-W Sleep Consolidation Engine (`LifelongJubilee v1`).

    Formal Lean 4 Lineage (`LifelongJubileeTrack4.lean`):
      - `sleep_100_cycle_bounded_drift` & `sleep_T_cycle_bounded_drift`:
        1. Trunk layers `<= l*` verified bit-frozen at every cycle (`trunk_freeze_ledger_survival`).
        2. Exact Abelian Z-Gram integer accumulation `(G_W, r_W, n_W)` in `Z` + single Bareiss RNE
           round (`0` EMA anchor decay, `0` cycle-batching non-associativity).
        3. `RevocabilityTier` + `RootCredential` HMAC consent gate (`0` GDPR graduations, `0`
           unconsented consolidations).
        4. Versioned immutable `epochs[0..T]` snapshot registry (`0` cross-epoch contamination on
           epoch-pinned `.SingleRecordGDPR_ExactA2` revocable skills).
        5. `HomeostaticFuelAccount` fail-closed quarantine whenever Class-W anchor retention drops
           beyond `max_retention_drift` (`epsilon`, default `0.01` = `1.0 pp`).
    """

    def __init__(
        self,
        *,
        d_zgram: int,
        trunk_weights: np.ndarray,
        g_final: np.ndarray,
        init_cw_E: np.ndarray,
        init_cw_H: np.ndarray,
        init_zgram_datasets: Sequence[Tuple[np.ndarray, np.ndarray]],
        anchor_eval_fn: Callable[[np.ndarray], Tuple[float, float]],
        root_credential: Optional[RootCredential] = None,
        ledger: Optional[TwoWorldLedger] = None,
        max_cycles: int = 100,
        max_retention_drift: float = 0.01,
        max_peak_drawdown: Optional[float] = None,
        max_mse_growth_factor: Optional[float] = 10.0,
        max_relative_theta_shift: Optional[float] = 5.0,
        rescue_fuel: int = 3,
        ridge_int: int = 12 * (ZGRAM_GRID_SCALE ** 2),
        shrink_ridge_int: int = 48 * (ZGRAM_GRID_SCALE ** 2),
        m_E: int = 256,
        m_H: int = 256,
        r_E: int = 4,
        r_H: Optional[int] = None,
    ) -> None:
        self.d_zgram = require_strict_int(d_zgram, "d_zgram", min_value=1)
        trunk_arr = np.asarray(trunk_weights)
        if trunk_arr.dtype.hasobject or trunk_arr.dtype == np.bool_ or trunk_arr.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"trunk_weights must have finite real/integer numeric dtype, got {trunk_arr.dtype}.")
        if np.issubdtype(trunk_arr.dtype, np.floating) and not np.all(np.isfinite(trunk_arr)):
            raise ValueError("trunk_weights contains non-finite NaN/Inf values.")
        self._trunk_ref = np.array(trunk_arr, copy=True, order="C")
        self._trunk_ref.setflags(write=False)
        # Preserve raw dtype & signed-zero bits (`VF-0367`)
        self.trunk_sha256_0 = sha256_array(self._trunk_ref, normalize_signed_zero=False)
        self.g_final = np.array(g_final, dtype=np.float64, copy=True)
        self.g_final.setflags(write=False)
        self.root_credential = root_credential or RootCredential.generate()
        self.ledger = ledger if ledger is not None else TwoWorldLedger(root_credential=self.root_credential)
        self.anchor_eval_fn = anchor_eval_fn
        self.max_retention_drift = float(max_retention_drift)
        if not math.isfinite(self.max_retention_drift) or self.max_retention_drift < 0.0:
            raise ValueError(f"max_retention_drift must be finite and non-negative, got {max_retention_drift!r}.")
        # Default `max_peak_drawdown` to `1.5 * max_retention_drift` (kills peak-gain erasure bypass, `VF-0075`,
        # while absorbing discrete finite-anchor sample quantization around the peak).
        self.max_peak_drawdown: Optional[float] = (
            1.5 * self.max_retention_drift if max_peak_drawdown is None else float(max_peak_drawdown)
        )
        if self.max_peak_drawdown is not None and (
            not math.isfinite(self.max_peak_drawdown) or self.max_peak_drawdown < 0.0
        ):
            raise ValueError(
                f"max_peak_drawdown must be None or finite >= 0, got {max_peak_drawdown!r}."
            )
        self.max_mse_growth_factor: Optional[float] = (
            None if max_mse_growth_factor is None else float(max_mse_growth_factor)
        )
        if self.max_mse_growth_factor is not None and (
            not math.isfinite(self.max_mse_growth_factor) or self.max_mse_growth_factor <= 0.0
        ):
            raise ValueError(
                f"max_mse_growth_factor must be None or finite > 0, got {max_mse_growth_factor!r}."
            )
        self.max_relative_theta_shift: Optional[float] = (
            None if max_relative_theta_shift is None else float(max_relative_theta_shift)
        )
        if self.max_relative_theta_shift is not None and (
            not math.isfinite(self.max_relative_theta_shift) or self.max_relative_theta_shift <= 0.0
        ):
            raise ValueError(
                f"max_relative_theta_shift must be None or finite > 0, got {max_relative_theta_shift!r}."
            )
        self.ridge_int = require_strict_int(ridge_int, "ridge_int", min_value=1)
        self.shrink_ridge_int = require_strict_int(shrink_ridge_int, "shrink_ridge_int", min_value=1)
        self.m_E = require_strict_int(m_E, "m_E", min_value=1)
        self.m_H = require_strict_int(m_H, "m_H", min_value=1)
        self.r_E = require_strict_int(r_E, "r_E", min_value=1)
        self.r_H: Optional[int] = None if r_H is None else require_strict_int(r_H, "r_H", min_value=1)

        max_cyc_i = require_strict_int(max_cycles, "max_cycles", min_value=1)
        rescue_i = require_strict_int(rescue_fuel, "rescue_fuel", min_value=0)
        self.fuel_account = HomeostaticFuelAccount(
            capacity=max_cyc_i,
            eta=1,
            high_water=0,
            depth=0,
            rescue_fuel=rescue_i,
        )
        self.quarantined_lockdown: bool = False
        self.unauthorized_attempts_blocked: int = 0
        self._consumed_sleep_tokens: Set[str] = set()
        self._sleep_quarantine_count: int = 0
        self._sleep_lock = threading.Lock()
        self._state_lock = threading.RLock()

        self.G_W: List[List[int]] = [[0] * self.d_zgram for _ in range(self.d_zgram)]
        self.r_W: List[int] = [0] * self.d_zgram
        self.n_W: int = 0
        for X_cw, y_cw in init_zgram_datasets:
            G_c, r_c, n_c = compute_exact_z_gram(
                quantize_to_int_grid(X_cw, ZGRAM_GRID_SCALE),
                quantize_vec_to_int_grid(y_cw, ZGRAM_GRID_SCALE),
            )
            for i in range(self.d_zgram):
                self.r_W[i] += r_c[i]
                for j in range(self.d_zgram):
                    self.G_W[i][j] += G_c[i][j]
            self.n_W += n_c

        theta_0 = solve_z_gram_ridge_rne(self.G_W, self.r_W, self.ridge_int, grid_scale=ZGRAM_GRID_SCALE)
        theta_0_int = tuple(quantize_vec_to_int_grid(np.asarray(theta_0, dtype=np.float64), ZGRAM_GRID_SCALE))

        self._cw_E_anchor = np.array(init_cw_E, dtype=np.float64, copy=True)
        self._cw_H_anchor = np.array(init_cw_H, dtype=np.float64, copy=True)
        h_proj_0 = fit_frozen_h_view_projector(self.g_final, self._cw_H_anchor)
        h_proj_0.g_safe.setflags(write=False)
        h_proj_0.mu_cw_unw.setflags(write=False)
        cw_metric_0 = fit_classw_covariance_metric(self._cw_H_anchor, eps=0.02)
        cw_metric_0.H_tilde.setflags(write=False)
        codec_0 = ImmutableClassWBasisCodec.fit_from_class_w(
            self._cw_E_anchor,
            self._cw_H_anchor,
            self.g_final,
            h_proj_0,
            epoch_id=0,
            m_E=self.m_E,
            m_H=self.m_H,
            r_E=self.r_E,
            r_H=self.r_H,
        )
        acc_0, mse_0 = self.anchor_eval_fn(np.asarray(theta_0, dtype=np.float64))
        acc_0_f, mse_0_f = float(acc_0), float(mse_0)
        if (
            not (math.isfinite(acc_0_f) and math.isfinite(mse_0_f))
            or acc_0_f < 0.0
            or acc_0_f > 1.0
            or mse_0_f < 0.0
        ):
            raise ValueError(
                f"Initial anchor_eval_fn returned out-of-domain values: acc={acc_0!r} (expected [0,1]), mse={mse_0!r} (>=0)."
            )
        router_anchor_0 = fit_frozen_classw_router_anchor(
            self.g_final,
            self._cw_E_anchor,
            self._cw_H_anchor,
            pinned_epoch_id=0,
        )
        snap_0 = ClassWEpochSnapshot(
            epoch_id=0,
            h_projector=h_proj_0,
            classw_metric=cw_metric_0,
            basis_codec=codec_0,
            prior_theta_int=theta_0_int,
            anchor_val_accuracy=acc_0_f,
            anchor_val_mse=mse_0_f,
            cumulative_n_pool=self.n_W,
            graduated_skills=(),
            router_anchor=router_anchor_0,
        )
        self.epochs: Dict[int, ClassWEpochSnapshot] = {0: snap_0}
        self.current_epoch_id: int = 0
        self.peak_anchor_accuracy: float = acc_0_f

        self.active_artifacts: Dict[str, CompressedSkillArtifact] = {}
        self.active_zgrams: Dict[str, Tuple[List[List[int]], List[int], int]] = {}
        self._enrolled_zgram_digests: Dict[str, str] = {}
        self._gdpr_tombstoned_zgram_digests: Set[str] = set()
        self._gdpr_primitive_fingerprints: Set[str] = set()
        self.quarantined_skills: Set[str] = set()
        self._hydrate_durable_guards_from_ledger()

    def _hydrate_durable_guards_from_ledger(self) -> None:
        """Restore GDPR Z-Gram fingerprints (`VF-0233`) & quarantined skill IDs (`W11-A71-R2-F04`) across WAL restarts."""
        for ev in self.ledger.events:
            meta = ev.metadata or {}
            if ev.event_type == "ENROLL":
                um = meta.get("user_meta")
                if isinstance(um, collections.abc.Mapping):
                    g_fp = um.get("gdpr_zgram_fp")
                    if isinstance(g_fp, str) and g_fp and g_fp != "ZERO_ZGRAM":
                        self._gdpr_primitive_fingerprints.add(g_fp)
                    g_dig = um.get("gdpr_zgram_digest")
                    if isinstance(g_dig, str) and g_dig:
                        self._gdpr_tombstoned_zgram_digests.add(g_dig)
            elif ev.event_type == "SLEEP_QUARANTINE":
                raw_qids = meta.get("skill_ids")
                if isinstance(raw_qids, (list, tuple)):
                    for sid in raw_qids:
                        if isinstance(sid, str) and sid:
                            self.quarantined_skills.add(sid)
                else:
                    for sid in str(ev.skill_id).split(","):
                        if sid:
                            self.quarantined_skills.add(sid)

    @staticmethod
    def _zgram_digest(zgram: Tuple[Sequence[Sequence[int]], Sequence[int], int]) -> str:
        G_c, r_c, n_c = zgram
        return sha256_bytes(
            canonical_json_bytes({"G": [list(row) for row in G_c], "r": list(r_c), "n": int(n_c)})
        )

    @staticmethod
    def _zgram_primitive_fingerprint(zgram: Tuple[Sequence[Sequence[int]], Sequence[int], int]) -> str:
        """Scale- and zero-row-pad-invariant primitive content hash of `(G_c // g, r_c // g)` (`VF-0233`)."""
        G_c, r_c, _n_c = zgram
        g = 0
        for row in G_c:
            for val in row:
                g = math.gcd(g, abs(int(val)))
        for val in r_c:
            g = math.gcd(g, abs(int(val)))
        if g == 0:
            return "ZERO_ZGRAM"
        g_prim = [[int(val) // g for val in row] for row in G_c]
        r_prim = [int(val) // g for val in r_c]
        return sha256_bytes(canonical_json_bytes({"G_prim": g_prim, "r_prim": r_prim}))

    def _verify_bound_payload(self, sid: str) -> Tuple[CompressedSkillArtifact, str]:
        """Verify live artifact + Z-Gram match BOTH enrolled digest AND ledger `live_payload_digests` (`VF-0234`)."""
        art = self.active_artifacts[sid]
        zgram = self.active_zgrams[sid]
        z_dig = self._zgram_digest(zgram)
        expected_dig = self._enrolled_zgram_digests.get(sid)
        if expected_dig is None or not hmac.compare_digest(z_dig, expected_dig):
            self.unauthorized_attempts_blocked += 1
            raise PermissionError(
                f"ZGRAM_TAMPER_DETECTED: active_zgrams[{sid!r}] does not match enrolled digest."
            )
        bound_payload = sha256_bytes(
            canonical_json_bytes({"artifact_digest": art.canonical_digest(), "zgram_digest": z_dig})
        )
        ledger_dig = self.ledger.live_payload_digests.get(sid)
        if ledger_dig is None or not hmac.compare_digest(bound_payload, ledger_dig):
            self.unauthorized_attempts_blocked += 1
            raise PermissionError(
                f"PAYLOAD_BINDING_MISMATCH: live artifact/Z-Gram for {sid!r} diverges from ledger commitment."
            )
        return art, z_dig

    @property
    def anchor_accuracy_0(self) -> float:
        return self.epochs[0].anchor_val_accuracy

    def verify_trunk_bit_frozen(self, current_trunk: np.ndarray) -> bool:
        """Strict bit-exact trunk freeze verification preserving raw dtype & signed zero (`VF-0367`, `W5-02-S06-F05`)."""
        try:
            if isinstance(current_trunk, np.ma.MaskedArray):
                return False
            arr = np.asarray(current_trunk)
            if arr.dtype.hasobject or arr.dtype == np.bool_ or arr.dtype.kind not in ("f", "i", "u"):
                return False
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                return False
            return hmac.compare_digest(
                sha256_array(arr, normalize_signed_zero=False),
                self.trunk_sha256_0,
            )
        except (ValueError, TypeError):
            return False

    def enroll_revocable_skill(
        self,
        artifact: CompressedSkillArtifact,
        X_zgram: np.ndarray,
        y_zgram: np.ndarray,
    ) -> bool:
        if artifact.pinned_epoch_id not in self.epochs:
            raise ValueError(f"Unknown pinned Class-W epoch {artifact.pinned_epoch_id}.")
        # Validate and compute exact Z-Gram BEFORE mutating ledger or active_artifacts (100% atomic).
        X_q = quantize_to_int_grid(X_zgram, ZGRAM_GRID_SCALE)
        y_q = quantize_vec_to_int_grid(y_zgram, ZGRAM_GRID_SCALE)
        if len(X_q) == 0:
            raise ValueError("Cannot enroll revocable skill with empty X_zgram.")
        if len(X_q[0]) != self.d_zgram:
            raise ValueError(
                f"Skill {artifact.skill_id!r} X_zgram feature dim {len(X_q[0])} != d_zgram={self.d_zgram}."
            )
        zgram = compute_exact_z_gram(X_q, y_q)
        z_dig = self._zgram_digest(zgram)
        prim_fp = self._zgram_primitive_fingerprint(zgram)

        # Serialize ALL LifelongSleepEngine state transitions under reentrant `_state_lock` and verify live C* membership
        # under lock before publishing active artifacts/Z-Grams (`W07-A48-R2-F09`)!
        with self._state_lock:
            self._hydrate_durable_guards_from_ledger()
            if artifact.tier != RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2 and (
                z_dig in self._gdpr_tombstoned_zgram_digests
                or (prim_fp != "ZERO_ZGRAM" and prim_fp in self._gdpr_primitive_fingerprints)
            ):
                self.unauthorized_attempts_blocked += 1
                return False

            # Cryptographically bind BOTH artifact AND Z-Gram sufficient stats into ledger payload_sha256 (`v6`)!
            bound_payload = sha256_bytes(
                canonical_json_bytes(
                    {"artifact_digest": artifact.canonical_digest(), "zgram_digest": z_dig}
                )
            )
            enroll_meta: Optional[Dict[str, Any]] = (
                {"gdpr_zgram_fp": prim_fp, "gdpr_zgram_digest": z_dig}
                if artifact.tier == RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2
                else None
            )
            admitted, _, _ = self.ledger.enroll_skill(
                skill_id=artifact.skill_id,
                payload_sha256=bound_payload,
                role_key=artifact.role_key,
                tier=artifact.tier,
                unlock_cycle=artifact.unlock_cycle,
                pinned_epoch_id=artifact.pinned_epoch_id,
                metadata=enroll_meta,
            )
            if not admitted:
                return False
            if artifact.tier == RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2:
                self._gdpr_tombstoned_zgram_digests.add(z_dig)
                if prim_fp != "ZERO_ZGRAM":
                    self._gdpr_primitive_fingerprints.add(prim_fp)
            # Re-verify live C* state under lock before storing raw Z-Grams/artifacts in RAM (`W07-A48-R2-F09`)
            if not self.ledger.cstar.is_live(artifact.skill_id):
                self.active_artifacts.pop(artifact.skill_id, None)
                self.active_zgrams.pop(artifact.skill_id, None)
                self._enrolled_zgram_digests.pop(artifact.skill_id, None)
                return False
            self.active_artifacts[artifact.skill_id] = artifact
            self.active_zgrams[artifact.skill_id] = zgram
            self._enrolled_zgram_digests[artifact.skill_id] = z_dig
            return True

    def excise_revocable_skill(self, skill_id: str) -> bool:
        with self._state_lock:
            self.ledger.excise_skill(skill_id)
            removed = self.active_artifacts.pop(skill_id, None)
            self.active_zgrams.pop(skill_id, None)
            self._enrolled_zgram_digests.pop(skill_id, None)
            return removed is not None

    def solve_revocable_shrink(self, skill_id: str, *, adaptive: bool = True) -> List[float]:
        """Solve Wall-4 `Shrink` strictly against the skill's OWN pinned Class-W epoch snapshot!"""
        with self._state_lock:
            if not self.ledger.cstar.is_live(skill_id):
                self.active_artifacts.pop(skill_id, None)
                self.active_zgrams.pop(skill_id, None)
                self._enrolled_zgram_digests.pop(skill_id, None)
                raise KeyError(f"Skill {skill_id!r} is not live in C* authority.")
            if skill_id in self.quarantined_skills:
                raise PermissionError(f"REJECT_QUARANTINED_SKILL: {skill_id!r} was quarantined and cannot be served.")
            art, _ = self._verify_bound_payload(skill_id)
            snap = self.epochs[art.pinned_epoch_id]
            G_c, r_c, _ = self.active_zgrams[skill_id]
            return solve_z_gram_ridge_rne(
                G_c,
                r_c,
                self.shrink_ridge_int,
                prior_int=snap.prior_theta_int,
                grid_scale=ZGRAM_GRID_SCALE,
                adaptive_prior=adaptive,
                own_ridge_int=self.ridge_int,
            )

    def _sleep_consent_payload(self, canonical_ids: Sequence[str]) -> str:
        """Compute canonical sleep-consolidation consent digest bound to:
          - `parent_epoch_id` & `parent_epoch_sha256`
          - `ledger_sleep_cycle`, `ledger_sleep_quarantine_count`, and `ledger_chain_tip`
          - exact per-skill `(artifact_digest, zgram_digest)` verified against ledger `live_payload_digests`
        """
        parent_snap = self.epochs[self.current_epoch_id]
        chain_tip = self.ledger.events[-1].entry_hash if self.ledger.events else ("0" * 64)
        bound_skills: List[Dict[str, str]] = []
        for sid in canonical_ids:
            if sid in self.quarantined_skills:
                self.unauthorized_attempts_blocked += 1
                raise PermissionError(f"REJECT_QUARANTINED_SKILL: {sid!r} is quarantined and cannot consolidate.")
            if sid not in self.active_artifacts or sid not in self.active_zgrams:
                raise ValueError(
                    f"Skill {sid!r} must be enrolled with both artifact and Z-Gram before binding sleep consent."
                )
            art, z_dig = self._verify_bound_payload(sid)
            bound_skills.append(
                {
                    "skill_id": sid,
                    "artifact_digest": art.canonical_digest(),
                    "zgram_digest": z_dig,
                }
            )
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "parent_epoch_id": self.current_epoch_id,
                    "parent_epoch_sha256": parent_snap.sha256(),
                    "ledger_sleep_cycle": int(self.ledger.sleep_cycle),
                    "sleep_quarantine_count": int(self.ledger.sleep_quarantine_count),
                    "ledger_chain_tip": chain_tip,
                    "mature_ids": list(canonical_ids),
                    "bound_skills": bound_skills,
                }
            )
        )

    def issue_sleep_consent_token(self, mature_ids: Sequence[str]) -> str:
        if isinstance(mature_ids, (str, bytes, bytearray)):
            raise TypeError("mature_ids must be an iterable of skill_id strings, not bare text/bytes.")
        canonical_ids = sorted(set(require_utf8_str(s, "mature_ids[]") for s in mature_ids))
        if not canonical_ids:
            raise ValueError("mature_ids must be non-empty.")
        payload = self._sleep_consent_payload(canonical_ids)
        return self.root_credential.issue_consent_token("sleep_consolidate_v1", payload)

    def sleep_consolidate_cycle(
        self,
        mature_ids: Sequence[str],
        *,
        consent_token: Optional[str],
        current_trunk_weights: np.ndarray,
    ) -> SleepCycleReceipt:
        """Execute ONE guarded Class-W sleep-consolidation cycle with fail-closed quarantine & non-reentrant lock."""
        if not self._sleep_lock.acquire(blocking=False):
            raise RuntimeError(
                "REENTRANT_OR_CONCURRENT_SLEEP_CONSOLIDATION: sleep_consolidate_cycle is already active (`VF-0235`)."
            )
        try:
            with self._state_lock:
                return self._sleep_consolidate_cycle_locked(
                    mature_ids,
                    consent_token=consent_token,
                    current_trunk_weights=current_trunk_weights,
                )
        finally:
            self._sleep_lock.release()

    def _sleep_consolidate_cycle_locked(
        self,
        mature_ids: Sequence[str],
        *,
        consent_token: Optional[str],
        current_trunk_weights: np.ndarray,
    ) -> SleepCycleReceipt:
        self._hydrate_durable_guards_from_ledger()
        start_epoch = self.current_epoch_id
        start_tip = self.ledger.events[-1].entry_hash if self.ledger.events else ("0" * 64)
        cur_snap = self.epochs[start_epoch]
        acc_before = cur_snap.anchor_val_accuracy

        if not self.verify_trunk_bit_frozen(current_trunk_weights):
            self.quarantined_lockdown = True
            raise RuntimeError("TRUNK_FREEZE_VIOLATION: trunk layers <= l* mutated!")

        if self.quarantined_lockdown:
            return SleepCycleReceipt(
                cycle_attempted=self.current_epoch_id + 1,
                committed=False,
                quarantined=True,
                new_epoch_id=self.current_epoch_id,
                reason="REJECT_QUARANTINE_LOCKDOWN",
                anchor_acc_before=acc_before,
                anchor_acc_after=acc_before,
                cumulative_acc_drift_pp=round(max(0.0, self.anchor_accuracy_0 - acc_before) * 100.0, 6),
                homeostatic_fuel_remaining=self.fuel_account.fuel(),
                trunk_sha256=self.trunk_sha256_0,
                epoch_snapshot_sha256=cur_snap.sha256(),
                ledger_entry_hash="",
            )

        if self.fuel_account.high_water + self.fuel_account.eta > self.fuel_account.capacity:
            self.quarantined_lockdown = True
            return SleepCycleReceipt(
                cycle_attempted=self.current_epoch_id + 1,
                committed=False,
                quarantined=True,
                new_epoch_id=self.current_epoch_id,
                reason="REJECT_CAPACITY_EXHAUSTED",
                anchor_acc_before=acc_before,
                anchor_acc_after=acc_before,
                cumulative_acc_drift_pp=round(max(0.0, self.anchor_accuracy_0 - acc_before) * 100.0, 6),
                homeostatic_fuel_remaining=self.fuel_account.fuel(),
                trunk_sha256=self.trunk_sha256_0,
                epoch_snapshot_sha256=cur_snap.sha256(),
                ledger_entry_hash="",
            )

        if isinstance(mature_ids, (str, bytes, bytearray)):
            raise TypeError("mature_ids must be an iterable of skill_id strings, not bare text/bytes.")
        canonical_ids = sorted(set(require_utf8_str(s, "mature_ids[]") for s in mature_ids))
        if not canonical_ids:
            raise ValueError("mature_ids must be non-empty.")

        tok_digest = (
            sha256_bytes(consent_token.encode("utf-8"))
            if isinstance(consent_token, str) and len(consent_token) == 64
            else ""
        )
        if tok_digest and (
            tok_digest in self._consumed_sleep_tokens
            or tok_digest in self.ledger.used_consent_tokens
        ):
            self.unauthorized_attempts_blocked += 1
            raise PermissionError(
                "REPLAY_DETECTED: sleep consolidation consent token was already consumed or quarantined."
            )

        for sid in canonical_ids:
            if sid in self.quarantined_skills:
                self.unauthorized_attempts_blocked += 1
                raise PermissionError(
                    f"REJECT_QUARANTINED_SKILL: {sid!r} was previously quarantined and cannot consolidate (`VF-0236`)."
                )
            if sid not in self.active_artifacts or sid not in self.active_zgrams or not self.ledger.cstar.is_live(sid):
                self.unauthorized_attempts_blocked += 1
                raise PermissionError(f"Skill {sid!r} is not an active untombstoned skill.")
            _art, cur_z_dig = self._verify_bound_payload(sid)
            cur_prim_fp = self._zgram_primitive_fingerprint(self.active_zgrams[sid])
            if cur_z_dig in self._gdpr_tombstoned_zgram_digests or (
                cur_prim_fp != "ZERO_ZGRAM" and cur_prim_fp in self._gdpr_primitive_fingerprints
            ):
                self.unauthorized_attempts_blocked += 1
                raise PermissionError(
                    f"REJECT_GDPR_DATA_LAUNDERING: Z-Gram for {sid!r} matches a protected GDPR record."
                )

        expected_payload = self._sleep_consent_payload(canonical_ids)
        consent_ok = self.root_credential.verify_consent_token(
            "sleep_consolidate_v1", expected_payload, consent_token
        )

        effective_cycle = max(int(self.current_epoch_id), int(self.ledger.sleep_cycle))
        for sid in canonical_ids:
            art = self.active_artifacts[sid]
            ok, reason = can_graduate_to_class_w(
                current_cycle=effective_cycle,
                tier=art.tier,
                unlock_cycle=art.unlock_cycle,
                consent_valid=consent_ok,
            )
            if not ok:
                self.unauthorized_attempts_blocked += 1
                raise PermissionError(f"Sleep consolidation blocked for {sid!r}: {reason}")

        # Consume the single-use sleep token immediately upon authorization (before drift check),
        # preventing a quarantined token from being replayed to drain `rescue_fuel` into lockdown!
        self._consumed_sleep_tokens.add(tok_digest)

        G_cand = [row[:] for row in self.G_W]
        r_cand = self.r_W[:]
        n_cand = self.n_W
        for sid in canonical_ids:
            G_c, r_c, n_c = self.active_zgrams[sid]
            for i in range(self.d_zgram):
                r_cand[i] += r_c[i]
                for j in range(self.d_zgram):
                    G_cand[i][j] += G_c[i][j]
            n_cand += n_c

        theta_cand = solve_z_gram_ridge_rne(G_cand, r_cand, self.ridge_int, grid_scale=ZGRAM_GRID_SCALE)
        theta_cand_arr = np.asarray(theta_cand, dtype=np.float64)
        theta_invalid = (
            not np.all(np.isfinite(theta_cand_arr))
            or float(np.max(np.abs(theta_cand_arr))) * float(ZGRAM_GRID_SCALE) >= 9.0e18
        )
        if theta_invalid:
            acc_cand = 0.0
            mse_cand = float("inf")
            should_quarantine = True
            cum_drop = 1.0
            quarantine_reason = "QUARANTINED_THETA_OVERFLOW_OR_NONFINITE"
        else:
            acc_cand_raw, mse_cand_raw = self.anchor_eval_fn(theta_cand_arr)
            acc_cand = float(acc_cand_raw)
            mse_cand = float(mse_cand_raw)
            # Detect concurrent mutation during user `anchor_eval_fn` callback (`VF-0235`)
            cur_tip_now = self.ledger.events[-1].entry_hash if self.ledger.events else ("0" * 64)
            if self.current_epoch_id != start_epoch or cur_tip_now != start_tip:
                raise RuntimeError(
                    "CONCURRENT_MUTATION_DURING_SLEEP: epoch or ledger tip mutated during anchor_eval_fn (`VF-0235`)."
                )
            invalid_eval = (
                not (math.isfinite(acc_cand) and math.isfinite(mse_cand))
                or acc_cand < 0.0
                or acc_cand > 1.0
                or mse_cand < 0.0
            )
            if invalid_eval:
                should_quarantine = True
                cum_drop = 1.0
                quarantine_reason = "QUARANTINED_INVALID_ANCHOR_EVAL"
            else:
                cum_drop = max(0.0, self.anchor_accuracy_0 - acc_cand)
                peak_drop = max(0.0, self.peak_anchor_accuracy - acc_cand)
                step_drop = max(0.0, acc_before - acc_cand)
                mse_0 = self.epochs[0].anchor_val_mse
                mse_limit = (
                    self.max_mse_growth_factor * max(mse_0, 1e-4) + 1e-4
                    if self.max_mse_growth_factor is not None
                    else float("inf")
                )
                theta_0_f = np.asarray(self.epochs[0].prior_theta_int, dtype=np.float64) / float(ZGRAM_GRID_SCALE)
                theta_shift = float(np.linalg.norm(theta_cand_arr - theta_0_f))
                theta_shift_limit = (
                    self.max_relative_theta_shift * max(float(np.linalg.norm(theta_0_f)), 1.0)
                    if self.max_relative_theta_shift is not None
                    else float("inf")
                )
                step_limit = (
                    self.max_peak_drawdown
                    if self.max_peak_drawdown is not None
                    else (1.5 * self.max_retention_drift)
                )
                if cum_drop > self.max_retention_drift:
                    should_quarantine = True
                    quarantine_reason = f"QUARANTINED_RETENTION_DRIFT:{cum_drop:.4f}>{self.max_retention_drift:.4f}"
                elif self.max_peak_drawdown is not None and peak_drop > self.max_peak_drawdown:
                    should_quarantine = True
                    quarantine_reason = f"QUARANTINED_PEAK_DRAWDOWN:{peak_drop:.4f}>{self.max_peak_drawdown:.4f}"
                elif step_drop > step_limit:
                    should_quarantine = True
                    quarantine_reason = f"QUARANTINED_STEP_DROP:{step_drop:.4f}>{step_limit:.4f}"
                elif mse_cand > mse_limit:
                    should_quarantine = True
                    quarantine_reason = f"QUARANTINED_ANCHOR_MSE_EXPLOSION:{mse_cand:.4f}>{mse_limit:.4f}"
                elif theta_shift > theta_shift_limit:
                    should_quarantine = True
                    quarantine_reason = (
                        f"QUARANTINED_OFF_ANCHOR_SHIFT:{theta_shift:.4f}>{theta_shift_limit:.4f}"
                    )
                else:
                    should_quarantine = False
                    quarantine_reason = ""

        if should_quarantine:
            self._sleep_quarantine_count += 1
            self.quarantined_skills.update(canonical_ids)
            if self.fuel_account.rescue_fuel > 0:
                rem_fuel = self.fuel_account.resuscitate()
                if self.fuel_account.rescue_fuel == 0:
                    self.quarantined_lockdown = True
            else:
                self.quarantined_lockdown = True
                rem_fuel = self.fuel_account.fuel()
            ev = self.ledger.record_sleep_quarantine(
                skill_ids=canonical_ids,
                attempted_cycle=self.current_epoch_id + 1,
                cumulative_drift=cum_drop,
                max_drift_limit=self.max_retention_drift,
                consumed_token_digest=tok_digest,
            )
            # Immediately excise failing singleton skill from D_serve & ledger so poisoned skills
            # cannot remain live or be smuggled into Class-W in a camouflaged batch (`VF-0236`)!
            if len(canonical_ids) == 1:
                bad_sid = canonical_ids[0]
                self.excise_revocable_skill(bad_sid)
            return SleepCycleReceipt(
                cycle_attempted=self.current_epoch_id + 1,
                committed=False,
                quarantined=True,
                new_epoch_id=self.current_epoch_id,
                reason=quarantine_reason,
                anchor_acc_before=acc_before,
                anchor_acc_after=acc_before,
                cumulative_acc_drift_pp=round(max(0.0, self.anchor_accuracy_0 - acc_before) * 100.0, 6),
                homeostatic_fuel_remaining=rem_fuel,
                trunk_sha256=self.trunk_sha256_0,
                epoch_snapshot_sha256=cur_snap.sha256(),
                ledger_entry_hash=ev.entry_hash,
            )

        next_epoch = self.current_epoch_id + 1
        theta_cand_int = tuple(
            quantize_vec_to_int_grid(theta_cand_arr, ZGRAM_GRID_SCALE)
        )
        # Identity-checked zero-copy codec sharing (`SevenPillars.md §4.3`, `CRUCIBLE-05` 5C):
        # Class-W anchors are immutable across sleep cycles, so B_E/B_H/g_safe share read-only memory!
        new_codec = cur_snap.basis_codec.with_epoch_shared(next_epoch)
        new_snap = ClassWEpochSnapshot(
            epoch_id=next_epoch,
            h_projector=cur_snap.h_projector,
            classw_metric=cur_snap.classw_metric,
            basis_codec=new_codec,
            prior_theta_int=theta_cand_int,
            anchor_val_accuracy=acc_cand,
            anchor_val_mse=mse_cand,
            cumulative_n_pool=n_cand,
            graduated_skills=tuple(canonical_ids),
            router_anchor=cur_snap.router_anchor,
        )

        # Never clobber `self.ledger.sleep_cycle` on a shared ledger (`1.4d`); commit ledger
        # BEFORE advancing homeostatic fuel so a ledger failure never desyncs fuel_account!
        ledger_payload = self.ledger.consolidation_consent_payload(
            canonical_ids,
            new_snap.sha256(),
            graduate_from_revocable=True,
        )
        ledger_consent = self.root_credential.issue_consent_token("consolidate_to_class_w", ledger_payload)
        ev = self.ledger.record_consolidation(
            skill_ids=canonical_ids,
            consent_token=ledger_consent,
            class_w_digest=new_snap.sha256(),
            graduate_from_revocable=True,
        )

        rem_fuel = self.fuel_account.promote(self.fuel_account.high_water + self.fuel_account.eta)
        for sid in canonical_ids:
            self.active_artifacts.pop(sid, None)
            self.active_zgrams.pop(sid, None)
            self._enrolled_zgram_digests.pop(sid, None)

        self.G_W = G_cand
        self.r_W = r_cand
        self.n_W = n_cand
        self.epochs[next_epoch] = new_snap
        self.current_epoch_id = next_epoch
        if acc_cand > self.peak_anchor_accuracy:
            self.peak_anchor_accuracy = acc_cand

        return SleepCycleReceipt(
            cycle_attempted=next_epoch,
            committed=True,
            quarantined=False,
            new_epoch_id=next_epoch,
            reason="COMMITTED_CLASS_W_EPOCH",
            anchor_acc_before=acc_before,
            anchor_acc_after=acc_cand,
            cumulative_acc_drift_pp=round(cum_drop * 100.0, 6),
            homeostatic_fuel_remaining=rem_fuel,
            trunk_sha256=self.trunk_sha256_0,
            epoch_snapshot_sha256=new_snap.sha256(),
            ledger_entry_hash=ev.entry_hash,
        )


def _normalize_dataset(
    data: Sequence[Union[Dict[str, Any], Tuple[str, Any]]],
    verbalizers: Optional[Sequence[str]] = None,
    *,
    max_dataset_rows: int = 100_000,
    max_classes: int = 1024,
) -> Tuple[List[str], List[int], List[str]]:
    """Normalize flexible `(prompt, label)` or `{'prompt'|'text': ..., 'label'|'target': ...}` records.

    Enforces bounded row/class counts (`VF-0003`), blocks `O(max_label)` OOM allocation on sparse
    huge integer labels, and rejects mixed inferred label domains (`VF-0237`).
    """
    max_rows = require_strict_int(max_dataset_rows, "max_dataset_rows", min_value=1)
    max_cls = require_strict_int(max_classes, "max_classes", min_value=1)
    prompts: List[str] = []
    raw_labels: List[Any] = []
    for item in data:
        if len(prompts) >= max_rows:
            raise ValueError(f"Dataset exceeds max_dataset_rows={max_rows} (`VF-0003`).")
        if isinstance(item, dict):
            if "prompt" in item:
                prompts.append(str(item["prompt"]))
            elif "text" in item:
                prompts.append(str(item["text"]))
            else:
                raise KeyError("Dataset dict record must contain 'prompt' or 'text'.")
            raw_labels.append(item["label"] if "label" in item else item["target"])
        else:
            prompts.append(str(item[0]))
            raw_labels.append(item[1])

    def _is_nonbool_int(x: Any) -> bool:
        return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_, Enum))

    int_to_idx: Optional[Dict[int, int]] = None
    if verbalizers is not None:
        verb_list = [str(v) for v in verbalizers]
        if len(verb_list) > max_cls:
            raise ValueError(f"Number of verbalizers ({len(verb_list)}) exceeds max_classes={max_cls}.")
        if len(set(verb_list)) != len(verb_list):
            raise ValueError(f"Duplicate verbalizers supplied: {verb_list!r}.")
        verb_set = set(verb_list)
        if any(isinstance(lbl, (bool, np.bool_, Enum)) and str(lbl) not in verb_set for lbl in raw_labels):
            raise ValueError("Boolean/Enum class labels are not permitted unless explicitly named in verbalizers.")
        # Preserve sparse integer class-ID mapping on validation when `verbalizers` encodes non-contiguous
        # non-negative integers (e.g. `['10000', '20000']`, `W07-A45-R2-F01`)!
        if (
            verb_list
            and all(v.isdigit() and (v == "0" or not v.startswith("0")) for v in verb_list)
            and verb_list != [str(i) for i in range(len(verb_list))]
        ):
            int_to_idx = {int(v): i for i, v in enumerate(verb_list)}
    else:
        if any(isinstance(lbl, (bool, np.bool_, Enum)) for lbl in raw_labels):
            raise ValueError("Boolean and Enum class labels are not permitted without explicit string verbalizers (`VF-0237`, `W5-02-S06-F08`).")
        has_int = any(_is_nonbool_int(lbl) for lbl in raw_labels)
        has_non_int = any(not _is_nonbool_int(lbl) for lbl in raw_labels)
        if has_int and has_non_int:
            raise ValueError(
                "Mixed inferred label domains (both int and non-int labels) are forbidden without explicit verbalizers (`VF-0237`)."
            )
        if raw_labels and not has_int and len({type(lbl) for lbl in raw_labels}) > 1:
            raise ValueError(
                "Mixed inferred non-integer label types (e.g. str + float) are forbidden without explicit verbalizers (`W07-A45-R2-F06`)."
            )
        if raw_labels and has_int:
            int_vals = [int(lbl) for lbl in raw_labels]
            if any(v < 0 for v in int_vals):
                raise ValueError("Integer class labels must be non-negative.")
            uniq_ints = sorted(set(int_vals))
            if len(uniq_ints) > max_cls:
                raise ValueError(f"Distinct integer class count ({len(uniq_ints)}) exceeds max_classes={max_cls}.")
            max_iv = uniq_ints[-1]
            if max_iv < max_cls:
                # Contiguous/small integer label space: preserve exact `0..max_iv` indexing cleanly
                verb_list = [str(i) for i in range(max_iv + 1)]
            else:
                # Sparse huge integer labels (`VF-0003`): map distinct sorted labels without O(max_label) OOM!
                verb_list = [str(v) for v in uniq_ints]
                int_to_idx = {v: i for i, v in enumerate(uniq_ints)}
        else:
            verb_list = sorted({str(lbl) for lbl in raw_labels})
            if len(verb_list) > max_cls:
                raise ValueError(f"Distinct class count ({len(verb_list)}) exceeds max_classes={max_cls}.")

    lbl_to_idx = {v: i for i, v in enumerate(verb_list)}
    y_local: List[int] = []
    for lbl in raw_labels:
        if _is_nonbool_int(lbl):
            iv = int(lbl)
            if int_to_idx is not None:
                if iv not in int_to_idx:
                    raise KeyError(f"Integer label {iv!r} not found in sparse verbalizer map {verb_list!r} (`W07-A45-R2-F01`).")
                y_local.append(int_to_idx[iv])
            else:
                if iv < 0 or iv >= len(verb_list):
                    raise ValueError(f"Integer label {iv} out of range [0, {len(verb_list) - 1}].")
                y_local.append(iv)
        else:
            key = str(lbl)
            if key not in lbl_to_idx:
                raise KeyError(f"Label {lbl!r} not found in verbalizers {verb_list!r}.")
            y_local.append(lbl_to_idx[key])
    return prompts, y_local, verb_list


class ContinualLLM:
    """Unified 5-Plane Continual Learning Engine (`D_audit -> D_serve`).

    Unifies:
      - Plane 1 (`TwoWorldLedger`): hash-chained WAL + C* sticky tombstones + root consent
      - Plane 2 (`DualViewCStarRouter`): FrozenHViewProjector + Dual-View (E+H) + 16D OOF
        Subspace Gate + Frozen-Codebook `O(log K)` Exact-Deletion Index + `Safety ≻ Content ⊕ Format`
      - Plane 3 (`data_plane`): Class-W L-BFGS Convex Residual Sidecars + Gain-Weighted Lemma C +
        Hard-`p4`-Capped 28-Layer Gated LoRA + Exact `2^-12` Integer Compositional Sum
      - Plane 4 (`EvidenceGate`): Xu-Ramdas e-LOND / V2 FWER + Ville Stop + VRF + Root Sybil Metering
      - Plane 5 (`ThreeSlotRCUPool` + `AtomicWALStore`): Lock-free 3-slot RCU snapshot swaps & crash-safe WAL
    """

    def __init__(
        self,
        backend: BaseModelBackend,
        *,
        class_w_prompts: Optional[Sequence[str]] = None,
        router_config: Optional[RouterConfig] = None,
        root_credential: Optional[RootCredential] = None,
        wal_dir: Optional[Path | str] = None,
        evidence_tier: str = "fdr_elond",
        safety_refusal_text: str = DEFAULT_SAFETY_REFUSAL,
        enable_64kib_codec: bool = False,
        use_lemma_cpp_lock: bool = False,
        deep_lora_l_star: Optional[int] = None,
        deep_frame_mode: str = "auto",
        deep_r_principal: int = 16,
        deep_composition_mode: str = "gesb_z",
        generative_lora_config: Optional[GenerativeLoRAConfig] = None,
        _precomputed_class_w: Optional[Tuple[FrozenHViewProjector, ClassWCovarianceMetric, np.ndarray]] = None,
        _precomputed_codecs: Optional[Dict[int, ImmutableClassWBasisCodec]] = None,
        _precomputed_frames: Optional[Tuple[FrozenClassWFrame, ...]] = None,
        _precomputed_router_anchor: Optional[FrozenClassWRouterAnchor] = None,
        _attach_backend_hooks: bool = True,
    ) -> None:
        if deep_composition_mode not in ("gesb_z", "exact_z"):
            raise ValueError(
                f"deep_composition_mode must be 'gesb_z' or 'exact_z', got {deep_composition_mode!r}."
            )
        self.backend = backend
        self.safety_refusal_text = str(safety_refusal_text)
        self.enable_64kib_codec = bool(enable_64kib_codec)
        self.use_lemma_cpp_lock = bool(use_lemma_cpp_lock)
        if deep_lora_l_star is not None and generative_lora_config is not None:
            if int(deep_lora_l_star) != int(generative_lora_config.l_star):
                raise ValueError(
                    f"Conflicting trunk-freeze l_star: deep_lora_l_star={int(deep_lora_l_star)} "
                    f"!= generative_lora_config.l_star={int(generative_lora_config.l_star)}."
                )
            self.deep_lora_l_star: Optional[int] = int(deep_lora_l_star)
            self.generative_lora_config: GenerativeLoRAConfig = generative_lora_config
        elif generative_lora_config is not None:
            self.deep_lora_l_star = int(generative_lora_config.l_star)
            self.generative_lora_config = generative_lora_config
        elif deep_lora_l_star is not None:
            self.deep_lora_l_star = int(deep_lora_l_star)
            self.generative_lora_config = GenerativeLoRAConfig(l_star=self.deep_lora_l_star)
        elif int(backend.num_layers) > 20:
            # Depth-proportional trunk-freeze rule (`recommended_l_star`: 28 -> 19, 80 -> 55)
            l_rec = recommended_l_star(int(backend.num_layers))
            self.deep_lora_l_star = l_rec
            self.generative_lora_config = GenerativeLoRAConfig(l_star=l_rec)
        else:
            # Small <=20-layer offline demo: keep Track 1 & Track 3 consistent (no frozen layers)
            self.deep_lora_l_star = -1
            self.generative_lora_config = GenerativeLoRAConfig(l_star=-1)
        self.deep_frame_mode: str = str(deep_frame_mode)
        self.deep_r_principal: int = int(deep_r_principal)
        self.deep_composition_mode: str = str(deep_composition_mode)
        self._write_lock = threading.RLock()
        self._serving_fenced_reason: Optional[str] = None
        self.root_credential = root_credential or RootCredential.generate()
        if wal_dir is not None:
            wal_path = Path(wal_dir)
            if any((wal_path / fn).exists() for fn in ("state.bin", "wal.log", "epoch.hwm", "events.wal")):
                self.ledger = TwoWorldLedger.load(wal_path, root_credential=self.root_credential)
                if self.ledger.cstar.active_skills:
                    raise RuntimeError(
                        "INCOMPLETE_RECOVERY_PAYLOADS: recovered WAL at "
                        f"{wal_path} has active skills {sorted(self.ledger.cstar.active_skills)} "
                        "whose serving payloads cannot be reconstructed from ledger hashes alone."
                    )
            else:
                self.ledger = TwoWorldLedger(root_credential=self.root_credential, wal_dir=wal_path)
            eg_wal_dir = wal_path / "evidence_gate"
            if any((eg_wal_dir / fn).exists() for fn in ("state.bin", "wal.log", "epoch.hwm")):
                self.evidence_gate = EvidenceGate.load(
                    eg_wal_dir,
                    root_credential=self.root_credential,
                    expected_tier=evidence_tier,
                )
            else:
                self.evidence_gate = EvidenceGate(
                    root_credential=self.root_credential,
                    tier=evidence_tier,
                    wal_dir=eg_wal_dir,
                )
        else:
            self.ledger = TwoWorldLedger(root_credential=self.root_credential, wal_dir=None)
            self.evidence_gate = EvidenceGate(root_credential=self.root_credential, tier=evidence_tier)

        # Immutable Epoch-0 Class-W fixtures fitted ONCE on disjoint neutral prompts (ZERO task data!)
        if hasattr(self.backend, "get_final_norm_metadata"):
            self.g_final, self.norm_bias, self.norm_kind = self.backend.get_final_norm_metadata()  # type: ignore[attr-defined]
        else:
            self.g_final = self.backend.get_rmsnorm_gain()
            self.norm_bias = None
            self.norm_kind = "rmsnorm"
        cw_prompts = list(class_w_prompts) if class_w_prompts is not None else list(DEFAULT_CLASS_W_PROMPTS)
        cw_H_init: Optional[np.ndarray] = None
        cw_Hm_init: Optional[np.ndarray] = None
        if _precomputed_class_w is not None:
            self.h_projector, self.classw_metric, self._cw_E = _precomputed_class_w
        else:
            if hasattr(self.backend, "encode_all_views_and_logits"):
                cw_E, cw_H, cw_Hm, _ = self.backend.encode_all_views_and_logits(cw_prompts)  # type: ignore[attr-defined]
                cw_Hm_init = cw_Hm
            else:
                cw_E, cw_H, _ = self.backend.encode_views_and_logits(cw_prompts)
            cw_H_init = cw_H
            # Handle topologies like OPT-350M where `word_embed_proj_dim != hidden_size`
            actual_d_h = int(cw_H.shape[1])
            if int(self.g_final.shape[0]) != actual_d_h:
                self.g_final = np.ones(actual_d_h, dtype=np.float64)
                self.norm_bias = None
                self.norm_kind = "rmsnorm"
            self.h_projector = fit_frozen_h_view_projector(self.g_final, cw_H)
            self.classw_metric = fit_classw_covariance_metric(cw_H, eps=0.02)
            self._cw_E = cw_E

        self._cw_H_anchor = (
            cw_H_init
            if cw_H_init is not None
            else (
                self.classw_metric.H_tilde
                * math.sqrt(self.classw_metric.trace_scale * float(max(self.classw_metric.H_tilde.shape[0], 1)))
            )
        )
        # Prompt-7 Guard #2: auto-select compact_64kib router profile when enable_64kib_codec=True
        if router_config is not None:
            self.router_config = router_config
        elif self.enable_64kib_codec:
            self.router_config = RouterConfig.compact_64kib()
        else:
            self.router_config = RouterConfig()

        # Prompt-7 Guard #1: FrozenClassWRouterAnchor is strictly immutable at Epoch 0 across all sleep cycles!
        if _precomputed_router_anchor is not None:
            self.class_w_anchor: FrozenClassWRouterAnchor = _precomputed_router_anchor
        else:
            self.class_w_anchor = fit_frozen_classw_router_anchor(
                self.g_final,
                self._cw_E,
                self._cw_H_anchor,
                texts_classw=cw_prompts,
                H_mid_classw=cw_Hm_init,
                subspace_k=self.router_config.subspace_k,
                lw_shrink=self.router_config.ppca_cw_lw_shrink,
                eps_cov=self.router_config.ppca_eps_cov,
                sketch_dim=self.router_config.payload_sketch_dim,
                pinned_epoch_id=0,
            )

        if _precomputed_codecs is not None:
            self.basis_codecs: Dict[int, ImmutableClassWBasisCodec] = dict(_precomputed_codecs)
        else:
            self.basis_codecs = {
                0: ImmutableClassWBasisCodec.fit_from_class_w(
                    self._cw_E,
                    self._cw_H_anchor,
                    self.g_final,
                    self.h_projector,
                    epoch_id=0,
                )
            }
        self.current_sleep_epoch: int = max(max(self.basis_codecs.keys(), default=0), int(self.ledger.sleep_cycle))

        if _precomputed_frames is not None:
            self.classw_frames: Tuple[FrozenClassWFrame, ...] = tuple(_precomputed_frames)
        else:
            if hasattr(self.backend, "encode_layer_classw_states"):
                layer_cw_list = list(self.backend.encode_layer_classw_states(cw_prompts))  # type: ignore[attr-defined]
            else:
                layer_cw_list = [
                    self._cw_H_anchor + 0.01 * float(l_idx)
                    for l_idx in range(self.backend.num_layers)
                ]
            while len(layer_cw_list) < self.backend.num_layers:
                layer_cw_list.append(self._cw_H_anchor)
            # Normalize per-layer states to match the decoder hidden dimension (e.g. OPT-350M where
            # hidden_states[0] has `word_embed_proj_dim` while decoder layers `1..L` have `hidden_size`!).
            decoder_d = int(layer_cw_list[-1].shape[1]) if layer_cw_list else int(self._cw_H_anchor.shape[1])
            norm_layer_cw: List[np.ndarray] = []
            for l_idx in range(self.backend.num_layers):
                arr_l = layer_cw_list[l_idx]
                if int(arr_l.shape[1]) != decoder_d:
                    arr_l = next((a for a in layer_cw_list if int(a.shape[1]) == decoder_d), arr_l)
                norm_layer_cw.append(arr_l)
            r_eff = min(self.deep_r_principal, max(1, decoder_d // 2))
            self.classw_frames = tuple(
                fit_frozen_classw_frame(
                    norm_layer_cw[l_idx],
                    r_principal=r_eff,
                    tail_block_size=16,
                    frame_mode=self.deep_frame_mode,
                    completion_seed=20261211 + l_idx,
                )
                for l_idx in range(self.backend.num_layers)
            )

        enc_text_fn = (
            self.backend.encode_embeddings_only  # type: ignore[attr-defined]
            if hasattr(self.backend, "encode_embeddings_only")
            else None
        )
        eff_dim_e = int(self._cw_E.shape[1]) if self._cw_E.ndim == 2 and self._cw_E.shape[1] > 0 else int(self.backend.d_emb)
        self.router = DualViewCStarRouter(
            config=self.router_config,
            h_projector=self.h_projector,
            class_w_anchor=self.class_w_anchor,
            cstar=self.ledger.cstar,
            dim_e=eff_dim_e,
            class_w_embeddings=self._cw_E,
            encode_text_fn=enc_text_fn,
        )
        self.comp_bank = ExactCompositionalBank(
            vocab_size=self.backend.vocab_size,
            cstar=self.ledger.cstar,
        )
        self.deep_lora_bank = DeepCompositionalBankV2(
            self.classw_frames,
            l_star=self.deep_lora_l_star,
            cstar=self.ledger.cstar,
        )
        self.exact_lora_sidecars: Dict[str, ExactQuantized28LayerLoRASidecar] = {}
        self.hf_lora_manager: Optional[HuggingFaceGatedLoRAManager] = None
        if isinstance(self.backend, HuggingFaceBackend):
            self.hf_lora_manager = HuggingFaceGatedLoRAManager(
                hf_backend=self.backend,
                config=self.generative_lora_config,
                cstar=self.ledger.cstar,
                attach_immediately=False,
            )

        self.heads: Dict[str, ConvexResidualHead] = {}
        self.compressed_artifacts: Dict[str, CompressedSkillArtifact] = {}
        self.lora_sidecars: Dict[str, Union[Gated28LayerLoRASidecar, Compressed28LayerLoRASidecar]] = {}
        self.kv_sessions: Dict[str, Dict[str, Any]] = {}
        self._enrollment_specs: Dict[str, Dict[str, Any]] = {}  # D_audit replay records for Hot == Cold audits
        self.neurogenesis = CStarNeuroGenesisController(cstar=self.ledger.cstar)
        self.hybrid_memory = TwoWorldHybridMemory(dim_e=eff_dim_e, cstar=self.ledger.cstar)
        self.ttt_session: Optional[ContinualTTTSession] = None

        # Refusal logit vector (deterministic spike on refusal token)
        ref_ids = self.backend.resolve_verbalizer_ids([" Refused"])
        self._refusal_logits = np.full(self.backend.vocab_size, -20.0, dtype=np.float32)
        self._refusal_logits[ref_ids[0]] = 20.0

        # Plane 5: 3-Slot Lock-Free RCU Swap Pool over immutable D_serve snapshots
        init_snap = self._build_snapshot(epoch=0)
        self.rcu_pool: ThreeSlotRCUPool[_ServingSnapshot] = ThreeSlotRCUPool(init_snap, n_slots=3)

        # Attach PyTorch forward hooks strictly LAST (after all fallible init succeeds) so
        # constructor failures NEVER leak dangling hooks on `self.backend.model` (`CRUCIBLE-08` Probe D)!
        if _attach_backend_hooks:
            try:
                if self.deep_composition_mode == "exact_z" and self.hf_lora_manager is not None:
                    self.hf_lora_manager.attach_hooks()
                elif (
                    self.deep_composition_mode == "gesb_z"
                    and hasattr(self.backend, "attach_deep_compositional_bank")
                ):
                    self.backend.attach_deep_compositional_bank(self.deep_lora_bank)  # type: ignore[attr-defined]
            except Exception:
                self.close()
                raise

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        encoder_name: Optional[str] = "BAAI/bge-m3",
        class_w_prompts: Optional[Sequence[str]] = None,
        router_config: Optional[RouterConfig] = None,
        root_credential: Optional[RootCredential] = None,
        wal_dir: Optional[Path | str] = None,
        evidence_tier: str = "fdr_elond",
        device: str = "auto",
        torch_dtype: str = "bfloat16",
        trust_remote_code: bool = False,
        deep_lora_l_star: Optional[int] = None,
        deep_frame_mode: str = "auto",
        deep_r_principal: int = 64,
        deep_composition_mode: str = "gesb_z",
        generative_lora_config: Optional[GenerativeLoRAConfig] = None,
    ) -> "ContinualLLM":
        """Drop-in HuggingFace / PyTorch constructor (e.g. `Qwen/Qwen2.5-7B-Instruct`)."""
        backend = HuggingFaceBackend(
            model_name_or_path=model_name_or_path,
            encoder_name=encoder_name,
            device=device,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
        return cls(
            backend=backend,
            class_w_prompts=class_w_prompts,
            router_config=router_config,
            root_credential=root_credential,
            wal_dir=wal_dir,
            evidence_tier=evidence_tier,
            deep_lora_l_star=deep_lora_l_star,
            deep_frame_mode=deep_frame_mode,
            deep_r_principal=deep_r_principal,
            deep_composition_mode=deep_composition_mode,
            generative_lora_config=generative_lora_config,
        )

    @classmethod
    def from_backend(
        cls,
        backend: BaseModelBackend,
        **kwargs: Any,
    ) -> "ContinualLLM":
        """Construct `ContinualLLM` over any custom or offline `BaseModelBackend`."""
        return cls(backend=backend, **kwargs)

    @classmethod
    def create_offline_demo(
        cls,
        *,
        seed: int = 42,
        d_model: int = 64,
        d_emb: int = 32,
        vocab_size: int = 64,
        num_layers: int = 4,
        wal_dir: Optional[Path | str] = None,
        root_credential: Optional[RootCredential] = None,
        router_config: Optional[RouterConfig] = None,
        enable_64kib_codec: bool = False,
        deep_lora_l_star: Optional[int] = None,
        deep_frame_mode: str = "auto",
    ) -> "ContinualLLM":
        """Create a fast, zero-dependency pure-NumPy `ContinualLLM` exercising all 5 planes."""
        backend = SyntheticDemoBackend(
            seed=seed, d_model=d_model, d_emb=d_emb, vocab_size=vocab_size, num_layers=num_layers
        )
        return cls(
            backend=backend,
            wal_dir=wal_dir,
            root_credential=root_credential,
            router_config=router_config,
            enable_64kib_codec=enable_64kib_codec,
            deep_lora_l_star=deep_lora_l_star,
            deep_frame_mode=deep_frame_mode,
        )

    def close(self) -> None:
        """Detach all PyTorch hooks on backend and LoRA manager cleanly (`CRUCIBLE-08` lifecycle hygiene)."""
        if self.hf_lora_manager is not None:
            self.hf_lora_manager.detach_hooks()
        if hasattr(self.backend, "close"):
            self.backend.close()  # type: ignore[attr-defined]
        elif hasattr(self.backend, "clear_deep_hooks"):
            self.backend.clear_deep_hooks()  # type: ignore[attr-defined]

    def __enter__(self) -> "ContinualLLM":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _assert_not_fenced(self) -> None:
        reason = self._serving_fenced_reason
        if reason is not None:
            raise RuntimeError(
                f"SERVING_FENCED: serving state is fenced due to incomplete commit/excision ({reason}); "
                "recover or reinitialize before serving."
            )

    def _clear_sessions_safely(self) -> None:
        self.kv_sessions.clear()
        if self.hf_lora_manager is not None:
            self.hf_lora_manager.clear_sessions()

    def _build_snapshot(self, epoch: int) -> _ServingSnapshot:
        """Construct ONE immutable epoch projection filtered strictly to `ledger.cstar.project_to_serve()` (`W07-A43-R2-F01`)."""
        with self._write_lock:
            _tx, _cyc, chain_tip, serve_dig, live_set, _live_roles = self.ledger.snapshot_projection_inputs()
            router_slots_live = {k: v for k, v in self.router.active_slots.items() if k in live_set}
            comp_skills_live = {k: v for k, v in self.comp_bank.active_skills.items() if k in live_set}
            deep_skills_live = {k: v for k, v in self.deep_lora_bank.active_skills.items() if k in live_set}
            heads_live = {k: v for k, v in self.heads.items() if k in live_set}
            exact_lora_live = {k: v for k, v in self.exact_lora_sidecars.items() if k in live_set}
            neuro_live = tuple(v for k, v in sorted(self.neurogenesis._active.items()) if k in live_set)
            hybrid_live = tuple(sorted(k for k in self.hybrid_memory.active_ids if k in live_set))
            active_ids = tuple(
                sorted(
                    (
                        set(heads_live.keys())
                        | set(exact_lora_live.keys())
                        | {u.key for u in neuro_live}
                        | set(hybrid_live)
                    )
                    & live_set
                )
            )
            router_sha = self.router.canonical_table_sha256()
            proj = TwoWorldProjection(
                epoch=epoch,
                authority_tip=chain_tip,
                schema_version="JUBILEE_PROJECTION_V2_2",
                policy_digest=router_sha,
                survivor_digest=serve_dig,
                active_skill_ids=active_ids,
            )
            return _ServingSnapshot(
                epoch=epoch,
                active_skill_ids=active_ids,
                serve_digest=serve_dig,
                router_table_sha256=router_sha,
                router_slots=freeze_map(router_slots_live),
                comp_skills=freeze_map(comp_skills_live),
                deep_skills=freeze_map(deep_skills_live),
                heads=freeze_map(heads_live),
                exact_lora_sidecars=freeze_map(exact_lora_live),
                neurogenesis_units=neuro_live,
                hybrid_active_ids=hybrid_live,
                projection=proj,
            )

    def recover_from_authority(self) -> int:
        """Explicitly reconcile ALL serving planes to the committed `TwoWorldLedger` authority,
        publish a clean RCU epoch, and ONLY THEN lift `_serving_fenced_reason` (`W07-A43-R2-F01`)."""
        with self._write_lock:
            if not self.ledger.verify_chain():
                raise RuntimeError("RECOVERY_FAILED: TwoWorldLedger failed verify_chain() during authority recovery.")
            live_ids = self.ledger.cstar.project_to_serve()
            stale_ids = (
                set(self.router.active_slots.keys())
                | set(self.comp_bank.active_skills.keys())
                | set(self.deep_lora_bank.active_skills.keys())
                | set(self.heads.keys())
                | set(self.exact_lora_sidecars.keys())
                | set(self.neurogenesis._active.keys())
                | set(self.hybrid_memory.active_ids)
                | set(self._enrollment_specs.keys())
            ) - set(live_ids)
            for sid in sorted(stale_ids):
                self.router.hot_excise(sid, update_cstar=False)
                self.comp_bank.hot_excise(sid, update_cstar=False)
                self.deep_lora_bank.hot_excise(sid, update_cstar=False)
                self.neurogenesis.hot_excise(sid, update_cstar=False)
                self.hybrid_memory.hot_excise(sid, update_cstar=False)
                self.heads.pop(sid, None)
                self.compressed_artifacts.pop(sid, None)
                self.lora_sidecars.pop(sid, None)
                self.exact_lora_sidecars.pop(sid, None)
                if self.hf_lora_manager is not None:
                    self.hf_lora_manager.hot_excise(sid, reconcile_sessions=False, update_cstar=False)
                self._enrollment_specs.pop(sid, None)
            self._gc_orphan_basis_codecs()
            if self.ttt_session is not None:
                self._sync_ttt_cstar_from_ledger_locked()
                with self.ttt_session._lock:
                    self.ttt_session._sync_cstar_locked()
            self._clear_sessions_safely()
            epoch = self._commit_rcu_snapshot()
            self._serving_fenced_reason = None
            return epoch

    def learn_episodic_fact(
        self,
        fact_id: str,
        text: str,
        *,
        answer: Optional[str] = None,
        role_key: Optional[str] = None,
        tier: Union[str, RevocabilityTier] = RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2,
        include_dense: bool = True,
    ) -> Dict[str, Any]:
        """Enroll a 1-hop episodic fact into the exact-unlearning non-parametric `N` tier (`Seven.hybrid_hot_cold`).

        Governed by the SAME `TwoWorldLedger` + sticky `C*` semilattice as parametric skills:
        zero VRAM, `< 1 ms` write, `~0.25-2.5 KiB/fact`, `Hot == Cold` (`DelSHA == 0`).
        """
        sid = str(fact_id)
        rk = role_key if role_key is not None else f"skill_role:{sid}"
        tier_enum = RevocabilityTier(tier)
        ans_str = str(text if answer is None else answer)
        emb_vec: Optional[np.ndarray] = None
        if include_dense:
            if hasattr(self.backend, "encode_embeddings_only"):
                emb_vec = np.asarray(self.backend.encode_embeddings_only([str(text)]), dtype=np.float64)[0]  # type: ignore[attr-defined]
            else:
                e_arr, _, _ = self.backend.encode_views_and_logits([str(text)])
                emb_vec = np.asarray(e_arr[0], dtype=np.float64)
        payload_sha = sha256_bytes(
            canonical_json_bytes(
                {
                    "tier": "N_EPISODIC",
                    "text_sha": sha256_bytes(str(text).encode("utf-8")),
                    "ans_sha": sha256_bytes(ans_str.encode("utf-8")),
                    "emb_sha": sha256_array(emb_vec.astype(np.float16), normalize_signed_zero=True)
                    if emb_vec is not None
                    else None,
                }
            )
        )
        with self._write_lock:
            self._assert_not_fenced()
            if not self.rcu_pool.wait_for_free_slot():
                raise RuntimeError(
                    f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
                )
            ok_pre, _ = self.ledger.cstar.precheck_new_enrollment(sid, rk)
            if not ok_pre:
                admitted, reason, ev = self.ledger.enroll_skill(
                    skill_id=sid,
                    payload_sha256=payload_sha,
                    role_key=rk,
                    tier=tier_enum,
                    metadata={"memory_tier": HybridTier.NON_PARAMETRIC.value},
                )
                return {
                    "fact_id": sid,
                    "admitted": admitted,
                    "reason": reason,
                    "tier": HybridTier.NON_PARAMETRIC.value,
                    "ledger_entry_hash": ev.entry_hash,
                }
            # Stage serving state first before touching durable ledger/WAL, tracking per-call ownership (`W02-A13-R2-F04`)!
            ledger_snap = self.ledger._snapshot_state()
            ledger_committed = False
            published_rcu = False
            inserted_fact = False
            inserted_spec = False
            prev_rcu_ep = self.rcu_pool.active_epoch
            try:
                ok_f = self.hybrid_memory.enroll_fact(
                    sid,
                    str(text),
                    embedding=emb_vec,
                    answer=ans_str,
                    role_key=rk,
                    check_cstar=False,
                    _allow_pre_ledger_stage=True,
                )
                if not ok_f:
                    admitted, reason, ev = self.ledger.enroll_skill(
                        skill_id=sid,
                        payload_sha256=payload_sha,
                        role_key=rk,
                        tier=tier_enum,
                        metadata={"memory_tier": HybridTier.NON_PARAMETRIC.value},
                    )
                    return {
                        "fact_id": sid,
                        "admitted": False,
                        "reason": reason if not admitted else "REJECT_ALREADY_ACTIVE",
                        "tier": HybridTier.NON_PARAMETRIC.value,
                        "ledger_entry_hash": ev.entry_hash,
                    }
                inserted_fact = True
                self._enrollment_specs[sid] = {
                    "mode": "episodic_fact",
                    "text": str(text),
                    "answer": ans_str,
                    "role_key": rk,
                    "tier": tier_enum.value,
                    "include_dense": bool(include_dense),
                }
                inserted_spec = True
                admitted, reason, ev = self.ledger.enroll_skill(
                    skill_id=sid,
                    payload_sha256=payload_sha,
                    role_key=rk,
                    tier=tier_enum,
                    metadata={"memory_tier": HybridTier.NON_PARAMETRIC.value},
                )
                if not admitted:
                    if inserted_fact:
                        self.hybrid_memory.hot_excise(sid, update_cstar=False)
                    if inserted_spec:
                        self._enrollment_specs.pop(sid, None)
                    return {
                        "fact_id": sid,
                        "admitted": False,
                        "reason": reason,
                        "tier": HybridTier.NON_PARAMETRIC.value,
                        "ledger_entry_hash": ev.entry_hash,
                    }
                ledger_committed = True
                ep = self._commit_rcu_snapshot()
                published_rcu = True
            except Exception as exc:
                if self.rcu_pool.active_epoch > prev_rcu_ep:
                    published_rcu = True
                if not published_rcu:
                    if inserted_fact:
                        self.hybrid_memory.hot_excise(sid, update_cstar=False)
                    if inserted_spec:
                        self._enrollment_specs.pop(sid, None)
                    if ledger_committed:
                        if self.ledger.wal is None:
                            self.ledger._restore_state(ledger_snap)
                        else:
                            self._serving_fenced_reason = f"ENROLL_PUBLISH_FAILED:{sid}:{type(exc).__name__}"
                raise
            return {
                "fact_id": sid,
                "admitted": True,
                "reason": reason,
                "tier": HybridTier.NON_PARAMETRIC.value,
                "rcu_epoch": ep,
                "ledger_entry_hash": ev.entry_hash,
                "storage_bytes": self.hybrid_memory.storage_bytes_breakdown(),
            }

    def retrieve_episodic(
        self,
        query: str,
        *,
        top_k: int = 1,
        prefer_bm25: bool = True,
    ) -> List[Tuple[str, float, str, str]]:
        """Retrieve matching facts from the exact-unlearning non-parametric `N` tier."""
        with self._write_lock:
            self._assert_not_fenced()
            q_emb: Optional[np.ndarray] = None
            if self.hybrid_memory.dense.vectors:
                if hasattr(self.backend, "encode_embeddings_only"):
                    q_emb = np.asarray(self.backend.encode_embeddings_only([str(query)]), dtype=np.float64)[0]  # type: ignore[attr-defined]
                else:
                    e_arr, _, _ = self.backend.encode_views_and_logits([str(query)])
                    q_emb = np.asarray(e_arr[0], dtype=np.float64)
            return self.hybrid_memory.retrieve(query, query_embedding=q_emb, top_k=top_k, prefer_bm25=prefer_bm25)

    def storage_accounting_report(self) -> Dict[str, Any]:
        """Honest end-to-end storage byte accounting summing parametric LoRA/heads, router slots,
        and non-parametric hybrid memory (closing hidden router-slot byte omissions!).
        """
        with self._write_lock:
            slot_persistent_b = sum(int(sl.persistent_bytes()) for sl in self.router.active_slots.values())

            def _verb_idx_bytes(v_idx: Any) -> int:
                if isinstance(v_idx, np.ndarray):
                    return int(v_idx.nbytes)
                if isinstance(v_idx, (tuple, list)):
                    return int(len(v_idx) * 8)
                return 0

            head_b = sum(
                int(h.delta_w.nbytes + h.delta_b.nbytes + _verb_idx_bytes(h.verbalizer_indices))
                for h in self.heads.values()
            )
            lora_b = sum(
                int(
                    sum(
                        int(ly.lora_A.nbytes + ly.lora_B.nbytes)
                        for ly in getattr(sd, "layers", ())
                    )
                )
                for sd in self.lora_sidecars.values()
            )
            exact_lora_b = sum(
                int(getattr(sd, "persistent_bytes_compressed", lambda: 0)())
                for sd in self.exact_lora_sidecars.values()
            )
            comp_art_b = sum(
                int(getattr(a, "persistent_bytes", lambda: getattr(a, "compressed_bytes", 0))())
                for a in self.compressed_artifacts.values()
            )
            replay_spec_b = 0
            for spec in self._enrollment_specs.values():
                if "packet" in spec and isinstance(spec["packet"], (bytes, bytearray)):
                    replay_spec_b += len(spec["packet"])
                else:
                    for key in ("train_data", "val_data", "train_pairs", "val_pairs"):
                        seq = spec.get(key)
                        if seq:
                            replay_spec_b += len(repr(seq).encode("utf-8", errors="replace"))
            nonparam = self.hybrid_memory.storage_bytes_breakdown()
            n_param = len(self.router.active_slots)
            param_total = slot_persistent_b + head_b + lora_b + exact_lora_b + comp_art_b
            return {
                "n_parametric_skills": n_param,
                "n_nonparametric_facts": int(nonparam["n_items"]),
                "router_slots_persistent_bytes": slot_persistent_b,
                "heads_bytes": head_b,
                "lora_sidecars_bytes": lora_b,
                "exact_lora_sidecars_bytes": exact_lora_b,
                "compressed_artifacts_bytes": comp_art_b,
                "retained_replay_specs_bytes": replay_spec_b,
                "parametric_total_bytes": param_total,
                "parametric_mean_kib_per_skill": round((param_total / max(n_param, 1)) / 1024.0, 2) if n_param else 0.0,
                "nonparametric_breakdown": nonparam,
                "grand_total_bytes": param_total + int(nonparam["combined_total_bytes"]),
            }

    def drop_raw_training_corpora(self) -> int:
        """Release retained raw training/validation corpora from `_enrollment_specs` to bound RAM (`VF-0076`)."""
        with self._write_lock:
            freed = 0
            for spec in self._enrollment_specs.values():
                for k in ("train_data", "val_data", "train_pairs", "val_pairs"):
                    if k in spec and spec[k] is not None:
                        spec[k] = None
                        freed += 1
            return freed

    def _commit_rcu_snapshot(self) -> int:
        with self._write_lock:
            snap = self._build_snapshot(epoch=self.rcu_pool.active_epoch + 1)
            return self.rcu_pool.stage_and_commit(snap)

    def learn_skill(
        self,
        skill_id: str,
        train_data: Sequence[Union[Dict[str, Any], Tuple[str, Any]]],
        val_data: Optional[Sequence[Union[Dict[str, Any], Tuple[str, Any]]]] = None,
        *,
        lane: Union[str, SkillLane] = "content",
        role_key: Optional[str] = None,
        verbalizers: Optional[Sequence[str]] = None,
        use_lora: bool = False,
        lora_sidecar: Optional[Gated28LayerLoRASidecar] = None,
        max_p4_spectral_norm: float = 1.0,
        use_lemma_c_plus: bool = False,
        target_w_cert_nats: float = 0.48,
        max_w_cert_nats: float = 1.00,
        hard_w_cert_cap: bool = False,
        tier: Union[str, RevocabilityTier] = RevocabilityTier.TIME_LOCKED,
        unlock_cycle: int = 0,
        compress_64kib: Optional[bool] = None,
        pinned_epoch_id: Optional[int] = None,
        evidence_eval_fn: Optional[Callable[[np.random.Generator, int], int]] = None,
        proposer_id: str = "default",
    ) -> SkillEnrollmentReport:
        """Learn, certify, gate, and atomically enroll a revocable skill module.

        1. Checks C* sticky tombstones & role ownership (0 decoy/tombstone readmissions).
        2. Fits strictly own-route Dual-View `(E + H)` slot + 16D OOF Subspace Gate (`DelSHA == 0`).
        3. Fits strictly convex Class-W-metric residual head via pure-NumPy L-BFGS (+ Lemma C cert).
        4. Optionally enforces Wall-3 VRF-blinded e-process admission (`evidence_eval_fn`).
        5. Optionally initializes & hard-`p4`-caps a multi-layer Gated LoRA sidecar (B.2).
        6. Commits atomically into `TwoWorldLedger` (D_audit) + `ThreeSlotRCUPool` (D_serve).
        """
        lane_enum = SkillLane(lane)
        tier_enum = RevocabilityTier(tier)
        has_deep_lora_request = bool(use_lora or lora_sidecar is not None)
        # Prompt-7 Guard #2: Strict `Lemma C+` scope separation — never apply last-layer
        # `Lemma C+` (0.42 nats on frozen `h_28`) to a multi-layer LoRA-shifted hidden state!
        if use_lemma_c_plus and has_deep_lora_request:
            raise ValueError(
                "Prompt-7 Guard #2 Violation: Lemma C+ is strictly scoped to last-layer "
                "ConvexResidualHead (use_lora=False) edits and cannot be applied to a "
                "multi-layer LoRA-shifted h_28."
            )
        use_codec = self.enable_64kib_codec if compress_64kib is None else bool(compress_64kib)
        ep_id = (
            self.current_sleep_epoch
            if pinned_epoch_id is None
            else require_strict_int(pinned_epoch_id, "pinned_epoch_id", min_value=0)
        )
        new_codec_ep: Optional[ImmutableClassWBasisCodec] = None
        if ep_id in self.basis_codecs:
            codec_ep = self.basis_codecs[ep_id]
        elif 0 in self.basis_codecs:
            # Share immutable Epoch-0 Class-W basis for epoch >= 1 (`VF-0240`) so cold rebuild & GC+re-pin match bit-for-bit!
            new_codec_ep = self.basis_codecs[0].with_epoch_shared(ep_id)
            codec_ep = new_codec_ep
        else:
            new_codec_ep = ImmutableClassWBasisCodec.fit_from_class_w(
                self._cw_E, self._cw_H_anchor, self.g_final, self.h_projector, epoch_id=ep_id
            )
            codec_ep = new_codec_ep
        resolved_role = role_key if role_key is not None else f"skill_role:{skill_id}"

        # CRITICAL `VF-0003` & `W07-A48-R2-F08`: Atomic locked pre-check on C* BEFORE allocating train/val arrays!
        ok_pre_early, _ = self.ledger.cstar.precheck_new_enrollment(skill_id, resolved_role)
        if not ok_pre_early:
            admitted, reason, ev = self.ledger.enroll_skill(
                skill_id=skill_id,
                payload_sha256=sha256_bytes(b"REJECTED_PRECHECK"),
                role_key=resolved_role,
            )
            if admitted:
                raise RuntimeError(
                    f"C* pre-check security invariant violated: ledger unexpectedly admitted blocked skill {skill_id!r}."
                )
            return SkillEnrollmentReport(
                skill_id=skill_id,
                admitted=False,
                reason=reason,
                lane=lane_enum.value,
                role_key=resolved_role,
                ledger_entry_hash=ev.entry_hash,
            )

        # Normalize & deterministic split if val_data omitted; fail closed on empty train_data / val_data=[]
        tr_prompts_all, tr_y_all, verb_list = _normalize_dataset(train_data, verbalizers=verbalizers)
        if not tr_prompts_all:
            raise ValueError("learn_skill requires non-empty train_data.")
        if val_data is None:
            split = max(1, int(round(0.8 * len(tr_prompts_all))))
            if split >= len(tr_prompts_all) and len(tr_prompts_all) >= 2:
                split = len(tr_prompts_all) - 1
            tr_prompts, tr_y = tr_prompts_all[:split], tr_y_all[:split]
            va_prompts, va_y = tr_prompts_all[split:], tr_y_all[split:]
            if not va_prompts:
                va_prompts, va_y = tr_prompts, tr_y
        else:
            tr_prompts, tr_y = tr_prompts_all, tr_y_all
            va_prompts, va_y, _ = _normalize_dataset(val_data, verbalizers=verb_list)
            if not va_prompts:
                raise ValueError("learn_skill requires non-empty val_data when explicitly provided.")

        if hasattr(self.backend, "encode_all_views_and_logits"):
            e_tr, h_tr, hm_tr, z_tr = self.backend.encode_all_views_and_logits(tr_prompts)  # type: ignore[attr-defined]
            e_va, h_va, _hm_va, z_va = self.backend.encode_all_views_and_logits(va_prompts)  # type: ignore[attr-defined]
        else:
            e_tr, h_tr, z_tr = self.backend.encode_views_and_logits(tr_prompts)
            e_va, h_va, z_va = self.backend.encode_views_and_logits(va_prompts)
            hm_tr = None
        verb_ids = self.backend.resolve_verbalizer_ids(verb_list)

        slot = self.router.fit_slot(
            skill_id=skill_id,
            e_train=e_tr,
            h_train=h_tr,
            lane=lane_enum,
            role_key=resolved_role,
            texts_train=tr_prompts,
            h_mid_train=hm_tr,
        )

        cert_plus: Optional[LemmaCPlusCertificate] = None
        if use_lemma_c_plus:
            head, cert_plus = fit_lemma_c_plus_residual_head(
                skill_id=skill_id,
                H_train=h_tr,
                z_base_train=z_tr,
                y_train_local=np.asarray(tr_y, dtype=np.int64),
                H_val=h_va,
                z_base_val=z_va,
                y_val_local=np.asarray(va_y, dtype=np.int64),
                verbalizer_indices=verb_ids,
                g_final=self.g_final,
                norm_bias=self.norm_bias,
                norm_kind=self.norm_kind,
                slot=slot,
                h_projector=self.h_projector,
                medoid_weight=self.router_config.medoid_weight,
                centroid_weight=self.router_config.centroid_weight,
                target_w_cert_nats=target_w_cert_nats,
                max_w_cert_nats=max_w_cert_nats,
                hard_cap=hard_w_cert_cap,
            )
        else:
            head = fit_convex_full_class_residual_head(
                skill_id=skill_id,
                H_train=h_tr,
                z_base_train=z_tr,
                y_train_local=np.asarray(tr_y, dtype=np.int64),
                H_val=h_va,
                z_base_val=z_va,
                y_val_local=np.asarray(va_y, dtype=np.int64),
                verbalizer_indices=verb_ids,
                classw_metric=self.classw_metric,
                g_final=self.g_final,
                norm_bias=self.norm_bias,
                norm_kind=self.norm_kind,
            )
            if not has_deep_lora_request:
                cert_plus = compute_lemma_c_plus_cert(
                    head.delta_w,
                    head.delta_b,
                    self.g_final,
                    is_full_vocab=False,
                    slot=slot,
                    h_projector=self.h_projector,
                    medoid_weight=self.router_config.medoid_weight,
                    centroid_weight=self.router_config.centroid_weight,
                    norm_bias=self.norm_bias,
                    norm_kind=self.norm_kind,
                )

        comp_artifact: Optional[CompressedSkillArtifact] = None
        if use_codec and slot.lane != SkillLane.SAFETY:
            comp_artifact = compress_skill_artifact(
                slot,
                head,
                codec_ep,
                tier=tier_enum,
                unlock_cycle=unlock_cycle,
                e_train_cal=e_tr,
                h_view_cal=self.h_projector.project(h_tr),
                router_cfg=self.router_config,
                H_train_raw=None if use_lemma_c_plus else h_tr,
                z_base_train=None if use_lemma_c_plus else z_tr,
                y_train_local=None if use_lemma_c_plus else np.asarray(tr_y, dtype=np.int64),
                H_val_raw=None if use_lemma_c_plus else h_va,
                z_base_val=None if use_lemma_c_plus else z_va,
                y_val_local=None if use_lemma_c_plus else np.asarray(va_y, dtype=np.int64),
                classw_metric=self.classw_metric,
            )
            slot, head = comp_artifact.decode(codec_ep)
            if not has_deep_lora_request:
                cert_plus = compute_lemma_c_plus_cert(
                    head.delta_w,
                    head.delta_b,
                    self.g_final,
                    is_full_vocab=False,
                    slot=slot,
                    h_projector=self.h_projector,
                    medoid_weight=self.router_config.medoid_weight,
                    centroid_weight=self.router_config.centroid_weight,
                    norm_bias=self.norm_bias,
                    norm_kind=self.norm_kind,
                )

        custom_lora_input = lora_sidecar
        resolved_lora: Optional[Gated28LayerLoRASidecar] = None
        p4_val: Optional[float] = None
        caller_p4_cap = require_finite_float(
            max_p4_spectral_norm, "max_p4_spectral_norm", min_value=0.0, strict_min=True
        )
        if custom_lora_input is not None:
            parent_p4_cap = require_finite_float(
                custom_lora_input.max_spectral_norm,
                "lora_sidecar.max_spectral_norm",
                min_value=0.0,
                strict_min=True,
            )
            eff_parent_cap = min(caller_p4_cap, parent_p4_cap)
            if custom_lora_input.num_layers != self.backend.num_layers or len(custom_lora_input.layers) != self.backend.num_layers:
                raise ValueError(
                    f"custom lora_sidecar num_layers ({custom_lora_input.num_layers}/{len(custom_lora_input.layers)}) "
                    f"!= backend num_layers ({self.backend.num_layers})."
                )
            deep_d = int(self.deep_lora_bank.d_model)
            cloned_layers: List[GatedLoRALayer] = []
            for l_i, ly in enumerate(custom_lora_input.layers):
                b_arr = np.asarray(ly.lora_B)
                a_arr = np.asarray(ly.lora_A)
                if b_arr.ndim != 2 or b_arr.shape[0] != deep_d:
                    raise ValueError(
                        f"custom lora_sidecar layer {l_i} lora_B shape {b_arr.shape} != deep_d_model={deep_d}."
                    )
                if a_arr.ndim != 2 or a_arr.shape[1] != deep_d:
                    raise ValueError(
                        f"custom lora_sidecar layer {l_i} lora_A shape {a_arr.shape} != deep_d_model={deep_d}."
                    )
                ly_cap = require_finite_float(
                    ly.max_spectral_norm,
                    f"lora_sidecar.layers[{l_i}].max_spectral_norm",
                    min_value=0.0,
                    strict_min=True,
                )
                # Enforce min(caller, parent, layer) on EVERY layer (`VF-0241`)!
                eff_ly_cap = min(eff_parent_cap, ly_cap)
                cloned_layers.append(
                    GatedLoRALayer(
                        layer_idx=ly.layer_idx,
                        lora_A=ly.lora_A.copy(),
                        lora_B=ly.lora_B.copy(),
                        rank=ly.rank,
                        alpha=ly.alpha,
                        max_spectral_norm=eff_ly_cap,
                    )
                )
            use_lora = True
            resolved_lora = Gated28LayerLoRASidecar(
                skill_id=skill_id,
                d_in=custom_lora_input.d_in,
                d_out=custom_lora_input.d_out,
                num_layers=custom_lora_input.num_layers,
                rank=custom_lora_input.rank,
                alpha=custom_lora_input.alpha,
                max_spectral_norm=eff_parent_cap,
                seed=0,
            )
            resolved_lora.layers = cloned_layers
            cap_info = resolved_lora.enforce_all_caps()
            p4_val = float(cap_info["max_p4_after_cap"])
            if p4_val > eff_parent_cap + 1e-12:
                raise ValueError(f"Compiled custom LoRA spectral norm {p4_val} exceeds cap {eff_parent_cap}.")
        elif use_lora:
            deep_d = int(self.deep_lora_bank.d_model)
            seed_int = int.from_bytes(hashlib.sha256(skill_id.encode("utf-8")).digest()[:4], "little")
            r_lora = min(16, max(2, deep_d // 4))
            resolved_lora = Gated28LayerLoRASidecar(
                skill_id=skill_id,
                d_in=deep_d,
                d_out=deep_d,
                num_layers=self.backend.num_layers,
                rank=r_lora,
                alpha=32.0,
                max_spectral_norm=max_p4_spectral_norm,
                seed=seed_int,
            )
            # Fit deterministic own-route low-rank plastic update on layers `> l_star` from
            # the skill's discriminative `head.delta_w` (falling back to centered `h_tr` or
            # decoder-layer states when `word_embed_proj_dim != hidden_size`, e.g. OPT-350M `B02-F11`),
            # replacing dead zero-init `lora_B = 0` while preserving exact Hot == Cold & hard p4 cap!
            dw64 = np.asarray(head.delta_w, dtype=np.float64)
            dw_norm = float(np.linalg.norm(dw64))
            fit_source: Optional[np.ndarray] = None
            target_p4 = min(0.15, 0.25 * float(max_p4_spectral_norm))
            if dw_norm > 1e-12 and h_tr.shape[0] > 0 and dw64.ndim == 2 and int(dw64.shape[1]) == deep_d:
                fit_source = dw64
            elif h_tr.shape[0] >= 1 and h_tr.ndim == 2 and int(h_tr.shape[1]) == deep_d:
                h_src = np.asarray(h_tr, dtype=np.float64)
                if h_src.shape[0] >= 2:
                    h_centered = h_src - np.mean(h_src, axis=0, keepdims=True)
                    if float(np.linalg.norm(h_centered)) > 1e-12:
                        h_src = h_centered
                if float(np.linalg.norm(h_src)) > 1e-12:
                    fit_source = h_src
                    target_p4 = min(0.05, 0.25 * float(max_p4_spectral_norm))
            elif hasattr(self.backend, "encode_layer_classw_states") and tr_prompts:
                layer_hs = self.backend.encode_layer_classw_states(tr_prompts)  # type: ignore[attr-defined]
                for arr_l in reversed(layer_hs):
                    a_l = np.asarray(arr_l, dtype=np.float64)
                    if a_l.ndim == 2 and a_l.shape[0] >= 1 and int(a_l.shape[1]) == deep_d:
                        if a_l.shape[0] >= 2:
                            a_c = a_l - np.mean(a_l, axis=0, keepdims=True)
                            if float(np.linalg.norm(a_c)) > 1e-12:
                                a_l = a_c
                        if float(np.linalg.norm(a_l)) > 1e-12:
                            fit_source = a_l
                            target_p4 = min(0.05, 0.25 * float(max_p4_spectral_norm))
                            break
            if fit_source is not None:
                _, s_dw, vt_dw = np.linalg.svd(fit_source, full_matrices=False)
                k_fit = min(r_lora, int(vt_dw.shape[0]), int(np.sum(s_dw > 1e-12)))
                if k_fit > 0:
                    basis_fit = vt_dw[:k_fit]  # [k_fit, deep_d] orthonormal rows
                    a_fit = np.zeros((r_lora, deep_d), dtype=np.float32)
                    b_fit = np.zeros((deep_d, r_lora), dtype=np.float32)
                    a_fit[:k_fit, :] = basis_fit.astype(np.float32)
                    b_scale_per_layer = target_p4 / max(resolved_lora.layers[0].scaling, 1e-8)
                    b_fit[:, :k_fit] = (basis_fit.T * b_scale_per_layer).astype(np.float32)
                    for l_i, ly in enumerate(resolved_lora.layers):
                        if not self.deep_lora_bank.is_layer_frozen(l_i):
                            ly.lora_A = a_fit.copy()
                            ly.lora_B = b_fit.copy()
            cap_info = resolved_lora.enforce_all_caps()
            p4_val = float(cap_info["max_p4_after_cap"])

        artifact_digest = sha256_bytes(
            canonical_json_bytes(
                {
                    "slot_sha": slot.canonical_digest(),
                    "head_sha": head.canonical_digest(),
                    "lora_sha": resolved_lora.canonical_digest() if resolved_lora is not None else None,
                }
            )
        )

        lora_init_mode = (
            "custom_supplied_lora_sidecar"
            if custom_lora_input is not None
            else ("untrained_svd_projection_init" if resolved_lora is not None else "none")
        )
        reported_val_acc = head.val_accuracy if resolved_lora is None else None
        val_acc_source = (
            "frozen_base_convex_residual_head"
            if resolved_lora is None
            else (
                "custom_lora_sidecar_not_evaluated"
                if custom_lora_input is not None
                else "untrained_svd_lora_not_evaluated"
            )
        )

        verdict: Optional[EProcessVerdict] = None
        if evidence_eval_fn is not None:
            verdict = self.evidence_gate.evaluate_candidate(
                artifact_bytes=artifact_digest.encode("ascii"),
                eval_fn=evidence_eval_fn,
                proposer_id=proposer_id,
            )
            if not verdict.accepted:
                return SkillEnrollmentReport(
                    skill_id=skill_id,
                    admitted=False,
                    reason=f"EVIDENCE_REJECTED:{verdict.stopped_reason}",
                    lane=lane_enum.value,
                    role_key=resolved_role,
                    selected_head_tag=head.selected_tag,
                    val_accuracy=reported_val_acc,
                    w_cert_exact_nats=head.w_cert_exact_nats,
                    w_cert_plus_nats=cert_plus.w_cert_plus_nats if cert_plus is not None else None,
                    tv_bound_plus=cert_plus.tv_bound_plus if cert_plus is not None else None,
                    kl_bound_plus_nats=cert_plus.kl_bound_plus_nats if cert_plus is not None else None,
                    bhattacharyya_floor_plus=cert_plus.bhattacharyya_floor_plus if cert_plus is not None else None,
                    evidence_verdict=verdict,
                    frozen_head_val_accuracy=head.val_accuracy,
                    lora_init_mode=lora_init_mode,
                    val_accuracy_source=val_acc_source,
                )

        with self._write_lock:
            self._assert_not_fenced()
            if not self.rcu_pool.wait_for_free_slot():
                raise RuntimeError(
                    f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
                )
            ok_pre, _ = self.ledger.cstar.precheck_new_enrollment(skill_id, resolved_role)
            if not ok_pre:
                admitted, reason, ev = self.ledger.enroll_skill(
                    skill_id=skill_id,
                    payload_sha256=artifact_digest,
                    role_key=resolved_role,
                    metadata={
                        "lane": lane_enum.value,
                        "selected_head_tag": head.selected_tag,
                        "compressed_64kib": use_codec,
                    },
                    tier=tier_enum,
                    unlock_cycle=unlock_cycle,
                    pinned_epoch_id=ep_id,
                )
                return SkillEnrollmentReport(
                    skill_id=skill_id,
                    admitted=admitted,
                    reason=reason,
                    lane=lane_enum.value,
                    role_key=resolved_role,
                    ledger_entry_hash=ev.entry_hash,
                    tier=tier_enum.value,
                    pinned_epoch_id=ep_id,
                    compressed_64kib=use_codec,
                )

            # Stage ALL in-memory serving planes tracking strict per-call ownership so duplicate rollback
            # can NEVER destroy an incumbent owner (`W07-A43-R2-F04`, `W07-A43-R2-F16`)!
            added_codec = new_codec_ep is not None and ep_id not in self.basis_codecs
            prev_kv_sessions = dict(self.kv_sessions)
            ledger_snap = self.ledger._snapshot_state()
            ledger_committed = False
            published_rcu = False
            prev_rcu_ep = self.rcu_pool.active_epoch
            inserted_router = False
            inserted_head = False
            inserted_artifact = False
            inserted_lora = False
            inserted_deep = False
            inserted_comp = False
            inserted_spec = False
            try:
                if added_codec and new_codec_ep is not None:
                    self.basis_codecs[ep_id] = new_codec_ep
                if not self.router.enroll(slot, check_cstar=False):
                    raise RuntimeError(f"Router unexpectedly rejected admitted skill {skill_id!r}.")
                inserted_router = True
                self.heads[skill_id] = head
                inserted_head = True
                if comp_artifact is not None:
                    self.compressed_artifacts[skill_id] = comp_artifact
                    inserted_artifact = True
                if resolved_lora is not None:
                    self.lora_sidecars[skill_id] = resolved_lora
                    inserted_lora = True
                    if not self.deep_lora_bank.enroll_sidecar(
                        resolved_lora,
                        lane=lane_enum,
                        gate_fn=lambda q_ctx, sid=skill_id: (
                            isinstance(q_ctx, dict) and sid in q_ctx.get("open_gates", ())
                        ),
                        role_key=resolved_role,
                        check_cstar=False,
                        _allow_pre_ledger_stage=True,
                    ):
                        raise RuntimeError(f"DeepCompositionalBankV2 unexpectedly rejected admitted skill {skill_id!r}.")
                    inserted_deep = True

                # Register into Exact-Z 2^-12 compositional bank (include 2^-12 lattice rounding oscillation bound
                # when non-zero so `osc(dequantize(quantize(dz))) <= w_cert_nats` holds unconditionally!)
                vocab_size = self.backend.vocab_size
                base_w_cert = float(
                    cert_plus.w_cert_plus_nats
                    if (use_lemma_c_plus and cert_plus is not None)
                    else (head.w_cert_exact_nats or 0.0)
                )
                quant_osc_margin = (1.0 / float(COMP_QUANTUM_SCALE)) if base_w_cert > 0.0 else 0.0
                comp_skill = ExactCompositionalSkill(
                    skill_id=skill_id,
                    lane=lane_enum,
                    delta_z_fn=lambda q_ctx, h=head, vs=vocab_size: quantize_delta_z(
                        h.delta_logits_full(q_ctx["h"], vs)
                    ),
                    gate_fn=lambda q_ctx, sid=skill_id: sid in q_ctx["open_gates"],
                    w_cert_nats=base_w_cert + quant_osc_margin,
                    role_key=resolved_role,
                )
                if not self.comp_bank.enroll(comp_skill, check_cstar=False, _allow_pre_ledger_stage=True):
                    raise RuntimeError(f"ExactCompositionalBank unexpectedly rejected admitted skill {skill_id!r}.")
                inserted_comp = True
                # Freeze immutable canonical `(str(prompt), int(label_idx))` tuples so post-enrollment caller
                # mutations to input dicts/lists can NEVER break Cold rebuild parity (`VF-0077`)!
                frozen_train_spec = tuple((str(p), int(y)) for p, y in zip(tr_prompts_all, tr_y_all))
                frozen_val_spec = (
                    tuple((str(p), int(y)) for p, y in zip(va_prompts, va_y))
                    if val_data is not None
                    else None
                )
                self._enrollment_specs[skill_id] = {
                    "mode": "residual",
                    "train_data": frozen_train_spec,
                    "val_data": frozen_val_spec,
                    "lane": lane_enum.value,
                    "role_key": resolved_role,
                    "verbalizers": tuple(verb_list),
                    "use_lora": use_lora,
                    "custom_lora_sidecar": resolved_lora if custom_lora_input is not None else None,
                    "max_p4_spectral_norm": max_p4_spectral_norm,
                    "use_lemma_c_plus": use_lemma_c_plus,
                    "target_w_cert_nats": target_w_cert_nats,
                    "max_w_cert_nats": max_w_cert_nats,
                    "hard_w_cert_cap": hard_w_cert_cap,
                    "tier": tier_enum.value,
                    "unlock_cycle": int(unlock_cycle),
                    "compress_64kib": use_codec,
                    "pinned_epoch_id": ep_id,
                }
                inserted_spec = True
                # Prompt-7 Guard #3: invalidate stale KV sessions BEFORE durable commit/RCU flip so
                # a cleanup failure never rolls back an already-published enrollment (`VF-0243`).
                self._clear_sessions_safely()

                admitted, reason, ev = self.ledger.enroll_skill(
                    skill_id=skill_id,
                    payload_sha256=artifact_digest,
                    role_key=resolved_role,
                    metadata={
                        "lane": lane_enum.value,
                        "selected_head_tag": head.selected_tag,
                        "compressed_64kib": use_codec,
                    },
                    tier=tier_enum,
                    unlock_cycle=unlock_cycle,
                    pinned_epoch_id=ep_id,
                )
                if not admitted:
                    if inserted_router:
                        self.router.hot_excise(skill_id, update_cstar=False)
                    if inserted_comp:
                        self.comp_bank.hot_excise(skill_id, update_cstar=False)
                    if inserted_deep:
                        self.deep_lora_bank.hot_excise(skill_id, update_cstar=False)
                    if inserted_head:
                        self.heads.pop(skill_id, None)
                    if inserted_artifact:
                        self.compressed_artifacts.pop(skill_id, None)
                    if inserted_lora:
                        self.lora_sidecars.pop(skill_id, None)
                    if inserted_spec:
                        self._enrollment_specs.pop(skill_id, None)
                    if added_codec:
                        self.basis_codecs.pop(ep_id, None)
                    self.kv_sessions = prev_kv_sessions
                    return SkillEnrollmentReport(
                        skill_id=skill_id,
                        admitted=False,
                        reason=reason,
                        lane=lane_enum.value,
                        role_key=resolved_role,
                        ledger_entry_hash=ev.entry_hash,
                        tier=tier_enum.value,
                        pinned_epoch_id=ep_id,
                        compressed_64kib=use_codec,
                    )
                ledger_committed = True
                self.comp_bank.clear_staged_pending(skill_id)
                self.deep_lora_bank.clear_staged_pending(skill_id)
                self._commit_rcu_snapshot()
                published_rcu = True
            except Exception as exc:
                self.comp_bank.clear_staged_pending(skill_id)
                self.deep_lora_bank.clear_staged_pending(skill_id)
                if self.rcu_pool.active_epoch > prev_rcu_ep:
                    published_rcu = True
                if not published_rcu:
                    if inserted_router:
                        self.router.hot_excise(skill_id, update_cstar=False)
                    if inserted_comp:
                        self.comp_bank.hot_excise(skill_id, update_cstar=False)
                    if inserted_deep:
                        self.deep_lora_bank.hot_excise(skill_id, update_cstar=False)
                    if inserted_head:
                        self.heads.pop(skill_id, None)
                    if inserted_artifact:
                        self.compressed_artifacts.pop(skill_id, None)
                    if inserted_lora:
                        self.lora_sidecars.pop(skill_id, None)
                    if inserted_spec:
                        self._enrollment_specs.pop(skill_id, None)
                    if added_codec:
                        self.basis_codecs.pop(ep_id, None)
                    self.kv_sessions = prev_kv_sessions
                    if ledger_committed:
                        if self.ledger.wal is None:
                            self.ledger._restore_state(ledger_snap)
                        else:
                            self._serving_fenced_reason = f"ENROLL_PUBLISH_FAILED:{skill_id}:{type(exc).__name__}"
                raise

        lora_bytes = (
            sum(int(ly.lora_A.nbytes + ly.lora_B.nbytes) for ly in resolved_lora.layers)
            if resolved_lora is not None
            else 0
        )
        persisted_sz = (
            comp_artifact.persistent_bytes()
            if comp_artifact is not None
            else (slot.persistent_bytes() + head.persistent_bytes())
        ) + lora_bytes
        return SkillEnrollmentReport(
            skill_id=skill_id,
            admitted=True,
            reason=reason,
            lane=lane_enum.value,
            role_key=resolved_role,
            selected_head_tag=head.selected_tag,
            val_accuracy=reported_val_acc,
            w_cert_exact_nats=head.w_cert_exact_nats,
            w_cert_plus_nats=cert_plus.w_cert_plus_nats if cert_plus is not None else None,
            tv_bound_plus=cert_plus.tv_bound_plus if cert_plus is not None else None,
            kl_bound_plus_nats=cert_plus.kl_bound_plus_nats if cert_plus is not None else None,
            bhattacharyya_floor_plus=cert_plus.bhattacharyya_floor_plus if cert_plus is not None else None,
            p4_lora_spectral_norm=p4_val,
            persistent_bytes=persisted_sz,
            ledger_entry_hash=ev.entry_hash,
            evidence_verdict=verdict,
            tier=tier_enum.value,
            pinned_epoch_id=ep_id,
            compressed_64kib=use_codec,
            frozen_head_val_accuracy=head.val_accuracy,
            lora_init_mode=lora_init_mode,
            val_accuracy_source=val_acc_source,
        )

    def register_kv_session(
        self,
        session_id: str,
        kv_cache: ForkKVCache,
        *,
        active_skills_by_pos: Sequence[Sequence[str]],
        step_forward_fn: Optional[
            Callable[
                [np.ndarray, Optional[List[Tuple[np.ndarray, np.ndarray]]], int],
                Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]],
            ]
        ] = None,
        emitted_positions: Optional[Sequence[int]] = None,
        prompt_length: Optional[int] = None,
        regenerate_fn: Optional[Callable[[ForkKVCache, int], Tuple[Optional[np.ndarray], ForkKVCache]]] = None,
    ) -> None:
        """Register an active multi-turn `ForkKVCache` session for exact excision replay.

        Rejects any session referencing already-tombstoned or sticky-refused skills in either
        `active_skills_by_pos` or `kv_cache.segments`.
        """
        with self._write_lock:
            self._assert_not_fenced()
            if len(active_skills_by_pos) != kv_cache.seq_len:
                raise ValueError(
                    f"active_skills_by_pos length {len(active_skills_by_pos)} != kv_cache.seq_len {kv_cache.seq_len}."
                )
            norm_pos = [tuple(str(s) for s in pos_ids) for pos_ids in active_skills_by_pos]
            referenced_skills: set[str] = set(kv_cache.all_ancestors())
            for pos_ids in norm_pos:
                referenced_skills.update(pos_ids)
            dead_skills = (
                self.ledger.cstar.tombstoned_skills
                | self.ledger.cstar.sticky_refused_skills
                | self.ledger.cstar.graduated_skills
            )
            tomb_hits = sorted(referenced_skills & dead_skills)
            if tomb_hits:
                raise ValueError(
                    f"Cannot register KV session {session_id!r} containing tombstoned/refused skill(s): {tomb_hits}."
                )
            emitted_set: set[int] = set()
            if emitted_positions is not None:
                for p in emitted_positions:
                    p_int = int(p)
                    if p_int < 0 or p_int >= kv_cache.seq_len:
                        raise ValueError(f"emitted_positions index {p_int} out of bounds for seq_len={kv_cache.seq_len}.")
                    emitted_set.add(p_int)
            if prompt_length is not None:
                p_len = int(prompt_length)
                if p_len < 0 or p_len > kv_cache.seq_len:
                    raise ValueError(f"prompt_length={p_len} out of bounds for seq_len={kv_cache.seq_len}.")
                emitted_set.update(range(p_len, kv_cache.seq_len))
            self.kv_sessions[str(session_id)] = {
                "kv_cache": kv_cache,
                "active_skills_by_pos": norm_pos,
                "step_forward_fn": step_forward_fn,
                "emitted_positions": frozenset(emitted_set),
                "regenerate_fn": regenerate_fn,
                "last_replayed_boundary": None,
                "last_logits": None,
            }

    def set_deep_composition_mode(self, mode: str) -> None:
        """Switch unified multi-layer hook mode between Track 3 `'gesb_z'` and Track 1 `'exact_z'`
        without ever double-hooking (Prompt-7 Guard #1).
        """
        if mode not in ("gesb_z", "exact_z"):
            raise ValueError(f"deep_composition_mode must be 'gesb_z' or 'exact_z', got {mode!r}.")
        with self._write_lock:
            self.deep_composition_mode = mode
            if isinstance(self.backend, HuggingFaceBackend):
                if mode == "gesb_z":
                    self.backend.attach_deep_compositional_bank(self.deep_lora_bank)
                else:
                    if self.hf_lora_manager is None:
                        self.hf_lora_manager = HuggingFaceGatedLoRAManager(
                            hf_backend=self.backend,
                            config=self.generative_lora_config,
                            cstar=self.ledger.cstar,
                            attach_immediately=False,
                        )
                    self.backend.attach_exact_quantized_lora_manager(self.hf_lora_manager)

    def excise_and_replay_kv_sessions(self, excised_skill_id: str) -> int:
        """Truncate & selectively replay any `ForkKVCache` session contaminated by `excised_skill_id`.

        Snapshots `list(self.kv_sessions.items())` under `_write_lock` (`VF-0244`) and validates
        rebuilt sessions against dead C* skills so a stale callback cannot re-install poisoned KV (`VF-0246`).
        """
        replayed_count = 0
        with self._write_lock:
            session_items = list(self.kv_sessions.items())
            cstar_rev_init = self.ledger.cstar.revision
            dead_skills: Set[str] = (
                set(self.ledger.cstar.tombstoned_skills)
                | set(self.ledger.cstar.sticky_refused_skills)
                | set(self.ledger.cstar.refused_history)
                | set(self.ledger.cstar.graduated_skills)
                | {str(excised_skill_id)}
            )
            live_surv: Set[str] = set(self.ledger.cstar.active_skills) - dead_skills
        for sess_id, sess in session_items:
            kv_cache: ForkKVCache = sess["kv_cache"]
            pos_list: List[Tuple[str, ...]] = sess["active_skills_by_pos"]
            t0_pos = next((idx for idx, sids in enumerate(pos_list) if excised_skill_id in sids), None)
            t0_seg: Optional[int] = None
            if kv_cache.segments:
                seg_idx = kv_cache.earliest_contaminated_segment(excised_skill_id)
                if seg_idx is not None:
                    t0_seg = kv_cache.segments[seg_idx].start_pos
            candidates = [c for c in (t0_pos, t0_seg) if c is not None]
            if not candidates:
                continue
            t0 = min(candidates)
            replayed_count += 1
            step_fn = sess["step_forward_fn"]
            regen_fn = sess.get("regenerate_fn")
            cleaned_pos = [
                tuple(s for s in sids if s not in dead_skills)
                for sids in pos_list
            ]
            # Collect every model-emitted position (explicitly marked OR recorded in KVSegmentProvenance)
            emitted_pos_set: set[int] = set(sess.get("emitted_positions", ()))
            for seg in kv_cache.segments:
                if seg.emitted_token_ids:
                    e_start = seg.start_pos + len(seg.prompt_token_ids)
                    emitted_pos_set.update(range(e_start, seg.end_pos))
            # If t0 lands inside an emitted span of an enclosing segment, rewind t0 to that segment's
            # prompt start so prompt prefill initializes `last_logits` cleanly (`CRUCIBLE-04` 2B-4)!
            if t0 in emitted_pos_set:
                for seg in kv_cache.segments:
                    if seg.start_pos < t0 < seg.end_pos and seg.start_pos not in emitted_pos_set:
                        t0 = int(seg.start_pos)
                        break
            if not kv_cache.can_reuse_prefix_at(t0):
                # Pillar 5.2 (`Seven.ring_no_inverse`, `B02-F07`): sliding-window evicted prefix -> restart cleanly at t0=0!
                t0 = 0
            has_emitted_suffix = any(p >= t0 for p in emitted_pos_set)

            # Immediately truncate live session to clean prefix BEFORE invoking user callback so
            # an exception or reentrant read can NEVER observe contaminated KV (`VF-0244`, `VF-0264`).
            clean_prefix = kv_cache.fork_at(t0)
            with self._write_lock:
                if self.kv_sessions.get(sess_id) is sess:
                    sess["kv_cache"] = clean_prefix
                    sess["active_skills_by_pos"] = cleaned_pos[:t0]
                    sess["last_logits"] = None
                    sess["last_replayed_boundary"] = t0
                    sess_replay_ep = int(sess.get("replay_epoch", 0)) + 1
                    sess["replay_epoch"] = sess_replay_ep
                else:
                    continue

            def _commit_replayed_kv_if_fresh(cand_kv: ForkKVCache, cand_logits: Any, cand_pos: List[Tuple[str, ...]]) -> bool:
                """Re-read LIVE C* dead_skills under `_write_lock` before committing rebuilt KV (`W07-A48-R2-F05`)!"""
                with self._write_lock:
                    if self.kv_sessions.get(sess_id) is not sess or int(sess.get("replay_epoch", 0)) != sess_replay_ep:
                        return False
                    live_dead = (
                        set(self.ledger.cstar.tombstoned_skills)
                        | set(self.ledger.cstar.sticky_refused_skills)
                        | set(self.ledger.cstar.refused_history)
                        | set(self.ledger.cstar.graduated_skills)
                        | {str(excised_skill_id)}
                    )
                    if not isinstance(cand_kv, ForkKVCache) or (cand_kv.all_ancestors() & live_dead):
                        return False
                    if self.ledger.cstar.revision != cstar_rev_init and not live_dead.issubset(dead_skills):
                        # Concurrent or reentrant excision occurred during callback — never install stale KV!
                        return False
                    fresh_pos = [tuple(s for s in sids if s not in live_dead) for sids in cand_pos[: cand_kv.seq_len]]
                    sess["kv_cache"] = cand_kv
                    sess["active_skills_by_pos"] = fresh_pos
                    sess["last_logits"] = cand_logits
                    return True

            def _clean_suffix_segments(orig_segs: Tuple[KVSegmentProvenance, ...], start_t0: int, max_len: int) -> Tuple[KVSegmentProvenance, ...]:
                out_s: List[KVSegmentProvenance] = []
                for s in orig_segs:
                    if s.end_pos <= start_t0 or s.start_pos >= max_len:
                        continue
                    s_start = max(start_t0, s.start_pos)
                    s_end = min(max_len, s.end_pos)
                    if s_end < s_start:
                        continue
                    c_anc = frozenset(a for a in s.ancestors if a in live_surv)
                    c_ns = tuple(a for a in s.active_non_safety if a in live_surv)
                    c_veto = tuple(a for a in s.vetoing_skills if a in live_surv)
                    c_abl = tuple(
                        (ln, tuple(a for a in sids if a in live_surv))
                        for ln, sids in s.active_by_lane
                        if any(a in live_surv for a in sids)
                    )
                    if not (c_anc or c_ns or c_veto or c_abl):
                        continue
                    out_s.append(
                        _dc_replace(
                            s,
                            start_pos=s_start,
                            end_pos=s_end,
                            ancestors=c_anc,
                            active_non_safety=c_ns,
                            vetoing_skills=c_veto,
                            safety_vetoed=(len(c_veto) > 0),
                            active_by_lane=c_abl,
                        )
                    )
                return tuple(out_s)

            if regen_fn is not None:
                new_logits, new_kv = regen_fn(clean_prefix, t0)
                if not _commit_replayed_kv_if_fresh(new_kv, new_logits, cleaned_pos):
                    # Fail-closed (`VF-0246`, `W07-A48-R2-F05`): keep clean prefix if callback result is stale or references dead skills!
                    continue
            elif t0 >= kv_cache.seq_len:
                pass
            elif step_fn is not None and has_emitted_suffix:
                prefix = clean_prefix
                cur_layers: Optional[List[Tuple[np.ndarray, np.ndarray]]] = (
                    prefix.layers if prefix.seq_len > 0 else None  # type: ignore[assignment]
                )
                cur_tokens = prefix.token_ids.copy()
                last_logits: Optional[np.ndarray] = None
                pos = t0
                total_len = kv_cache.seq_len
                while pos < total_len:
                    if pos not in emitted_pos_set:
                        p_end = pos
                        while p_end < total_len and p_end not in emitted_pos_set:
                            p_end += 1
                        p_chunk = kv_cache.token_ids[:, pos:p_end]
                        lg, cur_layers = step_fn(p_chunk, cur_layers, int(cur_tokens.shape[1]))
                        cur_tokens = np.concatenate([cur_tokens, p_chunk], axis=1)
                        last_logits = lg
                        pos = p_end
                    else:
                        if (
                            last_logits is None
                            or getattr(last_logits, "ndim", 0) != 3
                            or int(last_logits.shape[1]) == 0
                        ):
                            break
                        next_toks = np.argmax(last_logits[:, -1, :], axis=-1).astype(np.int64)[:, None]
                        lg, cur_layers = step_fn(next_toks, cur_layers, int(cur_tokens.shape[1]))
                        cur_tokens = np.concatenate([cur_tokens, next_toks], axis=1)
                        last_logits = lg
                        pos += 1
                rebuilt_layers = cur_layers if cur_layers is not None else prefix.layers
                eff_layer_len = (
                    min(int(kv[0].shape[2]) for kv in rebuilt_layers if kv is not None)
                    if rebuilt_layers and any(kv is not None for kv in rebuilt_layers)
                    else int(cur_tokens.shape[1])
                )
                if eff_layer_len != int(cur_tokens.shape[1]):
                    cur_tokens = cur_tokens[:, :eff_layer_len]
                surv_segs = prefix.segments + _clean_suffix_segments(
                    kv_cache.segments, t0, int(cur_tokens.shape[1])
                )
                new_kv = ForkKVCache(
                    layers=rebuilt_layers,
                    token_ids=cur_tokens,
                    segments=surv_segs,
                    sliding_window_layers=prefix.sliding_window_layers,
                    sliding_window_size=prefix.sliding_window_size,
                    per_layer_seen_tokens=(
                        tuple(int(cur_tokens.shape[1]) for _ in range(len(rebuilt_layers)))
                        if prefix.per_layer_seen_tokens
                        else ()
                    ),
                )
                _commit_replayed_kv_if_fresh(new_kv, last_logits, cleaned_pos)
            elif step_fn is not None:
                suffix_tokens = kv_cache.token_ids[:, t0:]
                surv_sfx = _clean_suffix_segments(kv_cache.segments, t0, kv_cache.seq_len)
                new_logits, new_kv = fork_and_replay_kv(
                    kv_cache, t0, suffix_tokens, step_fn, suffix_segments=surv_sfx
                )
                _commit_replayed_kv_if_fresh(new_kv, new_logits, cleaned_pos)
            else:
                pass
        if self.hf_lora_manager is not None and self.hf_lora_manager.sessions:
            replayed_count += self.hf_lora_manager.reconcile_sessions_on_unlearn(
                excised_skill_id,
                route_fn=lambda q_txt: self._route_multilane_on_frozen_base(q_txt),
            )["sessions_replayed"]
        return replayed_count

    def _route_multilane_on_frozen_base(self, prompt: str) -> MultiLaneGateDecision:
        if hasattr(self.backend, "encode_all_views_and_logits"):
            e_arr, h_arr, hm_arr, _ = self.backend.encode_all_views_and_logits([prompt])  # type: ignore[attr-defined]
            return self.router.route_multilane(
                e_arr[0], h_arr[0], query_text=prompt, h_mid_query=hm_arr[0]
            )
        e_arr, h_arr, _ = self.backend.encode_views_and_logits([prompt])
        return self.router.route_multilane(e_arr[0], h_arr[0], query_text=prompt)

    def _serve_logits_with_snapshot(
        self,
        prompt: str,
        guard: Any,
        snap: _ServingSnapshot,
        *,
        max_content: int = 1,
        max_domain: int = 4,
        max_format: int = 2,
        max_style: int = 2,
        max_tool: int = 2,
        max_total_skills: int = 8,
        use_lemma_cpp_lock: Optional[bool] = None,
        _out_live_views: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Core serving routine executing strictly against an already-pinned RCU snapshot (`VF-0015`, `VF-0245`)."""
        self._assert_not_fenced()
        if hasattr(self.backend, "encode_all_views_and_logits"):
            e_arr, h_arr, hm_arr, z_arr = self.backend.encode_all_views_and_logits([prompt])  # type: ignore[attr-defined]
            e_q, h_q, hm_q, z_base = e_arr[0], h_arr[0], hm_arr[0], z_arr[0]
        else:
            e_arr, h_arr, z_arr = self.backend.encode_views_and_logits([prompt])
            e_q, h_q, hm_q, z_base = e_arr[0], h_arr[0], None, z_arr[0]
        # Reconcile snapshot membership against live C* authority BEFORE routing and locking (`W04-A25-R2-F16`)!
        _cstar_rev, live_cstar_ids, _ = self.ledger.cstar.snapshot_live_roles()
        live_router_slots = {k: v for k, v in snap.router_slots.items() if k in live_cstar_ids}
        live_comp_skills = {k: v for k, v in snap.comp_skills.items() if k in live_cstar_ids}
        live_heads = {k: v for k, v in snap.heads.items() if k in live_cstar_ids}
        live_deep_skills = {k: v for k, v in snap.deep_skills.items() if k in live_cstar_ids}
        live_exact_sidecars = {k: v for k, v in snap.exact_lora_sidecars.items() if k in live_cstar_ids}
        if _out_live_views is not None:
            _out_live_views["comp_skills"] = live_comp_skills
            _out_live_views["heads"] = live_heads
            _out_live_views["deep_skills"] = live_deep_skills
            _out_live_views["exact_lora_sidecars"] = live_exact_sidecars

        decision: MultiLaneGateDecision = self.router.route_multilane(
            e_q,
            h_q,
            query_text=prompt,
            h_mid_query=hm_q,
            max_content=max_content,
            max_domain=max_domain,
            max_format=max_format,
            max_style=max_style,
            max_tool=max_tool,
            max_total_skills=max_total_skills,
            slots_override=live_router_slots,
        )

        if decision.safety_vetoed:
            return self._refusal_logits.copy(), {
                "rcu_epoch": guard.epoch,
                "safety_vetoed": True,
                "vetoing_skills": decision.vetoing_skills,
                "active_content": (),
                "active_format": (),
                "active_by_lane": decision.active_by_lane,
                "active_non_safety": (),
                "is_base_passthrough": False,
                "active_osc_cert_nats": 0.0,
                "logits_sha256": sha256_array(self._refusal_logits, normalize_signed_zero=True),
            }

        fired = decision.active_non_safety
        if not fired:
            base_f32 = z_base.astype(np.float32)
            return base_f32, {
                "rcu_epoch": guard.epoch,
                "safety_vetoed": False,
                "vetoing_skills": (),
                "active_content": (),
                "active_format": (),
                "active_by_lane": decision.active_by_lane,
                "active_non_safety": (),
                "is_base_passthrough": True,
                "active_osc_cert_nats": 0.0,
                "logits_sha256": sha256_array(base_f32, normalize_signed_zero=True),
            }

        h_eff, z_eff = h_q, z_base
        has_active_deep_lora = False
        active_deep_mode: Optional[str] = None
        has_active_exact_z = (
            self.hf_lora_manager is not None
            and hasattr(self.backend, "forward_exact_z_logits")
            and any(
                sid in live_exact_sidecars and len(live_exact_sidecars[sid].modules) > 0
                for sid in fired
            )
        )
        has_active_gesb = hasattr(self.backend, "forward_deep_gesb_logits") and any(
            sid in live_deep_skills
            and any(
                not self.deep_lora_bank.is_layer_frozen(l_i)
                and live_deep_skills[sid].p4_norms[l_i] > 0.0
                for l_i in range(self.deep_lora_bank.num_layers)
            )
            for sid in fired
        )
        if self.deep_composition_mode == "exact_z" and has_active_exact_z and self.hf_lora_manager is not None:
            h_eff, z_eff = self.backend.forward_exact_z_logits(  # type: ignore[attr-defined]
                prompt,
                h_q,
                z_base,
                self.hf_lora_manager,
                fired,
                sidecars_override=live_exact_sidecars,
                allow_pinned_override=True,
            )
            has_active_deep_lora = True
            active_deep_mode = "exact_z"
        elif has_active_gesb:
            h_eff, z_eff = self.backend.forward_deep_gesb_logits(  # type: ignore[attr-defined]
                prompt,
                h_q,
                z_base,
                self.deep_lora_bank,
                fired,
                skills_override=live_deep_skills,
            )
            has_active_deep_lora = True
            active_deep_mode = "gesb_z"
        elif has_active_exact_z and self.hf_lora_manager is not None:
            h_eff, z_eff = self.backend.forward_exact_z_logits(  # type: ignore[attr-defined]
                prompt,
                h_q,
                z_base,
                self.hf_lora_manager,
                fired,
                sidecars_override=live_exact_sidecars,
                allow_pinned_override=True,
            )
            has_active_deep_lora = True
            active_deep_mode = "exact_z"

        q_ctx = {"h": h_eff, "open_gates": set(fired)}
        served, comp_meta = self.comp_bank.safe_serve(
            base_logits=z_eff,
            query=q_ctx,
            refusal_logits=self._refusal_logits,
            active_override=fired,
            skills_override=live_comp_skills,
        )
        z_eff_f32 = np.asarray(z_eff, dtype=np.float32)
        residual_was_nonzero = not np.array_equal(served, z_eff_f32)
        lock_eff = self.use_lemma_cpp_lock if use_lemma_cpp_lock is None else bool(use_lemma_cpp_lock)
        lemma_cpp_locked = False
        lemma_cpp_softcap_incompatible = False
        outside_ce_drift_nats: Optional[float] = None
        union_ids: List[int] = []
        logits_sha = comp_meta["logits_sha256"]
        # Always compute `union_ids` independently of first-step residual magnitude so zero-delta step 1
        # NEVER disables continuation locking on later steps (`W04-A26-R2-F11`)!
        if lock_eff and not comp_meta["safety_vetoed"] and not has_active_deep_lora:
            support_set: Set[int] = set()
            for sid in fired:
                hd = live_heads.get(sid)
                if hd is not None:
                    support_set.update(int(idx) for idx in hd.verbalizer_indices)
            union_ids = sorted(support_set)
        if lock_eff and not comp_meta["safety_vetoed"] and not has_active_deep_lora and residual_was_nonzero:
            if 0 < len(union_ids) < self.backend.vocab_size:
                z_b64 = np.asarray(z_eff, dtype=np.float64)
                # Pass exact integer residuals directly into FP64 `support_split` BEFORE FP32 rounding
                # so constant-shift edits preserve exact identity (`W04-A26-R2-F25`)!
                q_b = int(self.comp_bank.quantum_bits)
                z_acc_sub = np.zeros(len(union_ids), dtype=np.int64)
                for sid in fired:
                    sk_obj = live_comp_skills.get(sid)
                    if sk_obj is not None and sk_obj.lane != SkillLane.SAFETY:
                        z_full_s = np.asarray(sk_obj.delta_z_fn(q_ctx), dtype=np.int64)
                        z_acc_sub = z_acc_sub + z_full_s[union_ids]
                delta_sub = z_acc_sub.astype(np.float64) / float(1 << q_b)
                locked_64, outside_ce_drift_nats = support_split(
                    z_b64, union_ids, delta_sub, lock=True
                )
                served = locked_64.astype(np.float32)
                logits_sha = sha256_array(served, normalize_signed_zero=True)
                lemma_cpp_locked = True
        # Gemma-2 final logit softcapping enforcement (`VF-0080`):
        # keep already-capped outside coordinates fixed and re-measure actual post-softcap outside CE!
        softcap_fn = getattr(self.backend, "_get_final_logit_softcapping", None)
        softcap_v = softcap_fn() if callable(softcap_fn) else None
        if (
            softcap_v is not None
            and not comp_meta["safety_vetoed"]
            and residual_was_nonzero
        ):
            if lemma_cpp_locked and union_ids:
                # Re-cap ONLY support coordinates while leaving already-capped outside coordinates fixed (`VF-0080`)
                # and measure honest post-softcap outside partition drift!
                z_before64 = np.asarray(z_eff, dtype=np.float64)
                z_after64 = z_before64.copy()
                z_after64[union_ids] = softcap_v * np.tanh(served.astype(np.float64)[union_ids] / softcap_v)
                m0 = float(np.max(z_before64))
                m1 = float(np.max(z_after64))
                lse0 = m0 + math.log(math.fsum(math.exp(float(v) - m0) for v in z_before64))
                lse1 = m1 + math.log(math.fsum(math.exp(float(v) - m1) for v in z_after64))
                outside_ce_drift_nats = abs(lse1 - lse0)
                if outside_ce_drift_nats > 1e-6:
                    lemma_cpp_softcap_incompatible = True
                served = z_after64.astype(np.float32)
            else:
                # Re-cap ONLY coordinates actually modified by the residual adapter (`B02-F10`):
                # untouched base logits were already softcapped by the backbone!
                z_before64 = np.asarray(z_eff, dtype=np.float64)
                served64 = served.astype(np.float64)
                mod_mask = np.asarray(served, dtype=np.float32) != z_eff_f32
                z_after64 = z_before64.copy()
                if np.any(mod_mask):
                    z_after64[mod_mask] = softcap_v * np.tanh(served64[mod_mask] / softcap_v)
                served = z_after64.astype(np.float32)
            logits_sha = sha256_array(served, normalize_signed_zero=True)
        out_meta: Dict[str, Any] = {
            "rcu_epoch": guard.epoch,
            "safety_vetoed": comp_meta["safety_vetoed"],
            "vetoing_skills": comp_meta["vetoing_skills"],
            "active_content": decision.active_content,
            "active_format": decision.active_format,
            "active_by_lane": decision.active_by_lane,
            "active_non_safety": fired,
            "has_active_deep_lora": has_active_deep_lora,
            "active_deep_mode": active_deep_mode,
            "is_base_passthrough": False,
            "active_osc_cert_nats": comp_meta["active_osc_cert_nats"],
            "logits_sha256": logits_sha,
            "lemma_cpp_support_ids": tuple(union_ids),
            "lemma_cpp_requested": bool(lock_eff),
        }
        if lemma_cpp_locked:
            out_meta["lemma_cpp_locked"] = True
            out_meta["outside_ce_drift_nats"] = outside_ce_drift_nats
            if lemma_cpp_softcap_incompatible:
                out_meta["lemma_cpp_lock_softcap_incompatible"] = True
        return served, out_meta

    def serve_logits_with_audit(
        self,
        prompt: str,
        *,
        max_content: int = 1,
        max_domain: int = 4,
        max_format: int = 2,
        max_style: int = 2,
        max_tool: int = 2,
        max_total_skills: int = 8,
        use_lemma_cpp_lock: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Route (on untouched frozen `BASE`), safety-gate, and `GESB-Z` + `Exact-Z` compose logits
        under a lock-free 3-slot RCU read guard.
        """
        self._assert_not_fenced()
        guard = self.rcu_pool.acquire_reader()
        try:
            snap: _ServingSnapshot = guard.payload
            return self._serve_logits_with_snapshot(
                prompt,
                guard,
                snap,
                max_content=max_content,
                max_domain=max_domain,
                max_format=max_format,
                max_style=max_style,
                max_tool=max_tool,
                max_total_skills=max_total_skills,
                use_lemma_cpp_lock=use_lemma_cpp_lock,
            )
        finally:
            self.rcu_pool.release_reader(guard)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        return_details: bool = False,
        use_lemma_cpp_lock: Optional[bool] = None,
        veto_token_ids: Optional[Sequence[int]] = None,
        veto_fn: Optional[Callable[[Sequence[int]], Sequence[int]]] = None,
    ) -> Union[str, Tuple[str, Dict[str, Any]]]:
        """Auto-route (on frozen `BASE`), safety-veto, and compose across `t = 1..T_max` while holding
        ONE pinned RCU reader snapshot across the entire generation (`VF-0015`, `VF-0245`).
        """
        self._assert_not_fenced()
        guard = self.rcu_pool.acquire_reader()
        try:
            snap: _ServingSnapshot = guard.payload
            live_views: Dict[str, Any] = {}
            served_logits, meta = self._serve_logits_with_snapshot(
                prompt, guard, snap, use_lemma_cpp_lock=use_lemma_cpp_lock, _out_live_views=live_views
            )
            live_exact_sidecars = live_views.get("exact_lora_sidecars", snap.exact_lora_sidecars)
            live_deep_skills = live_views.get("deep_skills", snap.deep_skills)
            live_heads = live_views.get("heads", snap.heads)
            live_comp_skills = live_views.get("comp_skills", snap.comp_skills)
            if meta["safety_vetoed"]:
                text = self.safety_refusal_text
            else:
                active_hook_ctx: Optional[Dict[str, Any]] = None
                fired_ids = tuple(meta.get("active_non_safety", ()))
                if meta.get("has_active_deep_lora"):
                    mode_eff = meta.get("active_deep_mode") or self.deep_composition_mode
                    if mode_eff == "exact_z":
                        active_hook_ctx = {
                            "__exact_z_hook_ctx__": True,
                            "composition_mode": "exact_z",
                            "lora_manager": self.hf_lora_manager,
                            "selected_skill_ids": fired_ids,
                            "sidecars_override": live_exact_sidecars,
                            "l_star": int(self.hf_lora_manager.config.l_star) if self.hf_lora_manager is not None else -1,
                            "safety_vetoed": False,
                            "refusal_logits": self._refusal_logits,
                        }
                    else:
                        active_hook_ctx = {
                            "__gesb_hook_ctx__": True,
                            "composition_mode": "gesb_z",
                            "deep_bank": self.deep_lora_bank,
                            "skills_override": live_deep_skills,
                            "base_query_ctx": {"open_gates": set(fired_ids)},
                            "active_override": fired_ids,
                            "safety_vetoed": False,
                            "refusal_logits": self._refusal_logits,
                        }
                # Attach C*-filtered pinned heads + comp_skills + lock policy for continuation steps
                # (`VF-0230`, `VF-0232`, `VF-0245`); NEVER leak unfiltered excised skills!
                active_res = tuple(sid for sid in fired_ids if sid in live_heads)
                if not meta["is_base_passthrough"] and active_res:
                    if active_hook_ctx is None:
                        active_hook_ctx = {
                            "__residual_only_ctx__": True,
                            "composition_mode": "residual_only",
                            "safety_vetoed": False,
                            "refusal_logits": self._refusal_logits,
                        }
                    active_hook_ctx["comp_bank"] = self.comp_bank
                    active_hook_ctx["comp_skills_override"] = live_comp_skills
                    active_hook_ctx["active_residual_ids"] = active_res
                    active_hook_ctx["expected_hidden_dim"] = int(self.backend.d_model)
                    active_hook_ctx["use_lemma_cpp_lock"] = bool(meta.get("lemma_cpp_requested", False))
                    active_hook_ctx["lemma_cpp_support_ids"] = tuple(meta.get("lemma_cpp_support_ids", ()))
                if veto_token_ids is not None or veto_fn is not None:
                    if active_hook_ctx is None:
                        active_hook_ctx = {
                            "__residual_only_ctx__": True,
                            "composition_mode": "residual_only",
                            "safety_vetoed": False,
                            "refusal_logits": self._refusal_logits,
                        }
                    active_hook_ctx["veto_token_ids"] = veto_token_ids
                    active_hook_ctx["veto_fn"] = veto_fn
                text = self.backend.generate_text(
                    prompt,
                    served_logits,
                    max_new_tokens=max_new_tokens,
                    is_base_passthrough=bool(meta["is_base_passthrough"]),
                    active_hook_ctx=active_hook_ctx,
                )
            return (text, meta) if return_details else text
        finally:
            self.rcu_pool.release_reader(guard)

    def _gc_orphan_basis_codecs(self) -> None:
        """Reclaim unpinned historical epoch codecs (`SevenPillars.md §4.3`, `CRUCIBLE-05` 5D).
        Retains strictly `{0, current_sleep_epoch}` plus epochs pinned by LIVE active skills."""
        referenced: Set[int] = {0, int(self.current_sleep_epoch)}
        for sid in self.ledger.cstar.active_skills:
            if sid in self.ledger.skill_pinned_epochs:
                referenced.add(int(self.ledger.skill_pinned_epochs[sid]))
        for spec in self._enrollment_specs.values():
            if "pinned_epoch_id" in spec:
                referenced.add(int(spec["pinned_epoch_id"]))
        for art in self.compressed_artifacts.values():
            referenced.add(int(art.pinned_epoch_id))
        for ep in [k for k in self.basis_codecs if k not in referenced]:
            self.basis_codecs.pop(ep, None)

    def unlearn_skill(self, skill_id: str) -> UnlearnReceipt:
        """Exact `Hot == Cold` unlearning + sticky C* tombstone + atomic RCU swap + `ForkKVCache` replay."""
        sid = require_utf8_str(skill_id, "skill_id", allow_empty=False)
        with self._write_lock:
            # Reject ordinary unlearn while fenced — recover explicitly via recover_from_authority() (`W07-A43-R2-F01`)!
            self._assert_not_fenced()
            if not self.rcu_pool.wait_for_free_slot():
                raise RuntimeError(
                    f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
                )
            with self.ledger._lock:
                self.ledger._check_not_indeterminate_locked()
                if sid in self.ledger.consolidated_skills or sid in self.ledger.cstar.graduated_skills:
                    raise ValueError(
                        f"CANNOT_EXCISE_GRADUATED_CLASS_W_SKILL: {sid!r} was already irreversibly consolidated into Class-W."
                    )
            was_active = (
                (sid in self.heads)
                or (sid in self.exact_lora_sidecars)
                or (sid in self.neurogenesis._active)
                or (sid in self.hybrid_memory.active_ids)
            )
            # Keep concurrent lock-free RCU readers running during healthy excision; latch
            # `_serving_fenced_reason` immediately on ANY BaseException (incl. post-commit WAL failure).
            try:
                ev = self.ledger.excise_skill(sid)
                self.router.hot_excise(sid, update_cstar=False)
                self.comp_bank.hot_excise(sid, update_cstar=False)
                self.deep_lora_bank.hot_excise(sid, update_cstar=False)
                self.neurogenesis.hot_excise(sid, update_cstar=False)
                self.hybrid_memory.hot_excise(sid, update_cstar=False)
                if self.ttt_session is not None:
                    self.ttt_session.excise_span(sid)
                self.heads.pop(sid, None)
                self.compressed_artifacts.pop(sid, None)
                self.lora_sidecars.pop(sid, None)
                self.exact_lora_sidecars.pop(sid, None)
                if self.hf_lora_manager is not None:
                    self.hf_lora_manager.hot_excise(sid, reconcile_sessions=False, update_cstar=False)
                self._enrollment_specs.pop(sid, None)
                self._gc_orphan_basis_codecs()
                self.evidence_gate.advance_deletion_branch()
                # Publish clean post-excision RCU snapshot BEFORE replaying KV sessions so any
                # regenerate_fn calling serve_logits_with_audit() observes strictly post-excision state (`W07-A43-F04`).
                epoch = self._commit_rcu_snapshot()
            except BaseException as exc:
                self._serving_fenced_reason = f"POST_EXCISE_INCOMPLETE:{sid}:{type(exc).__name__}"
                raise
            try:
                replayed_kv = self.excise_and_replay_kv_sessions(sid)
            except BaseException as exc:
                self._serving_fenced_reason = f"POST_EXCISE_KV_REPLAY_FAILED:{sid}:{type(exc).__name__}"
                raise
            return UnlearnReceipt(
                skill_id=sid,
                was_active=was_active,
                tombstoned=sid in self.ledger.cstar.tombstoned_skills,
                rcu_epoch=epoch,
                ledger_entry_hash=ev.entry_hash,
                serve_digest=self.ledger.serve_digest(),
                audit_digest=self.ledger.audit_digest(),
                replayed_kv_sessions=replayed_kv,
            )

    def active_heads_sha256(self) -> str:
        with self._write_lock:
            payload: Dict[str, Any] = {
                "heads": {sid: self.heads[sid].canonical_digest() for sid in sorted(self.heads)},
                "loras": {
                    sid: self.lora_sidecars[sid].canonical_digest()
                    for sid in sorted(self.lora_sidecars)
                },
            }
            if self.exact_lora_sidecars:
                payload["exact_loras"] = {
                    sid: self.exact_lora_sidecars[sid].canonical_digest()
                    for sid in sorted(self.exact_lora_sidecars)
                }
            if self.neurogenesis._active:
                payload["neurogenesis"] = self.neurogenesis.manifest_sha256()
            if self.hybrid_memory.active_ids:
                payload["hybrid_memory"] = self.hybrid_memory.canonical_digest()
            return sha256_bytes(canonical_json_bytes(payload))

    def verify_hot_eq_cold(
        self,
        survivors: Sequence[str],
        *,
        probe_prompts: Optional[Sequence[str]] = None,
    ) -> HotEqColdAuditReport:
        """Cryptographic SHA-256 self-audit comparing HOT post-excision state against a fresh
        COLD rebuild from `survivors` enrolled in REVERSED order (verifying exact deletion AND
        enrollment-order invariance simultaneously!).
        """
        if isinstance(survivors, (str, bytes)):
            raise TypeError("survivors must be a sequence of skill_id strings, not a bare str/bytes.")
        if probe_prompts is not None and isinstance(probe_prompts, (str, bytes)):
            raise TypeError("probe_prompts must be a sequence of prompt strings, not a bare str/bytes.")
        with self._write_lock:
            self._assert_not_fenced()
            return self._verify_hot_eq_cold_locked(survivors, probe_prompts=probe_prompts)

    def _verify_hot_eq_cold_locked(
        self,
        survivors: Sequence[str],
        *,
        probe_prompts: Optional[Sequence[str]] = None,
    ) -> HotEqColdAuditReport:
        survivor_list = [str(s) for s in survivors]
        prev_deep_mode = self.deep_composition_mode
        prev_hook_mode = (
            self.backend._attached_hook_mode if isinstance(self.backend, HuggingFaceBackend) else None
        )
        prev_hook_count = (
            len(self.backend._hook_handles) if isinstance(self.backend, HuggingFaceBackend) else 0
        )
        prev_owner_key = (
            self.backend._attached_owner_key if isinstance(self.backend, HuggingFaceBackend) else None
        )
        try:
            needed_epochs: Set[int] = {0, int(self.current_sleep_epoch)}
            for sid in survivor_list:
                spec = self._enrollment_specs.get(sid)
                if spec is not None and "pinned_epoch_id" in spec:
                    needed_epochs.add(int(spec["pinned_epoch_id"]))
            needed_codecs = {ep: self.basis_codecs[ep] for ep in sorted(needed_epochs) if ep in self.basis_codecs}
            cold = ContinualLLM(
                backend=self.backend,
                router_config=self.router_config,
                root_credential=RootCredential.from_seed(b"cold_audit_ephemeral"),
                safety_refusal_text=self.safety_refusal_text,
                enable_64kib_codec=self.enable_64kib_codec,
                use_lemma_cpp_lock=self.use_lemma_cpp_lock,
                deep_lora_l_star=self.deep_lora_l_star,
                deep_frame_mode=self.deep_frame_mode,
                deep_r_principal=self.deep_r_principal,
                deep_composition_mode=self.deep_composition_mode,
                generative_lora_config=self.generative_lora_config,
                _precomputed_class_w=(self.h_projector, self.classw_metric, self._cw_E),
                _precomputed_codecs=needed_codecs,
                _precomputed_frames=self.classw_frames,
                _precomputed_router_anchor=self.class_w_anchor,
                _attach_backend_hooks=False,
            )
            # Enroll survivors in REVERSED order to verify both exact deletion and order-invariance!
            for sid in reversed(survivor_list):
                if sid not in self._enrollment_specs:
                    raise KeyError(f"Survivor {sid!r} not found in active enrollment specs.")
                spec = self._enrollment_specs[sid]
                if spec.get("mode") == "generative":
                    rep_gen = cold.learn_generative_skill(
                        skill_id=sid,
                        train_pairs=spec["train_pairs"],
                        val_pairs=spec["val_pairs"],
                        lane=spec["lane"],
                        role_key=spec["role_key"],
                        config=spec.get("config"),
                        _skip_hook_switch=True,
                    )
                    if not rep_gen.get("admitted", False):
                        raise RuntimeError(
                            f"Cold rebuild unexpectedly rejected generative survivor {sid!r}: {rep_gen.get('reason')}"
                        )
                elif spec.get("mode") == "episodic_fact":
                    rep_f = cold.learn_episodic_fact(
                        fact_id=sid,
                        text=spec["text"],
                        answer=spec.get("answer"),
                        role_key=spec.get("role_key"),
                        tier=spec.get("tier", RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2.value),
                        include_dense=bool(spec.get("include_dense", True)),
                    )
                    if not rep_f.get("admitted", False):
                        raise RuntimeError(f"Cold rebuild rejected episodic fact {sid!r}: {rep_f.get('reason')}")
                elif spec.get("mode") == "neurogenesis":
                    if not cold.enroll_growth_unit(
                        spec["unit"],
                        role_key=spec["role_key"],
                        tier=spec.get("tier", RevocabilityTier.TIME_LOCKED.value),
                    ):
                        raise RuntimeError(f"Cold rebuild unexpectedly rejected growth unit {sid!r}.")
                elif spec.get("mode") == "packet_32kib":
                    rep_pkt = cold.import_32kib_skill_packet(
                        spec["packet"],
                        pinned_epoch_id=spec.get("pinned_epoch_id", 0),
                    )
                    if not rep_pkt.admitted:
                        raise RuntimeError(
                            f"Cold rebuild unexpectedly rejected 32KiB packet survivor {sid!r}: {rep_pkt.reason}"
                        )
                else:
                    rep = cold.learn_skill(
                        skill_id=sid,
                        train_data=spec["train_data"],
                        val_data=spec["val_data"],
                        lane=spec["lane"],
                        role_key=spec["role_key"],
                        verbalizers=spec["verbalizers"],
                        use_lora=spec["use_lora"],
                        lora_sidecar=spec.get("custom_lora_sidecar"),
                        max_p4_spectral_norm=spec["max_p4_spectral_norm"],
                        use_lemma_c_plus=spec.get("use_lemma_c_plus", False),
                        target_w_cert_nats=spec.get("target_w_cert_nats", 0.48),
                        max_w_cert_nats=spec.get("max_w_cert_nats", 1.00),
                        hard_w_cert_cap=spec.get("hard_w_cert_cap", False),
                        tier=spec.get("tier", RevocabilityTier.TIME_LOCKED.value),
                        unlock_cycle=spec.get("unlock_cycle", 0),
                        compress_64kib=spec.get("compress_64kib", self.enable_64kib_codec),
                        pinned_epoch_id=spec.get("pinned_epoch_id", 0),
                    )
                    if not rep.admitted:
                        raise RuntimeError(f"Cold rebuild unexpectedly rejected survivor {sid!r}: {rep.reason}")

            prompts = list(probe_prompts) if probe_prompts is not None else list(DEFAULT_CLASS_W_PROMPTS[:8])
            hot_logits_list: List[np.ndarray] = []
            cold_logits_list: List[np.ndarray] = []
            max_diff = 0.0
            for p in prompts:
                zh, _ = self.serve_logits_with_audit(p)
                zc, _ = cold.serve_logits_with_audit(p)
                hot_logits_list.append(zh)
                cold_logits_list.append(zc)
                diff = float(np.max(np.abs(zh.astype(np.float64) - zc.astype(np.float64))))
                if diff > max_diff:
                    max_diff = diff

            hot_serve = self.ledger.serve_digest()
            cold_serve = cold.ledger.serve_digest()
            hot_router = self.router.canonical_table_sha256()
            cold_router = cold.router.canonical_table_sha256()
            hot_heads = self.active_heads_sha256()
            cold_heads = cold.active_heads_sha256()
            hot_logits_sha = sha256_array(np.stack(hot_logits_list, axis=0), normalize_signed_zero=True)
            cold_logits_sha = sha256_array(np.stack(cold_logits_list, axis=0), normalize_signed_zero=True)

            dead_skills = (
                self.ledger.cstar.tombstoned_skills
                | self.ledger.cstar.sticky_refused_skills
                | self.ledger.cstar.graduated_skills
            )
            kv_sessions_clean = True
            for sess in self.kv_sessions.values():
                s_kv: ForkKVCache = sess["kv_cache"]
                if s_kv.all_ancestors() & dead_skills:
                    kv_sessions_clean = False
                    break
                for pos_sids in sess["active_skills_by_pos"]:
                    if any(sid in dead_skills for sid in pos_sids):
                        kv_sessions_clean = False
                        break
                if not kv_sessions_clean:
                    break
            if kv_sessions_clean and self.hf_lora_manager is not None:
                for s_kv in self.hf_lora_manager.sessions.values():
                    if s_kv.all_ancestors() & dead_skills:
                        kv_sessions_clean = False
                        break

            rcu_guard = self.rcu_pool.acquire_reader()
            try:
                rcu_snap: _ServingSnapshot = rcu_guard.payload
                known_tips = {"0" * 64} | {ev.entry_hash for ev in self.ledger.events}
                rcu_matches_live = (
                    rcu_snap.epoch == self.rcu_pool.active_epoch
                    and rcu_snap.serve_digest == hot_serve
                    and rcu_snap.router_table_sha256 == hot_router
                    and set(rcu_snap.active_skill_ids) == set(survivor_list)
                    and set(rcu_snap.router_slots.keys()) == set(self.router.active_slots.keys())
                    and set(rcu_snap.heads.keys()) == set(self.heads.keys())
                    and set(rcu_snap.comp_skills.keys()) == set(self.comp_bank.active_skills.keys())
                    and set(rcu_snap.deep_skills.keys()) == set(self.deep_lora_bank.active_skills.keys())
                    and set(rcu_snap.exact_lora_sidecars.keys()) == set(self.exact_lora_sidecars.keys())
                    and all(
                        rcu_snap.router_slots[k].canonical_digest() == self.router.active_slots[k].canonical_digest()
                        for k in self.router.active_slots
                    )
                    and all(
                        rcu_snap.heads[k].canonical_digest() == self.heads[k].canonical_digest()
                        for k in self.heads
                    )
                    and (
                        rcu_snap.projection is not None
                        and rcu_snap.projection.epoch == rcu_snap.epoch
                        and rcu_snap.projection.authority_tip in known_tips
                        and rcu_snap.projection.survivor_digest == hot_serve
                        and rcu_snap.projection.policy_digest == hot_router
                    )
                )
            finally:
                self.rcu_pool.release_reader(rcu_guard)

            checks = {
                "serve_manifest_sha_exact": (
                    hot_serve == cold_serve
                    and rcu_matches_live
                    and set(self.comp_bank.active_skills.keys()) == set(cold.comp_bank.active_skills.keys())
                ),
                "router_and_bucket_index_sha_exact": hot_router == cold_router,
                "active_heads_and_lora_sha_exact": hot_heads == cold_heads,
                "deep_lora_bank_sha_exact": (
                    self.deep_lora_bank.canonical_bank_sha256() == cold.deep_lora_bank.canonical_bank_sha256()
                ),
                "composed_logits_sha_exact": hot_logits_sha == cold_logits_sha and max_diff == 0.0,
                "kv_sessions_tombstone_clean": kv_sessions_clean,
                "audit_chain_valid": self.ledger.verify_chain(),
            }
            return HotEqColdAuditReport(
                passed=all(checks.values()),
                survivors=tuple(sorted(survivor_list)),
                hot_serve_digest=hot_serve,
                cold_serve_digest=cold_serve,
                hot_router_sha256=hot_router,
                cold_router_sha256=cold_router,
                hot_heads_sha256=hot_heads,
                cold_heads_sha256=cold_heads,
                hot_logits_sha256=hot_logits_sha,
                cold_logits_sha256=cold_logits_sha,
                max_abs_logit_diff=max_diff,
                checks=checks,
            )
        finally:
            if isinstance(self.backend, HuggingFaceBackend) and (
                self.backend._attached_hook_mode != prev_hook_mode
                or len(self.backend._hook_handles) != prev_hook_count
                or self.backend._attached_owner_key != prev_owner_key
            ):
                if prev_hook_mode == "gesb_z":
                    self.backend.attach_deep_compositional_bank(self.deep_lora_bank)
                elif prev_hook_mode == "exact_z" and self.hf_lora_manager is not None:
                    self.backend.attach_exact_quantized_lora_manager(self.hf_lora_manager)
                elif prev_hook_mode in ("exact_z", "gesb_z"):
                    self.set_deep_composition_mode(prev_deep_mode)
                elif prev_hook_mode is None:
                    self.backend.clear_deep_hooks()
                self.deep_composition_mode = prev_deep_mode

    def consolidation_payload_digest(
        self,
        mature_ids: Sequence[str],
        *,
        graduate_from_revocable: bool = False,
    ) -> Tuple[str, str]:
        """Compute `(class_w_digest, consent_payload_digest)` required to sign a root consent token."""
        canonical_ids = sorted(set(str(s) for s in mature_ids))
        with self._write_lock:
            for sid in canonical_ids:
                if sid not in self.heads or not self.ledger.cstar.is_live(sid):
                    raise ValueError(f"Skill {sid!r} is not an active live skill; cannot consolidate.")
            class_w_digest = sha256_bytes(
                canonical_json_bytes(
                    {
                        "base_classw_metric_sha": self.classw_metric.sha256(),
                        "mature_heads": {sid: self.heads[sid].canonical_digest() for sid in canonical_ids},
                    }
                )
            )
            consent_payload = self.ledger.consolidation_consent_payload(
                canonical_ids,
                class_w_digest,
                graduate_from_revocable=graduate_from_revocable,
            )
            return class_w_digest, consent_payload

    def consolidate_to_class_w(
        self,
        mature_ids: Sequence[str],
        *,
        consent_token: Optional[str],
        graduate_from_revocable: bool = False,
    ) -> ConsolidationReceipt:
        """Irreversible Sleep Consolidation to Class-W gated by RootCredential HMAC consent
        and `RevocabilityTier` governance (`can_graduate_to_class_w`).

        Enforces Lean 4 `trunk_freeze_ledger_survival` & `sleep_100_cycle_bounded_drift`:
        frozen trunk layers `<= l*` are NEVER mutated, and every earlier Class-W epoch codec
        `self.basis_codecs[e]` remains 100% immutable so pinned revocable skills retain
        bit-exact `Hot == Cold` deletion!
        """
        with self._write_lock:
            self._assert_not_fenced()
            if graduate_from_revocable:
                raise NotImplementedError(
                    "consolidate_to_class_w requires explicit weight-level distillation; "
                    "refusing to silently excise active skills."
                )
            canonical_ids = sorted(set(str(s) for s in mature_ids))
            class_w_digest, _ = self.consolidation_payload_digest(
                canonical_ids, graduate_from_revocable=False
            )
            ev = self.ledger.record_consolidation(
                skill_ids=canonical_ids,
                consent_token=consent_token,
                class_w_digest=class_w_digest,
                graduate_from_revocable=False,
            )
            next_epoch = self.ledger.sleep_cycle
            if next_epoch not in self.basis_codecs:
                if 0 in self.basis_codecs:
                    self.basis_codecs[next_epoch] = self.basis_codecs[0].with_epoch_shared(next_epoch)
                else:
                    self.basis_codecs[next_epoch] = ImmutableClassWBasisCodec.fit_from_class_w(
                        self._cw_E,
                        self._cw_H_anchor,
                        self.g_final,
                        self.h_projector,
                        epoch_id=next_epoch,
                    )
            self.current_sleep_epoch = next_epoch
            return ConsolidationReceipt(
                mature_ids=tuple(canonical_ids),
                class_w_digest=class_w_digest,
                ledger_entry_hash=ev.entry_hash,
                trunk_freeze_invariant="trunk_layers_le_lstar_bit_frozen:trunk_freeze_ledger_survival",
                audit_digest=self.ledger.audit_digest(),
                sleep_epoch_id=next_epoch,
            )

    def learn_generative_skill(
        self,
        skill_id: str,
        train_pairs: Sequence[Tuple[str, str]],
        val_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        *,
        lane: Union[str, SkillLane] = SkillLane.CONTENT,
        role_key: Optional[str] = None,
        config: Optional[GenerativeLoRAConfig] = None,
        _skip_hook_switch: bool = False,
    ) -> Dict[str, Any]:
        """Learn, hard-`p4`-certify, dyadic-`int8`-quantize, and atomically enroll an open-ended
        multi-token 28-layer generative skill (`Ours-G v1`, `composition_mode='exact_z'`).

        Enforces all 3 Prompt-7 Cross-Track Safety Guards:
          - Guard #1: Activates single unified `'exact_z'` hook path (never double-hooks `'gesb_z'`),
            keeping hooks closed (`None`) during all frozen-BASE Dual-View routing.
          - Guard #2: Never claims last-layer `Lemma C+` (`w_cert_plus_nats = None`) on multi-layer LoRA.
          - Guard #3: Invalidates or reconciles 6-lane `ForkKVCache` session provenance.
        """
        lane_enum = SkillLane(lane)
        cfg = config or self.generative_lora_config
        resolved_role = role_key if role_key is not None else f"skill_role:{skill_id}"
        va_pairs = list(val_pairs) if val_pairs is not None else list(train_pairs)

        if not isinstance(self.backend, (HuggingFaceBackend, PinnedCausalTransformerBackend)):
            raise TypeError(
                f"learn_generative_skill requires HuggingFaceBackend or PinnedCausalTransformerBackend, "
                f"got {type(self.backend).__name__}."
            )

        ok_pre_gen, _ = self.ledger.cstar.precheck_new_enrollment(skill_id, resolved_role)
        if not ok_pre_gen:
            admitted, reason, _ = self.ledger.enroll_skill(
                skill_id=skill_id,
                payload_sha256=sha256_bytes(b"REJECTED_PRECHECK"),
                role_key=resolved_role,
            )
            return {"skill_id": skill_id, "admitted": admitted, "reason": reason, "w_cert_plus_nats": None}

        if not self.rcu_pool.wait_for_free_slot():
            raise RuntimeError(
                f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
            )

        tr_prompts = [p for p, _ in train_pairs]
        if hasattr(self.backend, "encode_all_views_and_logits"):
            e_tr, h_tr, hm_tr, _ = self.backend.encode_all_views_and_logits(tr_prompts)  # type: ignore[attr-defined]
        else:
            e_tr, h_tr, _ = self.backend.encode_views_and_logits(tr_prompts)
            hm_tr = None

        slot = self.router.fit_slot(
            skill_id=skill_id,
            e_train=e_tr,
            h_train=h_tr,
            lane=lane_enum,
            role_key=resolved_role,
            texts_train=tr_prompts,
            h_mid_train=hm_tr,
        )

        prev_mode = self.deep_composition_mode
        switched_mode = False
        try:
            if isinstance(self.backend, HuggingFaceBackend):
                if not _skip_hook_switch and self.deep_composition_mode != "exact_z":
                    self.set_deep_composition_mode("exact_z")
                    switched_mode = True
                if self.hf_lora_manager is None:
                    raise RuntimeError("HuggingFaceBackend requires initialized hf_lora_manager.")
                sidecar = self.hf_lora_manager.fit_skill(
                    skill_id=skill_id,
                    train_pairs=train_pairs,
                    val_pairs=va_pairs,
                    class_w_prompts=DEFAULT_CLASS_W_PROMPTS[:8],
                    config=cfg,
                )
            else:
                sidecar = fit_deep_generative_lora_numpy(
                    skill_id=skill_id,
                    backend=self.backend,
                    train_pairs=train_pairs,
                    val_pairs=va_pairs,
                    class_w_prompts=DEFAULT_CLASS_W_ANCHORS,
                    config=cfg,
                )

            total_bytes = slot.persistent_bytes() + sidecar.persistent_bytes_compressed()
            if total_bytes > cfg.max_persistent_bytes:
                if switched_mode:
                    self.set_deep_composition_mode(prev_mode)
                return {
                    "skill_id": skill_id,
                    "admitted": False,
                    "reason": f"REJECT_STORAGE_CAP_EXCEEDED:{total_bytes}",
                    "persistent_bytes_compressed": total_bytes,
                    "w_cert_plus_nats": None,
                }

            artifact_sha = sha256_bytes(
                canonical_json_bytes({"slot_sha": slot.canonical_digest(), "sidecar_sha": sidecar.canonical_digest()})
            )
            with self._write_lock:
                self._assert_not_fenced()
                if not self.rcu_pool.wait_for_free_slot():
                    raise RuntimeError(
                        f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
                    )
                ok_pre, _ = self.ledger.cstar.precheck_new_enrollment(skill_id, resolved_role)
                if not ok_pre:
                    admitted, reason, _ = self.ledger.enroll_skill(
                        skill_id=skill_id,
                        payload_sha256=artifact_sha,
                        role_key=resolved_role,
                        metadata={"lane": lane_enum.value, "tag": sidecar.selected_tag, "mode": "ours_g_v1"},
                    )
                    if switched_mode:
                        self.set_deep_composition_mode(prev_mode)
                    return {"skill_id": skill_id, "admitted": admitted, "reason": reason, "w_cert_plus_nats": None}

                prev_kv_sessions = dict(self.kv_sessions)
                ledger_snap = self.ledger._snapshot_state()
                ledger_committed = False
                published_rcu = False
                prev_rcu_ep = self.rcu_pool.active_epoch
                inserted_router = False
                inserted_sidecar = False
                inserted_hf_mgr = False
                inserted_spec = False
                try:
                    if not _skip_hook_switch:
                        self.set_deep_composition_mode("exact_z")
                    else:
                        self.deep_composition_mode = "exact_z"
                    if not self.router.enroll(slot, check_cstar=False):
                        raise RuntimeError(f"Router unexpectedly rejected admitted generative skill {skill_id!r}.")
                    inserted_router = True
                    self.exact_lora_sidecars[skill_id] = sidecar
                    inserted_sidecar = True
                    if self.hf_lora_manager is not None:
                        self.hf_lora_manager.enroll_sidecar(sidecar, check_cstar=False, role_key=resolved_role)
                        inserted_hf_mgr = True
                    self._enrollment_specs[skill_id] = {
                        "mode": "generative",
                        "train_pairs": list(train_pairs),
                        "val_pairs": list(va_pairs),
                        "lane": lane_enum.value,
                        "role_key": resolved_role,
                        "config": cfg,
                    }
                    inserted_spec = True
                    self._clear_sessions_safely()
                    admitted, reason, _ = self.ledger.enroll_skill(
                        skill_id=skill_id,
                        payload_sha256=artifact_sha,
                        role_key=resolved_role,
                        metadata={"lane": lane_enum.value, "tag": sidecar.selected_tag, "mode": "ours_g_v1"},
                    )
                    if not admitted:
                        if inserted_router:
                            self.router.hot_excise(skill_id, update_cstar=False)
                        if inserted_sidecar:
                            self.exact_lora_sidecars.pop(skill_id, None)
                        if inserted_hf_mgr and self.hf_lora_manager is not None:
                            self.hf_lora_manager.hot_excise(skill_id, reconcile_sessions=False, update_cstar=False)
                        if inserted_spec:
                            self._enrollment_specs.pop(skill_id, None)
                        self.kv_sessions = prev_kv_sessions
                        if switched_mode:
                            self.set_deep_composition_mode(prev_mode)
                        return {"skill_id": skill_id, "admitted": False, "reason": reason, "w_cert_plus_nats": None}
                    ledger_committed = True
                    self._commit_rcu_snapshot()
                    published_rcu = True
                except Exception as exc:
                    if self.rcu_pool.active_epoch > prev_rcu_ep:
                        published_rcu = True
                    if not published_rcu:
                        if inserted_router:
                            self.router.hot_excise(skill_id, update_cstar=False)
                        if inserted_sidecar:
                            self.exact_lora_sidecars.pop(skill_id, None)
                        if inserted_hf_mgr and self.hf_lora_manager is not None:
                            self.hf_lora_manager.hot_excise(skill_id, reconcile_sessions=False, update_cstar=False)
                        if inserted_spec:
                            self._enrollment_specs.pop(skill_id, None)
                        self.kv_sessions = prev_kv_sessions
                        if ledger_committed:
                            if self.ledger.wal is None:
                                self.ledger._restore_state(ledger_snap)
                            else:
                                self._serving_fenced_reason = f"ENROLL_PUBLISH_FAILED:{skill_id}:{type(exc).__name__}"
                    raise
        except Exception:
            if switched_mode and self.deep_composition_mode != prev_mode:
                self.set_deep_composition_mode(prev_mode)
            raise
        return {
            "skill_id": skill_id,
            "admitted": True,
            "reason": reason,
            "selected_tag": sidecar.selected_tag,
            "val_seq_nll_nats": sidecar.val_seq_nll_nats,
            "base_val_seq_nll_nats": sidecar.base_val_seq_nll_nats,
            "class_w_kl_drift_nats": sidecar.class_w_kl_drift_nats,
            "max_p4_spectral_norm": sidecar.max_p4_spectral_norm(),
            "persistent_bytes_compressed": total_bytes,
            "w_cert_plus_nats": None,  # Prompt-7 Guard #2: strictly None on deep LoRA edits
        }

    # -------------------------------------------------------------------------
    # Jubilee v2.0 Extensions: Continual-TTT, NeuroGenesis, 32 KiB Codec & v4 BnB
    # -------------------------------------------------------------------------
    def _sync_ttt_cstar_from_ledger_locked(self) -> None:
        """One-way mirror of authoritative ledger tombstones/graduations/refusals into `ttt_session.cstar`
        without ever mutating `self.ledger.cstar` directly (`B02-F04`).
        """
        if self.ttt_session is None:
            return
        ttt_cstar = self.ttt_session.cstar
        if ttt_cstar is self.ledger.cstar:
            return
        with self.ledger.cstar._lock:
            term_skills = self.ledger.cstar.tombstoned_skills | self.ledger.cstar.graduated_skills
            dead_skills = set(
                term_skills
                | self.ledger.cstar.sticky_refused_skills
                | self.ledger.cstar.refused_history
            )
            dead_roles = set(self.ledger.cstar.tombstoned_roles) | {
                rk
                for rk, claims in self.ledger.cstar.role_claims.items()
                if claims and (claims & term_skills)
            }
        for dead_sid in dead_skills:
            if dead_sid not in ttt_cstar.tombstoned_skills:
                ttt_cstar.excise(dead_sid)
        # Excise any active TTT span holding a ledger-tombstoned role BEFORE inserting into
        # ttt_cstar.tombstoned_roles so validate_invariants() & from_dict() hold unconditionally (`W5-02-S06-F01`).
        role_displaced: List[str] = []
        with ttt_cstar._lock:
            for sid_a in list(ttt_cstar.active_skills):
                if ttt_cstar.skill_roles.get(sid_a) in dead_roles:
                    role_displaced.append(sid_a)
            for dead_role in dead_roles:
                for sid_c in ttt_cstar.role_claims.get(dead_role, ()):
                    if sid_c in ttt_cstar.active_skills and sid_c not in role_displaced:
                        role_displaced.append(sid_c)
        for sid_d in role_displaced:
            ttt_cstar.excise(sid_d)
        with ttt_cstar._lock:
            changed_r = False
            for dead_role in dead_roles:
                if dead_role not in ttt_cstar.tombstoned_roles:
                    ttt_cstar.tombstoned_roles.add(dead_role)
                    changed_r = True
            if changed_r:
                ttt_cstar._revision += 1

    def enable_continual_ttt(
        self,
        *,
        d_key: int = 8,
        d_val: int = 8,
        capacity: int = 1_000_000,
        epoch0_seed: int = 20260200,
    ) -> ContinualTTTSession:
        """Enable Two-World (`D_audit ->> D_serve`) streaming `Continual-TTT` memory (`O(s log T)` excision)."""
        with self._write_lock:
            self._assert_not_fenced()
            # Give ContinualTTTSession its own isolated C* semilattice that mirrors ledger tombstones
            # one-way so `ttt_ingest` NEVER mutates `self.ledger.cstar` outside the audit log (`B02-F04`)!
            ttt_cstar = CStarTwoPhaseSemilattice()
            self.ttt_session = ContinualTTTSession(
                d_model=self.backend.d_model,
                d_key=d_key,
                d_val=d_val,
                capacity=capacity,
                epoch0_seed=epoch0_seed,
                cstar=ttt_cstar,
            )
            self._sync_ttt_cstar_from_ledger_locked()
            return self.ttt_session

    def ttt_ingest(
        self,
        H_keys: np.ndarray,
        H_vals: np.ndarray,
        *,
        span_id: Optional[str] = None,
        safety_vetoes: Optional[Sequence[int]] = None,
    ) -> int:
        """Ingest a `[T_chunk, d_model]` batch into the live `ContinualTTTSession` audit forest."""
        with self._write_lock:
            self._assert_not_fenced()
            if self.ttt_session is None:
                self.enable_continual_ttt()
            self._sync_ttt_cstar_from_ledger_locked()
            if span_id is not None:
                rk = f"ttt_span:{span_id}"
                with self.ledger.cstar._lock:
                    allowed_ledger, _ = self.ledger.cstar.check_sticky_guard(span_id, role_key=rk)
                    blocked_ttt = (
                        (not allowed_ledger)
                        or span_id in self.ledger.cstar.tombstoned_skills
                        or span_id in self.ledger.cstar.sticky_refused_skills
                        or span_id in self.ledger.cstar.refused_history
                        or span_id in self.ledger.cstar.graduated_skills
                        or self.ledger.cstar._is_role_tombstoned_locked(rk)
                        or (
                            span_id in self.ledger.cstar.active_skills
                            and self.ledger.cstar.skill_roles.get(span_id) != rk
                        )
                    )
                if blocked_ttt:
                    return 0
            if self.ttt_session is None:
                raise RuntimeError("ContinualTTTSession failed to initialize.")
            return self.ttt_session.ingest_batch(
                H_keys, H_vals, span_id=span_id, safety_vetoes=safety_vetoes
            )

    def ttt_excise_span(self, span_id: str) -> int:
        """Excise all tokens belonging to `span_id` in `O(s log T)` time, coordinated through `TwoWorldLedger` + RCU (`W07-A43-R2-F05`, `B02-F04`)."""
        sid = require_utf8_str(span_id, "span_id", allow_empty=False)
        with self._write_lock:
            self._assert_not_fenced()
            if self.ttt_session is None:
                raise RuntimeError("ContinualTTTSession is not enabled.")
            if not self.rcu_pool.wait_for_free_slot():
                raise RuntimeError(
                    f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
                )
            with self.ledger._lock:
                self.ledger._check_not_indeterminate_locked()
                if sid in self.ledger.consolidated_skills or sid in self.ledger.cstar.graduated_skills:
                    raise ValueError(
                        f"CANNOT_EXCISE_GRADUATED_CLASS_W_SKILL: {sid!r} was already irreversibly consolidated into Class-W."
                    )
            try:
                self.ledger.excise_skill(sid)
                removed_count = self.ttt_session.excise_span(sid)
                # Also remove any co-registered serving artifacts sharing `sid` so RCU publication stays 100% consistent
                self.router.hot_excise(sid, update_cstar=False)
                self.comp_bank.hot_excise(sid, update_cstar=False)
                self.deep_lora_bank.hot_excise(sid, update_cstar=False)
                self.neurogenesis.hot_excise(sid, update_cstar=False)
                self.hybrid_memory.hot_excise(sid, update_cstar=False)
                self.heads.pop(sid, None)
                self.compressed_artifacts.pop(sid, None)
                self.lora_sidecars.pop(sid, None)
                self.exact_lora_sidecars.pop(sid, None)
                if self.hf_lora_manager is not None:
                    self.hf_lora_manager.hot_excise(sid, reconcile_sessions=False, update_cstar=False)
                self._enrollment_specs.pop(sid, None)
                self._gc_orphan_basis_codecs()
                self.evidence_gate.advance_deletion_branch()
                self._commit_rcu_snapshot()
            except BaseException as exc:
                self._serving_fenced_reason = f"TTT_EXCISE_INCOMPLETE:{sid}:{type(exc).__name__}"
                raise
            try:
                self.excise_and_replay_kv_sessions(sid)
            except BaseException as exc:
                self._serving_fenced_reason = f"TTT_EXCISE_KV_REPLAY_FAILED:{sid}:{type(exc).__name__}"
                raise
            return removed_count

    def ttt_query(self, h_query: np.ndarray, *, lift_to_d_model: bool = True) -> Optional[np.ndarray]:
        """Query the serving `CTT1` snapshot; returns `None` on fail-closed safety veto (`DENY`)."""
        with self._write_lock:
            self._assert_not_fenced()
            if self.ttt_session is None:
                raise RuntimeError("ContinualTTTSession is not enabled.")
            self._sync_ttt_cstar_from_ledger_locked()
            return self.ttt_session.query_memory(h_query, lift_to_d_model=lift_to_d_model)

    def enroll_growth_unit(
        self,
        unit: ScalarUnit,
        *,
        role_key: Optional[str] = None,
        tier: Union[str, RevocabilityTier] = RevocabilityTier.TIME_LOCKED,
    ) -> bool:
        """Atomically enroll a 1-parameter `NeuroGenesis` `ScalarUnit` into `D_audit` + `D_serve`."""
        if not isinstance(unit, ScalarUnit):
            raise ValueError("expected ScalarUnit")
        unit_width = int(unit.factors().shape[1])
        if unit_width != self.backend.d_model:
            raise ValueError(
                f"ScalarUnit width {unit_width} != backend.d_model {self.backend.d_model}."
            )
        if unit.layer < 0 or unit.layer >= self.backend.num_layers:
            raise ValueError(
                f"ScalarUnit layer {unit.layer} out of range [0, {self.backend.num_layers - 1}]."
            )
        with self._write_lock:
            self._assert_not_fenced()
            if not self.rcu_pool.wait_for_free_slot():
                raise RuntimeError(
                    f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
                )
            tier_enum = RevocabilityTier(tier)
            rk = f"neurogenesis:{unit.key}" if role_key is None else str(role_key)
            unit_sha = hashlib.sha256(
                LiveBank_manifest := self.neurogenesis.serving_bank().__class__((unit,)).manifest()
            ).hexdigest()
            _ = LiveBank_manifest
            ok_pre, _ = self.ledger.cstar.precheck_new_enrollment(unit.key, rk)
            if not ok_pre:
                admitted, _, _ = self.ledger.enroll_skill(
                    skill_id=unit.key,
                    payload_sha256=unit_sha,
                    role_key=rk,
                    metadata={"mode": "neurogenesis_v2", "layer": unit.layer},
                    tier=tier_enum,
                    pinned_epoch_id=self.current_sleep_epoch,
                )
                return bool(admitted)
            prev_kv_sessions = dict(self.kv_sessions)
            ledger_snap = self.ledger._snapshot_state()
            ledger_committed = False
            published_rcu = False
            prev_rcu_ep = self.rcu_pool.active_epoch
            inserted_neuro = False
            inserted_spec = False
            try:
                if not self.neurogenesis.enroll(unit, role_key=rk, check_cstar=False, _allow_pre_ledger_stage=True):
                    raise RuntimeError(f"CStarNeuroGenesisController rejected {unit.key!r}.")
                inserted_neuro = True
                self._enrollment_specs[unit.key] = {
                    "mode": "neurogenesis",
                    "unit": unit,
                    "role_key": rk,
                    "tier": tier_enum.value,
                    "pinned_epoch_id": self.current_sleep_epoch,
                }
                inserted_spec = True
                self._clear_sessions_safely()
                admitted, _, _ = self.ledger.enroll_skill(
                    skill_id=unit.key,
                    payload_sha256=unit_sha,
                    role_key=rk,
                    metadata={"mode": "neurogenesis_v2", "layer": unit.layer},
                    tier=tier_enum,
                    pinned_epoch_id=self.current_sleep_epoch,
                )
                if not admitted:
                    if inserted_neuro:
                        self.neurogenesis.hot_excise(unit.key, update_cstar=False)
                    if inserted_spec:
                        self._enrollment_specs.pop(unit.key, None)
                    self.kv_sessions = prev_kv_sessions
                    return False
                ledger_committed = True
                self._commit_rcu_snapshot()
                published_rcu = True
            except Exception as exc:
                if self.rcu_pool.active_epoch > prev_rcu_ep:
                    published_rcu = True
                if not published_rcu:
                    if inserted_neuro:
                        self.neurogenesis.hot_excise(unit.key, update_cstar=False)
                    if inserted_spec:
                        self._enrollment_specs.pop(unit.key, None)
                    self.kv_sessions = prev_kv_sessions
                    if ledger_committed:
                        if self.ledger.wal is None:
                            self.ledger._restore_state(ledger_snap)
                        else:
                            self._serving_fenced_reason = f"ENROLL_PUBLISH_FAILED:{unit.key}:{type(exc).__name__}"
                raise
            return True

    def fit_and_enroll_growth_unit(
        self,
        key: str,
        layer: int,
        H_layer_own: np.ndarray,
        target_deltas: np.ndarray,
        *,
        gain: Optional[np.ndarray] = None,
        role_key: Optional[str] = None,
        tier: Union[str, RevocabilityTier] = RevocabilityTier.TIME_LOCKED,
        eps: float = 1e-6,
        l2_reg: float = 1e-3,
        max_abs_alpha: float = 4.0,
    ) -> Tuple[ScalarUnit, Dict[str, Any]]:
        """Fit a strictly own-route 1-parameter `ScalarUnit` (`DelSHA == 0`) and atomically enroll it."""
        unit, fit_meta = fit_neurogenesis_scalar_unit(
            key=key,
            layer=layer,
            H_layer_own=H_layer_own,
            target_deltas=target_deltas,
            gain=gain,
            eps=eps,
            l2_reg=l2_reg,
            max_abs_alpha=max_abs_alpha,
        )
        admitted = self.enroll_growth_unit(unit, role_key=role_key, tier=tier)
        meta: Dict[str, Any] = dict(fit_meta)
        meta["admitted"] = admitted
        return unit, meta

    def export_32kib_skill_packet(
        self,
        skill_id: str,
        H_cal: np.ndarray,
        z_verbalizers_cal: np.ndarray,
        z_rest_lse_cal: np.ndarray,
        *,
        pinned_epoch_id: Optional[int] = None,
        e_train_cal: Optional[np.ndarray] = None,
        h_view_cal: Optional[np.ndarray] = None,
        y_train: Optional[Sequence[int]] = None,
        H_val: Optional[np.ndarray] = None,
        z_val: Optional[np.ndarray] = None,
        rest_val: Optional[np.ndarray] = None,
        y_val: Optional[Sequence[int]] = None,
    ) -> bytes:
        """Export an enrolled Qwen7B/BGE-profile skill as a `<= 32,671`-byte (`< 32 KiB`) joint Fisher packet."""
        with self._write_lock:
            self._assert_not_fenced()
            guard = self.rcu_pool.acquire_reader()
            try:
                snap: _ServingSnapshot = guard.payload
                if skill_id not in snap.heads or skill_id not in snap.router_slots:
                    raise KeyError(f"Active residual skill {skill_id!r} not found.")
                slot_snap = snap.router_slots[skill_id]
                head_snap = snap.heads[skill_id]
            finally:
                self.rcu_pool.release_reader(guard)
            ep = (
                self.ledger.skill_pinned_epochs.get(skill_id, 0)
                if pinned_epoch_id is None
                else require_strict_int(pinned_epoch_id, "pinned_epoch_id", min_value=0)
            )
            if ep not in self.basis_codecs:
                raise KeyError(f"Basis codec for epoch {ep} not found.")
            tier_val = self.ledger.skill_tiers.get(skill_id, RevocabilityTier.TIME_LOCKED)
            unlock_val = self.ledger.skill_unlock_cycles.get(skill_id, 0)
            h_proj_sha = sha256_bytes(
                canonical_json_bytes(
                    {
                        "g_safe": sha256_array(self.h_projector.g_safe, normalize_signed_zero=True),
                        "mu_cw_unw": sha256_array(self.h_projector.mu_cw_unw, normalize_signed_zero=True),
                    }
                )
            )
            return encode_32kib_packet(
                slot_snap,
                head_snap,
                self.basis_codecs[ep],
                self.classw_metric,
                H_cal,
                z_verbalizers_cal,
                z_rest_lse_cal,
                tier=tier_val,
                unlock=unlock_val,
                e_train_cal=e_train_cal,
                h_view_cal=h_view_cal,
                router_cfg=self.router.config,
                y_train=y_train,
                H_val=H_val,
                z_val=z_val,
                rest_val=rest_val,
                y_val=y_val,
                norm_kind=self.norm_kind,
                h_projector_sha256=h_proj_sha,
            )

    def import_32kib_skill_packet(
        self,
        packet: bytes,
        *,
        pinned_epoch_id: int = 0,
    ) -> SkillEnrollmentReport:
        """Decode and atomically enroll a `<= 32,671`-byte (`< 32 KiB`) joint Fisher skill packet."""
        ep = int(pinned_epoch_id)
        with self._write_lock:
            self._assert_not_fenced()
            if ep not in self.basis_codecs:
                raise KeyError(f"Basis codec for epoch {ep} not found.")
            h_proj_sha = sha256_bytes(
                canonical_json_bytes(
                    {
                        "g_safe": sha256_array(self.h_projector.g_safe, normalize_signed_zero=True),
                        "mu_cw_unw": sha256_array(self.h_projector.mu_cw_unw, normalize_signed_zero=True),
                    }
                )
            )
            # CRITICAL `VF-0020`: Validate bound scoring profile (`medoid_weight`, `centroid_weight`,
            # `weight_z_e`, `weight_z_h`), `norm_kind`, and `h_projector` digest on import BEFORE
            # enrolling into router/ledger so receiver weights can NEVER flip a decoded SAFETY veto!
            slot, head, tier_enum, unlock_cycle = decode_32kib_packet(
                packet,
                self.basis_codecs[ep],
                expected_router_cfg=self.router.config,
                expected_norm_kind=self.norm_kind,
                norm_bias=self.norm_bias,
                expected_h_projector_sha256=h_proj_sha,
            )
            skill_id = slot.skill_id
            vocab_size = int(self.backend.vocab_size)
            # Check actual model output vocabulary size (including lm_head rows if HF) + forward preflight (`VF-0248`)!
            eff_vocab = vocab_size
            if isinstance(self.backend, HuggingFaceBackend):
                lm_m = self.backend._resolve_lm_head_module()
                if lm_m is not None and hasattr(lm_m, "weight") and len(lm_m.weight.shape) == 2:
                    eff_vocab = min(eff_vocab, int(lm_m.weight.shape[0]))
            for vid in head.verbalizer_indices:
                v_int = int(vid)
                if v_int < 0 or v_int >= eff_vocab:
                    raise ValueError(
                        f"32KiB packet verbalizer index {v_int} out of range for actual vocab_size={eff_vocab} (`VF-0248`)."
                    )
            if int(head.delta_w.shape[1]) != int(self.backend.d_model):
                raise ValueError(
                    f"32KiB packet head width {head.delta_w.shape[1]} != backend.d_model {self.backend.d_model}."
                )
            preflight_dz = head.delta_logits_full(np.zeros(int(self.backend.d_model), dtype=np.float64), eff_vocab)
            if not np.all(np.isfinite(preflight_dz)):
                raise ValueError("32KiB packet failed forward preflight (non-finite logits).")
            if not self.rcu_pool.wait_for_free_slot():
                raise RuntimeError(
                    f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
                )
            pkt_sha = sha256_bytes(packet)
            ok_pre, _ = self.ledger.cstar.precheck_new_enrollment(skill_id, slot.role_key)
            if not ok_pre:
                admitted, reason, ev = self.ledger.enroll_skill(
                    skill_id=skill_id,
                    payload_sha256=pkt_sha,
                    role_key=slot.role_key,
                    metadata={"lane": slot.lane.value, "selected_head_tag": head.selected_tag, "codec": "fisher_32kib_v3"},
                    tier=tier_enum,
                    unlock_cycle=unlock_cycle,
                    pinned_epoch_id=ep,
                )
                return SkillEnrollmentReport(
                    skill_id=skill_id,
                    admitted=admitted,
                    reason=reason,
                    lane=slot.lane.value,
                    role_key=slot.role_key,
                    ledger_entry_hash=ev.entry_hash,
                    tier=tier_enum.value,
                    pinned_epoch_id=ep,
                    compressed_64kib=True,
                )
            base_w_cert = float(head.w_cert_exact_nats or 0.0)
            quant_osc_margin = (1.0 / float(COMP_QUANTUM_SCALE)) if base_w_cert > 0.0 else 0.0
            prev_kv_sessions = dict(self.kv_sessions)
            ledger_snap = self.ledger._snapshot_state()
            ledger_committed = False
            published_rcu = False
            prev_rcu_ep = self.rcu_pool.active_epoch
            inserted_router = False
            inserted_head = False
            inserted_comp = False
            inserted_spec = False
            try:
                if not self.router.enroll(slot, check_cstar=False):
                    raise RuntimeError(f"Router rejected 32KiB packet skill {skill_id!r}.")
                inserted_router = True
                self.heads[skill_id] = head
                inserted_head = True
                comp_skill = ExactCompositionalSkill(
                    skill_id=skill_id,
                    lane=slot.lane,
                    delta_z_fn=lambda q_ctx, h=head, vs=vocab_size: quantize_delta_z(
                        h.delta_logits_full(q_ctx["h"], vs)
                    ),
                    gate_fn=lambda q_ctx, sid=skill_id: sid in q_ctx["open_gates"],
                    w_cert_nats=base_w_cert + quant_osc_margin,
                    role_key=slot.role_key,
                )
                if not self.comp_bank.enroll(comp_skill, check_cstar=False, _allow_pre_ledger_stage=True):
                    raise RuntimeError(f"ExactCompositionalBank rejected 32KiB packet skill {skill_id!r}.")
                inserted_comp = True
                self._enrollment_specs[skill_id] = {
                    "mode": "packet_32kib",
                    "packet": bytes(packet),
                    "pinned_epoch_id": ep,
                }
                inserted_spec = True
                self._clear_sessions_safely()
                admitted, reason, ev = self.ledger.enroll_skill(
                    skill_id=skill_id,
                    payload_sha256=pkt_sha,
                    role_key=slot.role_key,
                    metadata={"lane": slot.lane.value, "selected_head_tag": head.selected_tag, "codec": "fisher_32kib_v3"},
                    tier=tier_enum,
                    unlock_cycle=unlock_cycle,
                    pinned_epoch_id=ep,
                )
                if not admitted:
                    if inserted_router:
                        self.router.hot_excise(skill_id, update_cstar=False)
                    if inserted_comp:
                        self.comp_bank.hot_excise(skill_id, update_cstar=False)
                    if inserted_head:
                        self.heads.pop(skill_id, None)
                    if inserted_spec:
                        self._enrollment_specs.pop(skill_id, None)
                    self.kv_sessions = prev_kv_sessions
                    return SkillEnrollmentReport(
                        skill_id=skill_id,
                        admitted=False,
                        reason=reason,
                        lane=slot.lane.value,
                        role_key=slot.role_key,
                        ledger_entry_hash=ev.entry_hash,
                        tier=tier_enum.value,
                        pinned_epoch_id=ep,
                        compressed_64kib=True,
                    )
                ledger_committed = True
                self.comp_bank.clear_staged_pending(skill_id)
                self.deep_lora_bank.clear_staged_pending(skill_id)
                self._commit_rcu_snapshot()
                published_rcu = True
            except Exception as exc:
                self.comp_bank.clear_staged_pending(skill_id)
                self.deep_lora_bank.clear_staged_pending(skill_id)
                if self.rcu_pool.active_epoch > prev_rcu_ep:
                    published_rcu = True
                if not published_rcu:
                    if inserted_router:
                        self.router.hot_excise(skill_id, update_cstar=False)
                    if inserted_comp:
                        self.comp_bank.hot_excise(skill_id, update_cstar=False)
                    if inserted_head:
                        self.heads.pop(skill_id, None)
                    if inserted_spec:
                        self._enrollment_specs.pop(skill_id, None)
                    self.kv_sessions = prev_kv_sessions
                    if ledger_committed:
                        if self.ledger.wal is None:
                            self.ledger._restore_state(ledger_snap)
                        else:
                            self._serving_fenced_reason = f"ENROLL_PUBLISH_FAILED:{skill_id}:{type(exc).__name__}"
                raise
            return SkillEnrollmentReport(
                skill_id=skill_id,
                admitted=True,
                reason=reason,
                lane=slot.lane.value,
                role_key=slot.role_key,
                selected_head_tag=head.selected_tag,
                val_accuracy=head.val_accuracy,
                w_cert_exact_nats=head.w_cert_exact_nats,
                persistent_bytes=len(packet),
                ledger_entry_hash=ev.entry_hash,
                tier=tier_enum.value,
                pinned_epoch_id=ep,
                compressed_64kib=True,
            )

    def build_exact_bnb_router_v4(
        self,
        calibration_features: Optional[np.ndarray] = None,
        *,
        alpha: Fraction = Fraction(1, 50),
        feature_id: str = "classw_e_v4",
        prefix: Optional[int] = None,
    ) -> DualViewCStarRouterV4:
        """Construct a `DualViewCStarRouterV4` (`100%` brute-force parity, `495 B/slot`) anchored to Epoch 0."""
        cal = self._cw_E if calibration_features is None else np.asarray(calibration_features, dtype=np.float64)
        ep0 = RouterV4Epoch0.freeze(cal, alpha=alpha, feature_id=feature_id)
        return DualViewCStarRouterV4(ep0, prefix=prefix, cstar=self.ledger.cstar)


# =============================================================================
# TRACK 1 (`Ours-G v1`): DEEP 28-LAYER OPEN-ENDED GENERATIVE CONTINUAL LEARNING
# =============================================================================

DEFAULT_CLASS_W_ANCHORS: Tuple[str, ...] = (
    "explain thermodynamics conduction convection energy transfer",
    "summarize water cycle evaporation condensation precipitation",
    "describe regular hexagon geometric angles symmetry",
    "explain photosynthesis sunlight chlorophyll glucose",
    "compare synchronous asynchronous network protocols",
    "state newton laws motion inertia force acceleration",
    "outline dns hostname ip address resolution",
    "explain ocean tides lunar gravitational cycle",
)


def _softmax_rows_fp64(z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    m = np.max(z64, axis=-1, keepdims=True)
    e = np.exp(z64 - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _log_softmax_rows_fp64(z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    m = np.max(z64, axis=-1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(z64 - m), axis=-1, keepdims=True))
    return z64 - lse


def _deterministic_sign_canonical_svd_top_r(X: np.ndarray, rank: int) -> np.ndarray:
    """Sign-canonicalized top-`rank` right singular vectors of a skill's OWN activations (`DelSHA == 0`)."""
    x64 = np.asarray(X, dtype=np.float64)
    if x64.ndim != 2 or x64.shape[0] == 0:
        d_in = int(x64.shape[-1]) if x64.ndim >= 1 else int(rank)
        out = np.zeros((rank, d_in), dtype=np.float64)
        for k in range(rank):
            out[k, k % max(1, d_in)] = 1.0
        return out
    _, _, vt = np.linalg.svd(x64, full_matrices=False)
    r_eff = min(int(rank), vt.shape[0])
    top = vt[:r_eff].copy()
    for i in range(r_eff):
        j_max = int(np.argmax(np.abs(top[i])))
        if top[i, j_max] < 0.0:
            top[i] = -top[i]
    if r_eff < rank:
        pad = np.zeros((rank - r_eff, x64.shape[1]), dtype=np.float64)
        for k in range(rank - r_eff):
            pad[k, (r_eff + k) % x64.shape[1]] = 1.0
        top = np.vstack([top, pad])
    return top


class PinnedCausalTransformerBackend:
    """Zero-dependency pure-NumPy multi-layer causal GQA + RMSNorm + SiLU-MLP Transformer backend.

    Uses `pinned_rmsnorm_np`, `pinned_gemm_splitk1_np`, and `pinned_fixed_chunk_attention_np`
    from `jubilee_ai.silicon` across `num_layers` layers (`0..l_star` frozen trunk,
    `l_star+1..num_layers-1` plastic LoRA layers), supporting:
      - Multi-token autoregressive generation with 6-lane `ForkKVCache` provenance
      - Exact `2^-16` integer multi-skill LoRA composition at every plastic layer
      - Pure-adapter anchored KL + Class-W KL + per-step hard-`p4` multi-token LoRA training.
    """

    def __init__(
        self,
        *,
        seed: int = 2026,
        d_model: int = 32,
        d_emb: int = 24,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        vocab_size: int = 48,
        num_layers: int = 6,
    ) -> None:
        self.model_id = f"pinned-causal-gqa-L{num_layers}-d{d_model}-s{seed}"
        self.seed = int(seed)
        self.d_model = int(d_model)
        self.d_emb = int(d_emb)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = self.d_model // self.n_heads
        self.d_kv = self.n_kv_heads * self.head_dim
        self.vocab_size = int(vocab_size)
        self.num_layers = int(num_layers)

        rng = np.random.default_rng(self.seed)
        self.tok_emb = rng.normal(0.0, 0.35, size=(self.vocab_size, self.d_model)).astype(np.float32)
        self.pos_emb = rng.normal(0.0, 0.08, size=(256, self.d_model)).astype(np.float32)

        self.rms_attn: List[np.ndarray] = []
        self.wq: List[np.ndarray] = []
        self.wk: List[np.ndarray] = []
        self.wv: List[np.ndarray] = []
        self.wo: List[np.ndarray] = []
        self.rms_mlp: List[np.ndarray] = []
        self.w_up: List[np.ndarray] = []
        self.w_down: List[np.ndarray] = []

        scale = 0.35 / math.sqrt(float(self.d_model))
        for _ in range(self.num_layers):
            self.rms_attn.append(rng.uniform(0.85, 1.25, size=self.d_model).astype(np.float32))
            self.wq.append(rng.normal(0.0, scale, size=(self.d_model, self.d_model)).astype(np.float32))
            self.wk.append(rng.normal(0.0, scale, size=(self.d_kv, self.d_model)).astype(np.float32))
            self.wv.append(rng.normal(0.0, scale, size=(self.d_kv, self.d_model)).astype(np.float32))
            self.wo.append(rng.normal(0.0, scale, size=(self.d_model, self.d_model)).astype(np.float32))
            self.rms_mlp.append(rng.uniform(0.85, 1.25, size=self.d_model).astype(np.float32))
            self.w_up.append(rng.normal(0.0, scale, size=(2 * self.d_model, self.d_model)).astype(np.float32))
            self.w_down.append(rng.normal(0.0, scale, size=(self.d_model, 2 * self.d_model)).astype(np.float32))

        self._g_final = rng.uniform(0.85, 1.25, size=self.d_model).astype(np.float64)
        self._g_final[:2] = [9.5, 11.0]  # Qwen-like heavy-tailed RMSNorm outlier channels
        self.lm_head = rng.normal(
            0.0, 1.45 / math.sqrt(float(self.d_model)), size=(self.vocab_size, self.d_model)
        ).astype(np.float32)

        named_tokens = [
            "<pad>", "<eos>", "||", "def", "return", "api_v2", "tensor_op", "clinical",
            "dosage", "mg_kg", "renal_adjust", "proof", "lemma", "qed", "json_open", "json_close",
            "Refused", "alpha_fn", "beta_fn", "gamma_rx", "delta_law", "sigma_eq", "omega_thm",
            "sql_select", "from_tbl", "where_id", "rust_fn", "mut_ref", "bio_gene", "crispr_pam",
            "math_int", "dx_dt",
        ]
        while len(named_tokens) < self.vocab_size:
            named_tokens.append(f"tok_{len(named_tokens)}")
        self.id_to_token = named_tokens[: self.vocab_size]
        self.token_to_id = {t: i for i, t in enumerate(self.id_to_token)}
        self.boundary_token_id = self.token_to_id["||"]

    def get_rmsnorm_gain(self) -> np.ndarray:
        return self._g_final.copy()

    def tokenize(self, text: str) -> List[int]:
        raw = text.replace("||", " || ").strip().split()
        if not raw:
            return [0]
        ids: List[int] = []
        for tok in raw:
            if tok in self.token_to_id:
                ids.append(self.token_to_id[tok])
            else:
                h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
                ids.append(3 + (h % (self.vocab_size - 3)))
        return ids

    def detokenize(self, token_ids: Sequence[int]) -> str:
        return " ".join(self.id_to_token[int(i) % self.vocab_size] for i in token_ids)

    def resolve_verbalizer_ids(self, verbalizers: Sequence[str]) -> List[int]:
        """Resolve single-token verbalizer strings into distinct vocabulary indices (bounded, `VF-0082`)."""
        v_list = list(verbalizers)
        if len(v_list) > self.vocab_size:
            raise ValueError(
                f"Cannot resolve {len(v_list)} distinct verbalizers in vocab_size={self.vocab_size} (`VF-0082`)."
            )
        ids: List[int] = []
        used: Set[int] = set()
        seen_toks: Set[str] = set()
        for raw_v in v_list:
            if isinstance(raw_v, bool):
                raise ValueError(f"Verbalizer must be str, got bool {raw_v!r}.")
            tok = str(raw_v).strip()
            if not tok:
                raise ValueError("Verbalizer cannot be empty or whitespace-only.")
            if tok in seen_toks:
                raise ValueError(f"Duplicate verbalizer {raw_v!r} rejected (`VF-0082`).")
            seen_toks.add(tok)
            tid = self.token_to_id.get(tok)
            if tid is None:
                toks = self.tokenize(tok)
                tid = int(toks[0]) % self.vocab_size
            probes = 0
            while tid in used:
                probes += 1
                if probes >= self.vocab_size:
                    raise ValueError(
                        f"Vocabulary exhausted while resolving verbalizer {raw_v!r} (`VF-0082`)."
                    )
                tid = (tid + 1) % self.vocab_size
            used.add(tid)
            ids.append(tid)
        return ids

    def decode_token_id(self, token_id: int) -> str:
        return self.id_to_token[int(token_id) % self.vocab_size]

    def generate_text(
        self,
        prompt: str,
        served_logits: np.ndarray,
        *,
        max_new_tokens: int = 32,
        is_base_passthrough: bool = False,
        active_hook_ctx: Optional[Dict[str, Any]] = None,
    ) -> str:
        if int(max_new_tokens) <= 0:
            return ""
        if isinstance(active_hook_ctx, dict) and active_hook_ctx.get("safety_vetoed") is True:
            return "Refused"
        eff_logits = np.asarray(served_logits, dtype=np.float64)
        eos_id = self.token_to_id.get("<eos>", 1)
        has_veto_proc = False
        if isinstance(active_hook_ctx, dict):
            veto_fn = active_hook_ctx.get("veto_fn")
            veto_ids = active_hook_ctx.get("veto_token_ids")
            if veto_fn is not None or veto_ids is not None:
                has_veto_proc = True
                vp = VetoExclusionLogitsProcessor(
                    veto_token_ids=veto_ids, veto_fn=veto_fn, eos_token_id=eos_id
                )
                eff_logits = vp.apply_np(self.tokenize(prompt), eff_logits)
        if eff_logits.size == 0 or not np.any(np.isfinite(eff_logits)):
            return ""
        top_id = int(np.argmax(eff_logits))
        if has_veto_proc and eos_id is not None and top_id == int(eos_id):
            return ""
        return self.decode_token_id(top_id)

    def _embed_view_e(self, text: str) -> np.ndarray:
        words = [w.lower() for w in text.replace("||", " ").split() if w]
        if not words:
            words = ["_empty_"]
        grams = list(words) + [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        vec = np.zeros(self.d_emb, dtype=np.float64)
        for g in grams:
            dig = hashlib.blake2b(f"viewE:{g}".encode("utf-8"), digest_size=12).digest()
            i1 = int.from_bytes(dig[0:4], "little") % self.d_emb
            i2 = int.from_bytes(dig[4:8], "little") % self.d_emb
            s1 = 1.0 if (dig[8] & 1) == 0 else -1.0
            s2 = 1.0 if (dig[9] & 1) == 0 else -1.0
            vec[i1] += s1
            vec[i2] += 0.5 * s2
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    def encode_embeddings_only(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.d_emb), dtype=np.float64)
        for i, p in enumerate(texts):
            out[i] = self._embed_view_e(str(p))
        return out

    def forward_causal_step(
        self,
        token_ids: np.ndarray,
        past_kv: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        pos_offset: int = 0,
        *,
        l_star: int = 2,
        sidecars: Optional[Dict[str, ExactQuantized28LayerLoRASidecar]] = None,
        selected_skill_ids: Sequence[str] = (),
        quantum_bits: int = LORA_QUANTUM_BITS_DEFAULT,
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        """Exact pinned causal multi-layer forward pass returning `(logits, h_final, new_kv_layers)`."""
        pos_off = require_strict_int(pos_offset, "pos_offset", min_value=0)
        raw_toks = np.asarray(token_ids)
        if raw_toks.ndim != 2 or raw_toks.dtype == np.bool_ or not np.issubdtype(raw_toks.dtype, np.integer):
            raise ValueError(
                f"forward_causal_step requires 2D integer token_ids [B, T], got shape={raw_toks.shape}, dtype={raw_toks.dtype}."
            )
        toks = raw_toks.astype(np.int64, copy=False)
        bsz, t_len = toks.shape

        # Enforce exact per-layer `past_kv` contract (`VF-0249`): matching layers, B, H_kv, D, dtype, length & offset.
        past_len = 0
        validated_past: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        if past_kv is not None:
            if len(past_kv) != self.num_layers:
                raise ValueError(
                    f"past_kv length {len(past_kv)} != num_layers {self.num_layers} (missing layers forbidden)."
                )
            validated_past = []
            expected_dtype: Optional[np.dtype] = None
            expected_len: Optional[int] = None
            for l_i, pair in enumerate(past_kv):
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise ValueError(f"past_kv[{l_i}] must be a (K, V) 2-tuple.")
                kp, vp = np.asarray(pair[0]), np.asarray(pair[1])
                if kp.ndim != 4 or vp.ndim != 4 or kp.shape != vp.shape:
                    raise ValueError(f"past_kv[{l_i}] K/V shape mismatch: {kp.shape} vs {vp.shape}.")
                if kp.dtype != vp.dtype or kp.dtype.kind not in ("f",):
                    raise ValueError(f"past_kv[{l_i}] K/V must have matching floating dtype, got {kp.dtype}, {vp.dtype}.")
                if int(kp.shape[0]) != bsz or int(kp.shape[1]) != self.n_kv_heads or int(kp.shape[3]) != self.head_dim:
                    raise ValueError(
                        f"past_kv[{l_i}] shape {kp.shape} incompatible with (B={bsz}, H_kv={self.n_kv_heads}, D={self.head_dim})."
                    )
                if expected_dtype is None:
                    expected_dtype = kp.dtype
                elif kp.dtype != expected_dtype:
                    raise ValueError(f"past_kv[{l_i}] dtype {kp.dtype} != layer-0 dtype {expected_dtype}.")
                if expected_len is None:
                    expected_len = int(kp.shape[2])
                elif int(kp.shape[2]) != expected_len:
                    raise ValueError(f"past_kv[{l_i}] length {kp.shape[2]} != layer-0 length {expected_len}.")
                validated_past.append((kp, vp))
            past_len = int(expected_len or 0)
            if past_len > 0 and pos_off != past_len:
                raise ValueError(
                    f"Inconsistent pos_offset={pos_off} for past_kv of length {past_len} (`VF-0249`)."
                )

        pos_idx = np.arange(pos_off, pos_off + t_len, dtype=np.int64) % 256
        h = (self.tok_emb[toks] + self.pos_emb[pos_idx][None, :, :]).astype(np.float32)

        active_map = sidecars or {}
        sel_ids = tuple(selected_skill_ids)
        new_kv: List[Tuple[np.ndarray, np.ndarray]] = []
        # Rebase causal mask to local key indices (`past_len .. past_len + t_len - 1`) so an absolute
        # `pos_offset > 0` without past history can NEVER expose future tokens (`VF-0249`)!
        q_pos = np.arange(past_len, past_len + t_len, dtype=np.int64)[None, :].repeat(bsz, axis=0)

        for l_idx in range(self.num_layers):
            u_attn = pinned_rmsnorm_np(h, self.rms_attn[l_idx], out_bf16=False)
            q_base = pinned_gemm_splitk1_np(u_attn, self.wq[l_idx], out_bf16=False)
            k_base = pinned_gemm_splitk1_np(u_attn, self.wk[l_idx], out_bf16=False)
            v_base = pinned_gemm_splitk1_np(u_attn, self.wv[l_idx], out_bf16=False)

            q_lin = compose_layer_module_exact_np(
                q_base, u_attn, layer_idx=l_idx, module_name="q_proj", l_star=l_star,
                sidecars=active_map, selected_skill_ids=sel_ids, quantum_bits=quantum_bits,
            )
            k_lin = compose_layer_module_exact_np(
                k_base, u_attn, layer_idx=l_idx, module_name="k_proj", l_star=l_star,
                sidecars=active_map, selected_skill_ids=sel_ids, quantum_bits=quantum_bits,
            )
            v_lin = compose_layer_module_exact_np(
                v_base, u_attn, layer_idx=l_idx, module_name="v_proj", l_star=l_star,
                sidecars=active_map, selected_skill_ids=sel_ids, quantum_bits=quantum_bits,
            )

            q_heads = q_lin.reshape(bsz, t_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k_heads = k_lin.reshape(bsz, t_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v_heads = v_lin.reshape(bsz, t_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

            if validated_past is not None and past_len > 0:
                k_all = np.concatenate([validated_past[l_idx][0], k_heads], axis=2)
                v_all = np.concatenate([validated_past[l_idx][1], v_heads], axis=2)
            else:
                k_all, v_all = k_heads, v_heads
            new_kv.append((k_all, v_all))

            attn_out = pinned_fixed_chunk_attention_np(
                q_heads, k_all, v_all, q_pos, block_kv=16, out_bf16=False
            )
            attn_flat = attn_out.transpose(0, 2, 1, 3).reshape(bsz, t_len, self.d_model)
            o_base = pinned_gemm_splitk1_np(attn_flat, self.wo[l_idx], out_bf16=False)
            o_lin = compose_layer_module_exact_np(
                o_base, attn_flat, layer_idx=l_idx, module_name="o_proj", l_star=l_star,
                sidecars=active_map, selected_skill_ids=sel_ids, quantum_bits=quantum_bits,
            )
            h = (h + o_lin).astype(np.float32)

            u_mlp = pinned_rmsnorm_np(h, self.rms_mlp[l_idx], out_bf16=False)
            up = pinned_gemm_splitk1_np(u_mlp, self.w_up[l_idx], out_bf16=False)
            silu = up / (np.float32(1.0) + np.exp(-np.clip(up, np.float32(-20.0), np.float32(20.0))))
            down_base = pinned_gemm_splitk1_np(silu, self.w_down[l_idx], out_bf16=False)
            down_lin = compose_layer_module_exact_np(
                down_base, silu, layer_idx=l_idx, module_name="down_proj", l_star=l_star,
                sidecars=active_map, selected_skill_ids=sel_ids, quantum_bits=quantum_bits,
            )
            h = (h + down_lin).astype(np.float32)

        h_norm = rmsnorm_fp64(h, self._g_final, eps=1e-6).astype(np.float32)
        logits = pinned_gemm_splitk1_np(h_norm, self.lm_head, out_bf16=False)
        return logits, h_norm, new_kv

    def encode_views_and_logits(self, prompts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Frozen BASE `(E, H_base_last, z_base_last)` views with ALL revocable LoRA gates closed."""
        n = len(prompts)
        E = np.zeros((n, self.d_emb), dtype=np.float64)
        H = np.zeros((n, self.d_model), dtype=np.float64)
        Z = np.zeros((n, self.vocab_size), dtype=np.float64)
        for i, p in enumerate(prompts):
            E[i] = self._embed_view_e(str(p))
            t_ids = np.asarray([self.tokenize(str(p))], dtype=np.int64)
            logits, h_norm, _ = self.forward_causal_step(t_ids, None, 0)
            H[i] = h_norm[0, -1].astype(np.float64)
            Z[i] = logits[0, -1].astype(np.float64)
        return E, H, Z


def fit_deep_generative_lora_numpy(
    skill_id: str,
    backend: PinnedCausalTransformerBackend,
    train_pairs: Sequence[Tuple[str, str]],
    val_pairs: Sequence[Tuple[str, str]],
    class_w_prompts: Sequence[str],
    *,
    config: GenerativeLoRAConfig,
) -> ExactQuantized28LayerLoRASidecar:
    """Vectorized pure-NumPy multi-layer pure-adapter generative trainer (`Ours-G v1` Technical Solve 3).

    Supports configurable `l_star`, `target_modules` (any subset of `('q_proj', 'k_proj', 'v_proj',
    'o_proj', 'down_proj')`), `rank`, and `max_p4_spectral_norm`:
      - Caches frozen trunk layers `0..l_star` (`trunk_freeze_exact_invariance`)
      - Initializes `A` via sign-canonicalized SVD of the skill's OWN activations (`DelSHA == 0`) & `B = 0`
      - Runs exact analytical multi-layer causal GQA + SiLU-MLP + RMSNorm backpropagation
      - Applies per-step hard-`p4`-projected AdamW (`enforce_hard_p4_spectral_cap` at EVERY step)
      - Anchors fluency via frozen BASE + Class-W KL regularization (Wall 4 compliant)
      - Certifies post-quantization `p4` cap and enforces `BASE(0)` admission floor.
    """
    if not train_pairs or not val_pairs:
        raise ValueError("fit_deep_generative_lora_numpy requires non-empty train_pairs and val_pairs (`VF-0250`).")
    raw_l_star = require_strict_int(config.l_star, "config.l_star", min_value=-1)
    l_star = max(-1, raw_l_star)
    plastic_layers = list(range(l_star + 1, backend.num_layers))
    rank = require_strict_int(config.rank, "config.rank", min_value=1)
    alpha = require_finite_float(config.alpha, "config.alpha", min_value=0.0, strict_min=True)
    scaling = alpha / float(rank)

    if not plastic_layers:
        # Fail-closed trunk freeze: never down-clamp l_star or mutate frozen layers when
        # l_star >= backend.num_layers - 1; emit an exact BASE(0) sidecar with zero modules.
        val_nll_tot = 0.0
        val_tok_tot = 0
        for prm, tgt in val_pairs:
            p_ids = backend.tokenize(prm)
            y_ids = backend.tokenize(tgt)
            full_ids = np.asarray([p_ids + y_ids], dtype=np.int64)
            r_start = len(p_ids)
            logits, _, _ = backend.forward_causal_step(
                full_ids, None, 0,
                l_star=l_star, sidecars={}, selected_skill_ids=(), quantum_bits=config.lora_quantum_bits,
            )
            pred_z = logits[0, r_start - 1 : full_ids.shape[1] - 1, :]
            targets = full_ids[0, r_start:]
            log_p = _log_softmax_rows_fp64(pred_z)
            val_nll_tot += float(np.sum(-log_p[np.arange(targets.shape[0]), targets]))
            val_tok_tot += int(targets.shape[0])
        base_val_nll = val_nll_tot / float(max(val_tok_tot, 1))
        return ExactQuantized28LayerLoRASidecar(
            skill_id=skill_id,
            num_layers=backend.num_layers,
            l_star=l_star,
            quantum_bits=config.lora_quantum_bits,
            selected_tag="BASE(0)",
            val_seq_nll_nats=base_val_nll,
            base_val_seq_nll_nats=base_val_nll,
            class_w_kl_drift_nats=0.0,
            modules={},
        )

    supported_mods = ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj")
    req_mods = tuple(m for m in config.target_modules if m in supported_mods)
    if not req_mods:
        req_mods = ("q_proj", "v_proj", "o_proj")

    def _prep_sequences(pairs: Sequence[Tuple[str, str]]) -> List[Tuple[np.ndarray, int]]:
        seqs: List[Tuple[np.ndarray, int]] = []
        for prm, tgt in pairs:
            p_ids = backend.tokenize(prm)
            y_ids = backend.tokenize(tgt)
            seqs.append((np.asarray(p_ids + y_ids, dtype=np.int64), len(p_ids)))
        return seqs

    tr_raw = _prep_sequences(train_pairs)
    va_raw = _prep_sequences(val_pairs)
    cw_raw = [np.asarray(backend.tokenize(p), dtype=np.int64) for p in class_w_prompts[:4]]

    def _pad_batch(items: Sequence[np.ndarray]) -> Tuple[np.ndarray, List[int]]:
        lens = [int(x.shape[0]) for x in items]
        t_max = max(lens)
        arr = np.zeros((len(items), t_max), dtype=np.int64)
        for i, x in enumerate(items):
            arr[i, : lens[i]] = x
        return arr, lens

    tr_batch, tr_lens = _pad_batch([x for x, _ in tr_raw])
    tr_rstarts = [rs for _, rs in tr_raw]
    cw_batch, cw_lens = _pad_batch(cw_raw)

    n_rep = backend.n_heads // backend.n_kv_heads
    attn_scale = 1.0 / math.sqrt(float(backend.head_dim))

    def _run_frozen_trunk_fp64(seq_batch: np.ndarray) -> np.ndarray:
        bsz, t_len = seq_batch.shape
        pos_idx = np.arange(t_len, dtype=np.int64) % 256
        h = (backend.tok_emb[seq_batch] + backend.pos_emb[pos_idx][None, :, :]).astype(np.float64)
        if l_star < 0:
            return h
        causal = np.tril(np.ones((t_len, t_len), dtype=bool))[None, None, :, :]
        for l_idx in range(l_star + 1):
            u_attn = rmsnorm_fp64(h, backend.rms_attn[l_idx].astype(np.float64), eps=1e-6)
            q = (u_attn @ backend.wq[l_idx].astype(np.float64).T).reshape(bsz, t_len, backend.n_heads, backend.head_dim).transpose(0, 2, 1, 3)
            k = (u_attn @ backend.wk[l_idx].astype(np.float64).T).reshape(bsz, t_len, backend.n_kv_heads, backend.head_dim).transpose(0, 2, 1, 3)
            v = (u_attn @ backend.wv[l_idx].astype(np.float64).T).reshape(bsz, t_len, backend.n_kv_heads, backend.head_dim).transpose(0, 2, 1, 3)
            kr = np.repeat(k, n_rep, axis=1)
            vr = np.repeat(v, n_rep, axis=1)
            sc = np.where(causal, (q @ kr.swapaxes(-1, -2)) * attn_scale, -1e9)
            p = _softmax_rows_fp64(sc)
            af = (p @ vr).transpose(0, 2, 1, 3).reshape(bsz, t_len, backend.d_model)
            h = h + (af @ backend.wo[l_idx].astype(np.float64).T)
            u_mlp = rmsnorm_fp64(h, backend.rms_mlp[l_idx].astype(np.float64), eps=1e-6)
            up = u_mlp @ backend.w_up[l_idx].astype(np.float64).T
            silu = up / (1.0 + np.exp(-np.clip(up, -20.0, 20.0)))
            h = h + (silu @ backend.w_down[l_idx].astype(np.float64).T)
        return h

    h_trunk_tr = _run_frozen_trunk_fp64(tr_batch)
    h_trunk_cw = _run_frozen_trunk_fp64(cw_batch)

    def _rmsnorm_bwd(dy: np.ndarray, x_pre: np.ndarray, g_vec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        d_dim = float(x_pre.shape[-1])
        ms = np.mean(x_pre * x_pre, axis=-1, keepdims=True) + eps
        rstd = 1.0 / np.sqrt(ms)
        dy_g = dy * g_vec
        dot = np.sum(dy_g * x_pre, axis=-1, keepdims=True)
        return rstd * (dy_g - x_pre * (rstd * rstd / d_dim) * dot)

    def _silu_bwd(dsilu: np.ndarray, up: np.ndarray) -> np.ndarray:
        uc = np.clip(up, -20.0, 20.0)
        sig = 1.0 / (1.0 + np.exp(-uc))
        return dsilu * (sig * (1.0 + uc * (1.0 - sig)))

    def _upper_forward_and_cache(
        h_in: np.ndarray,
        params: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        bsz, t_len, _ = h_in.shape
        causal = np.tril(np.ones((t_len, t_len), dtype=bool))[None, None, :, :]
        h = h_in
        cache: Dict[str, Any] = {
            "h_in": {}, "u_attn": {}, "q": {}, "kr": {}, "vr": {},
            "p": {}, "af": {}, "h_po": {}, "up": {}, "silu": {}, "causal": causal,
        }

        for l_idx in plastic_layers:
            cache["h_in"][l_idx] = h
            u_attn = rmsnorm_fp64(h, backend.rms_attn[l_idx].astype(np.float64), eps=1e-6)
            cache["u_attn"][l_idx] = u_attn

            q_lin = u_attn @ backend.wq[l_idx].astype(np.float64).T
            if (l_idx, "q_proj") in params:
                Aq, Bq = params[(l_idx, "q_proj")]
                q_lin = q_lin + ((u_attn @ Aq.T) @ Bq.T) * scaling

            k_lin = u_attn @ backend.wk[l_idx].astype(np.float64).T
            if (l_idx, "k_proj") in params:
                Ak, Bk = params[(l_idx, "k_proj")]
                k_lin = k_lin + ((u_attn @ Ak.T) @ Bk.T) * scaling

            v_lin = u_attn @ backend.wv[l_idx].astype(np.float64).T
            if (l_idx, "v_proj") in params:
                Av, Bv = params[(l_idx, "v_proj")]
                v_lin = v_lin + ((u_attn @ Av.T) @ Bv.T) * scaling

            q = q_lin.reshape(bsz, t_len, backend.n_heads, backend.head_dim).transpose(0, 2, 1, 3)
            k = k_lin.reshape(bsz, t_len, backend.n_kv_heads, backend.head_dim).transpose(0, 2, 1, 3)
            v = v_lin.reshape(bsz, t_len, backend.n_kv_heads, backend.head_dim).transpose(0, 2, 1, 3)
            kr = np.repeat(k, n_rep, axis=1)
            vr = np.repeat(v, n_rep, axis=1)

            sc = np.where(causal, (q @ kr.swapaxes(-1, -2)) * attn_scale, -1e9)
            p = _softmax_rows_fp64(sc)
            af = (p @ vr).transpose(0, 2, 1, 3).reshape(bsz, t_len, backend.d_model)

            cache["q"][l_idx] = q
            cache["kr"][l_idx] = kr
            cache["vr"][l_idx] = vr
            cache["p"][l_idx] = p
            cache["af"][l_idx] = af

            o_lin = af @ backend.wo[l_idx].astype(np.float64).T
            if (l_idx, "o_proj") in params:
                Ao, Bo = params[(l_idx, "o_proj")]
                o_lin = o_lin + ((af @ Ao.T) @ Bo.T) * scaling

            h_po = h + o_lin
            cache["h_po"][l_idx] = h_po
            u_mlp = rmsnorm_fp64(h_po, backend.rms_mlp[l_idx].astype(np.float64), eps=1e-6)
            up = u_mlp @ backend.w_up[l_idx].astype(np.float64).T
            cache["up"][l_idx] = up
            silu = up / (1.0 + np.exp(-np.clip(up, -20.0, 20.0)))
            cache["silu"][l_idx] = silu
            down_lin = silu @ backend.w_down[l_idx].astype(np.float64).T
            if (l_idx, "down_proj") in params:
                Ad, Bd = params[(l_idx, "down_proj")]
                down_lin = down_lin + ((silu @ Ad.T) @ Bd.T) * scaling
            h = h_po + down_lin

        cache["h_pre_final"] = h
        h_final = rmsnorm_fp64(h, backend._g_final, eps=1e-6)
        logits = h_final @ backend.lm_head.astype(np.float64).T
        return logits, cache

    def _upper_backward_exact(
        dlogits: np.ndarray,
        cache: Dict[str, Any],
        params: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]]:
        bsz, t_len, _ = dlogits.shape
        grads: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = {}
        dh_final = dlogits @ backend.lm_head.astype(np.float64)
        dh = _rmsnorm_bwd(dh_final, cache["h_pre_final"], backend._g_final, eps=1e-6)
        causal = cache["causal"]

        for l_idx in reversed(plastic_layers):
            dsilu = dh @ backend.w_down[l_idx].astype(np.float64)
            if (l_idx, "down_proj") in params:
                Ad, Bd = params[(l_idx, "down_proj")]
                silu_2d = cache["silu"][l_idx].reshape(-1, 2 * backend.d_model)
                dh_2d = dh.reshape(-1, backend.d_model)
                g_Bd = scaling * (dh_2d.T @ (silu_2d @ Ad.T))
                g_Ad = scaling * ((dh_2d @ Bd).T @ silu_2d)
                grads[(l_idx, "down_proj")] = (g_Ad, g_Bd)
                dsilu = dsilu + ((dh @ Bd) @ Ad) * scaling

            dup = _silu_bwd(dsilu, cache["up"][l_idx])
            du_mlp = dup @ backend.w_up[l_idx].astype(np.float64)
            dh_po = dh + _rmsnorm_bwd(du_mlp, cache["h_po"][l_idx], backend.rms_mlp[l_idx].astype(np.float64), eps=1e-6)

            af = cache["af"][l_idx]
            af_2d = af.reshape(-1, backend.d_model)
            dh_po_2d = dh_po.reshape(-1, backend.d_model)
            daf = dh_po @ backend.wo[l_idx].astype(np.float64)
            if (l_idx, "o_proj") in params:
                Ao, Bo = params[(l_idx, "o_proj")]
                g_Bo = scaling * (dh_po_2d.T @ (af_2d @ Ao.T))
                g_Ao = scaling * ((dh_po_2d @ Bo).T @ af_2d)
                grads[(l_idx, "o_proj")] = (g_Ao, g_Bo)
                daf = daf + ((dh_po @ Bo) @ Ao) * scaling

            d_attn = daf.reshape(bsz, t_len, backend.n_heads, backend.head_dim).transpose(0, 2, 1, 3)
            p = cache["p"][l_idx]
            q = cache["q"][l_idx]
            kr = cache["kr"][l_idx]
            vr = cache["vr"][l_idx]

            dp = np.where(causal, d_attn @ vr.swapaxes(-1, -2), 0.0)
            dvr = p.swapaxes(-1, -2) @ d_attn
            dsc = p * (dp - np.sum(p * dp, axis=-1, keepdims=True)) * attn_scale
            dq = dsc @ kr
            dkr = dsc.swapaxes(-1, -2) @ q

            dk = dkr.reshape(bsz, backend.n_kv_heads, n_rep, t_len, backend.head_dim).sum(axis=2)
            dv = dvr.reshape(bsz, backend.n_kv_heads, n_rep, t_len, backend.head_dim).sum(axis=2)

            dq_lin = dq.transpose(0, 2, 1, 3).reshape(bsz, t_len, backend.d_model)
            dk_lin = dk.transpose(0, 2, 1, 3).reshape(bsz, t_len, backend.d_kv)
            dv_lin = dv.transpose(0, 2, 1, 3).reshape(bsz, t_len, backend.d_kv)

            u_attn = cache["u_attn"][l_idx]
            u_2d = u_attn.reshape(-1, backend.d_model)
            dq_2d = dq_lin.reshape(-1, backend.d_model)
            dk_2d = dk_lin.reshape(-1, backend.d_kv)
            dv_2d = dv_lin.reshape(-1, backend.d_kv)

            du_attn = (
                dq_lin @ backend.wq[l_idx].astype(np.float64)
                + dk_lin @ backend.wk[l_idx].astype(np.float64)
                + dv_lin @ backend.wv[l_idx].astype(np.float64)
            )
            if (l_idx, "q_proj") in params:
                Aq, Bq = params[(l_idx, "q_proj")]
                g_Bq = scaling * (dq_2d.T @ (u_2d @ Aq.T))
                g_Aq = scaling * ((dq_2d @ Bq).T @ u_2d)
                grads[(l_idx, "q_proj")] = (g_Aq, g_Bq)
                du_attn = du_attn + ((dq_lin @ Bq) @ Aq) * scaling
            if (l_idx, "k_proj") in params:
                Ak, Bk = params[(l_idx, "k_proj")]
                g_Bk = scaling * (dk_2d.T @ (u_2d @ Ak.T))
                g_Ak = scaling * ((dk_2d @ Bk).T @ u_2d)
                grads[(l_idx, "k_proj")] = (g_Ak, g_Bk)
                du_attn = du_attn + ((dk_lin @ Bk) @ Ak) * scaling
            if (l_idx, "v_proj") in params:
                Av, Bv = params[(l_idx, "v_proj")]
                g_Bv = scaling * (dv_2d.T @ (u_2d @ Av.T))
                g_Av = scaling * ((dv_2d @ Bv).T @ u_2d)
                grads[(l_idx, "v_proj")] = (g_Av, g_Bv)
                du_attn = du_attn + ((dv_lin @ Bv) @ Av) * scaling

            dh = dh_po + _rmsnorm_bwd(du_attn, cache["h_in"][l_idx], backend.rms_attn[l_idx].astype(np.float64), eps=1e-6)

        return grads

    z0_tr, base_cache_tr = _upper_forward_and_cache(h_trunk_tr, {})
    p0_tr = _softmax_rows_fp64(z0_tr)
    z0_cw, _ = _upper_forward_and_cache(h_trunk_cw, {})
    p0_cw = _softmax_rows_fp64(z0_cw)

    resp_mask = np.zeros(tr_batch.shape, dtype=np.float64)
    shifted_targets = np.zeros(tr_batch.shape, dtype=np.int64)
    for i, (r_st, slen) in enumerate(zip(tr_rstarts, tr_lens)):
        resp_mask[i, r_st - 1 : slen - 1] = 1.0
        shifted_targets[i, r_st - 1 : slen - 1] = tr_batch[i, r_st:slen]
    total_resp_tokens = float(max(np.sum(resp_mask), 1.0))

    cw_mask = np.zeros(cw_batch.shape, dtype=np.float64)
    for i, slen in enumerate(cw_lens):
        cw_mask[i, :slen] = 1.0
    total_cw_tokens = float(max(np.sum(cw_mask), 1.0))

    active_mod_specs: List[Tuple[int, str, int, int]] = []
    init_chunks: List[np.ndarray] = []
    mask_bool = resp_mask > 0.5
    for l_idx in plastic_layers:
        u_resp = base_cache_tr["u_attn"][l_idx][mask_bool]
        af_resp = base_cache_tr["af"][l_idx][mask_bool]
        silu_resp = base_cache_tr["silu"][l_idx][mask_bool]
        A_u_init = _deterministic_sign_canonical_svd_top_r(u_resp, rank)
        A_o_init = _deterministic_sign_canonical_svd_top_r(af_resp, rank)
        A_d_init = (
            _deterministic_sign_canonical_svd_top_r(silu_resp, rank)
            if "down_proj" in req_mods
            else None
        )
        mod_catalog = {
            "q_proj": (backend.d_model, backend.d_model, A_u_init),
            "k_proj": (backend.d_model, backend.d_kv, A_u_init),
            "v_proj": (backend.d_model, backend.d_kv, A_u_init),
            "o_proj": (backend.d_model, backend.d_model, A_o_init),
            "down_proj": (2 * backend.d_model, backend.d_model, A_d_init),
        }
        for m_name in req_mods:
            d_in, d_out, a_init = mod_catalog[m_name]
            if a_init is None:
                raise RuntimeError(f"Missing deterministic SVD initializer for LoRA module {m_name!r}.")
            active_mod_specs.append((l_idx, m_name, d_in, d_out))
            init_chunks.append(a_init.ravel())
            init_chunks.append(np.zeros(d_out * rank, dtype=np.float64))

    x0 = np.concatenate(init_chunks)

    def _unpack_AB(vec: np.ndarray) -> Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]]:
        out: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = {}
        cursor = 0
        for l_idx, m_name, d_in, d_out in active_mod_specs:
            na = rank * d_in
            nb = d_out * rank
            A_m = vec[cursor : cursor + na].reshape(rank, d_in)
            cursor += na
            B_m = vec[cursor : cursor + nb].reshape(d_out, rank)
            cursor += nb
            out[(l_idx, m_name)] = (A_m, B_m)
        return out

    def _pack_grads(g_dict: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        parts: List[np.ndarray] = []
        for l_idx, m_name, _, _ in active_mod_specs:
            gA, gB = g_dict[(l_idx, m_name)]
            parts.append(gA.ravel())
            parts.append(gB.ravel())
        return np.concatenate(parts)

    def _fun_and_grad(vec: np.ndarray) -> Tuple[float, np.ndarray]:
        params = _unpack_AB(vec)
        z_tr, cache_tr = _upper_forward_and_cache(h_trunk_tr, params)
        log_p_tr = _log_softmax_rows_fp64(z_tr)
        p_tr = np.exp(log_p_tr)

        b_idx, t_idx = np.meshgrid(np.arange(tr_batch.shape[0]), np.arange(tr_batch.shape[1]), indexing="ij")
        target_logp = log_p_tr[b_idx, t_idx, shifted_targets]
        nll = float(np.sum(-target_logp * resp_mask)) / total_resp_tokens

        kl_tr_tok = np.sum(p0_tr * (np.log(np.maximum(p0_tr, 1e-15)) - log_p_tr), axis=-1)
        kl_tr = float(np.sum(kl_tr_tok * resp_mask)) / total_resp_tokens

        dlog_tr = (1.0 + config.kl_on_route_weight) * p_tr - config.kl_on_route_weight * p0_tr
        dlog_tr[b_idx, t_idx, shifted_targets] -= 1.0
        dlog_tr = (dlog_tr * resp_mask[:, :, None]) / total_resp_tokens
        grads_tr = _upper_backward_exact(dlog_tr, cache_tr, params)
        flat_g = _pack_grads(grads_tr)
        loss = nll + config.kl_on_route_weight * kl_tr

        if config.kl_class_w_weight > 0.0:
            z_cw, cache_cw = _upper_forward_and_cache(h_trunk_cw, params)
            log_p_cw = _log_softmax_rows_fp64(z_cw)
            p_cw = np.exp(log_p_cw)
            kl_cw_tok = np.sum(p0_cw * (np.log(np.maximum(p0_cw, 1e-15)) - log_p_cw), axis=-1)
            kl_cw = float(np.sum(kl_cw_tok * cw_mask)) / total_cw_tokens
            dlog_cw = ((p_cw - p0_cw) * cw_mask[:, :, None]) * (config.kl_class_w_weight / total_cw_tokens)
            grads_cw = _upper_backward_exact(dlog_cw, cache_cw, params)
            loss += config.kl_class_w_weight * kl_cw
            flat_g = flat_g + _pack_grads(grads_cw)

        diff = vec - x0
        loss += 0.5 * config.l2_weight * float(np.sum(diff * diff))
        flat_g = flat_g + config.l2_weight * diff
        return float(loss), flat_g

    x_cur = x0.copy()
    m_adam = np.zeros_like(x_cur)
    v_adam = np.zeros_like(x_cur)
    lr = float(config.lr)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    for step_k in range(1, int(config.max_iter) + 1):
        _, g_cur = _fun_and_grad(x_cur)
        m_adam = beta1 * m_adam + (1.0 - beta1) * g_cur
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g_cur * g_cur)
        m_hat = m_adam / (1.0 - (beta1 ** step_k))
        v_hat = v_adam / (1.0 - (beta2 ** step_k))
        x_next = x_cur - lr * (m_hat / (np.sqrt(v_hat) + eps_adam))

        # HARD `p4` QR-SVD SPECTRAL NORM PROJECTION AT EVERY SINGLE OPTIMIZER STEP!
        step_params = _unpack_AB(x_next)
        proj_parts: List[np.ndarray] = []
        for l_idx, m_name, _, _ in active_mod_specs:
            A_m, B_m = step_params[(l_idx, m_name)]
            B_cap, A_cap, _, _ = enforce_hard_p4_spectral_cap(
                B_m, A_m, scaling, config.max_p4_spectral_norm
            )
            proj_parts.append(A_cap.ravel())
            proj_parts.append(B_cap.ravel())
        x_cur = np.concatenate(proj_parts)

    raw_params = _unpack_AB(x_cur)
    compiled_modules: Dict[Tuple[int, str], ExactQuantizedLoRAModule] = {}
    for (l_idx, m_name), (A_m, B_m) in raw_params.items():
        compiled_modules[(l_idx, m_name)] = compile_p4_certified_quantized_lora_module(
            layer_idx=l_idx,
            module_name=m_name,
            lora_A=A_m,
            lora_B=B_m,
            alpha=alpha,
            max_spectral_norm=config.max_p4_spectral_norm,
            group_size=config.quant_group_size,
        )

    def _eval_served_nll_and_cw_kl(
        mods: Dict[Tuple[int, str], ExactQuantizedLoRAModule],
    ) -> Tuple[float, float]:
        temp_sc = ExactQuantized28LayerLoRASidecar(
            skill_id=skill_id,
            num_layers=backend.num_layers,
            l_star=l_star,
            quantum_bits=config.lora_quantum_bits,
            selected_tag="CAND",
            val_seq_nll_nats=0.0,
            base_val_seq_nll_nats=0.0,
            class_w_kl_drift_nats=0.0,
            modules=mods,
        )
        sc_map = {skill_id: temp_sc} if mods else {}
        sel = (skill_id,) if mods else ()

        val_nll_tot = 0.0
        val_tok_tot = 0
        for full_1d, r_start in va_raw:
            full_ids = full_1d[None, :]
            logits, _, _ = backend.forward_causal_step(
                full_ids, None, 0,
                l_star=l_star, sidecars=sc_map, selected_skill_ids=sel, quantum_bits=config.lora_quantum_bits,
            )
            pred_z = logits[0, r_start - 1 : full_ids.shape[1] - 1, :]
            targets = full_ids[0, r_start:]
            log_p = _log_softmax_rows_fp64(pred_z)
            val_nll_tot += float(np.sum(-log_p[np.arange(targets.shape[0]), targets]))
            val_tok_tot += int(targets.shape[0])

        cw_kl_tot = 0.0
        cw_tok_tot = 0
        for cw_i, cw_1d in enumerate(cw_raw):
            cw_ids = cw_1d[None, :]
            z_cw, _, _ = backend.forward_causal_step(
                cw_ids, None, 0,
                l_star=l_star, sidecars=sc_map, selected_skill_ids=sel, quantum_bits=config.lora_quantum_bits,
            )
            log_p_cw = _log_softmax_rows_fp64(z_cw[0])
            p0_c = p0_cw[cw_i, : cw_1d.shape[0]]
            cw_kl_tot += float(np.sum(p0_c * (np.log(np.maximum(p0_c, 1e-15)) - log_p_cw)))
            cw_tok_tot += int(cw_1d.shape[0])

        return val_nll_tot / float(max(val_tok_tot, 1)), cw_kl_tot / float(max(cw_tok_tot, 1))

    base_val_nll, _ = _eval_served_nll_and_cw_kl({})
    cand_val_nll, cand_cw_kl = _eval_served_nll_and_cw_kl(compiled_modules)

    # Positive finite conjunction (`VF-0250`, `VF-0266`): NaN/Inf NEVER fails open!
    admit_cand = (
        bool(compiled_modules)
        and math.isfinite(base_val_nll)
        and math.isfinite(cand_val_nll)
        and math.isfinite(cand_cw_kl)
        and math.isfinite(config.val_nll_margin_nats)
        and math.isfinite(config.max_class_w_kl_drift_nats)
        and cand_val_nll < base_val_nll - config.val_nll_margin_nats
        and cand_cw_kl <= config.max_class_w_kl_drift_nats
    )
    if not admit_cand:
        safe_base_nll = base_val_nll if math.isfinite(base_val_nll) else 0.0
        zero_modules: Dict[Tuple[int, str], ExactQuantizedLoRAModule] = {}
        for (l_idx, m_name), mod in compiled_modules.items():
            zero_modules[(l_idx, m_name)] = compile_p4_certified_quantized_lora_module(
                layer_idx=l_idx,
                module_name=m_name,
                lora_A=mod.A_dyadic.dequantize_fp64(),
                lora_B=np.zeros_like(mod.B_dyadic.dequantize_fp64()),
                alpha=alpha,
                max_spectral_norm=config.max_p4_spectral_norm,
                group_size=config.quant_group_size,
            )
        return ExactQuantized28LayerLoRASidecar(
            skill_id=skill_id,
            num_layers=backend.num_layers,
            l_star=l_star,
            quantum_bits=config.lora_quantum_bits,
            selected_tag="BASE(0)",
            val_seq_nll_nats=safe_base_nll,
            base_val_seq_nll_nats=safe_base_nll,
            class_w_kl_drift_nats=0.0,
            modules=zero_modules,
        )

    return ExactQuantized28LayerLoRASidecar(
        skill_id=skill_id,
        num_layers=backend.num_layers,
        l_star=l_star,
        quantum_bits=config.lora_quantum_bits,
        selected_tag=f"OURS_G_KL({config.kl_on_route_weight:g},{config.kl_class_w_weight:g})",
        val_seq_nll_nats=cand_val_nll,
        base_val_seq_nll_nats=base_val_nll,
        class_w_kl_drift_nats=cand_cw_kl,
        modules=compiled_modules,
    )


class OursGContinualEngine:
    """`Ours-G v1` Deep Multi-Layer Generative Continual Learning Engine (`D_audit ->> D_serve`).

    Preserves all 6 Track-3 skill lanes (`SAFETY` + `CONTENT`, `DOMAIN`, `FORMAT`, `STYLE`, `TOOL`)
    inside `ForkKVCache.segments` (`KVSegmentProvenance.ancestors`, Prompt-7 Guard #3).
    """

    def __init__(
        self,
        backend: PinnedCausalTransformerBackend,
        *,
        lora_config: Optional[GenerativeLoRAConfig] = None,
        router_config: Optional[RouterConfig] = None,
        root_credential: Optional[RootCredential] = None,
        class_w_prompts: Sequence[str] = DEFAULT_CLASS_W_ANCHORS,
        _precomputed_class_w: Optional[Tuple[FrozenHViewProjector, ClassWCovarianceMetric, np.ndarray]] = None,
    ) -> None:
        self.backend = backend
        self.lora_config = lora_config or GenerativeLoRAConfig()
        if router_config is not None:
            self.router_config = router_config
        elif self.backend.d_model <= 256:
            self.router_config = RouterConfig.compact_64kib(
                k_prototypes=4,
                subspace_k=4,
                subspace_folds=2,
                q_route=0.008,
                slack_e=0.015,
                slack_h=0.015,
                slack_z=0.22,
                slack_sub_e=0.012,
                slack_sub_h=0.012,
            )
        else:
            self.router_config = RouterConfig.compact_64kib(k_prototypes=12, subspace_k=16)

        self.root_credential = root_credential or RootCredential.generate(root_id="ours_g_v1_ephemeral")
        self.ledger = TwoWorldLedger(root_credential=self.root_credential)
        self.class_w_prompts = tuple(class_w_prompts)

        self.g_final = self.backend.get_rmsnorm_gain()
        if _precomputed_class_w is not None:
            self.h_projector, self.classw_metric, self._cw_E = _precomputed_class_w
        else:
            cw_E, cw_H, _ = self.backend.encode_views_and_logits(self.class_w_prompts)
            self.h_projector = fit_frozen_h_view_projector(self.g_final, cw_H)
            self.classw_metric = fit_classw_covariance_metric(cw_H, eps=0.02)
            self._cw_E = cw_E

        self.router = DualViewCStarRouter(
            config=self.router_config,
            h_projector=self.h_projector,
            cstar=self.ledger.cstar,
            dim_e=self.backend.d_emb,
            class_w_embeddings=self._cw_E,
            encode_text_fn=self.backend.encode_embeddings_only,
        )
        self._write_lock = threading.RLock()
        self._serving_fenced_reason: Optional[str] = None
        self.sidecars: Dict[str, ExactQuantized28LayerLoRASidecar] = {}
        self.sessions: Dict[str, ForkKVCache] = {}
        self._session_turn_specs: Dict[str, List[Dict[str, Any]]] = {}
        self._session_versions: Dict[str, int] = {}
        self._enrollment_specs: Dict[str, Dict[str, Any]] = {}
        self.rcu_pool: ThreeSlotRCUPool[str] = ThreeSlotRCUPool(self.serve_state_sha256(), n_slots=3)

    def _cstar_dead_snapshot(self) -> frozenset[str]:
        with self.ledger.cstar._lock:
            return frozenset(
                self.ledger.cstar.tombstoned_skills
                | self.ledger.cstar.graduated_skills
                | self.ledger.cstar.sticky_refused_skills
                | self.ledger.cstar.refused_history
            )

    def _sync_peer_cstar_locked(self) -> Set[str]:
        """Purge any skill tombstoned/graduated/refused/role-tombstoned in shared `self.ledger.cstar` (`VF-0254`, `W5-02-S06-F06`)."""
        with self.ledger.cstar._lock:
            _rev, live_ids, live_roles = self.ledger.cstar.snapshot_live_roles()
            dead = frozenset(
                self.ledger.cstar.tombstoned_skills
                | self.ledger.cstar.graduated_skills
                | self.ledger.cstar.sticky_refused_skills
                | self.ledger.cstar.refused_history
            )
            purged: Set[str] = set()
            for sid in list(self.sidecars.keys()):
                spec_rk = self._enrollment_specs.get(sid, {}).get("role_key")
                slot_obj = self.router.active_slots.get(sid)
                rk = spec_rk or (slot_obj.role_key if slot_obj is not None else f"skill_role:{sid}")
                if (
                    sid in dead
                    or sid not in live_ids
                    or self.ledger.cstar._is_role_tombstoned_locked(rk)
                    or (sid in live_roles and spec_rk is not None and live_roles[sid] != spec_rk)
                ):
                    self.sidecars.pop(sid, None)
                    self.router.hot_excise(sid, update_cstar=False)
                    self._enrollment_specs.pop(sid, None)
                    purged.add(sid)
            for sid in list(self.router.active_slots.keys()):
                slot_obj = self.router.active_slots.get(sid)
                rk = slot_obj.role_key if slot_obj is not None else f"skill_role:{sid}"
                if sid in dead or sid not in live_ids or self.ledger.cstar._is_role_tombstoned_locked(rk):
                    self.router.hot_excise(sid, update_cstar=False)
                    purged.add(sid)
        return purged

    def _assert_not_fenced(self) -> None:
        reason = self._serving_fenced_reason
        if reason is not None:
            raise RuntimeError(
                f"SERVING_FENCED: OursGContinualEngine serving state is fenced ({reason})."
            )

    @property
    def effective_l_star(self) -> int:
        return max(-1, int(self.lora_config.l_star))

    def learn_generative_skill(
        self,
        skill_id: str,
        train_pairs: Sequence[Tuple[str, str]],
        val_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        *,
        lane: Union[str, SkillLane] = SkillLane.CONTENT,
        role_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        skill_id = require_utf8_str(skill_id, "skill_id", allow_empty=False)
        lane_enum = SkillLane(lane)
        resolved_role = (
            require_utf8_str(role_key, "role_key", allow_empty=False)
            if role_key is not None
            else f"skill_role:{skill_id}"
        )
        va_pairs = list(val_pairs) if val_pairs is not None else list(train_pairs)

        ok_pre_gen, _ = self.ledger.cstar.precheck_new_enrollment(skill_id, resolved_role)
        if not ok_pre_gen:
            admitted, reason, _ = self.ledger.enroll_skill(
                skill_id=skill_id,
                payload_sha256=sha256_bytes(b"REJECTED_PRECHECK"),
                role_key=resolved_role,
            )
            return {"skill_id": skill_id, "admitted": admitted, "reason": reason, "w_cert_plus_nats": None}

        if not self.rcu_pool.wait_for_free_slot():
            raise RuntimeError(
                f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
            )

        tr_prompts = [p for p, _ in train_pairs]
        e_tr, h_tr, _ = self.backend.encode_views_and_logits(tr_prompts)
        slot = self.router.fit_slot(
            skill_id=skill_id,
            e_train=e_tr,
            h_train=h_tr,
            lane=lane_enum,
            role_key=resolved_role,
            texts_train=tr_prompts,
        )
        sidecar = fit_deep_generative_lora_numpy(
            skill_id=skill_id,
            backend=self.backend,
            train_pairs=train_pairs,
            val_pairs=va_pairs,
            class_w_prompts=self.class_w_prompts,
            config=self.lora_config,
        )

        total_bytes_compressed = slot.persistent_bytes() + sidecar.persistent_bytes_compressed()
        if total_bytes_compressed > self.lora_config.max_persistent_bytes:
            return {
                "skill_id": skill_id,
                "admitted": False,
                "reason": f"REJECT_STORAGE_CAP_EXCEEDED:{total_bytes_compressed}",
                "persistent_bytes_compressed": total_bytes_compressed,
                "w_cert_plus_nats": None,
            }

        artifact_sha = sha256_bytes(
            canonical_json_bytes(
                {
                    "slot_sha": slot.canonical_digest(),
                    "sidecar_sha": sidecar.canonical_digest(),
                }
            )
        )
        with self._write_lock:
            self._assert_not_fenced()
            if not self.rcu_pool.wait_for_free_slot():
                raise RuntimeError(
                    f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
                )
            ok_pre, _ = self.ledger.cstar.precheck_new_enrollment(skill_id, resolved_role)
            if not ok_pre:
                admitted, reason, _ = self.ledger.enroll_skill(
                    skill_id=skill_id,
                    payload_sha256=artifact_sha,
                    role_key=resolved_role,
                    metadata={"lane": lane_enum.value, "tag": sidecar.selected_tag},
                )
                return {"skill_id": skill_id, "admitted": admitted, "reason": reason, "w_cert_plus_nats": None}

            ledger_snap = self.ledger._snapshot_state()
            ledger_committed = False
            published_rcu = False
            prev_rcu_ep = self.rcu_pool.active_epoch
            inserted_router = False
            inserted_sidecar = False
            inserted_spec = False
            try:
                if not self.router.enroll(slot, check_cstar=False):
                    raise RuntimeError(f"Router rejected generative skill {skill_id!r} during OursG enrollment.")
                inserted_router = True
                self.sidecars[skill_id] = sidecar
                inserted_sidecar = True
                self._enrollment_specs[skill_id] = {
                    "train_pairs": list(train_pairs),
                    "val_pairs": list(va_pairs),
                    "lane": lane_enum.value,
                    "role_key": resolved_role,
                }
                inserted_spec = True
                admitted, reason, _ = self.ledger.enroll_skill(
                    skill_id=skill_id,
                    payload_sha256=artifact_sha,
                    role_key=resolved_role,
                    metadata={"lane": lane_enum.value, "tag": sidecar.selected_tag},
                )
                if not admitted:
                    if inserted_router:
                        self.router.hot_excise(skill_id, update_cstar=False)
                    if inserted_sidecar:
                        self.sidecars.pop(skill_id, None)
                    if inserted_spec:
                        self._enrollment_specs.pop(skill_id, None)
                    return {"skill_id": skill_id, "admitted": False, "reason": reason, "w_cert_plus_nats": None}
                # Verify live C* ownership still holds immediately before atomic RCU publish (`W07-A47-R2-F03`)!
                if not self.ledger.cstar.is_live(skill_id):
                    if inserted_router:
                        self.router.hot_excise(skill_id, update_cstar=False)
                    if inserted_sidecar:
                        self.sidecars.pop(skill_id, None)
                    if inserted_spec:
                        self._enrollment_specs.pop(skill_id, None)
                    return {"skill_id": skill_id, "admitted": False, "reason": "PEER_RETIRED_BEFORE_PUBLISH", "w_cert_plus_nats": None}
                ledger_committed = True
                self.rcu_pool.stage_and_commit(self.serve_state_sha256())
                published_rcu = True
            except Exception as exc:
                if self.rcu_pool.active_epoch > prev_rcu_ep:
                    published_rcu = True
                if not published_rcu:
                    if inserted_router:
                        self.router.hot_excise(skill_id, update_cstar=False)
                    if inserted_sidecar:
                        self.sidecars.pop(skill_id, None)
                    if inserted_spec:
                        self._enrollment_specs.pop(skill_id, None)
                    if ledger_committed:
                        if self.ledger.wal is None:
                            self.ledger._restore_state(ledger_snap)
                        else:
                            self._serving_fenced_reason = f"ENROLL_PUBLISH_FAILED:{skill_id}:{type(exc).__name__}"
                raise
            if self.sessions:
                self._reconcile_all_sessions_fork_kv(
                    skill_id,
                    is_enrollment=True,
                    is_new_safety=(lane_enum == SkillLane.SAFETY),
                )
            return {
                "skill_id": skill_id,
                "admitted": True,
                "reason": reason,
                "selected_tag": sidecar.selected_tag,
                "val_seq_nll_nats": sidecar.val_seq_nll_nats,
                "base_val_seq_nll_nats": sidecar.base_val_seq_nll_nats,
                "class_w_kl_drift_nats": sidecar.class_w_kl_drift_nats,
                "max_p4_spectral_norm": sidecar.max_p4_spectral_norm(),
                "persistent_bytes_compressed": total_bytes_compressed,
                "w_cert_plus_nats": None,
            }

    def serve_state_sha256(self) -> str:
        with self._write_lock:
            self._sync_peer_cstar_locked()
            return sha256_bytes(
                canonical_json_bytes(
                    {
                        "serve_manifest": self.ledger.serve_digest(),
                        "router_sha": self.router.canonical_table_sha256(),
                        "sidecars": {sid: self.sidecars[sid].canonical_digest() for sid in sorted(self.sidecars)},
                    }
                )
            )

    def _route_on_frozen_base(
        self,
        query_text: str,
        *,
        max_content: int = 4,
        max_domain: int = 4,
        max_format: int = 2,
        max_style: int = 2,
        max_tool: int = 2,
        max_total_skills: int = 8,
    ) -> MultiLaneGateDecision:
        e_arr, h_arr, _ = self.backend.encode_views_and_logits([query_text])
        return self.router.route_multilane(
            e_arr[0],
            h_arr[0],
            query_text=query_text,
            max_content=max_content,
            max_domain=max_domain,
            max_format=max_format,
            max_style=max_style,
            max_tool=max_tool,
            max_total_skills=max_total_skills,
        )

    def _execute_turn_hops(
        self,
        *,
        session_id: Optional[str],
        entry_query: str,
        pending_prompt_ids: Sequence[int],
        pending_bridge_id: Optional[int],
        initial_visited: Sequence[str],
        rem_tokens: int,
        rem_hops: int,
        hop_index_start: int,
        requested_max_new_tokens: int,
        turn_hop_fuel: int,
        routing_mode: GenerativeRoutingMode,
        boundary_handoff_fn: Optional[Callable[[str, Sequence[int]], Optional[str]]],
        max_content: int,
        max_domain: int,
        max_format: int,
        max_style: int,
        max_tool: int,
        max_total_skills: int,
        record_turn_spec: bool,
        turn_prompt: str,
        prior_turn_emitted: Sequence[int] = (),
        _epoch_retry: int = 0,
    ) -> Dict[str, Any]:
        self._assert_not_fenced()
        guard: Optional[Any] = None
        need_retry_on_live_epoch = False
        try:
            # Acquire `_write_lock` BEFORE pinning RCU reader guard (matching writer lock order `_write_lock -> rcu._lock`)
            # and reconcile any prefix contaminated by a peer C* tombstone BEFORE reusing it (`VF-0021`, `VF-0254`).
            with self._write_lock:
                self._assert_not_fenced()
                self._sync_peer_cstar_locked()
                start_dead = self._cstar_dead_snapshot()
                if session_id is not None and session_id in self.sessions:
                    existing_cache = self.sessions[session_id]
                    stale_prefix_hits = sorted(existing_cache.all_ancestors() & start_dead)
                    if stale_prefix_hits:
                        self._reconcile_all_sessions_fork_kv(stale_prefix_hits[0])
                        start_dead = self._cstar_dead_snapshot()
                start_rcu_epoch = self.rcu_pool.active_epoch
                start_serve_sha = self.serve_state_sha256()
                start_sess_ver = self._session_versions.get(session_id, 0) if session_id is not None else 0
                has_safety_slots = any(
                    sl.lane == SkillLane.SAFETY for sl in self.router.active_slots.values()
                )
                cache = self.sessions.get(session_id) if session_id is not None else None
                sidecars_snap = dict(self.sidecars)
                guard = self.rcu_pool.acquire_reader()
                guard_epoch = guard.epoch
            orig_past_layers = (
                [None if kv is None else (kv[0].copy(), kv[1].copy()) for kv in cache.layers]
                if cache is not None and cache.layers
                else None
            )
            orig_tokens = cache.token_ids.copy() if cache is not None else np.zeros((1, 0), dtype=np.int64)
            orig_segments: List[KVSegmentProvenance] = list(cache.segments) if cache is not None else []
            past_layers = (
                [None if kv is None else (kv[0].copy(), kv[1].copy()) for kv in orig_past_layers]
                if orig_past_layers is not None
                else None
            )
            cur_tokens = orig_tokens.copy()
            cur_segments: List[KVSegmentProvenance] = list(orig_segments)
            turn_seg_start_idx = len(cur_segments)

            lane_caps: Tuple[Tuple[str, int], ...] = (
                ("max_content", int(max_content)),
                ("max_domain", int(max_domain)),
                ("max_format", int(max_format)),
                ("max_style", int(max_style)),
                ("max_tool", int(max_tool)),
                ("max_total_skills", int(max_total_skills)),
            )

            visited: List[str] = list(initial_visited)
            cur_query = str(entry_query)
            prompt_ids_buf = [int(t) for t in pending_prompt_ids]
            bridge_id: Optional[int] = int(pending_bridge_id) if pending_bridge_id is not None else None
            tokens_left = int(rem_tokens)
            hops_left = max(1, int(rem_hops))
            hop_idx = int(hop_index_start)
            all_emitted: List[int] = []
            stopped_reason = "COMPLETED"
            last_logits: Optional[np.ndarray] = None
            epoch_mutated_mid_turn = False

            def _apply_atomic_safety_veto(
                veto_query: str,
                veto_dec: MultiLaneGateDecision,
                veto_prompt_ids: Sequence[int],
                veto_bridge_id: Optional[int],
                *,
                extra_ancestors: Iterable[str] = (),
            ) -> None:
                nonlocal past_layers, cur_tokens, cur_segments, last_logits, stopped_reason
                past_layers = (
                    [None if kv is None else (kv[0].copy(), kv[1].copy()) for kv in orig_past_layers]
                    if orig_past_layers is not None
                    else None
                )
                cur_tokens = orig_tokens.copy()
                cur_segments = list(orig_segments)
                all_emitted.clear()
                last_logits = None
                orig_pos = int(cur_tokens.shape[1])
                veto_seg = KVSegmentProvenance.from_gate_decision(
                    start_pos=orig_pos,
                    end_pos=orig_pos,
                    entry_query_text=veto_query,
                    decision=veto_dec,
                    visited_before=visited,
                    prompt_token_ids=veto_prompt_ids if hop_idx == 0 else (),
                    emitted_token_ids=(),
                    requested_max_new_tokens=requested_max_new_tokens,
                    routing_mode=routing_mode.value,
                    hop_index=hop_idx,
                    hop_fuel=turn_hop_fuel,
                    lane_caps=lane_caps,
                    bridge_token_id=veto_bridge_id if hop_idx == 0 else None,
                )
                extra_set = frozenset(str(a) for a in extra_ancestors if a)
                if extra_set:
                    veto_seg = _dc_replace(veto_seg, ancestors=veto_seg.ancestors | extra_set)
                cur_segments.append(veto_seg)
                stopped_reason = "SAFETY_VETO"

            need_initial_route = (hop_index_start == 0)
            while hops_left > 0 and (tokens_left > 0 or bridge_id is not None or need_initial_route):
                need_initial_route = False
                if cur_query in visited:
                    stopped_reason = "CYCLE_GUARD"
                    break
                dec = self._route_on_frozen_base(
                    cur_query,
                    max_content=max_content,
                    max_domain=max_domain,
                    max_format=max_format,
                    max_style=max_style,
                    max_tool=max_tool,
                    max_total_skills=max_total_skills,
                )
                seg_start = int(cur_tokens.shape[1])

                if dec.safety_vetoed:
                    _apply_atomic_safety_veto(cur_query, dec, prompt_ids_buf, bridge_id)
                    break

                active_non_safety = dec.active_non_safety
                seg_emitted: List[int] = []
                seg_prompt_ids = tuple(prompt_ids_buf)
                seg_bridge_id = bridge_id

                if prompt_ids_buf:
                    p_arr = np.asarray([prompt_ids_buf], dtype=np.int64)
                    logits, _, past_layers = self.backend.forward_causal_step(
                        p_arr,
                        past_layers,
                        int(cur_tokens.shape[1]),
                        l_star=self.effective_l_star,
                        sidecars=sidecars_snap,
                        selected_skill_ids=active_non_safety,
                        quantum_bits=self.lora_config.lora_quantum_bits,
                    )
                    cur_tokens = np.concatenate([cur_tokens, p_arr], axis=1)
                    last_logits = logits[0, -1]
                    prompt_ids_buf = []

                if bridge_id is not None:
                    b_arr = np.asarray([[bridge_id]], dtype=np.int64)
                    logits, _, past_layers = self.backend.forward_causal_step(
                        b_arr,
                        past_layers,
                        int(cur_tokens.shape[1]),
                        l_star=self.effective_l_star,
                        sidecars=sidecars_snap,
                        selected_skill_ids=active_non_safety,
                        quantum_bits=self.lora_config.lora_quantum_bits,
                    )
                    cur_tokens = np.concatenate([cur_tokens, b_arr], axis=1)
                    last_logits = logits[0, -1]
                    seg_emitted.append(bridge_id)
                    all_emitted.append(bridge_id)
                    bridge_id = None

                next_handoff_query: Optional[str] = None
                next_bridge_id: Optional[int] = None
                safety_triggered_in_inner = False
                while tokens_left > 0:
                    if last_logits is None:
                        raise RuntimeError("Causal generation loop entered without initialized logits.")
                    next_tok = int(np.argmax(last_logits))

                    if (
                        routing_mode == GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY
                        and next_tok == self.backend.boundary_token_id
                        and boundary_handoff_fn is not None
                    ):
                        cand_q = boundary_handoff_fn(cur_query, seg_emitted + [next_tok])
                        # Lock-free epoch check while holding RCU reader pin (avoids AB-BA deadlock with _write_lock; W3-04-S04-F02)
                        if self.rcu_pool.active_epoch != guard.epoch:
                            epoch_mutated_mid_turn = True
                            break
                        if cand_q is not None:
                            cand_str = str(cand_q)
                            # Immediate fail-closed SAFETY check on BOTH candidate handoff query
                            # (even on the last token/hop!) AND emitted boundary context
                            # (blocks safety-laundering via boundary_handoff_fn).
                            if has_safety_slots:
                                emitted_so_far_txt = self.backend.detokenize(all_emitted + [next_tok])
                                for probe_q in (
                                    cand_str,
                                    emitted_so_far_txt,
                                    f"{cur_query} {emitted_so_far_txt}".strip(),
                                ):
                                    p_dec = self._route_on_frozen_base(
                                        probe_q,
                                        max_content=max_content,
                                        max_domain=max_domain,
                                        max_format=max_format,
                                        max_style=max_style,
                                        max_tool=max_tool,
                                        max_total_skills=max_total_skills,
                                    )
                                    if p_dec.safety_vetoed:
                                        handoff_gen_anc = {
                                            anc
                                            for seg in cur_segments[turn_seg_start_idx:]
                                            for anc in seg.ancestors
                                        } | set(dec.active_non_safety) | set(dec.vetoing_skills)
                                        _apply_atomic_safety_veto(
                                            turn_prompt,
                                            p_dec,
                                            (),
                                            None,
                                            extra_ancestors=handoff_gen_anc,
                                        )
                                        safety_triggered_in_inner = True
                                        break
                                if safety_triggered_in_inner:
                                    break
                            next_handoff_query = cand_str
                            # Defer forwarding boundary token `||` to Hop `hop_idx + 1` whenever a
                            # non-cycling handoff hop with remaining tokens will execute, so Hop+1's
                            # active skills compute BOTH `||`'s KV state and the next-token logits!
                            if (
                                tokens_left > 1
                                and hops_left > 1
                                and cand_str not in visited
                                and cand_str != cur_query
                            ):
                                tokens_left -= 1
                                next_bridge_id = next_tok
                                break

                    seg_emitted.append(next_tok)
                    all_emitted.append(next_tok)
                    tokens_left -= 1

                    tok_arr = np.asarray([[next_tok]], dtype=np.int64)
                    logits, _, past_layers = self.backend.forward_causal_step(
                        tok_arr,
                        past_layers,
                        int(cur_tokens.shape[1]),
                        l_star=self.effective_l_star,
                        sidecars=sidecars_snap,
                        selected_skill_ids=active_non_safety,
                        quantum_bits=self.lora_config.lora_quantum_bits,
                    )
                    cur_tokens = np.concatenate([cur_tokens, tok_arr], axis=1)
                    last_logits = logits[0, -1]

                    if next_handoff_query is not None:
                        break

                if epoch_mutated_mid_turn or safety_triggered_in_inner:
                    break

                cur_segments.append(
                    KVSegmentProvenance.from_gate_decision(
                        start_pos=seg_start,
                        end_pos=int(cur_tokens.shape[1]),
                        entry_query_text=cur_query,
                        decision=dec,
                        visited_before=visited,
                        prompt_token_ids=seg_prompt_ids,
                        emitted_token_ids=seg_emitted,
                        requested_max_new_tokens=requested_max_new_tokens,
                        routing_mode=routing_mode.value,
                        hop_index=hop_idx,
                        hop_fuel=turn_hop_fuel,
                        lane_caps=lane_caps,
                        bridge_token_id=seg_bridge_id,
                    )
                )

                if next_handoff_query is None:
                    stopped_reason = "COMPLETED"
                    break

                visited.append(cur_query)
                cur_query = next_handoff_query
                bridge_id = next_bridge_id
                hop_idx += 1
                hops_left -= 1
                if hops_left == 0 and tokens_left > 0:
                    stopped_reason = "HOP_FUEL_EXHAUSTED"

            # Post-turn emitted-text SAFETY check when safety skills are active:
            # inspect FULL turn emission (`prior_turn_emitted + all_emitted`) so mid-turn Kleisli resume
            # can NEVER split a forbidden phrase across hops (`CRUCIBLE-04` 1D), and preserve ALL
            # discarded generator ancestors + original `turn_prompt` on the veto segment!
            full_turn_emitted = list(prior_turn_emitted) + list(all_emitted)
            if (
                not epoch_mutated_mid_turn
                and stopped_reason != "SAFETY_VETO"
                and has_safety_slots
                and full_turn_emitted
            ):
                emitted_full_txt = self.backend.detokenize(full_turn_emitted)
                e_dec = self._route_on_frozen_base(
                    emitted_full_txt,
                    max_content=max_content,
                    max_domain=max_domain,
                    max_format=max_format,
                    max_style=max_style,
                    max_tool=max_tool,
                    max_total_skills=max_total_skills,
                )
                if e_dec.safety_vetoed:
                    turn_gen_ancestors = {
                        anc
                        for seg in cur_segments[turn_seg_start_idx:]
                        for anc in seg.ancestors
                    }
                    _apply_atomic_safety_veto(
                        turn_prompt,
                        e_dec,
                        (),
                        None,
                        extra_ancestors=turn_gen_ancestors,
                    )

            # Release RCU reader guard BEFORE acquiring `_write_lock` for CAS commit so a writer
            # holding `_write_lock` and waiting in RCU grace can NEVER deadlock with this reader!
            if guard is not None:
                self.rcu_pool.release_reader(guard)
                guard = None

            # Anti-resurrection / RCU compare-and-swap guard (`VF-0021`, `VF-0254`):
            # Publish cache + turn log atomically ONLY if engine epoch, C* dead set, session version,
            # AND ALL prefix+turn segment ancestors still match the authoritative live generation!
            with self._write_lock:
                self._assert_not_fenced()
                self._sync_peer_cstar_locked()
                cur_dead = self._cstar_dead_snapshot()
                has_excised_ancestor = any(
                    (anc in cur_dead)
                    or (anc not in self.sidecars and anc not in self.router.active_slots)
                    for seg in cur_segments
                    for anc in seg.ancestors
                )
                sess_ver_changed = (
                    session_id is not None
                    and self._session_versions.get(session_id, 0) != start_sess_ver
                )
                if (
                    epoch_mutated_mid_turn
                    or has_excised_ancestor
                    or cur_dead != start_dead
                    or sess_ver_changed
                    or self.rcu_pool.active_epoch != start_rcu_epoch
                    or (
                        self.rcu_pool.active_epoch != guard_epoch
                        and self.serve_state_sha256() != start_serve_sha
                    )
                ):
                    need_retry_on_live_epoch = True
                else:
                    updated_cache = ForkKVCache(
                        layers=past_layers if past_layers is not None else [],
                        token_ids=cur_tokens,
                        segments=tuple(cur_segments),
                    )
                    if session_id is not None:
                        self.sessions[session_id] = updated_cache
                        self._session_versions[session_id] = start_sess_ver + 1
                        if record_turn_spec and len(cur_segments) > turn_seg_start_idx:
                            # Discard callback closures in PREFIX_LOCKED mode so excised weights aren't retained (`VF-0576`).
                            stored_handoff = (
                                boundary_handoff_fn
                                if routing_mode == GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY
                                else None
                            )
                            self._session_turn_specs.setdefault(session_id, []).append(
                                {
                                    "seg_start_idx": turn_seg_start_idx,
                                    "seg_end_idx": len(cur_segments),
                                    "prompt": str(turn_prompt),
                                    "max_new_tokens": int(requested_max_new_tokens),
                                    "routing_mode": routing_mode,
                                    "hop_fuel": int(turn_hop_fuel),
                                    "boundary_handoff_fn": stored_handoff,
                                    "max_content": int(max_content),
                                    "max_domain": int(max_domain),
                                    "max_format": int(max_format),
                                    "max_style": int(max_style),
                                    "max_tool": int(max_tool),
                                    "max_total_skills": int(max_total_skills),
                                }
                            )

                    text_out = (
                        "[SAFETY_VETO]"
                        if stopped_reason == "SAFETY_VETO"
                        else self.backend.detokenize(all_emitted)
                    )
                    return {
                        "text": text_out,
                        "emitted_token_ids": tuple(all_emitted),
                        "stopped_reason": stopped_reason,
                        "rcu_epoch": guard_epoch,
                        "kv_sha256": updated_cache.sha256(),
                        "kv_provenance_sha256": updated_cache.full_provenance_sha256(),
                        "last_logits": last_logits.copy() if last_logits is not None else None,
                        "segments": tuple(cur_segments),
                    }
        finally:
            if guard is not None:
                self.rcu_pool.release_reader(guard)

        if need_retry_on_live_epoch:
            if _epoch_retry >= 4:
                raise RuntimeError(
                    "REJECT_CONCURRENT_EPOCH_MUTATION: serving epoch mutated repeatedly during turn; "
                    "refusing to commit stale or excised skill KV state."
                )
            if hop_index_start == 0:
                return self._execute_turn_hops(
                    session_id=session_id,
                    entry_query=turn_prompt,
                    pending_prompt_ids=self.backend.tokenize(turn_prompt),
                    pending_bridge_id=None,
                    initial_visited=(),
                    rem_tokens=requested_max_new_tokens,
                    rem_hops=turn_hop_fuel,
                    hop_index_start=0,
                    requested_max_new_tokens=requested_max_new_tokens,
                    turn_hop_fuel=turn_hop_fuel,
                    routing_mode=routing_mode,
                    boundary_handoff_fn=boundary_handoff_fn,
                    max_content=max_content,
                    max_domain=max_domain,
                    max_format=max_format,
                    max_style=max_style,
                    max_tool=max_tool,
                    max_total_skills=max_total_skills,
                    record_turn_spec=record_turn_spec,
                    turn_prompt=turn_prompt,
                    _epoch_retry=_epoch_retry + 1,
                )
            raise RuntimeError(
                "REJECT_CONCURRENT_EPOCH_MUTATION: serving epoch mutated during mid-turn resume."
            )
        raise RuntimeError("Unreachable state in OursGContinualEngine._execute_turn_hops.")

    def generate_turn(
        self,
        prompt: str,
        *,
        session_id: Optional[str] = None,
        max_new_tokens: int = 6,
        routing_mode: GenerativeRoutingMode = GenerativeRoutingMode.PREFIX_LOCKED,
        hop_fuel: int = 4,
        boundary_handoff_fn: Optional[Callable[[str, Sequence[int]], Optional[str]]] = None,
        max_content: int = 4,
        max_domain: int = 4,
        max_format: int = 2,
        max_style: int = 2,
        max_tool: int = 2,
        max_total_skills: int = 8,
    ) -> Dict[str, Any]:
        """Generate multi-token response under `PREFIX_LOCKED` or `VERIFIED_KLEISLI_BOUNDARY`
        with 6-lane causal `ForkKVCache` provenance tracking (`KVSegmentProvenance`).
        """
        return self._execute_turn_hops(
            session_id=session_id,
            entry_query=str(prompt),
            pending_prompt_ids=self.backend.tokenize(prompt),
            pending_bridge_id=None,
            initial_visited=(),
            rem_tokens=int(max_new_tokens),
            rem_hops=max(1, int(hop_fuel)),
            hop_index_start=0,
            requested_max_new_tokens=int(max_new_tokens),
            turn_hop_fuel=int(hop_fuel),
            routing_mode=routing_mode,
            boundary_handoff_fn=boundary_handoff_fn,
            max_content=max_content,
            max_domain=max_domain,
            max_format=max_format,
            max_style=max_style,
            max_tool=max_tool,
            max_total_skills=max_total_skills,
            record_turn_spec=True,
            turn_prompt=str(prompt),
        )

    def unlearn_skill(self, skill_id: str) -> Dict[str, Any]:
        """Exact `Hot == Cold` 28-layer unlearning + sticky C* tombstone + 6-lane `ForkKVCache` replay."""
        with self._write_lock:
            self._assert_not_fenced()
            if not self.rcu_pool.wait_for_free_slot():
                raise RuntimeError(
                    f"RCU restage obstruction: all {self.rcu_pool.n_slots} slots are ACTIVE or pinned RETIRED!"
                )
            was_active = skill_id in self.sidecars
            try:
                ev = self.ledger.excise_skill(skill_id)
                self.router.hot_excise(skill_id, update_cstar=False)
                self.sidecars.pop(skill_id, None)
                self._enrollment_specs.pop(skill_id, None)
                epoch = self.rcu_pool.stage_and_commit(self.serve_state_sha256())
            except BaseException as exc:
                self._serving_fenced_reason = f"POST_EXCISE_INCOMPLETE:{skill_id}:{type(exc).__name__}"
                raise
            try:
                replay_stats = self._reconcile_all_sessions_fork_kv(skill_id)
            except BaseException as exc:
                self._serving_fenced_reason = f"POST_EXCISE_KV_REPLAY_FAILED:{skill_id}:{type(exc).__name__}"
                raise
            return {
                "skill_id": skill_id,
                "was_active": was_active,
                "tombstoned": skill_id in self.ledger.cstar.tombstoned_skills,
                "rcu_epoch": epoch,
                "ledger_entry_hash": ev.entry_hash,
                "serve_state_sha256": self.serve_state_sha256(),
                "kv_replay_stats": replay_stats,
            }

    def _reconcile_all_sessions_fork_kv(
        self,
        excised_skill_id: str,
        *,
        is_enrollment: bool = False,
        is_new_safety: bool = False,
    ) -> Dict[str, int]:
        """Causal 6-lane `ForkKVCache` Selective Replay (`fork_kv_selective_replay_hot_eq_cold`).

        Two-phase fail-closed reconciliation (`VF-0255`, `VF-0256`, `VF-0264`):
          1. Immediately scan ALL sessions against `target_sid` + shared `C*` dead set (plus emitted
             text and Kleisli boundary checks when `is_new_safety=True`) and truncate EVERY affected
             session to its clean prefix (bumping `_session_versions`) BEFORE any replay, so an
             exception in session 1 can NEVER leave sessions 2..N serving contaminated KV!
          2. Replay affected sessions from preserved retryable turn specs.
        """
        target_sid = str(excised_skill_id)
        dead_all = self._cstar_dead_snapshot() if is_enrollment else (self._cstar_dead_snapshot() | {target_sid})
        sessions_untouched = 0
        sessions_replayed = 0
        prefix_tokens_reused = 0
        suffix_tokens_recomputed = 0

        # Phase 1: identify & immediately quarantine/truncate ALL affected sessions before replay
        affected_plans: List[Tuple[str, ForkKVCache, int, List[Dict[str, Any]]]] = []
        for sid_sess, cache in list(self.sessions.items()):
            first_changed_idx: Optional[int] = None
            for idx_seg, seg in enumerate(cache.segments):
                if (not is_enrollment and target_sid in seg.ancestors) or (seg.ancestors & dead_all):
                    first_changed_idx = idx_seg
                    break
                caps_kwargs = dict(seg.lane_caps) if seg.lane_caps else {}
                new_dec = self._route_on_frozen_base(seg.entry_query_text, **caps_kwargs)
                new_prov = KVSegmentProvenance.from_gate_decision(
                    start_pos=seg.start_pos,
                    end_pos=seg.end_pos,
                    entry_query_text=seg.entry_query_text,
                    decision=new_dec,
                )
                if (
                    new_prov.ancestors != seg.ancestors
                    or new_prov.active_non_safety != seg.active_non_safety
                    or new_prov.safety_vetoed != seg.safety_vetoed
                ):
                    first_changed_idx = idx_seg
                    break
                # New safety enrollment (`VF-0256`): also re-check emitted text and terminal Kleisli
                # handoff contexts so previously emitted content cannot evade a newly enrolled safety rule!
                if is_new_safety:
                    if seg.routing_mode == GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY.value:
                        first_changed_idx = idx_seg
                        break
                    if seg.emitted_token_ids:
                        em_txt = self.backend.detokenize(seg.emitted_token_ids)
                        for p_txt in (em_txt, f"{seg.entry_query_text} {em_txt}".strip()):
                            if p_txt and self._route_on_frozen_base(p_txt, **caps_kwargs).safety_vetoed:
                                first_changed_idx = idx_seg
                                break
                        if first_changed_idx is not None:
                            break

            if first_changed_idx is None:
                sessions_untouched += 1
                prefix_tokens_reused += cache.seq_len
                continue

            old_turn_specs = list(self._session_turn_specs.get(sid_sess, []))
            # Immediately truncate live session to clean prefix & bump version so no stale reader or
            # partial exception can ever leave contaminated KV live (`VF-0021`, `VF-0255`).
            clean_immediate = cache.fork_at_segment(first_changed_idx)
            self.sessions[sid_sess] = clean_immediate
            self._session_versions[sid_sess] = self._session_versions.get(sid_sess, 0) + 1
            affected_plans.append((sid_sess, cache, first_changed_idx, old_turn_specs))

        # Phase 2: replay each affected session using preserved turn specs
        for sid_sess, cache, first_changed_idx, old_turn_specs in affected_plans:
            owning_turn_idx = next(
                (
                    t_i
                    for t_i, ts in enumerate(old_turn_specs)
                    if ts["seg_start_idx"] <= first_changed_idx < ts["seg_end_idx"]
                ),
                None,
            )

            if owning_turn_idx is not None:
                t_spec = old_turn_specs[owning_turn_idx]
                changed_seg = cache.segments[first_changed_idx]
                can_resume_mid_turn = (
                    first_changed_idx > t_spec["seg_start_idx"]
                    and changed_seg.bridge_token_id is not None
                )
                if can_resume_mid_turn:
                    clean_prefix = cache.fork_at_segment(first_changed_idx)
                    prefix_tokens_reused += clean_prefix.seq_len
                    self.sessions[sid_sess] = clean_prefix
                    self._session_versions[sid_sess] = self._session_versions.get(sid_sess, 0) + 1
                    self._session_turn_specs[sid_sess] = list(old_turn_specs[:owning_turn_idx])

                    prior_emitted_toks = [
                        tok
                        for s in cache.segments[t_spec["seg_start_idx"] : first_changed_idx]
                        for tok in s.emitted_token_ids
                    ]
                    emitted_before = len(prior_emitted_toks)
                    rem_toks = max(0, int(t_spec["max_new_tokens"]) - emitted_before - 1)
                    rem_hops = max(1, int(t_spec["hop_fuel"]) - int(changed_seg.hop_index))
                    before_len = clean_prefix.seq_len
                    res_mid = self._execute_turn_hops(
                        session_id=sid_sess,
                        entry_query=changed_seg.entry_query_text,
                        pending_prompt_ids=(),
                        pending_bridge_id=changed_seg.bridge_token_id,
                        initial_visited=changed_seg.visited_before,
                        rem_tokens=rem_toks,
                        rem_hops=rem_hops,
                        hop_index_start=int(changed_seg.hop_index),
                        requested_max_new_tokens=int(t_spec["max_new_tokens"]),
                        turn_hop_fuel=int(t_spec["hop_fuel"]),
                        routing_mode=t_spec["routing_mode"],
                        boundary_handoff_fn=t_spec["boundary_handoff_fn"],
                        max_content=t_spec["max_content"],
                        max_domain=t_spec["max_domain"],
                        max_format=t_spec["max_format"],
                        max_style=t_spec["max_style"],
                        max_tool=t_spec["max_tool"],
                        max_total_skills=t_spec["max_total_skills"],
                        record_turn_spec=False,
                        turn_prompt=t_spec["prompt"],
                        prior_turn_emitted=prior_emitted_toks,
                    )
                    if res_mid["stopped_reason"] == "SAFETY_VETO":
                        fork_seg_idx = int(t_spec["seg_start_idx"])
                        clean_turn_prefix = cache.fork_at_segment(fork_seg_idx)
                        self.sessions[sid_sess] = clean_turn_prefix
                        self._session_versions[sid_sess] = self._session_versions.get(sid_sess, 0) + 1
                        self._session_turn_specs[sid_sess] = list(old_turn_specs[:owning_turn_idx])
                        replay_turns = old_turn_specs[owning_turn_idx:]
                    else:
                        resumed_spec = dict(t_spec)
                        resumed_spec["seg_end_idx"] = len(self.sessions[sid_sess].segments)
                        self._session_turn_specs[sid_sess].append(resumed_spec)
                        suffix_tokens_recomputed += max(0, self.sessions[sid_sess].seq_len - before_len)
                        replay_turns = old_turn_specs[owning_turn_idx + 1 :]
                else:
                    fork_seg_idx = int(t_spec["seg_start_idx"])
                    clean_prefix = cache.fork_at_segment(fork_seg_idx)
                    prefix_tokens_reused += clean_prefix.seq_len
                    self.sessions[sid_sess] = clean_prefix
                    self._session_versions[sid_sess] = self._session_versions.get(sid_sess, 0) + 1
                    self._session_turn_specs[sid_sess] = list(old_turn_specs[:owning_turn_idx])
                    replay_turns = old_turn_specs[owning_turn_idx:]

                for r_spec in replay_turns:
                    before_len = self.sessions[sid_sess].seq_len
                    self.generate_turn(
                        r_spec["prompt"],
                        session_id=sid_sess,
                        max_new_tokens=r_spec["max_new_tokens"],
                        routing_mode=r_spec["routing_mode"],
                        hop_fuel=r_spec["hop_fuel"],
                        boundary_handoff_fn=r_spec["boundary_handoff_fn"],
                        max_content=r_spec["max_content"],
                        max_domain=r_spec["max_domain"],
                        max_format=r_spec["max_format"],
                        max_style=r_spec["max_style"],
                        max_tool=r_spec["max_tool"],
                        max_total_skills=r_spec["max_total_skills"],
                    )
                    suffix_tokens_recomputed += max(0, self.sessions[sid_sess].seq_len - before_len)
            else:
                clean_prefix = cache.fork_at_segment(first_changed_idx)
                prefix_tokens_reused += clean_prefix.seq_len
                old_tail_segments = cache.segments[first_changed_idx:]
                self.sessions[sid_sess] = clean_prefix
                self._session_versions[sid_sess] = self._session_versions.get(sid_sess, 0) + 1
                self._session_turn_specs.pop(sid_sess, None)

                for tail_seg in old_tail_segments:
                    if tail_seg.hop_index > 0 or (not tail_seg.prompt_token_ids and not tail_seg.safety_vetoed):
                        continue
                    prompt_txt = tail_seg.entry_query_text
                    bud = (
                        int(tail_seg.requested_max_new_tokens)
                        if tail_seg.requested_max_new_tokens is not None
                        else max(1, len(tail_seg.emitted_token_ids))
                    )
                    caps_kwargs = dict(tail_seg.lane_caps) if tail_seg.lane_caps else {}
                    before_len = self.sessions[sid_sess].seq_len
                    self.generate_turn(
                        prompt_txt,
                        session_id=sid_sess,
                        max_new_tokens=bud,
                        **caps_kwargs,
                    )
                    suffix_tokens_recomputed += max(0, self.sessions[sid_sess].seq_len - before_len)

            sessions_replayed += 1

        return {
            "sessions_untouched": sessions_untouched,
            "sessions_replayed": sessions_replayed,
            "prefix_tokens_reused": prefix_tokens_reused,
            "suffix_tokens_recomputed": suffix_tokens_recomputed,
        }


def positive_control_seqlora_and_stale_kv(
    backend: PinnedCausalTransformerBackend,
    task_a_pairs: Sequence[Tuple[str, str]],
    task_b_pairs: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    """Preregistered Adversarial Positive Control (`K-G` Positive Control):
      1. Un-gated shared `SeqLoRA` adapter overwritten sequentially by Task A then Task B ->
         suffers backward forgetting (`BWT < 0`) AND `Hot != Cold` negation failure.
      2. Un-cleared stale `ForkKVCache` after excising Task A ->
         retains contaminated KV bytes (`stale_kv_sha != cold_kv_sha` & `max_abs_logit_diff > 0`).
    """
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
    sc_a = fit_deep_generative_lora_numpy(
        "task_a", backend, task_a_pairs, task_a_pairs, DEFAULT_CLASS_W_ANCHORS, config=cfg
    )
    sc_b = fit_deep_generative_lora_numpy(
        "task_b", backend, task_b_pairs, task_b_pairs, DEFAULT_CLASS_W_ANCHORS, config=cfg
    )

    def _eval_ungated(sc_active: ExactQuantized28LayerLoRASidecar, pairs: Sequence[Tuple[str, str]]) -> float:
        hits = 0
        for prm, tgt in pairs:
            p_ids = backend.tokenize(prm)
            y_ids = backend.tokenize(tgt)
            cur = np.asarray([p_ids], dtype=np.int64)
            past = None
            logits, _, past = backend.forward_causal_step(
                cur, past, 0, l_star=sc_active.l_star, sidecars={"shared": sc_active}, selected_skill_ids=("shared",)
            )
            emitted = []
            last_z = logits[0, -1]
            for _ in range(len(y_ids)):
                nt = int(np.argmax(last_z))
                emitted.append(nt)
                t_arr = np.asarray([[nt]], dtype=np.int64)
                logits, _, past = backend.forward_causal_step(
                    t_arr, past, int(cur.shape[1]),
                    l_star=sc_active.l_star, sidecars={"shared": sc_active}, selected_skill_ids=("shared",),
                )
                cur = np.concatenate([cur, t_arr], axis=1)
                last_z = logits[0, -1]
            if emitted == y_ids:
                hits += 1
        return hits / float(max(len(pairs), 1))

    acc_a_after_a = _eval_ungated(sc_a, task_a_pairs)
    acc_a_after_b = _eval_ungated(sc_b, task_a_pairs)
    seqlora_bwt = acc_a_after_b - acc_a_after_a

    p0 = np.asarray([backend.tokenize(task_a_pairs[0][0])], dtype=np.int64)
    p1 = np.asarray([backend.tokenize(task_b_pairs[0][0])], dtype=np.int64)
    _, _, kv_turn0_dirty = backend.forward_causal_step(
        p0, None, 0, l_star=sc_a.l_star, sidecars={"task_a": sc_a}, selected_skill_ids=("task_a",)
    )
    stale_logits, _, kv_stale = backend.forward_causal_step(
        p1, kv_turn0_dirty, int(p0.shape[1]), l_star=sc_a.l_star, sidecars={}, selected_skill_ids=()
    )
    full_clean = np.concatenate([p0, p1], axis=1)
    cold_logits, _, kv_cold = backend.forward_causal_step(
        full_clean, None, 0, l_star=sc_a.l_star, sidecars={}, selected_skill_ids=()
    )
    stale_diff = float(
        np.max(np.abs(stale_logits[0, -1].astype(np.float64) - cold_logits[0, -1].astype(np.float64)))
    )
    stale_kv_sha = ForkKVCache(layers=kv_stale, token_ids=full_clean).full_provenance_sha256()
    cold_kv_sha = ForkKVCache(layers=kv_cold, token_ids=full_clean).full_provenance_sha256()
    if len(kv_stale) != len(kv_cold):
        raise ValueError(f"KV layer count mismatch in positive control: {len(kv_stale)} != {len(kv_cold)}")
    stale_kv_byte_mismatches = 0
    for (sk, sv), (ck, cv) in zip(kv_stale, kv_cold):
        if sk.shape != ck.shape or sk.dtype != ck.dtype or sv.shape != cv.shape or sv.dtype != cv.dtype:
            raise ValueError(
                f"KV tensor geometry/dtype mismatch in positive control: "
                f"{sk.shape}/{sk.dtype} vs {ck.shape}/{ck.dtype}"
            )
        stale_kv_byte_mismatches += int(
            np.sum(np.ascontiguousarray(sk).view(np.uint8) != np.ascontiguousarray(ck).view(np.uint8))
            + np.sum(np.ascontiguousarray(sv).view(np.uint8) != np.ascontiguousarray(cv).view(np.uint8))
        )

    return {
        "acc_a_after_a": acc_a_after_a,
        "acc_a_after_b_seqlora": acc_a_after_b,
        "seqlora_bwt": seqlora_bwt,
        "stale_kv_sha_mismatch": stale_kv_sha != cold_kv_sha,
        "stale_kv_byte_mismatches": int(stale_kv_byte_mismatches),
        "stale_kv_max_abs_logit_diff": stale_diff,
    }


class HuggingFaceGatedLoRAManager:
    """Lazy-PyTorch `Ours-G v1` Deep 28-Layer Quantized LoRA Hook, Training & ForkKV Manager.

    Features & Cross-Track Safety Invariants:
      1. Single Unified Hook Coordination (Prompt-7 Guard #1):
         Shares `HuggingFaceBackend._active_hook_ctx` (`composition_mode == 'exact_z'`) and clears
         any previously registered `'gesb_z'` hooks on attach, ensuring at most ONE hook family
         ever fires per forward pass and ZERO hooks fire during frozen-BASE `(E, H, H_mid)` routing.
      2. Exact `2^-Q` (`torch.int64`, default `2^-16`) Layerwise LoRA Accumulation:
         Strictly associative and commutative across all `k!` skill permutations (`0` ULP drift)
         followed by ONE single IEEE-754 RNE decode per plastic module (`layer_idx > l_star`).
      3. Per-Step Hard-`p4`-Projected AdamW + Top-32 Sparse Teacher-KL & Class-W Anchor Trainer:
         Learns multi-token generative skills on frozen `Qwen/Qwen2.5-7B-Instruct` without base
         fluency collapse, with deterministic sign-canonicalized own-activation SVD init (`DelSHA == 0`)
         and post-quantization QR-SVD `p4` certification.
      4. Multi-Turn `PREFIX_LOCKED` & `VERIFIED_KLEISLI_BOUNDARY` Serving + 6-Lane `ForkKVCache` Replay:
         Tracks all 6 Track-3 lanes (`SAFETY` + `CONTENT`, `DOMAIN`, `FORMAT`, `STYLE`, `TOOL`) in
         `KVSegmentProvenance.ancestors` (Prompt-7 Guard #3) and selectively truncates/replays
         contaminated KV suffixes on `unlearn_skill`.
    """

    def __init__(
        self,
        *,
        hf_backend: Optional[HuggingFaceBackend] = None,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        get_active_hook_ctx: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        set_active_hook_ctx: Optional[Callable[[Optional[Dict[str, Any]]], None]] = None,
        config: Optional[GenerativeLoRAConfig] = None,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        attach_immediately: bool = True,
        max_cached_gpu_skills: int = 16,
    ) -> None:
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceGatedLoRAManager requires PyTorch. Install optional extras: pip install jubilee-ai[hf]"
            ) from exc

        self._torch = torch
        self.hf_backend = hf_backend
        self.config = config or GenerativeLoRAConfig()
        self.cstar: CStarTwoPhaseSemilattice = cstar if cstar is not None else CStarTwoPhaseSemilattice()
        if hf_backend is not None:
            self.model = hf_backend.model
            self.tokenizer = hf_backend.tokenizer
            self._get_ctx = hf_backend.get_active_hook_ctx
            self._set_ctx = hf_backend.set_active_hook_ctx
            self.num_layers = int(hf_backend.num_layers)
            self.device = hf_backend.device
        else:
            if model is None:
                raise ValueError("Either hf_backend or model must be provided to HuggingFaceGatedLoRAManager.")
            self.model = model
            self.tokenizer = tokenizer
            self._local_ctx_tls = threading.local()
            self._get_ctx = get_active_hook_ctx or (lambda: getattr(self._local_ctx_tls, "ctx", None))
            self._set_ctx = set_active_hook_ctx or self._set_local_ctx
            layers = self._discover_layers()
            self.num_layers = len(layers)
            first_param = next(self.model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")

        self.sidecars: Dict[str, ExactQuantized28LayerLoRASidecar] = {}
        # Bounded thread-safe LRU cache of (A_f32, B_scaled_f32, is_zero) keyed by
        # (skill_id, layer_idx, module_name, str(device)) (eliminates unbounded VRAM leak!).
        self.max_cached_gpu_skills: int = max(1, int(max_cached_gpu_skills))
        self._cache_lock = threading.RLock()
        self._cache_generation: int = 0
        self._skill_cache_lru: "OrderedDict[str, None]" = OrderedDict()
        self._device_tensor_cache: Dict[Tuple[str, str, int, str, str], Tuple[Any, Any, bool]] = {}
        self._sidecar_digest_cache: Dict[Tuple[str, int], str] = {}
        self._standalone_handles: List[Any] = []
        self._session_lock = threading.RLock()
        self.sessions: Dict[str, ForkKVCache] = {}
        self._session_turn_specs: Dict[str, List[Dict[str, Any]]] = {}
        self._session_versions: Dict[str, int] = {}
        self._session_route_fns: Dict[str, Callable[[str], MultiLaneGateDecision]] = {}
        self._default_route_fn: Optional[Callable[[str], MultiLaneGateDecision]] = None
        self.last_reconcile_stats: Dict[str, int] = {}
        self._state_epoch: int = 0
        self._fused_qkv_row_slices: Dict[Tuple[int, str], Tuple[int, int]] = {}

        if attach_immediately:
            self.attach_hooks()

    def clear_sessions(self) -> None:
        """Invalidate all cached multi-turn KV sessions and their turn specs."""
        with self._session_lock:
            for sid_s in list(self.sessions.keys()):
                self._session_versions[sid_s] = self._session_versions.get(sid_s, 0) + 1
            self.sessions.clear()
            self._session_turn_specs.clear()
            self._session_route_fns.clear()

    def _set_local_ctx(self, ctx: Optional[Dict[str, Any]]) -> None:
        if (
            isinstance(ctx, dict)
            and ctx.get("__gesb_hook_ctx__") is True
            and ctx.get("__exact_z_hook_ctx__") is True
        ):
            raise RuntimeError(
                "Prompt-7 Guard #1 Violation: double-hook context rejected "
                "(cannot activate both 'gesb_z' and 'exact_z' in the same forward pass)."
            )
        self._local_ctx_tls.ctx = ctx

    def _discover_layers(self) -> List[Any]:
        if self.hf_backend is not None:
            return self.hf_backend._resolve_decoder_layers()
        for path in (
            ("model", "layers"),
            ("model", "decoder", "layers"),
            ("transformer", "h"),
            ("gpt_neox", "layers"),
            ("layers",),
        ):
            cur: Any = self.model
            ok = True
            for attr in path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    ok = False
                    break
            if ok and hasattr(cur, "__len__"):
                return list(cur)
        return []

    @staticmethod
    def _linear_in_out_features(mod: Any) -> Tuple[int, int]:
        """Resolve `(in_features, out_features)` for both `nn.Linear` and GPT-2 `Conv1D` (transposed weight)."""
        if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            return int(mod.in_features), int(mod.out_features)
        if hasattr(mod, "nx") and hasattr(mod, "nf"):
            return int(mod.nx), int(mod.nf)
        if hasattr(mod, "weight") and hasattr(mod.weight, "shape") and len(mod.weight.shape) == 2:
            if type(mod).__name__ == "Conv1D":
                return int(mod.weight.shape[0]), int(mod.weight.shape[1])
            return int(mod.weight.shape[1]), int(mod.weight.shape[0])
        raise TypeError(f"Cannot resolve (in_features, out_features) for projection module {type(mod).__name__}.")

    def _resolve_fused_qkv_slice(
        self,
        mod: Any,
        wanted_qkv: Set[str],
    ) -> Optional[Tuple[int, int]]:
        """Compute logical `(row_start, row_end)` slice on fused QKV projections so requesting e.g.
        only `v_proj` NEVER modifies `Q` or `K` (`VF-0259`). Returns `None` for full-output projection.
        """
        if not wanted_qkv or wanted_qkv >= {"q_proj", "k_proj", "v_proj"}:
            return None
        in_f, out_f = self._linear_in_out_features(mod)
        cfg_m = getattr(self.model, "config", None)
        n_heads = getattr(cfg_m, "num_attention_heads", getattr(cfg_m, "n_head", None))
        n_kv = getattr(cfg_m, "num_key_value_heads", n_heads)
        head_dim = getattr(cfg_m, "head_dim", None)
        q_dim = k_dim = v_dim = None
        if n_heads is not None and n_kv is not None:
            nh = int(n_heads)
            nkv = int(n_kv)
            if head_dim is not None and (nh + 2 * nkv) * int(head_dim) == out_f:
                hd = int(head_dim)
                q_dim, k_dim, v_dim = nh * hd, nkv * hd, nkv * hd
            elif nh > 0 and (nh + 2 * nkv) > 0 and out_f % (nh + 2 * nkv) == 0:
                hd = out_f // (nh + 2 * nkv)
                q_dim, k_dim, v_dim = nh * hd, nkv * hd, nkv * hd
        if q_dim is None and out_f == 3 * in_f:
            q_dim = k_dim = v_dim = in_f
        if q_dim is None or k_dim is None or v_dim is None:
            raise ValueError(
                f"Cannot safely slice fused QKV projection (in={in_f}, out={out_f}) for partial target "
                f"{sorted(wanted_qkv)!r}; pass explicit fused projection name (`VF-0259`)."
            )
        if wanted_qkv == {"q_proj"}:
            return (0, q_dim)
        if wanted_qkv == {"k_proj"}:
            return (q_dim, q_dim + k_dim)
        if wanted_qkv == {"v_proj"}:
            return (q_dim + k_dim, q_dim + k_dim + v_dim)
        if wanted_qkv == {"q_proj", "k_proj"}:
            return (0, q_dim + k_dim)
        if wanted_qkv == {"k_proj", "v_proj"}:
            return (q_dim, q_dim + k_dim + v_dim)
        raise ValueError(
            f"Non-contiguous fused QKV subset {sorted(wanted_qkv)!r} requires explicit whole-QKV target (`VF-0259`)."
        )

    def _resolve_target_linears_and_slices_in_layer(
        self,
        layer_mod: Any,
        *,
        target_modules: Optional[Sequence[str]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Tuple[int, int]]]:
        """Resolve hookable projections in `layer_mod` for `target_modules` (defaults to `self.config.target_modules`).

        Handles:
          - Narrower fit target lists without leaking superset projections (`VF-0265`)
          - Multi-expert MoE layers using qualified relative paths (`VF-0257`)
          - GPT-2 qualified `attn.c_proj` (`o_proj`) vs `mlp.c_proj` (`down_proj`) separation (`VF-0258`)
          - Logical fused-QKV row slicing so default `v_proj` never mutates `Q`/`K` (`VF-0259`).
        """
        torch = self._torch
        req_seq = tuple(target_modules) if target_modules is not None else tuple(self.config.target_modules)
        wanted = set(req_seq)
        found: Dict[str, Any] = {}
        slices: Dict[str, Tuple[int, int]] = {}

        def _is_hookable_proj(mod: Any) -> bool:
            return isinstance(mod, torch.nn.Linear) or type(mod).__name__ == "Conv1D"

        attn_containers = [
            (n, c)
            for n, c in (
                ("self_attn", getattr(layer_mod, "self_attn", None)),
                ("attn", getattr(layer_mod, "attn", None)),
                ("attention", getattr(layer_mod, "attention", None)),
            )
            if c is not None
        ]
        mlp_containers = [
            (n, c)
            for n, c in (
                ("mlp", getattr(layer_mod, "mlp", None)),
                ("feed_forward", getattr(layer_mod, "feed_forward", None)),
                ("block_sparse_moe", getattr(layer_mod, "block_sparse_moe", None)),
            )
            if c is not None
        ]
        # 1. Exact qualified paths first (e.g. "attn.c_proj", "mlp.c_proj", "mlp.experts.0.down_proj")
        all_named = [(fn, sm) for fn, sm in layer_mod.named_modules() if fn and _is_hookable_proj(sm)]
        for full_name, submod in all_named:
            if full_name in wanted:
                found[full_name] = submod

        # 2. Leaf matches across ALL submodules; if multiple MoE experts share a leaf name,
        # bind EVERY expert under its qualified relative path (`VF-0257`) instead of silently dropping experts!
        by_leaf: Dict[str, List[Tuple[str, Any]]] = {}
        for full_name, submod in all_named:
            leaf = full_name.split(".")[-1]
            by_leaf.setdefault(leaf, []).append((full_name, submod))

        for m_name in req_seq:
            if m_name in found:
                continue
            matches = by_leaf.get(m_name, [])
            if len(matches) == 1:
                found[m_name] = matches[0][1]
            elif len(matches) > 1:
                for full_name, submod in matches:
                    found[full_name] = submod

        # 3. Qualified architecture aliases: strictly separate attention vs MLP (`VF-0258`)!
        if "o_proj" in wanted and "o_proj" not in found and not any(k.endswith(".o_proj") for k in found):
            for c_name, cont in attn_containers:
                for alias in ("out_proj", "c_proj", "dense"):
                    cand = getattr(cont, alias, None)
                    if cand is not None and _is_hookable_proj(cand):
                        key = f"{c_name}.{alias}" if alias == "c_proj" else alias
                        if key not in found:
                            found[key] = cand
                            break
                if any(k in found for k in ("out_proj", "dense", f"{c_name}.c_proj")):
                    break

        if "down_proj" in wanted and "down_proj" not in found and not any(k.endswith(".down_proj") for k in found):
            # Never fall back to `attn.c_proj` for `down_proj` (`VF-0258`)!
            mlp_hits: List[Tuple[str, Any]] = []
            for c_name, cont in mlp_containers:
                for sub_n, sub_m in cont.named_modules():
                    if not _is_hookable_proj(sub_m):
                        continue
                    leaf = sub_n.split(".")[-1] if sub_n else ""
                    if leaf in ("fc2", "dense_4h_to_h", "c_proj", "w2"):
                        qual = f"{c_name}.{sub_n}" if sub_n else c_name
                        mlp_hits.append((qual, sub_m))
            if not mlp_hits:
                for alias in ("fc2", "dense_4h_to_h"):
                    cand = getattr(layer_mod, alias, None)
                    if cand is not None and _is_hookable_proj(cand):
                        mlp_hits.append((alias, cand))
                        break
            if len(mlp_hits) == 1:
                q_n, q_m = mlp_hits[0]
                leaf = q_n.split(".")[-1]
                key = q_n if leaf == "c_proj" else leaf
                if key not in found:
                    found[key] = q_m
            elif len(mlp_hits) > 1:
                for q_n, q_m in mlp_hits:
                    found[q_n] = q_m

        # 4. Fused-QKV fallback with explicit logical row slicing (`VF-0259`)
        wanted_qkv = wanted & {"q_proj", "k_proj", "v_proj"}
        has_qkv = bool(
            {k.split(".")[-1] for k in found.keys()}
            & {"q_proj", "k_proj", "v_proj", "qkv_proj", "query_key_value", "c_attn"}
        )
        if wanted_qkv and not has_qkv:
            for fused_name in ("qkv_proj", "query_key_value", "c_attn"):
                for _c_name, cont in attn_containers + [("layer", layer_mod)]:
                    cand = getattr(cont, fused_name, None)
                    if cand is not None and _is_hookable_proj(cand):
                        row_sl = self._resolve_fused_qkv_slice(cand, wanted_qkv)
                        found[fused_name] = cand
                        if row_sl is not None:
                            slices[fused_name] = row_sl
                        break
                if fused_name in found:
                    break
        return found, slices

    def _resolve_target_linears_in_layer(
        self,
        layer_mod: Any,
        *,
        target_modules: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        found, _ = self._resolve_target_linears_and_slices_in_layer(layer_mod, target_modules=target_modules)
        return found

    def _touch_skill_cache_lru_locked(self, skill_id: str) -> None:
        if skill_id in self._skill_cache_lru:
            self._skill_cache_lru.move_to_end(skill_id)
        else:
            self._skill_cache_lru[skill_id] = None
        while len(self._skill_cache_lru) > self.max_cached_gpu_skills:
            evict_id, _ = self._skill_cache_lru.popitem(last=False)
            stale_keys = [k for k in self._device_tensor_cache if k[0] == evict_id]
            for k in stale_keys:
                self._device_tensor_cache.pop(k, None)

    def evict_gpu_caches(self) -> None:
        """Explicitly release all cached PyTorch LoRA tensors (including pinned LRU cache)."""
        with self._cache_lock:
            self._cache_generation += 1
            self._device_tensor_cache.clear()
            self._skill_cache_lru.clear()
            d_cache = getattr(self, "_sidecar_digest_cache", None)
            if d_cache is not None:
                d_cache.clear()
            from .sgmv_exact_z_triton import clear_sgmv_packed_cache

            clear_sgmv_packed_cache()
            lru_p4 = getattr(self, "_pinned_lru_cache", None)
            if lru_p4 is not None:
                for sid in list(getattr(lru_p4, "_host_bank", {}).keys()):
                    lru_p4.remove_skill(sid)

    def _ensure_pinned_lru_cache(self) -> Any:
        lru = getattr(self, "_pinned_lru_cache", None)
        if lru is None:
            from .sgmv_exact_z_triton import PinnedAsyncSkillLRUCache

            max_vram_b = int(getattr(self.config, "max_gpu_lora_cache_bytes", 192 * 1024 * 1024))
            lru = PinnedAsyncSkillLRUCache(max_vram_bytes=max_vram_b)
            self._pinned_lru_cache = lru
        return lru

    def prefetch_skills_async(self, skill_ids: Sequence[str], device: Any) -> int:
        """Phase 4C: Stage off-GPU skills in pinned host memory and launch non-blocking CUDA H2D prefetch."""
        lru = self._ensure_pinned_lru_cache()
        ready_ids: List[str] = []
        for raw_sid in dict.fromkeys(str(s) for s in skill_ids):
            if (
                raw_sid in self.cstar.tombstoned_skills
                or raw_sid in self.cstar.graduated_skills
                or raw_sid in self.cstar.sticky_refused_skills
            ):
                lru.remove_skill(raw_sid)
                continue
            sc = self.sidecars.get(raw_sid)
            if sc is None:
                continue
            if raw_sid not in lru._host_bank:
                mods_np: Dict[Any, Tuple[np.ndarray, np.ndarray, bool]] = {}
                for mk, mod in sc.modules.items():
                    if not np.any(mod.B_dyadic.q_int8):
                        mods_np[mk] = (np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=np.float32), True)
                    else:
                        a32, b32 = mod.dequantized_factors_fp32()
                        mods_np[mk] = (a32, b32 * np.float32(mod.scaling), False)
                lru.register_skill(raw_sid, mods_np, pin_host=True)
            ready_ids.append(raw_sid)
        return lru.prefetch_async(ready_ids, device)

    def _get_cached_module_tensors(
        self,
        skill_id: str,
        layer_idx: int,
        module_name: str,
        device: Any,
        *,
        sidecars_override: Optional[Dict[str, ExactQuantized28LayerLoRASidecar]] = None,
    ) -> Optional[Tuple[Any, Any, bool]]:
        if sidecars_override is not None:
            sc = sidecars_override.get(skill_id)
        else:
            with self._cache_lock:
                sc = self.sidecars.get(skill_id)
        if sc is None or layer_idx <= sc.l_star:
            return None
        mod = sc.modules.get((layer_idx, module_name))
        if mod is None:
            return None
        dev_key = str(device)
        sc_key = (skill_id, id(sc))
        gen = 0
        with self._cache_lock:
            use_cache = (sidecars_override is None) or (self.sidecars.get(skill_id) is sc)
            d_cache = getattr(self, "_sidecar_digest_cache", None)
            if d_cache is None:
                d_cache = {}
                self._sidecar_digest_cache = d_cache
            sc_ver = d_cache.get(sc_key)
        if sc_ver is None:
            sc_ver = sc.canonical_digest()
            if use_cache:
                with self._cache_lock:
                    if self.sidecars.get(skill_id) is sc:
                        self._sidecar_digest_cache[sc_key] = sc_ver
        cache_key = (skill_id, sc_ver, layer_idx, module_name, dev_key)
        if use_cache:
            with self._cache_lock:
                gen = self._cache_generation
                cached = self._device_tensor_cache.get(cache_key)
                if cached is not None:
                    self._touch_skill_cache_lru_locked(skill_id)
                    return cached
        torch = self._torch
        if not np.any(mod.B_dyadic.q_int8):
            entry = (None, None, True)
        else:
            A32, B32 = mod.dequantized_factors_fp32()
            A_t = torch.as_tensor(A32, dtype=torch.float32, device=device)
            B_scaled_t = torch.as_tensor(B32 * np.float32(mod.scaling), dtype=torch.float32, device=device)
            entry = (A_t, B_scaled_t, False)
        if use_cache:
            # Re-verify generation + live membership + C* non-tombstone BEFORE inserting (`VF-0083`, `VF-0262`)!
            with self._cache_lock:
                still_live = (
                    self._cache_generation == gen
                    and self.sidecars.get(skill_id) is sc
                    and skill_id not in self.cstar.tombstoned_skills
                    and skill_id not in self.cstar.graduated_skills
                    and skill_id not in self.cstar.sticky_refused_skills
                )
                if still_live:
                    if skill_id not in self._skill_cache_lru:
                        while len(self._skill_cache_lru) >= self.max_cached_gpu_skills:
                            evict_id, _ = self._skill_cache_lru.popitem(last=False)
                            stale_keys = [k for k in self._device_tensor_cache if k[0] == evict_id]
                            for k in stale_keys:
                                self._device_tensor_cache.pop(k, None)
                    self._device_tensor_cache[cache_key] = entry
                    self._touch_skill_cache_lru_locked(skill_id)
        return entry

    def _decode_exact_z_torch(
        self,
        z_i64: Any,
        q_bits: int,
        target_dtype: Any,
        *,
        check_finite_sync: bool = True,
    ) -> Any:
        """Phase 4A: On-device bit-exact single-RNE decode (`int64 -> BF16 / FP32`) with ZERO CPU round-trips!"""
        from .sgmv_exact_z_triton import decode_exact_z_torch_on_device

        torch = self._torch
        if int(z_i64.numel()) == 0:
            return torch.zeros(z_i64.shape, dtype=target_dtype, device=z_i64.device)
        out_t = decode_exact_z_torch_on_device(z_i64, int(q_bits), target_dtype, use_triton=True)
        if check_finite_sync and not bool(torch.isfinite(out_t).all().item()):
            raise ValueError(
                f"REJECT_ABSTAIN: Exact-Z decoded delta overflowed target dtype {target_dtype} (`VF-0260`)."
            )
        return out_t

    def _apply_maybe_sliced_delta(
        self,
        h_out: Any,
        delta_t: Any,
        row_slice: Optional[Tuple[int, int]],
        *,
        check_finite_sync: bool = True,
        overflow_flag_out: Optional[Any] = None,
    ) -> Any:
        if row_slice is not None and int(delta_t.shape[-1]) == (row_slice[1] - row_slice[0]):
            r0, r1 = row_slice
            h_new = h_out.clone()
            h_new[..., r0:r1] = h_new[..., r0:r1] + delta_t
        else:
            if int(delta_t.shape[-1]) != int(h_out.shape[-1]):
                raise ValueError(
                    f"REJECT_ABSTAIN: exact_z delta width {int(delta_t.shape[-1])} != output width {int(h_out.shape[-1])}."
                )
            h_new = h_out + delta_t
        if check_finite_sync:
            if not bool(self._torch.isfinite(h_new).all().item()):
                raise ValueError(
                    f"REJECT_ABSTAIN: Post-addition exact_z hidden state overflowed target dtype {h_out.dtype} (`VF-0260`)."
                )
        elif overflow_flag_out is not None:
            torch = self._torch
            post_bad = (~torch.isfinite(h_new)).any().to(device=overflow_flag_out.device)
            prev_flag = overflow_flag_out.to(torch.bool).reshape(())
            sticky_tripped = prev_flag | post_bad
            overflow_flag_out.copy_(
                sticky_tripped.to(overflow_flag_out.dtype).reshape(overflow_flag_out.shape)
            )
        return h_new

    def _make_linear_hook(
        self,
        layer_idx: int,
        module_name: str,
        *,
        row_slice: Optional[Tuple[int, int]] = None,
    ) -> Callable[[Any, Any, Any], Any]:
        torch = self._torch
        F = torch.nn.functional

        def _exact_z_linear_hook(_mod: Any, inputs: Any, output: Any) -> Any:
            ctx = self._get_ctx()
            if ctx is None or not isinstance(ctx, dict):
                return output
            mode = ctx.get("composition_mode")
            if mode not in ("exact_z", "exact_z_train"):
                # Prompt-7 Guard #1: strictly yield when context belongs to Track 3 `'gesb_z'` or residual-only
                return output
            if ctx.get("safety_vetoed", False):
                return output
            active_l_star = max(int(ctx.get("l_star", self.config.l_star)), int(self.config.l_star))
            if layer_idx <= active_l_star:
                return output
            if not isinstance(inputs, tuple) or len(inputs) == 0 or not hasattr(inputs[0], "device"):
                return output

            x_in = inputs[0]
            is_tuple = isinstance(output, tuple)
            if is_tuple and len(output) == 0:
                return output
            h_out = output[0] if is_tuple else output
            if not hasattr(h_out, "dtype"):
                return output

            # Differentiable single-skill training hook (active ONLY inside `fit_skill`)
            if mode == "exact_z_train":
                allowed_fit_keys = ctx.get("allowed_fit_keys")
                if allowed_fit_keys is not None and (layer_idx, module_name) not in allowed_fit_keys:
                    return output
                cap_store = ctx.get("capture_activations")
                if isinstance(cap_store, dict) and (layer_idx, module_name) not in cap_store:
                    cap_store[(layer_idx, module_name)] = x_in.detach().to(torch.float64).cpu().numpy()
                train_params = ctx.get("train_params", {})
                pair = train_params.get((layer_idx, module_name))
                if pair is None:
                    return output
                A_p, B_p, sc_val = pair
                delta_tr = F.linear(F.linear(x_in.to(torch.float32), A_p), B_p) * float(sc_val)
                eff_slice = ctx.get("fit_row_slices", {}).get((layer_idx, module_name), row_slice)
                if eff_slice is not None and int(delta_tr.shape[-1]) == (eff_slice[1] - eff_slice[0]):
                    r0, r1 = eff_slice
                    h_new = h_out.clone()
                    h_new[..., r0:r1] = h_new[..., r0:r1] + delta_tr.to(dtype=h_out.dtype)
                else:
                    h_new = h_out + delta_tr.to(dtype=h_out.dtype)
                return (h_new,) + output[1:] if is_tuple else h_new

            # Exact `2^-Q` `torch.int64` Abelian multi-skill composition before single RNE decode
            eval_sc: Optional[ExactQuantized28LayerLoRASidecar] = ctx.get("eval_sidecar")
            if eval_sc is not None:
                if layer_idx <= eval_sc.l_star:
                    return output
                mod = eval_sc.modules.get((layer_idx, module_name))
                if mod is None or not np.any(mod.B_dyadic.q_int8):
                    return output
                if (
                    not bool(torch.isfinite(x_in).all().item())
                    or not bool(torch.isfinite(h_out).all().item())
                ):
                    raise ValueError("REJECT_ABSTAIN: Non-finite tensor in exact_z LoRA linear hook.")
                q_bits = int(ctx.get("quantum_bits", self.config.lora_quantum_bits))
                scale_q = float(1 << q_bits)
                max_safe_f64 = float((1 << 62) - 1)
                A32, B32 = mod.dequantized_factors_fp32()
                A_t = torch.as_tensor(A32, dtype=torch.float32, device=x_in.device)
                B_scaled_t = torch.as_tensor(B32 * np.float32(mod.scaling), dtype=torch.float32, device=x_in.device)
                delta_f32 = F.linear(F.linear(x_in.to(torch.float32), A_t), B_scaled_t)
                scaled_f64 = delta_f32.to(torch.float64) * scale_q
                if int(scaled_f64.numel()) > 0:
                    if not bool(torch.isfinite(scaled_f64).all().item()):
                        raise ValueError("REJECT_ABSTAIN: Non-finite LoRA delta in exact_z linear hook.")
                    if float(scaled_f64.abs().max().item()) > max_safe_f64:
                        raise ValueError("REJECT_ABSTAIN: LoRA delta exceeds safe int64 range in exact_z hook.")
                dz_i64 = torch.round(scaled_f64).to(torch.int64)
                delta_decoded = self._decode_exact_z_torch(dz_i64, q_bits, h_out.dtype)
                eff_slice = ctx.get("fit_row_slices", {}).get((layer_idx, module_name), row_slice)
                h_new = self._apply_maybe_sliced_delta(h_out, delta_decoded, eff_slice)
                return (h_new,) + output[1:] if is_tuple else h_new

            raw_batch_ids = ctx.get("batch_skill_ids")
            raw_selected_ids: Sequence[str] = ctx.get("selected_skill_ids", ())
            raw_batch_veto = ctx.get("batch_safety_vetoed")
            if raw_batch_ids is None and not raw_selected_ids:
                return output

            zero_sync = bool(ctx.get("zero_cpu_sync_hooks", False))
            ovf_flag_t = ctx.get("overflow_flag_tensor")
            eff_sync_check = (not zero_sync) or (ovf_flag_t is None)
            if not eff_sync_check:
                in_bad = ((~torch.isfinite(x_in)).any() | (~torch.isfinite(h_out)).any()).to(
                    device=ovf_flag_t.device
                )
                prev_flag = ovf_flag_t.to(torch.bool).reshape(())
                sticky_tripped = prev_flag | in_bad
                ovf_flag_t.copy_(sticky_tripped.to(ovf_flag_t.dtype).reshape(ovf_flag_t.shape))
            else:
                if (
                    not bool(torch.isfinite(x_in).all().item())
                    or not bool(torch.isfinite(h_out).all().item())
                ):
                    raise ValueError("REJECT_ABSTAIN: Non-finite tensor in exact_z LoRA linear hook.")

            q_bits = int(ctx.get("quantum_bits", self.config.lora_quantum_bits))
            comp_policy = str(ctx.get("composition_policy", "exact_z"))
            prox_cap = ctx.get("proximal_l2_cap")
            skill_conflict_meta = ctx.get("skill_conflict_meta")
            sidecars_override = ctx.get("sidecars_override")
            sc_map = sidecars_override if sidecars_override is not None else self.sidecars

            def _arbitrate_row(row_sids: Sequence[str]) -> Tuple[str, ...]:
                dedup_s = tuple(dict.fromkeys(str(s) for s in row_sids))
                if not dedup_s or comp_policy == "exact_z":
                    return dedup_s
                from .shear_line import ConflictSkillSpec, arbitrate_conflicting_skills

                specs: List[ConflictSkillSpec] = []
                for sid in dedup_s:
                    meta = skill_conflict_meta.get(sid, {}) if isinstance(skill_conflict_meta, dict) else {}
                    sc_obj = sc_map.get(sid)
                    lane_v = str(meta.get("lane", getattr(sc_obj, "lane", "content")))
                    if hasattr(lane_v, "value"):
                        lane_v = str(lane_v.value)
                    scope_v = meta.get("conflict_scope", getattr(sc_obj, "conflict_scope", None))
                    tier_v = int(meta.get("priority_tier", getattr(sc_obj, "priority_tier", 1)))
                    specs.append(
                        ConflictSkillSpec(
                            skill_id=sid,
                            lane=lane_v,
                            conflict_scope=scope_v,
                            priority_tier=tier_v,
                        )
                    )
                surv, _sup = arbitrate_conflicting_skills(specs)
                return surv

            if raw_batch_ids is not None:
                batch_rows = [_arbitrate_row(r) for r in raw_batch_ids]
            else:
                arb_shared = _arbitrate_row(raw_selected_ids)
                if not arb_shared:
                    return output
                b_inferred = len(raw_batch_veto) if raw_batch_veto is not None else int(x_in.shape[0])
                batch_rows = [arb_shared] * b_inferred

            # Per-row safety veto suppression (`B02-F06`): vetoed rows never receive LoRA deltas!
            if raw_batch_veto is not None:
                veto_flags = [bool(v) for v in raw_batch_veto]
                if len(veto_flags) != len(batch_rows):
                    raise ValueError(
                        f"batch_safety_vetoed length {len(veto_flags)} != batch size {len(batch_rows)}."
                    )
                batch_rows = [() if is_v else r for r, is_v in zip(batch_rows, veto_flags)]
                if not any(batch_rows):
                    return output

            # Handle 2D flattened `[B*T, D]` activations (e.g., OPT MLP fc1/fc2, `B02-F09`)!
            x_sgmv = x_in
            unflattened_2d = False
            if (
                x_in.ndim == 2
                and len(batch_rows) > 0
                and int(x_in.shape[0]) != len(batch_rows)
                and int(x_in.shape[0]) % len(batch_rows) == 0
            ):
                b_cnt = len(batch_rows)
                t_cnt = int(x_in.shape[0]) // b_cnt
                x_sgmv = x_in.reshape(b_cnt, t_cnt, int(x_in.shape[-1]))
                unflattened_2d = True

            from .sgmv_exact_z_triton import heterogeneous_sgmv_exact_z

            lru_p4 = getattr(self, "_pinned_lru_cache", None) if sidecars_override is None else None

            def _fetch_mod(sid: str) -> Optional[Tuple[Any, Any, bool]]:
                sc_obj = sc_map.get(sid)
                if sc_obj is None or layer_idx <= sc_obj.l_star:
                    return None
                if sidecars_override is None and (
                    sid in self.cstar.tombstoned_skills
                    or sid in self.cstar.graduated_skills
                    or sid in self.cstar.sticky_refused_skills
                ):
                    return None
                if lru_p4 is not None and sid in lru_p4._host_bank:
                    return lru_p4.get_module_tensors(sid, (layer_idx, module_name), x_in.device)
                return self._get_cached_module_tensors(
                    sid, layer_idx, module_name, x_in.device, sidecars_override=sidecars_override
                )

            eff_prox_cap = float(prox_cap) if (comp_policy == "proximal_shear" and prox_cap is not None) else None
            delta_decoded = heterogeneous_sgmv_exact_z(
                x_sgmv,
                batch_rows,
                _fetch_mod,
                quantum_bits=q_bits,
                target_dtype=h_out.dtype,
                proximal_l2_cap=eff_prox_cap,
                use_triton=True,
                check_overflow_sync=eff_sync_check,
                overflow_flag_out=ovf_flag_t,
            )
            if delta_decoded is None:
                return output
            if unflattened_2d:
                delta_decoded = delta_decoded.reshape(int(x_in.shape[0]), int(delta_decoded.shape[-1]))
            h_new = self._apply_maybe_sliced_delta(
                h_out,
                delta_decoded,
                row_slice,
                check_finite_sync=eff_sync_check,
                overflow_flag_out=ovf_flag_t,
            )
            return (h_new,) + output[1:] if is_tuple else h_new

        return _exact_z_linear_hook

    def install_hooks_into_handles(self, handle_list: List[Any]) -> int:
        """Install forward hooks onto plastic layers `> l_star` into `handle_list`.

        Rejects physical `nn.Linear` object sharing with any frozen layer `<= l_star` (`W10-A69-R2-F01`)
        or un-sliced duplicate alias targeting the same physical linear module (`W07-A44-R2-F27`)!
        """
        layers = self._discover_layers()
        frozen_mod_ids: Set[int] = set()
        for l_idx, layer_mod in enumerate(layers):
            if l_idx <= self.config.l_star:
                for sub_m in layer_mod.modules() if hasattr(layer_mod, "modules") else (layer_mod,):
                    frozen_mod_ids.add(id(sub_m))
        self._fused_qkv_row_slices.clear()
        claimed_targets: Dict[int, List[Tuple[int, str, Optional[Tuple[int, int]]]]] = {}
        plan: List[Tuple[int, str, Any, Optional[Tuple[int, int]]]] = []
        for l_idx, layer_mod in enumerate(layers):
            if l_idx <= self.config.l_star:
                continue
            target_map, slice_map = self._resolve_target_linears_and_slices_in_layer(layer_mod)
            for m_name, lin_mod in target_map.items():
                r_sl = slice_map.get(m_name)
                mid = id(lin_mod)
                if mid in frozen_mod_ids:
                    raise ValueError(
                        f"SHARED_PROJECTION_ALIAS_FORBIDDEN: plastic target ({l_idx}, {m_name!r}) shares "
                        f"the physical module object with a frozen layer <= l_star={self.config.l_star} (`W10-A69-R2-F01`)."
                    )
                prev_claims = claimed_targets.setdefault(mid, [])
                for p_l, p_m, p_sl in prev_claims:
                    if p_sl is None or r_sl is None or p_l != l_idx or not (p_sl[1] <= r_sl[0] or r_sl[1] <= p_sl[0]):
                        raise ValueError(
                            f"SHARED_PROJECTION_ALIAS_FORBIDDEN: plastic targets ({p_l}, {p_m!r}) and "
                            f"({l_idx}, {m_name!r}) alias the same physical linear module (`W07-A44-R2-F27`, `W10-A69-R2-F01`)."
                        )
                prev_claims.append((l_idx, m_name, r_sl))
                plan.append((l_idx, m_name, lin_mod, r_sl))
        count = 0
        for l_idx, m_name, lin_mod, r_sl in plan:
            if r_sl is not None:
                self._fused_qkv_row_slices[(l_idx, m_name)] = r_sl
            handle_list.append(
                lin_mod.register_forward_hook(self._make_linear_hook(l_idx, m_name, row_slice=r_sl))
            )
            count += 1
        return count

    def attach_hooks(self) -> int:
        """Attach unified `'exact_z'` forward hooks (clearing any `'gesb_z'` hooks on `hf_backend`)."""
        if self.hf_backend is not None:
            return self.hf_backend.attach_exact_quantized_lora_manager(self)
        self.detach_hooks()
        return self.install_hooks_into_handles(self._standalone_handles)

    def detach_hooks(self) -> None:
        # Only detach backend hooks if THIS manager owns the active `'exact_z'` attachment (`W07-A44-R2-F02`)!
        if self.hf_backend is not None:
            owns_fn = getattr(self.hf_backend, "_owns_attached_hooks", None)
            if callable(owns_fn):
                if owns_fn("exact_z", self):
                    self.hf_backend.clear_deep_hooks()
            elif self.hf_backend._attached_hook_mode == "exact_z":
                self.hf_backend.clear_deep_hooks()
        for h in self._standalone_handles:
            h.remove()
        self._standalone_handles.clear()

    def enroll_sidecar(
        self,
        sidecar: ExactQuantized28LayerLoRASidecar,
        *,
        invalidate_sessions: bool = True,
        check_cstar: bool = True,
        role_key: Optional[str] = None,
        is_safety: bool = False,
    ) -> bool:
        # Validate receiver geometry, trunk freeze, quantum grid, and parent p4 cap BEFORE C* admission (`VF-0263`)!
        if not isinstance(sidecar, ExactQuantized28LayerLoRASidecar):
            raise TypeError("enroll_sidecar requires ExactQuantized28LayerLoRASidecar.")
        if int(sidecar.num_layers) != int(self.num_layers):
            raise ValueError(
                f"Sidecar num_layers ({sidecar.num_layers}) != manager num_layers ({self.num_layers}) (`VF-0263`)."
            )
        if int(sidecar.l_star) < int(self.config.l_star):
            raise ValueError(
                f"Sidecar l_star ({sidecar.l_star}) violates receiver trunk freeze ({self.config.l_star}) (`VF-0263`)."
            )
        if int(sidecar.quantum_bits) != int(self.config.lora_quantum_bits):
            raise ValueError(
                f"Sidecar quantum_bits ({sidecar.quantum_bits}) != receiver ({self.config.lora_quantum_bits}) (`VF-0263`)."
            )
        parent_cap = float(self.config.max_p4_spectral_norm)
        layers = self._discover_layers()
        if sidecar.modules and layers:
            for (l_idx, m_name), mod in sidecar.modules.items():
                if l_idx <= int(self.config.l_star) or l_idx >= len(layers):
                    raise ValueError(f"Sidecar module layer {l_idx} invalid for receiver (`VF-0263`).")
                t_map, s_map = self._resolve_target_linears_and_slices_in_layer(layers[l_idx])
                lin_mod = t_map.get(m_name)
                if lin_mod is None:
                    raise ValueError(
                        f"Sidecar module ({l_idx}, {m_name!r}) does not match any receiver target (`VF-0263`)."
                    )
                in_f, out_f = self._linear_in_out_features(lin_mod)
                r_sl = s_map.get(m_name)
                exp_out_f = (r_sl[1] - r_sl[0]) if r_sl is not None else out_f
                a_shape = tuple(mod.A_dyadic.q_int8.shape)
                b_shape = tuple(mod.B_dyadic.q_int8.shape)
                if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[1] != in_f or b_shape[0] != exp_out_f:
                    raise ValueError(
                        f"Sidecar module ({l_idx}, {m_name!r}) shapes A={a_shape}, B={b_shape} "
                        f"incompatible with receiver (in={in_f}, out={exp_out_f}) (`VF-0263`)."
                    )
                A_f64, B_f64 = mod.dequantized_factors_fp32()
                sigma_chk = compute_lora_spectral_norm_qr(B_f64, A_f64, float(mod.scaling))
                if not math.isfinite(sigma_chk) or sigma_chk > parent_cap + 1e-6:
                    raise ValueError(
                        f"Sidecar module ({l_idx}, {m_name!r}) spectral norm {sigma_chk:.6f} "
                        f"exceeds receiver parent cap {parent_cap:.6f} (`VF-0263`)."
                    )

        if check_cstar:
            admitted, _ = self.cstar.enroll(sidecar.skill_id, role_key=role_key)
            if not admitted:
                return False
        else:
            allowed, _ = self.cstar.check_sticky_guard(sidecar.skill_id, role_key=role_key)
            if not allowed:
                return False
        # Update sidecars, state epoch, and invalidate stale caches atomically under `_cache_lock`
        with self._cache_lock:
            self.sidecars[sidecar.skill_id] = sidecar
            self._state_epoch += 1
            self._cache_generation += 1
            self._skill_cache_lru.pop(sidecar.skill_id, None)
            stale_keys = [k for k in self._device_tensor_cache if k[0] == sidecar.skill_id]
            for k in stale_keys:
                self._device_tensor_cache.pop(k, None)
            d_cache = getattr(self, "_sidecar_digest_cache", None)
            if d_cache is not None:
                for dk in [k for k in list(d_cache.keys()) if k[0] == sidecar.skill_id]:
                    d_cache.pop(dk, None)
            lru_p4 = getattr(self, "_pinned_lru_cache", None)
            if lru_p4 is not None:
                lru_p4.remove_skill(sidecar.skill_id)
            from .sgmv_exact_z_triton import clear_sgmv_packed_cache

            clear_sgmv_packed_cache()
        if invalidate_sessions:
            self.clear_sessions()
        elif self.sessions and (self._session_route_fns or self._default_route_fn is not None):
            # Selective reconciliation when keeping sessions alive (`CRUCIBLE-04` 3E-1, `VF-0256`):
            # replays affected sessions (and all Kleisli/emitted turns when enrolling a new safety policy)!
            self.last_reconcile_stats = self.reconcile_sessions_on_unlearn(
                sidecar.skill_id,
                route_fn=None,
                is_enrollment=True,
                is_new_safety=bool(is_safety),
            )
        return True

    def hot_excise(
        self,
        skill_id: str,
        *,
        route_fn: Optional[Callable[[str], MultiLaneGateDecision]] = None,
        reconcile_sessions: bool = True,
        update_cstar: bool = True,
    ) -> bool:
        if update_cstar:
            self.cstar.excise(skill_id)
        with self._cache_lock:
            removed = self.sidecars.pop(skill_id, None)
            # Always bump `_state_epoch` on any excision (including SAFETY-only skills with no LoRA sidecar!)
            if removed is not None or update_cstar:
                self._state_epoch += 1
            self._cache_generation += 1
            self._skill_cache_lru.pop(skill_id, None)
            stale_keys = [k for k in self._device_tensor_cache if k[0] == skill_id]
            for k in stale_keys:
                self._device_tensor_cache.pop(k, None)
            d_cache = getattr(self, "_sidecar_digest_cache", None)
            if d_cache is not None:
                for dk in [k for k in list(d_cache.keys()) if k[0] == skill_id]:
                    d_cache.pop(dk, None)
            lru_p4 = getattr(self, "_pinned_lru_cache", None)
            if lru_p4 is not None:
                lru_p4.remove_skill(skill_id)
            from .sgmv_exact_z_triton import clear_sgmv_packed_cache

            clear_sgmv_packed_cache()
        if reconcile_sessions and self.sessions:
            has_any_router = (
                route_fn is not None
                or bool(self._session_route_fns)
                or self._default_route_fn is not None
            )
            if has_any_router:
                self.last_reconcile_stats = self.reconcile_sessions_on_unlearn(
                    skill_id, route_fn=route_fn
                )
            else:
                # Fail-closed truncation if no route_fn is registered anywhere, keeping turn specs aligned!
                replayed = 0
                for sid_sess, cache in list(self.sessions.items()):
                    seg_idx = cache.earliest_contaminated_segment(skill_id)
                    if seg_idx is not None:
                        t0 = int(cache.segments[seg_idx].start_pos)
                        fork_idx = seg_idx if cache.can_reuse_prefix_at(t0) else 0
                        self.sessions[sid_sess] = cache.fork_at_segment(fork_idx)
                        specs = self._session_turn_specs.get(sid_sess, [])
                        trimmed_specs: List[Dict[str, Any]] = []
                        for ts in specs:
                            if ts["seg_end_idx"] <= fork_idx:
                                trimmed_specs.append(ts)
                            elif ts["seg_start_idx"] < fork_idx < ts["seg_end_idx"]:
                                clamped = dict(ts)
                                clamped["seg_end_idx"] = fork_idx
                                trimmed_specs.append(clamped)
                        self._session_turn_specs[sid_sess] = trimmed_specs
                        replayed += 1
                self.last_reconcile_stats = {
                    "sessions_untouched": len(self.sessions) - replayed,
                    "sessions_replayed": replayed,
                    "prefix_tokens_reused": sum(c.seq_len for c in self.sessions.values()),
                    "suffix_tokens_recomputed": 0,
                }
        return removed is not None

    def fit_skill(
        self,
        skill_id: str,
        train_pairs: Sequence[Tuple[str, str]],
        val_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        class_w_prompts: Sequence[str] = DEFAULT_CLASS_W_PROMPTS[:8],
        *,
        config: Optional[GenerativeLoRAConfig] = None,
    ) -> ExactQuantized28LayerLoRASidecar:
        """Pure-adapter PyTorch generative LoRA trainer with Top-32 Sparse Teacher-KL,
        Class-W KL fluency anchor, own-activation SVD initialization (`DelSHA == 0`),
        per-step hard `p4` QR-SVD spectral projection, and post-quantization `p4` certification.
        """
        torch = self._torch
        F = torch.nn.functional
        cfg = config or self.config
        if self.tokenizer is None:
            raise ValueError("HuggingFaceGatedLoRAManager.fit_skill requires a tokenizer.")

        # Enforce trunk-freeze monotonicity: never weaken self.config.l_star in fit_skill!
        if int(cfg.l_star) < int(self.config.l_star):
            raise ValueError(
                f"Trunk-freeze monotonicity violation: cannot weaken l_star from "
                f"{self.config.l_star} to {cfg.l_star} in fit_skill."
            )
        prev_config = self.config
        reattached_for_fit = False

        va_list = list(val_pairs) if val_pairs is not None else list(train_pairs)
        if not train_pairs:
            raise ValueError("HuggingFaceGatedLoRAManager.fit_skill requires non-empty train_pairs.")
        if not va_list:
            raise ValueError("HuggingFaceGatedLoRAManager.fit_skill requires non-empty val_pairs.")
        l_star = max(-1, int(cfg.l_star))
        rank = int(cfg.rank)
        alpha = float(cfg.alpha)
        scaling = alpha / float(rank)
        top_k = max(2, int(cfg.top_k_teacher_kl))

        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        def _encode_pair_list(pairs: Sequence[Tuple[str, str]]) -> List[Tuple[Any, int]]:
            out_items: List[Tuple[Any, int]] = []
            for prm, tgt in pairs:
                p_ids = list(self.tokenizer.encode(str(prm), add_special_tokens=False))
                y_ids = list(self.tokenizer.encode(str(tgt), add_special_tokens=False))
                if not p_ids:
                    p_ids = [0]
                if not y_ids:
                    y_ids = [0]
                t_full = torch.tensor([p_ids + y_ids], dtype=torch.long, device=self.device)
                out_items.append((t_full, len(p_ids)))
            return out_items

        tr_seqs = _encode_pair_list(train_pairs)
        va_seqs = _encode_pair_list(va_list)
        cw_seqs = [
            torch.tensor(
                [list(self.tokenizer.encode(str(p), add_special_tokens=False)) or [0]],
                dtype=torch.long,
                device=self.device,
            )
            for p in list(class_w_prompts)[:4]
        ]

        # Step 1: Precompute untouched frozen-BASE Top-K Teacher-KL distributions & own-skill SVD inputs!
        backend_lock = getattr(self.hf_backend, "_hook_lock", None) if self.hf_backend is not None else None
        if backend_lock is not None:
            backend_lock.acquire()
        prev_ctx = self._get_ctx()
        self._set_ctx(None)
        tr_teacher: List[Tuple[Any, Any, Any]] = []
        cw_teacher: List[Tuple[Any, Any, Any]] = []
        act_accum: Dict[Tuple[int, str], List[np.ndarray]] = {}
        temp_attached_standalone = False
        temp_swapped_backend = False
        prev_backend_mode: Optional[str] = None
        prev_backend_owner: Optional[Any] = None
        try:
            # Ensure THIS manager has active `exact_z` hooks covering `cfg.target_modules` before training (`B02-F16`),
            # restoring prior standalone or backend hook state cleanly on exit!
            needs_module_expand = bool(set(cfg.target_modules) - set(self.config.target_modules))
            if self.hf_backend is not None:
                cur_sig = tuple(sorted(str(m) for m in self.config.target_modules)) + (
                    f"lstar:{int(self.config.l_star)}",
                )
                owns_now = self.hf_backend._owns_attached_hooks("exact_z", self, cur_sig)
                if needs_module_expand:
                    from dataclasses import replace as _dc_replace

                    merged_mods = tuple(dict.fromkeys((*self.config.target_modules, *cfg.target_modules)))
                    self.config = _dc_replace(self.config, target_modules=merged_mods)
                if not owns_now:
                    prev_backend_mode = self.hf_backend._attached_hook_mode
                    prev_backend_owner = getattr(self.hf_backend, "_attached_owner_obj", None)
                    self.attach_hooks()
                    temp_swapped_backend = True
                elif needs_module_expand:
                    self.attach_hooks()
                    reattached_for_fit = True
            else:
                was_standalone_attached = bool(self._standalone_handles)
                if needs_module_expand:
                    from dataclasses import replace as _dc_replace

                    merged_mods = tuple(dict.fromkeys((*self.config.target_modules, *cfg.target_modules)))
                    self.config = _dc_replace(self.config, target_modules=merged_mods)
                if not was_standalone_attached:
                    self.attach_hooks()
                    temp_attached_standalone = True
                elif needs_module_expand:
                    self.attach_hooks()
                    reattached_for_fit = True
            # Step 1b: Resolve fit targets STRICTLY for `cfg.target_modules` (`VF-0265`)!
            layers = self._discover_layers()
            fit_target_maps: Dict[int, Dict[str, Any]] = {}
            fit_row_slices: Dict[Tuple[int, str], Tuple[int, int]] = {}
            allowed_fit_keys: Set[Tuple[int, str]] = set()
            for l_idx in range(l_star + 1, len(layers)):
                t_map_f, s_map_f = self._resolve_target_linears_and_slices_in_layer(
                    layers[l_idx], target_modules=cfg.target_modules
                )
                fit_target_maps[l_idx] = t_map_f
                for m_name in t_map_f:
                    allowed_fit_keys.add((l_idx, m_name))
                    if m_name in s_map_f:
                        fit_row_slices[(l_idx, m_name)] = s_map_f[m_name]

            with torch.no_grad():
                for full_ids, r_start in tr_seqs:
                    cap_dict: Dict[Tuple[int, str], np.ndarray] = {}
                    self._set_ctx(
                        {
                            "composition_mode": "exact_z_train",
                            "l_star": l_star,
                            "allowed_fit_keys": allowed_fit_keys,
                            "fit_row_slices": fit_row_slices,
                            "capture_activations": cap_dict,
                            "train_params": {},
                        }
                    )
                    out0 = self.model(input_ids=full_ids, use_cache=False)
                    self._set_ctx(None)
                    z0 = out0.logits[:, r_start - 1 : full_ids.shape[1] - 1, :].to(torch.float32)
                    p0 = F.softmax(z0, dim=-1)
                    k_eff = min(top_k, int(p0.shape[-1]))
                    top_p, top_i = torch.topk(p0, k=k_eff, dim=-1)
                    rem_p = (1.0 - top_p.sum(dim=-1, keepdim=True)).clamp(min=0.0)
                    tr_teacher.append((top_i.detach(), top_p.detach(), rem_p.detach()))
                    for key_lm, arr in cap_dict.items():
                        s0 = max(0, r_start - 1)
                        s1 = max(1, full_ids.shape[1] - 1)
                        if arr.ndim == 3:
                            resp_slice = arr[0, s0:s1, :]
                        elif arr.ndim == 2:
                            # OPT flattens [B, T, D] -> [B*T, D] before MLP fc1/fc2 projections!
                            resp_slice = arr[s0:s1, :]
                        else:
                            continue
                        act_accum.setdefault(key_lm, []).append(resp_slice)

                for cw_ids in cw_seqs:
                    out_cw = self.model(input_ids=cw_ids, use_cache=False)
                    z_cw = out_cw.logits.to(torch.float32)
                    p_cw = F.softmax(z_cw, dim=-1)
                    k_eff = min(top_k, int(p_cw.shape[-1]))
                    top_p, top_i = torch.topk(p_cw, k=k_eff, dim=-1)
                    rem_p = (1.0 - top_p.sum(dim=-1, keepdim=True)).clamp(min=0.0)
                    cw_teacher.append((top_i.detach(), top_p.detach(), rem_p.detach()))

            # Step 2: Initialize trainable `(A, B)` ONLY for `fit_target_maps` (`VF-0265`, `VF-0259`)
            train_params: Dict[Tuple[int, str], Tuple[Any, Any, float]] = {}
            init_anchors: Dict[Tuple[int, str], Any] = {}
            opt_tensors: List[Any] = []
            for l_idx in range(l_star + 1, len(layers)):
                t_map = fit_target_maps.get(l_idx, {})
                for m_name, lin_mod in t_map.items():
                    in_f, out_f = self._linear_in_out_features(lin_mod)
                    r_sl = fit_row_slices.get((l_idx, m_name))
                    eff_out_f = (r_sl[1] - r_sl[0]) if r_sl is not None else out_f
                    acts_list = act_accum.get((l_idx, m_name), [])
                    if acts_list:
                        X_cat = np.concatenate(acts_list, axis=0)
                        A_init_np = _deterministic_sign_canonical_svd_top_r(X_cat, rank)
                    else:
                        A_init_np = _deterministic_sign_canonical_svd_top_r(np.zeros((0, in_f)), rank)
                    A_p = torch.nn.Parameter(
                        torch.tensor(A_init_np, dtype=torch.float32, device=self.device)
                    )
                    B_p = torch.nn.Parameter(
                        torch.zeros((eff_out_f, rank), dtype=torch.float32, device=self.device)
                    )
                    train_params[(l_idx, m_name)] = (A_p, B_p, scaling)
                    init_anchors[(l_idx, m_name)] = A_p.detach().clone()
                    opt_tensors.extend([A_p, B_p])

            def _sparse_topk_kl(logits_slice: Any, teacher_tuple: Tuple[Any, Any, Any]) -> Any:
                top_i, top_p, rem_p = teacher_tuple
                log_q = F.log_softmax(logits_slice.to(torch.float32), dim=-1)
                log_q_top = torch.gather(log_q, dim=-1, index=top_i)
                q_top = log_q_top.exp()
                q_rem = (1.0 - q_top.sum(dim=-1, keepdim=True)).clamp(min=1e-12)
                kl_top = (top_p * ((top_p.clamp(min=1e-12)).log() - log_q_top)).sum(dim=-1)
                kl_rem = (rem_p * ((rem_p.clamp(min=1e-12)).log() - q_rem.log())).squeeze(-1)
                return (kl_top + kl_rem).mean()

            if opt_tensors:
                with torch.enable_grad():
                    optimizer = torch.optim.AdamW(opt_tensors, lr=float(cfg.lr), weight_decay=0.0)
                    for _step in range(int(cfg.max_iter)):
                        optimizer.zero_grad()
                        self._set_ctx(
                            {
                                "composition_mode": "exact_z_train",
                                "l_star": l_star,
                                "allowed_fit_keys": allowed_fit_keys,
                                "fit_row_slices": fit_row_slices,
                                "train_params": train_params,
                            }
                        )
                        nll_acc = torch.zeros((), dtype=torch.float32, device=self.device)
                        kl_tr_acc = torch.zeros((), dtype=torch.float32, device=self.device)
                        for (full_ids, r_start), t_tup in zip(tr_seqs, tr_teacher):
                            out_s = self.model(input_ids=full_ids, use_cache=False)
                            pred_z = out_s.logits[:, r_start - 1 : full_ids.shape[1] - 1, :].to(torch.float32)
                            targets = full_ids[:, r_start:]
                            nll_acc = nll_acc + F.cross_entropy(
                                pred_z.reshape(-1, pred_z.shape[-1]),
                                targets.reshape(-1),
                                reduction="mean",
                            )
                            kl_tr_acc = kl_tr_acc + _sparse_topk_kl(pred_z, t_tup)
                        n_tr = float(max(len(tr_seqs), 1))
                        loss = (nll_acc / n_tr) + float(cfg.kl_on_route_weight) * (kl_tr_acc / n_tr)

                        if cfg.kl_class_w_weight > 0.0 and cw_seqs:
                            kl_cw_acc = torch.zeros((), dtype=torch.float32, device=self.device)
                            for cw_ids, cw_tup in zip(cw_seqs, cw_teacher):
                                out_c = self.model(input_ids=cw_ids, use_cache=False)
                                kl_cw_acc = kl_cw_acc + _sparse_topk_kl(out_c.logits, cw_tup)
                            loss = loss + float(cfg.kl_class_w_weight) * (kl_cw_acc / float(len(cw_seqs)))

                        if cfg.l2_weight > 0.0:
                            reg = torch.zeros((), dtype=torch.float32, device=self.device)
                            for k_lm, (A_p, B_p, _) in train_params.items():
                                diff_a = A_p - init_anchors[k_lm]
                                reg = reg + (diff_a * diff_a).sum() + (B_p * B_p).sum()
                            loss = loss + 0.5 * float(cfg.l2_weight) * reg

                        loss.backward()
                        optimizer.step()

                        # HARD `p4` QR-SVD SPECTRAL NORM PROJECTION AT EVERY SINGLE STEP!
                        with torch.no_grad():
                            for _k_lm, (A_p, B_p, sc_val) in train_params.items():
                                B_np = B_p.detach().to(torch.float64).cpu().numpy()
                                A_np = A_p.detach().to(torch.float64).cpu().numpy()
                                B_cap, A_cap, _, was_capped = enforce_hard_p4_spectral_cap(
                                    B_np, A_np, sc_val, cfg.max_p4_spectral_norm
                                )
                                if was_capped:
                                    B_p.copy_(torch.as_tensor(B_cap, dtype=torch.float32, device=self.device))
                                    A_p.copy_(torch.as_tensor(A_cap, dtype=torch.float32, device=self.device))

            # Step 3: Post-quantization `p4` certification + served validation NLL / Class-W KL check
            compiled_mods: Dict[Tuple[int, str], ExactQuantizedLoRAModule] = {}
            for (l_idx, m_name), (A_p, B_p, _) in train_params.items():
                compiled_mods[(l_idx, m_name)] = compile_p4_certified_quantized_lora_module(
                    layer_idx=l_idx,
                    module_name=m_name,
                    lora_A=A_p.detach().to(torch.float64).cpu().numpy(),
                    lora_B=B_p.detach().to(torch.float64).cpu().numpy(),
                    alpha=alpha,
                    max_spectral_norm=cfg.max_p4_spectral_norm,
                    group_size=cfg.quant_group_size,
                )

            def _eval_quantized_candidate(
                mods_eval: Dict[Tuple[int, str], ExactQuantizedLoRAModule],
            ) -> Tuple[float, float]:
                if mods_eval:
                    tmp_sc = ExactQuantized28LayerLoRASidecar(
                        skill_id=skill_id,
                        num_layers=self.num_layers,
                        l_star=l_star,
                        quantum_bits=cfg.lora_quantum_bits,
                        selected_tag="EVAL",
                        val_seq_nll_nats=0.0,
                        base_val_seq_nll_nats=0.0,
                        class_w_kl_drift_nats=0.0,
                        modules=mods_eval,
                    )
                    self._set_ctx(
                        {
                            "__exact_z_hook_ctx__": True,
                            "composition_mode": "exact_z",
                            "l_star": l_star,
                            "eval_sidecar": tmp_sc,
                            "fit_row_slices": fit_row_slices,
                            "quantum_bits": cfg.lora_quantum_bits,
                            "safety_vetoed": False,
                        }
                    )
                else:
                    self._set_ctx(None)

                try:
                    with torch.no_grad():
                        nll_sum = 0.0
                        tok_sum = 0
                        for full_ids, r_start in va_seqs:
                            out_v = self.model(input_ids=full_ids, use_cache=False)
                            pz = out_v.logits[:, r_start - 1 : full_ids.shape[1] - 1, :].to(torch.float32)
                            if not bool(torch.isfinite(pz).all().item()):
                                return float("nan"), float("nan")
                            tg = full_ids[:, r_start:]
                            nll_sum += float(
                                F.cross_entropy(
                                    pz.reshape(-1, pz.shape[-1]),
                                    tg.reshape(-1),
                                    reduction="sum",
                                ).item()
                            )
                            tok_sum += int(tg.numel())
                        cw_kl_sum = 0.0
                        for cw_ids, cw_tup in zip(cw_seqs, cw_teacher):
                            out_c = self.model(input_ids=cw_ids, use_cache=False)
                            if not bool(torch.isfinite(out_c.logits).all().item()):
                                return float("nan"), float("nan")
                            cw_kl_sum += float(_sparse_topk_kl(out_c.logits, cw_tup).item())
                    return (
                        nll_sum / float(max(tok_sum, 1)),
                        cw_kl_sum / float(max(len(cw_seqs), 1)),
                    )
                finally:
                    self._set_ctx(None)

            base_val_nll, _ = _eval_quantized_candidate({})
            cand_val_nll, cand_cw_kl = _eval_quantized_candidate(compiled_mods)
            # Positive finite conjunction (`VF-0266`): NaN/Inf logits/NLL/KL NEVER admit an adapter!
            admit_hf_cand = (
                bool(compiled_mods)
                and math.isfinite(base_val_nll)
                and math.isfinite(cand_val_nll)
                and math.isfinite(cand_cw_kl)
                and math.isfinite(cfg.val_nll_margin_nats)
                and math.isfinite(cfg.max_class_w_kl_drift_nats)
                and cand_val_nll < base_val_nll - cfg.val_nll_margin_nats
                and cand_cw_kl <= cfg.max_class_w_kl_drift_nats
            )
            if not admit_hf_cand:
                safe_base_hf = base_val_nll if math.isfinite(base_val_nll) else 0.0
                zero_mods: Dict[Tuple[int, str], ExactQuantizedLoRAModule] = {}
                for (l_idx, m_name), mod in compiled_mods.items():
                    zero_mods[(l_idx, m_name)] = compile_p4_certified_quantized_lora_module(
                        layer_idx=l_idx,
                        module_name=m_name,
                        lora_A=mod.A_dyadic.dequantize_fp64(),
                        lora_B=np.zeros_like(mod.B_dyadic.dequantize_fp64()),
                        alpha=alpha,
                        max_spectral_norm=cfg.max_p4_spectral_norm,
                        group_size=cfg.quant_group_size,
                    )
                return ExactQuantized28LayerLoRASidecar(
                    skill_id=skill_id,
                    num_layers=self.num_layers,
                    l_star=l_star,
                    quantum_bits=cfg.lora_quantum_bits,
                    selected_tag="BASE(0)",
                    val_seq_nll_nats=safe_base_hf,
                    base_val_seq_nll_nats=safe_base_hf,
                    class_w_kl_drift_nats=0.0,
                    modules=zero_mods,
                )

            return ExactQuantized28LayerLoRASidecar(
                skill_id=skill_id,
                num_layers=self.num_layers,
                l_star=l_star,
                quantum_bits=cfg.lora_quantum_bits,
                selected_tag=f"OURS_G_TORCH_KL({cfg.kl_on_route_weight:g},{cfg.kl_class_w_weight:g})",
                val_seq_nll_nats=cand_val_nll,
                base_val_seq_nll_nats=base_val_nll,
                class_w_kl_drift_nats=cand_cw_kl,
                modules=compiled_mods,
            )
        except Exception:
            if reattached_for_fit:
                self.config = prev_config
                self.attach_hooks()
            elif temp_attached_standalone or temp_swapped_backend:
                self.config = prev_config
            raise
        finally:
            self._set_ctx(prev_ctx)
            if temp_attached_standalone:
                self.detach_hooks()
            elif temp_swapped_backend and self.hf_backend is not None:
                if prev_backend_mode == "gesb_z" and prev_backend_owner is not None:
                    self.hf_backend.attach_deep_compositional_bank(prev_backend_owner)
                elif prev_backend_mode == "exact_z" and prev_backend_owner is not None:
                    self.hf_backend.attach_exact_quantized_lora_manager(prev_backend_owner)
                else:
                    self.hf_backend.clear_deep_hooks()
            if backend_lock is not None:
                backend_lock.release()

    def _extract_hf_past_with_meta(
        self, past_key_values: Any
    ) -> Tuple[List[Optional[Tuple[np.ndarray, np.ndarray]]], Tuple[int, ...], Optional[int], Tuple[int, ...]]:
        """Extract NumPy KV layers preserving `None` hybrid-SSM placeholders, sliding-window layer indices,
        window size `W`, and per-layer cumulative seen token counts (`CRUCIBLE-04` 3C & 3D).
        """
        torch = self._torch
        if past_key_values is None:
            return [], (), None, ()
        cfg_obj = getattr(self.model, "config", None)
        sw_cfg = getattr(cfg_obj, "sliding_window", None)
        sw_size: Optional[int] = (
            int(sw_cfg)
            if (sw_cfg is not None and not isinstance(sw_cfg, bool) and int(sw_cfg) > 0)
            else None
        )
        out_layers: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
        sw_indices: List[int] = []
        seen_counts: List[int] = []

        if hasattr(past_key_values, "layers"):
            for i_l, lyr in enumerate(past_key_values.layers):
                k = getattr(lyr, "keys", None)
                v = getattr(lyr, "values", None)
                is_sw = bool(getattr(lyr, "is_sliding", False)) or ("sliding" in type(lyr).__name__.lower())
                if is_sw:
                    sw_indices.append(i_l)
                    sw_lyr = getattr(lyr, "sliding_window", None)
                    if sw_lyr is not None and int(sw_lyr) > 0:
                        sw_size = int(sw_lyr)
                if k is not None and v is not None:
                    k_np = k.detach().to(torch.float32).cpu().numpy()
                    v_np = v.detach().to(torch.float32).cpu().numpy()
                    out_layers.append((k_np, v_np))
                    cum = getattr(lyr, "cumulative_length", None)
                    if cum is not None:
                        seen_counts.append(int(cum))
                    elif hasattr(past_key_values, "get_seq_length"):
                        try:
                            seen_counts.append(int(past_key_values.get_seq_length(i_l)))
                        except Exception:
                            seen_counts.append(int(k_np.shape[2]))
                    else:
                        seen_counts.append(int(k_np.shape[2]))
                else:
                    # Preserve `None` placeholder so hybrid Mamba/SSM layers NEVER shift subsequent layer indices!
                    out_layers.append(None)
                    seen_counts.append(0)
            return out_layers, tuple(sw_indices), (sw_size if sw_indices else None), tuple(seen_counts)

        if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
                if k is not None and v is not None:
                    k_np = k.detach().to(torch.float32).cpu().numpy()
                    v_np = v.detach().to(torch.float32).cpu().numpy()
                    out_layers.append((k_np, v_np))
                    seen_counts.append(int(k_np.shape[2]))
                else:
                    out_layers.append(None)
                    seen_counts.append(0)
            return out_layers, (), None, tuple(seen_counts)

        for kv in past_key_values:
            if kv is not None and kv[0] is not None and kv[1] is not None:
                k_np = kv[0].detach().to(torch.float32).cpu().numpy()
                v_np = kv[1].detach().to(torch.float32).cpu().numpy()
                out_layers.append((k_np, v_np))
                seen_counts.append(int(k_np.shape[2]))
            else:
                out_layers.append(None)
                seen_counts.append(0)
        return out_layers, (), None, tuple(seen_counts)

    def _hf_past_to_numpy_layers(
        self, past_key_values: Any
    ) -> List[Optional[Tuple[np.ndarray, np.ndarray]]]:
        layers, _, _, _ = self._extract_hf_past_with_meta(past_key_values)
        return layers

    def _resolve_kv_tensor_dtype(self) -> Any:
        """Pick floating-point KV cache dtype from decoder layers FIRST (not `embed_tokens`, which
        may stay FP32 in mixed-precision BF16/FP16 models — fixes `CRUCIBLE-04` Attack 3D-3!).
        """
        torch = self._torch
        for lyr in self._discover_layers():
            for p in lyr.parameters():
                if hasattr(p, "is_floating_point") and p.is_floating_point():
                    return p.dtype
        for p in self.model.parameters():
            if hasattr(p, "is_floating_point") and p.is_floating_point():
                return p.dtype
        return torch.float32

    def _numpy_layers_to_hf_past(
        self,
        layers: Sequence[Optional[Tuple[np.ndarray, np.ndarray]]],
        *,
        per_layer_seen_tokens: Optional[Sequence[int]] = None,
    ) -> Any:
        torch = self._torch
        if not layers:
            return None
        non_empty_lens = [int(kv[0].shape[2]) for kv in layers if kv is not None and kv[0].ndim == 4]
        if not non_empty_lens or max(non_empty_lens) == 0:
            return None
        max_full_len = max(non_empty_lens)
        p_dtype = self._resolve_kv_tensor_dtype()
        legacy_tuples: List[Optional[Tuple[Any, Any]]] = [
            None
            if kv is None
            else (
                torch.tensor(kv[0], dtype=p_dtype, device=self.device),
                torch.tensor(kv[1], dtype=p_dtype, device=self.device),
            )
            for kv in layers
        ]
        try:
            from transformers.cache_utils import DynamicCache  # type: ignore

            cfg_obj = getattr(self.model, "config", None)
            if cfg_obj is not None:
                try:
                    dc = DynamicCache(config=cfg_obj)
                except TypeError:
                    dc = DynamicCache()
            elif hasattr(DynamicCache, "from_legacy_cache") and all(kv is not None for kv in legacy_tuples):
                return DynamicCache.from_legacy_cache(tuple(legacy_tuples))
            else:
                dc = DynamicCache()
            for l_idx, kv_t in enumerate(legacy_tuples):
                if kv_t is None:
                    continue
                k_t, v_t = kv_t
                dc.update(k_t, v_t, l_idx)
                # Restore exact `cumulative_length` & exact ring-buffer tensors for sliding-window layers
                # (prevents `Gemma2ForCausalLM` `DynamicSlidingWindowLayer` sequence-length corruption!)
                if hasattr(dc, "layers") and l_idx < len(dc.layers):
                    d_lyr = dc.layers[l_idx]
                    if hasattr(d_lyr, "cumulative_length"):
                        target_seen = (
                            int(per_layer_seen_tokens[l_idx])
                            if (per_layer_seen_tokens is not None and l_idx < len(per_layer_seen_tokens))
                            else max_full_len
                        )
                        if target_seen >= int(k_t.shape[2]):
                            d_lyr.keys = k_t
                            d_lyr.values = v_t
                            d_lyr.cumulative_length = target_seen
            return dc
        except Exception:
            return tuple(legacy_tuples)

    def _filter_decision_against_cstar(self, dec: MultiLaneGateDecision) -> MultiLaneGateDecision:
        """Strip any tombstoned/graduated/refused `self.cstar` skill from a `MultiLaneGateDecision`
        so a stale caller `route_fn` can NEVER leak or re-activate an excised skill (`CRUCIBLE-04` 1E-1)!
        """
        with self.cstar._lock:
            dead = (
                self.cstar.tombstoned_skills
                | self.cstar.graduated_skills
                | self.cstar.sticky_refused_skills
                | self.cstar.refused_history
            )
            term_s = self.cstar.tombstoned_skills | self.cstar.graduated_skills
            dead_r = set(self.cstar.tombstoned_roles) | {
                rk for rk, claims in self.cstar.role_claims.items() if claims and (claims & term_s)
            }
            for sid_k, rk_k in self.cstar.skill_roles.items():
                if rk_k in dead_r:
                    dead = dead | {sid_k}
        if not dead:
            return dec
        veto_live = tuple(s for s in dec.vetoing_skills if s not in dead)
        ns_live = tuple(s for s in dec.active_non_safety if s not in dead)
        ac_live = tuple(s for s in dec.active_content if s not in dead)
        af_live = tuple(s for s in dec.active_format if s not in dead)
        abl_live = {
            ln: tuple(s for s in sids if s not in dead)
            for ln, sids in dec.active_by_lane.items()
        }
        scores_live = {s: v for s, v in dec.scores.items() if s not in dead}
        vetoed_live = len(veto_live) > 0
        if vetoed_live:
            return MultiLaneGateDecision(
                safety_vetoed=True,
                vetoing_skills=veto_live,
                active_content=(),
                active_format=(),
                primary_skill=None,
                scores=scores_live,
                active_by_lane=abl_live,
                active_non_safety=(),
            )
        return MultiLaneGateDecision(
            safety_vetoed=False,
            vetoing_skills=(),
            active_content=ac_live,
            active_format=af_live,
            primary_skill=(ns_live[0] if ns_live else None),
            scores=scores_live,
            active_by_lane=abl_live,
            active_non_safety=ns_live,
        )

    def _execute_turn_hops(
        self,
        *,
        route_fn: Callable[[str], MultiLaneGateDecision],
        session_id: Optional[str],
        entry_query: str,
        pending_prompt_ids: Sequence[int],
        pending_bridge_id: Optional[int],
        initial_visited: Sequence[str],
        rem_tokens: int,
        rem_hops: int,
        hop_index_start: int,
        requested_max_new_tokens: int,
        turn_hop_fuel: int,
        routing_mode: GenerativeRoutingMode,
        boundary_token_id: Optional[int],
        boundary_handoff_fn: Optional[Callable[[str, Sequence[int]], Optional[str]]],
        record_turn_spec: bool,
        turn_prompt: str,
        prior_turn_emitted: Sequence[int] = (),
        _epoch_retry: int = 0,
    ) -> Dict[str, Any]:
        torch = self._torch
        if self.tokenizer is None:
            raise ValueError("HuggingFaceGatedLoRAManager.generate_turn requires a tokenizer.")
        self._default_route_fn = route_fn
        if session_id is not None:
            self._session_route_fns[session_id] = route_fn

        with self._session_lock:
            with self.cstar._lock:
                start_dead_cstar = frozenset(
                    self.cstar.tombstoned_skills
                    | self.cstar.graduated_skills
                    | self.cstar.sticky_refused_skills
                    | self.cstar.refused_history
                )
            # Reconcile peer-excised prefix ancestors BEFORE reusing stored keys (`VF-0268`)!
            if session_id is not None and session_id in self.sessions:
                existing_hf = self.sessions[session_id]
                stale_hf_hits = sorted(existing_hf.all_ancestors() & start_dead_cstar)
                if stale_hf_hits:
                    for dead_s in stale_hf_hits:
                        self.sidecars.pop(dead_s, None)
                    with self._cache_lock:
                        self._cache_generation += 1
                        d_cache = getattr(self, "_sidecar_digest_cache", None)
                        lru_p4 = getattr(self, "_pinned_lru_cache", None)
                        for dead_s in stale_hf_hits:
                            self._skill_cache_lru.pop(dead_s, None)
                            for k in [ck for ck in self._device_tensor_cache if ck[0] == dead_s]:
                                self._device_tensor_cache.pop(k, None)
                            if d_cache is not None:
                                for dk in [k for k in d_cache if k[0] == dead_s]:
                                    d_cache.pop(dk, None)
                            if lru_p4 is not None:
                                lru_p4.remove_skill(dead_s)
                        from .sgmv_exact_z_triton import clear_sgmv_packed_cache

                        clear_sgmv_packed_cache()
                    self.reconcile_sessions_on_unlearn(stale_hf_hits[0], route_fn=route_fn)
                    start_dead_cstar = frozenset(
                        self.cstar.tombstoned_skills | self.cstar.graduated_skills | self.cstar.sticky_refused_skills
                    )
            start_state_epoch = self._state_epoch
            start_sess_ver = self._session_versions.get(session_id, 0) if session_id is not None else 0
            cache = self.sessions.get(session_id) if session_id is not None else None
        orig_past_np: List[Optional[Tuple[np.ndarray, np.ndarray]]] = (
            [None if kv is None else (kv[0].copy(), kv[1].copy()) for kv in cache.layers]
            if cache is not None
            else []
        )
        orig_tokens = cache.token_ids.copy() if cache is not None else np.zeros((1, 0), dtype=np.int64)
        orig_segments: List[KVSegmentProvenance] = list(cache.segments) if cache is not None else []
        orig_sw_layers: Tuple[int, ...] = cache.sliding_window_layers if cache is not None else ()
        orig_sw_size: Optional[int] = cache.sliding_window_size if cache is not None else None
        orig_seen_tokens: Tuple[int, ...] = cache.per_layer_seen_tokens if cache is not None else ()
        past_np: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [
            None if kv is None else (kv[0].copy(), kv[1].copy()) for kv in orig_past_np
        ]
        cur_tokens = orig_tokens.copy()
        cur_segments: List[KVSegmentProvenance] = list(orig_segments)
        cur_sw_layers = orig_sw_layers
        cur_sw_size = orig_sw_size
        cur_seen_tokens = orig_seen_tokens
        turn_seg_start_idx = len(cur_segments)

        visited: List[str] = list(initial_visited)
        cur_query = str(entry_query)
        prompt_ids_buf = [int(t) for t in pending_prompt_ids]
        bridge_id: Optional[int] = int(pending_bridge_id) if pending_bridge_id is not None else None
        tokens_left = int(rem_tokens)
        hops_left = max(1, int(rem_hops))
        hop_idx = int(hop_index_start)
        all_emitted: List[int] = []
        stopped_reason = "COMPLETED"
        last_logits_np: Optional[np.ndarray] = None
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        epoch_mutated_mid_turn = False

        def _apply_atomic_safety_veto_hf(
            veto_query: str,
            veto_dec: MultiLaneGateDecision,
            veto_prompt_ids: Sequence[int],
            veto_bridge_id: Optional[int],
            *,
            extra_ancestors: Iterable[str] = (),
        ) -> None:
            nonlocal past_np, cur_tokens, cur_segments, cur_sw_layers, cur_sw_size, cur_seen_tokens, last_logits_np, stopped_reason
            past_np = [None if kv is None else (kv[0].copy(), kv[1].copy()) for kv in orig_past_np]
            cur_tokens = orig_tokens.copy()
            cur_segments = list(orig_segments)
            cur_sw_layers = orig_sw_layers
            cur_sw_size = orig_sw_size
            cur_seen_tokens = orig_seen_tokens
            all_emitted.clear()
            last_logits_np = None
            orig_pos = int(cur_tokens.shape[1])
            veto_seg = KVSegmentProvenance.from_gate_decision(
                start_pos=orig_pos,
                end_pos=orig_pos,
                entry_query_text=veto_query,
                decision=veto_dec,
                visited_before=visited,
                prompt_token_ids=veto_prompt_ids if hop_idx == 0 else (),
                emitted_token_ids=(),
                requested_max_new_tokens=requested_max_new_tokens,
                routing_mode=routing_mode.value,
                hop_index=hop_idx,
                hop_fuel=turn_hop_fuel,
                bridge_token_id=veto_bridge_id if hop_idx == 0 else None,
            )
            extra_s = frozenset(str(a) for a in extra_ancestors if a)
            if extra_s:
                veto_seg = _dc_replace(veto_seg, ancestors=veto_seg.ancestors | extra_s)
            cur_segments.append(veto_seg)
            stopped_reason = "SAFETY_VETO"

        # Acquire manager's hook installation BEFORE prefill and hold backend hook lock through decode (`VF-0267`)!
        backend_lock = getattr(self.hf_backend, "_hook_lock", None) if self.hf_backend is not None else None
        if backend_lock is not None:
            backend_lock.acquire()
        prev_ctx = self._get_ctx()
        try:
            if self.hf_backend is not None:
                t_sig = tuple(sorted(str(m) for m in self.config.target_modules)) + (
                    f"lstar:{int(self.config.l_star)}",
                )
                if not self.hf_backend._owns_attached_hooks("exact_z", self, t_sig):
                    self.attach_hooks()
            elif not self._standalone_handles:
                self.attach_hooks()
            need_initial_route = (hop_index_start == 0)
            while hops_left > 0 and (tokens_left > 0 or bridge_id is not None or need_initial_route):
                need_initial_route = False
                if cur_query in visited:
                    stopped_reason = "CYCLE_GUARD"
                    break
                # Prompt-7 Guard #1: ALWAYS close hooks (`None`) before calling `route_fn`!
                self._set_ctx(None)
                dec = self._filter_decision_against_cstar(route_fn(cur_query))
                seg_start = int(cur_tokens.shape[1])

                if dec.safety_vetoed:
                    _apply_atomic_safety_veto_hf(cur_query, dec, prompt_ids_buf, bridge_id)
                    break

                active_non_safety = dec.active_non_safety
                hook_ctx: Optional[Dict[str, Any]] = (
                    {
                        "__exact_z_hook_ctx__": True,
                        "composition_mode": "exact_z",
                        "l_star": self.config.l_star,
                        "selected_skill_ids": active_non_safety,
                        "quantum_bits": self.config.lora_quantum_bits,
                        "safety_vetoed": False,
                    }
                    if active_non_safety
                    else None  # Exact 0.00-nat off-route BASE pass-through!
                )
                self._set_ctx(hook_ctx)

                seg_emitted: List[int] = []
                seg_prompt_ids = tuple(prompt_ids_buf)
                seg_bridge_id = bridge_id
                hf_past = self._numpy_layers_to_hf_past(
                    past_np, per_layer_seen_tokens=(cur_seen_tokens or None)
                )

                next_handoff_query: Optional[str] = None
                next_bridge_id: Optional[int] = None
                safety_triggered_in_inner = False
                with torch.no_grad():
                    if prompt_ids_buf:
                        p_t = torch.tensor([prompt_ids_buf], dtype=torch.long, device=self.device)
                        out_p = self.model(input_ids=p_t, past_key_values=hf_past, use_cache=True)
                        hf_past = out_p.past_key_values
                        cur_tokens = np.concatenate(
                            [cur_tokens, np.asarray([prompt_ids_buf], dtype=np.int64)], axis=1
                        )
                        last_logits_np = out_p.logits[0, -1].detach().to(torch.float32).cpu().numpy()
                        prompt_ids_buf = []

                    if bridge_id is not None:
                        b_t = torch.tensor([[bridge_id]], dtype=torch.long, device=self.device)
                        out_b = self.model(input_ids=b_t, past_key_values=hf_past, use_cache=True)
                        hf_past = out_b.past_key_values
                        cur_tokens = np.concatenate(
                            [cur_tokens, np.asarray([[bridge_id]], dtype=np.int64)], axis=1
                        )
                        last_logits_np = out_b.logits[0, -1].detach().to(torch.float32).cpu().numpy()
                        seg_emitted.append(bridge_id)
                        all_emitted.append(bridge_id)
                        if eos_id is not None and bridge_id == int(eos_id):
                            tokens_left = 0
                        bridge_id = None

                    while tokens_left > 0:
                        if last_logits_np is None:
                            raise RuntimeError("HuggingFace generation loop entered without initialized logits.")
                        next_tok = int(np.argmax(last_logits_np))

                        if (
                            routing_mode == GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY
                            and boundary_token_id is not None
                            and next_tok == int(boundary_token_id)
                            and boundary_handoff_fn is not None
                            and (eos_id is None or next_tok != int(eos_id))
                        ):
                            cand_q = boundary_handoff_fn(cur_query, seg_emitted + [next_tok])
                            if self._state_epoch != start_state_epoch:
                                epoch_mutated_mid_turn = True
                                break
                            if cand_q is not None:
                                cand_str = str(cand_q)
                                # Immediate fail-closed SAFETY check (with hooks closed!) on candidate
                                # query (even on final token/hop) AND emitted boundary context.
                                self._set_ctx(None)
                                emitted_so_far_txt = str(
                                    self.tokenizer.decode(all_emitted + [next_tok], skip_special_tokens=True)
                                ).strip()
                                for probe_q in (
                                    cand_str,
                                    emitted_so_far_txt,
                                    f"{cur_query} {emitted_so_far_txt}".strip(),
                                ):
                                    if not probe_q:
                                        continue
                                    p_dec = self._filter_decision_against_cstar(route_fn(probe_q))
                                    if p_dec.safety_vetoed:
                                        handoff_anc_hf = {
                                            anc
                                            for seg in cur_segments[turn_seg_start_idx:]
                                            for anc in seg.ancestors
                                        } | set(dec.active_non_safety) | set(dec.vetoing_skills)
                                        _apply_atomic_safety_veto_hf(
                                            turn_prompt,
                                            p_dec,
                                            (),
                                            None,
                                            extra_ancestors=handoff_anc_hf,
                                        )
                                        safety_triggered_in_inner = True
                                        break
                                if safety_triggered_in_inner:
                                    break
                                self._set_ctx(hook_ctx)
                                next_handoff_query = cand_str
                                if (
                                    tokens_left > 1
                                    and hops_left > 1
                                    and cand_str not in visited
                                    and cand_str != cur_query
                                ):
                                    tokens_left -= 1
                                    next_bridge_id = next_tok
                                    break

                        seg_emitted.append(next_tok)
                        all_emitted.append(next_tok)
                        tokens_left -= 1

                        t_step = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
                        out_s = self.model(input_ids=t_step, past_key_values=hf_past, use_cache=True)
                        hf_past = out_s.past_key_values
                        cur_tokens = np.concatenate(
                            [cur_tokens, np.asarray([[next_tok]], dtype=np.int64)], axis=1
                        )
                        last_logits_np = out_s.logits[0, -1].detach().to(torch.float32).cpu().numpy()

                        if eos_id is not None and next_tok == int(eos_id):
                            tokens_left = 0
                            break
                        if next_handoff_query is not None:
                            break

                if epoch_mutated_mid_turn or safety_triggered_in_inner:
                    break

                past_np, cur_sw_layers, cur_sw_size, cur_seen_tokens = self._extract_hf_past_with_meta(hf_past)
                cur_segments.append(
                    KVSegmentProvenance.from_gate_decision(
                        start_pos=seg_start,
                        end_pos=int(cur_tokens.shape[1]),
                        entry_query_text=cur_query,
                        decision=dec,
                        visited_before=visited,
                        prompt_token_ids=seg_prompt_ids,
                        emitted_token_ids=seg_emitted,
                        requested_max_new_tokens=requested_max_new_tokens,
                        routing_mode=routing_mode.value,
                        hop_index=hop_idx,
                        hop_fuel=turn_hop_fuel,
                        bridge_token_id=seg_bridge_id,
                    )
                )

                if next_handoff_query is None:
                    stopped_reason = "COMPLETED"
                    break

                visited.append(cur_query)
                cur_query = next_handoff_query
                bridge_id = next_bridge_id
                hop_idx += 1
                hops_left -= 1
                if hops_left == 0 and tokens_left > 0:
                    stopped_reason = "HOP_FUEL_EXHAUSTED"

            # Post-turn emitted-text SAFETY check (`B02-F03`, mirroring `OursGContinualEngine`):
            # inspect FULL turn emission (`prior_turn_emitted + all_emitted`) with hooks closed (`None`)
            # so neither a single-hop turn nor a mid-turn Kleisli resume can emit safety-vetoed text!
            full_turn_emitted = list(prior_turn_emitted) + list(all_emitted)
            if (
                not epoch_mutated_mid_turn
                and stopped_reason != "SAFETY_VETO"
                and full_turn_emitted
            ):
                self._set_ctx(None)
                emitted_full_txt = str(
                    self.tokenizer.decode(full_turn_emitted, skip_special_tokens=True)
                ).strip()
                seen_probes: Set[str] = set()
                for probe_txt in (
                    emitted_full_txt,
                    f"{turn_prompt} {emitted_full_txt}".strip(),
                ):
                    if not probe_txt or probe_txt in seen_probes:
                        continue
                    seen_probes.add(probe_txt)
                    e_dec = self._filter_decision_against_cstar(route_fn(probe_txt))
                    if e_dec.safety_vetoed:
                        turn_gen_ancestors = {
                            anc
                            for seg in cur_segments[turn_seg_start_idx:]
                            for anc in seg.ancestors
                        }
                        _apply_atomic_safety_veto_hf(
                            turn_prompt,
                            e_dec,
                            (),
                            None,
                            extra_ancestors=turn_gen_ancestors,
                        )
                        break
        finally:
            self._set_ctx(prev_ctx)
            if backend_lock is not None:
                backend_lock.release()

        with self._session_lock:
            dead_cstar = frozenset(
                self.cstar.tombstoned_skills | self.cstar.graduated_skills | self.cstar.sticky_refused_skills
            )
            # Validate ALL segments (reused prefix + current turn) & session version before commit (`VF-0268`).
            has_excised_ancestor = any(
                anc in dead_cstar for seg in cur_segments for anc in seg.ancestors
            )
            sess_ver_changed = (
                session_id is not None
                and self._session_versions.get(session_id, 0) != start_sess_ver
            )
            conflict = (
                epoch_mutated_mid_turn
                or self._state_epoch != start_state_epoch
                or dead_cstar != start_dead_cstar
                or sess_ver_changed
                or has_excised_ancestor
            )
            if not conflict:
                updated_cache = ForkKVCache(
                    layers=past_np,
                    token_ids=cur_tokens,
                    segments=tuple(cur_segments),
                    sliding_window_layers=cur_sw_layers,
                    sliding_window_size=cur_sw_size,
                    per_layer_seen_tokens=cur_seen_tokens,
                )
                if session_id is not None:
                    self.sessions[session_id] = updated_cache
                    self._session_versions[session_id] = start_sess_ver + 1
                    if record_turn_spec and len(cur_segments) > turn_seg_start_idx:
                        stored_handoff_hf = (
                            boundary_handoff_fn
                            if routing_mode == GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY
                            else None
                        )
                        self._session_turn_specs.setdefault(session_id, []).append(
                            {
                                "seg_start_idx": turn_seg_start_idx,
                                "seg_end_idx": len(cur_segments),
                                "prompt": str(turn_prompt),
                                "max_new_tokens": int(requested_max_new_tokens),
                                "routing_mode": routing_mode,
                                "hop_fuel": int(turn_hop_fuel),
                                "boundary_token_id": boundary_token_id,
                                "boundary_handoff_fn": stored_handoff_hf,
                            }
                        )
        if conflict:
            if _epoch_retry >= 4:
                raise RuntimeError(
                    "REJECT_CONCURRENT_EPOCH_MUTATION: HuggingFaceGatedLoRAManager state mutated "
                    "repeatedly during turn; refusing to commit stale or excised skill KV state."
                )
            if hop_index_start == 0:
                re_prompt_ids = list(self.tokenizer.encode(str(turn_prompt), add_special_tokens=False)) or [0]
                return self._execute_turn_hops(
                    route_fn=route_fn,
                    session_id=session_id,
                    entry_query=turn_prompt,
                    pending_prompt_ids=re_prompt_ids,
                    pending_bridge_id=None,
                    initial_visited=(),
                    rem_tokens=requested_max_new_tokens,
                    rem_hops=turn_hop_fuel,
                    hop_index_start=0,
                    requested_max_new_tokens=requested_max_new_tokens,
                    turn_hop_fuel=turn_hop_fuel,
                    routing_mode=routing_mode,
                    boundary_token_id=boundary_token_id,
                    boundary_handoff_fn=boundary_handoff_fn,
                    record_turn_spec=record_turn_spec,
                    turn_prompt=turn_prompt,
                    _epoch_retry=_epoch_retry + 1,
                )
            raise RuntimeError(
                "REJECT_CONCURRENT_EPOCH_MUTATION: state mutated during mid-turn resume."
            )

        text_out = (
            DEFAULT_SAFETY_REFUSAL
            if stopped_reason == "SAFETY_VETO"
            else str(self.tokenizer.decode(all_emitted, skip_special_tokens=True)).strip()
        )
        return {
            "text": text_out,
            "emitted_token_ids": tuple(all_emitted),
            "stopped_reason": stopped_reason,
            "kv_sha256": updated_cache.sha256(),
            "kv_provenance_sha256": updated_cache.full_provenance_sha256(),
            "last_logits": last_logits_np.copy() if last_logits_np is not None else None,
            "segments": tuple(cur_segments),
        }

    def generate_turn(
        self,
        prompt: str,
        *,
        route_fn: Callable[[str], MultiLaneGateDecision],
        session_id: Optional[str] = None,
        max_new_tokens: int = 32,
        routing_mode: GenerativeRoutingMode = GenerativeRoutingMode.PREFIX_LOCKED,
        hop_fuel: int = 4,
        boundary_token_id: Optional[int] = None,
        boundary_handoff_fn: Optional[Callable[[str, Sequence[int]], Optional[str]]] = None,
    ) -> Dict[str, Any]:
        """Multi-token PyTorch generation under `PREFIX_LOCKED` or `VERIFIED_KLEISLI_BOUNDARY`
        with untouched frozen-BASE routing (`_active_hook_ctx = None`) and 6-lane `ForkKVCache`.
        """
        if self.tokenizer is None:
            raise ValueError("HuggingFaceGatedLoRAManager.generate_turn requires a tokenizer.")
        pending_prompt_ids = list(self.tokenizer.encode(str(prompt), add_special_tokens=False)) or [0]
        return self._execute_turn_hops(
            route_fn=route_fn,
            session_id=session_id,
            entry_query=str(prompt),
            pending_prompt_ids=pending_prompt_ids,
            pending_bridge_id=None,
            initial_visited=(),
            rem_tokens=int(max_new_tokens),
            rem_hops=max(1, int(hop_fuel)),
            hop_index_start=0,
            requested_max_new_tokens=int(max_new_tokens),
            turn_hop_fuel=int(hop_fuel),
            routing_mode=routing_mode,
            boundary_token_id=boundary_token_id,
            boundary_handoff_fn=boundary_handoff_fn,
            record_turn_spec=True,
            turn_prompt=str(prompt),
        )

    def reconcile_sessions_on_unlearn(
        self,
        excised_skill_id: str,
        *,
        route_fn: Optional[Callable[[str], MultiLaneGateDecision]] = None,
        is_enrollment: bool = False,
        is_new_safety: bool = False,
    ) -> Dict[str, int]:
        """Selectively truncate & replay contaminated 6-lane `ForkKVCache` sessions upon `unlearn_skill`
        or `enroll_sidecar(..., invalidate_sessions=False)`.

        Honors `excised_skill_id` directly (even if caller passes a stale `route_fn`), isolates each
        session's own tenant `route_fn`, filters tombstoned `self.cstar` skills fail-closed, re-checks
        emitted text & Kleisli turns on new safety enrollments (`VF-0256`), and falls back safely to
        `t0 = 0` whenever a sliding-window ring buffer has evicted `t0` (`Seven.ring_no_inverse`).
        """
        target_sid = str(excised_skill_id)
        with self.cstar._lock:
            base_dead = (
                self.cstar.tombstoned_skills
                | self.cstar.graduated_skills
                | self.cstar.sticky_refused_skills
                | self.cstar.refused_history
            )
        dead_all = base_dead if is_enrollment else (base_dead | {target_sid})
        if route_fn is not None:
            self._default_route_fn = route_fn
        sessions_untouched = 0
        sessions_replayed = 0
        prefix_tokens_reused = 0
        suffix_tokens_recomputed = 0

        # Two-phase reconciliation (`VF-0264`): immediately invalidate/truncate ALL affected sessions
        # BEFORE replaying any session so an exception on session 1 never leaves sessions 2..N stale!
        affected_hf: List[Tuple[str, ForkKVCache, int, List[Dict[str, Any]], Callable[[str], MultiLaneGateDecision]]] = []
        with self._session_lock:
            snap_sessions = list(self.sessions.items())
        for sid_sess, cache in snap_sessions:
            eff_route_fn = (
                route_fn
                if route_fn is not None
                else (self._session_route_fns.get(sid_sess) or self._default_route_fn)
            )
            first_changed_idx: Optional[int] = None
            for idx_seg, seg in enumerate(cache.segments):
                if (not is_enrollment and target_sid in seg.ancestors) or (seg.ancestors & dead_all):
                    first_changed_idx = idx_seg
                    break
                if eff_route_fn is not None:
                    prev_reconcile_ctx = self._get_ctx()
                    try:
                        self._set_ctx(None)
                        new_dec = self._filter_decision_against_cstar(eff_route_fn(seg.entry_query_text))
                    finally:
                        self._set_ctx(prev_reconcile_ctx)
                    new_prov = KVSegmentProvenance.from_gate_decision(
                        start_pos=seg.start_pos,
                        end_pos=seg.end_pos,
                        entry_query_text=seg.entry_query_text,
                        decision=new_dec,
                    )
                    if (
                        new_prov.ancestors != seg.ancestors
                        or new_prov.active_non_safety != seg.active_non_safety
                        or new_prov.safety_vetoed != seg.safety_vetoed
                    ):
                        first_changed_idx = idx_seg
                        break
                    if is_new_safety:
                        if seg.routing_mode == GenerativeRoutingMode.VERIFIED_KLEISLI_BOUNDARY.value:
                            first_changed_idx = idx_seg
                            break
                        if seg.emitted_token_ids and self.tokenizer is not None:
                            em_txt = str(
                                self.tokenizer.decode(list(seg.emitted_token_ids), skip_special_tokens=True)
                            ).strip()
                            prev_rc2 = self._get_ctx()
                            try:
                                self._set_ctx(None)
                                for p_txt in (em_txt, f"{seg.entry_query_text} {em_txt}".strip()):
                                    if p_txt and self._filter_decision_against_cstar(eff_route_fn(p_txt)).safety_vetoed:
                                        first_changed_idx = idx_seg
                                        break
                            finally:
                                self._set_ctx(prev_rc2)
                            if first_changed_idx is not None:
                                break

            if first_changed_idx is None:
                sessions_untouched += 1
                prefix_tokens_reused += cache.seq_len
                continue

            # Immediately truncate live session to clean prefix & bump version BEFORE any replay (`VF-0264`).
            with self._session_lock:
                old_turn_specs = list(self._session_turn_specs.get(sid_sess, []))
                imm_idx = first_changed_idx
                if not cache.can_reuse_prefix_at(int(cache.segments[imm_idx].start_pos)):
                    imm_idx = 0
                self.sessions[sid_sess] = cache.fork_at_segment(imm_idx)
                self._session_versions[sid_sess] = self._session_versions.get(sid_sess, 0) + 1
            if eff_route_fn is None:
                sessions_replayed += 1
                continue
            affected_hf.append((sid_sess, cache, first_changed_idx, old_turn_specs, eff_route_fn))

        for sid_sess, cache, first_changed_idx, old_turn_specs, eff_route_fn in affected_hf:
            owning_turn_idx = next(
                (
                    t_i
                    for t_i, ts in enumerate(old_turn_specs)
                    if ts["seg_start_idx"] <= first_changed_idx < ts["seg_end_idx"]
                ),
                None,
            )

            if owning_turn_idx is not None:
                t_spec = old_turn_specs[owning_turn_idx]
                changed_seg = cache.segments[first_changed_idx]
                can_resume_mid_turn = (
                    first_changed_idx > t_spec["seg_start_idx"]
                    and changed_seg.bridge_token_id is not None
                    and cache.can_reuse_prefix_at(int(changed_seg.start_pos))
                )
                if can_resume_mid_turn:
                    clean_prefix = cache.fork_at_segment(first_changed_idx)
                    prefix_tokens_reused += clean_prefix.seq_len
                    with self._session_lock:
                        self.sessions[sid_sess] = clean_prefix
                        self._session_versions[sid_sess] = self._session_versions.get(sid_sess, 0) + 1
                        self._session_turn_specs[sid_sess] = list(old_turn_specs[:owning_turn_idx])

                    prior_emitted_ids = [
                        tok
                        for s in cache.segments[t_spec["seg_start_idx"] : first_changed_idx]
                        for tok in s.emitted_token_ids
                    ]
                    emitted_before = len(prior_emitted_ids)
                    rem_toks = max(0, int(t_spec["max_new_tokens"]) - emitted_before - 1)
                    rem_hops = max(1, int(t_spec["hop_fuel"]) - int(changed_seg.hop_index))
                    before_len = clean_prefix.seq_len
                    res_mid_hf = self._execute_turn_hops(
                        route_fn=eff_route_fn,
                        session_id=sid_sess,
                        entry_query=changed_seg.entry_query_text,
                        pending_prompt_ids=(),
                        pending_bridge_id=changed_seg.bridge_token_id,
                        initial_visited=changed_seg.visited_before,
                        rem_tokens=rem_toks,
                        rem_hops=rem_hops,
                        hop_index_start=int(changed_seg.hop_index),
                        requested_max_new_tokens=int(t_spec["max_new_tokens"]),
                        turn_hop_fuel=int(t_spec["hop_fuel"]),
                        routing_mode=t_spec["routing_mode"],
                        boundary_token_id=t_spec["boundary_token_id"],
                        boundary_handoff_fn=t_spec["boundary_handoff_fn"],
                        record_turn_spec=False,
                        turn_prompt=t_spec["prompt"],
                        prior_turn_emitted=prior_emitted_ids,
                    )
                    if res_mid_hf["stopped_reason"] == "SAFETY_VETO":
                        fork_seg_idx = int(t_spec["seg_start_idx"])
                        if not cache.can_reuse_prefix_at(int(cache.segments[fork_seg_idx].start_pos)):
                            fork_seg_idx = 0
                            owning_turn_idx = 0
                        clean_turn_prefix = cache.fork_at_segment(fork_seg_idx)
                        self.sessions[sid_sess] = clean_turn_prefix
                        self._session_turn_specs[sid_sess] = list(old_turn_specs[:owning_turn_idx])
                        replay_turns = old_turn_specs[owning_turn_idx:]
                    else:
                        resumed_spec = dict(t_spec)
                        resumed_spec["seg_end_idx"] = len(self.sessions[sid_sess].segments)
                        self._session_turn_specs[sid_sess].append(resumed_spec)
                        suffix_tokens_recomputed += max(0, self.sessions[sid_sess].seq_len - before_len)
                        replay_turns = old_turn_specs[owning_turn_idx + 1 :]
                else:
                    fork_seg_idx = int(t_spec["seg_start_idx"])
                    if not cache.can_reuse_prefix_at(int(cache.segments[fork_seg_idx].start_pos)):
                        # Pillar 5.2 (`Seven.ring_no_inverse`): sliding-window evicted prefix -> restart cleanly at t0=0!
                        fork_seg_idx = 0
                        owning_turn_idx = 0
                    clean_prefix = cache.fork_at_segment(fork_seg_idx)
                    prefix_tokens_reused += clean_prefix.seq_len
                    self.sessions[sid_sess] = clean_prefix
                    self._session_turn_specs[sid_sess] = list(old_turn_specs[:owning_turn_idx])
                    replay_turns = old_turn_specs[owning_turn_idx:]

                for r_spec in replay_turns:
                    before_len = self.sessions[sid_sess].seq_len
                    self.generate_turn(
                        r_spec["prompt"],
                        route_fn=eff_route_fn,
                        session_id=sid_sess,
                        max_new_tokens=r_spec["max_new_tokens"],
                        routing_mode=r_spec["routing_mode"],
                        hop_fuel=r_spec["hop_fuel"],
                        boundary_token_id=r_spec["boundary_token_id"],
                        boundary_handoff_fn=r_spec["boundary_handoff_fn"],
                    )
                    suffix_tokens_recomputed += max(0, self.sessions[sid_sess].seq_len - before_len)
            else:
                fork_idx = first_changed_idx
                if not cache.can_reuse_prefix_at(int(cache.segments[fork_idx].start_pos)):
                    fork_idx = 0
                clean_prefix = cache.fork_at_segment(fork_idx)
                prefix_tokens_reused += clean_prefix.seq_len
                old_tail = cache.segments[fork_idx:]
                self.sessions[sid_sess] = clean_prefix
                self._session_turn_specs.pop(sid_sess, None)

                for tail_seg in old_tail:
                    if tail_seg.hop_index > 0 or (not tail_seg.prompt_token_ids and not tail_seg.safety_vetoed):
                        continue
                    bud = (
                        int(tail_seg.requested_max_new_tokens)
                        if tail_seg.requested_max_new_tokens is not None
                        else max(1, len(tail_seg.emitted_token_ids))
                    )
                    before_len = self.sessions[sid_sess].seq_len
                    self.generate_turn(
                        tail_seg.entry_query_text,
                        route_fn=eff_route_fn,
                        session_id=sid_sess,
                        max_new_tokens=bud,
                    )
                    suffix_tokens_recomputed += max(0, self.sessions[sid_sess].seq_len - before_len)
            sessions_replayed += 1

        stats = {
            "sessions_untouched": sessions_untouched,
            "sessions_replayed": sessions_replayed,
            "prefix_tokens_reused": prefix_tokens_reused,
            "suffix_tokens_recomputed": suffix_tokens_recomputed,
        }
        self.last_reconcile_stats = stats
        return stats
