"""[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]

Jubilee AI v9.0 — Analytical Reference Model for Domains F2 & F3 Frontier Architecture & Silicon Numerics.

Scope notice: Pure-Python/NumPy analytical simulation/reference implementations corresponding to
`lean/V9M07..V9M18.lean`; NOT a production GPU/CUDA/TensorRT/MLA/MoE inference kernel.

Pure-NumPy + stdlib runtime implementations certified by `lean/V9M07..V9M18.lean`:
  - `MoERouteMarginCertifier` & `dropless_moe_dispatch` (`V9-M07`, `V9-M08`)
  - `MLASingleSidedAbsorber` (`V9-M09`): DeepSeek MLA read-side absorption with `DelSHA == 0`
  - `StridedSSMCheckpointReplay` (`V9-M10`): selective SSM + Conv1D exact rewind replay
  - `BlockSO2RoPEPhaseRobe` (`V9-M11`): Abelian RoPE-commuting phase robes (`0` shift drift)
  - `MultimodalQKNormGuard` (`V9-M12`): modality-keyed conjugate intertwiner + post-QK-Norm robes
  - `MXFP4DualPathSidecar` (`V9-M14`): shared-exponent slack cert & frozen-local residual sidecar
  - `TPLocalConjugateRobe` (`V9-M16`): zero-AllReduce TP=8 block-diagonal conjugate Householder
  - `SpeculativeCurvatureSyncGate` & `TransactionalSpecTreeVerifier` (`V9-M17`, `V9-M18`)

Zero `assert` statements (`python -O -B` safe). Zero top-level heavy imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_finite_array, require_finite_float, require_strict_int


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _as_finite_f64(arr: object, name: str) -> np.ndarray:
    if isinstance(arr, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"{name} must have real numeric dtype, got {raw.dtype}.")
    out = np.asarray(raw, dtype=np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must contain only finite entries.")
    return out


# =============================================================================
# V9-M07 & V9-M08: Sparse-MoE Margin Certificate & Dropless Tenant Isolation
# =============================================================================


class MoERouteMarginCertifier:
    """Certifies exact top-k route stability under `gap > 2*(e_delta + e_round)` (`V9-M07`)."""

    @staticmethod
    def topk_gap(logits: np.ndarray, k: int) -> float:
        k_i = require_strict_int(k, "k", min_value=1)
        g = _as_finite_f64(logits, "logits").reshape(-1)
        _require(1 <= k_i < g.size, "Require 1 <= k < num_experts")
        s = np.sort(g)[::-1]
        with np.errstate(over="ignore", invalid="ignore"):
            gap = float(s[k_i - 1] - s[k_i])
        if not math.isfinite(gap):
            raise ValueError("topk_gap overflowed float64 bounds")
        return gap

    @classmethod
    def route_certified(cls, logits: np.ndarray, k: int, *, e_delta: float, e_round: float = 0.0) -> bool:
        k_i = require_strict_int(k, "k", min_value=1)
        ed = require_finite_float(e_delta, "e_delta", min_value=0.0)
        er = require_finite_float(e_round, "e_round", min_value=0.0)
        g = _as_finite_f64(logits, "logits").reshape(-1)
        _require(1 <= k_i < g.size, "Require 1 <= k < num_experts")
        s = np.sort(g)[::-1]
        gap_q = Fraction(float(s[k_i - 1])) - Fraction(float(s[k_i]))
        return gap_q > Fraction(2) * (Fraction(ed) + Fraction(er))


def dropless_moe_dispatch(
    batch_tokens: np.ndarray,
    router_weights: np.ndarray,
    expert_fns: Sequence[Callable[[np.ndarray], np.ndarray]],
    *,
    top_k: int = 2,
) -> np.ndarray:
    """Dropless token-choice MoE dispatch (`B=N == B=1`, zero cross-tenant bleed, `V9-M08`)."""
    x = require_finite_array(batch_tokens, "batch_tokens", ndim=2, dtype=np.float64, allow_bool=False)
    w_r = require_finite_array(router_weights, "router_weights", ndim=2, dtype=np.float64, allow_bool=False)
    _require(w_r.shape[0] == x.shape[1], "Invalid MoE shapes")
    n_exp = int(w_r.shape[1])
    _require(len(expert_fns) == n_exp and n_exp >= 1, "Invalid expert_fns")
    tk = require_strict_int(top_k, "top_k", min_value=1, max_value=n_exp)

    out = np.zeros_like(x)
    for i in range(x.shape[0]):
        xi = x[i]
        scores = xi @ w_r
        _require(bool(np.all(np.isfinite(scores))), "MoE router scores overflowed to non-finite values (R4B-F03)")
        # Canonical deterministic tie-break on expert index
        order = sorted(range(n_exp), key=lambda e: (-float(scores[e]), e))
        chosen = order[:tk]
        top_vals = np.array([scores[e] for e in chosen], dtype=np.float64)
        top_vals = top_vals - np.max(top_vals)
        probs = np.exp(top_vals)
        probs = probs / np.sum(probs)
        acc = np.zeros_like(xi)
        for p, e_idx in zip(probs, chosen):
            exp_out = np.asarray(expert_fns[e_idx](xi), dtype=np.float64)
            _require(bool(np.all(np.isfinite(exp_out))), f"MoE expert {e_idx} returned non-finite output (R4B-F03)")
            acc = acc + float(p) * exp_out
        _require(bool(np.all(np.isfinite(acc))), "MoE weighted expert sum overflowed to non-finite values (R4B-F03)")
        out[i] = acc
    return out


# =============================================================================
# V9-M09: DeepSeek MLA Single-Sided Read Absorption
# =============================================================================


class MLASingleSidedAbsorber:
    """Absorbs low-rank query/read deltas without mutating compressed latent KV cache (`V9-M09`)."""

    def __init__(self, w_dkv: np.ndarray, w_uk: np.ndarray, w_uq: np.ndarray) -> None:
        dkv = _as_finite_f64(w_dkv, "w_dkv").copy()
        uk = _as_finite_f64(w_uk, "w_uk").copy()
        uq = _as_finite_f64(w_uq, "w_uq").copy()
        _require(dkv.ndim == 2 and uk.ndim == 2 and uq.ndim == 2, "MLA projection matrices must be 2D.")
        d_lat, d_model = dkv.shape
        d_head, uk_lat = uk.shape
        uq_head, uq_model = uq.shape
        _require(
            d_lat >= 1 and d_model >= 1 and d_head >= 1 and uk_lat == d_lat and uq_head == d_head and uq_model == d_model,
            f"Incompatible MLA shapes: w_dkv={dkv.shape}, w_uk={uk.shape}, w_uq={uq.shape}.",
        )
        dkv.setflags(write=False)
        uk.setflags(write=False)
        uq.setflags(write=False)
        self.w_dkv = dkv  # (d_lat, d_model)
        self.w_uk = uk    # (d_head, d_lat)
        self.w_uq = uq    # (d_head, d_model)

    def compress_latent_kv(self, x_tokens: np.ndarray) -> np.ndarray:
        """Frozen latent KV compression (`DelSHA == 0` under read-side skill enroll/excise!)."""
        x = _as_finite_f64(x_tokens, "x_tokens")
        _require(x.ndim >= 1 and x.shape[-1] == self.w_dkv.shape[1], f"Expected last dim {self.w_dkv.shape[1]}, got {x.shape}.")
        out = x @ self.w_dkv.T
        _require(bool(np.all(np.isfinite(out))), "MLA compress_latent_kv overflowed float64.")
        return out

    def absorbed_attention_scores(
        self,
        q_token: np.ndarray,
        latent_cache: np.ndarray,
        *,
        delta_w_uq: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute exact scores `(q (W_UQ + dW_UQ)^T W_UK) c_t^T` with untouched `latent_cache`."""
        q = _as_finite_f64(q_token, "q_token")
        lat = _as_finite_f64(latent_cache, "latent_cache")
        _require(q.ndim >= 1 and q.shape[-1] == self.w_uq.shape[1], f"Expected q_token last dim {self.w_uq.shape[1]}, got {q.shape}.")
        _require(lat.ndim >= 1 and lat.shape[-1] == self.w_dkv.shape[0], f"Expected latent_cache last dim {self.w_dkv.shape[0]}, got {lat.shape}.")
        if delta_w_uq is None:
            w_eff = self.w_uq
        else:
            dw = _as_finite_f64(delta_w_uq, "delta_w_uq")
            _require(dw.shape == self.w_uq.shape, f"delta_w_uq shape {dw.shape} != w_uq shape {self.w_uq.shape}.")
            w_eff = self.w_uq + dw
            _require(bool(np.all(np.isfinite(w_eff))), "w_uq + delta_w_uq overflowed float64.")
        w_abs = self.w_uk.T @ w_eff  # (d_lat, d_model)
        q_lat = q @ w_abs.T
        scores = q_lat @ lat.T
        _require(bool(np.all(np.isfinite(scores))), "MLA absorbed_attention_scores overflowed float64.")
        return scores


# =============================================================================
# V9-M10: Hybrid Selective-SSM + Causal Conv1D Strided Checkpoint Replay
# =============================================================================


class StridedSSMCheckpointReplay:
    """Exact `Hot == Cold` selective-SSM + Conv1D excision via strided prefix checkpoints (`V9-M10`)."""

    def __init__(self, state_dim: int, conv_width: int = 4, *, stride: int = 8) -> None:
        self.state_dim = require_strict_int(state_dim, "state_dim", min_value=1)
        self.conv_width = require_strict_int(conv_width, "conv_width", min_value=1)
        self.stride = require_strict_int(stride, "stride", min_value=1)
        # Map step t -> (h_copy, conv_buf_copy, prefix_sha256_of_inputs_and_deltas_up_to_t)
        self._checkpoints: Dict[int, Tuple[np.ndarray, np.ndarray, str]] = {}

    @staticmethod
    def _advance_prefix_digest(prev_hex: str, step_idx: int, x_t: np.ndarray, dt_t: Optional[np.ndarray]) -> str:
        h = hashlib.sha256()
        h.update(b"ssm_prefix_v9|")
        h.update(prev_hex.encode("ascii"))
        h.update(int(step_idx).to_bytes(8, "big"))
        xc = np.ascontiguousarray(np.where(x_t == 0.0, 0.0, x_t), dtype="<f8")
        h.update(len(xc.tobytes()).to_bytes(8, "big"))
        h.update(xc.tobytes())
        if dt_t is None:
            h.update(b"\x00")
        else:
            h.update(b"\x01")
            dc = np.ascontiguousarray(np.where(dt_t == 0.0, 0.0, dt_t), dtype="<f8")
            h.update(len(dc.tobytes()).to_bytes(8, "big"))
            h.update(dc.tobytes())
        return h.hexdigest()

    def run_sequence(
        self,
        inputs: np.ndarray,
        step_deltas: Sequence[Optional[np.ndarray]],
        *,
        start_t: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run selective recurrence `h_t = a_t * h_{t-1} + u_t` + causal Conv1D tap buffer."""
        xs = _as_finite_f64(inputs, "inputs")
        _require(xs.ndim == 2 and xs.shape[1] == self.state_dim, "Invalid SSM inputs")
        start_i = require_strict_int(start_t, "start_t", min_value=0, max_value=int(xs.shape[0]))
        norm_deltas: List[Optional[np.ndarray]] = []
        for t in range(int(xs.shape[0])):
            if t < len(step_deltas) and step_deltas[t] is not None:
                dt = _as_finite_f64(step_deltas[t], f"step_deltas[{t}]")
                _require(dt.shape == (self.state_dim,), f"step_deltas[{t}] shape {dt.shape} != ({self.state_dim},)")
                norm_deltas.append(dt)
            else:
                norm_deltas.append(None)

        genesis_hex = hashlib.sha256(
            f"ssm_genesis_v9|{self.state_dim}|{self.conv_width}|{self.stride}".encode("ascii")
        ).hexdigest()
        prefix_digests: List[str] = [genesis_hex]
        cur_dig = genesis_hex
        for t in range(start_i):
            cur_dig = self._advance_prefix_digest(cur_dig, t, xs[t], norm_deltas[t])
            prefix_digests.append(cur_dig)

        if start_i == 0:
            h = np.zeros(self.state_dim, dtype=np.float64)
            conv_buf = np.zeros((self.conv_width, self.state_dim), dtype=np.float64)
            staged_checkpoints: Dict[int, Tuple[np.ndarray, np.ndarray, str]] = {
                0: (h.copy(), conv_buf.copy(), genesis_hex)
            }
            resume_t = 0
            running_dig = genesis_hex
        else:
            # Verify cryptographic prefix commitment on every candidate checkpoint <= start_i;
            # any excised skill or mutated prefix before ckpt_t automatically rewinds cleanly!
            matching_ts = [
                t
                for t, entry in self._checkpoints.items()
                if t <= start_i and entry[2] == prefix_digests[t]
            ]
            if matching_ts:
                ckpt_t = max(matching_ts)
                h_c, conv_c, ckpt_dig = self._checkpoints[ckpt_t]
                h = h_c.copy()
                conv_buf = conv_c.copy()
                staged_checkpoints = {
                    t: v for t, v in self._checkpoints.items() if t <= ckpt_t and v[2] == prefix_digests[t]
                }
                resume_t = ckpt_t
                running_dig = ckpt_dig
            else:
                h = np.zeros(self.state_dim, dtype=np.float64)
                conv_buf = np.zeros((self.conv_width, self.state_dim), dtype=np.float64)
                staged_checkpoints = {0: (h.copy(), conv_buf.copy(), genesis_hex)}
                resume_t = 0
                running_dig = genesis_hex

        for t in range(resume_t, int(xs.shape[0])):
            dt = norm_deltas[t]
            u = xs[t].copy()
            if dt is not None:
                u = u + dt
                _require(bool(np.all(np.isfinite(u))), "SSM input + step_delta overflowed float64 (R4B-F03)")
            running_dig = self._advance_prefix_digest(running_dig, t, xs[t], dt)
            # Causal Conv1D rolling buffer update
            conv_buf = np.roll(conv_buf, shift=-1, axis=0)
            conv_buf[-1] = u
            conv_out = np.mean(conv_buf, axis=0)
            _require(bool(np.all(np.isfinite(conv_out))), "SSM Conv1D output overflowed float64 (R4B-F03)")
            # Selective input-dependent decay a_t in (0.1, 0.9) (overflow-safe logistic)
            a_t = 0.1 + 0.8 / (1.0 + np.exp(-np.clip(conv_out, -700.0, 700.0)))
            h = a_t * h + conv_out
            _require(bool(np.all(np.isfinite(h))), "SSM hidden state overflowed float64 (R4B-F03)")
            if (t + 1) % self.stride == 0:
                staged_checkpoints[t + 1] = (h.copy(), conv_buf.copy(), running_dig)
        self._checkpoints = staged_checkpoints
        return h, conv_buf


# =============================================================================
# V9-M11: Abelian Block-SO(2) RoPE-Commuting Phase Robes
# =============================================================================


class BlockSO2RoPEPhaseRobe:
    """Abelian Block-SO(2) orthogonal robe commuting identically with RoPE / YaRN (`V9-M11`)."""

    def __init__(self, angles: np.ndarray) -> None:
        th = _as_finite_f64(angles, "angles").reshape(-1).copy()
        _require(th.size >= 1, "Invalid phase angles")
        th.setflags(write=False)
        self.angles = th
        self.dim = int(2 * th.size)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply `⊕_j R(theta_j)` to `x` of last dimension `2 * n_pairs`."""
        arr = _as_finite_f64(x, "x")
        _require(arr.ndim >= 1 and arr.shape[-1] == self.dim, f"Expected ndim >= 1 and last dim {self.dim}, got shape {arr.shape}")
        c = np.cos(self.angles)
        s = np.sin(self.angles)
        x0 = arr[..., 0::2]
        x1 = arr[..., 1::2]
        out = np.empty_like(arr)
        out[..., 0::2] = c * x0 - s * x1
        out[..., 1::2] = s * x0 + c * x1
        _require(bool(np.all(np.isfinite(out))), "BlockSO2RoPEPhaseRobe.apply overflowed float64.")
        return out

    def inverse(self) -> "BlockSO2RoPEPhaseRobe":
        return BlockSO2RoPEPhaseRobe(-self.angles)

    def compose(self, other: "BlockSO2RoPEPhaseRobe") -> "BlockSO2RoPEPhaseRobe":
        _require(self.angles.shape == other.angles.shape, "Angle shape mismatch")
        return BlockSO2RoPEPhaseRobe(self.angles + other.angles)

    @staticmethod
    def apply_rope(x: np.ndarray, pos: int, freqs: np.ndarray) -> np.ndarray:
        p = require_strict_int(pos, "pos")
        pf = require_finite_float(p, "pos")
        fr = _as_finite_f64(freqs, "freqs")
        with np.errstate(over="ignore", invalid="ignore"):
            angles = pf * fr
        _require(bool(np.all(np.isfinite(angles))), "pos * freqs overflowed float64.")
        return BlockSO2RoPEPhaseRobe(angles).apply(x)


# =============================================================================
# V9-M12: Multimodal Modality-Keyed Conjugate Robe & Post-QK-Norm Phase Guard
# =============================================================================


class MultimodalQKNormGuard:
    """Modality-keyed conjugate intertwiner + unit-norm-preserving post-QK-Norm phase robe (`V9-M12`)."""

    def __init__(self, modality_gammas: Dict[str, np.ndarray]) -> None:
        _require(len(modality_gammas) >= 1, "Provide at least one modality gamma vector")
        self._gammas: Dict[str, np.ndarray] = {}
        for mod, g in modality_gammas.items():
            gv = _as_finite_f64(g, f"gamma[{mod}]").reshape(-1).copy()
            _require(
                gv.size >= 2 and bool(np.all(np.abs(gv) > 1e-9)),
                f"Invalid gamma for {mod}",
            )
            gv.setflags(write=False)
            self._gammas[str(mod)] = gv

    def apply_modality_conjugate_robe(self, modality: str, x: np.ndarray, u_unit: np.ndarray) -> np.ndarray:
        g = self._gammas[str(modality)]
        u_raw = _as_finite_f64(u_unit, "u_unit")
        _require(u_raw.ndim == 1 and u_raw.shape == g.shape, f"u_unit shape {u_raw.shape} != gamma shape {g.shape}")
        u = u_raw
        # Scaled L2 normalization avoids overflow on large finite u (e.g. [1e200, 1e200], R2B-F01)
        u_max = float(np.max(np.abs(u))) if u.size > 0 else 0.0
        _require(u_max > 0.0, "Householder reflection vector u must be nonzero")
        u_scaled = u / u_max
        nu = float(np.linalg.norm(u_scaled))
        _require(u_max > 1e-12 or (u_max * nu) > 1e-12, "Householder reflection vector u must have norm > 1e-12 to preserve involution H_u^2 = I")
        u = u_scaled / nu
        xv = _as_finite_f64(x, "x")
        _require(xv.ndim >= 1 and xv.shape[-1] == g.size, f"Expected x last dim {g.size}, got shape {xv.shape}")
        # Overflow-safe homogeneous rescaling: Gamma H_u Gamma^{-1} x = x_max * (g_s H_u g_s^{-1} (x / x_max))
        g_max = float(np.max(np.abs(g)))
        g_s = g / g_max
        x_max = np.max(np.abs(xv), axis=-1, keepdims=True)
        x_safe = np.where(x_max > 0.0, x_max, 1.0)
        x_s = xv / x_safe
        scaled = x_s / g_s
        proj = np.sum(scaled * u, axis=-1, keepdims=True)
        reflected = scaled - 2.0 * proj * u
        out = (reflected * g_s) * x_safe
        _require(bool(np.all(np.isfinite(out))), "MultimodalQKNormGuard.apply_modality_conjugate_robe overflowed float64.")
        return out

    @staticmethod
    def qknorm_then_phase_robe(q: np.ndarray, phase_robe: BlockSO2RoPEPhaseRobe, eps: float = 1e-12) -> np.ndarray:
        """Post-QK-Norm Block-SO(2) phase robe avoids radial annihilation & overflow/underflow (`V9-M12`, R2B-F01/R3B-F08)."""
        eps_f = require_finite_float(eps, "eps", min_value=0.0)
        qv = _as_finite_f64(q, "q")
        # Joint scale = max(||q||_inf, sqrt(eps)) eliminates BOTH large-q overflow AND tiny-q inv_s^2 overflow/NaN (R3B-F08)
        s_eps = math.sqrt(eps_f)
        q_max = np.max(np.abs(qv), axis=-1, keepdims=True)
        scale = np.maximum(q_max, s_eps)
        _require(bool(np.all(scale > 0.0)), "Cannot normalize zero query vector with eps == 0.0")
        qs = qv / scale
        es = s_eps / scale
        q_normed = qs / np.sqrt(np.sum(qs * qs, axis=-1, keepdims=True) + es * es)
        return phase_robe.apply(q_normed)


# =============================================================================
# V9-M14: MXFP4 / NVFP4 Shared-Exponent Slack Cert & Dual-Path Sidecar
# =============================================================================


class MXFP4DualPathSidecar:
    """Frozen MXFP4/NVFP4 base blocks + parallel Exact-Z residual sidecar (`DelSHA == 0`, `V9-M14`)."""

    def __init__(self, base_weights: np.ndarray, *, block_size: int = 32) -> None:
        self.block_size = require_strict_int(block_size, "block_size", min_value=1)
        w = _as_finite_f64(base_weights, "base_weights").reshape(-1)
        _require(w.size >= self.block_size and w.size % self.block_size == 0, "Weight len must be multiple of block_size")
        base_canon = np.ascontiguousarray(np.where(w == 0.0, 0.0, w), dtype="<f8")
        base_canon.setflags(write=False)
        self._base_frozen = base_canon
        self._base_sha = hashlib.sha256(self._base_frozen.tobytes()).hexdigest()
        self._skills: Dict[str, np.ndarray] = {}
        self._tombstones: Set[str] = set()

    @property
    def base_sha256(self) -> str:
        return self._base_sha

    def block_exponent_slack(self, block_idx: int) -> float:
        """Exact OCP MXFP4 (E2M1 max=6.0) headroom before an E8M0 shared exponent bump (`V9-M14`, R2B-F03)."""
        if isinstance(block_idx, bool) or not isinstance(block_idx, int):
            raise ValueError(f"block_idx must be an integer, got {block_idx!r}")
        n_blocks = self._base_frozen.size // self.block_size
        _require(0 <= block_idx < n_blocks, f"block_idx {block_idx} out of range [0, {n_blocks})")
        s = block_idx * self.block_size
        blk = self._base_frozen[s : s + self.block_size]
        amax = float(np.max(np.abs(blk)))
        if amax <= 0.0:
            return 0.0
        # Exact dyadic frexp binade ceiling for (6 * 2^(e-1), 6 * 2^e]: zero log2 rounding & overflow/subnormal safe (R2B-F03/R3B-F08/R4B-F05)
        m, p = math.frexp(amax)
        if m > 0.75 and p >= 1024:
            # Exact finite headroom 6*2^1022 - amax = 2*(0.75*2^1024 - 0.5*amax) without overflow (R4B-F05)
            return max(0.0, 2.0 * (math.ldexp(0.75, 1024) - 0.5 * amax))
        if p <= -1073 and m <= 0.75:
            return 0.0
        exp_ceil = math.ldexp(0.75 if m <= 0.75 else 1.5, p)
        return max(0.0, exp_ceil - amax)

    def enroll_skill(self, skill_id: str, delta_z_i64: np.ndarray) -> bool:
        sid = str(skill_id)
        if sid in self._tombstones or sid in self._skills:
            return False
        if isinstance(delta_z_i64, np.ma.MaskedArray):
            raise ValueError("delta_z_i64 must not be a MaskedArray")

        def _reject_bools_deep(obj: object) -> None:
            if isinstance(obj, (str, bytes, bytearray, memoryview)):
                raise ValueError(f"delta_z_i64 must be integer, not {type(obj).__name__}")
            if isinstance(obj, (bool, np.bool_)):
                raise ValueError("delta_z_i64 must be integer, not boolean")
            if isinstance(obj, np.ndarray):
                if obj.dtype == np.bool_:
                    raise ValueError("delta_z_i64 must be integer, not boolean")
                if obj.dtype == object:
                    for it in obj.flat:
                        _reject_bools_deep(it)
                return
            if isinstance(obj, (list, tuple)):
                for it in obj:
                    _reject_bools_deep(it)

        _reject_bools_deep(delta_z_i64)
        raw_dz = np.asarray(delta_z_i64)
        if raw_dz.dtype == np.bool_ or not np.issubdtype(raw_dz.dtype, np.integer):
            raise ValueError(f"delta_z_i64 must have integer dtype, got {raw_dz.dtype}")
        if raw_dz.dtype == np.uint64 and raw_dz.size > 0 and int(np.max(raw_dz)) >= (1 << 63):
            raise ValueError("uint64 delta_z_i64 >= 2^63 cannot be cast to signed int64 without wraparound")
        dz = np.ascontiguousarray(raw_dz, dtype=np.int64).reshape(-1).copy()
        _require(dz.shape == self._base_frozen.shape, "Skill delta shape mismatch")
        dz.setflags(write=False)
        self._skills[sid] = dz
        return True

    def excise_skill(self, skill_id: str) -> bool:
        sid = str(skill_id)
        self._tombstones.add(sid)
        return self._skills.pop(sid, None) is not None

    def _exact_accumulated_py(self) -> List[int]:
        """Exact arbitrary-precision integer sum across live skills (zero int64 wraparound, C02-F03!)."""
        n = int(self._base_frozen.size)
        acc = [0] * n
        for sid in sorted(self._skills.keys()):
            arr = self._skills[sid]
            for i in range(n):
                acc[i] += int(arr[i])
        return acc

    def effective_weights(self, *, quantum_bits: int = 12) -> np.ndarray:
        """Dual-path sum: base blocks remain 100% untouched; Exact-Z sum adds cleanly without int64 wrap."""
        qb = require_strict_int(quantum_bits, "quantum_bits", min_value=0, max_value=64)
        acc_py = self._exact_accumulated_py()
        scale = float(1 << qb)
        deltas = np.array([float(v) / scale for v in acc_py], dtype=np.float64)
        out = self._base_frozen + deltas
        _require(bool(np.all(np.isfinite(out))), "MXFP4DualPathSidecar.effective_weights overflowed float64.")
        return out

    def sidecar_digest(self) -> str:
        """Canonical `D_serve` digest (Hot == Cold, length-framed over block_size, base, exact sum & live skills)."""
        acc_py = self._exact_accumulated_py()
        h = hashlib.sha256()
        h.update(b"mxfp4_dual_path_v9_framed|")
        h.update(int(self.block_size).to_bytes(8, "big"))
        h.update(len(self._base_frozen.tobytes()).to_bytes(8, "big"))
        h.update(self._base_frozen.tobytes())
        acc_bytes = ",".join(str(v) for v in acc_py).encode("ascii")
        h.update(len(acc_bytes).to_bytes(8, "big"))
        h.update(acc_bytes)
        h.update(len(self._skills).to_bytes(8, "big"))
        for sid in sorted(self._skills.keys()):
            sb = sid.encode("utf-8")
            db = np.ascontiguousarray(self._skills[sid], dtype="<i8").tobytes()
            h.update(len(sb).to_bytes(8, "big"))
            h.update(sb)
            h.update(len(db).to_bytes(8, "big"))
            h.update(db)
        return h.hexdigest()

    def audit_digest(self) -> str:
        """Full `D_audit` digest binding `sidecar_digest()` plus sticky C* tombstones."""
        h = hashlib.sha256()
        h.update(b"mxfp4_dual_path_v9_audit|")
        h.update(self.sidecar_digest().encode("ascii"))
        h.update(len(self._tombstones).to_bytes(8, "big"))
        for tid in sorted(self._tombstones):
            tb = tid.encode("utf-8")
            h.update(len(tb).to_bytes(8, "big"))
            h.update(tb)
        return h.hexdigest()


# =============================================================================
# V9-M16: Zero-AllReduce TP-Local Block-Diagonal Conjugate Householder Robes
# =============================================================================


class TPLocalConjugateRobe:
    """Zero-AllReduce TP=P block-diagonal conjugate Householder intertwiner (`V9-M16`)."""

    def __init__(self, gamma: np.ndarray, shard_vectors: Sequence[np.ndarray]) -> None:
        g = _as_finite_f64(gamma, "gamma").reshape(-1).copy()
        p = len(shard_vectors)
        _require(p >= 1 and g.size >= p and g.size % p == 0, "gamma size must be >= p and divide evenly across TP ranks")
        _require(bool(np.all(np.abs(g) > 1e-9)), "gamma must be finite with |gamma_i| > 1e-9")
        g.setflags(write=False)
        self.tp_world = p
        self.shard_dim = g.size // p
        self.gamma = g
        self._u_shards: List[np.ndarray] = []
        for r, vec in enumerate(shard_vectors):
            v = _as_finite_f64(vec, f"shard_vectors[{r}]").reshape(self.shard_dim)
            v_max = float(np.max(np.abs(v))) if v.size > 0 else 0.0
            _require(v_max > 0.0, f"Zero Householder vector on TP rank {r}")
            v_scaled = v / v_max
            nv = float(np.linalg.norm(v_scaled))
            _require(v_max > 1e-12 or (v_max * nv) > 1e-12, f"Zero Householder vector on TP rank {r}")
            u_r = (v_scaled / nv).copy()
            u_r.setflags(write=False)
            self._u_shards.append(u_r)

    def apply_tp_local(self, x: np.ndarray) -> np.ndarray:
        """Apply shard-local `Gamma_r H_{u_r} Gamma_r^{-1}` with ZERO cross-rank AllReduce!"""
        xv = _as_finite_f64(x, "x")
        _require(xv.ndim >= 1 and xv.shape[-1] == self.gamma.size, f"Expected last dim {self.gamma.size}, got shape {xv.shape}")
        out = np.empty_like(xv)
        for r in range(self.tp_world):
            lo = r * self.shard_dim
            hi = lo + self.shard_dim
            gr = self.gamma[lo:hi]
            ur = self._u_shards[r]
            xr = xv[..., lo:hi]
            g_max = float(np.max(np.abs(gr)))
            gr_s = gr / g_max
            x_max = np.max(np.abs(xr), axis=-1, keepdims=True)
            x_safe = np.where(x_max > 0.0, x_max, 1.0)
            sr = (xr / x_safe) / gr_s
            proj = np.sum(sr * ur, axis=-1, keepdims=True)
            out[..., lo:hi] = ((sr - 2.0 * proj * ur) * gr_s) * x_safe
        _require(bool(np.all(np.isfinite(out))), "TPLocalConjugateRobe.apply_tp_local overflowed float64.")
        return out


# =============================================================================
# V9-M17 & V9-M18: Speculative Curvature Sync & Transactional Tree-Verify Rollback
# =============================================================================


class SpeculativeCurvatureSyncGate:
    """Computes `V5-M08` softmax-curvature acceptance lower bound `1 - ||delta||_2 / (2*sqrt(2))` (`V9-M17`)."""

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        z = _as_finite_f64(logits, "logits")
        _require(z.size >= 1, "Logits must be non-empty and finite (R3B-F07)")
        m = np.max(z)
        ex = np.exp(z - m)
        return ex / np.sum(ex)

    @classmethod
    def acceptance_rate_exact(cls, draft_logits: np.ndarray, target_logits: np.ndarray) -> float:
        d_arr = _as_finite_f64(draft_logits, "draft_logits")
        t_arr = _as_finite_f64(target_logits, "target_logits")
        _require(
            d_arr.ndim == 1 and t_arr.ndim == 1 and d_arr.shape == t_arr.shape,
            f"draft_logits {d_arr.shape} and target_logits {t_arr.shape} must be matching 1D vocab vectors.",
        )
        q = cls.softmax(d_arr)
        p = cls.softmax(t_arr)
        tv = 0.5 * float(np.sum(np.abs(p - q)))
        if not math.isfinite(tv):
            raise ValueError("Total variation distance is non-finite")
        return max(0.0, min(1.0, 1.0 - tv))

    @staticmethod
    def v5m08_tv_upper_bound(delta_residual: np.ndarray) -> float:
        d = _as_finite_f64(delta_residual, "delta_residual")
        if d.size == 0:
            return 0.0
        m = float(np.max(np.abs(d)))
        if m == 0.0:
            return 0.0
        # Overflow-safe scaled Euclidean norm: (m / (2*sqrt(2))) * ||d / m||_2
        return (m / (2.0 * math.sqrt(2.0))) * float(np.linalg.norm(d / m))

    @staticmethod
    def osc_acceptance_multiplier(delta_residual: np.ndarray) -> float:
        d = _as_finite_f64(delta_residual, "delta_residual")
        if d.size == 0:
            return 1.0
        d_max = float(np.max(d))
        d_min = float(np.min(d))
        osc = d_max - d_min
        if math.isinf(osc):
            return 0.0
        return math.exp(-osc)


class TransactionalSpecTreeVerifier:
    """Per-node transactional speculative tree verification preserving sticky `C*` & `Hot == Cold` (`V9-M18`)."""

    def __init__(self) -> None:
        self._committed_tokens: List[int] = []
        self._committed_cstar: Set[str] = set()

    def verify_and_commit_branch(
        self,
        branch_tokens: Sequence[int],
        branch_node_skills: Sequence[Sequence[str]],
        branch_vetoes: Sequence[bool],
        accepted_len: int,
    ) -> Tuple[List[int], bool]:
        """Stage per-node execution and commit ONLY the accepted prefix; rejected sibling nodes leave 0 trace."""
        _require(len(branch_tokens) == len(branch_node_skills) == len(branch_vetoes), "Branch length mismatch")
        k_acc = require_strict_int(accepted_len, "accepted_len", min_value=0, max_value=len(branch_tokens))
        norm_tokens: List[int] = []
        norm_skills: List[Tuple[str, ...]] = []
        norm_vetoes: List[bool] = []
        for i in range(len(branch_tokens)):
            tok_i = require_strict_int(branch_tokens[i], f"branch_tokens[{i}]")
            sks = branch_node_skills[i]
            if isinstance(sks, (str, bytes, bytearray)):
                raise TypeError(
                    f"branch_node_skills[{i}] must be a sequence of skill IDs, not bare {type(sks).__name__}."
                )
            sk_tup = tuple(str(s) for s in sks)
            v_i = branch_vetoes[i]
            if type(v_i) is not bool:
                raise TypeError(f"branch_vetoes[{i}] must be a literal bool, got {type(v_i).__name__}.")
            norm_tokens.append(tok_i)
            norm_skills.append(sk_tup)
            norm_vetoes.append(v_i)
        # SAFETY veto truncates acceptance immediately (`exact_speculative_veto_invariance`)
        staged_tokens: List[int] = []
        veto_triggered = False
        for i in range(k_acc):
            if any(s in self._committed_cstar for s in norm_skills[i]) or norm_vetoes[i]:
                veto_triggered = True
                break
            staged_tokens.append(norm_tokens[i])
        self._committed_tokens.extend(staged_tokens)
        return staged_tokens, veto_triggered

    def record_tombstone(self, skill_id: str) -> None:
        self._committed_cstar.add(str(skill_id))

    @property
    def committed_tokens(self) -> Tuple[int, ...]:
        return tuple(self._committed_tokens)


__all__ = [
    "MoERouteMarginCertifier",
    "dropless_moe_dispatch",
    "MLASingleSidedAbsorber",
    "StridedSSMCheckpointReplay",
    "BlockSO2RoPEPhaseRobe",
    "MultimodalQKNormGuard",
    "MXFP4DualPathSidecar",
    "TPLocalConjugateRobe",
    "SpeculativeCurvatureSyncGate",
    "TransactionalSpecTreeVerifier",
]
