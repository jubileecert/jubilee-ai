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
import hashlib
import math
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# =============================================================================
# V9-M07 & V9-M08: Sparse-MoE Margin Certificate & Dropless Tenant Isolation
# =============================================================================


class MoERouteMarginCertifier:
    """Certifies exact top-k route stability under `gap > 2*(e_delta + e_round)` (`V9-M07`)."""

    @staticmethod
    def topk_gap(logits: np.ndarray, k: int) -> float:
        g = np.asarray(logits, dtype=np.float64).reshape(-1)
        _require(1 <= k < g.size, "Require 1 <= k < num_experts")
        _require(bool(np.all(np.isfinite(g))), "MoE logits must be finite")
        s = np.sort(g)[::-1]
        return float(s[k - 1] - s[k])

    @classmethod
    def route_certified(cls, logits: np.ndarray, k: int, *, e_delta: float, e_round: float = 0.0) -> bool:
        _require(
            math.isfinite(e_delta) and e_delta >= 0.0 and math.isfinite(e_round) and e_round >= 0.0,
            "Perturbation bounds must be finite and >= 0",
        )
        return cls.topk_gap(logits, k) > 2.0 * (float(e_delta) + float(e_round))


def dropless_moe_dispatch(
    batch_tokens: np.ndarray,
    router_weights: np.ndarray,
    expert_fns: Sequence[Callable[[np.ndarray], np.ndarray]],
    *,
    top_k: int = 2,
) -> np.ndarray:
    """Dropless token-choice MoE dispatch (`B=N == B=1`, zero cross-tenant bleed, `V9-M08`)."""
    x = np.asarray(batch_tokens, dtype=np.float64)
    w_r = np.asarray(router_weights, dtype=np.float64)
    _require(x.ndim == 2 and w_r.ndim == 2 and w_r.shape[0] == x.shape[1], "Invalid MoE shapes")
    _require(bool(np.all(np.isfinite(x))) and bool(np.all(np.isfinite(w_r))), "MoE inputs and router_weights must be finite (R3B-F07)")
    n_exp = w_r.shape[1]
    _require(len(expert_fns) == n_exp and 1 <= top_k <= n_exp, "Invalid expert_fns or top_k")

    out = np.zeros_like(x)
    for i in range(x.shape[0]):
        xi = x[i]
        scores = xi @ w_r
        _require(bool(np.all(np.isfinite(scores))), "MoE router scores overflowed to non-finite values (R4B-F03)")
        # Canonical deterministic tie-break on expert index
        order = sorted(range(n_exp), key=lambda e: (-float(scores[e]), e))
        chosen = order[:top_k]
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
        self.w_dkv = np.asarray(w_dkv, dtype=np.float64)  # (d_lat, d_model)
        self.w_uk = np.asarray(w_uk, dtype=np.float64)    # (d_head, d_lat)
        self.w_uq = np.asarray(w_uq, dtype=np.float64)    # (d_head, d_model)

    def compress_latent_kv(self, x_tokens: np.ndarray) -> np.ndarray:
        """Frozen latent KV compression (`DelSHA == 0` under read-side skill enroll/excise!)."""
        return np.asarray(x_tokens, dtype=np.float64) @ self.w_dkv.T

    def absorbed_attention_scores(
        self,
        q_token: np.ndarray,
        latent_cache: np.ndarray,
        *,
        delta_w_uq: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute exact scores `(q (W_UQ + dW_UQ)^T W_UK) c_t^T` with untouched `latent_cache`."""
        w_eff = self.w_uq if delta_w_uq is None else (self.w_uq + np.asarray(delta_w_uq, dtype=np.float64))
        w_abs = self.w_uk.T @ w_eff  # (d_lat, d_model)
        q_lat = np.asarray(q_token, dtype=np.float64) @ w_abs.T
        return q_lat @ np.asarray(latent_cache, dtype=np.float64).T


# =============================================================================
# V9-M10: Hybrid Selective-SSM + Causal Conv1D Strided Checkpoint Replay
# =============================================================================


class StridedSSMCheckpointReplay:
    """Exact `Hot == Cold` selective-SSM + Conv1D excision via strided prefix checkpoints (`V9-M10`)."""

    def __init__(self, state_dim: int, conv_width: int = 4, *, stride: int = 8) -> None:
        _require(state_dim >= 1 and conv_width >= 1 and stride >= 1, "Invalid SSM params")
        self.state_dim = int(state_dim)
        self.conv_width = int(conv_width)
        self.stride = int(stride)
        self._checkpoints: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def run_sequence(
        self,
        inputs: np.ndarray,
        step_deltas: Sequence[Optional[np.ndarray]],
        *,
        start_t: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run selective recurrence `h_t = a_t * h_{t-1} + u_t` + causal Conv1D tap buffer."""
        xs = np.asarray(inputs, dtype=np.float64)
        _require(xs.ndim == 2 and xs.shape[1] == self.state_dim, "Invalid SSM inputs")
        _require(bool(np.all(np.isfinite(xs))), "SSM inputs must be finite")
        _require(0 <= int(start_t) <= xs.shape[0], "start_t out of range")
        if start_t == 0:
            h = np.zeros(self.state_dim, dtype=np.float64)
            conv_buf = np.zeros((self.conv_width, self.state_dim), dtype=np.float64)
            staged_checkpoints: Dict[int, Tuple[np.ndarray, np.ndarray]] = {0: (h.copy(), conv_buf.copy())}
        else:
            ckpt_t = max(t for t in self._checkpoints if t <= start_t)
            h, conv_buf = self._checkpoints[ckpt_t]
            h = h.copy()
            conv_buf = conv_buf.copy()
            # Purge all stale checkpoints past ckpt_t so excised future deltas can NEVER resurrect (C02-F06!)
            staged_checkpoints = {t: v for t, v in self._checkpoints.items() if t <= ckpt_t}
            start_t = ckpt_t

        for t in range(start_t, xs.shape[0]):
            u = xs[t].copy()
            if t < len(step_deltas) and step_deltas[t] is not None:
                dt = np.asarray(step_deltas[t], dtype=np.float64)
                _require(bool(np.all(np.isfinite(dt))), "SSM step_deltas must be finite (R3B-F07)")
                u = u + dt
                _require(bool(np.all(np.isfinite(u))), "SSM input + step_delta overflowed float64 (R4B-F03)")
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
                staged_checkpoints[t + 1] = (h.copy(), conv_buf.copy())
        self._checkpoints = staged_checkpoints
        return h, conv_buf


# =============================================================================
# V9-M11: Abelian Block-SO(2) RoPE-Commuting Phase Robes
# =============================================================================


class BlockSO2RoPEPhaseRobe:
    """Abelian Block-SO(2) orthogonal robe commuting identically with RoPE / YaRN (`V9-M11`)."""

    def __init__(self, angles: np.ndarray) -> None:
        th = np.asarray(angles, dtype=np.float64).reshape(-1)
        _require(th.size >= 1 and bool(np.all(np.isfinite(th))), "Invalid phase angles")
        self.angles = th.copy()
        self.dim = int(2 * th.size)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply `⊕_j R(theta_j)` to `x` of last dimension `2 * n_pairs`."""
        arr = np.asarray(x, dtype=np.float64)
        _require(arr.shape[-1] == self.dim, f"Expected last dim {self.dim}, got {arr.shape[-1]}")
        c = np.cos(self.angles)
        s = np.sin(self.angles)
        x0 = arr[..., 0::2]
        x1 = arr[..., 1::2]
        out = np.empty_like(arr)
        out[..., 0::2] = c * x0 - s * x1
        out[..., 1::2] = s * x0 + c * x1
        return out

    def inverse(self) -> "BlockSO2RoPEPhaseRobe":
        return BlockSO2RoPEPhaseRobe(-self.angles)

    def compose(self, other: "BlockSO2RoPEPhaseRobe") -> "BlockSO2RoPEPhaseRobe":
        _require(self.angles.shape == other.angles.shape, "Angle shape mismatch")
        return BlockSO2RoPEPhaseRobe(self.angles + other.angles)

    @staticmethod
    def apply_rope(x: np.ndarray, pos: int, freqs: np.ndarray) -> np.ndarray:
        return BlockSO2RoPEPhaseRobe(float(pos) * np.asarray(freqs, dtype=np.float64)).apply(x)


# =============================================================================
# V9-M12: Multimodal Modality-Keyed Conjugate Robe & Post-QK-Norm Phase Guard
# =============================================================================


class MultimodalQKNormGuard:
    """Modality-keyed conjugate intertwiner + unit-norm-preserving post-QK-Norm phase robe (`V9-M12`)."""

    def __init__(self, modality_gammas: Dict[str, np.ndarray]) -> None:
        _require(len(modality_gammas) >= 1, "Provide at least one modality gamma vector")
        self._gammas: Dict[str, np.ndarray] = {}
        for mod, g in modality_gammas.items():
            gv = np.asarray(g, dtype=np.float64).reshape(-1)
            _require(
                gv.size >= 2 and bool(np.all(np.isfinite(gv))) and bool(np.all(np.abs(gv) > 1e-9)),
                f"Invalid gamma for {mod}",
            )
            self._gammas[str(mod)] = gv.copy()

    def apply_modality_conjugate_robe(self, modality: str, x: np.ndarray, u_unit: np.ndarray) -> np.ndarray:
        g = self._gammas[str(modality)]
        u = np.asarray(u_unit, dtype=np.float64).reshape(-1)
        _require(bool(np.all(np.isfinite(u))), "Householder reflection vector u must be finite")
        # Scaled L2 normalization avoids overflow on large finite u (e.g. [1e200, 1e200], R2B-F01)
        u_max = float(np.max(np.abs(u))) if u.size > 0 else 0.0
        _require(u_max > 0.0, "Householder reflection vector u must be nonzero")
        u_scaled = u / u_max
        nu = float(np.linalg.norm(u_scaled))
        _require(u_max > 1e-12 or (u_max * nu) > 1e-12, "Householder reflection vector u must have norm > 1e-12 to preserve involution H_u^2 = I")
        u = u_scaled / nu
        xv = np.asarray(x, dtype=np.float64)
        # Gamma H_u Gamma^{-1} x
        scaled = xv / g
        proj = np.sum(scaled * u, axis=-1, keepdims=True)
        reflected = scaled - 2.0 * proj * u
        return reflected * g

    @staticmethod
    def qknorm_then_phase_robe(q: np.ndarray, phase_robe: BlockSO2RoPEPhaseRobe, eps: float = 1e-12) -> np.ndarray:
        """Post-QK-Norm Block-SO(2) phase robe avoids radial annihilation & overflow/underflow (`V9-M12`, R2B-F01/R3B-F08)."""
        if isinstance(eps, (bool, np.bool_)) or not math.isfinite(float(eps)) or float(eps) < 0.0:
            raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
        eps_f = float(eps)
        qv = np.asarray(q, dtype=np.float64)
        _require(bool(np.all(np.isfinite(qv))), "Query tensor q must be finite")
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
        _require(
            not isinstance(block_size, bool) and isinstance(block_size, int) and block_size >= 1,
            f"block_size must be a positive integer, got {block_size!r}",
        )
        w = np.asarray(base_weights, dtype=np.float64).reshape(-1)
        _require(bool(np.all(np.isfinite(w))), "base_weights must be finite")
        _require(w.size >= block_size and w.size % block_size == 0, "Weight len must be multiple of block_size")
        self.block_size = int(block_size)
        self._base_frozen = w.copy()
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
        if sid in self._tombstones:
            return False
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
        dz = np.asarray(raw_dz, dtype=np.int64).reshape(-1)
        _require(dz.shape == self._base_frozen.shape, "Skill delta shape mismatch")
        self._skills[sid] = dz.copy()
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
        acc_py = self._exact_accumulated_py()
        scale = float(1 << int(quantum_bits))
        return self._base_frozen + np.array([float(v) / scale for v in acc_py], dtype=np.float64)

    def sidecar_digest(self) -> str:
        acc_py = self._exact_accumulated_py()
        h = hashlib.sha256()
        h.update(b"mxfp4_dual_path_v9_exact|")
        h.update(self._base_frozen.tobytes())
        h.update(b"|")
        h.update(",".join(str(v) for v in acc_py).encode("ascii"))
        return h.hexdigest()


# =============================================================================
# V9-M16: Zero-AllReduce TP-Local Block-Diagonal Conjugate Householder Robes
# =============================================================================


class TPLocalConjugateRobe:
    """Zero-AllReduce TP=P block-diagonal conjugate Householder intertwiner (`V9-M16`)."""

    def __init__(self, gamma: np.ndarray, shard_vectors: Sequence[np.ndarray]) -> None:
        g = np.asarray(gamma, dtype=np.float64).reshape(-1)
        p = len(shard_vectors)
        _require(p >= 1 and g.size >= p and g.size % p == 0, "gamma size must be >= p and divide evenly across TP ranks")
        _require(bool(np.all(np.isfinite(g) & (np.abs(g) > 1e-9))), "gamma must be finite with |gamma_i| > 1e-9")
        self.tp_world = p
        self.shard_dim = g.size // p
        self.gamma = g.copy()
        self._u_shards: List[np.ndarray] = []
        for r, vec in enumerate(shard_vectors):
            v = np.asarray(vec, dtype=np.float64).reshape(self.shard_dim)
            _require(bool(np.all(np.isfinite(v))), f"Non-finite Householder vector on TP rank {r}")
            v_max = float(np.max(np.abs(v))) if v.size > 0 else 0.0
            _require(v_max > 0.0, f"Zero Householder vector on TP rank {r}")
            v_scaled = v / v_max
            nv = float(np.linalg.norm(v_scaled))
            _require(v_max > 1e-12 or (v_max * nv) > 1e-12, f"Zero Householder vector on TP rank {r}")
            self._u_shards.append(v_scaled / nv)

    def apply_tp_local(self, x: np.ndarray) -> np.ndarray:
        """Apply shard-local `Gamma_r H_{u_r} Gamma_r^{-1}` with ZERO cross-rank AllReduce!"""
        xv = np.asarray(x, dtype=np.float64)
        out = np.empty_like(xv)
        for r in range(self.tp_world):
            lo = r * self.shard_dim
            hi = lo + self.shard_dim
            gr = self.gamma[lo:hi]
            ur = self._u_shards[r]
            sr = xv[..., lo:hi] / gr
            proj = np.sum(sr * ur, axis=-1, keepdims=True)
            out[..., lo:hi] = (sr - 2.0 * proj * ur) * gr
        return out


# =============================================================================
# V9-M17 & V9-M18: Speculative Curvature Sync & Transactional Tree-Verify Rollback
# =============================================================================


class SpeculativeCurvatureSyncGate:
    """Computes `V5-M08` softmax-curvature acceptance lower bound `1 - ||delta||_2 / (2*sqrt(2))` (`V9-M17`)."""

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64)
        _require(z.size >= 1 and bool(np.all(np.isfinite(z))), "Logits must be non-empty and finite (R3B-F07)")
        m = np.max(z)
        ex = np.exp(z - m)
        return ex / np.sum(ex)

    @classmethod
    def acceptance_rate_exact(cls, draft_logits: np.ndarray, target_logits: np.ndarray) -> float:
        q = cls.softmax(draft_logits)
        p = cls.softmax(target_logits)
        tv = 0.5 * float(np.sum(np.abs(p - q)))
        if not math.isfinite(tv):
            raise ValueError("Total variation distance is non-finite")
        return max(0.0, min(1.0, 1.0 - tv))

    @staticmethod
    def v5m08_tv_upper_bound(delta_residual: np.ndarray) -> float:
        d = np.asarray(delta_residual, dtype=np.float64)
        _require(bool(np.all(np.isfinite(d))), "delta_residual must be finite (R4B-F03)")
        if d.size == 0:
            return 0.0
        m = float(np.max(np.abs(d)))
        if m == 0.0:
            return 0.0
        # Overflow-safe scaled Euclidean norm: (m / (2*sqrt(2))) * ||d / m||_2
        return (m / (2.0 * math.sqrt(2.0))) * float(np.linalg.norm(d / m))

    @staticmethod
    def osc_acceptance_multiplier(delta_residual: np.ndarray) -> float:
        d = np.asarray(delta_residual, dtype=np.float64)
        _require(bool(np.all(np.isfinite(d))), "delta_residual must be finite (R4B-F03)")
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
        k_acc = max(0, min(int(accepted_len), len(branch_tokens)))
        # SAFETY veto truncates acceptance immediately (`exact_speculative_veto_invariance`)
        staged_tokens: List[int] = []
        veto_triggered = False
        for i in range(k_acc):
            if any(str(s) in self._committed_cstar for s in branch_node_skills[i]) or bool(branch_vetoes[i]):
                veto_triggered = True
                break
            staged_tokens.append(int(branch_tokens[i]))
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
