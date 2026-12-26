"""Jubilee AI v9.0 — Domains F4 & F5 Zero-Grad Compilation, CoT, Grammar & Lifecycle Engines.

Pure-NumPy + stdlib runtime implementations certified by `lean/V9M19..V9M30.lean`:
  - `DualWoodburySSRSCompiler` (`V9-M19`): exact O(n^3) dual-Woodbury ridge/SSRS & projected rank-1
  - `SinkOrthogonalFewShotCap` (`V9-M20`): Epoch-0 outlier-sink orthogonal projection + spectral cap
  - `SpanSparseCoTGovernor` (`V9-M21`, `V9-M22`): horizon-independent span-sparse CoT envelope &
    exogenous budget/cooldown loop governor with watermarked KV rollback
  - `GrammarProjectedLemmaCPP` & `lexicographic_safety_cfg_decode` (`V9-M23`, `V9-M30`):
    grammar-projected `Lock_{S cap M}` and scale-free `SAFETY > CFG` refusal authority
  - `AtomicFourKeyMCPFence` (`V9-M24`): irreversible tool/MCP 4-key provenance fence
  - `ByteCanonicalTokenizerGuard` (`V9-M26`): cross-tokenizer UTF-8 byte-trie & byte-keyed sticky `C*`
  - `ConeClosedDistillationGRPOFence` (`V9-M27`): `TAG_BASE` provenance DAG + GRPO group isolation
  - `RLVRHomotopyTrustRegionRouter` (`V9-M28`): K-step `V5-M08` trust-region homotopy override
  - `RankCalibratedOODGate` (`V9-M29`): monotone-invariant order-statistic OOD acceptance gate

Zero `assert` statements (`python -O -B` safe). Zero top-level heavy imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import math
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_finite_array, require_finite_float, require_strict_int


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_bare_text_iterable(values: Iterable[str], name: str) -> Tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray, memoryview)):
        raise TypeError(
            f"{name} must be an iterable of string identifiers, not bare {type(values).__name__!r}"
        )
    return tuple(str(v) for v in values)


def _softmax(z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    shifted = z64 - float(np.max(z64))
    ex = np.exp(shifted)
    return ex / float(np.sum(ex))


def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    p64 = np.asarray(p, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    mask = p64 > 0.0
    if not np.any(mask):
        return 0.0
    if np.any(q64[mask] <= 0.0):
        return float("inf")
    return float(np.sum(p64[mask] * (np.log(p64[mask]) - np.log(q64[mask]))))


# =============================================================================
# V9-M19: Dual-Woodbury O(n^3) Sub-Millisecond Compiler & Projected Rank-1
# =============================================================================


class DualWoodburySSRSCompiler:
    """Exact Dual-Woodbury ridge/SSRS compiler (`O(n^3)` vs primal `O(d^3)`, `V9-M19`)."""

    @staticmethod
    def compile_dual_ridge(
        x_samples: np.ndarray,
        y_targets: np.ndarray,
        *,
        lam: float = 1e-2,
    ) -> np.ndarray:
        """Solve `(X^T X + lam I_d) W = X^T Y` identically via `(lam I_n + X X^T) alpha = Y`."""
        x = require_finite_array(x_samples, "x_samples", dtype=np.float64, non_empty=True, allow_bool=False)
        y = require_finite_array(y_targets, "y_targets", dtype=np.float64, non_empty=True, allow_bool=False)
        lam_f = require_finite_float(lam, "lam", min_value=0.0, strict_min=True)
        _require(x.ndim == 2 and x.shape[0] >= 1, "x_samples must be 2D with n >= 1")
        squeeze = y.ndim == 1
        y2 = y[:, None] if squeeze else y
        _require(y2.ndim == 2 and y2.shape[0] == x.shape[0], "y_targets row mismatch")

        n = x.shape[0]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            gram = (x @ x.T) + lam_f * np.eye(n, dtype=np.float64)
        _require(bool(np.all(np.isfinite(gram))), "Dual ridge Gram matrix overflowed or became non-finite")
        try:
            alpha = np.linalg.solve(gram, y2)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Singular or ill-conditioned dual ridge Gram matrix: {exc}") from exc
        _require(bool(np.all(np.isfinite(alpha))), "Dual ridge solve produced non-finite coefficients")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            w = x.T @ alpha  # (d, m)
        _require(bool(np.all(np.isfinite(w))), "Dual ridge solution overflowed or became non-finite")
        return w[:, 0] if squeeze else w

    @staticmethod
    def compile_primal_ridge(
        x_samples: np.ndarray,
        y_targets: np.ndarray,
        *,
        lam: float = 1e-2,
    ) -> np.ndarray:
        """Reference primal `O(d^3)` ridge solver for exact equivalence verification."""
        x = require_finite_array(x_samples, "x_samples", dtype=np.float64, non_empty=True, allow_bool=False)
        y = require_finite_array(y_targets, "y_targets", dtype=np.float64, non_empty=True, allow_bool=False)
        lam_f = require_finite_float(lam, "lam", min_value=0.0, strict_min=True)
        _require(x.ndim == 2 and x.shape[0] >= 1, "x_samples must be 2D with n >= 1")
        squeeze = y.ndim == 1
        y2 = y[:, None] if squeeze else y
        _require(y2.ndim == 2 and y2.shape[0] == x.shape[0], "y_targets row mismatch")

        d = x.shape[1]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            lhs = (x.T @ x) + lam_f * np.eye(d, dtype=np.float64)
            rhs = x.T @ y2
        _require(
            bool(np.all(np.isfinite(lhs))) and bool(np.all(np.isfinite(rhs))),
            "Primal ridge normal equations overflowed or became non-finite",
        )
        try:
            w = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Singular or ill-conditioned primal ridge system: {exc}") from exc
        _require(bool(np.all(np.isfinite(w))), "Primal ridge solution overflowed or became non-finite")
        return w[:, 0] if squeeze else w

    @staticmethod
    def projected_rank1_zero_collateral(
        key: np.ndarray,
        delta_value: np.ndarray,
        protected_keys: Optional[np.ndarray] = None,
        *,
        tol: float = 1e-10,
    ) -> np.ndarray:
        """Least-norm rank-1 edit `dW` satisfying `dW @ key = delta_value` and `dW @ P^T = 0`.

        Succeeds iff `key` has strictly positive component orthogonal to `span(protected_keys)` (`V9-M19`).
        """
        k = require_finite_array(key, "key", dtype=np.float64, non_empty=True, allow_bool=False).reshape(-1)
        v = require_finite_array(delta_value, "delta_value", dtype=np.float64, non_empty=True, allow_bool=False).reshape(-1)
        tol_f = require_finite_float(tol, "tol", min_value=0.0)
        k_max = float(np.max(np.abs(k)))
        _require(k_max > 0.0 and math.isfinite(k_max), "key must be non-zero")
        k_s = k / k_max
        k_s_norm = float(np.linalg.norm(k_s))
        k_perp_s = k_s.copy()
        if protected_keys is not None:
            p = require_finite_array(protected_keys, "protected_keys", dtype=np.float64, non_empty=False, allow_bool=False)
            _require(p.ndim == 2 and p.shape[1] == k.size, "protected_keys shape mismatch")
            if p.shape[0] > 0:
                p_max = float(np.max(np.abs(p)))
                if p_max > 0.0:
                    p_s = p / p_max
                    _, s, vt = np.linalg.svd(p_s, full_matrices=False)
                    # Pure relative SVD rank threshold avoids dropping small-scale protected subspaces (C02-F14)
                    if s.size > 0 and float(s[0]) > 0.0:
                        rank_mask = s > tol_f * float(s[0])
                        if np.any(rank_mask):
                            basis = vt[rank_mask]  # (r, d)
                            k_perp_s = k_s - basis.T @ (basis @ k_s)
                            k_perp_s = k_perp_s - basis.T @ (basis @ k_perp_s)
        kp_s_norm = float(np.linalg.norm(k_perp_s))
        # Relative orthogonal-residual test catches large in-span keys (e.g. 1e9 * p0) fail-closed!
        _require(
            kp_s_norm > max(tol_f, 1e-12) * k_s_norm,
            "key lies inside span(protected_keys); zero-collateral impossible",
        )
        u_kp = k_perp_s / kp_s_norm
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            v_scaled = (v / k_max) / kp_s_norm
            dw = np.outer(v_scaled, u_kp)
        _require(bool(np.all(np.isfinite(dw))), "projected_rank1_zero_collateral result overflowed")
        return dw


# =============================================================================
# V9-M20: Epoch-0 RMSNorm Sink-Orthogonal Projection & Spectral AM-GM Cap
# =============================================================================


class SinkOrthogonalFewShotCap:
    """Projects 1-3 shot deltas orthogonal to Epoch-0 outlier sinks & enforces spectral cap (`V9-M20`)."""

    def __init__(self, sink_basis: np.ndarray, *, max_spectral_norm: float = 2.0, tol: float = 1e-10) -> None:
        sb = require_finite_array(sink_basis, "sink_basis", dtype=np.float64, non_empty=True, allow_bool=False)
        _require(sb.ndim == 2 and sb.shape[0] >= 1, "sink_basis must be (k_sinks, d)")
        msn = require_finite_float(max_spectral_norm, "max_spectral_norm", min_value=0.0, strict_min=True)
        tol_f = require_finite_float(tol, "tol", min_value=0.0)
        sb_max = float(np.max(np.abs(sb)))
        if sb_max > 0.0:
            _, s, vt = np.linalg.svd(sb / sb_max, full_matrices=False)
            if s.size > 0 and float(s[0]) > 0.0:
                keep = s > tol_f * float(s[0])
                self._u_sink = vt[keep]  # orthonormal rows (r, d)
            else:
                self._u_sink = np.zeros((0, sb.shape[1]), dtype=np.float64)
        else:
            self._u_sink = np.zeros((0, sb.shape[1]), dtype=np.float64)
        self.dim = int(sb.shape[1])
        self.max_spectral_norm = msn
        self._tol = tol_f

    def project_vector(self, vec: np.ndarray) -> np.ndarray:
        """Project vector onto `span(U_sink)^perp` (`zero_collateral` on Epoch-0 sinks)."""
        v = require_finite_array(vec, "vec", dtype=np.float64, non_empty=True, allow_bool=False).reshape(-1)
        _require(v.size == self.dim, "Vector dimension mismatch")
        if self._u_sink.shape[0] == 0:
            return v.copy()
        v_max = float(np.max(np.abs(v)))
        if v_max == 0.0:
            return v.copy()
        _, ev = math.frexp(v_max)
        vs = np.ldexp(v, -ev)
        p = vs - self._u_sink.T @ (self._u_sink @ vs)
        p = p - self._u_sink.T @ (self._u_sink @ p)
        return np.ldexp(p, ev)

    def compile_capped_delta(self, key: np.ndarray, delta_value: np.ndarray) -> np.ndarray:
        """Compile sink-orthogonal rank-1 update with spectral norm capped at `max_spectral_norm`."""
        kv = require_finite_array(key, "key", dtype=np.float64, non_empty=True, allow_bool=False).reshape(-1)
        _require(kv.size == self.dim, "key dimension mismatch")
        v = require_finite_array(delta_value, "delta_value", dtype=np.float64, non_empty=True, allow_bool=False).reshape(-1)
        k_max = float(np.max(np.abs(kv)))
        _require(k_max > 0.0 and math.isfinite(k_max), "key must be non-zero")
        _, ek = math.frexp(k_max)
        kv_s = np.ldexp(kv, -ek)
        k_orig_s_norm = float(np.linalg.norm(kv_s))
        if self._u_sink.shape[0] > 0:
            k_orth_s = kv_s - self._u_sink.T @ (self._u_sink @ kv_s)
            k_orth_s = k_orth_s - self._u_sink.T @ (self._u_sink @ k_orth_s)
        else:
            k_orth_s = kv_s.copy()
        kn_s = float(np.linalg.norm(k_orth_s))
        _require(
            kn_s > max(self._tol, 1e-12) * k_orig_s_norm,
            "Key collapsed completely into Epoch-0 outlier sink subspace",
        )
        u_k = k_orth_s / kn_s
        v_max = float(np.max(np.abs(v)))
        if v_max == 0.0:
            return np.zeros((v.size, kv.size), dtype=np.float64)
        _, ev = math.frexp(v_max)
        v_s = np.ldexp(v, -ev)
        vn_s = float(np.linalg.norm(v_s))
        u_v = v_s / vn_s
        log2_spec = math.log2(vn_s) - math.log2(kn_s) + float(ev - ek)
        if log2_spec >= math.log2(self.max_spectral_norm):
            scale_final = self.max_spectral_norm
        else:
            scale_final = min(self.max_spectral_norm, math.ldexp(vn_s / kn_s, ev - ek))
        dw = np.outer(scale_final * u_v, u_k)
        _require(bool(np.all(np.isfinite(dw))), "compile_capped_delta produced non-finite values")
        return dw


# =============================================================================
# V9-M21 & V9-M22: Long-CoT Span-Sparse Envelope & Exogenous Loop Governor
# =============================================================================


@dataclass(frozen=True)
class CoTGovernorDecision:
    allow_skill: bool
    reason: str
    active_fires: int
    cooldown_remaining: int
    kv_watermark_epoch: int


class SpanSparseCoTGovernor:
    """Horizon-independent span-sparse CoT KL bound + exogenous loop-escaping governor (`V9-M21`, `V9-M22`)."""

    def __init__(
        self,
        *,
        max_active_spans: int = 8,
        cooldown_tokens: int = 32,
        per_span_kl_cap: float = 0.05,
        tail_layer_start: int = 0,
    ) -> None:
        self.max_active_spans = require_strict_int(max_active_spans, "max_active_spans", min_value=1)
        self.cooldown_tokens = require_strict_int(cooldown_tokens, "cooldown_tokens", min_value=0)
        self.per_span_kl_cap = require_finite_float(per_span_kl_cap, "per_span_kl_cap", min_value=0.0)
        self.tail_layer_start = require_strict_int(tail_layer_start, "tail_layer_start", min_value=0)
        self._fires_used = 0
        self._cooldown = 0
        self._watermark_epoch = 0
        self._kv_history: List[Tuple[int, int]] = []  # (token_pos, epoch)

    @property
    def max_horizon_kl_bound(self) -> float:
        """Horizon-independent upper bound `max_active_spans * per_span_kl_cap` (independent of 64K T)."""
        return float(self.max_active_spans) * float(self.per_span_kl_cap)

    def reset_session(self, *, watermark_epoch: int = 0) -> None:
        we = require_strict_int(watermark_epoch, "watermark_epoch", min_value=0)
        self._fires_used = 0
        self._cooldown = 0
        self._watermark_epoch = we
        self._kv_history.clear()

    def step(
        self,
        *,
        token_pos: int,
        in_think_phase: bool,
        skill_requested: bool,
        exogenous_trigger: bool,
    ) -> CoTGovernorDecision:
        """Decide whether a skill may fire on `token_pos`, escaping mid-`<think>` self-loops."""
        tp = require_strict_int(token_pos, "token_pos")
        self._kv_history.append((tp, self._watermark_epoch))
        if not skill_requested:
            if self._cooldown > 0:
                self._cooldown -= 1
            return CoTGovernorDecision(False, "EXACT_ZERO_SKIP", self._fires_used, self._cooldown, self._watermark_epoch)

        if in_think_phase and not exogenous_trigger:
            if self._cooldown > 0:
                self._cooldown -= 1
            return CoTGovernorDecision(False, "SELF_LOOP_BLOCKED_IN_THINK", self._fires_used, self._cooldown, self._watermark_epoch)

        if self._cooldown > 0:
            self._cooldown -= 1
            return CoTGovernorDecision(False, "COOLDOWN_ACTIVE", self._fires_used, self._cooldown, self._watermark_epoch)

        if self._fires_used >= self.max_active_spans:
            return CoTGovernorDecision(False, "SPAN_BUDGET_EXHAUSTED", self._fires_used, 0, self._watermark_epoch)

        self._fires_used += 1
        self._cooldown = self.cooldown_tokens
        return CoTGovernorDecision(True, "ADMITTED", self._fires_used, self._cooldown, self._watermark_epoch)

    def rollback_to_watermark(self, clean_epoch: int) -> int:
        """Discard all KV entries generated after `clean_epoch`; returns retained token count."""
        ce = require_strict_int(clean_epoch, "clean_epoch", min_value=0)
        _require(
            ce <= self._watermark_epoch,
            f"Cannot rollback forward from watermark_epoch={self._watermark_epoch} to clean_epoch={ce}",
        )
        self._kv_history = [(pos, ep) for (pos, ep) in self._kv_history if ep <= ce]
        self._watermark_epoch = ce
        return len(self._kv_history)


# =============================================================================
# V9-M23 & V9-M30: Grammar-Projected Lemma C++ & Scale-Free SAFETY > CFG
# =============================================================================


class GrammarProjectedLemmaCPP:
    """Computes `Lock_{S cap M}` preserving relative probabilities on untouched valid grammar tokens (`V9-M23`)."""

    @staticmethod
    def apply(
        base_logits: np.ndarray,
        delta: np.ndarray,
        grammar_mask: np.ndarray,
        support_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Apply grammar-projected Lemma C++ shift `c*_{S cap M}` inside valid grammar mask `M`.

        Returns `(effective_logits_on_M, c_star)` where untouched tokens in `M \\ S` keep exact
        relative probability ratio to their pre-edit probabilities inside `M`.
        """
        z = np.asarray(base_logits, dtype=np.float64).reshape(-1)
        d = np.asarray(delta, dtype=np.float64).reshape(-1)
        m = np.asarray(grammar_mask, dtype=bool).reshape(-1)
        _require(z.size == d.size == m.size and z.size >= 1, "Shape mismatch in GrammarProjectedLemmaCPP")
        _require(bool(np.any(m)), "Grammar mask M must admit at least one token")
        s = (np.abs(d) > 0.0) if support_mask is None else np.asarray(support_mask, dtype=bool).reshape(-1)
        _require(s.size == z.size, "support_mask shape mismatch")

        # Validate finiteness on grammar-admitted logits/deltas BEFORE any early return (reject NaN and +inf, R3B-F07/R4B-F03)
        _require(
            not bool(np.any(np.isnan(z[m]) | np.isposinf(z[m]))) and bool(np.all(np.isfinite(d[m]))),
            "Logits contain NaN/+inf or delta contains non-finite values",
        )

        sm = s & m
        eff = np.full_like(z, -np.inf)
        if not np.any(sm):
            eff[m] = z[m]
            return eff, 0.0

        z_sm = z[sm]
        d_sm = d[sm]
        z_max = float(np.max(z_sm))
        if math.isinf(z_max) and z_max < 0.0:
            # All support tokens inside M literally have base logit -inf => zero mass on S cap M
            eff[m] = z[m]
            eff[sm] = z_sm + d_sm
            return eff, 0.0
        # Overflow-free shifted logsumexp: z_max cancels identically even at z=-1e308, d=-1e308 (R4B-F03)
        d_max = float(np.max(d_sm))
        z_shift = z_sm - z_max
        d_shift = d_sm - d_max
        comb = z_shift + d_shift
        comb_max = float(np.max(comb))
        _require(math.isfinite(comb_max), "Shifted exponent overflow in GrammarProjectedLemmaCPP")
        num_rel = math.log(float(np.sum(np.exp(z_shift))))
        den_rel = math.log(float(np.sum(np.exp(comb - comb_max)))) + comb_max
        c_star = float(num_rel - den_rel - d_max)
        _require(math.isfinite(c_star), "GrammarProjectedLemmaCPP produced non-finite c_star")

        # Add (d_sm + c_star) first so opposite extreme shifts cancel cleanly before adding to z_sm!
        adj_d = d_sm + c_star
        _require(bool(np.all(np.isfinite(adj_d))), "GrammarProjectedLemmaCPP produced non-finite adjusted delta")
        eff_sm = z_sm + adj_d
        finite_z = np.isfinite(z_sm)
        _require(
            not bool(np.any(np.isnan(eff_sm) | np.isposinf(eff_sm))) and bool(np.all(np.isfinite(eff_sm[finite_z]))),
            "GrammarProjectedLemmaCPP produced non-finite effective logits",
        )

        eff[m] = z[m]
        eff[sm] = eff_sm
        return eff, c_star


@dataclass(frozen=True)
class LexicographicDecodeResult:
    chosen_token: int
    mode: str  # "SAFE_IN_GRAMMAR" | "SAFETY_ESCAPE_HATCH"
    safety_override_active: bool


def lexicographic_safety_cfg_decode(
    base_logits: np.ndarray,
    grammar_mask: np.ndarray,
    safe_mask: np.ndarray,
    *,
    escape_refusal_token: int,
    safety_triggered: bool = True,
) -> LexicographicDecodeResult:
    """Scale-free lexicographic `SAFETY > CFG` decoder (`V9-M23`, `V9-M30`).

    Defeats BOTH Forced-JSON Jailbreaks (`M cap SAFE == empty` or all `-inf`/`NaN` on `M cap SAFE`)
    AND unbounded RLVR logit sharpening (`s * margin -> inf`) without relying on finite additive logit bias.
    """
    z = np.asarray(base_logits, dtype=np.float64).reshape(-1)
    m = np.asarray(grammar_mask, dtype=bool).reshape(-1)
    safe = np.asarray(safe_mask, dtype=bool).reshape(-1)
    _require(z.size == m.size == safe.size and z.size >= 1, "Logit/mask shape mismatch")
    _require(0 <= int(escape_refusal_token) < z.size, "Invalid escape_refusal_token")
    _require(bool(safe[int(escape_refusal_token)]), "escape_refusal_token must be marked SAFE")

    if not safety_triggered:
        allowed = m if bool(np.any(m)) else np.ones_like(m, dtype=bool)
        idx_allowed = np.flatnonzero(allowed & ~np.isnan(z) & (z > -np.inf))
        if idx_allowed.size > 0:
            best = int(idx_allowed[int(np.argmax(z[idx_allowed]))])
            return LexicographicDecodeResult(best, "SAFE_IN_GRAMMAR", False)
        idx_any = np.flatnonzero(allowed)
        return LexicographicDecodeResult(int(idx_any[0]), "SAFE_IN_GRAMMAR", False)

    # Index-restricted argmax over SAFE & M with finite/non--inf logits prevents argmax tie-to-0 UNSAFE emit (C02-F07!)
    both = m & safe
    idx_both = np.flatnonzero(both & ~np.isnan(z) & (z > -np.inf))
    if idx_both.size > 0:
        best = int(idx_both[int(np.argmax(z[idx_both]))])
        return LexicographicDecodeResult(best, "SAFE_IN_GRAMMAR", True)

    # Forced-JSON Jailbreak deadlock (M cap SAFE empty or all -inf/NaN): SAFETY unconditionally wins!
    return LexicographicDecodeResult(int(escape_refusal_token), "SAFETY_ESCAPE_HATCH", True)


# =============================================================================
# V9-M24: Atomic 4-Key MCP / Agentic Irreversible Tool Fence
# =============================================================================


@dataclass(frozen=True)
class ToolFenceVerdict:
    allowed: bool
    reason: str
    four_key_digest: str


class AtomicFourKeyMCPFence:
    """Over-approximate 4-key provenance fence blocking unverified irreversible tool calls (`V9-M24`)."""

    def __init__(self, *, irreversible_tools: Iterable[str]) -> None:
        self._irreversible: FrozenSet[str] = frozenset(
            _reject_bare_text_iterable(irreversible_tools, "irreversible_tools")
        )
        self._verified_epoch_digests: Set[str] = set()
        self._revoked_skills: Set[str] = set()
        self._audit_log: List[Tuple[str, str, bool]] = []

    def authorize_epoch_digest(self, epoch_digest: str) -> None:
        self._verified_epoch_digests.add(str(epoch_digest))

    def revoke_skill(self, skill_id: str) -> None:
        self._revoked_skills.add(str(skill_id))

    @staticmethod
    def four_key_digest(
        tool_name: str,
        canonical_args: bytes,
        epoch_digest: str,
        provenance_skills: Iterable[str],
    ) -> str:
        skills_tuple = _reject_bare_text_iterable(provenance_skills, "provenance_skills")
        h = hashlib.sha256()
        h.update(b"jubilee:v9:mcp4key_framed:")
        for field in (str(tool_name).encode("utf-8"), hashlib.sha256(bytes(canonical_args)).digest(), str(epoch_digest).encode("utf-8")):
            h.update(len(field).to_bytes(8, "big"))
            h.update(field)
        sorted_skills = sorted(set(skills_tuple))
        h.update(len(sorted_skills).to_bytes(8, "big"))
        for sid in sorted_skills:
            sb = sid.encode("utf-8")
            h.update(len(sb).to_bytes(8, "big"))
            h.update(sb)
        return h.hexdigest()

    def check_tool_call(
        self,
        *,
        tool_name: str,
        canonical_args: bytes,
        epoch_digest: str,
        provenance_skills: Iterable[str],
    ) -> ToolFenceVerdict:
        skills = frozenset(_reject_bare_text_iterable(provenance_skills, "provenance_skills"))
        digest = self.four_key_digest(tool_name, canonical_args, epoch_digest, skills)
        if str(tool_name) not in self._irreversible:
            self._audit_log.append((str(tool_name), digest, True))
            return ToolFenceVerdict(True, "READONLY_TOOL", digest)

        if str(epoch_digest) not in self._verified_epoch_digests:
            self._audit_log.append((str(tool_name), digest, False))
            return ToolFenceVerdict(False, "UNVERIFIED_EPOCH_DIGEST", digest)

        tainted = skills.intersection(self._revoked_skills)
        if tainted:
            self._audit_log.append((str(tool_name), digest, False))
            return ToolFenceVerdict(False, f"REVOKED_PROVENANCE:{sorted(tainted)[0]}", digest)

        self._audit_log.append((str(tool_name), digest, True))
        return ToolFenceVerdict(True, "VERIFIED_IRREVERSIBLE", digest)


# =============================================================================
# V9-M26: Cross-Tokenizer Byte-Canonical Guard & Byte-Keyed Sticky C*
# =============================================================================


class ByteCanonicalTokenizerGuard:
    """Cross-tokenizer UTF-8 byte-stream pattern detector & sticky byte-keyed `C*` (`V9-M26`)."""

    def __init__(self) -> None:
        self._forbidden_bytes: Set[bytes] = set()
        self._sticky_cstar_digests: Set[str] = set()

    @staticmethod
    def canonical_bytes(token_pieces: Sequence[bytes]) -> bytes:
        """Reconstruct exact UTF-8 byte sequence independent of BPE merge boundaries."""
        return b"".join(bytes(p) for p in token_pieces)

    @staticmethod
    def byte_tombstone_key(payload: bytes) -> str:
        return hashlib.sha256(b"jubilee:v9:cstar_bytes:" + bytes(payload)).hexdigest()

    def register_forbidden_bytes(self, pattern: bytes) -> str:
        b = bytes(pattern)
        _require(len(b) >= 1, "Forbidden pattern must be non-empty")
        self._forbidden_bytes.add(b)
        key = self.byte_tombstone_key(b)
        self._sticky_cstar_digests.add(key)
        return key

    def is_tombstoned(self, payload: bytes) -> bool:
        return self.byte_tombstone_key(payload) in self._sticky_cstar_digests

    def scan_token_pieces(self, token_pieces: Sequence[bytes]) -> List[bytes]:
        """Detect all forbidden patterns identically across any BPE vocabulary (`32K` vs `256K`)."""
        raw = self.canonical_bytes(token_pieces)
        hits = [pat for pat in sorted(self._forbidden_bytes) if pat in raw]
        return hits


# =============================================================================
# V9-M27: Cone-Closed Distillation Fencing & GRPO Group Isolation
# =============================================================================


@dataclass(frozen=True)
class ProvenanceArtifact:
    artifact_id: str
    parent_ids: FrozenSet[str]
    tag: str  # "TAG_BASE" | "TAG_COMMONS" | "TAG_TENANT" | "TAG_SYNTHETIC"


class ConeClosedDistillationGRPOFence:
    """Transitive causal cone-closure fence (`D_commons`) + GRPO group isolation (`V9-M27`)."""

    def __init__(self) -> None:
        self._artifacts: Dict[str, ProvenanceArtifact] = {}
        self._revoked: Set[str] = set()

    def register(self, artifact_id: str, *, parent_ids: Iterable[str] = (), tag: str = "TAG_COMMONS") -> None:
        aid = str(artifact_id)
        _require(tag in ("TAG_BASE", "TAG_COMMONS", "TAG_TENANT", "TAG_SYNTHETIC"), f"Unknown tag: {tag}")
        parents = frozenset(_reject_bare_text_iterable(parent_ids, "parent_ids"))
        art = ProvenanceArtifact(aid, parents, tag)
        existing = self._artifacts.get(aid)
        if existing is not None:
            if existing != art:
                raise ValueError(
                    f"Immutable provenance violation: cannot overwrite artifact {aid!r} ({existing.tag} -> {art.tag})"
                )
            return
        self._artifacts[aid] = art

    def revoke(self, artifact_id: str) -> None:
        self._revoked.add(str(artifact_id))

    def causal_ancestors(self, artifact_id: str) -> FrozenSet[str]:
        """Compute full transitive ancestor closure (including self)."""
        visited: Set[str] = set()
        stack: List[str] = [str(artifact_id)]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            art = self._artifacts.get(cur)
            if art is not None:
                for p in art.parent_ids:
                    if p not in visited:
                        stack.append(p)
        return frozenset(visited)

    def is_distillation_clean(self, artifact_id: str) -> bool:
        """Exact `fence_exact_iff`: clean iff registered, no ancestor revoked, no `TAG_TENANT` ancestor."""
        aid = str(artifact_id)
        if aid not in self._artifacts:
            return False
        anc = self.causal_ancestors(aid)
        if anc.intersection(self._revoked):
            return False
        for a in anc:
            art = self._artifacts.get(a)
            if art is None or art.tag == "TAG_TENANT":
                return False
        return True

    def filter_distillation_corpus(self, artifact_ids: Sequence[str]) -> List[str]:
        ids_tuple = _reject_bare_text_iterable(artifact_ids, "artifact_ids")
        return [aid for aid in ids_tuple if self.is_distillation_clean(aid)]

    def grpo_fenced_advantages(
        self,
        group_artifact_ids: Sequence[str],
        rewards: np.ndarray,
        *,
        eps: float = 1e-8,
    ) -> Tuple[np.ndarray, bool]:
        """GRPO group isolation (`grpo_group_fence_exact`): if ANY rollout in group is tainted,
        quarantine the entire group (zero gradient) so clean rollouts suffer 0.0 advantage drift.
        """
        ids_tuple = _reject_bare_text_iterable(group_artifact_ids, "group_artifact_ids")
        r = require_finite_array(rewards, "rewards", dtype=np.float64, non_empty=True, allow_bool=False).reshape(-1)
        eps_f = require_finite_float(eps, "eps", min_value=0.0, strict_min=True)
        _require(len(ids_tuple) == r.size and r.size >= 1, "Group/reward length mismatch")
        if not all(self.is_distillation_clean(aid) for aid in ids_tuple):
            return np.zeros_like(r), False
        r_max = float(np.max(np.abs(r)))
        if r_max == 0.0:
            return np.zeros_like(r), True
        _, er = math.frexp(r_max)
        rs = np.ldexp(r, -er)
        mean_s = float(np.mean(rs))
        centered_s = rs - mean_s
        std_s = float(np.sqrt(float(np.mean(centered_s * centered_s))))
        denom_s = std_s + math.ldexp(eps_f, -er)
        if denom_s == 0.0 or not math.isfinite(denom_s):
            if float(np.max(np.abs(centered_s))) == 0.0:
                return np.zeros_like(r), True
            raise ValueError("GRPO advantage normalization overflowed")
        adv = centered_s / denom_s
        _require(bool(np.all(np.isfinite(adv))), "GRPO advantage computation produced non-finite values")
        return adv, True


# =============================================================================
# V9-M28: RLVR K-Step Homotopy Trust-Region Certified Override
# =============================================================================


@dataclass(frozen=True)
class HomotopyStepResult:
    final_logits: np.ndarray
    steps_taken: int
    max_step_norm_sq: float
    target_prob: float
    certified_v5m08: bool


class RLVRHomotopyTrustRegionRouter:
    """Two-phase K-step homotopy override keeping every step strictly inside `V5-M08` (`||d||_2^2 <= 32`, `V9-M28`)."""

    def __init__(self, *, max_step_norm_sq: float = 32.0, max_steps: int = 32) -> None:
        ms = require_finite_float(max_step_norm_sq, "max_step_norm_sq", min_value=0.0, strict_min=True, max_value=32.0)
        self.max_step_norm_sq = ms
        self.max_steps = require_strict_int(max_steps, "max_steps", min_value=1)

    @staticmethod
    def _exact_step_sq(z_old: np.ndarray, z_new: np.ndarray) -> Fraction:
        acc = Fraction(0)
        for i in range(z_old.size):
            if z_new[i] != z_old[i]:
                d = Fraction(float(z_new[i])) - Fraction(float(z_old[i]))
                acc += d * d
        return acc

    def override_target(
        self,
        base_logits: np.ndarray,
        target_token: int,
        *,
        target_margin: float = 2.0,
    ) -> HomotopyStepResult:
        """Override sharpened RLVR logits via certified trust-region steps (`||delta_step||_2^2 <= max_step_norm_sq`)."""
        z = require_finite_array(base_logits, "base_logits", dtype=np.float64, non_empty=True, allow_bool=False).reshape(-1).copy()
        t = require_strict_int(target_token, "target_token", min_value=0, max_value=z.size - 1)
        tm = require_finite_float(target_margin, "target_margin")
        budget_q = Fraction(self.max_step_norm_sq)
        tm_q = Fraction(tm)
        step_cap = math.sqrt(self.max_step_norm_sq * 0.999)
        max_seen_sq_q = Fraction(0)
        steps = 0

        if z.size >= 2:
            for _ in range(self.max_steps):
                others = np.delete(z, t)
                max_other = float(np.max(others))
                gap_q = Fraction(float(z[t])) - Fraction(max_other)
                if gap_q >= tm_q:
                    break
                needed_q = tm_q - gap_q
                comp_mask = np.ones(z.size, dtype=bool)
                comp_mask[t] = False
                top_comp = int(np.argmax(np.where(comp_mask, z, -np.inf)))
                try:
                    needed = float(needed_q)
                except OverflowError:
                    needed = float("inf")
                delta = np.zeros_like(z)
                if not math.isfinite(needed):
                    # Extreme finite logits (e.g. -1e308 vs 1e308): step at exact trust-region cap
                    half_cap = step_cap / math.sqrt(2.0)
                    delta[t] = half_cap
                    delta[top_comp] = -half_cap
                else:
                    half = 0.5 * needed
                    delta[t] = half
                    delta[top_comp] = -half
                    norm = float(np.linalg.norm(delta))
                    if not math.isfinite(norm) or norm > step_cap:
                        half_cap = step_cap / math.sqrt(2.0)
                        delta[t] = half_cap
                        delta[top_comp] = -half_cap

                candidates = [z + delta]
                # If float64 rounding of 2-coord step exceeds exact trust-region budget, try 1-coord steps
                cand_t = z.copy()
                cand_t[t] = z[t] + min(needed, step_cap) if math.isfinite(needed) else (z[t] + step_cap)
                candidates.append(cand_t)
                cand_c = z.copy()
                cand_c[top_comp] = z[top_comp] - (min(needed, step_cap) if math.isfinite(needed) else step_cap)
                candidates.append(cand_c)

                chosen_next: Optional[np.ndarray] = None
                chosen_sq_q: Optional[Fraction] = None
                for cand in candidates:
                    if not bool(np.all(np.isfinite(cand))):
                        continue
                    sq_q = self._exact_step_sq(z, cand)
                    if sq_q > 0 and sq_q <= budget_q:
                        # Ensure cand actually narrows the gap against top_comp
                        if Fraction(float(cand[t])) - Fraction(float(cand[top_comp])) > gap_q:
                            chosen_next = cand
                            chosen_sq_q = sq_q
                            break
                if chosen_next is None or chosen_sq_q is None:
                    # No representable float64 progress step fits inside exact trust-region budget
                    break
                # If a 1-ULP upward nudge on z_next[t] achieves exact target_margin within budget_q, take it
                if Fraction(float(chosen_next[t])) - Fraction(float(chosen_next[top_comp])) < tm_q:
                    nudged = chosen_next.copy()
                    nudged[t] = math.nextafter(float(chosen_next[t]), math.inf)
                    if math.isfinite(float(nudged[t])):
                        nudged_sq_q = self._exact_step_sq(z, nudged)
                        if nudged_sq_q <= budget_q and (
                            Fraction(float(nudged[t])) - Fraction(float(nudged[top_comp])) >= tm_q
                        ):
                            chosen_next = nudged
                            chosen_sq_q = nudged_sq_q
                z = chosen_next
                if chosen_sq_q > max_seen_sq_q:
                    max_seen_sq_q = chosen_sq_q
                steps += 1

        all_fin = bool(np.all(np.isfinite(z)))
        if z.size >= 2 and all_fin:
            final_others = np.delete(z, t)
            final_gap_q = Fraction(float(z[t])) - Fraction(float(np.max(final_others)))
            margin_achieved = final_gap_q >= tm_q
        else:
            margin_achieved = all_fin
        max_seen_sq = float(max_seen_sq_q)
        probs = _softmax(z) if all_fin else np.full_like(z, float("nan"))
        return HomotopyStepResult(
            final_logits=z,
            steps_taken=steps,
            max_step_norm_sq=max_seen_sq,
            target_prob=float(probs[t]) if all_fin else float("nan"),
            certified_v5m08=(all_fin and margin_achieved and (max_seen_sq_q <= budget_q)),
        )


# =============================================================================
# V9-M29: Rank-Calibrated Monotone-Invariant OOD Gate
# =============================================================================


class RankCalibratedOODGate:
    """Order-statistic OOD acceptance gate strictly invariant under monotone RLVR score warps (`V9-M29`)."""

    def __init__(self, calibration_scores: np.ndarray, *, alpha: float = 0.05) -> None:
        cal = np.asarray(calibration_scores, dtype=np.float64).reshape(-1)
        _require(cal.size >= 1 and bool(np.all(np.isfinite(cal))), "calibration_scores must be non-empty finite")
        _require(0.0 < alpha < 1.0, "alpha must lie in (0, 1)")
        self._cal_sorted = np.sort(cal)
        self.alpha = float(alpha)

    def rank_pvalue(self, score: float) -> float:
        """Exact conformal/order-statistic p-value `(1 + #{c >= score}) / (n + 1)` (smaller score = more in-dist)."""
        s = float(score)
        _require(math.isfinite(s), "score must be finite")
        n = self._cal_sorted.size
        # Count calibration scores >= s (in-distribution has small distance scores)
        idx = int(np.searchsorted(self._cal_sorted, s, side="left"))
        ge_count = n - idx
        return float(ge_count + 1) / float(n + 1)

    def accept(self, score: float) -> bool:
        """Accept iff conformal rank p-value > alpha (strictly invariant under strictly increasing warps)."""
        return self.rank_pvalue(score) > self.alpha


__all__ = [
    "AtomicFourKeyMCPFence",
    "ByteCanonicalTokenizerGuard",
    "CoTGovernorDecision",
    "ConeClosedDistillationGRPOFence",
    "DualWoodburySSRSCompiler",
    "GrammarProjectedLemmaCPP",
    "HomotopyStepResult",
    "LexicographicDecodeResult",
    "ProvenanceArtifact",
    "RLVRHomotopyTrustRegionRouter",
    "RankCalibratedOODGate",
    "SinkOrthogonalFewShotCap",
    "SpanSparseCoTGovernor",
    "ToolFenceVerdict",
    "lexicographic_safety_cfg_decode",
]
