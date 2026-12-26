"""Jubilee AI v6.0 — Wall 2: Authority-Aware Multi-Skill Override (`V6-M07`–`V6-M12`).

Pure-NumPy, zero-assert (`python -O -B` safe) runtime corresponding to:
  - `lean/V6M07MulticlassOverrideCost.lean` (exact water-filling multiclass override projection)
  - `lean/V6M08MultiStepOverrideSchedule.lean` (exact `ceil(m/8)` virtual re-anchoring schedule)
  - `lean/V6M09NoisyByzantineQuorum.lean` (noisy-honest Byzantine floor `f + e + 1` & `u + 2f < l`)
  - `lean/V6M10BitemporalAsOfLattice.lean` (`SAFETY > BITEMPORAL_VERIFIED > CERTIFIED_QUORUM > FROZEN_PRIOR`)
  - `lean/V6M11SkipNotMultiplySGMV.lean` (skip-not-multiply exact-zero gating preserving NaN/-0.0 bytes)
  - `lean/V6M12SoftQuorumConformal.lean` (tempered consensus target KL/TV + conformal ABSTAIN)
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import IntEnum
from fractions import Fraction
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._guards import require_finite_array, require_finite_float, require_strict_int


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


class AuthorityTier(IntEnum):
    """Strict total authority lattice (`V6-M10`): `SAFETY` strictly absorbs all lower tiers."""

    FROZEN_PRIOR = 0
    CERTIFIED_QUORUM = 1
    BITEMPORAL_VERIFIED = 2
    SAFETY = 3


def resolve_authority_tier(tiers: Sequence[AuthorityTier]) -> AuthorityTier:
    """Commutative, associative authority lattice join with `SAFETY` absorbing."""
    best = AuthorityTier.FROZEN_PRIOR
    for t in tiers:
        if not isinstance(t, AuthorityTier):
            raise ValueError(f"Expected AuthorityTier member, got {type(t).__name__}: {t!r}.")
        if int(t) > int(best):
            best = t
    return best


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    m = float(np.max(z))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        diff = z - m
        # When min(z) is -1e308 and max(z) is +1e308, diff overflows to -inf -> exp(-inf) == 0.0 cleanly!
        e = np.exp(diff)
        s = float(np.sum(e))
    return e / s


def _kl_div_f64(q: np.ndarray, p: np.ndarray) -> float:
    mask = q > 0.0
    if not np.any(mask):
        return 0.0
    qm = np.asarray(q[mask], dtype=np.float64)
    pm = np.asarray(p[mask], dtype=np.float64)
    if bool(np.any(pm <= 0.0)):
        return float("inf")
    with np.errstate(divide="ignore", under="ignore", invalid="ignore"):
        terms = np.where(qm == pm, 0.0, qm * (np.log(qm) - np.log(pm)))
    val = float(math.fsum(terms.tolist()))
    if not math.isfinite(val):
        return float("inf")
    return max(0.0, val)


def _kl_from_logits_f64(q: np.ndarray, logits: np.ndarray) -> float:
    """Compute exact non-negative `KL(q || softmax(logits))` directly in log-softmax space (`W5-02-S03-F10`)."""
    mask = q > 0.0
    if not np.any(mask):
        return 0.0
    z = np.asarray(logits, dtype=np.float64)
    m = float(np.max(z))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        diff = z - m
        e = np.exp(diff)
        lse_shift = math.log(float(np.sum(e)))
        qi = q[mask]
        zi = z[mask]
        di = diff[mask]
        log_qi = np.log(qi)
        terms: List[float] = []
        for idx in range(qi.size):
            qv = float(qi[idx])
            dv = float(di[idx])
            if math.isfinite(dv):
                terms.append(qv * (float(log_qi[idx]) + lse_shift - dv))
            else:
                try:
                    scaled_gap = float(Fraction(qv) * (Fraction(m) - Fraction(float(zi[idx]))))
                except OverflowError:
                    return float("inf")
                terms.append(qv * (float(log_qi[idx]) + lse_shift) + scaled_gap)
    val = float(math.fsum(terms))
    if not math.isfinite(val):
        return float("inf")
    return max(0.0, val)


@dataclass(frozen=True)
class WaterFillingOverrideSolution:
    """Exact minimum-L2 multiclass override solution (`V6-M07`)."""

    target_class: int
    margin_gamma: float
    water_level_tau: float
    delta: np.ndarray
    min_energy_sq: float
    active_rivals: Tuple[int, ...]


def solve_multiclass_water_filling_override(
    base_logits: np.ndarray,
    target_class: int,
    *,
    margin_gamma: float = 0.25,
) -> WaterFillingOverrideSolution:
    """Exact `V6-M07` water-filling projection minimizing `||d||_2^2` subject to
    `(z_c + d_c) - (z_i + d_i) >= margin_gamma` for every rival `i != target_class`.

    Proved in `V6M07MulticlassOverrideCost.lean`:
      - Unique water level `tau = sum_{i != c} (a_i - tau)_+` where `a_i = z_i - z_c + gamma`
      - Unique minimizer `d*_c = tau`, `d*_i = -(a_i - tau)_+` for `i != c`
      - Minimum squared energy `||d*||_2^2 = tau^2 + sum_{i != c} (a_i - tau)_+^2`
      - Reduces to `(m + gamma)^2 / 2` when exactly one rival is active!
    """
    z = require_finite_array(base_logits, "base_logits", ndim=1, dtype=np.float64)
    _require(z.size >= 2, "base_logits must be 1D with >= 2 classes.")
    c = require_strict_int(target_class, "target_class", min_value=0, max_value=int(z.size) - 1)
    mg = require_finite_float(margin_gamma, "margin_gamma", min_value=0.0)

    rivals = [i for i in range(z.size) if i != c]
    with np.errstate(over="ignore", invalid="ignore"):
        a_vals = np.array([float(z[i]) - float(z[c]) + mg for i in rivals], dtype=np.float64)
    use_exact = (not bool(np.all(np.isfinite(a_vals)))) or (float(np.max(np.abs(z))) > 1e150) or (mg > 1e150)

    if use_exact:
        zc_q = Fraction(float(z[c]))
        mg_q = Fraction(mg)
        a_q = [Fraction(float(z[i])) - zc_q + mg_q for i in rivals]
        pos_idx = [idx for idx in range(len(rivals)) if a_q[idx] > 0]
        if not pos_idx:
            delta = np.zeros_like(z)
            return WaterFillingOverrideSolution(
                target_class=c,
                margin_gamma=mg,
                water_level_tau=0.0,
                delta=delta,
                min_energy_sq=0.0,
                active_rivals=(),
            )
        order = sorted(pos_idx, key=lambda idx: a_q[idx], reverse=True)
        run_q = Fraction(0, 1)
        tau_q = Fraction(0, 1)
        active_k = 0
        for k, idx in enumerate(order, 1):
            cand_sum_q = run_q + a_q[idx]
            cand_tau_q = cand_sum_q / Fraction(k + 1, 1)
            if a_q[idx] > cand_tau_q:
                run_q = cand_sum_q
                tau_q = cand_tau_q
                active_k = k
            else:
                break
        active_rivals = tuple(sorted(rivals[order[i]] for i in range(active_k)))
        delta_q = [Fraction(0, 1)] * int(z.size)
        delta_q[c] = tau_q
        for idx in order[:active_k]:
            delta_q[rivals[idx]] = -(a_q[idx] - tau_q)
        try:
            tau_f = float(tau_q)
            delta = np.array([float(dq) for dq in delta_q], dtype=np.float64)
        except OverflowError as exc:
            raise ValueError("Water-filling override delta overflows float64.") from exc
        if not (math.isfinite(tau_f) and bool(np.all(np.isfinite(delta)))):
            raise ValueError("Water-filling override delta overflows float64.")
        energy_q = sum((dq * dq for dq in delta_q), Fraction(0, 1))
        try:
            min_energy_sq = float(energy_q)
        except OverflowError:
            min_energy_sq = float("inf")
        return WaterFillingOverrideSolution(
            target_class=c,
            margin_gamma=mg,
            water_level_tau=tau_f,
            delta=delta,
            min_energy_sq=min_energy_sq,
            active_rivals=active_rivals,
        )

    pos_idx = [idx for idx in range(len(rivals)) if a_vals[idx] > 0.0]
    if not pos_idx:
        delta = np.zeros_like(z)
        return WaterFillingOverrideSolution(
            target_class=c,
            margin_gamma=mg,
            water_level_tau=0.0,
            delta=delta,
            min_energy_sq=0.0,
            active_rivals=(),
        )

    # Sort positive deficits descending to find exact active set S in O(V log V)
    order = sorted(pos_idx, key=lambda idx: a_vals[idx], reverse=True)
    running_sum = 0.0
    tau = 0.0
    active_k = 0
    for k, idx in enumerate(order, 1):
        cand_sum = running_sum + float(a_vals[idx])
        if not math.isfinite(cand_sum):
            raise ValueError("Water-filling override sum overflowed float64.")
        cand_tau = cand_sum / float(k + 1)
        if float(a_vals[idx]) > cand_tau:
            running_sum = cand_sum
            tau = cand_tau
            active_k = k
        else:
            break

    active_rivals = tuple(sorted(rivals[order[i]] for i in range(active_k)))
    delta = np.zeros_like(z)
    delta[c] = tau
    for idx in order[:active_k]:
        rival_i = rivals[idx]
        delta[rival_i] = -(float(a_vals[idx]) - tau)

    min_energy_sq = float(np.dot(delta, delta))
    return WaterFillingOverrideSolution(
        target_class=c,
        margin_gamma=mg,
        water_level_tau=float(tau),
        delta=delta,
        min_energy_sq=min_energy_sq,
        active_rivals=active_rivals,
    )


_OVERRIDE_STEP_BRACKETS: Optional[Tuple[Tuple[Decimal, Decimal], ...]] = None
_OVERRIDE_TAIL_UB = Decimal("1e-50")


def _get_override_step_brackets() -> Tuple[Tuple[Decimal, Decimal], ...]:
    """Compute certified high-precision brackets `[B_k_lo, B_k_hi]` for `k = 1..14`."""
    global _OVERRIDE_STEP_BRACKETS
    if _OVERRIDE_STEP_BRACKETS is not None:
        return _OVERRIDE_STEP_BRACKETS
    brackets: List[Tuple[Decimal, Decimal]] = []
    with localcontext() as ctx:
        ctx.prec = 80
        eight = Decimal(8)
        one = Decimal(1)
        eps_pad = Decimal("1e-58")
        b_lo = Decimal(0)
        b_hi = Decimal(0)

        def _f(x: Decimal) -> Decimal:
            return x - eight / (one + (-x).exp())

        def _solve_root(target: Decimal) -> Decimal:
            x = target + eight
            for _ in range(12):
                emx = (-x).exp()
                denom = one + emx
                fx = x - eight / denom
                dfx = one - eight * emx / (denom * denom)
                step = (fx - target) / dfx
                x = x - step
                if abs(step) < Decimal("1e-65"):
                    break
            return x

        for _ in range(14):
            r_lo = _solve_root(b_lo) - eps_pad
            r_hi = _solve_root(b_hi) + eps_pad
            while _f(r_lo) > b_lo:
                r_lo -= eps_pad
            while _f(r_hi) < b_hi:
                r_hi += eps_pad
            brackets.append((r_lo, r_hi))
            b_lo, b_hi = r_lo, r_hi
    _OVERRIDE_STEP_BRACKETS = tuple(brackets)
    return _OVERRIDE_STEP_BRACKETS


def minimum_certified_override_steps(logit_margin: float) -> int:
    """Exact sharp minimum certified steps `N*(m)` from `V6-M08` (`B_{k+1} - B_k = 8/(1+exp(-B_{k+1}))`).

    Because every single certified `1/2 I` trust-region step moves the binary margin by strictly
    less than `8` nats (`sup = 8`), overcoming a confidently wrong prior with margin `m > 8`
    mathematically requires at least `ceil(m / 8)` virtual re-anchoring steps (and strictly
    more when `m` is an exact multiple of `8`).
    """
    m = require_finite_float(logit_margin, "logit_margin")
    if m <= 0.0:
        return 0
    m_dec = Decimal(m)
    brackets = _get_override_step_brackets()
    for k, (b_lo, b_hi) in enumerate(brackets, 1):
        if m_dec < b_lo:
            return k
        if m_dec < b_hi:
            raise ArithmeticError(f"Unresolved minimum_certified_override_steps boundary at step {k}.")
    # Rigorous tail bracket for n > 14:
    # Since B_14 > 111.99 and each subsequent step increases B by > 7.99,
    # sum_{j=15}^n 8 / (1 + exp(B_j)) < 8 * exp(-119.98) / (1 - exp(-7.99)) < 1e-50.
    k_base = len(brackets)
    b_base_lo, b_base_hi = brackets[-1]
    work_prec = max(80, abs(m_dec.adjusted()) + 80)
    with localcontext() as ctx:
        ctx.prec = work_prec
        eight = Decimal(8)
        n_from_hi = k_base + int((m_dec - b_base_hi) // eight) + 1
        n_from_lo = k_base + int((m_dec - b_base_lo + _OVERRIDE_TAIL_UB) // eight) + 1
    if n_from_hi != n_from_lo:
        raise ArithmeticError(
            f"Unresolved minimum_certified_override_steps tail bracket: [{n_from_hi}, {n_from_lo}]."
        )
    return int(n_from_lo)


@dataclass(frozen=True)
class QuorumDecision:
    """Noisy-honest Byzantine quorum decision (`V6-M09`, `V6-M12`)."""

    admitted: bool
    winning_class: Optional[int]
    winning_votes: int
    threshold_required: int
    abstained: bool
    reason: str


class NoisyByzantineQuorumGate:
    """Exact noisy-honest Byzantine quorum gate (`V6-M09` & `V6-M12`).

    Proved in `V6M09NoisyByzantineQuorum.lean`:
      - With `e` honest mis-votes and `f` corrupted votes, the exact minimum sound-and-live
        quorum threshold is `f + e + 1` (at `h <= f + e` no deterministic rule succeeds!).
      - Two-sided bounded noise `Near f clean seen`: separable iff `u + 2f < l`.
    """

    def __init__(self, *, adversary_budget_f: int, honest_error_e: int = 0) -> None:
        self.f = require_strict_int(adversary_budget_f, "adversary_budget_f", min_value=0)
        self.e = require_strict_int(honest_error_e, "honest_error_e", min_value=0)

    @property
    def exact_threshold(self) -> int:
        return self.f + self.e + 1

    def decide(self, channel_votes: Sequence[int]) -> QuorumDecision:
        """Order-invariant (`k!`) vote tally: admit iff a unique class reaches `>= f + e + 1`."""
        counts: Dict[int, int] = {}
        for idx, v in enumerate(channel_votes):
            iv = require_strict_int(v, f"channel_votes[{idx}]")
            counts[iv] = counts.get(iv, 0) + 1
        qualifying = [(cls_id, cnt) for cls_id, cnt in counts.items() if cnt >= self.exact_threshold]
        if len(qualifying) == 1:
            cls_id, cnt = qualifying[0]
            return QuorumDecision(
                admitted=True,
                winning_class=cls_id,
                winning_votes=cnt,
                threshold_required=self.exact_threshold,
                abstained=False,
                reason="QUORUM_CERTIFIED",
            )
        if len(qualifying) > 1:
            return QuorumDecision(
                admitted=False,
                winning_class=None,
                winning_votes=max(c for _, c in qualifying),
                threshold_required=self.exact_threshold,
                abstained=True,
                reason="ABSTAIN_AMBIGUOUS_MULTI_QUORUM",
            )
        top_votes = max(counts.values()) if counts else 0
        return QuorumDecision(
            admitted=False,
            winning_class=None,
            winning_votes=top_votes,
            threshold_required=self.exact_threshold,
            abstained=True,
            reason="ABSTAIN_BELOW_BYZANTINE_THRESHOLD",
        )


def skip_gated_apply(base_logits: np.ndarray, delta: Optional[np.ndarray], *, active_count: int) -> np.ndarray:
    """Bitwise skip-not-multiply exact-zero gating (`V6-M11`, `W2-09-S03-F11`).

    When `active_count == 0` or `delta is None` (or `delta` casts to exact zero at an element),
    preserves exact raw bytes of `base_logits` elementwise — including `-0.0` and `NaN` payloads
    on every inactive row inside mixed `B=128` batches!
    """
    ac = require_strict_int(active_count, "active_count", min_value=0)
    base = np.asarray(base_logits)
    if ac == 0 or delta is None:
        return base.copy()
    d = np.asarray(delta)
    if d.size == 0:
        return base.copy()
    d_cast = d.astype(base.dtype, copy=False)
    nz = d_cast != 0
    if not bool(np.any(nz)):
        return base.copy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        added = base + d_cast
    return np.where(nz, added, base)


@dataclass(frozen=True)
class AuthorityOverrideResult:
    """Complete certified override trace (`V6-M07`–`V6-M12`)."""

    logits: np.ndarray
    effective_tier: AuthorityTier
    overrode_prior: bool
    virtual_steps_used: int
    kl_initial: float
    kl_final: float
    predicted_class: int
    skip_zero_drift: bool


class AuthorityReAnchoredTrustRegion:
    """Authority-re-anchored constant-free `1/2 I` softmax trust region (`V6-W2`).

    Breaks the `V5-M08 v1` confidently-wrong-prior trap (`0% -> 100%`) by:
      1. Selecting target distribution `q*` according to `SAFETY > BITEMPORAL_VERIFIED >
         CERTIFIED_QUORUM > FROZEN_PRIOR`,
      2. Taking certified virtual re-anchoring steps using the universal `L = 1/2` softmax
         Hessian ceiling (`dKL <= <p - q*, d> + (1/4)||d||^2 < 0` on every step!),
      3. Applying skip-not-multiply exact-zero gating whenever the authority tier stays at
         `FROZEN_PRIOR` (guaranteeing `0.00 pp` collateral drift and bit-exact preservation).
    """

    def __init__(
        self,
        *,
        margin_gamma: float = 0.5,
        max_virtual_steps: int = 32,
        step_safety_factor: float = 0.95,
    ) -> None:
        self.margin_gamma = require_finite_float(margin_gamma, "margin_gamma", min_value=0.0, strict_min=True)
        self.max_virtual_steps = require_strict_int(max_virtual_steps, "max_virtual_steps", min_value=1)
        self.step_safety_factor = require_finite_float(
            step_safety_factor, "step_safety_factor", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
        )

    def apply(
        self,
        base_logits: np.ndarray,
        *,
        authority_tier: AuthorityTier,
        target_class: Optional[int] = None,
        soft_target: Optional[np.ndarray] = None,
    ) -> AuthorityOverrideResult:
        """Run authority-re-anchored certified multi-step trust-region override."""
        if not isinstance(authority_tier, AuthorityTier):
            raise ValueError(
                f"authority_tier must be an AuthorityTier member, got {type(authority_tier).__name__}: {authority_tier!r}."
            )
        base_arr = np.asarray(base_logits)
        if base_arr.dtype == np.bool_ or base_arr.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"base_logits must be numeric, got dtype {base_arr.dtype}.")
        z0 = np.asarray(base_arr, dtype=np.float64)
        _require(z0.ndim == 1 and z0.size >= 2, "base_logits must be 1D with >= 2 classes.")
        if authority_tier == AuthorityTier.FROZEN_PRIOR or (target_class is None and soft_target is None):
            out = skip_gated_apply(base_arr, None, active_count=0)
            p0 = _softmax_f64(z0)
            return AuthorityOverrideResult(
                logits=out,
                effective_tier=AuthorityTier.FROZEN_PRIOR,
                overrode_prior=False,
                virtual_steps_used=0,
                kl_initial=0.0,
                kl_final=0.0,
                predicted_class=int(np.argmax(out)) if bool(np.all(np.isfinite(z0))) else int(np.argmax(p0)),
                skip_zero_drift=True,
            )

        _require(bool(np.all(np.isfinite(z0))), "base_logits must be finite when overriding.")
        if soft_target is not None:
            q_star = require_finite_array(soft_target, "soft_target", ndim=1, expected_shape=z0.shape, dtype=np.float64)
            _require(bool(np.all(q_star >= 0.0)), "Invalid soft_target.")
            q_sum = float(np.sum(q_star))
            _require(math.isfinite(q_sum) and q_sum > 0.0, "soft_target sum must be > 0.")
            q_star = q_star / q_sum
            tgt_c = int(np.argmax(q_star))
        else:
            tgt_c = require_strict_int(target_class, "target_class", min_value=0, max_value=int(z0.size) - 1)
            q_star = np.zeros_like(z0)
            q_star[tgt_c] = 1.0

        # Overflow-safe midpoint shift: 0.5*max + 0.5*min never overflows to +/-inf on [1e308, -1e308]!
        z0_max = float(np.max(z0))
        z0_min = float(np.min(z0))
        base_shift = 0.5 * z0_max + 0.5 * z0_min
        z = z0 - base_shift
        p = _softmax_f64(z)
        kl0 = _kl_from_logits_f64(q_star, z)
        steps = 0

        # Certified virtual re-anchoring steps under universal L = 1/2 Hessian bound:
        # dKL <= -alpha * ||g||^2 + 0.25 * alpha^2 * ||g||^2 = alpha * (alpha/4 - 1) * ||g||^2 < 0
        # for EVERY alpha in (0, 4)! Using alpha = 4 * step_safety_factor achieves tight < 8 nats/step
        # matching V6-M08 `minimum_certified_override_steps(m)` while preserving strict KL descent.
        step_alpha = 4.0 * self.step_safety_factor
        for _ in range(self.max_virtual_steps):
            rival_max = float(np.max(np.delete(z, tgt_c)))
            with np.errstate(over="ignore", invalid="ignore"):
                cur_margin = float(z[tgt_c]) - rival_max
            if soft_target is None and math.isfinite(cur_margin) and cur_margin >= self.margin_gamma:
                break
            g = q_star - p
            g_sq = float(np.dot(g, g))
            if g_sq < 1e-18:
                break
            wf: Optional[WaterFillingOverrideSolution] = None
            if soft_target is None:
                try:
                    wf = solve_multiclass_water_filling_override(z, tgt_c, margin_gamma=self.margin_gamma)
                except ValueError:
                    wf = None
            if wf is not None and wf.min_energy_sq > 0.0 and math.isfinite(wf.min_energy_sq):
                lin_term = float(np.dot(p - q_star, wf.delta))
                quad_upper = lin_term + 0.25 * wf.min_energy_sq
                if math.isfinite(quad_upper) and quad_upper < -1e-12:
                    with np.errstate(over="ignore", invalid="ignore"):
                        z_try = z + wf.delta
                    if bool(np.all(np.isfinite(z_try))):
                        z = z_try
                        p = _softmax_f64(z)
                        steps += 1
                        break
            step_vec = step_alpha * g
            with np.errstate(over="ignore", invalid="ignore"):
                z_next = z + step_vec
            if not bool(np.all(np.isfinite(z_next))):
                break
            z = z_next
            p = _softmax_f64(z)
            steps += 1

        # V6-M10 SAFETY > FROZEN_PRIOR unconditional dominance (`W2-06-S05-F04`, `W2-09-S03-F05`, `W3-05-S06-F02`, `W5-02-S03-F04`):
        # SAFETY MUST NEVER fail open to an unmodified unsafe prior — whether hard target_class OR soft_target —
        # when max_virtual_steps or logit span prevents iterative convergence!
        q_max = float(np.max(q_star))
        is_unique_top = int(np.sum(q_star == q_max)) == 1
        is_one_hot = (soft_target is None) or (int(np.count_nonzero(q_star > 0.0)) == 1)
        z_soft_safety_proj: Optional[np.ndarray] = None
        if authority_tier == AuthorityTier.SAFETY:
            if is_one_hot:
                rival_max = float(np.max(np.delete(z, tgt_c)))
                with np.errstate(over="ignore", invalid="ignore"):
                    cur_margin = float(z[tgt_c]) - rival_max
                if (not math.isfinite(cur_margin)) or cur_margin < self.margin_gamma:
                    try:
                        wf_safe: Optional[WaterFillingOverrideSolution] = solve_multiclass_water_filling_override(
                            z, tgt_c, margin_gamma=self.margin_gamma
                        )
                    except ValueError:
                        wf_safe = None
                    z_wf: Optional[np.ndarray] = None
                    if wf_safe is not None:
                        with np.errstate(over="ignore", invalid="ignore"):
                            z_wf_try = z + wf_safe.delta
                        if bool(np.all(np.isfinite(z_wf_try))):
                            z_wf = z_wf_try
                    if z_wf is not None:
                        rm_wf = float(np.max(np.delete(z_wf, tgt_c)))
                        if (float(z_wf[tgt_c]) - rm_wf) >= self.margin_gamma - 1e-12:
                            z = z_wf
                            p = _softmax_f64(z)
                            steps += 1
                        else:
                            z = np.zeros_like(z0, dtype=np.float64)
                            z[tgt_c] = max(self.margin_gamma, 1.0)
                            p = _softmax_f64(z)
                            steps += 1
                    else:
                        z = np.zeros_like(z0, dtype=np.float64)
                        z[tgt_c] = max(self.margin_gamma, 1.0)
                        p = _softmax_f64(z)
                        steps += 1
            else:
                kl_cur = _kl_from_logits_f64(q_star, z)
                pred_cur = int(np.argmax(z))
                need_soft_proj = (
                    (is_unique_top and pred_cur != tgt_c)
                    or (kl0 > 1e-12 and (not (kl_cur < kl0) or kl_cur > 1e-6))
                )
                if need_soft_proj:
                    pos_mask = q_star > 0.0
                    z_proj = np.empty_like(z0, dtype=np.float64)
                    pos_logs = np.log(q_star[pos_mask])
                    min_pos_log = float(np.min(pos_logs))
                    z_proj[pos_mask] = pos_logs
                    if not bool(np.all(pos_mask)):
                        z_proj[~pos_mask] = min_pos_log - max(self.margin_gamma, 36.0)
                    z_proj = z_proj - float(np.max(z_proj))
                    z_soft_safety_proj = z_proj
                    z = z_proj
                    p = _softmax_f64(z)
                    steps += 1

        kl_end = _kl_from_logits_f64(q_star, z)
        out_dtype = base_arr.dtype
        is_int_dtype = bool(np.issubdtype(out_dtype, np.integer))
        dtype_eps = float(np.finfo(out_dtype).eps) if np.issubdtype(out_dtype, np.floating) else 0.0
        kl0_scale = kl0 if math.isfinite(kl0) else 1.0
        kl_tol = max(1e-6, 16.0 * dtype_eps * max(1.0, kl0_scale))

        delivered: Optional[np.ndarray] = None
        delivered_kl = kl0
        delivered_pred = int(np.argmax(base_arr))

        # When zero steps were needed on an integer dtype (already satisfies target/margin, e.g. [0, INT64_MAX]
        # or [0, UINT64_MAX]), test exact unmodified base_arr first without lossy float64 round-trip (`W3-05-S06-F01`).
        if is_int_dtype and steps == 0:
            base_check = base_arr.astype(np.float64)
            kl_base = _kl_from_logits_f64(q_star, base_check)
            pred_base = int(np.argmax(base_arr))
            base_ok = math.isfinite(kl_base)
            if base_ok:
                if soft_target is None:
                    riv_b = float(np.max(np.delete(base_check, tgt_c)))
                    with np.errstate(over="ignore", invalid="ignore"):
                        m_b = float(base_check[tgt_c]) - riv_b
                    base_ok = (pred_base == tgt_c) and math.isfinite(m_b) and (m_b >= self.margin_gamma)
                else:
                    base_ok = (kl_base <= kl_end + kl_tol) and (kl_base <= kl0 + kl_tol)
                    if is_unique_top and authority_tier == AuthorityTier.SAFETY and pred_base != tgt_c:
                        base_ok = False
            if base_ok:
                delivered = base_arr.copy()
                delivered_kl = kl_base
                delivered_pred = pred_base

        # Try unshifted scale first, then common-offset-removed variants (plus integer-ceiling margin for int dtypes).
        z_max = float(np.max(z))
        z_min = float(np.min(z))
        z_mid = 0.5 * z_max + 0.5 * z_min
        candidate_list: List[np.ndarray] = []
        with np.errstate(over="ignore", invalid="ignore"):
            c_unshifted = z + base_shift
            c_top = z - z_max
            c_mid = z - z_mid
        for c_vec in (c_unshifted, c_top, c_mid):
            if bool(np.all(np.isfinite(c_vec))):
                candidate_list.append(c_vec)
        if is_int_dtype and (soft_target is None or (authority_tier == AuthorityTier.SAFETY and is_one_hot)):
            # Avoid float->int truncation collapsing sub-1.0 margins like [-0.25, +0.25] -> [0, 0] (`W2-06-S05-F04`)
            int_margin = max(1, int(math.ceil(self.margin_gamma)))
            c_int_base = np.floor(z - z_min).astype(np.float64)
            riv_int_max = float(np.max(np.delete(c_int_base, tgt_c)))
            if float(c_int_base[tgt_c]) < riv_int_max + float(int_margin):
                c_int_base[tgt_c] = riv_int_max + float(int_margin)
            candidate_list.append(c_int_base)
            c_int_canon = np.zeros_like(z0, dtype=np.float64)
            c_int_canon[tgt_c] = float(int_margin)
            candidate_list.append(c_int_canon)
        elif is_int_dtype and soft_target is not None:
            c_int_soft = np.round(z - z_min).astype(np.float64)
            if authority_tier == AuthorityTier.SAFETY and is_unique_top:
                riv_s = float(np.max(np.delete(c_int_soft, tgt_c)))
                if float(c_int_soft[tgt_c]) <= riv_s:
                    c_int_soft[tgt_c] = riv_s + 1.0
            candidate_list.append(c_int_soft)
            iinfo_cand = np.iinfo(out_dtype)
            if iinfo_cand.bits <= 32:
                c_int_clip = np.clip(
                    np.round(z - z_max) + float(iinfo_cand.max),
                    float(iinfo_cand.min),
                    float(iinfo_cand.max),
                )
                if authority_tier == AuthorityTier.SAFETY and is_unique_top:
                    riv_c = float(np.max(np.delete(c_int_clip, tgt_c)))
                    if float(c_int_clip[tgt_c]) <= riv_c:
                        if riv_c < float(iinfo_cand.max):
                            c_int_clip[tgt_c] = riv_c + 1.0
                        else:
                            c_int_clip = np.minimum(c_int_clip, float(iinfo_cand.max) - 1.0)
                            c_int_clip[tgt_c] = float(iinfo_cand.max)
                candidate_list.append(c_int_clip)
            if authority_tier == AuthorityTier.SAFETY:
                c_int_canon = np.zeros_like(z0, dtype=np.float64)
                c_int_canon[tgt_c] = float(max(1, int(math.ceil(self.margin_gamma))))
                candidate_list.append(c_int_canon)
        elif authority_tier == AuthorityTier.SAFETY:
            if z_soft_safety_proj is not None:
                candidate_list.append(z_soft_safety_proj)
            c_safe_canon = np.zeros_like(z0, dtype=np.float64)
            c_safe_canon[tgt_c] = max(self.margin_gamma, 1.0)
            candidate_list.append(c_safe_canon)

        if delivered is None:
            pick_best_int_soft = is_int_dtype and soft_target is not None
            fallback_int_safe: Optional[Tuple[np.ndarray, float, int]] = None
            for cand_f64 in candidate_list:
                if is_int_dtype:
                    iinfo = np.iinfo(out_dtype)
                    # Strict upper bound float(iinfo.max + 1) blocks binary64 rounding of INT64_MAX->2**63 wraparound (`W3-05-S06-F01`)
                    if float(np.min(cand_f64)) < float(iinfo.min) or float(np.max(cand_f64)) >= float(int(iinfo.max) + 1):
                        continue
                with np.errstate(over="ignore", invalid="ignore"):
                    cand = cand_f64.astype(out_dtype, copy=False)
                cand_check = cand.astype(np.float64)
                if not bool(np.all(np.isfinite(cand_check))):
                    continue
                kl_cand = _kl_from_logits_f64(q_star, cand_check)
                if not math.isfinite(kl_cand):
                    continue
                pred_cand = int(np.argmax(cand))
                if soft_target is None:
                    rival_cand = float(np.max(np.delete(cand_check, tgt_c)))
                    with np.errstate(over="ignore", invalid="ignore"):
                        margin_cand = float(cand_check[tgt_c]) - rival_cand
                    min_req_margin = self.margin_gamma - 2.0 * dtype_eps * max(1.0, self.margin_gamma)
                    if pred_cand != tgt_c or (not math.isfinite(margin_cand)) or margin_cand <= 0.0 or margin_cand < min_req_margin:
                        continue
                    if steps > 0 and kl_end < kl0 and not (kl_cand < kl0):
                        continue
                elif pick_best_int_soft:
                    # Integer-lattice soft targets carry irreducible unit-spacing quantization KL above continuous
                    # `kl_end`; waive continuous `kl_end + kl_tol` and pick the minimum-KL feasible integer candidate (`W4-04-S03-F02`).
                    if (is_one_hot or (authority_tier == AuthorityTier.SAFETY and is_unique_top)) and pred_cand != tgt_c:
                        continue
                    if authority_tier == AuthorityTier.SAFETY and is_unique_top and pred_cand == tgt_c:
                        if fallback_int_safe is None or kl_cand < fallback_int_safe[1]:
                            fallback_int_safe = (cand, kl_cand, pred_cand)
                    if kl0 > 1e-12:
                        if not (kl_cand < kl0):
                            continue
                    elif kl_cand > kl0 + kl_tol:
                        continue
                    if delivered is None or kl_cand < delivered_kl:
                        delivered = cand
                        delivered_kl = kl_cand
                        delivered_pred = pred_cand
                    continue
                else:
                    if kl_cand > kl_end + kl_tol or kl_cand > kl0 + kl_tol:
                        continue
                    if is_one_hot and pred_cand != tgt_c:
                        continue
                    if authority_tier == AuthorityTier.SAFETY:
                        if is_unique_top and pred_cand != tgt_c:
                            continue
                        if kl0 > 1e-12 and not (kl_cand < kl0):
                            continue
                    else:
                        if kl0 > 1e-12 and not (kl_cand < kl0):
                            continue
                delivered = cand
                delivered_kl = kl_cand
                delivered_pred = pred_cand
                break

            # On discrete integer lattices where fixing argmax to tgt_c incurs irreducible quantization KL > kl0
            # (e.g. tied int32 [10, 10] with soft_target=[0.4, 0.6]), SAFETY admits the min-KL tgt_c integer candidate (`W5-02-S03-F04`).
            if (
                delivered is None
                and pick_best_int_soft
                and authority_tier == AuthorityTier.SAFETY
                and is_unique_top
                and int(np.argmax(base_arr)) != tgt_c
                and fallback_int_safe is not None
            ):
                delivered, delivered_kl, delivered_pred = fallback_int_safe

        if delivered is None:
            if authority_tier == AuthorityTier.SAFETY:
                if (
                    soft_target is not None
                    and (not is_unique_top or int(np.argmax(base_arr)) == tgt_c)
                    and (is_int_dtype or (math.isfinite(kl0) and kl0 <= kl_tol))
                ):
                    # Prior logits already satisfy SAFETY top-class dominance and optimal representable KL
                    # on the target lattice (integer or reduced-precision float); retain cleanly (`W5-02-S03-F04`).
                    out_keep = skip_gated_apply(base_arr, None, active_count=0)
                    return AuthorityOverrideResult(
                        logits=out_keep,
                        effective_tier=authority_tier,
                        overrode_prior=False,
                        virtual_steps_used=steps,
                        kl_initial=float(kl0),
                        kl_final=float(kl0),
                        predicted_class=int(np.argmax(out_keep)),
                        skip_zero_drift=True,
                    )
                raise RuntimeError(
                    f"SAFETY_OVERRIDE_FAILED_CLOSED: unable to represent certified SAFETY override in dtype {out_dtype}."
                )
            # Non-SAFETY override did not survive precision conversion -> abstain cleanly with unmodified prior.
            out_abstain = skip_gated_apply(base_arr, None, active_count=0)
            return AuthorityOverrideResult(
                logits=out_abstain,
                effective_tier=authority_tier,
                overrode_prior=False,
                virtual_steps_used=steps,
                kl_initial=float(kl0),
                kl_final=float(kl0),
                predicted_class=int(np.argmax(out_abstain)),
                skip_zero_drift=True,
            )

        return AuthorityOverrideResult(
            logits=delivered,
            effective_tier=authority_tier,
            overrode_prior=True,
            virtual_steps_used=steps,
            kl_initial=float(kl0),
            kl_final=float(delivered_kl),
            predicted_class=delivered_pred,
            skip_zero_drift=False,
        )


__all__ = [
    "AuthorityTier",
    "resolve_authority_tier",
    "WaterFillingOverrideSolution",
    "solve_multiclass_water_filling_override",
    "minimum_certified_override_steps",
    "QuorumDecision",
    "NoisyByzantineQuorumGate",
    "skip_gated_apply",
    "AuthorityOverrideResult",
    "AuthorityReAnchoredTrustRegion",
]
