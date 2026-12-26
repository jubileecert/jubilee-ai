"""Jubilee AI v5.0 — Pillar 5: GroupSort + Cayley Parseval Layers, Paired-ReLU Exact
Feature-Level Plasticity, Stiefel Drift Law, Composed M49xM14 Barrier & Q20 Actuator Latch.

Pure NumPy + standard library (zero `assert` statements, `-O` safe).
Mirrors:
  - `lean/V5M25GroupSortCayleyParseval.lean`
  - `lean/V5M26PairedReLUPlasticityStiefel.lean`
  - `lean/V5M27ComposedM49M14Barrier.lean`
  - `lean/V5M28MovingTargetBellmanBounds.lean`
  - `lean/V5M29SafeIdentificationRegretExcision.lean`
  - `lean/V5M30RealtimeQ20ActuatorLatch.lean`
  - `lean/V5M41SideInformationSafeRegret.lean`
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._guards import require_finite_array, require_finite_float, require_strict_int


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


# ============================================================================
# 1. GroupSort + Cayley (`V5-M25`) & Paired-ReLU + Stiefel Re-Orth (`V5-M26`)
# ============================================================================


def _require_real_finite_array(x: np.ndarray, name: str, *, ndim: Optional[int] = None) -> np.ndarray:
    arr = require_finite_array(x, name, ndim=ndim)
    _require(not np.iscomplexobj(arr), f"{name} must be real-valued (not complex)")
    return np.asarray(arr, dtype=np.float64)


def groupsort2(x: np.ndarray) -> np.ndarray:
    """Exact norm-preserving pairwise GroupSort-2 activation (`V5-M25`, `||gs(x)||_2 == ||x||_2`)."""
    arr = _require_real_finite_array(x, "x")
    _require(arr.ndim >= 1 and arr.shape[-1] >= 2 and arr.shape[-1] % 2 == 0, "groupsort2 requires even last dimension >= 2")
    paired = arr.reshape(*arr.shape[:-1], arr.shape[-1] // 2, 2)
    lo = np.minimum(paired[..., 0], paired[..., 1])
    hi = np.maximum(paired[..., 0], paired[..., 1])
    return np.stack([lo, hi], axis=-1).reshape(arr.shape)


def paired_relu(x: np.ndarray) -> np.ndarray:
    """Exact energy-preserving Paired-ReLU `(relu(x), relu(-x))` (1-Lipschitz; 0% dead pairs on nonzero preactivations)."""
    arr = _require_real_finite_array(x, "x")
    _require(arr.ndim >= 1 and arr.shape[-1] >= 1, "paired_relu requires ndim >= 1 and last dimension >= 1")
    return np.concatenate([np.maximum(arr, 0.0), np.maximum(-arr, 0.0)], axis=-1)


def paired_relu_decode(phi: np.ndarray) -> np.ndarray:
    """Exact linear inverse `phi_+ - phi_- == x` (`V5-M26` `pair_recover`)."""
    arr = _require_real_finite_array(phi, "phi")
    _require(arr.ndim >= 1 and arr.shape[-1] >= 2 and arr.shape[-1] % 2 == 0, "paired_relu output must have even last dimension >= 2")
    half = arr.shape[-1] // 2
    return arr[..., :half] - arr[..., half:]


def cayley_orthogonal_step(W: np.ndarray, skew_A: np.ndarray, eta: float = 0.05) -> np.ndarray:
    """Apply exact Cayley orthogonal update `Q = (I - eta A)^-1 (I + eta A)` to frame `W` (`V5-M26`)."""
    W_arr = _require_real_finite_array(W, "W")
    A_arr = _require_real_finite_array(skew_A, "skew_A", ndim=2)
    eta_f = require_finite_float(eta, "eta")
    _require(W_arr.ndim in (1, 2) and W_arr.shape[0] >= 1, "W must be 1D or 2D non-empty")
    d = W_arr.shape[0]
    _require(A_arr.shape == (d, d), "skew_A must be (d, d)")
    if eta_f == 0.0:
        return W_arr.copy()
    # Exponent-aware skew extraction & scaling (`W1-10-S04-F11`):
    # avoid both overflow on (A - A.T) and subnormal underflow on (0.5 * A) * eta.
    if np.array_equal(A_arr, -A_arr.T):
        B = eta_f * A_arr
    else:
        max_a = float(np.max(np.abs(A_arr)))
        if max_a == 0.0:
            B = np.zeros_like(A_arr)
        else:
            _ma, e_a = math.frexp(max_a)
            m_eta, e_eta = math.frexp(eta_f)
            A_norm = np.ldexp(A_arr, -e_a)
            skew_norm = 0.5 * (A_norm - A_norm.T)
            B = np.ldexp(m_eta * skew_norm, e_a + e_eta)
    _require(bool(np.all(np.isfinite(B))), "cayley_orthogonal_step produced non-finite scaled skew")
    I = np.eye(d, dtype=np.float64)
    Q = np.linalg.solve(I - B, I + B)
    _require(bool(np.all(np.isfinite(Q))), "cayley_orthogonal_step produced non-finite Q")
    gram_err = float(np.max(np.abs(Q.T @ Q - I)))
    _require(math.isfinite(gram_err) and gram_err <= 1e-6, f"cayley_orthogonal_step ill-conditioned (Gram err={gram_err:.3e})")
    rhs = I + B
    fwd_scale = max(1.0, float(np.max(np.abs(rhs))))
    fwd_err = float(np.max(np.abs((I - B) @ Q - rhs))) / fwd_scale
    _require(math.isfinite(fwd_err) and fwd_err <= 1e-6, f"cayley_orthogonal_step forward residual too large ({fwd_err:.3e})")
    sign_det, _logdet = np.linalg.slogdet(Q)
    _require(sign_det > 0.0, "cayley_orthogonal_step produced improper reflection (det <= 0)")
    out = Q @ W_arr
    _require(bool(np.all(np.isfinite(out))), "cayley_orthogonal_step produced non-finite output")
    return out


def polar_reorthonormalize(W: np.ndarray) -> np.ndarray:
    """Exact polar projection onto the Stiefel manifold `W^T W = I_k` (`rows >= cols`) or row-orthonormal factor."""
    W_arr = _require_real_finite_array(W, "W", ndim=2)
    _require(W_arr.shape[0] >= 1 and W_arr.shape[1] >= 1, "W must be non-empty")
    U, _s, Vt = np.linalg.svd(W_arr, full_matrices=False)
    out = U @ Vt
    _require(bool(np.all(np.isfinite(out))), "polar_reorthonormalize produced non-finite output")
    return out


def stiefel_reorth_period(step_eps: float, max_tol_tau: float, polar_residual_delta: float = 0.0) -> Tuple[int, int]:
    """Closed-form `V5-M26` polar re-orthonormalization period bracket `(N_lower, N_upper)`."""
    eps = require_finite_float(step_eps, "step_eps")
    tau = require_finite_float(max_tol_tau, "max_tol_tau")
    delta = require_finite_float(polar_residual_delta, "polar_residual_delta")
    _require(eps > 0.0 and tau > delta >= 0.0, "invalid drift tolerances")
    # Evaluate exact rational ratios (tau - delta) / ((1 + tau) * eps) and (tau - delta) / ((1 + delta) * eps)
    # to prevent cancellation in (1+tau)/(1+delta) - 1 from dropping an exact integer endpoint.
    eps_q = Fraction.from_float(eps)
    tau_q = Fraction.from_float(tau)
    delta_q = Fraction.from_float(delta)
    diff_q = tau_q - delta_q
    lo_q = diff_q / ((Fraction(1) + tau_q) * eps_q)
    hi_q = diff_q / ((Fraction(1) + delta_q) * eps_q)
    n_lo = 1 + (lo_q.numerator // lo_q.denominator)
    n_hi = 1 + (hi_q.numerator // hi_q.denominator)
    return max(1, int(n_lo)), max(1, int(n_hi))


# ============================================================================
# 2. Composed M49xM14 Barrier & Online Set-Membership Gain Shrinker (`V5-M27`)
# ============================================================================


@dataclass(frozen=True)
class ShieldedControlStep:
    """Audited control step through the composed M49 barrier + M14 passivity tank (`V5-M27`)."""

    proposed_u: int
    shielded_u: int
    applied_u: int
    tank_before: int
    tank_after: int
    vetoed_by_tank: bool
    clipped_by_barrier: bool
    safe_interval: Tuple[int, int]


def maximal_robust_barrier_interval(
    reading_y: int,
    *,
    wall_w: int = 640,
    g_min: int = 2,
    g_max: int = 6,
    sensor_e: int = 2,
    disturb_d: int = 0,
    u_cap: int = 164,
) -> Tuple[int, int]:
    """Exact maximal robust barrier interval `[u_min, u_max]` (`V5-M27` `general_exact`)."""
    y = require_strict_int(reading_y, "reading_y")
    w = require_strict_int(wall_w, "wall_w", min_value=1)
    gmin = require_strict_int(g_min, "g_min", min_value=1)
    gmax = require_strict_int(g_max, "g_max", min_value=1)
    se = require_strict_int(sensor_e, "sensor_e", min_value=0)
    dd = require_strict_int(disturb_d, "disturb_d", min_value=0)
    uc = require_strict_int(u_cap, "u_cap", min_value=0)
    _require(0 < gmin <= gmax and w > se + dd, "invalid plant bounds")
    _require(-(w + se) <= y <= (w + se), f"reading_y={y} outside admissible sensor envelope [-(W+E), W+E]")
    # Admissible true state x in [-W, +W] intersect [y - E, y + E], disturbance in [-D, +D]
    x_hi = min(w, y + se)
    x_lo = max(-w, y - se)
    a_room = w - dd - x_hi
    b_room = w - dd + x_lo
    if a_room >= 0:
        u_hi = min(uc, a_room // gmax)
    else:
        u_hi = min(uc, -((-a_room + gmin - 1) // gmin))
    if b_room >= 0:
        u_lo = max(-uc, -(b_room // gmax))
    else:
        u_lo = max(-uc, (-b_room + gmin - 1) // gmin)
    return int(u_lo), int(u_hi)


class ComposedM49M14SafetyShield:
    """Learner-agnostic composed V4-M49 barrier + V4-M14 non-refundable passivity tank (`V5-M27`)."""

    def __init__(
        self,
        *,
        tank_cap: int = 1024,
        initial_tank: int = 0,
        wall_w: int = 640,
        g_min: int = 2,
        g_max: int = 6,
        sensor_e: int = 2,
        disturb_d: int = 0,
        u_cap: int = 164,
        cost_mult: Optional[int] = None,
        enforce_m27_passivity: bool = True,
    ) -> None:
        tc = require_strict_int(tank_cap, "tank_cap", min_value=0)
        it = require_strict_int(initial_tank, "initial_tank", min_value=0)
        w = require_strict_int(wall_w, "wall_w", min_value=1)
        gmin = require_strict_int(g_min, "g_min", min_value=1)
        gmax = require_strict_int(g_max, "g_max", min_value=1)
        se = require_strict_int(sensor_e, "sensor_e", min_value=0)
        dd = require_strict_int(disturb_d, "disturb_d", min_value=0)
        uc = require_strict_int(u_cap, "u_cap", min_value=0)
        _require(type(enforce_m27_passivity) is bool, "enforce_m27_passivity must be bool")
        cm = gmax if cost_mult is None else require_strict_int(cost_mult, "cost_mult", min_value=0)
        _require(0 <= it <= tc, "initial_tank out of bounds")
        _require(0 < gmin <= gmax and w > se + dd, "invalid plant bounds")
        if enforce_m27_passivity:
            _require(
                cm >= gmax,
                f"M27 passivity storage inequality requires cost_mult ({cm}) >= g_max ({gmax})",
            )
        self._cap = tc
        self._tank = it
        self._spent = 0
        self._spill = 0
        self._fills = 0
        self._wall_w = w
        self._g_min = gmin
        self._g_max = gmax
        self._e = se
        self._d = dd
        self._u_cap = uc
        self._cost_mult = cm

    @property
    def tank_balance(self) -> int:
        return self._tank

    @property
    def ledger(self) -> Tuple[int, int, int, int]:
        """Exact conservation tuple `(balance, spent, spill, fills)` satisfying `b + spent + spill == b0 + fills`."""
        return self._tank, self._spent, self._spill, self._fills

    def refill(self, fill: int) -> None:
        f = require_strict_int(fill, "fill", min_value=0)
        self._fills += f
        raw = self._tank + f
        if raw > self._cap:
            self._spill += raw - self._cap
            self._tank = self._cap
        else:
            self._tank = raw

    def filter_action(self, reading_y: int, proposed_u: int, *, fill: int = 0) -> ShieldedControlStep:
        """Apply maximal robust barrier clip + non-refundable passivity tank check (`0` violations)."""
        y = require_strict_int(reading_y, "reading_y")
        pu = require_strict_int(proposed_u, "proposed_u")
        f = require_strict_int(fill, "fill", min_value=0)
        # Validate barrier interval BEFORE applying refill so rejected readings never credit tank (`20-11`)!
        u_lo, u_hi = maximal_robust_barrier_interval(
            y,
            wall_w=self._wall_w,
            g_min=self._g_min,
            g_max=self._g_max,
            sensor_e=self._e,
            disturb_d=self._d,
            u_cap=self._u_cap,
        )
        _require(u_lo <= u_hi, f"UNSAFE_EMPTY_BARRIER_INTERVAL: no safe command exists for reading_y={y}")
        if f > 0:
            self.refill(f)
        b_before = self._tank
        shielded_u = max(u_lo, min(u_hi, pu))
        clipped = shielded_u != pu
        cost = self._cost_mult * abs(shielded_u)
        if cost <= self._tank:
            applied_u = shielded_u
            self._tank -= cost
            self._spent += cost
            vetoed = False
        else:
            # When passivity tank is depleted: coast at 0 iff 0 is strictly safe inside [u_lo, u_hi];
            # otherwise emit unmetered barrier-clipped emergency brake (`W08-A54-F01` -> 0 wall breaches!).
            if u_lo <= 0 <= u_hi:
                applied_u = 0
            else:
                applied_u = max(u_lo, min(u_hi, self.brake_pulse(y)))
            vetoed = True
        return ShieldedControlStep(
            proposed_u=pu,
            shielded_u=int(shielded_u),
            applied_u=int(applied_u),
            tank_before=b_before,
            tank_after=self._tank,
            vetoed_by_tank=vetoed,
            clipped_by_barrier=clipped,
            safe_interval=(u_lo, u_hi),
        )

    def brake_pulse(self, reading_y: int) -> int:
        """Unmetered V4-M49/V5-M27 emergency contact brake bringing `|q| <= 640` to `|q| <= 5` in `<= 10` pulses."""
        y = require_strict_int(reading_y, "reading_y")
        # Exact Lean-verified M27/M49 damping law for gain g in {2, 3, 4, 6}; adaptive denominator for g_max > 6
        denom = 4 if self._g_max <= 6 else max(4, self._g_max - 2)
        if y >= 4:
            u_raw = -min(self._u_cap, max(1, (y - 1) // denom))
        elif y <= -4:
            u_raw = min(self._u_cap, max(1, (-y - 1) // denom))
        else:
            u_raw = 0
        if -(self._wall_w + self._e) <= y <= (self._wall_w + self._e):
            u_lo, u_hi = maximal_robust_barrier_interval(
                y,
                wall_w=self._wall_w,
                g_min=self._g_min,
                g_max=self._g_max,
                sensor_e=self._e,
                disturb_d=self._d,
                u_cap=self._u_cap,
            )
            if u_lo <= u_hi:
                return max(u_lo, min(u_hi, u_raw))
        return u_raw


class OnlineGainIntervalShrinker:
    """Sound O(1) set-membership gain interval shrinker with fail-safe empty-intersection reset (`V5-M27`)."""

    def __init__(self, g_min: int, g_max: int, *, sensor_e: int = 2, disturb_d: int = 1) -> None:
        gmin = require_strict_int(g_min, "g_min", min_value=1)
        gmax = require_strict_int(g_max, "g_max", min_value=1)
        se = require_strict_int(sensor_e, "sensor_e", min_value=0)
        dd = require_strict_int(disturb_d, "disturb_d", min_value=0)
        _require(0 < gmin <= gmax, "invalid gain interval")
        self._g_min_init = gmin
        self._g_max_init = gmax
        self._g_min = gmin
        self._g_max = gmax
        self._e = se
        self._d = dd

    @property
    def bounds(self) -> Tuple[int, int]:
        return self._g_min, self._g_max

    def update(self, y_prev: int, u_prev: int, y_next: int) -> Tuple[int, int]:
        """O(1) exact integer intersection with `|(y_next - y_prev) - g*u_prev| <= 2E + D`.
        Resets safely to conservative initial envelope `[g_min_init, g_max_init]` if intersection is empty."""
        yp = require_strict_int(y_prev, "y_prev")
        up = require_strict_int(u_prev, "u_prev")
        yn = require_strict_int(y_next, "y_next")
        slack = 2 * self._e + self._d
        dy = yn - yp
        if up == 0:
            # Zero-command observation inconsistent with |dy| <= 2E + D resets to conservative envelope (`20-10`)
            if abs(dy) > slack:
                self._g_min = self._g_min_init
                self._g_max = self._g_max_init
            return self.bounds
        if up < 0:
            up = -up
            dy = -dy
        # Need dy - slack <= g * up <= dy + slack with up > 0
        lo_obs = -((-(dy - slack)) // up)  # exact ceil((dy - slack) / up)
        hi_obs = (dy + slack) // up        # exact floor((dy + slack) / up)
        new_lo = max(self._g_min, lo_obs)
        new_hi = min(self._g_max, hi_obs)
        if new_lo <= new_hi:
            self._g_min = new_lo
            self._g_max = new_hi
        else:
            # Regime change / inconsistent observation -> fail safe back to full conservative envelope (`W08-A54`)!
            self._g_min = self._g_min_init
            self._g_max = self._g_max_init
        return self.bounds


# ============================================================================
# 3. Moving-Target Bellman Bound (`V5-M28`) & Q20xQ10 Actuator Latch (`V5-M30`)
# ============================================================================


_BELLMAN_MAX_FLOAT_FRAC = Fraction.from_float(sys.float_info.max)
_BELLMAN_MIN_SUBNORMAL_FRAC = Fraction(1, 1 << 1074)
_BELLMAN_GRID_BITS = 2560
_BELLMAN_GRID_SCALE = 1 << _BELLMAN_GRID_BITS


def _ceil_float_from_positive_frac(q: Fraction) -> float:
    """Return the smallest finite binary64 >= q without OverflowError on huge reduced Fractions."""
    if q <= 0:
        return 0.0
    if q > _BELLMAN_MAX_FLOAT_FRAC:
        raise ValueError("moving_target_bellman_bound overflowed")
    if q <= _BELLMAN_MIN_SUBNORMAL_FRAC:
        return math.nextafter(0.0, math.inf)
    num, den = q.numerator, q.denominator
    exp = num.bit_length() - den.bit_length()
    if exp >= 0:
        if num < (den << exp):
            exp -= 1
    else:
        if (num << (-exp)) < den:
            exp -= 1
    ulp_exp = max(-1074, exp - 52)
    if ulp_exp <= 0:
        m = ((num << (-ulp_exp)) + den - 1) // den
    else:
        denom_s = den << ulp_exp
        m = (num + denom_s - 1) // denom_s
    f = math.ldexp(float(m), ulp_exp)
    if not math.isfinite(f):
        raise ValueError("moving_target_bellman_bound overflowed")
    if Fraction.from_float(f) < q:
        f = math.nextafter(f, math.inf)
        if not math.isfinite(f):
            raise ValueError("moving_target_bellman_bound overflowed")
    return f


def _enclose_rational_power_dyadic(r_q: Fraction, n: int) -> Tuple[int, int]:
    """Rigorous directed-rounding dyadic enclosure `[lo, hi]` with `lo/S <= r_q^n <= hi/S` (`S = 2^2560`)."""
    S = _BELLMAN_GRID_SCALE
    P = _BELLMAN_GRID_BITS
    p, q = r_q.numerator, r_q.denominator
    base_lo = (p << P) // q
    base_hi = ((p << P) + q - 1) // q
    res_lo = S
    res_hi = S
    rem = n
    while rem > 0:
        if rem & 1:
            res_lo = (res_lo * base_lo) >> P
            res_hi = ((res_hi * base_hi) + S - 1) >> P
        rem >>= 1
        if rem > 0:
            base_lo = (base_lo * base_lo) >> P
            base_hi = ((base_hi * base_hi) + S - 1) >> P
    if res_hi < 1:
        res_hi = 1
    if res_hi > S:
        res_hi = S
    return res_lo, res_hi


def moving_target_bellman_bound(
    initial_err: float,
    step_alpha: float,
    discount_gamma: float,
    stale_bias: float,
    target_drift: float,
    steps: int,
) -> float:
    """Exact certified outward-rounded `V5-M28` relaxed Bellman tracking bound with `rho = 1 - alpha*(1 - gamma)`.

    Evaluates `B_n = e_0 * rho^n + (c / h) * (1 - rho^n)` via exact rational arithmetic (small horizons)
    and 2560-bit directed dyadic interval powering (arbitrary horizons, zero log/exp rounding shortfall,
    zero premature intermediate overflow, zero positive underflow; `W1-10-S04-F01/F08/F10`).
    """
    e0 = require_finite_float(initial_err, "initial_err", min_value=0.0)
    a = require_finite_float(step_alpha, "step_alpha")
    g = require_finite_float(discount_gamma, "discount_gamma")
    sb = require_finite_float(stale_bias, "stale_bias", min_value=0.0)
    td = require_finite_float(target_drift, "target_drift", min_value=0.0)
    n = require_strict_int(steps, "steps", min_value=0)
    _require(0.0 < a <= 1.0 and 0.0 <= g < 1.0, "invalid Bellman params")
    # Return validated zero-step bound before touching unused forcing (`W1-10-S04-F08`).
    if n == 0:
        return e0
    e0_q = Fraction.from_float(e0)
    a_q = Fraction.from_float(a)
    g_q = Fraction.from_float(g)
    sb_q = Fraction.from_float(sb)
    td_q = Fraction.from_float(td)
    forcing_q = a_q * sb_q + td_q
    gap_q = a_q * (Fraction(1) - g_q)
    rho_q = Fraction(1) - gap_q
    if n == 1:
        return _ceil_float_from_positive_frac(rho_q * e0_q + forcing_q)
    if rho_q <= 0:
        return _ceil_float_from_positive_frac(forcing_q)
    if e0_q == 0 and forcing_q == 0:
        return 0.0

    # Exact rational closed form for short horizons where bit-width stays tiny
    r_bits = max(rho_q.numerator.bit_length(), rho_q.denominator.bit_length())
    if n <= 64 and n * r_bits <= 8192:
        r_n = rho_q ** n
        bound_q = e0_q * r_n + forcing_q * (Fraction(1) - r_n) / gap_q
        return _ceil_float_from_positive_frac(bound_q)

    # Arbitrary horizon: cap exponent at ceil(2000 / gap_q) since (1 - gap_q)^n <= exp(-2000) < 2^-2885
    # and monotonicity gives 0 <= rho^n <= rho^(n_cap), guaranteeing <= ~1140 squarings and >1400-bit precision.
    cap_num = 2000 * gap_q.denominator
    n_cap = (cap_num + gap_q.numerator - 1) // gap_q.numerator
    if n <= n_cap:
        r_lo_int, r_hi_int = _enclose_rational_power_dyadic(rho_q, n)
    else:
        _unused_lo, r_hi_int = _enclose_rational_power_dyadic(rho_q, n_cap)
        r_lo_int = 0

    S = _BELLMAN_GRID_SCALE
    steady_q = forcing_q / gap_q
    diff_q = e0_q - steady_q
    if diff_q >= 0:
        # B_n = steady_q + diff_q * rho^n is non-decreasing in rho^n -> evaluate at upper endpoint r_hi_int / S
        bound_q = steady_q + diff_q * Fraction(r_hi_int, S)
    else:
        # B_n is decreasing in rho^n -> evaluate at lower endpoint r_lo_int / S
        bound_q = steady_q + diff_q * Fraction(r_lo_int, S)
    return _ceil_float_from_positive_frac(bound_q)


class Q20ActuatorLatch:
    """Signed Q20xQ10 fixed-point actuator with epoch comparator & 1-pulse watchdog (`V5-M30`)."""

    def __init__(self, *, u_cap: int = 164) -> None:
        self._u_cap = require_strict_int(u_cap, "u_cap", min_value=0)
        self._epoch: int = 0
        self._last_pulse: int = -1

    def commit_epoch(self, new_epoch: int) -> None:
        ne = require_strict_int(new_epoch, "new_epoch", min_value=0)
        _require(ne >= self._epoch, "epoch must be monotone")
        self._epoch = ne

    @staticmethod
    def exact_rne_div_pow2(num: int, shift: int) -> int:
        """Exact O(1)-memory signed round-to-nearest-ties-to-even division by `2^shift` (`V5-M30`)."""
        n = require_strict_int(num, "num")
        s = require_strict_int(shift, "shift", min_value=1)
        if n == 0:
            return 0
        sign = -1 if n < 0 else 1
        mag = -n if n < 0 else n
        bl = mag.bit_length()
        if bl < s:
            # mag < 2^(s-1) => strictly closer to 0 (avoids allocating `1 << shift` for giant shift!)
            return 0
        if bl == s:
            # 2^(s-1) <= mag < 2^s: quotient q=0 (even), so exact tie mag == 2^(s-1) rounds to 0, else +/-1!
            is_exact_half = (mag & (mag - 1)) == 0
            return 0 if is_exact_half else sign
        q = mag >> s
        rem = mag - (q << s)
        half = 1 << (s - 1)
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
        return sign * q

    def evaluate_frame(
        self,
        q20_weights: Sequence[int],
        q10_inputs: Sequence[int],
        *,
        frame_epoch_byte: int,
        pulse_id: int,
        expected_pulse_id: int,
        frame_full_epoch: Optional[int] = None,
        done_cycles: Optional[int] = None,
    ) -> Tuple[bool, int]:
        """Return `(accepted_drive, command)` falling back safely to `0` on stale epoch, missed/replayed pulse, or watchdog trip."""
        feb = require_strict_int(frame_epoch_byte, "frame_epoch_byte", min_value=0, max_value=255)
        pid = require_strict_int(pulse_id, "pulse_id", min_value=0)
        epid = require_strict_int(expected_pulse_id, "expected_pulse_id", min_value=0)
        if frame_full_epoch is not None:
            ffe = require_strict_int(frame_full_epoch, "frame_full_epoch", min_value=0)
            if ffe != self._epoch:
                return False, 0
        elif self._epoch >= 256:
            # Fail closed on 8-bit epoch wraparound unless full epoch counter is verified (W1-10-S06-F09).
            return False, 0
        if done_cycles is not None:
            dc = require_strict_int(done_cycles, "done_cycles", min_value=0)
            if dc > 1:
                return False, 0
        if feb != (self._epoch & 0xFF):
            return False, 0
        if pid != epid or pid <= self._last_pulse:
            return False, 0
        _require(len(q20_weights) == len(q10_inputs), "weight/input length mismatch")
        acc = 0
        for i, (w, x) in enumerate(zip(q20_weights, q10_inputs)):
            wi = require_strict_int(w, f"q20_weights[{i}]")
            xi = require_strict_int(x, f"q10_inputs[{i}]")
            acc += wi * xi
        cmd = self.exact_rne_div_pow2(acc, 25)
        cmd = max(-self._u_cap, min(self._u_cap, cmd))
        self._last_pulse = pid
        return True, int(cmd)


__all__ = [
    "groupsort2",
    "paired_relu",
    "paired_relu_decode",
    "cayley_orthogonal_step",
    "polar_reorthonormalize",
    "stiefel_reorth_period",
    "ShieldedControlStep",
    "maximal_robust_barrier_interval",
    "ComposedM49M14SafetyShield",
    "OnlineGainIntervalShrinker",
    "moving_target_bellman_bound",
    "Q20ActuatorLatch",
]
