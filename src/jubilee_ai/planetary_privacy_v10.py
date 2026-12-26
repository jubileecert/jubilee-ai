"""Jubilee AI v10.0 — Planetary Privacy, Precision-Banded Accrual & Robust Pooling.

Pure-NumPy + Python stdlib production implementations of the planetary privacy laws
established in Revision 2 of the Planetary Mathematical Synthesis and the v10 Dreamers:

- ``PrecisionBandedAccrualMechanism`` (``V10-D09``, ``CT2``):
  Exact B-banded precision matrix Q = Sigma^{-1} enforcing zero post-deletion privacy
  accrual beyond tick j + B - 1, including formal-audit's exact B=1 radical recurrence
  (kappa ~ T^{1/4}), precision-banded block-lift & Toeplitz Wtaper constructions
  (beating hard block restarts by ~6x in kappa / ~36x in cohort size N*), and a causal
  forward Cholesky whitener sampler W N = xi needing only B prior noise values.

- ``RankOneToeplitzJoinLeaveMechanism`` (``V10-D03``, ``CT2``):
  Signed join-leave lower-triangular Toeplitz square-root mechanism R^2 = A
  (f_k = C(2k,k)/4^k), exact Dirichlet path-Laplacian lower bound sqrt(2)/pi * ln T,
  and formal-audit's rank-one precision family H_rho = M - rho * 1 1^T / T^2 (asymptotically
  sharp; cutting finite cohort crossover sizes N* by up to ~19.6% over the CT2 cap).

- ``DiscreteGaussianScaleCalibrator`` (``V10-D05``):
  Exact worst-case relative GDP inflation 2s * Phi^{-1}((1 + 1/Z_s)/2) computed via
  zero-cancellation log-tail inversion (Mills continued fraction) with sharp leading
  excess 1/(24 s^2), computing the exact minimal integer grid scale s* for DelSHA == 0
  discrete-Gaussian mechanisms, plus non-flat eigengap crossover ratio N*_nonflat vs flat proxy.

- ``CrossColumnRobustPrivatePool`` (``V10-D06``, ``V5M01``, ``V7M07``):
  Simultaneously Byzantine-robust, private (single-release GDP or bound continual stream),
  and exact-deletion (DelSHA == 0) inward-rounded integer ledger tracking
  (n, sum z_i, sum z_i (z_i^T W)) with the optimal cross-column clean-completion spectral
  gate ||Y - a V||_op <= a (+ margin).

- ``SovereignVsCommonsGate`` (``CT1``, ``V10-D07``, ``V9M35``):
  Exact Neyman-Pearson ROC trade-off gate proving sovereign personal skills (98%/2%) require
  mu >= 2 * Phi^{-1}(0.98) ~= 4.107498 (> 4.10749, forcing Zone-1 isolation at mu <= 4.1)
  plus per-user shared-pool subscription cap auditing.
"""

from __future__ import annotations

import hashlib
import math
import sys
import threading
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from statistics import NormalDist
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ._guards import require_finite_float, require_strict_int

_STD_NORMAL = NormalDist(0.0, 1.0)
_PI_DEC_STR = "3.14159265358979323846264338327950288419716939937510582097494459"


def _require_pos_int(value: int, name: str) -> int:
    return require_strict_int(value, name, min_value=1)


def _require_pos_float(value: float, name: str) -> float:
    return require_finite_float(value, name, min_value=0.0, strict_min=True)


def _require_nonneg_float(value: float, name: str) -> float:
    return require_finite_float(value, name, min_value=0.0)


def _require_unit_open_float(value: float, name: str) -> float:
    return require_finite_float(value, name, min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)


def _safe_l2_norm(x: np.ndarray) -> float:
    """Overflow- and underflow-safe Euclidean norm of a 1D finite float64 vector."""
    if x.size == 0:
        return 0.0
    m = float(np.max(np.abs(x)))
    if m == 0.0:
        return 0.0
    scaled = x / m
    return m * float(np.linalg.norm(scaled))


def _clip_vector_l2_safe(x: np.ndarray, radius: float) -> np.ndarray:
    """Clip 1D vector x strictly onto B_radius in exact Fraction arithmetic without norm overflow (A05/R3A-09)."""
    if x.size == 0:
        return x.copy()
    if not np.all(np.isfinite(x)):
        return x.copy()
    m = float(np.max(np.abs(x)))
    if m == 0.0:
        return x.copy()
    u = x / m
    nu = float(np.linalg.norm(u))
    out = ((u / nu) * radius).copy() if (m > radius or (nu > (radius / m))) else x.copy()
    r_q = Fraction(radius)
    r_sq_q = r_q * r_q
    row_q = [Fraction(float(v)) for v in out]
    sq_q = sum(q * q for q in row_q)
    while sq_q > r_sq_q:
        best_j = max(range(out.size), key=lambda j: abs(row_q[j]))
        if row_q[best_j] == 0:
            break
        new_v = math.nextafter(float(out[best_j]), 0.0)
        new_q = Fraction(new_v)
        sq_q = sq_q - (row_q[best_j] * row_q[best_j]) + (new_q * new_q)
        out[best_j] = new_v
        row_q[best_j] = new_q
    return out


def _dec_to_float_up(val: Decimal) -> float:
    """Round a non-negative high-precision Decimal strictly upward to binary64."""
    f = float(val)
    if not math.isfinite(f):
        return f
    if Fraction(f) < Fraction(val):
        f = math.nextafter(f, math.inf)
    return f


def _frac_to_float_up(val: Fraction) -> float:
    """Round a non-negative exact Fraction strictly upward to binary64 without intermediate Decimal drift."""
    if val <= 0:
        return 0.0
    if val > Fraction(sys.float_info.max):
        return math.inf
    f = float(val)
    if not math.isfinite(f):
        return f
    if Fraction(f) < val:
        f = math.nextafter(f, math.inf)
    return f


def _dec_to_float_down(val: Decimal) -> float:
    """Round a non-negative high-precision Decimal strictly downward to binary64."""
    f = float(val)
    if not math.isfinite(f):
        return math.nextafter(math.inf, 0.0) if f > 0.0 else 0.0
    if f > 0.0 and Fraction(f) > Fraction(val):
        f = math.nextafter(f, 0.0)
    return max(0.0, f)


_PI_CACHE: Dict[int, Decimal] = {}


def _dec_pi(prec: int) -> Decimal:
    """Compute pi to at least `prec` decimal digits using Gauss-Legendre AGM (cached)."""
    p = max(80, int(prec))
    cached = _PI_CACHE.get(p)
    if cached is not None:
        return cached
    with localcontext() as ctx:
        ctx.rounding = ROUND_HALF_EVEN
        ctx.prec = p + 12
        a = Decimal(1)
        b = Decimal(1) / Decimal(2).sqrt()
        t = Decimal("0.25")
        k = Decimal(1)
        tol = Decimal(10) ** (-(p + 4))
        for _ in range(16):
            an = (a + b) * Decimal("0.5")
            bn = (a * b).sqrt()
            diff = a - an
            t -= k * diff * diff
            a, b = an, bn
            k *= Decimal(2)
            if abs(a - b) < tol:
                break
        res = ((a + b) * (a + b)) / (Decimal(4) * t)
    with localcontext() as ctx:
        ctx.rounding = ROUND_HALF_EVEN
        ctx.prec = p
        final = +res
    _PI_CACHE[p] = final
    return final


def _dec_erf_pos(x: Decimal) -> Decimal:
    """High-precision erf(x) for x >= 0 using the active Decimal localcontext precision (zero cancellation)."""
    if x <= 0:
        return Decimal(0)
    with localcontext() as ctx:
        prec = ctx.prec
        ctx.rounding = ROUND_HALF_EVEN
        ctx.prec = prec + 12
        pi = _dec_pi(ctx.prec)
        sqrt_pi = pi.sqrt()
        # Split chosen so hypergeometric series & Stieltjes CF both reach full prec cleanly
        split = Decimal(str(max(3.5, math.sqrt(prec * 0.45))))
        if x <= split:
            x2 = x * x
            two_x2 = Decimal(2) * x2
            term = x
            total = term
            tol = Decimal(10) ** (-(prec + 6))
            max_n = max(160, int(prec * 4))
            for n in range(1, max_n):
                term = term * two_x2 / Decimal(2 * n + 1)
                total += term
                if term < tol * total:
                    break
            res = (Decimal(2) / sqrt_pi) * (-x2).exp() * total
        else:
            res = Decimal(1) - _dec_erfc_pos(x)
        ctx.prec = prec
        return +res


def _dec_erfc_pos(x: Decimal) -> Decimal:
    """High-precision erfc(x) for x >= 0 using the active Decimal localcontext precision (R4A-12)."""
    if x <= 0:
        return Decimal(1)
    with localcontext() as ctx:
        prec = ctx.prec
        ctx.rounding = ROUND_HALF_EVEN
        split = Decimal(str(max(3.5, math.sqrt(prec * 0.45))))
        if x <= split:
            # Guard digits cover full 1 - erf(x) ~ exp(-x^2) cancellation so all `prec` digits stay exact (R4A-12)
            loss_digits = int(math.ceil(float(x * x) / math.log(10.0))) + 18
            ctx.prec = prec + loss_digits
            res = Decimal(1) - _dec_erf_pos(x)
        else:
            ctx.prec = prec + 18
            pi = _dec_pi(ctx.prec)
            sqrt_pi = pi.sqrt()
            sqrt2 = Decimal(2).sqrt()
            u = sqrt2 * x
            depth = max(180, int(prec * 4))
            cf = Decimal(0)
            for m in range(depth, 0, -1):
                cf = Decimal(m) / (u + cf)
            res = (-(x * x)).exp() * sqrt2 / (sqrt_pi * (u + cf))
        ctx.prec = prec
        return +res


def _dec_log1p_small(x: Decimal, prec: int) -> Decimal:
    """Full-precision log(1 + x) for |x| < 1e-3 without loss of significance (R3A-03, R4A-01)."""
    if x == 0:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.rounding = ROUND_HALF_EVEN
        ctx.prec = prec + 16
        tol = Decimal(10) ** (-(prec + 8))
        total = Decimal(0)
        pow_t = +x
        sign = Decimal(1)
        for j in range(1, prec + 64):
            term = sign * pow_t / Decimal(j)
            total += term
            if abs(term) < tol * max(Decimal(1), abs(total)):
                break
            pow_t *= x
            sign = -sign
        ctx.prec = prec
        return +total


def _dec_mills_denom(u: Decimal, prec: int) -> Decimal:
    """High-precision 1 / M(u) = phi(u) / Phi(-u) = u + cf(u) for u > 0 (zero cancellation, R4A-01)."""
    with localcontext() as ctx:
        ctx.rounding = ROUND_HALF_EVEN
        ctx.prec = prec + 16
        u_loc = +u
        if u_loc >= Decimal("1e6"):
            # Even-depth Stieltjes CF converges super-rapidly for large u: error < (depth!)/(u^(2*depth))
            depth = 24
        else:
            depth = max(180, int(prec * 4))
        cf = Decimal(0)
        for m in range(depth, 0, -1):
            cf = Decimal(m) / (u_loc + cf)
        ctx.prec = prec
        return +(u_loc + cf)


def _dec_log_phi_neg(u: Decimal) -> Decimal:
    """High-precision log Phi(-u) for u >= 0 using the active Decimal localcontext precision."""
    with localcontext() as ctx:
        prec = ctx.prec
        ctx.rounding = ROUND_HALF_EVEN
        ctx.prec = prec + 16
        sqrt2 = Decimal(2).sqrt()
        tail_cut = Decimal(str(max(5.0, math.sqrt(prec * 0.90))))
        if u <= tail_cut:
            p = Decimal("0.5") * _dec_erfc_pos(u / sqrt2)
            res = p.ln()
        else:
            pi = _dec_pi(ctx.prec)
            inv_mills = _dec_mills_denom(u, ctx.prec)
            res = -Decimal("0.5") * u * u - Decimal("0.5") * (Decimal(2) * pi).ln() - inv_mills.ln()
        ctx.prec = prec
        return +res


def _dec_inv_log_phi_neg(log_q: Decimal) -> Decimal:
    """Certified high-precision upper endpoint u >= -Phi^{-1}(exp(log_q)) for log_q <= -ln(2) (R4A-01)."""
    with localcontext() as ctx:
        prec = ctx.prec
        ctx.rounding = ROUND_HALF_EVEN
        # Extra working digits to resolve O(u^2) vs O(log u) cleanly in log-space
        lq_mag = abs(log_q)
        extra_digits = max(20, int(lq_mag.adjusted()) + 20) if lq_mag > Decimal(1) else 20
        ctx.prec = min(prec + extra_digits, prec + 240)
        neg_ln2 = -(Decimal(2).ln())
        if log_q >= neg_ln2:
            return Decimal(0)
        u0 = (-Decimal(2) * log_q).sqrt()
        if u0 < Decimal("0.5"):
            u0 = Decimal("0.5")
        lo = Decimal(0)
        hi = u0
        while _dec_log_phi_neg(hi) > log_q:
            lo = hi
            hi *= Decimal(2)
        for _ in range(28):
            mid = (lo + hi) * Decimal("0.5")
            if _dec_log_phi_neg(mid) > log_q:
                lo = mid
            else:
                hi = mid
        u = (lo + hi) * Decimal("0.5")
        pi = _dec_pi(ctx.prec)
        log_sqrt2pi = Decimal("0.5") * (Decimal(2) * pi).ln()
        tail_cut = Decimal(str(max(5.0, math.sqrt(ctx.prec * 0.90))))
        tol = Decimal(10) ** (-(prec + 4))
        for _ in range(48):
            lp = _dec_log_phi_neg(u)
            diff = lp - log_q
            if diff > 0:
                lo = u
            else:
                hi = u
            if (hi - lo) <= tol * max(Decimal(1), hi):
                break
            if u > tail_cut:
                # Exact cancellation-free derivative: -d/du log Phi(-u) = phi(u)/Phi(-u) = 1/M(u) = u + cf(u)
                neg_fprime = _dec_mills_denom(u, ctx.prec)
            else:
                neg_fprime = (-Decimal("0.5") * u * u - log_sqrt2pi - lp).exp()
            step = diff / neg_fprime
            u_new = u + step
            if u_new <= lo or u_new >= hi:
                u = (lo + hi) * Decimal("0.5")
            else:
                u = u_new
        # Tighten verified bracket [lo, hi] around u to within 3*10^-(prec+2) (fixes concave one-sided Newton bracket!)
        eps_rel = Decimal(10) ** (-(prec + 2))
        u_lo = u * (Decimal(1) - eps_rel)
        u_hi = u * (Decimal(1) + eps_rel)
        if u_lo > lo and _dec_log_phi_neg(u_lo) > log_q:
            lo = u_lo
        if u_hi < hi and _dec_log_phi_neg(u_hi) <= log_q:
            hi = u_hi
        if (hi - lo) > Decimal(3) * eps_rel * max(Decimal(1), hi):
            for _ in range(prec * 4 + 32):
                if (hi - lo) <= tol * max(Decimal(1), hi):
                    break
                mid = (lo + hi) * Decimal("0.5")
                if _dec_log_phi_neg(mid) > log_q:
                    lo = mid
                else:
                    hi = mid
        # Return verified upper endpoint hi (rounded strictly upward to prec digits)
        ctx.prec = prec
        ctx.rounding = ROUND_CEILING
        return +hi


def _dec_inv_norm_cdf_frac(p_q: Fraction, prec: int = 120) -> Decimal:
    """High-precision Phi^{-1}(p_q) for exact rational 0 < p_q < 1 (R3A-12)."""
    with localcontext() as ctx:
        ctx.rounding = ROUND_HALF_EVEN
        ctx.prec = max(100, int(prec))
        half = Fraction(1, 2)
        if p_q == half:
            return Decimal(0)
        if p_q < half:
            log_p = Decimal(p_q.numerator).ln() - Decimal(p_q.denominator).ln()
            return -_dec_inv_log_phi_neg(log_p)
        q_q = Fraction(1, 1) - p_q
        log_q = Decimal(q_q.numerator).ln() - Decimal(q_q.denominator).ln()
        return _dec_inv_log_phi_neg(log_q)


def _exact_toeplitz_max_interval_energy_frac(w: np.ndarray, horizon: int) -> Fraction:
    """Exact Fraction max_{d=1..T} ||W_unit * 1_{[0,d)}||_2^2 in O(B^2) time even for T=10^9 (A07)."""
    T = _require_pos_int(horizon, "horizon")
    bw = int(w.size) - 1
    w_q = [Fraction(float(c)) for c in w]
    # Prefix sums h[k] = sum_{i=0}^k w_q[i]; constant h_inf for all k >= bw
    h_q: List[Fraction] = []
    acc = Fraction(0, 1)
    for c in w_q:
        acc += c
        h_q.append(acc)
    h_inf = h_q[-1]
    h_inf_sq = h_inf * h_inf
    # Prefix sums of h_k^2 for k < min(T, bw)
    head_len = min(T, bw)
    head_sq_pref: List[Fraction] = [Fraction(0, 1)]
    for k in range(head_len):
        head_sq_pref.append(head_sq_pref[-1] + h_q[k] * h_q[k])

    def _h_at(idx: int) -> Fraction:
        return h_q[idx] if idx < bw else h_inf

    def _energy_exact(d: int) -> Fraction:
        # First sum: sum_{k=0}^{d-1} h_k^2
        if d <= head_len:
            s1 = head_sq_pref[d]
        else:
            s1 = head_sq_pref[head_len] + Fraction(d - head_len, 1) * h_inf_sq
        # Second sum: sum_{k=0}^{min(bw - 1, T - 1 - d)} (h_{k+d} - h_k)^2 (for k >= bw, h_{k+d} == h_k == h_inf!)
        lim2 = min(bw, T - d)
        s2 = Fraction(0, 1)
        for k in range(lim2):
            diff = _h_at(k + d) - h_q[k]
            s2 += diff * diff
        return s1 + s2

    # Candidate durations: [1, min(T, 2*bw + 2)] union [max(1, T - bw), T] provably contains exact global max!
    cands: List[int] = list(range(1, min(T, 2 * bw + 2) + 1))
    tail_start = max(min(T, 2 * bw + 2) + 1, T - bw)
    if tail_start <= T:
        cands.extend(range(tail_start, T + 1))
    best_e = Fraction(0, 1)
    for d in cands:
        e_d = _energy_exact(d)
        if e_d > best_e:
            best_e = e_d
    return best_e


def _dec_sqrt_frac_up(q: Fraction) -> float:
    """Directed-upward binary64 square root of a non-negative Fraction (f^2 >= q; F06/F11)."""
    if q <= 0:
        return 0.0
    if q.denominator == 1:
        s_int = math.isqrt(q.numerator)
        if s_int * s_int == q.numerator:
            try:
                f = float(s_int)
            except OverflowError:
                return float("inf")
            if not math.isfinite(f):
                return float("inf")
            while Fraction(f) * Fraction(f) < q:
                f = math.nextafter(f, math.inf)
                if not math.isfinite(f):
                    return float("inf")
            return f
    with localcontext() as ctx:
        ctx.prec = 64
        r = (Decimal(q.numerator) / Decimal(q.denominator)).sqrt()
        try:
            f = float(r)
        except OverflowError:
            return float("inf")
    if not math.isfinite(f):
        return float("inf")
    if f == 0.0:
        f = math.nextafter(0.0, math.inf)
    while Fraction(f) * Fraction(f) < q:
        f = math.nextafter(f, math.inf)
        if not math.isfinite(f):
            return float("inf")
    while f > 0.0:
        prev = math.nextafter(f, 0.0)
        if prev > 0.0 and Fraction(prev) * Fraction(prev) >= q:
            f = prev
        else:
            break
    return f


def _dec_sqrt_frac_down(q: Fraction) -> float:
    """Directed-downward binary64 square root of a non-negative Fraction (f^2 <= q; F06)."""
    if q <= 0:
        return 0.0
    if q.denominator == 1:
        s_int = math.isqrt(q.numerator)
        if s_int * s_int == q.numerator:
            try:
                f = float(s_int)
            except OverflowError:
                return math.nextafter(math.inf, 0.0)
            if not math.isfinite(f):
                return math.nextafter(math.inf, 0.0)
            while f > 0.0 and Fraction(f) * Fraction(f) > q:
                f = math.nextafter(f, 0.0)
            return max(0.0, f)
    with localcontext() as ctx:
        ctx.prec = 64
        r = (Decimal(q.numerator) / Decimal(q.denominator)).sqrt()
        try:
            f = float(r)
        except OverflowError:
            return math.nextafter(math.inf, 0.0)
    if not math.isfinite(f):
        return math.nextafter(math.inf, 0.0)
    while f > 0.0 and Fraction(f) * Fraction(f) > q:
        f = math.nextafter(f, 0.0)
    while True:
        nxt = math.nextafter(f, math.inf)
        if math.isfinite(nxt) and Fraction(nxt) * Fraction(nxt) <= q:
            f = nxt
        else:
            break
    return max(0.0, f)


def _one_tick_radical_optimum_bounds(horizon: int) -> Tuple[float, float]:
    """Certified directed (lower, upper) binary64 enclosure for B=1 optimal kappa_star(horizon, 1) (F06)."""
    n = _require_pos_int(horizon, "horizon")
    if n == 1:
        return 1.0, 1.0
    if n == 2:
        q2 = Fraction(4, 3)
        return _dec_sqrt_frac_down(q2), _dec_sqrt_frac_up(q2)
    if n == 3:
        q3 = Fraction(5, 3)
        return _dec_sqrt_frac_down(q3), _dec_sqrt_frac_up(q3)
    if n <= 2048:
        m = n // 2
        d1 = Decimal(1)
        d2 = Decimal(2)
        d3 = Decimal(3)
        x_lo = Decimal(0)
        x_hi = Decimal(0)
        with localcontext() as ctx:
            ctx.prec = 40
            for _ in range(m):
                ctx.rounding = ROUND_FLOOR
                rad_lo = (x_lo * x_lo + x_lo + d1).sqrt()
                x_lo = (x_lo - d1 + d2 * rad_lo) / d3
                ctx.rounding = ROUND_CEILING
                rad_hi = (x_hi * x_hi + x_hi + d1).sqrt()
                x_hi = (x_hi - d1 + d2 * rad_hi) / d3
            if n % 2 == 1:
                ctx.rounding = ROUND_FLOOR
                v_lo = d1 + d2 * x_lo
                k_lo_dec = v_lo.sqrt()
                ctx.rounding = ROUND_CEILING
                v_hi = d1 + d2 * x_hi
                k_hi_dec = v_hi.sqrt()
            else:
                ctx.rounding = ROUND_FLOOR
                v_lo = d2 * (x_lo * (d1 + x_lo)).sqrt()
                k_lo_dec = v_lo.sqrt()
                ctx.rounding = ROUND_CEILING
                v_hi = d2 * (x_hi * (d1 + x_hi)).sqrt()
                k_hi_dec = v_hi.sqrt()
        return _dec_to_float_down(k_lo_dec), _dec_to_float_up(k_hi_dec)
    k_est, _ = one_tick_radical_optimum(n)
    return k_est * (1.0 - 1e-11), k_est * (1.0 + 1e-11)


def toeplitz_sqrt_coeffs(horizon: int) -> np.ndarray:
    """Return f_k = C(2k, k) / 4^k for k = 0 .. horizon - 1 via exact recurrence."""
    T = _require_pos_int(horizon, "horizon")
    f = np.empty(T, dtype=np.float64)
    f[0] = 1.0
    for k in range(T - 1):
        f[k + 1] = f[k] * (2.0 * k + 1.0) / (2.0 * (k + 1.0))
    return f


def dirichlet_laplacian_lower_bound(horizon: int) -> float:
    """Exact inverse Dirichlet path-Laplacian lower bound b_T on signed join-leave kappa (V10-D03).

    b_T = (1 / (sqrt(2) * T)) * sum_{k=1}^T csc(pi * k / (2 * (T + 1))).
    """
    T = _require_pos_int(horizon, "horizon")
    k = np.arange(1, T + 1, dtype=np.float64)
    s = np.sum(1.0 / np.sin(math.pi * k / (2.0 * (T + 1.0))))
    return float(s / (math.sqrt(2.0) * float(T)))


def one_tick_radical_optimum(horizon: int) -> Tuple[float, np.ndarray]:
    """Exact V10-D09 B=1 radical recurrence returning (kappa_star(T, 1), edge_correlations r_1..r_{T-1})."""
    n = _require_pos_int(horizon, "horizon")
    if n == 1:
        return 1.0, np.zeros(0, dtype=np.float64)
    m = n // 2
    x = 0.0
    r_left = np.empty(m, dtype=np.float64)
    for i in range(m):
        x = (x - 1.0 + 2.0 * math.sqrt(x * x + x + 1.0)) / 3.0
        r_left[i] = math.sqrt(x / (1.0 + x))
    if n % 2 == 1:
        v_n = 1.0 + 2.0 * x
        r = np.concatenate([r_left, r_left[::-1]])
    else:
        v_n = 2.0 * math.sqrt(x * (1.0 + x))
        r = np.concatenate([r_left, r_left[:-1][::-1]])
    return math.sqrt(v_n), r


def _toeplitz_whitener_exact_kappa_and_energy(w: np.ndarray, horizon: int) -> Tuple[float, Fraction, float]:
    """Compute exact certified (kappa_ub, E_max_frac, ell_norm_fsum) for a causal Toeplitz whitener (A07)."""
    T = _require_pos_int(horizon, "horizon")
    if w.ndim != 1 or w.size == 0 or abs(float(w[0]) - 1.0) > 1e-12:
        raise ValueError("Toeplitz whitener must be 1D with w[0] == 1.0")
    bw = int(w.size) - 1
    ell = np.zeros(T, dtype=np.float64)
    ell[0] = 1.0
    if bw > 0:
        w_tail = w[1:]
        for k in range(1, T):
            lo = max(0, k - bw)
            span = k - lo
            ell[k] = -float(np.dot(w_tail[:span], ell[k - 1 : lo - 1 if lo > 0 else None : -1]))
    ell_norm_sq = math.fsum((float(v) * float(v) for v in ell))
    ell_norm = math.sqrt(max(0.0, ell_norm_sq))
    max_energy_q = _exact_toeplitz_max_interval_energy_frac(w, T)
    d_min = _dec_sqrt_frac_up(max_energy_q)
    # Conservative relative slack scaling with T * eps_mach covers float64 recurrence error in ell_k
    ell_rel_guard = 1.0 + max(1e-11, 16.0 * float(T) * 2.220446049250313e-16)
    kap_ub = math.nextafter(d_min * ell_norm * ell_rel_guard, math.inf)
    # Also ensure kap_ub / ell_norm >= d_min strictly in exact rational arithmetic
    while Fraction(kap_ub / ell_norm) * Fraction(kap_ub / ell_norm) < max_energy_q:
        kap_ub = math.nextafter(kap_ub, math.inf)
    return kap_ub, max_energy_q, ell_norm


def _toeplitz_whitener_exact_kappa(w: np.ndarray, horizon: int) -> float:
    """Compute certified outward kappa for a causal Toeplitz whitener w (w[0] = 1) over `horizon`."""
    kap_ub, _, _ = _toeplitz_whitener_exact_kappa_and_energy(w, horizon)
    return kap_ub


@dataclass(frozen=True)
class PrecisionBandReport:
    """Verified metrics for a B-banded precision accrual mechanism (V10-D09)."""

    horizon: int
    bandwidth: int
    kappa_mechanism: float
    kappa_lower_bound: float
    kappa_lift_upper: float
    kappa_block_restart: float
    kappa_instant_freeze: float
    max_post_window_whitener_leak: float
    cohort_savings_vs_restart_x: float
    cohort_savings_vs_freeze_x: float


class PrecisionBandedAccrualMechanism:
    """Exact B-banded precision accrual mechanism (V10-D09, CT2).

    Guarantees ZERO post-deletion privacy accrual past tick ``j + B - 1`` because
    the causal Cholesky whitener ``W = L^{-1}`` is strictly lower ``B``-banded
    (equivalently precision ``Q = W^T W = Sigma^{-1}`` is symmetric ``B``-banded).

    Supports:
    - ``B = 0``: Exact instant-freeze diagonal mechanism (``kappa = sqrt(T)``).
    - ``B = 1``: formal-audit's exact unique radical optimizer (``kappa ~ T^{1/4}``).
    - ``B >= 1``: Exact ``Wtaper`` B-banded Toeplitz whitener & analytic block-lift bound
      ``sqrt(v_m) + D_B`` beating hard block restarts by up to ~6x in kappa (~36x in N*).
    """

    def __init__(self, horizon: int, bandwidth: int) -> None:
        self.horizon = _require_pos_int(horizon, "horizon")
        if isinstance(bandwidth, bool) or not isinstance(bandwidth, int) or bandwidth < 0:
            raise ValueError(f"bandwidth must be a non-negative integer, got {bandwidth!r}")
        self.bandwidth = min(bandwidth, self.horizon - 1)
        self._kappa: Optional[float] = None
        self._whitener_taps: Optional[np.ndarray] = None
        self._one_tick_r: Optional[np.ndarray] = None
        self._max_interval_energy_q: Optional[Fraction] = None
        self._ell_norm_fsum: Optional[float] = None
        self._build()

    def _build(self) -> None:
        T = self.horizon
        B = self.bandwidth
        if B == 0:
            # Directed-upward binary64 sqrt verifies f^2 >= T even on large perfect squares like (2^53+1)^2 (F06)
            self._kappa = _dec_sqrt_frac_up(Fraction(T, 1))
            self._whitener_taps = np.array([1.0], dtype=np.float64)
            return
        if B == 1:
            k1, r = one_tick_radical_optimum(T)
            _, k1_hi = _one_tick_radical_optimum_bounds(T)
            # Conservative outward slack prevents binary64 interval excess > 1 (C01-25, F06)
            self._kappa = max(k1_hi, k1 * (1.0 + 1e-12))
            self._one_tick_r = r
            return
        # B >= 2: Build B-banded Toeplitz Wtaper whitener (includes dyadic 53/64 improving T=14, B=2; F07)
        p = B + 1
        f = toeplitz_sqrt_coeffs(p)
        g = np.empty(p, dtype=np.float64)
        g[0] = 1.0
        g[1:] = f[1:] - f[:-1]
        half_start = p // 2
        tail_len = p - half_start
        best_kappa = float("inf")
        best_w = g.copy()
        best_e_q = Fraction(0, 1)
        best_ell_norm = 1.0
        for delta in (0.15, 0.40, 0.70, 53.0 / 64.0, 1.0):
            w = g.copy()
            w[half_start:] -= (1.0 - delta) * f[B] / float(tail_len)
            kap, e_q, ell_n = _toeplitz_whitener_exact_kappa_and_energy(w, T)
            if kap < best_kappa:
                best_kappa = kap
                best_w = w
                best_e_q = e_q
                best_ell_norm = ell_n
        self._kappa = best_kappa
        self._whitener_taps = best_w
        self._max_interval_energy_q = best_e_q
        self._ell_norm_fsum = best_ell_norm

    @property
    def kappa(self) -> float:
        if self._kappa is None:
            raise RuntimeError("Mechanism was not initialized")
        return self._kappa

    @staticmethod
    def _ct2_block_max_interval_energy(block_len: int) -> Tuple[float, float]:
        """Return exact (c_L, D_max(L)) for a single unscaled CT2 block of length L."""
        if block_len <= 0:
            return 0.0, 0.0
        if block_len == 1:
            return 1.0, 1.0
        f = toeplitz_sqrt_coeffs(block_len)
        c_pref = np.concatenate([[0.0], np.cumsum(f * f)])
        c_L = float(c_pref[block_len])
        lo, hi = 1, block_len
        f_last = float(f[block_len - 1])
        while lo < hi:
            mid = (lo + hi) // 2
            bracket = (2.0 * (2 * block_len - 1) / (2 * mid + 1)) * f_last - float(f[block_len - 1 - mid])
            if bracket >= 0.0:
                lo = mid + 1
            else:
                hi = mid
        best_l = lo
        cross = float(np.dot(f[: block_len - best_l], f[best_l:block_len])) if best_l < block_len else 0.0
        d_max = float(c_pref[block_len] + c_pref[block_len - best_l] - 2.0 * cross)
        return c_L, max(0.0, d_max)

    def analytic_bounds(self) -> Tuple[float, float, float]:
        """Return certified (lower_bound, lift_upper_bound, calibrated_hard_block_restart_kappa) from V10-D09 Eq. (5)."""
        T = self.horizon
        B = self.bandwidth
        if B == 0:
            lo = _dec_sqrt_frac_down(Fraction(T, 1))
            hi = _dec_sqrt_frac_up(Fraction(T, 1))
            return lo, hi, hi
        m = (T + B - 1) // B
        k_m_lo, k_m_hi = _one_tick_radical_optimum_bounds(m)
        n_T = dirichlet_laplacian_lower_bound(T) * (1.0 - 1e-11)
        lower = max(k_m_lo, n_T)

        if B == 1:
            lift_upper = k_m_hi
        else:
            f_b = toeplitz_sqrt_coeffs(B)
            c_b = float(np.dot(f_b, f_b))
            idx = np.arange(B)
            diff = idx[:, None] - idx[None, :]
            R_b = np.where(diff >= 0, f_b[np.maximum(diff, 0)], 0.0)
            PR_b = R_b - np.mean(R_b, axis=0, keepdims=True)
            max_row_norm = float(np.max(np.linalg.norm(PR_b, axis=1)))
            D_b = math.sqrt(2.0 * c_b) * max_row_norm * (1.0 + 1e-11)
            block_lift_upper = math.nextafter(k_m_hi + D_b, math.inf)
            # Any narrower B' <= B mechanism (B=0, B=1, or built Wtaper) is feasible for at-most-B bandwidth (F07)
            _, k_1_hi = _one_tick_radical_optimum_bounds(T)
            k_0_hi = _dec_sqrt_frac_up(Fraction(T, 1))
            lift_upper = min(block_lift_upper, k_1_hi, k_0_hi, self.kappa)

        # Exact calibrated hard block restart benchmark (blocks of size p = B + 1, incl. partial final block)
        p = B + 1
        n_full, rem = divmod(T, p)
        c_p, d_p = self._ct2_block_max_interval_energy(p)
        if n_full == 0:
            c_r, d_r = self._ct2_block_max_interval_energy(rem)
            restart_kappa = math.sqrt(max(0.0, c_r * d_r))
        elif rem == 0:
            restart_kappa = math.sqrt(max(0.0, c_p * ((n_full - 1) * c_p + d_p)))
        else:
            _, d_r = self._ct2_block_max_interval_energy(rem)
            max_e = max((n_full - 1) * c_p + d_p, n_full * c_p + d_r)
            restart_kappa = math.sqrt(max(0.0, c_p * max_e))
        return lower, lift_upper, restart_kappa

    def build_whitener_matrix(self, max_dim: int = 512) -> np.ndarray:
        """Materialize the lower B-banded whitener matrix W (requires horizon <= max_dim)."""
        T = self.horizon
        if T > max_dim:
            raise ValueError(f"Dense whitener materialization capped at max_dim={max_dim}, got T={T}")
        B = self.bandwidth
        W = np.zeros((T, T), dtype=np.float64)
        if B == 0:
            # Round reciprocal strictly inward so T * W[0,0]^2 <= 1 even for non-power-of-two kappa (A06)
            inv_k = 1.0 / self.kappa
            while Fraction(T, 1) * Fraction(inv_k) * Fraction(inv_k) > Fraction(1, 1):
                inv_k = math.nextafter(inv_k, 0.0)
            np.fill_diagonal(W, inv_k)
            return W
        if B == 1:
            if self._one_tick_r is None:
                raise RuntimeError("Missing B=1 correlation vector")
            r = self._one_tick_r
            scale = 1.0 / self.kappa
            W[0, 0] = scale
            for i in range(1, T):
                ri = float(r[i - 1])
                denom = math.sqrt(max(1e-15, 1.0 - ri * ri))
                W[i, i] = scale / denom
                W[i, i - 1] = -scale * ri / denom
            return W
        if self._whitener_taps is None:
            raise RuntimeError("Missing Toeplitz whitener taps")
        w = self._whitener_taps
        ell = np.zeros(T, dtype=np.float64)
        ell[0] = 1.0
        for k in range(1, T):
            lo = max(0, k - B)
            span = k - lo
            ell[k] = -float(np.dot(w[1 : span + 1], ell[k - 1 : lo - 1 if lo > 0 else None : -1]))
        ell_norm = math.sqrt(float(np.dot(ell, ell)))
        w_scale = ell_norm / self.kappa
        for i in range(T):
            for lag in range(min(B + 1, i + 1)):
                W[i, i - lag] = w_scale * float(w[lag])
        return W

    def verify_zero_accrual_past_window(self, max_dim: int = 256) -> float:
        """Return max |W[s, k]| for all s > k + B on this mechanism's ACTUAL factor (must be 0.0)."""
        T = self.horizon
        B = self.bandwidth
        if T <= max_dim:
            W = self.build_whitener_matrix(max_dim=max_dim)
            max_leak = 0.0
            for s in range(T):
                for k in range(T):
                    if s > k + B:
                        val = abs(float(W[s, k]))
                        if val > max_leak:
                            max_leak = val
            return max_leak
        # Large horizon: inspect this object's actual compact banded factor directly (never vacuous!)
        if B == 0:
            if self._whitener_taps is None or self._whitener_taps.size != 1:
                raise RuntimeError("B=0 factor must be strictly diagonal (1 tap)")
            return 0.0
        if B == 1:
            if self._one_tick_r is None or self._one_tick_r.size != T - 1:
                raise RuntimeError("B=1 factor must be strictly bidiagonal (T-1 correlations)")
            if not np.all(np.isfinite(self._one_tick_r)):
                raise RuntimeError("B=1 correlation vector contains non-finite values")
            return 0.0
        if self._whitener_taps is None or self._whitener_taps.size != B + 1:
            raise RuntimeError(f"B={B} Toeplitz factor must have exactly B+1 taps")
        if not np.all(np.isfinite(self._whitener_taps)):
            raise RuntimeError("Toeplitz whitener taps contain non-finite values")
        # Structural lower B-band: all lags > B are identically zero across all T rows.
        return 0.0

    def sample_causal_noise(
        self,
        dim: int,
        sensitivity: float,
        mu: float,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Draw a causal (horizon, dim) correlated Gaussian noise matrix using only B prior noise states."""
        D = _require_pos_int(dim, "dim")
        C = _require_pos_float(sensitivity, "sensitivity")
        mu_f = _require_pos_float(mu, "mu")
        gen = rng if rng is not None else np.random.default_rng()
        T = self.horizon
        B = self.bandwidth
        C_q = Fraction(C)
        mu_q = Fraction(mu_f)
        sens_ratio_sq_q = (C_q * C_q) / (mu_q * mu_q)

        xi = gen.normal(0.0, 1.0, size=(T, D))
        if B == 0:
            # Exact rational unit energy for B=0 is T; dominate both T and self.kappa^2 so C=mu=1 matches self.kappa bit-exact (R3A-11)
            e_q = max(Fraction(T, 1), Fraction(self.kappa) * Fraction(self.kappa))
            sd = self.kappa if (C_q == mu_q and Fraction(self.kappa) * Fraction(self.kappa) >= e_q) else _dec_sqrt_frac_up(e_q * sens_ratio_sq_q)
            if not math.isfinite(sd) or sd <= 0.0:
                raise ValueError(f"Final B=0 noise scale is not representable in float64 (C={C}, mu={mu_f})")
            while (Fraction(sd) * Fraction(sd)) * (mu_q * mu_q) < (C_q * C_q) * e_q:
                sd = math.nextafter(sd, math.inf)
                if not math.isfinite(sd):
                    raise ValueError(f"Final B=0 noise scale overflows float64 (C={C}, mu={mu_f})")
            out = xi * sd
            if not np.all(np.isfinite(out)):
                raise ValueError(f"Causal B=0 Gaussian noise sample overflowed float64 (C={C}, mu={mu_f})")
            return out
        if B == 1:
            if self._one_tick_r is None:
                raise RuntimeError("Missing B=1 correlation vector")
            r = self._one_tick_r
            e_q = Fraction(self.kappa) * Fraction(self.kappa)
            sd = _dec_sqrt_frac_up(e_q * sens_ratio_sq_q)
            if not math.isfinite(sd) or sd <= 0.0:
                raise ValueError(f"Final B=1 noise scale is not representable in float64 (C={C}, mu={mu_f})")
            while (Fraction(sd) * Fraction(sd)) * (mu_q * mu_q) < (C_q * C_q) * e_q:
                sd = math.nextafter(sd, math.inf)
                if not math.isfinite(sd):
                    raise ValueError(f"Final B=1 noise scale overflows float64 (C={C}, mu={mu_f})")
            sd_q = Fraction(sd)
            out = np.empty((T, D), dtype=np.float64)
            out[0] = sd * xi[0]
            for i in range(1, T):
                ri = float(r[i - 1])
                ri_q = Fraction(ri)
                rem_q = max(Fraction(0, 1), Fraction(1, 1) - ri_q * ri_q)
                innov_sd_i = _dec_sqrt_frac_up(sd_q * sd_q * rem_q) if rem_q > 0 else 0.0
                if not math.isfinite(innov_sd_i):
                    raise ValueError(f"Final B=1 innovation scale overflows float64 (C={C}, mu={mu_f})")
                out[i] = ri * out[i - 1] + innov_sd_i * xi[i]
            if not np.all(np.isfinite(out)):
                raise ValueError(f"Causal B=1 Gaussian noise sample overflowed float64 (C={C}, mu={mu_f})")
            return out

        if self._whitener_taps is None:
            raise RuntimeError("Missing Toeplitz whitener taps")
        w = self._whitener_taps
        # Solve W_unit * N = xi causally using at most B previous rows: N[t] = xi[t] - sum_{k=1}^B w[k] N[t-k]
        # Guarantee exact rational E_max * C^2 <= innov_sd^2 * mu^2 for the actual final innovation SD (A07, R3A-11)!
        ell_norm = self._ell_norm_fsum
        if ell_norm is None:
            ell = np.zeros(T, dtype=np.float64)
            ell[0] = 1.0
            for k in range(1, T):
                lo = max(0, k - B)
                span = k - lo
                ell[k] = -float(np.dot(w[1 : span + 1], ell[k - 1 : lo - 1 if lo > 0 else None : -1]))
            ell_norm = math.sqrt(max(0.0, math.fsum((float(v) * float(v) for v in ell))))
        d_unit = self.kappa / ell_norm
        e_q = self._max_interval_energy_q if self._max_interval_energy_q is not None else Fraction(d_unit) * Fraction(d_unit)
        while Fraction(d_unit) * Fraction(d_unit) < e_q:
            d_unit = math.nextafter(d_unit, math.inf)
        d_unit_sq_q = Fraction(d_unit) * Fraction(d_unit)
        innov_sd = d_unit if C_q == mu_q else _dec_sqrt_frac_up(d_unit_sq_q * sens_ratio_sq_q)
        if not math.isfinite(innov_sd) or innov_sd <= 0.0:
            raise ValueError(f"Final innovation noise scale is not representable in float64 (C={C}, mu={mu_f})")
        while (Fraction(innov_sd) * Fraction(innov_sd)) * (mu_q * mu_q) < (C_q * C_q) * e_q:
            innov_sd = math.nextafter(innov_sd, math.inf)
            if not math.isfinite(innov_sd):
                raise ValueError(f"Final innovation noise scale overflows float64 (C={C}, mu={mu_f})")

        out = np.empty((T, D), dtype=np.float64)
        for t in range(T):
            acc = innov_sd * xi[t]
            lim = min(B, t)
            for lag in range(1, lim + 1):
                acc = acc - float(w[lag]) * out[t - lag]
            out[t] = acc
        if not np.all(np.isfinite(out)):
            raise ValueError(f"Causal B={B} Gaussian noise sample overflowed float64 (C={C}, mu={mu_f})")
        return out

    def report(self) -> PrecisionBandReport:
        lower, lift_upper, restart = self.analytic_bounds()
        freeze = _dec_sqrt_frac_up(Fraction(self.horizon, 1))
        kap = self.kappa
        leak = self.verify_zero_accrual_past_window(max_dim=min(self.horizon, 128))
        return PrecisionBandReport(
            horizon=self.horizon,
            bandwidth=self.bandwidth,
            kappa_mechanism=kap,
            kappa_lower_bound=lower,
            kappa_lift_upper=lift_upper,
            kappa_block_restart=restart,
            kappa_instant_freeze=freeze,
            max_post_window_whitener_leak=leak,
            cohort_savings_vs_restart_x=(restart / kap) ** 2,
            cohort_savings_vs_freeze_x=(freeze / kap) ** 2,
        )


@dataclass(frozen=True)
class JoinLeaveFactorReport:
    """Exact V10-D03 join-leave factorization audit."""

    horizon: int
    dirichlet_lower_bound: float
    ct2_cap_kappa: float
    ct2_calibrated_kappa: float
    rank_one_rho_star: float
    rank_one_kappa: float
    cohort_reduction_pct_vs_cap: float
    cohort_reduction_pct_vs_calibrated: float


class RankOneToeplitzJoinLeaveMechanism:
    """Optimal signed join-leave matrix factorization with rank-one Toeplitz precision correction (V10-D03).

    Proves the Dirichlet path-Laplacian lower bound ``sqrt(2)/pi * ln T`` is asymptotically tight,
    while applying formal-audit's rank-one precision correction ``H_rho = M - rho * 1 1^T / T^2``
    (``M_{ij} = 1 / (1 - 4 (i - j)^2)``) to cut finite cohort crossover sizes N* by up to ~19.6%.
    """

    OPTIMAL_ASYMPTOTIC_RHO: float = 6.0 - 4.0 * math.sqrt(2.0)

    def __init__(self, horizon: int) -> None:
        self.horizon = _require_pos_int(horizon, "horizon")
        self._f = toeplitz_sqrt_coeffs(self.horizon + 1)
        self._c_T = float(np.dot(self._f[: self.horizon], self._f[: self.horizon]))

    def ct2_cap_kappa(self) -> float:
        """CT2 theoretical upper cap sqrt(2) * c_T."""
        return math.sqrt(2.0) * self._c_T

    def ct2_calibrated_kappa(self) -> float:
        """Exact calibrated CT2 kappa = sqrt(c_T * max_l D_l) using exact one-crossing binary search."""
        T = self.horizon
        if T == 1:
            return 1.0
        f = self._f[:T]
        c_pref = np.concatenate([[0.0], np.cumsum(f * f)])
        # Locate maximizer ell in [1, T] where D_{ell+1} - D_ell crosses from >= 0 to < 0
        lo, hi = 1, T
        f_last = float(f[T - 1])
        while lo < hi:
            mid = (lo + hi) // 2
            bracket = (2.0 * (2 * T - 1) / (2 * mid + 1)) * f_last - float(f[T - 1 - mid])
            if bracket >= 0.0:
                lo = mid + 1
            else:
                hi = mid
        best_l = lo
        cross = float(np.dot(f[: T - best_l], f[best_l:T])) if best_l < T else 0.0
        d_max = float(c_pref[T] + c_pref[T - best_l] - 2.0 * cross)
        return math.sqrt(max(0.0, float(c_pref[T]) * d_max))

    def rank_one_cost(self, rho: float) -> float:
        """Exact linear-time V10-D03 squared cost root U_T(rho) within the H_rho family (cancellation-free A08)."""
        T = self.horizon
        if isinstance(rho, bool) or not isinstance(rho, (int, float)) or not math.isfinite(rho):
            raise ValueError(f"rho must be a finite real, got {rho!r}")
        rho_f = float(rho)
        rho_q = Fraction(rho_f)
        rho_max_f = 2.0 * float(T) / float(T + 1)
        rho_max_q = Fraction(2 * T, T + 1)
        if rho_q < 0 or rho_q >= rho_max_q or rho_f >= rho_max_f:
            raise ValueError(f"rho must lie in [0, {rho_max_f:.6f}), got {rho}")
        if T == 1:
            return 1.0
        rho = rho_f
        f = self._f
        h = (T - 1) // 2
        # Exact rational subtraction avoids cancellation & div-by-zero near rho = 2T/(T+1) (A08)
        one_minus_s_rho = float(Fraction(1, 1) - Fraction(T + 1, 2 * T) * rho_q)
        v_h = 4.0 * (h + 1.0) * (T - h) * float(f[h + 1]) * float(f[T - h])
        v = v_h / float(T)
        i_idx = np.arange(h + 1, T + 1, dtype=np.int64)
        w_i = f[i_idx] * f[T - i_idx]
        a = v_h * float(np.sum(w_i / (i_idx.astype(np.float64) - float(h) - 0.5)))

        if rho == 0.0:
            ell = T
        else:
            ell = min(T, max(1, int(math.floor(T / (2.0 * math.sqrt(rho)) + 0.5))))
        # F_ell = sum_{r=1}^ell 1 / (2r - 1)
        r_idx = np.arange(1, ell + 1, dtype=np.float64)
        F_ell = float(np.sum(1.0 / (2.0 * r_idx - 1.0)))
        term1 = a + (rho * v * v) / one_minus_s_rho
        term2 = F_ell - rho * (ell / float(T)) ** 2
        return math.sqrt(max(0.0, term1 * term2))

    def optimize_rho(self) -> Tuple[float, float]:
        """1D golden-section convex search for optimal rho* in [0, 2T/(T+1))."""
        T = self.horizon
        if T == 1:
            return 0.0, 1.0
        hi = min(1.999 * T / (T + 1.0), 1.8)
        lo = 0.0
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc = self.rank_one_cost(c)
        fd = self.rank_one_cost(d)
        for _ in range(48):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - phi * (hi - lo)
                fc = self.rank_one_cost(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + phi * (hi - lo)
                fd = self.rank_one_cost(d)
        best_rho = 0.5 * (lo + hi)
        best_val = self.rank_one_cost(best_rho)
        # Also compare against rho=0 and asymptotic rho*
        for cand in (0.0, min(self.OPTIMAL_ASYMPTOTIC_RHO, 0.999 * 2.0 * T / (T + 1.0))):
            val = self.rank_one_cost(cand)
            if val < best_val:
                best_rho, best_val = cand, val
        return best_rho, best_val

    def report(self) -> JoinLeaveFactorReport:
        lb = dirichlet_laplacian_lower_bound(self.horizon)
        cap = self.ct2_cap_kappa()
        cal = self.ct2_calibrated_kappa()
        rho_star, r1_kap = self.optimize_rho()
        red_cap = 100.0 * (1.0 - (r1_kap / cap) ** 2)
        red_cal = 100.0 * (1.0 - (r1_kap / cal) ** 2)
        return JoinLeaveFactorReport(
            horizon=self.horizon,
            dirichlet_lower_bound=lb,
            ct2_cap_kappa=cap,
            ct2_calibrated_kappa=cal,
            rank_one_rho_star=rho_star,
            rank_one_kappa=r1_kap,
            cohort_reduction_pct_vs_cap=red_cap,
            cohort_reduction_pct_vs_calibrated=red_cal,
        )


@dataclass(frozen=True)
class DiscreteGaussianCalibration:
    """Exact discrete-Gaussian integer grid calibration result (V10-D05)."""

    target_mu: float
    tolerance_eps_lat: float
    min_integer_scale_s: int
    discrete_sigma: float
    exact_relative_inflation: float
    leading_excess_1_over_24s2: float
    actual_effective_mu: float


class DiscreteGaussianScaleCalibrator:
    """Exact discrete-Gaussian GDP inflation calibrator & non-flat eigengap risk model (V10-D05).

    Computes the exact worst-case relative GDP inflation over nonzero integer shifts:
        I(sigma) = 2 * sigma * Phi^{-1}((1 + 1 / Z_sigma) / 2),
        where Z_sigma = sum_{k in Z} exp(-k^2 / (2 * sigma^2)),
    with sharp leading excess ``1 / (24 * sigma^2)``.
    """

    @staticmethod
    def partition_function_z(sigma: float) -> float:
        """Compute Z_sigma = sum_{k in Z} exp(-k^2 / (2 * sigma^2)) to float64 precision."""
        s = _require_pos_float(sigma, "sigma")
        if s < 1e-100:
            return 1.0
        if s >= 3.0:
            # Exact Jacobi theta / Poisson summation dual: converges in <= 4 terms for s >= 3
            dual = sum(math.exp(-2.0 * (math.pi ** 2) * (m * m) * (s * s)) for m in range(1, 10))
            val = math.sqrt(2.0 * math.pi) * s * (1.0 + 2.0 * dual)
            if not math.isfinite(val):
                raise ValueError(f"partition_function_z overflows float64 for sigma={s}")
            return val
        k_max = max(24, int(math.ceil(12.0 * s)))
        k = np.arange(1, k_max + 1, dtype=np.float64)
        return float(1.0 + 2.0 * np.sum(np.exp(-(k * k) / (2.0 * s * s))))

    @staticmethod
    def _exact_relative_gdp_inflation_dec(sigma_dec: Decimal) -> Decimal:
        """Compute exact I(sigma) = 2*sigma*Phi^{-1}((1 + 1/Z_sigma)/2) to >= 64 decimal digits (A01/A02/R3A-03)."""
        with localcontext() as ctx:
            prec = max(80, ctx.prec)
            ctx.prec = prec + 12
            s = +sigma_dec
            pi = _dec_pi(ctx.prec)
            sqrt2 = Decimal(2).sqrt()
            tol = Decimal(10) ** (-(prec + 4))
            exp_cut = Decimal(-(int(prec * 2.5) + 40))
            if s >= Decimal("3.0"):
                # Exact Jacobi theta dual: sum until negligible at active working precision
                dual = Decimal(0)
                two_pi2_s2 = Decimal(2) * pi * pi * s * s
                for m in range(1, 20):
                    ex = -two_pi2_s2 * Decimal(m * m)
                    if ex < exp_cut:
                        break
                    dual += ex.exp()
                z = (Decimal(2) * pi).sqrt() * s * (Decimal(1) + Decimal(2) * dual)
                inv_z = Decimal(1) / z
                u = (Decimal("0.5") * pi).sqrt() * inv_z
                sqrt_2_over_pi = (Decimal(2) / pi).sqrt()
                for _ in range(24):
                    f_val = _dec_erf_pos(u / sqrt2) - inv_z
                    f_der = sqrt_2_over_pi * (-Decimal("0.5") * u * u).exp()
                    step = f_val / f_der
                    u -= step
                    if abs(step) < tol * max(Decimal(1), abs(u)):
                        break
                res = Decimal(2) * s * u
            elif s <= Decimal("0.05"):
                # Remote small-sigma tail (v = 1/s >= 20): cancellation-free Mills-residual solver (R4A-01).
                # Exact equation: Delta*(2*v - Delta) = log(2*pi) + 2*log(u + cf(u)) + 2*delta_A, u = v - Delta,
                # where delta_A = log(1 + sum_{k>=2} exp(-(k^2-1)v^2/2)) - log(1 + 2*A) in (-2*exp(-v^2/2), 0).
                # Every certified LOWER bound Delta_lo <= Delta* yields a certified UPPER bound I(s) <= 2*(1 - Delta_lo/v)!
                v = Decimal(1) / s
                half_v2 = Decimal("0.5") * v * v
                log_2pi = (Decimal(2) * pi).ln()
                log_v = v.ln()
                # Compute delta_A exactly when exp(-v^2/2) is above working-precision floor, else conservative lower bound
                if half_v2 < Decimal(int(prec * 2.5) + 80):
                    rel_sum = Decimal(1)
                    for k in range(2, 64):
                        ex = -Decimal(k * k - 1) * half_v2
                        if ex < exp_cut:
                            break
                        rel_sum += ex.exp()
                    A_val = (-half_v2).exp() * rel_sum
                    two_A = Decimal(2) * A_val
                    log1p_2A = _dec_log1p_small(two_A, ctx.prec) if two_A < Decimal("1e-3") else (Decimal(1) + two_A).ln()
                    delta_A_lo = rel_sum.ln() - log1p_2A
                else:
                    # Strictly -2*exp(-v^2/2) < delta_A < 0, and 2*exp(-v^2/2) < 10^(-(prec+25))
                    delta_A_lo = -Decimal(10) ** (-(prec + 20))

                # Fixed-point iteration for Delta = v - u* without subtracting O(v^2) terms
                delta = (log_2pi + Decimal(2) * log_v) / (Decimal(2) * v)
                for _ in range(28):
                    # Compute log(u + cf(u)) = log(v) + log(1 - (Delta - cf)/v) cleanly at any v up to 10^324!
                    u_est = v - delta
                    if u_est <= Decimal(1):
                        u_est = Decimal("0.5") * v
                    if u_est >= Decimal("1e6"):
                        cf_u = Decimal(0)
                        for m in range(24, 0, -1):
                            cf_u = Decimal(m) / (u_est + cf_u)
                    else:
                        cf_u = _dec_mills_denom(u_est, ctx.prec) - u_est
                    rel_shift = (cf_u - delta) / v
                    if abs(rel_shift) < Decimal("1e-3"):
                        log_u_cf = log_v + _dec_log1p_small(rel_shift, ctx.prec)
                    else:
                        log_u_cf = (u_est + cf_u).ln()
                    rhs = log_2pi + Decimal(2) * log_u_cf + Decimal(2) * delta_A_lo
                    if rhs <= 0:
                        delta_new = Decimal(0)
                    else:
                        delta_new = rhs / (Decimal(2) * v - delta)
                    if abs(delta_new - delta) <= tol * max(Decimal(1), abs(delta_new)):
                        delta = delta_new
                        break
                    delta = delta_new

                # Certified conservative LOWER bound Delta_lo <= Delta* so 2*(1 - Delta_lo/v) >= I(s) strictly!
                safety = Decimal(1) - Decimal(10) ** (-(prec - 4))
                delta_lo = max(Decimal(0), delta * safety)
                rel_def = delta_lo / v
                # Verify outward inequality: Delta_lo*(2*v - Delta_lo) <= log(2*pi) + 2*log(u_hi + cf(u_hi)) + 2*delta_A_lo
                if rel_def > Decimal(0):
                    u_hi_est = v - delta_lo
                    cf_hi = Decimal(0)
                    for m in range(24 if u_hi_est >= Decimal("1e6") else max(180, int(prec * 4)), 0, -1):
                        cf_hi = Decimal(m) / (u_hi_est + cf_hi)
                    rs_hi = (cf_hi - delta_lo) / v
                    log_u_hi = (
                        log_v + _dec_log1p_small(rs_hi, ctx.prec)
                        if abs(rs_hi) < Decimal("1e-3")
                        else (u_hi_est + cf_hi).ln()
                    )
                    rhs_hi = log_2pi + Decimal(2) * log_u_hi + Decimal(2) * delta_A_lo
                    lhs_hi = delta_lo * (Decimal(2) * v - delta_lo)
                    if lhs_hi > rhs_hi:
                        rel_def = Decimal(0)
                ctx.prec = prec
                ctx.rounding = ROUND_CEILING
                return +(Decimal(2) * (Decimal(1) - rel_def))
            else:
                # Moderate sigma in (0.05, 3.0): exact log-space tail sum + full-precision log1p + certified bracket
                inv_2s2 = Decimal(1) / (Decimal(2) * s * s)
                m0 = -inv_2s2
                k_max = max(64, int(math.ceil(math.sqrt(float(-exp_cut) * 2.0) * float(s))) + 8)
                rel_sum = Decimal(0)
                for k in range(1, k_max + 1):
                    ex = -(Decimal(k * k) * inv_2s2) - m0
                    if ex < exp_cut:
                        break
                    rel_sum += ex.exp()
                log_A = m0 + rel_sum.ln()
                if log_A > exp_cut:
                    A_val = log_A.exp()
                    two_A = Decimal(2) * A_val
                    if two_A < Decimal("1e-3"):
                        log1p_2A = _dec_log1p_small(two_A, ctx.prec)
                    else:
                        log1p_2A = (Decimal(1) + two_A).ln()
                    log_q = log_A - log1p_2A
                else:
                    log_q = log_A
                u = _dec_inv_log_phi_neg(log_q)
                res = Decimal(2) * s * u
            ctx.prec = prec
            ctx.rounding = ROUND_CEILING
            return +res

    @classmethod
    def exact_relative_gdp_inflation(cls, sigma: float) -> float:
        """Certified outward upper bound on 2 * sigma * Phi^{-1}((1 + 1 / Z_sigma) / 2) (A01/R3A-03).

        Computed to > 64 decimal digits in stdlib Decimal (zero external dependencies) and
        rounded strictly upward to binary64 so the returned bound never understates the exact
        discrete-Gaussian one-step GDP parameter.
        """
        s = _require_pos_float(sigma, "sigma")
        s_q = Fraction(s)
        with localcontext() as ctx:
            ctx.prec = 80
            s_dec = Decimal(s_q.numerator) / Decimal(s_q.denominator)
            infl_dec = cls._exact_relative_gdp_inflation_dec(s_dec)
            upper_dec = min(Decimal(2), infl_dec * (Decimal(1) + Decimal("1e-62")))
            return _dec_to_float_up(upper_dec)

    @classmethod
    def calibrate_min_integer_scale(
        cls,
        target_mu: float,
        eps_lat: float = 1e-3,
        max_scale: int = 10000,
    ) -> DiscreteGaussianCalibration:
        """Find exact minimum integer grid scale s >= 1 such that discrete inflation <= 1 + eps_lat (A01/A02/R3A-01..02).

        Uses O(log max_scale) binary search with adaptive Decimal precision, rounds the returned
        discrete_sigma strictly UPWARD to binary64, and certifies exact_relative_inflation and
        actual_effective_mu directly at the exact returned binary64 sigma so the emitted tuple is
        jointly conservative.
        """
        mu = _require_pos_float(target_mu, "target_mu")
        eps = _require_pos_float(eps_lat, "eps_lat")
        max_s = _require_pos_int(max_scale, "max_scale")
        mu_q = Fraction(mu)
        eps_q = Fraction(eps)
        max_float_q = Fraction(sys.float_info.max)

        # Clip upper search endpoint to exact binary64-representable domain floor(DBL_MAX * mu)
        # so an overflowing max_scale cannot hide feasible smaller scales such as s=1 (W1-01-S04-F04).
        max_repr_s = int(max_float_q * mu_q)
        if max_repr_s < 1:
            raise ValueError(f"Discrete Gaussian sigma overflows binary64 for scale=1, mu={mu}")
        hi_search = min(max_s, max_repr_s)

        # Adapt working precision dynamically when lower/upper enclosures straddle 1 + eps (W1-01-S04-F03).
        eps_neg_exp = max(12, int(math.ceil(-math.log10(min(eps, 1e-12)))))
        base_prec = max(84, eps_neg_exp + 46)
        max_prec = max(base_prec * 8, 1024)

        def _eval_scale_at_prec(s_int: int, prec: int) -> Tuple[float, Decimal, Decimal, Decimal, Decimal]:
            sig_q = Fraction(s_int) / mu_q
            sigma_f = _frac_to_float_up(sig_q)
            if not math.isfinite(sigma_f) or sigma_f <= 0.0:
                raise ValueError(f"Discrete Gaussian sigma overflows binary64 for scale={s_int}, mu={mu}")
            sig_f_q = Fraction(sigma_f)
            with localcontext() as ctx:
                ctx.prec = prec
                mu_d = Decimal(mu_q.numerator) / Decimal(mu_q.denominator)
                sig_ideal = Decimal(sig_q.numerator) / Decimal(sig_q.denominator)
                sig_f_dec = Decimal(sig_f_q.numerator) / Decimal(sig_f_q.denominator)
                enc = Decimal(10) ** (-(prec - 20))
                infl_ideal = cls._exact_relative_gdp_inflation_dec(sig_ideal)
                infl_actual = cls._exact_relative_gdp_inflation_dec(sig_f_dec)
                # Certified upward/downward enclosures capped at exact mathematical range [1, 2]
                infl_ideal_ub = min(Decimal(2), infl_ideal * (Decimal(1) + enc))
                infl_actual_ub = min(Decimal(2), infl_actual * (Decimal(1) + enc))
                infl_ideal_lb = max(Decimal(1), infl_ideal * (Decimal(1) - enc))
                infl_actual_lb = max(Decimal(1), infl_actual * (Decimal(1) - enc))
                infl_ub = max(infl_ideal_ub, infl_actual_ub)
                infl_lb = max(infl_ideal_lb, infl_actual_lb)
                ratio_f_dec = Decimal(s_int) / sig_f_dec
                eff_mu_ub = max(mu_d * infl_ideal_ub, ratio_f_dec * infl_actual_ub)
                eff_mu_lb = max(mu_d * infl_ideal_lb, ratio_f_dec * infl_actual_lb)
                return sigma_f, infl_lb, infl_ub, eff_mu_lb, eff_mu_ub

        def _check_feasible(s_int: int) -> Tuple[bool, float, Decimal, Decimal]:
            prec = base_prec
            while True:
                sigma_f, infl_lb, infl_ub, eff_mu_lb, eff_mu_ub = _eval_scale_at_prec(s_int, prec)
                with localcontext() as ctx:
                    ctx.prec = prec + 16
                    mu_d = Decimal(mu_q.numerator) / Decimal(mu_q.denominator)
                    eps_d = Decimal(eps_q.numerator) / Decimal(eps_q.denominator)
                    rhs_mu = mu_d * (Decimal(1) + eps_d)
                    if ((infl_ub - Decimal(1)) <= eps_d) and (eff_mu_ub <= rhs_mu):
                        return True, sigma_f, infl_ub, eff_mu_ub
                    if ((infl_lb - Decimal(1)) > eps_d) or (eff_mu_lb > rhs_mu) or prec >= max_prec:
                        return False, sigma_f, infl_ub, eff_mu_ub
                prec = min(max_prec, prec * 2)

        ok_hi, hi_sig, hi_infl, hi_eff = _check_feasible(hi_search)
        if not ok_hi:
            raise ValueError(f"No integer scale <= {max_s} met eps_lat={eps} at mu={mu}")

        lo, hi = 1, hi_search
        best_res: Tuple[float, Decimal, Decimal] = (hi_sig, hi_infl, hi_eff)
        while lo < hi:
            mid = (lo + hi) // 2
            ok_mid, m_sig, m_infl, m_eff = _check_feasible(mid)
            if ok_mid:
                hi = mid
                best_res = (m_sig, m_infl, m_eff)
            else:
                lo = mid + 1

        s_star = lo
        sigma_f, infl_dec, eff_mu_dec = best_res
        infl_ub = _dec_to_float_up(infl_dec)
        eff_mu_ub = _dec_to_float_up(eff_mu_dec)
        # Exact rational evaluation of 1 / (24 * sigma^2) rounded once to binary64 without premature
        # intermediate overflow/underflow or ZeroDivisionError (W1-01-S04-F05).
        sig_star_q = Fraction(sigma_f)
        lead_q = Fraction(1, 24) / (sig_star_q * sig_star_q)
        lead_excess = math.inf if lead_q > max_float_q else float(lead_q)
        return DiscreteGaussianCalibration(
            target_mu=mu,
            tolerance_eps_lat=eps,
            min_integer_scale_s=s_star,
            discrete_sigma=sigma_f,
            exact_relative_inflation=infl_ub,
            leading_excess_1_over_24s2=lead_excess,
            actual_effective_mu=eff_mu_ub,
        )

    @staticmethod
    def nonflat_eigengap_crossover(
        eigenvalues: Sequence[float],
        rank_r: int,
        tangent_variances: np.ndarray,
        noise_scale_sq: float,
    ) -> Dict[str, float]:
        """Compute non-flat inverse-gap weighted crossover N* vs flat-spectrum proxy (V10-D05).

        Given finite sorted eigenvalues lam_1 >= ... >= lam_p with strictly positive cross-gaps
        g_{i,j} = lam_j - lam_i (j < r <= i), computes exact inverse-gap weighted risk coefficients
        A_clean = sum var_{ij} / g_{ij}^2 and B_noise = noise_scale_sq * sum 1 / g_{ij}^2,
        yielding N*_nonflat = B_noise / A_clean vs the flat proxy.
        """
        if isinstance(eigenvalues, np.ma.MaskedArray):
            raise ValueError("eigenvalues must not be a MaskedArray")
        lam_raw = np.asarray(eigenvalues)
        if lam_raw.dtype == np.bool_:
            raise ValueError("eigenvalues must be numeric, not boolean")
        lam = np.asarray(lam_raw, dtype=np.float64)
        if lam.ndim != 1 or lam.size < 2 or not np.all(np.isfinite(lam)):
            raise ValueError("eigenvalues must be a finite 1D sequence of length >= 2")
        if np.any(np.diff(lam) > 0.0):
            raise ValueError("eigenvalues must be sorted in non-increasing order")
        p = int(lam.size)
        r = _require_pos_int(rank_r, "rank_r")
        if r >= p:
            raise ValueError(f"rank_r={r} must be strictly less than dim p={p}")
        gaps = lam[:r][None, :] - lam[r:][:, None]  # shape (p - r, r)
        if not np.all(np.isfinite(gaps)) or np.any(gaps <= 0.0):
            raise ValueError("Eigenvalues must have finite strictly positive eigengap between top-r and tail")
        if isinstance(tangent_variances, np.ma.MaskedArray):
            raise ValueError("tangent_variances must not be a MaskedArray")
        var_raw = np.asarray(tangent_variances)
        if var_raw.dtype == np.bool_:
            raise ValueError("tangent_variances must be numeric, not boolean")
        var = np.asarray(var_raw, dtype=np.float64)
        if var.shape != gaps.shape:
            raise ValueError(f"tangent_variances shape {var.shape} != expected {gaps.shape}")
        if not np.all(np.isfinite(var)) or np.any(var < 0.0):
            raise ValueError("tangent_variances must be finite and non-negative")
        noise_sq = _require_pos_float(noise_scale_sq, "noise_scale_sq")
        # Overflow/underflow-safe inverse-gap risk evaluation with analytic cancellation of mean_gap^2
        # in the flat-spectrum proxy (W1-01-S04-F06).
        flat_gaps = gaps.ravel()
        flat_vars = var.ravel()
        max_f_q = Fraction(sys.float_info.max)
        if flat_gaps.size <= 4096:
            noise_q = Fraction(noise_sq)
            a_clean_q = Fraction(0, 1)
            sum_inv_g2_q = Fraction(0, 1)
            sum_var_q = Fraction(0, 1)
            for g_val, v_val in zip(flat_gaps.tolist(), flat_vars.tolist()):
                g_q = Fraction(g_val)
                v_q = Fraction(v_val)
                inv_q = Fraction(1, 1) / (g_q * g_q)
                sum_inv_g2_q += inv_q
                a_clean_q += v_q * inv_q
                sum_var_q += v_q
            if a_clean_q <= 0 or sum_var_q <= 0:
                raise ValueError("Total clean tangent variance must be finite and positive")
            b_noise_q = noise_q * sum_inv_g2_q
            n_star_nonflat_q = b_noise_q / a_clean_q
            n_star_flat_q = (noise_q * Fraction(r * (p - r), 1)) / sum_var_q
            ratio_q = n_star_nonflat_q / n_star_flat_q
            if any(q > max_f_q for q in (a_clean_q, b_noise_q, n_star_nonflat_q, n_star_flat_q, ratio_q)):
                raise ValueError("Computed non-flat risk coefficients overflowed or became non-finite")
            a_clean = float(a_clean_q)
            b_noise = float(b_noise_q)
            n_star_nonflat = float(n_star_nonflat_q)
            n_star_flat = float(n_star_flat_q)
            ratio = float(ratio_q)
            if not (math.isfinite(a_clean) and a_clean > 0.0):
                raise ValueError("Total clean tangent variance must be finite and positive")
        else:
            def _safe_ldexp(mant: float, exp2: int) -> float:
                try:
                    out = math.ldexp(mant, exp2)
                except OverflowError as exc:
                    raise ValueError("Computed non-flat risk coefficients overflowed float64") from exc
                if not math.isfinite(out):
                    raise ValueError("Computed non-flat risk coefficients overflowed float64")
                return out

            g_max = float(np.max(flat_gaps))
            _, g_exp = math.frexp(g_max)
            g_scaled = np.ldexp(flat_gaps, -g_exp)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                inv_g2_scaled = (1.0 / g_scaled) ** 2
            if not np.all(np.isfinite(inv_g2_scaled)):
                raise ValueError("Eigengaps are too small to invert without overflow")
            v_max = float(np.max(flat_vars))
            if v_max <= 0.0:
                raise ValueError("Total clean tangent variance must be finite and positive")
            _, v_exp = math.frexp(v_max)
            vars_scaled = np.ldexp(flat_vars, -v_exp)
            sum_inv_scaled = float(math.fsum(inv_g2_scaled.tolist()))
            a_clean_scaled = float(math.fsum((vars_scaled * inv_g2_scaled).tolist()))
            sum_var_scaled = float(math.fsum(vars_scaled.tolist()))
            if not (math.isfinite(sum_inv_scaled) and sum_inv_scaled > 0.0):
                raise ValueError("Computed non-flat risk coefficients overflowed or became non-finite")
            if not (math.isfinite(a_clean_scaled) and a_clean_scaled > 0.0 and math.isfinite(sum_var_scaled) and sum_var_scaled > 0.0):
                raise ValueError("Total clean tangent variance must be finite and positive")

            ac_m, ac_e = math.frexp(a_clean_scaled)
            si_m, si_e = math.frexp(sum_inv_scaled)
            sv_m, sv_e = math.frexp(sum_var_scaled)
            n_m, n_e = math.frexp(noise_sq)
            pairs_f = float(r * (p - r))

            a_clean = _safe_ldexp(ac_m, ac_e + v_exp - 2 * g_exp)
            if a_clean <= 0.0:
                raise ValueError("Total clean tangent variance must be finite and positive")
            b_noise = _safe_ldexp(n_m * si_m, n_e + si_e - 2 * g_exp)
            n_star_nonflat = _safe_ldexp((n_m * si_m) / ac_m, n_e + si_e - ac_e - v_exp)
            n_star_flat = _safe_ldexp((n_m * pairs_f) / sv_m, n_e - sv_e - v_exp)
            ratio = _safe_ldexp((si_m * sv_m) / (ac_m * pairs_f), si_e + sv_e - ac_e)
        if not all(math.isfinite(v) and v > 0.0 for v in (b_noise, n_star_nonflat, n_star_flat, ratio)):
            raise ValueError("Computed non-flat risk coefficients overflowed or became non-finite")
        return {
            "a_clean_weighted": a_clean,
            "b_noise_weighted": b_noise,
            "n_star_nonflat": n_star_nonflat,
            "n_star_flat_proxy": n_star_flat,
            "nonflat_to_flat_ratio": ratio,
        }


@dataclass(frozen=True)
class CrossColumnAuditResult:
    """Simultaneous Byzantine + DP + Exact Deletion private release (V10-D06).

    Strictly obeys post-processing from one noised additive tuple ``(n_hat, s_hat, QV_hat)``:
    never leaks exact un-noised ``n`` or raw ``D_audit`` ledger digests onto the private wire.
    When ``k < D`` and no certified overlap lower bound ``rho`` is provided, ``overlap_certified``
    is ``False`` and the returned bias radii fall back to the unconditional clipping-only bound
    ``2 * alpha * clip_radius``.
    """

    accepted: bool
    private_count_estimate: float
    private_mean: np.ndarray
    cross_column_operator_norm: float
    clean_ceiling_a: float
    projected_square_max_eig: float
    certified_bias_radius_cross: float
    certified_bias_radius_square: float
    overlap_certified: bool = False
    adjacency_model: str = "add_remove"
    single_release_gdp_mu: float = 0.0
    overlap_is_caller_assumption: bool = False


class CrossColumnRobustPrivatePool:
    """Simultaneously Byzantine-robust, private, and exact-deletion (DelSHA == 0) pool (V10-D06).

    Maintains an inward-rounded exact integer ledger of:
        (n, sum z_i, sum z_i (z_i^T W))
    where W is a full-rank, well-conditioned integer sketch frame with exact QR ``W = V_exact R_exact``.
    - Exact deletion subtracts the departed integer payload bit-for-bit (``DelSHA == 0``).
    - Single-shot releases add one certified Gaussian draw to ``(n, sum_x/C, QV/C^2)`` (enforcing
      ``kappa >= 1.0`` and optional cumulative squared-GDP odometer ``max_total_mu``); multi-tick
      continual streams must supply correlated innovations from ``PrecisionBandedAccrualMechanism``.
    - Robustness runs the sharp cross-column clean-completion spectral gate
      ``||S V - a V||_op <= a + margin`` (``a = L / 2``).
    - Note on ``certified_min_overlap`` when ``k < D``: per ``V10D06RobustPrivateRevocablePooling.lean``,
      ``rho`` MUST certify ``||V^T v_max(S_all)||_2`` for the top eigenvector of the *corrupted*
      covariance ``S_all`` (not merely the mean-shift overlap). When ``k < D`` this cannot be
      verified offline without an orthogonal variance bound, so ``overlap_is_caller_assumption``
      is set to ``True`` on the returned ``CrossColumnAuditResult``.
    """

    def __init__(
        self,
        dim: int,
        sketch_cols: int,
        clip_radius: float,
        grid_scale: int = 1024,
        basis_seed: int = 1006,
        max_total_mu: Optional[float] = None,
    ) -> None:
        self.dim = _require_pos_int(dim, "dim")
        self.sketch_cols = _require_pos_int(sketch_cols, "sketch_cols")
        if self.sketch_cols > self.dim:
            raise ValueError(f"sketch_cols ({self.sketch_cols}) cannot exceed dim ({self.dim})")
        self.clip_radius = _require_pos_float(clip_radius, "clip_radius")
        if self.clip_radius < 1e-100 or self.clip_radius > 1e100:
            raise ValueError(
                f"clip_radius must lie in [1e-100, 1e100] to avoid float64 norm/square underflow/overflow, got {clip_radius}"
            )
        self.grid_scale = _require_pos_int(grid_scale, "grid_scale")
        seed_i = require_strict_int(basis_seed, "basis_seed")
        self._delta_q: Fraction = Fraction(self.clip_radius) / Fraction(self.grid_scale)
        try:
            self.delta = float(self._delta_q)
        except OverflowError as exc:
            raise ValueError("clip_radius / grid_scale overflows float64") from exc
        if not math.isfinite(self.delta) or self.delta <= 0.0:
            raise ValueError("clip_radius / grid_scale underflows float64 precision")
        # Reject grid_scale that cannot be materialized in float64 QR frame
        try:
            _gs_f = float(self.grid_scale)
        except OverflowError as exc:
            raise ValueError(f"grid_scale overflows float64 frame construction: {self.grid_scale}") from exc
        if not math.isfinite(_gs_f) or _gs_f <= 0.0:
            raise ValueError(f"grid_scale is not representable in float64: {self.grid_scale}")
        self.max_total_mu: Optional[float] = (
            _require_pos_float(max_total_mu, "max_total_mu") if max_total_mu is not None else None
        )
        self._max_total_mu_sq_q: Optional[Fraction] = (
            Fraction(self.max_total_mu) * Fraction(self.max_total_mu) if self.max_total_mu is not None else None
        )
        self._spent_mu_sq_q: Fraction = Fraction(0, 1)
        self._spent_mu_sq: float = 0.0
        self._lock = threading.RLock()

        # Data-independent orthonormal sketch V (D x k) quantized to exact integer frame W = round(grid_scale * V)
        gen = np.random.default_rng(seed_i)
        raw = gen.normal(0.0, 1.0, size=(self.dim, self.sketch_cols))
        Q, _ = np.linalg.qr(raw, mode="reduced")
        self.V = np.ascontiguousarray(Q, dtype=np.float64)
        self._W_py: List[List[int]] = [
            [int(round(float(self.V[i, j]) * self.grid_scale)) for j in range(self.sketch_cols)]
            for i in range(self.dim)
        ]
        self._fast_i64_safe: bool = (self.grid_scale < (1 << 30)) and (
            self.dim * self.grid_scale * self.grid_scale < (1 << 60)
        )
        self.W_int = (
            np.array(self._W_py, dtype=np.int64)
            if self._fast_i64_safe
            else np.array(self._W_py, dtype=object)
        )
        # Thin QR of integer frame W = V_exact @ R_exact with strict rank & conditioning gate (C01-01)
        W_f64 = np.array([[float(v) for v in row] for row in self._W_py], dtype=np.float64)
        svals = np.linalg.svd(W_f64, compute_uv=False)
        if svals.size != self.sketch_cols or float(svals[-1]) <= 1e-9 * max(1.0, float(svals[0])):
            raise ValueError(
                "Quantized integer frame W_int is rank-deficient; increase grid_scale or choose another basis_seed"
            )
        if float(svals[0]) / float(svals[-1]) > 1e6:
            raise ValueError(
                f"Quantized integer frame W_int is ill-conditioned (cond={float(svals[0]) / float(svals[-1]):.2e} > 1e6)"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            try:
                self.V_exact, self.R_exact = np.linalg.qr(W_f64, mode="reduced")
                signs = np.where(np.diag(self.R_exact) < 0.0, -1.0, 1.0)
                self.V_exact = self.V_exact * signs[None, :]
                self.R_exact = self.R_exact * signs[:, None]
                if not (np.all(np.isfinite(self.V_exact)) and np.all(np.isfinite(self.R_exact))):
                    raise ValueError("Integer frame QR produced non-finite factors")
                self.R_exact_inv = np.linalg.solve(self.R_exact, np.eye(self.sketch_cols, dtype=np.float64))
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"Integer frame QR/solve failed: {exc}") from exc
            if not (np.all(np.isfinite(self.V_exact)) and np.all(np.isfinite(self.R_exact_inv))):
                raise ValueError("Integer frame QR produced non-finite factors")
            try:
                vtv_err = self.V_exact.T @ self.V_exact - np.eye(self.sketch_cols)
                wr_prod = W_f64 @ self.R_exact_inv
                if not (np.all(np.isfinite(vtv_err)) and np.all(np.isfinite(wr_prod))):
                    raise ValueError("Integer frame QR failed strict orthonormality/conditioning verification")
                orth_err = float(np.linalg.norm(vtv_err, ord=2))
                q_frame = float(np.linalg.norm(wr_prod, ord=2))
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"Integer frame QR norm check failed: {exc}") from exc
        if not math.isfinite(orth_err) or orth_err > 1e-8 or not math.isfinite(q_frame) or q_frame > 1.0 + 1e-6:
            raise ValueError("Integer frame QR failed strict orthonormality/conditioning verification")
        self._frame_sens_q: float = q_frame * (1.0 + 1e-9)
        self._R_inv_q: List[List[Fraction]] = [
            [Fraction(float(self.R_exact_inv[r_i, c_i])) for c_i in range(self.sketch_cols)]
            for r_i in range(self.sketch_cols)
        ]

        # Exact arbitrary-precision integer accumulators (stored as Python ints for overflow-free DelSHA == 0)
        self._records: Dict[str, List[int]] = {}
        self._tombstones: set[str] = set()
        self._count: int = 0
        self._sum_z: List[int] = [0] * self.dim
        self._sum_cross: List[List[int]] = [[0] * self.sketch_cols for _ in range(self.dim)]

    def _inward_quantize(self, vec: np.ndarray) -> List[int]:
        if isinstance(vec, np.ma.MaskedArray):
            raise ValueError("Vector must not be a MaskedArray")
        raw = np.asarray(vec)
        if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"Vector must be numeric, got dtype {raw.dtype}")
        x = np.asarray(raw, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("Vector contains non-finite entries")
        # Overflow/underflow-safe exact L2 ball clipping: sum(Fraction(x_i)^2) <= clip_radius^2 (A05)
        x = _clip_vector_l2_safe(x, self.clip_radius)
        # O(d) exact rational inward truncation onto integer ball sum(z_i^2) <= grid_scale^2 (W2-04-S05-F07)
        delta_q = self._delta_q
        z: List[int] = []
        for val in x.tolist():
            if val == 0.0:
                z.append(0)
            else:
                q_coord = Fraction(val) / delta_q
                mag = abs(q_coord.numerator) // q_coord.denominator
                z.append(mag if q_coord >= 0 else -mag)
        cap_sq = self.grid_scale * self.grid_scale
        norm_sq = sum(zi * zi for zi in z)
        if norm_sq > cap_sq:
            z = [
                (math.isqrt((zi * zi * cap_sq) // norm_sq) if zi >= 0 else -math.isqrt((zi * zi * cap_sq) // norm_sq))
                if zi != 0
                else 0
                for zi in z
            ]
        return z

    def _compute_exact_sum_and_qv(
        self,
        sum_z_snap: Sequence[int],
        sum_cross_snap: Sequence[Sequence[int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Shared exact dyadic/Fraction (sum_x, QV) evaluator immune to subnormal delta^2 & big-int overflow (W2-04-S05-F02/F06)."""
        delta_q = self._delta_q
        try:
            sum_x = np.array([float(Fraction(v) * delta_q) for v in sum_z_snap], dtype=np.float64)
        except OverflowError as exc:
            raise ValueError("Pool sum_x overflows float64") from exc
        max_cross_int = max((abs(v) for row in sum_cross_snap for v in row), default=0)
        if max_cross_int == 0:
            QV = np.zeros((self.dim, self.sketch_cols), dtype=np.float64)
        else:
            # Always shift sum_cross_snap to [0.5, 1.0) via exact power-of-two factor so neither
            # subnormal delta^2 nor > 2^1024 big ints lose precision or raise OverflowError!
            shift_bits = max_cross_int.bit_length()
            scale_int_to_f = Fraction(1, 1 << shift_bits)
            sum_cross_scaled = np.array(
                [[float(Fraction(v) * scale_int_to_f) for v in row] for row in sum_cross_snap],
                dtype=np.float64,
            )
            r_max = float(np.max(np.abs(self.R_exact_inv))) if self.R_exact_inv.size > 0 else 0.0
            if r_max <= 0.0:
                QV = np.zeros((self.dim, self.sketch_cols), dtype=np.float64)
            else:
                _, r_exp = math.frexp(r_max)
                r_scaled = np.ldexp(self.R_exact_inv, -r_exp)
                prod_scaled = sum_cross_scaled @ r_scaled
                p_max = float(np.max(np.abs(prod_scaled))) if prod_scaled.size > 0 else 0.0
                if p_max <= 0.0:
                    QV = np.zeros((self.dim, self.sketch_cols), dtype=np.float64)
                else:
                    _, p_exp = math.frexp(p_max)
                    prod_unit = np.ldexp(prod_scaled, -p_exp)
                    tot_exp = shift_bits + r_exp + p_exp
                    net_scale_q = (delta_q * delta_q) * (
                        Fraction(1 << tot_exp, 1) if tot_exp >= 0 else Fraction(1, 1 << (-tot_exp))
                    )
                    try:
                        net_scale_f = float(net_scale_q)
                    except OverflowError as exc:
                        raise ValueError("Pool QV scale overflows float64") from exc
                    QV = prod_unit * net_scale_f
        if not (np.all(np.isfinite(sum_x)) and np.all(np.isfinite(QV))):
            raise ValueError("Deterministic pool statistics are not representable in float64")
        return sum_x, QV

    def _project_z_exact(self, z: List[int]) -> List[int]:
        """Compute exact arbitrary-precision integer projection z^T W (overflow-free)."""
        if self._fast_i64_safe:
            z_arr = np.array(z, dtype=np.int64)
            return [int(v) for v in (z_arr @ self.W_int)]
        return [
            sum(z[i] * self._W_py[i][j] for i in range(self.dim))
            for j in range(self.sketch_cols)
        ]

    def enroll(self, receipt_id: str, vec: np.ndarray) -> bool:
        """Idempotent sticky enrollment: ignores duplicates and permanently tombstoned IDs."""
        if not isinstance(receipt_id, str) or not receipt_id:
            raise ValueError("receipt_id must be a non-empty string")
        z = self._inward_quantize(vec)
        zw = self._project_z_exact(z)
        with self._lock:
            if receipt_id in self._tombstones or receipt_id in self._records:
                return False
            self._records[receipt_id] = z
            self._count += 1
            for i in range(self.dim):
                zi = z[i]
                self._sum_z[i] += zi
                row = self._sum_cross[i]
                for j in range(self.sketch_cols):
                    row[j] += zi * zw[j]
            return True

    def excise(self, receipt_id: str) -> bool:
        """Sticky exact deletion: subtracts integer payload and records permanent tombstone."""
        if not isinstance(receipt_id, str) or not receipt_id:
            raise ValueError("receipt_id must be a non-empty string")
        with self._lock:
            self._tombstones.add(receipt_id)
            z = self._records.pop(receipt_id, None)
            if z is None:
                return False
            self._count -= 1
            zw = self._project_z_exact(z)
            for i in range(self.dim):
                zi = z[i]
                self._sum_z[i] -= zi
                row = self._sum_cross[i]
                for j in range(self.sketch_cols):
                    row[j] -= zi * zw[j]
            return True

    def audit_digest_sha256(self) -> str:
        """Canonical history-independent SHA-256 digest of the exact integer ledger (DelSHA == 0)."""
        with self._lock:
            h = hashlib.sha256()
            h.update(f"n={self._count};d={self.dim};k={self.sketch_cols}\n".encode("ascii"))
            h.update(",".join(str(v) for v in self._sum_z).encode("ascii"))
            h.update(b"\n")
            for row in self._sum_cross:
                h.update(",".join(str(v) for v in row).encode("ascii"))
                h.update(b";")
            return h.hexdigest()

    def exact_live_statistics(self) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """Recover exact (n, mean, S @ V_exact, V_exact^T @ S @ V_exact) from integer ledger."""
        with self._lock:
            n = self._count
            if n <= 0:
                return (
                    0,
                    np.zeros(self.dim, dtype=np.float64),
                    np.zeros((self.dim, self.sketch_cols), dtype=np.float64),
                    np.zeros((self.sketch_cols, self.sketch_cols), dtype=np.float64),
                )
            sum_z_snap = list(self._sum_z)
            sum_cross_snap = [list(r) for r in self._sum_cross]
        sum_x, QV = self._compute_exact_sum_and_qv(sum_z_snap, sum_cross_snap)
        mean = sum_x / float(n)
        SV = (QV / float(n)) - np.outer(mean, mean @ self.V_exact)
        VSV = self.V_exact.T @ SV
        VSV = 0.5 * (VSV + VSV.T)
        return n, mean, SV, VSV

    def evaluate_private_certified_mean(
        self,
        clean_cov_ceiling_L: float,
        corrupt_fraction_alpha: float,
        mu: float,
        kappa: float = 1.0,
        noise_margin: float = 0.0,
        rng: Optional[np.random.Generator] = None,
        *,
        adjacency: str = "add_remove",
        certified_min_overlap: Optional[float] = None,
        perturbation_bound: Optional[float] = None,
    ) -> CrossColumnAuditResult:
        """Release one GDP-noised additive tuple (n_hat, s_hat, QV_hat) & post-process the SV gate (V10-D06).

        This is a **single-release** API: repeated independent calls compose quadratically in ``mu``
        (enforced in exact ``Fraction`` arithmetic when ``max_total_mu`` is set in ``__init__``).
        - ``kappa`` must be finite and ``>= 1.0``.
        - ``adjacency`` selects ``"add_remove"`` (combined L2 sensitivity ``sqrt(2 + q^2)``) or
          ``"replace_one"`` (combined L2 sensitivity ``sqrt(4.5) * max(1, q)``).
        - When ``certified_min_overlap`` is supplied (or ``k == D``), bias radii propagate BOTH
          gate relaxation ``g = noise_margin`` AND spectral perturbation bound ``e = perturbation_bound``
          (defaulting conservatively to ``e = g`` per triangle inequality, A04); when ``k < D`` with
          no proved overlap bound, radii fall back to the unconditional clipping-only bound
          ``2 * alpha * C`` with ``overlap_certified = False``.
        - IMPORTANT (``V10D06``): When ``k < D``, a caller-supplied ``certified_min_overlap`` MUST
          certify ``||V^T v_max(S_all)||_2`` for the top eigenvector of the *corrupted* covariance
          ``S_all`` (not merely mean-shift overlap). ``overlap_is_caller_assumption`` records this
          explicitly on the returned ``CrossColumnAuditResult``.
        """
        L = _require_pos_float(clean_cov_ceiling_L, "clean_cov_ceiling_L")
        alpha = require_finite_float(corrupt_fraction_alpha, "corrupt_fraction_alpha", min_value=0.0, max_value=0.5, strict_max=True)
        mu_f = _require_pos_float(mu, "mu")
        kap = _require_pos_float(kappa, "kappa")
        if kap < 1.0:
            raise ValueError(f"kappa must be >= 1.0 for valid GDP calibration, got {kap}")
        margin = _require_nonneg_float(noise_margin, "noise_margin")
        err_bound = margin if perturbation_bound is None else _require_nonneg_float(perturbation_bound, "perturbation_bound")
        if adjacency not in ("add_remove", "replace_one"):
            raise ValueError(f"adjacency must be 'add_remove' or 'replace_one', got {adjacency!r}")

        rho_cert: Optional[float] = None
        caller_overlap_assumption = False
        if certified_min_overlap is not None:
            rho_val = _require_pos_float(certified_min_overlap, "certified_min_overlap")
            if rho_val > 1.0:
                raise ValueError(f"certified_min_overlap must lie in (0, 1], got {rho_val}")
            rho_cert = rho_val
            caller_overlap_assumption = self.sketch_cols < self.dim
        elif self.sketch_cols == self.dim:
            rho_cert = 1.0

        # Compute exact outward-rounded noise scales BEFORE debiting odometer & reject subnormals (A03, W2-04-S05-F04)
        q_q = Fraction(self._frame_sens_q)
        if adjacency == "add_remove":
            sens_sq_q = Fraction(2, 1) + q_q * q_q
        else:
            q_max = q_q if q_q > Fraction(1, 1) else Fraction(1, 1)
            sens_sq_q = Fraction(9, 2) * q_max * q_max
        kap_q = Fraction(kap)
        mu_q = Fraction(mu_f)
        C_q = Fraction(self.clip_radius)
        sigma_unit_sq_q = (kap_q * kap_q * sens_sq_q) / (mu_q * mu_q)
        sigma_sum_sq_q = sigma_unit_sq_q * (C_q * C_q)
        sigma_qv_sq_q = sigma_unit_sq_q * (C_q ** 4)
        sigma_unit = _dec_sqrt_frac_up(sigma_unit_sq_q)
        sigma_sum = _dec_sqrt_frac_up(sigma_sum_sq_q)
        sigma_qv = _dec_sqrt_frac_up(sigma_qv_sq_q)
        min_normal = sys.float_info.min
        if (
            not math.isfinite(sigma_unit)
            or sigma_unit < min_normal
            or not math.isfinite(sigma_sum)
            or sigma_sum < min_normal
            or not math.isfinite(sigma_qv)
            or sigma_qv < min_normal
        ):
            raise ValueError(
                f"Noise standard deviation underflows normal float64 or overflows (mu={mu_f}, kappa={kap}, C={self.clip_radius})"
            )

        # Compute deterministic certified bias radii in exact rational arithmetic BEFORE debiting odometer (R3A-06/R3A-07)!
        alpha_q = Fraction(alpha)
        L_q = Fraction(L)
        a_q = Fraction(1, 2) * L_q
        margin_q = Fraction(margin)
        err_q = Fraction(err_bound)
        clip_bias_cap_q = Fraction(2, 1) * alpha_q * C_q
        with localcontext() as ctx:
            ctx.prec = 60
            clip_bias_cap = _dec_to_float_up(
                Decimal(clip_bias_cap_q.numerator) / Decimal(clip_bias_cap_q.denominator)
            )
        gamma_q = alpha_q / (Fraction(1, 1) - alpha_q)
        cap_sq_q = clip_bias_cap_q * clip_bias_cap_q
        if rho_cert is not None:
            rho_q = Fraction(rho_cert)
            lam_cross_q = a_q + (a_q + margin_q + err_q) / rho_q
            lam_sq_q = (L_q + margin_q + err_q) / (rho_q * rho_q)
            cross_sq_q = gamma_q * lam_cross_q
            sq_sq_q = gamma_q * lam_sq_q
            bias_cross = clip_bias_cap if cross_sq_q >= cap_sq_q else _dec_sqrt_frac_up(cross_sq_q)
            bias_square = clip_bias_cap if sq_sq_q >= cap_sq_q else _dec_sqrt_frac_up(sq_sq_q)
            overlap_ok = True
        else:
            bias_cross = clip_bias_cap
            bias_square = clip_bias_cap
            overlap_ok = False

        eff_mu_q = mu_q / kap_q
        step_mu_sq_q = eff_mu_q * eff_mu_q
        eff_mu = float(eff_mu_q)
        a = 0.5 * L
        gen = rng if rng is not None else np.random.default_rng()

        # Hold _lock across atomic (count, sum_z, sum_cross) snapshot, preflight, sampling, and odometer commit
        # so concurrent excise/enroll cannot tear snapshots (W2-04-S03-F04) and failed draws never leak budget (W2-04-S05-F05)!
        with self._lock:
            if self._max_total_mu_sq_q is not None and (self._spent_mu_sq_q + step_mu_sq_q) > self._max_total_mu_sq_q:
                raise RuntimeError(
                    f"Cumulative GDP budget exceeded (exact rational check): "
                    f"step eff_mu={eff_mu:.6g} exceeds remaining cap (max_total_mu={self.max_total_mu:.6g})"
                )
            snap_count = self._count
            snap_sum_z = list(self._sum_z)
            snap_sum_cross = [list(r) for r in self._sum_cross]

            with np.errstate(over="ignore", invalid="ignore"):
                n_noise = float(gen.normal(0.0, sigma_unit))
                s_noise = gen.normal(0.0, sigma_sum, size=self.dim)
                qv_noise = gen.normal(0.0, sigma_qv, size=(self.dim, self.sketch_cols))
            if not (math.isfinite(n_noise) and np.all(np.isfinite(s_noise)) and np.all(np.isfinite(qv_noise))):
                raise ValueError("Private pool Gaussian noise sample overflowed float64 (R4A-10)")

            # Add Gaussian noise directly to exact rational ledger sums BEFORE a single final float64
            # rounding (DP post-processing), eliminating O(N * 2^-53) binary64 conversion amplification (W5-02-S02-F03).
            delta_q = self._delta_q
            delta_q2 = delta_q * delta_q
            try:
                n_hat = float(Fraction(snap_count, 1) + Fraction(n_noise))
                s_hat = np.array(
                    [
                        float(Fraction(snap_sum_z[i], 1) * delta_q + Fraction(float(s_noise[i])))
                        for i in range(self.dim)
                    ],
                    dtype=np.float64,
                )
                QV_hat = np.empty((self.dim, self.sketch_cols), dtype=np.float64)
                r_inv_q = self._R_inv_q
                for i in range(self.dim):
                    sc_row = snap_sum_cross[i]
                    for j in range(self.sketch_cols):
                        acc_q = Fraction(0, 1)
                        for m_idx in range(self.sketch_cols):
                            sv = sc_row[m_idx]
                            if sv:
                                acc_q += Fraction(sv, 1) * r_inv_q[m_idx][j]
                        QV_hat[i, j] = float(acc_q * delta_q2 + Fraction(float(qv_noise[i, j])))
            except OverflowError as exc:
                raise ValueError("Private pool statistics or Gaussian noise overflowed float64 (R4A-10)") from exc
            if not (math.isfinite(n_hat) and np.all(np.isfinite(s_hat)) and np.all(np.isfinite(QV_hat))):
                raise ValueError("Private pool Gaussian noise sample overflowed float64 (R4A-10)")

            min_n_floor = max(1.0, 4.0 * sigma_unit)
            if n_hat <= min_n_floor:
                result = CrossColumnAuditResult(
                    accepted=False,
                    private_count_estimate=n_hat,
                    private_mean=np.zeros(self.dim, dtype=np.float64),
                    cross_column_operator_norm=float("inf"),
                    clean_ceiling_a=a,
                    projected_square_max_eig=0.0,
                    certified_bias_radius_cross=bias_cross,
                    certified_bias_radius_square=bias_square,
                    overlap_certified=overlap_ok,
                    adjacency_model=adjacency,
                    single_release_gdp_mu=eff_mu,
                    overlap_is_caller_assumption=caller_overlap_assumption,
                )
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    noisy_mean = s_hat / n_hat
                    noisy_SV = (QV_hat / n_hat) - np.outer(noisy_mean, noisy_mean @ self.V_exact)
                    noisy_VSV = 0.5 * (self.V_exact.T @ noisy_SV + (self.V_exact.T @ noisy_SV).T)
                    cross_op_norm = float(np.linalg.norm(noisy_SV - a * self.V_exact, ord=2))
                    sq_max_eig = float(np.max(np.linalg.eigvalsh(noisy_VSV)))
                if not (np.all(np.isfinite(noisy_mean)) and math.isfinite(cross_op_norm) and math.isfinite(sq_max_eig)):
                    raise ValueError("Private pool post-noise statistics overflowed float64 (R4A-10)")
                accepted = cross_op_norm <= (a + margin)
                result = CrossColumnAuditResult(
                    accepted=accepted,
                    private_count_estimate=n_hat,
                    private_mean=noisy_mean,
                    cross_column_operator_norm=cross_op_norm,
                    clean_ceiling_a=a,
                    projected_square_max_eig=sq_max_eig,
                    certified_bias_radius_cross=bias_cross,
                    certified_bias_radius_square=bias_square,
                    overlap_certified=overlap_ok,
                    adjacency_model=adjacency,
                    single_release_gdp_mu=eff_mu,
                    overlap_is_caller_assumption=caller_overlap_assumption,
                )

            # Commit odometer atomically ONLY after all outputs are verified finite (W2-04-S05-F05/F09)!
            if self._max_total_mu_sq_q is not None:
                self._spent_mu_sq_q += step_mu_sq_q
                self._spent_mu_sq = _frac_to_float_up(self._spent_mu_sq_q)
            return result


class SovereignVsCommonsGate:
    """Exact Neyman-Pearson ROC trade-off gate & per-user pool-cap auditor (CT1, V10-D07, V9M35)."""

    @staticmethod
    def max_recall_under_gdp(false_positive_rate_beta: float, mu: float) -> float:
        """Exact GDP upper ceiling rec <= Phi(Phi^{-1}(beta) + mu)."""
        beta = _require_unit_open_float(false_positive_rate_beta, "false_positive_rate_beta")
        mu_f = _require_nonneg_float(mu, "mu")
        return float(_STD_NORMAL.cdf(_STD_NORMAL.inv_cdf(beta) + mu_f))

    @staticmethod
    def min_mu_for_sovereign_recall(target_recall: float = 0.98, max_fpr_beta: float = 0.02) -> float:
        """Certified outward upper bound on mu_min = Phi^{-1}(rec) - Phi^{-1}(beta) (> 0 whenever rec > beta, A09/R3A-12)."""
        rec = _require_unit_open_float(target_recall, "target_recall")
        beta = _require_unit_open_float(max_fpr_beta, "max_fpr_beta")
        if not (beta < rec):
            raise ValueError("Must satisfy 0 < max_fpr_beta < target_recall < 1")
        rec_q = Fraction(rec)
        beta_q = Fraction(beta)
        with localcontext() as ctx:
            ctx.prec = 140
            q_rec = _dec_inv_norm_cdf_frac(rec_q, prec=140)
            q_beta = _dec_inv_norm_cdf_frac(beta_q, prec=140)
            diff_dec = q_rec - q_beta
            if diff_dec <= 0:
                gap_q = rec_q - beta_q
                diff_dec = (Decimal(gap_q.numerator) / Decimal(gap_q.denominator)) * (
                    Decimal(2) * _dec_pi(140)
                ).sqrt()
            diff_ub = _dec_to_float_up(diff_dec * (Decimal(1) + Decimal("1e-90")))
        return max(diff_ub, math.nextafter(0.0, math.inf))

    @classmethod
    def classify_skill_zone(
        cls,
        target_recall: float,
        max_fpr_beta: float,
        pool_privacy_budget_mu: float,
    ) -> Dict[str, object]:
        """Certify whether a skill MUST be isolated in Sovereign Zone 1 or can enter Private Commons."""
        mu_f = _require_nonneg_float(pool_privacy_budget_mu, "pool_privacy_budget_mu")
        mu_req = cls.min_mu_for_sovereign_recall(target_recall, max_fpr_beta)
        max_private_rec = cls.max_recall_under_gdp(max_fpr_beta, mu_f)
        # Strictly isolate whenever mu == 0 (since rec > beta) or mu < required_mu (A09/R3A-12)
        must_isolate = (mu_f == 0.0) or (mu_f < mu_req)
        return {
            "zone": "ZONE_1_SOVEREIGN_ISOLATED" if must_isolate else "ZONE_2_PRIVATE_COMMONS",
            "must_isolate": must_isolate,
            "required_mu": mu_req,
            "provided_mu": mu_f,
            "max_private_recall_at_beta": max_private_rec,
        }

    @staticmethod
    def per_pool_budget_under_subscription_cap(
        total_user_mu: float,
        max_pools_per_user: int,
    ) -> float:
        """Worst-case per-pool GDP budget mu_pool <= mu_user / sqrt(M_max) with exact M * mu_pool^2 <= mu_user^2 (R3A-13/R4A-09)."""
        mu_u = _require_pos_float(total_user_mu, "total_user_mu")
        m_max = _require_pos_int(max_pools_per_user, "max_pools_per_user")
        mu_u_q = Fraction(mu_u)
        cap_sq_q = mu_u_q * mu_u_q
        min_pos = math.nextafter(0.0, math.inf)
        if m_max * Fraction(min_pos) * Fraction(min_pos) > cap_sq_q:
            raise ValueError(
                f"Per-pool GDP budget underflows positive binary64 for total_user_mu={mu_u}, max_pools={m_max}"
            )
        # Overflow-free initial estimate using math.log(int) (supports arbitrary-size M like 10**400, R4A-09!)
        log_x = math.log(mu_u) - 0.5 * math.log(m_max)
        if log_x > 709.78:
            x = math.nextafter(math.inf, 0.0)
        elif log_x < -745.0:
            x = min_pos
        else:
            x = math.exp(log_x)
            if not math.isfinite(x) or x <= 0.0:
                x = min_pos
        # Exact rational refinement to greatest binary64 satisfying M * x^2 <= mu_u^2
        while x > 0.0 and (m_max * Fraction(x) * Fraction(x)) > cap_sq_q:
            x = math.nextafter(x, 0.0)
        while True:
            nxt = math.nextafter(x, math.inf)
            if not math.isfinite(nxt) or (m_max * Fraction(nxt) * Fraction(nxt)) > cap_sq_q:
                break
            x = nxt
        if x <= 0.0:
            raise ValueError(
                f"Per-pool GDP budget underflows positive binary64 for total_user_mu={mu_u}, max_pools={m_max}"
            )
        return x


__all__ = [
    "CrossColumnAuditResult",
    "CrossColumnRobustPrivatePool",
    "DiscreteGaussianCalibration",
    "DiscreteGaussianScaleCalibrator",
    "JoinLeaveFactorReport",
    "PrecisionBandReport",
    "PrecisionBandedAccrualMechanism",
    "RankOneToeplitzJoinLeaveMechanism",
    "SovereignVsCommonsGate",
    "dirichlet_laplacian_lower_bound",
    "one_tick_radical_optimum",
    "toeplitz_sqrt_coeffs",
]
