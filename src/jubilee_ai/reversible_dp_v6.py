"""Jubilee AI v6.0 — Wall 5: Reversible Differential Privacy ("Two Ledgers, One Veil", `V6-M25`–`V6-M30`).

Pure-NumPy, zero-assert (`python -O -B` safe) runtime corresponding to:
  - `lean/V6M25AnalyticGaussianGDP.lean` (exact Analytic-Gaussian `mu*` bisection + `Phi(mu/sqrt 2)`)
  - `lean/V6M26ClippedJarRidgeSensitivity.lean` (per-tenant integer-clipped exact excision `DelSHA == 0`)
  - `lean/V6M27DiscreteGaussianProjectedSSRS.lean` (discrete-Gaussian zCDP + projected Qwen-width SSRS)
  - `lean/V6M28IndividualRenyiFilter.lean` (per-tenant adaptive Rényi filter + atomic `ABSTAIN` stop)
  - `lean/V6M29HidingExecWitnessCommit.lean` (uniformly salted XOR 37-byte hiding `ExecWitness`)
  - `lean/V6M30JointPrivacyUtilityFrontier.lean` (sharp AUROC vs utility frontier)
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import math
import struct
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_finite_array, require_finite_float, require_strict_int, require_utf8_str

_V6_PI_DEC_STR = "3.14159265358979323846264338327950288419716939937510582097494459"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def _log_norm_cdf(x: float) -> float:
    """Cancellation-free log Phi(x) across the entire real line (C01-11)."""
    xf = float(x)
    if xf >= -25.0:
        return math.log(0.5 * math.erfc(-xf / math.sqrt(2.0)))
    # Deep left tail u = -x > 25: Laplace continued fraction for Mills ratio
    u = -xf
    cf = 0.0
    for m in range(36, 0, -1):
        cf = float(m) / (u + cf)
    mills = 1.0 / (u + cf)
    return -0.5 * u * u - 0.5 * math.log(2.0 * math.pi) + math.log(mills)


_V6_PI_CACHE: Dict[int, Decimal] = {}


def _v6_dec_pi(prec: int) -> Decimal:
    p = max(80, int(prec))
    cached = _V6_PI_CACHE.get(p)
    if cached is not None:
        return cached
    with localcontext() as ctx:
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
        ctx.prec = p
        final = +res
    _V6_PI_CACHE[p] = final
    return final


def _dec_erf_pos_v6(x: Decimal) -> Decimal:
    if x <= 0:
        return Decimal(0)
    with localcontext() as ctx:
        prec = ctx.prec
        ctx.prec = prec + 12
        sqrt_pi = _v6_dec_pi(ctx.prec).sqrt()
        split = Decimal(str(max(3.5, math.sqrt(prec * 0.45))))
        if x <= split:
            x2 = x * x
            two_x2 = Decimal(2) * x2
            term = x
            total = term
            tol = Decimal(10) ** (-(prec + 6))
            for n in range(1, max(160, int(prec * 4))):
                term = term * two_x2 / Decimal(2 * n + 1)
                total += term
                if term < tol * total:
                    break
            res = (Decimal(2) / sqrt_pi) * (-x2).exp() * total
        else:
            sqrt2 = Decimal(2).sqrt()
            u = sqrt2 * x
            cf = Decimal(0)
            for m in range(max(180, int(prec * 4)), 0, -1):
                cf = Decimal(m) / (u + cf)
            res = Decimal(1) - (-(x * x)).exp() * sqrt2 / (sqrt_pi * (u + cf))
        ctx.prec = prec
        return +res


def _dec_log_norm_cdf_v6(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        prec = ctx.prec
        ctx.prec = prec + 12
        sqrt2 = Decimal(2).sqrt()
        tail_cut = Decimal(str(max(5.0, math.sqrt(prec * 0.90))))
        if x >= -tail_cut:
            if x >= 0:
                p = Decimal("0.5") * (Decimal(1) + _dec_erf_pos_v6(x / sqrt2))
            else:
                p = Decimal("0.5") * (Decimal(1) - _dec_erf_pos_v6((-x) / sqrt2))
            res = p.ln()
        else:
            u = -x
            pi = _v6_dec_pi(ctx.prec)
            cf = Decimal(0)
            for m in range(max(180, int(prec * 4)), 0, -1):
                cf = Decimal(m) / (u + cf)
            mills = Decimal(1) / (u + cf)
            res = -Decimal("0.5") * u * u - Decimal("0.5") * (Decimal(2) * pi).ln() + mills.ln()
        ctx.prec = prec
        return +res


def _dec_mills_v6(u: Decimal, prec: int) -> Decimal:
    """High-precision Mills ratio M(u) = Phi(-u)/phi(u) = 1/(u + cf(u)) for u > 0."""
    with localcontext() as ctx:
        ctx.prec = prec + 12
        u_loc = +u
        depth = 24 if u_loc >= Decimal("1e6") else max(180, int(prec * 4))
        cf = Decimal(0)
        for m in range(depth, 0, -1):
            cf = Decimal(m) / (u_loc + cf)
        res = Decimal(1) / (u_loc + cf)
        ctx.prec = prec
        return +res


def _dec_analytic_gaussian_delta_dec(mu: float, eps: float) -> Tuple[Decimal, int]:
    """Cancellation-free adaptive-precision Decimal Analytic-Gaussian delta(mu, eps) (A10/R3A-04/W2-04-S05-F03)."""
    if mu <= 0.0:
        return Decimal(0), 80
    m_q = Fraction(mu)
    e_q = Fraction(eps)
    # Adapt precision whenever mu is tiny so x1 = -eps/mu + mu/2 and x2 = -eps/mu - mu/2 retain >= 60 digits
    m_exp = max(0, -int(math.floor(math.log10(min(mu, 1.0))))) if mu > 0.0 else 0
    work_prec = max(84, m_exp * 2 + 52) if eps > 0.0 else 84
    if eps == 0.0:
        with localcontext() as ctx:
            ctx.prec = work_prec
            m_d = Decimal(m_q.numerator) / Decimal(m_q.denominator)
            val = _dec_erf_pos_v6(m_d / (Decimal(2) * Decimal(2).sqrt()))
            return val, work_prec
    # Compute x1 and x2 in exact Fraction arithmetic to prevent cancellation near mu ~= sqrt(2 * eps)
    x1_q = (m_q * m_q - 2 * e_q) / (2 * m_q)
    x2_q = -(m_q * m_q + 2 * e_q) / (2 * m_q)
    with localcontext() as ctx:
        ctx.prec = work_prec
        x1 = Decimal(x1_q.numerator) / Decimal(x1_q.denominator)
        x2 = Decimal(x2_q.numerator) / Decimal(x2_q.denominator)
        tail_cut = Decimal(str(max(5.0, math.sqrt(work_prec * 0.90))))
        if x1 < -tail_cut:
            # Both x1 and x2 in deep left tail: exact identity eps - 0.5*x2^2 == -0.5*x1^2 eliminates eps cancellation
            pi = _v6_dec_pi(work_prec)
            mills1 = _dec_mills_v6(-x1, work_prec)
            mills2 = _dec_mills_v6(-x2, work_prec)
            dmills = mills1 - mills2
            if dmills <= 0:
                return Decimal(0), work_prec
            half_x1_sq = Decimal("0.5") * x1 * x1
            if half_x1_sq > Decimal("10000"):
                return Decimal(0), work_prec
            val = ((-half_x1_sq).exp() / (Decimal(2) * pi).sqrt()) * dmills
            return val, work_prec
        log_a = _dec_log_norm_cdf_v6(x1)
        if x2 < -tail_cut:
            # Exact identity eps - 0.5 * x2^2 == -0.5 * x1^2 prevents catastrophic cancellation at large eps
            pi = _v6_dec_pi(work_prec)
            mills2 = _dec_mills_v6(-x2, work_prec)
            log_b = -Decimal("0.5") * x1 * x1 - Decimal("0.5") * (Decimal(2) * pi).ln() + mills2.ln()
        else:
            e_d = Decimal(e_q.numerator) / Decimal(e_q.denominator)
            log_b = e_d + _dec_log_norm_cdf_v6(x2)
        if log_b >= log_a:
            return Decimal(0), work_prec
        diff = log_b - log_a  # < 0
        tol = Decimal(10) ** (-(work_prec - 10))
        if diff > Decimal("-1e-3"):
            term = -diff
            s = term
            for k in range(2, work_prec + 40):
                term = term * diff / Decimal(k)
                s += term
                if abs(term) < tol * abs(s):
                    break
            factor = s
        elif diff < Decimal("-10000"):
            factor = Decimal(1)
        else:
            factor = Decimal(1) - diff.exp()
        val = log_a.exp() * factor
        return val, work_prec


def _dec_analytic_gaussian_delta_upper(mu: float, eps: float) -> Fraction:
    """Exact adaptive-precision Decimal conservative upper bound on Analytic-Gaussian delta(mu, eps) (A10/R3A-05)."""
    if mu <= 0.0:
        return Fraction(0, 1)
    val, work_prec = _dec_analytic_gaussian_delta_dec(mu, eps)
    if val <= 0:
        return Fraction(0, 1)
    with localcontext() as ctx:
        ctx.prec = work_prec
        enc = Decimal(10) ** (-(work_prec - 20))
        return Fraction(val * (Decimal(1) + enc))


def _float_to_pos_bits(x: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", float(x)))[0]


def _pos_bits_to_float(b: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", int(b)))[0]


def analytic_gaussian_delta(mu: float, epsilon: float) -> float:
    """Exact Analytic-Gaussian hockey-stick profile `Phi(-eps/mu + mu/2) - e^eps Phi(-eps/mu - mu/2)` (`V6-M25`).

    Uses exact `erf(mu / (2*sqrt(2)))` at `epsilon == 0` and log-space tail evaluation with
    cancellation-free adaptive-precision Decimal fallback for `epsilon > 0` (C01-11 / A10 / R3A-04).
    """
    m = require_finite_float(mu, "mu")
    eps = require_finite_float(epsilon, "epsilon", min_value=0.0)
    if m <= 0.0:
        return 0.0
    if eps == 0.0:
        # Use Decimal path whenever m/(2*sqrt(2)) or erf(...) can enter binary64 subnormal range (R4A-06)
        if m >= 1e-290:
            val = float(math.erf(m / (2.0 * math.sqrt(2.0))))
            if val > 0.0:
                return val
        dec_val, _ = _dec_analytic_gaussian_delta_dec(m, 0.0)
        return float(dec_val)
    x1 = -eps / m + 0.5 * m
    x2 = -eps / m - 0.5 * m
    # Detect float64 argument/difference cancellation before trusting fast float64 path (R3A-04, W2-04-S05-F03)
    if eps <= 1e4 and m <= 1e4 and m >= 1e-4 and abs(x1 - x2) >= 1e-4 * max(1.0, abs(x1)):
        log_a = _log_norm_cdf(x1)
        log_b = eps + _log_norm_cdf(x2)
        if log_b < log_a and (log_a - log_b) >= 1e-4:
            fast = float(math.exp(log_a) * (-math.expm1(log_b - log_a)))
            if fast > 0.0 and math.isfinite(fast):
                return fast
    dec_val, _ = _dec_analytic_gaussian_delta_dec(m, eps)
    return float(dec_val)


def calibrate_analytic_gaussian_mu(epsilon: float, delta: float, *, iters: int = 96) -> float:
    """Exact unique bisection root `mu*` with verified conservative `delta(mu*, eps) <= delta` (`V6-M25`, A10, R3A-05, R4A-04..05)."""
    eps = require_finite_float(epsilon, "epsilon", min_value=0.0)
    d = require_finite_float(delta, "delta", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
    iters_i = require_strict_int(iters, "iters", min_value=1)
    d_q = Fraction(d)
    max_f64 = sys.float_info.max

    # Grow a verified strictly infeasible upper bracket hi without an arbitrary 1e4 cap (R4A-04)
    lo = 0.0
    if eps == 0.0:
        hi = max(1e-300, min(1e4, d * math.sqrt(2.0 * math.pi) * 2.0))
    else:
        hi = max(1.0, math.sqrt(2.0) * math.sqrt(eps))
    while _dec_analytic_gaussian_delta_upper(hi, eps) <= d_q:
        lo = hi
        if hi >= 0.5 * max_f64:
            if _dec_analytic_gaussian_delta_upper(max_f64, eps) <= d_q:
                return float(max_f64)
            hi = max_f64
            break
        hi *= 2.0

    # Phase 1: fast proposal search strictly inside [lo, hi]; NEVER shrink verified [lo, hi] without verification!
    lo_f, hi_f = lo, hi
    for _ in range(iters_i):
        mid = 0.5 * (lo_f + hi_f)
        if mid == lo_f or mid == hi_f:
            break
        val = analytic_gaussian_delta(mid, eps)
        if val <= d:
            lo_f = mid
        else:
            hi_f = mid

    # Tighten verified bracket [lo, hi] using fast proposal ONLY where verified by exact Decimal upper bound (R4A-04)
    if lo_f > lo and _dec_analytic_gaussian_delta_upper(lo_f, eps) <= d_q:
        lo = lo_f
    if hi_f < hi and hi_f > lo and _dec_analytic_gaussian_delta_upper(hi_f, eps) > d_q:
        hi = hi_f
    # Also probe a small verified window around hi_f / lo_f so bit-order width is << 2^62 (<= 62 steps, R4A-05)
    cand_lo = 0.5 * lo_f if lo_f > 0.0 else 0.0
    if cand_lo > lo and _dec_analytic_gaussian_delta_upper(cand_lo, eps) <= d_q:
        lo = cand_lo
    cand_hi = min(hi, hi_f * 2.0) if hi_f > 0.0 else hi
    if cand_hi > lo and cand_hi < hi and _dec_analytic_gaussian_delta_upper(cand_hi, eps) > d_q:
        hi = cand_hi

    # Phase 2: exact binary search over IEEE-754 float64 bit-order on verified [lo, hi] (width <= 2^62 after tightening)
    lo_bits = _float_to_pos_bits(lo)
    hi_bits = _float_to_pos_bits(hi)
    while lo_bits + 1 < hi_bits:
        mid_bits = (lo_bits + hi_bits) // 2
        mid_f = _pos_bits_to_float(mid_bits)
        if _dec_analytic_gaussian_delta_upper(mid_f, eps) <= d_q:
            lo_bits = mid_bits
        else:
            hi_bits = mid_bits
    return float(_pos_bits_to_float(lo_bits))


def gdp_auroc_ceiling(mu: float) -> float:
    """Exact sharp `mu`-GDP AUROC ceiling `Phi(mu / sqrt(2))` (`V6-M25`, `V6-M30`)."""
    m = max(0.0, require_finite_float(mu, "mu"))
    return float(_norm_cdf(m / math.sqrt(2.0)))


def generic_dp_auroc_ceiling(epsilon: float, delta: float) -> float:
    """Exact tight generic `(eps, delta)`-DP AUROC ceiling `1 - (1 - delta)^2 / (1 + e^eps)` (`V6-M25`)."""
    eps = require_finite_float(epsilon, "epsilon", min_value=0.0)
    d = require_finite_float(delta, "delta", min_value=0.0, max_value=1.0)
    e_neg = math.exp(-eps)
    return float(1.0 - ((1.0 - d) ** 2) * (e_neg / (1.0 + e_neg)))


def discrete_gaussian_renyi_divergence(alpha: float, l2_sensitivity: float, sigma: float) -> float:
    """Exact discrete-Gaussian zCDP Rényi divergence ceiling `alpha * Delta^2 / (2 sigma^2)` (`V6-M27`, A11).

    Evaluated in exact rational ratio arithmetic to prevent `sigma^2` overflow returning 0.0 and rounded
    conservatively upward to float64.
    """
    a = require_finite_float(alpha, "alpha", min_value=1.0, strict_min=True)
    sens = require_finite_float(l2_sensitivity, "l2_sensitivity", min_value=0.0)
    sig = require_finite_float(sigma, "sigma", min_value=0.0, strict_min=True)
    if sens == 0.0:
        return 0.0
    ratio_q = Fraction(sens) / Fraction(sig)
    val_q = (Fraction(a) * ratio_q * ratio_q) / Fraction(2, 1)
    try:
        val_f = float(val_q)
    except OverflowError as exc:
        raise ValueError("Rényi divergence overflows float64.") from exc
    if not math.isfinite(val_f):
        raise ValueError("Rényi divergence overflows float64.")
    if Fraction(val_f) < val_q:
        val_f = math.nextafter(val_f, math.inf)
        if not math.isfinite(val_f):
            raise ValueError("Rényi divergence overflows float64.")
    return val_f


@dataclass(frozen=True)
class ClippedTenantDeposit:
    """Per-tenant integer-clipped sufficient-statistic block (`V6-M26`)."""

    tenant_id: str
    gram_int: np.ndarray     # (p, p) int64
    moment_int: np.ndarray   # (p, C) int64
    count: int


@dataclass(frozen=True)
class PrivateSSRSRelease:
    """Single fresh-noise published private SSRS readout (`V6-M25`, `V6-M28`)."""

    release_counter: int
    weights: np.ndarray
    bias: np.ndarray
    mu_release: float
    sigma_noise: float
    auroc_gdp_ceiling: float
    max_tenant_renyi_spent: float
    renyi_cap: float
    abstained: bool
    reason: str
    max_historical_renyi_spent: float = 0.0


def _frac_to_float_up(q: Fraction) -> float:
    """Directed-upward binary64 enclosure for a non-negative Fraction (never rounds positive spend to 0.0)."""
    if q <= 0:
        return 0.0
    try:
        f = float(q)
    except OverflowError:
        return float("inf")
    if not math.isfinite(f):
        return float("inf")
    if f == 0.0:
        return math.nextafter(0.0, math.inf)
    while Fraction(f) < q:
        f = math.nextafter(f, math.inf)
        if not math.isfinite(f):
            return float("inf")
    return f


def _sqrt_frac_up(q: Fraction) -> float:
    """Directed-upward binary64 square root of a non-negative Fraction (f^2 >= q)."""
    if q <= 0:
        return 0.0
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
    return f


class ReversibleDPSufficientStatBank:
    """Two Ledgers, One Veil: exact `DelSHA == 0` Glass Jar + fresh Analytic-Gaussian DP (`V6-W5`).

    Guarantees proved in `V6M25..V6M30`:
      1. **Bit-Exact Per-Tenant Excision (`DelSHA == 0`, `Hot == Cold`):** Per-tenant integer
         clipping happens BEFORE ledger deposit (`aggregate_clip_not_excisable` avoided!), so
         excising any tenant subtracts its exact integers identically across all `k!` orders.
      2. **Fresh Per-Release Analytic-Gaussian Veil:** Every published snapshot draws FRESH
         independent noise keyed to `(epoch, release_counter)` — never reusing noise across
         deletions (`reused_noise_breaks_dp` prevented!) — and multi-lambda probes on the
         published noisy statistics are free post-processing.
      3. **Individual Per-Tenant Adaptive Rényi Odometer (`V6-M28`):** Each active tenant tracks
         its own cumulative `mu^2` / Rényi spend; excised tenants incur `0` future spend; any
         release that would breach any live tenant's `renyi_cap` fails closed with `ABSTAIN`.
      4. **Consented Low-Dim Projection (`p << d`, `V6-M27`):** Optional frozen orthogonal
         projection `proj_mat (d, p)` keeps noise low at full `Qwen` hidden width!
    """

    def __init__(
        self,
        *,
        feature_dim: int,
        num_classes: int,
        feature_scale: int = 512,
        tenant_l2_clip: float = 1.0,
        renyi_mu_sq_cap: float = 0.055,
        proj_mat: Optional[np.ndarray] = None,
    ) -> None:
        self.raw_dim = require_strict_int(feature_dim, "feature_dim", min_value=1)
        self.num_classes = require_strict_int(num_classes, "num_classes", min_value=2)
        self.feature_scale = require_strict_int(feature_scale, "feature_scale", min_value=16)
        self.tenant_l2_clip = require_finite_float(tenant_l2_clip, "tenant_l2_clip", min_value=0.0, strict_min=True)
        self.renyi_mu_sq_cap = require_finite_float(renyi_mu_sq_cap, "renyi_mu_sq_cap", min_value=0.0, strict_min=True)
        self._renyi_cap_q: Fraction = Fraction(self.renyi_mu_sq_cap)

        if proj_mat is not None:
            pm = require_finite_array(proj_mat, "proj_mat", ndim=2, dtype=np.float64)
            _require(pm.shape[0] == self.raw_dim and pm.shape[1] >= 1, "proj_mat shape mismatch.")
            self.proj_mat: Optional[np.ndarray] = pm.copy()
            self.eff_dim = int(pm.shape[1])
        else:
            self.proj_mat = None
            self.eff_dim = self.raw_dim

        # Use exact Python arbitrary-precision ints whenever int64 Gram squaring could wrap (C01-13, W2-04-S05-F09)
        max_q_frac = Fraction(self.tenant_l2_clip) * Fraction(self.feature_scale, 1)
        max_q_bound = ((max_q_frac.numerator + max_q_frac.denominator - 1) // max_q_frac.denominator) + 2
        self._use_bigint_ledger: bool = (max_q_bound * max_q_bound * max(self.eff_dim, self.num_classes)) >= (1 << 58)
        ledger_dtype = object if self._use_bigint_ledger else np.int64
        self._gram_sum = np.zeros((self.eff_dim, self.eff_dim), dtype=ledger_dtype)
        self._moment_sum = np.zeros((self.eff_dim, self.num_classes), dtype=ledger_dtype)
        self._total_count: int = 0
        self._tenants: Dict[str, ClippedTenantDeposit] = {}
        self._tombstones: Set[str] = set()
        self._tenant_mu_sq_spent: Dict[str, float] = {}
        self._tenant_mu_sq_spent_q: Dict[str, Fraction] = {}
        self.release_counter: int = 0

    @staticmethod
    def _inward_clip_exact_int_matrix(
        mat_py: List[List[int]],
        cap_real: Optional[float],
        *,
        symmetric: bool,
        cap_sq_int: Optional[int] = None,
    ) -> List[List[int]]:
        """O(rows*cols) exact integer inward projection onto ||M||_F^2 <= cap_sq_int (C01-12, W2-04-S05-F01/F07)."""
        rows = len(mat_py)
        cols = len(mat_py[0]) if rows > 0 else 0
        if cap_sq_int is not None:
            cap_sq_lim = int(cap_sq_int)
        else:
            if cap_real is None:
                raise ValueError("cap_real or cap_sq_int must be provided.")
            cap_f = require_finite_float(cap_real, "cap_real", min_value=0.0)
            cap_sq_q = Fraction(cap_f) * Fraction(cap_f)
            cap_sq_lim = cap_sq_q.numerator // cap_sq_q.denominator
        if cap_sq_lim <= 0:
            return [[0] * cols for _ in range(rows)]
        norm_sq_int = sum(v * v for row in mat_py for v in row)
        if norm_sq_int <= cap_sq_lim:
            return mat_py
        # Exact O(rows*cols) inward truncation: floor(sqrt(v^2 * cap_sq_lim / norm_sq_int)) guarantees sum(c^2) <= cap_sq_lim!
        clipped: List[List[int]] = []
        for row in mat_py:
            out_row: List[int] = []
            for v in row:
                if v == 0:
                    out_row.append(0)
                else:
                    mag = math.isqrt((v * v * cap_sq_lim) // norm_sq_int)
                    out_row.append(mag if v > 0 else -mag)
            clipped.append(out_row)
        if symmetric:
            for i in range(rows):
                for j in range(i + 1, cols):
                    a, b = clipped[i][j], clipped[j][i]
                    chosen = a if abs(a) <= abs(b) else b
                    clipped[i][j] = chosen
                    clipped[j][i] = chosen
        return clipped

    def _project_and_clip_tenant(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xv = require_finite_array(X, "X", ndim=2, non_empty=True, dtype=np.float64)
        _require(xv.shape[1] == self.raw_dim, "Bad X shape.")
        n_rows = int(xv.shape[0])
        if isinstance(y, np.ma.MaskedArray):
            raise ValueError("y must not be a MaskedArray.")
        if isinstance(y, np.ndarray):
            if y.ndim != 1 or y.shape != (n_rows,):
                raise ValueError(f"y must be a 1D integer array of shape ({n_rows},), got shape {y.shape}.")
            if y.dtype == np.bool_ or y.dtype.kind not in ("i", "u"):
                raise ValueError(f"y must have strict integer dtype, got {y.dtype}.")
            if n_rows > 0:
                y_min = int(np.min(y))
                y_max = int(np.max(y))
                _require(0 <= y_min and y_max < self.num_classes, "y out of range.")
            yv = np.ascontiguousarray(y, dtype=np.int64)
        else:
            if not isinstance(y, Sequence) or isinstance(y, (str, bytes, bytearray)):
                raise ValueError("y must be a 1D sequence of strict integer class labels.")
            _require(len(y) == n_rows, f"y length mismatch: expected {n_rows}, got {len(y)}.")
            y_list = [
                require_strict_int(el, f"y[{idx}]", min_value=0, max_value=self.num_classes - 1)
                for idx, el in enumerate(y)
            ]
            yv = np.array(y_list, dtype=np.int64)
        # Exact power-of-two (dyadic) scaling on X rows and P columns introduces ZERO rounding error (R4A-03),
        # with exact Fraction fallback for any row showing cancellation, dynamic-range underflow, or overflow!
        n_rows = xv.shape[0]
        row_max = np.max(np.abs(xv), axis=1)
        row_exps = np.array([math.frexp(float(m))[1] if m > 0.0 else 0 for m in row_max], dtype=np.int64)
        x_dyadic = np.ldexp(xv, -row_exps[:, None])
        x_underflowed = np.any((xv != 0.0) & (x_dyadic == 0.0), axis=1)

        if self.proj_mat is not None:
            p_mat = self.proj_mat
            col_max = np.max(np.abs(p_mat), axis=0)
            col_exps = np.array([math.frexp(float(m))[1] if m > 0.0 else 0 for m in col_max], dtype=np.int64)
            p_dyadic = np.ldexp(p_mat, -col_exps[None, :])
            p_underflowed_any = bool(np.any((p_mat != 0.0) & (p_dyadic == 0.0)))
            z_scaled = x_dyadic @ p_dyadic
            z_abs_sum = np.abs(x_dyadic) @ np.abs(p_dyadic)
        else:
            col_exps = np.zeros(self.eff_dim, dtype=np.int64)
            p_underflowed_any = False
            z_scaled = x_dyadic
            z_abs_sum = np.abs(x_dyadic)

        clip_q = Fraction(self.tenant_l2_clip)
        clip_sq_q = clip_q * clip_q
        force_exact_scale = self.feature_scale > (1 << 500)
        scale_f = 0.0
        if not force_exact_scale:
            scale_f = float(self.feature_scale)
            with np.errstate(over="ignore", invalid="ignore"):
                clip_scaled = self.tenant_l2_clip * scale_f
            if (not math.isfinite(scale_f)) or (not math.isfinite(clip_scaled)) or clip_scaled > 1e300:
                force_exact_scale = True
        q_py: List[List[int]] = []

        for r in range(n_rows):
            row_exact = force_exact_scale or bool(x_underflowed[r]) or p_underflowed_any
            if not row_exact:
                zs_r = z_scaled[r]
                za_r = z_abs_sum[r]
                if (not np.all(np.isfinite(zs_r))) or (not np.all(np.isfinite(za_r))):
                    row_exact = True
                elif np.any((za_r > 0.0) & (np.abs(zs_r) <= 1e-6 * za_r)):
                    row_exact = True
                elif self.proj_mat is not None and int(np.max(np.abs(row_exps[r] + col_exps))) > 900:
                    row_exact = True

            if row_exact:
                # Exact dyadic Fraction projection (immune to cancellation, huge exponents & subnormals, R4A-03!)
                xr_q = [Fraction(float(xv[r, j])) for j in range(self.raw_dim)]
                if self.proj_mat is not None:
                    z_q = [
                        sum(
                            (xr_q[j] * Fraction(float(self.proj_mat[j, c])) for j in range(self.raw_dim) if xr_q[j] != 0),
                            Fraction(0, 1),
                        )
                        for c in range(self.eff_dim)
                    ]
                else:
                    z_q = xr_q
                norm_sq_q = sum((v * v for v in z_q), Fraction(0, 1))
                if norm_sq_q == 0:
                    q_py.append([0] * self.eff_dim)
                elif norm_sq_q <= clip_sq_q:
                    q_py.append([int(v * self.feature_scale) for v in z_q])
                else:
                    # Exact rational inward truncation: floor(sqrt(a / b)) == isqrt(a // b) identically!
                    # Immune to Decimal/FP64 rounding underflow/overflow & guarantees ||q||_2 <= clip * scale (R3A-08, R4A-03).
                    row_ints: List[int] = []
                    for v in z_q:
                        if v == 0:
                            row_ints.append(0)
                        else:
                            ratio_sq = ((v * clip_q * self.feature_scale) ** 2) / norm_sq_q
                            mag = math.isqrt(ratio_sq.numerator // ratio_sq.denominator)
                            row_ints.append(mag if v > 0 else -mag)
                    q_py.append(row_ints)
            else:
                z_r = np.ldexp(z_scaled[r], row_exps[r] + col_exps)
                if not np.all(np.isfinite(z_r)):
                    raise ValueError("Projected tenant row overflowed float64 outside exact path")
                zm = float(np.max(np.abs(z_r)))
                if zm == 0.0:
                    q_py.append([0] * self.eff_dim)
                else:
                    u_r = z_r / zm
                    un = float(np.linalg.norm(u_r))
                    if un == 0.0:
                        q_py.append([0] * self.eff_dim)
                    elif (math.log(zm) + math.log(un)) > math.log(self.tenant_l2_clip):
                        zc = (u_r / un) * self.tenant_l2_clip
                        q_py.append([int(math.trunc(float(zc[c]) * scale_f)) for c in range(self.eff_dim)])
                    else:
                        q_py.append([int(math.trunc(float(z_r[c]) * scale_f)) for c in range(self.eff_dim)])

        # Overflow-free exact Gram & Moment computation (C01-13)
        max_q = max((abs(v) for row in q_py for v in row), default=0)
        if (not self._use_bigint_ledger) and (n_rows * max_q * max_q < (1 << 62)):
            q_arr = np.array(q_py, dtype=np.int64)
            y_oh = np.zeros((n_rows, self.num_classes), dtype=np.int64)
            y_oh[np.arange(n_rows), yv] = 1
            g_py = (q_arr.T @ q_arr).tolist()
            m_py = (q_arr.T @ y_oh).tolist()
        else:
            g_py = [[0] * self.eff_dim for _ in range(self.eff_dim)]
            m_py = [[0] * self.num_classes for _ in range(self.eff_dim)]
            for r in range(n_rows):
                qr = q_py[r]
                cls_r = int(yv[r])
                for i in range(self.eff_dim):
                    qi = qr[i]
                    if qi == 0:
                        continue
                    m_py[i][cls_r] += qi
                    gi = g_py[i]
                    for j in range(self.eff_dim):
                        gi[j] += qi * qr[j]

        # Exact inward Frobenius clip onto exact Fraction integer ball matching release_private_ridge (C01-12, W2-04-S05-F01)
        s_q = Fraction(self.feature_scale, 1)
        g_cap_q = (s_q * s_q) * (clip_q * clip_q)
        m_cap_q = s_q * clip_q
        g_int_sq_cap = (g_cap_q.numerator * g_cap_q.numerator) // (g_cap_q.denominator * g_cap_q.denominator)
        m_int_sq_cap = (m_cap_q.numerator * m_cap_q.numerator) // (m_cap_q.denominator * m_cap_q.denominator)
        g_clipped = self._inward_clip_exact_int_matrix(g_py, None, symmetric=True, cap_sq_int=g_int_sq_cap)
        m_clipped = self._inward_clip_exact_int_matrix(m_py, None, symmetric=False, cap_sq_int=m_int_sq_cap)

        out_dtype = object if self._use_bigint_ledger else np.int64
        if not self._use_bigint_ledger:
            i64_lo, i64_hi = -(1 << 63), (1 << 63) - 1
            if any(not (i64_lo <= v <= i64_hi) for row in g_clipped for v in row) or any(
                not (i64_lo <= v <= i64_hi) for row in m_clipped for v in row
            ):
                self._use_bigint_ledger = True
                self._gram_sum = self._gram_sum.astype(object)
                self._moment_sum = self._moment_sum.astype(object)
                out_dtype = object
        return np.array(g_clipped, dtype=out_dtype), np.array(m_clipped, dtype=out_dtype)

    def enroll_tenant(self, tenant_id: str, X: np.ndarray, y: np.ndarray) -> bool:
        tid = str(tenant_id)
        if tid in self._tombstones or tid in self._tenants:
            return False
        g_int, m_int = self._project_and_clip_tenant(X, y)
        dep = ClippedTenantDeposit(tenant_id=tid, gram_int=g_int, moment_int=m_int, count=int(np.asarray(X).shape[0]))
        self._tenants[tid] = dep
        self._tenant_mu_sq_spent.setdefault(tid, 0.0)
        self._tenant_mu_sq_spent_q.setdefault(tid, Fraction(0, 1))
        if self._use_bigint_ledger or self._gram_sum.dtype == object or g_int.dtype == object:
            self._gram_sum = self._gram_sum.astype(object) + g_int.astype(object)
            self._moment_sum = self._moment_sum.astype(object) + m_int.astype(object)
        else:
            # Guard against int64 aggregate wraparound by promoting to object if near int64 limit
            g_lim = (1 << 62)
            if int(np.max(np.abs(self._gram_sum))) + int(np.max(np.abs(g_int))) >= g_lim or (
                int(np.max(np.abs(self._moment_sum))) + int(np.max(np.abs(m_int))) >= g_lim
            ):
                self._use_bigint_ledger = True
                self._gram_sum = self._gram_sum.astype(object) + g_int.astype(object)
                self._moment_sum = self._moment_sum.astype(object) + m_int.astype(object)
            else:
                self._gram_sum = self._gram_sum + g_int
                self._moment_sum = self._moment_sum + m_int
        self._total_count += dep.count
        return True

    def excise_tenant(self, tenant_id: str) -> bool:
        """Exact `Hot == Cold` (`DelSHA == 0`) integer subtraction; excised tenant pays 0 future DP spend!"""
        tid = str(tenant_id)
        self._tombstones.add(tid)
        dep = self._tenants.pop(tid, None)
        if dep is None:
            return False
        if self._gram_sum.dtype == object or dep.gram_int.dtype == object:
            self._gram_sum = self._gram_sum.astype(object) - dep.gram_int.astype(object)
            self._moment_sum = self._moment_sum.astype(object) - dep.moment_int.astype(object)
        else:
            self._gram_sum = self._gram_sum - dep.gram_int
            self._moment_sum = self._moment_sum - dep.moment_int
        self._total_count -= dep.count
        return True

    def ledger_sha256(self) -> str:
        """Internal audit-only exact Glass-Jar digest (NEVER publish unsalted externally — see `V6-M29`!)."""
        h = hashlib.sha256()
        h.update(f"rdp_jar_v6|p={self.eff_dim}|c={self.num_classes}|n={self._total_count}|".encode("utf-8"))
        # Canonical decimal ASCII works identically across int64 & arbitrary-precision object ledgers!
        h.update(",".join(str(int(v)) for v in self._gram_sum.ravel()).encode("ascii"))
        h.update(b"|")
        h.update(",".join(str(int(v)) for v in self._moment_sum.ravel()).encode("ascii"))
        return h.hexdigest()

    def release_private_ridge(
        self,
        *,
        ridge_lambda: float = 5.0,
        mu_release: float = 0.11,
        rng_seed: Optional[int] = None,
        retire_exhausted_tenants: bool = False,
    ) -> PrivateSSRSRelease:
        """Publish ONE fresh-noise DP Ridge head, charging every live tenant `mu_release^2`.

        Assumes public participation schedule under the common-schedule odometer theorem
        (`V6M28` / `V9M35`). Budget enforcement uses exact rational (`Fraction`) comparison
        with zero additive tolerance slack (C01-14).
        """
        ridge_lam_f = require_finite_float(ridge_lambda, "ridge_lambda", min_value=0.0, strict_min=True)
        mu_rel_f = require_finite_float(mu_release, "mu_release", min_value=0.0, strict_min=True)
        if type(retire_exhausted_tenants) is not bool:
            raise ValueError(
                f"retire_exhausted_tenants must be a literal bool, got {type(retire_exhausted_tenants).__name__}."
            )
        seed_i: Optional[int] = None if rng_seed is None else require_strict_int(rng_seed, "rng_seed")
        mu_q = Fraction(mu_rel_f)
        step_mu_sq_q = mu_q * mu_q

        # Exact rational per-tenant Rényi filter (`V6-M28`) or auto-retire (`V9-M35`) — stage excisions atomically (F05, W2-04-S05-F05)!
        exhausted = [
            tid
            for tid in sorted(self._tenants.keys())
            if self._tenant_mu_sq_spent_q.get(tid, Fraction(0, 1)) + step_mu_sq_q > self._renyi_cap_q
        ]
        pending_retire: List[str] = []
        if exhausted:
            if retire_exhausted_tenants:
                exhausted_set = set(exhausted)
                surviving_ids = [tid for tid in sorted(self._tenants.keys()) if tid not in exhausted_set]
                if not surviving_ids:
                    for tid in exhausted:
                        self.excise_tenant(tid)
                    hist_max_q = max(self._tenant_mu_sq_spent_q.values(), default=Fraction(0, 1))
                    return PrivateSSRSRelease(
                        release_counter=self.release_counter,
                        weights=np.zeros((self.eff_dim, self.num_classes), dtype=np.float64),
                        bias=np.zeros(self.num_classes, dtype=np.float64),
                        mu_release=0.0,
                        sigma_noise=float("inf"),
                        auroc_gdp_ceiling=0.5,
                        max_tenant_renyi_spent=0.0,
                        renyi_cap=self.renyi_mu_sq_cap,
                        abstained=True,
                        reason="ABSTAIN_ALL_TENANTS_RETIRED",
                        max_historical_renyi_spent=_frac_to_float_up(hist_max_q),
                    )
                pending_retire = exhausted
            else:
                live_max_q = max((self._tenant_mu_sq_spent_q.get(k, Fraction(0, 1)) for k in self._tenants), default=Fraction(0, 1))
                live_max_f = _frac_to_float_up(live_max_q)
                hist_max_q = max(self._tenant_mu_sq_spent_q.values(), default=Fraction(0, 1))
                return PrivateSSRSRelease(
                    release_counter=self.release_counter,
                    weights=np.zeros((self.eff_dim, self.num_classes), dtype=np.float64),
                    bias=np.zeros(self.num_classes, dtype=np.float64),
                    mu_release=0.0,
                    sigma_noise=float("inf"),
                    auroc_gdp_ceiling=gdp_auroc_ceiling(math.sqrt(max(0.0, live_max_f))),
                    max_tenant_renyi_spent=live_max_f,
                    renyi_cap=self.renyi_mu_sq_cap,
                    abstained=True,
                    reason="ABSTAIN_RENYI_ODOMETER_EXHAUSTED",
                    max_historical_renyi_spent=_frac_to_float_up(hist_max_q),
                )

        # Preflight whitened joint Gaussian sensitivity & scale BEFORE mutating counter, retiring, or debiting any tenant!
        clip_q = Fraction(self.tenant_l2_clip)
        s_q = Fraction(self.feature_scale, 1)
        g_cap_q = (s_q * s_q) * (clip_q * clip_q)
        m_cap_q = s_q * clip_q
        g_int_sq_cap = (g_cap_q.numerator * g_cap_q.numerator) // (g_cap_q.denominator * g_cap_q.denominator)
        m_int_sq_cap = (m_cap_q.numerator * m_cap_q.numerator) // (m_cap_q.denominator * m_cap_q.denominator)
        whitened_sens_sq_q = (
            Fraction(g_int_sq_cap, 2 * (self.feature_scale ** 4))
            + Fraction(m_int_sq_cap, self.feature_scale ** 2)
        )
        if whitened_sens_sq_q <= 0:
            whitened_sens_sq_q = (clip_q ** 4) / Fraction(2, 1) + (clip_q ** 2)
        sigma = _sqrt_frac_up(whitened_sens_sq_q / (mu_q * mu_q))
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError(
                f"Noise standard deviation overflows or underflows float64 (mu_release={mu_rel_f}, clip={self.tenant_l2_clip})."
            )

        # Stage residual ledger sums without mutating self._tenants/_tombstones until w_pub is verified finite
        if pending_retire:
            staged_gram = self._gram_sum.astype(object).copy()
            staged_moment = self._moment_sum.astype(object).copy()
            for tid in pending_retire:
                dep = self._tenants[tid]
                staged_gram = staged_gram - dep.gram_int.astype(object)
                staged_moment = staged_moment - dep.moment_int.astype(object)
        else:
            staged_gram = self._gram_sum
            staged_moment = self._moment_sum

        s_int = int(self.feature_scale)
        s2_int = s_int * s_int
        # Stage fresh per-release RNG draw & exact-rational noise addition BEFORE rounding to float64
        # so non-dyadic feature_scale or large cohorts never amplify binary64 conversion sensitivity (W5-02-S02-F02).
        next_counter = self.release_counter + 1
        if seed_i is None:
            rng = np.random.default_rng()
        else:
            # Mix next_counter so even a fixed caller base seed produces strictly fresh draws per release!
            mix = hashlib.sha256(f"{seed_i}:{next_counter}".encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(mix[:8], "little"))

        with np.errstate(over="ignore", invalid="ignore"):
            g_noise_raw = rng.normal(0.0, sigma, size=staged_gram.shape)
            g_noise = 0.5 * (g_noise_raw + g_noise_raw.T) * math.sqrt(2.0)
            m_noise = rng.normal(0.0, sigma, size=staged_moment.shape)
        if not (np.all(np.isfinite(g_noise)) and np.all(np.isfinite(m_noise))):
            raise ValueError("Gaussian noise draw overflowed float64.")
        try:
            g_pub = np.array(
                [
                    [
                        float(Fraction(int(v), s2_int) + Fraction(float(g_noise[r_idx, c_idx])))
                        for c_idx, v in enumerate(row)
                    ]
                    for r_idx, row in enumerate(staged_gram.tolist())
                ],
                dtype=np.float64,
            )
            m_pub = np.array(
                [
                    [
                        float(Fraction(int(v), s_int) + Fraction(float(m_noise[r_idx, c_idx])))
                        for c_idx, v in enumerate(row)
                    ]
                    for r_idx, row in enumerate(staged_moment.tolist())
                ],
                dtype=np.float64,
            )
        except OverflowError as exc:
            raise ValueError("Ledger sufficient statistics are not representable in float64.") from exc
        if not (
            np.all(np.isfinite(g_noise))
            and np.all(np.isfinite(m_noise))
            and np.all(np.isfinite(g_pub))
            and np.all(np.isfinite(m_pub))
        ):
            raise ValueError("Private ridge noise draw overflowed float64; no privacy budget was debited.")

        try:
            with np.errstate(over="ignore", invalid="ignore"):
                eigvals, eigvecs = np.linalg.eigh(g_pub)
                if not (np.all(np.isfinite(eigvals)) and np.all(np.isfinite(eigvecs))):
                    raise ValueError("Non-finite eigendecomposition during private ridge release.")
                g_psd = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
                a_mat = g_psd + ridge_lam_f * np.eye(self.eff_dim, dtype=np.float64)
                w_pub = np.linalg.solve(a_mat, m_pub)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Private ridge linear solve failed: {exc}") from exc
        if not np.all(np.isfinite(w_pub)):
            raise ValueError("Private ridge weights are non-finite; no privacy budget was debited.")
        bias_pub = np.zeros(self.num_classes, dtype=np.float64)

        # Commit pending retirements and exact rational debits atomically ONLY after all outputs are verified finite!
        for tid in pending_retire:
            self.excise_tenant(tid)
        for tid in sorted(self._tenants.keys()):
            new_q = self._tenant_mu_sq_spent_q.get(tid, Fraction(0, 1)) + step_mu_sq_q
            self._tenant_mu_sq_spent_q[tid] = new_q
            self._tenant_mu_sq_spent[tid] = _frac_to_float_up(new_q)
        self.release_counter = next_counter

        # Live maximum is 0.0 on empty bank (never falls back to proposed step; F03); expose historical max separately.
        live_max_q = max((self._tenant_mu_sq_spent_q.get(k, Fraction(0, 1)) for k in self._tenants), default=Fraction(0, 1))
        live_max_f = _frac_to_float_up(live_max_q)
        hist_max_q = max(self._tenant_mu_sq_spent_q.values(), default=Fraction(0, 1))
        hist_max_f = _frac_to_float_up(hist_max_q)
        return PrivateSSRSRelease(
            release_counter=self.release_counter,
            weights=w_pub,
            bias=bias_pub,
            mu_release=mu_rel_f,
            sigma_noise=float(sigma),
            auroc_gdp_ceiling=gdp_auroc_ceiling(math.sqrt(max(0.0, live_max_f))),
            max_tenant_renyi_spent=live_max_f,
            renyi_cap=self.renyi_mu_sq_cap,
            abstained=False,
            reason="RELEASED_FRESH_ANALYTIC_GAUSSIAN",
            max_historical_renyi_spent=hist_max_f,
        )


@dataclass(frozen=True)
class SaltedHidingWitnessFrame:
    """37-byte privacy-preserving `ExecWitness` frame (`V6-M29`).

    Wire layout (exactly 37 bytes, matching `V5-M33`):
      - `1 B` op_code (`uint8`)
      - `4 B` sequence number (`uint32`, big-endian)
      - `32 B` `masked_payload = raw_payload XOR salt_32` where `raw_payload` packs
        `arg0 (8B) || arg1 (8B) || state_digest_16 (16B)`.

    Proved in `V6M29HidingExecWitnessCommit.lean`:
      - With a uniformly random secret 32-byte `salt`, the published 32-byte masked field is
        perfectly uniform and statistically independent of ledger membership (`transcript DP == snapshot DP` iff!),
        closing the unsalted SHA-256 `AUROC = 1.00` membership leak!
    """

    op_code: int
    seq_no: int
    masked_payload_32: bytes
    commitment_sha256: str

    def to_wire_37b(self) -> bytes:
        _require(0 <= self.op_code <= 255 and 0 <= self.seq_no < (1 << 32), "Invalid header fields.")
        _require(len(self.masked_payload_32) == 32, "masked_payload_32 must be exactly 32 bytes.")
        return struct.pack(">BI", int(self.op_code), int(self.seq_no)) + self.masked_payload_32


class SaltedHidingExecWitness:
    """Salted XOR hiding commitment engine for 37-byte `ExecWitness` frames (`V6-M29`)."""

    @staticmethod
    def pack_raw_payload(arg0: int, arg1: int, state_digest_hex: str) -> bytes:
        d_bytes = bytes.fromhex(str(state_digest_hex))
        _require(len(d_bytes) >= 16, "state_digest_hex must be at least 16 bytes (32 hex chars).")
        return struct.pack(">qq", int(arg0), int(arg1)) + d_bytes[:16]

    @classmethod
    def seal_frame(
        cls,
        *,
        op_code: int,
        seq_no: int,
        arg0: int,
        arg1: int,
        state_digest_hex: str,
        salt_32: bytes,
    ) -> SaltedHidingWitnessFrame:
        _require(len(salt_32) == 32, "salt_32 must be exactly 32 uniform random bytes.")
        raw = cls.pack_raw_payload(arg0, arg1, state_digest_hex)
        masked = bytes(a ^ b for a, b in zip(raw, salt_32))
        commit = hashlib.sha256(b"v6_m29_commit|" + salt_32 + raw).hexdigest()
        return SaltedHidingWitnessFrame(
            op_code=int(op_code),
            seq_no=int(seq_no),
            masked_payload_32=masked,
            commitment_sha256=commit,
        )

    @classmethod
    def open_and_verify(
        cls,
        frame: SaltedHidingWitnessFrame,
        salt_32: bytes,
        *,
        expected_arg0: int,
        expected_arg1: int,
        expected_state_digest_hex: str,
    ) -> bool:
        _require(len(salt_32) == 32, "salt_32 must be 32 bytes.")
        recovered = bytes(a ^ b for a, b in zip(frame.masked_payload_32, salt_32))
        expected = cls.pack_raw_payload(expected_arg0, expected_arg1, expected_state_digest_hex)
        commit_ok = hashlib.sha256(b"v6_m29_commit|" + salt_32 + recovered).hexdigest() == frame.commitment_sha256
        return (recovered == expected) and commit_ok


__all__ = [
    "analytic_gaussian_delta",
    "calibrate_analytic_gaussian_mu",
    "gdp_auroc_ceiling",
    "generic_dp_auroc_ceiling",
    "discrete_gaussian_renyi_divergence",
    "ClippedTenantDeposit",
    "PrivateSSRSRelease",
    "ReversibleDPSufficientStatBank",
    "SaltedHidingWitnessFrame",
    "SaltedHidingExecWitness",
]
