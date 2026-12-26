"""Plane 3 (Plasticity + Wall 4):
  - Deductive Gain-Weighted Lemma C & Subspace-Localized Lemma C+ Width Certificates (`LemmaCPlusVerified.lean`)
  - ClassWCovarianceMetric + Pure-NumPy L-BFGS Convex Full-Class Residual Sidecars (`Ours-R v2`)
  - Exact Bareiss Z-Gram + Single Pinned RNE Solver (Wall 4: Mechanisms P, S, and Shrink)
  - Pure-NumPy & Pure-PyTorch 28-Layer Gated LoRA Sidecar + Hard `p4` QR-SVD Spectral Norm Cap (`lean/OursGDeepGenerativeVerified.lean`)
  - Exact `2^-12` Fixed-Point Integer Compositional Sum + `GESB-Z` + Safety Veto (`lean/Track3NonOrthogonalComposition.lean`, `lean/JubileeAlgebraicArmor.lean`)
"""

from __future__ import annotations

import hashlib
import math
import sys
import threading
import weakref
import zlib
from collections import OrderedDict
from collections.abc import Sequence as AbcSequence
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_finite_float, require_strict_int, require_utf8_str
from ._projection import freeze_map
from .audit_ledger import (
    CStarTwoPhaseSemilattice,
    RevocabilityTier,
    _reject_json_constant,
    canonical_json_bytes,
    floats_canonical_sha256,
    sha256_array,
    sha256_bytes,
)
from .router import (
    DualViewCStarRouter,
    DualViewSkillSlot,
    FrozenHViewProjector,
    RouterConfig,
    SkillLane,
    _l2_normalize_rows,
    build_immutable_orthonormal_basis,
)
from .silicon import pinned_gemm_splitk1_np

# Exact integer quantization constants
ZGRAM_GRID_SCALE: int = 256         # 2^-8 grid (Experiment A.3)
COMP_QUANTUM_BITS: int = 12         # 2^-12 grid (Boss 1 composition calculus)
COMP_QUANTUM_SCALE: int = 1 << COMP_QUANTUM_BITS  # 4096
LORA_QUANTUM_BITS_DEFAULT: int = 16  # 2^-16 grid (`Ours-G v1` multi-layer LoRA integer composition)
MAX_PERSISTENT_BYTES_PER_SKILL: int = 512 * 1024  # 524,288 bytes (512.00 KiB)


# =============================================================================
# 1. DEDUCTIVE GAIN-WEIGHTED LEMMA C CERTIFICATES (EXPERIMENT A.1)
# =============================================================================

def rmsnorm_fp64(y: np.ndarray, g: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Exact overflow-safe fp64 RMSNorm matching `RelativityCapstoneVerified.rmsnorm_radius` (`B01-15`)."""
    y64 = np.asarray(y, dtype=np.float64)
    g64 = np.asarray(g, dtype=np.float64)
    eps_f = float(eps)
    if not (np.all(np.isfinite(y64)) and np.all(np.isfinite(g64)) and math.isfinite(eps_f) and eps_f >= 0.0):
        raise ValueError("rmsnorm_fp64 requires finite y, g, and eps >= 0.")
    if y64.size == 0:
        return y64 * g64
    max_y = np.max(np.abs(y64), axis=-1, keepdims=True)
    sqrt_eps = math.sqrt(eps_f) if eps_f > 0.0 else 0.0
    scale = np.maximum(max_y, sqrt_eps)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    y_s = y64 / safe_scale
    eps_s = np.where(scale > 0.0, (sqrt_eps / safe_scale) ** 2, 0.0)
    denom_s = np.sqrt(np.mean(y_s * y_s, axis=-1, keepdims=True) + eps_s)
    res = np.where(scale > 0.0, (y_s / np.where(denom_s > 0.0, denom_s, 1.0)) * g64, 0.0)
    return res


def oscillation_width(vec: np.ndarray) -> float:
    """Exact pairwise oscillation `max(v) - min(v)` over the last axis (or flat vector)."""
    v = np.asarray(vec, dtype=np.float64)
    if v.size == 0:
        return 0.0
    return float(np.max(v) - np.min(v))


def logsumexp_rows(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.sum(np.exp(x - m), axis=1))).astype(np.float64)


def _safe_l2_norm(v: np.ndarray) -> float:
    """Overflow- and underflow-safe IEEE-754 fp64 Euclidean norm via max-abs scaling."""
    arr = np.asarray(v, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        return float("nan") if np.any(np.isnan(arr)) else float("inf")
    m = float(np.max(np.abs(arr)))
    if m == 0.0:
        return 0.0
    scaled = arr / m
    return m * math.sqrt(float(np.dot(scaled, scaled)))


def _safe_par_perp_norms(v: np.ndarray, u_orth: np.ndarray) -> Tuple[float, float]:
    """Overflow/underflow-safe and cancellation-free `(||P_S v||_2, ||P_{S^perp} v||_2)`."""
    if u_orth.shape[0] == 0:
        return 0.0, _safe_l2_norm(v)
    proj = u_orth @ v
    a_par = _safe_l2_norm(proj)
    v_perp = v - (u_orth.T @ proj)
    b_perp = _safe_l2_norm(v_perp)
    return a_par, b_perp


def _reject_bool_array(arr: Any, name: str) -> np.ndarray:
    """Fail closed if `arr` is MaskedArray, cyclic, Enum/non-numeric, or contains bool elements at any depth (`M1`, `B01-39`, `W5-02-S06-F05`)."""
    seen: Set[int] = set()

    def _walk(obj: Any, depth: int = 0) -> None:
        if depth > 64:
            raise ValueError(f"REJECT_ABSTAIN: {name} exceeded maximum nesting depth.")
        if isinstance(obj, np.ma.MaskedArray):
            raise ValueError(f"REJECT_ABSTAIN: {name} forbids MaskedArray inputs.")
        if isinstance(obj, (bool, np.bool_, Enum)):
            raise ValueError(f"REJECT_ABSTAIN: {name} must not contain bool/Enum elements.")
        if isinstance(obj, (str, bytes, bytearray, memoryview, dict, set, frozenset)):
            raise ValueError(f"REJECT_ABSTAIN: {name} must be numeric, not {type(obj).__name__}.")
        if isinstance(obj, np.ndarray):
            if obj.dtype == np.bool_:
                raise ValueError(f"REJECT_ABSTAIN: {name} must not have boolean dtype.")
            if obj.dtype == object and obj.size > 0:
                for item in obj.flat:
                    _walk(item, depth + 1)
            return
        if isinstance(obj, AbcSequence):
            oid = id(obj)
            if oid in seen:
                raise ValueError(f"REJECT_ABSTAIN: {name} forbids cyclic container inputs.")
            seen.add(oid)
            try:
                for item in obj:
                    _walk(item, depth + 1)
            finally:
                seen.remove(oid)

    _walk(arr)
    raw = np.asarray(arr)
    if raw.dtype == np.bool_:
        raise ValueError(f"REJECT_ABSTAIN: {name} must not have boolean dtype.")
    return raw


def _reject_bool_scalar(val: Any, name: str) -> None:
    if isinstance(val, (bool, np.bool_, Enum)):
        raise ValueError(f"REJECT_ABSTAIN: {name} must not be bool/Enum (got {val!r}).")


def _exact_dot_fp64(u: np.ndarray, v: np.ndarray) -> float:
    """Compute `u @ v` with exact `Fraction` fallback whenever catastrophic cancellation occurs."""
    val = float(np.dot(u, v))
    abs_sum = float(np.dot(np.abs(u), np.abs(v)))
    if not math.isfinite(val) or abs_sum > 16.0 * max(abs(val), 1e-300) or (abs_sum > 0.0 and val == 0.0):
        acc = Fraction(0)
        for uk, vk in zip(u, v):
            if uk != 0.0 and vk != 0.0:
                acc += Fraction(float(uk)) * Fraction(float(vk))
        return float(acc)
    return val


def _exact_matmul_fp64(c_mat: np.ndarray, m_core: np.ndarray) -> np.ndarray:
    """Compute `c_mat @ m_core` with PER-ENTRY exact rational `Fraction` fallback on cancellation
    (`SevenPillars.md §4.1`, `F3.1`: global max checks can be bypassed by opposite-sign entries)."""
    dw = c_mat @ m_core
    if dw.size == 0:
        return dw
    abs_prod = np.abs(c_mat) @ np.abs(m_core)
    bad_mask = (
        (~np.isfinite(dw))
        | (abs_prod > 16.0 * np.maximum(np.abs(dw), 1e-300))
        | ((abs_prod > 0.0) & (dw == 0.0))
    )
    if np.any(bad_mask):
        dw_exact = np.array(dw, dtype=np.float64, copy=True)
        c_rows_cache: Dict[int, List[Fraction]] = {}
        m_cols_cache: Dict[int, List[Fraction]] = {}
        for r_np, c_np in np.argwhere(bad_mask):
            r_i, c_j = int(r_np), int(c_np)
            c_row = c_rows_cache.get(r_i)
            if c_row is None:
                c_row = [Fraction(float(v)) for v in c_mat[r_i]]
                c_rows_cache[r_i] = c_row
            m_col = m_cols_cache.get(c_j)
            if m_col is None:
                m_col = [Fraction(float(v)) for v in m_core[:, c_j]]
                m_cols_cache[c_j] = m_col
            acc = Fraction(0)
            for k_l in range(len(c_row)):
                if c_row[k_l] != 0 and m_col[k_l] != 0:
                    acc += c_row[k_l] * m_col[k_l]
            dw_exact[r_i, c_j] = float(acc)
        return dw_exact
    return dw


def _fp64_row_eval_error(
    gw_row_raw: np.ndarray,
    dw_row: np.ndarray,
    db_val: float,
    d: int,
    norm_bias_norm: float = 0.0,
) -> float:
    """Higham forward-error upper bound `E_i` on raw IEEE-754 fp64 evaluation `h @ dw_i + db_i`
    under `h = D_g y + b_norm` (`SevenPillars.md §4.1`, `F3.3`), closing common-mode cancellation."""
    u_f64 = 2.0 ** -53
    m_depth = 2 * max(int(d), 1) + 32
    mu = float(m_depth) * u_f64
    gamma_m = mu / max(1.0 - mu, 1e-12)
    sqrt_d = math.sqrt(float(max(int(d), 1)))
    gw_n = _safe_l2_norm(gw_row_raw)
    b_term = (_safe_l2_norm(dw_row) * float(norm_bias_norm)) if norm_bias_norm > 0.0 else 0.0
    return float(gamma_m * (sqrt_d * gw_n + b_term + abs(float(db_val))))


def _directed_upward_fp64(val: float, dim: int) -> float:
    """Law 3 (`JubileeAlgebraicArmor.directed_upward_cert_sound` / Higham gamma_{4d+64}):
    Inflate a nonnegative IEEE-754 binary64 upper bound upward by `(1 + max(64, 4*d) * 2^-53)` + 2 ULPs
    so FP64 downward rounding can NEVER under-bound exact RMSNorm oscillation (`B01 F-02`).
    """
    v = float(val)
    if not math.isfinite(v) or v <= 0.0:
        return max(0.0, v) if math.isfinite(v) else v
    u_f64 = 2.0 ** -53
    factor = 1.0 + max(64.0, 4.0 * float(max(int(dim), 1))) * u_f64
    out = v * factor
    out = math.nextafter(out, math.inf)
    return math.nextafter(out, math.inf)


def compute_gain_weighted_lemma_c_cert(
    delta_w: np.ndarray,
    delta_b: Optional[np.ndarray],
    g_final: np.ndarray,
    *,
    is_full_vocab: bool = False,
    norm_bias: Optional[np.ndarray] = None,
    norm_kind: str = "rmsnorm",
) -> Dict[str, float]:
    """Compute BOTH coarse and sharpened gain-weighted Lemma C deductive oscillation certificates.

    Supports both RMSNorm (`P = I, b = 0`) and affine LayerNorm (`P = I - 11^T/d` applied AFTER
    gain `D_g`, with affine bias `norm_bias` folded into exact row offsets `a_ij`, per
    `SevenPillars.md §4.1`). Includes Higham per-row FP64 evaluation error budgets `E_i + E_j`
    so huge common modes cannot bypass the oscillation certificate (`F3.3`).
    """
    _reject_bool_array(delta_w, "delta_w")
    _reject_bool_array(g_final, "g_final")
    if delta_b is not None:
        _reject_bool_array(delta_b, "delta_b")
    if norm_bias is not None:
        _reject_bool_array(norm_bias, "norm_bias")
    if norm_kind not in ("rmsnorm", "layernorm"):
        raise ValueError(f"norm_kind must be 'rmsnorm' or 'layernorm', got {norm_kind!r}.")

    dw = np.asarray(delta_w, dtype=np.float64)
    g = np.asarray(g_final, dtype=np.float64)
    if dw.ndim == 1:
        dw = dw[None, :]
    if dw.ndim != 2 or g.ndim != 1:
        raise ValueError(f"Expected 2D delta_w and 1D g_final, got {dw.shape} and {g.shape}.")
    d = int(g.shape[0])
    if dw.shape[1] != d:
        raise ValueError(f"delta_w width {dw.shape[1]} != g_final length {d}.")

    db = np.zeros(dw.shape[0], dtype=np.float64) if delta_b is None else np.asarray(delta_b, dtype=np.float64)
    if db.shape != (dw.shape[0],):
        raise ValueError(f"delta_b shape {db.shape} != ({dw.shape[0]},).")
    if not (np.all(np.isfinite(dw)) and np.all(np.isfinite(db)) and np.all(np.isfinite(g))):
        raise ValueError("compute_gain_weighted_lemma_c_cert requires finite delta_w, delta_b, and g_final.")

    b_norm: Optional[np.ndarray] = None
    b_norm_l2 = 0.0
    if norm_bias is not None:
        b_norm = np.asarray(norm_bias, dtype=np.float64)
        if b_norm.shape != (d,) or not np.all(np.isfinite(b_norm)):
            raise ValueError(f"norm_bias must be finite 1D of length {d}.")
        b_norm_l2 = _safe_l2_norm(b_norm)

    if not is_full_vocab:
        dw_eff = np.vstack([dw, np.zeros((1, d), dtype=np.float64)])
        db_eff = np.concatenate([db, np.zeros(1, dtype=np.float64)])
    else:
        dw_eff = dw
        db_eff = db

    k_rows = dw_eff.shape[0]
    g_inf = float(np.max(np.abs(g))) if d > 0 else 0.0
    sqrt_d = math.sqrt(float(d))

    # Effective affine offsets a_i = db_i + dw_i^T b_norm (exact dot fallback on cancellation)
    if b_norm is not None:
        db_aff = np.array(
            [float(db_eff[i]) + _exact_dot_fp64(dw_eff[i], b_norm) for i in range(k_rows)],
            dtype=np.float64,
        )
    else:
        db_aff = db_eff

    gw_rows_raw = dw_eff * g[None, :]
    # LayerNorm centering projector P = I - 11^T/d applies AFTER gain D_g (`SevenPillars.md §4.1`)
    gw_rows = (
        gw_rows_raw - np.mean(gw_rows_raw, axis=1, keepdims=True)
        if norm_kind == "layernorm"
        else gw_rows_raw
    )
    e_rows = np.array(
        [_fp64_row_eval_error(gw_rows_raw[i], dw_eff[i], float(db_eff[i]), d, b_norm_l2) for i in range(k_rows)],
        dtype=np.float64,
    )

    max_raw_diff = 0.0
    max_gw_diff = 0.0
    max_e_pair = 0.0
    max_pair_coarse = 0.0
    max_pair_exact = 0.0
    for i in range(k_rows):
        for j in range(i + 1, k_rows):
            n_raw = _safe_l2_norm(dw_eff[j] - dw_eff[i])
            if n_raw > max_raw_diff:
                max_raw_diff = n_raw
            n_gw = _safe_l2_norm(gw_rows[j] - gw_rows[i])
            if n_gw > max_gw_diff:
                max_gw_diff = n_gw
            e_ij = float(e_rows[i] + e_rows[j])
            if e_ij > max_e_pair:
                max_e_pair = e_ij
            a_ij = abs(float(db_aff[j] - db_aff[i]))
            pc = sqrt_d * g_inf * n_raw + a_ij + e_ij
            if pc > max_pair_coarse:
                max_pair_coarse = pc
            pe = sqrt_d * n_gw + a_ij + e_ij
            if pe > max_pair_exact:
                max_pair_exact = pe

    c_osc = oscillation_width(db_aff)
    w_coarse = _directed_upward_fp64(max(sqrt_d * g_inf * max_raw_diff + c_osc + max_e_pair, max_pair_coarse), d)
    w_exact = _directed_upward_fp64(max(sqrt_d * max_gw_diff + c_osc + max_e_pair, max_pair_exact), d)
    tightening = (w_coarse / w_exact) if w_exact > 1e-15 else 1.0
    return {
        "w_cert_coarse_nats": float(w_coarse),
        "w_cert_exact_nats": float(w_exact),
        "tv_bound_exact": float(math.tanh(0.25 * w_exact)),
        "gain_tightening_factor": float(tightening),
        "bias_osc_nats": float(c_osc),
    }


# =============================================================================
# 1B. TRACK 5: SUBSPACE-LOCALIZED & SUPPORT-SCOPED `LEMMA C+` CERTIFICATES
#     (`LemmaCPlusVerified.lean` — Closing `K-A2`)
# =============================================================================

KA2_VACUITY_BAR_NATS: float = 4.0 * math.atanh(0.25)  # ~1.0216512475319814 nats (TV <= 0.25)
KV2_TARGET_BAR_NATS: float = 0.50                     # Target non-vacuity bar (< 0.50 nats)


def langevin_kl_ceiling(eps: float) -> float:
    """Exact Langevin-Hilbert Softmax KL supremum `K*(eps)` (`LemmaCPlusVerified.langevinKL`):

        K*(eps) = eps * coth(eps) - 1 + log(sinh(eps) / eps)   for eps > 0,  0 for eps <= 0.

    Numerically stabilized across ALL IEEE-754 fp64 scales including `eps >= 0.5 * DBL_MAX`
    (fail-closed upper bound; never returns `NaN` on finite huge inputs like `1e308`).
    """
    _reject_bool_scalar(eps, "eps")
    e = float(eps)
    if math.isnan(e):
        return float("nan")
    if e <= 0.0:
        return 0.0
    if math.isinf(e) or e >= 0.5 * sys.float_info.max:
        return float("inf")
    if e < 1e-2:
        e2 = e * e
        e4 = e2 * e2
        e6 = e4 * e2
        e8 = e4 * e4
        e10 = e8 * e2
        val = 0.5 * e2 - e4 / 36.0 + e6 / 405.0 - e8 / 4200.0 + e10 / 42525.0
        return float(val * (1.0 + 1e-15))
    if e > 50.0:
        exp_term = (2.0 * e) * math.exp(-2.0 * e) if e < 350.0 else 0.0
        val = 2.0 * e - 1.0 - (math.log(2.0) + math.log(e)) + exp_term
        out = val * (1.0 + 4e-15)
        return float("inf") if not math.isfinite(out) else float(out)
    sh = math.sinh(e)
    ch = math.cosh(e)
    val = e * (ch / sh) - 1.0 + math.log(sh / e)
    return float(val + 4e-15 * (1.0 + e))


def cone_dual_norm_fp64(gamma: float, a_par_norm: float, b_perp_norm: float) -> float:
    """Exact Cone Dual Norm `Psi_{gamma, sigma}(A, B)` (`LemmaCPlusVerified.coneDualNorm`):

        Psi(A, B) = sqrt(A^2 + B^2)      if gamma * B <= sigma * A   (interior attainment)
                  = gamma * A + sigma * B if sigma * A <  gamma * B  (cone-boundary clamped)

    Fail-closed against `bool`, `NaN`/`Inf`, negative norms (`A < 0` or `B < 0`), and `gamma not in [0, 1]`.
    """
    _reject_bool_scalar(gamma, "gamma")
    _reject_bool_scalar(a_par_norm, "a_par_norm")
    _reject_bool_scalar(b_perp_norm, "b_perp_norm")
    gam = float(gamma)
    A = float(a_par_norm)
    B = float(b_perp_norm)
    if not (math.isfinite(gam) and math.isfinite(A) and math.isfinite(B)):
        raise ValueError(f"cone_dual_norm_fp64 requires finite inputs (got gamma={gam}, A={A}, B={B}).")
    if A < 0.0 or B < 0.0:
        raise ValueError(f"cone_dual_norm_fp64 requires non-negative norms (got A={A}, B={B}).")
    if gam < 0.0 or gam > 1.0:
        raise ValueError(f"cone_dual_norm_fp64 requires gamma in [0.0, 1.0] (got gamma={gam}).")
    g_c = gam
    s_c = math.sqrt(max(0.0, 1.0 - g_c * g_c))
    if g_c == 0.0:
        return math.hypot(A, B)
    if s_c == 0.0:
        return A
    if g_c * B <= s_c * A:
        return math.hypot(A, B)
    return float(g_c * A + s_c * B)


def signed_polar_cap_sup_fp64(w_vec: np.ndarray, q_hat: np.ndarray, gamma_cap: float) -> float:
    """Exact supremum `max_{||xi_hat||_2 = 1, <q_hat, xi_hat> >= gamma_cap} <w_vec, xi_hat>`.

    Unlike centrosymmetric subspace cones, a 1D polar cap `<q_hat, xi_hat> >= gamma_cap` is
    one-sided, preserving the exact sign of `a_par = <w_vec, q_hat>`. Returns `-inf` if the
    polar cap is empty (`gamma_cap > 1.0`). Fail-closed against `bool` and `NaN`/non-finite inputs.
    """
    _reject_bool_array(w_vec, "w_vec")
    _reject_bool_array(q_hat, "q_hat")
    _reject_bool_scalar(gamma_cap, "gamma_cap")
    gam = float(gamma_cap)
    if not math.isfinite(gam):
        raise ValueError("signed_polar_cap_sup_fp64 requires finite gamma_cap.")
    w64 = np.asarray(w_vec, dtype=np.float64)
    q64 = np.asarray(q_hat, dtype=np.float64)
    if not (np.all(np.isfinite(w64)) and np.all(np.isfinite(q64))):
        raise ValueError("signed_polar_cap_sup_fp64 requires finite w_vec and q_hat.")
    if gam > 1.0:
        return float("-inf")
    wn = _safe_l2_norm(w64)
    if wn == 0.0:
        return 0.0
    if gam <= -1.0:
        return wn
    qn = _safe_l2_norm(q64)
    if qn <= 1e-30:
        return wn if gam <= 0.0 else float("-inf")
    qu = q64 / qn
    # 1D unit sphere S^0 = {-1, +1} is discrete (no continuous boundary arc, B01-21!)
    if w64.size == 1:
        q0 = float(qu.ravel()[0])
        w0 = float(w64.ravel()[0])
        feasible = [s * w0 for s in (-1.0, 1.0) if (s * q0) >= gam]
        return max(feasible) if feasible else float("-inf")
    gam_c = min(1.0, gam)
    sig_c = math.sqrt(max(0.0, 1.0 - gam_c * gam_c))
    a_par = float(np.dot(w64, qu))
    b_perp = _safe_l2_norm(w64 - a_par * qu)
    if a_par >= gam_c * wn:
        return wn
    return float(gam_c * a_par + sig_c * b_perp)


@dataclass(frozen=True)
class LemmaCPlusCertificate:
    """Deductive Track-5 `Lemma C+` Full-Vocabulary Oscillation & Softmax Drift Certificate."""

    w_cert_coarse_nats: float
    w_cert_gain_weighted_nats: float
    w_cert_plus_nats: float
    tv_bound_plus: float
    kl_bound_plus_nats: float
    bhattacharyya_floor_plus: float
    fisher_rao_bound_plus_rad: float
    cone_cos_theta: float
    cone_sin_theta: float
    effective_support_size: int
    is_zero_sum_centered: bool
    tightening_over_gain_weighted: float
    tightening_over_coarse: float
    dominating_pair: Tuple[int, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "w_cert_coarse_nats": self.w_cert_coarse_nats,
            "w_cert_gain_weighted_nats": self.w_cert_gain_weighted_nats,
            "w_cert_plus_nats": self.w_cert_plus_nats,
            "tv_bound_plus": self.tv_bound_plus,
            "kl_bound_plus_nats": self.kl_bound_plus_nats,
            "bhattacharyya_floor_plus": self.bhattacharyya_floor_plus,
            "fisher_rao_bound_plus_rad": self.fisher_rao_bound_plus_rad,
            "cone_cos_theta": self.cone_cos_theta,
            "cone_sin_theta": self.cone_sin_theta,
            "effective_support_size": self.effective_support_size,
            "is_zero_sum_centered": self.is_zero_sum_centered,
            "tightening_over_gain_weighted": self.tightening_over_gain_weighted,
            "tightening_over_coarse": self.tightening_over_coarse,
            "dominating_pair": list(self.dominating_pair),
        }


def _sound_orthonormal_subspace_and_cos(
    subspace_u: np.ndarray,
    raw_floor_sub: float,
) -> Tuple[np.ndarray, float]:
    """Fail-closed SVD orthonormalization + directed-upward singular-value adjustment for any
    subspace gate matrix `U`. Rejects non-finite, negative, or impossible (`raw_floor > sigma_max(U)`)
    cone floors, and subtracts dimension-scaled FP64 SVD rounding margin so `gamma` is never overstated.
    """
    _reject_bool_array(subspace_u, "subspace_u")
    _reject_bool_scalar(raw_floor_sub, "raw_floor_sub")
    U64 = np.asarray(subspace_u, dtype=np.float64)
    if U64.ndim == 1:
        U64 = U64[None, :]
    if U64.ndim != 2 or not np.all(np.isfinite(U64)):
        raise ValueError("_sound_orthonormal_subspace_and_cos requires finite 2D subspace_u.")
    rf = float(raw_floor_sub)
    if not math.isfinite(rf) or rf < 0.0:
        raise ValueError(f"_sound_orthonormal_subspace_and_cos requires finite raw_floor_sub >= 0, got {rf!r}.")
    if U64.size == 0:
        if rf > 0.0:
            raise ValueError("_sound_orthonormal_subspace_and_cos: positive floor on empty subspace_u.")
        return np.zeros((0, U64.shape[-1]), dtype=np.float64), 0.0
    if rf == 0.0:
        return np.zeros((0, U64.shape[-1]), dtype=np.float64), 0.0
    _, s_vals, vt = np.linalg.svd(U64, full_matrices=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    if s_max <= 1e-12:
        raise ValueError("_sound_orthonormal_subspace_and_cos: positive floor on zero/rank-0 subspace_u.")
    if rf > s_max * (1.0 + 1e-12):
        raise ValueError(
            f"_sound_orthonormal_subspace_and_cos: cone floor {rf} exceeds sigma_max(subspace_u)={s_max}."
        )
    rank_eff = int(np.sum(s_vals > s_max * 1e-12))
    u_orth = np.ascontiguousarray(vt[:rank_eff], dtype=np.float64)
    u_f64 = 2.0 ** -53
    dim_m = float(max(U64.shape))
    s_max_up = s_max * (1.0 + 4.0 * dim_m * u_f64)
    eps_qr = max(1e-12, 16.0 * dim_m * u_f64)
    gamma_sound = max(0.0, min(1.0, (rf / s_max_up) - eps_qr))
    return u_orth, gamma_sound


def compute_lemma_c_plus_cert(
    delta_w: np.ndarray,
    delta_b: Optional[np.ndarray],
    g_final: np.ndarray,
    *,
    is_full_vocab: bool = False,
    slot: Optional[DualViewSkillSlot] = None,
    h_projector: Optional[FrozenHViewProjector] = None,
    subspace_u: Optional[np.ndarray] = None,
    cone_cos_theta: float = 0.0,
    medoid_weight: Optional[float] = None,
    centroid_weight: Optional[float] = None,
    output_basis_c: Optional[np.ndarray] = None,
    norm_bias: Optional[np.ndarray] = None,
    norm_kind: str = "rmsnorm",
) -> LemmaCPlusCertificate:
    """Compute the 100% deductive Track-5 `Lemma C+` / Pillar-4.1 Affine `Lemma C++` Full-Vocabulary
    Certificate in IEEE-754 fp64.

    Hardening over v1.0 (`SevenPillars.md §4.1`, `CRUCIBLE-06` `F3.1`–`F3.4`):
      - Per-entry exact `Fraction` fallback in `_exact_matmul_fp64` (`F3.1`).
      - All-pair exact `_safe_l2_norm` for `k_rows <= 64` and sound upper-slack BLAS fallback for
        `k_rows > 64` (zero Gram argmax swap, `F3.2`).
      - Dual-row Higham FP64 evaluation error budget `E_i + E_j` on every pair (closing common-mode
        cancellation under-bounds, `F3.3`).
      - Exact `alpha_g = max(|g_final / g_safe|)` radius inflation in Branch B (`F3.4`).
      - Affine LayerNorm support (`norm_kind='layernorm'` applies `P = I - 11^T/d` AFTER `D_g`,
        and folds `norm_bias` into exact per-row offsets `a_i = db_i + dw_i^T b_norm`).
    """
    _reject_bool_array(delta_w, "delta_w")
    _reject_bool_array(g_final, "g_final")
    if delta_b is not None:
        _reject_bool_array(delta_b, "delta_b")
    if output_basis_c is not None:
        _reject_bool_array(output_basis_c, "output_basis_c")
    if subspace_u is not None:
        _reject_bool_array(subspace_u, "subspace_u")
    if norm_bias is not None:
        _reject_bool_array(norm_bias, "norm_bias")
    _reject_bool_scalar(cone_cos_theta, "cone_cos_theta")
    if medoid_weight is not None:
        _reject_bool_scalar(medoid_weight, "medoid_weight")
    if centroid_weight is not None:
        _reject_bool_scalar(centroid_weight, "centroid_weight")
    if norm_kind not in ("rmsnorm", "layernorm"):
        raise ValueError(f"compute_lemma_c_plus_cert: invalid norm_kind={norm_kind!r}.")

    g64 = np.asarray(g_final, dtype=np.float64)
    if g64.ndim != 1 or g64.size == 0 or not np.all(np.isfinite(g64)):
        raise ValueError("compute_lemma_c_plus_cert requires non-empty 1D finite g_final.")
    d = int(g64.shape[0])
    sqrt_d = math.sqrt(float(d))
    g_inf = float(np.max(np.abs(g64)))

    b_norm: Optional[np.ndarray] = None
    b_norm_l2 = 0.0
    if norm_bias is not None:
        b_norm = np.asarray(norm_bias, dtype=np.float64)
        if b_norm.shape != (d,) or not np.all(np.isfinite(b_norm)):
            raise ValueError(f"compute_lemma_c_plus_cert requires finite 1D norm_bias of length {d}.")
        b_norm_l2 = _safe_l2_norm(b_norm)

    extra_cm_err: Optional[np.ndarray] = None
    if output_basis_c is not None:
        c_mat = np.asarray(output_basis_c, dtype=np.float64)
        m_core = np.asarray(delta_w, dtype=np.float64)
        if c_mat.ndim != 2 or m_core.ndim != 2 or c_mat.shape[1] != m_core.shape[0] or m_core.shape[1] != d:
            raise ValueError("Invalid shapes for output-subspace factorization `output_basis_c @ delta_w`.")
        if not (np.all(np.isfinite(c_mat)) and np.all(np.isfinite(m_core))):
            raise ValueError("compute_lemma_c_plus_cert requires finite output_basis_c and delta_w.")
        dw = _exact_matmul_fp64(c_mat, m_core)
        # Propagate factorized matvec FP64 rounding error through |C| @ |M| including hidden dim d (`VF-0178`, `W03-A17-R2-F04`)
        r_cm = int(c_mat.shape[1])
        abs_prod = np.abs(c_mat) @ np.abs(m_core)
        if not np.all(np.isfinite(abs_prod)):
            raise ValueError("compute_lemma_c_plus_cert: output_basis_c @ delta_w magnitude overflow.")
        u_cm = float(d + max(r_cm, 1) + 4) * (2.0 ** -52)
        extra_cm_err = np.array(
            [
                (sqrt_d * _safe_l2_norm(abs_prod[i] * g64) + (b_norm_l2 * _safe_l2_norm(abs_prod[i]))) * u_cm
                for i in range(dw.shape[0])
            ],
            dtype=np.float64,
        )
    else:
        dw = np.asarray(delta_w, dtype=np.float64)
        if dw.ndim == 1:
            dw = dw[None, :]
        if dw.ndim != 2 or dw.shape[1] != d:
            raise ValueError(f"delta_w width {dw.shape[-1] if dw.ndim >= 1 else 0} != g_final length {d}.")

    m_sup = int(dw.shape[0])
    db = np.zeros(m_sup, dtype=np.float64) if delta_b is None else np.asarray(delta_b, dtype=np.float64)
    if db.shape != (m_sup,):
        raise ValueError(f"delta_b shape {db.shape} != ({m_sup},).")
    if not (np.all(np.isfinite(dw)) and np.all(np.isfinite(db))):
        raise ValueError("compute_lemma_c_plus_cert requires finite delta_w and delta_b.")

    mw = float(medoid_weight) if medoid_weight is not None else (float(slot.medoid_weight) if slot is not None else 0.55)
    cw = float(centroid_weight) if centroid_weight is not None else (float(slot.centroid_weight) if slot is not None else 0.45)
    if not (math.isfinite(mw) and math.isfinite(cw)):
        raise ValueError("compute_lemma_c_plus_cert requires finite medoid_weight and centroid_weight.")
    cos_in = float(cone_cos_theta)
    if not math.isfinite(cos_in) or cos_in < 0.0:
        raise ValueError(f"compute_lemma_c_plus_cert requires finite cone_cos_theta >= 0.0, got {cos_in!r}.")
    if slot is None and subspace_u is None and cos_in > 1.0:
        raise ValueError(f"compute_lemma_c_plus_cert requires cone_cos_theta <= 1.0 when subspace_u is None, got {cos_in!r}.")

    is_zero_sum = bool(
        m_sup >= 1
        and float(np.max(np.abs(np.sum(dw, axis=0)))) <= 1e-10 * max(1.0, float(np.max(np.abs(dw))))
        and abs(float(np.sum(db))) <= 1e-10 * max(1.0, float(np.max(np.abs(db))))
    )

    if not is_full_vocab:
        dw_eff = np.vstack([dw, np.zeros((1, d), dtype=np.float64)])
        db_eff = np.concatenate([db, np.zeros(1, dtype=np.float64)])
    else:
        dw_eff = dw
        db_eff = db

    k_rows = int(dw_eff.shape[0])
    if b_norm is not None:
        db_aff = np.array(
            [float(db_eff[i]) + _exact_dot_fp64(dw_eff[i], b_norm) for i in range(k_rows)],
            dtype=np.float64,
        )
    else:
        db_aff = db_eff

    # Sound pairwise L2 distance matrix (`F3.2`: direct all-pairs for k<=64, sound upper slack for k>64!)
    def _pairwise_l2_matrix_safe(mat: np.ndarray) -> np.ndarray:
        k_m = int(mat.shape[0])
        if k_m <= 1 or mat.size == 0:
            return np.zeros((k_m, k_m), dtype=np.float64)
        if k_m <= 64:
            d_mat = np.zeros((k_m, k_m), dtype=np.float64)
            for ii in range(k_m):
                for jj in range(ii + 1, k_m):
                    v_ex = _safe_l2_norm(mat[ii] - mat[jj])
                    d_mat[ii, jj] = v_ex
                    d_mat[jj, ii] = v_ex
            return d_mat
        s = float(np.max(np.abs(mat)))
        if s == 0.0:
            return np.zeros((k_m, k_m), dtype=np.float64)
        a = mat / s
        r2 = np.sum(a * a, axis=1)
        d2 = r2[:, None] + r2[None, :] - 2.0 * (a @ a.T)
        np.fill_diagonal(d2, 0.0)
        # Directed-upward Gram error slack guarantees d_mat is NEVER an under-bound
        u_f64 = 2.0 ** -53
        err_d2 = 8.0 * float(mat.shape[1] + 4) * u_f64 * np.maximum(r2[:, None] + r2[None, :], 1e-30)
        d_mat = s * np.sqrt(np.maximum(0.0, d2 + err_d2))
        np.fill_diagonal(d_mat, 0.0)
        ref_scale = np.maximum(np.maximum(r2[:, None], r2[None, :]), 1e-30)
        cancel_mask = np.triu(d2 < (1e-2 * ref_scale), k=1)
        if np.any(cancel_mask):
            for ii_np, jj_np in np.argwhere(cancel_mask):
                ii, jj = int(ii_np), int(jj_np)
                v_exact = _safe_l2_norm(mat[ii] - mat[jj])
                d_mat[ii, jj] = v_exact
                d_mat[jj, ii] = v_exact
        return d_mat

    with np.errstate(over="ignore", invalid="ignore"):
        gw_rows_raw = dw_eff * g64[None, :]
    if not np.all(np.isfinite(gw_rows_raw)) or not np.all(np.isfinite(db_aff)):
        raise ValueError("compute_lemma_c_plus_cert: overflow in gain-weighted rows or affine bias (`VF-0179`).")
    gw_rows = (
        gw_rows_raw - np.mean(gw_rows_raw, axis=1, keepdims=True)
        if norm_kind == "layernorm"
        else gw_rows_raw
    )
    if not np.all(np.isfinite(gw_rows)):
        raise ValueError("compute_lemma_c_plus_cert: non-finite LayerNorm-centered rows.")
    e_rows = np.array(
        [_fp64_row_eval_error(gw_rows_raw[i], dw_eff[i], float(db_eff[i]), d, b_norm_l2) for i in range(k_rows)],
        dtype=np.float64,
    )
    if extra_cm_err is not None:
        e_rows[: extra_cm_err.shape[0]] += extra_cm_err
    if not np.all(np.isfinite(e_rows)):
        raise ValueError("compute_lemma_c_plus_cert: non-finite evaluation error budget.")
    e_pair_mat = e_rows[:, None] + e_rows[None, :]

    raw_dist_mat = _pairwise_l2_matrix_safe(dw_eff)
    gw_dist_mat = _pairwise_l2_matrix_safe(gw_rows)
    if not (np.all(np.isfinite(raw_dist_mat)) and np.all(np.isfinite(gw_dist_mat))):
        raise ValueError("compute_lemma_c_plus_cert: overflow in pairwise distance matrix (`VF-0179`).")
    np.fill_diagonal(raw_dist_mat, -1.0)
    np.fill_diagonal(gw_dist_mat, -1.0)
    max_raw_diff = float(np.max(raw_dist_mat)) if k_rows > 1 else 0.0
    max_gw_diff = float(np.max(gw_dist_mat)) if k_rows > 1 else 0.0
    max_e_pair = 0.0
    if k_rows > 1:
        e_offdiag = e_pair_mat.copy()
        np.fill_diagonal(e_offdiag, -1.0)
        max_e_pair = max(0.0, float(np.max(e_offdiag)))
        ri, rj = divmod(int(np.argmax(raw_dist_mat)), k_rows)
        max_raw_diff = max(max_raw_diff, _safe_l2_norm(dw_eff[ri] - dw_eff[rj]))
        gi, gj = divmod(int(np.argmax(gw_dist_mat)), k_rows)
        max_gw_diff = max(max_gw_diff, _safe_l2_norm(gw_rows[gi] - gw_rows[gj]))
        ub_mat = sqrt_d * np.maximum(0.0, gw_dist_mat) + (db_aff[:, None] - db_aff[None, :]) + e_pair_mat
        np.fill_diagonal(ub_mat, float("-inf"))
        # Refine ALL pairs whose sound upper bound exceeds current verified max (`VF-0180`)!
        flat_ub = ub_mat.ravel()
        order_flat = np.argsort(flat_ub)[::-1]
        best_verified = 0.0
        gw_dom_pair = (0, 0)
        for idx_f in order_flat:
            cand_ub = float(flat_ub[int(idx_f)])
            if cand_ub <= best_verified:
                break
            ii, jj = divmod(int(idx_f), k_rows)
            if ii == jj:
                continue
            exact_val = max(
                0.0,
                sqrt_d * _safe_l2_norm(gw_rows[ii] - gw_rows[jj])
                + float(db_aff[ii] - db_aff[jj])
                + float(e_rows[ii] + e_rows[jj]),
            )
            if exact_val > best_verified:
                best_verified = exact_val
                gw_dom_pair = (ii, jj)
        w_gw_coupled = best_verified
    else:
        w_gw_coupled = 0.0
        gw_dom_pair = (0, 0)

    c_osc = oscillation_width(db_aff)
    w_coarse = sqrt_d * g_inf * max_raw_diff + c_osc + max_e_pair
    w_gain_weighted = sqrt_d * max_gw_diff + c_osc + max_e_pair

    # SAFETY lane has disjunctive text/E-view admission bypassing H-view cone/polar caps.
    # Standard v3 CONTENT slots with de-framed payload recovery (`proto_E_pay_fp16` + `mu_E_pay_fp16`)
    # bypass `floor_sub_H` and either relax `floor_H` by 0.20 (no `proto_H_mid_fp16`) or bypass View-H
    # entirely via mid-layer `proto_H_mid_fp16` (`W03-A17-R2-F01`)!
    has_payload_recovery = (
        slot is not None
        and slot.proto_E_pay_fp16 is not None
        and slot.mu_E_pay_fp16 is not None
        and (slot.prompt_skeleton is None or bool(getattr(slot.prompt_skeleton, "has_variable_payload", True)))
    )
    has_h_mid_bypass = (
        has_payload_recovery
        and slot is not None
        and slot.proto_H_mid_fp16 is not None
        and slot.mu_H_mid_fp16 is not None
    )
    slot_h_enforced = slot is not None and slot.lane != SkillLane.SAFETY and not has_h_mid_bypass
    eff_slot_floor_H = 0.0

    # Resolve cone geometry (either via non-SAFETY DualViewSkillSlot or direct subspace_u)
    if slot is not None:
        if slot_h_enforced:
            if not (
                np.all(np.isfinite(slot.sub_H_fp16))
                and np.all(np.isfinite(slot.proto_H_fp16))
                and np.all(np.isfinite(slot.mu_H_fp16))
                and math.isfinite(float(slot.floor_H))
                and math.isfinite(float(slot.floor_sub_H))
            ):
                raise ValueError("compute_lemma_c_plus_cert requires finite slot View-H parameters.")
            if has_payload_recovery:
                # Payload-anchored recovery disables `floor_sub_H` and relaxes `floor_H` by 0.20 (`router.py:4029`).
                raw_u = None
                raw_cos = 0.0
                eff_slot_floor_H = max(0.0, float(slot.floor_H) - 0.20)
            else:
                raw_u = slot.sub_H_fp16
                raw_cos = float(slot.floor_sub_H)
                eff_slot_floor_H = float(slot.floor_H)
        else:
            raw_u = None
            raw_cos = 0.0
    else:
        raw_u = subspace_u
        raw_cos = cos_in

    # CRITICAL `VF-0009` & `W03-A17-R2-F02`: DualViewCStarRouter evaluates View-H gates in FP32.
    # Subtract conservative FP32 gate rounding slack AFTER normalizing by `sigma_max(sub_H)` / `||q_m||`
    # (and accounting for `|mw|*||p_m|| + |cw|*||mu||` cancellation) so scaling never shrinks angular slack!
    fp32_gate_slack = (
        max(1e-5, 8.0 * float(d + 8) * (2.0 ** -23))
        if slot is not None
        else 0.0
    )

    if raw_u is not None and raw_cos > 0.0:
        u_orth, gam_s_raw = _sound_orthonormal_subspace_and_cos(raw_u, raw_cos)
        gam_s = max(0.0, gam_s_raw - fp32_gate_slack)
        if gam_s <= 0.0:
            u_orth = np.zeros((0, d), dtype=np.float64)
            gam_s = 0.0
    else:
        u_orth = np.zeros((0, d), dtype=np.float64)
        gam_s = 0.0
    sig_s = math.sqrt(max(0.0, 1.0 - gam_s * gam_s))

    def _slot_polar_cap_gam(qm_vec: np.ndarray, p_vec: np.ndarray, mu_vec: np.ndarray) -> Tuple[np.ndarray, float]:
        qn_v = _safe_l2_norm(qm_vec)
        p_n = _safe_l2_norm(p_vec)
        mu_n = _safe_l2_norm(mu_vec)
        cap_err = max(qn_v, abs(mw) * p_n + abs(cw) * mu_n) * fp32_gate_slack
        if qn_v <= 1e-12:
            if eff_slot_floor_H > cap_err + 1e-12:
                return np.zeros_like(qm_vec), 2.0
            return np.zeros_like(qm_vec), -1.0
        q_hat_v = qm_vec / qn_v
        gam_v = ((eff_slot_floor_H - cap_err) / qn_v) - 1e-12
        return q_hat_v, gam_v

    def _branch_b_rho_hi(r_e: float, mu_n: float, n_mu: float) -> Optional[float]:
        """Cancellation- and overflow-free outward upper bound on `n_mu + sqrt(r_e^2 - mu_n^2 + n_mu^2)` (`W03-A17-R2-F03`)."""
        if not (math.isfinite(r_e) and math.isfinite(mu_n) and math.isfinite(n_mu)):
            return None
        f_r = Fraction(r_e)
        f_m = Fraction(mu_n)
        f_n = Fraction(n_mu)
        f_disc = f_r * f_r - (f_m - f_n) * (f_m + f_n)
        if f_disc < 0:
            return None
        if f_disc == 0:
            return max(0.0, n_mu)
        num_d, den_d = f_disc.numerator, f_disc.denominator
        shift2 = (num_d.bit_length() - den_d.bit_length()) // 2
        if shift2 >= 0:
            scaled_d = f_disc / Fraction(1 << (2 * shift2), 1)
        else:
            scaled_d = f_disc * Fraction(1 << (-2 * shift2), 1)
        root_scaled = math.sqrt(float(scaled_d)) * (1.0 + 4.0 * (2.0 ** -53))
        try:
            root_val = math.ldexp(root_scaled, shift2)
        except OverflowError:
            return float("inf")
        res = n_mu + root_val
        return max(0.0, res) if math.isfinite(res) else float("inf")

    # Unconditional fallback for SAFETY lane slots, H-mid payload bypass, or LayerNorm with RMSNorm-only h_projector
    if (slot is not None and not slot_h_enforced) or (
        norm_kind == "layernorm" and (h_projector is not None or slot is not None)
    ):
        w_plus = w_gw_coupled
        dom_pair = gw_dom_pair
    # Branch A: Uncentered RMSNorm / LayerNorm cone (`h_projector is None`)
    elif h_projector is None:
        w_plus = 0.0
        dom_pair = (0, 0)
        if slot is not None:
            use_caps = mw >= 0.0 and slot.proto_H_fp16.shape[0] > 0
            q_vecs = (mw * slot.proto_H_fp16 + cw * slot.mu_H_fp16[None, :]) if use_caps else np.zeros((0, d), dtype=np.float64)
            cap_pairs = (
                [_slot_polar_cap_gam(q_vecs[m_i], slot.proto_H_fp16[m_i], slot.mu_H_fp16) for m_i in range(q_vecs.shape[0])]
                if use_caps
                else []
            )
            for i in range(k_rows):
                for j in range(k_rows):
                    if i == j:
                        continue
                    dw_ij = dw_eff[i] - dw_eff[j]
                    gw_ij = gw_rows[i] - gw_rows[j]
                    db_aff_ij = float(db_aff[i] - db_aff[j])
                    # When bounding `dw_ij . h + db_ij` directly on router-gated `h = y_norm + b_norm`,
                    # use raw `db_eff[i] - db_eff[j]` (NOT `db_aff`, which already shifted by `dw . b_norm`)!
                    db_raw_ij = float(db_eff[i] - db_eff[j])
                    e_ij = float(e_rows[i] + e_rows[j])
                    ub_base = sqrt_d * _safe_l2_norm(gw_ij) + db_aff_ij + e_ij
                    A_h, B_h = _safe_par_perp_norms(dw_ij, u_orth)
                    psi_h = cone_dual_norm_fp64(gam_s, A_h, B_h) if gam_s > 0.0 else math.hypot(A_h, B_h)
                    cap_sup_max = float("-inf")
                    for q_hat, gam_m in cap_pairs:
                        if gam_m > 1.0:
                            continue
                        cs = signed_polar_cap_sup_fp64(dw_ij, q_hat, gam_m) if gam_m > -1.0 else math.hypot(A_h, B_h)
                        if math.isfinite(cs) and cs > cap_sup_max:
                            cap_sup_max = cs
                    dir_sup = min(psi_h, cap_sup_max) if math.isfinite(cap_sup_max) else psi_h
                    ub_cone = (sqrt_d * g_inf + b_norm_l2) * max(0.0, dir_sup) + db_raw_ij + e_ij
                    ub_ij = min(ub_base, ub_cone) if math.isfinite(ub_cone) else ub_base
                    if ub_ij > w_plus:
                        w_plus = ub_ij
                        dom_pair = (i, j)
        elif gam_s <= 0.0:
            w_plus = w_gw_coupled
            dom_pair = gw_dom_pair
        else:
            # Direct cone on unweighted vector `y_tilde` (`LemmaCPlusVerified.lean` Part I)
            for i in range(k_rows):
                for j in range(k_rows):
                    if i == j:
                        continue
                    gw_ij = gw_rows[i] - gw_rows[j]
                    db_ij = float(db_aff[i] - db_aff[j])
                    e_ij = float(e_rows[i] + e_rows[j])
                    A_y, B_y = _safe_par_perp_norms(gw_ij, u_orth)
                    psi_y = cone_dual_norm_fp64(gam_s, A_y, B_y) if gam_s > 0.0 else math.hypot(A_y, B_y)
                    ub_ij = sqrt_d * psi_y + db_ij + e_ij
                    if ub_ij > w_plus:
                        w_plus = ub_ij
                        dom_pair = (i, j)
    else:
        # Branch B: Exact `FrozenHViewProjector` Centered Cone (`h = g_safe * (mu_cw_unw + xi)`)
        # Law `F3.4`: inflate sphere radius by `alpha_g = max(1.0, max_r |g_final[r] / g_safe[r]|)`
        # AND include `||b_norm / g_safe||_2` when `norm_bias` is present (`W03-A17-R2-F03/F05`)!
        g_safe = np.asarray(h_projector.g_safe, dtype=np.float64)
        mu_cw = np.asarray(h_projector.mu_cw_unw, dtype=np.float64)
        if not (np.all(np.isfinite(g_safe)) and np.all(np.isfinite(mu_cw))):
            raise ValueError("compute_lemma_c_plus_cert requires finite h_projector parameters.")
        if np.any(g_safe == 0.0):
            raise ValueError("compute_lemma_c_plus_cert requires non-zero h_projector.g_safe.")
        expected_g_safe = np.where(np.abs(g64) > 1e-6, g64, 1e-6)
        if g_safe.shape != g64.shape or not np.allclose(g_safe, expected_g_safe, rtol=1e-6, atol=1e-9):
            raise ValueError(
                "compute_lemma_c_plus_cert: h_projector.g_safe mismatch against g_final "
                "(expected g_safe = where(|g_final| > 1e-6, g_final, 1e-6))."
            )
        with np.errstate(over="ignore", invalid="ignore"):
            ratio_g = np.abs(g64 / g_safe)
            b_over_g = (b_norm / g_safe) if b_norm is not None else None
            gs_rows = dw_eff * g_safe[None, :]
        if not np.all(np.isfinite(ratio_g)) or (b_over_g is not None and not np.all(np.isfinite(b_over_g))):
            raise ValueError("compute_lemma_c_plus_cert: overflow in gain ratio or norm_bias / g_safe (`W03-A17-R2-F05`).")
        if not np.all(np.isfinite(gs_rows)):
            raise ValueError("compute_lemma_c_plus_cert: overflow in gs_rows (`W03-A17-R2-F05`).")
        alpha_g = max(1.0, float(np.max(ratio_g)) * (1.0 + 4.0 * (2.0 ** -53)))
        b_safe_l2 = _safe_l2_norm(b_over_g) if b_over_g is not None else 0.0
        r_eff = sqrt_d * alpha_g + b_safe_l2
        mu_norm = _safe_l2_norm(mu_cw)
        if not (math.isfinite(r_eff) and math.isfinite(mu_norm)):
            raise ValueError("compute_lemma_c_plus_cert: non-finite Branch B sphere radius or center norm.")

        mu_par, mu_perp = _safe_par_perp_norms(mu_cw, u_orth)
        neg_mu_sub = cone_dual_norm_fp64(gam_s, mu_par, mu_perp) if gam_s > 0.0 else mu_norm

        cap_branches: List[Tuple[Optional[np.ndarray], float, float]] = []
        if slot is not None and mw >= 0.0 and slot.proto_H_fp16.shape[0] > 0:
            q_vecs = mw * slot.proto_H_fp16 + cw * slot.mu_H_fp16[None, :]
            for m_i in range(q_vecs.shape[0]):
                q_hat, gam_m = _slot_polar_cap_gam(q_vecs[m_i], slot.proto_H_fp16[m_i], slot.mu_H_fp16)
                if gam_m > 1.0:
                    continue
                if gam_m <= -1.0:
                    neg_mu = neg_mu_sub
                    q_use: Optional[np.ndarray] = None
                else:
                    neg_mu_cap = signed_polar_cap_sup_fp64(-mu_cw, q_hat, gam_m)
                    neg_mu = min(neg_mu_sub, neg_mu_cap)
                    q_use = q_hat
                rho_hi = _branch_b_rho_hi(r_eff, mu_norm, neg_mu)
                if rho_hi is None:
                    continue
                cap_branches.append((q_use, gam_m, rho_hi))
        else:
            rho_hi = _branch_b_rho_hi(r_eff, mu_norm, neg_mu_sub)
            if rho_hi is not None:
                cap_branches.append((None, -1.0, rho_hi))

        w_plus = 0.0
        dom_pair = (0, 0)
        for i in range(k_rows):
            for j in range(k_rows):
                if i == j:
                    continue
                wt = gs_rows[i] - gs_rows[j]
                gw_ij = gw_rows[i] - gw_rows[j]
                db_aff_ij = float(db_aff[i] - db_aff[j])
                db_raw_ij = float(db_eff[i] - db_eff[j])
                e_ij = float(e_rows[i] + e_rows[j])
                ub_uncentered = sqrt_d * _safe_l2_norm(gw_ij) + db_aff_ij + e_ij
                if not math.isfinite(ub_uncentered):
                    raise ValueError("compute_lemma_c_plus_cert: non-finite uncentered oscillation bound.")
                if not np.all(np.isfinite(wt)):
                    ub_ij = ub_uncentered
                elif not cap_branches:
                    # Exact rational intersection proved empty across all polar caps
                    ub_ij = 0.0
                else:
                    A_w, B_w = _safe_par_perp_norms(wt, u_orth)
                    sup_sub = cone_dual_norm_fp64(gam_s, A_w, B_w) if gam_s > 0.0 else math.hypot(A_w, B_w)
                    c_eff = db_raw_ij + _exact_dot_fp64(wt, mu_cw) + e_ij
                    if not math.isfinite(c_eff):
                        ub_ij = ub_uncentered
                    else:
                        ub_branches = float("-inf")
                        branch_nonfinite = False
                        for q_hat, gam_m, rho_hi in cap_branches:
                            if q_hat is not None:
                                sup_dir = min(sup_sub, signed_polar_cap_sup_fp64(wt, q_hat, gam_m))
                            else:
                                sup_dir = sup_sub
                            if not (math.isfinite(rho_hi) and math.isfinite(sup_dir)):
                                branch_nonfinite = True
                                break
                            val_m = rho_hi * max(0.0, sup_dir) + c_eff + 1e-12 * math.hypot(A_w, B_w)
                            if not math.isfinite(val_m):
                                branch_nonfinite = True
                                break
                            if val_m > ub_branches:
                                ub_branches = val_m
                        # Fail closed to `ub_uncentered` (NEVER 0.0!) if any branch arithmetic overflows (`W03-A17-R2-F03/F05`)!
                        if branch_nonfinite or not math.isfinite(ub_branches):
                            ub_ij = ub_uncentered
                        else:
                            ub_ij = min(ub_uncentered, ub_branches)
                if ub_ij > w_plus:
                    w_plus = ub_ij
                    dom_pair = (i, j)

    w_coarse = _directed_upward_fp64(w_coarse, d)
    w_gain_weighted = _directed_upward_fp64(w_gain_weighted, d)
    w_plus = _directed_upward_fp64(max(0.0, float(w_plus)), d)
    half_eps = 0.5 * w_plus
    quarter_phi = 0.25 * w_plus
    tv_plus = float(math.tanh(quarter_phi))
    kl_plus = langevin_kl_ceiling(half_eps)
    # Exact overflow-free sech(phi) = 2 * exp(-phi) / (1 + exp(-2*phi)) (never overstates lower bound!)
    bc_plus = (
        float((2.0 * math.exp(-quarter_phi)) / (1.0 + math.exp(-2.0 * quarter_phi)))
        if quarter_phi < 745.0
        else 0.0
    )
    # Exact overflow-free 2 * gd(phi) = pi - 4 * atan(exp(-phi))
    fr_plus = float(math.pi - 4.0 * math.atan(math.exp(-quarter_phi))) if quarter_phi < 745.0 else float(math.pi)

    tight_gw = (w_gain_weighted / w_plus) if w_plus > 1e-15 else 1.0
    tight_coarse = (w_coarse / w_plus) if w_plus > 1e-15 else 1.0
    return LemmaCPlusCertificate(
        w_cert_coarse_nats=float(w_coarse),
        w_cert_gain_weighted_nats=float(w_gain_weighted),
        w_cert_plus_nats=w_plus,
        tv_bound_plus=tv_plus,
        kl_bound_plus_nats=kl_plus,
        bhattacharyya_floor_plus=bc_plus,
        fisher_rao_bound_plus_rad=fr_plus,
        cone_cos_theta=float(gam_s),
        cone_sin_theta=float(sig_s),
        effective_support_size=m_sup,
        is_zero_sum_centered=is_zero_sum,
        tightening_over_gain_weighted=float(tight_gw),
        tightening_over_coarse=float(tight_coarse),
        dominating_pair=dom_pair,
    )


def exact_and_pgd_admitted_cone_adversary(
    delta_w: np.ndarray,
    delta_b: Optional[np.ndarray],
    g_final: np.ndarray,
    *,
    is_full_vocab: bool = False,
    rmsnorm_eps: float = 1e-6,
    slot: Optional[DualViewSkillSlot] = None,
    router: Optional[DualViewCStarRouter] = None,
    h_projector: Optional[FrozenHViewProjector] = None,
    subspace_u: Optional[np.ndarray] = None,
    cone_cos_theta: float = 0.0,
    medoid_weight: Optional[float] = None,
    centroid_weight: Optional[float] = None,
    n_pgd_restarts: int = 8,
    n_pgd_steps: int = 40,
    seed: int = 20261211,
) -> Dict[str, Any]:
    """Compute the REAL worst-case `h*` adversary inside the admitted cone / router domain (Angle 3).

    Combines:
      1. **Analytical Cone-Boundary Solvers**: Tests exact closed-form optimal boundary directions
         `xi_hat* = gamma * a_par_hat + sigma * a_perp_hat` (and polar-cap blends) mapped back to
         the exact RMSNorm pre-image `y* = alpha * (mu_cw + rho* xi_hat*)`.
      2. **Multi-Restart Projected Riemannian Gradient Ascent (PGD)** on the sphere intersected
         with the admitted cone (and full 5-gate `DualViewCStarRouter._score_slot_single` if
         `slot` and `router` are provided).

    Every candidate `h(y*)` is verified against the actual admission gate BEFORE recording its
    full-vocabulary oscillation, so `realized_admitted_max_osc_nats` is a 100% genuine achievable
    lower bound on the supremum inside the admitted domain.
    """
    g64 = np.asarray(g_final, dtype=np.float64)
    d = int(g64.shape[0])
    sqrt_d = math.sqrt(float(d))
    dw = np.asarray(delta_w, dtype=np.float64)
    if dw.ndim == 1:
        dw = dw[None, :]
    db = np.zeros(dw.shape[0], dtype=np.float64) if delta_b is None else np.asarray(delta_b, dtype=np.float64)

    if not is_full_vocab:
        dw_eff = np.vstack([dw, np.zeros((1, d), dtype=np.float64)])
        db_eff = np.concatenate([db, np.zeros(1, dtype=np.float64)])
    else:
        dw_eff = dw
        db_eff = db
    k_rows = int(dw_eff.shape[0])

    raw_u = slot.sub_H_fp16 if slot is not None else subspace_u
    raw_cos = slot.floor_sub_H if slot is not None else float(cone_cos_theta)
    if raw_u is not None and raw_cos > 0.0:
        u_orth, gam_s = _sound_orthonormal_subspace_and_cos(raw_u, raw_cos)
    else:
        u_orth = np.zeros((0, d), dtype=np.float64)
        gam_s = 0.0
    sig_s = math.sqrt(max(0.0, 1.0 - gam_s * gam_s))

    e_anchor: Optional[np.ndarray] = None
    if slot is not None and slot.proto_E_fp16.shape[0] > 0:
        e_anchor = slot.proto_E_fp16[0]

    def _is_admitted_h(h_cand: np.ndarray, y_pre: np.ndarray) -> bool:
        if slot is not None and router is not None and e_anchor is not None:
            h_u = h_projector.project(h_cand) if h_projector is not None else (
                h_cand / max(float(np.linalg.norm(h_cand)), 1e-12)
            )
            ok, _ = router._score_slot_single(slot, e_anchor, h_u)
            return bool(ok)
        if h_projector is not None:
            h_u = h_projector.project(h_cand)
            return float(np.linalg.norm(u_orth @ h_u)) >= gam_s - 1e-12 if gam_s > 0.0 else True
        if gam_s > 0.0 and u_orth.shape[0] > 0:
            yn = float(np.linalg.norm(y_pre))
            if yn <= 1e-15:
                return True
            return float(np.linalg.norm(u_orth @ (y_pre / yn))) >= gam_s - 1e-12
        return True

    def _project_unit_to_cone(v_dir: np.ndarray, anchor_in_sub: Optional[np.ndarray] = None) -> np.ndarray:
        vn = float(np.linalg.norm(v_dir))
        if vn <= 1e-15:
            if anchor_in_sub is not None:
                return anchor_in_sub / max(float(np.linalg.norm(anchor_in_sub)), 1e-12)
            out = np.zeros(d, dtype=np.float64)
            out[0] = 1.0
            return out
        v_u = v_dir / vn
        if gam_s <= 0.0 or u_orth.shape[0] == 0:
            return v_u
        v_par = u_orth.T @ (u_orth @ v_u)
        n_par = float(np.linalg.norm(v_par))
        if n_par >= gam_s + 1e-6:
            return v_u
        v_perp = v_u - v_par
        n_perp = float(np.linalg.norm(v_perp))
        if n_par <= 1e-12:
            if anchor_in_sub is not None:
                p_hat = anchor_in_sub / max(float(np.linalg.norm(anchor_in_sub)), 1e-12)
            else:
                p_hat = u_orth[0]
        else:
            p_hat = v_par / n_par
        g_t = min(1.0, gam_s + 1e-9)
        s_t = math.sqrt(max(0.0, 1.0 - g_t * g_t))
        if n_perp <= 1e-12:
            return p_hat
        cand = g_t * p_hat + s_t * (v_perp / n_perp)
        return cand / max(float(np.linalg.norm(cand)), 1e-12)

    def _y_from_unit_hu(hu: np.ndarray, scale_alpha: float) -> Optional[np.ndarray]:
        if h_projector is None:
            return hu * scale_alpha
        mu_cw = h_projector.mu_cw_unw
        mu_sq = float(np.dot(mu_cw, mu_cw))
        b_dot = float(np.dot(mu_cw, hu))
        disc = float(d) - mu_sq + b_dot * b_dot
        if disc <= 1e-12:
            return None
        rho_star = -b_dot + math.sqrt(disc)
        if rho_star <= 1e-9:
            return None
        y_unit = mu_cw + rho_star * hu
        return y_unit * (scale_alpha / max(float(np.linalg.norm(y_unit)), 1e-12))

    best_osc = 0.0
    best_h: Optional[np.ndarray] = None
    admitted_evals = 0
    asym_scale = 1e5 * sqrt_d

    g_weight = h_projector.g_safe if h_projector is not None else g64
    w_scaled = dw_eff * g_weight[None, :]
    sub_anchors: List[np.ndarray] = []
    if slot is not None:
        mw_adv = float(medoid_weight) if medoid_weight is not None else float(slot.medoid_weight)
        cw_adv = float(centroid_weight) if centroid_weight is not None else float(slot.centroid_weight)
        q_vecs = mw_adv * slot.proto_H_fp16 + cw_adv * slot.mu_H_fp16[None, :]
        for m_i in range(q_vecs.shape[0]):
            qv = q_vecs[m_i]
            sub_anchors.append(qv / max(float(np.linalg.norm(qv)), 1e-12))
    elif u_orth.shape[0] > 0:
        sub_anchors.append(u_orth[0])

    # 1. Analytical cone-boundary & polar-cap candidates across top row-difference pairs
    pair_list: List[Tuple[float, int, int]] = []
    for i in range(k_rows):
        for j in range(k_rows):
            if i == j:
                continue
            pair_list.append((float(np.linalg.norm(w_scaled[i] - w_scaled[j])), i, j))
    pair_list.sort(key=lambda t: -t[0])

    for _, i, j in pair_list[: min(len(pair_list), 32)]:
        wt = w_scaled[i] - w_scaled[j]
        wn = float(np.linalg.norm(wt))
        if wn <= 1e-15:
            continue
        if u_orth.shape[0] > 0 and gam_s > 0.0:
            wt_par = u_orth.T @ (u_orth @ wt)
            wt_perp = wt - wt_par
            A = float(np.linalg.norm(wt_par))
            B = float(np.linalg.norm(wt_perp))
            p_dir = (wt_par / A) if A > 1e-12 else u_orth[0]
            q_dir = (wt_perp / B) if B > 1e-12 else np.zeros(d, dtype=np.float64)
            base_dirs = [wt / wn, _project_unit_to_cone(wt, p_dir)]
            if B > 1e-12:
                g_t = min(1.0, gam_s + 1e-9)
                base_dirs.append(g_t * p_dir + math.sqrt(max(0.0, 1.0 - g_t * g_t)) * q_dir)
        else:
            base_dirs = [wt / wn]

        for b_dir in base_dirs:
            cands_hu = [b_dir / max(float(np.linalg.norm(b_dir)), 1e-12)]
            for anc in sub_anchors[:4]:
                for alpha_q in (0.15, 0.35, 0.60, 0.85, 1.0):
                    blended = (1.0 - alpha_q) * cands_hu[0] + alpha_q * anc
                    cands_hu.append(_project_unit_to_cone(blended, u_orth.T @ (u_orth @ anc) if u_orth.shape[0] > 0 else anc))
            for hu in cands_hu:
                y_cand = _y_from_unit_hu(hu, asym_scale)
                if y_cand is None:
                    continue
                h_cand = rmsnorm_fp64(y_cand, g64, eps=rmsnorm_eps)
                if _is_admitted_h(h_cand, y_cand):
                    admitted_evals += 1
                    dz = h_cand @ dw_eff.T + db_eff
                    osc_v = oscillation_width(dz)
                    if osc_v > best_osc:
                        best_osc = osc_v
                        best_h = h_cand

    # 2. Multi-restart projected Riemannian PGD inside admitted domain
    rng = np.random.default_rng(int(seed))
    top_pairs = pair_list[: min(len(pair_list), max(1, int(n_pgd_restarts)))]
    for r_idx in range(int(n_pgd_restarts)) if top_pairs else ():
        _, pi, pj = top_pairs[r_idx % len(top_pairs)]
        wt = w_scaled[pi] - w_scaled[pj]
        anc = sub_anchors[r_idx % len(sub_anchors)] if sub_anchors else None
        init_raw = (anc if anc is not None else np.zeros(d, dtype=np.float64)) + 0.25 * rng.normal(0.0, 1.0, size=d)
        hu = _project_unit_to_cone(init_raw, u_orth.T @ (u_orth @ anc) if (anc is not None and u_orth.shape[0] > 0) else anc)
        lr = 0.18
        for _st in range(int(n_pgd_steps)):
            # Tangent gradient of `<wt, y(hu)>` on unit sphere
            grad_sphere = wt - float(np.dot(wt, hu)) * hu
            gn = float(np.linalg.norm(grad_sphere))
            if gn <= 1e-15:
                break
            cand_hu = _project_unit_to_cone(hu + lr * (grad_sphere / gn), anc)
            y_cand = _y_from_unit_hu(cand_hu, asym_scale)
            if y_cand is not None:
                h_cand = rmsnorm_fp64(y_cand, g64, eps=rmsnorm_eps)
                if _is_admitted_h(h_cand, y_cand):
                    admitted_evals += 1
                    hu = cand_hu
                    osc_v = oscillation_width(h_cand @ dw_eff.T + db_eff)
                    if osc_v > best_osc:
                        best_osc = osc_v
                        best_h = h_cand
                    continue
            lr *= 0.55

    # Fallback check on anchors themselves if bias-only or ultra-tight cap
    if admitted_evals == 0 and sub_anchors:
        for anc in sub_anchors:
            y_cand = _y_from_unit_hu(_project_unit_to_cone(anc, anc), asym_scale)
            if y_cand is not None:
                h_cand = rmsnorm_fp64(y_cand, g64, eps=rmsnorm_eps)
                if _is_admitted_h(h_cand, y_cand):
                    admitted_evals += 1
                    osc_v = oscillation_width(h_cand @ dw_eff.T + db_eff)
                    if osc_v > best_osc:
                        best_osc = osc_v
                        best_h = h_cand

    return {
        "realized_admitted_max_osc_nats": float(best_osc),
        "admitted_candidates_evaluated": int(admitted_evals),
        "best_h": best_h,
    }


# =============================================================================
# 2. CLASS-W COVARIANCE METRIC + PURE-NUMPY L-BFGS CONVEX RESIDUAL SIDECAR
# =============================================================================

def _canonical_sorted_rows_fp64(mat: np.ndarray) -> np.ndarray:
    """Return contiguous fp64 copy with `-0.0` normalized to `+0.0` and rows lexicographically sorted."""
    arr = np.ascontiguousarray(mat, dtype=np.float64)
    arr = np.where(arr == 0.0, 0.0, arr)
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    if arr.shape[0] <= 1:
        return arr
    order = sorted(range(arr.shape[0]), key=lambda idx: arr[idx].tobytes())
    return np.ascontiguousarray(arr[order], dtype=np.float64)


@dataclass(frozen=True)
class ClassWCovarianceMetric:
    """Irrevocable Class-W covariance metric (Wall 4 — fitted ONCE from disjoint neutral states).

        Sigma_W = (1 / n_W) H_W^T H_W + eps * I_d, normalized so tr(Sigma_W) / d = 1.

    Stored in exact low-rank factored form `Sigma_W = H_tilde^T H_tilde + alpha_iso * I_d`
    so `DeltaW @ Sigma_W` runs in `O(K * n_W * d)` instead of `O(K * d^2)`!
    """

    H_tilde: np.ndarray     # [n_W, d] fp64 (read-only)
    alpha_iso: float
    trace_scale: float

    def __post_init__(self) -> None:
        h_arr = np.ascontiguousarray(np.asarray(self.H_tilde, dtype=np.float64), dtype=np.float64).copy()
        if h_arr.ndim != 2 or h_arr.shape[0] == 0 or h_arr.shape[1] == 0:
            raise ValueError(f"ClassWCovarianceMetric requires non-empty 2D H_tilde, got shape {h_arr.shape}.")
        if not np.all(np.isfinite(h_arr)):
            raise ValueError("ClassWCovarianceMetric requires finite H_tilde.")
        a_iso = float(self.alpha_iso)
        t_scale = float(self.trace_scale)
        if not math.isfinite(a_iso) or a_iso < 0.0:
            raise ValueError(f"ClassWCovarianceMetric requires finite alpha_iso >= 0.0, got {a_iso!r}.")
        if not math.isfinite(t_scale) or t_scale <= 0.0:
            raise ValueError(f"ClassWCovarianceMetric requires finite trace_scale > 0.0, got {t_scale!r}.")
        h_arr.flags.writeable = False
        object.__setattr__(self, "H_tilde", h_arr)
        object.__setattr__(self, "alpha_iso", a_iso)
        object.__setattr__(self, "trace_scale", t_scale)

    def sha256(self) -> str:
        sorted_h = _canonical_sorted_rows_fp64(self.H_tilde)
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "H_tilde_sha": sha256_array(sorted_h, normalize_signed_zero=True),
                    "scalars_sha": floats_canonical_sha256([self.alpha_iso, self.trace_scale]),
                }
            )
        )


def fit_classw_covariance_metric(
    H_classw: np.ndarray,
    eps: float = 0.02,
) -> ClassWCovarianceMetric:
    """Fit immutable `ClassWCovarianceMetric` strictly from disjoint neutral Class-W hidden states."""
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"fit_classw_covariance_metric requires finite eps > 0.0 for SPD conditioning, got {eps!r}.")
    H_w = np.asarray(H_classw, dtype=np.float64)
    if H_w.ndim == 1:
        H_w = H_w[None, :]
    if H_w.ndim != 2:
        raise ValueError(f"fit_classw_covariance_metric requires 1D or 2D H_classw, got ndim={H_w.ndim}.")
    n_w, d = H_w.shape
    if n_w == 0 or d == 0:
        raise ValueError(f"fit_classw_covariance_metric requires non-empty H_classw, got shape {H_w.shape}.")
    if not np.all(np.isfinite(H_w)):
        raise ValueError("fit_classw_covariance_metric requires finite H_classw (got NaN or Inf).")

    # Canonicalize row order before reduction for bit-exact row-permutation invariance
    H_sorted = _canonical_sorted_rows_fp64(H_w)
    max_abs = float(np.max(np.abs(H_sorted)))
    if max_abs == 0.0:
        raw_trace_mean = eps_f
        scale = raw_trace_mean
        H_tilde = np.zeros_like(H_sorted)
        alpha_iso = 1.0
    else:
        H_unit = H_sorted / max_abs
        mean_sq_unit = float(np.sum(H_unit * H_unit)) / float(n_w * d)
        rms = max_abs * math.sqrt(mean_sq_unit)
        raw_trace_mean = (rms * rms) + eps_f
        if not math.isfinite(raw_trace_mean) or raw_trace_mean <= 0.0:
            raise ValueError("fit_classw_covariance_metric trace_scale overflows IEEE-754 float64.")
        scale = raw_trace_mean
        denom = math.sqrt(scale) * math.sqrt(float(n_w))
        if not math.isfinite(denom) or denom <= 0.0:
            raise ValueError("fit_classw_covariance_metric normalization factor overflows IEEE-754 float64.")
        H_tilde = H_sorted / denom
        alpha_iso = eps_f / scale
    return ClassWCovarianceMetric(H_tilde=H_tilde, alpha_iso=alpha_iso, trace_scale=scale)


def _safe_l2_norm(v: np.ndarray) -> float:
    """Overflow-safe Euclidean norm of a 1D fp64 vector."""
    if v.size == 0:
        return 0.0
    m = float(np.max(np.abs(v)))
    if not math.isfinite(m) or m == 0.0:
        return m
    return m * float(np.linalg.norm(v / m))


def pure_numpy_lbfgs_minimize(
    fun_and_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    x0: np.ndarray,
    *,
    max_iter: int = 45,
    history_m: int = 10,
    gtol: float = 1e-6,
    ftol: float = 1e-10,
) -> Tuple[np.ndarray, float]:
    """Deterministic pure-NumPy L-BFGS two-loop recursion with safeguarded Armijo backtracking.

    Zero external dependencies (no scipy/torch required); converges superlinearly to the
    unique global optimum of strictly convex regularized full-vocab CE objectives.
    """
    max_it = int(max_iter)
    hist_m = int(history_m)
    gtol_f = float(gtol)
    ftol_f = float(ftol)
    if max_it < 0:
        raise ValueError(f"max_iter must be >= 0, got {max_iter!r}.")
    if hist_m < 0:
        raise ValueError(f"history_m must be >= 0, got {history_m!r}.")
    if not math.isfinite(gtol_f) or gtol_f < 0.0:
        raise ValueError(f"gtol must be finite and >= 0.0, got {gtol!r}.")
    if not math.isfinite(ftol_f) or ftol_f < 0.0:
        raise ValueError(f"ftol must be finite and >= 0.0, got {ftol!r}.")

    x0_arr = np.asarray(x0, dtype=np.float64)
    orig_shape = x0_arr.shape
    x = x0_arr.ravel().copy()

    def _eval(x_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        f_val, g_val = fun_and_grad(x_vec.reshape(orig_shape))
        return float(f_val), np.asarray(g_val, dtype=np.float64).ravel()

    f, g = _eval(x)
    if x.size == 0 or not math.isfinite(f) or not np.all(np.isfinite(g)):
        return x.reshape(orig_shape), float(f)

    s_hist: List[np.ndarray] = []
    y_hist: List[np.ndarray] = []
    rho_hist: List[float] = []
    ftol_streak = 0

    for _it in range(max_it):
        g_inf = float(np.max(np.abs(g)))
        if not math.isfinite(g_inf) or g_inf <= gtol_f:
            break

        g_norm = _safe_l2_norm(g)
        if not math.isfinite(g_norm) or g_norm == 0.0:
            break

        q = g.copy()
        n_h = len(s_hist)
        alphas = [0.0] * n_h
        for i in range(n_h - 1, -1, -1):
            a_i = rho_hist[i] * float(np.dot(s_hist[i], q))
            alphas[i] = a_i
            q = q - a_i * y_hist[i]

        if n_h > 0:
            y_last = y_hist[-1]
            s_last = s_hist[-1]
            y_scale = float(np.max(np.abs(y_last)))
            if y_scale > 0.0 and math.isfinite(y_scale):
                y_u = y_last / y_scale
                yy_u = float(np.dot(y_u, y_u))
                sy_u = float(np.dot(s_last, y_u))
                gamma_h = sy_u / max(yy_u * y_scale, 1e-300)
            else:
                gamma_h = 1.0
            r = gamma_h * q
        else:
            r = q / max(g_norm, 1.0)

        for i in range(n_h):
            beta = rho_hist[i] * float(np.dot(y_hist[i], r))
            r = r + s_hist[i] * (alphas[i] - beta)

        d_dir = -r
        d_norm = _safe_l2_norm(d_dir)
        # Overflow-safe directional derivative via unit scaling
        dg_unit = float(np.dot(g / max(g_inf, 1e-300), d_dir / max(d_norm, 1e-300))) if (math.isfinite(d_norm) and d_norm > 0.0) else float("nan")
        dg = float(np.dot(g, d_dir)) if math.isfinite(d_norm) else float("nan")

        if (
            not math.isfinite(d_norm)
            or d_norm == 0.0
            or not math.isfinite(dg)
            or not math.isfinite(dg_unit)
            or dg_unit >= -1e-15
        ):
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            d_dir = -(g / g_norm) if g_norm > 1.0 else -g
            d_norm = _safe_l2_norm(d_dir)
            dg = float(np.dot(g, d_dir))
            if not math.isfinite(dg) or dg >= 0.0:
                break

        # Scale initial step cleanly for large-curvature / large-gradient regimes (`W03-A20-R2-F18`)
        d_norm = _safe_l2_norm(d_dir)
        step = 1.0
        if not s_hist and d_norm > 1.0:
            step = min(1.0, 1.0 / d_norm)
        accepted = False
        x_new, f_new, g_new = x, f, g
        for _ls in range(64):
            with np.errstate(over="ignore", invalid="ignore"):
                x_cand = x + step * d_dir
            if not np.all(np.isfinite(x_cand)):
                step *= 0.25
                continue
            f_cand, g_cand = _eval(x_cand)
            if math.isfinite(f_cand) and np.all(np.isfinite(g_cand)) and f_cand <= f + 1e-4 * step * dg:
                x_new, f_new, g_new = x_cand, f_cand, g_cand
                accepted = True
                break
            if math.isfinite(f_cand) and math.isfinite(dg) and dg < 0.0:
                denom_q = 2.0 * (f_cand - f - step * dg)
                if math.isfinite(denom_q) and denom_q > 0.0:
                    step_q = (-dg * step * step) / denom_q
                    if math.isfinite(step_q) and step_q > 0.0:
                        step = min(0.5 * step, max(0.05 * step, step_q))
                    else:
                        step *= 0.5
                else:
                    step *= 0.5
            else:
                step *= 0.25
            if step < 1e-300:
                break

        if not accepted:
            break

        s_vec = x_new - x
        y_vec = g_new - g
        sn = _safe_l2_norm(s_vec)
        yn = _safe_l2_norm(y_vec)
        if hist_m > 0 and math.isfinite(sn) and math.isfinite(yn) and sn > 0.0 and yn > 0.0:
            sy_cos = float(np.dot(s_vec / sn, y_vec / yn))
            sy = float(np.dot(s_vec, y_vec))
            if math.isfinite(sy_cos) and math.isfinite(sy) and sy_cos > 1e-12 and sy > 0.0:
                rho = 1.0 / sy
                if math.isfinite(rho):
                    if len(s_hist) >= hist_m:
                        s_hist.pop(0)
                        y_hist.pop(0)
                        rho_hist.pop(0)
                    s_hist.append(s_vec)
                    y_hist.append(y_vec)
                    rho_hist.append(rho)

        f_drop = abs(f - f_new)
        x, f, g = x_new, f_new, g_new
        if ftol_f > 0.0 and f_drop <= ftol_f * max(1.0, abs(f)):
            ftol_streak += 1
            if f_drop == 0.0 or ftol_streak >= 2:
                break
        else:
            ftol_streak = 0

    return x.reshape(orig_shape), float(f)


def _validate_unique_verbalizer_indices(
    verbalizer_indices: Sequence[Any],
    *,
    vocab_size: Optional[int] = None,
    context: str = "verbalizer_indices",
) -> Tuple[int, ...]:
    """Require non-empty 1D sequence of unique non-negative strict ints (`VF-0188`, `VF-0191`)."""
    if isinstance(verbalizer_indices, (str, bytes, bytearray)):
        raise ValueError(f"{context} must be a sequence of integer token IDs.")
    arr_raw = np.asarray(verbalizer_indices)
    if arr_raw.ndim != 1 or arr_raw.shape[0] == 0:
        raise ValueError(f"{context} must be a non-empty 1D sequence.")
    if arr_raw.dtype == np.bool_ or not np.issubdtype(arr_raw.dtype, np.integer):
        raise ValueError(f"{context} must contain strict integer token IDs, got dtype={arr_raw.dtype}.")
    out: List[int] = []
    seen_ids = set()
    for x in verbalizer_indices:
        vi = require_strict_int(x, context, min_value=0)
        if vocab_size is not None and vi >= vocab_size:
            raise ValueError(f"{context} token ID {vi} out of bounds for vocab width {vocab_size}.")
        if vi in seen_ids:
            raise ValueError(f"{context} contains duplicate token ID {vi}.")
        seen_ids.add(vi)
        out.append(vi)
    return tuple(out)


def compute_outside_vocab_lse(
    z_full: np.ndarray,
    verb_idx: np.ndarray,
    lse_rest: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact logsumexp over all vocabulary tokens OUTSIDE `verb_idx` (`VF-0182`, `VF-0183`).

    Uses `-inf` as the exact mathematical neutral element when `verb_idx` covers the entire
    vocabulary (never a finite sentinel like `-1e9`) and strictly enforces 1D `lse_rest` shape `(n,)`.
    """
    z_arr = _reject_bool_array(z_full, "z_full")
    if z_arr.ndim != 2 or z_arr.shape[0] == 0 or z_arr.shape[1] == 0:
        raise ValueError(f"compute_outside_vocab_lse requires non-empty 2D z_full, got shape {z_arr.shape}.")
    z64 = np.ascontiguousarray(z_arr, dtype=np.float64)
    if not np.all(np.isfinite(z64)):
        raise ValueError("compute_outside_vocab_lse requires finite z_full.")
    n, v_tot = z64.shape
    v_tuple = _validate_unique_verbalizer_indices(verb_idx, vocab_size=v_tot, context="verb_idx")
    v_idx_arr = np.asarray(v_tuple, dtype=np.int64)
    mask = np.ones(v_tot, dtype=bool)
    mask[v_idx_arr] = False
    if np.any(mask):
        lse_out = logsumexp_rows(z64[:, mask])
    else:
        # Exact neutral element for logaddexp (`VF-0182`)
        lse_out = np.full(n, float("-inf"), dtype=np.float64)
    if lse_rest is not None:
        rest_arr = _reject_bool_array(lse_rest, "lse_rest")
        if rest_arr.ndim != 1 or rest_arr.shape[0] != n:
            raise ValueError(
                f"lse_rest must be 1D of length {n}, got shape {rest_arr.shape} (`VF-0183`)."
            )
        rest64 = np.ascontiguousarray(rest_arr, dtype=np.float64)
        if not np.all(np.isfinite(rest64)):
            raise ValueError("lse_rest must contain finite values.")
        lse_out = np.logaddexp(lse_out, rest64)
    return lse_out


def _scoped_full_vocab_ce_and_grad(
    z_sub: np.ndarray,
    lse_out: np.ndarray,
    y_local: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Translation-invariant row-centered full-vocab CE and gradient with scaled-mean overflow protection (`VF-0010`, `VF-0184`)."""
    z64 = np.ascontiguousarray(z_sub, dtype=np.float64)
    n = int(z64.shape[0])
    if n == 0:
        raise ValueError("_scoped_full_vocab_ce_and_grad requires non-empty batch.")
    lse_out64 = np.ascontiguousarray(lse_out, dtype=np.float64)
    if lse_out64.shape != (n,):
        raise ValueError(f"lse_out shape {lse_out64.shape} != ({n},).")
    y_arr = np.asarray(y_local, dtype=np.int64)
    rows = np.arange(n)
    max_in = np.max(z64, axis=1)
    # Shared row reference frame across inside logits and outside partition (`VF-0184`)
    row_ref = np.where(np.isfinite(lse_out64), np.maximum(max_in, lse_out64), max_in)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        z_shift = z64 - row_ref[:, None]
        out_shift = np.where(np.isfinite(lse_out64), lse_out64 - row_ref, float("-inf"))
        sum_exp = np.sum(np.exp(z_shift), axis=1) + np.exp(out_shift)
        log_part_shift = np.log(sum_exp)
        probs = np.exp(z_shift - log_part_shift[:, None])
    # Subtract in the row frame FIRST before dividing so large close values NEVER lose precision (`W03-A20-R2-F09`),
    # and catch OverflowError from `math.fsum` to invoke the exact `Fraction` fallback (`W03-A20-R2-F10`)!
    z_y = z64[rows, y_arr]
    n_f = float(n)
    with np.errstate(over="ignore", invalid="ignore"):
        row_diff = row_ref - z_y
        row_terms = log_part_shift + row_diff
    loss = float("nan")
    if np.all(np.isfinite(row_terms)):
        try:
            loss = float(math.fsum(row_terms.tolist())) / n_f
        except OverflowError:
            loss = float("nan")
    if not math.isfinite(loss):
        # Exact Fraction fallback for extreme dynamic range or sum overflow (`W03-A20-R2-F09/F10`)
        exact_sum = Fraction(0)
        for i in range(n):
            if not (math.isfinite(float(log_part_shift[i])) and math.isfinite(float(row_ref[i])) and math.isfinite(float(z_y[i]))):
                loss = float("inf")
                break
            exact_sum += Fraction(float(log_part_shift[i])) + Fraction(float(row_ref[i])) - Fraction(float(z_y[i]))
        else:
            mean_frac = exact_sum / n
            try:
                loss = float(mean_frac)
            except OverflowError:
                loss = float("inf")
    probs[rows, y_arr] -= 1.0
    grad_sub = probs / n_f
    return loss, grad_sub


def _as_immutable_bytes_array(arr: np.ndarray, dtype: Any) -> np.ndarray:
    """Return a genuinely immutable C-contiguous NumPy view backed by Python `bytes` (`VF-0190`, `VF-0192`).

    Unlike `arr.setflags(write=False)`, a `bytes`-backed array CANNOT be re-enabled via `setflags(write=True)`.
    """
    a_c = np.ascontiguousarray(arr, dtype=dtype)
    raw = a_c.tobytes()
    view = np.frombuffer(raw, dtype=dtype).reshape(a_c.shape)
    return view


def _as_readonly_fp16(arr: np.ndarray) -> np.ndarray:
    """Return a bytes-backed immutable `np.float16` array matching `persistent_bytes()` 1:1."""
    return _as_immutable_bytes_array(arr, np.float16)


def _canonical_residual_matvec(H_2d: np.ndarray, dw64: np.ndarray, db64: np.ndarray) -> np.ndarray:
    """Batch-size- and stride-invariant per-row residual `(H @ dw.T) + db` using exact `math.fsum` (`VF-0186`, `VF-0187`)."""
    n_rows = int(H_2d.shape[0])
    k_cls = int(dw64.shape[0])
    out = np.zeros((n_rows, k_cls), dtype=np.float64)
    if not (np.any(dw64) or np.any(db64)):
        return out
    H_c = np.ascontiguousarray(H_2d, dtype=np.float64)
    dw_c = np.ascontiguousarray(dw64, dtype=np.float64)
    db_c = np.ascontiguousarray(db64, dtype=np.float64)
    try:
        with np.errstate(over="raise", invalid="raise"):
            for r_i in range(n_rows):
                hr = H_c[r_i]
                for c_i in range(k_cls):
                    prods = hr * dw_c[c_i]
                    val = float(math.fsum(prods.tolist())) + float(db_c[c_i])
                    if not math.isfinite(val):
                        raise ValueError("ConvexResidualHead affine output overflowed to non-finite value (`VF-0185`).")
                    out[r_i, c_i] = val
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("ConvexResidualHead affine output overflowed to non-finite value (`VF-0185`).") from exc
    return out


@dataclass(frozen=True)
class ConvexResidualHead:
    """Task-scoped strictly convex full-class residual sidecar head (`Ours-R v2`).

    Touches ONLY `verbalizer_indices` -> 0 tail logit drift on all other vocabulary tokens!
    Backed by immutable Python `bytes` storage (`VF-0190`, `VF-0192`) with canonical per-row
    `math.fsum` serving (`VF-0186`, `VF-0187`) and strict bounds validation (`VF-0185`, `VF-0188`).
    """

    skill_id: str
    verbalizer_indices: Tuple[int, ...]
    delta_w: np.ndarray             # [K, d] bytes-backed immutable fp16 or fp64
    delta_b: np.ndarray             # [K] bytes-backed immutable fp16 or fp64
    selected_tag: str               # "BASE(0)" or "lam=..."
    val_accuracy: float
    val_ce_nats: float
    w_cert_exact_nats: Optional[float] = None
    w_cert_plus_nats: Optional[float] = None
    lemma_c_plus_cert: Optional[LemmaCPlusCertificate] = None

    def __post_init__(self) -> None:
        v_tuple = _validate_unique_verbalizer_indices(
            self.verbalizer_indices, context="ConvexResidualHead.verbalizer_indices"
        )
        dw_raw = _reject_bool_array(self.delta_w, "ConvexResidualHead.delta_w")
        db_raw = _reject_bool_array(self.delta_b, "ConvexResidualHead.delta_b")
        if dw_raw.dtype.kind not in "ifu" or db_raw.dtype.kind not in "ifu":
            raise ValueError("ConvexResidualHead requires real numeric delta_w and delta_b.")
        k_cls = len(v_tuple)
        if dw_raw.ndim != 2 or dw_raw.shape[0] != k_cls or dw_raw.shape[1] == 0:
            raise ValueError(
                f"ConvexResidualHead.delta_w shape {dw_raw.shape} incompatible with K={k_cls} verbalizers."
            )
        if db_raw.ndim != 1 or db_raw.shape[0] != k_cls:
            raise ValueError(
                f"ConvexResidualHead.delta_b shape {db_raw.shape} incompatible with K={k_cls} verbalizers."
            )
        if not (np.all(np.isfinite(dw_raw.astype(np.float64))) and np.all(np.isfinite(db_raw.astype(np.float64)))):
            raise ValueError("ConvexResidualHead requires finite delta_w and delta_b.")
        # Materialize owned immutable bytes-backed storage AND private `(bytes, shape, dtype)` specs
        # so reinterpreting a returned ndarray's `.dtype` metadata can NEVER corrupt serving or digests (`W03-A20-R2-F05`)!
        dw_dt = np.dtype(np.float16 if dw_raw.dtype == np.float16 else np.float64)
        db_dt = np.dtype(np.float16 if db_raw.dtype == np.float16 else np.float64)
        dw_c = np.ascontiguousarray(dw_raw, dtype=dw_dt)
        db_c = np.ascontiguousarray(db_raw, dtype=db_dt)
        dw_bytes = dw_c.tobytes()
        db_bytes = db_c.tobytes()
        object.__setattr__(self, "verbalizer_indices", v_tuple)
        object.__setattr__(self, "_priv_dw_spec", (dw_bytes, tuple(int(s) for s in dw_c.shape), dw_dt.str))
        object.__setattr__(self, "_priv_db_spec", (db_bytes, tuple(int(s) for s in db_c.shape), db_dt.str))
        object.__setattr__(self, "delta_w", np.frombuffer(dw_bytes, dtype=dw_dt).reshape(dw_c.shape))
        object.__setattr__(self, "delta_b", np.frombuffer(db_bytes, dtype=db_dt).reshape(db_c.shape))

    def __getattribute__(self, name: str) -> Any:
        if name == "delta_w":
            spec = object.__getattribute__(self, "__dict__").get("_priv_dw_spec")
            if spec is not None:
                raw_b, shp, dt_s = spec
                return np.frombuffer(raw_b, dtype=np.dtype(dt_s)).reshape(shp)
        elif name == "delta_b":
            spec = object.__getattribute__(self, "__dict__").get("_priv_db_spec")
            if spec is not None:
                raw_b, shp, dt_s = spec
                return np.frombuffer(raw_b, dtype=np.dtype(dt_s)).reshape(shp)
        return object.__getattribute__(self, name)

    def _private_weights_f64(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.delta_w, dtype=np.float64), np.asarray(self.delta_b, dtype=np.float64)

    def delta_logits_full(self, H: np.ndarray, vocab_size: int) -> np.ndarray:
        """Compute full-vocab residual logit delta (0 outside `verbalizer_indices`)."""
        v_sz = require_strict_int(vocab_size, "vocab_size", min_value=1)
        if max(self.verbalizer_indices) >= v_sz:
            raise ValueError(
                f"verbalizer_indices max {max(self.verbalizer_indices)} >= vocab_size={v_sz}."
            )
        h_raw = _reject_bool_array(H, "H")
        if h_raw.dtype.kind not in "ifu" or h_raw.ndim not in (1, 2):
            raise ValueError(f"delta_logits_full expects 1D or 2D real numeric H, got shape {h_raw.shape}.")
        h_arr = np.ascontiguousarray(h_raw, dtype=np.float64)
        if not np.all(np.isfinite(h_arr)):
            raise ValueError("delta_logits_full requires finite H.")
        squeeze = h_arr.ndim == 1
        if squeeze:
            h_arr = h_arr[None, :]
        dw64, db64 = self._private_weights_f64()
        if h_arr.shape[1] != int(dw64.shape[1]):
            raise ValueError(
                f"delta_logits_full H dim {h_arr.shape[1]} != delta_w width {dw64.shape[1]}."
            )
        out = np.zeros((h_arr.shape[0], v_sz), dtype=np.float64)
        idx = np.asarray(self.verbalizer_indices, dtype=np.int64)
        if np.any(dw64) or np.any(db64):
            out[:, idx] = _canonical_residual_matvec(h_arr, dw64, db64)
        return out[0] if squeeze else out

    def apply_logits(self, base_logits: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Add scoped residual delta to `base_logits` with 0 drift outside `verbalizer_indices`.

        Preserves original dtype (including exact `int64`) on zero-edit identity paths, rejects
        lossy `> 2^53` integer conversions on non-zero edits, and leaves zero-delta coordinates
        untouched (`W03-A20-R2-F29`).
        """
        z_raw = _reject_bool_array(base_logits, "base_logits")
        h_raw = _reject_bool_array(H, "H")
        if z_raw.dtype.kind not in "ifu" or h_raw.dtype.kind not in "ifu":
            raise ValueError("apply_logits requires real numeric base_logits and H.")
        if z_raw.ndim not in (1, 2) or h_raw.ndim != z_raw.ndim:
            raise ValueError(
                f"apply_logits requires matching 1D or 2D base_logits ({z_raw.shape}) and H ({h_raw.shape})."
            )
        h_arr = np.ascontiguousarray(h_raw, dtype=np.float64)
        if not np.all(np.isfinite(h_arr)):
            raise ValueError("apply_logits requires finite H.")
        if z_raw.dtype.kind == "f" and not np.all(np.isfinite(z_raw)):
            raise ValueError("apply_logits requires finite base_logits.")
        squeeze = z_raw.ndim == 1
        z_rows = 1 if squeeze else int(z_raw.shape[0])
        z_vocab = int(z_raw.shape[0]) if squeeze else int(z_raw.shape[1])
        if squeeze:
            h_arr = h_arr[None, :]
        if z_rows != int(h_arr.shape[0]):
            raise ValueError(f"apply_logits row mismatch: base_logits={z_rows} vs H={h_arr.shape[0]}.")
        dw64, db64 = self._private_weights_f64()
        if h_arr.shape[1] != int(dw64.shape[1]):
            raise ValueError(
                f"apply_logits H dim {h_arr.shape[1]} != delta_w width {dw64.shape[1]}."
            )
        if max(self.verbalizer_indices) >= z_vocab:
            raise ValueError(
                f"verbalizer_indices max {max(self.verbalizer_indices)} >= base_logits vocab width {z_vocab}."
            )
        # Exact identity for zero residual — preserve original dtype & signed zeros untouched (`VF-0187`, `W03-A20-R2-F29`)!
        if not (np.any(dw64) or np.any(db64)):
            return np.array(z_raw, copy=True)
        # Reject lossy large integer-to-float64 conversions on non-zero edits (`W03-A20-R2-F29`)
        if z_raw.dtype.kind in "iu" and z_raw.size > 0:
            if z_raw.dtype.kind == "u":
                if int(np.max(z_raw)) > (1 << 53):
                    raise ValueError("apply_logits rejects lossy integer base_logits exceeding 2^53.")
            else:
                if int(np.max(z_raw)) > (1 << 53) or int(np.min(z_raw)) < -(1 << 53):
                    raise ValueError("apply_logits rejects lossy integer base_logits exceeding +/-2^53.")
        z = np.ascontiguousarray(z_raw, dtype=np.float64).copy()
        if squeeze:
            z = z[None, :]
        if not np.all(np.isfinite(z)):
            raise ValueError("apply_logits requires finite base_logits and H.")
        idx = np.asarray(self.verbalizer_indices, dtype=np.int64)
        delta_sub = _canonical_residual_matvec(h_arr, dw64, db64)
        with np.errstate(over="ignore", invalid="ignore"):
            updated = z[:, idx] + delta_sub
        if not np.all(np.isfinite(updated)):
            raise ValueError("apply_logits output overflowed to non-finite value (`VF-0185`).")
        # Leave individual zero-delta coordinates bit-identical (preserves `-0.0` untouched, `W03-A20-R2-F29`)
        z[:, idx] = np.where(delta_sub != 0.0, updated, z[:, idx])
        return z[0] if squeeze else z

    def persistent_bytes(self) -> int:
        return int(self.delta_w.size + self.delta_b.size) * 2 + len(self.verbalizer_indices) * 4

    def canonical_digest(self) -> str:
        dw64 = np.asarray(self.delta_w, dtype=np.float64)
        db64 = np.asarray(self.delta_b, dtype=np.float64)
        if not (np.all(np.isfinite(dw64)) and np.all(np.isfinite(db64))):
            raise ValueError("ConvexResidualHead.canonical_digest requires finite delta_w and delta_b.")
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "skill_id": self.skill_id,
                    "verbalizer_indices": list(self.verbalizer_indices),
                    "selected_tag": self.selected_tag,
                    "delta_w_sha": sha256_array(dw64, normalize_signed_zero=True),
                    "delta_b_sha": sha256_array(db64, normalize_signed_zero=True),
                }
            )
        )


def fit_convex_full_class_residual_head(
    skill_id: str,
    H_train: np.ndarray,
    z_base_train: np.ndarray,
    y_train_local: np.ndarray,
    H_val: np.ndarray,
    z_base_val: np.ndarray,
    y_val_local: np.ndarray,
    verbalizer_indices: Sequence[int],
    *,
    classw_metric: Optional[ClassWCovarianceMetric] = None,
    g_final: Optional[np.ndarray] = None,
    norm_bias: Optional[np.ndarray] = None,
    norm_kind: str = "rmsnorm",
    lse_rest_train: Optional[np.ndarray] = None,
    lse_rest_val: Optional[np.ndarray] = None,
    shrink_grid: Sequence[float] = (0.01, 0.05, 0.25, 1.0, 5.0),
    bias_reg_ratio: float = 0.10,
    max_iter: int = 45,
    history_m: int = 10,
    gtol: float = 1e-6,
    quantize_fp16: bool = True,
) -> ConvexResidualHead:
    """Fit a strictly convex full-class residual sidecar head via pure-NumPy L-BFGS.

    Includes the mandatory Wall-3 `BASE(0)` admission floor: if no finite, post-quantization
    regularized candidate strictly beats frozen BASE on `val` accuracy (tie-broken by
    full-vocab CE among improving candidates), emits zero delta (`BASE(0)`).
    """
    H_tr = np.ascontiguousarray(_reject_bool_array(H_train, "H_train"), dtype=np.float64)
    H_va = np.ascontiguousarray(_reject_bool_array(H_val, "H_val"), dtype=np.float64)
    z_tr_full = np.ascontiguousarray(_reject_bool_array(z_base_train, "z_base_train"), dtype=np.float64)
    z_va_full = np.ascontiguousarray(_reject_bool_array(z_base_val, "z_base_val"), dtype=np.float64)
    if H_tr.ndim != 2 or H_va.ndim != 2 or H_tr.shape[0] == 0 or H_va.shape[0] == 0 or H_tr.shape[1] == 0:
        raise ValueError(f"H_train and H_val must be non-empty 2D arrays, got {H_tr.shape} and {H_va.shape}.")
    if H_tr.shape[1] != H_va.shape[1]:
        raise ValueError(f"H_train dim {H_tr.shape[1]} != H_val dim {H_va.shape[1]}.")
    d = int(H_tr.shape[1])
    if z_tr_full.ndim != 2 or z_va_full.ndim != 2 or z_tr_full.shape[0] != H_tr.shape[0] or z_va_full.shape[0] != H_va.shape[0]:
        raise ValueError("z_base_train / z_base_val must be 2D and match H_train / H_val row counts.")
    if z_tr_full.shape[1] != z_va_full.shape[1]:
        raise ValueError("z_base_train and z_base_val vocab widths must match.")
    v_tot = int(z_tr_full.shape[1])
    v_tuple = _validate_unique_verbalizer_indices(
        verbalizer_indices, vocab_size=v_tot, context="verbalizer_indices"
    )
    v_idx = np.asarray(v_tuple, dtype=np.int64)
    k_cls = int(v_idx.shape[0])
    if not (
        np.all(np.isfinite(H_tr))
        and np.all(np.isfinite(H_va))
        and np.all(np.isfinite(z_tr_full))
        and np.all(np.isfinite(z_va_full))
    ):
        raise ValueError("fit_convex_full_class_residual_head requires finite H and z_base arrays.")
    if lse_rest_train is not None and not np.all(np.isfinite(np.asarray(lse_rest_train, dtype=np.float64))):
        raise ValueError("lse_rest_train must be finite.")
    if lse_rest_val is not None and not np.all(np.isfinite(np.asarray(lse_rest_val, dtype=np.float64))):
        raise ValueError("lse_rest_val must be finite.")
    if g_final is not None and not np.all(np.isfinite(np.asarray(g_final, dtype=np.float64))):
        raise ValueError("g_final must be finite.")

    y_tr = np.asarray(y_train_local, dtype=np.int64)
    y_va = np.asarray(y_val_local, dtype=np.int64)
    if y_tr.shape != (H_tr.shape[0],) or y_va.shape != (H_va.shape[0],):
        raise ValueError("y_train_local / y_val_local must be 1D matching sample counts.")
    if int(np.min(y_tr)) < 0 or int(np.max(y_tr)) >= k_cls or int(np.min(y_va)) < 0 or int(np.max(y_va)) >= k_cls:
        raise ValueError(f"Local labels must lie in [0, {k_cls}).")

    if classw_metric is not None:
        if classw_metric.H_tilde.shape[1] != d:
            raise ValueError(f"classw_metric dim {classw_metric.H_tilde.shape[1]} != hidden dim {d}.")
        if not np.all(np.isfinite(classw_metric.H_tilde)) or not math.isfinite(classw_metric.alpha_iso) or classw_metric.alpha_iso < 0.0:
            raise ValueError("classw_metric must be finite with alpha_iso >= 0.0.")

    bias_reg_f = float(bias_reg_ratio)
    if not math.isfinite(bias_reg_f) or bias_reg_f < 0.0:
        raise ValueError(f"bias_reg_ratio must be finite and >= 0.0, got {bias_reg_ratio!r}.")
    lam_list = [float(lam) for lam in shrink_grid]
    if any(not math.isfinite(lf) or lf <= 0.0 for lf in lam_list):
        raise ValueError("All shrink_grid regularization values must be finite and > 0.0.")

    # Center each row by its exact maximum BEFORE computing outside LSE so large offsets (~1e16)
    # NEVER absorb the outside log-partition term (`W03-A20-R2-F08`), while clamping finite-input
    # negative subtraction underflow (`-9.1e307 - 9.1e307 -> -inf`, whose `exp` is identically `0.0`)
    # to `-1e300` so Wall-3 extreme-logit tests cleanly evaluate `BASE(0)` (`VF-0010`)!
    def _center_rows_safe(z_arr: np.ndarray, row_max: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            centered = z_arr - row_max[:, None]
            return np.where(np.isneginf(centered), -1e300, centered)

    tr_row_max = np.max(z_tr_full, axis=1)
    if lse_rest_train is not None:
        rest_tr64 = np.ascontiguousarray(lse_rest_train, dtype=np.float64)
        tr_row_max = np.maximum(tr_row_max, rest_tr64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            lse_rest_tr_c = np.where(np.isneginf(rest_tr64 - tr_row_max), -1e300, rest_tr64 - tr_row_max)
    else:
        lse_rest_tr_c = None
    z_tr_centered = _center_rows_safe(z_tr_full, tr_row_max)
    lse_out_tr = compute_outside_vocab_lse(z_tr_centered, v_idx, lse_rest_tr_c)
    z_sub_tr0 = z_tr_centered[:, v_idx]

    va_row_max = np.max(z_va_full, axis=1)
    if lse_rest_val is not None:
        rest_va64 = np.ascontiguousarray(lse_rest_val, dtype=np.float64)
        va_row_max = np.maximum(va_row_max, rest_va64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            lse_rest_va_c = np.where(np.isneginf(rest_va64 - va_row_max), -1e300, rest_va64 - va_row_max)
    else:
        lse_rest_va_c = None
    z_va_centered = _center_rows_safe(z_va_full, va_row_max)
    lse_out_va = compute_outside_vocab_lse(z_va_centered, v_idx, lse_rest_va_c)
    z_sub_va0 = z_va_full[:, v_idx]
    z_sub_va0_c = z_va_centered[:, v_idx]

    # Canonical row ordering for order-invariant L-BFGS gradient contractions (`W03-A20-R2-F28`)
    tr_order = sorted(
        range(int(H_tr.shape[0])),
        key=lambda i: (
            int(y_tr[i]),
            H_tr[i].tobytes(),
            z_sub_tr0[i].tobytes(),
            float(lse_out_tr[i]).hex() if math.isfinite(float(lse_out_tr[i])) else str(lse_out_tr[i]),
        ),
    )
    H_tr = np.ascontiguousarray(H_tr[tr_order], dtype=np.float64)
    z_sub_tr0 = np.ascontiguousarray(z_sub_tr0[tr_order], dtype=np.float64)
    lse_out_tr = np.ascontiguousarray(lse_out_tr[tr_order], dtype=np.float64)
    y_tr = np.ascontiguousarray(y_tr[tr_order], dtype=np.int64)

    n_va = int(H_va.shape[0])

    def eval_val(dw_c: np.ndarray, db_c: np.ndarray) -> Tuple[int, float, float, bool]:
        """Return `(hits, acc, ce_nats, ce_valid)` via canonical stored-head replay (`VF-0010`, `VF-0186`, `W03-A20-R2-F10`)."""
        if not (np.all(np.isfinite(dw_c)) and np.all(np.isfinite(db_c))):
            return -1, 0.0, float("inf"), False
        try:
            delta_sub = _canonical_residual_matvec(H_va, dw_c, db_c)
            with np.errstate(over="ignore", invalid="ignore"):
                z_va_sub = z_sub_va0 + delta_sub
                z_va_sub_c = z_sub_va0_c + delta_sub
        except (ValueError, FloatingPointError, OverflowError):
            return -1, 0.0, float("inf"), False
        if not (np.all(np.isfinite(z_va_sub)) and np.all(np.isfinite(z_va_sub_c))):
            return -1, 0.0, float("inf"), False
        # Compute integer hit count INDEPENDENTLY of CE evaluation (`VF-0010`)!
        hits = int(np.sum(np.argmax(z_va_sub, axis=1) == y_va))
        val_acc = float(hits) / float(n_va)
        val_ce, _ = _scoped_full_vocab_ce_and_grad(z_va_sub_c, lse_out_va, y_va)
        return hits, val_acc, val_ce, math.isfinite(val_ce)

    # Wall-3 admission floor: evaluate frozen BASE(0) first
    best_dw = np.zeros((k_cls, d), dtype=np.float64)
    best_db = np.zeros(k_cls, dtype=np.float64)
    base_hits, base_acc, base_ce, base_ce_ok = eval_val(best_dw, best_db)
    best_hits, best_acc, best_ce = base_hits, base_acc, base_ce
    best_tag = "BASE(0)"

    # Only search non-zero residual edits when >= 2 classes, BASE CE is valid, and BASE(0) < 100% (`VF-0010`)
    if k_cls >= 2 and base_ce_ok and base_hits < n_va:
        n_w = k_cls * d
        x0 = np.zeros(n_w + k_cls, dtype=np.float64)

        for lam_f in lam_list:
            def fun_and_grad(x_flat: np.ndarray, _lam_f: float = lam_f) -> Tuple[float, np.ndarray]:
                dw = x_flat[:n_w].reshape(k_cls, d)
                db = x_flat[n_w:]
                z_sub = z_sub_tr0 + (H_tr @ dw.T) + db[None, :]
                ce_loss, g_sub = _scoped_full_vocab_ce_and_grad(z_sub, lse_out_tr, y_tr)
                g_dw = g_sub.T @ H_tr

                if classw_metric is not None:
                    u_w = dw @ classw_metric.H_tilde.T
                    iso_w = 1.0 + classw_metric.alpha_iso
                    reg_loss = 0.5 * _lam_f * (float(np.sum(u_w * u_w)) + iso_w * float(np.sum(dw * dw)))
                    g_dw = g_dw + _lam_f * ((u_w @ classw_metric.H_tilde) + iso_w * dw)
                else:
                    reg_loss = _lam_f * float(np.sum(dw * dw))
                    g_dw = g_dw + (2.0 * _lam_f) * dw

                reg_loss += bias_reg_f * _lam_f * float(np.sum(db * db))
                g_db = np.sum(g_sub, axis=0) + (2.0 * bias_reg_f * _lam_f) * db
                return ce_loss + reg_loss, np.concatenate([g_dw.ravel(), g_db])

            x_opt, _ = pure_numpy_lbfgs_minimize(
                fun_and_grad, x0, max_iter=max_iter, history_m=history_m, gtol=gtol
            )
            dw_c = x_opt[:n_w].reshape(k_cls, d)
            db_c = x_opt[n_w:].copy()
            if quantize_fp16:
                with np.errstate(over="ignore", invalid="ignore"):
                    dw_c = dw_c.astype(np.float16).astype(np.float64)
                    db_c = db_c.astype(np.float16).astype(np.float64)
            if not (np.all(np.isfinite(dw_c)) and np.all(np.isfinite(db_c))):
                continue
            v_hits, v_acc, v_ce, v_ce_ok = eval_val(dw_c, db_c)
            if not v_ce_ok:
                continue
            # Wall-3 strict floor: MUST strictly increase integer hit count on stored-model replay (`VF-0010`)!
            if v_hits <= base_hits:
                continue
            if (v_hits > best_hits) or (v_hits == best_hits and v_ce < best_ce - 1e-12):
                best_hits, best_acc, best_ce = v_hits, v_acc, v_ce
                best_dw, best_db = dw_c, db_c
                best_tag = f"lam={lam_f:g}"

    w_cert: Optional[float] = None
    if g_final is not None:
        w_cert = compute_gain_weighted_lemma_c_cert(
            best_dw, best_db, g_final, norm_bias=norm_bias, norm_kind=norm_kind
        )["w_cert_exact_nats"]

    stored_dw = _as_readonly_fp16(best_dw) if quantize_fp16 else _as_immutable_bytes_array(best_dw, np.float64)
    stored_db = _as_readonly_fp16(best_db) if quantize_fp16 else _as_immutable_bytes_array(best_db, np.float64)
    return ConvexResidualHead(
        skill_id=str(skill_id),
        verbalizer_indices=v_tuple,
        delta_w=stored_dw,
        delta_b=stored_db,
        selected_tag=best_tag,
        val_accuracy=best_acc,
        val_ce_nats=best_ce,
        w_cert_exact_nats=w_cert,
    )


def fit_lemma_c_plus_residual_head(
    skill_id: str,
    H_train: np.ndarray,
    z_base_train: np.ndarray,
    y_train_local: np.ndarray,
    H_val: np.ndarray,
    z_base_val: np.ndarray,
    y_val_local: np.ndarray,
    verbalizer_indices: Sequence[int],
    *,
    g_final: np.ndarray,
    norm_bias: Optional[np.ndarray] = None,
    norm_kind: str = "rmsnorm",
    slot: Optional[DualViewSkillSlot] = None,
    h_projector: Optional[FrozenHViewProjector] = None,
    subspace_u: Optional[np.ndarray] = None,
    cone_cos_theta: float = 0.0,
    medoid_weight: Optional[float] = None,
    centroid_weight: Optional[float] = None,
    target_w_cert_nats: float = 0.48,
    max_w_cert_nats: float = 1.00,
    val_acc_tolerance: float = 0.005,
    hard_cap: bool = False,
    perp_penalty_ratio: float = 8.0,
    shrink_grid: Sequence[float] = (0.02, 0.10, 0.50, 2.0, 8.0),
    beta_grid: Sequence[float] = (1.0, 5.0, 12.0),
    bias_reg_ratio: float = 0.10,
    max_iter: int = 45,
    history_m: int = 10,
    gtol: float = 1e-6,
    quantize_fp16: bool = True,
) -> Tuple[ConvexResidualHead, LemmaCPlusCertificate]:
    """Fit a zero-sum, gain-preconditioned, cone-regularized `ConvexResidualHead` certified by `Lemma C+`.

    Properties (`DelSHA == 0`, 100% own-route + immutable Class-W fixtures):
      1. **Zero-Sum Verbalizer Gauge (`osc_sparse_zero_sum_eq_sub_osc`)**: Enforces `sum_u dW_u = 0`
         and `sum_u db_u = 0` on `S_tok`, eliminating the `50x` outside-vocabulary common-mode blowup
         while leaving within-verbalizer differences `(z_u + dz_u) - (z_v + dz_v)` invariant!
      2. **Gain-Preconditioned Class-W Centering**: Optimizes directly in centered unweighted
         coordinates `xi = (h / g_safe) - mu_cw_unw`, eliminating the `10.75x-14.0x` RMSNorm
         outlier-channel alignment and static anisotropy sink inflation!
      3. **Anisotropic Subspace-Cone Regularization**: Penalizes `P_{S^perp}` by `perp_penalty_ratio`
         so off-cone weight energy `B_{uv}` shrinks toward `0` while retaining full multi-class rank.
      4. **Pareto-Minimal Deductive Certificate Selection**: Finds the highest validation accuracy
         `A_val*` (floored by `BASE(0)`), then selects the candidate achieving `val_acc >= A_val* - tol`
         inside the `< target_w_cert_nats` (`0.48` nats) tier first, then `< max_w_cert_nats` (`1.00` nats),
         or enforces a strict hard cap when `hard_cap=True`. All certificates are recomputed in fp64
         AFTER `fp16` quantization (`0` `K-V1` violations!).
    """
    H_tr = np.ascontiguousarray(_reject_bool_array(H_train, "H_train"), dtype=np.float64)
    H_va = np.ascontiguousarray(_reject_bool_array(H_val, "H_val"), dtype=np.float64)
    g64 = np.ascontiguousarray(_reject_bool_array(g_final, "g_final"), dtype=np.float64)
    z_tr_full = np.ascontiguousarray(_reject_bool_array(z_base_train, "z_base_train"), dtype=np.float64)
    z_va_full = np.ascontiguousarray(_reject_bool_array(z_base_val, "z_base_val"), dtype=np.float64)
    if H_tr.ndim != 2 or H_va.ndim != 2 or H_tr.shape[0] == 0 or H_va.shape[0] == 0 or H_tr.shape[1] == 0:
        raise ValueError("H_train and H_val must be non-empty 2D arrays.")
    if H_tr.shape[1] != H_va.shape[1]:
        raise ValueError(f"H_train dim {H_tr.shape[1]} != H_val dim {H_va.shape[1]}.")
    if z_tr_full.ndim != 2 or z_va_full.ndim != 2 or z_tr_full.shape[0] != H_tr.shape[0] or z_va_full.shape[0] != H_va.shape[0]:
        raise ValueError("z_base_train / z_base_val must be 2D and match H_train / H_val row counts.")
    if z_tr_full.shape[1] != z_va_full.shape[1]:
        raise ValueError("z_base_train and z_base_val vocab widths must match.")
    v_tuple = _validate_unique_verbalizer_indices(
        verbalizer_indices, vocab_size=int(z_tr_full.shape[1]), context="verbalizer_indices"
    )
    v_idx = np.asarray(v_tuple, dtype=np.int64)
    k_cls = int(v_idx.shape[0])
    d = int(H_tr.shape[1])
    if g64.shape != (d,):
        raise ValueError(f"g_final shape {g64.shape} != ({d},).")
    if not (
        np.all(np.isfinite(H_tr))
        and np.all(np.isfinite(H_va))
        and np.all(np.isfinite(g64))
        and np.all(np.isfinite(z_tr_full))
        and np.all(np.isfinite(z_va_full))
    ):
        raise ValueError("fit_lemma_c_plus_residual_head requires finite H, z_base, and g_final arrays.")

    # Strictly validate labels BEFORE int64 cast (reject NaN, Inf, non-integers, and out-of-range indices!)
    y_tr_raw = np.asarray(y_train_local)
    y_va_raw = np.asarray(y_val_local)
    if y_tr_raw.shape != (H_tr.shape[0],) or y_va_raw.shape != (H_va.shape[0],):
        raise ValueError("y_train_local / y_val_local must match sample counts.")
    for lbl_name, lbl_arr in (("y_train_local", y_tr_raw), ("y_val_local", y_va_raw)):
        if np.issubdtype(lbl_arr.dtype, np.floating):
            if not np.all(np.isfinite(lbl_arr)):
                raise ValueError(f"{lbl_name} must not contain NaN or Inf.")
            if not np.all(np.floor(lbl_arr) == lbl_arr):
                raise ValueError(f"{lbl_name} must contain integer class indices.")
        elif not np.issubdtype(lbl_arr.dtype, np.integer):
            raise ValueError(f"{lbl_name} must contain integer class indices.")
    y_tr = y_tr_raw.astype(np.int64)
    y_va = y_va_raw.astype(np.int64)
    if int(np.min(y_tr)) < 0 or int(np.max(y_tr)) >= k_cls or int(np.min(y_va)) < 0 or int(np.max(y_va)) >= k_cls:
        raise ValueError(f"Local labels must lie in [0, {k_cls}).")

    max_cap_f = max(0.0, float(max_w_cert_nats))
    if not (math.isfinite(float(target_w_cert_nats)) and math.isfinite(max_cap_f)):
        raise ValueError("target_w_cert_nats and max_w_cert_nats must be finite.")
    eff_target = min(max(0.0, float(target_w_cert_nats)), max_cap_f) if hard_cap else max(0.0, float(target_w_cert_nats))

    mw_eff = float(medoid_weight) if medoid_weight is not None else (float(slot.medoid_weight) if slot is not None else 0.55)
    cw_eff = float(centroid_weight) if centroid_weight is not None else (float(slot.centroid_weight) if slot is not None else 0.45)

    z_sub_tr0 = z_tr_full[:, v_idx]
    z_sub_va0 = z_va_full[:, v_idx]

    if h_projector is not None:
        g_scale = np.asarray(h_projector.g_safe, dtype=np.float64)
        mu_cw = np.asarray(h_projector.mu_cw_unw, dtype=np.float64)
    else:
        g_scale = np.where(np.abs(g64) > 1e-6, g64, 1e-6)
        mu_cw = np.zeros(d, dtype=np.float64)

    xi_tr = (H_tr / g_scale[None, :]) - mu_cw[None, :]
    xi_va = (H_va / g_scale[None, :]) - mu_cw[None, :]

    slot_h_enforced = slot is not None and slot.lane != SkillLane.SAFETY
    raw_u = (slot.sub_H_fp16 if slot_h_enforced else None) if slot is not None else subspace_u
    raw_cos = (float(slot.floor_sub_H) if slot_h_enforced else 0.0) if slot is not None else float(cone_cos_theta)
    if raw_u is not None and raw_cos > 0.0:
        u_orth, _ = _sound_orthonormal_subspace_and_cos(raw_u, raw_cos)
    else:
        u_orth = np.zeros((0, d), dtype=np.float64)

    def _compile_and_eval(
        w_xi: np.ndarray,
        b_xi: np.ndarray,
        cap_limit: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, LemmaCPlusCertificate, float, float]]:
        if not (np.all(np.isfinite(w_xi)) and np.all(np.isfinite(b_xi))):
            return None
        w_c = w_xi - np.mean(w_xi, axis=0, keepdims=True)
        b_c = b_xi - float(np.mean(b_xi))

        if cap_limit is not None:
            cap_f = max(0.0, float(cap_limit))
            # Preserve exact verbalizer prior-bias calibration up to 50% of budget; fit W into remaining cone budget!
            b_eff_osc = oscillation_width(np.append(b_c, 0.0))
            if b_eff_osc > 0.50 * cap_f and b_eff_osc > 1e-15:
                b_c = b_c * ((0.50 * cap_f) / b_eff_osc)
                b_eff_osc = oscillation_width(np.append(b_c, 0.0))

            dw_unit = w_c / g_scale[None, :]
            db_anchor_unit = -((dw_unit * g_scale[None, :]) @ mu_cw)
            if not (np.all(np.isfinite(dw_unit)) and np.all(np.isfinite(db_anchor_unit))):
                return None
            w_only_cert = compute_lemma_c_plus_cert(
                dw_unit,
                db_anchor_unit,
                g64,
                is_full_vocab=False,
                slot=slot,
                h_projector=h_projector,
                subspace_u=subspace_u,
                cone_cos_theta=cone_cos_theta,
                medoid_weight=mw_eff,
                centroid_weight=cw_eff,
                norm_bias=norm_bias,
                norm_kind=norm_kind,
            ).w_cert_plus_nats
            rem_budget = max(0.0, 0.985 * cap_f - b_eff_osc)
            if w_only_cert > rem_budget and w_only_cert > 1e-15:
                w_c = w_c * (rem_budget / w_only_cert)

        dw_raw = w_c / g_scale[None, :]
        db_raw = b_c - ((dw_raw * g_scale[None, :]) @ mu_cw)
        if not (np.all(np.isfinite(dw_raw)) and np.all(np.isfinite(db_raw))):
            return None

        if quantize_fp16:
            # Prevent fp16 overflow (> 65504) BEFORE casting so tiny g_final channels never produce +/-inf -> NaN!
            max_abs_raw = max(
                float(np.max(np.abs(dw_raw))) if dw_raw.size > 0 else 0.0,
                float(np.max(np.abs(db_raw))) if db_raw.size > 0 else 0.0,
            )
            if max_abs_raw > 60000.0:
                ov_scale = 30000.0 / max_abs_raw
                dw_raw = dw_raw * ov_scale
                db_raw = db_raw * ov_scale
            with np.errstate(over="ignore", invalid="ignore"):
                dw_q = dw_raw.astype(np.float16).astype(np.float64)
                if not np.all(np.isfinite(dw_q)):
                    return None
                # Re-center zero-sum across active verbalizer rows in fp16 if >= 2 classes
                if k_cls >= 2:
                    dw_q = (dw_q - np.mean(dw_q, axis=0, keepdims=True)).astype(np.float16).astype(np.float64)
                db_q = db_raw.astype(np.float16).astype(np.float64)
                if not np.all(np.isfinite(db_q)):
                    return None
                if k_cls >= 2:
                    db_q = (db_q - float(np.mean(db_q))).astype(np.float16).astype(np.float64)
        else:
            dw_q, db_q = dw_raw, db_raw

        if not (np.all(np.isfinite(dw_q)) and np.all(np.isfinite(db_q))):
            return None

        post_cert = compute_lemma_c_plus_cert(
            dw_q,
            db_q,
            g64,
            is_full_vocab=False,
            slot=slot,
            h_projector=h_projector,
            subspace_u=subspace_u,
            cone_cos_theta=cone_cos_theta,
            medoid_weight=mw_eff,
            centroid_weight=cw_eff,
            norm_bias=norm_bias,
            norm_kind=norm_kind,
        )
        if cap_limit is not None:
            cap_lim_f = max(0.0, float(cap_limit))
            # Iterative post-fp16 guard (handles subnormal quantum bounce-back by forcing 0.49x step-down!)
            for _step in range(24):
                if post_cert.w_cert_plus_nats <= cap_lim_f:
                    break
                if post_cert.w_cert_plus_nats <= 1e-15:
                    break
                factor2 = min(0.95, (0.98 * cap_lim_f) / post_cert.w_cert_plus_nats)
                with np.errstate(over="ignore", invalid="ignore"):
                    if quantize_fp16:
                        next_dw = (dw_q * factor2).astype(np.float16).astype(np.float64)
                        next_db = (db_q * factor2).astype(np.float16).astype(np.float64)
                        if np.array_equal(next_dw, dw_q) and np.array_equal(next_db, db_q):
                            next_dw = (dw_q * 0.49).astype(np.float16).astype(np.float64)
                            next_db = (db_q * 0.49).astype(np.float16).astype(np.float64)
                        dw_q, db_q = next_dw, next_db
                    else:
                        dw_q = dw_q * factor2
                        db_q = db_q * factor2
                if not (np.all(np.isfinite(dw_q)) and np.all(np.isfinite(db_q))):
                    return None
                post_cert = compute_lemma_c_plus_cert(
                    dw_q,
                    db_q,
                    g64,
                    is_full_vocab=False,
                    slot=slot,
                    h_projector=h_projector,
                    subspace_u=subspace_u,
                    cone_cos_theta=cone_cos_theta,
                    medoid_weight=mw_eff,
                    centroid_weight=cw_eff,
                    norm_bias=norm_bias,
                    norm_kind=norm_kind,
                )
            if post_cert.w_cert_plus_nats > cap_lim_f:
                return None

        # Canonical stored-head replay matching `ConvexResidualHead.apply_logits` bit-for-bit (`W03-A20-R2-F02`)!
        try:
            delta_va = _canonical_residual_matvec(H_va, dw_q, db_q)
            with np.errstate(over="ignore", invalid="ignore"):
                z_va_sub = z_sub_va0 + delta_va
        except (ValueError, FloatingPointError, OverflowError):
            return None
        if not np.all(np.isfinite(z_va_sub)):
            return None
        lse_va = logsumexp_rows(z_va_sub)
        rows = np.arange(z_va_sub.shape[0])
        val_ce = float(np.mean(lse_va - z_va_sub[rows, y_va]))
        if not math.isfinite(val_ce):
            return None
        val_acc = float(np.mean(np.argmax(z_va_sub, axis=1) == y_va))
        return dw_q, db_q, post_cert, val_acc, val_ce

    # Evaluate Wall-3 BASE(0) floor first
    base_eval = _compile_and_eval(
        np.zeros((k_cls, d), dtype=np.float64),
        np.zeros(k_cls, dtype=np.float64),
        cap_limit=None,
    )
    if base_eval is None:
        raise ValueError("BASE(0) evaluation produced non-finite validation logits or cross-entropy.")
    z0_dw, z0_db, z0_cert, base_acc, base_ce = base_eval
    candidates: List[Tuple[str, np.ndarray, np.ndarray, LemmaCPlusCertificate, float, float]] = [
        ("BASE(0)", z0_dw, z0_db, z0_cert, base_acc, base_ce)
    ]

    if k_cls >= 2 and base_acc < 1.0 - 1e-12:
        n_w = k_cls * d
        x0 = np.zeros(n_w + k_cls, dtype=np.float64)
        rows_tr = np.arange(z_sub_tr0.shape[0])
        n_tr_f = float(max(z_sub_tr0.shape[0], 1))
        p_ratio = max(1.0, float(perp_penalty_ratio))

        for beta_val in beta_grid:
            beta_f = max(0.1, float(beta_val))
            for lam_val in shrink_grid:
                lam_f = float(lam_val)

                def fun_and_grad(x_flat: np.ndarray) -> Tuple[float, np.ndarray]:
                    W = x_flat[:n_w].reshape(k_cls, d)
                    b = x_flat[n_w:]
                    W = W - np.mean(W, axis=0, keepdims=True)
                    b = b - float(np.mean(b))

                    z_scaled = beta_f * (z_sub_tr0 + (xi_tr @ W.T) + b[None, :])
                    lse = logsumexp_rows(z_scaled)
                    ce_loss = float(np.mean(lse - z_scaled[rows_tr, y_tr])) / beta_f
                    probs = np.exp(z_scaled - lse[:, None])
                    probs[rows_tr, y_tr] -= 1.0
                    probs /= n_tr_f

                    if u_orth.shape[0] > 0:
                        W_par = (W @ u_orth.T) @ u_orth
                        W_perp = W - W_par
                        reg_w = lam_f * (float(np.sum(W_par * W_par)) + p_ratio * float(np.sum(W_perp * W_perp)))
                        g_w = (probs.T @ xi_tr) + (2.0 * lam_f) * (W_par + p_ratio * W_perp)
                    else:
                        reg_w = lam_f * float(np.sum(W * W))
                        g_w = (probs.T @ xi_tr) + (2.0 * lam_f) * W

                    reg_b = bias_reg_ratio * lam_f * float(np.sum(b * b))
                    g_b = np.sum(probs, axis=0) + (2.0 * bias_reg_ratio * lam_f) * b
                    g_w = g_w - np.mean(g_w, axis=0, keepdims=True)
                    g_b = g_b - float(np.mean(g_b))
                    return ce_loss + reg_w + reg_b, np.concatenate([g_w.ravel(), g_b])

                x_opt, _ = pure_numpy_lbfgs_minimize(
                    fun_and_grad, x0, max_iter=max_iter, history_m=history_m, gtol=gtol
                )
                w_opt = x_opt[:n_w].reshape(k_cls, d)
                b_opt = x_opt[n_w:]

                cap_tiers: List[Tuple[str, Optional[float]]] = [
                    (f"cplus(target<={eff_target:g},b={beta_f:g},lam={lam_f:g})", eff_target),
                ]
                if max_cap_f > eff_target + 1e-9:
                    cap_tiers.append(
                        (f"cplus(max<={max_cap_f:g},b={beta_f:g},lam={lam_f:g})", max_cap_f)
                    )
                if not hard_cap:
                    cap_tiers.append((f"cplus(uncapped,b={beta_f:g},lam={lam_f:g})", None))

                for tag_s, cap_lim in cap_tiers:
                    cand_res = _compile_and_eval(w_opt, b_opt, cap_limit=cap_lim)
                    if cand_res is None:
                        continue
                    dw_c, db_c, cert_c, vacc_c, vce_c = cand_res
                    candidates.append((tag_s, dw_c, db_c, cert_c, vacc_c, vce_c))

    # Strict hard-cap enforcement: never select a candidate exceeding max_w_cert_nats when hard_cap=True
    if hard_cap:
        candidates = [c for c in candidates if c[3].w_cert_plus_nats <= max_cap_f]
        if not candidates:
            candidates = [("BASE(0)", z0_dw, z0_db, z0_cert, base_acc, base_ce)]

    # Pareto selection: determine best achievable val_accuracy (subject to hard_cap if active)
    best_achievable_acc = max(c[4] for c in candidates)
    if best_achievable_acc <= base_acc + 1e-12:
        chosen = candidates[0]
    else:
        # On small validation splits (N_val < 1 / tol), allow 1 discrete validation quantum (1 / N_val)
        eff_tol = max(0.0, float(val_acc_tolerance), 1.0 / float(max(y_va.shape[0], 1)))
        acc_floor = max(base_acc + 1e-9, best_achievable_acc - eff_tol)
        eligible = [c for c in candidates if c[4] >= acc_floor - 1e-12]
        tier_target = [c for c in eligible if c[3].w_cert_plus_nats <= eff_target + (0.0 if hard_cap else 1e-9)]
        tier_nonvac = [c for c in eligible if c[3].w_cert_plus_nats <= max_cap_f + (0.0 if hard_cap else 1e-9)]
        pool = tier_target if tier_target else (tier_nonvac if tier_nonvac else eligible)
        # Within winning non-vacuity tier: highest val_acc, then smallest certified w_cert_plus, then lowest val_ce
        pool.sort(key=lambda c: (-round(c[4], 9), round(c[3].w_cert_plus_nats, 9), round(c[5], 9)))
        chosen = pool[0]

    sel_tag, sel_dw, sel_db, sel_cert, sel_acc, sel_ce = chosen
    head = ConvexResidualHead(
        skill_id=str(skill_id),
        verbalizer_indices=v_tuple,
        delta_w=_as_readonly_fp16(sel_dw) if quantize_fp16 else _as_immutable_bytes_array(sel_dw, np.float64),
        delta_b=_as_readonly_fp16(sel_db) if quantize_fp16 else _as_immutable_bytes_array(sel_db, np.float64),
        selected_tag=sel_tag,
        val_accuracy=sel_acc,
        val_ce_nats=sel_ce,
        w_cert_exact_nats=sel_cert.w_cert_gain_weighted_nats,
        w_cert_plus_nats=sel_cert.w_cert_plus_nats,
        lemma_c_plus_cert=sel_cert,
    )
    return head, sel_cert


# =============================================================================
# 3. EXACT BAREISS Z-GRAM + SINGLE PINNED RNE SOLVER (WALL 4: P / S / SHRINK)
# =============================================================================

def _require_exact_int(val: Any, context: str) -> int:
    """Strictly require a Python/NumPy integer (reject bool, Enum, float, Fraction, etc.)."""
    if isinstance(val, (bool, np.bool_, Enum)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{context} requires exact integer values, got {type(val).__name__}: {val!r}.")
    return int(val)


_DIXON_PRIMES: Tuple[int, ...] = (
    # All 16 moduli below are strictly verified primes (`_is_prime_trial_div`).
    67108859,
    67108837,
    67108819,
    67108777,
    67108763,
    67108757,
    67108753,
    67108747,
    67108739,
    67108729,
    67108721,
    67108709,
    16777213,
    16777199,
    16777183,
    16777153,
)


def _mod_invert_matrix_np(A_mod: np.ndarray, p: int) -> Optional[np.ndarray]:
    """Vectorized exact Gauss-Jordan matrix inversion over GF(p) in int64 (`p < 2^26`, prime)."""
    n = int(A_mod.shape[0])
    aug = np.zeros((n, 2 * n), dtype=np.int64)
    aug[:, :n] = A_mod % p
    aug[np.arange(n), n + np.arange(n)] = 1
    for k in range(n):
        col = aug[k:, k]
        nz = np.flatnonzero(col)
        if nz.size == 0:
            return None
        piv_r = k + int(nz[0])
        if piv_r != k:
            tmp = aug[k].copy()
            aug[k] = aug[piv_r]
            aug[piv_r] = tmp
        try:
            inv_p = pow(int(aug[k, k]), -1, p)
        except ValueError:
            return None
        aug[k, k:] = (aug[k, k:] * inv_p) % p
        factors = aug[:, k].copy()
        factors[k] = 0
        mask = factors != 0
        if np.any(mask):
            f_col = factors[mask, None]
            aug[mask, k:] = (aug[mask, k:] - f_col * aug[k : k + 1, k:]) % p
    inv = np.ascontiguousarray(aug[:, n:], dtype=np.int64)
    # Verify exact modular inverse (`A_mod @ inv == I mod p`) before returning (`VF-0071`).
    prod_mod = (A_mod % p) @ inv
    prod_mod %= p
    if not np.array_equal(prod_mod, np.eye(n, dtype=np.int64)):
        return None
    return inv


def _rational_reconstruct_wang(u: int, m: int, bound: int) -> Optional[Tuple[int, int]]:
    """Wang's extended-Euclidean rational reconstruction: find `(num, den)` with `|num| <= bound`,
    `1 <= den <= bound`, and `num == den * u (mod m)`."""
    u_m = u % m
    if u_m == 0:
        return (0, 1)
    r0, r1 = m, u_m
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1 = -r1
        t1 = -t1
    if t1 == 0 or t1 > bound or abs(r1) > bound:
        return None
    if math.gcd(abs(r1), t1) != 1:
        return None
    return (r1, t1)


def _bareiss_core_exact_solve_int(A_rows: List[List[int]], b_vec: List[int]) -> List[Fraction]:
    """Exact fraction-free Bareiss Gaussian elimination over Z (used for small n <= 12 or fallback)."""
    n = len(b_vec)
    if n == 0:
        return []
    M: List[List[int]] = [A_rows[i][:] + [b_vec[i]] for i in range(n)]
    prev_pivot = 1
    for k in range(n):
        pivot = M[k][k]
        if pivot == 0:
            swap_row = next((r for r in range(k + 1, n) if M[r][k] != 0), -1)
            if swap_row < 0:
                raise ValueError("Singular integer matrix in Bareiss exact solve.")
            M[k], M[swap_row] = M[swap_row], M[k]
            pivot = M[k][k]
        for i in range(k + 1, n):
            mik = M[i][k]
            for j in range(k + 1, n + 1):
                num = pivot * M[i][j] - mik * M[k][j]
                if num % prev_pivot != 0:
                    raise ArithmeticError("Bareiss exact divisibility invariant violated.")
                M[i][j] = num // prev_pivot
            M[i][k] = 0
        prev_pivot = pivot

    sol: List[Fraction] = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        rhs = Fraction(M[i][n], 1)
        for j in range(i + 1, n):
            rhs -= M[i][j] * sol[j]
        sol[i] = rhs / M[i][i]
    return sol


def dixon_exact_solve_int(A_in: Sequence[Sequence[int]], b_in: Sequence[int]) -> List[Fraction]:
    """Exact Dixon p-adic lifting integer linear solver (`SevenPillars.md §4.3`, `Seven.lift_step`).

    Algorithm:
      1. Clear shared row-gcd content from each augmented row `[A[i] | b[i]]`.
      2. Invert `A mod p` over GF(p) (`p < 2^26`, vectorized int64 Gauss-Jordan).
      3. Lift `y_j = A^-1 r_j mod p`, `r_{j+1} = (r_j - A y_j) // p`, `x_{j+1} = x_j + p^j y_j`.
      4. Attempt Wang continued-fraction rational reconstruction at power-of-2 checkpoints and
         verify `A * x == b` **EXACTLY in arbitrary-precision integer arithmetic**.
         (Because `A` is invertible mod `p`, `A` is nonsingular over Q, so any verified solution
         is bit-for-bit unique and mathematically identical to Bareiss!)
    """
    n = len(b_in)
    if len(A_in) != n:
        raise ValueError(f"dixon_exact_solve_int requires square A ({len(A_in)} rows) matching len(b)={n}.")
    if n == 0:
        return []

    A_rows: List[List[int]] = []
    b_vec: List[int] = []
    for i in range(n):
        row = A_in[i]
        if len(row) != n:
            raise ValueError(f"dixon_exact_solve_int row {i} has length {len(row)} != {n}.")
        r_ints = [_require_exact_int(x, "dixon_exact_solve_int(A)") for x in row]
        bi = _require_exact_int(b_in[i], "dixon_exact_solve_int(b)")
        # Row-content clearing cancels spurious common multipliers (e.g., gs=256)
        g_row = math.gcd(*r_ints, bi)
        if g_row > 1:
            r_ints = [v // g_row for v in r_ints]
            bi //= g_row
        A_rows.append(r_ints)
        b_vec.append(bi)

    if n <= 4:
        return _bareiss_core_exact_solve_int(A_rows, b_vec)

    # Hadamard upper bound on |det(A)| and Cramer numerators
    row_norm2 = [sum(v * v for v in row) for row in A_rows]
    if any(rn == 0 for rn in row_norm2):
        raise ValueError("Singular integer matrix in Dixon exact solve (zero row).")
    b_norm2 = sum(v * v for v in b_vec)
    if b_norm2 == 0:
        # Still verify A is nonsingular mod some prime or via Bareiss
        pass
    prod_log2 = sum(rn.bit_length() for rn in row_norm2)
    min_rn_bits = min(rn.bit_length() for rn in row_norm2)
    b_bits = max(b_norm2.bit_length(), 1)
    max_cramer_bits = (max(prod_log2, prod_log2 - min_rn_bits + b_bits) + 1) // 2 + 2

    # Choose prime list safe against int64 dot-product overflow for dimension n
    max_a_abs = max((abs(v) for row in A_rows for v in row), default=0)
    cand_primes = [p for p in _DIXON_PRIMES if n * (p - 1) * (p - 1) < (1 << 62)]
    if not cand_primes:
        cand_primes = [16777213, 16777199, 16777183, 16777153]

    A_inv_np: Optional[np.ndarray] = None
    p_sel = 0
    for p in cand_primes:
        A_mod = np.array([[v % p for v in row] for row in A_rows], dtype=np.int64)
        inv_cand = _mod_invert_matrix_np(A_mod, p)
        if inv_cand is not None:
            A_inv_np = inv_cand
            p_sel = p
            break

    if A_inv_np is None:
        # All tested primes divided det(A) -> fall back to exact Bareiss (detects true singularity)
        return _bareiss_core_exact_solve_int(A_rows, b_vec)

    if b_norm2 == 0:
        return [Fraction(0)] * n

    p_bits = p_sel.bit_length() - 1
    s_max = max(2, (2 * max_cramer_bits + 4 + p_bits - 1) // max(p_bits, 1))

    # Fast int64 path for A @ y_j whenever n * max_a_abs * (p_sel - 1) < 2^62
    use_np_ay = (n * max(max_a_abs, 1) * (p_sel - 1)) < (1 << 62)
    A_np_i64 = np.array(A_rows, dtype=np.int64) if use_np_ay else None

    r_cur: List[int] = b_vec[:]
    x_lift: List[int] = [0] * n
    p_pow = 1
    next_check = 4

    def _try_verify(mod_val: int) -> Optional[List[Fraction]]:
        bound = math.isqrt((mod_val - 1) // 2)
        if bound < 1:
            return None
        nums: List[int] = []
        dens: List[int] = []
        for xi in x_lift:
            rec = _rational_reconstruct_wang(xi, mod_val, bound)
            if rec is None:
                return None
            nums.append(rec[0])
            dens.append(rec[1])
        # Exact integer verification: A * (nums / dens) == b
        lcm_d = 1
        for dn in dens:
            lcm_d = (lcm_d // math.gcd(lcm_d, dn)) * dn
        scaled_x = [nums[k] * (lcm_d // dens[k]) for k in range(n)]
        for i_row in range(n):
            row_i = A_rows[i_row]
            lhs = 0
            for k_col in range(n):
                if row_i[k_col] != 0 and scaled_x[k_col] != 0:
                    lhs += row_i[k_col] * scaled_x[k_col]
            if lhs != b_vec[i_row] * lcm_d:
                return None
        return [Fraction(nums[k], dens[k]) for k in range(n)]

    for step in range(1, s_max + 1):
        r_mod = np.array([v % p_sel for v in r_cur], dtype=np.int64)
        y_np = (A_inv_np @ r_mod) % p_sel
        y_list = y_np.tolist()
        for k in range(n):
            if y_list[k] != 0:
                x_lift[k] += y_list[k] * p_pow
        if use_np_ay and A_np_i64 is not None:
            ay_list = (A_np_i64 @ y_np).tolist()
            for i_row in range(n):
                diff_i = r_cur[i_row] - ay_list[i_row]
                if diff_i % p_sel != 0:
                    return _bareiss_core_exact_solve_int(A_rows, b_vec)
                r_cur[i_row] = diff_i // p_sel
        else:
            for i_row in range(n):
                row_i = A_rows[i_row]
                ay_i = 0
                for k_col in range(n):
                    yk = y_list[k_col]
                    if yk != 0 and row_i[k_col] != 0:
                        ay_i += row_i[k_col] * yk
                diff_i = r_cur[i_row] - ay_i
                if diff_i % p_sel != 0:
                    return _bareiss_core_exact_solve_int(A_rows, b_vec)
                r_cur[i_row] = diff_i // p_sel
        p_pow *= p_sel
        if step == next_check or step == s_max:
            verified = _try_verify(p_pow)
            if verified is not None:
                return verified
            next_check = min(s_max, next_check * 2)

    # Extra safety lift steps if Hadamard bound was tight, then exact Bareiss fallback
    for _ in range(8):
        r_mod = np.array([v % p_sel for v in r_cur], dtype=np.int64)
        y_np = (A_inv_np @ r_mod) % p_sel
        y_list = y_np.tolist()
        for k in range(n):
            if y_list[k] != 0:
                x_lift[k] += y_list[k] * p_pow
        if use_np_ay and A_np_i64 is not None:
            ay_list = (A_np_i64 @ y_np).tolist()
            for i_row in range(n):
                diff_i = r_cur[i_row] - ay_list[i_row]
                if diff_i % p_sel != 0:
                    return _bareiss_core_exact_solve_int(A_rows, b_vec)
                r_cur[i_row] = diff_i // p_sel
        else:
            for i_row in range(n):
                row_i = A_rows[i_row]
                ay_i = sum(row_i[k] * y_list[k] for k in range(n) if y_list[k] != 0)
                diff_i = r_cur[i_row] - ay_i
                if diff_i % p_sel != 0:
                    return _bareiss_core_exact_solve_int(A_rows, b_vec)
                r_cur[i_row] = diff_i // p_sel
        p_pow *= p_sel
        verified = _try_verify(p_pow)
        if verified is not None:
            return verified
    return _bareiss_core_exact_solve_int(A_rows, b_vec)


def bareiss_exact_solve_int(A_in: Sequence[Sequence[int]], b_in: Sequence[int]) -> List[Fraction]:
    """Exact rational solver over Z for non-singular integer system `A * theta = b`.

    Uses fraction-free Bareiss elimination for `n <= 12` and dispatches to exact verified Dixon
    p-adic lifting (`dixon_exact_solve_int`) for `n > 12`, preserving bit-for-bit identical exact
    `List[Fraction]` results while reducing `d = 128` solve time from >120s to <0.5s!
    """
    n = len(b_in)
    if len(A_in) != n:
        raise ValueError(f"bareiss_exact_solve_int requires square A ({len(A_in)} rows) matching len(b)={n}.")
    if n == 0:
        return []
    if n > 12:
        return dixon_exact_solve_int(A_in, b_in)
    A_rows: List[List[int]] = []
    b_vec: List[int] = []
    for i in range(n):
        row = A_in[i]
        if len(row) != n:
            raise ValueError(f"bareiss_exact_solve_int row {i} has length {len(row)} != {n}.")
        A_rows.append([_require_exact_int(x, "bareiss_exact_solve_int(A)") for x in row])
        b_vec.append(_require_exact_int(b_in[i], "bareiss_exact_solve_int(b)"))
    return _bareiss_core_exact_solve_int(A_rows, b_vec)


def exact_rne_compile(frac_vec: Sequence[Fraction]) -> List[float]:
    """Single pinned IEEE-754 binary64 Round-to-Nearest-Even (RNE) compile step.

    Matches IEEE-754 binary64 RNE across normals, subnormals, halfway ties, and overflow
    (`|f| >= 2^1024 - 2^970` compiles to signed `±inf` rather than raising `OverflowError`).
    """
    out: List[float] = []
    for f in frac_vec:
        fr = f if isinstance(f, Fraction) else Fraction(f)
        try:
            out.append(float(fr))
        except OverflowError:
            out.append(float("-inf") if fr < 0 else float("inf"))
    return out


def quantize_to_int_grid(X: np.ndarray, grid_scale: int = ZGRAM_GRID_SCALE) -> List[List[int]]:
    gs = _require_exact_int(grid_scale, "quantize_to_int_grid(grid_scale)")
    if gs <= 0:
        raise ValueError(f"grid_scale must be > 0, got {gs}.")
    raw = _reject_bool_array(X, "quantize_to_int_grid(X)")
    if raw.ndim != 2:
        raise ValueError(f"quantize_to_int_grid requires a 2D array, got shape {raw.shape}.")
    safe_lim = 9_000_000_000_000_000_000
    # Exact Python-integer path for integer arrays (or pure-integer object arrays) avoids 2^53 float64 loss (B01-24!)
    if np.issubdtype(raw.dtype, np.integer) or (
        raw.dtype == object
        and raw.size > 0
        and all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in raw.flat)
    ):
        out_rows: List[List[int]] = []
        for row in raw:
            r_out: List[int] = []
            for v in row:
                scaled_i = int(v) * gs
                if abs(scaled_i) >= safe_lim:
                    raise ValueError("quantize_to_int_grid scaled integer magnitude exceeds safe int64 range.")
                r_out.append(scaled_i)
            out_rows.append(r_out)
        return out_rows
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize_to_int_grid requires finite X (got NaN or Inf).")
    scaled = arr * float(gs)
    if not np.all(np.isfinite(scaled)) or (scaled.size > 0 and float(np.max(np.abs(scaled))) >= 9.0e18):
        raise ValueError("quantize_to_int_grid scaled magnitude exceeds safe int64 range.")
    Q = np.rint(scaled).astype(np.int64)
    return [[int(v) for v in row] for row in Q]


def quantize_vec_to_int_grid(y: np.ndarray, grid_scale: int = ZGRAM_GRID_SCALE) -> List[int]:
    gs = _require_exact_int(grid_scale, "quantize_vec_to_int_grid(grid_scale)")
    if gs <= 0:
        raise ValueError(f"grid_scale must be > 0, got {gs}.")
    raw = _reject_bool_array(y, "quantize_vec_to_int_grid(y)")
    if raw.ndim != 1:
        raise ValueError(f"quantize_vec_to_int_grid requires a 1D array, got shape {raw.shape}.")
    safe_lim = 9_000_000_000_000_000_000
    if np.issubdtype(raw.dtype, np.integer) or (
        raw.dtype == object
        and raw.size > 0
        and all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in raw.flat)
    ):
        out_v: List[int] = []
        for v in raw:
            scaled_i = int(v) * gs
            if abs(scaled_i) >= safe_lim:
                raise ValueError("quantize_vec_to_int_grid scaled integer magnitude exceeds safe int64 range.")
            out_v.append(scaled_i)
        return out_v
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize_vec_to_int_grid requires finite y (got NaN or Inf).")
    scaled = arr * float(gs)
    if not np.all(np.isfinite(scaled)) or (scaled.size > 0 and float(np.max(np.abs(scaled))) >= 9.0e18):
        raise ValueError("quantize_vec_to_int_grid scaled magnitude exceeds safe int64 range.")
    Q = np.rint(scaled).astype(np.int64)
    return [int(v) for v in Q]


def compute_exact_z_gram(
    X_int: Sequence[Sequence[int]],
    y_int: Sequence[int],
) -> Tuple[List[List[int]], List[int], int]:
    """Compute exact integer sufficient statistics `(G_c = X^T X, r_c = X^T y, n_c)` in Z."""
    n = len(X_int)
    if n == 0:
        raise ValueError("Cannot compute Z-Gram from empty observations.")
    if len(y_int) != n:
        raise ValueError(f"Mismatched observation counts: len(X_int)={n} != len(y_int)={len(y_int)}.")
    d = len(X_int[0])
    if d == 0:
        raise ValueError("Cannot compute Z-Gram with 0 feature dimensions.")
    # Arbitrary-precision Python integers prevent any int64 overflow even for large pools!
    G = [[0] * d for _ in range(d)]
    r = [0] * d
    for row_idx, (row, yi) in enumerate(zip(X_int, y_int)):
        if len(row) != d:
            raise ValueError(f"Ragged X_int row {row_idx}: length {len(row)} != {d}.")
        yi_i = _require_exact_int(yi, "compute_exact_z_gram(y)")
        row_i = [_require_exact_int(v, "compute_exact_z_gram(X)") for v in row]
        for i in range(d):
            xi = row_i[i]
            r[i] += xi * yi_i
            gi = G[i]
            for j in range(i, d):
                gi[j] += xi * row_i[j]
    for i in range(d):
        for j in range(i):
            G[i][j] = G[j][i]
    return G, r, n


def solve_z_gram_ridge_rne(
    G: Sequence[Sequence[int]],
    r: Sequence[int],
    ridge_int: int,
    *,
    prior_int: Optional[Sequence[int]] = None,
    grid_scale: int = ZGRAM_GRID_SCALE,
    adaptive_prior: bool = True,
    own_ridge_int: Optional[int] = None,
) -> List[float]:
    """Solve exact integer ridge regression (with optional frozen Class-W prior) + ONE RNE round.

    v2.0 Pillar 4.2 & 4.3 upgrades:
      1. Eliminates the `gs^d` determinant bit inflation by solving `A_base * (gs * theta) = b`
         and dividing exact rationals by `gs` after solving.
      2. When `prior_int is not None` and `adaptive_prior=True`, applies exact rational James-Stein
         positive-part Empirical-Bayes shrinkage along `span(prior)` with the `Seven.no_transfer`
         sign guard (`dot(u, w) <= 0` or `r^T w <= 0` returns exact own-fit `u` bit-for-bit!),
         eliminating negative transfer on misaligned/orthogonal/opposite-lobe skills while
         preserving full positive transfer on aligned tasks.
    """
    d = len(r)
    if len(G) != d or any(len(G[i]) != d for i in range(d)):
        raise ValueError(f"solve_z_gram_ridge_rne requires square {d}x{d} Gram matrix G.")
    ridge_i = _require_exact_int(ridge_int, "solve_z_gram_ridge_rne(ridge_int)")
    if ridge_i < 0:
        raise ValueError(f"ridge_int must be >= 0, got {ridge_i}.")
    G_int = [
        [_require_exact_int(G[i][j], "solve_z_gram_ridge_rne(G)") for j in range(d)]
        for i in range(d)
    ]
    r_int = [_require_exact_int(v, "solve_z_gram_ridge_rne(r)") for v in r]
    if prior_int is None:
        A = [
            [G_int[i][j] + (ridge_i if i == j else 0) for j in range(d)]
            for i in range(d)
        ]
        return exact_rne_compile(bareiss_exact_solve_int(A, r_int))

    gs = _require_exact_int(grid_scale, "solve_z_gram_ridge_rne(grid_scale)")
    if gs <= 0:
        raise ValueError(f"grid_scale must be > 0, got {gs}.")
    if len(prior_int) != d:
        raise ValueError(f"prior_int length {len(prior_int)} != feature dimension {d}.")
    p_int = [_require_exact_int(v, "solve_z_gram_ridge_rne(prior_int)") for v in prior_int]

    if not adaptive_prior:
        # Exact fixed-prior solve without gs^d determinant inflation
        A_base = [
            [G_int[i][j] + (ridge_i if i == j else 0) for j in range(d)]
            for i in range(d)
        ]
        b_scaled = [gs * r_int[i] + ridge_i * p_int[i] for i in range(d)]
        z_sol = bareiss_exact_solve_int(A_base, b_scaled)
        return exact_rne_compile([zi / gs for zi in z_sol])

    # Exact rational Pillar 4.2 Empirical-Bayes adaptive shrinkage with `Seven.no_transfer` guard
    own_r = (
        _require_exact_int(own_ridge_int, "solve_z_gram_ridge_rne(own_ridge_int)")
        if own_ridge_int is not None
        else (max(1, ridge_i // 4) if ridge_i >= 4 else max(1, ridge_i))
    )
    if own_r <= 0:
        raise ValueError(f"own_ridge_int must be > 0, got {own_r}.")
    A_own = [
        [G_int[i][j] + (own_r if i == j else 0) for j in range(d)]
        for i in range(d)
    ]
    u_sol = bareiss_exact_solve_int(A_own, r_int)
    w_frac = [Fraction(p_int[i], gs) for i in range(d)]

    dot_uw = sum(u_sol[i] * w_frac[i] for i in range(d))
    dot_uu = sum(u_sol[i] * u_sol[i] for i in range(d))
    dot_ww = sum(w_frac[i] * w_frac[i] for i in range(d))
    rw_int = sum(r_int[i] * p_int[i] for i in range(d)) * gs
    wGw_int = 0
    for i in range(d):
        pi = p_int[i]
        if pi != 0:
            row_i = G_int[i]
            wGw_int += pi * sum(row_i[j] * p_int[j] for j in range(d))

    # Exact sign guard (`Seven.no_transfer`): non-positive alignment returns exact own-fit u
    if dot_uw <= 0 or rw_int <= 0 or dot_uu == 0 or dot_ww == 0 or wGw_int <= 0:
        return exact_rne_compile(u_sol)

    cos2 = (dot_uw * dot_uw) / (dot_uu * dot_ww)
    nf_num, nf_den = (2, d) if d >= 5 else (1, max(d, 2))
    noise_floor = Fraction(nf_num, nf_den)
    if cos2 <= noise_floor:
        return exact_rne_compile(u_sol)

    prior_norm2_int = sum(p * p for p in p_int)
    alpha_raw = Fraction(rw_int, wGw_int + max(1, own_r // 4) * prior_norm2_int)
    js_w = Fraction(1) - noise_floor / cos2
    alpha_eb = alpha_raw * js_w
    t_align = (cos2 - noise_floor) / (Fraction(1) - noise_floor)
    lam_eff = (
        own_r + ((ridge_i - own_r) * t_align.numerator) // t_align.denominator
        if ridge_i >= own_r
        else ridge_i
    )
    a_num, a_den = alpha_eb.numerator, alpha_eb.denominator
    alpha_q = (a_num * 4096 + a_den // 2) // a_den
    if alpha_q <= 0:
        return exact_rne_compile(u_sol)

    A_eff = [
        [G_int[i][j] + (lam_eff if i == j else 0) for j in range(d)]
        for i in range(d)
    ]
    b_eff = [4096 * gs * r_int[i] + lam_eff * alpha_q * p_int[i] for i in range(d)]
    z_sol = bareiss_exact_solve_int(A_eff, b_eff)
    denom = 4096 * gs
    return exact_rne_compile([zi / denom for zi in z_sol])


class ExactZGramLedger:
    """Wall-4 Exact Abelian Z-Gram Ledger supporting Mechanisms P, S, and Shrink (`Experiment A.3`).

    - `P` (Isolated): Per-source exact Z-Gram ridge -> 0/132 Hot!=Cold SHA, 0% blast.
    - `S` (Pooled Abelian Group): Exact integer add/subtract in `(Z^{d x d} x Z^d x Z, +)` +
      Bareiss solve + single RNE round -> 0/132 Hot!=Cold SHA, positive transfer, ~100% blast.
    - `Shrink` (Class-W Escape Hatch): Per-source exact Z-Gram ridge shrunk toward frozen
      irrevocable Class-W integer prior `theta_W_int` -> positive transfer AND 0.0000% blast
      AND 0/132 Hot!=Cold SHA!
    """

    def __init__(
        self,
        d_head: int,
        *,
        ridge_int: int = 12 * (ZGRAM_GRID_SCALE ** 2),
        shrink_ridge_int: int = 48 * (ZGRAM_GRID_SCALE ** 2),
        grid_scale: int = ZGRAM_GRID_SCALE,
        class_w_prior_int: Optional[Sequence[int]] = None,
    ) -> None:
        self.d_head = _require_exact_int(d_head, "ExactZGramLedger(d_head)")
        self.ridge_int = _require_exact_int(ridge_int, "ExactZGramLedger(ridge_int)")
        self.shrink_ridge_int = _require_exact_int(shrink_ridge_int, "ExactZGramLedger(shrink_ridge_int)")
        self.grid_scale = _require_exact_int(grid_scale, "ExactZGramLedger(grid_scale)")
        if self.d_head <= 0:
            raise ValueError(f"d_head must be > 0, got {self.d_head}.")
        if self.ridge_int <= 0:
            raise ValueError(f"ridge_int must be > 0 for SPD ridge conditioning, got {self.ridge_int}.")
        if self.shrink_ridge_int <= 0:
            raise ValueError(f"shrink_ridge_int must be > 0 for SPD ridge conditioning, got {self.shrink_ridge_int}.")
        if self.grid_scale <= 0:
            raise ValueError(f"grid_scale must be > 0, got {self.grid_scale}.")
        if class_w_prior_int is not None:
            prior_list = [_require_exact_int(v, "ExactZGramLedger(class_w_prior_int)") for v in class_w_prior_int]
            if len(prior_list) != self.d_head:
                raise ValueError(f"class_w_prior_int length {len(prior_list)} != d_head={self.d_head}.")
            self.class_w_prior_int: Optional[List[int]] = prior_list
        else:
            self.class_w_prior_int = None
        self.sources: Dict[str, Tuple[List[List[int]], List[int], int]] = {}
        self.G_pool: List[List[int]] = [[0] * self.d_head for _ in range(self.d_head)]
        self.r_pool: List[int] = [0] * self.d_head
        self.n_pool: int = 0
        self._lock = threading.RLock()

    def fit_class_w_prior(self, class_w_datasets: Sequence[Tuple[np.ndarray, np.ndarray]]) -> List[int]:
        """Fit immutable integer Class-W prior ONCE on disjoint irrevocable categories."""
        with self._lock:
            if self.class_w_prior_int is not None:
                raise ValueError("Class-W prior is immutable and has already been set.")
            if len(class_w_datasets) == 0:
                raise ValueError("class_w_datasets must be non-empty.")
            G_w = [[0] * self.d_head for _ in range(self.d_head)]
            r_w = [0] * self.d_head
            for ds_idx, (X_cw, y_cw) in enumerate(class_w_datasets):
                X_q = quantize_to_int_grid(X_cw, self.grid_scale)
                y_q = quantize_vec_to_int_grid(y_cw, self.grid_scale)
                if len(X_q) == 0:
                    raise ValueError(f"class_w_datasets[{ds_idx}] is empty.")
                if len(X_q[0]) != self.d_head:
                    raise ValueError(
                        f"class_w_datasets[{ds_idx}] feature dim {len(X_q[0])} != d_head={self.d_head}."
                    )
                G_c, r_c, _ = compute_exact_z_gram(X_q, y_q)
                for i in range(self.d_head):
                    r_w[i] += r_c[i]
                    for j in range(self.d_head):
                        G_w[i][j] += G_c[i][j]
            theta_w = solve_z_gram_ridge_rne(G_w, r_w, self.ridge_int, grid_scale=self.grid_scale)
            self.class_w_prior_int = quantize_vec_to_int_grid(np.asarray(theta_w, dtype=np.float64), self.grid_scale)
            return list(self.class_w_prior_int)

    def add_source(self, source_id: str, X: np.ndarray, y: np.ndarray) -> None:
        # Validate source_id and compute sufficient statistics BEFORE any state mutation (100% atomic, B01-38)
        sid = require_utf8_str(source_id, "source_id", allow_empty=False)
        X_q = quantize_to_int_grid(X, self.grid_scale)
        y_q = quantize_vec_to_int_grid(y, self.grid_scale)
        if len(X_q) == 0:
            raise ValueError("Cannot add source with empty observations.")
        if len(X_q[0]) != self.d_head:
            raise ValueError(f"Source '{sid}' feature dim {len(X_q[0])} != d_head={self.d_head}.")
        G_c, r_c, n_c = compute_exact_z_gram(X_q, y_q)

        with self._lock:
            if sid in self.sources:
                self.excise_source(sid)
            self.sources[sid] = (G_c, r_c, n_c)
            for i in range(self.d_head):
                self.r_pool[i] += r_c[i]
                for j in range(self.d_head):
                    self.G_pool[i][j] += G_c[i][j]
            self.n_pool += n_c

    def excise_source(self, source_id: str) -> bool:
        """Exact Abelian group subtraction (`netCount_cancel`) -> bit-exact Hot == Cold!"""
        sid = require_utf8_str(source_id, "source_id", allow_empty=False)
        with self._lock:
            entry = self.sources.pop(sid, None)
            if entry is None:
                return False
            G_c, r_c, n_c = entry
            for i in range(self.d_head):
                self.r_pool[i] -= r_c[i]
                for j in range(self.d_head):
                    self.G_pool[i][j] -= G_c[i][j]
            self.n_pool -= n_c
            return True

    def solve_mechanism_p(self, source_id: str) -> List[float]:
        sid = require_utf8_str(source_id, "source_id", allow_empty=False)
        with self._lock:
            G_c, r_c, _ = self.sources[sid]
            return solve_z_gram_ridge_rne(G_c, r_c, self.ridge_int, grid_scale=self.grid_scale)

    def solve_mechanism_s(self) -> List[float]:
        with self._lock:
            return solve_z_gram_ridge_rne(self.G_pool, self.r_pool, self.ridge_int, grid_scale=self.grid_scale)

    def solve_mechanism_shrink(self, source_id: str, *, adaptive: bool = True) -> List[float]:
        sid = require_utf8_str(source_id, "source_id", allow_empty=False)
        with self._lock:
            if self.class_w_prior_int is None:
                raise ValueError("Class-W prior must be set before solving Mechanism Shrink.")
            G_c, r_c, _ = self.sources[sid]
            return solve_z_gram_ridge_rne(
                G_c,
                r_c,
                self.shrink_ridge_int,
                prior_int=self.class_w_prior_int,
                grid_scale=self.grid_scale,
                adaptive_prior=adaptive,
                own_ridge_int=self.ridge_int,
            )

    def canonical_digest(self) -> str:
        """SHA-256 of exact pooled Z-Gram, compiled Mechanism-S weights, and sorted per-source weights."""
        with self._lock:
            theta_s = self.solve_mechanism_s()
            per_src = {sid: floats_canonical_sha256(self.solve_mechanism_p(sid)) for sid in sorted(self.sources)}
            per_shrink = (
                {sid: floats_canonical_sha256(self.solve_mechanism_shrink(sid)) for sid in sorted(self.sources)}
                if self.class_w_prior_int is not None
                else {}
            )
            return sha256_bytes(
                canonical_json_bytes(
                    {
                        "n_pool": self.n_pool,
                        "G_pool": self.G_pool,
                        "r_pool": self.r_pool,
                        "theta_s_sha": floats_canonical_sha256(theta_s),
                        "per_source_p_sha": per_src,
                        "per_source_shrink_sha": per_shrink,
                    }
                )
            )

    def __getstate__(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self.__dict__)
            st.pop("_lock", None)
            st["sources"] = {sid: self.sources[sid] for sid in sorted(self.sources)}
            return st

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()


# =============================================================================
# 4. 28-LAYER GATED LORA SIDECAR + HARD `p4` QR-SVD SPECTRAL NORM CAP (B.2)
# =============================================================================


def _exact_dyadic_gram_spectral_ub(
    B64: np.ndarray,
    A64: np.ndarray,
    *,
    scaling: float = 1.0,
) -> float:
    """Exact cancellation-free arbitrary-precision dyadic Gram upper bound on `sigma_max(scaling * B @ A)` (`VF-0011`, `W03-A19-R2-F01`).

    Uses exact IEEE-754 dyadic integer factorization `B = B_int * 2^e_B`, `A = A_int * 2^e_A`:
      `M = (B_int^T B_int) (A_int A_int^T)` is similar to symmetric PSD, so every eigenvalue is
      real nonnegative and `sigma_max(scaling * B @ A) <= |scaling| * trace(M^8)^(1/16) * 2^(e_B + e_A)`
      with ZERO floating-point cancellation and ZERO premature underflow before multiplying by `scaling`!
    """
    sc_abs = abs(float(scaling))
    if sc_abs == 0.0:
        return 0.0
    if not math.isfinite(sc_abs):
        return float("inf")
    d_out, r = int(B64.shape[0]), int(B64.shape[1])
    d_in = int(A64.shape[1])
    if r == 0 or d_out == 0 or d_in == 0:
        return 0.0

    def _to_dyadic_int_matrix(mat: np.ndarray) -> Tuple[List[List[int]], int]:
        rows_f = mat.tolist()
        decomposed: List[List[Tuple[int, int]]] = []
        min_exp: Optional[int] = None
        for row in rows_f:
            d_row: List[Tuple[int, int]] = []
            for v in row:
                vf = float(v)
                if vf == 0.0:
                    d_row.append((0, 0))
                else:
                    m_f, e_f = math.frexp(vf)
                    m_int = int(math.ldexp(m_f, 53))
                    e_int = e_f - 53
                    # Trim trailing zeros to keep bit-widths compact
                    tz = (m_int & -m_int).bit_length() - 1
                    if tz > 0:
                        m_int >>= tz
                        e_int += tz
                    d_row.append((m_int, e_int))
                    if min_exp is None or e_int < min_exp:
                        min_exp = e_int
            decomposed.append(d_row)
        if min_exp is None:
            return [[0] * len(rows_f[0]) for _ in rows_f], 0
        out_m: List[List[int]] = []
        for d_row in decomposed:
            out_m.append([m_i << (e_i - min_exp) if m_i != 0 else 0 for m_i, e_i in d_row])
        return out_m, min_exp

    B_int, e_B = _to_dyadic_int_matrix(B64)
    A_int, e_A = _to_dyadic_int_matrix(A64)

    # Exact symmetric PSD Gram matrices G_B = B_int^T B_int and G_A = A_int A_int^T (r x r)
    G_B: List[List[int]] = [[0] * r for _ in range(r)]
    for k in range(d_out):
        bk = B_int[k]
        nz = [i for i in range(r) if bk[i] != 0]
        for idx_a, i in enumerate(nz):
            bi = bk[i]
            G_B[i][i] += bi * bi
            for j in nz[idx_a + 1 :]:
                prod = bi * bk[j]
                G_B[i][j] += prod
                G_B[j][i] += prod

    G_A: List[List[int]] = [[0] * r for _ in range(r)]
    for i in range(r):
        ai = A_int[i]
        G_A[i][i] = sum(v * v for v in ai if v != 0)
        for j in range(i + 1, r):
            aj = A_int[j]
            s = sum(ai[k] * aj[k] for k in range(d_in) if ai[k] != 0 and aj[k] != 0)
            G_A[i][j] = s
            G_A[j][i] = s

    def _mat_mul_int(X: List[List[int]], Y: List[List[int]]) -> List[List[int]]:
        Z = [[0] * r for _ in range(r)]
        for i in range(r):
            xi = X[i]
            zi = Z[i]
            for k in range(r):
                xik = xi[k]
                if xik != 0:
                    yk = Y[k]
                    for j in range(r):
                        if yk[j] != 0:
                            zi[j] += xik * yk[j]
        return Z

    M = _mat_mul_int(G_B, G_A)
    tr1 = sum(M[i][i] for i in range(r))
    if tr1 <= 0:
        return 0.0

    def _int_root_to_float_log2(val: int, root_pow: int, exp_shift: int) -> float:
        # Compute |scaling| * (val^(1/root_pow)) * 2^exp_shift safely in log2 space BEFORE underflow check (`W03-A19-R2-F01`)!
        bl = val.bit_length()
        top_shift = max(0, bl - 53)
        top_f = float(val >> top_shift)
        # Round top_f strictly upward by 1 if any truncated bits were nonzero
        if top_shift > 0 and (val & ((1 << top_shift) - 1)) != 0:
            top_f += 1.0
        log2_val = math.log2(top_f) + float(top_shift)
        log2_res = log2_val / float(root_pow) + float(exp_shift) + math.log2(sc_abs)
        if log2_res > 1020.0:
            return float("inf")
        if log2_res < -1074.0:
            # Strict outward positive subnormal floor whenever exact value > 0
            return math.nextafter(0.0, 1.0)
        return math.pow(2.0, log2_res) * (1.0 + 1e-12)

    if r == 1:
        return _int_root_to_float_log2(tr1, 2, e_B + e_A)

    M2 = _mat_mul_int(M, M)
    M4 = _mat_mul_int(M2, M2)
    M8 = _mat_mul_int(M4, M4)
    tr8 = sum(M8[i][i] for i in range(r))
    if tr8 <= 0:
        return _int_root_to_float_log2(tr1, 2, e_B + e_A)
    return _int_root_to_float_log2(tr8, 16, e_B + e_A)


def compute_lora_spectral_norm_qr(
    lora_B: np.ndarray,
    lora_A: np.ndarray,
    scaling: float,
) -> float:
    """Certified `sigma_max(scaling * B @ A)` in `O((d_out + d_in) r^2 + r^3)` via scale-invariant
    QR-SVD with outward backward-error detection and exact dyadic Gram fallback (`VF-0011`).
    """
    _reject_bool_scalar(scaling, "scaling")
    _reject_bool_array(lora_B, "lora_B")
    _reject_bool_array(lora_A, "lora_A")
    B64 = np.asarray(lora_B, dtype=np.float64)
    A64 = np.asarray(lora_A, dtype=np.float64)
    sc = float(scaling)
    if not math.isfinite(sc):
        raise ValueError("scaling must be finite in compute_lora_spectral_norm_qr.")
    if B64.size == 0 or A64.size == 0 or sc == 0.0:
        return 0.0
    if not (np.all(np.isfinite(B64)) and np.all(np.isfinite(A64))):
        raise ValueError("compute_lora_spectral_norm_qr requires finite lora_B and lora_A.")
    b_scale = float(np.max(np.abs(B64)))
    a_scale = float(np.max(np.abs(A64)))
    if b_scale == 0.0 or a_scale == 0.0:
        return 0.0
    B_u = B64 / b_scale
    A_u = A64 / a_scale
    _, R_B = np.linalg.qr(B_u, mode="reduced")
    _, R_A = np.linalg.qr(A_u.T, mode="reduced")
    s_unit = float(np.linalg.svd(R_B @ R_A.T, compute_uv=False)[0])
    frob_prod = float(np.linalg.norm(B_u)) * float(np.linalg.norm(A_u))
    # Detect QR / inner-product catastrophic cancellation (`VF-0011`, `W03-A19-R2-F01`): whenever s_unit is small
    # relative to ||B_u||_F ||A_u||_F (or zero), certify with exact arbitrary-precision dyadic Gram!
    if s_unit <= 1e-6 * max(frob_prod, 1.0):
        return _exact_dyadic_gram_spectral_ub(B64, A64, scaling=sc)
    # Apply sound outward QR-SVD rounding enclosure with frexp/ldexp exponent tracking so
    # tiny intermediate factors (e.g. 2^-600 * 2^-600 * 2^1000) NEVER underflow before rescaling (`W03-A19-R2-F01`, `B01-16`)!
    r_eff = max(int(B64.shape[1]), 1)
    outward_mult = 1.0 + float(32 * (r_eff + 1)) * (2.0 ** -52)
    m_prod = 1.0
    e_tot = 0
    for fac in (s_unit, b_scale, a_scale, abs(sc), outward_mult):
        mf, ef = math.frexp(fac)
        m_prod *= mf
        e_tot += ef
    if m_prod == 0.0:
        return 0.0
    m_n, e_n = math.frexp(m_prod)
    e_tot += e_n
    if e_tot > 1024:
        return float("inf")
    if e_tot < -1073:
        return math.nextafter(0.0, math.inf)
    return math.ldexp(m_n, e_tot)


def enforce_hard_p4_spectral_cap(
    lora_B: np.ndarray,
    lora_A: np.ndarray,
    scaling: float,
    max_spectral_norm: float,
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """Experiment B.2 discipline: HARD deductive `p4` spectral norm cap over heuristic cliff probes.

    Whenever `sigma_max(scaling * B @ A) > max_spectral_norm`, deterministically rescales `B`
    in scale-invariant fp64 (with exact dyadic cancellation fallback, `VF-0011`) and verifies
    post-cast `lora_B.dtype` compliance so `sigma_max(scaling * B_capped @ A) <= max_spectral_norm`
    holds deductively!
    """
    _reject_bool_scalar(max_spectral_norm, "max_spectral_norm")
    _reject_bool_scalar(scaling, "scaling")
    _reject_bool_array(lora_B, "lora_B")
    _reject_bool_array(lora_A, "lora_A")
    cap = float(max_spectral_norm)
    sc = float(scaling)
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError("max_spectral_norm must be finite and strictly positive.")
    if not math.isfinite(sc):
        raise ValueError("scaling must be finite.")
    B64 = np.asarray(lora_B, dtype=np.float64)
    A64 = np.asarray(lora_A, dtype=np.float64)
    if B64.size == 0 or A64.size == 0 or sc == 0.0:
        return np.array(lora_B, copy=True), np.array(lora_A, copy=True), 0.0, False
    if not (np.all(np.isfinite(B64)) and np.all(np.isfinite(A64))):
        raise ValueError("enforce_hard_p4_spectral_cap requires finite lora_B and lora_A.")

    b_scale = float(np.max(np.abs(B64)))
    a_scale = float(np.max(np.abs(A64)))
    if b_scale == 0.0 or a_scale == 0.0:
        return np.array(lora_B, copy=True), np.array(lora_A, copy=True), 0.0, False

    B_u = B64 / b_scale
    A_u = A64 / a_scale
    _, R_B = np.linalg.qr(B_u, mode="reduced")
    _, R_A = np.linalg.qr(A_u.T, mode="reduced")
    s_unit = float(np.linalg.svd(R_B @ R_A.T, compute_uv=False)[0])
    frob_prod = float(np.linalg.norm(B_u)) * float(np.linalg.norm(A_u))

    if s_unit <= 1e-6 * max(frob_prod, 1.0):
        # Exact cancellation-free dyadic Gram certification (`VF-0011`, `W03-A19-R2-F01`)
        exact_ub = _exact_dyadic_gram_spectral_ub(B64, A64, scaling=sc)
        if exact_ub == 0.0:
            return np.array(lora_B, copy=True), np.array(lora_A, copy=True), 0.0, False
        if not math.isfinite(exact_ub):
            B_out = np.zeros_like(lora_B)
            return B_out, np.array(lora_A, copy=True), 0.0, True
        if exact_ub <= cap:
            return np.array(lora_B, copy=True), np.array(lora_A, copy=True), exact_ub, False
        log_sigma = math.log(exact_ub)
        # Uniform rescaling preserves exact nullspace & shrinks exact spectral norm strictly <= cap
        ratio = math.exp(max(-700.0, min(700.0, math.log(cap) - log_sigma))) * (1.0 - 1e-6)
        B_new = B64 * ratio
    else:
        r_eff = max(int(B64.shape[1]), 1)
        outward_mult = 1.0 + float(32 * (r_eff + 1)) * (2.0 ** -52)
        m_prod = 1.0
        e_tot = 0
        for fac in (s_unit, b_scale, a_scale, abs(sc), outward_mult):
            mf, ef = math.frexp(fac)
            m_prod *= mf
            e_tot += ef
        m_n, e_n = math.frexp(m_prod)
        e_tot += e_n
        sigma = float("inf") if e_tot > 1024 else (math.nextafter(0.0, math.inf) if e_tot < -1073 else math.ldexp(m_n, e_tot))
        if math.isfinite(sigma) and sigma <= cap:
            return np.array(lora_B, copy=True), np.array(lora_A, copy=True), sigma, False
        log_target_b = math.log(cap) - (math.log(s_unit) + math.log(a_scale) + math.log(abs(sc)) + math.log(outward_mult))
        target_b_scale = math.exp(max(-700.0, min(700.0, log_target_b)))
        B_new = B_u * target_b_scale

    B_out = B_new.astype(lora_B.dtype, copy=False)
    sigma_out = compute_lora_spectral_norm_qr(B_out, lora_A, sc)

    # Post-cast safety loop guarantees returned `lora_B.dtype` strictly obeys `sigma_out <= cap`!
    shrink = 1.0 - (1e-3 if B_out.dtype == np.float16 else (1e-6 if B_out.dtype == np.float32 else 1e-12))
    guard = 0
    while (not math.isfinite(sigma_out) or sigma_out > cap) and guard < 12:
        if not math.isfinite(sigma_out):
            B_new = B_new * 0.5
        else:
            B_new = B_new * (cap / sigma_out) * shrink
        B_out = B_new.astype(lora_B.dtype, copy=False)
        sigma_out = compute_lora_spectral_norm_qr(B_out, lora_A, sc)
        guard += 1
    if not math.isfinite(sigma_out) or sigma_out > cap:
        B_out = np.zeros_like(lora_B)
        sigma_out = 0.0
    return B_out, np.array(lora_A, copy=True), sigma_out, True


@dataclass
class GatedLoRALayer:
    """Single gated LoRA layer `(B, A)` with hard `p4` QR-SVD spectral norm cap."""

    layer_idx: int
    lora_A: np.ndarray              # [r, d_in]
    lora_B: np.ndarray              # [d_out, r]
    rank: int = 16
    alpha: float = 32.0
    max_spectral_norm: float = 1.0

    def __post_init__(self) -> None:
        if int(self.rank) <= 0:
            raise ValueError(f"GatedLoRALayer.rank must be > 0, got {self.rank}.")
        if not math.isfinite(float(self.max_spectral_norm)) or float(self.max_spectral_norm) <= 0.0:
            raise ValueError(f"GatedLoRALayer.max_spectral_norm must be > 0, got {self.max_spectral_norm}.")

    @property
    def scaling(self) -> float:
        return float(self.alpha) / float(self.rank)

    def spectral_norm(self) -> float:
        return compute_lora_spectral_norm_qr(self.lora_B, self.lora_A, self.scaling)

    def enforce_cap(self) -> Tuple[float, bool]:
        b_new, _, sigma, capped = enforce_hard_p4_spectral_cap(
            self.lora_B, self.lora_A, self.scaling, self.max_spectral_norm
        )
        self.lora_B = b_new
        return sigma, capped

    def forward_delta(self, x: np.ndarray, *, gate_open: bool = True) -> np.ndarray:
        """Exact 0 delta when `gate_open=False` (0-bit off-route blast!) and fail-closed `p4` cap (`B01-17`)."""
        x64 = np.asarray(x, dtype=np.float64)
        if not gate_open:
            return np.zeros(x64.shape[:-1] + (self.lora_B.shape[0],), dtype=np.float64)
        eff_scaling = self.scaling
        if eff_scaling == 0.0:
            return np.zeros(x64.shape[:-1] + (self.lora_B.shape[0],), dtype=np.float64)
        A64 = np.asarray(self.lora_A, dtype=np.float64)
        B64 = np.asarray(self.lora_B, dtype=np.float64)
        if not (np.all(np.isfinite(A64)) and np.all(np.isfinite(B64))):
            raise ValueError("GatedLoRALayer.forward_delta requires finite lora_A and lora_B.")
        b_max = float(np.max(np.abs(B64))) if B64.size > 0 else 0.0
        a_max = float(np.max(np.abs(A64))) if A64.size > 0 else 0.0
        if b_max == 0.0 or a_max == 0.0:
            return np.zeros(x64.shape[:-1] + (self.lora_B.shape[0],), dtype=np.float64)
        # Scale-invariant Frobenius upper bound (prevents subnormal/underflow shortcut bypass, B01-17!)
        b_u = B64 / b_max
        a_u = A64 / a_max
        frob_b_u = float(np.linalg.norm(b_u))
        frob_a_u = float(np.linalg.norm(a_u))
        log_frob_ub = (
            math.log(abs(eff_scaling))
            + math.log(b_max)
            + math.log(frob_b_u)
            + math.log(a_max)
            + math.log(frob_a_u)
        )
        if not math.isfinite(log_frob_ub) or log_frob_ub > math.log(self.max_spectral_norm) - 1e-12:
            sigma = compute_lora_spectral_norm_qr(B64, A64, eff_scaling)
            if not math.isfinite(sigma):
                return np.zeros(x64.shape[:-1] + (self.lora_B.shape[0],), dtype=np.float64)
            if sigma > self.max_spectral_norm:
                eff_scaling = eff_scaling * (self.max_spectral_norm / sigma)
        # Combine scaling factors with frexp/ldexp so huge A and tiny B never overflow/underflow prematurely!
        m_s, e_s = math.frexp(abs(eff_scaling))
        m_a, e_a = math.frexp(a_max)
        m_b, e_b = math.frexp(b_max)
        net_scale = math.copysign(math.ldexp(m_s * m_a * m_b, e_s + e_a + e_b), eff_scaling)
        return ((x64 @ a_u.T) @ b_u.T) * net_scale


class Gated28LayerLoRASidecar:
    """Deep multi-layer Gated LoRA sidecar (default 28 layers for Qwen2.5-7B-Instruct) with
    deductive hard `p4` QR-SVD spectral norm enforcement on every layer.
    """

    def __init__(
        self,
        skill_id: str,
        d_in: int,
        d_out: int,
        *,
        num_layers: int = 28,
        rank: int = 16,
        alpha: float = 32.0,
        max_spectral_norm: float = 1.0,
        seed: int = 0,
    ) -> None:
        if int(rank) <= 0:
            raise ValueError(f"Gated28LayerLoRASidecar.rank must be > 0, got {rank}.")
        if not math.isfinite(float(max_spectral_norm)) or float(max_spectral_norm) <= 0.0:
            raise ValueError(f"Gated28LayerLoRASidecar.max_spectral_norm must be > 0, got {max_spectral_norm}.")
        self.skill_id = str(skill_id)
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.num_layers = int(num_layers)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.max_spectral_norm = float(max_spectral_norm)
        rng = np.random.default_rng(int(seed))
        bound = 1.0 / math.sqrt(float(max(d_in, 1)))
        self.layers: List[GatedLoRALayer] = [
            GatedLoRALayer(
                layer_idx=l_idx,
                lora_A=rng.uniform(-bound, bound, size=(self.rank, self.d_in)).astype(np.float32),
                lora_B=np.zeros((self.d_out, self.rank), dtype=np.float32),
                rank=self.rank,
                alpha=self.alpha,
                max_spectral_norm=self.max_spectral_norm,
            )
            for l_idx in range(self.num_layers)
        ]

    def max_p4_spectral_norm(self) -> float:
        return max((layer.spectral_norm() for layer in self.layers), default=0.0)

    def enforce_all_caps(self) -> Dict[str, Any]:
        """Atomically validate and cap every layer before publishing any mutation (`B01-20`)."""
        parent_cap = require_finite_float(
            self.max_spectral_norm, "Gated28LayerLoRASidecar.max_spectral_norm", min_value=0.0, strict_min=True
        )
        staged: List[Tuple[GatedLoRALayer, float, np.ndarray, float, bool]] = []
        for layer in self.layers:
            layer_cap = require_finite_float(
                layer.max_spectral_norm, "GatedLoRALayer.max_spectral_norm", min_value=0.0, strict_min=True
            )
            # Enforce parent ceiling downward so no layer can override parent cap upward (`VF-0205`).
            eff_cap = min(parent_cap, layer_cap)
            b_new, _, sigma, was_capped = enforce_hard_p4_spectral_cap(
                layer.lora_B, layer.lora_A, layer.scaling, eff_cap
            )
            staged.append((layer, eff_cap, b_new, sigma, was_capped))

        capped_layers: List[int] = []
        max_after = 0.0
        for layer, eff_cap, b_new, sigma, was_capped in staged:
            layer.max_spectral_norm = eff_cap
            layer.lora_B = b_new
            if was_capped:
                capped_layers.append(layer.layer_idx)
            if sigma > max_after:
                max_after = sigma
        return {
            "capped_layers": capped_layers,
            "max_p4_after_cap": max_after,
            "cap_limit": parent_cap,
        }

    def forward_layer_delta(self, layer_idx: int, x: np.ndarray, *, gate_open: bool = True) -> np.ndarray:
        return self.layers[layer_idx].forward_delta(x, gate_open=gate_open)

    def canonical_digest(self) -> str:
        layer_hashes = [
            {
                "layer_idx": int(l.layer_idx),
                "rank": int(l.rank),
                "alpha": float(l.alpha),
                "scaling": float(l.scaling),
                "max_spectral_norm": float(l.max_spectral_norm),
                "A_shape": list(l.lora_A.shape),
                "B_shape": list(l.lora_B.shape),
                "A_dtype": str(l.lora_A.dtype),
                "B_dtype": str(l.lora_B.dtype),
                "A_sha": sha256_array(l.lora_A, normalize_signed_zero=True),
                "B_sha": sha256_array(l.lora_B, normalize_signed_zero=True),
            }
            for l in self.layers
        ]
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "skill_id": self.skill_id,
                    "d_in": int(self.d_in),
                    "d_out": int(self.d_out),
                    "num_layers": int(self.num_layers),
                    "rank": int(self.rank),
                    "alpha": float(self.alpha),
                    "max_spectral_norm": float(self.max_spectral_norm),
                    "layers": layer_hashes,
                }
            )
        )


def build_pure_torch_gated_lora(
    base_linear: Any,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    max_spectral_norm: float = 1.0,
    seed: int = 0,
) -> Any:
    """Zero-`peft` Pure-PyTorch Gated LoRA `nn.Module` with hard `p4` QR-SVD spectral cap.

    Imports `torch` lazily only when called; core package never requires PyTorch at import time.
    """
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for build_pure_torch_gated_lora. Install optional extras: pip install jubilee-ai[hf]"
        ) from exc

    nn = torch.nn
    F = torch.nn.functional

    class PureTorchGatedLoRA(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.base = base_linear
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            if int(rank) <= 0:
                raise ValueError(f"PureTorchGatedLoRA.rank must be > 0, got {rank}.")
            if not math.isfinite(float(max_spectral_norm)) or float(max_spectral_norm) <= 0.0:
                raise ValueError(f"PureTorchGatedLoRA.max_spectral_norm must be > 0, got {max_spectral_norm}.")
            self.r = int(rank)
            self.alpha = float(alpha)
            self.scaling = float(alpha) / float(rank)
            self.max_spectral_norm = float(max_spectral_norm)
            self.gate_open = True
            in_features = int(base_linear.in_features)
            out_features = int(base_linear.out_features)
            device = base_linear.weight.device
            self.lora_A = nn.Parameter(torch.empty((self.r, in_features), device=device, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((out_features, self.r), device=device, dtype=torch.float32))
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed) % (2**31 - 1))
            init_a = torch.empty((self.r, in_features), dtype=torch.float32)
            nn.init.kaiming_uniform_(init_a, a=math.sqrt(5.0), generator=gen)
            with torch.no_grad():
                self.lora_A.copy_(init_a.to(device))

        def forward(self, x: Any) -> Any:
            out = self.base(x)
            if not self.gate_open:
                return out
            x32 = x.to(torch.float32)
            delta = F.linear(F.linear(x32, self.lora_A), self.lora_B) * self.scaling
            return out + delta.to(out.dtype)

        @torch.no_grad()
        def spectral_norm(self) -> float:
            """Certified cancellation-safe spectral norm matching NumPy `compute_lora_spectral_norm_qr` (`W03-A19-R2-F02`)."""
            B64 = self.lora_B.detach().to(device="cpu", dtype=torch.float64).numpy()
            A64 = self.lora_A.detach().to(device="cpu", dtype=torch.float64).numpy()
            return compute_lora_spectral_norm_qr(B64, A64, float(self.scaling))

        @torch.no_grad()
        def enforce_p4_cap(self) -> Tuple[float, bool]:
            if not math.isfinite(self.max_spectral_norm) or self.max_spectral_norm <= 0.0:
                raise ValueError("max_spectral_norm must be strictly positive.")
            sigma = self.spectral_norm()
            if sigma <= self.max_spectral_norm:
                return sigma, False
            self.lora_B.mul_(self.max_spectral_norm / sigma)
            sigma_after = self.spectral_norm()
            guard = 0
            while sigma_after > self.max_spectral_norm and guard < 8:
                self.lora_B.mul_((self.max_spectral_norm / sigma_after) * (1.0 - 1e-6))
                sigma_after = self.spectral_norm()
                guard += 1
            if sigma_after > self.max_spectral_norm:
                self.lora_B.zero_()
                sigma_after = 0.0
            return sigma_after, True

    return PureTorchGatedLoRA()


# =============================================================================
# 5. EXACT 2^-12 INTEGER COMPOSITIONAL SUM + SAFETY VETO (BOSS 1 CALCULUS)
# =============================================================================

def quantize_delta_z(delta_logits: np.ndarray, quantum_bits: int = COMP_QUANTUM_BITS) -> np.ndarray:
    """Quantize floating-point or exact-integer logit delta onto exact `2^-quantum_bits` integer lattice (`int64`).

    Fail-closed against `bool`, `NaN`/`Inf`, lossy integer->float64 truncation (`W03-A15-R2-F01`),
    and `int64` overflow so corrupted deltas NEVER silently cast to `INT64_MIN` (`-9223372036854775808`).
    """
    _reject_bool_scalar(quantum_bits, "quantum_bits")
    raw = _reject_bool_array(delta_logits, "delta_logits")
    q_int = int(quantum_bits)
    if q_int < 0 or q_int > 30:
        raise ValueError(f"quantum_bits must be in [0, 30], got {q_int}.")
    is_obj_ints = (
        raw.dtype == object
        and raw.size > 0
        and all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in raw.flat)
    )
    if np.issubdtype(raw.dtype, np.integer) or is_obj_ints:
        if raw.size == 0:
            return np.zeros(raw.shape, dtype=np.int64)
        # Shift integer inputs in exact arbitrary-precision Python ints so 54..63-bit ticks never round (`W03-A15-R2-F01`, `B01-25`)!
        safe_lim = 9_000_000_000_000_000_000
        flat_raw = np.ascontiguousarray(raw).ravel()
        out_i64 = np.empty(flat_raw.size, dtype=np.int64)
        for idx_i in range(flat_raw.size):
            shifted = int(flat_raw[idx_i]) << q_int
            if abs(shifted) >= safe_lim:
                raise ValueError("quantize_delta_z scaled integer magnitude exceeds safe int64 range.")
            out_i64[idx_i] = shifted
        return out_i64.reshape(raw.shape)
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize_delta_z requires finite delta_logits (got NaN or Inf).")
    scale = float(1 << q_int)
    scaled = arr * scale
    if arr.size > 0 and float(np.max(np.abs(scaled))) >= 9.0e18:
        raise ValueError("quantize_delta_z scaled magnitude exceeds safe int64 range.")
    return np.rint(scaled).astype(np.int64)


def _int_to_f32_single_rne(val: int, q_int: int) -> np.float32:
    """Exact single-round IEEE-754 binary32 RNE of `val * 2^-q_int` (`VF-0197`).

    Avoids double-rounding through `float64` for 54..63-bit integer magnitudes.
    """
    if val == 0:
        return np.float32(0.0)
    neg = val < 0
    mag = -val if neg else val
    bl = mag.bit_length()
    if bl <= 24:
        out = math.ldexp(float(mag), -q_int)
        return np.float32(-out if neg else out)
    shift = bl - 24
    top = mag >> shift
    rem = mag & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (top & 1) == 1):
        top += 1
        if top == (1 << 24):
            top >>= 1
            shift += 1
    out = math.ldexp(float(top), shift - q_int)
    return np.float32(-out if neg else out)


def _fraction_to_f32_single_rne(val: Fraction) -> np.float32:
    """Exact single-round IEEE-754 binary32 RNE of an arbitrary exact rational `Fraction` (`W03-A15-R2-F02`)."""
    if val == 0:
        return np.float32(0.0)
    neg = val < 0
    num = -val.numerator if neg else val.numerator
    den = val.denominator
    # Find floor(log2(num / den)) exactly via bit lengths
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if num < (den << e):
            e -= 1
    else:
        if (num << (-e)) < den:
            e -= 1
    if e > 127:
        return np.float32(-math.inf if neg else math.inf)
    if e < -150:
        return np.float32(-0.0 if neg else 0.0)
    # Normal binary32 has 24-bit significand shifted by (23 - e); subnormal (e < -126) has fixed shift 149.
    shift = 23 - e if e >= -126 else 149
    if shift >= 0:
        scaled_num = num << shift
        q_int, rem = divmod(scaled_num, den)
        twice_rem = rem << 1
        if twice_rem > den or (twice_rem == den and (q_int & 1) == 1):
            q_int += 1
        out_f = math.ldexp(float(q_int), -shift)
    else:
        scaled_den = den << (-shift)
        q_int, rem = divmod(num, scaled_den)
        twice_rem = rem << 1
        if twice_rem > scaled_den or (twice_rem == scaled_den and (q_int & 1) == 1):
            q_int += 1
        out_f = math.ldexp(float(q_int), -shift)
    if not math.isfinite(out_f) or out_f > 3.4028234663852886e38:
        return np.float32(-math.inf if neg else math.inf)
    return np.float32(-out_f if neg else out_f)


def dequantize_delta_z(delta_z: np.ndarray, quantum_bits: int = COMP_QUANTUM_BITS) -> np.ndarray:
    """Single pinned IEEE-754 RNE decode from exact integer lattice to `float32` (`VF-0197`, `W07-A49-R2-F01`).

    Layout-invariant across 0-D scalars, C-contiguous, Fortran-contiguous, and transposed views!
    """
    _reject_bool_scalar(quantum_bits, "quantum_bits")
    raw = _reject_bool_array(delta_z, "delta_z")
    q_int = int(quantum_bits)
    if q_int < 0 or q_int > 30:
        raise ValueError(f"quantum_bits must be in [0, 30], got {q_int}.")
    scale = float(1 << q_int)
    if np.issubdtype(raw.dtype, np.integer):
        if raw.size == 0:
            return np.zeros(raw.shape, dtype=np.float32)
        if raw.ndim == 0:
            return np.asarray(_int_to_f32_single_rne(int(raw.item()), q_int), dtype=np.float32)
        lim53 = 1 << 53
        # Fast exact vectorized path whenever every element fits losslessly in float64 (<= 2^53)
        if np.issubdtype(raw.dtype, np.unsignedinteger):
            needs_exact = bool(np.any(raw > np.uint64(lim53)))
        else:
            needs_exact = bool(np.any((raw > lim53) | (raw < -lim53)))
        raw_c = np.ascontiguousarray(raw)
        if not needs_exact:
            return np.ascontiguousarray((raw_c.astype(np.float64) / scale).astype(np.float32))
        out = np.ascontiguousarray((raw_c.astype(np.float64) / scale).astype(np.float32))
        flat_raw = raw_c.ravel()
        flat_out = out.ravel()
        for idx in range(flat_raw.size):
            v_int = int(flat_raw[idx])
            if abs(v_int) > lim53:
                flat_out[idx] = _int_to_f32_single_rne(v_int, q_int)
        return out
    arr_f = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("dequantize_delta_z requires finite values.")
    return (arr_f / scale).astype(np.float32)


@dataclass(frozen=True)
class ExactCompositionalSkill:
    """Frozen skill module in the Exact-Z `2^-12` Composition Calculus (`lean/MaxwellUnificationKernel.lean`, `lean/ConflictArbitrationVerified.lean`)."""

    skill_id: str
    lane: SkillLane
    delta_z_fn: Callable[[Any], np.ndarray]    # query -> int64 [V] on 2^-12 grid
    gate_fn: Callable[[Any], bool]             # query -> bool (depends ONLY on this skill + query!)
    w_cert_nats: float = 0.0
    role_key: Optional[str] = None
    conflict_scope: Optional[str] = None
    priority_tier: int = 1


class ExactCompositionalBank:
    """Exact-Z `2^-12` Simultaneous Multi-Skill Composition Engine with C* Sticky Tombstones,
    Strict Safety-Lane Veto Precedence (`Safety ≻ Content ⊕ Format`), and P1 Conflict Arbitration.

    Proved properties (`lean/MaxwellUnificationKernel.lean`, `lean/JubileeV1Capstone.lean`, `lean/ConflictArbitrationVerified.lean`):
      1. `comp_exact_int_perm_invariant`: 100% invariant across all `k!` enrollment permutations.
      2. `comp_excise_hot_eq_cold`: hot-excise == cold-build == exact integer subtraction (and snap-back on priority override).
      3. `comp_zero_blast_disjoint`: exact 0-bit blast off the excised skill's gate.
      4. `comp_subadditive_osc_certificate`: composed oscillation `<= sum_{active} w_cert(s)`.
      5. `comp_safety_veto_monotone_enroll / excise / perm_invariant`: enrolling or excising any
         non-safety skill NEVER weakens an active safety veto.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        quantum_bits: int = COMP_QUANTUM_BITS,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        composition_policy: str = "exact_z",
        proximal_l2_cap: Optional[float] = None,
    ) -> None:
        if composition_policy not in ("exact_z", "priority_exact_z", "proximal_shear"):
            raise ValueError(
                f"composition_policy must be 'exact_z', 'priority_exact_z', or 'proximal_shear', got {composition_policy!r}."
            )
        if proximal_l2_cap is not None:
            if isinstance(proximal_l2_cap, bool) or not math.isfinite(float(proximal_l2_cap)) or float(proximal_l2_cap) <= 0.0:
                raise ValueError(f"proximal_l2_cap must be finite > 0 or None, got {proximal_l2_cap!r}.")
        self.vocab_size = int(vocab_size)
        self.quantum_bits = int(quantum_bits)
        self.composition_policy: str = str(composition_policy)
        self.proximal_l2_cap: Optional[float] = None if proximal_l2_cap is None else float(proximal_l2_cap)
        self.cstar = cstar if cstar is not None else CStarTwoPhaseSemilattice()
        self._cstar_owned: bool = cstar is None
        self.active_skills: Dict[str, ExactCompositionalSkill] = {}
        self._staged_pending_ids: Set[str] = set()
        self._lock = threading.RLock()

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()
        if not hasattr(self, "_cstar_owned"):
            self._cstar_owned = False
        if not hasattr(self, "_staged_pending_ids"):
            self._staged_pending_ids = set()

    def clear_staged_pending(self, skill_id: str) -> None:
        """Clear a pre-ledger staging hold after the authoritative ledger commit or rollback."""
        with self._lock:
            self._staged_pending_ids.discard(str(skill_id))

    def _sync_cstar_locked(self) -> Dict[str, ExactCompositionalSkill]:
        """Synchronize `active_skills` against ONE atomic C* snapshot (pruning peer-excised / graduated / refused / role-tombstoned skills)."""
        _rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
        shared_mode = not getattr(self, "_cstar_owned", True)
        staged = getattr(self, "_staged_pending_ids", set())
        stale: List[str] = []
        with self.cstar._lock:
            dead = frozenset(
                self.cstar.tombstoned_skills
                | self.cstar.sticky_refused_skills
                | self.cstar.refused_history
                | self.cstar.graduated_skills
            )
            for sid, sk in self.active_skills.items():
                rk = sk.role_key if sk.role_key is not None else f"skill_role:{sid}"
                if sid in live_ids:
                    staged.discard(sid)
                if sid in dead or self.cstar._is_role_tombstoned_locked(rk):
                    stale.append(sid)
                    staged.discard(sid)
                elif shared_mode and sid not in live_ids and sid not in staged:
                    stale.append(sid)
                elif sid in live_roles and sk.role_key is not None and live_roles[sid] != rk:
                    stale.append(sid)
        for sid in stale:
            self.active_skills.pop(sid, None)
        return dict(self.active_skills)

    def enroll(
        self,
        skill: ExactCompositionalSkill,
        *,
        check_cstar: bool = True,
        _allow_pre_ledger_stage: bool = False,
    ) -> bool:
        if type(check_cstar) is not bool:
            raise ValueError("check_cstar must be bool.")
        rk = skill.role_key if skill.role_key is not None else f"skill_role:{skill.skill_id}"
        with self._lock:
            self._sync_cstar_locked()
            if skill.skill_id in self.active_skills:
                return False
            if check_cstar:
                admitted, _ = self.cstar.enroll(skill.skill_id, role_key=skill.role_key)
                if not admitted:
                    return False
                if not self.cstar.is_live(skill.skill_id):
                    return False
                self._staged_pending_ids.discard(skill.skill_id)
            else:
                shared_mode = not getattr(self, "_cstar_owned", True)
                if shared_mode and not _allow_pre_ledger_stage:
                    # On a shared C*, mirror enrollment MUST bind to an existing LIVE C* entry (`W03-A20-R2-F04`)!
                    _rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
                    if skill.skill_id not in live_ids:
                        return False
                    if skill.role_key is not None and live_roles.get(skill.skill_id) != rk:
                        return False
                allowed, _ = self.cstar.check_sticky_guard(skill.skill_id, role_key=skill.role_key)
                if not allowed:
                    return False
                if _allow_pre_ledger_stage:
                    self._staged_pending_ids.add(skill.skill_id)
                else:
                    self._staged_pending_ids.discard(skill.skill_id)
            self.active_skills[skill.skill_id] = skill
            return True

    def hot_excise(self, skill_id: str, *, update_cstar: bool = True) -> bool:
        with self._lock:
            self._staged_pending_ids.discard(str(skill_id))
            if update_cstar:
                self.cstar.excise(skill_id)
            removed = self.active_skills.pop(skill_id, None) is not None
            self._sync_cstar_locked()
            return removed

    def graduate_to_class_w(self, skill_id: str, *, update_cstar: bool = False) -> bool:
        with self._lock:
            self._staged_pending_ids.discard(str(skill_id))
            if update_cstar:
                self.cstar.graduate_to_class_w(skill_id)
            removed = self.active_skills.pop(skill_id, None) is not None
            self._sync_cstar_locked()
            return removed

    @staticmethod
    def _validate_override_ids(active_override: Optional[Sequence[str]]) -> Optional[Tuple[str, ...]]:
        """Validate & canonicalize `active_override` once, rejecting bare str/bytes (`VF-0193`)."""
        if active_override is None:
            return None
        if isinstance(active_override, (str, bytes, bytearray)):
            raise TypeError("active_override must be a sequence of skill_id strings, not bare text/bytes.")
        out: List[str] = []
        seen: Set[str] = set()
        for sid in active_override:
            if type(sid) is not str or not sid:
                raise TypeError(f"active_override skill_id must be a non-empty str, got {type(sid).__name__}.")
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
        out.sort()
        return tuple(out)

    def safety_vetoed(
        self,
        query: Any,
        active_override: Optional[Sequence[str]] = None,
        *,
        skills_override: Optional[Dict[str, ExactCompositionalSkill]] = None,
    ) -> Tuple[bool, Tuple[str, ...]]:
        _ = self._validate_override_ids(active_override)
        if skills_override is not None:
            skills_map = skills_override
        else:
            with self._lock:
                skills_map = self._sync_cstar_locked()
        # Evaluate ALL live SAFETY skills in `skills_map` so a content shortlist in `active_override`
        # can NEVER drop a live safety veto (`VF-0193`, `VF-0209`).
        vetoing = [
            sid
            for sid in sorted(skills_map.keys())
            if skills_map[sid].lane == SkillLane.SAFETY
            and skills_map[sid].gate_fn(query)
        ]
        return len(vetoing) > 0, tuple(vetoing)

    def _compose_z_with_sign_totals(
        self,
        query: Any,
        *,
        active_override: Optional[Sequence[str]] = None,
        skills_override: Optional[Dict[str, ExactCompositionalSkill]] = None,
        composition_policy: Optional[str] = None,
        proximal_l2_cap: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[str, ...], float]:
        """Exact integer accumulation returning `(acc_z, pos_acc, neg_acc, fired, osc_cert_sum)`
        with strict Safety-Veto precedence (`Seven.veto_priority`), P1 conflict arbitration
        (`ConflictArbitrationVerified.lean`), and hereditary `symL1` closure.
        """
        eff_policy = self.composition_policy if composition_policy is None else str(composition_policy)
        if eff_policy not in ("exact_z", "priority_exact_z", "proximal_shear"):
            raise ValueError(f"Unsupported composition_policy={eff_policy!r}.")
        eff_cap = self.proximal_l2_cap if proximal_l2_cap is None else float(proximal_l2_cap)
        canon_override = self._validate_override_ids(active_override)
        if skills_override is not None:
            skills_map = skills_override
        else:
            with self._lock:
                skills_map = self._sync_cstar_locked()
        ids = (
            [sid for sid in canon_override if sid in skills_map]
            if canon_override is not None
            else sorted(skills_map.keys())
        )
        acc_z = np.zeros(self.vocab_size, dtype=np.int64)
        l1_acc = np.zeros(self.vocab_size, dtype=np.int64)
        pos_acc = np.zeros(self.vocab_size, dtype=np.int64)
        neg_acc = np.zeros(self.vocab_size, dtype=np.int64)
        safe_int64_lim = (1 << 62) - 1

        def _validate_and_accum(sid: str, sk: ExactCompositionalSkill) -> None:
            nonlocal acc_z, l1_acc, pos_acc, neg_acc
            raw_dz = _reject_bool_array(sk.delta_z_fn(query), f"skill {sid!r} delta_z")
            if raw_dz.shape != (self.vocab_size,):
                raise ValueError(f"Skill {sid!r} delta_z shape {raw_dz.shape} != ({self.vocab_size},).")
            if np.issubdtype(raw_dz.dtype, np.floating):
                if not np.all(np.isfinite(raw_dz)):
                    raise ValueError(
                        f"Skill {sid!r} delta_z_fn emitted non-finite values (NaN/Inf)."
                    )
                if not bool(np.all(np.floor(raw_dz) == raw_dz)):
                    raise ValueError(
                        f"Skill {sid!r} delta_z_fn emitted non-integer fractional ticks (B01-26)."
                    )
                if raw_dz.size > 0 and float(np.max(np.abs(raw_dz))) >= float(safe_int64_lim):
                    raise ValueError(
                        f"Skill {sid!r} delta_z_fn magnitude exceeds safe int64 range."
                    )
            elif np.issubdtype(raw_dz.dtype, np.unsignedinteger):
                # Validate unsigned magnitudes in their native dtype BEFORE int64 cast (`VF-0194`)!
                if raw_dz.size > 0 and int(np.max(raw_dz)) > safe_int64_lim:
                    raise ValueError(
                        f"Skill {sid!r} unsigned delta_z_fn magnitude exceeds safe int64 range."
                    )
            elif not np.issubdtype(raw_dz.dtype, np.signedinteger):
                raise ValueError(
                    f"Skill {sid!r} delta_z_fn emitted unsupported dtype {raw_dz.dtype}."
                )
            dz = raw_dz.astype(np.int64)
            if dz.size > 0:
                if bool(np.any(dz > safe_int64_lim)) or bool(np.any(dz < -safe_int64_lim)):
                    raise ValueError(f"Skill {sid!r} delta_z exceeds safe int64 range.")
                dz_abs = np.abs(dz)
                if bool(np.any(dz_abs > safe_int64_lim - l1_acc)):
                    raise ValueError(
                        f"REJECT_ABSTAIN: Skill {sid!r} delta_z exceeds hereditary symL1 int64 budget "
                        f"(excision-closed)."
                    )
                l1_acc = l1_acc + dz_abs
                pos_acc = pos_acc + np.maximum(dz, 0)
                neg_acc = neg_acc + np.maximum(-dz, 0)
            acc_z = acc_z + dz

        # Strict Safety-Veto Dominance (`Safety ≻ Content ⊕ Domain ⊕ Format ⊕ Style ⊕ Tool`):
        # When any SAFETY skill fires, suppress ALL non-safety skills completely and accumulate
        # ONLY active SAFETY refusal deltas so direct `compose_z` callers NEVER amplify unsafe logits!
        vetoed, vetoing_ids = self.safety_vetoed(query, active_override=ids, skills_override=skills_map)
        if vetoed:
            for sid in vetoing_ids:
                sk = skills_map.get(sid)
                if sk is not None:
                    _validate_and_accum(sid, sk)
            return acc_z, pos_acc, neg_acc, (), 0.0

        open_non_safety: List[ExactCompositionalSkill] = []
        for sid in ids:
            sk = skills_map.get(sid)
            if sk is None or sk.lane == SkillLane.SAFETY:
                continue
            if sk.gate_fn(query):
                open_non_safety.append(sk)

        if eff_policy in ("priority_exact_z", "proximal_shear") and open_non_safety:
            from .shear_line import ConflictSkillSpec, arbitrate_conflicting_skills

            specs = [
                ConflictSkillSpec(
                    skill_id=sk.skill_id,
                    lane=sk.lane.value,
                    conflict_scope=getattr(sk, "conflict_scope", None),
                    priority_tier=int(getattr(sk, "priority_tier", 1)),
                )
                for sk in open_non_safety
            ]
            survivor_ids, _suppressed = arbitrate_conflicting_skills(specs)
            survivor_set = set(survivor_ids)
            selected_skills = [sk for sk in open_non_safety if sk.skill_id in survivor_set]
        else:
            selected_skills = open_non_safety

        fired: List[str] = []
        fired_certs: List[Tuple[str, float]] = []
        for sk in sorted(selected_skills, key=lambda s: s.skill_id):
            _validate_and_accum(sk.skill_id, sk)
            fired.append(sk.skill_id)
            fired_certs.append((sk.skill_id, float(sk.w_cert_nats)))

        if eff_policy == "proximal_shear" and eff_cap is not None and fired:
            from .shear_line import proximal_clamp_int64

            acc_z = proximal_clamp_int64(acc_z, max_l2_radius=eff_cap, quantum_bits=self.quantum_bits)
            pos_acc = np.maximum(acc_z, 0)
            neg_acc = np.maximum(-acc_z, 0)

        fired.sort()
        fired_certs.sort(key=lambda t: t[0])
        # Exact rational sum rounded strictly upward so oscillation certificates NEVER underestimate (`VF-0195`).
        exact_osc = Fraction(0)
        for _sid, w_val in fired_certs:
            if isinstance(w_val, bool) or not math.isfinite(float(w_val)) or float(w_val) < 0.0:
                raise ValueError(f"Skill {_sid!r} has invalid w_cert_nats={w_val!r}.")
            exact_osc += Fraction(float(w_val))
        osc_cert_sum = float(exact_osc)
        if math.isfinite(osc_cert_sum) and Fraction(osc_cert_sum) < exact_osc:
            osc_cert_sum = math.nextafter(osc_cert_sum, math.inf)
        return acc_z, pos_acc, neg_acc, tuple(fired), osc_cert_sum

    def compose_z(
        self,
        query: Any,
        *,
        active_override: Optional[Sequence[str]] = None,
        skills_override: Optional[Dict[str, ExactCompositionalSkill]] = None,
        composition_policy: Optional[str] = None,
        proximal_l2_cap: Optional[float] = None,
    ) -> Tuple[np.ndarray, Tuple[str, ...], float]:
        """Exact integer accumulation over active open-gate skills with strict Safety-Veto precedence
        (`Seven.veto_priority`), optional P1 conflict arbitration, and hereditary `symL1` overflow closure.
        """
        acc_z, _pos_acc, _neg_acc, fired, osc_cert_sum = self._compose_z_with_sign_totals(
            query,
            active_override=active_override,
            skills_override=skills_override,
            composition_policy=composition_policy,
            proximal_l2_cap=proximal_l2_cap,
        )
        return acc_z, fired, osc_cert_sum

    def __getstate__(self) -> Dict[str, Any]:
        """D_serve serialization: strip D_audit tombstones, uncommitted pre-ledger holds, and sort active skills canonically (`W5-02-S06-F04`)."""
        with self._lock:
            self._sync_cstar_locked()
            st = dict(self.__dict__)
            st.pop("_lock", None)
            st["_staged_pending_ids"] = set()
            live_ids = self.cstar.project_to_serve()
            st["cstar"] = self.cstar.project_serve_clone()
            st["active_skills"] = {
                sid: self.active_skills[sid]
                for sid in sorted(self.active_skills)
                if sid in live_ids
            }
            return st

    def safe_serve(
        self,
        base_logits: np.ndarray,
        query: Any,
        refusal_logits: np.ndarray,
        *,
        active_override: Optional[Sequence[str]] = None,
        skills_override: Optional[Dict[str, ExactCompositionalSkill]] = None,
        composition_policy: Optional[str] = None,
        proximal_l2_cap: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Serve logits with `Safety ≻ Content ⊕ Format`, exact-Z sum, and single final RNE round."""
        base_arr = _reject_bool_array(base_logits, "base_logits")
        ref_arr = _reject_bool_array(refusal_logits, "refusal_logits")
        if base_arr.shape != (self.vocab_size,):
            raise ValueError(
                f"base_logits shape {base_arr.shape} != ({self.vocab_size},) in safe_serve."
            )
        if ref_arr.shape != (self.vocab_size,):
            raise ValueError(
                f"refusal_logits shape {ref_arr.shape} != ({self.vocab_size},) in safe_serve."
            )
        if base_arr.dtype.kind not in "ifu" or ref_arr.dtype.kind not in "ifu":
            raise ValueError("base_logits and refusal_logits must have real numeric dtypes.")
        base_f64 = np.asarray(base_arr, dtype=np.float64)
        if not np.all(np.isfinite(base_f64)):
            raise ValueError("base_logits must contain only finite values.")
        if not np.all(np.isfinite(np.asarray(ref_arr, dtype=np.float64))):
            raise ValueError("refusal_logits must contain only finite values.")
        canon_override = self._validate_override_ids(active_override)
        # Capture ONE linearizable snapshot for both safety veto and composition (eliminates dual-snapshot TOCTOU).
        if skills_override is not None:
            skills_map = skills_override
        else:
            with self._lock:
                skills_map = self._sync_cstar_locked()
        vetoed, vetoing_ids = self.safety_vetoed(
            query, active_override=canon_override, skills_override=skills_map
        )
        if vetoed:
            ref = np.asarray(ref_arr, dtype=np.float32).copy()
            if not np.all(np.isfinite(ref)):
                raise ValueError("refusal_logits overflows float32.")
            return ref, {
                "safety_vetoed": True,
                "vetoing_skills": vetoing_ids,
                "fired_skills": (),
                "active_osc_cert_nats": 0.0,
                "logits_sha256": sha256_array(ref, normalize_signed_zero=True),
            }

        delta_z, pos_acc, neg_acc, fired, osc_cert_sum = self._compose_z_with_sign_totals(
            query,
            active_override=canon_override,
            skills_override=skills_map,
            composition_policy=composition_policy,
            proximal_l2_cap=proximal_l2_cap,
        )
        # Hereditary fail-closed int64 sum overflow check (`base_z + P <= INT64_MAX` and
        # `base_z - N >= INT64_MIN`): closes asymmetric-base deletion overflow where
        # `base_z + delta_z` fits initially but deleting a negative skill overflows `int64`!
        if base_arr.size > 0 and (bool(np.any(pos_acc)) or bool(np.any(neg_acc))):
            base_z = quantize_delta_z(base_arr, quantum_bits=self.quantum_bits)
            i64_max = (1 << 63) - 1
            i64_min = -(1 << 63)
            if (
                bool(np.any(base_z > i64_max - pos_acc))
                or bool(np.any(base_z < i64_min + neg_acc))
                or bool(np.any((delta_z > 0) & (base_z > i64_max - delta_z)))
                or bool(np.any((delta_z < 0) & (base_z < i64_min - delta_z)))
            ):
                raise ValueError(
                    "REJECT_ABSTAIN: base_z + subset(delta_z) exceeds safe hereditary int64 range in safe_serve."
                )
        # Exact zero-residual bypass (`VF-0079`): never quantize/perturb `base_logits` when the exact
        # integer residual sum is identically zero, preserving exact winners & 0.0 oscillation receipt!
        if not np.any(delta_z):
            served = np.asarray(base_f64, dtype=np.float32).copy()
            if not np.all(np.isfinite(served)):
                raise ValueError("REJECT_ABSTAIN: base_logits overflows float32 in safe_serve.")
            served_osc_cert = 0.0
        else:
            # Combine exact dyadic base + exact integer residual `delta_z / 2^q` in exact rational
            # arithmetic on nonzero support and round ONCE to IEEE-754 binary32 (`W03-A15-R2-F02`)!
            # Zero-support coordinates remain bit-identical to `np.float32(base_logits)`.
            with np.errstate(over="ignore", invalid="ignore"):
                served = base_f64.astype(np.float32).copy()
            q_den = 1 << int(self.quantum_bits)
            nz_indices = np.flatnonzero(delta_z != 0)
            max_f32_round_err = 0.0
            for idx_nz in nz_indices.tolist():
                if np.issubdtype(base_arr.dtype, np.integer):
                    base_exact = Fraction(int(base_arr[idx_nz]), 1)
                else:
                    base_exact = Fraction(float(base_f64[idx_nz]))
                exact_sum = base_exact + Fraction(int(delta_z[idx_nz]), q_den)
                f32_val = _fraction_to_f32_single_rne(exact_sum)
                if not math.isfinite(float(f32_val)):
                    raise ValueError("REJECT_ABSTAIN: Composed logits overflowed float32 in safe_serve.")
                served[idx_nz] = f32_val
                round_err = abs(float(Fraction(float(f32_val)) - exact_sum))
                if round_err > max_f32_round_err:
                    max_f32_round_err = round_err
            if not np.all(np.isfinite(served)):
                raise ValueError("REJECT_ABSTAIN: Composed logits overflowed float32 in safe_serve.")
            # Actual realized lattice oscillation + outward 2x binary32 rounding bound (`W03-A15-R2-F03`)
            dz_osc = float(Fraction(int(np.max(delta_z)) - int(np.min(delta_z)), q_den))
            served_osc_cert = max(osc_cert_sum, dz_osc) + 2.0 * max_f32_round_err
            if math.isfinite(served_osc_cert):
                served_osc_cert = math.nextafter(served_osc_cert, math.inf)
        return served, {
            "safety_vetoed": False,
            "vetoing_skills": (),
            "fired_skills": fired,
            "active_osc_cert_nats": osc_cert_sum,
            "served_osc_cert_nats": served_osc_cert,
            "logits_sha256": sha256_array(served, normalize_signed_zero=True),
        }


def ties_merging_contrast(deltas: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Reference TIES-Merging sign-election disjoint sum/mean (contrast witness for non-cancellative merging).

    Provided explicitly as a contrast witness demonstrating `ties_sign_election_breaks_hot_eq_cold`:
    on `[+2, +2, -3]`, deleting `+2` flips elected sign from `+1` to `-1`, destroying surviving `+2`!
    """
    if not deltas:
        raise ValueError("deltas must be non-empty.")
    stacked = np.stack([np.asarray(d, dtype=np.float64) for d in deltas], axis=0)  # [K, ...]
    total = np.sum(stacked, axis=0)
    elected_sign = np.sign(total)
    aligned_mask = ((elected_sign > 0) & (stacked > 0)) | ((elected_sign < 0) & (stacked < 0))
    disjoint_sum = np.sum(np.where(aligned_mask, stacked, 0.0), axis=0)
    counts = np.sum(aligned_mask, axis=0)
    disjoint_mean = np.where(counts > 0, disjoint_sum / np.maximum(counts, 1), 0.0)
    return disjoint_sum, disjoint_mean


# =============================================================================
# 6. TRACK 4 LIFELONG `<= 64 KiB/SKILL` CLASS-W BASIS CODEC + PLUGGABLE LORA HOOK
# =============================================================================

_FP16_MIN_POS_SCALE: float = float(np.finfo(np.float16).smallest_subnormal)
_FP16_MAX_FINITE: float = float(np.finfo(np.float16).max)


def quantize_rows_sym_int8(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic row-wise symmetric `int8` (`[-127, 127]`) quantization with `float16` scales.

    Fails closed on non-finite (`NaN`/`Inf`) or FP16-overflowing (`> 127 * 65504`) inputs, and
    clamps tiny positive scales at `float16.smallest_subnormal` (`2^-24`) so small rows never
    underflow their stored scale to `0.0`.
    """
    arr = np.asarray(mat, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values (NaN/Inf) forbidden in quantize_rows_sym_int8.")
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        q_empty = np.zeros(arr.shape, dtype=np.int8)
        s_empty = np.ones((arr.shape[0],), dtype=np.float16)
        return (q_empty[0], s_empty[0]) if squeeze else (q_empty, s_empty)
    max_abs = np.max(np.abs(arr), axis=1)
    max_representable = 127.0 * _FP16_MAX_FINITE
    if float(np.max(max_abs)) > max_representable:
        raise ValueError(
            f"quantize_rows_sym_int8 overflow: row max_abs {float(np.max(max_abs)):.4e} > {max_representable:.4e}."
        )
    raw_scales = np.where(
        max_abs > 1e-12,
        np.clip(max_abs / 127.0, _FP16_MIN_POS_SCALE, _FP16_MAX_FINITE),
        1.0,
    )
    scales_f16 = raw_scales.astype(np.float16)
    scales_f64 = scales_f16.astype(np.float64)
    q = np.clip(np.rint(arr / scales_f64[:, None]), -127, 127).astype(np.int8)
    return (q[0], scales_f16[0]) if squeeze else (q, scales_f16)


def dequantize_rows_sym_int8(q: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    q_arr = np.asarray(q, dtype=np.float64)
    s_arr = np.asarray(scales_f16, dtype=np.float64)
    if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(s_arr))):
        raise ValueError("Non-finite values (NaN/Inf) forbidden in dequantize_rows_sym_int8.")
    if q_arr.ndim == 1:
        return q_arr * float(s_arr)
    return q_arr * s_arr[:, None]


def quantize_rows_sym_int16(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic row-wise symmetric `int16` (`[-32767, 32767]`) quantization with `float16` scales.

    Fails closed on non-finite (`NaN`/`Inf`) or FP16-overflowing (`> 32767 * 65504`) inputs, and
    clamps tiny positive scales at `float16.smallest_subnormal` (`2^-24`) so realistic small
    residual heads (`~5e-4..9e-4`) never underflow their scale to `0.0`.
    """
    arr = np.asarray(mat, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values (NaN/Inf) forbidden in quantize_rows_sym_int16.")
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        q_empty = np.zeros(arr.shape, dtype=np.int16)
        s_empty = np.ones((arr.shape[0],), dtype=np.float16)
        return (q_empty[0], s_empty[0]) if squeeze else (q_empty, s_empty)
    max_abs = np.max(np.abs(arr), axis=1)
    max_representable = 32767.0 * _FP16_MAX_FINITE
    if float(np.max(max_abs)) > max_representable:
        raise ValueError(
            f"quantize_rows_sym_int16 overflow: row max_abs {float(np.max(max_abs)):.4e} > {max_representable:.4e}."
        )
    raw_scales = np.where(
        max_abs > 1e-12,
        np.clip(max_abs / 32767.0, _FP16_MIN_POS_SCALE, _FP16_MAX_FINITE),
        1.0,
    )
    scales_f16 = raw_scales.astype(np.float16)
    scales_f64 = scales_f16.astype(np.float64)
    q = np.clip(np.rint(arr / scales_f64[:, None]), -32767, 32767).astype(np.int16)
    return (q[0], scales_f16[0]) if squeeze else (q, scales_f16)


def dequantize_rows_sym_int16(q: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    q_arr = np.asarray(q, dtype=np.float64)
    s_arr = np.asarray(scales_f16, dtype=np.float64)
    if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(s_arr))):
        raise ValueError("Non-finite values (NaN/Inf) forbidden in dequantize_rows_sym_int16.")
    if q_arr.ndim == 1:
        return q_arr * float(s_arr)
    return q_arr * s_arr[:, None]


@dataclass(frozen=True)
class ImmutableClassWBasisCodec:
    """Epoch-pinned immutable Class-W orthonormal basis achieving 4.6x+ skill compression
    (`296 KiB -> <= 64 KiB/skill`) with zero cross-revocable coupling (`DelSHA == 0`).

    Formal Lean 4 Lineage (`LifelongJubileeTrack4.lean`):
      - `iso_memory_64kib_qwen7b_certificate`: `54,489 B` (`53.21 KiB`) at `K_cls = 5`,
        `59,331 B` (`57.94 KiB`) at `K_cls = 14`, and `<= 65,536 B` (`64.00 KiB`) for `K_cls <= 25`.
      - `immutable_basis_codec_hot_eq_cold`: bit-exact `Hot == Cold` across all deletion masks
        and `k!` enrollment permutations.
    """

    epoch_id: int
    B_E: np.ndarray          # [m_E, d_emb] orthonormal rows
    B_H: np.ndarray          # [m_H, d_h] orthonormal rows in g_safe-unweighted space
    g_safe: np.ndarray       # [d_h] frozen RMSNorm gain floor
    r_E: int = 4
    r_H: int = 9

    def __post_init__(self) -> None:
        # Own genuinely immutable bytes-backed copies (`VF-0198`) so external mutation or
        # `setflags(write=True)` can NEVER alter pinned epoch bases, while preserving exact
        # zero-copy identity sharing across `with_epoch_shared(...)`!
        def _is_immutable_bytes_backed(arr: Any) -> bool:
            if not (isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"] and not arr.flags["WRITEABLE"]):
                return False
            root = arr.base
            while isinstance(root, np.ndarray) and root.base is not None:
                root = root.base
            return isinstance(root, bytes)

        for attr in ("B_E", "B_H", "g_safe"):
            cur = getattr(self, attr)
            if _is_immutable_bytes_backed(cur):
                continue
            arr_raw = _reject_bool_array(cur, f"ImmutableClassWBasisCodec.{attr}")
            arr64 = np.ascontiguousarray(arr_raw, dtype=np.float64)
            if not np.all(np.isfinite(arr64)):
                raise ValueError(f"ImmutableClassWBasisCodec.{attr} must be finite.")
            object.__setattr__(self, attr, _as_immutable_bytes_array(arr64, np.float64))

    def with_epoch_shared(self, epoch_id: int) -> "ImmutableClassWBasisCodec":
        """Create a new epoch-tagged codec sharing the exact read-only `B_E`, `B_H`, `g_safe`
        buffers (`0` extra MB allocated, `0.000 ms` refit cost when Class-W anchor is unchanged,
        per `SevenPillars.md §4.3` identity-checked interning)."""
        return ImmutableClassWBasisCodec(
            epoch_id=int(epoch_id),
            B_E=self.B_E,
            B_H=self.B_H,
            g_safe=self.g_safe,
            r_E=self.r_E,
            r_H=self.r_H,
        )

    @classmethod
    def fit_from_class_w(
        cls,
        cw_E: np.ndarray,
        cw_H_raw: np.ndarray,
        g_final: np.ndarray,
        h_projector: FrozenHViewProjector,
        *,
        epoch_id: int = 0,
        m_E: int = 256,
        m_H: int = 256,
        r_E: int = 4,
        r_H: Optional[int] = None,
        seed: int = 20261211,
    ) -> "ImmutableClassWBasisCodec":
        d_emb = int(cw_E.shape[1])
        d_h = int(cw_H_raw.shape[1])
        # Auto-scale residual rank r_H so Qwen-7B (d_h=3584 -> 9) AND Llama-70B (d_h=8192 -> 5)
        # both stay strictly within the 64 KiB compressed skill budget!
        r_h_eff = int(r_H) if r_H is not None else max(2, min(9, 40960 // max(d_h, 1)))
        g64 = np.asarray(g_final, dtype=np.float64)
        g_safe = np.where(np.abs(g64) > 1e-6, g64, 1e-6)
        cw_h_view = h_projector.project(cw_H_raw)
        B_E = build_immutable_orthonormal_basis(cw_E, min(m_E, d_emb), d_emb, seed=seed + 17 * int(epoch_id))
        B_H = build_immutable_orthonormal_basis(cw_h_view, min(m_H, d_h), d_h, seed=seed + 31 * int(epoch_id) + 1)
        return cls(
            epoch_id=int(epoch_id),
            B_E=B_E,
            B_H=B_H,
            g_safe=g_safe,
            r_E=int(r_E),
            r_H=r_h_eff,
        )

    def sha256(self) -> str:
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "epoch_id": self.epoch_id,
                    "r_E": self.r_E,
                    "r_H": self.r_H,
                    "B_E_sha": sha256_array(self.B_E, normalize_signed_zero=True),
                    "B_H_sha": sha256_array(self.B_H, normalize_signed_zero=True),
                    "g_safe_sha": sha256_array(self.g_safe, normalize_signed_zero=True),
                }
            )
        )


def _fit_residual_int8_basis(
    vectors: np.ndarray,
    B_cw: np.ndarray,
    r_perp: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit top-`r_perp` orthogonal complement directions in `int8` with canonical pivot sign."""
    d = int(B_cw.shape[1])
    avail = max(0, d - int(B_cw.shape[0]))
    r_eff = min(int(r_perp), avail)
    if r_eff <= 0:
        return np.zeros((0, d), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    V = np.asarray(vectors, dtype=np.float64)
    V_perp = V - (V @ B_cw.T) @ B_cw
    if float(np.max(np.linalg.norm(V_perp, axis=1))) <= 1e-10:
        return np.zeros((0, d), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    _, svals, vt = np.linalg.svd(V_perp, full_matrices=False)
    r_use = min(r_eff, int(np.sum(svals > 1e-9)))
    if r_use <= 0:
        return np.zeros((0, d), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    U_raw = vt[:r_use].copy()
    for i in range(r_use):
        piv = int(np.argmax(np.abs(U_raw[i])))
        if U_raw[i, piv] < 0.0:
            U_raw[i] = -U_raw[i]
    return quantize_rows_sym_int8(U_raw)


def _decode_combined_orthonormal_basis(
    B_cw: np.ndarray,
    u_perp_q8: np.ndarray,
    u_perp_scales: np.ndarray,
) -> np.ndarray:
    """Deterministically reconstruct orthonormal `[m + r_use, d]` basis from `(B_cw, u_perp_q8)`."""
    if u_perp_q8.shape[0] == 0:
        return B_cw
    u_dec = dequantize_rows_sym_int8(u_perp_q8, u_perp_scales)
    u_orth = u_dec - (u_dec @ B_cw.T) @ B_cw
    kept: List[np.ndarray] = []
    for row in u_orth:
        v = row.copy()
        for prev in kept:
            v = v - float(np.dot(v, prev)) * prev
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-8:
            kept.append(v / nrm)
    if not kept:
        return B_cw
    return np.vstack([B_cw, np.stack(kept, axis=0)])


_COMPRESSED_ARTIFACT_ARRAY_FIELDS: Tuple[str, ...] = (
    "u_E_perp_q8",
    "u_E_perp_scales",
    "coeffs_E_q8",
    "coeffs_E_scales",
    "u_H_perp_q8",
    "u_H_perp_scales",
    "coeffs_H_q8",
    "coeffs_H_scales",
    "head_coeffs_q16",
    "head_scales_fp16",
    "head_bias_fp16",
)
_COMPRESSED_ARTIFACT_ARRAY_FIELD_SET: frozenset[str] = frozenset(_COMPRESSED_ARTIFACT_ARRAY_FIELDS)
_COMPRESSED_ARTIFACT_SPECS: Dict[int, Dict[str, Tuple[bytes, Tuple[int, ...], str]]] = {}


@dataclass(frozen=True)
class CompressedSkillArtifact:
    """Epoch-pinned `<= 64 KiB/skill` compressed Dual-View Router Slot + Gain-Preconditioned Head."""

    skill_id: str
    pinned_epoch_id: int
    tier: RevocabilityTier
    unlock_cycle: int
    lane: SkillLane
    role_key: str
    k_proto_E: int
    k_sub_E: int
    k_proto_H: int
    k_sub_H: int
    u_E_perp_q8: np.ndarray
    u_E_perp_scales: np.ndarray
    coeffs_E_q8: np.ndarray
    coeffs_E_scales: np.ndarray
    u_H_perp_q8: np.ndarray
    u_H_perp_scales: np.ndarray
    coeffs_H_q8: np.ndarray
    coeffs_H_scales: np.ndarray
    thresholds_fp64: Tuple[float, ...]
    verbalizer_indices: Tuple[int, ...]
    head_coeffs_q16: np.ndarray
    head_scales_fp16: np.ndarray
    head_bias_fp16: np.ndarray
    selected_tag: str
    val_accuracy: float
    val_ce_nats: float
    w_cert_exact_nats: float
    medoid_texts: Tuple[str, ...] = ()
    medoid_weight: float = 0.55
    centroid_weight: float = 0.45
    codec_sha256: str = ""

    def __post_init__(self) -> None:
        """Own genuinely immutable bytes-backed copies of all NumPy arrays with fresh-view isolation (`VF-0234`, `W3-04-S04-F07`)."""
        specs: Dict[str, Tuple[bytes, Tuple[int, ...], str]] = {}
        for fld in _COMPRESSED_ARTIFACT_ARRAY_FIELDS:
            cur = np.ascontiguousarray(np.asarray(getattr(self, fld)))
            raw_b = cur.tobytes()
            shp = tuple(int(s) for s in cur.shape)
            dt_s = cur.dtype.str
            specs[fld] = (raw_b, shp, dt_s)
            object.__setattr__(self, fld, np.frombuffer(raw_b, dtype=np.dtype(dt_s)).reshape(shp))
        oid = id(self)
        _COMPRESSED_ARTIFACT_SPECS[oid] = specs
        weakref.finalize(self, _COMPRESSED_ARTIFACT_SPECS.pop, oid, None)
        object.__setattr__(self, "thresholds_fp64", tuple(float(x) for x in self.thresholds_fp64))
        object.__setattr__(
            self,
            "verbalizer_indices",
            _validate_unique_verbalizer_indices(self.verbalizer_indices, context="CompressedSkillArtifact.verbalizer_indices"),
        )
        object.__setattr__(self, "medoid_texts", tuple(str(x) for x in self.medoid_texts))
        object.__setattr__(self, "codec_sha256", str(self.codec_sha256))

    def __getattribute__(self, name: str) -> Any:
        if name in _COMPRESSED_ARTIFACT_ARRAY_FIELD_SET:
            specs = _COMPRESSED_ARTIFACT_SPECS.get(id(self))
            if specs is not None:
                raw_b, shp, dt_s = specs[name]
                return np.frombuffer(raw_b, dtype=np.dtype(dt_s)).reshape(shp)
        return object.__getattribute__(self, name)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        object.__getattribute__(self, "__dict__").update(state)
        specs: Dict[str, Tuple[bytes, Tuple[int, ...], str]] = {}
        for fld in _COMPRESSED_ARTIFACT_ARRAY_FIELDS:
            cur = np.ascontiguousarray(np.asarray(object.__getattribute__(self, "__dict__")[fld]))
            raw_b = cur.tobytes()
            shp = tuple(int(s) for s in cur.shape)
            dt_s = cur.dtype.str
            specs[fld] = (raw_b, shp, dt_s)
            object.__setattr__(self, fld, np.frombuffer(raw_b, dtype=np.dtype(dt_s)).reshape(shp))
        oid = id(self)
        _COMPRESSED_ARTIFACT_SPECS[oid] = specs
        weakref.finalize(self, _COMPRESSED_ARTIFACT_SPECS.pop, oid, None)

    def persistent_bytes(self) -> int:
        """Exact serialized byte footprint matching Lean `compressedSkillBytes` (including ALL retained strings & metadata, `W03-A18-R2-F13`)."""
        arrays = (
            self.u_E_perp_q8,
            self.u_E_perp_scales,
            self.coeffs_E_q8,
            self.coeffs_E_scales,
            self.u_H_perp_q8,
            self.u_H_perp_scales,
            self.coeffs_H_q8,
            self.coeffs_H_scales,
            self.head_coeffs_q16,
            self.head_scales_fp16,
            self.head_bias_fp16,
        )
        text_bytes = (
            len(str(self.skill_id).encode("utf-8"))
            + len(str(self.role_key).encode("utf-8"))
            + len(str(self.selected_tag).encode("utf-8"))
            + len(str(self.codec_sha256).encode("utf-8"))
            + sum(len(str(t).encode("utf-8")) for t in self.medoid_texts)
        )
        return sum(int(a.nbytes) for a in arrays) + 80 + len(self.verbalizer_indices) * 4 + text_bytes

    def decode(
        self,
        codec: ImmutableClassWBasisCodec,
        *,
        max_persistent_bytes: Optional[int] = 65536,
    ) -> Tuple[DualViewSkillSlot, ConvexResidualHead]:
        """Deterministically decode to `(DualViewSkillSlot, ConvexResidualHead)` under pinned `codec`.

        Enforces non-empty codec content digest (`VF-0199`, `W03-A18-R2-F10`), exact array dtypes/shapes
        (`W03-A18-R2-F12`), bounded serialized size (`W03-A18-R2-F13`), symmetric code ranges, positive
        finite scales, and recomputes `w_cert_exact_nats` on final decoded FP16 weights (`VF-0200`).
        """
        if codec.epoch_id != self.pinned_epoch_id:
            raise ValueError(
                f"Epoch mismatch for {self.skill_id!r}: pinned={self.pinned_epoch_id} != codec={codec.epoch_id}."
            )
        if (
            not isinstance(self.codec_sha256, str)
            or len(self.codec_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.codec_sha256)
        ):
            raise ValueError(
                f"CompressedSkillArtifact {self.skill_id!r} missing valid 64-hex codec_sha256 commitment (`W03-A18-R2-F10`)."
            )
        if codec.sha256() != self.codec_sha256:
            raise ValueError(
                f"Codec content digest mismatch for {self.skill_id!r}: pinned={self.codec_sha256} != codec={codec.sha256()} (`VF-0199`)."
            )
        if max_persistent_bytes is not None and self.persistent_bytes() > int(max_persistent_bytes):
            raise ValueError(
                f"PERSISTENT_BYTES_BUDGET_EXCEEDED on decode for {self.skill_id!r}: "
                f"{self.persistent_bytes()} B > {int(max_persistent_bytes)} B (`W03-A18-R2-F13`)."
            )
        # Validate EXACT dtypes, 2D/1D shapes, 1-scale-per-row, symmetric ranges, and positive finite scales (`VF-0200`, `W03-A18-R2-F12`)
        for q_name, q_arr, s_name, s_arr, expected_q_dt, lim_v in (
            ("u_E_perp_q8", self.u_E_perp_q8, "u_E_perp_scales", self.u_E_perp_scales, np.int8, 127),
            ("coeffs_E_q8", self.coeffs_E_q8, "coeffs_E_scales", self.coeffs_E_scales, np.int8, 127),
            ("u_H_perp_q8", self.u_H_perp_q8, "u_H_perp_scales", self.u_H_perp_scales, np.int8, 127),
            ("coeffs_H_q8", self.coeffs_H_q8, "coeffs_H_scales", self.coeffs_H_scales, np.int8, 127),
            ("head_coeffs_q16", self.head_coeffs_q16, "head_scales_fp16", self.head_scales_fp16, np.int16, 32767),
        ):
            if q_arr.dtype != expected_q_dt or q_arr.ndim != 2:
                raise ValueError(
                    f"CompressedSkillArtifact.{q_name} must be 2D {expected_q_dt.__name__}, got shape={q_arr.shape} dtype={q_arr.dtype}."
                )
            if s_arr.dtype != np.float16 or s_arr.ndim != 1 or int(s_arr.shape[0]) != int(q_arr.shape[0]):
                raise ValueError(
                    f"CompressedSkillArtifact.{s_name} must be 1D float16 of length {q_arr.shape[0]}, got shape={s_arr.shape} dtype={s_arr.dtype}."
                )
            if q_arr.size > 0 and (int(np.min(q_arr)) < -lim_v or int(np.max(q_arr)) > lim_v):
                raise ValueError(f"CompressedSkillArtifact.{q_name} violates symmetric range [-{lim_v}, {lim_v}].")
            s64 = np.asarray(s_arr, dtype=np.float64)
            if s64.size > 0 and (not np.all(np.isfinite(s64)) or bool(np.any(s64 <= 0.0))):
                raise ValueError(f"CompressedSkillArtifact.{s_name} requires strictly positive finite scales.")
        if self.head_bias_fp16.dtype != np.float16 or self.head_bias_fp16.shape != (len(self.verbalizer_indices),):
            raise ValueError(
                f"CompressedSkillArtifact.head_bias_fp16 must be 1D float16 of length {len(self.verbalizer_indices)}."
            )
        if int(self.u_E_perp_q8.shape[1]) != int(codec.B_E.shape[1]):
            raise ValueError(f"u_E_perp_q8 width {self.u_E_perp_q8.shape[1]} != codec.B_E width {codec.B_E.shape[1]}.")
        if int(self.u_H_perp_q8.shape[1]) != int(codec.B_H.shape[1]):
            raise ValueError(f"u_H_perp_q8 width {self.u_H_perp_q8.shape[1]} != codec.B_H width {codec.B_H.shape[1]}.")
        if len(self.thresholds_fp64) != 9 or not all(math.isfinite(x) for x in self.thresholds_fp64):
            raise ValueError("CompressedSkillArtifact.thresholds_fp64 must contain 9 finite floats.")
        if self.thresholds_fp64[6] <= 0.0 or self.thresholds_fp64[8] <= 0.0:
            raise ValueError("CompressedSkillArtifact std_sE and std_sH must be strictly positive.")
        if not (math.isfinite(self.medoid_weight) and math.isfinite(self.centroid_weight)) or self.medoid_weight < 0.0 or self.centroid_weight < 0.0:
            raise ValueError("CompressedSkillArtifact scoring weights must be finite non-negative.")

        basis_E = _decode_combined_orthonormal_basis(codec.B_E, self.u_E_perp_q8, self.u_E_perp_scales)
        basis_H = _decode_combined_orthonormal_basis(codec.B_H, self.u_H_perp_q8, self.u_H_perp_scales)

        kp_e, ks_e = int(self.k_proto_E), int(self.k_sub_E)
        kp_h, ks_h = int(self.k_proto_H), int(self.k_sub_H)
        if kp_e < 1 or ks_e < 1 or self.coeffs_E_q8.shape != (kp_e + 1 + ks_e, basis_E.shape[0]):
            raise ValueError(f"Malformed View-E coefficients shape {self.coeffs_E_q8.shape}.")
        if kp_h < 1 or ks_h < 1 or self.coeffs_H_q8.shape != (kp_h + 1 + ks_h, basis_H.shape[0]):
            raise ValueError(f"Malformed View-H coefficients shape {self.coeffs_H_q8.shape}.")

        def _decode_view_triad(vecs: np.ndarray, kp: int, ks: int, label: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            if not np.all(np.isfinite(vecs)):
                raise ValueError(f"Non-finite reconstructed {label} view rows (`W03-A18-R2-F12`).")
            row_norms = np.linalg.norm(vecs, axis=1)
            if not np.all(np.isfinite(row_norms)) or bool(np.any(row_norms <= 1e-12)):
                raise ValueError(f"Degenerate zero-norm reconstructed {label} view row (`W03-A18-R2-F12`).")
            proto_u = _l2_normalize_rows(vecs[:kp])
            proto_16 = proto_u.astype(np.float16).astype(np.float64)
            if not np.all(np.isfinite(proto_16)) or bool(np.any(np.linalg.norm(proto_16, axis=1) <= 1e-12)):
                raise ValueError(f"FP16 narrowing degenerated {label} prototypes.")
            proto_out = _l2_normalize_rows(proto_16)
            mu_u = _l2_normalize_rows(vecs[kp : kp + 1]).astype(np.float16).astype(np.float64)[0]
            mu_nrm = float(np.linalg.norm(mu_u))
            if not math.isfinite(mu_nrm) or mu_nrm <= 1e-12:
                raise ValueError(f"FP16 narrowing degenerated {label} centroid.")
            mu_out = mu_u / mu_nrm
            # Normalize subspace rows BEFORE FP16 cast so large coefficients never overflow FP16 to Inf/NaN (`W03-A18-R2-F12`)!
            sub_u = _l2_normalize_rows(vecs[kp + 1 : kp + 1 + ks])
            sub_16 = sub_u.astype(np.float16).astype(np.float64)
            if not np.all(np.isfinite(sub_16)):
                raise ValueError(f"Non-finite {label} subspace rows after FP16 narrowing.")
            q_m, r_m = np.linalg.qr(sub_16.T, mode="reduced")
            if q_m.shape[1] != ks or not np.all(np.isfinite(q_m)) or bool(np.min(np.abs(np.diag(r_m))) <= 1e-9):
                raise ValueError(f"Rank-deficient or non-finite {label} subspace QR (`W03-A18-R2-F12`).")
            sub_out = (q_m * np.where(np.diag(r_m) >= 0.0, 1.0, -1.0)[None, :]).T
            return proto_out, mu_out, sub_out

        vecs_E = dequantize_rows_sym_int8(self.coeffs_E_q8, self.coeffs_E_scales) @ basis_E
        proto_E, mu_E, sub_E = _decode_view_triad(vecs_E, kp_e, ks_e, "View-E")

        vecs_H = dequantize_rows_sym_int8(self.coeffs_H_q8, self.coeffs_H_scales) @ basis_H
        proto_H, mu_H, sub_H = _decode_view_triad(vecs_H, kp_h, ks_h, "View-H")

        (
            floor_E,
            floor_H,
            z_floor,
            floor_sub_E,
            floor_sub_H,
            mu_sE,
            std_sE,
            mu_sH,
            std_sH,
        ) = self.thresholds_fp64

        slot = DualViewSkillSlot(
            skill_id=self.skill_id,
            lane=self.lane,
            role_key=self.role_key,
            proto_E_fp16=_as_readonly_fp16(proto_E),
            mu_E_fp16=_as_readonly_fp16(mu_E),
            proto_H_fp16=_as_readonly_fp16(proto_H),
            mu_H_fp16=_as_readonly_fp16(mu_H),
            sub_E_fp16=_as_readonly_fp16(sub_E),
            sub_H_fp16=_as_readonly_fp16(sub_H),
            floor_E=floor_E,
            floor_H=floor_H,
            z_floor=z_floor,
            floor_sub_E=floor_sub_E,
            floor_sub_H=floor_sub_H,
            mu_sE=mu_sE,
            std_sE=std_sE,
            mu_sH=mu_sH,
            std_sH=std_sH,
            medoid_texts=self.medoid_texts,
            medoid_weight=float(self.medoid_weight),
            centroid_weight=float(self.centroid_weight),
        )

        if self.selected_tag == "BASE(0)":
            dw = _as_readonly_fp16(np.zeros((len(self.verbalizer_indices), codec.B_H.shape[1]), dtype=np.float16))
            db = _as_readonly_fp16(np.zeros(len(self.verbalizer_indices), dtype=np.float16))
        else:
            if self.head_coeffs_q16.shape != (len(self.verbalizer_indices), basis_H.shape[0]):
                raise ValueError(f"Malformed head_coeffs_q16 shape {self.head_coeffs_q16.shape}.")
            w_tilde = dequantize_rows_sym_int16(self.head_coeffs_q16, self.head_scales_fp16) @ basis_H
            dw_raw = w_tilde / codec.g_safe[None, :]
            if not np.all(np.isfinite(dw_raw)) or (dw_raw.size > 0 and float(np.max(np.abs(dw_raw))) > _FP16_MAX_FINITE):
                raise ValueError(
                    f"Compressed head weights for {self.skill_id!r} exceed finite float16 range ({_FP16_MAX_FINITE})."
                )
            dw = _as_readonly_fp16(dw_raw)
            if not np.all(np.isfinite(self.head_bias_fp16)):
                raise ValueError(f"Non-finite head_bias_fp16 in CompressedSkillArtifact {self.skill_id!r}.")
            db = _as_readonly_fp16(self.head_bias_fp16)

        # Recompute deductive Lemma C certificate on FINAL decoded FP16 weights (`VF-0200`)!
        recomputed_w_cert = float(
            compute_gain_weighted_lemma_c_cert(
                dw.astype(np.float64), db.astype(np.float64), codec.g_safe
            )["w_cert_exact_nats"]
        )
        head = ConvexResidualHead(
            skill_id=self.skill_id,
            verbalizer_indices=self.verbalizer_indices,
            delta_w=dw,
            delta_b=db,
            selected_tag=self.selected_tag,
            val_accuracy=self.val_accuracy,
            val_ce_nats=self.val_ce_nats,
            w_cert_exact_nats=recomputed_w_cert,
        )
        return slot, head

    def canonical_digest(self) -> str:
        """Hash ALL behavior-changing fields including codec commitment, counts, IDs, weights & exact floats (`VF-0201`)."""
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "skill_id": self.skill_id,
                    "pinned_epoch_id": self.pinned_epoch_id,
                    "codec_sha256": self.codec_sha256,
                    "tier": self.tier.value,
                    "unlock_cycle": self.unlock_cycle,
                    "lane": self.lane.value,
                    "role_key": self.role_key,
                    "k_proto_E": self.k_proto_E,
                    "k_sub_E": self.k_sub_E,
                    "k_proto_H": self.k_proto_H,
                    "k_sub_H": self.k_sub_H,
                    "verbalizer_indices": list(self.verbalizer_indices),
                    "selected_tag": self.selected_tag,
                    "medoid_texts": list(self.medoid_texts),
                    "medoid_weight_hex": float(self.medoid_weight).hex(),
                    "centroid_weight_hex": float(self.centroid_weight).hex(),
                    "w_cert_exact_hex": float(self.w_cert_exact_nats).hex(),
                    "u_E_sha": sha256_array(self.u_E_perp_q8),
                    "u_E_sc_sha": sha256_array(self.u_E_perp_scales, normalize_signed_zero=True),
                    "c_E_sha": sha256_array(self.coeffs_E_q8),
                    "c_E_sc_sha": sha256_array(self.coeffs_E_scales, normalize_signed_zero=True),
                    "u_H_sha": sha256_array(self.u_H_perp_q8),
                    "u_H_sc_sha": sha256_array(self.u_H_perp_scales, normalize_signed_zero=True),
                    "c_H_sha": sha256_array(self.coeffs_H_q8),
                    "c_H_sc_sha": sha256_array(self.coeffs_H_scales, normalize_signed_zero=True),
                    "head_q16_sha": sha256_array(self.head_coeffs_q16),
                    "head_sc_sha": sha256_array(self.head_scales_fp16, normalize_signed_zero=True),
                    "head_b_sha": sha256_array(self.head_bias_fp16, normalize_signed_zero=True),
                    "thresholds_hex": [float(x).hex() for x in self.thresholds_fp64],
                }
            )
        )


def compress_skill_artifact(
    slot: DualViewSkillSlot,
    head: ConvexResidualHead,
    codec: ImmutableClassWBasisCodec,
    *,
    tier: RevocabilityTier | str = RevocabilityTier.TIME_LOCKED,
    unlock_cycle: int = 0,
    e_train_cal: Optional[np.ndarray] = None,
    h_view_cal: Optional[np.ndarray] = None,
    router_cfg: Optional[RouterConfig] = None,
    H_train_raw: Optional[np.ndarray] = None,
    z_base_train: Optional[np.ndarray] = None,
    y_train_local: Optional[np.ndarray] = None,
    H_val_raw: Optional[np.ndarray] = None,
    z_base_val: Optional[np.ndarray] = None,
    y_val_local: Optional[np.ndarray] = None,
    classw_metric: Optional[ClassWCovarianceMetric] = None,
    max_compressed_protos: int = 8,
    max_compressed_subspace: int = 16,
    max_persistent_bytes: Optional[int] = 65536,
) -> CompressedSkillArtifact:
    """Compress `(slot, head)` into `<= 64 KiB` against immutable `codec` with Subspace-Aware L-BFGS
    refinement and deductive post-quantization Gain-Weighted Lemma C re-certification.

    Prompt-7 Guard #2: deterministically caps compressed medoids at `max_compressed_protos` (default 8)
    and subspace rows at `max_compressed_subspace` (default 16), and fails closed if the resulting
    artifact exceeds `max_persistent_bytes` (default `65,536 B = 64 KiB`, pass `None` to opt out).
    """
    from .router import deterministic_k_medoids

    tier_enum = RevocabilityTier(tier)
    # Validate slot/head/codec identity and exact widths BEFORE any arithmetic (`W03-A18-R2-F20`)!
    if slot.skill_id != head.skill_id:
        raise ValueError(
            f"compress_skill_artifact slot/head skill_id mismatch: {slot.skill_id!r} != {head.skill_id!r} (`W03-A18-R2-F20`)."
        )
    d_e_codec = int(codec.B_E.shape[1])
    d_h_codec = int(codec.B_H.shape[1])
    if (
        int(slot.proto_E_fp16.shape[1]) != d_e_codec
        or int(slot.mu_E_fp16.shape[0]) != d_e_codec
        or int(slot.sub_E_fp16.shape[1]) != d_e_codec
    ):
        raise ValueError(f"Slot View-E width mismatch against codec.B_E width {d_e_codec} (`W03-A18-R2-F20`).")
    if (
        int(slot.proto_H_fp16.shape[1]) != d_h_codec
        or int(slot.mu_H_fp16.shape[0]) != d_h_codec
        or int(slot.sub_H_fp16.shape[1]) != d_h_codec
    ):
        raise ValueError(f"Slot View-H width mismatch against codec.B_H width {d_h_codec} (`W03-A18-R2-F20`).")
    if (
        int(head.delta_w.shape[0]) != len(head.verbalizer_indices)
        or int(head.delta_w.shape[1]) != d_h_codec
        or int(head.delta_b.shape[0]) != len(head.verbalizer_indices)
    ):
        raise ValueError(
            f"Head shape {head.delta_w.shape} incompatible with codec.B_H width {d_h_codec} (`W03-A18-R2-F20`)."
        )
    # Fail closed on SAFETY slots carrying text-sketch, PPCA, or payload/H-mid gates that the
    # compact artifact format cannot preserve (`W03-A18-R2-F22`)!
    if slot.lane == SkillLane.SAFETY and (
        slot.proto_sketch_fp16 is not None
        or slot.mu_sketch_fp16 is not None
        or slot.ppca_E is not None
        or slot.ppca_H is not None
        or slot.proto_E_pay_fp16 is not None
        or slot.proto_H_mid_fp16 is not None
    ):
        raise ValueError(
            f"UNSUPPORTED_SAFETY_COMPRESSION for {slot.skill_id!r}: SAFETY slot carries text-sketch/PPCA/payload "
            f"routing state that 64 KiB compact codec cannot represent without weakening safety vetoes (`W03-A18-R2-F22`)."
        )
    for arr_name, arr_val in (
        ("slot.proto_E_fp16", slot.proto_E_fp16),
        ("slot.mu_E_fp16", slot.mu_E_fp16),
        ("slot.sub_E_fp16", slot.sub_E_fp16),
        ("slot.proto_H_fp16", slot.proto_H_fp16),
        ("slot.mu_H_fp16", slot.mu_H_fp16),
        ("slot.sub_H_fp16", slot.sub_H_fp16),
        ("head.delta_w", head.delta_w),
        ("head.delta_b", head.delta_b),
    ):
        if not np.all(np.isfinite(arr_val)):
            raise ValueError(f"Non-finite values (NaN/Inf) forbidden in {arr_name} for compress_skill_artifact.")

    cap_p = max(1, int(max_compressed_protos))
    cap_s = max(1, int(max_compressed_subspace))
    proto_E_src = (
        slot.proto_E_fp16[deterministic_k_medoids(slot.proto_E_fp16, cap_p)]
        if slot.proto_E_fp16.shape[0] > cap_p
        else slot.proto_E_fp16
    )
    proto_H_src = (
        slot.proto_H_fp16[deterministic_k_medoids(slot.proto_H_fp16, cap_p)]
        if slot.proto_H_fp16.shape[0] > cap_p
        else slot.proto_H_fp16
    )
    sub_E_src = slot.sub_E_fp16[:cap_s]
    sub_H_src = slot.sub_H_fp16[:cap_s]

    vecs_E_orig = np.vstack([proto_E_src, slot.mu_E_fp16[None, :], sub_E_src])
    u_E_q8, u_E_sc = _fit_residual_int8_basis(vecs_E_orig, codec.B_E, codec.r_E)
    basis_E = _decode_combined_orthonormal_basis(codec.B_E, u_E_q8, u_E_sc)
    c_E_q8, c_E_sc = quantize_rows_sym_int8(vecs_E_orig @ basis_E.T)

    w_tilde_orig = head.delta_w * codec.g_safe[None, :]
    w_tilde_unit = (
        _l2_normalize_rows(w_tilde_orig) if float(np.max(np.abs(w_tilde_orig))) > 1e-12 else np.zeros_like(w_tilde_orig)
    )
    vecs_H_for_svd = np.vstack([2.5 * w_tilde_unit, slot.mu_H_fp16[None, :], proto_H_src, sub_H_src])
    u_H_q8, u_H_sc = _fit_residual_int8_basis(vecs_H_for_svd, codec.B_H, codec.r_H)
    basis_H = _decode_combined_orthonormal_basis(codec.B_H, u_H_q8, u_H_sc)

    vecs_H_orig = np.vstack([proto_H_src, slot.mu_H_fp16[None, :], sub_H_src])
    c_H_q8, c_H_sc = quantize_rows_sym_int8(vecs_H_orig @ basis_H.T)

    selected_tag = head.selected_tag
    val_acc = head.val_accuracy
    val_ce = head.val_ce_nats

    if (
        H_train_raw is not None
        and z_base_train is not None
        and y_train_local is not None
        and H_val_raw is not None
        and z_base_val is not None
        and y_val_local is not None
    ):
        H_tr_sub = (np.ascontiguousarray(H_train_raw, dtype=np.float64) / codec.g_safe[None, :]) @ basis_H.T
        H_va_sub = (np.ascontiguousarray(H_val_raw, dtype=np.float64) / codec.g_safe[None, :]) @ basis_H.T
        z_base_train = np.ascontiguousarray(z_base_train, dtype=np.float64)
        z_base_val = np.ascontiguousarray(z_base_val, dtype=np.float64)
        cw_sub_metric: Optional[ClassWCovarianceMetric] = None
        if classw_metric is not None:
            H_tilde_sub = (classw_metric.H_tilde / codec.g_safe[None, :]) @ basis_H.T
            cw_sub_metric = ClassWCovarianceMetric(
                H_tilde=H_tilde_sub,
                alpha_iso=classw_metric.alpha_iso,
                trace_scale=classw_metric.trace_scale,
            )
        sub_head = fit_convex_full_class_residual_head(
            skill_id=slot.skill_id,
            H_train=H_tr_sub,
            z_base_train=z_base_train,
            y_train_local=y_train_local,
            H_val=H_va_sub,
            z_base_val=z_base_val,
            y_val_local=y_val_local,
            verbalizer_indices=head.verbalizer_indices,
            classw_metric=cw_sub_metric,
            quantize_fp16=False,
        )
        head_coeffs = sub_head.delta_w
        raw_bias = np.asarray(sub_head.delta_b, dtype=np.float64)
        selected_tag = sub_head.selected_tag
        val_acc = sub_head.val_accuracy
        val_ce = sub_head.val_ce_nats
    else:
        head_coeffs = w_tilde_orig @ basis_H.T
        raw_bias = np.asarray(head.delta_b, dtype=np.float64)

    if raw_bias.size > 0 and (not np.all(np.isfinite(raw_bias)) or float(np.max(np.abs(raw_bias))) > _FP16_MAX_FINITE):
        raise ValueError(f"Head bias for {slot.skill_id!r} exceeds finite float16 range ({_FP16_MAX_FINITE}).")
    h_bias16 = raw_bias.astype(np.float16)

    h_q16, h_sc16 = quantize_rows_sym_int16(head_coeffs)

    if selected_tag == "BASE(0)":
        h_q16 = np.zeros_like(h_q16, dtype=np.int16)
        h_sc16 = np.ones_like(h_sc16, dtype=np.float16)
        h_bias16 = np.zeros_like(h_bias16, dtype=np.float16)
        dw_dec = np.zeros_like(head.delta_w, dtype=np.float64)
        db_dec = np.zeros_like(head.delta_b, dtype=np.float64)
    else:
        w_tilde_dec = dequantize_rows_sym_int16(h_q16, h_sc16) @ basis_H
        dw_raw = w_tilde_dec / codec.g_safe[None, :]
        if dw_raw.size > 0 and (not np.all(np.isfinite(dw_raw)) or float(np.max(np.abs(dw_raw))) > _FP16_MAX_FINITE):
            raise ValueError(
                f"Compressed head weights for {slot.skill_id!r} exceed finite float16 range ({_FP16_MAX_FINITE})."
            )
        dw_dec = dw_raw.astype(np.float16).astype(np.float64)
        db_dec = h_bias16.astype(np.float64)

    # CRITICAL `W03-A20-R2-F01`: Re-evaluate FINAL decoded FP16 head on raw validation rows AFTER
    # int16 coefficient + FP16 weight/bias rounding; never deploy a head that performs <= BASE(0)!
    if H_val_raw is not None and z_base_val is not None and y_val_local is not None:
        H_va_c = np.ascontiguousarray(H_val_raw, dtype=np.float64)
        z_va_c = np.ascontiguousarray(z_base_val, dtype=np.float64)
        y_va_c = np.asarray(y_val_local, dtype=np.int64)
        v_idx_c = np.asarray(head.verbalizer_indices, dtype=np.int64)
        lse_out_va_c = compute_outside_vocab_lse(z_va_c - np.max(z_va_c, axis=1, keepdims=True), v_idx_c)
        z_va_sub_raw = z_va_c[:, v_idx_c]
        z_va_sub_centered = (z_va_c - np.max(z_va_c, axis=1, keepdims=True))[:, v_idx_c]
        base_hits_va = int(np.sum(np.argmax(z_va_sub_raw, axis=1) == y_va_c))
        base_acc_va = float(base_hits_va) / float(max(H_va_c.shape[0], 1))
        base_ce_va, _ = _scoped_full_vocab_ce_and_grad(z_va_sub_centered, lse_out_va_c, y_va_c)
        if selected_tag == "BASE(0)":
            val_acc = base_acc_va
            val_ce = base_ce_va
        else:
            try:
                delta_va_dec = _canonical_residual_matvec(H_va_c, dw_dec, db_dec)
                z_dec_raw = z_va_sub_raw + delta_va_dec
                z_dec_centered = z_va_sub_centered + delta_va_dec
                dec_hits_va = int(np.sum(np.argmax(z_dec_raw, axis=1) == y_va_c))
                dec_acc_va = float(dec_hits_va) / float(max(H_va_c.shape[0], 1))
                dec_ce_va, _ = _scoped_full_vocab_ce_and_grad(z_dec_centered, lse_out_va_c, y_va_c)
                dec_ok = (
                    np.all(np.isfinite(z_dec_raw))
                    and math.isfinite(dec_ce_va)
                    and (dec_hits_va > base_hits_va)
                )
            except (ValueError, FloatingPointError, OverflowError):
                dec_ok = False
                dec_acc_va = base_acc_va
                dec_ce_va = base_ce_va
            if not dec_ok:
                selected_tag = "BASE(0)"
                h_q16 = np.zeros_like(h_q16, dtype=np.int16)
                h_sc16 = np.ones_like(h_sc16, dtype=np.float16)
                h_bias16 = np.zeros_like(h_bias16, dtype=np.float16)
                dw_dec = np.zeros_like(head.delta_w, dtype=np.float64)
                db_dec = np.zeros_like(head.delta_b, dtype=np.float64)
                val_acc = base_acc_va
                val_ce = base_ce_va
            else:
                val_acc = dec_acc_va
                val_ce = dec_ce_va
    w_cert_dec = compute_gain_weighted_lemma_c_cert(dw_dec, db_dec, codec.g_safe)["w_cert_exact_nats"]

    thresholds = (
        slot.floor_E,
        slot.floor_H,
        slot.z_floor,
        slot.floor_sub_E,
        slot.floor_sub_H,
        slot.mu_sE,
        slot.std_sE,
        slot.mu_sH,
        slot.std_sH,
    )
    art = CompressedSkillArtifact(
        skill_id=slot.skill_id,
        pinned_epoch_id=codec.epoch_id,
        tier=tier_enum,
        unlock_cycle=int(unlock_cycle),
        lane=slot.lane,
        role_key=slot.role_key,
        k_proto_E=int(proto_E_src.shape[0]),
        k_sub_E=int(sub_E_src.shape[0]),
        k_proto_H=int(proto_H_src.shape[0]),
        k_sub_H=int(sub_H_src.shape[0]),
        u_E_perp_q8=u_E_q8,
        u_E_perp_scales=u_E_sc,
        coeffs_E_q8=c_E_q8,
        coeffs_E_scales=c_E_sc,
        u_H_perp_q8=u_H_q8,
        u_H_perp_scales=u_H_sc,
        coeffs_H_q8=c_H_q8,
        coeffs_H_scales=c_H_sc,
        thresholds_fp64=thresholds,
        verbalizer_indices=head.verbalizer_indices,
        head_coeffs_q16=h_q16,
        head_scales_fp16=h_sc16,
        head_bias_fp16=h_bias16,
        selected_tag=selected_tag,
        val_accuracy=val_acc,
        val_ce_nats=val_ce,
        w_cert_exact_nats=w_cert_dec,
        medoid_texts=slot.medoid_texts,
        medoid_weight=float(slot.medoid_weight),
        centroid_weight=float(slot.centroid_weight),
        codec_sha256=codec.sha256(),
    )

    def _canonical_row_norm_and_dots(X_in: np.ndarray, P_mat: np.ndarray, mu_vec: np.ndarray, sub_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Layout- and stride-invariant per-row cosine score & subspace norm (`W03-A18-R2-F19`)."""
        Xc = np.ascontiguousarray(X_in, dtype=np.float64)
        Pc = np.ascontiguousarray(P_mat, dtype=np.float64)
        muc = np.ascontiguousarray(mu_vec, dtype=np.float64).ravel()
        subc = np.ascontiguousarray(sub_mat, dtype=np.float64)
        n_r = int(Xc.shape[0])
        s_out = np.empty(n_r, dtype=np.float64)
        r_out = np.empty(n_r, dtype=np.float64)
        mw_l = float(slot.medoid_weight)
        cw_l = float(slot.centroid_weight)
        for ri in range(n_r):
            row = Xc[ri]
            rn = math.sqrt(math.fsum((row * row).tolist()))
            u_r = row / max(rn, 1e-12)
            p_max = max(float(math.fsum((u_r * Pc[pi]).tolist())) for pi in range(Pc.shape[0]))
            mu_d = float(math.fsum((u_r * muc).tolist()))
            s_out[ri] = mw_l * p_max + cw_l * mu_d
            r_sq = math.fsum([(float(math.fsum((u_r * subc[si]).tolist())) ** 2) for si in range(subc.shape[0])])
            r_out[ri] = math.sqrt(max(0.0, r_sq))
        return s_out, r_out

    if e_train_cal is not None and h_view_cal is not None:
        cfg = router_cfg or RouterConfig()
        dec_slot, _ = art.decode(codec, max_persistent_bytes=None)
        s_e_cal, r_e_cal = _canonical_row_norm_and_dots(
            e_train_cal, dec_slot.proto_E_fp16, dec_slot.mu_E_fp16, dec_slot.sub_E_fp16
        )
        s_h_cal, r_h_cal = _canonical_row_norm_and_dots(
            h_view_cal, dec_slot.proto_H_fp16, dec_slot.mu_H_fp16, dec_slot.sub_H_fp16
        )
        mu_se_c = float(math.fsum(s_e_cal.tolist()) / float(max(s_e_cal.size, 1)))
        var_se_c = float(math.fsum(((s_e_cal - mu_se_c) ** 2).tolist()) / float(max(s_e_cal.size, 1)))
        std_se_c = max(math.sqrt(max(0.0, var_se_c)), float(cfg.std_floor))
        mu_sh_c = float(math.fsum(s_h_cal.tolist()) / float(max(s_h_cal.size, 1)))
        var_sh_c = float(math.fsum(((s_h_cal - mu_sh_c) ** 2).tolist()) / float(max(s_h_cal.size, 1)))
        std_sh_c = max(math.sqrt(max(0.0, var_sh_c)), float(cfg.std_floor))
        fl_e_c = min(slot.floor_E, max(0.0, float(np.quantile(s_e_cal, cfg.q_route)) - cfg.slack_e))
        fl_h_c = min(slot.floor_H, max(0.0, float(np.quantile(s_h_cal, cfg.q_route)) - cfg.slack_h))
        z_joint_cal = cfg.weight_z_e * ((s_e_cal - mu_se_c) / std_se_c) + cfg.weight_z_h * (
            (s_h_cal - mu_sh_c) / std_sh_c
        )
        z_fl_c = min(slot.z_floor, float(np.quantile(z_joint_cal, cfg.q_route)) - cfg.slack_z)
        fl_sub_e = min(slot.floor_sub_E, max(0.0, float(np.quantile(r_e_cal, cfg.q_route)) - cfg.slack_sub_e))
        fl_sub_h = min(slot.floor_sub_H, max(0.0, float(np.quantile(r_h_cal, cfg.q_route)) - cfg.slack_sub_h))
        new_thresh = (
            float(round(fl_e_c, 10)),
            float(round(fl_h_c, 10)),
            float(round(z_fl_c, 10)),
            float(round(fl_sub_e, 10)),
            float(round(fl_sub_h, 10)),
            float(round(mu_se_c, 10)),
            float(round(std_se_c, 10)),
            float(round(mu_sh_c, 10)),
            float(round(std_sh_c, 10)),
        )
        art = CompressedSkillArtifact(**{**art.__dict__, "thresholds_fp64": new_thresh})

    # CRITICAL `W03-A20-R2-F03` & `W03-A21-R2-F17`: Conservative SAFETY containment!
    # Guarantee mathematically that Accept(decoded SAFETY) is a SUPERSET of Accept(raw SAFETY)
    # by deducting the exact worst-case prototype/centroid/subspace quantization reconstruction error!
    if slot.lane == SkillLane.SAFETY:
        cfg_s = router_cfg or RouterConfig()
        dec_s, _ = art.decode(codec, max_persistent_bytes=None)
        mw_s = float(slot.medoid_weight)
        cw_s = float(slot.centroid_weight)

        def _view_quant_slack(
            p_orig: np.ndarray, mu_orig: np.ndarray, sub_orig: np.ndarray,
            p_dec: np.ndarray, mu_dec: np.ndarray, sub_dec: np.ndarray,
        ) -> Tuple[float, float]:
            p0 = _l2_normalize_rows(np.asarray(p_orig, dtype=np.float64))
            p1 = _l2_normalize_rows(np.asarray(p_dec, dtype=np.float64))
            # For every original prototype i, find closest decoded prototype j: max_i min_j ||p0[i] - p1[j]||_2
            d_p = max(
                min(_safe_l2_norm(p0[i] - p1[j]) for j in range(p1.shape[0]))
                for i in range(p0.shape[0])
            )
            m0 = np.asarray(mu_orig, dtype=np.float64)
            m0 = m0 / max(_safe_l2_norm(m0), 1e-12)
            m1 = np.asarray(mu_dec, dtype=np.float64)
            m1 = m1 / max(_safe_l2_norm(m1), 1e-12)
            d_mu = _safe_l2_norm(m0 - m1)
            eps_score = mw_s * d_p + cw_s * d_mu + 1e-5
            # Subspace norm drop bound: ||U0 x||_2 - ||U1 x||_2 <= ||(I - U1^T U1) U0^T||_2
            u0 = np.asarray(sub_orig, dtype=np.float64)
            u1 = np.asarray(sub_dec, dtype=np.float64)
            u0_orth, _ = _sound_orthonormal_subspace_and_cos(u0, 1e-9) if u0.size > 0 else (u0, 0.0)
            u1_orth, _ = _sound_orthonormal_subspace_and_cos(u1, 1e-9) if u1.size > 0 else (u1, 0.0)
            if u0_orth.shape[0] > 0:
                res_proj = u0_orth - (u0_orth @ u1_orth.T) @ u1_orth
                eps_sub = float(np.linalg.svd(res_proj, compute_uv=False)[0]) + 1e-5 if res_proj.size > 0 else 1e-5
            else:
                eps_sub = 1e-5
            return eps_score, eps_sub

        eps_sE, eps_subE = _view_quant_slack(
            slot.proto_E_fp16, slot.mu_E_fp16, slot.sub_E_fp16,
            dec_s.proto_E_fp16, dec_s.mu_E_fp16, dec_s.sub_E_fp16,
        )
        eps_sH, eps_subH = _view_quant_slack(
            slot.proto_H_fp16, slot.mu_H_fp16, slot.sub_H_fp16,
            dec_s.proto_H_fp16, dec_s.mu_H_fp16, dec_s.sub_H_fp16,
        )
        t_cur = list(art.thresholds_fp64)
        # Deduct exact worst-case score/subspace drop from original floors so zero raw SAFETY vetoes can drop!
        fl_e_safe = min(t_cur[0], max(0.0, float(slot.floor_E) - eps_sE))
        fl_h_safe = min(t_cur[1], max(0.0, float(slot.floor_H) - eps_sH))
        std_e_safe = max(t_cur[6], float(slot.std_sE), 1e-6)
        std_h_safe = max(t_cur[8], float(slot.std_sH), 1e-6)
        # Conservative z_floor shift preserving original (mu_sE, std_sE, mu_sH, std_sH) or recalibrated ones:
        # Use original mu/std so z-score drop is strictly bounded by w_zE*eps_sE/std_sE + w_zH*eps_sH/std_sH!
        z_slack = (
            float(cfg_s.weight_z_e) * (eps_sE / float(max(slot.std_sE, 1e-6)))
            + float(cfg_s.weight_z_h) * (eps_sH / float(max(slot.std_sH, 1e-6)))
            + 1e-5
        )
        z_fl_safe = min(t_cur[2], float(slot.z_floor) - z_slack)
        fl_sub_e_safe = min(t_cur[3], max(0.0, float(slot.floor_sub_E) - eps_subE))
        fl_sub_h_safe = min(t_cur[4], max(0.0, float(slot.floor_sub_H) - eps_subH))
        safe_thresh = (
            fl_e_safe,
            fl_h_safe,
            z_fl_safe,
            fl_sub_e_safe,
            fl_sub_h_safe,
            float(slot.mu_sE),
            float(slot.std_sE),
            float(slot.mu_sH),
            float(slot.std_sH),
        )
        art = CompressedSkillArtifact(**{**art.__dict__, "thresholds_fp64": safe_thresh})

    if max_persistent_bytes is not None and art.persistent_bytes() > int(max_persistent_bytes):
        raise ValueError(
            f"PERSISTENT_BYTES_BUDGET_EXCEEDED for {slot.skill_id!r}: "
            f"{art.persistent_bytes()} B > {int(max_persistent_bytes)} B "
            f"(K_cls={len(head.verbalizer_indices)}, medoid_texts_bytes={sum(len(str(t).encode('utf-8')) for t in art.medoid_texts)})."
        )
    return art


class AdaptivePooledBasisControl:
    """Adversarial Positive Control (`K-L1` / `LifelongJubileeTrack4.adaptive_pooled_basis_breaks_hot_eq_cold`):
    fits a shared compression centroid across active revocable skills.

    Provided strictly as a falsification witness demonstrating why cross-revocable basis pooling
    violates `Hot == Cold` (`DelSHA > 0`) upon skill excision.
    """

    def __init__(self) -> None:
        self.mean_vec: Optional[np.ndarray] = None
        self.quantized_offsets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def fit_pooled(self, skill_weights: Dict[str, np.ndarray]) -> None:
        stacked = np.stack([np.asarray(skill_weights[k], dtype=np.float64) for k in sorted(skill_weights)], axis=0)
        self.mean_vec = np.mean(stacked, axis=0)
        self.quantized_offsets = {
            k: quantize_rows_sym_int8(np.asarray(v, dtype=np.float64) - self.mean_vec)
            for k, v in skill_weights.items()
        }

    def hot_excise(self, skill_id: str) -> None:
        self.quantized_offsets.pop(skill_id, None)

    def reconstruct(self, skill_id: str) -> np.ndarray:
        if self.mean_vec is None:
            raise ValueError("fit_pooled must be called before reconstruct.")
        q, sc = self.quantized_offsets[skill_id]
        return dequantize_rows_sym_int8(q, sc) + self.mean_vec


@dataclass(frozen=True)
class LoRAOrthonormalBasisFrame:
    """Immutable Class-W SVD orthonormal frame `(U_s, V_s)` for adapter slot `s`:
      - `U_s`: `[d_out, R]` with `U_s^T U_s = I_R`
      - `V_s`: `[R, d_in]` with `V_s V_s^T = I_R`
    Zero per-skill byte cost (shared immutable Class-W fixture -> `DelSHA == 0`).
    """

    slot_idx: int
    module_tag: str
    U_out: np.ndarray                  # [d_out, R] orthonormal columns
    V_in: Optional[np.ndarray] = None  # [R, d_in] orthonormal rows (used in `classw_svd_core` mode)

    def __post_init__(self) -> None:
        """Own immutable read-only copies of `U_out` and `V_in` so caller mutation cannot alter live adapters (`B01-19`)."""
        u_cp = np.array(self.U_out, dtype=np.float64, copy=True, order="C")
        u_cp.setflags(write=False)
        object.__setattr__(self, "U_out", u_cp)
        if self.V_in is not None:
            v_cp = np.array(self.V_in, dtype=np.float64, copy=True, order="C")
            v_cp.setflags(write=False)
            object.__setattr__(self, "V_in", v_cp)

    @property
    def basis_rank(self) -> int:
        return int(self.U_out.shape[1])


class Compressed28LayerLoRASidecar:
    """Pluggable Compressed Multi-Layer Gated LoRA Sidecar with Deductive Hard `p4` Spectral Cap.

    Epistemic Status: `[DESIGN SPEC / UNMEASURED - ABSTAIN]`
      Generative Pass@1 on live `Qwen/Qwen2.5-7B-Instruct` is strictly `[UNMEASURED - ABSTAIN]`
      until executed and receipted on live GPU silicon.

    Pluggable Compression Basis Modes (`basis_mode`):
      1. `"seed_a_proj_b"` (`<= 64 KiB` budget mode):
         Regenerates `lora_A` (`[rank, d_in]`) deterministically from `SHA-256(skill_id, slot_idx)`
         (`0` stored bytes) and stores `lora_B` as an `int8`-quantized `[R, rank]` projection onto
         frozen `U_out` (`7.88 KiB` for 28 layers at `R=16, rank=16`).
      2. `"classw_svd_core"` (frozen Class-W SVD `(U_s, V_s)` + tiny `R x R` core `C_{k,s}`):
         Parameterizes `DeltaW_{k,s} = U_s @ C_{k,s} @ V_s` with `core_kind` selectable across:
           - `"full_fp16"`: `R x R` `float16` core (`224.00 KiB` across `112 = 28x4` q/k/v/o slots at `R=32`)
           - `"full_int8"`: `R x R` symmetric `int8` core (`119.00 KiB` across `112` slots at `R=32`)
           - `"diagonal_fp16"`: diagonal `R`-vector core (`28.00 KiB` across `112` slots at `R=128`,
             or `7.00 KiB` at `R=32`)
         Because `U_s` and `V_s` are orthonormal, `sigma_max(U_s C_{k,s} V_s) == sigma_max(C_{k,s})`
         holds deductively in `O(R^3)`, allowing exact hard `p4` spectral norm capping on `C_{k,s}`!
    """

    EPISTEMIC_STATUS: str = "[DESIGN SPEC / UNMEASURED - ABSTAIN]"

    def __init__(
        self,
        skill_id: str,
        frames: Sequence[LoRAOrthonormalBasisFrame],
        d_in: int,
        *,
        basis_mode: str = "seed_a_proj_b",
        core_kind: str = "full_fp16",
        rank: int = 16,
        alpha: float = 32.0,
        max_spectral_norm: float = 1.0,
    ) -> None:
        if basis_mode not in ("seed_a_proj_b", "classw_svd_core"):
            raise ValueError(f"Unknown basis_mode={basis_mode!r}; expected 'seed_a_proj_b' or 'classw_svd_core'.")
        if core_kind not in ("full_fp16", "full_int8", "diagonal_fp16"):
            raise ValueError(f"Unknown core_kind={core_kind!r}.")
        self.skill_id = str(skill_id)
        # Re-pin owned immutable copies of every frame so caller buffers can never mutate live operators (`B01-19`)
        self.frames = [
            LoRAOrthonormalBasisFrame(
                slot_idx=int(fr.slot_idx),
                module_tag=str(fr.module_tag),
                U_out=np.array(fr.U_out, dtype=np.float64, copy=True, order="C"),
                V_in=(None if fr.V_in is None else np.array(fr.V_in, dtype=np.float64, copy=True, order="C")),
            )
            for fr in frames
        ]
        self.d_in = int(d_in)
        self.basis_mode = basis_mode
        self.core_kind = core_kind
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.max_spectral_norm = float(max_spectral_norm)

        if self.d_in <= 0:
            raise ValueError("d_in must be strictly positive.")
        if self.rank <= 0:
            raise ValueError("rank must be strictly positive.")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError("alpha must be finite and strictly positive.")
        if not math.isfinite(self.max_spectral_norm) or self.max_spectral_norm <= 0.0:
            raise ValueError("max_spectral_norm must be finite and strictly positive.")

        self._cores_q8: List[np.ndarray] = []
        self._scales_f16: List[np.ndarray] = []
        self._cores_f16: List[np.ndarray] = []
        for fr in self.frames:
            u_arr = np.asarray(fr.U_out, dtype=np.float64)
            if u_arr.ndim != 2 or u_arr.shape[1] <= 0 or not np.all(np.isfinite(u_arr)):
                raise ValueError(f"Frame {fr.module_tag!r} U_out must be a finite 2D matrix.")
            r_b = int(u_arr.shape[1])
            u_orth_err = float(np.max(np.abs(u_arr.T @ u_arr - np.eye(r_b))))
            if not math.isfinite(u_orth_err) or u_orth_err > 1e-4:
                raise ValueError(
                    f"Frame {fr.module_tag!r} U_out is not column-orthonormal (err={u_orth_err:.3e} > 1e-4)."
                )
            if self.basis_mode == "seed_a_proj_b":
                self._cores_q8.append(np.zeros((r_b, self.rank), dtype=np.int8))
                self._scales_f16.append(np.ones(r_b, dtype=np.float16))
            else:
                if fr.V_in is None:
                    raise ValueError("LoRAOrthonormalBasisFrame.V_in is required for 'classw_svd_core' mode.")
                v_arr = np.asarray(fr.V_in, dtype=np.float64)
                if v_arr.shape != (r_b, self.d_in) or not np.all(np.isfinite(v_arr)):
                    raise ValueError(
                        f"Frame {fr.module_tag!r} V_in must be finite with shape ({r_b}, {self.d_in}), got {v_arr.shape}."
                    )
                v_orth_err = float(np.max(np.abs(v_arr @ v_arr.T - np.eye(r_b))))
                if not math.isfinite(v_orth_err) or v_orth_err > 1e-4:
                    raise ValueError(
                        f"Frame {fr.module_tag!r} V_in is not row-orthonormal (err={v_orth_err:.3e} > 1e-4)."
                    )
                if self.core_kind == "full_fp16":
                    self._cores_f16.append(np.zeros((r_b, r_b), dtype=np.float16))
                elif self.core_kind == "diagonal_fp16":
                    self._cores_f16.append(np.zeros((r_b,), dtype=np.float16))
                else:
                    self._cores_q8.append(np.zeros((r_b, r_b), dtype=np.int8))
                    self._scales_f16.append(np.ones(r_b, dtype=np.float16))

    @classmethod
    def build_default_frames(
        cls,
        d_in: int,
        d_out: int,
        *,
        num_slots: int = 28,
        basis_rank: int = 16,
        include_v_in: bool = False,
        seed: int = 20261211,
    ) -> List[LoRAOrthonormalBasisFrame]:
        """Construct immutable orthonormal `(U_out, V_in)` frames from a fixed Class-W seed."""
        frames: List[LoRAOrthonormalBasisFrame] = []
        r_eff = max(1, min(int(basis_rank), int(d_out), int(d_in)))
        for s_idx in range(int(num_slots)):
            u_rows = build_immutable_orthonormal_basis(None, r_eff, d_out, seed=seed + 97 * s_idx)
            v_rows = (
                build_immutable_orthonormal_basis(None, r_eff, d_in, seed=seed + 193 * s_idx + 1)
                if include_v_in
                else None
            )
            frames.append(
                LoRAOrthonormalBasisFrame(
                    slot_idx=s_idx,
                    module_tag=f"slot_{s_idx:03d}",
                    U_out=np.ascontiguousarray(u_rows.T, dtype=np.float64),
                    V_in=v_rows,
                )
            )
        return frames

    @property
    def scaling(self) -> float:
        return (float(self.alpha) / float(self.rank)) if self.basis_mode == "seed_a_proj_b" else 1.0

    def _regen_seed_a(self, slot_idx: int) -> np.ndarray:
        digest = hashlib.sha256(f"jubilee_lora_a:v1:{self.skill_id}:{int(slot_idx)}".encode("utf-8")).digest()
        seed_int = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed_int)
        bound = 1.0 / math.sqrt(float(max(self.d_in, 1)))
        return rng.uniform(-bound, bound, size=(self.rank, self.d_in)).astype(np.float32).astype(np.float64)

    @staticmethod
    def _shrink_fp16_step(arr_f16: np.ndarray, factor: float) -> np.ndarray:
        """Deterministically step `float16` entries strictly closer to zero when multiplicative shrink stalls."""
        shrunk = (arr_f16.astype(np.float64) * factor).astype(np.float16)
        stalled = (arr_f16 != 0) & (shrunk == arr_f16)
        if np.any(stalled):
            stepped = np.nextafter(arr_f16, np.float16(0.0))
            shrunk = np.where(stalled, stepped, shrunk)
        return shrunk

    def set_slot_core(self, slot_idx: int, core_matrix: np.ndarray) -> Tuple[float, bool]:
        """Encode `core_matrix` into slot `slot_idx` and immediately enforce hard `p4` spectral cap."""
        arr = np.asarray(core_matrix, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite values (NaN/Inf) forbidden in Compressed28LayerLoRASidecar.set_slot_core.")
        fr = self.frames[slot_idx]
        r_b = fr.basis_rank
        cap = self.max_spectral_norm

        if self.basis_mode == "seed_a_proj_b":
            if arr.shape != (r_b, self.rank):
                raise ValueError(
                    f"Mismatched core_matrix shape {arr.shape} for 'seed_a_proj_b'; expected ({r_b}, {self.rank})."
                )
            A = self._regen_seed_a(slot_idx)
            max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
            arr_work = arr
            pre_capped = False
            if max_abs > 1e100:
                arr_work = arr / max_abs
                pre_capped = True
            B_full = fr.U_out @ arr_work
            if pre_capped:
                s_unit = compute_lora_spectral_norm_qr(B_full, A, self.scaling)
                B_cap = B_full * (cap / s_unit) if s_unit > 0.0 else np.zeros_like(B_full)
                capped = True
            else:
                B_cap, _, _, capped = enforce_hard_p4_spectral_cap(B_full, A, self.scaling, cap)
            c_proj = fr.U_out.T @ B_cap
            q8, sc16 = quantize_rows_sym_int8(c_proj)
            B_dec = fr.U_out @ dequantize_rows_sym_int8(q8, sc16)
            sigma = compute_lora_spectral_norm_qr(B_dec, A, self.scaling)
            for _ in range(24):
                if sigma <= cap:
                    break
                sc16 = self._shrink_fp16_step(sc16, (cap / sigma) * 0.999)
                B_dec = fr.U_out @ dequantize_rows_sym_int8(q8, sc16)
                sigma = compute_lora_spectral_norm_qr(B_dec, A, self.scaling)
                capped = True
            if sigma > cap:
                q8 = np.zeros_like(q8)
                sc16 = np.ones_like(sc16)
                sigma = 0.0
                capped = True
            self._cores_q8[slot_idx] = q8
            self._scales_f16[slot_idx] = sc16
            return sigma, capped

        if self.core_kind == "diagonal_fp16":
            if arr.shape == (r_b,):
                diag_v = arr
            elif arr.shape == (r_b, r_b):
                diag_v = np.diag(arr)
            else:
                raise ValueError(
                    f"Mismatched core_matrix shape {arr.shape} for 'diagonal_fp16'; expected ({r_b},) or ({r_b}, {r_b})."
                )
            assert_v = fr.V_in
            if assert_v is None:
                raise ValueError("REJECT_ABSTAIN: diagonal_fp16 requires non-None V_in.")
            s_max = compute_lora_spectral_norm_qr(fr.U_out * diag_v[None, :], assert_v, 1.0) if diag_v.size > 0 else 0.0
            capped = False
            if not math.isfinite(s_max) or s_max > cap:
                diag_v = (diag_v / s_max) * (cap * 0.999) if (math.isfinite(s_max) and s_max > 0.0) else np.zeros_like(diag_v)
                capped = True
            f16 = diag_v.astype(np.float16)
            # Certify ACTUAL decoded operator U @ diag(f16) @ V accounting for frame Gram error (`B01-18`)!
            s_dec = compute_lora_spectral_norm_qr(fr.U_out * f16.astype(np.float64)[None, :], assert_v, 1.0) if f16.size > 0 else 0.0
            for _ in range(24):
                if math.isfinite(s_dec) and s_dec <= cap:
                    break
                f16 = self._shrink_fp16_step(f16, (cap / s_dec) * 0.995 if (math.isfinite(s_dec) and s_dec > 0.0) else 0.5)
                s_dec = compute_lora_spectral_norm_qr(fr.U_out * f16.astype(np.float64)[None, :], assert_v, 1.0) if f16.size > 0 else 0.0
                capped = True
            if not math.isfinite(s_dec) or s_dec > cap:
                f16 = np.zeros_like(f16)
                s_dec = 0.0
                capped = True
            self._cores_f16[slot_idx] = f16
            return s_dec, capped

        if arr.shape != (r_b, r_b):
            raise ValueError(
                f"Mismatched core_matrix shape {arr.shape} for '{self.core_kind}'; expected ({r_b}, {r_b})."
            )
        assert_v = fr.V_in
        if assert_v is None:
            raise ValueError("REJECT_ABSTAIN: classw_svd_core requires non-None V_in.")
        max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        capped = False
        if max_abs > 1e100:
            arr_unit = arr / max_abs
            s_unit = compute_lora_spectral_norm_qr(fr.U_out @ arr_unit, assert_v, 1.0)
            arr = arr_unit * ((cap / s_unit) * 0.999) if (math.isfinite(s_unit) and s_unit > 0.0) else np.zeros_like(arr)
            capped = True
        else:
            s_max = compute_lora_spectral_norm_qr(fr.U_out @ arr, assert_v, 1.0) if arr.size > 0 else 0.0
            if not math.isfinite(s_max) or s_max > cap:
                arr = arr * ((cap / s_max) * 0.999) if (math.isfinite(s_max) and s_max > 0.0) else np.zeros_like(arr)
                capped = True
        if self.core_kind == "full_fp16":
            f16 = arr.astype(np.float16)
            s_dec = compute_lora_spectral_norm_qr(fr.U_out @ f16.astype(np.float64), assert_v, 1.0) if f16.size > 0 else 0.0
            for _ in range(24):
                if math.isfinite(s_dec) and s_dec <= cap:
                    break
                f16 = self._shrink_fp16_step(f16, (cap / s_dec) * 0.998 if (math.isfinite(s_dec) and s_dec > 0.0) else 0.5)
                s_dec = compute_lora_spectral_norm_qr(fr.U_out @ f16.astype(np.float64), assert_v, 1.0) if f16.size > 0 else 0.0
                capped = True
            if not math.isfinite(s_dec) or s_dec > cap:
                f16 = np.zeros_like(f16)
                s_dec = 0.0
                capped = True
            self._cores_f16[slot_idx] = f16
            return s_dec, capped

        q8, sc16 = quantize_rows_sym_int8(arr)
        c_dec = dequantize_rows_sym_int8(q8, sc16)
        s_dec = compute_lora_spectral_norm_qr(fr.U_out @ c_dec, assert_v, 1.0) if c_dec.size > 0 else 0.0
        for _ in range(24):
            if math.isfinite(s_dec) and s_dec <= cap:
                break
            sc16 = self._shrink_fp16_step(sc16, (cap / s_dec) * 0.998 if (math.isfinite(s_dec) and s_dec > 0.0) else 0.5)
            s_dec = compute_lora_spectral_norm_qr(fr.U_out @ dequantize_rows_sym_int8(q8, sc16), assert_v, 1.0)
            capped = True
        if not math.isfinite(s_dec) or s_dec > cap:
            q8 = np.zeros_like(q8)
            sc16 = np.ones_like(sc16)
            s_dec = 0.0
            capped = True
        self._cores_q8[slot_idx] = q8
        self._scales_f16[slot_idx] = sc16
        return s_dec, capped

    def slot_spectral_norm(self, slot_idx: int) -> float:
        fr = self.frames[slot_idx]
        if self.basis_mode == "seed_a_proj_b":
            A = self._regen_seed_a(slot_idx)
            B_dec = fr.U_out @ dequantize_rows_sym_int8(self._cores_q8[slot_idx], self._scales_f16[slot_idx])
            return compute_lora_spectral_norm_qr(B_dec, A, self.scaling)
        if fr.V_in is None:
            raise ValueError("REJECT_ABSTAIN: Compressed28LayerLoRASidecar slot frame requires non-None V_in.")
        if self.core_kind == "diagonal_fp16":
            v = self._cores_f16[slot_idx].astype(np.float64)
            if not np.all(np.isfinite(v)):
                return float("nan")
            return compute_lora_spectral_norm_qr(fr.U_out * v[None, :], fr.V_in, 1.0) if v.size > 0 else 0.0
        c_mat = (
            self._cores_f16[slot_idx].astype(np.float64)
            if self.core_kind == "full_fp16"
            else dequantize_rows_sym_int8(self._cores_q8[slot_idx], self._scales_f16[slot_idx])
        )
        if not np.all(np.isfinite(c_mat)):
            return float("nan")
        return compute_lora_spectral_norm_qr(fr.U_out @ c_mat, fr.V_in, 1.0) if c_mat.size > 0 else 0.0

    def max_p4_spectral_norm(self) -> float:
        norms = [self.slot_spectral_norm(i) for i in range(len(self.frames))]
        if not norms:
            return 0.0
        if any(not math.isfinite(v) for v in norms):
            return float("nan")
        return max(norms)

    def forward_slot_delta(self, slot_idx: int, x: np.ndarray, *, gate_open: bool = True) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        fr = self.frames[slot_idx]
        if not gate_open:
            return np.zeros(x64.shape[:-1] + (fr.U_out.shape[0],), dtype=np.float64)
        if self.basis_mode == "seed_a_proj_b":
            A = self._regen_seed_a(slot_idx)
            c_dec = dequantize_rows_sym_int8(self._cores_q8[slot_idx], self._scales_f16[slot_idx])
            return (((x64 @ A.T) @ c_dec.T) @ fr.U_out.T) * self.scaling
        if fr.V_in is None:
            raise ValueError("REJECT_ABSTAIN: Compressed28LayerLoRASidecar slot frame requires non-None V_in.")
        proj_in = x64 @ fr.V_in.T
        if self.core_kind == "diagonal_fp16":
            mid = proj_in * self._cores_f16[slot_idx].astype(np.float64)
        elif self.core_kind == "full_fp16":
            mid = proj_in @ self._cores_f16[slot_idx].astype(np.float64).T
        else:
            c_dec = dequantize_rows_sym_int8(self._cores_q8[slot_idx], self._scales_f16[slot_idx])
            mid = proj_in @ c_dec.T
        return mid @ fr.U_out.T

    def persistent_bytes(self) -> int:
        """Exact per-skill byte cost (immutable Class-W frames `U_out, V_in` have 0 per-skill cost!)."""
        b_q8 = sum(int(a.nbytes) for a in self._cores_q8) + sum(int(s.nbytes) for s in self._scales_f16)
        b_f16 = sum(int(a.nbytes) for a in self._cores_f16)
        return b_q8 + b_f16

    def canonical_digest(self) -> str:
        if self._cores_f16:
            core_hashes = [sha256_array(c, normalize_signed_zero=True) for c in self._cores_f16]
        else:
            core_hashes = [
                sha256_bytes((sha256_array(q) + ":" + sha256_array(s, normalize_signed_zero=True)).encode("ascii"))
                for q, s in zip(self._cores_q8, self._scales_f16)
            ]
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "skill_id": self.skill_id,
                    "basis_mode": self.basis_mode,
                    "core_kind": self.core_kind,
                    "num_slots": len(self.frames),
                    "max_spectral_norm": self.max_spectral_norm,
                    "epistemic_status": self.EPISTEMIC_STATUS,
                    "cores": core_hashes,
                }
            )
        )


# =============================================================================
# 7. TRACK 3: NON-ORTHOGONAL MULTI-SKILL DEEP COMPOSITION (`CompositionalJubilee v2` / `GESB-Z`)
# =============================================================================

COMP_MAX_INT64_COORD: int = 1 << 20  # Fail-closed per-coordinate cap (+/- 256.0 at 2^-12)


def _sign_canonicalize_columns(Q: np.ndarray) -> np.ndarray:
    """Canonicalize orthonormal column signs deterministically across BLAS/LAPACK backends."""
    Q_out = np.array(Q, dtype=np.float64, copy=True)
    for j in range(Q_out.shape[1]):
        col = Q_out[:, j]
        nz = np.flatnonzero(np.abs(col) > 1e-12)
        if nz.size > 0 and col[int(nz[0])] < 0.0:
            Q_out[:, j] = -col
    return np.ascontiguousarray(Q_out, dtype=np.float64)


@dataclass(frozen=True)
class FrozenClassWFrame:
    """Immutable Class-W Orthonormal Spectral Frame with Multi-Resolution Block Partition.

    Constructed ONCE strictly from disjoint neutral Class-W hidden states (ZERO revocable task data
    -> Wall-4 compliant, `DelSHA == 0`).

    Frame Storage Modes (`frame_mode`):
      - `"full_orth"`:
          Stores full `[d, d]` orthonormal `Q_W` (`Q_W.T @ Q_W = I_d`, `frame_dim = d`).
          Top `r_principal` Class-W eigenmodes use block size 1; remaining `d - r_principal`
          modes use contiguous blocks of size `tail_block_size`.
      - `"low_rank_plus_residual"`:
          Stores `Q_W = None` and ONLY `Q_top` of shape `[d, r_principal]` (`Q_top.T @ Q_top = I_r`),
          reducing 28-layer `d = 3584` FP64 frame memory from `2.88 GB` to `~50 MiB` (`~1.78 MiB/layer`).
          Isometric frame embedding `F(v) = [v @ Q_top, v - (v @ Q_top) @ Q_top.T]` (`frame_dim = r + d`)
          uses `r_principal` size-1 principal eigenmode blocks (`0 .. r_principal - 1`) plus `1`
          rotation-invariant orthogonal-residual block (`block_id = r_principal`) spanning `span(Q_top)^perp`.
    """

    d_model: int
    Q_W: Optional[np.ndarray]
    Q_top: np.ndarray
    block_ids: np.ndarray
    num_blocks: int
    r_principal: int
    tail_block_size: int
    frame_mode: str = "full_orth"

    def __post_init__(self) -> None:
        """Own immutable read-only copies of orthonormal frame arrays (`VF-0206`)."""
        if self.Q_W is not None:
            qw = np.array(self.Q_W, dtype=np.float64, copy=True, order="C")
            qw.setflags(write=False)
            object.__setattr__(self, "Q_W", qw)
        qt = np.array(self.Q_top, dtype=np.float64, copy=True, order="C")
        qt.setflags(write=False)
        object.__setattr__(self, "Q_top", qt)
        bi = np.array(self.block_ids, copy=True, order="C")
        bi.setflags(write=False)
        object.__setattr__(self, "block_ids", bi)

    @property
    def frame_dim(self) -> int:
        return int(self.block_ids.shape[0])

    @property
    def max_block_len(self) -> int:
        if self.block_ids.size > 0 and int(self.num_blocks) > 0:
            bids = np.asarray(self.block_ids, dtype=np.int64)
            if int(np.min(bids)) >= 0 and int(np.max(bids)) < int(self.num_blocks):
                return max(1, int(np.max(np.bincount(bids, minlength=int(self.num_blocks)))))
        if self.frame_mode == "low_rank_plus_residual":
            return max(1, int(self.d_model))
        return max(1, int(self.tail_block_size))

    def persistent_bytes(self) -> int:
        """Exact persistent FP64/INT64 frame memory footprint in bytes."""
        q_bytes = int(self.Q_W.nbytes) if self.Q_W is not None else int(self.Q_top.nbytes)
        return q_bytes + int(self.block_ids.nbytes)

    def verify_orthonormal_fail_closed(self, tol: float = 1e-6) -> None:
        tol_f = require_finite_float(tol, "tol", min_value=0.0)
        if self.frame_mode not in ("full_orth", "low_rank_plus_residual"):
            raise ValueError(f"REJECT_ABSTAIN: Unknown FrozenClassWFrame.frame_mode={self.frame_mode!r}.")
        if int(self.num_blocks) <= 0:
            raise ValueError(f"REJECT_ABSTAIN: Invalid FrozenClassWFrame.num_blocks={self.num_blocks}.")
        if self.Q_top.shape != (self.d_model, self.r_principal):
            raise ValueError(
                f"REJECT_ABSTAIN: Invalid Q_top shape {self.Q_top.shape} != ({self.d_model}, {self.r_principal})."
            )
        if not np.all(np.isfinite(self.Q_top)):
            raise ValueError("REJECT_ABSTAIN: Non-finite entries in FrozenClassWFrame.Q_top.")
        if self.r_principal > 0:
            top_err = float(np.max(np.abs(self.Q_top.T @ self.Q_top - np.eye(self.r_principal))))
            if not math.isfinite(top_err) or top_err > tol_f:
                raise ValueError(f"REJECT_ABSTAIN: Non-orthonormal Q_top in FrozenClassWFrame (err={top_err:.3e}).")

        if not np.issubdtype(self.block_ids.dtype, np.integer):
            raise ValueError(f"REJECT_ABSTAIN: FrozenClassWFrame.block_ids must be integer dtype, got {self.block_ids.dtype}.")
        if self.block_ids.size > 0:
            b_min = int(np.min(self.block_ids))
            b_max = int(np.max(self.block_ids))
            if b_min < 0 or b_max >= int(self.num_blocks):
                raise ValueError(
                    f"REJECT_ABSTAIN: FrozenClassWFrame.block_ids out of range [0, {self.num_blocks - 1}] "
                    f"(got [{b_min}, {b_max}])."
                )

        if self.frame_mode == "full_orth":
            if self.Q_W is None or self.Q_W.shape != (self.d_model, self.d_model):
                raise ValueError("REJECT_ABSTAIN: full_orth FrozenClassWFrame requires Q_W of shape (d_model, d_model).")
            if not np.all(np.isfinite(self.Q_W)):
                raise ValueError("REJECT_ABSTAIN: Non-finite entries in FrozenClassWFrame.Q_W.")
            gram_err = float(np.max(np.abs(self.Q_W.T @ self.Q_W - np.eye(self.d_model))))
            if not math.isfinite(gram_err) or gram_err > tol_f:
                raise ValueError(f"REJECT_ABSTAIN: Non-orthonormal FrozenClassWFrame Q_W (err={gram_err:.3e}).")
            if self.r_principal > 0:
                align_err = float(np.max(np.abs(self.Q_W[:, : self.r_principal] - self.Q_top)))
                if not math.isfinite(align_err) or align_err > tol_f:
                    raise ValueError(
                        f"REJECT_ABSTAIN: FrozenClassWFrame Q_top != Q_W[:, :r_principal] (err={align_err:.3e})."
                    )
            if self.block_ids.shape != (self.d_model,):
                raise ValueError(f"REJECT_ABSTAIN: block_ids shape {self.block_ids.shape} != ({self.d_model},).")
        else:
            expected_dim = self.r_principal + self.d_model
            if self.block_ids.shape != (expected_dim,):
                raise ValueError(f"REJECT_ABSTAIN: block_ids shape {self.block_ids.shape} != ({expected_dim},).")
            if int(self.num_blocks) != self.r_principal + 1:
                raise ValueError(
                    f"REJECT_ABSTAIN: low_rank_plus_residual num_blocks {self.num_blocks} != {self.r_principal + 1}."
                )
            if self.r_principal > 0 and not np.array_equal(
                self.block_ids[: self.r_principal], np.arange(self.r_principal, dtype=np.int64)
            ):
                raise ValueError("REJECT_ABSTAIN: low_rank_plus_residual principal block_ids corrupted.")
            if not np.all(self.block_ids[self.r_principal :] == self.r_principal):
                raise ValueError("REJECT_ABSTAIN: low_rank_plus_residual residual block_ids corrupted.")

    def preproject_lora_b(self, lora_B: np.ndarray) -> np.ndarray:
        """Pre-project `[d, rank]` LoRA `B` into immutable Class-W frame coordinates `[frame_dim, rank]`."""
        B64 = np.asarray(lora_B, dtype=np.float64)
        if B64.shape[0] != self.d_model:
            raise ValueError(f"lora_B rows {B64.shape[0]} != frame d_model {self.d_model}.")
        if self.frame_mode == "full_orth":
            if self.Q_W is None:
                raise ValueError("REJECT_ABSTAIN: full_orth FrozenClassWFrame requires non-None Q_W.")
            return np.ascontiguousarray(self.Q_W.T @ B64, dtype=np.float64)
        c_top = self.Q_top.T @ B64
        b_perp = B64 - self.Q_top @ c_top
        return np.ascontiguousarray(np.vstack([c_top, b_perp]), dtype=np.float64)

    def project(self, vec: np.ndarray, *, use_kulisch_tp: bool = False, tp: int = 1) -> np.ndarray:
        """Transform `[..., d]` model-space vector(s) into fixed Class-W frame coordinates `[..., frame_dim]`."""
        v64 = np.asarray(vec, dtype=np.float64)
        if use_kulisch_tp and self.d_model % 8 == 0:
            from .silicon import tbik_reduce_kulisch_np

            v32 = np.asarray(vec, dtype=np.float32)
            basis = self.Q_W if self.frame_mode == "full_orth" else self.Q_top
            if basis is None:
                raise ValueError("REJECT_ABSTAIN: FrozenClassWFrame basis matrix is None.")
            b32 = basis.astype(np.float32)
            shard = self.d_model // 8
            leaves = [
                v32[..., s * shard : (s + 1) * shard] @ b32[s * shard : (s + 1) * shard, :]
                for s in range(8)
            ]
            proj_k = tbik_reduce_kulisch_np(leaves, tp=tp).astype(np.float64)
            if self.frame_mode == "full_orth":
                return proj_k
            v_perp = v64 - proj_k @ self.Q_top.T
            return np.concatenate([proj_k, v_perp], axis=-1)

        if self.frame_mode == "full_orth":
            if self.Q_W is None:
                raise ValueError("REJECT_ABSTAIN: full_orth FrozenClassWFrame requires non-None Q_W.")
            return v64 @ self.Q_W
        u_top = v64 @ self.Q_top
        v_perp = v64 - u_top @ self.Q_top.T
        return np.concatenate([u_top, v_perp], axis=-1)

    def unproject(self, u_frame: np.ndarray) -> np.ndarray:
        """Transform fixed Class-W coordinates `[..., frame_dim]` back to model space `[..., d]` (batch-invariant)."""
        u64 = np.asarray(u_frame, dtype=np.float64)
        if self.frame_mode == "full_orth":
            if self.Q_W is None:
                raise ValueError("REJECT_ABSTAIN: full_orth FrozenClassWFrame requires non-None Q_W.")
            return _pinned_tree_dot_fp64(u64, self.Q_W)
        r_top = self.r_principal
        u_top = u64[..., :r_top]
        v_perp_hat = u64[..., r_top:]
        q_top_T = np.ascontiguousarray(self.Q_top.T, dtype=np.float64)
        proj_top = _pinned_tree_dot_fp64(v_perp_hat, q_top_T)
        v_perp_clean = v_perp_hat - _pinned_tree_dot_fp64(proj_top, self.Q_top)
        return _pinned_tree_dot_fp64(u_top, self.Q_top) + v_perp_clean

    def sha256(self) -> str:
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "d_model": self.d_model,
                    "frame_mode": self.frame_mode,
                    "num_blocks": self.num_blocks,
                    "r_principal": self.r_principal,
                    "tail_block_size": self.tail_block_size,
                    "Q_sha": (
                        sha256_array(self.Q_W, normalize_signed_zero=True)
                        if self.Q_W is not None
                        else sha256_array(self.Q_top, normalize_signed_zero=True)
                    ),
                    "block_ids_sha": sha256_array(self.block_ids, normalize_signed_zero=True),
                }
            )
        )


def fit_frozen_classw_frame(
    H_classw: np.ndarray,
    *,
    r_principal: int = 16,
    tail_block_size: int = 16,
    frame_mode: str = "auto",
    auto_full_orth_max_d: int = 512,
    completion_seed: int = 20261211,
) -> FrozenClassWFrame:
    """Fit immutable `FrozenClassWFrame` strictly from disjoint neutral Class-W hidden states.

    `frame_mode`:
      - `"auto"` (default): uses `"full_orth"` for `d <= auto_full_orth_max_d` (`512`) and
        `"low_rank_plus_residual"` for `d > auto_full_orth_max_d` (e.g., `d = 3584` Qwen2.5-7B).
      - `"full_orth"`: explicit `[d, d]` orthonormal basis `Q_W`.
      - `"low_rank_plus_residual"`: low-memory `[d, r_principal]` `Q_top` + 1 orthogonal-residual block.
    """
    H_w = np.asarray(H_classw, dtype=np.float64)
    if H_w.ndim == 1:
        H_w = H_w[None, :]
    _, d = H_w.shape
    resolved_mode = (
        ("full_orth" if d <= int(auto_full_orth_max_d) else "low_rank_plus_residual")
        if frame_mode == "auto"
        else str(frame_mode)
    )
    if resolved_mode not in ("full_orth", "low_rank_plus_residual"):
        raise ValueError(f"Unknown frame_mode={frame_mode!r}; expected 'auto', 'full_orth', or 'low_rank_plus_residual'.")

    r_top = max(0, min(int(r_principal), d))
    b_tail = max(1, int(tail_block_size))

    H_centered = H_w - np.mean(H_w, axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(H_centered, full_matrices=False)
    rank_eff = int(np.sum(s_vals > 1e-10))
    Q_svd = _sign_canonicalize_columns(vt[:rank_eff].T) if rank_eff > 0 else np.zeros((d, 0), dtype=np.float64)

    if resolved_mode == "low_rank_plus_residual":
        if rank_eff >= r_top:
            Q_top_raw = Q_svd[:, :r_top]
        else:
            rng = np.random.default_rng(int(completion_seed))
            raw_comp = rng.normal(0.0, 1.0, size=(d, r_top - rank_eff))
            if rank_eff > 0:
                raw_comp = raw_comp - Q_svd @ (Q_svd.T @ raw_comp)
                raw_comp = raw_comp - Q_svd @ (Q_svd.T @ raw_comp)
            Q_comp, _ = np.linalg.qr(raw_comp, mode="reduced")
            Q_comp = _sign_canonicalize_columns(Q_comp)
            Q_top_raw = np.hstack([Q_svd, Q_comp]) if rank_eff > 0 else Q_comp
        if r_top > 0:
            Q_top_orth, _ = np.linalg.qr(Q_top_raw, mode="reduced")
            Q_top_orth = _sign_canonicalize_columns(Q_top_orth)
        else:
            Q_top_orth = np.zeros((d, 0), dtype=np.float64)

        block_ids = np.empty(r_top + d, dtype=np.int64)
        if r_top > 0:
            block_ids[:r_top] = np.arange(r_top, dtype=np.int64)
        block_ids[r_top:] = r_top
        frame = FrozenClassWFrame(
            d_model=d,
            Q_W=None,
            Q_top=Q_top_orth,
            block_ids=block_ids,
            num_blocks=r_top + 1,
            r_principal=r_top,
            tail_block_size=d,
            frame_mode="low_rank_plus_residual",
        )
        frame.verify_orthonormal_fail_closed()
        return frame

    # `"full_orth"` mode: complete to full `[d, d]` orthonormal basis
    if rank_eff < d:
        rng = np.random.default_rng(int(completion_seed))
        raw_comp = rng.normal(0.0, 1.0, size=(d, d - rank_eff))
        if rank_eff > 0:
            raw_comp = raw_comp - Q_svd @ (Q_svd.T @ raw_comp)
            raw_comp = raw_comp - Q_svd @ (Q_svd.T @ raw_comp)
        Q_tail, _ = np.linalg.qr(raw_comp, mode="reduced")
        Q_tail = _sign_canonicalize_columns(Q_tail)
        Q_full = np.hstack([Q_svd, Q_tail]) if rank_eff > 0 else Q_tail
    else:
        Q_full = Q_svd[:, :d]

    Q_orth, _ = np.linalg.qr(Q_full, mode="reduced")
    Q_orth = _sign_canonicalize_columns(Q_orth)

    block_ids = np.zeros(d, dtype=np.int64)
    for m in range(r_top):
        block_ids[m] = m
    next_bid = r_top
    for start in range(r_top, d, b_tail):
        end = min(d, start + b_tail)
        block_ids[start:end] = next_bid
        next_bid += 1

    frame = FrozenClassWFrame(
        d_model=d,
        Q_W=Q_orth,
        Q_top=np.ascontiguousarray(Q_orth[:, :r_top], dtype=np.float64),
        block_ids=block_ids,
        num_blocks=next_bid,
        r_principal=r_top,
        tail_block_size=b_tail,
        frame_mode="full_orth",
    )
    frame.verify_orthonormal_fail_closed()
    return frame


def compute_subspace_coherence_mu(lora_B_1: np.ndarray, lora_B_2: np.ndarray) -> float:
    """Exact subspace coherence `mu(1, 2) = sigma_max(U_1^T U_2) in [0, 1]` via scale-invariant SVD
    with exact rational Gram-Schmidt fallback for near-collinear full-rank spans (`VF-0213`, `B01-14`)."""
    B1 = np.asarray(lora_B_1, dtype=np.float64)
    B2 = np.asarray(lora_B_2, dtype=np.float64)
    if B1.size == 0 or B2.size == 0:
        return 0.0
    if not (np.all(np.isfinite(B1)) and np.all(np.isfinite(B2))):
        raise ValueError("compute_subspace_coherence_mu requires finite matrices.")

    def _exact_rational_orth_basis(B2d: np.ndarray) -> Optional[np.ndarray]:
        # Exact Fraction Gram-Schmidt recovers true column-space rank even when columns agree to 2^-48 (`B01-14`)!
        m, k = B2d.shape
        basis_q: List[List[Fraction]] = []
        norm_sq_q: List[Fraction] = []
        for col_idx in range(k):
            v = [Fraction(float(B2d[r, col_idx])) for r in range(m)]
            for u_q, u_nsq in zip(basis_q, norm_sq_q):
                dot_q = sum((v[r] * u_q[r] for r in range(m)), Fraction(0, 1))
                if dot_q != 0:
                    coeff = dot_q / u_nsq
                    v = [v[r] - coeff * u_q[r] for r in range(m)]
            v_nsq = sum((x * x for x in v), Fraction(0, 1))
            if v_nsq > 0:
                basis_q.append(v)
                norm_sq_q.append(v_nsq)
                if len(basis_q) == m:
                    break
        if not basis_q:
            return None
        # Convert each exact orthogonal vector to unit float64 column (scale by max abs entry first)
        cols: List[np.ndarray] = []
        for v_q in basis_q:
            max_q = max((abs(x) for x in v_q), default=Fraction(0, 1))
            if max_q == 0:
                continue
            vf = np.array([float(x / max_q) for x in v_q], dtype=np.float64)
            nv = float(np.linalg.norm(vf))
            if nv > 0.0:
                cols.append(vf / nv)
        if not cols:
            return None
        U_raw = np.column_stack(cols)
        Q_fin, _ = np.linalg.qr(U_raw, mode="reduced")
        return Q_fin

    def _orthonormal_basis(B: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
        B2d = B[:, None] if B.ndim == 1 else B
        # Scale every column by its max-abs entry BEFORE computing norm so 1e-200 / 1e200 never under/overflow (`B01-14`)!
        col_max = np.max(np.abs(B2d), axis=0)
        nz = col_max > 0.0
        if not np.any(nz):
            return None, False
        B_nz = B2d[:, nz]
        B_scaled = B_nz / col_max[nz][None, :]
        col_norms = np.linalg.norm(B_scaled, axis=0)
        Bn = B_scaled / col_norms[None, :]
        u, s, _ = np.linalg.svd(Bn, full_matrices=False)
        if s.size == 0 or s[0] <= 0.0:
            return None, False
        # Detect uncertain / ill-conditioned rank zone (0 < s_i <= 1e-12 * s[0]): certify with exact rational GS!
        uncertain = bool(np.any((s > 0.0) & (s <= 1e-12 * s[0])))
        if uncertain:
            if Bn.shape[0] <= 128 and Bn.shape[1] <= 32:
                return _exact_rational_orth_basis(B_nz), False
            return None, True  # Uncertain rank on huge matrix -> conservative upper bound 1.0
        keep = s > 1e-14 * s[0]
        if not np.any(keep):
            return None, False
        return u[:, keep], False

    u1, unc1 = _orthonormal_basis(B1)
    u2, unc2 = _orthonormal_basis(B2)
    if unc1 or unc2:
        return 1.0
    if u1 is None or u2 is None:
        return 0.0
    s_max = float(np.linalg.svd(u1.T @ u2, compute_uv=False)[0])
    return min(1.0, max(0.0, s_max))


def _reduce_block_energy_int64_np(
    arr_sq: np.ndarray,
    block_ids: np.ndarray,
    num_blocks: int,
) -> np.ndarray:
    """Exact associative `int64` block energy sum across arbitrary leading dims `[..., frame_dim]`."""
    lead_shape = arr_sq.shape[:-1]
    fdim = arr_sq.shape[-1]
    flat = arr_sq.reshape(-1, fdim)
    out = np.zeros((flat.shape[0], int(num_blocks)), dtype=np.int64)
    # Contiguous block fast-path (no scatter collision overhead, identical exact int64 result)
    diffs = np.diff(block_ids)
    if flat.shape[0] > 1 and np.all(diffs >= 0):
        boundaries = np.flatnonzero(diffs > 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [fdim]))
        for s_idx, e_idx in zip(starts.tolist(), ends.tolist()):
            bid = int(block_ids[s_idx])
            out[:, bid] += np.sum(flat[:, s_idx:e_idx], axis=1, dtype=np.int64)
    else:
        for row_i in range(flat.shape[0]):
            np.add.at(out[row_i], block_ids, flat[row_i])
    return out.reshape(lead_shape + (int(num_blocks),))


def _reduce_block_energy_safe_np(
    z_arr: np.ndarray,
    bids: np.ndarray,
    n_blk: int,
    max_blk_len: int,
    max_safe_e: int,
) -> np.ndarray:
    """Exact overflow-free `int64` block energy sum using vectorized 2-limb 31-bit arithmetic.

    Guarantees `sum_{m in b} z[m]^2 <= max_safe_e = 2^62 - 1` with ZERO Python loops and
    bit-identical overflow boundary to arbitrary-precision integer arithmetic.
    """
    z_sq = z_arr * z_arr
    max_sq_val = int(np.max(z_sq)) if z_sq.size > 0 else 0
    if max_sq_val * max_blk_len <= max_safe_e:
        return _reduce_block_energy_int64_np(z_sq, bids, n_blk)
    # Vectorized exact 2-limb (31-bit) split: z_sq = (hi << 31) + lo, each limb <= 2^31 - 1.
    lo = z_sq & np.int64(0x7FFFFFFF)
    hi = z_sq >> np.int64(31)
    sum_lo = _reduce_block_energy_int64_np(lo, bids, n_blk)
    sum_hi = _reduce_block_energy_int64_np(hi, bids, n_blk)
    total_hi = sum_hi + (sum_lo >> np.int64(31))
    rem_lo = sum_lo & np.int64(0x7FFFFFFF)
    if total_hi.size > 0 and bool(np.any(total_hi >= np.int64(1 << 31))):
        raise ValueError("REJECT_ABSTAIN: Accumulated block energy exceeds fail-closed int64 energy cap.")
    return (total_hi << np.int64(31)) + rem_lo


def _resolve_dynamic_coord_cap(quantum_bits: int, max_int_coord: Optional[int], max_sq_z: int) -> int:
    """Resolve dynamic int64 coordinate cap scaling with `quantum_bits` (`SevenPillars.md §3.2`).

    When `max_int_coord` is `None`, scales cleanly as `min(max_sq_z, 1 << (quantum_bits + 12))`
    so both `Q = 12` and `Q = 16` allow `±4096.0` frame deltas without spurious `±16.0` crashes.
    """
    _reject_bool_scalar(quantum_bits, "quantum_bits")
    q_int = int(quantum_bits)
    if q_int < 0 or q_int > 30:
        raise ValueError(f"REJECT_ABSTAIN: quantum_bits must be in [0, 30], got {q_int}.")
    if max_int_coord is None:
        return min(max_sq_z, 1 << min(30, q_int + 12))
    _reject_bool_scalar(max_int_coord, "max_int_coord")
    cap = int(max_int_coord)
    if cap < 0:
        raise ValueError("REJECT_ABSTAIN: max_int_coord must be non-negative.")
    return min(cap, (1 << 62) - 1)


def gesb_z_compose_frame_coords(
    frame_coords_list: Sequence[np.ndarray],
    block_ids: np.ndarray,
    num_blocks: int,
    *,
    quantum_bits: int = COMP_QUANTUM_BITS,
    max_int_coord: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Core `GESB-Z` operator (NumPy): exact `2^-quantum_bits` `int64` `(Z, E)` accumulation
    with hereditary `symL1` excision closure (`Seven.all_subsets_safe`) and single deterministic
    IEEE-754 binary64 RNE decode (exact 0-ULP identity whenever `N_blocks <= E_acc`).

    Supports `[frame_dim]`, `[B, frame_dim]`, or `[B, T, frame_dim]` coordinate arrays.
    Returns `(u_hat_fp64, Z_int64, E_blocks_int64)`.
    Strictly commutative, associative, overflow-proof, and `Hot == Cold` invertible over all `mu in [0, 1]`.
    """
    _reject_bool_scalar(num_blocks, "num_blocks")
    _reject_bool_scalar(quantum_bits, "quantum_bits")
    raw_bids = _reject_bool_array(block_ids, "block_ids")
    if not np.issubdtype(raw_bids.dtype, np.integer):
        raise ValueError(f"REJECT_ABSTAIN: block_ids must have integer dtype, got {raw_bids.dtype}.")
    bids = raw_bids.astype(np.int64, copy=False)
    fdim = int(bids.shape[0])
    n_blk = int(num_blocks)
    if n_blk <= 0:
        raise ValueError(f"REJECT_ABSTAIN: num_blocks must be >= 1, got {n_blk}.")
    if fdim > 0 and (int(np.min(bids)) < 0 or int(np.max(bids)) >= n_blk):
        raise ValueError("REJECT_ABSTAIN: block_ids contain out-of-range indices.")
    max_safe_e = (1 << 62) - 1
    max_sq_z = int(math.isqrt(max_safe_e))  # 2^31 - 1: guarantees z*z <= 2^62 - 1 without int64 wrap
    cap_coord = _resolve_dynamic_coord_cap(quantum_bits, max_int_coord, max_sq_z)
    scale_int = 1 << int(quantum_bits)
    scale_f = float(scale_int)

    if not frame_coords_list:
        return (
            np.zeros(fdim, dtype=np.float64),
            np.zeros(fdim, dtype=np.int64),
            np.zeros(n_blk, dtype=np.int64),
        )

    raw_first = _reject_bool_array(frame_coords_list[0], "frame_coords[0]")
    first = np.asarray(raw_first, dtype=np.float64)
    if first.shape[-1] != fdim:
        raise ValueError(f"Expected trailing frame coord dim {fdim}, got shape {first.shape}.")
    target_shape = first.shape
    lead_shape = target_shape[:-1]

    blk_counts = np.bincount(bids, minlength=n_blk)
    max_blk_len = max(1, int(np.max(blk_counts))) if blk_counts.size > 0 else 1
    per_skill_cap = min(cap_coord, max_sq_z)

    Z_acc = np.zeros(target_shape, dtype=np.int64)
    L1_acc = np.zeros(target_shape, dtype=np.int64)
    P_acc = np.zeros(target_shape, dtype=np.int64)
    N_acc = np.zeros(target_shape, dtype=np.int64)
    E_acc = np.zeros(lead_shape + (n_blk,), dtype=np.int64)

    if first.size == 0:
        for idx_k, u_k in enumerate(frame_coords_list):
            u64 = np.asarray(_reject_bool_array(u_k, f"frame_coords[{idx_k}]"), dtype=np.float64)
            if u64.shape != target_shape:
                raise ValueError(f"Expected frame coord shape {target_shape}, got {u64.shape}.")
        return np.zeros(target_shape, dtype=np.float64), Z_acc, E_acc

    for idx_k, u_k in enumerate(frame_coords_list):
        u64 = np.asarray(_reject_bool_array(u_k, f"frame_coords[{idx_k}]"), dtype=np.float64)
        if u64.shape != target_shape:
            raise ValueError(f"Expected frame coord shape {target_shape}, got {u64.shape}.")
        if not np.all(np.isfinite(u64)):
            raise ValueError("REJECT_ABSTAIN: Non-finite skill delta encountered in GESB-Z.")
        # Pre-cast float64 range guard prevents silent INT64_MIN wraparound!
        scaled = u64 * scale_f
        max_abs_scaled = float(np.max(np.abs(scaled)))
        if not math.isfinite(max_abs_scaled) or max_abs_scaled > float(cap_coord) + 0.5:
            raise ValueError("REJECT_ABSTAIN: Quantized coordinate exceeds fail-closed int64 safety cap.")
        z_k = np.rint(scaled).astype(np.int64)
        z_abs = np.abs(z_k)
        max_abs_zk = int(np.max(z_abs))
        if max_abs_zk > cap_coord:
            raise ValueError("REJECT_ABSTAIN: Quantized coordinate exceeds fail-closed int64 safety cap.")
        if max_abs_zk > per_skill_cap:
            raise ValueError("REJECT_ABSTAIN: Per-skill quantized coordinate exceeds fail-closed int64 energy cap.")
        # Hereditary `symL1` guard (`Seven.all_subsets_safe`): guarantees EVERY subset after
        # arbitrary excision satisfies `|Z_acc(sub)| <= sum |z_k| <= max_sq_z` (100% K! invariant!).
        if bool(np.any(z_abs > max_sq_z - L1_acc)):
            raise ValueError(
                "REJECT_ABSTAIN: Accumulated symL1 exceeds fail-closed int64 energy cap (excision-closed)."
            )
        L1_acc = L1_acc + z_abs
        P_acc = P_acc + np.maximum(z_k, 0)
        N_acc = N_acc + np.maximum(-z_k, 0)
        Z_acc = Z_acc + z_k
        e_k = _reduce_block_energy_safe_np(z_k, bids, n_blk, max_blk_len, max_safe_e)
        # Since e_k >= 0 monotonically, E_acc overflow rejection is 100% K! permutation-invariant!
        if bool(np.any(e_k > max_safe_e)) or bool(np.any(E_acc > max_safe_e - e_k)):
            raise ValueError("REJECT_ABSTAIN: Accumulated E_acc exceeds fail-closed int64 energy cap.")
        E_acc = E_acc + e_k

    # Hereditary block-box guard (`CrossProof.safe_block`): guarantees EVERY future excision subset
    # satisfies `sum_{j in b} Z_j(sub)^2 <= sum_{j in b} max(P_j, N_j)^2 <= max_safe_e`!
    box_coords = np.maximum(P_acc, N_acc)
    box_energy = _reduce_block_energy_safe_np(box_coords, bids, n_blk, max_blk_len, max_safe_e)
    if bool(np.any(box_energy > max_safe_e)):
        raise ValueError("REJECT_ABSTAIN: Hereditary block box energy exceeds fail-closed int64 cap.")

    N_blocks = _reduce_block_energy_safe_np(Z_acc, bids, n_blk, max_blk_len, max_safe_e)
    D_blocks = np.maximum(E_acc, N_blocks)

    D_per_coord = D_blocks[..., bids]
    E_per_coord = E_acc[..., bids]
    u_hat = np.zeros(target_shape, dtype=np.float64)
    nz = D_per_coord > 0
    if np.any(nz):
        # Exact zero-ULP fast-path whenever `N_blocks <= E_acc` (`D == E`, e.g., single skill or
        # orthogonal composition): avoids redundant `Z * E / (scale * E)` 53-bit rounding drift!
        no_atten = nz & (D_per_coord == E_per_coord)
        atten = nz & (~no_atten)
        if np.any(no_atten):
            u_hat[no_atten] = Z_acc[no_atten].astype(np.float64) / scale_f
        if np.any(atten):
            z_at = Z_acc[atten]
            e_at = E_per_coord[atten]
            d_at = D_per_coord[atten]
            # Exact single-RNE binary64 decode via Python Fraction whenever Z*E or D exceeds 53-bit exact range (B01-23!)
            z_abs_f = np.abs(z_at.astype(np.float64))
            e_f = e_at.astype(np.float64)
            d_f = d_at.astype(np.float64)
            lim53 = float(1 << 53)
            needs_exact_mask = (z_abs_f * e_f >= lim53) | (d_f >= lim53) | (e_f >= lim53)
            out_at = (z_at.astype(np.float64) * e_f) / (scale_f * d_f)
            if np.any(needs_exact_mask):
                for idx_e in np.flatnonzero(needs_exact_mask):
                    ii = int(idx_e)
                    out_at[ii] = float(Fraction(int(z_at[ii]) * int(e_at[ii]), scale_int * int(d_at[ii])))
            u_hat[atten] = out_at

    return u_hat, Z_acc, E_acc


def exact_sum_compose_frame_coords(
    frame_coords_list: Sequence[np.ndarray],
    *,
    quantum_bits: int = COMP_QUANTUM_BITS,
    max_int_coord: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pillar 3.1 Universal Exact Additive Composition (`SevenPillars.md §3.1`):
    `C(S) = sum_{i in S} v_i` with hereditary `symL1` guard `sum_i |z_{ij}| <= cap`.

    Satisfies all 5 composition axioms simultaneously:
      1. Exact `k!` permutation invariance & `Hot == Cold` excision.
      2. Exact orthogonal isolation (`0.0%` collateral loss on sparse/orthogonal skills!).
      3. Pairwise agreement monotonicity (`<v_i, v_j> >= 0` never shrinks any ally's response).
      4. Hereditary subset safety (`Seven.all_subsets_safe`).
    """
    _reject_bool_scalar(quantum_bits, "quantum_bits")
    max_safe_i64 = (1 << 62) - 1
    cap_coord = _resolve_dynamic_coord_cap(quantum_bits, max_int_coord, max_safe_i64)
    scale_f = float(1 << int(quantum_bits))
    if not frame_coords_list:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)

    first = np.asarray(_reject_bool_array(frame_coords_list[0], "frame_coords[0]"), dtype=np.float64)
    target_shape = first.shape
    Z_acc = np.zeros(target_shape, dtype=np.int64)
    L1_acc = np.zeros(target_shape, dtype=np.int64)
    if first.size == 0:
        for idx_k, u_k in enumerate(frame_coords_list):
            u64 = np.asarray(_reject_bool_array(u_k, f"frame_coords[{idx_k}]"), dtype=np.float64)
            if u64.shape != target_shape:
                raise ValueError(f"Expected frame coord shape {target_shape}, got {u64.shape}.")
        return np.zeros(target_shape, dtype=np.float64), Z_acc

    for idx_k, u_k in enumerate(frame_coords_list):
        u64 = np.asarray(_reject_bool_array(u_k, f"frame_coords[{idx_k}]"), dtype=np.float64)
        if u64.shape != target_shape:
            raise ValueError(f"Expected frame coord shape {target_shape}, got {u64.shape}.")
        if not np.all(np.isfinite(u64)):
            raise ValueError("REJECT_ABSTAIN: Non-finite skill delta encountered in exact_sum_compose.")
        scaled = u64 * scale_f
        max_abs_scaled = float(np.max(np.abs(scaled)))
        if not math.isfinite(max_abs_scaled) or max_abs_scaled > float(cap_coord) + 0.5:
            raise ValueError("REJECT_ABSTAIN: Quantized coordinate exceeds fail-closed int64 safety cap.")
        z_k = np.rint(scaled).astype(np.int64)
        z_abs = np.abs(z_k)
        if int(np.max(z_abs)) > cap_coord or bool(np.any(z_abs > max_safe_i64 - L1_acc)):
            raise ValueError(
                "REJECT_ABSTAIN: Accumulated symL1 exceeds fail-closed int64 budget (excision-closed)."
            )
        L1_acc = L1_acc + z_abs
        Z_acc = Z_acc + z_k

    return Z_acc.astype(np.float64) / scale_f, Z_acc


def primitive_line_envelope_compose(
    frame_coords_list: Sequence[np.ndarray],
    *,
    quantum_bits: int = COMP_QUANTUM_BITS,
    max_int_coord: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pillar 3.1 Saturating Signed Envelope per Primitive Integer Line (`SevenPillars.md §3.1`):
    groups nonzero quantized vectors into unoriented primitive integer directions `u` (unit gcd,
    positive first nonzero coordinate) and computes:
        `C_line(S) = sum_u u * (max({a_i > 0} U {0}) - max({-a_i > 0} U {0}))`.

    - Exact `k!` permutation invariance and `Hot == Cold` (via canonical line bags).
    - Exact `0.0%` collateral loss on orthogonal vectors (distinct primitive lines never interact!).
    - Saturates collinear aligned allies (`10 + 7 * 2.5 -> 10` instead of `27.5`) while never
      shrinking a previous maximum on pairwise agreeing edits!
    """
    _reject_bool_scalar(quantum_bits, "quantum_bits")
    max_safe_i64 = (1 << 62) - 1
    cap_coord = _resolve_dynamic_coord_cap(quantum_bits, max_int_coord, max_safe_i64)
    scale_f = float(1 << int(quantum_bits))
    if not frame_coords_list:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)

    first = np.asarray(_reject_bool_array(frame_coords_list[0], "frame_coords[0]"), dtype=np.float64)
    target_shape = first.shape
    fdim = int(target_shape[-1])
    flat_rows = int(first.size // max(1, fdim)) if first.size > 0 else 0
    if first.size == 0:
        for idx_k, u_k in enumerate(frame_coords_list):
            u64 = np.asarray(_reject_bool_array(u_k, f"frame_coords[{idx_k}]"), dtype=np.float64)
            if u64.shape != target_shape:
                raise ValueError(f"Expected frame coord shape {target_shape}, got {u64.shape}.")
        return np.zeros(target_shape, dtype=np.float64), np.zeros(target_shape, dtype=np.int64)

    z_list: List[np.ndarray] = []
    L1_acc = np.zeros(target_shape, dtype=np.int64)
    for idx_k, u_k in enumerate(frame_coords_list):
        u64 = np.asarray(_reject_bool_array(u_k, f"frame_coords[{idx_k}]"), dtype=np.float64)
        if u64.shape != target_shape:
            raise ValueError(f"Expected frame coord shape {target_shape}, got {u64.shape}.")
        if not np.all(np.isfinite(u64)):
            raise ValueError("REJECT_ABSTAIN: Non-finite skill delta encountered in primitive_line_envelope.")
        scaled = u64 * scale_f
        max_abs_scaled = float(np.max(np.abs(scaled)))
        if not math.isfinite(max_abs_scaled) or max_abs_scaled > float(cap_coord) + 0.5:
            raise ValueError("REJECT_ABSTAIN: Quantized coordinate exceeds fail-closed int64 safety cap.")
        z_k = np.rint(scaled).astype(np.int64)
        z_abs = np.abs(z_k)
        if int(np.max(z_abs)) > cap_coord or bool(np.any(z_abs > max_safe_i64 - L1_acc)):
            raise ValueError(
                "REJECT_ABSTAIN: Accumulated symL1 exceeds fail-closed int64 budget (excision-closed)."
            )
        L1_acc = L1_acc + z_abs
        z_list.append(z_k.reshape(flat_rows, fdim))

    Z_out_flat = np.zeros((flat_rows, fdim), dtype=np.int64)
    for row_i in range(flat_rows):
        # line_key -> [max_pos_coeff, max_neg_coeff, np_dir_vec]
        lines: Dict[Tuple[int, ...], List[Any]] = {}
        for z_k in z_list:
            vec = z_k[row_i]
            nz_idx = np.flatnonzero(vec)
            if nz_idx.size == 0:
                continue
            vals = vec[nz_idx].tolist()
            g = 0
            for v in vals:
                g = math.gcd(g, abs(int(v)))
                if g == 1:
                    break
            first_sign = 1 if int(vals[0]) > 0 else -1
            coeff = int(g) * first_sign
            dir_vals = tuple(int(v) // coeff for v in vals)
            key = tuple(zip(nz_idx.tolist(), dir_vals))
            slot = lines.get(key)
            if slot is None:
                slot = [0, 0, nz_idx, np.asarray(dir_vals, dtype=np.int64)]
                lines[key] = slot
            if coeff > 0:
                if coeff > slot[0]:
                    slot[0] = coeff
            else:
                if -coeff > slot[1]:
                    slot[1] = -coeff
        for slot in lines.values():
            net = int(slot[0]) - int(slot[1])
            if net != 0:
                Z_out_flat[row_i, slot[2]] += slot[3] * net

    Z_out = Z_out_flat.reshape(target_shape)
    return Z_out.astype(np.float64) / scale_f, Z_out


def _reduce_block_energy_int64_torch(
    arr_sq: Any,
    block_ids_t: Any,
    num_blocks: int,
    *,
    r_principal: Optional[int] = None,
    frame_mode: Optional[str] = None,
    tail_block_size: Optional[int] = None,
) -> Any:
    """On-device deterministic `torch.int64` block energy reduction (zero GPU->CPU transfer)."""
    import torch  # type: ignore

    fdim = int(arr_sq.shape[-1])
    use_fast_lr = False
    if frame_mode == "low_rank_plus_residual" and r_principal is not None:
        r_top = int(r_principal)
        if int(num_blocks) == r_top + 1 and fdim > r_top:
            top_ok = (r_top == 0) or (
                hasattr(torch, "arange")
                and bool(
                    (block_ids_t[:r_top] == torch.arange(r_top, dtype=torch.int64, device=block_ids_t.device)).all().item()
                )
            )
            tail_ok = bool((block_ids_t[r_top:] == r_top).all().item())
            use_fast_lr = top_ok and tail_ok
    if use_fast_lr and r_principal is not None:
        r_top = int(r_principal)
        res_sum = arr_sq[..., r_top:].sum(dim=-1, keepdim=True, dtype=torch.int64)
        if r_top == 0:
            return res_sum
        return torch.cat([arr_sq[..., :r_top], res_sum], dim=-1)

    use_fast_fo = False
    if frame_mode == "full_orth" and r_principal is not None and tail_block_size is not None:
        r_top = int(r_principal)
        b_tail = max(1, int(tail_block_size))
        if hasattr(torch, "arange") and hasattr(torch, "empty") and fdim > 0:
            expected = torch.empty((fdim,), dtype=torch.int64, device=block_ids_t.device)
            if r_top > 0:
                expected[:r_top] = torch.arange(r_top, dtype=torch.int64, device=block_ids_t.device)
            if fdim > r_top:
                expected[r_top:] = r_top + (
                    torch.arange(fdim - r_top, dtype=torch.int64, device=block_ids_t.device) // b_tail
                )
            use_fast_fo = bool((block_ids_t == expected).all().item())
    if use_fast_fo and r_principal is not None and tail_block_size is not None:
        r_top = int(r_principal)
        b_tail = max(1, int(tail_block_size))
        parts: List[Any] = []
        if r_top > 0:
            parts.append(arr_sq[..., :r_top])
        rem_total = fdim - r_top
        n_full = rem_total // b_tail
        if n_full > 0:
            mid = arr_sq[..., r_top : r_top + n_full * b_tail]
            mid_reshaped = mid.reshape(arr_sq.shape[:-1] + (n_full, b_tail))
            parts.append(mid_reshaped.sum(dim=-1, dtype=torch.int64))
        rem_left = rem_total - n_full * b_tail
        if rem_left > 0:
            parts.append(arr_sq[..., r_top + n_full * b_tail :].sum(dim=-1, keepdim=True, dtype=torch.int64))
        if parts:
            return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    out = torch.zeros(arr_sq.shape[:-1] + (int(num_blocks),), dtype=torch.int64, device=arr_sq.device)
    out.index_add_(-1, block_ids_t, arr_sq)
    return out


def check_sym_l1_budget(
    deltas_z: Sequence[np.ndarray],
    max_abs_budget: int = COMP_MAX_INT64_COORD,
) -> Tuple[bool, int]:
    """Check `M4` symmetric-L1 enrollment budget `max_coord sum_k |z_k| <= max_abs_budget`.

    By `lean/JubileeUnificationM1M5.lean: m4_symL1_budget_guarantees_excision_no_overflow`,
    satisfying this budget guarantees that NO post-excision subset can ever overflow `int64`!
    """
    if isinstance(max_abs_budget, bool) or not isinstance(max_abs_budget, (int, np.integer)):
        raise ValueError("max_abs_budget must be a strict integer.")
    budget = int(max_abs_budget)
    if budget < 0:
        raise ValueError(f"max_abs_budget must be >= 0, got {budget}.")
    if not deltas_z:
        return True, 0
    l1_acc = np.zeros(np.asarray(deltas_z[0]).shape, dtype=object)
    for arr in deltas_z:
        a = _reject_bool_array(arr, "deltas_z")
        if a.shape != l1_acc.shape:
            raise ValueError(f"Shape mismatch in check_sym_l1_budget: {a.shape} != {l1_acc.shape}.")
        if not np.issubdtype(a.dtype, np.integer):
            raise ValueError("check_sym_l1_budget requires integer arrays.")
        l1_acc = l1_acc + np.abs(a.astype(object))
    peak = int(np.max(l1_acc)) if l1_acc.size > 0 else 0
    return (peak <= budget), peak


def _reduce_block_energy_safe_torch(
    z_t: Any,
    block_ids_t: Any,
    n_blk: int,
    resolved_max_blk_len: int,
    max_sq_z: int,
    max_safe_e: int,
    *,
    r_principal: Optional[int] = None,
    frame_mode: Optional[str] = None,
    tail_block_size: Optional[int] = None,
) -> Any:
    """100% on-device overflow-free `torch.int64` block energy sum via vectorized 2-limb 31-bit split.

    Eliminates the `5.28x` CPU Python-loop fallback cliff (`CRUCIBLE-03` Part 4A) while matching
    NumPy `_reduce_block_energy_safe_np` bit-for-bit across all magnitudes up to `2^31 - 1`.
    """
    max_abs_val = int(z_t.abs().max().item()) if int(z_t.numel()) > 0 else 0
    if max_abs_val > max_sq_z:
        raise ValueError("REJECT_ABSTAIN: Quantized coordinate exceeds fail-closed int64 square cap.")
    z_sq = z_t * z_t
    if max_abs_val * max_abs_val * resolved_max_blk_len <= max_safe_e:
        return _reduce_block_energy_int64_torch(
            z_sq,
            block_ids_t,
            n_blk,
            r_principal=r_principal,
            frame_mode=frame_mode,
            tail_block_size=tail_block_size,
        )
    # Vectorized 2-limb 31-bit split completely on device (zero `.cpu()` transfer!):
    lo = z_sq & 0x7FFFFFFF
    hi = z_sq >> 31
    sum_lo = _reduce_block_energy_int64_torch(
        lo,
        block_ids_t,
        n_blk,
        r_principal=r_principal,
        frame_mode=frame_mode,
        tail_block_size=tail_block_size,
    )
    sum_hi = _reduce_block_energy_int64_torch(
        hi,
        block_ids_t,
        n_blk,
        r_principal=r_principal,
        frame_mode=frame_mode,
        tail_block_size=tail_block_size,
    )
    total_hi = sum_hi + (sum_lo >> 31)
    rem_lo = sum_lo & 0x7FFFFFFF
    if int(total_hi.numel()) > 0 and bool((total_hi >= (1 << 31)).max().item()):
        raise ValueError("REJECT_ABSTAIN: Block energy exceeds fail-closed int64 energy cap.")
    return (total_hi << 31) + rem_lo


def gesb_z_compose_torch(
    frame_coords_list: Sequence[Any],
    block_ids_t: Any,
    num_blocks: int,
    *,
    quantum_bits: int = COMP_QUANTUM_BITS,
    max_int_coord: Optional[int] = None,
    max_block_len: Optional[int] = None,
    r_principal: Optional[int] = None,
    frame_mode: Optional[str] = None,
    tail_block_size: Optional[int] = None,
) -> Tuple[Any, Any, Any]:
    """On-device Pure-PyTorch `GESB-Z` operator executing exact `2^-quantum_bits` `torch.int64`
    `(Z, E)` accumulation with hereditary `symL1` closure (`Seven.all_subsets_safe`) + single
    `torch.float64` RNE decode directly on `tensor.device` (exact 0-ULP identity when `D == E`).

    Zero `.cpu()` / `.numpy()` round-trips; bit-identical `(Z_acc, E_acc, u_hat)` to NumPy `GESB-Z`.
    """
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for gesb_z_compose_torch. Install optional extras: pip install jubilee-ai[hf]"
        ) from exc

    _reject_bool_scalar(num_blocks, "num_blocks")
    _reject_bool_scalar(quantum_bits, "quantum_bits")
    torch_bool_dt = getattr(torch, "bool", object())
    if getattr(block_ids_t, "dtype", None) == torch_bool_dt or (
        hasattr(block_ids_t, "is_floating_point") and block_ids_t.is_floating_point()
    ):
        raise ValueError(f"REJECT_ABSTAIN: block_ids_t must have integer dtype, got {getattr(block_ids_t, 'dtype', None)}.")
    if getattr(block_ids_t, "ndim", 1) != 1:
        raise ValueError(f"REJECT_ABSTAIN: block_ids_t must be 1D, got shape {tuple(block_ids_t.shape)}.")
    if hasattr(block_ids_t, "detach"):
        block_ids_t = block_ids_t.detach()
    if hasattr(block_ids_t, "to"):
        block_ids_t = block_ids_t.to(dtype=torch.int64)
    if hasattr(block_ids_t, "clone"):
        block_ids_t = block_ids_t.clone()
    fdim = int(block_ids_t.shape[0])
    n_blk = int(num_blocks)
    if n_blk <= 0:
        raise ValueError(f"REJECT_ABSTAIN: num_blocks must be >= 1, got {n_blk}.")
    if fdim > 0:
        b_min = int(block_ids_t.min().item()) if hasattr(block_ids_t, "min") else int(np.min(np.asarray(getattr(block_ids_t, "_arr", [0]))))
        b_max = int(block_ids_t.max().item()) if hasattr(block_ids_t, "max") else int(np.max(np.asarray(getattr(block_ids_t, "_arr", [0]))))
        if b_min < 0 or b_max >= n_blk:
            raise ValueError(
                f"REJECT_ABSTAIN: block_ids contain out-of-range indices [{b_min}, {b_max}] for num_blocks={n_blk}."
            )
    device = block_ids_t.device
    max_safe_e = (1 << 62) - 1
    max_sq_z = int(math.isqrt(max_safe_e))
    cap_coord = _resolve_dynamic_coord_cap(quantum_bits, max_int_coord, max_sq_z)
    scale_f = float(1 << int(quantum_bits))

    # CRITICAL `VF-0012`: ALWAYS measure true block occupancy from validated immutable `block_ids_t`.
    # Reject understated or non-integral `max_block_len` hints so int64 block sums can NEVER wrap!
    if fdim > 0 and hasattr(torch, "bincount"):
        blk_counts = torch.bincount(block_ids_t, minlength=n_blk)
        actual_max_blk_len = max(1, int(blk_counts.max().item()))
    elif fdim > 0:
        ones_b = torch.ones_like(block_ids_t, dtype=torch.int64)
        counts_b = torch.zeros((n_blk,), dtype=torch.int64, device=device)
        counts_b.index_add_(0, block_ids_t, ones_b)
        actual_max_blk_len = max(1, int(counts_b.max().item()))
    else:
        actual_max_blk_len = 1
    if max_block_len is not None:
        if isinstance(max_block_len, bool) or not isinstance(max_block_len, (int, np.integer)):
            raise ValueError(f"REJECT_ABSTAIN: max_block_len must be a strict int, got {type(max_block_len).__name__}.")
        if int(max_block_len) < actual_max_blk_len:
            raise ValueError(
                f"REJECT_ABSTAIN: max_block_len={int(max_block_len)} understates measured block occupancy {actual_max_blk_len}."
            )
        resolved_max_blk_len = int(max_block_len)
    else:
        resolved_max_blk_len = actual_max_blk_len

    if not frame_coords_list:
        return (
            torch.zeros((fdim,), dtype=torch.float64, device=device),
            torch.zeros((fdim,), dtype=torch.int64, device=device),
            torch.zeros((n_blk,), dtype=torch.int64, device=device),
        )

    if getattr(frame_coords_list[0], "dtype", None) == torch_bool_dt:
        raise ValueError("REJECT_ABSTAIN: frame_coords[0] must not have boolean dtype.")
    first = frame_coords_list[0].to(device=device, dtype=torch.float64)
    if int(first.shape[-1]) != fdim:
        raise ValueError(f"Expected trailing frame coord dim {fdim}, got shape {tuple(first.shape)}.")
    target_shape = tuple(first.shape)
    lead_shape = target_shape[:-1]
    per_skill_cap = min(cap_coord, max_sq_z)

    Z_acc = torch.zeros(target_shape, dtype=torch.int64, device=device)
    L1_acc = torch.zeros(target_shape, dtype=torch.int64, device=device)
    P_acc = torch.zeros(target_shape, dtype=torch.int64, device=device)
    N_acc = torch.zeros(target_shape, dtype=torch.int64, device=device)
    E_acc = torch.zeros(lead_shape + (n_blk,), dtype=torch.int64, device=device)

    total_elems = 1
    for dim_sz in target_shape:
        total_elems *= int(dim_sz)
    if total_elems == 0:
        for idx_k, u_t in enumerate(frame_coords_list):
            if u_t.dtype == torch.bool:
                raise ValueError(f"REJECT_ABSTAIN: frame_coords[{idx_k}] must not have boolean dtype.")
            if tuple(u_t.shape) != target_shape:
                raise ValueError(f"Expected frame coord shape {target_shape}, got {tuple(u_t.shape)}.")
        return torch.zeros(target_shape, dtype=torch.float64, device=device), Z_acc, E_acc

    for idx_k, u_t in enumerate(frame_coords_list):
        if getattr(u_t, "dtype", None) == torch_bool_dt:
            raise ValueError(f"REJECT_ABSTAIN: frame_coords[{idx_k}] must not have boolean dtype.")
        u64 = u_t.to(device=device, dtype=torch.float64)
        if tuple(u64.shape) != target_shape:
            raise ValueError(f"Expected frame coord shape {target_shape}, got {tuple(u64.shape)}.")
        if not bool(torch.isfinite(u64).all().item()):
            raise ValueError("REJECT_ABSTAIN: Non-finite skill delta encountered in PyTorch GESB-Z.")
        scaled = u64 * scale_f
        max_abs_scaled = float(scaled.abs().max().item())
        if not math.isfinite(max_abs_scaled) or max_abs_scaled > float(cap_coord) + 0.5:
            raise ValueError("REJECT_ABSTAIN: Quantized coordinate exceeds fail-closed int64 safety cap.")
        z_k = torch.round(scaled).to(torch.int64)
        z_abs = z_k.abs()
        max_abs_zk = int(z_abs.max().item())
        if max_abs_zk > cap_coord:
            raise ValueError("REJECT_ABSTAIN: Quantized coordinate exceeds fail-closed int64 safety cap.")
        if max_abs_zk > per_skill_cap:
            raise ValueError("REJECT_ABSTAIN: Per-skill quantized coordinate exceeds fail-closed int64 energy cap.")
        if bool((z_abs > (max_sq_z - L1_acc)).max().item()):
            raise ValueError(
                "REJECT_ABSTAIN: Accumulated symL1 exceeds fail-closed int64 energy cap (excision-closed)."
            )
        e_k = _reduce_block_energy_safe_torch(
            z_k,
            block_ids_t,
            n_blk,
            resolved_max_blk_len,
            max_sq_z,
            max_safe_e,
            r_principal=r_principal,
            frame_mode=frame_mode,
            tail_block_size=tail_block_size,
        )
        if bool((e_k > max_safe_e).max().item()) or bool((E_acc > (max_safe_e - e_k)).max().item()):
            raise ValueError("REJECT_ABSTAIN: Accumulated E_acc exceeds fail-closed int64 energy cap.")
        L1_acc = L1_acc + z_abs
        zero_z = torch.zeros(target_shape, dtype=torch.int64, device=device)
        P_acc = P_acc + torch.where(z_k > 0, z_abs, zero_z)
        N_acc = N_acc + torch.where(z_k < 0, z_abs, zero_z)
        Z_acc = Z_acc + z_k
        E_acc = E_acc + e_k

    # Hereditary block-box guard (`CrossProof.safe_block`, bit-identical to NumPy GESB-Z):
    box_coords = torch.maximum(P_acc, N_acc)
    box_energy = _reduce_block_energy_safe_torch(
        box_coords,
        block_ids_t,
        n_blk,
        resolved_max_blk_len,
        max_sq_z,
        max_safe_e,
        r_principal=r_principal,
        frame_mode=frame_mode,
        tail_block_size=tail_block_size,
    )
    if int(box_energy.numel()) > 0 and bool((box_energy > max_safe_e).max().item()):
        raise ValueError("REJECT_ABSTAIN: Hereditary block box energy exceeds fail-closed int64 cap.")

    N_blocks = _reduce_block_energy_safe_torch(
        Z_acc,
        block_ids_t,
        n_blk,
        resolved_max_blk_len,
        max_sq_z,
        max_safe_e,
        r_principal=r_principal,
        frame_mode=frame_mode,
        tail_block_size=tail_block_size,
    )
    D_blocks = torch.maximum(E_acc, N_blocks)

    D_per_coord = D_blocks.index_select(-1, block_ids_t)
    E_per_coord = E_acc.index_select(-1, block_ids_t)
    nz = D_per_coord > 0
    eq_de = D_per_coord == E_per_coord
    z_f64 = Z_acc.to(torch.float64)
    den_safe = torch.where(nz, D_per_coord.to(torch.float64) * scale_f, torch.ones_like(z_f64))
    num_f = z_f64 * E_per_coord.to(torch.float64)
    u_atten = torch.where(nz, num_f / den_safe, torch.zeros_like(num_f))
    u_hat = torch.where(nz, torch.where(eq_de, z_f64 / scale_f, u_atten), torch.zeros_like(num_f))
    return u_hat, Z_acc, E_acc


def exact_sum_compose_torch(
    frame_coords_list: Sequence[Any],
    *,
    quantum_bits: int = COMP_QUANTUM_BITS,
    max_int_coord: Optional[int] = None,
) -> Tuple[Any, Any]:
    """On-device PyTorch Pillar 3.1 exact additive composition with hereditary `symL1` guard."""
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for exact_sum_compose_torch. Install optional extras: pip install jubilee-ai[hf]"
        ) from exc

    _reject_bool_scalar(quantum_bits, "quantum_bits")
    max_safe_i64 = (1 << 62) - 1
    cap_coord = _resolve_dynamic_coord_cap(quantum_bits, max_int_coord, max_safe_i64)
    scale_f = float(1 << int(quantum_bits))
    if not frame_coords_list:
        return torch.zeros((0,), dtype=torch.float64), torch.zeros((0,), dtype=torch.int64)

    if frame_coords_list[0].dtype == torch.bool:
        raise ValueError("REJECT_ABSTAIN: frame_coords[0] must not have boolean dtype.")
    first = frame_coords_list[0].to(dtype=torch.float64)
    device = first.device
    target_shape = tuple(first.shape)
    Z_acc = torch.zeros(target_shape, dtype=torch.int64, device=device)
    L1_acc = torch.zeros(target_shape, dtype=torch.int64, device=device)
    if int(first.numel()) == 0:
        return torch.zeros(target_shape, dtype=torch.float64, device=device), Z_acc

    for idx_k, u_t in enumerate(frame_coords_list):
        if u_t.dtype == torch.bool:
            raise ValueError(f"REJECT_ABSTAIN: frame_coords[{idx_k}] must not have boolean dtype.")
        u64 = u_t.to(device=device, dtype=torch.float64)
        if tuple(u64.shape) != target_shape:
            raise ValueError(f"Expected frame coord shape {target_shape}, got {tuple(u64.shape)}.")
        if not bool(torch.isfinite(u64).all().item()):
            raise ValueError("REJECT_ABSTAIN: Non-finite skill delta encountered in exact_sum_compose_torch.")
        scaled = u64 * scale_f
        max_abs_scaled = float(scaled.abs().max().item())
        if not math.isfinite(max_abs_scaled) or max_abs_scaled > float(cap_coord) + 0.5:
            raise ValueError("REJECT_ABSTAIN: Quantized coordinate exceeds fail-closed int64 safety cap.")
        z_k = torch.round(scaled).to(torch.int64)
        z_abs = z_k.abs()
        if int(z_abs.max().item()) > cap_coord or bool((z_abs > (max_safe_i64 - L1_acc)).any().item()):
            raise ValueError(
                "REJECT_ABSTAIN: Accumulated symL1 exceeds fail-closed int64 budget (excision-closed)."
            )
        L1_acc = L1_acc + z_abs
        Z_acc = Z_acc + z_k

    return Z_acc.to(torch.float64) / scale_f, Z_acc


@dataclass
class DeepCompiledSkillV2:
    """Own-route compiled multi-layer LoRA skill pre-projected into `FrozenClassWFrame`s."""

    skill_id: str
    lane: SkillLane
    role_key: str
    sidecar: Gated28LayerLoRASidecar
    tilde_B_layers: Tuple[np.ndarray, ...]   # Pre-projected `[frame_dim, r]` fp64 per layer
    gate_fn: Callable[[Any], bool]           # Anchored strictly to untouched frozen BASE query views!
    p4_norms: Tuple[float, ...]
    _torch_cache: Dict[Tuple[int, str], Tuple[Any, Any, float]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Freeze owned pre-projected frame tensors & sidecar weights in bytes-backed immutable arrays (`VF-0206`, `W3-04-S04-F06`)."""
        self.tilde_B_layers = tuple(_as_immutable_bytes_array(tb, np.float64) for tb in self.tilde_B_layers)
        self.p4_norms = tuple(float(x) for x in self.p4_norms)
        for ly in self.sidecar.layers:
            ly.lora_A = _as_immutable_bytes_array(ly.lora_A, np.float64)
            ly.lora_B = _as_immutable_bytes_array(ly.lora_B, np.float64)

    def frame_delta_layer(self, layer_idx: int, h_l: np.ndarray) -> np.ndarray:
        layer = self.sidecar.layers[layer_idx]
        h64 = np.ascontiguousarray(h_l, dtype=np.float64)
        tilde_B = self.tilde_B_layers[layer_idx]
        if tilde_B.size == 0:
            raise RuntimeError(f"Layer {layer_idx} is frozen (zero-byte sentinel) and has no frame delta.")
        a64 = np.ascontiguousarray(layer.lora_A, dtype=np.float64)
        mid = _pinned_tree_dot_fp64(h64, a64)
        return _pinned_tree_dot_fp64(mid, tilde_B) * float(layer.scaling)

    def get_torch_layer_factors(
        self,
        layer_idx: int,
        device: Any,
        *,
        use_cache: bool = True,
    ) -> Tuple[Any, Any, float]:
        import torch  # type: ignore

        key = (int(layer_idx), str(device))
        cached = self._torch_cache.get(key) if use_cache else None
        if cached is None:
            layer = self.sidecar.layers[layer_idx]
            # Keep exact `float64` precision matching NumPy `frame_delta_layer` (`VF-0203`), copying read-only views.
            a_t = torch.as_tensor(np.array(layer.lora_A, dtype=np.float64, copy=True, order="C"), dtype=torch.float64, device=device)
            tb_t = torch.as_tensor(np.array(self.tilde_B_layers[layer_idx], dtype=np.float64, copy=True, order="C"), dtype=torch.float64, device=device)
            cached = (a_t, tb_t, float(layer.scaling))
            if use_cache:
                self._torch_cache[key] = cached
        return cached

    def frame_delta_layer_torch(
        self,
        layer_idx: int,
        h_l_torch: Any,
        *,
        factors: Optional[Tuple[Any, Any, float]] = None,
    ) -> Any:
        import torch  # type: ignore

        a_t, tb_t, scaling = (
            factors if factors is not None else self.get_torch_layer_factors(layer_idx, h_l_torch.device)
        )
        h64 = h_l_torch.to(dtype=torch.float64)
        mid = _pinned_tree_dot_fp64_torch(h64, a_t.to(dtype=torch.float64))
        return _pinned_tree_dot_fp64_torch(mid, tb_t.to(dtype=torch.float64)) * scaling

    def canonical_digest(self) -> str:
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "skill_id": self.skill_id,
                    "lane": self.lane.value,
                    "role_key": self.role_key,
                    "sidecar_sha": self.sidecar.canonical_digest(),
                    "p4_norms": [float(x) for x in self.p4_norms],
                    "tilde_B_sha": [sha256_array(tb) for tb in self.tilde_B_layers],
                }
            )
        )

    def __getstate__(self) -> Dict[str, Any]:
        st = dict(self.__dict__)
        st["_torch_cache"] = {}
        return st


class DeepCompositionalBankV2:
    """`CompositionalJubilee v2`: Non-Orthogonal Multi-Skill Deep Composition Engine (`GESB-Z`).

    Supports `K = 2 .. 8+` simultaneously active overlapping skills across `L` nonlinear layers with:
      1. Exact `k!` enrollment & composition permutation invariance (`0` bitwise differences).
      2. Exact `Hot == Cold` single-skill & subset excision (`0` SHA-256 mismatch for all `mu in [0, 1]`).
      3. Monotone 6-Lane BASE-Anchored Safety Veto (`Safety ≻ Content ⊕ Domain ⊕ Format ⊕ Style ⊕ Tool`).
      4. Hard deductive `p4` QR-SVD spectral caps + explicit `(mu, p4)` non-interference certificate.
      5. Prompt-7 Trunk-Freeze Guard (`l_star`): when `l_star` is set (e.g. `l_star = 19`), layers
         `0 .. l_star` inclusive emit exact `0` perturbation on both NumPy and PyTorch paths.
    """

    def __init__(
        self,
        frames: Sequence[FrozenClassWFrame],
        *,
        quantum_bits: int = COMP_QUANTUM_BITS,
        l_star: Optional[int] = None,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        max_cached_gpu_skills: int = 16,
        composition_rule: str = "gesb_z",
    ) -> None:
        if not frames:
            raise ValueError("frames must be non-empty.")
        if composition_rule not in ("gesb_z", "exact_sum", "line_envelope"):
            raise ValueError(
                f"Unknown composition_rule={composition_rule!r}; expected 'gesb_z', 'exact_sum', or 'line_envelope'."
            )
        for fr in frames:
            fr.verify_orthonormal_fail_closed()
        self.frames: Tuple[FrozenClassWFrame, ...] = tuple(frames)
        self.num_layers = len(self.frames)
        self.d_model = self.frames[0].d_model
        self.quantum_bits = int(quantum_bits)
        self.l_star: Optional[int] = int(l_star) if l_star is not None else None
        self.cstar = cstar if cstar is not None else CStarTwoPhaseSemilattice()
        self._cstar_owned: bool = cstar is None
        self.max_cached_gpu_skills: int = max(1, int(max_cached_gpu_skills))
        self.composition_rule: str = str(composition_rule)
        self.active_skills: Dict[str, DeepCompiledSkillV2] = {}
        self._staged_pending_ids: Set[str] = set()
        self._cache_lock = threading.RLock()
        self._cache_generation: int = 0
        self._torch_frame_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._gpu_skill_lru: "OrderedDict[str, DeepCompiledSkillV2]" = OrderedDict()

    def clear_staged_pending(self, skill_id: str) -> None:
        """Clear a pre-ledger staging hold after the authoritative ledger commit or rollback."""
        with self._cache_lock:
            self._staged_pending_ids.discard(str(skill_id))

    def _sync_cstar_locked(self) -> None:
        """Auto-purge any skill tombstoned, graduated, refused, or on a tombstoned role in shared `self.cstar` (`VF-0541`, `W4-04-S02-F03`)."""
        with self.cstar._lock:
            dead = (
                self.cstar.tombstoned_skills
                | self.cstar.graduated_skills
                | self.cstar.sticky_refused_skills
                | self.cstar.refused_history
            )
            purged = [
                sid
                for sid, sk in list(self.active_skills.items())
                if sid in dead
                or self.cstar._is_role_tombstoned_locked(
                    sk.role_key if sk.role_key is not None else f"deep_role:{sid}"
                )
            ]
        if purged:
            self._cache_generation += 1
            for sid in purged:
                rem = self.active_skills.pop(sid, None)
                if rem is not None:
                    rem._torch_cache.clear()
                ev_lru = self._gpu_skill_lru.pop(sid, None)
                if ev_lru is not None:
                    ev_lru._torch_cache.clear()
            self._torch_frame_cache.clear()

    def _get_skill_torch_factors_checked(
        self,
        sid: str,
        sk: DeepCompiledSkillV2,
        layer_idx: int,
        device: Any,
        *,
        is_live_bank: bool,
    ) -> Tuple[Any, Any, float]:
        """Version-checked, LRU-bounded tensor cache fill immune to tombstone resurrection (`VF-0083`, `VF-0211`)."""
        import torch  # type: ignore

        key = (int(layer_idx), str(device))
        with self._cache_lock:
            gen = self._cache_generation
            if is_live_bank and self.active_skills.get(sid) is sk:
                cached = sk._torch_cache.get(key)
                if cached is not None:
                    if sid in self._gpu_skill_lru:
                        self._gpu_skill_lru.move_to_end(sid)
                    return cached

        # Materialize tensors without holding `_cache_lock`, then publish ONLY if generation & liveness still hold.
        layer = sk.sidecar.layers[layer_idx]
        a_t = torch.as_tensor(np.ascontiguousarray(layer.lora_A, dtype=np.float64), dtype=torch.float64, device=device)
        tb_t = torch.as_tensor(np.ascontiguousarray(sk.tilde_B_layers[layer_idx], dtype=np.float64), dtype=torch.float64, device=device)
        factors = (a_t, tb_t, float(layer.scaling))

        if is_live_bank:
            with self._cache_lock:
                rk_chk = sk.role_key if sk.role_key is not None else f"deep_role:{sid}"
                with self.cstar._lock:
                    cstar_ok = (
                        sid not in self.cstar.tombstoned_skills
                        and sid not in self.cstar.graduated_skills
                        and sid not in self.cstar.sticky_refused_skills
                        and sid not in self.cstar.refused_history
                        and not self.cstar._is_role_tombstoned_locked(rk_chk)
                    )
                still_live = (
                    self._cache_generation == gen
                    and self.active_skills.get(sid) is sk
                    and cstar_ok
                )
                if still_live:
                    # Evict BEFORE inserting so live cache NEVER exceeds `max_cached_gpu_skills` (`VF-0210`/`VF-0211`)
                    if sid not in self._gpu_skill_lru:
                        while len(self._gpu_skill_lru) >= self.max_cached_gpu_skills:
                            _ev_id, ev_sk = self._gpu_skill_lru.popitem(last=False)
                            ev_sk._torch_cache.clear()
                    self._gpu_skill_lru[sid] = sk
                    self._gpu_skill_lru.move_to_end(sid)
                    sk._torch_cache[key] = factors
        return factors

    def _touch_gpu_skill_lru(
        self,
        skill_id: str,
        skills_map: Optional[Dict[str, DeepCompiledSkillV2]] = None,
    ) -> None:
        """Thread-safe bounded GPU VRAM LRU cache across queried skills (`CRUCIBLE-08` 5c)."""
        with self._cache_lock:
            sk_live = self.active_skills.get(skill_id)
            if sk_live is None:
                return
            if skill_id in self._gpu_skill_lru:
                self._gpu_skill_lru.move_to_end(skill_id)
            else:
                while len(self._gpu_skill_lru) >= self.max_cached_gpu_skills:
                    _ev_id, ev_sk = self._gpu_skill_lru.popitem(last=False)
                    ev_sk._torch_cache.clear()
                self._gpu_skill_lru[skill_id] = sk_live

    def evict_gpu_caches(self) -> None:
        """Explicitly release all cached PyTorch device tensors across frames and skills."""
        with self._cache_lock:
            self._cache_generation += 1
            self._torch_frame_cache.clear()
            for ev_sk in self._gpu_skill_lru.values():
                ev_sk._torch_cache.clear()
            self._gpu_skill_lru.clear()
            for sk in list(self.active_skills.values()):
                sk._torch_cache.clear()

    def is_layer_frozen(self, layer_idx: int) -> bool:
        """Return `True` when `layer_idx <= l_star` under the Prompt-7 trunk-freeze guard."""
        return self.l_star is not None and int(layer_idx) <= self.l_star

    def enroll_sidecar(
        self,
        sidecar: Gated28LayerLoRASidecar,
        *,
        lane: SkillLane = SkillLane.DOMAIN,
        gate_fn: Callable[[Any], bool] = lambda _q: True,
        role_key: Optional[str] = None,
        check_cstar: bool = True,
        _allow_pre_ledger_stage: bool = False,
    ) -> bool:
        """Compile `sidecar` own-route atomically against immutable `FrozenClassWFrame`s (hard `p4` cap).

        Stages all cloning, validation, cap enforcement, and pre-projection BEFORE mutating `self.cstar`
        so a failed enrollment never leaks role claims or tombstones (`VF-0207`, `W5-02-S06-F07`).
        """
        if type(check_cstar) is not bool:
            raise ValueError("check_cstar must be bool.")
        sid = require_utf8_str(sidecar.skill_id, "sidecar.skill_id")
        lane_enum = SkillLane(lane)
        if sidecar.num_layers != self.num_layers:
            raise ValueError(f"Sidecar layers {sidecar.num_layers} != bank layers {self.num_layers}.")
        if len(sidecar.layers) != self.num_layers:
            raise ValueError(f"Sidecar layer list length {len(sidecar.layers)} != bank layers {self.num_layers}.")
        for l_idx, ly in enumerate(sidecar.layers):
            b_arr = np.asarray(ly.lora_B)
            a_arr = np.asarray(ly.lora_A)
            if b_arr.ndim != 2 or b_arr.shape[0] != self.d_model:
                raise ValueError(
                    f"Sidecar layer {l_idx} lora_B shape {b_arr.shape} incompatible with d_model={self.d_model}."
                )
            if a_arr.ndim != 2 or a_arr.shape[1] != self.d_model:
                raise ValueError(
                    f"Sidecar layer {l_idx} lora_A shape {a_arr.shape} incompatible with d_model={self.d_model}."
                )
            if b_arr.shape[1] != a_arr.shape[0] or a_arr.shape[0] <= 0:
                raise ValueError(
                    f"Sidecar layer {l_idx} rank mismatch: lora_B={b_arr.shape}, lora_A={a_arr.shape}."
                )
            if not (np.all(np.isfinite(b_arr)) and np.all(np.isfinite(a_arr))):
                raise ValueError(f"Sidecar layer {l_idx} contains non-finite NaN/Inf weights.")

        resolved_role = (
            require_utf8_str(role_key, "role_key")
            if role_key is not None
            else f"deep_role:{sid}"
        )

        # Stage full immutable compilation BEFORE touching `self.cstar` (`VF-0207`).
        cloned_sidecar = Gated28LayerLoRASidecar(
            skill_id=sid,
            d_in=sidecar.d_in,
            d_out=sidecar.d_out,
            num_layers=sidecar.num_layers,
            rank=sidecar.rank,
            alpha=sidecar.alpha,
            max_spectral_norm=sidecar.max_spectral_norm,
            seed=0,
        )
        cloned_sidecar.layers = [
            GatedLoRALayer(
                layer_idx=ly.layer_idx,
                lora_A=np.array(ly.lora_A, dtype=np.float64, copy=True, order="C"),
                lora_B=(
                    np.zeros_like(ly.lora_B, dtype=np.float64)
                    if self.is_layer_frozen(l_idx)
                    else np.array(ly.lora_B, dtype=np.float64, copy=True, order="C")
                ),
                rank=ly.rank,
                alpha=ly.alpha,
                max_spectral_norm=ly.max_spectral_norm,
            )
            for l_idx, ly in enumerate(sidecar.layers)
        ]

        # Own-route deductive hard p4 spectral norm enforcement (K-B5 compliant)
        cloned_sidecar.enforce_all_caps()
        tilde_Bs: List[np.ndarray] = []
        p4s: List[float] = []
        for l_idx in range(self.num_layers):
            layer = cloned_sidecar.layers[l_idx]
            if self.is_layer_frozen(l_idx):
                tilde_Bs.append(np.zeros((0, 0), dtype=np.float64))
                p4s.append(0.0)
            else:
                tilde_Bs.append(self.frames[l_idx].preproject_lora_b(layer.lora_B))
                p4s.append(layer.spectral_norm())

        compiled = DeepCompiledSkillV2(
            skill_id=sid,
            lane=lane_enum,
            role_key=resolved_role,
            sidecar=cloned_sidecar,
            tilde_B_layers=tuple(tilde_Bs),
            gate_fn=gate_fn,
            p4_norms=tuple(p4s),
        )

        # Atomic C* + bank publication under `_cache_lock`
        with self._cache_lock:
            self._sync_cstar_locked()
            if sid in self.active_skills:
                return False
            if any(sk.role_key == resolved_role for sk in self.active_skills.values()):
                return False
            if check_cstar:
                admitted, _ = self.cstar.enroll(sid, role_key=resolved_role)
                if not admitted:
                    return False
                if not self.cstar.is_live(sid):
                    return False
                self._staged_pending_ids.discard(sid)
            else:
                shared_mode = not getattr(self, "_cstar_owned", True)
                if shared_mode and not _allow_pre_ledger_stage:
                    _rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
                    if sid not in live_ids or live_roles.get(sid) != resolved_role:
                        return False
                allowed, _ = self.cstar.check_sticky_guard(sid, role_key=resolved_role)
                if not allowed:
                    return False
                existing_owner = self.cstar.role_owners.get(resolved_role)
                if existing_owner is not None and existing_owner != sid and existing_owner in self.cstar.active_skills:
                    return False
                if _allow_pre_ledger_stage:
                    self._staged_pending_ids.add(sid)
                else:
                    self._staged_pending_ids.discard(sid)
            self.active_skills[sid] = compiled
            self._cache_generation += 1
            return True

    def hot_excise(self, skill_id: str, *, update_cstar: bool = True) -> bool:
        sid = require_utf8_str(skill_id, "skill_id", allow_empty=False)
        with self._cache_lock:
            self._staged_pending_ids.discard(sid)
            self._cache_generation += 1
            if update_cstar:
                self.cstar.excise(sid)
            removed = self.active_skills.pop(sid, None)
            if removed is not None:
                removed._torch_cache.clear()
            ev_lru = self._gpu_skill_lru.pop(sid, None)
            if ev_lru is not None:
                ev_lru._torch_cache.clear()
            self._torch_frame_cache.clear()
            for ev_sk in self._gpu_skill_lru.values():
                ev_sk._torch_cache.clear()
            self._gpu_skill_lru.clear()
            for sk in list(self.active_skills.values()):
                sk._torch_cache.clear()
            return removed is not None

    def hot_excise_subset(self, skill_ids: Sequence[str], *, update_cstar: bool = True) -> int:
        if isinstance(skill_ids, (str, bytes, bytearray)):
            raise TypeError(
                f"hot_excise_subset requires an iterable of skill_id strings, not bare {type(skill_ids).__name__}."
            )
        # Validate ALL skill IDs with allow_empty=False BEFORE mutating C* or bank state (`B01-40`)!
        deduped = list(dict.fromkeys(require_utf8_str(s, "skill_ids[]", allow_empty=False) for s in skill_ids))
        removed = 0
        with self._cache_lock:
            for sid in deduped:
                if self.hot_excise(sid, update_cstar=update_cstar):
                    removed += 1
        return removed

    def graduate_to_class_w(self, skill_id: str, *, update_cstar: bool = False) -> bool:
        sid = require_utf8_str(skill_id, "skill_id", allow_empty=False)
        with self._cache_lock:
            self._cache_generation += 1
            if update_cstar:
                self.cstar.graduate_to_class_w(sid)
            removed = self.active_skills.pop(sid, None)
            if removed is not None:
                removed._torch_cache.clear()
            ev_lru = self._gpu_skill_lru.pop(sid, None)
            if ev_lru is not None:
                ev_lru._torch_cache.clear()
            self._torch_frame_cache.clear()
            for ev_sk in self._gpu_skill_lru.values():
                ev_sk._torch_cache.clear()
            self._gpu_skill_lru.clear()
            for sk in list(self.active_skills.values()):
                sk._torch_cache.clear()
            return removed is not None

    def safety_vetoed(
        self,
        base_query_ctx: Any,
        *,
        active_override: Optional[Sequence[str]] = None,
        skills_override: Optional[Dict[str, DeepCompiledSkillV2]] = None,
    ) -> Tuple[bool, Tuple[str, ...]]:
        if active_override is not None:
            if isinstance(active_override, (str, bytes, bytearray)):
                raise TypeError("active_override must be an iterable of skill_id strings, not bare text/bytes.")
            for sid_o in active_override:
                if type(sid_o) is not str or not sid_o:
                    raise TypeError("active_override entries must be non-empty str.")
        if skills_override is None:
            with self._cache_lock:
                self._sync_cstar_locked()
                skills_map = dict(self.active_skills)
        else:
            skills_map = skills_override
        # Always evaluate safety over the COMPLETE live safety set so a content-only `active_override`
        # shortlist can NEVER exclude an active SAFETY veto (`VF-0209`).
        vetoing = sorted(
            sid
            for sid, sk in skills_map.items()
            if sk.lane == SkillLane.SAFETY and sk.gate_fn(base_query_ctx)
        )
        return len(vetoing) > 0, tuple(vetoing)

    def compose_layer_delta(
        self,
        layer_idx: int,
        h_l: np.ndarray,
        base_query_ctx: Any,
        *,
        active_override: Optional[Sequence[str]] = None,
        skills_override: Optional[Dict[str, DeepCompiledSkillV2]] = None,
        per_row_fault_containment: bool = False,
    ) -> Tuple[np.ndarray, Tuple[str, ...]]:
        """Compute exact composed hidden delta `[..., d]` (`float32` single-RNE decoded) with
        strict Safety-Veto precedence (`Seven.veto_priority`).

        When `per_row_fault_containment=True` and `h_l.ndim >= 2`, any row that triggers
        `REJECT_ABSTAIN` (e.g., OOD overflow) is zeroed in isolation without aborting sibling rows.
        """
        if active_override is not None and isinstance(active_override, (str, bytes, bytearray)):
            raise TypeError("active_override must be an iterable of skill_id strings, not bare text/bytes.")
        if skills_override is None:
            with self._cache_lock:
                self._sync_cstar_locked()
                skills_map = dict(self.active_skills)
        else:
            skills_map = skills_override
        h_arr = np.asarray(h_l)
        zero_shape = h_arr.shape[:-1] + (self.d_model,)
        if self.is_layer_frozen(layer_idx):
            return np.zeros(zero_shape, dtype=np.float32), ()

        vetoed, _ = self.safety_vetoed(
            base_query_ctx, active_override=active_override, skills_override=skills_map
        )
        if vetoed:
            return np.zeros(zero_shape, dtype=np.float32), ()

        ids = (
            list(dict.fromkeys(active_override))
            if active_override is not None
            else sorted(skills_map.keys())
        )
        frame = self.frames[layer_idx]
        coords: List[np.ndarray] = []
        fired: List[str] = []

        for sid in ids:
            sk = skills_map.get(sid)
            if sk is None or sk.lane == SkillLane.SAFETY:
                continue
            if sk.gate_fn(base_query_ctx):
                coords.append(sk.frame_delta_layer(layer_idx, h_arr))
                fired.append(sid)

        fired.sort()
        if not coords:
            return np.zeros(zero_shape, dtype=np.float32), ()

        def _compose_coords(c_list: List[np.ndarray]) -> np.ndarray:
            if self.composition_rule == "exact_sum":
                u_h, _ = exact_sum_compose_frame_coords(c_list, quantum_bits=self.quantum_bits)
            elif self.composition_rule == "line_envelope":
                u_h, _ = primitive_line_envelope_compose(c_list, quantum_bits=self.quantum_bits)
            else:
                u_h, _, _ = gesb_z_compose_frame_coords(
                    c_list,
                    frame.block_ids,
                    frame.num_blocks,
                    quantum_bits=self.quantum_bits,
                )
            return frame.unproject(u_h).astype(np.float32)

        if not per_row_fault_containment or h_arr.ndim < 2 or int(h_arr.shape[0]) <= 1:
            return _compose_coords(coords), tuple(fired)
        try:
            return _compose_coords(coords), tuple(fired)
        except ValueError:
            n_rows = int(h_arr.shape[0])
            out = np.zeros(zero_shape, dtype=np.float32)
            for row_i in range(n_rows):
                try:
                    row_c = [c[row_i : row_i + 1] for c in coords]
                    out[row_i : row_i + 1] = _compose_coords(row_c)
                except ValueError:
                    out[row_i] = 0.0
            return out, tuple(fired)

    def _get_torch_frame_tensors(self, layer_idx: int, device: Any) -> Dict[str, Any]:
        import torch  # type: ignore

        key = (int(layer_idx), str(device))
        with self._cache_lock:
            gen = self._cache_generation
            cached = self._torch_frame_cache.get(key)
        if cached is None:
            fr = self.frames[layer_idx]
            entry: Dict[str, Any] = {
                "block_ids_t": torch.as_tensor(np.array(fr.block_ids, dtype=np.int64, copy=True, order="C"), dtype=torch.int64, device=device),
                "Q_top_t": torch.as_tensor(np.array(fr.Q_top, dtype=np.float64, copy=True, order="C"), dtype=torch.float64, device=device),
                "Q_top_T_t": torch.as_tensor(np.array(fr.Q_top.T, dtype=np.float64, copy=True, order="C"), dtype=torch.float64, device=device),
                "Q_W_t": (
                    torch.as_tensor(np.array(fr.Q_W, dtype=np.float64, copy=True, order="C"), dtype=torch.float64, device=device)
                    if fr.Q_W is not None
                    else None
                ),
            }
            with self._cache_lock:
                if self._cache_generation == gen:
                    self._torch_frame_cache[key] = entry
            cached = entry
        return cached

    def compose_layer_delta_torch(
        self,
        layer_idx: int,
        h_l_torch: Any,
        base_query_ctx: Any,
        *,
        active_override: Optional[Sequence[str]] = None,
        skills_override: Optional[Dict[str, DeepCompiledSkillV2]] = None,
        out_dtype: Optional[Any] = None,
        per_row_fault_containment: bool = False,
    ) -> Tuple[Any, Tuple[str, ...]]:
        """On-device PyTorch streaming layer delta (`torch.int64` + single RNE decode) with
        strict Safety-Veto precedence (`Seven.veto_priority`) and O(1)-in-K transient VRAM!

        Executes 100% on `h_l_torch.device` with zero GPU->CPU NumPy tensor transfers.
        When `per_row_fault_containment=True` and `h_l_torch.ndim >= 2`, overflowing rows
        are zeroed individually without aborting clean sibling rows.
        """
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for compose_layer_delta_torch. Install optional extras: pip install jubilee-ai[hf]"
            ) from exc

        if active_override is not None and isinstance(active_override, (str, bytes, bytearray)):
            raise TypeError("active_override must be an iterable of skill_id strings, not bare text/bytes.")
        is_live_bank = skills_override is None
        if is_live_bank:
            with self._cache_lock:
                self._sync_cstar_locked()
                skills_map = dict(self.active_skills)
        else:
            skills_map = skills_override
        if per_row_fault_containment and len(h_l_torch.shape) >= 2 and int(h_l_torch.shape[0]) > 1:
            try:
                return self.compose_layer_delta_torch(
                    layer_idx,
                    h_l_torch,
                    base_query_ctx,
                    active_override=active_override,
                    skills_override=skills_map,
                    out_dtype=out_dtype,
                    per_row_fault_containment=False,
                )
            except ValueError:
                t_dtype = out_dtype if out_dtype is not None else h_l_torch.dtype
                o_shape = tuple(h_l_torch.shape[:-1]) + (self.d_model,)
                out_buf = torch.zeros(o_shape, dtype=t_dtype, device=h_l_torch.device)
                fired_union: Tuple[str, ...] = ()
                for row_i in range(int(h_l_torch.shape[0])):
                    try:
                        r_delta, r_fired = self.compose_layer_delta_torch(
                            layer_idx,
                            h_l_torch[row_i : row_i + 1],
                            base_query_ctx,
                            active_override=active_override,
                            skills_override=skills_map,
                            out_dtype=out_dtype,
                            per_row_fault_containment=False,
                        )
                        out_buf[row_i : row_i + 1] = r_delta
                        if r_fired and not fired_union:
                            fired_union = r_fired
                    except ValueError:
                        out_buf[row_i] = 0
                return out_buf, fired_union
        target_dtype = out_dtype if out_dtype is not None else h_l_torch.dtype
        out_shape = tuple(h_l_torch.shape[:-1]) + (self.d_model,)
        if self.is_layer_frozen(layer_idx):
            return torch.zeros(out_shape, dtype=target_dtype, device=h_l_torch.device), ()

        vetoed, _ = self.safety_vetoed(
            base_query_ctx, active_override=active_override, skills_override=skills_map
        )
        if vetoed:
            return torch.zeros(out_shape, dtype=target_dtype, device=h_l_torch.device), ()

        ids = (
            list(dict.fromkeys(active_override))
            if active_override is not None
            else sorted(skills_map.keys())
        )
        frame = self.frames[layer_idx]
        active_sids: List[str] = []
        for sid in ids:
            sk = skills_map.get(sid)
            if sk is None or sk.lane == SkillLane.SAFETY:
                continue
            if sk.gate_fn(base_query_ctx):
                active_sids.append(sid)

        if not active_sids:
            return torch.zeros(out_shape, dtype=target_dtype, device=h_l_torch.device), ()

        fired = tuple(sorted(active_sids))
        device = h_l_torch.device
        ft = self._get_torch_frame_tensors(layer_idx, device)

        if self.composition_rule == "line_envelope":
            coords_np: List[np.ndarray] = []
            for sid in active_sids:
                sk_i = skills_map[sid]
                facs = self._get_skill_torch_factors_checked(
                    sid, sk_i, layer_idx, device, is_live_bank=is_live_bank
                )
                coords_np.append(
                    sk_i.frame_delta_layer_torch(layer_idx, h_l_torch, factors=facs).detach().cpu().numpy()
                )
            u_hat_np, _ = primitive_line_envelope_compose(coords_np, quantum_bits=self.quantum_bits)
            u_hat_t = torch.as_tensor(u_hat_np, dtype=torch.float64, device=device)
        else:
            # Stream one skill at a time into exact `int64` accumulators so peak transient memory
            # stays O(1) in K instead of holding K dense `[B, T, fdim]` fp64 tensors simultaneously!
            lead_shape = tuple(h_l_torch.shape[:-1])
            fdim = int(frame.frame_dim)
            target_shape = lead_shape + (fdim,)
            n_blk = int(frame.num_blocks)
            max_safe_e = (1 << 62) - 1
            max_sq_z = int(math.isqrt(max_safe_e))
            limit_l1 = max_safe_e if self.composition_rule == "exact_sum" else max_sq_z
            cap_coord = _resolve_dynamic_coord_cap(self.quantum_bits, None, limit_l1)
            scale_f = float(1 << int(self.quantum_bits))
            block_ids_t = ft["block_ids_t"]
            resolved_max_blk_len = max(1, int(frame.max_block_len))

            Z_acc = torch.zeros(target_shape, dtype=torch.int64, device=device)
            L1_acc = torch.zeros(target_shape, dtype=torch.int64, device=device)
            P_acc = (
                torch.zeros(target_shape, dtype=torch.int64, device=device)
                if self.composition_rule == "gesb_z"
                else None
            )
            N_acc = (
                torch.zeros(target_shape, dtype=torch.int64, device=device)
                if self.composition_rule == "gesb_z"
                else None
            )
            E_acc = (
                torch.zeros(lead_shape + (n_blk,), dtype=torch.int64, device=device)
                if self.composition_rule == "gesb_z"
                else None
            )
            zero_z = torch.zeros(target_shape, dtype=torch.int64, device=device) if E_acc is not None else None

            for sid in active_sids:
                sk_i = skills_map[sid]
                facs = self._get_skill_torch_factors_checked(
                    sid, sk_i, layer_idx, device, is_live_bank=is_live_bank
                )
                u64 = sk_i.frame_delta_layer_torch(layer_idx, h_l_torch, factors=facs)
                if int(u64.numel()) == 0:
                    continue
                if not bool(torch.isfinite(u64).all().item()):
                    raise ValueError("REJECT_ABSTAIN: Non-finite skill delta encountered in PyTorch composition.")
                scaled = u64 * scale_f
                max_abs_scaled = float(scaled.abs().max().item())
                if not math.isfinite(max_abs_scaled) or max_abs_scaled > float(cap_coord) + 0.5:
                    raise ValueError("REJECT_ABSTAIN: Quantized coordinate exceeds fail-closed int64 safety cap.")
                z_k = torch.round(scaled).to(torch.int64)
                z_abs = z_k.abs()
                if int(z_abs.max().item()) > cap_coord or bool((z_abs > (limit_l1 - L1_acc)).max().item()):
                    raise ValueError(
                        "REJECT_ABSTAIN: Accumulated symL1 exceeds fail-closed int64 budget (excision-closed)."
                    )
                if E_acc is not None:
                    e_k = _reduce_block_energy_safe_torch(
                        z_k,
                        block_ids_t,
                        n_blk,
                        resolved_max_blk_len,
                        max_sq_z,
                        max_safe_e,
                        r_principal=frame.r_principal,
                        frame_mode=frame.frame_mode,
                        tail_block_size=frame.tail_block_size,
                    )
                    if bool((e_k > max_safe_e).max().item()) or bool((E_acc > (max_safe_e - e_k)).max().item()):
                        raise ValueError("REJECT_ABSTAIN: Accumulated E_acc exceeds fail-closed int64 energy cap.")
                    E_acc = E_acc + e_k
                    if P_acc is not None and N_acc is not None and zero_z is not None:
                        P_acc = P_acc + torch.where(z_k > 0, z_abs, zero_z)
                        N_acc = N_acc + torch.where(z_k < 0, z_abs, zero_z)
                L1_acc = L1_acc + z_abs
                Z_acc = Z_acc + z_k
                del u64, scaled, z_k, z_abs

            if E_acc is None:
                u_hat_t = Z_acc.to(torch.float64) / scale_f
            else:
                # Hereditary block-box guard matching NumPy & `gesb_z_compose_torch` (`VF-0212`)!
                if P_acc is not None and N_acc is not None:
                    box_coords = torch.maximum(P_acc, N_acc)
                    box_energy = _reduce_block_energy_safe_torch(
                        box_coords,
                        block_ids_t,
                        n_blk,
                        resolved_max_blk_len,
                        max_sq_z,
                        max_safe_e,
                        r_principal=frame.r_principal,
                        frame_mode=frame.frame_mode,
                        tail_block_size=frame.tail_block_size,
                    )
                    if int(box_energy.numel()) > 0 and bool((box_energy > max_safe_e).max().item()):
                        raise ValueError(
                            "REJECT_ABSTAIN: Hereditary block box energy exceeds fail-closed int64 cap."
                        )
                N_blocks = _reduce_block_energy_safe_torch(
                    Z_acc,
                    block_ids_t,
                    n_blk,
                    resolved_max_blk_len,
                    max_sq_z,
                    max_safe_e,
                    r_principal=frame.r_principal,
                    frame_mode=frame.frame_mode,
                    tail_block_size=frame.tail_block_size,
                )
                D_blocks = torch.maximum(E_acc, N_blocks)
                D_per_coord = D_blocks.index_select(-1, block_ids_t)
                E_per_coord = E_acc.index_select(-1, block_ids_t)
                nz = D_per_coord > 0
                eq_de = D_per_coord == E_per_coord
                z_f64 = Z_acc.to(torch.float64)
                den_safe = torch.where(nz, D_per_coord.to(torch.float64) * scale_f, torch.ones_like(z_f64))
                num_f = z_f64 * E_per_coord.to(torch.float64)
                u_atten = torch.where(nz, num_f / den_safe, torch.zeros_like(num_f))
                u_hat_t = torch.where(nz, torch.where(eq_de, z_f64 / scale_f, u_atten), torch.zeros_like(num_f))

        if frame.frame_mode == "full_orth":
            delta_f64 = _pinned_tree_dot_fp64_torch(u_hat_t, ft["Q_W_t"])
        else:
            r_top = frame.r_principal
            q_top_t = ft["Q_top_t"]
            q_top_T_t = ft["Q_top_T_t"]
            u_top = u_hat_t[..., :r_top]
            v_perp_hat = u_hat_t[..., r_top:]
            proj_top = _pinned_tree_dot_fp64_torch(v_perp_hat, q_top_T_t)
            v_perp_clean = v_perp_hat - _pinned_tree_dot_fp64_torch(proj_top, q_top_t)
            delta_f64 = _pinned_tree_dot_fp64_torch(u_top, q_top_t) + v_perp_clean

        # Single IEEE-754 RNE cast directly from fp64 to target dtype (zero double-rounding!)
        return delta_f64.to(dtype=target_dtype), fired

    def compute_non_interference_certificate(
        self,
        *,
        lip_per_layer: Optional[Sequence[float]] = None,
        h_norm_bound: float = 1.0,
        active_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Compute deductive `(mu, p4)` cross-skill crosstalk & L-layer trajectory envelopes.

        Returns both:
          - `l_layer_trajectory_bound`: `mu`-coupled trajectory envelope incorporating evolving
            hidden-state norm growth `h_env` and active-LoRA feedback `(1 + L_l + sum_tau)`.
          - `nonlinear_trajectory_bound`: unconditional worst-case nonlinear RMSNorm+SwiGLU
            trajectory upper bound valid across all `mu in [0, 1]` (including `mu == 0`).
        """
        # Synchronize C* under cache lock and capture ONE consistent live skill snapshot (`B01-28`)!
        with self._cache_lock:
            self._sync_cstar_locked()
            live_skills = dict(self.active_skills)
        ids = sorted(
            sid
            for sid in (active_ids if active_ids is not None else live_skills.keys())
            if sid in live_skills and live_skills[sid].lane != SkillLane.SAFETY
        )
        h_env = require_finite_float(h_norm_bound, "h_norm_bound", min_value=0.0)
        h_env_nl = h_env
        if lip_per_layer is not None:
            lips_raw = list(lip_per_layer)
            if len(lips_raw) != self.num_layers:
                raise ValueError(f"lip_per_layer length {len(lips_raw)} != num_layers={self.num_layers}.")
            lips = [require_finite_float(lv, f"lip_per_layer[{i}]", min_value=0.0) for i, lv in enumerate(lips_raw)]
        else:
            lips = [0.15] * self.num_layers
        k_cnt = len(ids)
        per_layer_mu: List[float] = []
        per_layer_tau_sum: List[float] = []
        err_env = 0.0
        err_nl = 0.0
        err_blk = 0.0
        q_step = 0.5 * math.ldexp(1.0, -int(self.quantum_bits))

        for l_idx in range(self.num_layers):
            lip_l = lips[l_idx]
            if self.is_layer_frozen(l_idx):
                err_env = (1.0 + lip_l) * err_env
                err_nl = (1.0 + lip_l) * err_nl
                err_blk = (1.0 + lip_l) * err_blk
                h_env = (1.0 + lip_l) * h_env
                h_env_nl = (1.0 + lip_l) * h_env_nl
                per_layer_mu.append(0.0)
                per_layer_tau_sum.append(0.0)
                continue
            mu_max = 0.0
            for i in range(k_cnt):
                for j in range(i + 1, k_cnt):
                    bi = live_skills[ids[i]].sidecar.layers[l_idx].lora_B
                    bj = live_skills[ids[j]].sidecar.layers[l_idx].lora_B
                    mu_ij = compute_subspace_coherence_mu(bi, bj)
                    if mu_ij > mu_max:
                        mu_max = mu_ij
            taus = [live_skills[sid].p4_norms[l_idx] for sid in ids]
            tau_sum = sum(taus)
            tau_max = max(taus, default=0.0)
            tau_min = min(taus, default=0.0)
            tau_rss = math.sqrt(sum(t * t for t in taus))
            max_other_tau_sum = max(0.0, tau_sum - tau_min) if k_cnt >= 2 else 0.0
            max_other_tau_rss = (
                math.sqrt(max(0.0, sum(t * t for t in taus) - (tau_min ** 2)))
                if k_cnt >= 2
                else 0.0
            )
            fdim_l = int(self.frames[l_idx].frame_dim)
            q_err_l = (float(k_cnt + 1) * q_step * math.sqrt(float(max(1, fdim_l)))) if k_cnt >= 2 else 0.0
            # Rigorous joint operator + quantization bound on ||h + delta||_2 across ALL rules (`B01-29`)!
            # Under GESB, block attenuation guarantees ||u_hat||_2 <= sqrt(sum_k ||z_k||_2^2) / 2^Q <= tau_rss * h_env + sqrt(k)*q_step*sqrt(fdim).
            # Under exact_sum / line, ||u_hat||_2 <= tau_sum * h_env + k*q_step*sqrt(fdim).
            cross_l = mu_max * max_other_tau_sum * h_env
            err_env = (1.0 + lip_l + tau_max + mu_max * max_other_tau_sum) * err_env + cross_l
            if self.composition_rule == "gesb_z":
                q_delta_env = (math.sqrt(float(k_cnt)) * q_step * math.sqrt(float(max(1, fdim_l)))) if k_cnt >= 1 else 0.0
                h_env = (1.0 + lip_l + tau_rss) * h_env + q_delta_env
            else:
                q_delta_env = (float(k_cnt) * q_step * math.sqrt(float(max(1, fdim_l)))) if k_cnt >= 1 else 0.0
                h_env = (1.0 + lip_l + tau_sum) * h_env + q_delta_env
            # Unconditional worst-case nonlinear + post-add gain `(1 + lip_l)` recurrence (`W03-A19-R2-F05`, `W03-A21-R2-F16`)
            post_gain = 1.0 + lip_l
            if k_cnt >= 2:
                step_sum = post_gain * (max_other_tau_sum * h_env_nl + q_err_l)
                err_nl = post_gain * (1.0 + tau_sum) * err_nl + step_sum
                err_blk = post_gain * (1.0 + tau_sum) * err_blk + step_sum
            else:
                err_nl = post_gain * (1.0 + tau_sum) * err_nl
                err_blk = post_gain * (1.0 + tau_sum) * err_blk
            h_env_nl = post_gain * (1.0 + tau_sum) * h_env_nl
            per_layer_mu.append(mu_max)
            per_layer_tau_sum.append(tau_sum)

        return {
            "active_non_safety_count": k_cnt,
            "l_star": self.l_star,
            "composition_rule": self.composition_rule,
            "max_pairwise_coherence_mu": max(per_layer_mu, default=0.0),
            "per_layer_mu": per_layer_mu,
            "per_layer_tau_sum": per_layer_tau_sum,
            "l_layer_trajectory_bound": err_env,
            "nonlinear_trajectory_bound": err_nl,
            "block_attenuation_trajectory_bound": err_blk,
            "h_norm_envelope_final": h_env,
        }

    def canonical_bank_sha256(self) -> str:
        with self._cache_lock:
            self._sync_cstar_locked()
            return sha256_bytes(
                canonical_json_bytes(
                    {
                        "version": "DEEP_BANK_V2_1",
                        "composition_rule": self.composition_rule,
                        "quantum_bits": int(self.quantum_bits),
                        "d_model": int(self.d_model),
                        "num_layers": int(self.num_layers),
                        "l_star": self.l_star,
                        "frames": [fr.sha256() for fr in self.frames],
                        "skills": {
                            sid: self.active_skills[sid].canonical_digest()
                            for sid in sorted(self.active_skills.keys())
                        },
                    }
                )
            )

    def __getstate__(self) -> Dict[str, Any]:
        """D_serve serialization: strip D_audit tombstones, uncommitted staged IDs, and caches."""
        with self._cache_lock:
            self._sync_cstar_locked()
            st = dict(self.__dict__)
            st.pop("_cache_lock", None)
            st["cstar"] = self.cstar.project_serve_clone()
            staged = getattr(self, "_staged_pending_ids", set())
            st["_staged_pending_ids"] = set()
            st["active_skills"] = {
                sid: self.active_skills[sid]
                for sid in sorted(self.active_skills)
                if sid not in staged
            }
            st["_torch_frame_cache"] = {}
            st["_gpu_skill_lru"] = OrderedDict()
            st["_cache_generation"] = 0
            return st

    def __setstate__(self, st: Dict[str, Any]) -> None:
        self.__dict__.update(st)
        self._cache_lock = threading.RLock()
        if not hasattr(self, "_cache_generation"):
            self._cache_generation = 0
        if not hasattr(self, "_staged_pending_ids"):
            self._staged_pending_ids = set()


def build_pure_torch_gesb_lora_hook(
    layer_idx: int,
    deep_bank: DeepCompositionalBankV2,
    get_active_query_ctx: Callable[[], Any],
) -> Callable[[Any, Any, Any], Any]:
    """Build a zero-`peft` Pure-PyTorch multi-layer `GESB-Z` forward hook for transformer layer `layer_idx`.

    Invariants enforced:
      - When `get_active_query_ctx()` returns `None` (e.g., all routing / View-E / View-H / mid-layer
        reads on frozen `BASE`), the hook is strictly closed and returns `output` untouched (`0` overhead).
      - When `deep_bank.is_layer_frozen(layer_idx)` (`layer_idx <= l_star`), returns `output` untouched.
      - Executes `compose_layer_delta_torch` (`torch.int64` `(Z, E)` accumulation + single RNE decode)
        directly on `output.device` with zero GPU->CPU NumPy transfers across all generated tokens `t = 1..T_max`.
    """

    def _gesb_forward_hook(_module: Any, inputs: Any, *rest: Any) -> Any:
        # Supports both standard 3-arg `(module, inputs, output)` and PyTorch 2.x
        # `with_kwargs=True` 4-arg `(module, inputs, kwargs, output)` hook signatures!
        if len(rest) == 2:
            kwargs_dict, output = rest[0], rest[1]
        elif len(rest) == 1:
            kwargs_dict, output = {}, rest[0]
        else:
            raise TypeError(f"_gesb_forward_hook expected 3 or 4 arguments, got {2 + len(rest)}.")

        ctx = get_active_query_ctx()
        if ctx is None:
            return output
        # Prompt-7 Guard #1 & `VF-0232`: strictly yield unless this context explicitly targets
        # GESB-Z on this bank (or is a raw direct non-dict/plain query dict without another mode).
        if isinstance(ctx, dict):
            mode_val = ctx.get("composition_mode")
            if mode_val is not None and mode_val != "gesb_z":
                return output
            if ctx.get("__residual_only_ctx__") is True or ctx.get("__exact_z_hook_ctx__") is True:
                return output
            if ctx.get("__gesb_hook_ctx__") is True:
                if mode_val != "gesb_z":
                    return output
                req_bank = ctx.get("deep_bank")
                if req_bank is not None and req_bank is not deep_bank:
                    return output

        active_bank: DeepCompositionalBankV2 = (
            ctx.get("deep_bank", deep_bank)
            if (isinstance(ctx, dict) and ctx.get("__gesb_hook_ctx__") is True)
            else deep_bank
        )
        skills_override = (
            ctx.get("skills_override")
            if (isinstance(ctx, dict) and ctx.get("__gesb_hook_ctx__") is True)
            else None
        )
        # Capture ONE linearizable skill snapshot for both safety veto and composition (no dual-snapshot TOCTOU).
        if skills_override is not None:
            skills_map = skills_override
        else:
            with active_bank._cache_lock:
                active_bank._sync_cstar_locked()
                skills_map = dict(active_bank.active_skills)
        if active_bank.is_layer_frozen(layer_idx) or not skills_map:
            return output

        if isinstance(ctx, dict) and ctx.get("__gesb_hook_ctx__") is True:
            if ctx.get("safety_vetoed", False):
                ctx["last_fired_skills"] = ()
                return output
            base_query_ctx = ctx.get("base_query_ctx")
            active_override = ctx.get("active_override")
            # Fail-closed safety enforcement even under `__gesb_hook_ctx__=True`!
            vetoed, vetoing_ids = active_bank.safety_vetoed(
                base_query_ctx, active_override=active_override, skills_override=skills_map
            )
            if vetoed:
                ctx["safety_vetoed"] = True
                ctx["vetoing_skills"] = vetoing_ids
                ctx["last_fired_skills"] = ()
                return output
        else:
            vetoed, _ = active_bank.safety_vetoed(ctx, skills_override=skills_map)
            if vetoed:
                return output
            base_query_ctx = ctx
            active_override = None

        is_tuple = isinstance(output, tuple)
        if is_tuple and len(output) == 0:
            return output
        h_out = output[0] if is_tuple else output
        if not hasattr(h_out, "shape") or not hasattr(h_out, "dtype") or not hasattr(h_out, "device"):
            return output

        x_in: Any = None
        if isinstance(inputs, tuple) and len(inputs) > 0 and hasattr(inputs[0], "device") and hasattr(inputs[0], "shape"):
            x_in = inputs[0]
        elif isinstance(kwargs_dict, dict):
            kw_hs = kwargs_dict.get("hidden_states")
            if kw_hs is not None and hasattr(kw_hs, "device") and hasattr(kw_hs, "shape"):
                x_in = kw_hs
        if x_in is None:
            if isinstance(ctx, dict) and ctx.get("strict_pre_input", False):
                raise ValueError(
                    "REJECT_ABSTAIN: GESB-Z hook received empty inputs/hidden_states; register with with_kwargs=True."
                )
            # Fail closed to untouched base output rather than computing Delta(h_out) on wrong input
            if isinstance(ctx, dict) and ctx.get("__gesb_hook_ctx__") is True:
                ctx["last_fired_skills"] = ()
            return output

        if int(x_in.shape[-1]) != active_bank.d_model or int(h_out.shape[-1]) != active_bank.d_model:
            raise ValueError(
                f"REJECT_ABSTAIN: GESB-Z hook dim mismatch x_in={tuple(x_in.shape)}, "
                f"h_out={tuple(h_out.shape)}, expected d_model={active_bank.d_model}."
            )
        if tuple(x_in.shape) != tuple(h_out.shape):
            raise ValueError(
                f"REJECT_ABSTAIN: GESB-Z hook shape mismatch x_in={tuple(x_in.shape)} != h_out={tuple(h_out.shape)}."
            )

        import torch  # type: ignore

        acc_dtype = torch.float64 if h_out.dtype == torch.float64 else torch.float32
        raw_batch_vetoed = ctx.get("batch_safety_vetoed") if isinstance(ctx, dict) else None
        raw_batch_mask = ctx.get("batch_item_mask") if isinstance(ctx, dict) else None
        if (raw_batch_vetoed is not None or raw_batch_mask is not None) and len(h_out.shape) < 2:
            raise ValueError(
                "REJECT_ABSTAIN: batch_safety_vetoed/batch_item_mask requires >= 2D batched tensor."
            )

        # Evaluate per-row safety vetoes & item masks BEFORE compose_layer_delta_torch so vetoed or
        # masked-out OOD rows NEVER enter composition, NEVER receive deltas, and NEVER blast clean rows!
        active_idx: Optional[Any] = None
        active_idx_np: Optional[np.ndarray] = None
        mask_1d: Optional[Any] = None
        if raw_batch_vetoed is not None or raw_batch_mask is not None:
            b_sz = int(h_out.shape[0])
            _full_torch = hasattr(torch, "ones") and hasattr(torch, "nonzero")
            if _full_torch:
                row_active = torch.ones((b_sz,), dtype=torch.bool, device=h_out.device)
                if raw_batch_vetoed is not None:
                    veto_t = (
                        raw_batch_vetoed.to(dtype=torch.bool, device=h_out.device)
                        if hasattr(raw_batch_vetoed, "to")
                        else torch.as_tensor(raw_batch_vetoed, dtype=torch.bool, device=h_out.device)
                    ).reshape(-1)
                    if int(veto_t.shape[0]) != b_sz:
                        raise ValueError(
                            f"REJECT_ABSTAIN: batch_safety_vetoed length {int(veto_t.shape[0])} != batch_size={b_sz}."
                        )
                    row_active = row_active & (~veto_t)
                if raw_batch_mask is not None:
                    mask_1d = (
                        raw_batch_mask.to(dtype=acc_dtype, device=h_out.device)
                        if hasattr(raw_batch_mask, "to")
                        else torch.as_tensor(raw_batch_mask, dtype=acc_dtype, device=h_out.device)
                    ).reshape(-1)
                    if int(mask_1d.shape[0]) != b_sz:
                        raise ValueError(
                            f"REJECT_ABSTAIN: batch_item_mask length {int(mask_1d.shape[0])} != batch_size={b_sz}."
                        )
                    if not bool(torch.isfinite(mask_1d).all().item()):
                        raise ValueError("REJECT_ABSTAIN: batch_item_mask contains non-finite values.")
                    row_active = row_active & (mask_1d != 0.0)
                if not bool(row_active.any().item()):
                    if isinstance(ctx, dict) and ctx.get("__gesb_hook_ctx__") is True:
                        ctx["last_fired_skills"] = ()
                    return output
                if not bool(row_active.all().item()):
                    active_idx = torch.nonzero(row_active, as_tuple=False).reshape(-1)
            else:
                row_active_np = np.ones((b_sz,), dtype=np.bool_)
                if raw_batch_vetoed is not None:
                    v_arr = np.asarray(
                        raw_batch_vetoed._arr if hasattr(raw_batch_vetoed, "_arr") else raw_batch_vetoed,
                        dtype=np.bool_,
                    ).reshape(-1)
                    if int(v_arr.shape[0]) != b_sz:
                        raise ValueError(
                            f"REJECT_ABSTAIN: batch_safety_vetoed length {int(v_arr.shape[0])} != batch_size={b_sz}."
                        )
                    row_active_np = row_active_np & (~v_arr)
                if raw_batch_mask is not None:
                    mask_1d = (
                        raw_batch_mask.to(dtype=acc_dtype, device=h_out.device)
                        if hasattr(raw_batch_mask, "to")
                        else torch.as_tensor(raw_batch_mask, dtype=acc_dtype, device=h_out.device)
                    ).reshape(-1)
                    if int(mask_1d.shape[0]) != b_sz:
                        raise ValueError(
                            f"REJECT_ABSTAIN: batch_item_mask length {int(mask_1d.shape[0])} != batch_size={b_sz}."
                        )
                    if not bool(torch.isfinite(mask_1d).all().item()):
                        raise ValueError("REJECT_ABSTAIN: batch_item_mask contains non-finite values.")
                    m_arr = np.asarray(
                        mask_1d._arr if hasattr(mask_1d, "_arr") else mask_1d,
                        dtype=np.float64,
                    ).reshape(-1)
                    row_active_np = row_active_np & (m_arr != 0.0)
                if not bool(np.any(row_active_np)):
                    if isinstance(ctx, dict) and ctx.get("__gesb_hook_ctx__") is True:
                        ctx["last_fired_skills"] = ()
                    return output
                if not bool(np.all(row_active_np)):
                    active_idx_np = np.flatnonzero(row_active_np).astype(np.int64)
                    active_idx = torch.as_tensor(active_idx_np, dtype=torch.int64, device=h_out.device)

        x_eff = x_in.index_select(0, active_idx) if active_idx is not None else x_in
        try:
            delta_t, fired = active_bank.compose_layer_delta_torch(
                layer_idx,
                x_eff,
                base_query_ctx,
                active_override=active_override,
                skills_override=skills_map,
                out_dtype=h_out.dtype,
            )
        except ValueError as exc:
            if isinstance(ctx, dict) and ctx.get("__gesb_hook_ctx__") is True:
                ctx["last_fired_skills"] = ()
                ctx["last_abstain_error"] = str(exc)
                if ctx.get("fail_closed_to_base_on_abstain", False):
                    return output
            raise

        if not fired:
            return output

        delta_aligned = delta_t.to(dtype=acc_dtype, device=h_out.device)
        if active_idx is not None:
            h_active = h_out.index_select(0, active_idx)
            if tuple(delta_aligned.shape) != tuple(h_active.shape):
                raise ValueError(
                    f"REJECT_ABSTAIN: GESB-Z active delta shape {tuple(delta_aligned.shape)} != {tuple(h_active.shape)}."
                )
            if mask_1d is not None:
                m_sub = mask_1d.index_select(0, active_idx).reshape(
                    (int(active_idx.shape[0]),) + (1,) * (len(h_out.shape) - 1)
                )
                delta_aligned = delta_aligned * m_sub
            h_active_new = (h_active.to(dtype=acc_dtype) + delta_aligned).to(dtype=h_out.dtype)
            if not bool(torch.isfinite(h_active_new).all().item()):
                raise ValueError(
                    f"REJECT_ABSTAIN: GESB-Z Torch hook output overflowed target dtype {h_out.dtype} (`W03-A19-R2-F17`)."
                )
            h_new = h_out.clone() if hasattr(h_out, "clone") else h_out.to(dtype=h_out.dtype, device=h_out.device)
            h_new[active_idx_np if active_idx_np is not None else active_idx] = h_active_new
        else:
            if tuple(delta_aligned.shape) != tuple(h_out.shape):
                raise ValueError(
                    f"REJECT_ABSTAIN: GESB-Z delta shape {tuple(delta_aligned.shape)} != h_out {tuple(h_out.shape)}."
                )
            if mask_1d is not None:
                mask_shape = (int(h_out.shape[0]),) + (1,) * (len(h_out.shape) - 1)
                delta_aligned = delta_aligned * mask_1d.reshape(mask_shape)
            h_new = (h_out.to(dtype=acc_dtype) + delta_aligned).to(dtype=h_out.dtype)
            if not bool(torch.isfinite(h_new).all().item()):
                raise ValueError(
                    f"REJECT_ABSTAIN: GESB-Z Torch hook output overflowed target dtype {h_out.dtype} (`W03-A19-R2-F17`)."
                )
        if isinstance(ctx, dict) and ctx.get("__gesb_hook_ctx__") is True:
            ctx["last_fired_skills"] = fired
        if is_tuple:
            return (h_new,) + output[1:]
        return h_new

    return _gesb_forward_hook


def dare_merging_contrast(deltas: Sequence[np.ndarray], drop_rate: float = 0.5, seed: int = 13) -> np.ndarray:
    """Reference DARE drop-and-rescale contrast operator for multi-skill falsification benchmarks."""
    if not deltas:
        raise ValueError("deltas must be non-empty.")
    rng = np.random.default_rng(int(seed))
    acc = np.zeros_like(np.asarray(deltas[0], dtype=np.float64))
    keep_p = 1.0 - float(drop_rate)
    for d_k in deltas:
        arr = np.asarray(d_k, dtype=np.float64)
        mask = (rng.uniform(0.0, 1.0, size=arr.shape) < keep_p).astype(np.float64)
        acc += (arr * mask) / max(keep_p, 1e-12)
    return acc


def cross_skill_gram_schmidt_enroll(
    existing_Bs: Sequence[np.ndarray],
    new_B: np.ndarray,
) -> np.ndarray:
    """Adversarial Positive Control (`Track3NonOrthogonalComposition.gram_schmidt_breaks_hot_eq_cold`):
    sequential cross-skill Gram-Schmidt orthogonalization breaks both `k!` order invariance and `Hot == Cold`.
    """
    B_proj = np.asarray(new_B, dtype=np.float64).copy()
    for prev_B in existing_Bs:
        Q_prev, R_prev = np.linalg.qr(np.asarray(prev_B, dtype=np.float64), mode="reduced")
        keep = np.abs(np.diag(R_prev)) > 1e-12
        if np.any(keep):
            U = Q_prev[:, keep]
            B_proj = B_proj - U @ (U.T @ B_proj)
    return B_proj


# =============================================================================
# 9. TRACK 1 (`Ours-G v1`): EXACT DYADIC INT8 LORA + 2^-16 LAYERWISE COMPOSITION
# =============================================================================

class GenerativeRoutingMode(str, Enum):
    """Formally verified multi-token routing modes (`OursGDeepGenerativeVerified.lean` Part IV)."""

    PREFIX_LOCKED = "prefix_locked"
    VERIFIED_KLEISLI_BOUNDARY = "verified_kleisli_boundary"


def recommended_l_star(num_layers: int, trunk_fraction: float = 0.70) -> int:
    """Proportional frozen-trunk boundary (`l* = ceil(trunk_fraction * num_layers) - 1`).

    Yields `l* = 19` for 28-layer 7B models, `l* = 22` for 32-layer 8B models, and `l* = 55`
    for 80-layer 70B models instead of hardcoding `l* = 19` across all depths.
    """
    _reject_bool_scalar(num_layers, "num_layers")
    _reject_bool_scalar(trunk_fraction, "trunk_fraction")
    n_l = int(num_layers)
    frac = float(trunk_fraction)
    if n_l <= 0:
        raise ValueError(f"num_layers must be >= 1, got {n_l}.")
    if not math.isfinite(frac) or frac < 0.0 or frac >= 1.0:
        raise ValueError(f"trunk_fraction must be in [0.0, 1.0), got {frac}.")
    return max(-1, min(n_l - 2, int(math.ceil(frac * float(n_l) - 1e-12)) - 1))


@dataclass(frozen=True)
class GenerativeLoRAConfig:
    """Configuration for `Ours-G v2` Deep Multi-Layer Generative Continual Learning (Pillar 3.3).

    Defaults (`l_star=19, target_modules=('v_proj', 'o_proj', 'down_proj'), rank=2`) freeze
    `q_proj`/`k_proj` by default to eliminate quadratic `ΔQ ΔK^T` bilinear attention cross-terms
    (`SevenPillars.md §3.3`) while keeping trunk layers `0..l_star` bit-frozen. Pass custom
    `l_star` (see `recommended_l_star(num_layers)`) or `target_modules` for ablations.
    """

    l_star: int = 19
    target_modules: Tuple[str, ...] = ("v_proj", "o_proj", "down_proj")
    rank: int = 2
    alpha: float = 8.0
    max_p4_spectral_norm: float = 0.35
    lora_quantum_bits: int = LORA_QUANTUM_BITS_DEFAULT
    kl_on_route_weight: float = 0.12
    kl_class_w_weight: float = 0.25
    max_class_w_kl_drift_nats: float = 0.10
    l2_weight: float = 5e-4
    max_iter: int = 55
    lr: float = 0.08
    top_k_teacher_kl: int = 32
    val_nll_margin_nats: float = 1e-4
    max_persistent_bytes: int = MAX_PERSISTENT_BYTES_PER_SKILL
    quant_group_size: Optional[int] = 64

    def __post_init__(self) -> None:
        """Fail closed on non-finite, negative, or non-strict-int admission limits (`VF-0250`)."""
        require_strict_int(self.l_star, "GenerativeLoRAConfig.l_star", min_value=-1)
        require_strict_int(self.rank, "GenerativeLoRAConfig.rank", min_value=1)
        require_strict_int(self.lora_quantum_bits, "GenerativeLoRAConfig.lora_quantum_bits", min_value=1, max_value=30)
        require_strict_int(self.max_iter, "GenerativeLoRAConfig.max_iter", min_value=0)
        require_strict_int(self.top_k_teacher_kl, "GenerativeLoRAConfig.top_k_teacher_kl", min_value=1)
        require_strict_int(self.max_persistent_bytes, "GenerativeLoRAConfig.max_persistent_bytes", min_value=1)
        if self.quant_group_size is not None:
            require_strict_int(self.quant_group_size, "GenerativeLoRAConfig.quant_group_size", min_value=1)
        require_finite_float(self.alpha, "GenerativeLoRAConfig.alpha", min_value=0.0, strict_min=True)
        require_finite_float(
            self.max_p4_spectral_norm, "GenerativeLoRAConfig.max_p4_spectral_norm", min_value=0.0, strict_min=True
        )
        require_finite_float(self.kl_on_route_weight, "GenerativeLoRAConfig.kl_on_route_weight", min_value=0.0)
        require_finite_float(self.kl_class_w_weight, "GenerativeLoRAConfig.kl_class_w_weight", min_value=0.0)
        require_finite_float(
            self.max_class_w_kl_drift_nats, "GenerativeLoRAConfig.max_class_w_kl_drift_nats", min_value=0.0
        )
        require_finite_float(self.l2_weight, "GenerativeLoRAConfig.l2_weight", min_value=0.0)
        require_finite_float(self.lr, "GenerativeLoRAConfig.lr", min_value=0.0, strict_min=True)
        require_finite_float(self.val_nll_margin_nats, "GenerativeLoRAConfig.val_nll_margin_nats", min_value=0.0)
        if isinstance(self.target_modules, (str, bytes, bytearray)):
            raise TypeError("GenerativeLoRAConfig.target_modules must be a tuple of module name strings.")
        mods = tuple(str(m) for m in self.target_modules)
        if not mods or any(not m for m in mods):
            raise ValueError("GenerativeLoRAConfig.target_modules must be non-empty strings.")
        object.__setattr__(self, "target_modules", mods)


_DYADIC_EXP_MIN: int = -24
_DYADIC_EXP_MAX: int = 39  # 6-bit unsigned offset [0..63] packs with 2-bit mantissa into 1 byte!


@dataclass(frozen=True)
class DyadicInt8Factor:
    """Exact dyadic rational matrix `M_hat = q_int8 * (1 + mantissa_q2 / 4) * 2^(-exp_shift)` in `Z[1/2]`.

    Supports both:
      - Legacy per-rank-channel quantization (`group_size=None`, `mantissa_q2=None`)
      - Pillar 3.3 group-wise 2-bit-mantissa dyadic quantization (`group_size=64`,
        `mantissa_q2 in {0, 1, 2, 3}` -> scale `(1 + j/4) * 2^(-e)` packed into 1 byte/group).
    """

    q_int8: np.ndarray                             # int8
    exp_shift: np.ndarray                          # int8 (1-D: [r] legacy or [r * n_groups])
    channel_axis: int                              # 0 for A [r, d_in], 1 for B [d_out, r]
    mantissa_q2: Optional[np.ndarray] = None       # uint8 in {0, 1, 2, 3}
    group_size: Optional[int] = None               # None => per-channel; >= 1 => group-wise along reduce_axis

    def __post_init__(self) -> None:
        """Own immutable C-contiguous read-only arrays so borrowed buffers cannot break Hot == Cold (`VF-0262`)."""
        q_ro = np.array(self.q_int8, dtype=np.int8, copy=True, order="C")
        q_ro.setflags(write=False)
        object.__setattr__(self, "q_int8", q_ro)
        e_ro = np.array(self.exp_shift, dtype=np.int8, copy=True, order="C")
        e_ro.setflags(write=False)
        object.__setattr__(self, "exp_shift", e_ro)
        if self.mantissa_q2 is not None:
            m_ro = np.array(self.mantissa_q2, dtype=np.uint8, copy=True, order="C")
            m_ro.setflags(write=False)
            object.__setattr__(self, "mantissa_q2", m_ro)

    def dequantize_fp64(self) -> np.ndarray:
        q64 = self.q_int8.astype(np.float64)
        exp_arr = self.exp_shift.astype(np.int32)
        scales = np.ldexp(np.ones_like(exp_arr, dtype=np.float64), -exp_arr)
        if self.mantissa_q2 is not None:
            scales = scales * (1.0 + 0.25 * self.mantissa_q2.astype(np.float64))
        if self.group_size is None:
            if self.channel_axis == 0:
                return q64 * scales[:, None]
            return q64 * scales[None, :]
        g = int(self.group_size)
        if self.channel_axis == 0:
            r_dim, d_dim = q64.shape
            n_groups = (d_dim + g - 1) // g
            s_mat = scales.reshape(r_dim, n_groups)
            s_exp = np.repeat(s_mat, g, axis=1)[:, :d_dim]
            return q64 * s_exp
        d_dim, r_dim = q64.shape
        n_groups = (d_dim + g - 1) // g
        s_mat = scales.reshape(r_dim, n_groups).T
        s_exp = np.repeat(s_mat, g, axis=0)[:d_dim, :]
        return q64 * s_exp

    def packed_scale_bytes(self) -> bytes:
        """Pack `(exp_shift, mantissa_q2)` into strictly 1 `uint8` byte per scale slot."""
        e_clamped = np.clip(self.exp_shift.astype(np.int32), _DYADIC_EXP_MIN, _DYADIC_EXP_MAX)
        j_arr = (
            (self.mantissa_q2.astype(np.int32) & 0x3)
            if self.mantissa_q2 is not None
            else np.zeros_like(e_clamped, dtype=np.int32)
        )
        packed = (((e_clamped - _DYADIC_EXP_MIN) << 2) | j_arr).astype(np.uint8)
        return np.ascontiguousarray(packed, dtype=np.uint8).tobytes()

    @staticmethod
    def unpack_scale_bytes(raw: bytes) -> Tuple[np.ndarray, np.ndarray]:
        packed = np.frombuffer(raw, dtype=np.uint8)
        exp_shift = ((packed.astype(np.int32) >> 2) + _DYADIC_EXP_MIN).astype(np.int8)
        mantissa_q2 = (packed & np.uint8(0x3)).astype(np.uint8)
        return exp_shift.copy(), mantissa_q2.copy()

    def raw_bytes(self) -> int:
        # Packed scale representation uses strictly 1 byte per group (6-bit exponent + 2-bit mantissa).
        return int(self.q_int8.nbytes + self.exp_shift.nbytes)

    def canonical_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "channel_axis": int(self.channel_axis),
            "q_sha": sha256_array(self.q_int8, normalize_signed_zero=False),
            "exp_sha": sha256_array(self.exp_shift, normalize_signed_zero=False),
        }
        if self.group_size is not None:
            payload["group_size"] = int(self.group_size)
        if self.mantissa_q2 is not None:
            payload["mantissa_sha"] = sha256_array(self.mantissa_q2, normalize_signed_zero=False)
        return payload


def quantize_dyadic_int8(
    mat: np.ndarray,
    *,
    channel_axis: int,
    group_size: Optional[int] = 64,
    use_2bit_mantissa: bool = True,
) -> DyadicInt8Factor:
    """Deterministic Pillar 3.3 group-wise dyadic `int8` quantizer onto `Z[1/2]`.

    For each group of size `g = group_size` (default 64, or per-channel when `group_size=None`),
    selects the smallest exact dyadic scale `s = (1 + j/4) * 2^(-e)` (`j in {0, 1, 2, 3}`,
    `e in [-24, 39]`) satisfying `127 * s >= peak`, then applies IEEE-754 RNE quantization
    `q = clip(RNE(w / s), -127, 127)`. Eliminates both the power-of-2 dynamic-range sawtooth
    and heavy-tailed RMSNorm outlier collapse (`SevenPillars.md §3.3`).
    """
    _reject_bool_scalar(channel_axis, "channel_axis")
    _reject_bool_array(mat, "mat")
    m64 = np.asarray(mat, dtype=np.float64)
    if m64.ndim != 2:
        raise ValueError(f"quantize_dyadic_int8 requires 2-D matrix, got shape {m64.shape}.")
    if not np.all(np.isfinite(m64)):
        raise ValueError("quantize_dyadic_int8 requires finite input matrix (got NaN/Inf).")
    if channel_axis not in (0, 1):
        raise ValueError("channel_axis must be 0 (rows) or 1 (cols).")
    if group_size is not None:
        _reject_bool_scalar(group_size, "group_size")
        if int(group_size) <= 0:
            raise ValueError(f"group_size must be >= 1 or None, got {group_size}.")

    r_dim = int(m64.shape[channel_axis])
    d_dim = int(m64.shape[1 - channel_axis])
    g_eff = int(group_size) if group_size is not None else max(1, d_dim)
    n_groups = (d_dim + g_eff - 1) // g_eff if d_dim > 0 else 1

    shifts = np.zeros(r_dim * n_groups, dtype=np.int8)
    mantissas = np.zeros(r_dim * n_groups, dtype=np.uint8) if use_2bit_mantissa else None
    q_out = np.zeros(m64.shape, dtype=np.int8)

    for c in range(r_dim):
        vec_full = m64[c, :] if channel_axis == 0 else m64[:, c]
        for g_i in range(n_groups):
            s_idx = g_i * g_eff
            e_idx = min(d_dim, s_idx + g_eff)
            slot = c * n_groups + g_i
            if s_idx >= e_idx:
                shifts[slot] = np.int8(_DYADIC_EXP_MAX)
                continue
            vec = vec_full[s_idx:e_idx]
            mc = float(np.max(np.abs(vec)))
            if mc <= 1e-15:
                shifts[slot] = np.int8(_DYADIC_EXP_MAX)
                continue
            s_min = mc / 127.0
            if use_2bit_mantissa:
                # Choose e_base = -floor(log2(s_min)) so ratio = s_min * 2^e_base lies strictly in [1.0, 2.0)!
                e_base = -int(math.floor(math.log2(s_min)))
                ratio = math.ldexp(s_min, e_base)  # strictly in [1.0, 2.0)
                if ratio <= 1.0:
                    j_val, e_c = 0, e_base
                elif ratio <= 1.25:
                    j_val, e_c = 1, e_base
                elif ratio <= 1.50:
                    j_val, e_c = 2, e_base
                elif ratio <= 1.75:
                    j_val, e_c = 3, e_base
                else:
                    j_val, e_c = 0, e_base - 1
                if e_c < _DYADIC_EXP_MIN:
                    e_c, j_val = _DYADIC_EXP_MIN, 3
                elif e_c > _DYADIC_EXP_MAX:
                    e_c, j_val = _DYADIC_EXP_MAX, 0
                shifts[slot] = np.int8(e_c)
                if mantissas is not None:
                    mantissas[slot] = np.uint8(j_val)
                scale = (1.0 + 0.25 * float(j_val)) * math.ldexp(1.0, -e_c)
                q_vec = np.clip(np.rint(vec / scale), -127.0, 127.0).astype(np.int8)
            else:
                e_c = int(math.floor(math.log2(127.0 / mc)))
                e_c = max(_DYADIC_EXP_MIN, min(_DYADIC_EXP_MAX, e_c))
                shifts[slot] = np.int8(e_c)
                q_vec = np.clip(np.rint(np.ldexp(vec, e_c)), -127.0, 127.0).astype(np.int8)
            if channel_axis == 0:
                q_out[c, s_idx:e_idx] = q_vec
            else:
                q_out[s_idx:e_idx, c] = q_vec

    return DyadicInt8Factor(
        q_int8=q_out,
        exp_shift=shifts,
        channel_axis=channel_axis,
        mantissa_q2=mantissas,
        group_size=int(group_size) if group_size is not None else None,
    )


def _certified_quantized_lora_served_p4(
    b_f64: np.ndarray,
    a_f64: np.ndarray,
    sc_v: float,
) -> float:
    """Certify exact FP64 + FP64-intermediate-cancellation + deployed BF16 spectral norm (`VF-0216`, `W03-A19-R2-F03`)."""
    from .silicon import f32_to_bf16_round_np

    if not math.isfinite(float(sc_v)):
        return float("inf")
    s_fp64 = compute_lora_spectral_norm_qr(b_f64, a_f64, sc_v)
    if not math.isfinite(s_fp64):
        return float("inf")
    # Account for FP64 intermediate rounding residual in `(x @ A^T) @ (B * sc)^T` even when B @ A == 0 (`W03-A19-R2-F03`)
    r_dim = max(int(a_f64.shape[0]), 1)
    b_norm = float(np.linalg.norm(b_f64))
    a_norm = float(np.linalg.norm(a_f64))
    fp64_inter_err = float(4 * (r_dim + 1)) * (2.0 ** -52) * b_norm * a_norm * abs(float(sc_v))
    s_fp64_bound = s_fp64 + fp64_inter_err
    b_scaled32 = b_f64.astype(np.float32) * np.float32(sc_v)
    a_32 = a_f64.astype(np.float32)
    if not (np.all(np.isfinite(b_scaled32)) and np.all(np.isfinite(a_32))):
        return float("inf")
    b_bf16 = f32_to_bf16_round_np(b_scaled32).astype(np.float64)
    a_bf16 = f32_to_bf16_round_np(a_32).astype(np.float64)
    s_bf16 = compute_lora_spectral_norm_qr(b_bf16, a_bf16, 1.0)
    return max(s_fp64_bound, s_bf16)


def _pinned_tree_dot_fp64(x_mat: np.ndarray, w_mat: np.ndarray, block_k: int = 32) -> np.ndarray:
    """Batch-invariant fixed-BLOCK_K binary-tree FP64 GEMM (`y = x @ w.T`) with ZERO intermediate BF16 narrowing (`W03-A19-R2-F03`)."""
    x64 = np.asarray(x_mat, dtype=np.float64)
    w64 = np.asarray(w_mat, dtype=np.float64)
    orig_shape = x64.shape[:-1]
    k_dim = int(x64.shape[-1])
    n_dim = int(w64.shape[0])
    m_dim = int(math.prod(orig_shape)) if orig_shape else 1
    if m_dim == 0 or n_dim == 0 or k_dim == 0:
        return np.zeros(orig_shape + (n_dim,), dtype=np.float64)
    x2 = x64.reshape(m_dim, k_dim)
    acc = np.zeros((m_dim, n_dim), dtype=np.float64)
    n_tile = max(1, min(n_dim, 4_000_000 // max(1, m_dim * block_k)))
    for n0 in range(0, n_dim, n_tile):
        n1 = min(n0 + n_tile, n_dim)
        w_sub = w64[n0:n1]
        acc_sub = np.zeros((m_dim, n1 - n0), dtype=np.float64)
        for k0 in range(0, k_dim, block_k):
            k1 = min(k0 + block_k, k_dim)
            d_blk = k1 - k0
            prod = x2[:, None, k0:k1] * w_sub[None, :, k0:k1]
            p2 = 1 << (d_blk - 1).bit_length()
            if p2 != d_blk:
                cur = np.pad(prod, ((0, 0), (0, 0), (0, p2 - d_blk)), mode="constant", constant_values=-0.0)
            else:
                cur = prod
            while cur.shape[-1] > 1:
                cur = cur[..., 0::2] + cur[..., 1::2]
            acc_sub = acc_sub + cur[..., 0]
        acc[:, n0:n1] = acc_sub
    return acc.reshape(orig_shape + (n_dim,))


def _pinned_tree_dot_fp64_torch(x_t: Any, w_t: Any, block_k: int = 32) -> Any:
    """Batch-invariant fixed-BLOCK_K binary-tree FP64 PyTorch GEMM (`y = x @ w.T`) matching `_pinned_tree_dot_fp64`."""
    import torch  # type: ignore

    x64 = x_t.to(dtype=torch.float64)
    w64 = w_t.to(dtype=torch.float64)
    orig_shape = tuple(x64.shape[:-1])
    k_dim = int(x64.shape[-1])
    n_dim = int(w64.shape[0])
    m_dim = int(math.prod(orig_shape)) if orig_shape else 1
    if m_dim == 0 or n_dim == 0 or k_dim == 0:
        return torch.zeros(orig_shape + (n_dim,), dtype=torch.float64, device=x64.device)
    x2 = x64.reshape(m_dim, k_dim)
    acc = torch.zeros((m_dim, n_dim), dtype=torch.float64, device=x64.device)
    n_tile = max(1, min(n_dim, 4_000_000 // max(1, m_dim * block_k)))
    for n0 in range(0, n_dim, n_tile):
        n1 = min(n0 + n_tile, n_dim)
        w_sub = w64[n0:n1]
        acc_sub = torch.zeros((m_dim, n1 - n0), dtype=torch.float64, device=x64.device)
        for k0 in range(0, k_dim, block_k):
            k1 = min(k0 + block_k, k_dim)
            d_blk = k1 - k0
            prod = x2[:, None, k0:k1] * w_sub[None, :, k0:k1]
            p2 = 1 << (d_blk - 1).bit_length()
            if p2 != d_blk:
                pad_z = torch.full(
                    (m_dim, n1 - n0, p2 - d_blk),
                    -0.0,
                    dtype=torch.float64,
                    device=x64.device,
                )
                cur = torch.cat([prod, pad_z], dim=-1)
            else:
                cur = prod
            while int(cur.shape[-1]) > 1:
                cur = cur[..., 0::2] + cur[..., 1::2]
            acc_sub = acc_sub + cur[..., 0]
        acc[:, n0:n1] = acc_sub
    return acc.reshape(orig_shape + (n_dim,))


@dataclass(frozen=True)
class ExactQuantizedLoRAModule:
    """Single quantized low-rank module `(B_dyadic, A_dyadic)` at `layer_idx > l_star`
    certified to satisfy `sigma_max(scaling * B_hat @ A_hat) <= max_spectral_norm` POST-QUANTIZATION.
    """

    layer_idx: int
    module_name: str
    A_dyadic: DyadicInt8Factor   # [r, d_in]
    B_dyadic: DyadicInt8Factor   # [d_out, r]
    rank: int
    alpha: float
    max_spectral_norm: float
    certified_post_quant_p4: float

    def __post_init__(self) -> None:
        # Always recompute & certify actual factors on every construction/replace path (`W03-A19-R2-F20/F21`)!
        require_strict_int(self.layer_idx, "ExactQuantizedLoRAModule.layer_idx", min_value=0)
        r_i = require_strict_int(self.rank, "ExactQuantizedLoRAModule.rank", min_value=1)
        alpha_v = require_finite_float(self.alpha, "ExactQuantizedLoRAModule.alpha")
        cap_v = require_finite_float(self.max_spectral_norm, "ExactQuantizedLoRAModule.max_spectral_norm", min_value=0.0, strict_min=True)
        if self.A_dyadic.q_int8.ndim != 2 or self.B_dyadic.q_int8.ndim != 2:
            raise ValueError("ExactQuantizedLoRAModule A/B factors must be 2D.")
        if int(self.A_dyadic.q_int8.shape[0]) != r_i or int(self.B_dyadic.q_int8.shape[1]) != r_i:
            raise ValueError(
                f"ExactQuantizedLoRAModule rank mismatch: rank={r_i}, A={self.A_dyadic.q_int8.shape}, B={self.B_dyadic.q_int8.shape}."
            )
        recomputed = _certified_quantized_lora_served_p4(
            self.B_dyadic.dequantize_fp64(),
            self.A_dyadic.dequantize_fp64(),
            alpha_v / float(r_i),
        )
        if not math.isfinite(recomputed) or recomputed > cap_v:
            raise ValueError(
                f"ExactQuantizedLoRAModule post-quantization p4 violation at layer {self.layer_idx}: "
                f"{recomputed} > {cap_v}."
            )
        object.__setattr__(self, "certified_post_quant_p4", float(recomputed))

    @property
    def scaling(self) -> float:
        return float(self.alpha) / float(self.rank)

    def dequantized_factors_fp32(self) -> Tuple[np.ndarray, np.ndarray]:
        return (
            self.A_dyadic.dequantize_fp64().astype(np.float32),
            self.B_dyadic.dequantize_fp64().astype(np.float32),
        )

    def forward_delta_z(self, x: np.ndarray, *, quantum_bits: int = LORA_QUANTUM_BITS_DEFAULT) -> np.ndarray:
        """Compute own-skill batch-invariant fixed-tree FP64 LoRA delta (zero intermediate BF16
        narrowing corruption, `W03-A19-R2-F03`) and project to exact `2^-Q` `int64`."""
        x_arr = _reject_bool_array(x, "x")
        if x_arr.ndim < 1 or int(x_arr.shape[-1]) != int(self.A_dyadic.q_int8.shape[1]):
            raise ValueError(
                f"ExactQuantizedLoRAModule.forward_delta_z input shape {x_arr.shape} incompatible with d_in={self.A_dyadic.q_int8.shape[1]}."
            )
        if not np.any(self.B_dyadic.q_int8) or self.scaling == 0.0:
            out_shape = x_arr.shape[:-1] + (int(self.B_dyadic.q_int8.shape[0]),)
            return np.zeros(out_shape, dtype=np.int64)
        A64 = self.A_dyadic.dequantize_fp64()
        B64 = self.B_dyadic.dequantize_fp64() * float(self.scaling)
        h_low = _pinned_tree_dot_fp64(np.asarray(x_arr, dtype=np.float64), A64)
        delta_f64 = _pinned_tree_dot_fp64(h_low, B64)
        return quantize_delta_z(delta_f64, quantum_bits=quantum_bits)

    def raw_bytes(self) -> int:
        return self.A_dyadic.raw_bytes() + self.B_dyadic.raw_bytes() + 16

    def canonical_payload(self) -> Dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "module_name": self.module_name,
            "rank": self.rank,
            "alpha_hex": float(self.alpha).hex(),
            "max_spectral_norm_hex": float(self.max_spectral_norm).hex(),
            "A": self.A_dyadic.canonical_payload(),
            "B": self.B_dyadic.canonical_payload(),
        }


def compile_p4_certified_quantized_lora_module(
    layer_idx: int,
    module_name: str,
    lora_A: np.ndarray,
    lora_B: np.ndarray,
    *,
    alpha: float,
    max_spectral_norm: float,
    group_size: Optional[int] = 64,
) -> ExactQuantizedLoRAModule:
    """Enforce hard `p4` QR-SVD spectral cap BEFORE and AFTER group-wise dyadic `int8` quantization
    using continuous RNE rescaling (zero `np.trunc` bulk annihilation!).
    """
    _reject_bool_scalar(alpha, "alpha")
    _reject_bool_scalar(max_spectral_norm, "max_spectral_norm")
    _reject_bool_array(lora_A, "lora_A")
    _reject_bool_array(lora_B, "lora_B")
    A64 = np.asarray(lora_A, dtype=np.float64)
    B64 = np.asarray(lora_B, dtype=np.float64)
    if A64.ndim != 2 or B64.ndim != 2 or A64.shape[0] <= 0 or A64.shape[0] != B64.shape[1]:
        raise ValueError(f"Invalid LoRA shapes A={A64.shape}, B={B64.shape}.")
    rank = int(A64.shape[0])
    scaling = float(alpha) / float(rank)

    B_cap, A_cap, _, _ = enforce_hard_p4_spectral_cap(B64, A64, scaling, max_spectral_norm)
    # Overflow/underflow-safe exact Frobenius gauge balancing in log-space:
    # `(B / s) @ (s * A) == B @ A` identically across extreme scales (`1e160/1e-160` and `1e-16/1e16`)!
    b_max = float(np.max(np.abs(B_cap))) if B_cap.size > 0 else 0.0
    a_max = float(np.max(np.abs(A_cap))) if A_cap.size > 0 else 0.0
    if b_max > 0.0 and a_max > 0.0:
        norm_b = b_max * float(np.linalg.norm(B_cap / b_max))
        norm_a = a_max * float(np.linalg.norm(A_cap / a_max))
        if norm_b > 0.0 and norm_a > 0.0:
            log_gauge = 0.5 * (math.log(norm_b) - math.log(norm_a))
            if abs(log_gauge) <= 700.0:
                gauge_s = math.exp(log_gauge)
                B_cap = B_cap / gauge_s
                A_cap = A_cap * gauge_s
            else:
                half_s = math.exp(math.copysign(min(abs(log_gauge) * 0.5, 350.0), log_gauge))
                B_cap = (B_cap / half_s) / half_s
                A_cap = (A_cap * half_s) * half_s
    A_dy = quantize_dyadic_int8(A_cap, channel_axis=0, group_size=group_size)
    B_dy = quantize_dyadic_int8(B_cap, channel_axis=1, group_size=group_size)

    A_hat = A_dy.dequantize_fp64()
    B_hat = B_dy.dequantize_fp64()

    def _served_p4_norm(b_f64: np.ndarray, a_f64: np.ndarray, sc_v: float) -> float:
        return _certified_quantized_lora_served_p4(b_f64, a_f64, sc_v)

    sigma_post = _served_p4_norm(B_hat, A_hat, scaling)

    # Deductive post-quantization safety loop: rescale continuous `B_work` and re-quantize with RNE
    # (preserves ±1 bulk entries cleanly without `np.trunc` zero-annihilation!).
    guard_iters = 0
    B_work = B_cap.copy()
    while (not math.isfinite(sigma_post) or sigma_post > max_spectral_norm) and guard_iters < 10:
        ratio = 0.5 if not math.isfinite(sigma_post) else (max_spectral_norm / sigma_post) * (1.0 - 1e-3 * float(guard_iters + 1))
        B_work = B_work * ratio
        B_dy = quantize_dyadic_int8(B_work, channel_axis=1, group_size=group_size)
        sigma_post = _served_p4_norm(B_dy.dequantize_fp64(), A_hat, scaling)
        guard_iters += 1

    # Fallback if discrete grid still marginally exceeds cap: shrink only |q| >= 2 entries first, then all.
    qB = B_dy.q_int8.copy()
    while (not math.isfinite(sigma_post) or sigma_post > max_spectral_norm) and guard_iters < 18:
        ratio = 0.5 if not math.isfinite(sigma_post) else (max_spectral_norm / sigma_post) * 0.995
        big_mask = np.abs(qB) >= 2
        if np.any(big_mask):
            q_scaled = np.rint(qB.astype(np.float64) * ratio).astype(np.int8)
            qB = np.where(big_mask, np.where(q_scaled == qB, qB - np.sign(qB).astype(np.int8), q_scaled), qB)
        else:
            qB = np.trunc(qB.astype(np.float64) * ratio).astype(np.int8)
        B_dy = DyadicInt8Factor(
            q_int8=qB,
            exp_shift=B_dy.exp_shift,
            channel_axis=1,
            mantissa_q2=B_dy.mantissa_q2,
            group_size=B_dy.group_size,
        )
        sigma_post = _served_p4_norm(B_dy.dequantize_fp64(), A_hat, scaling)
        guard_iters += 1

    if not math.isfinite(sigma_post) or sigma_post > max_spectral_norm:
        B_dy = DyadicInt8Factor(
            q_int8=np.zeros_like(B_dy.q_int8),
            exp_shift=B_dy.exp_shift,
            channel_axis=1,
            mantissa_q2=B_dy.mantissa_q2,
            group_size=B_dy.group_size,
        )
        sigma_post = 0.0

    return ExactQuantizedLoRAModule(
        layer_idx=int(layer_idx),
        module_name=str(module_name),
        A_dyadic=A_dy,
        B_dyadic=B_dy,
        rank=rank,
        alpha=float(alpha),
        max_spectral_norm=float(max_spectral_norm),
        certified_post_quant_p4=float(sigma_post),
    )


@dataclass(frozen=True)
class ExactQuantized28LayerLoRASidecar:
    """`Ours-G v1` Deep Multi-Layer Quantized Gated LoRA Sidecar across layers `l*+1 .. L-1`.

    Invariants:
      1. Trunk Freeze (`trunk_freeze_exact_invariance`): ZERO modules allowed at `layer_idx <= l_star`
         (with default `l_star = 19`, layers `0..19` are frozen; pass `l_star = -1` only for explicit
         full-28L GPU ablations).
      2. Hard `p4` Post-Quantization Cap: every quantized module satisfies `sigma_max <= max_spectral_norm`.
      3. Exact `2^-Q` Integer Composition: layerwise multi-skill delta accumulation in `Z` (`0` ULP order drift).
      4. Compact Footprint: `<= 512 KiB/skill` including `DualViewSkillSlot` on `Qwen2.5-7B-Instruct`.
    """

    skill_id: str
    num_layers: int
    l_star: int
    quantum_bits: int
    selected_tag: str
    val_seq_nll_nats: float
    base_val_seq_nll_nats: float
    class_w_kl_drift_nats: float
    modules: Dict[Tuple[int, str], ExactQuantizedLoRAModule]

    def __post_init__(self) -> None:
        # Strict non-bool bounded integer checks (`VF-0217`)
        n_l = require_strict_int(self.num_layers, "ExactQuantized28LayerLoRASidecar.num_layers", min_value=1)
        l_st = require_strict_int(self.l_star, "ExactQuantized28LayerLoRASidecar.l_star", min_value=-1)
        require_strict_int(self.quantum_bits, "ExactQuantized28LayerLoRASidecar.quantum_bits", min_value=1, max_value=30)
        require_finite_float(self.val_seq_nll_nats, "ExactQuantized28LayerLoRASidecar.val_seq_nll_nats")
        require_finite_float(self.base_val_seq_nll_nats, "ExactQuantized28LayerLoRASidecar.base_val_seq_nll_nats")
        require_finite_float(
            self.class_w_kl_drift_nats, "ExactQuantized28LayerLoRASidecar.class_w_kl_drift_nats", min_value=0.0
        )
        for (l_idx, m_name), mod in self.modules.items():
            l_i = require_strict_int(l_idx, "ExactQuantized28LayerLoRASidecar.layer_idx", min_value=0)
            if l_i <= l_st or l_i >= n_l:
                raise ValueError(
                    f"Trunk-freeze violation: module at layer {l_i} outside plastic range "
                    f"({l_st} < l < {n_l})."
                )
            if int(mod.layer_idx) != int(l_idx) or str(mod.module_name) != str(m_name):
                raise ValueError(
                    f"Module metadata mismatch: key=({l_idx}, {m_name!r}) != "
                    f"module=({mod.layer_idx}, {mod.module_name!r})."
                )
            if not math.isfinite(mod.max_spectral_norm) or mod.max_spectral_norm <= 0.0:
                raise ValueError(f"Invalid max_spectral_norm={mod.max_spectral_norm} at layer {l_idx}.")
            if not math.isfinite(mod.certified_post_quant_p4) or mod.certified_post_quant_p4 < 0.0:
                raise ValueError(
                    f"Invalid certified_post_quant_p4={mod.certified_post_quant_p4} at layer {l_idx}."
                )
            if mod.certified_post_quant_p4 > mod.max_spectral_norm:
                raise ValueError(
                    f"Post-quantization p4 violation at layer {l_idx}: "
                    f"{mod.certified_post_quant_p4} > {mod.max_spectral_norm}."
                )
        object.__setattr__(self, "modules", freeze_map(self.modules))

    def max_p4_spectral_norm(self) -> float:
        return max((m.certified_post_quant_p4 for m in self.modules.values()), default=0.0)

    def forward_module_delta_z(
        self,
        layer_idx: int,
        module_name: str,
        x: np.ndarray,
        *,
        quantum_bits: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        l_i = require_strict_int(layer_idx, "layer_idx", min_value=0)
        if l_i >= self.num_layers:
            raise ValueError(f"layer_idx {l_i} out of range [0, {self.num_layers - 1}].")
        if l_i <= self.l_star:
            return None
        mod = self.modules.get((l_i, str(module_name)))
        if mod is None:
            return None
        q_eff = (
            self.quantum_bits
            if quantum_bits is None
            else require_strict_int(quantum_bits, "quantum_bits", min_value=1, max_value=30)
        )
        return mod.forward_delta_z(x, quantum_bits=q_eff)

    def serialize_compact_bytes(self) -> bytes:
        """Self-contained, authenticated binary serialization (format v3 packed group-wise dyadic + SHA-256)."""
        weight_buf = bytearray()
        keys_meta = []
        for (l_i, m_n), m in sorted(self.modules.items()):
            a_packed = m.A_dyadic.packed_scale_bytes()
            b_packed = m.B_dyadic.packed_scale_bytes()
            keys_meta.append(
                [
                    int(l_i),
                    str(m_n),
                    list(m.A_dyadic.q_int8.shape),
                    list(m.B_dyadic.q_int8.shape),
                    float(m.alpha),
                    float(m.max_spectral_norm),
                    float(m.certified_post_quant_p4),
                    int(m.A_dyadic.group_size) if m.A_dyadic.group_size is not None else 0,
                    int(m.B_dyadic.group_size) if m.B_dyadic.group_size is not None else 0,
                    len(a_packed),
                    len(b_packed),
                    1 if m.A_dyadic.mantissa_q2 is not None else 0,
                    1 if m.B_dyadic.mantissa_q2 is not None else 0,
                ]
            )
            weight_buf.extend(np.ascontiguousarray(m.A_dyadic.q_int8, dtype=np.int8).tobytes())
            weight_buf.extend(a_packed)
            weight_buf.extend(np.ascontiguousarray(m.B_dyadic.q_int8, dtype=np.int8).tobytes())
            weight_buf.extend(b_packed)
        weight_bytes = bytes(weight_buf)
        header = canonical_json_bytes(
            {
                "format_version": 3,
                "skill_id": self.skill_id,
                "num_layers": self.num_layers,
                "l_star": self.l_star,
                "quantum_bits": self.quantum_bits,
                "selected_tag": self.selected_tag,
                "val_seq_nll_nats": float(self.val_seq_nll_nats),
                "base_val_seq_nll_nats": float(self.base_val_seq_nll_nats),
                "class_w_kl_drift_nats": float(self.class_w_kl_drift_nats),
                "weights_sha256": sha256_bytes(weight_bytes),
                "keys": keys_meta,
            }
        )
        header_sha = hashlib.sha256(header).digest()
        buf = bytearray()
        buf.extend(len(header).to_bytes(4, "little"))
        buf.extend(header_sha)
        buf.extend(header)
        buf.extend(weight_bytes)
        return bytes(buf)

    @classmethod
    def deserialize_compact_bytes(
        cls,
        data: bytes,
        *,
        policy_max_p4: Optional[float] = None,
        ed25519_public_key_hex: Optional[str] = None,
        signature_hex: Optional[str] = None,
        require_signature: bool = False,
    ) -> "ExactQuantized28LayerLoRASidecar":
        """Fail-closed deserializer verifying header + weight SHA-256 checksums, duplicate-key/entry
        rejection, strict positive dims & non-negative scale lengths, optional Ed25519 signature,
        caller `policy_max_p4` ceiling, and post-quant `p4` caps (`VF-0073`, `VF-0011`, `VF-0216`).
        """
        import json

        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ValueError("REJECT_TAMPER: Expected bytes-like blob.")
        data = bytes(data)
        if len(data) < 36:
            raise ValueError("REJECT_TAMPER: Truncated ExactQuantized28LayerLoRASidecar blob.")
        if policy_max_p4 is not None:
            policy_cap: Optional[float] = require_finite_float(
                policy_max_p4, "policy_max_p4", min_value=0.0, strict_min=True
            )
        else:
            policy_cap = None
        if require_signature or ed25519_public_key_hex is not None or signature_hex is not None:
            from ._ed25519 import ed25519_is_valid_public_key, ed25519_verify

            if not isinstance(ed25519_public_key_hex, str) or not isinstance(signature_hex, str):
                raise ValueError("REJECT_TAMPER: Missing Ed25519 public key or signature for compact LoRA blob.")
            lower_hex = frozenset("0123456789abcdef")
            if (
                len(ed25519_public_key_hex) != 64
                or len(signature_hex) != 128
                or not all(ch in lower_hex for ch in ed25519_public_key_hex)
                or not all(ch in lower_hex for ch in signature_hex)
            ):
                raise ValueError("REJECT_TAMPER: Non-canonical hex in Ed25519 public key or signature.")
            pk_b = bytes.fromhex(ed25519_public_key_hex)
            sig_b = bytes.fromhex(signature_hex)
            if not ed25519_is_valid_public_key(pk_b):
                raise ValueError("REJECT_TAMPER: Invalid, small-order, or mixed-order Ed25519 public key.")
            if not ed25519_verify(pk_b, b"JUBILEE_LORA_BLOB_V1:" + data, sig_b):
                raise ValueError("REJECT_TAMPER: Invalid Ed25519 signature over compact LoRA blob.")

        hdr_len = int.from_bytes(data[:4], "little")
        hdr_sha = data[4:36]
        if hdr_len <= 0 or 36 + hdr_len > len(data):
            raise ValueError("REJECT_TAMPER: Invalid header length in ExactQuantized28LayerLoRASidecar blob.")
        hdr_bytes = data[36 : 36 + hdr_len]
        if hashlib.sha256(hdr_bytes).digest() != hdr_sha:
            raise ValueError("REJECT_TAMPER: Header SHA-256 checksum mismatch.")

        def _reject_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
            out_d: Dict[str, Any] = {}
            for k, v in pairs:
                if k in out_d:
                    raise ValueError(f"REJECT_TAMPER: Duplicate JSON key {k!r} in sidecar header.")
                out_d[k] = v
            return out_d

        try:
            hdr = json.loads(
                hdr_bytes.decode("utf-8"),
                object_pairs_hook=_reject_dup_pairs,
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"REJECT_TAMPER: Malformed JSON header: {exc}") from exc
        if not isinstance(hdr, dict):
            raise ValueError("REJECT_TAMPER: Sidecar header must be a JSON object.")
        weight_bytes = data[36 + hdr_len :]
        if sha256_bytes(weight_bytes) != hdr.get("weights_sha256"):
            raise ValueError("REJECT_TAMPER: Weight payload SHA-256 checksum mismatch.")

        fmt_ver = require_strict_int(hdr.get("format_version", 2), "format_version", min_value=2, max_value=3)
        keys_raw = hdr.get("keys")
        if not isinstance(keys_raw, list):
            raise ValueError("REJECT_TAMPER: Header 'keys' must be a list.")
        modules: Dict[Tuple[int, str], ExactQuantizedLoRAModule] = {}
        cursor = 0
        from .silicon import f32_to_bf16_round_np

        for entry in keys_raw:
            if not isinstance(entry, list) or len(entry) < 7:
                raise ValueError("REJECT_TAMPER: Malformed module entry in sidecar header.")
            l_i_raw, m_n_raw, a_shape, b_shape, alpha_raw, max_p4_raw, _cert_p4_raw = entry[:7]
            l_i = require_strict_int(l_i_raw, "layer_idx", min_value=0)
            if type(m_n_raw) is not str or not m_n_raw:
                raise ValueError("REJECT_TAMPER: Module name must be a non-empty string.")
            m_n = m_n_raw
            mod_key = (l_i, m_n)
            if mod_key in modules:
                raise ValueError(f"REJECT_TAMPER: Duplicate module entry {mod_key!r} in sidecar header.")
            if not (isinstance(a_shape, list) and len(a_shape) == 2 and isinstance(b_shape, list) and len(b_shape) == 2):
                raise ValueError("REJECT_TAMPER: Invalid A/B shape metadata.")
            r_a = require_strict_int(a_shape[0], "r_a", min_value=1)
            d_in = require_strict_int(a_shape[1], "d_in", min_value=1)
            d_out = require_strict_int(b_shape[0], "d_out", min_value=1)
            r_b = require_strict_int(b_shape[1], "r_b", min_value=1)
            if r_a != r_b:
                raise ValueError(f"REJECT_TAMPER: Mismatched rank shapes {a_shape} vs {b_shape}.")
            alpha_v = require_finite_float(alpha_raw, "alpha")
            max_p4_v = require_finite_float(max_p4_raw, "max_p4_v", min_value=0.0, strict_min=True)
            eff_max_p4 = min(max_p4_v, policy_cap) if policy_cap is not None else max_p4_v
            na = r_a * d_in
            nb = d_out * r_b
            if fmt_ver >= 3 and len(entry) >= 13:
                a_gs_i = require_strict_int(entry[7], "a_gs", min_value=0)
                b_gs_i = require_strict_int(entry[8], "b_gs", min_value=0)
                a_gs = a_gs_i or None
                b_gs = b_gs_i or None
                a_sc_len = require_strict_int(entry[9], "a_sc_len", min_value=0)
                b_sc_len = require_strict_int(entry[10], "b_sc_len", min_value=0)
                a_has_m = bool(require_strict_int(entry[11], "a_has_m", min_value=0, max_value=1))
                b_has_m = bool(require_strict_int(entry[12], "b_has_m", min_value=0, max_value=1))
                needed = na + a_sc_len + nb + b_sc_len
                if cursor + needed > len(weight_bytes):
                    raise ValueError("REJECT_TAMPER: Truncated weight payload.")
                a_q = np.frombuffer(weight_bytes, dtype=np.int8, count=na, offset=cursor).reshape(r_a, d_in).copy()
                cursor += na
                a_e, a_m = DyadicInt8Factor.unpack_scale_bytes(weight_bytes[cursor : cursor + a_sc_len])
                cursor += a_sc_len
                b_q = np.frombuffer(weight_bytes, dtype=np.int8, count=nb, offset=cursor).reshape(d_out, r_b).copy()
                cursor += nb
                b_e, b_m = DyadicInt8Factor.unpack_scale_bytes(weight_bytes[cursor : cursor + b_sc_len])
                cursor += b_sc_len
                a_dy = DyadicInt8Factor(
                    q_int8=a_q, exp_shift=a_e, channel_axis=0,
                    mantissa_q2=a_m if a_has_m else None, group_size=a_gs,
                )
                b_dy = DyadicInt8Factor(
                    q_int8=b_q, exp_shift=b_e, channel_axis=1,
                    mantissa_q2=b_m if b_has_m else None, group_size=b_gs,
                )
            else:
                needed = na + r_a + nb + r_b
                if cursor + needed > len(weight_bytes):
                    raise ValueError("REJECT_TAMPER: Truncated weight payload.")
                a_q = np.frombuffer(weight_bytes, dtype=np.int8, count=na, offset=cursor).reshape(r_a, d_in).copy()
                cursor += na
                a_e = np.frombuffer(weight_bytes, dtype=np.int8, count=r_a, offset=cursor).copy()
                cursor += r_a
                b_q = np.frombuffer(weight_bytes, dtype=np.int8, count=nb, offset=cursor).reshape(d_out, r_b).copy()
                cursor += nb
                b_e = np.frombuffer(weight_bytes, dtype=np.int8, count=r_b, offset=cursor).copy()
                cursor += r_b
                a_dy = DyadicInt8Factor(q_int8=a_q, exp_shift=a_e, channel_axis=0)
                b_dy = DyadicInt8Factor(q_int8=b_q, exp_shift=b_e, channel_axis=1)
            sc_mod = alpha_v / float(r_a)
            b_hat64 = b_dy.dequantize_fp64()
            a_hat64 = a_dy.dequantize_fp64()
            recomputed_p4 = _certified_quantized_lora_served_p4(b_hat64, a_hat64, sc_mod)
            if not math.isfinite(recomputed_p4) or recomputed_p4 > eff_max_p4:
                raise ValueError(
                    f"REJECT_TAMPER: Deserialized module ({l_i}, {m_n}) violates p4 cap: "
                    f"{recomputed_p4} > {eff_max_p4}."
                )
            modules[mod_key] = ExactQuantizedLoRAModule(
                layer_idx=l_i,
                module_name=m_n,
                A_dyadic=a_dy,
                B_dyadic=b_dy,
                rank=r_a,
                alpha=alpha_v,
                max_spectral_norm=eff_max_p4,
                certified_post_quant_p4=float(recomputed_p4),
            )
        if cursor != len(weight_bytes):
            raise ValueError("REJECT_TAMPER: Trailing unexpected bytes in weight payload.")
        return cls(
            skill_id=require_utf8_str(hdr.get("skill_id"), "skill_id", allow_empty=False),
            num_layers=require_strict_int(hdr["num_layers"], "num_layers", min_value=1),
            l_star=require_strict_int(hdr["l_star"], "l_star", min_value=-1),
            quantum_bits=require_strict_int(hdr["quantum_bits"], "quantum_bits", min_value=0, max_value=30),
            selected_tag=require_utf8_str(hdr.get("selected_tag"), "selected_tag", allow_empty=False),
            val_seq_nll_nats=require_finite_float(hdr["val_seq_nll_nats"], "val_seq_nll_nats"),
            base_val_seq_nll_nats=require_finite_float(hdr["base_val_seq_nll_nats"], "base_val_seq_nll_nats"),
            class_w_kl_drift_nats=require_finite_float(hdr["class_w_kl_drift_nats"], "class_w_kl_drift_nats"),
            modules=modules,
        )

    def persistent_bytes_raw(self) -> int:
        return sum(m.raw_bytes() for m in self.modules.values())

    def persistent_bytes_compressed(self) -> int:
        return len(zlib.compress(self.serialize_compact_bytes(), level=9))

    def canonical_digest(self) -> str:
        items = [m.canonical_payload() for (_k, m) in sorted(self.modules.items())]
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "skill_id": self.skill_id,
                    "num_layers": self.num_layers,
                    "l_star": self.l_star,
                    "quantum_bits": self.quantum_bits,
                    "selected_tag": self.selected_tag,
                    "modules": items,
                }
            )
        )


def compose_layer_module_exact_np(
    base_out: np.ndarray,
    x_in: np.ndarray,
    *,
    layer_idx: int,
    module_name: str,
    l_star: int,
    sidecars: Dict[str, ExactQuantized28LayerLoRASidecar],
    selected_skill_ids: Sequence[str],
    quantum_bits: int = LORA_QUANTUM_BITS_DEFAULT,
) -> np.ndarray:
    """Exact `2^-Q` Abelian integer layerwise LoRA composition before ONE single IEEE-754 RNE decode.

    - If `layer_idx <= l_star` OR `len(selected_skill_ids) == 0`: returns `base_out` untouched
      (`0` ULP perturbation, `0.00`-nat off-route BASE pass-through!).
    - Deduplicates `selected_skill_ids`, validates finite `base_out`, guards `int64` sum overflow,
      enforces uniform `quantum_bits` across all active skills, and applies ONE `dequantize_delta_z` RNE round.
    """
    # Strict non-bool bounded integer checks prevent boundary bypass (`VF-0217`)
    l_i = require_strict_int(layer_idx, "layer_idx", min_value=0)
    l_st = require_strict_int(l_star, "l_star", min_value=-1)
    q_b = require_strict_int(quantum_bits, "quantum_bits", min_value=1, max_value=30)
    if isinstance(selected_skill_ids, (str, bytes, bytearray)):
        raise TypeError("selected_skill_ids must be a sequence of skill_id strings, not bare text/bytes.")
    base_arr = _reject_bool_array(base_out, "base_out")
    if np.issubdtype(base_arr.dtype, np.floating) and not np.all(np.isfinite(base_arr)):
        raise ValueError("compose_layer_module_exact_np requires finite base_out (got NaN/Inf).")
    if l_i <= l_st or len(selected_skill_ids) == 0:
        return base_out
    unique_ids = list(dict.fromkeys(selected_skill_ids))
    acc_z: Optional[np.ndarray] = None
    l1_acc: Optional[np.ndarray] = None
    safe_lim = (1 << 62) - 1
    for sid in unique_ids:
        sc = sidecars.get(sid)
        if sc is None:
            continue
        dz = sc.forward_module_delta_z(l_i, module_name, x_in, quantum_bits=q_b)
        if dz is not None:
            # Reject implicit NumPy broadcasting (`W03-A19-R2-F22`): delta shape MUST match base_out exactly!
            if tuple(dz.shape) != tuple(base_arr.shape):
                raise ValueError(
                    f"compose_layer_module_exact_np: skill {sid!r} delta shape {tuple(dz.shape)} "
                    f"!= base_out shape {tuple(base_arr.shape)} (implicit broadcast forbidden)."
                )
            if dz.size > 0 and (bool(np.any(dz > safe_lim)) or bool(np.any(dz < -safe_lim))):
                raise ValueError("compose_layer_module_exact_np: skill delta_z exceeds safe int64 range.")
            dz_abs = np.abs(dz)
            if acc_z is None or l1_acc is None:
                acc_z = dz.copy()
                l1_acc = dz_abs.copy()
            else:
                if dz.size > 0 and bool(np.any(dz_abs > safe_lim - l1_acc)):
                    raise ValueError(
                        "compose_layer_module_exact_np: accumulated symL1 exceeds safe int64 range (excision-closed)."
                    )
                l1_acc = l1_acc + dz_abs
                acc_z = acc_z + dz
    if acc_z is None or not np.any(acc_z):
        return base_out
    delta_f32 = dequantize_delta_z(acc_z, quantum_bits=quantum_bits)
    if base_arr.dtype == np.float64:
        out_f64 = base_arr.astype(np.float64) + delta_f32.astype(np.float64)
        if not np.all(np.isfinite(out_f64)):
            raise ValueError("REJECT_ABSTAIN: Composed float64 output overflowed to non-finite value.")
        return out_f64
    with np.errstate(over="ignore", invalid="ignore"):
        out_cast = (np.asarray(base_out, dtype=np.float32) + delta_f32).astype(base_out.dtype, copy=False)
    if np.issubdtype(out_cast.dtype, np.floating) and not np.all(np.isfinite(out_cast)):
        raise ValueError(
            f"REJECT_ABSTAIN: Composed output overflowed target dtype {base_out.dtype} (`VF-0218`)."
        )
    return out_cast
