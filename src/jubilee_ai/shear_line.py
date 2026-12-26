"""Jubilee AI v4.0 — Unified Shear-Line Core Gem, Pre-Layer Orthogonal Robes,
Novikov CTC Bootstrap & ETH Alexandrov Causal Diamond CR-MTS Engine.

Pure NumPy + standard library (zero external ML dependencies, zero `assert` statements).
Directly mirrors the formally verified Lean 4.36.0 theorems in:
  - `lean/ShearLineTheorem.lean`
  - `lean/OrthogonalRobeUnaliasing.lean`
  - `lean/NovikovBootstrapCTC.lean`
  - `lean/ManyTimelinesExactSolver.lean`
  - `lean/ETHCausalDiamondSynthesis.lean`
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._guards import (
    _scan_python_seq_for_forbidden,
    require_finite_array,
    require_finite_float,
    require_strict_int,
    require_utf8_str,
)


def _require_strict_int64_array(arr: object, name: str) -> np.ndarray:
    """Validate strict integer array fitting in signed int64 (rejects bool, float, NaN, uint64 > INT64_MAX)."""
    if not isinstance(arr, np.ndarray):
        _scan_python_seq_for_forbidden(arr, name, allow_bool=False, seen=set())
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u"):
        raise ValueError(f"{name} requires strict integer array (bool/float forbidden), got dtype={raw.dtype}.")
    return np.ascontiguousarray(require_finite_array(raw, name, dtype=np.int64))


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _canonical_f64_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype=np.float64).copy()
    a[a == 0.0] = 0.0
    h = hashlib.sha256()
    h.update(str(a.shape).encode("utf-8"))
    h.update(b"\x00")
    h.update(a.tobytes())
    return h.hexdigest()


# ============================================================================
# 1. Shear-Line Skew-Adjoint Equilibrium & Cayley Key-Turn (`ShearLineTheorem`)
# ============================================================================


@dataclass(frozen=True)
class ShearLineSolution:
    """Self-verified primal-dual equilibrium `(z*, p*)` of `M_S = D_S + J_S`."""

    z: np.ndarray
    p: np.ndarray
    residual_norm: float
    error_upper_bound: float
    paradox_gap: float
    steps: int
    converged: bool
    digest: str


def build_shear_operator(
    A: np.ndarray,
    d_z: float = 1.0,
    gamma: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build `M = D + J` with `D = diag(d_z I, gamma I) >= mu I` and `J^T = -J`."""
    A_arr = require_finite_array(A, "A", dtype=np.float64)
    _require(A_arr.ndim == 2, "A must be 2D (m, d)")
    require_finite_float(d_z, "d_z")
    require_finite_float(gamma, "gamma")
    _require(d_z > 0.0 and gamma > 0.0, "d_z and gamma must be strictly positive")
    m, d = A_arr.shape
    D = np.zeros((d + m, d + m), dtype=np.float64)
    D[:d, :d] = d_z * np.eye(d, dtype=np.float64)
    D[d:, d:] = gamma * np.eye(m, dtype=np.float64)
    J = np.zeros((d + m, d + m), dtype=np.float64)
    J[:d, d:] = A_arr.T
    J[d:, :d] = -A_arr
    M = D + J
    mu = float(min(d_z, gamma))
    return M, D, J, mu


def solve_shear_line_proximal(
    A: np.ndarray,
    f_fwd: np.ndarray,
    b_bolt: np.ndarray,
    *,
    d_z: float = 1.0,
    gamma: float = 1.0,
    tau: float = 1.0,
    max_steps: int = 200,
    tol: float = 1e-12,
) -> ShearLineSolution:
    """Solve `M_S v* = r` via the unconditionally contracting proximal resolvent `(I + tau M_S)^-1`.

    Certifies BOTH:
      - `mu * ||v - v*||_2 <= ||M_S v - r||_2` (`shear_residual_upper_error_certificate`)
      - `tau * mu * ||v_{t+1} - v*||_2 <= ||v_t - v_{t+1}||_2` (`paradox_gap_bounds_true_error`)
    """
    A_arr = require_finite_array(A, "A", dtype=np.float64)
    M, _D, _J, mu = build_shear_operator(A_arr, d_z=d_z, gamma=gamma)
    m, d = A_arr.shape
    f_arr = require_finite_array(f_fwd, "f_fwd", dtype=np.float64).reshape(-1)
    b_arr = require_finite_array(b_bolt, "b_bolt", dtype=np.float64).reshape(-1)
    _require(f_arr.size == d and b_arr.size == m, "f_fwd / b_bolt shape mismatch with A")
    require_finite_float(tau, "tau")
    require_finite_float(tol, "tol")
    require_strict_int(max_steps, "max_steps")
    _require(tau > 0.0 and tol >= 0.0 and max_steps >= 1, "invalid solver parameters")

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rhs = np.concatenate([d_z * f_arr, -b_arr])
        lhs_op = np.eye(d + m, dtype=np.float64) + tau * M
    _require(bool(np.all(np.isfinite(rhs))), "shear-line RHS overflowed or became non-finite")
    _require(bool(np.all(np.isfinite(lhs_op))), "shear-line proximal operator (I + tau M) overflowed or became non-finite")

    n_dim = d + m
    u_round = 2.0 ** -53
    gamma_res = ((n_dim + 2) * u_round) / max(1e-15, 1.0 - (n_dim + 2) * u_round)
    gamma_lin = ((n_dim + 4) * u_round) / max(1e-15, 1.0 - (n_dim + 4) * u_round)
    abs_M = np.abs(M)
    abs_rhs = np.abs(rhs)
    abs_rhs_norm = float(np.linalg.norm(abs_rhs))
    rhs_err_norm = u_round * float(np.linalg.norm(rhs[:d]))
    _require(math.isfinite(abs_rhs_norm) and math.isfinite(rhs_err_norm), "shear-line RHS norm overflowed")

    v = np.zeros(n_dim, dtype=np.float64)
    paradox_gap = float("inf")
    paradox_gap_upper = float("inf")
    res_upper = float("inf")
    err_bound = float("inf")
    steps = 0
    for step in range(1, max_steps + 1):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            rhs_step = v + tau * rhs
        _require(bool(np.all(np.isfinite(rhs_step))), "shear-line proximal step RHS overflowed")
        try:
            v_next = np.linalg.solve(lhs_op, rhs_step)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"shear-line proximal solve failed: {exc}") from exc
        _require(bool(np.all(np.isfinite(v_next))), "shear-line proximal iterate overflowed or became non-finite")

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            gap_vec = v_next - v
            paradox_gap = float(np.linalg.norm(gap_vec))
            v_norm = float(np.linalg.norm(v))
            v_next_norm = float(np.linalg.norm(v_next))
            paradox_gap_upper = paradox_gap + u_round * (v_next_norm + v_norm)

            abs_v_next = np.abs(v_next)
            mv_abs = abs_M @ abs_v_next
            mv_abs_norm = float(np.linalg.norm(mv_abs))

            res_vec = M @ v_next - rhs
            res_fl = float(np.linalg.norm(res_vec))
            res_upper = res_fl + gamma_res * (mv_abs_norm + abs_rhs_norm) + rhs_err_norm

            e_lin_vec = lhs_op @ v_next - rhs_step
            e_lin_fl = float(np.linalg.norm(e_lin_vec))
            lhs_abs_v_norm = float(np.linalg.norm(abs_v_next + tau * mv_abs))
            e_lin_upper = (
                e_lin_fl
                + gamma_lin * (lhs_abs_v_norm + v_norm + tau * abs_rhs_norm)
                + tau * rhs_err_norm
            )

        _require(
            bool(np.all(np.isfinite(res_vec)))
            and math.isfinite(res_upper)
            and math.isfinite(paradox_gap_upper),
            "shear-line residual or gap certificate overflowed",
        )
        v = v_next
        err_from_res = res_upper / mu
        err_from_gap = (
            (paradox_gap_upper + e_lin_upper) / (tau * mu)
            if math.isfinite(e_lin_upper)
            else float("inf")
        )
        err_bound = min(err_from_res, err_from_gap)
        _require(math.isfinite(err_bound), "shear-line error certificate overflowed")
        steps = step
        if res_upper <= tol and paradox_gap_upper <= tol:
            break

    z_out = v[:d].copy()
    p_out = v[d:].copy()
    return ShearLineSolution(
        z=z_out,
        p=p_out,
        residual_norm=float(res_upper),
        error_upper_bound=float(err_bound),
        paradox_gap=float(paradox_gap),
        steps=steps,
        converged=bool(res_upper <= tol and paradox_gap_upper <= tol),
        digest=_canonical_f64_sha256(v),
    )


def cayley_key_turn(v: np.ndarray, J: np.ndarray, alpha: float) -> np.ndarray:
    """Exact orthogonal Cayley key-turn `(I + alpha J)^-1 (I - alpha J) v` (`cayley_turn_isometry`)."""
    v_arr = require_finite_array(v, "v", dtype=np.float64).reshape(-1)
    J_arr = require_finite_array(J, "J", dtype=np.float64)
    alpha_f = require_finite_float(alpha, "alpha")
    _require(J_arr.ndim == 2 and J_arr.shape[0] == J_arr.shape[1] == v_arr.size, "J shape mismatch")
    if v_arr.size == 0:
        return v_arr.copy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sym_err = float(np.max(np.abs(J_arr + J_arr.T)))
    _require(math.isfinite(sym_err) and max(abs(alpha_f), 1.0) * sym_err <= 1e-12, "J must be skew-symmetric")
    if alpha_f == 0.0:
        return v_arr.copy()
    j_max = float(np.max(np.abs(J_arr)))
    v_max = float(np.max(np.abs(v_arr)))
    if j_max == 0.0 or v_max == 0.0:
        return v_arr.copy()

    # Exact orthogonal spectral Cayley transform via Hermitian eigh(i * J_s) (`W5-02-S08-F02`):
    # J = 2^ej * J_s = -i Q diag(2^ej * lam_s) Q^H => eigenvalues of (I+aJ)^-1(I-aJ) are (1 + i a_k)/(1 - i a_k).
    _, ej = math.frexp(j_max)
    J_s = np.ldexp(J_arr, -ej)
    J_s = 0.5 * (J_s - J_s.T)
    try:
        lam_s, Q = np.linalg.eigh(1j * J_s)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"cayley_key_turn eigendecomposition failed: {exc}") from exc

    ma, ea = math.frexp(alpha_f)
    factors = np.empty(v_arr.size, dtype=np.complex128)
    for idx_k, lk in enumerate(lam_s.tolist()):
        if lk == 0.0:
            factors[idx_k] = 1.0 + 0.0j
            continue
        ml, el = math.frexp(float(lk))
        e_tot = ea + ej + el
        m_tot = ma * ml
        if e_tot > 60:
            imag_part = math.ldexp(2.0 / m_tot, -e_tot) if e_tot <= 1075 else 0.0
            factors[idx_k] = complex(-1.0, imag_part)
        elif e_tot < -60:
            imag_part = math.ldexp(2.0 * m_tot, e_tot) if e_tot >= -1075 else 0.0
            factors[idx_k] = complex(1.0, imag_part)
        else:
            ak = math.ldexp(m_tot, e_tot)
            ak_sq = ak * ak
            denom = 1.0 + ak_sq
            factors[idx_k] = complex((1.0 - ak_sq) / denom, (2.0 * ak) / denom)

    _, ev = math.frexp(v_max)
    v_s = np.ldexp(v_arr, -ev)
    proj = Q.conj().T @ v_s
    out_s = np.real(Q @ (factors * proj))
    out = np.ldexp(out_s, ev)
    _require(bool(np.all(np.isfinite(out))), "cayley_key_turn produced non-finite output")
    v_s_norm = float(np.linalg.norm(v_s))
    out_s_norm = float(np.linalg.norm(out_s))
    _require(
        abs(out_s_norm - v_s_norm) <= 1e-9 * max(v_s_norm, 1e-300),
        "cayley_key_turn isometry tolerance violated",
    )
    return out


def inside_out_bolt_discover(
    A_base: np.ndarray,
    skill_deltas: Dict[int, np.ndarray],
    f_fwd: np.ndarray,
    b_bolt: np.ndarray,
    *,
    top_k: int = 2,
    d_z: float = 1.0,
    gamma: float = 1.0,
) -> List[Tuple[int, float]]:
    """Zero-cue inside-out bolt skill discovery (`inside_out_bolt_relief_strict_decrease`).

    Computes the base equilibrium `(z_0, p_0)` and ranks candidate skills by exact inside-out
    adjoint relief `-<p_0, dA_k z_0>` — succeeding even when forward surface cosine is 0.
    """
    require_strict_int(top_k, "top_k")
    _require(top_k >= 1, "top_k must be >= 1")
    A_arr = require_finite_array(A_base, "A_base", dtype=np.float64)
    base_sol = solve_shear_line_proximal(A_arr, f_fwd, b_bolt, d_z=d_z, gamma=gamma)
    scores: List[Tuple[int, float]] = []
    for sid in sorted(skill_deltas.keys()):
        sid_i = require_strict_int(sid, "skill_id")
        dA = require_finite_array(skill_deltas[sid], f"delta[{sid_i}]", dtype=np.float64)
        _require(dA.shape == A_arr.shape, f"delta[{sid_i}] shape mismatch")
        relief = float(-np.dot(base_sol.p, dA @ base_sol.z))
        scores.append((sid_i, relief))
    scores.sort(key=lambda item: (-item[1], item[0]))
    return scores[:top_k]


class AbelianShearSkillBank:
    """Integer-scaled canonical Abelian skill bank preserving bit-exact `Hot == Cold` excision."""

    def __init__(self, A_base_int: np.ndarray, scale: int = 1024) -> None:
        base = _require_strict_int64_array(A_base_int, "A_base_int")
        _require(base.ndim == 2, "A_base_int must be 2D")
        scale_i = require_strict_int(scale, "scale", min_value=1, max_value=(1 << 63) - 1)
        self._base = base.copy()
        self._scale = scale_i
        self._skills: Dict[int, np.ndarray] = {}

    def enroll(self, skill_id: int, delta_int: np.ndarray) -> None:
        sid = require_strict_int(skill_id, "skill_id")
        dA = _require_strict_int64_array(delta_int, "delta_int")
        _require(dA.shape == self._base.shape, "delta_int shape mismatch")
        self._skills[sid] = dA.copy()

    def excise(self, skill_id: int) -> bool:
        sid = require_strict_int(skill_id, "skill_id")
        return self._skills.pop(sid, None) is not None

    def active_ids(self) -> Tuple[int, ...]:
        return tuple(sorted(self._skills.keys()))

    def materialized_int(self, subset: Optional[Iterable[int]] = None) -> np.ndarray:
        """Exact canonical sorted-ID integer sum (fail-closed on int64 overflow, deduplicates subset)."""
        if subset is None:
            ids = self.active_ids()
        else:
            seen_ids = sorted({require_strict_int(s, "subset[]") for s in subset})
            ids = tuple(s for s in seen_ids if s in self._skills)
        if not ids:
            return self._base.copy()
        acc_obj = self._base.astype(object)
        for sid in ids:
            acc_obj = acc_obj + self._skills[sid].astype(object)
        lo_i = -(1 << 63)
        hi_i = (1 << 63) - 1
        for val in acc_obj.flat:
            if val < lo_i or val > hi_i:
                raise OverflowError(
                    f"AbelianShearSkillBank materialized sum {val} exceeds signed int64 bounds."
                )
        return acc_obj.astype(np.int64)

    def materialized_float(self, subset: Optional[Iterable[int]] = None) -> np.ndarray:
        return self.materialized_int(subset).astype(np.float64) / float(self._scale)

    def digest(self) -> str:
        mat = self.materialized_int()
        h = hashlib.sha256()
        h.update(str(mat.shape).encode("utf-8"))
        h.update(struct.pack("<q", self._scale))
        h.update(mat.tobytes())
        return h.hexdigest()


# ============================================================================
# 2. Pre-Layer Orthogonal Robe Un-Aliasing (`OrthogonalRobeUnaliasing`)
# ============================================================================


@dataclass(frozen=True)
class HouseholderRobe:
    """Non-destructive pre-layer orthogonal Householder reflection `H_u(x) = x - 2 <u,x>/||u||^2 u`."""

    u: np.ndarray

    def __post_init__(self) -> None:
        arr = require_finite_array(self.u, "u", dtype=np.float64).reshape(-1)
        _require(arr.size > 0, "Householder reflection axis u must be non-empty")
        scale = float(np.max(np.abs(arr)))
        _require(scale > 0.0 and math.isfinite(scale), "Householder reflection axis u must be nonzero")
        object.__setattr__(self, "u", arr.copy())

    def _unit_axis(self) -> np.ndarray:
        scale = float(np.max(np.abs(self.u)))
        u_s = self.u / scale
        return u_s / float(np.linalg.norm(u_s))

    def apply(self, x: np.ndarray) -> np.ndarray:
        x_arr = require_finite_array(x, "x", dtype=np.float64)
        _require(x_arr.ndim >= 1 and x_arr.shape[-1] == self.u.size, "input dimension mismatch with HouseholderRobe")
        if x_arr.size == 0:
            return x_arr.copy()
        u_unit = self._unit_axis()
        x_max = float(np.max(np.abs(x_arr)))
        if x_max == 0.0:
            return x_arr.copy()
        if x_max > 1e150 or x_max < 1e-150:
            # Power-of-2 frexp/ldexp scaling avoids overflow/underflow in intermediate dot products (`B04-F12`)
            _, exp_m = math.frexp(x_max)
            xs = np.ldexp(x_arr, -exp_m)
            proj = np.tensordot(xs, u_unit, axes=([-1], [0]))
            ys = xs - 2.0 * np.expand_dims(proj, axis=-1) * u_unit
            return np.ldexp(ys, exp_m)
        proj = np.tensordot(x_arr, u_unit, axes=([-1], [0]))
        return x_arr - 2.0 * np.expand_dims(proj, axis=-1) * u_unit

    def rmsnorm_equivariant_check(self, x: np.ndarray, eps: float = 1e-6) -> float:
        """Return max `|RMSNorm(H_u x) - H_u(RMSNorm(x))|` (theoretically 0)."""
        x_arr = require_finite_array(x, "x", dtype=np.float64).reshape(-1)
        require_finite_float(eps, "eps")
        _require(eps > 0.0, "eps must be positive")
        eps_sqrt = math.sqrt(eps)

        def rms(v: np.ndarray) -> np.ndarray:
            v_max = float(np.max(np.abs(v))) if v.size > 0 else 0.0
            scale = max(v_max, eps_sqrt)
            if scale == 0.0:
                return np.zeros_like(v)
            _, exp_s = math.frexp(scale)
            vs = np.ldexp(v, -exp_s)
            se = math.ldexp(eps_sqrt, -exp_s)
            denom = math.sqrt(float(np.mean(vs * vs)) + se * se)
            return vs / denom

        return float(np.max(np.abs(rms(self.apply(x_arr)) - self.apply(rms(x_arr)))))


def construct_unaliasing_robe(w: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> HouseholderRobe:
    """Closed-form scale-invariant pre-layer Householder robe un-aliasing `x1 - x2` onto `±w_hat` (`W5-02-S08-F05`)."""
    w_arr = require_finite_array(w, "w", dtype=np.float64).reshape(-1)
    x1_arr = require_finite_array(x1, "x1", dtype=np.float64).reshape(-1)
    x2_arr = require_finite_array(x2, "x2", dtype=np.float64).reshape(-1)
    _require(w_arr.size == x1_arr.size == x2_arr.size and w_arr.size > 0, "dimension mismatch")
    w_max = float(np.max(np.abs(w_arr)))
    _require(w_max > 0.0 and math.isfinite(w_max), "w and x1-x2 must be nonzero")
    _, ew = math.frexp(w_max)
    w_s = np.ldexp(w_arr, -ew)
    w_hat = w_s / float(np.linalg.norm(w_s))

    x_max = max(float(np.max(np.abs(x1_arr))), float(np.max(np.abs(x2_arr))))
    _require(x_max > 0.0 and math.isfinite(x_max), "w and x1-x2 must be nonzero")
    _, ex = math.frexp(x_max)
    d_s = np.ldexp(x1_arr, -ex) - np.ldexp(x2_arr, -ex)
    d_max = float(np.max(np.abs(d_s)))
    _require(d_max > 0.0 and math.isfinite(d_max), "w and x1-x2 must be nonzero")
    _, ed = math.frexp(d_max)
    d_ss = np.ldexp(d_s, -ed)
    d_hat = d_ss / float(np.linalg.norm(d_ss))

    u = (w_hat + d_hat) if float(np.dot(w_hat, d_hat)) >= 0.0 else (w_hat - d_hat)
    return HouseholderRobe(u=u)


class RoutedRobeBank:
    """Routed pre-layer orthogonal robe registry with exact `Hot == Cold` excision."""

    def __init__(self, W_frozen: np.ndarray) -> None:
        W = require_finite_array(W_frozen, "W_frozen", dtype=np.float64)
        _require(W.ndim == 2, "W_frozen must be 2D")
        self._W = W.copy()
        self._robes: Dict[int, HouseholderRobe] = {}

    def enroll_robe(self, skill_id: int, robe: HouseholderRobe) -> None:
        sid = require_strict_int(skill_id, "skill_id")
        _require(robe.u.size == self._W.shape[1], "robe dim must match frozen trunk input dim")
        self._robes[sid] = robe

    def excise_robe(self, skill_id: int) -> bool:
        sid = require_strict_int(skill_id, "skill_id")
        return self._robes.pop(sid, None) is not None

    def forward(self, x: np.ndarray, route_id: Optional[int] = None) -> np.ndarray:
        x_arr = require_finite_array(x, "x", dtype=np.float64)
        if route_id is not None:
            rid = require_strict_int(route_id, "route_id")
            if rid in self._robes:
                x_arr = self._robes[rid].apply(x_arr)
        return x_arr @ self._W.T

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(_canonical_f64_sha256(self._W).encode("utf-8"))
        for sid in sorted(self._robes.keys()):
            h.update(struct.pack("<q", sid))
            h.update(_canonical_f64_sha256(self._robes[sid].u).encode("utf-8"))
        return h.hexdigest()


# ============================================================================
# 3. ETH Alexandrov Causal Diamond & Multi-Hop CR-MTS (`ETHCausalDiamondSynthesis`)
# ============================================================================


@dataclass(frozen=True)
class TimelineResult:
    """Certified multi-hop zero-cue timeline solution or exact abstention proof."""

    found: bool
    chain: Tuple[int, ...]
    diamond_size: int
    original_skill_count: int
    nodes_explored: int
    pruned_ratio: float
    digest: str


def alexandrov_causal_diamond(
    num_skills: int,
    edges: Sequence[Tuple[int, int]],
    start_nodes: Sequence[int],
    goal_nodes: Sequence[int],
    hops: int,
    excised: Optional[Iterable[int]] = None,
) -> Tuple[int, ...]:
    """Compute the exact H-hop Alexandrov Causal Diamond `J^+(start) ∩ J^-(goal)` (`alexandrov_causal_diamond_kernel_sound`)."""
    require_strict_int(num_skills, "num_skills")
    require_strict_int(hops, "hops")
    _require(num_skills >= 0 and hops >= 1, "invalid num_skills or hops")
    dead = {require_strict_int(s, "excised[]") for s in (excised or ())}
    fwd: Dict[int, List[int]] = {i: [] for i in range(num_skills) if i not in dead}
    bwd: Dict[int, List[int]] = {i: [] for i in range(num_skills) if i not in dead}
    for u, v in edges:
        ui = require_strict_int(u, "edge.u")
        vi = require_strict_int(v, "edge.v")
        if ui in fwd and vi in fwd:
            fwd[ui].append(vi)
            bwd[vi].append(ui)

    dist_f: Dict[int, int] = {}
    frontier = [s_i for s_i in (require_strict_int(s, "start_nodes[]") for s in start_nodes) if s_i in fwd]
    for s in frontier:
        dist_f[s] = 0
    step = 0
    while frontier and step < hops - 1:
        nxt: List[int] = []
        for u in frontier:
            for v in fwd[u]:
                if v not in dist_f:
                    dist_f[v] = step + 1
                    nxt.append(v)
        frontier = nxt
        step += 1

    dist_b: Dict[int, int] = {}
    frontier = [g_i for g_i in (require_strict_int(g, "goal_nodes[]") for g in goal_nodes) if g_i in bwd]
    for g in frontier:
        dist_b[g] = 0
    step = 0
    while frontier and step < hops - 1:
        nxt = []
        for v in frontier:
            for u in bwd[v]:
                if u not in dist_b:
                    dist_b[u] = step + 1
                    nxt.append(u)
        frontier = nxt
        step += 1

    surviving = sorted(
        u for u in dist_f.keys()
        if u in dist_b and (dist_f[u] + dist_b[u] <= hops - 1)
    )
    return tuple(surviving)


def solve_chain_dp_cr_mts(
    num_skills: int,
    edges: Sequence[Tuple[int, int]],
    start_nodes: Sequence[int],
    goal_nodes: Sequence[int],
    hops: int,
    *,
    excised: Optional[Iterable[int]] = None,
) -> TimelineResult:
    """Exact treewidth-1 FPT chain DP inside the Alexandrov Causal Diamond (`chain_dp_iff_exists_valid_timeline`).

    Runs in `O(H * |E_diamond|)` with bit-exact `Hot == Cold` commutation under `excised`.
    """
    diamond = alexandrov_causal_diamond(num_skills, edges, start_nodes, goal_nodes, hops, excised=excised)
    diamond_set = set(diamond)
    adj: Dict[int, List[int]] = {u: [] for u in diamond}
    for u, v in edges:
        ui = require_strict_int(u, "edge.u")
        vi = require_strict_int(v, "edge.v")
        if ui in diamond_set and vi in diamond_set:
            adj[ui].append(vi)
    for u in adj:
        adj[u] = sorted(set(adj[u]))

    goal_set = {g_i for g_i in (require_strict_int(g, "goal_nodes[]") for g in goal_nodes) if g_i in diamond_set}
    start_sorted = sorted(
        {s_i for s_i in (require_strict_int(s, "start_nodes[]") for s in start_nodes) if s_i in diamond_set}
    )

    # Backward DP: dp[t][u] = canonical smallest valid next hop from u at layer t (0..hops-1)
    dp: List[Dict[int, Optional[int]]] = [{} for _ in range(hops)]
    nodes_explored = 0
    for g in sorted(goal_set):
        dp[hops - 1][g] = None
        nodes_explored += 1

    for t in range(hops - 2, -1, -1):
        nxt_layer = dp[t + 1]
        for u in diamond:
            nodes_explored += 1
            for v in adj[u]:
                if v in nxt_layer:
                    dp[t][u] = v
                    break

    chain: List[int] = []
    for s in start_sorted:
        if s in dp[0]:
            cur: Optional[int] = s
            for t in range(hops):
                _require(cur is not None, "DP pointer invariant violated")
                chain.append(int(cur))  # type: ignore[arg-type]
                cur = dp[t][int(cur)]  # type: ignore[arg-type]
            break

    h = hashlib.sha256()
    h.update(struct.pack("<q", 1 if chain else 0))
    for nid in chain:
        h.update(struct.pack("<q", nid))
    for nid in diamond:
        h.update(struct.pack("<q", nid))

    pruned_ratio = 1.0 - (len(diamond) / float(num_skills)) if num_skills > 0 else 0.0
    return TimelineResult(
        found=bool(chain),
        chain=tuple(chain),
        diamond_size=len(diamond),
        original_skill_count=int(num_skills),
        nodes_explored=nodes_explored,
        pruned_ratio=float(pruned_ratio),
        digest=h.hexdigest(),
    )


# ============================================================================
# 5. P1 Contradictory & Overlapping Multi-Skill Arbitration (`ConflictArbitrationVerified`)
# ============================================================================

PRIORITY_TIER_GLOBAL: int = 1
PRIORITY_TIER_REPO: int = 2
PRIORITY_TIER_HOTFIX: int = 3
VALID_COMPOSITION_POLICIES: Tuple[str, ...] = ("exact_z", "priority_exact_z", "proximal_shear")


@dataclass(frozen=True)
class ConflictSkillSpec:
    """Arbitration metadata mirroring `lean/ConflictArbitrationVerified.lean:SkillEntry`."""

    skill_id: str
    lane: str
    conflict_scope: Optional[str] = None
    priority_tier: int = PRIORITY_TIER_GLOBAL

    def __post_init__(self) -> None:
        require_utf8_str(self.skill_id, "ConflictSkillSpec.skill_id", allow_empty=False)
        require_utf8_str(self.lane, "ConflictSkillSpec.lane", allow_empty=False)
        if self.conflict_scope is not None:
            require_utf8_str(self.conflict_scope, "ConflictSkillSpec.conflict_scope", allow_empty=False)
        require_strict_int(self.priority_tier, "priority_tier", min_value=0)


def arbitrate_conflicting_skills(
    specs: Sequence[ConflictSkillSpec],
) -> Tuple[Tuple[str, ...], Dict[str, str]]:
    """Deterministic `k!` permutation-invariant scope-priority arbitration (`ConflictArbitrationVerified.lean`).

    Rules:
      1. Unconditional `SAFETY` dominance: if ANY active skill has `lane.lower() == "safety"`,
         ONLY `SAFETY` skills survive; every non-safety skill (even `HOTFIX` / `priority_tier=10^9`)
         is suppressed with reason `"SUPPRESSED_BY_SAFETY_VETO"`.
      2. Complementary non-conflicting preservation: skills with `conflict_scope is None` always survive.
      3. Within each `(lane, conflict_scope)` group: the unique active skill maximizing
         `(priority_tier DESC, skill_id ASC)` wins; all lower-ranked competitors are suppressed.
         Excising the winner snaps bit-identically back to the next surviving tier (`Hot == Cold`).

    Returns `(surviving_skill_ids_sorted, suppressed_map_sid_to_reason)`.
    """
    dedup: Dict[str, ConflictSkillSpec] = {}
    for sp in specs:
        if not isinstance(sp, ConflictSkillSpec):
            raise TypeError(f"Expected ConflictSkillSpec, got {type(sp).__name__}.")
        if sp.skill_id in dedup and dedup[sp.skill_id] != sp:
            raise ValueError(f"Conflicting duplicate ConflictSkillSpec for skill_id={sp.skill_id!r}.")
        dedup[sp.skill_id] = sp

    safety_ids = sorted(sid for sid, sp in dedup.items() if sp.lane.lower() == "safety")
    if safety_ids:
        suppressed = {
            sid: "SUPPRESSED_BY_SAFETY_VETO"
            for sid in sorted(dedup.keys())
            if sid not in safety_ids
        }
        return tuple(safety_ids), suppressed

    survivors: List[str] = []
    suppressed_map: Dict[str, str] = {}
    scoped_groups: Dict[Tuple[str, str], List[ConflictSkillSpec]] = {}

    for sid in sorted(dedup.keys()):
        sp = dedup[sid]
        if sp.conflict_scope is None:
            survivors.append(sid)
        else:
            scoped_groups.setdefault((sp.lane.lower(), sp.conflict_scope), []).append(sp)

    for (lane_k, scope_k) in sorted(scoped_groups.keys()):
        group = scoped_groups[(lane_k, scope_k)]
        # Canonical total order: priority_tier DESC, skill_id ASC (`dominatesKey`)
        winner = min(group, key=lambda s: (-int(s.priority_tier), s.skill_id))
        survivors.append(winner.skill_id)
        for sp in group:
            if sp.skill_id != winner.skill_id:
                suppressed_map[sp.skill_id] = (
                    f"OVERRIDDEN_BY:{winner.skill_id}(tier={winner.priority_tier},scope={scope_k})"
                )

    survivors.sort()
    return tuple(survivors), suppressed_map


def proximal_clamp_int64(
    acc_z: np.ndarray,
    *,
    max_l2_radius: float,
    quantum_bits: int = 12,
) -> np.ndarray:
    """Permutation-invariant deterministic radial proximal L2 projection on the exact `int64` grid.

    Depends SOLELY on the exact Abelian integer sum `acc_z` (zero order dependence across all `k!`
    enrollment permutations, exact identity below `max_l2_radius`, and bit-exact `Hot == Cold`!).
    """
    rad = require_finite_float(max_l2_radius, "max_l2_radius", min_value=1e-9)
    qb = require_strict_int(quantum_bits, "quantum_bits", min_value=0, max_value=60)
    arr = _require_strict_int64_array(acc_z, "acc_z")
    if arr.size == 0:
        return arr.copy()
    q_rad = Fraction(rad) * (1 << qb)
    r_q = q_rad.numerator // q_rad.denominator
    if r_q <= 0:
        return np.zeros_like(arr)
    vals = [int(v) for v in arr.ravel().tolist()]
    norm2 = sum(v * v for v in vals)
    if norm2 <= r_q * r_q:
        return arr.copy()
    # Exact upward integer sqrt ceil(sqrt(norm2)) + floor toward zero guarantees ||out||_2 <= r_q unconditionally (`B04-F03`)!
    denom = math.isqrt(norm2 - 1) + 1
    out_vals: List[int] = []
    for v in vals:
        if v == 0:
            out_vals.append(0)
            continue
        sign = -1 if v < 0 else 1
        q = (abs(v) * r_q) // denom
        out_vals.append(sign * q)
    return np.array(out_vals, dtype=np.int64).reshape(arr.shape)
