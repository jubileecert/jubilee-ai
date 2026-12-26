"""Jubilee AI v10.0 — Multi-Generation Input-Private Firewalls, Linear Port Transport & Compilation Laws.

Pure-NumPy + Python stdlib production implementations of Crown Theorem 3
together with Open Frontiers V10-D04 and V10-D10:

- ``FractionalCoverGenerationalFirewall`` (``V10-D10``, ``CT3.b``):
  Reachability-graph fractional cover ``C`` (continuous consensus, certified exact when
  ``packing_certified_exact=True`` and a feasible lower bound otherwise) and integral
  cover ``h`` (binary consensus, certified exact when ``integral_cover_exact=True`` and
  a valid upper bound otherwise), exact affine Gaussian minimax risk
  ``R^2 * 4 p / (4 p + C^2 mu^2)`` and threshold ``mu_min = (2 sqrt(p) / C) * sqrt((R/E)^2 - 1)``,
  fail-closed Reachability Collapse Guard blocking any shared private upstream trunk
  that collapses ``C -> 1``, and single-cut generation fusion achieving ``< 1%`` RMS at
  ``K = 10,000, mu = 0.17`` (vs ``96.55%`` impossible floor on a single merged checkpoint).

- ``LinearPortGenerationTransporter`` (``V10-D10``, ``CT3`` Consequence #4):
  Cross-generation linear feature-port transport ``phi' = T phi`` mapping
  sufficient-statistic ledgers ``(n, sum x_i, sum x_i x_i^T, sum x_i y_i^T)`` from
  Generation ``n`` (dim ``d_old``) to Generation ``n + 1`` (dim ``d_new``) without
  cold rebuilding user histories. Bit-exact ``Hot == Cold`` (``DelSHA == 0``) is
  provided by ``transport_integer_ledger`` (arbitrary-precision integers) and
  ``transport_exact_rational_statistics`` (exact ``Fraction`` arithmetic);
  ``transport_statistics`` provides float64 algebraic transport subject to standard
  IEEE-754 floating-point rounding.

- ``CompilationFeasibilityCertifier`` (``V10-D04``, cross-audit Part V):
  Exact clocked-stripe affine Gaussian minimax relative MSE ``((n - B) S + n^2) / (n (S + n))``
  (``B = min(n, qK, w, p)``, ``S = (N * mu * rho / kappa)^2``), evaluated without
  catastrophic cancellation using exact rational arithmetic on boundary decisions.
"""

from __future__ import annotations

import hashlib
import math
import struct
import sys
from dataclasses import dataclass
from fractions import Fraction
from statistics import NormalDist
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

_STD_NORMAL = NormalDist(0.0, 1.0)


def _encode_exact_int_framed(v: int) -> bytes:
    """Binary length-prefixed signed big-int encoding (immune to Python's 4,300-digit str() limit)."""
    blen = max(1, (v.bit_length() + 8) // 8)
    raw = v.to_bytes(blen, "big", signed=True)
    return struct.pack("<I", len(raw)) + raw


def _hash_integer_ledger(d_new: int, vals: Sequence[int]) -> str:
    h = hashlib.sha256(b"LP_INT_LEDGER_V2\x00")
    h.update(struct.pack("<Q", int(d_new)))
    for v in vals:
        h.update(_encode_exact_int_framed(int(v)))
    return h.hexdigest()


def _fraction_to_float_safe(q: Fraction) -> float:
    try:
        return float(q)
    except OverflowError:
        return math.inf if q.numerator > 0 else -math.inf


def _reject_nested_bools(obj: object, name: str) -> None:
    """Reject Python bool / np.bool_, MaskedArray, and byte/str buffers recursively BEFORE NumPy upcasts them (R4B-F04)."""
    if isinstance(obj, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray")
    if isinstance(obj, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be numeric, not {type(obj).__name__}")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise ValueError(f"{name} must be numeric, not boolean")
        if obj.dtype == object:
            for item in obj.flat:
                _reject_nested_bools(item, name)
        return
    if isinstance(obj, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean")
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_nested_bools(item, name)


def _reject_byte_like(obj: object, name: str) -> None:
    if isinstance(obj, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be a numeric sequence/array, not {type(obj).__name__}")


def _clip_rows_l2_safe(X: np.ndarray, radius: float) -> np.ndarray:
    """Clip rows of a 2D float64 matrix strictly inside B_radius^p in exact Fraction arithmetic (A05/R3A-09)."""
    max_abs = np.max(np.abs(X), axis=1, keepdims=True)
    safe_s = np.where(max_abs > 0.0, max_abs, 1.0)
    u = X / safe_s
    u_norms = np.linalg.norm(u, axis=1, keepdims=True)
    safe_un = np.where(u_norms > 0.0, u_norms, 1.0)
    needs_clip = (max_abs > radius) | (u_norms > (radius / safe_s))
    out = np.where(needs_clip, (u / safe_un) * radius, X).copy()
    # Exact rational certification: guarantee sum_j Fraction(out[r, j])^2 <= Fraction(radius)^2 for every finite row (R3A-09)
    n_rows, p_dim = out.shape
    r_q = Fraction(radius)
    r_sq_q = r_q * r_q
    # Fast vectorized Higham interior check (safe when radius is well away from float64 overflow/underflow)
    can_fast = (1e-140 <= radius <= 1e140)
    if can_fast:
        s2 = np.sum(out * out, axis=1)
        safe_thresh = (radius * radius) * max(0.0, 1.0 - float(p_dim + 16) * 2.23e-16)
        suspect_rows = np.flatnonzero(~(s2 <= safe_thresh))
    else:
        suspect_rows = np.arange(n_rows)
    for r in suspect_rows:
        row = out[int(r)]
        if not np.all(np.isfinite(row)):
            continue
        row_q = [Fraction(float(v)) for v in row]
        sq_q = sum(q * q for q in row_q)
        while sq_q > r_sq_q:
            # Step largest-magnitude coordinate strictly toward 0 by 1 ULP
            best_j = max(range(p_dim), key=lambda j: abs(row_q[j]))
            if row_q[best_j] == 0:
                break
            new_v = math.nextafter(float(row[best_j]), 0.0)
            new_q = Fraction(new_v)
            sq_q = sq_q - (row_q[best_j] * row_q[best_j]) + (new_q * new_q)
            row[best_j] = new_v
            row_q[best_j] = new_q
    return out


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be an explicit bool (not {type(value).__name__}: {value!r})")
    return value


def _to_exact_fraction(value: object, name: str) -> Fraction:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"{name} contains non-finite value: {value!r}")
        return Fraction(f)
    raise ValueError(f"{name} contains invalid entry: {value!r} ({type(value).__name__})")


def _to_exact_fraction_1d(seq: object, expected_len: int, name: str) -> List[Fraction]:
    if isinstance(seq, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} rejects string/bytes/bytearray/memoryview inputs")
    _reject_nested_bools(seq, name)
    raw = seq.tolist() if isinstance(seq, np.ndarray) else seq
    if isinstance(raw, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} rejects string/bytes/bytearray/memoryview inputs")
    try:
        items = list(raw)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be a 1D numeric sequence") from exc
    if len(items) != expected_len:
        raise ValueError(f"Expected {name} length {expected_len}, got {len(items)}")
    return [_to_exact_fraction(v, name) for v in items]


def _to_exact_fraction_2d(mat: object, name: str) -> List[List[Fraction]]:
    if isinstance(mat, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} rejects string/bytes/bytearray/memoryview inputs")
    _reject_nested_bools(mat, name)
    raw = mat.tolist() if isinstance(mat, np.ndarray) else mat
    if isinstance(raw, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} rejects string/bytes/bytearray/memoryview inputs")
    try:
        rows_raw = list(raw)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be a 2D numeric sequence") from exc
    if len(rows_raw) == 0:
        raise ValueError(f"{name} must be non-empty 2D")
    out: List[List[Fraction]] = []
    ncols: Optional[int] = None
    for row in rows_raw:
        if isinstance(row, (str, bytes, bytearray, memoryview)):
            raise ValueError(f"{name} rows must be numeric sequences")
        try:
            items = list(row)
        except TypeError as exc:
            raise ValueError(f"{name} must be a 2D numeric sequence") from exc
        if len(items) == 0:
            raise ValueError(f"{name} rows must be non-empty")
        if ncols is None:
            ncols = len(items)
        elif len(items) != ncols:
            raise ValueError(f"{name} has jagged rows ({len(items)} vs {ncols})")
        out.append([_to_exact_fraction(v, name) for v in items])
    return out


def _require_pos_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_pos_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive real, got {value!r}")
    return float(value)


def _require_nonneg_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative real, got {value!r}")
    return float(value)


def _require_unit_open_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real in (0, 1), got {value!r}")
    f = float(value)
    if not (0.0 < f < 1.0):
        raise ValueError(f"{name} must lie in (0, 1), got {value!r}")
    return f


def _require_exact_int_scalar(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must contain exact integers (not bool/float), got {type(value).__name__}: {value!r}")
    return int(value)


def _solve_fractional_packing_simplex(M_act: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Exact pure-NumPy Tableau Simplex solver for max sum w_j s.t. M_act w <= 1, w >= 0.

    Returns ``(w_act, y_dual, optimal_certified)``.
    """
    n_m, n_a = M_act.shape
    tab = np.zeros((n_m + 1, n_a + n_m + 1), dtype=np.float64)
    tab[:n_m, :n_a] = M_act
    tab[:n_m, n_a : n_a + n_m] = np.eye(n_m, dtype=np.float64)
    tab[:n_m, -1] = 1.0
    tab[n_m, :n_a] = -1.0
    basis = list(range(n_a, n_a + n_m))

    n_vars = n_a + n_m
    max_iters = max(4000, 40 * (n_m + n_a))
    use_bland = False
    stall_steps = 0
    prev_obj = 0.0
    converged = False

    for _ in range(max_iters):
        obj_row = tab[n_m, :n_vars]
        if use_bland:
            neg_cols = np.flatnonzero(obj_row < -1e-11)
            if neg_cols.size == 0:
                converged = True
                break
            enter_col = int(neg_cols[0])
        else:
            enter_col = int(np.argmin(obj_row))
            if float(obj_row[enter_col]) >= -1e-11:
                converged = True
                break

        col_vals = tab[:n_m, enter_col]
        pos_rows = np.flatnonzero(col_vals > 1e-12)
        if pos_rows.size == 0:
            raise RuntimeError("Fractional packing LP is unexpectedly unbounded")

        ratios = tab[pos_rows, -1] / col_vals[pos_rows]
        min_ratio = float(np.min(ratios))
        tie_mask = ratios <= (min_ratio + 1e-12)
        tie_rows = pos_rows[tie_mask]
        leave_row = int(min(tie_rows, key=lambda r: basis[int(r)]))

        pivot = float(tab[leave_row, enter_col])
        tab[leave_row, :] /= pivot
        factors = tab[:, enter_col].copy()
        factors[leave_row] = 0.0
        nz = np.flatnonzero(np.abs(factors) > 0.0)
        if nz.size > 0:
            tab[nz, :] -= factors[nz, None] * tab[leave_row, None, :]
        basis[leave_row] = enter_col

        cur_obj = float(tab[n_m, -1])
        if cur_obj <= prev_obj + 1e-12:
            stall_steps += 1
            if stall_steps >= 3:
                use_bland = True
        else:
            stall_steps = 0
            prev_obj = cur_obj

    w_act = np.zeros(n_a, dtype=np.float64)
    for r, col in enumerate(basis):
        if col < n_a:
            w_act[col] = max(0.0, float(tab[r, -1]))
    # Dual optimal fractional set cover y lies in slack columns of objective row
    y_dual = np.maximum(0.0, tab[n_m, n_a : n_a + n_m])
    primal_obj = float(np.sum(w_act))
    dual_obj = float(np.sum(y_dual))
    dual_feas = bool(np.all((M_act.T @ y_dual) >= 1.0 - 1e-7)) if n_a > 0 else True
    optimal_cert = converged and dual_feas and (abs(primal_obj - dual_obj) <= 1e-6 * max(1.0, primal_obj))
    return w_act, y_dual, optimal_cert


def _solve_component_set_cover(comp_verts: List[int], comp_masks: List[Tuple[int, ...]]) -> Tuple[int, bool]:
    """Compute minimum integral set cover on one connected component; returns (h, exact_certified)."""
    n_v = len(comp_verts)
    if n_v == 0:
        return 0, True
    if len(comp_masks) == 1:
        return 1, True
    v_to_local = {v: idx for idx, v in enumerate(comp_verts)}
    local_masks = [tuple(sorted(v_to_local[v] for v in s)) for s in comp_masks]

    # Exact reduction: prune dominated subset masks and collapse twin vertices sharing identical mask incidence
    pruned: List[int] = []
    if len(local_masks) <= 4096:
        raw_bms: List[int] = []
        for s in local_masks:
            bm = 0
            for i in s:
                bm |= 1 << i
            if bm:
                raw_bms.append(bm)
        uniq = sorted(set(raw_bms), key=lambda x: x.bit_count(), reverse=True)
        for bm in uniq:
            if not any((bm & other) == bm for other in pruned):
                pruned.append(bm)
                if len(pruned) > 48:
                    break

    if 0 < len(pruned) <= 48:
        v_sigs: List[int] = []
        seen_sigs: Set[int] = set()
        for v_idx in range(n_v):
            sig = 0
            v_bit = 1 << v_idx
            for m_i, bm in enumerate(pruned):
                if bm & v_bit:
                    sig |= 1 << m_i
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                v_sigs.append(sig)
        n_red = len(v_sigs)
        if n_red <= 18:
            red_bms: List[int] = []
            for m_i in range(len(pruned)):
                rbm = 0
                m_bit = 1 << m_i
                for r_idx, sig in enumerate(v_sigs):
                    if sig & m_bit:
                        rbm |= 1 << r_idx
                if rbm:
                    red_bms.append(rbm)
            target = (1 << n_red) - 1
            frontier = {0}
            visited = {0}
            steps = 0
            while frontier:
                if target in frontier:
                    return steps, True
                steps += 1
                nxt: Set[int] = set()
                for state in frontier:
                    for bm in red_bms:
                        ns = state | bm
                        if ns not in visited:
                            visited.add(ns)
                            nxt.add(ns)
                frontier = nxt

    uncovered = set(range(n_v))
    h = 0
    while uncovered:
        best_m = max(local_masks, key=lambda m: sum(1 for i in m if i in uncovered))
        hit = [i for i in best_m if i in uncovered]
        if not hit:
            break
        for i in hit:
            uncovered.remove(i)
        h += 1
    return h + len(uncovered), False


def _solve_component_packing(
    comp_verts: List[int], comp_masks: List[Tuple[int, ...]]
) -> Tuple[Dict[int, float], List[float], bool]:
    """Solve fractional packing max sum w_v s.t. M w <= 1 on one connected component.

    Deduplicates identical column signatures before invoking Simplex so large uniform
    groups (e.g. a 512-teacher single mask) solve in O(1) with certified strong duality!
    """
    if len(comp_masks) == 1:
        out = {v: 0.0 for v in comp_verts}
        out[comp_verts[0]] = 1.0
        return out, [1.0], True

    # Prune redundant subset rows (w >= 0 => sum_{v in S1} w_v <= sum_{v in S2} w_v <= 1 for S1 <= S2)
    # BEFORE checking the Simplex row threshold; stop pruning early if >512 maximal rows exist.
    v_to_local = {v: idx for idx, v in enumerate(comp_verts)}
    active_m_indices: List[int] = list(range(len(comp_masks)))
    if len(comp_masks) <= 4096:
        indexed_bms: List[Tuple[int, int]] = []
        for m_idx, s in enumerate(comp_masks):
            bm = 0
            for v in s:
                bm |= 1 << v_to_local[v]
            indexed_bms.append((m_idx, bm))
        indexed_bms.sort(key=lambda pair: pair[1].bit_count(), reverse=True)
        max_indices: List[int] = []
        max_bms: List[int] = []
        pruned_ok = True
        for m_idx, bm in indexed_bms:
            if not any((bm & other) == bm for other in max_bms):
                max_indices.append(m_idx)
                max_bms.append(bm)
                if len(max_bms) > 512:
                    pruned_ok = False
                    break
        if pruned_ok:
            active_m_indices = max_indices

    if len(active_m_indices) == 1:
        out = {v: 0.0 for v in comp_verts}
        out[comp_verts[0]] = 1.0
        y_full_comp = [0.0] * len(comp_masks)
        y_full_comp[active_m_indices[0]] = 1.0
        return out, y_full_comp, True

    active_masks = [comp_masks[m_idx] for m_idx in active_m_indices]

    # Group vertices sharing the exact same incident mask signature (identical columns in M)
    v_masks: Dict[int, List[int]] = {v: [] for v in comp_verts}
    for r_idx, s in enumerate(active_masks):
        for v in s:
            v_masks[v].append(r_idx)
    sig_groups: Dict[Tuple[int, ...], List[int]] = {}
    for v in comp_verts:
        sig = tuple(v_masks[v])
        sig_groups.setdefault(sig, []).append(v)

    sigs = list(sig_groups.keys())
    n_m = len(active_masks)
    n_a = len(sigs)
    M_red = np.zeros((n_m, n_a), dtype=np.float64)
    for c_idx, sig in enumerate(sigs):
        for r_idx in sig:
            M_red[r_idx, c_idx] = 1.0

    y_list = [0.0] * len(comp_masks)
    if n_m <= 512 and n_a <= 512:
        w_red, y_red, exact_ok = _solve_fractional_packing_simplex(M_red)
        for r_idx, orig_m in enumerate(active_m_indices):
            y_list[orig_m] = float(y_red[r_idx])
    else:
        x = np.full(n_a, 1.0 / float(n_a), dtype=np.float64)
        y = np.full(n_m, 1.0 / float(n_m), dtype=np.float64)
        x_avg = np.zeros_like(x)
        for step in range(1, 801):
            eta_step = 0.5 / math.sqrt(float(step))
            loads = M_red @ x
            y = y * np.exp(eta_step * (loads - float(np.max(loads))))
            y = y / float(np.sum(y))
            costs = M_red.T @ y
            x = x * np.exp(-eta_step * (costs - float(np.min(costs))))
            x = x / float(np.sum(x))
            x_avg += x
        x_sol = x_avg / 800.0
        max_load_act = float(np.max(M_red @ x_sol))
        w_red = x_sol / max_load_act if max_load_act > 0.0 else np.ones(n_a, dtype=np.float64)
        exact_ok = False

    out = {v: 0.0 for v in comp_verts}
    for c_idx, sig in enumerate(sigs):
        rep_v = sig_groups[sig][0]
        out[rep_v] = float(w_red[c_idx])
    return out, y_list, exact_ok


@dataclass(frozen=True)
class GenerationalFirewallCert:
    """Certificate for a single input-private generational cut (V10-D10, CT3.b)."""

    num_teachers_K: int
    effective_dim_p: int
    trust_radius_R: float
    target_mu: float
    fractional_cover_C: float
    integral_cover_h: int
    collapse_detected: bool
    affine_minimax_rms_over_R: float
    affine_min_mu_for_target_eta: float
    single_checkpoint_rms_floor_over_R: float
    optimal_shrinkage_gain_a: float
    noise_std_per_coord: float
    packing_certified_exact: bool = True
    integral_cover_exact: bool = True
    all_teachers_public: bool = False


@dataclass(frozen=True)
class GenerationalFusionRelease:
    """Released next-generation anchor update passing through one input-private cut."""

    fused_delta: np.ndarray
    cert: GenerationalFirewallCert
    packing_weights: np.ndarray


def _sqrt_ratio_ceil_float(num: int, den: int) -> float:
    """Exact smallest IEEE-754 binary64 float v > 0 with Fraction(v)^2 >= Fraction(num, den), or math.inf (B07-H08)."""
    if num <= 0 or den <= 0:
        raise ValueError(f"Expected strictly positive rational num/den, got {num}/{den}")
    diff_bits = num.bit_length() - den.bit_length()
    if diff_bits >= 2049:
        return math.inf
    if diff_bits <= -2150:
        return math.nextafter(0.0, math.inf)
    k = (diff_bits - 1) // 2
    s = 60 - k
    q_int = (num << (2 * s)) // den if s >= 0 else num // (den << (-2 * s))
    m = math.isqrt(q_int)
    try:
        cand = math.ldexp(float(m), -s)
    except OverflowError:
        cand = sys.float_info.max
    if not math.isfinite(cand):
        cand = sys.float_info.max
    elif cand <= 0.0:
        cand = math.nextafter(0.0, math.inf)

    def _ge_exact(v: float) -> bool:
        if not math.isfinite(v):
            return v > 0.0
        if v <= 0.0:
            return False
        vf = Fraction(v)
        return (vf.numerator * vf.numerator) * den >= num * (vf.denominator * vf.denominator)

    while cand > 0.0:
        prev = math.nextafter(cand, 0.0)
        if prev > 0.0 and _ge_exact(prev):
            cand = prev
        else:
            break
    while math.isfinite(cand) and not _ge_exact(cand):
        cand = math.nextafter(cand, math.inf)
    return cand


class FractionalCoverGenerationalFirewall:
    """Input-Private Generational Firewall governed by fractional reachability cover C (V10-D10).

    For ``K`` teacher artifacts with source-to-teacher reachability sets ``S_u``:
      - Fractional packing/cover ``C = max { sum w_i : w >= 0, sum_{i in S_u} w_i <= 1 forall u }``.
      - Disjoint multi-lane partitions (``|S_u| = 1`` for every user, ``K >= 2``) give ``C = K``.
      - Any single source reaching ALL private teachers (including ``K = 1`` private teacher)
        collapses ``C = 1``, incurring the ``>= 96.55%`` antipodal RMS floor at ``mu = 0.17``.
    """

    def __init__(
        self,
        num_teachers: int,
        effective_dim_p: int,
        trust_radius_R: float = 1.0,
        target_mu: float = 0.17,
        target_eta: float = 0.01,
    ) -> None:
        self.num_teachers = _require_pos_int(num_teachers, "num_teachers")
        self.effective_dim_p = _require_pos_int(effective_dim_p, "effective_dim_p")
        self.trust_radius_R = _require_pos_float(trust_radius_R, "trust_radius_R")
        if self.trust_radius_R < 1e-100 or self.trust_radius_R > 1e100:
            raise ValueError(
                f"trust_radius_R must lie in [1e-100, 1e100] to avoid float64 norm underflow/overflow, got {trust_radius_R}"
            )
        self.target_mu = _require_pos_float(target_mu, "target_mu")
        self.target_eta = _require_unit_open_float(target_eta, "target_eta")

    @staticmethod
    def single_teacher_binary_ceiling(mu: float) -> float:
        """Exact single-teacher binary hypothesis success ceiling Phi(mu / 2) (~0.53387 at mu=0.17)."""
        m = _require_nonneg_float(mu, "mu")
        return float(_STD_NORMAL.cdf(0.5 * m))

    @staticmethod
    def single_teacher_rms_floor_over_R(mu: float) -> float:
        """Exact V10-D10 single-ball antipodal RMS floor sqrt(erfc(mu / (2 sqrt(2)))) (zero cancellation)."""
        m = _require_nonneg_float(mu, "mu")
        return math.sqrt(max(0.0, math.erfc(m / (2.0 * math.sqrt(2.0)))))

    @staticmethod
    def affine_minimax_rms_over_R(effective_dim_p: int, fractional_cover_C: float, mu: float) -> float:
        """Exact directed-upward V10-D10 Theorem A normalized affine RMS >= sqrt(4 p / (4 p + C^2 mu^2)) (B07-H08)."""
        p = _require_pos_int(effective_dim_p, "effective_dim_p")
        C = _require_pos_float(fractional_cover_C, "fractional_cover_C")
        m = _require_pos_float(mu, "mu")
        d_q = Fraction(4 * p, 1)
        b_q = (Fraction(C) * Fraction(m)) ** 2
        ratio_q = d_q / (d_q + b_q)
        return _sqrt_ratio_ceil_float(ratio_q.numerator, ratio_q.denominator)

    @staticmethod
    def affine_is_feasible(effective_dim_p: int, fractional_cover_C: float, mu: float, target_eta: float) -> bool:
        """Exact rational V10-D10 feasibility test: (C * mu)^2 * eta^2 >= 4 * p * (1 - eta^2) (B07-H08)."""
        p = _require_pos_int(effective_dim_p, "effective_dim_p")
        C = _require_pos_float(fractional_cover_C, "fractional_cover_C")
        m = _require_pos_float(mu, "mu")
        eta = _require_unit_open_float(target_eta, "target_eta")
        b_q = (Fraction(C) * Fraction(m)) ** 2
        e_q = Fraction(eta) ** 2
        return b_q * e_q >= Fraction(4 * p, 1) * (Fraction(1, 1) - e_q)

    @staticmethod
    def affine_min_mu(effective_dim_p: int, fractional_cover_C: float, target_eta: float) -> float:
        """Exact smallest binary64 threshold mu_min with (C*mu_min)^2 * eta^2 >= 4*p*(1 - eta^2), or math.inf (B07-H08)."""
        p = _require_pos_int(effective_dim_p, "effective_dim_p")
        C = _require_pos_float(fractional_cover_C, "fractional_cover_C")
        eta = _require_unit_open_float(target_eta, "target_eta")
        c_q = Fraction(C)
        eta_q = Fraction(eta)
        e_q = eta_q * eta_q
        ratio_q = (Fraction(4 * p, 1) * (Fraction(1, 1) - e_q)) / ((c_q * eta_q) ** 2)
        return _sqrt_ratio_ceil_float(ratio_q.numerator, ratio_q.denominator)

    @staticmethod
    def _solve_reachability_packing_detailed(
        num_teachers: int,
        reachability_masks: Optional[Sequence[Sequence[int]]] = None,
        allow_public_teachers: bool = False,
    ) -> Tuple[float, np.ndarray, int, bool, bool, bool, bool]:
        """Internal detailed solver returning (C, w, h, collapsed, c_exact, h_exact, all_public)."""
        K = _require_pos_int(num_teachers, "num_teachers")
        allow_pub = _require_bool(allow_public_teachers, "allow_public_teachers")
        # Normalize implicit disjoint partition BEFORE collapse check (fixes K=1 C01-18 / C03-13)
        if reachability_masks is None:
            if K == 1:
                return 1.0, np.ones(1, dtype=np.float64), 1, True, True, True, False
            return float(K), np.ones(K, dtype=np.float64), K, False, True, True, False

        cleaned_masks: List[Tuple[int, ...]] = []
        seen: Set[Tuple[int, ...]] = set()
        for mask in reachability_masks:
            s = tuple(sorted(set(_require_exact_int_scalar(i, "mask index") for i in mask)))
            if not s:
                continue
            if s[0] < 0 or s[-1] >= K:
                raise ValueError(f"Teacher index out of range [0, {K}) in mask {s}")
            if s not in seen:
                seen.add(s)
                cleaned_masks.append(s)

        if not cleaned_masks:
            if not allow_pub:
                raise ValueError(
                    "reachability_masks has no non-empty constraints; pass allow_public_teachers=True "
                    "only if all teachers are explicitly public."
                )
            # Public-only release: zero private masks => zero privacy noise required (C01-22)
            return float(K), np.ones(K, dtype=np.float64), 0, False, True, True, True

        covered: Set[int] = set()
        for s in cleaned_masks:
            covered.update(s)
        if len(covered) < K and not allow_pub:
            missing = sorted(set(range(K)) - covered)
            raise ValueError(
                f"Uncovered teachers {missing[:8]} (count={len(missing)}) omitted from reachability_masks; "
                "pass allow_public_teachers=True only for explicitly public teachers."
            )

        priv_verts = sorted(covered)
        n_priv = len(priv_verts)

        # Collapse check on the private teacher universe: any source reaching all private teachers => C_priv == 1
        for s in cleaned_masks:
            if len(s) == n_priv:
                w = np.zeros(K, dtype=np.float64)
                w[priv_verts[0]] = 1.0
                return 1.0, w, 1, True, True, True, False

        # All-singleton disjoint fast path on private vertices
        if all(len(s) == 1 for s in cleaned_masks):
            w = np.zeros(K, dtype=np.float64)
            for v in priv_verts:
                w[v] = 1.0
            return float(n_priv), w, n_priv, False, True, True, False

        # Decompose private bipartite incidence graph into connected components (fixes C01-19, C01-21, C03-12)
        v_to_masks: Dict[int, List[int]] = {v: [] for v in priv_verts}
        for m_idx, s in enumerate(cleaned_masks):
            for v in s:
                v_to_masks[v].append(m_idx)

        visited_v: Set[int] = set()
        w = np.zeros(K, dtype=np.float64)
        y_full: List[float] = [0.0] * len(cleaned_masks)
        total_h = 0
        all_c_exact = True
        all_h_exact = True

        for start_v in priv_verts:
            if start_v in visited_v:
                continue
            comp_v_set: Set[int] = {start_v}
            comp_m_set: Set[int] = set()
            queue = [start_v]
            visited_v.add(start_v)
            while queue:
                cur_v = queue.pop()
                for m_idx in v_to_masks[cur_v]:
                    if m_idx not in comp_m_set:
                        comp_m_set.add(m_idx)
                        for nxt_v in cleaned_masks[m_idx]:
                            if nxt_v not in visited_v:
                                visited_v.add(nxt_v)
                                comp_v_set.add(nxt_v)
                                queue.append(nxt_v)
            comp_verts = sorted(comp_v_set)
            comp_m_indices = sorted(comp_m_set)
            comp_masks = [cleaned_masks[m_idx] for m_idx in comp_m_indices]
            h_comp, h_ex = _solve_component_set_cover(comp_verts, comp_masks)
            w_comp, y_comp, c_ex = _solve_component_packing(comp_verts, comp_masks)
            total_h += h_comp
            all_h_exact = all_h_exact and h_ex
            all_c_exact = all_c_exact and c_ex
            for v, wv in w_comp.items():
                w[v] = wv
            for local_m, global_m in enumerate(comp_m_indices):
                y_full[global_m] = y_comp[local_m]

        # Exact rational feasibility verification: max_u sum_{i in S_u} Fraction(w_i) <= 1 strictly (C01-20)
        one_frac = Fraction(1, 1)
        w_frac = [Fraction(float(val)) for val in w]
        max_load_exact = max(sum(w_frac[i] for i in s) for s in cleaned_masks)
        repaired = False
        if max_load_exact > one_frac:
            repaired = True
            scale_down = float(one_frac / max_load_exact)
            w = w * scale_down
            # Re-verify exact rational feasibility; nudge down by 1 ULP per excess until strictly <= 1
            for _ in range(8):
                w_frac = [Fraction(float(val)) for val in w]
                max_load_exact = max(sum(w_frac[i] for i in s) for s in cleaned_masks)
                if max_load_exact <= one_frac:
                    break
                w = np.array([math.nextafter(float(val), 0.0) if val > 0.0 else 0.0 for val in w], dtype=np.float64)
            w_frac = [Fraction(float(val)) for val in w]

        # Certify exact rational primal-dual strong optimality AFTER all adjustments (A13!)
        primal_q = sum(w_frac, Fraction(0, 1))
        if all_c_exact:
            if repaired:
                all_c_exact = False
            else:
                y_q = [Fraction(val).limit_denominator(1000000) for val in y_full]
                dual_q = sum(y_q, Fraction(0, 1))
                col_cov: Dict[int, Fraction] = {v: Fraction(0, 1) for v in priv_verts}
                for m_idx, s in enumerate(cleaned_masks):
                    ym = y_q[m_idx]
                    if ym < 0:
                        all_c_exact = False
                        break
                    for v in s:
                        col_cov[v] += ym
                if all_c_exact:
                    dual_feas_exact = all(col_cov[v] >= one_frac for v in priv_verts)
                    all_c_exact = dual_feas_exact and (primal_q == dual_q)

        # Directed-downward rounding guarantees weak LP duality Fraction(C) <= primal_q <= C_dual* (W5-02-S02-F01)
        C = float(primal_q)
        if math.isfinite(C) and Fraction(C) > primal_q:
            C = math.nextafter(C, 0.0)
        return C, w, total_h, False, all_c_exact, all_h_exact, False

    @classmethod
    def solve_reachability_packing(
        cls,
        num_teachers: int,
        reachability_masks: Optional[Sequence[Sequence[int]]] = None,
        allow_public_teachers: bool = False,
        *,
        require_exact: bool = False,
    ) -> Tuple[float, np.ndarray, int, bool]:
        """Compute (fractional_cover_C, packing_weights_w, integral_cover_h, collapse_detected).

        - Normalizes implicit ``None`` masks to disjoint singletons before the collapse check
          (so ``K = 1`` behaves identically for ``None`` and ``[[0]]``).
        - Fails closed with ``ValueError`` if any teacher is omitted from ``reachability_masks``
          unless ``allow_public_teachers=True`` is explicitly passed (in which case ``C``, ``h``,
          and collapse are computed strictly on the private teacher subgraph).
        - Prunes dominated subset masks and decomposes connected components before invoking
          exact Tableau Simplex + exact rational feasibility enforcement ``M w <= 1``.
        - ``C`` is always a certified feasible lower bound on the LP optimum ``C*`` and ``h``
          is always a valid integral cover upper bound on ``h*``. Pass ``require_exact=True``
          to fail closed unless both ``packing_certified_exact`` and ``integral_cover_exact``
          are proved, or call ``certify_cut()`` to inspect both exactness flags directly.
        """
        req_exact = _require_bool(require_exact, "require_exact")
        C, w, h, collapsed, c_exact, h_exact, _ = cls._solve_reachability_packing_detailed(
            num_teachers,
            reachability_masks,
            allow_public_teachers=allow_public_teachers,
        )
        if req_exact and not (c_exact and h_exact):
            raise ValueError(
                f"Exact optimality could not be certified "
                f"(packing_certified_exact={c_exact}, integral_cover_exact={h_exact}); "
                "use certify_cut() to inspect bounds and exactness flags."
            )
        return C, w, h, collapsed

    def certify_cut(
        self,
        reachability_masks: Optional[Sequence[Sequence[int]]] = None,
        allow_public_teachers: bool = False,
    ) -> Tuple[GenerationalFirewallCert, np.ndarray]:
        """Audit reachability masks and compute generational firewall parameters."""
        C, w, h, collapsed, c_exact, h_exact, all_public = self._solve_reachability_packing_detailed(
            self.num_teachers,
            reachability_masks,
            allow_public_teachers=allow_public_teachers,
        )
        if all_public:
            cert = GenerationalFirewallCert(
                num_teachers_K=self.num_teachers,
                effective_dim_p=self.effective_dim_p,
                trust_radius_R=self.trust_radius_R,
                target_mu=self.target_mu,
                fractional_cover_C=C,
                integral_cover_h=0,
                collapse_detected=False,
                affine_minimax_rms_over_R=0.0,
                affine_min_mu_for_target_eta=0.0,
                single_checkpoint_rms_floor_over_R=self.single_teacher_rms_floor_over_R(self.target_mu),
                optimal_shrinkage_gain_a=1.0,
                noise_std_per_coord=0.0,
                packing_certified_exact=True,
                integral_cover_exact=True,
                all_teachers_public=True,
            )
            return cert, w

        # Overflow-free shrinkage gain a = (C*mu)^2 / ((C*mu)^2 + 4*p) (R4A-08)
        log_num = 0.5 * (math.log(self.effective_dim_p) + math.log(4.0))
        log_den = math.log(C) + math.log(self.target_mu)
        diff = log_den - log_num
        if diff >= 0.0:
            inv_r = 0.0 if diff > 375.0 else math.exp(-diff)
            gain_a = 1.0 / (1.0 + inv_r * inv_r)
        else:
            r_ratio = 0.0 if diff < -375.0 else math.exp(diff)
            gain_a = (r_ratio * r_ratio) / (1.0 + r_ratio * r_ratio)
        rms_over_R = self.affine_minimax_rms_over_R(self.effective_dim_p, C, self.target_mu)
        mu_min = self.affine_min_mu(self.effective_dim_p, C, self.target_eta)
        single_floor = self.single_teacher_rms_floor_over_R(self.target_mu)
        # Directed-upward exact rational noise SD accounting for uniform worst-case binary64 dot-product
        # rounding error E <= gamma_K * R + sqrt(p)*K*2^{-1075} across all BLAS summation orders (R3A-09, R4A-02)
        r_q = Fraction(self.trust_radius_R)
        c_q = Fraction(C)
        mu_q = Fraction(self.target_mu)
        u_safe = Fraction(1, 1 << 52)
        k_q = Fraction(self.num_teachers + 1, 1)
        gamma_q = (k_q * u_safe) / (Fraction(1, 1) - k_q * u_safe) if (k_q * u_safe) < Fraction(1, 2) else Fraction(1, 1)
        sqrt_p_ceil = math.isqrt(self.effective_dim_p - 1) + 1
        err_q = gamma_q * r_q + Fraction(self.num_teachers * sqrt_p_ceil, 1 << 1075)
        sd_q = ((Fraction(2, 1) * r_q) / c_q + Fraction(2, 1) * err_q) / mu_q
        try:
            noise_sd = float(sd_q)
        except OverflowError:
            noise_sd = float("inf")
        if math.isfinite(noise_sd) and Fraction(noise_sd) < sd_q:
            noise_sd = math.nextafter(noise_sd, math.inf)
        cert = GenerationalFirewallCert(
            num_teachers_K=self.num_teachers,
            effective_dim_p=self.effective_dim_p,
            trust_radius_R=self.trust_radius_R,
            target_mu=self.target_mu,
            fractional_cover_C=C,
            integral_cover_h=h,
            collapse_detected=collapsed,
            affine_minimax_rms_over_R=rms_over_R,
            affine_min_mu_for_target_eta=mu_min,
            single_checkpoint_rms_floor_over_R=single_floor,
            optimal_shrinkage_gain_a=gain_a,
            noise_std_per_coord=noise_sd,
            packing_certified_exact=c_exact,
            integral_cover_exact=h_exact,
            all_teachers_public=False,
        )
        return cert, w

    def fuse_generation_cut(
        self,
        teacher_deltas: np.ndarray,
        reachability_masks: Optional[Sequence[Sequence[int]]] = None,
        fail_closed_on_collapse: bool = True,
        allow_public_teachers: bool = False,
        unbiased: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> GenerationalFusionRelease:
        """Clip K teacher deltas to B_R^p, fuse with certified packing weights, and emit one input-private cut."""
        fc_collapse = _require_bool(fail_closed_on_collapse, "fail_closed_on_collapse")
        allow_pub = _require_bool(allow_public_teachers, "allow_public_teachers")
        unb = _require_bool(unbiased, "unbiased")
        _reject_nested_bools(teacher_deltas, "teacher_deltas")
        X = np.asarray(teacher_deltas, dtype=np.float64)
        if X.shape != (self.num_teachers, self.effective_dim_p):
            raise ValueError(
                f"Expected teacher_deltas shape {(self.num_teachers, self.effective_dim_p)}, got {X.shape}"
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("teacher_deltas contains non-finite entries")
        cert, w = self.certify_cut(reachability_masks, allow_public_teachers=allow_pub)
        if fc_collapse and cert.collapse_detected:
            raise RuntimeError(
                "Input-Private Generational Firewall FAIL-CLOSED: reachability collapse (C == 1) "
                "detected — a shared private upstream trunk touches all private teachers."
            )

        # Overflow/underflow-safe trust-region ball clipping certified strictly <= R in exact Fraction (A05/R3A-09)
        X_clip = _clip_rows_l2_safe(X, self.trust_radius_R)

        # Fail closed on non-finite certificate metrics or private noise scale BEFORE sampling (R3A-10, R4A-08)
        if not (
            math.isfinite(cert.optimal_shrinkage_gain_a)
            and math.isfinite(cert.affine_minimax_rms_over_R)
            and math.isfinite(cert.single_checkpoint_rms_floor_over_R)
        ):
            raise ValueError("Generation firewall certificate contains non-finite numeric fields (R4A-08)")
        if not cert.all_teachers_public:
            if not math.isfinite(cert.noise_std_per_coord) or cert.noise_std_per_coord <= 0.0:
                raise ValueError(
                    f"Private fusion noise_std_per_coord is not representable in float64: "
                    f"{cert.noise_std_per_coord!r} (R={self.trust_radius_R}, C={cert.fractional_cover_C}, mu={self.target_mu})"
                )

        # Inward-rounded normalized weights lam_i <= w_i / C so per-source sum never exceeds 1/C (R3A-09)
        c_q = Fraction(cert.fractional_cover_C)
        lam = np.empty_like(w, dtype=np.float64)
        for idx in range(w.size):
            wi = float(w[idx])
            li = wi / cert.fractional_cover_C
            wi_q = Fraction(wi)
            while li > 0.0 and (Fraction(li) * c_q) > wi_q:
                li = math.nextafter(li, 0.0)
            lam[idx] = li
        weighted_mean = lam @ X_clip
        gen = rng if rng is not None else np.random.default_rng()
        if cert.noise_std_per_coord > 0.0:
            noisy = weighted_mean + gen.normal(0.0, cert.noise_std_per_coord, size=self.effective_dim_p)
        else:
            noisy = weighted_mean.copy()
        fused = noisy if unb else (cert.optimal_shrinkage_gain_a * noisy)
        if not np.all(np.isfinite(fused)):
            raise ValueError("Private fusion produced non-finite output vector (R3A-10)")
        return GenerationalFusionRelease(fused_delta=fused, cert=cert, packing_weights=w)


class LinearPortGenerationTransporter:
    """Linear feature-port transporter phi' = T phi across trunk generations (V10-D10, CT3 #4).

    Transforms sufficient-statistic ledgers ``(n, sum x_i, sum x_i x_i^T, sum x_i y_i^T)``
    from Generation ``n`` (feature dim ``d_old``) to Generation ``n + 1`` (feature dim ``d_new``):
      - ``transport_integer_ledger`` & ``transport_exact_rational_statistics`` guarantee **bit-exact
        ``Hot == Cold``** (``DelSHA == 0``) via exact integer / rational arithmetic.
      - ``transport_statistics`` performs fast ``float64`` linear algebra subject to standard
        IEEE-754 floating-point forward rounding error ``O(eps_mach * cond)``.
    """

    def __init__(self, transport_matrix_T: object) -> None:
        if isinstance(transport_matrix_T, np.ma.MaskedArray):
            raise ValueError("transport_matrix_T must not be a MaskedArray")
        # Preserve exact rational coefficients BEFORE float64 view (fixes A15 & R2B-F02!)
        self._T_frac: Optional[List[List[Fraction]]] = None
        if isinstance(transport_matrix_T, np.ndarray) and np.issubdtype(transport_matrix_T.dtype, np.floating):
            _reject_nested_bools(transport_matrix_T, "transport_matrix_T")
            T = np.asarray(transport_matrix_T, dtype=np.float64)
            if T.ndim != 2 or T.shape[0] == 0 or T.shape[1] == 0:
                raise ValueError(f"transport_matrix_T must be non-empty 2D, got {T.shape}")
            if not np.all(np.isfinite(T)):
                raise ValueError("transport_matrix_T contains non-finite values")
            self.T = np.ascontiguousarray(T, dtype=np.float64)
            self.d_new, self.d_old = self.T.shape
        else:
            t_frac = _to_exact_fraction_2d(transport_matrix_T, "transport_matrix_T")
            self._T_frac = t_frac
            self.d_new = len(t_frac)
            self.d_old = len(t_frac[0])
            T = np.array([[_fraction_to_float_safe(q) for q in row] for row in t_frac], dtype=np.float64)
            if not np.all(np.isfinite(T)):
                raise ValueError("transport_matrix_T contains values overflowing float64")
            self.T = np.ascontiguousarray(T, dtype=np.float64)

    def _get_T_frac(self) -> List[List[Fraction]]:
        if self._T_frac is None:
            self._T_frac = [[Fraction(float(self.T[r, c])) for c in range(self.d_old)] for r in range(self.d_new)]
        return self._T_frac

    def transport_statistics(
        self,
        count: int,
        sum_x: np.ndarray,
        sum_xxT: Optional[np.ndarray] = None,
        sum_xyT: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """Transport live sufficient statistics in float64 (subject to IEEE-754 rounding; use exact paths for DelSHA == 0)."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}")
        _reject_byte_like(sum_x, "sum_x")
        _reject_nested_bools(sum_x, "sum_x")
        sx = np.asarray(sum_x, dtype=np.float64)
        if sx.shape != (self.d_old,):
            raise ValueError(f"Expected sum_x shape ({self.d_old},), got {sx.shape}")
        if not np.all(np.isfinite(sx)):
            raise ValueError("sum_x contains non-finite values")
        sx_new = self.T @ sx
        if not np.all(np.isfinite(sx_new)):
            raise ValueError("sum_x_new overflowed to non-finite values in float64 transport")
        out: Dict[str, object] = {
            "count": count,
            "sum_x_new": sx_new,
        }
        if sum_xxT is not None:
            _reject_byte_like(sum_xxT, "sum_xxT")
            _reject_nested_bools(sum_xxT, "sum_xxT")
            G = np.asarray(sum_xxT, dtype=np.float64)
            if G.shape != (self.d_old, self.d_old):
                raise ValueError(f"Expected sum_xxT shape ({self.d_old}, {self.d_old}), got {G.shape}")
            if not np.all(np.isfinite(G)):
                raise ValueError("sum_xxT contains non-finite values")
            g_new = self.T @ G @ self.T.T
            if not np.all(np.isfinite(g_new)):
                raise ValueError("sum_xxT_new overflowed to non-finite values in float64 transport")
            out["sum_xxT_new"] = g_new
        if sum_xyT is not None:
            _reject_byte_like(sum_xyT, "sum_xyT")
            _reject_nested_bools(sum_xyT, "sum_xyT")
            Cxy = np.asarray(sum_xyT, dtype=np.float64)
            if Cxy.ndim != 2 or Cxy.shape[0] != self.d_old:
                raise ValueError(f"Expected sum_xyT first dim {self.d_old}, got {Cxy.shape}")
            if not np.all(np.isfinite(Cxy)):
                raise ValueError("sum_xyT contains non-finite values")
            cxy_new = self.T @ Cxy
            if not np.all(np.isfinite(cxy_new)):
                raise ValueError("sum_xyT_new overflowed to non-finite values in float64 transport")
            out["sum_xyT_new"] = cxy_new
        return out

    def transport_exact_rational_statistics(
        self,
        count: int,
        sum_x: Sequence[object],
        sum_xxT: Optional[Sequence[Sequence[object]]] = None,
        sum_xyT: Optional[Sequence[Sequence[object]]] = None,
    ) -> object:
        """Exact rational (Fraction) port transport matching Lean V10D10 Rat linearity bit-for-bit (A15/R2B-F02).

        Uses exact preserved rational coefficients of ``T`` (never truncating ``Fraction`` or ``>2^53``
        integers to binary64).
        - When only ``(count, sum_x)`` are supplied, returns ``(sum_x_new_frac, sum_x_new_f64)``.
        - When ``sum_xxT`` and/or ``sum_xyT`` are also supplied, returns a dict containing exact
          ``Fraction`` matrices ``sum_x_new_frac``, ``sum_xxT_new_frac`` (``T G T^T``), and
          ``sum_xyT_new_frac`` (``T C_xy``) alongside their single-rounded ``float64`` views.
        """
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}")
        sx_q = _to_exact_fraction_1d(sum_x, self.d_old, "sum_x")
        T_q = self._get_T_frac()
        out_x_q: List[Fraction] = [
            sum((T_q[r][c] * sx_q[c] for c in range(self.d_old)), Fraction(0, 1))
            for r in range(self.d_new)
        ]
        out_x_f64 = np.array([_fraction_to_float_safe(q) for q in out_x_q], dtype=np.float64)
        if sum_xxT is None and sum_xyT is None:
            return out_x_q, out_x_f64

        res: Dict[str, object] = {
            "count": count,
            "sum_x_new_frac": out_x_q,
            "sum_x_new": out_x_f64,
        }
        if sum_xxT is not None:
            G_q = _to_exact_fraction_2d(sum_xxT, "sum_xxT")
            if len(G_q) != self.d_old or len(G_q[0]) != self.d_old:
                raise ValueError(f"Expected sum_xxT shape ({self.d_old}, {self.d_old}), got ({len(G_q)}, {len(G_q[0])})")
            # TG = T @ G, then TGT = TG @ T^T in exact Fraction arithmetic (Lean V10D10 transport_gram)
            TG_q = [
                [sum((T_q[r][k] * G_q[k][c] for k in range(self.d_old)), Fraction(0, 1)) for c in range(self.d_old)]
                for r in range(self.d_new)
            ]
            TGT_q = [
                [sum((TG_q[r][k] * T_q[c][k] for k in range(self.d_old)), Fraction(0, 1)) for c in range(self.d_new)]
                for r in range(self.d_new)
            ]
            res["sum_xxT_new_frac"] = TGT_q
            res["sum_xxT_new"] = np.array([[_fraction_to_float_safe(q) for q in row] for row in TGT_q], dtype=np.float64)
        if sum_xyT is not None:
            C_q = _to_exact_fraction_2d(sum_xyT, "sum_xyT")
            if len(C_q) != self.d_old:
                raise ValueError(f"Expected sum_xyT first dim {self.d_old}, got {len(C_q)}")
            k_cols = len(C_q[0])
            TC_q = [
                [sum((T_q[r][k] * C_q[k][c] for k in range(self.d_old)), Fraction(0, 1)) for c in range(k_cols)]
                for r in range(self.d_new)
            ]
            res["sum_xyT_new_frac"] = TC_q
            res["sum_xyT_new"] = np.array([[_fraction_to_float_safe(q) for q in row] for row in TC_q], dtype=np.float64)
        return res

    @staticmethod
    def transport_integer_ledger(
        T_int: object,
        sum_z_int: object,
    ) -> Tuple[np.ndarray, str]:
        """Bit-exact overflow-free integer port transport returning (sum_z_new, canonical_sha256).

        Rejects MaskedArray, boolean, byte-buffer, and floating-point inputs, uses an overflow-certified ``int64``
        fast path when ``d_old * max(|T|) * max(|z|) < 2^62``, and automatically falls back to exact
        arbitrary-precision Python integer arithmetic with identical canonical binary-framed SHA-256.
        """
        if isinstance(T_int, np.ma.MaskedArray) or isinstance(sum_z_int, np.ma.MaskedArray):
            raise ValueError("Integer port transport rejects MaskedArray inputs")
        if (
            isinstance(T_int, np.ndarray)
            and isinstance(sum_z_int, np.ndarray)
            and T_int.dtype != np.bool_
            and sum_z_int.dtype != np.bool_
            and np.issubdtype(T_int.dtype, np.integer)
            and np.issubdtype(sum_z_int.dtype, np.integer)
        ):
            if T_int.ndim != 2 or sum_z_int.ndim != 1 or T_int.shape[0] == 0 or T_int.shape[1] == 0:
                raise ValueError(
                    f"Incompatible shapes for integer port transport: {T_int.shape} vs {sum_z_int.shape}"
                )
            if T_int.shape[1] != sum_z_int.shape[0]:
                raise ValueError(
                    f"Incompatible shapes for integer port transport: {T_int.shape} vs {sum_z_int.shape}"
                )
            d_new, d_old = T_int.shape
            t_max = max(abs(int(np.min(T_int))), abs(int(np.max(T_int))))
            z_max = max(abs(int(np.min(sum_z_int))), abs(int(np.max(sum_z_int))))
            if d_old * t_max * z_max < (1 << 62):
                out_i64 = T_int.astype(np.int64, copy=False) @ sum_z_int.astype(np.int64, copy=False)
                return out_i64, _hash_integer_ledger(d_new, [int(v) for v in out_i64])

        # Arbitrary-precision exact integer path: inspect raw Python elements BEFORE NumPy upcasting
        t_rows_raw = T_int.tolist() if isinstance(T_int, np.ndarray) else T_int
        z_raw = sum_z_int.tolist() if isinstance(sum_z_int, np.ndarray) else sum_z_int
        if isinstance(t_rows_raw, (str, bytes, bytearray, memoryview)) or isinstance(
            z_raw, (str, bytes, bytearray, memoryview)
        ):
            raise ValueError("Integer port transport rejects string/bytes/bytearray inputs")
        try:
            t_rows_list = list(t_rows_raw)  # type: ignore[arg-type]
            z_list = list(z_raw)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ValueError("T_int must be 2D and sum_z_int must be 1D sequences of integers") from exc
        if len(t_rows_list) == 0 or len(z_list) == 0:
            raise ValueError("T_int and sum_z_int must be non-empty")
        z_py = [_require_exact_int_scalar(v, "sum_z_int") for v in z_list]
        d_old = len(z_py)
        d_new = len(t_rows_list)
        out_py: List[int] = []
        for row in t_rows_list:
            if isinstance(row, (str, bytes, bytearray, memoryview)):
                raise ValueError("T_int rows must be integer sequences")
            try:
                row_items = list(row)
            except TypeError as exc:
                raise ValueError("T_int must be a 2D sequence of integers") from exc
            if len(row_items) != d_old:
                raise ValueError(f"Incompatible row length {len(row_items)} vs vector length {d_old}")
            row_py = [_require_exact_int_scalar(v, "T_int") for v in row_items]
            out_py.append(sum(ti * zj for ti, zj in zip(row_py, z_py)))

        digest = _hash_integer_ledger(d_new, out_py)
        i64_min, i64_max = -(1 << 63), (1 << 63) - 1
        if all(i64_min <= v <= i64_max for v in out_py):
            out_arr = np.array(out_py, dtype=np.int64)
        else:
            out_arr = np.array(out_py, dtype=object)
        return out_arr, digest


@dataclass(frozen=True)
class CompilationFeasibilityReport:
    """Exact V10-D04 clocked-stripe affine Gaussian minimax compilation audit."""

    skill_dim_n: int
    effective_bandwidth_B: int
    signal_S: float
    minimax_relative_mse: float
    minimax_relative_rms: float
    feasible_at_target_eta: bool
    required_min_mu_at_target_eta: float


def _sqrt_ratio_rne_float(num: int, den: int) -> float:
    """Return correctly rounded (IEEE-754 RNE) binary64 sqrt(num / den) without intermediate float underflow."""
    if num <= 0:
        return 0.0
    if den <= 0:
        raise ValueError("Denominator must be positive")
    q = Fraction(num, den)
    e = (num.bit_length() - den.bit_length()) // 2
    if e < -1076:
        return 0.0
    if e > 1025:
        return math.inf
    r_scaled = Fraction(num, den << (2 * e)) if e >= 0 else Fraction(num << (-2 * e), den)
    m = math.sqrt(float(r_scaled))
    try:
        x = math.ldexp(m, e)
    except OverflowError:
        x = math.inf

    def _sq_cmp(fv: float) -> int:
        if not math.isfinite(fv):
            return 1
        fq = Fraction(fv)
        sq = fq * fq
        if sq < q:
            return -1
        if sq > q:
            return 1
        return 0

    c0 = _sq_cmp(x)
    if c0 == 0:
        return x
    if c0 < 0:
        lo = x
        hi = math.nextafter(lo, math.inf)
        while math.isfinite(hi) and _sq_cmp(hi) < 0:
            lo = hi
            hi = math.nextafter(lo, math.inf)
    else:
        hi = x
        lo = math.nextafter(hi, 0.0) if hi > 0.0 else 0.0
        while lo > 0.0 and _sq_cmp(lo) > 0:
            hi = lo
            lo = math.nextafter(hi, 0.0)

    if not math.isfinite(hi):
        mid_max = Fraction(sys.float_info.max) + Fraction(1 << (1023 - 53), 1)
        return math.inf if q >= mid_max * mid_max else lo
    if _sq_cmp(lo) == 0:
        return lo
    if _sq_cmp(hi) == 0:
        return hi
    mid = (Fraction(lo) + Fraction(hi)) / 2
    mid_sq = mid * mid
    if q < mid_sq:
        return lo
    if q > mid_sq:
        return hi
    lo_bits = struct.unpack(">Q", struct.pack(">d", lo))[0]
    return lo if (lo_bits & 1) == 0 else hi


class CompilationFeasibilityCertifier:
    """Quantitative Compilation Theorem certifier (V10-D04, cross-audit Part V).

    Computes the exact affine Gaussian minimax relative MSE for clocked-stripe compilers
    without catastrophic cancellation:
        MSE_rel = ((n - B) * S + n^2) / (n * (S + n)),
    where ``B = min(n, qK, w, p)`` is the effective compiler stripe bandwidth and
    ``S = (N * mu * alignment / kappa)^2`` (in normalized cohort signal units).

    Separates compilable low-rank multi-step programs (``n = 1``, e.g. ``0.7812%`` RMS on
    8,192 records at ``mu = 1, rho = 1/64``) from orthogonal striped programs (``n = 4096``,
    hitting ``20.0%`` MSE / ``44.72%`` RMS at identical ``N, mu, rho``).
    """

    @staticmethod
    def evaluate_clocked_stripe(
        skill_dim_n: int,
        cohort_size_N: int,
        mu: float,
        alignment_rho: float,
        compiler_capacity_qK: Optional[int] = None,
        width_w: Optional[int] = None,
        port_dim_p: Optional[int] = None,
        target_eta_rms: float = 0.01,
        kappa: float = 1.0,
    ) -> CompilationFeasibilityReport:
        """Evaluate exact cancellation-free V10-D04 affine Gaussian minimax relative MSE & minimum mu."""
        n = _require_pos_int(skill_dim_n, "skill_dim_n")
        N = _require_pos_int(cohort_size_N, "cohort_size_N")
        m = _require_pos_float(mu, "mu")
        rho = _require_pos_float(alignment_rho, "alignment_rho")
        kap = _require_pos_float(kappa, "kappa")
        eta = _require_unit_open_float(target_eta_rms, "target_eta_rms")

        caps = [n]
        for opt, nm in ((compiler_capacity_qK, "compiler_capacity_qK"), (width_w, "width_w"), (port_dim_p, "port_dim_p")):
            if opt is not None:
                caps.append(_require_pos_int(opt, nm))
        B = min(caps)

        # Exact rational computation prevents planetary-scale S + n cancellation (C01-23 / C03-14 / C04-03)
        n_q = Fraction(n, 1)
        B_q = Fraction(B, 1)
        N_q = Fraction(N, 1)
        m_q = Fraction(m)
        rho_q = Fraction(rho)
        kap_q = Fraction(kap)
        eta_q = Fraction(eta)

        amp_q = (N_q * m_q * rho_q) / kap_q
        S_q = amp_q * amp_q
        mse_q = ((n_q - B_q) * S_q + n_q * n_q) / (n_q * (S_q + n_q))
        eta_sq_q = eta_q * eta_q
        feasible = mse_q <= eta_sq_q

        mse = float(mse_q)
        # Correctly rounded binary64 sqrt(mse_q) directly from exact rational without intermediate underflow (W5-01-S01-F03)
        rms = _sqrt_ratio_rne_float(mse_q.numerator, mse_q.denominator)
        try:
            S_val = float(S_q)
        except OverflowError:
            S_val = math.inf

        # Denominator d_q = n * eta^2 - (n - B) = B - n * (1 - eta^2)
        denom_q = n_q * eta_sq_q - (n_q - B_q)
        if denom_q <= 0:
            mu_req = float("inf")
        else:
            s_req_q = (n_q * n_q * (Fraction(1, 1) - eta_sq_q)) / denom_q
            # Exact rational squared threshold eliminates float underflow & planetary OverflowError (`W2-02-S06-F07`)!
            mu_req_sq_q = s_req_q * ((kap_q / (N_q * rho_q)) ** 2)
            mu_req = _sqrt_ratio_ceil_float(mu_req_sq_q.numerator, mu_req_sq_q.denominator)
            if math.isfinite(mu_req):
                factor_q = (N_q * rho_q) / kap_q

                def _is_mu_feasible(mu_cand: float) -> bool:
                    if not math.isfinite(mu_cand) or mu_cand <= 0.0:
                        return False
                    s_c = (factor_q * Fraction(mu_cand)) ** 2
                    return ((n_q - B_q) * s_c + n_q * n_q) <= eta_sq_q * n_q * (s_c + n_q)

                while math.isfinite(mu_req) and not _is_mu_feasible(mu_req):
                    mu_req = math.nextafter(mu_req, math.inf)
                while mu_req > 0.0:
                    prev = math.nextafter(mu_req, 0.0)
                    if prev > 0.0 and _is_mu_feasible(prev):
                        mu_req = prev
                    else:
                        break

        return CompilationFeasibilityReport(
            skill_dim_n=n,
            effective_bandwidth_B=B,
            signal_S=S_val,
            minimax_relative_mse=mse,
            minimax_relative_rms=rms,
            feasible_at_target_eta=feasible,
            required_min_mu_at_target_eta=mu_req,
        )

    @staticmethod
    def planetary_raw_capacity_bound(
        cohort_size_N: int,
        mu: float,
        alignment_rho: float = 0.1,
        kappa: float = 1.0,
    ) -> float:
        """Raw private signal capacity S_raw = (N * mu * rho / kappa)^2 (V10-D04, overflow-safe)."""
        N = _require_pos_int(cohort_size_N, "cohort_size_N")
        m = _require_pos_float(mu, "mu")
        rho = _require_pos_float(alignment_rho, "alignment_rho")
        kap = _require_pos_float(kappa, "kappa")
        try:
            q = (Fraction(N, 1) * Fraction(m) * Fraction(rho)) / Fraction(kap)
            return float(q * q)
        except OverflowError:
            return math.inf


__all__ = [
    "CompilationFeasibilityCertifier",
    "CompilationFeasibilityReport",
    "FractionalCoverGenerationalFirewall",
    "GenerationalFirewallCert",
    "GenerationalFusionRelease",
    "LinearPortGenerationTransporter",
]
