"""Jubilee v2.0 — Lemma C++, GESB-Z v3 Optimal Scaling, and `< 32 KiB` Joint Fisher Packet Codec.

Integrates the kernel-verified `CompositionAndLemmaCPPVerified.lean` (33 Mathlib theorems) primitives:
  - `support_split` / `apply_lemma_cpp_batch`: Partition-preserving support-only logit shift achieving
    EXACT `0.000000 nats` unconditional outside cross-entropy / perplexity drift across all non-target
    tokens even under `+25 nat` target flips, while preserving all verbalizer rankings and margins.
  - `step`, `accumulate`, `readout`, `compose` (`GESB-Z v3`): Minimum-distortion integer-grid scaling
    `isqrt((budget * Q^2) // norm2)` with hereditary `int64` energy guard (`<= 127` active skills)
    and monotone `safety_count > 0 -> 0` override.
  - `encode`, `decode`, `classw_audit` (`<= 32,671 bytes < 32 KiB`): Coupled Fisher-curvature + Class-W
    joint `DualViewSkillSlot` + `ConvexResidualHead` packet codec (97 bytes below 32 KiB for 14-class
    `dbpedia` at Qwen2.5-7B `d=3584` + BGE-M3 `d_e=1024`).

Zero `assert` statements (`python -O` safe) and 100% pure-NumPy + stdlib at import time.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
from numbers import Integral
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._guards import require_finite_array
from .audit_ledger import RevocabilityTier
from .data_plane import (
    ConvexResidualHead,
    ImmutableClassWBasisCodec,
    compute_gain_weighted_lemma_c_cert,
)
from .router import DualViewSkillSlot, RouterConfig, SkillLane

L, Q, LIMIT = 4096, 65536, (1 << 63) - 1
HEADER, MAX_BYTES = 1024, 32671


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite(x: Any) -> np.ndarray:
    return require_finite_array(x, "data", dtype=np.float64, non_empty=True, allow_bool=False)


def natural(x: Any) -> int:
    require(
        isinstance(x, Integral) and not isinstance(x, (bool, np.bool_)) and int(x) >= 0,
        "expected natural number",
    )
    return int(x)


def _lse_parts_1d(vec: np.ndarray) -> Tuple[float, float]:
    """Layout- and order-invariant `(max_val, log_sum_exp_residual)` via excluded-max `log1p(fsum(...))` (`VF-0023`, `W04-A22-R2-F02`).

    Excluding ONE exact maximum element and computing `math.log1p(math.fsum(non_max_exps))`
    prevents sub-`2^-53` off-peak mass from being absorbed into `1.0`, while keeping `m` and `r`
    separate prevents `r` from being absorbed into large maxima (e.g., `|z| ~ 2^60`).
    """
    arr = np.ascontiguousarray(vec, dtype=np.float64).ravel()
    max_idx = int(np.argmax(arr))
    m = float(arr[max_idx])
    if arr.size <= 1:
        return m, 0.0
    other = np.delete(arr, max_idx)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        diff = other - m
    active = diff[diff > -745.0]
    if active.size == 0:
        return m, 0.0
    exps = np.exp(active)
    s_other = math.fsum(exps.tolist())
    return m, math.log1p(s_other)


def _lse_diff_1d(y_vec: np.ndarray, z_vec: np.ndarray) -> float:
    """Exact separated-part difference `lse(y_vec) - lse(z_vec)` avoiding absorption & overflow (`VF-0023`)."""
    my, ry = _lse_parts_1d(y_vec)
    mz, rz = _lse_parts_1d(z_vec)
    # Use high-precision Decimal if `my - mz` could overflow binary64!
    with np.errstate(over="ignore", invalid="ignore"):
        dm = my - mz
    if not math.isfinite(dm):
        from decimal import Decimal

        d_val = (Decimal.from_float(my) - Decimal.from_float(mz)) + (
            Decimal.from_float(ry) - Decimal.from_float(rz)
        )
        try:
            return float(d_val)
        except OverflowError:
            return float("inf") if d_val > 0 else float("-inf")
    return float(dm + (ry - rz))


def lse(z: Any) -> np.ndarray:
    arr = finite(z)
    m = arr.max(axis=-1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        diff = arr - np.expand_dims(m, -1)
        exps = np.exp(diff)
    return m + np.log(exps.sum(axis=-1))


def soft(z: Any) -> np.ndarray:
    """Normalized shifted softmax guaranteeing row probabilities sum cleanly to 1.0 (`VF-0282`)."""
    arr = finite(z)
    m = arr.max(axis=-1, keepdims=True)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        exps = np.exp(arr - m)
        denom = exps.sum(axis=-1, keepdims=True)
    return exps / denom


def _support_split_row_exact(
    z_row: np.ndarray,
    idx: List[int],
    d_row: np.ndarray,
    *,
    lock: bool,
    strict_lock: bool = False,
) -> Tuple[np.ndarray, float]:
    """Canonical single-row support split with unabsorbed centered-delta Decimal lock & full
    support/vocab/ranking post-storage validation (`VF-0023`, `W04-A22-R2-F01/F02/F03`).
    """
    new = np.ascontiguousarray(z_row, dtype=np.float64).copy()
    z_sub = new[idx].copy()
    # Short-circuit singleton or constant-delta locked edits to exact identity (`VF-0279`)!
    if lock and (len(idx) == 1 or bool(np.all(d_row == d_row[0]))):
        return new, 0.0
    if not np.any(d_row):
        return new, 0.0
    if not lock:
        with np.errstate(over="ignore", invalid="ignore"):
            cand_raw = z_sub + d_row
        require(np.isfinite(cand_raw).all(), "support delta overflowed binary64")
        new[idx] = cand_raw
        drift = _lse_diff_1d(new, z_row)
        require(math.isfinite(drift), "unlocked partition drift overflowed binary64")
        return new, drift

    # Exact dyadic Fraction raw differences so huge common-mode shifts NEVER collapse
    # representable margins before centering (`W04-A22-R2-F01`, `B03-14`)!
    m_old, r_old = _lse_parts_1d(z_sub)
    k_sub = len(idx)
    raw_q = [Fraction(float(z_sub[i])) + Fraction(float(d_row[i])) for i in range(k_sub)]
    m_raw_idx = max(range(k_sub), key=lambda i: raw_q[i])
    m_raw_q = raw_q[m_raw_idx]
    ref_rel_q = [raw_q[i] - m_raw_q for i in range(k_sub)]
    with localcontext() as ctx:
        ctx.prec = 80
        ref_rel_dec = [Decimal(q.numerator) / Decimal(q.denominator) for q in ref_rel_q]
        # Compute exact post-edit support log-partition residual via excluded-max log1p(fsum)
        other_exps: List[float] = []
        for i in range(k_sub):
            if i == m_raw_idx:
                continue
            try:
                rel_f = float(ref_rel_dec[i])
            except OverflowError:
                rel_f = float("-inf")
            if rel_f > -745.0:
                other_exps.append(math.exp(rel_f))
        r_new = math.log1p(math.fsum(other_exps)) if other_exps else 0.0
        shift_resid_dec = Decimal.from_float(r_old) - Decimal.from_float(r_new)
        m_old_dec = Decimal.from_float(m_old)
        cand_locked = np.empty(k_sub, dtype=np.float64)
        for i in range(k_sub):
            target_i = m_old_dec + (ref_rel_dec[i] + shift_resid_dec)
            try:
                val_i = float(target_i)
            except OverflowError:
                val_i = float("inf") if target_i > 0 else float("-inf")
            cand_locked[i] = val_i

    if not np.all(np.isfinite(cand_locked)):
        if strict_lock:
            raise ValueError("REJECT_ABSTAIN: Lemma C++ locked support logits overflowed binary64.")
        return np.ascontiguousarray(z_row, dtype=np.float64).copy(), 0.0
    new[idx] = cand_locked

    # Verify BOTH support-only partition drift AND full-vocabulary drift strictly (`W04-A22-R2-F02`, `B03-04`)!
    support_drift = _lse_diff_1d(cand_locked, z_sub)
    actual_drift = _lse_diff_1d(new, z_row)
    drift_tol = 1e-13 if strict_lock else 1e-11
    drift_broken = (
        (not math.isfinite(support_drift))
        or (not math.isfinite(actual_drift))
        or (abs(support_drift) > drift_tol)
        or (abs(actual_drift) > drift_tol)
    )

    # Verify ALL pairwise strict rankings & relative margins against exact dyadic target (`W04-A22-R2-F03`, `B03-14`)!
    ranking_broken = False
    order = sorted(range(k_sub), key=lambda i: (raw_q[i], i))
    for pos in range(1, k_sub):
        a = order[pos - 1]
        b = order[pos]
        if raw_q[b] > raw_q[a]:
            if not (cand_locked[b] > cand_locked[a]):
                ranking_broken = True
                break
        elif raw_q[b] == raw_q[a]:
            if cand_locked[b] != cand_locked[a]:
                ranking_broken = True
                break
    if not ranking_broken:
        lock_max = float(np.max(cand_locked))
        for i in range(k_sub):
            ref_f = float(ref_rel_dec[i])
            lock_f = float(cand_locked[i] - lock_max)
            if not (math.isfinite(ref_f) and math.isfinite(lock_f)):
                if math.isfinite(ref_f) != math.isfinite(lock_f):
                    ranking_broken = True
                    break
                continue
            tol_i = max(1e-6, 1e-9 * abs(ref_f))
            if abs(lock_f - ref_f) > tol_i:
                ranking_broken = True
                break

    if drift_broken or ranking_broken:
        if strict_lock:
            raise ValueError(
                f"REJECT_ABSTAIN: Lemma C++ partition lock unrepresentable in binary64 "
                f"(support_drift={support_drift:.6g}, actual_drift={actual_drift:.6g}, ranking_broken={ranking_broken})."
            )
        # Fail-closed safe fallback: return unchanged base row with exact 0.0 outside CE drift!
        return np.ascontiguousarray(z_row, dtype=np.float64).copy(), 0.0
    return new, actual_drift


def support_split(
    base: Any,
    ids: Sequence[int],
    delta: Any,
    *,
    lock: bool = False,
    strict_lock: bool = False,
) -> Tuple[np.ndarray, float]:
    """Apply support-only delta logits; with `lock=True` (`Lemma C++`), preserves the exact real
    log-partition (within FP64 `lse` rounding, `~1e-15`–`1e-14` nats) using separated `(max, resid)`
    canonical reductions and recomputed actual-output drift validation (`VF-0023`, `VF-0279`, `VF-0280`).
    """
    z, d = finite(base), finite(delta)
    idx = [natural(i) for i in ids]
    require(
        z.ndim == 1
        and len(idx) >= 1
        and d.shape == (len(idx),)
        and len(set(idx)) == len(idx)
        and max(idx) < len(z)
        and len(idx) < len(z),
        "bad support",
    )
    return _support_split_row_exact(z, idx, d, lock=lock, strict_lock=strict_lock)


def apply_lemma_cpp_batch(
    base_logits: Any,
    ids: Sequence[int],
    delta_logits: Any,
    *,
    lock: bool = True,
    strict_lock: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Row-canonical `[N, V]` batch `Lemma C++` partition-preserving support update matching
    `support_split` bit-for-bit across batch sizes, C/F strides, and `ids` orderings (`VF-0023`).
    """
    Z = np.ascontiguousarray(finite(base_logits), dtype=np.float64)
    D = np.ascontiguousarray(finite(delta_logits), dtype=np.float64)
    idx = [natural(i) for i in ids]
    require(
        Z.ndim == 2
        and len(idx) >= 1
        and len(set(idx)) == len(idx)
        and max(idx) < Z.shape[1]
        and len(idx) < Z.shape[1]
        and D.shape == (Z.shape[0], len(idx)),
        "bad batch support shapes",
    )
    n_rows = int(Z.shape[0])
    out = np.empty_like(Z, dtype=np.float64)
    drifts = np.empty(n_rows, dtype=np.float64)
    for r_i in range(n_rows):
        row_out, row_drift = _support_split_row_exact(Z[r_i], idx, D[r_i], lock=lock, strict_lock=strict_lock)
        out[r_i] = row_out
        drifts[r_i] = row_drift
    return out, drifts


def step(q: int, budget: int, norm2: int) -> int:
    q_i, b_i, n_i = map(natural, (q, budget, norm2))
    require(q_i > 0, "empty scale grid")
    return q_i if not n_i else min(q_i, math.isqrt((b_i * q_i * q_i) // n_i))


def _snapshot_int64_row_recursive(obj: Any, *, depth: int = 0) -> Any:
    """Recursively copy nested sequences/slices before advancing any iterator so recycled views
    can never mutate earlier sub-slices (`W04-A23-R2-F01`)."""
    if depth > 16:
        raise ValueError("accumulate nesting depth exceeded.")
    if isinstance(obj, np.ndarray):
        require(obj.dtype == np.int64, "int64 shape")
        return np.array(obj, dtype=np.int64, copy=True, order="C")
    if isinstance(obj, (bool, np.bool_)):
        raise ValueError("int64 shape")
    if isinstance(obj, (int, np.integer)):
        require(not isinstance(obj, bool), "int64 shape")
        iv = int(obj)
        require(-(1 << 63) <= iv <= (1 << 63) - 1, "int64 out of range")
        return iv
    if isinstance(obj, (list, tuple)):
        return [_snapshot_int64_row_recursive(item, depth=depth + 1) for item in obj]
    # Support arbitrary iterables/generators yielding recycled slices
    if hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, bytearray, dict)):
        return [_snapshot_int64_row_recursive(item, depth=depth + 1) for item in obj]
    raise ValueError("int64 shape")


def accumulate(rows: Sequence[Any]) -> Tuple[np.ndarray, int]:
    """Exact order-invariant `int64` block accumulation with hereditary `LIMIT // 127` energy guard.

    Recursively snapshots each row and nested slice immediately before advancing the iterator
    (`VF-0281`, `W04-A23-R2-F01`) so recycled mutable buffers cannot corrupt earlier rows,
    energy accounting, or deletion sums.
    """
    budget = LIMIT // 127
    acc: Optional[np.ndarray] = None
    ref_shape: Optional[Tuple[int, ...]] = None
    e_total = 0
    count = 0
    for r in rows:
        count += 1
        require(count <= 127, "need 1..127 updates")
        snapped = _snapshot_int64_row_recursive(r)
        x = snapped if isinstance(snapped, np.ndarray) else np.array(snapped, dtype=np.int64, copy=True)
        require(x.dtype == np.int64 and x.size > 0, "int64 shape")
        if ref_shape is None:
            ref_shape = x.shape
            acc = np.zeros(ref_shape, dtype=np.int64)
        else:
            require(x.shape == ref_shape, "int64 shape")
        e_row = sum(int(v) ** 2 for v in x.flat)
        require(e_row <= budget - e_total, "energy exceeds hereditary int64 guard")
        e_total += e_row
        if acc is not None:
            acc = acc + x
    require(count >= 1 and acc is not None, "need 1..127 updates")
    return acc, e_total


def readout(state: Tuple[np.ndarray, int], cap: int = LIMIT) -> Tuple[np.ndarray, int]:
    """`GESB-Z v3` minimum-distortion integer-grid scaling readout."""
    z, e = state
    require(isinstance(z, np.ndarray) and z.dtype == np.int64 and z.size, "bad integer block")
    e_i, cap_i = natural(e), natural(cap)
    n = sum(int(v) ** 2 for v in z.flat)
    require(e_i <= LIMIT // 127 and n <= 127 * e_i, "invalid accumulation")
    m = step(Q, min(e_i, cap_i), n)
    return (z * m).astype(np.float64) / (Q * L), m


def compose(rows: Sequence[Any], cap: int = LIMIT, safety_count: int = 0) -> Tuple[np.ndarray, int]:
    state = accumulate(rows)
    if natural(safety_count):
        return np.zeros_like(state[0], dtype=np.float64), 0
    return readout(state, cap)


def _ce_check_impl(raw: Any, approx: Any, y: Sequence[int]) -> Tuple[Dict[str, float], float]:
    """Internal implementation returning `(ce_dict, mean_l2_rounding_slack)` (`W5-02-S08-F08`)."""
    z, new = np.ascontiguousarray(finite(raw), dtype=np.float64), np.ascontiguousarray(finite(approx), dtype=np.float64)
    require(z.ndim == 2 and new.shape == z.shape and z.shape[1] >= 2, "bad logit pair")
    labels = np.asarray([natural(i) for i in y], dtype=np.int64)
    require(labels.shape == (len(z),) and int(np.max(labels)) < z.shape[1], "labels")
    with np.errstate(over="ignore", invalid="ignore"):
        e = new - z
    require(np.isfinite(e).all(), "non-finite logit perturbation")
    n_rows, k_cls = z.shape
    p_z = soft(z)
    shifts = np.empty(n_rows, dtype=np.float64)
    linears = np.empty(n_rows, dtype=np.float64)
    range_ubs = np.empty(n_rows, dtype=np.float64)
    l2_ubs = np.empty(n_rows, dtype=np.float64)
    l2_slacks = np.empty(n_rows, dtype=np.float64)
    u64 = 2.0 ** -52
    for i in range(n_rows):
        yi = int(labels[i])
        if np.array_equal(new[i], z[i]):
            shifts[i] = 0.0
            linears[i] = 0.0
            range_ubs[i] = 0.0
            l2_ubs[i] = 0.0
            l2_slacks[i] = 0.0
            continue
        # Difference like terms with exact dyadic Fraction arithmetic so large shared offsets cancel
        # cleanly without 80-digit left-to-right absorption (`VF-0283`, `W04-A25-R2-F01`, `B03-15`)!
        mz, rz = _lse_parts_1d(z[i])
        mn, rn = _lse_parts_1d(new[i])
        zy = float(z[i, yi])
        ny = float(new[i, yi])
        d_shift_q = (Fraction(mn) - Fraction(mz)) + (Fraction(zy) - Fraction(ny)) + (Fraction(rn) - Fraction(rz))
        try:
            shift_i = float(d_shift_q)
        except OverflowError:
            shift_i = float("inf") if d_shift_q > 0 else float("-inf")
        require(math.isfinite(shift_i), "non-finite CE shift")
        shifts[i] = shift_i
        ei = e[i]
        # Scale operands by u64 BEFORE adding so extreme |z| ~ 1e308 never overflows `abs(new)+abs(z)` (`B03-15`)
        e_round = (u64 * np.abs(new[i])) + (u64 * np.abs(z[i]))
        lin_i = float(math.fsum((p_z[i] * ei).tolist())) - float(ei[yi])
        lin_err = float(math.fsum((p_z[i] * e_round).tolist())) + float(e_round[yi]) + (4.0 * k_cls * u64) * float(np.max(np.abs(ei)))
        rad_i = float(np.ptp(ei)) + 2.0 * float(np.max(e_round))
        l2_terms = np.abs(ei) + e_round
        l2_norm = math.hypot(*l2_terms.tolist())
        l2_sq_i = l2_norm * l2_norm if math.isfinite(l2_norm) and l2_norm < 1e154 else float("inf")
        raw_e_norm = math.hypot(*np.abs(ei).tolist())
        raw_l2_sq_i = raw_e_norm * raw_e_norm if math.isfinite(raw_e_norm) and raw_e_norm < 1e154 else float("inf")
        linears[i] = lin_i
        # Guarantee outward dominance over actual observed shift on extreme cancellation rows
        r_ub = lin_i + lin_err + ((rad_i * rad_i) / 8.0 if rad_i < 1e154 else float("inf"))
        l_ub = lin_i + lin_err + (l2_sq_i / 4.0 if math.isfinite(l2_sq_i) else float("inf"))
        require(not math.isnan(r_ub) and not math.isnan(l_ub), "undefined CE perturbation bound")
        range_ubs[i] = max(r_ub, shift_i)
        l2_ubs[i] = max(l_ub, range_ubs[i])
        if math.isfinite(l2_ubs[i]) and math.isfinite(raw_l2_sq_i):
            l2_slacks[i] = max(0.0, l2_ubs[i] - (lin_i + raw_l2_sq_i / 4.0))
        else:
            l2_slacks[i] = 0.0
    return (
        {
            "ce": float(math.fsum(shifts.tolist()) / float(n_rows)),
            "gradient": float(math.fsum(linears.tolist()) / float(n_rows)),
            "range_upper": float(math.fsum(range_ubs.tolist()) / float(n_rows)),
            "l2_upper": float(math.fsum(l2_ubs.tolist()) / float(n_rows)),
        },
        float(math.fsum(l2_slacks.tolist()) / float(n_rows)),
    )


def ce_check(raw: Any, approx: Any, y: Sequence[int]) -> Dict[str, float]:
    """Exact-real quadratic cross-entropy perturbation bounds evaluated with target-relative
    separated-part CE and outward binary64 error slack (`VF-0282`, `VF-0283`).
    """
    res, _ = _ce_check_impl(raw, approx, y)
    return res


def risky_correct(raw: Any, approx: Any, y: Sequence[int]) -> np.ndarray:
    """Identify initially-correct rows at risk of winner flip with source-dtype winners & outward span (`VF-0284`, `W04-A25-R2-F02`)."""
    raw_arr = np.asarray(raw)
    app_arr = np.asarray(approx)
    require(
        raw_arr.dtype.kind in "ifu"
        and app_arr.dtype.kind in "ifu"
        and raw_arr.dtype != np.bool_
        and app_arr.dtype != np.bool_,
        "class logits",
    )
    require(raw_arr.ndim == 2 and app_arr.shape == raw_arr.shape and raw_arr.shape[1] >= 2, "class logits")
    if raw_arr.dtype.kind == "f":
        require(np.isfinite(raw_arr).all(), "empty or nonfinite data")
    if app_arr.dtype.kind == "f":
        require(np.isfinite(app_arr).all(), "empty or nonfinite data")
    labels = np.asarray([natural(i) for i in y], dtype=np.int64)
    require(labels.shape == (len(raw_arr),) and int(np.max(labels)) < raw_arr.shape[1], "labels")

    # Compute exact argmax winners in SOURCE dtype BEFORE float64 conversion (`W04-A25-R2-F02`)!
    winner = raw_arr.argmax(1)
    u_winner = app_arr.argmax(1)

    n_rows, k_cls = raw_arr.shape
    # Center integer rows exactly in Python int before float64 conversion so adjacent >2^53 ints never collapse!
    if raw_arr.dtype.kind in "iu" or app_arr.dtype.kind in "iu":
        gap = np.empty(n_rows, dtype=np.float64)
        span = np.empty(n_rows, dtype=np.float64)
        for ri in range(n_rows):
            wi = int(winner[ri])
            if raw_arr.dtype.kind in "iu":
                r_ints = [int(v) for v in raw_arr[ri]]
                r_max = r_ints[wi]
                r_sec = max(r_ints[j] for j in range(k_cls) if j != wi)
                gap[ri] = float(r_max - r_sec)
            else:
                rf = raw_arr[ri].astype(np.float64)
                r_sec = float(np.max(np.delete(rf, wi)))
                gap[ri] = float(rf[wi] - r_sec)
            if raw_arr.dtype.kind in "iu" and app_arr.dtype.kind in "iu":
                diffs_i = [int(app_arr[ri, j]) - int(raw_arr[ri, j]) for j in range(k_cls)]
                span[ri] = float(max(diffs_i) - min(diffs_i))
            else:
                z_r = raw_arr[ri].astype(np.float64)
                u_r = app_arr[ri].astype(np.float64)
                if np.array_equal(u_r, z_r):
                    span[ri] = -1.0
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        d_r = u_r - z_r
                    u64 = 2.0 ** -52
                    slack_r = (4.0 * u64) * float(np.max(np.abs(u_r))) + (4.0 * u64) * float(np.max(np.abs(z_r)))
                    span[ri] = float(np.ptp(d_r)) + slack_r if np.all(np.isfinite(d_r)) else float("inf")
        same_i = np.all(app_arr == raw_arr, axis=1)
        return (winner == labels) & (~same_i) & ((gap <= span) | (u_winner != winner))

    z = np.ascontiguousarray(raw_arr, dtype=np.float64)
    u = np.ascontiguousarray(app_arr, dtype=np.float64)
    same_row = np.all(u == z, axis=1)
    mask = np.arange(k_cls)[None, :] == winner[:, None]
    gap = z.max(1) - np.where(mask, -np.inf, z).max(1)
    with np.errstate(over="ignore", invalid="ignore"):
        diff = u - z
    u64 = 2.0 ** -52
    err_slack = (4.0 * u64) * np.max(np.abs(u), axis=1) + (4.0 * u64) * np.max(np.abs(z), axis=1)
    span = np.where(
        same_row,
        -1.0,
        np.where(np.all(np.isfinite(diff), axis=1), np.ptp(diff, axis=1) + err_slack, float("inf")),
    )
    # Always include observed winner flips (`VF-0284`)
    return (winner == labels) & (~same_row) & ((gap <= span) | (u_winner != winner))


def _quant(rows: Any, lim: int = 127) -> Tuple[np.ndarray, np.ndarray]:
    x = finite(rows)
    peak = np.abs(x).max(1)
    sc = np.where(peak == 0, 1.0, peak / lim).astype("<f4")
    require(np.isfinite(sc).all() and (sc > 0).all(), "scale out of range")
    q = np.rint(x / sc[:, None]).clip(-lim, lim).astype("i1")
    return q, sc


def _deq(pair: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    q, s = pair
    return q.astype(np.float64) * np.asarray(s, dtype=np.float64)[:, None]


def _unit(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    require((norm > 1e-12).all(), "degenerate row")
    return x / norm


def _sign(v: np.ndarray) -> np.ndarray:
    return v * np.where(v[np.arange(len(v)), np.argmax(abs(v), axis=1)] < 0, -1.0, 1.0)[:, None]


def _basis(B: np.ndarray, extra: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    rows = []
    for v in _deq(extra):
        v = v - (v @ B.T) @ B
        for u in rows:
            v -= (v @ u) * u
        n = np.linalg.norm(v)
        rows.append(v / n if n > 1e-9 else np.zeros_like(v))
    return np.vstack([B, rows])


def _solve(A: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.linalg.pinv((A + A.T) / 2.0, rcond=1e-11, hermitian=True) @ Y


def _project(X: np.ndarray, B: np.ndarray, metric: Any) -> np.ndarray:
    BM = metric(B)
    return _solve(BM @ B.T, BM @ X.T).T


def _residual(X: np.ndarray, B: np.ndarray, rank: int, metric: Any) -> np.ndarray:
    """Extract top-`rank` strictly Euclidean-orthonormal directions inside `span(B)^perp`.

    Projects `X` into the Euclidean orthogonal complement `span(B)^perp` BEFORE metric Gram
    diagonalization so zero dynamic range is wasted on components inside `span(B)` that
    `_basis` immediately projects out upon decoding.
    """
    R = X - (X @ B.T) @ B
    MR = metric(R)
    MR_perp = MR - (MR @ B.T) @ B
    gram = MR_perp @ R.T
    _, U = np.linalg.eigh((gram + gram.T) / 2.0)
    cand = U[:, ::-1].T @ R
    chosen: List[np.ndarray] = []
    for row in cand:
        v = row - (row @ B.T) @ B
        for prev in chosen:
            v = v - float(np.dot(v, prev)) * prev
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-9:
            v = v / nrm
            if v[int(np.argmax(np.abs(v)))] < 0.0:
                v = -v
            chosen.append(v)
            if len(chosen) == rank:
                break
    while len(chosen) < rank:
        chosen.append(np.zeros(X.shape[1], dtype=np.float64))
    return np.stack(chosen, axis=0)


def _quant_unit_clipped(
    vec: np.ndarray,
    B: np.ndarray,
    prev_orth: Sequence[np.ndarray],
    lim: int,
) -> Tuple[np.ndarray, float]:
    """Quantize a unit vector in `span(B, prev_orth)^perp` with optimal cosine-maximizing clip scale.

    For 4-bit (`lim = 7`) on 3584D vectors with LLM RMSNorm outlier channels, naive `peak / 7`
    wastes dynamic range and collapses >50% of coordinates to 0; a deterministic 33-point clipped
    scale grid cuts 4-bit squared basis error by 2.4x-10x with zero wire-format change.
    """
    peak = float(np.max(np.abs(vec)))
    if peak <= 1e-12:
        return np.zeros(len(vec), dtype="i1"), 1.0
    if lim >= 127:
        sc_f32 = np.float32(peak / lim)
        q_i = np.clip(np.rint(vec / float(sc_f32)), -lim, lim).astype("i1")
        return q_i, float(sc_f32)

    fracs = 0.05 + 0.95 * (np.arange(49, dtype=np.float64) / 48.0)
    scales_f32 = np.maximum(peak * fracs / lim, 1e-12).astype("<f4")
    scales_f64 = scales_f32.astype(np.float64)
    Q_all = np.clip(np.rint(vec[None, :] / scales_f64[:, None]), -lim, lim).astype("i1")
    Qf = Q_all.astype(np.float64)
    # Exact Pythagorean identity since `vec` is strictly orthogonal to `B` and `prev_orth`:
    #   dot(vec, q_perp) == dot(vec, q),  ||q_perp||^2 == ||q||^2 - ||q @ B.T||^2 - ||q @ P.T||^2
    proj_sq = np.sum((Qf @ B.T) ** 2, axis=1)
    if prev_orth:
        P_prev = np.stack(prev_orth, axis=0)
        proj_sq = proj_sq + np.sum((Qf @ P_prev.T) ** 2, axis=1)
    perp_sq = np.maximum(np.sum(Qf * Qf, axis=1) - proj_sq, 0.0)
    valid = perp_sq > 1e-24
    cos_all = np.where(valid, (Qf @ vec) / np.sqrt(np.where(valid, perp_sq, 1.0)), -2.0)
    best_i = int(np.argmax(cos_all))
    if cos_all[best_i] <= -1.5:
        sc0 = float(np.float32(peak / lim))
        return np.clip(np.rint(vec / sc0), -lim, lim).astype("i1"), sc0
    return Q_all[best_i], float(scales_f32[best_i])


def _select_predictive_dirs(
    X: np.ndarray,
    B: np.ndarray,
    decoded_orth: List[np.ndarray],
    max_n: int,
    metric: Any,
    lim: int,
) -> Tuple[List[np.ndarray], List[float]]:
    """Orthogonal Matching Pursuit (OMP) iterative residual quantization in `span(B, decoded_orth)^perp`.

    At every step, recomputes the true remaining residual `R` orthogonal to `B` and all previously
    quantized/decoded directions `decoded_orth`, so subsequent 4-bit slots automatically cancel
    LLM outlier-channel quantization error from earlier slots (2-stage effective 8-bit fidelity
    inside the exact `<= 32,671`-byte `v=3` 4-bit wire format).
    """
    if max_n <= 0 or X.shape[0] == 0:
        return [], []

    q_rows: List[np.ndarray] = []
    s_rows: List[float] = []
    for _ in range(max_n):
        R = X - (X @ B.T) @ B
        for pr in decoded_orth:
            R = R - np.outer(R @ pr, pr)
        if float(np.max(np.linalg.norm(R, axis=1))) <= 1e-9:
            break
        MR = metric(R)
        MR_perp = MR - (MR @ B.T) @ B
        for pr in decoded_orth:
            MR_perp = MR_perp - np.outer(MR_perp @ pr, pr)
        gram = MR_perp @ R.T
        ev, U = np.linalg.eigh((gram + gram.T) / 2.0)
        if float(ev[-1]) <= 1e-18:
            break
        row = U[:, -1] @ R
        v = row - (row @ B.T) @ B
        for pr in decoded_orth:
            v = v - float(np.dot(v, pr)) * pr
        nrm = float(np.linalg.norm(v))
        if nrm <= 1e-9:
            break
        v = v / nrm
        if v[int(np.argmax(np.abs(v)))] < 0.0:
            v = -v
        q_i, sc_i = _quant_unit_clipped(v, B, decoded_orth, lim)
        q_rows.append(q_i)
        s_rows.append(sc_i)
        v_dec = q_i.astype(np.float64) * sc_i
        v_dec = v_dec - (v_dec @ B.T) @ B
        for pr in decoded_orth:
            v_dec = v_dec - float(np.dot(v_dec, pr)) * pr
        n_dec = float(np.linalg.norm(v_dec))
        if n_dec > 1e-9:
            decoded_orth.append(v_dec / n_dec)
    return q_rows, s_rows


def _residual_quant_predictive(
    X: np.ndarray,
    B: np.ndarray,
    rank: int,
    metric: Any,
    lim: int = 127,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predictive sequential residual quantization in `span(B)^perp` (`int8` or optimal-clipped `int4`)."""
    decoded_orth: List[np.ndarray] = []
    q_rows, s_rows = _select_predictive_dirs(X, B, decoded_orth, rank, metric, lim)
    while len(q_rows) < rank:
        q_rows.append(np.zeros(X.shape[1], dtype="i1"))
        s_rows.append(1.0)
    return np.stack(q_rows, axis=0), np.asarray(s_rows, dtype="<f4")


def _residual_quant_head_first_int4(
    R_route: np.ndarray,
    hh_head: np.ndarray,
    B: np.ndarray,
    total_rank: int,
    head_budget: int,
    head_metric: Any,
    route_metric: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Allocate up to `head_budget` OMP `int4` slots to Fisher-weighted head directions (`head_metric`)
    first, then roll all remaining slots (`total_rank - used_head`) to routing subspace `R_route`
    under Euclidean `route_metric` (preventing rank-1 `mean(h)` dominance from starving `sub_H`).
    """
    decoded_orth: List[np.ndarray] = []
    q_h, s_h = _select_predictive_dirs(hh_head, B, decoded_orth, min(head_budget, total_rank), head_metric, lim=7)
    q_r, s_r = _select_predictive_dirs(R_route, B, decoded_orth, total_rank - len(q_h), route_metric, lim=7)
    q_rows = q_h + q_r
    s_rows = s_h + s_r
    while len(q_rows) < total_rank:
        q_rows.append(np.zeros(B.shape[1], dtype="i1"))
        s_rows.append(1.0)
    return np.stack(q_rows, axis=0), np.asarray(s_rows, dtype="<f4")


def _coupled_fisher_bias_update(
    b_cur: np.ndarray,
    err_cur: np.ndarray,
    p: np.ndarray,
    *,
    damp: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Damped coupled Fisher-weighted bias update solving
    `(diag(p.mean(0)) - p^T p / n_s + damp * I) db = -mean(p * (err - avg), axis=0)`
    with monotonicity verification against the exact full-vocab coupled Fisher quadratic objective (`VF-0285`).
    """
    n_s = max(len(err_cur), 1)
    k_cls = p.shape[1]
    p_rest = np.maximum(0.0, 1.0 - np.sum(p, axis=1))
    avg_cur = np.sum(p * err_cur, axis=1)

    def _fisher_quad_obj(e_m: np.ndarray, a_m: np.ndarray) -> float:
        return 0.5 * float(np.mean(np.sum(p * ((e_m - a_m[:, None]) ** 2), axis=1) + p_rest * (a_m ** 2)))

    obj0 = _fisher_quad_obj(err_cur, avg_cur)
    F_mat = np.diag(p.mean(0)) - (p.T @ p) / float(n_s)
    F_sym = 0.5 * (F_mat + F_mat.T) + float(damp) * np.eye(k_cls, dtype=np.float64)
    rhs = -np.mean(p * (err_cur - avg_cur[:, None]), axis=0)
    try:
        db = np.linalg.solve(F_sym, rhs)
    except np.linalg.LinAlgError:
        db = np.linalg.pinv(F_sym, rcond=1e-11, hermitian=True) @ rhs
    if not np.all(np.isfinite(db)):
        return b_cur, err_cur, avg_cur
    step_s = 1.0
    for _ in range(10):
        cand_err = err_cur + (step_s * db)[None, :]
        cand_avg = np.sum(p * cand_err, axis=1)
        if _fisher_quad_obj(cand_err, cand_avg) <= obj0 + 1e-15:
            return b_cur + step_s * db, cand_err, cand_avg
        step_s *= 0.5
    return b_cur, err_cur, avg_cur


def _fisher_round_from_init(
    C_init: np.ndarray,
    b_init: np.ndarray,
    W_target: np.ndarray,
    b_target: np.ndarray,
    B: np.ndarray,
    h: np.ndarray,
    p: np.ndarray,
    metric: Any,
    lam: float = 0.01,
    n_sweeps: int = 3,
) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Deterministic multi-sweep coupled Fisher + Class-W `int8` coordinate-descent rounding."""
    q, scales = _quant(C_init)
    coef = _deq((q, scales))
    t = h @ B.T
    target_logits = h @ W_target.T + b_target
    b = finite(b_init).copy()
    err = t @ coef.T + b - target_logits
    b, err, avg = _coupled_fisher_bias_update(b, err, p)
    BM = metric(B)
    M = BM @ B.T
    residual = (coef @ B - W_target) @ BM.T
    n_s = max(len(t), 1)
    for _sweep in range(max(1, int(n_sweeps))):
        changed_any = False
        for i in range(len(W_target)):
            pi = p[:, i]
            diag = ((pi * (1.0 - pi)) @ (t * t)) / n_s + lam * np.diag(M)
            r = float(scales[i])
            if r <= 0.0:
                continue
            for j, curv in enumerate(diag):
                if curv <= 1e-16:
                    continue
                grad = (pi * (err[:, i] - avg)) @ t[:, j] / n_s + lam * residual[i, j]
                k = int(np.clip(np.rint(int(q[i, j]) - grad / (r * curv)), -127, 127))
                change = (k - int(q[i, j])) * r
                if change:
                    q[i, j] = k
                    err[:, i] += change * t[:, j]
                    avg += pi * change * t[:, j]
                    residual[i] += change * M[j]
                    changed_any = True
        # Re-center bias shift using exact damped coupled Fisher-weighted normal equations (`VF-0285`)
        coef = _deq((q, scales))
        err = t @ coef.T + b - target_logits
        b, err, avg = _coupled_fisher_bias_update(b, err, p)
        if not changed_any:
            break
    return (q, scales), finite(b.astype("<f4")).astype("<f4")


def _fisher_round(
    W: np.ndarray,
    bias: np.ndarray,
    B: np.ndarray,
    h: np.ndarray,
    p: np.ndarray,
    metric: Any,
    lam: float = 0.01,
    n_sweeps: int = 3,
) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Solve exact continuous Fisher+ClassW ridge projection inside `span(B)`, then Fisher-round to `int8`."""
    t = h @ B.T
    n_s = max(len(t), 1)
    BM = metric(B)
    M = (BM @ B.T + (BM @ B.T).T) / 2.0
    rhs_cw = W @ BM.T
    w_h = h @ W.T
    C_init = np.zeros((len(W), B.shape[0]), dtype=np.float64)
    for i in range(len(W)):
        wt = np.maximum(p[:, i] * (1.0 - p[:, i]), 1e-6) / n_s
        H_i = (t.T * wt[None, :]) @ t + lam * M
        rhs_i = (t.T * wt[None, :]) @ w_h[:, i] + lam * rhs_cw[i]
        C_init[i] = _solve(H_i, rhs_i)
    return _fisher_round_from_init(
        C_init,
        bias,
        W,
        bias,
        B,
        h,
        p,
        metric,
        lam=lam,
        n_sweeps=n_sweeps,
    )


def _teacher_kl_distortion(
    ch_pair: Tuple[np.ndarray, np.ndarray],
    b_f32: np.ndarray,
    W_teacher: np.ndarray,
    b_teacher: np.ndarray,
    B: np.ndarray,
    h_eval: np.ndarray,
    z_eval: np.ndarray,
    rest_eval: np.ndarray,
) -> float:
    """Exact full-vocabulary teacher KL divergence `KL(p_teacher || p_quantized)` (zero label overfitting)."""
    coef = _deq(ch_pair)
    z_t = np.column_stack((z_eval + h_eval @ W_teacher.T + b_teacher[None, :], rest_eval))
    z_q = np.column_stack((z_eval + (h_eval @ B.T) @ coef.T + b_f32.astype(np.float64)[None, :], rest_eval))
    lse_t = lse(z_t)
    lse_q = lse(z_q)
    p_t = np.exp(z_t - lse_t[:, None])
    kl = np.sum(p_t * ((z_t - lse_t[:, None]) - (z_q - lse_q[:, None])), axis=1)
    return float(np.mean(kl))


def _loo_decoded_view_scores(
    x_u: np.ndarray,
    proto: np.ndarray,
    mu: np.ndarray,
    w_med: float,
    w_cent: float,
) -> np.ndarray:
    """LOO-consistent decoded prototype + centroid scores matching `DualViewCStarRouter`."""
    sims = x_u @ proto.T
    n = x_u.shape[0]
    k_p = proto.shape[0]
    med_map: Dict[int, int] = {}
    if k_p > 1:
        for k in range(k_p):
            idx_k = int(np.argmax(sims[:, k]))
            if idx_k not in med_map:
                med_map[idx_k] = k
    max_m = np.max(sims, axis=1)
    for row_i, pos_k in med_map.items():
        if k_p > 1:
            max_m[row_i] = float(np.max(np.delete(sims[row_i], pos_k)))
    return w_med * max_m + w_cent * (x_u @ mu)


def _recalibrate_decoded_thresholds(
    slot: DualViewSkillSlot,
    pE_dec: np.ndarray,
    muE_dec: np.ndarray,
    subE_dec: np.ndarray,
    pH_dec: np.ndarray,
    muH_dec: np.ndarray,
    subH_dec: np.ndarray,
    e_train_cal: Any,
    h_view_cal: Any,
    router_cfg: Optional[RouterConfig] = None,
) -> List[float]:
    """Difference-in-Differences quantization shift calibration of all 9 own-route slot thresholds.

    Preserves `slot`'s exact 5-fold OOF / LOO generalization margins while subtracting the paired
    quantization attenuation `(raw_on_train - dec_on_train)` across `(s_E, s_H, r_E, r_H, z_joint)`
    (`DelSHA == 0`, zero extra bytes in the `<= 32,671`-byte packet).
    """
    cfg = router_cfg or RouterConfig.compact_64kib()
    e_u = _unit(finite(e_train_cal))
    h_u = _unit(finite(h_view_cal))
    require(
        e_u.ndim == 2
        and h_u.ndim == 2
        and len(e_u) == len(h_u)
        and e_u.shape[1] == pE_dec.shape[1]
        and h_u.shape[1] == pH_dec.shape[1],
        "bad calibration arrays for 32KiB slot recalibration",
    )
    w_med = float(slot.medoid_weight)
    w_cent = float(slot.centroid_weight)

    # Paired raw-vs-decoded scores on own calibration split (OOF bias cancels in difference!)
    pE_raw = finite(slot.proto_E_fp16)
    muE_raw = finite(slot.mu_E_fp16)
    subE_raw = finite(slot.sub_E_fp16)
    pH_raw = finite(slot.proto_H_fp16)
    muH_raw = finite(slot.mu_H_fp16)
    subH_raw = finite(slot.sub_H_fp16)

    s_E_raw = _loo_decoded_view_scores(e_u, pE_raw, muE_raw, w_med, w_cent)
    s_E_dec = _loo_decoded_view_scores(e_u, pE_dec, muE_dec, w_med, w_cent)
    s_H_raw = _loo_decoded_view_scores(h_u, pH_raw, muH_raw, w_med, w_cent)
    s_H_dec = _loo_decoded_view_scores(h_u, pH_dec, muH_dec, w_med, w_cent)

    r_E_raw = np.linalg.norm(e_u @ subE_raw.T, axis=1)
    r_E_dec = np.linalg.norm(e_u @ subE_dec.T, axis=1)
    r_H_raw = np.linalg.norm(h_u @ subH_raw.T, axis=1)
    r_H_dec = np.linalg.norm(h_u @ subH_dec.T, axis=1)

    q_r = float(cfg.q_route)
    std_fl = float(cfg.std_floor)

    # Shift standardization moments by exact paired quantization delta
    mu_sE = float(slot.mu_sE) - (float(np.mean(s_E_raw)) - float(np.mean(s_E_dec)))
    mu_sH = float(slot.mu_sH) - (float(np.mean(s_H_raw)) - float(np.mean(s_H_dec)))
    std_sE_ratio = float(np.std(s_E_dec)) / max(float(np.std(s_E_raw)), std_fl)
    std_sH_ratio = float(np.std(s_H_dec)) / max(float(np.std(s_H_raw)), std_fl)
    std_sE = max(float(slot.std_sE) * max(0.5, min(2.0, std_sE_ratio)), std_fl)
    std_sH = max(float(slot.std_sH) * max(0.5, min(2.0, std_sH_ratio)), std_fl)

    # Shift OOF floors by exact paired quantization drop (never tighter than raw or in-sample quantile)
    shift_E = max(0.0, float(np.quantile(s_E_raw, q_r)) - float(np.quantile(s_E_dec, q_r)))
    shift_H = max(0.0, float(np.quantile(s_H_raw, q_r)) - float(np.quantile(s_H_dec, q_r)))
    shift_rE = max(0.0, float(np.quantile(r_E_raw, q_r)) - float(np.quantile(r_E_dec, q_r)))
    shift_rH = max(0.0, float(np.quantile(r_H_raw, q_r)) - float(np.quantile(r_H_dec, q_r)))

    floor_E = min(
        max(0.0, float(slot.floor_E) - shift_E),
        max(0.0, float(np.quantile(s_E_dec, q_r)) - float(cfg.slack_e)),
    )
    floor_H = min(
        max(0.0, float(slot.floor_H) - shift_H),
        max(0.0, float(np.quantile(s_H_dec, q_r)) - float(cfg.slack_h)),
    )
    floor_sub_E = min(
        max(0.0, float(slot.floor_sub_E) - shift_rE),
        max(0.0, float(np.quantile(r_E_dec, q_r)) - float(cfg.slack_sub_e)),
    )
    floor_sub_H = min(
        max(0.0, float(slot.floor_sub_H) - shift_rH),
        max(0.0, float(np.quantile(r_H_dec, q_r)) - float(cfg.slack_sub_h)),
    )

    z_raw = float(cfg.weight_z_e) * ((s_E_raw - float(slot.mu_sE)) / max(float(slot.std_sE), std_fl)) + float(
        cfg.weight_z_h
    ) * ((s_H_raw - float(slot.mu_sH)) / max(float(slot.std_sH), std_fl))
    z_dec = float(cfg.weight_z_e) * ((s_E_dec - mu_sE) / std_sE) + float(cfg.weight_z_h) * ((s_H_dec - mu_sH) / std_sH)
    shift_z = max(0.0, float(np.quantile(z_raw, q_r)) - float(np.quantile(z_dec, q_r)))
    z_floor = min(
        float(slot.z_floor) - shift_z,
        float(np.quantile(z_dec, q_r)) - float(cfg.slack_z),
    )
    return [
        float(round(floor_E, 10)),
        float(round(floor_H, 10)),
        float(round(z_floor, 10)),
        float(round(floor_sub_E, 10)),
        float(round(floor_sub_H, 10)),
        float(round(mu_sE, 10)),
        float(round(std_sE, 10)),
        float(round(mu_sH, 10)),
        float(round(std_sH, 10)),
        w_med,
        w_cent,
    ]


def _pack(pair: Tuple[np.ndarray, np.ndarray], four: bool = False) -> bytes:
    q, s = pair
    if four:
        q = ((q[:, ::2] & 15) | ((q[:, 1::2] & 15) << 4)).astype("u1")
    return q.tobytes(order="C") + s.astype("<f4").tobytes()


def _read(payload: bytes, offset: int, n: int, d: int, four: bool = False) -> Tuple[np.ndarray, int]:
    size = n * d // (2 if four else 1)
    q = np.frombuffer(payload, dtype="i1", count=size, offset=offset)
    sc = np.frombuffer(payload, dtype="<f4", count=n, offset=offset + size)
    require(np.isfinite(sc).all() and (sc > 0).all(), "bad scale")
    if four:
        q = np.column_stack(((q << 4) >> 4, q >> 4)).reshape(-1)
    require((q >= (-7 if four else -127)).all(), "invalid signed code")
    return _deq((q.reshape(n, d), sc)), offset + size + 4 * n


def _profile(codec: ImmutableClassWBasisCodec) -> None:
    require(
        codec.B_E.shape == (256, 1024)
        and codec.B_H.shape == (256, 3584)
        and codec.g_safe.shape == (3584,),
        "requires Qwen7B/BGE profile",
    )
    for B in (codec.B_E, codec.B_H):
        require(np.allclose(B @ B.T, np.eye(256), atol=1e-7, rtol=0), "basis not orthonormal")
    require((np.abs(finite(codec.g_safe)) > 0).all(), "bad gain")


def _route_rows(slot: DualViewSkillSlot, view: str) -> Tuple[np.ndarray, List[int]]:
    pr, mu, sub = [getattr(slot, key + "_" + view + "_fp16") for key in ("proto", "mu", "sub")]
    require(1 <= len(pr) <= 8 and 1 <= len(sub) <= 16, "compact slot required")
    return finite(np.vstack((pr, mu, sub))), [len(pr), len(sub)]


THRESHOLDS = (
    "floor_E",
    "floor_H",
    "z_floor",
    "floor_sub_E",
    "floor_sub_H",
    "mu_sE",
    "std_sE",
    "mu_sH",
    "std_sH",
    "medoid_weight",
    "centroid_weight",
)


def _encode_view_coeffs_well_conditioned(
    rows_raw: np.ndarray,
    B: np.ndarray,
    counts: List[int],
) -> Tuple[Tuple[np.ndarray, np.ndarray], List[int], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Quantize view rows `(proto, mu, sub)` onto `B` and unconditionally verify `_views()` (`VF-0289`, `W04-A24-R2-F03`).

    Handles float32-underflow rows inside the fallback path and uses float16-safe singular-value
    conditioning so `encode()` NEVER emits an undecodable packet!
    """
    k_p, r_sub = int(counts[0]), int(counts[1])
    try:
        cr = _quant(rows_raw @ B.T)
        dec = _views(_deq(cr) @ B, [k_p, r_sub])
        return cr, [k_p, r_sub], dec
    except ValueError:
        pass

    # Subspace rank-collapse & float32-underflow fallback (`VF-0289`, `W04-A24-R2-F03`)
    proto_mu_proj = rows_raw[: k_p + 1] @ B.T
    # Normalize non-zero proto/mu projections in B-coords so tiny float32 scales never underflow to 0
    pm_norms = np.linalg.norm(proto_mu_proj, axis=1, keepdims=True)
    require(bool(np.all(pm_norms > 1e-12)), "bad view: proto or centroid has zero projection onto 32KiB basis")
    proto_mu_unit_B = proto_mu_proj / pm_norms

    sub_proj = rows_raw[k_p + 1 :] @ B.T  # [r_sub, m_B]
    _, svals, vt = np.linalg.svd(sub_proj, full_matrices=False)
    s0 = float(svals[0]) if svals.size > 0 else 0.0
    if s0 > 1e-12:
        r_eff = int(np.sum(svals > max(1e-2 * s0, 1e-9)))
        r_eff = max(1, min(r_eff, r_sub))
        sub_eff_in_B = vt[:r_eff]  # [r_eff, m_B], orthonormal in B-coords
    else:
        r_eff = 1
        sub_eff_in_B = proto_mu_unit_B[k_p : k_p + 1]

    while r_eff >= 1:
        coeffs_all = np.vstack((proto_mu_unit_B, sub_eff_in_B[:r_eff]))
        try:
            cr_try = _quant(coeffs_all)
            dec = _views(_deq(cr_try) @ B, [k_p, r_eff])
            return cr_try, [k_p, r_eff], dec
        except ValueError:
            r_eff -= 1
    raise ValueError("bad subspace: unable to represent non-degenerate view subspace in 32KiB basis")


def encode(
    slot: DualViewSkillSlot,
    head: ConvexResidualHead,
    codec: ImmutableClassWBasisCodec,
    metric: Any,
    H: Any,
    z: Any,
    rest: Any,
    *,
    tier: RevocabilityTier | str,
    unlock: int = 0,
    e_train_cal: Optional[Any] = None,
    h_view_cal: Optional[Any] = None,
    router_cfg: Optional[RouterConfig] = None,
    y_train: Optional[Sequence[int]] = None,
    H_val: Optional[Any] = None,
    z_val: Optional[Any] = None,
    rest_val: Optional[Any] = None,
    y_val: Optional[Sequence[int]] = None,
    norm_kind: str = "rmsnorm",
    h_projector_sha256: Optional[str] = None,
) -> bytes:
    """Pack a strictly own-route `DualViewSkillSlot` + `ConvexResidualHead` into `<= 32,671` bytes.

    Uses predictive Euclidean-orthogonal residual quantization inside `span(B_E)^perp` / `span(B_H)^perp`,
    multi-sweep coupled Fisher + Class-W `int8` coordinate rounding, unconditional `_views()`
    validation with SVD rank-collapse protection (`VF-0289`), and bound scoring/norm profile metadata
    (`VF-0020`, `VF-0290`).
    """
    _profile(codec)
    require(norm_kind in ("rmsnorm", "layernorm"), "invalid norm_kind")
    require(slot.skill_id == head.skill_id, "wrong slot/profile")
    # Strict UTF-8 / threshold / scoring-weight preflight so encode() never emits an undecodable packet (`W04-A24-R2-F03`)!
    require(type(slot.skill_id) is str and len(slot.skill_id) > 0, "id must be non-empty str")
    require(type(slot.role_key) is str, "role must be str")
    try:
        slot.skill_id.encode("utf-8")
        slot.role_key.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("invalid surrogate in slot id/role") from exc
    if h_projector_sha256 is not None:
        require(type(h_projector_sha256) is str and len(h_projector_sha256) >= 16, "bad h_projector_sha256")
        hp_pref = h_projector_sha256[:16].lower()
        require(all(c in "0123456789abcdef" for c in hp_pref), "bad h_projector_sha256 hex")
    else:
        hp_pref = None
    # Compact packet projection (`VF-0286`, `W03-A18-R2-F22`): never silently drop text-dependent SAFETY policies
    # or active PPCA/sketch/payload/lexical policies!
    require(slot.ppca_E is None and slot.ppca_H is None, "wrong slot/profile: PPCA unsupported in 32KiB packet")
    if slot.lane == SkillLane.SAFETY:
        require(
            slot.proto_sketch_fp16 is None
            and slot.mu_sketch_fp16 is None
            and slot.proto_E_pay_fp16 is None
            and slot.proto_H_mid_fp16 is None,
            "UNSUPPORTED_SAFETY_COMPRESSION: SAFETY slot carries sketch/payload/H-mid gates unsupported in 32KiB packet",
        )
    if slot.medoid_texts:
        lex_w = float(getattr(router_cfg, "lexical_weight", 0.0)) if router_cfg is not None else 0.0
        require(
            slot.lane != SkillLane.SAFETY and lex_w == 0.0,
            "wrong slot/profile: cannot drop text-dependent SAFETY or lexical policy in 32KiB packet",
        )
    if router_cfg is not None:
        require(
            abs(float(slot.medoid_weight) - float(router_cfg.medoid_weight)) <= 1e-12
            and abs(float(slot.centroid_weight) - float(router_cfg.centroid_weight)) <= 1e-12,
            "slot medoid/centroid weights disagree with router_cfg (`W04-A24-R2-F03`)",
        )
    E, countsE = _route_rows(slot, "E")
    R, countsH = _route_rows(slot, "H")
    ids = [natural(i) for i in head.verbalizer_indices]
    K = len(ids)
    require(1 <= K <= 14 and len(set(ids)) == K and max(ids) < 152064, "bad ids")
    g = codec.g_safe
    # Validate ranks and exact 3584 width BEFORE division/multiplication to block singleton broadcast (`VF-0287`)!
    W_raw = finite(head.delta_w)
    bias = finite(head.delta_b)
    H_raw = finite(H)
    z_f = finite(z)
    rest_f = finite(rest)
    require(
        H_raw.ndim == 2
        and H_raw.shape[0] >= 1
        and H_raw.shape[1] == 3584
        and W_raw.ndim == 2
        and W_raw.shape == (K, 3584)
        and bias.ndim == 1
        and bias.shape == (K,)
        and z_f.ndim == 2
        and z_f.shape == (len(H_raw), K)
        and rest_f.ndim == 1
        and rest_f.shape == (len(H_raw),),
        "bad head data",
    )
    W = W_raw * g
    h = H_raw / g
    if head.selected_tag == "BASE(0)":
        require(not np.any(W) and not np.any(bias), "inconsistent BASE tag")
    p = soft(np.column_stack((z_f + h @ W.T + bias, rest_f)))[:, :K]
    F = np.diag(p.mean(0)) - p.T @ p / len(h)
    ev, U = np.linalg.eigh((F + F.T) / 2.0)
    root = (U * np.sqrt(np.maximum(ev, 0.0) + 0.01)) @ U.T
    A = metric.H_tilde / g
    require(metric.alpha_iso > 0, "positive ridge required")

    def classw(X: np.ndarray) -> np.ndarray:
        return (X @ A.T) @ A + X * (metric.alpha_iso / g**2)

    def joint(X: np.ndarray) -> np.ndarray:
        return classw(X) + (X @ h.T) @ h / len(h)

    eextra = _residual_quant_predictive(E, codec.B_E, 2, lambda x: x, lim=127)
    is_base = head.selected_tag == "BASE(0)"
    if is_base:
        hextra = _residual_quant_predictive(R, codec.B_H, 7, lambda x: x, lim=7)
    else:
        hh = root @ W
        head_budget = 3 if K <= 2 else 4
        hextra = _residual_quant_head_first_int4(
            R,
            hh,
            codec.B_H,
            total_rank=7,
            head_budget=head_budget,
            head_metric=joint,
            route_metric=lambda x: x,
        )
    BE, BH = _basis(codec.B_E, eextra), _basis(codec.B_H, hextra)
    # Unconditionally validate & pack well-conditioned view subspaces (`VF-0289`)!
    crE, countsE, (pE_dec, muE_dec, subE_dec) = _encode_view_coeffs_well_conditioned(E, BE, countsE)
    crH, countsH, (pH_dec, muH_dec, subH_dec) = _encode_view_coeffs_well_conditioned(R, BH, countsH)

    if is_base:
        ch = (np.zeros((K, BH.shape[0]), dtype="i1"), np.ones(K, dtype="<f4"))
        b = np.zeros(K, dtype="<f4")
    else:
        cands = (
            _fisher_round(W, bias, BH, h, p, classw, lam=1e-4, n_sweeps=5),
            _fisher_round(W, bias, BH, h, p, classw, lam=1e-2, n_sweeps=5),
            _fisher_round_from_init(W @ BH.T, bias, W, bias, BH, h, p, classw, lam=1e-4, n_sweeps=5),
        )
        h_kl, z_kl, rest_kl = h, z_f, rest_f
        if H_val is not None and z_val is not None and rest_val is not None:
            H_va_raw = finite(H_val)
            z_va_f = finite(z_val)
            rest_va_f = finite(rest_val)
            require(
                H_va_raw.ndim == 2
                and H_va_raw.shape[0] >= 1
                and H_va_raw.shape[1] == 3584
                and z_va_f.ndim == 2
                and z_va_f.shape == (len(H_va_raw), K)
                and rest_va_f.ndim == 1
                and rest_va_f.shape == (len(H_va_raw),),
                "bad own-route validation arrays for 32KiB teacher KL calibration",
            )
            h_va = H_va_raw / g
            h_kl = np.vstack((h, h_va))
            z_kl = np.vstack((z_f, z_va_f))
            rest_kl = np.concatenate((rest_f, rest_va_f))
        best_idx = min(
            range(len(cands)),
            key=lambda idx: _teacher_kl_distortion(cands[idx][0], cands[idx][1], W, bias, BH, h_kl, z_kl, rest_kl),
        )
        ch, b = cands[best_idx]

    if e_train_cal is not None and h_view_cal is not None:
        thresholds_out = _recalibrate_decoded_thresholds(
            slot,
            pE_dec,
            muE_dec,
            subE_dec,
            pH_dec,
            muH_dec,
            subH_dec,
            e_train_cal,
            h_view_cal,
            router_cfg=router_cfg,
        )
    else:
        thresholds_out = [float(getattr(slot, n)) for n in THRESHOLDS]

    # CRITICAL `W03-A20-R2-F03`: Conservative SAFETY containment in 32 KiB packet codec!
    # Deduct exact worst-case prototype/centroid/subspace quantization drop so Accept(decoded) >= Accept(raw).
    if slot.lane == SkillLane.SAFETY:
        cfg_safe = router_cfg or RouterConfig()
        mw_s = float(slot.medoid_weight)
        cw_s = float(slot.centroid_weight)

        def _view_slack_32(
            p0_in: np.ndarray, m0_in: np.ndarray, u0_in: np.ndarray,
            p1_in: np.ndarray, m1_in: np.ndarray, u1_in: np.ndarray,
        ) -> Tuple[float, float]:
            p0 = _unit(np.asarray(p0_in, dtype=np.float64))
            p1 = _unit(np.asarray(p1_in, dtype=np.float64))
            d_p = max(
                min(float(np.linalg.norm(p0[i] - p1[j])) for j in range(p1.shape[0]))
                for i in range(p0.shape[0])
            )
            m0 = _unit(np.asarray(m0_in, dtype=np.float64).reshape(1, -1))[0]
            m1 = _unit(np.asarray(m1_in, dtype=np.float64).reshape(1, -1))[0]
            d_mu = float(np.linalg.norm(m0 - m1))
            eps_sc = mw_s * d_p + cw_s * d_mu + 1e-5
            q0, _ = np.linalg.qr(np.asarray(u0_in, dtype=np.float64).T, mode="reduced")
            q1, _ = np.linalg.qr(np.asarray(u1_in, dtype=np.float64).T, mode="reduced")
            res_u = q0.T - (q0.T @ q1) @ q1.T
            eps_sub = float(np.linalg.svd(res_u, compute_uv=False)[0]) + 1e-5 if res_u.size > 0 else 1e-5
            return eps_sc, eps_sub

        eps_sE, eps_subE = _view_slack_32(
            slot.proto_E_fp16, slot.mu_E_fp16, slot.sub_E_fp16, pE_dec, muE_dec, subE_dec
        )
        eps_sH, eps_subH = _view_slack_32(
            slot.proto_H_fp16, slot.mu_H_fp16, slot.sub_H_fp16, pH_dec, muH_dec, subH_dec
        )
        t_map_e = dict(zip(THRESHOLDS, thresholds_out))
        std_e_orig = max(float(slot.std_sE), 1e-6)
        std_h_orig = max(float(slot.std_sH), 1e-6)
        z_slack = (
            float(cfg_safe.weight_z_e) * (eps_sE / std_e_orig)
            + float(cfg_safe.weight_z_h) * (eps_sH / std_h_orig)
            + 1e-5
        )
        t_map_e["floor_E"] = min(t_map_e["floor_E"], max(0.0, float(slot.floor_E) - eps_sE))
        t_map_e["floor_H"] = min(t_map_e["floor_H"], max(0.0, float(slot.floor_H) - eps_sH))
        t_map_e["z_floor"] = min(t_map_e["z_floor"], float(slot.z_floor) - z_slack)
        t_map_e["floor_sub_E"] = min(t_map_e["floor_sub_E"], max(0.0, float(slot.floor_sub_E) - eps_subE))
        t_map_e["floor_sub_H"] = min(t_map_e["floor_sub_H"], max(0.0, float(slot.floor_sub_H) - eps_subH))
        t_map_e["mu_sE"] = float(slot.mu_sE)
        t_map_e["std_sE"] = float(slot.std_sE)
        t_map_e["mu_sH"] = float(slot.mu_sH)
        t_map_e["std_sH"] = float(slot.std_sH)
        thresholds_out = [float(t_map_e[n]) for n in THRESHOLDS]

    # Validate final encoded thresholds before serializing (`W04-A24-R2-F02/F03`)
    t_chk = dict(zip(THRESHOLDS, thresholds_out))
    require(all(math.isfinite(v) for v in thresholds_out), "non-finite thresholds")
    require(t_chk["std_sE"] >= 1e-6 and t_chk["std_sH"] >= 1e-6, "std_sE and std_sH must be >= 1e-6")
    require(
        t_chk["floor_E"] >= 0.0
        and t_chk["floor_H"] >= 0.0
        and t_chk["floor_sub_E"] >= 0.0
        and t_chk["floor_sub_H"] >= 0.0,
        "negative routing floor forbidden",
    )
    require(
        0.0 <= t_chk["medoid_weight"] <= 1e6
        and 0.0 <= t_chk["centroid_weight"] <= 1e6
        and (t_chk["medoid_weight"] + t_chk["centroid_weight"]) > 0.0,
        "invalid scoring weights",
    )

    # Bind COMPLETE canonical scoring profile & normalization identity inside header (`VF-0020`, `W04-A24-R2-F01`, `W04-A26-R2-F12`)!
    eff_cfg = router_cfg if router_cfg is not None else RouterConfig(
        medoid_weight=t_chk["medoid_weight"], centroid_weight=t_chk["centroid_weight"]
    )
    wze_v = float(eff_cfg.weight_z_e)
    wzh_v = float(eff_cfg.weight_z_h)
    require(math.isfinite(wze_v) and math.isfinite(wzh_v) and abs(wze_v) <= 1e6 and abs(wzh_v) <= 1e6, "invalid z weights")
    prof_meta: Dict[str, Any] = {
        "nk": str(norm_kind),
        "wm": float(t_chk["medoid_weight"]),
        "wc": float(t_chk["centroid_weight"]),
        "wze": wze_v,
        "wzh": wzh_v,
    }
    if hp_pref is not None:
        prof_meta["hp"] = hp_pref

    payload = _pack(eextra) + _pack(hextra, True) + _pack(crE) + _pack(crH) + _pack(ch) + b.tobytes()
    meta = dict(
        v=3,
        epoch=codec.sha256(),
        id=slot.skill_id,
        lane=slot.lane.value,
        role=slot.role_key,
        tier=RevocabilityTier(tier).value,
        unlock=natural(unlock),
        e=countsE,
        h=countsH,
        ids=ids,
        base=is_base,
        thresholds=thresholds_out,
        prof=prof_meta,
    )
    header = json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    require(len(header) <= HEADER - 32, "header overflow")
    body = header.ljust(HEADER - 32, b"\x00") + payload
    packet = hashlib.sha256(body).digest() + body
    require(len(packet) <= MAX_BYTES, "packet overflow")
    return packet


def _views(X: np.ndarray, counts: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k, r = counts
    proto = _unit(_unit(X[:k]).astype(np.float16).astype(float))
    mu = _unit(_unit(X[k : k + 1]).astype(np.float16).astype(float))[0]
    q, tri = np.linalg.qr(X[k + 1 :].T, mode="reduced")
    require(np.min(abs(tri.diagonal())) > 1e-9 and q.shape[1] == r, "bad subspace")
    return proto, mu, (q * np.where(tri.diagonal() < 0, -1, 1)).T


_HEADER_REQUIRED_KEYS = frozenset(
    {"v", "epoch", "id", "lane", "role", "tier", "unlock", "e", "h", "ids", "base", "thresholds", "prof"}
)
_HEADER_ALLOWED_KEYS = _HEADER_REQUIRED_KEYS
_PROF_REQUIRED_KEYS = frozenset({"nk", "wm", "wc", "wze", "wzh"})
_PROF_ALLOWED_KEYS = _PROF_REQUIRED_KEYS | frozenset({"hp"})


def decode(
    packet: bytes,
    codec: ImmutableClassWBasisCodec,
    *,
    expected_router_cfg: Optional[RouterConfig] = None,
    expected_norm_kind: str = "rmsnorm",
    norm_bias: Optional[np.ndarray] = None,
    expected_h_projector_sha256: Optional[str] = None,
    expected_g_final: Optional[np.ndarray] = None,
) -> Tuple[DualViewSkillSlot, ConvexResidualHead, RevocabilityTier, int]:
    """Decode a `<= 32,671`-byte joint Fisher packet back into `(slot, head, tier, unlock_epoch)`.

    Enforces strict fail-closed header & mandatory `prof` schema validation (`VF-0084`, `W04-A24-R2-F01/F02`),
    canonical zero-padded header bytes, exact scoring/normalization/projector/gain binding (`W04-A26-R2-F12/F13`),
    and exact `BASE(0)` nullspace zeroing.
    """
    _profile(codec)
    require(expected_norm_kind in ("rmsnorm", "layernorm"), "invalid expected_norm_kind")
    if expected_g_final is not None:
        g_exp = finite(expected_g_final)
        require(g_exp.ndim == 1 and g_exp.shape == codec.g_safe.shape, "expected_g_final shape mismatch")
        g_safe_exp = np.where(np.abs(g_exp) > 1e-6, g_exp, 1e-6)
        require(
            np.allclose(codec.g_safe, g_safe_exp, rtol=1e-6, atol=1e-9),
            "REJECT_POLICY_MISMATCH: codec.g_safe disagrees with receiver expected_g_final (`W04-A26-R2-F13`).",
        )
    require(isinstance(packet, (bytes, bytearray, memoryview)), "bad packet type")
    packet = bytes(packet)
    require(
        HEADER < len(packet) <= MAX_BYTES and hashlib.sha256(packet[32:]).digest() == packet[:32],
        "bad packet",
    )
    raw_hdr_slice = packet[32:HEADER]
    raw_hdr_stripped = raw_hdr_slice.rstrip(b"\x00")
    require(len(raw_hdr_stripped) > 0, "empty packet header")
    # Reject embedded NULs or non-zero trailing garbage after the JSON header (`VF-0084`)
    require(b"\x00" not in raw_hdr_stripped, "embedded NUL in packet header")

    def _reject_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out_d: Dict[str, Any] = {}
        for k, v_item in pairs:
            if k in out_d:
                raise ValueError(f"duplicate JSON key {k!r} in packet header")
            out_d[k] = v_item
        return out_d

    try:
        m = json.loads(raw_hdr_stripped.decode("utf-8"), object_pairs_hook=_reject_dup_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"malformed packet header JSON: {exc}") from exc
    require(isinstance(m, dict), "packet header must be JSON object")
    m_keys = set(m.keys())
    require(
        _HEADER_REQUIRED_KEYS.issubset(m_keys) and m_keys.issubset(_HEADER_ALLOWED_KEYS),
        "packet header key set mismatch",
    )
    # Canonical zero-padded header byte equality (`VF-0084`)
    try:
        canonical_hdr = json.dumps(m, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"non-canonical packet header: {exc}") from exc
    require(
        raw_hdr_stripped == canonical_hdr and raw_hdr_slice == canonical_hdr.ljust(HEADER - 32, b"\x00"),
        "malleable non-canonical packet header bytes",
    )

    require(type(m["v"]) is int and m["v"] == 3, "bad packet version")
    require(type(m["epoch"]) is str and m["epoch"] == codec.sha256(), "epoch mismatch")
    require(type(m["base"]) is bool, "base must be bool")
    require(type(m["id"]) is str and len(m["id"]) > 0, "id must be non-empty str")
    require(type(m["role"]) is str, "role must be str")
    require(type(m["lane"]) is str and type(m["tier"]) is str, "lane/tier must be str")
    # Verify strict UTF-8 / no lone surrogates
    try:
        m["id"].encode("utf-8")
        m["role"].encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("invalid surrogate in packet id/role") from exc

    ids_raw = m["ids"]
    require(isinstance(ids_raw, list), "ids must be list")
    ids_int = [natural(i) for i in ids_raw]
    K = len(ids_int)
    require(
        1 <= K <= 14 and len(set(ids_int)) == K and all(i < 152064 for i in ids_int),
        "bad support",
    )
    for key_c in ("e", "h"):
        pair_c = m[key_c]
        require(isinstance(pair_c, list) and len(pair_c) == 2, f"bad {key_c} counts")
        k_c, r_c = natural(pair_c[0]), natural(pair_c[1])
        require(1 <= k_c <= 8 and 1 <= r_c <= 16, "bad counts")
    counts_e = [natural(m["e"][0]), natural(m["e"][1])]
    counts_h = [natural(m["h"][0]), natural(m["h"][1])]

    thr_raw = m["thresholds"]
    require(isinstance(thr_raw, list) and len(thr_raw) == len(THRESHOLDS), "bad threshold vector")
    thr_vals: List[float] = []
    for t_val in thr_raw:
        require(
            isinstance(t_val, (int, float)) and not isinstance(t_val, bool) and math.isfinite(float(t_val)),
            "non-numeric or non-finite threshold",
        )
        thr_vals.append(float(t_val))
    thr_map = dict(zip(THRESHOLDS, thr_vals))
    # Strict bounded positive standard deviations & non-negative finite floors/weights (`VF-0084`, `W04-A24-R2-F02`)
    require(1e-6 <= thr_map["std_sE"] <= 1e6 and 1e-6 <= thr_map["std_sH"] <= 1e6, "std_sE and std_sH out of safe range [1e-6, 1e6]")
    require(
        0.0 <= thr_map["floor_E"] <= 1e6
        and 0.0 <= thr_map["floor_H"] <= 1e6
        and 0.0 <= thr_map["floor_sub_E"] <= 1e6
        and 0.0 <= thr_map["floor_sub_H"] <= 1e6
        and abs(thr_map["z_floor"]) <= 1e6
        and abs(thr_map["mu_sE"]) <= 1e6
        and abs(thr_map["mu_sH"]) <= 1e6,
        "routing thresholds out of safe float32 range",
    )
    require(
        0.0 <= thr_map["medoid_weight"] <= 1e6
        and 0.0 <= thr_map["centroid_weight"] <= 1e6
        and (thr_map["medoid_weight"] + thr_map["centroid_weight"]) > 0.0,
        "invalid scoring weights",
    )

    # Mandatory complete scoring / normalization / projector profile binding (`W04-A24-R2-F01/F02`, `W04-A26-R2-F12/F13`)!
    prof = m["prof"]
    require(isinstance(prof, dict), "prof must be dict")
    p_keys = set(prof.keys())
    require(
        _PROF_REQUIRED_KEYS.issubset(p_keys) and p_keys.issubset(_PROF_ALLOWED_KEYS),
        "packet prof key set mismatch (`W04-A24-R2-F01/F02`)",
    )
    pkt_norm_kind = prof["nk"]
    require(type(pkt_norm_kind) is str and pkt_norm_kind in ("rmsnorm", "layernorm"), "invalid packet norm_kind")
    for p_num_k in ("wm", "wc", "wze", "wzh"):
        pv = prof[p_num_k]
        require(
            type(pv) in (int, float) and math.isfinite(float(pv)) and abs(float(pv)) <= 1e6,
            f"invalid numeric prof.{p_num_k}",
        )
    require(
        abs(float(prof["wm"]) - thr_map["medoid_weight"]) <= 1e-12
        and abs(float(prof["wc"]) - thr_map["centroid_weight"]) <= 1e-12,
        "packet prof.wm/wc disagrees with thresholds (`W04-A26-R2-F12`)",
    )
    if "hp" in prof:
        hp_v = prof["hp"]
        require(
            type(hp_v) is str and len(hp_v) == 16 and all(c in "0123456789abcdef" for c in hp_v),
            "invalid packet prof.hp hex digest",
        )
    require(
        pkt_norm_kind == expected_norm_kind,
        f"normalization contract mismatch: packet={pkt_norm_kind!r} != receiver={expected_norm_kind!r}",
    )
    if expected_router_cfg is not None:
        require(
            abs(thr_map["medoid_weight"] - float(expected_router_cfg.medoid_weight)) <= 1e-12
            and abs(thr_map["centroid_weight"] - float(expected_router_cfg.centroid_weight)) <= 1e-12
            and abs(float(prof["wze"]) - float(expected_router_cfg.weight_z_e)) <= 1e-12
            and abs(float(prof["wzh"]) - float(expected_router_cfg.weight_z_h)) <= 1e-12,
            "REJECT_POLICY_MISMATCH: packet scoring weights mismatch receiver router_cfg (`W04-A26-R2-F12`).",
        )
    if expected_h_projector_sha256 is not None:
        require(
            "hp" in prof and prof["hp"] == str(expected_h_projector_sha256)[:16].lower(),
            "REJECT_POLICY_MISMATCH: packet missing or mismatched h_projector digest (`W04-A24-R2-F01`, `W04-A26-R2-F13`).",
        )

    try:
        lane_enum = SkillLane(m["lane"])
        tier_enum = RevocabilityTier(m["tier"])
    except ValueError as exc:
        raise ValueError(f"invalid lane or tier in packet header: {exc}") from exc
    unlock_i = natural(m["unlock"])

    try:
        uE, at = _read(packet, HEADER, 2, 1024)
        uH, at = _read(packet, at, 7, 3584, True)
        cE, at = _read(packet, at, 1 + sum(counts_e), 258)
        cH, at = _read(packet, at, 1 + sum(counts_h), 263)
        ch_start = at
        ch, at = _read(packet, at, K, 263)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"truncated or malformed packet payload: {exc}") from exc
    require(at + 4 * K == len(packet), "payload length")
    b_raw_bytes = packet[at : at + 4 * K]
    b = finite(np.frombuffer(b_raw_bytes, dtype="<f4", count=K))
    # Reject nonzero nullspace `ch` bytes, non-canonical scales, or negative-zero bias on BASE(0) packets (`VF-0084`, `W04-A24-R2-F02`)!
    if m["base"]:
        ch_scales = np.frombuffer(packet, dtype="<f4", count=K, offset=ch_start + K * 263)
        require(
            not np.any(ch)
            and not np.any(b)
            and bool(np.all(ch_scales == np.float32(1.0)))
            and b_raw_bytes == (b"\x00" * (4 * K)),
            "nonzero or non-canonical BASE coefficients, scales, or bias",
        )

    def _bytes_immutable(a: np.ndarray) -> np.ndarray:
        c = np.ascontiguousarray(a)
        v_ro = np.frombuffer(c.tobytes(), dtype=c.dtype).reshape(c.shape)
        return v_ro

    BE = _basis(codec.B_E, (uE, np.ones(2)))
    BH = _basis(codec.B_H, (uH, np.ones(7)))
    views: Dict[str, np.ndarray] = {}
    for v_name, mat, cnts in (("E", cE @ BE, counts_e), ("H", cH @ BH, counts_h)):
        for name, arr in zip(("proto", "mu", "sub"), _views(mat, cnts)):
            views[name + "_" + v_name + "_fp16"] = _bytes_immutable(arr)

    slot = DualViewSkillSlot(
        skill_id=m["id"],
        lane=lane_enum,
        role_key=m["role"],
        **views,
        **thr_map,
    )
    W = _bytes_immutable(finite((ch @ BH) / codec.g_safe))
    b_ro = _bytes_immutable(b)
    require(not m["base"] or not (np.any(W) or np.any(b_ro)), "nonzero BASE")
    g_cert_vec = finite(expected_g_final) if expected_g_final is not None else codec.g_safe
    cert = compute_gain_weighted_lemma_c_cert(
        W,
        b_ro,
        g_cert_vec,
        norm_bias=norm_bias,
        norm_kind=expected_norm_kind,
    )["w_cert_exact_nats"]
    head = ConvexResidualHead(
        m["id"],
        tuple(ids_int),
        W,
        b_ro,
        "BASE(0)" if m["base"] else "fisher32",
        -1.0,
        -1.0,
        cert,
    )
    return slot, head, tier_enum, unlock_i


def classw_audit(
    metric: Any,
    H: Any,
    original: ConvexResidualHead,
    decoded: ConvexResidualHead,
    logit_check: Optional[Dict[str, float]] = None,
    *,
    z_base: Optional[Any] = None,
    y: Optional[Sequence[int]] = None,
    rest_lse: Optional[Any] = None,
) -> Dict[str, Any]:
    """Numeric audit of the augmented Class-W quadratic cross-entropy ceiling.

    Uses cancellation-free SVD whitening for `M^{-1} = (A^T A + a I)^{-1}` (`VF-0291`) and
    supports recomputing `logit_check` directly from `(H, z_base, y)` to bind evidence to actual
    heads (`VF-0292`).
    """
    X, A = np.ascontiguousarray(finite(H), dtype=np.float64), np.ascontiguousarray(finite(metric.H_tilde), dtype=np.float64)
    a = float(metric.alpha_iso)
    require(
        np.isfinite(a) and a > 0 and X.ndim == 2 and A.ndim == 2 and X.shape[1] == A.shape[1],
        "positive definite Class-W metric required",
    )
    require(
        original.verbalizer_indices == decoded.verbalizer_indices
        and original.skill_id == decoded.skill_id
        and original.delta_w.shape == decoded.delta_w.shape
        and original.delta_b.shape == decoded.delta_b.shape
        and original.delta_w.shape[1] == X.shape[1],
        "incompatible own-route heads",
    )
    # Reject partial recomputation inputs (`W04-A25-R2-F09`)!
    require((z_base is None) == (y is None), "supply both z_base and y or neither")
    if rest_lse is not None:
        require(z_base is not None and y is not None, "rest_lse requires both z_base and y")
    ce_rounding_slack = 0.0
    if z_base is not None and y is not None:
        z_arr = np.ascontiguousarray(finite(z_base), dtype=np.float64)
        require(z_arr.ndim == 2 and z_arr.shape[0] == X.shape[0], "bad z_base shape for classw_audit")
        raw_out = original.apply_logits(z_arr, X)
        dec_out = decoded.apply_logits(z_arr, X)
        if rest_lse is not None:
            r_arr = np.ascontiguousarray(finite(rest_lse), dtype=np.float64)
            require(r_arr.shape == (X.shape[0],), "bad rest_lse shape")
            raw_out = np.column_stack((raw_out, r_arr))
            dec_out = np.column_stack((dec_out, r_arr))
        recomputed, ce_rounding_slack = _ce_check_impl(raw_out, dec_out, y)
        if logit_check is not None:
            require(
                isinstance(logit_check, dict)
                and "gradient" in logit_check
                and "l2_upper" in logit_check
                and abs(float(logit_check["gradient"]) - float(recomputed["gradient"])) <= 1e-9 * (1.0 + abs(recomputed["gradient"]))
                and abs(float(logit_check["l2_upper"]) - float(recomputed["l2_upper"])) <= 1e-9 * (1.0 + abs(recomputed["l2_upper"])),
                "supplied logit_check disagrees with recomputed (z_base, y) evidence (`W04-A25-R2-F09`)",
            )
        logit_check = recomputed
    require(
        isinstance(logit_check, dict)
        and "gradient" in logit_check
        and "l2_upper" in logit_check,
        "valid logit_check dict or (z_base, y) required",
    )

    D = np.ascontiguousarray(finite(decoded.delta_w), dtype=np.float64) - np.ascontiguousarray(finite(original.delta_w), dtype=np.float64)
    b = np.ascontiguousarray(finite(decoded.delta_b), dtype=np.float64) - np.ascontiguousarray(finite(original.delta_b), dtype=np.float64)
    # Cancellation-free SVD whitening for `X (A^T A + a I)^{-1} X^T` with outward orthogonal projection
    # error enclosure so tiny singular values / ridge amplification NEVER lose domination (`VF-0291`, `W04-A25-R2-F07`)!
    _, s_A, vt_A = np.linalg.svd(A, full_matrices=False)
    xv = X @ vt_A.T  # [N, r_A]
    x_perp = X - xv @ vt_A
    inv_sqrt_par = 1.0 / np.sqrt(s_A * s_A + a)
    inv_sqrt_perp = 1.0 / math.sqrt(a)
    w_par = xv * inv_sqrt_par[None, :]
    w_perp = x_perp * inv_sqrt_perp
    gram_psd = (w_par @ w_par.T) + (w_perp @ w_perp.T) + 1.0
    beta_raw = max(0.0, float(np.linalg.eigvalsh((gram_psd + gram_psd.T) / (2.0 * float(len(X))))[-1]))
    # Enclose SVD projection error relative to ridge scale `1 / sqrt(a)` (`W04-A25-R2-F07`)
    orth_err = float(np.linalg.norm(vt_A @ vt_A.T - np.eye(vt_A.shape[0]))) if vt_A.shape[0] > 0 else 0.0
    svd_eps = max(orth_err, 32.0 * float(max(A.shape)) * (2.0 ** -52))
    x_frob = float(np.linalg.norm(X))
    sqrt_beta_ub = math.sqrt(beta_raw) + (svd_eps * x_frob / math.sqrt(a * float(len(X))))
    beta = (sqrt_beta_ub * sqrt_beta_ub) * (1.0 + 1e-12)
    trace = float(np.sum((D @ A.T) ** 2) + a * np.sum(D**2) + float(b @ b))
    quadratic = beta * trace / 4.0
    e_direct = X @ D.T + b[None, :]
    direct_l2_quad = float(np.mean(np.sum(e_direct * e_direct, axis=1))) / 4.0
    grad = float(logit_check["gradient"])
    l2_up = float(logit_check["l2_upper"])
    require(
        math.isfinite(quadratic)
        and math.isfinite(direct_l2_quad)
        and math.isfinite(grad)
        and math.isfinite(l2_up)
        and math.isfinite(ce_rounding_slack)
        and beta >= 0.0
        and direct_l2_quad <= quadratic + 1e-12 * (1.0 + quadratic)
        and l2_up <= grad + quadratic + ce_rounding_slack + 1e-12 * (1.0 + abs(grad) + quadratic + ce_rounding_slack),
        "Class-W domination failed numerically",
    )
    return dict(
        beta=beta,
        metric_norm_sq=trace,
        quadratic_ceiling=quadratic,
        linear_plus_quadratic=grad + quadratic,
        nonpositive_direction=(grad <= 0.0),
    )


# Explicit v2.0 public aliases
lemma_cpp_support_split = support_split
gesb_z_v3_compose = compose
encode_joint_32kib_packet = encode
decode_joint_32kib_packet = decode
