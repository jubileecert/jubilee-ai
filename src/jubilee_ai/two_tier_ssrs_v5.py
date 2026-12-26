"""Jubilee AI v5.0 — Pillar 1: Two-Tier Epistemic Calculus, Exact Integer Sufficient-Statistic
Read-Share (SSRS) Heads, Submodular Consent Coverage, Versioned Directory & Multi-Site Robes.

Pure NumPy + standard library (zero `assert` statements, `-O` safe).
Mirrors:
  - `lean/V5M01SufficientStatisticReadShare.lean`
  - `lean/V5M02ConsentCoverageSupportFilter.lean`
  - `lean/V5M03VersionedTwoTierDirectory.lean`
  - `lean/V5M04LSiteOrthogonalCascade.lean`
  - `lean/V5M05ReflectionBudgetWidthTrigger.lean`
  - `lean/V5M06CascadeFixedFormatReplay.lean`
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import struct
import threading
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_finite_array, require_finite_float, require_strict_int
from .shear_line import HouseholderRobe


_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _to_object_int_array(arr: np.ndarray) -> np.ndarray:
    """Convert any integer/object array to an object ndarray of pure arbitrary-precision Python ints."""
    out = np.empty(arr.size, dtype=object)
    out[:] = [int(v) for v in arr.flat]
    return out.reshape(arr.shape)


def _normalize_exact_int_array(arr: np.ndarray) -> np.ndarray:
    """Store exact integers as int64 when all entries fit, otherwise object ndarray of Python ints."""
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.int64)
    if arr.dtype == np.int64:
        return arr
    vals = [int(v) for v in arr.flat]
    if min(vals) >= _INT64_MIN and max(vals) <= _INT64_MAX:
        return np.array(vals, dtype=np.int64).reshape(arr.shape)
    out = np.empty(len(vals), dtype=object)
    out[:] = vals
    return out.reshape(arr.shape)


def _exact_int_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0:
        return a.copy()
    if a.dtype == np.int64 and b.dtype == np.int64:
        lo = int(np.min(a)) + int(np.min(b))
        hi = int(np.max(a)) + int(np.max(b))
        if lo >= _INT64_MIN and hi <= _INT64_MAX:
            return a + b
    return _normalize_exact_int_array(_to_object_int_array(a) + _to_object_int_array(b))


def _exact_int_sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0:
        return a.copy()
    if a.dtype == np.int64 and b.dtype == np.int64:
        lo = int(np.min(a)) - int(np.max(b))
        hi = int(np.max(a)) - int(np.min(b))
        if lo >= _INT64_MIN and hi <= _INT64_MAX:
            return a - b
    return _normalize_exact_int_array(_to_object_int_array(a) - _to_object_int_array(b))


def _exact_int_gram(Xq: np.ndarray) -> np.ndarray:
    n_rows, d = int(Xq.shape[0]), int(Xq.shape[1])
    if n_rows == 0:
        return np.zeros((d, d), dtype=np.int64)
    if Xq.dtype == np.int64:
        max_abs = max(abs(int(np.min(Xq))), abs(int(np.max(Xq))))
        if n_rows * max_abs * max_abs < (1 << 62):
            return (Xq.T @ Xq).astype(np.int64)
    Xo = _to_object_int_array(Xq)
    return _normalize_exact_int_array(Xo.T @ Xo)


def _exact_int_col_sum(X_sub: np.ndarray) -> np.ndarray:
    n_rows, d = int(X_sub.shape[0]), int(X_sub.shape[1])
    if n_rows == 0:
        return np.zeros(d, dtype=np.int64)
    if X_sub.dtype == np.int64:
        max_abs = max(abs(int(np.min(X_sub))), abs(int(np.max(X_sub))))
        if n_rows * max_abs < (1 << 62):
            return np.sum(X_sub, axis=0, dtype=np.int64)
    Xo = _to_object_int_array(X_sub)
    return _normalize_exact_int_array(np.sum(Xo, axis=0))


def _exact_int_to_scaled_float64(arr: np.ndarray, denom: int) -> np.ndarray:
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.float64)
    if arr.dtype == np.int64 and denom <= (1 << 100):
        out = arr.astype(np.float64) / float(denom)
    else:
        try:
            vals = [float(Fraction(int(v), denom)) for v in arr.flat]
        except OverflowError as exc:
            raise ValueError("Scaled sufficient statistic overflowed float64") from exc
        out = np.array(vals, dtype=np.float64).reshape(arr.shape)
    _require(bool(np.all(np.isfinite(out))), "Scaled sufficient statistic overflowed float64")
    return out


def _encode_bigint_tlv(n: int) -> bytes:
    iv = int(n)
    blen = max(1, (iv.bit_length() + 8) // 8)
    raw = iv.to_bytes(blen, "big", signed=True)
    return struct.pack("<I", len(raw)) + raw


# ============================================================================
# 1. Exact Integer Sufficient-Statistic Read-Share (SSRS) Heads (`V5-M01`)
# ============================================================================


@dataclass(frozen=True)
class SSRSTenantStats:
    """Exact integer sufficient statistics `(X^T X, X^T Y, count)` in `AddCommGroup`."""

    tenant_id: int
    gram_int: np.ndarray        # (d, d) int64
    moment_int: np.ndarray      # (d, C) int64
    class_counts: np.ndarray    # (C,) int64
    n_samples: int


class IntegerSufficientStatisticBank:
    """Exact revocable live-pooled Ridge / LDA read-share bank (`V5-M01`, `DelSHA == 0`).

    Each enrolled tenant stores exact integer fixed-point sufficient statistics `(G_i, M_i, c_i)`.
    While live, `solve_ridge_weights` and `solve_lda_weights` operate on the exact canonical
    sum `commons + sum_{i in live} s_i` — matching a pooled head bit-for-bit — while
    `excise_tenant(tid)` subtracts `s_tid` in exact integers with sticky `C*` anti-resurrection,
    guaranteeing `Hot == Cold` (`DelSHA == 0`) across all `2^T` deletion subsets!
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        *,
        feature_scale: int = 1024,
        commons_gram_int: Optional[np.ndarray] = None,
        commons_moment_int: Optional[np.ndarray] = None,
        commons_class_counts: Optional[np.ndarray] = None,
        commons_n_samples: int = 0,
    ) -> None:
        require_strict_int(feature_dim, "feature_dim")
        require_strict_int(num_classes, "num_classes")
        require_strict_int(feature_scale, "feature_scale")
        _require(feature_dim >= 1 and num_classes >= 2 and feature_scale >= 1, "invalid SSRS dimensions")
        self._d = int(feature_dim)
        self._c = int(num_classes)
        self._scale = int(feature_scale)
        require_strict_int(commons_n_samples, "commons_n_samples", min_value=0)
        self._commons_gram = (
            np.zeros((self._d, self._d), dtype=np.int64)
            if commons_gram_int is None
            else require_finite_array(commons_gram_int, "commons_gram_int", dtype=np.int64).copy()
        )
        self._commons_moment = (
            np.zeros((self._d, self._c), dtype=np.int64)
            if commons_moment_int is None
            else require_finite_array(commons_moment_int, "commons_moment_int", dtype=np.int64).copy()
        )
        self._commons_counts = (
            np.zeros(self._c, dtype=np.int64)
            if commons_class_counts is None
            else require_finite_array(commons_class_counts, "commons_class_counts", dtype=np.int64).copy()
        )
        self._commons_n = int(commons_n_samples)
        _require(self._commons_gram.shape == (self._d, self._d), "commons_gram shape mismatch")
        _require(self._commons_moment.shape == (self._d, self._c), "commons_moment shape mismatch")
        _require(self._commons_counts.shape == (self._c,), "commons_counts shape mismatch")
        _require(int(np.min(self._commons_counts)) >= 0, "commons_class_counts must be non-negative")
        _require(
            int(np.sum(self._commons_counts)) == self._commons_n,
            "commons_class_counts sum must equal commons_n_samples",
        )

        self._lock = threading.RLock()
        self._tenants: Dict[int, SSRSTenantStats] = {}
        self._excised: Set[int] = set()
        # Running exact integer accumulators (always identical to cold canonical sum!)
        self._acc_gram = self._commons_gram.copy()
        self._acc_moment = self._commons_moment.copy()
        self._acc_counts = self._commons_counts.copy()
        self._acc_n = self._commons_n

    def quantize_features(self, X: np.ndarray) -> np.ndarray:
        if isinstance(X, np.ma.MaskedArray):
            raise ValueError("MaskedArray is forbidden in IntegerSufficientStatisticBank")
        X_arr = require_finite_array(X, "X", ndim=2, expected_shape=(None, self._d), dtype=np.float64)
        if X_arr.shape[0] == 0:
            return np.zeros((0, self._d), dtype=np.int64)
        max_abs_x = float(np.max(np.abs(X_arr)))
        # Reject extreme features whose Gram matrix X^T X would overflow binary64 during readout (`W2-09-S06-F05`)
        _require(max_abs_x <= 1e140, f"X magnitude ({max_abs_x:g}) exceeds safe float64 Gram bound (1e140)")
        # Exact int64 fast path ONLY for power-of-2 scales fitting float64 (`W5-02-S07-F06`):
        # avoids OverflowError on scale=1<<2000 and double-rounding on non-power-of-2 scales (e.g. scale=3)
        is_pow2_safe = (self._scale & (self._scale - 1)) == 0 and self._scale.bit_length() <= 1000
        if is_pow2_safe and max_abs_x < float(1 << 52) / float(self._scale):
            return np.rint(X_arr * float(self._scale)).astype(np.int64)
        # Wide exact arbitrary-precision integer fallback (round-half-to-even via Fraction)
        vals = [int(round(Fraction(float(v)) * self._scale)) for v in X_arr.flat]
        out = np.empty(len(vals), dtype=object)
        out[:] = vals
        return _normalize_exact_int_array(out.reshape(X_arr.shape))

    def _compute_stats(self, tenant_id: int, X: np.ndarray, y: np.ndarray) -> SSRSTenantStats:
        Xq = self.quantize_features(X)
        if isinstance(y, np.ma.MaskedArray):
            raise ValueError("MaskedArray is forbidden for y")
        y_arr = require_finite_array(y, "y", dtype=np.int64).reshape(-1)
        _require(y_arr.size == Xq.shape[0] and y_arr.size >= 1, "y length mismatch")
        _require(int(np.min(y_arr)) >= 0 and int(np.max(y_arr)) < self._c, "y out of class range")
        # Exact Gram & one-hot class-sum moments with automatic wide-int promotion on int64 overflow
        gram = _exact_int_gram(Xq)
        moment_cols: List[np.ndarray] = []
        counts = np.zeros(self._c, dtype=np.int64)
        any_wide_moment = False
        for cls in range(self._c):
            mask = y_arr == cls
            cnt = int(np.sum(mask))
            counts[cls] = cnt
            if cnt > 0:
                col_sum = _exact_int_col_sum(Xq[mask])
                if col_sum.dtype != np.int64:
                    any_wide_moment = True
                moment_cols.append(col_sum)
            else:
                moment_cols.append(np.zeros(self._d, dtype=np.int64))
        if any_wide_moment:
            moment = np.empty((self._d, self._c), dtype=object)
            for cls, col_sum in enumerate(moment_cols):
                moment[:, cls] = [int(v) for v in col_sum.flat]
            moment = _normalize_exact_int_array(moment)
        else:
            moment = np.column_stack(moment_cols).astype(np.int64)
        return SSRSTenantStats(
            tenant_id=int(tenant_id),
            gram_int=gram,
            moment_int=moment,
            class_counts=counts,
            n_samples=int(Xq.shape[0]),
        )

    def enroll_tenant(self, tenant_id: int, X: np.ndarray, y: np.ndarray) -> bool:
        """Enroll revocable tenant stats (thread-safe & sticky `C*`: excised tenant IDs can never re-enroll)."""
        require_strict_int(tenant_id, "tenant_id")
        tid = int(tenant_id)
        stats = self._compute_stats(tid, X, y)
        with self._lock:
            if tid in self._excised:
                return False
            new_gram = self._acc_gram
            new_moment = self._acc_moment
            new_counts = self._acc_counts
            new_n = self._acc_n
            if tid in self._tenants:
                old = self._tenants[tid]
                new_gram = _exact_int_sub(new_gram, old.gram_int)
                new_moment = _exact_int_sub(new_moment, old.moment_int)
                new_counts = _exact_int_sub(new_counts, old.class_counts)
                new_n -= old.n_samples
            new_gram = _exact_int_add(new_gram, stats.gram_int)
            new_moment = _exact_int_add(new_moment, stats.moment_int)
            new_counts = _exact_int_add(new_counts, stats.class_counts)
            new_n += stats.n_samples
            self._tenants[tid] = stats
            self._acc_gram = new_gram
            self._acc_moment = new_moment
            self._acc_counts = new_counts
            self._acc_n = new_n
            return True

    def excise_tenant(self, tenant_id: int) -> bool:
        """Thread-safe exact `O(d^2)` subtractive excision with sticky `C*` tombstone (`DelSHA == 0`)."""
        require_strict_int(tenant_id, "tenant_id")
        tid = int(tenant_id)
        with self._lock:
            self._excised.add(tid)
            old = self._tenants.pop(tid, None)
            if old is None:
                return False
            self._acc_gram = _exact_int_sub(self._acc_gram, old.gram_int)
            self._acc_moment = _exact_int_sub(self._acc_moment, old.moment_int)
            self._acc_counts = _exact_int_sub(self._acc_counts, old.class_counts)
            self._acc_n -= old.n_samples
            return True

    def promote_exogenous_commons(self, X_public: np.ndarray, y_public: np.ndarray, *, is_exogenous: bool) -> None:
        """Adopt consented/public stats into permanent commons (H1 guard requires literal `is_exogenous=True`)."""
        if type(is_exogenous) is not bool:
            raise ValueError(
                f"H1 guard: is_exogenous must be a strict bool (got {type(is_exogenous).__name__}: {is_exogenous!r})"
            )
        _require(is_exogenous is True, "H1 guard: permanent commons promotion requires exogenous non-revocable source")
        st = self._compute_stats(-1, X_public, y_public)
        with self._lock:
            self._commons_gram = _exact_int_add(self._commons_gram, st.gram_int)
            self._commons_moment = _exact_int_add(self._commons_moment, st.moment_int)
            self._commons_counts = _exact_int_add(self._commons_counts, st.class_counts)
            self._commons_n += st.n_samples
            self._acc_gram = _exact_int_add(self._acc_gram, st.gram_int)
            self._acc_moment = _exact_int_add(self._acc_moment, st.moment_int)
            self._acc_counts = _exact_int_add(self._acc_counts, st.class_counts)
            self._acc_n += st.n_samples

    def active_tenant_ids(self) -> Tuple[int, ...]:
        with self._lock:
            return tuple(sorted(self._tenants.keys()))

    def state_digest(self) -> str:
        """Canonical SHA-256 over the exact pooled integer sufficient statistics."""
        with self._lock:
            h = hashlib.sha256()
            in_i64 = (
                self._acc_gram.dtype == np.int64
                and self._acc_moment.dtype == np.int64
                and self._acc_counts.dtype == np.int64
                and _INT64_MIN <= self._acc_n <= _INT64_MAX
            )
            if in_i64:
                h.update(b"SSRS_V5_M01")
                h.update(struct.pack("<qqq", self._d, self._c, self._acc_n))
                h.update(np.ascontiguousarray(self._acc_gram, dtype=np.int64).tobytes())
                h.update(np.ascontiguousarray(self._acc_moment, dtype=np.int64).tobytes())
                h.update(np.ascontiguousarray(self._acc_counts, dtype=np.int64).tobytes())
            else:
                h.update(b"SSRS_V5_M01_WIDE")
                h.update(_encode_bigint_tlv(self._d))
                h.update(_encode_bigint_tlv(self._c))
                h.update(_encode_bigint_tlv(self._acc_n))
                for arr in (self._acc_gram, self._acc_moment, self._acc_counts):
                    for v in arr.flat:
                        h.update(_encode_bigint_tlv(int(v)))
            return h.hexdigest()

    def _solve_ridge_with_mean_locked(
        self, ridge_lambda: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        n = int(self._acc_n)
        if n <= 0:
            return (
                np.zeros((self._d, self._c), dtype=np.float64),
                np.zeros(self._c, dtype=np.float64),
                np.zeros(self._d, dtype=np.float64),
                np.zeros(self._c, dtype=np.float64),
                0,
            )
        # Exact arbitrary-precision integer centering eliminates float64 cancellation on offset features (`W2-09-S06-F05`)!
        G_py = [[int(self._acc_gram[i, j]) for j in range(self._d)] for i in range(self._d)]
        M_py = [[int(self._acc_moment[i, c]) for c in range(self._c)] for i in range(self._d)]
        c_py = [int(self._acc_counts[c]) for c in range(self._c)]
        sum_x_py = [sum(M_py[i]) for i in range(self._d)]

        gc_denom = n * self._scale * self._scale
        mc_denom = n * self._scale
        G_c = np.empty((self._d, self._d), dtype=np.float64)
        for i in range(self._d):
            sxi = sum_x_py[i]
            for j in range(i, self._d):
                num = n * G_py[i][j] - sxi * sum_x_py[j]
                try:
                    val = float(Fraction(num, gc_denom))
                except OverflowError as exc:
                    raise ValueError("Centered Gram statistic overflowed float64") from exc
                G_c[i, j] = val
                G_c[j, i] = val
        M_c = np.empty((self._d, self._c), dtype=np.float64)
        for i in range(self._d):
            sxi = sum_x_py[i]
            for c in range(self._c):
                num = n * M_py[i][c] - sxi * c_py[c]
                try:
                    M_c[i, c] = float(Fraction(num, mc_denom))
                except OverflowError as exc:
                    raise ValueError("Centered moment statistic overflowed float64") from exc
        mu_x = np.empty(self._d, dtype=np.float64)
        for i in range(self._d):
            try:
                mu_x[i] = float(Fraction(sum_x_py[i], mc_denom))
            except OverflowError as exc:
                raise ValueError("Feature mean overflowed float64") from exc
        counts = np.array([float(v) for v in c_py], dtype=np.float64)
        _require(
            bool(np.all(np.isfinite(G_c))) and bool(np.all(np.isfinite(M_c))) and bool(np.all(np.isfinite(mu_x))),
            "Centered Ridge statistics overflowed float64",
        )
        A = G_c + float(ridge_lambda) * np.eye(self._d, dtype=np.float64)
        _require(bool(np.all(np.isfinite(A))), "Ridge system matrix overflowed float64")
        try:
            W = np.linalg.solve(A, M_c)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Ridge system is singular or numerically ill-conditioned: {exc}") from exc
        _require(bool(np.all(np.isfinite(W))), "Ridge weights are non-finite")
        b = (counts / float(n)) - mu_x @ W
        _require(bool(np.all(np.isfinite(b))), "Ridge bias is non-finite")
        return W, b, mu_x, counts, n

    def solve_ridge_head(self, ridge_lambda: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Solve exact live-pooled multi-class Ridge readout `(W, b)` using cancellation-free exact integer centering."""
        require_finite_float(ridge_lambda, "ridge_lambda")
        _require(ridge_lambda > 0.0, "ridge_lambda must be strictly positive")
        with self._lock:
            W, b, _mu_x, _counts, _n = self._solve_ridge_with_mean_locked(float(ridge_lambda))
            return W, b

    def solve_lda_head(self, ridge_lambda: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Solve exact live-pooled regularized LDA readout `(W, b)` using cancellation-free exact integer within-class scatter."""
        require_finite_float(ridge_lambda, "ridge_lambda")
        _require(ridge_lambda > 0.0, "ridge_lambda must be strictly positive")
        with self._lock:
            n = int(self._acc_n)
            if n <= 0:
                return (
                    np.zeros((self._d, self._c), dtype=np.float64),
                    np.full(self._c, math.log(1e-12), dtype=np.float64),
                )
            G_py = [[int(self._acc_gram[i, j]) for j in range(self._d)] for i in range(self._d)]
            M_py = [[int(self._acc_moment[i, c]) for c in range(self._c)] for i in range(self._d)]
            c_py = [int(self._acc_counts[c]) for c in range(self._c)]
            active_cls = [c for c in range(self._c) if c_py[c] > 0]
            counts = np.array([float(v) for v in c_py], dtype=np.float64)
            means = np.zeros((self._d, self._c), dtype=np.float64)
            for c in active_cls:
                denom_c = c_py[c] * self._scale
                for i in range(self._d):
                    try:
                        means[i, c] = float(Fraction(M_py[i][c], denom_c))
                    except OverflowError as exc:
                        raise ValueError("LDA class mean overflowed float64") from exc

            # Compute exact within-class scatter S_W = (G - sum_{c} m_c m_c^T / n_c) / (n * scale^2)
            # in arbitrary-precision integer/rational arithmetic before converting to float64 (`W2-09-S06-F05`)!
            sw_scale_denom = n * self._scale * self._scale
            lcm_c = math.lcm(*(c_py[c] for c in active_cls)) if active_cls else 1
            use_lcm = lcm_c.bit_length() <= 4096
            mults = {c: lcm_c // c_py[c] for c in active_cls} if use_lcm else {}
            sw = np.empty((self._d, self._d), dtype=np.float64)
            for i in range(self._d):
                for j in range(i, self._d):
                    if use_lcm:
                        num = lcm_c * G_py[i][j] - sum(mults[c] * M_py[i][c] * M_py[j][c] for c in active_cls)
                        q_val = Fraction(num, lcm_c * sw_scale_denom)
                    else:
                        q_val = (
                            Fraction(G_py[i][j], 1)
                            - sum((Fraction(M_py[i][c] * M_py[j][c], c_py[c]) for c in active_cls), Fraction(0, 1))
                        ) / sw_scale_denom
                    try:
                        v = float(q_val)
                    except OverflowError as exc:
                        raise ValueError("LDA within-class scatter overflowed float64") from exc
                    sw[i, j] = v
                    sw[j, i] = v
            _require(bool(np.all(np.isfinite(sw))) and bool(np.all(np.isfinite(means))), "LDA statistics overflowed float64")
            cov = sw + float(ridge_lambda) * np.eye(self._d, dtype=np.float64)
            _require(bool(np.all(np.isfinite(cov))), "LDA covariance matrix overflowed float64")
            try:
                W = np.linalg.solve(cov, means)
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"LDA system is singular or numerically ill-conditioned: {exc}") from exc
            _require(bool(np.all(np.isfinite(W))), "LDA weights are non-finite")
            priors = np.maximum(counts, 1e-12) / float(n)
            b = -0.5 * np.sum(means * W, axis=0) + np.log(priors)
            _require(bool(np.all(np.isfinite(b))), "LDA bias is non-finite")
            return W, b

    def predict_ridge(
        self,
        X: np.ndarray,
        *,
        ridge_lambda: float = 1.0,
        support_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict class labels using the exact live-pooled Ridge head (centered inference avoids offset cancellation)."""
        require_finite_float(ridge_lambda, "ridge_lambda")
        _require(ridge_lambda > 0.0, "ridge_lambda must be strictly positive")
        if isinstance(X, np.ma.MaskedArray):
            raise ValueError("MaskedArray is forbidden for X")
        X_arr = require_finite_array(X, "X", ndim=2, expected_shape=(None, self._d), dtype=np.float64)
        with self._lock:
            W, b, mu_x, counts, n = self._solve_ridge_with_mean_locked(float(ridge_lambda))
        if n > 0:
            logits = (X_arr - mu_x[None, :]) @ W + (counts / float(n))[None, :]
        else:
            logits = X_arr @ W + b[None, :]
        if support_mask is not None:
            return public_support_filter_predict(logits, support_mask)
        return np.argmax(logits, axis=1).astype(np.int64)


# ============================================================================
# 2. Submodular Consent Coverage & Public Support Gating (`V5-M02`)
# ============================================================================


def submodular_consent_coverage_select(
    donor_concepts: Sequence[Set[int]],
    concept_weights: Dict[int, float],
    quota: int,
) -> Tuple[Tuple[int, ...], float]:
    """Greedy `(1 - 1/e)` monotone submodular consent allocation (`V5-M02`)."""
    require_strict_int(quota, "quota")
    _require(quota >= 0, "quota must be >= 0")
    clean_weights: Dict[int, float] = {}
    for ck, cw in concept_weights.items():
        clean_weights[ck] = require_finite_float(cw, f"concept_weights[{ck!r}]", min_value=0.0)
    chosen: List[int] = []
    covered: Set[int] = set()
    used: Set[int] = set()
    total_val = 0.0
    for _ in range(min(int(quota), len(donor_concepts))):
        best_i = -1
        best_gain = -1.0
        for i, cset in enumerate(donor_concepts):
            if i in used:
                continue
            gain = sum(clean_weights.get(c, 1.0) for c in cset if c not in covered)
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i < 0 or best_gain <= 0.0:
            break
        chosen.append(best_i)
        used.add(best_i)
        covered.update(donor_concepts[best_i])
        total_val += best_gain
    return tuple(chosen), total_val


def public_support_filter_predict(logits: np.ndarray, support_mask: np.ndarray) -> np.ndarray:
    """Training-only public support filter preserving all in-support argmax winners (`V5-M02`).

    Selects strictly over supported indices with finite scores; returns `-1` (explicit abstention)
    for any row that has no finite usable score within the remaining public support.
    """
    if isinstance(logits, np.ma.MaskedArray) or isinstance(support_mask, np.ma.MaskedArray):
        raise ValueError("MaskedArray is forbidden in public_support_filter_predict")
    raw_l = np.asarray(logits)
    _require(raw_l.dtype.kind in ("f", "i", "u"), f"logits must be numeric (got dtype={raw_l.dtype})")
    raw_mask = np.asarray(support_mask)
    _require(raw_mask.dtype == np.bool_, "support_mask must be a boolean array")
    mask = raw_mask.reshape(-1)
    _require(raw_l.ndim == 2 and raw_l.shape[1] == mask.size and bool(np.any(mask)), "invalid logits/support_mask")
    supported_idx = np.flatnonzero(mask)
    # Exact integer argmax without lossy float64 cast for int64/uint64 logits (`W5-02-S07-F06`)
    if raw_l.dtype.kind in ("i", "u"):
        sup_int = raw_l[:, supported_idx]
        if sup_int.shape[0] == 0:
            return np.zeros((0,), dtype=np.int64)
        local_best = np.argmax(sup_int, axis=1)
        return supported_idx[local_best].astype(np.int64)
    L = np.asarray(raw_l, dtype=np.float64)
    sup_scores = L[:, supported_idx]
    if bool(np.any(np.isnan(sup_scores))) or bool(np.any(np.isposinf(sup_scores))):
        raise ValueError("supported logits must not contain NaN or +inf")
    finite_mask = np.isfinite(sup_scores)
    has_usable = np.any(finite_mask, axis=1)
    out = np.full(L.shape[0], -1, dtype=np.int64)
    if bool(np.any(has_usable)):
        usable_rows = np.flatnonzero(has_usable)
        local_best = np.argmax(sup_scores[usable_rows], axis=1)
        out[usable_rows] = supported_idx[local_best].astype(np.int64)
    return out


# ============================================================================
# 3. Versioned Two-Tier Directory & Multi-Site Orthogonal Robe Cascades (`V5-M03..M06`)
# ============================================================================


class VersionedTwoTierDirectory:
    """Thread-safe epoch-versioned two-tier directory with atomic epoch adoption & sticky erasures (`V5-M03`)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._public_epoch: int = 0
        self._public_payload: Dict[int, bytes] = {}
        self._private_rows: Dict[int, List[bytes]] = {}
        self._excised_owners: Set[int] = set()

    @property
    def public_epoch(self) -> int:
        with self._lock:
            return self._public_epoch

    def adopt_public_epoch(self, public_entries: Dict[int, bytes]) -> int:
        if not isinstance(public_entries, dict):
            raise TypeError(f"public_entries must be a dict, got {type(public_entries).__name__}.")
        # Validate and copy ALL entries BEFORE mutating _public_epoch or _public_payload (`W2-09-S06-F08`)
        new_payload: Dict[int, bytes] = {}
        for k, v in public_entries.items():
            ik = require_strict_int(k, "public_entries key")
            if not isinstance(v, (bytes, bytearray, memoryview)):
                raise TypeError(f"public_entries[{ik}] must be bytes-like, got {type(v).__name__}.")
            new_payload[ik] = bytes(v)
        with self._lock:
            self._public_epoch += 1
            self._public_payload = new_payload
            return self._public_epoch

    def write_private(self, owner_id: int, payload: bytes) -> bool:
        oid = require_strict_int(owner_id, "owner_id")
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}.")
        raw = bytes(payload)
        with self._lock:
            if oid in self._excised_owners:
                return False
            rows = self._private_rows.setdefault(oid, [])
            if raw not in rows:  # Idempotent delayed write retries (`V5-M03`)
                rows.append(raw)
            return True

    def excise_owner(self, owner_id: int) -> None:
        oid = require_strict_int(owner_id, "owner_id")
        with self._lock:
            self._excised_owners.add(oid)
            self._private_rows.pop(oid, None)

    def read_port(self, owner_id: int, expected_epoch: int) -> Tuple[bool, Tuple[int, int], Tuple[bytes, ...]]:
        """Atomically validate `(epoch, owner_row_count)` stamp and return foreign-isolated port bytes."""
        oid = require_strict_int(owner_id, "owner_id")
        exp = require_strict_int(expected_epoch, "expected_epoch")
        with self._lock:
            if exp != self._public_epoch:
                return False, (self._public_epoch, 0), ()
            priv = tuple(self._private_rows.get(oid, ())) if oid not in self._excised_owners else ()
            pub = tuple(self._public_payload[k] for k in sorted(self._public_payload))
            return True, (self._public_epoch, len(priv)), pub + priv


def exact_reflection_budget_width(
    contrast_dim: int,
    layer_rank: int,
    initial_rank: int,
    max_reflections: int,
) -> Tuple[int, int, int]:
    """Exact `V5-M05` reflection-budget law returning `(opt_rank, min_reflections, min_extra_width)`."""
    for v, nm in ((contrast_dim, "contrast_dim"), (layer_rank, "layer_rank"), (initial_rank, "initial_rank"), (max_reflections, "max_reflections")):
        require_strict_int(v, nm)
        _require(v >= 0, f"{nm} must be >= 0")
    _require(initial_rank <= min(contrast_dim, layer_rank), "initial_rank cannot exceed min(d, r)")
    opt_rank = min(contrast_dim, layer_rank, initial_rank + max_reflections)
    min_refl = min(contrast_dim, layer_rank) - initial_rank
    min_width = max(0, contrast_dim - layer_rank, contrast_dim - initial_rank - max_reflections)
    return int(opt_rank), int(min_refl), int(min_width)


class MultiSiteOrthogonalRobeCascade:
    """Thread-safe multi-layer (`L >= 2`) routed Householder robe cascade with atomic LIFO pull-off (`V5-M04`)."""

    def __init__(self, weights: Sequence[np.ndarray]) -> None:
        _require(len(weights) >= 2, "cascade requires at least 2 frozen layers")
        self._lock = threading.RLock()
        self._weights = [require_finite_array(W, f"W[{idx}]", ndim=2, dtype=np.float64).copy() for idx, W in enumerate(weights)]
        self._robes: Dict[int, HouseholderRobe] = {}

    def install_site(self, site_idx: int, axis: np.ndarray) -> None:
        s_idx = require_strict_int(site_idx, "site_idx", min_value=0, max_value=len(self._weights) - 1)
        robe = HouseholderRobe(axis)
        with self._lock:
            self._robes[s_idx] = robe

    def pull_off_site(self, site_idx: int) -> bool:
        s_idx = require_strict_int(site_idx, "site_idx", min_value=0, max_value=len(self._weights) - 1)
        with self._lock:
            return self._robes.pop(s_idx, None) is not None

    def pull_off_all_lifo(self) -> None:
        with self._lock:
            for site_idx in sorted(list(self._robes.keys()), reverse=True):
                self._robes.pop(site_idx, None)

    def forward(self, x: np.ndarray, *, apply_relu: bool = True) -> np.ndarray:
        if type(apply_relu) is not bool:
            raise ValueError("apply_relu must be bool")
        h = require_finite_array(x, "x", dtype=np.float64)
        # Snapshot the entire active robe dictionary atomically so forward() never sees mixed-epoch robes (`W2-09-S06-F08`)!
        with self._lock:
            robes_snap = dict(self._robes)
        for idx, W in enumerate(self._weights):
            robe = robes_snap.get(idx)
            if robe is not None:
                h = robe.apply(h)
            h = h @ W.T
            if apply_relu and idx + 1 < len(self._weights):
                h = np.maximum(h, 0.0)
        return h


__all__ = [
    "SSRSTenantStats",
    "IntegerSufficientStatisticBank",
    "submodular_consent_coverage_select",
    "public_support_filter_predict",
    "VersionedTwoTierDirectory",
    "exact_reflection_budget_width",
    "MultiSiteOrthogonalRobeCascade",
]
