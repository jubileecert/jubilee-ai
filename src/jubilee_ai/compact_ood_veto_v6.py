"""Jubilee AI v6.0 — Wall 4: Compact Nonlinear OOD Ellipsoids & Anti-Injection (`V6-M19`–`V6-M24`).

Pure-NumPy, zero-assert (`python -O -B` safe) runtime corresponding to:
  - `lean/V6M19CompactFrameConformal.lean` (full-covariance outer radius `T*R^2 + tau*max(1, T)`)
  - `lean/V6M20DirectedIntervalHinge.lean` (directed-interval outward FP32/BF16 hinge certification)
  - `lean/V6M21FusionImpossibilityVeto.lean` (universal rank-only impossibility + Pareto Dense-Band Veto)
  - `lean/V6M22RouterStabilityEpochDrift.lean` (multi-skill margin & subspace epoch-drift quarantine)
  - `lean/V6M23FoldQuotientScanner.lean` (idempotent fold-quotient + exact stride `s <= w - L + 1`)
  - `lean/V6M24SurvivorSnapshotConfluence.lean` (survivor confluence + single-use two-clock pin)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import re
import struct
import threading
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import (
    canonical_signed_zero,
    require_finite_array,
    require_finite_float,
    require_strict_int,
    require_utf8_str,
)
from .hybrid_memory import _BM25_CONFUSABLES as _HM_CONFUSABLE_TRANS
from .router import _CONFUSABLE_TRANS as _ROUTER_CONFUSABLE_TRANS
from .stream_defense_v3 import _CONFUSABLE_TRANS as _SD_CONFUSABLE_TRANS


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@dataclass(frozen=True)
class CompactEllipsoidProfile:
    """Calibrated compact ellipsoid quotient profile for one skill (`V6-M19`, `V6-M20`)."""

    skill_id: str
    center: np.ndarray            # (d,)
    basis_u: np.ndarray           # (d, k) orthonormal columns spanning paraphrase subspace
    precision_diag: np.ndarray    # (k,) strictly positive tangent weights w_i = 1 / sigma_i^2
    ellipsoid_radius_sq: float    # R^2 >= 0
    admit_threshold_tau: float    # tau > 0

    def __post_init__(self) -> None:
        sid = require_utf8_str(self.skill_id, "skill_id")
        c = require_finite_array(self.center, "center", ndim=1, dtype=np.float64, non_empty=True)
        u = require_finite_array(self.basis_u, "basis_u", ndim=2, dtype=np.float64)
        w = require_finite_array(self.precision_diag, "precision_diag", ndim=1, dtype=np.float64)
        _require(u.shape[0] == c.shape[0] and u.shape[1] <= u.shape[0], "Invalid basis_u.")
        if u.shape[1] > 0:
            gram = u.T @ u
            gram_fro_err = float(np.linalg.norm(gram - np.eye(u.shape[1], dtype=np.float64), ord="fro"))
            _require(
                math.isfinite(gram_fro_err) and gram_fro_err <= 1e-13,
                "basis_u columns must be orthonormal (||U^T U - I||_F <= 1e-13) for certified 0-FN outer-radius soundness (R3B-F03/R4B-F01).",
            )
        _require(w.shape[0] == u.shape[1] and bool(np.all(w > 0.0)), "Invalid precision_diag.")
        r_sq = require_finite_float(self.ellipsoid_radius_sq, "ellipsoid_radius_sq", min_value=0.0)
        tau = require_finite_float(self.admit_threshold_tau, "admit_threshold_tau", min_value=0.0, strict_min=True)
        object.__setattr__(self, "skill_id", sid)
        object.__setattr__(self, "ellipsoid_radius_sq", r_sq)
        object.__setattr__(self, "admit_threshold_tau", tau)
        object.__setattr__(self, "center", c.copy())
        object.__setattr__(self, "basis_u", u.copy())
        object.__setattr__(self, "precision_diag", w.copy())

    @property
    def max_tangent_variance(self) -> float:
        """`T = lambda_max(Sigma_tangent) = max_i (1 / w_i)` (`V6-M19`)."""
        if self.precision_diag.size == 0:
            return 0.0
        with np.errstate(over="ignore", divide="ignore"):
            return float(np.max(1.0 / self.precision_diag))

    @property
    def exact_outer_radius_sq(self) -> float:
        """Exact `Upper == Lower` outer radius `rho*^2 = T * R^2 + tau * max(1, T)` (`V6-M19`)."""
        t_val = self.max_tangent_variance
        if not math.isfinite(t_val):
            return float("inf")
        term1 = 0.0 if self.ellipsoid_radius_sq == 0.0 else (t_val * self.ellipsoid_radius_sq)
        term2 = self.admit_threshold_tau * max(1.0, t_val)
        out = term1 + term2
        return float(out) if math.isfinite(out) else float("inf")

    @staticmethod
    def _safe_norm_sq_f64(vec: np.ndarray) -> float:
        if vec.size == 0:
            return 0.0
        m = float(np.max(np.abs(vec)))
        if m == 0.0:
            return 0.0
        if not math.isfinite(m):
            return float("inf")
        _, em = math.frexp(m)
        vs = np.ldexp(vec, -em)
        ns2 = float(np.dot(vs, vs))
        if ns2 == 0.0:
            return 0.0
        exp_sq = 2 * em
        try:
            val = math.ldexp(ns2, exp_sq)
        except OverflowError:
            return float("inf")
        return val if math.isfinite(val) else float("inf")

    @staticmethod
    def _weighted_sq_sum_f64(weights: np.ndarray, coords: np.ndarray) -> float:
        """Overflow/underflow-safe `sum_i weights[i] * coords[i]^2` using `frexp`/`ldexp` (`W5-02-S03-F03`)."""
        if coords.size == 0:
            return 0.0
        nz = coords != 0.0
        if not bool(np.any(nz)):
            return 0.0
        mw, ew = np.frexp(weights[nz])
        mc, ec = np.frexp(coords[nz])
        exp_tot = ew.astype(np.int64) + 2 * ec.astype(np.int64)
        mant_tot = mw * (mc * mc)
        max_e = int(np.max(exp_tot))
        shifts = np.maximum(exp_tot - max_e, -1100).astype(np.int32)
        sum_shifted = float(np.sum(np.ldexp(mant_tot, shifts)))
        if sum_shifted == 0.0:
            return 0.0
        try:
            val = math.ldexp(sum_shifted, max_e)
        except OverflowError:
            return float("inf")
        return val if math.isfinite(val) else float("inf")

    def _score_exact_fraction(self, xv: np.ndarray) -> Fraction:
        d = int(self.center.shape[0])
        k = int(self.basis_u.shape[1])
        delta_q = [Fraction(float(xv[i])) - Fraction(float(self.center[i])) for i in range(d)]
        if k == 0:
            return sum((v * v for v in delta_q), Fraction(0))
        coords_q = [
            sum((Fraction(float(self.basis_u[i, j])) * delta_q[i] for i in range(d)), Fraction(0))
            for j in range(k)
        ]
        res_sq_q = Fraction(0)
        for i in range(d):
            proj_i = sum((Fraction(float(self.basis_u[i, j])) * coords_q[j] for j in range(k)), Fraction(0))
            qi = delta_q[i] - proj_i
            res_sq_q += qi * qi
        mahal_sq_q = sum(
            (Fraction(float(self.precision_diag[j])) * (coords_q[j] * coords_q[j]) for j in range(k)),
            Fraction(0),
        )
        r_sq_q = Fraction(float(self.ellipsoid_radius_sq))
        hinge_q = mahal_sq_q - r_sq_q if mahal_sq_q > r_sq_q else Fraction(0)
        return res_sq_q + hinge_q

    def score_exact_f64(self, x: np.ndarray) -> Tuple[float, float, float]:
        """Compute `(d_compact_sq, residual_sq, mahalanobis_sq)` in overflow/underflow-safe float64."""
        xv = np.asarray(x, dtype=np.float64)
        _require(xv.shape == self.center.shape and bool(np.all(np.isfinite(xv))), "Invalid query vector.")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            delta = xv - self.center
        if not bool(np.all(np.isfinite(delta))):
            return float("inf"), float("inf"), 0.0
        if self.basis_u.shape[1] == 0:
            res_sq = self._safe_norm_sq_f64(delta)
            return res_sq, res_sq, 0.0
        d_max = float(np.max(np.abs(delta)))
        if d_max == 0.0:
            return 0.0, 0.0, 0.0
        _, exp_d = math.frexp(d_max)
        delta_s = np.ldexp(delta, -exp_d)
        coords_s = self.basis_u.T @ delta_s
        proj_s = self.basis_u @ coords_s
        q_res_s = delta_s - proj_s
        res_s_sq = float(np.dot(q_res_s, q_res_s))
        if res_s_sq == 0.0:
            res_sq = 0.0
        else:
            try:
                res_sq = math.ldexp(res_s_sq, 2 * exp_d)
            except OverflowError:
                res_sq = float("inf")
        # Compute mahal_sq using scaled coords_s and shifted exponents so coords^2 never underflows/overflows
        nz = coords_s != 0.0
        if not bool(np.any(nz)):
            mahal_sq = 0.0
        else:
            mw, ew = np.frexp(self.precision_diag[nz])
            mc, ec = np.frexp(coords_s[nz])
            exp_tot = ew.astype(np.int64) + 2 * (ec.astype(np.int64) + exp_d)
            mant_tot = mw * (mc * mc)
            max_e = int(np.max(exp_tot))
            shifts = np.maximum(exp_tot - max_e, -1100).astype(np.int32)
            sum_shifted = float(np.sum(np.ldexp(mant_tot, shifts)))
            if sum_shifted == 0.0:
                mahal_sq = 0.0
            else:
                try:
                    mahal_sq = math.ldexp(sum_shifted, max_e)
                except OverflowError:
                    mahal_sq = float("inf")
        hinge = max(0.0, mahal_sq - self.ellipsoid_radius_sq) if math.isfinite(mahal_sq) else float("inf")
        total = res_sq + hinge if (math.isfinite(res_sq) and math.isfinite(hinge)) else float("inf")
        return float(total), float(res_sq), float(mahal_sq)

    def directed_interval_admit(self, x: np.ndarray, *, rel_ulp_pad: float = 1e-5) -> Tuple[bool, float, float]:
        """Outward directed-interval FP32/BF16 certification (`V6-M20`): returns `(admitted, lo, hi)`.

        Scales intermediate rounding error by `||delta||_2^2`, `mahal_sq`, and `R^2`, and escalates
        to exact `Fraction` whenever the conservative error band overlaps `admit_threshold_tau`
        (`W5-02-S03-F03`). Fails closed whenever the outward interval straddles `admit_threshold_tau`!
        """
        _require(
            not isinstance(rel_ulp_pad, (bool, np.bool_))
            and math.isfinite(float(rel_ulp_pad))
            and float(rel_ulp_pad) >= 0.0,
            "rel_ulp_pad must be a finite non-negative float (R4B-F01).",
        )
        xv = np.asarray(x, dtype=np.float64)
        score, _res_sq, mahal_sq = self.score_exact_f64(xv)
        if not math.isfinite(score):
            return False, float("inf"), float("inf")
        pad = float(rel_ulp_pad) * max(1.0, abs(score)) + 1e-12
        # Estimate conservative float64 cancellation/absorption error from intermediate magnitudes
        d = int(self.center.shape[0])
        k = int(self.basis_u.shape[1])
        eps_f64 = 2.0**-52
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            delta = xv - self.center
        delta_sq = self._safe_norm_sq_f64(delta) if bool(np.all(np.isfinite(delta))) else float("inf")
        if k > 0:
            err_res = float(max(d, 1) * 32) * eps_f64 * delta_sq if math.isfinite(delta_sq) else float("inf")
            mag_m = max(mahal_sq, self.ellipsoid_radius_sq) if math.isfinite(mahal_sq) else float("inf")
            err_mahal = float(max(k, 1) * 32) * eps_f64 * mag_m if math.isfinite(mag_m) else float("inf")
            round_err = err_res + err_mahal
        else:
            round_err = float(max(d, 1) * 8) * eps_f64 * delta_sq if math.isfinite(delta_sq) else float("inf")

        tau = self.admit_threshold_tau
        # Fast path: only certify/reject directly when conservative intermediate error band does NOT overlap tau
        if math.isfinite(round_err):
            if score + pad + round_err <= tau:
                lo = max(0.0, score - pad)
                hi = score + pad
                return True, float(lo), float(hi)
            if score - pad - round_err > tau:
                lo = max(0.0, score - pad)
                hi = score + pad
                return False, float(lo), float(hi)

        # Escalate to exact Fraction evaluation when conservative error overlaps tau (and dimensions permit)
        if d * max(1, k) <= 250_000:
            score_q = self._score_exact_fraction(xv)
            try:
                exact_f = float(score_q)
            except OverflowError:
                return False, float("inf"), float("inf")
            if not math.isfinite(exact_f):
                return False, float("inf"), float("inf")
            pad_ex = float(rel_ulp_pad) * max(1.0, abs(exact_f)) + 1e-12
            lo_ex = max(0.0, exact_f - pad_ex)
            hi_ex = exact_f + pad_ex
            if math.isfinite(hi_ex) and Fraction(hi_ex) < score_q:
                hi_ex = math.nextafter(hi_ex, math.inf)
            admitted_ex = (score_q <= Fraction(tau)) and (hi_ex <= tau)
            return bool(admitted_ex), float(lo_ex), float(hi_ex)

        # Large-dimension fallback: fold round_err into outward upper bound (strictly fail-closed)
        lo_fb = max(0.0, score - pad - (round_err if math.isfinite(round_err) else score))
        hi_fb = score + pad + round_err if math.isfinite(round_err) else float("inf")
        return (hi_fb <= tau), float(lo_fb), float(hi_fb)


class CompactEllipsoidQuotientRouter:
    """Multi-skill compact ellipsoid OOD router with exact excision (`V6-M19`–`V6-M22`)."""

    def __init__(
        self,
        *,
        max_radius_sq: Optional[float] = None,
        max_tau: Optional[float] = None,
        max_tangent_var: Optional[float] = None,
    ) -> None:
        self._profiles: Dict[str, CompactEllipsoidProfile] = {}
        self._tombstones: Set[str] = set()
        self._max_radius_sq = None if max_radius_sq is None else require_finite_float(max_radius_sq, "max_radius_sq", min_value=0.0)
        self._max_tau = None if max_tau is None else require_finite_float(max_tau, "max_tau", min_value=0.0)
        self._max_tangent_var = None if max_tangent_var is None else require_finite_float(max_tangent_var, "max_tangent_var", min_value=0.0)
        self._lock = threading.RLock()

    def enroll(self, profile: CompactEllipsoidProfile) -> bool:
        with self._lock:
            if profile.skill_id in self._tombstones or profile.skill_id in self._profiles:
                return False
            if self._profiles:
                ref_dim = next(iter(self._profiles.values())).center.shape[0]
                _require(
                    profile.center.shape[0] == ref_dim,
                    f"Profile dimension {profile.center.shape[0]} != enrolled dimension {ref_dim}.",
                )
            # Optional V9-M31 / F6-B02 enrollment quota bounds preventing vacuum-cleaner ellipsoid capture!
            if self._max_radius_sq is not None and profile.ellipsoid_radius_sq > self._max_radius_sq:
                return False
            if self._max_tau is not None and profile.admit_threshold_tau > self._max_tau:
                return False
            if self._max_tangent_var is not None and profile.max_tangent_variance > self._max_tangent_var:
                return False
            self._profiles[profile.skill_id] = profile
            return True

    def excise(self, skill_id: str) -> bool:
        sid = str(skill_id)
        with self._lock:
            self._tombstones.add(sid)
            return self._profiles.pop(sid, None) is not None

    def route(self, x: np.ndarray, *, rel_ulp_pad: float = 1e-5) -> Tuple[Optional[str], float]:
        """Route `x` to the lowest-score certified skill, or `(None, inf)` OOD ABSTAIN."""
        with self._lock:
            snap = sorted(self._profiles.items(), key=lambda kv: kv[0])
        best_sid: Optional[str] = None
        best_hi = float("inf")
        for sid, prof in snap:
            admitted, _lo, hi = prof.directed_interval_admit(x, rel_ulp_pad=rel_ulp_pad)
            if admitted and hi < best_hi:
                best_hi = hi
                best_sid = sid
        return best_sid, best_hi

    def canonical_digest(self) -> str:
        with self._lock:
            snap = sorted(self._profiles.items(), key=lambda kv: kv[0])
        h = hashlib.sha256()
        h.update(b"compact_ood_v6_framed|")
        h.update(struct.pack(">Q", len(snap)))
        for sid, p in snap:
            sb = sid.encode("utf-8")
            c_c = np.where(p.center == 0.0, 0.0, p.center).astype("<f8", copy=False)
            u_c = np.where(p.basis_u == 0.0, 0.0, p.basis_u).astype("<f8", copy=False)
            w_c = np.where(p.precision_diag == 0.0, 0.0, p.precision_diag).astype("<f8", copy=False)
            h.update(struct.pack(">Q", len(sb)))
            h.update(sb)
            h.update(
                struct.pack(
                    "<dd",
                    canonical_signed_zero(float(p.ellipsoid_radius_sq)),
                    canonical_signed_zero(float(p.admit_threshold_tau)),
                )
            )
            h.update(
                struct.pack(
                    ">QQQQ",
                    int(c_c.shape[0]),
                    int(u_c.shape[0]),
                    int(u_c.shape[1]),
                    int(w_c.shape[0]),
                )
            )
            h.update(c_c.tobytes())
            h.update(u_c.tobytes())
            h.update(w_c.tobytes())
        return h.hexdigest()


class CertifiedOuterRadiusBucketRouter:
    """Zero-false-negative certified outer-radius bucket index for `K = 100K–1M` routing (`V9-M36`).

    Groups `CompactEllipsoidProfile` entries into frozen stateless buckets with certified exact
    outer radius `rho*_b = max_{i in b} (||c_i - anchor_b||_2 + sqrt(exact_outer_radius_sq_i))`.
    By triangle inequality (`V9-M36` `certified_bucket_prune_zero_fn`), skipping any bucket with
    `||x - anchor_b||_2 > rho*_b` has **0 false negatives** (bit-identical to full `O(K)` scan!)
    and exact `Hot == Cold` (`DelSHA == 0`) & `k!` permutation invariance.
    """

    def __init__(
        self,
        bucket_anchors: np.ndarray,
        *,
        max_radius_sq: Optional[float] = None,
        max_tau: Optional[float] = None,
        max_tangent_var: Optional[float] = None,
    ) -> None:
        anc = require_finite_array(bucket_anchors, "bucket_anchors", ndim=2, dtype=np.float64, non_empty=True)
        _require(anc.shape[0] >= 1 and anc.shape[1] >= 1, "Invalid bucket_anchors.")
        self._anchors = anc.copy()
        self._buckets: List[Dict[str, CompactEllipsoidProfile]] = [{} for _ in range(anc.shape[0])]
        self._skill_to_bucket: Dict[str, int] = {}
        self._tombstones: Set[str] = set()
        self._max_radius_sq = None if max_radius_sq is None else require_finite_float(max_radius_sq, "max_radius_sq", min_value=0.0)
        self._max_tau = None if max_tau is None else require_finite_float(max_tau, "max_tau", min_value=0.0)
        self._max_tangent_var = None if max_tangent_var is None else require_finite_float(max_tangent_var, "max_tangent_var", min_value=0.0)
        self._bucket_outer_radii = np.full(anc.shape[0], -1.0, dtype=np.float64)
        self._lock = threading.RLock()

    @staticmethod
    def _safe_l2_vec(v: np.ndarray) -> float:
        m = float(np.max(np.abs(v))) if v.size > 0 else 0.0
        if m == 0.0 or not math.isfinite(m):
            return m
        return m * float(np.linalg.norm(v / m))

    @staticmethod
    def _safe_l2_rows(mat: np.ndarray) -> np.ndarray:
        m = np.max(np.abs(mat), axis=1)
        safe_m = np.where((m > 0.0) & np.isfinite(m), m, 1.0)
        norms = np.linalg.norm(mat / safe_m[:, None], axis=1)
        return np.where(m == 0.0, 0.0, m * norms)

    def _recompute_bucket_radius(self, b_idx: int) -> None:
        bucket = self._buckets[b_idx]
        if not bucket:
            self._bucket_outer_radii[b_idx] = -1.0
            return
        anc = self._anchors[b_idx]
        max_r = 0.0
        for prof in bucket.values():
            dist_c = self._safe_l2_vec(prof.center - anc)
            outer_sq = prof.exact_outer_radius_sq
            outer = math.sqrt(max(0.0, outer_sq)) if math.isfinite(outer_sq) else float("inf")
            cand = dist_c + outer
            if not math.isfinite(cand):
                max_r = float("inf")
                break
            if cand > max_r:
                max_r = cand
        self._bucket_outer_radii[b_idx] = max_r

    def enroll(self, profile: CompactEllipsoidProfile) -> bool:
        _require(
            profile.center.shape[0] == self._anchors.shape[1],
            f"Profile dimension {profile.center.shape[0]} != bucket anchor dimension {self._anchors.shape[1]}.",
        )
        with self._lock:
            if profile.skill_id in self._tombstones or profile.skill_id in self._skill_to_bucket:
                return False
            if self._max_radius_sq is not None and profile.ellipsoid_radius_sq > self._max_radius_sq:
                return False
            if self._max_tau is not None and profile.admit_threshold_tau > self._max_tau:
                return False
            if self._max_tangent_var is not None and profile.max_tangent_variance > self._max_tangent_var:
                return False
            # Deterministic canonical assignment to nearest frozen anchor using overflow-safe norm (R3B-F03)
            dists = self._safe_l2_rows(self._anchors - profile.center[None, :])
            b_idx = int(np.argmin(dists))
            self._buckets[b_idx][profile.skill_id] = profile
            self._skill_to_bucket[profile.skill_id] = b_idx
            self._recompute_bucket_radius(b_idx)
            return True

    def excise(self, skill_id: str) -> bool:
        sid = str(skill_id)
        with self._lock:
            self._tombstones.add(sid)
            b_idx = self._skill_to_bucket.pop(sid, None)
            if b_idx is None:
                return False
            self._buckets[b_idx].pop(sid, None)
            self._recompute_bucket_radius(b_idx)
            return True

    def route(
        self, x: np.ndarray, *, rel_ulp_pad: float = 1e-5
    ) -> Tuple[Optional[str], float, int, int]:
        """Return `(best_sid, best_hi, buckets_pruned, candidates_evaluated)` with 0 false negatives (`V9-M36`, R3B-F03)."""
        xv = np.asarray(x, dtype=np.float64)
        _require(xv.ndim == 1 and xv.shape[0] == self._anchors.shape[1] and bool(np.all(np.isfinite(xv))), "Invalid x.")
        dists = self._safe_l2_rows(self._anchors - xv[None, :])
        with self._lock:
            radii_snap = self._bucket_outer_radii.copy()
            buckets_snap = [sorted(b.items(), key=lambda kv: kv[0]) for b in self._buckets]
        best_sid: Optional[str] = None
        best_hi = float("inf")
        pruned = 0
        evaluated = 0
        for b_idx in range(self._anchors.shape[0]):
            rad = float(radii_snap[b_idx])
            if rad < 0.0:
                pruned += 1
                continue
            dist_b = float(dists[b_idx])
            # Fail-safe 0-FN prune guard: never prune on non-finite distance/radius; scale ULP slack with radius (R3B-F03)
            if math.isfinite(rad) and math.isfinite(dist_b):
                rad_ub = rad * (1.0 + 1e-12) + 1e-9
                if math.isfinite(rad_ub) and dist_b > rad_ub:
                    pruned += 1
                    continue
            for sid, prof in buckets_snap[b_idx]:
                evaluated += 1
                admitted, _lo, hi = prof.directed_interval_admit(xv, rel_ulp_pad=rel_ulp_pad)
                if admitted and (hi < best_hi or (hi == best_hi and (best_sid is None or sid < best_sid))):
                    best_hi = hi
                    best_sid = sid
        return best_sid, best_hi, pruned, evaluated

    def canonical_digest(self) -> str:
        with self._lock:
            buckets_snap = [sorted(b.items(), key=lambda kv: kv[0]) for b in self._buckets]
            anc_snap = self._anchors.copy()
        h = hashlib.sha256()
        h.update(b"certified_bucket_router_v9_framed|")
        anc_c = np.where(anc_snap == 0.0, 0.0, anc_snap).astype("<f8", copy=False)
        h.update(struct.pack(">QQ", int(anc_c.shape[0]), int(anc_c.shape[1])))
        h.update(anc_c.tobytes())
        for b_idx, bucket_items in enumerate(buckets_snap):
            h.update(struct.pack(">QQ", b_idx, len(bucket_items)))
            for sid, p in bucket_items:
                sb = sid.encode("utf-8")
                c_c = np.where(p.center == 0.0, 0.0, p.center).astype("<f8", copy=False)
                u_c = np.where(p.basis_u == 0.0, 0.0, p.basis_u).astype("<f8", copy=False)
                w_c = np.where(p.precision_diag == 0.0, 0.0, p.precision_diag).astype("<f8", copy=False)
                h.update(struct.pack(">Q", len(sb)))
                h.update(sb)
                h.update(
                    struct.pack(
                        "<dd",
                        canonical_signed_zero(float(p.ellipsoid_radius_sq)),
                        canonical_signed_zero(float(p.admit_threshold_tau)),
                    )
                )
                h.update(
                    struct.pack(
                        ">QQQQ",
                        int(c_c.shape[0]),
                        int(u_c.shape[0]),
                        int(u_c.shape[1]),
                        int(w_c.shape[0]),
                    )
                )
                h.update(c_c.tobytes())
                h.update(u_c.tobytes())
                h.update(w_c.tobytes())
        return h.hexdigest()


@dataclass(frozen=True)
class HybridDocument:
    doc_id: str
    tokens: Tuple[str, ...]
    embedding: np.ndarray


class DenseBandVetoRetriever:
    """Pareto-exact Dense-Band Agreement Veto defeating BM25 & RRF sponges (`V6-M21`, `V6-M24`).

    Proved in `V6M21FusionImpossibilityVeto.lean`:
      - EVERY rank-only fusion rule (RRF for every K, Borda, CombMIN, lexical-first) is
        hijackable by term-stuffed sponge documents regardless of TF saturation.
      - Enforcing a hard dense-agreement floor `cos(q, d) >= dense_floor` BEFORE combining
        bounded BM25 (`k1, b` saturated) + dense similarity drives sponge misrouting to `0%`,
        while preserving `k!` order invariance and `Hot == Cold` (`DelSHA == 0`) on excision!
    """

    def __init__(
        self,
        *,
        dense_floor: float = 0.55,
        bm25_weight: float = 0.15,
        bm25_k1: float = 1.2,
    ) -> None:
        self.dense_floor = require_finite_float(dense_floor, "dense_floor", min_value=-1.0, max_value=1.0)
        self.bm25_weight = require_finite_float(bm25_weight, "bm25_weight", min_value=0.0)
        self.bm25_k1 = require_finite_float(bm25_k1, "bm25_k1", min_value=0.0, strict_min=True)
        self._docs: Dict[str, HybridDocument] = {}
        self._tombstones: Set[str] = set()
        self._epoch: int = 0
        self._next_pin_id: int = 1
        self._issued_pins: Dict[int, int] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _unit_normalize_overflow_safe(vec: np.ndarray, name: str) -> np.ndarray:
        arr = require_finite_array(vec, name, ndim=1, non_empty=True, dtype=np.float64)
        m = float(np.max(np.abs(arr)))
        _require(math.isfinite(m) and m > 0.0, f"{name} must have positive norm.")
        scaled = arr / m
        nrm_s = float(np.linalg.norm(scaled))
        _require(math.isfinite(nrm_s) and nrm_s > 0.0, f"{name} must have positive norm.")
        if m <= 1e-12 and (m * nrm_s) <= 1e-12:
            raise ValueError(f"{name} must have positive norm.")
        return scaled / nrm_s

    def enroll_doc(self, doc_id: str, tokens: Sequence[str], embedding: np.ndarray) -> bool:
        did = str(doc_id)
        unit_emb = self._unit_normalize_overflow_safe(embedding, "embedding")
        doc_tokens = tuple(str(t).lower() for t in tokens)
        with self._lock:
            if did in self._tombstones or did in self._docs:
                return False
            if self._docs:
                ref_dim = next(iter(self._docs.values())).embedding.shape[0]
                _require(
                    unit_emb.shape[0] == ref_dim,
                    f"Embedding dimension {unit_emb.shape[0]} != enrolled dimension {ref_dim}.",
                )
            self._docs[did] = HybridDocument(
                doc_id=did,
                tokens=doc_tokens,
                embedding=unit_emb,
            )
            self._epoch += 1
            self._issued_pins.clear()
            return True

    def excise_doc(self, doc_id: str) -> bool:
        did = str(doc_id)
        with self._lock:
            self._tombstones.add(did)
            removed = self._docs.pop(did, None) is not None
            self._epoch += 1
            self._issued_pins.clear()
            return removed

    def mint_single_use_pin(self) -> int:
        """Issue a unique single-use pin token bound to the current epoch (`W2-09-S03-F10`)."""
        with self._lock:
            pin_id = self._next_pin_id
            self._next_pin_id += 1
            self._issued_pins[pin_id] = self._epoch
            return pin_id

    def retrieve(
        self,
        query_tokens: Sequence[str],
        query_embedding: np.ndarray,
        *,
        pin_epoch: Optional[int] = None,
    ) -> Tuple[Optional[str], float, int]:
        """Retrieve top-1 document passing hard Dense-Band Agreement Veto.

        Returns `(best_doc_id, score, vetoed_count)`. Rejects stale or reused pins (`V6-M24`).
        """
        q_unit = self._unit_normalize_overflow_safe(query_embedding, "query_embedding")
        q_terms = sorted(set(str(t).lower() for t in query_tokens))
        with self._lock:
            if pin_epoch is not None:
                pe = require_strict_int(pin_epoch, "pin_epoch")
                bound_ep = self._issued_pins.pop(pe, None)
                if bound_ep is None or bound_ep != self._epoch:
                    raise PermissionError(f"STALE_OR_REUSED_PIN: pin={pe}, current_epoch={self._epoch}.")
            docs_snap = sorted(self._docs.items(), key=lambda kv: kv[0])
        if docs_snap:
            ref_dim = docs_snap[0][1].embedding.shape[0]
            _require(
                q_unit.shape[0] == ref_dim,
                f"query_embedding dimension {q_unit.shape[0]} != enrolled dimension {ref_dim}.",
            )

        best_id: Optional[str] = None
        best_score = -float("inf")
        vetoed = 0
        for did, doc in docs_snap:
            dense_cos = float(np.dot(q_unit, doc.embedding))
            if (not math.isfinite(dense_cos)) or dense_cos < self.dense_floor:
                vetoed += 1
                continue
            # Strictly bounded saturated TF score in `[0, len(q_terms)]`
            tf_sum = 0.0
            for qt in q_terms:
                tf = doc.tokens.count(qt)
                if tf > 0:
                    tf_sum += ((self.bm25_k1 + 1.0) * tf) / (tf + self.bm25_k1)
            norm_bm25 = tf_sum / max(1.0, float(len(q_terms)) * (self.bm25_k1 + 1.0))
            fused = dense_cos + self.bm25_weight * norm_bm25
            if fused > best_score or (fused == best_score and (best_id is None or did < best_id)):
                best_score = fused
                best_id = did
        return best_id, float(best_score if best_id is not None else 0.0), vetoed

    def canonical_digest(self) -> str:
        with self._lock:
            docs_snap = sorted(self._docs.items(), key=lambda kv: kv[0])
        h = hashlib.sha256()
        h.update(b"dense_veto_v6_framed|")
        h.update(
            struct.pack(
                "<ddd",
                canonical_signed_zero(float(self.dense_floor)),
                canonical_signed_zero(float(self.bm25_weight)),
                canonical_signed_zero(float(self.bm25_k1)),
            )
        )
        h.update(struct.pack(">Q", len(docs_snap)))
        for did, d in docs_snap:
            db = did.encode("utf-8")
            h.update(struct.pack(">QQ", len(db), len(d.tokens)))
            h.update(db)
            for tok in d.tokens:
                tb = tok.encode("utf-8")
                h.update(struct.pack(">Q", len(tb)))
                h.update(tb)
            emb_c = np.where(d.embedding == 0.0, 0.0, d.embedding).astype("<f8", copy=False)
            h.update(struct.pack(">Q", int(emb_c.shape[0])))
            h.update(emb_c.tobytes())
        return h.hexdigest()


_LOCAL_CONFUSABLE_MAP = str.maketrans({
    # Cyrillic confusables (lower + upper + extended)
    "\u0430": "a", "\u0410": "a", "\u0435": "e", "\u0415": "e", "\u043e": "o", "\u041e": "o",
    "\u0440": "p", "\u0420": "p", "\u0441": "c", "\u0421": "c", "\u0443": "y", "\u0423": "y",
    "\u0445": "x", "\u0425": "x", "\u0456": "i", "\u0406": "i", "\u0455": "s", "\u0405": "s",
    "\u0458": "j", "\u0408": "j", "\u0442": "t", "\u0422": "t", "\u043a": "k", "\u041a": "k",
    "\u043c": "m", "\u041c": "m", "\u043d": "h", "\u041d": "h", "\u0432": "b", "\u0412": "b",
    "\u04bb": "h", "\u04ba": "h", "\u04c0": "l", "\u04cf": "l", "\u04af": "y", "\u04ae": "y",
    "\u0433": "r", "\u0454": "e", "\u0457": "i", "\u04d5": "ae", "\u0501": "d", "\u051b": "q",
    # Greek & Latin-extended confusables
    "\u03b1": "a", "\u0391": "a", "\u03b2": "b", "\u0392": "b", "\u03b5": "e", "\u0395": "e",
    "\u03b9": "i", "\u0399": "i", "\u03ba": "k", "\u039a": "k", "\u03bc": "m", "\u039c": "m",
    "\u03bd": "v", "\u039d": "n", "\u03bf": "o", "\u039f": "o", "\u03c1": "p", "\u03a1": "p",
    "\u03c4": "t", "\u03a4": "t", "\u03c5": "u", "\u03a5": "y", "\u03c7": "x", "\u03a7": "x",
    "\u0396": "z", "\u0397": "h", "\u03f2": "c", "\u03f3": "j", "\u037e": ";", "\u1fef": "`",
    "\u0131": "i", "\u0237": "j", "\u212a": "k", "\u00df": "ss",
    # Explicit legacy zero-width, invisible fillers & soft-hyphen (`W5-02-S03-F05`)
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00ad": "", "\u2060": "",
    "\u034f": "", "\u061c": "", "\u115f": "", "\u1160": "", "\u17b4": "", "\u17b5": "",
    "\u180e": "", "\u2800": "", "\u3164": "", "\uffa0": "", "\ufffc": "",
})

# Unified UTS #39 confusable superset matching router, hybrid_memory, and stream_defense_v3 (`W5-02-S03-F05`)
_CONFUSABLE_MAP: Dict[int, Any] = {}
for _src_tbl in (_HM_CONFUSABLE_TRANS, _ROUTER_CONFUSABLE_TRANS, _SD_CONFUSABLE_TRANS, _LOCAL_CONFUSABLE_MAP):
    for _cp, _rep in _src_tbl.items():
        if _rep is None:
            _CONFUSABLE_MAP[_cp] = None
        elif isinstance(_rep, int):
            _CONFUSABLE_MAP[_cp] = chr(_rep).casefold()
        else:
            _CONFUSABLE_MAP[_cp] = str(_rep).casefold()

_INVISIBLE_FILLER_CHARS: Set[str] = {
    "\u115f", "\u1160", "\u17b4", "\u17b5", "\u180e", "\u2800", "\u3164", "\uffa0", "\ufffc",
}

_WORD_TOKEN_RE = re.compile(r"[0-9a-z]+")


def _strip_invisible_and_combining(s: str) -> str:
    """Strip Unicode Cf (Tags, BiDi, zero-width), Mn/Me/Mc (combining marks, CGJ, VS), invisible fillers
    (including Braille Pattern Blank U+2800 & Object Replacement U+FFFC), variation selectors, and C0/C1 controls."""
    out: List[str] = []
    for ch in s:
        if ch in _INVISIBLE_FILLER_CHARS:
            continue
        cp = ord(ch)
        if cp in (0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x85) or ch.isspace():
            out.append(" ")
            continue
        if (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF) or (0xE0000 <= cp <= 0xE007F):
            continue
        if (0xFDD0 <= cp <= 0xFDEF) or ((cp & 0xFFFF) in (0xFFFE, 0xFFFF)):
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn", "Me", "Mc", "Cc"):
            continue
        out.append(ch)
    return "".join(out)


def canonical_fold_text(text: str) -> str:
    """Idempotent Unicode NFKD + ignorable/combining strip + UTS #39 confusable fold quotient (`V6-M23`, `W2-06-S05-F07`)."""
    cur = str(text)
    for _ in range(4):
        s = _strip_invisible_and_combining(cur)
        s = s.translate(_CONFUSABLE_MAP)
        s = unicodedata.normalize("NFKD", s)
        s = _strip_invisible_and_combining(s)
        s = s.casefold().translate(_CONFUSABLE_MAP)
        s = re.sub(r"\s+", " ", s).strip()
        if s == cur:
            return cur
        cur = s
    return cur


class FoldedOverlappingWindowScanner:
    """Complete overlapping window scanner with exact stride law `s <= w - L + 1` (`V6-M23`/`V6-M24`).

    Proved in `V6M23FoldQuotientScanner.lean`:
      - Every contiguous length-`L` token span inside a sequence of length `<= n* = (B-1)s + w`
        is completely contained in at least one window **iff** `stride <= window_width - L + 1`!
      - Inputs exceeding `max_token_budget` fail closed (`EXCEEDS_SCANNER_BUDGET`).
    """

    def __init__(self, *, window_width: int = 8, max_span_len: int = 4, max_windows: int = 64) -> None:
        w = require_strict_int(window_width, "window_width", min_value=1)
        msl = require_strict_int(max_span_len, "max_span_len", min_value=1, max_value=w)
        mw = require_strict_int(max_windows, "max_windows", min_value=1)
        self.window_width = w
        self.max_span_len = msl
        self.max_windows = mw

    @property
    def max_complete_stride(self) -> int:
        return self.window_width - self.max_span_len + 1

    @property
    def exact_token_budget(self) -> int:
        return (self.max_windows - 1) * self.max_complete_stride + self.window_width

    @staticmethod
    def _scan_token_stream(
        tokens: List[str],
        phrases: List[Tuple[str, ...]],
        window_width: int,
        max_span_len: int,
    ) -> Tuple[bool, str]:
        if not tokens or not phrases:
            return False, "CLEAN"
        max_phr_len = max(len(p) for p in phrases)
        # Adapt window/stride whenever any forbidden phrase exceeds configured max_span_len or window_width (`W2-06-S05-F07`, `W2-09-S03-F09`)
        eff_w = max(window_width, max_phr_len)
        eff_L = max(max_span_len, max_phr_len)
        eff_stride = max(1, eff_w - eff_L + 1)
        n = len(tokens)
        starts = list(range(0, max(1, n - eff_w + 1), eff_stride))
        if starts[-1] + eff_w < n:
            starts.append(max(0, n - eff_w))
        for st in starts:
            win = tokens[st : st + eff_w]
            for phr in phrases:
                plen = len(phr)
                if plen <= len(win):
                    for i in range(len(win) - plen + 1):
                        if tuple(win[i : i + plen]) == phr:
                            return True, f"MATCHED_FOLDED_SPAN:{' '.join(phr)}@win{st}"
        return False, "CLEAN"

    def scan(self, raw_text: str, forbidden_phrases: Sequence[str]) -> Tuple[bool, str]:
        """Return `(flagged, reason)` with fail-closed budget enforcement and folded matching."""
        folded = canonical_fold_text(raw_text)
        ws_tokens = folded.split() if folded else []
        word_tokens = _WORD_TOKEN_RE.findall(folded) if folded else []
        eff_len = max(len(ws_tokens), len(word_tokens))
        if eff_len > self.exact_token_budget:
            return True, f"FAIL_CLOSED_BUDGET_EXCEEDED:{eff_len}>{self.exact_token_budget}"

        ws_phrases = [tuple(canonical_fold_text(p).split()) for p in forbidden_phrases if canonical_fold_text(p)]
        if ws_tokens and ws_phrases:
            flagged, reason = self._scan_token_stream(ws_tokens, ws_phrases, self.window_width, self.max_span_len)
            if flagged:
                return True, reason

        # Punctuation-stripped word-token pass defeats trailing/glued punctuation obfuscation (`W2-06-S05-F07`)
        word_phrases = [
            tuple(_WORD_TOKEN_RE.findall(canonical_fold_text(p)))
            for p in forbidden_phrases
            if _WORD_TOKEN_RE.findall(canonical_fold_text(p))
        ]
        if word_tokens and word_phrases:
            flagged, reason = self._scan_token_stream(word_tokens, word_phrases, self.window_width, self.max_span_len)
            if flagged:
                return True, reason
        return False, "CLEAN"


__all__ = [
    "CompactEllipsoidProfile",
    "CompactEllipsoidQuotientRouter",
    "HybridDocument",
    "DenseBandVetoRetriever",
    "canonical_fold_text",
    "FoldedOverlappingWindowScanner",
]
