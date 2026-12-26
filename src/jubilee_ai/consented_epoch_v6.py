"""Jubilee AI v5.1 / v6.0 Foundation — Consented Epoch-k Representation Evolution.

Pure NumPy + standard library (zero `assert` statements, `-O` safe).
Mirrors `lean/V6ConsentedEpochEvolution.lean` and bridges `two_tier_ssrs_v5.py`
and `witness_inquiry_v5.py` to solve the post-v5.0 frozen-trunk representation ceiling:

  - **Epoch 0 (`linear`):** Frozen backbone representation centered by an immutable
    Epoch-0 neutral public mean (`DelSHA == 0`).
  - **Epoch 1 (`quad_paired_relu_rff`):** Consented exogenous nonlinear representation
    lift (`Paired-ReLU` non-collapsing split + degree-2 interactions + orthogonal RFF),
    strictly escaping linear bottlenecks (e.g., XOR / nonlinear multi-domain decision
    boundaries) with `0` revocable tenant leakage (`H1` Noninterference).
  - **Epoch 2 (`multisite_robe_cascade`):** Consented exogenous multi-site Householder
    orthogonal reflection cascade composed with the Epoch-1 nonlinear lift, preserving
    vector norms identically (`||H x|| = ||x||`) and allowing instant LIFO pull-off.
  - **Exact Revocability at Every Epoch (`DelSHA == 0`, `Hot == Cold`):**
    Revocable tenants contribute exclusively to per-epoch integer-quantized sufficient
    statistics (`SSRS` Glass-Jar Ledger) via exact `int64` / Python big-int addition
    and subtraction. Promoting a consented epoch NEVER mutates prior epochs (`0.00 pp`
    forgetting on prior snapshots), rolling back `Epoch k -> Epoch k-1` is bit-exact,
    and every transition emits a 37-byte `ExecWitness` frame verifiable directly by
    `lean --run lean/JubileeExecWitnessVerifier.lean`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct
import threading
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import (
    encode_typed_tlv,
    require_finite_array,
    require_finite_float,
    require_strict_int,
    require_utf8_str,
)
from .hybrid_memory import _canonical_identity_key
from .witness_inquiry_v5 import AnchoredV4ExecWitnessLog, WitnessFrame


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _require_bool(val: object, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{name} must be a literal bool, got {type(val).__name__}.")
    return val


def _require_int_labels(y: object, n: int, num_classes: int) -> np.ndarray:
    if isinstance(y, np.ma.MaskedArray):
        raise ValueError("y forbids MaskedArray inputs.")
    if isinstance(y, np.ndarray):
        if y.ndim != 1 or y.shape != (n,):
            raise ValueError(f"y must be a 1D integer array of shape ({n},), got shape {y.shape}.")
        if y.dtype == np.bool_ or y.dtype.kind not in ("i", "u"):
            raise ValueError(f"y must be a strict integer array, got dtype={y.dtype}.")
        if n > 0:
            if int(np.min(y)) < 0 or int(np.max(y)) >= num_classes:
                raise ValueError(f"class label out of range 0..{num_classes - 1}")
        return np.ascontiguousarray(y, dtype=np.int64)
    if isinstance(y, (str, bytes, bytearray, memoryview)) or not isinstance(y, Sequence):
        raise ValueError(f"y must be a 1D integer array or sequence, got {type(y).__name__}.")
    if len(y) != n:
        raise ValueError(f"y length mismatch: expected {n}, got {len(y)}.")
    vals = [
        require_strict_int(el, f"y[{idx}]", min_value=0, max_value=num_classes - 1)
        for idx, el in enumerate(y)
    ]
    return np.array(vals, dtype=np.int64)


# Witness transition tags for v6 Consented Epoch Evolution (fit inside 0..15)
TAG_EPOCH_PROMOTE = 9
TAG_EPOCH_ROLLBACK = 10
TAG_TENANT_ENROLL = 11
TAG_TENANT_EXCISE = 12


def _safe_unit_normalize_rows(mat: np.ndarray, reg: float = 1e-8) -> np.ndarray:
    """Overflow-safe rowwise `v / (||v||_2 + reg)` rescaled by rowwise max magnitude."""
    arr = np.asarray(mat, dtype=np.float64)
    _require(arr.ndim == 2 and bool(np.all(np.isfinite(arr))), "normalization input must be finite 2D")
    _require(math.isfinite(reg) and reg > 0.0, "reg must be finite and > 0")
    m = np.max(np.abs(arr), axis=1, keepdims=True)
    scale = np.maximum(m, reg)
    vs = arr / scale
    scaled_norm = np.sqrt(np.sum(vs * vs, axis=1, keepdims=True))
    denom_unit = scaled_norm + (reg / scale)
    _require(
        bool(np.all(np.isfinite(denom_unit))) and bool(np.all(denom_unit > 0.0)),
        "normalization denominator non-finite or non-positive",
    )
    out = vs / denom_unit
    _require(bool(np.all(np.isfinite(out))), "epoch transform produced non-finite values")
    return out


def _freeze_f64(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64).copy()
    out[out == 0.0] = 0.0
    out.setflags(write=False)
    return out


def _epoch_digest(
    epoch_id: int,
    name: str,
    kind: str,
    is_exogenous: bool,
    input_dim: int,
    output_dim: int,
    mean_center: np.ndarray,
    proj_matrix: Optional[np.ndarray],
    rff_W: Optional[np.ndarray],
    rff_b: Optional[np.ndarray],
    robe_vectors: Sequence[np.ndarray],
) -> bytes:
    def _arr_tag(a: Optional[np.ndarray]) -> bytes:
        if a is None:
            return b""
        f = _freeze_f64(a)
        return encode_typed_tlv(("F64_ARR", tuple(int(s) for s in f.shape), f.tobytes()))

    payload = encode_typed_tlv(
        (
            "CONSENTED_EPOCH_V6",
            int(epoch_id),
            str(name),
            str(kind),
            bool(is_exogenous),
            int(input_dim),
            int(output_dim),
            _arr_tag(mean_center),
            _arr_tag(proj_matrix),
            _arr_tag(rff_W),
            _arr_tag(rff_b),
            tuple(_arr_tag(u) for u in robe_vectors),
        )
    )
    return hashlib.sha256(payload).digest()[:16]


@dataclass(frozen=True)
class ConsentedFeatureEpoch:
    """Immutable exogenous consented feature representation epoch (`Phi_k`)."""

    epoch_id: int
    name: str
    kind: str  # "linear" | "quad_paired_relu_rff" | "multisite_robe_cascade"
    is_exogenous: bool
    input_dim: int
    output_dim: int
    mean_center: np.ndarray            # (input_dim,) immutable public Epoch-0 center
    proj_matrix: Optional[np.ndarray]  # (input_dim, proj_dim) for quadratic/RFF sub-projection
    rff_W: Optional[np.ndarray]        # (proj_dim, n_rff)
    rff_b: Optional[np.ndarray]        # (n_rff,)
    robe_vectors: Tuple[np.ndarray, ...]  # unit Householder normals for Epoch 2 cascade
    canonical_digest: bytes            # 16-byte SHA-256 fingerprint of immutable weights

    def __post_init__(self) -> None:
        eid = require_strict_int(self.epoch_id, "epoch_id", min_value=0)
        nm = require_utf8_str(self.name, "name", allow_empty=False)
        kd = require_utf8_str(self.kind, "kind", allow_empty=False)
        _require(kd in ("linear", "quad_paired_relu_rff", "multisite_robe_cascade"), f"unknown epoch kind: {kd}")
        exo = _require_bool(self.is_exogenous, "is_exogenous")
        in_d = require_strict_int(self.input_dim, "input_dim", min_value=1)
        out_d = require_strict_int(self.output_dim, "output_dim", min_value=1)

        mc = _freeze_f64(require_finite_array(self.mean_center, "mean_center", ndim=1, normalize_signed_zero=True))
        _require(mc.shape == (in_d,), f"mean_center shape mismatch: expected ({in_d},), got {mc.shape}")

        pm: Optional[np.ndarray] = None
        rw: Optional[np.ndarray] = None
        rb: Optional[np.ndarray] = None
        if kd == "linear":
            _require(
                self.proj_matrix is None and self.rff_W is None and self.rff_b is None,
                "linear epoch must not carry nonlinear projection weights",
            )
            _require(out_d == in_d, "linear epoch output_dim must equal input_dim")
        else:
            _require(
                self.proj_matrix is not None and self.rff_W is not None and self.rff_b is not None,
                "nonlinear epoch missing projection weights",
            )
            pm = _freeze_f64(require_finite_array(self.proj_matrix, "proj_matrix", ndim=2, normalize_signed_zero=True))
            rw = _freeze_f64(require_finite_array(self.rff_W, "rff_W", ndim=2, normalize_signed_zero=True))
            rb = _freeze_f64(require_finite_array(self.rff_b, "rff_b", ndim=1, normalize_signed_zero=True))
            p = int(pm.shape[1])
            n_rff = int(rw.shape[1])
            _require(pm.shape == (in_d, p) and p >= 1, "proj_matrix shape mismatch")
            _require(rw.shape == (p, n_rff) and n_rff >= 4, "rff_W shape mismatch")
            _require(rb.shape == (n_rff,), "rff_b shape mismatch")
            expected_out = 3 * p + (p * (p + 1)) // 2 + n_rff
            _require(out_d == expected_out, f"output_dim mismatch: expected {expected_out}, got {out_d}")

        frozen_robes: List[np.ndarray] = []
        for rv in tuple(self.robe_vectors):
            u = _freeze_f64(require_finite_array(rv, "robe_vector", ndim=1, normalize_signed_zero=True))
            _require(u.shape == (in_d,), f"robe_vector shape mismatch: expected ({in_d},), got {u.shape}")
            nrm = float(np.linalg.norm(u))
            _require(math.isfinite(nrm) and abs(nrm - 1.0) <= 1e-6, f"robe_vector must be unit norm, got {nrm}")
            frozen_robes.append(u)
        if kd == "multisite_robe_cascade":
            _require(len(frozen_robes) >= 1, "multisite_robe_cascade requires >= 1 robe vector")
        robes_t = tuple(frozen_robes)

        expected_dig = _epoch_digest(eid, nm, kd, exo, in_d, out_d, mc, pm, rw, rb, robes_t)
        if type(self.canonical_digest) is not bytes or self.canonical_digest != expected_dig:
            raise ValueError("ConsentedFeatureEpoch canonical_digest mismatch (tampered or unauthenticated weights).")

        object.__setattr__(self, "epoch_id", eid)
        object.__setattr__(self, "name", nm)
        object.__setattr__(self, "kind", kd)
        object.__setattr__(self, "is_exogenous", exo)
        object.__setattr__(self, "input_dim", in_d)
        object.__setattr__(self, "output_dim", out_d)
        object.__setattr__(self, "mean_center", mc)
        object.__setattr__(self, "proj_matrix", pm)
        object.__setattr__(self, "rff_W", rw)
        object.__setattr__(self, "rff_b", rb)
        object.__setattr__(self, "robe_vectors", robes_t)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Pure stateless deterministic feature map `Phi_k(x)`."""
        arr = require_finite_array(x, "x", normalize_signed_zero=True)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        _require(arr.ndim == 2 and arr.shape[1] == self.input_dim and arr.shape[0] >= 1, f"expected (*, {self.input_dim})")
        xc = arr - self.mean_center[None, :]
        # Apply consented multi-site Householder orthogonal reflections (norm-preserving!)
        h = xc
        for u in self.robe_vectors:
            proj = h @ u  # (N,)
            h = h - 2.0 * np.outer(proj, u)
        if self.kind == "linear":
            out = h
        elif self.kind in ("quad_paired_relu_rff", "multisite_robe_cascade"):
            _require(
                self.proj_matrix is not None and self.rff_W is not None and self.rff_b is not None,
                "nonlinear epoch missing projection weights",
            )
            z = h @ self.proj_matrix  # (N, p)
            zn = _safe_unit_normalize_rows(z, 1e-8)
            # 1. Exact non-collapsing Paired-ReLU split (pos, neg) -> 0 dead neurons!
            pos = np.maximum(zn, 0.0)
            neg = np.maximum(-zn, 0.0)
            # 2. Upper-triangular degree-2 quadratic products (solves XOR cleanly!)
            p = zn.shape[1]
            iu = np.triu_indices(p)
            quad = np.einsum("ni,nj->nij", zn, zn)[:, iu[0], iu[1]]
            # 3. Exogenous Random Fourier Features (RBF kernel lift)
            rff = np.cos(zn @ self.rff_W + self.rff_b[None, :]) * np.sqrt(2.0 / float(self.rff_W.shape[1]))
            out = np.concatenate([zn, pos, neg, quad, rff], axis=1)
        else:
            raise ValueError(f"unknown epoch kind: {self.kind}")
        # Unit-normalize lifted representation for scale-invariant integer quantization
        out = _safe_unit_normalize_rows(out, 1e-8)
        return out[0] if single else out


def build_consented_linear_epoch(
    epoch_id: int,
    input_dim: int,
    *,
    mean_center: Optional[np.ndarray] = None,
    is_exogenous: bool = True,
    name: str = "epoch0_linear",
) -> ConsentedFeatureEpoch:
    """Build Consented Epoch 0: frozen linear representation centered by exogenous commons mean."""
    eid = require_strict_int(epoch_id, "epoch_id", min_value=0)
    in_d = require_strict_int(input_dim, "input_dim", min_value=1)
    exo = _require_bool(is_exogenous, "is_exogenous")
    nm = require_utf8_str(name, "name", allow_empty=False)
    mc = (
        np.zeros(in_d, dtype=np.float64)
        if mean_center is None
        else require_finite_array(mean_center, "mean_center", ndim=1, normalize_signed_zero=True).copy()
    )
    _require(mc.shape == (in_d,), "mean_center shape mismatch")
    dig = _epoch_digest(eid, nm, "linear", exo, in_d, in_d, mc, None, None, None, ())
    return ConsentedFeatureEpoch(
        epoch_id=eid,
        name=nm,
        kind="linear",
        is_exogenous=exo,
        input_dim=in_d,
        output_dim=in_d,
        mean_center=mc,
        proj_matrix=None,
        rff_W=None,
        rff_b=None,
        robe_vectors=(),
        canonical_digest=dig,
    )


def build_consented_nonlinear_epoch(
    epoch_id: int,
    input_dim: int,
    *,
    proj_dim: int = 8,
    n_rff: int = 48,
    rff_gamma: float = 1.5,
    mean_center: Optional[np.ndarray] = None,
    proj_matrix: Optional[np.ndarray] = None,
    seed: int = 20260601,
    is_exogenous: bool = True,
    name: str = "epoch1_quad_paired_relu_rff",
) -> ConsentedFeatureEpoch:
    """Build Consented Epoch 1: exogenous `Paired-ReLU + Degree-2 Quad + RFF` nonlinear lift."""
    eid = require_strict_int(epoch_id, "epoch_id", min_value=0)
    in_d = require_strict_int(input_dim, "input_dim", min_value=1)
    p_d = require_strict_int(proj_dim, "proj_dim", min_value=1)
    n_r = require_strict_int(n_rff, "n_rff", min_value=4)
    gamma = require_finite_float(rff_gamma, "rff_gamma", min_value=1e-12)
    sd = require_strict_int(seed, "seed", min_value=0)
    exo = _require_bool(is_exogenous, "is_exogenous")
    nm = require_utf8_str(name, "name", allow_empty=False)
    _require(p_d <= in_d, "proj_dim must be <= input_dim")
    mc = (
        np.zeros(in_d, dtype=np.float64)
        if mean_center is None
        else require_finite_array(mean_center, "mean_center", ndim=1, normalize_signed_zero=True).copy()
    )
    _require(mc.shape == (in_d,), "mean_center shape mismatch")
    rng = np.random.default_rng(sd)
    if proj_matrix is None:
        if p_d == in_d:
            pm = np.eye(in_d, dtype=np.float64)
        else:
            raw = rng.standard_normal((in_d, p_d))
            pm, _ = np.linalg.qr(raw, mode="reduced")
    else:
        pm = require_finite_array(proj_matrix, "proj_matrix", ndim=2, normalize_signed_zero=True).copy()
        _require(pm.shape == (in_d, p_d), "proj_matrix shape mismatch")
    rff_W = rng.standard_normal((p_d, n_r)) * np.sqrt(2.0 * gamma)
    rff_b = rng.uniform(0.0, 2.0 * np.pi, size=(n_r,))
    out_dim = 3 * p_d + (p_d * (p_d + 1)) // 2 + n_r
    dig = _epoch_digest(eid, nm, "quad_paired_relu_rff", exo, in_d, out_dim, mc, pm, rff_W, rff_b, ())
    return ConsentedFeatureEpoch(
        epoch_id=eid,
        name=nm,
        kind="quad_paired_relu_rff",
        is_exogenous=exo,
        input_dim=in_d,
        output_dim=out_dim,
        mean_center=mc,
        proj_matrix=pm,
        rff_W=rff_W,
        rff_b=rff_b,
        robe_vectors=(),
        canonical_digest=dig,
    )


def build_consented_robe_cascade_epoch(
    epoch_id: int,
    base_nonlinear: ConsentedFeatureEpoch,
    robe_vectors: Sequence[np.ndarray],
    *,
    is_exogenous: bool = True,
    name: str = "epoch2_multisite_robe_cascade",
) -> ConsentedFeatureEpoch:
    """Build Consented Epoch 2: exogenous multi-site orthogonal Householder robe cascade + nonlinear lift."""
    eid = require_strict_int(epoch_id, "epoch_id", min_value=0)
    exo = _require_bool(is_exogenous, "is_exogenous")
    nm = require_utf8_str(name, "name", allow_empty=False)
    if not isinstance(base_nonlinear, ConsentedFeatureEpoch):
        raise TypeError(f"base_nonlinear must be ConsentedFeatureEpoch, got {type(base_nonlinear).__name__}.")
    _require(
        base_nonlinear.kind in ("quad_paired_relu_rff", "multisite_robe_cascade"),
        f"base_nonlinear must be a nonlinear epoch, got kind={base_nonlinear.kind!r}",
    )
    if exo and not base_nonlinear.is_exogenous:
        raise PermissionError("H1_REVOCABLE_TAINT_REJECTED: cannot launder non-exogenous base epoch into exogenous robe cascade.")
    eff_exo = bool(exo and base_nonlinear.is_exogenous)
    _require(len(robe_vectors) >= 1, "at least one robe vector required")
    unit_robes: List[np.ndarray] = list(base_nonlinear.robe_vectors)
    for rv in robe_vectors:
        v = require_finite_array(rv, "robe_vector", normalize_signed_zero=True).reshape(-1)
        _require(v.shape == (base_nonlinear.input_dim,), "robe vector dim mismatch")
        v_max = float(np.max(np.abs(v))) if v.size else 0.0
        _require(math.isfinite(v_max) and v_max > 0.0, "zero or non-finite robe vector")
        vs = v / v_max
        nrm_s = float(np.linalg.norm(vs))
        _require(math.isfinite(nrm_s) and nrm_s > 0.0, "zero or non-finite robe vector")
        if v_max <= 1e-12 and (v_max * nrm_s) <= 1e-12:
            raise ValueError("zero or non-finite robe vector")
        unit_robes.append(vs / nrm_s)
    robes_tuple = tuple(unit_robes)
    dig = _epoch_digest(
        eid,
        nm,
        "multisite_robe_cascade",
        eff_exo,
        base_nonlinear.input_dim,
        base_nonlinear.output_dim,
        base_nonlinear.mean_center,
        base_nonlinear.proj_matrix,
        base_nonlinear.rff_W,
        base_nonlinear.rff_b,
        robes_tuple,
    )
    return ConsentedFeatureEpoch(
        epoch_id=eid,
        name=nm,
        kind="multisite_robe_cascade",
        is_exogenous=eff_exo,
        input_dim=base_nonlinear.input_dim,
        output_dim=base_nonlinear.output_dim,
        mean_center=base_nonlinear.mean_center.copy(),
        proj_matrix=None if base_nonlinear.proj_matrix is None else base_nonlinear.proj_matrix.copy(),
        rff_W=None if base_nonlinear.rff_W is None else base_nonlinear.rff_W.copy(),
        rff_b=None if base_nonlinear.rff_b is None else base_nonlinear.rff_b.copy(),
        robe_vectors=robes_tuple,
        canonical_digest=dig,
    )


class _ExactIntegerEpochPool:
    """Exact big-integer `X^T X` / `X^T Y` sufficient-statistics pool for one epoch (`DelSHA == 0`)."""

    def __init__(self, feature_dim: int, num_classes: int, scale: int = 1 << 14, ridge_lambda: float = 1e-2) -> None:
        self.d = require_strict_int(feature_dim, "feature_dim", min_value=1)
        self.c = require_strict_int(num_classes, "num_classes", min_value=2)
        self.scale = require_strict_int(scale, "scale", min_value=1, max_value=1 << 20)
        self.ridge_lambda = require_finite_float(ridge_lambda, "ridge_lambda", min_value=1e-12)
        # Store exact arbitrary-precision Python ints so addition/subtraction NEVER drifts!
        self._g_sum: List[int] = [0] * (self.d * self.d)
        self._xy_sum: List[int] = [0] * (self.d * self.c)
        self._count: int = 0
        self._tenants: Dict[str, Tuple[List[int], List[int], int]] = {}

    def _quantize_stats(self, Z: np.ndarray, y: np.ndarray) -> Tuple[List[int], List[int], int]:
        Zf = require_finite_array(Z, "Z", ndim=2, normalize_signed_zero=True)
        n = int(Zf.shape[0])
        _require(n >= 1 and Zf.shape[1] == self.d, f"Z shape mismatch: expected (n>=1, {self.d}), got {Zf.shape}")
        yq = _require_int_labels(y, n, self.c)
        scaled = np.rint(Zf * float(self.scale))
        _require(bool(np.all(np.isfinite(scaled))), "quantized Z overflowed")
        max_abs = float(np.max(np.abs(scaled))) if scaled.size else 0.0
        # Exact int64 matmul ONLY when provably free of signed int64 wrap; otherwise exact Python big-int!
        if max_abs < float(1 << 29) and n * (int(max_abs) ** 2) < (1 << 60):
            Zq = scaled.astype(np.int64)
            g_i64 = Zq.T @ Zq
            Y_oh = np.zeros((n, self.c), dtype=np.int64)
            Y_oh[np.arange(n), yq] = 1
            xy_i64 = Zq.T @ Y_oh
            return [int(v) for v in g_i64.reshape(-1).tolist()], [int(v) for v in xy_i64.reshape(-1).tolist()], n
        z_rows = [[int(v) for v in row] for row in scaled.tolist()]
        g_list = [0] * (self.d * self.d)
        xy_list = [0] * (self.d * self.c)
        for row, cls in zip(z_rows, yq.tolist()):
            for i in range(self.d):
                ri = row[i]
                if ri == 0:
                    continue
                xy_list[i * self.c + cls] += ri
                base = i * self.d
                for j in range(self.d):
                    g_list[base + j] += ri * row[j]
        return g_list, xy_list, n

    def add_tenant(self, tenant_id: str, Z: np.ndarray, y: np.ndarray) -> None:
        tid = require_utf8_str(tenant_id, "tenant_id", allow_empty=False)
        _require(tid not in self._tenants, f"duplicate tenant_id: {tid}")
        g_t, xy_t, n_t = self._quantize_stats(Z, y)
        self._apply_quantized(tid, g_t, xy_t, n_t)

    def _apply_quantized(self, tenant_id: str, g_t: List[int], xy_t: List[int], n_t: int) -> None:
        self._tenants[tenant_id] = (g_t, xy_t, n_t)
        for i in range(len(self._g_sum)):
            self._g_sum[i] += g_t[i]
        for i in range(len(self._xy_sum)):
            self._xy_sum[i] += xy_t[i]
        self._count += n_t

    def remove_tenant(self, tenant_id: str) -> None:
        tid = require_utf8_str(tenant_id, "tenant_id", allow_empty=False)
        _require(tid in self._tenants, f"unknown tenant_id: {tid}")
        g_t, xy_t, n_t = self._tenants.pop(tid)
        for i in range(len(self._g_sum)):
            self._g_sum[i] -= g_t[i]
        for i in range(len(self._xy_sum)):
            self._xy_sum[i] -= xy_t[i]
        self._count -= n_t

    def solve_weights(self) -> np.ndarray:
        if self._count == 0:
            return np.zeros((self.d, self.c), dtype=np.float64)
        from fractions import Fraction

        # Divide exact big-integer sufficient statistics by scale^2 / scale via Fraction BEFORE float64
        # conversion so 1e153 features do not overflow before rescaling (`W5-02-S04-F12`)!
        s2 = self.scale * self.scale
        s1 = self.scale
        try:
            G = np.array([float(Fraction(v, s2)) for v in self._g_sum], dtype=np.float64).reshape(self.d, self.d)
            XY = np.array([float(Fraction(v, s1)) for v in self._xy_sum], dtype=np.float64).reshape(self.d, self.c)
        except OverflowError as exc:
            raise ValueError("Sufficient statistics overflowed float64.") from exc
        if not (bool(np.all(np.isfinite(G))) and bool(np.all(np.isfinite(XY)))):
            raise ValueError("Sufficient statistics overflowed float64.")
        lam = float(self.ridge_lambda)
        with np.errstate(over="ignore", invalid="ignore"):
            A = G + lam * np.eye(self.d, dtype=np.float64)
        if bool(np.all(np.isfinite(A))):
            try:
                W = np.linalg.solve(A, XY)
                if bool(np.all(np.isfinite(W))):
                    return W
            except np.linalg.LinAlgError:
                pass
        # Scale-invariant PSD spectral ridge solve when G absorbs ridge_lambda in float64
        g_max = float(np.max(np.abs(G)))
        if g_max == 0.0:
            return XY / lam
        G_s = 0.5 * ((G / g_max) + (G / g_max).T)
        eigvals_s, eigvecs = np.linalg.eigh(G_s)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            denom = np.maximum(eigvals_s, 0.0) * g_max + lam
            xy_max = float(np.max(np.abs(XY)))
            if xy_max == 0.0:
                return np.zeros((self.d, self.c), dtype=np.float64)
            proj = eigvecs.T @ (XY / xy_max)
            scaled_sol = proj * (xy_max / denom)[:, None]
            W = eigvecs @ scaled_sol
        if not bool(np.all(np.isfinite(W))):
            raise ValueError("Spectral ridge solve produced non-finite weights.")
        return W

    def canonical_digest(self) -> bytes:
        max_it = max(100_000, len(self._g_sum) + len(self._xy_sum) + len(self._tenants) + 64)
        payload = encode_typed_tlv(
            (
                "EXACT_EPOCH_POOL_V6",
                self.d,
                self.c,
                self.scale,
                float(self.ridge_lambda),
                self._count,
                tuple(self._g_sum),
                tuple(self._xy_sum),
                tuple(sorted(self._tenants.keys())),
            ),
            max_items=max_it,
        )
        return hashlib.sha256(payload).digest()[:16]


class ConsentedEpochEvolutionEngine:
    """End-to-end v6.0 Consented Epoch-k Representation Evolution engine (`DelSHA == 0`).

    Guarantees:
      1. `H1` Noninterference Gate: rejects any epoch with `is_exogenous=False`.
      2. Zero-Forgetting Promotion: prior epochs `0..k-1` stay frozen and queryable.
      3. Instant Bit-Exact Rollback (`rollback_to_epoch(k)`).
      4. Bit-Exact `DelSHA == 0` Revocability across ALL epochs simultaneously.
      5. Anchored 37-byte `ExecWitness` logging exportable directly to Lean 4.36.0.
    """

    def __init__(
        self,
        epoch0: ConsentedFeatureEpoch,
        num_classes: int,
        *,
        ridge_lambda: float = 1e-2,
        quant_scale: int = 1 << 14,
    ) -> None:
        if not isinstance(epoch0, ConsentedFeatureEpoch):
            raise TypeError(f"epoch0 must be ConsentedFeatureEpoch, got {type(epoch0).__name__}.")
        if epoch0.is_exogenous is not True:
            raise PermissionError("H1_REVOCABLE_TAINT_REJECTED: epoch0.is_exogenous must be True")
        _require(epoch0.epoch_id == 0, "epoch0 must have epoch_id=0")
        self.num_classes = require_strict_int(num_classes, "num_classes", min_value=2)
        self.ridge_lambda = require_finite_float(ridge_lambda, "ridge_lambda", min_value=1e-12)
        self.quant_scale = require_strict_int(quant_scale, "quant_scale", min_value=1, max_value=1 << 20)
        self._epochs: List[ConsentedFeatureEpoch] = [epoch0]
        self._pools: List[_ExactIntegerEpochPool] = [
            _ExactIntegerEpochPool(epoch0.output_dim, self.num_classes, scale=self.quant_scale, ridge_lambda=self.ridge_lambda)
        ]
        # Raw active tenant caches (zero-filled and deleted immediately on excise -> Hot == Cold!)
        self._active_tenant_raw: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._canon_to_raw_tid: Dict[str, str] = {}
        self._tombstoned_tenants: Set[str] = set()
        self._retired_epoch_digests: Dict[int, bytes] = {}
        self._incarnation_epoch: int = 0
        self._witness = AnchoredV4ExecWitnessLog()
        self._spec_digests: List[bytes] = []
        self._lock = threading.RLock()

    @property
    def active_epoch_id(self) -> int:
        with self._lock:
            return len(self._epochs) - 1

    @property
    def incarnation_epoch(self) -> int:
        """Strictly monotonic commit epoch incrementing on EVERY promotion and rollback (W2-05-S04-F10)."""
        with self._lock:
            return self._incarnation_epoch

    @property
    def active_epoch(self) -> ConsentedFeatureEpoch:
        with self._lock:
            return self._epochs[-1]

    @property
    def witness_log(self) -> AnchoredV4ExecWitnessLog:
        return self._witness

    def state_digest(self) -> bytes:
        """Canonical 16-byte bit-exact fingerprint of active epoch stack + active tenant pools."""
        with self._lock:
            payload = encode_typed_tlv(
                (
                    "CONSENTED_ENGINE_STATE_V6",
                    len(self._epochs),
                    self.num_classes,
                    tuple((ep.canonical_digest, pool.canonical_digest()) for ep, pool in zip(self._epochs, self._pools)),
                )
            )
            return hashlib.sha256(payload).digest()[:16]

    def seal_epoch_binding(self) -> Tuple[int, int, bytes]:
        """Return strictly monotonic `(incarnation_epoch, active_epoch_id, state_digest)` for cross-system seal binding."""
        with self._lock:
            return self._incarnation_epoch, len(self._epochs) - 1, self.state_digest()

    def _emit_witness(self, tag: int, arg0: int, arg1: int) -> WitnessFrame:
        dig = self.state_digest()
        fr = self._witness.record_transition(tag, arg0, arg1, dig)
        self._spec_digests.append(dig)
        return fr

    def promote_consented_epoch(self, epoch: ConsentedFeatureEpoch) -> WitnessFrame:
        """Promote a strictly exogenous consented epoch `k+1`, populating its exact pool from active tenants."""
        if not isinstance(epoch, ConsentedFeatureEpoch):
            raise TypeError(f"epoch must be ConsentedFeatureEpoch, got {type(epoch).__name__}.")
        if epoch.is_exogenous is not True:
            raise PermissionError("H1_REVOCABLE_TAINT_REJECTED: epoch.is_exogenous must be True")
        with self._lock:
            expected_id = len(self._epochs)
            _require(epoch.epoch_id == expected_id, f"expected epoch_id={expected_id}, got {epoch.epoch_id}")
            _require(epoch.input_dim == self._epochs[0].input_dim, "input_dim mismatch with Epoch 0")
            prev_retired = self._retired_epoch_digests.get(epoch.epoch_id)
            if prev_retired is not None and prev_retired != epoch.canonical_digest:
                raise ValueError(
                    f"EPOCH_EQUIVOCATION_REJECTED: epoch_id={epoch.epoch_id} was previously retired with a different digest."
                )
            pool = _ExactIntegerEpochPool(epoch.output_dim, self.num_classes, scale=self.quant_scale, ridge_lambda=self.ridge_lambda)
            # Re-project only currently-live (non-revoked!) tenants into the new epoch pool BEFORE state mutation
            for tid in sorted(self._active_tenant_raw.keys()):
                X_raw, y_raw = self._active_tenant_raw[tid]
                pool.add_tenant(tid, epoch.transform(X_raw), y_raw)
            self._epochs.append(epoch)
            self._pools.append(pool)
            self._incarnation_epoch += 1
            try:
                return self._emit_witness(TAG_EPOCH_PROMOTE, epoch.epoch_id, epoch.output_dim)
            except Exception:
                self._epochs.pop()
                self._pools.pop()
                self._incarnation_epoch -= 1
                raise

    def rollback_to_epoch(self, target_epoch_id: int) -> WitnessFrame:
        """Instant bit-exact rollback to prior epoch `target_epoch_id` (`Hot == Cold`)."""
        tid = require_strict_int(target_epoch_id, "target_epoch_id", min_value=0)
        with self._lock:
            _require(0 <= tid < len(self._epochs) - 1, "invalid rollback target_epoch_id")
            prev_id = self.active_epoch_id
            old_epochs = self._epochs
            old_pools = self._pools
            retired_slice = old_epochs[tid + 1 :]
            self._epochs = old_epochs[: tid + 1]
            self._pools = old_pools[: tid + 1]
            self._incarnation_epoch += 1
            try:
                fr = self._emit_witness(TAG_EPOCH_ROLLBACK, prev_id, tid)
            except Exception:
                self._epochs = old_epochs
                self._pools = old_pools
                self._incarnation_epoch -= 1
                raise
            for ep in retired_slice:
                self._retired_epoch_digests[ep.epoch_id] = ep.canonical_digest
            return fr

    def enroll_revocable_tenant(self, tenant_id: str, X: np.ndarray, y: np.ndarray) -> WitnessFrame:
        """Atomically enroll revocable tenant into all live consented epochs' Glass-Jar pools."""
        tid = require_utf8_str(tenant_id, "tenant_id", allow_empty=False)
        canon_tid = _canonical_identity_key(tid)
        _require(bool(canon_tid), "tenant_id must contain non-whitespace identity characters")
        X_arr = require_finite_array(X, "X", ndim=2, normalize_signed_zero=True).copy()
        _require(X_arr.shape[0] >= 1 and X_arr.shape[1] == self._epochs[0].input_dim, "X shape mismatch")
        y_arr = _require_int_labels(y, int(X_arr.shape[0]), self.num_classes).copy()
        with self._lock:
            if canon_tid in self._tombstoned_tenants:
                raise ValueError(f"TOMBSTONED_TENANT_REJECTED: tenant_id={tid!r} is permanently excised.")
            _require(
                tid not in self._active_tenant_raw and canon_tid not in self._canon_to_raw_tid,
                f"tenant_id already enrolled: {tid}",
            )
            # Stage all per-epoch transforms and exact integer stats BEFORE any mutation (atomic!)
            staged: List[Tuple[List[int], List[int], int]] = []
            for ep, pool in zip(self._epochs, self._pools):
                staged.append(pool._quantize_stats(ep.transform(X_arr), y_arr))
            self._active_tenant_raw[tid] = (X_arr, y_arr)
            self._canon_to_raw_tid[canon_tid] = tid
            for pool, (g_t, xy_t, n_t) in zip(self._pools, staged):
                pool._apply_quantized(tid, g_t, xy_t, n_t)
            tid_int = int.from_bytes(hashlib.sha256(tid.encode("utf-8")).digest()[:4], "little")
            try:
                return self._emit_witness(TAG_TENANT_ENROLL, tid_int, int(X_arr.shape[0]))
            except Exception:
                self._active_tenant_raw.pop(tid, None)
                self._canon_to_raw_tid.pop(canon_tid, None)
                for pool in self._pools:
                    pool.remove_tenant(tid)
                raise

    def excise_revocable_tenant(self, tenant_id: str) -> WitnessFrame:
        """Sticky idempotent bit-exact subtraction of `tenant_id` across every epoch (`DelSHA == 0`, `Hot == Cold`)."""
        tid = require_utf8_str(tenant_id, "tenant_id", allow_empty=False)
        canon_tid = _canonical_identity_key(tid)
        _require(bool(canon_tid), "tenant_id must contain non-whitespace identity characters")
        with self._lock:
            self._tombstoned_tenants.add(canon_tid)
            actual_tid = self._canon_to_raw_tid.pop(canon_tid, None)
            if actual_tid is not None:
                X_old, y_old = self._active_tenant_raw.pop(actual_tid)
                for pool in self._pools:
                    pool.remove_tenant(actual_tid)
                X_old.fill(0.0)
                y_old.fill(0)
            tid_int = int.from_bytes(hashlib.sha256((actual_tid or tid).encode("utf-8")).digest()[:4], "little")
            return self._emit_witness(TAG_TENANT_EXCISE, tid_int, self.active_epoch_id)

    def predict_scores(self, X: np.ndarray, *, epoch_id: Optional[int] = None) -> np.ndarray:
        """Predict class scores at active epoch (or any read-only prior epoch `epoch_id`)."""
        with self._lock:
            eid = self.active_epoch_id if epoch_id is None else require_strict_int(epoch_id, "epoch_id", min_value=0)
            _require(0 <= eid < len(self._epochs), f"invalid epoch_id: {eid}")
            Z = self._epochs[eid].transform(X)
            if Z.ndim == 1:
                Z = Z[None, :]
            W = self._pools[eid].solve_weights()
            return Z @ W

    def predict(self, X: np.ndarray, *, epoch_id: Optional[int] = None) -> np.ndarray:
        scores = self.predict_scores(X, epoch_id=epoch_id)
        return np.argmax(scores, axis=1).astype(np.int64)

    def export_lean_witness_trace(self, *, include_spec_digests: bool = True) -> Tuple[str, int, bytes]:
        """Publish Wall-F3 anchor and export canonical trace text for `lean/JubileeExecWitnessVerifier.lean`."""
        with self._lock:
            aseq, ach = self._witness.publish_wall_f3_anchor()
            txt = AnchoredV4ExecWitnessLog.export_lean_trace_text(
                self._witness.frames,
                expected_anchor_seq=aseq,
                expected_anchor_chain=ach,
                spec_state_digests=self._spec_digests if include_spec_digests else None,
            )
            return txt, aseq, ach


@dataclass(frozen=True)
class CanonicalFactRecord:
    """Trunk-agnostic UTF-8 source record stored in `D_audit` for `d1 -> d2` migration (`V9-M25`)."""

    tenant_id: str
    fact_key: str
    payload_utf8: bytes
    label: int

    def __post_init__(self) -> None:
        tid = require_utf8_str(self.tenant_id, "tenant_id", allow_empty=False)
        fk = require_utf8_str(self.fact_key, "fact_key", allow_empty=False)
        if not isinstance(self.payload_utf8, bytes):
            raise ValueError(f"payload_utf8 must be bytes, got {type(self.payload_utf8).__name__}.")
        lbl = require_strict_int(self.label, "label", min_value=0)
        object.__setattr__(self, "tenant_id", tid)
        object.__setattr__(self, "fact_key", fk)
        object.__setattr__(self, "label", lbl)

    def canonical_digest(self) -> str:
        return hashlib.sha256(
            encode_typed_tlv(("CANONICAL_FACT_V9", self.tenant_id, self.fact_key, self.payload_utf8, int(self.label)))
        ).hexdigest()


class TrunkAgnosticMigrationRecompiler:
    """Stateless `D_audit` cross-trunk migration compiler (`d1 != d2`, `Hot == Cold`, sticky `C*`, `V9-M25`)."""

    def __init__(self, num_classes: int, *, ridge_lambda: float = 1.0, quant_scale: int = 1024) -> None:
        self.num_classes = require_strict_int(num_classes, "num_classes", min_value=2)
        self.ridge_lambda = require_finite_float(ridge_lambda, "ridge_lambda", min_value=1e-12)
        self.quant_scale = require_strict_int(quant_scale, "quant_scale", min_value=1, max_value=1 << 20)
        self._live_facts: Dict[str, List[CanonicalFactRecord]] = {}
        self._tombstones: Set[str] = set()
        self._lock = threading.RLock()

    def enroll_fact(self, record: CanonicalFactRecord) -> bool:
        if not isinstance(record, CanonicalFactRecord):
            raise TypeError(f"record must be CanonicalFactRecord, got {type(record).__name__}.")
        tid = require_utf8_str(record.tenant_id, "tenant_id", allow_empty=False)
        require_strict_int(record.label, "label", min_value=0, max_value=self.num_classes - 1)
        canon_tid = _canonical_identity_key(tid)
        _require(bool(canon_tid), "tenant_id must contain non-whitespace identity characters")
        with self._lock:
            if canon_tid in self._tombstones:
                return False
            self._live_facts.setdefault(canon_tid, []).append(record)
            return True

    def excise_tenant(self, tenant_id: str) -> bool:
        tid = require_utf8_str(tenant_id, "tenant_id", allow_empty=False)
        canon_tid = _canonical_identity_key(tid)
        _require(bool(canon_tid), "tenant_id must contain non-whitespace identity characters")
        with self._lock:
            self._tombstones.add(canon_tid)
            return self._live_facts.pop(canon_tid, None) is not None

    def compile_for_trunk(
        self,
        trunk_embedder: Callable[[CanonicalFactRecord], np.ndarray],
        *,
        target_dim: int,
    ) -> Tuple[np.ndarray, str]:
        """Statelessly recompile surviving canonical facts onto ANY new trunk dimension `target_dim`."""
        d2 = require_strict_int(target_dim, "target_dim", min_value=1)
        with self._lock:
            live_snapshot = {k: list(v) for k, v in self._live_facts.items()}
        pool = _ExactIntegerEpochPool(d2, self.num_classes, scale=self.quant_scale, ridge_lambda=self.ridge_lambda)
        for tid in sorted(live_snapshot.keys()):
            recs = sorted(live_snapshot[tid], key=lambda r: (r.fact_key, r.canonical_digest()))
            xs = np.stack(
                [require_finite_array(trunk_embedder(r), "embedding", dtype=np.float64).reshape(d2) for r in recs],
                axis=0,
            )
            ys = np.array(
                [require_strict_int(r.label, "label", min_value=0, max_value=self.num_classes - 1) for r in recs],
                dtype=np.int64,
            )
            pool.add_tenant(tid, xs, ys)
        return pool.solve_weights(), pool.canonical_digest().hex()


__all__ = [
    "TAG_EPOCH_PROMOTE",
    "TAG_EPOCH_ROLLBACK",
    "TAG_TENANT_ENROLL",
    "TAG_TENANT_EXCISE",
    "ConsentedFeatureEpoch",
    "build_consented_linear_epoch",
    "build_consented_nonlinear_epoch",
    "build_consented_robe_cascade_epoch",
    "ConsentedEpochEvolutionEngine",
    "CanonicalFactRecord",
    "TrunkAgnosticMigrationRecompiler",
]
