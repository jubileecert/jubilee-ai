"""Jubilee AI v7.0 — Pillar 1 (Walls 1 & 2): Revocable Deep Micro-Columns,
Exact Integer Grassmannian Projector Pooling & Loewdin Multi-LoRA Spectral Guard.

Formal contracts (Lean 4.36.0, ``-DwarningAsError=true``, zero ``sorry``):
  - ``lean/V7M01ColumnDebitAndLocalObjective.lean`` .. ``lean/V7M12StackedKLoRAEnvelope.lean``
  - ``lean/JubileeV7Capstone.lean``

Design discipline:
  - 100% pure NumPy + stdlib (zero top-level ``torch`` / ``triton`` / ``transformers``).
  - Zero ``assert`` statements (safe under ``python -O -B``).
  - Exact ``Hot == Cold`` (``DelSHA == 0``), ``k!`` enrollment-order invariance, sticky ``C*``
    anti-resurrection, and inward (toward-zero) Grassmannian quantization preserving the
    deterministic sensitivity ceiling ``||Q_inward(U U^T)||_F^2 <= scale^2 * r``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import math
import struct
import threading
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import (
    canonical_signed_zero,
    encode_typed_tlv,
    require_finite_float,
    require_strict_int,
    require_utf8_str,
)
from .audit_ledger import sha256_bytes


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _trunc_fraction_inward(q: Fraction) -> int:
    """Exact inward (toward-zero) integer truncation of a rational number."""
    num, den = q.numerator, q.denominator
    if num >= 0:
        return num // den
    return -((-num) // den)


def _exact_rational_projector_inward(u: np.ndarray, scale: int) -> List[List[int]]:
    """Compute exact inward-truncated integer projector ``Q_inward(scale * U (U^T U)^{-1} U^T)`` over Q."""
    d, r = int(u.shape[0]), int(u.shape[1])
    u_q = [[Fraction.from_float(float(u[i, j])) for j in range(r)] for i in range(d)]
    # Build exact Gram matrix G = U^T U (r x r) augmented with I_r
    aug: List[List[Fraction]] = []
    for a in range(r):
        row = [sum((u_q[i][a] * u_q[i][b] for i in range(d)), Fraction(0)) for b in range(r)]
        row.extend(Fraction(1) if a == b else Fraction(0) for b in range(r))
        aug.append(row)
    # Exact Gauss-Jordan inversion over Q
    for col in range(r):
        piv = None
        for rr in range(col, r):
            if aug[rr][col] != 0:
                piv = rr
                break
        if piv is None:
            raise ValueError("Rank-deficient basis in exact rational projector computation.")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        piv_val = aug[col][col]
        aug[col] = [x / piv_val for x in aug[col]]
        for rr in range(r):
            if rr != col and aug[rr][col] != 0:
                factor = aug[rr][col]
                aug[rr] = [aug[rr][c] - factor * aug[col][c] for c in range(2 * r)]
    g_inv = [row[r:] for row in aug]
    # Compute U @ G_inv (d x r)
    ug_inv = [
        [sum((u_q[i][k] * g_inv[k][j] for k in range(r)), Fraction(0)) for j in range(r)]
        for i in range(d)
    ]
    out = [[0] * d for _ in range(d)]
    sc = int(scale)
    for i in range(d):
        for j in range(i, d):
            p_ij = sum((ug_inv[i][k] * u_q[j][k] for k in range(r)), Fraction(0))
            val = _trunc_fraction_inward(p_ij * sc)
            out[i][j] = val
            out[j][i] = val
    return out


def _inward_quantize_matrix(mat: np.ndarray, scale: int) -> np.ndarray:
    """Inward (toward-zero) integer quantization preserving ``||Q||_F^2 <= scale^2 * ||mat||_F^2``.

    Per ``V7M07InwardProjectorLedger.lean``, round-to-nearest (RNE) can break the deterministic
    Frobenius sensitivity ceiling on boundary entries, whereas ``np.trunc`` (toward-zero)
    preserves ``|Q_ij| <= scale * |mat_ij|`` entrywise and tightly preserves the ceiling.
    """
    _require(int(scale) > 0, "scale must be positive.")
    arr = np.asarray(mat, dtype=np.float64)
    _require(bool(np.all(np.isfinite(arr))), "Matrix must be finite.")
    sym = 0.5 * (arr + arr.T)
    return np.trunc(sym * float(scale)).astype(np.int64)


# ---------------------------------------------------------------------------
# Wall 1 (V7-M01..M06): Revocable L-Layer Deep Residual Micro-Columns
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeepMicroColumnPacket:
    """Owner-local L-layer nonlinear residual micro-column reading ONLY frozen Epoch-k ports.

    Every layer uses Paired-ReLU / ReLU residual projections (``W1, b1 -> ReLU -> W2, b2``)
    trained strictly on tenant-local data with zero cross-tenant mutable lateral reads.
    """

    column_id: str
    epoch_pin: int
    gate_center: np.ndarray
    gate_radius: float
    layer_weights: Tuple[Tuple[np.ndarray, np.ndarray], ...]
    output_weight: np.ndarray
    output_bias: np.ndarray

    @staticmethod
    def _clean_float_array(arr: Any, name: str, expected_ndim: int) -> np.ndarray:
        if isinstance(arr, np.ma.MaskedArray):
            raise ValueError(f"{name} forbids MaskedArray inputs.")
        if isinstance(arr, (bool, np.bool_, str, bytes)):
            raise ValueError(f"{name} must be a finite numeric array.")
        raw = np.asarray(arr)
        if raw.dtype == np.bool_ or raw.dtype.hasobject or raw.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"{name} must have real numeric dtype, got {raw.dtype}.")
        out = np.array(raw, dtype=np.float64, copy=True, order="C")
        if out.ndim != expected_ndim or out.size == 0:
            raise ValueError(f"{name} must be non-empty {expected_ndim}-D array, got shape {out.shape}.")
        if not bool(np.all(np.isfinite(out))):
            raise ValueError(f"{name} must contain only finite values.")
        out.setflags(write=False)
        return out

    def __post_init__(self) -> None:
        cid = require_utf8_str(self.column_id, "column_id")
        ep = require_strict_int(self.epoch_pin, "epoch_pin", min_value=0)
        gr = require_finite_float(self.gate_radius, "gate_radius", min_value=0.0)
        gc = self._clean_float_array(self.gate_center, "gate_center", 1)
        cur_dim = int(gc.shape[0])
        clean_layers: List[Tuple[np.ndarray, np.ndarray]] = []
        for idx, pair in enumerate(self.layer_weights):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"layer_weights[{idx}] must be a (W, b) 2-tuple.")
            w_m = self._clean_float_array(pair[0], f"layer_weights[{idx}].W", 2)
            b_v = self._clean_float_array(pair[1], f"layer_weights[{idx}].b", 1)
            _require(int(w_m.shape[0]) == cur_dim, f"layer_weights[{idx}].W input dim {w_m.shape[0]} != {cur_dim}.")
            _require(int(w_m.shape[1]) == int(b_v.shape[0]), f"layer_weights[{idx}] W/b output dim mismatch.")
            cur_dim = int(b_v.shape[0])
            clean_layers.append((w_m, b_v))
        ow = self._clean_float_array(self.output_weight, "output_weight", 2)
        ob = self._clean_float_array(self.output_bias, "output_bias", 1)
        _require(int(ow.shape[0]) == cur_dim, f"output_weight input dim {ow.shape[0]} != {cur_dim}.")
        _require(int(ow.shape[1]) == int(ob.shape[0]), "output_weight / output_bias dim mismatch.")
        object.__setattr__(self, "column_id", cid)
        object.__setattr__(self, "epoch_pin", ep)
        object.__setattr__(self, "gate_radius", gr)
        object.__setattr__(self, "gate_center", gc)
        object.__setattr__(self, "layer_weights", tuple(clean_layers))
        object.__setattr__(self, "output_weight", ow)
        object.__setattr__(self, "output_bias", ob)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the L-layer micro-column on ``x`` (shape ``(N, d)`` or ``(d,)``)."""
        if isinstance(x, np.ma.MaskedArray):
            raise ValueError("Input x forbids MaskedArray inputs.")
        raw = np.asarray(x)
        if raw.dtype == np.bool_ or raw.dtype.hasobject or raw.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"Input x must have real numeric dtype, got {raw.dtype}.")
        arr = np.asarray(raw, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        _require(arr.ndim == 2 and int(arr.shape[1]) == int(self.gate_center.shape[0]), "Input x must be 1-D or 2-D matching gate_center dim.")
        _require(bool(np.all(np.isfinite(arr))), "Input x must contain only finite values.")
        # Overflow/underflow-safe row-wise rescaled Euclidean distance (`W5-02-S04-F05`)
        gc_max = float(np.max(np.abs(self.gate_center)))
        scale_a = np.maximum(np.max(np.abs(arr), axis=1), gc_max)
        safe_sa = np.where((scale_a > 0.0) & np.isfinite(scale_a), scale_a, 1.0)
        diff_s = (arr / safe_sa[:, None]) - (self.gate_center[None, :] / safe_sa[:, None])
        m_row = np.max(np.abs(diff_s), axis=1)
        safe_m = np.where((m_row > 0.0) & np.isfinite(m_row), m_row, 1.0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            dists = np.where(
                m_row == 0.0,
                0.0,
                (np.linalg.norm(diff_s / safe_m[:, None], axis=1) * m_row) * scale_a,
            )
        active = dists <= float(self.gate_radius)
        out_dim = int(self.output_bias.shape[0])
        out = np.zeros((arr.shape[0], out_dim), dtype=np.float64)
        if not np.any(active):
            return out[0] if single else out
        h = arr[active]
        for w_mat, b_vec in self.layer_weights:
            h = np.maximum(0.0, h @ w_mat + b_vec[None, :])
        res = h @ self.output_weight + self.output_bias[None, :]
        if not bool(np.all(np.isfinite(res))):
            raise ValueError("DeepMicroColumnPacket.forward produced non-finite values.")
        out[active] = res
        return out[0] if single else out

    def canonical_bytes(self) -> bytes:
        """Canonical length- and shape-framed little-endian byte digest independent of enrollment order."""
        h = hashlib.sha256()
        h.update(b"deep_micro_col_v2:")
        cid_b = self.column_id.encode("utf-8")
        ep_len = max(1, (self.epoch_pin.bit_length() + 7) // 8)
        ep_b = self.epoch_pin.to_bytes(ep_len, "big")
        gc = np.where(self.gate_center == 0.0, 0.0, self.gate_center).astype("<f8", copy=False)
        h.update(struct.pack(">QQQQ", len(cid_b), len(ep_b), int(gc.shape[0]), len(self.layer_weights)))
        h.update(cid_b)
        h.update(ep_b)
        h.update(gc.tobytes())
        h.update(struct.pack("<d", canonical_signed_zero(float(self.gate_radius))))
        for w_mat, b_vec in self.layer_weights:
            h.update(struct.pack(">QQQ", int(w_mat.shape[0]), int(w_mat.shape[1]), int(b_vec.shape[0])))
            h.update(np.where(w_mat == 0.0, 0.0, w_mat).astype("<f8", copy=False).tobytes())
            h.update(np.where(b_vec == 0.0, 0.0, b_vec).astype("<f8", copy=False).tobytes())
        h.update(
            struct.pack(
                ">QQQ",
                int(self.output_weight.shape[0]),
                int(self.output_weight.shape[1]),
                int(self.output_bias.shape[0]),
            )
        )
        h.update(np.where(self.output_weight == 0.0, 0.0, self.output_weight).astype("<f8", copy=False).tobytes())
        h.update(np.where(self.output_bias == 0.0, 0.0, self.output_bias).astype("<f8", copy=False).tobytes())
        return h.digest()


class RevocableDeepMicroColumnBank:
    """Exact ``Hot == Cold`` (`DelSHA == 0`), ``k!``-invariant bank of deep micro-columns.

    Enforces:
      1. Read-only lateral ports pinned to frozen ``epoch_pin`` (zero cross-tenant coupling).
      2. Sticky ``C*`` tombstones preventing post-excision resurrection.
      3. Canonical sorted-ID summation in exact integer-quantized ticks before single-RNE decode,
         eliminating enrollment-order floating-point drift (``V7M02CanonicalColumnBytes.lean``).
    """

    def __init__(self, *, epoch_pin: int = 0, out_dim: int = 1, quantum_scale: int = 1 << 20) -> None:
        self.epoch_pin = require_strict_int(epoch_pin, "epoch_pin", min_value=0)
        self.out_dim = require_strict_int(out_dim, "out_dim", min_value=1)
        self.quantum_scale = require_strict_int(quantum_scale, "quantum_scale", min_value=1)
        self._lock = threading.RLock()
        self._live: Dict[str, DeepMicroColumnPacket] = {}
        self._tombstones: Set[str] = set()

    def enroll(self, packet: DeepMicroColumnPacket) -> bool:
        if packet.epoch_pin != self.epoch_pin:
            exp_s = f"<int:{self.epoch_pin.bit_length()}b>" if self.epoch_pin.bit_length() > 128 else str(self.epoch_pin)
            got_s = f"<int:{packet.epoch_pin.bit_length()}b>" if packet.epoch_pin.bit_length() > 128 else str(packet.epoch_pin)
            raise ValueError(f"Epoch pin mismatch: expected {exp_s}, got {got_s}.")
        if int(packet.output_bias.shape[0]) != self.out_dim:
            raise ValueError(
                f"Output dim mismatch: expected {self.out_dim}, got {packet.output_bias.shape[0]}."
            )
        with self._lock:
            if packet.column_id in self._tombstones or packet.column_id in self._live:
                return False
            self._live[packet.column_id] = packet
            return True

    def excise(self, column_id: str) -> bool:
        cid = require_utf8_str(column_id, "column_id")
        with self._lock:
            self._tombstones.add(cid)
            return self._live.pop(cid, None) is not None

    @property
    def live_ids(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._live.keys()))

    @property
    def tombstones(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._tombstones))

    def canonical_serve_digest(self) -> str:
        """D_serve digest depending ONLY on surviving live columns (0 bytes of tombstones)."""
        with self._lock:
            snap = [(cid, self._live[cid]) for cid in sorted(self._live.keys())]
        h = hashlib.sha256()
        h.update(b"v7_deep_col_bank_v2:")
        ep_b = self.epoch_pin.to_bytes(max(1, (self.epoch_pin.bit_length() + 7) // 8), "big")
        qs_b = self.quantum_scale.to_bytes(max(1, (self.quantum_scale.bit_length() + 7) // 8), "big")
        h.update(struct.pack(">QQQQ", len(ep_b), self.out_dim, len(qs_b), len(snap)))
        h.update(ep_b)
        h.update(qs_b)
        for _cid, pkt in snap:
            h.update(pkt.canonical_bytes())
        return h.hexdigest()

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Canonical sorted-ID exact-integer pooled forward pass (``k!``-invariant, ``Hot == Cold``)."""
        if isinstance(x, np.ma.MaskedArray):
            raise ValueError("Input x forbids MaskedArray inputs.")
        raw = np.asarray(x)
        if raw.dtype == np.bool_ or raw.dtype.hasobject or raw.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"Input x must have real numeric dtype, got {raw.dtype}.")
        arr = np.asarray(raw, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        _require(arr.ndim == 2 and bool(np.all(np.isfinite(arr))), "Input x must be finite 1-D or 2-D.")
        with self._lock:
            live_pkts = [self._live[cid] for cid in sorted(self._live.keys())]
        n_rows = int(arr.shape[0])
        if not live_pkts:
            out_z = np.zeros((n_rows, self.out_dim), dtype=np.float64)
            return out_z[0] if single else out_z

        deltas: List[np.ndarray] = []
        max_abs_delta = 0.0
        for pkt in live_pkts:
            delta = pkt.forward(arr)
            if not bool(np.all(np.isfinite(delta))):
                raise ValueError("Non-finite micro-column output delta.")
            d_max = float(np.max(np.abs(delta))) if delta.size > 0 else 0.0
            if d_max > max_abs_delta:
                max_abs_delta = d_max
            deltas.append(delta)

        # Use vectorized int64 ONLY when scale is power-of-2 and mathematically provably wrap-free
        # (`|delta * scale| <= 2^52` and `K * |delta * scale| < 2^62`), guaranteeing 100% bit-exact
        # agreement with arbitrary-precision exact-int accumulation (`W2-02-S06-F08`).
        is_pow2_scale = (self.quantum_scale & (self.quantum_scale - 1)) == 0
        use_fast_i64 = False
        if is_pow2_scale and self.quantum_scale <= (1 << 40):
            scale_f = float(self.quantum_scale)
            max_scaled = max_abs_delta * scale_f
            if (
                math.isfinite(max_scaled)
                and max_scaled <= float(1 << 52)
                and max_scaled * float(len(deltas)) < float(1 << 62)
            ):
                use_fast_i64 = True

        if use_fast_i64:
            scale_f = float(self.quantum_scale)
            acc_i64 = np.zeros((n_rows, self.out_dim), dtype=np.int64)
            for delta in deltas:
                acc_i64 = acc_i64 + np.trunc(delta * scale_f).astype(np.int64)
            out = acc_i64.astype(np.float64) / scale_f
        else:
            acc_py = [[0] * self.out_dim for _ in range(n_rows)]
            sc = self.quantum_scale
            for delta in deltas:
                for r_i in range(n_rows):
                    row_acc = acc_py[r_i]
                    for c_i in range(self.out_dim):
                        row_acc[c_i] += _trunc_fraction_inward(Fraction.from_float(float(delta[r_i, c_i])) * sc)
            out = np.empty((n_rows, self.out_dim), dtype=np.float64)
            for r_i in range(n_rows):
                for c_i in range(self.out_dim):
                    val_f = float(Fraction(acc_py[r_i][c_i], sc))
                    if not math.isfinite(val_f):
                        raise OverflowError("Pooled micro-column output overflowed float64.")
                    out[r_i, c_i] = val_f
        return out[0] if single else out


def construct_cyclic_ring_depth2_column(
    *,
    column_id: str,
    m_pairs: int = 6,
    radius: float = 5.0,
    proj_basis: Optional[np.ndarray] = None,
    epoch_pin: int = 0,
    gate_radius: float = 1e6,
) -> DeepMicroColumnPacket:
    """Construct an exact width-``m`` depth-2 ReLU micro-column separating a convex ``2m``-ring.

    Matches ``V7M03ConvexRingDepthCeiling.lean``: on a strictly convex cyclic ``2m``-point
    alternating ring, EVERY depth-1 affine/robe reader is capped at ``(m + 1) / (2m)``
    (e.g. ``7/12 = 58.33%`` at ``m = 6``), whereas this depth-2 width-``m`` ReLU column
    achieves ``2m / 2m = 100.0%`` with strictly positive margin!
    """
    _require(int(m_pairs) >= 2, "m_pairs must be >= 2.")
    m = int(m_pairs)
    n_pts = 2 * m
    angles = np.array([2.0 * math.pi * k / float(n_pts) for k in range(n_pts)], dtype=np.float64)
    # Peak half-space unit normals targeting each positive (even) vertex k = 0, 2, ..., 2m-2
    # At positive vertex k: u_k . p_k = radius; at adjacent negative vertices k +/- 1:
    # u_k . p_{k+/-1} = radius * cos(pi / m). Setting bias = -radius * (1 + cos(pi/m))/2
    # activates ONLY vertex k with positive margin gap = radius * (1 - cos(pi/m))/2 > 0!
    cos_adj = math.cos(math.pi / float(m))
    thresh = 0.5 * float(radius) * (1.0 + cos_adj)
    gap = 0.5 * float(radius) * (1.0 - cos_adj)

    w1_2d = np.zeros((2, m), dtype=np.float64)
    b1 = np.full((m,), -thresh, dtype=np.float64)
    for j in range(m):
        theta = angles[2 * j]
        w1_2d[0, j] = math.cos(theta)
        w1_2d[1, j] = math.sin(theta)

    if proj_basis is not None:
        pb = np.asarray(proj_basis, dtype=np.float64)
        _require(pb.ndim == 2 and pb.shape[1] == 2, "proj_basis must have shape (d, 2).")
        w1 = pb @ w1_2d
        center = np.zeros((pb.shape[0],), dtype=np.float64)
    else:
        w1 = w1_2d
        center = np.zeros((2,), dtype=np.float64)

    # Output = (2 / gap) * sum_j ReLU(u_j . x - thresh) - 1.0 -> +1.0 on even, -1.0 on odd!
    w_out = np.full((m, 1), 2.0 / gap, dtype=np.float64)
    b_out = np.array([-1.0], dtype=np.float64)
    return DeepMicroColumnPacket(
        column_id=column_id,
        epoch_pin=epoch_pin,
        gate_center=center,
        gate_radius=float(gate_radius),
        layer_weights=((w1, b1),),
        output_weight=w_out,
        output_bias=b_out,
    )


# ---------------------------------------------------------------------------
# Wall 2 (V7-M07..M12): Exact Integer Grassmannian Projector Bank & Loewdin Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GrassmannConsensusResult:
    """Consensus rank-r subspace extracted from the integer Grassmannian projector ledger."""

    basis: np.ndarray
    eigenvalues: np.ndarray
    spectral_gap: float
    active_tenants: int
    private_released: bool
    abstained: bool
    zcdp_rho_spent: float


class ExactGrassmannProjectorBank:
    """Exact ``AddCommGroup`` integer Grassmannian projector ledger (``V7-M07..M10``).

    Each tenant's learned layer-``l`` rank-``r`` subspace ``U_t`` (orthonormal columns) is
    stored as its inward-quantized orthogonal projector ``Q_inward(U_t U_t^T) in Z^{p x p}``.

    Properties proved in ``V7M07..V7M10``:
      - ``O(r)`` basis-rotation / sign-flip invariance (depends ONLY on ``span(U_t)``).
      - ``k!`` enrollment-order invariance and exact ``O(1)`` subtraction (``DelSHA == 0``).
      - Tight Frobenius sensitivity ``||Q_inward(P_t)||_F^2 <= scale^2 * r`` (preserved by
        inward toward-zero truncation, whereas RNE provably violates it).
      - Top-``r`` eigenvectors of the pooled ledger equal the exact Ky Fan chordal Fréchet
        consensus subspace on ``Gr(r, p)``.
      - Optional upper-triangular Discrete-Gaussian zCDP release with hard budget odometer.
    """

    def __init__(
        self,
        *,
        dim: int,
        rank: int,
        scale: int = 10_000,
        zcdp_budget: float = 1.0,
    ) -> None:
        self.dim = require_strict_int(dim, "dim", min_value=2)
        self.rank = require_strict_int(rank, "rank", min_value=1, max_value=self.dim - 1)
        self.scale = require_strict_int(scale, "scale", min_value=1)
        self.zcdp_budget = require_finite_float(zcdp_budget, "zcdp_budget", min_value=0.0)
        _require(self.zcdp_budget > 0.0, "zcdp_budget must be finite and positive.")
        self._lock = threading.RLock()
        self._zcdp_budget_exact = Fraction.from_float(self.zcdp_budget)
        self._zcdp_spent_exact = Fraction(0)
        self.zcdp_spent = 0.0
        # Exact arbitrary-precision Python integer ledger eliminates int64 wraparound (`B05-25`).
        self._pool_int: List[List[int]] = [[0] * self.dim for _ in range(self.dim)]
        self._tenant_q: Dict[str, List[List[int]]] = {}
        self._tombstones: Set[str] = set()
        self._private_release_counter: int = 0

    def _encode_projector(self, basis: np.ndarray) -> List[List[int]]:
        u = np.asarray(basis, dtype=np.float64)
        _require(u.shape == (self.dim, self.rank), f"Expected basis shape {(self.dim, self.rank)}, got {u.shape}.")
        _require(bool(np.all(np.isfinite(u))), "Basis must contain only finite entries.")
        max_abs = float(np.max(np.abs(u)))
        _require(math.isfinite(max_abs) and max_abs > 0.0, "Basis must be non-zero.")
        u_scaled = u / max_abs
        u_svd, s_vals, _ = np.linalg.svd(u_scaled, full_matrices=False)
        _require(
            bool(np.all(np.isfinite(u_svd))) and bool(np.all(np.isfinite(s_vals))),
            "Basis SVD produced non-finite values.",
        )
        _require(s_vals.size == self.rank and float(s_vals[0]) > 0.0, "Basis has zero leading singular value.")
        rel_rank_tol = max(1e-12, 100.0 * float(max(self.dim, self.rank)) * float(np.finfo(np.float64).eps))
        _require(
            float(s_vals[-1]) > rel_rank_tol * float(s_vals[0]),
            f"Rank-deficient basis: s_min/s_max={float(s_vals[-1] / s_vals[0]):.3e} <= {rel_rank_tol:.3e}.",
        )
        kappa = float(s_vals[0] / s_vals[-1])
        proj = u_svd @ u_svd.T
        sym = 0.5 * (proj + proj.T)
        # Certified interval test: if any scaled entry could straddle an integer due to floating-point
        # roundoff (or scale is too large for exact float64 integers), resolve via exact rational projection!
        err_proj = max(1e-11, 64.0 * float(self.dim) * kappa * float(np.finfo(np.float64).eps))
        use_exact = self.scale > (1 << 40)
        if not use_exact:
            scaled = sym * float(self.scale)
            delta_tick = err_proj * float(self.scale)
            if not math.isfinite(delta_tick) or delta_tick >= 0.25:
                use_exact = True
            else:
                dist_to_int = np.abs(scaled - np.rint(scaled))
                if bool(np.any(dist_to_int <= delta_tick)):
                    use_exact = True

        if use_exact:
            q_int = _exact_rational_projector_inward(u, self.scale)
        else:
            q_arr = np.trunc(scaled)
            q_int = [[int(q_arr[i, j]) for j in range(self.dim)] for i in range(self.dim)]

        # Verify tight inward sensitivity bound ||Q||_F^2 <= scale^2 * r without formatting >4300-digit ints (`W5-02-S04-F06`)
        frob_sq = sum(val * val for row in q_int for val in row)
        cap_sq = int(self.scale) * int(self.scale) * int(self.rank)
        if frob_sq > cap_sq:
            raise ValueError(
                f"Inward sensitivity invariant breached: bit_len(frob_sq)={frob_sq.bit_length()} > bit_len(cap_sq)={cap_sq.bit_length()}."
            )
        return q_int

    def enroll_subspace(self, tenant_id: str, basis: np.ndarray) -> bool:
        tid = require_utf8_str(tenant_id, "tenant_id")
        with self._lock:
            if tid in self._tombstones or tid in self._tenant_q:
                return False
            q_int = self._encode_projector(basis)
            self._tenant_q[tid] = q_int
            for i in range(self.dim):
                row_p = self._pool_int[i]
                row_q = q_int[i]
                for j in range(self.dim):
                    row_p[j] += row_q[j]
            return True

    def excise_tenant(self, tenant_id: str) -> bool:
        tid = require_utf8_str(tenant_id, "tenant_id")
        with self._lock:
            self._tombstones.add(tid)
            q_int = self._tenant_q.pop(tid, None)
            if q_int is None:
                return False
            for i in range(self.dim):
                row_p = self._pool_int[i]
                row_q = q_int[i]
                for j in range(self.dim):
                    row_p[j] -= row_q[j]
            return True

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._tenant_q)

    def ledger_sha256(self) -> str:
        """Canonical SHA-256 digest of the exact integer pooled projector sum (``DelSHA == 0``)."""
        with self._lock:
            pool_snap = [list(row) for row in self._pool_int]
        min_i64 = -(1 << 63)
        max_i64 = (1 << 63) - 1
        fits_i64 = all(min_i64 <= v <= max_i64 for row in pool_snap for v in row)
        if fits_i64:
            arr_i64 = np.array(pool_snap, dtype="<i8")
            return sha256_bytes(arr_i64.tobytes())
        return sha256_bytes(
            encode_typed_tlv(
                ("JUBILEE_GRASSMANN_WIDE_V3", self.dim, tuple(tuple(row) for row in pool_snap))
            )
        )

    def sensitivity_l2(self) -> float:
        """Exact L2/Frobenius sensitivity of one tenant deposit in integer ticks: ``scale * sqrt(r)``."""
        try:
            val = float(self.scale) * math.sqrt(float(self.rank))
        except OverflowError:
            return float("inf")
        return val if math.isfinite(val) else float("inf")

    def phase_law_holds(self, *, eigengap_per_tenant: float, sigma_ticks: float) -> bool:
        """Verify ``V7M10PrivateGrassmannPhaseLaw`` Davis-Kahan recovery inequality:
        ``N * scale * g > 4 * sigma * sqrt(dim)``.
        """
        g = require_finite_float(eigengap_per_tenant, "eigengap_per_tenant")
        s = require_finite_float(sigma_ticks, "sigma_ticks", min_value=0.0)
        with self._lock:
            n_act = len(self._tenant_q)
        if self.scale > (1 << 500):
            if n_act <= 0 or g <= 0.0:
                return False
            lhs_q = Fraction(n_act * self.scale, 1) * Fraction.from_float(g)
            rhs_q = Fraction(4, 1) * Fraction.from_float(s) * Fraction.from_float(math.sqrt(float(self.dim)))
            return lhs_q > rhs_q
        lhs = float(n_act) * float(self.scale) * g
        rhs = 4.0 * s * math.sqrt(float(self.dim))
        return lhs > rhs

    def consensus_subspace(
        self,
        *,
        sigma_ticks: float = 0.0,
        rng_seed: Optional[int] = None,
    ) -> GrassmannConsensusResult:
        """Extract the top-``r`` Ky Fan chordal Fréchet consensus subspace.

        When ``sigma_ticks > 0``, injects symmetric upper-triangular integer-rounded Gaussian
        noise (matching ``V7-M10`` zCDP accounting ``rho = scale^2 * r / (2 * sigma^2)``) and
        halts fail-closed if the exact zCDP odometer would exceed ``zcdp_budget``.
        """
        if isinstance(sigma_ticks, (bool, np.bool_)):
            raise ValueError("sigma_ticks must be a finite nonnegative real number.")
        sigma_val = require_finite_float(sigma_ticks, "sigma_ticks", min_value=0.0)
        private = sigma_val > 0.0

        with self._lock:
            n_active = len(self._tenant_q)
            if not private and n_active == 0:
                return GrassmannConsensusResult(
                    basis=np.eye(self.dim, self.rank, dtype=np.float64),
                    eigenvalues=np.zeros((self.dim,), dtype=np.float64),
                    spectral_gap=0.0,
                    active_tenants=0,
                    private_released=False,
                    abstained=True,
                    zcdp_rho_spent=self.zcdp_spent,
                )

            # Normalize exact wide-integer pool by `self.scale` without int64/float64 overflow.
            mat_scaled = np.array(
                [[float(Fraction(v, self.scale)) for v in row] for row in self._pool_int],
                dtype=np.float64,
            )
            reported_tenants = n_active
            if private:
                sigma_exact = Fraction.from_float(sigma_val)
                # Exact rational sigma_count avoids float(self.scale) OverflowError when scale > 10^308
                sigma_count_exact = max(Fraction(1), sigma_exact / self.scale)
                rho_mat_exact = Fraction(self.scale * self.scale * self.rank, 2) / (sigma_exact * sigma_exact)
                rho_cnt_exact = Fraction(1, 2) / (sigma_count_exact * sigma_count_exact)
                rho_step_exact = rho_mat_exact + rho_cnt_exact
                next_spent_exact = self._zcdp_spent_exact + rho_step_exact
                if next_spent_exact > self._zcdp_budget_exact:
                    # Fail closed WITHOUT leaking un-noised active_count on budget exhaustion!
                    return GrassmannConsensusResult(
                        basis=np.zeros((self.dim, self.rank), dtype=np.float64),
                        eigenvalues=np.zeros((self.dim,), dtype=np.float64),
                        spectral_gap=0.0,
                        active_tenants=0,
                        private_released=False,
                        abstained=True,
                        zcdp_rho_spent=self.zcdp_spent,
                    )
                if rng_seed is not None and (isinstance(rng_seed, (bool, np.bool_)) or not isinstance(rng_seed, int)):
                    raise ValueError("rng_seed must be an int or None.")
                cand_counter = self._private_release_counter + 1
                if rng_seed is None:
                    rng = np.random.default_rng()
                else:
                    # Fold monotonic release counter into SeedSequence so repeated calls NEVER reuse noise!
                    rng = np.random.default_rng(np.random.SeedSequence([int(rng_seed), cand_counter]))
                # Symmetric upper-triangular discrete-Gaussian perturbation
                noise = np.zeros((self.dim, self.dim), dtype=np.float64)
                tri = np.triu_indices(self.dim)
                with np.errstate(over="ignore", invalid="ignore"):
                    raw_z = np.rint(rng.normal(0.0, sigma_val, size=tri[0].shape[0]))
                if not bool(np.all(np.isfinite(raw_z))):
                    raise ValueError("Private Grassmannian noise overflowed float64.")
                noise[tri] = raw_z
                noise = noise + np.triu(noise, 1).T
                # Avoid float(self.scale) OverflowError for huge arbitrary-precision scales (`W2-02-S06-F04`)
                if self.scale > (1 << 500):
                    noise_scaled = np.array(
                        [[float(Fraction.from_float(float(noise[i, j])) / self.scale) for j in range(self.dim)] for i in range(self.dim)],
                        dtype=np.float64,
                    )
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        noise_scaled = noise / float(self.scale)
                with np.errstate(over="ignore", invalid="ignore"):
                    mat_scaled = mat_scaled + noise_scaled
                if not bool(np.all(np.isfinite(mat_scaled))):
                    raise ValueError("Perturbed Grassmannian matrix overflowed float64.")
                # Perturb active tenant count under the charged zCDP count budget (zero un-noised count leak!)
                try:
                    sigma_count_f = float(sigma_count_exact)
                except OverflowError as exc:
                    raise ValueError("zCDP count noise scale overflowed float64.") from exc
                if not math.isfinite(sigma_count_f):
                    raise ValueError("zCDP count noise scale is non-finite.")
                raw_cnt = float(n_active) + float(rng.normal(0.0, sigma_count_f))
                if not math.isfinite(raw_cnt):
                    raise ValueError("Perturbed active tenant count overflowed float64.")
                reported_tenants = max(0, int(round(raw_cnt)))
                # Compute and validate eigendecomposition BEFORE committing counter/zCDP budget (`W5-02-S04-F11`)!
                eigvals, eigvecs = np.linalg.eigh(mat_scaled)
                if not (bool(np.all(np.isfinite(eigvals))) and bool(np.all(np.isfinite(eigvecs)))):
                    raise ValueError("Grassmannian eigendecomposition produced non-finite values.")
                order = np.argsort(eigvals)[::-1]
                eigvals = eigvals[order]
                eigvecs = eigvecs[:, order]
                gap = float(eigvals[self.rank - 1] - eigvals[self.rank])
                if not math.isfinite(gap):
                    raise ValueError("Grassmannian spectral gap is non-finite.")
                self._private_release_counter = cand_counter
                self._zcdp_spent_exact = next_spent_exact
                self.zcdp_spent = float(next_spent_exact)
                return GrassmannConsensusResult(
                    basis=eigvecs[:, : self.rank].copy(),
                    eigenvalues=eigvals,
                    spectral_gap=gap,
                    active_tenants=reported_tenants,
                    private_released=True,
                    abstained=False,
                    zcdp_rho_spent=float(self.zcdp_spent),
                )
            spent_snap = float(self.zcdp_spent)

        if not bool(np.all(np.isfinite(mat_scaled))):
            raise ValueError("Scaled Grassmannian matrix is non-finite.")
        eigvals, eigvecs = np.linalg.eigh(mat_scaled)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        gap = float(eigvals[self.rank - 1] - eigvals[self.rank])
        return GrassmannConsensusResult(
            basis=eigvecs[:, : self.rank].copy(),
            eigenvalues=eigvals,
            spectral_gap=gap,
            active_tenants=reported_tenants,
            private_released=False,
            abstained=False,
            zcdp_rho_spent=spent_snap,
        )


def loewdin_symmetric_orthogonalize(
    columns_by_id: Mapping[str, np.ndarray],
    *,
    collinearity_tol: float = 1e-9,
) -> Dict[str, np.ndarray]:
    """Permutation-equivariant Loewdin symmetric orthogonalization ``U G^{-1/2}`` (``V7-M11``).

    Unlike Gram-Schmidt (which depends on enrollment order!), ``(U Pi)(Pi^T G Pi)^{-1/2} =
    U G^{-1/2} Pi`` is strictly permutation-equivariant: permuting input skill IDs produces
    identical orthogonalized columns per skill ID and guarantees ``Hot == Cold``!
    Fails closed with ``ValueError`` when columns are non-finite, rank-deficient, or collinear.
    """
    tol = require_finite_float(collinearity_tol, "collinearity_tol", min_value=0.0, strict_min=True)
    if not columns_by_id:
        return {}
    sids = sorted(columns_by_id.keys())
    cols: List[np.ndarray] = []
    expected_dim: Optional[int] = None
    for sid in sids:
        v = np.asarray(columns_by_id[sid], dtype=np.float64).reshape(-1)
        _require(v.size > 0 and bool(np.all(np.isfinite(v))), f"Non-finite or empty column for skill {sid!r}.")
        if expected_dim is None:
            expected_dim = int(v.size)
        else:
            _require(int(v.size) == expected_dim, f"Dimension mismatch for skill {sid!r}.")
        m = float(np.max(np.abs(v)))
        _require(math.isfinite(m) and m > 0.0, f"Zero-norm column for skill {sid!r}.")
        vs = v / m
        unit_nrm = float(np.linalg.norm(vs))
        # Decouple zero-norm rejection from collinearity_tol so well-conditioned small-norm frames work (`W5-02-S04-F12`)
        _require(math.isfinite(unit_nrm) and unit_nrm > 0.0, f"Zero-norm column for skill {sid!r}.")
        cols.append(vs / unit_nrm)
    u_mat = np.stack(cols, axis=1)  # (d, K)
    gram = u_mat.T @ u_mat
    gram = 0.5 * (gram + gram.T)
    _require(bool(np.all(np.isfinite(gram))), "Non-finite Gram matrix in Loewdin orthogonalization.")
    eigvals, eigvecs = np.linalg.eigh(gram)
    _require(
        bool(np.all(np.isfinite(eigvals))) and bool(np.all(np.isfinite(eigvecs))),
        "Non-finite Gram eigendecomposition in Loewdin orthogonalization.",
    )
    min_eig = float(np.min(eigvals))
    if not (math.isfinite(min_eig) and min_eig > tol):
        raise ValueError(
            f"Loewdin singularity obstruction (mu = 1 / collinear frame): min_eig={min_eig:.3e}."
        )
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
    u_orth = u_mat @ inv_sqrt
    _require(bool(np.all(np.isfinite(u_orth))), "Non-finite Loewdin orthogonalized factor.")
    gram_err = float(np.max(np.abs(u_orth.T @ u_orth - np.eye(len(sids), dtype=np.float64))))
    _require(
        math.isfinite(gram_err) and gram_err <= 1e-6,
        f"Loewdin orthogonality postcondition failed: gram_err={gram_err:.3e}.",
    )
    return {sid: u_orth[:, i].copy() for i, sid in enumerate(sids)}


def stacked_klora_gershgorin_envelope(
    layer_coherences: Sequence[float],
    layer_counts: Sequence[int],
    layer_lipschitz: Sequence[float],
    layer_scales: Sequence[float],
    layer_local_errors: Sequence[float],
) -> float:
    """Closed-form multi-layer stacked K-LoRA error envelope (``V7M12StackedKLoRAEnvelope.lean``).

    Computes ``e_L = sum_l c_l * prod_{j > l} L_j * s_j * (1 + (K_j - 1) * mu_j)``.
    """
    n_layers = len(layer_coherences)
    _require(
        len(layer_counts) == n_layers
        and len(layer_lipschitz) == n_layers
        and len(layer_scales) == n_layers
        and len(layer_local_errors) == n_layers,
        "All layer sequences must have identical length.",
    )
    cohs = [require_finite_float(v, f"layer_coherences[{i}]", min_value=0.0) for i, v in enumerate(layer_coherences)]
    cnts = [require_strict_int(v, f"layer_counts[{i}]", min_value=0) for i, v in enumerate(layer_counts)]
    lips = [require_finite_float(v, f"layer_lipschitz[{i}]", min_value=0.0) for i, v in enumerate(layer_lipschitz)]
    scls = [require_finite_float(v, f"layer_scales[{i}]", min_value=0.0) for i, v in enumerate(layer_scales)]
    errs = [require_finite_float(v, f"layer_local_errors[{i}]", min_value=0.0) for i, v in enumerate(layer_local_errors)]
    total = 0.0
    for ell in range(n_layers):
        # Skip exact zero-error layers BEFORE multiplying downstream factors so 0.0 * inf never yields NaN (`W5-02-S04-F12`)
        c_ell = errs[ell]
        if c_ell == 0.0:
            continue
        prod = 1.0
        for j in range(ell + 1, n_layers):
            k_j = max(1, cnts[j])
            factor = lips[j] * scls[j] * (1.0 + float(k_j - 1) * cohs[j])
            if factor == 0.0:
                prod = 0.0
                break
            prod *= factor
            if not math.isfinite(prod):
                return float("inf")
        term = c_ell * prod
        if not math.isfinite(term):
            return float("inf")
        total += term
        if not math.isfinite(total):
            return float("inf")
    return float(total)


__all__ = [
    "DeepMicroColumnPacket",
    "RevocableDeepMicroColumnBank",
    "construct_cyclic_ring_depth2_column",
    "GrassmannConsensusResult",
    "ExactGrassmannProjectorBank",
    "loewdin_symmetric_orthogonalize",
    "stacked_klora_gershgorin_envelope",
]
