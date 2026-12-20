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
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .audit_ledger import canonical_json_bytes, sha256_bytes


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

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the L-layer micro-column on ``x`` (shape ``(N, d)`` or ``(d,)``)."""
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        _require(arr.ndim == 2, "Input x must be 1-D or 2-D.")
        dists = np.linalg.norm(arr - self.gate_center[None, :], axis=1)
        active = dists <= float(self.gate_radius)
        out_dim = int(self.output_bias.shape[0])
        out = np.zeros((arr.shape[0], out_dim), dtype=np.float64)
        if not np.any(active):
            return out[0] if single else out
        h = arr[active]
        for w_mat, b_vec in self.layer_weights:
            h = np.maximum(0.0, h @ w_mat + b_vec[None, :])
        out[active] = h @ self.output_weight + self.output_bias[None, :]
        return out[0] if single else out

    def canonical_bytes(self) -> bytes:
        """Canonical little-endian byte digest independent of enrollment order."""
        h = hashlib.sha256()
        h.update(self.column_id.encode("utf-8"))
        h.update(int(self.epoch_pin).to_bytes(8, "little", signed=False))
        h.update(np.asarray(self.gate_center, dtype="<f8").tobytes())
        h.update(np.float64(self.gate_radius).astype("<f8").tobytes())
        for w_mat, b_vec in self.layer_weights:
            h.update(np.asarray(w_mat, dtype="<f8").tobytes())
            h.update(np.asarray(b_vec, dtype="<f8").tobytes())
        h.update(np.asarray(self.output_weight, dtype="<f8").tobytes())
        h.update(np.asarray(self.output_bias, dtype="<f8").tobytes())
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
        _require(int(out_dim) >= 1, "out_dim must be >= 1.")
        _require(int(quantum_scale) >= 1, "quantum_scale must be >= 1.")
        self.epoch_pin = int(epoch_pin)
        self.out_dim = int(out_dim)
        self.quantum_scale = int(quantum_scale)
        self._live: Dict[str, DeepMicroColumnPacket] = {}
        self._tombstones: Set[str] = set()

    def enroll(self, packet: DeepMicroColumnPacket) -> bool:
        _require(
            packet.epoch_pin == self.epoch_pin,
            f"Epoch pin mismatch: expected {self.epoch_pin}, got {packet.epoch_pin}.",
        )
        _require(
            int(packet.output_bias.shape[0]) == self.out_dim,
            f"Output dim mismatch: expected {self.out_dim}, got {packet.output_bias.shape[0]}.",
        )
        if packet.column_id in self._tombstones or packet.column_id in self._live:
            return False
        self._live[packet.column_id] = packet
        return True

    def excise(self, column_id: str) -> bool:
        self._tombstones.add(column_id)
        return self._live.pop(column_id, None) is not None

    @property
    def live_ids(self) -> Tuple[str, ...]:
        return tuple(sorted(self._live.keys()))

    @property
    def tombstones(self) -> Tuple[str, ...]:
        return tuple(sorted(self._tombstones))

    def canonical_serve_digest(self) -> str:
        """D_serve digest depending ONLY on surviving live columns (0 bytes of tombstones)."""
        h = hashlib.sha256()
        h.update(f"v7_deep_col_bank_v1|ep={self.epoch_pin}|od={self.out_dim}".encode("utf-8"))
        for cid in sorted(self._live.keys()):
            h.update(self._live[cid].canonical_bytes())
        return h.hexdigest()

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Canonical sorted-ID exact-integer pooled forward pass (``k!``-invariant, ``Hot == Cold``)."""
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        acc_i64 = np.zeros((arr.shape[0], self.out_dim), dtype=np.int64)
        scale = float(self.quantum_scale)
        for cid in sorted(self._live.keys()):
            delta = self._live[cid].forward(arr)
            # Inward quantization into exact int64 accumulator for associative k! summation
            acc_i64 = acc_i64 + np.trunc(delta * scale).astype(np.int64)
        out = acc_i64.astype(np.float64) / scale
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
        _require(int(dim) >= 2, "dim must be >= 2.")
        _require(1 <= int(rank) < int(dim), "rank must satisfy 1 <= rank < dim.")
        _require(int(scale) >= 1, "scale must be >= 1.")
        _require(
            not isinstance(zcdp_budget, (bool, np.bool_))
            and math.isfinite(float(zcdp_budget))
            and float(zcdp_budget) > 0.0,
            "zcdp_budget must be finite and positive.",
        )
        self.dim = int(dim)
        self.rank = int(rank)
        self.scale = int(scale)
        self.zcdp_budget = float(zcdp_budget)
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

        # Verify tight inward sensitivity bound ||Q||_F^2 <= scale^2 * r in exact Python integers
        frob_sq = sum(val * val for row in q_int for val in row)
        cap_sq = int(self.scale) * int(self.scale) * int(self.rank)
        _require(frob_sq <= cap_sq, f"Inward sensitivity invariant breached: {frob_sq} > {cap_sq}.")
        return q_int

    def enroll_subspace(self, tenant_id: str, basis: np.ndarray) -> bool:
        if tenant_id in self._tombstones or tenant_id in self._tenant_q:
            return False
        q_int = self._encode_projector(basis)
        self._tenant_q[tenant_id] = q_int
        for i in range(self.dim):
            row_p = self._pool_int[i]
            row_q = q_int[i]
            for j in range(self.dim):
                row_p[j] += row_q[j]
        return True

    def excise_tenant(self, tenant_id: str) -> bool:
        self._tombstones.add(tenant_id)
        q_int = self._tenant_q.pop(tenant_id, None)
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
        return len(self._tenant_q)

    def ledger_sha256(self) -> str:
        """Canonical SHA-256 digest of the exact integer pooled projector sum (``DelSHA == 0``)."""
        min_i64 = -(1 << 63)
        max_i64 = (1 << 63) - 1
        fits_i64 = all(min_i64 <= v <= max_i64 for row in self._pool_int for v in row)
        if fits_i64:
            arr_i64 = np.array(self._pool_int, dtype="<i8")
            return sha256_bytes(arr_i64.tobytes())
        return sha256_bytes(
            b"JUBILEE_GRASSMANN_WIDE_V2\x00" + canonical_json_bytes({"dim": self.dim, "pool": self._pool_int})
        )

    def sensitivity_l2(self) -> float:
        """Exact L2/Frobenius sensitivity of one tenant deposit in integer ticks: ``scale * sqrt(r)``."""
        return float(self.scale) * math.sqrt(float(self.rank))

    def phase_law_holds(self, *, eigengap_per_tenant: float, sigma_ticks: float) -> bool:
        """Verify ``V7M10PrivateGrassmannPhaseLaw`` Davis-Kahan recovery inequality:
        ``N * scale * g > 4 * sigma * sqrt(dim)``.
        """
        g = float(eigengap_per_tenant)
        s = float(sigma_ticks)
        _require(math.isfinite(g) and math.isfinite(s) and s >= 0.0, "eigengap and sigma_ticks must be finite (sigma >= 0).")
        lhs = float(self.active_count) * float(self.scale) * g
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
        sigma_val = float(sigma_ticks)
        _require(math.isfinite(sigma_val) and sigma_val >= 0.0, "sigma_ticks must be finite and >= 0.")
        private = sigma_val > 0.0

        if not private and self.active_count == 0:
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
        reported_tenants = self.active_count
        if private:
            sigma_exact = Fraction.from_float(sigma_val)
            sigma_count = max(1.0, sigma_val / float(self.scale))
            sigma_count_exact = Fraction.from_float(sigma_count)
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
            self._private_release_counter += 1
            if rng_seed is None:
                rng = np.random.default_rng()
            else:
                if isinstance(rng_seed, (bool, np.bool_)) or not isinstance(rng_seed, int):
                    raise ValueError("rng_seed must be an int or None.")
                # Fold monotonic release counter into SeedSequence so repeated calls NEVER reuse noise!
                rng = np.random.default_rng(np.random.SeedSequence([int(rng_seed), self._private_release_counter]))
            # Symmetric upper-triangular discrete-Gaussian perturbation
            noise = np.zeros((self.dim, self.dim), dtype=np.float64)
            tri = np.triu_indices(self.dim)
            raw_z = np.rint(rng.normal(0.0, sigma_val, size=tri[0].shape[0]))
            noise[tri] = raw_z
            noise = noise + np.triu(noise, 1).T
            mat_scaled = mat_scaled + (noise / float(self.scale))
            # Perturb active tenant count under the charged zCDP count budget (zero un-noised count leak!)
            reported_tenants = max(0, int(round(float(self.active_count) + float(rng.normal(0.0, sigma_count)))))
            self._zcdp_spent_exact = next_spent_exact
            self.zcdp_spent = float(next_spent_exact)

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
            private_released=private,
            abstained=False,
            zcdp_rho_spent=self.zcdp_spent,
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
    tol = float(collinearity_tol)
    _require(math.isfinite(tol) and tol > 0.0, "collinearity_tol must be finite and positive.")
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
        nrm = m * unit_nrm
        _require(math.isfinite(unit_nrm) and unit_nrm > 0.0 and nrm > tol, f"Zero-norm column for skill {sid!r}.")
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
    total = 0.0
    for ell in range(n_layers):
        prod = 1.0
        for j in range(ell + 1, n_layers):
            k_j = max(1, int(layer_counts[j]))
            factor = float(layer_lipschitz[j]) * float(layer_scales[j]) * (
                1.0 + float(k_j - 1) * float(layer_coherences[j])
            )
            prod *= factor
        total += float(layer_local_errors[ell]) * prod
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
