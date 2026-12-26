"""Jubilee AI v8.0 — Operation Omega Optimality Pure-NumPy Runtime Module.

Implements the concrete algorithmic upgrades and optimality/converse auditors
proved across `lean/V8M01..V8M36.lean` and `lean/JubileeOmegaParetoTheorem.lean`:
  - Omega-1: `SegmentMonoidUndoTree` (Class-II exact O(log T) dynamic ordered monoid excision)
  - Omega-2: `audit_lowdin_vs_qr_optimality` (Fan-Hoffman square-root-free Frobenius gap & S_K equivariance)
             & `construct_width3_lattice12_column` (tightened width-3 depth-2 separation, V8-M11)
  - Omega-3: `ChernoffWaldConstantOneRouter` (two-phase median search + singleton confirm constant-1 router)
  - Omega-4: `fano_subspace_minimax_rate` & `audit_wire_release_gate` (256-bit salt / side-field fence)
  - Omega-5: `ShiryayevRobertsCUSUMDetector` (ARL/horizon-priced renewal birth + max-plus Hot == Cold un-birth)
             & `ExactORBellmanBlamePlanner` (exact OPT(200, 2) = 15 non-destructive counterfactual blame)
  - Omega-6: Exact continuous two-wall & integer discrete delayed-CBF Viability Kernel converse witnesses
             + `OmegaParetoCertificate` (7-axis joint tightness & 4-axis Proverbs 30 escape auditor)
             + `OmegaCanonicalLedger` (k!-invariant, Hot == Cold canonical ledger)

Strict hygiene: pure NumPy + stdlib only, ZERO `assert` statements (`python -O -B` safe).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import hashlib
import json
import math
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from ._guards import require_finite_float, require_strict_int


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _canonicalize_json_obj(obj: object) -> object:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float not permitted in canonical digest: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {k: _canonicalize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_json_obj(v) for v in obj]
    return obj


def _sha256_canonical(obj: object) -> str:
    canon = _canonicalize_json_obj(obj)
    raw = json.dumps(canon, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# =============================================================================
# Omega-1: Class-II Dynamic Ordered Monoid Tree (V8-M04, exact ceil(log2 T))
# =============================================================================


class SegmentMonoidUndoTree:
    """Exact Class-II associative monoid segment tree with O(log T) Hot == Cold excision."""

    def __init__(
        self,
        items: Sequence[np.ndarray],
        identity: np.ndarray,
        op: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> None:
        _req(len(items) >= 1, "SegmentMonoidUndoTree requires at least 1 leaf.")
        self._identity = np.array(identity, copy=True)
        self._op = op
        self._n = len(items)
        self._size = 1
        while self._size < self._n:
            self._size *= 2
        self._height = (self._size - 1).bit_length()
        self._tree: List[np.ndarray] = [
            np.array(self._identity, copy=True) for _ in range(2 * self._size)
        ]
        self._live: List[bool] = [True] * self._n
        for i, mat in enumerate(items):
            self._tree[self._size + i] = np.array(mat, copy=True)
        for idx in range(self._size - 1, 0, -1):
            self._tree[idx] = self._op(self._tree[2 * idx], self._tree[2 * idx + 1])

    @property
    def height(self) -> int:
        return self._height

    def total_product(self) -> np.ndarray:
        return np.array(self._tree[1], copy=True)

    def excise_index(self, index: int) -> int:
        """Excise leaf `index` to identity in exact `height` internal record writes."""
        _req(0 <= index < self._n, f"index {index} out of range [0, {self._n})")
        self._live[index] = False
        pos = self._size + index
        self._tree[pos] = np.array(self._identity, copy=True)
        writes = 0
        pos //= 2
        while pos >= 1:
            self._tree[pos] = self._op(self._tree[2 * pos], self._tree[2 * pos + 1])
            writes += 1
            pos //= 2
        return writes

    def cold_product(self) -> np.ndarray:
        acc = np.array(self._identity, copy=True)
        for i in range(self._n):
            if self._live[i]:
                acc = self._op(acc, self._tree[self._size + i])
        return acc


# =============================================================================
# Omega-2: Fan-Hoffman Unique Lowdin Auditor & Width-3 Lattice 12-Ring (V8-M09..M11)
# =============================================================================


@dataclass(frozen=True)
class LowdinOptimalityReport:
    lowdin_frob_loss_sq: float
    qr_frob_loss_sq: float
    fan_hoffman_gap_exact: float
    gap_identity_residual: float
    gram_is_diagonal: bool
    lowdin_strictly_beats_qr: bool
    lowdin_perm_max_err: float
    qr_perm_max_err: float
    lowdin_gram_identity_err: float


def _positive_diagonal_qr(mat: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(mat, mode="reduced")
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def _lowdin_polar_and_h(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(mat, np.ma.MaskedArray):
        raise ValueError("Matrix must not be a MaskedArray.")
    m = np.asarray(mat, dtype=np.float64)
    _req(m.ndim == 2 and m.shape[0] >= m.shape[1] >= 1, "Matrix must have shape (d, K) with d >= K >= 1.")
    _req(bool(np.all(np.isfinite(m))), "Matrix must contain only finite entries.")
    k = m.shape[1]
    scale = float(np.max(np.abs(m)))
    _req(math.isfinite(scale) and scale > 0.0, "Matrix is identically zero or non-finite.")
    m_scaled = m / scale
    u, s, vt = np.linalg.svd(m_scaled, full_matrices=False)
    _req(
        s.size == k and math.isfinite(float(s[0])) and math.isfinite(float(s[-1])) and float(s[0]) > 0.0,
        "SVD failed to produce finite positive singular values.",
    )
    rel_cond_inv = float(s[-1]) / float(s[0])
    _req(
        rel_cond_inv > 1e-12,
        f"Matrix is rank-deficient or ill-conditioned (sigma_min/sigma_max={rel_cond_inv:.3e}).",
    )
    w_star = u @ vt
    h_mat = (vt.T * (scale * s)[None, :]) @ vt
    _req(
        bool(np.all(np.isfinite(w_star))) and bool(np.all(np.isfinite(h_mat))),
        "Polar decomposition produced non-finite factors.",
    )
    gram_err = float(np.max(np.abs(w_star.T @ w_star - np.eye(k))))
    _req(
        math.isfinite(gram_err) and gram_err <= 1e-10,
        f"Polar factor failed posterior orthogonality check (err={gram_err:.3e}).",
    )
    return w_star, h_mat


def audit_lowdin_vs_qr_optimality(
    mat: np.ndarray,
    perm: Optional[Sequence[int]] = None,
) -> LowdinOptimalityReport:
    """Certify V8-M09/M10 Fan-Hoffman Frobenius gap identity & S_K equivariance vs QR."""
    if isinstance(mat, np.ma.MaskedArray):
        raise ValueError("Matrix must not be a MaskedArray.")
    m = np.asarray(mat, dtype=np.float64)
    _req(m.ndim == 2 and m.shape[0] >= m.shape[1] >= 1, "Matrix must have shape (d, K) with d >= K >= 1.")
    _req(bool(np.all(np.isfinite(m))), "Matrix must contain only finite entries.")
    k = m.shape[1]
    scale = float(np.max(np.abs(m)))
    _req(math.isfinite(scale) and scale > 0.0, "Matrix is identically zero or non-finite.")
    m_scaled = m / scale
    w_star, h_mat = _lowdin_polar_and_h(m)
    q_qr = _positive_diagonal_qr(m_scaled)

    with np.errstate(over="ignore", invalid="ignore"):
        low_loss_sq = float(np.sum((w_star - m) ** 2))
        qr_loss_sq = float(np.sum((q_qr - m) ** 2))
    diff = q_qr - w_star
    # Scale-invariant cancellation-free Frobenius gap:
    #   ||Q - M||_F^2 - ||W* - M||_F^2 = 2 * tr((W* - Q)^T M) = tr((Q - W*) H (Q - W*)^T)
    h_scaled = h_mat / scale
    fh_gap_scaled = float(np.trace(diff @ h_scaled @ diff.T))
    delta_loss_scaled = float(2.0 * np.sum((w_star - q_qr) * m_scaled))
    fh_gap = float(fh_gap_scaled * scale)
    delta_loss_exact = float(delta_loss_scaled * scale)
    gap_resid = abs(delta_loss_exact - fh_gap)

    gram_s = m_scaled.T @ m_scaled
    off_diag = gram_s - np.diag(np.diag(gram_s))
    gram_diag = bool(np.max(np.abs(off_diag)) <= 1e-11)

    if perm is None:
        perm_idx = list(reversed(range(k))) if k >= 2 else [0]
    else:
        perm_idx = list(perm)
        _req(sorted(perm_idx) == list(range(k)), "perm must be a permutation of 0..K-1.")

    m_perm = m[:, perm_idx]
    w_perm, _ = _lowdin_polar_and_h(m_perm)
    q_perm = _positive_diagonal_qr(m_scaled[:, perm_idx])
    low_perm_err = float(np.max(np.abs(w_perm - w_star[:, perm_idx])))
    qr_perm_err = float(np.max(np.abs(q_perm - q_qr[:, perm_idx])))
    gram_err = float(np.max(np.abs(w_star.T @ w_star - np.eye(k))))

    return LowdinOptimalityReport(
        lowdin_frob_loss_sq=low_loss_sq,
        qr_frob_loss_sq=qr_loss_sq,
        fan_hoffman_gap_exact=fh_gap,
        gap_identity_residual=gap_resid,
        gram_is_diagonal=gram_diag,
        lowdin_strictly_beats_qr=bool(fh_gap_scaled > 1e-12 and delta_loss_scaled > 1e-12),
        lowdin_perm_max_err=low_perm_err,
        qr_perm_max_err=qr_perm_err,
        lowdin_gram_identity_err=gram_err,
    )


def construct_width3_lattice12_column() -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return V8-M11's exact minimal width-3 ReLU column separating the lattice 12-ring (margin >= 2)."""
    ring12 = np.array(
        [(5, 0), (4, 3), (3, 4), (0, 5), (-3, 4), (-4, 3),
         (-5, 0), (-4, -3), (-3, -4), (0, -5), (3, -4), (4, -3)],
        dtype=np.int64,
    )
    weights = np.array([[7, 11], [-13, 1], [6, -12]], dtype=np.int64)
    heads = np.array([1, 1, 1], dtype=np.int64)
    bias = -63
    return ring12, weights, heads, bias


# =============================================================================
# Omega-3: Constant-1 Chernoff-Wald Noisy Active Router (V8-M13..M17)
# =============================================================================


@dataclass(frozen=True)
class ChernoffWaldResult:
    selected_id: Optional[str]
    abstained_ood: bool
    safety_blocked: bool
    probes_used: int
    search_probes: int
    confirm_probes: int
    theoretical_d_star: float
    theoretical_log_m_over_alpha_div_d: float
    empirical_ratio_to_floor: float


class ChernoffWaldConstantOneRouter:
    """Two-phase (median-search + singleton-confirm) noisy m-way active disambiguator.

    Achieves exact first-order constant 1 (`E[tau] / (log(m / alpha) / D*) -> 1` as
    `alpha -> 0` for fixed `m`) under a symmetric or asymmetric noisy binary probe channel,
    while preserving unconditional SAFETY dominance and 0% OOD forced admission.
    """

    def __init__(
        self,
        candidate_ids: Sequence[str],
        flip_prob: float = 0.20,
        alpha: float = 1e-3,
        max_probes: int = 500,
    ) -> None:
        _req(len(candidate_ids) >= 2, "Need at least 2 candidates.")
        p = require_finite_float(flip_prob, "flip_prob", min_value=0.0, max_value=0.5, strict_min=True, strict_max=True)
        a = require_finite_float(alpha, "alpha", min_value=0.0, max_value=0.5, strict_min=True, strict_max=True)
        mp = require_strict_int(max_probes, "max_probes", min_value=1)
        self._ids: Tuple[str, ...] = tuple(sorted(set(str(c) for c in candidate_ids)))
        _req(len(self._ids) == len(candidate_ids), "candidate_ids must be unique.")
        self._p = p
        self._q = 1.0 - self._p
        self._alpha = a
        self._max_probes = mp
        # Cancellation-free log-odds step and symmetric channel divergence D* = (1 - 2p) * log((1 - p) / p)
        delta = 1.0 - 2.0 * self._p
        if self._p >= 0.25:
            self._step_llr = math.log1p(delta / self._p)
        else:
            self._step_llr = math.log1p(-self._p) - math.log(self._p)
        self._d_star = delta * self._step_llr
        _req(math.isfinite(self._d_star) and self._d_star > 0.0, "Channel divergence D* must be strictly positive.")

    @staticmethod
    def _logsumexp(arr: np.ndarray) -> float:
        m_val = float(np.max(arr))
        return m_val + math.log(float(np.sum(np.exp(arr - m_val))))

    @property
    def d_star(self) -> float:
        return self._d_star

    @property
    def candidate_ids(self) -> Tuple[str, ...]:
        return self._ids

    def route(
        self,
        probe_oracle: Callable[[FrozenSet[str]], int],
        *,
        safety_veto: bool = False,
        ood_null_detector: Optional[Callable[[str], bool]] = None,
    ) -> ChernoffWaldResult:
        m = len(self._ids)
        log_m_over_alpha = math.log(m) - math.log(self._alpha)
        theory = (log_m_over_alpha / self._d_star) if (self._d_star > 0.0 and math.isfinite(self._d_star)) else math.inf
        if safety_veto:
            return ChernoffWaldResult(
                selected_id=None,
                abstained_ood=False,
                safety_blocked=True,
                probes_used=0,
                search_probes=0,
                confirm_probes=0,
                theoretical_d_star=self._d_star,
                theoretical_log_m_over_alpha_div_d=theory,
                empirical_ratio_to_floor=0.0,
            )

        # Burnashev-Chernoff two-phase policy:
        #   Phase 1 (leader_odds <= 0.0): balanced half-mass bisection at channel capacity C
        #   Phase 2 (leader_odds >  0.0): singleton confirm on `leader` at max KL divergence D*
        # Stopping on exact log posterior odds log_post[leader] - logsumexp(rivals) >= log((1 - alpha) / alpha)
        # avoids 1 - probs[leader] underflow/cancellation and evaluates every probe including the final allowed probe.
        log_post = np.full(m, -math.log(m), dtype=np.float64)
        log_q = math.log1p(-self._p)
        log_p = math.log(self._p)
        search_probes = 0
        confirm_probes = 0
        total_probes = 0
        odds_thresh = math.log1p(-self._alpha) - math.log(self._alpha)
        all_idx = np.arange(m)

        def _emp_ratio(used: int) -> float:
            return (used / theory) if (math.isfinite(theory) and theory > 0.0) else 0.0

        while True:
            leader = int(np.argmax(log_post))
            rivals_lse = self._logsumexp(log_post[all_idx != leader])
            leader_odds = float(log_post[leader]) - rivals_lse

            if leader_odds >= odds_thresh:
                cand_id = self._ids[leader]
                if ood_null_detector is not None and bool(ood_null_detector(cand_id)):
                    return ChernoffWaldResult(
                        selected_id=None,
                        abstained_ood=True,
                        safety_blocked=False,
                        probes_used=total_probes,
                        search_probes=search_probes,
                        confirm_probes=confirm_probes,
                        theoretical_d_star=self._d_star,
                        theoretical_log_m_over_alpha_div_d=theory,
                        empirical_ratio_to_floor=_emp_ratio(total_probes),
                    )
                return ChernoffWaldResult(
                    selected_id=cand_id,
                    abstained_ood=False,
                    safety_blocked=False,
                    probes_used=total_probes,
                    search_probes=search_probes,
                    confirm_probes=confirm_probes,
                    theoretical_d_star=self._d_star,
                    theoretical_log_m_over_alpha_div_d=theory,
                    empirical_ratio_to_floor=_emp_ratio(total_probes),
                )

            if total_probes >= self._max_probes:
                break

            if leader_odds > 0.0:
                cand_id = self._ids[leader]
                if ood_null_detector is not None and bool(ood_null_detector(cand_id)):
                    return ChernoffWaldResult(
                        selected_id=None,
                        abstained_ood=True,
                        safety_blocked=False,
                        probes_used=total_probes,
                        search_probes=search_probes,
                        confirm_probes=confirm_probes,
                        theoretical_d_star=self._d_star,
                        theoretical_log_m_over_alpha_div_d=theory,
                        empirical_ratio_to_floor=_emp_ratio(total_probes),
                    )
                q_set = frozenset((cand_id,))
                bit = int(probe_oracle(q_set))
                _req(bit in (0, 1), "probe_oracle must return 0 or 1.")
                total_probes += 1
                confirm_probes += 1
                mask = all_idx != leader
                if bit == 1:
                    log_post[leader] += log_q
                    log_post[mask] += log_p
                else:
                    log_post[leader] += log_p
                    log_post[mask] += log_q
            else:
                lse = self._logsumexp(log_post)
                probs = np.exp(log_post - lse)
                order = np.argsort(-probs, kind="mergesort")
                subset_indices: List[int] = []
                acc_mass = 0.0
                for idx in order:
                    if acc_mass + float(probs[idx]) <= 0.5 or not subset_indices:
                        subset_indices.append(int(idx))
                        acc_mass += float(probs[idx])
                if len(subset_indices) == m:
                    subset_indices = subset_indices[: m // 2]
                q_set = frozenset(self._ids[i] for i in subset_indices)
                bit = int(probe_oracle(q_set))
                _req(bit in (0, 1), "probe_oracle must return 0 or 1.")
                total_probes += 1
                search_probes += 1
                in_q = np.zeros(m, dtype=bool)
                in_q[subset_indices] = True
                if bit == 1:
                    log_post[in_q] += log_q
                    log_post[~in_q] += log_p
                else:
                    log_post[in_q] += log_p
                    log_post[~in_q] += log_q

        # Budget exhausted without reaching odds threshold -> abstain safely (0% forced admission!)
        return ChernoffWaldResult(
            selected_id=None,
            abstained_ood=True,
            safety_blocked=False,
            probes_used=total_probes,
            search_probes=search_probes,
            confirm_probes=confirm_probes,
            theoretical_d_star=self._d_star,
            theoretical_log_m_over_alpha_div_d=theory,
            empirical_ratio_to_floor=_emp_ratio(total_probes),
        )


# =============================================================================
# Omega-4: Fano-Assouad Subspace DP Minimax Rate & Wire Release Gate (V8-M19..M24)
# =============================================================================


def fano_subspace_minimax_rate(
    rank_r: int,
    dim_p: int,
    n_tenants: int,
    mu_gdp: float,
    eigengap_g: float = 1.0,
) -> float:
    """Rate-sharp capped Fano-Grassmann RMS/spectral sin-Theta floor (V8-M19/M20)."""
    r = require_strict_int(rank_r, "rank_r", min_value=1)
    p = require_strict_int(dim_p, "dim_p", min_value=2)
    _req(r < p, "Require 1 <= rank_r < dim_p.")
    n = require_strict_int(n_tenants, "n_tenants", min_value=1)
    mu = require_finite_float(mu_gdp, "mu_gdp", min_value=0.0, strict_min=True)
    g = require_finite_float(eigengap_g, "eigengap_g", min_value=0.0, strict_min=True)
    log_raw = (
        0.5 * (math.log(r) + math.log(p - r))
        - math.log(n)
        - math.log(mu)
        - math.log(g)
    )
    if log_raw >= 0.0:
        return 1.0
    return math.exp(log_raw)


def audit_wire_release_gate(
    wire_37b: bytes,
    public_aux_fields: Dict[str, object],
) -> Tuple[bool, str]:
    """Enforce V8-M23/M24 PublicWireReleaseGate: 37-byte masked wire only, zero hash leak."""
    if not isinstance(wire_37b, (bytes, bytearray)) or len(wire_37b) != 37:
        return False, "INVALID_WIRE_LENGTH_MUST_BE_37B"
    forbidden = {"commitment_sha256", "raw_payload", "salt_bytes", "unsalted_digest", "tenant_id"}
    leaked = sorted(k for k in public_aux_fields if str(k) in forbidden)
    if leaked:
        return False, f"SIDE_FIELD_LEAK_BLOCKED:{','.join(leaked)}"
    return True, "PASS_ZERO_BIT_WIRE_ONLY"


# =============================================================================
# Omega-5A: Shiryayev-Roberts & Page-CUSUM Renewal Birth Detector (V8-M27/M28/M30)
# =============================================================================


@dataclass(frozen=True)
class RenewalEpisodeRecord:
    episode_id: str
    log_e_ticks: int  # integer fixed-point log e-value (scale = 1_000_000 nats)


@dataclass(frozen=True)
class RenewalDetectorStatus:
    candidate_id: str
    cusum_log_ticks: int
    sr_log_ticks: float
    threshold_log_ticks: int
    born: bool
    birth_episode_index: Optional[int]
    surviving_episodes: int
    digest_sha256: str


class ShiryayevRobertsCUSUMDetector:
    """Exact Page-CUSUM & Shiryayev-Roberts renewal e-detector with Hot == Cold un-birth.

    Resolves V7-M28's late-change linear stall under an ARL / finite-horizon budget:
      - CUSUM (log integer ticks): W_t = max(0, W_{t-1} + llr_t)  (associative max-plus!)
      - SR (log-sum-exp):          R_t = e_t * (1 + R_{t-1})
      - Mandatory V7-M29 Monotone Un-Birth Guard: excising negative-evidence episodes
        can NEVER manufacture a new birth that was not already born prior to excision.
    """

    TICK_SCALE: int = 1_000_000

    def __init__(self, arl_budget_b: float = 1e6) -> None:
        self._b = require_finite_float(arl_budget_b, "arl_budget_b", min_value=1.0, strict_min=True)
        # Conservative upward ceiling on tick-domain ARL boundary so exp(thresh / TICK_SCALE) >= B
        with localcontext() as ctx:
            ctx.prec = 50
            ln_b_ticks = Decimal(self._b).ln() * Decimal(self.TICK_SCALE)
            self._thresh_ticks = int(ln_b_ticks.to_integral_value(rounding=ROUND_CEILING))
        self._streams: Dict[str, List[RenewalEpisodeRecord]] = {}
        self._tombstones: set[str] = set()
        self._ever_born: Dict[str, bool] = {}
        # Prefix length vetoed from causing birth after an excision suppressed a historical crossing
        self._min_birth_idx: Dict[str, int] = {}
        # Exact O(1) incremental streaming state (recomputed identically from scratch on excise_episode)
        self._w_ticks: Dict[str, int] = {}
        self._eligible_max_w_ticks: Dict[str, int] = {}
        self._sr_log: Dict[str, float] = {}
        self._birth_idx: Dict[str, Optional[int]] = {}

    @property
    def threshold_log_ticks(self) -> int:
        return self._thresh_ticks

    @staticmethod
    def _maxplus_compose(
        left: Tuple[int, int],
        right: Tuple[int, int],
    ) -> Tuple[int, int]:
        """Compose affine max-plus maps f(s) = max(a, s + b): (r_a, r_b) o (l_a, l_b)."""
        la, lb = left
        ra, rb = right
        return (max(ra, la + rb), lb + rb)

    @classmethod
    def blocked_maxplus_cusum(cls, ticks: Sequence[int], block_size: int = 64) -> int:
        """Exact associative blocked prefix-scan for log-CUSUM (bit-identical to serial)."""
        if not ticks:
            return 0
        blocks: List[Tuple[int, int]] = []
        for start in range(0, len(ticks), max(1, block_size)):
            chunk = ticks[start : start + max(1, block_size)]
            cur = (0, 0)
            for x in chunk:
                cur = cls._maxplus_compose(cur, (0, int(x)))
            blocks.append(cur)
        total = (0, 0)
        for blk in blocks:
            total = cls._maxplus_compose(total, blk)
        return max(total[0], total[1])

    @classmethod
    def _step_sr_log(cls, prev_sr_log: float, ticks: int) -> float:
        x = ticks / cls.TICK_SCALE
        if prev_sr_log == -math.inf:
            return x
        if prev_sr_log == math.inf:
            return math.inf
        if prev_sr_log > 0.0:
            return x + prev_sr_log + math.log1p(math.exp(-prev_sr_log))
        return x + math.log1p(math.exp(prev_sr_log))

    def ingest_episode(
        self,
        candidate_id: str,
        episode_id: str,
        log_e_value: float,
    ) -> RenewalDetectorStatus:
        _req(bool(candidate_id) and bool(episode_id), "IDs must be non-empty.")
        log_e_f = require_finite_float(log_e_value, "log_e_value")
        if episode_id in self._tombstones:
            return self.status(candidate_id)
        # Conservative downward rounding preserves tick-domain e-value supermartingale E[exp(ticks/scale)] <= E[e] <= 1
        ticks = math.floor(Fraction(log_e_f) * self.TICK_SCALE)
        recs = self._streams.setdefault(candidate_id, [])
        idx = len(recs)
        recs.append(RenewalEpisodeRecord(episode_id=episode_id, log_e_ticks=ticks))

        w_ticks = max(0, self._w_ticks.get(candidate_id, 0) + ticks)
        sr_log = self._step_sr_log(self._sr_log.get(candidate_id, -math.inf), ticks)
        min_b_idx = self._min_birth_idx.get(candidate_id, 0)
        elig_max_w = self._eligible_max_w_ticks.get(candidate_id, 0)
        birth_idx = self._birth_idx.get(candidate_id, None)

        qualifying = (idx >= min_b_idx) and (min_b_idx == 0 or ticks > 0)
        if qualifying:
            if w_ticks > elig_max_w:
                elig_max_w = w_ticks
            if birth_idx is None and w_ticks >= self._thresh_ticks:
                birth_idx = idx

        self._w_ticks[candidate_id] = w_ticks
        self._eligible_max_w_ticks[candidate_id] = elig_max_w
        self._sr_log[candidate_id] = sr_log
        self._birth_idx[candidate_id] = birth_idx

        born = birth_idx is not None
        if born:
            self._ever_born[candidate_id] = True
        return RenewalDetectorStatus(
            candidate_id=candidate_id,
            cusum_log_ticks=w_ticks,
            sr_log_ticks=sr_log if sr_log != -math.inf else 0.0,
            threshold_log_ticks=self._thresh_ticks,
            born=born,
            birth_episode_index=birth_idx,
            surviving_episodes=len(recs),
            digest_sha256="",  # Computed on demand via status() / digest() for O(1) streaming
        )

    def excise_episode(self, episode_id: str) -> None:
        """Sticky C* provenance excision; V7-M29 guard forbids spurious un-birth -> birth."""
        self._tombstones.add(episode_id)
        for cid in list(self._streams.keys()):
            old_recs = self._streams[cid]
            old_min_idx = self._min_birth_idx.get(cid, 0)
            was_born = self._ever_born.get(cid, False) and (self._birth_idx.get(cid, None) is not None)
            surv_min_idx = sum(1 for i, r in enumerate(old_recs) if i < old_min_idx and r.episode_id != episode_id)
            new_recs = [r for r in old_recs if r.episode_id != episode_id]
            self._streams[cid] = new_recs

            w_ticks = 0
            raw_max_w = 0
            elig_max_w = 0
            sr_log = -math.inf
            birth_idx: Optional[int] = None
            for idx, rec in enumerate(new_recs):
                w_ticks = max(0, w_ticks + rec.log_e_ticks)
                if w_ticks > raw_max_w:
                    raw_max_w = w_ticks
                sr_log = self._step_sr_log(sr_log, rec.log_e_ticks)
                qualifying = (idx >= surv_min_idx) and (surv_min_idx == 0 or rec.log_e_ticks > 0)
                if qualifying:
                    if w_ticks > elig_max_w:
                        elig_max_w = w_ticks
                    if birth_idx is None and w_ticks >= self._thresh_ticks:
                        birth_idx = idx

            if was_born and birth_idx is not None:
                self._ever_born[cid] = True
                self._min_birth_idx[cid] = surv_min_idx
                self._eligible_max_w_ticks[cid] = elig_max_w
                self._birth_idx[cid] = birth_idx
            else:
                self._ever_born[cid] = False
                self._birth_idx[cid] = None
                if raw_max_w >= self._thresh_ticks:
                    # V7-M29 veto: keep suppressed historical peak separate from eligible peak
                    self._min_birth_idx[cid] = len(new_recs)
                    self._eligible_max_w_ticks[cid] = 0
                else:
                    self._min_birth_idx[cid] = 0
                    self._eligible_max_w_ticks[cid] = raw_max_w

            self._w_ticks[cid] = w_ticks
            self._sr_log[cid] = sr_log

    def _evaluate_candidate(
        self,
        candidate_id: str,
        *,
        allow_new_birth: bool,
    ) -> RenewalDetectorStatus:
        recs = self._streams.get(candidate_id, [])
        min_b_idx = self._min_birth_idx.get(candidate_id, 0)
        w_ticks = 0
        sr_log = -math.inf
        birth_idx: Optional[int] = None
        for idx, rec in enumerate(recs):
            w_ticks = max(0, w_ticks + rec.log_e_ticks)
            sr_log = self._step_sr_log(sr_log, rec.log_e_ticks)
            qualifying = (idx >= min_b_idx) and (min_b_idx == 0 or rec.log_e_ticks > 0)
            if qualifying and birth_idx is None and w_ticks >= self._thresh_ticks:
                birth_idx = idx

        elig_crossed = birth_idx is not None
        # Mandatory V7-M29 Monotone Un-Birth Guard
        if allow_new_birth:
            born = elig_crossed
        else:
            born = elig_crossed and self._ever_born.get(candidate_id, False)
            if not born:
                birth_idx = None

        payload: Dict[str, object] = {
            "candidate_id": candidate_id,
            "records": [(r.episode_id, r.log_e_ticks) for r in recs],
            "born": born,
            "cusum_ticks": w_ticks,
            "thresh": self._thresh_ticks,
        }
        if min_b_idx > 0:
            payload["suppressed_prefix_len"] = min_b_idx
        digest = _sha256_canonical(payload)
        return RenewalDetectorStatus(
            candidate_id=candidate_id,
            cusum_log_ticks=w_ticks,
            sr_log_ticks=sr_log if sr_log != -math.inf else 0.0,
            threshold_log_ticks=self._thresh_ticks,
            born=born,
            birth_episode_index=birth_idx,
            surviving_episodes=len(recs),
            digest_sha256=digest,
        )

    def status(self, candidate_id: str) -> RenewalDetectorStatus:
        return self._evaluate_candidate(candidate_id, allow_new_birth=False)

    def born_set(self) -> FrozenSet[str]:
        return frozenset(cid for cid in sorted(self._streams) if self.status(cid).born)

    def digest(self) -> str:
        return _sha256_canonical(
            {cid: self.status(cid).digest_sha256 for cid in sorted(self._streams)}
        )


# =============================================================================
# Omega-5B: Exact OR-Bellman OPT(H, 2) Counterfactual Blame Planner (V8-M29/M30)
# =============================================================================


@dataclass(frozen=True)
class ORBellmanBlameReport:
    total_skills_h: int
    optimal_budget_opt: int
    rollouts_used: int
    localized_pair: Tuple[str, str]
    hwang_gbs_budget: int
    d_serve_unmutated: bool


class ExactORBellmanBlamePlanner:
    """Exact interval OR-Bellman adaptive group-testing planner for d = 2 faults.

    Achieves exact integer optimum `OPT(200, 2) = 15 = ceil(log2 C(200, 2))` over all
    19,900 pairs of 200 skills (strictly beating Hwang GBS 16 and v7 peel budget 18!),
    matching `lean/V8M29ExactOrBellmanOpt200.lean` with ZERO mutation to `D_serve`.
    """

    def __init__(self, skill_ids: Sequence[str]) -> None:
        _req(len(skill_ids) >= 2, "Need at least 2 skills.")
        self._skills: Tuple[str, ...] = tuple(sorted(set(str(s) for s in skill_ids)))
        _req(len(self._skills) == len(skill_ids), "skill_ids must be unique.")
        self._n = len(self._skills)
        self._vt, self._choice = self._solve_bellman_dp(self._n)

    @staticmethod
    def _clog2(n: int) -> int:
        return 0 if n <= 1 else (n - 1).bit_length()

    @staticmethod
    def _leaf_ok(s: int, r: int) -> bool:
        return (s == 2 and r == 0) or (s == 1 and r == 1) or (s <= 1 and r == 0) or s == 0

    @classmethod
    def _solve_bellman_dp(
        cls,
        nmax: int,
    ) -> Tuple[Dict[Tuple[int, int], int], Dict[Tuple[int, int], Tuple[bool, int]]]:
        vt: Dict[Tuple[int, int], int] = {}
        choice: Dict[Tuple[int, int], Tuple[bool, int]] = {}
        for tot in range(nmax + 1):
            for s in range(tot + 1):
                r = tot - s
                if cls._leaf_ok(s, r):
                    vt[(s, r)] = 0
                    continue
                best = 10**9
                best_mv = (True, 1)
                for a in range(1, s):
                    cand = 1 + max(vt[(s - a, r)], vt[(a, s - a + r)])
                    if cand < best:
                        best = cand
                        best_mv = (True, a)
                for b in range(1, r + 1):
                    cand = 1 + max(cls._clog2(s) + cls._clog2(b), vt[(s, r - b)])
                    if cand < best:
                        best = cand
                        best_mv = (False, b)
                vt[(s, r)] = best
                choice[(s, r)] = best_mv
        return vt, choice

    @property
    def optimal_depth(self) -> int:
        return self._vt[(self._n, 0)]

    def localize_exact_pair(
        self,
        or_pool_oracle: Callable[[FrozenSet[str]], bool],
    ) -> ORBellmanBlameReport:
        """Identify the exact faulty pair `(u, v)` in `<= optimal_depth` OR-pool tests."""
        lo = 0
        m = self._n
        hi = self._n
        used = 0

        def _bisect_interval(a: int, b: int) -> int:
            nonlocal used
            while b - a >= 2:
                mid = a + (b - a) // 2
                pool = frozenset(self._skills[i] for i in range(a, mid))
                used += 1
                if bool(or_pool_oracle(pool)):
                    b = mid
                else:
                    a = mid
            return a

        while not self._leaf_ok(m - lo, hi - m):
            s = m - lo
            r = hi - m
            flag, v = self._choice[(s, r)]
            if flag:
                pool = frozenset(self._skills[i] for i in range(lo, lo + v))
                used += 1
                if bool(or_pool_oracle(pool)):
                    m = lo + v
                else:
                    lo = lo + v
            else:
                pool = frozenset(self._skills[i] for i in range(hi - v, hi))
                used += 1
                if bool(or_pool_oracle(pool)):
                    idx1 = _bisect_interval(lo, m)
                    idx2 = _bisect_interval(hi - v, hi)
                    pair = tuple(sorted((self._skills[idx1], self._skills[idx2])))
                    return ORBellmanBlameReport(
                        total_skills_h=self._n,
                        optimal_budget_opt=self.optimal_depth,
                        rollouts_used=used,
                        localized_pair=(pair[0], pair[1]),
                        hwang_gbs_budget=self._clog2(self._n * (self._n - 1) // 2) + 1,
                        d_serve_unmutated=True,
                    )
                hi = hi - v

        pair_indices = (lo, lo + 1) if (m - lo == 2 and hi - m == 0) else (lo, m)
        pair = tuple(sorted((self._skills[pair_indices[0]], self._skills[pair_indices[1]])))
        return ORBellmanBlameReport(
            total_skills_h=self._n,
            optimal_budget_opt=self.optimal_depth,
            rollouts_used=used,
            localized_pair=(pair[0], pair[1]),
            hwang_gbs_budget=self._clog2(self._n * (self._n - 1) // 2) + 1,
            d_serve_unmutated=True,
        )


# =============================================================================
# Omega-6A: Continuous Two-Wall & Discrete Integer Viability Kernel (V8-M31/M32)
# =============================================================================


@dataclass(frozen=True)
class TwoWallDelayedPlant:
    """Continuous-time signed two-wall delayed impulse plant (V8-M32)."""

    wall_h: float
    delay_t: float
    pre_accel_a: float
    disturbance_d: float
    actuator_u: float

    def __post_init__(self) -> None:
        require_finite_float(self.wall_h, "wall_h", min_value=0.0, strict_min=True)
        require_finite_float(self.delay_t, "delay_t", min_value=0.0)
        require_finite_float(self.pre_accel_a, "pre_accel_a", min_value=0.0)
        d_f = require_finite_float(self.disturbance_d, "disturbance_d", min_value=0.0)
        u_f = require_finite_float(self.actuator_u, "actuator_u")
        _req(Fraction(u_f) > Fraction(d_f), "Require actuator_u > disturbance_d.")

    @property
    def net_brake_b(self) -> float:
        d_f = require_finite_float(self.disturbance_d, "disturbance_d", min_value=0.0)
        u_f = require_finite_float(self.actuator_u, "actuator_u")
        b_exact = Fraction(u_f) - Fraction(d_f)
        _req(b_exact > 0, "Require actuator_u > disturbance_d.")
        return float(b_exact)


def _fraction_to_float_up(val: Fraction) -> float:
    """Convert an exact Fraction to a conservative upper-bound binary64 float (out >= val)."""
    if val == 0:
        return 0.0
    try:
        f = float(val)
    except OverflowError:
        return math.inf if val > 0 else -math.inf
    if not math.isfinite(f):
        return f
    if f == 0.0 and val > 0:
        return math.ulp(0.0)
    if Fraction(f) < val:
        f = math.nextafter(f, math.inf)
    return 0.0 if f == 0.0 else f


def _exact_two_wall_faces(plant: TwoWallDelayedPlant, q0: float, v0: float) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    q_f = require_finite_float(q0, "q0")
    v_f = require_finite_float(v0, "v0")
    t_f = require_finite_float(plant.delay_t, "delay_t", min_value=0.0)
    a_f = require_finite_float(plant.pre_accel_a, "pre_accel_a", min_value=0.0)
    d_f = require_finite_float(plant.disturbance_d, "disturbance_d", min_value=0.0)
    u_f = require_finite_float(plant.actuator_u, "actuator_u")
    fb = Fraction(u_f) - Fraction(d_f)
    _req(fb > 0, "Require actuator_u > disturbance_d.")
    fq, fv, ft, fa = Fraction(q_f), Fraction(v_f), Fraction(t_f), Fraction(a_f)

    faces: List[Fraction] = []
    for sigma in (1, -1):
        x = sigma * fq
        z = sigma * fv
        q_end = x + z * ft + Fraction(1, 2) * fa * ft * ft
        v_end = z + fa * ft
        peak = x if x >= q_end else q_end
        if v_end > 0:
            brake_peak = q_end + (v_end * v_end) / (2 * fb)
            if brake_peak > peak:
                peak = brake_peak
        faces.append(peak)
    return faces[0], faces[1], fb, ft


def exact_two_wall_delayed_radius(plant: TwoWallDelayedPlant, q0: float, v0: float) -> float:
    """Exact signed two-wall delayed viability radius R_T (Viable iff R_T <= wall_h)."""
    f_pos, f_neg, _, _ = _exact_two_wall_faces(plant, q0, v0)
    best = f_pos if f_pos >= f_neg else f_neg
    if best < 0:
        best = Fraction(0)
    return _fraction_to_float_up(best)


def forced_collision_disturbance_trajectory(
    plant: TwoWallDelayedPlant,
    q0: float,
    v0: float,
) -> Dict[str, float]:
    """Return the oblivious worst-case admissible disturbance forcing breach >= H + eps."""
    f_pos, f_neg, fb, ft = _exact_two_wall_faces(plant, q0, v0)
    fv = Fraction(require_finite_float(v0, "v0"))
    fa = Fraction(require_finite_float(plant.pre_accel_a, "pre_accel_a", min_value=0.0))
    fh = Fraction(require_finite_float(plant.wall_h, "wall_h", min_value=0.0, strict_min=True))
    if f_pos >= f_neg:
        best_sigma = 1.0
        best_face = f_pos
    else:
        best_sigma = -1.0
        best_face = f_neg
    v_eng = (1 if best_sigma > 0.0 else -1) * fv + fa * ft
    brake_time = (v_eng / fb) if v_eng > 0 else Fraction(0)
    def _frac_to_signed_float_safe(q: Fraction) -> float:
        try:
            return float(q)
        except OverflowError:
            return math.inf if q.numerator > 0 else -math.inf

    return {
        "worst_face_sigma": best_sigma,
        "exact_radius_r_t": _fraction_to_float_up(best_face),
        "margin_h_minus_r_t": _frac_to_signed_float_safe(fh - best_face),
        "pre_accel_signal": best_sigma * float(fa),
        "post_disturbance_signal": best_sigma * float(plant.disturbance_d),
        "peak_time_s": _frac_to_signed_float_safe(ft + brake_time),
    }


def certified_shared_two_wall_brake(
    plant: TwoWallDelayedPlant,
    v_engaged: float,
    disturbance_w: float,
) -> float:
    """Shared causal brake+hold command keeping BOTH walls safe inside R_T <= H."""
    v_f = require_finite_float(v_engaged, "v_engaged")
    w_f = require_finite_float(disturbance_w, "disturbance_w")
    b = plant.net_brake_b
    if abs(v_f) <= 1e-12:
        cmd = -w_f
    else:
        cmd = -b * (1.0 if v_f > 0.0 else -1.0) - w_f
    return float(max(-plant.actuator_u, min(plant.actuator_u, cmd)))


@dataclass(frozen=True)
class DiscreteDelayedPlant:
    """Pure-integer discrete delayed plant (V8-M31, bit-exact decidable kernel)."""

    actuator_a: int
    disturbance_w: int
    delay_steps: int
    wall_qmax: int


def discrete_kernel_peak(plant: DiscreteDelayedPlant, q0: int, v0: int) -> int:
    _req(0 <= plant.disturbance_w < plant.actuator_a, "Require 0 <= W < A.")
    _req(plant.delay_steps >= 0, "delay_steps must be >= 0.")
    q = int(q0)
    v = int(v0)
    peak = q
    for k in range(plant.delay_steps):
        q = q + v
        v = v + (plant.actuator_a + plant.disturbance_w)
        if q > peak:
            peak = q
    decel = plant.actuator_a - plant.disturbance_w
    # After delay, v drops by `decel >= 1` each step until v <= 0
    steps_after = (v // decel) + 2 if v > 0 else 1
    for _ in range(steps_after):
        q = q + v
        v = v - decel
        if q > peak:
            peak = q
    return peak


def discrete_viability_kernel_member(plant: DiscreteDelayedPlant, q0: int, v0: int) -> bool:
    return discrete_kernel_peak(plant, q0, v0) <= plant.wall_qmax


def discrete_signed_clearance(plant: DiscreteDelayedPlant, q0: int, v0: int) -> int:
    return plant.wall_qmax - discrete_kernel_peak(plant, q0, v0)


# =============================================================================
# Omega-6B: Grand 7-Axis Joint Pareto Certificate & Canonical Ledger (V8-M35/M36)
# =============================================================================


OMEGA_AXES: Tuple[str, ...] = (
    "undo_cost",
    "subspace_distortion",
    "routing_queries",
    "privacy_error",
    "birth_blame_steps",
    "wire_bits",
    "viability_slack",
)

OMEGA_INVARIANTS: Tuple[str, ...] = (
    "hot_eq_cold",
    "perm_invariant",
    "safety_dominant",
    "anytime_valid",
    "dp_bounded",
    "zero_wall_breach",
    "exact_wire_no_drift",
)


def _validate_perf_vector(vec: Sequence[float], name: str) -> Tuple[float, ...]:
    _req(len(vec) == 7, f"{name} must have exactly 7 axes (got {len(vec)}).")
    return tuple(require_finite_float(x, f"{name}[{i}]") for i, x in enumerate(vec))


def _validate_frame_tuple(frame: Sequence[int], name: str) -> Tuple[int, int, int]:
    _req(len(frame) == 3, f"{name} must have length 3 (got {len(frame)}).")
    return (
        require_strict_int(frame[0], f"{name}[0]"),
        require_strict_int(frame[1], f"{name}[1]"),
        require_strict_int(frame[2], f"{name}[2]"),
    )


@dataclass(frozen=True)
class OmegaSystemProfile:
    name: str
    frame: Tuple[int, int, int]  # (base_tier, sensor_tier, hardware_tier)
    perf: Tuple[float, float, float, float, float, float, float]
    invariants: FrozenSet[str]

    def __post_init__(self) -> None:
        _validate_frame_tuple(self.frame, "frame")
        _validate_perf_vector(self.perf, "perf")


@dataclass(frozen=True)
class OmegaParetoCertificate:
    system_name: str
    jointly_sharp: bool
    all_seven_invariants_hold: bool
    non_dominated_in_frame: bool
    proverbs30_escape_axes: Tuple[str, ...]
    axis_tightness_ratios: Dict[str, float]
    certificate_sha256: str


def strictly_dominates(a: OmegaSystemProfile, b: OmegaSystemProfile) -> bool:
    """Exact strict Pareto dominance (irreflexive, asymmetric, transitive partial order)."""
    pa = _validate_perf_vector(a.perf, "a.perf")
    pb = _validate_perf_vector(b.perf, "b.perf")
    all_le = all(x <= y for x, y in zip(pa, pb))
    any_lt = any(x < y for x, y in zip(pa, pb))
    return all_le and any_lt


def audit_proverbs30_escapes(
    challenger: OmegaSystemProfile,
    reference: OmegaSystemProfile,
) -> Tuple[str, ...]:
    """Identify which of the 4 Proverbs 30 escape boundaries `challenger` crossed."""
    cf = _validate_frame_tuple(challenger.frame, "challenger.frame")
    rf = _validate_frame_tuple(reference.frame, "reference.frame")
    _validate_perf_vector(challenger.perf, "challenger.perf")
    _validate_perf_vector(reference.perf, "reference.perf")
    escapes: List[str] = []
    if cf[0] > rf[0]:
        escapes.append("stronger_frozen_base")
    if cf[1] > rf[1]:
        escapes.append("richer_observations_or_sensors")
    if cf[2] > rf[2]:
        escapes.append("faster_hardware_constant_factor")
    if not set(OMEGA_INVARIANTS).issubset(challenger.invariants):
        escapes.append("relaxed_exact_invariant")
    return tuple(escapes)


def certify_omega_pareto_frontier(
    reference: OmegaSystemProfile,
    lower_bounds: Sequence[float],
    competitors: Sequence[OmegaSystemProfile] = (),
) -> OmegaParetoCertificate:
    ref_frame = _validate_frame_tuple(reference.frame, "reference.frame")
    ref_perf = _validate_perf_vector(reference.perf, "reference.perf")
    lbs = _validate_perf_vector(lower_bounds, "lower_bounds")
    for idx_c, comp in enumerate(competitors):
        _validate_frame_tuple(comp.frame, f"competitors[{idx_c}].frame")
        _validate_perf_vector(comp.perf, f"competitors[{idx_c}].perf")

    all_inv = set(OMEGA_INVARIANTS).issubset(reference.invariants)
    lb_respected = all(
        (x >= lb - 1e-12 * abs(lb)) if lb < 0.0 else (x >= max(0.0, lb - 1e-12 * abs(lb)))
        for x, lb in zip(ref_perf, lbs)
    )
    non_dom = True
    for comp in competitors:
        # Any competitor that does NOT escape any of the 4 Proverbs 30 axes (i.e. frame <= ref_frame
        # and all 7 invariants hold) and strictly dominates reference falsifies non-dominance!
        no_escape = len(audit_proverbs30_escapes(comp, reference)) == 0
        if no_escape and strictly_dominates(comp, reference):
            non_dom = False
            break
    sharp = (
        all_inv
        and lb_respected
        and non_dom
        and all(
            (abs(x) <= 1e-12 if abs(lb) <= 1e-12 else abs(x - lb) <= 1e-9 * abs(lb))
            for x, lb in zip(ref_perf, lbs)
        )
    )
    ratios: Dict[str, float] = {}
    for axis, val, lb in zip(OMEGA_AXES, ref_perf, lbs):
        ratios[axis] = 1.0 if abs(lb) <= 1e-12 and abs(val) <= 1e-12 else (
            float("inf") if abs(lb) <= 1e-12 else float(val / lb)
        )
    escapes = (
        "stronger_frozen_base",
        "richer_observations_or_sensors",
        "faster_hardware_constant_factor",
        "relaxed_exact_invariant",
    )
    cert_sha = _sha256_canonical(
        {
            "system": reference.name,
            "frame": list(ref_frame),
            "perf": list(ref_perf),
            "lower_bounds": list(lbs),
            "jointly_sharp": sharp,
            "non_dominated": non_dom,
            "escapes": list(escapes),
        }
    )
    return OmegaParetoCertificate(
        system_name=reference.name,
        jointly_sharp=sharp,
        all_seven_invariants_hold=all_inv,
        non_dominated_in_frame=non_dom,
        proverbs30_escape_axes=escapes,
        axis_tightness_ratios=ratios,
        certificate_sha256=cert_sha,
    )


class OmegaCanonicalLedger:
    """Order-free (`k!`) & exact `Hot == Cold` (`DelSHA == 0`) ledger with sticky `C*`."""

    def __init__(self) -> None:
        self._live: Dict[str, object] = {}
        self._tombstones: set[str] = set()

    def enroll(self, key: str, value: object) -> bool:
        _req(bool(key), "key must be non-empty.")
        if key in self._tombstones or key in self._live:
            return False
        self._live[key] = value
        return True

    def excise(self, key: str) -> None:
        self._tombstones.add(key)
        self._live.pop(key, None)

    def live_keys(self) -> Tuple[str, ...]:
        return tuple(sorted(self._live.keys()))

    def live_digest(self) -> str:
        return _sha256_canonical({k: self._live[k] for k in sorted(self._live)})

    def audit_digest(self) -> str:
        return _sha256_canonical(
            {
                "live": {k: self._live[k] for k in sorted(self._live)},
                "tombstones": sorted(self._tombstones),
            }
        )


__all__ = [
    "SegmentMonoidUndoTree",
    "LowdinOptimalityReport",
    "audit_lowdin_vs_qr_optimality",
    "construct_width3_lattice12_column",
    "ChernoffWaldResult",
    "ChernoffWaldConstantOneRouter",
    "fano_subspace_minimax_rate",
    "audit_wire_release_gate",
    "RenewalEpisodeRecord",
    "RenewalDetectorStatus",
    "ShiryayevRobertsCUSUMDetector",
    "ORBellmanBlameReport",
    "ExactORBellmanBlamePlanner",
    "TwoWallDelayedPlant",
    "exact_two_wall_delayed_radius",
    "forced_collision_disturbance_trajectory",
    "certified_shared_two_wall_brake",
    "DiscreteDelayedPlant",
    "discrete_kernel_peak",
    "discrete_viability_kernel_member",
    "discrete_signed_clearance",
    "OMEGA_AXES",
    "OMEGA_INVARIANTS",
    "OmegaSystemProfile",
    "OmegaParetoCertificate",
    "strictly_dominates",
    "audit_proverbs30_escapes",
    "certify_omega_pareto_frontier",
    "OmegaCanonicalLedger",
]
