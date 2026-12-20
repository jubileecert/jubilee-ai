"""Jubilee AI v6.0 — Wall 1: Autonomous Deep Representation Evolution (`V6-M01`–`V6-M06`).

Pure-NumPy, zero-assert (`python -O -B` safe) runtime corresponding to:
  - `lean/V6M01ConjugateIntertwiner.lean` (weighted-RMSNorm intertwiner `A = Gamma R Gamma^-1`)
  - `lean/V6M02ConjRobeRounding.lean` (finite-precision RNE tree-dot & conjugate-robe envelope)
  - `lean/V6M03StatelessQuorumOdometer.lean` (iff `Hot == Cold` stateless quorum + RDP odometer)
  - `lean/V6M04PublicGraduationNoninterference.lean` (private-wake vs public-quorum separation)
  - `lean/V6M05DeepGateCertificate.lean` (replay-free Lipschitz gate-closure certificate)
  - `lean/V6M06SparseDeepReplayGate.lean` (pinned sparse deep replay + zero-BWT gate)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _require_finite_1d(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    _require(a.ndim == 1 and a.size > 0, f"{name} must be a non-empty 1D array.")
    _require(bool(np.all(np.isfinite(a))), f"{name} must contain only finite values.")
    return a


def weighted_rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute overflow-safe Transformer weighted RMSNorm: `gamma * x / sqrt(mean(x^2) + eps)`."""
    xv = np.asarray(x, dtype=np.float64)
    gv = _require_finite_1d(gamma, "gamma")
    _require(xv.ndim >= 1 and xv.shape[-1] == gv.shape[0], "Last dimension of x must match gamma length.")
    _require(bool(np.all(np.isfinite(xv))), "x must contain only finite values.")
    _require(math.isfinite(eps) and eps > 0.0, "eps must be finite and strictly positive.")
    sqrt_eps = math.sqrt(float(eps))
    m_x = np.max(np.abs(xv), axis=-1, keepdims=True)
    scale = np.maximum(m_x, sqrt_eps)
    xs = xv / scale
    s_eps = sqrt_eps / scale
    denom_unit = np.sqrt(np.mean(xs * xs, axis=-1, keepdims=True) + s_eps * s_eps)
    _require(
        bool(np.all(np.isfinite(denom_unit))) and bool(np.all(denom_unit > 0.0)),
        "weighted_rms_norm produced non-finite or zero denominator.",
    )
    out = (xs / denom_unit) * gv
    _require(bool(np.all(np.isfinite(out))), "weighted_rms_norm produced non-finite output.")
    return out


def naive_robe_commutator_upper_bound(gamma: np.ndarray) -> float:
    """Sharp commutator ceiling `(gamma_max - gamma_min)^2` for naive robes (`V6-M01`)."""
    gv = _require_finite_1d(gamma, "gamma")
    diff = float(np.max(gv) - np.min(gv))
    return diff * diff


@dataclass(frozen=True)
class WeightedRMSNormConjugateRobe:
    """Exact weighted-RMSNorm conjugate Householder robe `G_u = Gamma H_u Gamma^-1` (`V6-M01`).

    Satisfies exact intertwiner identity:
      `weighted_rms_norm(H_u(x), gamma, eps) == G_u(weighted_rms_norm(x, gamma, eps))`
    and exact involution `G_u(G_u(y)) == y` with zero edits to frozen backbone weights `W_base`.
    """

    unit_u: np.ndarray
    gamma: np.ndarray
    eps: float = 1e-6
    robe_id: str = "conj_robe_0"

    def __post_init__(self) -> None:
        u = _require_finite_1d(self.unit_u, "unit_u")
        g = _require_finite_1d(self.gamma, "gamma")
        _require(u.shape == g.shape, "unit_u and gamma must have identical shape.")
        _require(bool(np.all(np.abs(g) > 1e-12)), "gamma entries must be strictly non-zero.")
        norm_u = float(np.linalg.norm(u))
        _require(math.isfinite(norm_u) and norm_u > 1e-12, "unit_u must have strictly positive norm.")
        object.__setattr__(self, "unit_u", u / norm_u)
        object.__setattr__(self, "gamma", g.copy())

    @classmethod
    def from_weighted_alias_pair(
        cls,
        x1: np.ndarray,
        x2: np.ndarray,
        reader_row: np.ndarray,
        gamma: np.ndarray,
        *,
        eps: float = 1e-6,
        robe_id: str = "conj_escape_robe",
    ) -> "WeightedRMSNormConjugateRobe":
        """Construct a conjugate robe separating weighted-RMSNorm aliased inputs (`V6-M01`).

        When `w = reader_row * gamma` annihilates `d = x1/rms(x1) - x2/rms(x2)`, reflecting
        `d` onto the weighted reader direction `w` maximizes post-projection separation!
        """
        g = _require_finite_1d(gamma, "gamma")
        r = _require_finite_1d(reader_row, "reader_row")
        v1 = _require_finite_1d(x1, "x1")
        v2 = _require_finite_1d(x2, "x2")
        _require(v1.shape == v2.shape == r.shape == g.shape, "Dimension mismatch in alias pair.")
        z1 = weighted_rms_norm(v1, np.ones_like(v1), eps=eps)
        z2 = weighted_rms_norm(v2, np.ones_like(v2), eps=eps)
        diff = z1 - z2
        nd = float(np.linalg.norm(diff))
        _require(nd > 1e-12, "x1 and x2 are identical after RMS normalization.")
        e_diff = diff / nd
        w_eff = r * g
        nw = float(np.linalg.norm(w_eff))
        _require(nw > 1e-12, "Weighted reader row gamma * reader_row is identically zero.")
        e_w = w_eff / nw
        # Choose sign to avoid near-cancellation when e_diff ~ e_w
        u_vec = e_diff - e_w if float(np.dot(e_diff, e_w)) <= 0.0 else e_diff + e_w
        if float(np.linalg.norm(u_vec)) < 1e-12:
            u_vec = e_diff
        return cls(unit_u=u_vec, gamma=g, eps=eps, robe_id=robe_id)

    def apply_pre_norm(self, x: np.ndarray) -> np.ndarray:
        """Apply exact Euclidean reflection `H_u(x) = x - 2 (x . u) u` BEFORE weighted RMSNorm."""
        xv = np.asarray(x, dtype=np.float64)
        proj = np.sum(xv * self.unit_u, axis=-1, keepdims=True)
        return xv - 2.0 * proj * self.unit_u

    def apply_post_norm(self, y: np.ndarray) -> np.ndarray:
        """Apply exact conjugate intertwiner `G_u(y) = Gamma H_u (Gamma^-1 y)` AFTER weighted RMSNorm."""
        yv = np.asarray(y, dtype=np.float64)
        inv_g = 1.0 / self.gamma
        scaled = yv * inv_g
        reflected = self.apply_pre_norm(scaled)
        return reflected * self.gamma

    def rounding_error_envelope(self, y: np.ndarray, *, mantissa_bits: int = 23) -> float:
        """Conservative finite-precision conjugate-robe rounding ceiling (`V6-M02`)."""
        yv = np.asarray(y, dtype=np.float64)
        d = int(self.unit_u.shape[0])
        u_mach = float(2.0 ** (-int(mantissa_bits)))
        kappa = float(np.max(np.abs(self.gamma)) / np.min(np.abs(self.gamma)))
        depth = max(1, int(math.ceil(math.log2(max(2, d)))))
        return float((2.0 + 3.5 * depth) * u_mach * kappa * (float(np.linalg.norm(yv)) + 1.0))


@dataclass(frozen=True)
class QuorumGraduationDecision:
    """Stateless quorum decision record (`V6-M03`, `V6-M04`)."""

    epoch_active: bool
    live_clipped_sum: int
    live_tenant_count: int
    threshold: int
    clip_cap: int
    nonpivotal_slack: int
    rdp_spent: float
    rdp_cap: float
    odometer_exhausted: bool
    canonical_digest: str


class StatelessQuorumEpochGovernor:
    """Commanderless stateless quorum graduation with hard-stop RDP odometer (`V6-M03`/`V6-M04`).

    Proved in `V6M03StatelessQuorumOdometer.lean`:
      - Exact `Hot == Cold` (`DelSHA == 0`) holds across ALL enroll/excise sequences
        **if and only if** the epoch stack is a stateless permutation-invariant function of
        the current live clipped deposit multiset.
      - Minimum quorum count is `M = ceil(threshold / clip_cap)`.
      - Non-pivotal `kappa`-excision margin is `threshold + kappa * clip_cap`.
      - Sticky `C*` tombstones prevent re-enrollment of excised tenants.
    """

    def __init__(
        self,
        *,
        threshold: int,
        clip_cap: int,
        rdp_cap: float = 1.0,
        alpha_order: float = 2.0,
        noise_sigma: float = 10.0,
    ) -> None:
        _require(int(threshold) >= 1, "threshold must be >= 1.")
        _require(int(clip_cap) >= 1, "clip_cap must be >= 1.")
        _require(math.isfinite(rdp_cap) and rdp_cap > 0.0, "rdp_cap must be finite and > 0.")
        _require(math.isfinite(alpha_order) and alpha_order > 1.0, "alpha_order must be > 1.")
        _require(math.isfinite(noise_sigma) and noise_sigma > 0.0, "noise_sigma must be > 0.")
        self.threshold = int(threshold)
        self.clip_cap = int(clip_cap)
        self.rdp_cap = float(rdp_cap)
        self.alpha_order = float(alpha_order)
        self.noise_sigma = float(noise_sigma)
        self._live: Dict[str, int] = {}
        self._tombstones: set[str] = set()
        self.rdp_spent: float = 0.0
        self._rdp_release_counter: int = 0

    @property
    def minimal_quorum_size(self) -> int:
        return int((self.threshold + self.clip_cap - 1) // self.clip_cap)

    @property
    def per_query_rdp_cost(self) -> float:
        return float(self.alpha_order * (self.clip_cap ** 2) / (2.0 * (self.noise_sigma ** 2)))

    def enroll_deposit(self, tenant_id: str, raw_deposit: int) -> bool:
        tid = str(tenant_id)
        if tid in self._tombstones or tid in self._live:
            return False
        clipped = max(0, min(self.clip_cap, int(raw_deposit)))
        self._live[tid] = clipped
        return True

    def excise_tenant(self, tenant_id: str) -> bool:
        tid = str(tenant_id)
        self._tombstones.add(tid)
        return self._live.pop(tid, None) is not None

    def canonical_live_digest(self) -> str:
        """Exact `k!` order-invariant SHA-256 digest of the live clipped deposit multiset."""
        h = hashlib.sha256()
        h.update(f"quorum_v6|th={self.threshold}|cap={self.clip_cap}|".encode("utf-8"))
        for tid in sorted(self._live.keys()):
            h.update(f"{tid}={self._live[tid]};".encode("utf-8"))
        return h.hexdigest()

    def evaluate_stateless(
        self,
        *,
        charge_rdp: bool = False,
        rng_seed: Optional[int] = None,
    ) -> QuorumGraduationDecision:
        """Evaluate stateless quorum graduation (pure deterministic audit when ``charge_rdp=False``,
        or genuinely Gaussian-noised RDP mechanism when ``charge_rdp=True``).
        """
        live_sum = sum(self._live.values())
        if charge_rdp:
            step_cost = self.per_query_rdp_cost
            if self.rdp_spent + step_cost > self.rdp_cap + 1e-12:
                # Fail closed WITHOUT leaking exact live sum, count, or digest on exhaustion!
                return QuorumGraduationDecision(
                    epoch_active=False,
                    live_clipped_sum=0,
                    live_tenant_count=0,
                    threshold=self.threshold,
                    clip_cap=self.clip_cap,
                    nonpivotal_slack=0,
                    rdp_spent=float(self.rdp_spent),
                    rdp_cap=float(self.rdp_cap),
                    odometer_exhausted=True,
                    canonical_digest="",
                )
            self.rdp_spent += step_cost
            self._rdp_release_counter += 1
            if rng_seed is None:
                rng = np.random.default_rng()
            else:
                if isinstance(rng_seed, (bool, np.bool_)) or not isinstance(rng_seed, int):
                    raise ValueError("rng_seed must be an int or None.")
                rng = np.random.default_rng(np.random.SeedSequence([int(rng_seed), self._rdp_release_counter]))
            noisy_sum = int(round(float(live_sum) + float(rng.normal(0.0, self.noise_sigma))))
            fires = noisy_sum >= self.threshold
            slack = max(0, noisy_sum - self.threshold)
            return QuorumGraduationDecision(
                epoch_active=bool(fires),
                live_clipped_sum=noisy_sum,
                live_tenant_count=-1,
                threshold=self.threshold,
                clip_cap=self.clip_cap,
                nonpivotal_slack=int(slack),
                rdp_spent=float(self.rdp_spent),
                rdp_cap=float(self.rdp_cap),
                odometer_exhausted=False,
                canonical_digest="PRIVATE_RDP_RELEASE",
            )

        fires = live_sum >= self.threshold
        slack = max(0, live_sum - self.threshold)
        return QuorumGraduationDecision(
            epoch_active=bool(fires),
            live_clipped_sum=int(live_sum),
            live_tenant_count=len(self._live),
            threshold=self.threshold,
            clip_cap=self.clip_cap,
            nonpivotal_slack=int(slack),
            rdp_spent=float(self.rdp_spent),
            rdp_cap=float(self.rdp_cap),
            odometer_exhausted=False,
            canonical_digest=self.canonical_live_digest(),
        )

    def nonpivotal_excision_capacity(self) -> int:
        """Maximum number `kappa` of arbitrary live tenants removable without flipping graduation."""
        live_sum = sum(self._live.values())
        if live_sum < self.threshold:
            return 0
        return int((live_sum - self.threshold) // self.clip_cap)


@dataclass(frozen=True)
class DeepNeuroGenesisUnit:
    """Single revocable deep gated unit at layer `layer_idx` (`V6-M05`, `V6-M06`)."""

    unit_id: str
    layer_idx: int
    gate_vec: np.ndarray
    gate_threshold: float
    delta_mat: np.ndarray  # (d, d) or low-rank product applied when gate_vec . h >= gate_threshold

    def __post_init__(self) -> None:
        gv = _require_finite_1d(self.gate_vec, "gate_vec")
        dm = np.asarray(self.delta_mat, dtype=np.float64)
        _require(dm.ndim == 2 and dm.shape[0] == dm.shape[1] == gv.shape[0], "delta_mat shape mismatch.")
        _require(bool(np.all(np.isfinite(dm))), "delta_mat must be finite.")
        _require(math.isfinite(float(self.gate_threshold)), "gate_threshold must be finite.")
        object.__setattr__(self, "gate_vec", gv.copy())
        object.__setattr__(self, "delta_mat", dm.copy())

    def gate_score(self, h: np.ndarray) -> float:
        return float(np.dot(self.gate_vec, np.asarray(h, dtype=np.float64)))

    def is_open(self, h: np.ndarray) -> bool:
        return self.gate_score(h) >= float(self.gate_threshold)


class DeepNeuroGenesisGateBank:
    """Multi-layer deep NeuroGenesis bank with replay-free closure certificates (`V6-M05`/`V6-M06`).

    Because deep cross-layer units are provably non-additive (`V6-C01`), exact `Hot == Cold`
    excision replays from the earliest affected layer — EXCEPT when a downstream unit satisfies
    the certified Lipschitz gate-closure inequality `score(h0) + ||g||_2 * lip_prod * rho < tau`,
    in which case zero collateral drift is guaranteed without re-evaluating that gate!
    """

    def __init__(self, num_layers: int, layer_lipschitz: Optional[Sequence[float]] = None) -> None:
        _require(int(num_layers) >= 1, "num_layers must be >= 1.")
        self.num_layers = int(num_layers)
        if layer_lipschitz is None:
            self.layer_lipschitz = tuple(1.0 for _ in range(self.num_layers))
        else:
            _require(len(layer_lipschitz) == self.num_layers, "layer_lipschitz length mismatch.")
            lips: List[float] = []
            for v in layer_lipschitz:
                fv = float(v)
                _require(math.isfinite(fv) and fv >= 0.0, "layer_lipschitz entries must be finite and >= 0.")
                lips.append(fv)
            self.layer_lipschitz = tuple(lips)
        self._units: Dict[str, DeepNeuroGenesisUnit] = {}
        self._tombstones: set[str] = set()

    def enroll_unit(self, unit: DeepNeuroGenesisUnit) -> bool:
        _require(0 <= unit.layer_idx < self.num_layers, "unit.layer_idx out of bounds.")
        if unit.unit_id in self._tombstones or unit.unit_id in self._units:
            return False
        self._units[unit.unit_id] = unit
        return True

    def excise_unit(self, unit_id: str) -> bool:
        self._tombstones.add(str(unit_id))
        return self._units.pop(str(unit_id), None) is not None

    def certify_gate_closed_ball(
        self,
        unit_id: str,
        h_cold_layer: np.ndarray,
        upstream_perturbation_rho: float,
        *,
        perturbation_start_layer: int = 0,
    ) -> Tuple[bool, float]:
        """Certify whether `unit_id` stays closed on the entire upstream `rho`-ball (`V6-M05`).

        By default (`perturbation_start_layer=0`), `upstream_perturbation_rho` bounds an input
        perturbation entering layer 0; because `forward()` applies `layer_fns[l]` BEFORE evaluating
        gates at layer `l`, the Lipschitz product covers layers `perturbation_start_layer .. u.layer_idx`
        inclusive. Pass `perturbation_start_layer = u.layer_idx + 1` for a perturbation already measured
        directly at the gate input.
        """
        u = self._units[str(unit_id)]
        h_vec = _require_finite_1d(h_cold_layer, "h_cold_layer")
        _require(h_vec.shape == u.gate_vec.shape, "h_cold_layer dimension mismatch.")
        rho = float(upstream_perturbation_rho)
        _require(math.isfinite(rho) and rho >= 0.0, "rho must be finite and >= 0.")
        start_l = int(perturbation_start_layer)
        _require(0 <= start_l <= u.layer_idx + 1, "perturbation_start_layer out of range.")
        lip_prod = 1.0
        for l_i in range(start_l, u.layer_idx + 1):
            lip_prod *= self.layer_lipschitz[l_i]
        g_norm = float(np.linalg.norm(u.gate_vec))
        worst_score = u.gate_score(h_vec) + g_norm * lip_prod * rho
        if not math.isfinite(worst_score):
            return False, -float("inf")
        margin = float(u.gate_threshold) - worst_score
        return (margin > 0.0), float(margin)

    def forward(
        self,
        x: np.ndarray,
        layer_fns: Sequence[Callable[[np.ndarray], np.ndarray]],
    ) -> np.ndarray:
        """Exact `k!` order-invariant forward execution across all layers (canonical sorted IDs)."""
        _require(len(layer_fns) == self.num_layers, "layer_fns length mismatch.")
        h = np.asarray(x, dtype=np.float64).copy()
        for l_idx in range(self.num_layers):
            h = np.asarray(layer_fns[l_idx](h), dtype=np.float64)
            layer_units = [
                self._units[uid]
                for uid in sorted(self._units.keys())
                if self._units[uid].layer_idx == l_idx
            ]
            if layer_units:
                # Accumulate all open same-layer deltas synchronously before applying (order-invariant!)
                delta_sum = np.zeros_like(h)
                for u in layer_units:
                    if u.is_open(h):
                        delta_sum = delta_sum + (u.delta_mat @ h)
                h = h + delta_sum
        return h

    def canonical_digest(self) -> str:
        h = hashlib.sha256()
        h.update(f"deep_ng_v6|L={self.num_layers}|".encode("utf-8"))
        for uid in sorted(self._units.keys()):
            u = self._units[uid]
            h.update(f"{uid}@{u.layer_idx}:{u.gate_threshold:.12g}|".encode("utf-8"))
            h.update(u.gate_vec.tobytes())
            h.update(u.delta_mat.tobytes())
        return h.hexdigest()


__all__ = [
    "weighted_rms_norm",
    "naive_robe_commutator_upper_bound",
    "WeightedRMSNormConjugateRobe",
    "QuorumGraduationDecision",
    "StatelessQuorumEpochGovernor",
    "DeepNeuroGenesisUnit",
    "DeepNeuroGenesisGateBank",
]
