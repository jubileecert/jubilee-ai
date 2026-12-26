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
from fractions import Fraction
import hashlib
import math
import struct
import threading
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ._guards import (
    canonical_signed_zero,
    require_finite_float,
    require_strict_int,
    require_utf8_str,
)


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
        self.threshold = require_strict_int(threshold, "threshold", min_value=1)
        self.clip_cap = require_strict_int(clip_cap, "clip_cap", min_value=1)
        self.rdp_cap = require_finite_float(rdp_cap, "rdp_cap", min_value=0.0)
        _require(self.rdp_cap > 0.0, "rdp_cap must be finite and > 0.")
        self.alpha_order = require_finite_float(alpha_order, "alpha_order", min_value=1.0)
        _require(self.alpha_order > 1.0, "alpha_order must be > 1.")
        self.noise_sigma = require_finite_float(noise_sigma, "noise_sigma", min_value=0.0)
        _require(self.noise_sigma > 0.0, "noise_sigma must be > 0.")
        self._lock = threading.RLock()
        self._rdp_cap_exact = Fraction.from_float(self.rdp_cap)
        self._rdp_spent_exact = Fraction(0)
        alpha_q = Fraction.from_float(self.alpha_order)
        sigma_q = Fraction.from_float(self.noise_sigma)
        # Exact rational per-query RDP avoids float64 sigma**2 overflow & 1e-18 addition stall (`W2-02-S06-F09`)
        self._per_query_rdp_exact = alpha_q * Fraction(self.clip_cap * self.clip_cap, 2) / (sigma_q * sigma_q)
        self._live: Dict[str, int] = {}
        self._tombstones: set[str] = set()
        self._rdp_spent: float = 0.0
        self._rdp_release_counter: int = 0

    @property
    def rdp_spent(self) -> float:
        with self._lock:
            return float(self._rdp_spent)

    @rdp_spent.setter
    def rdp_spent(self, value: float) -> None:
        v = require_finite_float(value, "rdp_spent", min_value=0.0)
        with self._lock:
            self._rdp_spent_exact = Fraction.from_float(v)
            self._rdp_spent = float(v)

    @property
    def minimal_quorum_size(self) -> int:
        return int((self.threshold + self.clip_cap - 1) // self.clip_cap)

    @property
    def per_query_rdp_cost(self) -> float:
        return float(self._per_query_rdp_exact)

    @property
    def per_query_rdp_cost_exact(self) -> Fraction:
        return self._per_query_rdp_exact

    def enroll_deposit(self, tenant_id: str, raw_deposit: int) -> bool:
        tid = require_utf8_str(tenant_id, "tenant_id")
        dep = require_strict_int(raw_deposit, "raw_deposit")
        with self._lock:
            if tid in self._tombstones or tid in self._live:
                return False
            clipped = max(0, min(self.clip_cap, dep))
            self._live[tid] = clipped
            return True

    def excise_tenant(self, tenant_id: str) -> bool:
        tid = require_utf8_str(tenant_id, "tenant_id")
        with self._lock:
            self._tombstones.add(tid)
            return self._live.pop(tid, None) is not None

    def canonical_live_digest(self) -> str:
        """Exact `k!` order-invariant length-framed SHA-256 digest of the live clipped deposit multiset."""
        with self._lock:
            items = sorted(self._live.items(), key=lambda kv: kv[0])

        def _enc_int(v: int) -> bytes:
            blen = max(1, (v.bit_length() + 8) // 8)
            return v.to_bytes(blen, "big", signed=True)

        h = hashlib.sha256()
        h.update(b"quorum_v6:v3:")
        th_b = _enc_int(self.threshold)
        cap_b = _enc_int(self.clip_cap)
        h.update(struct.pack(">QQQ", len(th_b), len(cap_b), len(items)))
        h.update(th_b)
        h.update(cap_b)
        for tid, val in items:
            tb = tid.encode("utf-8")
            vb = _enc_int(val)
            h.update(struct.pack(">QQ", len(tb), len(vb)))
            h.update(tb)
            h.update(vb)
        return h.hexdigest()

    def evaluate_stateless(
        self,
        *,
        charge_rdp: bool = False,
        rng_seed: Optional[int] = None,
    ) -> QuorumGraduationDecision:
        """Evaluate stateless quorum graduation (pure deterministic audit when ``charge_rdp=False``,
        or genuinely Gaussian-noised exact-rational RDP mechanism when ``charge_rdp=True``).
        """
        with self._lock:
            live_sum = sum(self._live.values())
            live_count = len(self._live)
            if charge_rdp:
                next_exact = self._rdp_spent_exact + self._per_query_rdp_exact
                if next_exact > self._rdp_cap_exact:
                    # Fail closed WITHOUT leaking exact live sum, count, or digest on exhaustion!
                    return QuorumGraduationDecision(
                        epoch_active=False,
                        live_clipped_sum=0,
                        live_tenant_count=0,
                        threshold=self.threshold,
                        clip_cap=self.clip_cap,
                        nonpivotal_slack=0,
                        rdp_spent=float(self._rdp_spent),
                        rdp_cap=float(self.rdp_cap),
                        odometer_exhausted=True,
                        canonical_digest="",
                    )
                if rng_seed is not None and (isinstance(rng_seed, (bool, np.bool_)) or not isinstance(rng_seed, int)):
                    raise ValueError("rng_seed must be an int or None.")
                self._rdp_spent_exact = next_exact
                self._rdp_spent = float(next_exact)
                self._rdp_release_counter += 1
                if rng_seed is None:
                    rng = np.random.default_rng()
                else:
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
                    rdp_spent=float(self._rdp_spent),
                    rdp_cap=float(self.rdp_cap),
                    odometer_exhausted=False,
                    canonical_digest="PRIVATE_RDP_RELEASE",
                )
            rdp_spent_snap = float(self._rdp_spent)
            digest = self.canonical_live_digest()
        fires = live_sum >= self.threshold
        slack = max(0, live_sum - self.threshold)
        return QuorumGraduationDecision(
            epoch_active=bool(fires),
            live_clipped_sum=int(live_sum),
            live_tenant_count=live_count,
            threshold=self.threshold,
            clip_cap=self.clip_cap,
            nonpivotal_slack=int(slack),
            rdp_spent=rdp_spent_snap,
            rdp_cap=float(self.rdp_cap),
            odometer_exhausted=False,
            canonical_digest=digest,
        )

    def nonpivotal_excision_capacity(self) -> int:
        """Maximum number `kappa` of arbitrary live tenants removable without flipping graduation."""
        with self._lock:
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


def _safe_l2_norm(v: np.ndarray) -> float:
    """Underflow- and overflow-safe Euclidean L2 norm for 1-D vectors (`W4-04-S03-F04`)."""
    a = np.asarray(v, dtype=np.float64)
    if a.size == 0:
        return 0.0
    m = float(np.max(np.abs(a)))
    if not math.isfinite(m):
        return float("inf")
    if m == 0.0:
        return 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = a / m
        nrm = m * float(np.linalg.norm(scaled))
    return nrm if math.isfinite(nrm) else float("inf")


def _safe_spectral_norm(mat: np.ndarray) -> float:
    """Underflow- and overflow-safe operator-2 norm for 2-D matrices (`W4-04-S03-F04`)."""
    a = np.asarray(mat, dtype=np.float64)
    if a.size == 0:
        return 0.0
    m = float(np.max(np.abs(a)))
    if not math.isfinite(m):
        return float("inf")
    if m == 0.0:
        return 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = a / m
        nrm = m * float(np.linalg.norm(scaled, ord=2))
    return nrm if math.isfinite(nrm) else float("inf")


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
        self._lock = threading.RLock()
        self._units: Dict[str, DeepNeuroGenesisUnit] = {}
        self._tombstones: set[str] = set()

    def enroll_unit(self, unit: DeepNeuroGenesisUnit) -> bool:
        _require(0 <= unit.layer_idx < self.num_layers, "unit.layer_idx out of bounds.")
        with self._lock:
            if unit.unit_id in self._tombstones or unit.unit_id in self._units:
                return False
            self._units[unit.unit_id] = unit
            return True

    def excise_unit(self, unit_id: str) -> bool:
        uid = require_utf8_str(unit_id, "unit_id")
        with self._lock:
            self._tombstones.add(uid)
            return self._units.pop(uid, None) is not None

    def certify_gate_closed_ball(
        self,
        unit_id: str,
        h_cold_layer: np.ndarray,
        upstream_perturbation_rho: float,
        *,
        perturbation_start_layer: int = 0,
        h_cold_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    ) -> Tuple[bool, float]:
        """Certify whether `unit_id` stays closed on the entire upstream `rho`-ball (`V6-M05`).

        By default (`perturbation_start_layer=0`), `upstream_perturbation_rho` bounds an input
        perturbation entering layer 0; because `forward()` applies `layer_fns[l]` BEFORE evaluating
        gates at layer `l`, AND any enrolled nonzero upstream units at layers `start_l <= l < u.layer_idx`
        use hard discontinuous step gates (`if v.is_open(h): h += v.delta_mat @ h`), certifying
        closure across nonzero upstream units with `rho > 0` requires `h_cold_by_layer` mapping each
        affected upstream layer `l` to its cold pre-gate activation `h_l`.

        At each upstream layer `l` with nonzero units:
          - Units certified strictly closed on `B(h_l, r_l)` contribute `0` drift.
          - Units certified strictly open on `B(h_l, r_l)` contribute `||v.delta_mat||_2 * r_l`.
          - Units open at `h_l` that may flip closed contribute `max(||v.delta_mat @ h_l||_2, ||v.delta_mat||_2 * r_l)`.
          - Units closed at `h_l` that may flip open contribute `||v.delta_mat @ h_l||_2 + ||v.delta_mat||_2 * r_l`.

        If any nonzero upstream unit exists in `[start_l, u.layer_idx)` with `rho > 0` and
        `h_cold_by_layer` omits that layer, this method fails closed with `(False, -inf)`.
        Pass `perturbation_start_layer = u.layer_idx + 1` for a perturbation measured directly at the gate input.
        """
        with self._lock:
            u = self._units[str(unit_id)]
            units_snap = list(self._units.values())
        h_vec = _require_finite_1d(h_cold_layer, "h_cold_layer")
        _require(h_vec.shape == u.gate_vec.shape, "h_cold_layer dimension mismatch.")
        rho = require_finite_float(upstream_perturbation_rho, "upstream_perturbation_rho", min_value=0.0)
        start_l = require_strict_int(perturbation_start_layer, "perturbation_start_layer", min_value=0, max_value=u.layer_idx + 1)
        r_cur = float(rho)
        for l_i in range(start_l, u.layer_idx + 1):
            r_cur = r_cur * self.layer_lipschitz[l_i]
            if not math.isfinite(r_cur):
                return False, -float("inf")
            if l_i < u.layer_idx and r_cur > 0.0:
                nonzero_units: List[Tuple[DeepNeuroGenesisUnit, float]] = []
                for v in units_snap:
                    if v.layer_idx == l_i:
                        d_v = _safe_spectral_norm(v.delta_mat)
                        if not math.isfinite(d_v):
                            return False, -float("inf")
                        if d_v > 0.0:
                            nonzero_units.append((v, d_v))
                if nonzero_units:
                    if h_cold_by_layer is None or l_i not in h_cold_by_layer:
                        return False, -float("inf")
                    h_l = _require_finite_1d(h_cold_by_layer[l_i], f"h_cold_by_layer[{l_i}]")
                    jump_sum = 0.0
                    for v, d_v in nonzero_units:
                        _require(h_l.shape == v.gate_vec.shape, f"h_cold_by_layer[{l_i}] dimension mismatch.")
                        s_v = v.gate_score(h_l)
                        g_v = _safe_l2_norm(v.gate_vec)
                        if not (math.isfinite(s_v) and math.isfinite(g_v)):
                            return False, -float("inf")
                        tau_v = float(v.gate_threshold)
                        with np.errstate(over="ignore", invalid="ignore"):
                            hi_score = s_v + g_v * r_cur
                            lo_score = s_v - g_v * r_cur
                        if not (math.isfinite(hi_score) and math.isfinite(lo_score)):
                            return False, -float("inf")
                        if hi_score < tau_v:
                            contrib = 0.0
                        elif lo_score >= tau_v:
                            with np.errstate(over="ignore", invalid="ignore"):
                                contrib = d_v * r_cur
                        else:
                            with np.errstate(over="ignore", invalid="ignore"):
                                dh_cold = v.delta_mat @ h_l
                            if not bool(np.all(np.isfinite(dh_cold))):
                                return False, -float("inf")
                            jump_norm = _safe_l2_norm(dh_cold)
                            if not math.isfinite(jump_norm):
                                return False, -float("inf")
                            with np.errstate(over="ignore", invalid="ignore"):
                                dr_prod = d_v * r_cur
                                if s_v >= tau_v:
                                    contrib = max(jump_norm, dr_prod)
                                else:
                                    contrib = jump_norm + dr_prod
                        if not math.isfinite(contrib):
                            return False, -float("inf")
                        jump_sum += contrib
                    r_cur = r_cur + jump_sum
                    if not math.isfinite(r_cur):
                        return False, -float("inf")
        g_norm = _safe_l2_norm(u.gate_vec)
        with np.errstate(over="ignore", invalid="ignore"):
            base_score = u.gate_score(h_vec)
            worst_score = base_score + g_norm * r_cur
        if not (math.isfinite(g_norm) and math.isfinite(base_score) and math.isfinite(worst_score)):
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
        with self._lock:
            units_by_layer: List[List[DeepNeuroGenesisUnit]] = [[] for _ in range(self.num_layers)]
            for uid in sorted(self._units.keys()):
                unit = self._units[uid]
                units_by_layer[unit.layer_idx].append(unit)
        h = np.asarray(x, dtype=np.float64).copy()
        for l_idx in range(self.num_layers):
            h = np.asarray(layer_fns[l_idx](h), dtype=np.float64)
            layer_units = units_by_layer[l_idx]
            if layer_units:
                # Accumulate all open same-layer deltas synchronously before applying (order-invariant!)
                delta_sum = np.zeros_like(h)
                for u in layer_units:
                    if u.is_open(h):
                        delta_sum = delta_sum + (u.delta_mat @ h)
                h = h + delta_sum
        return h

    def canonical_digest(self) -> str:
        with self._lock:
            ordered_units = [(uid, self._units[uid]) for uid in sorted(self._units.keys())]
        h = hashlib.sha256()
        h.update(b"deep_ng_v6:v2:")
        h.update(struct.pack(">QQ", self.num_layers, len(ordered_units)))
        for uid, u in ordered_units:
            ub = uid.encode("utf-8")
            thr = canonical_signed_zero(float(u.gate_threshold))
            gv = np.where(u.gate_vec == 0.0, 0.0, u.gate_vec).astype("<f8", copy=False)
            dm = np.where(u.delta_mat == 0.0, 0.0, u.delta_mat).astype("<f8", copy=False)
            h.update(struct.pack(">QQ", len(ub), u.layer_idx))
            h.update(ub)
            h.update(struct.pack("<d", thr))
            h.update(struct.pack(">QQ", gv.shape[0], dm.size))
            h.update(gv.tobytes())
            h.update(dm.tobytes())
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
