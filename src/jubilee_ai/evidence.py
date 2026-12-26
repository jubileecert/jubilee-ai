"""Plane 4 (Wall 3): Lifelong Evidence Economy — Xu-Ramdas e-LOND, V2 FWER, Ville Stop, VRF & Sybil Metering.

Formal Lean 4.36.0 & Statistical Lineage (`lean/LifelongJubileeTrack4.lean` telescoping budgets + sequential e-process / VRF contracts):
  - `T3R1_change_of_measure`, `T3R6_deductive_zero`
  - `T3R5_lifetime_cap` (fixed draw budget n caps lifetime promotions <= q * B^n)
  - `alpha_reset_witness` (why per-epoch alpha reset explodes FWER)
  - `telescope_sum`, `branch_schedule_partial_sum`, `branch_schedule_le_q`
    (V2 unbounded branch-indexed schedule: sum_{i,b} alpha_{i,b} <= q)
  - `T4I_blinded_bound`, `shared_seed_capture`, `blinded_audit_4_of_64`
    (candidate commitment MUST precede VRF draw seed!)
"""

from __future__ import annotations

import json
import math
import secrets
import struct
import sys
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ._guards import require_finite_float, require_strict_int, require_utf8_str
from .audit_ledger import (
    AtomicWALStore,
    ExternalAnchorBackend,
    HWM_V2_MAGIC,
    IMG_V2_MAGIC,
    RootCredential,
    WAL_V2_MAGIC,
    _canonical_dir_key,
    _safe_compare_hex,
    canonical_json_bytes,
    loads_strict_json,
    sha256_bytes,
)

DEFAULT_Q_TARGET: float = 0.05
DEFAULT_BET_LAMBDA: float = 0.36          # B = 1 + lam = 1.36
MIN_BET_LAMBDA: float = 1e-6              # Lower floor preventing IEEE-754 log1p cancellation / ZeroDivisionError
DEFAULT_FUTILITY_WEALTH: float = 0.15     # Ville-valid early futility stop
MAX_PROPOSER_ID_LEN: int = 256            # Bounds RAM per proposer key (UTF-8 byte cap) against string-flood DoS
MAX_TRACKED_BRANCHES: int = 64            # Bounds `_branch_slots` dict growth under repeated deletions
MAX_VERDICT_HISTORY: int = 10_000         # Bounds persisted & in-memory verdict audit trail
MAX_DRAW_MULTIPLIER: float = 1_000_000.0  # Bounds draw_multiplier against float overflow in budget sizing
_MAX_SAFE_EXP_ARG: float = math.nextafter(math.log(sys.float_info.max), -math.inf)
_VALID_EVIDENCE_TIERS: Tuple[str, str] = ("fdr_elond", "fwer_v2")


def _conservative_exp_wealth(log_w: float) -> float:
    """Directed-downward conservative `exp(log_w)` (`<= E_m^exact`), without artificial -700 floor."""
    if not math.isfinite(log_w):
        if log_w < 0.0:
            return 0.0
        return sys.float_info.max
    if log_w >= _MAX_SAFE_EXP_ARG:
        return sys.float_info.max
    val = math.exp(log_w)
    if val <= 0.0:
        return 0.0
    if not math.isfinite(val):
        return sys.float_info.max
    return max(0.0, math.nextafter(val, -math.inf))


def _safe_wealth_threshold(alpha: float) -> float:
    if alpha <= 0.0:
        return sys.float_info.max
    inv = 1.0 / alpha
    return inv if math.isfinite(inv) else sys.float_info.max


def clopper_pearson_lower_95(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson lower bound for k/n (stdlib only)."""
    k_i = require_strict_int(k, "k", min_value=0)
    n_i = require_strict_int(n, "n", min_value=0)
    a_f = require_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
    if k_i > n_i:
        raise ValueError(f"k ({k_i}) cannot exceed n ({n_i}) in clopper_pearson_lower_95.")
    if n_i == 0 or k_i == 0:
        return 0.0
    if k_i >= n_i:
        if n_i.bit_length() > 1020:
            return math.nextafter(1.0, -math.inf)
        val = math.exp(math.log(a_f) / float(n_i))
        return max(0.0, math.nextafter(val, -math.inf))

    def binom_sf_ge(p: float) -> float:
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return 1.0
        lp, lq = math.log(p), math.log(1.0 - p)
        lgn = math.lgamma(n_i + 1)
        tot = 0.0
        for j in range(k_i, n_i + 1):
            tot += math.exp(lgn - math.lgamma(j + 1) - math.lgamma(n_i - j + 1) + j * lp + (n_i - j) * lq)
        return tot

    lo, hi = 0.0, float(k_i) / float(n_i)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if binom_sf_ge(mid) < a_f:
            lo = mid
        else:
            hi = mid
    return lo


def clopper_pearson_upper_95(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper bound for k/n (stdlib only)."""
    k_i = require_strict_int(k, "k", min_value=0)
    n_i = require_strict_int(n, "n", min_value=0)
    a_f = require_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
    if k_i > n_i:
        raise ValueError(f"k ({k_i}) cannot exceed n ({n_i}) in clopper_pearson_upper_95.")
    if n_i == 0 or k_i >= n_i:
        return 1.0
    if k_i == 0:
        if n_i.bit_length() > 1020:
            # Stable outward positive bound for arbitrarily large n: -log(alpha)/n >= 1 - alpha^(1/n)
            # Scale via exact integer division in high-exponent regime so we never collapse to 0.0!
            shift = n_i.bit_length() - 53
            scaled_n = float(n_i >> shift)
            est = math.ldexp(-math.log(a_f) / scaled_n, -shift)
            return min(1.0, max(math.nextafter(0.0, math.inf), math.nextafter(est, math.inf)))
        # Stable -expm1(log(alpha) / n) avoids catastrophic 1.0 - 1.0 == 0.0 cancellation at large n!
        val = -math.expm1(math.log(a_f) / float(n_i))
        return min(1.0, max(math.nextafter(0.0, math.inf), math.nextafter(val, math.inf)))

    def binom_cdf_le(p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        lp, lq = math.log(p), math.log(1.0 - p)
        lgn = math.lgamma(n_i + 1)
        tot = 0.0
        for j in range(k_i + 1):
            tot += math.exp(lgn - math.lgamma(j + 1) - math.lgamma(n_i - j + 1) + j * lp + (n_i - j) * lq)
        return tot

    lo, hi = float(k_i) / float(n_i), 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if binom_cdf_le(mid) > a_f:
            lo = mid
        else:
            hi = mid
    return hi


ELOND_BETA_C_INF: float = (1.0 / (3.0 * (math.log(3.0) ** 2))) + (1.0 / math.log(3.0)) + 1e-4


def elond_beta(t: int) -> float:
    """Infinite-horizon slow-decaying summable sequence for Xu-Ramdas e-LOND (1-based strict int `t >= 1`)."""
    t_int = require_strict_int(t, "t", min_value=1)
    if t_int.bit_length() > 1020:
        return 0.0
    tf = float(t_int) + 2.0
    return (1.0 / (tf * (math.log(tf) ** 2))) / ELOND_BETA_C_INF


def v2_branch_alpha(q: float, slot_i: int, branch_b: int = 0) -> float:
    """Pass-4 V2 branch-indexed lifetime FWER schedule (`branch_schedule_le_q` in Lean 4)."""
    qf = require_finite_float(q, "q", min_value=0.0, max_value=1.0)
    si = require_strict_int(slot_i, "slot_i", min_value=0)
    bb = require_strict_int(branch_b, "branch_b", min_value=0)
    denom = (si + 1) * (si + 2) * (bb + 1) * (bb + 2)
    if denom.bit_length() > 1023:
        return 0.0
    return qf / float(denom)


def lifetime_fixed_n_cap(q: float, lam: float, n_fixed: int) -> float:
    """Exact T3.R5(2) lifetime promotion ceiling `q * (1 + lam)^n_fixed` (`T3R5_lifetime_cap`)."""
    qf = require_finite_float(q, "q", min_value=0.0, max_value=1.0)
    lam_f = require_finite_float(lam, "lam", min_value=0.0, max_value=1.0, strict_max=True)
    nf = require_strict_int(n_fixed, "n_fixed", min_value=0)
    if qf == 0.0:
        return 0.0
    log_cap = math.log(qf) + float(nf) * math.log1p(lam_f) if nf.bit_length() <= 1020 else math.inf
    if not math.isfinite(log_cap) or log_cap >= _MAX_SAFE_EXP_ARG:
        return math.inf
    return float(qf * ((1.0 + lam_f) ** nf))


class VRFBlindedDrawOracle:
    """Cryptographic VRF draw oracle enforcing `T4I_blinded_bound` (commit BEFORE seed exists)."""

    def __init__(self, root_credential: RootCredential, *, domain_tag: str = "default") -> None:
        if not isinstance(root_credential, RootCredential):
            raise TypeError(f"root_credential must be a RootCredential, got {type(root_credential).__name__}.")
        self._root = root_credential
        self._domain_tag = require_utf8_str(domain_tag, "domain_tag", allow_empty=False)

    @property
    def domain_tag(self) -> str:
        return self._domain_tag

    @staticmethod
    def commit_candidate(artifact_bytes: bytes) -> str:
        """SHA-256 commitment to candidate artifact BEFORE fresh evaluation draws are sampled."""
        if not isinstance(artifact_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"commit_candidate requires bytes, bytearray, or memoryview (got {type(artifact_bytes).__name__})."
            )
        return sha256_bytes(bytes(artifact_bytes))

    def derive_vrf_digest(self, candidate_sha256: str, root_slot: int, branch_id: int) -> str:
        return self._root.derive_vrf_seed(
            candidate_sha256, root_slot, branch_id, domain_tag=self._domain_tag
        ).hex()

    def derive_draw_rng(self, candidate_sha256: str, root_slot: int, branch_id: int) -> np.random.Generator:
        raw = self._root.derive_vrf_seed(
            candidate_sha256, root_slot, branch_id, domain_tag=self._domain_tag
        )
        seed_words = [int.from_bytes(raw[i : i + 4], "little") for i in range(0, 32, 4)]
        return np.random.default_rng(np.random.SeedSequence(seed_words))


@dataclass(frozen=True)
class EProcessVerdict:
    """Auditable outcome of a single Ville-valid anytime e-process evaluation."""

    accepted: bool
    draws_used: int
    final_wealth: float
    alpha_spent: float
    wealth_threshold: float
    stopped_reason: str
    root_slot: int
    branch_id: int
    candidate_sha256: str
    vrf_digest: str
    tier: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "draws_used": int(self.draws_used),
            "final_wealth": float(self.final_wealth),
            "alpha_spent": float(self.alpha_spent),
            "wealth_threshold": float(self.wealth_threshold),
            "stopped_reason": str(self.stopped_reason),
            "root_slot": int(self.root_slot),
            "branch_id": int(self.branch_id),
            "candidate_sha256": str(self.candidate_sha256),
            "vrf_digest": str(self.vrf_digest),
            "tier": str(self.tier),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EProcessVerdict":
        if not isinstance(d, dict):
            raise ValueError(f"EProcessVerdict payload must be a dict, got {type(d).__name__}.")
        acc = d.get("accepted")
        if not isinstance(acc, bool):
            raise ValueError(f"EProcessVerdict.accepted must be a strict bool, got {type(acc).__name__}: {acc!r}.")
        tier_s = require_utf8_str(d.get("tier"), "tier", allow_empty=False)
        if tier_s not in _VALID_EVIDENCE_TIERS:
            raise ValueError(f"Invalid EProcessVerdict tier {tier_s!r}.")
        return cls(
            accepted=acc,
            draws_used=require_strict_int(d.get("draws_used"), "draws_used", min_value=0),
            final_wealth=require_finite_float(d.get("final_wealth"), "final_wealth", min_value=0.0),
            alpha_spent=require_finite_float(d.get("alpha_spent"), "alpha_spent", min_value=0.0, max_value=1.0),
            wealth_threshold=require_finite_float(d.get("wealth_threshold"), "wealth_threshold", min_value=0.0),
            stopped_reason=require_utf8_str(d.get("stopped_reason"), "stopped_reason", allow_empty=False),
            root_slot=require_strict_int(d.get("root_slot"), "root_slot", min_value=0),
            branch_id=require_strict_int(d.get("branch_id"), "branch_id", min_value=0),
            candidate_sha256=require_utf8_str(d.get("candidate_sha256"), "candidate_sha256", allow_empty=False),
            vrf_digest=require_utf8_str(d.get("vrf_digest"), "vrf_digest", allow_empty=False),
            tier=tier_s,
        )


def _validate_eprocess_params(
    alpha: float,
    max_draws: int,
    lam: float,
    futility_wealth: float,
) -> Tuple[float, int, float, float]:
    a = require_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0)
    lam_f = require_finite_float(
        lam,
        "lam",
        min_value=MIN_BET_LAMBDA,
        max_value=1.0,
        strict_min=False,
        strict_max=True,
    )
    fut_f = require_finite_float(futility_wealth, "futility_wealth", min_value=0.0)
    md = require_strict_int(max_draws, "max_draws", min_value=0)
    return a, md, lam_f, fut_f


def _conservative_log_eprocess_constants(
    alpha: float,
    lam: float,
    futility_wealth: float,
) -> Tuple[float, float, float, float]:
    """Conservative IEEE-754 supermartingale bounds (`SevenReal.conservative_bet` / `Seven.directed_bet`)."""
    log_win = math.nextafter(math.log1p(lam), -math.inf)
    log_loss = math.nextafter(math.log1p(-lam), -math.inf)
    log_thresh = math.nextafter(-math.log(alpha), math.inf) if alpha < 1.0 else 0.0
    log_fut = math.log(futility_wealth) if futility_wealth > 0.0 else -math.inf
    return log_win, log_loss, log_thresh, log_fut


def _is_impossible_under_cap(md: int, log_win: float, log_thresh: float) -> bool:
    """Exact impossibility check matching the exact 2-ULP downward loop rounding without float overflow."""
    if md <= 0:
        return True
    if md.bit_length() > 1020:
        return False
    max_w_term = math.nextafter(float(md) * log_win, -math.inf)
    max_log_wealth = math.nextafter(max_w_term + 0.0, -math.inf)
    return max_log_wealth < log_thresh


def _parent_relative_bet_multipliers(lam: float) -> Tuple[float, float]:
    """Return strict downward-rounded multipliers `(m_win, m_loss)` satisfying exact
    `Fraction(m_win) + Fraction(m_loss) <= 2` so EVERY step preserves the exact discrete
    supermartingale inequality `Fraction(child_0) + Fraction(child_1) <= 2 * Fraction(parent)`
    (`W11-A75-R2-F10`).
    """
    m_win = math.nextafter(1.0 + lam, -math.inf)
    m_loss = math.nextafter(1.0 - lam, -math.inf)
    while Fraction(m_win) + Fraction(m_loss) > 2:
        m_win = math.nextafter(m_win, -math.inf)
    if m_loss < 0.0:
        m_loss = 0.0
    return m_win, m_loss


def _step_conservative_wealth(w_parent: float, mult: float) -> float:
    """Strictly downward-rounded child wealth `<= w_parent * mult` in exact real arithmetic (`W11-A75-R2-F10`)."""
    if w_parent <= 0.0 or mult <= 0.0:
        return 0.0
    prod = w_parent * mult
    if not math.isfinite(prod):
        return float("inf")
    if prod == 0.0:
        return 0.0
    w_child = math.nextafter(prod, -math.inf)
    # Guarantee `Fraction(w_child) <= Fraction(w_parent) * Fraction(mult)` even on midpoint/subnormal ties
    if w_child > 0.0 and Fraction(w_child) > Fraction(w_parent) * Fraction(mult):
        w_child = math.nextafter(w_child, -math.inf)
    return max(0.0, w_child)


def run_sequential_eprocess_outcomes(
    outcome_fn: Callable[[int], int],
    *,
    alpha: float,
    max_draws: int,
    lam: float = DEFAULT_BET_LAMBDA,
    futility_wealth: float = DEFAULT_FUTILITY_WEALTH,
) -> Tuple[bool, int, float, str]:
    """Run an anytime-valid bounded likelihood-ratio e-process test with exact parent-relative
    conservative IEEE-754 supermartingale rounding (`child_0 + child_1 <= 2 * parent` at every step, `W11-A75-R2-F10`).
    """
    a, md, lam_f, fut_f = _validate_eprocess_params(alpha, max_draws, lam, futility_wealth)
    if a <= 0.0 or md <= 0:
        return False, 0, 1.0, "IMPOSSIBLE_UNDER_CAP"

    thresh = math.nextafter(1.0 / a, math.inf) if a < 1.0 else 1.0
    if not math.isfinite(thresh):
        return False, 0, 1.0, "IMPOSSIBLE_UNDER_CAP"
    log_win, log_loss, log_thresh, _log_fut = _conservative_log_eprocess_constants(a, lam_f, fut_f)

    if _is_impossible_under_cap(md, log_win, log_thresh):
        return False, 0, 1.0, "IMPOSSIBLE_UNDER_CAP"

    m_win, m_loss = _parent_relative_bet_multipliers(lam_f)
    wealth = 1.0
    for step in range(md):
        raw_y = outcome_fn(step)
        y = require_strict_int(raw_y, "e-process binary outcome", min_value=0, max_value=1)
        wealth = _step_conservative_wealth(wealth, m_win if y == 1 else m_loss)
        if wealth >= thresh:
            return True, step + 1, min(wealth, sys.float_info.max), "ACCEPTED"
        if fut_f > 0.0 and wealth <= fut_f:
            return False, step + 1, wealth, "FUTILITY_STOP"
        if wealth == 0.0:
            return False, step + 1, 0.0, "FUTILITY_STOP"

    return False, md, wealth, "BUDGET_EXHAUSTED"


def run_sequential_eprocess_bernoulli(
    p_true: float,
    *,
    alpha: float,
    max_draws: int,
    rng: np.random.Generator,
    lam: float = DEFAULT_BET_LAMBDA,
    futility_wealth: float = DEFAULT_FUTILITY_WEALTH,
) -> Tuple[bool, int, float, str]:
    """Chunked Bernoulli driver sharing the exact parent-relative supermartingale recurrence (`W11-A75-R2-F10`)."""
    p_f = require_finite_float(p_true, "p_true", min_value=0.0, max_value=1.0)
    a, md, lam_f, fut_f = _validate_eprocess_params(alpha, max_draws, lam, futility_wealth)
    if a <= 0.0 or md <= 0:
        return False, 0, 1.0, "IMPOSSIBLE_UNDER_CAP"
    thresh = math.nextafter(1.0 / a, math.inf) if a < 1.0 else 1.0
    if not math.isfinite(thresh):
        return False, 0, 1.0, "IMPOSSIBLE_UNDER_CAP"
    log_win, _log_loss, log_thresh, _log_fut = _conservative_log_eprocess_constants(a, lam_f, fut_f)

    if _is_impossible_under_cap(md, log_win, log_thresh):
        return False, 0, 1.0, "IMPOSSIBLE_UNDER_CAP"

    m_win, m_loss = _parent_relative_bet_multipliers(lam_f)
    wealth = 1.0
    draws = 0
    chunk = 64
    while draws < md:
        k = min(chunk, md - draws)
        wins_c = rng.random(k) < p_f
        for i in range(k):
            wealth = _step_conservative_wealth(wealth, m_win if bool(wins_c[i]) else m_loss)
            step_num = draws + i + 1
            if wealth >= thresh:
                return True, step_num, min(wealth, sys.float_info.max), "ACCEPTED"
            if (fut_f > 0.0 and wealth <= fut_f) or wealth == 0.0:
                return False, step_num, wealth, "FUTILITY_STOP"
        draws += k
    return False, md, wealth, "BUDGET_EXHAUSTED"


class RootSybilMeter:
    """Thread-safe root-credential-bound monotonic slot meter immune to proposer-ID Sybil & RAM DoS.

    Uses injective, overflow-disjoint tagged namespaces (`'raw:<id>'` for UTF-8 byte length <= 256,
    `'sha256:<64hex>'` otherwise), strictly validated BEFORE mutating any slot counters.
    """

    OVERFLOW_KEY: str = "__overflow_proposers__"

    def __init__(self, root_credential: RootCredential, *, max_tracked_proposers: int = 10_000) -> None:
        if not isinstance(root_credential, RootCredential):
            raise TypeError(f"root_credential must be a RootCredential, got {type(root_credential).__name__}.")
        self._lock: threading.RLock = threading.RLock()
        self.root_id = root_credential.root_id
        self.max_tracked_proposers = require_strict_int(max_tracked_proposers, "max_tracked_proposers", min_value=1)
        self.branch_id: int = 0
        self._branch_slots: Dict[int, int] = {0: 0}
        self.global_proposals: int = 0
        self.proposer_counts: Dict[str, int] = {}

    @classmethod
    def _sanitize_proposer_id(cls, proposer_id: Any) -> str:
        raw_s = require_utf8_str(proposer_id, "proposer_id")
        raw_b = raw_s.encode("utf-8")
        # Bound by ASCII JSON-encoded byte length (<= 256) so 6x \uXXXX control-char expansion can never brick loads_strict_json!
        json_len = len(json.dumps(raw_s, ensure_ascii=True).encode("ascii"))
        if len(raw_b) > MAX_PROPOSER_ID_LEN or json_len > MAX_PROPOSER_ID_LEN:
            return f"sha256:{sha256_bytes(raw_b)}"
        return f"raw:{raw_s}"

    def next_slot(self, proposer_id: str = "default") -> Tuple[int, int, int]:
        """Validate proposer_id FIRST, then atomically allocate `(branch_id, slot_in_branch, global_t_1based)`."""
        pid = self._sanitize_proposer_id(proposer_id)
        with self._lock:
            slot = self._branch_slots.get(self.branch_id, 0)
            self._branch_slots[self.branch_id] = slot + 1
            self.global_proposals += 1
            if pid in self.proposer_counts or len(self.proposer_counts) < self.max_tracked_proposers:
                self.proposer_counts[pid] = self.proposer_counts.get(pid, 0) + 1
            else:
                self.proposer_counts[self.OVERFLOW_KEY] = self.proposer_counts.get(self.OVERFLOW_KEY, 0) + 1
            return self.branch_id, slot, self.global_proposals

    def advance_deletion_branch(self) -> int:
        """Move to the next V2 deletion branch (preserving lifetime FWER <= q with bounded branch RAM)."""
        with self._lock:
            self.branch_id += 1
            self._branch_slots[self.branch_id] = 0
            while len(self._branch_slots) > MAX_TRACKED_BRANCHES:
                oldest = min(self._branch_slots.keys())
                if oldest == self.branch_id:
                    break
                del self._branch_slots[oldest]
            return self.branch_id

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "root_id": self.root_id,
                "branch_id": int(self.branch_id),
                "branch_slots": {str(k): int(v) for k, v in sorted(self._branch_slots.items())},
                "global_proposals": int(self.global_proposals),
                "max_tracked_proposers": int(self.max_tracked_proposers),
                "proposer_counts": {str(k): int(v) for k, v in sorted(self.proposer_counts.items())},
            }

    @classmethod
    def from_dict(cls, root_credential: RootCredential, data: Dict[str, Any]) -> "RootSybilMeter":
        if not isinstance(data, dict):
            raise ValueError(f"RootSybilMeter payload must be a dict, got {type(data).__name__}.")
        stored_rid = data.get("root_id")
        if stored_rid != root_credential.root_id:
            raise ValueError(
                f"RootSybilMeter root_id mismatch: expected {root_credential.root_id!r}, got {stored_rid!r}."
            )
        max_tp = require_strict_int(data.get("max_tracked_proposers", 10_000), "max_tracked_proposers", min_value=1)
        branch_id = require_strict_int(data.get("branch_id"), "branch_id", min_value=0)
        global_props = require_strict_int(data.get("global_proposals"), "global_proposals", min_value=0)

        raw_bs = data.get("branch_slots")
        if not isinstance(raw_bs, dict) or not raw_bs:
            raise ValueError("RootSybilMeter.branch_slots must be a non-empty dict.")
        if len(raw_bs) > MAX_TRACKED_BRANCHES:
            raise ValueError(
                f"RootSybilMeter.branch_slots size {len(raw_bs)} exceeds MAX_TRACKED_BRANCHES={MAX_TRACKED_BRANCHES}."
            )
        parsed_bs: Dict[int, int] = {}
        for k, v in raw_bs.items():
            ks = require_utf8_str(k, "branch_slots.key", allow_empty=False)
            if not (ks.isascii() and ks.isdigit()) or (len(ks) > 1 and ks.startswith("0")):
                raise ValueError(f"Non-canonical branch_slots key: {ks!r}.")
            bk = int(ks)
            if ks != str(bk):
                raise ValueError(f"Non-canonical branch_slots key: {ks!r}.")
            if bk > branch_id:
                raise ValueError(f"branch_slots key {bk} exceeds active branch_id {branch_id}.")
            bv = require_strict_int(v, f"branch_slots[{ks}]", min_value=0)
            if bk in parsed_bs:
                raise ValueError(f"Duplicate canonical branch_slots key: {bk}.")
            parsed_bs[bk] = bv
        if branch_id not in parsed_bs:
            raise ValueError(f"Active branch_id {branch_id} missing from branch_slots.")
        if sum(parsed_bs.values()) > global_props:
            raise ValueError(
                f"Sum of branch_slots ({sum(parsed_bs.values())}) exceeds global_proposals ({global_props})."
            )

        raw_pc = data.get("proposer_counts")
        if not isinstance(raw_pc, dict):
            raise ValueError("RootSybilMeter.proposer_counts must be a dict.")
        if len(raw_pc) > max_tp + 1:
            raise ValueError(
                f"RootSybilMeter.proposer_counts size {len(raw_pc)} exceeds max_tracked_proposers + 1 ({max_tp + 1})."
            )
        parsed_pc: Dict[str, int] = {}
        for pk, pv in raw_pc.items():
            pks = require_utf8_str(pk, "proposer_counts.key", allow_empty=False)
            pvi = require_strict_int(pv, f"proposer_counts[{pks!r}]", min_value=0)
            parsed_pc[pks] = pvi
        if sum(parsed_pc.values()) != global_props:
            raise ValueError(
                f"Sum of proposer_counts ({sum(parsed_pc.values())}) != global_proposals ({global_props})."
            )

        meter = cls(root_credential, max_tracked_proposers=max_tp)
        meter.branch_id = branch_id
        meter._branch_slots = parsed_bs
        meter.global_proposals = global_props
        meter.proposer_counts = parsed_pc
        return meter


class EvidenceGate:
    """Unified Wall-3 Lifelong Evidence Gate supporting both revocable e-LOND and irrevocable V2 FWER.

    Hardening (Sprint 1C/1F):
      - Serialized via internal reentrant lock (`self._lock`, released during user `eval_fn` execution).
      - Tier-separated WAL schema domain (`evidence_gate:fdr_elond` vs `evidence_gate:fwer_v2`) so
        one tier's WAL/HWM can NEVER verify under or downgrade the other tier.
      - Strict `tx_counter == epoch` binding with pre-apply MAC validation before `state.bin` promotion.
      - Call-counting wrapper accounts for every executed draw even on mid-evaluation `eval_fn` crashes.
    """

    def __init__(
        self,
        root_credential: Optional[RootCredential] = None,
        *,
        tier: str = "fdr_elond",
        q: float = DEFAULT_Q_TARGET,
        lam: float = DEFAULT_BET_LAMBDA,
        futility_wealth: float = DEFAULT_FUTILITY_WEALTH,
        draw_multiplier: float = 5.5,
        fixed_max_draws: Optional[int] = None,
        gate_id: Optional[str] = None,
        wal_dir: Optional[Path | str] = None,
        external_anchor: Optional[ExternalAnchorBackend] = None,
        fail_closed_on_missing_anchor: Optional[bool] = None,
        _allow_existing_wal: bool = False,
    ) -> None:
        if tier not in _VALID_EVIDENCE_TIERS:
            raise ValueError(f"Unsupported evidence tier {tier!r}; expected 'fdr_elond' or 'fwer_v2'.")
        q_f = require_finite_float(q, "q", min_value=0.0, max_value=1.0, strict_min=True)
        lam_f = require_finite_float(
            lam,
            "lam",
            min_value=MIN_BET_LAMBDA,
            max_value=1.0,
            strict_min=False,
            strict_max=True,
        )
        fut_f = require_finite_float(futility_wealth, "futility_wealth", min_value=0.0)
        dm_f = require_finite_float(draw_multiplier, "draw_multiplier", min_value=1.0, max_value=MAX_DRAW_MULTIPLIER)
        fmd = (
            require_strict_int(fixed_max_draws, "fixed_max_draws", min_value=1)
            if fixed_max_draws is not None
            else None
        )
        resolved_gate_id = (
            require_utf8_str(gate_id, "gate_id", allow_empty=False, max_bytes=256)
            if gate_id is not None
            else secrets.token_hex(16)
        )
        if wal_dir is not None and not _allow_existing_wal:
            wp = Path(wal_dir)
            if any((wp / fn).exists() for fn in ("state.bin", "wal.log", "epoch.hwm")):
                raise ValueError(
                    "EVIDENCE_GATE_WAL_ALREADY_INITIALIZED: wal_dir already contains persisted state; "
                    "use EvidenceGate.load() to reopen without resetting alpha budgets."
                )
        self._lock: threading.RLock = threading.RLock()
        self.root_credential = root_credential or RootCredential.generate()
        self.tier = tier
        self.gate_id: str = resolved_gate_id
        # Bind BOTH tier AND gate_id into schema_domain so sibling same-tier gates can NEVER cross-authenticate!
        self._wal_schema_domain: str = f"evidence_gate:{self.tier}:{self.gate_id}"
        self.q = q_f
        self.lam = lam_f
        self.futility_wealth = fut_f
        self.draw_multiplier = dm_f
        self.fixed_max_draws: Optional[int] = fmd
        self.meter = RootSybilMeter(self.root_credential)
        self.oracle = VRFBlindedDrawOracle(
            self.root_credential,
            domain_tag=f"{self.tier}:{self.gate_id}",
        )
        self.total_discoveries: int = 0
        self.total_draws: int = 0
        self.verdict_history: List[EProcessVerdict] = []
        self._external_anchor: Optional[ExternalAnchorBackend] = external_anchor
        # Fail closed by default whenever an external monotonic anchor is attached (`W2-11-S04-F05`)
        self._fail_closed_on_missing_anchor: bool = (
            (external_anchor is not None)
            if fail_closed_on_missing_anchor is None
            else bool(fail_closed_on_missing_anchor)
        )
        self.wal: Optional[AtomicWALStore] = (
            AtomicWALStore(
                wal_dir,
                root_credential=self.root_credential,
                schema_domain=self._wal_schema_domain,
                external_anchor=external_anchor,
                fail_closed_on_missing_anchor=self._fail_closed_on_missing_anchor,
            )
            if wal_dir is not None
            else None
        )
        self._tx_counter: int = 0
        self._wal_indeterminate: bool = False

    def _check_not_indeterminate_locked(self) -> None:
        if self._wal_indeterminate:
            raise RuntimeError(
                "EVIDENCE_GATE_WAL_INDETERMINATE: a previous durable WAL write failed ambiguously; "
                "reload EvidenceGate.load() from disk before issuing further evaluations."
            )

    def _reconcile_from_wal_after_write_error_locked(self) -> None:
        """After any durable WAL write failure, reconcile full state from disk or fence fail-closed!
        NEVER fast-forward `_tx_counter` while leaving `meter` stale in RAM."""
        if self.wal is None:
            return
        try:
            recovered = EvidenceGate.load(
                self.wal.work_dir,
                root_credential=self.root_credential,
                expected_tier=self.tier,
                expected_gate_id=self.gate_id,
                external_anchor=self._external_anchor,
                fail_closed_on_missing_anchor=self._fail_closed_on_missing_anchor,
            )
            self.meter = recovered.meter
            self.total_discoveries = int(recovered.total_discoveries)
            self.total_draws = int(recovered.total_draws)
            self.verdict_history = list(recovered.verdict_history)
            self._tx_counter = int(recovered._tx_counter)
            self._wal_indeterminate = False
        except Exception:
            self._wal_indeterminate = True

    def _append_verdict_locked(self, verdict: EProcessVerdict) -> None:
        self.verdict_history.append(verdict)
        if len(self.verdict_history) > MAX_VERDICT_HISTORY:
            del self.verdict_history[: len(self.verdict_history) - MAX_VERDICT_HISTORY]

    def _compute_default_budget_locked(self, alpha: float) -> int:
        if self.fixed_max_draws is not None:
            return int(self.fixed_max_draws)
        if alpha <= 0.0:
            return 0
        log_b = math.nextafter(math.log1p(self.lam), -math.inf)
        log_inv_a = -math.log(alpha)
        min_needed = max(1, int(math.ceil(log_inv_a / log_b)))
        scaled = math.ceil(self.draw_multiplier * float(min_needed))
        return max(min_needed + 4, int(scaled))

    def next_alpha_and_budget(self, proposer_id: str = "default") -> Tuple[int, int, float, int]:
        with self._lock:
            self._check_not_indeterminate_locked()
            branch_id, slot_i, global_t = self.meter.next_slot(proposer_id=proposer_id)
            if self.tier == "fwer_v2":
                alpha = v2_branch_alpha(self.q, slot_i=slot_i, branch_b=branch_id)
            else:
                alpha = min(1.0, self.q * elond_beta(global_t) * float(self.total_discoveries + 1))
            max_draws = self._compute_default_budget_locked(alpha)
            return branch_id, slot_i, alpha, max_draws

    def evaluate_candidate(
        self,
        artifact_bytes: bytes,
        eval_fn: Callable[[np.random.Generator, int], int],
        *,
        proposer_id: str = "default",
        max_draws: Optional[int] = None,
    ) -> EProcessVerdict:
        """Commit-Before-Reveal Ville e-process evaluation (`Seven.ville_tree`, kills FWER exception grinding!)."""
        if not isinstance(artifact_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(f"artifact_bytes must be bytes-like, got {type(artifact_bytes).__name__}.")
        if not callable(eval_fn):
            raise TypeError("eval_fn must be callable.")
        resolved_override: Optional[int] = (
            require_strict_int(max_draws, "max_draws", min_value=0) if max_draws is not None else None
        )
        # Validate proposer_id upfront BEFORE mutating any state
        RootSybilMeter._sanitize_proposer_id(proposer_id)
        commit_sha = self.oracle.commit_candidate(bytes(artifact_bytes))

        # COMMIT-BEFORE-REVEAL under lock: burn & persist the alpha slot BEFORE deriving VRF RNG!
        with self._lock:
            branch_id, slot_i, alpha, default_budget = self.next_alpha_and_budget(proposer_id=proposer_id)
            budget = default_budget if resolved_override is None else resolved_override
            if self.wal is not None:
                self._persist_locked(wal_dir=None)
            vrf_digest = self.oracle.derive_vrf_digest(commit_sha, slot_i, branch_id)
            rng = self.oracle.derive_draw_rng(commit_sha, slot_i, branch_id)

        # Execute user eval_fn STRICTLY OUTSIDE self._lock with exact call-count accounting!
        calls_executed = [0]

        def _counted_outcome(step: int) -> int:
            calls_executed[0] += 1
            return eval_fn(rng, step)

        try:
            accepted, draws_used, final_wealth, reason = run_sequential_eprocess_outcomes(
                _counted_outcome,
                alpha=alpha,
                max_draws=budget,
                lam=self.lam,
                futility_wealth=self.futility_wealth,
            )
        except Exception:
            used_before_err = int(calls_executed[0])
            err_verdict = EProcessVerdict(
                accepted=False,
                draws_used=used_before_err,
                final_wealth=0.0,
                alpha_spent=alpha,
                wealth_threshold=_safe_wealth_threshold(alpha),
                stopped_reason="REJECTED_ERROR",
                root_slot=slot_i,
                branch_id=branch_id,
                candidate_sha256=commit_sha,
                vrf_digest=vrf_digest,
                tier=self.tier,
            )
            with self._lock:
                self.total_draws += used_before_err
                self._append_verdict_locked(err_verdict)
                if self.wal is not None:
                    self._persist_locked(wal_dir=None)
            raise

        verdict = EProcessVerdict(
            accepted=accepted,
            draws_used=draws_used,
            final_wealth=final_wealth,
            alpha_spent=alpha,
            wealth_threshold=_safe_wealth_threshold(alpha),
            stopped_reason=reason,
            root_slot=slot_i,
            branch_id=branch_id,
            candidate_sha256=commit_sha,
            vrf_digest=vrf_digest,
            tier=self.tier,
        )
        with self._lock:
            if accepted:
                self.total_discoveries += 1
            self.total_draws += draws_used
            self._append_verdict_locked(verdict)
            if self.wal is not None:
                self._persist_locked(wal_dir=None)
        return verdict

    def evaluate_bernoulli_candidate(
        self,
        artifact_bytes: bytes,
        p_true: float,
        *,
        proposer_id: str = "default",
        max_draws: Optional[int] = None,
    ) -> EProcessVerdict:
        """Fast vectorized commit-before-reveal evaluation against ground-truth Bernoulli `p_true`."""
        if not isinstance(artifact_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(f"artifact_bytes must be bytes-like, got {type(artifact_bytes).__name__}.")
        p_f = require_finite_float(p_true, "p_true", min_value=0.0, max_value=1.0)
        resolved_override: Optional[int] = (
            require_strict_int(max_draws, "max_draws", min_value=0) if max_draws is not None else None
        )
        RootSybilMeter._sanitize_proposer_id(proposer_id)
        commit_sha = self.oracle.commit_candidate(bytes(artifact_bytes))

        with self._lock:
            branch_id, slot_i, alpha, default_budget = self.next_alpha_and_budget(proposer_id=proposer_id)
            budget = default_budget if resolved_override is None else resolved_override
            if self.wal is not None:
                self._persist_locked(wal_dir=None)
            vrf_digest = self.oracle.derive_vrf_digest(commit_sha, slot_i, branch_id)
            rng = self.oracle.derive_draw_rng(commit_sha, slot_i, branch_id)

        try:
            accepted, draws_used, final_wealth, reason = run_sequential_eprocess_bernoulli(
                p_true=p_f,
                alpha=alpha,
                max_draws=budget,
                rng=rng,
                lam=self.lam,
                futility_wealth=self.futility_wealth,
            )
        except Exception:
            err_verdict = EProcessVerdict(
                accepted=False,
                draws_used=0,
                final_wealth=0.0,
                alpha_spent=alpha,
                wealth_threshold=_safe_wealth_threshold(alpha),
                stopped_reason="REJECTED_ERROR",
                root_slot=slot_i,
                branch_id=branch_id,
                candidate_sha256=commit_sha,
                vrf_digest=vrf_digest,
                tier=self.tier,
            )
            with self._lock:
                self._append_verdict_locked(err_verdict)
                if self.wal is not None:
                    self._persist_locked(wal_dir=None)
            raise

        verdict = EProcessVerdict(
            accepted=accepted,
            draws_used=draws_used,
            final_wealth=final_wealth,
            alpha_spent=alpha,
            wealth_threshold=_safe_wealth_threshold(alpha),
            stopped_reason=reason,
            root_slot=slot_i,
            branch_id=branch_id,
            candidate_sha256=commit_sha,
            vrf_digest=vrf_digest,
            tier=self.tier,
        )
        with self._lock:
            if accepted:
                self.total_discoveries += 1
            self.total_draws += draws_used
            self._append_verdict_locked(verdict)
            if self.wal is not None:
                self._persist_locked(wal_dir=None)
        return verdict

    def advance_deletion_branch(self) -> int:
        with self._lock:
            self._check_not_indeterminate_locked()
            b = self.meter.advance_deletion_branch()
            if self.wal is not None:
                self._persist_locked(wal_dir=None)
            return b

    def serialize_state(self, *, tx_counter_override: Optional[int] = None) -> bytes:
        with self._lock:
            self._check_not_indeterminate_locked()
            tx_val = int(self._tx_counter) if tx_counter_override is None else int(tx_counter_override)
            unsigned = {
                "schema_domain": self._wal_schema_domain,
                "root_id": self.root_credential.root_id,
                "root_fingerprint": self.root_credential.public_key_fingerprint(),
                "gate_id": self.gate_id,
                "tier": self.tier,
                "q": self.q,
                "lam": self.lam,
                "futility_wealth": self.futility_wealth,
                "draw_multiplier": self.draw_multiplier,
                "fixed_max_draws": self.fixed_max_draws,
                "meter": self.meter.to_dict(),
                "total_discoveries": int(self.total_discoveries),
                "total_draws": int(self.total_draws),
                "verdict_history": [v.to_dict() for v in self.verdict_history[-MAX_VERDICT_HISTORY:]],
                "tx_counter": tx_val,
            }
            unsigned_bytes = canonical_json_bytes(unsigned)
            payload = dict(unsigned)
            payload["state_mac"] = self.root_credential.sign_domain_state(self._wal_schema_domain, unsigned_bytes)
            return canonical_json_bytes(payload)

    def _persist_locked(self, wal_dir: Optional[Path | str] = None) -> str:
        self._check_not_indeterminate_locked()
        is_external = (
            wal_dir is not None
            and self.wal is not None
            and _canonical_dir_key(Path(wal_dir)) != _canonical_dir_key(self.wal.work_dir)
        )
        if wal_dir is None or (self.wal is not None and not is_external):
            # Reuse primary WAL handle so external_anchor & fail_closed_on_missing_anchor are preserved (`W2-11-S04-F05`)
            store = self.wal
        else:
            store = AtomicWALStore(
                wal_dir,
                root_credential=self.root_credential,
                schema_domain=self._wal_schema_domain,
                external_anchor=(None if is_external else self._external_anchor),
                fail_closed_on_missing_anchor=(False if is_external else self._fail_closed_on_missing_anchor),
            )
        if store is None:
            raise ValueError("No wal_dir configured on EvidenceGate.")

        if is_external:
            export_tx = max(1, int(self._tx_counter))
            img = AtomicWALStore.encode_image(
                epoch=export_tx,
                payload=self.serialize_state(tx_counter_override=export_tx),
                root_credential=self.root_credential,
                schema_domain=self._wal_schema_domain,
            )
            return store.commit_image(tx_id=export_tx, image_bytes=img)

        next_tx = int(self._tx_counter) + 1
        img = AtomicWALStore.encode_image(
            epoch=next_tx,
            payload=self.serialize_state(tx_counter_override=next_tx),
            root_credential=self.root_credential,
            schema_domain=self._wal_schema_domain,
        )
        try:
            digest = store.commit_image(tx_id=next_tx, image_bytes=img)
        except Exception:
            # Reconcile full state from disk or fence fail-closed (kills 2-call alpha rollback W06-A36-R2-F01!)
            self._reconcile_from_wal_after_write_error_locked()
            raise
        self._tx_counter = next_tx
        return digest

    def persist(self, wal_dir: Optional[Path | str] = None) -> str:
        with self._lock:
            return self._persist_locked(wal_dir=wal_dir)

    @staticmethod
    def _parse_domain_parts(domain: str) -> Optional[Tuple[str, str]]:
        """Parse `'evidence_gate:<tier>:<gate_id>'` -> `(tier, gate_id)`."""
        parts = domain.split(":", 2)
        if len(parts) != 3 or parts[0] != "evidence_gate":
            return None
        tier_s, gid_s = parts[1], parts[2]
        if tier_s not in _VALID_EVIDENCE_TIERS or not gid_s:
            return None
        return tier_s, gid_s

    @staticmethod
    def _extract_raw_domain_from_frame(raw: bytes) -> Optional[str]:
        if raw.startswith(HWM_V2_MAGIC):
            hdr_len = len(HWM_V2_MAGIC) + 21
            if len(raw) < hdr_len + 32:
                return None
            _auth, _s, _c, dom_len, _tip_len = struct.unpack("<BQQHH", raw[len(HWM_V2_MAGIC) : hdr_len])
            if hdr_len + dom_len > len(raw) - 32:
                return None
            try:
                return raw[hdr_len : hdr_len + dom_len].decode("utf-8")
            except UnicodeDecodeError:
                return None
        if raw.startswith(WAL_V2_MAGIC) or raw.startswith(IMG_V2_MAGIC):
            hdr_len = 8 + 15
            if len(raw) < hdr_len + 64:
                return None
            _auth, _ep, dom_len, _plen = struct.unpack("<BQHI", raw[8:hdr_len])
            if hdr_len + dom_len > len(raw) - 64:
                return None
            try:
                return raw[hdr_len : hdr_len + dom_len].decode("utf-8")
            except UnicodeDecodeError:
                return None
        return None

    @staticmethod
    def _validate_persisted_payload(
        epoch: int,
        payload_bytes: bytes,
        root_credential: RootCredential,
        expected_domain: str,
    ) -> Dict[str, Any]:
        data = loads_strict_json(payload_bytes)
        if not isinstance(data, dict):
            raise ValueError("EvidenceGate WAL payload must be a JSON object.")
        got_dom = data.get("schema_domain")
        if got_dom != expected_domain:
            raise ValueError(
                f"EVIDENCE_GATE_SCHEMA_MISMATCH: expected {expected_domain!r}, got {got_dom!r}."
            )
        parsed_dom = EvidenceGate._parse_domain_parts(expected_domain)
        if parsed_dom is None:
            raise ValueError(f"Malformed EvidenceGate schema_domain: {expected_domain!r}.")
        expected_tier, expected_gid = parsed_dom
        if data.get("tier") != expected_tier:
            raise ValueError(
                f"EVIDENCE_GATE_TIER_MISMATCH: payload tier {data.get('tier')!r} != domain tier {expected_tier!r}."
            )
        if data.get("gate_id") != expected_gid:
            raise ValueError(
                f"EVIDENCE_GATE_ID_MISMATCH: payload gate_id {data.get('gate_id')!r} != domain gate_id {expected_gid!r}."
            )
        if data.get("root_id") != root_credential.root_id or not _safe_compare_hex(
            root_credential.public_key_fingerprint(), data.get("root_fingerprint"), expected_len=64
        ):
            raise ValueError("ROOT_CREDENTIAL_MISMATCH on EvidenceGate WAL recovery.")
        state_mac = data.get("state_mac")
        unsigned_data = {k: v for k, v in data.items() if k != "state_mac"}
        if not root_credential.verify_domain_state(
            expected_domain, canonical_json_bytes(unsigned_data), state_mac
        ):
            raise ValueError("EVIDENCE_GATE_STATE_MAC_INVALID: persisted EvidenceGate failed HMAC verification.")
        tx_val = require_strict_int(data.get("tx_counter"), "tx_counter", min_value=1)
        if tx_val != int(epoch):
            raise ValueError(
                f"TX_EPOCH_DESYNC: EvidenceGate authenticated tx_counter ({tx_val}) != WAL epoch ({epoch})."
            )
        return data

    @classmethod
    def _detect_authenticated_domain(
        cls,
        work_p: Path,
        root_credential: RootCredential,
    ) -> Optional[Tuple[str, str, str]]:
        """Identify the unique authenticated `(schema_domain, tier, gate_id)` in `work_p`,
        strictly prioritizing `epoch.hwm` -> `wal.log` -> (reject bare `state.bin` without HWM/WAL!)."""
        hwm_p = work_p / "epoch.hwm"
        wal_p = work_p / "wal.log"
        if hwm_p.exists():
            raw = AtomicWALStore._read_bytes_safe(hwm_p)
            dom = cls._extract_raw_domain_from_frame(raw)
            if dom is None:
                return None
            parts = cls._parse_domain_parts(dom)
            if parts is None:
                return None
            if (
                AtomicWALStore.decode_hwm_anchor(raw, root_credential=root_credential, schema_domain=dom)
                is not None
            ):
                return dom, parts[0], parts[1]
            return None
        if wal_p.exists():
            raw = AtomicWALStore._read_bytes_safe(wal_p)
            dom = cls._extract_raw_domain_from_frame(raw)
            if dom is None:
                return None
            parts = cls._parse_domain_parts(dom)
            if parts is None:
                return None
            if (
                AtomicWALStore.parse_valid_wal_with_tx(raw, root_credential=root_credential, schema_domain=dom)
                is not None
            ):
                return dom, parts[0], parts[1]
            return None
        # Bare state.bin with BOTH epoch.hwm and wal.log absent is unreachable in any benign crash -> FAIL CLOSED!
        return None

    @classmethod
    def load(
        cls,
        wal_dir: Path | str,
        root_credential: RootCredential,
        *,
        expected_tier: Optional[str] = None,
        expected_gate_id: Optional[str] = None,
        external_anchor: Optional[ExternalAnchorBackend] = None,
        fail_closed_on_missing_anchor: Optional[bool] = None,
    ) -> "EvidenceGate":
        """Recover a persisted, tier- and gate_id-bound, root-HMAC-authenticated `EvidenceGate`."""
        if root_credential is None:
            raise ValueError("EvidenceGate.load requires the matching RootCredential.")
        eff_fail_closed = (
            (external_anchor is not None)
            if fail_closed_on_missing_anchor is None
            else bool(fail_closed_on_missing_anchor)
        )
        if expected_tier is not None and expected_tier not in _VALID_EVIDENCE_TIERS:
            raise ValueError(f"Unsupported expected_tier {expected_tier!r}; expected 'fdr_elond' or 'fwer_v2'.")
        if expected_gate_id is not None:
            expected_gate_id = require_utf8_str(expected_gate_id, "expected_gate_id", allow_empty=False, max_bytes=256)

        work_p = Path(wal_dir)
        has_any_files = any((work_p / fname).exists() for fname in ("state.bin", "wal.log", "epoch.hwm"))
        if not has_any_files:
            if external_anchor is not None:
                # Fail closed on whole-dir wipe if external anchor records a committed epoch (`B06-F01`)!
                if expected_gate_id is not None:
                    candidate_tiers = (expected_tier,) if expected_tier is not None else _VALID_EVIDENCE_TIERS
                    for cand_tier in candidate_tiers:
                        probe_dom = f"evidence_gate:{cand_tier}:{expected_gate_id}"
                        probe_store = AtomicWALStore(
                            wal_dir,
                            root_credential=root_credential,
                            schema_domain=probe_dom,
                            external_anchor=external_anchor,
                            fail_closed_on_missing_anchor=eff_fail_closed,
                        )
                        if external_anchor.read_anchor(probe_store._store_key) is not None:
                            raise ValueError(
                                f"EXTERNAL_ANCHOR_WIPE_DETECTED: WAL directory is empty while external anchor "
                                f"exists for tier={cand_tier!r}, gate_id={expected_gate_id!r}."
                            )
                elif eff_fail_closed:
                    raise ValueError(
                        "EXTERNAL_ANCHOR_WIPE_UNVERIFIABLE: expected_gate_id is required when wal_dir is empty "
                        "under fail_closed_on_missing_anchor=True."
                    )
            return cls(
                root_credential=root_credential,
                tier=expected_tier or "fdr_elond",
                gate_id=expected_gate_id,
                wal_dir=wal_dir,
                external_anchor=external_anchor,
                fail_closed_on_missing_anchor=eff_fail_closed,
            )

        if expected_tier is not None and expected_gate_id is not None:
            resolved_tier = expected_tier
            resolved_gid = expected_gate_id
            expected_domain = f"evidence_gate:{resolved_tier}:{resolved_gid}"
        else:
            detected = cls._detect_authenticated_domain(work_p, root_credential)
            if detected is None:
                raise ValueError(
                    "CORRUPTED_OR_UNAUTHENTICATED_EVIDENCE_GATE: existing WAL files failed "
                    "tier/gate_id-separated RootCredential authentication or are missing epoch.hwm; "
                    "refusing to reset alpha budgets."
                )
            expected_domain, resolved_tier, resolved_gid = detected
            if expected_tier is not None and resolved_tier != expected_tier:
                raise ValueError(
                    f"EVIDENCE_GATE_TIER_MISMATCH: expected tier {expected_tier!r}, authenticated {resolved_tier!r}."
                )
            if expected_gate_id is not None and resolved_gid != expected_gate_id:
                raise ValueError(
                    f"EVIDENCE_GATE_ID_MISMATCH: expected gate_id {expected_gate_id!r}, authenticated {resolved_gid!r}."
                )

        store = AtomicWALStore(
            wal_dir,
            root_credential=root_credential,
            schema_domain=expected_domain,
            external_anchor=external_anchor,
            fail_closed_on_missing_anchor=eff_fail_closed,
        )

        def _pre_apply(ep: int, pay: bytes) -> str:
            cls._validate_persisted_payload(ep, pay, root_credential, expected_domain)
            return ""

        with store._exclusive_store_lock():
            img = store._recover_locked(pre_apply_validator=_pre_apply)
            if img is None:
                raise ValueError(
                    "CORRUPTED_OR_MISSING_EVIDENCE_GATE_STATE: state.bin is missing, stale, or failed "
                    "integrity verification below authenticated epoch.hwm; refusing to reset alpha budgets."
                )
            decoded = store._decode_image_for_store(img)
            if decoded is None:
                raise ValueError("Corrupted EvidenceGate WAL image detected.")
            epoch, payload_bytes = decoded
            data = cls._validate_persisted_payload(epoch, payload_bytes, root_credential, expected_domain)

            total_disc = require_strict_int(data.get("total_discoveries"), "total_discoveries", min_value=0)
            total_dr = require_strict_int(data.get("total_draws"), "total_draws", min_value=0)
            raw_vh = data.get("verdict_history")
            if not isinstance(raw_vh, list):
                raise ValueError("EvidenceGate.verdict_history must be a list.")
            if len(raw_vh) > MAX_VERDICT_HISTORY:
                raise ValueError(
                    f"EvidenceGate.verdict_history length {len(raw_vh)} exceeds MAX_VERDICT_HISTORY={MAX_VERDICT_HISTORY}."
                )
            parsed_vh = [EProcessVerdict.from_dict(v) for v in raw_vh]
            meter = RootSybilMeter.from_dict(root_credential, data.get("meter"))
            if total_disc > meter.global_proposals:
                raise ValueError(
                    f"EvidenceGate total_discoveries ({total_disc}) exceeds meter.global_proposals ({meter.global_proposals})."
                )

            gate = cls(
                root_credential=root_credential,
                tier=resolved_tier,
                q=require_finite_float(data.get("q"), "q", min_value=0.0, max_value=1.0, strict_min=True),
                lam=require_finite_float(data.get("lam"), "lam", min_value=MIN_BET_LAMBDA, max_value=1.0, strict_max=True),
                futility_wealth=require_finite_float(data.get("futility_wealth"), "futility_wealth", min_value=0.0),
                draw_multiplier=require_finite_float(
                    data.get("draw_multiplier"), "draw_multiplier", min_value=1.0, max_value=MAX_DRAW_MULTIPLIER
                ),
                fixed_max_draws=(
                    require_strict_int(data["fixed_max_draws"], "fixed_max_draws", min_value=1)
                    if data.get("fixed_max_draws") is not None
                    else None
                ),
                gate_id=resolved_gid,
                wal_dir=wal_dir,
                external_anchor=external_anchor,
                fail_closed_on_missing_anchor=eff_fail_closed,
                _allow_existing_wal=True,
            )
            gate.meter = meter
            gate.total_discoveries = total_disc
            gate.total_draws = total_dr
            gate.verdict_history = parsed_vh
            gate._tx_counter = int(epoch)
            return gate
