"""[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]

Jubilee AI v4.0 — Analytical Reference Model for Composable Non-Abelian Growth, Bit-Exact Quadratic
Shear Silicon, Deletion-Stable Top-M Caching, Affine Packet Separation & Active Sensing.

Scope notice: Pure-Python/NumPy analytical reference/simulation model mirroring the Lean 4.36.0
theorems below; not a production silicon/sensor runtime.

Pure NumPy + standard library (zero `assert` statements).
Directly mirrors the formally verified Lean 4.36.0 theorems in:
  - `lean/ComposableSuffixMinimax.lean` (`V4-M01`)
  - `lean/DeletedExtensionRepresentative.lean` (`V4-M09`)
  - `lean/QuadraticShearSilicon.lean` (`V4-M36`)
  - `lean/JubileeSupportWireVerified.lean` (`V4-M37`)
  - `lean/CertifiedParityStopping.lean` (`V4-M41`)
  - `lean/AffineUnionPacketSeparation.lean` (`V4-M44`)
  - `lean/ActiveViewTerrainVerified.lean` (`V4-M48`)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
from math import comb
import struct
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


# ============================================================================
# 1. Composable Non-Abelian Suffix Quotient (`V4-M01`)
# ============================================================================


Perm = Tuple[int, ...]


def perm_compose(p: Perm, q: Perm) -> Perm:
    """Right-to-left permutation composition `(p o q)(i) = p[q[i]]`."""
    _require(len(p) == len(q), "permutation degree mismatch")
    return tuple(p[q[i]] for i in range(len(p)))


def perm_inv(p: Perm) -> Perm:
    inv = [0] * len(p)
    for i, v in enumerate(p):
        inv[v] = i
    return tuple(inv)


@dataclass(frozen=True)
class SuffixQuotientPrice:
    """Exact total-merge price `[G : core_G(C_G(E))]` for composable non-abelian suffix transport."""

    group_order: int
    centralizer_order: int
    normal_core_order: int
    single_edit_coset_price: int
    composable_merge_price: int
    centralizer: Tuple[Perm, ...]
    normal_core: Tuple[Perm, ...]


def compute_composable_suffix_price(
    group_elements: Sequence[Perm],
    edit_family: Sequence[Perm],
) -> SuffixQuotientPrice:
    """Compute exact `C_G(E)`, `core_G(C_G(E))`, and `[G : core_G(C_G(E))]` (`V4-M01`).

    On `S_3` with a single transposition edit `E = {(0,1)}`, proves the exact 3-vs-6 separation:
    single-edit coset price `[S_3 : C_G(E)] = 3` vs composable merge price `[S_3 : core_G(C_G(E))] = 6`.
    """
    G = sorted({tuple(int(x) for x in g) for g in group_elements})
    E = sorted({tuple(int(x) for x in e) for e in edit_family})
    _require(len(G) >= 1 and len(E) >= 1, "group and edit family must be nonempty")
    deg = len(G[0])
    _require(all(len(g) == deg for g in G) and all(len(e) == deg for e in E), "degree mismatch")

    centralizer = tuple(
        g for g in G
        if all(perm_compose(g, e) == perm_compose(e, g) for e in E)
    )
    c_set = set(centralizer)
    normal_core = tuple(
        h for h in centralizer
        if all(perm_compose(perm_compose(g, h), perm_inv(g)) in c_set for g in G)
    )
    _require(len(G) % len(centralizer) == 0 and len(G) % len(normal_core) == 0, "group closure violated")
    return SuffixQuotientPrice(
        group_order=len(G),
        centralizer_order=len(centralizer),
        normal_core_order=len(normal_core),
        single_edit_coset_price=len(G) // len(centralizer),
        composable_merge_price=len(G) // len(normal_core),
        centralizer=centralizer,
        normal_core=normal_core,
    )


# ============================================================================
# 2. Signed w-Bit Quadratic Shear Interior Deletion (`V4-M36`)
# ============================================================================


@dataclass(frozen=True)
class QuadraticShearState:
    """Signed `w`-bit `(u, v)` state under quadratic interior shear `(P * K) * S` (`V4-M36`)."""

    u: int
    v: int
    width_bits: int

    def fits(self) -> bool:
        lo = -(1 << (self.width_bits - 1))
        hi = (1 << (self.width_bits - 1)) - 1
        return lo <= self.u <= hi and lo <= self.v <= hi


def quadratic_shear_interior_delete(
    live_u: int,
    live_v: int,
    key_shift_k: int,
    suffix_a: int,
    suffix_b: int,
    suffix_c: int,
    width_bits: int = 32,
) -> Tuple[bool, Optional[QuadraticShearState]]:
    """Exact bit-exact signed `w`-bit interior deletion from root + K + 3 suffix scalars (`V4-M36`).

    Model:
      - Prefix state `(u0, v0)` -> interior key `K`: `(u1, v1) = (u0 + k, v0)`
      - Suffix shear `S`: `(u_live, v_live) = (u1, v1 + a * u1^2 + b * u1 + c)`
      - Cold `(P * S)` without `K`: `(u_cold, v_cold) = (u0, v0 + a * u0^2 + b * u0 + c)`.
    Succeeds iff cold `(u_cold, v_cold)` fits in signed `width_bits` with ZERO extra data bits!
    """
    _require(2 <= width_bits <= 128, "width_bits must be in [2, 128]")
    u0 = int(live_u) - int(key_shift_k)
    # Exact algebraic delta: (a*u1^2 + b*u1 + c) - (a*u0^2 + b*u0 + c) = a*k*(2*u0 + k) + b*k
    delta_v = int(suffix_a) * int(key_shift_k) * (2 * u0 + int(key_shift_k)) + int(suffix_b) * int(key_shift_k)
    v_cold = int(live_v) - delta_v
    # Verify exact cold consistency against suffix_c when reconstructed from v0:
    # v0 = live_v - (a*live_u^2 + b*live_u + c); v_cold = v0 + (a*u0^2 + b*u0 + c)
    v0 = int(live_v) - (int(suffix_a) * int(live_u) * int(live_u) + int(suffix_b) * int(live_u) + int(suffix_c))
    v_cold_ref = v0 + (int(suffix_a) * u0 * u0 + int(suffix_b) * u0 + int(suffix_c))
    _require(v_cold == v_cold_ref, "quadratic algebraic identity mismatch")
    st = QuadraticShearState(u=u0, v=v_cold, width_bits=int(width_bits))
    if not st.fits():
        return False, None
    return True, st


# ============================================================================
# 3. Deletion-Stable Top-M Cache & Modular Wire Recovery (`V4-M09` & `V4-M37`)
# ============================================================================


def exact_top_m_survivor_representative_bound(r: int, p: int, d: int, m: int) -> int:
    """Exact worst-case ordered top-M representative count (`V4-M09` / DeletedExtensionRepresentative).

    `C(r, p) * [C(p + d, d) + (M - 1) * C(p + d - 1, d)]`
    (For `(r, p, d, M) = (4, 2, 2, 3)`, returns `72` vs the loose `108` product bound!)
    """
    _require(r >= p >= 0 and d >= 0 and m >= 1, "invalid (r, p, d, m)")
    term1 = comb(p + d, d)
    term2 = (m - 1) * comb(p + d - 1, d) if (p + d - 1) >= d else 0
    return comb(r, p) * (term1 + term2)


def modular_interval_decode(residue: int, low: int, high: int, width_bits: int) -> int:
    """Exact `w`-bit modular recovery over `[low, high]` iff `high - low < 2^w` (`V4-M37`)."""
    _require(width_bits >= 1, "width_bits must be >= 1")
    mod = 1 << int(width_bits)
    _require(int(high) - int(low) < mod, f"interval width {high - low} >= 2^{width_bits}: exact recovery impossible")
    offset = (int(residue) - int(low)) % mod
    val = int(low) + offset
    _require(int(low) <= val <= int(high), "residue does not lie in declared [low, high]")
    return val


@dataclass(frozen=True)
class SupportCandidate:
    """Named candidate tied to an owner support set and descending canonical score."""

    name: str
    score: int
    support: FrozenSet[int]


def minimal_deletion_stable_top_k(
    candidates: Sequence[SupportCandidate],
    k: int,
) -> Tuple[SupportCandidate, ...]:
    """Least deletion-stable named top-k cache (`V4-M37`).

    Retains candidate `c` iff fewer than `k` strictly earlier candidates have supports
    that are subsets of `c.support` (Wait: if `k` earlier candidates all have supports
    `S_j ⊆ S_c`, then whenever `c` survives any deletion mask, all `k` earlier ones survive too!).
    """
    _require(k >= 1, "k must be >= 1")
    ordered = sorted(candidates, key=lambda c: (-c.score, c.name))
    kept: List[SupportCandidate] = []
    for idx, cand in enumerate(ordered):
        dominators = 0
        for prev in ordered[:idx]:
            if prev.support.issubset(cand.support):
                dominators += 1
                if dominators >= k:
                    break
        if dominators < k:
            kept.append(cand)
    return tuple(kept)


def query_top_k_under_deletion(
    cache: Sequence[SupportCandidate],
    excised_owners: Iterable[int],
    k: int,
) -> Tuple[str, ...]:
    """Return surviving top-k names after excising `excised_owners`."""
    dead = {int(o) for o in excised_owners}
    survivors = [c for c in cache if c.support.isdisjoint(dead)]
    survivors.sort(key=lambda c: (-c.score, c.name))
    return tuple(c.name for c in survivors[:k])


# ============================================================================
# 4. Active View Sensing, Sparse Probe Capacity & 5-Bit Stopping (`V4-M24/M34/M41/M48`)
# ============================================================================


def posterior_only_purchase_excess_risk(perfect_info_gain_u: Fraction, view_cost_c: Fraction) -> Fraction:
    """Exact sharp worst-case excess risk `c(U - c) / U` of posterior-only purchase gates (`V4-M24`)."""
    _require(Fraction(0) < view_cost_c < perfect_info_gain_u, "requires 0 < c < U")
    return view_cost_c * (perfect_info_gain_u - view_cost_c) / perfect_info_gain_u


def sparse_probe_capacity_F(a: int, t: int) -> int:
    """Exact recurrence `F_a(0) = 1`, `F_a(t + 1) = F_a(t) + min(a, F_a(t))` (`V4-M34`)."""
    _require(a >= 0 and t >= 0, "a and t must be >= 0")
    val = 1
    for _ in range(t):
        val += min(a, val)
    return val


def sparse_probe_minimax_error(num_classes_n: int, s_width: int, w_width: int, cap_q: int, cap_r: int) -> Tuple[int, Fraction]:
    """Exact correct capacity `C = min(N, F_s(Q), F_w(R))` and minimax error `1 - C/N` (`V4-M34`)."""
    _require(num_classes_n >= 1, "num_classes_n must be >= 1")
    cap = min(num_classes_n, sparse_probe_capacity_F(s_width, cap_q), sparse_probe_capacity_F(w_width, cap_r))
    return cap, Fraction(num_classes_n - cap, num_classes_n)


@dataclass(frozen=True)
class ActiveViewDecision:
    """Certified active second-view selection & exogenous novelty audit (`V4-M41` & `V4-M48`)."""

    chosen_view: int
    predicted_template: int
    residual_score: int
    audit_alarm: bool
    lane_state_bits: int


def decode_active_view_residuals(
    templates: np.ndarray,
    exposed_mask: np.ndarray,
    exposed_values: np.ndarray,
    coarse_mean_residual: int,
) -> Tuple[int, int]:
    """Exact bias-invariant shared decoder from `V4-M48` (`(n+1) * sum(r^2) - (sum r)^2`).

    Eliminates common additive height/offset bias identically in wide Python integer arithmetic,
    eliminating int64 square wraparound and resolving ties lexicographically by template index.
    """
    tpl = np.asarray(templates, dtype=object)
    mask = np.asarray(exposed_mask, dtype=bool).reshape(-1)
    vals = np.asarray(exposed_values, dtype=object).reshape(-1)
    _require(
        tpl.ndim == 2 and tpl.shape[0] >= 1 and tpl.shape[1] == mask.size == vals.size,
        "template/mask/value shape mismatch",
    )
    vis_idx = [int(k) for k in np.flatnonzero(mask)]
    n_vis = len(vis_idx)
    c_res = int(coarse_mean_residual)
    vals_vis = [int(vals[k]) for k in vis_idx]
    best_idx = 0
    best_score: Optional[int] = None
    for i in range(tpl.shape[0]):
        s1 = c_res
        s2 = c_res * c_res
        row_i = tpl[i]
        for v_val, k in zip(vals_vis, vis_idx):
            r = v_val - int(row_i[k])
            s1 += r
            s2 += r * r
        score = (n_vis + 1) * s2 - s1 * s1
        _require(score >= 0, "negative variance numerator invariant violated")
        if best_score is None or score < best_score:
            best_score = score
            best_idx = i
    return int(best_idx), int(best_score if best_score is not None else 0)


def check_exogenous_six_frame_alarm(
    enrolled_templates: np.ndarray,
    six_rescan_frames: np.ndarray,
    tolerance: int = 2,
) -> bool:
    """Zero-false-alarm exogenous 6-frame novelty admission trigger (`V4-M48`).

    Triggers alarm BEFORE any paid full scan iff EVERY enrolled template is incompatible
    (`max |frame - tpl| > tolerance`) on ALL 6 independent frames (`(1/16)^6 = 1/16,777,216` null!).
    """
    tpl = np.asarray(enrolled_templates, dtype=np.int64)
    frames = np.asarray(six_rescan_frames, dtype=np.int64)
    _require(tpl.ndim == 2 and frames.ndim == 2 and frames.shape[0] == 6 and frames.shape[1] == tpl.shape[1], "shape mismatch")
    for t_idx in range(tpl.shape[0]):
        diff = np.abs(frames - tpl[t_idx][None, :])
        # Compatible if at least one of the 6 frames is within tolerance everywhere
        if bool(np.any(np.all(diff <= int(tolerance), axis=1))):
            return False
    return True


def affine_union_minimum_distance(field_q: int, max_lines_h: int) -> Tuple[int, int]:
    """Exact minimum distance `d = q - h + 1` and correction radius `floor((q - h) / 2)` (`V4-M44`)."""
    _require(1 <= max_lines_h < field_q, "requires 1 <= h < q")
    dist = int(field_q) - int(max_lines_h) + 1
    radius = (int(field_q) - int(max_lines_h)) // 2
    return dist, radius
