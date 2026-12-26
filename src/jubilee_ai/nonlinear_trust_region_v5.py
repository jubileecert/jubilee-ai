"""Jubilee AI v5.0 — Pillar 2: Constant-Free Softmax Readout Trust-Region Router,
Live K-C2 Forensics, Excision-Invariant O(K log K) Support-Atom Graph & Third-Order Controller.

Pure NumPy + standard library (zero `assert` statements, `-O` safe).
Mirrors:
  - `lean/V5M07KC2ReceiptForensics.lean`
  - `lean/V5M08SoftmaxReadoutTrustRegion.lean`
  - `lean/V5M09SupportAtomPostingJoin.lean`
  - `lean/V5M10ThirdOrderCurvatureController.lean`
  - `lean/V5M11EmpiricalBoltDiamondSearch.lean`
  - `lean/V5M12MultitokenPrefixComposition.lean`
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, Overflow as DecimalOverflow, ROUND_CEILING, localcontext
from fractions import Fraction
import hashlib
import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import encode_typed_tlv, require_finite_array, require_finite_float, require_strict_int


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


# ============================================================================
# 1. K-C2 Receipt Forensics & Wilson / Paired Attribution (`V5-M07`)
# ============================================================================


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact two-sided Wilson score confidence interval (`V5-M07`)."""
    s = require_strict_int(successes, "successes", min_value=0)
    t = require_strict_int(trials, "trials", min_value=1)
    zv = require_finite_float(z, "z", min_value=1e-12)
    _require(0 <= s <= t, "invalid (successes, trials)")
    n = float(t)
    p = float(s) / n
    z2 = zv * zv
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (zv * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True)
class KC2AttributionVerdict:
    """Statistically well-posed per-position attribution separating metric vs. interference (`V5-M07`)."""

    verdict: str  # "INTERFERENCE" | "METRIC_OR_ILL_POSED" | "NO_INTERFERENCE"
    solo_acc: float
    composed_acc: float
    drop_pp: float
    solo_wilson: Tuple[float, float]
    composed_wilson: Tuple[float, float]
    intervals_separated: bool


def attribute_kc2_per_position(
    solo_hits: int,
    composed_hits: int,
    trials: int,
    *,
    min_base_acc: float = 0.50,
    min_drop_pp: float = 10.0,
) -> KC2AttributionVerdict:
    """Attribute `K-C2` degradation rigorously using Wilson CI separation (`V5-M07`)."""
    mba = require_finite_float(min_base_acc, "min_base_acc", min_value=0.0, max_value=1.0)
    mdp = require_finite_float(min_drop_pp, "min_drop_pp", min_value=0.0)
    s_lo, s_hi = wilson_interval(solo_hits, trials)
    c_lo, c_hi = wilson_interval(composed_hits, trials)
    p_s = float(solo_hits) / float(trials)
    p_c = float(composed_hits) / float(trials)
    drop_pp = (p_s - p_c) * 100.0
    separated = c_hi < s_lo
    if p_s < mba:
        v = "METRIC_OR_ILL_POSED"
    elif drop_pp >= mdp and separated:
        v = "INTERFERENCE"
    else:
        v = "NO_INTERFERENCE"
    return KC2AttributionVerdict(
        verdict=v,
        solo_acc=p_s,
        composed_acc=p_c,
        drop_pp=drop_pp,
        solo_wilson=(s_lo, s_hi),
        composed_wilson=(c_lo, c_hi),
        intervals_separated=separated,
    )


# ============================================================================
# 2. Constant-Free Softmax Readout Trust-Region Router (`V5-M08`)
# ============================================================================


def _softmax(z: np.ndarray) -> np.ndarray:
    m = float(np.max(z))
    e = np.exp(z - m)
    return e / float(np.sum(e))


def softmax_cross_entropy(logits: np.ndarray, target_idx: int) -> float:
    z = require_finite_array(logits, "logits").reshape(-1)
    _require(z.size >= 1, "logits must be non-empty")
    tidx = require_strict_int(target_idx, "target_idx", min_value=0, max_value=int(z.size) - 1)
    m = float(np.max(z))
    # Cancellation-free log-sum-exp difference `(m - z[y]) + log(sum(exp(z - m)))` (`W05-A34`)
    diff = m - float(z[tidx])
    log_sum = math.log(float(np.sum(np.exp(z - m))))
    val = diff + log_sum
    _require(math.isfinite(val), "softmax_cross_entropy overflowed")
    return float(val)


@dataclass(frozen=True)
class SoftmaxTrustDecision:
    """Constant-free readout trust-region certificate (`diag(p)-pp^T <= 1/2 I`, `V5-M08`)."""

    selected_ids: Tuple[int, ...]
    pseudo_label: int
    anchor_confidence: float
    quadratic_gram_sum: float
    twice_relief_sum: float
    certified_descent: bool
    composed_logits: np.ndarray


class ConstantFreeSoftmaxTrustRegionRouter:
    """Label-free constant-free softmax readout composer (`V5-M08`).

    Uses the proved universal Loewner upper bound `diag(p) - p p^T <= (1/2) I` (exact least
    uniform constant `1/2`), giving `C_jk = (1/2) <dz_j, dz_k>` with ZERO tuning constants!
    Whenever `sum_{j,k in S} C_jk < 2 * sum_{k in S} r_k` (where `r_k = -<p - e_yhat, dz_k>`),
    softmax cross-entropy against `yhat` is mathematically guaranteed to decrease strictly.
    """

    def __init__(self, *, max_active: int = 3, anchor_conf_threshold: float = 0.50) -> None:
        ma = require_strict_int(max_active, "max_active", min_value=1)
        tau = require_finite_float(anchor_conf_threshold, "anchor_conf_threshold", min_value=0.50, max_value=1.0 - 1e-12)
        self._max_active = ma
        self._tau_conf = tau

    @staticmethod
    def check_certificate(
        base_logits: np.ndarray,
        deltas: Sequence[np.ndarray],
        target_idx: int,
    ) -> Tuple[bool, float, float]:
        """Return `(certified_strict_descent, sum_jk C_jk, 2 * sum_k r_k)` using cancellation-free `math.fsum`."""
        z0 = require_finite_array(base_logits, "base_logits").reshape(-1)
        _require(z0.size >= 1, "base_logits must be non-empty")
        tidx = require_strict_int(target_idx, "target_idx", min_value=0, max_value=int(z0.size) - 1)
        if not deltas:
            return False, 0.0, 0.0
        clean_deltas: List[np.ndarray] = []
        for d in deltas:
            da = require_finite_array(d, "deltas[]").reshape(-1)
            _require(da.shape == z0.shape, f"delta shape {da.shape} != base_logits shape {z0.shape}")
            clean_deltas.append(da)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            z0_shifted = z0 - float(np.max(z0))
        p0 = _softmax(z0_shifted)
        grad = p0.copy()
        grad[tidx] -= 1.0
        # Exact cancellation-free norm of delta sum: sum_{j,k} (1/2)<d_j, d_k> == (1/2)||sum_k d_k||^2 >= 0!
        n_cls = int(z0.size)
        d_sum_list = [math.fsum(float(da[c]) for da in clean_deltas) for c in range(n_cls)]
        d_sum = np.array(d_sum_list, dtype=np.float64)
        if not bool(np.all(np.isfinite(d_sum))):
            return False, float("inf"), 0.0
        sq_terms = [v * v for v in d_sum_list]
        if any(not math.isfinite(v) for v in sq_terms):
            return False, float("inf"), 0.0
        c_sum = 0.5 * math.fsum(sq_terms)
        two_r_sum = 2.0 * math.fsum(-float(grad[c]) * d_sum_list[c] for c in range(n_cls))
        if not (math.isfinite(c_sum) and math.isfinite(two_r_sum)):
            return False, float("inf"), 0.0
        if not (c_sum < two_r_sum):
            return False, c_sum, two_r_sum
        # Verify post-composition strict finite-precision cross-entropy descent without false negatives on
        # deep-tail -inf shifted coordinates (c_sum < two_r_sum guarantees ||d_sum|| < 6.0, `W5-02-S03-F09`)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            z_after = z0_shifted + d_sum
            m0 = float(np.max(z0_shifted))
            m1 = float(np.max(z_after))
            if not (math.isfinite(m0) and math.isfinite(m1)):
                return False, c_sum, two_r_sum
            lse0 = math.log(float(np.sum(np.exp(z0_shifted - m0))))
            lse1 = math.log(float(np.sum(np.exp(z_after - m1))))
        if not (math.isfinite(lse0) and math.isfinite(lse1)):
            return False, c_sum, two_r_sum
        if math.isfinite(float(z0_shifted[tidx])) and math.isfinite(float(z_after[tidx])):
            ce_before = (m0 - float(z0_shifted[tidx])) + lse0
            ce_after = (m1 - float(z_after[tidx])) + lse1
            return bool(math.isfinite(ce_before) and math.isfinite(ce_after) and ce_after < ce_before), c_sum, two_r_sum
        delta_ce = (m1 - m0) - float(d_sum[tidx]) + (lse1 - lse0)
        return bool(math.isfinite(delta_ce) and delta_ce < 0.0), c_sum, two_r_sum

    def route_and_compose(
        self,
        base_logits: np.ndarray,
        candidate_deltas: Dict[int, np.ndarray],
        *,
        anchor_id: Optional[int] = None,
    ) -> SoftmaxTrustDecision:
        """Select a certified coherent subset of up to `max_active` readout adapters by marginal net quadratic gain."""
        z0 = require_finite_array(base_logits, "base_logits").reshape(-1)
        _require(z0.size >= 1, "base_logits must be non-empty")
        validated_deltas: Dict[int, np.ndarray] = {}
        for raw_sid, raw_d in candidate_deltas.items():
            sid = require_strict_int(raw_sid, "candidate_deltas key")
            da = require_finite_array(raw_d, f"candidate_deltas[{sid}]").reshape(-1)
            _require(da.shape == z0.shape, f"delta[{sid}] shape {da.shape} != base_logits shape {z0.shape}")
            validated_deltas[sid] = da

        chosen: List[int] = []
        z_anchor = z0.copy()
        if anchor_id is not None:
            aid = require_strict_int(anchor_id, "anchor_id")
            if aid in validated_deltas:
                chosen.append(aid)
                z_try = z0 + validated_deltas[aid]
                if not bool(np.all(np.isfinite(z_try))):
                    z_try = (z0 - float(np.max(z0))) + validated_deltas[aid]
                    _require(bool(np.all(np.isfinite(z_try))), "anchor composition overflowed")
                z_anchor = z_try

        p_anc = _softmax(z_anchor)
        yhat = int(np.argmax(p_anc))
        conf = float(p_anc[yhat])
        if conf <= self._tau_conf or len(chosen) >= self._max_active:
            return SoftmaxTrustDecision(
                selected_ids=tuple(chosen),
                pseudo_label=yhat,
                anchor_confidence=conf,
                quadratic_gram_sum=0.0,
                twice_relief_sum=0.0,
                certified_descent=False,
                composed_logits=z_anchor,
            )

        # Greedy marginal net quadratic-certificate gain `argmax_k [(2*r(S U {k}) - C(S U {k})) - (2*r(S) - C(S))]`
        # prevents huge-norm first-order-relief adapters from crowding out coherent smaller pairs (`W05-A34`).
        remaining = [sid for sid in sorted(validated_deltas.keys()) if sid not in chosen]
        accepted_extras: List[int] = []
        best_c_sum = 0.0
        best_two_r = 0.0
        best_net = 0.0
        while remaining and (len(chosen) + len(accepted_extras) < self._max_active):
            best_step_sid: Optional[int] = None
            best_step_net = best_net
            best_step_c = best_c_sum
            best_step_r2 = best_two_r
            for sid in remaining:
                trial_ids = accepted_extras + [sid]
                trial_deltas = [validated_deltas[i] for i in trial_ids]
                ok, c_s, r2_s = self.check_certificate(z_anchor, trial_deltas, yhat)
                net = r2_s - c_s
                if ok and net > best_step_net:
                    best_step_net = net
                    best_step_sid = sid
                    best_step_c = c_s
                    best_step_r2 = r2_s
            if best_step_sid is None:
                break
            accepted_extras.append(best_step_sid)
            remaining.remove(best_step_sid)
            best_net = best_step_net
            best_c_sum = best_step_c
            best_two_r = best_step_r2

        certified_out = False
        if accepted_extras:
            d_sum = np.array(
                [math.fsum(float(validated_deltas[sid][c]) for sid in accepted_extras) for c in range(int(z0.size))],
                dtype=np.float64,
            )
            ce_before = softmax_cross_entropy(z_anchor, yhat)
            z_unshifted = z_anchor + d_sum
            z_centered = (z_anchor - float(np.max(z_anchor))) + d_sum
            z_out = z_anchor.copy()
            for cand in (z_unshifted, z_centered):
                if not bool(np.all(np.isfinite(cand))):
                    continue
                try:
                    ce_cand = softmax_cross_entropy(cand, yhat)
                except ValueError:
                    continue
                if ce_cand < ce_before:
                    z_out = cand
                    certified_out = True
                    break
            if not certified_out:
                accepted_extras = []
                best_c_sum = 0.0
                best_two_r = 0.0
        else:
            z_out = z_anchor.copy()

        return SoftmaxTrustDecision(
            selected_ids=tuple(chosen + accepted_extras),
            pseudo_label=yhat,
            anchor_confidence=conf,
            quadratic_gram_sum=best_c_sum,
            twice_relief_sum=best_two_r,
            certified_descent=certified_out,
            composed_logits=z_out,
        )


# ============================================================================
# 3. Excision-Invariant O(K log K) Support-Atom Compatibility Graph (`V5-M09`)
# ============================================================================


class SupportAtomCompatibilityGraph:
    """Pair-local posting-join skill conflict/compatibility index with exact `Hot == Cold` (`V5-M09`)."""

    def __init__(
        self,
        coherence_threshold: float = 0.25,
        *,
        scale: int = 1024,
        max_atoms_per_skill: int = 256,
        max_posting_len: int = 4096,
    ) -> None:
        thr = require_finite_float(coherence_threshold, "coherence_threshold", min_value=1e-12, max_value=1.0)
        sc = require_strict_int(scale, "scale", min_value=1)
        self._max_atoms = require_strict_int(max_atoms_per_skill, "max_atoms_per_skill", min_value=1)
        self._max_posting_len = require_strict_int(max_posting_len, "max_posting_len", min_value=1)
        # Exact rational threshold prevents tiny positive thresholds from rounding down to 0 (`W05-A34-F01`)
        thr_frac = Fraction(str(thr))
        self._thr_num = int(thr_frac.numerator)
        self._thr_den = int(thr_frac.denominator)
        self._scale = sc
        self._postings: Dict[int, Set[int]] = {}
        self._atoms_by_skill: Dict[int, Tuple[int, ...]] = {}
        self._sigs: Dict[int, Tuple[int, ...]] = {}
        self._edges: Dict[Tuple[int, int], int] = {}  # (min(i,j), max(i,j)) -> +1 compatible, -1 conflict
        self._adj: Dict[int, Set[int]] = {}  # O(deg) excision adjacency index

    def _pair_verdict(self, i: int, j: int) -> int:
        vi = self._sigs[i]
        vj = self._sigs[j]
        _require(len(vi) == len(vj), "signature dimension mismatch")
        # Pure arbitrary-precision Python ints -> zero int64 overflow (`W05-A34`)!
        dot = sum(a * b for a, b in zip(vi, vj))
        ni2 = sum(a * a for a in vi)
        nj2 = sum(b * b for b in vj)
        if ni2 == 0 or nj2 == 0:
            return 0
        lhs = (dot * dot) * (self._thr_den * self._thr_den)
        rhs = (self._thr_num * self._thr_num) * ni2 * nj2
        if lhs < rhs:
            return 0
        return 1 if dot > 0 else -1

    def enroll(self, skill_id: int, support_atoms: Iterable[int], signature_int: np.ndarray) -> int:
        """Atomically enroll skill and check ONLY skills sharing a support atom (`O(s * posting_len)`)."""
        sid = require_strict_int(skill_id, "skill_id")
        flat_vals: List[int] = []

        def _extract_strict_ints(obj: object) -> None:
            if isinstance(obj, np.ndarray):
                if obj.dtype == np.bool_ or obj.dtype.kind not in ("i", "u", "O"):
                    raise ValueError(f"signature_int must be strict integer sequence/array, got dtype={obj.dtype}.")
                for item in obj.reshape(-1).tolist():
                    flat_vals.append(require_strict_int(item, "signature_int[]"))
            elif isinstance(obj, (str, bytes, bytearray, memoryview, dict, set, frozenset)):
                raise ValueError(f"signature_int must be strict integer sequence/array, got {type(obj).__name__}.")
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _extract_strict_ints(item)
            else:
                flat_vals.append(require_strict_int(obj, "signature_int[]"))

        _extract_strict_ints(signature_int)
        _require(len(flat_vals) >= 1, "signature_int must be non-empty")
        sig_tuple = tuple(flat_vals)
        if self._sigs:
            ref_dim = len(next(iter(self._sigs.values())))
            _require(len(sig_tuple) == ref_dim, f"signature_int length {len(sig_tuple)} != {ref_dim}")
        atoms = tuple(sorted({require_strict_int(a, "support_atoms[]") for a in support_atoms}))
        _require(len(atoms) <= self._max_atoms, f"support_atoms count {len(atoms)} exceeds max_atoms_per_skill={self._max_atoms}")
        for a in atoms:
            bucket = self._postings.get(a)
            if bucket is not None and sid not in bucket and len(bucket) >= self._max_posting_len:
                raise ValueError(f"posting list for atom {a} saturated (max_posting_len={self._max_posting_len})")
        if sid in self._sigs:
            self.excise(sid)
        self._sigs[sid] = sig_tuple
        self._atoms_by_skill[sid] = atoms
        self._adj.setdefault(sid, set())
        candidates: Set[int] = set()
        for a in atoms:
            bucket = self._postings.setdefault(a, set())
            candidates.update(bucket)
            bucket.add(sid)
        checks = 0
        for other in sorted(candidates):
            if other == sid:
                continue
            checks += 1
            v = self._pair_verdict(sid, other)
            if v != 0:
                edge = (min(sid, other), max(sid, other))
                self._edges[edge] = v
                self._adj[sid].add(other)
                self._adj.setdefault(other, set()).add(sid)
        return checks

    def excise(self, skill_id: int) -> bool:
        """Remove skill & incident edges strictly locally in `O(deg(skill_id))` (`Hot == Cold` bitwise identical)."""
        sid = require_strict_int(skill_id, "skill_id")
        if sid not in self._sigs:
            return False
        for a in self._atoms_by_skill.pop(sid, ()):
            bucket = self._postings.get(a)
            if bucket is not None:
                bucket.discard(sid)
                if not bucket:
                    self._postings.pop(a, None)
        self._sigs.pop(sid, None)
        neighbors = self._adj.pop(sid, set())
        for nb in neighbors:
            edge = (min(sid, nb), max(sid, nb))
            self._edges.pop(edge, None)
            nb_adj = self._adj.get(nb)
            if nb_adj is not None:
                nb_adj.discard(sid)
        return True

    def adjacency_digest(self) -> str:
        """Canonical collision-free TLV SHA-256 over all live skills and edges (invariant to insertion/excision order)."""
        live_sids = tuple(sorted(self._sigs.keys()))
        live_edges = tuple((u, v, self._edges[(u, v)]) for (u, v) in sorted(self._edges.keys()))
        max_it = max(100_000, len(live_sids) + len(live_edges) * 4 + 64)
        return hashlib.sha256(
            encode_typed_tlv(("SUPPORT_ATOM_GRAPH_V5_M09", live_sids, live_edges), max_items=max_it)
        ).hexdigest()

    def edges(self) -> Dict[Tuple[int, int], int]:
        return dict(self._edges)


# ============================================================================
# 4. Third-Order Pairwise-Probe Trust-Region Certificate & Multi-Token Budget (`V5-M10/M12`)
# ============================================================================


def third_order_pairwise_certificate(
    f0: float,
    singles: Sequence[float],
    pairs: Dict[Tuple[int, int], float],
    rem_total: float,
    rem_pairs: Dict[Tuple[int, int], float],
    rem_singles: Sequence[float],
) -> Tuple[str, float, float]:
    """Exact rational `V5-M10` third-order pairwise-probe certificate (`0` false accepts, overflow-proof)."""
    f0_v = require_finite_float(f0, "f0")
    rt_v = require_finite_float(rem_total, "rem_total", min_value=0.0)
    k = len(singles)
    _require(k >= 2 and len(rem_singles) == k, "requires K >= 2 adapters")
    f0_q = Fraction(f0_v)
    d_singles_q = [Fraction(require_finite_float(fs, f"singles[{i}]")) - f0_q for i, fs in enumerate(singles)]
    rem_singles_q = [Fraction(require_finite_float(r, f"rem_singles[{i}]", min_value=0.0)) for i, r in enumerate(rem_singles)]
    pair_sum_q = Fraction(0)
    rem_pair_sum_q = Fraction(0)
    for j in range(k):
        for m in range(j + 1, k):
            _require((j, m) in pairs and (j, m) in rem_pairs, f"missing pair ({j},{m})")
            pair_sum_q += Fraction(require_finite_float(pairs[(j, m)], f"pairs[({j},{m})]")) - f0_q
            rem_pair_sum_q += Fraction(require_finite_float(rem_pairs[(j, m)], f"rem_pairs[({j},{m})]", min_value=0.0))
    pred2_q = pair_sum_q - Fraction(k - 2) * sum(d_singles_q, Fraction(0))
    env_q = Fraction(rt_v) + rem_pair_sum_q + Fraction(abs(k - 2)) * sum(rem_singles_q, Fraction(0))
    try:
        pred2_f = float(pred2_q)
    except OverflowError:
        pred2_f = math.copysign(float("inf"), float(pred2_q.numerator))
    try:
        env_f = float(env_q)
    except OverflowError:
        env_f = float("inf")
    if pred2_q + env_q < 0:
        return "DESCENT", pred2_f, env_f
    if pred2_q - env_q > 0:
        return "ASCENT", pred2_f, env_f
    return "ABSTAIN", pred2_f, env_f


def sparse_multitoken_margin_preserved(
    beta: float,
    active_h: int,
    delta_norm: float,
    layer_gain_rho: float,
    depth_l: int,
    base_margin_m0: float,
) -> Tuple[bool, float]:
    """Check `V5-M12` K-free sparse multi-layer margin certificate `beta * H * delta * G_L(rho) < m0`.

    Evaluates `G_L(rho) = sum_{j=0}^{L-1} rho^j` via cancellation-free outward-rounded binary
    doubling (all nonnegative additions/multiplications under `ROUND_CEILING`), guaranteeing a
    conservative upper bound that never certifies false margin preservation near `rho = 1`.
    """
    b_v = require_finite_float(beta, "beta", min_value=0.0)
    h_v = require_strict_int(active_h, "active_h", min_value=0)
    d_v = require_finite_float(delta_norm, "delta_norm", min_value=0.0)
    r_v = require_finite_float(layer_gain_rho, "layer_gain_rho", min_value=0.0)
    l_v = require_strict_int(depth_l, "depth_l", min_value=1)
    m0_v = require_finite_float(base_margin_m0, "base_margin_m0")
    if b_v == 0.0 or h_v == 0 or d_v == 0.0:
        return bool(0.0 < m0_v), 0.0
    try:
        if r_v > 1.0:
            # Fast overflow screen: if rho^L alone exceeds binary64 range, bound > finite m0_v (`W5-02-S03-F09`)
            if float(l_v) * math.log(r_v) > 720.0:
                return False, float("inf")
        with localcontext() as ctx:
            ctx.prec = 80
            ctx.rounding = ROUND_CEILING
            one = Decimal(1)
            if r_v == 1.0:
                g_hi = Decimal(l_v)
            elif r_v == 0.0:
                g_hi = one
            else:
                rho_d = Decimal(r_v)
                # Outward-rounded nonnegative binary doubling for G_L(rho) = sum_{j=0}^{L-1} rho^j:
                # G_{2k} = G_k * (1 + P_k), P_{2k} = P_k^2; G_{2k+1} = 1 + rho * G_{2k}, P_{2k+1} = rho * P_{2k}.
                g_hi = Decimal(0)
                p_hi = one
                for bit_pos in range(l_v.bit_length() - 1, -1, -1):
                    g_hi = g_hi * (one + p_hi)
                    p_hi = p_hi * p_hi
                    if (l_v >> bit_pos) & 1:
                        g_hi = one + rho_d * g_hi
                        p_hi = rho_d * p_hi
            bound_hi = Decimal(b_v) * Decimal(h_v) * Decimal(d_v) * g_hi
            m0_d = Decimal(m0_v)
            certified = bool(bound_hi < m0_d)
        bound_f = float(bound_hi)
        if math.isfinite(bound_f) and Decimal(bound_f) < bound_hi:
            bound_f = math.nextafter(bound_f, math.inf)
    except (OverflowError, DecimalOverflow):
        return False, float("inf")
    if not math.isfinite(bound_f):
        return False, float("inf")
    return certified, float(bound_f)


__all__ = [
    "wilson_interval",
    "KC2AttributionVerdict",
    "attribute_kc2_per_position",
    "softmax_cross_entropy",
    "SoftmaxTrustDecision",
    "ConstantFreeSoftmaxTrustRegionRouter",
    "SupportAtomCompatibilityGraph",
    "third_order_pairwise_certificate",
    "sparse_multitoken_margin_preserved",
]
