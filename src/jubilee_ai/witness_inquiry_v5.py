"""Jubilee AI v5.0 — Pillar 6 & 7: Noisy Blackwell Inquiry, Anchored `ExecWitness` Log Over
All 9 V4/V5 Transitions, Hypergeometric Tile Spot-Checks, Pseudo-Replication-Safe `NEG_09 v2`,
Frontier Leakage Auditor & Cross-Binade IEEE-754 RNE Bracket Checker.

Pure NumPy + standard library (zero `assert` statements, `-O` safe).
Mirrors:
  - `lean/V5M31NoisyBlackwellInquiryMinimax.lean`
  - `lean/V5M32AdjointProbeSynthesis.lean`
  - `lean/V5M33AnchoredExecWitnessV4.lean`
  - `lean/V5M34TritonTileSpotCheckRefinement.lean`
  - `lean/V5M35Neg09V2ShardedMcNemar.lean`
  - `lean/V5M36FrontierScaleHarnesses.lean`
  - `lean/V5M42CrossBinadeRNEBracket.lean`
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
from math import comb
import struct
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_finite_float, require_strict_int


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


# ============================================================================
# 1. Noisy Blackwell Inquiry (`V5-M31`) & Hypergeometric Tile Spot-Check (`V5-M34`)
# ============================================================================


def noisy_blackwell_bellman_risk(
    prior_p: Fraction,
    bsc_eps: Fraction,
    probe_cost: Fraction,
    miss_loss: Fraction,
    horizon: int,
    *,
    exact_buy_cost: Optional[Fraction] = None,
) -> Tuple[Fraction, bool]:
    """Exact rational finite-horizon binary BSC Bellman risk & continue-decision (`V5-M31`).

    Matches `V5-M31`'s proved exact horizon-3 minimax equalizers (`301/125` at `BSC(1/5)`,
    `713/500` at `BSC(1/10)`) with `probe_cost = 1/2, exact_buy_cost = 3, miss_loss = 12`!
    """
    require_strict_int(horizon, "horizon", min_value=0)
    for _arg_name, _arg_val in (
        ("prior_p", prior_p),
        ("bsc_eps", bsc_eps),
        ("probe_cost", probe_cost),
        ("miss_loss", miss_loss),
    ):
        if type(_arg_val) is not Fraction:
            raise ValueError(f"{_arg_name} must be an exact Fraction, got {type(_arg_val).__name__}")
    if exact_buy_cost is not None and type(exact_buy_cost) is not Fraction:
        raise ValueError(f"exact_buy_cost must be an exact Fraction or None, got {type(exact_buy_cost).__name__}")
    _require(Fraction(0) <= prior_p <= Fraction(1) and Fraction(0) <= bsc_eps <= Fraction(1, 2), "invalid prob")
    _require(probe_cost >= Fraction(0) and miss_loss >= Fraction(0), "costs must be nonnegative")
    if exact_buy_cost is not None:
        _require(exact_buy_cost >= Fraction(0), "exact_buy_cost must be nonnegative")
    stop_risk = miss_loss * min(prior_p, Fraction(1) - prior_p)
    if exact_buy_cost is not None:
        stop_risk = min(stop_risk, exact_buy_cost)
    if horizon == 0:
        return stop_risk, False
    # Probability of observing y=1 vs y=0 under BSC(eps)
    p1 = prior_p * (Fraction(1) - bsc_eps) + (Fraction(1) - prior_p) * bsc_eps
    p0 = Fraction(1) - p1
    post1 = (prior_p * (Fraction(1) - bsc_eps) / p1) if p1 > 0 else prior_p
    post0 = (prior_p * bsc_eps / p0) if p0 > 0 else prior_p
    r1, _ = noisy_blackwell_bellman_risk(
        post1, bsc_eps, probe_cost, miss_loss, horizon - 1, exact_buy_cost=exact_buy_cost
    )
    r0, _ = noisy_blackwell_bellman_risk(
        post0, bsc_eps, probe_cost, miss_loss, horizon - 1, exact_buy_cost=exact_buy_cost
    )
    cont_risk = probe_cost + p1 * r1 + p0 * r0
    if cont_risk < stop_risk:
        return cont_risk, True
    return stop_risk, False


def hypergeometric_tile_detection_prob(num_tiles: int, corrupt_tiles: int, audited_k: int) -> Fraction:
    """Exact `V5-M34` detection probability `1 - C(n-f, k)/C(n, k)` for auditing `k` of `n` tiles."""
    require_strict_int(num_tiles, "num_tiles")
    require_strict_int(corrupt_tiles, "corrupt_tiles")
    require_strict_int(audited_k, "audited_k")
    _require(num_tiles >= 1 and 0 <= corrupt_tiles <= num_tiles and 0 <= audited_k <= num_tiles, "invalid params")
    if corrupt_tiles == 0 or audited_k == 0:
        return Fraction(0)
    if audited_k > num_tiles - corrupt_tiles:
        return Fraction(1)
    return Fraction(1) - Fraction(comb(num_tiles - corrupt_tiles, audited_k), comb(num_tiles, audited_k))


# ============================================================================
# 2. Anchored `ExecWitness` Log Over All 9 V4/V5 Transitions (`V5-M33`)
# ============================================================================


_EXEC_SEQ_MAX = (1 << 32) - 1
_EXEC_TAG_MAX = 15
_EXEC_I64_MIN = -(1 << 63)
_EXEC_I64_MAX = (1 << 63) - 1


def _valid_wire_ints(seq: Any, tag: Any, arg0: Any, arg1: Any) -> bool:
    if not (type(seq) is int and type(tag) is int and type(arg0) is int and type(arg1) is int):
        return False
    return (
        1 <= seq <= _EXEC_SEQ_MAX
        and 0 <= tag <= _EXEC_TAG_MAX
        and _EXEC_I64_MIN <= arg0 <= _EXEC_I64_MAX
        and _EXEC_I64_MIN <= arg1 <= _EXEC_I64_MAX
    )


@dataclass(frozen=True)
class WitnessFrame:
    """Compact canonical execution witness record (`<= 49` wire bytes, `V5-M33`)."""

    seq: int
    tag: int            # 0..15 matching JubileeV4Capstone / V5 / V6 transitions
    arg0: int
    arg1: int
    state_digest: bytes  # 16-byte canonical state fingerprint
    chain_hash: bytes    # 32-byte hash chain H(prev_chain || seq || tag || arg0 || arg1 || state_digest)

    def to_wire_bytes(self) -> bytes:
        _require(_valid_wire_ints(self.seq, self.tag, self.arg0, self.arg1), "WitnessFrame integer fields out of wire range")
        _require(isinstance(self.state_digest, bytes) and len(self.state_digest) == 16, "state_digest must be 16 bytes")
        return struct.pack("<IBqq", self.seq, self.tag, self.arg0, self.arg1) + self.state_digest


class AnchoredV4ExecWitnessLog:
    """Anchored runtime-to-spec execution witness emitter & tamper-detecting verifier (`V5-M33`).

    Detects:
      - T1 (state mutation): runtime state digest diverges from spec transition
      - T2 (event substitution): event stream differs from external Wall-F3 anchored chain hash
      - T3 (truncation / rollback): count or tip diverges from latest anchored checkpoint.
    """

    def __init__(self) -> None:
        self._frames: List[WitnessFrame] = []
        self._chain: bytes = hashlib.sha256(b"JUBILEE_EXEC_WITNESS_GENESIS_V5_M33").digest()
        self._anchor_seq: int = 0
        self._anchor_chain: bytes = self._chain

    @staticmethod
    def step_chain(prev_chain: bytes, seq: int, tag: int, arg0: int, arg1: int, state_digest16: bytes) -> bytes:
        _require(isinstance(prev_chain, bytes) and len(prev_chain) == 32, "prev_chain must be 32 bytes")
        _require(isinstance(state_digest16, bytes) and len(state_digest16) == 16, "state_digest16 must be 16 bytes")
        require_strict_int(seq, "seq", min_value=1, max_value=_EXEC_SEQ_MAX)
        require_strict_int(tag, "tag", min_value=0, max_value=_EXEC_TAG_MAX)
        require_strict_int(arg0, "arg0", min_value=_EXEC_I64_MIN, max_value=_EXEC_I64_MAX)
        require_strict_int(arg1, "arg1", min_value=_EXEC_I64_MIN, max_value=_EXEC_I64_MAX)
        h = hashlib.sha256()
        h.update(prev_chain)
        h.update(struct.pack("<IBqq", seq, tag, arg0, arg1))
        h.update(state_digest16)
        return h.digest()

    def record_transition(self, tag: int, arg0: int, arg1: int, state_digest16: bytes) -> WitnessFrame:
        require_strict_int(tag, "tag", min_value=0, max_value=_EXEC_TAG_MAX)
        require_strict_int(arg0, "arg0", min_value=_EXEC_I64_MIN, max_value=_EXEC_I64_MAX)
        require_strict_int(arg1, "arg1", min_value=_EXEC_I64_MIN, max_value=_EXEC_I64_MAX)
        _require(isinstance(state_digest16, bytes) and len(state_digest16) == 16, "state_digest16 must be 16 bytes")
        seq = len(self._frames) + 1
        _require(seq <= _EXEC_SEQ_MAX, "sequence counter exceeds uint32 wire limit")
        nxt_chain = self.step_chain(self._chain, seq, tag, arg0, arg1, state_digest16)
        frame = WitnessFrame(seq=seq, tag=tag, arg0=arg0, arg1=arg1, state_digest=state_digest16, chain_hash=nxt_chain)
        self._frames.append(frame)
        self._chain = nxt_chain
        return frame

    def publish_wall_f3_anchor(self) -> Tuple[int, bytes]:
        self._anchor_seq = len(self._frames)
        self._anchor_chain = self._chain
        return self._anchor_seq, self._anchor_chain

    @property
    def frames(self) -> Tuple[WitnessFrame, ...]:
        return tuple(self._frames)

    @staticmethod
    def verify_anchored_frames(
        frames: Sequence[WitnessFrame],
        *,
        expected_anchor_seq: int,
        expected_anchor_chain: bytes,
        spec_state_digests: Optional[Sequence[bytes]] = None,
    ) -> Tuple[bool, str]:
        """Verify canonical chain, Wall-F3 anchor (T2/T3), and optional spec digests (T1)."""
        if type(expected_anchor_seq) is not int or not (0 <= expected_anchor_seq <= _EXEC_SEQ_MAX):
            return False, "T3_INVALID_ANCHOR_SEQ"
        if not isinstance(expected_anchor_chain, bytes) or len(expected_anchor_chain) != 32:
            return False, "T2_INVALID_ANCHOR_CHAIN"
        if len(frames) != expected_anchor_seq:
            return False, f"T3_COUNT_MISMATCH:{len(frames)}!={expected_anchor_seq}"
        if spec_state_digests is not None and len(spec_state_digests) != len(frames):
            return False, "T1_SPEC_LEN_MISMATCH"
        cur = hashlib.sha256(b"JUBILEE_EXEC_WITNESS_GENESIS_V5_M33").digest()
        for idx, fr in enumerate(frames):
            if not isinstance(fr, WitnessFrame):
                return False, f"T2_INVALID_FRAME_TYPE@{idx + 1}"
            if type(fr.seq) is not int or fr.seq != idx + 1:
                return False, f"T2_SEQ_DISCONTINUITY@{idx + 1}"
            if not _valid_wire_ints(fr.seq, fr.tag, fr.arg0, fr.arg1):
                return False, f"T2_OUT_OF_RANGE@{idx + 1}"
            if not isinstance(fr.state_digest, bytes) or len(fr.state_digest) != 16:
                return False, f"T1_INVALID_STATE_DIGEST@{idx + 1}"
            if not isinstance(fr.chain_hash, bytes) or len(fr.chain_hash) != 32:
                return False, f"T2_INVALID_CHAIN_HASH@{idx + 1}"
            if spec_state_digests is not None:
                sp = spec_state_digests[idx]
                if not isinstance(sp, bytes) or len(sp) != 16 or fr.state_digest != sp:
                    return False, f"T1_STATE_MUTATION@{idx + 1}"
            cur = AnchoredV4ExecWitnessLog.step_chain(cur, fr.seq, fr.tag, fr.arg0, fr.arg1, fr.state_digest)
            if fr.chain_hash != cur:
                return False, f"T2_CHAIN_TAMPER@{idx + 1}"
        if cur != expected_anchor_chain:
            return False, "T2_T3_ANCHOR_MISMATCH"
        return True, "ACCEPT"

    @staticmethod
    def export_lean_trace_text(
        frames: Sequence[WitnessFrame],
        *,
        expected_anchor_seq: int,
        expected_anchor_chain: bytes,
        spec_state_digests: Optional[Sequence[bytes]] = None,
    ) -> str:
        """Export canonical pipe-delimited witness trace for `lean --run lean/JubileeExecWitnessVerifier.lean`."""
        require_strict_int(expected_anchor_seq, "expected_anchor_seq", min_value=0, max_value=_EXEC_SEQ_MAX)
        _require(isinstance(expected_anchor_chain, bytes) and len(expected_anchor_chain) == 32, "expected_anchor_chain must be 32 bytes")
        lines: List[str] = [f"ANCHOR|{expected_anchor_seq}|{expected_anchor_chain.hex()}"]
        for fr in frames:
            _require(isinstance(fr, WitnessFrame), "frame must be WitnessFrame")
            _require(_valid_wire_ints(fr.seq, fr.tag, fr.arg0, fr.arg1), "frame integer field out of wire range")
            _require(isinstance(fr.state_digest, bytes) and len(fr.state_digest) == 16, "frame.state_digest must be 16 bytes")
            _require(isinstance(fr.chain_hash, bytes) and len(fr.chain_hash) == 32, "frame.chain_hash must be 32 bytes")
            lines.append(
                f"FRAME|{fr.seq}|{fr.tag}|{fr.arg0}|{fr.arg1}|"
                f"{fr.state_digest.hex()}|{fr.chain_hash.hex()}"
            )
        if spec_state_digests is not None:
            for dig in spec_state_digests:
                _require(isinstance(dig, bytes) and len(dig) == 16, "spec digest must be 16 bytes")
                lines.append(f"SPEC|{dig.hex()}")
        return "\n".join(lines) + "\n"


# ============================================================================
# 3. Pseudo-Replication-Safe `NEG_09 v2` (`V5-M35`) & Frontier Leakage Auditor (`V5-M36`)
# ============================================================================


@dataclass(frozen=True)
class Neg09V2AuditResult:
    """Pseudo-replication-safe seed-sharded exact McNemar audit result (`V5-M35`)."""

    verdict: str  # "ACCEPT" | "REJECT_PSEUDOREPLICATION" | "REJECT_NOT_SIGNIFICANT" | "REJECT_UNBLINDED_REPLAN"
    total_n10: int
    total_n01: int
    exact_two_sided_p: float
    alpha: float
    shared_item_ids_found: int


def audit_neg09_v2_sharded_mcnemar(
    seed_shards: Sequence[Dict[str, Any]],
    *,
    alpha: float = 0.01,
    replan_used_signs: bool = False,
) -> Neg09V2AuditResult:
    """Enforce `NEG_09 v2`: disjoint seed-sharded item IDs + blinded discordance-only re-planning (`V5-M35`).

    Each shard dict must carry: `item_ids` (Sequence[str|int]), `n10` (int), `n01` (int).
    Rejects any shared item ID across two distinct shards (closing `V5-M35`'s up-to-20.2%
    pseudo-replication Type-I error inflation!) and any unblinded sign-reading re-plan!
    """
    require_finite_float(alpha, "alpha")
    _require(0.0 < alpha < 1.0 and len(seed_shards) >= 1, "invalid alpha or empty shards")
    if replan_used_signs:
        return Neg09V2AuditResult("REJECT_UNBLINDED_REPLAN", 0, 0, 1.0, float(alpha), 0)

    seen_ids: Set[str] = set()
    dups = 0
    tot_10 = 0
    tot_01 = 0
    for sh in seed_shards:
        ids = [str(x) for x in sh["item_ids"]]
        n10 = require_strict_int(sh["n10"], "n10", min_value=0)
        n01 = require_strict_int(sh["n01"], "n01", min_value=0)
        _require((n10 + n01) <= len(ids), "invalid shard counts")
        # Require uniqueness both within shard and across shards
        local_seen: Set[str] = set()
        for iid in ids:
            if iid in local_seen or iid in seen_ids:
                dups += 1
            local_seen.add(iid)
        seen_ids.update(local_seen)
        tot_10 += n10
        tot_01 += n01

    if dups > 0:
        return Neg09V2AuditResult("REJECT_PSEUDOREPLICATION", tot_10, tot_01, 1.0, float(alpha), dups)

    d = tot_10 + tot_01
    alpha_frac = Fraction(1, 100) if float(alpha) == 0.01 else Fraction(float(alpha))
    if d == 0:
        p_exact = Fraction(1)
        p_val = 1.0
    else:
        tail = sum(comb(d, k) for k in range(min(tot_10, tot_01) + 1))
        p_exact = min(Fraction(1), Fraction(2 * tail, 1 << d))
        p_val = float(p_exact)
    if tot_10 > tot_01 and p_exact <= alpha_frac:
        return Neg09V2AuditResult("ACCEPT", tot_10, tot_01, p_val, float(alpha), 0)
    return Neg09V2AuditResult("REJECT_NOT_SIGNIFICANT", tot_10, tot_01, p_val, float(alpha), 0)


def audit_frontier_manifest_leakage(
    train_ids: Iterable[str],
    eval_ids: Iterable[str],
    *,
    flops_candidate: float,
    flops_baseline: float,
    bytes_candidate: int,
    bytes_baseline: int,
    tolerance: float = 0.01,
) -> Tuple[bool, Tuple[str, ...]]:
    """Automated anti-leakage and `<= 1%` budget-parity frontier auditor (`V5-M36`)."""
    codes: List[str] = []
    tr = set(str(x) for x in train_ids)
    ev = set(str(x) for x in eval_ids)
    if tr & ev:
        codes.append("TRAIN_EVAL_ITEM_OVERLAP")

    tol_ok = isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool) and math.isfinite(float(tolerance)) and float(tolerance) >= 0.0
    if not tol_ok:
        codes.append("INVALID_TOLERANCE")
        return False, tuple(codes)
    tol_f = float(tolerance)
    tol_frac = Fraction(1, 100) if tol_f == 0.01 else Fraction(tol_f)

    fc_ok = isinstance(flops_candidate, (int, float)) and not isinstance(flops_candidate, bool) and math.isfinite(float(flops_candidate)) and float(flops_candidate) >= 0.0
    fb_ok = isinstance(flops_baseline, (int, float)) and not isinstance(flops_baseline, bool) and math.isfinite(float(flops_baseline)) and float(flops_baseline) > 0.0
    if not (fc_ok and fb_ok):
        codes.append("INVALID_FLOPS_BUDGET")
    else:
        fc_frac = Fraction(float(flops_candidate))
        fb_frac = Fraction(float(flops_baseline))
        if abs(fc_frac - fb_frac) > tol_frac * fb_frac:
            codes.append("BUDGET_FLOPS_MISMATCH")

    bc_ok = type(bytes_candidate) is int and bytes_candidate >= 0
    bb_ok = type(bytes_baseline) is int and bytes_baseline > 0
    if not (bc_ok and bb_ok):
        codes.append("INVALID_BYTES_BUDGET")
    else:
        if abs(bytes_candidate - bytes_baseline) * tol_frac.denominator > tol_frac.numerator * bytes_baseline:
            codes.append("BUDGET_BYTES_MISMATCH")

    return len(codes) == 0, tuple(codes)


# ============================================================================
# 4. Cross-Binade IEEE-754 Binary32 / BF16 Widened RNE-Bracket Checker (`V5-M42`)
# ============================================================================


def widened_rne_bracket_check(
    lhs_float: float,
    rhs_float: float,
    *,
    precision_bits: int = 24,
    strict_gt: bool = True,
) -> bool:
    """Sound cross-binade 1-ULP widened IEEE-754 decision check (`V5-M42`: `0` false accepts!).

    For binary32 (`p=24`), BF16 (`p=8`), or binary64 (`p=53`), computes the exact subnormal-floored
    ULP via `math.frexp` at `max(|lhs|, |rhs|)` and evaluates `Fraction(lhs) - Fraction(rhs)`
    exactly against `1 ULP` (zero `log2` binade drift and zero subnormal ULP collapse).
    """
    require_finite_float(lhs_float, "lhs_float")
    require_finite_float(rhs_float, "rhs_float")
    require_strict_int(precision_bits, "precision_bits")
    _require(precision_bits in (8, 24, 53), "precision_bits must be 8 (BF16), 24 (FP32), or 53 (FP64)")
    emin = -126 if precision_bits <= 24 else -1022
    mag = max(abs(float(lhs_float)), abs(float(rhs_float)))
    if mag == 0.0:
        ulp_exp = emin - (precision_bits - 1)
    else:
        _, e_frexp = math.frexp(mag)
        exp = e_frexp - 1
        ulp_exp = max(exp, emin) - (precision_bits - 1)
    ulp_frac = Fraction(1, 1 << (-ulp_exp)) if ulp_exp < 0 else Fraction(1 << ulp_exp)
    margin_frac = Fraction(float(lhs_float)) - Fraction(float(rhs_float))
    return bool(margin_frac > ulp_frac) if strict_gt else bool(margin_frac >= ulp_frac)


__all__ = [
    "noisy_blackwell_bellman_risk",
    "hypergeometric_tile_detection_prob",
    "WitnessFrame",
    "AnchoredV4ExecWitnessLog",
    "Neg09V2AuditResult",
    "audit_neg09_v2_sharded_mcnemar",
    "audit_frontier_manifest_leakage",
    "widened_rne_bracket_check",
]
