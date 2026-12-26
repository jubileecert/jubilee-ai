"""Jubilee AI v3.0 Fail-Closed Scientific Receipt Auditor (`NEG_01..NEG_10`).

Extends `jubilee_ai.silicon.audit_signed_receipt_envelope` (`NEG_01..NEG_08`) with two
mandatory v3.0 scientific-integrity and cryptographic anti-rollback gates closing the
empirical and formal gaps documented in `W11-A75` & `OP77-R2`:
  - `NEG_09_PAIRED_STATISTICAL_POWER_AND_BASELINE_PARITY`:
      Fails closed unless EVERY claimed accuracy win carries:
        1. `>= 3` distinct preregistered seeds with 100% seed execution parity (no cherry-picking),
        2. Paired item-level binary outcomes `(candidate_correct[i], baseline_correct[i])` in `{0, 1}`,
        3. Independently verified exact two-sided McNemar test (`p_exact <= alpha`, `n10 > n01`),
        4. Independently verified deterministic BCa 95% bootstrap CI (`n_boot >= 1000`, `low > 0`),
        5. Active-gate non-vacuity (`min_diff > 0` across every executed seed), AND
        6. Matched total byte & FLOP accounting for both candidate and baseline under the same protocol.
  - `NEG_10_EXTERNAL_MONOTONIC_ANCHOR_AND_V3_TREE_BINDING`:
      Fails closed if:
        1. External anti-rollback witness (`ExternalMonotonicAnchor` / signed Ed25519 checkpoint)
           is missing, invalidly signed, or mismatches `(epoch, tip_digest)` (catching both
           `local_epoch < ext_epoch` and equal-epoch tip equivocation, including against live
           out-of-band external anchor state),
        2. `environment_anchors.engine_source_tree_sha256` is missing or mismatches the live
           `compute_engine_source_tree_sha256()` digest, OR
        3. `DEV_CHECKSUM_ONLY` appears anywhere in the receipt without BOTH an explicit
           auditor `allow_non_publishable_dev=True` opt-in AND explicit `non_publishable_dev: True`
           watermarks (which still mark `publishable: False`).

Zero `assert` statements (`python -O -B` invariant-safe), zero outbound network calls,
pure Python + NumPy + `jubilee_ai`.
"""

from __future__ import annotations

import hmac
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from jubilee_ai._guards import require_finite_float, require_strict_int, require_utf8_str
from jubilee_ai.audit_ledger import RootCredential, sanitize_for_json
from jubilee_ai.silicon import (
    ABSTAIN_TOKEN,
    _get_benchmark_envelope_schema,
    audit_signed_receipt_envelope,
    compute_engine_source_tree_sha256,
)

from .external_anchor_v3 import (
    ExternalAnchorError,
    ExternalMonotonicAnchor,
    SignedAnchorCheckpoint,
    verify_local_against_external_witness,
)

DEFAULT_V3_ALPHA: float = 0.05
MIN_PREREGISTERED_SEEDS: int = 3
MIN_BCA_BOOTSTRAP_SAMPLES: int = 1000
_LOWER_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")
_HEX_CHARS: frozenset[str] = _LOWER_HEX_CHARS
_TOKEN_SPLIT_RE = re.compile(r"[^A-Z0-9]+")
_NON_PROD_WORD_TOKENS: frozenset[str] = frozenset(
    {
        "DEV",
        "EPHEMERAL",
        "NON",
        "NONPRODUCTION",
        "MOCK",
        "SYNTHETIC",
        "TEST",
        "TESTING",
        "LOCAL",
        "CSPRNG",
        "STUB",
        "DUMMY",
        "UNVERIFIED",
        "DEMO",
        "DEBUG",
        "ADHOC",
        "FAKE",
        "CHECKSUM",
    }
)
_PROD_SIGNING_MODE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "PRODUCTION",
        "PROD",
        "ENV_PROVIDED",
        "ENV_PROVIDED_ED25519",
        "ENV_ED25519",
        "ENV_KEY",
        "KMS",
        "HSM",
        "HSM_KMS",
        "HSM_DEVICE_KMS",
        "HARDWARE_HSM",
        "HARDWARE_KMS",
        "CLOUD_KMS",
        "TPM",
        "TPM_ATTESTED",
        "TPM_DEVICE",
        "ROOT_CREDENTIAL",
        "ED25519_PRODUCTION",
        "OFFLINE_ED25519",
        "PROD_HSM",
        "PROD_KMS",
        "PROD_DEVICE_KMS",
    }
)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_real(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _is_hex64(val: Any) -> bool:
    return type(val) is str and len(val) == 64 and all(ch in _LOWER_HEX_CHARS for ch in val)


def _is_hex128(val: Any) -> bool:
    return type(val) is str and len(val) == 128 and all(ch in _LOWER_HEX_CHARS for ch in val)


def _is_non_prod_epistemic_tag(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(val.strip().upper()) if tok}
    return bool(tokens & _NON_PROD_WORD_TOKENS)


def _is_non_prod_signing_mode(val: Any) -> bool:
    if val is None:
        return False
    if not isinstance(val, str):
        return True
    norm = val.strip().upper()
    if not norm:
        return True
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(norm) if tok}
    if tokens & _NON_PROD_WORD_TOKENS:
        return True
    return norm not in _PROD_SIGNING_MODE_ALLOWLIST


def _extract_checkpoint_identity(
    cp_obj: Any,
) -> Optional[Tuple[str, int, int, int, str, str, str]]:
    if isinstance(cp_obj, SignedAnchorCheckpoint):
        return (
            cp_obj.witness_id,
            int(cp_obj.log_index),
            int(cp_obj.snapshot_epoch),
            int(cp_obj.commit_epoch),
            cp_obj.tip_digest,
            cp_obj.prev_log_hash,
            cp_obj.entry_hash,
        )
    if isinstance(cp_obj, Mapping):
        try:
            cp = SignedAnchorCheckpoint.from_dict(cp_obj)
        except (TypeError, ValueError):
            return None
        return (
            cp.witness_id,
            int(cp.log_index),
            int(cp.snapshot_epoch),
            int(cp.commit_epoch),
            cp.tip_digest,
            cp.prev_log_hash,
            cp.entry_hash,
        )
    return None


def _norm_cdf(z: float) -> float:
    """Standard normal CDF Phi(z) using stdlib `math.erfc`."""
    return 0.5 * math.erfc(-float(z) / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """High-precision deterministic inverse standard normal CDF Phi^{-1}(p) via bisection."""
    pf = require_finite_float(p, "p", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
    lo, hi = -12.0, 12.0
    for _ in range(84):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < pf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exact_mcnemar_two_sided_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar test p-value via exact Binomial(n10 + n01, 0.5) tail sum.

    Uses exact integer combinatorics (`math.comb`) and exact rational/bit-shift scaling so
    large discordant counts never overflow IEEE-754 double precision.
    """
    a = require_strict_int(n10, "n10", min_value=0)
    b = require_strict_int(n01, "n01", min_value=0)
    m = a + b
    if m == 0:
        return 1.0
    k = min(a, b)
    tail_sum = 0
    for j in range(k + 1):
        tail_sum += math.comb(m, j)
    num = 2 * tail_sum
    if num >= (1 << m):
        return 1.0
    if m <= 2000:
        return min(1.0, float(Fraction(num, 1 << m)))
    bl = num.bit_length()
    shift = max(0, bl - 64)
    return min(1.0, max(0.0, math.ldexp(float(num >> shift), shift - m)))


MAX_BCA_BOOTSTRAP_SAMPLES: int = 100_000
MIN_BCA_ALPHA: float = 1e-12


def compute_bca_paired_accuracy_ci(
    diffs: Sequence[int],
    *,
    n_boot: int = 2000,
    alpha: float = DEFAULT_V3_ALPHA,
    boot_seed: int = 20261213,
) -> Tuple[float, float]:
    """Deterministic Bias-Corrected and Accelerated (BCa) bootstrap CI for paired accuracy deltas.

    `diffs` must be a non-empty sequence of strict integers in `{-1, 0, +1}` (`c_i - b_i`).
    Uses `np.random.Generator(np.random.PCG64(boot_seed))` and exact closed-form O(n) jackknife
    acceleration so producer and auditor agree deterministically down to `1e-12`.
    """
    nb = require_strict_int(
        n_boot, "n_boot", min_value=MIN_BCA_BOOTSTRAP_SAMPLES, max_value=MAX_BCA_BOOTSTRAP_SAMPLES
    )
    al = require_finite_float(alpha, "alpha", min_value=MIN_BCA_ALPHA, max_value=0.5, strict_max=True)
    seed_i = require_strict_int(boot_seed, "boot_seed", min_value=0)
    if isinstance(diffs, (str, bytes, bytearray, memoryview)):
        raise TypeError("diffs must be a sequence of integers in {-1, 0, 1}.")
    clean_diffs: List[int] = []
    for idx, d in enumerate(diffs):
        if not _is_strict_int(d) or d not in (-1, 0, 1):
            raise ValueError(f"diffs[{idx}] must be a strict int in {{-1, 0, 1}}, got {d!r}.")
        clean_diffs.append(int(d))
    n = len(clean_diffs)
    if n < 2:
        raise ValueError(f"BCa bootstrap CI requires at least 2 paired items, got {n}.")

    arr = np.asarray(clean_diffs, dtype=np.float64)
    theta_hat = float(np.mean(arr))

    rng = np.random.Generator(np.random.PCG64(seed_i))
    boot_means = np.empty(nb, dtype=np.float64)
    chunk = 500
    pos = 0
    while pos < nb:
        k = min(chunk, nb - pos)
        idx_mat = rng.integers(0, n, size=(k, n))
        boot_means[pos : pos + k] = np.mean(arr[idx_mat], axis=1)
        pos += k

    # Exact closed-form leave-one-out jackknife for sample mean:
    # theta_dot - theta_(-i) = (arr[i] - theta_hat) / (n - 1)
    u = (arr - theta_hat) / float(n - 1)
    u2_sum = float(np.sum(u * u))
    if u2_sum <= 0.0:
        return theta_hat, theta_hat
    a_hat = float(np.sum(u * u * u)) / (6.0 * (u2_sum ** 1.5))

    less_frac = float(np.mean(boot_means < theta_hat))
    eps_p = 0.5 / float(nb)
    less_clamped = min(max(less_frac, eps_p), 1.0 - eps_p)
    z0 = _norm_ppf(less_clamped)

    z_lo = _norm_ppf(al / 2.0)
    z_hi = _norm_ppf(1.0 - al / 2.0)

    def _bca_quantile_level(z_alpha: float) -> float:
        num_z = z0 + z_alpha
        den = 1.0 - a_hat * num_z
        if den <= 1e-12:
            return 0.0 if z_alpha < 0.0 else 1.0
        return min(max(_norm_cdf(z0 + num_z / den), 0.0), 1.0)

    q_lo = _bca_quantile_level(z_lo)
    q_hi = _bca_quantile_level(z_hi)
    if q_lo > q_hi:
        q_lo, q_hi = q_hi, q_lo

    low = float(np.quantile(boot_means, q_lo))
    high = float(np.quantile(boot_means, q_hi))
    return low, high


def build_paired_benchmark_record(
    *,
    benchmark_id: str,
    preregistered_seeds: Sequence[int],
    per_seed_outcomes: Mapping[int, Tuple[Sequence[int], Sequence[int]]],
    per_seed_min_diff: Mapping[int, float],
    protocol_id: str,
    candidate_total_bytes: int,
    candidate_total_flops: int,
    baseline_total_bytes: int,
    baseline_total_flops: int,
    candidate_byte_breakdown: Optional[Mapping[str, int]] = None,
    baseline_byte_breakdown: Optional[Mapping[str, int]] = None,
    alpha: float = DEFAULT_V3_ALPHA,
    n_boot: int = 2000,
    boot_seed: int = 20261213,
    claims_accuracy_win: bool = True,
) -> Dict[str, Any]:
    """Construct a canonical paired-benchmark record whose statistics match `NEG_09` re-derivation."""
    bid = require_utf8_str(benchmark_id, "benchmark_id", allow_empty=False, max_bytes=256)
    pid = require_utf8_str(protocol_id, "protocol_id", allow_empty=False, max_bytes=256)
    seeds_list = [require_strict_int(s, "preregistered_seed") for s in preregistered_seeds]
    if len(set(seeds_list)) != len(seeds_list):
        raise ValueError("preregistered_seeds must contain distinct integers.")

    all_diffs: List[int] = []
    n10 = 0
    n01 = 0
    n11 = 0
    n00 = 0
    serialized_outcomes: Dict[str, Dict[str, List[int]]] = {}
    serialized_min_diffs: Dict[str, float] = {}

    for s in seeds_list:
        if s not in per_seed_outcomes:
            raise ValueError(f"Missing paired outcomes for preregistered seed {s}.")
        cand_seq, base_seq = per_seed_outcomes[s]
        c_list = [require_strict_int(v, "candidate_correct", min_value=0, max_value=1) for v in cand_seq]
        b_list = [require_strict_int(v, "baseline_correct", min_value=0, max_value=1) for v in base_seq]
        if len(c_list) == 0 or len(c_list) != len(b_list):
            raise ValueError(f"Seed {s} paired outcomes must be non-empty and equal-length.")
        serialized_outcomes[str(s)] = {"candidate_correct": c_list, "baseline_correct": b_list}
        md = require_finite_float(per_seed_min_diff[s], f"min_diff[{s}]")
        serialized_min_diffs[str(s)] = md
        for c, b in zip(c_list, b_list):
            all_diffs.append(c - b)
            if c == 1 and b == 0:
                n10 += 1
            elif c == 0 and b == 1:
                n01 += 1
            elif c == 1 and b == 1:
                n11 += 1
            else:
                n00 += 1

    total_items = len(all_diffs)
    acc_delta = float(sum(all_diffs)) / float(total_items)
    p_mcnemar = exact_mcnemar_two_sided_p(n10, n01)
    ci_lo, ci_hi = compute_bca_paired_accuracy_ci(
        all_diffs, n_boot=n_boot, alpha=alpha, boot_seed=boot_seed
    )

    cand_acct: Dict[str, Any] = {
        "protocol_id": pid,
        "total_bytes": require_strict_int(candidate_total_bytes, "candidate_total_bytes", min_value=1),
        "total_flops": require_strict_int(candidate_total_flops, "candidate_total_flops", min_value=1),
    }
    if candidate_byte_breakdown is not None:
        cand_acct["byte_breakdown"] = {
            str(k): require_strict_int(v, f"candidate.byte_breakdown[{k}]", min_value=0)
            for k, v in candidate_byte_breakdown.items()
        }

    base_acct: Dict[str, Any] = {
        "protocol_id": pid,
        "total_bytes": require_strict_int(baseline_total_bytes, "baseline_total_bytes", min_value=1),
        "total_flops": require_strict_int(baseline_total_flops, "baseline_total_flops", min_value=1),
    }
    if baseline_byte_breakdown is not None:
        base_acct["byte_breakdown"] = {
            str(k): require_strict_int(v, f"baseline.byte_breakdown[{k}]", min_value=0)
            for k, v in baseline_byte_breakdown.items()
        }

    return {
        "benchmark_id": bid,
        "claims_accuracy_win": bool(claims_accuracy_win),
        "alpha": float(alpha),
        "preregistered_seeds": list(seeds_list),
        "executed_seeds": list(seeds_list),
        "per_seed_paired_outcomes": serialized_outcomes,
        "paired_summary": {
            "n_items_total": total_items,
            "n11": n11,
            "n10": n10,
            "n01": n01,
            "n00": n00,
            "accuracy_delta": acc_delta,
            "mcnemar_p_two_sided": p_mcnemar,
        },
        "bca_ci_95": {
            "low": ci_lo,
            "high": ci_hi,
            "n_boot": int(n_boot),
            "boot_seed": int(boot_seed),
        },
        "active_gate_check": {
            "min_diff": min(serialized_min_diffs.values()),
            "per_seed_min_diff": serialized_min_diffs,
        },
        "resource_accounting": {
            "protocol_id": pid,
            "matched_protocol": True,
            "candidate": cand_acct,
            "baseline": base_acct,
        },
    }


def _validate_resource_side(side: Any, expected_protocol_id: str) -> Tuple[bool, Optional[int], Optional[float]]:
    if not isinstance(side, dict):
        return False, None, None
    if side.get("protocol_id") != expected_protocol_id:
        return False, None, None
    tb = side.get("total_bytes")
    tf = side.get("total_flops")
    if not _is_strict_int(tb) or tb <= 0:
        return False, None, None
    if not _is_finite_real(tf) or float(tf) <= 0.0:
        return False, None, None
    if "byte_breakdown" in side and side["byte_breakdown"] is not None:
        bd = side["byte_breakdown"]
        if not isinstance(bd, dict) or len(bd) == 0:
            return False, None, None
        bd_sum = 0
        for v in bd.values():
            if not _is_strict_int(v) or v < 0:
                return False, None, None
            bd_sum += v
        if bd_sum != tb:
            return False, None, None
    return True, int(tb), float(tf)


def audit_neg09_paired_stats_and_parity(
    payload: Mapping[str, Any],
    *,
    require_v3_statistical_claims: bool = True,
    max_alpha: float = DEFAULT_V3_ALPHA,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Audit `NEG_09_PAIRED_STATISTICAL_POWER_AND_BASELINE_PARITY` independently from raw item outcomes."""
    reasons: List[str] = []
    details: Dict[str, Any] = {"benchmarks_checked": 0, "per_benchmark": {}}

    raw_benches = payload.get("paired_benchmarks")
    if raw_benches is None:
        if require_v3_statistical_claims:
            reasons.append("NEG_09_MISSING_PAIRED_BENCHMARKS")
            return False, reasons, details
        return True, reasons, details

    if not isinstance(raw_benches, list) or len(raw_benches) == 0:
        reasons.append("NEG_09_MISSING_PAIRED_BENCHMARKS")
        return False, reasons, details

    claimed_win_count = 0
    for idx, rec in enumerate(raw_benches):
        if not isinstance(rec, dict):
            reasons.append("NEG_09_INVALID_PAIRED_BENCHMARK_RECORD")
            continue
        bid = str(rec.get("benchmark_id") or f"benchmark_{idx}")
        claims_win = rec.get("claims_accuracy_win")
        if not isinstance(claims_win, bool):
            reasons.append("NEG_09_INVALID_CLAIMS_WIN_FLAG")
            continue
        if not claims_win:
            details["per_benchmark"][bid] = {"claims_accuracy_win": False, "passed": True}
            continue

        claimed_win_count += 1
        rec_reasons: List[str] = []

        # 1. >= 3 preregistered seeds with exact executed-seed parity
        pre_seeds = rec.get("preregistered_seeds")
        exe_seeds = rec.get("executed_seeds")
        seeds_ok = (
            isinstance(pre_seeds, list)
            and isinstance(exe_seeds, list)
            and len(pre_seeds) >= MIN_PREREGISTERED_SEEDS
            and all(_is_strict_int(s) for s in pre_seeds)
            and all(_is_strict_int(s) for s in exe_seeds)
            and len(set(pre_seeds)) == len(pre_seeds)
            and len(set(exe_seeds)) == len(exe_seeds)
            and set(pre_seeds) == set(exe_seeds)
            and len(pre_seeds) == len(exe_seeds)
        )
        if not seeds_ok:
            rec_reasons.append("NEG_09_INSUFFICIENT_OR_MISMATCHED_SEEDS")

        # 2. Paired item-level outcomes across every executed seed
        raw_out = rec.get("per_seed_paired_outcomes")
        all_diffs: List[int] = []
        per_seed_lens: List[int] = []
        per_seed_deltas: List[float] = []
        n10 = 0
        n01 = 0
        n11 = 0
        n00 = 0
        outcomes_ok = isinstance(raw_out, dict) and seeds_ok
        if outcomes_ok:
            seed_keys = {str(s) for s in exe_seeds}
            if set(raw_out.keys()) != seed_keys:
                outcomes_ok = False
            else:
                for s in exe_seeds:
                    entry = raw_out.get(str(s))
                    if not isinstance(entry, dict):
                        outcomes_ok = False
                        break
                    c_seq = entry.get("candidate_correct")
                    b_seq = entry.get("baseline_correct")
                    if (
                        not isinstance(c_seq, list)
                        or not isinstance(b_seq, list)
                        or len(c_seq) == 0
                        or len(c_seq) != len(b_seq)
                    ):
                        outcomes_ok = False
                        break
                    seed_diff_sum = 0
                    for c, b in zip(c_seq, b_seq):
                        if not (_is_strict_int(c) and c in (0, 1) and _is_strict_int(b) and b in (0, 1)):
                            outcomes_ok = False
                            break
                        diff_i = c - b
                        seed_diff_sum += diff_i
                        all_diffs.append(diff_i)
                        if c == 1 and b == 0:
                            n10 += 1
                        elif c == 0 and b == 1:
                            n01 += 1
                        elif c == 1 and b == 1:
                            n11 += 1
                        else:
                            n00 += 1
                    if not outcomes_ok:
                        break
                    per_seed_lens.append(len(c_seq))
                    per_seed_deltas.append(float(seed_diff_sum) / float(len(c_seq)))

        if not outcomes_ok or len(all_diffs) < 2:
            rec_reasons.append("NEG_09_INVALID_PAIRED_OUTCOMES")
        else:
            # Block unbalanced seed-padding and minority-seed masking (`W2-07-S05-F07`)
            if len(set(per_seed_lens)) != 1:
                rec_reasons.append("NEG_09_UNBALANCED_SEED_ITEM_COUNTS")
            if sum(1 for d in per_seed_deltas if d > 0.0) <= (len(per_seed_deltas) // 2):
                rec_reasons.append("NEG_09_SEED_MAJORITY_NOT_POSITIVE")

        # 3. Exact two-sided McNemar test re-derivation & statistical power
        alpha_raw = rec.get("alpha", DEFAULT_V3_ALPHA)
        alpha_ok = _is_finite_real(alpha_raw) and MIN_BCA_ALPHA <= float(alpha_raw) <= max_alpha
        if not alpha_ok:
            rec_reasons.append("NEG_09_INVALID_ALPHA")

        p_recomputed: Optional[float] = None
        delta_recomputed: Optional[float] = None
        if outcomes_ok and len(all_diffs) >= 2 and alpha_ok:
            delta_recomputed = float(sum(all_diffs)) / float(len(all_diffs))
            p_recomputed = exact_mcnemar_two_sided_p(n10, n01)
            ps = rec.get("paired_summary")
            if not isinstance(ps, dict):
                rec_reasons.append("NEG_09_MCNEMAR_POWER_OR_MISMATCH")
            else:
                rep_p = ps.get("mcnemar_p_two_sided")
                rep_delta = ps.get("accuracy_delta")
                rep_n_total = ps.get("n_items_total")
                rep_n11 = ps.get("n11")
                rep_n10 = ps.get("n10")
                rep_n01 = ps.get("n01")
                rep_n00 = ps.get("n00")
                if (
                    not _is_finite_real(rep_p)
                    or not _is_finite_real(rep_delta)
                    or not _is_strict_int(rep_n_total)
                    or not _is_strict_int(rep_n11)
                    or not _is_strict_int(rep_n10)
                    or not _is_strict_int(rep_n01)
                    or not _is_strict_int(rep_n00)
                    or rep_n_total != len(all_diffs)
                    or rep_n11 != n11
                    or rep_n10 != n10
                    or rep_n01 != n01
                    or rep_n00 != n00
                    or abs(float(rep_p) - p_recomputed) > 1e-9
                    or abs(float(rep_delta) - delta_recomputed) > 1e-9
                ):
                    rec_reasons.append("NEG_09_MCNEMAR_POWER_OR_MISMATCH")
                elif n10 <= n01 or delta_recomputed <= 0.0:
                    rec_reasons.append("NEG_09_NO_POSITIVE_ACCURACY_WIN")
                elif p_recomputed > float(alpha_raw):
                    rec_reasons.append("NEG_09_MCNEMAR_POWER_OR_MISMATCH")

        # 4. Deterministic BCa 95% CI re-derivation & strictly positive lower bound
        bca_recomputed: Optional[Tuple[float, float]] = None
        if outcomes_ok and len(all_diffs) >= 2 and alpha_ok:
            bca = rec.get("bca_ci_95")
            if not isinstance(bca, dict):
                rec_reasons.append("NEG_09_BCA_CI_POWER_OR_MISMATCH")
            else:
                rep_lo = bca.get("low")
                rep_hi = bca.get("high")
                nb = bca.get("n_boot")
                bs = bca.get("boot_seed")
                if (
                    not _is_finite_real(rep_lo)
                    or not _is_finite_real(rep_hi)
                    or not _is_strict_int(nb)
                    or nb < MIN_BCA_BOOTSTRAP_SAMPLES
                    or nb > MAX_BCA_BOOTSTRAP_SAMPLES
                    or not _is_strict_int(bs)
                    or bs < 0
                ):
                    rec_reasons.append("NEG_09_BCA_CI_POWER_OR_MISMATCH")
                else:
                    bca_recomputed = compute_bca_paired_accuracy_ci(
                        all_diffs, n_boot=nb, alpha=float(alpha_raw), boot_seed=bs
                    )
                    if (
                        abs(float(rep_lo) - bca_recomputed[0]) > 1e-6
                        or abs(float(rep_hi) - bca_recomputed[1]) > 1e-6
                        or bca_recomputed[0] <= 0.0
                        or bca_recomputed[0] > bca_recomputed[1]
                    ):
                        rec_reasons.append("NEG_09_BCA_CI_POWER_OR_MISMATCH")

        # 5. Active-gate non-vacuity (`min_diff > 0` across all seeds; `per_seed_min_diff` mandatory, `B06-F07`)
        ag = rec.get("active_gate_check")
        gate_ok = False
        if isinstance(ag, dict):
            md = ag.get("min_diff")
            ps_md = ag.get("per_seed_min_diff")
            if (
                _is_finite_real(md)
                and float(md) > 0.0
                and isinstance(ps_md, dict)
                and seeds_ok
                and set(ps_md.keys()) == {str(s) for s in exe_seeds}
            ):
                vals = [ps_md[str(s)] for s in exe_seeds]
                if all(_is_finite_real(v) and float(v) > 0.0 for v in vals):
                    if abs(min(float(v) for v in vals) - float(md)) <= 1e-12:
                        gate_ok = True
        if not gate_ok:
            rec_reasons.append("NEG_09_VACUOUS_ACTIVE_GATE")

        # 6. Matched total byte/FLOP accounting under the same protocol
        ra = rec.get("resource_accounting")
        res_ok = False
        byte_ratio: Optional[float] = None
        flop_ratio: Optional[float] = None
        if isinstance(ra, dict):
            pid = ra.get("protocol_id")
            if (
                isinstance(pid, str)
                and len(pid.strip()) > 0
                and pid != ABSTAIN_TOKEN
                and ra.get("matched_protocol") is True
            ):
                c_ok, c_bytes, c_flops = _validate_resource_side(ra.get("candidate"), pid)
                b_ok, b_bytes, b_flops = _validate_resource_side(ra.get("baseline"), pid)
                if c_ok and b_ok and c_bytes is not None and b_bytes is not None and c_flops is not None and b_flops is not None:
                    byte_ratio = float(c_bytes) / float(b_bytes)
                    flop_ratio = float(c_flops) / float(b_flops)
                    ratios_ok = True
                    if "max_byte_ratio" in ra and ra["max_byte_ratio"] is not None:
                        mbr = ra["max_byte_ratio"]
                        if not _is_finite_real(mbr) or float(mbr) <= 0.0 or byte_ratio > float(mbr):
                            ratios_ok = False
                    if "max_flop_ratio" in ra and ra["max_flop_ratio"] is not None:
                        mfr = ra["max_flop_ratio"]
                        if not _is_finite_real(mfr) or float(mfr) <= 0.0 or flop_ratio > float(mfr):
                            ratios_ok = False
                    res_ok = ratios_ok
        if not res_ok:
            rec_reasons.append("NEG_09_UNMATCHED_BYTE_FLOP_ACCOUNTING")

        details["per_benchmark"][bid] = {
            "claims_accuracy_win": True,
            "passed": len(rec_reasons) == 0,
            "reason_codes": rec_reasons,
            "n_items": len(all_diffs),
            "n10": n10,
            "n01": n01,
            "recomputed_accuracy_delta": delta_recomputed,
            "recomputed_mcnemar_p_two_sided": p_recomputed,
            "recomputed_bca_ci_95": list(bca_recomputed) if bca_recomputed is not None else None,
            "candidate_to_baseline_byte_ratio": byte_ratio,
            "candidate_to_baseline_flop_ratio": flop_ratio,
        }
        for rc in rec_reasons:
            if rc not in reasons:
                reasons.append(rc)

    details["benchmarks_checked"] = len(raw_benches)
    details["claimed_wins_checked"] = claimed_win_count
    if require_v3_statistical_claims and claimed_win_count == 0 and not reasons:
        reasons.append("NEG_09_NO_CLAIMED_ACCURACY_WIN_EVIDENCE")

    if reasons and "NEG_09_PAIRED_STATISTICAL_POWER_AND_BASELINE_PARITY" not in reasons:
        reasons.insert(0, "NEG_09_PAIRED_STATISTICAL_POWER_AND_BASELINE_PARITY")
    return len(reasons) == 0, reasons, details


def _contains_dev_checksum_only(obj: Any, *, depth: int = 0) -> bool:
    """Recursively scan receipt structures for any `DEV_CHECKSUM_ONLY` marker (case-insensitive)."""
    if depth > 64:
        return True
    if isinstance(obj, str):
        return "DEV_CHECKSUM_ONLY" in obj.upper()
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str) and "DEV_CHECKSUM_ONLY" in k.upper():
                return True
            if _contains_dev_checksum_only(v, depth=depth + 1):
                return True
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if _contains_dev_checksum_only(item, depth=depth + 1):
                return True
    return False


def audit_neg10_external_anchor_and_tree_binding(
    envelope: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    external_anchor: Optional[ExternalMonotonicAnchor] = None,
    expected_anchor_public_key_hex: Optional[str] = None,
    expected_external_checkpoint: Optional[SignedAnchorCheckpoint | Mapping[str, Any]] = None,
    expected_store_key: Optional[str] = None,
    expected_witness_id: Optional[str] = None,
    expected_engine_source_tree_sha256: Optional[str] = None,
    allow_non_publishable_dev: bool = False,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Audit `NEG_10_EXTERNAL_MONOTONIC_ANCHOR_AND_V3_TREE_BINDING`.

    Checks all three mandatory v3.0 bindings:
      10a. External monotonic witness anti-rollback & split-view verification (Wall F3) against
           embedded witness checkpoint, expected checkpoint, and live out-of-band external anchor.
      10b. Live `engine_source_tree_sha256` equality against `compute_engine_source_tree_sha256()`.
      10c. Prohibition of `DEV_CHECKSUM_ONLY` and non-production signing/epistemic modes unless
           explicit non-publishable dev flags and watermarks are present.
    """
    reasons: List[str] = []

    # --- 10a: External monotonic anti-rollback witness ---
    resolved_anchor_pk: Optional[str] = expected_anchor_public_key_hex if isinstance(expected_anchor_public_key_hex, str) else None
    if expected_anchor_public_key_hex is not None and not _is_hex64(expected_anchor_public_key_hex):
        reasons.append("NEG_10_EXTERNAL_ANCHOR_KEY_CONFLICT")
    if external_anchor is not None:
        if resolved_anchor_pk is not None and _is_hex64(resolved_anchor_pk) and not hmac.compare_digest(
            resolved_anchor_pk, external_anchor.public_key_hex
        ):
            reasons.append("NEG_10_EXTERNAL_ANCHOR_KEY_CONFLICT")
        resolved_anchor_pk = external_anchor.public_key_hex

    resolved_witness_id: Optional[str] = expected_witness_id if isinstance(expected_witness_id, str) else None
    if expected_witness_id is not None and not isinstance(expected_witness_id, str):
        reasons.append("NEG_10_EXTERNAL_ANCHOR_WITNESS_ID_CONFLICT")
    if external_anchor is not None:
        if resolved_witness_id is not None and resolved_witness_id != external_anchor.witness_id:
            reasons.append("NEG_10_EXTERNAL_ANCHOR_WITNESS_ID_CONFLICT")
        resolved_witness_id = external_anchor.witness_id
    elif expected_external_checkpoint is not None and resolved_witness_id is None:
        exp_cp_id = _extract_checkpoint_identity(expected_external_checkpoint)
        if exp_cp_id is not None:
            resolved_witness_id = exp_cp_id[0]

    # Wall-F3 witness MUST live inside the cryptographically signed `payload` — never trust an unsigned outer envelope fallback (`W01-A06-F03`)!
    raw_witness = payload.get("external_anchor_witness")
    env_witness = envelope.get("external_anchor_witness")
    if env_witness is not None and raw_witness != env_witness:
        reasons.append("NEG_10_EXTERNAL_ANCHOR_WITNESS_ENVELOPE_CONFLICT")

    anchor_verdict_info: Dict[str, Any] = {"verdict": "REJECT_INVALID_WITNESS", "reason_code": "NOT_EVALUATED"}
    expected_cp_verdict_info: Optional[Dict[str, Any]] = None
    live_anchor_verdict_info: Optional[Dict[str, Any]] = None

    if not isinstance(raw_witness, dict):
        reasons.append("NEG_10_MISSING_EXTERNAL_ANCHOR_WITNESS")
    elif not _is_hex64(resolved_anchor_pk):
        reasons.append("NEG_10_MISSING_EXTERNAL_ANCHOR_PUBLIC_KEY")
    else:
        store_key = raw_witness.get("store_key")
        loc_ep = raw_witness.get("local_epoch")
        loc_tip = raw_witness.get("local_tip_digest")
        cp = raw_witness.get("checkpoint")
        loc_intact = raw_witness.get("local_integrity_ok", True)

        if not isinstance(store_key, str) or not store_key.strip():
            reasons.append("NEG_10_EXTERNAL_ANCHOR_INVALID")
        elif expected_store_key is not None and store_key != expected_store_key:
            reasons.append("NEG_10_EXTERNAL_ANCHOR_STORE_KEY_MISMATCH")
        elif not _is_strict_int(loc_ep) or loc_ep < 0 or not _is_hex64(loc_tip):
            reasons.append("NEG_10_EXTERNAL_ANCHOR_INVALID")
        else:
            # Cross-check payload ledger_tip_digest if declared (strict canonical lowercase hex, `W2-11-S04-F11`)
            if "ledger_tip_digest" in payload and payload["ledger_tip_digest"] is not None:
                lt = payload["ledger_tip_digest"]
                if not _is_hex64(lt) or not hmac.compare_digest(str(lt), str(loc_tip)):
                    reasons.append("NEG_10_EXTERNAL_ANCHOR_ROLLBACK")

            anchor_verdict_info = verify_local_against_external_witness(
                local_epoch=loc_ep,
                local_tip_digest=str(loc_tip),
                checkpoint=cp,
                expected_public_key_hex=str(resolved_anchor_pk),
                expected_store_key=expected_store_key or store_key,
                expected_witness_id=resolved_witness_id,
                local_integrity_ok=bool(loc_intact) if isinstance(loc_intact, bool) else False,
            )
            if anchor_verdict_info["verdict"] == "REJECT_ROLLBACK":
                reasons.append("NEG_10_EXTERNAL_ANCHOR_ROLLBACK")
            elif anchor_verdict_info["verdict"] != "ACCEPT":
                reasons.append("NEG_10_EXTERNAL_ANCHOR_INVALID")

            embedded_id = _extract_checkpoint_identity(cp) if anchor_verdict_info["verdict"] == "ACCEPT" else None

            # Compare independently against BOTH expected_external_checkpoint AND live external_anchor (`B06-F02`, `W2-07-S05-F01`)
            if expected_external_checkpoint is not None:
                expected_cp_verdict_info = verify_local_against_external_witness(
                    local_epoch=loc_ep,
                    local_tip_digest=str(loc_tip),
                    checkpoint=expected_external_checkpoint,
                    expected_public_key_hex=str(resolved_anchor_pk),
                    expected_store_key=expected_store_key or store_key,
                    expected_witness_id=resolved_witness_id,
                    local_integrity_ok=bool(loc_intact) if isinstance(loc_intact, bool) else False,
                )
                live_anchor_verdict_info = expected_cp_verdict_info
                if expected_cp_verdict_info["verdict"] == "REJECT_ROLLBACK":
                    if "NEG_10_EXTERNAL_ANCHOR_ROLLBACK" not in reasons:
                        reasons.append("NEG_10_EXTERNAL_ANCHOR_ROLLBACK")
                elif expected_cp_verdict_info["verdict"] != "ACCEPT":
                    if "NEG_10_EXTERNAL_ANCHOR_INVALID" not in reasons:
                        reasons.append("NEG_10_EXTERNAL_ANCHOR_INVALID")
                else:
                    exp_id = _extract_checkpoint_identity(expected_external_checkpoint)
                    if embedded_id is not None and exp_id is not None and embedded_id != exp_id:
                        if "NEG_10_EXTERNAL_ANCHOR_SPLIT_VIEW_CONFLICT" not in reasons:
                            reasons.append("NEG_10_EXTERNAL_ANCHOR_SPLIT_VIEW_CONFLICT")

            if external_anchor is not None:
                live_latest: Optional[SignedAnchorCheckpoint] = None
                try:
                    live_latest = external_anchor.latest_checkpoint(expected_store_key or store_key)
                except (ExternalAnchorError, ValueError, OSError, json.JSONDecodeError):
                    if "NEG_10_EXTERNAL_ANCHOR_INVALID" not in reasons:
                        reasons.append("NEG_10_EXTERNAL_ANCHOR_INVALID")
                else:
                    if live_latest is None:
                        if "NEG_10_EXTERNAL_ANCHOR_NOT_PUBLISHED" not in reasons:
                            reasons.append("NEG_10_EXTERNAL_ANCHOR_NOT_PUBLISHED")
                    else:
                        live_latest_verdict_info = verify_local_against_external_witness(
                            local_epoch=loc_ep,
                            local_tip_digest=str(loc_tip),
                            checkpoint=live_latest,
                            expected_public_key_hex=str(resolved_anchor_pk),
                            expected_store_key=expected_store_key or store_key,
                            expected_witness_id=resolved_witness_id,
                            local_integrity_ok=bool(loc_intact) if isinstance(loc_intact, bool) else False,
                        )
                        live_anchor_verdict_info = live_latest_verdict_info
                        if live_latest_verdict_info["verdict"] == "REJECT_ROLLBACK":
                            if "NEG_10_EXTERNAL_ANCHOR_ROLLBACK" not in reasons:
                                reasons.append("NEG_10_EXTERNAL_ANCHOR_ROLLBACK")
                        elif live_latest_verdict_info["verdict"] != "ACCEPT":
                            if "NEG_10_EXTERNAL_ANCHOR_INVALID" not in reasons:
                                reasons.append("NEG_10_EXTERNAL_ANCHOR_INVALID")
                        else:
                            live_id = _extract_checkpoint_identity(live_latest)
                            if embedded_id is not None and live_id is not None and embedded_id != live_id:
                                if "NEG_10_EXTERNAL_ANCHOR_SPLIT_VIEW_CONFLICT" not in reasons:
                                    reasons.append("NEG_10_EXTERNAL_ANCHOR_SPLIT_VIEW_CONFLICT")

    # --- 10b: Live engine_source_tree_sha256 binding ---
    live_tree_sha = (
        expected_engine_source_tree_sha256
        if expected_engine_source_tree_sha256 is not None
        else compute_engine_source_tree_sha256()
    )
    env_anchors = payload.get("environment_anchors")
    is_bench_schema = _get_benchmark_envelope_schema(dict(envelope) if isinstance(envelope, Mapping) else envelope) is not None
    if isinstance(env_anchors, dict):
        claimed_tree_sha = env_anchors.get("engine_source_tree_sha256")
        claimed_kernel_sha = env_anchors.get("kernel_source_sha256")
        top_tree_sha = payload.get("engine_source_tree_sha256")
        top_tree_consistent = (top_tree_sha is None) or (
            _is_hex64(top_tree_sha)
            and _is_hex64(claimed_tree_sha)
            and hmac.compare_digest(str(top_tree_sha), str(claimed_tree_sha))
        )
    elif env_anchors is None and is_bench_schema:
        claimed_tree_sha = payload.get("engine_source_tree_sha256")
        claimed_kernel_sha = None
        top_tree_consistent = True
    else:
        claimed_tree_sha = None
        claimed_kernel_sha = None
        top_tree_consistent = False
    tree_match = (
        top_tree_consistent
        and _is_hex64(live_tree_sha)
        and _is_hex64(claimed_tree_sha)
        and hmac.compare_digest(str(claimed_tree_sha), str(live_tree_sha))
        and (
            claimed_kernel_sha is None
            or (_is_hex64(claimed_kernel_sha) and hmac.compare_digest(str(claimed_kernel_sha), str(live_tree_sha)))
        )
    )
    if not tree_match:
        reasons.append("NEG_10_ENGINE_SOURCE_TREE_SHA_MISMATCH")

    # --- 10c: DEV_CHECKSUM_ONLY & positive production allowlist for signing/key-origin modes (`B06-F03`, `W1-11-S05-F03`, `W2-11-S04-F02`) ---
    ed_sig_env = envelope.get("ed25519_signature")
    ed_sig_env_ko = ed_sig_env.get("key_origin") if isinstance(ed_sig_env, dict) else None
    ed_sig_pay = payload.get("ed25519_signature")
    ed_sig_pay_ko = ed_sig_pay.get("key_origin") if isinstance(ed_sig_pay, dict) else None
    signing_mode_fields = (
        envelope.get("signing_mode"),
        envelope.get("signing_key_mode"),
        envelope.get("key_origin"),
        ed_sig_env_ko,
        payload.get("signing_mode"),
        payload.get("signing_key_mode"),
        payload.get("key_origin"),
        ed_sig_pay_ko,
        env_anchors.get("signing_key_mode") if isinstance(env_anchors, dict) else None,
        env_anchors.get("signing_mode") if isinstance(env_anchors, dict) else None,
        env_anchors.get("key_origin") if isinstance(env_anchors, dict) else None,
    )
    # Reject conflicting outer, signed-payload, payload.environment_anchors, and ed25519_signature signing mode / key_origin declarations (`W3-04-S05-F02`)
    env_anchors_d = env_anchors if isinstance(env_anchors, dict) else {}
    for field_name in ("signing_mode", "signing_key_mode", "key_origin"):
        vals: List[Any] = []
        for candidate in (
            envelope.get(field_name),
            payload.get(field_name),
            env_anchors_d.get(field_name),
        ):
            if candidate is not None:
                vals.append(candidate)
        if field_name == "key_origin":
            if ed_sig_env_ko is not None:
                vals.append(ed_sig_env_ko)
            if ed_sig_pay_ko is not None:
                vals.append(ed_sig_pay_ko)
        if len(vals) > 1 and any(v != vals[0] for v in vals[1:]):
            if "NEG_10_SIGNING_MODE_CONFLICT" not in reasons:
                reasons.append("NEG_10_SIGNING_MODE_CONFLICT")

    dev_signing_mode_found = (
        any(_is_non_prod_signing_mode(m) for m in signing_mode_fields if m is not None)
        or _is_non_prod_epistemic_tag(payload.get("epistemic_tag"))
        or (is_bench_schema and all(m is None for m in signing_mode_fields))
    )
    dev_checksum_found = _contains_dev_checksum_only(envelope)
    explicit_non_pub_watermark = (
        envelope.get("non_publishable_dev") is True and payload.get("non_publishable_dev") is True
    )
    if dev_checksum_found and not (allow_non_publishable_dev and explicit_non_pub_watermark):
        reasons.append("NEG_10_DEV_CHECKSUM_ONLY_FORBIDDEN")
    if dev_signing_mode_found and not (allow_non_publishable_dev and explicit_non_pub_watermark):
        if "NEG_10_DEV_SIGNING_MODE_FORBIDDEN" not in reasons:
            reasons.append("NEG_10_DEV_SIGNING_MODE_FORBIDDEN")

    if reasons and "NEG_10_EXTERNAL_MONOTONIC_ANCHOR_AND_V3_TREE_BINDING" not in reasons:
        reasons.insert(0, "NEG_10_EXTERNAL_MONOTONIC_ANCHOR_AND_V3_TREE_BINDING")

    details: Dict[str, Any] = {
        "embedded_anchor_verdict": anchor_verdict_info,
        "expected_checkpoint_verdict": expected_cp_verdict_info,
        "live_anchor_verdict": live_anchor_verdict_info,
        "live_engine_source_tree_sha256": live_tree_sha,
        "claimed_engine_source_tree_sha256": claimed_tree_sha,
        "engine_source_tree_match": tree_match,
        "dev_checksum_only_detected": dev_checksum_found,
        "dev_signing_mode_detected": dev_signing_mode_found,
        "non_publishable_dev_authorized": bool(allow_non_publishable_dev and explicit_non_pub_watermark),
    }
    return len(reasons) == 0, reasons, details


def classify_receipt_profile(document: Any) -> Tuple[str, Optional[str]]:
    """Classify an incoming receipt document ahead of v3 envelope verification (`W1-11-S04-F04`).

    Separates supported v3 benchmark and legacy SR-47 envelopes from unsupported foreign
    wrapped schemas or flat signed documents (such as standalone Loom admission/deletion
    receipts, which have dedicated verifiers) so unsupported formats fail closed with
    `NEG_00_UNSUPPORTED_RECEIPT_SCHEMA` instead of misleading legacy signature/control errors.
    """
    if not isinstance(document, dict):
        return "INVALID_DOCUMENT", None
    from .silicon import _BENCHMARK_ENVELOPE_SCHEMAS

    payload = document.get("payload")
    if isinstance(payload, dict):
        # Reject conflicting schema vs schema_version on outer envelope (`W2-07-S05-F06`)
        doc_s = document.get("schema")
        doc_sv = document.get("schema_version")
        if (
            isinstance(doc_s, str)
            and doc_s.strip()
            and isinstance(doc_sv, str)
            and doc_sv.strip()
            and doc_s != doc_sv
        ):
            return "UNSUPPORTED_WRAPPED_SCHEMA", f"{doc_s}!={doc_sv}"
        # V3_BENCHMARK_ENVELOPE MUST be declared on the outer envelope (`W2-07-S05-F06`)
        for key in ("schema", "schema_version"):
            val = document.get(key)
            if isinstance(val, str) and val in _BENCHMARK_ENVELOPE_SCHEMAS:
                return "V3_BENCHMARK_ENVELOPE", val
        # Reject payload-only benchmark schema declarations (never elevate to V3_BENCHMARK_ENVELOPE)
        for key in ("schema", "schema_version", "protocol"):
            pval = payload.get(key)
            if isinstance(pval, str) and pval in _BENCHMARK_ENVELOPE_SCHEMAS:
                return "UNSUPPORTED_WRAPPED_SCHEMA", pval
        has_sr47_markers = ("tests" in payload) or ("environment_anchors" in payload)
        for src in (document, payload):
            for key in ("schema", "schema_version", "protocol"):
                val = src.get(key)
                if isinstance(val, str) and val.strip():
                    if not has_sr47_markers:
                        return "UNSUPPORTED_WRAPPED_SCHEMA", val
        return "V3_SR47_ENVELOPE", None

    keys = set(document.keys())
    if {"claim_id", "source_id", "verdict", "signature"}.issubset(keys):
        return "LOOM_ADMISSION_RECEIPT", "loom.admission.v1"
    if {"source_id", "steps", "obstruction", "signature"}.issubset(keys):
        return "LOOM_DELETION_BUNDLE", "loom.deletion.v1"
    for key in ("schema", "schema_version", "protocol"):
        val = document.get(key)
        if isinstance(val, str) and val.strip():
            return "UNSUPPORTED_FLAT_SCHEMA", val
    return "INVALID_PAYLOAD_STRUCTURE", None


def audit_v3_receipt_envelope(
    envelope: Any,
    expected_manifest_sha: Optional[str] = None,
    *,
    manifest_path: Optional[Path | str] = None,
    root_credential: Optional[RootCredential] = None,
    expected_public_key_hex: Optional[str] = None,
    external_anchor: Optional[ExternalMonotonicAnchor] = None,
    expected_anchor_public_key_hex: Optional[str] = None,
    expected_external_checkpoint: Optional[SignedAnchorCheckpoint | Mapping[str, Any]] = None,
    expected_store_key: Optional[str] = None,
    expected_witness_id: Optional[str] = None,
    expected_engine_source_tree_sha256: Optional[str] = None,
    require_live_gpu_anchors: bool = False,
    expected_script_sha: Optional[str] = None,
    require_complete_stages: bool = True,
    require_kill_bars_passed: bool = True,
    require_v3_statistical_claims: bool = True,
    allow_embedded_manifest: bool = False,
    require_signature: bool = True,
    allow_non_publishable_dev: bool = False,
) -> Dict[str, Any]:
    """Master Jubilee AI v3.0 Fail-Closed Receipt Auditor enforcing ALL TEN gates (`NEG_01..NEG_10`)."""
    profile, declared_schema = classify_receipt_profile(envelope)
    if profile in (
        "UNSUPPORTED_WRAPPED_SCHEMA",
        "UNSUPPORTED_FLAT_SCHEMA",
        "LOOM_ADMISSION_RECEIPT",
        "LOOM_DELETION_BUNDLE",
    ):
        return {
            "verdict": "REJECT_ABSTAIN",
            "publishable": False,
            "receipt_profile": profile,
            "declared_schema": declared_schema,
            "reason_codes": ["NEG_00_UNSUPPORTED_RECEIPT_SCHEMA"],
            "checks": {
                "NEG_00_supported_receipt_schema": False,
                "NEG_09_paired_statistical_power_and_baseline_parity": False,
                "NEG_10_external_monotonic_anchor_and_v3_tree_binding": False,
            },
            "neg09_details": {},
            "neg10_details": {},
            "base_v22_audit": None,
        }

    live_tree_sha = (
        expected_engine_source_tree_sha256
        if expected_engine_source_tree_sha256 is not None
        else compute_engine_source_tree_sha256()
    )

    base_res = audit_signed_receipt_envelope(
        envelope,
        expected_manifest_sha=expected_manifest_sha,
        manifest_path=manifest_path,
        root_credential=root_credential,
        expected_public_key_hex=expected_public_key_hex,
        require_live_gpu_anchors=require_live_gpu_anchors,
        expected_kernel_sha=live_tree_sha,
        expected_script_sha=expected_script_sha,
        require_complete_stages=require_complete_stages,
        require_kill_bars_passed=require_kill_bars_passed,
        allow_embedded_manifest=allow_embedded_manifest,
        require_signature=require_signature,
        allow_dev_signing_mode=allow_non_publishable_dev,
    )

    checks: Dict[str, bool] = dict(base_res["checks"])
    reasons: List[str] = list(base_res["reason_codes"])

    if not isinstance(envelope, dict) or not isinstance(envelope.get("payload"), dict):
        checks["NEG_09_paired_statistical_power_and_baseline_parity"] = False
        checks["NEG_10_external_monotonic_anchor_and_v3_tree_binding"] = False
        return {
            "verdict": "REJECT_ABSTAIN",
            "publishable": False,
            "reason_codes": reasons,
            "checks": checks,
            "neg09_details": {},
            "neg10_details": {},
            "base_v22_audit": base_res,
        }

    # Ensure canonical JSON finiteness before v3 checks
    try:
        sanitize_for_json(envelope)
    except (ValueError, TypeError, RecursionError):
        checks["NEG_09_paired_statistical_power_and_baseline_parity"] = False
        checks["NEG_10_external_monotonic_anchor_and_v3_tree_binding"] = False
        if "NEG_00_NON_CANONICAL_OR_NONFINITE_ENVELOPE" not in reasons:
            reasons.append("NEG_00_NON_CANONICAL_OR_NONFINITE_ENVELOPE")
        return {
            "verdict": "REJECT_ABSTAIN",
            "publishable": False,
            "reason_codes": reasons,
            "checks": checks,
            "neg09_details": {},
            "neg10_details": {},
            "base_v22_audit": base_res,
        }

    payload = envelope["payload"]

    # Enforce strict canonical lowercase hex across benchmark envelope digest/key/signature fields (`W2-11-S04-F11`)
    if profile == "V3_BENCHMARK_ENVELOPE":
        for hfield in ("canonical_payload_sha256", "ed25519_public_key_hex"):
            hv = envelope.get(hfield)
            if hv is not None and not _is_hex64(hv):
                if "NEG_00_NON_CANONICAL_HEX" not in reasons:
                    reasons.append("NEG_00_NON_CANONICAL_HEX")
        sig_hex = envelope.get("ed25519_signature_hex")
        if sig_hex is not None and not _is_hex128(sig_hex):
            if "NEG_00_NON_CANONICAL_HEX" not in reasons:
                reasons.append("NEG_00_NON_CANONICAL_HEX")
        m_hex = payload.get("manifest_sha256")
        if m_hex is not None and not _is_hex64(m_hex):
            if "NEG_00_NON_CANONICAL_HEX" not in reasons:
                reasons.append("NEG_00_NON_CANONICAL_HEX")

    neg09_ok, neg09_reasons, neg09_details = audit_neg09_paired_stats_and_parity(
        payload,
        require_v3_statistical_claims=require_v3_statistical_claims,
    )
    checks["NEG_09_paired_statistical_power_and_baseline_parity"] = neg09_ok
    for rc in neg09_reasons:
        if rc not in reasons:
            reasons.append(rc)

    neg10_ok, neg10_reasons, neg10_details = audit_neg10_external_anchor_and_tree_binding(
        envelope,
        payload,
        external_anchor=external_anchor,
        expected_anchor_public_key_hex=expected_anchor_public_key_hex,
        expected_external_checkpoint=expected_external_checkpoint,
        expected_store_key=expected_store_key,
        expected_witness_id=expected_witness_id,
        expected_engine_source_tree_sha256=live_tree_sha,
        allow_non_publishable_dev=allow_non_publishable_dev,
    )
    checks["NEG_10_external_monotonic_anchor_and_v3_tree_binding"] = neg10_ok
    for rc in neg10_reasons:
        if rc not in reasons:
            reasons.append(rc)

    verdict = "ACCEPT" if len(reasons) == 0 else "REJECT_ABSTAIN"
    is_dev_marked = bool(
        neg10_details.get("dev_checksum_only_detected")
        or neg10_details.get("dev_signing_mode_detected")
        or envelope.get("non_publishable_dev") is True
        or payload.get("non_publishable_dev") is True
    )
    publishable = verdict == "ACCEPT" and not is_dev_marked

    return {
        "verdict": verdict,
        "publishable": publishable,
        "receipt_profile": profile,
        "declared_schema": declared_schema,
        "reason_codes": reasons,
        "checks": checks,
        "neg09_details": neg09_details,
        "neg10_details": neg10_details,
        "base_v22_audit": base_res,
    }


__all__ = [
    "DEFAULT_V3_ALPHA",
    "MIN_BCA_BOOTSTRAP_SAMPLES",
    "MIN_PREREGISTERED_SEEDS",
    "audit_neg09_paired_stats_and_parity",
    "audit_neg10_external_anchor_and_tree_binding",
    "audit_v3_receipt_envelope",
    "build_paired_benchmark_record",
    "classify_receipt_profile",
    "compute_bca_paired_accuracy_ci",
    "exact_mcnemar_two_sided_p",
]
