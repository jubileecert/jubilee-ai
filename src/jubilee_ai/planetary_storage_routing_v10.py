"""Jubilee AI v10.0 — Planetary Storage, Omitted-Sibling Compression, Zero-FN Routing & Causal Relativity.

Pure-NumPy + Python stdlib production implementations of Crown Theorems 1, 4, and 5
together with Open Frontiers V10-D01, V10-D02, and V10-D08:

- ``OmittedSiblingBlockAnchorStore`` (``V10-D01``, ``CT5``):
  Exact cold-canonical (``DelSHA == 0``) compressed vector store funding local block
  anchors from omitted sibling sum-to-zero contrasts (``c_j = b S_j - S``). Achieves
  ``O(1)`` worst-case record rewrites (``1 + (b - 1) * k``) while strictly improving
  the VI.1 per-level bit budget.

- ``TernaryDifferenceCohortTree`` (``V10-D01``, ``CT5``, cross-audit Re-Check #2):
  Exact branching-factor optimizer proving ternary ``b* = 3`` beats binary ``b = 2``
  for immediate erasure at planetary scale (``60`` vs ``62`` rewrites at ``U = 1.5B``),
  plus synchronized re-encoding epochs achieving global cold-rebuild equality per
  latency window ``tau``.

- ``CanonicalCoveringZeroFNRouter`` (``V10-D02``, ``CT4``, cross-audit Re-Check #1):
  Deterministic canonical (``DelSHA == 0``) zero-false-negative geometric router with
  both (a) Packing-Number Ratio Guard (``r < 1/2 => 1`` bucket; explicitly auditing
  the 3D icosahedron ``r = 0.951`` and ``E8`` ``241``-survivor regimes) and
  (b) Single-Read ``(1 + eps)`` Covering-Replication mode returning exact measured
  lattice posting counts (separately exposing the theoretical ``V10-D02`` volume-expansion
  lower-bound base ``1 + 2/eps``).

- ``ConeColdWatermarkReplica`` & ``BalancedTradeClosureAuditor`` (``CT1``, ``V10-D08``):
  Multi-region ``Cone == Cold`` served-view watermark replica enforcing erasure at
  ``Delta_hr`` and finality at region eccentricity, plus formal-audit's exact integer
  Finite Balanced-Trade Closure decision procedure (detecting non-additive 3-switch
  gadgets and certifying the minimal ``6/5`` additive lift).
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np


def _require_pos_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_nonneg_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative real, got {value!r}")
    return float(value)


def _require_pos_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive real, got {value!r}")
    return float(value)


def _to_exact_time(value: Union[int, float, Fraction], name: str) -> Fraction:
    """Convert int/Fraction/finite float timestamp to exact Fraction (zero 2^53+1 rounding)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real timestamp, not bool: {value!r}")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return Fraction(f)
    raise ValueError(f"{name} must be an int, Fraction, or finite float, got {type(value).__name__}")


@dataclass(frozen=True)
class BlockEditReceipt:
    """Audit receipt for a single slot substitution/deletion in OmittedSiblingBlockAnchorStore."""

    slot_index: int
    block_index: int
    records_written: int
    worst_case_record_bound: int
    canonical_sha256: str


def _encode_exact_int_framed(v: int) -> bytes:
    """Binary length-prefixed signed big-int encoding (immune to Python's 4,300-digit str() limit)."""
    blen = max(1, (v.bit_length() + 8) // 8)
    raw = v.to_bytes(blen, "big", signed=True)
    return struct.pack("<I", len(raw)) + raw


def _fmt_int_safe(v: int) -> str:
    return f"<int:{v.bit_length()}b>" if v.bit_length() > 128 else str(v)


def _int_to_finite_float(v: int, name: str) -> float:
    try:
        out = float(v)
    except OverflowError as exc:
        raise ValueError(f"{name} overflowed float64 bounds.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} overflowed float64 bounds.")
    return out


def _scaled_int_ldexp(n: int, neg_shift: int, name: str) -> float:
    """Compute exact single-RNE float64(n * 2^(-neg_shift)) for arbitrary non-negative ints without OverflowError."""
    if n < 0:
        raise ValueError(f"{name} must be non-negative.")
    if n == 0:
        return 0.0
    eff_bits = n.bit_length() - neg_shift
    if eff_bits < -1080:
        return 0.0
    if eff_bits > 1025:
        raise ValueError(f"{name} overflowed float64 bounds.")
    # Compress n to <= 61 bits while preserving an exact sticky bit for IEEE-754 binary64 RNE (`W4-04-S03-F01`).
    drop = max(0, n.bit_length() - 60)
    if drop == 0:
        q = Fraction(n, 1 << neg_shift) if neg_shift >= 0 else Fraction(n << (-neg_shift), 1)
    else:
        hi = n >> drop
        has_sticky = (hi << drop) != n
        hi_sticky = (hi << 1) | (1 if has_sticky else 0)
        rem_shift = neg_shift - drop + 1
        q = Fraction(hi_sticky, 1 << rem_shift) if rem_shift >= 0 else Fraction(hi_sticky << (-rem_shift), 1)
    out = _fraction_to_float_safe(q)
    if not math.isfinite(out):
        raise ValueError(f"{name} overflowed float64 bounds.")
    return out


def _signed_scaled_int_ldexp(n: int, neg_shift: int, name: str) -> float:
    if n == 0:
        return 0.0
    if n < 0:
        return -_scaled_int_ldexp(-n, neg_shift, name)
    return _scaled_int_ldexp(n, neg_shift, name)


def _dyadic_pair_sign(a: int, sa: int, b: int, sb: int) -> int:
    """Exact sign in {-1, 0, +1} of a*2^(-sa) + b*2^(-sb) without huge shift allocation."""
    if a == 0 and b == 0:
        return 0
    if a == 0:
        return 1 if b > 0 else -1
    if b == 0:
        return 1 if a > 0 else -1
    if (a > 0) == (b > 0):
        return 1 if a > 0 else -1
    ma = abs(a).bit_length() - 1 - sa
    mb = abs(b).bit_length() - 1 - sb
    if ma > mb + 1:
        return 1 if a > 0 else -1
    if mb > ma + 1:
        return 1 if b > 0 else -1
    # |ma - mb| <= 1 => |sa - sb| is bounded by max(bit_length) + 2
    if sb >= sa:
        tot = (a << (sb - sa)) + b
    else:
        tot = a + (b << (sa - sb))
    return 0 if tot == 0 else (1 if tot > 0 else -1)


def _dyadic_terms_to_f64_rne(terms: Sequence[Tuple[int, int]], name: str) -> float:
    """Exact single-RNE binary64 evaluation of sum(coeff_i * 2^(-neg_shift_i)) without huge shift allocation."""
    by_shift: Dict[int, int] = {}
    for coeff, neg_shift in terms:
        if coeff != 0:
            by_shift[neg_shift] = by_shift.get(neg_shift, 0) + coeff
    cur = [(c, s) for s, c in by_shift.items() if c != 0]
    while len(cur) > 1:
        cur.sort(key=lambda t: abs(t[0]).bit_length() - 1 - t[1], reverse=True)
        c0, s0 = cur[0]
        c1, s1 = cur[1]
        m0 = abs(c0).bit_length() - 1 - s0
        m1 = abs(c1).bit_length() - 1 - s1
        if m0 + len(cur).bit_length() < -1076:
            return 0.0
        ulp_pos = max(m0 - 52, -1074)
        # If the second-largest term is within 64 bits of m0 (or near subnormal floor), combine exactly
        if m1 >= min(m0 - 64, ulp_pos - 8):
            if s1 >= s0:
                comb_c = (c0 << (s1 - s0)) + c1
                comb_s = s1
            else:
                comb_c = c0 + (c1 << (s0 - s1))
                comb_s = s0
            rest = cur[2:]
            if comb_c != 0:
                rest.append((comb_c, comb_s))
            cur = rest
            continue
        # Otherwise ALL remaining terms (1 or 2) are strictly < 2^(ulp_pos - 6) < 1/32 half-ULP of (c0, s0)
        if len(cur) == 2:
            tail_sgn = 1 if c1 > 0 else -1
        else:
            tail_sgn = _dyadic_pair_sign(c1, s1, cur[2][0], cur[2][1])
        if tail_sgn == 0:
            return _signed_scaled_int_ldexp(c0, s0, name)
        sticky_s = max(s0, -(ulp_pos - 6))
        c_aug = (c0 << (sticky_s - s0)) + tail_sgn
        return _signed_scaled_int_ldexp(c_aug, sticky_s, name)
    if not cur:
        return 0.0
    return _signed_scaled_int_ldexp(cur[0][0], cur[0][1], name)


def _fraction_to_float_safe(q: Fraction) -> float:
    try:
        return float(q)
    except OverflowError:
        return math.inf if q.numerator > 0 else -math.inf


class OmittedSiblingBlockAnchorStore:
    """Exact cold-canonical (DelSHA == 0) omitted-sibling block-anchor compressed store (V10-D01).

    Partitions ``num_blocks * (branching ** block_height)`` integer vector slots into
    independent blocks of size ``b^k``. Each block stores:
      - 1 block total ``S`` (replacing the entire discarded upper tree), and
      - ONLY the first ``b - 1`` scaled contrasts ``c_j = b * S_j - S`` at each internal node
        (omitting the ``b``-th sibling because ``sum_j c_j == 0``!).

    Decoding any leaf requires at most ``1 + (b - 1) * k`` record reads and recovers
    every coordinate bit-identically via exact integer division ``(S + c_j) // b``.
    Replacing or excising any leaf modifies at most ``1 + (b - 1) * k`` records
    (``O(1)`` independent of planetary population ``U``!) with exact ``DelSHA == 0``.
    """

    DEFAULT_MAX_TOTAL_SCALARS: int = 16_000_000

    def __init__(
        self,
        num_blocks: int,
        dim: int,
        branching: int = 2,
        block_height: int = 4,
        *,
        max_total_scalars: int = DEFAULT_MAX_TOTAL_SCALARS,
    ) -> None:
        self.num_blocks = _require_pos_int(num_blocks, "num_blocks")
        self.dim = _require_pos_int(dim, "dim")
        self.branching = _require_pos_int(branching, "branching")
        if self.branching < 2:
            raise ValueError(f"branching must be >= 2, got {self.branching}")
        self.block_height = _require_pos_int(block_height, "block_height")
        max_sc = _require_pos_int(max_total_scalars, "max_total_scalars")
        # Bound branching ** block_height BEFORE exponentiation / eager allocation (`W2-10-S05-F08`)
        if self.block_height * math.log2(self.branching) > 30.0:
            raise ValueError(
                f"block_size={_fmt_int_safe(self.branching)}^{_fmt_int_safe(self.block_height)} exceeds allocation safety limit (2^30)."
            )
        self.block_size = self.branching ** self.block_height
        self.num_slots = self.num_blocks * self.block_size
        total_scalars = self.num_slots * self.dim
        if total_scalars > max_sc:
            raise ValueError(
                f"Store scalar allocation ({total_scalars}) exceeds max_total_scalars ({max_sc})."
            )
        self.worst_case_writes = 1 + (self.branching - 1) * self.block_height

        # Per block: exact arbitrary-precision Python ints so large values NEVER wrap int64 (C10-08)
        #   _block_totals[blk]: List[int] of length dim
        #   _contrasts[blk][level][node_idx][sib_idx]: List[int] of length dim
        self._block_totals: List[List[int]] = [
            [0] * self.dim for _ in range(self.num_blocks)
        ]
        self._contrasts: List[List[List[List[List[int]]]]] = []
        for _ in range(self.num_blocks):
            levels: List[List[List[List[int]]]] = []
            for lvl in range(self.block_height):
                n_nodes = self.branching ** lvl
                levels.append(
                    [[[0] * self.dim for _ in range(self.branching - 1)] for _ in range(n_nodes)]
                )
            self._contrasts.append(levels)
        # Incremental per-block SHA-256 digests make replace_slot & cold_build O(block_size * dim) (`W2-10-S05-F08`)
        zero_blk_digest = self._compute_block_digest(0)
        self._block_digests: List[bytes] = [zero_blk_digest] * self.num_blocks

    def _compute_block_digest(self, blk: int) -> bytes:
        """Binary length-framed SHA-256 of block `blk` (zero 4,300-digit str() DoS, `W2-10-S05-F03`)."""
        h = hashlib.sha256(b"OSBA_BLK_V2\x00")
        for v in self._block_totals[blk]:
            h.update(_encode_exact_int_framed(v))
        for lvl in range(self.block_height):
            for node in self._contrasts[blk][lvl]:
                for sib in node:
                    for v in sib:
                        h.update(_encode_exact_int_framed(v))
        return h.digest()

    @staticmethod
    def _validate_exact_int_vector(vec: Sequence[int], dim: int) -> List[int]:
        """Strictly validate a 1D exact integer vector (rejecting bool, float, non-1D)."""
        if isinstance(vec, np.ndarray):
            if vec.ndim != 1 or vec.shape[0] != dim:
                raise ValueError(f"Expected 1D integer vector of length {dim}, got shape {vec.shape}")
            if vec.dtype == np.bool_ or not (np.issubdtype(vec.dtype, np.integer) or vec.dtype == object):
                raise TypeError(f"Expected integer dtype, got {vec.dtype}")
            items = vec.tolist()
        else:
            if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes, bytearray, memoryview)):
                raise TypeError(f"Expected sequence of integers, got {type(vec).__name__}")
            items = list(vec)
            if len(items) != dim:
                raise ValueError(f"Expected integer vector of length {dim}, got {len(items)}")
        out: List[int] = []
        for v in items:
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
                raise TypeError(f"Slot entries must be strict integers (no bool/float), got {v!r} ({type(v).__name__})")
            out.append(int(v))
        return out

    def _decode_path_totals(self, blk: int, local_slot: int) -> Tuple[List[int], List[int], List[List[int]]]:
        """Decode exact arbitrary-precision subtree totals along the path from block root to `local_slot`."""
        b = self.branching
        k = self.block_height
        digits: List[int] = [0] * k
        tmp = local_slot
        for lvl in range(k - 1, -1, -1):
            digits[lvl] = tmp % b
            tmp //= b

        node_indices: List[int] = []
        totals: List[List[int]] = [list(self._block_totals[blk])]
        node_idx = 0
        for lvl in range(k):
            node_indices.append(node_idx)
            parent_tot = totals[-1]
            c_kept = self._contrasts[blk][lvl][node_idx]
            child_digit = digits[lvl]
            if child_digit < b - 1:
                c_child = c_kept[child_digit]
            else:
                # Omitted sibling identity: c_{b-1} = -sum_{j=0}^{b-2} c_j
                c_child = [-sum(c_kept[j][d] for j in range(b - 1)) for d in range(self.dim)]
            child_tot: List[int] = []
            for d in range(self.dim):
                numer = parent_tot[d] + c_child[d]
                if numer % b != 0:
                    raise RuntimeError("Exact sibling divisibility invariant violated")
                child_tot.append(numer // b)
            totals.append(child_tot)
            node_idx = node_idx * b + child_digit
        return digits, node_indices, totals

    def decode_slot_exact(self, slot_index: int) -> List[int]:
        """Decode exact arbitrary-precision Python integer vector at `slot_index`."""
        if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not (0 <= slot_index < self.num_slots):
            raise IndexError(f"slot_index {slot_index} out of range [0, {self.num_slots})")
        blk = slot_index // self.block_size
        local = slot_index % self.block_size
        _, _, totals = self._decode_path_totals(blk, local)
        return list(totals[-1])

    def decode_slot(self, slot_index: int) -> np.ndarray:
        """Decode exact integer vector at `slot_index` using <= 1 + (b - 1) * k reads."""
        vals = self.decode_slot_exact(slot_index)
        if all(-(1 << 63) <= v < (1 << 63) for v in vals):
            return np.array(vals, dtype=np.int64)
        return np.array(vals, dtype=object)

    def _apply_slot_update(self, slot_index: int, val: List[int]) -> Tuple[int, int]:
        blk = slot_index // self.block_size
        local = slot_index % self.block_size
        digits, node_indices, totals = self._decode_path_totals(blk, local)
        delta = [val[d] - totals[-1][d] for d in range(self.dim)]
        if not any(delta):
            return blk, 0

        b = self.branching
        writes = 1
        bt = self._block_totals[blk]
        for d in range(self.dim):
            bt[d] += delta[d]
        for lvl in range(self.block_height):
            nidx = node_indices[lvl]
            cd = digits[lvl]
            c_kept = self._contrasts[blk][lvl][nidx]
            for j in range(b - 1):
                cj = c_kept[j]
                if j == cd:
                    for d in range(self.dim):
                        cj[d] += (b - 1) * delta[d]
                else:
                    for d in range(self.dim):
                        cj[d] -= delta[d]
                writes += 1
        return blk, writes

    def replace_slot(self, slot_index: int, new_value: Sequence[int]) -> BlockEditReceipt:
        """Replace `slot_index` with `new_value` in <= 1 + (b - 1) * k record writes (DelSHA == 0)."""
        if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not (0 <= slot_index < self.num_slots):
            raise IndexError(f"slot_index {slot_index} out of range [0, {self.num_slots})")
        val = self._validate_exact_int_vector(new_value, self.dim)
        blk, writes = self._apply_slot_update(slot_index, val)
        if writes > 0:
            self._block_digests[blk] = self._compute_block_digest(blk)
        return BlockEditReceipt(
            slot_index=slot_index,
            block_index=blk,
            records_written=writes,
            worst_case_record_bound=self.worst_case_writes,
            canonical_sha256=self.canonical_sha256(),
        )

    def excise_slot(self, slot_index: int) -> BlockEditReceipt:
        """Exact canonical erasure of `slot_index` (replaces with canonical zero code)."""
        return self.replace_slot(slot_index, [0] * self.dim)

    def canonical_sha256(self) -> str:
        """History-independent O(num_blocks) SHA-256 over the compressed block store (DelSHA == 0, `W2-10-S05-F03`)."""
        h = hashlib.sha256(b"OSBA_STORE_V2\x00")
        h.update(struct.pack("<QQQQ", self.num_blocks, self.branching, self.block_height, self.dim))
        for bd in self._block_digests:
            h.update(bd)
        return h.hexdigest()

    @classmethod
    def cold_build(
        cls,
        slots: Sequence[Sequence[int]],
        branching: int = 2,
        block_height: int = 4,
        *,
        max_total_scalars: int = DEFAULT_MAX_TOTAL_SCALARS,
    ) -> "OmittedSiblingBlockAnchorStore":
        """Cold-build directly in O(N * dim) from a (num_slots, dim) strict integer matrix (`W2-10-S05-F08`)."""
        b = _require_pos_int(branching, "branching")
        if b < 2:
            raise ValueError(f"branching must be >= 2, got {b}")
        k = _require_pos_int(block_height, "block_height")
        if k * math.log2(b) > 30.0:
            raise ValueError(
                f"block_size={_fmt_int_safe(b)}^{_fmt_int_safe(k)} exceeds allocation safety limit (2^30)."
            )
        if isinstance(slots, np.ndarray):
            if slots.ndim != 2 or slots.shape[0] == 0 or slots.shape[1] == 0:
                raise ValueError(f"Expected non-empty 2D integer matrix, got shape {slots.shape}")
            if slots.dtype == np.bool_ or not (np.issubdtype(slots.dtype, np.integer) or slots.dtype == object):
                raise TypeError(f"Expected integer dtype, got {slots.dtype}")
            n_slots, dim = int(slots.shape[0]), int(slots.shape[1])
            rows = [slots[i] for i in range(n_slots)]
        else:
            rows = list(slots)
            if not rows:
                raise ValueError("slots must be non-empty")
            n_slots = len(rows)
            dim = len(rows[0])
        b_size = b ** k
        if n_slots % b_size != 0:
            raise ValueError(f"Number of slots {n_slots} must be a positive multiple of {b_size}")
        store = cls(n_slots // b_size, dim, branching=b, block_height=k, max_total_scalars=max_total_scalars)
        dirty_blocks: Set[int] = set()
        for i in range(n_slots):
            vec = cls._validate_exact_int_vector(rows[i], dim)
            if any(vec):
                blk, writes = store._apply_slot_update(i, vec)
                if writes > 0:
                    dirty_blocks.add(blk)
        for blk in dirty_blocks:
            store._block_digests[blk] = store._compute_block_digest(blk)
        return store

    @staticmethod
    def compare_vi1_bit_bill(
        q_bits: int = 16,
        offset_alphabet_bits: int = 3,
        branching: int = 2,
        block_height: int = 4,
        full_tree_height: int = 31,
    ) -> Dict[str, float]:
        """Compare V10-D01 conditional bounded-offset block-anchor bits/scalar vs VI.1 per-level bill (overflow-free)."""
        q = _require_pos_int(q_bits, "q_bits")
        off = _require_pos_int(offset_alphabet_bits, "offset_alphabet_bits")
        b = _require_pos_int(branching, "branching")
        k = _require_pos_int(block_height, "block_height")
        J = _require_pos_int(full_tree_height, "full_tree_height")
        if b != 2:
            raise ValueError("VI.1 binary offset witness comparison is defined for branching == 2")
        if k > J:
            raise ValueError(f"block_height ({k}) cannot exceed full_tree_height ({J})")
        if off >= q:
            raise ValueError(f"offset_alphabet_bits ({off}) must be strictly less than q_bits ({q})")
        # Exact closed-form dyadic geometric sums & difference rounded ONCE per exposed field (W5-02-S01-F02):
        #   L(h)  = sum_{t=0}^{h-1} (off + 1 + t) / 2^t = 2(off + 2) - 2(off + 2 + h) / 2^h
        #   old   = (q + J) / 2^J + L(J)    = 2(off + 2) + (q - 2(off + 2) - J) / 2^J
        #   new   = (q + k) / 2^k + L(k)/2  =   (off + 2) + (q - off - 2) / 2^k
        #   saved = old - new = (off + 2) - (q - off - 2) / 2^k + (q - 2(off + 2) - J) / 2^J
        a_off = off + 2
        old_tail = q - 2 * a_off - J
        new_tail = q - a_off
        old_per_slot = _dyadic_terms_to_f64_rne([(2 * a_off, 0), (old_tail, J)], "vi1_full_tree_bits_per_scalar")
        new_per_slot = _dyadic_terms_to_f64_rne([(a_off, 0), (new_tail, k)], "omitted_sibling_block_bits_per_scalar")
        bits_saved = _dyadic_terms_to_f64_rne(
            [(a_off, 0), (-new_tail, k), (old_tail, J)],
            "bits_saved_per_scalar",
        )
        worst_writes = _int_to_finite_float(1 + (b - 1) * k, "worst_case_record_writes")
        full_writes = _int_to_finite_float(2 * J, "full_tree_immediate_writes")
        if not (math.isfinite(old_per_slot) and math.isfinite(new_per_slot) and math.isfinite(bits_saved)):
            raise ValueError("VI.1 bit bill metrics overflowed float64 bounds.")
        return {
            "vi1_full_tree_bits_per_scalar": old_per_slot,
            "omitted_sibling_block_bits_per_scalar": new_per_slot,
            "bits_saved_per_scalar": bits_saved,
            "worst_case_record_writes": worst_writes,
            "full_tree_immediate_writes": full_writes,
        }


class TernaryDifferenceCohortTree:
    """Planetary branching optimizer & synchronized re-encoding epoch scheduler (V10-D01, CT5)."""

    @staticmethod
    def immediate_rewrites(population_U: int, branching: int) -> Tuple[int, int]:
        """Return (height J = ceil(log_b U), immediate reference rewrites b * J) excluding root cell."""
        U = _require_pos_int(population_U, "population_U")
        b = _require_pos_int(branching, "branching")
        if b < 2:
            raise ValueError("branching must be >= 2")
        J = 0
        cap = 1
        while cap < U:
            cap *= b
            J += 1
        return J, b * J

    @classmethod
    def optimal_immediate_branching(cls, population_U: int = 1_500_000_000, max_b: int = 16) -> Dict[str, int]:
        """Find optimal uniform branching factor b* in [2, max_b] minimizing b * ceil(log_b U)."""
        U = _require_pos_int(population_U, "population_U")
        mb = _require_pos_int(max_b, "max_b")
        if mb < 2:
            raise ValueError(f"max_b must be >= 2, got {max_b}")
        best_b = 2
        best_J, best_w = cls.immediate_rewrites(U, 2)
        binary_w = best_w
        for b in range(3, mb + 1):
            J, w = cls.immediate_rewrites(U, b)
            if w < best_w:
                best_b, best_J, best_w = b, J, w
        return {
            "population_U": U,
            "optimal_branching_b": best_b,
            "optimal_height_J": best_J,
            "optimal_immediate_rewrites": best_w,
            "binary_immediate_rewrites": binary_w,
            "rewrites_saved_vs_binary": binary_w - best_w,
        }

    @staticmethod
    def synchronized_epoch_rewrites_per_deletion(
        population_U: int,
        deletion_rate_lambda: float,
        latency_window_tau: float,
        branching: int = 3,
    ) -> Dict[str, float]:
        """Exact synchronized-epoch (S) global-cold-rebuild rewrite cost & CT5.c lower bound L (cross-audit Re-Check #2)."""
        U = _require_pos_int(population_U, "population_U")
        lam = _require_pos_finite_float(deletion_rate_lambda, "deletion_rate_lambda")
        tau = _require_nonneg_finite_float(latency_window_tau, "latency_window_tau")
        b = _require_pos_int(branching, "branching")
        if b < 2:
            raise ValueError("branching must be >= 2")
        J, imm = TernaryDifferenceCohortTree.immediate_rewrites(U, b)
        b_f = _int_to_finite_float(b, "branching")
        J_f = _int_to_finite_float(J, "height_J")
        imm_f = _int_to_finite_float(imm, "immediate_rewrites")
        z = lam * tau
        if z == 0.0:
            return {
                "branching": b_f,
                "height_J": J_f,
                "z_lambda_tau": 0.0,
                "lower_bound_L": imm_f,
                "synchronized_epoch_cost_S": imm_f,
                "sparse_quadratic_excess": 0.0,
            }
        if not math.isfinite(z):
            raise ValueError("deletion_rate_lambda * latency_window_tau overflowed float64")
        log_b = math.log(b)
        log_z = math.log(z)
        L = 0.0
        sync_S = 0.0
        sparse_coeff = 0.0
        for i in range(J):
            log_u = log_z - float(i) * log_b
            if log_u < -700.0:
                u = 0.0
                L += b_f
                sync_S += b_f
            elif log_u > 700.0:
                L += 0.0
                sync_S += 0.0
            else:
                u = math.exp(log_u)
                L += b_f / (1.0 + u)
                if u < 1e-6:
                    # Exact Taylor expansion b * (1 - exp(-u)) / u = b * (1 - u/2 + u^2/6 - u^3/24)
                    # prevents underflow S < L when z * b^{-i} is tiny/subnormal (C02-F17)
                    sync_S += b_f * (1.0 - 0.5 * u + (u * u) / 6.0 - (u * u * u) / 24.0)
                else:
                    sync_S += b_f * (-math.expm1(-u)) / u
            if i >= 1:
                log_p = -float(i) * log_b
                if log_p > -700.0:
                    p_i = math.exp(log_p)
                    sparse_coeff += 0.5 * b_f * p_i * (1.0 - p_i)
        excess = sparse_coeff * z * z
        if not (math.isfinite(L) and math.isfinite(sync_S) and math.isfinite(excess)):
            raise ValueError("Synchronized epoch rewrite metrics overflowed float64 bounds.")
        return {
            "branching": b_f,
            "height_J": J_f,
            "z_lambda_tau": z,
            "lower_bound_L": L,
            "synchronized_epoch_cost_S": sync_S,
            "sparse_quadratic_excess": excess,
        }


@dataclass(frozen=True)
class PackingRatioAudit:
    """Packing-number ratio trichotomy audit (CT4, V10-D02, cross-audit Re-Check #1)."""

    ratio_r: float
    regime: str
    guaranteed_single_bucket: bool
    max_survivors_certified: Optional[int]
    icosahedron_3d_warning: bool


class CanonicalCoveringZeroFNRouter:
    """Deterministic canonical (DelSHA == 0) zero-false-negative covering router (V10-D02, CT4).

    Implements formal-audit's V10-D02 Alternative (b) deterministic covering-replication router using
    **exact rational grid arithmetic** (``Fraction``) matching Lean ``V10D02.lean`` ``Grid`` verbatim:
      - Maps keys in ``R^m`` into exact integer grid cells of step ``h = eps * rho / sqrt(m)``
        via exact ``Fraction(c) // Fraction(h)`` and replicates each key into EVERY grid cell
        whose closed box intersects the exact closed Euclidean ball ``B(key, rho)``.
      - Guarantees **0 false negatives** AND **0 outside-ball false positives** in **1 single read**
        across all finite IEEE-754 float64 coordinates (including ``1e12``, ``1e-9``, and grid seams).
      - Also provides the sharp **Packing-Number Ratio Guard** (cross-audit Re-Check #1 + V10-D02) with
        the exact 3D regular icosahedron circumradius ``sin(2 pi / 5) = sqrt(10 + 2 sqrt(5)) / 4 ~= 0.951057``.
    """

    # Exact unit-edge 3D regular icosahedron circumradius: sqrt(10 + 2 sqrt(5)) / 4 == sin(2 pi / 5)
    ICOSAHEDRON_3D_CIRCUMRADIUS: float = math.sin(2.0 * math.pi / 5.0)

    def __init__(
        self,
        intrinsic_dim: int,
        query_radius_rho: float,
        locality_eps: float = 1.0,
        *,
        max_cells_per_key: int = 65_536,
        max_total_postings: int = 1_000_000,
        max_tombstones: int = 100_000,
    ) -> None:
        self.dim = _require_pos_int(intrinsic_dim, "intrinsic_dim")
        self.rho = _require_pos_finite_float(query_radius_rho, "query_radius_rho")
        self.eps = _require_pos_finite_float(locality_eps, "locality_eps")
        self._max_cells_per_key = _require_pos_int(max_cells_per_key, "max_cells_per_key")
        self._max_total_postings = _require_pos_int(max_total_postings, "max_total_postings")
        self._max_tombstones = _require_pos_int(max_tombstones, "max_tombstones")
        # Grid cell side length h so cell half-diagonal <= (eps / 2) * rho => locality <= 1 + eps
        dim_f = _int_to_finite_float(self.dim, "intrinsic_dim")
        self.cell_step = (self.eps * self.rho) / math.sqrt(dim_f)
        if not math.isfinite(self.cell_step) or self.cell_step <= 0.0:
            raise ValueError("cell_step underflowed or overflowed float64")
        self.half_diag = 0.5 * self.eps * self.rho
        self._h_frac = Fraction(self.cell_step)
        self._rho_frac = Fraction(self.rho)
        self._rho_sq_frac = self._rho_frac * self._rho_frac
        # Pre-check per-dimension cell span BEFORE any cell enumeration (blocks subnormal cell_step hang, `W2-10-S05-F06`)
        span_per_dim = int((2 * self._rho_frac) // self._h_frac) + 1
        if span_per_dim > self._max_cells_per_key:
            raise ValueError(
                f"COVERING_CELL_BUDGET_EXCEEDED: per-dimension cell span ({span_per_dim}) exceeds max_cells_per_key ({self._max_cells_per_key})."
            )
        self._keys: Dict[str, np.ndarray] = {}
        self._keys_frac: Dict[str, Tuple[Fraction, ...]] = {}
        self._tombstones: Set[str] = set()
        self._postings: Dict[Tuple[int, ...], Set[str]] = {}
        self._total_postings: int = 0

    def _validate_and_canon_vec(self, vec: np.ndarray) -> Tuple[np.ndarray, Tuple[Fraction, ...]]:
        def _reject_bools_deep(obj: object) -> None:
            if isinstance(obj, (str, bytes, bytearray, memoryview)):
                raise ValueError(f"Vector must be numeric, not {type(obj).__name__}")
            if isinstance(obj, (bool, np.bool_)):
                raise ValueError("Vector must be numeric, not boolean")
            if isinstance(obj, np.ndarray):
                if obj.dtype == np.bool_:
                    raise ValueError("Vector must be numeric, not boolean")
                if obj.dtype == object:
                    for it in obj.flat:
                        _reject_bools_deep(it)
                return
            if isinstance(obj, (list, tuple)):
                for it in obj:
                    _reject_bools_deep(it)

        _reject_bools_deep(vec)
        raw = np.asarray(vec)
        if raw.dtype == np.bool_:
            raise ValueError("Vector must be numeric, not boolean")
        v = np.asarray(raw, dtype=np.float64).copy()
        if v.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {v.shape}")
        if not np.all(np.isfinite(v)):
            raise ValueError("Vector contains non-finite entries")
        # Canonicalize -0.0 -> +0.0 so bit representation & SHA-256 are strictly canonical
        v[v == 0.0] = 0.0
        v_frac = tuple(Fraction(float(c)) for c in v)
        return v, v_frac

    def _query_cell_frac(self, v_frac: Tuple[Fraction, ...]) -> Tuple[int, ...]:
        h = self._h_frac
        return tuple(int(c // h) for c in v_frac)

    def _query_cell(self, vec: np.ndarray) -> Tuple[int, ...]:
        _, v_frac = self._validate_and_canon_vec(vec)
        return self._query_cell_frac(v_frac)

    def _covered_cells_frac(self, v_frac: Tuple[Fraction, ...]) -> List[Tuple[int, ...]]:
        """Enumerate every grid cell whose closed box intersects the exact closed ball B(v, rho) with budget cap."""
        h = self._h_frac
        rho = self._rho_frac
        rho_sq = self._rho_sq_frac
        ranges: List[range] = []
        for d in range(self.dim):
            lo_idx = int((v_frac[d] - rho) // h)
            hi_idx = int((v_frac[d] + rho) // h)
            if (hi_idx - lo_idx + 1) > self._max_cells_per_key:
                raise ValueError(
                    f"COVERING_CELL_BUDGET_EXCEEDED: dimension {d} span ({hi_idx - lo_idx + 1}) > max_cells_per_key ({self._max_cells_per_key})."
                )
            ranges.append(range(lo_idx, hi_idx + 1))
        zero = Fraction(0, 1)
        partials: List[Tuple[Tuple[int, ...], Fraction]] = [((), zero)]
        for d in range(self.dim):
            vd = v_frac[d]
            nxt: List[Tuple[Tuple[int, ...], Fraction]] = []
            for prefix, dist_sq in partials:
                for idx in ranges[d]:
                    lo = idx * h
                    hi = (idx + 1) * h
                    if vd < lo:
                        gap = lo - vd
                    elif vd > hi:
                        gap = vd - hi
                    else:
                        gap = zero
                    nd2 = dist_sq + gap * gap
                    if nd2 <= rho_sq:
                        nxt.append((prefix + (idx,), nd2))
                        if len(nxt) > self._max_cells_per_key:
                            raise ValueError(
                                f"COVERING_CELL_BUDGET_EXCEEDED: key covers > max_cells_per_key ({self._max_cells_per_key}) cells."
                            )
            partials = nxt
        return [cell for cell, _ in partials]

    def _covered_cells(self, vec: np.ndarray) -> List[Tuple[int, ...]]:
        """Enumerate every grid cell whose closed box intersects the exact closed ball B(vec, rho)."""
        _, v_frac = self._validate_and_canon_vec(vec)
        return self._covered_cells_frac(v_frac)

    def enroll(self, skill_id: str, key_vec: np.ndarray) -> int:
        """Sticky idempotent enrollment returning number of replicated postings written."""
        if not isinstance(skill_id, str) or not skill_id:
            raise ValueError("skill_id must be a non-empty string")
        if skill_id in self._tombstones or skill_id in self._keys:
            return 0
        v, v_frac = self._validate_and_canon_vec(key_vec)
        cells = self._covered_cells_frac(v_frac)
        if self._total_postings + len(cells) > self._max_total_postings:
            raise ValueError(
                f"COVERING_POSTING_BUDGET_EXCEEDED: adding {len(cells)} postings would exceed max_total_postings ({self._max_total_postings})."
            )
        self._keys[skill_id] = v
        self._keys_frac[skill_id] = v_frac
        for cell in cells:
            bucket = self._postings.get(cell)
            if bucket is None:
                self._postings[cell] = {skill_id}
            else:
                bucket.add(skill_id)
        self._total_postings += len(cells)
        return len(cells)

    def excise(self, skill_id: str) -> bool:
        """Sticky exact deletion removing all empty postings so DelSHA == 0 (with bounded tombstone cap, `W2-10-S05-F06`)."""
        if not isinstance(skill_id, str) or not skill_id:
            raise ValueError("skill_id must be a non-empty string")
        if skill_id not in self._tombstones and len(self._tombstones) >= self._max_tombstones:
            raise ValueError(f"TOMBSTONE_BUDGET_EXCEEDED: router reached max_tombstones ({self._max_tombstones}).")
        self._tombstones.add(skill_id)
        v_frac = self._keys_frac.pop(skill_id, None)
        self._keys.pop(skill_id, None)
        if v_frac is None:
            return False
        for cell in self._covered_cells_frac(v_frac):
            bucket = self._postings.get(cell)
            if bucket is not None and skill_id in bucket:
                bucket.discard(skill_id)
                self._total_postings -= 1
                if not bucket:
                    del self._postings[cell]
        return True

    def query_single_read(self, query_vec: np.ndarray) -> Tuple[List[str], int]:
        """Execute 1-read zero-FN, zero-FP lookup returning (exact closed-ball hits, candidates_scanned)."""
        _, q_frac = self._validate_and_canon_vec(query_vec)
        cell = self._query_cell_frac(q_frac)
        bucket = self._postings.get(cell)
        if not bucket:
            return [], 0
        cands = sorted(bucket)
        rho_sq = self._rho_sq_frac
        hits: List[str] = []
        for sid in cands:
            kf = self._keys_frac[sid]
            d2 = sum((kf[d] - q_frac[d]) ** 2 for d in range(self.dim))
            if d2 <= rho_sq:
                hits.append(sid)
        return hits, len(cands)

    def canonical_sha256(self) -> str:
        """Length-framed canonical history-independent digest over params, keys & postings (DelSHA == 0)."""
        h = hashlib.sha256()
        h.update(b"jubilee_covering_router_v10_framed|")
        h.update(struct.pack(">Qddd", self.dim, self.rho, self.eps, self.cell_step))
        h.update(struct.pack(">Q", len(self._keys)))
        for sid in sorted(self._keys.keys()):
            sb = sid.encode("utf-8")
            h.update(struct.pack(">Q", len(sb)))
            h.update(sb)
            kv = self._keys[sid]
            for d in range(self.dim):
                val = 0.0 if kv[d] == 0.0 else float(kv[d])
                h.update(struct.pack(">d", val))
        h.update(struct.pack(">Q", len(self._postings)))
        for cell in sorted(self._postings.keys()):
            for coord in cell:
                cb = str(coord).encode("ascii")
                h.update(struct.pack(">Q", len(cb)))
                h.update(cb)
            members = sorted(self._postings[cell])
            h.update(struct.pack(">Q", len(members)))
            for sid in members:
                sb = sid.encode("utf-8")
                h.update(struct.pack(">Q", len(sb)))
                h.update(sb)
        return h.hexdigest()

    @staticmethod
    def exact_exponential_replication_base(locality_eps: float) -> float:
        """Theoretical V10-D02 volume-expansion lower-bound base (1 + 2 / eps).

        Note: Actual cubic-grid boundary postings for a given key depend on lattice contact
        geometry (returned explicitly by ``enroll()``) and may exceed ``(1 + 2 / eps)^m``.
        """
        eps = _require_pos_finite_float(locality_eps, "locality_eps")
        return 1.0 + 2.0 / eps

    @classmethod
    def audit_packing_ratio(
        cls,
        envelope_radius: float,
        centroid_separation: float,
        ambient_dim: int = 3,
    ) -> PackingRatioAudit:
        """Audit bucket envelope-to-separation ratio r (cross-audit Re-Check #1 + V10-D02)."""
        env = _require_nonneg_finite_float(envelope_radius, "envelope_radius")
        sep = _require_pos_finite_float(centroid_separation, "centroid_separation")
        dim = _require_pos_int(ambient_dim, "ambient_dim")
        r = env / sep
        if r < 0.5:
            return PackingRatioAudit(
                ratio_r=r,
                regime="UNIQUE_BUCKET_CERTIFIED",
                guaranteed_single_bucket=True,
                max_survivors_certified=1,
                icosahedron_3d_warning=False,
            )
        # Known exact kissing numbers tau_m for m = 1, 2, 3, 4, 8, 24
        kissing = {1: 2, 2: 6, 3: 12, 4: 24, 8: 240, 24: 196560}
        tau_m = kissing.get(dim)
        ico_warn = dim >= 3 and r >= cls.ICOSAHEDRON_3D_CIRCUMRADIUS - 1e-9
        if r <= 1.0:
            return PackingRatioAudit(
                ratio_r=r,
                regime="PACKING_BOUNDED_BY_KISSING_PLUS_ONE",
                guaranteed_single_bucket=False,
                max_survivors_certified=(tau_m + 1) if tau_m is not None else None,
                icosahedron_3d_warning=ico_warn,
            )
        return PackingRatioAudit(
            ratio_r=r,
            regime="UNBOUNDED_ZERO_HIT_KISSING_BLOWUP",
            guaranteed_single_bucket=False,
            max_survivors_certified=None,
            icosahedron_3d_warning=ico_warn,
        )


@dataclass(frozen=True)
class WatermarkErasureAudit:
    """Served-view multi-region Cone == Cold audit (CT1, cross-audit Part IV & Re-Check #1)."""

    region_id: str
    served_watermark_time: float
    erasure_horizon_delta_hr: float
    region_eccentricity: float
    cone_equals_cold: bool
    served_live_keys: Tuple[str, ...]


class ConeColdWatermarkReplica:
    """Multi-region geo-replica enforcing Cone == Cold on the served view (cross-audit Part IV).

    Uses exact rational timestamps (``Fraction``) so integer ticks beyond ``2^53`` never suffer
    float64 cutoff rounding, and canonicalizes ``-0.0 -> +0.0`` on event ingestion.
    """

    def __init__(
        self,
        region_id: str,
        max_propagation_delay_delta_hr: Union[int, float, Fraction],
        region_eccentricity: Union[int, float, Fraction],
        *,
        max_events: int = 1_000_000,
    ) -> None:
        if not isinstance(region_id, str) or not region_id:
            raise ValueError("region_id must be non-empty")
        d_hr = _to_exact_time(max_propagation_delay_delta_hr, "max_propagation_delay_delta_hr")
        ecc = _to_exact_time(region_eccentricity, "region_eccentricity")
        if d_hr < 0 or ecc < 0:
            raise ValueError("delays must be non-negative")
        self._max_events = _require_pos_int(max_events, "max_events")
        self.region_id = region_id
        self._delta_hr_frac: Fraction = d_hr
        self._eccentricity_frac: Fraction = ecc
        self.delta_hr = _fraction_to_float_safe(d_hr)
        self.eccentricity = _fraction_to_float_safe(ecc)
        # Compacted base state for settled past events <= _compacted_watermark (`W2-10-S05-F13`)
        self._compacted_watermark: Optional[Fraction] = None
        self._compacted_live: Dict[str, float] = {}
        self._compacted_revoked: Set[str] = set()
        # Causal log: list of (exact_event_time, op in {"GRANT", "REVOKE"}, key, canon_value)
        self._events: List[Tuple[Fraction, str, str, float]] = []
        # Immutable receipt-identity payload binding (V10-D08 §1: one payload per receipt ID!)
        self._grant_payloads: Dict[str, float] = {}

    def receive_event(
        self,
        event_time: Union[int, float, Fraction],
        op: str,
        key: str,
        value: float = 0.0,
    ) -> None:
        if op not in ("GRANT", "REVOKE"):
            raise ValueError(f"op must be 'GRANT' or 'REVOKE', got {op!r}")
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        ts = _to_exact_time(event_time, "event_time")
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"value must be finite real, got {value!r}")
        val_f = float(value)
        if not math.isfinite(val_f):
            raise ValueError(f"value must be finite real, got {value!r}")
        # Canonicalize -0.0 -> +0.0 to eliminate IEEE-754 sign-bit drift (C02-F18)
        if val_f == 0.0:
            val_f = 0.0
        if len(self._events) >= self._max_events:
            raise ValueError(f"EVENT_LOG_BUDGET_EXCEEDED: replica reached max_events ({self._max_events}).")
        if op == "GRANT":
            prev = self._grant_payloads.get(key)
            if prev is not None and struct.pack(">d", prev) != struct.pack(">d", val_f):
                raise ValueError(
                    f"Conflicting GRANT payload for immutable receipt {key!r}: existing={prev!r}, new={val_f!r}"
                )
            self._grant_payloads[key] = val_f
        self._events.append((ts, op, key, val_f))

    def compact_before_watermark(self, wall_clock_t: Union[int, float, Fraction]) -> int:
        """Compact settled causal events at `<= wall_clock_t - Delta_hr`, bounding `_events` RAM (`W2-10-S05-F13`)."""
        t_now = _to_exact_time(wall_clock_t, "wall_clock_t")
        watermark = t_now - self._delta_hr_frac
        if self._compacted_watermark is not None and watermark < self._compacted_watermark:
            raise ValueError("Cannot compact replica to an earlier watermark.")
        rem: List[Tuple[Fraction, str, str, float]] = []
        compacted = 0
        for ev in self._events:
            ts, op, key, val = ev
            if ts <= watermark:
                compacted += 1
                if op == "REVOKE":
                    self._compacted_revoked.add(key)
                    self._compacted_live.pop(key, None)
                    self._grant_payloads.pop(key, None)
                else:
                    if key not in self._compacted_revoked and key not in self._compacted_live:
                        self._compacted_live[key] = val
            else:
                rem.append(ev)
        self._events = rem
        self._compacted_watermark = watermark
        return compacted

    def _evaluate_events_at(
        self, watermark: Fraction, *, reverse_order: bool = False
    ) -> Tuple[float, Dict[str, float]]:
        if self._compacted_watermark is not None and watermark < self._compacted_watermark:
            raise ValueError("Query watermark precedes compacted replica horizon.")
        status: Dict[str, int] = {k: 1 for k in self._compacted_live}
        vals: Dict[str, float] = dict(self._compacted_live)
        for k in self._compacted_revoked:
            status[k] = 2
        seq = reversed(self._events) if reverse_order else self._events
        for ts, op, key, val in seq:
            if ts <= watermark:
                if op == "REVOKE":
                    status[key] = 2
                else:
                    if status.get(key, 0) < 1:
                        status[key] = 1
                        vals[key] = val
        live = {k: vals[k] for k, st in sorted(status.items()) if st == 1}
        return float(sum(live.values())), live

    def served_view_at(self, wall_clock_t: Union[int, float, Fraction]) -> Tuple[float, Dict[str, float]]:
        """Compute served view holding back all events newer than exact watermark w = t - Delta_hr.

        Guarantees that any revocation emitted at t_r <= t - Delta_hr has already arrived
        under exact/bounded-delay delivery, so the served view NEVER leaks erased keys!
        """
        t_now = _to_exact_time(wall_clock_t, "wall_clock_t")
        watermark = t_now - self._delta_hr_frac
        return self._evaluate_events_at(watermark, reverse_order=False)

    def audit_cone_eq_cold(self, wall_clock_t: Union[int, float, Fraction]) -> WatermarkErasureAudit:
        """Verify served view matches exact bit-for-bit cold rebuild of causal past <= t - Delta_hr without cloning log."""
        t_now = _to_exact_time(wall_clock_t, "wall_clock_t")
        watermark = t_now - self._delta_hr_frac
        served_sum, live = self._evaluate_events_at(watermark, reverse_order=False)
        cold_sum, cold_live = self._evaluate_events_at(watermark, reverse_order=True)
        bits_match = (list(live.keys()) == list(cold_live.keys())) and all(
            struct.pack(">d", live[k]) == struct.pack(">d", cold_live[k]) for k in live
        )
        match = bits_match and (struct.pack(">d", served_sum) == struct.pack(">d", cold_sum))
        return WatermarkErasureAudit(
            region_id=self.region_id,
            served_watermark_time=_fraction_to_float_safe(watermark),
            erasure_horizon_delta_hr=self.delta_hr,
            region_eccentricity=self.eccentricity,
            cone_equals_cold=match,
            served_live_keys=tuple(sorted(live.keys())),
        )

    def can_execute_irrevocable_act(
        self,
        request_time: Union[int, float, Fraction],
        wall_clock_t: Union[int, float, Fraction],
    ) -> bool:
        """Irrevocable external action waits for the executing region's exact eccentricity."""
        t_req = _to_exact_time(request_time, "request_time")
        t_now = _to_exact_time(wall_clock_t, "wall_clock_t")
        return (t_now - t_req) >= self._eccentricity_frac


class BalancedTradeClosureAuditor:
    """Exact V10-D08 Finite Balanced-Trade Closure decision procedure over Z^K.

    Tests whether a finite subset-answer table F: 2^K -> O admits a faithful additive
    group recoding (``F(X) == F(Y) <=> sum_{i in X} v_i == sum_{i in Y} v_i``) using
    exact integer Smith Normal Form / row-column Euclidean reduction over Z (preserving
    torsion, which rational span misses!).
    """

    @staticmethod
    def _integer_in_column_span(M_cols: List[List[int]], rhs: List[int]) -> bool:
        """Exact decision procedure for existence of z in Z^m with M z = rhs (V10-D08 §3)."""
        n = len(rhs)
        m = len(M_cols)
        if m == 0:
            return all(v == 0 for v in rhs)
        # Build A (n x m) and b (n,) in exact Python ints
        A = [[M_cols[c][r] for c in range(m)] for r in range(n)]
        b = list(rhs)

        row_start = 0
        col_start = 0
        while row_start < n and col_start < m:
            # Find smallest nonzero |A[r][c]| in submatrix [row_start:, col_start:]
            best = None
            best_pos = (-1, -1)
            for r in range(row_start, n):
                for c in range(col_start, m):
                    val = abs(A[r][c])
                    if val > 0 and (best is None or val < best):
                        best = val
                        best_pos = (r, c)
            if best is None:
                break
            pr, pc = best_pos
            if pr != row_start:
                A[row_start], A[pr] = A[pr], A[row_start]
                b[row_start], b[pr] = b[pr], b[row_start]
            if pc != col_start:
                for r in range(n):
                    A[r][col_start], A[r][pc] = A[r][pc], A[r][col_start]
            if A[row_start][col_start] < 0:
                for c in range(col_start, m):
                    A[row_start][c] = -A[row_start][c]
                b[row_start] = -b[row_start]

            # Iteratively clear row_start and col_start until pivot divides all entries in both
            changed = True
            while changed:
                changed = False
                piv = A[row_start][col_start]
                for r in range(row_start + 1, n):
                    if A[r][col_start] != 0:
                        q = A[r][col_start] // piv
                        for c in range(col_start, m):
                            A[r][c] -= q * A[row_start][c]
                        b[r] -= q * b[row_start]
                        if A[r][col_start] != 0:
                            A[row_start], A[r] = A[r], A[row_start]
                            b[row_start], b[r] = b[r], b[row_start]
                            if A[row_start][col_start] < 0:
                                for c in range(col_start, m):
                                    A[row_start][c] = -A[row_start][c]
                                b[row_start] = -b[row_start]
                            changed = True
                            break
                if changed:
                    continue
                piv = A[row_start][col_start]
                for c in range(col_start + 1, m):
                    if A[row_start][c] != 0:
                        q = A[row_start][c] // piv
                        for r in range(row_start, n):
                            A[r][c] -= q * A[r][col_start]
                        if A[row_start][c] != 0:
                            for r in range(n):
                                A[r][col_start], A[r][c] = A[r][c], A[r][col_start]
                            if A[row_start][col_start] < 0:
                                for c2 in range(col_start, m):
                                    A[row_start][c2] = -A[row_start][c2]
                                b[row_start] = -b[row_start]
                            changed = True
                            break
            row_start += 1
            col_start += 1

        # Diagonal check: for i < row_start, A[i][i] must divide b[i]; for i >= row_start, b[i] must be 0
        for i in range(row_start):
            piv = A[i][i]
            if piv == 0 or (b[i] % piv != 0):
                return False
        for i in range(row_start, n):
            if b[i] != 0:
                return False
        return True

    @classmethod
    def audit_table(cls, num_keys: int, table: Sequence[int]) -> Dict[str, object]:
        """Test Finite Balanced-Trade Closure on a length-2^K subset answer table (no huge 1 << K allocation, `W2-10-S05-F08`)."""
        K = _require_pos_int(num_keys, "num_keys")
        tlen = len(table)
        # Check exact power-of-two table length & K ceiling BEFORE shifting `1 << K`!
        if K > 12:
            raise ValueError(f"num_keys ({K}) exceeds exact balanced-trade closure limit (12).")
        if tlen == 0 or (tlen & (tlen - 1)) != 0 or (tlen.bit_length() - 1) != K:
            raise ValueError(f"table must have length 2^{K}={1 << K}, got {tlen}")

        # Strict exact-integer label validation (rejects bool/float truncation per C02-F10)
        int_table: List[int] = []
        for idx, ans in enumerate(table):
            if isinstance(ans, (bool, np.bool_)) or not isinstance(ans, (int, np.integer)):
                raise ValueError(
                    f"table[{idx}] must be an exact integer label (not bool/float), got {type(ans).__name__}: {ans!r}"
                )
            int_table.append(int(ans))

        def bits(mask: int) -> List[int]:
            return [(mask >> i) & 1 for i in range(K)]

        # Build generator columns 1_S - 1_T for every equal-answer pair
        by_ans: Dict[int, List[int]] = {}
        for mask, ans in enumerate(int_table):
            by_ans.setdefault(ans, []).append(mask)
        gen_cols: List[List[int]] = []
        for masks in by_ans.values():
            base = bits(masks[0])
            for m2 in masks[1:]:
                b2 = bits(m2)
                gen_cols.append([b2[i] - base[i] for i in range(K)])

        # Test every separated pair (X, Y) with int_table[X] != int_table[Y]: faithful iff 1_X - 1_Y NOT in L_F
        witness_pair: Optional[Tuple[int, int]] = None
        for x in range(len(int_table)):
            bx = bits(x)
            for y in range(x + 1, len(int_table)):
                if int_table[x] != int_table[y]:
                    by = bits(y)
                    diff = [bx[i] - by[i] for i in range(K)]
                    if cls._integer_in_column_span(gen_cols, diff):
                        witness_pair = (x, y)
                        break
            if witness_pair is not None:
                break

        return {
            "num_keys": K,
            "distinct_outputs": len(by_ans),
            "faithful_additive_recoding_exists": witness_pair is None,
            "balanced_trade_obstruction_pair": witness_pair,
        }

    @staticmethod
    def three_switch_six_state_additive_lift() -> Dict[str, object]:
        """formal-audit's canonical 3-switch 5-color obstruction & exact 6-state additive lift (V10-D08)."""
        target = [0, 1, 2, 3, 3, 2, 1, 4]
        weights = (1, 4, 3)
        modulus = 6
        readout = [0, 1, 4, 3, 2, 3]
        reconstructed = []
        for mask in range(8):
            s = sum(weights[i] for i in range(3) if (mask >> i) & 1) % modulus
            reconstructed.append(readout[s])
        return {
            "target_cube": target,
            "weights_mod_6": weights,
            "modulus": modulus,
            "readout": readout,
            "exact_lift_verified": reconstructed == target,
        }


__all__ = [
    "BalancedTradeClosureAuditor",
    "BlockEditReceipt",
    "CanonicalCoveringZeroFNRouter",
    "ConeColdWatermarkReplica",
    "OmittedSiblingBlockAnchorStore",
    "PackingRatioAudit",
    "TernaryDifferenceCohortTree",
    "WatermarkErasureAudit",
]
