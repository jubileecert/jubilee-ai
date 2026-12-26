"""Jubilee AI v5.0/v5.2 — Pillar 4: Minimal 1-Byte Streaming Sleep Guard, Succinct Elias-Fano
Zone-1 Vault, Deletable Count-Sketch Zone-2, Optimal Integer Split & Zone-3 Merkle Archive.

Pure NumPy + standard library (zero `assert` statements, `-O` safe).
Mirrors:
  - `lean/V5M19GeneralMetricHSTQuotient.lean`
  - `lean/V5M20MinimalOneByteSleepGuard.lean`
  - `lean/V5M21EliasFanoZone1CountSketchZone2.lean`
  - `lean/V5M22BudgetRequantizationSplit.lean`
  - `lean/V5M23AnchoredMerkleArchive.lean`
  - `lean/V5M24PackedSleepKernelConformance.lean`
  - `lean/V5M40FareyHammingSleepBounds.lean`
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import hmac
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_strict_int, require_utf8_str


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


# ============================================================================
# 1. Exact 1-Byte (256-State) Order-Invariant Streaming Sleep Guard (`V5-M20/M24`)
# ============================================================================


class OneByteSleepGuard:
    """Minimal exact 1-byte/context order-invariant streaming sleep guard (`V5-M20` / `V5-M24`).

    Each context stores a single unsigned byte (`0..255`, with `255 = UNOBSERVED`) encoding the
    canonical interval intersection of all accepted thresholds on the prototype grid. Guarantees:
      - `0` unsafe accepts (accepts iff a common certified prototype within `<= radius_e` remains)
      - Exact permutation & reduction-tree invariance across all feasible arrival orders
      - Unchanged resident byte on refusal
      - Collision-free injective 1-byte state encoding (including `V5-M20`'s exact
        `radius_e=2, grid_step=3, domain_d=386` 128-prototype / 255-state grid!).
    """

    UNOBSERVED_BYTE: int = 255

    def __init__(self, num_contexts: int, *, radius_e: int = 2, grid_step: int = 5, domain_d: int = 385) -> None:
        require_strict_int(num_contexts, "num_contexts", min_value=1, max_value=10_000_000)
        require_strict_int(radius_e, "radius_e", min_value=1)
        require_strict_int(grid_step, "grid_step", min_value=1)
        require_strict_int(domain_d, "domain_d", min_value=1)
        self._m = int(num_contexts)
        self._e = int(radius_e)
        self._step = int(grid_step)
        self._d = int(domain_d)
        # Compute prototype count in O(1) BEFORE allocating self._protos (`W2-10-S05-F07`)!
        n_p = 0 if self._e >= self._d else ((self._d - 1 - self._e) // self._step) + 1
        _require(
            n_p <= 255,
            f"Prototype grid yields {n_p} > 255 prototypes (> 255 states); cannot pack injectively into 1 byte.",
        )
        # Canonical prototypes p_j = j * step + radius_e inside [0, domain_d)
        self._protos = [p for p in range(self._e, self._d, self._step)]
        self._max_span = (2 * self._e) // self._step
        # Total nonempty feasible interval states over prototypes:
        # for each i0 in [0..P-1], span in [0..min(max_span, P - 1 - i0)]
        self._state_offsets: List[int] = []
        self._code_to_interval: List[Optional[Tuple[int, int]]] = [None] * 256
        total_states = 0
        for i0 in range(n_p):
            self._state_offsets.append(total_states)
            max_sp_here = min(self._max_span, n_p - 1 - i0)
            for sp in range(max_sp_here + 1):
                if total_states < 255:
                    self._code_to_interval[total_states] = (i0, i0 + sp)
                total_states += 1
        _require(
            total_states <= 255,
            f"Prototype grid yields {total_states} > 255 nonempty states; cannot pack injectively into 1 byte.",
        )
        # Strictly 1 byte per context: ZERO redundant _lo/_hi Python lists (`W2-10-S05-F07`)!
        self._arena = bytearray(b"\xff") * self._m

    def _threshold_interval(self, threshold: int) -> Optional[Tuple[int, int]]:
        """Return contiguous feasible prototype index range `(i0, i1)` for `threshold` in O(1)."""
        n_p = len(self._protos)
        if n_p == 0:
            return None
        lo = threshold - self._e
        hi = threshold + self._e
        # Find smallest j >= 0 with e + j * step >= lo, and largest j < n_p with e + j * step <= hi
        i0 = 0 if lo <= self._e else _ceil_div(lo - self._e, self._step)
        if hi < self._e:
            return None
        i1 = min(n_p - 1, (hi - self._e) // self._step)
        if i0 > i1 or i0 >= n_p:
            return None
        return (i0, i1)

    def observe(self, ctx: int, threshold: int) -> bool:
        """Accept `threshold` into context `ctx` iff a certified prototype within `radius_e` remains."""
        require_strict_int(ctx, "ctx", min_value=0, max_value=self._m - 1)
        require_strict_int(threshold, "threshold", min_value=0, max_value=self._d - 1)
        new_iv = self._threshold_interval(threshold)
        if new_iv is None:
            return False
        cur_code = self._arena[ctx]
        if cur_code == self.UNOBSERVED_BYTE:
            cand_i0, cand_i1 = new_iv
        else:
            cur_iv = self._code_to_interval[cur_code]
            if cur_iv is None:
                return False
            cand_i0 = max(cur_iv[0], new_iv[0])
            cand_i1 = min(cur_iv[1], new_iv[1])
            if cand_i0 > cand_i1:
                return False  # Unchanged on refusal!
        code = self._state_offsets[cand_i0] + (cand_i1 - cand_i0)
        _require(0 <= code < 255, "encoded state exceeds 1-byte ceiling")
        self._arena[ctx] = code
        return True

    def prototype(self, ctx: int) -> Optional[int]:
        """Return canonical midpoint prototype for context `ctx` (deterministic across orders)."""
        require_strict_int(ctx, "ctx", min_value=0, max_value=self._m - 1)
        code = self._arena[ctx]
        if code == self.UNOBSERVED_BYTE:
            return None
        iv = self._code_to_interval[code]
        if iv is None:
            return None
        i0, i1 = iv
        return self._protos[i0 + (i1 - i0 + 1) // 2]

    def packed_bytes(self) -> bytes:
        return bytes(self._arena)

    def digest(self) -> str:
        return hashlib.sha256(self.packed_bytes()).hexdigest()


# ============================================================================
# 2. Elias-Fano Zone-1 Vault (`V5-M21`), Count-Sketch Zone-2 & Optimal Split (`V5-M22`)
# ============================================================================


def elias_fano_low_bits(universe_u: int, count_k: int) -> int:
    """Exact `V5-M21` low-bit width `lowBits U k = ceil(log2(ceil(U / k)))`."""
    require_strict_int(universe_u, "universe_u", min_value=1)
    require_strict_int(count_k, "count_k", min_value=0, max_value=universe_u)
    if count_k == 0:
        return 0
    q = _ceil_div(universe_u, count_k)
    return 0 if q <= 1 else (q - 1).bit_length()


def elias_fano_bit_length(universe_u: int, count_k: int) -> int:
    """Exact Elias-Fano bit length `k*l + k + ceil(U / 2^l)` matching Lean `V5M21.efBits`."""
    require_strict_int(universe_u, "universe_u", min_value=1)
    require_strict_int(count_k, "count_k", min_value=0, max_value=universe_u)
    if count_k == 0:
        return 0
    low_bits = elias_fano_low_bits(universe_u, count_k)
    upper_buckets = _ceil_div(universe_u, 1 << low_bits)
    return int(count_k * low_bits + count_k + upper_buckets)


class EliasFanoZone1Vault:
    """Succinct history-independent Zone-1 revocable vault with exact admission cap (`V5-M21`)."""

    def __init__(self, universe_u: int, byte_budget: int, *, max_tombstones: Optional[int] = None) -> None:
        require_strict_int(universe_u, "universe_u", min_value=2)
        require_strict_int(byte_budget, "byte_budget", min_value=1, max_value=64 * 1024 * 1024)
        self._u = int(universe_u)
        self._byte_budget = int(byte_budget)
        self._bit_cap = self._byte_budget * 8
        self._live: Set[int] = set()
        self._excised: Set[int] = set()
        self._tombstone_watermark: int = -1
        self._cap = self._compute_exact_streaming_capacity()
        if max_tombstones is None:
            self._max_tombstones = max(self._cap * 4, 1024)
        else:
            require_strict_int(max_tombstones, "max_tombstones", min_value=0)
            self._max_tombstones = int(max_tombstones)

    def _compute_exact_streaming_capacity(self) -> int:
        """Exact streaming admission ceiling `k_EF`: largest `k <= U` s.t. `efBits(U, j) <= bit_cap` for all `1 <= j <= k`."""
        max_l = (self._u - 1).bit_length()
        best = 0
        for low_b in range(max_l, -1, -1):
            pow_l = 1 << low_b
            j_lo = _ceil_div(self._u, pow_l)
            if low_b == 0:
                j_hi = self._u
            else:
                j_hi = min(self._u, (self._u - 1) // (1 << (low_b - 1)))
            if j_lo > j_hi:
                continue
            buckets = j_lo  # ceilDiv(U, 2^low_b) == j_lo
            rem = self._bit_cap - buckets
            if rem < 0:
                return best
            j_fit = rem // (low_b + 1)
            if j_fit < j_lo:
                return best
            if j_fit < j_hi:
                return j_fit
            best = j_hi
        return best

    @property
    def capacity(self) -> int:
        return self._cap

    def insert(self, record_id: int) -> bool:
        """Insert revocable record (fails closed at `k_EF + 1`, zero silent overwrite!)."""
        rid = require_strict_int(record_id, "record_id", min_value=0, max_value=self._u - 1)
        if rid <= self._tombstone_watermark or rid in self._excised:
            return False
        if rid in self._live:
            return True
        if elias_fano_bit_length(self._u, len(self._live) + 1) > self._bit_cap:
            return False  # Explicit admission refusal (Revocation Trilemma!)
        self._live.add(rid)
        return True

    def excise(self, record_id: int) -> bool:
        """Sticky excision (`C*` tombstone) enforcing `max_tombstones` cap for BOTH live and never-inserted IDs (`W2-10-S05-F04`)."""
        rid = require_strict_int(record_id, "record_id", min_value=0, max_value=self._u - 1)
        was_live = rid in self._live
        if was_live:
            if rid > self._tombstone_watermark and rid not in self._excised:
                _require(
                    len(self._excised) < self._max_tombstones,
                    f"Tombstone capacity ({self._max_tombstones}) reached; compact watermark before further excisions.",
                )
            self._live.remove(rid)
            if rid > self._tombstone_watermark:
                self._excised.add(rid)
            return True
        if rid <= self._tombstone_watermark or rid in self._excised:
            return False
        _require(
            len(self._excised) < self._max_tombstones,
            f"Tombstone capacity ({self._max_tombstones}) reached for never-inserted record_id.",
        )
        self._excised.add(rid)
        return False

    def compact_tombstones_watermark(self, watermark_id: int) -> int:
        """Compact all tombstones `<= watermark_id` into an `O(1)` 8-byte monotonic watermark (`V9-M35`).

        Refuses compaction if any live record has `rid <= watermark_id` (fail-closed safety!).
        Returns the number of explicit tombstone set entries reclaimed.
        """
        wm = require_strict_int(watermark_id, "watermark_id", min_value=-1, max_value=self._u - 1)
        _require(wm >= self._tombstone_watermark, "Watermark must advance monotonically.")
        if any(rid <= wm for rid in self._live):
            raise ValueError("Cannot advance tombstone watermark across live records.")
        before = len(self._excised)
        self._excised = {rid for rid in self._excised if rid > wm}
        self._tombstone_watermark = wm
        return before - len(self._excised)

    @property
    def tombstone_watermark(self) -> int:
        return self._tombstone_watermark

    def encode_canonical(self) -> Tuple[int, bytes]:
        """Return `(exact_ef_bits, bit_packed_ef_bytes)` strictly obeying `len(bytes) <= byte_budget` (`V5-M21`).

        Layout of bit stream (LSB-first per byte):
          1. `k * l` lower bits (`x & ((1 << l) - 1)` for each sorted `x` in `self._live`)
          2. `k + ceil(U / 2^l)` upper unary bits (`c` ones followed by one zero per high bucket).
        Handles arbitrary `universe_u >= 2**64` with zero `struct.error`.
        """
        ordered = sorted(self._live)
        k = len(ordered)
        bits = elias_fano_bit_length(self._u, k)
        if k == 0:
            return 0, b""
        low_b = elias_fano_low_bits(self._u, k)
        low_mask = (1 << low_b) - 1
        n_buckets = _ceil_div(self._u, 1 << low_b)
        out = bytearray((bits + 7) // 8)
        bit_pos = 0

        def _write_bit_one(pos: int) -> None:
            out[pos >> 3] |= 1 << (pos & 7)

        # 1. Lower bits (k * low_b bits)
        if low_b > 0:
            for x in ordered:
                lo_val = x & low_mask
                for b_idx in range(low_b):
                    if (lo_val >> b_idx) & 1:
                        _write_bit_one(bit_pos)
                    bit_pos += 1
        # 2. Upper unary counts: for bucket b in 0..n_buckets-1, emit `count[b]` ones then one 0
        bucket_counts: Dict[int, int] = {}
        for x in ordered:
            hi = x >> low_b
            bucket_counts[hi] = bucket_counts.get(hi, 0) + 1
        for b_idx in range(n_buckets):
            cnt = bucket_counts.get(b_idx, 0)
            for _ in range(cnt):
                _write_bit_one(bit_pos)
                bit_pos += 1
            # terminating 0 bit already zero-initialized
            bit_pos += 1
        return bits, bytes(out)

    def digest(self) -> str:
        """Collision-free canonical digest binding universe, bit-packed live set, watermark, AND sticky tombstones."""
        bits, raw = self.encode_canonical()
        h = hashlib.sha256(b"JUBILEE_EFZ1_V3\x00")
        u_bytes = self._u.to_bytes((self._u.bit_length() + 7) // 8, "little")
        wm_shifted = self._tombstone_watermark + 1
        wm_bytes = wm_shifted.to_bytes(max(1, (wm_shifted.bit_length() + 7) // 8), "little")
        h.update(struct.pack("<QQQQ", len(u_bytes), len(wm_bytes), bits, len(raw)))
        h.update(u_bytes)
        h.update(wm_bytes)
        h.update(raw)
        exc_sorted = sorted(self._excised)
        h.update(struct.pack("<Q", len(exc_sorted)))
        for x in exc_sorted:
            xb = x.to_bytes(max(1, (x.bit_length() + 7) // 8), "little")
            h.update(struct.pack("<I", len(xb)))
            h.update(xb)
        return h.hexdigest()

    def live_digest(self) -> str:
        """Canonical live-set-only digest (distinct from full sticky-deletion state `digest()`)."""
        bits, raw = self.encode_canonical()
        h = hashlib.sha256(b"JUBILEE_EFZ1_LIVE_V1\x00")
        u_bytes = self._u.to_bytes((self._u.bit_length() + 7) // 8, "little")
        h.update(struct.pack("<QQQ", len(u_bytes), bits, len(raw)))
        h.update(u_bytes)
        h.update(raw)
        return h.hexdigest()


class DeletableCountSketchZone2:
    """Exact permutation-invariant deletable count-sketch Zone 2 (`V5-M21`: `C(N+K, K)` states).

    Enforces fixed token capacity `max_capacity` (`sIns_full_refuses`), refuses silent duplicate-task
    cell-eviction overwrites, and hashes both little-endian per-cell counts AND sorted task bindings
    for exact state injectivity (`V5M21.sketch_counts_injective`).
    """

    def __init__(self, num_cells: int, *, max_capacity: int = 10_000) -> None:
        require_strict_int(num_cells, "num_cells", min_value=1, max_value=1_000_000)
        require_strict_int(max_capacity, "max_capacity", min_value=1, max_value=1_000_000)
        self._counts = np.zeros(int(num_cells), dtype="<i8")
        self._max_capacity = int(max_capacity)
        self._cell_of_task: Dict[int, int] = {}

    @property
    def max_capacity(self) -> int:
        return self._max_capacity

    def insert(self, task_id: int, cell_idx: int) -> bool:
        """Insert `(task_id, cell_idx)`. Fails closed (`False`) at capacity; rejects conflicting overwrite."""
        tid = require_strict_int(task_id, "task_id")
        cid = require_strict_int(cell_idx, "cell_idx", min_value=0, max_value=int(self._counts.size) - 1)
        existing = self._cell_of_task.get(tid)
        if existing is not None:
            if existing == cid:
                return True
            tid_fmt = hex(tid) if tid.bit_length() > 128 else str(tid)
            raise ValueError(f"TASK_ALREADY_ENROLLED_IN_DIFFERENT_CELL: task_id={tid_fmt} in cell {existing}, got {cid}")
        if len(self._cell_of_task) >= self._max_capacity:
            return False  # Explicit V5-M21 saturation refusal (`sIns_full_refuses`)
        self._cell_of_task[tid] = cid
        self._counts[cid] += 1
        return True

    def delete(self, task_id: int) -> bool:
        tid = require_strict_int(task_id, "task_id")
        c = self._cell_of_task.pop(tid, None)
        if c is None:
            return False
        self._counts[c] -= 1
        return True

    def active_cells(self) -> Tuple[int, ...]:
        return tuple(int(i) for i in np.flatnonzero(self._counts > 0))

    def digest(self) -> str:
        """Order-invariant injective state digest over little-endian counts and canonical task bindings."""
        h = hashlib.sha256(b"JUBILEE_CSZ2_V2\x00")
        h.update(struct.pack("<QQ", int(self._counts.size), self._max_capacity))
        h.update(self._counts.astype("<i8", copy=False).tobytes())
        items = sorted(self._cell_of_task.items())
        h.update(struct.pack("<Q", len(items)))
        for tid, cid in items:
            # Binary big-int framing avoids Python's 4,300-digit decimal str() DoS cap (`W2-10-S05-F14`)
            blen = max(1, (tid.bit_length() + 8) // 8)
            tb = tid.to_bytes(blen, "big", signed=True)
            h.update(struct.pack("<IQ", len(tb), cid))
            h.update(tb)
        return h.hexdigest()


def optimal_zone_byte_split(
    total_bytes: int,
    universe_u: int,
    k_revocable: int,
) -> Tuple[bool, int, int]:
    """Exact `V5-M22` optimal integer split `(feasible, B_rev*, B_cons*)` under Elias-Fano Zone-1."""
    require_strict_int(total_bytes, "total_bytes", min_value=0)
    require_strict_int(universe_u, "universe_u", min_value=1)
    require_strict_int(k_revocable, "k_revocable", min_value=0, max_value=universe_u)
    b_rev = (elias_fano_bit_length(universe_u, k_revocable) + 7) // 8
    if b_rev > total_bytes:
        return False, b_rev, 0
    return True, b_rev, int(total_bytes - b_rev)


# ============================================================================
# 3. Zone-3 Anchored Merkle Archive (`V5-M23`) & Farey Mean Wall (`V5-M40`)
# ============================================================================

_MERKLE_EMPTY_ROOT: bytes = hashlib.sha256(b"EMPTY_Z3").digest()
_MERKLE_PAD_LEAF: bytes = hashlib.sha256(b"\x03JUBILEE_V5_M23_PAD").digest()


class AnchoredMerkleArchive:
    """Content-addressed `O(log K)` authenticated Zone-3 external archive matching Lean `V5M23`.

    Hardened against CVE-2012-2459 & `W01-A05`/`W07-A47` findings:
      - Power-of-two `.pad`-padded Merkle tree (`depth(K) = 0` if `K <= 1` else `(K - 1).bit_length()`),
        NEVER duplicating odd trailing leaves or internal nodes. For positive counts (`count >= 1`),
        the tree strictly refines Lean `V5M23AnchoredMerkleArchive`; for the empty archive (`count == 0`,
        where no valid leaf index exists), Python preserves the deployed empty-archive sentinel
        `_MERKLE_EMPTY_ROOT = H("EMPTY_Z3")` for backward compatibility with historical empty commitments
        (whereas Lean M23 reduces depth 0 at count 0 to the pad-leaf constructor; `W1-11-S03-F08`).
      - Position-bound leaf hash: `H(0x00 || le64(index) || payload)`.
      - Header-committed tip hash (deployed wire layout; `W1-11-S03-F07`):
        `H(0x02 || le32(len(store_id_utf8)) || le64(epoch) || le64(count) || store_id_utf8 || tree_root)`.
      - Strict `verify_opening()` validating `bytes` payload, `bool` directions, 32-byte siblings,
        exact proof depth, decoded `0 <= index < count`, and optional external Wall-F3 witness!
      - Optional `external_anchor` (`ExternalMonotonicAnchor` / `ExternalAnchorBackend`) integration
        plus strict monotonic / anti-equivocation witness publication.
    """

    def __init__(self, store_id: str = "jubilee_z3", *, external_anchor: Optional[Any] = None) -> None:
        self._store_id = require_utf8_str(store_id, "store_id", allow_empty=False, max_bytes=256)
        self._external_anchor = external_anchor
        self._leaves: List[bytes] = []
        self._epoch: int = 0
        self._witness_epoch: int = -1
        self._witness_count: int = 0
        self._witness_root: Optional[bytes] = None
        self._last_signed_checkpoint: Any = None

    @staticmethod
    def tree_depth(count: int) -> int:
        require_strict_int(count, "count", min_value=0)
        if count <= 1:
            return 0
        return (count - 1).bit_length()

    @staticmethod
    def _h_leaf(index: int, data: bytes) -> bytes:
        return hashlib.sha256(b"\x00" + struct.pack("<Q", index) + data).digest()

    @staticmethod
    def _h_node(left: bytes, right: bytes) -> bytes:
        return hashlib.sha256(b"\x01" + left + right).digest()

    @staticmethod
    def _tip_hash(store_id: str, epoch: int, count: int, tree_root: bytes) -> bytes:
        """Deployed little-endian tip commitment:
        `SHA-256(0x02 || u32_le(len(store_id_utf8)) || u64_le(epoch) || u64_le(count) || store_id_utf8 || tree_root)`.
        """
        sb = store_id.encode("utf-8")
        return hashlib.sha256(
            b"\x02" + struct.pack("<IQQ", len(sb), epoch, count) + sb + tree_root
        ).digest()

    def append_consented(self, payload: bytes) -> int:
        _require(isinstance(payload, bytes), f"payload must be bytes, got {type(payload).__name__}")
        self._leaves.append(payload)
        self._epoch += 1
        return len(self._leaves) - 1

    def _build_levels(self) -> List[List[bytes]]:
        """Build Merkle levels. Positive-count trees (`k >= 1`) strictly match Lean `V5M23`;
        empty archives (`k == 0`) retain the deployed `_MERKLE_EMPTY_ROOT` sentinel (`H("EMPTY_Z3")`)."""
        k = len(self._leaves)
        if k == 0:
            return [[_MERKLE_EMPTY_ROOT]]
        d = self.tree_depth(k)
        width = 1 << d
        lvl = [self._h_leaf(i, self._leaves[i]) for i in range(k)]
        if width > k:
            lvl.extend([_MERKLE_PAD_LEAF] * (width - k))
        levels: List[List[bytes]] = [lvl]
        while len(lvl) > 1:
            nxt: List[bytes] = []
            for i in range(0, len(lvl), 2):
                nxt.append(self._h_node(lvl[i], lvl[i + 1]))
            levels.append(nxt)
            lvl = nxt
        return levels

    def root_hash(self) -> bytes:
        """Header-committed tip hash binding `(store_id, epoch, count, merkle_tree_root)`."""
        tree_root = self._build_levels()[-1][0]
        return self._tip_hash(self._store_id, self._epoch, len(self._leaves), tree_root)

    def publish_external_witness(self) -> Tuple[int, int, bytes]:
        """Publish `(epoch, count, tip_hash)` to the monotonic Wall-F3 witness (anti-rollback & anti-equivocation)."""
        tip = self.root_hash()
        cnt = len(self._leaves)
        if self._witness_root is not None:
            if self._epoch < self._witness_epoch or cnt < self._witness_count:
                raise ValueError("ANTI_ROLLBACK_VIOLATION: archive epoch/count regressed below anchored witness.")
            if self._epoch == self._witness_epoch and not hmac.compare_digest(tip, self._witness_root):
                raise ValueError("EQUIVOCATION_CONFLICT: conflicting tip hash at already-anchored epoch.")
        if self._external_anchor is not None:
            if hasattr(self._external_anchor, "publish_checkpoint"):
                self._last_signed_checkpoint = self._external_anchor.publish_checkpoint(
                    self._store_id, self._epoch, self._epoch, tip.hex()
                )
            elif hasattr(self._external_anchor, "write_anchor"):
                self._external_anchor.write_anchor(self._store_id, self._epoch, self._epoch, tip.hex())
            else:
                raise TypeError("external_anchor must implement publish_checkpoint or write_anchor.")
        self._witness_epoch = self._epoch
        self._witness_count = cnt
        self._witness_root = tip
        return self._witness_epoch, self._witness_count, tip

    @property
    def last_signed_checkpoint(self) -> Any:
        return self._last_signed_checkpoint

    def open_proof(self, index: int) -> Tuple[bytes, Tuple[Tuple[bool, bytes], ...]]:
        """Return `(payload, siblings)` where each sibling is `(is_right_child, 32B_sibling_hash)`."""
        require_strict_int(index, "index", min_value=0, max_value=len(self._leaves) - 1)
        levels = self._build_levels()
        siblings: List[Tuple[bool, bytes]] = []
        idx = int(index)
        for lvl in levels[:-1]:
            if idx % 2 == 0:
                siblings.append((False, lvl[idx + 1]))
            else:
                siblings.append((True, lvl[idx - 1]))
            idx //= 2
        return self._leaves[index], tuple(siblings)

    def verify_opening(
        self,
        payload: bytes,
        siblings: Sequence[Tuple[bool, bytes]],
        expected_root: Optional[bytes] = None,
        *,
        index: Optional[int] = None,
        expected_count: Optional[int] = None,
        expected_epoch: Optional[int] = None,
        expected_store_id: Optional[str] = None,
    ) -> bool:
        """Fail-closed `V5M23.Accept` opening verifier (exact depth, bounds, position, header & root)."""
        if not isinstance(payload, bytes):
            return False
        if not isinstance(siblings, (tuple, list)):
            return False
        if expected_root is None:
            if self._witness_root is None:
                return False
            target_root = self._witness_root
            target_epoch = self._witness_epoch if expected_epoch is None else expected_epoch
            target_count = self._witness_count if expected_count is None else expected_count
            # Consult live ExternalMonotonicAnchor whenever attached (`W2-07-S05-F03`) to defeat rolled-back local witness cache!
            if self._external_anchor is not None:
                try:
                    ext = self._external_anchor.read_anchor(self._store_id)
                except Exception:
                    return False
                if ext is None:
                    return False
                if not isinstance(ext, (tuple, list)) or len(ext) != 3:
                    return False
                _ext_snap, ext_comm, ext_tip = ext
                if (
                    type(ext_comm) is not int
                    or ext_comm != target_epoch
                    or type(ext_tip) is not str
                    or not hmac.compare_digest(target_root.hex(), ext_tip.lower())
                ):
                    return False
        else:
            if not isinstance(expected_root, bytes) or len(expected_root) != 32:
                return False
            target_root = expected_root
            if (
                expected_count is None
                and expected_epoch is None
                and self._witness_root is not None
                and hmac.compare_digest(expected_root, self._witness_root)
            ):
                target_epoch = self._witness_epoch
                target_count = self._witness_count
            else:
                target_epoch = self._epoch if expected_epoch is None else expected_epoch
                target_count = len(self._leaves) if expected_count is None else expected_count

        target_store = self._store_id if expected_store_id is None else expected_store_id
        if not isinstance(target_store, str) or not target_store:
            return False
        if type(target_count) is not int or target_count <= 0:
            return False
        if type(target_epoch) is not int or target_epoch < 0:
            return False

        req_depth = self.tree_depth(target_count)
        if len(siblings) != req_depth:
            return False

        derived_index = 0
        parsed_sibs: List[Tuple[bool, bytes]] = []
        for bit_i, item in enumerate(siblings):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                return False
            is_right, sib = item
            if type(is_right) is not bool:
                return False
            if not isinstance(sib, bytes) or len(sib) != 32:
                return False
            if is_right:
                derived_index |= 1 << bit_i
            parsed_sibs.append((is_right, sib))

        if index is not None:
            if type(index) is not int or index != derived_index:
                return False
        if not (0 <= derived_index < target_count):
            return False

        cur = self._h_leaf(derived_index, payload)
        for is_right, sib in parsed_sibs:
            cur = self._h_node(sib, cur) if is_right else self._h_node(cur, sib)
        computed_tip = self._tip_hash(target_store, target_epoch, target_count, cur)
        return bool(hmac.compare_digest(computed_tip, target_root))


_TOTIENT_SIEVE_LIMIT = 200_000
_TOTIENT_PREFIX: Optional[List[int]] = None


def _get_totient_prefix() -> List[int]:
    global _TOTIENT_PREFIX
    if _TOTIENT_PREFIX is not None:
        return _TOTIENT_PREFIX
    n = _TOTIENT_SIEVE_LIMIT
    phi = list(range(n + 1))
    for i in range(2, n + 1):
        if phi[i] == i:
            for j in range(i, n + 1, i):
                phi[j] -= phi[j] // i
    acc = 0
    pref = [0] * (n + 1)
    for i in range(1, n + 1):
        acc += phi[i]
        pref[i] = acc
    _TOTIENT_PREFIX = pref
    return pref


def _farey_cardinality(n: int) -> int:
    """Exact Farey sequence cardinality `|F_n| = 1 + sum_{j=1}^n phi(j)` via Dirichlet hyperbola."""
    if n <= 0:
        return 1
    pref = _get_totient_prefix()
    memo: Dict[int, int] = {}

    def _phi_sum(m: int) -> int:
        if m <= _TOTIENT_SIEVE_LIMIT:
            return pref[m]
        cached = memo.get(m)
        if cached is not None:
            return cached
        val = m * (m + 1) // 2
        i = 2
        while i <= m:
            q = m // i
            j = m // q
            val -= (j - i + 1) * _phi_sum(q)
            i = j + 1
        memo[m] = val
        return val

    return 1 + _phi_sum(n)


@lru_cache(maxsize=16)
def farey_mean_horizon_bound(byte_budget: int) -> int:
    """Exact Farey-series first impossible horizon `K*(B) = min { n : |F_n| > 2^(8B) }` (`V5-M40`).

    Proved in `lean/V5M40FareyHammingSleepBounds.lean`:
      - `B = 1` byte (256 states) -> `K*(1) = 29` (`|F_28| = 243 <= 256 < |F_29| = 271`)
      - `B = 2` bytes (65,536 states) -> `K*(2) = 464` (`|F_463| = 65,407 <= 65,536 < |F_464| = 65,631`)
      - `B = 3` bytes (16,777,216 states) -> `K*(3) = 7,429` (`|F_7428| = 16,772,223 <= 2^24 < |F_7429| = 16,778,559`)
      - For higher exact budgets (`B <= 7`), seeds an exact integer threshold search from the
        asymptotic `(3 / pi^2) n^2` estimate and returns the verified least `n` with `|F_n| > 2^(8B)`.
    """
    b = require_strict_int(byte_budget, "byte_budget", min_value=1)
    _require(b <= 7, f"byte_budget={b} exceeds exact Farey threshold search range (max 7 bytes).")
    cap = 1 << (8 * b)
    est = max(1, int(math.floor(math.sqrt(float(cap - 1) * (math.pi ** 2) / 3.0))))
    lo = est
    step = max(1, est // 10_000)
    while lo > 1 and _farey_cardinality(lo) > cap:
        lo = max(1, lo - step)
        step *= 2
    hi = max(lo + 1, est)
    step = max(1, est // 10_000)
    while _farey_cardinality(hi) <= cap:
        hi += step
        step *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if _farey_cardinality(mid) > cap:
            hi = mid
        else:
            lo = mid + 1
    _require(
        _farey_cardinality(lo - 1) <= cap < _farey_cardinality(lo),
        f"Exact Farey horizon verification failed at B={b}, n={lo}.",
    )
    return int(lo)


__all__ = [
    "OneByteSleepGuard",
    "elias_fano_low_bits",
    "elias_fano_bit_length",
    "EliasFanoZone1Vault",
    "DeletableCountSketchZone2",
    "optimal_zone_byte_split",
    "AnchoredMerkleArchive",
    "farey_mean_horizon_bound",
]
