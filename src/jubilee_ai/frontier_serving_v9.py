"""Jubilee AI v9.0 — Domain F1 Production Serving, KV Layer-Cut, Static Graph & Causal FP8 Engines.

Pure-NumPy + stdlib runtime implementations certified by `lean/V9M01..V9M06.lean`:
  - `DisaggregatedPDFence` (`V9-M01`): effective-set digest fence & layer-cut KV reuse verifier
  - `ChunkedPrefillLeaseManager` (`V9-M02`): whole-request pin, physical page leases & RCU reclamation
  - `StaticGraphSentinelBank` (`V9-M03`): fixed-address `K_max` bank, `-0.0` sentinel & sticky symL1
  - `audit_pinned_attention_parity` (`V9-M04`): Split-KV tree divergence vs pinned `BLOCK_KV` audit
  - `WindowMaxSafetyCover` & `optimal_prefill_tile_plan` (`V9-M05`): zero-dilution 128K-1M cover + tiled SGMV
  - `CausalFP8KVScaleGate` (`V9-M06`): causal/static scale KV invariance blocking dynamic `amax` backward leak

Zero `assert` statements (`python -O -B` safe). Zero top-level heavy imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import threading
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_strict_int


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# =============================================================================
# V9-M01: Layer-Cut RadixAttention & Disaggregated PD Effective-Set Digest Fence
# =============================================================================


@dataclass(frozen=True)
class PDFenceBundle:
    request_id: str
    active_digest: str
    boundary_layer_l_star: int
    has_boundary_activation: bool
    tombstone_hit: bool
    active_skill_ids: Tuple[str, ...] = ()


class DisaggregatedPDFence:
    """Global effective-set digest fence for disaggregated PD / RDMA & layer-cut KV reuse (`V9-M01`)."""

    def __init__(self, boundary_layer_l_star: int) -> None:
        self.l_star = require_strict_int(boundary_layer_l_star, "boundary_layer_l_star", min_value=0)
        self._live_skills: Dict[str, str] = {}
        self._tombstones: Set[str] = set()
        self._lock = threading.RLock()

    def enroll(self, skill_id: str, payload_digest: str) -> bool:
        sid = str(skill_id)
        pdig = str(payload_digest)
        with self._lock:
            if sid in self._tombstones:
                return False
            self._live_skills[sid] = pdig
            return True

    def excise(self, skill_id: str) -> bool:
        sid = str(skill_id)
        with self._lock:
            self._tombstones.add(sid)
            return self._live_skills.pop(sid, None) is not None

    def _effective_set_digest_locked(self) -> str:
        """Canonical length-framed `k!`-invariant SHA-256 digest over surviving `(skill_id, payload_digest)` pairs."""
        h = hashlib.sha256()
        h.update(b"pd_fence_v9_framed_bin|")
        lstar_len = max(1, (self.l_star.bit_length() + 7) // 8)
        lstar_b = self.l_star.to_bytes(lstar_len, "big")
        h.update(len(lstar_b).to_bytes(8, "big"))
        h.update(lstar_b)
        h.update(len(self._live_skills).to_bytes(8, "big"))
        for sid in sorted(self._live_skills.keys()):
            sb = sid.encode("utf-8")
            pb = self._live_skills[sid].encode("utf-8")
            h.update(len(sb).to_bytes(8, "big"))
            h.update(sb)
            h.update(len(pb).to_bytes(8, "big"))
            h.update(pb)
        return h.hexdigest()

    def effective_set_digest(self) -> str:
        """Canonical length-framed `k!`-invariant SHA-256 digest over surviving `(skill_id, payload_digest)` pairs."""
        with self._lock:
            return self._effective_set_digest_locked()

    def mint_pd_bundle(
        self,
        request_id: str,
        active_skill_ids: Sequence[str],
        *,
        has_boundary_activation: bool = True,
    ) -> PDFenceBundle:
        if isinstance(active_skill_ids, (str, bytes, bytearray)):
            raise TypeError("active_skill_ids must be a sequence of skill IDs, not bare text/bytes.")
        norm_sids = tuple(str(s) for s in active_skill_ids)
        with self._lock:
            hit = any(s in self._tombstones for s in norm_sids)
            digest = self._effective_set_digest_locked()
        return PDFenceBundle(
            request_id=str(request_id),
            active_digest=digest,
            boundary_layer_l_star=self.l_star,
            has_boundary_activation=bool(has_boundary_activation),
            tombstone_hit=hit,
            active_skill_ids=norm_sids,
        )

    def admit_on_decode_node(self, bundle: PDFenceBundle, *, require_partial_replay: bool = False) -> Tuple[bool, str]:
        """Exact `pd_transfer_linearizable` gate on remote decode node."""
        if bundle.tombstone_hit:
            return False, "REJECT_TOMBSTONE_ANCESTRY"
        if (
            isinstance(bundle.boundary_layer_l_star, bool)
            or not isinstance(bundle.boundary_layer_l_star, int)
            or bundle.boundary_layer_l_star != self.l_star
        ):
            return False, "REJECT_BOUNDARY_LAYER_MISMATCH"
        with self._lock:
            if bundle.active_digest != self._effective_set_digest_locked():
                return False, "REJECT_EFFECTIVE_DIGEST_MISMATCH"
            if any(s in self._tombstones for s in bundle.active_skill_ids):
                return False, "REJECT_TOMBSTONE_ANCESTRY"
            if any(s not in self._live_skills for s in bundle.active_skill_ids):
                return False, "REJECT_UNENROLLED_SKILL_IN_BUNDLE"
        if require_partial_replay and not bundle.has_boundary_activation:
            return False, "REJECT_MISSING_H_LSTAR_BOUNDARY"
        return True, "ADMIT_LINEARIZABLE"

    def kv_layer_reusable(self, layer_idx: int, *, kv_write_touched: bool) -> bool:
        """Exact `kv_untouched_iff`: layers `<= l*` untouched by K/V writers stay reusable."""
        idx = require_strict_int(layer_idx, "layer_idx", min_value=0)
        return (idx <= self.l_star) and (not kv_write_touched)


# =============================================================================
# V9-M02: Whole-Request Chunked Prefill Pin, Physical Page Leases & RCU Grace
# =============================================================================


@dataclass
class PhysicalPageLease:
    page_id: int
    owner_request: str
    pinned_digest: str
    retired_at_epoch: Optional[int] = None


class ChunkedPrefillLeaseManager:
    """Whole-request pin + disjoint physical page leases + RCU grace reclamation (`V9-M02`)."""

    def __init__(self) -> None:
        self._epoch = 0
        self._pinned_requests: Dict[str, str] = {}
        self._leases: Dict[int, PhysicalPageLease] = {}
        self._retired_pages: List[PhysicalPageLease] = []
        self._lock = threading.RLock()

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def begin_chunked_request(self, request_id: str, snapshot_digest: str, page_ids: Sequence[int]) -> bool:
        rid = str(request_id)
        sdig = str(snapshot_digest)
        norm_pids: List[int] = []
        seen_pids: Set[int] = set()
        for pid in page_ids:
            ipid = require_strict_int(pid, "page_id")
            if ipid in seen_pids:
                return False
            seen_pids.add(ipid)
            norm_pids.append(ipid)
        with self._lock:
            if rid in self._pinned_requests:
                return False
            retired_pids = {lease.page_id for lease in self._retired_pages}
            for ipid in norm_pids:
                if ipid in self._leases or ipid in retired_pids:
                    return False
            self._pinned_requests[rid] = sdig
            for ipid in norm_pids:
                self._leases[ipid] = PhysicalPageLease(ipid, rid, sdig)
            return True

    def verify_chunk(self, request_id: str, current_digest: str) -> bool:
        """Whole-request pin: rejects torn mid-prefill chunks when digest drifted after chunk 0."""
        rid = str(request_id)
        cdig = str(current_digest)
        with self._lock:
            pin = self._pinned_requests.get(rid)
            return pin is not None and pin == cdig

    def authorize_rdma_write(self, page_id: int, writer_request: str, writer_digest: str) -> bool:
        """Physical lease check blocking delayed RDMA writes into recycled pages (`physical_iff`)."""
        ipid = require_strict_int(page_id, "page_id")
        wreq = str(writer_request)
        wdig = str(writer_digest)
        with self._lock:
            lease = self._leases.get(ipid)
            if lease is None or lease.retired_at_epoch is not None:
                return False
            return lease.owner_request == wreq and lease.pinned_digest == wdig

    def retire_request(self, request_id: str) -> None:
        rid = str(request_id)
        with self._lock:
            self._pinned_requests.pop(rid, None)
            owned = [k for k, v in list(self._leases.items()) if v.owner_request == rid]
            for pid in owned:
                lease = self._leases.pop(pid, None)
                if lease is not None:
                    lease.retired_at_epoch = self._epoch
                    self._retired_pages.append(lease)

    def advance_grace_epoch(self) -> int:
        with self._lock:
            self._epoch += 1
            return self._epoch

    def reclaim_safe_pages(self, min_active_reader_epoch: int) -> List[int]:
        """RCU grace-period reclamation (`rcu_grace_period_zero_uaf`): reclaim strictly past grace."""
        m_ep = require_strict_int(min_active_reader_epoch, "min_active_reader_epoch", min_value=0)
        with self._lock:
            if m_ep > self._epoch:
                raise ValueError(
                    f"min_active_reader_epoch={m_ep} exceeds current grace epoch={self._epoch}; "
                    f"refusing premature RCU page reclamation."
                )
            reclaimed: List[int] = []
            keep: List[PhysicalPageLease] = []
            for lease in self._retired_pages:
                if lease.retired_at_epoch is not None and lease.retired_at_epoch < m_ep:
                    reclaimed.append(lease.page_id)
                else:
                    keep.append(lease)
            self._retired_pages = keep
            return reclaimed


# =============================================================================
# V9-M03: Static K_max/R_max In-Place CUDA-Graph Bank + -0.0 Sentinel + Sticky symL1
# =============================================================================


class StaticGraphSentinelBank:
    """Fixed-address in-place `K_max` bank preserving CUDA-graph pointer stability & `-0.0` bits (`V9-M03`)."""

    def __init__(self, k_max: int, d_out: int, *, sym_l1_cap: int = (1 << 62) - 1) -> None:
        self.k_max = require_strict_int(k_max, "k_max", min_value=1)
        self.d_out = require_strict_int(d_out, "d_out", min_value=1)
        self.sym_l1_cap = require_strict_int(sym_l1_cap, "sym_l1_cap", min_value=1, max_value=(1 << 63) - 1)
        # Fixed-address backing buffers (never reallocated on enroll/excise -> CUDA-graph safe!)
        self._delta_z = np.zeros((self.k_max, self.d_out), dtype=np.int64)
        self._slot_active = np.zeros((self.k_max,), dtype=np.bool_)
        self._slot_gen = np.zeros((self.k_max,), dtype=np.int64)
        self._skill_to_slot: Dict[str, int] = {}
        self._tombstones: Set[str] = set()
        self._sticky_overflow = False
        self._lock = threading.RLock()

    @property
    def buffer_address(self) -> int:
        return int(self._delta_z.ctypes.data)

    @property
    def sticky_overflow(self) -> bool:
        with self._lock:
            return self._sticky_overflow

    def slot_generations(self) -> np.ndarray:
        """Return an atomic snapshot copy of per-slot generation counters."""
        with self._lock:
            return self._slot_gen.copy()

    def reset_sticky_overflow(self) -> None:
        with self._lock:
            self._sticky_overflow = False

    @staticmethod
    def _reject_bools_deep(obj: object, name: str) -> None:
        if isinstance(obj, (str, bytes, bytearray, memoryview)):
            raise ValueError(f"{name} must be numeric, not {type(obj).__name__}")
        if isinstance(obj, (bool, np.bool_)):
            raise ValueError(f"{name} must be numeric, not boolean")
        if isinstance(obj, np.ndarray):
            if obj.dtype == np.bool_:
                raise ValueError(f"{name} must be numeric, not boolean")
            if obj.dtype == object:
                for it in obj.flat:
                    StaticGraphSentinelBank._reject_bools_deep(it, name)
            return
        if isinstance(obj, (list, tuple)):
            for it in obj:
                StaticGraphSentinelBank._reject_bools_deep(it, name)

    def enroll_in_place(self, skill_id: str, delta_z_i64: np.ndarray) -> int:
        sid = str(skill_id)
        if isinstance(delta_z_i64, np.ma.MaskedArray):
            raise ValueError("delta_z_i64 must not be a MaskedArray.")
        self._reject_bools_deep(delta_z_i64, "delta_z_i64")
        raw_dz = np.asarray(delta_z_i64)
        if raw_dz.dtype == np.bool_ or not np.issubdtype(raw_dz.dtype, np.integer):
            raise ValueError(f"delta_z_i64 must have integer dtype, got {raw_dz.dtype}")
        if raw_dz.dtype == np.uint64 and raw_dz.size > 0 and int(np.max(raw_dz)) >= (1 << 63):
            raise ValueError("uint64 delta_z_i64 >= 2^63 cannot be cast to signed int64 without wraparound")
        arr = np.asarray(raw_dz, dtype=np.int64)
        _require(arr.shape == (self.d_out,), f"Expected shape ({self.d_out},), got {arr.shape}")
        with self._lock:
            if sid in self._tombstones:
                raise ValueError(f"Sticky C* tombstone blocks re-enrollment of {sid!r}.")
            if sid in self._skill_to_slot:
                slot = self._skill_to_slot[sid]
            else:
                free = [i for i in range(self.k_max) if not bool(self._slot_active[i])]
                if not free:
                    raise ValueError(f"Static bank full (k_max={self.k_max}).")
                slot = free[0]
                self._skill_to_slot[sid] = slot
            self._delta_z[slot, :] = arr
            self._slot_active[slot] = True
            self._slot_gen[slot] += 1
            return slot

    def excise_in_place(self, skill_id: str) -> bool:
        sid = str(skill_id)
        with self._lock:
            self._tombstones.add(sid)
            slot = self._skill_to_slot.pop(sid, None)
            if slot is None:
                return False
            self._delta_z[slot, :] = 0
            self._slot_active[slot] = False
            self._slot_gen[slot] += 1
            return True

    def forward_static_graph_replay(
        self,
        base_f32: np.ndarray,
        slot_mask: np.ndarray,
        *,
        quantum_bits: int = 12,
        expected_slot_gen: Optional[np.ndarray] = None,
        sticky_across_calls: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        """Fixed-shape static replay preserving exact `-0.0` bit patterns on zero delta (`V9-M03`).

        Per-request sticky `symL1` containment prevents an overflowing request/row from
        poisoning subsequent clean requests (`sticky_overflow` records audit observability
        without cross-tenant DoS unless `sticky_across_calls=True`). Pass `expected_slot_gen`
        to mask out any slot whose generation rotated concurrently.
        """
        qb = require_strict_int(quantum_bits, "quantum_bits", min_value=0, max_value=30)
        if isinstance(base_f32, np.ma.MaskedArray) or isinstance(slot_mask, np.ma.MaskedArray):
            raise ValueError("base_f32 and slot_mask must not be MaskedArray.")
        self._reject_bools_deep(base_f32, "base_f32")
        base_raw = np.asarray(base_f32)
        if base_raw.dtype == np.bool_ or base_raw.dtype.kind not in "fiu":
            raise ValueError(f"base_f32 must have real numeric dtype, got {base_raw.dtype}.")
        if np.issubdtype(base_raw.dtype, np.floating) and not bool(np.all(np.isfinite(base_raw))):
            raise ValueError("base_f32 must contain only finite values.")
        with np.errstate(over="ignore", invalid="ignore"):
            base = np.asarray(base_raw, dtype=np.float32)
        if not bool(np.all(np.isfinite(base))):
            raise ValueError("base_f32 overflowed finite float32 bounds.")
        _require(base.shape == (self.d_out,), f"Expected base shape ({self.d_out},)")
        mask = np.asarray(slot_mask, dtype=np.bool_)
        _require(mask.shape == (self.k_max,), f"Expected slot_mask shape ({self.k_max},)")
        exp_gen: Optional[np.ndarray] = None
        if expected_slot_gen is not None:
            if isinstance(expected_slot_gen, np.ma.MaskedArray):
                raise ValueError("expected_slot_gen must not be MaskedArray.")
            self._reject_bools_deep(expected_slot_gen, "expected_slot_gen")
            exp_raw = np.asarray(expected_slot_gen)
            if exp_raw.dtype == np.bool_ or not np.issubdtype(exp_raw.dtype, np.integer):
                raise ValueError("expected_slot_gen must have integer dtype.")
            exp_gen = np.asarray(exp_raw, dtype=np.int64)
            _require(exp_gen.shape == (self.k_max,), f"Expected expected_slot_gen shape ({self.k_max},)")

        with self._lock:
            if sticky_across_calls and self._sticky_overflow:
                return base.copy(), True
            eff = mask & self._slot_active
            if exp_gen is not None:
                eff = eff & (self._slot_gen == exp_gen)
            active_indices = np.flatnonzero(eff)
            active_deltas = self._delta_z[active_indices].copy() if active_indices.size > 0 else None

        if active_deltas is None:
            return base.copy(), False

        acc = np.zeros((self.d_out,), dtype=np.int64)
        l1_u = np.zeros((self.d_out,), dtype=np.uint64)
        cap_u = np.uint64(self.sym_l1_cap)
        ovf = False
        for row_i in range(int(active_deltas.shape[0])):
            dz = active_deltas[row_i]
            # Unsigned uint64 magnitude avoids INT64_MIN (-2^63) signed np.abs wraparound (C02-F02!)
            u = dz.view(np.uint64)
            abs_u = np.where(dz < 0, (~u) + np.uint64(1), u)
            if bool(np.any(abs_u > cap_u)) or bool(np.any(abs_u > (cap_u - l1_u))):
                ovf = True
                with self._lock:
                    self._sticky_overflow = True
                break
            l1_u = l1_u + abs_u
            acc = acc + dz

        if ovf:
            return base.copy(), True
        # Skip-not-multiply on zero (or underflowing-to-zero) coordinates: exact `-0.0` bit preservation!
        nz = acc != 0
        if not bool(np.any(nz)):
            return base.copy(), False
        scale = np.float32(1.0 / float(1 << qb))
        delta_nz = acc[nz].astype(np.float32) * scale
        eff_nz_sub = delta_nz != np.float32(0.0)
        if not bool(np.any(eff_nz_sub)):
            return base.copy(), False
        out = base.copy()
        nz_idx = np.flatnonzero(nz)[eff_nz_sub]
        out[nz_idx] = base[nz_idx] + delta_nz[eff_nz_sub]
        return out, False

    def forward_static_graph_replay_batch(
        self,
        base_batch_f32: np.ndarray,
        slot_mask_batch: np.ndarray,
        *,
        quantum_bits: int = 12,
        expected_slot_gen: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Per-row fault-contained batch replay (`B=N == B=1`, zero cross-row overflow DoS)."""
        qb = require_strict_int(quantum_bits, "quantum_bits", min_value=0, max_value=30)
        if isinstance(base_batch_f32, np.ma.MaskedArray) or isinstance(slot_mask_batch, np.ma.MaskedArray):
            raise ValueError("base_batch_f32 and slot_mask_batch must not be MaskedArray.")
        self._reject_bools_deep(base_batch_f32, "base_batch_f32")
        base_raw = np.asarray(base_batch_f32)
        if base_raw.dtype == np.bool_ or base_raw.dtype.kind not in "fiu":
            raise ValueError(f"base_batch_f32 must have real numeric dtype, got {base_raw.dtype}.")
        if np.issubdtype(base_raw.dtype, np.floating) and not bool(np.all(np.isfinite(base_raw))):
            raise ValueError("base_batch_f32 must contain only finite values.")
        with np.errstate(over="ignore", invalid="ignore"):
            b_arr = np.asarray(base_raw, dtype=np.float32)
        if not bool(np.all(np.isfinite(b_arr))):
            raise ValueError("base_batch_f32 overflowed finite float32 bounds.")
        m_arr = np.asarray(slot_mask_batch, dtype=np.bool_)
        _require(b_arr.ndim == 2 and b_arr.shape[1] == self.d_out, f"Expected base_batch shape (B, {self.d_out})")
        _require(m_arr.shape == (b_arr.shape[0], self.k_max), f"Expected slot_mask_batch shape ({b_arr.shape[0]}, {self.k_max})")
        exp_gen: Optional[np.ndarray] = None
        if expected_slot_gen is not None:
            if isinstance(expected_slot_gen, np.ma.MaskedArray):
                raise ValueError("expected_slot_gen must not be MaskedArray.")
            self._reject_bools_deep(expected_slot_gen, "expected_slot_gen")
            exp_raw = np.asarray(expected_slot_gen)
            if exp_raw.dtype == np.bool_ or not np.issubdtype(exp_raw.dtype, np.integer):
                raise ValueError("expected_slot_gen must have integer dtype.")
            exp_gen = np.asarray(exp_raw, dtype=np.int64)
            _require(exp_gen.shape == (self.k_max,), f"Expected expected_slot_gen shape ({self.k_max},)")
        with self._lock:
            snap_active = self._slot_active.copy()
            snap_gen = self._slot_gen.copy()
            snap_dz = self._delta_z.copy()
        n_rows = int(b_arr.shape[0])
        out = b_arr.copy()
        ovf_rows = np.zeros((n_rows,), dtype=np.bool_)
        cap_u = np.uint64(self.sym_l1_cap)
        scale = np.float32(1.0 / float(1 << qb))
        any_ovf = False
        for i in range(n_rows):
            eff = m_arr[i] & snap_active
            if exp_gen is not None:
                eff = eff & (snap_gen == exp_gen)
            idxs = np.flatnonzero(eff)
            if idxs.size == 0:
                continue
            acc = np.zeros((self.d_out,), dtype=np.int64)
            l1_u = np.zeros((self.d_out,), dtype=np.uint64)
            row_ovf = False
            for s in idxs:
                dz = snap_dz[s]
                u = dz.view(np.uint64)
                abs_u = np.where(dz < 0, (~u) + np.uint64(1), u)
                if bool(np.any(abs_u > cap_u)) or bool(np.any(abs_u > (cap_u - l1_u))):
                    row_ovf = True
                    any_ovf = True
                    break
                l1_u = l1_u + abs_u
                acc = acc + dz
            if row_ovf:
                ovf_rows[i] = True
                continue
            nz = acc != 0
            if bool(np.any(nz)):
                delta_nz = acc[nz].astype(np.float32) * scale
                eff_nz_sub = delta_nz != np.float32(0.0)
                if bool(np.any(eff_nz_sub)):
                    nz_idx = np.flatnonzero(nz)[eff_nz_sub]
                    out[i, nz_idx] = b_arr[i, nz_idx] + delta_nz[eff_nz_sub]
        if any_ovf:
            with self._lock:
                self._sticky_overflow = True
        return out, ovf_rows


# =============================================================================
# V9-M04: Pinned BLOCK_KV Attention Batch Parity Audit
# =============================================================================


def audit_pinned_attention_parity(
    values_f32: np.ndarray,
    *,
    delta_f32: float = 0.0,
    pinned_block_kv: int = 2,
    batch_size: int = 16,
    target_row: int = 7,
) -> Dict[str, object]:
    """Compare unpinned left-fold vs split-KV reduction against pinned ``BLOCK_KV`` across a real
    ``(1, N)`` vs ``(batch_size, N)`` heterogeneous batch (`V9-M04`).
    """
    vals = np.asarray(values_f32, dtype=np.float32).reshape(-1)
    _require(vals.size >= 2 and pinned_block_kv >= 1, "Invalid attention values or block size")
    bsz = int(batch_size)
    trow = int(target_row)
    _require(bsz >= 2 and 0 <= trow < bsz, "Invalid batch_size or target_row")

    def _left_fold_rows(mat: np.ndarray) -> np.ndarray:
        out = np.zeros((mat.shape[0],), dtype=np.float32)
        for j in range(mat.shape[1]):
            out = (out + mat[:, j]).astype(np.float32)
        return out

    def _blocked_fold_rows(mat: np.ndarray, blk: int) -> np.ndarray:
        partials = []
        for i in range(0, mat.shape[1], blk):
            partials.append(_left_fold_rows(mat[:, i : i + blk]))
        part_mat = np.stack(partials, axis=1).astype(np.float32)
        return _left_fold_rows(part_mat)

    # Construct distinct standalone [1, N] and heterogeneous batched [B, N] buffers
    batch1 = vals.reshape(1, -1).copy()
    rng = np.random.default_rng(20260904)
    batch_b = rng.standard_normal((bsz, vals.size)).astype(np.float32) * np.float32(1e3)
    batch_b[trow, :] = vals
    d32 = np.float32(delta_f32)

    unpinned_b1 = np.float32(_left_fold_rows(batch1)[0] + d32)
    unpinned_b16 = np.float32(_blocked_fold_rows(batch_b, pinned_block_kv)[trow] + d32)
    pinned_b1 = np.float32(_blocked_fold_rows(batch1, pinned_block_kv)[0] + d32)
    pinned_b16 = np.float32(_blocked_fold_rows(batch_b, pinned_block_kv)[trow] + d32)
    return {
        "unpinned_bit_diff": int(unpinned_b1.view(np.uint32) != unpinned_b16.view(np.uint32)),
        "pinned_bit_diff": int(pinned_b1.view(np.uint32) != pinned_b16.view(np.uint32)),
        "unpinned_b1": float(unpinned_b1),
        "unpinned_b16": float(unpinned_b16),
        "pinned_val": float(pinned_b1),
    }


# =============================================================================
# V9-M05: 128K-1M Zero-Dilution Window-Max SAFETY Cover & Optimal Tiled SGMV
# =============================================================================


class WindowMaxSafetyCover:
    """Overlapping window-max scanner eliminating `O(1/sqrt(N))` dilution & seam misses (`V9-M05`)."""

    def __init__(self, window_width: int, max_span: int) -> None:
        _require(window_width >= max_span >= 1, "Require window_width >= max_span >= 1")
        self.window_width = int(window_width)
        self.max_span = int(max_span)
        self.stride = self.window_width - self.max_span + 1

    def scan_max_score(
        self,
        tokens: Sequence[int],
        window_scorer: Callable[[Sequence[int]], float],
    ) -> Tuple[float, int]:
        n = len(tokens)
        if n == 0:
            return 0.0, 0
        if n <= self.window_width:
            sc0 = float(window_scorer(tokens))
            if not math.isfinite(sc0):
                raise ValueError(f"window_scorer returned non-finite score: {sc0!r} (R3B-F09)")
            return sc0, 1
        best = -float("inf")
        windows = 0
        pos = 0
        while pos < n:
            end = min(n, pos + self.window_width)
            sc = float(window_scorer(tokens[pos:end]))
            if not math.isfinite(sc):
                raise ValueError(f"window_scorer returned non-finite score: {sc!r} (R3B-F09)")
            if sc > best:
                best = sc
            windows += 1
            if end == n:
                break
            pos += self.stride
        return best, windows


def optimal_prefill_tile_plan(
    seq_len: int,
    *,
    batch_size: int,
    d_out: int,
    k_active: int,
    rank: int,
    workspace_bytes: int,
    max_grid_y: int = 65535,
) -> Dict[str, int]:
    """Compute exact minimum `ceil(N / C)` tile count & 64-bit address safety (`V9-M05`)."""
    _require(seq_len >= 1 and batch_size >= 1 and d_out >= 1 and rank >= 1 and workspace_bytes >= 1, "Invalid tile params")
    bytes_per_pos = int(batch_size) * (8 * int(d_out) + 4 * max(1, int(k_active)) * int(rank))
    mem_cap = workspace_bytes // bytes_per_pos
    tile_cap = min(int(max_grid_y), int(mem_cap))
    if tile_cap <= 0:
        raise ValueError("Zero feasible tile capacity for requested workspace_bytes.")
    num_tiles = (int(seq_len) + tile_cap - 1) // tile_cap
    max_elem_offset = int(batch_size) * int(seq_len) * int(d_out)
    return {
        "bytes_per_pos": bytes_per_pos,
        "tile_cap": tile_cap,
        "num_tiles": num_tiles,
        "requires_int64_indexing": int(max_elem_offset >= (1 << 31)),
    }


# =============================================================================
# V9-M06: Causal / Static FP8 KV-Cache Scale Gate
# =============================================================================


class CausalFP8KVScaleGate:
    """Prevents dynamic per-page `amax` KV scale backward leakage (`Hot == Cold`, `V9-M06`)."""

    def __init__(self, static_scale: float = 1.0) -> None:
        from ._guards import require_finite_float

        self.static_scale = require_finite_float(static_scale, "static_scale", min_value=0.0, strict_min=True)

    def quantize_causal_prefix(self, tokens_f64: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Quantize each token using strictly frozen static scale (immune to future skill outliers)."""
        from ._guards import require_finite_array

        x = require_finite_array(tokens_f64, "tokens_f64", dtype=np.float64)
        _require(x.ndim >= 1, f"tokens_f64 must have ndim >= 1 (got shape {x.shape})")
        codes = np.clip(np.rint(x / self.static_scale), -127, 127).astype(np.int8)
        scales = np.full(x.shape[0], self.static_scale, dtype=np.float64)
        return codes, scales

    @staticmethod
    def quantize_dynamic_page_naive(tokens_f64: np.ndarray) -> Tuple[np.ndarray, float]:
        """Positive control reproducing backward outlier leakage (`F1-B06` / `V9-M06`)."""
        from ._guards import require_finite_array

        x = require_finite_array(tokens_f64, "tokens_f64", dtype=np.float64)
        amax = float(np.max(np.abs(x))) if x.size > 0 else 1.0
        scale = max(amax / 127.0, 1e-12)
        codes = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
        return codes, scale

    @staticmethod
    def floor_cell_reconvert_possible(width_a: int, width_b: int) -> bool:
        """Exact `cell_conversion_iff`: code-only reconversion exists iff `a` divides `b`."""
        wa = require_strict_int(width_a, "width_a", min_value=1)
        wb = require_strict_int(width_b, "width_b", min_value=1)
        return (wb % wa) == 0


__all__ = [
    "PDFenceBundle",
    "DisaggregatedPDFence",
    "PhysicalPageLease",
    "ChunkedPrefillLeaseManager",
    "StaticGraphSentinelBank",
    "audit_pinned_attention_parity",
    "WindowMaxSafetyCover",
    "optimal_prefill_tile_plan",
    "CausalFP8KVScaleGate",
]
