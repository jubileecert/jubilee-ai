"""[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]

Jubilee AI v6.0 — Analytical Reference Model for Wall 3: Stigmergic Zero-Cue Multi-Hop Composition
(`V6-M13`–`V6-M18`).

Scope notice: Pure-Python/NumPy analytical reference/simulation model corresponding to the Lean 4
theorems below; not a production multi-hop GPU inference engine.

Pure-NumPy, zero-assert (`python -O -B` safe) runtime corresponding to:
  - `lean/V6M13CoFireBandColoring.lean` (proper co-fire graph coloring `chi * r <= d` exact iff)
  - `lean/V6M14IntegerGateEnvelope.lean` (certified integer box/ellipsoid gate + `H = |live|`)
  - `lean/V6M15DescendantReplayStratified.lean` (minimal causal-descendant taint closure & non-monotone excision)
  - `lean/V6M16SparseDiamondWaveKernel.lean` (sparse causal-diamond compiler & `B=16 vs B=1` parity)
  - `lean/V6M17LayerDAGLipschitz.lean` (two-sided non-linear Lipschitz propagation bracket)
  - `lean/V6M18TransactionalCascadeWitness.lean` (atomic repair + semantic `ExecWitness` replay)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
import threading
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_strict_int, require_utf8_str
from .hybrid_memory import _canonical_identity_key


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


class CoFireBandAllocator:
    """Co-fire graph coloring band allocator (`V6-M13`).

    Proved in `V6M13CoFireBandColoring.lean`:
      - Exact zero-leakage band readout holds **iff** the band assignment is a proper coloring
        of the co-fire graph, requiring only `chi(G) * band_width <= hidden_dim` coordinates!
      - Private width-`r` bands for `K` skills are pigeonhole-impossible whenever `K * r > hidden_dim`.
    """

    def __init__(self, hidden_dim: int, band_width: int = 8) -> None:
        _require(int(hidden_dim) >= 1 and int(band_width) >= 1, "Dimensions must be >= 1.")
        self.hidden_dim = int(hidden_dim)
        self.band_width = int(band_width)

    @property
    def max_disjoint_bands(self) -> int:
        return int(self.hidden_dim // self.band_width)

    def allocate(
        self,
        skill_ids: Sequence[str],
        cofire_edges: Sequence[Tuple[str, str]],
    ) -> Dict[str, int]:
        """Deterministic canonical greedy coloring (order-invariant across input permutations)."""
        nodes = sorted(set(str(s) for s in skill_ids))
        adj: Dict[str, Set[str]] = {u: set() for u in nodes}
        for u_raw, v_raw in cofire_edges:
            u, v = str(u_raw), str(v_raw)
            if u != v and u in adj and v in adj:
                adj[u].add(v)
                adj[v].add(u)
        # Canonical Welsh-Powell ordering: descending degree, then lexicographic ID
        ordered = sorted(nodes, key=lambda n: (-len(adj[n]), n))
        colors: Dict[str, int] = {}
        for u in ordered:
            used = {colors[nb] for nb in adj[u] if nb in colors}
            c = 0
            while c in used:
                c += 1
            if c >= self.max_disjoint_bands:
                raise ValueError(
                    f"BAND_CAPACITY_EXCEEDED: color {c} >= max_disjoint_bands={self.max_disjoint_bands} "
                    f"(hidden_dim={self.hidden_dim}, band_width={self.band_width})."
                )
            colors[u] = c
        return colors

    @staticmethod
    def verify_proper_coloring(
        colors: Dict[str, int],
        cofire_edges: Sequence[Tuple[str, str]],
    ) -> bool:
        for u_raw, v_raw in cofire_edges:
            u, v = str(u_raw), str(v_raw)
            if u != v and u in colors and v in colors and colors[u] == colors[v]:
                return False
        return True


@dataclass(frozen=True)
class StigmergicWaveSkill:
    """Single fire-once skill operating on an integer pheromone register (`V6-M14`–`V6-M18`).

    Fires in a synchronous wave when `min_coord <= register[read_band] <= max_coord`
    (supporting both monotone threshold gates `max_coord = None` and non-monotone box gates!),
    depositing exact integer `deposit_delta` onto `write_band`.
    """

    skill_id: str
    read_band: int
    min_threshold: int
    write_band: int
    deposit_delta: int
    max_threshold: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "skill_id", require_utf8_str(self.skill_id, "skill_id"))
        object.__setattr__(self, "read_band", require_strict_int(self.read_band, "read_band", min_value=0))
        object.__setattr__(self, "min_threshold", require_strict_int(self.min_threshold, "min_threshold"))
        object.__setattr__(self, "write_band", require_strict_int(self.write_band, "write_band", min_value=0))
        object.__setattr__(self, "deposit_delta", require_strict_int(self.deposit_delta, "deposit_delta"))
        if self.max_threshold is not None:
            object.__setattr__(self, "max_threshold", require_strict_int(self.max_threshold, "max_threshold"))

    def matches(self, register: np.ndarray) -> bool:
        val = int(register[self.read_band])
        if val < int(self.min_threshold):
            return False
        if self.max_threshold is not None and val > int(self.max_threshold):
            return False
        return True


@dataclass(frozen=True)
class CascadeTrace:
    """Deterministic wave-by-wave execution receipt (`V6-M16`, `V6-M18`)."""

    final_register: np.ndarray
    waves: Tuple[Tuple[str, ...], ...]
    fired_skills: FrozenSet[str]
    register_sha256: str
    trace_witness_sha256: str
    bank_state_digest: Optional[str] = None
    init_register_sha256: Optional[str] = None
    full_bank_scope: bool = True


class SynchronousStigmergicCascade:
    """Synchronous fire-once integer-pheromone multi-hop cascade (`V6-W3`).

    Guarantees proved across `V6M13..V6M18`:
      1. **Exact Horizon Termination:** Always settles in `<= |live|` waves.
      2. **Exact `k!` Order Invariance:** Synchronous Abelian integer accumulation per wave
         gives bit-identical trajectories regardless of enrollment order.
      3. **Exact `B = 16 vs B = 1` Batch Parity (`V6-M16`):** Running a heterogeneous batch
         of initial registers matches standalone per-row execution bit-for-bit.
      4. **Minimal Causal-Descendant Mid-Chain Excision (`V6-M15`):** Computing exact taint
         reachability lets excision reuse all untouched prefix waves and match cold rebuild
         bit-for-bit (`Hot == Cold`, `DelSHA == 0`), even for non-monotone box gates!
    """

    def __init__(self, num_bands: int, *, max_abs_register: int = (1 << 60)) -> None:
        self.num_bands = require_strict_int(num_bands, "num_bands", min_value=1)
        self.max_abs_register = require_strict_int(max_abs_register, "max_abs_register", min_value=0)
        self._lock = threading.RLock()
        self._skills: Dict[str, StigmergicWaveSkill] = {}
        self._live_canon: Dict[str, str] = {}
        self._tombstones: Set[str] = set()
        self._tombstones_canon: Set[str] = set()

    @staticmethod
    def _canon_id(skill_id: str) -> str:
        return _canonical_identity_key(require_utf8_str(skill_id, "skill_id"))

    def enroll(self, skill: StigmergicWaveSkill) -> bool:
        _require(0 <= skill.read_band < self.num_bands, "read_band out of range.")
        _require(0 <= skill.write_band < self.num_bands, "write_band out of range.")
        canon = self._canon_id(skill.skill_id)
        with self._lock:
            if (
                skill.skill_id in self._tombstones
                or canon in self._tombstones_canon
                or skill.skill_id in self._skills
                or canon in self._live_canon
            ):
                return False
            self._skills[skill.skill_id] = skill
            self._live_canon[canon] = skill.skill_id
            return True

    def excise(self, skill_id: str) -> bool:
        sid = require_utf8_str(skill_id, "skill_id")
        canon = self._canon_id(sid)
        with self._lock:
            self._tombstones.add(sid)
            self._tombstones_canon.add(canon)
            removed = self._skills.pop(sid, None) is not None
            live_raw = self._live_canon.pop(canon, None)
            if live_raw is not None and live_raw != sid:
                if self._skills.pop(live_raw, None) is not None:
                    removed = True
                self._tombstones.add(live_raw)
            return removed

    def _hash_register(self, reg: np.ndarray) -> str:
        return hashlib.sha256(np.asarray(reg, dtype="<i8").tobytes()).hexdigest()

    @staticmethod
    def _new_trace_hasher(init_reg: np.ndarray) -> "hashlib._Hash":
        h = hashlib.sha256(b"stigmergic_trace_v2:")
        h.update(np.asarray(init_reg, dtype="<i8").tobytes())
        return h

    @staticmethod
    def _update_trace_hasher(h: "hashlib._Hash", wtup: Sequence[str], reg: np.ndarray) -> None:
        h.update(struct.pack(">Q", len(wtup)))
        for s_id in wtup:
            sb = s_id.encode("utf-8")
            h.update(struct.pack(">Q", len(sb)))
            h.update(sb)
        h.update(np.asarray(reg, dtype="<i8").tobytes())

    @staticmethod
    def _subset_state_digest(full_digest: str, allowed: Sequence[str]) -> str:
        h = hashlib.sha256(b"stigmergic_subset_v3:")
        fd = full_digest.encode("ascii")
        h.update(struct.pack(">QQ", len(fd), len(allowed)))
        h.update(fd)
        for sid in allowed:
            sb = sid.encode("utf-8")
            h.update(struct.pack(">Q", len(sb)))
            h.update(sb)
        return h.hexdigest()

    def _bank_state_digest_locked(self) -> str:
        def _enc_int(v: int) -> bytes:
            blen = max(1, (v.bit_length() + 8) // 8)
            return v.to_bytes(blen, "big", signed=True)

        h = hashlib.sha256()
        sids = sorted(self._skills.keys())
        h.update(b"stigmergic_bank_v3:")
        h.update(struct.pack(">QQ", self.num_bands, len(sids)))
        for sid in sids:
            sk = self._skills[sid]
            sb = sid.encode("utf-8")
            fields = (
                sb,
                _enc_int(sk.read_band),
                _enc_int(sk.min_threshold),
                _enc_int(sk.write_band),
                _enc_int(sk.deposit_delta),
                b"N" if sk.max_threshold is None else (b"V" + _enc_int(sk.max_threshold)),
            )
            for fb in fields:
                h.update(struct.pack(">Q", len(fb)))
                h.update(fb)
        return h.hexdigest()

    def _validate_init_register(self, init_register: np.ndarray) -> np.ndarray:
        """Strictly validate 1D integer register and enforce max_abs_register BEFORE wave 0 (`W2-03-S07-F05`)."""
        if isinstance(init_register, np.ma.MaskedArray):
            raise ValueError("init_register forbids MaskedArray inputs.")
        if isinstance(init_register, (str, bytes, bytearray, memoryview, bool, np.bool_)):
            raise ValueError(f"init_register must be a 1D integer array, got {type(init_register).__name__}.")
        raw = np.asarray(init_register)
        if raw.ndim != 1 or int(raw.shape[0]) != self.num_bands:
            raise ValueError("init_register shape mismatch.")
        vals: List[int] = []
        if raw.dtype == np.bool_:
            raise ValueError("init_register forbids boolean dtype.")
        if raw.dtype == object:
            for item in raw.tolist():
                v = require_strict_int(item, "init_register[]")
                vals.append(v)
        elif np.issubdtype(raw.dtype, np.integer):
            for item in raw.tolist():
                vals.append(int(item))
        else:
            raise ValueError(f"init_register must have integer dtype (float/NaN/bool forbidden), got {raw.dtype}.")
        for v in vals:
            _require(abs(v) <= self.max_abs_register, "INT64_REG_OVERFLOW_GUARD")
            _require(-(1 << 63) <= v < (1 << 63), "INT64_REG_OVERFLOW_GUARD")
        return np.array(vals, dtype=np.int64)

    def _apply_checked_wave(self, reg: np.ndarray, wave_fired: Sequence[str]) -> np.ndarray:
        """Apply one synchronous wave using checked arbitrary-precision Python integer arithmetic."""
        wave_delta = [0] * self.num_bands
        for sid in wave_fired:
            sk = self._skills[sid]
            wave_delta[sk.write_band] += int(sk.deposit_delta)
        next_vals = [int(reg[b]) + wave_delta[b] for b in range(self.num_bands)]
        for b in range(self.num_bands):
            _require(abs(wave_delta[b]) <= self.max_abs_register, "INT64_WAVE_OVERFLOW_GUARD")
            _require(abs(next_vals[b]) <= self.max_abs_register, "INT64_REG_OVERFLOW_GUARD")
            _require(-(1 << 63) <= next_vals[b] < (1 << 63), "INT64_REG_OVERFLOW_GUARD")
        return np.array(next_vals, dtype=np.int64)

    def run_single(
        self,
        init_register: np.ndarray,
        *,
        max_hops: Optional[int] = None,
        active_subset: Optional[Iterable[str]] = None,
    ) -> CascadeTrace:
        """Execute synchronous fire-once wave cascade from `init_register`."""
        reg = self._validate_init_register(init_register)
        init_sha = self._hash_register(reg)
        if max_hops is not None:
            mh = require_strict_int(max_hops, "max_hops", min_value=0)
        else:
            mh = None
        with self._lock:
            full_state_digest = self._bank_state_digest_locked()
            is_full_bank = active_subset is None
            allowed = (
                sorted(set(require_utf8_str(s, "active_subset[]") for s in active_subset) & set(self._skills.keys()))
                if active_subset is not None
                else sorted(self._skills.keys())
            )
            state_digest = full_state_digest if is_full_bank else self._subset_state_digest(full_state_digest, allowed)
            horizon = len(allowed) if mh is None else min(mh, len(allowed))
            fired: Set[str] = set()
            waves: List[Tuple[str, ...]] = []
            w_hasher = self._new_trace_hasher(reg)

            for _ in range(horizon):
                wave_fired = [
                    sid for sid in allowed if (sid not in fired) and self._skills[sid].matches(reg)
                ]
                if not wave_fired:
                    break
                reg = self._apply_checked_wave(reg, wave_fired)
                fired.update(wave_fired)
                wtup = tuple(wave_fired)
                waves.append(wtup)
                self._update_trace_hasher(w_hasher, wtup, reg)

            return CascadeTrace(
                final_register=reg,
                waves=tuple(waves),
                fired_skills=frozenset(fired),
                register_sha256=self._hash_register(reg),
                trace_witness_sha256=w_hasher.hexdigest(),
                bank_state_digest=state_digest,
                init_register_sha256=init_sha,
                full_bank_scope=is_full_bank,
            )

    def run_batch(
        self,
        batch_registers: np.ndarray,
        *,
        row_subsets: Optional[Sequence[Optional[Iterable[str]]]] = None,
        max_hops: Optional[int] = None,
    ) -> List[CascadeTrace]:
        """Exact `B = 16 vs B = 1` bit-identical heterogeneous multi-row cascade (`V6-M16`)."""
        if isinstance(batch_registers, np.ma.MaskedArray):
            raise ValueError("batch_registers forbids MaskedArray inputs.")
        raw = np.asarray(batch_registers)
        _require(raw.ndim == 2 and int(raw.shape[1]) == self.num_bands, "batch_registers must be (B, num_bands).")
        if raw.dtype == np.bool_ or (raw.dtype != object and not np.issubdtype(raw.dtype, np.integer)):
            raise ValueError(f"batch_registers must have integer dtype, got {raw.dtype}.")
        with self._lock:
            out: List[CascadeTrace] = []
            for i in range(raw.shape[0]):
                sub = row_subsets[i] if row_subsets is not None else None
                out.append(self.run_single(raw[i], max_hops=max_hops, active_subset=sub))
            return out

    def causal_descendants(self, root_skill_id: str) -> FrozenSet[str]:
        """Compute canonical wave-by-wave taint closure of causal descendants (`V6-M15`)."""
        rid = require_utf8_str(root_skill_id, "root_skill_id")
        with self._lock:
            if rid not in self._skills:
                return frozenset()
            tainted_bands: Set[int] = {self._skills[rid].write_band}
            tainted_skills: Set[str] = {rid}
            changed = True
            while changed:
                changed = False
                for sid in sorted(self._skills.keys()):
                    if sid not in tainted_skills and self._skills[sid].read_band in tainted_bands:
                        tainted_skills.add(sid)
                        tainted_bands.add(self._skills[sid].write_band)
                        changed = True
            return frozenset(tainted_skills)

    def excise_with_prefix_reuse(
        self,
        skill_id: str,
        init_register: np.ndarray,
        prior_trace: CascadeTrace,
    ) -> Tuple[CascadeTrace, int]:
        """Excise `skill_id`, reusing all waves strictly prior to `skill_id`'s firing wave (`V6-M15`).

        Verifies cryptographic binding of `prior_trace` to the pre-excision bank state and
        `init_register`; falls back safely to a cold run whenever `prior_trace` is stale or
        unbound, guaranteeing unconditional `Hot == Cold` (`DelSHA == 0`, `W2-03-S07-F09`).
        """
        sid = require_utf8_str(skill_id, "skill_id")
        reg_init = self._validate_init_register(init_register)
        init_sha = self._hash_register(reg_init)
        with self._lock:
            pre_digest = self._bank_state_digest_locked()
            canon = self._canon_id(sid)
            target_raw = self._live_canon.get(canon, sid)
            trace_bound = (
                prior_trace.full_bank_scope is True
                and prior_trace.bank_state_digest is not None
                and prior_trace.bank_state_digest == pre_digest
                and prior_trace.init_register_sha256 is not None
                and prior_trace.init_register_sha256 == init_sha
            )
            if trace_bound:
                # Verify prior_trace.trace_witness_sha256 & register_sha256 on pre-excision bank before prefix reuse
                try:
                    ver_reg = reg_init.copy()
                    ver_seen: Set[str] = set()
                    ver_hasher = self._new_trace_hasher(ver_reg)
                    sorted_all = sorted(self._skills.keys())
                    for wtup_v in prior_trace.waves:
                        if not wtup_v:
                            trace_bound = False
                            break
                        expected_wave = tuple(
                            s for s in sorted_all if (s not in ver_seen) and self._skills[s].matches(ver_reg)
                        )
                        if tuple(wtup_v) != expected_wave:
                            trace_bound = False
                            break
                        ver_seen.update(expected_wave)
                        ver_reg = self._apply_checked_wave(ver_reg, expected_wave)
                        self._update_trace_hasher(ver_hasher, expected_wave, ver_reg)
                    if trace_bound and (
                        ver_hasher.hexdigest() != prior_trace.trace_witness_sha256
                        or self._hash_register(ver_reg) != prior_trace.register_sha256
                    ):
                        trace_bound = False
                except ValueError:
                    trace_bound = False

            # Find earliest wave index where `sid` (or its canonical alias) fired
            cut_wave = len(prior_trace.waves)
            for w_idx, wtup in enumerate(prior_trace.waves):
                if sid in wtup or target_raw in wtup:
                    cut_wave = w_idx
                    break
            self.excise(sid)

            if not trace_bound:
                return self.run_single(reg_init), 0

            if cut_wave == len(prior_trace.waves):
                # Never fired in bound prior_trace: cold run is identical with all prefix waves preserved
                return self.run_single(reg_init), len(prior_trace.waves)

            # Replay strictly untouched prefix waves 0..cut_wave-1, then resume synchronously on live bank!
            reg = reg_init.copy()
            fired: Set[str] = set()
            waves: List[Tuple[str, ...]] = []
            w_hasher = self._new_trace_hasher(reg)
            for w_idx in range(cut_wave):
                wtup = tuple(s for s in prior_trace.waves[w_idx] if s in self._skills)
                reg = self._apply_checked_wave(reg, wtup)
                fired.update(wtup)
                waves.append(wtup)
                self._update_trace_hasher(w_hasher, wtup, reg)

            allowed = sorted(self._skills.keys())
            for _ in range(len(allowed)):
                wave_fired = [
                    s for s in allowed if (s not in fired) and self._skills[s].matches(reg)
                ]
                if not wave_fired:
                    break
                reg = self._apply_checked_wave(reg, wave_fired)
                fired.update(wave_fired)
                wtup = tuple(wave_fired)
                waves.append(wtup)
                self._update_trace_hasher(w_hasher, wtup, reg)

            repaired = CascadeTrace(
                final_register=reg,
                waves=tuple(waves),
                fired_skills=frozenset(fired),
                register_sha256=self._hash_register(reg),
                trace_witness_sha256=w_hasher.hexdigest(),
                bank_state_digest=self._bank_state_digest_locked(),
                init_register_sha256=init_sha,
                full_bank_scope=True,
            )
            return repaired, cut_wave


def nonlinear_propagation_bracket(
    perturbation_norm: float,
    lower_lip: float,
    upper_lip: float,
) -> Tuple[float, float]:
    """Two-sided non-linear residual propagation bracket `loE <= |hot - cold| <= upE` (`V6-M17`)."""
    from ._guards import require_finite_float

    p = require_finite_float(perturbation_norm, "perturbation_norm", min_value=0.0)
    lo = require_finite_float(lower_lip, "lower_lip", min_value=0.0)
    hi = require_finite_float(upper_lip, "upper_lip", min_value=lo)
    lo_e = 0.0 if (lo == 0.0 or p == 0.0) else lo * p
    hi_e = 0.0 if (hi == 0.0 or p == 0.0) else hi * p
    return (lo_e, hi_e)


__all__ = [
    "CoFireBandAllocator",
    "StigmergicWaveSkill",
    "CascadeTrace",
    "SynchronousStigmergicCascade",
    "nonlinear_propagation_bracket",
]
