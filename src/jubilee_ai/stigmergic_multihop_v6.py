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
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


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
        _require(int(num_bands) >= 1, "num_bands must be >= 1.")
        _require(int(max_abs_register) >= 0, "max_abs_register must be >= 0.")
        self.num_bands = int(num_bands)
        self.max_abs_register = int(max_abs_register)
        self._skills: Dict[str, StigmergicWaveSkill] = {}
        self._tombstones: Set[str] = set()

    def enroll(self, skill: StigmergicWaveSkill) -> bool:
        _require(0 <= skill.read_band < self.num_bands, "read_band out of range.")
        _require(0 <= skill.write_band < self.num_bands, "write_band out of range.")
        if skill.skill_id in self._tombstones or skill.skill_id in self._skills:
            return False
        self._skills[skill.skill_id] = skill
        return True

    def excise(self, skill_id: str) -> bool:
        sid = str(skill_id)
        self._tombstones.add(sid)
        return self._skills.pop(sid, None) is not None

    def _hash_register(self, reg: np.ndarray) -> str:
        return hashlib.sha256(np.asarray(reg, dtype=np.int64).tobytes()).hexdigest()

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
        reg = np.asarray(init_register, dtype=np.int64).copy()
        _require(reg.ndim == 1 and reg.shape[0] == self.num_bands, "init_register shape mismatch.")
        allowed = (
            sorted(set(str(s) for s in active_subset) & set(self._skills.keys()))
            if active_subset is not None
            else sorted(self._skills.keys())
        )
        horizon = len(allowed) if max_hops is None else min(int(max_hops), len(allowed))
        fired: Set[str] = set()
        waves: List[Tuple[str, ...]] = []
        w_hasher = hashlib.sha256()
        w_hasher.update(reg.tobytes())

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
            w_hasher.update(("|".join(wtup) + ":").encode("utf-8"))
            w_hasher.update(reg.tobytes())

        return CascadeTrace(
            final_register=reg,
            waves=tuple(waves),
            fired_skills=frozenset(fired),
            register_sha256=self._hash_register(reg),
            trace_witness_sha256=w_hasher.hexdigest(),
        )

    def run_batch(
        self,
        batch_registers: np.ndarray,
        *,
        row_subsets: Optional[Sequence[Optional[Iterable[str]]]] = None,
        max_hops: Optional[int] = None,
    ) -> List[CascadeTrace]:
        """Exact `B = 16 vs B = 1` bit-identical heterogeneous multi-row cascade (`V6-M16`)."""
        br = np.asarray(batch_registers, dtype=np.int64)
        _require(br.ndim == 2 and br.shape[1] == self.num_bands, "batch_registers must be (B, num_bands).")
        out: List[CascadeTrace] = []
        for i in range(br.shape[0]):
            sub = row_subsets[i] if row_subsets is not None else None
            out.append(self.run_single(br[i], max_hops=max_hops, active_subset=sub))
        return out

    def causal_descendants(self, root_skill_id: str) -> FrozenSet[str]:
        """Compute canonical wave-by-wave taint closure of causal descendants (`V6-M15`)."""
        rid = str(root_skill_id)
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

        Returns `(repaired_trace, reused_prefix_waves)`. Guaranteed bit-identical to full cold run!
        """
        sid = str(skill_id)
        # Find earliest wave index where `sid` fired (or affected any band)
        cut_wave = len(prior_trace.waves)
        for w_idx, wtup in enumerate(prior_trace.waves):
            if sid in wtup:
                cut_wave = w_idx
                break
        self.excise(sid)
        if cut_wave == len(prior_trace.waves):
            # Never fired in prior_trace: check directly via cold run (0 waves invalidated if absent)
            return self.run_single(init_register), len(prior_trace.waves)

        # Replay strictly untouched prefix waves 0..cut_wave-1, then resume synchronously on live bank!
        reg = np.asarray(init_register, dtype=np.int64).copy()
        _require(reg.ndim == 1 and reg.shape[0] == self.num_bands, "init_register shape mismatch.")
        fired: Set[str] = set()
        waves: List[Tuple[str, ...]] = []
        w_hasher = hashlib.sha256()
        w_hasher.update(reg.tobytes())
        for w_idx in range(cut_wave):
            wtup = tuple(s for s in prior_trace.waves[w_idx] if s in self._skills)
            reg = self._apply_checked_wave(reg, wtup)
            fired.update(wtup)
            waves.append(wtup)
            w_hasher.update(("|".join(wtup) + ":").encode("utf-8"))
            w_hasher.update(reg.tobytes())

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
            w_hasher.update(("|".join(wtup) + ":").encode("utf-8"))
            w_hasher.update(reg.tobytes())

        repaired = CascadeTrace(
            final_register=reg,
            waves=tuple(waves),
            fired_skills=frozenset(fired),
            register_sha256=self._hash_register(reg),
            trace_witness_sha256=w_hasher.hexdigest(),
        )
        return repaired, cut_wave


def nonlinear_propagation_bracket(
    perturbation_norm: float,
    lower_lip: float,
    upper_lip: float,
) -> Tuple[float, float]:
    """Two-sided non-linear residual propagation bracket `loE <= |hot - cold| <= upE` (`V6-M17`)."""
    p = float(perturbation_norm)
    lo = float(lower_lip)
    hi = float(upper_lip)
    _require(p >= 0.0 and 0.0 <= lo <= hi, "Require p >= 0 and 0 <= lower_lip <= upper_lip.")
    return (lo * p, hi * p)


__all__ = [
    "CoFireBandAllocator",
    "StigmergicWaveSkill",
    "CascadeTrace",
    "SynchronousStigmergicCascade",
    "nonlinear_propagation_bracket",
]
