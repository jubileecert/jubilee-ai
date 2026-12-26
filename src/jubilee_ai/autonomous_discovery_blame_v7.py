"""Jubilee AI v7.0 — Pillar 3 (Walls 5 & 6): Anytime-Valid MDL x Ville Autonomous Skill
Birth (with Monotone Un-Birth Guard) & Authenticated ExecWitness Derivation DAG +
Hwang O(d log H) Counterfactual Fault Localization.

Formal contracts (Lean 4.36.0, ``-DwarningAsError=true``, zero ``sorry``):
  - ``lean/V7M25MDLVilleBridgeAnytime.lean`` .. ``lean/V7M36ConfounderBoundaryColdAudit.lean``
  - ``lean/JubileeV7Capstone.lean``

Design discipline:
  - 100% pure NumPy + stdlib, zero ``assert`` statements (``-O -B`` safe).
  - Zone-U ephemeral nursery guarantees 0 pollution of ``D_serve`` before a valid MDL x Ville
    crossing, enforces Kraft-priced concurrent candidate thresholds, blocks content-adaptive
    selective-excision birth manufacturing via the Monotone Un-Birth Guard, and supports
    exact ``Hot == Cold`` provenance-reversible un-birth.
  - Derivation DAG binds active fired skill sets directly to 37-byte ``ExecWitness`` frames,
    isolates up to ``d`` faults non-destructively via Hwang generalized binary splitting,
    and quarantines strictly the transitive descendant cone leaving all non-descendants
    bit-for-bit identical!
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import encode_typed_tlv
from .audit_ledger import sha256_bytes


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Wall 5 (V7-M25..M30): Anytime-Valid MDL x Ville Autonomous Nursery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NurseryEpisodeRecord:
    """Single stream episode contribution stored in exact integer log2-evidence ticks."""

    episode_id: str
    candidate_id: str
    mdl_gain_ticks: int  # integer-quantized (L_null - L_skill) * tick_scale


@dataclass(frozen=True)
class CandidateStatus:
    """Snapshot of a Zone-U candidate's exact integer evidence and birth status."""

    candidate_id: str
    spawn_index: int
    kraft_penalty_ticks: int
    effective_threshold_ticks: int
    net_evidence_ticks: int
    peak_evidence_ticks: int
    is_born: bool
    live_episode_count: int


class MDLVilleAutonomousNursery:
    """Commanderless ephemeral Zone-U nursery with MDL x Ville birth & Monotone Un-Birth Guard.

    Matches ``V7M25..V7M30``:
      - Base Ville threshold ``theta_ticks = ceil(log2(1 / alpha) * tick_scale)``.
      - Candidate ``k`` (1-indexed spawn rank) pays Kraft price ``ell_k = 2 * ceil(log2(k + 1))``
        so total summed false-birth probability across ANY countable number of concurrent/evicted
        candidates stays ``<= alpha`` (``sum_{k>=1} 2^{-ell_k} <= 1``).
      - **Monotone Un-Birth Guard (`V7-M29`):** Episode excision subtracts that episode's exact
        integer ``mdl_gain_ticks``; if a candidate was NOT previously born, excision can NEVER
        retroactively birth it (blocking selective deletion of negative-evidence episodes!),
        and if a candidate WAS born, dropping below ``effective_threshold_ticks`` cleanly
        triggers provenance-reversible **un-birth** (``Hot == Cold``, ``DelSHA == 0``)!
      - Blocked integer prefix-scan first-crossing refinement (``V7-M30``).
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        tick_scale: int = 1024,
        max_zone_u_candidates: int = 64,
    ) -> None:
        _require(0.0 < float(alpha) < 1.0, "alpha must lie in (0, 1).")
        _require(int(tick_scale) >= 1, "tick_scale must be >= 1.")
        _require(int(max_zone_u_candidates) >= 1, "max_zone_u_candidates must be >= 1.")
        self.alpha = float(alpha)
        self.tick_scale = int(tick_scale)
        self.max_zone_u_candidates = int(max_zone_u_candidates)
        self.base_theta_ticks = int(math.ceil(math.log2(1.0 / self.alpha) * float(self.tick_scale)))

        self._spawn_counter = 0
        self._spawn_index: Dict[str, int] = {}
        self._episodes_by_cand: Dict[str, Dict[str, int]] = {}
        self._episode_to_cand: Dict[str, str] = {}
        self._excised_episodes: Set[str] = set()
        self._net_ticks: Dict[str, int] = {}
        self._unexcised_net_ticks: Dict[str, int] = {}
        self._peak_ticks: Dict[str, int] = {}
        self._born: Dict[str, bool] = {}

    def _kraft_penalty_ticks(self, spawn_idx: int) -> int:
        # Elias/quadratic Kraft code: ell_k = 2 * ceil(log2(k + 1)) bits -> sum 2^{-ell_k} <= pi^2/6 - 1 < 1
        bits = 2.0 * math.ceil(math.log2(float(spawn_idx + 1)))
        return int(math.ceil(bits * float(self.tick_scale)))

    def effective_threshold_ticks(self, candidate_id: str) -> int:
        idx = self._spawn_index[candidate_id]
        return self.base_theta_ticks + self._kraft_penalty_ticks(idx)

    def ingest_episode(self, episode_id: str, candidate_id: str, mdl_gain_bits: float) -> CandidateStatus:
        """Ingest one stream episode into Zone-U (returns updated status; births iff >= threshold)."""
        _require(math.isfinite(float(mdl_gain_bits)), "mdl_gain_bits must be finite.")
        if episode_id in self._excised_episodes or episode_id in self._episode_to_cand:
            if candidate_id in self._net_ticks:
                return self.status(candidate_id)
            raise ValueError(f"Episode {episode_id!r} already processed or tombstoned.")

        # Compute & validate ticks BEFORE any eviction or state mutation (`W5-02-S04-F11`)!
        ticks = int(math.trunc(float(mdl_gain_bits) * float(self.tick_scale)))

        if candidate_id not in self._net_ticks:
            # Track active membership independently of historic spawn indices:
            # evict lowest-evidence unborn candidate at capacity, and assign a fresh Kraft charge
            # (never recycling prior spawn indices even when a previously evicted candidate returns).
            unborn = [cid for cid, b in self._born.items() if not b]
            if len(unborn) >= self.max_zone_u_candidates:
                victim = min(unborn, key=lambda c: (self._net_ticks[c], c))
                self._evict_unborn(victim)
            self._spawn_counter += 1
            self._spawn_index[candidate_id] = self._spawn_counter
            self._episodes_by_cand[candidate_id] = {}
            self._net_ticks[candidate_id] = 0
            self._unexcised_net_ticks[candidate_id] = 0
            self._peak_ticks[candidate_id] = 0
            self._born[candidate_id] = False

        self._episodes_by_cand[candidate_id][episode_id] = ticks
        self._episode_to_cand[episode_id] = candidate_id
        self._net_ticks[candidate_id] += ticks
        self._unexcised_net_ticks[candidate_id] += ticks
        if self._net_ticks[candidate_id] > self._peak_ticks[candidate_id]:
            self._peak_ticks[candidate_id] = self._net_ticks[candidate_id]

        thresh = self.effective_threshold_ticks(candidate_id)
        # V7-M29 Ville Guard (`W5-02-S04-F03`): require BOTH un-excised cumulative evidence AND live evidence >= thresh
        # so online selective deletion of negative episodes can NEVER inflate birth probability above alpha!
        if (
            not self._born[candidate_id]
            and ticks > 0
            and self._net_ticks[candidate_id] >= thresh
            and self._unexcised_net_ticks[candidate_id] >= thresh
        ):
            self._born[candidate_id] = True
        return self.status(candidate_id)

    def _evict_unborn(self, candidate_id: str) -> None:
        eps = self._episodes_by_cand.pop(candidate_id, {})
        for eid in eps:
            self._episode_to_cand.pop(eid, None)
        self._net_ticks.pop(candidate_id, None)
        self._unexcised_net_ticks.pop(candidate_id, None)
        self._peak_ticks.pop(candidate_id, None)
        self._born.pop(candidate_id, None)
        # Spawn index retained monotonically so Kraft spend is never recycled (`V7-M26`)!

    def excise_episode(self, episode_id: str) -> Optional[CandidateStatus]:
        """Exact provenance-reversible excision with Monotone Un-Birth Guard (`V7-M29`).

        Recomputes the surviving-prefix peak evidence identically to cold replay: never
        manufactures a new birth from an unborn candidate (even if deleting a negative-evidence
        episode pushes surviving peak above threshold!), never credits back excised negative
        episodes toward future births (`W5-02-S04-F03`), and deterministically un-births a born
        skill iff its surviving-prefix peak drops below `effective_threshold_ticks`.
        """
        self._excised_episodes.add(episode_id)
        cid = self._episode_to_cand.pop(episode_id, None)
        if cid is None:
            return None
        removed_ticks = self._episodes_by_cand[cid].pop(episode_id)
        if removed_ticks > 0:
            self._unexcised_net_ticks[cid] -= removed_ticks
        running = 0
        peak = 0
        for ep_ticks in self._episodes_by_cand[cid].values():
            running += ep_ticks
            if running > peak:
                peak = running
        self._net_ticks[cid] = running
        self._peak_ticks[cid] = peak
        thresh = self.effective_threshold_ticks(cid)
        # Monotone Un-Birth Guard using surviving-prefix crossing rule (`was_born and peak >= thresh`)!
        self._born[cid] = bool(self._born[cid] and (peak >= thresh))
        return self.status(cid)

    def status(self, candidate_id: str) -> CandidateStatus:
        _require(candidate_id in self._net_ticks, f"Unknown active candidate {candidate_id!r}.")
        s_idx = self._spawn_index[candidate_id]
        pen = self._kraft_penalty_ticks(s_idx)
        return CandidateStatus(
            candidate_id=candidate_id,
            spawn_index=s_idx,
            kraft_penalty_ticks=pen,
            effective_threshold_ticks=self.base_theta_ticks + pen,
            net_evidence_ticks=self._net_ticks[candidate_id],
            peak_evidence_ticks=self._peak_ticks[candidate_id],
            is_born=self._born[candidate_id],
            live_episode_count=len(self._episodes_by_cand[candidate_id]),
        )

    @property
    def born_skills(self) -> Tuple[str, ...]:
        return tuple(sorted(cid for cid, b in self._born.items() if b))

    def serve_digest(self) -> str:
        """Canonical ``D_serve`` digest depending ONLY on currently born skills & live evidence."""
        payload = tuple(
            (cid, int(self._net_ticks[cid]), int(self.effective_threshold_ticks(cid)))
            for cid in self.born_skills
        )
        return sha256_bytes(encode_typed_tlv(("JUBILEE_V7_NURSERY_SERVE_V2", payload)))

    @staticmethod
    def blocked_prefix_scan_first_crossing(gains_ticks: Sequence[int], threshold_ticks: int, block_size: int = 8) -> int:
        """Blocked integer prefix-scan first-crossing index refining serial replay (`V7-M30`).

        Returns 0-based first index ``i`` where ``sum(gains_ticks[:i+1]) >= threshold_ticks``,
        or ``-1`` if never crossed. Uses exact Python integers to eliminate int64 wraparound
        while matching sequential integer accumulation identically.
        """
        _require(int(block_size) >= 1, "block_size must be >= 1.")
        vals = [int(x) for x in gains_ticks]
        n = len(vals)
        if n == 0:
            return -1
        bs = int(block_size)
        n_blocks = (n + bs - 1) // bs
        block_sums: List[int] = [0] * n_blocks
        block_max_pref: List[int] = [0] * n_blocks
        for b in range(n_blocks):
            start = b * bs
            end = min(start + bs, n)
            acc = 0
            best = vals[start]
            for idx in range(start, end):
                acc += vals[idx]
                if acc > best:
                    best = acc
            block_sums[b] = acc
            block_max_pref[b] = best

        running = 0
        thr = int(threshold_ticks)
        for b in range(n_blocks):
            if running + block_max_pref[b] >= thr:
                acc = running
                start = b * bs
                end = min(start + bs, n)
                for idx in range(start, end):
                    acc += vals[idx]
                    if acc >= thr:
                        return idx
            running += block_sums[b]
        return -1


# ---------------------------------------------------------------------------
# Wall 6 (V7-M31..M36): Authenticated ExecWitness Derivation DAG & Hwang Blame
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DerivedSkillNode:
    """Epoch-ordered acyclic derivation node bound to a 37-byte ExecWitness chain digest."""

    skill_id: str
    epoch: int
    deps: Tuple[str, ...]
    witness_frame_sha256: str
    payload_sha256: str


@dataclass(frozen=True)
class BlameLocalizationReport:
    """Result of non-destructive Hwang counterfactual blame localization & surgical quarantine."""

    localized_roots: Tuple[str, ...]
    rollouts_used: int
    quarantined_descendants: Tuple[str, ...]
    untouched_non_descendants: Tuple[str, ...]
    d_serve_unmutated_during_diagnosis: bool


class WitnessDerivationDAG:
    """Authenticated monotonic-epoch derivation DAG bound to ExecWitness frames (``V7-M31..M36``).

    Enforces:
      - Strict monotonic epoch acyclicity (every ``dep`` MUST exist with ``dep.epoch < node.epoch``).
      - Cryptographic binding of canonical sorted ``deps`` into ``witness_frame_sha256``.
      - Non-destructive Hwang generalized binary splitting counterfactual fault localization
        (``<= ceil(log2 (H choose d)) + d - 1`` virtual rollouts; exact 15-test capacity for
        2-of-200) leaving ``D_serve`` 100% unmutated during diagnosis!
      - Minimal surgical transitive descendant cone quarantine leaving EVERY non-descendant
        bit-for-bit identical (``Hot == Cold``), plus Cold Re-Derivation Audit catching
        unlogged confounders iff ``DelSHA != 0``!
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, DerivedSkillNode] = {}
        self._children: Dict[str, Set[str]] = {}
        self._tombstones: Set[str] = set()
        self._epoch = 0

    @staticmethod
    def bind_witness_digest(skill_id: str, epoch: int, deps: Sequence[str], payload_sha256: str) -> str:
        """Compute canonical ExecWitness FIRE-frame commitment binding ``deps`` to ``skill_id`` (`W5-02-S04-F06`)."""
        canon_deps = tuple(sorted(set(deps)))
        return sha256_bytes(
            encode_typed_tlv(
                (
                    "JUBILEE_V7_EXEC_WITNESS_FIRE_V2",
                    str(skill_id),
                    int(epoch),
                    canon_deps,
                    str(payload_sha256),
                )
            )
        )

    def enroll_derived(
        self,
        skill_id: str,
        *,
        deps: Sequence[str] = (),
        payload_bytes: bytes,
        witness_frame_sha256: Optional[str] = None,
    ) -> DerivedSkillNode:
        """Enroll a new skill node with strict monotonic epoch acyclicity and witness binding."""
        _require(skill_id not in self._tombstones, f"Sticky C* blocks resurrecting {skill_id!r}.")
        _require(skill_id not in self._nodes, f"Skill {skill_id!r} already enrolled.")
        self._epoch += 1
        cur_ep = self._epoch
        canon_deps = tuple(sorted(set(deps)))
        for dep in canon_deps:
            _require(dep in self._nodes, f"Missing dependency {dep!r} for {skill_id!r}.")
            _require(
                self._nodes[dep].epoch < cur_ep,
                f"Epoch acyclicity violated: dep {dep!r} epoch >= {cur_ep}.",
            )
        p_sha = sha256_bytes(payload_bytes)
        expected_w = self.bind_witness_digest(skill_id, cur_ep, canon_deps, p_sha)
        if witness_frame_sha256 is not None:
            _require(
                witness_frame_sha256 == expected_w,
                f"ExecWitness FIRE-frame commitment mismatch for {skill_id!r}.",
            )
        node = DerivedSkillNode(
            skill_id=skill_id,
            epoch=cur_ep,
            deps=canon_deps,
            witness_frame_sha256=expected_w,
            payload_sha256=p_sha,
        )
        self._nodes[skill_id] = node
        self._children.setdefault(skill_id, set())
        for dep in canon_deps:
            self._children.setdefault(dep, set()).add(skill_id)
        return node

    def transitive_descendant_cone(self, roots: Sequence[str]) -> Tuple[str, ...]:
        """Exact multi-root transitive descendant cone ``Cone(R)`` (`V7M35SurgicalConeAncestryReplay`)."""
        visited: Set[str] = set()
        stack: List[str] = [r for r in roots if r in self._nodes]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for ch in sorted(self._children.get(cur, ())):
                if ch not in visited and ch in self._nodes:
                    stack.append(ch)
        return tuple(sorted(visited))

    def live_digest(self) -> str:
        payload = tuple(
            (
                sid,
                int(self._nodes[sid].epoch),
                self._nodes[sid].deps,
                self._nodes[sid].witness_frame_sha256,
                self._nodes[sid].payload_sha256,
            )
            for sid in sorted(self._nodes.keys())
        )
        return sha256_bytes(encode_typed_tlv(("JUBILEE_V7_WITNESS_DAG_V2", payload)))

    def surgical_quarantine(self, roots: Sequence[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """Atomically excise ``Cone(roots)``, returning ``(quarantined, untouched_non_descendants)``."""
        cone = self.transitive_descendant_cone(roots)
        cone_set = set(cone)
        untouched = tuple(sorted(sid for sid in self._nodes.keys() if sid not in cone_set))
        for sid in cone:
            self._tombstones.add(sid)
            node = self._nodes.pop(sid, None)
            self._children.pop(sid, None)
            if node is not None:
                for dep in node.deps:
                    ch = self._children.get(dep)
                    if ch is not None:
                        ch.discard(sid)
        return cone, untouched

    def localize_faults_hwang(
        self,
        candidates: Sequence[str],
        virtual_oracle_fails_with_subset: Callable[[Tuple[str, ...]], bool],
        *,
        max_faults: int = 4,
        exact_fault_count: bool = False,
    ) -> Tuple[Tuple[str, ...], int, bool]:
        """Non-destructive Hwang generalized binary splitting fault localizer (`V7-M32/M33`).

        ``virtual_oracle_fails_with_subset(active_subset)`` evaluates the read-only counterfactual
        test with ONLY ``active_subset`` retained (other candidates virtually excised via
        ``Hot == Cold``), returning ``True`` iff a fault is STILL triggered by ``active_subset``.

        Information models:
          - ``exact_fault_count=True`` (known exact ``d = max_faults`` faults in ``candidates``):
            omits absence checks and infers forced remaining leaves, guaranteeing
            ``<= ceil(log2 H)`` rollouts for ``d = 1`` and ``<= ceil(log2 (H choose d)) + d - 1``
            for ``d >= 2``.
          - ``exact_fault_count=False`` (default upper-bound model, ``0 <= |faults| <= max_faults``):
            omits redundant whole-pool presence checks while still verifying singleton remainders
            so fewer-than-``max_faults`` (including 0-fault) sets are recovered exactly; worst-case
            rollouts are bounded by ``<= ceil(log2 (H choose d)) + d`` (charging every absence test).
        """
        _require(int(max_faults) >= 0, "max_faults must be >= 0.")
        before_digest = self.live_digest()
        pool = list(sorted(set(candidates)))
        d_rem = int(max_faults)
        if exact_fault_count:
            _require(d_rem <= len(pool), "exact_fault_count requires max_faults <= len(candidates).")
        found: List[str] = []
        rollouts = 0

        def _query(sub: Sequence[str]) -> bool:
            nonlocal rollouts
            rollouts += 1
            return bool(virtual_oracle_fails_with_subset(tuple(sub)))

        if not pool or d_rem == 0:
            return (), rollouts, (self.live_digest() == before_digest)

        while pool and d_rem > 0:
            n = len(pool)
            if exact_fault_count and n == d_rem:
                # All remaining candidates are forced to be faults without extra oracle calls.
                found.extend(pool)
                break
            if n == 1:
                if _query(pool):
                    found.append(pool.pop(0))
                break
            # Hwang step size: if n <= 2*d_rem - 2, test 1 element at a time; else alpha = floor(log2((n-d)/d))
            if n <= 2 * d_rem - 2:
                cand = pool.pop(0)
                if _query([cand]):
                    found.append(cand)
                    d_rem -= 1
                continue

            ratio = max(1.0, float(n - d_rem) / float(d_rem))
            alpha = int(math.floor(math.log2(ratio)))
            chunk_sz = min(n, 1 << alpha)
            chunk = pool[:chunk_sz]
            if not _query(chunk):
                # Entire chunk is clean! Drop all chunk_sz candidates in 1 rollout!
                pool = pool[chunk_sz:]
            else:
                # Binary search inside `chunk` in exact `alpha` rollouts to isolate 1 culprit!
                lo, hi = 0, len(chunk)
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if _query(chunk[lo:mid]):
                        hi = mid
                    else:
                        lo = mid
                culprit = chunk[lo]
                found.append(culprit)
                d_rem -= 1
                # Discard clean prefix chunk[:lo] and culprit; keep chunk[lo+1:] + pool[chunk_sz:]
                pool = chunk[lo + 1 :] + pool[chunk_sz:]

        after_digest = self.live_digest()
        return tuple(sorted(found)), rollouts, (before_digest == after_digest)

    def cold_rederivation_audit(
        self,
        recompute_payload_fn: Callable[[str, Tuple[str, ...]], bytes],
    ) -> Tuple[str, ...]:
        """Cold re-derivation audit catching unlogged confounders iff ``DelSHA != 0`` (`V7-M36`)."""
        stale: List[str] = []
        for sid in sorted(self._nodes.keys(), key=lambda s: (self._nodes[s].epoch, s)):
            node = self._nodes[sid]
            fresh_sha = sha256_bytes(recompute_payload_fn(sid, node.deps))
            if fresh_sha != node.payload_sha256:
                stale.append(sid)
        return tuple(sorted(stale))


__all__ = [
    "NurseryEpisodeRecord",
    "CandidateStatus",
    "MDLVilleAutonomousNursery",
    "DerivedSkillNode",
    "BlameLocalizationReport",
    "WitnessDerivationDAG",
]
