"""Compositional Multi-Hop Kleisli Engine: Ancestor-Tracked Selective Suffix Replay + Query-Local Cycle Guard.

Formal Lean 4.36.0 Lineage (`lean/OursGDeepGenerativeVerified.lean`, `lean/Track3NonOrthogonalComposition.lean`):
  - `hopStep_perm`: canonical `(score, -id)` order-independent single-hop routing
  - `hopStep_hotExcise_of_none`, `hopStep_hotExcise_of_ne`: Independence of Irrelevant Alternatives (IIA)
  - `kleisli_cycle_guard_terminates_no_repeat`: query-local `visited` set guarantees termination
    within `<= fuel` hops, no repeated expanded states, and clean 2-cycle termination witness
  - `kleisli_perm_invariant`, `kleisli_hot_excise_eq_cold`: 100% enrollment-order invariance & Hot == Cold
  - `kleisli_zero_blast_absent_ancestor`: 0-hop replay when excised skill is absent from `ancestors`
  - `kleisli_prefix_reuse_exact`: exact prefix reuse up to first affected hop `k` (`d not in Anc(k)`),
    followed by selective suffix replay from `(cachedVisitedAt(k), cachedStateAt(k), fuel - k)`
    matching cold replay from hop 0 identically (0 stale leaks!).
"""

from __future__ import annotations

import copy
import math
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Generic, Hashable, Iterable, List, Optional, Sequence, Tuple, TypeVar, Union

from .audit_ledger import CStarTwoPhaseSemilattice, canonical_json_bytes, sha256_bytes

S = TypeVar("S", bound=Hashable)

_ATOMIC_IMMUTABLE_TYPES = (int, float, str, bytes, bool, type(None))


def _is_deeply_immutable(val: Any) -> bool:
    if type(val) in _ATOMIC_IMMUTABLE_TYPES:
        return True
    if type(val) is tuple or type(val) is frozenset or type(val) is TypedVisitedSet:
        return all(_is_deeply_immutable(x) for x in val)
    return False


def _snapshot_state(val: S) -> S:
    """Return an isolated copy of mutable hashable workspace states; O(1) pass-through for built-in immutables."""
    if _is_deeply_immutable(val):
        return val
    return copy.deepcopy(val)


def _type_tag(val: Any) -> Any:
    """Type-tagged hashable cache/visited key preventing Python cross-type collisions (`1 == True == 1.0`),
    preserving EXACT IEEE-754 float bits including `-0.0 != +0.0` AND distinct NaN payloads (`W05-A33-R2-F04`).
    """
    t = type(val)
    if t is float:
        return (float, struct.pack("<d", val))
    if t is tuple:
        return (tuple, tuple(_type_tag(x) for x in val))
    if t is frozenset:
        # Preserve exact element type+bit identity (never collapse `1` and `1.0` or distinct NaNs!)
        return (frozenset, frozenset(_type_tag(x) for x in val))
    return (t, val)


def _canonical_state_token(val: Any) -> Any:
    t = type(val)
    if t is float:
        return ["builtins.float", struct.pack("<d", val).hex()]
    if t is tuple:
        return ["builtins.tuple", [_canonical_state_token(x) for x in val]]
    if t is frozenset:
        items = [_canonical_state_token(x) for x in val]
        items.sort(key=lambda it: canonical_json_bytes(it))
        return ["builtins.frozenset", items]
    return [f"{t.__module__}.{t.__qualname__}", repr(val)]


@dataclass(frozen=True)
class HopSkill(Generic[S]):
    """Deterministic sequential-hop skill operating on hashable workspace state `S`."""

    skill_id: str
    numeric_id: int
    gate: Callable[[S], bool]
    score: Callable[[S], Union[int, float]]
    step: Callable[[S], S]
    role_key: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.numeric_id, bool) or not isinstance(self.numeric_id, int):
            raise TypeError(
                f"HopSkill.numeric_id must be a strict int (got {type(self.numeric_id).__name__}: {self.numeric_id!r})."
            )


class TypedVisitedSet(Generic[S]):
    """Immutable, hashable visited-state set keyed strictly by `_type_tag(x)` (`W5-02-S08-F09`).

    Preserves distinct Python types and IEEE-754 bit patterns (`1` vs `True` vs `1.0`,
    `-0.0` vs `+0.0`, distinct NaN payloads) that raw Python `frozenset` collapses.
    """

    __slots__ = ("_by_tag", "_items")

    def __init__(self, items: Iterable[S] = ()) -> None:
        by_tag: Dict[Any, S] = {}
        ordered: List[S] = []
        for item in items:
            tag = _type_tag(item)
            if tag not in by_tag:
                by_tag[tag] = item
                ordered.append(item)
        object.__setattr__(self, "_by_tag", by_tag)
        object.__setattr__(self, "_items", tuple(ordered))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("TypedVisitedSet is immutable")

    def __contains__(self, item: object) -> bool:
        try:
            return _type_tag(item) in self._by_tag
        except TypeError:
            return False

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, TypedVisitedSet):
            return self._by_tag.keys() == other._by_tag.keys()
        return NotImplemented

    def __hash__(self) -> int:
        return hash(frozenset(self._by_tag.keys()))

    def __repr__(self) -> str:
        return f"TypedVisitedSet({self._items!r})"

    def __getstate__(self) -> Tuple[S, ...]:
        return self._items

    def __setstate__(self, state: Tuple[S, ...]) -> None:
        by_tag: Dict[Any, S] = {}
        ordered: List[S] = []
        for item in state:
            tag = _type_tag(item)
            if tag not in by_tag:
                by_tag[tag] = item
                ordered.append(item)
        object.__setattr__(self, "_by_tag", by_tag)
        object.__setattr__(self, "_items", tuple(ordered))

    def __deepcopy__(self, memo: Dict[int, Any]) -> "TypedVisitedSet[S]":
        return TypedVisitedSet(copy.deepcopy(x, memo) for x in self._items)


@dataclass(frozen=True)
class ChainTrace(Generic[S]):
    """Complete auditable trace of a cycle-guarded multi-hop Kleisli chain execution."""

    initial_state: S
    fuel: int
    hops: Tuple[Tuple[str, int, S], ...]      # ((skill_id, numeric_id, next_state), ...)
    expanded: Tuple[S, ...]                    # states expanded at each hop (length == len(hops))
    ancestors: FrozenSet[str]                  # exact set of skill_ids used in `hops`
    final_state: S
    final_visited: TypedVisitedSet[S]
    stopped_reason: str                        # "BASE" | "CYCLE_GUARD" | "FUEL_EXHAUSTED"

    def __post_init__(self) -> None:
        if not isinstance(self.final_visited, TypedVisitedSet):
            object.__setattr__(self, "final_visited", TypedVisitedSet(self.final_visited))

    def prefix_ancestors(self, k: int) -> FrozenSet[str]:
        return frozenset(h[0] for h in self.hops[:k])

    def cached_state_at(self, k: int) -> S:
        if k <= 0:
            return _snapshot_state(self.initial_state)
        return _snapshot_state(self.hops[k - 1][2])

    def cached_visited_at(self, k: int) -> TypedVisitedSet[S]:
        return TypedVisitedSet(_snapshot_state(x) for x in self.expanded[:k])

    def cached_visited_sequence_at(self, k: int) -> Tuple[S, ...]:
        """Typed sequence preserving distinct Python types (`1` vs `True`, `-0.0` vs `+0.0`, `VF-0275`)."""
        return tuple(_snapshot_state(x) for x in self.expanded[:k])

    def canonical_payload(self) -> Dict[str, Any]:
        return {
            "initial_state": _canonical_state_token(self.initial_state),
            "fuel": self.fuel,
            "hops": [[h[0], h[1], _canonical_state_token(h[2])] for h in self.hops],
            "expanded": [_canonical_state_token(x) for x in self.expanded],
            "ancestors": sorted(self.ancestors),
            "final_state": _canonical_state_token(self.final_state),
            "final_visited": sorted(
                (_canonical_state_token(x) for x in self.final_visited),
                key=lambda it: canonical_json_bytes(it),
            ),
            "stopped_reason": self.stopped_reason,
        }

    def trace_sha256(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.canonical_payload()))


class KleisliMultiHopEngine(Generic[S]):
    """Sequential Multi-Hop Kleisli Engine with Canonical `(score, -numeric_id)` Routing,
    Query-Local Cycle Guard, C* Sticky Tombstones, and Ancestor-Tracked Selective Suffix Replay.
    """

    def __init__(
        self,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        *,
        max_trace_cache_size: int = 1024,
    ) -> None:
        if isinstance(max_trace_cache_size, bool) or not isinstance(max_trace_cache_size, int) or max_trace_cache_size < 1:
            raise ValueError(f"max_trace_cache_size must be a positive int, got {max_trace_cache_size!r}.")
        self.cstar = cstar if cstar is not None else CStarTwoPhaseSemilattice()
        self.active_skills: Dict[str, HopSkill[S]] = {}
        self.max_trace_cache_size: int = int(max_trace_cache_size)
        self.trace_cache: "OrderedDict[Tuple[Any, int], ChainTrace[S]]" = OrderedDict()
        self._lock = threading.RLock()
        self._epoch: int = 0
        self._seen_cstar_rev: int = self.cstar.revision
        self._seen_dead_skills: FrozenSet[str] = frozenset(
            self.cstar.tombstoned_skills | self.cstar.sticky_refused_skills | self.cstar.refused_history | self.cstar.graduated_skills
        )

    def _put_trace_cache_locked(self, key: Tuple[Any, int], trace: ChainTrace[S]) -> None:
        if not isinstance(self.trace_cache, OrderedDict):
            self.trace_cache = OrderedDict(self.trace_cache)
        if key in self.trace_cache:
            self.trace_cache.move_to_end(key)
        self.trace_cache[key] = trace
        limit = getattr(self, "max_trace_cache_size", 1024)
        while len(self.trace_cache) > limit:
            self.trace_cache.popitem(last=False)

    def _sync_cstar_tombstones(self) -> Tuple[int, FrozenSet[str], Dict[str, str]]:
        """Synchronize atomically against external excisions, role tombstones, and graduations on shared C*."""
        with self._lock:
            rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
            with self.cstar._lock:
                dead = frozenset(
                    self.cstar.tombstoned_skills
                    | self.cstar.sticky_refused_skills
                    | self.cstar.refused_history
                    | self.cstar.graduated_skills
                )
                tomb_roles = frozenset(self.cstar.tombstoned_roles)
            stale_active = [
                sid
                for sid, sk in self.active_skills.items()
                if sid in dead
                or sid not in live_ids
                or (sk.role_key is not None and sk.role_key in tomb_roles)
                or (f"skill_role:{sid}" in tomb_roles and sk.role_key is None)
            ]
            newly_dead = (dead - self._seen_dead_skills) | frozenset(stale_active)
            if not stale_active and not newly_dead:
                self._seen_cstar_rev = rev
                return rev, live_ids, live_roles
            self._seen_dead_skills = dead
            self._seen_cstar_rev = rev
            self._epoch += 1
            for sid in stale_active:
                self.active_skills.pop(sid, None)
            if self.trace_cache:
                self._reconcile_cache_for_excised(frozenset(dead) | frozenset(stale_active))
            return rev, live_ids, live_roles

    def enroll(self, skill: HopSkill[S], *, check_cstar: bool = True) -> bool:
        """Enroll a hop skill with unique strict-int `numeric_id` (enforcing Lean Part V `Nodup`)."""
        if type(check_cstar) is not bool:
            raise ValueError("check_cstar must be bool.")
        if isinstance(skill.numeric_id, bool) or not isinstance(skill.numeric_id, int):
            raise TypeError(
                f"HopSkill.numeric_id must be a strict int (got {type(skill.numeric_id).__name__}: {skill.numeric_id!r})."
            )
        with self._lock:
            self._sync_cstar_tombstones()
            if skill.skill_id in self.active_skills:
                return False
            if any(
                int(s.numeric_id) == int(skill.numeric_id) and s.skill_id != skill.skill_id
                for s in self.active_skills.values()
            ):
                raise ValueError(f"Duplicate numeric_id {skill.numeric_id} violates canonical tie-break uniqueness.")
            rk = skill.role_key if skill.role_key is not None else f"skill_role:{skill.skill_id}"
            # Enforce local role uniqueness across active skills (`W05-A33-R2-F03`)
            if any(
                (s.role_key if s.role_key is not None else f"skill_role:{s.skill_id}") == rk
                for s in self.active_skills.values()
            ):
                return False
            if check_cstar:
                admitted, _ = self.cstar.enroll(skill.skill_id, role_key=skill.role_key)
                if not admitted:
                    return False
            else:
                # Mirror admission requires a LIVE parent enrollment in C* with matching role (`W05-A33-R2-F03`)!
                _rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
                if skill.skill_id not in live_ids:
                    return False
                parent_role = live_roles.get(skill.skill_id)
                if skill.role_key is not None and parent_role != rk:
                    return False
                if parent_role is not None and self.cstar.is_role_tombstoned(parent_role):
                    return False
                if skill.role_key is None and parent_role is not None and parent_role != rk:
                    skill = HopSkill(
                        skill_id=skill.skill_id,
                        numeric_id=skill.numeric_id,
                        gate=skill.gate,
                        score=skill.score,
                        step=skill.step,
                        role_key=parent_role,
                    )
            self.active_skills[skill.skill_id] = skill
            self._epoch += 1
            self.trace_cache.clear()
            return True

    def hop_step(
        self,
        state: S,
        *,
        _skills_override: Optional[Sequence[HopSkill[S]]] = None,
    ) -> Optional[HopSkill[S]]:
        """Canonical `(score(state), -numeric_id, skill_id)` winner selection (100% order-independent!)."""
        if _skills_override is None:
            self._sync_cstar_tombstones()
            with self._lock:
                skills_list = list(self.active_skills.values())
            skip_live_filter = False
        else:
            # Pinned single-generation skills tuple: NEVER re-read mutating C* mid-walk (`W05-A33-R2-F02`)!
            skills_list = list(_skills_override)
            skip_live_filter = True
        if not skip_live_filter:
            _, live_ids, _ = self.cstar.snapshot_live_roles()
        else:
            live_ids = None
        best: Optional[HopSkill[S]] = None
        best_key: Optional[Tuple[Union[int, float], int, str]] = None
        for sk in skills_list:
            if live_ids is not None and sk.skill_id not in live_ids:
                continue
            probe_state = _snapshot_state(state)
            if not sk.gate(probe_state):
                continue
            raw_score = sk.score(_snapshot_state(state))
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                raise TypeError(
                    f"Skill {sk.skill_id!r} score must return int or float, got {type(raw_score).__name__}."
                )
            if isinstance(raw_score, float) and not math.isfinite(raw_score):
                raise ValueError(f"Skill {sk.skill_id!r} returned non-finite score {raw_score!r}.")
            score_val: Union[int, float] = raw_score if isinstance(raw_score, int) else float(raw_score)
            key = (score_val, -int(sk.numeric_id), str(sk.skill_id))
            if best_key is None or key > best_key:
                best_key = key
                best = sk
        return best

    def _run_from(
        self,
        state: S,
        visited: Sequence[S] | FrozenSet[S] | TypedVisitedSet[S],
        fuel: int,
        *,
        _skills_override: Optional[Sequence[HopSkill[S]]] = None,
    ) -> Tuple[List[Tuple[str, int, S]], List[S], S, TypedVisitedSet[S], str]:
        if isinstance(fuel, bool) or not isinstance(fuel, int) or int(fuel) < 0:
            raise ValueError(f"fuel must be a non-negative int, got {fuel!r}.")
        hops: List[Tuple[str, int, S]] = []
        expanded: List[S] = []
        cur_state = _snapshot_state(state)
        cur_visited_list = [_snapshot_state(v) for v in visited]
        cur_visited_keys = {_type_tag(v) for v in cur_visited_list}
        rem_fuel = int(fuel)

        while rem_fuel > 0:
            cur_key = _type_tag(cur_state)
            if cur_key in cur_visited_keys:
                return hops, expanded, _snapshot_state(cur_state), TypedVisitedSet(cur_visited_list), "CYCLE_GUARD"
            cur_snap = _snapshot_state(cur_state)
            cur_visited_list.append(cur_snap)
            cur_visited_keys.add(cur_key)
            winner = self.hop_step(cur_snap, _skills_override=_skills_override)
            if winner is None:
                return hops, expanded, cur_snap, TypedVisitedSet(cur_visited_list), "BASE"
            next_state = _snapshot_state(winner.step(_snapshot_state(cur_snap)))
            hops.append((winner.skill_id, winner.numeric_id, next_state))
            expanded.append(cur_snap)
            cur_state = next_state
            rem_fuel -= 1

        return hops, expanded, _snapshot_state(cur_state), TypedVisitedSet(cur_visited_list), "FUEL_EXHAUSTED"

    def run_chain(
        self,
        initial_state: S,
        *,
        fuel: int = 16,
        use_cache: bool = True,
    ) -> ChainTrace[S]:
        """Execute cycle-guarded multi-hop Kleisli chain atomically on ONE pinned generation (`W05-A33-R2-F02`)."""
        if isinstance(fuel, bool) or not isinstance(fuel, int) or int(fuel) < 0:
            raise ValueError(f"fuel must be a non-negative int, got {fuel!r}.")
        fuel_int = int(fuel)
        init_snap = _snapshot_state(initial_state)
        cache_key = (_type_tag(init_snap), fuel_int)
        for _attempt in range(16):
            with self._lock:
                start_cstar_rev, live_ids, _ = self._sync_cstar_tombstones()
                if use_cache and cache_key in self.trace_cache:
                    cached = self.trace_cache[cache_key]
                    if cached.ancestors.issubset(live_ids):
                        if not isinstance(self.trace_cache, OrderedDict):
                            self.trace_cache = OrderedDict(self.trace_cache)
                        self.trace_cache.move_to_end(cache_key)
                        return _snapshot_state(cached)
                    self.trace_cache.pop(cache_key, None)
                start_epoch = self._epoch
                skills_snap = tuple(
                    self.active_skills[sid] for sid in sorted(self.active_skills) if sid in live_ids
                )

            hops, expanded, final_state, final_visited, reason = self._run_from(
                state=init_snap,
                visited=(),
                fuel=fuel_int,
                _skills_override=skills_snap,
            )
            trace = ChainTrace(
                initial_state=init_snap,
                fuel=fuel_int,
                hops=tuple(hops),
                expanded=tuple(expanded),
                ancestors=frozenset(h[0] for h in hops),
                final_state=final_state,
                final_visited=final_visited,
                stopped_reason=reason,
            )
            with self._lock:
                end_cstar_rev, live_post, _ = self._sync_cstar_tombstones()
                same_gen = (
                    self._epoch == start_epoch
                    and end_cstar_rev == start_cstar_rev
                    and trace.ancestors.issubset(live_post)
                )
                if same_gen:
                    if use_cache:
                        self._put_trace_cache_locked(cache_key, trace)
                    return _snapshot_state(trace)
                # Generation shifted concurrently while walking — retry cleanly on the new generation!
        # Fail closed after 16 concurrent generation shifts rather than returning a stale excised trace!
        raise RuntimeError(
            "KLEISLI_CONCURRENT_EXCISION_ABSTAIN: generation shifted across 16 retries; refusing stale trace."
        )

    def _reconcile_cache_for_excised(self, excised_ids: FrozenSet[str]) -> Dict[str, int]:
        traces_untouched = 0
        traces_suffix_replayed = 0
        hops_reused = 0
        hops_recomputed = 0

        # DETACH all affected entries BEFORE invoking ANY suffix replay callback (`VF-0022`)!
        # Even if a callback raises mid-replay, NO trace referencing an excised skill remains in `trace_cache`!
        with self._lock:
            unaffected: "OrderedDict[Tuple[Any, int], ChainTrace[S]]" = OrderedDict()
            affected_items: List[Tuple[Tuple[Any, int], ChainTrace[S]]] = []
            for cache_key, old_trace in self.trace_cache.items():
                if not (old_trace.ancestors & excised_ids):
                    unaffected[cache_key] = old_trace
                    traces_untouched += 1
                    hops_reused += len(old_trace.hops)
                else:
                    affected_items.append((cache_key, old_trace))
            self.trace_cache = unaffected
            reconcile_epoch = self._epoch
            skills_snap = tuple(self.active_skills.values())

        rebuilt: Dict[Tuple[Any, int], ChainTrace[S]] = {}
        for cache_key, old_trace in affected_items:
            k = next(idx for idx, h in enumerate(old_trace.hops) if h[0] in excised_ids)
            prefix_hops = list(old_trace.hops[:k])
            prefix_expanded = list(old_trace.expanded[:k])
            start_state = old_trace.cached_state_at(k)
            start_visited_seq = old_trace.cached_visited_sequence_at(k)
            rem_fuel = old_trace.fuel - k

            suf_hops, suf_expanded, final_state, final_visited, reason = self._run_from(
                state=start_state,
                visited=start_visited_seq,
                fuel=rem_fuel,
                _skills_override=skills_snap,
            )
            full_hops = tuple(prefix_hops + suf_hops)
            full_expanded = tuple(prefix_expanded + suf_expanded)
            rebuilt[cache_key] = ChainTrace(
                initial_state=old_trace.initial_state,
                fuel=old_trace.fuel,
                hops=full_hops,
                expanded=full_expanded,
                ancestors=frozenset(h[0] for h in full_hops),
                final_state=final_state,
                final_visited=final_visited,
                stopped_reason=reason,
            )
            traces_suffix_replayed += 1
            hops_reused += k
            hops_recomputed += len(suf_hops)

        with self._lock:
            dead_now = self.cstar.tombstoned_skills | self.cstar.sticky_refused_skills | self.cstar.graduated_skills | excised_ids
            if self._epoch == reconcile_epoch:
                for ck, tr in rebuilt.items():
                    if not (tr.ancestors & dead_now):
                        self._put_trace_cache_locked(ck, tr)
        return {
            "traces_untouched": traces_untouched,
            "traces_suffix_replayed": traces_suffix_replayed,
            "hops_reused": hops_reused,
            "hops_recomputed": hops_recomputed,
        }

    def hot_excise(self, skill_id: str, *, update_cstar: bool = True) -> Dict[str, int]:
        """Excise `skill_id` and perform exact Ancestor-Tracked Selective Suffix Replay on cache."""
        if type(update_cstar) is not bool:
            raise ValueError("update_cstar must be bool.")
        with self._lock:
            if update_cstar:
                self.cstar.excise(skill_id)
            self.active_skills.pop(skill_id, None)
            dead = self.cstar.tombstoned_skills | self.cstar.sticky_refused_skills | self.cstar.graduated_skills
            for sid in [s for s in self.active_skills if s in dead]:
                self.active_skills.pop(sid, None)
            self._seen_dead_skills = frozenset(dead)
            self._epoch += 1
            excised_set = frozenset({skill_id}) | dead
        return self._reconcile_cache_for_excised(excised_set)

    def canonical_bank_sha256(self) -> str:
        with self._lock:
            self._sync_cstar_tombstones()
            return sha256_bytes(
                canonical_json_bytes(
                    {
                        "active_skills": sorted(
                            [(s.skill_id, s.numeric_id) for s in self.active_skills.values()]
                        )
                    }
                )
            )

    @staticmethod
    def _clean_cstar_from_snapshot(live_ids: FrozenSet[str], live_roles: Dict[str, str]) -> CStarTwoPhaseSemilattice:
        clean = CStarTwoPhaseSemilattice()
        for sid in sorted(live_ids):
            role = live_roles.get(sid, f"skill_role:{sid}")
            clean.enrolled_ever.add(sid)
            clean.active_skills.add(sid)
            clean.skill_roles[sid] = role
            clean.role_owners[role] = sid
            clean.role_claims[role] = {sid}
        return clean

    def _snapshot_consistent_serve_state(self) -> Tuple[CStarTwoPhaseSemilattice, Dict[str, HopSkill[S]]]:
        """Atomically capture ONE consistent `(clean_cstar, active_skills)` pair across concurrent peer deletions (`W05-A33-R2-F01`)."""
        for _ in range(16):
            with self._lock:
                rev1, live1, roles1 = self._sync_cstar_tombstones()
                filtered = {sid: self.active_skills[sid] for sid in sorted(self.active_skills) if sid in live1}
                if self.cstar.revision == rev1:
                    # Derive clean C* STRICTLY from the exact same `(live1, roles1)` snapshot!
                    kept_live = frozenset(filtered.keys())
                    return self._clean_cstar_from_snapshot(kept_live, roles1), filtered
        with self._lock:
            _rev, live_f, roles_f = self._sync_cstar_tombstones()
            filtered = {sid: self.active_skills[sid] for sid in sorted(self.active_skills) if sid in live_f}
            return self._clean_cstar_from_snapshot(frozenset(filtered.keys()), roles_f), filtered

    def __copy__(self) -> "KleisliMultiHopEngine[S]":
        """Shallow copy isolates `OrderedDict` `trace_cache`, lock, and a single-revision C* + active map (`W05-A33-R2-F01`)."""
        clean_cstar, filtered_skills = self._snapshot_consistent_serve_state()
        clone: KleisliMultiHopEngine[S] = KleisliMultiHopEngine(
            cstar=clean_cstar,
            max_trace_cache_size=self.max_trace_cache_size,
        )
        clone.active_skills = filtered_skills
        clone.trace_cache = OrderedDict()
        return clone

    def __getstate__(self) -> Dict[str, Any]:
        """D_serve serialization: strip D_audit tombstones, preserve OrderedDict trace_cache, and enforce single-revision parity."""
        clean_cstar, filtered_skills = self._snapshot_consistent_serve_state()
        with self._lock:
            st = dict(self.__dict__)
            st.pop("_lock", None)
            st["cstar"] = clean_cstar
            st["active_skills"] = filtered_skills
            st["trace_cache"] = OrderedDict()
            st["_seen_dead_skills"] = frozenset()
            st["_seen_cstar_rev"] = clean_cstar.revision
            return st

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()
        tc = getattr(self, "trace_cache", None)
        if not isinstance(tc, OrderedDict):
            self.trace_cache = OrderedDict(tc) if isinstance(tc, dict) else OrderedDict()
        if not hasattr(self, "_epoch"):
            self._epoch = 0
        if not hasattr(self, "_seen_cstar_rev"):
            self._seen_cstar_rev = self.cstar.revision if hasattr(self, "cstar") else 0
        # Validate containment on restore (`W05-A33-R2-F01`): prune any unowned/dead active_skills immediately.
        if hasattr(self, "cstar") and hasattr(self, "active_skills"):
            live_ids = self.cstar.project_to_serve()
            self.active_skills = {sid: sk for sid, sk in self.active_skills.items() if sid in live_ids}
