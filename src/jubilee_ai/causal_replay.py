"""Exact replay on a fixed survivor DAG and a separate boundary optimizer.

[DERIVED-ANALYTIC] The evaluation alphabet consists of immutable certified
values and deterministic calls on ordered input tuples. Costs are per vertex.
The boundary API instead charges for intercepting all dirty paths, endpoints
included. Downstream work in that game is free. No implicit freshness checks.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, TypeVar

import numpy as np

V = Hashable
T = TypeVar("T")


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _nat(x: Any) -> int:
    _require((isinstance(x, int) and not isinstance(x, (bool, Enum)))
             or (isinstance(x, np.integer) and x.dtype.kind in 'iu'),
             "costs, capacities and flows must be integers, excluding booleans and enums")
    n = int(x)
    _require(n >= 0, "negative count")
    return n


def _prices(vertices: Mapping[V, Any], prices: Mapping[V, int]) -> dict[V, int]:
    _require(isinstance(prices, Mapping) and set(prices) == set(vertices),
             "price domain must equal the vertex set")
    return {v: _nat(prices[v]) for v in vertices}


@dataclass(frozen=True, slots=True)
class ReplayPlan:
    need: frozenset[V]
    schedule: tuple[V, ...]
    weighted_cost: int
    used_hits: frozenset[V]
    probes: int                  # distinct relevant vertices
    validation_calls: int        # candidate checks, including rejected entries
    dependency_reads: int        # parent entries visited during closure

    @property
    def operations(self) -> int:
        return len(self.schedule)


@dataclass(frozen=True, slots=True)
class ReplayResult:
    outputs: Mapping[V, Any]
    plan: ReplayPlan
    executed: int
    bindings: int                # actual parent handles passed to operations


@dataclass(frozen=True, slots=True)
class Arc:
    tail: int
    head: int
    capacity: int
    flow: int


@dataclass(frozen=True, slots=True)
class BoundaryCertificate:
    """Vertex i has ports 2*i and 2*i+1 in planner.topology order.
    The last two ports are the source and sink, respectively.
    """
    value: int
    cut_cost: int
    vertices: frozenset[V]
    source_side: frozenset[int]
    arcs: tuple[Arc, ...]


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ExactCausalReplayPlanner:
    """Reusable validated DAG. Keys must have stable Python hash/equality.

    Give each operation one key and an ordered sequence of distinct inputs.
    Distinguish turns with different context, parameters or random state.
    plan() accepts pre-certified keys. execute() requires an explicit validator
    for any candidates. The caller owns freshness and immutability of payloads.
    """
    parents: Mapping[V, tuple[V, ...]]
    weights: Mapping[V, int]
    topology: tuple[V, ...]
    edge_count: int

    def __init__(self, parents: Mapping[V, Sequence[V]],
                 weights: Mapping[V, int] | None = None):
        _require(isinstance(parents, Mapping), "expected a dependency mapping")
        graph: dict[V, tuple[V, ...]] = {}
        children: dict[V, list[V]] = {v: [] for v in parents}
        for v, ps in parents.items():
            _require(isinstance(ps, Sequence) and not isinstance(ps, (str, bytes, bytearray)),
                     "use a sequence of parent keys")
            row = tuple(ps)
            _require(len(set(row)) == len(row), "duplicate prerequisite")
            for p in row:
                _require(p in children, "unknown prerequisite")
                children[p].append(v)
            graph[v] = row
        costs = dict.fromkeys(graph, 1) if weights is None else _prices(graph, weights)
        remaining = {v: len(ps) for v, ps in graph.items()}
        queue = deque(v for v in graph if not remaining[v])
        order = []
        while queue:
            v = queue.popleft()
            order.append(v)
            for child in children[v]:
                remaining[child] -= 1
                if not remaining[child]:
                    queue.append(child)
        _require(len(order) == len(graph), "cyclic graph")
        object.__setattr__(self, "parents", MappingProxyType(graph))
        object.__setattr__(self, "weights", MappingProxyType(costs))
        object.__setattr__(self, "topology", tuple(order))
        object.__setattr__(self, "edge_count", sum(map(len, graph.values())))

    @classmethod
    def from_paths(cls, paths: Iterable[Sequence[V]],
                   weights: Mapping[V, int] | None = None) -> ExactCausalReplayPlanner:
        """Build a forest of shared prefixes. A reset may start a new path."""
        _require(not isinstance(paths, (str, bytes, bytearray)), "paths must be an iterable of vertex sequences")
        graph: dict[V, tuple[V, ...]] = {}
        for path in paths:
            _require(isinstance(path, Sequence) and not isinstance(path, (str, bytes, bytearray)),
                     "each path must be a non-string sequence of vertex keys")
            prev = ()
            for v in path:
                _require(graph.setdefault(v, prev) == prev,
                         "a shared checkpoint cannot have conflicting parents")
                prev = (v,)
        return cls(graph, weights)

    def _keys(self, keys: Iterable[V]) -> tuple[V, ...]:
        out = tuple(dict.fromkeys(keys))
        _require(all(v in self.parents for v in out), "unknown vertex")
        return out

    def _plan(self, demands: tuple[V, ...], candidates: Mapping[V, Any],
              validate: Callable[[V, Any], bool] | None) -> tuple[ReplayPlan, dict[V, Any]]:
        # Iterative DFS postorder. The constructor has already excluded cycles.
        stack = [(v, False) for v in reversed(demands)]
        seen, hits, order = set(), {}, []
        reads = checks = 0
        while stack:
            v, finish = stack.pop()
            if finish:
                order.append(v)
                continue
            if v in seen:
                continue
            seen.add(v)
            if v in candidates:
                value = candidates[v]
                fresh = True
                if validate is not None:
                    checks += 1
                    fresh = validate(v, value)
                    _require(isinstance(fresh, (bool, np.bool_)), "expected boolean validation")
                if fresh:
                    hits[v] = value
                    continue
            stack.append((v, True))
            reads += len(self.parents[v])
            stack.extend((p, False) for p in reversed(self.parents[v]))
        plan = ReplayPlan(frozenset(order), tuple(order), sum(self.weights[v] for v in order),
                          frozenset(hits), len(seen), checks, reads)
        return plan, hits

    def plan(self, demands: Iterable[V], certified_hits: Iterable[V] = ()) -> ReplayPlan:
        """Trust exactly the supplied hit keys. No callbacks run here."""
        return self._plan(self._keys(demands), dict.fromkeys(self._keys(certified_hits)), None)[0]

    def execute(self, demands: Iterable[V], evaluate: Callable[[V, tuple[T, ...]], T],
                *, candidates: Mapping[V, T] | None = None,
                validate: Callable[[V, T], bool] | None = None) -> ReplayResult:
        """False freshness causes a miss. Exceptions propagate before publication.
        Evaluators must not mutate parent handles or perform external commits.
        """
        roots = self._keys(demands)
        cache = {} if candidates is None else dict(candidates)
        self._keys(cache)
        _require(not cache or callable(validate), "cache entries require a validator")
        plan, values = self._plan(roots, cache, validate)
        calls = bindings = 0
        for v in plan.schedule:
            args = tuple(values[u] for u in self.parents[v])
            values[v] = evaluate(v, args)
            calls += 1
            bindings += len(args)
        _require(calls == len(plan.need) and bindings == plan.dependency_reads,
                 "execution accounting mismatch")
        return ReplayResult(MappingProxyType({v: values[v] for v in roots}),
                            plan, calls, bindings)

    def _network(self, dirty: Iterable[V], demands: Iterable[V],
                 costs: Mapping[V, int]):
        prices = _prices(self.parents, costs)
        src, dst = frozenset(self._keys(dirty)), frozenset(self._keys(demands))
        ports = {v: 2*i for i, v in enumerate(self.topology)}
        s = len(ports)*2
        t, high = s+1, sum(prices.values())+1
        arcs = []
        for v, p in ports.items():
            arcs.append((p, p+1, prices[v]))
            if v in src:
                arcs.append((s, p, high))
            if v in dst:
                arcs.append((p+1, t, high))
            arcs.extend((ports[u]+1, p, high) for u in self.parents[v])
        return src, dst, prices, ports, s, t, arcs

    def boundary(self, dirty: Iterable[V], demands: Iterable[V],
                 costs: Mapping[V, int]) -> BoundaryCertificate:
        """Edmonds-Karp, arbitrary-precision integers and iterative BFS.
        Pass the dirty-path graph explicitly. Replay hits are never inferred here.
        """
        src, dst, prices, ports, s, t, arcs = self._network(dirty, demands, costs)
        adj = [[] for _ in range(t+1)]
        residual = []
        for i, (u, v, cap) in enumerate(arcs):
            adj[u].append((v, 2*i))
            adj[v].append((u, 2*i+1))
            residual.extend((cap, 0))
        value = 0
        while True:
            prev = {s: (s, -1)}
            queue = deque([s])
            while queue and t not in prev:
                u = queue.popleft()
                for v, j in adj[u]:
                    if residual[j] and v not in prev:
                        prev[v] = (u, j)
                        queue.append(v)
            if t not in prev:
                break
            path = []
            v = t
            while v != s:
                v, j = prev[v]
                path.append(j)
            delta = min(residual[j] for j in path)
            for j in path:
                residual[j] -= delta
                residual[j ^ 1] += delta
            value += delta
        cut = frozenset(v for v, p in ports.items() if p in prev and p+1 not in prev)
        receipt = BoundaryCertificate(
            value, sum(prices[v] for v in cut), cut, frozenset(prev),
            tuple(Arc(u, v, cap, residual[2*i+1]) for i, (u, v, cap) in enumerate(arcs)))
        self.verify_boundary(src, dst, prices, receipt)
        return receipt

    def verify_boundary(self, dirty: Iterable[V], demands: Iterable[V],
                        costs: Mapping[V, int], cert: BoundaryCertificate) -> bool:
        """Check against this graph and caller-supplied terminals/prices, without a solve."""
        src, dst, prices, ports, s, t, arcs = self._network(dirty, demands, costs)
        _require(isinstance(cert, BoundaryCertificate), "wrong certificate type")
        value, cost = _nat(cert.value), _nat(cert.cut_cost)
        side = cert.source_side
        _require(type(side) is frozenset and all(type(p) is int and 0 <= p <= t for p in side)
                 and s in side and t not in side, "invalid cut partition")
        _require(type(cert.arcs) is tuple and len(arcs) == len(cert.arcs), "arc count")
        balance = [0]*(t+1)
        crossing = 0
        for (u, v, cap), a in zip(arcs, cert.arcs):
            _require(isinstance(a, Arc) and (_nat(a.tail), _nat(a.head), _nat(a.capacity))
                     == (u, v, cap), "network mismatch")
            f = _nat(a.flow)
            _require(f <= cap, "capacity exceeded")
            balance[u] += f
            balance[v] -= f
            if u in side and v not in side:
                _require(f == cap, "unsaturated forward arc")
                crossing += cap
            if u not in side and v in side:
                _require(f == 0, "nonzero reverse crossing")
        _require(balance == [0]*s + [value, -value], "flow conservation")
        cut = frozenset(v for v, p in ports.items() if p in side and p+1 not in side)
        _require(type(cert.vertices) is frozenset and cut == cert.vertices, "wrong vertex cut")
        _require(crossing == sum(prices[v] for v in cut) == cost == value,
                 "cut price and flow disagree")
        reachable = set()
        for v in self.topology:
            if v not in cut and (v in src or any(p in reachable for p in self.parents[v])):
                reachable.add(v)
        _require(reachable.isdisjoint(dst), "unintercepted dirty path")
        return True


def ttt_step(previous: Any, event: tuple[Sequence[int], Sequence[int], int]) -> Any:
    """One chronological stored-event transition on a Jubilee Summary.
    Use identity(d,p) for an empty or explicitly reset state. The caller
    enforces the admitted stream length and the event-generation contract.
    """
    from jubilee_ai import continual_ttt as ttt

    _require(isinstance(previous, ttt.Summary), "expected a full transition summary")
    rows, d = previous.z.shape
    _require(1 <= d <= 128 and 1 <= rows-d <= 128, "invalid summary dimensions")
    return ttt.merge(previous, ttt.singleton(event, d, rows-d))


def fork_step(previous: Any, tokens: np.ndarray, forward: Callable, *,
              segments: Sequence[Any] = ()) -> tuple[np.ndarray, Any]:
    """One clean chunk from an already certified ForkKVCache checkpoint.
    The caller supplies a pure continuation and complete, correctly routed inputs.
    """
    from jubilee_ai.silicon import ForkKVCache, fork_and_replay_kv

    _require(isinstance(previous, ForkKVCache), "expected ForkKVCache")
    _require(isinstance(tokens, np.ndarray) and tokens.ndim == 2 and tokens.shape[1] > 0,
             "expected a nonempty token chunk")
    return fork_and_replay_kv(previous, previous.seq_len, tokens, forward,
                              suffix_segments=segments)
