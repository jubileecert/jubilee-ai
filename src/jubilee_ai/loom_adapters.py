"""Sparse graph and integer telemetry adapters. Width counts neighbors, excluding the pivot."""
from __future__ import annotations

from ctypes import addressof, string_at
from dataclasses import dataclass
from hashlib import sha256
from heapq import heapify, heappop, heappush
from itertools import combinations
from threading import Lock
from typing import Hashable, Iterable, Mapping, Sequence

from .loom_v1 import Bag, Edge, Probe, IntervalBound, LoomVerdict, JubileeLoom, GluingResult, HolonomyResult, _check, _integer


@dataclass(frozen=True, slots=True)
class JunctionTree:
    status: str
    treewidth: int | None
    cycle_rank: int
    components: int
    bags: tuple[Bag, ...] = ()
    order: tuple[int, ...] = ()
    min_degree_order: tuple[int, ...] = ()
    rip: bool = False
    decomposition_width: int | None = None
    lower_bound: int = 0
    width_exact: bool = False


def _mmd_plus_lower_bound(adj: list[set[int]]) -> int:
    """Minor-Min-Width (MMD+ least-common-neighbor) contraction lower bound.

    Every edge contraction and isolated-vertex deletion yields a minor H of the
    input simple graph G, so max_i delta(H_i) <= tw(G) holds unconditionally.
    """
    graph = {i: set(a) for i, a in enumerate(adj)}
    heap = [(len(a), i) for i, a in graph.items()]
    heapify(heap)
    lb = 0
    while graph:
        d, v = heappop(heap)
        if v not in graph or d != len(graph[v]):
            continue
        if d > lb:
            lb = d
        nb = graph.pop(v)
        if not nb:
            continue
        u = min(nb, key=lambda x: (len(nb & graph[x]), len(graph[x]), x))
        gu = graph[u]
        for w in nb:
            gw = graph[w]
            gw.discard(v)
            if w != u:
                gu.add(w)
                gw.add(u)
        heappush(heap, (len(gu), u))
        for w in gu:
            heappush(heap, (len(graph[w]), w))
    return lb


def _fill_count(graph: dict[int, set[int]], v: int) -> int:
    nb = tuple(graph[v])
    d = len(nb)
    if d <= 1:
        return 0
    missing = 0
    for i in range(d):
        gi = graph[nb[i]]
        for j in range(i + 1, d):
            if nb[j] not in gi:
                missing += 1
    return missing


def _min_fill_order(adj: list[set[int]], cap: int) -> tuple[int, list[tuple[int, tuple[int, ...]]]]:
    """Deterministic greedy min-fill elimination with lazy heap updates."""
    graph = {i: set(a) for i, a in enumerate(adj)}
    heap = [(_fill_count(graph, v), len(a), v) for v, a in graph.items()]
    heapify(heap)
    width = 0
    order: list[tuple[int, tuple[int, ...]]] = []
    while graph:
        fill, d, v = heappop(heap)
        if v not in graph or d != len(graph[v]) or fill != _fill_count(graph, v):
            continue
        if d > width:
            width = d
        if width > cap:
            return width, []
        nb, _added = _remove(graph, v)
        order.append((v, tuple(sorted(nb))))
        dirty: set[int] = set(nb)
        for u in nb:
            dirty.update(graph[u])
        for w in dirty:
            if w in graph:
                heappush(heap, (_fill_count(graph, w), len(graph[w]), w))
    return width, order


def _remove(graph, v):
    neighbors = graph.pop(v)
    added = []
    for u in neighbors:
        graph[u].remove(v)
    for u, w in combinations(neighbors, 2):
        if w not in graph[u]:
            graph[u].add(w)
            graph[w].add(u)
            added.append((u, w))
    return neighbors, added


def _bounded_order(original, bound, *, max_steps: int = 50000):
    """Exact decision with reversible fill and deterministic step budget.

    A greedy width alone is only an upper bound. Use depth-first search with linear
    stack storage and a hard step budget so high-treewidth grids (e.g. 4x8 / 5x5)
    never hang (`CAP-23`). Returns `(order, exhausted)` where `exhausted=True` means
    the exact search hit `max_steps` without finding an order of width <= `bound`.
    """
    graph = {i: set(a) for i, a in enumerate(original)}
    stack = []
    cursor = -1
    steps = 0
    while graph:
        steps += 1
        if steps > max_steps:
            return None, True
        candidate = None
        forced = False
        for v in sorted(graph):
            nb = graph[v]
            if len(nb) > bound or v <= cursor:
                continue
            if cursor < 0 and (len(nb) <= 2 or all(y in graph[x] for x, y in combinations(nb, 2))):
                candidate, forced = v, True
                break
            if candidate is None:
                candidate = v
        if candidate is not None:
            stack.append((candidate, forced, *_remove(graph, candidate)))
            cursor = -1
            continue
        while stack:
            v, forced, neighbors, added = stack.pop()
            graph[v] = neighbors
            for u in neighbors:
                graph[u].add(v)
            for u, w in added:
                graph[u].remove(w)
                graph[w].remove(u)
            if not forced:
                cursor = v
                break
        else:
            return None, False
    return [(v, tuple(sorted(nb))) for v, _, nb, _ in stack], False


def build_min_degree_junction_tree(
    n_nodes: int, edge_list: Iterable[tuple[int, int]], max_bag_width: int = 4,
) -> JunctionTree:
    """Deterministic junction-tree decomposition with explicit exactness reporting.

    Computes min-degree and (when inconclusive) min-fill upper bounds, a minor-monotone
    contraction lower bound (`lower_bound <= tw(G)`), and bounded exact search.
    `decomposition_width` is the achieved valid bag width (`<= max_bag_width`).
    `treewidth` is populated ONLY when `width_exact` is mathematically proved
    (`decomposition_width == lower_bound`); otherwise `treewidth` is `None`.
    `HIGH_TREEWIDTH_EXCEEDED` is returned ONLY when impossibility is proved; step-budget
    exhaustion returns `TREEWIDTH_SEARCH_EXHAUSTED(bound=..., lower=...)`.
    Parallel edges and loops count towards beta but do not enlarge bags. Default tables
    are equal-mass uniform placeholders. Replace them with observed histograms before
    making empirical claims.
    """
    n = _integer(n_nodes, 1, 65536)
    limit = _integer(max_bag_width, 0, 9)
    adj = [set() for _ in range(n)]
    m = 0
    for u, v in edge_list:
        _integer(u, 0, n-1)
        _integer(v, 0, n-1)
        m += 1
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    unseen = set(range(n))
    components = 0
    while unseen:
        stack = [unseen.pop()]
        components += 1
        while stack:
            for u in adj[stack.pop()]:
                if u in unseen:
                    unseen.remove(u)
                    stack.append(u)
    beta = m - n + components
    graph = {i: set(a) for i, a in enumerate(adj)}
    heap = [(len(a), i) for i, a in graph.items()]
    heapify(heap)
    width = lower = 0
    order = []
    # Suppression of vertices of degree <= 2 and simplicial removal preserve a
    # minor of the input. Its minimum degree lower-bounds the original width.
    minor = True
    while graph:
        d, v = heappop(heap)
        if v not in graph or d != len(graph[v]):
            continue
        if minor:
            lower = max(lower, d)
        width = max(width, d)
        if d > limit:
            break
        nb, added = _remove(graph, v)
        minor = minor and (d <= 2 or not added)
        order.append((v, tuple(sorted(nb))))
        for u in nb:
            heappush(heap, (len(graph[u]), u))
    greedy = tuple(v for v, _ in order)
    if width > limit or width > lower:
        if n <= 4096:
            lower = max(lower, _mmd_plus_lower_bound(adj))
        if lower > limit:
            return JunctionTree(
                f"HIGH_TREEWIDTH_EXCEEDED(width > {limit})",
                None,
                beta,
                components,
                min_degree_order=greedy,
                decomposition_width=None,
                lower_bound=lower,
                width_exact=False,
            )
        if n <= 2048:
            target_cap = min(limit, width - 1) if width <= limit else limit
            if target_cap >= lower:
                wf, fill_order = _min_fill_order(adj, target_cap)
                if fill_order and wf < width:
                    width, order = wf, fill_order
    if width > limit:
        # Try the requested cap first so exhaustion at a smaller bound never hides a feasible decomposition.
        better, exhausted = _bounded_order(adj, limit)
        if better is not None:
            width, order = limit, better
            if width > lower and n <= 20:
                for bound in range(lower, width):
                    tighter, sub_exh = _bounded_order(adj, bound)
                    if tighter is not None:
                        width, order = bound, tighter
                        lower = bound
                        break
                    if sub_exh:
                        break
                    lower = max(lower, bound + 1)
        elif exhausted:
            return JunctionTree(
                f"TREEWIDTH_SEARCH_EXHAUSTED(bound={limit}, lower={lower})",
                None,
                beta,
                components,
                min_degree_order=greedy,
                decomposition_width=None,
                lower_bound=lower,
                width_exact=False,
            )
        else:
            lower = max(lower, limit + 1)
            return JunctionTree(
                f"HIGH_TREEWIDTH_EXCEEDED(width > {limit})",
                None,
                beta,
                components,
                min_degree_order=greedy,
                decomposition_width=None,
                lower_bound=lower,
                width_exact=False,
            )
    elif width > lower and n <= 20:
        for bound in range(lower, width):
            better, exhausted = _bounded_order(adj, bound)
            if better is not None:
                width, order = bound, better
                lower = bound
                break
            if exhausted:
                break
            lower = max(lower, bound + 1)
    index = {v: i for i, (v, _) in enumerate(reversed(order))}
    bags, seen = [], set()
    words = 2
    for i, (v, nb) in enumerate(reversed(order)):
        parent = max((index[u] for u in nb), default=0) if i else -1
        vs = (v, *nb)
        if i and (parent >= i or not seen.intersection(vs).issubset(bags[parent][1])):
            raise RuntimeError("running intersection violation")
        seen.update(vs)
        words += 2 + len(vs) + (1 << len(vs))
        _check(words <= 5000000, "Stage 12 input word limit exceeded")
        bags.append((parent, vs, (1 << (width+1-len(vs)),) * (1 << len(vs))))
    _check(len(seen) == n, "incomplete cover")
    width_exact = width == lower
    return JunctionTree(
        "OK",
        width if width_exact else None,
        beta,
        components,
        tuple(bags),
        tuple(v for v, _ in order),
        greedy,
        True,
        decomposition_width=width,
        lower_bound=lower,
        width_exact=width_exact,
    )


def discretize_integer_patches(
    records: Iterable[Mapping[Hashable, int] | Sequence[int]],
    variable_thresholds: Mapping[Hashable, int] | Sequence[int],
    patches: Sequence[Sequence[Hashable]],
) -> tuple[tuple[int, ...], ...]:
    """A value at the caller threshold is high. First variable is the low bit."""
    bags = tuple(tuple(p) for p in patches)
    _check(0 < len(bags) <= 65536 and all(1 <= len(p) <= 10 and len(p) == len(set(p))
                                         for p in bags), "invalid patches")
    variables = set().union(*bags)

    def read(row, v):
        if not isinstance(row, Mapping):
            _integer(v, 0, len(row)-1)
        try:
            value = row[v]
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError(f"missing variable {v}") from exc
        _check(type(value) is int, "integer telemetry and thresholds required")
        return value

    thresholds = {v: read(variable_thresholds, v) for v in variables}
    _check(sum(1 << len(p) for p in bags) <= 5000000, "table limit")
    tables = [[0] * (1 << len(p)) for p in bags]
    for row in records:
        bits = {v: int(read(row, v) >= t) for v, t in thresholds.items()}
        for p, counts in zip(bags, tables):
            cell = sum(bits[v] << j for j, v in enumerate(p))
            counts[cell] += 1
            _check(counts[cell] <= 10**9, "count overflow")
    return tuple(map(tuple, tables))


@dataclass(frozen=True, slots=True)
class NetworkAudit:
    gluing: GluingResult
    holonomy: HolonomyResult
    status: str
    certificate: tuple
    target: int

    def payload(self) -> dict:
        h = self.holonomy
        return dict(status=self.status, certificate=self.certificate, target=self.target,
                    glued=self.gluing.feasible, separator=self.gluing.certificate,
                    probe_conflict=h.certificate, beta=h.basis.rank, rank=h.rank, cost=h.cost,
                    chords=h.basis.chords, selection=h.selection, w0=h.w0, w1=h.w1,
                    relabelings=h.relabelings,
                    interval=(h.interval.lower, h.interval.upper) if h.interval else None)


def audit_signed_network(
    n_nodes: int, observed_edge_signs: Sequence[Edge], local_patches: Sequence[Bag],
    sync_probes: Sequence[Probe], *, target: int | None = None,
    fresh_patches: Sequence[Sequence[int]] | None = None, loom: JubileeLoom | None = None,
) -> NetworkAudit:
    """A signed edge is (u,v,bit). By default the entire edge list is one trusted
    draw. Supply fresh_patches explicitly for independent edge-index views. Test
    consistency with zero holonomy. A target alone never certifies all other loops.
    """
    engine = loom if loom is not None else JubileeLoom()
    patches = tuple(local_patches)
    glue = engine.glue_junction_tree(n_nodes, patches)
    _check(sum(patches[0][2]) > 0, "empty evidence")
    edges = tuple(tuple(e) for e in observed_edge_signs)
    base = engine.cycle_basis(n_nodes, edges)
    if target is None:
        target = 1 if base.rank else 0
    if fresh_patches is None and not sync_probes:
        # Synchronous full draw: every fundamental cycle is observed directly with
        # identity probes of weight 0, uniquely determining the cycle parity vector.
        # No probe elimination runs here, so the 8,192 probe-rank cap does not apply.
        _check(type(target) is int and target >= 0 and target.bit_length() <= base.rank, "integer out of range")
        w = 0
        for j, b in enumerate(base.twists):
            if b:
                w |= 1 << j
        parity = (w & target).bit_count() & 1
        h = HolonomyResult(
            basis=base,
            feasible=True,
            rank=base.rank,
            cost=0,
            selection=tuple(range(base.rank)),
            interval=IntervalBound(parity, parity),
            w0=w,
            w1=w,
            relabelings=(),
            certificate=(),
        )
        cert = glue.certificate
        if not cert and w:
            j = (w & -w).bit_length() - 1
            cert = ("twist", base.loop(edges, j), 1)
    else:
        _integer(base.rank, 0, 8192)
        rows = list(sync_probes)
        if fresh_patches is None:
            rows.extend((1 << j, b, 0) for j, b in enumerate(base.twists))
            fresh_patches = ()
        h = engine.solve_cycle_holonomy(n_nodes, edges, fresh_patches, rows, target)
        cert = glue.certificate or h.certificate
        if not cert and h.w0:
            # A nonzero observed RHS is a direct obstruction to the all-zero hypothesis.
            if any(b for _, b, _ in rows):
                j = next(i for i, (_, b, _) in enumerate(rows) if b)
                a = rows[j][0]
                if a.bit_count() == 1 and base.twists[a.bit_length()-1]:
                    cert = ("twist", base.loop(edges, a.bit_length()-1), 1)
                else:
                    cert = ("probe_parity", j, a, 1)
            else:
                for patch in fresh_patches:
                    local = [edges[i] for i in patch]
                    view = engine.cycle_basis(n_nodes, local)
                    if any(view.twists):
                        loop = view.loop(local, view.twists.index(1))
                        cert = ("twist", tuple(patch[i] for i in loop), 1)
                        break
    status = ("CONTRADICTION_BLOCKED" if cert else
              "UNDER_IDENTIFIED_INTERVAL" if h.rank < base.rank else "VERIFIED_POINT")
    return NetworkAudit(glue, h, status, cert, target)


class SynchronizedFrame:
    """Reusable buffers for a fully synchronous frame. Every sweep rechecks every
    separator and every fundamental parity. Identity observations span the entire
    cycle space, so arbitrary probe elimination is unnecessary in this special case.
    One owner per frame. Use audit_signed_network for asynchronous or partial views.
    """
    def __init__(self, loom: JubileeLoom, n_nodes: int, edges: Sequence[Edge], bags: Sequence[Bag]):
        from .loom_v1 import _I, _words, _pack_tree
        frozen, data, cap = _pack_tree(n_nodes, bags)
        m = _integer(len(edges), 0, 2000000)
        for u, v, s in edges:
            _integer(u, 0, n_nodes - 1)
            _integer(v, 0, n_nodes - 1)
            _integer(s, 0, 1)
        offsets = []
        lengths = []
        cursor = 2
        for _, vs, counts in frozen:
            offsets.append(cursor + 2 + len(vs))
            lengths.append(len(counts))
            cursor += 2 + len(vs) + len(counts)
        self._n_nodes = n_nodes
        self._n_edges = m
        self._n_bags = len(frozen)
        self._bag_count_offsets = tuple(offsets)
        self._bag_count_lengths = tuple(lengths)
        self._x = _words(data)
        self._z = (_I * cap)()
        self._edges = _words([n_nodes, m, *(x for u, v, s in edges for x in (u, v, s))])
        self._out = (_I * (6+5*n_nodes+5*m))()
        self._p = 6+5*n_nodes+4*m
        self._zero = bytes(8*m)
        self._lib = loom._libs["warpsong"]
        self._mass = sum(frozen[0][2])
        _check(self._mass > 0, "empty evidence")
        self._x_view = memoryview(self._x).cast("B")
        self._edges_view = memoryview(self._edges).cast("B")
        self._frame_digest: str | None = None
        self._lock = Lock()

    def update_edge_signs(self, updates: Sequence[tuple[int, int]]) -> None:
        """Update selected signed edge bits in O(k) without repacking the topology."""
        validated = [(_integer(idx, 0, self._n_edges - 1), _integer(bit, 0, 1))
                     for idx, bit in updates]
        with self._lock:
            edges = self._edges
            for idx, bit in validated:
                edges[4 + 3 * idx] = bit
            self._frame_digest = None

    def update_bag_counts(self, bag_index: int, counts: Sequence[int]) -> None:
        """Update one bag's exact integer histogram in-place without repacking."""
        idx = _integer(bag_index, 0, self._n_bags - 1)
        expected_len = self._bag_count_lengths[idx]
        _check(len(counts) == expected_len, "bag count length mismatch")
        clean = [_integer(v, 0, 10**9) for v in counts]
        if idx == 0:
            _check(sum(clean) > 0, "empty evidence")
        offset = self._bag_count_offsets[idx]
        with self._lock:
            x = self._x
            for j, val in enumerate(clean):
                x[offset + j] = val
            if idx == 0:
                self._mass = sum(clean)
            self._frame_digest = None

    def digest(self) -> str:
        """SHA-256 commitment over the exact packed junction-tree and signed-edge buffers."""
        with self._lock:
            if self._frame_digest is None:
                h = sha256(b"Jubilee Loom SyncFrame v1\0")
                h.update(self._x_view)
                h.update(self._edges_view)
                self._frame_digest = h.hexdigest()
            return self._frame_digest

    def _sweep_locked(self) -> LoomVerdict:
        g = self._lib.glue(self._x, len(self._x), self._z, len(self._z))
        b = self._lib.basis(self._edges, len(self._edges), self._out, len(self._out))
        if g not in (0, 1) or g != self._z[0] or b != 1 or self._out[0] != b:
            raise ValueError(f"invalid synchronized frame: glue={g}, basis={b}")
        if not g:
            i, cell, a, d = self._z[3:7]
            offset = self._z[8+self._x[0]+i]
            return LoomVerdict("CONTRADICTION_BLOCKED", certificate=(
                "separator", i, self._x[offset], cell, a, d, 1 if a > d else -1))
        size = 8*self._out[1]
        syndromes = string_at(addressof(self._out) + 8*self._p, size)
        if syndromes != self._zero[:size]:
            j = syndromes.index(b"\x01") // 8
            return LoomVerdict("CONTRADICTION_BLOCKED", certificate=(
                "odd_fundamental_cycle", j, self._out[self._p-self._edges[1]+j]))
        return LoomVerdict("VERIFIED_POINT", IntervalBound(1, 1),
                           certificate=("balanced", self._out[1], self._mass))

    def sweep(self) -> LoomVerdict:
        """Exact pre-write screen on packed input. No signing, storage or cached verdict."""
        with self._lock:
            return self._sweep_locked()

    def sweep_with_digest(self) -> tuple[LoomVerdict, str]:
        """Atomically re-verify the packed frame and return `(verdict, frame_sha256)`."""
        with self._lock:
            verdict = self._sweep_locked()
            if self._frame_digest is None:
                h = sha256(b"Jubilee Loom SyncFrame v1\0")
                h.update(self._x_view)
                h.update(self._edges_view)
                self._frame_digest = h.hexdigest()
            return verdict, self._frame_digest

    def snapshot_updates(
        self,
        edge_updates: Sequence[tuple[int, int]] | None = None,
        bag_updates: Sequence[tuple[int, Sequence[int]]] | None = None,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, list[int]]]]:
        """Capture prior edge bits and bag histograms for transactional rollback (`W2-03-S07-F03`)."""
        edge_idxs = [_integer(idx, 0, self._n_edges - 1) for idx, _bit in (edge_updates or ())]
        bag_idxs = [_integer(bag_index, 0, self._n_bags - 1) for bag_index, _counts in (bag_updates or ())]
        with self._lock:
            saved_edges = [(idx, int(self._edges[4 + 3 * idx])) for idx in edge_idxs]
            saved_bags: list[tuple[int, list[int]]] = []
            for idx in bag_idxs:
                off = self._bag_count_offsets[idx]
                ln = self._bag_count_lengths[idx]
                saved_bags.append((idx, [int(self._x[off + j]) for j in range(ln)]))
            return saved_edges, saved_bags

    def restore_updates(
        self,
        saved_edges: Sequence[tuple[int, int]],
        saved_bags: Sequence[tuple[int, Sequence[int]]],
    ) -> None:
        """Atomically restore previously captured edge bits and bag histograms."""
        if not saved_edges and not saved_bags:
            return
        with self._lock:
            for idx, bit in reversed(saved_edges):
                self._edges[4 + 3 * idx] = bit
            for idx, counts in reversed(saved_bags):
                off = self._bag_count_offsets[idx]
                for j, val in enumerate(counts):
                    self._x[off + j] = val
                if idx == 0:
                    self._mass = sum(counts)
            self._frame_digest = None

    def apply_and_sweep_with_digest(
        self,
        edge_updates: Sequence[tuple[int, int]] | None = None,
        bag_updates: Sequence[tuple[int, Sequence[int]]] | None = None,
    ) -> tuple[LoomVerdict, str]:
        """Validate ALL edge & bag updates upfront, then mutate + sweep + digest atomically (`CAP-11`)."""
        clean_edges: list[tuple[int, int]] = []
        if edge_updates:
            clean_edges = [
                (_integer(idx, 0, self._n_edges - 1), _integer(bit, 0, 1))
                for idx, bit in edge_updates
            ]
        clean_bags: list[tuple[int, int, list[int]]] = []
        if bag_updates:
            for bag_index, counts in bag_updates:
                idx = _integer(bag_index, 0, self._n_bags - 1)
                expected_len = self._bag_count_lengths[idx]
                _check(len(counts) == expected_len, "bag count length mismatch")
                clean = [_integer(v, 0, 10**9) for v in counts]
                if idx == 0:
                    _check(sum(clean) > 0, "empty evidence")
                clean_bags.append((idx, self._bag_count_offsets[idx], clean))
        with self._lock:
            if clean_edges:
                edges = self._edges
                for idx, bit in clean_edges:
                    edges[4 + 3 * idx] = bit
                self._frame_digest = None
            if clean_bags:
                x = self._x
                for idx, offset, clean in clean_bags:
                    for j, val in enumerate(clean):
                        x[offset + j] = val
                    if idx == 0:
                        self._mass = sum(clean)
                self._frame_digest = None
            verdict = self._sweep_locked()
            if self._frame_digest is None:
                h = sha256(b"Jubilee Loom SyncFrame v1\0")
                h.update(self._x_view)
                h.update(self._edges_view)
                self._frame_digest = h.hexdigest()
            return verdict, self._frame_digest
