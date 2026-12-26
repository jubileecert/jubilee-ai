# SPDX-License-Identifier: Apache-2.0
"""Deadlock-free sparse multi-token P-lane via Residual Budget Automaton (D03 RBA).

Input alphabet is the set of valid decoder token IDs `[0, V)`, including exactly
one end-of-sequence token `eos`. Any other special/padding IDs must be forbidden
by a sealed alphabet policy. Only provisional token IDs leave `step()`; the
C* revision fence is re-verified atomically at `publish()`.

Key guarantees:
  - Exact reverse-BFS residual budget certification (`need` per edge): deadlocked
    product branches and paths that cannot terminate within the remaining token
    budget are masked fail-closed before sampling/argmax.
  - Lane precedence: safety (`S`) > regulatory (`R`) > optional format/content
    (`F`, `C`). Hard conflicts or active safety vetoes raise `RBARefuse` (never
    falling back to unconstrained generation). Optional conflicts suppress the
    optional bundle (`mode == "optional-bundle-suppressed"`).
  - Exact 256-bit integer single-RNE binary32 addition (`rba_rne32`) with zero
    floating-point arithmetic in the Q12 delta accumulation path.
  - `Hot == Cold` invariance, sticky `C*` role ownership, and concurrent
    revocation fencing (`RBAStale`) integrated with
    `jubilee_ai.audit_ledger.CStarTwoPhaseSemilattice`.
"""

from __future__ import annotations

from collections import deque
import ctypes as ct
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from threading import RLock
from typing import Iterable, Tuple, Union

import numpy as np

from jubilee_ai.audit_ledger import CStarTwoPhaseSemilattice

RBA_LIMIT: int = (1 << 62) - 1
RBA_CAP: int = RBA_LIMIT // 64
RBA_INF: int = (1 << 32) - 1
RBA_BASE: int = 1 << 49

# Short aliases preserved for compact call sites
LIMIT: int = RBA_LIMIT
CAP: int = RBA_CAP
INF: int = RBA_INF
BASE: int = RBA_BASE


class RBARefuse(ValueError):
    """No output permitted. Never fall back to unconstrained generation."""


class RBAStale(RBARefuse):
    """Discard provisional bytes and KV state, then restart from immutable input."""


Refuse = RBARefuse
Stale = RBAStale


def _int(x: object, lo: int, hi: int) -> int:
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError("integer out of contract")
    return x


def _text(x: object) -> str:
    if type(x) is not str or not x or len(x.encode("utf8")) > 512:
        raise ValueError("nonempty UTF-8 string required")
    return x


def _tags(t: object) -> None:
    if type(t) is not tuple or tuple(sorted(set(_text(x) for x in t))) != t:
        raise ValueError("tags must be a sorted distinct tuple")


@dataclass(frozen=True, slots=True)
class RBAContext:
    """Immutable binding context (frozen external observations, never generated instructions)."""

    tenant: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RBAState:
    """One sparse DFA state in a multi-token policy automaton."""

    other: int = 0                           # non-EOS default successor, -1 = blocked
    end: bool = True                         # EOS terminates immediately
    moves: tuple[tuple[int, int], ...] = ()  # sorted (token_id, next_state) overrides
    ticks: tuple[tuple[int, int], ...] = ()  # sorted (token_id, Q12_delta) contributions


@dataclass(frozen=True, slots=True)
class RBAPolicy:
    """Immutable multi-token policy specification across lanes S / R / F / C."""

    sid: str
    lane: str
    states: tuple[RBAState, ...] = (RBAState(),)
    tenant: str | None = None
    require: tuple[str, ...] = ()
    scope: str | None = None
    priority: int = 0
    veto: bool = False
    role: str | None = None


@dataclass(frozen=True, slots=True)
class RBAEdge:
    """Compiled transition edge in the residual-budget product automaton."""

    dst: int   # -1 is terminal or blocked, distinguished by need
    need: int  # minimum total residual budget including this token (RBA_INF = dead/blocked)
    z: int     # summed exact Q12 logit delta


@dataclass(frozen=True, slots=True)
class RBARow:
    """Sparse row of a compiled residual-budget automaton."""

    other: RBAEdge
    items: tuple[tuple[int, RBAEdge], ...]

    def get(self, i: int) -> RBAEdge:
        for t, edge in self.items:
            if i == t:
                return edge
        return self.other


@dataclass(frozen=True, slots=True)
class RBAProgram:
    """Compiled, certified, order-invariant residual-budget program."""

    rows: tuple[RBARow, ...]
    need: int
    mode: str
    digest: str


Context = RBAContext
State = RBAState
Policy = RBAPolicy
Edge = RBAEdge
Row = RBARow
Program = RBAProgram


def rba_validate(p: RBAPolicy, v: int, eos: int) -> None:
    """Validate an immutable `RBAPolicy` against vocabulary size `v` and EOS token `eos`."""
    _int(v, 1, RBA_INF - 1)
    _int(eos, 0, v - 1)
    if type(p) is not RBAPolicy:
        raise ValueError("immutable Policy required")
    _text(p.sid)
    for x in (p.tenant, p.scope, p.role):
        if x is not None:
            _text(x)
    _tags(p.require)
    if _text(p.lane) not in ("S", "R", "F", "C") or type(p.veto) is not bool:
        raise ValueError("lane/veto")
    if (p.veto and p.lane != "S") or (p.scope is not None and p.lane in ("S", "R")):
        raise ValueError("mandatory rules cannot be shadowed")
    _int(p.priority, 0, RBA_INF - 1)
    if type(p.states) is not tuple or not p.states:
        raise ValueError("empty machine")
    num_states = len(p.states)
    for s in p.states:
        if type(s) is not RBAState or type(s.end) is not bool:
            raise ValueError("invalid state")
        _int(s.other, -1, num_states - 1)
        for is_move, pairs in ((True, s.moves), (False, s.ticks)):
            if type(pairs) is not tuple:
                raise ValueError("mutable row")
            prev = -1
            for pair in pairs:
                if type(pair) is not tuple or len(pair) != 2:
                    raise ValueError("bad pair")
                i, a = pair
                prev = _int(i, prev + 1, v - 1)
                if is_move:
                    _int(a, -1, num_states - 1)
                    if i == eos or a == s.other:
                        raise ValueError("EOS must use end; omit redundant moves")
                else:
                    _int(a, -RBA_CAP, RBA_CAP)
                    if a == 0 or p.lane in ("S", "R"):
                        raise ValueError("zero tick or score on hard lane")


validate = rba_validate


def _compile(
    policies: list[RBAPolicy],
    v: int,
    eos: int,
    max_states: int,
    max_edges: int,
) -> Tuple[tuple[RBARow, ...], int]:
    """Canonical BFS product construction + reverse-BFS shortest-to-EOS certification."""
    tables = tuple(
        tuple((s.other, s.end, dict(s.moves), dict(s.ticks)) for s in p.states)
        for p in policies
    )
    init = (0,) * len(tables)
    ids: dict[tuple[int, ...], int] = {init: 0}
    todo: list[tuple[int, ...]] = [init]
    raw: list[tuple[int, tuple[tuple[int, int, int], ...]]] = []
    rev: list[list[int]] = [[]]
    ends: list[int] = []
    used = 0

    for q, states in enumerate(todo):
        here = [t[i] for t, i in zip(tables, states)]
        ids_here: set[int] = {eos}
        for _, _, mv, dz in here:
            ids_here.update(mv)
            ids_here.update(dz)
        used += 1 + len(ids_here)
        if used > max_edges:
            raise RBARefuse("compiled edge cap")

        def follow(tok: int | None) -> int:
            if tok == eos:
                if sum(1 for x in here if not x[1]) == 0:
                    ends.append(q)
                    return -2
                return -1
            nxt = tuple(mv.get(tok, default) for default, _, mv, _ in here)  # type: ignore[arg-type]
            if nxt.count(-1) > 0:
                return -1
            if nxt not in ids:
                if len(todo) >= max_states:
                    raise RBARefuse("product state cap")
                ids[nxt] = len(todo)
                todo.append(nxt)
                rev.append([])
            dest = ids[nxt]
            rev[dest].append(q)
            return dest

        default_dst = follow(None) if len(ids_here) < v else -1
        items = tuple(
            (i, follow(i), sum(r[3].get(i, 0) for r in here))
            for i in sorted(ids_here)
        )
        raw.append((default_dst, items))

    dist = [RBA_INF] * len(todo)
    queue: deque[int] = deque(ends)
    for q in ends:
        dist[q] = 1
    while queue:
        j = queue.popleft()
        for q in rev[j]:
            if dist[q] == RBA_INF:
                dist[q] = dist[j] + 1
                queue.append(q)

    def make_edge(j: int, z: int) -> RBAEdge:
        if j == -2:
            return RBAEdge(-1, 1, z)
        if j < 0 or dist[j] == RBA_INF:
            return RBAEdge(-1, RBA_INF, 0)
        return RBAEdge(j, dist[j] + 1, z)

    rows = tuple(
        RBARow(make_edge(d, 0), tuple((i, make_edge(j, z)) for i, j, z in items))
        for d, items in raw
    )
    return rows, dist[0]


def _bind_validated(
    live: tuple[RBAPolicy, ...],
    ctx: RBAContext,
    v: int,
    eos: int,
    budget: int,
    max_states: int,
    max_edges: int,
) -> RBAProgram:
    if type(ctx) is not RBAContext:
        raise ValueError("immutable Context required")
    _text(ctx.tenant)
    _tags(ctx.tags)
    _int(budget, 1, RBA_INF - 1)

    active = [
        p
        for p in live
        if (p.tenant is None or p.tenant == ctx.tenant)
        and set(p.require).issubset(ctx.tags)
    ]
    if sum(1 for p in active if p.veto) > 0:
        raise RBARefuse("safety veto")

    hard = [p for p in active if p.lane in ("S", "R")]
    soft: list[RBAPolicy] = []
    scopes: dict[tuple[str, str], RBAPolicy] = {}
    for p in active:
        if p.lane in ("C", "F"):
            if p.scope is None:
                soft.append(p)
            else:
                key = (p.lane, p.scope)
                current = scopes.get(key)
                if current is None or (-p.priority, p.sid) < (-current.priority, current.sid):
                    scopes[key] = p
    soft.extend(scopes.values())

    safety = [p for p in hard if p.lane == "S"]

    def build(ps: list[RBAPolicy]) -> Tuple[tuple[RBARow, ...], int]:
        return _compile(sorted(ps, key=lambda x: x.sid), v, eos, max_states, max_edges)

    rows, need = build(safety)
    if need > budget:
        raise RBARefuse("safety conflict")
    if len(hard) > len(safety):
        rows, need = build(hard)
        if need > budget:
            raise RBARefuse("regulatory conflict")

    mode = "mandatory"
    if soft:
        try:
            richer, cost = build(hard + soft)
        except RBARefuse:
            mode = "optional-bundle-suppressed"
        else:
            if cost <= budget:
                rows, need, mode = richer, cost, "full"
            else:
                mode = "optional-bundle-suppressed"

    # Digest includes the complete live survivor IR, even currently shadowed alternatives.
    wire = json.dumps(
        [
            "D03.1",
            v,
            eos,
            budget,
            asdict(ctx),
            mode,
            [asdict(p) for p in sorted(live, key=lambda p: p.sid)],
        ],
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return RBAProgram(rows, need, mode, sha256(wire.encode("ascii")).hexdigest())


def rba_bind(
    live: Iterable[RBAPolicy],
    ctx: RBAContext,
    v: int,
    eos: int,
    budget: int,
    max_states: int = 8192,
    max_edges: int = 262144,
) -> RBAProgram:
    """Bind a collection of policies against `ctx` and `budget` into an order-invariant `RBAProgram`."""
    _int(v, 1, RBA_INF - 1)
    _int(eos, 0, v - 1)
    _int(max_states, 1, RBA_INF - 2)
    _int(max_edges, 2, RBA_INF - 1)
    live_tuple = tuple(live)
    if len(live_tuple) > 64:
        raise RBARefuse("64 per shard")
    seen_sids: set[str] = set()
    for p in live_tuple:
        rba_validate(p, v, eos)
        if p.sid in seen_sids:
            raise ValueError("duplicate policy sid")
        seen_sids.add(p.sid)
    return _bind_validated(live_tuple, ctx, v, eos, budget, max_states, max_edges)


bind = rba_bind


def rba_rne32(word: int, z: int) -> int:
    """Raw finite binary32 word plus signed Q12 integer `z`, one exact IEEE-754 RN-even.

    Performs zero floating-point arithmetic. Exact over the contract domain
    `|base| <= 2^49` (`(word & 0x7FFFFFFF) <= (176 << 23)`) and `|z| <= 2^62 - 1`.
    """
    _int(word, 0, RBA_INF)
    _int(z, -RBA_LIMIT, RBA_LIMIT)
    if (word & 0x7FFFFFFF) > (176 << 23):
        raise RBARefuse("base out of range or nonfinite")
    if not z:
        return word
    exp = (word >> 23) & 255
    mag = word & 0x7FFFFF
    if exp:
        mag = (mag | 0x800000) << (exp - 1)
    n = (-mag if (word >> 31) else mag) + (z << 137)
    sign = 0x80000000 if n < 0 else 0
    n = abs(n)
    if n < (1 << 24):
        return sign | n
    shift = n.bit_length() - 24
    q, r = divmod(n, 1 << shift)
    mid = 1 << (shift - 1)
    q += int(r > mid or (r == mid and (q & 1)))
    return sign | ((shift << 23) + q)


rne32 = rba_rne32


def _key(word: int) -> int:
    if (word & 0x7FFFFFFF) > 0x7F800000:
        return 0
    if word == 0x80000000:
        word = 0
    return word ^ (0xFFFFFFFF if (word >> 31) else 0x80000000)


def _check_base(base: np.ndarray, v: int) -> None:
    if (
        type(base) is not np.ndarray
        or base.dtype != np.float32
        or base.shape != (v,)
        or not base.flags.c_contiguous
    ):
        raise ValueError("one contiguous float32 vector required")
    # Full reference validation. Production may fold these checks into the base producer.
    if not (float(base.min()) >= -RBA_BASE and float(base.max()) <= RBA_BASE):
        raise RBARefuse("base out of range or nonfinite")


def _select_checked(row: RBARow, budget: int, base: np.ndarray) -> tuple[int, int]:
    """Read-only oracle assuming `base` and `budget` have been contract-checked."""
    words = base.view(np.uint32)
    best, winner, nxt = -1, -1, -1

    def consider(i: int, edge: RBAEdge) -> None:
        nonlocal best, winner, nxt
        w = rba_rne32(int(words[i]), edge.z)
        value = (_key(w) << 32) | (RBA_INF - i)
        if value > best:
            best, winner, nxt = value, i, edge.dst

    def consider_gap(lo: int, hi: int) -> None:
        if row.other.z == 0:
            consider(lo + int(base[lo:hi].argmax()), row.other)
        else:
            # Non-zero default shift can collapse distinct base logits under RNE32; scan for smallest-index tie (`W2-09-S04-F10`).
            for idx in range(lo, hi):
                consider(idx, row.other)

    first = 0
    default = row.other.need <= budget
    for i, e in row.items:
        if default and first < i:
            consider_gap(first, i)
        if e.need <= budget:
            consider(i, e)
        first = i + 1
    if default and first < base.size:
        consider_gap(first, base.size)
    if winner < 0:
        raise RBARefuse("empty candidate set")
    return winner, nxt


def rba_select(row: RBARow, budget: int, base: np.ndarray) -> tuple[int, int]:
    """Read-only exact token selector over a compiled `RBARow` without V-sized scratch."""
    if type(row) is not RBARow:
        raise ValueError("RBARow required")
    _int(budget, 1, RBA_INF - 1)
    if type(base) is not np.ndarray or base.ndim != 1 or base.size < 1:
        raise ValueError("one contiguous float32 vector required")
    _check_base(base, int(base.size))
    prev = -1
    for i, _ in row.items:
        prev = _int(i, prev + 1, int(base.size) - 1)
    return _select_checked(row, budget, base)


select = rba_select


def rba_compile_flat_tables(
    program: RBAProgram,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower an `RBAProgram` into read-only contiguous flat tables `(rows_u32, edges_u32, ticks_i64)`.

    Layout matches `d03_native.c` (`d03_prepare`) and `d03_cuda.cu` (`d03_prepare_gpu` /
    `d03_finish_gpu`):
      - `rows_u32`: shape `(Q, 4)`, dtype `<u4` — `[first, count, default_dst & 0xFFFFFFFF, default_need]`
      - `edges_u32`: shape `(M, 4)`, dtype `<u4` — `[token, dst & 0xFFFFFFFF, need, 0]`
      - `ticks_i64`: shape `(M,)`, dtype `<i8` — signed Q12 tick deltas `e.z`
    """
    if type(program) is not RBAProgram:
        raise ValueError("RBAProgram required")
    offsets: list[tuple[int, int, int, int]] = []
    items: list[tuple[int, int, int, int]] = []
    ticks: list[int] = []
    for row in program.rows:
        offsets.append(
            (len(items), len(row.items), row.other.dst & RBA_INF, row.other.need)
        )
        for i, e in row.items:
            items.append((i, e.dst & RBA_INF, e.need, 0))
            ticks.append(e.z)

    rows_u32 = (
        np.ascontiguousarray(np.asarray(offsets, dtype="<u4"))
        if offsets
        else np.empty((0, 4), dtype="<u4")
    )
    edges_u32 = (
        np.ascontiguousarray(np.asarray(items, dtype="<u4"))
        if items
        else np.empty((0, 4), dtype="<u4")
    )
    ticks_i64 = (
        np.ascontiguousarray(np.asarray(ticks, dtype="<i8"))
        if ticks
        else np.empty((0,), dtype="<i8")
    )
    for arr in (rows_u32, edges_u32, ticks_i64):
        arr.flags.writeable = False
    return rows_u32, edges_u32, ticks_i64


pack = rba_compile_flat_tables


def load_native_rba_lib(dll_path: Union[str, os.PathLike[str]]) -> ct.CDLL:
    """Load a locally compiled `d03_native.c` shared library with validated C99 ABI prototypes."""
    path_str = os.fspath(dll_path)
    if type(path_str) is not str or not path_str:
        raise ValueError("dll_path must be a nonempty path")
    lib = ct.CDLL(path_str)
    lib.d03_round.argtypes = [ct.c_uint32, ct.c_int64]
    lib.d03_round.restype = ct.c_uint32
    lib.d03_prepare.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_uint32,
        ct.c_void_p,
    ]
    lib.d03_prepare.restype = ct.c_uint64
    return lib


class SparseExactBank:
    """Opt-in multi-token sparse P-lane bank backed by Jubilee's real `CStarTwoPhaseSemilattice`."""

    def __init__(
        self,
        vocab_size: int,
        eos: int,
        *,
        cstar: CStarTwoPhaseSemilattice | None = None,
        max_states: int = 8192,
        max_edges: int = 262144,
    ) -> None:
        self.v = _int(vocab_size, 1, RBA_INF - 1)
        self.eos = _int(eos, 0, self.v - 1)
        self.max_states = _int(max_states, 1, RBA_INF - 2)
        self.max_edges = _int(max_edges, 2, RBA_INF - 1)
        self.cstar = CStarTwoPhaseSemilattice() if cstar is None else cstar
        if not isinstance(self.cstar, CStarTwoPhaseSemilattice):
            raise ValueError("CStarTwoPhaseSemilattice required")
        self._bank: dict[str, RBAPolicy] = {}
        self._lock = RLock()

    def _sync(self) -> None:
        for sid, p in tuple(self._bank.items()):
            role = p.role if p.role is not None else "skill_role:" + sid
            if (
                not self.cstar.is_live(sid)
                or self.cstar.is_role_tombstoned(role)
                or self.cstar.get_role_owner(role) != sid
            ):
                del self._bank[sid]

    def live_policies(self) -> tuple[RBAPolicy, ...]:
        """Return a canonical tuple of currently live enrolled policies."""
        with self._lock, self.cstar._lock:
            self._sync()
            return tuple(sorted(self._bank.values(), key=lambda p: p.sid))

    def enroll(self, p: RBAPolicy) -> bool:
        """Validate and atomically enroll `p` under sticky `C*` role-ownership semantics."""
        rba_validate(p, self.v, self.eos)
        with self._lock, self.cstar._lock:
            self._sync()
            if len(self._bank) >= 64:
                raise RBARefuse("64 per shard")
            if p.sid in self._bank:
                return False
            ok, _ = self.cstar.enroll(p.sid, role_key=p.role)
            if ok:
                self._bank[p.sid] = p
            return ok

    def hot_excise(self, sid: str) -> bool:
        """Permanently tombstone `sid` and its owned role in `C*` and evict from the live bank."""
        _text(sid)
        with self._lock, self.cstar._lock:
            self._sync()
            self.cstar.excise(sid)
            return self._bank.pop(sid, None) is not None

    def start(self, ctx: RBAContext, budget: int) -> RBASession:
        """Snapshot live policies under a `C*` revision fence and open a sequential session."""
        with self._lock, self.cstar._lock:
            self._sync()
            rev = self.cstar.revision
            live = tuple(self._bank.values())
        program = _bind_validated(
            live, ctx, self.v, self.eos, budget, self.max_states, self.max_edges
        )
        with self.cstar._lock:
            if rev != self.cstar.revision:
                raise RBAStale("restart after update")
            return RBASession(self, program, rev, budget)


class RBASession:
    """One sequential provisional token stream fenced to a single `C*` revision.

    Any failed step or concurrent `C*` revision bump permanently aborts the stream
    and discards all provisional tokens.
    """

    def __init__(
        self,
        owner: SparseExactBank,
        program: RBAProgram,
        rev: int,
        budget: int,
    ) -> None:
        self.owner = owner
        self.program = program
        self._rev = rev
        self._q = 0
        self._left = budget
        self._out: list[int] = []
        self._aborted = False
        self._published = False
        self._lock = RLock()

    def _fence(self) -> None:
        if self._aborted or self._published or self._rev != self.owner.cstar.revision:
            self._aborted = True
            self._out.clear()
            raise RBAStale("closed or stale stream")

    def step(self, base: np.ndarray) -> int:
        """Select the next provisional token without mutating `base`."""
        return self._step(base, None)

    def step_owned(self, base: np.ndarray, native: RBANativeRows) -> int:
        """Select the next provisional token using a trusted native C99 table and disposable buffer."""
        with self._lock:
            self._fence()
            if type(native) is not RBANativeRows or native._program is not self.program:
                self._aborted = True
                self._out.clear()
                raise ValueError("wrong compiled table")
            return self._step(base, native)

    def _step(self, base: np.ndarray, native: RBANativeRows | None) -> int:
        with self._lock:
            self._fence()
            try:
                if self._q == -1:
                    raise RBARefuse("already terminated")
                _check_base(base, self.owner.v)
                if native is None:
                    tok, dst = _select_checked(self.program.rows[self._q], self._left, base)
                else:
                    tok, dst = native._choose(self._q, self._left, base)
                with self.owner.cstar._lock:
                    self._fence()
                    self._left -= 1
                    self._q = dst
                    self._out.append(tok)
                    return tok
            except BaseException:
                self._aborted = True
                self._out.clear()
                raise

    def publish(self) -> tuple[int, ...]:
        """Atomically re-verify the `C*` revision fence and release the completed token sequence."""
        with self._lock, self.owner.cstar._lock:
            self._fence()
            if self._q != -1:
                raise RBARefuse("incomplete stream")
            result = tuple(self._out)
            self._published = True
            return result


Session = RBASession


class RBANativeRows:
    """Explicit trusted C99 ABI binding for a bank-issued `RBAProgram`."""

    def __init__(
        self,
        session: RBASession,
        library: Union[str, os.PathLike[str], ct.CDLL],
    ) -> None:
        if type(session) is not RBASession:
            raise ValueError("RBASession required")
        self._program = session.program
        self._h, self._e, self._z = rba_compile_flat_tables(self._program)
        self._hp, self._ep, self._zp = (
            a.ctypes.data for a in (self._h, self._e, self._z)
        )
        if isinstance(library, ct.CDLL):
            lib = library
            lib.d03_prepare.argtypes = [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_void_p,
                ct.c_uint32,
                ct.c_void_p,
            ]
            lib.d03_prepare.restype = ct.c_uint64
        else:
            lib = load_native_rba_lib(library)
        self._lib = lib
        self._f = lib.d03_prepare

    def _choose(self, q: int, budget: int, base: np.ndarray) -> tuple[int, int]:
        if not (base.flags.owndata and base.flags.writeable and base.flags.aligned):
            raise ValueError("disposable aligned buffer required")
        if base.dtype != np.float32 or base.ndim != 1:
            raise ValueError("1D float32 base buffer required")
        if base.size and (not bool(np.all(np.isfinite(base))) or float(np.max(np.abs(base))) > RBA_BASE):
            raise ValueError("base logits must be finite with |base| <= 2^49")
        row = self._program.rows[q]
        key = self._f(self._hp + 16 * q, self._ep, self._zp, budget, base.ctypes.data)
        if row.other.need <= budget:
            i = int(base.argmax())
        elif key:
            i = ~key & RBA_INF
        else:
            raise RBARefuse("empty native candidate set")
        if i >= base.size:
            raise RBARefuse("bad native id")
        edge = row.get(i)
        if edge.need > budget:
            raise RBARefuse("blocked native result")
        return i, edge.dst


NativeRows = RBANativeRows


__all__ = [
    "RBA_LIMIT",
    "RBA_CAP",
    "RBA_INF",
    "RBA_BASE",
    "LIMIT",
    "CAP",
    "INF",
    "BASE",
    "RBARefuse",
    "RBAStale",
    "Refuse",
    "Stale",
    "RBAContext",
    "RBAState",
    "RBAPolicy",
    "RBAEdge",
    "RBARow",
    "RBAProgram",
    "Context",
    "State",
    "Policy",
    "Edge",
    "Row",
    "Program",
    "SparseExactBank",
    "RBASession",
    "Session",
    "RBANativeRows",
    "NativeRows",
    "rba_validate",
    "validate",
    "rba_bind",
    "bind",
    "rba_rne32",
    "rne32",
    "rba_select",
    "select",
    "rba_compile_flat_tables",
    "pack",
    "load_native_rba_lib",
]
