"""[ANALYTICAL_REFERENCE_MODEL — NOT PRODUCTION HARDWARE/RUNTIME]

Jubilee AI v4.0 — Analytical Reference Model for Sub-Linear Causal Unlearning, Logarithmic Boundary
Cache, Trace-Free Chip Rollback, Finite Healing & Bit-Exact 20-Byte Causal Fork.

Scope notice: Pure-Python analytical reference/simulation model mirroring the Lean 4.36.0 theorems
below; not a production hardware/chip runtime.

Pure NumPy + standard library (zero `assert` statements).
Directly mirrors the formally verified Lean 4.36.0 theorems in:
  - `lean/DotBoundaryCache.lean` (`V4-M32`)
  - `lean/RevocableAvalanche.lean` (`V4-M11`)
  - `lean/FiniteHealingVerified.lean` (`V4-M19`)
  - `lean/BitExactCausalFork.lean` (`V4-M40`)
  - `lean/CounterfactualRecall.lean` (`V4-M47`)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import hashlib
import struct
import threading
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _require_int(val: object, name: str) -> int:
    if isinstance(val, (bool, Enum)) or not isinstance(val, int):
        # Accept NumPy integer scalars cleanly by converting to unbounded Python int (rejecting bools/enums/floats, B01-10!)
        if type(val).__module__ == "numpy" and hasattr(val, "item") and not isinstance(val, Enum):
            unboxed = val.item()
            if isinstance(unboxed, int) and not isinstance(unboxed, bool):
                return unboxed
        raise ValueError(f"{name} must be an integer, got {val!r}")
    return int(val)


# ============================================================================
# 1. Logarithmic 2-Bit Binary Boundary Cache (`V4-M32` / DotBoundaryCache.lean)
# ============================================================================


@dataclass(frozen=True)
class BoundarySummary:
    """Two-bit canonical binary boundary map `f : {0,1} -> {0,1}` (`V4-M32`)."""

    out0: int  # image of 0 in {0, 1}
    out1: int  # image of 1 in {0, 1}

    def __post_init__(self) -> None:
        o0 = _require_int(self.out0, "out0")
        o1 = _require_int(self.out1, "out1")
        _require(o0 in (0, 1) and o1 in (0, 1), "BoundarySummary bits must be 0 or 1")
        object.__setattr__(self, "out0", o0)
        object.__setattr__(self, "out1", o1)

    def apply(self, bit: int) -> int:
        b = _require_int(bit, "bit")
        _require(b in (0, 1), "bit must be 0 or 1")
        return self.out1 if b == 1 else self.out0

    def compose(self, right: "BoundarySummary") -> "BoundarySummary":
        """Canonical associative composition `(right o self)(b) = right(self(b))`."""
        _require(isinstance(right, BoundarySummary), "right must be a BoundarySummary")
        return BoundarySummary(out0=right.apply(self.out0), out1=right.apply(self.out1))

    def to_two_bits(self) -> int:
        return (self.out0 << 1) | self.out1


class BinaryBoundaryCache:
    """Segment-tree cache over `2^h` binary gates (`V4-M32`).

    A point edit/deletion rewrites exactly `h + 1` records (logarithmic) and answers
    root first-bit queries in `O(1)` even when all `2^h` explicit prefix outputs change!
    """

    def __init__(self, height: int, leaves: Optional[Sequence[BoundarySummary]] = None) -> None:
        h_int = _require_int(height, "height")
        _require(0 <= h_int <= 20, "invalid height")
        self.height = h_int
        self.size = 1 << h_int
        ident = BoundarySummary(0, 1)
        if leaves is None:
            init_leaves = [ident] * self.size
        else:
            init_leaves = list(leaves)
            _require(len(init_leaves) == self.size, f"expected {self.size} leaves")
            for lf in init_leaves:
                _require(isinstance(lf, BoundarySummary), "all leaves must be BoundarySummary instances")
        self._tree: List[BoundarySummary] = [ident] * (2 * self.size)
        for i, leaf in enumerate(init_leaves):
            self._tree[self.size + i] = leaf
        for idx in range(self.size - 1, 0, -1):
            self._tree[idx] = self._tree[2 * idx].compose(self._tree[2 * idx + 1])
        self._lock = threading.RLock()

    def point_update(self, index: int, summary: BoundarySummary) -> int:
        """Atomically update leaf `index`; returns exact number of cache records rewritten (`height + 1`, B01-08)."""
        idx_i = _require_int(index, "index")
        _require(0 <= idx_i < self.size, "leaf index out of range")
        _require(isinstance(summary, BoundarySummary), "summary must be a BoundarySummary (B01-08)")
        with self._lock:
            pos = self.size + idx_i
            staged: List[Tuple[int, BoundarySummary]] = [(pos, summary)]
            cur_val = summary
            p = pos
            while p > 1:
                parent = p >> 1
                if (p & 1) == 0:
                    new_parent = cur_val.compose(self._tree[p + 1])
                else:
                    new_parent = self._tree[p - 1].compose(cur_val)
                staged.append((parent, new_parent))
                cur_val = new_parent
                p = parent
            for node_idx, node_val in staged:
                self._tree[node_idx] = node_val
            return len(staged)

    def excise_site(self, index: int) -> int:
        """Excise site `index` to identity map in `height + 1` cache rewrites."""
        return self.point_update(index, BoundarySummary(0, 1))

    def query_root(self, init_bit: int = 0) -> int:
        with self._lock:
            return self._tree[1].apply(init_bit)

    def digest(self) -> str:
        with self._lock:
            raw = bytes(node.to_two_bits() for node in self._tree[1:])
        return hashlib.sha256(raw).hexdigest()


# ============================================================================
# 2. Trace-Free Dissipative Chip-Firing Rollback (`V4-M11` / RevocableAvalanche)
# ============================================================================


@dataclass(frozen=True)
class ChipRollbackResult:
    """Verified trace-free cold odometer recovery on a dissipative chip network."""

    cold_odometer: Tuple[int, ...]
    rollback_bound: Tuple[int, ...]
    start_odometer: Tuple[int, ...]
    forward_firings: int
    bound_sum: int
    exact_match: bool


class DissipativeChipRollback:
    """Exact trace-free unlearning on a dissipative directed chip network (`V4-M11`).

    Each non-sink vertex `v` has out-degree `deg[v]` and fires whenever `chips[v] >= deg[v]`,
    sending 1 chip along each outgoing edge (edges to sink dissipate).
    """

    def __init__(self, num_vertices: int, edges: Sequence[Tuple[int, Optional[int]]]) -> None:
        nv = _require_int(num_vertices, "num_vertices")
        _require(nv >= 1, "num_vertices must be >= 1")
        self.n = nv
        self.out_edges: List[List[Optional[int]]] = [[] for _ in range(self.n)]
        for u_raw, v_raw in edges:
            u = _require_int(u_raw, "edge_src")
            v = None if v_raw is None else _require_int(v_raw, "edge_dst")
            _require(0 <= u < self.n, "source out of range")
            _require(v is None or (0 <= v < self.n), "dest out of range")
            self.out_edges[u].append(v)
        self.deg = [len(self.out_edges[u]) for u in range(self.n)]
        _require(all(d >= 1 for d in self.deg), "every non-sink vertex must have out-degree >= 1")

    def stabilize(
        self,
        chips: Sequence[int],
        init_odometer: Optional[Sequence[int]] = None,
        max_steps: int = 100_000,
    ) -> Tuple[Tuple[int, ...], int]:
        """Run forward chip-firing from `init_odometer` (default 0); returns `(odometer, firings)`."""
        ms = _require_int(max_steps, "max_steps")
        _require(ms >= 1, "max_steps must be >= 1")
        _require(len(chips) == self.n, "chips length mismatch")
        c = [_require_int(x, f"chips[{i}]") for i, x in enumerate(chips)]
        _require(all(x >= 0 for x in c), "chips must be non-negative")
        if init_odometer is None:
            u = [0] * self.n
        else:
            _require(len(init_odometer) == self.n, "init_odometer length mismatch")
            u = [_require_int(x, f"init_odometer[{i}]") for i, x in enumerate(init_odometer)]
            _require(all(x >= 0 for x in u), "invalid init_odometer")
        for v in range(self.n):
            if u[v] > 0:
                c[v] -= u[v] * self.deg[v]
                for dst in self.out_edges[v]:
                    if dst is not None:
                        c[dst] += u[v]
        firings = 0
        while True:
            fired = False
            for v in range(self.n):
                if c[v] >= self.deg[v]:
                    c[v] -= self.deg[v]
                    for dst in self.out_edges[v]:
                        if dst is not None:
                            c[dst] += 1
                    u[v] += 1
                    firings += 1
                    fired = True
                    _require(firings <= ms, "network is not dissipative (exceeded max_steps)")
            if not fired:
                break
        return tuple(u), firings

    def compute_rollback_bound(self, deleted_chips: Sequence[int]) -> Tuple[int, ...]:
        """Compute `B(q) = u(d - 1 + q)` — attained componentwise max rollback over all survivors."""
        _require(len(deleted_chips) == self.n, "deleted_chips length mismatch")
        del_c = [_require_int(x, f"deleted_chips[{v}]") for v, x in enumerate(deleted_chips)]
        _require(all(x >= 0 for x in del_c), "deleted_chips must be non-negative")
        inp = [self.deg[v] - 1 + del_c[v] for v in range(self.n)]
        bound_u, _ = self.stabilize(inp)
        return bound_u

    def recover_after_excision(
        self,
        hot_odometer: Sequence[int],
        survivor_chips: Sequence[int],
        deleted_chips: Sequence[int],
    ) -> ChipRollbackResult:
        """Jump directly to `(U - B(q))_+` and stabilize forward — zero trace stored!"""
        _require(len(hot_odometer) == self.n, "hot_odometer length mismatch")
        hot_u = [_require_int(x, f"hot_odometer[{v}]") for v, x in enumerate(hot_odometer)]
        _require(all(x >= 0 for x in hot_u), "hot_odometer must be non-negative")
        bound = self.compute_rollback_bound(deleted_chips)
        start = tuple(max(0, hot_u[v] - bound[v]) for v in range(self.n))
        recovered, firings = self.stabilize(survivor_chips, init_odometer=start)
        cold_ref, _ = self.stabilize(survivor_chips)
        return ChipRollbackResult(
            cold_odometer=recovered,
            rollback_bound=bound,
            start_odometer=start,
            forward_firings=firings,
            bound_sum=sum(bound),
            exact_match=(recovered == cold_ref and firings <= sum(bound)),
        )


# ============================================================================
# 3. Sharp Finite Healing Delay Classifier (`V4-M19` / FiniteHealingVerified)
# ============================================================================


@dataclass(frozen=True)
class HealingAnalysis:
    """Exact sharp healing delay or reachable unequal-pair cycle witness (`V4-M19`)."""

    is_finite: bool
    sharp_delay: Optional[int]
    cycle_witness: Optional[Tuple[Tuple[int, int], ...]]
    max_states_cap: int


def analyze_finite_healing(
    num_states: int,
    alphabet: Sequence[int],
    transition: Callable[[int, int], int],
    start_pairs: Sequence[Tuple[int, int]],
) -> HealingAnalysis:
    """Decide whether post-edit unequal pairs heal in finite steps (`<= max(0, n - 1)`).

    Returns exact longest live unequal-pair vertex count if DAG, or a concrete cycle witness.
    Validates all state coordinates in `[0, num_states)` (B01-12) and uses an explicit iterative
    DFS stack so arbitrarily long chains never exhaust Python recursion (B01-13).
    """
    n_states = _require_int(num_states, "num_states")
    _require(n_states >= 1, "num_states must be >= 1")
    validated_starts: List[Tuple[int, int]] = []
    for pair in start_pairs:
        _require(isinstance(pair, (tuple, list)) and len(pair) == 2, "start_pairs must contain 2-tuples")
        a_i = _require_int(pair[0], "start_pair[0]")
        b_i = _require_int(pair[1], "start_pair[1]")
        _require(0 <= a_i < n_states and 0 <= b_i < n_states, f"start pair ({a_i}, {b_i}) outside [0, {n_states})")
        if a_i != b_i:
            validated_starts.append((a_i, b_i))
    off_starts = sorted(set(validated_starts))
    if not off_starts:
        return HealingAnalysis(is_finite=True, sharp_delay=0, cycle_witness=None, max_states_cap=max(0, n_states - 1))

    # Build reachable off-diagonal product graph with strict [0, num_states) transition validation (B01-12)
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    q: deque[Tuple[int, int]] = deque(off_starts)
    visited = set(off_starts)
    while q:
        a, b = q.popleft()
        nxt_list: List[Tuple[int, int]] = []
        for sym in alphabet:
            na = _require_int(transition(a, sym), "transition(a, sym)")
            nb = _require_int(transition(b, sym), "transition(b, sym)")
            _require(0 <= na < n_states and 0 <= nb < n_states, f"transition output ({na}, {nb}) outside [0, {n_states})")
            if na != nb:
                pair = (na, nb)
                nxt_list.append(pair)
                if pair not in visited:
                    visited.add(pair)
                    q.append(pair)
        adj[(a, b)] = sorted(set(nxt_list))

    # Explicit iterative DFS cycle detection + longest-path DP on DAG (zero RecursionError, B01-13!)
    color: Dict[Tuple[int, int], int] = {node: 0 for node in visited}
    memo: Dict[Tuple[int, int], int] = {}
    max_len = 0
    for st in off_starts:
        if color[st] == 0:
            path_stack: List[Tuple[int, int]] = [st]
            frame_stack: List[Tuple[Tuple[int, int], int]] = [(st, 0)]
            color[st] = 1
            while frame_stack:
                u, idx = frame_stack[-1]
                nbrs = adj[u]
                if idx < len(nbrs):
                    frame_stack[-1] = (u, idx + 1)
                    v = nbrs[idx]
                    if color[v] == 1:
                        pos = path_stack.index(v)
                        cycle_w = tuple(path_stack[pos:] + [v])
                        return HealingAnalysis(
                            is_finite=False,
                            sharp_delay=None,
                            cycle_witness=cycle_w,
                            max_states_cap=max(0, n_states - 1),
                        )
                    if color[v] == 0:
                        color[v] = 1
                        path_stack.append(v)
                        frame_stack.append((v, 0))
                else:
                    frame_stack.pop()
                    path_stack.pop()
                    best = 1
                    for v in nbrs:
                        best = max(best, 1 + memo[v])
                    memo[u] = best
                    color[u] = 2
        max_len = max(max_len, memo[st])

    return HealingAnalysis(
        is_finite=True,
        sharp_delay=int(max_len),
        cycle_witness=None,
        max_states_cap=max(0, n_states - 1),
    )


# ============================================================================
# 4. Bit-Exact 20-Byte Causal Fork Interface (`V4-M40` / BitExactCausalFork)
# ============================================================================


class CausalFork20BRecord:
    """Commutative schedule-invariant 20-byte additive fork summary (companion to `V4-M40`).

    Note (`B01-11`): this record implements an associative, commutative additive summary whose
    20-byte serialization enforces 16-bit guarded residues and unsigned accumulators; for the
    non-commutative ordered tap/residue fork of `lean/BitExactCausalFork.lean`, see
    `OrderedCausalForkM40`.
    All fields are normalized to unbounded Python `int` on construction (preventing fixed-width
    NumPy wraparound, `B01-10`), and `merge()` accumulates `_raw_residue` wide so rebracketing
    never fails on cancellation trees (`B01-09`); reading `.guarded_residue` and calling
    `to_bytes20()` both enforce exact signed int16 bounds `[-32768, 32767]`.
    """

    __slots__ = ("_has_payload", "_count", "_raw_residue", "_register_u32", "_code_sum_u64")

    def __init__(
        self,
        has_payload: int,
        count: int,
        guarded_residue: int,
        register_u32: int,
        code_sum_u64: int,
    ) -> None:
        hp = _require_int(has_payload, "has_payload")
        cnt = _require_int(count, "count")
        gres = _require_int(guarded_residue, "guarded_residue")
        reg = _require_int(register_u32, "register_u32")
        csum = _require_int(code_sum_u64, "code_sum_u64")
        _require(hp in (0, 1), "has_payload must be 0 or 1")
        _require(0 <= cnt <= 0xFFFFFFFF, "count overflows uint32")
        _require(0 <= reg <= 0xFFFFFFFF, "register_u32 overflows uint32")
        _require(0 <= csum <= 0xFFFFFFFFFFFFFFFF, "code_sum_u64 overflows uint64")
        if hp == 0:
            _require(
                cnt == 0 and gres == 0 and reg == 0 and csum == 0,
                "corrupt empty CausalFork20BRecord: has_payload=0 requires all payload fields to be 0",
            )
        object.__setattr__(self, "_has_payload", hp)
        object.__setattr__(self, "_count", cnt)
        object.__setattr__(self, "_raw_residue", gres)
        object.__setattr__(self, "_register_u32", reg)
        object.__setattr__(self, "_code_sum_u64", csum)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"CausalFork20BRecord is immutable (cannot set {name!r})")

    @property
    def has_payload(self) -> int:
        return self._has_payload

    @property
    def count(self) -> int:
        return self._count

    @property
    def raw_residue(self) -> int:
        return self._raw_residue

    @property
    def guarded_residue(self) -> int:
        if not (-32768 <= self._raw_residue <= 32767):
            raise OverflowError(
                f"guarded_residue {self._raw_residue} overflows signed int16 [-32768, 32767]"
            )
        return self._raw_residue

    @property
    def register_u32(self) -> int:
        return self._register_u32

    @property
    def code_sum_u64(self) -> int:
        return self._code_sum_u64

    def _key(self) -> Tuple[int, int, int, int, int]:
        return (
            self._has_payload,
            self._count,
            self._raw_residue,
            self._register_u32,
            self._code_sum_u64,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalFork20BRecord):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        return (
            f"CausalFork20BRecord(has_payload={self._has_payload}, count={self._count}, "
            f"guarded_residue={self._raw_residue}, register_u32={self._register_u32}, "
            f"code_sum_u64={self._code_sum_u64})"
        )

    def to_bytes20(self) -> bytes:
        _require(self._has_payload in (0, 1), "has_payload must be 0 or 1")
        _require(0 <= self._count <= 0xFFFFFFFF, "count overflows uint32")
        gres = self.guarded_residue
        _require(0 <= self._register_u32 <= 0xFFFFFFFF, "register_u32 overflows uint32")
        _require(0 <= self._code_sum_u64 <= 0xFFFFFFFFFFFFFFFF, "code_sum_u64 overflows uint64")
        # 1 + 1 (pad) + 2 + 4 + 4 + 8 = 20 bytes exact!
        return struct.pack(
            "<BBhIIQ",
            self._has_payload,
            0,
            gres,
            self._count,
            self._register_u32,
            self._code_sum_u64,
        )

    @classmethod
    def from_bytes20(cls, raw: bytes) -> "CausalFork20BRecord":
        _require(len(raw) == 20, "expected exactly 20 bytes")
        has_p, pad, gres, cnt, reg, csum = struct.unpack("<BBhIIQ", raw)
        _require(pad == 0 and has_p in (0, 1), "corrupt 20-byte causal fork header")
        return cls(
            has_payload=has_p,
            count=cnt,
            guarded_residue=gres,
            register_u32=reg,
            code_sum_u64=csum,
        )

    @classmethod
    def empty(cls) -> "CausalFork20BRecord":
        return cls(has_payload=0, count=0, guarded_residue=0, register_u32=0, code_sum_u64=0)

    @classmethod
    def leaf(cls, residue_i16: int, code_u32: int, reg_u32: int = 0) -> "CausalFork20BRecord":
        r_i = _require_int(residue_i16, "residue_i16")
        c_i = _require_int(code_u32, "code_u32")
        reg_i = _require_int(reg_u32, "reg_u32")
        _require(-32768 <= r_i <= 32767, "leaf residue overflows int16")
        _require(0 <= c_i <= 0xFFFFFFFF, "leaf code overflows uint32")
        _require(0 <= reg_i <= 0xFFFFFFFF, "leaf register overflows uint32")
        return cls(
            has_payload=1,
            count=1,
            guarded_residue=r_i,
            register_u32=reg_i,
            code_sum_u64=c_i,
        )

    def merge(self, right: "CausalFork20BRecord") -> "CausalFork20BRecord":
        """Associative schedule-invariant merge accumulating `_raw_residue` wide in Python int (`B01-09/10`)."""
        _require(isinstance(right, CausalFork20BRecord), "right must be a CausalFork20BRecord")
        new_res = self._raw_residue + right._raw_residue
        new_cnt = self._count + right._count
        _require(new_cnt <= 0xFFFFFFFF, "count uint32 overflow")
        new_csum = self._code_sum_u64 + right._code_sum_u64
        _require(new_csum <= 0xFFFFFFFFFFFFFFFF, "code_sum uint64 overflow")
        new_reg = (self._register_u32 + right._register_u32) & 0xFFFFFFFF
        return CausalFork20BRecord(
            has_payload=1 if (self._has_payload or right._has_payload) else 0,
            count=new_cnt,
            guarded_residue=new_res,
            register_u32=new_reg,
            code_sum_u64=new_csum,
        )


@dataclass(frozen=True)
class OrderedCausalForkM40:
    """Exact non-commutative ordered fork implementing `lean/BitExactCausalFork.lean:145-194` (`V4-M40`, `B01-11`, `W5-02-S07-F07`)."""

    MODULUS = 65521

    @classmethod
    def pay(cls, w: int) -> int:
        w_i = _require_int(w, "w")
        _require(w_i >= 0, "w must be non-negative")
        return 0 if w_i == 0 else ((w_i - 1) % 256) + 1

    @classmethod
    def tip(cls, w: int) -> Tuple[int, int, Tuple[int, int, int, int], int]:
        """Exact `M40.tip w = leafWith w (w * w % P)` -> `(first, n, regs, z)`."""
        w_i = _require_int(w, "w")
        _require(w_i >= 0, "w must be non-negative")
        k = 0 if w_i == 0 else (w_i - 1) // 256
        v = cls.pay(w_i)
        regs = (
            v if k == 0 else 0,
            v if k == 1 else 0,
            v if k == 2 else 0,
            v if k == 3 else 0,
        )
        n = 0 if w_i == 0 else 1
        z = (w_i * w_i) % cls.MODULUS
        return (w_i, n, regs, z)

    @classmethod
    def fork_state(
        cls,
        left_st: Tuple[int, int, Tuple[int, int, int, int], int],
        right_st: Tuple[int, int, Tuple[int, int, int, int], int],
    ) -> Tuple[int, int, Tuple[int, int, int, int], int]:
        """Exact `M40.fork l r` returning the resulting `State (first, n, regs, z)`."""
        l_first, l_n, l_regs, l_z = left_st
        r_first, r_n, r_regs, r_z = right_st
        p = cls.pay(r_first)
        u = 0 if p == 0 else l_regs[(p - 1) % 4]
        t = 0 if p == 0 else ((l_z + p) * (1 + u)) % cls.MODULUS
        n = l_n + r_n
        merged_regs = (
            r_regs[0] if r_regs[0] != 0 else l_regs[0],
            r_regs[1] if r_regs[1] != 0 else l_regs[1],
            r_regs[2] if r_regs[2] != 0 else l_regs[2],
            r_regs[3] if r_regs[3] != 0 else l_regs[3],
        )
        z = (l_z * l_z + (3 * r_z + (t + n))) % cls.MODULUS
        return (l_first, n, merged_regs, z)

    @classmethod
    def tap(cls, left: int, right: int) -> int:
        l_st = cls.tip(left)
        r_st = cls.tip(right)
        p = cls.pay(r_st[0])
        u = 0 if p == 0 else l_st[2][(p - 1) % 4]
        return 0 if p == 0 else ((l_st[3] + p) * (1 + u)) % cls.MODULUS

    @classmethod
    def fork_residue(cls, left: int, right: int) -> int:
        """Exact `(M40.fork (M40.tip left) (M40.tip right)).st.z` (`(103, 421) -> 65520`, `(0, 0) -> 0`)."""
        return cls.fork_state(cls.tip(left), cls.tip(right))[3]


# ============================================================================
# 5. Slice8 Counterfactual Recall Directory (`V4-M47` / CounterfactualRecall)
# ============================================================================


@dataclass(frozen=True)
class Slice8WalkResult:
    """Verified bounded-transaction counterfactual pointer walk (`V4-M47`, `B01-06`)."""

    terminal_value: Optional[int]
    visited_keys: Tuple[int, ...]
    read_transactions: int
    within_640_cap: bool
    status: str = "done"  # "done" | "missing" | "spent"


class Slice8CounterfactualDirectory:
    """Non-memoizing 8-bit separating-tag directory with exact counterfactual excision (`V4-M47`).

    Maintains `<= 256` keys over `<= 4096` slots; 8-bit separating tags guarantee every
    legal 32-step pointer walk completes within the strict `640` read-transaction deadline
    and matches cold replay bit-for-bit across arbitrary slot-excision masks.
    """

    MAX_KEYS = 256
    MAX_SLOTS = 4096
    READ_DEADLINE = 640
    MIN_VALUE_I64 = -(1 << 63)
    MAX_VALUE_I64 = (1 << 63) - 1

    def __init__(self, num_slots: int = 256) -> None:
        ns = _require_int(num_slots, "num_slots")
        _require(1 <= ns <= self.MAX_SLOTS, "num_slots must be in [1, 4096]")
        self.num_slots = ns
        self._slots: List[Optional[Tuple[int, int, Optional[int]]]] = [None] * self.num_slots
        # Per-key posting lists (sorted ascending by slot index) for O(1) latest-live lookup
        self._postings: Dict[int, List[int]] = {}
        self._live_mask: List[bool] = [False] * self.num_slots
        self._lock = threading.RLock()

    def _unlink_posting(self, slot: int, key: int) -> None:
        pl = self._postings.get(key)
        if pl is not None:
            if slot in pl:
                pl.remove(slot)
            if not pl:
                self._postings.pop(key, None)

    def write(self, slot: int, key: int, value: int, next_key: Optional[int] = None) -> None:
        s_i = _require_int(slot, "slot")
        k_i = _require_int(key, "key")
        v_i = _require_int(value, "value")
        nk_i = None if next_key is None else _require_int(next_key, "next_key")
        _require(0 <= s_i < self.num_slots, "slot out of range")
        _require(0 <= k_i < self.MAX_KEYS, "key must be in [0, 255] (8-bit separating tag)")
        _require(self.MIN_VALUE_I64 <= v_i <= self.MAX_VALUE_I64, "value outside signed int64 domain (B01-07)")
        if nk_i is not None:
            _require(0 <= nk_i < self.MAX_KEYS, "next_key out of range")
        with self._lock:
            # Unlink previous key posting on slot overwrite BEFORE publishing new record (B01-03!)
            if self._live_mask[s_i] and self._slots[s_i] is not None:
                old_k = self._slots[s_i][0]  # type: ignore[index]
                if old_k != k_i:
                    self._unlink_posting(s_i, old_k)
            self._slots[s_i] = (k_i, v_i, nk_i)
            self._live_mask[s_i] = True
            pl = self._postings.setdefault(k_i, [])
            if s_i not in pl:
                pl.append(s_i)
                pl.sort()

    def excise_slots(self, slots: Iterable[int]) -> int:
        """Atomically validate batch, excise slots, clear payload/buckets, and repair posting heads (`B01-04/05`)."""
        # Materialize, validate, and deduplicate complete batch BEFORE any mutation (B01-05!)
        seen: set[int] = set()
        validated: List[int] = []
        for s in slots:
            si = _require_int(s, "slot")
            if si not in seen:
                seen.add(si)
                validated.append(si)
        with self._lock:
            removed = 0
            for si in validated:
                if 0 <= si < self.num_slots and self._live_mask[si]:
                    self._live_mask[si] = False
                    rec = self._slots[si]
                    # Clear removed payload and empty posting bucket from memory (B01-04!)
                    self._slots[si] = None
                    if rec is not None:
                        self._unlink_posting(si, rec[0])
                    removed += 1
            return removed

    def walk(self, start_key: int, max_steps: int = 32) -> Slice8WalkResult:
        """Execute a bounded counterfactual pointer walk, distinguishing done / missing / spent (`V4-M47`, `B01-06`)."""
        sk = _require_int(start_key, "start_key")
        ms = _require_int(max_steps, "max_steps")
        _require(0 <= sk < self.MAX_KEYS, "start_key out of range")
        _require(1 <= ms <= 32, "max_steps must be in [1, 32]")
        with self._lock:
            reads = 0
            visited: List[int] = []
            cur: Optional[int] = sk
            last_val: Optional[int] = None
            status = "spent"
            for _ in range(ms):
                if cur is None:
                    status = "done"
                    break
                visited.append(cur)
                # 8-bit separating tag plane probe + directory head + slot record = <= 11 reads/step
                reads += 9
                pl = self._postings.get(cur, [])
                if not pl:
                    last_val = None
                    status = "missing"
                    break
                latest_slot = pl[-1]
                reads += 2
                rec = self._slots[latest_slot]
                _require(rec is not None and self._live_mask[latest_slot] and rec[0] == cur, "directory invariant broken")
                last_val = rec[1]  # type: ignore[index]
                cur = rec[2]       # type: ignore[index]
                if cur is None:
                    status = "done"
                    break
            if status != "done":
                last_val = None
            return Slice8WalkResult(
                terminal_value=last_val,
                visited_keys=tuple(visited),
                read_transactions=reads,
                within_640_cap=(reads <= self.READ_DEADLINE),
                status=status,
            )

    def cold_replay_walk(self, start_key: int, max_steps: int = 32) -> Tuple[Optional[int], Tuple[int, ...]]:
        """Independent cold linear-scan oracle over surviving slots (`M47.hot_eq_cold`, `B01-06`)."""
        sk = _require_int(start_key, "start_key")
        ms = _require_int(max_steps, "max_steps")
        _require(0 <= sk < self.MAX_KEYS, "start_key out of range")
        _require(1 <= ms <= 32, "max_steps must be in [1, 32]")
        with self._lock:
            visited: List[int] = []
            cur: Optional[int] = sk
            last_val: Optional[int] = None
            done = False
            for _ in range(ms):
                if cur is None:
                    done = True
                    break
                visited.append(cur)
                found: Optional[Tuple[int, int, Optional[int]]] = None
                for s in range(self.num_slots - 1, -1, -1):
                    if self._live_mask[s] and self._slots[s] is not None and self._slots[s][0] == cur:  # type: ignore[index]
                        found = self._slots[s]
                        break
                if found is None:
                    last_val = None
                    done = False
                    break
                last_val = found[1]
                cur = found[2]
                if cur is None:
                    done = True
                    break
            if not done:
                last_val = None
            return last_val, tuple(visited)

    def digest(self) -> str:
        with self._lock:
            h = hashlib.sha256()
            for s in range(self.num_slots):
                if self._live_mask[s] and self._slots[s] is not None:
                    k, v, nk = self._slots[s]  # type: ignore[misc]
                    # Full signed int64 value domain matching write() validation (B01-07!)
                    h.update(struct.pack("<iqqq", s, k, v, -1 if nk is None else nk))
            return h.hexdigest()
