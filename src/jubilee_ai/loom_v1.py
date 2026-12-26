"""Exact, pinned Windows x64, Linux x86_64 and Linux AArch64 Jubilee Loom v1.0 kernels. Loading is opt-in."""
from __future__ import annotations

import atexit
import ctypes as c
import hashlib
import hmac
import os
import platform
import shutil
import stat
import sys
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

_LOOM_POSIX_PRIV_LOCK = threading.Lock()
_LOOM_POSIX_PRIV_DIR: Path | None = None


def _cleanup_loom_posix_priv_dir() -> None:
    global _LOOM_POSIX_PRIV_DIR
    d = _LOOM_POSIX_PRIV_DIR
    _LOOM_POSIX_PRIV_DIR = None
    if d is not None:
        shutil.rmtree(str(d), ignore_errors=True)


atexit.register(_cleanup_loom_posix_priv_dir)


def _loom_posix_priv_dir() -> Path:
    global _LOOM_POSIX_PRIV_DIR
    with _LOOM_POSIX_PRIV_LOCK:
        if _LOOM_POSIX_PRIV_DIR is None or not _LOOM_POSIX_PRIV_DIR.is_dir():
            d = Path(tempfile.mkdtemp(prefix="jubilee_loom_priv_")).resolve(strict=True)
            os.chmod(str(d), 0o700)
            _LOOM_POSIX_PRIV_DIR = d
        return _LOOM_POSIX_PRIV_DIR

PINS = MappingProxyType({
    "oriel": (13312, "d5cdcb4787d651435982acfe20541e38d2083bf01add5fbb67613fe9ff134224"),
    "kestrel": (15360, "6f53b8c86fb7d8282a3a204fedb296b22e4c8885bb3efe43cfc966b145ad796b"),
    "avocet": (6144, "c21407bf7828dd4fac40152fcef6e4be0757fc93c582e2614cb02c3b8d2895bc"),
    "vespertil": (6144, "adc5cd3ed80194a4d0de42e73704bfe764c7eb27478ea3ff00cdb932df14ff72"),
    "brambling": (4608, "2029f4ba23e6db913c834ec942c9ffd43dbfae2e38a11c06d3f0fc2b8087048a"),
    "warpsong": (10240, "03298737b11e6fdbfc8382ad7ad0cccf4021028edf29c5a48bf2a7f2f3fba130"),
})
LINUX_X64_PINS = MappingProxyType({
    "oriel": (13096, "b5c32c045a0d726ae4f00fc585ea5eb64d8175251e5506439b825c10172673cd"),
    "kestrel": (14248, "c172c819a1aa496560f16c56cf17606ad38381fcd974060fad225415feea34b7"),
    "avocet": (6224, "fe293cd33d3bdf5fe68fbc871720b821c9fc2f1e3b16087613a551f9aa8a5af3"),
    "vespertil": (5968, "ca92cde4ec6af8c9ff24b5c29d368f140ef7485c321e99d08df1ea3b55e8b423"),
    "brambling": (4760, "c246d897bf4795527256d20ac72ec57105b7aa8dedecf4c897700adb40e25730"),
    "warpsong": (9784, "44fe3ddc439b7433b485102959abdaf3cee6ec11cb1fc98377c5e62f9fb3908c"),
})
LINUX_ARM64_PINS = MappingProxyType({
    "oriel": (9864, "147b8073b89c6df4fabf951bc1ee20e631753c6d136835a1a90eeea094548063"),
    "kestrel": (9648, "cff5a2b63c45895a4e637dda5b5a547da780ab7c51f30f5ae4bb00162706e35f"),
    "avocet": (5336, "d43a641f9965fe6c39a4d8d10457ee6dfba3dd0a73dd7ba18ecee9e48c021604"),
    "vespertil": (5576, "74e000f9b410160eb2d3d6df6e0784c204f550f41b256acb25b29fb07cc8e4d6"),
    "brambling": (4384, "84e7c8077d4529f038b77990105b41d69deeaaffdce392250f99ffe5d9d86ee3"),
    "warpsong": (7560, "8ed2dc3c87b2adf6d1fc89fe593de5c48cd8050580d7a5d1c7b4e52a5d1d0046"),
})
PLATFORM_PINS = MappingProxyType({
    "win_x64": PINS,
    "linux_x86_64": LINUX_X64_PINS,
    "linux_aarch64": LINUX_ARM64_PINS,
})
_PLATFORM_SUFFIX = MappingProxyType({
    "win_x64": ".dll",
    "linux_x86_64": ".so",
    "linux_aarch64": "_arm64.so",
})
_I, _U = c.c_int64, c.c_uint32
_P = c.POINTER(_I)
Bag = tuple[int, Sequence[int], Sequence[int]]
Edge = tuple[int, int, int]
Probe = tuple[int, int, int]
Ratio = Fraction | tuple[int, int] | int
Kernel = tuple[int, int, Sequence[int]]


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _integer(x: int, low: int, high: int) -> int:
    _check(type(x) is int and low <= x <= high, "integer out of domain")
    return x


def _words(xs: Sequence[int]) -> c.Array:
    if not all(type(x) is int and -(1 << 63) <= x < 1 << 63 for x in xs):
        raise ValueError("signed int64 lanes required")
    return (_I * len(xs))(*xs)


def current_platform_key() -> str:
    if c.sizeof(c.c_void_p) != 8:
        raise RuntimeError("Loom requires a 64-bit platform")
    mach = platform.machine().lower()
    if os.name == "nt":
        if mach in ("amd64", "x86_64", "x64"):
            return "win_x64"
        raise RuntimeError(f"Unsupported Windows Loom architecture: {mach}")
    if sys.platform.startswith("linux"):
        if mach in ("x86_64", "amd64"):
            return "linux_x86_64"
        if mach in ("aarch64", "arm64"):
            return "linux_aarch64"
        raise RuntimeError(f"Unsupported Linux Loom architecture: {mach}")
    raise RuntimeError(f"Unsupported Loom platform: {sys.platform}/{mach}")


def platform_pins(platform_key: str | None = None) -> Mapping[str, tuple[int, str]]:
    key = current_platform_key() if platform_key is None else platform_key
    if key not in PLATFORM_PINS:
        raise ValueError(f"unknown Loom platform: {key}")
    return PLATFORM_PINS[key]


def _load(directory: Path, name: str, *, platform_key: str | None = None) -> c.CDLL:
    key = current_platform_key() if platform_key is None else platform_key
    size, pin = platform_pins(key)[name]
    suffix = _PLATFORM_SUFFIX[key]
    filename = name + suffix
    path = directory.joinpath(filename).absolute()
    if key == "win_x64":
        if os.name != "nt" or c.sizeof(c.c_void_p) != 8:
            raise RuntimeError("Loom win_x64 requires Windows x64")
        import _winapi
        import msvcrt
        try:
            if path.resolve(strict=True) != path:
                raise RuntimeError("redirected DLL path")
            # FILE_SHARE_READ only. Keep this handle until LoadLibrary has mapped the image.
            handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, 1, 0,
                                        _winapi.OPEN_EXISTING, 128, 0)
            with os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb") as stream:
                data = stream.read(size + 1)
                if len(data) != size or hashlib.sha256(data).hexdigest() != pin:
                    raise RuntimeError(f"{filename} SHA-256 mismatch")
                return c.CDLL(str(path))
        except OSError as e:
            raise RuntimeError(f"cannot verify or load {filename}") from e
    # POSIX / Linux x86_64 & aarch64 pinned fd verification into a 0o700 private unique path.
    # Never dlopen("/proc/self/fd/{fd}"): glibc caches handles by filename string, so closing fd=3
    # and reopening the next library at fd=3 returns the FIRST library's handle!
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        if path.resolve(strict=True) != path:
            raise RuntimeError(f"redirected shared library path: {filename}")
        fd = os.open(str(path), flags)
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                raise RuntimeError(f"{filename} is not a regular file")
            chunks = []
            remaining = size + 1
            while remaining > 0:
                chunk = os.read(fd, remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
            if len(data) != size or not hmac.compare_digest(hashlib.sha256(data).hexdigest(), pin):
                raise RuntimeError(f"{filename} SHA-256 mismatch")
        finally:
            os.close(fd)
        priv_dir = _loom_posix_priv_dir()
        priv_so = priv_dir.joinpath(f"{name}_{pin[:16]}.so")
        with _LOOM_POSIX_PRIV_LOCK:
            if not priv_so.is_file():
                tmp_so = priv_dir.joinpath(f".{name}_{pin[:16]}_{os.getpid()}.tmp")
                wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                wfd = os.open(str(tmp_so), wflags, 0o600)
                try:
                    view = memoryview(data)
                    written = 0
                    while written < len(view):
                        written += os.write(wfd, view[written:])
                finally:
                    os.close(wfd)
                os.chmod(str(tmp_so), 0o500)
                os.replace(str(tmp_so), str(priv_so))
        return c.CDLL(str(priv_so))
    except OSError as e:
        raise RuntimeError(f"cannot verify or load {filename}") from e


def _bind(lib: c.CDLL, name: str, *args: type) -> None:
    f = getattr(lib, name)
    f.argtypes = [*args, _P, _U]
    f.restype = c.c_int


def _call(f, cap: int, *args, valid=(1,)) -> c.Array:
    z = (_I * cap)()
    rc = f(*args, z, cap)
    if rc not in valid or rc != z[0]:
        raise ValueError(f"{f.__name__} ABI status {rc}")
    return z


def _run(f, data: Sequence[int], cap: int, valid=(1,)) -> c.Array:
    return _call(f, cap, _words(data), len(data), valid=valid)


@dataclass(frozen=True, slots=True)
class IntervalBound:
    lower: Fraction
    upper: Fraction

    def __post_init__(self):
        _check(all(type(v) in (int, Fraction) for v in (self.lower, self.upper))
               and self.lower <= self.upper, "invalid exact interval")

    @property
    def point(self) -> bool:
        return self.lower == self.upper


@dataclass(frozen=True, slots=True)
class LoomVerdict:
    status: str
    interval: IntervalBound | None = None
    next_experiment: str | None = None
    certificate: tuple = ()


@dataclass(frozen=True, slots=True)
class StrategicBudget:
    leakage: Fraction
    epsilon: Fraction
    minimum_trials: int | None
    trials: int
    miss: Fraction
    node: int
    locked: int
    override: int
    bypass: int
    connect: int
    separator: int | None
    node_only_impossible: bool


@dataclass(frozen=True, slots=True)
class CohortResult:
    finite: bool
    infinite: bool
    joint: IntervalBound | None
    predictive: IntervalBound | None
    infinite_predictive: IntervalBound | None
    masks: tuple[int, int]
    moments: tuple[int, ...]
    sequence: str | None
    transcript: tuple[int, ...]
    likelihoods: tuple[Fraction, Fraction] | None


@dataclass(frozen=True, slots=True)
class NetworkResult:
    sutva: bool
    incompatible_row: int
    direct: IntervalBound
    indirect: IntervalBound
    completions: tuple[int, ...]
    directed_edges: tuple[tuple[int, int], ...]
    schedule: tuple[int, ...] | None
    distances: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TimingResult:
    separator: tuple[int, int, int] | None
    overlap: tuple[int, ...] | None
    synchronous: IntervalBound
    passive: IntervalBound
    active: Fraction | None
    upper_graphs: tuple[int, ...]
    single_root_dual: int
    clocked: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class Extension:
    """Two completions. row uses integer transport, conditional uses independent separators."""
    n: int
    bags: tuple[Bag, ...]
    mass: int
    _trace: bytes = field(repr=False)

    def row(self, j: int) -> tuple[int, ...]:
        if type(j) is not int or not 0 <= j < self.mass:
            raise IndexError(j)
        z = memoryview(self._trace).cast("q")
        state, path = [0] * self.n, []
        for i, (p, variables, counts) in enumerate(self.bags):
            if i:
                start = z[8 + self.n + len(self.bags) + i]
                r = start + 2 * len(counts)
                u, v = path[p]
                label = z[r + u]
                j = v + z[r + len(self.bags[p][2]) + u]
            for h, mass in enumerate(counts):
                if i and z[start + h] != label:
                    continue
                if j < mass:
                    break
                j -= mass
            else:
                raise ArithmeticError("missing separator mate")
            path.append((h, j))
            for k, var in enumerate(variables):
                state[var] = (h >> k) & 1
        return tuple(state)

    def ci_mass(self, evidence: Mapping[int, int]) -> Fraction:
        for v, y in evidence.items():
            _integer(v, 0, self.n - 1)
            _integer(y, 0, 1)
        acc = [list(map(Fraction, counts)) for _, _, counts in self.bags]
        for i in reversed(range(len(acc))):
            p, vs, counts = self.bags[i]
            for h in range(len(counts)):
                if any(v in evidence and (h >> k) & 1 != evidence[v] for k, v in enumerate(vs)):
                    acc[i][h] = Fraction()
            if not i:
                return sum(acc[i], Fraction())
            parent = self.bags[p][1]
            sep = sorted(set(vs).intersection(parent))

            def key(bag, cell):
                return tuple((cell >> bag.index(v)) & 1 for v in sep)

            num, den = Counter(), Counter()
            for h, w in enumerate(counts):
                s = key(vs, h)
                num[s] += acc[i][h]
                den[s] += w
            for h in range(len(acc[p])):
                s = key(parent, h)
                acc[p][h] *= Fraction(num[s], den[s]) if den[s] else Fraction()
        raise RuntimeError("empty tree")

    def conditional(self, event: Mapping[int, int], given: Mapping[int, int]) -> Fraction:
        for v, w in event.items():
            _integer(v, 0, self.n - 1)
            _integer(w, 0, 1)
        total = self.ci_mass(given)
        if not total:
            raise ZeroDivisionError("impossible conditioning")
        if any(v in given and given[v] != w for v, w in event.items()):
            return Fraction()
        return Fraction(self.ci_mass({**given, **event}), total)


@dataclass(frozen=True, slots=True)
class GluingResult:
    feasible: bool
    extension: Extension | None = None
    joint: tuple[int, ...] | None = None
    certificate: tuple = ()


@dataclass(frozen=True, slots=True)
class CycleBasis:
    components: int
    parent: tuple[int, ...]
    tree_edge: tuple[int, ...]
    gauge: tuple[int, ...]
    chords: tuple[int, ...]
    twists: tuple[int, ...]

    @property
    def rank(self) -> int:
        return len(self.chords)

    def loop(self, edges: Sequence[Edge], index: int) -> tuple[int, ...]:
        chord = self.chords[index]
        loop = {chord}
        for k in edges[chord][:2]:
            while self.parent[k] != k:
                loop.symmetric_difference_update((self.tree_edge[k],))
                k = self.parent[k]
        return tuple(sorted(loop))


@dataclass(frozen=True, slots=True)
class HolonomyResult:
    basis: CycleBasis
    feasible: bool
    rank: int | None = None
    cost: int | None = None
    selection: tuple[int, ...] = ()
    interval: IntervalBound | None = None
    w0: int | None = None
    w1: int | None = None
    relabelings: tuple[tuple[tuple[int, int], ...], ...] = ()
    certificate: tuple = ()

    @property
    def worlds(self) -> int:
        return 0 if self.rank is None else 1 << (self.basis.rank - self.rank)


def _ratio(value: Ratio) -> Fraction:
    if type(value) in (Fraction, int):
        return Fraction(value)
    _check(isinstance(value, (list, tuple)) and len(value) == 2 and
           all(type(i) is int for i in value) and value[1] > 0, "exact rational required")
    return Fraction(*value)


_MAX_STRATEGIC_TRIALS = 16384
_MAX_STRATEGIC_DEN_BITS = 2048
_MAX_STRATEGIC_POW_BITS = 500000


def _budget(leak: Fraction, risk: Fraction, *, max_trials: int = _MAX_STRATEGIC_TRIALS) -> int | None:
    _check(
        type(leak) in (Fraction, int)
        and type(risk) in (Fraction, int)
        and 0 <= leak <= 1
        and 0 <= risk <= 1,
        "probability range",
    )
    if leak == 1 or risk == 0:
        return None
    p, q = leak.as_integer_ratio()
    a, b = risk.as_integer_ratio()
    _check(q.bit_length() <= _MAX_STRATEGIC_DEN_BITS and b.bit_length() <= _MAX_STRATEGIC_DEN_BITS,
           "strategic rational denominator bit-length cap exceeded")
    gap = q - p
    # Exact O(1) pure-integer lower bound before any exponentiation (`W2-09-S05-F04`):
    # ln(2q / (q+p)) = ln(1 + gap/(q+p)) <= gap/(q+p), and for b >= 2a, ln(b/a) > ((b//a).bit_length() - 1) * 693/1000.
    if b >= 2 * a:
        m = (b // a).bit_length() - 1
        if max_trials * gap * 1000 <= (q + p) * m * 693:
            raise ValueError("strategic trial horizon exceeds maximum supported budget")

    def sufficient(n):
        _check(n * (2 * q).bit_length() <= _MAX_STRATEGIC_POW_BITS,
               "strategic exponentiation bit budget exceeded")
        return b * pow(p + q, n) < a * pow(2 * q, n)

    lo, hi = 0, 1
    while hi < max_trials and not sufficient(hi):
        lo, hi = hi, min(max_trials, hi * 2)
    if not sufficient(hi):
        raise ValueError("strategic trial horizon exceeds maximum supported budget")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if sufficient(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _kernel(kernel: Kernel) -> tuple:
    n, d, data = kernel
    _integer(n, 1, 4)
    _integer(d, 1, 8)
    _check(len(data) == n + 4 * n * n, "kernel size")
    return _words(data), n, d


def mealy(edges: Sequence[int]) -> Kernel:
    """Kestrel deterministic builder. Edge 2*i+a contains 2*next+output."""
    n = len(edges) // 2
    _check(1 <= n <= 4 and len(edges) == 2 * n, "Mealy size")
    data = [1] + [0] * (n + 4 * n * n - 1)
    for i, e in enumerate(edges):
        j, b = divmod(_integer(e, 0, 2 * n - 1), 2)
        data[n + ((2 * (i & 1) + b) * n + i // 2) * n + j] = 1
    return n, 1, tuple(data)


def _armed() -> tuple[int, ...]:
    """Action 0 arms. Only a subsequent coupled action 1 can distinguish."""
    return (2, 2, 3, *(x for side in range(2) for s in range(2) for a in range(2)
                       for x in (1 - a, 0, 0, 0, side * s * a)))


class JubileeLoom:
    def __init__(self, bin_dir: str | Path | None = None):
        folder = Path(bin_dir) if bin_dir is not None else Path(__file__).resolve().with_name("_loom_bins")
        libs = {name: _load(folder, name) for name in PINS}
        self._libs = libs
        _bind(libs["oriel"], "solve", _U, _I, _P, _U)
        _bind(libs["kestrel"], "cohort", _P, _U, _U)
        _bind(libs["kestrel"], "tail", _P, _U)
        _bind(libs["kestrel"], "compare", _P, _U, _I, _P, _U, _I)
        for lib, names in (("avocet", "bounds boolean2 design panel"),
                           ("vespertil", "bounds jitter clocked"),
                           ("brambling", "selectwire game mixture"),
                           ("warpsong", "basis probes glue")):
            for name in names.split():
                _bind(libs[lib], name, _P, _U)

    def check_sheaf_gluing(self, tables: Sequence[Sequence[int]]) -> GluingResult:
        """Oriented edges 00,01,10,11. Bell certificate contains B, D, excess and weights."""
        k = len(tables)
        _check(k in (3, 4) and all(len(t) == 4 for t in tables), "cycle shape")
        data = tuple(x for t in tables for x in t)
        x = _words(data)
        d = _integer(sum(tables[0]), 1, 10**9)
        _check(min(data) >= 0 and all(sum(t) == d for t in tables), "normalized counts")
        for i, t in enumerate(tables):
            a, b = sum(t[2:]), tables[i-1][1] + tables[i-1][3]
            if a != b:
                return GluingResult(False, certificate=("marginal", i, a, b, 1 if a > b else -1))
        z = _call(self._libs["oriel"].solve, 36, k, d, x, len(data))
        if z[1]:
            return GluingResult(False, certificate=("Bell", z[3], d, z[1], tuple(z[20:20+4*k])))
        return GluingResult(True, joint=tuple(z[4:4+(1 << k)]))

    def check_cohort_and_instrument(
        self, counts: Sequence[int], M: int | None = None, *,
        left: Kernel | None = None, right: Kernel | None = None,
    ) -> CohortResult:
        """Predict after n successes. Null conditioning yields None. Tail ABI supports D <= 50."""
        n = _integer(len(counts)-1, 1, 4)
        M = _integer(n + 1 if M is None else M, n+1, 12)
        lib = self._libs["kestrel"]
        x = _words(counts)
        z = _call(lib.cohort, 13, x, n, M)
        joint = pred = tail = None
        if z[1]:
            joint = IntervalBound(Fraction(z[3], z[5]), Fraction(z[4], z[5]))
            if counts[-1]:
                scale = Fraction(sum(counts), counts[-1])
                pred = IntervalBound(joint.lower * scale, joint.upper * scale)
                if z[2] and sum(counts) <= 50:
                    t = _call(lib.tail, 6, x, n)
                    tail = IntervalBound(Fraction(t[2], t[3]) * scale, Fraction(t[4], t[5]) * scale)
        _check((left is None) == (right is None), "supply both instruments")
        if left is None:
            left, right = mealy((2, 0, 2, 1)), mealy((0, 0))
        a, b = _kernel(left), _kernel(right)
        r = _call(lib.compare, 6, *a, *b, valid=(1, 2))
        transcript = tuple((r[2] >> (2*i)) & 3 for i in range(r[1])) if r[0] == 1 else ()
        seq = "".join("AB"[t >> 1] for t in transcript) or None
        den = (a[2] * b[2]) ** (r[1]+1)
        likelihoods = (Fraction(r[3], den), Fraction(r[4], den)) if seq else None
        return CohortResult(bool(z[1]), bool(z[2]), joint, pred, tail, (z[6], z[7]),
                            tuple(z[8:9+n]), seq, transcript, likelihoods)

    def check_network_spillover(
        self, m: int, menu: int, rows: Sequence[tuple[int, int]], *,
        truth_table: int | None = None, panels: Sequence[int] | None = None,
        design: Sequence[int] | None = None,
    ) -> NetworkResult:
        """Paired histogram; optional Boolean map or XOR panel [baseline,singletons...].
        The design is Avocet's packed two-machine input, defaulting to the armed pair.
        """
        _integer(m, 2, 3)
        r = _integer(len(rows), 1, 64)
        lib = self._libs["avocet"]
        z = _run(lib.bounds, [m, menu, r, *(x for cell, w in rows for x in (cell, w))], 7+r)
        N = z[2]
        edges = []
        if truth_table is not None:
            _check(m == 2 and panels is None, "two-unit Boolean graph")
            bits = _run(lib.boolean2, [truth_table], 5)[1]
            edges = [(i, 1-i) for i in range(2) if bits >> i & 1]
        elif panels is not None:
            _check(len(panels) == m + 1, "one baseline and m singletons")
            for x in panels:
                _integer(x, 0, (1 << m)-1)
            graph = sum((y ^ panels[0]) << (i*m) for i, y in enumerate(panels[1:]))
            for i in range(m):
                image = _run(lib.panel, [m, graph, 1 << i, panels[0]], 3)[1]
                edges.extend((i, j) for j in range(m) if i != j and (image ^ panels[0]) >> j & 1)
        vector = _armed() if design is None else design
        d = _run(lib.design, vector, 34)
        return NetworkResult(not z[1], z[1], IntervalBound(Fraction(z[3], N), Fraction(z[4], N)),
                             IntervalBound(Fraction(z[5], (m-1)*N), Fraction(z[6], (m-1)*N)),
                             tuple(z[7:]), tuple(edges), tuple(d[18:18+d[1]]) if d[1] else None,
                             tuple(d[2:2+vector[0]**2]))

    def check_timing_and_clamp(
        self, left: Sequence[tuple[int, int]], right: Sequence[tuple[int, int]],
        histogram: Sequence[int], *, T: int = 6, q: int = 1, changed: int = -1,
        clock: Sequence[int] | None = None,
    ) -> TimingResult:
        m = _integer(len(left), 2, 3)
        _check(len(right) == m and len(histogram) == m**m, "timing dimensions")
        _integer(T, 1, 6)
        boxes = []
        for lower, upper in (*left, *right):
            _integer(lower, 1, T)
            boxes.append(8 * lower + _integer(upper, lower, T))
        lib = self._libs["vespertil"]
        code = _run(lib.jitter, [m, T, *boxes, *([0]*(6-2*m))], 2)[1]
        sep = ((code-512)//16, (code//8)&1, code&7) if code >= 512 else None
        overlap = None if sep else tuple((code >> (3*i)) & 7 for i in range(m))
        z = _run(lib.bounds, [m, q, 1, *histogram, changed], 8+2*m**m)
        trace = None if clock is None else tuple(_run(lib.clocked, [m, *clock], 6)[1:])
        return TimingResult(sep, overlap, IntervalBound(0, 1), IntervalBound(0, Fraction(z[5], z[1])),
                            Fraction(z[6], z[1]) if z[6] >= 0 else None, tuple(z[8:8+m**m]), z[7], trace)

    def check_reactive_and_strategic(
        self, normal: int, touched: int, *, k: int = 1, leakage: Ratio = 0,
        epsilon: Ratio = (1, 100), trials: int | None = None,
    ) -> StrategicBudget:
        _integer(k, 1, 4)
        mask = (1 << k)-1
        lib = self._libs["brambling"]
        prefix = [k, normal, touched, 0]
        node, locked, override = (_run(lib.selectwire, [*prefix, *op], 3)[2] for op in
                                  ((mask, mask, 0, 0, 0), (mask, mask, mask, 0, 0), (0, 0, 0, mask, mask)))
        leak, risk = _ratio(leakage), _ratio(epsilon)
        _check(0 <= leak <= 1 and 0 <= risk <= 1, "probability range")
        p, q = leak.as_integer_ratio()
        a, b = risk.as_integer_ratio()
        _check(q.bit_length() <= _MAX_STRATEGIC_DEN_BITS and b.bit_length() <= _MAX_STRATEGIC_DEN_BITS,
               "strategic rational denominator bit-length cap exceeded")
        if trials is not None:
            _check(type(trials) is int and 0 <= trials <= _MAX_STRATEGIC_TRIALS,
                   "trials out of supported range")
            _check(trials * (2 * q).bit_length() <= _MAX_STRATEGIC_POW_BITS,
                   "strategic exponentiation bit budget exceeded")
        minimum = _budget(leak, risk)
        n = (minimum or 0) if trials is None else trials
        _check(type(n) is int and 0 <= n <= _MAX_STRATEGIC_TRIALS, "trials out of supported range")
        _check(n * (2 * q).bit_length() <= _MAX_STRATEGIC_POW_BITS,
               "strategic exponentiation bit budget exceeded")
        miss = Fraction(pow(q+p, n), pow(2*q, n))
        if q <= 32 and b <= 10000:
            h = min(n, 8)
            z = _run(lib.game, [p, q, h, a, b, 0], 6)
            if Fraction(z[1], z[2]) != Fraction(q+p, 2*q)**h or z[4] != int(b*z[1] < a*z[2]):
                raise RuntimeError("game disagreement")
        if locked != override:
            raise RuntimeError("lock/edge disagreement")
        diff = locked ^ node
        return StrategicBudget(leak, risk, minimum, n, miss, node, locked, override,
                               locked & ~node, node & ~locked, diff & -diff or None, bool(diff))

    def check_fixed_mixture(self, scale: int, public: int, private_zero: int, edge: int) -> tuple[int, ...]:
        """Brambling high-overlap primal, low/high dual indices, gap, sharp overlap."""
        return tuple(_run(self._libs["brambling"].mixture, [scale, public, private_zero, edge], 11)[1:])

    def glue_junction_tree(self, n_vars: int, bags: Sequence[Bag]) -> GluingResult:
        frozen, data, cap = _pack_tree(n_vars, bags)
        z = _run(self._libs["warpsong"].glue, data, cap, (0, 1))
        if not z[0]:
            i, cell, a, b = z[3:7]
            return GluingResult(False, certificate=("separator", i, frozen[i][0], cell, a, b,
                                                      1 if a > b else -1))
        return GluingResult(True, extension=Extension(n_vars, frozen, z[1], bytes(z)))

    def cycle_basis(self, n_nodes: int, edges: Sequence[Edge]) -> CycleBasis:
        n, m = _integer(n_nodes, 1, 10**6), _integer(len(edges), 0, 2*10**6)
        data = [n, m]
        for u, v, s in edges:
            data.extend((u, v, s))
        z = _run(self._libs["warpsong"].basis, data, 6+5*n+5*m)
        p = 6+5*n+3*m
        return CycleBasis(z[2], tuple(z[6+n:6+2*n]), tuple(z[6+2*n:6+3*n]),
                          tuple(z[6+3*n:6+4*n]), tuple(z[p:p+z[1]]), tuple(z[p+m:p+m+z[1]]))

    def solve_cycle_holonomy(
        self, n_nodes: int, edges: Sequence[Edge], patches: Sequence[Sequence[int]],
        probes: Sequence[Probe], target: int,
    ) -> HolonomyResult:
        """Fresh patches contain edge indices. Only cycles within a draw are free probes.
        Probes are (chord bitset, observed parity, cost). Relabelings list (vertex,flip).
        """
        base = self.cycle_basis(n_nodes, edges)
        d = _integer(base.rank, 0, 8192)
        _integer(len(probes), 0, 16384)
        idx = {e: j for j, e in enumerate(base.chords)}
        rows = list(probes)
        local = []
        for patch in patches:
            _check(len(patch) == len(set(patch)), "duplicate patch edge")
            vertices = {}
            sub = []
            for e in patch:
                u, v, s = edges[_integer(e, 0, len(edges)-1)]
                sub.append((vertices.setdefault(u, len(vertices)), vertices.setdefault(v, len(vertices)), s))
            local.append((vertices, sub, tuple(patch)))
            if not sub:
                continue
            view = self.cycle_basis(len(vertices), sub)
            _integer(len(rows)+view.rank, 0, 16384)
            for j, bit in enumerate(view.twists):
                a = sum(1 << idx[patch[i]] for i in view.loop(sub, j) if patch[i] in idx)
                rows.append((a, bit, 0))
        data, cap = _pack_probes(d, rows, target)
        z = _run(self._libs["warpsong"].probes, data, cap, (0, 1))
        if not z[0]:
            # Recover an explicit 0=1 XOR witness for the native conflict.
            pivots = {}
            for i in sorted(range(len(rows)), key=lambda j: rows[j][2]):
                a, b, _ = rows[i]
                used = 1 << i
                while a:
                    bit = a & -a
                    if bit not in pivots:
                        pivots[bit] = (a, b, used)
                        break
                    u, v, w = pivots[bit]
                    a, b, used = a ^ u, b ^ v, used ^ w
                if not a and b:
                    proof = tuple((j, *rows[j]) for j in range(len(rows)) if used >> j & 1)
                    return HolonomyResult(base, False, certificate=("probe_conflict", z[1], proof))
            raise RuntimeError("unreplayable probe conflict")
        L = (d+61)//62
        w0, w1 = (sum(z[o+i] << (62*i) for i in range(L)) for o in (8, 8+L))
        j = 8 + 3*L + len(rows)
        selection = tuple(p for p in z[j:j+d] if p >= 0)
        relabel = []
        if w0 != w1:
            flips = {e for e, i in idx.items() if (w0 ^ w1) >> i & 1}
            for vs, sub, patch in local:
                if not sub:
                    relabel.append(())
                    continue
                gauge = self.cycle_basis(len(vs), [(u, v, int(e in flips))
                                                    for (u, v, _), e in zip(sub, patch)])
                if any(gauge.twists):
                    raise RuntimeError("coupling contradiction")
                relabel.append(tuple(zip(vs, gauge.gauge)))
        return HolonomyResult(base, True, z[1], z[5], selection, IntervalBound(z[3], z[4]),
                              w0, w1, tuple(relabel))


def _pack_tree(n: int, bags: Sequence[Bag]) -> tuple[tuple[Bag, ...], list[int], int]:
    _integer(n, 1, 65536)
    m = _integer(len(bags), 1, 65536)
    data, cap, frozen = [n, m], 8+n+2*m, []
    for i, (p, vs, counts) in enumerate(bags):
        _integer(p, 0 if i else -1, i-1)
        _integer(len(vs), 1, 10)
        _check(len(counts) == 1 << len(vs), "table shape")
        _check(len(data)+2+len(vs)+len(counts) <= 5000000, "tree input word limit")
        if i:
            cap += 2*len(counts)+4*len(frozen[p][2])
        frozen.append((p, tuple(vs), tuple(counts)))
        data.extend((p, len(vs), *vs, *counts))
    return tuple(frozen), data, cap


def _pack_probes(d: int, rows: Sequence[Probe], target: int) -> tuple[list[int], int]:
    _integer(d, 0, 8192)
    k = _integer(len(rows), 0, 16384)
    L = (d+61)//62

    def limbs(x):
        _integer(x, 0, (1 << d)-1)
        return [(x >> (62*i)) & ((1 << 62)-1) for i in range(L)]

    data = [d, k, *limbs(target)]
    for a, b, weight in rows:
        data.extend((weight, b, *limbs(a)))
    return data, 8+3*L+k+d+d*(L+1)
