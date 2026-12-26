"""V3-A04. Exact prime-field and rational features. NumPy is used for SVD.
Masks are nonnegative integer bit sets. A matrix is an iterable of rows.
Every exact call validates the domain. Use binary64_rows explicitly for floats.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import isfinite, isqrt
from collections.abc import Mapping, Iterable
from typing import Callable
import numpy as np

from ._guards import require_finite_float

Scalar = int | Fraction
Row = tuple[Scalar, ...]
Matrix = tuple[Row, ...]
Family = tuple[tuple[int, Matrix], ...]


def _nat(v, name="integer") -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0:
        raise ValueError(f"expected nonnegative {name}")
    return int(v)


@lru_cache(maxsize=128)
def _prime(p: int) -> int:
    if not 2 <= p < 2**31 or any(p % k == 0 for k in range(2, isqrt(p) + 1)):
        raise ValueError("p must be a prime below 2**31")
    return p


def _field(p):
    return None if p is None else _prime(_nat(p, "prime"))


def _scalar(x, p):
    if type(x) is Fraction and p is None:
        return x
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError("expected exact integer or (over Q only) Fraction")
    return Fraction(int(x)) if p is None else int(x) % p


def _row(xs, d, p) -> Row:
    v = tuple(_scalar(x, p) for x in xs)
    if len(v) != d:
        raise ValueError("wrong vector width")
    return v


def _matrix(xs, d, p) -> Matrix:
    if isinstance(xs, np.ndarray) and (xs.ndim != 2 or xs.shape[1] != d):
        raise ValueError("wrong matrix shape")
    return tuple(_row(x, d, p) for x in xs)


def _family(maps, d, p) -> Family:
    if not isinstance(maps, Mapping):
        raise ValueError("expected mask to matrix mapping")
    return tuple(sorted((_nat(k, "mask"), _matrix(a, d, p)) for k, a in maps.items()))


def binary64_rows(a) -> Matrix:
    """Lift the represented binary64 numbers to exact dyadic rationals."""
    m = np.asarray(a)
    if m.ndim != 2 or m.dtype != np.float64 or not np.isfinite(m).all():
        raise ValueError("expected finite binary64 matrix")
    return tuple(tuple(Fraction.from_float(float(x)) for x in row) for row in m)


def _mod(x, p):
    return x if p is None else x % p


def _dot(a, b, p):
    return _mod(sum((x*y for x, y in zip(a, b, strict=True)), _scalar(0, p)), p)


def _mul(a, x, p):
    return tuple(_dot(r, x, p) for r in a)


def _axpy(row, c, ref, p):
    return tuple(_mod(a-c*b, p) for a, b in zip(row, ref, strict=True))


def _rref(rows, d, p) -> Matrix:
    a = list(rows)
    k = 0
    for j in range(d):
        if k == len(a):
            break
        i = next((i for i in range(k, len(a)) if a[i][j]), None)
        if i is None:
            continue
        a[k], a[i] = a[i], a[k]
        inv = 1 / a[k][j] if p is None else pow(a[k][j], -1, p)
        a[k] = tuple(_mod(x*inv, p) for x in a[k])
        for i, row in enumerate(a):
            if i != k and row[j]:
                a[i] = _axpy(row, row[j], a[k], p)
        k += 1
    return tuple(a[:k])


def rref(rows, d, p=2) -> Matrix:
    d, p = _nat(d, "dimension"), _field(p)
    return _rref(_matrix(rows, d, p), d, p)


def _pivots(basis):
    return tuple(next(j for j, x in enumerate(row) if x) for row in basis)


def _reduce(row, basis, p):
    coeff = []
    for ref, j in zip(basis, _pivots(basis), strict=True):
        c = row[j]
        coeff.append(c)
        if c:
            row = _axpy(row, c, ref, p)
    return tuple(coeff), row


def _decode(rows, basis, values, p):
    answers = []
    for row in rows:
        c, rem = _reduce(row, basis, p)
        if any(rem):
            raise ValueError("target outside retained span")
        answers.append(_dot(c, values, p))
    return tuple(answers)


def _residual(rows, basis, d, p):
    return _rref((_reduce(r, basis, p)[1] for r in rows), d, p)


def _stack(maps):
    return tuple(row for _, a in maps for row in a)


def _bits(v):
    # Self-delimiting signed numerator and positive denominator.
    for n in (v.numerator, v.denominator):
        a = abs(n).to_bytes((abs(n).bit_length()+7)//8, "big")
        yield bytes([n < 0]) + len(a).to_bytes(8, "big") + a


@dataclass(frozen=True, slots=True, init=False)
class StackedRankFeatureCache:
    """One sample, no stored x. Free base channels are counted separately.
    restrict() returns a new snapshot. Drop old snapshots after revocation.
    """
    d: int
    p: int | None
    maps: Family
    base: Matrix
    basis: Matrix
    free: Row
    paid: Row

    def __init__(self, maps: Mapping, x: Iterable, p=2, *, base=()):
        p = _field(p)
        x = tuple(_scalar(v, p) for v in x)
        d = len(x)
        z = rref(base, d, p)
        self._fill(d, p, _family(maps, d, p), z, _mul(z, x, p), lambda a: _mul(a, x, p))

    def _fill(self, d, p, maps, base, free, read):
        if hasattr(self, "d"):
            raise ValueError("already initialized")
        basis = _residual(_stack(maps), base, d, p)
        paid = read(basis)
        for name, value in (("d", d), ("p", p), ("maps", maps), ("base", base),
                            ("basis", basis), ("free", free), ("paid", paid)):
            object.__setattr__(self, name, value)

    @property
    def width(self):
        return len(self.paid)

    def feature_bytes(self) -> bytes:
        """Canonical equality witness given the schema. No parameter or x bytes."""
        return b"".join(chunk for x in self.free + self.paid for chunk in _bits(x))

    def _read(self, a):
        return _decode(a, self.base + self.basis, self.free + self.paid, self.p)

    def decode(self, mask: int) -> Row:
        return self._read(dict(self.maps)[_nat(mask, "mask")])

    def restrict(self, survivors: int) -> StackedRankFeatureCache:
        s = _nat(survivors, "survivor set")
        maps = tuple((m, a) for m, a in self.maps if m & ~s == 0)
        result = object.__new__(type(self))
        result._fill(self.d, self.p, maps, self.base, self.free, self._read)
        return result

    def delete(self, module: int) -> StackedRankFeatureCache:
        j = _nat(module, "module")
        union = 0
        for mask, _ in self.maps:
            union |= mask
        return self.restrict(union if j >= union.bit_length() else union & ~(1 << j))


def layer_products(masks, layers, d, p=2) -> dict[int, Matrix]:
    """Compose rectangular layers in execution order for each mask.
    A layer is (base_matrix, {module_bit_index: additive_matrix}).
    """
    d, p = _nat(d), _field(p)
    cooked = []
    width = d
    for base, deltas in layers:
        a = _matrix(base, width, p)
        edits = tuple((_nat(i), _matrix(b, width, p)) for i, b in deltas.items())
        if any(len(b) != len(a) for _, b in edits):
            raise ValueError("inconsistent layer heights")
        cooked.append((a, edits))
        width = len(a)
    out = {}
    for raw in masks:
        m = _nat(raw, "mask")
        h = tuple(tuple(_scalar(int(i == j), p) for j in range(d)) for i in range(d))
        for a, edits in cooked:
            z = a
            for i, b in edits:
                if (m >> i) & 1:
                    z = tuple(_axpy(r, -1, v, p) for r, v in zip(z, b, strict=True))
            cols = tuple(zip(*h, strict=True)) if h else ((),)*d
            h = tuple(_mul(cols, row, p) for row in z)
        out[m] = h
    return out


def subspaces(d: int, k: int, p: int):
    """Stream k-dimensional subspaces in their unique RREF form."""
    d, k, p = _nat(d), _nat(k), _field(p)
    if p is None or k > d:
        raise ValueError("expected finite prime field and k <= d")
    for piv in combinations(range(d), k):
        free = [(i, j) for i, c in enumerate(piv) for j in range(c+1, d) if j not in piv]
        rows = [[int(j == c) for j in range(d)] for c in piv]
        # Integer digits avoid materializing range(p) for large p.
        for index in range(p**len(free)):
            for i, j in free:
                index, rows[i][j] = divmod(index, p)
            yield tuple(map(tuple, rows))


def _fits(r, k, p, cap):
    if k in (0, r):
        return True
    if p is None or k*(r-k) >= cap.bit_length():
        return False
    count = 1
    for i in range(1, min(k, r-k)+1):
        count = count*(p**(r-i+1)-1)//(p**i-1)
        if count > cap:
            return False
    return True


@dataclass(frozen=True, slots=True)
class FrontierPoint:
    budget: int
    lower: int
    upper: int
    cache: Matrix
    probes: Family
    examined: int
    exhaustive: bool

    @property
    def exact(self):
        return self.lower == self.upper

    @property
    def value(self):
        if not self.exact:
            raise ArithmeticError("unresolved optimum, use lower and upper")
        return self.upper


@dataclass(frozen=True, slots=True, init=False)
class ExactMemoryReplayFrontier:
    """Exhaustive below a candidate cap. Otherwise return a certified interval.
    Cache and probe witnesses are rows on the original input. base is free.
    p=None uses rational rows with bounds in place of infinite enumeration.
    """
    d: int
    p: int | None
    maps: Family
    base: Matrix
    basis: Matrix
    max_spaces: int

    def __init__(self, maps: Mapping, d: int, p=2, *, base=(), max_spaces=50000):
        d, p = _nat(d), _field(p)
        maps = _family(maps, d, p)
        base = rref(base, d, p)
        basis = _residual(_stack(maps), base, d, p)
        for name, v in (("d", d), ("p", p), ("maps", maps), ("base", base),
                        ("basis", basis), ("max_spaces", _nat(max_spaces))):
            object.__setattr__(self, name, v)

    @property
    def rank(self):
        return len(self.basis)

    def _plan(self, cache):
        z = self.base + cache
        return tuple((m, _residual(a, z, self.d, self.p)) for m, a in self.maps)

    def costs(self, cache) -> tuple[int, ...]:
        w = _residual(_matrix(cache, self.d, self.p), self.base, self.d, self.p)
        return tuple(len(q) for _, q in self._plan(w))

    def solve(self, budget: int) -> FrontierPoint:
        b = _nat(budget, "budget")
        r = self.rank
        k = min(b, r)
        full = _fits(r, k, self.p, self.max_spaces)
        ranks = self.costs(())
        m = max(1, sum(u > 0 for u in ranks))
        lower = max(max(ranks, default=0)-k, (r-k+m-1)//m)
        if full and 0 < k < r:
            cols = tuple(zip(*self.basis, strict=True))
            candidates = (tuple(_mul(cols, a, self.p) for a in w)
                          for w in subspaces(r, k, self.p))
        else:
            candidates = (self.basis[:k],)
        best = r+1
        for count, w in enumerate(candidates, 1):
            plan = self._plan(w)
            cost = max((len(q) for _, q in plan), default=0)
            if cost < best:
                best, cache, probes = cost, w, plan
        if best < lower or best > r:
            raise ArithmeticError("inconsistent frontier certificate")
        return FrontierPoint(b, best if full else lower, best, cache, probes, count, full)

    def frontier(self):
        return tuple(self.solve(b) for b in range(self.d+1))

    def read(self, point: FrontierPoint, mask: int, known: Iterable,
             probe: Callable[[Row], Scalar]) -> Row:
        """known contains base then cache evaluations. Oracle sees one row per call."""
        m = _nat(mask, "mask")
        target = dict(self.maps)[m]
        cache = _matrix(point.cache, self.d, self.p)
        q = _matrix(dict(point.probes)[m], self.d, self.p)
        if len(cache) > point.budget or len(q) > point.upper:
            raise ValueError("witness exceeds declared budget")
        rows = self.base + cache
        values = _row(known, len(rows), self.p)
        # Decode coefficients require exactly the echelon order issued by solve.
        if cache != _residual(cache, self.base, self.d, self.p) or (
                q != _residual(target, rows, self.d, self.p)):
            raise ValueError("incompatible probe plan")
        return _decode(target, rows+q, values+tuple(_scalar(probe(a), self.p) for a in q), self.p)


def _real(a, ndim):
    x = np.asarray(a)
    if x.dtype.kind not in "iuf" or x.ndim != ndim:
        raise ValueError("expected real array of the indicated dimension")
    y = np.array(x, dtype=np.float64, copy=True)
    if not np.isfinite(y).all():
        raise ValueError("nonfinite input or result")
    return y


def _svd_rows(a, tol):
    if not a.size:
        return np.empty((0, a.shape[1]))
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    if not np.isfinite(s).all() or not np.isfinite(vt).all():
        raise ArithmeticError("nonfinite SVD")
    q = vt[s > tol].copy()
    for row in q:
        if row[np.argmax(abs(row))] < 0:
            row *= -1
    return q


class SVDFeatureCache:
    """Numerical diagnostic. Scale-aware SVD residual cutoff with joint orthonormality check."""

    def __init__(self, maps, x, *, base=None, atol=1e-10):
        x = _real(x, 1)
        self.atol = require_finite_float(atol, "atol", min_value=0.0)
        d = len(x)
        z = np.empty((0, d)) if base is None else _real(base, 2)
        self.maps = {_nat(m): _real(a, 2) for m, a in sorted(maps.items())}
        if not all(a.shape[1] == d for a in [z, *self.maps.values()]):
            raise ValueError("width mismatch")
        a = np.vstack(list(self.maps.values())) if self.maps else np.empty((0, d))
        self.base = z
        eps = float(np.finfo(np.float64).eps)
        with np.errstate(over="raise", invalid="raise"):
            z_scale = float(np.linalg.norm(z, ord=2)) if z.size else 0.0
            z_tol = max(self.atol, 100.0 * max(z.shape[0], d, 1) * eps * z_scale)
            q = _svd_rows(z, z_tol)
            if a.size:
                a_scale = float(np.linalg.norm(a, ord=2))
                r = a.copy()
                if q.size:
                    # Two-pass DGKS reprojection eliminates floating-point base leakage (`B05-27`).
                    r = r - (r @ q.T) @ q
                    r = r - (r @ q.T) @ q
                r_tol = max(self.atol, 100.0 * max(a.shape[0], d, 1) * eps * a_scale)
                u_raw = _svd_rows(r, r_tol)
                if u_raw.size and q.size:
                    u_orth = u_raw - (u_raw @ q.T) @ q
                    u_orth = u_orth - (u_orth @ q.T) @ q
                    u = _svd_rows(u_orth, 0.5)
                else:
                    u = u_raw
            else:
                u = np.empty((0, d))
            self.width = len(u)
            self.basis = np.vstack((q, u))
            if self.basis.shape[0] > 0:
                gram_err = float(np.max(np.abs(self.basis @ self.basis.T - np.eye(self.basis.shape[0]))))
                if not (isfinite(gram_err) and gram_err <= 1e-8):
                    raise ArithmeticError(f"unresolved joint orthonormal basis (gram_err={gram_err:.3e})")
            self.values = _real(self.basis @ x, 1)

    def decode(self, mask):
        return _real(self.maps[_nat(mask)] @ (self.basis.T @ self.values), 1)

    def restrict(self, survivors):
        s = _nat(survivors)
        return type(self)({m: a for m, a in self.maps.items() if m & ~s == 0},
                          self.basis.T @ self.values, base=self.base, atol=self.atol)


def neurogenesis_pair(layer_j=2):
    """Return a linear two-site fixture and actual nonlinear units with matching sites.
    The linear surrogate uses the up and direction rows only. No SwiGLU rank claim.
    """
    from jubilee_ai import neurogenesis as ng

    j = _nat(layer_j)
    if j == 0:
        raise ValueError("second site must be downstream")
    eye = np.eye(3)
    units = tuple(ng.ScalarUnit.freeze(key, layer, 1., 0.25, np.ones(3),
                                       eye[0], eye[index], eye[0])
                  for key, layer, index in (("early", 0, 1), ("late", j, 2)))
    bank = ng.LiveBank(units)
    identity = np.eye(3, dtype=int)
    z = ((1, 0, 0),)
    stages = []
    for bit, unit in enumerate(units):
        _, _, up, direction = unit.factors()
        stages.append((identity, {bit: np.outer(direction, up).astype(int)}))
    stages.append((z, {}))
    return bank, z, layer_products(range(4), stages, 3, None)


def grow_padded(unit, width):
    """Apply the engine's RMSNorm compensation to a zero-padded ScalarUnit."""
    from jubilee_ai import neurogenesis as ng

    gain, gate, up, direction = unit.factors()
    width = _nat(width)
    g, eps = ng.compensated_rms(gain, unit.eps, width)
    return ng.ScalarUnit.freeze(unit.key, unit.layer, unit.alpha, eps, g,
                                *(np.pad(row, (0, width-gain.size))
                                  for row in (gate, up, direction)))
