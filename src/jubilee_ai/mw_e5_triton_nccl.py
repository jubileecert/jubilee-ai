"""MW-E5 binary32 prototype. CUDA int32 views, never floating arithmetic.
Public entry points: fused_mw_e5([K,N]), DeterministicNCCLAllReduceMWE5.
Input ownership: caller must keep each shard immutable through replay.
"""
import threading

torch = None
triton = None
tl = None

_KERNELS_LOCK = threading.Lock()
_KERNELS_LOADED = False
mw_e5_block_encode_kernel = None
mw_e5_exact_reduce_and_finalize_kernel = None
_export_kernel = None
_uniform_finish = None

B = 256
TILE = 16
CAP = 65536
MASK = (1 << 48) - 1


def _load_kernels():
    """Thread-safe lazy import of PyTorch + Triton and JIT kernel binding (`W3-11-S04-F01`)."""
    global torch, triton, tl, _KERNELS_LOADED
    global mw_e5_block_encode_kernel, mw_e5_exact_reduce_and_finalize_kernel
    global _export_kernel, _uniform_finish
    if _KERNELS_LOADED and torch is not None and triton is not None:
        return
    with _KERNELS_LOCK:
        if _KERNELS_LOADED and torch is not None and triton is not None:
            return
        if torch is None:
            try:
                import torch as _torch
            except ImportError as exc:  # pragma: no cover - optional GPU dep
                raise RuntimeError("PyTorch is required for Triton MW-E5 kernels") from exc
            torch = _torch
        if triton is None or tl is None:
            try:
                import triton as _triton
                import triton.language as _tl
            except ImportError as exc:  # pragma: no cover - optional GPU dep
                raise RuntimeError("Triton is required for GPU MW-E5 kernels") from exc
            triton = _triton
            tl = _tl
        if _KERNELS_LOADED:
            return
        _define_triton_kernels()
        _KERNELS_LOADED = True


def _define_triton_kernels():
    global mw_e5_block_encode_kernel, mw_e5_exact_reduce_and_finalize_kernel
    global _export_kernel, _uniform_finish
    @triton.jit
    def _split(w):
        e = (w >> 23) & 255
        f = w & 8388607
        m = tl.where(e == 255, 0, f | ((e != 0).to(tl.int64) << 23))
        p = tl.maximum(e - 1, 0)
        return e, m, p

    @triton.jit
    def _or_axis(x):
        # Independent bit planes. Avoid relying on a backend boolean OR SUM.
        out = tl.max(x & 1, 0)
        for b in tl.static_range(1, 5):
            out = out | tl.max(x & (1 << b), 0)
        return out

    @triton.jit
    def _piece(x, offset):
        # [DERIVED-ANALYTIC] unsigned 48-bit slice with sign extension.
        left = tl.minimum(tl.maximum(offset, 0), 48)
        right = tl.minimum(tl.maximum(-offset, 0), 63)
        mask = tl.full(x.shape, 281474976710655, tl.int64)
        return ((x >> right) & (mask >> left)) << left

    @triton.jit
    def _round_pair(h, l, below, base, negative):
        # h is the leading nonzero digit, l the next 48 bits, below a sticky bit.
        # For the short path h may itself use 63 bits.
        rem = h
        bits = (h != 0).to(tl.int64)
        for i in tl.static_range(6):
            step = 32 >> i
            up = rem >> step
            bits = bits + tl.where(up != 0, step, 0)
            rem = tl.where(up != 0, up, rem)
        ls = tl.maximum(25 - bits, 0)
        rs = tl.maximum(bits - 25, 0)
        lead = ((h >> rs) << ls) | (l >> (48 - ls))
        sticky = below | (((h >> rs) << rs) != h) | (((l >> (48 - ls)) << (48 - ls)) != l)
        add = ((lead & 1) != 0) & (sticky | ((lead & 2) != 0))
        length = bits + base
        normal = (tl.maximum(length - 24, 0) << 23) + (lead >> 1) + add.to(tl.int64)
        small = (h & 16777215) << tl.minimum(base, 23)
        mag = tl.where(h == 0, 0, tl.where(length <= 24, small, normal))
        return tl.minimum(mag, 2139095040) | (negative.to(tl.int64) << 31)

    @triton.jit
    def _endpoint(c, s, d):
        # [DERIVED-ANALYTIC] for c != 0, s > 42, rescale to 42.
        # |d| <= 2^16. Even on borrow, the first 25 significant bits
        # and all information below them needed by RNE are preserved.
        t = tl.minimum(s, 42)
        low = _piece(c, t) + d
        high = (c >> (48 - t)) + (low >> 48)
        low = low & 281474976710655
        neg = high < 0
        upper = tl.where(neg, -high - (low != 0).to(tl.int64), high)
        lower = tl.where(neg, (-low) & 281474976710655, low)
        h = tl.where(upper != 0, upper, lower)
        l = tl.where(upper != 0, lower, 0)
        base = tl.where(upper != 0, 48, 0) + tl.where(c != 0, s - t, 0)
        return _round_pair(h, l, h < 0, base, neg)

    @triton.jit
    def _failed(top, flags, shift, size):
        lo = _endpoint(top - size, shift, size)
        hi = _endpoint(top + size, shift, -size)
        return ((flags & 30) == 2) & (lo != hi)

    @triton.jit
    def _special(word, meta):
        # 1: any non-minus-zero, 2: dirty, 4: NaN, 8: +inf, 16: -inf
        bad = ((meta & 4) != 0) | ((meta & 24) == 24)
        val = tl.where((meta & 16) != 0, 4286578688, 2139095040).to(tl.int64)
        out = tl.where((meta & 24) != 0, val, word)
        return tl.where(bad, 2143289344, tl.where((meta & 1) == 0, 2147483648, out))

    @triton.jit
    def _meta(w, e, lost):
        inf = (e == 255) & ((w & 8388607) == 0)
        return ((w != -2147483648).to(tl.int32) | (lost.to(tl.int32) << 1)
                | (((e == 255) & (~inf)).to(tl.int32) << 2)
                | ((inf & (w >= 0)).to(tl.int32) << 3)
                | ((inf & (w < 0)).to(tl.int32) << 4))

    @triton.jit
    def _tile(X, rows, col, K, N):
        n64 = tl.full((), N, tl.int64)
        idx = rows[:, None].to(tl.int64) * n64 + col[None, :].to(tl.int64)
        ok = (rows[:, None] < K) & (col[None, :] < N)
        return tl.load(X + idx, mask=ok, other=-2147483648).to(tl.int64)

    @triton.jit
    def _mw_e5_block_encode_kernel(X, Shift, Top, Meta, Sticky, K, N,
                                  MODE: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
        # MODE 0: inline exponent, 1: prepass for split grids, 2: given common shift
        block = tl.program_id(0).to(tl.int64)
        group = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), N, tl.int64)
        col = block * B + tl.arange(0, B).to(tl.int64)
        r = tl.arange(0, R).to(tl.int64)
        if MODE == 1:
            peak = tl.full((), 0, tl.int32)
            for j in range(0, K, R):
                w = _tile(X, r + j, col, K, N)
                e = ((w >> 23) & 255).to(tl.int32)
                peak = tl.maximum(peak, tl.max(tl.max(tl.where(e == 255, 0, e), 0), 0))
            tl.store(Shift + block, tl.maximum(peak - 24, 0))
        else:
            rows = group * R + r
            w = _tile(X, rows, col, K, N)
            e, m, p = _split(w)
            if MODE == 0:
                peak_e = tl.max(tl.max(tl.where(e == 255, 0, e), 0), 0)
                s = tl.maximum(peak_e - 24, 0).to(tl.int64)
                tl.store(Shift + block, s)
            else:
                s = tl.load(Shift + block).to(tl.int64)
            right = tl.minimum(tl.maximum(s - p, 0), 24)
            left = tl.minimum(tl.maximum(p - s, 0), 23)
            trunc = m >> right
            q = trunc << left
            total = tl.sum(tl.where(w < 0, -q, q), 0)
            meta = _or_axis(_meta(w, e, (trunc << right) != m))
            fail = _failed(total, meta, s, tl.minimum(K - group * R, R))
            out = group * n64 + col
            tl.store(Top + out, total, mask=col < n64)
            tl.store(Meta + out, meta | (fail.to(tl.int32) << 5), mask=col < n64)
            tl.store(Sticky + group * tl.cdiv(n64, B) + block,
                     tl.max(fail.to(tl.int32), 0))

    @triton.jit
    def _digits(X, col, s, K, N, R: tl.constexpr, B: tl.constexpr, FULL: tl.constexpr):
        # Balanced radix 2^48. FULL uses a sixth input digit for untruncated values.
        a = tl.full((B,), 0, tl.int64)
        b = tl.full((B,), 0, tl.int64)
        c = tl.full((B,), 0, tl.int64)
        d = tl.full((B,), 0, tl.int64)
        e5 = tl.full((B,), 0, tl.int64)
        f = tl.full((B,), 0, tl.int64)
        meta = tl.full((B,), 0, tl.int32)
        for start in range(0, K, R):
            w = _tile(X, tl.arange(0, R).to(tl.int64) + start, col, K, N)
            exp, mant, pos = _split(w)
            if FULL:
                meta = meta | _or_axis(_meta(w, exp, mant < 0))
                u = mant
            else:
                cut = tl.minimum(tl.maximum(s - pos, 0), 24)
                u = mant - ((mant >> cut) << cut)
            signed = tl.where(w < 0, -u, u)
            carry = tl.full((R, B), 0, tl.int64)
            sums = ()
            for i in tl.static_range(5 + FULL):
                part = _piece(signed, pos - 48 * i) + carry
                carry = (part + 140737488355328) >> 48
                sums += (tl.sum(part - (carry << 48), 0),)
            a = a + sums[0]
            b = b + sums[1]
            c = c + sums[2]
            d = d + sums[3]
            e5 = e5 + sums[4]
            if FULL:
                f = f + sums[5]
        return a, b, c, d, e5, f, meta

    @triton.jit
    def _normal(top, s, digits):
        # Split signed sums BEFORE adding carry, even for INT64_MIN.
        carry = tl.full(top.shape, 0, tl.int64)
        result = ()
        for i in tl.static_range(6):
            v = digits[i]
            z = (v & 281474976710655) + carry + _piece(top, s - 48 * i)
            result += (z & 281474976710655,)
            carry = (v >> 48) + (z >> 48)
        return result + ((top >> tl.minimum(288 - s, 63)) + carry,)

    @triton.jit
    def _wide_word(digits):
        neg = digits[6] < 0
        carry = neg.to(tl.int64)
        h = tl.full(neg.shape, 0, tl.int64)
        l = tl.full(neg.shape, 0, tl.int64)
        below = tl.full(neg.shape, 0, tl.int32)
        prev = tl.full(neg.shape, 0, tl.int64)
        old = tl.full(neg.shape, 0, tl.int32)
        base = tl.full(neg.shape, 0, tl.int32)
        for i in tl.static_range(7):
            v = digits[i] & 281474976710655
            z = tl.where(neg, 281474976710655 - v, v) + carry
            carry = z >> 48
            cur = z & 281474976710655
            h = tl.where(cur != 0, cur, h)
            l = tl.where(cur != 0, prev, l)
            below = tl.where(cur != 0, old, below)
            base = tl.where(cur != 0, i * 48, base)
            old = old | (prev != 0).to(tl.int32)
            prev = cur
        return _round_pair(h, l, below != 0, base.to(tl.int64), neg)

    @triton.jit
    def _mw_e5_exact_reduce_and_finalize_kernel(X, Shift, Top, Meta, Sticky, Result, Flags,
                                              Index, Tails, K, N, Groups, Stride,
                                              ROLE: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
        # ROLE 0 standalone, 1 collapse local groups, 2 global certify, 3 finish with wire tails
        block = tl.program_id(0).to(tl.int64)
        n64 = tl.full((), N, tl.int64)
        stride64 = tl.full((), Stride, tl.int64)
        col = block * B + tl.arange(0, B).to(tl.int64)
        valid = col < n64
        s = tl.load(Shift + block).to(tl.int64)
        top = tl.full((B,), 0, tl.int64)
        meta = tl.full((B,), 0, tl.int32)
        if Groups == 1:
            top = tl.load(Top + col, mask=valid, other=0)
            meta = tl.load(Meta + col, mask=valid, other=0).to(tl.int32) & 31
        else:
            for start in range(0, Groups, R):
                rows = start + tl.arange(0, R).to(tl.int64)
                off = rows[:, None] * n64 + col[None, :]
                ok = (rows[:, None] < Groups) & valid[None, :]
                top = top + tl.sum(tl.load(Top + off, mask=ok, other=0), 0)
                meta = meta | _or_axis(tl.load(Meta + off, mask=ok, other=0).to(tl.int32))
        if ROLE == 1:
            tl.store(Result + col, top, mask=valid)
            tl.store(Flags + col, meta, mask=valid)
        elif ROLE == 2:
            fail = _failed(top, meta, s, K)
            tl.store(Sticky + block, tl.max(fail.to(tl.int32), 0))
        else:
            if ROLE == 0:
                if Groups == 1:
                    replay = tl.load(Sticky + block).to(tl.int32)
                else:
                    fail = _failed(top, meta, s, K)
                    replay = tl.max(fail.to(tl.int32), 0)
                    tl.store(Sticky + block, replay)
            else:
                replay = tl.load(Sticky + block).to(tl.int32)
            if replay == 1:
                if ROLE == 0:
                    digits = _digits(X, col, s, K, N, R, B, False)
                else:
                    off2 = tl.load(Index + block).to(tl.int64) + tl.arange(0, B).to(tl.int64)
                    digits = ()
                    for i in tl.static_range(5):
                        digits += (tl.load(Tails + off2 + i * stride64, mask=valid, other=0),)
                    digits += (tl.full((B,), 0, tl.int64),)
                word = _wide_word(_normal(top, s, digits))
            else:
                word = _round_pair(tl.where(top < 0, -top, top), top * 0, top != top, s, top < 0)
            tl.store(Result + col, _special(word, meta).to(tl.int32), mask=valid)

    @triton.jit
    def __export_kernel(X, Shift, Blocks, Digits, Meta, N, K, Stride, FULL: tl.constexpr,
                       R: tl.constexpr, B: tl.constexpr):
        idx = tl.program_id(0).to(tl.int64)
        n64 = tl.full((), N, tl.int64)
        stride64 = tl.full((), Stride, tl.int64)
        if FULL:
            block = idx
            s = tl.full((), 0, tl.int64)
        else:
            block = tl.load(Blocks + idx).to(tl.int64)
            s = tl.load(Shift + block).to(tl.int64)
        col = block * B + tl.arange(0, B).to(tl.int64)
        digits = _digits(X, col, s, K, N, R, B, FULL)
        if FULL:
            norm = _normal(tl.full((B,), 0, tl.int64), s, digits)
            for i in tl.static_range(7):
                tl.store(Digits + col + i * stride64, norm[i], mask=col < n64)
            tl.store(Meta + col, digits[6], mask=col < n64)
        else:
            for i in tl.static_range(5):
                off = idx * B + tl.arange(0, B).to(tl.int64) + i * stride64
                tl.store(Digits + off, digits[i], mask=col < n64)

    @triton.jit
    def __uniform_finish(Digits, Meta, Result, N, B: tl.constexpr):
        n64 = tl.full((), N, tl.int64)
        col = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B).to(tl.int64)
        digits = ()
        for i in tl.static_range(7):
            digits += (tl.load(Digits + col + i * n64, mask=col < n64, other=0),)
        flags = tl.load(Meta + col, mask=col < n64, other=0).to(tl.int32)
        out = _special(_wide_word(digits), flags)
        tl.store(Result + col, out.to(tl.int32), mask=col < n64)

    mw_e5_block_encode_kernel = _mw_e5_block_encode_kernel
    mw_e5_exact_reduce_and_finalize_kernel = _mw_e5_exact_reduce_and_finalize_kernel
    _export_kernel = __export_kernel
    _uniform_finish = __uniform_finish


def _empty(x, shape, dtype=None):
    if torch is None:
        raise RuntimeError("PyTorch is required for Triton MW-E5 kernels")
    if dtype is None:
        dtype = torch.uint8
    return torch.empty(shape, device=x.device, dtype=dtype)


def _blocks(n):
    return (n + B - 1) // B


def _check(x, device):
    if torch is None:
        raise RuntimeError("PyTorch is required for Triton MW-E5 kernels")
    if triton is None:
        raise RuntimeError("Triton required")
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.ndim != 2:
        raise TypeError("expected binary32 [local_K,N]")
    if x.device != device or not x.is_contiguous() or x.layout != torch.strided or x.is_neg():
        raise ValueError("need contiguous plain tensor on the active device")
    k, n = x.shape
    if not 1 <= k <= CAP or not 1 <= n <= 2**31 - B:
        raise ValueError("expected 1..65536 leaves and positive int32 tile offsets")
    return x.detach().view(torch.int32)


def _shifts(x):
    k, n = x.shape
    shift = _empty(x, _blocks(n))
    mw_e5_block_encode_kernel[(_blocks(n), 1)](x, shift, x, x, x, k, n, 1, TILE, B)
    return shift


def _encode(x, shift=None):
    k, n = x.shape
    g = (k + TILE - 1) // TILE
    inline = g == 1 and shift is None
    if shift is None:
        shift = _empty(x, _blocks(n)) if inline else _shifts(x)
    top = _empty(x, (g, n), torch.int64)
    meta = _empty(x, (g, n))
    sticky = _empty(x, (g, _blocks(n)))
    mw_e5_block_encode_kernel[(_blocks(n), g)](
        x, shift, top, meta, sticky, k, n, 0 if inline else 2, TILE, B)
    return shift, top, meta, sticky


def _final(x, encoded, role, k, index=None, tails=None):
    shift, top, meta, sticky = encoded
    n = x.shape[1]
    out = _empty(x, n, torch.int64 if role == 1 else torch.int32)
    flags = _empty(x, n) if role == 1 else sticky
    mw_e5_exact_reduce_and_finalize_kernel[(_blocks(n),)](
        x, shift, top, meta, sticky, out, flags, shift if index is None else index,
        top if tails is None else tails, k, n, top.numel() // n,
        0 if tails is None else tails.shape[1], role, TILE, B)
    return out, flags


def fused_mw_e5(x, *, return_flags=False):
    """Local binary32 [K,N] -> [N]. Canonical specials. No implicit device moves."""
    _load_kernels()
    if torch is None or triton is None:
        raise RuntimeError("PyTorch and Triton are required for GPU MW-E5 kernels")
    w = _check(x, torch.device("cuda", torch.cuda.current_device()))
    enc = _encode(w)
    out, _ = _final(w, enc, 0, w.shape[0])
    y = out.view(torch.float32)
    return (y, enc[3][0]) if return_flags else y


def _pack_planes(meta, planes):
    mask = torch.arange(planes, device=meta.device)[:, None]
    m = (meta.to(torch.int64)[None, :] >> mask) & 1
    p = torch.nn.functional.pad(m, (0, (-meta.numel()) % 8))
    return (p.reshape(planes, -1, 8) << torch.arange(8, device=meta.device)).sum(2).byte().flatten()


def _unpack_planes(data, n, planes):
    bits = torch.arange(8, device=data.device)
    m = ((data.reshape(planes, -1, 1).long() >> bits) & 1).reshape(planes, -1)[:, :n]
    return (m << torch.arange(planes, device=data.device)[:, None]).sum(0).byte()


# V3-A05 Transport.put/get. In base 2^48, 2m = 2^294 - 2^270.
# Add/subtract the low digit and a masked multiple of 2m, carrying before packing.
def _adjust(d, low, factor):
    z = d.clone()
    z[0] += low
    z[5] += factor * ((1 << 48) - (1 << 30))
    z[6] += factor * 63
    for i in range(6):
        z[i+1] += z[i] >> 48
        z[i] &= MASK
    return z


def _pack294(state):
    # Lane j starts at bit 294*j, least significant bit first, final padding zero.
    d, meta = state
    n = d.shape[1]
    minuszero = (meta & 1) == 0
    infnan = (meta & 28) != 0
    nan = ((meta & 4) != 0) | ((meta & 24) == 24)
    bias = torch.where(nan, 4, torch.where((meta & 16) != 0, 3, 2))
    low = torch.where(minuszero, 0, torch.where(infnan, bias, 1 + (d[6] < 0).long()))
    factor = (infnan | ((d[6] < 0) & ~minuszero)).long()
    v = _adjust(torch.where((infnan | minuszero)[None, :], 0, d), low, factor)
    sh = 8 * torch.arange(6, device=d.device)
    body = (v[:6].T[:, :, None] >> sh).byte().reshape(n, 36)
    rows = torch.cat((body, v[6].byte()[:, None]), 1)
    # Four 294-bit words occupy exactly 147 bytes. Adjacent codes share a byte.
    padded = torch.nn.functional.pad(rows, (0, 0, 0, (-n)%4)).reshape(-1, 4, 37)
    # Lane offsets 0, 36+6/8, 73+4/8, 110+2/8.
    out = padded[:,0].clone()
    for i in range(1,4):
        shift = 8-2*i
        cur = padded[:,i]
        out[:, -1] |= cur[:,0] << shift
        middle = (cur[:,:-1] >> (8-shift)) | (cur[:,1:] << shift)
        if i != 3:
            middle = torch.cat((middle, (cur[:,-1:] >> (8-shift))),1)
        out = torch.cat((out, middle),1)
    return out.flatten()[:(294*n+7)//8]


def _unpack294(buf, n):
    group = torch.nn.functional.pad(buf, (0, (-buf.numel())%147)).reshape(-1,147)
    rows = [group[:,:37]]
    for i in range(1,4):
        start = (294*i)//8
        shift = 8-2*i
        cur = group[:,start:start+37] >> shift
        cur = cur.clone()
        cur[:,:36] |= group[:,start+1:start+37] << (8-shift)
        if i != 3:
            cur[:,36] |= group[:,start+37] << (8-shift)
        rows.append(cur)
    octets = torch.stack(rows,1).reshape(-1,37)[:n]
    sh = 8*torch.arange(6,device=buf.device)
    lo = (octets[:,:36].reshape(n,6,6).long() << sh).sum(2).T
    v = torch.cat((lo, (octets[:,36].long() & 63)[None,:]))
    zero = (v == 0).all(0)
    # Compare against m+1 and 2m+2 without constructing a wide scalar on GPU.
    mid5 = (1 << 48) - (1 << 29)
    tail = (v[1:5] != 0).any(0) | (v[0] > 1)
    negative = (v[6] > 31) | ((v[6] == 31) & ((v[5] > mid5) | ((v[5] == mid5) & tail)))
    cutoff = (1 << 48) - (1 << 30)
    special = (v[6] == 63) & ((v[5] > cutoff) | ((v[5] == cutoff) & tail))
    exact = _adjust(v, -1-negative.long(), -negative.long())
    small = (exact[1:] == 0).all(0)
    unassigned = special & (~(small & ((exact[0] == 0) | (exact[0] == 1) | (exact[0] == 2))))
    if bool(unassigned.any().item()):
        raise ValueError("unassigned 294-bit wire code (> d + 3) rejected")
    status = torch.where(small & (exact[0] == 0), 9, torch.where(small & (exact[0]==1), 17, 5))
    meta = torch.where(zero,0,torch.where(special,status,1)).byte()
    return torch.where((zero | special)[None,:],0,exact), meta


def _merge294(a, b):
    v = a[0] + b[0]
    for i in range(6):
        v[i+1] += v[i] >> 48
        v[i] &= MASK
    return v, a[1] | b[1]


def _peer_global_rank(dist, group, local_peer):
    if group is not None:
        return dist.get_global_rank(group, local_peer)
    return local_peer


def _reduce(rank, world, dist, state, pack, unpack, merge, group=None):
    # No NCCL arithmetic collective; honours sub-communicator `group` when provided (`B04-F04`).
    step = 1
    while step < world:
        buf = pack(state).contiguous()
        if rank & step:
            dist.send(buf, dst=_peer_global_rank(dist, group, rank - step), group=group)
            break
        peer = torch.empty_like(buf)
        dist.recv(peer, src=_peer_global_rank(dist, group, rank + step), group=group)
        state = merge(state, unpack(peer))
        step *= 2
    return state


def _fan(rank, world, dist, buf, group=None):
    step = world // 2
    while step:
        if rank % step == 0:
            if rank & step:
                dist.recv(buf, src=_peer_global_rank(dist, group, rank - step), group=group)
            else:
                dist.send(buf, dst=_peer_global_rank(dist, group, rank + step), group=group)
        step //= 2
    return buf


def _identity(x):
    return x


def _header(local, step, mode, specials, device, dist, world, group=None):
    try:
        x = _check(local, device)
        if type(step) is not int or not 0 <= step < 2**62:
            raise ValueError("bad step")
        if type(mode) is not str or mode not in ("adaptive", "uniform294") or type(specials) is not bool:
            raise ValueError("bad profile")
        if not specials and bool((((x >> 23) & 255) == 255).any().item()):
            raise ValueError("nonfinite in finite-only mode")
        fields = [1, step, x.shape[1], int(mode == "uniform294"), int(specials), x.shape[0]]
    except (RuntimeError, ValueError, TypeError, OverflowError):
        fields = [0] * 6
        x = None
    h = torch.tensor(fields, dtype=torch.int64, device=device)
    peers = [torch.empty_like(h) for _ in range(world)]
    dist.all_gather(peers, h, group=group)
    rows = torch.stack(peers).cpu().tolist()
    k = sum(row[-1] for row in rows)
    if any(row[0] != 1 or row[:-1] != rows[0][:-1] for row in rows) or not 1 <= k <= CAP:
        raise ValueError("inconsistent step/width/profile, bad input or invalid total K")
    return x, k


def _uniform(x, rank, world, dist, group=None):
    k, n = x.shape
    d = _empty(x, (7, n), torch.int64)
    meta = _empty(x, n)
    _export_kernel[(_blocks(n),)](x, meta, meta, d, meta, n, k, n, True, TILE, B)
    d, meta = _reduce(rank, world, dist, (d, meta), _pack294, lambda t: _unpack294(t, n), _merge294, group=group)
    out = _empty(x, n, torch.int32)
    if rank == 0:
        _uniform_finish[(_blocks(n),)](d, meta, out, n, B)
    return _fan(rank, world, dist, out, group=group)


def _adaptive(x, k, rank, world, dist, specials, group=None):
    local_k, n = x.shape
    sh = _reduce(rank, world, dist, _shifts(x), _identity, _identity, torch.maximum, group=group)
    _fan(rank, world, dist, sh, group=group)
    enc = _encode(x, sh)
    if enc[1].shape[0] == 1:
        part = (enc[1][0], enc[2][0] & 31)
    else:
        part = _final(x, enc, 1, local_k)
    planes = 5 if specials else 2

    def pack(state):
        return torch.cat((state[0].view(torch.uint8), _pack_planes(state[1], planes)))

    def unpack(buf):
        return buf[:8*n].view(torch.int64), _unpack_planes(buf[8*n:], n, planes)

    def combine(a, b):
        return a[0] + b[0], a[1] | b[1]

    top, meta = _reduce(rank, world, dist, part, pack, unpack, combine, group=group)
    sticky = _empty(x, _blocks(n))
    merged = (sh, top, meta, sticky)
    if rank == 0:
        _final(x, merged, 2, k)
    _fan(rank, world, dist, sticky, group=group)
    ids = torch.nonzero(sticky, as_tuple=False).flatten()
    tails = None
    index = None
    if ids.numel():
        # Nonzero gives ordered block IDs. A short last block is never padded on wire.
        counts = ((sh[ids].long() + 49) // 48).repeat_interleave(B)
        width = ids.numel() * B - ((-n) % B) * int(sticky[-1].item())
        use = torch.arange(5, device=x.device)[:, None] < counts[None, :width]
        index = (sticky.long().cumsum(0) - 1) * B
        data = _empty(x, (5, width), torch.int64)
        _export_kernel[(ids.numel(),)](x, sh, ids, data, meta, n, local_k, width, False, TILE, B)
        compact = _reduce(rank, world, dist, data[use], _identity, _identity, torch.add, group=group)
        if rank == 0:
            tails = torch.zeros_like(data)
            tails[use] = compact
    if rank == 0:
        out, _ = _final(x, merged, 3, k, index, tails)
    else:
        out = _empty(x, n, torch.int32)
    return _fan(rank, world, dist, out, group=group)


class DeterministicNCCLAllReduceMWE5:
    """One process per current GPU, optional NCCL sub-communicator `process_group`, serialized calls."""
    def __init__(self, mode="adaptive", *, canonical_specials=True, process_group=None):
        self.mode = mode
        self.canonical_specials = canonical_specials
        self.process_group = process_group

    def _runtime(self):
        _load_kernels()
        if torch is None or triton is None:
            raise RuntimeError("PyTorch and Triton are required for GPU MW-E5 kernels")
        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_backend(self.process_group) != "nccl":
            raise RuntimeError("initialize a default NCCL group first")
        return dist, torch.device("cuda", torch.cuda.current_device())

    def __call__(self, local, *, step_id):
        dist, device = self._runtime()
        rank = dist.get_rank(self.process_group)
        world = dist.get_world_size(self.process_group)
        if world < 2 or world > 65536 or (world & (world - 1)) != 0:
            raise ValueError("expected power-of-two GPU world size in [2, 65536]")
        x, k = _header(
            local, step_id, self.mode, self.canonical_specials, device, dist, world, group=self.process_group
        )
        if self.mode == "uniform294":
            y = _uniform(x, rank, world, dist, group=self.process_group)
        else:
            y = _adaptive(x, k, rank, world, dist, self.canonical_specials, group=self.process_group)
        return y.view(torch.float32)


from .mw_e5 import FRONTIER_FORMAT_WIRE_BITS, mw_e5_single_int64_frontier_reduce  # noqa: E402,F401
