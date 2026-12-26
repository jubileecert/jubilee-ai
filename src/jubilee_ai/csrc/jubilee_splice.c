/* SPDX-License-Identifier: Apache-2.0
 * D05 SPLICE Bare-Metal Freestanding C99 Compressed 256-Bit Binary Merkle Radix Engine.
 *
 * 100% HEADERLESS FREESTANDING C99 (zero libc headers, zero malloc/free, optional OpenMP).
 * Compiles cleanly everywhere (Linux/macOS/Windows/WASM) with `-std=c99 -O3 -Wall -Wextra -Werror -Wpedantic`.
 *
 * 100% bit-identical roots and authentication-path wire bytes to `jubilee_ai/splice_radix.py`:
 *   - Empty tree hash: SHA256(0x00)
 *   - Leaf hash:       SHA256(0x01 || K_32 || V_32)                  [65 bytes]
 *   - Fork hash:       SHA256(0x02 || byte(i) || L_32 || R_32)       [66 bytes]
 *   - Sealed root:     SHA256(0x03 || cfg_32 || u64_be(n) || H_32)   [73 bytes]
 *   - Wire proof:      u64_be(0) [empty] OR u64_be(n) || K_term || V_term || (byte(i) || sib_h)*
 *
 * Order-independent (Hot == Cold, DelSHA == 0). Caller owns flat node arena memory.
 */
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define API __declspec(dllexport)
#elif defined(__wasm__)
#define API __attribute__((visibility("default")))
#else
#define API
#endif

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;
typedef char splice_sizes[(sizeof(u16)==2 && sizeof(u32)==4 && sizeof(u64)==8 && (u8)~0u==255u) ? 1 : -1];

#define SPLICE_NONE 0xffffffffu

/* -------------------------------------------------------------------------
 * Headerless Byte Helpers & Embedded FIPS 180-4 SHA-256
 * ------------------------------------------------------------------------- */

static void copy32(u8 *dst, const u8 *src) {
    u32 i;
    for (i = 0u; i < 32u; i++) dst[i] = src[i];
}

static void zero32(u8 *dst) {
    u32 i;
    for (i = 0u; i < 32u; i++) dst[i] = 0u;
}

static int cmp32(const u8 *a, const u8 *b) {
    u32 i;
    for (i = 0u; i < 32u; i++) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

static int eq32(const u8 *a, const u8 *b) {
    u32 i;
    u8 diff = 0u;
    for (i = 0u; i < 32u; i++) diff |= (u8)(a[i] ^ b[i]);
    return diff == 0u ? 1 : 0;
}

static const u32 SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static u32 rotr32(u32 x, u32 n) {
    return (x >> n) | (x << (32u - n));
}

static u32 load_be32(const u8 *p) {
    return ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | (u32)p[3];
}

static void store_be32(u8 *p, u32 v) {
    p[0] = (u8)(v >> 24);
    p[1] = (u8)(v >> 16);
    p[2] = (u8)(v >> 8);
    p[3] = (u8)(v);
}

static void store_be64(u8 *p, u64 v) {
    store_be32(p, (u32)(v >> 32));
    store_be32(p + 4, (u32)(v & 0xffffffffu));
}

static u64 load_be64(const u8 *p) {
    return ((u64)load_be32(p) << 32) | (u64)load_be32(p + 4);
}

static void sha256_compress(u32 state[8], const u8 block[64]) {
    u32 w[64];
    u32 a, b, c, d, e, f, g, h;
    int i;
    for (i = 0; i < 16; i++) {
        w[i] = load_be32(block + i * 4);
    }
    for (i = 16; i < 64; i++) {
        u32 s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        u32 s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = state[0]; b = state[1]; c = state[2]; d = state[3];
    e = state[4]; f = state[5]; g = state[6]; h = state[7];
    for (i = 0; i < 64; i++) {
        u32 S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        u32 ch = (e & f) ^ ((~e) & g);
        u32 t1 = h + S1 + ch + SHA256_K[i] + w[i];
        u32 S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        u32 maj = (a & b) ^ (a & c) ^ (b & c);
        u32 t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_oneshot(const u8 *data, u32 len, u8 out[32]) {
    u32 st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    u8 blk[64];
    u32 pos = 0u;
    u32 rem, i;
    while (len - pos >= 64u) {
        sha256_compress(st, data + pos);
        pos += 64u;
    }
    rem = len - pos;
    for (i = 0u; i < 64u; i++) blk[i] = 0u;
    for (i = 0u; i < rem; i++) blk[i] = data[pos + i];
    blk[rem] = 0x80u;
    if (rem >= 56u) {
        sha256_compress(st, blk);
        for (i = 0u; i < 64u; i++) blk[i] = 0u;
    }
    store_be64(blk + 56, (u64)len * 8ULL);
    sha256_compress(st, blk);
    for (i = 0u; i < 8u; i++) store_be32(out + i * 4u, st[i]);
}

static void splice_c_empty_hash(u8 out[32]) {
    u8 z = 0x00u;
    sha256_oneshot(&z, 1u, out);
}

static void splice_c_leaf_hash(const u8 k[32], const u8 v[32], u8 out[32]) {
    u8 buf[65];
    buf[0] = 0x01u;
    copy32(buf + 1, k);
    copy32(buf + 33, v);
    sha256_oneshot(buf, 65u, out);
}

static void splice_c_fork_hash(u8 bit, const u8 l[32], const u8 r[32], u8 out[32]) {
    u8 buf[66];
    buf[0] = 0x02u;
    buf[1] = bit;
    copy32(buf + 2, l);
    copy32(buf + 34, r);
    sha256_oneshot(buf, 66u, out);
}

static void splice_c_seal(const u8 cfg[32], u64 n, const u8 h[32], u8 out[32]) {
    u8 buf[73];
    buf[0] = 0x03u;
    copy32(buf + 1, cfg);
    store_be64(buf + 33, n);
    copy32(buf + 41, h);
    sha256_oneshot(buf, 73u, out);
}

/* -------------------------------------------------------------------------
 * 256-Bit Big-Endian Key Bit Helpers & In-Place O(N log N) Heapsort
 * ------------------------------------------------------------------------- */

static int key_get_bit(const u8 k[32], u32 bit) {
    return (k[bit >> 3] >> (7u - (bit & 7u))) & 1;
}

static u32 key_first_diff_bit(const u8 a[32], const u8 b[32]) {
    u32 i;
    for (i = 0u; i < 32u; i++) {
        u8 x = (u8)(a[i] ^ b[i]);
        if (x != 0u) {
            u32 bit = i << 3;
            u8 mask = 0x80u;
            while ((x & mask) == 0u) {
                bit++;
                mask >>= 1;
            }
            return bit;
        }
    }
    return 256u;
}

/* Zero-allocation worst-case O(N log N) iterative heapsort of index array by 32-byte key */
static void heapsort_indices_by_key(u32 *idx, u32 n, const u8 *keys32) {
    u32 start, end;
    if (n <= 1u) return;
    start = n >> 1;
    while (start > 0u) {
        u32 root = --start;
        while (root < (n >> 1) && (u64)root * 2ULL + 1ULL < (u64)n) {
            u32 child = (root << 1) + 1u;
            u32 swap_i = root;
            if (cmp32(keys32 + (u64)idx[swap_i] * 32ULL, keys32 + (u64)idx[child] * 32ULL) < 0) {
                swap_i = child;
            }
            if (child + 1u < n &&
                cmp32(keys32 + (u64)idx[swap_i] * 32ULL, keys32 + (u64)idx[child + 1u] * 32ULL) < 0) {
                swap_i = child + 1u;
            }
            if (swap_i == root) break;
            {
                u32 tmp = idx[root];
                idx[root] = idx[swap_i];
                idx[swap_i] = tmp;
            }
            root = swap_i;
        }
    }
    end = n - 1u;
    while (end > 0u) {
        u32 root = 0u;
        {
            u32 tmp = idx[end];
            idx[end] = idx[0];
            idx[0] = tmp;
        }
        while (root < (end >> 1) && (u64)root * 2ULL + 1ULL < (u64)end) {
            u32 child = (root << 1) + 1u;
            u32 swap_i = root;
            if (cmp32(keys32 + (u64)idx[swap_i] * 32ULL, keys32 + (u64)idx[child] * 32ULL) < 0) {
                swap_i = child;
            }
            if (child + 1u < end &&
                cmp32(keys32 + (u64)idx[swap_i] * 32ULL, keys32 + (u64)idx[child + 1u] * 32ULL) < 0) {
                swap_i = child + 1u;
            }
            if (swap_i == root) break;
            {
                u32 tmp = idx[root];
                idx[root] = idx[swap_i];
                idx[swap_i] = tmp;
            }
            root = swap_i;
        }
        end--;
    }
}

/* -------------------------------------------------------------------------
 * Caller-Owned Flat Node Arena (120 bytes/node, zero heap allocation!)
 * ------------------------------------------------------------------------- */

typedef struct {
    u8 lo[32];
    u8 val[32];
    u8 h[32];
    u64 n;
    u32 left;
    u32 right;
    u32 bit;
    u32 _pad;
} SpliceNode;

API u32 splice_c_node_bytes(void) {
    return (u32)sizeof(SpliceNode);
}

API int splice_c_omp_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static u32 build_sorted_range(
    SpliceNode *nodes,
    u32 *used,
    u32 cap,
    u32 a,
    u32 b
) {
    u32 bit, lo_i, hi_i, mid, left_id, right_id, fork_id;
    if (b <= a) return SPLICE_NONE;
    if (b - a == 1u) return a;

    bit = key_first_diff_bit(nodes[a].lo, nodes[b - 1u].lo);
    lo_i = a;
    hi_i = b;
    while (lo_i < hi_i) {
        u32 m = lo_i + ((hi_i - lo_i) >> 1);
        if (key_get_bit(nodes[m].lo, bit)) {
            hi_i = m;
        } else {
            lo_i = m + 1u;
        }
    }
    mid = lo_i;
    left_id = build_sorted_range(nodes, used, cap, a, mid);
    right_id = build_sorted_range(nodes, used, cap, mid, b);
    if (left_id == SPLICE_NONE) return right_id;
    if (right_id == SPLICE_NONE) return left_id;
    if (*used >= cap) return SPLICE_NONE;

    fork_id = (*used)++;
    copy32(nodes[fork_id].lo, nodes[left_id].lo);
    zero32(nodes[fork_id].val);
    nodes[fork_id].bit = bit;
    nodes[fork_id].left = left_id;
    nodes[fork_id].right = right_id;
    nodes[fork_id].n = nodes[left_id].n + nodes[right_id].n;
    splice_c_fork_hash((u8)bit, nodes[left_id].h, nodes[right_id].h, nodes[fork_id].h);
    return fork_id;
}

/* Build canonical compressed radix tree into caller-owned `arena` (cap >= 2*count).
 * `order_scratch` is a caller-owned u32[count] scratch array.
 * Returns 0 on success, <0 on error (e.g., duplicate key or insufficient arena cap).
 */
API int splice_c_build_cold(
    const u8 *keys32,
    const u8 *vals32,
    u32 count,
    void *arena_buf,
    u32 arena_cap,
    u32 *order_scratch,
    u32 *out_used,
    u32 *out_root
) {
    SpliceNode *nodes = (SpliceNode *)arena_buf;
    u32 i, used;
    if (!out_used || !out_root) return -1;
    if (count == 0u) {
        *out_used = 0u;
        *out_root = SPLICE_NONE;
        return 0;
    }
    if (!keys32 || !vals32 || !nodes || !order_scratch || count > 0x7ffffffeu || (u64)arena_cap < (u64)count * 2ULL) {
        return -1;
    }
    for (i = 0u; i < count; i++) order_scratch[i] = i;
    heapsort_indices_by_key(order_scratch, count, keys32);

    /* Reject duplicate keys */
    for (i = 1u; i < count; i++) {
        if (eq32(keys32 + (u64)order_scratch[i - 1u] * 32ULL,
                 keys32 + (u64)order_scratch[i] * 32ULL)) {
            return -2;
        }
    }

    {
        i64 ii;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (count >= 4096u)
#endif
        for (ii = 0; ii < (i64)count; ii++) {
            u32 orig = order_scratch[ii];
            SpliceNode *nd = &nodes[ii];
            copy32(nd->lo, keys32 + (u64)orig * 32ULL);
            copy32(nd->val, vals32 + (u64)orig * 32ULL);
            nd->n = 1ULL;
            nd->left = SPLICE_NONE;
            nd->right = SPLICE_NONE;
            nd->bit = 256u;
            nd->_pad = 0u;
            splice_c_leaf_hash(nd->lo, nd->val, nd->h);
        }
    }
    used = count;
    *out_root = build_sorted_range(nodes, &used, arena_cap, 0u, count);
    *out_used = used;
    return (*out_root == SPLICE_NONE) ? -3 : 0;
}

API u64 splice_c_count(const void *arena_buf, u32 root) {
    const SpliceNode *nodes = (const SpliceNode *)arena_buf;
    if (!nodes || root == SPLICE_NONE) return 0ULL;
    return nodes[root].n;
}

API int splice_c_root(const void *arena_buf, u32 root, const u8 *cfg32, u8 *out_root32) {
    const SpliceNode *nodes = (const SpliceNode *)arena_buf;
    u8 eh[32];
    if (!cfg32 || !out_root32) return -1;
    if (!nodes && root != SPLICE_NONE) return -1;
    if (root == SPLICE_NONE) {
        splice_c_empty_hash(eh);
        splice_c_seal(cfg32, 0ULL, eh, out_root32);
    } else {
        splice_c_seal(cfg32, nodes[root].n, nodes[root].h, out_root32);
    }
    return 0;
}

API int splice_c_prove(
    const void *arena_buf,
    u32 root,
    const u8 *key32,
    u8 *out_buf,
    u32 max_len,
    u32 *out_len
) {
    const SpliceNode *nodes = (const SpliceNode *)arena_buf;
    u8 path_bits[256];
    u32 path_sibs[256];
    u32 depth = 0u, cur, pos, need, d;
    if (!key32 || !out_buf || !out_len) return -1;
    if (!nodes && root != SPLICE_NONE) return -1;
    if (root == SPLICE_NONE) {
        if (max_len < 8u) return -2;
        store_be64(out_buf, 0ULL);
        *out_len = 8u;
        return 0;
    }
    cur = root;
    while (cur != SPLICE_NONE && nodes[cur].bit < 256u) {
        const SpliceNode *nd = &nodes[cur];
        if (depth >= 256u) return -3;
        path_bits[depth] = (u8)nd->bit;
        if (key_get_bit(key32, nd->bit)) {
            path_sibs[depth] = nd->left;
            cur = nd->right;
        } else {
            path_sibs[depth] = nd->right;
            cur = nd->left;
        }
        if (cur == SPLICE_NONE || path_sibs[depth] == SPLICE_NONE) return -3;
        depth++;
    }
    if (cur == SPLICE_NONE) return -3;
    need = 72u + depth * 33u;
    if (max_len < need) return -2;
    store_be64(out_buf, nodes[root].n);
    copy32(out_buf + 8, nodes[cur].lo);
    copy32(out_buf + 40, nodes[cur].val);
    pos = 72u;
    for (d = 0u; d < depth; d++) {
        if (path_sibs[d] == SPLICE_NONE) return -3;
        out_buf[pos++] = path_bits[d];
        copy32(out_buf + pos, nodes[path_sibs[d]].h);
        pos += 32u;
    }
    *out_len = need;
    return 0;
}

/* Fail-closed C99 verifier matching splice_radix.py::splice_verify bit-for-bit.
 * Returns 1 if valid, 0 if invalid.
 */
API int splice_c_verify(
    const u8 *cfg32,
    const u8 *expected32,
    const u8 *key32,
    const u8 *val32_opt,
    const u8 *proof,
    u32 proof_len,
    const u8 *deleted_root32_opt
) {
    u64 n;
    u32 m, p;
    const u8 *j_key;
    const u8 *v_val;
    u8 h[32], after[32], sealed[32], eh[32];
    int has_after = 0;
    u32 prev = 256u;
    int key_match;

    if (!cfg32 || !expected32 || !key32 || !proof || proof_len < 8u || proof_len > (72u + 33u * 256u)) {
        return 0;
    }
    n = load_be64(proof);
    if (n == 0ULL) {
        if (proof_len != 8u || val32_opt != 0 || deleted_root32_opt != 0) return 0;
        splice_c_empty_hash(eh);
        splice_c_seal(cfg32, 0ULL, eh, sealed);
        return eq32(sealed, expected32);
    }
    if (proof_len < 72u) return 0;
    if (((proof_len - 72u) % 33u) != 0u) return 0;
    m = (proof_len - 72u) / 33u;
    if ((u64)m >= n || ((m == 0u) != (n == 1ULL))) return 0;

    j_key = proof + 8;
    v_val = proof + 40;
    key_match = eq32(j_key, key32);
    if (key_match != (val32_opt != 0)) return 0;
    if (val32_opt != 0 && !eq32(v_val, val32_opt)) return 0;

    splice_c_leaf_hash(j_key, v_val, h);
    if (m > 0u) {
        p = proof_len;
        while (p > 72u) {
            u8 bit;
            const u8 *sib;
            int right;
            p -= 33u;
            bit = proof[p];
            sib = proof + p + 1u;
            if ((u32)bit >= prev) return 0;
            if (key_get_bit(j_key, (u32)bit) != key_get_bit(key32, (u32)bit)) return 0;
            prev = (u32)bit;
            right = key_get_bit(key32, (u32)bit);
            if (right) {
                splice_c_fork_hash(bit, sib, h, h);
            } else {
                splice_c_fork_hash(bit, h, sib, h);
            }
            if (deleted_root32_opt != 0) {
                if (!has_after) {
                    copy32(after, sib);
                    has_after = 1;
                } else if (right) {
                    splice_c_fork_hash(bit, sib, after, after);
                } else {
                    splice_c_fork_hash(bit, after, sib, after);
                }
            }
        }
    }
    splice_c_seal(cfg32, n, h, sealed);
    if (!eq32(sealed, expected32)) return 0;
    if (deleted_root32_opt == 0) return 1;
    if (val32_opt == 0) return 0;
    if (m > 0u && has_after) {
        splice_c_seal(cfg32, n - 1ULL, after, sealed);
    } else {
        splice_c_empty_hash(eh);
        splice_c_seal(cfg32, n - 1ULL, eh, sealed);
    }
    return eq32(sealed, deleted_root32_opt);
}

static void zero_node(SpliceNode *nd) {
    volatile u8 *p = (volatile u8 *)nd;
    u32 i;
    for (i = 0u; i < (u32)sizeof(SpliceNode); i++) {
        p[i] = 0u;
    }
}

static u32 delete_one_rec(
    SpliceNode *nodes,
    u32 cur,
    const u8 key32[32],
    u8 *out_val32,
    int *deleted
) {
    SpliceNode *nd;
    if (cur == SPLICE_NONE) return SPLICE_NONE;
    nd = &nodes[cur];
    if (nd->bit >= 256u) {
        if (eq32(nd->lo, key32)) {
            if (out_val32) copy32(out_val32, nd->val);
            zero_node(nd);
            *deleted = 1;
            return SPLICE_NONE;
        }
        return cur;
    }
    if (key_get_bit(key32, nd->bit)) {
        u32 nr = delete_one_rec(nodes, nd->right, key32, out_val32, deleted);
        if (!(*deleted)) return cur;
        if (nr == SPLICE_NONE) {
            u32 keep = nd->left;
            zero_node(nd);
            return keep;
        }
        nd->right = nr;
    } else {
        u32 nl = delete_one_rec(nodes, nd->left, key32, out_val32, deleted);
        if (!(*deleted)) return cur;
        if (nl == SPLICE_NONE) {
            u32 keep = nd->right;
            zero_node(nd);
            return keep;
        }
        nd->left = nl;
    }
    copy32(nd->lo, nodes[nd->left].lo);
    nd->n = nodes[nd->left].n + nodes[nd->right].n;
    splice_c_fork_hash((u8)nd->bit, nodes[nd->left].h, nodes[nd->right].h, nd->h);
    return cur;
}

API int splice_c_delete_one(
    void *arena_buf,
    u32 *io_root,
    const u8 *key32,
    u8 *out_val32_opt
) {
    SpliceNode *nodes = (SpliceNode *)arena_buf;
    int deleted = 0;
    if (!nodes || !io_root || !key32) return -1;
    *io_root = delete_one_rec(nodes, *io_root, key32, out_val32_opt, &deleted);
    return deleted;
}

static u32 insert_one_rec(
    SpliceNode *nodes,
    u32 *io_used,
    u32 cap,
    u32 cur,
    const u8 key32[32],
    const u8 val32[32],
    int *inserted,
    int *err
) {
    if (cur == SPLICE_NONE) {
        u32 lid;
        SpliceNode *nd;
        if (*io_used >= cap) { *err = -2; return SPLICE_NONE; }
        lid = (*io_used)++;
        nd = &nodes[lid];
        copy32(nd->lo, key32);
        copy32(nd->val, val32);
        nd->n = 1ULL;
        nd->left = SPLICE_NONE;
        nd->right = SPLICE_NONE;
        nd->bit = 256u;
        nd->_pad = 0u;
        splice_c_leaf_hash(key32, val32, nd->h);
        *inserted = 1;
        return lid;
    }
    {
        u32 diff = key_first_diff_bit(key32, nodes[cur].lo);
        u32 cur_bit = nodes[cur].bit;
        if (diff == 256u && cur_bit == 256u) {
            *inserted = 0;
            return cur;
        }
        if (diff < cur_bit) {
            u32 lid, fid;
            SpliceNode *lnd, *fnd;
            if (*io_used > cap || cap - *io_used < 2u) { *err = -2; return cur; }
            lid = (*io_used)++;
            fid = (*io_used)++;
            lnd = &nodes[lid];
            copy32(lnd->lo, key32);
            copy32(lnd->val, val32);
            lnd->n = 1ULL;
            lnd->left = SPLICE_NONE;
            lnd->right = SPLICE_NONE;
            lnd->bit = 256u;
            lnd->_pad = 0u;
            splice_c_leaf_hash(key32, val32, lnd->h);

            fnd = &nodes[fid];
            fnd->bit = diff;
            fnd->_pad = 0u;
            zero32(fnd->val);
            if (key_get_bit(key32, diff)) {
                fnd->left = cur;
                fnd->right = lid;
            } else {
                fnd->left = lid;
                fnd->right = cur;
            }
            copy32(fnd->lo, nodes[fnd->left].lo);
            fnd->n = nodes[fnd->left].n + nodes[fnd->right].n;
            splice_c_fork_hash((u8)diff, nodes[fnd->left].h, nodes[fnd->right].h, fnd->h);
            *inserted = 1;
            return fid;
        }
        if (key_get_bit(key32, cur_bit)) {
            u32 nr = insert_one_rec(nodes, io_used, cap, nodes[cur].right, key32, val32, inserted, err);
            if (*err != 0 || !(*inserted)) return cur;
            nodes[cur].right = nr;
        } else {
            u32 nl = insert_one_rec(nodes, io_used, cap, nodes[cur].left, key32, val32, inserted, err);
            if (*err != 0 || !(*inserted)) return cur;
            nodes[cur].left = nl;
        }
        copy32(nodes[cur].lo, nodes[nodes[cur].left].lo);
        nodes[cur].n = nodes[nodes[cur].left].n + nodes[nodes[cur].right].n;
        splice_c_fork_hash((u8)cur_bit, nodes[nodes[cur].left].h, nodes[nodes[cur].right].h, nodes[cur].h);
        return cur;
    }
}

API int splice_c_insert_one(
    void *arena_buf,
    u32 *io_used,
    u32 arena_cap,
    u32 *io_root,
    const u8 *key32,
    const u8 *val32
) {
    SpliceNode *nodes = (SpliceNode *)arena_buf;
    int inserted = 0, err = 0;
    if (!nodes || !io_used || !io_root || !key32 || !val32) return -1;
    *io_root = insert_one_rec(nodes, io_used, arena_cap, *io_root, key32, val32, &inserted, &err);
    return err ? err : inserted;
}

static u32 delete_batch_rec(
    SpliceNode *nodes,
    u32 cur,
    const u8 *keys32,
    const u32 *sorted_idx,
    u32 a,
    u32 b,
    u64 *del_cnt
) {
    SpliceNode *nd;
    u32 bit, lo_i, hi_i, mid, sub_a, sub_b, l, r;
    if (cur == SPLICE_NONE || a >= b) return cur;
    nd = &nodes[cur];
    if (nd->bit >= 256u) {
        lo_i = a;
        hi_i = b;
        while (lo_i < hi_i) {
            u32 m = lo_i + ((hi_i - lo_i) >> 1);
            int cmp = cmp32(keys32 + (u64)sorted_idx[m] * 32ULL, nd->lo);
            if (cmp == 0) {
                zero_node(nd);
                (*del_cnt)++;
                return SPLICE_NONE;
            }
            if (cmp < 0) lo_i = m + 1u;
            else hi_i = m;
        }
        return cur;
    }

    bit = nd->bit;
    l = a; r = b;
    while (l < r) {
        u32 m = l + ((r - l) >> 1);
        const u8 *km = keys32 + (u64)sorted_idx[m] * 32ULL;
        u32 d = key_first_diff_bit(km, nd->lo);
        if (d < bit && !key_get_bit(km, d)) l = m + 1u;
        else r = m;
    }
    sub_a = l;
    l = sub_a; r = b;
    while (l < r) {
        u32 m = l + ((r - l) >> 1);
        const u8 *km = keys32 + (u64)sorted_idx[m] * 32ULL;
        u32 d = key_first_diff_bit(km, nd->lo);
        if (d < bit && key_get_bit(km, d)) r = m;
        else l = m + 1u;
    }
    sub_b = l;
    if (sub_a >= sub_b) return cur;

    lo_i = sub_a; hi_i = sub_b;
    while (lo_i < hi_i) {
        u32 m = lo_i + ((hi_i - lo_i) >> 1);
        if (key_get_bit(keys32 + (u64)sorted_idx[m] * 32ULL, bit)) hi_i = m;
        else lo_i = m + 1u;
    }
    mid = lo_i;
    {
        u64 before = *del_cnt;
        u32 nl = delete_batch_rec(nodes, nd->left, keys32, sorted_idx, sub_a, mid, del_cnt);
        u32 nr = delete_batch_rec(nodes, nd->right, keys32, sorted_idx, mid, sub_b, del_cnt);
        if (*del_cnt == before) return cur;
        if (nl == SPLICE_NONE) {
            zero_node(nd);
            return nr;
        }
        if (nr == SPLICE_NONE) {
            zero_node(nd);
            return nl;
        }
        nd->left = nl;
        nd->right = nr;
        copy32(nd->lo, nodes[nl].lo);
        nd->n = nodes[nl].n + nodes[nr].n;
        splice_c_fork_hash((u8)bit, nodes[nl].h, nodes[nr].h, nd->h);
        return cur;
    }
}

static u32 compact_rec(
    const SpliceNode *src,
    u32 cur,
    SpliceNode *dst,
    u32 *io_dst_used,
    u32 dst_cap,
    int *err
) {
    u32 nl, nr, out_id;
    if (cur == SPLICE_NONE) return SPLICE_NONE;
    if (src[cur].bit == 256u) {
        if (*io_dst_used >= dst_cap) { *err = -2; return SPLICE_NONE; }
        out_id = (*io_dst_used)++;
        dst[out_id] = src[cur];
        return out_id;
    }
    nl = compact_rec(src, src[cur].left, dst, io_dst_used, dst_cap, err);
    if (*err != 0) return SPLICE_NONE;
    nr = compact_rec(src, src[cur].right, dst, io_dst_used, dst_cap, err);
    if (*err != 0) return SPLICE_NONE;
    if (*io_dst_used >= dst_cap) { *err = -2; return SPLICE_NONE; }
    out_id = (*io_dst_used)++;
    dst[out_id] = src[cur];
    dst[out_id].left = nl;
    dst[out_id].right = nr;
    return out_id;
}

/* Compact live nodes reachable from src_root into a distinct, non-overlapping dst_arena. */
API int splice_c_compact(
    const void *src_arena,
    u32 src_root,
    void *dst_arena,
    u32 dst_cap,
    u32 *out_dst_used,
    u32 *out_dst_root
) {
    u32 dst_used = 0u, dst_root;
    int err = 0;
    if (!src_arena || !dst_arena || src_arena == dst_arena || !out_dst_used || !out_dst_root) return -1;
    if (src_root == SPLICE_NONE) {
        *out_dst_used = 0u;
        *out_dst_root = SPLICE_NONE;
        return 0;
    }
    dst_root = compact_rec(
        (const SpliceNode *)src_arena,
        src_root,
        (SpliceNode *)dst_arena,
        &dst_used,
        dst_cap,
        &err
    );
    if (err != 0) return err;
    *out_dst_used = dst_used;
    *out_dst_root = dst_root;
    return 0;
}

API int splice_c_delete_batch(
    void *arena_buf,
    u32 *io_root,
    const u8 *keys32,
    u32 count,
    u32 *order_scratch,
    u64 *out_deleted_count
) {
    SpliceNode *nodes = (SpliceNode *)arena_buf;
    u32 i, unique_n = 0u;
    u64 del_cnt = 0ULL;
    if (!nodes || !io_root) return -1;
    if (count == 0u) {
        if (out_deleted_count) *out_deleted_count = 0ULL;
        return 0;
    }
    if (!keys32 || !order_scratch) return -1;
    for (i = 0u; i < count; i++) order_scratch[i] = i;
    heapsort_indices_by_key(order_scratch, count, keys32);
    for (i = 0u; i < count; i++) {
        if (unique_n == 0u ||
            !eq32(keys32 + (u64)order_scratch[unique_n - 1u] * 32ULL,
                  keys32 + (u64)order_scratch[i] * 32ULL)) {
            order_scratch[unique_n++] = order_scratch[i];
        }
    }
    *io_root = delete_batch_rec(nodes, *io_root, keys32, order_scratch, 0u, unique_n, &del_cnt);
    if (out_deleted_count) *out_deleted_count = del_cnt;
    return 0;
}

/* -------------------------------------------------------------------------
 * Domain-Separated Helpers & Dual-Tree SP02 Envelope Merkle Verifier
 * (Used by both native C99 Python bindings and zero-dependency WebAssembly!)
 * ------------------------------------------------------------------------- */

static u16 load_be16(const u8 *p) {
    return (u16)(((u16)p[0] << 8) | (u16)p[1]);
}

API int splice_c_sha256(const u8 *data, u32 len, u8 *out32) {
    if (!out32 || (len > 0u && !data)) return -1;
    sha256_oneshot(data ? data : (const u8 *)"", len, out32);
    return 0;
}

/* Exact match for splice_radix.py::splice_tree_config(cfg32, bytes([role_byte])) */
API int splice_c_tree_config(const u8 *cfg32, u8 role_byte, u8 *out32) {
    u8 buf[42];
    if (!cfg32 || !out32) return -1;
    buf[0] = 0x12u;
    store_be64(buf + 1, 1ULL);
    buf[9] = role_byte;
    copy32(buf + 10, cfg32);
    sha256_oneshot(buf, 42u, out32);
    return 0;
}

/* Exact match for splice_radix.py::splice_key_bytes(splice_key(utf8_item_id)) */
API int splice_c_key_from_utf8(const u8 *utf8, u32 len, u8 *out_key32) {
    u32 st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    u8 blk[64];
    u32 blen = 0u, pos = 0u, i;
    u64 total_bytes;
    if (!utf8 || len == 0u || !out_key32) return -1;
    /* Prefix: 0x10 || u64_be(len) (9 bytes) */
    blk[0] = 0x10u;
    store_be64(blk + 1, (u64)len);
    blen = 9u;
    while (pos < len) {
        u32 take = 64u - blen;
        if (take > len - pos) take = len - pos;
        for (i = 0u; i < take; i++) blk[blen + i] = utf8[pos + i];
        blen += take;
        pos += take;
        if (blen == 64u) {
            sha256_compress(st, blk);
            blen = 0u;
        }
    }
    total_bytes = 9ULL + (u64)len;
    for (i = blen; i < 64u; i++) blk[i] = 0u;
    blk[blen] = 0x80u;
    if (blen >= 56u) {
        sha256_compress(st, blk);
        for (i = 0u; i < 64u; i++) blk[i] = 0u;
    }
    store_be64(blk + 56, total_bytes * 8ULL);
    sha256_compress(st, blk);
    for (i = 0u; i < 8u; i++) store_be32(out_key32 + i * 4u, st[i]);
    return 0;
}

static void splice_c_default_blocked_value(u8 out32[32]) {
    static const u8 tag[26] = {
        'J','U','B','I','L','E','E','-','S','P','L','I','C','E','-',
        'B','L','O','C','K','E','D','-','V','1', 0x00u
    };
    sha256_oneshot(tag, 26u, out32);
}

/* Parse and fail-closed verify BOTH Merkle two-root transitions inside a canonical SP02
 * SpliceDualTreeProof binary wire envelope (zero trailing bytes, zero heap allocation!).
 *
 * Checks:
 *   1. Exact SP02 magic, 1 <= dtag_len <= 128, seq >= 1, 8 <= lp_len,dp_len <= 8520, exact wire_len.
 *   2. Live tree deletion proof:  old_live_root HAS (key_hash, value_hash) -> deleting gives new_live_root.
 *   3. Dead tree insertion proof: new_dead_root HAS (key_hash, blocked_val) -> deleting gives old_dead_root.
 *
 * Caller verifies the 64-byte RFC 8032 Ed25519 signature over wire[0..*out_header_len]
 * (plus any expected pins on domain_tag, config_digest, seq, roots, and key_hash).
 *
 * Returns 1 if BOTH Merkle proofs and wire structure are valid, 0 otherwise.
 */
API int splice_c_verify_dual_tree_merkle(
    const u8 *wire,
    u32 wire_len,
    const u8 *blocked_val32_opt,
    u32 *out_header_len
) {
    u32 dtag_len, header_len, pos, lp_len, dp_len, expected_total;
    u64 seq;
    const u8 *config_digest;
    const u8 *old_live_root;
    const u8 *new_live_root;
    const u8 *old_dead_root;
    const u8 *new_dead_root;
    const u8 *key_hash;
    const u8 *value_hash;
    const u8 *live_proof;
    const u8 *dead_proof;
    u8 cfg_live[32], cfg_dead[32], default_blk[32];
    const u8 *blk;

    if (!wire || wire_len < (4u + 2u + 1u + 32u + 8u + 192u + 4u + 8u + 8u + 64u)) {
        return 0;
    }
    if (wire[0] != (u8)'S' || wire[1] != (u8)'P' || wire[2] != (u8)'0' || wire[3] != (u8)'2') {
        return 0;
    }
    dtag_len = (u32)load_be16(wire + 4u);
    if (dtag_len < 1u || dtag_len > 128u) {
        return 0;
    }
    header_len = 6u + dtag_len + 32u + 8u + 192u;
    if (wire_len < header_len + 4u + 64u) {
        return 0;
    }
    pos = 6u + dtag_len;
    config_digest = wire + pos; pos += 32u;
    seq = load_be64(wire + pos); pos += 8u;
    if (seq < 1ULL) {
        return 0;
    }
    old_live_root = wire + pos; pos += 32u;
    new_live_root = wire + pos; pos += 32u;
    old_dead_root = wire + pos; pos += 32u;
    new_dead_root = wire + pos; pos += 32u;
    key_hash = wire + pos; pos += 32u;
    value_hash = wire + pos; pos += 32u;

    lp_len = (u32)load_be16(wire + pos);
    dp_len = (u32)load_be16(wire + pos + 2u);
    pos += 4u;
    if (lp_len < 8u || lp_len > (72u + 33u * 256u) ||
        dp_len < 8u || dp_len > (72u + 33u * 256u)) {
        return 0;
    }
    expected_total = pos + lp_len + dp_len + 64u;
    if (wire_len != expected_total) {
        return 0;
    }
    live_proof = wire + pos; pos += lp_len;
    dead_proof = wire + pos;

    if (splice_c_tree_config(config_digest, (u8)'L', cfg_live) != 0) return 0;
    if (splice_c_tree_config(config_digest, (u8)'D', cfg_dead) != 0) return 0;

    if (blocked_val32_opt != 0) {
        blk = blocked_val32_opt;
    } else {
        splice_c_default_blocked_value(default_blk);
        blk = default_blk;
    }

    if (splice_c_verify(cfg_live, old_live_root, key_hash, value_hash, live_proof, lp_len, new_live_root) != 1) {
        return 0;
    }
    if (splice_c_verify(cfg_dead, new_dead_root, key_hash, blk, dead_proof, dp_len, old_dead_root) != 1) {
        return 0;
    }
    if (out_header_len != 0) {
        *out_header_len = header_len;
    }
    return 1;
}

#if defined(__wasm__)
/* Static 64 KiB scratch buffer for zero-malloc WebAssembly host <-> guest marshalling */
#define SPLICE_WASM_SCRATCH_BYTES 65536u
static u8 g_splice_wasm_scratch[SPLICE_WASM_SCRATCH_BYTES];

API u32 splice_wasm_abi_version(void) {
    return 1u;
}

API u8 *splice_wasm_scratch_ptr(void) {
    return g_splice_wasm_scratch;
}

API u32 splice_wasm_scratch_cap(void) {
    return SPLICE_WASM_SCRATCH_BYTES;
}
#endif
