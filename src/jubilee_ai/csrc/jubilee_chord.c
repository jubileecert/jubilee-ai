/* SPDX-License-Identifier: Apache-2.0
 * CHORD bare-metal C99 exact integer engine (optional OpenMP multi-core acceleration).
 *
 * Provides:
 *   1. `chord_pack` / `chord_scan` (legacy scalar Q8 reference)
 *   2. `chord_pack_hi8_adaptive` / `chord_scan_hi8_adaptive` (1 byte/dim exact per-vector hi8 + OpenMP)
 *   3. `chord_pack_hi4_adaptive` / `chord_scan_hi4_hi8_cascade` (0.5 byte/dim hi4 -> hi8 -> int16 cascade)
 *   4. `chord_ghost_calibrate_exact_c99` (O(N)-memory CHORD-accelerated exact GhostRank calibration)
 *
 * Zero floating-point arithmetic. Checked index arithmetic on a 64-bit host.
 * All multi-core paths preserve exact top-k sets and all ties (Hot == Cold).
 */
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API
#endif

typedef signed char i8;
typedef unsigned char u8;
typedef short i16;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;
typedef char sizes[(sizeof(i16)==2 && sizeof(u32)==4 && sizeof(i64)==8 &&
                    (u8)~0u==255u && (i8)-128==-128) ? 1 : -1];

API int chord_omp_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

API int chord_pack(const i16 *x, u32 d, i8 *high, u8 *low, u32 *e2) {
    u32 j, a = 0;
    if (!x || !high || !low || !e2 || !d || d>65536u) return -1;
    for (j=0;j<d;j++) {
        if ((int)x[j] < -32767) return -2;
    }
    for (j=0;j<d;j++) {
        int v=x[j], h, r;
        h=(v+32768)/256 - 128;
        high[j]=(i8)h;
        low[j]=(u8)(v-256*h);
        r=(int)low[j]-128;
        a+=(u32)(r*r);
    }
    *e2=a;
    return 0;
}

/* keep=0 certifies score < floor, keep=1 supplies the exact score.
 * Tie-breaking is the caller's responsibility. No rounding or float SIMD.
 */
API int chord_scan(const i8 *high, const u8 *low, const u32 *e2, const i16 *q,
                   u32 n, u32 d, i64 floor, u8 *keep, i64 *score) {
    i64 offset=0;
    u64 q2=0;
    u32 j,i;
    if (!high || !low || !e2 || !q || !keep || !score || !d || d>65536u ||
        n>10000000u || floor < -(1LL<<47) || floor > (1LL<<47)) return -1;
    for (j=0;j<d;j++) {
        if (q[j]<-32767) return -2;
        offset+=128LL*q[j];
        q2+=(u64)((i64)q[j]*q[j]);
    }
    if (q2==0 || q2>(1ULL<<31)) return -3;
    for (i=0;i<n;i++) {
        if (e2[i] > 16384u*d) return -4;
    }
    for (i=0;i<n;i++) {
        u64 base=(u64)i*d;
        i64 a=0, b=0, gap;
        for (j=0;j<d;j++) a+=(i64)high[base+j]*q[j];
        a=256*a+offset;
        gap=floor-a;
        if (gap>0 && (gap>4294967295LL || (u64)gap*(u64)gap > q2*(u64)e2[i])) {
            keep[i]=0;
            score[i]=0;
            continue;
        }
        for (j=0;j<d;j++) b+=((i64)low[base+j]-128)*q[j];
        score[i]=a+b;
        keep[i]=1;
    }
    return 0;
}

/* Exact integer ceil(sqrt(n)) for any 64-bit unsigned integer (zero floats, no u32 truncation). */
static u64 chord_isqrt_ceil_u64(u64 n) {
    u64 x, y;
    if (n == 0ULL) return 0ULL;
    x = 1ULL << 32;
    if (n < x) {
        x = n;
    }
    while (1) {
        y = (x + n / x) >> 1;
        if (y >= x) break;
        x = y;
    }
    while (x > 0ULL && x > n / x) x--;
    if (x * x < n) x++;
    return x;
}

/* ISO C99 defined floor division by 2^s (matches two's-complement arithmetic shift without UB). */
static int chord_div_floor_pow2(int x, u8 s) {
    int mask = (1 << s) - 1;
    if (x >= 0) return x >> s;
    return -(((-x) + mask) >> s);
}

/* Overflow-free check of (a - b) <= 0 and (a - b) < rhs (for rhs >= 0) for arbitrary int64 a, b. */
static int chord_sub_le0(i64 a, i64 b) {
    return a <= b;
}

static int chord_sub_lt_nonneg(i64 a, i64 b, i64 rhs) {
    if (a <= b) return 1;
    return ((u64)a - (u64)b) < (u64)rhs;
}

static i64 chord_sub_pos_sat(i64 a, i64 b) {
    u64 diff;
    if (a <= b) return 0LL;
    diff = (u64)a - (u64)b;
    if (diff > 9223372036854775807ULL) return 9223372036854775807LL;
    return (i64)diff;
}

static u8 chord_pick_shift_row(const i16 *row, u32 d) {
    u32 j;
    int mabs = 0;
    for (j = 0; j < d; j++) {
        int v = (int)row[j];
        int av = v < 0 ? -v : v;
        if (av > mabs) mabs = av;
    }
    if (((mabs + 16) >> 5) <= 127) return 5u;
    if (((mabs + 32) >> 6) <= 127) return 6u;
    if (((mabs + 64) >> 7) <= 127) return 7u;
    return 8u;
}

static u8 chord_pick_shift4_row(const i16 *row, u32 d) {
    u32 j;
    int mabs = 0;
    for (j = 0; j < d; j++) {
        int v = (int)row[j];
        int av = v < 0 ? -v : v;
        if (av > mabs) mabs = av;
    }
    if (((mabs + 256) >> 9) <= 7) return 9u;
    if (((mabs + 512) >> 10) <= 7) return 10u;
    if (((mabs + 1024) >> 11) <= 7) return 11u;
    if (((mabs + 2048) >> 12) <= 7) return 12u;
    return 13u;
}

static void chord_heap_push(i64 *heap, u32 *heap_sz, u32 top_k, i64 val, i64 *floor_val) {
    if (top_k == 0u) return;
    if (*heap_sz < top_k) {
        u32 pos = (*heap_sz)++;
        heap[pos] = val;
        while (pos > 0u) {
            u32 par = (pos - 1u) >> 1;
            if (heap[par] <= heap[pos]) break;
            {
                i64 tmp = heap[par];
                heap[par] = heap[pos];
                heap[pos] = tmp;
            }
            pos = par;
        }
        if (*heap_sz == top_k && heap[0] > *floor_val) {
            *floor_val = heap[0];
        }
    } else if (val > heap[0]) {
        u32 pos = 0u;
        heap[0] = val;
        while (1) {
            u32 l = (pos << 1) + 1u;
            u32 r = l + 1u;
            u32 sm = pos;
            if (l < top_k && heap[l] < heap[sm]) sm = l;
            if (r < top_k && heap[r] < heap[sm]) sm = r;
            if (sm == pos) break;
            {
                i64 tmp = heap[pos];
                heap[pos] = heap[sm];
                heap[sm] = tmp;
            }
            pos = sm;
        }
        if (heap[0] > *floor_val) {
            *floor_val = heap[0];
        }
    }
}

/* Per-vector shift-adaptive hi8 exact packing (s_i in {5, 6, 7, 8}).
 * Deterministic per row (Hot == Cold). Zero floats. Optional OpenMP parallelized.
 */
API int chord_pack_hi8_adaptive(
    const i16 *x,
    u32 n,
    u32 d,
    i8 *hi8,
    u8 *shifts,
    u32 *sq_h2,
    u32 *sq_e2
) {
    int err = 0;
    i64 i;
    if (!x || !hi8 || !shifts || !sq_h2 || !sq_e2 || !d || d > 65536u || n > 100000000u) {
        return -1;
    }
    /* Read-only pre-validation pass prevents partial output clobbering on invalid rows. */
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 2048u)
#endif
    for (i = 0; i < (i64)n; i++) {
        const i16 *row = x + (u64)i * (u64)d;
        u32 j;
        for (j = 0; j < d; j++) {
            if (row[j] < -32767) {
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                err = -2;
                break;
            }
        }
    }
    if (err != 0) return err;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 2048u)
#endif
    for (i = 0; i < (i64)n; i++) {
        u64 base = (u64)i * (u64)d;
        const i16 *row = x + base;
        i8 *hrow = hi8 + base;
        u32 j;
        u8 sx;
        int half;
        u64 h2 = 0ULL;
        u64 e2 = 0ULL;
        sx = chord_pick_shift_row(row, d);
        shifts[i] = sx;
        half = 1 << (sx - 1u);
        for (j = 0; j < d; j++) {
            int v = (int)row[j];
            int qv = chord_div_floor_pow2(v + half, sx);
            int r;
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            hrow[j] = (i8)qv;
            r = v - qv * (1 << sx);
            h2 += (u64)((i64)qv * (i64)qv);
            e2 += (u64)((i64)r * (i64)r);
        }
        sq_h2[i] = (u32)chord_isqrt_ceil_u64(h2);
        sq_e2[i] = (u32)chord_isqrt_ceil_u64(e2);
    }
    return 0;
}

/* Per-vector shift-adaptive hi4 exact packing (0.5 byte/dim, s4 in {9..13}, h4 in [-7, +7]).
 * Packed as offset-8 nibbles (1..15): low nibble = dim 2*k, high nibble = dim 2*k+1.
 * Output hi4_packed has shape (n, (d + 1) / 2) bytes. Deterministic per row (Hot == Cold).
 */
API int chord_pack_hi4_adaptive(
    const i16 *x,
    u32 n,
    u32 d,
    u8 *hi4_packed,
    u8 *shifts4,
    u32 *sq_h4,
    u32 *sq_e4
) {
    u32 d_bytes;
    int err = 0;
    i64 i;
    if (!x || !hi4_packed || !shifts4 || !sq_h4 || !sq_e4 || !d || d > 65536u || n > 100000000u) {
        return -1;
    }
    /* Read-only pre-validation pass prevents partial output clobbering on invalid rows. */
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 2048u)
#endif
    for (i = 0; i < (i64)n; i++) {
        const i16 *row = x + (u64)i * (u64)d;
        u32 j;
        for (j = 0; j < d; j++) {
            if (row[j] < -32767) {
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                err = -2;
                break;
            }
        }
    }
    if (err != 0) return err;
    d_bytes = (d + 1u) >> 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 2048u)
#endif
    for (i = 0; i < (i64)n; i++) {
        u64 base = (u64)i * (u64)d;
        u64 pbase = (u64)i * (u64)d_bytes;
        const i16 *row = x + base;
        u8 *prow = hi4_packed + pbase;
        u32 j;
        u8 s4;
        int half;
        u64 h2 = 0ULL;
        u64 e2 = 0ULL;
        s4 = chord_pick_shift4_row(row, d);
        shifts4[i] = s4;
        half = 1 << (s4 - 1u);
        for (j = 0; j < d; j += 2u) {
            int v0 = (int)row[j];
            int q0 = chord_div_floor_pow2(v0 + half, s4);
            int r0;
            u8 lo_nib, hi_nib = 8u;
            if (q0 > 7) q0 = 7;
            if (q0 < -7) q0 = -7;
            r0 = v0 - q0 * (1 << s4);
            h2 += (u64)((i64)q0 * (i64)q0);
            e2 += (u64)((i64)r0 * (i64)r0);
            lo_nib = (u8)(q0 + 8);
            if (j + 1u < d) {
                int v1 = (int)row[j + 1u];
                int q1 = chord_div_floor_pow2(v1 + half, s4);
                int r1;
                if (q1 > 7) q1 = 7;
                if (q1 < -7) q1 = -7;
                r1 = v1 - q1 * (1 << s4);
                h2 += (u64)((i64)q1 * (i64)q1);
                e2 += (u64)((i64)r1 * (i64)r1);
                hi_nib = (u8)(q1 + 8);
            }
            prow[j >> 1] = (u8)(lo_nib | (hi_nib << 4));
        }
        sq_h4[i] = (u32)chord_isqrt_ceil_u64(h2);
        sq_e4[i] = (u32)chord_isqrt_ceil_u64(e2);
    }
    return 0;
}

/* Exact per-vector shift-adaptive hi8 screening + exact int16 refinement.
 * Uses 100% exact integer arithmetic (zero floats, zero rounding drift).
 * When OpenMP is enabled and n >= 4096, runs a fast strided exact seed pass followed
 * by lock-free thread-local min-heap scanning (proved lossless by parallel_seed_floor_sound).
 */
API int chord_scan_hi8_adaptive(
    const i8 *hi8,
    const u8 *shifts,
    const u32 *sq_h2,
    const u32 *sq_e2,
    const i16 *x_i16,
    const i16 *q_i16,
    u32 n,
    u32 d,
    u32 top_k,
    i64 init_floor,
    u8 *keep,
    i64 *score,
    u32 *out_refined_count
) {
    i8 q_hi[2048];
    u8 sq;
    int q_half;
    u64 q2 = 0ULL;
    u64 eq2 = 0ULL;
    u32 sq_q2, sq_eq;
    i64 seed_floor = init_floor;
    u32 total_refined = 0u;
    u32 j, i_chk;

    if (!hi8 || !shifts || !sq_h2 || !sq_e2 || !x_i16 || !q_i16 || !keep || !score ||
        !d || d > 65536u || n > 100000000u || top_k > 256u) {
        return -1;
    }
    for (j = 0; j < d; j++) {
        if (q_i16[j] < -32767) return -2;
    }
    sq = chord_pick_shift_row(q_i16, d);
    q_half = 1 << (sq - 1u);
    for (j = 0; j < d; j++) {
        int v = (int)q_i16[j];
        int qv = chord_div_floor_pow2(v + q_half, sq);
        int r;
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;
        if (j < 2048u) q_hi[j] = (i8)qv;
        r = v - qv * (1 << sq);
        q2 += (u64)((i64)v * (i64)v);
        eq2 += (u64)((i64)r * (i64)r);
    }
    if (q2 == 0ULL) return -3;
    for (i_chk = 0u; i_chk < n; i_chk++) {
        if (shifts[i_chk] < 5u || shifts[i_chk] > 8u) return -4;
    }
    sq_q2 = (u32)chord_isqrt_ceil_u64(q2);
    sq_eq = (u32)chord_isqrt_ceil_u64(eq2);

#ifdef _OPENMP
    if (n >= 4096u && top_k > 0u && omp_get_max_threads() > 1) {
        /* Quick strided exact seed over 256 distinct rows gives every worker a tight valid floor */
        i64 sheap[256];
        u32 sh_sz = 0u;
        u32 stride = n / 256u;
        u32 si;
        if (stride < 1u) stride = 1u;
        for (si = 0u; si < 256u && si * stride < n; si++) {
            u32 ridx = si * stride;
            const i16 *xrow = x_i16 + (u64)ridx * (u64)d;
            i64 ed = 0LL;
            for (j = 0; j < d; j++) {
                ed += (i64)xrow[j] * (i64)q_i16[j];
            }
            chord_heap_push(sheap, &sh_sz, top_k, ed, &seed_floor);
        }

        #pragma omp parallel reduction(+:total_refined)
        {
            i64 lheap[256];
            u32 lh_sz = 0u;
            i64 lfloor = seed_floor;
            int tid = omp_get_thread_num();
            int nthr = omp_get_num_threads();
            u32 chunk = (n + (u32)nthr - 1u) / (u32)nthr;
            u32 start = (u32)tid * chunk;
            u32 stop = start + chunk;
            u32 ii, jj;
            if (stop > n) stop = n;
            for (ii = start; ii < stop; ii++) {
                u64 base = (u64)ii * (u64)d;
                const i8 *hrow = hi8 + base;
                u8 sx = shifts[ii];
                int c = 0;
                i64 ub, exact_dot;
                if (d <= 2048u) {
                    for (jj = 0; jj < d; jj++) {
                        c += (int)hrow[jj] * (int)q_hi[jj];
                    }
                } else {
                    for (jj = 0; jj < d; jj++) {
                        int qv = chord_div_floor_pow2((int)q_i16[jj] + q_half, sq);
                        if (qv > 127) qv = 127;
                        if (qv < -127) qv = -127;
                        c += (int)hrow[jj] * qv;
                    }
                }
                ub = (i64)c * (1LL << (sx + sq))
                   + ((i64)sq_eq * (i64)sq_h2[ii]) * (1LL << sx)
                   + ((i64)sq_q2 * (i64)sq_e2[ii]);
                if (ub < lfloor) {
                    keep[ii] = 0u;
                    score[ii] = 0LL;
                    continue;
                }
                exact_dot = 0LL;
                {
                    const i16 *xrow = x_i16 + base;
                    for (jj = 0; jj < d; jj++) {
                        exact_dot += (i64)xrow[jj] * (i64)q_i16[jj];
                    }
                }
                total_refined++;
                keep[ii] = 1u;
                score[ii] = exact_dot;
                chord_heap_push(lheap, &lh_sz, top_k, exact_dot, &lfloor);
            }
        }
        if (out_refined_count) *out_refined_count = total_refined;
        return 0;
    }
#endif

    /* Single-thread / small-N path */
    {
        i64 heap[256];
        u32 heap_sz = 0u;
        i64 floor_val = seed_floor;
        u32 i;
        for (i = 0; i < n; i++) {
            u64 base = (u64)i * (u64)d;
            const i8 *hrow = hi8 + base;
            u8 sx = shifts[i];
            int c = 0;
            i64 ub, exact_dot;
            if (d <= 2048u) {
                for (j = 0; j < d; j++) {
                    c += (int)hrow[j] * (int)q_hi[j];
                }
            } else {
                for (j = 0; j < d; j++) {
                    int qv = chord_div_floor_pow2((int)q_i16[j] + q_half, sq);
                    if (qv > 127) qv = 127;
                    if (qv < -127) qv = -127;
                    c += (int)hrow[j] * qv;
                }
            }
            ub = (i64)c * (1LL << (sx + sq))
               + ((i64)sq_eq * (i64)sq_h2[i]) * (1LL << sx)
               + ((i64)sq_q2 * (i64)sq_e2[i]);
            if (ub < floor_val) {
                keep[i] = 0u;
                score[i] = 0LL;
                continue;
            }
            exact_dot = 0LL;
            {
                const i16 *xrow = x_i16 + base;
                for (j = 0; j < d; j++) {
                    exact_dot += (i64)xrow[j] * (i64)q_i16[j];
                }
            }
            total_refined++;
            keep[i] = 1u;
            score[i] = exact_dot;
            chord_heap_push(heap, &heap_sz, top_k, exact_dot, &floor_val);
        }
    }
    if (out_refined_count) {
        *out_refined_count = total_refined;
    }
    return 0;
}

/* 3-stage exact hi4 (0.5 B/dim) -> hi8 (1 B/dim) -> int16 cascade on CPU (with optional OpenMP).
 * Proved lossless by JubileeChordD01.hi4_hi8_cascade_sound and parallel_seed_floor_sound.
 */
API int chord_scan_hi4_hi8_cascade(
    const u8 *hi4_packed,
    const u8 *shifts4,
    const u32 *sq_h4,
    const u32 *sq_e4,
    const i8 *hi8,
    const u8 *shifts8,
    const u32 *sq_h8,
    const u32 *sq_e8,
    const i16 *x_i16,
    const i16 *q_i16,
    u32 n,
    u32 d,
    u32 top_k,
    i64 init_floor,
    u8 *keep,
    i64 *score,
    u32 *out_s1_surv,
    u32 *out_s2_surv
) {
    i8 q_hi[2048];
    u8 sq;
    int q_half;
    u64 q2 = 0ULL;
    u64 eq2 = 0ULL;
    u32 sq_q2, sq_eq;
    u32 d_bytes;
    i64 seed_floor = init_floor;
    u32 total_s1 = 0u;
    u32 total_s2 = 0u;
    u32 j, i_chk;

    if (!hi4_packed || !shifts4 || !sq_h4 || !sq_e4 || !hi8 || !shifts8 || !sq_h8 || !sq_e8 ||
        !x_i16 || !q_i16 || !keep || !score || !d || d > 65536u || n > 100000000u || top_k > 256u) {
        return -1;
    }
    for (j = 0; j < d; j++) {
        if (q_i16[j] < -32767) return -2;
    }
    d_bytes = (d + 1u) >> 1;
    sq = chord_pick_shift_row(q_i16, d);
    q_half = 1 << (sq - 1u);
    for (j = 0; j < d; j++) {
        int v = (int)q_i16[j];
        int qv = chord_div_floor_pow2(v + q_half, sq);
        int r;
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;
        if (j < 2048u) q_hi[j] = (i8)qv;
        r = v - qv * (1 << sq);
        q2 += (u64)((i64)v * (i64)v);
        eq2 += (u64)((i64)r * (i64)r);
    }
    if (q2 == 0ULL) return -3;
    for (i_chk = 0u; i_chk < n; i_chk++) {
        if (shifts4[i_chk] < 9u || shifts4[i_chk] > 13u) return -4;
        if (shifts8[i_chk] < 5u || shifts8[i_chk] > 8u) return -4;
    }
    sq_q2 = (u32)chord_isqrt_ceil_u64(q2);
    sq_eq = (u32)chord_isqrt_ceil_u64(eq2);

    /* Quick 256-row strided seed when n >= 1024 and top_k > 0 */
    if (n >= 1024u && top_k > 0u) {
        i64 sheap[256];
        u32 sh_sz = 0u;
        u32 stride = n / 256u;
        u32 si;
        if (stride < 1u) stride = 1u;
        for (si = 0u; si < 256u && si * stride < n; si++) {
            u32 ridx = si * stride;
            const i16 *xrow = x_i16 + (u64)ridx * (u64)d;
            i64 ed = 0LL;
            for (j = 0; j < d; j++) {
                ed += (i64)xrow[j] * (i64)q_i16[j];
            }
            chord_heap_push(sheap, &sh_sz, top_k, ed, &seed_floor);
        }
    }

#ifdef _OPENMP
    #pragma omp parallel reduction(+:total_s1,total_s2) if (n >= 4096u)
#endif
    {
        i64 lheap[256];
        u32 lh_sz = 0u;
        i64 lfloor = seed_floor;
#ifdef _OPENMP
        int tid = (n >= 4096u) ? omp_get_thread_num() : 0;
        int nthr = (n >= 4096u) ? omp_get_num_threads() : 1;
#else
        int tid = 0;
        int nthr = 1;
#endif
        u32 chunk = (n + (u32)nthr - 1u) / (u32)nthr;
        u32 start = (u32)tid * chunk;
        u32 stop = start + chunk;
        u32 ii, jj;
        if (stop > n) stop = n;
        for (ii = start; ii < stop; ii++) {
            const u8 *p4 = hi4_packed + (u64)ii * (u64)d_bytes;
            u8 s4 = shifts4[ii];
            int c4 = 0;
            i64 ub4, ub8, exact_dot;
            /* Stage 1: 0.5 byte/dim hi4 x hi8 dot */
            if (d <= 2048u) {
                for (jj = 0; jj + 1u < d; jj += 2u) {
                    u8 packed = p4[jj >> 1];
                    int h0 = (int)(packed & 0x0Fu) - 8;
                    int h1 = (int)(packed >> 4) - 8;
                    c4 += h0 * (int)q_hi[jj] + h1 * (int)q_hi[jj + 1u];
                }
                if (d & 1u) {
                    u8 packed = p4[d >> 1];
                    int h0 = (int)(packed & 0x0Fu) - 8;
                    c4 += h0 * (int)q_hi[d - 1u];
                }
            } else {
                for (jj = 0; jj + 1u < d; jj += 2u) {
                    u8 packed = p4[jj >> 1];
                    int h0 = (int)(packed & 0x0Fu) - 8;
                    int h1 = (int)(packed >> 4) - 8;
                    int qv0 = chord_div_floor_pow2((int)q_i16[jj] + q_half, sq);
                    int qv1 = chord_div_floor_pow2((int)q_i16[jj + 1u] + q_half, sq);
                    if (qv0 > 127) qv0 = 127;
                    if (qv0 < -127) qv0 = -127;
                    if (qv1 > 127) qv1 = 127;
                    if (qv1 < -127) qv1 = -127;
                    c4 += h0 * qv0 + h1 * qv1;
                }
                if (d & 1u) {
                    u8 packed = p4[d >> 1];
                    int h0 = (int)(packed & 0x0Fu) - 8;
                    int qv0 = chord_div_floor_pow2((int)q_i16[d - 1u] + q_half, sq);
                    if (qv0 > 127) qv0 = 127;
                    if (qv0 < -127) qv0 = -127;
                    c4 += h0 * qv0;
                }
            }
            ub4 = (i64)c4 * (1LL << (s4 + sq))
                + ((i64)sq_eq * (i64)sq_h4[ii]) * (1LL << s4)
                + ((i64)sq_q2 * (i64)sq_e4[ii]);
            if (ub4 < lfloor) {
                keep[ii] = 0u;
                score[ii] = 0LL;
                continue;
            }
            total_s1++;

            /* Stage 2: 1 byte/dim hi8 x hi8 dot */
            {
                u64 base = (u64)ii * (u64)d;
                const i8 *hrow = hi8 + base;
                u8 s8 = shifts8[ii];
                int c8 = 0;
                if (d <= 2048u) {
                    for (jj = 0; jj < d; jj++) {
                        c8 += (int)hrow[jj] * (int)q_hi[jj];
                    }
                } else {
                    for (jj = 0; jj < d; jj++) {
                        int qv = chord_div_floor_pow2((int)q_i16[jj] + q_half, sq);
                        if (qv > 127) qv = 127;
                        if (qv < -127) qv = -127;
                        c8 += (int)hrow[jj] * qv;
                    }
                }
                ub8 = (i64)c8 * (1LL << (s8 + sq))
                    + ((i64)sq_eq * (i64)sq_h8[ii]) * (1LL << s8)
                    + ((i64)sq_q2 * (i64)sq_e8[ii]);
                if (ub8 < lfloor) {
                    keep[ii] = 0u;
                    score[ii] = 0LL;
                    continue;
                }
                total_s2++;

                /* Stage 3: Exact int16 x int16 -> int64 */
                exact_dot = 0LL;
                {
                    const i16 *xrow = x_i16 + base;
                    for (jj = 0; jj < d; jj++) {
                        exact_dot += (i64)xrow[jj] * (i64)q_i16[jj];
                    }
                }
                keep[ii] = 1u;
                score[ii] = exact_dot;
                chord_heap_push(lheap, &lh_sz, top_k, exact_dot, &lfloor);
            }
        }
    }

    if (out_s1_surv) *out_s1_surv = total_s1;
    if (out_s2_surv) *out_s2_surv = total_s2;
    return 0;
}

/* Exact O(N)-memory CHORD-accelerated GhostRank counterfactual calibration on CPU.
 * For each surviving owner i in [0, n), computes exact singleton-max:
 *   g_i = M(H_i, S \ {i}) where score(i, j) = min(dot(p0[i], d0[j]), dot(p1[i], d1[j])) - bias[j].
 * Guaranteed 100% bit-identical to the O(N^2) scalar oracle (including rare all-tie fallback).
 */
API int chord_ghost_calibrate_exact_c99(
    const i8 *d0_hi8,
    const u8 *d0_shifts,
    const u32 *d0_sq_h2,
    const u32 *d0_sq_e2,
    const i16 *d0_i16,
    const i16 *d1_i16,
    const i64 *doc_bias,
    const i16 *p0_i16,
    const i16 *p1_i16,
    u32 n,
    u32 d,
    i64 *out_g_scores,
    u64 *out_total_refined
) {
    u64 refined_sum = 0ULL;
    u32 j_chk;
    i64 ii;
    if (!d0_hi8 || !d0_shifts || !d0_sq_h2 || !d0_sq_e2 || !d0_i16 || !d1_i16 ||
        !doc_bias || !p0_i16 || !p1_i16 || !out_g_scores || !d || d > 65536u || n > 1000000u) {
        return -1;
    }
    for (j_chk = 0u; j_chk < n; j_chk++) {
        if (d0_shifts[j_chk] < 5u || d0_shifts[j_chk] > 8u) return -4;
    }
    if (n <= 1u) {
        if (n == 1u) out_g_scores[0] = 0LL;
        if (out_total_refined) *out_total_refined = 0ULL;
        return 0;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:refined_sum) if (n >= 64u)
#endif
    for (ii = 0; ii < (i64)n; ii++) {
        u32 i = (u32)ii;
        const i16 *q0 = p0_i16 + (u64)i * (u64)d;
        const i16 *q1 = p1_i16 + (u64)i * (u64)d;
        i8 q0_hi[2048];
        u8 sq0 = chord_pick_shift_row(q0, d);
        int q0_half = 1 << (sq0 - 1u);
        u64 q0_2 = 0ULL, eq0_2 = 0ULL;
        u32 sq_q0, sq_eq0;
        u32 j, k;
        i64 v1 = 0LL, v2 = 0LL;
        u32 c1 = 0u, c2 = 0u;
        u64 loc_ref = 0ULL;

        for (k = 0; k < d; k++) {
            int v = (int)q0[k];
            int qv = chord_div_floor_pow2(v + q0_half, sq0);
            int r;
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            if (k < 2048u) q0_hi[k] = (i8)qv;
            r = v - qv * (1 << sq0);
            q0_2 += (u64)((i64)v * (i64)v);
            eq0_2 += (u64)((i64)r * (i64)r);
        }
        sq_q0 = (u32)chord_isqrt_ceil_u64(q0_2);
        sq_eq0 = (u32)chord_isqrt_ceil_u64(eq0_2);

        for (j = 0; j < n; j++) {
            u64 base;
            const i8 *hrow;
            u8 sx;
            int c = 0;
            i64 ub0, s0, s1, adj, min_s;
            if (j == i) continue;
            base = (u64)j * (u64)d;
            hrow = d0_hi8 + base;
            sx = d0_shifts[j];
            if (d <= 2048u) {
                for (k = 0; k < d; k++) {
                    c += (int)hrow[k] * (int)q0_hi[k];
                }
            } else {
                for (k = 0; k < d; k++) {
                    int qv = chord_div_floor_pow2((int)q0[k] + q0_half, sq0);
                    if (qv > 127) qv = 127;
                    if (qv < -127) qv = -127;
                    c += (int)hrow[k] * qv;
                }
            }
            ub0 = (i64)c * (1LL << (sx + sq0))
                + ((i64)sq_eq0 * (i64)d0_sq_h2[j]) * (1LL << sx)
                + ((i64)sq_q0 * (i64)d0_sq_e2[j]);
            if (chord_sub_le0(ub0, doc_bias[j]) || chord_sub_lt_nonneg(ub0, doc_bias[j], v2)) {
                continue;
            }
            loc_ref++;
            s0 = 0LL;
            s1 = 0LL;
            {
                const i16 *x0 = d0_i16 + base;
                const i16 *x1 = d1_i16 + base;
                for (k = 0; k < d; k++) {
                    s0 += (i64)x0[k] * (i64)q0[k];
                    s1 += (i64)x1[k] * (i64)q1[k];
                }
            }
            min_s = (s0 < s1 ? s0 : s1);
            adj = chord_sub_pos_sat(min_s, doc_bias[j]);
            if (adj <= 0LL) continue;
            if (adj > v1) {
                v2 = v1;
                c2 = c1;
                v1 = adj;
                c1 = 1u;
            } else if (adj == v1) {
                c1++;
            } else if (adj > v2) {
                v2 = adj;
                c2 = 1u;
            } else if (adj == v2) {
                c2++;
            }
        }
        refined_sum += loc_ref;

        if (c1 == 1u) {
            out_g_scores[i] = v1;
        } else if (c1 == 0u) {
            out_g_scores[i] = 0LL;
        } else if (c2 == 1u) {
            out_g_scores[i] = v2;
        } else {
            /* Rare exact tie on BOTH top-1 and top-2: O(1)-space exact unpruned fallback */
            i64 ans = 0LL;
            for (j = 0; j < n; j++) {
                u64 base_j;
                const i16 *x0, *x1;
                i64 s0 = 0LL, s1 = 0LL, adj_j;
                u32 m, freq = 0u;
                if (j == i) continue;
                base_j = (u64)j * (u64)d;
                x0 = d0_i16 + base_j;
                x1 = d1_i16 + base_j;
                for (k = 0; k < d; k++) {
                    s0 += (i64)x0[k] * (i64)q0[k];
                    s1 += (i64)x1[k] * (i64)q1[k];
                }
                adj_j = chord_sub_pos_sat((s0 < s1 ? s0 : s1), doc_bias[j]);
                if (adj_j <= ans) continue;
                for (m = 0; m < n; m++) {
                    u64 base_m;
                    const i16 *y0, *y1;
                    i64 t0 = 0LL, t1 = 0LL, adj_m;
                    if (m == i) continue;
                    base_m = (u64)m * (u64)d;
                    y0 = d0_i16 + base_m;
                    y1 = d1_i16 + base_m;
                    for (k = 0; k < d; k++) {
                        t0 += (i64)y0[k] * (i64)q0[k];
                        t1 += (i64)y1[k] * (i64)q1[k];
                    }
                    adj_m = chord_sub_pos_sat((t0 < t1 ? t0 : t1), doc_bias[m]);
                    if (adj_m == adj_j) {
                        freq++;
                        if (freq > 1u) break;
                    }
                }
                if (freq == 1u) ans = adj_j;
            }
            out_g_scores[i] = ans;
        }
    }

    if (out_total_refined) *out_total_refined = refined_sum;
    return 0;
}
