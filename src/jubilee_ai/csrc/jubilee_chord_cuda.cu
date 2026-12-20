/* SPDX-License-Identifier: Apache-2.0
 * CHORD Exact Integer CUDA DP4A Engine (SM >= 6.1, tuned for NVIDIA A100 SM 8.0).
 *
 * Provides:
 *   1. 2-Stage `hi8` -> `int16` Exact DP4A Pipeline (`chord_cuda_create` / `chord_cuda_query_exact_topk`)
 *   2. 3-Stage `hi4` (0.5 B/dim) -> `hi8` (1 B/dim) -> `int16` Exact Cascade (`ChordCudaCascadeCtx`):
 *        - Full 3-stage resident `10,000,000 x 1024` in ~36 GB VRAM on 1x A100-80GB
 *        - Stage-1 `hi4`-only resident `100,000,000 x 1024` in ~52 GB VRAM on 1x A100-80GB
 *        - Offset-free nibble trick: sum((n_j - 8) * q_j) = sum(n_j * q_j) - 8 * sum(q_j)
 *          feeding 8 dimensions into 2 hardware `__dp4a` instructions with zero cross-byte borrow!
 *        - Live in-place O(k) GPU `hot_excise` via swap-with-last + VRAM zero-wipe (Hot == Cold)
 *        - Independent on-GPU exact `int64` brute-force oracle for 0-mismatch verification at 10M
 *   3. Exact Two-View `int16` Refinement Kernel for O(N)-Memory 100k-Fact `GhostRank` Calibration
 *
 * 100% exact integer arithmetic (zero floating-point rounding drift, bit-identical to CPU int64).
 */
#include <cuda_runtime.h>
#include <limits.h>
#include <stdint.h>

/* =========================================================================
 * SHARED DEVICE HELPERS
 * ========================================================================= */

static __device__ __forceinline__ uint32_t dev_isqrt_ceil_u64(uint64_t n) {
    if (n == 0ULL) return 0u;
    uint64_t x = (n < (1ULL << 32)) ? n : (1ULL << 32);
    while (1) {
        uint64_t y = (x + n / x) >> 1;
        if (y >= x) break;
        x = y;
    }
    while (x * x > n) x--;
    if (x * x < n) x++;
    return (uint32_t)x;
}

__device__ __forceinline__ long long warp_dot_i16(
    const int16_t *__restrict__ xrow,
    const int16_t *__restrict__ qrow,
    uint32_t d,
    uint32_t lane
) {
    long long acc = 0LL;
    if ((d & 7u) == 0u) {
        uint32_t d8 = d >> 3;
        const int4 *x8 = reinterpret_cast<const int4 *>(xrow);
        const int4 *q8 = reinterpret_cast<const int4 *>(qrow);
        for (uint32_t j = lane; j < d8; j += 32u) {
            int4 xv = x8[j];
            int4 qv = q8[j];
            const int16_t *xs = reinterpret_cast<const int16_t *>(&xv);
            const int16_t *qs = reinterpret_cast<const int16_t *>(&qv);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                acc += (long long)xs[k] * (long long)qs[k];
            }
        }
    } else {
        for (uint32_t j = lane; j < d; j += 32u) {
            acc += (long long)xrow[j] * (long long)qrow[j];
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    return acc;
}

/* =========================================================================
 * PART 1: 2-STAGE hi8 -> int16 EXACT DP4A KERNELS
 * ========================================================================= */

__global__ void chord_hi8_ub_dp4a_kernel(
    const int8_t *__restrict__ hi8,
    const uint8_t *__restrict__ shifts,
    const uint32_t *__restrict__ sq_h2,
    const uint32_t *__restrict__ sq_e2,
    const int8_t *__restrict__ q_hi,
    uint32_t n,
    uint32_t d,
    uint8_t sq,
    uint32_t sq_eq,
    uint32_t sq_q2,
    int64_t *__restrict__ out_ub
) {
    __shared__ int4 s_q16[256];
    uint32_t tid = threadIdx.x;
    bool use_vec16 = ((d & 15u) == 0u) && (d <= 4096u);
    uint32_t d16 = d >> 4;
    if (use_vec16) {
        const int4 *q16 = reinterpret_cast<const int4 *>(q_hi);
        for (uint32_t j = tid; j < d16; j += blockDim.x) {
            s_q16[j] = q16[j];
        }
        __syncthreads();
    }

    uint32_t warp_id = (blockIdx.x * blockDim.x + tid) >> 5;
    uint32_t lane = tid & 31u;
    if (warp_id >= n) return;

    const int8_t *hrow = hi8 + (size_t)warp_id * (size_t)d;
    int32_t acc = 0;

    if (use_vec16) {
        const int4 *hrow16 = reinterpret_cast<const int4 *>(hrow);
        for (uint32_t j = lane; j < d16; j += 32u) {
            int4 hv = hrow16[j];
            int4 qv = s_q16[j];
            acc = __dp4a(hv.x, qv.x, acc);
            acc = __dp4a(hv.y, qv.y, acc);
            acc = __dp4a(hv.z, qv.z, acc);
            acc = __dp4a(hv.w, qv.w, acc);
        }
    } else if ((d & 3u) == 0u) {
        uint32_t d4 = d >> 2;
        const int32_t *hrow4 = reinterpret_cast<const int32_t *>(hrow);
        const int32_t *q4 = reinterpret_cast<const int32_t *>(q_hi);
        for (uint32_t j = lane; j < d4; j += 32u) {
            acc = __dp4a(hrow4[j], q4[j], acc);
        }
    } else {
        for (uint32_t j = lane; j < d; j += 32u) {
            acc += (int32_t)hrow[j] * (int32_t)q_hi[j];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if (lane == 0u) {
        uint8_t sx = shifts[warp_id];
        int64_t ub = ((int64_t)acc * (1LL << (sx + sq)))
                   + ((int64_t)((uint64_t)sq_eq * (uint64_t)sq_h2[warp_id]) * (1LL << sx))
                   + ((int64_t)sq_q2 * (int64_t)sq_e2[warp_id]);
        out_ub[warp_id] = ub;
    }
}

/* 2-level parallel seed-floor stage A: 64 blocks reduce up to 100M ubs -> 64*2 = 128 top-UB candidates */
__global__ void chord_seed_reduce_blocks_kernel(
    const int64_t *__restrict__ ubs,
    uint32_t n,
    int64_t *__restrict__ blk_top_ub,
    uint32_t *__restrict__ blk_top_idx
) {
    __shared__ int64_t s_ub[256];
    __shared__ uint32_t s_idx[256];
    uint32_t tid = threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t start = blockIdx.x * blockDim.x + tid;

    int64_t best = (int64_t)LLONG_MIN;
    uint32_t bidx = 0xffffffffu;
    for (uint32_t r = start; r < n; r += stride) {
        int64_t v = ubs[r];
        if (v > best || bidx == 0xffffffffu) {
            best = v;
            bidx = r;
        }
    }
    s_ub[tid] = best;
    s_idx[tid] = bidx;
    __syncthreads();

    if (tid == 0u) {
        /* Pick top-2 distinct rows per block -> 64 blocks * 2 = 128 candidates */
        for (int k = 0; k < 2; k++) {
            int64_t mx = (int64_t)LLONG_MIN;
            uint32_t mp = 0xffffffffu;
            for (uint32_t i = 0u; i < 256u; i++) {
                if (s_idx[i] != 0xffffffffu && (mp == 0xffffffffu || s_ub[i] > mx)) {
                    mx = s_ub[i];
                    mp = i;
                }
            }
            uint32_t out_slot = blockIdx.x * 2u + (uint32_t)k;
            if (mp != 0xffffffffu) {
                blk_top_ub[out_slot] = mx;
                blk_top_idx[out_slot] = s_idx[mp];
                s_idx[mp] = 0xffffffffu;
            } else {
                blk_top_ub[out_slot] = (int64_t)LLONG_MIN;
                blk_top_idx[out_slot] = 0xffffffffu;
            }
        }
    }
}

/* 2-level parallel seed-floor stage B: 1 block refines top-32..64 exact int16 dots -> *d_floor */
__global__ void chord_seed_finish_floor_kernel(
    const int64_t *__restrict__ cand_ub,
    const uint32_t *__restrict__ cand_idx,
    uint32_t num_cands,
    const int16_t *__restrict__ x_i16,
    const int16_t *__restrict__ q_i16,
    uint32_t n,
    uint32_t d,
    uint32_t top_k,
    int64_t *__restrict__ d_floor
) {
    __shared__ uint32_t s_seed_idx[64];
    __shared__ int64_t s_exact[64];
    __shared__ uint32_t s_seed_n;
    __shared__ uint8_t s_used[128];

    uint32_t tid = threadIdx.x; /* 256 threads = 8 warps */
    if (top_k == 0u || top_k > 64u || n <= top_k) {
        if (tid == 0u) *d_floor = (int64_t)LLONG_MIN;
        return;
    }
    if (tid < 128u) s_used[tid] = 0u;
    __syncthreads();

    if (tid == 0u) {
        uint32_t want = top_k * 2u;
        if (want < 32u) want = 32u;
        if (want > 64u) want = 64u;
        uint32_t lim = num_cands < 128u ? num_cands : 128u;
        uint32_t picked = 0u;
        for (uint32_t k = 0u; k < want; k++) {
            int64_t mx = (int64_t)LLONG_MIN;
            uint32_t mp = 0xffffffffu;
            for (uint32_t i = 0u; i < lim; i++) {
                if (!s_used[i] && cand_idx[i] != 0xffffffffu && (mp == 0xffffffffu || cand_ub[i] > mx)) {
                    mx = cand_ub[i];
                    mp = i;
                }
            }
            if (mp == 0xffffffffu) break;
            s_used[mp] = 1u;
            s_seed_idx[picked++] = cand_idx[mp];
        }
        s_seed_n = picked;
    }
    __syncthreads();

    uint32_t seed_n = s_seed_n;
    if (seed_n < top_k) {
        if (tid == 0u) *d_floor = (int64_t)LLONG_MIN;
        return;
    }

    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    for (uint32_t k = warp_id; k < seed_n; k += 8u) {
        uint32_t row = s_seed_idx[k];
        const int16_t *xrow = x_i16 + (size_t)row * (size_t)d;
        long long acc = warp_dot_i16(xrow, q_i16, d, lane);
        if (lane == 0u) s_exact[k] = (int64_t)acc;
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t i = 1u; i < seed_n; i++) {
            int64_t key = s_exact[i];
            int j = (int)i - 1;
            while (j >= 0 && s_exact[j] < key) {
                s_exact[j + 1] = s_exact[j];
                j--;
            }
            s_exact[j + 1] = key;
        }
        *d_floor = s_exact[top_k - 1u];
    }
}

__global__ void chord_hi8_filter_kernel(
    const int64_t *__restrict__ ubs,
    const int64_t *__restrict__ d_floor,
    uint32_t n,
    uint32_t row_offset,
    uint32_t *__restrict__ surv_idx,
    uint32_t *__restrict__ surv_cnt,
    uint32_t max_cands
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t fl = *d_floor;
    bool keep = (row < n) && (ubs[row] >= fl);

    uint32_t mask = __ballot_sync(0xffffffffu, keep);
    if (mask == 0u) return;

    uint32_t lane = threadIdx.x & 31u;
    uint32_t wcnt = (uint32_t)__popc(mask);
    uint32_t base = 0u;
    if (lane == 0u) {
        base = atomicAdd(surv_cnt, wcnt);
    }
    base = __shfl_sync(0xffffffffu, base, 0);
    if (keep) {
        uint32_t off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
        uint32_t pos = base + off;
        if (pos < max_cands) {
            surv_idx[pos] = row_offset + row;
        }
    }
}

__global__ void chord_hi8_refine_surv_kernel(
    const int16_t *__restrict__ x_i16,
    const int16_t *__restrict__ q_i16,
    const uint32_t *__restrict__ surv_idx,
    uint32_t refine_n,
    uint32_t d,
    int64_t *__restrict__ surv_sc
) {
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (wid >= refine_n) return;

    uint32_t row = surv_idx[wid];
    const int16_t *xrow = x_i16 + (size_t)row * (size_t)d;
    long long acc = warp_dot_i16(xrow, q_i16, d, lane);
    if (lane == 0u) {
        surv_sc[wid] = (int64_t)acc;
    }
}

/* Existing 2-stage persistent context (100% API-compatible) */
struct ChordCudaCtx {
    int8_t *d_hi8;
    uint8_t *d_shifts;
    uint32_t *d_sq_h2;
    uint32_t *d_sq_e2;
    int16_t *d_x_i16;
    int8_t *d_q_hi;
    int16_t *d_q_i16;
    int64_t *d_ubs;
    int64_t *d_blk_ub;
    uint32_t *d_blk_idx;
    int64_t *d_floor;
    uint32_t *d_surv_idx;
    int64_t *d_surv_sc;
    uint32_t *d_surv_cnt;
    uint32_t n;
    uint32_t d;
    uint32_t max_cands;
};

extern "C" void chord_cuda_destroy(void *vctx);

extern "C" void *chord_cuda_create(
    const int8_t *h_hi8,
    const uint8_t *h_shifts,
    const uint32_t *h_sq_h2,
    const uint32_t *h_sq_e2,
    const int16_t *h_x_i16,
    uint32_t n,
    uint32_t d,
    uint32_t max_cands
) {
    if (!h_hi8 || !h_shifts || !h_sq_h2 || !h_sq_e2 || !h_x_i16 || n == 0u || d == 0u || max_cands == 0u) {
        return nullptr;
    }
    ChordCudaCtx *ctx = new ChordCudaCtx{};
    ctx->n = n;
    ctx->d = d;
    ctx->max_cands = max_cands;
    if (cudaMalloc(&ctx->d_hi8, (size_t)n * d * sizeof(int8_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_shifts, (size_t)n * sizeof(uint8_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_sq_h2, (size_t)n * sizeof(uint32_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_sq_e2, (size_t)n * sizeof(uint32_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_x_i16, (size_t)n * d * sizeof(int16_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_q_hi, (size_t)d * sizeof(int8_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_q_i16, (size_t)d * sizeof(int16_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_ubs, (size_t)n * sizeof(int64_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_blk_ub, 128u * sizeof(int64_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_blk_idx, 128u * sizeof(uint32_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_floor, sizeof(int64_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_surv_idx, (size_t)max_cands * sizeof(uint32_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_surv_sc, (size_t)max_cands * sizeof(int64_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_surv_cnt, sizeof(uint32_t)) != cudaSuccess) { chord_cuda_destroy(ctx); return nullptr; }

    cudaMemcpy(ctx->d_hi8, h_hi8, (size_t)n * d * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_shifts, h_shifts, (size_t)n * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_sq_h2, h_sq_h2, (size_t)n * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_sq_e2, h_sq_e2, (size_t)n * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_x_i16, h_x_i16, (size_t)n * d * sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    return (void *)ctx;
}

extern "C" int chord_cuda_query_exact_topk(
    void *vctx,
    const int8_t *h_q_hi,
    const int16_t *h_q_i16,
    uint8_t sq,
    uint32_t sq_eq,
    uint32_t sq_q2,
    uint32_t top_k,
    uint32_t *h_surv_idx,
    int64_t *h_surv_sc,
    uint32_t *h_out_surv_cnt,
    int64_t *h_out_floor
) {
    ChordCudaCtx *ctx = reinterpret_cast<ChordCudaCtx *>(vctx);
    if (!ctx || !h_surv_idx || !h_surv_sc || !h_out_surv_cnt) return -1;
    if (ctx->n == 0u) {
        *h_out_surv_cnt = 0u;
        if (h_out_floor) *h_out_floor = (int64_t)LLONG_MIN;
        return 0;
    }
    cudaMemcpyAsync(ctx->d_q_hi, h_q_hi, (size_t)ctx->d * sizeof(int8_t), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(ctx->d_q_i16, h_q_i16, (size_t)ctx->d * sizeof(int16_t), cudaMemcpyHostToDevice, 0);
    cudaMemsetAsync(ctx->d_surv_cnt, 0, sizeof(uint32_t), 0);

    uint32_t grid1 = (ctx->n + 7u) / 8u;
    chord_hi8_ub_dp4a_kernel<<<grid1, 256>>>(
        ctx->d_hi8, ctx->d_shifts, ctx->d_sq_h2, ctx->d_sq_e2, ctx->d_q_hi,
        ctx->n, ctx->d, sq, sq_eq, sq_q2, ctx->d_ubs
    );
    chord_seed_reduce_blocks_kernel<<<64, 256>>>(ctx->d_ubs, ctx->n, ctx->d_blk_ub, ctx->d_blk_idx);
    chord_seed_finish_floor_kernel<<<1, 256>>>(
        ctx->d_blk_ub, ctx->d_blk_idx, 128u, ctx->d_x_i16, ctx->d_q_i16, ctx->n, ctx->d, top_k, ctx->d_floor
    );
    uint32_t grid_f = (ctx->n + 255u) / 256u;
    chord_hi8_filter_kernel<<<grid_f, 256>>>(
        ctx->d_ubs, ctx->d_floor, ctx->n, 0u, ctx->d_surv_idx, ctx->d_surv_cnt, ctx->max_cands
    );

    uint32_t surv_cnt = 0u;
    cudaMemcpy(&surv_cnt, ctx->d_surv_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    *h_out_surv_cnt = surv_cnt;
    if (h_out_floor) {
        cudaMemcpy(h_out_floor, ctx->d_floor, sizeof(int64_t), cudaMemcpyDeviceToHost);
    }

    uint32_t refine_n = surv_cnt < ctx->max_cands ? surv_cnt : ctx->max_cands;
    if (refine_n > 0u) {
        uint32_t grid_r = (refine_n + 7u) / 8u;
        chord_hi8_refine_surv_kernel<<<grid_r, 256>>>(
            ctx->d_x_i16, ctx->d_q_i16, ctx->d_surv_idx, refine_n, ctx->d, ctx->d_surv_sc
        );
        cudaMemcpy(h_surv_idx, ctx->d_surv_idx, (size_t)refine_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_surv_sc, ctx->d_surv_sc, (size_t)refine_n * sizeof(int64_t), cudaMemcpyDeviceToHost);
    }

    if (cudaGetLastError() != cudaSuccess) return -2;
    return (surv_cnt <= ctx->max_cands) ? 0 : 1;
}

extern "C" void chord_cuda_destroy(void *vctx) {
    ChordCudaCtx *ctx = reinterpret_cast<ChordCudaCtx *>(vctx);
    if (!ctx) return;
    cudaFree(ctx->d_hi8);
    cudaFree(ctx->d_shifts);
    cudaFree(ctx->d_sq_h2);
    cudaFree(ctx->d_sq_e2);
    cudaFree(ctx->d_x_i16);
    cudaFree(ctx->d_q_hi);
    cudaFree(ctx->d_q_i16);
    cudaFree(ctx->d_ubs);
    cudaFree(ctx->d_blk_ub);
    cudaFree(ctx->d_blk_idx);
    cudaFree(ctx->d_floor);
    cudaFree(ctx->d_surv_idx);
    cudaFree(ctx->d_surv_sc);
    cudaFree(ctx->d_surv_cnt);
    delete ctx;
}

/* =========================================================================
 * PART 2: 3-STAGE hi4 -> hi8 -> int16 CASCADE + LIVE GPU HOT_EXCISE (10M / 100M)
 * ========================================================================= */

/* Stage 1: 0.5 byte/dim hi4 packed offset-8 nibbles x hi8 query via hardware __dp4a!
 * Uses exact offset identity: sum((n_j - 8) * q_j) = sum(n_j * q_j) - 8 * sum_q_hi.
 * Requires d % 8 == 0 and d <= 4096. 1 warp per row, 8 warps/block.
 */
__global__ void chord_hi4_ub_dp4a_kernel(
    const uint8_t *__restrict__ hi4_packed,
    const uint8_t *__restrict__ shifts4,
    const uint32_t *__restrict__ sq_h4,
    const uint32_t *__restrict__ sq_e4,
    const int8_t *__restrict__ q_hi,
    uint32_t n,
    uint32_t d,
    uint8_t sq,
    uint32_t sq_eq,
    uint32_t sq_q2,
    int32_t sum_q_hi,
    int64_t *__restrict__ out_ub4
) {
    /* De-interleave q_hi into packed int8x4 even dims & odd dims in shared memory */
    __shared__ int32_t s_q_even[512]; /* up to d=4096 -> 512 int32s (2 KB) */
    __shared__ int32_t s_q_odd[512];  /* 2 KB */
    uint32_t tid = threadIdx.x;
    uint32_t d8 = d >> 3; /* number of 4-byte packed uint32 words per row (8 dims/word) */

    for (uint32_t w = tid; w < d8; w += blockDim.x) {
        uint32_t base = w << 3;
        uint32_t ev = ((uint32_t)(uint8_t)q_hi[base + 0u])
                    | ((uint32_t)(uint8_t)q_hi[base + 2u] << 8)
                    | ((uint32_t)(uint8_t)q_hi[base + 4u] << 16)
                    | ((uint32_t)(uint8_t)q_hi[base + 6u] << 24);
        uint32_t od = ((uint32_t)(uint8_t)q_hi[base + 1u])
                    | ((uint32_t)(uint8_t)q_hi[base + 3u] << 8)
                    | ((uint32_t)(uint8_t)q_hi[base + 5u] << 16)
                    | ((uint32_t)(uint8_t)q_hi[base + 7u] << 24);
        s_q_even[w] = (int32_t)ev;
        s_q_odd[w] = (int32_t)od;
    }
    __syncthreads();

    uint32_t warp_id = (blockIdx.x * blockDim.x + tid) >> 5;
    uint32_t lane = tid & 31u;
    if (warp_id >= n) return;

    const uint32_t *prow4 = reinterpret_cast<const uint32_t *>(
        hi4_packed + (size_t)warp_id * (size_t)(d >> 1)
    );
    int32_t acc = 0;

    /* Vectorized 8-byte (uint2 = 16 dims) loads -> 4 __dp4a instructions per load! */
    if ((d8 & 1u) == 0u) {
        uint32_t d16 = d8 >> 1;
        const uint2 *prow8 = reinterpret_cast<const uint2 *>(prow4);
        for (uint32_t k = lane; k < d16; k += 32u) {
            uint2 pw = prow8[k];
            uint32_t w0 = k << 1;
            int32_t ev0 = (int32_t)(pw.x & 0x0F0F0F0Fu);
            int32_t od0 = (int32_t)((pw.x >> 4) & 0x0F0F0F0Fu);
            int32_t ev1 = (int32_t)(pw.y & 0x0F0F0F0Fu);
            int32_t od1 = (int32_t)((pw.y >> 4) & 0x0F0F0F0Fu);
            acc = __dp4a(ev0, s_q_even[w0], acc);
            acc = __dp4a(od0, s_q_odd[w0], acc);
            acc = __dp4a(ev1, s_q_even[w0 + 1u], acc);
            acc = __dp4a(od1, s_q_odd[w0 + 1u], acc);
        }
    } else {
        for (uint32_t k = lane; k < d8; k += 32u) {
            uint32_t pw = prow4[k];
            int32_t ev = (int32_t)(pw & 0x0F0F0F0Fu);
            int32_t od = (int32_t)((pw >> 4) & 0x0F0F0F0Fu);
            acc = __dp4a(ev, s_q_even[k], acc);
            acc = __dp4a(od, s_q_odd[k], acc);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if (lane == 0u) {
        int32_t c4 = (int32_t)((int64_t)acc - (int64_t)sum_q_hi * 8LL);
        uint8_t s4 = shifts4[warp_id];
        int64_t ub4 = ((int64_t)c4 * (1LL << (s4 + sq)))
                    + ((int64_t)((uint64_t)sq_eq * (uint64_t)sq_h4[warp_id]) * (1LL << s4))
                    + ((int64_t)sq_q2 * (int64_t)sq_e4[warp_id]);
        out_ub4[warp_id] = ub4;
    }
}

/* Stage 2 of cascade: 1 warp per Stage-1 survivor evaluates exact hi8 DP4A bound -> emits Stage-2 survivors */
__global__ void chord_cascade_s2_hi8_kernel(
    const int8_t *__restrict__ hi8,
    const uint8_t *__restrict__ shifts8,
    const uint32_t *__restrict__ sq_h8,
    const uint32_t *__restrict__ sq_e8,
    const int8_t *__restrict__ q_hi,
    const uint32_t *__restrict__ s1_idx,
    uint32_t s1_n,
    uint32_t d,
    uint8_t sq,
    uint32_t sq_eq,
    uint32_t sq_q2,
    const int64_t *__restrict__ d_floor,
    uint32_t *__restrict__ s2_idx,
    uint32_t *__restrict__ s2_cnt,
    uint32_t max_s2
) {
    __shared__ int4 s_q16[256];
    uint32_t tid = threadIdx.x;
    bool use_vec16 = ((d & 15u) == 0u) && (d <= 4096u);
    uint32_t d16 = d >> 4;
    if (use_vec16) {
        const int4 *q16 = reinterpret_cast<const int4 *>(q_hi);
        for (uint32_t j = tid; j < d16; j += blockDim.x) {
            s_q16[j] = q16[j];
        }
        __syncthreads();
    }

    uint32_t wid = (blockIdx.x * blockDim.x + tid) >> 5;
    uint32_t lane = tid & 31u;
    if (wid >= s1_n) return;

    uint32_t row = s1_idx[wid];
    const int8_t *hrow = hi8 + (size_t)row * (size_t)d;
    int32_t acc = 0;

    if (use_vec16) {
        const int4 *hrow16 = reinterpret_cast<const int4 *>(hrow);
        for (uint32_t j = lane; j < d16; j += 32u) {
            int4 hv = hrow16[j];
            int4 qv = s_q16[j];
            acc = __dp4a(hv.x, qv.x, acc);
            acc = __dp4a(hv.y, qv.y, acc);
            acc = __dp4a(hv.z, qv.z, acc);
            acc = __dp4a(hv.w, qv.w, acc);
        }
    } else {
        for (uint32_t j = lane; j < d; j += 32u) {
            acc += (int32_t)hrow[j] * (int32_t)q_hi[j];
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if (lane == 0u) {
        uint8_t s8 = shifts8[row];
        int64_t ub8 = ((int64_t)acc * (1LL << (s8 + sq)))
                    + ((int64_t)((uint64_t)sq_eq * (uint64_t)sq_h8[row]) * (1LL << s8))
                    + ((int64_t)sq_q2 * (int64_t)sq_e8[row]);
        if (ub8 >= *d_floor) {
            uint32_t pos = atomicAdd(s2_cnt, 1u);
            if (pos < max_s2) {
                s2_idx[pos] = row;
            }
        }
    }
}

/* On-GPU deterministic blend synthesizer + exact Q15 + hi4 + hi8 packer for 10M / 100M scale!
 * Rows [0, n_seed) copy exact `d_seed_q15`; rows [n_seed, n_total) blend two deterministic seed
 * rows in FP32, re-normalize, quantize to Q15 int16, and pack hi4 (+ optional hi8 & x_i16).
 */
__global__ void chord_cuda_build_scale_kernel(
    const int16_t *__restrict__ d_seed_q15,
    uint32_t n_seed,
    uint32_t row_offset,
    uint32_t chunk_cnt,
    uint32_t d,
    uint64_t seed_salt,
    int hi4_only,
    uint8_t *__restrict__ d_hi4,
    uint8_t *__restrict__ d_shifts4,
    uint32_t *__restrict__ d_sq_h4,
    uint32_t *__restrict__ d_sq_e4,
    int8_t *__restrict__ d_hi8,
    uint8_t *__restrict__ d_shifts8,
    uint32_t *__restrict__ d_sq_h8,
    uint32_t *__restrict__ d_sq_e8,
    int16_t *__restrict__ d_x_i16,
    uint64_t *__restrict__ d_row_ids
) {
    /* 1 block = 1 row (256 threads) for fast shared-memory norm + max_abs + hi4/hi8 packing */
    __shared__ int16_t s_row[1024];
    __shared__ float s_buf[256];
    __shared__ uint64_t s_u64[256];
    __shared__ int s_max[256];

    uint32_t loc = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (loc >= chunk_cnt || d > 1024u) return;
    uint32_t row = row_offset + loc;

    if (row < n_seed) {
        const int16_t *src = d_seed_q15 + (size_t)row * (size_t)d;
        for (uint32_t j = tid; j < d; j += blockDim.x) {
            s_row[j] = src[j];
        }
        __syncthreads();
    } else {
        /* Deterministic SplitMix64 indices (ia, ib, alpha) strictly per global row_id */
        uint64_t z = ((uint64_t)row + 1ULL) * 0x9e3779b97f4a7c15ULL ^ seed_salt;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        uint32_t ia = (uint32_t)(z % (uint64_t)n_seed);
        uint32_t ib = (uint32_t)((z >> 21) % (uint64_t)n_seed);
        if (ib == ia) ib = (ia + 1u) % n_seed;
        float w = 0.25f + 0.5f * ((float)((z >> 42) & 0xFFFFu) / 65535.0f);
        float w2 = 1.0f - w;

        const int16_t *sa = d_seed_q15 + (size_t)ia * (size_t)d;
        const int16_t *sb = d_seed_q15 + (size_t)ib * (size_t)d;

        float lsum = 0.0f;
        for (uint32_t j = tid; j < d; j += blockDim.x) {
            float v = w * (float)sa[j] + w2 * (float)sb[j];
            lsum += v * v;
        }
        s_buf[tid] = lsum;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1) {
            if (tid < off) s_buf[tid] += s_buf[tid + off];
            __syncthreads();
        }
        float inv_n = 32767.0f / sqrtf(fmaxf(s_buf[0], 1e-8f));
        for (uint32_t j = tid; j < d; j += blockDim.x) {
            float v = (w * (float)sa[j] + w2 * (float)sb[j]) * inv_n;
            int iv = __float2int_rn(v);
            if (iv > 32767) iv = 32767;
            if (iv < -32767) iv = -32767;
            s_row[j] = (int16_t)iv;
        }
        __syncthreads();
    }

    if (tid == 0u && d_row_ids != nullptr) {
        d_row_ids[row] = (uint64_t)row;
    }

    /* Compute row max |x_j| */
    int lmax = 0;
    for (uint32_t j = tid; j < d; j += blockDim.x) {
        int v = (int)s_row[j];
        int av = v < 0 ? -v : v;
        if (av > lmax) lmax = av;
    }
    s_max[tid] = lmax;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1) {
        if (tid < off && s_max[tid + off] > s_max[tid]) s_max[tid] = s_max[tid + off];
        __syncthreads();
    }
    int mabs = s_max[0];

    /* Pack hi4 (0.5 B/dim) */
    uint8_t s4 = 13u;
    if (((mabs + 256) >> 9) <= 7) s4 = 9u;
    else if (((mabs + 512) >> 10) <= 7) s4 = 10u;
    else if (((mabs + 1024) >> 11) <= 7) s4 = 11u;
    else if (((mabs + 2048) >> 12) <= 7) s4 = 12u;
    int half4 = 1 << (s4 - 1u);

    uint64_t lh4 = 0ULL, le4 = 0ULL;
    uint8_t *p4 = d_hi4 + (size_t)row * (size_t)(d >> 1);
    for (uint32_t k = tid; k < (d >> 1); k += blockDim.x) {
        int v0 = (int)s_row[k << 1];
        int v1 = (int)s_row[(k << 1) + 1u];
        int q0 = (v0 + half4) >> s4;
        int q1 = (v1 + half4) >> s4;
        if (q0 > 7) q0 = 7; else if (q0 < -7) q0 = -7;
        if (q1 > 7) q1 = 7; else if (q1 < -7) q1 = -7;
        int r0 = v0 - q0 * (1 << s4);
        int r1 = v1 - q1 * (1 << s4);
        lh4 += (uint64_t)((int64_t)q0 * q0 + (int64_t)q1 * q1);
        le4 += (uint64_t)((int64_t)r0 * r0 + (int64_t)r1 * r1);
        p4[k] = (uint8_t)((uint8_t)(q0 + 8) | ((uint8_t)(q1 + 8) << 4));
    }
    s_u64[tid] = lh4;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1) {
        if (tid < off) s_u64[tid] += s_u64[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        d_shifts4[row] = s4;
        d_sq_h4[row] = dev_isqrt_ceil_u64(s_u64[0]);
    }
    __syncthreads();
    s_u64[tid] = le4;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1) {
        if (tid < off) s_u64[tid] += s_u64[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        d_sq_e4[row] = dev_isqrt_ceil_u64(s_u64[0]);
    }

    if (hi4_only) return;
    __syncthreads();

    /* Pack hi8 + store exact x_i16 */
    uint8_t s8 = 8u;
    if (((mabs + 16) >> 5) <= 127) s8 = 5u;
    else if (((mabs + 32) >> 6) <= 127) s8 = 6u;
    else if (((mabs + 64) >> 7) <= 127) s8 = 7u;
    int half8 = 1 << (s8 - 1u);

    uint64_t lh8 = 0ULL, le8 = 0ULL;
    int8_t *h8 = d_hi8 + (size_t)row * (size_t)d;
    int16_t *x16 = d_x_i16 + (size_t)row * (size_t)d;
    for (uint32_t j = tid; j < d; j += blockDim.x) {
        int v = (int)s_row[j];
        int qv = (v + half8) >> s8;
        if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
        int rv = v - qv * (1 << s8);
        lh8 += (uint64_t)((int64_t)qv * qv);
        le8 += (uint64_t)((int64_t)rv * rv);
        h8[j] = (int8_t)qv;
        x16[j] = (int16_t)v;
    }
    s_u64[tid] = lh8;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1) {
        if (tid < off) s_u64[tid] += s_u64[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        d_shifts8[row] = s8;
        d_sq_h8[row] = dev_isqrt_ceil_u64(s_u64[0]);
    }
    __syncthreads();
    s_u64[tid] = le8;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1) {
        if (tid < off) s_u64[tid] += s_u64[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        d_sq_e8[row] = dev_isqrt_ceil_u64(s_u64[0]);
    }
}

/* Live In-Place O(k) GPU hot_excise: copy conflict-free (src_tail -> dst_slot) swaps across all slabs! */
__global__ void chord_cascade_swap_excise_kernel(
    const uint32_t *__restrict__ dst_slots,
    const uint32_t *__restrict__ src_slots,
    uint32_t n_swaps,
    uint32_t d,
    uint8_t *__restrict__ d_hi4,
    uint8_t *__restrict__ d_shifts4,
    uint32_t *__restrict__ d_sq_h4,
    uint32_t *__restrict__ d_sq_e4,
    int8_t *__restrict__ d_hi8,
    uint8_t *__restrict__ d_shifts8,
    uint32_t *__restrict__ d_sq_h8,
    uint32_t *__restrict__ d_sq_e8,
    int16_t *__restrict__ d_x_i16,
    uint64_t *__restrict__ d_row_ids
) {
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (wid >= n_swaps) return;

    uint32_t dst = dst_slots[wid];
    uint32_t src = src_slots[wid];

    /* Copy hi4 (d/2 bytes) */
    uint32_t d_half = d >> 1;
    uint8_t *p4_dst = d_hi4 + (size_t)dst * (size_t)d_half;
    const uint8_t *p4_src = d_hi4 + (size_t)src * (size_t)d_half;
    for (uint32_t j = lane; j < d_half; j += 32u) p4_dst[j] = p4_src[j];

    /* Copy hi8 (d bytes) & x_i16 (d int16s) */
    if (d_hi8 != nullptr) {
        int8_t *h8_dst = d_hi8 + (size_t)dst * (size_t)d;
        const int8_t *h8_src = d_hi8 + (size_t)src * (size_t)d;
        for (uint32_t j = lane; j < d; j += 32u) h8_dst[j] = h8_src[j];
    }
    if (d_x_i16 != nullptr) {
        int16_t *x_dst = d_x_i16 + (size_t)dst * (size_t)d;
        const int16_t *x_src = d_x_i16 + (size_t)src * (size_t)d;
        for (uint32_t j = lane; j < d; j += 32u) x_dst[j] = x_src[j];
    }

    if (lane == 0u) {
        d_shifts4[dst] = d_shifts4[src];
        d_sq_h4[dst] = d_sq_h4[src];
        d_sq_e4[dst] = d_sq_e4[src];
        if (d_shifts8 != nullptr) {
            d_shifts8[dst] = d_shifts8[src];
            d_sq_h8[dst] = d_sq_h8[src];
            d_sq_e8[dst] = d_sq_e8[src];
        }
        if (d_row_ids != nullptr) {
            d_row_ids[dst] = d_row_ids[src];
        }
    }
}

/* Independent exact int64 brute-force kernel for 0-mismatch verification on 10M vectors */
__global__ void chord_bruteforce_i64_kernel(
    const int16_t *__restrict__ x_i16,
    const int16_t *__restrict__ q_i16,
    uint32_t n,
    uint32_t d,
    int64_t *__restrict__ out_scores
) {
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (wid >= n) return;
    const int16_t *xrow = x_i16 + (size_t)wid * (size_t)d;
    long long acc = warp_dot_i16(xrow, q_i16, d, lane);
    if (lane == 0u) out_scores[wid] = (int64_t)acc;
}

__global__ void chord_gather_row_ids_kernel(
    const uint64_t *__restrict__ d_row_ids,
    const uint32_t *__restrict__ d_slots,
    uint32_t cnt,
    uint64_t *__restrict__ d_out_ids
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cnt) d_out_ids[i] = d_row_ids[d_slots[i]];
}

struct ChordCudaCascadeCtx {
    uint8_t *d_hi4;
    uint8_t *d_shifts4;
    uint32_t *d_sq_h4;
    uint32_t *d_sq_e4;
    int8_t *d_hi8;
    uint8_t *d_shifts8;
    uint32_t *d_sq_h8;
    uint32_t *d_sq_e8;
    int16_t *d_x_i16;
    uint64_t *d_row_ids;
    int8_t *d_q_hi;
    int16_t *d_q_i16;
    int64_t *d_ubs4;
    int64_t *d_blk_ub;
    uint32_t *d_blk_idx;
    int64_t *d_floor;
    uint32_t *d_s1_idx;
    uint32_t *d_s1_cnt;
    uint32_t *d_s2_idx;
    uint32_t *d_s2_cnt;
    int64_t *d_s2_sc;
    uint64_t *d_s2_ids;
    uint32_t n;
    uint32_t cap_n;
    uint32_t d;
    uint32_t max_s1;
    uint32_t max_s2;
    int hi4_only;
};

extern "C" void chord_cascade_destroy(void *vctx);

extern "C" void *chord_cascade_create_from_seeds(
    const int16_t *h_seed_q15,
    uint32_t n_seed,
    uint32_t n_total,
    uint32_t d,
    uint64_t seed_salt,
    int hi4_only,
    uint32_t max_s1,
    uint32_t max_s2
) {
    if (!h_seed_q15 || n_seed == 0u || n_total == 0u || (d & 7u) != 0u || d == 0u || d > 1024u || max_s1 == 0u || max_s2 == 0u) return nullptr;
    ChordCudaCascadeCtx *ctx = new ChordCudaCascadeCtx{};
    ctx->n = n_total;
    ctx->cap_n = n_total;
    ctx->d = d;
    ctx->max_s1 = max_s1;
    ctx->max_s2 = max_s2;
    ctx->hi4_only = hi4_only;

    if (cudaMalloc(&ctx->d_hi4, (size_t)n_total * (size_t)(d >> 1)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_shifts4, (size_t)n_total) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_sq_h4, (size_t)n_total * sizeof(uint32_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_sq_e4, (size_t)n_total * sizeof(uint32_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_ubs4, (size_t)n_total * sizeof(int64_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_q_hi, (size_t)d) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_q_i16, (size_t)d * sizeof(int16_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_blk_ub, 128u * sizeof(int64_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_blk_idx, 128u * sizeof(uint32_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_floor, sizeof(int64_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_s1_idx, (size_t)max_s1 * sizeof(uint32_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_s1_cnt, sizeof(uint32_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_s2_idx, (size_t)max_s2 * sizeof(uint32_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_s2_cnt, sizeof(uint32_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_s2_sc, (size_t)max_s2 * sizeof(int64_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_s2_ids, (size_t)max_s2 * sizeof(uint64_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }

    if (!hi4_only) {
        if (cudaMalloc(&ctx->d_hi8, (size_t)n_total * (size_t)d) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
        if (cudaMalloc(&ctx->d_shifts8, (size_t)n_total) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
        if (cudaMalloc(&ctx->d_sq_h8, (size_t)n_total * sizeof(uint32_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
        if (cudaMalloc(&ctx->d_sq_e8, (size_t)n_total * sizeof(uint32_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
        if (cudaMalloc(&ctx->d_x_i16, (size_t)n_total * (size_t)d * sizeof(int16_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
        if (cudaMalloc(&ctx->d_row_ids, (size_t)n_total * sizeof(uint64_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    }

    int16_t *d_seeds = nullptr;
    if (cudaMalloc(&d_seeds, (size_t)n_seed * (size_t)d * sizeof(int16_t)) != cudaSuccess) { chord_cascade_destroy(ctx); return nullptr; }
    cudaMemcpy(d_seeds, h_seed_q15, (size_t)n_seed * (size_t)d * sizeof(int16_t), cudaMemcpyHostToDevice);

    /* Launch in chunks of up to 2,000,000 blocks to stay well below gridDim.x limits */
    uint32_t chunk = 2000000u;
    for (uint32_t off = 0u; off < n_total; off += chunk) {
        uint32_t cnt = (n_total - off < chunk) ? (n_total - off) : chunk;
        chord_cuda_build_scale_kernel<<<cnt, 256>>>(
            d_seeds, n_seed, off, cnt, d, seed_salt, hi4_only,
            ctx->d_hi4, ctx->d_shifts4, ctx->d_sq_h4, ctx->d_sq_e4,
            ctx->d_hi8, ctx->d_shifts8, ctx->d_sq_h8, ctx->d_sq_e8,
            ctx->d_x_i16, ctx->d_row_ids
        );
    }
    /* Fix row_ids globally to 0..n_total-1 when !hi4_only */
    cudaDeviceSynchronize();
    cudaFree(d_seeds);
    return (void *)ctx;
}

__global__ void chord_init_row_ids_kernel(uint64_t *d_row_ids, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d_row_ids[i] = (uint64_t)i;
}

extern "C" int chord_cascade_init_ids(void *vctx) {
    ChordCudaCascadeCtx *ctx = reinterpret_cast<ChordCudaCascadeCtx *>(vctx);
    if (!ctx || !ctx->d_row_ids) return -1;
    if (ctx->n == 0u) return 0;
    uint32_t grid = (ctx->n + 255u) / 256u;
    chord_init_row_ids_kernel<<<grid, 256>>>(ctx->d_row_ids, ctx->n);
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -2;
}

/* Execute 3-stage exact cascade: hi4 (0.5 B/dim) -> hi8 (1 B/dim) -> exact int16.
 * For hi4_only=1 (e.g., 100M x 1024 on 1x A100-80GB), executes Stage-1 hi4 screening against
 * caller-supplied `hi4_only_floor` and reports exact Stage-1 survivor count.
 */
extern "C" int chord_cascade_query_exact(
    void *vctx,
    const int8_t *h_q_hi,
    const int16_t *h_q_i16,
    uint8_t sq,
    uint32_t sq_eq,
    uint32_t sq_q2,
    int32_t sum_q_hi,
    uint32_t top_k,
    int64_t hi4_only_floor,
    uint64_t *h_out_ids,
    int64_t *h_out_sc,
    uint32_t *h_out_s1_cnt,
    uint32_t *h_out_s2_cnt
) {
    ChordCudaCascadeCtx *ctx = reinterpret_cast<ChordCudaCascadeCtx *>(vctx);
    if (!ctx || !h_out_s1_cnt || !h_out_s2_cnt) return -1;
    if (ctx->n == 0u) {
        *h_out_s1_cnt = 0u;
        *h_out_s2_cnt = 0u;
        return 0;
    }

    cudaMemcpyAsync(ctx->d_q_hi, h_q_hi, (size_t)ctx->d, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(ctx->d_q_i16, h_q_i16, (size_t)ctx->d * sizeof(int16_t), cudaMemcpyHostToDevice, 0);
    cudaMemsetAsync(ctx->d_s1_cnt, 0, sizeof(uint32_t), 0);
    cudaMemsetAsync(ctx->d_s2_cnt, 0, sizeof(uint32_t), 0);

    /* Stage 1: 0.5 byte/dim hi4 DP4A across all ctx->n vectors (chunked for 100M grid safety) */
    uint32_t row_chunk = 8000000u; /* 1M blocks per launch */
    for (uint32_t off = 0u; off < ctx->n; off += row_chunk) {
        uint32_t cnt = (ctx->n - off < row_chunk) ? (ctx->n - off) : row_chunk;
        uint32_t grid1 = (cnt + 7u) / 8u;
        chord_hi4_ub_dp4a_kernel<<<grid1, 256>>>(
            ctx->d_hi4 + (size_t)off * (size_t)(ctx->d >> 1),
            ctx->d_shifts4 + off,
            ctx->d_sq_h4 + off,
            ctx->d_sq_e4 + off,
            ctx->d_q_hi,
            cnt, ctx->d, sq, sq_eq, sq_q2, sum_q_hi,
            ctx->d_ubs4 + off
        );
    }

    if (ctx->hi4_only) {
        cudaMemcpyAsync(ctx->d_floor, &hi4_only_floor, sizeof(int64_t), cudaMemcpyHostToDevice, 0);
        for (uint32_t off = 0u; off < ctx->n; off += row_chunk) {
            uint32_t cnt = (ctx->n - off < row_chunk) ? (ctx->n - off) : row_chunk;
            uint32_t gf = (cnt + 255u) / 256u;
            chord_hi8_filter_kernel<<<gf, 256>>>(
                ctx->d_ubs4 + off, ctx->d_floor, cnt, off, ctx->d_s1_idx, ctx->d_s1_cnt, ctx->max_s1
            );
        }
        uint32_t s1_cnt = 0u;
        cudaMemcpy(&s1_cnt, ctx->d_s1_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        *h_out_s1_cnt = s1_cnt;
        *h_out_s2_cnt = 0u;
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }

    /* Seed exact floor from top-128 hi4 UBs */
    chord_seed_reduce_blocks_kernel<<<64, 256>>>(ctx->d_ubs4, ctx->n, ctx->d_blk_ub, ctx->d_blk_idx);
    chord_seed_finish_floor_kernel<<<1, 256>>>(
        ctx->d_blk_ub, ctx->d_blk_idx, 128u, ctx->d_x_i16, ctx->d_q_i16, ctx->n, ctx->d, top_k, ctx->d_floor
    );

    /* Filter Stage-1 survivors (ubs4 >= *d_floor) */
    for (uint32_t off = 0u; off < ctx->n; off += row_chunk) {
        uint32_t cnt = (ctx->n - off < row_chunk) ? (ctx->n - off) : row_chunk;
        uint32_t gf = (cnt + 255u) / 256u;
        chord_hi8_filter_kernel<<<gf, 256>>>(
            ctx->d_ubs4 + off, ctx->d_floor, cnt, off, ctx->d_s1_idx, ctx->d_s1_cnt, ctx->max_s1
        );
    }
    uint32_t s1_cnt = 0u;
    cudaMemcpy(&s1_cnt, ctx->d_s1_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    *h_out_s1_cnt = s1_cnt;

    /* Stage 2: Exact hi8 DP4A screening on Stage-1 survivors ONLY */
    uint32_t s1_proc = s1_cnt < ctx->max_s1 ? s1_cnt : ctx->max_s1;
    if (s1_proc > 0u) {
        uint32_t g2 = (s1_proc + 7u) / 8u;
        chord_cascade_s2_hi8_kernel<<<g2, 256>>>(
            ctx->d_hi8, ctx->d_shifts8, ctx->d_sq_h8, ctx->d_sq_e8, ctx->d_q_hi,
            ctx->d_s1_idx, s1_proc, ctx->d, sq, sq_eq, sq_q2, ctx->d_floor,
            ctx->d_s2_idx, ctx->d_s2_cnt, ctx->max_s2
        );
    }
    uint32_t s2_cnt = 0u;
    cudaMemcpy(&s2_cnt, ctx->d_s2_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    *h_out_s2_cnt = s2_cnt;

    /* Stage 3: Exact int16 x int16 -> int64 refinement on Stage-2 survivors ONLY */
    uint32_t s2_proc = s2_cnt < ctx->max_s2 ? s2_cnt : ctx->max_s2;
    if (s2_proc > 0u && h_out_ids && h_out_sc) {
        uint32_t g3 = (s2_proc + 7u) / 8u;
        chord_hi8_refine_surv_kernel<<<g3, 256>>>(
            ctx->d_x_i16, ctx->d_q_i16, ctx->d_s2_idx, s2_proc, ctx->d, ctx->d_s2_sc
        );
        uint32_t gid = (s2_proc + 255u) / 256u;
        chord_gather_row_ids_kernel<<<gid, 256>>>(ctx->d_row_ids, ctx->d_s2_idx, s2_proc, ctx->d_s2_ids);
        cudaMemcpy(h_out_ids, ctx->d_s2_ids, (size_t)s2_proc * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out_sc, ctx->d_s2_sc, (size_t)s2_proc * sizeof(int64_t), cudaMemcpyDeviceToHost);
    }

    if (cudaGetLastError() != cudaSuccess) return -2;
    if (s1_cnt > ctx->max_s1) return 1;
    if (s2_cnt > ctx->max_s2) return 2;
    return 0;
}

/* Direct 2-stage hi8 (1 B/dim) -> exact int16 path on ChordCudaCascadeCtx (e.g. 10M x 1024 in ~6-7 ms!). */
extern "C" int chord_cascade_query_hi8_direct(
    void *vctx,
    const int8_t *h_q_hi,
    const int16_t *h_q_i16,
    uint8_t sq,
    uint32_t sq_eq,
    uint32_t sq_q2,
    uint32_t top_k,
    uint64_t *h_out_ids,
    int64_t *h_out_sc,
    uint32_t *h_out_surv_cnt
) {
    ChordCudaCascadeCtx *ctx = reinterpret_cast<ChordCudaCascadeCtx *>(vctx);
    if (!ctx || ctx->hi4_only || !ctx->d_hi8 || !h_out_ids || !h_out_sc || !h_out_surv_cnt) return -1;
    if (ctx->n == 0u) {
        *h_out_surv_cnt = 0u;
        return 0;
    }

    cudaMemcpyAsync(ctx->d_q_hi, h_q_hi, (size_t)ctx->d, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(ctx->d_q_i16, h_q_i16, (size_t)ctx->d * sizeof(int16_t), cudaMemcpyHostToDevice, 0);
    cudaMemsetAsync(ctx->d_s2_cnt, 0, sizeof(uint32_t), 0);

    uint32_t row_chunk = 8000000u;
    for (uint32_t off = 0u; off < ctx->n; off += row_chunk) {
        uint32_t cnt = (ctx->n - off < row_chunk) ? (ctx->n - off) : row_chunk;
        uint32_t g1 = (cnt + 7u) / 8u;
        chord_hi8_ub_dp4a_kernel<<<g1, 256>>>(
            ctx->d_hi8 + (size_t)off * (size_t)ctx->d,
            ctx->d_shifts8 + off,
            ctx->d_sq_h8 + off,
            ctx->d_sq_e8 + off,
            ctx->d_q_hi,
            cnt, ctx->d, sq, sq_eq, sq_q2,
            ctx->d_ubs4 + off
        );
    }
    chord_seed_reduce_blocks_kernel<<<64, 256>>>(ctx->d_ubs4, ctx->n, ctx->d_blk_ub, ctx->d_blk_idx);
    chord_seed_finish_floor_kernel<<<1, 256>>>(
        ctx->d_blk_ub, ctx->d_blk_idx, 128u, ctx->d_x_i16, ctx->d_q_i16, ctx->n, ctx->d, top_k, ctx->d_floor
    );
    for (uint32_t off = 0u; off < ctx->n; off += row_chunk) {
        uint32_t cnt = (ctx->n - off < row_chunk) ? (ctx->n - off) : row_chunk;
        uint32_t gf = (cnt + 255u) / 256u;
        chord_hi8_filter_kernel<<<gf, 256>>>(
            ctx->d_ubs4 + off, ctx->d_floor, cnt, off, ctx->d_s2_idx, ctx->d_s2_cnt, ctx->max_s2
        );
    }

    uint32_t s2_cnt = 0u;
    cudaMemcpy(&s2_cnt, ctx->d_s2_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    *h_out_surv_cnt = s2_cnt;

    uint32_t s2_proc = s2_cnt < ctx->max_s2 ? s2_cnt : ctx->max_s2;
    if (s2_proc > 0u) {
        uint32_t g3 = (s2_proc + 7u) / 8u;
        chord_hi8_refine_surv_kernel<<<g3, 256>>>(
            ctx->d_x_i16, ctx->d_q_i16, ctx->d_s2_idx, s2_proc, ctx->d, ctx->d_s2_sc
        );
        uint32_t gid = (s2_proc + 255u) / 256u;
        chord_gather_row_ids_kernel<<<gid, 256>>>(ctx->d_row_ids, ctx->d_s2_idx, s2_proc, ctx->d_s2_ids);
        cudaMemcpy(h_out_ids, ctx->d_s2_ids, (size_t)s2_proc * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out_sc, ctx->d_s2_sc, (size_t)s2_proc * sizeof(int64_t), cudaMemcpyDeviceToHost);
    }
    if (cudaGetLastError() != cudaSuccess) return -2;
    return (s2_cnt <= ctx->max_s2) ? 0 : 2;
}

/* Live In-Place O(k) GPU hot_excise: swaps `n_swaps` conflict-free tail rows into excised slots,
 * shrinks `ctx->n -= total_excised`, and zero-wipes vacated GPU VRAM! (Hot == Cold).
 */
extern "C" int chord_cascade_hot_excise_swaps(
    void *vctx,
    const uint32_t *h_dst_slots,
    const uint32_t *h_src_slots,
    uint32_t n_swaps,
    uint32_t total_excised
) {
    ChordCudaCascadeCtx *ctx = reinterpret_cast<ChordCudaCascadeCtx *>(vctx);
    if (!ctx || total_excised > ctx->n) return -1;
    if (n_swaps > 0u && (!h_dst_slots || !h_src_slots)) return -1;
    if (n_swaps > 0u) {
        uint32_t *d_dst = nullptr, *d_src = nullptr;
        if (cudaMalloc(&d_dst, (size_t)n_swaps * sizeof(uint32_t)) != cudaSuccess) return -2;
        if (cudaMalloc(&d_src, (size_t)n_swaps * sizeof(uint32_t)) != cudaSuccess) { cudaFree(d_dst); return -2; }
        cudaMemcpy(d_dst, h_dst_slots, (size_t)n_swaps * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_src, h_src_slots, (size_t)n_swaps * sizeof(uint32_t), cudaMemcpyHostToDevice);
        uint32_t g = (n_swaps + 7u) / 8u;
        chord_cascade_swap_excise_kernel<<<g, 256>>>(
            d_dst, d_src, n_swaps, ctx->d,
            ctx->d_hi4, ctx->d_shifts4, ctx->d_sq_h4, ctx->d_sq_e4,
            ctx->d_hi8, ctx->d_shifts8, ctx->d_sq_h8, ctx->d_sq_e8,
            ctx->d_x_i16, ctx->d_row_ids
        );
        cudaDeviceSynchronize();
        cudaFree(d_dst);
        cudaFree(d_src);
    }
    uint32_t old_n = ctx->n;
    uint32_t new_n = old_n - total_excised;
    ctx->n = new_n;

    /* Physical VRAM zero-wipe of ALL excised tail payload AND metadata slots [new_n, old_n) */
    if (total_excised > 0u) {
        cudaMemsetAsync(ctx->d_hi4 + (size_t)new_n * (size_t)(ctx->d >> 1), 0, (size_t)total_excised * (size_t)(ctx->d >> 1), 0);
        cudaMemsetAsync(ctx->d_shifts4 + new_n, 0, (size_t)total_excised * sizeof(uint8_t), 0);
        cudaMemsetAsync(ctx->d_sq_h4 + new_n, 0, (size_t)total_excised * sizeof(uint32_t), 0);
        cudaMemsetAsync(ctx->d_sq_e4 + new_n, 0, (size_t)total_excised * sizeof(uint32_t), 0);
        if (ctx->d_ubs4) cudaMemsetAsync(ctx->d_ubs4 + new_n, 0, (size_t)total_excised * sizeof(int64_t), 0);
        if (ctx->d_hi8) cudaMemsetAsync(ctx->d_hi8 + (size_t)new_n * (size_t)ctx->d, 0, (size_t)total_excised * (size_t)ctx->d, 0);
        if (ctx->d_shifts8) cudaMemsetAsync(ctx->d_shifts8 + new_n, 0, (size_t)total_excised * sizeof(uint8_t), 0);
        if (ctx->d_sq_h8) cudaMemsetAsync(ctx->d_sq_h8 + new_n, 0, (size_t)total_excised * sizeof(uint32_t), 0);
        if (ctx->d_sq_e8) cudaMemsetAsync(ctx->d_sq_e8 + new_n, 0, (size_t)total_excised * sizeof(uint32_t), 0);
        if (ctx->d_x_i16) cudaMemsetAsync(ctx->d_x_i16 + (size_t)new_n * (size_t)ctx->d, 0, (size_t)total_excised * (size_t)ctx->d * sizeof(int16_t), 0);
        if (ctx->d_row_ids) cudaMemsetAsync(ctx->d_row_ids + new_n, 0, (size_t)total_excised * sizeof(uint64_t), 0);
    }
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -3;
}

/* Exact on-GPU int64 brute-force top-k oracle (for 0-mismatch verification at 10M!) */
extern "C" int chord_cascade_bruteforce_exact_scores(
    void *vctx,
    const int16_t *h_q_i16,
    int64_t *h_out_all_scores,
    uint64_t *h_out_all_ids
) {
    ChordCudaCascadeCtx *ctx = reinterpret_cast<ChordCudaCascadeCtx *>(vctx);
    if (!ctx || !ctx->d_x_i16 || !h_out_all_scores) return -1;
    if (ctx->n == 0u) return 0;
    cudaMemcpy(ctx->d_q_i16, h_q_i16, (size_t)ctx->d * sizeof(int16_t), cudaMemcpyHostToDevice);
    uint32_t row_chunk = 8000000u;
    for (uint32_t off = 0u; off < ctx->n; off += row_chunk) {
        uint32_t cnt = (ctx->n - off < row_chunk) ? (ctx->n - off) : row_chunk;
        uint32_t g = (cnt + 7u) / 8u;
        chord_bruteforce_i64_kernel<<<g, 256>>>(
            ctx->d_x_i16 + (size_t)off * (size_t)ctx->d, ctx->d_q_i16, cnt, ctx->d, ctx->d_ubs4 + off
        );
    }
    cudaMemcpy(h_out_all_scores, ctx->d_ubs4, (size_t)ctx->n * sizeof(int64_t), cudaMemcpyDeviceToHost);
    if (h_out_all_ids && ctx->d_row_ids) {
        cudaMemcpy(h_out_all_ids, ctx->d_row_ids, (size_t)ctx->n * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    }
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -2;
}

extern "C" uint32_t chord_cascade_live_count(void *vctx) {
    ChordCudaCascadeCtx *ctx = reinterpret_cast<ChordCudaCascadeCtx *>(vctx);
    return ctx ? ctx->n : 0u;
}

extern "C" void chord_cascade_destroy(void *vctx) {
    ChordCudaCascadeCtx *ctx = reinterpret_cast<ChordCudaCascadeCtx *>(vctx);
    if (!ctx) return;
    cudaFree(ctx->d_hi4);
    cudaFree(ctx->d_shifts4);
    cudaFree(ctx->d_sq_h4);
    cudaFree(ctx->d_sq_e4);
    if (ctx->d_hi8) cudaFree(ctx->d_hi8);
    if (ctx->d_shifts8) cudaFree(ctx->d_shifts8);
    if (ctx->d_sq_h8) cudaFree(ctx->d_sq_h8);
    if (ctx->d_sq_e8) cudaFree(ctx->d_sq_e8);
    if (ctx->d_x_i16) cudaFree(ctx->d_x_i16);
    if (ctx->d_row_ids) cudaFree(ctx->d_row_ids);
    cudaFree(ctx->d_q_hi);
    cudaFree(ctx->d_q_i16);
    cudaFree(ctx->d_ubs4);
    cudaFree(ctx->d_blk_ub);
    cudaFree(ctx->d_blk_idx);
    cudaFree(ctx->d_floor);
    cudaFree(ctx->d_s1_idx);
    cudaFree(ctx->d_s1_cnt);
    cudaFree(ctx->d_s2_idx);
    cudaFree(ctx->d_s2_cnt);
    cudaFree(ctx->d_s2_sc);
    cudaFree(ctx->d_s2_ids);
    delete ctx;
}

/* =========================================================================
 * PART 3: EXACT TWO-VIEW int16 REFINEMENT KERNEL FOR O(N) 100K GHOSTRANK
 * ========================================================================= */

/* Given a sparse list of surviving candidate pairs `(probe_idx[p], doc_idx[p])` produced
 * by tiled INT8 Tensor-Core `ub0 - bias >= floor` screening, computes exact two-view adjusted score:
 *   out_adj[p] = min(dot_i16(p0[pi], d0[dj]), dot_i16(p1[pi], d1[dj])) - doc_bias[dj]
 */
__global__ void chord_ghost_refine_pairs_kernel(
    const int16_t *__restrict__ d0_i16,
    const int16_t *__restrict__ d1_i16,
    const int16_t *__restrict__ p0_i16,
    const int16_t *__restrict__ p1_i16,
    const int64_t *__restrict__ doc_bias,
    const uint32_t *__restrict__ pair_p,
    const uint32_t *__restrict__ pair_d,
    uint32_t n_pairs,
    uint32_t d,
    int64_t *__restrict__ out_adj
) {
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (wid >= n_pairs) return;

    uint32_t pi = pair_p[wid];
    uint32_t dj = pair_d[wid];
    long long s0 = warp_dot_i16(d0_i16 + (size_t)dj * (size_t)d, p0_i16 + (size_t)pi * (size_t)d, d, lane);
    long long s1 = warp_dot_i16(d1_i16 + (size_t)dj * (size_t)d, p1_i16 + (size_t)pi * (size_t)d, d, lane);
    if (lane == 0u) {
        int64_t mn = (s0 < s1) ? (int64_t)s0 : (int64_t)s1;
        out_adj[wid] = mn - doc_bias[dj];
    }
}

extern "C" int chord_cuda_ghost_refine_pairs_dev(
    const int16_t *d_d0_i16,
    const int16_t *d_d1_i16,
    const int16_t *d_p0_i16,
    const int16_t *d_p1_i16,
    const int64_t *d_doc_bias,
    const uint32_t *d_pair_p,
    const uint32_t *d_pair_d,
    uint32_t n_pairs,
    uint32_t d,
    int64_t *d_out_adj
) {
    if (n_pairs == 0u) return 0;
    uint32_t g = (n_pairs + 7u) / 8u;
    chord_ghost_refine_pairs_kernel<<<g, 256>>>(
        d_d0_i16, d_d1_i16, d_p0_i16, d_p1_i16, d_doc_bias,
        d_pair_p, d_pair_d, n_pairs, d, d_out_adj
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
