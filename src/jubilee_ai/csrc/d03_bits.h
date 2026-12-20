/* SPDX-License-Identifier: Apache-2.0
 * Freestanding C99 / CUDA device arithmetic. Preconditions checked by host/producer:
 * finite |base| <= 2^49, |z| <= 2^62 - 1. Little-endian array of limbs.
 */
#ifndef D03_BITS_H
#define D03_BITS_H
typedef unsigned int U;
typedef unsigned long long W;
typedef long long I;
typedef char width_check[(~(U)0 == 4294967295U && ~(W)0 == 18446744073709551615ULL) ? 1 : -1];
#ifdef __CUDACC__
#define D03_FN static __device__ __forceinline__
#else
#define D03_FN static inline
#endif

D03_FN void d03_neg(W *a) {
    W carry = 1;
    for (U j = 0; j < 4; ++j) {
        a[j] = ~a[j] + carry;
        carry = carry && !a[j];
    }
}

D03_FN U d03_rne(U x, I z) {
    if (!z) return x;
    U e = (x >> 23) & 255U, shift = e ? e-1 : 0;
    if (e == 255U) return x;
    if (shift > 175U) return (x & 0x80000000U) | 0x7f800000U; /* precondition |base| <= 2^49; sign-preserving saturation prevents a[4] OOB without fabricating +qNaN */
    W m = (x & 8388607U) | (e ? 8388608U : 0U);
    W a[4] = {0,0,0,0};
    U j = shift >> 6, k = shift & 63U;
    a[j] = m << k;
    if (k && j < 3U) a[j+1] = m >> (64-k); /* shift <= 175 => j <= 2 */
    if (x >> 31) d03_neg(a);
    W low = ((W)z << 9);
    W high = ((W)z >> 55) | (z < 0 ? (~(W)0 << 9) : 0);
    a[2] += low;
    a[3] += high + (a[2] < low);
    U sign = (U)(a[3] >> 63) << 31;
    if (sign) d03_neg(a);
    j = 3;
    while (j && !a[j]) --j;
    if (!j && a[0] < 16777216U) return sign | (U)a[0];
    W top = a[j];
    U pos = 64*j;
    for (U step = 32; step; step >>= 1) {
        if (top >> step) {
            pos += step;
            top >>= step;
        }
    }
    shift = pos-23;
    j = shift >> 6;
    k = shift & 63U;
    W q = a[j] >> k;
    if (k && j < 3) q |= a[j+1] << (64-k);
    j = (shift-1) >> 6;
    k = (shift-1) & 63U;
    W sticky = a[j] & (((W)1 << k)-1);
    for (U i = 0; i < j; ++i) sticky |= a[i];
    if (((a[j] >> k) & 1) && (sticky || (q & 1))) ++q;
    return sign | ((shift << 23) + (U)q);
}

D03_FN W d03_key(U x, U token) {
    if ((x & 0x7fffffffU) > 0x7f800000U) return 0; /* fail closed: any NaN sorts strictly below -inf */
    if (x == 0x80000000U) x = 0;
    return ((W)(x ^ ((x >> 31) ? ~0U : 0x80000000U)) << 32) | (U)~token;
}
#endif
