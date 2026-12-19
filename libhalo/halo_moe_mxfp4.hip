// halo_moe_mxfp4.hip - moe_gemm_mxfp4a8: the grouped MXFP4 expert GEMM at every routed height,
// gfx1151.
//
// The stored weight is the canonical one: an e2m1 code per nibble along K (element 2i in the low
// nibble of byte i), one E8M0 exponent byte per 32 values, both in their source layout -- stacked,
// or as a table of per-expert pointers (stride[0] == 0, experts live in VRAM and, at `pooled`, in
// host-mapped memory). The activation is E4M3 with an f32 scale per (row, 128 of K) -- per (row,
// 32 of K) at `a_group` 32, MXFP8 codes, where each 32-value group folds its own scale -- the
// output bf16, and `sorted`/`offset` are moe_scatter's routing.
//
// libr4d decodes each code into an exact E4M3 byte and runs the fp8 WMMA, whose product is exact
// and whose 32-group sums it folds `sa * e8m0` into. gfx1151 has no fp8 matrix instruction (see
// halo_fp8_wmma.h), so both operands dequantise to bf16 here and take halo::mma, whose products
// are equally exact: an e2m1 value has one mantissa bit, an e4m3 value three, and both are exact
// in bf16, so each product is exact in f32 and the fold order of the numbers is libr4d's.
//
// The 2^-120 that halo::deq16_e4m3 leaves in an e4m3 value (halo_wmma.h) is not folded into a
// scale: the code table here is decoded by arithmetic with `ediff = +120`, so the weight fragment
// carries 2^120 and multiplies back to the exact product. Nothing is exponent-folded -- the E8M0
// byte is applied per 32 values as `(sub * sa) * sb`, exactly libref's quant_dot order -- which is
// what lets an E8M0 code of 255 produce the reference's NaN and a code of 0 its 2^-127.
//
// One thing does NOT carry over from gfx1201: the fp8 WMMA's product sum is exact (03 mantissa
// bits times 1 is 4, and f32 holds the sum), while gfx1151's bf16 WMMA rounds at about one ulp of
// its own result. Against a real block scale (the checkpoint spread halo_gemm_mxfp4a8_nt_m64
// measured is E8M0 114..129) that is far inside any tolerance, but the format's ends are 2^-127
// and 2^128: a group there multiplies the last-bit residue by up to 2^128, and the selftest
// exercises exactly that (codes 0 and 255 beside 252..254). So the two 16-wide k steps accumulate
// separately and are added in F32 -- a pair that cancels cancels in the reference's terms -- and a
// group whose scale times this lane's activation scale exceeds 1 (the exact fold's gate, see
// mx_exact8) is summed in F32 software instead, which reproduces the reference's exact zero.
//
// Two kernels serve the band. A pass of about a row an expert (a decode step) takes
// mx_moe_row_kernel, a block a sorted row. Past it a block is four waves over 64 output columns,
// a wave one 16x16 WMMA tile, and the row tiles are cut from each expert's run, sixteen rows
// from its first: an expert's weights are then read once a sixteen of its rows, not once a
// sixteen-row window its run happens to straddle. Block b owns the tiles whose first row falls
// in its sixteen sorted rows (mx_moe_kernel says which those are); each row belongs to exactly
// one tile of one run, so it is written exactly once, zero when it is a dropped slot or a column
// past its class's width in this part.
//
// An expert is entry e/2 of the table for its parity (`w` for even experts, `w_odd` for odd), N/K
// differ by parity through N_odd/K_odd, and with `parts` > 1 output column n is column
// (n % (N/parts)) of part (n / (N/parts)), i.e. weight row part * (n_e/parts) + within.
#include "halo.h"
#include "halo_args.h"
#include "halo_common.h"
#include "halo_launch.h"
#include "halo_wmma.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>

namespace {

/* The geometry libr4d's MxMeta carries, unchanged: two weight classes by expert parity, the
 * scale grids and the routing. */
struct MxMeta {
    long wstep[2], sstep[2];
    int wrow[2], srow[2], n[2], k[2];
    long ar, asr, yr;
    int T, Arows, N, K, experts, topk, sorted_a, parts;
    int rw_kbs;   /* mx_moe_row_kernel: 128-blocks of K a wave */
    int ag32;   /* the activation's scale per 32 of K (`a_group` 32, MXFP8) instead of per 128 */
};

/* An expert's weight or exponent plane: a table entry (stride[0] == 0, the shipped form) or its
 * slab of one stacked plane. */
__device__ __forceinline__ const uint8_t* mx_entry(const void* base, long step, int e) {
    return step ? (const uint8_t*)base + (long)e * step : ((const uint8_t* const*)base)[e];
}

/* One e2m1 code and its block's exponent shift as an exact bf16 bit pattern: value (2+m) * 2^(E-2)
 * with E = mag>>1 and m = mag&1, times 2^ediff. Zero keeps its sign and stays zero. */
__device__ __forceinline__ unsigned mx_e2m1_bf16(unsigned code, int ediff) {
    const unsigned mag = code & 7u;
    if (!mag) return (code & 8u) << 12;
    unsigned e = mag >> 1, mm = mag & 1u;
    if (mag == 1) mm = 0;   /* 0.5 is (1 + 0) * 2^-1, not (1 + 1/2) * 2^-1 */
    const unsigned ef = e + (unsigned)(ediff + 126);
    return ((code & 8u) << 12) | (ef << 7) | (mm << 6);
}

/* 2^120, the factor that cancels halo::deq16_e4m3's 2^-120 on the activation side. The largest
 * weight is 6 * 2^120, far inside bf16's range. */
#define MX_WSCALE 120

/* Eight e2m1 codes (one dword) at one exponent shift to four bf16-pair dwords, four codes a pass:
 * halo_gemm_mxfp4a8_nt_m64.hip's mx_frag8 (halo_gemm_mxfp4a8_tiled.hip says how), bit-identical
 * to mx_e2m1_bf16 for every code where 0 <= E + ediff + 126 <= 255, which MX_WSCALE keeps. */
typedef unsigned short mx_us2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ void mx_frag8(unsigned dw, int ediff, uint32_t* out) {
    const uint32_t ed = (uint32_t)(ediff << 7) & 0xFFFFu;
    const mx_us2 ED2 = __builtin_bit_cast(mx_us2, ed | (ed << 16));
    const uint32_t z = (0u - ed) & 0xFFFFu;
    const uint32_t T_LO = 0xC0800000u | (z & 0xFFu), T_HI = 0x3F3F3F00u | (z >> 8);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t x = __builtin_amdgcn_perm(dw, dw, h ? 0x03030202u : 0x01010000u);
        const uint32_t mag = (x & 0x00070007u) | ((x >> 4) & 0x07000700u);
        const uint32_t sg = ((x << 4) & 0x00800080u) | (x & 0x80008000u);
        const uint32_t lo = __builtin_amdgcn_perm(0xC0804000u, T_LO, mag);
        const uint32_t hi = __builtin_amdgcn_perm(0x40404040u, T_HI, mag);
        const mx_us2 p0 = __builtin_bit_cast(mx_us2, __builtin_amdgcn_perm(hi, lo, 0x05010400u)) + ED2;
        const mx_us2 p1 = __builtin_bit_cast(mx_us2, __builtin_amdgcn_perm(hi, lo, 0x07030602u)) + ED2;
        out[2 * h]     = __builtin_bit_cast(uint32_t, p0) | __builtin_amdgcn_perm(0u, sg, 0x010C000Cu);
        out[2 * h + 1] = __builtin_bit_cast(uint32_t, p1) | __builtin_amdgcn_perm(0u, sg, 0x030C020Cu);
    }
}

/* Sixteen consecutive k of this lane's column from the one dword this lane loads -- the codes
 * k + 8 * (lane >> 4) on -- to sixteen bf16: each half of the wave unpacks its own eight and the
 * halves trade (lane i reads lane i of the other half, which holds the same column), so a code
 * is unpacked once a column and not once a lane (60 -> 50 ms a decode step, and a prefill pass
 * 840 -> 1070 tok/s, on the same split). */
__device__ __forceinline__ v16bf mx_wfrag_x(unsigned dw, int h) {
    uint32_t own[4], oth[4];
    mx_frag8(dw, MX_WSCALE, own);
#pragma unroll
    for (int q = 0; q < 4; ++q)
        oth[q] = __builtin_amdgcn_permlanex16(own[q], own[q], 0x76543210u, 0xfedcba98u, false, false);
    union { uint32_t u[8]; v16bf f; } r;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        r.u[q] = h ? oth[q] : own[q];
        r.u[4 + q] = h ? own[q] : oth[q];
    }
    return r.f;
}

/* An E8M0 byte: 2^(e - 127), code 0 is 2^-127 (a subnormal f32), 255 is NaN -- libref's
 * e8m0_to_f32, and libr4d's bit pattern for both ends. */
__device__ __forceinline__ float mx_e8m0(unsigned e) {
    return __uint_as_float(e == 255u ? 0x7fc00000u : e ? (e << 23) : 0x00400000u);
}

/* The bits of a bf16 half as f32: bf16 is an f32's top half, so the widening is a shift. */
__device__ __forceinline__ float mx_bf(uint32_t bits) {
    return __uint_as_float((bits & 0xFFFFu) << 16);
}

/* One 32-value group of this lane's column against the eight rows it accumulates, the exact
 * product sum in F32 ascending k -- the chain libref's quant_dot forms.
 *
 * It exists because gfx1151's bf16 WMMA dot product rounds at about one ulp of its own result:
 * benign against any real scale, but a group whose E8M0 exponent is far from 127 multiplies that
 * residue by up to 2^128, and the reference -- whose 32-value sum is exact, the products of an
 * e2m1 code and an e4m3 byte always being exactly representable -- would hold a zero or a
 * subnormal there. The lanes' A values are one row a lane, so the eight rows come from the wave;
 * each lane's own column supplies the codes. Every product below is exact, so the sum is
 * too. */
__device__ __forceinline__ void mx_exact8(const uint32_t fa[2][8], const uint32_t fw[2][8], int h,
                                          float* sub) {
    float wf[32];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int j = 0; j < 16; ++j) wf[16 * c + j] = mx_bf(fw[c][j >> 1] >> (16 * (j & 1)));
#pragma unroll
    for (int ee = 0; ee < 8; ++ee) {
        const int r = 2 * ee + h;
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const uint32_t dw = __shfl_sync(0xFFFFFFFFFFFFFFFFull, fa[c][d], r);
                s = __fmaf_rn(mx_bf(dw), wf[16 * c + 2 * d], s);
                s = __fmaf_rn(mx_bf(dw >> 16), wf[16 * c + 2 * d + 1], s);
            }
        sub[ee] = s;
    }
}

constexpr int MX_AS_GROUP = 128;            /* K per activation f32 scale      */
constexpr int MX_BN = 64;                   /* output columns a block owns     */
constexpr int MX_RM = 16;                   /* sorted rows a block owns        */
constexpr int MX_WAVES = MX_BN / 16;        /* one 16x16 tile a wave           */

/* A block: MX_BN columns of the row tiles that begin in its MX_RM sorted rows.
 *
 * Lane l of a wave holds row (l & 15) of the A fragment and column (l & 15) of the B fragment
 * (halo_wmma.h: gfx1151 keeps the whole 16-wide k run in a lane), so the A gather is one 16-byte
 * chunk of one activation row a lane and needs no cross-lane step; the D fragment hands that lane
 * rows 2e + (l >> 4) of its column, eight sums a lane.
 *
 * Tiles are cut from each expert's run: tile j of a run that begins at row s is rows
 * [s + 16j, s + 16j + 16) of it, and belongs to the block that holds its first row. A block
 * therefore owns at most one later tile -- of the run that covers its first row -- and the first
 * tile of every run that begins inside it, and walks them in order. A prefill chunk of a layer
 * split between two cards leaves an expert a handful of rows here; cut from a fixed sixteen-row
 * grid, such a run took two tiles, each a pass over the expert's weights.
 *
 * A tile reads a 128 of K at a time -- its weights (one 64-byte line a column), exponents,
 * activation bytes and scales -- before it unpacks any, so a wave waits on memory once a 128
 * and not once a 16 (as mx_moe_row_kernel; measured there). The arithmetic a group is unchanged:
 * the two 16-wide steps summed apart, the exact fold behind its gate, (sub * sa) * sb.
 *
 * A tile with no live row -- the scatter's -1 tail, most of the plane when the other card's rows
 * are dropped here -- costs its stores. */
__global__ __launch_bounds__(32 * MX_WAVES) void mx_moe_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int h = lane >> 4, c = lane & 15;
    const int b0 = blockIdx.x * MX_RM;
    const int n = blockIdx.y * MX_BN + 16 * wave + c;
    /* This lane's column: which part it belongs to, which of the class's rows that part's tile
     * holds, and whether the column exists for each class at all. A tail block's columns past N
     * are simply not written; a column past a narrower class's width keeps the zero it is given. */
    const bool col_in = n < m.N;
    const int fy = m.N / m.parts;
    const int part = col_in ? n / fy : 0, within = col_in ? n % fy : 0;
    int fc[2], wn[2];
    bool cok[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        fc[q] = m.n[q] / m.parts;
        wn[q] = part * fc[q] + within;
        cok[q] = col_in && within < fc[q];
    }
    /* The expert whose run holds this block's first row: the last e with begin(e) <= b0, as
     * libref's routing search, which puts a row past the last offset in the last expert. */
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= b0) lo = mid; else hi = mid;
    }
    for (int e = lo; e < m.experts; ++e) {
        const int s = e == 0 ? 0 : off[e];
        const int end = e + 1 < m.experts ? off[e + 1] : m.T;
        if (s >= b0 + MX_RM) break;
        if (end <= s) continue;
        /* This block's tile of the run: its first, or -- the run began before the block -- the
         * one whose first row falls here, if the run reaches it. */
        const int rt = s >= b0 ? s : s + MX_RM * ((int)blockIdx.x - s / MX_RM);
        if (rt >= end) continue;
        const int re = min(end, rt + 16);
        const int cls = e & 1, kc = m.k[cls];
        /* The A fragment's row is (lane & 15) of the tile; a row past the run, a dropped slot
         * and a row past the activation's own row count all read as zeros. */
        const int ra = rt + c;
        int ar = -1;
        if (ra < re) {
            const int sv = sorted[ra];
            if (sv >= 0) {
                const int t = m.sorted_a ? ra : sv / m.topk;
                if (t < m.Arows) ar = t;
            }
        }
        if (!__any(ar >= 0)) {
            /* A dead tile is its stores: a row's sixteen columns as one 32-byte store by the lane
             * that holds the row. */
            const int nb = blockIdx.y * MX_BN + 16 * wave;
            const int r = rt + c;
            if (h == 0 && r < re) {
                uint16_t* yp = y + (long)r * m.yr + nb;
                if (nb + 16 <= m.N) {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    __builtin_memcpy(yp, &z, 16);
                    __builtin_memcpy(yp + 8, &z, 16);
                } else {
                    for (int q = 0; q < 16 && nb + q < m.N; ++q) yp[q] = (uint16_t)0;
                }
            }
            continue;
        }
        const uint8_t* ap = ar >= 0 ? aq + (long)ar * m.ar : nullptr;
        /* The activation row of each of the eight rows this lane accumulates: lane (2e + h) of
         * the wave holds it. */
        int asrow[8];
#pragma unroll
        for (int ee = 0; ee < 8; ++ee)
            asrow[ee] = __shfl_sync(0xFFFFFFFFFFFFFFFFull, ar, 2 * ee + h);
        const uint8_t* wrow = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1) +
                              (long)(cok[cls] ? wn[cls] : 0) * m.wrow[cls];
        const uint8_t* srow = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1) +
                              (long)(cok[cls] ? wn[cls] : 0) * m.srow[cls];
        float total[8];
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) total[ee] = 0.f;
        for (int kb = 0; kb < kc; kb += 128) {
            uint4 wv[4], a8[8];
            __builtin_memcpy(wv, wrow + kb / 2, 64);
            unsigned exps;
            __builtin_memcpy(&exps, srow + kb / 32, 4);
#pragma unroll
            for (int q = 0; q < 8; ++q) a8[q] = make_uint4(0, 0, 0, 0);
            if (ap) __builtin_memcpy(a8, ap + kb, 128);
            /* The scales of the eight rows, a group of four at `a_group` 32 (each 32-value
             * group folds its own), else the 128's one. An absent row counts as 1. */
            float act[8][4];
#pragma unroll
            for (int ee = 0; ee < 8; ++ee) {
                act[ee][0] = act[ee][1] = act[ee][2] = act[ee][3] = 1.f;
                if (asrow[ee] >= 0) {
                    const float* sp = as + (long)asrow[ee] * m.asr;
                    if (m.ag32) __builtin_memcpy(act[ee], sp + kb / 32, 16);
                    else act[ee][0] = act[ee][1] = act[ee][2] = act[ee][3] = sp[kb / 128];
                }
            }
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float amax = 0.f;
#pragma unroll
                for (int ee = 0; ee < 8; ++ee) amax = max(amax, act[ee][g]);
                /* The fragments of the group's two 16-wide k steps, and its codes. */
                uint32_t fa[2][8], fw[2][8];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint4 av = a8[2 * g + t];
                    const uint32_t a4[4] = { av.x, av.y, av.z, av.w };
                    const unsigned dw = t ? (h ? wv[g].w : wv[g].z) : (h ? wv[g].y : wv[g].x);
                    union { v16bf f; uint32_t u[8]; } qa, qw;
                    qa.f = halo::deq16_e4m3(a4);
                    qw.f = mx_wfrag_x(dw, h);
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        fa[t][d] = qa.u[d];
                        fw[t][d] = qw.u[d];
                    }
                }
                const float sb = mx_e8m0((exps >> (8 * g)) & 0xFFu);
                /* The two 16-wide k steps go to separate accumulators, added in F32 rather than
                 * chained through the mma's own C: the products are exact, and a pair that
                 * cancels then cancels in the reference's terms. A scale large enough to magnify
                 * the mma's last-bit rounding past the tolerance takes the exact fold. */
                v8f sub;
                if (__any(sb * amax > 1.f)) {
                    union { float f[8]; v8f v; } q;
                    mx_exact8(fa, fw, h, q.f);
                    sub = q.v;
                } else {
                    union { float f[8]; v8f v; } q;
                    q.v = (v8f)(0.f);
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        union { uint32_t u[8]; v16bf f; } ua, uw;
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            ua.u[d] = fa[t][d];
                            uw.u[d] = fw[t][d];
                        }
                        q.v += halo::mma(ua.f, uw.f, (v8f)(0.f));
                    }
                    sub = q.v;
                }
                /* libref's quant_dot order, (sub * sa) * sb, so the numbers are its numbers. */
#pragma unroll
                for (int ee = 0; ee < 8; ++ee) total[ee] += (sub[ee] * act[ee][g]) * sb;
            }
        }
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) {
            const int r = rt + 2 * ee + h;
            if (r >= re || !col_in) continue;
            /* A dropped slot inside a live run keeps the zero: its fold is 0 * scale, and a
             * column whose E8M0 byte is 255 makes that 0 * NaN. Column past the class's width
             * in this part likewise. */
            y[(long)r * m.yr + n] = (cok[cls] && asrow[ee] >= 0) ? halo::f32_to_bf16(total[ee])
                                                                 : (uint16_t)0;
        }
    }
}

/* The exact fold for row 0 of the tile alone: mx_exact8's chain for ee 0 of the lower half. */
__device__ __forceinline__ float mx_exact1(const uint32_t fa[2][8], const uint32_t fw[2][8]) {
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const uint32_t dw = __shfl_sync(0xFFFFFFFFFFFFFFFFull, fa[c][d], 0);
            s = __fmaf_rn(mx_bf(dw), mx_bf(fw[c][d]), s);
            s = __fmaf_rn(mx_bf(dw >> 16), mx_bf(fw[c][d] >> 16), s);
        }
    return s;
}

/* A short pass: one sorted row a block, K split over the block's waves.
 *
 * A decode step routes about a row an expert, and a wave that walks an expert row's whole K waits
 * on memory once a step: nothing else is in flight for it, so the card idles on latency (one row
 * of 768 x 4096 took 270 us against the dense MXFP4 row's 20). Here a block is one sorted row by
 * one 16-column tile, its K cut into runs of rw_kbs 128-blocks, a wave a run, so a row keeps
 * N / 16 * K / (128 * rw_kbs) waves' loads in flight; a wave reads a 128-block's weights (one
 * 64-byte line a column), exponents, activation and scales before it unpacks any. On gfx1151,
 * 14 live rows of 360 experts: 4096 x 768 508 -> 147 us, 768 x 4096 948 -> 161 us, and
 * NemoChonk-Nano's decode step with its experts split between an R9700 and this card
 * 49 -> 37 ms.
 *
 * The arithmetic is the tile kernel's for a row alone in its tile, bit for bit: the same
 * fragments, the same two separately summed 16-wide steps, the same exact fold behind the same
 * gate (the tile's other rows are absent there and count as scale 1), the same (sub * sa) * sb a
 * group -- and the groups' terms, parked in LDS, are added by one wave in ascending K, which is
 * the tile kernel's chain. */
constexpr int MX_RW_WAVES = 32;
__global__ __launch_bounds__(32 * MX_RW_WAVES) void mx_moe_row_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    HALO_DYN_LDS(float, red);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int h = lane >> 4, c = lane & 15;
    const int r = blockIdx.x;
    const int n = blockIdx.y * 16 + c;
    const bool col_in = n < m.N;
    uint16_t* const out = y + (long)r * m.yr + n;
    /* Uniform over the block: the row, its activation row, its expert. A dropped slot -- the
     * scatter's -1 tail, most of the plane when the experts are split between two cards -- and a
     * row past the activation's own count keep the zero. */
    const int sv = sorted[r];
    const int t = sv < 0 ? -1 : (m.sorted_a ? r : sv / m.topk);
    if (t < 0 || t >= m.Arows) {
        if (wave == 0 && h == 0 && col_in) *out = (uint16_t)0;
        return;
    }
    /* The last e with begin(e) <= r, as the tile kernel's search. */
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= r) lo = mid; else hi = mid;
    }
    const int cls = lo & 1, kc = m.k[cls];
    const int fy = m.N / m.parts;
    const int part = col_in ? n / fy : 0, within = col_in ? n % fy : 0;
    const int fc = m.n[cls] / m.parts;
    const bool cok = col_in && within < fc;
    const int wn = cok ? part * fc + within : 0;
    const uint8_t* wrow = mx_entry(cls ? w1 : w0, m.wstep[cls], lo >> 1) + (long)wn * m.wrow[cls];
    const uint8_t* srow = mx_entry(cls ? s1 : s0, m.sstep[cls], lo >> 1) + (long)wn * m.srow[cls];
    const uint8_t* ap = aq + (long)t * m.ar;
    const float* sp = as + (long)t * m.asr;
    float* const slot = red + c;
    const int kb0 = wave * m.rw_kbs * 128, kb1 = min(kc, kb0 + m.rw_kbs * 128);
    for (int kb = kb0; kb < kb1; kb += 128) {
        uint4 wv[4], a8[8];
        __builtin_memcpy(wv, wrow + kb / 2, 64);
        unsigned exps;
        __builtin_memcpy(&exps, srow + kb / 32, 4);
        /* The A fragment's row is (lane & 15) of the tile, and the tile's one row is row 0. */
#pragma unroll
        for (int q = 0; q < 8; ++q) a8[q] = make_uint4(0, 0, 0, 0);
        if (c == 0) __builtin_memcpy(a8, ap + kb, 128);
        float sa4[4];
        if (m.ag32) __builtin_memcpy(sa4, sp + kb / 32, 16);
        else sa4[0] = sa4[1] = sa4[2] = sa4[3] = sp[kb / 128];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sa = sa4[g];
            uint32_t fa[2][8], fw[2][8];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint4 av = a8[2 * g + q];
                const uint32_t a4[4] = { av.x, av.y, av.z, av.w };
                const unsigned dw = q ? (h ? wv[g].w : wv[g].z) : (h ? wv[g].y : wv[g].x);
                union { v16bf f; uint32_t u[8]; } qa, qw;
                qa.f = halo::deq16_e4m3(a4);
                qw.f = mx_wfrag_x(dw, h);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    fa[q][d] = qa.u[d];
                    fw[q][d] = qw.u[d];
                }
            }
            const float sb = mx_e8m0((exps >> (8 * g)) & 0xFFu);
            float sub;
            if (__any(sb * max(sa, 1.f) > 1.f)) {
                sub = mx_exact1(fa, fw);
            } else {
                union { float f[8]; v8f v; } q8;
                q8.v = (v8f)(0.f);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    union { uint32_t u[8]; v16bf f; } ua, uw;
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        ua.u[d] = fa[q][d];
                        uw.u[d] = fw[q][d];
                    }
                    q8.v += halo::mma(ua.f, uw.f, (v8f)(0.f));
                }
                sub = q8.f[0];
            }
            /* Row 0 of the tile is element 0 of the lower half's lanes. */
            if (h == 0) slot[(kb / 32 + g) * 16] = (sub * sa) * sb;
        }
    }
    __syncthreads();
    if (wave != 0 || h != 0 || !col_in) return;
    float total = 0.f;
    for (int g = 0; g < kc / 32; ++g) total += slot[g * 16];
    *out = cok ? halo::f32_to_bf16(total) : (uint16_t)0;
}

/* The expert-parity table a weight or exponent plane is stored in: [e][n][k] with the parity's
 * own n and k, `bits` wide, and either a pointer table or one plane per (ne + 1 - q) / 2 experts. */
int mx_table(const RadTensor* t, uint32_t dtype, int bits, long experts, long n, long k,
             long* step, int* row) {
    if (!t || !t->data || t->rank != 3 || t->dtype != dtype || t->shape[0] < experts ||
        t->shape[1] != n || t->shape[2] != k || t->stride[2] != 1 || t->stride[1] < k ||
        (t->stride[1] * bits) % 8 || t->stride[1] * bits / 8 > INT_MAX)
        return HALO_NO(RAD_E_SHAPE);
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return HALO_NO(RAD_E_STRIDE);
    *step = t->stride[0] * bits / 8;
    *row = (int)(t->stride[1] * bits / 8);
    return RAD_OK;
}

int mx_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return HALO_NO(RAD_E_INVAL);
    const RadTensor* aq = rad_arg_in(a, 0);
    const RadTensor* as = rad_arg_in(a, 1);
    const RadTensor* sorted = rad_arg_in(a, 4);
    const RadTensor* off = rad_arg_in(a, 5);
    const RadTensor* y = rad_arg_in(a, 8);
    if (!aq || !as || !sorted || !off || !y) return HALO_NO(RAD_E_INVAL);
    MxMeta m{};
    const long n0 = halo_geti_or(a, "N", 0), k0 = halo_geti_or(a, "K", 0);
    const long nn[2] = { n0, halo_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, halo_geti_or(a, "K_odd", k0) };
    const long ne = halo_geti_or(a, "n_expert", 0), top = halo_geti_or(a, "top_k", 0),
               parts = halo_geti_or(a, "parts", 1);
    /* `group` is the activation scale's block along K (one f32 per 128 values), not the MX
     * format's 32-value exponent group, which is fixed and not a parameter. */
    if (ne < 2 || ne > 512 || top < 1 || top > ne || parts < 1 || parts > INT_MAX ||
        halo_geti_or(a, "group", 0) != MX_AS_GROUP)
        return HALO_NO(RAD_E_SHAPE);
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 1 || nn[q] > INT_MAX - 16 || kk[q] < 128 || kk[q] > INT_MAX || kk[q] % 128 ||
            nn[q] % parts)
            return HALO_NO(RAD_E_SHAPE);
        m.n[q] = (int)nn[q];
        m.k[q] = (int)kk[q];
        int rc = mx_table(w[q], RAD_FP4E2M1, 4, (ne + 1 - q) / 2, nn[q], kk[q], &m.wstep[q],
                          &m.wrow[q]);
        if (rc < 0) return rc;
        const uint32_t dt = s[q] ? s[q]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return HALO_NO(RAD_E_DTYPE);
        rc = mx_table(s[q], dt, 8, (ne + 1 - q) / 2, nn[q], kk[q] / 32, &m.sstep[q], &m.srow[q]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    /* `a_group`: the activation scale's block along K, 128 (the default) or 32 (MXFP8 codes,
     * NemoChonk's routed experts), as libr4d's row. */
    const long ag = halo_geti_or(a, "a_group", MX_AS_GROUP);
    if (ag != MX_AS_GROUP && ag != 32) return HALO_NO(RAD_E_SHAPE);
    m.ag32 = ag == 32 ? 1 : 0;
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return HALO_NO(RAD_E_DTYPE);
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] != m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] != m.K / ag || as->stride[1] != 1 || as->stride[0] < m.K / ag ||
        y->rank != 2 || y->shape[0] < 1 || y->shape[0] > INT_MAX || y->shape[1] != m.N ||
        y->stride[1] != 1 || y->stride[0] < m.N || sorted->rank != 1 || sorted->stride[0] != 1 ||
        sorted->shape[0] < y->shape[0] || off->rank != 1 || off->stride[0] != 1 ||
        off->shape[0] < ne + 1)
        return HALO_NO(RAD_E_SHAPE);
    const char* ord = halo_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return HALO_NO(RAD_E_INVAL);
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)y->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return HALO_NO(RAD_E_SHAPE);
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = (int)parts;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = y->stride[0];
    hipStream_t st = (hipStream_t)stream;
    const bool shortp = (long)m.T <= 2 * ne;   /* decode-sized: about a row an expert */
    if (shortp) {
        /* mx_moe_row_kernel's cut: runs of about four 128-blocks, all the same length where K
         * allows (an uneven last run costs more than a longer one: 768 is best whole, 4096 in
         * eight; measured on gfx1151 at 5, 14 and 28 live rows). */
        const int kbn = m.K / 128;
        const int sk = std::clamp(kbn / 4, 1, MX_RW_WAVES);
        m.rw_kbs = (kbn + sk - 1) / sk;
        const size_t lds = (size_t)(m.K / 32) * 16 * sizeof(float);
        if (lds <= 48 * 1024) {
            const long gx = m.T, gy = ((long)m.N + 15) / 16;
            if (gx < 1 || gy < 1 || gy > 65535L) return HALO_NO(RAD_E_SHAPE);
            hipLaunchKernelGGL(mx_moe_row_kernel, dim3((unsigned)gx, (unsigned)gy), dim3(32 * sk),
                               lds, st, (const uint8_t*)aq->data, (const float*)as->data,
                               w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                               (const int*)sorted->data, (const int*)off->data,
                               (uint16_t*)y->data, m);
            return RAD_OK;
        }
    }
    const long gx = ((long)m.T + MX_RM - 1) / MX_RM, gy = ((long)m.N + MX_BN - 1) / MX_BN;
    if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return HALO_NO(RAD_E_SHAPE);
    hipLaunchKernelGGL(mx_moe_kernel, dim3((unsigned)gx, (unsigned)gy), dim3(32 * MX_WAVES), 0,
                       st, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                       (const int*)off->data, (uint16_t*)y->data, m);
    return RAD_OK;
}

}  // namespace

extern "C" int halo_rad_moe_mxfp4(const RadArgs* a, RadStream stream) { return mx_body(a, stream); }
