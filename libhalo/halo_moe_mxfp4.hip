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
// mx_moe_row_kernel, a block a sorted row. Past it a block is four waves, a wave four 16x16 WMMA
// tiles side by side -- 64 output columns -- and the row tiles are cut from each expert's run,
// sixteen rows from its first: an expert's weights are then read once a sixteen of its rows, not
// once a sixteen-row window its run happens to straddle. Block b owns the tiles whose first row
// falls in its sixteen sorted rows (mx_moe_kernel says which those are, and why a wave is that
// wide); each row belongs to exactly one tile of one run, so it is written exactly once, zero
// when it is a dropped slot or a column past its class's width in this part.
//
// `w_tiled`: the experts' planes are in the tiled order (mx_tiled), which the host puts them in
// for a card that reads them from memory it shares with the CPU (rad_aux_tile).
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
    int wtile;  /* the weight and exponent planes in the tiled order (mx_tiled) */
};

/* An expert's weight or exponent plane: a table entry (stride[0] == 0, the shipped form) or its
 * slab of one stacked plane. */
__device__ __forceinline__ const uint8_t* mx_entry(const void* base, long step, int e) {
    return step ? (const uint8_t*)base + (long)e * step : ((const uint8_t* const*)base)[e];
}

/* Where row `n` of an expert's plane begins: `row` bytes a row in the source order, or -- the
 * tiled order -- sixteen rows interleaved `piece` bytes at a time: byte b of row n is byte
 * (b / piece) * 16 * piece + (n % 16) * piece + b % piece of the sixteen-row group n / 16. The
 * codes are tiled 64 bytes at a time and the exponents 4, a 128 of K both, so that what a tile
 * reads of its sixteen columns in one 128 is one contiguous kilobyte (and 64 bytes of exponents)
 * instead of sixteen lines a row apart -- 2048 bytes apart in NemoChonk's down projection, which
 * is sixteen lines of one cache set and eight pages -- while a column's own 64 bytes stay the
 * one line they were. */
__device__ __forceinline__ long mx_tiled(int tiled, int n, int row, int piece) {
    return tiled ? (long)(n >> 4) * (16L * row) + (long)(n & 15) * piece : (long)n * row;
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

/* One 32-value group of this lane's row against the eight columns it accumulates, the exact
 * product sum in F32 ascending k -- the chain libref's quant_dot forms.
 *
 * It exists because gfx1151's bf16 WMMA dot product rounds at about one ulp of its own result:
 * benign against any real scale, but a group whose E8M0 exponent is far from 127 multiplies that
 * residue by up to 2^128, and the reference -- whose 32-value sum is exact, the products of an
 * e2m1 code and an e4m3 byte always being exactly representable -- would hold a zero or a
 * subnormal there. The lane's own row supplies the activation values; the columns' codes come
 * from the wave, one column a lane. Every product below is exact, so the sum is too.
 *
 * A cold path, written to stay small: the two 16-wide steps as a real loop, each decoding its
 * own fragments. */
__device__ __forceinline__ void mx_exact8(const uint4 a0, const uint4 a1, unsigned dw0,
                                          unsigned dw1, int h, float* sub) {
#pragma unroll
    for (int ee = 0; ee < 8; ++ee) sub[ee] = 0.f;
#pragma nounroll
    for (int t = 0; t < 2; ++t) {
        const uint4 av = t ? a1 : a0;
        const uint32_t a4[4] = { av.x, av.y, av.z, av.w };
        union { v16bf f; uint32_t u[8]; } qa, qw;
        qa.f = halo::deq16_e4m3(a4);
        qw.f = mx_wfrag_x(t ? dw1 : dw0, h);
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) {
            float s = sub[ee];
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const uint32_t dw = __shfl_sync(0xFFFFFFFFFFFFFFFFull, qw.u[d], 2 * ee + h);
                s = __fmaf_rn(mx_bf(qa.u[d]), mx_bf(dw), s);
                s = __fmaf_rn(mx_bf(qa.u[d] >> 16), mx_bf(dw >> 16), s);
            }
            sub[ee] = s;
        }
    }
}

constexpr int MX_AS_GROUP = 128;            /* K per activation f32 scale      */
constexpr int MX_CT = 4;                    /* column tiles a wave             */
constexpr int MX_WAVES = 4;
constexpr int MX_BN = 16 * MX_CT * MX_WAVES;   /* output columns a block owns  */
constexpr int MX_RM = 16;                   /* sorted rows a block owns        */

typedef __attribute__((address_space(1))) const uint32_t* mx_gu32;

/* A block: MX_BN columns of the row tiles that begin in its MX_RM sorted rows, a wave MX_CT
 * 16x16 WMMA tiles side by side.
 *
 * The weights are the instruction's A operand and the activations its B: lane l of a wave holds
 * 16 of K of weight column (l & 15) and 16 of K of activation row (l & 15) (halo_wmma.h: gfx1151
 * keeps the whole 16-wide k run in a lane), and the D fragment hands that lane its own ROW's
 * sums at columns 2e + (l >> 4), eight a lane. So a row's sixteen columns are the two halves'
 * eights interleaved, and a lane stores its row's part of the wave as one contiguous run.
 *
 * Tiles are cut from each expert's run: tile j of a run that begins at row s is rows
 * [s + 16j, s + 16j + 16) of it, and belongs to the block that holds its first row. A block
 * therefore owns at most one later tile -- of the run that covers its first row -- and the first
 * tile of every run that begins inside it, and walks them in order.
 *
 * What bounds this kernel on gfx1151 is neither arithmetic nor bytes: it is the pages a wave
 * touches. A tile is sixteen rows, and in the planes' own layout sixteen rows are sixteen pages
 * -- an activation row of 4096 codes is a page, an output row of 4096 bf16 two -- so each time
 * a wave gathers its A rows or stores its sums it walks sixteen translations. Measured on a
 * real-text prefill pass's share of a split layer (12000 rows of 370 experts, HALO_PERF_ZIPF):
 * the same output bytes with the same stores, aimed at one page a wave, took 1.3 ms instead of
 * 6.9 at 4096 columns, and the gather of 4096-wide rows was 4 ms of a 9.5 ms pass. LDS is no
 * way round it -- staging the rows through it a row a wave cost more than the gather it saved.
 *
 * So a wave does more with each page it touches: MX_CT column tiles off one gather of its
 * sixteen rows, their sums stored 32 * MX_CT bytes a row. That is also a quarter of the waves,
 * each with one prologue, and the activation bytes unpacked once for the four tiles: 9.7 and
 * 10.3 ms a pass of that share at one tile a wave (4096 x 768, then 768 x 4096) are 7.0 and 8.5,
 * and 6.9 and 6.8 over experts in the tiled order. More tiles a wave do not fit the registers;
 * fewer, or two or eight waves a block, measured slower, as did asking for a 64's operands
 * ahead of the fold before it (the wait is not what is left).
 *
 * A tile reads a 128 of K at a time -- its weights (one 64-byte line a column), exponents,
 * activation bytes and scales -- before it unpacks any, so a wave waits on memory once a 128
 * and not once a 16; nothing in the loop is behind a per-lane test, an absent row loading the
 * plane's first row. The arithmetic a group is unchanged: the two 16-wide steps summed apart,
 * the exact fold behind its gate, (sub * sa) * sb.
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
    const int nb = blockIdx.y * MX_BN + 16 * MX_CT * wave;
    /* This lane's weight column of each column tile: which part it belongs to, which of the
     * class's rows that part's tile holds, and whether the column exists for each class at all
     * (`ckm`, a bit a column of the tile). A tail tile's columns past N are simply not written;
     * a column past a narrower class's width keeps the zero it is given.
     *
     * `wnx` is the same for column (c + h) of the tile: the lane loads THAT column's exponents,
     * so that one in-register permute a column pair hands each half the exponents of its own
     * columns, 2e + h (the half's lane 2e holds them). */
    const int fy = m.N / m.parts;
    int cpart[MX_CT], cwith[MX_CT];
    uint32_t cin[MX_CT];
#pragma unroll
    for (int ct = 0; ct < MX_CT; ++ct) {
        const int n = nb + 16 * ct + c;
        const bool col_in = n < m.N;
        cpart[ct] = col_in ? n / fy : 0;
        cwith[ct] = col_in ? n % fy : 0;
        cin[ct] = (uint32_t)__ballot(col_in) & 0xFFFFu;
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
        /* This lane's row is (lane & 15) of the tile; a row past the run, a dropped slot and a
         * row past the activation's own row count are all absent. */
        const int r = rt + c;
        int ar = -1;
        if (r < re) {
            const int sv = sorted[r];
            if (sv >= 0) {
                const int t = m.sorted_a ? r : sv / m.topk;
                if (t < m.Arows) ar = t;
            }
        }
        const bool rowon = ar >= 0;
        uint16_t* const yr = y + (long)r * m.yr + nb;
        if (!__any(rowon)) {
            /* A dead tile is its stores: a row's columns by the lane that holds the row. */
            if (h == 0 && r < re) {
#pragma unroll
                for (int ct = 0; ct < MX_CT; ++ct) {
                    if (nb + 16 * ct + 16 <= m.N) {
                        const uint4 z = make_uint4(0, 0, 0, 0);
                        __builtin_memcpy(yr + 16 * ct, &z, 16);
                        __builtin_memcpy(yr + 16 * ct + 8, &z, 16);
                    } else {
                        for (int q = 0; q < 16 && nb + 16 * ct + q < m.N; ++q)
                            yr[16 * ct + q] = (uint16_t)0;
                    }
                }
            }
            continue;
        }
        /* Every lane loads, an absent row from the plane's first row: its sums are never
         * stored, and a load behind a per-lane test is a branch a load. */
        const uint8_t* const ap = aq + (long)max(ar, 0) * m.ar;
        const float* const sp = as + (long)max(ar, 0) * m.asr;
        mx_gu32 wrow[MX_CT], srow[MX_CT];
        uint32_t ckm[MX_CT];
        const int fc = m.n[cls] / m.parts;
#pragma unroll
        for (int ct = 0; ct < MX_CT; ++ct) {
            const bool ok = ((cin[ct] >> c) & 1u) && cwith[ct] < fc;
            const int wn = ok ? cpart[ct] * fc + cwith[ct] : 0;
            const int wnx = __shfl_sync(0xFFFFFFFFFFFFFFFFull, wn, 16 * h + ((c + h) & 15));
            ckm[ct] = (uint32_t)__ballot(ok) & 0xFFFFu;
            wrow[ct] = (mx_gu32)(mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1) +
                                 mx_tiled(m.wtile, wn, m.wrow[cls], 64) + 4 * h);
            srow[ct] = (mx_gu32)(mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1) +
                                 mx_tiled(m.wtile, wnx, m.srow[cls], 4));
        }
        /* A column's next 128 of K is sixteen dwords on in its row, 256 in the tiled order;
         * its exponents one dword on, sixteen. */
        const int wq = m.wtile ? 256 : 16, sq = m.wtile ? 16 : 1;
        float total[MX_CT][8];
#pragma unroll
        for (int ct = 0; ct < MX_CT; ++ct)
#pragma unroll
            for (int ee = 0; ee < 8; ++ee) total[ct][ee] = 0.f;
        for (int kb = 0; kb < kc; kb += 128) {
            /* This half's dword of each 16-wide k step of each of the lane's columns
             * (mx_wfrag_x), and the exponents of the column it holds them for. */
            uint32_t wd[MX_CT][8], ex[MX_CT];
#pragma unroll
            for (int ct = 0; ct < MX_CT; ++ct) {
#pragma unroll
                for (int q = 0; q < 8; ++q) wd[ct][q] = wrow[ct][(kb / 128) * wq + 2 * q];
                ex[ct] = srow[ct][(kb / 128) * sq];
            }
            uint4 a8[8];
            __builtin_memcpy(a8, ap + kb, 128);
            /* The row's scales, a group of four at `a_group` 32 (each 32-value group folds its
             * own), else the 128's one. An absent row has none: it takes no part in the exact
             * fold's gate. */
            float sa[4];
            if (m.ag32) __builtin_memcpy(sa, sp + kb / 32, 16);
            else sa[0] = sa[1] = sa[2] = sa[3] = sp[kb / 128];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sg = rowon ? sa[g] : 0.f;
                /* The largest scale of the tile's rows, in every lane. */
                uint32_t sm = __float_as_uint(sg);
#define MX_ROT(LO, HI)                                                                        \
                sm = __float_as_uint(max(__uint_as_float(sm), __uint_as_float(                \
                    __builtin_amdgcn_permlane16(sm, sm, LO, HI, false, false))))
                MX_ROT(0xFEDCBA98u, 0x76543210u);
                MX_ROT(0xBA987654u, 0x3210FEDCu);
                MX_ROT(0x98765432u, 0x10FEDCBAu);
                MX_ROT(0x87654321u, 0x0FEDCBA9u);
#undef MX_ROT
                const float sgmax = __uint_as_float(sm);
                /* The group's two 16-wide k steps of the rows, unpacked once for the wave's
                 * column tiles. */
                v16bf qa[2];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint4 av = a8[2 * g + t];
                    const uint32_t a4[4] = { av.x, av.y, av.z, av.w };
                    qa[t] = halo::deq16_e4m3(a4);
                }
                /* The exponent of the column the lane holds it for, and whether any (row,
                 * column) of the wave has a scale large enough to magnify the mma's last-bit
                 * rounding past the tolerance: that group takes the exact fold. */
                float sx[MX_CT], sxmax = 0.f;
#pragma unroll
                for (int ct = 0; ct < MX_CT; ++ct) {
                    sx[ct] = mx_e8m0((ex[ct] >> (8 * g)) & 0xFFu);
                    sxmax = max(sxmax, sx[ct]);
                }
                /* The two 16-wide k steps go to separate accumulators, added in F32 rather than
                 * chained through the mma's own C: the products are exact, and a pair that
                 * cancels then cancels in the reference's terms. Then libref's quant_dot order,
                 * (sub * sa) * sb, so the numbers are its numbers; the exponents of the eight
                 * columns the lane accumulates are the half's lanes 2e. */
#define MX_FOLD(D0, D1, SX, EXACT)                                                            \
                do {                                                                          \
                    union { float f[8]; v8f v; } u;                                           \
                    u.v = halo::mma(mx_wfrag_x((D0), h), qa[0], (v8f)(0.f)) +                 \
                          halo::mma(mx_wfrag_x((D1), h), qa[1], (v8f)(0.f));                  \
                    if ((EXACT) && __any((SX) * sgmax > 1.f))                                 \
                        mx_exact8(a8[2 * g], a8[2 * g + 1], (D0), (D1), h, u.f);              \
                    const uint32_t sxu = __float_as_uint(SX);                                 \
                    _Pragma("unroll") for (int ee = 0; ee < 8; ++ee) {                        \
                        const uint32_t sel = 0x11111111u * (uint32_t)(2 * ee);                \
                        const float sb = __uint_as_float(                                     \
                            __builtin_amdgcn_permlane16(sxu, sxu, sel, sel, false, false));   \
                        tm[ee] = (u.f[ee] * sg) * sb;                                         \
                    }                                                                         \
                } while (0)
                if (!__any(sxmax * sgmax > 1.f)) {
#pragma unroll
                    for (int ct = 0; ct < MX_CT; ++ct) {
                        float tm[8];
                        MX_FOLD(wd[ct][2 * g], wd[ct][2 * g + 1], sx[ct], false);
#pragma unroll
                        for (int ee = 0; ee < 8; ++ee) total[ct][ee] += tm[ee];
                    }
                } else {
                    /* Cold: one copy for the wave's column tiles, each in its turn. */
#pragma nounroll
                    for (int ct = 0; ct < MX_CT; ++ct) {
                        uint32_t d0 = wd[0][2 * g], d1 = wd[0][2 * g + 1];
                        float sxc = sx[0], tm[8];
#pragma unroll
                        for (int j = 1; j < MX_CT; ++j)
                            if (ct == j) {
                                d0 = wd[j][2 * g];
                                d1 = wd[j][2 * g + 1];
                                sxc = sx[j];
                            }
                        MX_FOLD(d0, d1, sxc, true);
#pragma unroll
                        for (int j = 0; j < MX_CT; ++j)
                            if (ct == j) {
#pragma unroll
                                for (int ee = 0; ee < 8; ++ee) total[j][ee] += tm[ee];
                            }
                    }
                }
#undef MX_FOLD
            }
        }
        /* A dropped slot inside a live run keeps the zero: its fold is 0 * scale, and a column
         * whose E8M0 byte is 255 makes that 0 * NaN. A column past the class's width in this
         * part likewise. */
#pragma unroll
        for (int ct = 0; ct < MX_CT; ++ct) {
            uint32_t pk[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t v = 0;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int ee = 2 * q + j;
                    const bool on = rowon && ((ckm[ct] >> (2 * ee + h)) & 1u);
                    v |= (on ? (uint32_t)halo::f32_to_bf16(total[ct][ee]) : 0u) << (16 * j);
                }
                pk[q] = v;
            }
            if (nb + 16 * ct + 16 <= m.N) {
                /* The row's sixteen columns are the two halves' eights interleaved: 32 bytes by
                 * the lower half's lane. */
                uint32_t o[8];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t ot = __builtin_amdgcn_permlanex16(pk[q], pk[q], 0x76543210u,
                                                                     0xfedcba98u, false, false);
                    o[2 * q] = (pk[q] & 0xFFFFu) | (ot << 16);
                    o[2 * q + 1] = (pk[q] >> 16) | (ot & 0xFFFF0000u);
                }
                if (h == 0 && r < re) __builtin_memcpy(yr + 16 * ct, o, 32);
            } else if (r < re) {
#pragma unroll
                for (int ee = 0; ee < 8; ++ee)
                    if (nb + 16 * ct + 2 * ee + h < m.N)
                        yr[16 * ct + 2 * ee + h] = (uint16_t)(pk[ee >> 1] >> (16 * (ee & 1)));
            }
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
 * gate (an absent row takes no part in it), the same (sub * sa) * sb a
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
    const uint8_t* wrow = mx_entry(cls ? w1 : w0, m.wstep[cls], lo >> 1) + mx_tiled(m.wtile, wn, m.wrow[cls], 64);
    const uint8_t* srow = mx_entry(cls ? s1 : s0, m.sstep[cls], lo >> 1) + mx_tiled(m.wtile, wn, m.srow[cls], 4);
    const uint8_t* ap = aq + (long)t * m.ar;
    const float* sp = as + (long)t * m.asr;
    float* const slot = red + c;
    const int kb0 = wave * m.rw_kbs * 128, kb1 = min(kc, kb0 + m.rw_kbs * 128);
    for (int kb = kb0; kb < kb1; kb += 128) {
        uint4 wv[4], a8[8];
        unsigned exps;
        /* The column's 128 of K: 64 bytes on in its row, a kilobyte on in the tiled order. */
        __builtin_memcpy(wv, wrow + (kb / 128) * (m.wtile ? 1024 : 64), 64);
        __builtin_memcpy(&exps, srow + (kb / 128) * (m.wtile ? 64 : 4), 4);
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
            if (__any(sb * sa > 1.f)) {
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
    /* `w_tiled`: the experts' planes in the tiled order (mx_tiled), which needs whole sixteens
     * of rows and one part. */
    m.wtile = halo_geti_or(a, "w_tiled", 0) ? 1 : 0;
    if (m.wtile && (parts != 1 || nn[0] % 16 || nn[1] % 16)) return HALO_NO(RAD_E_SHAPE);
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
