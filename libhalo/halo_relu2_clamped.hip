/* halo_relu2_clamped.hip -- relu2_clamped on bf16 rows, gfx1151:
 *
 *   y = max(limit tanh(x / limit), 0)^2
 *
 * Mistral's clamped_relu2, the activation of NemoChonk-Nano's (mistrallarge5) routed experts
 * (`round` 1: the clamp rounded to bf16 before the square), shared expert and dense FFN. Derived
 * from libr4d's r4d_nemochonk_elem_bf16.hip (relu2c, relu2_clamped_kernel, r4d_rad_relu2_clamped)
 * by the rename transform; the wide-residual ops of that unit are not ported here.
 *
 * The arithmetic and every rounding point are libref's (ref_elementwise.cpp ref_relu2_clamped), in
 * the same order, and libr4d's to the statement: libhalo builds -ffp-contract=off as well, so
 * nothing is contracted. What is not bit-for-bit is the transcendental: libm's tanhf against the
 * device's, each within an ulp or two of f32. It is rounded to bf16 before it is used (`round`)
 * or feeds one bf16 rounding (without), so the outputs agree but for the rare value an f32 ulp
 * pushes across a bf16 rounding boundary: one bf16 ulp at most, which the selftest allows. The
 * device tanhf is the same HIP device library's on gfx1151 as on gfx1201 (no matrix or fp8
 * instruction is involved), not re-measured on this card.
 *
 * A memory-bound row op; nothing here is worth a matrix core. Each thread owns eight consecutive
 * columns of one row when every row pitch and base allows a 16-byte access (the model's widths --
 * 3072, 4096, 12288 -- always do), else one column. The grid is flat over (row, column group)
 * with a grid-stride loop, so a routed step's 10 x tokens rows (past gridDim.y's 65535) need no
 * second form.
 *
 * The chained form (halo_chain.h) is libr4d's, taken where the launch carries `chain` at decode
 * heights. The row is not listed in rad_kernel_chain (halo_rows.cpp) until it has been run on the
 * card, so the engine issues the plain form.
 */
#include <hip/hip_runtime.h>

#include "halo_args.h"
#include "halo_chain.h"
#include "halo_common.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kThreads = 256;
/* The most rows a chained launch takes: a verify step's routed rows (1 + 3 tokens, ten experts a
 * token). */
constexpr long kChainRows = 64;

/* bf16 rounding exactly as the host's rad_f32_to_bf16 (st_dt): nearest even, a NaN kept NaN. */
__device__ __forceinline__ uint16_t rne(float f) { return (uint16_t)(bf16_hi_rne_nan(f) >> 16); }
__device__ __forceinline__ float bf(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float rnd(float f) { return bf(rne(f)); }

/* `inv` is 1 / limit when that is exact (limit a power of two, the model's 16), where x * inv is
 * x / limit to the bit and a multiply instead of a correctly rounded division; 0 otherwise. */
__device__ __forceinline__ float relu2c(float v, float limit, float inv, int round) {
    float t = limit * tanhf(inv != 0.0f ? v * inv : v / limit);
    if (round) t = rnd(t);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;   /* max(t, 0), NaN propagating (libref's) */
    return t * t;
}

template <int V, class CH>
__global__ __launch_bounds__(kThreads) void relu2_clamped_kernel(
    const uint16_t* x, uint16_t* y, long rows, long n, long xld,
    long yld, float limit, float inv, int round, const int32_t* live) {
    if (CH::on) halo_chain_wait();
    if (live) rows = min(rows, (long)max(*live, 0));   /* rows past the live count: unwritten */
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        if constexpr (V == 8) {
            const uint4 in = *(const uint4*)(x + r * xld + c);
            const uint32_t w[4] = { in.x, in.y, in.z, in.w };
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = relu2c(bf((uint16_t)w[q]), limit, inv, round);
                const float hi = relu2c(bf((uint16_t)(w[q] >> 16)), limit, inv, round);
                o[q] = (uint32_t)rne(lo) | ((uint32_t)rne(hi) << 16);
            }
            *(uint4*)(y + r * yld + c) = make_uint4(o[0], o[1], o[2], o[3]);
        } else {
            y[r * yld + c] = rne(relu2c(bf(x[r * xld + c]), limit, inv, round));
        }
    }
    if (CH::on) halo_chain_done();
}

/* A flat grid over `total` work items: enough blocks to fill the card several times over, the
 * grid-stride loop covering the rest. libr4d's bound (8192 blocks), not re-measured on gfx1151's
 * 40 CUs; the kernel is the same at any grid. */
unsigned grid_for(long total) {
    const long blocks = (total + kThreads - 1) / kThreads;
    return (unsigned)(blocks < 1 ? 1 : blocks > 8192 ? 8192 : blocks);
}

bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

int done() { return hipGetLastError() == hipSuccess ? RAD_OK : HALO_NO(RAD_E_DEVICE); }

}  /* namespace */

/* relu2_clamped over [M, n] bf16 rows, each operand at its own row pitch. */
extern "C" int halo_rad_relu2_clamped(const RadArgs* a, RadStream stream) {
    const RadTensor* x = halo_opt(a, 0);
    const RadTensor* y = halo_opt(a, 1);
    if (!x || !y || !x->data || !y->data) return HALO_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return HALO_NO(RAD_E_DTYPE);
    const double limit = halo_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return HALO_NO(RAD_E_SHAPE);
    const int round = halo_geti_or(a, "round", 0) != 0;
    const long long n = halo_geti_or(a, "n", y->rank ? y->shape[y->rank - 1] : 0);
    if (n <= 0) return HALO_NO(RAD_E_SHAPE);
    long long rows = 0, xrows = 0;
    const long long yld = halo_rows_pitch(y, n, &rows);
    const long long xld = halo_rows_pitch(x, n, &xrows);
    if (yld < 0 || xld < 0) return HALO_NO(RAD_E_STRIDE);
    if (rows <= 0 || xrows < rows) return HALO_NO(RAD_E_SHAPE);
    /* `live`: an int32 row count on the device; rows at and past it are left unwritten (a routed
     * arm's rows past its experts' sorted rows, which nothing reads). */
    const RadTensor* lv = halo_opt(a, 2);
    if (lv && lv->dtype != RAD_I32) return HALO_NO(RAD_E_DTYPE);
    const int32_t* live = lv ? (const int32_t*)lv->data : nullptr;
    const bool v8 = n % 8 == 0 && xld % 8 == 0 && yld % 8 == 0 && al16(x->data) && al16(y->data);
    const long total = rows * (v8 ? n / 8 : n);
    /* The reciprocal only where it is exact: a power of two whose inverse is a normal float. */
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    /* The chained form at decode heights (a verify step's routed rows, ten a token, included). */
    const bool ch = halo_geti_or(a, "chain", 0) != 0 && rows <= kChainRows;
#define HALO_R2(V, CH)                                                                             \
    hipLaunchKernelGGL((relu2_clamped_kernel<V, CH>), dim3(grid_for(total)), dim3(kThreads), 0,  \
                       (hipStream_t)stream, (const uint16_t*)x->data, (uint16_t*)y->data,        \
                       (long)rows, (long)n, (long)xld, (long)yld, lf, inv, round, live)
    if (v8) { if (ch) HALO_R2(8, r4dchain); else HALO_R2(8, HaloUnchained); }
    else    { if (ch) HALO_R2(1, r4dchain); else HALO_R2(1, HaloUnchained); }
#undef HALO_R2
    return done();
}
