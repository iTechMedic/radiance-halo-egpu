// Per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation, the input to the fp8a8
// GEMMs. The checkpoint's activation_scheme is "dynamic" (no stored activation scale), and a GEMM
// cannot compute one without a reduction across every M block.
//
// Output is plain row-major, unlike halo_quant_act_i8 (which writes gemm_w4a8_nt_m64's register
// fragment order): the fp8a8 GEMMs stage both operands through the same `stage8` copy and fragment
// read, and row-major lets the activation be the B operand of the narrow instantiation.
//
// The group is fixed at 128, the checkpoint's weight-scale block width (unlike
// HALO_GEMM_W4A8_GROUP); another group would make the GEMM's fold read the wrong scale. No LDS: the
// input is already row-major per token.
//
// Not obvious:
//   - The scale is `amax / 448` (E4M3's largest finite value), a dequant multiplier like the
//     checkpoint's `weight_scale_inv`, so the GEMM's fold only multiplies.
//   - A zero block gets scale 1 and quantises to zeros.
//   - The clamp is required: `amax * (1/scale)` can land an ulp above 448, and v_cvt_pk_fp8_f32
//     returns NaN for out-of-range input instead of saturating, so every block's maximum would
//     become NaN.
//
// Returns a negative code rather than throwing, for the reason given in halo_gemm_fp8a8.hip.

#include "halo.h"
#include "halo_emit.h"
#include "halo_fp8_args.h"
#include "halo_fp8_wmma.h"
#include "halo_fwht.h"
#include "halo_chain.h"

#include <cmath>

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves = kThreads / kWave;
constexpr uint32_t kGroup = 128;

// One block per (row, group chunk); a wave owns one 128-column group, a lane four consecutive
// columns (one dword store, 128 contiguous bytes per wave, two software fp8 packs). Groups are
// independent -- scale and codes both come from the group itself -- so the launcher splits a row
// over several blocks when M alone would leave the card idle: at decode heights one block per row
// is one workgroup walking every group serially (21 us at M=1, K=25600 before the split).
//
// ROT applies halo_fwht_wave<128> in registers between the load and the absmax; the mapping (four
// values per lane) is the one it expects, so no LDS or barrier is needed, and the absmax sees the
// rotated values. The sqrt(128) factor of the unnormalised transform is not removed here:
// <Hw, Ha> = 128 <w, a>, and halo_layout.cpp folds that into the stored weight scale at convert.
//
// I8 is the same quantiser at int8 codes (quant_act_i8g, had_quant_act_i8g): scale amax/127,
// round-to-nearest-even into -127..127, same row-major layout and per-(row, 128) scales.
//
// CHAIN brackets the body with the chained launch's wait and add (halo_chain.h); no block returns
// early. quant_act_fp8_kernel and halo_r4dchain_quant_act_fp8 below are the plain and chained forms.
//
// SUB is the 128-column blocks one scale covers: 1, or 2 for IQ8R's 256-wide group (int8 only,
// had_quant_act_iq8r), where a wave owns both blocks of a group, rotates each on its own (the
// rotation stays 128 wide) and takes the amax over the pair. `nkb` counts scale groups. libr4d's
// form, by the rename transform, inside this file's group-chunk grid.
//
// UE8M0 (`ue8m0` 1, E4M3 only) rounds the scale up to a power of two, an E8M0 exponent: MXFP8
// activations, whose scale a GEMM folds as an exponent. libr4d's ue8m0_ceil, bit for bit.
__device__ __forceinline__ float ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f; /* FLT_MIN -> normal exponent >= 1 */
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u; /* max finite E8M0 exponent 254 (2^127) */
    return __uint_as_float(e);
}

/* The `live` row count (quant_act_fp8's optional fourth operand): an int32 a launch in front
 * wrote. Read by an atomic, a vector load, as libr4d's; halo_chain_wait empties the scalar cache
 * too (halo_chain_acquire), so either path would see it here. */
__device__ __forceinline__ int32_t live_rows(const int32_t* live) {
    return __hip_atomic_load(live, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <bool ROT, bool I8 = false, bool CHAIN = false, uint32_t SUB = 1, bool UE8M0 = false>
__device__ __forceinline__ void quant_act_fp8_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld,
    const int32_t* __restrict__ live) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    static_assert(!UE8M0 || (!I8 && !ROT), "a power-of-two scale is the plain E4M3 quantiser's");
    if (CHAIN) halo_chain_wait();
    const uint32_t row = blockIdx.x;
    /* A row at or past the live count is left unwritten (a routed arm's rows past its experts'
     * sorted rows, which nothing reads). */
    if (live && (int32_t)row >= live_rows(live)) nkb = 0;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const size_t xrow = (size_t)row * x_ld;
    const size_t qrow = (size_t)row * q_ld;

#ifdef HALO_QUANT_SINGLE_PASS
    /* libr3d: one pass, the launcher gives grid.y the whole row; a DPP exchange in a loop body miscompiles on gfx1102 (r3dh_gated_quant.hip). */
    if (const uint32_t kb = blockIdx.y * kWaves + wave; kb < nkb) {
#else
    for (uint32_t kb = blockIdx.y * kWaves + wave; kb < nkb; kb += gridDim.y * kWaves) {
#endif
        float v[SUB][4];
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = c0 + (uint32_t)j;
                v[h][j] = c < K ? __uint_as_float((uint32_t)x[xrow + c] << 16) : 0.0f;
            }
            // The rotated launcher requires K % 128 == 0: a partial block would rotate real values
            // with padding zeros, and the weight has no matching block.
            if constexpr (ROT) halo_fwht_wave<(int)kGroup>(v[h], (int)lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[h][j]));
        }
        m = halo_wave_max(m);
        constexpr float kTop = I8 ? 127.0f : 448.0f;
        const float sc = m > 0.0f
            ? (UE8M0 ? ue8m0_ceil(m * (1.0f / kTop)) : m * (1.0f / kTop))
            : 1.0f;
        if (lane == 0) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
            int pk = 0;
            if constexpr (I8) {
                uint32_t b = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = (int)rintf(fminf(fmaxf(v[h][j] * inv, -127.0f), 127.0f));
                    b |= ((uint32_t)c & 0xFFu) << (8 * j);
                }
                pk = (int)b;
            } else {
                pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(v[h][0] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf(v[h][1] * inv, -448.0f), 448.0f), pk,
                                              false);
                pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(v[h][2] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf(v[h][3] * inv, -448.0f), 448.0f), pk,
                                              true);
            }
            // A ragged last group is written zero-padded; the GEMM's bounds guard keeps the
            // padding out of the accumulators. The caller must own K rounded up to 4 bytes of `q`.
            if (c0 < K) *(uint32_t*)(q + qrow + c0) = (uint32_t)pk;
        }
    }
    if (CHAIN) halo_chain_done();
}

// The per-32 E4M3 quantiser (`group` 32: MXFP8 activations, NemoChonk's routed experts and
// ERNIE-5.5's), from libr4d's quant_act_fp8_g32_body: a wave owns four consecutive 32-column
// groups, eight lanes a group and four columns a lane, so every lane of an active wave takes part
// in the 8-lane amax exchange (halo_xor_max<8>, the row_xmask DPP steps 4, 2, 1 -- the lanes
// libr4d's three shuffles pair, and a max does not depend on the order). `nkb` counts 32-column
// groups; the grid is this file's (row, chunk of waves), a wave unit being four groups.
template <bool UE8M0, bool CHAIN>
__device__ __forceinline__ void quant_act_fp8_g32_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld,
    const int32_t* __restrict__ live) {
    if (CHAIN) halo_chain_wait();
    const uint32_t row = blockIdx.x;
    if (live && (int32_t)row >= live_rows(live)) nkb = 0;   /* past the live count: unwritten */
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t sub = lane >> 3, slane = lane & 7u;
    const size_t xrow = (size_t)row * x_ld;
    const size_t qrow = (size_t)row * q_ld;

#ifdef HALO_QUANT_SINGLE_PASS
    /* libr3d: one pass, as quant_act_fp8_body. */
    if (const uint32_t wbase = (blockIdx.y * kWaves + wave) * 4u; wbase < nkb) {
#else
    for (uint32_t wbase = (blockIdx.y * kWaves + wave) * 4u; wbase < nkb;
         wbase += gridDim.y * kWaves * 4u) {
#endif
        const uint32_t kb = wbase + sub;
        const uint32_t c0 = kb * 32u + slane * 4u;
        float v[4], m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t c = c0 + (uint32_t)j;
            v[j] = c < K ? __uint_as_float((uint32_t)x[xrow + c] << 16) : 0.0f;
            m = fmaxf(m, fabsf(v[j]));
        }
        m = halo_xor_max<8>(m);
        const float sc = m > 0.0f
            ? (UE8M0 ? ue8m0_ceil(m * (1.0f / 448.0f)) : m * (1.0f / 448.0f))
            : 1.0f;
        if (slane == 0 && kb < nkb) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
        int pk = 0;
        pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                      fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
        pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                      fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
        if (c0 < K) *(uint32_t*)(q + qrow + c0) = (uint32_t)pk;
    }
    if (CHAIN) halo_chain_done();
}

#define HALO_QAF_PARAMS const uint16_t* __restrict__ x, uint8_t* __restrict__ q,                  \
    float* __restrict__ s, uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld, \
    const int32_t* __restrict__ live
template <bool ROT, bool I8 = false, uint32_t SUB = 1, bool UE8M0 = false>
__global__ __launch_bounds__(kThreads) void quant_act_fp8_kernel(HALO_QAF_PARAMS) {
    quant_act_fp8_body<ROT, I8, false, SUB, UE8M0>(x, q, s, K, nkb, x_ld, q_ld, s_ld, live);
}
template <bool ROT, bool I8 = false, uint32_t SUB = 1, bool UE8M0 = false>
__global__ __launch_bounds__(kThreads) void halo_r4dchain_quant_act_fp8(HALO_QAF_PARAMS) {
    quant_act_fp8_body<ROT, I8, true, SUB, UE8M0>(x, q, s, K, nkb, x_ld, q_ld, s_ld, live);
}
template <bool UE8M0>
__global__ __launch_bounds__(kThreads) void quant_act_fp8_g32_kernel(HALO_QAF_PARAMS) {
    quant_act_fp8_g32_body<UE8M0, false>(x, q, s, K, nkb, x_ld, q_ld, s_ld, live);
}
template <bool UE8M0>
__global__ __launch_bounds__(kThreads) void halo_r4dchain_quant_act_fp8_g32(HALO_QAF_PARAMS) {
    quant_act_fp8_g32_body<UE8M0, true>(x, q, s, K, nkb, x_ld, q_ld, s_ld, live);
}
#undef HALO_QAF_PARAMS

}  // namespace

extern "C" int halo_quant_act_fp8_group(void) { return (int)kGroup; }

//   a  [M][K]                bf16, `x_ld` elements a row (0 = K)
//   q  [M][K]                E4M3, `q_ld` bytes a row (0 = K), rounded up to 4
//   s  [M][ceil(K/grp)]      f32,  `s_ld` elements a row (0 = ceil(K/grp))
//
// `rot` runs the 128-wide Hadamard first and additionally requires K % 128 == 0 (see the kernel).
// `wide` (int8 only): one scale per 256 columns (IQ8R), K a multiple of 256, `s` [M][K/256].
// `g32` (E4M3 only): group 32 (MXFP8); `ue8m0`: the scale rounded up to a power of two (E4M3,
// unrotated, either group). `live`: the device's row count, or null.
static int quant_act_fp8_launch(long a, long q, long s, int M, int K,
                                int x_ld, int q_ld, int s_ld, RadStream stream, bool rot,
                                bool i8 = false, bool chain = false, bool wide = false,
                                bool g32 = false, bool ue8m0 = false,
                                const int32_t* live = nullptr) {
    int emit_rc = RAD_OK;
    if (!a || !q || !s) return -1;
    if (M <= 0 || K <= 0) return -2;
    if (K % 4) return -3;              // a lane owns four columns; see the kernel
    if (rot && (K % (int)kGroup)) return -5;
    if (wide && (!i8 || K % (2 * (int)kGroup))) return -5;
    if (g32 && (rot || i8 || wide)) return -5;
    if (ue8m0 && (rot || i8 || wide)) return -5;
    if (!x_ld) x_ld = K;
    if (!q_ld) q_ld = K;
    const int grp = g32 ? 32 : (wide ? 2 * (int)kGroup : (int)kGroup);
    const int nkb = (K + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;
    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = chain && M <= 64;
    /* Split each row into enough group chunks to put ~two resident rounds of workgroups on the
     * card (40 CUs hold 160 of these 8-wave blocks); at large M the rows already do that and the
     * split stays 1, the libr4d grid. */
    /* A wave's unit of work: one scale group, or four 32-column groups (quant_act_fp8_g32_body). */
    const int units = g32 ? (nkb + 3) / 4 : nkb;
    const int max_chunks = (units + (int)kWaves - 1) / (int)kWaves;
    int chunks = (320 + M - 1) / M;
    if (chunks > max_chunks) chunks = max_chunks;
    if (chunks < 1) chunks = 1;
#ifdef HALO_QUANT_SINGLE_PASS
    chunks = max_chunks < 1 ? 1 : max_chunks;   /* libr3d: every group of a row has its own wave, so the kernel needs no loop */
#endif
    const dim3 grid((uint32_t)M, (uint32_t)chunks);
#define HALO_QA(ROT_, I8_, SUB_, UE_)                                                          \
    (ch ? HALO_EMIT(stream, (halo_r4dchain_quant_act_fp8<ROT_, I8_, SUB_, UE_>), grid,         \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)K, \
                   (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld, live)         \
        : HALO_EMIT(stream, (quant_act_fp8_kernel<ROT_, I8_, SUB_, UE_>), grid,                 \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)K, \
                   (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld, live))
#define HALO_QA32(UE_)                                                                         \
    (ch ? HALO_EMIT(stream, (halo_r4dchain_quant_act_fp8_g32<UE_>), grid,                      \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)K, \
                   (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld, live)         \
        : HALO_EMIT(stream, (quant_act_fp8_g32_kernel<UE_>), grid,                              \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)K, \
                   (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld, live))
    if (g32)     emit_rc = ue8m0 ? HALO_QA32(true) : HALO_QA32(false);
    else if (wide) emit_rc = rot ? HALO_QA(true, true, 2u, false) : HALO_QA(false, true, 2u, false);
    else if (i8) emit_rc = rot ? HALO_QA(true, true, 1u, false) : HALO_QA(false, true, 1u, false);
    else if (rot) emit_rc = HALO_QA(true, false, 1u, false);
    else         emit_rc = ue8m0 ? HALO_QA(false, false, 1u, true) : HALO_QA(false, false, 1u, false);
#undef HALO_QA32
#undef HALO_QA
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

extern "C" int halo_quant_act_fp8(long a, long q, long s, int M, int K,
                                 int x_ld, int q_ld, int s_ld, long stream) {
    return quant_act_fp8_launch(a, q, s, M, K, x_ld, q_ld, s_ld,
                                (RadStream)(uintptr_t)stream, false);
}

extern "C" int halo_had_quant_act_fp8(long a, long q, long s, int M, int K,
                                     int x_ld, int q_ld, int s_ld, long stream) {
    return quant_act_fp8_launch(a, q, s, M, K, x_ld, q_ld, s_ld,
                                (RadStream)(uintptr_t)stream, true);
}

// ============================================================== the plugin ABI entry points
//
// The shared operand reader is halo_fp8_args.h; see libhalo/halo_args.h.
/* ================================================================== the fp8 activation quantiser */

static int rad_quant_act_fp8(const RadArgs* a, RadStream stream, bool rot, bool i8 = false) {
    const RadTensor* x  = halo_opt(a, QF_X);
    const RadTensor* q  = halo_opt(a, QF_Q);
    const RadTensor* sc = halo_opt(a, QF_S);
    if (!x || !q || !sc) return HALO_NO(RAD_E_INVAL);
    /* Rows are dim 0 and everything after is the row, as halo_row_pitch reads it. A GDN block's
     * out-projection input is [tokens, heads, width] (the scan kernels require that rank) and its
     * K is heads*width; one row per head would put scales on a grid the GEMM does not read.
     * `q` and `sc` are written for the GEMM and stay rank 2. */
    if (x->rank < 2 || q->rank != 2 || sc->rank != 2) return HALO_NO(RAD_E_SHAPE);
    const long long M = x->shape[0], K = halo_numel(x) / (x->shape[0] > 0 ? x->shape[0] : 1);
    /* The group is fixed by the weight's scale grid: 128, 32 for the plain E4M3 quantiser (MXFP8
     * activations), or 256 for the int8 quantisers (IQ8R). Any other declared group is refused. */
    const long long g0 = halo_quant_act_fp8_group();
    const long long grp = halo_geti_or(a, "group", g0);
    const bool wide = i8 && grp == HALO_I8_GROUP_WIDE;
    const bool g32 = !rot && !i8 && grp == 32;
    if (grp != g0 && !wide && !g32) return HALO_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    if (q->shape[0] != M || q->shape[1] != K) return HALO_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nkb) return HALO_NO(RAD_E_SHAPE);
    const long long xp = halo_row_pitch(x), qp = halo_row_pitch(q), sp = halo_row_pitch(sc);
    if (xp < 0 || qp < 0 || sp < 0) return HALO_NO(RAD_E_STRIDE);
    /* `ue8m0` (power-of-two scales, MXFP8 activations): the E4M3 forms', as libr4d's; the rotated
     * form has none and the launcher refuses it. */
    const bool ue8m0 = !i8 && halo_geti_or(a, "ue8m0", 0) != 0;
    /* `live` (quant_act_fp8 only, the one schema with a fourth operand): an int32 row count on
     * the device; rows at and past it are left unwritten (a routed arm's rows past its experts'
     * sorted rows, which nothing reads). */
    const RadTensor* lv = !rot && !i8 ? halo_opt(a, QF_S + 1) : nullptr;
    if (lv && lv->dtype != RAD_I32) return HALO_NO(RAD_E_DTYPE);
    const int e = quant_act_fp8_launch(halo_addr(x), halo_addr(q), halo_addr(sc), (int)M, (int)K,
                                       (int)xp, (int)qp, (int)sp, stream, rot, i8,
                                       halo_geti_or(a, "chain", 0) != 0, wide, g32, ue8m0,
                                       lv ? (const int32_t*)lv->data : nullptr);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int halo_rad_quant_act_fp8(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, false);
}

/* The rotated form is a separate op, not a parameter: it writes different numbers, so a swapped
 * graph would still run as a different model. The op name pairs with the weight's layout tag in
 * arch/common/rad_block_moe_fp8.h. It pairs only with the `w4a8h` expert plane; any consumer not
 * rotated at convert reads it as noise. */
extern "C" int halo_rad_had_quant_act_fp8(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, true);
}

/* The int8 pair, for the int8 trunk GEMMs (gemm_i8a8_*). Separate ops for the same reason as the
 * rotated form: different numbers in a buffer of the same shape. */
extern "C" int halo_rad_quant_act_i8g(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, false, true);
}

extern "C" int halo_rad_had_quant_act_i8g(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, true, true);
}

// ============================================================== quant_cols_fp8
// E4M3 codes with one scale per column over every row: an attention's V for its fp8 P.V. The
// formula is quant_act_fp8's (scale amax / 448, 1 for an all-zero column, codes of x / scale
// clamped to +-448) with the group running down a column. A column's scale needs every row, so
// two passes over the rows, split into kColChunks chunks:
//   1. column amax partials, a workgroup a block of columns and a chunk of rows, the bf16
//      magnitudes compared as integers (their order is the values');
//   2. a workgroup the same block and chunk: the scales from the chunks' partials, then the codes,
//      the chunk's rows walked from its end, which the first pass read last and the last-level
//      cache still holds.
// A thread owns eight columns: one 16-byte load and one 8-byte store a row.
namespace {

constexpr int kColChunks  = 32;
constexpr int kColThreads = 128;

typedef unsigned short halo_u16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ halo_u16x2 col_mag(uint32_t w) {
    return __builtin_bit_cast(halo_u16x2, w & 0x7fff7fffu);
}

__global__ __launch_bounds__(kColThreads) void quant_cols_amax_kernel(
    const uint16_t* __restrict__ x, int M, int n, int x_ld, float* __restrict__ part) {
    const int c8 = blockIdx.x * kColThreads + threadIdx.x;
    if (c8 * 8 >= n) return;
    const int r0 = (int)((long)M * blockIdx.y / kColChunks);
    const int r1 = (int)((long)M * (blockIdx.y + 1) / kColChunks);
    const uint16_t* p = x + (long)c8 * 8;
    halo_u16x2 m[4] = { { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 } };
    int r = r0;
    for (; r + 8 <= r1; r += 8) {
        uint4 u[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = *(const uint4*)(p + (long)(r + k) * x_ld);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            m[0] = __builtin_elementwise_max(m[0], col_mag(u[k].x));
            m[1] = __builtin_elementwise_max(m[1], col_mag(u[k].y));
            m[2] = __builtin_elementwise_max(m[2], col_mag(u[k].z));
            m[3] = __builtin_elementwise_max(m[3], col_mag(u[k].w));
        }
    }
    for (; r < r1; ++r) {
        const uint4 u = *(const uint4*)(p + (long)r * x_ld);
        m[0] = __builtin_elementwise_max(m[0], col_mag(u.x));
        m[1] = __builtin_elementwise_max(m[1], col_mag(u.y));
        m[2] = __builtin_elementwise_max(m[2], col_mag(u.z));
        m[3] = __builtin_elementwise_max(m[3], col_mag(u.w));
    }
    float* d = part + (long)blockIdx.y * n + c8 * 8;
    *(float4*)d = make_float4(bf16_to_f32(m[0].x), bf16_to_f32(m[0].y), bf16_to_f32(m[1].x),
                              bf16_to_f32(m[1].y));
    *(float4*)(d + 4) = make_float4(bf16_to_f32(m[2].x), bf16_to_f32(m[2].y),
                                    bf16_to_f32(m[3].x), bf16_to_f32(m[3].y));
}

template <bool HI>
__device__ __forceinline__ int col_code2(float a, float b, float ia, float ib, int old) {
    return halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(a * ia, -448.0f), 448.0f),
                                           fminf(fmaxf(b * ib, -448.0f), 448.0f), old, HI);
}

__global__ __launch_bounds__(kColThreads) void quant_cols_code_kernel(
    const uint16_t* __restrict__ x, int M, int n, int x_ld, const float* __restrict__ part,
    uint8_t* __restrict__ y, int y_ld, float* __restrict__ scale) {
    const int c8 = blockIdx.x * kColThreads + threadIdx.x;
    if (c8 * 8 >= n) return;
    float am[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int ch = 0; ch < kColChunks; ++ch) {
        const float4 a = *(const float4*)(part + (long)ch * n + c8 * 8);
        const float4 b = *(const float4*)(part + (long)ch * n + c8 * 8 + 4);
        am[0] = fmaxf(am[0], a.x); am[1] = fmaxf(am[1], a.y);
        am[2] = fmaxf(am[2], a.z); am[3] = fmaxf(am[3], a.w);
        am[4] = fmaxf(am[4], b.x); am[5] = fmaxf(am[5], b.y);
        am[6] = fmaxf(am[6], b.z); am[7] = fmaxf(am[7], b.w);
    }
    float sc[8], inv[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        sc[e] = am[e] > 0.0f ? am[e] * (1.0f / 448.0f) : 1.0f;
        inv[e] = 1.0f / sc[e];
    }
    if (blockIdx.y == 0) {
        *(float4*)(scale + c8 * 8) = make_float4(sc[0], sc[1], sc[2], sc[3]);
        *(float4*)(scale + c8 * 8 + 4) = make_float4(sc[4], sc[5], sc[6], sc[7]);
    }
    const int r0 = (int)((long)M * blockIdx.y / kColChunks);
    const int r1 = (int)((long)M * (blockIdx.y + 1) / kColChunks);
    const uint16_t* p = x + (long)c8 * 8;
    uint8_t* q = y + (long)c8 * 8;
    auto code = [&](uint4 u) {
        int lo = col_code2<false>(bf16w_lo(u.x), bf16w_hi(u.x), inv[0], inv[1], 0);
        lo = col_code2<true>(bf16w_lo(u.y), bf16w_hi(u.y), inv[2], inv[3], lo);
        int hi = col_code2<false>(bf16w_lo(u.z), bf16w_hi(u.z), inv[4], inv[5], 0);
        hi = col_code2<true>(bf16w_lo(u.w), bf16w_hi(u.w), inv[6], inv[7], hi);
        return make_uint2((uint32_t)lo, (uint32_t)hi);
    };
    int r = r1;
    for (; r - 8 >= r0; r -= 8) {
        uint4 u[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = *(const uint4*)(p + (long)(r - 1 - k) * x_ld);
        #pragma unroll
        for (int k = 0; k < 8; ++k) *(uint2*)(q + (long)(r - 1 - k) * y_ld) = code(u[k]);
    }
    for (; r > r0; --r)
        *(uint2*)(q + (long)(r - 1) * y_ld) = code(*(const uint4*)(p + (long)(r - 1) * x_ld));
}

}  // namespace

/* The partial maxima of every chunk, kColChunks rows of n floats. */
extern "C" int64_t halo_rad_quant_cols_fp8_scratch(const RadArgs* a) {
    const long long n = halo_geti_or(a, "n", 0);
    if (n <= 0) return HALO_NO(RAD_E_SHAPE);
    return (int64_t)kColChunks * n * (int64_t)sizeof(float);
}

extern "C" int halo_rad_quant_cols_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor *x = halo_opt(a, 0), *y = halo_opt(a, 1), *sc = halo_opt(a, 2);
    if (!x || !y || !sc) return HALO_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32)
        return HALO_NO(RAD_E_DTYPE);
    const long long n = halo_geti_or(a, "n", 0);
    if (n <= 0 || n % 8) return HALO_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long xl = halo_rows_pitch(x, n, &M), yl = halo_rows_pitch(y, n, &my);
    if (xl < 0 || yl < 0 || (xl & 7) || (yl & 7) || ((uintptr_t)x->data & 15) ||
        ((uintptr_t)y->data & 7) || !halo_contig(sc) || ((uintptr_t)sc->data & 15))
        return HALO_NO(RAD_E_STRIDE);
    if (my < M || halo_numel(sc) < n || M > 0x7fffffffLL || n > 0x7fffffffLL)
        return HALO_NO(RAD_E_SHAPE);
    if (!a->scratch || ((uintptr_t)a->scratch & 15) ||
        a->scratch_bytes < (int64_t)kColChunks * n * (int64_t)sizeof(float))
        return HALO_NO(RAD_E_SCRATCH);
    const dim3 grid((unsigned)((n / 8 + kColThreads - 1) / kColThreads), (unsigned)kColChunks);
    hipLaunchKernelGGL(quant_cols_amax_kernel, grid, dim3(kColThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)x->data, (int)M, (int)n, (int)xl, (float*)a->scratch);
    hipLaunchKernelGGL(quant_cols_code_kernel, grid, dim3(kColThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)x->data, (int)M, (int)n, (int)xl,
                       (const float*)a->scratch, (uint8_t*)y->data, (int)yl, (float*)sc->data);
    return hipGetLastError() == hipSuccess ? RAD_OK : HALO_NO(RAD_E_DEVICE);
}

// ============================================================== relu2_clamped_quant_fp8 (group 32)
// Local (aux device): NemoChonk's routed experts' clamp and their MXFP8 quantiser on one pass,
// libr4d's relu2_clamped_quant_fp8_g32 for gfx1151: y = bf16(max(limit tanh(x / limit), 0)^2)
// (halo_relu2_clamped.hip's relu2c, to the statement), then quant_act_fp8_g32_body's quantiser over
// y, so the codes and scales are the two ops' to the bit and the bf16 plane between them is
// neither written nor read back (`out_bf16`, when bound, still receives it).
//
// V columns a lane: 8 where every pitch and base allows a 16-byte load (four lanes a group, eight
// groups a wave), else 4 (eight lanes a group, four groups a wave). The lanes of a group sit side
// by side, so the group's amax is halo_xor_max over them. The grid is flat over (row, group) with
// a grid-stride loop, as relu2_clamped's: a prefill's routed rows pass gridDim's 65535.
// `active_rows`, when bound, caps the rows at the device's count (rows past it stay unwritten).
namespace {

__device__ __forceinline__ float rcq_bf(uint32_t h16) { return __uint_as_float(h16 << 16); }

/* halo_relu2_clamped.hip's relu2c with its bf16 rounding of the result: the value the quantiser
 * reads, and the high half of the word `out_bf16` stores. */
__device__ __forceinline__ uint32_t rcq_relu2c(float v, float limit, float inv, int round) {
    float t = limit * tanhf(inv != 0.0f ? v * inv : v / limit);
    if (round) t = bf16w_hi(bf16_hi_rne_nan(t));   /* the high half alone is the bf16 */
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;   /* max(t, 0), NaN propagating (libref's) */
    return bf16_hi_rne_nan(t * t);
}

template <int V, bool UE8M0>
__global__ __launch_bounds__(kThreads) void relu2_clamped_quant_fp8_g32_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint16_t* __restrict__ y, const int32_t* __restrict__ active_rows, uint32_t rows, uint32_t ng,
    uint32_t xld, uint32_t qld, uint32_t sld, uint32_t yld, float limit, float inv, int round) {
    static_assert(V == 8 || V == 4, "eight or four columns a lane");
    constexpr uint32_t kLpg = 32u / (uint32_t)V;          /* lanes a group */
    constexpr uint32_t kGpw = kWave / kLpg;               /* groups a wave */
    constexpr uint32_t kGpb = kWaves * kGpw;              /* groups a block */
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t sub = lane / kLpg, slane = lane % kLpg;
    if (active_rows) {
        const int32_t ar = live_rows(active_rows);
        rows = ar <= 0 ? 0u : min(rows, (uint32_t)ar);
    }
    const uint32_t total = rows * ng;
    for (uint32_t g0 = blockIdx.x * kGpb + wave * kGpw + sub; g0 < total;
         g0 += gridDim.x * kGpb) {
        const uint32_t r = g0 / ng, kb = g0 - r * ng;
        const uint32_t c0 = kb * 32u + slane * (uint32_t)V;
        const uint16_t* xr = x + (size_t)r * xld + c0;
        uint32_t h[V];
        if constexpr (V == 8) {
            const uint4 in = *(const uint4*)xr;
            const uint32_t w[4] = { in.x, in.y, in.z, in.w };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                h[2 * p]     = rcq_relu2c(bf16w_lo(w[p]), limit, inv, round);
                h[2 * p + 1] = rcq_relu2c(bf16w_hi(w[p]), limit, inv, round);
            }
        } else {
#pragma unroll
            for (int j = 0; j < V; ++j) h[j] = rcq_relu2c(rcq_bf(xr[j]), limit, inv, round);
        }
        if (y) {
            uint16_t* yr = y + (size_t)r * yld + c0;
#pragma unroll
            for (int j = 0; j < V; ++j) yr[j] = (uint16_t)(h[j] >> 16);
        }
        float v[V], m = 0.0f;
#pragma unroll
        for (int j = 0; j < V; ++j) {
            v[j] = bf16w_hi(h[j]);
            m = fmaxf(m, fabsf(v[j]));
        }
        m = halo_xor_max<(int)kLpg>(m);
        const float sc = m > 0.0f
            ? (UE8M0 ? ue8m0_ceil(m * (1.0f / 448.0f)) : m * (1.0f / 448.0f))
            : 1.0f;
        if (slane == 0) s[(size_t)r * sld + kb] = sc;
        const float isc = 1.0f / sc;
        uint8_t* qr = q + (size_t)r * qld + c0;
#pragma unroll
        for (int j = 0; j < V; j += 4) {
            int pk = 0;
            pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(v[j] * isc, -448.0f), 448.0f),
                                          fminf(fmaxf(v[j + 1] * isc, -448.0f), 448.0f), pk, false);
            pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(v[j + 2] * isc, -448.0f), 448.0f),
                                          fminf(fmaxf(v[j + 3] * isc, -448.0f), 448.0f), pk, true);
            *(uint32_t*)(qr + j) = (uint32_t)pk;
        }
    }
}

}  // namespace

/* relu2_clamped_quant_fp8 over [M, n] bf16 rows: E4M3 codes [M, n], f32 scales [M, n / 32], the
 * optional bf16 plane [M, n] and the optional 1-element i32 `active_rows`. */
extern "C" int halo_rad_relu2_clamped_quant_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor* x = halo_opt(a, 0);
    const RadTensor* q = halo_opt(a, 1);
    const RadTensor* s = halo_opt(a, 2);
    const RadTensor* y = halo_opt(a, 3);
    const RadTensor* ar = halo_opt(a, 4);
    if (!x || !q || !s || !x->data || !q->data || !s->data) return HALO_NO(RAD_E_INVAL);
    if (y && !y->data) y = nullptr;
    if (ar && !ar->data) ar = nullptr;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || s->dtype != RAD_F32 ||
        (y && y->dtype != RAD_BF16) || (ar && ar->dtype != RAD_I32))
        return HALO_NO(RAD_E_DTYPE);
    if (ar && halo_numel(ar) < 1) return HALO_NO(RAD_E_SHAPE);
    const double limit = halo_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return HALO_NO(RAD_E_SHAPE);
    const int round = halo_geti_or(a, "round", 0) != 0;
    const bool ue8m0 = halo_geti_or(a, "ue8m0", 0) != 0;
    const long long n = halo_geti_or(a, "n", q->rank ? q->shape[q->rank - 1] : 0);
    if (halo_geti_or(a, "group", 32) != 32 || n <= 0 || (n & 31)) return HALO_NO(RAD_E_SHAPE);
    const long long ng = n / 32;
    long long rows = 0, qrows = 0, srows = 0, yrows = 0;
    const long long xld = halo_rows_pitch(x, n, &rows);
    const long long qld = halo_rows_pitch(q, n, &qrows);
    const long long sld = halo_rows_pitch(s, ng, &srows);
    const long long yld = y ? halo_rows_pitch(y, n, &yrows) : 0;
    if (xld < 0 || qld < 0 || sld < 0 || yld < 0) return HALO_NO(RAD_E_STRIDE);
    if (rows <= 0 || qrows < rows || srows < rows || (y && yrows < rows))
        return HALO_NO(RAD_E_SHAPE);
    /* A lane stores its codes a dword at a time. */
    if ((qld & 3) || ((uintptr_t)q->data & 3u)) return HALO_NO(RAD_E_STRIDE);
    /* The kernel's indices are 32-bit: rows x groups, and the widest pitch times the rows. */
    const long long wide = xld > qld ? (xld > yld ? xld : yld) : (qld > yld ? qld : yld);
    if (rows * ng > 0x7fffffffLL || wide > 0x7fffffffLL || sld > 0x7fffffffLL)
        return HALO_NO(RAD_E_SHAPE);
    const bool v8 = (xld & 7) == 0 && ((uintptr_t)x->data & 15u) == 0;
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    const long long gpb = (long long)kWaves * (v8 ? 8 : 4);
    const long long blks = (rows * ng + gpb - 1) / gpb;
    const dim3 grid((uint32_t)(blks < 1 ? 1 : blks > 8192 ? 8192 : blks));
#define HALO_RCQ(V_, UE_)                                                                        \
    HALO_EMIT(stream, (relu2_clamped_quant_fp8_g32_kernel<V_, UE_>), grid, dim3(kThreads), 0,    \
              (const uint16_t*)x->data, (uint8_t*)q->data, (float*)s->data,                      \
              y ? (uint16_t*)y->data : nullptr, ar ? (const int32_t*)ar->data : nullptr,         \
              (uint32_t)rows, (uint32_t)ng, (uint32_t)xld, (uint32_t)qld, (uint32_t)sld,         \
              (uint32_t)yld, lf, inv, round)
    const int rc = v8 ? (ue8m0 ? HALO_RCQ(8, true) : HALO_RCQ(8, false))
                      : (ue8m0 ? HALO_RCQ(4, true) : HALO_RCQ(4, false));
#undef HALO_RCQ
    if (rc != RAD_OK) return HALO_NO(RAD_E_DEVICE);
    return hipGetLastError() == hipSuccess ? RAD_OK : HALO_NO(RAD_E_DEVICE);
}
