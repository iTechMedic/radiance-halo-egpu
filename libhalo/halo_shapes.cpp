/* halo_shapes.cpp -- libhalo RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h. */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "halo_plugin.h"
#include "rad_sample.h"

#define RAD_SHAPES_PFX    halo
#define RAD_SHAPES_UPFX   HALO
#define RAD_SHAPES_IS_R4D 0

#include "rad_gpu_shapes.h"

/* moe_gemm_mxfp4a8 with the activation scale per `a_group` of K, 128 or 32 (MXFP8 codes): the
 * shared description states the scale grid at 128 outside libr4d, so the grid is restated here
 * for the row libhalo serves at both. */
extern "C" int halo_shape_moe_mxfp4_ag(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t ag = rad_param_geti(p, n_p, "a_group", 128);
    if (ag != 128 && ag != 32) return RAD_E_UNSUPPORTED;
    const int rc = halo_shape_moe_mxfp4(p, n_p, operand, out);
    if (rc != RAD_OK || operand != 1 || ag == 128) return rc;
    const int64_t K = pi(p, n_p, "K");
    const int64_t nk = std::max(K, (int64_t)rad_param_geti(p, n_p, "K_odd", K));
    if (out->rank != 2 || nk / ag <= 0) return RAD_E_UNSUPPORTED;
    out->shape[1] = nk / ag;
    return RAD_OK;
}

/* quant_act_fp8 at group 32 (quant_act_fp8_g32): the shared description declines every group but
 * 128 outside libr4d. The same three operands, the scale per 32 columns. */
extern "C" int halo_shape_quant_act_fp8_g32(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const int64_t g = pi(p, n_p, "group", HALO_FP8_BLOCK);
    if (g != 32) return halo_shape_quant_act_fp8(p, n_p, operand, out);
    const uint32_t D = dt_act(p, n_p, "dtype");   /* the input's width; the output is E4M3 */
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M, (n + g - 1) / g),
    };
    RAD_SHAPE_PICK(l);
}

/* relu2_clamped_quant_fp8 (group 32): the input, the codes, the scale per 32 columns, the optional
 * bf16 plane and the optional one-element row count. libr4d's description. */
extern "C" int halo_shape_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 32);
    if (M <= 0 || n <= 0 || g <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                             opd((uint32_t)RAD_F32, M, (n + g - 1) / g), opd(D, M, n),
                             opd((uint32_t)RAD_I32, 1) };
    RAD_SHAPE_PICK(l);
}

/* plane_copy: src, ref and dst at [M, n] (dst may be one plane of a larger buffer at issue). */
extern "C" int halo_shape_plane_copy(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(dt, M, n), opd(dt, M, n), opd(dt, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_dflash_conv_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                    RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    const int64_t grp  = pi(p, n_p, "group", 128);
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0 || grp <= 0 || (H % grp) != 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd((uint32_t)RAD_I8, T, H),
        opd((uint32_t)RAD_F32, T, H / grp),
    };
    RAD_SHAPE_PICK(list);
}

extern "C" int halo_shape_dflash_conv_add_rmsnorm(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd(D, T, H),
        opd((uint32_t)RAD_F32, H),
        opd(D, T, H),
    };
    RAD_SHAPE_PICK(list);
}
