/*
 * sr_ulp_core.h — Dependency-free C99 / C++ header-only kernel core for
 * Zero-State In-Place Stochastic-Rounded Ordered-ULP (SR-ULP) AP training on
 * microcontrollers (ESP32, STM32, ARM Cortex-M) and embedded C/C++ targets.
 *
 * Allocates 0 bytes of optimizer state, 0 bytes of gradient matrix (O x I),
 * and 0 bytes of feedback matrix (stateless PCG32 random sign projection).
 */

#ifndef GRAY_AP_SR_ULP_CORE_H
#define GRAY_AP_SR_ULP_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint32_t gray_ap_pcg32(uint32_t state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float gray_ap_rand_u01(uint32_t seed) {
    return (float)gray_ap_pcg32(seed) * (1.0f / 4294967296.0f);
}

static inline int8_t gray_ap_f8_to_ord(int8_t s) {
    return (s < 0) ? (int8_t)(s ^ 0x7F) : s;
}

static inline int8_t gray_ap_ord_to_f8(int8_t o) {
    return (o < 0) ? (int8_t)(o ^ 0x7F) : o;
}

/*
 * Fused 1-byte FP8 (E4M3FN via 256-entry ordered LUT) outer-product + SR-ULP
 * in-place weight update without allocating a gradient matrix.
 */
static inline void gray_ap_fused_fp8_sr_ulp_step(
    int8_t* W_s8,             /* [O * I] in-place 1-byte FP8 weights */
    const float* E_l,         /* [B * O] layer teaching signal */
    const float* X_in,        /* [B * I] layer input activations */
    const float* ord_lut_256, /* [256] ordered int8 (-128..127) -> float value */
    int B,
    int O,
    int I,
    uint32_t seed_step,
    int ord_min,
    int ord_max,
    float lr,
    float scale,
    float weight_decay
) {
    const float lr_inv_b = lr / (B > 0 ? (float)B : 1.0f);
    const float inv_scale = 1.0f / scale;

    for (int r = 0; r < O; ++r) {
        for (int c = 0; c < I; ++c) {
            float acc = 0.0f;
            for (int b = 0; b < B; ++b) {
                acc += E_l[b * O + r] * X_in[b * I + c];
            }
            int idx = r * I + c;
            int o_cur = (int)gray_ap_f8_to_ord(W_s8[idx]);
            float w_cur = ord_lut_256[o_cur + 128] * scale;
            float w_tgt = w_cur + lr_inv_b * acc - weight_decay * w_cur;
            float st_tgt = w_tgt * inv_scale;

            int lo = ord_min;
            int hi = ord_max;
            int o_new = lo;
            if (st_tgt <= ord_lut_256[lo + 128]) {
                o_new = lo;
            } else if (st_tgt >= ord_lut_256[hi + 128]) {
                o_new = hi;
            } else {
                while (hi - lo > 1) {
                    int mid = (lo + hi) >> 1;
                    if (ord_lut_256[mid + 128] <= st_tgt) lo = mid;
                    else hi = mid;
                }
                float v0 = ord_lut_256[lo + 128];
                float v1 = ord_lut_256[hi + 128];
                float denom = (v1 - v0) > 1e-30f ? (v1 - v0) : 1e-30f;
                float prob = (st_tgt - v0) / denom;
                if (prob < 0.0f) prob = 0.0f;
                if (prob > 1.0f) prob = 1.0f;
                uint32_t h = seed_step ^ ((uint32_t)r * 73856093u) ^ ((uint32_t)c * 19349663u);
                float u = gray_ap_rand_u01(h);
                o_new = (u < prob) ? hi : lo;
            }
            W_s8[idx] = gray_ap_ord_to_f8((int8_t)o_new);
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* GRAY_AP_SR_ULP_CORE_H */
