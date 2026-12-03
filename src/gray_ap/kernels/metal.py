"""Fused Apple Silicon Metal (MSL) compute kernels for Zero-State In-Place FP16/FP8 Ordered-ULP training.

Compiled lazily via ``torch.mps.compile_shader`` on macOS Apple Silicon (PyTorch 2.15+).
Passes all configuration scalars directly via Metal ``constant int&`` / ``constant float&``
(``setBytes``) so that zero temporary config tensors, zero ``(out_features, in_features)``
gradient matrices, and zero PRNG buffers are allocated during ``step()``.
"""

from __future__ import annotations

import math
import torch
from torch import Tensor

_MSL_SOURCE = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline uint pcg32(uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float rand_u01(uint seed) {
    return float(pcg32(seed)) * (1.0f / 4294967296.0f);
}

inline short f16_to_ord(short s) {
    return (s < 0) ? (s ^ 0x7FFF) : s;
}

inline short ord_to_f16(short o) {
    return (o < 0) ? (o ^ 0x7FFF) : o;
}

inline int f32_to_ord(int s) {
    return (s < 0) ? (s ^ 0x7FFFFFFF) : s;
}

inline int ord_to_f32(int o) {
    return (o < 0) ? (o ^ 0x7FFFFFFF) : o;
}

inline char f8_to_ord(char s) {
    return (s < 0) ? (s ^ 0x7F) : s;
}

inline char ord_to_f8(char o) {
    return (o < 0) ? (o ^ 0x7F) : o;
}

inline float f8_ord_to_f32(int o) {
    if (o <= -127) return -448.0f;
    if (o >= 126) return 448.0f;
    bool neg = (o < 0);
    int mag = neg ? (-1 - o) : o;
    int e4 = mag >> 3;
    int m3 = mag & 7;
    float v = (e4 == 0)
        ? (float(mag) * 0.001953125f)
        : as_type<float>((uint(e4 + 120) << 23) | (uint(m3) << 20));
    return neg ? -v : v;
}

inline int fp8_sr_ord_o1(
    float st_tgt,
    int ord_min,
    int ord_max,
    float u
) {
    float v_min = f8_ord_to_f32(ord_min);
    float v_max = f8_ord_to_f32(ord_max);
    if (!(st_tgt > v_min)) return ord_min;
    if (st_tgt >= v_max) return ord_max;

    float ax = abs(st_tgt);
    int mag;
    float v_mag;
    if (ax < 0.015625f) {
        mag = int(ax * 512.0f);
        v_mag = float(mag) * 0.001953125f;
    } else {
        uint bits = as_type<uint>(ax);
        int e4 = int((bits >> 23) & 0xFFu) - 120;
        int m3 = int((bits >> 20) & 7u);
        mag = (e4 << 3) | m3;
        v_mag = as_type<float>((uint(e4 + 120) << 23) | (uint(m3) << 20));
    }

    int lo, hi;
    float v0, v1;
    if (st_tgt >= 0.0f) {
        lo = mag;
        hi = mag + 1;
        v0 = v_mag;
        v1 = f8_ord_to_f32(hi);
    } else {
        if (-v_mag == st_tgt) {
            return clamp(-1 - mag, ord_min, ord_max);
        }
        hi = -1 - mag;
        lo = -2 - mag;
        v1 = -v_mag;
        v0 = f8_ord_to_f32(lo);
    }
    float denom = max(v1 - v0, 1e-30f);
    float prob = clamp((st_tgt - v0) / denom, 0.0f, 1.0f);
    return clamp((u < prob) ? hi : lo, ord_min, ord_max);
}

inline int fp8_rtn_ord_o1(
    float st_tgt,
    int ord_min,
    int ord_max
) {
    float v_min = f8_ord_to_f32(ord_min);
    float v_max = f8_ord_to_f32(ord_max);
    if (!(st_tgt > v_min)) return ord_min;
    if (st_tgt >= v_max) return ord_max;

    float ax = abs(st_tgt);
    int mag;
    float v_mag;
    if (ax < 0.015625f) {
        mag = int(ax * 512.0f);
        v_mag = float(mag) * 0.001953125f;
    } else {
        uint bits = as_type<uint>(ax);
        int e4 = int((bits >> 23) & 0xFFu) - 120;
        int m3 = int((bits >> 20) & 7u);
        mag = (e4 << 3) | m3;
        v_mag = as_type<float>((uint(e4 + 120) << 23) | (uint(m3) << 20));
    }

    int lo, hi;
    float v0, v1;
    if (st_tgt >= 0.0f) {
        lo = mag;
        hi = mag + 1;
        v0 = v_mag;
        v1 = f8_ord_to_f32(hi);
    } else {
        if (-v_mag == st_tgt) {
            return clamp(-1 - mag, ord_min, ord_max);
        }
        hi = -1 - mag;
        lo = -2 - mag;
        v1 = -v_mag;
        v0 = f8_ord_to_f32(lo);
    }
    float d0 = abs(st_tgt - v0);
    float d1 = abs(v1 - st_tgt);
    return clamp((d1 < d0) ? hi : lo, ord_min, ord_max);
}

// -----------------------------------------------------------------------------
// 1. Fused 64x64 FP16 outer-product + PCG32 + Stochastic-Rounded Ordered-ULP
// -----------------------------------------------------------------------------
kernel void fused_fp16_sr_ulp_64x64(
    device half* W [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const half* X [[buffer(2)]],
    constant int& B [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& ord_min [[buffer(7)]],
    constant int& ord_max [[buffer(8)]],
    constant float& lr_inv_b [[buffer(9)]],
    constant float& w_lim [[buffer(10)]],
    constant float& wd [[buffer(11)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint seed_base = uint(seed_i);
    const int tx = int(tid.x);
    const int ty = int(tid.y);
    const int row0 = int(tgid.y * 64 + ty * 4);
    const int col0 = int(tgid.x * 64 + tx * 4);

    threadgroup half tileE[64][16];
    threadgroup half tileX[16][64];

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < B; k0 += 16) {
        int kb_e = k0 + tx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = row0 + r;
            tileE[ty * 4 + r][tx] = (rr < O && kb_e < B) ? E[kb_e * O + rr] : half(0.0h);
        }
        int kb_x = k0 + ty;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            tileX[ty][tx * 4 + c] = (cc < I && kb_x < B) ? X[kb_x * I + cc] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float e_reg[4];
            float x_reg[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) e_reg[r] = float(tileE[ty * 4 + r][k]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) x_reg[c] = float(tileX[k][tx * 4 + c]);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fma(e_reg[r], x_reg[c], acc[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + r;
        if (rr >= O) continue;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            if (cc >= I) continue;
            int idx = rr * I + cc;
            float w_cur = float(W[idx]);
            float g_val = lr_inv_b * acc[r][c] - wd * w_cur;
            float w_tgt = clamp(w_cur + g_val, -w_lim, w_lim);
            half q0 = half(w_tgt);
            float v0 = float(q0);
            float diff = w_tgt - v0;
            short s0 = as_type<short>(q0);
            int o0 = int(f16_to_ord(s0));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = clamp(o0 + dir, ord_min, ord_max);
            half q1 = as_type<half>(ord_to_f16(short(o1)));
            float denom = max(abs(float(q1) - v0), 1e-30f);
            float prob = clamp(abs(diff) / denom, 0.0f, 1.0f);
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            float u = rand_u01(h);
            short o_new = short(clamp((u < prob) ? o1 : o0, ord_min, ord_max));
            W[idx] = as_type<half>(ord_to_f16(o_new));
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Fused 64x64 FP8 (float8_e4m3fn stored as char/int8) outer-product + SR-ULP
// -----------------------------------------------------------------------------
kernel void fused_fp8_sr_ulp_64x64(
    device char* W_s8 [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const half* X [[buffer(2)]],
    device const float* ord_lut_g [[buffer(3)]],
    device const char* w_row_shift [[buffer(4)]],
    constant int& B [[buffer(5)]],
    constant int& O [[buffer(6)]],
    constant int& I [[buffer(7)]],
    constant int& seed_i [[buffer(8)]],
    constant int& ord_min [[buffer(9)]],
    constant int& ord_max [[buffer(10)]],
    constant float& lr_inv_b [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant float& wd [[buffer(13)]],
    constant int& has_row_shift [[buffer(14)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint seed_base = uint(seed_i);
    const int tx = int(tid.x);
    const int ty = int(tid.y);
    const int row0 = int(tgid.y * 64 + ty * 4);
    const int col0 = int(tgid.x * 64 + tx * 4);

    threadgroup half tileE[64][16];
    threadgroup half tileX[16][64];

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < B; k0 += 16) {
        int kb_e = k0 + tx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = row0 + r;
            tileE[ty * 4 + r][tx] = (rr < O && kb_e < B) ? E[kb_e * O + rr] : half(0.0h);
        }
        int kb_x = k0 + ty;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            tileX[ty][tx * 4 + c] = (cc < I && kb_x < B) ? X[kb_x * I + cc] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float e_reg[4];
            float x_reg[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) e_reg[r] = float(tileE[ty * 4 + r][k]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) x_reg[c] = float(tileX[k][tx * 4 + c]);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fma(e_reg[r], x_reg[c], acc[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + r;
        if (rr >= O) continue;
        float r_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[rr]))) : scale;
        float inv_r_scale = 1.0f / r_scale;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            if (cc >= I) continue;
            int idx = rr * I + cc;
            int o_cur = int(f8_to_ord(W_s8[idx]));
            float w_cur = f8_ord_to_f32(o_cur) * r_scale;
            float w_tgt = w_cur + lr_inv_b * acc[r][c] - wd * w_cur;
            float st_tgt = w_tgt * inv_r_scale;
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            float u = rand_u01(h);
            int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u);
            W_s8[idx] = ord_to_f8(char(o_new));
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Fused 64x64 FP16 with 1-bit packed uint32 activation cache (X_packed)
// -----------------------------------------------------------------------------
kernel void fused_fp16_sr_ulp_bit1_64x64(
    device half* W [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const uint* X_packed [[buffer(2)]],
    constant int& B [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& ord_min [[buffer(7)]],
    constant int& ord_max [[buffer(8)]],
    constant int& I_words [[buffer(9)]],
    constant float& lr_inv_b [[buffer(10)]],
    constant float& w_lim [[buffer(11)]],
    constant float& wd [[buffer(12)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint seed_base = uint(seed_i);
    const int tx = int(tid.x);
    const int ty = int(tid.y);
    const int row0 = int(tgid.y * 64 + ty * 4);
    const int col0 = int(tgid.x * 64 + tx * 4);

    threadgroup half tileE[64][16];
    threadgroup half tileX[16][64];

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < B; k0 += 16) {
        int kb_e = k0 + tx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = row0 + r;
            tileE[ty * 4 + r][tx] = (rr < O && kb_e < B) ? E[kb_e * O + rr] : half(0.0h);
        }
        int kb_x = k0 + ty;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            half bit_v = half(0.0h);
            if (cc < I && kb_x < B) {
                uint w32 = X_packed[kb_x * I_words + (cc >> 5)];
                bit_v = ((w32 >> uint(cc & 31)) & 1u) ? half(1.0h) : half(0.0h);
            }
            tileX[ty][tx * 4 + c] = bit_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float e_reg[4];
            float x_reg[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) e_reg[r] = float(tileE[ty * 4 + r][k]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) x_reg[c] = float(tileX[k][tx * 4 + c]);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fma(e_reg[r], x_reg[c], acc[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + r;
        if (rr >= O) continue;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            if (cc >= I) continue;
            int idx = rr * I + cc;
            float w_cur = float(W[idx]);
            float g_val = lr_inv_b * acc[r][c] - wd * w_cur;
            float w_tgt = clamp(w_cur + g_val, -w_lim, w_lim);
            half q0 = half(w_tgt);
            float v0 = float(q0);
            float diff = w_tgt - v0;
            short s0 = as_type<short>(q0);
            int o0 = int(f16_to_ord(s0));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = clamp(o0 + dir, ord_min, ord_max);
            half q1 = as_type<half>(ord_to_f16(short(o1)));
            float denom = max(abs(float(q1) - v0), 1e-30f);
            float prob = clamp(abs(diff) / denom, 0.0f, 1.0f);
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            float u = rand_u01(h);
            short o_new = short(clamp((u < prob) ? o1 : o0, ord_min, ord_max));
            W[idx] = as_type<half>(ord_to_f16(o_new));
        }
    }
}

// -----------------------------------------------------------------------------
// 3b. Fused 64x64 FP16 / FP8 with 1-byte FP8 activation cache (X_u8) and FP8+bit1
//     Eliminates x_in.to(float16) cast kernel & temporary buffer during step()!
// -----------------------------------------------------------------------------
kernel void fused_fp16_sr_ulp_fp8act_64x64(
    device half* W [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const uchar* X_u8 [[buffer(2)]],
    device const half* raw_lut_g [[buffer(3)]],
    constant int& B [[buffer(4)]],
    constant int& O [[buffer(5)]],
    constant int& I [[buffer(6)]],
    constant int& seed_i [[buffer(7)]],
    constant int& ord_min [[buffer(8)]],
    constant int& ord_max [[buffer(9)]],
    constant float& lr_inv_b [[buffer(10)]],
    constant float& w_lim [[buffer(11)]],
    constant float& wd [[buffer(12)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint seed_base = uint(seed_i);
    const int tx = int(tid.x);
    const int ty = int(tid.y);
    const int lin_t = ty * 16 + tx;
    const int row0 = int(tgid.y * 64 + ty * 4);
    const int col0 = int(tgid.x * 64 + tx * 4);

    threadgroup half shRawLut[256];
    threadgroup half tileE[64][16];
    threadgroup half tileX[16][64];

    shRawLut[lin_t] = raw_lut_g[lin_t];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < B; k0 += 16) {
        int kb_e = k0 + tx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = row0 + r;
            tileE[ty * 4 + r][tx] = (rr < O && kb_e < B) ? E[kb_e * O + rr] : half(0.0h);
        }
        int kb_x = k0 + ty;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            tileX[ty][tx * 4 + c] = (cc < I && kb_x < B) ? shRawLut[X_u8[kb_x * I + cc]] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float e_reg[4];
            float x_reg[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) e_reg[r] = float(tileE[ty * 4 + r][k]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) x_reg[c] = float(tileX[k][tx * 4 + c]);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fma(e_reg[r], x_reg[c], acc[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + r;
        if (rr >= O) continue;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            if (cc >= I) continue;
            int idx = rr * I + cc;
            float w_cur = float(W[idx]);
            float g_val = lr_inv_b * acc[r][c] - wd * w_cur;
            float w_tgt = clamp(w_cur + g_val, -w_lim, w_lim);
            half q0 = half(w_tgt);
            float v0 = float(q0);
            float diff = w_tgt - v0;
            short s0 = as_type<short>(q0);
            int o0 = int(f16_to_ord(s0));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = clamp(o0 + dir, ord_min, ord_max);
            half q1 = as_type<half>(ord_to_f16(short(o1)));
            float denom = max(abs(float(q1) - v0), 1e-30f);
            float prob = clamp(abs(diff) / denom, 0.0f, 1.0f);
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            float u = rand_u01(h);
            short o_new = short(clamp((u < prob) ? o1 : o0, ord_min, ord_max));
            W[idx] = as_type<half>(ord_to_f16(o_new));
        }
    }
}

kernel void fused_fp8_sr_ulp_fp8act_64x64(
    device char* W_s8 [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const uchar* X_u8 [[buffer(2)]],
    device const float* ord_lut_g [[buffer(3)]],
    device const half* raw_lut_g [[buffer(4)]],
    device const char* w_row_shift [[buffer(5)]],
    constant int& B [[buffer(6)]],
    constant int& O [[buffer(7)]],
    constant int& I [[buffer(8)]],
    constant int& seed_i [[buffer(9)]],
    constant int& ord_min [[buffer(10)]],
    constant int& ord_max [[buffer(11)]],
    constant float& lr_inv_b [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    constant float& wd [[buffer(14)]],
    constant int& has_row_shift [[buffer(15)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint seed_base = uint(seed_i);
    const int tx = int(tid.x);
    const int ty = int(tid.y);
    const int lin_t = ty * 16 + tx;
    const int row0 = int(tgid.y * 64 + ty * 4);
    const int col0 = int(tgid.x * 64 + tx * 4);

    threadgroup half shRawLut[256];
    threadgroup half tileE[64][16];
    threadgroup half tileX[16][64];

    shRawLut[lin_t] = raw_lut_g[lin_t];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < B; k0 += 16) {
        int kb_e = k0 + tx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = row0 + r;
            tileE[ty * 4 + r][tx] = (rr < O && kb_e < B) ? E[kb_e * O + rr] : half(0.0h);
        }
        int kb_x = k0 + ty;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            tileX[ty][tx * 4 + c] = (cc < I && kb_x < B) ? shRawLut[X_u8[kb_x * I + cc]] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float e_reg[4];
            float x_reg[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) e_reg[r] = float(tileE[ty * 4 + r][k]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) x_reg[c] = float(tileX[k][tx * 4 + c]);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fma(e_reg[r], x_reg[c], acc[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + r;
        if (rr >= O) continue;
        float r_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[rr]))) : scale;
        float inv_r_scale = 1.0f / r_scale;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            if (cc >= I) continue;
            int idx = rr * I + cc;
            int o_cur = int(f8_to_ord(W_s8[idx]));
            float w_cur = f8_ord_to_f32(o_cur) * r_scale;
            float w_tgt = w_cur + lr_inv_b * acc[r][c] - wd * w_cur;
            float st_tgt = w_tgt * inv_r_scale;
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            float u = rand_u01(h);
            int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u);
            W_s8[idx] = ord_to_f8(char(o_new));
        }
    }
}

kernel void fused_fp8_sr_ulp_bit1_64x64(
    device char* W_s8 [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const uint* X_packed [[buffer(2)]],
    device const float* ord_lut_g [[buffer(3)]],
    device const char* w_row_shift [[buffer(4)]],
    constant int& B [[buffer(5)]],
    constant int& O [[buffer(6)]],
    constant int& I [[buffer(7)]],
    constant int& seed_i [[buffer(8)]],
    constant int& ord_min [[buffer(9)]],
    constant int& ord_max [[buffer(10)]],
    constant int& I_words [[buffer(11)]],
    constant float& lr_inv_b [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    constant float& wd [[buffer(14)]],
    constant int& has_row_shift [[buffer(15)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint seed_base = uint(seed_i);
    const int tx = int(tid.x);
    const int ty = int(tid.y);
    const int row0 = int(tgid.y * 64 + ty * 4);
    const int col0 = int(tgid.x * 64 + tx * 4);

    threadgroup half tileE[64][16];
    threadgroup half tileX[16][64];

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < B; k0 += 16) {
        int kb_e = k0 + tx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = row0 + r;
            tileE[ty * 4 + r][tx] = (rr < O && kb_e < B) ? E[kb_e * O + rr] : half(0.0h);
        }
        int kb_x = k0 + ty;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            half bit_v = half(0.0h);
            if (cc < I && kb_x < B) {
                uint w32 = X_packed[kb_x * I_words + (cc >> 5)];
                bit_v = ((w32 >> uint(cc & 31)) & 1u) ? half(1.0h) : half(0.0h);
            }
            tileX[ty][tx * 4 + c] = bit_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float e_reg[4];
            float x_reg[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) e_reg[r] = float(tileE[ty * 4 + r][k]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) x_reg[c] = float(tileX[k][tx * 4 + c]);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fma(e_reg[r], x_reg[c], acc[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + r;
        if (rr >= O) continue;
        float r_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[rr]))) : scale;
        float inv_r_scale = 1.0f / r_scale;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            if (cc >= I) continue;
            int idx = rr * I + cc;
            int o_cur = int(f8_to_ord(W_s8[idx]));
            float w_cur = f8_ord_to_f32(o_cur) * r_scale;
            float w_tgt = w_cur + lr_inv_b * acc[r][c] - wd * w_cur;
            float st_tgt = w_tgt * inv_r_scale;
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            float u = rand_u01(h);
            int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u);
            W_s8[idx] = ord_to_f8(char(o_new));
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Fused Bias Update Kernels (FP16 & FP8)
// -----------------------------------------------------------------------------
kernel void fused_bias_fp16_sr_ulp(
    device half* b [[buffer(0)]],
    device const half* E [[buffer(1)]],
    constant int& B [[buffer(2)]],
    constant int& O [[buffer(3)]],
    constant int& seed_i [[buffer(4)]],
    constant int& ord_min [[buffer(5)]],
    constant int& ord_max [[buffer(6)]],
    constant float& lr_inv_b [[buffer(7)]],
    constant float& b_lim [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    int row = int(gid);
    if (row >= O) return;
    const uint seed_base = uint(seed_i);

    float acc = 0.0f;
    for (int k = 0; k < B; ++k) {
        acc += float(E[k * O + row]);
    }
    float b_cur = float(b[row]);
    float b_tgt = clamp(b_cur + lr_inv_b * acc, -b_lim, b_lim);
    half q0 = half(b_tgt);
    float v0 = float(q0);
    float diff = b_tgt - v0;
    short s0 = as_type<short>(q0);
    int o0 = int(f16_to_ord(s0));
    int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
    int o1 = clamp(o0 + dir, ord_min, ord_max);
    half q1 = as_type<half>(ord_to_f16(short(o1)));
    float denom = max(abs(float(q1) - v0), 1e-30f);
    float prob = clamp(abs(diff) / denom, 0.0f, 1.0f);
    uint h = seed_base ^ (uint(row) * 83492791u);
    float u = rand_u01(h);
    short o_new = short(clamp((u < prob) ? o1 : o0, ord_min, ord_max));
    b[row] = as_type<half>(ord_to_f16(o_new));
}

kernel void fused_bias_fp8_sr_ulp(
    device char* b_s8 [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const float* ord_lut [[buffer(2)]],
    constant int& B [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& seed_i [[buffer(5)]],
    constant int& ord_min [[buffer(6)]],
    constant int& ord_max [[buffer(7)]],
    constant float& lr_inv_b [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    int row = int(gid);
    if (row >= O) return;
    const uint seed_base = uint(seed_i);
    const float inv_scale = 1.0f / scale;

    float acc = 0.0f;
    for (int k = 0; k < B; ++k) {
        acc += float(E[k * O + row]);
    }
    int o_cur = int(f8_to_ord(b_s8[row]));
    float b_cur = f8_ord_to_f32(o_cur) * scale;
    float b_tgt = b_cur + lr_inv_b * acc;
    float st_tgt = b_tgt * inv_scale;
    uint h = seed_base ^ (uint(row) * 83492791u);
    int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
    b_s8[row] = ord_to_f8(char(o_new));
}

// -----------------------------------------------------------------------------
// 5. Fused 64x64 FP8 Direct Linear Forward Kernel (Y = X @ W_fp8^T + b_fp8)
// -----------------------------------------------------------------------------
kernel void fused_fp8_linear_forward_64x64(
    device const half* X [[buffer(0)]],
    device const uchar* W_u8 [[buffer(1)]],
    device const uchar* b_u8 [[buffer(2)]],
    device const half* raw_lut_g [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant int& B [[buffer(5)]],
    constant int& O [[buffer(6)]],
    constant int& I [[buffer(7)]],
    constant int& has_bias [[buffer(8)]],
    constant float& w_scale [[buffer(9)]],
    constant float& b_scale [[buffer(10)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const int tx = int(tid.x);
    const int ty = int(tid.y);
    const int lin_t = ty * 16 + tx;
    const int b0 = int(tgid.y * 64 + ty * 4);
    const int o0 = int(tgid.x * 64 + tx * 4);

    threadgroup half shRawLut[256];
    threadgroup half tileX[64][16];
    threadgroup half tileW[64][16];

    shRawLut[lin_t] = raw_lut_g[lin_t];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < I; k0 += 16) {
        int ki = k0 + tx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int br = b0 + r;
            tileX[ty * 4 + r][tx] = (br < B && ki < I) ? X[br * I + ki] : half(0.0h);
        }
        int kw = k0 + ty;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int oc = o0 + c;
            tileW[tx * 4 + c][ty] = (oc < O && kw < I) ? shRawLut[W_u8[oc * I + kw]] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float x_reg[4];
            float w_reg[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) x_reg[r] = float(tileX[ty * 4 + r][k]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) w_reg[c] = float(tileW[tx * 4 + c][k]);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fma(x_reg[r], w_reg[c], acc[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int oc = o0 + c;
        if (oc >= O) continue;
        float bias_v = (has_bias != 0) ? (float(shRawLut[b_u8[oc]]) * b_scale) : 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int br = b0 + r;
            if (br >= B) continue;
            Out[br * O + oc] = half(acc[r][c] * w_scale + bias_v);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Fast Bit-Pack Kernel (half [B, I] -> uint32 [B, ceil(I/32)] for x > thresh)
// -----------------------------------------------------------------------------
kernel void pack_act_bits_u32(
    device const half* X [[buffer(0)]],
    device uint* X_packed [[buffer(1)]],
    constant int& B [[buffer(2)]],
    constant int& I [[buffer(3)]],
    constant int& I_words [[buffer(4)]],
    constant float& thresh_f [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const half thresh = half(thresh_f);
    int b = int(gid.y);
    int w_idx = int(gid.x);
    if (b >= B || w_idx >= I_words) return;

    int col0 = w_idx * 32;
    uint word = 0u;
    int base = b * I + col0;
    for (int bit = 0; bit < 32; ++bit) {
        int c = col0 + bit;
        if (c < I && X[base + bit] > thresh) {
            word |= (1u << uint(bit));
        }
    }
    X_packed[b * I_words + w_idx] = word;
}

kernel void pack_activations_bit2_fp16(
    device const half* X [[buffer(0)]],
    device uint* Gate_packed [[buffer(1)]],
    constant int& B [[buffer(2)]],
    constant int& H [[buffer(3)]],
    constant int& H_words [[buffer(4)]],
    constant float& t0 [[buffer(5)]],
    constant float& t1 [[buffer(6)]],
    constant float& t2 [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int b = int(gid.y);
    int w_idx = int(gid.x);
    if (b >= B || w_idx >= H_words) return;

    int col0 = w_idx * 16;
    uint word = 0u;
    int base = b * H + col0;
    for (int lane = 0; lane < 16; ++lane) {
        int c = col0 + lane;
        if (c < H) {
            float z = float(X[base + lane]);
            uint code = (z < t0) ? 0u : ((z < t1) ? 1u : ((z < t2) ? 2u : 3u));
            word |= (code << uint(lane * 2));
        }
    }
    Gate_packed[b * H_words + w_idx] = word;
}

// -----------------------------------------------------------------------------
// 7. Fused Stateless Signed Random Projection (B_l in {-1,+1}/sqrt(H)) + 1-Bit Gate
// -----------------------------------------------------------------------------
kernel void fused_stateless_dfa_gate_fp16(
    device const half* E_out [[buffer(0)]],
    device const uchar* Gate [[buffer(1)]],
    device half* E_l [[buffer(2)]],
    constant int& B [[buffer(3)]],
    constant int& C [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& has_gate [[buffer(7)]],
    constant float& inv_sqrt_h [[buffer(8)]],
    constant float& leaky_slope [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int b = int(gid.y);
    int h = int(gid.x);
    if (b >= B || h >= H) return;

    float g_mul = 1.0f;
    if (has_gate != 0) {
        g_mul = (Gate[b * H + h] != 0) ? 1.0f : leaky_slope;
    }
    if (g_mul == 0.0f) {
        E_l[b * H + h] = half(0.0h);
        return;
    }

    uint h_seed = pcg32(uint(seed_i) + uint(h) * 3266489917u);
    float acc = 0.0f;
    int e_base = b * C;
    for (int c = 0; c < C; ++c) {
        uint bits = pcg32(h_seed + uint(c) * 668265263u);
        float s = (bits & 0x80000000u) ? inv_sqrt_h : -inv_sqrt_h;
        acc = fma(float(E_out[e_base + c]), s, acc);
    }
    E_l[b * H + h] = half(acc * g_mul);
}

// -----------------------------------------------------------------------------
// 8. SIMDGroup (Apple AMX/SIMD Matrix) Kernels: Stateless DFA, FP8 Forward,
//    Zero-Grad 32x32 SR-ULP, and Fused Row-RMS In-Place SR-ULP
// -----------------------------------------------------------------------------
kernel void simd_stateless_dfa_gate_fp16(
    device const half* E_out [[buffer(0)]],
    device const uchar* Gate [[buffer(1)]],
    device half* E_l [[buffer(2)]],
    constant int& B [[buffer(3)]],
    constant int& C [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& has_gate [[buffer(7)]],
    constant float& inv_sqrt_h [[buffer(8)]],
    constant float& leaky_slope [[buffer(9)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int b0 = int(tgid.y * 32);
    const int h0 = int(tgid.x * 32);

    threadgroup half tileE[32][40];
    threadgroup half tileB[32][40];
    threadgroup float shOut[32][32];
    threadgroup uint shHSeed[32];

    if (lin_t < 32) {
        int gh = h0 + lin_t;
        shHSeed[lin_t] = (gh < H) ? pcg32(uint(seed_i) + uint(gh) * 3266489917u) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half pos_s = half(inv_sqrt_h);
    const half neg_s = half(-inv_sqrt_h);

    for (int c0 = 0; c0 < C; c0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin_t + m * 128;
            int rr = idx >> 5;
            int cc = idx & 31;
            int gb = b0 + rr;
            int gc_e = c0 + cc;
            tileE[rr][cc] = (gb < B && gc_e < C) ? E_out[gb * C + gc_e] : half(0.0h);

            int gc_b = c0 + rr;
            int gh = h0 + cc;
            half b_val = half(0.0h);
            if (gc_b < C && gh < H) {
                uint bits = pcg32(shHSeed[cc] + uint(gc_b) * 668265263u);
                b_val = (bits & 0x80000000u) ? pos_s : neg_s;
            }
            tileB[rr][cc] = b_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 e0, e1, b00, b01;
            simdgroup_load(e0, &tileE[sg_r + 0][ks], 40);
            simdgroup_load(e1, &tileE[sg_r + 8][ks], 40);
            simdgroup_load(b00, &tileB[ks][sg_c + 0], 40);
            simdgroup_load(b01, &tileB[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(acc00, e0, b00, acc00);
            simdgroup_multiply_accumulate(acc01, e0, b01, acc01);
            simdgroup_multiply_accumulate(acc10, e1, b00, acc10);
            simdgroup_multiply_accumulate(acc11, e1, b01, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int idx = lin_t + m * 128;
        int rr = idx >> 5;
        int cc = idx & 31;
        int gb = b0 + rr;
        int gh = h0 + cc;
        if (gb < B && gh < H) {
            int out_idx = gb * H + gh;
            float g_mul = (has_gate != 0) ? ((Gate[out_idx] != 0) ? 1.0f : leaky_slope) : 1.0f;
            E_l[out_idx] = half(shOut[rr][cc] * g_mul);
        }
    }
}

kernel void simd_stateless_dfa_gate_batched_fp16(
    device const half* E_out [[buffer(0)]],
    device const uchar* Gate [[buffer(1)]],
    device half* E_l [[buffer(2)]],
    device const int* Seeds [[buffer(3)]],
    constant int& K [[buffer(4)]],
    constant int& B [[buffer(5)]],
    constant int& C [[buffer(6)]],
    constant int& H [[buffer(7)]],
    constant int& has_gate [[buffer(8)]],
    constant float& inv_sqrt_h [[buffer(9)]],
    constant float& leaky_slope [[buffer(10)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int layer_k = int(tgid.z);
    if (layer_k >= K) return;
    const uint seed_i = uint(Seeds[layer_k]);
    const int lin_t = int(tid.y * 32 + tid.x);
    const int b0 = int(tgid.y * 32);
    const int h0 = int(tgid.x * 32);

    threadgroup half tileE[32][40];
    threadgroup half tileB[32][40];
    threadgroup float shOut[32][32];
    threadgroup uint shHSeed[32];

    if (lin_t < 32) {
        int gh = h0 + lin_t;
        shHSeed[lin_t] = (gh < H) ? pcg32(seed_i + uint(gh) * 3266489917u) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half pos_s = half(inv_sqrt_h);
    const half neg_s = half(-inv_sqrt_h);

    for (int c0 = 0; c0 < C; c0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin_t + m * 128;
            int rr = idx >> 5;
            int cc = idx & 31;
            int gb = b0 + rr;
            int gc_e = c0 + cc;
            tileE[rr][cc] = (gb < B && gc_e < C) ? E_out[gb * C + gc_e] : half(0.0h);

            int gc_b = c0 + rr;
            int gh = h0 + cc;
            half b_val = half(0.0h);
            if (gc_b < C && gh < H) {
                uint bits = pcg32(shHSeed[cc] + uint(gc_b) * 668265263u);
                b_val = (bits & 0x80000000u) ? pos_s : neg_s;
            }
            tileB[rr][cc] = b_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 e0, e1, b00, b01;
            simdgroup_load(e0, &tileE[sg_r + 0][ks], 40);
            simdgroup_load(e1, &tileE[sg_r + 8][ks], 40);
            simdgroup_load(b00, &tileB[ks][sg_c + 0], 40);
            simdgroup_load(b01, &tileB[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(acc00, e0, b00, acc00);
            simdgroup_multiply_accumulate(acc01, e0, b01, acc01);
            simdgroup_multiply_accumulate(acc10, e1, b00, acc10);
            simdgroup_multiply_accumulate(acc11, e1, b01, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int layer_off = layer_k * B * H;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int idx = lin_t + m * 128;
        int rr = idx >> 5;
        int cc = idx & 31;
        int gb = b0 + rr;
        int gh = h0 + cc;
        if (gb < B && gh < H) {
            int out_idx = layer_off + gb * H + gh;
            float g_mul = (has_gate != 0) ? ((Gate[out_idx] != 0) ? 1.0f : leaky_slope) : 1.0f;
            E_l[out_idx] = half(shOut[rr][cc] * g_mul);
        }
    }
}

kernel void simd_stateless_dfa_gate_bit1_fp16(
    device const half* E_out [[buffer(0)]],
    device const uint* Gate_u32 [[buffer(1)]],
    device half* E_l [[buffer(2)]],
    constant int& B [[buffer(3)]],
    constant int& C [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& H_words [[buffer(6)]],
    constant int& seed_i [[buffer(7)]],
    constant int& has_gate [[buffer(8)]],
    constant float& inv_sqrt_h [[buffer(9)]],
    constant float& leaky_slope [[buffer(10)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int b0 = int(tgid.y * 32);
    const int h0 = int(tgid.x * 32);

    threadgroup half tileE[32][40];
    threadgroup half tileB[32][40];
    threadgroup float shOut[32][32];
    threadgroup uint shHSeed[32];

    if (lin_t < 32) {
        int gh = h0 + lin_t;
        shHSeed[lin_t] = (gh < H) ? pcg32(uint(seed_i) + uint(gh) * 3266489917u) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half pos_s = half(inv_sqrt_h);
    const half neg_s = half(-inv_sqrt_h);

    for (int c0 = 0; c0 < C; c0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin_t + m * 128;
            int rr = idx >> 5;
            int cc = idx & 31;
            int gb = b0 + rr;
            int gc_e = c0 + cc;
            tileE[rr][cc] = (gb < B && gc_e < C) ? E_out[gb * C + gc_e] : half(0.0h);

            int gc_b = c0 + rr;
            int gh = h0 + cc;
            half b_val = half(0.0h);
            if (gc_b < C && gh < H) {
                uint bits = pcg32(shHSeed[cc] + uint(gc_b) * 668265263u);
                b_val = (bits & 0x80000000u) ? pos_s : neg_s;
            }
            tileB[rr][cc] = b_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 e0, e1, b00, b01;
            simdgroup_load(e0, &tileE[sg_r + 0][ks], 40);
            simdgroup_load(e1, &tileE[sg_r + 8][ks], 40);
            simdgroup_load(b00, &tileB[ks][sg_c + 0], 40);
            simdgroup_load(b01, &tileB[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(acc00, e0, b00, acc00);
            simdgroup_multiply_accumulate(acc01, e0, b01, acc01);
            simdgroup_multiply_accumulate(acc10, e1, b00, acc10);
            simdgroup_multiply_accumulate(acc11, e1, b01, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int idx = lin_t + m * 128;
        int rr = idx >> 5;
        int cc = idx & 31;
        int gb = b0 + rr;
        int gh = h0 + cc;
        if (gb < B && gh < H) {
            float g_mul = 1.0f;
            if (has_gate != 0) {
                uint w32 = Gate_u32[gb * H_words + (gh >> 5)];
                g_mul = ((w32 >> uint(gh & 31)) & 1u) ? 1.0f : leaky_slope;
            }
            E_l[gb * H + gh] = half(shOut[rr][cc] * g_mul);
        }
    }
}

kernel void simd_stateless_dfa_gate_batched_bit1_fp16(
    device const half* E_out [[buffer(0)]],
    device const uint* Gate_u32 [[buffer(1)]],
    device half* E_l [[buffer(2)]],
    device const int* Seeds [[buffer(3)]],
    constant int& K [[buffer(4)]],
    constant int& B [[buffer(5)]],
    constant int& C [[buffer(6)]],
    constant int& H [[buffer(7)]],
    constant int& H_words [[buffer(8)]],
    constant int& has_gate [[buffer(9)]],
    constant float& inv_sqrt_h [[buffer(10)]],
    constant float& leaky_slope [[buffer(11)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int layer_k = int(tgid.z);
    if (layer_k >= K) return;
    const uint seed_i = uint(Seeds[layer_k]);
    const int lin_t = int(tid.y * 32 + tid.x);
    const int b0 = int(tgid.y * 32);
    const int h0 = int(tgid.x * 32);

    threadgroup half tileE[32][40];
    threadgroup half tileB[32][40];
    threadgroup float shOut[32][32];
    threadgroup uint shHSeed[32];

    if (lin_t < 32) {
        int gh = h0 + lin_t;
        shHSeed[lin_t] = (gh < H) ? pcg32(seed_i + uint(gh) * 3266489917u) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half pos_s = half(inv_sqrt_h);
    const half neg_s = half(-inv_sqrt_h);

    for (int c0 = 0; c0 < C; c0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin_t + m * 128;
            int rr = idx >> 5;
            int cc = idx & 31;
            int gb = b0 + rr;
            int gc_e = c0 + cc;
            tileE[rr][cc] = (gb < B && gc_e < C) ? E_out[gb * C + gc_e] : half(0.0h);

            int gc_b = c0 + rr;
            int gh = h0 + cc;
            half b_val = half(0.0h);
            if (gc_b < C && gh < H) {
                uint bits = pcg32(shHSeed[cc] + uint(gc_b) * 668265263u);
                b_val = (bits & 0x80000000u) ? pos_s : neg_s;
            }
            tileB[rr][cc] = b_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 e0, e1, b00, b01;
            simdgroup_load(e0, &tileE[sg_r + 0][ks], 40);
            simdgroup_load(e1, &tileE[sg_r + 8][ks], 40);
            simdgroup_load(b00, &tileB[ks][sg_c + 0], 40);
            simdgroup_load(b01, &tileB[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(acc00, e0, b00, acc00);
            simdgroup_multiply_accumulate(acc01, e0, b01, acc01);
            simdgroup_multiply_accumulate(acc10, e1, b00, acc10);
            simdgroup_multiply_accumulate(acc11, e1, b01, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int layer_off = layer_k * B * H;
    const int gate_off = layer_k * B * H_words;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int idx = lin_t + m * 128;
        int rr = idx >> 5;
        int cc = idx & 31;
        int gb = b0 + rr;
        int gh = h0 + cc;
        if (gb < B && gh < H) {
            float g_mul = 1.0f;
            if (has_gate != 0) {
                uint w32 = Gate_u32[gate_off + gb * H_words + (gh >> 5)];
                g_mul = ((w32 >> uint(gh & 31)) & 1u) ? 1.0f : leaky_slope;
            }
            E_l[layer_off + gb * H + gh] = half(shOut[rr][cc] * g_mul);
        }
    }
}

kernel void apply_packed_gate_fp16(
    device const half* E_in [[buffer(0)]],
    device const uint* Gate_u32 [[buffer(1)]],
    device half* E_out [[buffer(2)]],
    constant int& B [[buffer(3)]],
    constant int& H [[buffer(4)]],
    constant int& H_words [[buffer(5)]],
    constant float& leaky_slope [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int h = int(gid.x);
    int b = int(gid.y);
    if (b >= B || h >= H) return;
    uint w32 = Gate_u32[b * H_words + (h >> 5)];
    float g_mul = ((w32 >> uint(h & 31)) & 1u) ? 1.0f : leaky_slope;
    int idx = b * H + h;
    E_out[idx] = half(float(E_in[idx]) * g_mul);
}

kernel void apply_packed_gate_bit2_fp16(
    device const half* E_in [[buffer(0)]],
    device const uint* Gate_u32 [[buffer(1)]],
    device half* E_out [[buffer(2)]],
    constant int& B [[buffer(3)]],
    constant int& H [[buffer(4)]],
    constant int& H_words [[buffer(5)]],
    constant float& v0 [[buffer(6)]],
    constant float& v1 [[buffer(7)]],
    constant float& v2 [[buffer(8)]],
    constant float& v3 [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int h = int(gid.x);
    int b = int(gid.y);
    if (b >= B || h >= H) return;
    uint w32 = Gate_u32[b * H_words + (h >> 4)];
    uint code = (w32 >> uint((h & 15) * 2)) & 3u;
    float g_mul = (code == 0u) ? v0 : ((code == 1u) ? v1 : ((code == 2u) ? v2 : v3));
    int idx = b * H + h;
    E_out[idx] = half(float(E_in[idx]) * g_mul);
}

kernel void quantize_act_fp8_sr_ulp_kernel(
    device const half* X [[buffer(0)]],
    device uchar* Out_u8 [[buffer(1)]],
    device const float* ord_lut_g [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant float& inv_x_scale [[buffer(4)]],
    constant int& seed_i [[buffer(5)]],
    constant int& sr_mode [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[thread_position_in_grid]]
) {
    int idx = int(gid);
    if (idx >= N) return;
    float st_tgt = float(X[idx]) * inv_x_scale;
    int o_new;
    if (sr_mode != 0) {
        uint h = uint(seed_i) ^ (uint(idx) * 73856093u);
        o_new = fp8_sr_ord_o1(st_tgt, -127, 126, rand_u01(h));
    } else {
        o_new = fp8_rtn_ord_o1(st_tgt, -127, 126);
    }
    Out_u8[idx] = uchar(ord_to_f8(char(o_new)));
}

kernel void quantize_act_fp8_dyn_pot_kernel(
    device const half* X [[buffer(0)]],
    device uchar* Out_u8 [[buffer(1)]],
    device const float* ord_lut_g [[buffer(2)]],
    device const half* amax_h_ptr [[buffer(3)]],
    device float* scale_out_ptr [[buffer(4)]],
    constant int& N [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& sr_mode [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    int idx = int(gid);
    float amax = float(amax_h_ptr[0]);
    float sc = (isfinite(amax) && amax > 1e-8f) ? exp2(ceil(log2(amax / 224.0f))) : 1.0f;
    if (idx == 0) {
        scale_out_ptr[0] = sc;
    }
    if (idx >= N) return;
    float st_tgt = float(X[idx]) / sc;
    int o_new;
    if (sr_mode != 0) {
        uint h = uint(seed_i) ^ (uint(idx) * 73856093u);
        o_new = fp8_sr_ord_o1(st_tgt, -127, 126, rand_u01(h));
    } else {
        o_new = fp8_rtn_ord_o1(st_tgt, -127, 126);
    }
    Out_u8[idx] = uchar(ord_to_f8(char(o_new)));
}

kernel void dequant_fp8_row_scale_f16(
    device const uchar* W_u8 [[buffer(0)]],
    device const half* raw_lut [[buffer(1)]],
    device const char* row_shift [[buffer(2)]],
    device half* Out_f16 [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant float& w_scale [[buffer(6)]],
    constant int& has_rs [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup half shLut[256];
    int ltid = int(tid.y * 64 + tid.x);
    if (ltid < 256) shLut[ltid] = raw_lut[ltid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int r = int(gid.y);
    int c4 = int(gid.x) * 4;
    if (r >= O || c4 >= I) return;
    float sc = (has_rs != 0) ? (w_scale * exp2(float(row_shift[r]))) : w_scale;
    int base = r * I + c4;
    if (c4 + 3 < I && (base & 3) == 0) {
        uchar4 b = *reinterpret_cast<device const uchar4*>(W_u8 + base);
        half4 v = half4(
            half(float(shLut[b.x]) * sc),
            half(float(shLut[b.y]) * sc),
            half(float(shLut[b.z]) * sc),
            half(float(shLut[b.w]) * sc)
        );
        *reinterpret_cast<device half4*>(Out_f16 + base) = v;
    } else {
        for (int k = 0; k < 4 && (c4 + k) < I; ++k) {
            Out_f16[base + k] = half(float(shLut[W_u8[base + k]]) * sc);
        }
    }
}

kernel void simd_fp8_linear_forward_32x32(
    device const half* X [[buffer(0)]],
    device const uchar* W_u8 [[buffer(1)]],
    device const uchar* b_u8 [[buffer(2)]],
    device const half* raw_lut_g [[buffer(3)]],
    device const char* w_row_shift [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant int& B [[buffer(6)]],
    constant int& O [[buffer(7)]],
    constant int& I [[buffer(8)]],
    constant int& has_bias [[buffer(9)]],
    constant float& w_scale [[buffer(10)]],
    constant float& b_scale [[buffer(11)]],
    constant int& has_row_shift [[buffer(12)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int b0 = int(tgid.y * 32);
    const int o0 = int(tgid.x * 32);

    threadgroup half shRawLut[256];
    threadgroup half tileX[32][40];
    threadgroup half tileWT[32][40];
    threadgroup float shOut[32][32];

    shRawLut[lin_t] = raw_lut_g[lin_t];
    shRawLut[lin_t + 128] = raw_lut_g[lin_t + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < I; k0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin_t + m * 128;
            int rr = idx >> 5;
            int cc = idx & 31;
            int gb = b0 + rr;
            int gi = k0 + cc;
            tileX[rr][cc] = (gb < B && gi < I) ? X[gb * I + gi] : half(0.0h);

            // Coalesced load along I: rr=oo (row in O), cc=kk (col in I)
            int go_c = o0 + rr;
            int gk_c = k0 + cc;
            tileWT[cc][rr] = (go_c < O && gk_c < I) ? shRawLut[W_u8[go_c * I + gk_c]] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 x0, x1, w0, w1;
            simdgroup_load(x0, &tileX[sg_r + 0][ks], 40);
            simdgroup_load(x1, &tileX[sg_r + 8][ks], 40);
            simdgroup_load(w0, &tileWT[ks][sg_c + 0], 40);
            simdgroup_load(w1, &tileWT[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(acc00, x0, w0, acc00);
            simdgroup_multiply_accumulate(acc01, x0, w1, acc01);
            simdgroup_multiply_accumulate(acc10, x1, w0, acc10);
            simdgroup_multiply_accumulate(acc11, x1, w1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int idx = lin_t + m * 128;
        int rr = idx >> 5;
        int cc = idx & 31;
        int gb = b0 + rr;
        int go = o0 + cc;
        if (gb < B && go < O) {
            float r_scale = (has_row_shift != 0) ? (w_scale * exp2(float(w_row_shift[go]))) : w_scale;
            float bias_v = (has_bias != 0) ? (float(shRawLut[b_u8[go]]) * b_scale) : 0.0f;
            Out[gb * O + go] = half(shOut[rr][cc] * r_scale + bias_v);
        }
    }
}

kernel void simd_fp8_linear_forward_64x64(
    device const half* X [[buffer(0)]],
    device const uchar* W_u8 [[buffer(1)]],
    device const uchar* b_u8 [[buffer(2)]],
    device const half* raw_lut_g [[buffer(3)]],
    device const char* w_row_shift [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant int& B [[buffer(6)]],
    constant int& O [[buffer(7)]],
    constant int& I [[buffer(8)]],
    constant int& has_bias [[buffer(9)]],
    constant float& w_scale [[buffer(10)]],
    constant float& b_scale [[buffer(11)]],
    constant int& has_row_shift [[buffer(12)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int b0 = int(tgid.y * 64);
    const int o0 = int(tgid.x * 64);

    threadgroup half shRawLut[256];
    threadgroup half tileX[64][40];
    threadgroup half tileWT[32][72];
    threadgroup float shOut[64][64];
    threadgroup float shRowScale[64];
    threadgroup float shBias[64];

    shRawLut[lin_t] = raw_lut_g[lin_t];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lin_t < 64) {
        int go = o0 + lin_t;
        shRowScale[lin_t] = (has_row_shift != 0 && go < O) ? (w_scale * exp2(float(w_row_shift[go]))) : w_scale;
        shBias[lin_t] = (has_bias != 0 && go < O) ? (float(shRawLut[b_u8[go]]) * b_scale) : 0.0f;
    }

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 32;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < I; k0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin_t + m * 256;
            int rr = idx >> 5;
            int cc = idx & 31;
            int gb = b0 + rr;
            int gi = k0 + cc;
            tileX[rr][cc] = (gb < B && gi < I) ? X[gb * I + gi] : half(0.0h);

            int go_c = o0 + rr;
            int gk_c = k0 + cc;
            tileWT[cc][rr] = (go_c < O && gk_c < I) ? shRawLut[W_u8[go_c * I + gk_c]] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 x0, x1, w0, w1, w2, w3;
            simdgroup_load(x0, &tileX[sg_r + 0][ks], 40);
            simdgroup_load(x1, &tileX[sg_r + 8][ks], 40);
            simdgroup_load(w0, &tileWT[ks][sg_c + 0], 72);
            simdgroup_load(w1, &tileWT[ks][sg_c + 8], 72);
            simdgroup_load(w2, &tileWT[ks][sg_c + 16], 72);
            simdgroup_load(w3, &tileWT[ks][sg_c + 24], 72);
            simdgroup_multiply_accumulate(acc00, x0, w0, acc00);
            simdgroup_multiply_accumulate(acc01, x0, w1, acc01);
            simdgroup_multiply_accumulate(acc02, x0, w2, acc02);
            simdgroup_multiply_accumulate(acc03, x0, w3, acc03);
            simdgroup_multiply_accumulate(acc10, x1, w0, acc10);
            simdgroup_multiply_accumulate(acc11, x1, w1, acc11);
            simdgroup_multiply_accumulate(acc12, x1, w2, acc12);
            simdgroup_multiply_accumulate(acc13, x1, w3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 64);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 64);
    simdgroup_store(acc02, &shOut[sg_r + 0][sg_c + 16], 64);
    simdgroup_store(acc03, &shOut[sg_r + 0][sg_c + 24], 64);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 64);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 64);
    simdgroup_store(acc12, &shOut[sg_r + 8][sg_c + 16], 64);
    simdgroup_store(acc13, &shOut[sg_r + 8][sg_c + 24], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        int idx = lin_t + m * 256;
        int rr = idx >> 6;
        int cc = idx & 63;
        int gb = b0 + rr;
        int go = o0 + cc;
        if (gb < B && go < O) {
            Out[gb * O + go] = half(shOut[rr][cc] * shRowScale[cc] + shBias[cc]);
        }
    }
}

kernel void simd_fp8_fused_epilogue_64x64(
    device const half* X [[buffer(0)]],
    device const uchar* W_u8 [[buffer(1)]],
    device const uchar* b_u8 [[buffer(2)]],
    device const half* raw_lut_g [[buffer(3)]],
    device const char* w_row_shift [[buffer(4)]],
    device half* Out [[buffer(5)]],
    device uint* Gate_u32 [[buffer(6)]],
    constant int& B [[buffer(7)]],
    constant int& O [[buffer(8)]],
    constant int& I [[buffer(9)]],
    constant int& O_words [[buffer(10)]],
    constant int& has_bias [[buffer(11)]],
    constant float& w_scale [[buffer(12)]],
    constant float& b_scale [[buffer(13)]],
    constant int& has_row_shift [[buffer(14)]],
    constant int& act_code [[buffer(15)]],
    constant float& leaky_slope [[buffer(16)]],
    constant int& write_gate_u32 [[buffer(17)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int b0 = int(tgid.y * 64);
    const int o0 = int(tgid.x * 64);

    threadgroup half shRawLut[256];
    threadgroup half tileX[64][40];
    threadgroup half tileWT[32][72];
    threadgroup float shOut[64][64];
    threadgroup float shRowScale[64];
    threadgroup float shBias[64];

    shRawLut[lin_t] = raw_lut_g[lin_t];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lin_t < 64) {
        int go = o0 + lin_t;
        shRowScale[lin_t] = (has_row_shift != 0 && go < O) ? (w_scale * exp2(float(w_row_shift[go]))) : w_scale;
        shBias[lin_t] = (has_bias != 0 && go < O) ? (float(shRawLut[b_u8[go]]) * b_scale) : 0.0f;
    }

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 32;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < I; k0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin_t + m * 256;
            int rr = idx >> 5;
            int cc = idx & 31;
            int gb = b0 + rr;
            int gi = k0 + cc;
            tileX[rr][cc] = (gb < B && gi < I) ? X[gb * I + gi] : half(0.0h);

            int go_c = o0 + rr;
            int gk_c = k0 + cc;
            tileWT[cc][rr] = (go_c < O && gk_c < I) ? shRawLut[W_u8[go_c * I + gk_c]] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 x0, x1, w0, w1, w2, w3;
            simdgroup_load(x0, &tileX[sg_r + 0][ks], 40);
            simdgroup_load(x1, &tileX[sg_r + 8][ks], 40);
            simdgroup_load(w0, &tileWT[ks][sg_c + 0], 72);
            simdgroup_load(w1, &tileWT[ks][sg_c + 8], 72);
            simdgroup_load(w2, &tileWT[ks][sg_c + 16], 72);
            simdgroup_load(w3, &tileWT[ks][sg_c + 24], 72);
            simdgroup_multiply_accumulate(acc00, x0, w0, acc00);
            simdgroup_multiply_accumulate(acc01, x0, w1, acc01);
            simdgroup_multiply_accumulate(acc02, x0, w2, acc02);
            simdgroup_multiply_accumulate(acc03, x0, w3, acc03);
            simdgroup_multiply_accumulate(acc10, x1, w0, acc10);
            simdgroup_multiply_accumulate(acc11, x1, w1, acc11);
            simdgroup_multiply_accumulate(acc12, x1, w2, acc12);
            simdgroup_multiply_accumulate(acc13, x1, w3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 64);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 64);
    simdgroup_store(acc02, &shOut[sg_r + 0][sg_c + 16], 64);
    simdgroup_store(acc03, &shOut[sg_r + 0][sg_c + 24], 64);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 64);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 64);
    simdgroup_store(acc12, &shOut[sg_r + 8][sg_c + 16], 64);
    simdgroup_store(acc13, &shOut[sg_r + 8][sg_c + 24], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r_step = 0; r_step < 8; ++r_step) {
        int rr = int(sg_id) + r_step * 8;
        int gb = b0 + rr;
        if (gb >= B) continue;
        for (int half_off = 0; half_off < 64; half_off += 32) {
            int cc = half_off + int(lane_id);
            int go = o0 + cc;
            float z_val = (go < O) ? (shOut[rr][cc] * shRowScale[cc] + shBias[cc]) : 0.0f;
            if (write_gate_u32 != 0 && (o0 + half_off) < O) {
                uint bit_mask = (go < O && z_val > 0.0f) ? (1u << uint(lane_id)) : 0u;
                uint word32 = simd_or(bit_mask);
                if (lane_id == 0) {
                    Gate_u32[gb * O_words + ((o0 + half_off) >> 5)] = word32;
                }
            }
            if (go < O) {
                float y_val = z_val;
                if (act_code == 1) {
                    y_val = (z_val > 0.0f) ? z_val : 0.0f;
                } else if (act_code == 2) {
                    y_val = (z_val > 0.0f) ? z_val : (z_val * leaky_slope);
                }
                Out[gb * O + go] = half(y_val);
            }
        }
    }
}

kernel void simd_fp16_fused_epilogue_64x64(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const half* b_ptr [[buffer(2)]],
    device half* Out [[buffer(3)]],
    device uint* Gate_u32 [[buffer(4)]],
    constant int& B [[buffer(5)]],
    constant int& O [[buffer(6)]],
    constant int& I [[buffer(7)]],
    constant int& O_words [[buffer(8)]],
    constant int& has_bias [[buffer(9)]],
    constant int& act_code [[buffer(10)]],
    constant float& leaky_slope [[buffer(11)]],
    constant int& write_gate_u32 [[buffer(12)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int b0 = int(tgid.y * 64);
    const int o0 = int(tgid.x * 64);

    threadgroup half tileX[64][40];
    threadgroup half tileWT[32][72];
    threadgroup float shOut[64][64];
    threadgroup float shBias[64];

    if (lin_t < 64) {
        int go = o0 + lin_t;
        shBias[lin_t] = (has_bias != 0 && go < O) ? float(b_ptr[go]) : 0.0f;
    }

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 32;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < I; k0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin_t + m * 256;
            int rr = idx >> 5;
            int cc = idx & 31;
            int gb = b0 + rr;
            int gi = k0 + cc;
            tileX[rr][cc] = (gb < B && gi < I) ? X[gb * I + gi] : half(0.0h);

            int go_c = o0 + rr;
            int gk_c = k0 + cc;
            tileWT[cc][rr] = (go_c < O && gk_c < I) ? W[go_c * I + gk_c] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 x0, x1, w0, w1, w2, w3;
            simdgroup_load(x0, &tileX[sg_r + 0][ks], 40);
            simdgroup_load(x1, &tileX[sg_r + 8][ks], 40);
            simdgroup_load(w0, &tileWT[ks][sg_c + 0], 72);
            simdgroup_load(w1, &tileWT[ks][sg_c + 8], 72);
            simdgroup_load(w2, &tileWT[ks][sg_c + 16], 72);
            simdgroup_load(w3, &tileWT[ks][sg_c + 24], 72);
            simdgroup_multiply_accumulate(acc00, x0, w0, acc00);
            simdgroup_multiply_accumulate(acc01, x0, w1, acc01);
            simdgroup_multiply_accumulate(acc02, x0, w2, acc02);
            simdgroup_multiply_accumulate(acc03, x0, w3, acc03);
            simdgroup_multiply_accumulate(acc10, x1, w0, acc10);
            simdgroup_multiply_accumulate(acc11, x1, w1, acc11);
            simdgroup_multiply_accumulate(acc12, x1, w2, acc12);
            simdgroup_multiply_accumulate(acc13, x1, w3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 64);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 64);
    simdgroup_store(acc02, &shOut[sg_r + 0][sg_c + 16], 64);
    simdgroup_store(acc03, &shOut[sg_r + 0][sg_c + 24], 64);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 64);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 64);
    simdgroup_store(acc12, &shOut[sg_r + 8][sg_c + 16], 64);
    simdgroup_store(acc13, &shOut[sg_r + 8][sg_c + 24], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r_step = 0; r_step < 8; ++r_step) {
        int rr = int(sg_id) + r_step * 8;
        int gb = b0 + rr;
        if (gb >= B) continue;
        for (int half_off = 0; half_off < 64; half_off += 32) {
            int cc = half_off + int(lane_id);
            int go = o0 + cc;
            float z_val = (go < O) ? (shOut[rr][cc] + shBias[cc]) : 0.0f;
            if (write_gate_u32 != 0 && (o0 + half_off) < O) {
                uint bit_mask = (go < O && z_val > 0.0f) ? (1u << uint(lane_id)) : 0u;
                uint word32 = simd_or(bit_mask);
                if (lane_id == 0) {
                    Gate_u32[gb * O_words + ((o0 + half_off) >> 5)] = word32;
                }
            }
            if (go < O) {
                float y_val = z_val;
                if (act_code == 1) {
                    y_val = (z_val > 0.0f) ? z_val : 0.0f;
                } else if (act_code == 2) {
                    y_val = (z_val > 0.0f) ? z_val : (z_val * leaky_slope);
                }
                Out[gb * O + go] = half(y_val);
            }
        }
    }
}

kernel void simd_fp16_sr_ulp_32x32(
    device half* W [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const half* X [[buffer(2)]],
    constant int& B [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& ord_min [[buffer(7)]],
    constant int& ord_max [[buffer(8)]],
    constant float& lr_inv_b [[buffer(9)]],
    constant float& w_lim [[buffer(10)]],
    constant float& wd [[buffer(11)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int row_tg = int(tgid.y * 32);
    const int col_tg = int(tgid.x * 32);

    threadgroup half tileET[32][40];
    threadgroup half tileX[32][40];
    threadgroup float shOut[32][32];

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < B; k0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx_e = lin_t + m * 128;
            int kk = idx_e >> 5;
            int oo = idx_e & 31;
            int gb = k0 + kk;
            int go = row_tg + oo;
            tileET[oo][kk] = (gb < B && go < O) ? E[gb * O + go] : half(0.0h);

            int gi = col_tg + oo;
            tileX[kk][oo] = (gb < B && gi < I) ? X[gb * I + gi] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 e0, e1, x0, x1;
            simdgroup_load(e0, &tileET[sg_r + 0][ks], 40);
            simdgroup_load(e1, &tileET[sg_r + 8][ks], 40);
            simdgroup_load(x0, &tileX[ks][sg_c + 0], 40);
            simdgroup_load(x1, &tileX[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(acc00, e0, x0, acc00);
            simdgroup_multiply_accumulate(acc01, e0, x1, acc01);
            simdgroup_multiply_accumulate(acc10, e1, x0, acc10);
            simdgroup_multiply_accumulate(acc11, e1, x1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint seed_base = uint(seed_i);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int idx_t = lin_t + m * 128;
        int rr_l = idx_t >> 5;
        int cc_l = idx_t & 31;
        int rr = row_tg + rr_l;
        int cc = col_tg + cc_l;
        if (rr < O && cc < I) {
            int w_idx = rr * I + cc;
            float w_cur = float(W[w_idx]);
            float w_tgt = clamp(w_cur + lr_inv_b * shOut[rr_l][cc_l] - wd * w_cur, -w_lim, w_lim);
            half q0 = half(w_tgt);
            float v0 = float(q0);
            float diff = w_tgt - v0;
            int o0 = int(f16_to_ord(as_type<short>(q0)));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = clamp(o0 + dir, ord_min, ord_max);
            half q1 = as_type<half>(ord_to_f16(short(o1)));
            float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
            W[w_idx] = as_type<half>(ord_to_f16(o_new));
        }
    }
}

kernel void simd_fp16_sr_ulp_fp8act_32x32(
    device half* W [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const uchar* X_u8 [[buffer(2)]],
    device const half* raw_lut_g [[buffer(3)]],
    constant int& B [[buffer(4)]],
    constant int& O [[buffer(5)]],
    constant int& I [[buffer(6)]],
    constant int& seed_i [[buffer(7)]],
    constant int& ord_min [[buffer(8)]],
    constant int& ord_max [[buffer(9)]],
    constant float& lr_inv_b [[buffer(10)]],
    constant float& w_lim [[buffer(11)]],
    constant float& wd [[buffer(12)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int row_tg = int(tgid.y * 32);
    const int col_tg = int(tgid.x * 32);

    threadgroup half shRawLut[256];
    threadgroup half tileET[32][40];
    threadgroup half tileX[32][40];
    threadgroup float shOut[32][32];

    shRawLut[lin_t] = raw_lut_g[lin_t];
    shRawLut[lin_t + 128] = raw_lut_g[lin_t + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < B; k0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx_e = lin_t + m * 128;
            int kk = idx_e >> 5;
            int oo = idx_e & 31;
            int gb = k0 + kk;
            int go = row_tg + oo;
            tileET[oo][kk] = (gb < B && go < O) ? E[gb * O + go] : half(0.0h);

            int gi = col_tg + oo;
            tileX[kk][oo] = (gb < B && gi < I) ? shRawLut[X_u8[gb * I + gi]] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 e0, e1, x0, x1;
            simdgroup_load(e0, &tileET[sg_r + 0][ks], 40);
            simdgroup_load(e1, &tileET[sg_r + 8][ks], 40);
            simdgroup_load(x0, &tileX[ks][sg_c + 0], 40);
            simdgroup_load(x1, &tileX[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(acc00, e0, x0, acc00);
            simdgroup_multiply_accumulate(acc01, e0, x1, acc01);
            simdgroup_multiply_accumulate(acc10, e1, x0, acc10);
            simdgroup_multiply_accumulate(acc11, e1, x1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint seed_base = uint(seed_i);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int idx_t = lin_t + m * 128;
        int rr_l = idx_t >> 5;
        int cc_l = idx_t & 31;
        int rr = row_tg + rr_l;
        int cc = col_tg + cc_l;
        if (rr < O && cc < I) {
            int w_idx = rr * I + cc;
            float w_cur = float(W[w_idx]);
            float w_tgt = clamp(w_cur + lr_inv_b * shOut[rr_l][cc_l] - wd * w_cur, -w_lim, w_lim);
            half q0 = half(w_tgt);
            float v0 = float(q0);
            float diff = w_tgt - v0;
            int o0 = int(f16_to_ord(as_type<short>(q0)));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = clamp(o0 + dir, ord_min, ord_max);
            half q1 = as_type<half>(ord_to_f16(short(o1)));
            float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
            W[w_idx] = as_type<half>(ord_to_f16(o_new));
        }
    }
}

kernel void simd_fp8_sr_ulp_32x32(
    device char* W_s8 [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const half* X [[buffer(2)]],
    device const float* ord_lut_g [[buffer(3)]],
    device const char* w_row_shift [[buffer(4)]],
    constant int& B [[buffer(5)]],
    constant int& O [[buffer(6)]],
    constant int& I [[buffer(7)]],
    constant int& seed_i [[buffer(8)]],
    constant int& ord_min [[buffer(9)]],
    constant int& ord_max [[buffer(10)]],
    constant float& lr_inv_b [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant float& wd [[buffer(13)]],
    constant int& has_row_shift [[buffer(14)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int row_tg = int(tgid.y * 32);
    const int col_tg = int(tgid.x * 32);

    threadgroup half tileET[32][40];
    threadgroup half tileX[32][40];
    threadgroup float shOut[32][32];

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < B; k0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx_e = lin_t + m * 128;
            int kk = idx_e >> 5;
            int oo = idx_e & 31;
            int gb = k0 + kk;
            int go = row_tg + oo;
            tileET[oo][kk] = (gb < B && go < O) ? E[gb * O + go] : half(0.0h);

            int gi = col_tg + oo;
            tileX[kk][oo] = (gb < B && gi < I) ? X[gb * I + gi] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 e0, e1, x0, x1;
            simdgroup_load(e0, &tileET[sg_r + 0][ks], 40);
            simdgroup_load(e1, &tileET[sg_r + 8][ks], 40);
            simdgroup_load(x0, &tileX[ks][sg_c + 0], 40);
            simdgroup_load(x1, &tileX[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(acc00, e0, x0, acc00);
            simdgroup_multiply_accumulate(acc01, e0, x1, acc01);
            simdgroup_multiply_accumulate(acc10, e1, x0, acc10);
            simdgroup_multiply_accumulate(acc11, e1, x1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint seed_base = uint(seed_i);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int idx_t = lin_t + m * 128;
        int rr_l = idx_t >> 5;
        int cc_l = idx_t & 31;
        int rr = row_tg + rr_l;
        int cc = col_tg + cc_l;
        if (rr < O && cc < I) {
            int w_idx = rr * I + cc;
            float r_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[rr]))) : scale;
            float inv_r_scale = 1.0f / r_scale;
            int o_cur = int(f8_to_ord(W_s8[w_idx]));
            float w_cur = f8_ord_to_f32(o_cur) * r_scale;
            float w_tgt = w_cur + lr_inv_b * shOut[rr_l][cc_l] - wd * w_cur;
            float st_tgt = w_tgt * inv_r_scale;
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
            W_s8[w_idx] = ord_to_f8(char(o_new));
        }
    }
}

kernel void simd_fp8_sr_ulp_fp8act_32x32(
    device char* W_s8 [[buffer(0)]],
    device const half* E [[buffer(1)]],
    device const uchar* X_u8 [[buffer(2)]],
    device const float* ord_lut_g [[buffer(3)]],
    device const half* raw_lut_g [[buffer(4)]],
    device const char* w_row_shift [[buffer(5)]],
    constant int& B [[buffer(6)]],
    constant int& O [[buffer(7)]],
    constant int& I [[buffer(8)]],
    constant int& seed_i [[buffer(9)]],
    constant int& ord_min [[buffer(10)]],
    constant int& ord_max [[buffer(11)]],
    constant float& lr_inv_b [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    constant float& wd [[buffer(14)]],
    constant int& has_row_shift [[buffer(15)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const int lin_t = int(tid.y * 32 + tid.x);
    const int row_tg = int(tgid.y * 32);
    const int col_tg = int(tgid.x * 32);

    threadgroup half shRawLut[256];
    threadgroup half tileET[32][40];
    threadgroup half tileX[32][40];
    threadgroup float shOut[32][32];

    shRawLut[lin_t] = raw_lut_g[lin_t];
    shRawLut[lin_t + 128] = raw_lut_g[lin_t + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < B; k0 += 32) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx_e = lin_t + m * 128;
            int kk = idx_e >> 5;
            int oo = idx_e & 31;
            int gb = k0 + kk;
            int go = row_tg + oo;
            tileET[oo][kk] = (gb < B && go < O) ? E[gb * O + go] : half(0.0h);

            int gi = col_tg + oo;
            tileX[kk][oo] = (gb < B && gi < I) ? shRawLut[X_u8[gb * I + gi]] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 e0, e1, x0, x1;
            simdgroup_load(e0, &tileET[sg_r + 0][ks], 40);
            simdgroup_load(e1, &tileET[sg_r + 8][ks], 40);
            simdgroup_load(x0, &tileX[ks][sg_c + 0], 40);
            simdgroup_load(x1, &tileX[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(acc00, e0, x0, acc00);
            simdgroup_multiply_accumulate(acc01, e0, x1, acc01);
            simdgroup_multiply_accumulate(acc10, e1, x0, acc10);
            simdgroup_multiply_accumulate(acc11, e1, x1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &shOut[sg_r + 0][sg_c + 0], 32);
    simdgroup_store(acc01, &shOut[sg_r + 0][sg_c + 8], 32);
    simdgroup_store(acc10, &shOut[sg_r + 8][sg_c + 0], 32);
    simdgroup_store(acc11, &shOut[sg_r + 8][sg_c + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint seed_base = uint(seed_i);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int idx_t = lin_t + m * 128;
        int rr_l = idx_t >> 5;
        int cc_l = idx_t & 31;
        int rr = row_tg + rr_l;
        int cc = col_tg + cc_l;
        if (rr < O && cc < I) {
            int w_idx = rr * I + cc;
            float r_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[rr]))) : scale;
            float inv_r_scale = 1.0f / r_scale;
            int o_cur = int(f8_to_ord(W_s8[w_idx]));
            float w_cur = f8_ord_to_f32(o_cur) * r_scale;
            float w_tgt = w_cur + lr_inv_b * shOut[rr_l][cc_l] - wd * w_cur;
            float st_tgt = w_tgt * inv_r_scale;
            uint h = seed_base ^ (uint(rr) * 73856093u) ^ (uint(cc) * 19349663u);
            int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
            W_s8[w_idx] = ord_to_f8(char(o_new));
        }
    }
}

inline void fused_row_rms_grad_sr_ulp_fp16_impl(
    device half* W,
    device const half* G_sum,
    int O,
    int I,
    int seed_i,
    int ord_min,
    int ord_max,
    int use_row_rms,
    float lr,
    float inv_b,
    float w_lim,
    float wd,
    float rms_div,
    device half* b_ptr,
    device const half* b_mean,
    int has_bias,
    int b_ord_min,
    int b_ord_max,
    float lr_b,
    float b_lim,
    int seed_b_i,
    float step_cap,
    uint2 tgid,
    uint tid,
    uint sg_id,
    uint lane_id,
    threadgroup float* shSumG,
    threadgroup float* shSumW,
    threadgroup float& shEffLr
) {
    const int r = int(tgid.y);
    if (r >= O) return;

    const int row_off = r * I;
    if (use_row_rms != 0 || step_cap > 0.0f) {
        float lg2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            float g = float(G_sum[row_off + c]) * inv_b;
            float wc = float(W[row_off + c]);
            lg2 = fma(g, g, lg2);
            lw2 = fma(wc, wc, lw2);
        }
        float sg = simd_sum(lg2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumG[sg_id] = sg;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tg = shSumG[0] + shSumG[1] + shSumG[2] + shSumG[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float g_rms = sqrt(tg * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_row_rms != 2) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float eff_lr = lr;
            if (use_row_rms != 0) {
                float target_r = w_rms / rms_div;
                float floor_r = target_r * (1.0f / 5.5f);
                eff_lr = lr * (target_r * rsqrt(fma(g_rms, g_rms, floor_r * floor_r) + 1e-12f));
            }
            if (step_cap > 0.0f) {
                float cur_step_rms = eff_lr * g_rms;
                float max_step_rms = step_cap * w_rms;
                if (cur_step_rms > max_step_rms) {
                    eff_lr *= max_step_rms / max(cur_step_rms, 1e-12f);
                }
            }
            shEffLr = eff_lr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0) shEffLr = lr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float eff_lr_inv_b = shEffLr * inv_b;
    const uint seed_base = uint(seed_i);
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        float w_cur = float(W[idx]);
        float w_tgt = clamp(w_cur + eff_lr_inv_b * float(G_sum[idx]) - wd * w_cur, -w_lim, w_lim);
        half q0 = half(w_tgt);
        float v0 = float(q0);
        float diff = w_tgt - v0;
        int o0 = int(f16_to_ord(as_type<short>(q0)));
        int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
        int o1 = clamp(o0 + dir, ord_min, ord_max);
        half q1 = as_type<half>(ord_to_f16(short(o1)));
        float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
        W[idx] = as_type<half>(ord_to_f16(o_new));
    }

    if (has_bias != 0 && tid == 0) {
        float b_cur = float(b_ptr[r]);
        float b_tgt = clamp(b_cur + lr_b * float(b_mean[r]), -b_lim, b_lim);
        half qb0 = half(b_tgt);
        float vb0 = float(qb0);
        float bdiff = b_tgt - vb0;
        int ob0 = int(f16_to_ord(as_type<short>(qb0)));
        int bdir = (bdiff > 0.0f) ? 1 : ((bdiff < 0.0f) ? -1 : 0);
        int ob1 = clamp(ob0 + bdir, b_ord_min, b_ord_max);
        half qb1 = as_type<half>(ord_to_f16(short(ob1)));
        float bprob = clamp(abs(bdiff) / max(abs(float(qb1) - vb0), 1e-30f), 0.0f, 1.0f);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        short ob_new = short(clamp((rand_u01(hb) < bprob) ? ob1 : ob0, b_ord_min, b_ord_max));
        b_ptr[r] = as_type<half>(ord_to_f16(ob_new));
    }
}

kernel void fused_row_rms_grad_sr_ulp_fp16(
    device half* W [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    constant int& O [[buffer(2)]],
    constant int& I [[buffer(3)]],
    constant int& seed_i [[buffer(4)]],
    constant int& ord_min [[buffer(5)]],
    constant int& ord_max [[buffer(6)]],
    constant int& use_row_rms [[buffer(7)]],
    constant float& lr [[buffer(8)]],
    constant float& inv_b [[buffer(9)]],
    constant float& w_lim [[buffer(10)]],
    constant float& wd [[buffer(11)]],
    constant float& rms_div [[buffer(12)]],
    device half* b_ptr [[buffer(13)]],
    device const half* b_mean [[buffer(14)]],
    constant int& has_bias [[buffer(15)]],
    constant int& b_ord_min [[buffer(16)]],
    constant int& b_ord_max [[buffer(17)]],
    constant float& lr_b [[buffer(18)]],
    constant float& b_lim [[buffer(19)]],
    constant int& seed_b_i [[buffer(20)]],
    constant float& step_cap [[buffer(21)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup float shSumG[4];
    threadgroup float shSumW[4];
    threadgroup float shEffLr;
    fused_row_rms_grad_sr_ulp_fp16_impl(
        W, G_sum, O, I, seed_i, ord_min, ord_max, use_row_rms, lr, inv_b, w_lim, wd, rms_div,
        b_ptr, b_mean, has_bias, b_ord_min, b_ord_max, lr_b, b_lim, seed_b_i, step_cap,
        tgid, tid, sg_id, lane_id, shSumG, shSumW, shEffLr
    );
}

kernel void fused_row_rms_grad_sr_ulp_ptr_fp16(
    device half* W [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    constant int& O [[buffer(2)]],
    constant int& I [[buffer(3)]],
    constant int& seed_i [[buffer(4)]],
    constant int& ord_min [[buffer(5)]],
    constant int& ord_max [[buffer(6)]],
    constant int& use_row_rms [[buffer(7)]],
    constant float& lr [[buffer(8)]],
    device const float* inv_b_ptr [[buffer(9)]],
    constant float& w_lim [[buffer(10)]],
    constant float& wd [[buffer(11)]],
    constant float& rms_div [[buffer(12)]],
    device half* b_ptr [[buffer(13)]],
    device const half* b_mean [[buffer(14)]],
    constant int& has_bias [[buffer(15)]],
    constant int& b_ord_min [[buffer(16)]],
    constant int& b_ord_max [[buffer(17)]],
    constant float& lr_b [[buffer(18)]],
    constant float& b_lim [[buffer(19)]],
    constant int& seed_b_i [[buffer(20)]],
    constant float& step_cap [[buffer(21)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup float shSumG[4];
    threadgroup float shSumW[4];
    threadgroup float shEffLr;
    fused_row_rms_grad_sr_ulp_fp16_impl(
        W, G_sum, O, I, seed_i, ord_min, ord_max, use_row_rms, lr, inv_b_ptr[0], w_lim, wd, rms_div,
        b_ptr, b_mean, has_bias, b_ord_min, b_ord_max, lr_b, b_lim, seed_b_i, step_cap,
        tgid, tid, sg_id, lane_id, shSumG, shSumW, shEffLr
    );
}

inline void fused_row_rms_grad_sr_ulp_fp8_impl(
    device char* W_s8,
    device const half* G_sum,
    device const float* ord_lut_g,
    device const char* w_row_shift,
    int O,
    int I,
    int seed_i,
    int ord_min,
    int ord_max,
    int use_row_rms,
    float lr,
    float inv_b,
    float scale,
    float wd,
    float rms_div,
    device char* b_s8,
    device const half* b_mean,
    int has_bias,
    int b_ord_min,
    int b_ord_max,
    float lr_b,
    float b_scale,
    int seed_b_i,
    int has_row_shift,
    float step_cap,
    uint2 tgid,
    uint tid,
    uint sg_id,
    uint lane_id,
    threadgroup float* shSumG,
    threadgroup float* shSumW,
    threadgroup float& shEffLr
) {
    const int r = int(tgid.y);
    if (r >= O) return;

    const float row_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[r]))) : scale;
    const int row_off = r * I;
    if (use_row_rms != 0 || step_cap > 0.0f) {
        float lg2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            float g = float(G_sum[row_off + c]) * inv_b;
            int o_c = int(f8_to_ord(W_s8[row_off + c]));
            float wc = f8_ord_to_f32(o_c) * row_scale;
            lg2 = fma(g, g, lg2);
            lw2 = fma(wc, wc, lw2);
        }
        float sg = simd_sum(lg2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumG[sg_id] = sg;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tg = shSumG[0] + shSumG[1] + shSumG[2] + shSumG[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float g_rms = sqrt(tg * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_row_rms != 2) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float eff_lr = lr;
            if (use_row_rms != 0) {
                float target_r = w_rms / rms_div;
                float floor_r = target_r * (1.0f / 5.5f);
                eff_lr = lr * (target_r * rsqrt(fma(g_rms, g_rms, floor_r * floor_r) + 1e-12f));
            }
            if (step_cap > 0.0f) {
                float cur_step_rms = eff_lr * g_rms;
                float max_step_rms = step_cap * w_rms;
                if (cur_step_rms > max_step_rms) {
                    eff_lr *= max_step_rms / max(cur_step_rms, 1e-12f);
                }
            }
            shEffLr = eff_lr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0) shEffLr = lr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float eff_lr_inv_b = shEffLr * inv_b;
    const float inv_scale = 1.0f / row_scale;
    const uint seed_base = uint(seed_i);
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        int o_cur = int(f8_to_ord(W_s8[idx]));
        float w_cur = f8_ord_to_f32(o_cur) * row_scale;
        float w_tgt = w_cur + eff_lr_inv_b * float(G_sum[idx]) - wd * w_cur;
        float st_tgt = w_tgt * inv_scale;
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
        W_s8[idx] = ord_to_f8(char(o_new));
    }

    if (has_bias != 0 && tid == 0) {
        int ob_cur = int(f8_to_ord(b_s8[r]));
        float b_cur = f8_ord_to_f32(ob_cur) * b_scale;
        float b_tgt = b_cur + lr_b * float(b_mean[r]);
        float st_b_tgt = b_tgt / b_scale;
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        int ob_new = fp8_sr_ord_o1(st_b_tgt, b_ord_min, b_ord_max, rand_u01(hb));
        b_s8[r] = ord_to_f8(char(ob_new));
    }
}

kernel void fused_row_rms_grad_sr_ulp_fp8(
    device char* W_s8 [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    device const float* ord_lut_g [[buffer(2)]],
    device const char* w_row_shift [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& ord_min [[buffer(7)]],
    constant int& ord_max [[buffer(8)]],
    constant int& use_row_rms [[buffer(9)]],
    constant float& lr [[buffer(10)]],
    constant float& inv_b [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant float& wd [[buffer(13)]],
    constant float& rms_div [[buffer(14)]],
    device char* b_s8 [[buffer(15)]],
    device const half* b_mean [[buffer(16)]],
    constant int& has_bias [[buffer(17)]],
    constant int& b_ord_min [[buffer(18)]],
    constant int& b_ord_max [[buffer(19)]],
    constant float& lr_b [[buffer(20)]],
    constant float& b_scale [[buffer(21)]],
    constant int& seed_b_i [[buffer(22)]],
    constant int& has_row_shift [[buffer(23)]],
    constant float& step_cap [[buffer(24)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup float shSumG[4];
    threadgroup float shSumW[4];
    threadgroup float shEffLr;
    fused_row_rms_grad_sr_ulp_fp8_impl(
        W_s8, G_sum, ord_lut_g, w_row_shift, O, I, seed_i, ord_min, ord_max, use_row_rms, lr,
        inv_b, scale, wd, rms_div, b_s8, b_mean, has_bias, b_ord_min, b_ord_max, lr_b, b_scale,
        seed_b_i, has_row_shift, step_cap, tgid, tid, sg_id, lane_id, shSumG, shSumW, shEffLr
    );
}

kernel void fused_row_rms_grad_sr_ulp_ptr_fp8(
    device char* W_s8 [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    device const float* ord_lut_g [[buffer(2)]],
    device const char* w_row_shift [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& ord_min [[buffer(7)]],
    constant int& ord_max [[buffer(8)]],
    constant int& use_row_rms [[buffer(9)]],
    constant float& lr [[buffer(10)]],
    device const float* inv_b_ptr [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant float& wd [[buffer(13)]],
    constant float& rms_div [[buffer(14)]],
    device char* b_s8 [[buffer(15)]],
    device const half* b_mean [[buffer(16)]],
    constant int& has_bias [[buffer(17)]],
    constant int& b_ord_min [[buffer(18)]],
    constant int& b_ord_max [[buffer(19)]],
    constant float& lr_b [[buffer(20)]],
    constant float& b_scale [[buffer(21)]],
    constant int& seed_b_i [[buffer(22)]],
    constant int& has_row_shift [[buffer(23)]],
    constant float& step_cap [[buffer(24)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup float shSumG[4];
    threadgroup float shSumW[4];
    threadgroup float shEffLr;
    fused_row_rms_grad_sr_ulp_fp8_impl(
        W_s8, G_sum, ord_lut_g, w_row_shift, O, I, seed_i, ord_min, ord_max, use_row_rms, lr,
        inv_b_ptr[0], scale, wd, rms_div, b_s8, b_mean, has_bias, b_ord_min, b_ord_max, lr_b, b_scale,
        seed_b_i, has_row_shift, step_cap, tgid, tid, sg_id, lane_id, shSumG, shSumW, shEffLr
    );
}

kernel void fused_ch_scale_grad_sr_ulp_fp16(
    device half* W [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    device const float* ch_scale [[buffer(2)]],
    constant int& O [[buffer(3)]],
    constant int& I [[buffer(4)]],
    constant int& seed_i [[buffer(5)]],
    constant int& ord_min [[buffer(6)]],
    constant int& ord_max [[buffer(7)]],
    constant int& scale_axis [[buffer(8)]],
    constant float& lr [[buffer(9)]],
    constant float& inv_b [[buffer(10)]],
    constant float& w_lim [[buffer(11)]],
    constant float& wd [[buffer(12)]],
    device half* b_ptr [[buffer(13)]],
    device const half* b_mean [[buffer(14)]],
    constant int& has_bias [[buffer(15)]],
    constant int& b_ord_min [[buffer(16)]],
    constant int& b_ord_max [[buffer(17)]],
    constant float& lr_b [[buffer(18)]],
    constant float& b_lim [[buffer(19)]],
    constant int& seed_b_i [[buffer(20)]],
    constant int& use_fanin_wrms [[buffer(21)]],
    constant float& step_cap [[buffer(22)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;
    const int row_off = r * I;
    const float base_step = lr * inv_b;
    const float row_mult = (scale_axis == 0) ? (base_step * ch_scale[r]) : base_step;
    const uint seed_base = uint(seed_i);

    threadgroup float shSumU[4];
    threadgroup float shSumW[4];
    threadgroup float shAlpha;
    if (step_cap > 0.0f) {
        float lu2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float eff_mult = (scale_axis == 0) ? row_mult : (row_mult * ch_scale[c]);
            float u = eff_mult * float(G_sum[idx]);
            float wc = float(W[idx]);
            lu2 = fma(u, u, lu2);
            lw2 = fma(wc, wc, lw2);
        }
        float su = simd_sum(lu2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumU[sg_id] = su;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tu = shSumU[0] + shSumU[1] + shSumU[2] + shSumU[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float u_rms = sqrt(tu * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_fanin_wrms != 0) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float max_step_rms = step_cap * w_rms;
            shAlpha = (u_rms > max_step_rms) ? (max_step_rms / max(u_rms, 1e-12f)) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0) shAlpha = 1.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float alpha_row = shAlpha;

    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        float eff_mult = ((scale_axis == 0) ? row_mult : (row_mult * ch_scale[c])) * alpha_row;
        float w_cur = float(W[idx]);
        float w_tgt = clamp(w_cur + eff_mult * float(G_sum[idx]) - wd * w_cur, -w_lim, w_lim);
        half q0 = half(w_tgt);
        float v0 = float(q0);
        float diff = w_tgt - v0;
        int o0 = int(f16_to_ord(as_type<short>(q0)));
        int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
        int o1 = clamp(o0 + dir, ord_min, ord_max);
        half q1 = as_type<half>(ord_to_f16(short(o1)));
        float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
        W[idx] = as_type<half>(ord_to_f16(o_new));
    }
    if (has_bias != 0 && tid == 0) {
        float b_cur = float(b_ptr[r]);
        float b_tgt = clamp(b_cur + lr_b * float(b_mean[r]), -b_lim, b_lim);
        half qb0 = half(b_tgt);
        float vb0 = float(qb0);
        float bdiff = b_tgt - vb0;
        int ob0 = int(f16_to_ord(as_type<short>(qb0)));
        int bdir = (bdiff > 0.0f) ? 1 : ((bdiff < 0.0f) ? -1 : 0);
        int ob1 = clamp(ob0 + bdir, b_ord_min, b_ord_max);
        half qb1 = as_type<half>(ord_to_f16(short(ob1)));
        float bprob = clamp(abs(bdiff) / max(abs(float(qb1) - vb0), 1e-30f), 0.0f, 1.0f);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        short ob_new = short(clamp((rand_u01(hb) < bprob) ? ob1 : ob0, b_ord_min, b_ord_max));
        b_ptr[r] = as_type<half>(ord_to_f16(ob_new));
    }
}

kernel void fused_ch_scale_grad_sr_ulp_fp8(
    device char* W_s8 [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    device const float* ord_lut_g [[buffer(2)]],
    device const char* w_row_shift [[buffer(3)]],
    device const float* ch_scale [[buffer(4)]],
    constant int& O [[buffer(5)]],
    constant int& I [[buffer(6)]],
    constant int& seed_i [[buffer(7)]],
    constant int& ord_min [[buffer(8)]],
    constant int& ord_max [[buffer(9)]],
    constant int& scale_axis [[buffer(10)]],
    constant float& lr [[buffer(11)]],
    constant float& inv_b [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    constant float& wd [[buffer(14)]],
    device char* b_s8 [[buffer(15)]],
    device const half* b_mean [[buffer(16)]],
    constant int& has_bias [[buffer(17)]],
    constant int& b_ord_min [[buffer(18)]],
    constant int& b_ord_max [[buffer(19)]],
    constant float& lr_b [[buffer(20)]],
    constant float& b_scale [[buffer(21)]],
    constant int& seed_b_i [[buffer(22)]],
    constant int& has_row_shift [[buffer(23)]],
    constant int& use_fanin_wrms [[buffer(24)]],
    constant float& step_cap [[buffer(25)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;
    const float row_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[r]))) : scale;
    const float inv_scale = 1.0f / row_scale;
    const int row_off = r * I;
    const float base_step = lr * inv_b;
    const float row_mult = (scale_axis == 0) ? (base_step * ch_scale[r]) : base_step;
    const uint seed_base = uint(seed_i);

    threadgroup float shSumU[4];
    threadgroup float shSumW[4];
    threadgroup float shAlpha;
    if (step_cap > 0.0f) {
        float lu2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float eff_mult = (scale_axis == 0) ? row_mult : (row_mult * ch_scale[c]);
            float u = eff_mult * float(G_sum[idx]);
            int o_c = int(f8_to_ord(W_s8[idx]));
            float wc = f8_ord_to_f32(o_c) * row_scale;
            lu2 = fma(u, u, lu2);
            lw2 = fma(wc, wc, lw2);
        }
        float su = simd_sum(lu2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumU[sg_id] = su;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tu = shSumU[0] + shSumU[1] + shSumU[2] + shSumU[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float u_rms = sqrt(tu * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_fanin_wrms != 0) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float max_step_rms = step_cap * w_rms;
            shAlpha = (u_rms > max_step_rms) ? (max_step_rms / max(u_rms, 1e-12f)) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0) shAlpha = 1.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float alpha_row = shAlpha;

    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        float eff_mult = ((scale_axis == 0) ? row_mult : (row_mult * ch_scale[c])) * alpha_row;
        int o_cur = int(f8_to_ord(W_s8[idx]));
        float w_cur = f8_ord_to_f32(o_cur) * row_scale;
        float w_tgt = w_cur + eff_mult * float(G_sum[idx]) - wd * w_cur;
        float st_tgt = w_tgt * inv_scale;
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
        W_s8[idx] = ord_to_f8(char(o_new));
    }
    if (has_bias != 0 && tid == 0) {
        int ob_cur = int(f8_to_ord(b_s8[r]));
        float b_cur = f8_ord_to_f32(ob_cur) * b_scale;
        float b_tgt = b_cur + lr_b * float(b_mean[r]);
        float st_b_tgt = b_tgt / b_scale;
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        int ob_new = fp8_sr_ord_o1(st_b_tgt, b_ord_min, b_ord_max, rand_u01(hb));
        b_s8[r] = ord_to_f8(char(ob_new));
    }
}

inline float bf16_bits_to_f32(short bits) {
    return as_type<float>(uint(as_type<ushort>(bits)) << 16);
}

inline short f32_to_bf16_rne_bits(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return as_type<short>(ushort(0x7FC0u));
    }
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return as_type<short>(ushort(u >> 16));
}

inline short f32_to_bf16_sr_bits(float v, uint h) {
    uint u = as_type<uint>(v);
    uint sign = u & 0x80000000u;
    uint mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) {
        return as_type<short>(ushort(0x7FC0u));
    }
    if (mag == 0x7F800000u) {
        return as_type<short>(ushort((sign | 0x7F800000u) >> 16));
    }
    if (mag >= 0x7F7F0000u) {
        return as_type<short>(ushort((sign | 0x7F7F0000u) >> 16));
    }
    uint r = pcg32(h) & 0xFFFFu;
    uint mag_sr = (mag + r) & 0x7FFF0000u;
    return as_type<short>(ushort((sign | mag_sr) >> 16));
}

kernel void fused_adamw_grad_sr_ulp_fp16(
    device half* W [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    device short* M_bf16 [[buffer(2)]],
    device short* V_bf16 [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& ord_min [[buffer(7)]],
    constant int& ord_max [[buffer(8)]],
    constant float& step_sz [[buffer(9)]],
    constant float& inv_bc2 [[buffer(10)]],
    device const float* inv_b_ptr [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    constant float& w_lim [[buffer(13)]],
    constant float& wd [[buffer(14)]],
    device half* b_ptr [[buffer(15)]],
    device const half* b_mean [[buffer(16)]],
    constant int& has_bias [[buffer(17)]],
    constant int& b_ord_min [[buffer(18)]],
    constant int& b_ord_max [[buffer(19)]],
    constant float& lr_b [[buffer(20)]],
    constant float& b_lim [[buffer(21)]],
    constant int& seed_b_i [[buffer(22)]],
    constant int& use_fanin_wrms [[buffer(23)]],
    constant float& step_cap [[buffer(24)]],
    constant int& mom_sr [[buffer(25)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;
    const float inv_b = inv_b_ptr[0];
    const int row_off = r * I;
    const uint seed_base = uint(seed_i);

    threadgroup float shSumU[4];
    threadgroup float shSumW[4];
    threadgroup float shAlpha;

    if (step_cap > 0.0f) {
        float lu2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float g = float(G_sum[idx]) * inv_b;
            float m_new = fma(0.9f, bf16_bits_to_f32(M_bf16[idx]), 0.1f * g);
            float v_new = fma(0.999f, bf16_bits_to_f32(V_bf16[idx]), 0.001f * (g * g));
            uint hm = (seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u)) ^ 0x9E3779B9u;
            uint hv = (seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u)) ^ 0x5BD1E995u;
            short mb = (mom_sr != 0) ? f32_to_bf16_sr_bits(m_new, hm) : f32_to_bf16_rne_bits(m_new);
            short vb = (mom_sr != 0) ? f32_to_bf16_sr_bits(max(v_new, 0.0f), hv) : f32_to_bf16_rne_bits(v_new);
            M_bf16[idx] = mb;
            V_bf16[idx] = vb;
            float m_dec = bf16_bits_to_f32(mb);
            float v_dec = bf16_bits_to_f32(vb);
            float denom = sqrt(max(v_dec, 0.0f)) * inv_bc2 + eps;
            float u_step = step_sz * (m_dec / denom);
            float wc = float(W[idx]);
            lu2 = fma(u_step, u_step, lu2);
            lw2 = fma(wc, wc, lw2);
        }
        float su = simd_sum(lu2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumU[sg_id] = su;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tu = shSumU[0] + shSumU[1] + shSumU[2] + shSumU[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float u_rms = sqrt(tu * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_fanin_wrms != 0) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float max_step_rms = step_cap * w_rms;
            shAlpha = (u_rms > max_step_rms) ? (max_step_rms / max(u_rms, 1e-12f)) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float step_sz_eff = step_sz * shAlpha;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float m_dec = bf16_bits_to_f32(M_bf16[idx]);
            float v_dec = bf16_bits_to_f32(V_bf16[idx]);
            float denom = sqrt(max(v_dec, 0.0f)) * inv_bc2 + eps;
            float w_cur = float(W[idx]);
            float w_tgt = clamp(w_cur + step_sz_eff * (m_dec / denom) - wd * w_cur, -w_lim, w_lim);
            half q0 = half(w_tgt);
            float v0 = float(q0);
            float diff = w_tgt - v0;
            int o0 = int(f16_to_ord(as_type<short>(q0)));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = clamp(o0 + dir, ord_min, ord_max);
            half q1 = as_type<half>(ord_to_f16(short(o1)));
            float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
            uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
            short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
            W[idx] = as_type<half>(ord_to_f16(o_new));
        }
    } else {
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float g = float(G_sum[idx]) * inv_b;
            float m_new = fma(0.9f, bf16_bits_to_f32(M_bf16[idx]), 0.1f * g);
            float v_new = fma(0.999f, bf16_bits_to_f32(V_bf16[idx]), 0.001f * (g * g));
            uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
            short mb = (mom_sr != 0) ? f32_to_bf16_sr_bits(m_new, h ^ 0x9E3779B9u) : f32_to_bf16_rne_bits(m_new);
            short vb = (mom_sr != 0) ? f32_to_bf16_sr_bits(max(v_new, 0.0f), h ^ 0x5BD1E995u) : f32_to_bf16_rne_bits(v_new);
            M_bf16[idx] = mb;
            V_bf16[idx] = vb;
            float m_dec = bf16_bits_to_f32(mb);
            float v_dec = bf16_bits_to_f32(vb);
            float denom = sqrt(max(v_dec, 0.0f)) * inv_bc2 + eps;
            float w_cur = float(W[idx]);
            float w_tgt = clamp(w_cur + step_sz * (m_dec / denom) - wd * w_cur, -w_lim, w_lim);
            half q0 = half(w_tgt);
            float v0 = float(q0);
            float diff = w_tgt - v0;
            int o0 = int(f16_to_ord(as_type<short>(q0)));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = clamp(o0 + dir, ord_min, ord_max);
            half q1 = as_type<half>(ord_to_f16(short(o1)));
            float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
            short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
            W[idx] = as_type<half>(ord_to_f16(o_new));
        }
    }
    if (has_bias != 0 && tid == 0) {
        float b_cur = float(b_ptr[r]);
        float b_tgt = clamp(b_cur + lr_b * float(b_mean[r]), -b_lim, b_lim);
        half qb0 = half(b_tgt);
        float vb0 = float(qb0);
        float bdiff = b_tgt - vb0;
        int ob0 = int(f16_to_ord(as_type<short>(qb0)));
        int bdir = (bdiff > 0.0f) ? 1 : ((bdiff < 0.0f) ? -1 : 0);
        int ob1 = clamp(ob0 + bdir, b_ord_min, b_ord_max);
        half qb1 = as_type<half>(ord_to_f16(short(ob1)));
        float bprob = clamp(abs(bdiff) / max(abs(float(qb1) - vb0), 1e-30f), 0.0f, 1.0f);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        short ob_new = short(clamp((rand_u01(hb) < bprob) ? ob1 : ob0, b_ord_min, b_ord_max));
        b_ptr[r] = as_type<half>(ord_to_f16(ob_new));
    }
}

kernel void fused_adamw_grad_sr_ulp_fp8(
    device char* W_s8 [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    device const float* ord_lut_g [[buffer(2)]],
    device const char* w_row_shift [[buffer(3)]],
    device short* M_bf16 [[buffer(4)]],
    device short* V_bf16 [[buffer(5)]],
    constant int& O [[buffer(6)]],
    constant int& I [[buffer(7)]],
    constant int& seed_i [[buffer(8)]],
    constant int& ord_min [[buffer(9)]],
    constant int& ord_max [[buffer(10)]],
    constant float& step_sz [[buffer(11)]],
    constant float& inv_bc2 [[buffer(12)]],
    device const float* inv_b_ptr [[buffer(13)]],
    constant float& eps [[buffer(14)]],
    constant float& scale [[buffer(15)]],
    constant float& wd [[buffer(16)]],
    device char* b_s8 [[buffer(17)]],
    device const half* b_mean [[buffer(18)]],
    constant int& has_bias [[buffer(19)]],
    constant int& b_ord_min [[buffer(20)]],
    constant int& b_ord_max [[buffer(21)]],
    constant float& lr_b [[buffer(22)]],
    constant float& b_scale [[buffer(23)]],
    constant int& seed_b_i [[buffer(24)]],
    constant int& has_row_shift [[buffer(25)]],
    constant int& use_fanin_wrms [[buffer(26)]],
    constant float& step_cap [[buffer(27)]],
    constant int& mom_sr [[buffer(28)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;
    const float inv_b = inv_b_ptr[0];
    const float row_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[r]))) : scale;
    const float inv_scale = 1.0f / row_scale;
    const int row_off = r * I;
    const uint seed_base = uint(seed_i);

    threadgroup float shSumU[4];
    threadgroup float shSumW[4];
    threadgroup float shAlpha;

    if (step_cap > 0.0f) {
        float lu2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float g = float(G_sum[idx]) * inv_b;
            float m_new = fma(0.9f, bf16_bits_to_f32(M_bf16[idx]), 0.1f * g);
            float v_new = fma(0.999f, bf16_bits_to_f32(V_bf16[idx]), 0.001f * (g * g));
            uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
            short mb = (mom_sr != 0) ? f32_to_bf16_sr_bits(m_new, h ^ 0x9E3779B9u) : f32_to_bf16_rne_bits(m_new);
            short vb = (mom_sr != 0) ? f32_to_bf16_sr_bits(max(v_new, 0.0f), h ^ 0x5BD1E995u) : f32_to_bf16_rne_bits(v_new);
            M_bf16[idx] = mb;
            V_bf16[idx] = vb;
            float m_dec = bf16_bits_to_f32(mb);
            float v_dec = bf16_bits_to_f32(vb);
            float denom = sqrt(max(v_dec, 0.0f)) * inv_bc2 + eps;
            float u_step = step_sz * (m_dec / denom);
            int o_c = int(f8_to_ord(W_s8[idx]));
            float wc = f8_ord_to_f32(o_c) * row_scale;
            lu2 = fma(u_step, u_step, lu2);
            lw2 = fma(wc, wc, lw2);
        }
        float su = simd_sum(lu2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumU[sg_id] = su;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tu = shSumU[0] + shSumU[1] + shSumU[2] + shSumU[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float u_rms = sqrt(tu * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_fanin_wrms != 0) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float max_step_rms = step_cap * w_rms;
            shAlpha = (u_rms > max_step_rms) ? (max_step_rms / max(u_rms, 1e-12f)) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float step_sz_eff = step_sz * shAlpha;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float m_dec = bf16_bits_to_f32(M_bf16[idx]);
            float v_dec = bf16_bits_to_f32(V_bf16[idx]);
            float denom = sqrt(max(v_dec, 0.0f)) * inv_bc2 + eps;
            int o_cur = int(f8_to_ord(W_s8[idx]));
            float w_cur = f8_ord_to_f32(o_cur) * row_scale;
            float w_tgt = w_cur + step_sz_eff * (m_dec / denom) - wd * w_cur;
            float st_tgt = w_tgt * inv_scale;
            uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
            int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
            W_s8[idx] = ord_to_f8(char(o_new));
        }
    } else {
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float g = float(G_sum[idx]) * inv_b;
            float m_new = fma(0.9f, bf16_bits_to_f32(M_bf16[idx]), 0.1f * g);
            float v_new = fma(0.999f, bf16_bits_to_f32(V_bf16[idx]), 0.001f * (g * g));
            uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
            short mb = (mom_sr != 0) ? f32_to_bf16_sr_bits(m_new, h ^ 0x9E3779B9u) : f32_to_bf16_rne_bits(m_new);
            short vb = (mom_sr != 0) ? f32_to_bf16_sr_bits(max(v_new, 0.0f), h ^ 0x5BD1E995u) : f32_to_bf16_rne_bits(v_new);
            M_bf16[idx] = mb;
            V_bf16[idx] = vb;
            float m_dec = bf16_bits_to_f32(mb);
            float v_dec = bf16_bits_to_f32(vb);
            float denom = sqrt(max(v_dec, 0.0f)) * inv_bc2 + eps;
            int o_cur = int(f8_to_ord(W_s8[idx]));
            float w_cur = f8_ord_to_f32(o_cur) * row_scale;
            float w_tgt = w_cur + step_sz * (m_dec / denom) - wd * w_cur;
            float st_tgt = w_tgt * inv_scale;
            int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
            W_s8[idx] = ord_to_f8(char(o_new));
        }
    }
    if (has_bias != 0 && tid == 0) {
        int ob_cur = int(f8_to_ord(b_s8[r]));
        float b_cur = f8_ord_to_f32(ob_cur) * b_scale;
        float b_tgt = b_cur + lr_b * float(b_mean[r]);
        float st_b_tgt = b_tgt / b_scale;
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        int ob_new = fp8_sr_ord_o1(st_b_tgt, b_ord_min, b_ord_max, rand_u01(hb));
        b_s8[r] = ord_to_f8(char(ob_new));
    }
}

kernel void fused_adamw_grad_sr_ulp_f32mom_fp16(
    device half* W [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    device float* M_f32 [[buffer(2)]],
    device float* V_f32 [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& ord_min [[buffer(7)]],
    constant int& ord_max [[buffer(8)]],
    constant float& step_sz [[buffer(9)]],
    constant float& inv_bc2 [[buffer(10)]],
    device const float* inv_b_ptr [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    constant float& w_lim [[buffer(13)]],
    constant float& wd [[buffer(14)]],
    device half* b_ptr [[buffer(15)]],
    device const half* b_mean [[buffer(16)]],
    constant int& has_bias [[buffer(17)]],
    constant int& b_ord_min [[buffer(18)]],
    constant int& b_ord_max [[buffer(19)]],
    constant float& lr_b [[buffer(20)]],
    constant float& b_lim [[buffer(21)]],
    constant int& seed_b_i [[buffer(22)]],
    constant int& use_fanin_wrms [[buffer(23)]],
    constant float& step_cap [[buffer(24)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;
    const float inv_b = inv_b_ptr[0];
    const int row_off = r * I;
    const uint seed_base = uint(seed_i);

    threadgroup float shSumU[4];
    threadgroup float shSumW[4];
    threadgroup float shAlpha;

    if (step_cap > 0.0f) {
        float lu2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float g = float(G_sum[idx]) * inv_b;
            float m_new = fma(0.9f, M_f32[idx], 0.1f * g);
            float v_new = fma(0.999f, V_f32[idx], 0.001f * (g * g));
            M_f32[idx] = m_new;
            V_f32[idx] = v_new;
            float denom = sqrt(max(v_new, 0.0f)) * inv_bc2 + eps;
            float u_step = step_sz * (m_new / denom);
            float wc = float(W[idx]);
            lu2 = fma(u_step, u_step, lu2);
            lw2 = fma(wc, wc, lw2);
        }
        float su = simd_sum(lu2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumU[sg_id] = su;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tu = shSumU[0] + shSumU[1] + shSumU[2] + shSumU[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float u_rms = sqrt(tu * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_fanin_wrms != 0) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float max_step_rms = step_cap * w_rms;
            shAlpha = (u_rms > max_step_rms) ? (max_step_rms / max(u_rms, 1e-12f)) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float step_sz_eff = step_sz * shAlpha;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float m_dec = M_f32[idx];
            float v_dec = V_f32[idx];
            float denom = sqrt(max(v_dec, 0.0f)) * inv_bc2 + eps;
            float w_cur = float(W[idx]);
            float w_tgt = clamp(w_cur + step_sz_eff * (m_dec / denom) - wd * w_cur, -w_lim, w_lim);
            half q0 = half(w_tgt);
            float v0 = float(q0);
            float diff = w_tgt - v0;
            int o0 = int(f16_to_ord(as_type<short>(q0)));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = clamp(o0 + dir, ord_min, ord_max);
            half q1 = as_type<half>(ord_to_f16(short(o1)));
            float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
            uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
            short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
            W[idx] = as_type<half>(ord_to_f16(o_new));
        }
    } else {
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float g = float(G_sum[idx]) * inv_b;
            float m_new = fma(0.9f, M_f32[idx], 0.1f * g);
            float v_new = fma(0.999f, V_f32[idx], 0.001f * (g * g));
            M_f32[idx] = m_new;
            V_f32[idx] = v_new;
            float denom = sqrt(max(v_new, 0.0f)) * inv_bc2 + eps;
            float w_cur = float(W[idx]);
            float w_tgt = clamp(w_cur + step_sz * (m_new / denom) - wd * w_cur, -w_lim, w_lim);
            half q0 = half(w_tgt);
            float v0 = float(q0);
            float diff = w_tgt - v0;
            int o0 = int(f16_to_ord(as_type<short>(q0)));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = clamp(o0 + dir, ord_min, ord_max);
            half q1 = as_type<half>(ord_to_f16(short(o1)));
            float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
            uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
            short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
            W[idx] = as_type<half>(ord_to_f16(o_new));
        }
    }
    if (has_bias != 0 && tid == 0) {
        float b_cur = float(b_ptr[r]);
        float b_tgt = clamp(b_cur + lr_b * float(b_mean[r]), -b_lim, b_lim);
        half qb0 = half(b_tgt);
        float vb0 = float(qb0);
        float bdiff = b_tgt - vb0;
        int ob0 = int(f16_to_ord(as_type<short>(qb0)));
        int bdir = (bdiff > 0.0f) ? 1 : ((bdiff < 0.0f) ? -1 : 0);
        int ob1 = clamp(ob0 + bdir, b_ord_min, b_ord_max);
        half qb1 = as_type<half>(ord_to_f16(short(ob1)));
        float bprob = clamp(abs(bdiff) / max(abs(float(qb1) - vb0), 1e-30f), 0.0f, 1.0f);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        short ob_new = short(clamp((rand_u01(hb) < bprob) ? ob1 : ob0, b_ord_min, b_ord_max));
        b_ptr[r] = as_type<half>(ord_to_f16(ob_new));
    }
}

kernel void fused_adamw_grad_sr_ulp_f32mom_fp8(
    device char* W_s8 [[buffer(0)]],
    device const half* G_sum [[buffer(1)]],
    device const float* ord_lut_g [[buffer(2)]],
    device const char* w_row_shift [[buffer(3)]],
    device float* M_f32 [[buffer(4)]],
    device float* V_f32 [[buffer(5)]],
    constant int& O [[buffer(6)]],
    constant int& I [[buffer(7)]],
    constant int& seed_i [[buffer(8)]],
    constant int& ord_min [[buffer(9)]],
    constant int& ord_max [[buffer(10)]],
    constant float& step_sz [[buffer(11)]],
    constant float& inv_bc2 [[buffer(12)]],
    device const float* inv_b_ptr [[buffer(13)]],
    constant float& eps [[buffer(14)]],
    constant float& scale [[buffer(15)]],
    constant float& wd [[buffer(16)]],
    device char* b_s8 [[buffer(17)]],
    device const half* b_mean [[buffer(18)]],
    constant int& has_bias [[buffer(19)]],
    constant int& b_ord_min [[buffer(20)]],
    constant int& b_ord_max [[buffer(21)]],
    constant float& lr_b [[buffer(22)]],
    constant float& b_scale [[buffer(23)]],
    constant int& seed_b_i [[buffer(24)]],
    constant int& has_row_shift [[buffer(25)]],
    constant int& use_fanin_wrms [[buffer(26)]],
    constant float& step_cap [[buffer(27)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;
    const float inv_b = inv_b_ptr[0];
    const float row_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[r]))) : scale;
    const float inv_scale = 1.0f / row_scale;
    const int row_off = r * I;
    const uint seed_base = uint(seed_i);

    threadgroup float shSumU[4];
    threadgroup float shSumW[4];
    threadgroup float shAlpha;

    if (step_cap > 0.0f) {
        float lu2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float g = float(G_sum[idx]) * inv_b;
            float m_new = fma(0.9f, M_f32[idx], 0.1f * g);
            float v_new = fma(0.999f, V_f32[idx], 0.001f * (g * g));
            M_f32[idx] = m_new;
            V_f32[idx] = v_new;
            float denom = sqrt(max(v_new, 0.0f)) * inv_bc2 + eps;
            float u_step = step_sz * (m_new / denom);
            int o_c = int(f8_to_ord(W_s8[idx]));
            float wc = f8_ord_to_f32(o_c) * row_scale;
            lu2 = fma(u_step, u_step, lu2);
            lw2 = fma(wc, wc, lw2);
        }
        float su = simd_sum(lu2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumU[sg_id] = su;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tu = shSumU[0] + shSumU[1] + shSumU[2] + shSumU[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float u_rms = sqrt(tu * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_fanin_wrms != 0) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float max_step_rms = step_cap * w_rms;
            shAlpha = (u_rms > max_step_rms) ? (max_step_rms / max(u_rms, 1e-12f)) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float step_sz_eff = step_sz * shAlpha;
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float m_dec = M_f32[idx];
            float v_dec = V_f32[idx];
            float denom = sqrt(max(v_dec, 0.0f)) * inv_bc2 + eps;
            int o_cur = int(f8_to_ord(W_s8[idx]));
            float w_cur = f8_ord_to_f32(o_cur) * row_scale;
            float w_tgt = w_cur + step_sz_eff * (m_dec / denom) - wd * w_cur;
            float st_tgt = w_tgt * inv_scale;
            uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
            int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
            W_s8[idx] = ord_to_f8(char(o_new));
        }
    } else {
        for (int c = int(tid); c < I; c += 128) {
            int idx = row_off + c;
            float g = float(G_sum[idx]) * inv_b;
            float m_new = fma(0.9f, M_f32[idx], 0.1f * g);
            float v_new = fma(0.999f, V_f32[idx], 0.001f * (g * g));
            M_f32[idx] = m_new;
            V_f32[idx] = v_new;
            float denom = sqrt(max(v_new, 0.0f)) * inv_bc2 + eps;
            int o_cur = int(f8_to_ord(W_s8[idx]));
            float w_cur = f8_ord_to_f32(o_cur) * row_scale;
            float w_tgt = w_cur + step_sz * (m_new / denom) - wd * w_cur;
            float st_tgt = w_tgt * inv_scale;
            uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
            int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
            W_s8[idx] = ord_to_f8(char(o_new));
        }
    }
    if (has_bias != 0 && tid == 0) {
        int ob_cur = int(f8_to_ord(b_s8[r]));
        float b_cur = f8_ord_to_f32(ob_cur) * b_scale;
        float b_tgt = b_cur + lr_b * float(b_mean[r]);
        float st_b_tgt = b_tgt / b_scale;
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        int ob_new = fp8_sr_ord_o1(st_b_tgt, b_ord_min, b_ord_max, rand_u01(hb));
        b_s8[r] = ord_to_f8(char(ob_new));
    }
}

kernel void fused_row_rms_grad_sr_ulp_fp32(
    device int* W_s32 [[buffer(0)]],
    device const float* G_sum [[buffer(1)]],
    constant int& O [[buffer(2)]],
    constant int& I [[buffer(3)]],
    constant int& seed_i [[buffer(4)]],
    constant int& ord_min [[buffer(5)]],
    constant int& ord_max [[buffer(6)]],
    constant int& use_row_rms [[buffer(7)]],
    constant float& lr [[buffer(8)]],
    constant float& inv_b [[buffer(9)]],
    constant float& w_lim [[buffer(10)]],
    constant float& wd [[buffer(11)]],
    constant float& rms_div [[buffer(12)]],
    device int* b_s32 [[buffer(13)]],
    device const float* b_mean [[buffer(14)]],
    constant int& has_bias [[buffer(15)]],
    constant int& b_ord_min [[buffer(16)]],
    constant int& b_ord_max [[buffer(17)]],
    constant float& lr_b [[buffer(18)]],
    constant float& b_lim [[buffer(19)]],
    constant float& step_cap [[buffer(20)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;

    threadgroup float shSumG[4];
    threadgroup float shSumW[4];
    threadgroup float shEffLr;

    const int row_off = r * I;
    if (use_row_rms != 0 || step_cap > 0.0f) {
        float lg2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            float g = G_sum[row_off + c] * inv_b;
            float wc = as_type<float>(W_s32[row_off + c]);
            lg2 = fma(g, g, lg2);
            lw2 = fma(wc, wc, lw2);
        }
        float sg = simd_sum(lg2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumG[sg_id] = sg;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tg = shSumG[0] + shSumG[1] + shSumG[2] + shSumG[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float g_rms = sqrt(tg * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_row_rms != 2) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float eff_lr = lr;
            if (use_row_rms != 0) {
                float target_r = w_rms / rms_div;
                float floor_r = target_r * (1.0f / 5.5f);
                eff_lr = lr * (target_r * rsqrt(fma(g_rms, g_rms, floor_r * floor_r) + 1e-12f));
            }
            if (step_cap > 0.0f) {
                float cur_step_rms = eff_lr * g_rms;
                float max_step_rms = step_cap * w_rms;
                if (cur_step_rms > max_step_rms) {
                    eff_lr *= max_step_rms / max(cur_step_rms, 1e-12f);
                }
            }
            shEffLr = eff_lr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0) shEffLr = lr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float eff_lr_inv_b = shEffLr * inv_b;
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        float w_cur = as_type<float>(W_s32[idx]);
        float w_tgt = clamp(w_cur + eff_lr_inv_b * G_sum[idx] - wd * w_cur, -w_lim, w_lim);
        int o_new = clamp(f32_to_ord(as_type<int>(w_tgt)), ord_min, ord_max);
        W_s32[idx] = ord_to_f32(o_new);
    }

    if (has_bias != 0 && tid == 0) {
        float b_cur = as_type<float>(b_s32[r]);
        float b_tgt = clamp(b_cur + lr_b * b_mean[r], -b_lim, b_lim);
        int ob_new = clamp(f32_to_ord(as_type<int>(b_tgt)), b_ord_min, b_ord_max);
        b_s32[r] = ord_to_f32(ob_new);
    }
}

kernel void fused_bias_fp32_sr_ulp(
    device int* b_s32 [[buffer(0)]],
    device const float* E [[buffer(1)]],
    constant int& B [[buffer(2)]],
    constant int& O [[buffer(3)]],
    constant int& ord_min [[buffer(4)]],
    constant int& ord_max [[buffer(5)]],
    constant float& lr_inv_b [[buffer(6)]],
    constant float& b_lim [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    int row = int(gid);
    if (row >= O) return;
    float acc = 0.0f;
    for (int k = 0; k < B; ++k) {
        acc += E[k * O + row];
    }
    float b_cur = as_type<float>(b_s32[row]);
    float b_tgt = clamp(b_cur + lr_inv_b * acc, -b_lim, b_lim);
    int o_new = clamp(f32_to_ord(as_type<int>(b_tgt)), ord_min, ord_max);
    b_s32[row] = ord_to_f32(o_new);
}

// -----------------------------------------------------------------------------
// 9. SIMDGroup Zero-State Newton-Schulz Orthogonalization + Fused Ortho SR-ULP
// -----------------------------------------------------------------------------
kernel void simd_ns_ortho_inplace_small32(
    device half* X_io [[buffer(0)]],
    constant int& M [[buffer(1)]],
    constant int& N [[buffer(2)]],
    constant int& ns_steps [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int lin = int(tid.y * 32 + tid.x);
    threadgroup float shNorm[4];
    threadgroup half shA[32][40];
    threadgroup half shB[32][40];
    threadgroup half tileX[32][40];
    threadgroup half tileXT[32][40];
    threadgroup float shOut[32][32];

    float sq = 0.0f;
    const int tot = M * N;
    for (int i = lin; i < tot; i += 128) {
        float v = float(X_io[i]);
        sq = fma(v, v, sq);
    }
    float s_sq = simd_sum(sq);
    if (lane_id == 0) shNorm[sg_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_nrm = rsqrt(shNorm[0] + shNorm[1] + shNorm[2] + shNorm[3] + 1e-12f);
    for (int i = lin; i < tot; i += 128) {
        X_io[i] = half(float(X_io[i]) * inv_nrm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;

    for (int step = 0; step < ns_steps; ++step) {
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k0 = 0; k0 < N; k0 += 32) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx = lin + m * 128;
                int rr = idx >> 5, cc = idx & 31;
                half xv = (rr < M && (k0 + cc) < N) ? X_io[rr * N + k0 + cc] : half(0.0h);
                tileX[rr][cc] = xv;
                tileXT[cc][rr] = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_half8x8 x0, x1, xt0, xt1;
                simdgroup_load(x0, &tileX[sg_r][ks], 40);
                simdgroup_load(x1, &tileX[sg_r + 8][ks], 40);
                simdgroup_load(xt0, &tileXT[ks][sg_c], 40);
                simdgroup_load(xt1, &tileXT[ks][sg_c + 8], 40);
                simdgroup_multiply_accumulate(a00, x0, xt0, a00);
                simdgroup_multiply_accumulate(a01, x0, xt1, a01);
                simdgroup_multiply_accumulate(a10, x1, xt0, a10);
                simdgroup_multiply_accumulate(a11, x1, xt1, a11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(a00, &shOut[sg_r][sg_c], 32);
        simdgroup_store(a01, &shOut[sg_r][sg_c + 8], 32);
        simdgroup_store(a10, &shOut[sg_r + 8][sg_c], 32);
        simdgroup_store(a11, &shOut[sg_r + 8][sg_c + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin + m * 128;
            int rr = idx >> 5, cc = idx & 31;
            shA[rr][cc] = half(shOut[rr][cc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 b00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 b01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 b10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 b11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 p0, p1, q0, q1;
            simdgroup_load(p0, &shA[sg_r][ks], 40);
            simdgroup_load(p1, &shA[sg_r + 8][ks], 40);
            simdgroup_load(q0, &shA[ks][sg_c], 40);
            simdgroup_load(q1, &shA[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(b00, p0, q0, b00);
            simdgroup_multiply_accumulate(b01, p0, q1, b01);
            simdgroup_multiply_accumulate(b10, p1, q0, b10);
            simdgroup_multiply_accumulate(b11, p1, q1, b11);
        }
        simdgroup_store(b00, &shOut[sg_r][sg_c], 32);
        simdgroup_store(b01, &shOut[sg_r][sg_c + 8], 32);
        simdgroup_store(b10, &shOut[sg_r + 8][sg_c], 32);
        simdgroup_store(b11, &shOut[sg_r + 8][sg_c + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin + m * 128;
            int rr = idx >> 5, cc = idx & 31;
            float diag = (rr == cc && rr < M) ? 3.4445f : 0.0f;
            shB[rr][cc] = half(diag - 4.7750f * float(shA[rr][cc]) + 2.0315f * shOut[rr][cc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int c0 = 0; c0 < N; c0 += 32) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx = lin + m * 128;
                int rr = idx >> 5, cc = idx & 31;
                tileX[rr][cc] = (rr < M && (c0 + cc) < N) ? X_io[rr * N + c0 + cc] : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_half8x8 bl0, bl1, xr0, xr1;
                simdgroup_load(bl0, &shB[sg_r][ks], 40);
                simdgroup_load(bl1, &shB[sg_r + 8][ks], 40);
                simdgroup_load(xr0, &tileX[ks][sg_c], 40);
                simdgroup_load(xr1, &tileX[ks][sg_c + 8], 40);
                simdgroup_multiply_accumulate(u00, bl0, xr0, u00);
                simdgroup_multiply_accumulate(u01, bl0, xr1, u01);
                simdgroup_multiply_accumulate(u10, bl1, xr0, u10);
                simdgroup_multiply_accumulate(u11, bl1, xr1, u11);
            }
            simdgroup_store(u00, &shOut[sg_r][sg_c], 32);
            simdgroup_store(u01, &shOut[sg_r][sg_c + 8], 32);
            simdgroup_store(u10, &shOut[sg_r + 8][sg_c], 32);
            simdgroup_store(u11, &shOut[sg_r + 8][sg_c + 8], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx = lin + m * 128;
                int rr = idx >> 5, cc = idx & 31;
                if (rr < M && (c0 + cc) < N) X_io[rr * N + c0 + cc] = half(shOut[rr][cc]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void simd_ns_ortho_inplace_small64(
    device half* X_io [[buffer(0)]],
    constant int& M [[buffer(1)]],
    constant int& N [[buffer(2)]],
    constant int& ns_steps [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int lin = int(tid.y * 32 + tid.x);
    threadgroup float shNorm[4];
    threadgroup half shA[64][72];
    threadgroup half shB[64][72];
    threadgroup half tile0[32][40];
    threadgroup half tile1[32][40];
    threadgroup float shOut[32][32];

    float sq = 0.0f;
    const int tot = M * N;
    for (int i = lin; i < tot; i += 128) {
        float v = float(X_io[i]);
        sq = fma(v, v, sq);
    }
    float s_sq = simd_sum(sq);
    if (lane_id == 0) shNorm[sg_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_nrm = rsqrt(shNorm[0] + shNorm[1] + shNorm[2] + shNorm[3] + 1e-12f);
    for (int i = lin; i < tot; i += 128) {
        X_io[i] = half(float(X_io[i]) * inv_nrm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;

    for (int step = 0; step < ns_steps; ++step) {
        // 1. A = X @ X^T (64x64) in four 32x32 quadrants
        for (int qr = 0; qr < 64; qr += 32) {
            for (int qc = 0; qc < 64; qc += 32) {
                simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int k0 = 0; k0 < N; k0 += 32) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        int idx = lin + m * 128;
                        int rr = idx >> 5, cc = idx & 31;
                        int gr = qr + rr, gc_r = qc + rr, gk = k0 + cc;
                        tile0[rr][cc] = (gr < M && gk < N) ? X_io[gr * N + gk] : half(0.0h);
                        tile1[cc][rr] = (gc_r < M && gk < N) ? X_io[gc_r * N + gk] : half(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 8) {
                        simdgroup_half8x8 x0, x1, xt0, xt1;
                        simdgroup_load(x0, &tile0[sg_r][ks], 40);
                        simdgroup_load(x1, &tile0[sg_r + 8][ks], 40);
                        simdgroup_load(xt0, &tile1[ks][sg_c], 40);
                        simdgroup_load(xt1, &tile1[ks][sg_c + 8], 40);
                        simdgroup_multiply_accumulate(a00, x0, xt0, a00);
                        simdgroup_multiply_accumulate(a01, x0, xt1, a01);
                        simdgroup_multiply_accumulate(a10, x1, xt0, a10);
                        simdgroup_multiply_accumulate(a11, x1, xt1, a11);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                simdgroup_store(a00, &shOut[sg_r][sg_c], 32);
                simdgroup_store(a01, &shOut[sg_r][sg_c + 8], 32);
                simdgroup_store(a10, &shOut[sg_r + 8][sg_c], 32);
                simdgroup_store(a11, &shOut[sg_r + 8][sg_c + 8], 32);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx = lin + m * 128;
                    int rr = idx >> 5, cc = idx & 31;
                    shA[qr + rr][qc + cc] = half(shOut[rr][cc]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 2. B = 3.4445*I - 4.7750*A + 2.0315*(A @ A) in four 32x32 quadrants
        for (int qr = 0; qr < 64; qr += 32) {
            for (int qc = 0; qc < 64; qc += 32) {
                simdgroup_float8x8 b00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 b01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 b10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 b11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int k0 = 0; k0 < 64; k0 += 32) {
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 8) {
                        simdgroup_half8x8 p0, p1, q0, q1;
                        simdgroup_load(p0, &shA[qr + sg_r][k0 + ks], 72);
                        simdgroup_load(p1, &shA[qr + sg_r + 8][k0 + ks], 72);
                        simdgroup_load(q0, &shA[k0 + ks][qc + sg_c], 72);
                        simdgroup_load(q1, &shA[k0 + ks][qc + sg_c + 8], 72);
                        simdgroup_multiply_accumulate(b00, p0, q0, b00);
                        simdgroup_multiply_accumulate(b01, p0, q1, b01);
                        simdgroup_multiply_accumulate(b10, p1, q0, b10);
                        simdgroup_multiply_accumulate(b11, p1, q1, b11);
                    }
                }
                simdgroup_store(b00, &shOut[sg_r][sg_c], 32);
                simdgroup_store(b01, &shOut[sg_r][sg_c + 8], 32);
                simdgroup_store(b10, &shOut[sg_r + 8][sg_c], 32);
                simdgroup_store(b11, &shOut[sg_r + 8][sg_c + 8], 32);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx = lin + m * 128;
                    int rr = idx >> 5, cc = idx & 31;
                    int gr = qr + rr, gc = qc + cc;
                    float diag = (gr == gc && gr < M) ? 3.4445f : 0.0f;
                    shB[gr][gc] = half(diag - 4.7750f * float(shA[gr][gc]) + 2.0315f * shOut[rr][cc]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 3. X_new = B @ X tiled across columns c0 = 0, 32, ...
        for (int c0 = 0; c0 < N; c0 += 32) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx = lin + m * 128;
                int rr = idx >> 5, cc = idx & 31;
                int gc = c0 + cc;
                tile0[rr][cc] = (rr < M && gc < N) ? X_io[rr * N + gc] : half(0.0h);
                tile1[rr][cc] = ((rr + 32) < M && gc < N) ? X_io[(rr + 32) * N + gc] : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int qr = 0; qr < 64; qr += 32) {
                simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (int ks = 0; ks < 32; ks += 8) {
                    simdgroup_half8x8 bl0, bl1, xr0, xr1;
                    simdgroup_load(bl0, &shB[qr + sg_r][ks], 72);
                    simdgroup_load(bl1, &shB[qr + sg_r + 8][ks], 72);
                    simdgroup_load(xr0, &tile0[ks][sg_c], 40);
                    simdgroup_load(xr1, &tile0[ks][sg_c + 8], 40);
                    simdgroup_multiply_accumulate(u00, bl0, xr0, u00);
                    simdgroup_multiply_accumulate(u01, bl0, xr1, u01);
                    simdgroup_multiply_accumulate(u10, bl1, xr0, u10);
                    simdgroup_multiply_accumulate(u11, bl1, xr1, u11);
                }
                #pragma unroll
                for (int ks = 0; ks < 32; ks += 8) {
                    simdgroup_half8x8 bl0, bl1, xr0, xr1;
                    simdgroup_load(bl0, &shB[qr + sg_r][32 + ks], 72);
                    simdgroup_load(bl1, &shB[qr + sg_r + 8][32 + ks], 72);
                    simdgroup_load(xr0, &tile1[ks][sg_c], 40);
                    simdgroup_load(xr1, &tile1[ks][sg_c + 8], 40);
                    simdgroup_multiply_accumulate(u00, bl0, xr0, u00);
                    simdgroup_multiply_accumulate(u01, bl0, xr1, u01);
                    simdgroup_multiply_accumulate(u10, bl1, xr0, u10);
                    simdgroup_multiply_accumulate(u11, bl1, xr1, u11);
                }
                simdgroup_store(u00, &shOut[sg_r][sg_c], 32);
                simdgroup_store(u01, &shOut[sg_r][sg_c + 8], 32);
                simdgroup_store(u10, &shOut[sg_r + 8][sg_c], 32);
                simdgroup_store(u11, &shOut[sg_r + 8][sg_c + 8], 32);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx = lin + m * 128;
                    int rr = idx >> 5, cc = idx & 31;
                    int gr = qr + rr, gc = c0 + cc;
                    if (gr < M && gc < N) X_io[gr * N + gc] = half(shOut[rr][cc]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void fused_ortho_sr_ulp_fp16(
    device half* W [[buffer(0)]],
    device const half* Ortho [[buffer(1)]],
    constant int& O [[buffer(2)]],
    constant int& I [[buffer(3)]],
    constant int& seed_i [[buffer(4)]],
    constant int& ord_min [[buffer(5)]],
    constant int& ord_max [[buffer(6)]],
    constant float& eff_lr [[buffer(7)]],
    constant float& w_lim [[buffer(8)]],
    constant float& wd [[buffer(9)]],
    device half* b_ptr [[buffer(10)]],
    device const half* b_step [[buffer(11)]],
    constant int& has_bias [[buffer(12)]],
    constant int& b_ord_min [[buffer(13)]],
    constant int& b_ord_max [[buffer(14)]],
    constant float& lr_b [[buffer(15)]],
    constant float& b_lim [[buffer(16)]],
    constant int& seed_b_i [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;
    const int row_off = r * I;
    const uint seed_base = uint(seed_i);
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        float w_cur = float(W[idx]);
        float w_tgt = clamp(w_cur + eff_lr * float(Ortho[idx]) - wd * w_cur, -w_lim, w_lim);
        half q0 = half(w_tgt);
        float v0 = float(q0);
        float diff = w_tgt - v0;
        int o0 = int(f16_to_ord(as_type<short>(q0)));
        int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
        int o1 = clamp(o0 + dir, ord_min, ord_max);
        half q1 = as_type<half>(ord_to_f16(short(o1)));
        float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
        W[idx] = as_type<half>(ord_to_f16(o_new));
    }
    if (has_bias != 0 && tid == 0) {
        float b_cur = float(b_ptr[r]);
        float b_tgt = clamp(b_cur + lr_b * float(b_step[r]), -b_lim, b_lim);
        half qb0 = half(b_tgt);
        float vb0 = float(qb0);
        float bdiff = b_tgt - vb0;
        int ob0 = int(f16_to_ord(as_type<short>(qb0)));
        int bdir = (bdiff > 0.0f) ? 1 : ((bdiff < 0.0f) ? -1 : 0);
        int ob1 = clamp(ob0 + bdir, b_ord_min, b_ord_max);
        half qb1 = as_type<half>(ord_to_f16(short(ob1)));
        float bprob = clamp(abs(bdiff) / max(abs(float(qb1) - vb0), 1e-30f), 0.0f, 1.0f);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        short ob_new = short(clamp((rand_u01(hb) < bprob) ? ob1 : ob0, b_ord_min, b_ord_max));
        b_ptr[r] = as_type<half>(ord_to_f16(ob_new));
    }
}

kernel void fused_ortho_sr_ulp_fp8(
    device char* W_s8 [[buffer(0)]],
    device const half* Ortho [[buffer(1)]],
    device const float* ord_lut_g [[buffer(2)]],
    device const char* w_row_shift [[buffer(3)]],
    constant int& O [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& seed_i [[buffer(6)]],
    constant int& ord_min [[buffer(7)]],
    constant int& ord_max [[buffer(8)]],
    constant float& eff_lr [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant float& wd [[buffer(11)]],
    device char* b_s8 [[buffer(12)]],
    device const half* b_step [[buffer(13)]],
    constant int& has_bias [[buffer(14)]],
    constant int& b_ord_min [[buffer(15)]],
    constant int& b_ord_max [[buffer(16)]],
    constant float& lr_b [[buffer(17)]],
    constant float& b_scale [[buffer(18)]],
    constant int& seed_b_i [[buffer(19)]],
    constant int& has_row_shift [[buffer(20)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;

    const int row_off = r * I;
    const float row_scale = (has_row_shift != 0) ? (scale * exp2(float(w_row_shift[r]))) : scale;
    const float inv_scale = 1.0f / row_scale;
    const float row_eff_lr = (has_row_shift != 0)
        ? min(eff_lr, 0.12f * row_scale * 448.0f * sqrt(float(max(O, I))))
        : eff_lr;
    const uint seed_base = uint(seed_i);
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        int o_cur = int(f8_to_ord(W_s8[idx]));
        float w_cur = f8_ord_to_f32(o_cur) * row_scale;
        float w_tgt = w_cur + row_eff_lr * float(Ortho[idx]) - wd * w_cur;
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        int o_new = fp8_sr_ord_o1(w_tgt * inv_scale, ord_min, ord_max, rand_u01(h));
        W_s8[idx] = ord_to_f8(char(o_new));
    }
    if (has_bias != 0 && tid == 0) {
        int ob_cur = int(f8_to_ord(b_s8[r]));
        float b_cur = f8_ord_to_f32(ob_cur) * b_scale;
        float b_tgt = b_cur + lr_b * float(b_step[r]);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        int ob_new = fp8_sr_ord_o1(b_tgt / b_scale, b_ord_min, b_ord_max, rand_u01(hb));
        b_s8[r] = ord_to_f8(char(ob_new));
    }
}

kernel void fused_ortho_sr_ulp_fp32(
    device int* W_s32 [[buffer(0)]],
    device const float* Ortho [[buffer(1)]],
    constant int& O [[buffer(2)]],
    constant int& I [[buffer(3)]],
    constant int& ord_min [[buffer(4)]],
    constant int& ord_max [[buffer(5)]],
    constant float& eff_lr [[buffer(6)]],
    constant float& w_lim [[buffer(7)]],
    constant float& wd [[buffer(8)]],
    device int* b_s32 [[buffer(9)]],
    device const float* b_step [[buffer(10)]],
    constant int& has_bias [[buffer(11)]],
    constant int& b_ord_min [[buffer(12)]],
    constant int& b_ord_max [[buffer(13)]],
    constant float& lr_b [[buffer(14)]],
    constant float& b_lim [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int r = int(tgid.y);
    if (r >= O) return;
    const int row_off = r * I;
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        float w_cur = as_type<float>(W_s32[idx]);
        float w_tgt = clamp(w_cur + eff_lr * Ortho[idx] - wd * w_cur, -w_lim, w_lim);
        int o_new = clamp(f32_to_ord(as_type<int>(w_tgt)), ord_min, ord_max);
        W_s32[idx] = ord_to_f32(o_new);
    }
    if (has_bias != 0 && tid == 0) {
        float b_cur = as_type<float>(b_s32[r]);
        float b_tgt = clamp(b_cur + lr_b * b_step[r], -b_lim, b_lim);
        int ob_new = clamp(f32_to_ord(as_type<int>(b_tgt)), b_ord_min, b_ord_max);
        b_s32[r] = ord_to_f32(ob_new);
    }
}

// -----------------------------------------------------------------------------
// 10. Batched 3D-Grid Newton-Schulz, Packed/Group8 SR-ULP, and NDFA Elementwise
// -----------------------------------------------------------------------------
kernel void simd_ns_ortho_batched_small32(
    device half* X_bat [[buffer(0)]],
    constant int& K [[buffer(1)]],
    constant int& M [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& ns_steps [[buffer(4)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int k = int(tgid.z);
    if (k >= K) return;
    device half* X_io = X_bat + k * M * N;

    const int lin = int(tid.y * 32 + tid.x);
    threadgroup float shNorm[4];
    threadgroup half shA[32][40];
    threadgroup half shB[32][40];
    threadgroup half tileX[32][40];
    threadgroup half tileXT[32][40];
    threadgroup float shOut[32][32];

    float sq = 0.0f;
    const int tot = M * N;
    for (int i = lin; i < tot; i += 128) {
        float v = float(X_io[i]);
        sq = fma(v, v, sq);
    }
    float s_sq = simd_sum(sq);
    if (lane_id == 0) shNorm[sg_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_nrm = rsqrt(shNorm[0] + shNorm[1] + shNorm[2] + shNorm[3] + 1e-12f);
    for (int i = lin; i < tot; i += 128) {
        X_io[i] = half(float(X_io[i]) * inv_nrm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;

    for (int step = 0; step < ns_steps; ++step) {
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k0 = 0; k0 < N; k0 += 32) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx = lin + m * 128;
                int rr = idx >> 5, cc = idx & 31;
                half xv = (rr < M && (k0 + cc) < N) ? X_io[rr * N + k0 + cc] : half(0.0h);
                tileX[rr][cc] = xv;
                tileXT[cc][rr] = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_half8x8 x0, x1, xt0, xt1;
                simdgroup_load(x0, &tileX[sg_r][ks], 40);
                simdgroup_load(x1, &tileX[sg_r + 8][ks], 40);
                simdgroup_load(xt0, &tileXT[ks][sg_c], 40);
                simdgroup_load(xt1, &tileXT[ks][sg_c + 8], 40);
                simdgroup_multiply_accumulate(a00, x0, xt0, a00);
                simdgroup_multiply_accumulate(a01, x0, xt1, a01);
                simdgroup_multiply_accumulate(a10, x1, xt0, a10);
                simdgroup_multiply_accumulate(a11, x1, xt1, a11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(a00, &shOut[sg_r][sg_c], 32);
        simdgroup_store(a01, &shOut[sg_r][sg_c + 8], 32);
        simdgroup_store(a10, &shOut[sg_r + 8][sg_c], 32);
        simdgroup_store(a11, &shOut[sg_r + 8][sg_c + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin + m * 128;
            int rr = idx >> 5, cc = idx & 31;
            shA[rr][cc] = half(shOut[rr][cc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 b00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 b01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 b10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 b11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 p0, p1, q0, q1;
            simdgroup_load(p0, &shA[sg_r][ks], 40);
            simdgroup_load(p1, &shA[sg_r + 8][ks], 40);
            simdgroup_load(q0, &shA[ks][sg_c], 40);
            simdgroup_load(q1, &shA[ks][sg_c + 8], 40);
            simdgroup_multiply_accumulate(b00, p0, q0, b00);
            simdgroup_multiply_accumulate(b01, p0, q1, b01);
            simdgroup_multiply_accumulate(b10, p1, q0, b10);
            simdgroup_multiply_accumulate(b11, p1, q1, b11);
        }
        simdgroup_store(b00, &shOut[sg_r][sg_c], 32);
        simdgroup_store(b01, &shOut[sg_r][sg_c + 8], 32);
        simdgroup_store(b10, &shOut[sg_r + 8][sg_c], 32);
        simdgroup_store(b11, &shOut[sg_r + 8][sg_c + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = lin + m * 128;
            int rr = idx >> 5, cc = idx & 31;
            float diag = (rr == cc && rr < M) ? 3.4445f : 0.0f;
            shB[rr][cc] = half(diag - 4.7750f * float(shA[rr][cc]) + 2.0315f * shOut[rr][cc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int c0 = 0; c0 < N; c0 += 32) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx = lin + m * 128;
                int rr = idx >> 5, cc = idx & 31;
                tileX[rr][cc] = (rr < M && (c0 + cc) < N) ? X_io[rr * N + c0 + cc] : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_half8x8 bl0, bl1, xr0, xr1;
                simdgroup_load(bl0, &shB[sg_r][ks], 40);
                simdgroup_load(bl1, &shB[sg_r + 8][ks], 40);
                simdgroup_load(xr0, &tileX[ks][sg_c], 40);
                simdgroup_load(xr1, &tileX[ks][sg_c + 8], 40);
                simdgroup_multiply_accumulate(u00, bl0, xr0, u00);
                simdgroup_multiply_accumulate(u01, bl0, xr1, u01);
                simdgroup_multiply_accumulate(u10, bl1, xr0, u10);
                simdgroup_multiply_accumulate(u11, bl1, xr1, u11);
            }
            simdgroup_store(u00, &shOut[sg_r][sg_c], 32);
            simdgroup_store(u01, &shOut[sg_r][sg_c + 8], 32);
            simdgroup_store(u10, &shOut[sg_r + 8][sg_c], 32);
            simdgroup_store(u11, &shOut[sg_r + 8][sg_c + 8], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx = lin + m * 128;
                int rr = idx >> 5, cc = idx & 31;
                if (rr < M && (c0 + cc) < N) X_io[rr * N + c0 + cc] = half(shOut[rr][cc]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void simd_ns_ortho_batched_small64(
    device half* X_bat [[buffer(0)]],
    constant int& K [[buffer(1)]],
    constant int& M [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& ns_steps [[buffer(4)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int k = int(tgid.z);
    if (k >= K) return;
    device half* X_io = X_bat + k * M * N;

    const int lin = int(tid.y * 32 + tid.x);
    threadgroup float shNorm[4];
    threadgroup half shA[64][72];
    threadgroup half shB[64][72];
    threadgroup half tile0[32][40];
    threadgroup half tile1[32][40];
    threadgroup float shOut[32][32];

    float sq = 0.0f;
    const int tot = M * N;
    for (int i = lin; i < tot; i += 128) {
        float v = float(X_io[i]);
        sq = fma(v, v, sq);
    }
    float s_sq = simd_sum(sq);
    if (lane_id == 0) shNorm[sg_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_nrm = rsqrt(shNorm[0] + shNorm[1] + shNorm[2] + shNorm[3] + 1e-12f);
    for (int i = lin; i < tot; i += 128) {
        X_io[i] = half(float(X_io[i]) * inv_nrm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_r = int(sg_id >> 1) * 16;
    const int sg_c = int(sg_id & 1) * 16;

    for (int step = 0; step < ns_steps; ++step) {
        for (int qr = 0; qr < 64; qr += 32) {
            for (int qc = 0; qc < 64; qc += 32) {
                simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int k0 = 0; k0 < N; k0 += 32) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        int idx = lin + m * 128;
                        int rr = idx >> 5, cc = idx & 31;
                        int gr = qr + rr, gc_r = qc + rr, gk = k0 + cc;
                        tile0[rr][cc] = (gr < M && gk < N) ? X_io[gr * N + gk] : half(0.0h);
                        tile1[cc][rr] = (gc_r < M && gk < N) ? X_io[gc_r * N + gk] : half(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 8) {
                        simdgroup_half8x8 x0, x1, xt0, xt1;
                        simdgroup_load(x0, &tile0[sg_r][ks], 40);
                        simdgroup_load(x1, &tile0[sg_r + 8][ks], 40);
                        simdgroup_load(xt0, &tile1[ks][sg_c], 40);
                        simdgroup_load(xt1, &tile1[ks][sg_c + 8], 40);
                        simdgroup_multiply_accumulate(a00, x0, xt0, a00);
                        simdgroup_multiply_accumulate(a01, x0, xt1, a01);
                        simdgroup_multiply_accumulate(a10, x1, xt0, a10);
                        simdgroup_multiply_accumulate(a11, x1, xt1, a11);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                simdgroup_store(a00, &shOut[sg_r][sg_c], 32);
                simdgroup_store(a01, &shOut[sg_r][sg_c + 8], 32);
                simdgroup_store(a10, &shOut[sg_r + 8][sg_c], 32);
                simdgroup_store(a11, &shOut[sg_r + 8][sg_c + 8], 32);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx = lin + m * 128;
                    int rr = idx >> 5, cc = idx & 31;
                    shA[qr + rr][qc + cc] = half(shOut[rr][cc]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (int qr = 0; qr < 64; qr += 32) {
            for (int qc = 0; qc < 64; qc += 32) {
                simdgroup_float8x8 b00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 b01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 b10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 b11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int k0 = 0; k0 < 64; k0 += 32) {
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 8) {
                        simdgroup_half8x8 p0, p1, q0, q1;
                        simdgroup_load(p0, &shA[qr + sg_r][k0 + ks], 72);
                        simdgroup_load(p1, &shA[qr + sg_r + 8][k0 + ks], 72);
                        simdgroup_load(q0, &shA[k0 + ks][qc + sg_c], 72);
                        simdgroup_load(q1, &shA[k0 + ks][qc + sg_c + 8], 72);
                        simdgroup_multiply_accumulate(b00, p0, q0, b00);
                        simdgroup_multiply_accumulate(b01, p0, q1, b01);
                        simdgroup_multiply_accumulate(b10, p1, q0, b10);
                        simdgroup_multiply_accumulate(b11, p1, q1, b11);
                    }
                }
                simdgroup_store(b00, &shOut[sg_r][sg_c], 32);
                simdgroup_store(b01, &shOut[sg_r][sg_c + 8], 32);
                simdgroup_store(b10, &shOut[sg_r + 8][sg_c], 32);
                simdgroup_store(b11, &shOut[sg_r + 8][sg_c + 8], 32);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx = lin + m * 128;
                    int rr = idx >> 5, cc = idx & 31;
                    int gr = qr + rr, gc = qc + cc;
                    float diag = (gr == gc && gr < M) ? 3.4445f : 0.0f;
                    shB[gr][gc] = half(diag - 4.7750f * float(shA[gr][gc]) + 2.0315f * shOut[rr][cc]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (int c0 = 0; c0 < N; c0 += 32) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx = lin + m * 128;
                int rr = idx >> 5, cc = idx & 31;
                int gc = c0 + cc;
                tile0[rr][cc] = (rr < M && gc < N) ? X_io[rr * N + gc] : half(0.0h);
                tile1[rr][cc] = ((rr + 32) < M && gc < N) ? X_io[(rr + 32) * N + gc] : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int qr = 0; qr < 64; qr += 32) {
                simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (int ks = 0; ks < 32; ks += 8) {
                    simdgroup_half8x8 bl0, bl1, xr0, xr1;
                    simdgroup_load(bl0, &shB[qr + sg_r][ks], 72);
                    simdgroup_load(bl1, &shB[qr + sg_r + 8][ks], 72);
                    simdgroup_load(xr0, &tile0[ks][sg_c], 40);
                    simdgroup_load(xr1, &tile0[ks][sg_c + 8], 40);
                    simdgroup_multiply_accumulate(u00, bl0, xr0, u00);
                    simdgroup_multiply_accumulate(u01, bl0, xr1, u01);
                    simdgroup_multiply_accumulate(u10, bl1, xr0, u10);
                    simdgroup_multiply_accumulate(u11, bl1, xr1, u11);
                }
                #pragma unroll
                for (int ks = 0; ks < 32; ks += 8) {
                    simdgroup_half8x8 bl0, bl1, xr0, xr1;
                    simdgroup_load(bl0, &shB[qr + sg_r][32 + ks], 72);
                    simdgroup_load(bl1, &shB[qr + sg_r + 8][32 + ks], 72);
                    simdgroup_load(xr0, &tile1[ks][sg_c], 40);
                    simdgroup_load(xr1, &tile1[ks][sg_c + 8], 40);
                    simdgroup_multiply_accumulate(u00, bl0, xr0, u00);
                    simdgroup_multiply_accumulate(u01, bl0, xr1, u01);
                    simdgroup_multiply_accumulate(u10, bl1, xr0, u10);
                    simdgroup_multiply_accumulate(u11, bl1, xr1, u11);
                }
                simdgroup_store(u00, &shOut[sg_r][sg_c], 32);
                simdgroup_store(u01, &shOut[sg_r][sg_c + 8], 32);
                simdgroup_store(u10, &shOut[sg_r + 8][sg_c], 32);
                simdgroup_store(u11, &shOut[sg_r + 8][sg_c + 8], 32);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx = lin + m * 128;
                    int rr = idx >> 5, cc = idx & 31;
                    int gr = qr + rr, gc = c0 + cc;
                    if (gr < M && gc < N) X_io[gr * N + gc] = half(shOut[rr][cc]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

inline void _ortho_sr_ulp_fp16_row(
    device half* W,
    device const half* Ortho,
    device half* b_ptr,
    device const half* b_step,
    int r, int O, int I,
    int seed_i, int seed_b_i, int ord_min, int ord_max,
    int b_ord_min, int b_ord_max, int has_bias,
    float eff_lr, float w_lim, float wd, float lr_b, float b_lim,
    uint tid
) {
    const int row_off = r * I;
    const uint seed_base = uint(seed_i);
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        float w_cur = float(W[idx]);
        float w_tgt = clamp(w_cur + eff_lr * float(Ortho[idx]) - wd * w_cur, -w_lim, w_lim);
        half q0 = half(w_tgt);
        float v0 = float(q0);
        float diff = w_tgt - v0;
        int o0 = int(f16_to_ord(as_type<short>(q0)));
        int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
        int o1 = clamp(o0 + dir, ord_min, ord_max);
        half q1 = as_type<half>(ord_to_f16(short(o1)));
        float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
        W[idx] = as_type<half>(ord_to_f16(o_new));
    }
    if (has_bias != 0 && tid == 0) {
        float b_cur = float(b_ptr[r]);
        float b_tgt = clamp(b_cur + lr_b * float(b_step[r]), -b_lim, b_lim);
        half qb0 = half(b_tgt);
        float vb0 = float(qb0);
        float bdiff = b_tgt - vb0;
        int ob0 = int(f16_to_ord(as_type<short>(qb0)));
        int bdir = (bdiff > 0.0f) ? 1 : ((bdiff < 0.0f) ? -1 : 0);
        int ob1 = clamp(ob0 + bdir, b_ord_min, b_ord_max);
        half qb1 = as_type<half>(ord_to_f16(short(ob1)));
        float bprob = clamp(abs(bdiff) / max(abs(float(qb1) - vb0), 1e-30f), 0.0f, 1.0f);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        short ob_new = short(clamp((rand_u01(hb) < bprob) ? ob1 : ob0, b_ord_min, b_ord_max));
        b_ptr[r] = as_type<half>(ord_to_f16(ob_new));
    }
}

inline void _ortho_sr_ulp_fp8_row(
    device char* W_s8,
    device const half* Ortho,
    device char* b_s8,
    device const half* b_step,
    int r, int O, int I,
    int seed_i, int seed_b_i, int ord_min, int ord_max,
    int b_ord_min, int b_ord_max, int has_bias,
    float eff_lr, float w_scale, float wd, float lr_b, float b_scale,
    uint tid
) {
    const int row_off = r * I;
    const float inv_scale = 1.0f / w_scale;
    const uint seed_base = uint(seed_i);
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        int o_cur = int(f8_to_ord(W_s8[idx]));
        float w_cur = f8_ord_to_f32(o_cur) * w_scale;
        float w_tgt = w_cur + eff_lr * float(Ortho[idx]) - wd * w_cur;
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        int o_new = fp8_sr_ord_o1(w_tgt * inv_scale, ord_min, ord_max, rand_u01(h));
        W_s8[idx] = ord_to_f8(char(o_new));
    }
    if (has_bias != 0 && tid == 0) {
        int ob_cur = int(f8_to_ord(b_s8[r]));
        float b_cur = f8_ord_to_f32(ob_cur) * b_scale;
        float b_tgt = b_cur + lr_b * float(b_step[r]);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        int ob_new = fp8_sr_ord_o1(b_tgt / b_scale, b_ord_min, b_ord_max, rand_u01(hb));
        b_s8[r] = ord_to_f8(char(ob_new));
    }
}

inline void _row_rms_sr_ulp_fp16_row(
    device half* W,
    device const half* G_sum,
    device half* b_ptr,
    device const half* b_mean,
    int r, int O, int I,
    int seed_i, int seed_b_i, int ord_min, int ord_max,
    int b_ord_min, int b_ord_max, int has_bias, int use_row_rms,
    float lr, float inv_b, float w_lim, float wd, float rms_div,
    float lr_b, float b_lim, float step_cap,
    uint tid, uint sg_id, uint lane_id,
    threadgroup float* shSumG, threadgroup float* shSumW, threadgroup float& shEffLr
) {
    const int row_off = r * I;
    if (use_row_rms != 0 || step_cap > 0.0f) {
        float lg2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            float g = float(G_sum[row_off + c]) * inv_b;
            float wc = float(W[row_off + c]);
            lg2 = fma(g, g, lg2);
            lw2 = fma(wc, wc, lw2);
        }
        float sg = simd_sum(lg2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumG[sg_id] = sg;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tg = shSumG[0] + shSumG[1] + shSumG[2] + shSumG[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float g_rms = sqrt(tg * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_row_rms != 2) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float eff_lr = lr;
            if (use_row_rms != 0) {
                float target_r = w_rms / rms_div;
                float floor_r = target_r * (1.0f / 5.5f);
                eff_lr = lr * (target_r * rsqrt(fma(g_rms, g_rms, floor_r * floor_r) + 1e-12f));
            }
            if (step_cap > 0.0f) {
                float cur_step_rms = eff_lr * g_rms;
                float max_step_rms = step_cap * w_rms;
                if (cur_step_rms > max_step_rms) {
                    eff_lr *= max_step_rms / max(cur_step_rms, 1e-12f);
                }
            }
            shEffLr = eff_lr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0) shEffLr = lr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float eff_lr_inv_b = shEffLr * inv_b;
    const uint seed_base = uint(seed_i);
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        float w_cur = float(W[idx]);
        float w_tgt = clamp(w_cur + eff_lr_inv_b * float(G_sum[idx]) - wd * w_cur, -w_lim, w_lim);
        half q0 = half(w_tgt);
        float v0 = float(q0);
        float diff = w_tgt - v0;
        int o0 = int(f16_to_ord(as_type<short>(q0)));
        int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
        int o1 = clamp(o0 + dir, ord_min, ord_max);
        half q1 = as_type<half>(ord_to_f16(short(o1)));
        float prob = clamp(abs(diff) / max(abs(float(q1) - v0), 1e-30f), 0.0f, 1.0f);
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        short o_new = short(clamp((rand_u01(h) < prob) ? o1 : o0, ord_min, ord_max));
        W[idx] = as_type<half>(ord_to_f16(o_new));
    }
    if (has_bias != 0 && tid == 0) {
        float b_cur = float(b_ptr[r]);
        float b_tgt = clamp(b_cur + lr_b * float(b_mean[r]), -b_lim, b_lim);
        half qb0 = half(b_tgt);
        float vb0 = float(qb0);
        float bdiff = b_tgt - vb0;
        int ob0 = int(f16_to_ord(as_type<short>(qb0)));
        int bdir = (bdiff > 0.0f) ? 1 : ((bdiff < 0.0f) ? -1 : 0);
        int ob1 = clamp(ob0 + bdir, b_ord_min, b_ord_max);
        half qb1 = as_type<half>(ord_to_f16(short(ob1)));
        float bprob = clamp(abs(bdiff) / max(abs(float(qb1) - vb0), 1e-30f), 0.0f, 1.0f);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        short ob_new = short(clamp((rand_u01(hb) < bprob) ? ob1 : ob0, b_ord_min, b_ord_max));
        b_ptr[r] = as_type<half>(ord_to_f16(ob_new));
    }
}

inline void _row_rms_sr_ulp_fp8_row(
    device char* W_s8,
    device const half* G_sum,
    device char* b_s8,
    device const half* b_mean,
    int r, int O, int I,
    int seed_i, int seed_b_i, int ord_min, int ord_max,
    int b_ord_min, int b_ord_max, int has_bias, int use_row_rms,
    float lr, float inv_b, float w_scale, float wd, float rms_div,
    float lr_b, float b_scale, float step_cap,
    uint tid, uint sg_id, uint lane_id,
    threadgroup float* shSumG, threadgroup float* shSumW, threadgroup float& shEffLr
) {
    const int row_off = r * I;
    if (use_row_rms != 0 || step_cap > 0.0f) {
        float lg2 = 0.0f;
        float lw2 = 0.0f;
        for (int c = int(tid); c < I; c += 128) {
            float g = float(G_sum[row_off + c]) * inv_b;
            int o_c = int(f8_to_ord(W_s8[row_off + c]));
            float wc = f8_ord_to_f32(o_c) * w_scale;
            lg2 = fma(g, g, lg2);
            lw2 = fma(wc, wc, lw2);
        }
        float sg = simd_sum(lg2);
        float sw = simd_sum(lw2);
        if (lane_id == 0) {
            shSumG[sg_id] = sg;
            shSumW[sg_id] = sw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tg = shSumG[0] + shSumG[1] + shSumG[2] + shSumG[3];
            float tw = shSumW[0] + shSumW[1] + shSumW[2] + shSumW[3];
            float inv_i = 1.0f / float(max(I, 1));
            float g_rms = sqrt(tg * inv_i);
            float s_i = sqrt(inv_i);
            bool fanin_mode = (use_row_rms != 2) && (I > 1024);
            float lo_w = fanin_mode ? (0.35f * s_i) : 0.03f;
            float hi_w = fanin_mode ? (2.5f * s_i) : max(2.5f * s_i, 0.05f);
            float w_rms = clamp(sqrt(tw * inv_i), lo_w, hi_w);
            float eff_lr = lr;
            if (use_row_rms != 0) {
                float target_r = w_rms / rms_div;
                float floor_r = target_r * (1.0f / 5.5f);
                eff_lr = lr * (target_r * rsqrt(fma(g_rms, g_rms, floor_r * floor_r) + 1e-12f));
            }
            if (step_cap > 0.0f) {
                float cur_step_rms = eff_lr * g_rms;
                float max_step_rms = step_cap * w_rms;
                if (cur_step_rms > max_step_rms) {
                    eff_lr *= max_step_rms / max(cur_step_rms, 1e-12f);
                }
            }
            shEffLr = eff_lr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0) shEffLr = lr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float eff_lr_inv_b = shEffLr * inv_b;
    const float inv_scale = 1.0f / w_scale;
    const uint seed_base = uint(seed_i);
    for (int c = int(tid); c < I; c += 128) {
        int idx = row_off + c;
        int o_cur = int(f8_to_ord(W_s8[idx]));
        float w_cur = f8_ord_to_f32(o_cur) * w_scale;
        float w_tgt = w_cur + eff_lr_inv_b * float(G_sum[idx]) - wd * w_cur;
        float st_tgt = w_tgt * inv_scale;
        uint h = seed_base ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u);
        int o_new = fp8_sr_ord_o1(st_tgt, ord_min, ord_max, rand_u01(h));
        W_s8[idx] = ord_to_f8(char(o_new));
    }
    if (has_bias != 0 && tid == 0) {
        int ob_cur = int(f8_to_ord(b_s8[r]));
        float b_cur = f8_ord_to_f32(ob_cur) * b_scale;
        float b_tgt = b_cur + lr_b * float(b_mean[r]);
        uint hb = uint(seed_b_i) ^ (uint(r) * 83492791u);
        int ob_new = fp8_sr_ord_o1(b_tgt / b_scale, b_ord_min, b_ord_max, rand_u01(hb));
        b_s8[r] = ord_to_f8(char(ob_new));
    }
}

kernel void fused_ortho_sr_ulp_packed_fp16(
    device half* W_bat [[buffer(0)]],
    device half* B_bat [[buffer(1)]],
    device const half* Ortho_bat [[buffer(2)]],
    device const half* B_step_bat [[buffer(3)]],
    device const float* fparams [[buffer(4)]],
    device const int* iparams [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant int& O [[buffer(7)]],
    constant int& I [[buffer(8)]],
    constant int& seed_base [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int k = int(tgid.z);
    const int r = int(tgid.y);
    if (k >= K || r >= O) return;
    const int ip = k * 8;
    const int fp = k * 12;
    const int has_b = iparams[ip + 6];
    const int sw = int((uint(seed_base) + uint(iparams[ip + 0])) & 0x7FFFFFFFu);
    const int sb = int((uint(seed_base) + uint(iparams[ip + 1])) & 0x7FFFFFFFu);
    _ortho_sr_ulp_fp16_row(
        W_bat + k * O * I,
        Ortho_bat + k * O * I,
        has_b ? (B_bat + k * O) : B_bat,
        has_b ? (B_step_bat + k * O) : B_step_bat,
        r, O, I,
        sw, sb, iparams[ip + 2], iparams[ip + 3],
        iparams[ip + 4], iparams[ip + 5], has_b,
        fparams[fp + 0], fparams[fp + 1], fparams[fp + 2], fparams[fp + 3], fparams[fp + 4],
        tid
    );
}

kernel void fused_ortho_sr_ulp_packed_fp8(
    device char* W_bat [[buffer(0)]],
    device char* B_bat [[buffer(1)]],
    device const half* Ortho_bat [[buffer(2)]],
    device const half* B_step_bat [[buffer(3)]],
    device const float* fparams [[buffer(4)]],
    device const int* iparams [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant int& O [[buffer(7)]],
    constant int& I [[buffer(8)]],
    constant int& seed_base [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int k = int(tgid.z);
    const int r = int(tgid.y);
    if (k >= K || r >= O) return;
    const int ip = k * 8;
    const int fp = k * 12;
    const int has_b = iparams[ip + 6];
    const int sw = int((uint(seed_base) + uint(iparams[ip + 0])) & 0x7FFFFFFFu);
    const int sb = int((uint(seed_base) + uint(iparams[ip + 1])) & 0x7FFFFFFFu);
    _ortho_sr_ulp_fp8_row(
        W_bat + k * O * I,
        Ortho_bat + k * O * I,
        has_b ? (B_bat + k * O) : B_bat,
        has_b ? (B_step_bat + k * O) : B_step_bat,
        r, O, I,
        sw, sb, iparams[ip + 2], iparams[ip + 3],
        iparams[ip + 4], iparams[ip + 5], has_b,
        fparams[fp + 0], fparams[fp + 5], fparams[fp + 2], fparams[fp + 3], fparams[fp + 6],
        tid
    );
}

kernel void fused_row_rms_grad_sr_ulp_packed_fp16(
    device half* W_bat [[buffer(0)]],
    device half* B_bat [[buffer(1)]],
    device const half* G_bat [[buffer(2)]],
    device const half* B_mean_bat [[buffer(3)]],
    device const float* fparams [[buffer(4)]],
    device const int* iparams [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant int& O [[buffer(7)]],
    constant int& I [[buffer(8)]],
    constant int& seed_base [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int k = int(tgid.z);
    const int r = int(tgid.y);
    if (k >= K || r >= O) return;
    threadgroup float shSumG[4];
    threadgroup float shSumW[4];
    threadgroup float shEffLr;
    const int ip = k * 8;
    const int fp = k * 12;
    const int has_b = iparams[ip + 6];
    const int sw = int((uint(seed_base) + uint(iparams[ip + 0])) & 0x7FFFFFFFu);
    const int sb = int((uint(seed_base) + uint(iparams[ip + 1])) & 0x7FFFFFFFu);
    _row_rms_sr_ulp_fp16_row(
        W_bat + k * O * I,
        G_bat + k * O * I,
        has_b ? (B_bat + k * O) : B_bat,
        has_b ? (B_mean_bat + k * O) : B_mean_bat,
        r, O, I,
        sw, sb, iparams[ip + 2], iparams[ip + 3],
        iparams[ip + 4], iparams[ip + 5], has_b, iparams[ip + 7],
        fparams[fp + 0], fparams[fp + 7], fparams[fp + 1], fparams[fp + 2], fparams[fp + 8],
        fparams[fp + 3], fparams[fp + 4], fparams[fp + 9],
        tid, sg_id, lane_id, shSumG, shSumW, shEffLr
    );
}

kernel void fused_row_rms_grad_sr_ulp_packed_fp8(
    device char* W_bat [[buffer(0)]],
    device char* B_bat [[buffer(1)]],
    device const half* G_bat [[buffer(2)]],
    device const half* B_mean_bat [[buffer(3)]],
    device const float* fparams [[buffer(4)]],
    device const int* iparams [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant int& O [[buffer(7)]],
    constant int& I [[buffer(8)]],
    constant int& seed_base [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int k = int(tgid.z);
    const int r = int(tgid.y);
    if (k >= K || r >= O) return;
    threadgroup float shSumG[4];
    threadgroup float shSumW[4];
    threadgroup float shEffLr;
    const int ip = k * 8;
    const int fp = k * 12;
    const int has_b = iparams[ip + 6];
    const int sw = int((uint(seed_base) + uint(iparams[ip + 0])) & 0x7FFFFFFFu);
    const int sb = int((uint(seed_base) + uint(iparams[ip + 1])) & 0x7FFFFFFFu);
    _row_rms_sr_ulp_fp8_row(
        W_bat + k * O * I,
        G_bat + k * O * I,
        has_b ? (B_bat + k * O) : B_bat,
        has_b ? (B_mean_bat + k * O) : B_mean_bat,
        r, O, I,
        sw, sb, iparams[ip + 2], iparams[ip + 3],
        iparams[ip + 4], iparams[ip + 5], has_b, iparams[ip + 7],
        fparams[fp + 0], fparams[fp + 7], fparams[fp + 5], fparams[fp + 2], fparams[fp + 8],
        fparams[fp + 3], fparams[fp + 6], fparams[fp + 9],
        tid, sg_id, lane_id, shSumG, shSumW, shEffLr
    );
}

kernel void fused_ortho_sr_ulp_group8_fp16(
    device half* w0 [[buffer(0)]], device half* w1 [[buffer(1)]],
    device half* w2 [[buffer(2)]], device half* w3 [[buffer(3)]],
    device half* w4 [[buffer(4)]], device half* w5 [[buffer(5)]],
    device half* w6 [[buffer(6)]], device half* w7 [[buffer(7)]],
    device half* b0 [[buffer(8)]], device half* b1 [[buffer(9)]],
    device half* b2 [[buffer(10)]], device half* b3 [[buffer(11)]],
    device half* b4 [[buffer(12)]], device half* b5 [[buffer(13)]],
    device half* b6 [[buffer(14)]], device half* b7 [[buffer(15)]],
    device const half* Ortho_bat [[buffer(16)]],
    device const half* B_step_bat [[buffer(17)]],
    device const float* fparams [[buffer(18)]],
    device const int* iparams [[buffer(19)]],
    constant int& K [[buffer(20)]],
    constant int& O [[buffer(21)]],
    constant int& I [[buffer(22)]],
    constant int& seed_base [[buffer(23)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int k = int(tgid.z);
    const int r = int(tgid.y);
    if (k >= K || r >= O) return;
    device half* ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
    device half* bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const int ip = k * 8;
    const int fp = k * 12;
    const int has_b = iparams[ip + 6];
    const int sw = int((uint(seed_base) + uint(iparams[ip + 0])) & 0x7FFFFFFFu);
    const int sb = int((uint(seed_base) + uint(iparams[ip + 1])) & 0x7FFFFFFFu);
    _ortho_sr_ulp_fp16_row(
        ws[k],
        Ortho_bat + k * O * I,
        bs[k],
        has_b ? (B_step_bat + k * O) : B_step_bat,
        r, O, I,
        sw, sb, iparams[ip + 2], iparams[ip + 3],
        iparams[ip + 4], iparams[ip + 5], has_b,
        fparams[fp + 0], fparams[fp + 1], fparams[fp + 2], fparams[fp + 3], fparams[fp + 4],
        tid
    );
}

kernel void fused_ortho_sr_ulp_group8_fp8(
    device char* w0 [[buffer(0)]], device char* w1 [[buffer(1)]],
    device char* w2 [[buffer(2)]], device char* w3 [[buffer(3)]],
    device char* w4 [[buffer(4)]], device char* w5 [[buffer(5)]],
    device char* w6 [[buffer(6)]], device char* w7 [[buffer(7)]],
    device char* b0 [[buffer(8)]], device char* b1 [[buffer(9)]],
    device char* b2 [[buffer(10)]], device char* b3 [[buffer(11)]],
    device char* b4 [[buffer(12)]], device char* b5 [[buffer(13)]],
    device char* b6 [[buffer(14)]], device char* b7 [[buffer(15)]],
    device const half* Ortho_bat [[buffer(16)]],
    device const half* B_step_bat [[buffer(17)]],
    device const float* fparams [[buffer(18)]],
    device const int* iparams [[buffer(19)]],
    constant int& K [[buffer(20)]],
    constant int& O [[buffer(21)]],
    constant int& I [[buffer(22)]],
    constant int& seed_base [[buffer(23)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int k = int(tgid.z);
    const int r = int(tgid.y);
    if (k >= K || r >= O) return;
    device char* ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
    device char* bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const int ip = k * 8;
    const int fp = k * 12;
    const int has_b = iparams[ip + 6];
    const int sw = int((uint(seed_base) + uint(iparams[ip + 0])) & 0x7FFFFFFFu);
    const int sb = int((uint(seed_base) + uint(iparams[ip + 1])) & 0x7FFFFFFFu);
    _ortho_sr_ulp_fp8_row(
        ws[k],
        Ortho_bat + k * O * I,
        bs[k],
        has_b ? (B_step_bat + k * O) : B_step_bat,
        r, O, I,
        sw, sb, iparams[ip + 2], iparams[ip + 3],
        iparams[ip + 4], iparams[ip + 5], has_b,
        fparams[fp + 0], fparams[fp + 5], fparams[fp + 2], fparams[fp + 3], fparams[fp + 6],
        tid
    );
}

kernel void fused_row_rms_grad_sr_ulp_group8_fp16(
    device half* w0 [[buffer(0)]], device half* w1 [[buffer(1)]],
    device half* w2 [[buffer(2)]], device half* w3 [[buffer(3)]],
    device half* w4 [[buffer(4)]], device half* w5 [[buffer(5)]],
    device half* w6 [[buffer(6)]], device half* w7 [[buffer(7)]],
    device half* b0 [[buffer(8)]], device half* b1 [[buffer(9)]],
    device half* b2 [[buffer(10)]], device half* b3 [[buffer(11)]],
    device half* b4 [[buffer(12)]], device half* b5 [[buffer(13)]],
    device half* b6 [[buffer(14)]], device half* b7 [[buffer(15)]],
    device const half* G_bat [[buffer(16)]],
    device const half* B_mean_bat [[buffer(17)]],
    device const float* fparams [[buffer(18)]],
    device const int* iparams [[buffer(19)]],
    constant int& K [[buffer(20)]],
    constant int& O [[buffer(21)]],
    constant int& I [[buffer(22)]],
    constant int& seed_base [[buffer(23)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int k = int(tgid.z);
    const int r = int(tgid.y);
    if (k >= K || r >= O) return;
    threadgroup float shSumG[4];
    threadgroup float shSumW[4];
    threadgroup float shEffLr;
    device half* ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
    device half* bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const int ip = k * 8;
    const int fp = k * 12;
    const int has_b = iparams[ip + 6];
    const int sw = int((uint(seed_base) + uint(iparams[ip + 0])) & 0x7FFFFFFFu);
    const int sb = int((uint(seed_base) + uint(iparams[ip + 1])) & 0x7FFFFFFFu);
    _row_rms_sr_ulp_fp16_row(
        ws[k],
        G_bat + k * O * I,
        bs[k],
        has_b ? (B_mean_bat + k * O) : B_mean_bat,
        r, O, I,
        sw, sb, iparams[ip + 2], iparams[ip + 3],
        iparams[ip + 4], iparams[ip + 5], has_b, iparams[ip + 7],
        fparams[fp + 0], fparams[fp + 7], fparams[fp + 1], fparams[fp + 2], fparams[fp + 8],
        fparams[fp + 3], fparams[fp + 4], fparams[fp + 9],
        tid, sg_id, lane_id, shSumG, shSumW, shEffLr
    );
}

kernel void fused_row_rms_grad_sr_ulp_group8_fp8(
    device char* w0 [[buffer(0)]], device char* w1 [[buffer(1)]],
    device char* w2 [[buffer(2)]], device char* w3 [[buffer(3)]],
    device char* w4 [[buffer(4)]], device char* w5 [[buffer(5)]],
    device char* w6 [[buffer(6)]], device char* w7 [[buffer(7)]],
    device char* b0 [[buffer(8)]], device char* b1 [[buffer(9)]],
    device char* b2 [[buffer(10)]], device char* b3 [[buffer(11)]],
    device char* b4 [[buffer(12)]], device char* b5 [[buffer(13)]],
    device char* b6 [[buffer(14)]], device char* b7 [[buffer(15)]],
    device const half* G_bat [[buffer(16)]],
    device const half* B_mean_bat [[buffer(17)]],
    device const float* fparams [[buffer(18)]],
    device const int* iparams [[buffer(19)]],
    constant int& K [[buffer(20)]],
    constant int& O [[buffer(21)]],
    constant int& I [[buffer(22)]],
    constant int& seed_base [[buffer(23)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int k = int(tgid.z);
    const int r = int(tgid.y);
    if (k >= K || r >= O) return;
    threadgroup float shSumG[4];
    threadgroup float shSumW[4];
    threadgroup float shEffLr;
    device char* ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
    device char* bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const int ip = k * 8;
    const int fp = k * 12;
    const int has_b = iparams[ip + 6];
    const int sw = int((uint(seed_base) + uint(iparams[ip + 0])) & 0x7FFFFFFFu);
    const int sb = int((uint(seed_base) + uint(iparams[ip + 1])) & 0x7FFFFFFFu);
    _row_rms_sr_ulp_fp8_row(
        ws[k],
        G_bat + k * O * I,
        bs[k],
        has_b ? (B_mean_bat + k * O) : B_mean_bat,
        r, O, I,
        sw, sb, iparams[ip + 2], iparams[ip + 3],
        iparams[ip + 4], iparams[ip + 5], has_b, iparams[ip + 7],
        fparams[fp + 0], fparams[fp + 7], fparams[fp + 5], fparams[fp + 2], fparams[fp + 8],
        fparams[fp + 3], fparams[fp + 6], fparams[fp + 9],
        tid, sg_id, lane_id, shSumG, shSumW, shEffLr
    );
}

kernel void fused_rms_norm_fwd_fp16(
    device const half* X [[buffer(0)]],
    device half* Y [[buffer(1)]],
    device float* R_inv [[buffer(2)]],
    constant int& Rows [[buffer(3)]],
    constant int& D [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int r = int(tgid.y);
    if (r >= Rows) return;
    threadgroup float shSum[4];
    threadgroup float shInv;
    const int row_off = r * D;
    float sq = 0.0f;
    for (int c = int(tid); c < D; c += 128) {
        float v = float(X[row_off + c]);
        sq = fma(v, v, sq);
    }
    float s = simd_sum(sq);
    if (lane_id == 0) shSum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = shSum[0] + shSum[1] + shSum[2] + shSum[3];
        float inv = rsqrt(tot / float(max(D, 1)) + eps);
        shInv = inv;
        R_inv[r] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = shInv;
    for (int c = int(tid); c < D; c += 128) {
        Y[row_off + c] = half(float(X[row_off + c]) * inv);
    }
}

kernel void fused_rms_norm_vjp_fp16(
    device const half* G [[buffer(0)]],
    device const half* Y [[buffer(1)]],
    device const float* R_inv [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant int& K [[buffer(4)]],
    constant int& B [[buffer(5)]],
    constant int& D [[buffer(6)]],
    constant int& pair_mode [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const int k = int(tgid.z);
    const int row_g = int(tgid.y);
    const int rows_per_k = (pair_mode != 0) ? (2 * B) : B;
    if (k >= K || row_g >= rows_per_k) return;
    const int y_row = (pair_mode != 0) ? (k * B + (row_g % B)) : (k * B + row_g);
    const int g_row = k * rows_per_k + row_g;
    const int y_off = y_row * D;
    const int g_off = g_row * D;

    threadgroup float shDot[4];
    threadgroup float shMean;
    float acc = 0.0f;
    for (int c = int(tid); c < D; c += 128) {
        acc = fma(float(G[g_off + c]), float(Y[y_off + c]), acc);
    }
    float s = simd_sum(acc);
    if (lane_id == 0) shDot[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        shMean = (shDot[0] + shDot[1] + shDot[2] + shDot[3]) / float(max(D, 1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean_gy = shMean;
    const float inv = R_inv[y_row];
    for (int c = int(tid); c < D; c += 128) {
        Out[g_off + c] = half((float(G[g_off + c]) - float(Y[y_off + c]) * mean_gy) * inv);
    }
}

kernel void fused_ndfa_act_grad_fp16(
    device const half* U [[buffer(0)]],
    device half* S_out [[buffer(1)]],
    device float* DS_out [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& act_code [[buffer(4)]],
    constant float& leaky_slope [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const int idx = int(gid);
    if (idx >= N) return;
    float u = float(U[idx]);
    float s, ds;
    if (act_code == 0) {
        float sig = 1.0f / (1.0f + exp(-u));
        s = u * sig;
        ds = sig * (1.0f + u * (1.0f - sig));
    } else if (act_code == 1) {
        bool pos = (u > 0.0f);
        s = pos ? u : (u * leaky_slope);
        ds = pos ? 1.0f : leaky_slope;
    } else {
        float sig = 1.0f / (1.0f + exp(-u));
        s = sig;
        ds = sig * (1.0f - sig);
    }
    S_out[idx] = half(s);
    DS_out[idx] = ds;
}
""";

_COMPILED_LIB: object | None = None
_DEVICE_TABLES: dict[torch.device, dict[str, Tensor]] = {}


def is_metal_available() -> bool:
    """Return True if Apple Silicon MPS and ``torch.mps.compile_shader`` are available."""
    return bool(
        torch.backends.mps.is_available()
        and hasattr(torch.mps, "compile_shader")
    )


def get_metal_lib() -> object:
    """Compile and cache the Metal shader library on first call."""
    global _COMPILED_LIB
    if _COMPILED_LIB is None:
        if not is_metal_available():
            raise RuntimeError("Metal shader compilation requires MPS and torch.mps.compile_shader")
        _COMPILED_LIB = torch.mps.compile_shader(_MSL_SOURCE)
    return _COMPILED_LIB


def get_metal_luts(device: torch.device) -> dict[str, Tensor]:
    """Return cached FP8 ordered-int8 -> float32 LUT and raw-uint8 -> float16 LUT on ``device``."""
    cached = _DEVICE_TABLES.get(device)
    if cached is not None:
        return cached

    ord_all = torch.arange(-128, 128, dtype=torch.int8)
    raw_s = torch.where(ord_all < 0, ord_all ^ 0x7F, ord_all)
    ord_lut_f32 = raw_s.view(torch.float8_e4m3fn).to(torch.float32)
    ord_lut_f32[0] = -448.0
    ord_lut_f32[255] = 448.0

    raw_u8 = torch.arange(256, dtype=torch.uint8)
    raw_lut_f16 = raw_u8.view(torch.float8_e4m3fn).to(torch.float16)
    raw_lut_f16[0x7F] = 0.0
    raw_lut_f16[0xFF] = 0.0

    tables = {
        "ord_lut_f32": ord_lut_f32.to(device=device),
        "raw_lut_f16": raw_lut_f16.to(device=device),
        "dummy_u8": torch.zeros(1, device=device, dtype=torch.uint8),
        "dummy_f16": torch.zeros(1, device=device, dtype=torch.float16),
        "dummy_f32": torch.zeros(1, device=device, dtype=torch.float32),
        "dummy_i8": torch.zeros(1, device=device, dtype=torch.int8),
        "dummy_i32": torch.zeros(1, device=device, dtype=torch.int32),
    }
    _DEVICE_TABLES[device] = tables
    return tables


def metal_pack_activations_bit1(x: Tensor, thresh: float = 0.0) -> Tensor:
    """Pack ``x > thresh`` (shape ``[B, I]``) into ``uint32`` tensor of shape ``[B, ceil(I/32)]``."""
    if x.device.type == "cuda":
        from .cuda_triton import cuda_pack_activations_bit1

        return cuda_pack_activations_bit1(x, thresh=thresh)
    B, I = int(x.shape[0]), int(x.shape[1])
    I_words = (I + 31) // 32
    if x.device.type == "mps" and is_metal_available() and x.dtype == torch.float16:
        lib = get_metal_lib()
        x_c = x.contiguous()
        out = torch.empty((B, I_words), device=x.device, dtype=torch.uint32)
        gx = ((I_words + 15) // 16) * 16
        gy = ((B + 15) // 16) * 16
        lib.pack_act_bits_u32(  # type: ignore[attr-defined]
            x_c,
            out.view(torch.int32),
            B,
            I,
            I_words,
            float(thresh),
            threads=(gx, gy, 1),
            group_size=(16, 16, 1),
        )
        return out

    bits = (x > thresh).to(torch.int64)
    pad = I_words * 32 - I
    if pad > 0:
        bits = torch.nn.functional.pad(bits, (0, pad))
    bits = bits.view(B, I_words, 32)
    shifts = torch.arange(32, device=x.device, dtype=torch.int64)
    packed = (bits << shifts).sum(dim=-1)
    return packed.to(torch.int32).view(torch.uint32)


def metal_unpack_activations_bit1(x_packed: Tensor, in_features: int, dtype: torch.dtype) -> Tensor:
    """Unpack ``uint32`` activation bit-cache ``[B, ceil(I/32)]`` back to ``[B, I]`` in ``dtype``."""
    if x_packed.device.type == "cuda":
        from .cuda_triton import cuda_unpack_activations_bit1

        return cuda_unpack_activations_bit1(x_packed, in_features, dtype)
    B, I_words = int(x_packed.shape[0]), int(x_packed.shape[1])
    s32 = x_packed.view(torch.int32).unsqueeze(-1)
    shifts = torch.arange(32, device=x_packed.device, dtype=torch.int32)
    bits = ((s32 >> shifts) & 1).view(B, I_words * 32)[:, :in_features]
    return bits.to(dtype)


GATE_BIT2_PROFILES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
    "gelu": ((-0.68, 0.0, 0.68), (-0.075, 0.24, 0.74, 1.05)),
    "silu": ((-1.28, -0.22, 0.68), (-0.065, 0.25, 0.64, 1.03)),
    "leaky_relu": ((-1.0, 0.0, 1.0), (0.05, 0.05, 1.0, 1.0)),
    "relu": ((-1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)),
}


def _bit2_profile(
    gate_mode: str, leaky_slope: float
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    if gate_mode == "leaky_relu":
        slp = float(leaky_slope)
        return (-1.0, 0.0, 1.0), (slp, slp, 1.0, 1.0)
    if gate_mode in GATE_BIT2_PROFILES:
        return GATE_BIT2_PROFILES[gate_mode]
    return GATE_BIT2_PROFILES["gelu"]


def metal_pack_activations_bit2(
    x: Tensor,
    *,
    gate_mode: str = "gelu",
    leaky_slope: float = 0.05,
) -> Tensor:
    """Pack smooth derivative codes (2 bits/neuron) into ``uint32`` of shape ``[B, ceil(H/16)]``."""
    if x.device.type == "cuda":
        from .cuda_triton import cuda_pack_activations_bit2

        return cuda_pack_activations_bit2(x, gate_mode=gate_mode, leaky_slope=leaky_slope)
    B, H = int(x.shape[0]), int(x.shape[1])
    H_words = (H + 15) // 16
    (t0, t1, t2), _ = _bit2_profile(gate_mode, leaky_slope)
    if x.device.type == "mps" and is_metal_available() and x.dtype == torch.float16 and B > 0 and H > 0:
        lib = get_metal_lib()
        x_c = x.contiguous()
        out = torch.empty((B, H_words), device=x.device, dtype=torch.uint32)
        gx = ((H_words + 15) // 16) * 16
        gy = ((B + 15) // 16) * 16
        lib.pack_activations_bit2_fp16(  # type: ignore[attr-defined]
            x_c,
            out.view(torch.int32),
            B,
            H,
            H_words,
            float(t0),
            float(t1),
            float(t2),
            threads=(gx, gy, 1),
            group_size=(16, 16, 1),
        )
        out._ap_gate_bits = 2  # type: ignore[attr-defined]
        return out

    xf = x.float()
    codes = torch.where(
        xf < t0,
        0,
        torch.where(xf < t1, 1, torch.where(xf < t2, 2, 3)),
    ).to(torch.int64)
    pad = H_words * 16 - H
    if pad > 0:
        codes = torch.nn.functional.pad(codes, (0, pad))
    codes = codes.view(B, H_words, 16)
    shifts = torch.arange(0, 32, 2, device=x.device, dtype=torch.int64)
    packed = (codes << shifts).sum(dim=-1)
    out = packed.to(torch.int32).view(torch.uint32)
    out._ap_gate_bits = 2  # type: ignore[attr-defined]
    return out


def metal_unpack_activations_bit2(
    x_packed: Tensor,
    features: int,
    *,
    gate_mode: str = "gelu",
    leaky_slope: float = 0.05,
    dtype: torch.dtype = torch.float16,
) -> Tensor:
    """Unpack 2-bit ``uint32`` smooth gate codes ``[B, ceil(H/16)]`` to derivative weights in ``dtype``."""
    if x_packed.device.type == "cuda":
        from .cuda_triton import cuda_unpack_activations_bit2

        return cuda_unpack_activations_bit2(
            x_packed, features, gate_mode=gate_mode, leaky_slope=leaky_slope, dtype=dtype
        )
    B, H_words = int(x_packed.shape[0]), int(x_packed.shape[1])
    _, vals = _bit2_profile(gate_mode, leaky_slope)
    s32 = x_packed.view(torch.int32).unsqueeze(-1)
    shifts = torch.arange(0, 32, 2, device=x_packed.device, dtype=torch.int32)
    codes = ((s32 >> shifts) & 3).view(B, H_words * 16)[:, :features]
    out_f = torch.where(
        codes == 0,
        float(vals[0]),
        torch.where(codes == 1, float(vals[1]), torch.where(codes == 2, float(vals[2]), float(vals[3]))),
    )
    return out_f.to(dtype)


def _is_bit2_gate_tensor(gate: Tensor, features: int, gate_mode: str) -> bool:
    if int(getattr(gate, "_ap_gate_bits", 0)) == 2:
        return True
    if gate.dtype == torch.uint32 and gate_mode in ("gelu", "silu"):
        w1 = (features + 31) // 32
        w2 = (features + 15) // 16
        return int(gate.shape[-1]) == w2 and w2 != w1
    return False


def metal_stateless_dfa_gate(
    e_out: Tensor,
    gate_bool: Tensor | None,
    out_features: int,
    seed_layer: int,
    gate_mode: str = "leaky_relu",
    leaky_slope: float = 0.05,
    gate_bits: int | None = None,
) -> Tensor:
    """Compute ``(e_out @ B_sign) * gate`` on MPS using 0 B of feedback matrix storage."""
    lib = get_metal_lib()
    dev = e_out.device
    B, C = int(e_out.shape[0]), int(e_out.shape[1])
    H = int(out_features)
    e_h = e_out.to(torch.float16).contiguous()
    out = torch.empty((B, H), device=dev, dtype=torch.float16)

    is_bit2 = (
        gate_bool is not None
        and gate_bool.numel() > 0
        and (
            gate_bits == 2
            or _is_bit2_gate_tensor(gate_bool, H, gate_mode)
            or (gate_mode in ("gelu", "silu") and gate_bool.dtype in (torch.float16, torch.float32))
        )
    )
    inv_sqrt_h = 1.0 / (float(H) ** 0.5)
    gx = ((H + 31) // 32) * 32
    gy = ((B + 31) // 32) * 4

    if is_bit2 and gate_bool is not None and gate_mode != "none":
        lib.simd_stateless_dfa_gate_fp16(  # type: ignore[attr-defined]
            e_h,
            get_metal_luts(dev)["dummy_u8"],
            out,
            B,
            C,
            H,
            int(seed_layer) & 0x7FFFFFFF,
            0,
            inv_sqrt_h,
            1.0,
            threads=(gx, gy, 1),
            group_size=(32, 4, 1),
        )
        if gate_bool.dtype == torch.uint32:
            return apply_packed_gate(
                out, gate_bool, gate_mode=gate_mode, leaky_slope=leaky_slope, gate_bits=2
            )
        return out * gate_bool.to(torch.float16)

    has_gate = (
        1
        if (
            gate_mode in ("relu", "leaky_relu")
            and gate_bool is not None
            and gate_bool.numel() > 0
        )
        else 0
    )

    if has_gate and gate_bool is not None and gate_bool.dtype == torch.uint32:
        h_words = int(gate_bool.shape[-1])
        slope = float(leaky_slope) if gate_mode == "leaky_relu" else 0.0
        lib.simd_stateless_dfa_gate_bit1_fp16(  # type: ignore[attr-defined]
            e_h,
            gate_bool.contiguous().view(torch.int32),
            out,
            B,
            C,
            H,
            h_words,
            int(seed_layer) & 0x7FFFFFFF,
            has_gate,
            inv_sqrt_h,
            slope,
            threads=(gx, gy, 1),
            group_size=(32, 4, 1),
        )
        return out

    if has_gate:
        assert gate_bool is not None
        g_u8 = gate_bool.contiguous().view(torch.uint8)
        slope = float(leaky_slope) if gate_mode == "leaky_relu" else 0.0
    else:
        g_u8 = get_metal_luts(dev)["dummy_u8"]
        slope = 1.0

    lib.simd_stateless_dfa_gate_fp16(  # type: ignore[attr-defined]
        e_h,
        g_u8,
        out,
        B,
        C,
        H,
        int(seed_layer) & 0x7FFFFFFF,
        has_gate,
        inv_sqrt_h,
        slope,
        threads=(gx, gy, 1),
        group_size=(32, 4, 1),
    )
    return out


def metal_stateless_dfa_gate_batched(
    e_out: Tensor,
    gates_stacked: Tensor | None,
    out_features: int,
    seeds_i32: Tensor,
    gate_mode: str = "leaky_relu",
    leaky_slope: float = 0.05,
    gate_bits: int | None = None,
) -> Tensor:
    """Compute ``(e_out @ B_sign_k) * gate_k`` in parallel for ``K`` same-width layers in 1 Metal launch.

    Args:
        e_out: ``(B, C)`` output error tensor on MPS.
        gates_stacked: ``(K, B, H)`` bool/uint8 or ``(K, B, H_words)`` uint32 gate tensor (or ``None``).
        out_features: Hidden width ``H`` shared by all ``K`` layers.
        seeds_i32: ``(K,)`` ``int32`` tensor of per-layer seeds on MPS.
    Returns:
        ``(K, B, H)`` ``float16`` tensor of hidden layer errors.
    """
    lib = get_metal_lib()
    dev = e_out.device
    K = int(seeds_i32.shape[0])
    B, C = int(e_out.shape[0]), int(e_out.shape[1])
    H = int(out_features)
    e_h = e_out.to(torch.float16).contiguous()
    seeds_c = seeds_i32.to(device=dev, dtype=torch.int32).contiguous()
    out = torch.empty((K, B, H), device=dev, dtype=torch.float16)

    is_bit2 = (
        gates_stacked is not None
        and gates_stacked.numel() > 0
        and (
            gate_bits == 2
            or _is_bit2_gate_tensor(gates_stacked, H, gate_mode)
            or (gate_mode in ("gelu", "silu") and gates_stacked.dtype in (torch.float16, torch.float32))
        )
    )
    inv_sqrt_h = 1.0 / (float(H) ** 0.5)
    gx = ((H + 31) // 32) * 32
    gy = ((B + 31) // 32) * 4

    if is_bit2 and gates_stacked is not None and gate_mode != "none":
        lib.simd_stateless_dfa_gate_batched_fp16(  # type: ignore[attr-defined]
            e_h,
            get_metal_luts(dev)["dummy_u8"],
            out,
            seeds_c,
            K,
            B,
            C,
            H,
            0,
            inv_sqrt_h,
            1.0,
            threads=(gx, gy, K),
            group_size=(32, 4, 1),
        )
        if gates_stacked.dtype == torch.uint32:
            out_2d = apply_packed_gate(
                out.reshape(K * B, H),
                gates_stacked.reshape(K * B, int(gates_stacked.shape[-1])),
                gate_mode=gate_mode,
                leaky_slope=leaky_slope,
                gate_bits=2,
            )
            return out_2d.view(K, B, H)
        return out * gates_stacked.to(torch.float16)

    has_gate = (
        1
        if (
            gate_mode in ("relu", "leaky_relu")
            and gates_stacked is not None
            and gates_stacked.numel() > 0
        )
        else 0
    )

    if has_gate and gates_stacked is not None and gates_stacked.dtype == torch.uint32:
        h_words = int(gates_stacked.shape[-1])
        slope = float(leaky_slope) if gate_mode == "leaky_relu" else 0.0
        lib.simd_stateless_dfa_gate_batched_bit1_fp16(  # type: ignore[attr-defined]
            e_h,
            gates_stacked.contiguous().view(torch.int32),
            out,
            seeds_c,
            K,
            B,
            C,
            H,
            h_words,
            has_gate,
            inv_sqrt_h,
            slope,
            threads=(gx, gy, K),
            group_size=(32, 4, 1),
        )
        return out

    if has_gate:
        assert gates_stacked is not None
        g_u8 = gates_stacked.contiguous().view(torch.uint8)
        slope = float(leaky_slope) if gate_mode == "leaky_relu" else 0.0
    else:
        g_u8 = get_metal_luts(dev)["dummy_u8"]
        slope = 1.0

    lib.simd_stateless_dfa_gate_batched_fp16(  # type: ignore[attr-defined]
        e_h,
        g_u8,
        out,
        seeds_c,
        K,
        B,
        C,
        H,
        has_gate,
        inv_sqrt_h,
        slope,
        threads=(gx, gy, K),
        group_size=(32, 4, 1),
    )
    return out


def apply_packed_gate(
    err: Tensor,
    gate_u32: Tensor,
    *,
    gate_mode: str = "leaky_relu",
    leaky_slope: float = 0.05,
    gate_bits: int | None = None,
) -> Tensor:
    """Multiply ``err`` ``(B, H)`` by 1-bit or 2-bit packed ``uint32`` gate."""
    if gate_u32.numel() == 0 or gate_mode == "none":
        return err
    b_sz, h_dim = int(err.shape[0]), int(err.shape[1])
    h_words = int(gate_u32.shape[1])
    is_bit2 = gate_bits == 2 or _is_bit2_gate_tensor(gate_u32, h_dim, gate_mode)
    if err.device.type == "cuda":
        from .cuda_triton import cuda_apply_packed_gate

        return cuda_apply_packed_gate(
            err, gate_u32, gate_mode=gate_mode, leaky_slope=leaky_slope, is_bit2=is_bit2
        )
    if is_bit2:
        _, (v0, v1, v2, v3) = _bit2_profile(gate_mode, leaky_slope)
        if err.device.type == "mps" and is_metal_available() and b_sz > 0 and h_dim > 0:
            lib = get_metal_lib()
            e_h = err if err.dtype == torch.float16 else err.to(torch.float16)
            out = torch.empty((b_sz, h_dim), device=err.device, dtype=torch.float16)
            gx = ((h_dim + 15) // 16) * 16
            gy = ((b_sz + 15) // 16) * 16
            lib.apply_packed_gate_bit2_fp16(  # type: ignore[attr-defined]
                e_h.contiguous(),
                gate_u32.contiguous().view(torch.int32),
                out,
                b_sz,
                h_dim,
                h_words,
                float(v0),
                float(v1),
                float(v2),
                float(v3),
                threads=(gx, gy, 1),
                group_size=(16, 16, 1),
            )
            return out if err.dtype == torch.float16 else out.to(err.dtype)
        g_dec = metal_unpack_activations_bit2(
            gate_u32, h_dim, gate_mode=gate_mode, leaky_slope=leaky_slope, dtype=err.dtype
        )
        return err * g_dec

    slope = float(leaky_slope) if gate_mode == "leaky_relu" else 0.0
    if err.device.type == "mps" and is_metal_available():
        lib = get_metal_lib()
        e_h = err if err.dtype == torch.float16 else err.to(torch.float16)
        out = torch.empty((b_sz, h_dim), device=err.device, dtype=torch.float16)
        gx = ((h_dim + 15) // 16) * 16
        gy = ((b_sz + 15) // 16) * 16
        lib.apply_packed_gate_fp16(  # type: ignore[attr-defined]
            e_h.contiguous(),
            gate_u32.contiguous().view(torch.int32),
            out,
            b_sz,
            h_dim,
            h_words,
            slope,
            threads=(gx, gy, 1),
            group_size=(16, 16, 1),
        )
        return out if err.dtype == torch.float16 else out.to(err.dtype)

    gate_bits_t = metal_unpack_activations_bit1(gate_u32, h_dim, err.dtype)
    return err * (gate_bits_t * (1.0 - slope) + slope)


def metal_quantize_fp8_activation(
    x: Tensor,
    *,
    x_scale: float = 1.0,
    quant_mode: str = "rtn",
    seed_step: int = 0,
) -> Tensor:
    """Quantize activation tensor ``x`` to ``float8_e4m3fn`` with ``x_scale`` via RTN or SR-ULP."""
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is None:
        return x
    inv_sc = 1.0 / max(float(x_scale), 1e-12)
    if quant_mode not in ("rtn", "sr_ulp"):
        raise ValueError(f"Unsupported act_quant_mode {quant_mode!r}")

    if x.device.type == "mps" and is_metal_available() and x.dtype == torch.float16 and x.numel() >= 256:
        lib = get_metal_lib()
        luts = get_metal_luts(x.device)
        n = int(x.numel())
        out_u8 = torch.empty(x.shape, device=x.device, dtype=torch.uint8)
        gx = ((n + 255) // 256) * 256
        lib.quantize_act_fp8_sr_ulp_kernel(  # type: ignore[attr-defined]
            x.contiguous(),
            out_u8,
            luts["ord_lut_f32"],
            n,
            float(inv_sc),
            int(seed_step) & 0x7FFFFFFF,
            1 if quant_mode == "sr_ulp" else 0,
            threads=(gx, 1, 1),
            group_size=(256, 1, 1),
        )
        return out_u8.view(fp8_dt)


def metal_quantize_fp8_activation_dynamic(
    x: Tensor,
    *,
    quant_mode: str = "rtn",
    seed_step: int = 0,
) -> tuple[Tensor, Tensor]:
    """Quantize ``x`` to ``float8_e4m3fn`` with dynamic power-of-2 scaling cleanly on GPU (zero ``.item()``)."""
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is None:
        return x, torch.ones((), device=x.device, dtype=torch.float32)
    if quant_mode not in ("rtn", "sr_ulp"):
        raise ValueError(f"Unsupported act_quant_mode {quant_mode!r}")

    if x.device.type == "mps" and is_metal_available() and x.dtype == torch.float16 and x.numel() >= 256:
        lib = get_metal_lib()
        luts = get_metal_luts(x.device)
        x_c = x.contiguous()
        n = int(x_c.numel())
        amax_h = x_c.abs().amax()
        scale_t = torch.empty((1,), device=x.device, dtype=torch.float32)
        out_u8 = torch.empty(x.shape, device=x.device, dtype=torch.uint8)
        gx = ((n + 255) // 256) * 256
        lib.quantize_act_fp8_dyn_pot_kernel(  # type: ignore[attr-defined]
            x_c,
            out_u8,
            luts["ord_lut_f32"],
            amax_h,
            scale_t,
            n,
            int(seed_step) & 0x7FFFFFFF,
            1 if quant_mode == "sr_ulp" else 0,
            threads=(gx, 1, 1),
            group_size=(256, 1, 1),
        )
        return out_u8.view(fp8_dt), scale_t.squeeze(0)

    amax_f = (
        x.detach().float().abs().amax()
        if x.numel() > 0
        else torch.zeros((), device=x.device, dtype=torch.float32)
    )
    ok = torch.isfinite(amax_f) & (amax_f > 1e-8)
    exp_t = torch.ceil(torch.log2((amax_f / 224.0).clamp_min(1e-12)))
    scale_t = torch.where(ok, torch.exp2(exp_t), torch.ones_like(amax_f))
    scaled = (x.float() / scale_t).clamp(-448.0, 448.0)
    if quant_mode == "rtn":
        return scaled.to(fp8_dt), scale_t

    mag_mask = torch.tensor(0x7F, device=x.device, dtype=torch.int8)
    q0 = scaled.to(fp8_dt)
    s0 = q0.view(torch.int8)
    o0 = torch.where(s0 < 0, s0 ^ mag_mask, s0).to(torch.int32)
    v0 = q0.float()
    diff = scaled - v0
    dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(torch.int32)
    o1 = (o0 + dir_s).clamp(-127, 126)
    o1_i8 = o1.to(torch.int8)
    s1 = torch.where(o1_i8 < 0, o1_i8 ^ mag_mask, o1_i8)
    v1 = s1.view(fp8_dt).float()
    prob = (diff.abs() / (v1 - v0).abs().clamp_min(1e-30)).clamp(0.0, 1.0)
    gen = torch.Generator(device="cpu").manual_seed(int(seed_step) & 0x7FFFFFFF)
    u = torch.rand(x.shape, generator=gen, device="cpu", dtype=torch.float32)
    if x.device.type != "cpu":
        u = u.to(x.device)
    o_new = torch.where(u < prob, o1_i8, o0.to(torch.int8)).clamp(-127, 126)
    return torch.where(o_new < 0, o_new ^ mag_mask, o_new).view(fp8_dt), scale_t


def metal_dequant_fp8_to_fp16(
    w_fp8: Tensor,
    w_scale: float = 1.0,
    w_row_shift: Tensor | None = None,
) -> Tensor:
    """De-quantize a 2D ``float8_e4m3fn`` weight matrix to ``float16`` in 1 Metal pass."""
    if (
        w_fp8.device.type == "mps"
        and is_metal_available()
        and w_fp8.ndim == 2
        and w_fp8.element_size() == 1
        and w_fp8.numel() > 0
    ):
        lib = get_metal_lib()
        luts = get_metal_luts(w_fp8.device)
        O, I = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        out = torch.empty((O, I), device=w_fp8.device, dtype=torch.float16)
        has_rs = 1 if w_row_shift is not None else 0
        rs_arg = (
            w_row_shift.contiguous().view(torch.int8)
            if w_row_shift is not None
            else luts["dummy_i8"]
        )
        gx = (((I + 3) // 4 + 63) // 64) * 64
        gy = ((O + 3) // 4) * 4
        lib.dequant_fp8_row_scale_f16(  # type: ignore[attr-defined]
            w_fp8.contiguous().view(torch.uint8),
            luts["raw_lut_f16"],
            rs_arg,
            out,
            O,
            I,
            float(w_scale),
            has_rs,
            threads=(gx, gy, 1),
            group_size=(64, 4, 1),
        )
        return out

    w = w_fp8.to(torch.float16)
    if float(w_scale) != 1.0:
        w.mul_(float(w_scale))
    if w_row_shift is not None:
        w.mul_(torch.exp2(w_row_shift.float()).to(torch.float16).unsqueeze(1))
    return w

    scaled = (x.float() * inv_sc).clamp(-448.0, 448.0)
    if quant_mode == "rtn":
        return scaled.to(fp8_dt)

    # Exact branchless Ordered-ULP SR in PyTorch for CPU/CUDA/small tensors
    mag_mask = torch.tensor(0x7F, device=x.device, dtype=torch.int8)
    q0 = scaled.to(fp8_dt)
    s0 = q0.view(torch.int8)
    o0 = torch.where(s0 < 0, s0 ^ mag_mask, s0).to(torch.int32)
    v0 = q0.float()
    diff = scaled - v0
    dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(torch.int32)
    o1 = (o0 + dir_s).clamp(-127, 126)
    o1_i8 = o1.to(torch.int8)
    s1 = torch.where(o1_i8 < 0, o1_i8 ^ mag_mask, o1_i8)
    v1 = s1.view(fp8_dt).float()
    prob = (diff.abs() / (v1 - v0).abs().clamp_min(1e-30)).clamp(0.0, 1.0)
    gen = torch.Generator(device="cpu").manual_seed(int(seed_step) & 0x7FFFFFFF)
    u = torch.rand(x.shape, generator=gen, device="cpu", dtype=torch.float32)
    if x.device.type != "cpu":
        u = u.to(x.device)
    o_new = torch.where(u < prob, o1_i8, o0.to(torch.int8)).clamp(-127, 126)
    return torch.where(o_new < 0, o_new ^ mag_mask, o_new).view(fp8_dt)


def metal_fp8_linear_forward(
    x: Tensor,
    w_fp8: Tensor,
    b_fp8: Tensor | None,
    w_scale: float,
    b_scale: float = 1.0,
    *,
    w_row_shift: Tensor | None = None,
) -> Tensor:
    """Compute ``F.linear(x, w_fp8 * w_scale * 2^w_row_shift, b_fp8 * b_scale)`` from 1-byte FP8 storage."""
    B, I = int(x.shape[0]), int(x.shape[1])
    O = int(w_fp8.shape[0])
    if x.device.type != "mps" or not is_metal_available():
        w_f = w_fp8.to(x.dtype) * w_scale
        if w_row_shift is not None:
            w_f = w_f * torch.exp2(w_row_shift.to(torch.float32)).to(x.dtype).unsqueeze(1)
        b_f = (b_fp8.to(x.dtype) * b_scale) if b_fp8 is not None else None
        return torch.nn.functional.linear(x, w_f, b_f)

    lib = get_metal_lib()
    luts = get_metal_luts(x.device)
    x_h = x.to(torch.float16).contiguous()
    w_u8 = w_fp8.contiguous().view(torch.uint8)
    has_bias = 1 if b_fp8 is not None else 0
    b_u8 = b_fp8.contiguous().view(torch.uint8) if b_fp8 is not None else luts["dummy_u8"]
    has_row_shift = 1 if w_row_shift is not None else 0
    rs_i8 = w_row_shift.contiguous().view(torch.int8) if w_row_shift is not None else luts["dummy_i8"]

    out = torch.empty((B, O), device=x.device, dtype=torch.float16)
    if B >= 32 and O >= 32 and (O * I >= 16384 or B >= 64):
        gx = ((O + 63) // 64) * 32
        gy = ((B + 63) // 64) * 8
        lib.simd_fp8_linear_forward_64x64(  # type: ignore[attr-defined]
            x_h,
            w_u8,
            b_u8,
            luts["raw_lut_f16"],
            rs_i8,
            out,
            B,
            O,
            I,
            has_bias,
            float(w_scale),
            float(b_scale),
            has_row_shift,
            threads=(gx, gy, 1),
            group_size=(32, 8, 1),
        )
    else:
        gx = ((O + 31) // 32) * 32
        gy = ((B + 31) // 32) * 4
        lib.simd_fp8_linear_forward_32x32(  # type: ignore[attr-defined]
            x_h,
            w_u8,
            b_u8,
            luts["raw_lut_f16"],
            rs_i8,
            out,
            B,
            O,
            I,
            has_bias,
            float(w_scale),
            float(b_scale),
            has_row_shift,
            threads=(gx, gy, 1),
            group_size=(32, 4, 1),
        )
    return out if x.dtype == torch.float16 else out.to(x.dtype)


def metal_fused_linear_epilogue_forward(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    *,
    w_scale: float = 1.0,
    b_scale: float = 1.0,
    w_row_shift: Tensor | None = None,
    act_mode: str = "none",
    leaky_slope: float = 0.05,
    need_gate_bit1: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Run fused 64x64 GEMM + bias + activation + optional 1-bit uint32 gate packing."""
    orig_shape = x.shape
    in_features = int(orig_shape[-1])
    x_2d = x.reshape(-1, in_features)
    B = int(x_2d.shape[0])
    O = int(weight.shape[0])
    I = in_features
    is_fp8 = weight.element_size() == 1
    act_code = 1 if act_mode == "relu" else (2 if act_mode == "leaky_relu" else 0)
    o_words = (O + 31) // 32

    if (
        x_2d.device.type == "mps"
        and is_metal_available()
        and (is_fp8 or weight.dtype == torch.float16)
        and B > 0
        and O > 0
        and I > 0
    ):
        lib = get_metal_lib()
        luts = get_metal_luts(x_2d.device)
        x_h = x_2d.to(torch.float16).contiguous()
        out_2d = torch.empty((B, O), device=x_2d.device, dtype=torch.float16)
        gate_u32 = (
            torch.empty((B, o_words), device=x_2d.device, dtype=torch.uint32)
            if need_gate_bit1
            else None
        )
        gate_arg = gate_u32.view(torch.int32) if gate_u32 is not None else luts["dummy_i32"]
        has_bias = 1 if bias is not None else 0
        gx = ((O + 63) // 64) * 32
        gy = ((B + 63) // 64) * 8

        if is_fp8:
            w_u8 = weight.contiguous().view(torch.uint8)
            b_u8 = bias.contiguous().view(torch.uint8) if bias is not None else luts["dummy_u8"]
            has_row_shift = 1 if w_row_shift is not None else 0
            rs_i8 = w_row_shift.contiguous().view(torch.int8) if w_row_shift is not None else luts["dummy_i8"]
            lib.simd_fp8_fused_epilogue_64x64(  # type: ignore[attr-defined]
                x_h,
                w_u8,
                b_u8,
                luts["raw_lut_f16"],
                rs_i8,
                out_2d,
                gate_arg,
                B,
                O,
                I,
                o_words,
                has_bias,
                float(w_scale),
                float(b_scale),
                has_row_shift,
                act_code,
                float(leaky_slope),
                1 if need_gate_bit1 else 0,
                threads=(gx, gy, 1),
                group_size=(32, 8, 1),
            )
        else:
            w_h = weight.contiguous()
            b_h = bias.contiguous() if bias is not None else luts["dummy_f16"]
            lib.simd_fp16_fused_epilogue_64x64(  # type: ignore[attr-defined]
                x_h,
                w_h,
                b_h,
                out_2d,
                gate_arg,
                B,
                O,
                I,
                o_words,
                has_bias,
                act_code,
                float(leaky_slope),
                1 if need_gate_bit1 else 0,
                threads=(gx, gy, 1),
                group_size=(32, 8, 1),
            )
        out = out_2d.reshape(*orig_shape[:-1], O)
        if x.dtype != torch.float16 and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            out = out.to(x.dtype)
        return out, gate_u32

    compute_dt = (
        x.dtype
        if x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        else torch.float16
    )
    if is_fp8:
        w_tmp = weight.to(compute_dt) * float(w_scale)
        if w_row_shift is not None:
            w_tmp = w_tmp * torch.exp2(w_row_shift.to(torch.float32)).to(compute_dt).unsqueeze(1)
        b_tmp = (bias.to(compute_dt) * float(b_scale)) if bias is not None else None
    else:
        w_tmp = weight.to(compute_dt)
        b_tmp = bias.to(compute_dt) if bias is not None else None
    z_2d = torch.nn.functional.linear(x_2d.to(compute_dt), w_tmp, b_tmp)
    gate_u32 = metal_pack_activations_bit1(z_2d, thresh=0.0) if need_gate_bit1 else None
    if act_mode == "relu":
        y_2d = torch.nn.functional.relu(z_2d)
    elif act_mode == "leaky_relu":
        y_2d = torch.nn.functional.leaky_relu(z_2d, negative_slope=float(leaky_slope))
    else:
        y_2d = z_2d
    out = y_2d.reshape(*orig_shape[:-1], O)
    if out.dtype != x.dtype and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
        out = out.to(x.dtype)
    return out, gate_u32


def metal_newton_schulz_ortho(g_mat: Tensor, ns_steps: int = 3) -> Tensor:
    """Compute zero-state Newton-Schulz semi-orthogonalization on MPS Metal/AMX."""
    M, N = int(g_mat.shape[0]), int(g_mat.shape[1])
    if M == 0 or N == 0:
        return g_mat
    if (
        g_mat.dtype == torch.float16
        and g_mat.device.type == "mps"
        and is_metal_available()
        and min(M, N) <= 64
    ):
        lib = get_metal_lib()
        tr = M > N
        x_io = g_mat.T.contiguous() if tr else g_mat.contiguous()
        m_s, n_l = int(x_io.shape[0]), int(x_io.shape[1])
        if m_s <= 32:
            lib.simd_ns_ortho_inplace_small32(  # type: ignore[attr-defined]
                x_io,
                m_s,
                n_l,
                int(ns_steps),
                threads=(32, 4, 1),
                group_size=(32, 4, 1),
            )
        else:
            lib.simd_ns_ortho_inplace_small64(  # type: ignore[attr-defined]
                x_io,
                m_s,
                n_l,
                int(ns_steps),
                threads=(32, 4, 1),
                group_size=(32, 4, 1),
            )
        return x_io.T.contiguous() if tr else x_io

    a_c, b_c, c_c = 3.4445, -4.7750, 2.0315
    tr = M > N
    x = g_mat.T if tr else g_mat
    if g_mat.dtype == torch.float32:
        x = x * torch.rsqrt(x.square().sum() + 1e-12)
        for _ in range(int(ns_steps)):
            a = x @ x.T
            b_mat = torch.addmm(a, a, a, beta=b_c, alpha=c_c)
            x = torch.addmm(x, b_mat, x, beta=a_c, alpha=1.0)
        return (x.T if tr else x).contiguous()

    xf = x.float()
    x_h = (xf * torch.rsqrt(xf.square().sum() + 1e-12)).to(torch.float16)
    for _ in range(int(ns_steps)):
        a = x_h @ x_h.T
        b_mat = torch.addmm(a, a, a, beta=b_c, alpha=c_c)
        x_h = torch.addmm(x_h, b_mat, x_h, beta=a_c, alpha=1.0)
    out = x_h.T if tr else x_h
    if out.dtype != g_mat.dtype:
        out = out.to(g_mat.dtype)
    return out.contiguous()


def metal_newton_schulz_ortho_batched(g_batched: Tensor, ns_steps: int = 3) -> Tensor:
    """Compute batched zero-state Newton-Schulz semi-orthogonalization for ``(K, M, N)`` tensors."""
    K, M, N = int(g_batched.shape[0]), int(g_batched.shape[1]), int(g_batched.shape[2])
    if K == 0 or M == 0 or N == 0:
        return g_batched
    if (
        g_batched.dtype == torch.float16
        and g_batched.device.type == "mps"
        and is_metal_available()
        and min(M, N) <= 64
    ):
        lib = get_metal_lib()
        tr = M > N
        x_io = g_batched.transpose(1, 2).contiguous() if tr else g_batched.contiguous()
        m_s, n_l = int(x_io.shape[1]), int(x_io.shape[2])
        if m_s <= 32:
            lib.simd_ns_ortho_batched_small32(  # type: ignore[attr-defined]
                x_io,
                K,
                m_s,
                n_l,
                int(ns_steps),
                threads=(32, 4, K),
                group_size=(32, 4, 1),
            )
        else:
            lib.simd_ns_ortho_batched_small64(  # type: ignore[attr-defined]
                x_io,
                K,
                m_s,
                n_l,
                int(ns_steps),
                threads=(32, 4, K),
                group_size=(32, 4, 1),
            )
        return x_io.transpose(1, 2).contiguous() if tr else x_io
    a_c, b_c, c_c = 3.4445, -4.7750, 2.0315
    tr = M > N
    x = g_batched.transpose(1, 2) if tr else g_batched
    if g_batched.dtype == torch.float32:
        x = x * torch.rsqrt(x.square().sum(dim=(1, 2), keepdim=True) + 1e-12)
        for _ in range(int(ns_steps)):
            a = torch.bmm(x, x.transpose(1, 2))
            b_mat = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
            x = torch.baddbmm(x, b_mat, x, beta=a_c, alpha=1.0)
        return (x.transpose(1, 2) if tr else x).contiguous()

    xf = x.float()
    x_h = (xf * torch.rsqrt(xf.square().sum(dim=(1, 2), keepdim=True) + 1e-12)).to(torch.float16)
    for _ in range(int(ns_steps)):
        a = torch.bmm(x_h, x_h.transpose(1, 2))
        b_mat = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
        x_h = torch.baddbmm(x_h, b_mat, x_h, beta=a_c, alpha=1.0)
    out = x_h.transpose(1, 2) if tr else x_h
    if out.dtype != g_batched.dtype:
        out = out.to(g_batched.dtype)
    return out.contiguous()


_GROUP_PARAM_CACHE: dict[tuple, tuple[Tensor, Tensor]] = {}


def _build_group_param_tensors(
    K: int,
    *,
    dev: torch.device,
    seed_steps: list[int],
    w_ord_lims_list: list[tuple[int, int]],
    b_ord_lims_list: list[tuple[int, int]],
    has_bias_flags: list[int],
    row_rms_flags: Sequence[bool | int],
    f_rows: list[list[float]],
) -> tuple[Tensor, Tensor, int]:
    """Return cached float32 (K, 12) + int32 (K, 8) metadata on ``dev`` and step ``seed_base``."""
    s0 = int(seed_steps[0]) & 0x7FFFFFFF
    i_key = tuple(
        (
            ((int(seed_steps[k]) & 0x7FFFFFFF) - s0) & 0x7FFFFFFF,
            (((int(seed_steps[k]) + 7919) & 0x7FFFFFFF) - s0) & 0x7FFFFFFF,
            int(w_ord_lims_list[k][0]),
            int(w_ord_lims_list[k][1]),
            int(b_ord_lims_list[k][0]),
            int(b_ord_lims_list[k][1]),
            int(has_bias_flags[k]),
            int(row_rms_flags[k])
            if (isinstance(row_rms_flags[k], int) and not isinstance(row_rms_flags[k], bool))
            else (1 if row_rms_flags[k] else 0),
        )
        for k in range(K)
    )
    f_key = tuple(tuple(float(v) for v in r) for r in f_rows)
    key = (dev, K, f_key, i_key)
    cached = _GROUP_PARAM_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1], s0

    if len(_GROUP_PARAM_CACHE) >= 256:
        _GROUP_PARAM_CACHE.clear()
    fp_t = torch.tensor(f_rows, dtype=torch.float32).to(dev, non_blocking=True)
    ip_t = torch.tensor(i_key, dtype=torch.int32).to(dev, non_blocking=True)
    _GROUP_PARAM_CACHE[key] = (fp_t, ip_t)
    return fp_t, ip_t, s0


def _dispatch_group_writeback_half_or_fp8(
    lib: object,
    luts: dict[str, Tensor],
    dev: torch.device,
    w_storages: list[Tensor],
    b_storages: list[Tensor | None],
    grad_or_ortho: Tensor,
    b_vec: Tensor | None,
    *,
    is_fp8: bool,
    is_ortho: bool,
    O: int,
    I: int,
    seed_steps: list[int],
    w_ord_lims_list: list[tuple[int, int]],
    b_ord_lims_list: list[tuple[int, int]],
    row_rms_flags: Sequence[bool | int],
    f_rows: list[list[float]],
    w_pack: Tensor | None = None,
    b_pack: Tensor | None = None,
) -> None:
    """Execute 3D-grid packed (1 launch) or 8-way multi-buffer (ceil(K/8) launches) SR-ULP writeback."""
    K = len(w_storages)
    has_bias_flags = [1 if b is not None else 0 for b in b_storages]
    fp_t, ip_t, seed_base = _build_group_param_tensors(
        K,
        dev=dev,
        seed_steps=seed_steps,
        w_ord_lims_list=w_ord_lims_list,
        b_ord_lims_list=b_ord_lims_list,
        has_bias_flags=has_bias_flags,
        row_rms_flags=row_rms_flags,
        f_rows=f_rows,
    )
    grad_c = grad_or_ortho.contiguous()
    if b_vec is not None:
        b_vec_c = b_vec.contiguous()
    else:
        b_vec_c = luts["dummy_f16"]

    if w_pack is not None:
        if not is_fp8:
            b_arg = b_pack if b_pack is not None else luts["dummy_f16"]
            fn = lib.fused_ortho_sr_ulp_packed_fp16 if is_ortho else lib.fused_row_rms_grad_sr_ulp_packed_fp16  # type: ignore[attr-defined]
            fn(
                w_pack,
                b_arg,
                grad_c,
                b_vec_c,
                fp_t,
                ip_t,
                K,
                O,
                I,
                seed_base,
                threads=(128, O, K),
                group_size=(128, 1, 1),
            )
        else:
            b_arg = b_pack.view(torch.int8) if b_pack is not None else luts["dummy_i8"]
            fn = lib.fused_ortho_sr_ulp_packed_fp8 if is_ortho else lib.fused_row_rms_grad_sr_ulp_packed_fp8  # type: ignore[attr-defined]
            fn(
                w_pack.view(torch.int8),
                b_arg,
                grad_c,
                b_vec_c,
                fp_t,
                ip_t,
                K,
                O,
                I,
                seed_base,
                threads=(128, O, K),
                group_size=(128, 1, 1),
            )
        return

    dummy_w = luts["dummy_i8"] if is_fp8 else luts["dummy_f16"]
    dummy_b = luts["dummy_i8"] if is_fp8 else luts["dummy_f16"]
    for s in range(0, K, 8):
        e = min(s + 8, K)
        kc = e - s
        if not is_fp8:
            ws_args = [w_storages[j] for j in range(s, e)] + [dummy_w] * (8 - kc)
            bs_args = [
                (b_storages[j] if b_storages[j] is not None else dummy_b) for j in range(s, e)
            ] + [dummy_b] * (8 - kc)
            fn = lib.fused_ortho_sr_ulp_group8_fp16 if is_ortho else lib.fused_row_rms_grad_sr_ulp_group8_fp16  # type: ignore[attr-defined]
        else:
            ws_args = [w_storages[j].view(torch.int8) for j in range(s, e)] + [dummy_w] * (8 - kc)
            bs_args = [
                (b_storages[j].view(torch.int8) if b_storages[j] is not None else dummy_b)
                for j in range(s, e)
            ] + [dummy_b] * (8 - kc)
            fn = lib.fused_ortho_sr_ulp_group8_fp8 if is_ortho else lib.fused_row_rms_grad_sr_ulp_group8_fp8  # type: ignore[attr-defined]

        b_step_slice = b_vec_c[s:e] if b_vec is not None else b_vec_c
        fn(
            *ws_args,
            *bs_args,
            grad_c[s:e],
            b_step_slice,
            fp_t[s:e],
            ip_t[s:e],
            kc,
            O,
            I,
            seed_base,
            threads=(128, O, kc),
            group_size=(128, 1, 1),
        )


def _stack_x_as(x_list: list[Tensor], target_dtype: torch.dtype) -> Tensor:
    """Stack ``x_list`` (decoding any per-token ``_ap_row_shift``) into ``target_dtype``."""
    if any(getattr(x, "_ap_row_shift", None) is not None for x in x_list):
        decoded = []
        for x in x_list:
            rs = getattr(x, "_ap_row_shift", None)
            if rs is not None:
                f = x.float() * torch.exp2(rs.float()).unsqueeze(1)
                decoded.append(f if target_dtype == torch.float32 else f.to(target_dtype))
            else:
                decoded.append(x if x.dtype == target_dtype else x.to(target_dtype))
        return torch.stack(decoded, dim=0)
    d0 = x_list[0].dtype
    if all(x.dtype == d0 for x in x_list):
        stacked = torch.stack(x_list, dim=0)
        return stacked if d0 == target_dtype else stacked.to(target_dtype)
    return torch.stack(
        [x if x.dtype == target_dtype else x.to(target_dtype) for x in x_list], dim=0
    )


_FP16_GEMM_CHUNK_ELEMS = 16_777_216


def _prepare_fp16_gemm_inputs(
    e_l: Tensor,
    x_in: Tensor,
    B: int,
    x_scale: float,
) -> tuple[Tensor, Tensor, float]:
    """Scale ``(e_l, x_in)`` by exact powers of 2 to avoid FP16 subnormal underflow and overflow."""
    act_rs = getattr(x_in, "_ap_row_shift", None)
    x_sc_t = getattr(x_in, "_ap_scale_t", None)
    eff_x_sc_f = float(x_sc_t.item()) if (isinstance(x_sc_t, Tensor) and x_scale == 1.0) else float(x_scale)
    if act_rs is not None:
        x_f32 = x_in.float() * (eff_x_sc_f * torch.exp2(act_rs.float())).unsqueeze(1)
        x_amax = float(x_f32.abs().amax().item()) if x_f32.numel() > 0 else 0.0
        eff_x_scale = 1.0
        x_h0 = None
    else:
        x_f32 = None
        x_h0 = x_in if x_in.dtype == torch.float16 else x_in.to(torch.float16)
        x_amax = float(x_h0.abs().amax().item()) if x_h0.numel() > 0 else 0.0
        eff_x_scale = eff_x_sc_f
    e_amax = float(e_l.abs().amax().item()) if e_l.numel() > 0 else 0.0

    if math.isfinite(x_amax) and x_amax > 1e-12:
        k_x = max(-12, min(12, int(math.floor(math.log2(4.0 / x_amax)))))
        x_pre = float(2.0 ** k_x)
    else:
        x_pre = 1.0

    x_top = max(x_amax * x_pre, 1e-12) if (math.isfinite(x_amax) and x_amax > 0.0) else 1.0
    max_prod = min(4096.0, max(0.5, 32768.0 / max(float(B), 1.0)))
    e_tgt = min(2048.0, max_prod / x_top)
    if math.isfinite(e_amax) and e_amax > 1e-20:
        k_e = max(-14, min(20, int(math.floor(math.log2(e_tgt / e_amax)))))
        e_pre = float(2.0 ** k_e)
    else:
        e_pre = 1.0

    if e_l.dtype == torch.float32 or e_pre != 1.0:
        e_h = (e_l.float() * e_pre).to(torch.float16)
    else:
        e_h = e_l
    if x_f32 is not None:
        x_h = (x_f32 * x_pre).to(torch.float16)
    else:
        assert x_h0 is not None
        x_h = x_h0 if x_pre == 1.0 else (x_h0 * x_pre)
    inv_b = eff_x_scale / (max(float(B), 1.0) * e_pre * x_pre)
    return e_h, x_h, inv_b


def _prepare_fp16_gemm_inputs_gpu(
    e_l: Tensor,
    x_in: Tensor,
    B: int,
    x_scale: float | Tensor = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sync-free GPU power-of-2 pre-scaling of ``(e_l, x_in)`` returning ``(e_h, x_h, inv_b_t)``."""
    dev = e_l.device
    act_rs = getattr(x_in, "_ap_row_shift", None)
    x_sc_t_attr = getattr(x_in, "_ap_scale_t", None)
    if isinstance(x_scale, Tensor):
        x_sc_t = x_scale.to(device=dev, dtype=torch.float32).reshape(())
    elif isinstance(x_sc_t_attr, Tensor) and float(x_scale) == 1.0:
        x_sc_t = x_sc_t_attr.to(device=dev, dtype=torch.float32).reshape(())
    else:
        x_sc_t = torch.tensor(float(x_scale), device=dev, dtype=torch.float32)

    if act_rs is not None:
        x_f32 = x_in.float() * (x_sc_t * torch.exp2(act_rs.float())).unsqueeze(1)
        x_amax = (
            x_f32.abs().amax()
            if x_f32.numel() > 0
            else torch.zeros((), device=dev, dtype=torch.float32)
        )
        eff_sc_t = torch.ones((), device=dev, dtype=torch.float32)
        x_h0 = None
    else:
        x_f32 = None
        x_h0 = x_in if x_in.dtype == torch.float16 else x_in.to(torch.float16)
        x_amax = (
            x_h0.abs().amax().to(torch.float32)
            if x_h0.numel() > 0
            else torch.zeros((), device=dev, dtype=torch.float32)
        )
        eff_sc_t = x_sc_t
    e_amax = (
        e_l.abs().amax().to(torch.float32)
        if e_l.numel() > 0
        else torch.zeros((), device=dev, dtype=torch.float32)
    )

    x_ok = torch.isfinite(x_amax) & (x_amax > 1e-12)
    k_x = torch.floor(torch.log2((4.0 / x_amax.clamp_min(1e-12)).clamp_min(1e-12))).clamp(-12.0, 12.0)
    x_pre = torch.where(x_ok, torch.exp2(k_x), torch.ones_like(k_x))

    x_top = torch.where(
        torch.isfinite(x_amax) & (x_amax > 0.0),
        (x_amax * x_pre).clamp_min(1e-12),
        torch.ones_like(x_amax),
    )
    max_prod = min(4096.0, max(0.5, 32768.0 / max(float(B), 1.0)))
    e_tgt = torch.clamp(max_prod / x_top, max=2048.0)

    e_ok = torch.isfinite(e_amax) & (e_amax > 1e-20)
    k_e_max = 15.0 if e_l.dtype == torch.float16 else 20.0
    k_e = torch.floor(torch.log2((e_tgt / e_amax.clamp_min(1e-20)).clamp_min(1e-20))).clamp(-14.0, k_e_max)
    e_pre = torch.where(e_ok, torch.exp2(k_e), torch.ones_like(k_e))

    if e_l.dtype == torch.float16:
        e_h = e_l * e_pre.to(torch.float16)
    else:
        e_h = (e_l.float() * e_pre).to(torch.float16)

    if x_f32 is not None:
        x_h = (x_f32 * x_pre).to(torch.float16)
    else:
        assert x_h0 is not None
        x_h = x_h0 * x_pre.to(torch.float16)

    inv_b_t = (eff_sc_t / (max(float(B), 1.0) * e_pre * x_pre)).reshape(1).contiguous()
    return e_h, x_h, inv_b_t


def _compute_ortho_eff_lr(
    base_eff_lr: float,
    O: int,
    I: int,
    w_scale: float,
    w_lim: float,
    is_fp8: bool,
    has_rs: bool,
    step_cap: float | None,
    w_max: float | None,
) -> float:
    """Apply trust-region step cap (or default FP8 safety cap) to orthogonalized LR."""
    if step_cap is not None:
        w_max_eff = (
            float(w_max)
            if w_max is not None
            else ((float(w_scale) * float(w_lim)) if is_fp8 else float(w_lim))
        )
        return min(base_eff_lr, float(step_cap) * w_max_eff * math.sqrt(float(max(O, I))))
    if is_fp8 and not has_rs:
        return min(base_eff_lr, 0.12 * float(w_scale) * 448.0 * math.sqrt(float(max(O, I))))
    return base_eff_lr


def metal_fused_sr_ulp_from_grad_group(
    w_storages: list[Tensor],
    b_storages: list[Tensor | None],
    g_sum_batched: Tensor,
    b_grad_batched: Tensor | None = None,
    *,
    lr: float,
    weight_decay: float,
    w_scales: list[float],
    b_scales: list[float],
    w_lims: list[float],
    b_lims: list[float],
    w_ord_lims_list: list[tuple[int, int]],
    b_ord_lims_list: list[tuple[int, int]],
    seed_steps: list[int],
    row_rms_flags: list[bool],
    rms_div: float = 3.0,
    ortho_mode: bool = False,
    ns_steps: int = 3,
    ortho_step_scale: float = 1.0,
    w_row_shifts: list[Tensor | None] | None = None,
    grad_divisor: float = 1.0,
    w_pack: Tensor | None = None,
    b_pack: Tensor | None = None,
    step_cap: float | None = None,
    w_maxs: list[float] | None = None,
    w_rms_scaling: str = "fan_in",
) -> None:
    """Execute batched Newton-Schulz or Row-RMS + SR-ULP writeback from precomputed ``(K, O, I)`` grads."""
    K = len(w_storages)
    if K == 0:
        return
    lib = get_metal_lib()
    dev = w_storages[0].device
    luts = get_metal_luts(dev)
    O, I = int(w_storages[0].shape[0]), int(w_storages[0].shape[1])
    elem_sz = w_storages[0].element_size()
    is_fp8 = elem_sz == 1
    is_fp32 = elem_sz == 4
    any_bias = any(b is not None for b in b_storages)
    has_any_rs = w_row_shifts is not None and any(rs is not None for rs in w_row_shifts)
    rms_code = 1 if w_rms_scaling == "fan_in" else 2
    row_rms_modes = [rms_code if f else 0 for f in row_rms_flags]

    if ortho_mode:
        aspect = 0.22 * math.sqrt(max(1.0, float(O) / max(float(I), 1.0))) * float(ortho_step_scale)
        base_eff_lr = float(lr) * aspect
        lr_b = float(lr) * float(ortho_step_scale)
        wd_eff = float(lr) * float(weight_decay)

        if is_fp32:
            g_f = g_sum_batched if g_sum_batched.dtype == torch.float32 else g_sum_batched.float()
            ortho_b = metal_newton_schulz_ortho_batched(g_f, ns_steps=ns_steps)
            if any_bias and b_grad_batched is not None:
                bm = b_grad_batched.float()
                b_step_b = (bm * torch.rsqrt(bm.square().mean(dim=-1, keepdim=True) + 1e-4) * 0.15).contiguous()
            else:
                b_step_b = None
            for k in range(K):
                b_st = b_storages[k]
                has_b = 1 if b_st is not None else 0
                b_buf = b_st.view(torch.int32) if b_st is not None else luts["dummy_i32"]
                b_step = b_step_b[k] if (has_b and b_step_b is not None) else luts["dummy_f32"]
                eff_lr_k = _compute_ortho_eff_lr(
                    base_eff_lr,
                    O,
                    I,
                    float(w_scales[k]),
                    float(w_lims[k]),
                    is_fp8=False,
                    has_rs=False,
                    step_cap=step_cap,
                    w_max=(float(w_maxs[k]) if w_maxs is not None else None),
                )
                lib.fused_ortho_sr_ulp_fp32(  # type: ignore[attr-defined]
                    w_storages[k].view(torch.int32),
                    ortho_b[k],
                    O,
                    I,
                    int(w_ord_lims_list[k][0]),
                    int(w_ord_lims_list[k][1]),
                    eff_lr_k,
                    float(w_lims[k]),
                    wd_eff,
                    b_buf,
                    b_step,
                    has_b,
                    int(b_ord_lims_list[k][0]),
                    int(b_ord_lims_list[k][1]),
                    lr_b,
                    float(b_lims[k]),
                    threads=(128, O, 1),
                    group_size=(128, 1, 1),
                )
            return

        g_h = g_sum_batched if g_sum_batched.dtype == torch.float16 else g_sum_batched.to(torch.float16)
        ortho_h = metal_newton_schulz_ortho_batched(g_h, ns_steps=ns_steps)
        if any_bias and b_grad_batched is not None:
            bm_h = b_grad_batched.to(torch.float16)
            b_step_h = (
                bm_h
                * torch.rsqrt(bm_h.float().square().mean(dim=-1, keepdim=True) + 1e-4).to(torch.float16)
                * 0.15
            ).contiguous()
        else:
            b_step_h = None

        if not has_any_rs:
            f_rows = []
            for k in range(K):
                eff_lr_k = _compute_ortho_eff_lr(
                    base_eff_lr,
                    O,
                    I,
                    float(w_scales[k]),
                    float(w_lims[k]),
                    is_fp8=is_fp8,
                    has_rs=False,
                    step_cap=step_cap,
                    w_max=(float(w_maxs[k]) if w_maxs is not None else None),
                )
                f_rows.append(
                    [
                        eff_lr_k,
                        float(w_lims[k]),
                        wd_eff,
                        lr_b,
                        float(b_lims[k]),
                        float(w_scales[k]),
                        float(b_scales[k]),
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ]
                )
            _dispatch_group_writeback_half_or_fp8(
                lib,
                luts,
                dev,
                w_storages,
                b_storages,
                ortho_h,
                b_step_h,
                is_fp8=is_fp8,
                is_ortho=True,
                O=O,
                I=I,
                seed_steps=seed_steps,
                w_ord_lims_list=w_ord_lims_list,
                b_ord_lims_list=b_ord_lims_list,
                row_rms_flags=row_rms_flags,
                f_rows=f_rows,
                w_pack=w_pack,
                b_pack=b_pack,
            )
            return

        for k in range(K):
            seed_w = int(seed_steps[k]) & 0x7FFFFFFF
            seed_b = (int(seed_steps[k]) + 7919) & 0x7FFFFFFF
            b_st = b_storages[k]
            has_b = 1 if b_st is not None else 0
            b_step = b_step_h[k] if (has_b and b_step_h is not None) else luts["dummy_f16"]
            b_buf_i8 = b_st.view(torch.int8) if b_st is not None else luts["dummy_i8"]
            rs_k = w_row_shifts[k] if w_row_shifts is not None else None
            has_rs = 1 if rs_k is not None else 0
            rs_arg = rs_k.contiguous().view(torch.int8) if rs_k is not None else luts["dummy_i8"]
            eff_lr_k = _compute_ortho_eff_lr(
                base_eff_lr,
                O,
                I,
                float(w_scales[k]),
                float(w_lims[k]),
                is_fp8=is_fp8,
                has_rs=bool(has_rs),
                step_cap=step_cap,
                w_max=(float(w_maxs[k]) if w_maxs is not None else None),
            )
            lib.fused_ortho_sr_ulp_fp8(  # type: ignore[attr-defined]
                w_storages[k].view(torch.int8),
                ortho_h[k],
                luts["ord_lut_f32"],
                rs_arg,
                O,
                I,
                seed_w,
                int(w_ord_lims_list[k][0]),
                int(w_ord_lims_list[k][1]),
                eff_lr_k,
                float(w_scales[k]),
                wd_eff,
                b_buf_i8,
                b_step,
                has_b,
                int(b_ord_lims_list[k][0]),
                int(b_ord_lims_list[k][1]),
                lr_b,
                float(b_scales[k]),
                seed_b,
                has_rs,
                threads=(128, O, 1),
                group_size=(128, 1, 1),
            )
        return

    inv_div = 1.0 / max(float(grad_divisor), 1e-12)
    wd_eff = float(lr) * float(weight_decay)
    cap_f = float(step_cap) if (step_cap is not None and float(step_cap) > 0.0) else 0.0
    if is_fp32:
        g_f = g_sum_batched if g_sum_batched.dtype == torch.float32 else g_sum_batched.float()
        b_mean_f = b_grad_batched.float().contiguous() if (any_bias and b_grad_batched is not None) else None
        for k in range(K):
            seed_w = int(seed_steps[k]) & 0x7FFFFFFF
            use_rms = row_rms_modes[k]
            lr_b = float(lr) * (0.5 if row_rms_flags[k] else 1.0)
            b_st = b_storages[k]
            has_b = 1 if b_st is not None else 0
            b_buf = b_st.view(torch.int32) if b_st is not None else luts["dummy_i32"]
            bm = b_mean_f[k] if (has_b and b_mean_f is not None) else luts["dummy_f32"]
            lib.fused_row_rms_grad_sr_ulp_fp32(  # type: ignore[attr-defined]
                w_storages[k].view(torch.int32),
                g_f[k],
                O,
                I,
                seed_w,
                int(w_ord_lims_list[k][0]),
                int(w_ord_lims_list[k][1]),
                use_rms,
                float(lr),
                inv_div,
                float(w_lims[k]),
                wd_eff,
                float(rms_div),
                b_buf,
                bm,
                has_b,
                int(b_ord_lims_list[k][0]),
                int(b_ord_lims_list[k][1]),
                lr_b,
                float(b_lims[k]),
                cap_f,
                threads=(128, O, 1),
                group_size=(128, 1, 1),
            )
        return

    g_h = g_sum_batched if g_sum_batched.dtype == torch.float16 else g_sum_batched.to(torch.float16)
    b_mean_h = b_grad_batched.to(torch.float16).contiguous() if (any_bias and b_grad_batched is not None) else None
    if not has_any_rs:
        f_rows = [
            [
                float(lr),
                float(w_lims[k]),
                wd_eff,
                float(lr) * (0.5 if row_rms_flags[k] else 1.0),
                float(b_lims[k]),
                float(w_scales[k]),
                float(b_scales[k]),
                inv_div,
                float(rms_div),
                cap_f,
                0.0,
                0.0,
            ]
            for k in range(K)
        ]
        _dispatch_group_writeback_half_or_fp8(
            lib,
            luts,
            dev,
            w_storages,
            b_storages,
            g_h,
            b_mean_h,
            is_fp8=is_fp8,
            is_ortho=False,
            O=O,
            I=I,
            seed_steps=seed_steps,
            w_ord_lims_list=w_ord_lims_list,
            b_ord_lims_list=b_ord_lims_list,
            row_rms_flags=row_rms_modes,
            f_rows=f_rows,
            w_pack=w_pack,
            b_pack=b_pack,
        )
        return

    for k in range(K):
        seed_w = int(seed_steps[k]) & 0x7FFFFFFF
        seed_b = (int(seed_steps[k]) + 7919) & 0x7FFFFFFF
        use_rms = row_rms_modes[k]
        lr_b = float(lr) * (0.5 if row_rms_flags[k] else 1.0)
        b_st = b_storages[k]
        has_b = 1 if b_st is not None else 0
        bm = b_mean_h[k] if (has_b and b_mean_h is not None) else luts["dummy_f16"]
        b_buf_i8 = b_st.view(torch.int8) if b_st is not None else luts["dummy_i8"]
        rs_k = w_row_shifts[k] if w_row_shifts is not None else None
        has_rs = 1 if rs_k is not None else 0
        rs_arg = rs_k.contiguous().view(torch.int8) if rs_k is not None else luts["dummy_i8"]
        lib.fused_row_rms_grad_sr_ulp_fp8(  # type: ignore[attr-defined]
            w_storages[k].view(torch.int8),
            g_h[k],
            luts["ord_lut_f32"],
            rs_arg,
            O,
            I,
            seed_w,
            int(w_ord_lims_list[k][0]),
            int(w_ord_lims_list[k][1]),
            use_rms,
            float(lr),
            inv_div,
            float(w_scales[k]),
            wd_eff,
            float(rms_div),
            b_buf_i8,
            bm,
            has_b,
            int(b_ord_lims_list[k][0]),
            int(b_ord_lims_list[k][1]),
            lr_b,
            float(b_scales[k]),
            seed_b,
            has_rs,
            cap_f,
            threads=(128, O, 1),
            group_size=(128, 1, 1),
        )


def metal_rms_norm_with_inv(x: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    """Compute ``(rms_norm(x), rsqrt(mean(x^2) + eps))`` in 1 fused Metal kernel when ``x`` is MPS float16."""
    if (
        x.device.type == "mps"
        and x.dtype == torch.float16
        and is_metal_available()
        and x.numel() > 0
    ):
        lib = get_metal_lib()
        d = int(x.shape[-1])
        rows = int(x.numel()) // max(d, 1)
        x_c = x.contiguous().view(rows, d)
        y = torch.empty_like(x_c)
        r_inv = torch.empty((rows,), device=x.device, dtype=torch.float32)
        lib.fused_rms_norm_fwd_fp16(  # type: ignore[attr-defined]
            x_c,
            y,
            r_inv,
            rows,
            d,
            float(eps),
            threads=(128, rows, 1),
            group_size=(128, 1, 1),
        )
        return y.view(x.shape), r_inv.view(*x.shape[:-1], 1)

    xf = x.float()
    r_inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = (xf * r_inv).to(x.dtype)
    return y, r_inv


def metal_rms_norm_vjp(
    g: Tensor,
    y: Tensor,
    r_inv: Tensor,
    dt: torch.dtype,
    *,
    pair_mode: bool = False,
) -> Tensor:
    """Compute exact RMSNorm VJP in 1 fused Metal kernel (supports paired ``(K, 2, ..., D)`` mode)."""
    if (
        g.device.type == "mps"
        and g.dtype == torch.float16
        and y.dtype == torch.float16
        and dt == torch.float16
        and is_metal_available()
        and g.numel() > 0
    ):
        lib = get_metal_lib()
        d = int(y.shape[-1])
        if pair_mode:
            k_cnt = int(y.shape[0])
            b_flat = int(y.numel()) // max(k_cnt * d, 1)
            out = torch.empty_like(g)
            lib.fused_rms_norm_vjp_fp16(  # type: ignore[attr-defined]
                g.contiguous(),
                y.contiguous(),
                r_inv.float().contiguous(),
                out,
                k_cnt,
                b_flat,
                d,
                1,
                threads=(128, 2 * b_flat, k_cnt),
                group_size=(128, 1, 1),
            )
            return out
        rows = int(y.numel()) // max(d, 1)
        out = torch.empty_like(g)
        lib.fused_rms_norm_vjp_fp16(  # type: ignore[attr-defined]
            g.contiguous(),
            y.contiguous(),
            r_inv.float().contiguous(),
            out,
            1,
            rows,
            d,
            0,
            threads=(128, rows, 1),
            group_size=(128, 1, 1),
        )
        return out

    gf = g.float()
    if pair_mode:
        yf = y.unsqueeze(1).float()
        rf = r_inv.unsqueeze(1).float()
    else:
        yf = y.float()
        rf = r_inv.float()
    return ((gf - yf * (gf * yf).mean(dim=-1, keepdim=True)) * rf).to(dt)


def metal_ndfa_act_and_grad(
    u: Tensor, act: str, leaky_slope: float = 0.05
) -> tuple[Tensor, Tensor]:
    """Compute NDFA activation ``s`` and exact derivative ``ds/du`` in 1 fused Metal kernel on MPS fp16."""
    act_codes = {"silu": 0, "leaky_relu": 1, "sigmoid": 2}
    if act not in act_codes:
        raise ValueError(f"Unsupported NDFA activation {act!r}; expected {tuple(act_codes)}")
    if (
        u.device.type == "mps"
        and u.dtype == torch.float16
        and is_metal_available()
        and u.numel() > 0
    ):
        lib = get_metal_lib()
        n = int(u.numel())
        s_out = torch.empty_like(u)
        ds_out = torch.empty(u.shape, device=u.device, dtype=torch.float32)
        gx = ((n + 255) // 256) * 256
        lib.fused_ndfa_act_grad_fp16(  # type: ignore[attr-defined]
            u.contiguous(),
            s_out,
            ds_out,
            n,
            act_codes[act],
            float(leaky_slope),
            threads=(gx, 1, 1),
            group_size=(256, 1, 1),
        )
        return s_out, ds_out

    uf = u.float()
    if act == "silu":
        sig = torch.sigmoid(uf)
        return uf * sig, sig * (1.0 + uf * (1.0 - sig))
    if act == "leaky_relu":
        return torch.nn.functional.leaky_relu(uf, negative_slope=leaky_slope), torch.where(
            uf > 0.0, 1.0, float(leaky_slope)
        )
    sig = torch.sigmoid(uf)
    return sig, sig * (1.0 - sig)


def metal_fused_sr_ulp_update_group(
    w_storages: list[Tensor],
    b_storages: list[Tensor | None],
    e_batched: Tensor,
    x_list: list[Tensor],
    *,
    lr: float,
    weight_decay: float,
    w_scales: list[float],
    b_scales: list[float],
    w_lims: list[float],
    b_lims: list[float],
    w_ord_lims_list: list[tuple[int, int]],
    b_ord_lims_list: list[tuple[int, int]],
    seed_steps: list[int],
    row_rms_flags: list[bool],
    rms_div: float = 3.0,
    ortho_mode: bool = False,
    ns_steps: int = 3,
    ortho_step_scale: float = 1.0,
    w_row_shifts: list[Tensor | None] | None = None,
    x_scales: list[float] | None = None,
    w_pack: Tensor | None = None,
    b_pack: Tensor | None = None,
    step_cap: float | None = None,
    w_maxs: list[float] | None = None,
    w_rms_scaling: str = "fan_in",
) -> None:
    """Layer-parallel batched AMX outer-product + batched Newton-Schulz + in-place SR-ULP update.

    All ``K`` layers in the group must share identical ``(O, I)``, ``B``, and weight storage dtype.
    Executes ``E^T @ X`` and (when ``ortho_mode=True``) Newton-Schulz across all ``K`` layers
    in a single batched GPU dispatch, then launches 3D-grid packed or 8-way group SR-ULP kernels.
    """
    K = len(w_storages)
    if K == 0:
        return
    lib = get_metal_lib()
    dev = w_storages[0].device
    luts = get_metal_luts(dev)
    B = int(e_batched.shape[1])
    O, I = int(w_storages[0].shape[0]), int(w_storages[0].shape[1])
    elem_sz = w_storages[0].element_size()
    is_fp8 = elem_sz == 1
    is_fp32 = elem_sz == 4
    any_bias = any(b is not None for b in b_storages)
    has_any_rs = w_row_shifts is not None and any(rs is not None for rs in w_row_shifts)
    rms_code = 1 if w_rms_scaling == "fan_in" else 2
    row_rms_modes = [rms_code if f else 0 for f in row_rms_flags]

    if ortho_mode:
        aspect = 0.22 * math.sqrt(max(1.0, float(O) / max(float(I), 1.0))) * float(ortho_step_scale)
        base_eff_lr = float(lr) * aspect
        lr_b = float(lr) * float(ortho_step_scale)
        wd_eff = float(lr) * float(weight_decay)

        if is_fp32:
            e_f = e_batched if e_batched.dtype == torch.float32 else e_batched.float()
            x_f = _stack_x_as(x_list, torch.float32)
            g_sum = torch.bmm(e_f.transpose(1, 2), x_f)
            ortho_b = metal_newton_schulz_ortho_batched(g_sum, ns_steps=ns_steps)
            if any_bias:
                bm = e_f.mean(dim=1)
                b_step_b = (
                    bm * torch.rsqrt(bm.square().mean(dim=-1, keepdim=True) + 1e-4) * 0.15
                ).contiguous()
            else:
                b_step_b = None
            for k in range(K):
                b_st = b_storages[k]
                has_b = 1 if b_st is not None else 0
                b_buf = b_st.view(torch.int32) if b_st is not None else luts["dummy_i32"]
                b_step = b_step_b[k] if (has_b and b_step_b is not None) else luts["dummy_f32"]
                eff_lr_k = _compute_ortho_eff_lr(
                    base_eff_lr,
                    O,
                    I,
                    float(w_scales[k]),
                    float(w_lims[k]),
                    is_fp8=False,
                    has_rs=False,
                    step_cap=step_cap,
                    w_max=(float(w_maxs[k]) if w_maxs is not None else None),
                )
                lib.fused_ortho_sr_ulp_fp32(  # type: ignore[attr-defined]
                    w_storages[k].view(torch.int32),
                    ortho_b[k],
                    O,
                    I,
                    int(w_ord_lims_list[k][0]),
                    int(w_ord_lims_list[k][1]),
                    eff_lr_k,
                    float(w_lims[k]),
                    wd_eff,
                    b_buf,
                    b_step,
                    has_b,
                    int(b_ord_lims_list[k][0]),
                    int(b_ord_lims_list[k][1]),
                    lr_b,
                    float(b_lims[k]),
                    threads=(128, O, 1),
                    group_size=(128, 1, 1),
                )
            return

        x_h_raw = _stack_x_as(x_list, torch.float16)
        e_h, x_h, _ = _prepare_fp16_gemm_inputs(e_batched, x_h_raw, B, 1.0)
        g_sum_h = torch.bmm(e_h.transpose(1, 2), x_h)
        ortho_h = metal_newton_schulz_ortho_batched(g_sum_h, ns_steps=ns_steps)
        if any_bias:
            bm_h = e_batched.float().mean(dim=1).to(torch.float16)
            b_step_h = (
                bm_h
                * torch.rsqrt(bm_h.float().square().mean(dim=-1, keepdim=True) + 1e-4).to(
                    torch.float16
                )
                * 0.15
            ).contiguous()
        else:
            b_step_h = None

        if not has_any_rs:
            f_rows = []
            for k in range(K):
                eff_lr_k = _compute_ortho_eff_lr(
                    base_eff_lr,
                    O,
                    I,
                    float(w_scales[k]),
                    float(w_lims[k]),
                    is_fp8=is_fp8,
                    has_rs=False,
                    step_cap=step_cap,
                    w_max=(float(w_maxs[k]) if w_maxs is not None else None),
                )
                f_rows.append(
                    [
                        eff_lr_k,
                        float(w_lims[k]),
                        wd_eff,
                        lr_b,
                        float(b_lims[k]),
                        float(w_scales[k]),
                        float(b_scales[k]),
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ]
                )
            _dispatch_group_writeback_half_or_fp8(
                lib,
                luts,
                dev,
                w_storages,
                b_storages,
                ortho_h,
                b_step_h,
                is_fp8=is_fp8,
                is_ortho=True,
                O=O,
                I=I,
                seed_steps=seed_steps,
                w_ord_lims_list=w_ord_lims_list,
                b_ord_lims_list=b_ord_lims_list,
                row_rms_flags=row_rms_flags,
                f_rows=f_rows,
                w_pack=w_pack,
                b_pack=b_pack,
            )
            return

        for k in range(K):
            seed_w = int(seed_steps[k]) & 0x7FFFFFFF
            seed_b = (int(seed_steps[k]) + 7919) & 0x7FFFFFFF
            b_st = b_storages[k]
            has_b = 1 if b_st is not None else 0
            b_step = b_step_h[k] if (has_b and b_step_h is not None) else luts["dummy_f16"]
            rs_k = w_row_shifts[k] if w_row_shifts is not None else None
            has_rs = 1 if rs_k is not None else 0
            eff_lr_k = _compute_ortho_eff_lr(
                base_eff_lr,
                O,
                I,
                float(w_scales[k]),
                float(w_lims[k]),
                is_fp8=is_fp8,
                has_rs=bool(has_rs),
                step_cap=step_cap,
                w_max=(float(w_maxs[k]) if w_maxs is not None else None),
            )
            b_buf_i8 = b_st.view(torch.int8) if b_st is not None else luts["dummy_i8"]
            rs_arg = rs_k.contiguous().view(torch.int8) if rs_k is not None else luts["dummy_i8"]
            lib.fused_ortho_sr_ulp_fp8(  # type: ignore[attr-defined]
                w_storages[k].view(torch.int8),
                ortho_h[k],
                luts["ord_lut_f32"],
                rs_arg,
                O,
                I,
                seed_w,
                int(w_ord_lims_list[k][0]),
                int(w_ord_lims_list[k][1]),
                eff_lr_k,
                float(w_scales[k]),
                wd_eff,
                b_buf_i8,
                b_step,
                has_b,
                int(b_ord_lims_list[k][0]),
                int(b_ord_lims_list[k][1]),
                lr_b,
                float(b_scales[k]),
                seed_b,
                has_rs,
                threads=(128, O, 1),
                group_size=(128, 1, 1),
            )
        return

    # Non-ortho batched path: batched AMX bmm + packed/group8 SR-ULP writeback
    wd_eff = float(lr) * float(weight_decay)
    cap_f = float(step_cap) if (step_cap is not None and float(step_cap) > 0.0) else 0.0
    if is_fp32:
        e_f = e_batched if e_batched.dtype == torch.float32 else e_batched.float()
        x_f = _stack_x_as(x_list, torch.float32)
        g_sum = torch.bmm(e_f.transpose(1, 2), x_f)
        b_mean_f = e_f.mean(dim=1).contiguous() if any_bias else None
        inv_b = 1.0 / max(float(B), 1.0)
        for k in range(K):
            seed_w = int(seed_steps[k]) & 0x7FFFFFFF
            use_rms = row_rms_modes[k]
            lr_b = float(lr) * (0.5 if row_rms_flags[k] else 1.0)
            b_st = b_storages[k]
            has_b = 1 if b_st is not None else 0
            b_buf = b_st.view(torch.int32) if b_st is not None else luts["dummy_i32"]
            bm = b_mean_f[k] if (has_b and b_mean_f is not None) else luts["dummy_f32"]
            xs_k = float(x_scales[k]) if x_scales is not None else 1.0
            lib.fused_row_rms_grad_sr_ulp_fp32(  # type: ignore[attr-defined]
                w_storages[k].view(torch.int32),
                g_sum[k],
                O,
                I,
                seed_w,
                int(w_ord_lims_list[k][0]),
                int(w_ord_lims_list[k][1]),
                use_rms,
                float(lr),
                inv_b * xs_k,
                float(w_lims[k]),
                wd_eff,
                float(rms_div),
                b_buf,
                bm,
                has_b,
                int(b_ord_lims_list[k][0]),
                int(b_ord_lims_list[k][1]),
                lr_b,
                float(b_lims[k]),
                cap_f,
                threads=(128, O, 1),
                group_size=(128, 1, 1),
            )
        return

    has_row_shift_x = any(getattr(x, "_ap_row_shift", None) is not None for x in x_list)
    has_scale_t_x = any(getattr(x, "_ap_scale_t", None) is not None for x in x_list)
    if has_row_shift_x or has_scale_t_x:
        x_scaled_parts: list[Tensor] = []
        for k, x in enumerate(x_list):
            xs_t_attr = getattr(x, "_ap_scale_t", None)
            xs_k_val: float | Tensor = (
                xs_t_attr.to(device=x.device, dtype=torch.float32)
                if isinstance(xs_t_attr, Tensor)
                else float(x_scales[k] if x_scales is not None else 1.0)
            )
            rs_x = getattr(x, "_ap_row_shift", None)
            if rs_x is not None:
                sc_row = (xs_k_val * torch.exp2(rs_x.float())).unsqueeze(1)
                x_scaled_parts.append((x.float() * sc_row).to(torch.float16))
            else:
                x_scaled_parts.append((x.float() * xs_k_val).to(torch.float16))
        x_h_raw = torch.stack(x_scaled_parts, dim=0)
        e_h, x_h, inv_b = _prepare_fp16_gemm_inputs(e_batched, x_h_raw, B, 1.0)
        x_scales_eff: list[float] | None = None
    else:
        x_h_raw = _stack_x_as(x_list, torch.float16)
        e_h, x_h, inv_b = _prepare_fp16_gemm_inputs(e_batched, x_h_raw, B, 1.0)
        x_scales_eff = x_scales
    g_sum_h = torch.bmm(e_h.transpose(1, 2), x_h)
    b_mean_h = e_batched.float().mean(dim=1).to(torch.float16).contiguous() if any_bias else None

    if not has_any_rs:
        f_rows = []
        for k in range(K):
            xs_k = float(x_scales_eff[k]) if x_scales_eff is not None else 1.0
            lr_b = float(lr) * (0.5 if row_rms_flags[k] else 1.0)
            f_rows.append(
                [
                    float(lr),
                    float(w_lims[k]),
                    wd_eff,
                    lr_b,
                    float(b_lims[k]),
                    float(w_scales[k]),
                    float(b_scales[k]),
                    inv_b * xs_k,
                    float(rms_div),
                    cap_f,
                    0.0,
                    0.0,
                ]
            )
        _dispatch_group_writeback_half_or_fp8(
            lib,
            luts,
            dev,
            w_storages,
            b_storages,
            g_sum_h,
            b_mean_h,
            is_fp8=is_fp8,
            is_ortho=False,
            O=O,
            I=I,
            seed_steps=seed_steps,
            w_ord_lims_list=w_ord_lims_list,
            b_ord_lims_list=b_ord_lims_list,
            row_rms_flags=row_rms_modes,
            f_rows=f_rows,
            w_pack=w_pack,
            b_pack=b_pack,
        )
        return

    for k in range(K):
        seed_w = int(seed_steps[k]) & 0x7FFFFFFF
        seed_b = (int(seed_steps[k]) + 7919) & 0x7FFFFFFF
        use_rms = row_rms_modes[k]
        lr_b = float(lr) * (0.5 if row_rms_flags[k] else 1.0)
        b_st = b_storages[k]
        has_b = 1 if b_st is not None else 0
        bm = b_mean_h[k] if (has_b and b_mean_h is not None) else luts["dummy_f16"]
        xs_k = float(x_scales_eff[k]) if x_scales_eff is not None else 1.0
        b_buf_i8 = b_st.view(torch.int8) if b_st is not None else luts["dummy_i8"]
        rs_k = w_row_shifts[k] if w_row_shifts is not None else None
        has_rs = 1 if rs_k is not None else 0
        rs_arg = rs_k.contiguous().view(torch.int8) if rs_k is not None else luts["dummy_i8"]
        lib.fused_row_rms_grad_sr_ulp_fp8(  # type: ignore[attr-defined]
            w_storages[k].view(torch.int8),
            g_sum_h[k],
            luts["ord_lut_f32"],
            rs_arg,
            O,
            I,
            seed_w,
            int(w_ord_lims_list[k][0]),
            int(w_ord_lims_list[k][1]),
            use_rms,
            float(lr),
            inv_b * xs_k,
            float(w_scales[k]),
            wd_eff,
            float(rms_div),
            b_buf_i8,
            bm,
            has_b,
            int(b_ord_lims_list[k][0]),
            int(b_ord_lims_list[k][1]),
            lr_b,
            float(b_scales[k]),
            seed_b,
            has_rs,
            cap_f,
            threads=(128, O, 1),
            group_size=(128, 1, 1),
        )


def metal_fused_sr_ulp_update_layer(
    w_storage: Tensor,
    b_storage: Tensor | None,
    e_l: Tensor,
    x_in: Tensor,
    *,
    lr: float,
    weight_decay: float,
    w_scale: float,
    b_scale: float,
    w_lim: float,
    b_lim: float,
    w_ord_lims: tuple[int, int],
    b_ord_lims: tuple[int, int],
    seed_step: int,
    x_is_bit1_packed: bool = False,
    row_rms_norm: bool = False,
    rms_div: float = 3.0,
    ortho_mode: bool = False,
    ns_steps: int = 3,
    ortho_step_scale: float = 1.0,
    b_grad_override: Tensor | None = None,
    w_row_shift: Tensor | None = None,
    x_scale: float = 1.0,
    step_cap: float | None = None,
    w_max: float | None = None,
    w_rms_scaling: str = "fan_in",
    ch_scale: Tensor | None = None,
    ch_scale_axis: int = 0,
    adam_m: Tensor | None = None,
    adam_v: Tensor | None = None,
    adam_step: int = 0,
    adam_eps: float = 1e-5,
    x_scale_t: Tensor | None = None,
    preprepared_fp16: tuple[Tensor, Tensor, Tensor] | None = None,
    apollo_nl_prev: Tensor | None = None,
    apollo_nl_gamma: float = 1.01,
    apollo_post_mult: float = 1.0,
    adam_moment_sr: bool = False,
    precomputed_g_sum_h: Tensor | None = None,
) -> None:
    """Run size-adaptive fused Metal SIMD/AMX + PCG32 + SR-ULP in-place update."""
    lib = get_metal_lib()
    dev = w_storage.device
    B = int(e_l.shape[0])
    O, I = int(w_storage.shape[0]), int(w_storage.shape[1])
    seed_w = int(seed_step) & 0x7FFFFFFF
    seed_b = (int(seed_step) + 7919) & 0x7FFFFFFF
    elem_sz = w_storage.element_size()
    is_fp8 = elem_sz == 1
    is_fp32 = elem_sz == 4
    x_is_fp8 = (not x_is_bit1_packed) and (x_in.element_size() == 1)

    if ortho_mode and (not x_is_bit1_packed):
        luts = get_metal_luts(dev)
        has_bias = 1 if b_storage is not None else 0
        aspect = 0.22 * math.sqrt(max(1.0, float(O) / max(float(I), 1.0))) * float(ortho_step_scale)
        base_eff_lr = float(lr) * aspect
        eff_lr = _compute_ortho_eff_lr(
            base_eff_lr,
            O,
            I,
            float(w_scale),
            float(w_lim),
            is_fp8=is_fp8,
            has_rs=(w_row_shift is not None),
            step_cap=step_cap,
            w_max=w_max,
        )
        lr_b = float(lr) * float(ortho_step_scale)
        wd_eff = float(lr) * float(weight_decay)
        if is_fp32:
            e_f = e_l if e_l.dtype == torch.float32 else e_l.float()
            x_f = x_in if x_in.dtype == torch.float32 else x_in.float()
            g_sum = torch.matmul(e_f.T, x_f).contiguous()
            ortho_f = metal_newton_schulz_ortho(g_sum, ns_steps=ns_steps)
            if has_bias:
                bm = b_grad_override.float() if b_grad_override is not None else e_f.mean(dim=0)
                b_step_f = (bm * torch.rsqrt(bm.square().mean() + 1e-4) * 0.15).contiguous()
            else:
                b_step_f = luts["dummy_f32"]
            b_buf_i32 = b_storage.view(torch.int32) if b_storage is not None else luts["dummy_i32"]
            lib.fused_ortho_sr_ulp_fp32(  # type: ignore[attr-defined]
                w_storage.view(torch.int32),
                ortho_f,
                O,
                I,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                eff_lr,
                float(w_lim),
                wd_eff,
                b_buf_i32,
                b_step_f,
                has_bias,
                int(b_ord_lims[0]),
                int(b_ord_lims[1]),
                lr_b,
                float(b_lim),
                threads=(128, O, 1),
                group_size=(128, 1, 1),
            )
            return

        e_h, x_h, _ = _prepare_fp16_gemm_inputs(e_l, x_in, B, 1.0)
        g_sum_h = torch.matmul(e_h.T, x_h).contiguous()
        ortho_h = metal_newton_schulz_ortho(g_sum_h, ns_steps=ns_steps)
        if has_bias:
            bm_h = b_grad_override.to(torch.float16) if b_grad_override is not None else e_l.float().mean(dim=0).to(torch.float16)
            b_step_h = (
                bm_h * torch.rsqrt(bm_h.float().square().mean() + 1e-4).to(torch.float16) * 0.15
            ).contiguous()
        else:
            b_step_h = luts["dummy_f16"]
        if not is_fp8:
            b_buf_h = b_storage if b_storage is not None else luts["dummy_f16"]
            lib.fused_ortho_sr_ulp_fp16(  # type: ignore[attr-defined]
                w_storage,
                ortho_h,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                eff_lr,
                float(w_lim),
                wd_eff,
                b_buf_h,
                b_step_h,
                has_bias,
                int(b_ord_lims[0]),
                int(b_ord_lims[1]),
                lr_b,
                float(b_lim),
                seed_b,
                threads=(128, O, 1),
                group_size=(128, 1, 1),
            )
        else:
            b_buf_i8 = b_storage.view(torch.int8) if b_storage is not None else luts["dummy_i8"]
            has_rs = 1 if w_row_shift is not None else 0
            rs_arg = w_row_shift.contiguous().view(torch.int8) if w_row_shift is not None else luts["dummy_i8"]
            lib.fused_ortho_sr_ulp_fp8(  # type: ignore[attr-defined]
                w_storage.view(torch.int8),
                ortho_h,
                luts["ord_lut_f32"],
                rs_arg,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                eff_lr,
                float(w_scale),
                wd_eff,
                b_buf_i8,
                b_step_h,
                has_bias,
                int(b_ord_lims[0]),
                int(b_ord_lims[1]),
                lr_b,
                float(b_scale),
                seed_b,
                has_rs,
                threads=(128, O, 1),
                group_size=(128, 1, 1),
            )
        return

    def _run_bias(e_h_buf: Tensor) -> None:
        if b_storage is None:
            return
        lr_b = float(lr) * (0.5 if row_rms_norm else 1.0)
        b_sz_eff = 1 if B >= 128 else B
        e_b = (
            e_l.float().mean(dim=0, keepdim=True)
            if B >= 128
            else (e_l.float() if is_fp32 else e_h_buf)
        )
        lr_inv_b_bias = lr_b / max(float(b_sz_eff), 1.0)
        gb = ((O + 63) // 64) * 64
        if is_fp32:
            lib.fused_bias_fp32_sr_ulp(  # type: ignore[attr-defined]
                b_storage.view(torch.int32),
                e_b.float().contiguous(),
                b_sz_eff,
                O,
                int(b_ord_lims[0]),
                int(b_ord_lims[1]),
                lr_inv_b_bias,
                float(b_lim),
                threads=(gb, 1, 1),
                group_size=(64, 1, 1),
            )
        elif not is_fp8:
            lib.fused_bias_fp16_sr_ulp(  # type: ignore[attr-defined]
                b_storage,
                e_b.to(torch.float16).contiguous(),
                b_sz_eff,
                O,
                seed_b,
                int(b_ord_lims[0]),
                int(b_ord_lims[1]),
                lr_inv_b_bias,
                float(b_lim),
                threads=(gb, 1, 1),
                group_size=(64, 1, 1),
            )
        else:
            luts = get_metal_luts(dev)
            lib.fused_bias_fp8_sr_ulp(  # type: ignore[attr-defined]
                b_storage.view(torch.int8),
                e_b.to(torch.float16).contiguous(),
                luts["ord_lut_f32"],
                b_sz_eff,
                O,
                seed_b,
                int(b_ord_lims[0]),
                int(b_ord_lims[1]),
                lr_inv_b_bias,
                float(b_scale),
                threads=(gb, 1, 1),
                group_size=(64, 1, 1),
            )

    wd_eff = float(lr) * float(weight_decay)
    cap_f = float(step_cap) if (step_cap is not None and float(step_cap) > 0.0) else 0.0
    use_fanin = 1 if w_rms_scaling == "fan_in" else 0

    # Path 0a: Elementwise Wide-Exponent (BF16/BF16-SR) or FP32 AdamW + Fused SR-ULP (0 B persistent grad)
    if (
        adam_m is not None
        and adam_v is not None
        and (not x_is_bit1_packed)
        and (not is_fp32)
        and adam_m.dtype in (torch.bfloat16, torch.float32)
        and adam_v.dtype == adam_m.dtype
    ):
        luts = get_metal_luts(dev)
        has_bias = 1 if b_storage is not None else 0
        lr_b = float(lr) * 0.5
        t_ad = max(int(adam_step), 1)
        step_sz = float(lr) / (1.0 - 0.9 ** t_ad)
        inv_bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** t_ad)
        mom_is_f32 = adam_m.dtype == torch.float32
        mom_sr_i = 1 if (adam_moment_sr and not mom_is_f32) else 0
        b_mean_h = (
            b_grad_override.to(torch.float16).contiguous()
            if (has_bias and b_grad_override is not None)
            else (e_l.float().mean(dim=0).to(torch.float16).contiguous() if has_bias else luts["dummy_f16"])
        )
        if preprepared_fp16 is not None:
            e_h, x_h, inv_b_t = preprepared_fp16
        else:
            e_h, x_h, inv_b_t = _prepare_fp16_gemm_inputs_gpu(
                e_l, x_in, B, x_scale_t if x_scale_t is not None else x_scale
            )
        chunk_o = (
            O
            if O * I <= _FP16_GEMM_CHUNK_ELEMS
            else max(64, ((_FP16_GEMM_CHUNK_ELEMS // max(I, 1)) // 64) * 64 or 64)
        )
        for r0 in range(0, O, chunk_o):
            r1 = min(O, r0 + chunk_o)
            oc = r1 - r0
            g_sum_h = torch.matmul(e_h[:, r0:r1].T, x_h).contiguous()
            sw_c = seed_w if r0 == 0 else ((seed_w + r0 * 2654435761) & 0x7FFFFFFF)
            sb_c = seed_b if r0 == 0 else ((seed_b + r0 * 2654435761) & 0x7FFFFFFF)
            bm_c = b_mean_h[r0:r1] if has_bias else b_mean_h
            if mom_is_f32:
                m_c = adam_m[r0:r1]
                v_c = adam_v[r0:r1]
                if not is_fp8:
                    b_buf_h = b_storage[r0:r1] if b_storage is not None else luts["dummy_f16"]
                    lib.fused_adamw_grad_sr_ulp_f32mom_fp16(  # type: ignore[attr-defined]
                        w_storage[r0:r1],
                        g_sum_h,
                        m_c,
                        v_c,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        float(step_sz),
                        float(inv_bc2),
                        inv_b_t,
                        float(adam_eps),
                        float(w_lim),
                        wd_eff,
                        b_buf_h,
                        bm_c,
                        has_bias,
                        int(b_ord_lims[0]),
                        int(b_ord_lims[1]),
                        lr_b,
                        float(b_lim),
                        sb_c,
                        use_fanin,
                        cap_f,
                        threads=(128, oc, 1),
                        group_size=(128, 1, 1),
                    )
                else:
                    b_buf_i8 = b_storage[r0:r1].view(torch.int8) if b_storage is not None else luts["dummy_i8"]
                    has_rs = 1 if w_row_shift is not None else 0
                    rs_arg = (
                        w_row_shift[r0:r1].contiguous().view(torch.int8)
                        if w_row_shift is not None
                        else luts["dummy_i8"]
                    )
                    lib.fused_adamw_grad_sr_ulp_f32mom_fp8(  # type: ignore[attr-defined]
                        w_storage[r0:r1].view(torch.int8),
                        g_sum_h,
                        luts["ord_lut_f32"],
                        rs_arg,
                        m_c,
                        v_c,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        float(step_sz),
                        float(inv_bc2),
                        inv_b_t,
                        float(adam_eps),
                        float(w_scale),
                        wd_eff,
                        b_buf_i8,
                        bm_c,
                        has_bias,
                        int(b_ord_lims[0]),
                        int(b_ord_lims[1]),
                        lr_b,
                        float(b_scale),
                        sb_c,
                        has_rs,
                        use_fanin,
                        cap_f,
                        threads=(128, oc, 1),
                        group_size=(128, 1, 1),
                    )
                continue
            m_i16 = adam_m[r0:r1].view(torch.int16)
            v_i16 = adam_v[r0:r1].view(torch.int16)
            if not is_fp8:
                b_buf_h = b_storage[r0:r1] if b_storage is not None else luts["dummy_f16"]
                lib.fused_adamw_grad_sr_ulp_fp16(  # type: ignore[attr-defined]
                    w_storage[r0:r1],
                    g_sum_h,
                    m_i16,
                    v_i16,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    float(step_sz),
                    float(inv_bc2),
                    inv_b_t,
                    float(adam_eps),
                    float(w_lim),
                    wd_eff,
                    b_buf_h,
                    bm_c,
                    has_bias,
                    int(b_ord_lims[0]),
                    int(b_ord_lims[1]),
                    lr_b,
                    float(b_lim),
                    sb_c,
                    use_fanin,
                    cap_f,
                    mom_sr_i,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
            else:
                b_buf_i8 = b_storage[r0:r1].view(torch.int8) if b_storage is not None else luts["dummy_i8"]
                has_rs = 1 if w_row_shift is not None else 0
                rs_arg = (
                    w_row_shift[r0:r1].contiguous().view(torch.int8)
                    if w_row_shift is not None
                    else luts["dummy_i8"]
                )
                lib.fused_adamw_grad_sr_ulp_fp8(  # type: ignore[attr-defined]
                    w_storage[r0:r1].view(torch.int8),
                    g_sum_h,
                    luts["ord_lut_f32"],
                    rs_arg,
                    m_i16,
                    v_i16,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    float(step_sz),
                    float(inv_bc2),
                    inv_b_t,
                    float(adam_eps),
                    float(w_scale),
                    wd_eff,
                    b_buf_i8,
                    bm_c,
                    has_bias,
                    int(b_ord_lims[0]),
                    int(b_ord_lims[1]),
                    lr_b,
                    float(b_scale),
                    sb_c,
                    has_rs,
                    use_fanin,
                    cap_f,
                    mom_sr_i,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
        return

    # Path 0: Channel-scaled AMX GEMM + Fused float32 ch_scale SR-ULP (APOLLO / Sketch-Trust / Row-RMS-EMA)
    if ch_scale is not None and (not x_is_bit1_packed):
        from ..apollo_core import apollo_apply_fira_nl

        luts = get_metal_luts(dev)
        has_bias = 1 if b_storage is not None else 0
        lr_b = float(lr) * 0.5
        sc_axis = int(ch_scale_axis)
        if is_fp32:
            ch_raw32 = ch_scale.to(dtype=torch.float32).reshape(-1).contiguous()
            e_f = e_l if e_l.dtype == torch.float32 else e_l.float()
            x_f = x_in if x_in.dtype == torch.float32 else x_in.float()
            b_mean_f = e_f.mean(dim=0).contiguous() if has_bias else luts["dummy_f32"]
            eff_sc32 = float(x_scale_t.item()) if x_scale_t is not None else float(x_scale)
            inv_b = eff_sc32 / max(float(B), 1.0)
            chunk_o32 = O if O * I <= 1_048_576 else max(64, ((1_048_576 // max(I, 1)) // 64) * 64 or 64)
            if apollo_nl_prev is not None:
                if O == chunk_o32:
                    g_single = torch.matmul(e_f.T, x_f) * inv_b
                    if ch_raw32.numel() == 1:
                        sg_norm = torch.linalg.vector_norm(g_single) * ch_raw32[0].abs()
                    elif sc_axis == 0:
                        sg_norm = (g_single.square().sum(dim=1) * ch_raw32.square()).sum().sqrt()
                    else:
                        sg_norm = (g_single.square().sum(dim=0) * ch_raw32.square()).sum().sqrt()
                    limiter_t = apollo_apply_fira_nl(
                        sg_norm, apollo_nl_prev, nl_gamma=apollo_nl_gamma, disable_nl=False, dry_run=False
                    )
                    ch_f32 = (ch_raw32 * (float(apollo_post_mult) / limiter_t)).contiguous()
                    g_chunk = (
                        g_single * ch_f32[0]
                        if ch_f32.numel() == 1
                        else (g_single * (ch_f32.unsqueeze(1) if sc_axis == 0 else ch_f32.unsqueeze(0)))
                    ).contiguous()
                    b_buf = b_storage.view(torch.int32) if b_storage is not None else luts["dummy_i32"]
                    lib.fused_row_rms_grad_sr_ulp_fp32(  # type: ignore[attr-defined]
                        w_storage.view(torch.int32),
                        g_chunk,
                        O,
                        I,
                        seed_w,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        0 if use_fanin else 2,
                        float(lr),
                        1.0,
                        float(w_lim),
                        wd_eff,
                        float(rms_div),
                        b_buf,
                        b_mean_f,
                        has_bias,
                        int(b_ord_lims[0]),
                        int(b_ord_lims[1]),
                        lr_b,
                        float(b_lim),
                        cap_f,
                        threads=(128, O, 1),
                        group_size=(128, 1, 1),
                    )
                    return
                sg_sq = torch.zeros((), device=dev, dtype=torch.float32)
                for r0 in range(0, O, chunk_o32):
                    r1 = min(O, r0 + chunk_o32)
                    g_c = torch.matmul(e_f[:, r0:r1].T, x_f) * inv_b
                    if ch_raw32.numel() == 1:
                        sg_sq = sg_sq + g_c.square().sum() * (ch_raw32[0] * ch_raw32[0])
                    elif sc_axis == 0:
                        sg_sq = sg_sq + (g_c.square().sum(dim=1) * ch_raw32[r0:r1].square()).sum()
                    else:
                        sg_sq = sg_sq + (g_c.square().sum(dim=0) * ch_raw32.square()).sum()
                limiter_t = apollo_apply_fira_nl(
                    sg_sq.sqrt(), apollo_nl_prev, nl_gamma=apollo_nl_gamma, disable_nl=False, dry_run=False
                )
                ch_f32 = (ch_raw32 * (float(apollo_post_mult) / limiter_t)).contiguous()
            else:
                ch_f32 = (ch_raw32 * float(apollo_post_mult)).contiguous()

            for r0 in range(0, O, chunk_o32):
                r1 = min(O, r0 + chunk_o32)
                oc = r1 - r0
                g_chunk = torch.matmul(e_f[:, r0:r1].T, x_f)
                if ch_f32.numel() == 1:
                    g_chunk.mul_(ch_f32[0])
                elif sc_axis == 0:
                    g_chunk.mul_(ch_f32[r0:r1].unsqueeze(1))
                else:
                    g_chunk.mul_(ch_f32.unsqueeze(0))
                g_chunk = g_chunk.contiguous()
                sw_c = seed_w if r0 == 0 else ((seed_w + r0 * 2654435761) & 0x7FFFFFFF)
                b_buf = b_storage[r0:r1].view(torch.int32) if b_storage is not None else luts["dummy_i32"]
                bm_c = b_mean_f[r0:r1] if has_bias else b_mean_f
                lib.fused_row_rms_grad_sr_ulp_fp32(  # type: ignore[attr-defined]
                    w_storage[r0:r1].view(torch.int32),
                    g_chunk,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    0 if use_fanin else 2,
                    float(lr),
                    inv_b,
                    float(w_lim),
                    wd_eff,
                    float(rms_div),
                    b_buf,
                    bm_c,
                    has_bias,
                    int(b_ord_lims[0]),
                    int(b_ord_lims[1]),
                    lr_b,
                    float(b_lim),
                    cap_f,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
            return

        b_mean_h = (
            b_grad_override.to(torch.float16).contiguous()
            if (has_bias and b_grad_override is not None)
            else (e_l.float().mean(dim=0).to(torch.float16).contiguous() if has_bias else luts["dummy_f16"])
        )
        if preprepared_fp16 is not None:
            e_h, x_h, inv_b_t = preprepared_fp16
        else:
            e_h, x_h, inv_b_t = _prepare_fp16_gemm_inputs_gpu(
                e_l, x_in, B, x_scale_t if x_scale_t is not None else x_scale
            )
        ch_raw = ch_scale.to(dtype=torch.float32).reshape(-1)
        if ch_raw.numel() == 1:
            ch_raw = ch_raw.expand(O if sc_axis == 0 else I)
        chunk_o = (
            O
            if O * I <= _FP16_GEMM_CHUNK_ELEMS
            else max(64, ((_FP16_GEMM_CHUNK_ELEMS // max(I, 1)) // 64) * 64 or 64)
        )
        cached_g_sum_h: Tensor | None = (
            precomputed_g_sum_h.contiguous()
            if (precomputed_g_sum_h is not None and O == chunk_o)
            else None
        )
        if apollo_nl_prev is not None:
            if O == chunk_o:
                if cached_g_sum_h is None:
                    cached_g_sum_h = torch.matmul(e_h.T, x_h).contiguous()
                g_sq_ch = cached_g_sum_h.float().square().sum(dim=(1 if sc_axis == 0 else 0))
                sg_norm = (g_sq_ch * ch_raw.square()).sum().sqrt() * inv_b_t.reshape(())
            else:
                sg_sq = torch.zeros((), device=dev, dtype=torch.float32)
                for r0 in range(0, O, chunk_o):
                    r1 = min(O, r0 + chunk_o)
                    g_c_h = torch.matmul(e_h[:, r0:r1].T, x_h)
                    if sc_axis == 0:
                        sg_sq = sg_sq + (g_c_h.float().square().sum(dim=1) * ch_raw[r0:r1].square()).sum()
                    else:
                        sg_sq = sg_sq + (g_c_h.float().square().sum(dim=0) * ch_raw.square()).sum()
                    del g_c_h
                sg_norm = sg_sq.sqrt() * inv_b_t.reshape(())
            limiter_t = apollo_apply_fira_nl(
                sg_norm, apollo_nl_prev, nl_gamma=apollo_nl_gamma, disable_nl=False, dry_run=False
            )
            ch_f32 = (ch_raw * (float(apollo_post_mult) / limiter_t) * inv_b_t).contiguous()
        else:
            ch_f32 = (ch_raw * float(apollo_post_mult) * inv_b_t).contiguous()
        for r0 in range(0, O, chunk_o):
            r1 = min(O, r0 + chunk_o)
            oc = r1 - r0
            g_sum_h = (
                cached_g_sum_h
                if (cached_g_sum_h is not None and r0 == 0 and r1 == O)
                else torch.matmul(e_h[:, r0:r1].T, x_h).contiguous()
            )
            sw_c = seed_w if r0 == 0 else ((seed_w + r0 * 2654435761) & 0x7FFFFFFF)
            sb_c = seed_b if r0 == 0 else ((seed_b + r0 * 2654435761) & 0x7FFFFFFF)
            bm_c = b_mean_h[r0:r1] if has_bias else b_mean_h
            ch_arg = ch_f32[r0:r1].contiguous() if sc_axis == 0 else ch_f32
            if not is_fp8:
                b_buf_h = b_storage[r0:r1] if b_storage is not None else luts["dummy_f16"]
                lib.fused_ch_scale_grad_sr_ulp_fp16(  # type: ignore[attr-defined]
                    w_storage[r0:r1],
                    g_sum_h,
                    ch_arg,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    sc_axis,
                    float(lr),
                    1.0,
                    float(w_lim),
                    wd_eff,
                    b_buf_h,
                    bm_c,
                    has_bias,
                    int(b_ord_lims[0]),
                    int(b_ord_lims[1]),
                    lr_b,
                    float(b_lim),
                    sb_c,
                    use_fanin,
                    cap_f,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
            else:
                b_buf_i8 = b_storage[r0:r1].view(torch.int8) if b_storage is not None else luts["dummy_i8"]
                has_rs = 1 if w_row_shift is not None else 0
                rs_arg = (
                    w_row_shift[r0:r1].contiguous().view(torch.int8)
                    if w_row_shift is not None
                    else luts["dummy_i8"]
                )
                lib.fused_ch_scale_grad_sr_ulp_fp8(  # type: ignore[attr-defined]
                    w_storage[r0:r1].view(torch.int8),
                    g_sum_h,
                    luts["ord_lut_f32"],
                    rs_arg,
                    ch_arg,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    sc_axis,
                    float(lr),
                    1.0,
                    float(w_scale),
                    wd_eff,
                    b_buf_i8,
                    bm_c,
                    has_bias,
                    int(b_ord_lims[0]),
                    int(b_ord_lims[1]),
                    lr_b,
                    float(b_scale),
                    sb_c,
                    has_rs,
                    use_fanin,
                    cap_f,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
        return

    # Path 1: Fast AMX GEMM (chunked when O*I > 16M) + Fused Row-RMS SR-ULP (zero CPU sync)
    if (not x_is_bit1_packed) and (row_rms_norm or B >= 256 or is_fp32):
        luts = get_metal_luts(dev)
        use_rms = (1 if w_rms_scaling == "fan_in" else 2) if row_rms_norm else (0 if use_fanin else 2)
        has_bias = 1 if b_storage is not None else 0
        lr_b = float(lr) * (0.5 if row_rms_norm else 1.0)
        if is_fp32:
            eff_sc32 = float(x_scale_t.item()) if x_scale_t is not None else float(x_scale)
            if O * I <= 1_048_576:
                e_f = e_l if e_l.dtype == torch.float32 else e_l.float()
                x_f = x_in if x_in.dtype == torch.float32 else x_in.float()
                g_sum = torch.matmul(e_f.T, x_f).contiguous()
                b_mean_f = e_f.mean(dim=0).contiguous() if has_bias else luts["dummy_f32"]
                b_buf = b_storage.view(torch.int32) if b_storage is not None else luts["dummy_i32"]
                inv_b = eff_sc32 / max(float(B), 1.0)
                lib.fused_row_rms_grad_sr_ulp_fp32(  # type: ignore[attr-defined]
                    w_storage.view(torch.int32),
                    g_sum,
                    O,
                    I,
                    seed_w,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    use_rms if row_rms_norm else 0,
                    float(lr),
                    inv_b,
                    float(w_lim),
                    wd_eff,
                    float(rms_div),
                    b_buf,
                    b_mean_f,
                    has_bias,
                    int(b_ord_lims[0]),
                    int(b_ord_lims[1]),
                    lr_b,
                    float(b_lim),
                    cap_f,
                    threads=(128, O, 1),
                    group_size=(128, 1, 1),
                )
                return
            chunk_o32 = max(64, ((1_048_576 // max(I, 1)) // 64) * 64 or 64)
            e_f = e_l if e_l.dtype == torch.float32 else e_l.float()
            x_f = x_in if x_in.dtype == torch.float32 else x_in.float()
            b_mean_f = e_f.mean(dim=0).contiguous() if has_bias else luts["dummy_f32"]
            inv_b = eff_sc32 / max(float(B), 1.0)
            for r0 in range(0, O, chunk_o32):
                r1 = min(O, r0 + chunk_o32)
                oc = r1 - r0
                g_chunk = torch.matmul(e_f[:, r0:r1].T, x_f).contiguous()
                sw_c = seed_w if r0 == 0 else ((seed_w + r0 * 2654435761) & 0x7FFFFFFF)
                b_buf = b_storage[r0:r1].view(torch.int32) if b_storage is not None else luts["dummy_i32"]
                bm_c = b_mean_f[r0:r1] if has_bias else b_mean_f
                lib.fused_row_rms_grad_sr_ulp_fp32(  # type: ignore[attr-defined]
                    w_storage[r0:r1].view(torch.int32),
                    g_chunk,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    use_rms if row_rms_norm else 0,
                    float(lr),
                    inv_b,
                    float(w_lim),
                    wd_eff,
                    float(rms_div),
                    b_buf,
                    bm_c,
                    has_bias,
                    int(b_ord_lims[0]),
                    int(b_ord_lims[1]),
                    lr_b,
                    float(b_lim),
                    cap_f,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
            return

        b_mean_h = e_l.float().mean(dim=0).to(torch.float16).contiguous() if has_bias else luts["dummy_f16"]
        if preprepared_fp16 is not None:
            e_h, x_h, inv_b_t = preprepared_fp16
        else:
            e_h, x_h, inv_b_t = _prepare_fp16_gemm_inputs_gpu(
                e_l, x_in, B, x_scale_t if x_scale_t is not None else x_scale
            )
        chunk_o = (
            O
            if O * I <= _FP16_GEMM_CHUNK_ELEMS
            else max(64, ((_FP16_GEMM_CHUNK_ELEMS // max(I, 1)) // 64) * 64 or 64)
        )
        for r0 in range(0, O, chunk_o):
            r1 = min(O, r0 + chunk_o)
            oc = r1 - r0
            g_sum_h = torch.matmul(e_h[:, r0:r1].T, x_h).contiguous()
            sw_c = seed_w if r0 == 0 else ((seed_w + r0 * 2654435761) & 0x7FFFFFFF)
            sb_c = seed_b if r0 == 0 else ((seed_b + r0 * 2654435761) & 0x7FFFFFFF)
            bm_c = b_mean_h[r0:r1] if has_bias else b_mean_h
            if not is_fp8:
                b_buf_h = b_storage[r0:r1] if b_storage is not None else luts["dummy_f16"]
                lib.fused_row_rms_grad_sr_ulp_ptr_fp16(  # type: ignore[attr-defined]
                    w_storage[r0:r1],
                    g_sum_h,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    use_rms if row_rms_norm else 0,
                    float(lr),
                    inv_b_t,
                    float(w_lim),
                    wd_eff,
                    float(rms_div),
                    b_buf_h,
                    bm_c,
                    has_bias,
                    int(b_ord_lims[0]),
                    int(b_ord_lims[1]),
                    lr_b,
                    float(b_lim),
                    sb_c,
                    cap_f,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
            else:
                b_buf_i8 = b_storage[r0:r1].view(torch.int8) if b_storage is not None else luts["dummy_i8"]
                has_rs = 1 if w_row_shift is not None else 0
                rs_arg = (
                    w_row_shift[r0:r1].contiguous().view(torch.int8)
                    if w_row_shift is not None
                    else luts["dummy_i8"]
                )
                lib.fused_row_rms_grad_sr_ulp_ptr_fp8(  # type: ignore[attr-defined]
                    w_storage[r0:r1].view(torch.int8),
                    g_sum_h,
                    luts["ord_lut_f32"],
                    rs_arg,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    use_rms if row_rms_norm else 0,
                    float(lr),
                    inv_b_t,
                    float(w_scale),
                    wd_eff,
                    float(rms_div),
                    b_buf_i8,
                    bm_c,
                    has_bias,
                    int(b_ord_lims[0]),
                    int(b_ord_lims[1]),
                    lr_b,
                    float(b_scale),
                    sb_c,
                    has_rs,
                    cap_f,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
        return

    # Path 2: Zero-Grad Fused Outer-Product + SR-ULP (strictly 0 B (O, I) grad allocation!)
    x_sc_eff_t = x_scale_t if x_scale_t is not None else getattr(x_in, "_ap_scale_t", None)
    e_use = e_l
    if isinstance(x_sc_eff_t, Tensor) and not is_fp32:
        e_use = e_l.float() * x_sc_eff_t.to(device=dev, dtype=torch.float32)
        x_scale = 1.0
    elif isinstance(x_sc_eff_t, Tensor):
        x_scale = float(x_sc_eff_t.item())
    if row_rms_norm or cap_f > 0.0:
        e_rms = e_use.float().square().mean().sqrt().clamp_min(1e-5)
        x_tmp = metal_unpack_activations_bit1(x_in, I, torch.float16) if x_is_bit1_packed else x_in
        x_rms = (x_tmp.float().square().mean().sqrt() * float(x_scale)).clamp_min(1e-5)
        w_f = (w_storage.float() * w_scale) if is_fp8 else w_storage.float()
        if is_fp8 and w_row_shift is not None:
            w_f = w_f * torch.exp2(w_row_shift.float()).unsqueeze(1)
        inv_i = 1.0 / max(float(I), 1.0)
        fanin_mode = (w_rms_scaling == "fan_in") and (int(I) > 1024)
        w_rms_lo = 0.35 * (inv_i ** 0.5) if fanin_mode else 0.03
        w_rms_hi = 2.5 * (inv_i ** 0.5) if fanin_mode else max(2.5 * (inv_i ** 0.5), 0.05)
        w_rms = w_f.square().mean().sqrt().clamp(w_rms_lo, w_rms_hi)
        if row_rms_norm:
            target_r = w_rms / float(rms_div)
            floor_r = target_r * (1.0 / 5.5)
            gain = target_r * torch.rsqrt((e_rms * x_rms).square() + (floor_r * floor_r) + 1e-12)
        else:
            gain = torch.ones_like(w_rms)
        if cap_f > 0.0:
            cur_step_rms = float(lr) * gain * (e_rms * x_rms)
            max_step_rms = cap_f * w_rms
            gain = torch.where(
                cur_step_rms > max_step_rms,
                gain * (max_step_rms / cur_step_rms.clamp_min(1e-12)),
                gain,
            )
        e_use = e_use.float() * gain

    if is_fp32:
        luts = get_metal_luts(dev)
        e_f = e_use.float()
        g_sum = torch.matmul(e_f.T, x_in.float()).contiguous()
        has_bias = 1 if b_storage is not None else 0
        b_mean_f = e_l.float().mean(dim=0).contiguous() if has_bias else luts["dummy_f32"]
        b_buf = b_storage.view(torch.int32) if b_storage is not None else luts["dummy_i32"]
        lib.fused_row_rms_grad_sr_ulp_fp32(  # type: ignore[attr-defined]
            w_storage.view(torch.int32),
            g_sum,
            O,
            I,
            seed_w,
            int(w_ord_lims[0]),
            int(w_ord_lims[1]),
            0,
            float(lr),
            float(x_scale) / max(float(B), 1.0),
            float(w_lim),
            wd_eff,
            float(rms_div),
            b_buf,
            b_mean_f,
            has_bias,
            int(b_ord_lims[0]),
            int(b_ord_lims[1]),
            float(lr) * (0.5 if row_rms_norm else 1.0),
            float(b_lim),
            0.0,
            threads=(128, O, 1),
            group_size=(128, 1, 1),
        )
        return

    e_h = e_use.to(torch.float16).contiguous()
    lr_inv_b = (float(lr) * float(x_scale)) / max(float(B), 1.0)
    use_simd_32 = (not x_is_bit1_packed) and (O * I < 1_048_576)

    if not is_fp8:
        if x_is_bit1_packed:
            gx = ((I + 63) // 64) * 16
            gy = ((O + 63) // 64) * 16
            I_words = int(x_in.shape[1])
            lib.fused_fp16_sr_ulp_bit1_64x64(  # type: ignore[attr-defined]
                w_storage,
                e_h,
                x_in.contiguous().view(torch.int32),
                B,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                I_words,
                lr_inv_b,
                float(w_lim),
                wd_eff,
                threads=(gx, gy, 1),
                group_size=(16, 16, 1),
            )
        elif use_simd_32:
            gx = ((I + 31) // 32) * 32
            gy = ((O + 31) // 32) * 4
            if x_is_fp8:
                luts = get_metal_luts(dev)
                lib.simd_fp16_sr_ulp_fp8act_32x32(  # type: ignore[attr-defined]
                    w_storage,
                    e_h,
                    x_in.contiguous().view(torch.uint8),
                    luts["raw_lut_f16"],
                    B,
                    O,
                    I,
                    seed_w,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    lr_inv_b,
                    float(w_lim),
                    wd_eff,
                    threads=(gx, gy, 1),
                    group_size=(32, 4, 1),
                )
            else:
                x_h = x_in.to(torch.float16).contiguous()
                lib.simd_fp16_sr_ulp_32x32(  # type: ignore[attr-defined]
                    w_storage,
                    e_h,
                    x_h,
                    B,
                    O,
                    I,
                    seed_w,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    lr_inv_b,
                    float(w_lim),
                    wd_eff,
                    threads=(gx, gy, 1),
                    group_size=(32, 4, 1),
                )
        elif x_is_fp8:
            gx = ((I + 63) // 64) * 16
            gy = ((O + 63) // 64) * 16
            luts = get_metal_luts(dev)
            lib.fused_fp16_sr_ulp_fp8act_64x64(  # type: ignore[attr-defined]
                w_storage,
                e_h,
                x_in.contiguous().view(torch.uint8),
                luts["raw_lut_f16"],
                B,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                lr_inv_b,
                float(w_lim),
                wd_eff,
                threads=(gx, gy, 1),
                group_size=(16, 16, 1),
            )
        else:
            gx = ((I + 63) // 64) * 16
            gy = ((O + 63) // 64) * 16
            x_h = x_in.to(torch.float16).contiguous()
            lib.fused_fp16_sr_ulp_64x64(  # type: ignore[attr-defined]
                w_storage,
                e_h,
                x_h,
                B,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                lr_inv_b,
                float(w_lim),
                wd_eff,
                threads=(gx, gy, 1),
                group_size=(16, 16, 1),
            )
        _run_bias(e_h if not row_rms_norm else e_l.to(torch.float16).contiguous())
    else:
        luts = get_metal_luts(dev)
        has_rs = 1 if w_row_shift is not None else 0
        rs_arg = w_row_shift.contiguous().view(torch.int8) if w_row_shift is not None else luts["dummy_i8"]
        if x_is_bit1_packed:
            gx = ((I + 63) // 64) * 16
            gy = ((O + 63) // 64) * 16
            I_words = int(x_in.shape[1])
            lib.fused_fp8_sr_ulp_bit1_64x64(  # type: ignore[attr-defined]
                w_storage.view(torch.int8),
                e_h,
                x_in.contiguous().view(torch.int32),
                luts["ord_lut_f32"],
                rs_arg,
                B,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                I_words,
                lr_inv_b,
                float(w_scale),
                wd_eff,
                has_rs,
                threads=(gx, gy, 1),
                group_size=(16, 16, 1),
            )
        elif use_simd_32:
            gx = ((I + 31) // 32) * 32
            gy = ((O + 31) // 32) * 4
            if x_is_fp8:
                lib.simd_fp8_sr_ulp_fp8act_32x32(  # type: ignore[attr-defined]
                    w_storage.view(torch.int8),
                    e_h,
                    x_in.contiguous().view(torch.uint8),
                    luts["ord_lut_f32"],
                    luts["raw_lut_f16"],
                    rs_arg,
                    B,
                    O,
                    I,
                    seed_w,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    lr_inv_b,
                    float(w_scale),
                    wd_eff,
                    has_rs,
                    threads=(gx, gy, 1),
                    group_size=(32, 4, 1),
                )
            else:
                x_h = x_in.to(torch.float16).contiguous()
                lib.simd_fp8_sr_ulp_32x32(  # type: ignore[attr-defined]
                    w_storage.view(torch.int8),
                    e_h,
                    x_h,
                    luts["ord_lut_f32"],
                    rs_arg,
                    B,
                    O,
                    I,
                    seed_w,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    lr_inv_b,
                    float(w_scale),
                    wd_eff,
                    has_rs,
                    threads=(gx, gy, 1),
                    group_size=(32, 4, 1),
                )
        elif x_is_fp8:
            gx = ((I + 63) // 64) * 16
            gy = ((O + 63) // 64) * 16
            lib.fused_fp8_sr_ulp_fp8act_64x64(  # type: ignore[attr-defined]
                w_storage.view(torch.int8),
                e_h,
                x_in.contiguous().view(torch.uint8),
                luts["ord_lut_f32"],
                luts["raw_lut_f16"],
                rs_arg,
                B,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                lr_inv_b,
                float(w_scale),
                wd_eff,
                has_rs,
                threads=(gx, gy, 1),
                group_size=(16, 16, 1),
            )
        else:
            gx = ((I + 63) // 64) * 16
            gy = ((O + 63) // 64) * 16
            x_h = x_in.to(torch.float16).contiguous()
            lib.fused_fp8_sr_ulp_64x64(  # type: ignore[attr-defined]
                w_storage.view(torch.int8),
                e_h,
                x_h,
                luts["ord_lut_f32"],
                rs_arg,
                B,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                lr_inv_b,
                float(w_scale),
                wd_eff,
                has_rs,
                threads=(gx, gy, 1),
                group_size=(16, 16, 1),
            )
        _run_bias(e_h if not row_rms_norm else e_l.to(torch.float16).contiguous())


def metal_fused_adamw_dense_rows(
    w_storage: Tensor,
    active_rows: Tensor,
    g_active_rows: Tensor,
    adam_m: Tensor,
    adam_v: Tensor,
    *,
    adam_step: int,
    lr: float,
    weight_decay: float,
    w_scale: float,
    w_lim: float,
    w_ord_lims: tuple[int, int],
    seed_step: int,
    adam_eps: float = 1e-6,
    w_row_shift: Tensor | None = None,
    step_cap: float | None = None,
    w_rms_scaling: str = "fan_in",
    adam_moment_sr: bool = False,
) -> bool:
    """Apply chunked dense BF16/BF16-SR/FP32-moment AdamW + SR-ULP across ALL rows of a 2D matrix.

    Updates inactive rows (``g = 0``) as well as active rows in ``8192``-row chunks so
    momentum carry-over and decoupled weight decay remain identical to dense AdamW while
    keeping transient GPU buffer overhead under 34 MB.
    """
    if (
        w_storage.element_size() not in (1, 2)
        or adam_m.dtype not in (torch.bfloat16, torch.float32)
        or adam_v.dtype != adam_m.dtype
    ):
        return False
    lib = get_metal_lib()
    dev = w_storage.device
    luts = get_metal_luts(dev)
    O, I = int(w_storage.shape[0]), int(w_storage.shape[1])
    is_fp8 = w_storage.element_size() == 1
    mom_is_f32 = adam_m.dtype == torch.float32
    mom_sr_i = 1 if (adam_moment_sr and not mom_is_f32) else 0
    t_ad = max(int(adam_step), 1)
    step_sz = float(lr) / (1.0 - 0.9 ** t_ad)
    inv_bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** t_ad)
    eps_eff = float(adam_eps) * inv_bc2
    wd_eff = float(lr) * float(weight_decay)
    cap_f = float(step_cap) if (step_cap is not None and float(step_cap) > 0.0) else 0.0
    use_fanin = 1 if w_rms_scaling == "fan_in" else 0
    inv_b_one = torch.ones((1,), device=dev, dtype=torch.float32)

    act_idx = active_rows.long()
    g_act_h = g_active_rows.to(dtype=torch.float16)
    chunk_o = min(8192, max(64, O))
    has_rs = 1 if w_row_shift is not None else 0
    for r0 in range(0, O, chunk_o):
        r1 = min(O, r0 + chunk_o)
        oc = r1 - r0
        g_chunk = torch.zeros((oc, I), device=dev, dtype=torch.float16)
        mask = (act_idx >= r0) & (act_idx < r1)
        if bool(mask.any().item()):
            g_chunk[act_idx[mask] - r0] = g_act_h[mask]
        sw_c = int(seed_step) & 0x7FFFFFFF if r0 == 0 else ((int(seed_step) + r0 * 2654435761) & 0x7FFFFFFF)
        if mom_is_f32:
            m_c = adam_m[r0:r1]
            v_c = adam_v[r0:r1]
            if not is_fp8:
                lib.fused_adamw_grad_sr_ulp_f32mom_fp16(  # type: ignore[attr-defined]
                    w_storage[r0:r1],
                    g_chunk,
                    m_c,
                    v_c,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    float(step_sz),
                    float(inv_bc2),
                    inv_b_one,
                    float(eps_eff),
                    float(w_lim),
                    wd_eff,
                    luts["dummy_f16"],
                    luts["dummy_f16"],
                    0,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    0.0,
                    1.0,
                    sw_c,
                    use_fanin,
                    cap_f,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
            else:
                rs_arg = (
                    w_row_shift[r0:r1].contiguous().view(torch.int8)
                    if w_row_shift is not None
                    else luts["dummy_i8"]
                )
                lib.fused_adamw_grad_sr_ulp_f32mom_fp8(  # type: ignore[attr-defined]
                    w_storage[r0:r1].view(torch.int8),
                    g_chunk,
                    luts["ord_lut_f32"],
                    rs_arg,
                    m_c,
                    v_c,
                    oc,
                    I,
                    sw_c,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    float(step_sz),
                    float(inv_bc2),
                    inv_b_one,
                    float(eps_eff),
                    float(w_scale),
                    wd_eff,
                    luts["dummy_i8"],
                    luts["dummy_f16"],
                    0,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    0.0,
                    1.0,
                    sw_c,
                    has_rs,
                    use_fanin,
                    cap_f,
                    threads=(128, oc, 1),
                    group_size=(128, 1, 1),
                )
            continue
        m_i16 = adam_m[r0:r1].view(torch.int16)
        v_i16 = adam_v[r0:r1].view(torch.int16)
        if not is_fp8:
            lib.fused_adamw_grad_sr_ulp_fp16(  # type: ignore[attr-defined]
                w_storage[r0:r1],
                g_chunk,
                m_i16,
                v_i16,
                oc,
                I,
                sw_c,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                float(step_sz),
                float(inv_bc2),
                inv_b_one,
                float(eps_eff),
                float(w_lim),
                wd_eff,
                luts["dummy_f16"],
                luts["dummy_f16"],
                0,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                0.0,
                1.0,
                sw_c,
                use_fanin,
                cap_f,
                mom_sr_i,
                threads=(128, oc, 1),
                group_size=(128, 1, 1),
            )
        else:
            rs_arg = (
                w_row_shift[r0:r1].contiguous().view(torch.int8)
                if w_row_shift is not None
                else luts["dummy_i8"]
            )
            lib.fused_adamw_grad_sr_ulp_fp8(  # type: ignore[attr-defined]
                w_storage[r0:r1].view(torch.int8),
                g_chunk,
                luts["ord_lut_f32"],
                rs_arg,
                m_i16,
                v_i16,
                oc,
                I,
                sw_c,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                float(step_sz),
                float(inv_bc2),
                inv_b_one,
                float(eps_eff),
                float(w_scale),
                wd_eff,
                luts["dummy_i8"],
                luts["dummy_f16"],
                0,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                0.0,
                1.0,
                sw_c,
                has_rs,
                use_fanin,
                cap_f,
                mom_sr_i,
                threads=(128, oc, 1),
                group_size=(128, 1, 1),
            )
    return True

