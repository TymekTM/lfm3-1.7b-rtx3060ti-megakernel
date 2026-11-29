#pragma once

#include <cublas_v2.h>
#include "paged_kv.cuh"
#include "lfm3_kernels.cuh"

#define CUBLAS_CHECK(x) do { \
    cublasStatus_t st = (x); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)st); \
        exit(1); \
    } \
} while (0)

// ============================================================================
// High-Context Chunked Tensor-Core Prefill Engine for LFM3-1.7B
//   - Supports chunk sizes up to 4096 tokens (matches LM Studio 4096 blocksize!)
//   - On-the-fly Q8_0 Split-Scale -> FP16 dequant + cuBLAS FP16 Tensor Core GEMM
//   - Custom FlashAttention-2 Prefill over Paged Q8_0 KV Cache using:
//       * Q @ K^T via Ampere INT8 Tensor Core mma.sync.aligned.m16n8k32
//       * P @ V   via Ampere FP16 Tensor Core mma.sync.aligned.m16n8k16
//       * GQA-4 shared KV tile in smem (4x less KV DRAM bandwidth!)
//   - O(1) activation VRAM (~304 MB for chunk=4096), scales to 256K+ prompts!
// ============================================================================

// 1. High-bandwidth Q8_0 Split-Scale -> FP16 dequantizer (vectorized int4 -> 8x half2)
__global__ void dequant_q8_to_fp16_kernel(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    half*         __restrict__ W_out,
    size_t                     total_elems)
{
    size_t vec_idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n_vecs  = total_elems >> 4; // 16 elements per thread
    size_t stride  = (size_t)gridDim.x * blockDim.x;

    const int4* src = (const int4*)W_qs;
    half2*      dst = (half2*)W_out;

    for (size_t i = vec_idx; i < n_vecs; i += stride) {
        int4 qv = __ldg(src + i);
        float d = __half2float(__ldg(W_d + (i >> 1)));

        auto cvt4 = [&](int p, size_t off) {
            float f0 = (float)(int8_t)(p & 0xff) * d;
            float f1 = (float)(int8_t)((p >> 8) & 0xff) * d;
            float f2 = (float)(int8_t)((p >> 16) & 0xff) * d;
            float f3 = (float)(int8_t)((p >> 24) & 0xff) * d;
            dst[off + 0] = __floats2half2_rn(f0, f1);
            dst[off + 1] = __floats2half2_rn(f2, f3);
        };
        size_t base = i * 8;
        cvt4(qv.x, base + 0);
        cvt4(qv.y, base + 2);
        cvt4(qv.z, base + 4);
        cvt4(qv.w, base + 6);
    }
}

// 2. Chunked Embedding Lookup (Q8_0) + Layer 0 RMSNorm -> d_res (FP32) + d_norm (FP16)
__global__ void prefill_embed_norm0_kernel(
    const int*    __restrict__ token_ids,
    const int8_t* __restrict__ tok_embd_qs,
    const half*   __restrict__ tok_embd_d,
    const float*  __restrict__ norm0_w,
    float*        __restrict__ d_res,  // [T, 2048] FP32
    half*         __restrict__ d_norm, // [T, 2048] FP16
    int                        T,
    float                      eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..127 -> 16 elements
    __shared__ float s_red[4];

    int tok = token_ids[t];
    int4 eq = __ldg((const int4*)(tok_embd_qs + (size_t)tok * 2048 + tid * 16));
    float d = __half2float(__ldg(tok_embd_d + (size_t)tok * 64 + (tid >> 1)));

    float e[16];
    auto u4 = [&](int p, int o) {
        e[o+0] = (float)(int8_t)(p & 0xff) * d;
        e[o+1] = (float)(int8_t)((p >> 8) & 0xff) * d;
        e[o+2] = (float)(int8_t)((p >> 16) & 0xff) * d;
        e[o+3] = (float)(int8_t)((p >> 24) & 0xff) * d;
    };
    u4(eq.x, 0); u4(eq.y, 4); u4(eq.z, 8); u4(eq.w, 12);

    float4* rdst = (float4*)(d_res + (size_t)t * 2048 + tid * 16);
    rdst[0] = make_float4(e[0], e[1], e[2], e[3]);
    rdst[1] = make_float4(e[4], e[5], e[6], e[7]);
    rdst[2] = make_float4(e[8], e[9], e[10], e[11]);
    rdst[3] = make_float4(e[12], e[13], e[14], e[15]);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) sq += e[i] * e[i];
    float inv_rms = rsqrtf(block_reduce_sum_128(sq, s_red) * (1.0f / 2048.0f) + eps);

    const float4* pw = (const float4*)(norm0_w + tid * 16);
    float4 w0 = __ldg(pw+0), w1 = __ldg(pw+1), w2 = __ldg(pw+2), w3 = __ldg(pw+3);
    half2* ndst = (half2*)(d_norm + (size_t)t * 2048 + tid * 16);
    ndst[0] = __floats2half2_rn(e[0]*inv_rms*w0.x, e[1]*inv_rms*w0.y);
    ndst[1] = __floats2half2_rn(e[2]*inv_rms*w0.z, e[3]*inv_rms*w0.w);
    ndst[2] = __floats2half2_rn(e[4]*inv_rms*w1.x, e[5]*inv_rms*w1.y);
    ndst[3] = __floats2half2_rn(e[6]*inv_rms*w1.z, e[7]*inv_rms*w1.w);
    ndst[4] = __floats2half2_rn(e[8]*inv_rms*w2.x, e[9]*inv_rms*w2.y);
    ndst[5] = __floats2half2_rn(e[10]*inv_rms*w2.z, e[11]*inv_rms*w2.w);
    ndst[6] = __floats2half2_rn(e[12]*inv_rms*w3.x, e[13]*inv_rms*w3.y);
    ndst[7] = __floats2half2_rn(e[14]*inv_rms*w3.z, e[15]*inv_rms*w3.w);
}

// 3. Chunked Fused Sandwich Post-Norm + Residual Add (FP32) + Pre-Norm -> d_norm (FP16)
__global__ void prefill_sandwich_res_prenorm_kernel(
    const half*  __restrict__ d_act,   // [T, 2048] FP16
    float*       __restrict__ d_res,   // [T, 2048] FP32 in-place
    const float* __restrict__ post_w,
    const float* __restrict__ pre_w,
    half*        __restrict__ d_norm,  // [T, 2048] FP16 (if pre_w != nullptr)
    int                       T,
    float                     eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    __shared__ float s_red[4];

    const half2* pact = (const half2*)(d_act + (size_t)t * 2048 + tid * 16);
    float y[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f = __half22float2(pact[i]);
        y[2*i+0] = f.x; y[2*i+1] = f.y;
    }
    float sq_y = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) sq_y += y[i] * y[i];
    float inv_rms_y = rsqrtf(block_reduce_sum_128(sq_y, s_red) * (1.0f / 2048.0f) + eps);

    float4* pres = (float4*)(d_res + (size_t)t * 2048 + tid * 16);
    const float4* pw = (const float4*)(post_w + tid * 16);
    float4 r0 = pres[0], r1 = pres[1], r2 = pres[2], r3 = pres[3];
    float4 w0 = __ldg(pw+0), w1 = __ldg(pw+1), w2 = __ldg(pw+2), w3 = __ldg(pw+3);

    r0.x += y[0]*inv_rms_y*w0.x;  r0.y += y[1]*inv_rms_y*w0.y;
    r0.z += y[2]*inv_rms_y*w0.z;  r0.w += y[3]*inv_rms_y*w0.w;
    r1.x += y[4]*inv_rms_y*w1.x;  r1.y += y[5]*inv_rms_y*w1.y;
    r1.z += y[6]*inv_rms_y*w1.z;  r1.w += y[7]*inv_rms_y*w1.w;
    r2.x += y[8]*inv_rms_y*w2.x;  r2.y += y[9]*inv_rms_y*w2.y;
    r2.z += y[10]*inv_rms_y*w2.z; r2.w += y[11]*inv_rms_y*w2.w;
    r3.x += y[12]*inv_rms_y*w3.x; r3.y += y[13]*inv_rms_y*w3.y;
    r3.z += y[14]*inv_rms_y*w3.z; r3.w += y[15]*inv_rms_y*w3.w;

    pres[0] = r0; pres[1] = r1; pres[2] = r2; pres[3] = r3;

    float sq_r = r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w
               + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w
               + r2.x*r2.x + r2.y*r2.y + r2.z*r2.z + r2.w*r2.w
               + r3.x*r3.x + r3.y*r3.y + r3.z*r3.z + r3.w*r3.w;
    float inv_rms_r = rsqrtf(block_reduce_sum_128(sq_r, s_red) * (1.0f / 2048.0f) + eps);

    const float4* pu = (const float4*)(pre_w + tid * 16);
    float4 u0 = __ldg(pu+0), u1 = __ldg(pu+1), u2 = __ldg(pu+2), u3 = __ldg(pu+3);
    half2* ndst = (half2*)(d_norm + (size_t)t * 2048 + tid * 16);
    ndst[0] = __floats2half2_rn(r0.x*inv_rms_r*u0.x, r0.y*inv_rms_r*u0.y);
    ndst[1] = __floats2half2_rn(r0.z*inv_rms_r*u0.z, r0.w*inv_rms_r*u0.w);
    ndst[2] = __floats2half2_rn(r1.x*inv_rms_r*u1.x, r1.y*inv_rms_r*u1.y);
    ndst[3] = __floats2half2_rn(r1.z*inv_rms_r*u1.z, r1.w*inv_rms_r*u1.w);
    ndst[4] = __floats2half2_rn(r2.x*inv_rms_r*u2.x, r2.y*inv_rms_r*u2.y);
    ndst[5] = __floats2half2_rn(r2.z*inv_rms_r*u2.z, r2.w*inv_rms_r*u2.w);
    ndst[6] = __floats2half2_rn(r3.x*inv_rms_r*u3.x, r3.y*inv_rms_r*u3.y);
    ndst[7] = __floats2half2_rn(r3.z*inv_rms_r*u3.z, r3.w*inv_rms_r*u3.w);
}

// 4. Chunked ShortConv (k=7) kernel: 1 thread per channel (2048 threads total) loops over T tokens in regs!
__global__ void prefill_shortconv_kernel(
    const half*  __restrict__ d_bcx,   // [T, 6144] interleaved (B_j, C_j, X_j)
    const float* __restrict__ conv_w,  // [2048, 7]
    float*       __restrict__ state,   // [2048, 6] for this slot & conv_layer
    half*        __restrict__ d_act,   // [T, 2048]
    int                       T)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2048) return;

    const float* cw = conv_w + j * 7;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3], w4 = cw[4], w5 = cw[5], w6 = cw[6];

    float* st = state + j * 6;
    float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4], s5 = st[5];

    for (int t = 0; t < T; ++t) {
        const half* p = d_bcx + (size_t)t * 6144 + 3 * j;
        float Bv = __half2float(p[0]);
        float Cv = __half2float(p[1]);
        float Xv = __half2float(p[2]);
        float bx = Bv * Xv;

        float conv_out = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2,
                         fmaf(s3, w3, fmaf(s4, w4, fmaf(s5, w5, bx * w6))))));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = bx;
        d_act[(size_t)t * 2048 + j] = __float2half(Cv * conv_out);
    }

    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3; st[4] = s4; st[5] = s5;
}

// 5. Chunked SwiGLU kernel: reads interleaved [T, 15360] (G_j, U_j) -> writes d_ffn [T, 7680] FP16
__global__ void prefill_swiglu_kernel(
    const half* __restrict__ d_gu,  // [T, 15360]
    half*       __restrict__ d_ffn, // [T, 7680]
    int                      T)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * 7680;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const half2* src = (const half2*)d_gu;

    for (size_t i = idx; i < total; i += stride) {
        float2 gu = __half22float2(src[i]); // gu.x = gate, gu.y = up!
        float silu = gu.x / (1.0f + __expf(-gu.x));
        d_ffn[i] = __float2half(silu * gu.y);
    }
}

// 6. Chunked QK-Norm + Partial/Full NeoX RoPE + Paged Q8_0 KV Write (FULL) / In-place K,V (SWA)
//    Launch: grid = (T * 20 + 3) / 4, block = 128 (4 warps/block -> 1 warp per (t, head))
__global__ void prefill_qknorm_rope_kv_kernel(
    half*          __restrict__ d_qkvg,    // [T, 3088] FP16 in-place (Q[0..2047], K[2048..2559], V[2560..3071], G[3072..3087])
    const float*   __restrict__ q_norm_w,
    const float*   __restrict__ k_norm_w,
    const float*   __restrict__ inv_freq,
    PagedKVPoolGPU              kv,
    int                         slot,
    int                         layer_idx,
    bool                        is_swa,
    int                         start_pos,
    int                         T,
    float                       eps)
{
    int global_warp = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (global_warp >= T * 20) return;

    int t = global_warp / 20;
    int w = global_warp % 20;
    int pos = start_pos + t;
    half* qkvg = d_qkvg + (size_t)t * 3088;

    int j0 = lane, j1 = lane + 32;

    if (w < 16) {
        half* qh = qkvg + w * 128;
        float a0 = __half2float(qh[j0]), b0 = __half2float(qh[j0 + 64]);
        float a1 = __half2float(qh[j1]), b1 = __half2float(qh[j1 + 64]);
        float sq = warp_reduce_sum(a0*a0 + b0*b0 + a1*a1 + b1*b1);
        float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sq, 0) * (1.0f / 128.0f) + eps);
        a0 *= inv_rms * q_norm_w[j0];      b0 *= inv_rms * q_norm_w[j0 + 64];
        a1 *= inv_rms * q_norm_w[j1];      b1 *= inv_rms * q_norm_w[j1 + 64];
        float c0, s0, c1, s1;
        __sincosf((float)pos * inv_freq[j0], &s0, &c0);
        __sincosf((float)pos * inv_freq[j1], &s1, &c1);
        qh[j0]      = __float2half(a0 * c0 - b0 * s0);
        qh[j0 + 64] = __float2half(a0 * s0 + b0 * c0);
        qh[j1]      = __float2half(a1 * c1 - b1 * s1);
        qh[j1 + 64] = __float2half(a1 * s1 + b1 * c1);
    } else {
        int kvh = w - 16;
        half* kh = qkvg + 2048 + kvh * 128;
        half* vh = qkvg + 2560 + kvh * 128;

        float a0 = __half2float(kh[j0]), b0 = __half2float(kh[j0 + 64]);
        float a1 = __half2float(kh[j1]), b1 = __half2float(kh[j1 + 64]);
        float sq = warp_reduce_sum(a0*a0 + b0*b0 + a1*a1 + b1*b1);
        float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sq, 0) * (1.0f / 128.0f) + eps);
        a0 *= inv_rms * k_norm_w[j0];      b0 *= inv_rms * k_norm_w[j0 + 64];
        a1 *= inv_rms * k_norm_w[j1];      b1 *= inv_rms * k_norm_w[j1 + 64];
        float c0, s0, c1, s1;
        __sincosf((float)pos * inv_freq[j0], &s0, &c0);
        __sincosf((float)pos * inv_freq[j1], &s1, &c1);

        float kr0 = a0 * c0 - b0 * s0;
        float kr1 = a1 * c1 - b1 * s1;
        float kr2 = a0 * s0 + b0 * c0;
        float kr3 = a1 * s1 + b1 * c1;

        if (is_swa) {
            // Write rotated K back in-place into d_qkvg for chunked SWA attention!
            // (Ring buffer k_cache_swa is updated AFTER SWA attention finishes!)
            kh[j0]      = __float2half(kr0);
            kh[j1]      = __float2half(kr1);
            kh[j0 + 64] = __float2half(kr2);
            kh[j1 + 64] = __float2half(kr3);
        } else {
            // Write directly into Paged Q8_0 KV Pool!
            float vr0 = __half2float(vh[j0]);
            float vr1 = __half2float(vh[j1]);
            float vr2 = __half2float(vh[j0 + 64]);
            float vr3 = __half2float(vh[j1 + 64]);

            int page_idx = kv.page_table[(size_t)slot * MAX_PAGES_PER_SEQ + (pos >> KV_PAGE_SHIFT)];
            int t_in_pg  = pos & KV_PAGE_MASK;
            size_t head_idx = ((((size_t)page_idx * 6 + layer_idx) * 4 + kvh) * KV_PAGE_SIZE) + t_in_pg;
            int8_t* kq_dst = kv.k_qs + head_idx * 128;
            int8_t* vq_dst = kv.v_qs + head_idx * 128;
            half*   kd_dst = kv.k_d  + head_idx * 4;
            half*   vd_dst = kv.v_d  + head_idx * 4;

            auto store_q8_sub = [&](float val, int sub, int8_t* qdst, half* ddst) {
                float amax = warp_reduce_max(fabsf(val));
                amax = __shfl_sync(0xffffffff, amax, 0);
                float d = amax * (1.0f / 127.0f);
                float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q0 = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xff;
                int q1 = __shfl_down_sync(0xffffffff, q0, 1);
                int q2 = __shfl_down_sync(0xffffffff, q0, 2);
                int q3 = __shfl_down_sync(0xffffffff, q0, 3);
                if ((lane & 3) == 0) {
                    ((int*)(qdst + sub * 32))[lane >> 2] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                }
                if (lane == 0) ddst[sub] = __float2half(d);
            };
            store_q8_sub(kr0, 0, kq_dst, kd_dst);
            store_q8_sub(kr1, 1, kq_dst, kd_dst);
            store_q8_sub(kr2, 2, kq_dst, kd_dst);
            store_q8_sub(kr3, 3, kq_dst, kd_dst);
            store_q8_sub(vr0, 0, vq_dst, vd_dst);
            store_q8_sub(vr1, 1, vq_dst, vd_dst);
            store_q8_sub(vr2, 2, vq_dst, vd_dst);
            store_q8_sub(vr3, 3, vq_dst, vd_dst);
        }
    }
}

// 7. Chunked SWA-256 Prefill Attention + Sigmoid Head Gate (5 SWA layers, O(1) cost!)
//    Launch: grid = (T * 16 + 3) / 4, block = 128 (1 warp per (t, head))
__global__ void flash_attn_prefill_swa_kernel(
    const half*    __restrict__ d_qkvg, // [T, 3088] FP16 (contains rotated Q, rotated K, V, Gate)
    PagedKVPoolGPU              kv,
    half*          __restrict__ d_act,  // [T, 2048] FP16 output
    int                         slot,
    int                         swa_idx,
    int                         start_pos,
    int                         T)
{
    int global_warp = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (global_warp >= T * 16) return;

    int t = global_warp >> 4;
    int h = global_warp & 15;
    int kvh = h >> 2;
    int q_pos = start_pos + t;
    int k_start = max(0, q_pos - 255);

    const half2* qp = (const half2*)(d_qkvg + (size_t)t * 3088 + h * 128 + lane * 4);
    float2 q01 = __half22float2(qp[0]);
    float2 q23 = __half22float2(qp[1]);
    const float scale = 0.08838834764831845f;

    const half* kc_ring = kv.k_cache_swa + ((size_t)slot * 5 + swa_idx) * 256 * 4 * 128;
    const half* vc_ring = kv.v_cache_swa + ((size_t)slot * 5 + swa_idx) * 256 * 4 * 128;

    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int kp_pos = k_start; kp_pos <= q_pos; ++kp_pos) {
        const half2 *kp, *vp;
        if (kp_pos < start_pos) {
            int ring = kp_pos & 255;
            kp = (const half2*)(kc_ring + ((size_t)ring * 4 + kvh) * 128 + lane * 4);
            vp = (const half2*)(vc_ring + ((size_t)ring * 4 + kvh) * 128 + lane * 4);
        } else {
            int kt = kp_pos - start_pos;
            kp = (const half2*)(d_qkvg + (size_t)kt * 3088 + 2048 + kvh * 128 + lane * 4);
            vp = (const half2*)(d_qkvg + (size_t)kt * 3088 + 2560 + kvh * 128 + lane * 4);
        }
        float2 k01 = __half22float2(__ldg(kp + 0));
        float2 k23 = __half22float2(__ldg(kp + 1));
        float dot = warp_reduce_sum(q01.x*k01.x + q01.y*k01.y + q23.x*k23.x + q23.y*k23.y);
        float score = __shfl_sync(0xffffffff, dot, 0) * scale;

        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float beta  = __expf(score - m_new);
        l = l * alpha + beta;

        float2 v01 = __half22float2(__ldg(vp + 0));
        float2 v23 = __half22float2(__ldg(vp + 1));
        o0 = fmaf(o0, alpha, beta * v01.x);
        o1 = fmaf(o1, alpha, beta * v01.y);
        o2 = fmaf(o2, alpha, beta * v23.x);
        o3 = fmaf(o3, alpha, beta * v23.y);
        m = m_new;
    }

    float sig = 1.0f / (1.0f + __expf(-__half2float(d_qkvg[(size_t)t * 3088 + 3072 + h])));
    float fac = sig / l;
    half2* dst = (half2*)(d_act + (size_t)t * 2048 + h * 128 + lane * 4);
    dst[0] = __floats2half2_rn(o0 * fac, o1 * fac);
    dst[1] = __floats2half2_rn(o2 * fac, o3 * fac);
}

// 7b. Update SWA-256 ring buffer AFTER SWA attention finishes (copies last min(T, 256) tokens!)
__global__ void prefill_swa_kv_commit_kernel(
    const half*    __restrict__ d_qkvg,
    PagedKVPoolGPU              kv,
    int                         slot,
    int                         swa_idx,
    int                         start_pos,
    int                         T)
{
    int count = min(T, 256);
    int t_off = T - count;
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. count * 512 - 1 (half2 -> /2 = 256)
    int total = count * 256; // 512 halfs = 256 half2s per token
    if (idx >= total) return;

    int c = idx >> 8;     // 0 .. count - 1
    int d2 = idx & 255;   // 0 .. 255 (half2 index within 512 elems = 4 KV heads * 128)
    int t = t_off + c;
    int ring = (start_pos + t) & 255;

    half* kc_ring = kv.k_cache_swa + ((size_t)slot * 5 + swa_idx) * 256 * 512;
    half* vc_ring = kv.v_cache_swa + ((size_t)slot * 5 + swa_idx) * 256 * 512;

    ((half2*)(kc_ring + (size_t)ring * 512))[d2] = ((const half2*)(d_qkvg + (size_t)t * 3088 + 2048))[d2];
    ((half2*)(vc_ring + (size_t)ring * 512))[d2] = ((const half2*)(d_qkvg + (size_t)t * 3088 + 2560))[d2];
}

// ============================================================================
// 8. AMPERE TENSOR-CORE FLASHATTENTION-2 PREFILL OVER PAGED Q8_0 KV CACHE!!
//    - Grid: ( (T + 15) / 16, 4 ) -> 16 queries x 4 Q heads sharing 1 KV head!
//    - Block: 128 threads = 4 warps (warp w owns Q head h = 4*kvh + w)
//    - Q @ K^T: Ampere INT8 Tensor Core mma.sync.aligned.m16n8k32 (130 TOPS!)
//    - P @ V:   Ampere FP16 Tensor Core mma.sync.aligned.m16n8k16 (64.8 TFLOPS!)
//    - Zero-shuffle exact fragment match between m16n8k32 D-output and m16n8k16 A-input!
//    - Scales effortlessly to 128K-256K context in O(1) shared memory (12.5 KB/block)!
// ============================================================================
__global__ void __launch_bounds__(128, 3)
flash_attn_prefill_paged_q8_tc_kernel(
    const half*    __restrict__ d_qkvg,    // [T, 3088] FP16 (contains rotated Q + Gate)
    PagedKVPoolGPU              kv,
    half*          __restrict__ d_act,     // [T, 2048] FP16 output
    int                         slot,
    int                         full_idx,  // 0..5
    int                         start_pos,
    int                         T)
{
    int q_tile = blockIdx.x;
    int kvh    = blockIdx.y; // 0..3
    int q_base = q_tile * 16;
    if (q_base >= T) return;

    int tid  = threadIdx.x; // 0..127
    int warp = tid >> 5;    // 0..3 -> Q head offset
    int lane = tid & 31;
    int h    = kvh * 4 + warp;

    int groupID      = lane >> 2; // 0..7
    int tid_in_group = lane & 3;  // 0..3
    int q_lo_idx     = q_base + groupID;
    int q_hi_idx     = q_base + groupID + 8;
    int q_lo_pos     = start_pos + q_lo_idx;
    int q_hi_pos     = start_pos + q_hi_idx;

    // Shared memory: K_qs [32][128] (4 KB) + K_d [32][4] (256 B) + V_fp16 [32][128] (8 KB) = 12.5 KB!
    __shared__ __align__(16) int8_t s_Kqs[32][128];
    __shared__ __align__(16) half   s_Kd[32][4];
    __shared__ __align__(16) half   s_V[32][128];

    // Step 0: Load & quantize Q[16 x 128] for this warp's Q head into INT8 mma.m16n8k32 A-fragments!
    const float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)
    int   q_a[4][4];  // [sub 0..3][a0, a1, a2, a3]
    float q_d_lo[4];
    float q_d_hi[4];

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        // Load 8 dims for q_lo (4 at tid_in_group*4, 4 at +16) and 8 dims for q_hi
        auto quant_q_row = [&](int q_idx, int& out_lo, int& out_hi, float& out_d) {
            float f[8] = {0,0,0,0,0,0,0,0};
            if (q_idx < T) {
                const half2* qp = (const half2*)(d_qkvg + (size_t)q_idx * 3088 + h * 128 + sub * 32);
                float2 p0 = __half22float2(qp[tid_in_group * 2 + 0]);
                float2 p1 = __half22float2(qp[tid_in_group * 2 + 1]);
                float2 p2 = __half22float2(qp[8 + tid_in_group * 2 + 0]);
                float2 p3 = __half22float2(qp[8 + tid_in_group * 2 + 1]);
                f[0]=p0.x; f[1]=p0.y; f[2]=p1.x; f[3]=p1.y;
                f[4]=p2.x; f[5]=p2.y; f[6]=p3.x; f[7]=p3.y;
            }
            float amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                               fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
            // 4 threads with same groupID (tid_in_group 0..3) hold all 32 dims of this sub-block!
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            out_d = (amax * (1.0f / 127.0f)) * attn_scale;
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_lo = pack_4_int8(f[0], f[1], f[2], f[3], inv_d);
            out_hi = pack_4_int8(f[4], f[5], f[6], f[7], inv_d);
        };
        quant_q_row(q_lo_idx, q_a[sub][0], q_a[sub][2], q_d_lo[sub]);
        quant_q_row(q_hi_idx, q_a[sub][1], q_a[sub][3], q_d_hi[sub]);
    }

    // Running online softmax state for row q_lo and row q_hi
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;

    // Output accumulator O[16 x 128] in mma.m16n8k16 D-fragment layout: 16 N-tiles x 4 floats!
    float O[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { O[dt][0] = 0.0f; O[dt][1] = 0.0f; O[dt][2] = 0.0f; O[dt][3] = 0.0f; }

    // Maximum KV position needed by any query in this 16-token tile
    int max_k_pos = start_pos + min(T - 1, q_base + 15);
    int n_ktiles  = (max_k_pos / 32) + 1;
    const int* pt = kv.page_table + (size_t)slot * MAX_PAGES_PER_SEQ;

    for (int kt = 0; kt < n_ktiles; ++kt) {
        int k_base  = kt * 32;
        int pg_phys = __ldg(pt + (k_base >> KV_PAGE_SHIFT));
        int pg_off  = k_base & KV_PAGE_MASK; // 0, 32, 64, ..., 224 (exact multiple of 32!)

        size_t head_base = ((((size_t)pg_phys * 6 + full_idx) * 4 + kvh) * KV_PAGE_SIZE);
        const int8_t* kq_pg = kv.k_qs + head_base * 128;
        const int8_t* vq_pg = kv.v_qs + head_base * 128;
        const half*   kd_pg = kv.k_d  + head_base * 4;
        const half*   vd_pg = kv.v_d  + head_base * 4;

        // Cooperative load of K_qs[32][128], K_d[32][4], and dequantized V[32][128] (100% CONTIGUOUS!)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * 128; // 0..255
            int tok = idx >> 3;       // 0..31
            int v16 = idx & 7;        // 0..7 (16-byte chunk along 128 dims)
            int sub = v16 >> 1;       // 0..3 (Q8_0 sub-block)

            if (k_base + tok <= max_k_pos) {
                size_t t_off = (size_t)(pg_off + tok);
                int4 kq = __ldg(((const int4*)(kq_pg + t_off * 128)) + v16);
                *(int4*)(&s_Kqs[tok][v16 * 16]) = kq;
                if ((v16 & 1) == 0) {
                    s_Kd[tok][sub] = __ldg(kd_pg + t_off * 4 + sub);
                }

                int4 vq = __ldg(((const int4*)(vq_pg + t_off * 128)) + v16);
                float vd = __half2float(__ldg(vd_pg + t_off * 4 + sub));
                half2* vdst = (half2*)(&s_V[tok][v16 * 16]);
                auto dv4 = [&](int p, int o) {
                    vdst[o+0] = __floats2half2_rn((float)(int8_t)(p & 0xff) * vd,
                                                  (float)(int8_t)((p >> 8) & 0xff) * vd);
                    vdst[o+1] = __floats2half2_rn((float)(int8_t)((p >> 16) & 0xff) * vd,
                                                  (float)(int8_t)((p >> 24) & 0xff) * vd);
                };
                dv4(vq.x, 0); dv4(vq.y, 2); dv4(vq.z, 4); dv4(vq.w, 6);
            } else {
                *(int4*)(&s_Kqs[tok][v16 * 16]) = make_int4(0, 0, 0, 0);
                if ((v16 & 1) == 0) s_Kd[tok][sub] = __float2half(0.0f);
                half2* vdst = (half2*)(&s_V[tok][v16 * 16]);
                #pragma unroll
                for (int o = 0; o < 8; ++o) vdst[o] = __floats2half2_rn(0.0f, 0.0f);
            }
        }
        __syncthreads();

        // Step A: Q @ K^T -> S[16 x 32] via 4 N-tiles x 4 K-blocks of INT8 Tensor Core mma.m16n8k32!
        float s_lo[8], s_hi[8]; // 4 N-tiles x 2 cols per thread
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int k_off = nb * 8;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int b0 = *(const int*)(&s_Kqs[k_off + groupID][sub * 32 + tid_in_group * 4]);
                int b1 = *(const int*)(&s_Kqs[k_off + groupID][sub * 32 + tid_in_group * 4 + 16]);
                int d0, d1, d2, d3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(q_a[sub][0]), "r"(q_a[sub][1]), "r"(q_a[sub][2]), "r"(q_a[sub][3]),
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                float kd0 = __half2float(s_Kd[k_off + tid_in_group * 2 + 0][sub]);
                float kd1 = __half2float(s_Kd[k_off + tid_in_group * 2 + 1][sub]);
                acc0 = fmaf((float)d0, q_d_lo[sub] * kd0, acc0);
                acc1 = fmaf((float)d1, q_d_lo[sub] * kd1, acc1);
                acc2 = fmaf((float)d2, q_d_hi[sub] * kd0, acc2);
                acc3 = fmaf((float)d3, q_d_hi[sub] * kd1, acc3);
            }

            // Causal mask!
            int kp0 = k_base + k_off + tid_in_group * 2 + 0;
            int kp1 = k_base + k_off + tid_in_group * 2 + 1;
            s_lo[nb * 2 + 0] = (kp0 <= q_lo_pos && kp0 <= max_k_pos) ? acc0 : -1e30f;
            s_lo[nb * 2 + 1] = (kp1 <= q_lo_pos && kp1 <= max_k_pos) ? acc1 : -1e30f;
            s_hi[nb * 2 + 0] = (kp0 <= q_hi_pos && kp0 <= max_k_pos) ? acc2 : -1e30f;
            s_hi[nb * 2 + 1] = (kp1 <= q_hi_pos && kp1 <= max_k_pos) ? acc3 : -1e30f;
        }

        // Step B: Online Softmax across 32 KV tokens for q_lo and q_hi!
        float ml = -1e30f, mh = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ml = fmaxf(ml, s_lo[i]);
            mh = fmaxf(mh, s_hi[i]);
        }
        ml = fmaxf(ml, __shfl_xor_sync(0xffffffff, ml, 1));
        ml = fmaxf(ml, __shfl_xor_sync(0xffffffff, ml, 2));
        mh = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 1));
        mh = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 2));

        float m_lo_new = fmaxf(m_lo, ml);
        float m_hi_new = fmaxf(m_hi, mh);
        float alpha_lo = (m_lo > -1e20f) ? __expf(m_lo - m_lo_new) : 0.0f;
        float alpha_hi = (m_hi > -1e20f) ? __expf(m_hi - m_hi_new) : 0.0f;

        l_lo *= alpha_lo;
        l_hi *= alpha_hi;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            O[dt][0] *= alpha_lo; O[dt][1] *= alpha_lo;
            O[dt][2] *= alpha_hi; O[dt][3] *= alpha_hi;
        }

        float p_lo[8], p_hi[8];
        float sum_lo = 0.0f, sum_hi = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p_lo[i] = (s_lo[i] > -1e20f) ? __expf(s_lo[i] - m_lo_new) : 0.0f;
            p_hi[i] = (s_hi[i] > -1e20f) ? __expf(s_hi[i] - m_hi_new) : 0.0f;
            sum_lo += p_lo[i];
            sum_hi += p_hi[i];
        }
        sum_lo += __shfl_xor_sync(0xffffffff, sum_lo, 1);
        sum_lo += __shfl_xor_sync(0xffffffff, sum_lo, 2);
        sum_hi += __shfl_xor_sync(0xffffffff, sum_hi, 1);
        sum_hi += __shfl_xor_sync(0xffffffff, sum_hi, 2);
        l_lo += sum_lo; m_lo = m_lo_new;
        l_hi += sum_hi; m_hi = m_hi_new;

        // Pack P[16 x 32] directly into ZERO-SHUFFLE mma.m16n8k16 A-fragments (2 K-steps of 16!)
        uint32_t pa0[4], pa1[4];
        auto pack_h2 = [](float x, float y) -> uint32_t {
            half2 h2 = __floats2half2_rn(x, y);
            return *(const uint32_t*)&h2;
        };
        // K-step 0 (tokens 0..15): nb=0 -> a0/a1, nb=1 -> a2/a3
        pa0[0] = pack_h2(p_lo[0], p_lo[1]); pa0[1] = pack_h2(p_hi[0], p_hi[1]);
        pa0[2] = pack_h2(p_lo[2], p_lo[3]); pa0[3] = pack_h2(p_hi[2], p_hi[3]);
        // K-step 1 (tokens 16..31): nb=2 -> a0/a1, nb=3 -> a2/a3
        pa1[0] = pack_h2(p_lo[4], p_lo[5]); pa1[1] = pack_h2(p_hi[4], p_hi[5]);
        pa1[2] = pack_h2(p_lo[6], p_lo[7]); pa1[3] = pack_h2(p_hi[6], p_hi[7]);

        // Step C: P @ V -> dO_tile[16 x 128] via UNTHROTTLED 64.8 TFLOPS FP16-accum Tensor Core mma.m16n8k16.f16!
        // Since P in [0,1] over 32 tokens, per-tile |dO| << 65504 -> zero overflow, then accumulated into FP32 O[]!
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d_col = dt * 8 + groupID;
            uint32_t d01 = 0, d23 = 0;
            // K-step 0 (k = 0..15): b0 = (k=2t, 2t+1), b1 = (k=8+2t, 8+2t+1)
            half2 vb0 = __halves2half2(s_V[tid_in_group * 2 + 0][d_col], s_V[tid_in_group * 2 + 1][d_col]);
            half2 vb1 = __halves2half2(s_V[8 + tid_in_group * 2 + 0][d_col], s_V[8 + tid_in_group * 2 + 1][d_col]);
            uint32_t b0 = *(const uint32_t*)&vb0, b1 = *(const uint32_t*)&vb1;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(d01), "+r"(d23)
                : "r"(pa0[0]), "r"(pa0[1]), "r"(pa0[2]), "r"(pa0[3]), "r"(b0), "r"(b1)
            );

            // K-step 1 (k = 16..31)
            half2 vb2 = __halves2half2(s_V[16 + tid_in_group * 2 + 0][d_col], s_V[16 + tid_in_group * 2 + 1][d_col]);
            half2 vb3 = __halves2half2(s_V[24 + tid_in_group * 2 + 0][d_col], s_V[24 + tid_in_group * 2 + 1][d_col]);
            uint32_t b2 = *(const uint32_t*)&vb2, b3 = *(const uint32_t*)&vb3;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(d01), "+r"(d23)
                : "r"(pa1[0]), "r"(pa1[1]), "r"(pa1[2]), "r"(pa1[3]), "r"(b2), "r"(b3)
            );

            float2 f01 = __half22float2(*(const half2*)&d01);
            float2 f23 = __half22float2(*(const half2*)&d23);
            O[dt][0] += f01.x; O[dt][1] += f01.y;
            O[dt][2] += f23.x; O[dt][3] += f23.y;
        }
        __syncthreads();
    }

    // Epilogue: normalize O / l, multiply by sigmoid(gate[q, h]), write d_act[q, h*128 + d] (FP16)!
    if (q_lo_idx < T) {
        float sig = 1.0f / (1.0f + __expf(-__half2float(d_qkvg[(size_t)q_lo_idx * 3088 + 3072 + h])));
        float fac = (l_lo > 0.0f) ? (sig / l_lo) : 0.0f;
        half* dst = d_act + (size_t)q_lo_idx * 2048 + h * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            dst[dt * 8 + tid_in_group * 2 + 0] = __float2half(O[dt][0] * fac);
            dst[dt * 8 + tid_in_group * 2 + 1] = __float2half(O[dt][1] * fac);
        }
    }
    if (q_hi_idx < T) {
        float sig = 1.0f / (1.0f + __expf(-__half2float(d_qkvg[(size_t)q_hi_idx * 3088 + 3072 + h])));
        float fac = (l_hi > 0.0f) ? (sig / l_hi) : 0.0f;
        half* dst = d_act + (size_t)q_hi_idx * 2048 + h * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            dst[dt * 8 + tid_in_group * 2 + 0] = __float2half(O[dt][2] * fac);
            dst[dt * 8 + tid_in_group * 2 + 1] = __float2half(O[dt][3] * fac);
        }
    }
}

// 9. Prefill Final LM Head on ONLY the LAST token (uses single-token FP16->Q8_0 quant + GEMV!)
__global__ void prefill_last_token_norm_quant_kernel(
    const half*  __restrict__ d_norm_last, // [2048] FP16 (already output_normed!)
    int8_t*      __restrict__ g_xqs,
    float*       __restrict__ g_xd)
{
    int tid = threadIdx.x; // 0..127
    const half2* src = (const half2*)(d_norm_last + tid * 16);
    float v[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f = __half22float2(src[i]);
        v[2*i+0] = f.x; v[2*i+1] = f.y;
    }
    quantize_16_to_gmem(v, tid, g_xqs, g_xd);
}

__global__ void prefill_lm_head_kernel(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ g_logits,
    float*        __restrict__ g_argmax_val,
    int*          __restrict__ g_argmax_idx)
{
    __shared__ float s_rv[4];
    __shared__ int   s_ri[4];
    lm_head_and_argmax<true>(W_qs, W_d, g_xqs, g_xd, g_logits, g_argmax_val, g_argmax_idx, s_rv, s_ri);
}

__global__ void reduce_argmax_blocks_kernel(
    const float* __restrict__ g_val,
    const int*   __restrict__ g_idx,
    int                       n_blks,
    int*         __restrict__ out_tok)
{
    int lane = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int b = lane; b < n_blks; b += 32) {
        if (g_val[b] > bv) { bv = g_val[b]; bi = g_idx[b]; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, bv, off);
        int   oi = __shfl_down_sync(0xffffffff, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) *out_tok = bi;
}

// ============================================================================
// Prefill Engine Controller Class
// ============================================================================
class LFM3PrefillEngine {
public:
    cublasHandle_t cublas = nullptr;
    int max_chunk = 4096;

    int*   d_tok_ids = nullptr; // [max_chunk]
    float* d_res     = nullptr; // [max_chunk, 2048] FP32
    half*  d_norm    = nullptr; // [max_chunk, 2048] FP16
    half*  d_act     = nullptr; // [max_chunk, 2048] FP16
    half*  d_big     = nullptr; // [max_chunk, 15360] FP16 (bcx / qkvg / gu)
    half*  d_ffn     = nullptr; // [max_chunk, 7680] FP16
    half*  d_w_fp16  = nullptr; // [15360, 2048] FP16 reusable dequant scratch

    // Tiny LM head buffers
    int8_t* d_xqs = nullptr;
    float*  d_xd  = nullptr;
    float*  d_am_val = nullptr;
    int*    d_am_idx = nullptr;
    int*    d_next_tok = nullptr;

    void init(int chunk_size = 4096) {
        max_chunk = chunk_size;
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH));

        CUDA_CHECK(cudaMalloc(&d_tok_ids, (size_t)max_chunk * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_res,     (size_t)max_chunk * 2048 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_norm,    (size_t)max_chunk * 2048 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_act,     (size_t)max_chunk * 2048 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_big,     (size_t)max_chunk * 15360 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ffn,     (size_t)max_chunk * 7680 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w_fp16,  (size_t)15360 * 2048 * sizeof(half)));

        CUDA_CHECK(cudaMalloc(&d_xqs, 2048));
        CUDA_CHECK(cudaMalloc(&d_xd,  64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_am_val, 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_am_idx, 512 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_next_tok, sizeof(int)));

        size_t vram = (size_t)max_chunk * (2048*4 + (2048+2048+15360+7680)*2) + (size_t)15360*2048*2;
        printf("Chunked Tensor-Core Prefill Engine initialized: max_chunk=%d (%.1f MB scratch VRAM)\n",
               max_chunk, vram / (1024.0 * 1024.0));
    }

    void gemm_q8(const int8_t* W_qs, const half* W_d, const half* X, half* Y, int T, int M, int K,
                 cudaStream_t stream = 0, bool use_fp16_accum = true) {
        size_t total = (size_t)M * K;
        int blocks = (int)min((size_t)1024, (total / 16 + 255) / 256);
        dequant_q8_to_fp16_kernel<<<blocks, 256, 0, stream>>>(W_qs, W_d, d_w_fp16, total);

        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        // Row-major Y[T, M] = X[T, K] @ W[M, K]^T  <==>  Col-major Y_cm[M, T] = W_cm[K, M]^T @ X_cm[K, T]
        if (use_fp16_accum) {
            // Unthrottled 64.8 TFLOPS HMMA.16816.F16 on GeForce Ampere (2x faster than CUBLAS_COMPUTE_32F without driver hacks!)
            half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                M, T, K,
                &alpha_h,
                d_w_fp16, CUDA_R_16F, K,
                X,        CUDA_R_16F, K,
                &beta_h,
                Y,        CUDA_R_16F, M,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                M, T, K,
                &alpha,
                d_w_fp16, CUDA_R_16F, K,
                X,        CUDA_R_16F, K,
                &beta,
                Y,        CUDA_R_16F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }

    // Run ONE chunk of T <= max_chunk tokens starting at `start_pos` for `slot`!
    // If `compute_logits` is true, computes logits for the LAST token in `out_logits` (if non-null) and returns greedy next_tok.
    int prefill_chunk(
        const ModelWeightsGPU& model,
        PagedKVManager&        kv_mgr,
        int                    slot,
        const int*             h_tokens,
        int                    start_pos,
        int                    T,
        bool                   compute_logits,
        float*                 d_out_logits, // [128000] FP32 (must be non-null if compute_logits)
        cudaStream_t           stream = 0)
    {
        if (T <= 0 || T > max_chunk) throw std::runtime_error("Invalid prefill chunk size");
        if (!kv_mgr.ensure_capacity(slot, start_pos + T, stream)) {
            throw std::runtime_error("Out of Paged KV Cache memory!");
        }

        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_tokens, T * sizeof(int), cudaMemcpyHostToDevice, stream));
        float eps = model.cfg.rms_eps;

        // Embedding + Layer 0 norm
        prefill_embed_norm0_kernel<<<T, 128, 0, stream>>>(
            d_tok_ids, model.tok_embd_qs, model.tok_embd_d,
            model.h_layers[0].attn_norm, d_res, d_norm, T, eps);

        for (int l = 0; l < 24; ++l) {
            const LayerWeightsGPU& L = model.h_layers[l];

            if (L.type == 0) {
                // === CONV LAYER ===
                gemm_q8(L.conv_in_qs, L.conv_in_d, d_norm, d_big, T, 6144, 2048, stream);
                float* c_state = kv_mgr.gpu.conv_state + ((size_t)slot * 13 + L.state_idx) * 2048 * 6;
                prefill_shortconv_kernel<<<2048 / 32, 32, 0, stream>>>(d_big, L.conv_w, c_state, d_norm, T);
                gemm_q8(L.conv_out_qs, L.conv_out_d, d_norm, d_act, T, 2048, 2048, stream);
            } else {
                // === ATTN LAYER (FULL or SWA) ===
                bool is_swa = (L.type == 2);
                gemm_q8(L.qkvg_qs, L.qkvg_d, d_norm, d_big, T, 3088, 2048, stream);

                const float* ifreq = is_swa ? model.inv_freq_swa : model.inv_freq_full;
                int qk_blks = (T * 20 + 3) / 4;
                prefill_qknorm_rope_kv_kernel<<<qk_blks, 128, 0, stream>>>(
                    d_big, L.q_norm, L.k_norm, ifreq, kv_mgr.gpu, slot, L.state_idx, is_swa, start_pos, T, eps);

                if (is_swa) {
                    int swa_blks = (T * 16 + 3) / 4;
                    flash_attn_prefill_swa_kernel<<<swa_blks, 128, 0, stream>>>(
                        d_big, kv_mgr.gpu, d_norm, slot, L.state_idx, start_pos, T);
                    int commit_cnt = min(T, 256) * 256;
                    prefill_swa_kv_commit_kernel<<<(commit_cnt + 255) / 256, 256, 0, stream>>>(
                        d_big, kv_mgr.gpu, slot, L.state_idx, start_pos, T);
                } else {
                    dim3 grid((T + 15) / 16, 4);
                    flash_attn_prefill_paged_q8_tc_kernel<<<grid, 128, 0, stream>>>(
                        d_big, kv_mgr.gpu, d_norm, slot, L.state_idx, start_pos, T);
                }

                gemm_q8(L.wo_qs, L.wo_d, d_norm, d_act, T, 2048, 2048, stream);
            }

            // Sandwich post-attn norm + residual + ffn_norm
            prefill_sandwich_res_prenorm_kernel<<<T, 128, 0, stream>>>(
                d_act, d_res, L.post_attn_norm, L.ffn_norm, d_norm, T, eps);

            // FFN Gate + Up (15360x2048) -> SwiGLU -> FFN Down (2048x7680)
            gemm_q8(L.ffn_gu_qs, L.ffn_gu_d, d_norm, d_big, T, 15360, 2048, stream);
            int sw_blks = (int)min((size_t)1024, ((size_t)T * 7680 + 255) / 256);
            prefill_swiglu_kernel<<<sw_blks, 256, 0, stream>>>(d_big, d_ffn, T);
            gemm_q8(L.ffn_down_qs, L.ffn_down_d, d_ffn, d_act, T, 2048, 7680, stream);

            // Sandwich post-ffw norm + residual + next attn_norm (or output_norm)
            const float* next_pre = (l < 23) ? model.h_layers[l + 1].attn_norm : model.output_norm;
            prefill_sandwich_res_prenorm_kernel<<<T, 128, 0, stream>>>(
                d_act, d_res, L.post_ffw_norm, next_pre, d_norm, T, eps);
        }

        kv_mgr.slot_seq_len[slot] = start_pos + T;

        if (!compute_logits) return -1;

        // Compute LM Head on ONLY the last token of the chunk!
        const half* last_norm = d_norm + (size_t)(T - 1) * 2048;
        prefill_last_token_norm_quant_kernel<<<1, 128, 0, stream>>>(last_norm, d_xqs, d_xd);
        int lm_blks = 228;
        prefill_lm_head_kernel<<<lm_blks, 128, 0, stream>>>(
            model.tok_embd_qs, model.tok_embd_d, d_xqs, d_xd, d_out_logits, d_am_val, d_am_idx);
        reduce_argmax_blocks_kernel<<<1, 32, 0, stream>>>(d_am_val, d_am_idx, lm_blks, d_next_tok);

        int next_tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_next_tok, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return next_tok;
    }

    void free_gpu() {
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        cudaFree(d_tok_ids); cudaFree(d_res); cudaFree(d_norm);
        cudaFree(d_act); cudaFree(d_big); cudaFree(d_ffn); cudaFree(d_w_fp16);
        cudaFree(d_xqs); cudaFree(d_xd); cudaFree(d_am_val); cudaFree(d_am_idx); cudaFree(d_next_tok);
    }
};
