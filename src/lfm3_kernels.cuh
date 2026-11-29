#pragma once

#include "gguf_loader.hpp"
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// Runtime state & scratchbuffers for LFM3-1.7B decode (all GPU-resident)
struct LFM3StateGPU {
    int max_seq_len = 4096;
    int max_splits  = 48;

    // 13 CONV layers: [13, 2048, 6] float32 (639 KB)
    float* conv_state = nullptr;

    // 6 FULL attention layers: [6, max_seq_len, 4, 128] fp16 for K and V
    half* k_cache_full = nullptr;
    half* v_cache_full = nullptr;

    // 5 SWA attention layers (window = 256 ring buffer): [5, 256, 4, 128] fp16 for K and V
    half* k_cache_swa = nullptr;
    half* v_cache_swa = nullptr;

    // Tiny L2-resident activation buffers (total < 64 KB!)
    float*  g_res  = nullptr; // [2048] residual stream
    float*  g_act  = nullptr; // [2048] operator / down output
    float*  g_qkvg = nullptr; // [3088] Q(2048) | K(512) | V(512) | Gate(16)
    float*  g_ffn  = nullptr; // [7680] SwiGLU intermediate
    int8_t* g_xqs  = nullptr; // [7680] L2-resident quantized activations (replaces 8KB smem!)
    float*  g_xd   = nullptr; // [240]  L2-resident activation block scales

    // Split-KV FlashDecoding partial buffers: [16 heads, max_splits, 130 floats (m, l, O[128])]
    float* g_attn_partial = nullptr;

    // Argmax reduction buffers: [max_blocks]
    float* g_argmax_val = nullptr;
    int*   g_argmax_idx = nullptr;

    // Optional full logits buffer [128000] and next token output [1]
    float* g_logits = nullptr;
    int*   g_next_token = nullptr;

    void alloc(int max_ctx = 4096) {
        max_seq_len = max_ctx;
        max_splits  = 48;
        CUDA_CHECK(cudaMalloc(&conv_state,   (size_t)13 * 2048 * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&k_cache_full, (size_t)6 * max_seq_len * 4 * 128 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&v_cache_full, (size_t)6 * max_seq_len * 4 * 128 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&k_cache_swa,  (size_t)5 * 256 * 4 * 128 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&v_cache_swa,  (size_t)5 * 256 * 4 * 128 * sizeof(half)));

        CUDA_CHECK(cudaMalloc(&g_res,  2048 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_act,  2048 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_qkvg, 3088 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_ffn,  7680 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_xqs,  7680 * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&g_xd,   240  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_attn_partial, (size_t)16 * max_splits * 130 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_argmax_val, 1024 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_argmax_idx, 1024 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g_logits, 128000 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_next_token, sizeof(int)));
        reset();
    }

    void reset() {
        CUDA_CHECK(cudaMemset(conv_state, 0, (size_t)13 * 2048 * 6 * sizeof(float)));
    }

    void free_gpu() {
        cudaFree(conv_state);
        cudaFree(k_cache_full); cudaFree(v_cache_full);
        cudaFree(k_cache_swa);  cudaFree(v_cache_swa);
        cudaFree(g_res); cudaFree(g_act); cudaFree(g_qkvg); cudaFree(g_ffn);
        cudaFree(g_xqs); cudaFree(g_xd);
        cudaFree(g_attn_partial);
        cudaFree(g_argmax_val); cudaFree(g_argmax_idx);
        cudaFree(g_logits); cudaFree(g_next_token);
    }
};

// ============================================================================
// Device helper primitives (128 threads/block = 4 warps/block, < 256B smem!)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float block_reduce_sum_128(float v, float* s_red) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    __syncthreads();
    return total;
}

__device__ __forceinline__ int pack_4_int8(float f0, float f1, float f2, float f3, float inv_d) {
    int q0 = max(-127, min(127, __float2int_rn(f0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(f1 * inv_d)));
    int q2 = max(-127, min(127, __float2int_rn(f2 * inv_d)));
    int q3 = max(-127, min(127, __float2int_rn(f3 * inv_d)));
    return (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
}

__device__ __forceinline__ int dp16(int4 a, int4 b) {
    int dp = 0;
    dp = __dp4a(a.x, b.x, dp);
    dp = __dp4a(a.y, b.y, dp);
    dp = __dp4a(a.z, b.z, dp);
    dp = __dp4a(a.w, b.w, dp);
    return dp;
}

// Quantize 16 floats held in thread (hb and hb^1 form a 32-elem Q8_0 block in same warp)
// Writes directly to L2 g_xqs/g_xd!
__device__ __forceinline__ void quantize_16_to_gmem(
    const float v[16], int hb, int8_t* g_xqs, float* g_xd)
{
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int4 qv;
    qv.x = pack_4_int8(v[0],  v[1],  v[2],  v[3],  inv_d);
    qv.y = pack_4_int8(v[4],  v[5],  v[6],  v[7],  inv_d);
    qv.z = pack_4_int8(v[8],  v[9],  v[10], v[11], inv_d);
    qv.w = pack_4_int8(v[12], v[13], v[14], v[15], inv_d);
    ((int4*)g_xqs)[hb] = qv;
    if ((hb & 1) == 0) g_xd[hb >> 1] = d;
}

// Single-block (block 0 only! ZERO L2 contention!) Embedding + Layer-0 RMSNorm + Q8 quant -> L2 g_xqs/g_xd
__device__ __forceinline__ void embed_norm0_quant_blk0(
    const int8_t* __restrict__ tok_embd_qs,
    const half*   __restrict__ tok_embd_d,
    const float*  __restrict__ norm0_w,
    float*        __restrict__ g_res,
    int8_t*       __restrict__ g_xqs,
    float*        __restrict__ g_xd,
    int token_id, float eps, float* s_red)
{
    if (blockIdx.x != 0) return;
    int tid = threadIdx.x; // 0..127
    const int8_t* emb_q = tok_embd_qs + (size_t)token_id * 2048 + tid * 16;
    float emb_d = __half2float(__ldg(tok_embd_d + (size_t)token_id * 64 + (tid >> 1)));
    int4 eq = __ldg((const int4*)emb_q);

    float e[16];
    auto unpack4 = [&](int packed, int off) {
        e[off+0] = (float)(int8_t)(packed & 0xff) * emb_d;
        e[off+1] = (float)(int8_t)((packed >> 8) & 0xff) * emb_d;
        e[off+2] = (float)(int8_t)((packed >> 16) & 0xff) * emb_d;
        e[off+3] = (float)(int8_t)((packed >> 24) & 0xff) * emb_d;
    };
    unpack4(eq.x, 0); unpack4(eq.y, 4); unpack4(eq.z, 8); unpack4(eq.w, 12);

    float4* dst = (float4*)(g_res + tid * 16);
    dst[0] = make_float4(e[0], e[1], e[2], e[3]);
    dst[1] = make_float4(e[4], e[5], e[6], e[7]);
    dst[2] = make_float4(e[8], e[9], e[10], e[11]);
    dst[3] = make_float4(e[12], e[13], e[14], e[15]);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) sq += e[i] * e[i];
    float inv_rms = rsqrtf(block_reduce_sum_128(sq, s_red) * (1.0f / 2048.0f) + eps);

    const float4* pw = (const float4*)(norm0_w + tid * 16);
    float4 w0 = __ldg(pw+0), w1 = __ldg(pw+1), w2 = __ldg(pw+2), w3 = __ldg(pw+3);
    e[0]*=inv_rms*w0.x; e[1]*=inv_rms*w0.y; e[2]*=inv_rms*w0.z; e[3]*=inv_rms*w0.w;
    e[4]*=inv_rms*w1.x; e[5]*=inv_rms*w1.y; e[6]*=inv_rms*w1.z; e[7]*=inv_rms*w1.w;
    e[8]*=inv_rms*w2.x; e[9]*=inv_rms*w2.y; e[10]*=inv_rms*w2.z; e[11]*=inv_rms*w2.w;
    e[12]*=inv_rms*w3.x; e[13]*=inv_rms*w3.y; e[14]*=inv_rms*w3.z; e[15]*=inv_rms*w3.w;

    quantize_16_to_gmem(e, tid, g_xqs, g_xd);
}

// Single-block (block 0 ONLY -> zero L2 contention!) FUSED:
//   y_norm = RMSNorm(g_act, post_w)
//   g_res += y_norm
//   pre    = RMSNorm(g_res, pre_w)
//   g_xqs, g_xd = QuantQ8_0(pre)
__device__ __forceinline__ void fused_sandwich_res_prenorm_blk0(
    const float* __restrict__ g_act,
    float*       __restrict__ g_res,
    const float* __restrict__ post_w,
    const float* __restrict__ pre_w,
    float eps,
    int8_t* g_xqs, float* g_xd, float* s_red)
{
    if (blockIdx.x != 0) return;
    int tid = threadIdx.x; // 0..127 -> elements [tid*16 .. tid*16+15]
    const float4* p_act  = (const float4*)(g_act  + tid * 16);
    float4*       p_res  = (float4*)(g_res        + tid * 16);
    const float4* p_post = (const float4*)(post_w + tid * 16);
    const float4* p_pre  = (const float4*)(pre_w  + tid * 16);

    float4 y0 = p_act[0], y1 = p_act[1], y2 = p_act[2], y3 = p_act[3];
    float sq_y = y0.x*y0.x + y0.y*y0.y + y0.z*y0.z + y0.w*y0.w
               + y1.x*y1.x + y1.y*y1.y + y1.z*y1.z + y1.w*y1.w
               + y2.x*y2.x + y2.y*y2.y + y2.z*y2.z + y2.w*y2.w
               + y3.x*y3.x + y3.y*y3.y + y3.z*y3.z + y3.w*y3.w;
    float inv_rms_y = rsqrtf(block_reduce_sum_128(sq_y, s_red) * (1.0f / 2048.0f) + eps);

    float4 r0 = p_res[0], r1 = p_res[1], r2 = p_res[2], r3 = p_res[3];
    float4 w0 = __ldg(p_post + 0), w1 = __ldg(p_post + 1), w2 = __ldg(p_post + 2), w3 = __ldg(p_post + 3);

    r0.x += y0.x * inv_rms_y * w0.x; r0.y += y0.y * inv_rms_y * w0.y;
    r0.z += y0.z * inv_rms_y * w0.z; r0.w += y0.w * inv_rms_y * w0.w;
    r1.x += y1.x * inv_rms_y * w1.x; r1.y += y1.y * inv_rms_y * w1.y;
    r1.z += y1.z * inv_rms_y * w1.z; r1.w += y1.w * inv_rms_y * w1.w;
    r2.x += y2.x * inv_rms_y * w2.x; r2.y += y2.y * inv_rms_y * w2.y;
    r2.z += y2.z * inv_rms_y * w2.z; r2.w += y2.w * inv_rms_y * w2.w;
    r3.x += y3.x * inv_rms_y * w3.x; r3.y += y3.y * inv_rms_y * w3.y;
    r3.z += y3.z * inv_rms_y * w3.z; r3.w += y3.w * inv_rms_y * w3.w;

    p_res[0] = r0; p_res[1] = r1; p_res[2] = r2; p_res[3] = r3;

    float sq_r = r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w
               + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w
               + r2.x*r2.x + r2.y*r2.y + r2.z*r2.z + r2.w*r2.w
               + r3.x*r3.x + r3.y*r3.y + r3.z*r3.z + r3.w*r3.w;
    float inv_rms_r = rsqrtf(block_reduce_sum_128(sq_r, s_red) * (1.0f / 2048.0f) + eps);

    float4 u0 = __ldg(p_pre + 0), u1 = __ldg(p_pre + 1), u2 = __ldg(p_pre + 2), u3 = __ldg(p_pre + 3);
    float xn[16];
    xn[0]  = r0.x * inv_rms_r * u0.x; xn[1]  = r0.y * inv_rms_r * u0.y;
    xn[2]  = r0.z * inv_rms_r * u0.z; xn[3]  = r0.w * inv_rms_r * u0.w;
    xn[4]  = r1.x * inv_rms_r * u1.x; xn[5]  = r1.y * inv_rms_r * u1.y;
    xn[6]  = r1.z * inv_rms_r * u1.z; xn[7]  = r1.w * inv_rms_r * u1.w;
    xn[8]  = r2.x * inv_rms_r * u2.x; xn[9]  = r2.y * inv_rms_r * u2.y;
    xn[10] = r2.z * inv_rms_r * u2.z; xn[11] = r2.w * inv_rms_r * u2.w;
    xn[12] = r3.x * inv_rms_r * u3.x; xn[13] = r3.y * inv_rms_r * u3.y;
    xn[14] = r3.z * inv_rms_r * u3.z; xn[15] = r3.w * inv_rms_r * u3.w;

    quantize_16_to_gmem(xn, tid, g_xqs, g_xd);
}

// Fast 1-block quantize g_act[2048] -> g_xqs/g_xd (block 0 only)
__device__ __forceinline__ void quant_2048_blk0(
    const float* __restrict__ g_vec, int8_t* g_xqs, float* g_xd)
{
    if (blockIdx.x != 0) return;
    int tid = threadIdx.x;
    const float4* src = (const float4*)(g_vec + tid * 16);
    float v[16];
    float4 a0 = src[0], a1 = src[1], a2 = src[2], a3 = src[3];
    v[0]=a0.x; v[1]=a0.y; v[2]=a0.z; v[3]=a0.w;
    v[4]=a1.x; v[5]=a1.y; v[6]=a1.z; v[7]=a1.w;
    v[8]=a2.x; v[9]=a2.y; v[10]=a2.z; v[11]=a2.w;
    v[12]=a3.x; v[13]=a3.y; v[14]=a3.z; v[15]=a3.w;
    quantize_16_to_gmem(v, tid, g_xqs, g_xd);
}

// Fast 4-block quantize g_ffn[7680] -> g_xqs/g_xd (4 blocks x 128 threads = 512 >= 480 half-blocks in 1 shot!)
__device__ __forceinline__ void quant_7680_4blks(
    const float* __restrict__ g_vec, int8_t* g_xqs, float* g_xd)
{
    int hb = blockIdx.x * 128 + threadIdx.x;
    if (hb >= 480) return;
    const float4* src = (const float4*)(g_vec + hb * 16);
    float v[16];
    float4 a0 = src[0], a1 = src[1], a2 = src[2], a3 = src[3];
    v[0]=a0.x; v[1]=a0.y; v[2]=a0.z; v[3]=a0.w;
    v[4]=a1.x; v[5]=a1.y; v[6]=a1.z; v[7]=a1.w;
    v[8]=a2.x; v[9]=a2.y; v[10]=a2.z; v[11]=a2.w;
    v[12]=a3.x; v[13]=a3.y; v[14]=a3.z; v[15]=a3.w;
    quantize_16_to_gmem(v, hb, g_xqs, g_xd);
}

// ============================================================================
// High-Bandwidth Aligned Q8_0 GEMV Primitives (reads x from L2 ONCE into regs!)
// ============================================================================

// 1. ULTRA-FAST ZERO-SYNC HW16 GEMV (16 threads/row -> 1824 half-warps on 228 blocks!)
//    Used for M >= 3088 (qkvg=3088, conv_in=6144) — zero __syncthreads(), 100% coalesced 256B loads!
__device__ __forceinline__ void gemv_q8_k2048_hw16(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ Y,
    int M)
{
    int tid = threadIdx.x;
    int hw_in_blk = tid >> 4; // 0..7
    int sub_lane  = tid & 15; // 0..15
    int global_hw = blockIdx.x * 8 + hw_in_blk;
    int total_hws = gridDim.x * 8;

    const int4* gx  = (const int4*)g_xqs;
    const int4* wq4 = (const int4*)W_qs;

    for (int row = global_hw; row < M; row += total_hws) {
        const int4* wr = wq4 + (size_t)row * 128;
        const half* dr = W_d + (size_t)row * 64;
        float acc = 0.0f;

        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int k = step * 16 + sub_lane;
            int4  xv = __ldg(gx + k);
            float xd = __ldg(g_xd + (k >> 1));
            int4  wv = __ldg(wr + k);
            float wd = __half2float(__ldg(dr + (k >> 1)));
            acc = fmaf((float)dp16(wv, xv), wd * xd, acc);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffff, acc, off, 16);
        }
        if (sub_lane == 0) Y[row] = acc;
    }
}

// 1b. FUSED ShortConv Update + Direct Q8_0 Quantization (64 warps = 16 blocks, 1 warp = 32 channels = 1 Q8_0 block!)
//     Reads interleaved g_ffn[3*j + 0..2] (reusing g_ffn as 6144-float scratch!), updates conv_state,
//     computes C * conv_out, AND quantizes 32 channels directly into g_xqs/g_xd with coalesced 32B stores!
__device__ __forceinline__ void fused_shortconv_and_quant_2048(
    const float* __restrict__ g_bcx,   // [6144] interleaved (B_j, C_j, X_j)
    const float* __restrict__ conv_w,  // [2048, 7]
    float*       __restrict__ state,   // [2048, 6]
    int8_t*      __restrict__ g_xqs,   // [2048]
    float*       __restrict__ g_xd)    // [64]
{
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int global_warp = blockIdx.x * 4 + warp_in_blk; // 0..63 -> 64 Q8_0 blocks of 32 channels!
    if (global_warp >= 64) return;

    int j = global_warp * 32 + lane;
    const float* bcx = g_bcx + 3 * j;
    float B = bcx[0], C = bcx[1], X = bcx[2];
    float bx = B * X;

    float* st = state + j * 6;
    const float* cw = conv_w + j * 7;
    float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4], s5 = st[5];
    float conv_out = fmaf(s0, cw[0], fmaf(s1, cw[1], fmaf(s2, cw[2],
                     fmaf(s3, cw[3], fmaf(s4, cw[4], fmaf(s5, cw[5], bx * cw[6]))))));
    st[0] = s1; st[1] = s2; st[2] = s3; st[3] = s4; st[4] = s5; st[5] = bx;
    float val = C * conv_out;

    // Warp-level Q8_0 quantization (32 channels = 1 exact Q8_0 block!)
    float amax = warp_reduce_max(fabsf(val));
    amax = __shfl_sync(0xffffffff, amax, 0);
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(val * inv_d)));
    // Pack 4 consecutive lanes into 1 int32 store for clean 32-byte coalescing!
    int q0 = q & 0xff;
    int q1 = __shfl_down_sync(0xffffffff, q0, 1);
    int q2 = __shfl_down_sync(0xffffffff, q0, 2);
    int q3 = __shfl_down_sync(0xffffffff, q0, 3);
    if ((lane & 3) == 0) {
        ((int*)g_xqs)[global_warp * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) g_xd[global_warp] = d;
}

// 2. General K=2048 Block-per-row GEMV with Ping-Pong s_red (1 sync per row, 2x unrolled!)
__device__ __forceinline__ void gemv_q8_k2048_blk(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ Y,
    int M, float* s_red) // 16 floats (2 x 8)
{
    int tid = threadIdx.x; // 0..127
    int warp = tid >> 5;
    int lane = tid & 31;
    int blk = tid >> 1;

    int4  xv = __ldg(((const int4*)g_xqs) + tid);
    float xd = __ldg(g_xd + blk);
    const int4* wq4 = (const int4*)W_qs;

    int parity = 0;
    int step = gridDim.x;
    int row = blockIdx.x;

    // 2-row unrolled loop: 2x LDG.E.128 in flight, 1 __syncthreads() per 2 rows!!
    for (; row + step < M; row += 2 * step) {
        int r0 = row;
        int r1 = row + step;
        int4 wv0 = __ldg(wq4 + (size_t)r0 * 128 + tid);
        int4 wv1 = __ldg(wq4 + (size_t)r1 * 128 + tid);
        float wd0 = __half2float(__ldg(W_d + (size_t)r0 * 64 + blk));
        float wd1 = __half2float(__ldg(W_d + (size_t)r1 * 64 + blk));

        float v0 = warp_reduce_sum((float)dp16(wv0, xv) * (wd0 * xd));
        float v1 = warp_reduce_sum((float)dp16(wv1, xv) * (wd1 * xd));

        float* sr = s_red + parity * 8;
        if (lane == 0) { sr[warp] = v0; sr[warp + 4] = v1; }
        __syncthreads();
        if (tid == 0) Y[r0] = sr[0] + sr[1] + sr[2] + sr[3];
        if (tid == 1) Y[r1] = sr[4] + sr[5] + sr[6] + sr[7];
        parity ^= 1;
    }
    if (row < M) {
        int4 wv0 = __ldg(wq4 + (size_t)row * 128 + tid);
        float wd0 = __half2float(__ldg(W_d + (size_t)row * 64 + blk));
        float v0 = warp_reduce_sum((float)dp16(wv0, xv) * (wd0 * xd));
        float* sr = s_red + parity * 8;
        if (lane == 0) sr[warp] = v0;
        __syncthreads();
        if (tid == 0) Y[row] = sr[0] + sr[1] + sr[2] + sr[3];
    }
    __syncthreads();
}

// 3. FUSED Gate + Up + SwiGLU (7680 channels, K = 2048) -> ALREADY HIT 389.3 GB/s!!
//    1 warp per channel, ZERO __syncthreads(), x held 100% in registers!
__device__ __forceinline__ void fused_gate_up_swiglu(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ g_ffn)
{
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int global_warp = blockIdx.x * 4 + warp_in_blk;
    int total_warps = gridDim.x * 4;

    const int4* gx = (const int4*)g_xqs;
    int4  x0 = __ldg(gx + lane +  0), x1 = __ldg(gx + lane + 32);
    int4  x2 = __ldg(gx + lane + 64), x3 = __ldg(gx + lane + 96);
    float xd0 = __ldg(g_xd + ((lane +  0) >> 1));
    float xd1 = __ldg(g_xd + ((lane + 32) >> 1));
    float xd2 = __ldg(g_xd + ((lane + 64) >> 1));
    float xd3 = __ldg(g_xd + ((lane + 96) >> 1));

    const int4* wq4 = (const int4*)W_qs;

    for (int j = global_warp; j < 7680; j += total_warps) {
        size_t rg = (size_t)(2 * j + 0);
        size_t ru = (size_t)(2 * j + 1);

        const int4* wg = wq4 + rg * 128;
        const half* dg = W_d + rg * 64;
        const int4* wu = wq4 + ru * 128;
        const half* du = W_d + ru * 64;

        float acc_g = 0.0f, acc_u = 0.0f;

        acc_g = fmaf((float)dp16(__ldg(wg + lane +  0), x0), __half2float(__ldg(dg + ((lane +  0) >> 1))) * xd0, acc_g);
        acc_u = fmaf((float)dp16(__ldg(wu + lane +  0), x0), __half2float(__ldg(du + ((lane +  0) >> 1))) * xd0, acc_u);

        acc_g = fmaf((float)dp16(__ldg(wg + lane + 32), x1), __half2float(__ldg(dg + ((lane + 32) >> 1))) * xd1, acc_g);
        acc_u = fmaf((float)dp16(__ldg(wu + lane + 32), x1), __half2float(__ldg(du + ((lane + 32) >> 1))) * xd1, acc_u);

        acc_g = fmaf((float)dp16(__ldg(wg + lane + 64), x2), __half2float(__ldg(dg + ((lane + 64) >> 1))) * xd2, acc_g);
        acc_u = fmaf((float)dp16(__ldg(wu + lane + 64), x2), __half2float(__ldg(du + ((lane + 64) >> 1))) * xd2, acc_u);

        acc_g = fmaf((float)dp16(__ldg(wg + lane + 96), x3), __half2float(__ldg(dg + ((lane + 96) >> 1))) * xd3, acc_g);
        acc_u = fmaf((float)dp16(__ldg(wu + lane + 96), x3), __half2float(__ldg(du + ((lane + 96) >> 1))) * xd3, acc_u);

        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);

        if (lane == 0) {
            float silu_g = acc_g / (1.0f + __expf(-acc_g));
            g_ffn[j] = silu_g * acc_u;
        }
    }
}

// 4. FFN Down GEMV (M = 2048, K = 7680 = 480 int4s = 240 Q8_0 blocks)
//    Reads x from L2 g_xqs/g_xd ONCE into registers, ping-pong s_red (1 sync per row!)
__device__ __forceinline__ void gemv_q8_down_7680(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ g_act,
    float*        __restrict__ s_red)
{
    int tid = threadIdx.x; // 0..127
    int warp = tid >> 5;
    int lane = tid & 31;

    const int4* gx = (const int4*)g_xqs;
    int4  x0 = __ldg(gx + tid +   0);
    int4  x1 = __ldg(gx + tid + 128);
    int4  x2 = __ldg(gx + tid + 256);
    int4  x3 = (tid < 96) ? __ldg(gx + tid + 384) : make_int4(0,0,0,0);

    float xd0 = __ldg(g_xd + ((tid +   0) >> 1));
    float xd1 = __ldg(g_xd + ((tid + 128) >> 1));
    float xd2 = __ldg(g_xd + ((tid + 256) >> 1));
    float xd3 = (tid < 96) ? __ldg(g_xd + ((tid + 384) >> 1)) : 0.0f;

    const int4* wq4 = (const int4*)W_qs;
    int parity = 0;

    for (int row = blockIdx.x; row < 2048; row += gridDim.x) {
        const int4* wr = wq4 + (size_t)row * 480;
        const half* dr = W_d + (size_t)row * 240;

        float acc = 0.0f;
        acc = fmaf((float)dp16(__ldg(wr + tid +   0), x0), __half2float(__ldg(dr + ((tid +   0) >> 1))) * xd0, acc);
        acc = fmaf((float)dp16(__ldg(wr + tid + 128), x1), __half2float(__ldg(dr + ((tid + 128) >> 1))) * xd1, acc);
        acc = fmaf((float)dp16(__ldg(wr + tid + 256), x2), __half2float(__ldg(dr + ((tid + 256) >> 1))) * xd2, acc);
        if (tid < 96) {
            acc = fmaf((float)dp16(__ldg(wr + tid + 384), x3), __half2float(__ldg(dr + ((tid + 384) >> 1))) * xd3, acc);
        }

        acc = warp_reduce_sum(acc);
        float* sr = s_red + parity * 4;
        if (lane == 0) sr[warp] = acc;
        __syncthreads();
        if (tid == 0) g_act[row] = sr[0] + sr[1] + sr[2] + sr[3];
        parity ^= 1;
    }
    __syncthreads();
}

// 5. FUSED QK-Norm + Partial/Full NeoX RoPE + KV-Cache Store
__device__ __forceinline__ void qknorm_rope_kvstore(
    float*       __restrict__ g_qkvg,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    half*        __restrict__ k_cache,
    half*        __restrict__ v_cache,
    int pos, int kv_slot, float eps)
{
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int global_warp = blockIdx.x * 4 + warp_in_blk;

    if (global_warp < 16) {
        float* qh = g_qkvg + global_warp * 128;
        int j0 = lane, j1 = lane + 32;
        float a0 = qh[j0], b0 = qh[j0 + 64];
        float a1 = qh[j1], b1 = qh[j1 + 64];
        float sq = warp_reduce_sum(a0*a0 + b0*b0 + a1*a1 + b1*b1);
        float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sq, 0) * (1.0f / 128.0f) + eps);

        a0 *= inv_rms * q_norm_w[j0];      b0 *= inv_rms * q_norm_w[j0 + 64];
        a1 *= inv_rms * q_norm_w[j1];      b1 *= inv_rms * q_norm_w[j1 + 64];

        float c0, s0, c1, s1;
        __sincosf((float)pos * inv_freq[j0], &s0, &c0);
        __sincosf((float)pos * inv_freq[j1], &s1, &c1);

        qh[j0]      = a0 * c0 - b0 * s0;   qh[j0 + 64] = a0 * s0 + b0 * c0;
        qh[j1]      = a1 * c1 - b1 * s1;   qh[j1 + 64] = a1 * s1 + b1 * c1;
    } else if (global_warp < 20) {
        int kvh = global_warp - 16;
        const float* kh = g_qkvg + 2048 + kvh * 128;
        const float* vh = g_qkvg + 2560 + kvh * 128;
        half* k_dst = k_cache + ((size_t)kv_slot * 4 + kvh) * 128;
        half* v_dst = v_cache + ((size_t)kv_slot * 4 + kvh) * 128;

        int j0 = lane, j1 = lane + 32;
        float a0 = kh[j0], b0 = kh[j0 + 64];
        float a1 = kh[j1], b1 = kh[j1 + 64];
        float sq = warp_reduce_sum(a0*a0 + b0*b0 + a1*a1 + b1*b1);
        float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sq, 0) * (1.0f / 128.0f) + eps);

        a0 *= inv_rms * k_norm_w[j0];      b0 *= inv_rms * k_norm_w[j0 + 64];
        a1 *= inv_rms * k_norm_w[j1];      b1 *= inv_rms * k_norm_w[j1 + 64];

        float c0, s0, c1, s1;
        __sincosf((float)pos * inv_freq[j0], &s0, &c0);
        __sincosf((float)pos * inv_freq[j1], &s1, &c1);

        k_dst[j0]      = __float2half(a0 * c0 - b0 * s0);
        k_dst[j0 + 64] = __float2half(a0 * s0 + b0 * c0);
        k_dst[j1]      = __float2half(a1 * c1 - b1 * s1);
        k_dst[j1 + 64] = __float2half(a1 * s1 + b1 * c1);

        v_dst[j0]      = __float2half(vh[j0]);
        v_dst[j0 + 64] = __float2half(vh[j0 + 64]);
        v_dst[j1]      = __float2half(vh[j1]);
        v_dst[j1 + 64] = __float2half(vh[j1 + 64]);
    }
}

// 6. GQA-4 SHARED-KV SPLIT-KV FLASHDECODING + FUSED SIGMOID GATE + FUSED Q8_0 QUANTIZATION!!
//    - 1 block of 4 warps handles ALL 4 Q heads sharing 1 KV head kvh -> 4x LESS KV BANDWIDTH!!
//    - Parallelizes across ALL 38 SMs (4 KV heads x n_splits up to 192 blocks!) even at ctx=128!!
//    - Fuses sigmoid(gate[h]) AND Q8_0 quantization directly into g_xqs/g_xd for wo_proj (ZERO extra barrier!)
__device__ __forceinline__ void gqa4_splitkv_part1(
    const float* __restrict__ g_qkvg,
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    float*       __restrict__ g_partial,
    int8_t*      __restrict__ g_xqs,
    float*       __restrict__ g_xd,
    int start_pos, int seq_len, int n_splits, bool is_swa)
{
    int total_blks = 4 * n_splits;
    if (blockIdx.x >= total_blks) return;

    int kvh  = blockIdx.x / n_splits;
    int s    = blockIdx.x % n_splits;
    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..3 -> Q head offset within this KV group!
    int lane = tid & 31;
    int h    = kvh * 4 + warp;

    int chunk   = (seq_len + n_splits - 1) / n_splits;
    int t_start = start_pos + s * chunk;
    int t_end   = min(start_pos + seq_len, t_start + chunk) - 1;

    const float4 qv = *(const float4*)(g_qkvg + h * 128 + lane * 4);
    const float scale = 0.08838834764831845f;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // All 4 warps in this block read the EXACT SAME K[t, kvh] and V[t, kvh] in lockstep -> 4x L1 hit reuse!
    for (int t = t_start; t <= t_end; ++t) {
        int slot = is_swa ? (t & 255) : t;
        const half2* kp = (const half2*)(k_cache + ((size_t)slot * 4 + kvh) * 128 + lane * 4);
        const half2* vp = (const half2*)(v_cache + ((size_t)slot * 4 + kvh) * 128 + lane * 4);

        float2 k01 = __half22float2(__ldg(kp + 0));
        float2 k23 = __half22float2(__ldg(kp + 1));
        float dot = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffff, dot, 0) * scale;

        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float beta  = __expf(score - m_new);
        l = l * alpha + beta;

        float2 v01 = __half22float2(__ldg(vp + 0));
        float2 v23 = __half22float2(__ldg(vp + 1));
        o0 = o0 * alpha + beta * v01.x;
        o1 = o1 * alpha + beta * v01.y;
        o2 = o2 * alpha + beta * v23.x;
        o3 = o3 * alpha + beta * v23.y;
        m = m_new;
    }

    if (n_splits == 1) {
        // Direct fused sigmoid gate + 8-lane Q8_0 quantization -> g_xqs/g_xd (ZERO Part 2, ZERO extra sync!)
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float sig = 1.0f / (1.0f + __expf(-g_qkvg[3072 + h]));
        float fac = inv_l * sig;
        o0 *= fac; o1 *= fac; o2 *= fac; o3 *= fac;

        // 8 adjacent lanes hold 32 elements (1 exact Q8_0 block!): lanes 0..7, 8..15, 16..23, 24..31
        float amax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int packed = pack_4_int8(o0, o1, o2, o3, inv_d);
        ((int*)g_xqs)[h * 32 + lane] = packed;
        if ((lane & 7) == 0) g_xd[h * 4 + (lane >> 3)] = d;
    } else {
        float* dst = g_partial + (h * n_splits + s) * 130;
        if (lane == 0) { dst[0] = m; dst[1] = l; }
        dst[2 + lane * 4 + 0] = o0;
        dst[2 + lane * 4 + 1] = o1;
        dst[2 + lane * 4 + 2] = o2;
        dst[2 + lane * 4 + 3] = o3;
    }
}

// Part 2: 16 blocks (1 block = 128 threads = 4 warps per Q head h) merges n_splits,
// applies sigmoid(gate[h]), AND quantizes 4 Q8_0 blocks directly into g_xqs/g_xd!
__device__ __forceinline__ void gqa4_splitkv_part2_quant(
    const float* __restrict__ g_qkvg,
    const float* __restrict__ g_partial,
    int8_t*      __restrict__ g_xqs,
    float*       __restrict__ g_xd,
    int n_splits)
{
    if (blockIdx.x >= 16) return;
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..127 -> dim d
    int warp = tid >> 5;   // 0..3 -> Q8_0 block within head h!
    int lane = tid & 31;

    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float* p = g_partial + (h * n_splits + s) * 130;
        if (p[1] > 0.0f) m_max = fmaxf(m_max, p[0]);
    }
    float l_sum = 0.0f;
    float out = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float* p = g_partial + (h * n_splits + s) * 130;
        float ls = p[1];
        if (ls > 0.0f) {
            float w = __expf(p[0] - m_max);
            l_sum += w * ls;
            out   += w * p[2 + tid];
        }
    }
    float sig_gate = 1.0f / (1.0f + __expf(-g_qkvg[3072 + h]));
    float val = (out / l_sum) * sig_gate;

    // Direct 32-thread warp Q8_0 quantization with coalesced int32 stores!
    float amax = warp_reduce_max(fabsf(val));
    amax = __shfl_sync(0xffffffff, amax, 0);
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xff;
    int q1 = __shfl_down_sync(0xffffffff, q0, 1);
    int q2 = __shfl_down_sync(0xffffffff, q0, 2);
    int q3 = __shfl_down_sync(0xffffffff, q0, 3);
    if ((lane & 3) == 0) {
        ((int*)g_xqs)[(h * 4 + warp) * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) g_xd[h * 4 + warp] = d;
}

// 7. LM Head (128000 x 2048) + Fused Argmax!
//    1 warp/row, x held 100% in registers (4x int4 + 4x float), ZERO __syncthreads(), ZERO spills!
template <bool WRITE_LOGITS>
__device__ __forceinline__ void lm_head_and_argmax(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ g_logits,
    float*        __restrict__ g_argmax_val,
    int*          __restrict__ g_argmax_idx,
    float* s_red_val, int* s_red_idx)
{
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int global_warp = blockIdx.x * 4 + warp_in_blk;
    int total_warps = gridDim.x * 4;

    const int4* gx = (const int4*)g_xqs;
    int4  x0 = __ldg(gx + lane +  0), x1 = __ldg(gx + lane + 32);
    int4  x2 = __ldg(gx + lane + 64), x3 = __ldg(gx + lane + 96);
    float xd0 = __ldg(g_xd + ((lane +  0) >> 1));
    float xd1 = __ldg(g_xd + ((lane + 32) >> 1));
    float xd2 = __ldg(g_xd + ((lane + 64) >> 1));
    float xd3 = __ldg(g_xd + ((lane + 96) >> 1));

    const int4* wq4 = (const int4*)W_qs;
    float best_v = -1e30f;
    int   best_i = 0;

    for (int row = global_warp; row < 128000; row += total_warps) {
        const int4* wr = wq4 + (size_t)row * 128;
        const half* dr = W_d + (size_t)row * 64;

        float acc = 0.0f;
        acc = fmaf((float)dp16(__ldg(wr + lane +  0), x0), __half2float(__ldg(dr + ((lane +  0) >> 1))) * xd0, acc);
        acc = fmaf((float)dp16(__ldg(wr + lane + 32), x1), __half2float(__ldg(dr + ((lane + 32) >> 1))) * xd1, acc);
        acc = fmaf((float)dp16(__ldg(wr + lane + 64), x2), __half2float(__ldg(dr + ((lane + 64) >> 1))) * xd2, acc);
        acc = fmaf((float)dp16(__ldg(wr + lane + 96), x3), __half2float(__ldg(dr + ((lane + 96) >> 1))) * xd3, acc);

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if constexpr (WRITE_LOGITS) g_logits[row] = acc;
            if (acc > best_v) { best_v = acc; best_i = row; }
        }
    }

    if (lane == 0) {
        s_red_val[warp_in_blk] = best_v;
        s_red_idx[warp_in_blk] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_red_val[0]; int bi = s_red_idx[0];
        for (int w = 1; w < 4; ++w) {
            if (s_red_val[w] > bv) { bv = s_red_val[w]; bi = s_red_idx[w]; }
        }
        g_argmax_val[blockIdx.x] = bv;
        g_argmax_idx[blockIdx.x] = bi;
    }
}

// ============================================================================
// Core single-step forward pass helper (shared by single-step & multi-step kernels!)
// ============================================================================
template <bool WRITE_LOGITS, bool COMPUTE_LM_HEAD>
__device__ __forceinline__ void lfm3_forward_step(
    cg::grid_group&                     grid,
    const LayerWeightsGPU* __restrict__ layers,
    const int8_t*          __restrict__ tok_embd_qs,
    const half*            __restrict__ tok_embd_d,
    const float*           __restrict__ output_norm,
    const float*           __restrict__ inv_freq_full,
    const float*           __restrict__ inv_freq_swa,
    LFM3StateGPU&                       st,
    int                                 token_id,
    int                                 pos,
    float                               eps,
    float*                              s_red,
    int*                                s_red_i)
{
    // Step 0: Single-block Embedding + Layer 0 attn_norm + Q8 quant -> L2
    embed_norm0_quant_blk0(tok_embd_qs, tok_embd_d, layers[0].attn_norm,
                           st.g_res, st.g_xqs, st.g_xd, token_id, eps, s_red);
    grid.sync();

    // Step 1: 24 Tri-Hybrid Layers
    for (int l = 0; l < 24; ++l) {
        const LayerWeightsGPU L = layers[l];

        if (L.type == 0) {
            // === CONV LAYER ===
            // Zero-sync HW16 in_proj (6144x2048 -> 380+ GB/s) + fused shortconv+Q8_0 quant (reuses g_ffn as 6144 scratch!)
            gemv_q8_k2048_hw16(L.conv_in_qs, L.conv_in_d, st.g_xqs, st.g_xd, st.g_ffn, 6144);
            grid.sync();

            float* c_state = st.conv_state + (size_t)L.state_idx * 2048 * 6;
            fused_shortconv_and_quant_2048(st.g_ffn, L.conv_w, c_state, st.g_xqs, st.g_xd);
            grid.sync();

            gemv_q8_k2048_blk(L.conv_out_qs, L.conv_out_d, st.g_xqs, st.g_xd, st.g_act, 2048, s_red);
            grid.sync();
        } else {
            // === ATTN LAYER (FULL or SWA) ===
            bool is_swa = (L.type == 2);
            gemv_q8_k2048_hw16(L.qkvg_qs, L.qkvg_d, st.g_xqs, st.g_xd, st.g_qkvg, 3088);
            grid.sync();

            half* kc = is_swa ? (st.k_cache_swa  + (size_t)L.state_idx * 256 * 4 * 128)
                              : (st.k_cache_full + (size_t)L.state_idx * st.max_seq_len * 4 * 128);
            half* vc = is_swa ? (st.v_cache_swa  + (size_t)L.state_idx * 256 * 4 * 128)
                              : (st.v_cache_full + (size_t)L.state_idx * st.max_seq_len * 4 * 128);
            const float* ifreq = is_swa ? inv_freq_swa : inv_freq_full;
            int kv_slot = is_swa ? (pos & 255) : pos;

            qknorm_rope_kvstore(st.g_qkvg, L.q_norm, L.k_norm, ifreq, kc, vc, pos, kv_slot, eps);
            grid.sync();

            // GQA-4 Shared-KV Split-KV FlashDecoding + Sigmoid Gate + Direct Q8 Quant -> g_xqs/g_xd!
            int start_pos = is_swa ? max(0, pos - 255) : 0;
            int seq_len   = pos - start_pos + 1;
            int max_sp    = min(st.max_splits, (int)gridDim.x / 4);
            int n_splits  = min(max_sp, max(1, (seq_len + 7) / 8));

            gqa4_splitkv_part1(st.g_qkvg, kc, vc, st.g_attn_partial, st.g_xqs, st.g_xd,
                               start_pos, seq_len, n_splits, is_swa);
            grid.sync();
            if (n_splits > 1) {
                gqa4_splitkv_part2_quant(st.g_qkvg, st.g_attn_partial, st.g_xqs, st.g_xd, n_splits);
                grid.sync();
            }

            // wo_proj reads g_xqs/g_xd directly (ZERO extra quantize step!)
            gemv_q8_k2048_blk(L.wo_qs, L.wo_d, st.g_xqs, st.g_xd, st.g_act, 2048, s_red);
            grid.sync();
        }

        // Single-block FUSED post_attn_norm + residual + ffn_norm + Q8 quant -> L2!
        fused_sandwich_res_prenorm_blk0(st.g_act, st.g_res, L.post_attn_norm, L.ffn_norm,
                                        eps, st.g_xqs, st.g_xd, s_red);
        grid.sync();

        // FUSED Gate + Up + SwiGLU [7680 x 2 x 2048]
        fused_gate_up_swiglu(L.ffn_gu_qs, L.ffn_gu_d, st.g_xqs, st.g_xd, st.g_ffn);
        grid.sync();

        // 4-block quantize g_ffn[7680] -> L2 g_xqs/g_xd
        quant_7680_4blks(st.g_ffn, st.g_xqs, st.g_xd);
        grid.sync();

        // FFN Down [2048 x 7680]
        gemv_q8_down_7680(L.ffn_down_qs, L.ffn_down_d, st.g_xqs, st.g_xd, st.g_act, s_red);
        grid.sync();

        // Single-block FUSED post_ffw_norm + residual + NEXT attn_norm (or output_norm) + Q8 quant!
        const float* next_pre_w = (l < 23) ? layers[l + 1].attn_norm : output_norm;
        fused_sandwich_res_prenorm_blk0(st.g_act, st.g_res, L.post_ffw_norm, next_pre_w,
                                        eps, st.g_xqs, st.g_xd, s_red);
        grid.sync();
    }

    // Step 2: Tied LM Head [128000 x 2048] + Fused Argmax!
    if constexpr (COMPUTE_LM_HEAD) {
        int tid = threadIdx.x;
        lm_head_and_argmax<WRITE_LOGITS>(
            tok_embd_qs, tok_embd_d, st.g_xqs, st.g_xd,
            st.g_logits, st.g_argmax_val, st.g_argmax_idx, s_red, s_red_i);
        grid.sync();

        if (blockIdx.x == 0 && tid < 32) {
            float bv = -1e30f; int bi = 0;
            for (int b = tid; b < (int)gridDim.x; b += 32) {
                float v = st.g_argmax_val[b];
                if (v > bv) { bv = v; bi = st.g_argmax_idx[b]; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, bv, off);
                int   oi = __shfl_down_sync(0xffffffff, bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (tid == 0) *st.g_next_token = bi;
        }
    }
}

// ============================================================================
// Kernel Entry Points (__launch_bounds__(128, 6) -> 80 regs -> ZERO spills, 228 blocks on 38 SMs!)
// ============================================================================
template <bool WRITE_LOGITS, bool COMPUTE_LM_HEAD = true>
__global__ void __launch_bounds__(128, 6)
lfm3_decode_megakernel(
    const LayerWeightsGPU* __restrict__ layers,
    const int8_t*          __restrict__ tok_embd_qs,
    const half*            __restrict__ tok_embd_d,
    const float*           __restrict__ output_norm,
    const float*           __restrict__ inv_freq_full,
    const float*           __restrict__ inv_freq_swa,
    LFM3StateGPU                        st,
    int                                 token_id,
    int                                 pos,
    float                               eps)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float s_red[24];
    __shared__ int   s_red_i[4];

    lfm3_forward_step<WRITE_LOGITS, COMPUTE_LM_HEAD>(
        grid, layers, tok_embd_qs, tok_embd_d, output_norm, inv_freq_full, inv_freq_swa,
        st, token_id, pos, eps, s_red, s_red_i);
}

__global__ void __launch_bounds__(128, 6)
lfm3_decode_multistep_megakernel(
    const LayerWeightsGPU* __restrict__ layers,
    const int8_t*          __restrict__ tok_embd_qs,
    const half*            __restrict__ tok_embd_d,
    const float*           __restrict__ output_norm,
    const float*           __restrict__ inv_freq_full,
    const float*           __restrict__ inv_freq_swa,
    LFM3StateGPU                        st,
    int                                 first_token_id,
    int                                 start_pos,
    int                                 n_steps,
    int*                   __restrict__ out_tokens,
    float                               eps)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float s_red[24];
    __shared__ int   s_red_i[4];

    int token_id = first_token_id;
    for (int step = 0; step < n_steps; ++step) {
        lfm3_forward_step<false, true>(
            grid, layers, tok_embd_qs, tok_embd_d, output_norm, inv_freq_full, inv_freq_swa,
            st, token_id, start_pos + step, eps, s_red, s_red_i);
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tokens[step] = *st.g_next_token;
        }
        grid.sync();
        token_id = *st.g_next_token;
    }
}
