#pragma once

#include "lfm3_kernels.cuh"

// Batched Multi-Stream GPU State for B concurrent independent sequences (B up to 32!)
struct LFM3BatchedStateGPU {
    int max_batch   = 32;
    int max_seq_len = 1024;
    int max_splits  = 16;

    // [B, 13, 2048, 6] float32
    float* conv_state = nullptr;
    // [B, 6, max_seq_len, 4, 128] fp16
    half* k_cache_full = nullptr;
    half* v_cache_full = nullptr;
    // [B, 5, 256, 4, 128] fp16
    half* k_cache_swa = nullptr;
    half* v_cache_swa = nullptr;

    // Per-stream activations (contiguous per stream s)
    float*  g_res  = nullptr; // [B, 2048]
    float*  g_act  = nullptr; // [B, 2048]
    float*  g_qkvg = nullptr; // [B, 3088]
    float*  g_bcx  = nullptr; // [B, 6144]
    float*  g_gu   = nullptr; // [B, 15360]
    int8_t* g_xqs  = nullptr; // [B, 7680]
    float*  g_xd   = nullptr; // [B, 240]

    // Split-KV partials: [B, 16, max_splits, 130]
    float* g_attn_partial = nullptr;

    // Argmax reduction: [B, max_blocks]
    float* g_argmax_val = nullptr;
    int*   g_argmax_idx = nullptr;

    int*   g_tokens = nullptr; // [B] current / next token IDs
    int*   g_pos    = nullptr; // [B] current position per stream

    void alloc(int B_max = 32, int max_ctx = 1024) {
        max_batch   = B_max;
        max_seq_len = max_ctx;
        max_splits  = 16;

        CUDA_CHECK(cudaMalloc(&conv_state,   (size_t)B_max * 13 * 2048 * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&k_cache_full, (size_t)B_max * 6 * max_ctx * 4 * 128 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&v_cache_full, (size_t)B_max * 6 * max_ctx * 4 * 128 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&k_cache_swa,  (size_t)B_max * 5 * 256 * 4 * 128 * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&v_cache_swa,  (size_t)B_max * 5 * 256 * 4 * 128 * sizeof(half)));

        CUDA_CHECK(cudaMalloc(&g_res,  (size_t)B_max * 2048  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_act,  (size_t)B_max * 2048  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_qkvg, (size_t)B_max * 3088  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_bcx,  (size_t)B_max * 6144  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_gu,   (size_t)B_max * 15360 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_xqs,  (size_t)B_max * 7680  * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&g_xd,   (size_t)B_max * 240   * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&g_attn_partial, (size_t)B_max * 16 * max_splits * 130 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_argmax_val,   (size_t)B_max * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_argmax_idx,   (size_t)B_max * 512 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g_tokens, (size_t)B_max * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g_pos,    (size_t)B_max * sizeof(int)));
        reset();
    }

    void reset() {
        CUDA_CHECK(cudaMemset(conv_state, 0, (size_t)max_batch * 13 * 2048 * 6 * sizeof(float)));
    }

    void free_gpu() {
        cudaFree(conv_state);
        cudaFree(k_cache_full); cudaFree(v_cache_full);
        cudaFree(k_cache_swa);  cudaFree(v_cache_swa);
        cudaFree(g_res); cudaFree(g_act); cudaFree(g_qkvg);
        cudaFree(g_bcx); cudaFree(g_gu);
        cudaFree(g_xqs); cudaFree(g_xd);
        cudaFree(g_attn_partial);
        cudaFree(g_argmax_val); cudaFree(g_argmax_idx);
        cudaFree(g_tokens); cudaFree(g_pos);
    }
};

// ============================================================================
// Batched Per-Stream Parallel Ops (B blocks run concurrently!)
// ============================================================================

template <int B>
__device__ __forceinline__ void embed_norm0_quant_batched(
    const int8_t* __restrict__ tok_embd_qs,
    const half*   __restrict__ tok_embd_d,
    const float*  __restrict__ norm0_w,
    float*        __restrict__ g_res,
    int8_t*       __restrict__ g_xqs,
    float*        __restrict__ g_xd,
    const int*    __restrict__ g_tokens,
    float eps, float* s_red)
{
    if (blockIdx.x >= B) return;
    int s = blockIdx.x;
    int token_id = g_tokens[s];
    int tid = threadIdx.x;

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

    float4* dst = (float4*)(g_res + s * 2048 + tid * 16);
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

    quantize_16_to_gmem(e, tid, g_xqs + s * 7680, g_xd + s * 240);
}

template <int B>
__device__ __forceinline__ void fused_sandwich_res_prenorm_batched(
    const float* __restrict__ g_act,
    float*       __restrict__ g_res,
    const float* __restrict__ post_w,
    const float* __restrict__ pre_w,
    float eps,
    int8_t* g_xqs, float* g_xd, float* s_red)
{
    if (blockIdx.x >= B) return;
    int s = blockIdx.x;
    int tid = threadIdx.x;

    const float4* p_act  = (const float4*)(g_act + s * 2048 + tid * 16);
    float4*       p_res  = (float4*)(g_res + s * 2048 + tid * 16);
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

    quantize_16_to_gmem(xn, tid, g_xqs + s * 7680, g_xd + s * 240);
}

template <int B>
__device__ __forceinline__ void quant_2048_batched(
    const float* __restrict__ g_vec, int8_t* g_xqs, float* g_xd)
{
    if (blockIdx.x >= B) return;
    int s = blockIdx.x;
    int tid = threadIdx.x;
    const float4* src = (const float4*)(g_vec + s * 2048 + tid * 16);
    float v[16];
    float4 a0 = src[0], a1 = src[1], a2 = src[2], a3 = src[3];
    v[0]=a0.x; v[1]=a0.y; v[2]=a0.z; v[3]=a0.w;
    v[4]=a1.x; v[5]=a1.y; v[6]=a1.z; v[7]=a1.w;
    v[8]=a2.x; v[9]=a2.y; v[10]=a2.z; v[11]=a2.w;
    v[12]=a3.x; v[13]=a3.y; v[14]=a3.z; v[15]=a3.w;
    quantize_16_to_gmem(v, tid, g_xqs + s * 7680, g_xd + s * 240);
}

// ============================================================================
// PATH 1 (B = 2, 4): Weight-Reusing __dp4a Batched GEMV (1 warp/row, ZERO spills!)
// ============================================================================
template <int B, int K>
__device__ __forceinline__ void gemv_q8_batched_dp4a(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ Y,
    int M, int M_stride)
{
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int global_warp = blockIdx.x * 4 + warp_in_blk;
    int total_warps = gridDim.x * 4;

    constexpr int K_VEC = K / 16;
    constexpr int K_BLK = K / 32;
    const int4* wq4 = (const int4*)W_qs;

    for (int row = global_warp; row < M; row += total_warps) {
        const int4* wr = wq4 + (size_t)row * K_VEC;
        const half* dr = W_d + (size_t)row * K_BLK;

        float acc[B];
        #pragma unroll
        for (int s = 0; s < B; ++s) acc[s] = 0.0f;

        for (int k = lane; k < K_VEC; k += 32) {
            int4  wv = __ldg(wr + k);
            float wd = __half2float(__ldg(dr + (k >> 1)));
            #pragma unroll
            for (int s = 0; s < B; ++s) {
                int4  xv = __ldg(((const int4*)(g_xqs + s * 7680)) + k);
                float xd = __ldg(g_xd + s * 240 + (k >> 1));
                acc[s] = fmaf((float)dp16(wv, xv), wd * xd, acc[s]);
            }
        }
        #pragma unroll
        for (int s = 0; s < B; ++s) {
            float v = warp_reduce_sum(acc[s]);
            if (lane == 0) Y[(size_t)s * M_stride + row] = v;
        }
    }
}

// 4-shuffle 4x4 transpose across 4 consecutive lanes (t = lane & 3):
// Converts 100%-coalesced 64-byte LDG.E.128 loads (2 Q8_0 blocks = 64 bytes)
// directly into mma.sync.m16n8k32 fragments (o0=blk0_lo, o1=blk0_hi, o2=blk1_lo, o3=blk1_hi)!
__device__ __forceinline__ void transpose_4x4_int4(
    int4 v, int t, int& o0, int& o1, int& o2, int& o3)
{
    int p1 = t & 1;
    int s0 = __shfl_xor_sync(0xffffffff, p1 ? v.x : v.y, 1);
    int s1 = __shfl_xor_sync(0xffffffff, p1 ? v.z : v.w, 1);
    int u0 = p1 ? s0  : v.x;
    int u1 = p1 ? v.y : s0;
    int u2 = p1 ? s1  : v.z;
    int u3 = p1 ? v.w : s1;

    int p2 = (t >> 1) & 1;
    int q0 = __shfl_xor_sync(0xffffffff, p2 ? u0 : u2, 2);
    int q1 = __shfl_xor_sync(0xffffffff, p2 ? u1 : u3, 2);
    o0 = p2 ? q0 : u0;
    o1 = p2 ? q1 : u1;
    o2 = p2 ? u2 : q0;
    o3 = p2 ? u3 : q1;
}

// ============================================================================
// PATH 2 (B = 8, 16, 32): AMPERE INT8 TENSOR CORE mma.sync.aligned.m16n8k32!!
//   - 100%-coalesced 128-bit LDG.E.128 (64 bytes = 2 Q8_0 blocks per load!) + 4-shuffle transpose!
//   - half2 / float2 dual-scale loads!
//   - 130+ TOPS INT8 Tensor Core throughput (4x higher than __dp4a!)
//   - __noinline__ prevents register live-range inflation across the 24-layer megakernel!
// ============================================================================
template <int B, int K, bool BLOCK_SPLIT_K>
__device__ __noinline__ void gemm_q8_tc_m16n8k32(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ Y,
    int M, int M_stride,
    float* s_tc_red)
{
    static_assert(B % 8 == 0 && B <= 32, "Tensor Core path requires B = 8, 16, or 32");
    constexpr int NTILES  = B / 8;
    constexpr int K_BLK   = K / 32;
    constexpr int K_PAIRS = K_BLK / 2; // 32 for K=2048, 120 for K=7680

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    int groupID      = lane >> 2; // 0..7
    int tid_in_group = lane & 3;  // 0..3
    int s_off0       = tid_in_group * 2 + 0;
    int s_off1       = tid_in_group * 2 + 1;

    int tile_start = BLOCK_SPLIT_K ? blockIdx.x : (blockIdx.x * 4 + warp_in_blk);
    int tile_step  = BLOCK_SPLIT_K ? gridDim.x  : (gridDim.x * 4);
    int bp_start   = BLOCK_SPLIT_K ? warp_in_blk : 0;
    int bp_step    = BLOCK_SPLIT_K ? 4 : 1;

    int n_mtiles = M >> 4;

    for (int mt = tile_start; mt < n_mtiles; mt += tile_step) {
        int row_base = mt << 4;
        int r_lo = row_base + groupID;
        int r_hi = row_base + groupID + 8;

        const int4*  w_lo4 = (const int4*)(W_qs + (size_t)r_lo * K);
        const int4*  w_hi4 = (const int4*)(W_qs + (size_t)r_hi * K);
        const half2* d_lo2 = (const half2*)(W_d  + (size_t)r_lo * K_BLK);
        const half2* d_hi2 = (const half2*)(W_d  + (size_t)r_hi * K_BLK);

        float acc[NTILES][4];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        #pragma unroll 1
        for (int bp = bp_start; bp < K_PAIRS; bp += bp_step) {
            // 100%-coalesced 64-byte (2 full 32B sectors) LDG.E.128 loads for 2 Q8_0 blocks!
            int4 vw_lo = __ldg(w_lo4 + bp * 4 + tid_in_group);
            int4 vw_hi = __ldg(w_hi4 + bp * 4 + tid_in_group);
            float2 wd_lo = __half22float2(__ldg(d_lo2 + bp));
            float2 wd_hi = __half22float2(__ldg(d_hi2 + bp));

            int a0_0, a2_0, a0_1, a2_1;
            int a1_0, a3_0, a1_1, a3_1;
            transpose_4x4_int4(vw_lo, tid_in_group, a0_0, a2_0, a0_1, a2_1);
            transpose_4x4_int4(vw_hi, tid_in_group, a1_0, a3_0, a1_1, a3_1);

            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int s_base = nt * 8;
                const int4* xs4 = (const int4*)(g_xqs + (size_t)(s_base + groupID) * 7680);
                int4 vx = __ldg(xs4 + bp * 4 + tid_in_group);
                int b0_0, b1_0, b0_1, b1_1;
                transpose_4x4_int4(vx, tid_in_group, b0_0, b1_0, b0_1, b1_1);

                float2 xd0 = __ldg(((const float2*)(g_xd + (size_t)(s_base + s_off0) * 240)) + bp);
                float2 xd1 = __ldg(((const float2*)(g_xd + (size_t)(s_base + s_off1) * 240)) + bp);

                int d0, d1, d2, d3;
                // Block 0 (blk = 2*bp)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0),
                      "r"(b0_0), "r"(b1_0), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                acc[nt][0] = fmaf((float)d0, wd_lo.x * xd0.x, acc[nt][0]);
                acc[nt][1] = fmaf((float)d1, wd_lo.x * xd1.x, acc[nt][1]);
                acc[nt][2] = fmaf((float)d2, wd_hi.x * xd0.x, acc[nt][2]);
                acc[nt][3] = fmaf((float)d3, wd_hi.x * xd1.x, acc[nt][3]);

                // Block 1 (blk = 2*bp + 1)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1),
                      "r"(b0_1), "r"(b1_1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                acc[nt][0] = fmaf((float)d0, wd_lo.y * xd0.y, acc[nt][0]);
                acc[nt][1] = fmaf((float)d1, wd_lo.y * xd1.y, acc[nt][1]);
                acc[nt][2] = fmaf((float)d2, wd_hi.y * xd0.y, acc[nt][2]);
                acc[nt][3] = fmaf((float)d3, wd_hi.y * xd1.y, acc[nt][3]);
            }
        }

        if constexpr (!BLOCK_SPLIT_K) {
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int s0 = nt * 8 + s_off0;
                int s1 = nt * 8 + s_off1;
                Y[(size_t)s0 * M_stride + r_lo] = acc[nt][0];
                Y[(size_t)s1 * M_stride + r_lo] = acc[nt][1];
                Y[(size_t)s0 * M_stride + r_hi] = acc[nt][2];
                Y[(size_t)s1 * M_stride + r_hi] = acc[nt][3];
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                float* wdst = s_tc_red + warp_in_blk * 128;
                wdst[groupID * 8 + s_off0]       = acc[nt][0];
                wdst[groupID * 8 + s_off1]       = acc[nt][1];
                wdst[(groupID + 8) * 8 + s_off0] = acc[nt][2];
                wdst[(groupID + 8) * 8 + s_off1] = acc[nt][3];
                __syncthreads();
                int r_loc = tid >> 3;
                int s_loc = tid & 7;
                float sum = s_tc_red[0 * 128 + tid] + s_tc_red[1 * 128 + tid]
                          + s_tc_red[2 * 128 + tid] + s_tc_red[3 * 128 + tid];
                Y[(size_t)(nt * 8 + s_loc) * M_stride + (row_base + r_loc)] = sum;
                __syncthreads();
            }
        }
    }
}

// Unified GEMM dispatcher:
//   - B = 2, 4, 8: inlined weight-reusing __dp4a (memory-BW bound -> peak speed, zero transpose overhead!)
//   - B = 16, 32:  coalesced LDG.E.128 Ampere INT8 Tensor Core mma.sync.m16n8k32 (130+ TOPS compute!)
template <int B, int K, bool USE_SPLIT_K_TC>
__device__ __forceinline__ void gemm_q8_batched(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ Y,
    int M, int M_stride,
    float* s_tc_red)
{
    if constexpr (B >= 16 && (B % 8 == 0)) {
        gemm_q8_tc_m16n8k32<B, K, USE_SPLIT_K_TC>(W_qs, W_d, g_xqs, g_xd, Y, M, M_stride, s_tc_red);
    } else {
        gemv_q8_batched_dp4a<B, K>(W_qs, W_d, g_xqs, g_xd, Y, M, M_stride);
    }
}

// ============================================================================
// Batched ShortConv, SwiGLU+Quant, QKNorm+RoPE+KV, GQA4 Split-KV
// ============================================================================

template <int B>
__device__ __forceinline__ void shortconv_update_batched(
    const float* __restrict__ g_bcx,
    const float* __restrict__ conv_w,
    float*       __restrict__ conv_st,
    int conv_idx,
    float*       __restrict__ g_act)
{
    int total = B * 2048;
    for (int idx = blockIdx.x * 128 + threadIdx.x; idx < total; idx += gridDim.x * 128) {
        int s = idx >> 11;
        int j = idx & 2047;
        const float* bcx = g_bcx + (size_t)s * 6144 + 3 * j;
        float Bv = bcx[0], Cv = bcx[1], Xv = bcx[2];
        float bx = Bv * Xv;

        float* st = conv_st + (((size_t)s * 13 + conv_idx) * 2048 + j) * 6;
        const float* cw = conv_w + j * 7;
        float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4], s5 = st[5];
        float conv_out = fmaf(s0, cw[0], fmaf(s1, cw[1], fmaf(s2, cw[2],
                         fmaf(s3, cw[3], fmaf(s4, cw[4], fmaf(s5, cw[5], bx * cw[6]))))));
        st[0] = s1; st[1] = s2; st[2] = s3; st[3] = s4; st[4] = s5; st[5] = bx;
        g_act[(size_t)s * 2048 + j] = Cv * conv_out;
    }
}

template <int B>
__device__ __forceinline__ void swiglu_and_quant_7680_batched(
    const float* __restrict__ g_gu,
    int8_t*      __restrict__ g_xqs,
    float*       __restrict__ g_xd)
{
    int total_tasks = B * 480;
    for (int idx = blockIdx.x * 128 + threadIdx.x; idx < total_tasks; idx += gridDim.x * 128) {
        int s  = idx / 480;
        int hb = idx % 480;
        const float* src = g_gu + (size_t)s * 15360 + hb * 32;
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float g = src[2 * i + 0];
            float u = src[2 * i + 1];
            v[i] = (g / (1.0f + __expf(-g))) * u;
        }
        quantize_16_to_gmem(v, hb, g_xqs + s * 7680, g_xd + s * 240);
    }
}

template <int B>
__device__ __forceinline__ void qknorm_rope_kvstore_batched(
    float*       __restrict__ g_qkvg,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    half*        __restrict__ k_cache_base,
    half*        __restrict__ v_cache_base,
    int layer_idx, int max_len_or_256, int n_layers_kv, bool is_swa,
    const int*   __restrict__ g_pos,
    float eps)
{
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int global_warp = blockIdx.x * 4 + warp_in_blk;
    int total_warps = gridDim.x * 4;
    int total_tasks = B * 20;

    for (int task = global_warp; task < total_tasks; task += total_warps) {
        int s = task / 20;
        int w = task % 20;
        int pos = g_pos[s];
        int kv_slot = is_swa ? (pos & 255) : pos;
        float* qkvg = g_qkvg + (size_t)s * 3088;

        if (w < 16) {
            float* qh = qkvg + w * 128;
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
        } else {
            int kvh = w - 16;
            const float* kh = qkvg + 2048 + kvh * 128;
            const float* vh = qkvg + 2560 + kvh * 128;
            size_t kv_off = ((((size_t)s * n_layers_kv + layer_idx) * max_len_or_256 + kv_slot) * 4 + kvh) * 128;
            half* k_dst = k_cache_base + kv_off;
            half* v_dst = v_cache_base + kv_off;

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
}

template <int B>
__device__ __forceinline__ void gqa4_batched_part1(
    const float* __restrict__ g_qkvg,
    const half*  __restrict__ k_cache_base,
    const half*  __restrict__ v_cache_base,
    float*       __restrict__ g_partial,
    int8_t*      __restrict__ g_xqs,
    float*       __restrict__ g_xd,
    const int*   __restrict__ g_pos,
    int layer_idx, int max_len_or_256, int n_layers_kv, bool is_swa, int n_splits)
{
    int total_blks = B * 4 * n_splits;
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    for (int blk_id = blockIdx.x; blk_id < total_blks; blk_id += gridDim.x) {
        int s   = blk_id / (4 * n_splits);
        int rem = blk_id % (4 * n_splits);
        int kvh = rem / n_splits;
        int sp  = rem % n_splits;
        int h   = kvh * 4 + warp;

        int pos = g_pos[s];
        int start_pos = is_swa ? max(0, pos - 255) : 0;
        int seq_len   = pos - start_pos + 1;

        int chunk   = (seq_len + n_splits - 1) / n_splits;
        int t_start = start_pos + sp * chunk;
        int t_end   = min(start_pos + seq_len, t_start + chunk) - 1;

        const float* qkvg = g_qkvg + (size_t)s * 3088;
        const float4 qv = *(const float4*)(qkvg + h * 128 + lane * 4);
        const float scale = 0.08838834764831845f;

        const half* kc = k_cache_base + ((size_t)s * n_layers_kv + layer_idx) * max_len_or_256 * 4 * 128;
        const half* vc = v_cache_base + ((size_t)s * n_layers_kv + layer_idx) * max_len_or_256 * 4 * 128;

        float m = -1e30f;
        float l = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (int t = t_start; t <= t_end; ++t) {
            int slot = is_swa ? (t & 255) : t;
            const half2* kp = (const half2*)(kc + ((size_t)slot * 4 + kvh) * 128 + lane * 4);
            const half2* vp = (const half2*)(vc + ((size_t)slot * 4 + kvh) * 128 + lane * 4);

            float2 k01 = __half22float2(__ldg(kp + 0));
            float2 k23 = __half22float2(__ldg(kp + 1));
            float dot = warp_reduce_sum(qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y);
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
            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float sig = 1.0f / (1.0f + __expf(-qkvg[3072 + h]));
            float fac = inv_l * sig;
            o0 *= fac; o1 *= fac; o2 *= fac; o3 *= fac;

            float amax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            float d = amax * (1.0f / 127.0f);
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int packed = pack_4_int8(o0, o1, o2, o3, inv_d);
            ((int*)(g_xqs + s * 7680))[h * 32 + lane] = packed;
            if ((lane & 7) == 0) (g_xd + s * 240)[h * 4 + (lane >> 3)] = d;
        } else {
            float* dst = g_partial + (((size_t)s * 16 + h) * n_splits + sp) * 130;
            if (lane == 0) { dst[0] = m; dst[1] = l; }
            dst[2 + lane * 4 + 0] = o0;
            dst[2 + lane * 4 + 1] = o1;
            dst[2 + lane * 4 + 2] = o2;
            dst[2 + lane * 4 + 3] = o3;
        }
    }
}

template <int B>
__device__ __forceinline__ void gqa4_batched_part2_quant(
    const float* __restrict__ g_qkvg,
    const float* __restrict__ g_partial,
    int8_t*      __restrict__ g_xqs,
    float*       __restrict__ g_xd,
    int n_splits)
{
    int total = B * 16;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
        int s = idx >> 4;
        int h = idx & 15;
        const float* base = g_partial + ((size_t)s * 16 + h) * n_splits * 130;

        float m_max = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) {
            if (base[sp * 130 + 1] > 0.0f) m_max = fmaxf(m_max, base[sp * 130 + 0]);
        }
        float l_sum = 0.0f, out = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            float ls = base[sp * 130 + 1];
            if (ls > 0.0f) {
                float w = __expf(base[sp * 130 + 0] - m_max);
                l_sum += w * ls;
                out   += w * base[sp * 130 + 2 + tid];
            }
        }
        float sig = 1.0f / (1.0f + __expf(-g_qkvg[(size_t)s * 3088 + 3072 + h]));
        float val = (out / l_sum) * sig;

        float amax = warp_reduce_max(fabsf(val));
        amax = __shfl_sync(0xffffffff, amax, 0);
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * inv_d)));
        (g_xqs + s * 7680)[h * 128 + tid] = (int8_t)q;
        if (lane == 0) (g_xd + s * 240)[h * 4 + warp] = d;
    }
}

// ============================================================================
// Batched LM Head + Fused Argmax:
//   - For B < 8 (B=2, 4): __dp4a warp loop
//   - For B = 8, 16, 32: AMPERE INT8 TENSOR CORE m16n8k32 + IN-REGISTER ARGMAX!
// ============================================================================
template <int B>
__device__ __noinline__ void lm_head_tc_batched(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ g_argmax_val,
    int*          __restrict__ g_argmax_idx,
    float* s_red_v, int* s_red_i)
{
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int global_warp = blockIdx.x * 4 + warp_in_blk;
    int total_warps = gridDim.x * 4;

    if constexpr (B >= 16 && (B % 8 == 0)) {
        // === COALESCED LDG.E.128 AMPERE INT8 TENSOR CORE LM HEAD + FUSED ARGMAX ===
        constexpr int NTILES = B / 8;
        int groupID      = lane >> 2;
        int tid_in_group = lane & 3;
        int s_off0       = tid_in_group * 2 + 0;
        int s_off1       = tid_in_group * 2 + 1;

        float bv[NTILES][2];
        int   bi[NTILES][2];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            bv[nt][0] = -1e30f; bi[nt][0] = 0;
            bv[nt][1] = -1e30f; bi[nt][1] = 0;
        }

        for (int mt = global_warp; mt < 8000; mt += total_warps) {
            int row_base = mt << 4;
            int r_lo = row_base + groupID;
            int r_hi = row_base + groupID + 8;

            const int4*  w_lo4 = (const int4*)(W_qs + (size_t)r_lo * 2048);
            const int4*  w_hi4 = (const int4*)(W_qs + (size_t)r_hi * 2048);
            const half2* d_lo2 = (const half2*)(W_d  + (size_t)r_lo * 64);
            const half2* d_hi2 = (const half2*)(W_d  + (size_t)r_hi * 64);

            float acc[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
                acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
            }

            #pragma unroll 1
            for (int bp = 0; bp < 32; ++bp) {
                int4 vw_lo = __ldg(w_lo4 + bp * 4 + tid_in_group);
                int4 vw_hi = __ldg(w_hi4 + bp * 4 + tid_in_group);
                float2 wd_lo = __half22float2(__ldg(d_lo2 + bp));
                float2 wd_hi = __half22float2(__ldg(d_hi2 + bp));

                int a0_0, a2_0, a0_1, a2_1;
                int a1_0, a3_0, a1_1, a3_1;
                transpose_4x4_int4(vw_lo, tid_in_group, a0_0, a2_0, a0_1, a2_1);
                transpose_4x4_int4(vw_hi, tid_in_group, a1_0, a3_0, a1_1, a3_1);

                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int s_base = nt * 8;
                    const int4* xs4 = (const int4*)(g_xqs + (size_t)(s_base + groupID) * 7680);
                    int4 vx = __ldg(xs4 + bp * 4 + tid_in_group);
                    int b0_0, b1_0, b0_1, b1_1;
                    transpose_4x4_int4(vx, tid_in_group, b0_0, b1_0, b0_1, b1_1);

                    float2 xd0 = __ldg(((const float2*)(g_xd + (size_t)(s_base + s_off0) * 240)) + bp);
                    float2 xd1 = __ldg(((const float2*)(g_xd + (size_t)(s_base + s_off1) * 240)) + bp);

                    int d0, d1, d2, d3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0),
                          "r"(b0_0), "r"(b1_0), "r"(0), "r"(0), "r"(0), "r"(0)
                    );
                    acc[nt][0] = fmaf((float)d0, wd_lo.x * xd0.x, acc[nt][0]);
                    acc[nt][1] = fmaf((float)d1, wd_lo.x * xd1.x, acc[nt][1]);
                    acc[nt][2] = fmaf((float)d2, wd_hi.x * xd0.x, acc[nt][2]);
                    acc[nt][3] = fmaf((float)d3, wd_hi.x * xd1.x, acc[nt][3]);

                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1),
                          "r"(b0_1), "r"(b1_1), "r"(0), "r"(0), "r"(0), "r"(0)
                    );
                    acc[nt][0] = fmaf((float)d0, wd_lo.y * xd0.y, acc[nt][0]);
                    acc[nt][1] = fmaf((float)d1, wd_lo.y * xd1.y, acc[nt][1]);
                    acc[nt][2] = fmaf((float)d2, wd_hi.y * xd0.y, acc[nt][2]);
                    acc[nt][3] = fmaf((float)d3, wd_hi.y * xd1.y, acc[nt][3]);
                }
            }

            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                if (acc[nt][0] > bv[nt][0]) { bv[nt][0] = acc[nt][0]; bi[nt][0] = r_lo; }
                if (acc[nt][2] > bv[nt][0]) { bv[nt][0] = acc[nt][2]; bi[nt][0] = r_hi; }
                if (acc[nt][1] > bv[nt][1]) { bv[nt][1] = acc[nt][1]; bi[nt][1] = r_lo; }
                if (acc[nt][3] > bv[nt][1]) { bv[nt][1] = acc[nt][3]; bi[nt][1] = r_hi; }
            }
        }

        // Reduce across groupID (0..7) within each warp -> lane 0..3 hold warp best for all 8 streams of each NTILE!
        // Note: threads with same tid_in_group are separated by stride 4, 8, 16 in lane!
        // s_red_v has >= 512 floats, s_red_i has >= 128 ints -> store [4 warps][B] cleanly!
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float v = bv[nt][k];
                int   idx = bi[nt][k];
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_down_sync(0xffffffff, v, off);
                    int   oi = __shfl_down_sync(0xffffffff, idx, off);
                    if (ov > v) { v = ov; idx = oi; }
                }
                if (groupID == 0) {
                    int s = nt * 8 + tid_in_group * 2 + k;
                    s_red_v[warp_in_blk * B + s] = v;
                    s_red_i[warp_in_blk * B + s] = idx;
                }
            }
        }
        __syncthreads();

        // First B threads reduce across 4 warps in 1 shot!
        if (tid < B) {
            int s = tid;
            float best_v = s_red_v[0 * B + s];
            int   best_i = s_red_i[0 * B + s];
            for (int w = 1; w < 4; ++w) {
                float v = s_red_v[w * B + s];
                if (v > best_v) { best_v = v; best_i = s_red_i[w * B + s]; }
            }
            g_argmax_val[s * 512 + blockIdx.x] = best_v;
            g_argmax_idx[s * 512 + blockIdx.x] = best_i;
        }
        __syncthreads();
    }
}

template <int B>
__device__ __forceinline__ void lm_head_and_argmax_batched(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ g_argmax_val,
    int*          __restrict__ g_argmax_idx,
    float* s_red_v, int* s_red_i)
{
    if constexpr (B >= 16 && (B % 8 == 0)) {
        lm_head_tc_batched<B>(W_qs, W_d, g_xqs, g_xd, g_argmax_val, g_argmax_idx, s_red_v, s_red_i);
    } else {
        int tid = threadIdx.x;
        int warp_in_blk = tid >> 5;
        int lane = tid & 31;
        int global_warp = blockIdx.x * 4 + warp_in_blk;
        int total_warps = gridDim.x * 4;

        const int4* wq4 = (const int4*)W_qs;
        float best_v[B];
        int   best_i[B];
        #pragma unroll
        for (int s = 0; s < B; ++s) { best_v[s] = -1e30f; best_i[s] = 0; }

        for (int row = global_warp; row < 128000; row += total_warps) {
            const int4* wr = wq4 + (size_t)row * 128;
            const half* dr = W_d + (size_t)row * 64;

            float acc[B];
            #pragma unroll
            for (int s = 0; s < B; ++s) acc[s] = 0.0f;

            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int k = lane + step * 32;
                int4  wv = __ldg(wr + k);
                float wd = __half2float(__ldg(dr + (k >> 1)));
                #pragma unroll
                for (int s = 0; s < B; ++s) {
                    int4  xv = __ldg(((const int4*)(g_xqs + s * 7680)) + k);
                    float xd = __ldg(g_xd + s * 240 + (k >> 1));
                    acc[s] = fmaf((float)dp16(wv, xv), wd * xd, acc[s]);
                }
            }
            #pragma unroll
            for (int s = 0; s < B; ++s) {
                float v = warp_reduce_sum(acc[s]);
                if (lane == 0 && v > best_v[s]) { best_v[s] = v; best_i[s] = row; }
            }
        }
        for (int s = 0; s < B; ++s) {
            if (lane == 0) {
                s_red_v[warp_in_blk * B + s] = best_v[s];
                s_red_i[warp_in_blk * B + s] = best_i[s];
            }
        }
        __syncthreads();
        if (tid < B) {
            int s = tid;
            float bv = s_red_v[0 * B + s]; int bi = s_red_i[0 * B + s];
            for (int w = 1; w < 4; ++w) {
                if (s_red_v[w * B + s] > bv) { bv = s_red_v[w * B + s]; bi = s_red_i[w * B + s]; }
            }
            g_argmax_val[s * 512 + blockIdx.x] = bv;
            g_argmax_idx[s * 512 + blockIdx.x] = bi;
        }
        __syncthreads();
    }
}

// ============================================================================
// BATCHED MULTI-STREAM PERSISTENT COOPERATIVE MEGAKERNEL (B = 2, 4, 8, 16, 32)
// ============================================================================
template <int B>
__global__ void __launch_bounds__(128, 6)
lfm3_decode_batched_multistep_megakernel(
    const LayerWeightsGPU* __restrict__ layers,
    const int8_t*          __restrict__ tok_embd_qs,
    const half*            __restrict__ tok_embd_d,
    const float*           __restrict__ output_norm,
    const float*           __restrict__ inv_freq_full,
    const float*           __restrict__ inv_freq_swa,
    LFM3BatchedStateGPU                 st,
    int                                 n_steps,
    int*                   __restrict__ out_tokens,
    float                               eps)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float s_buf[512]; // 2 KB: used for TC 4-warp Split-K reduction [4*128], norm red [4], and argmax [4*32]
    __shared__ int   s_idx[128]; // 512 B: argmax indices [4*32]

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    for (int step = 0; step < n_steps; ++step) {
        embed_norm0_quant_batched<B>(tok_embd_qs, tok_embd_d, layers[0].attn_norm,
                                     st.g_res, st.g_xqs, st.g_xd, st.g_tokens, eps, s_buf);
        grid.sync();

        for (int l = 0; l < 24; ++l) {
            const LayerWeightsGPU L = layers[l];

            if (L.type == 0) {
                // CONV: in_proj (6144x2048 -> 384 M-tiles -> Split-K=true keeps all 38 SMs full!)
                gemm_q8_batched<B, 2048, true>(L.conv_in_qs, L.conv_in_d, st.g_xqs, st.g_xd, st.g_bcx, 6144, 6144, s_buf);
                grid.sync();

                shortconv_update_batched<B>(st.g_bcx, L.conv_w, st.conv_state, L.state_idx, st.g_act);
                grid.sync();

                quant_2048_batched<B>(st.g_act, st.g_xqs, st.g_xd);
                grid.sync();

                gemm_q8_batched<B, 2048, true>(L.conv_out_qs, L.conv_out_d, st.g_xqs, st.g_xd, st.g_act, 2048, 2048, s_buf);
                grid.sync();
            } else {
                // ATTN: QKVG (3088x2048 -> 193 M-tiles -> Split-K=true)
                bool is_swa = (L.type == 2);
                gemm_q8_batched<B, 2048, true>(L.qkvg_qs, L.qkvg_d, st.g_xqs, st.g_xd, st.g_qkvg, 3088, 3088, s_buf);
                grid.sync();

                half* kc = is_swa ? st.k_cache_swa : st.k_cache_full;
                half* vc = is_swa ? st.v_cache_swa : st.v_cache_full;
                int max_len = is_swa ? 256 : st.max_seq_len;
                int n_kv_l  = is_swa ? 5 : 6;
                const float* ifreq = is_swa ? inv_freq_swa : inv_freq_full;

                qknorm_rope_kvstore_batched<B>(st.g_qkvg, L.q_norm, L.k_norm, ifreq,
                                               kc, vc, L.state_idx, max_len, n_kv_l, is_swa, st.g_pos, eps);
                grid.sync();

                int max_sp = max(1, min(st.max_splits, (int)gridDim.x / (4 * B)));
                int pos0 = st.g_pos[0];
                int seq0 = is_swa ? min(pos0 + 1, 256) : (pos0 + 1);
                int n_splits = min(max_sp, max(1, (seq0 + 15) / 16));

                gqa4_batched_part1<B>(st.g_qkvg, kc, vc, st.g_attn_partial, st.g_xqs, st.g_xd,
                                      st.g_pos, L.state_idx, max_len, n_kv_l, is_swa, n_splits);
                grid.sync();
                if (n_splits > 1) {
                    gqa4_batched_part2_quant<B>(st.g_qkvg, st.g_attn_partial, st.g_xqs, st.g_xd, n_splits);
                    grid.sync();
                }

                gemm_q8_batched<B, 2048, true>(L.wo_qs, L.wo_d, st.g_xqs, st.g_xd, st.g_act, 2048, 2048, s_buf);
                grid.sync();
            }

            fused_sandwich_res_prenorm_batched<B>(st.g_act, st.g_res, L.post_attn_norm, L.ffn_norm,
                                                  eps, st.g_xqs, st.g_xd, s_buf);
            grid.sync();

            // Gate+Up (15360x2048 -> 960 M-tiles -> 1 warp/tile, ZERO __syncthreads()!)
            gemm_q8_batched<B, 2048, false>(L.ffn_gu_qs, L.ffn_gu_d, st.g_xqs, st.g_xd, st.g_gu, 15360, 15360, s_buf);
            grid.sync();

            swiglu_and_quant_7680_batched<B>(st.g_gu, st.g_xqs, st.g_xd);
            grid.sync();

            // FFN Down (2048x7680 -> 128 M-tiles -> 4-warp Split-K across 240 K-blocks!)
            gemm_q8_batched<B, 7680, true>(L.ffn_down_qs, L.ffn_down_d, st.g_xqs, st.g_xd, st.g_act, 2048, 2048, s_buf);
            grid.sync();

            const float* next_pre_w = (l < 23) ? layers[l + 1].attn_norm : output_norm;
            fused_sandwich_res_prenorm_batched<B>(st.g_act, st.g_res, L.post_ffw_norm, next_pre_w,
                                                  eps, st.g_xqs, st.g_xd, s_buf);
            grid.sync();
        }

        lm_head_and_argmax_batched<B>(tok_embd_qs, tok_embd_d, st.g_xqs, st.g_xd,
                                      st.g_argmax_val, st.g_argmax_idx, s_buf, s_idx);
        grid.sync();

        int global_warp = blockIdx.x * 4 + warp_in_blk;
        if (global_warp < B) {
            int s = global_warp;
            float bv = -1e30f; int bi = 0;
            for (int b = lane; b < (int)gridDim.x; b += 32) {
                float v = st.g_argmax_val[s * 512 + b];
                if (v > bv) { bv = v; bi = st.g_argmax_idx[s * 512 + b]; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, bv, off);
                int   oi = __shfl_down_sync(0xffffffff, bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                st.g_tokens[s] = bi;
                st.g_pos[s] += 1;
                if (out_tokens) out_tokens[step * B + s] = bi;
            }
        }
        grid.sync();
    }
}
