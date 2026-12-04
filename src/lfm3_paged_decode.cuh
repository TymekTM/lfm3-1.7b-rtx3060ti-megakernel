#pragma once

#include "paged_kv.cuh"
#include "lfm3_batched.cuh"

// ============================================================================
// Unified Dynamic-Batch Paged Q8_0 KV Decode Megakernel (1..32 streams, up to 256K ctx!)
//
// Features:
//   - Reads/writes 6 FULL attention layers directly in Paged Q8_0 KV Pool (6.375 KB/tok)
//   - Reads/writes 5 SWA-256 layers in per-slot FP16 ring buffers
//   - Arbitrary per-stream slot_id[s] and pos[s] (can mix 128K stream + 64-tok stream!)
//   - Adaptive Split-KV up to 56 splits/KV-head (224 blocks) -> 350+ GB/s even at 128K-256K!
//   - Optional full logits write [active_B, 128000] for server sampling (temp/top-p/top-k)
// ============================================================================

struct PagedDecodeScratchGPU {
    int max_batch  = MAX_SLOTS;
    int max_splits = 56; // 56 * 4 = 224 blocks for B=1 high-context!

    float*  g_res  = nullptr; // [MAX_SLOTS, 2048]
    float*  g_act  = nullptr; // [MAX_SLOTS, 2048]
    float*  g_qkvg = nullptr; // [MAX_SLOTS, 3088]
    float*  g_bcx  = nullptr; // [MAX_SLOTS, 6144]
    float*  g_gu   = nullptr; // [MAX_SLOTS, 15360]
    float*  g_ffn  = nullptr; // [MAX_SLOTS, 7680]
    int8_t* g_xqs  = nullptr; // [MAX_SLOTS, 7680]
    float*  g_xd   = nullptr; // [MAX_SLOTS, 240]

    // Split-KV partials: [max(MAX_SLOTS * 16 * 16, 16 * 56) * 130] floats
    // Wait: 32 * 16 * 8 = 4096 partials; 1 * 16 * 56 = 896 partials -> allocate 4096 * 130 * 4 = 2.13 MB!
    float* g_attn_partial = nullptr;

    float* g_argmax_val = nullptr; // [MAX_SLOTS, 512]
    int*   g_argmax_idx = nullptr; // [MAX_SLOTS, 512]

    // Per-batch runtime metadata (copied H2D once per decode step, tiny < 512 B!)
    int*   g_slot_ids = nullptr; // [MAX_SLOTS] physical slot index in PagedKVPoolGPU
    int*   g_tokens   = nullptr; // [MAX_SLOTS] input token ID -> overwritten with greedy next token
    int*   g_pos      = nullptr; // [MAX_SLOTS] token position -> incremented by 1

    // Optional full logits buffer [MAX_SLOTS, 128000] FP32 (16 MB for 32 slots? No: 32*512KB = 16 MB!)
    float* g_logits = nullptr;

    void alloc(int max_b = MAX_SLOTS) {
        max_batch  = max_b;
        max_splits = 56;
        CUDA_CHECK(cudaMalloc(&g_res,  (size_t)max_b * 2048  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_act,  (size_t)max_b * 2048  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_qkvg, (size_t)max_b * 3088  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_bcx,  (size_t)max_b * 6144  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_gu,   (size_t)max_b * 15360 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_ffn,  (size_t)max_b * 7680  * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_xqs,  (size_t)max_b * 7680  * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&g_xd,   (size_t)max_b * 240   * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&g_attn_partial, (size_t)4096 * 130 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_argmax_val,   (size_t)max_b * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g_argmax_idx,   (size_t)max_b * 512 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g_slot_ids,     (size_t)max_b * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g_tokens,       (size_t)max_b * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g_pos,          (size_t)max_b * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g_logits,       (size_t)max_b * 128000 * sizeof(float)));
    }

    void free_gpu() {
        cudaFree(g_res); cudaFree(g_act); cudaFree(g_qkvg);
        cudaFree(g_bcx); cudaFree(g_gu);  cudaFree(g_ffn);
        cudaFree(g_xqs); cudaFree(g_xd);
        cudaFree(g_attn_partial);
        cudaFree(g_argmax_val); cudaFree(g_argmax_idx);
        cudaFree(g_slot_ids); cudaFree(g_tokens); cudaFree(g_pos);
        cudaFree(g_logits);
    }
};

// ============================================================================
// Paged Q8_0 KV Helpers (Exact per-32-dim Q8_0 for FULL layers, FP16 for SWA-256)
// ============================================================================

// Store QK-Normed + RoPEd K and V into Paged Q8_0 KV Pool (FULL) or SWA FP16 ring buffer
template <int B>
__device__ __forceinline__ void paged_qknorm_rope_kvstore(
    float*         __restrict__ g_qkvg,
    const float*   __restrict__ q_norm_w,
    const float*   __restrict__ k_norm_w,
    const float*   __restrict__ inv_freq,
    PagedKVPoolGPU              kv,
    int                         layer_idx, // 0..5 for FULL, 0..4 for SWA
    bool                        is_swa,
    const int*     __restrict__ g_slot_ids,
    const int*     __restrict__ g_pos,
    int                         active_B,
    float                       eps)
{
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int global_warp = blockIdx.x * 4 + warp_in_blk;
    int total_warps = gridDim.x * 4;
    int total_tasks = active_B * 20;

    for (int task = global_warp; task < total_tasks; task += total_warps) {
        int s = task / 20;
        int w = task % 20;
        int slot = g_slot_ids[s];
        int pos  = g_pos[s];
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

            float kr0 = a0 * c0 - b0 * s0; // dim 0..31   (sub-block 0!)
            float kr1 = a1 * c1 - b1 * s1; // dim 32..63  (sub-block 1!)
            float kr2 = a0 * s0 + b0 * c0; // dim 64..95  (sub-block 2!)
            float kr3 = a1 * s1 + b1 * c1; // dim 96..127 (sub-block 3!)

            float vr0 = vh[j0];
            float vr1 = vh[j1];
            float vr2 = vh[j0 + 64];
            float vr3 = vh[j1 + 64];

            if (is_swa) {
                int ring = pos & 255;
                size_t swa_off = ((((size_t)slot * 5 + layer_idx) * 256 + ring) * 4 + kvh) * 128;
                half* kd = kv.k_cache_swa + swa_off;
                half* vd = kv.v_cache_swa + swa_off;
                kd[j0] = __float2half(kr0); kd[j1] = __float2half(kr1);
                kd[j0 + 64] = __float2half(kr2); kd[j1 + 64] = __float2half(kr3);
                vd[j0] = __float2half(vr0); vd[j1] = __float2half(vr1);
                vd[j0 + 64] = __float2half(vr2); vd[j1 + 64] = __float2half(vr3);
            } else {
                // Paged Q8_0 store! Layout: [page][6 layers][4 kvh][256 tok][128 dims] -> 100% contiguous along tokens!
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
}

// High-Context GQA-4 Shared-KV Split-KV FlashDecoding on Paged Q8_0 KV Pool (FULL) & FP16 Ring (SWA)
//   - Quantizes Q per-32-dim once in registers -> __dp4a Q*K on Paged Q8_0!
//   - Scales cleanly up to 256K context with up to 56 splits/KV-head!
template <int B>
__device__ __forceinline__ void paged_gqa4_part1(
    const float*   __restrict__ g_qkvg,
    PagedKVPoolGPU              kv,
    float*         __restrict__ g_partial,
    int8_t*        __restrict__ g_xqs,
    float*         __restrict__ g_xd,
    const int*     __restrict__ g_slot_ids,
    const int*     __restrict__ g_pos,
    int                         active_B,
    int                         layer_idx,
    bool                        is_swa,
    int                         n_splits)
{
    int total_blks = active_B * 4 * n_splits;
    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..3 -> 4 Q heads sharing 1 KV head!
    int lane = tid & 31;   // 0..31 -> 4 dims per lane (lane*4 .. lane*4+3)
    int sub  = lane >> 3;  // 0..3 -> Q8_0 sub-block (32 dims)!

    for (int blk_id = blockIdx.x; blk_id < total_blks; blk_id += gridDim.x) {
        int s   = blk_id / (4 * n_splits);
        int rem = blk_id % (4 * n_splits);
        int kvh = rem / n_splits;
        int sp  = rem % n_splits;
        int h   = kvh * 4 + warp;

        int slot = g_slot_ids[s];
        int pos  = g_pos[s];
        int start_pos = is_swa ? max(0, pos - 255) : 0;
        int seq_len   = pos - start_pos + 1;

        int chunk   = (seq_len + n_splits - 1) / n_splits;
        int t_start = start_pos + sp * chunk;
        int t_end   = min(start_pos + seq_len, t_start + chunk) - 1;

        const float* qkvg = g_qkvg + (size_t)s * 3088;
        const float4 qv = *(const float4*)(qkvg + h * 128 + lane * 4);
        const float scale = 0.08838834764831845f; // 1 / sqrt(128)

        float m = -1e30f;
        float l = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        if (is_swa) {
            const half* kc = kv.k_cache_swa + ((size_t)slot * 5 + layer_idx) * 256 * 4 * 128;
            const half* vc = kv.v_cache_swa + ((size_t)slot * 5 + layer_idx) * 256 * 4 * 128;
            for (int t = t_start; t <= t_end; ++t) {
                int ring = t & 255;
                const half2* kp = (const half2*)(kc + ((size_t)ring * 4 + kvh) * 128 + lane * 4);
                const half2* vp = (const half2*)(vc + ((size_t)ring * 4 + kvh) * 128 + lane * 4);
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
        } else {
            // === PAGED Q8_0 HIGH-CONTEXT FULL ATTENTION (up to 256K!) ===
            // Quantize Q[h] per-32-dim ONCE in registers (8 adjacent lanes = 32 dims)!
            float q_amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
            q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffff, q_amax, 4));
            q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffff, q_amax, 2));
            q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffff, q_amax, 1));
            float q_d = (q_amax * (1.0f / 127.0f)) * scale; // fold 1/sqrt(128) right into q_d!
            float q_inv_d = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
            int q_i8 = pack_4_int8(qv.x, qv.y, qv.z, qv.w, q_inv_d);

            const int* pt = kv.page_table + (size_t)slot * MAX_PAGES_PER_SEQ;

            // Iterate page-by-page: [page][6 layers][4 kvh][256 tok][128 dims] is 100% CONTIGUOUS along tokens!
            // 4-token unrolled inner loop: 4x fewer __expf/rescaling + 8x higher MLP across GDDR6!
            int t = t_start;
            while (t <= t_end) {
                int pg_num  = t >> KV_PAGE_SHIFT;
                int pg_phys = __ldg(pt + pg_num);
                int t_pg_end = min(t_end, (pg_num + 1) * KV_PAGE_SIZE - 1);

                size_t head_base = ((((size_t)pg_phys * 6 + layer_idx) * 4 + kvh) * KV_PAGE_SIZE);
                const int8_t* kq_pg = kv.k_qs + head_base * 128;
                const int8_t* vq_pg = kv.v_qs + head_base * 128;
                const half*   kd_pg = kv.k_d  + head_base * 4;
                const half*   vd_pg = kv.v_d  + head_base * 4;

                int tt = t;
                // 4-token unrolled fast path
                for (; tt + 3 <= t_pg_end; tt += 4) {
                    int off = tt & KV_PAGE_MASK;
                    // Issue ALL 4 K loads + 4 V loads + 4 K/V scales up front for peak MLP!
                    int k0 = __ldg(((const int*)(kq_pg + (size_t)(off + 0) * 128)) + lane);
                    int k1 = __ldg(((const int*)(kq_pg + (size_t)(off + 1) * 128)) + lane);
                    int k2 = __ldg(((const int*)(kq_pg + (size_t)(off + 2) * 128)) + lane);
                    int k3 = __ldg(((const int*)(kq_pg + (size_t)(off + 3) * 128)) + lane);

                    float kd0 = __half2float(__ldg(kd_pg + (off + 0) * 4 + sub));
                    float kd1 = __half2float(__ldg(kd_pg + (off + 1) * 4 + sub));
                    float kd2 = __half2float(__ldg(kd_pg + (off + 2) * 4 + sub));
                    float kd3 = __half2float(__ldg(kd_pg + (off + 3) * 4 + sub));

                    int v0_i8 = __ldg(((const int*)(vq_pg + (size_t)(off + 0) * 128)) + lane);
                    int v1_i8 = __ldg(((const int*)(vq_pg + (size_t)(off + 1) * 128)) + lane);
                    int v2_i8 = __ldg(((const int*)(vq_pg + (size_t)(off + 2) * 128)) + lane);
                    int v3_i8 = __ldg(((const int*)(vq_pg + (size_t)(off + 3) * 128)) + lane);

                    float vd0 = __half2float(__ldg(vd_pg + (off + 0) * 4 + sub));
                    float vd1 = __half2float(__ldg(vd_pg + (off + 1) * 4 + sub));
                    float vd2 = __half2float(__ldg(vd_pg + (off + 2) * 4 + sub));
                    float vd3 = __half2float(__ldg(vd_pg + (off + 3) * 4 + sub));

                    float s0 = __shfl_sync(0xffffffff, warp_reduce_sum((float)__dp4a(q_i8, k0, 0) * (q_d * kd0)), 0);
                    float s1 = __shfl_sync(0xffffffff, warp_reduce_sum((float)__dp4a(q_i8, k1, 0) * (q_d * kd1)), 0);
                    float s2 = __shfl_sync(0xffffffff, warp_reduce_sum((float)__dp4a(q_i8, k2, 0) * (q_d * kd2)), 0);
                    float s3 = __shfl_sync(0xffffffff, warp_reduce_sum((float)__dp4a(q_i8, k3, 0) * (q_d * kd3)), 0);

                    float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                    float m_new = fmaxf(m, m_blk);
                    float alpha = __expf(m - m_new);
                    float b0 = __expf(s0 - m_new);
                    float b1 = __expf(s1 - m_new);
                    float b2 = __expf(s2 - m_new);
                    float b3 = __expf(s3 - m_new);

                    l = fmaf(l, alpha, b0 + b1 + b2 + b3);
                    m = m_new;

                    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                    auto acc_v = [&](int vi, float bvd) {
                        o0 = fmaf(bvd, (float)(int8_t)(vi & 0xff), o0);
                        o1 = fmaf(bvd, (float)(int8_t)((vi >> 8) & 0xff), o1);
                        o2 = fmaf(bvd, (float)(int8_t)((vi >> 16) & 0xff), o2);
                        o3 = fmaf(bvd, (float)(int8_t)((vi >> 24) & 0xff), o3);
                    };
                    acc_v(v0_i8, b0 * vd0);
                    acc_v(v1_i8, b1 * vd1);
                    acc_v(v2_i8, b2 * vd2);
                    acc_v(v3_i8, b3 * vd3);
                }
                // Tail tokens (< 4)
                for (; tt <= t_pg_end; ++tt) {
                    int off = tt & KV_PAGE_MASK;
                    int k_i8 = __ldg(((const int*)(kq_pg + (size_t)off * 128)) + lane);
                    float kd = __half2float(__ldg(kd_pg + off * 4 + sub));
                    float score = __shfl_sync(0xffffffff, warp_reduce_sum((float)__dp4a(q_i8, k_i8, 0) * (q_d * kd)), 0);

                    float m_new = fmaxf(m, score);
                    float alpha = __expf(m - m_new);
                    float beta  = __expf(score - m_new);
                    l = fmaf(l, alpha, beta);
                    m = m_new;

                    int v_i8 = __ldg(((const int*)(vq_pg + (size_t)off * 128)) + lane);
                    float bvd = beta * __half2float(__ldg(vd_pg + off * 4 + sub));
                    o0 = fmaf(o0, alpha, bvd * (float)(int8_t)(v_i8 & 0xff));
                    o1 = fmaf(o1, alpha, bvd * (float)(int8_t)((v_i8 >> 8) & 0xff));
                    o2 = fmaf(o2, alpha, bvd * (float)(int8_t)((v_i8 >> 16) & 0xff));
                    o3 = fmaf(o3, alpha, bvd * (float)(int8_t)((v_i8 >> 24) & 0xff));
                }
                t = t_pg_end + 1;
            }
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
__device__ __forceinline__ void paged_gqa4_part2_quant(
    const float* __restrict__ g_qkvg,
    const float* __restrict__ g_partial,
    int8_t*      __restrict__ g_xqs,
    float*       __restrict__ g_xd,
    int                       active_B,
    int                       n_splits)
{
    int total = active_B * 16;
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
        int q0 = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xff;
        int q1 = __shfl_down_sync(0xffffffff, q0, 1);
        int q2 = __shfl_down_sync(0xffffffff, q0, 2);
        int q3 = __shfl_down_sync(0xffffffff, q0, 3);
        if ((lane & 3) == 0) {
            ((int*)(g_xqs + s * 7680))[(h * 4 + warp) * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) (g_xd + s * 240)[h * 4 + warp] = d;
    }
}

// Paged ShortConv update (reads/writes conv_state indexed by physical slot_id[s]!)
template <int B>
__device__ __forceinline__ void paged_shortconv_update(
    const float* __restrict__ g_bcx,
    const float* __restrict__ conv_w,
    float*       __restrict__ conv_st,
    const int*   __restrict__ g_slot_ids,
    int                       active_B,
    int                       conv_idx,
    float*       __restrict__ g_act)
{
    int total = active_B * 2048;
    for (int idx = blockIdx.x * 128 + threadIdx.x; idx < total; idx += gridDim.x * 128) {
        int s = idx >> 11;
        int j = idx & 2047;
        int slot = g_slot_ids[s];
        const float* bcx = g_bcx + (size_t)s * 6144 + 3 * j;
        float Bv = bcx[0], Cv = bcx[1], Xv = bcx[2];
        float bx = Bv * Xv;

        float* st = conv_st + (((size_t)slot * 13 + conv_idx) * 2048 + j) * 6;
        const float* cw = conv_w + j * 7;
        float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4], s5 = st[5];
        float conv_out = fmaf(s0, cw[0], fmaf(s1, cw[1], fmaf(s2, cw[2],
                         fmaf(s3, cw[3], fmaf(s4, cw[4], fmaf(s5, cw[5], bx * cw[6]))))));
        st[0] = s1; st[1] = s2; st[2] = s3; st[3] = s4; st[4] = s5; st[5] = bx;
        g_act[(size_t)s * 2048 + j] = Cv * conv_out;
    }
}

// Optional full-logits LM head writer for B <= 32 (used when WRITE_LOGITS == true for sampling!)
template <int B, bool WRITE_LOGITS>
__device__ __forceinline__ void paged_lm_head_and_argmax(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ g_xqs,
    const float*  __restrict__ g_xd,
    float*        __restrict__ g_logits,
    float*        __restrict__ g_argmax_val,
    int*          __restrict__ g_argmax_idx,
    int                        active_B,
    float* s_red_v, int* s_red_i)
{
    if constexpr (!WRITE_LOGITS) {
        lm_head_and_argmax_batched<B>(W_qs, W_d, g_xqs, g_xd, g_argmax_val, g_argmax_idx, s_red_v, s_red_i);
    } else if constexpr (B >= 16 && (B % 8 == 0)) {
        // Tensor Core LM Head + full logits write + argmax
        int tid = threadIdx.x;
        int warp_in_blk = tid >> 5;
        int lane = tid & 31;
        int global_warp = blockIdx.x * 4 + warp_in_blk;
        int total_warps = gridDim.x * 4;
        constexpr int NTILES = B / 8;
        int groupID = lane >> 2, tid_in_group = lane & 3;
        int s_off0 = tid_in_group * 2 + 0, s_off1 = tid_in_group * 2 + 1;

        float bv[NTILES][2]; int bi[NTILES][2];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            bv[nt][0] = -1e30f; bi[nt][0] = 0;
            bv[nt][1] = -1e30f; bi[nt][1] = 0;
        }
        for (int mt = global_warp; mt < 8000; mt += total_warps) {
            int row_base = mt << 4;
            int r_lo = row_base + groupID, r_hi = row_base + groupID + 8;
            const int4* w_lo4 = (const int4*)(W_qs + (size_t)r_lo * 2048);
            const int4* w_hi4 = (const int4*)(W_qs + (size_t)r_hi * 2048);
            const half2* d_lo2 = (const half2*)(W_d + (size_t)r_lo * 64);
            const half2* d_hi2 = (const half2*)(W_d + (size_t)r_hi * 64);
            float acc[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) { acc[nt][0]=acc[nt][1]=acc[nt][2]=acc[nt][3]=0.0f; }
            #pragma unroll 1
            for (int bp = 0; bp < 32; ++bp) {
                int4 vw_lo = __ldg(w_lo4 + bp * 4 + tid_in_group);
                int4 vw_hi = __ldg(w_hi4 + bp * 4 + tid_in_group);
                float2 wd_lo = __half22float2(__ldg(d_lo2 + bp));
                float2 wd_hi = __half22float2(__ldg(d_hi2 + bp));
                int a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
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
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
                        : "=r"(d0),"=r"(d1),"=r"(d2),"=r"(d3) : "r"(a0_0),"r"(a1_0),"r"(a2_0),"r"(a3_0),"r"(b0_0),"r"(b1_0),"r"(0),"r"(0),"r"(0),"r"(0));
                    acc[nt][0] = fmaf((float)d0, wd_lo.x * xd0.x, acc[nt][0]);
                    acc[nt][1] = fmaf((float)d1, wd_lo.x * xd1.x, acc[nt][1]);
                    acc[nt][2] = fmaf((float)d2, wd_hi.x * xd0.x, acc[nt][2]);
                    acc[nt][3] = fmaf((float)d3, wd_hi.x * xd1.x, acc[nt][3]);
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
                        : "=r"(d0),"=r"(d1),"=r"(d2),"=r"(d3) : "r"(a0_1),"r"(a1_1),"r"(a2_1),"r"(a3_1),"r"(b0_1),"r"(b1_1),"r"(0),"r"(0),"r"(0),"r"(0));
                    acc[nt][0] = fmaf((float)d0, wd_lo.y * xd0.y, acc[nt][0]);
                    acc[nt][1] = fmaf((float)d1, wd_lo.y * xd1.y, acc[nt][1]);
                    acc[nt][2] = fmaf((float)d2, wd_hi.y * xd0.y, acc[nt][2]);
                    acc[nt][3] = fmaf((float)d3, wd_hi.y * xd1.y, acc[nt][3]);
                }
            }
            float* sw = s_red_v + warp_in_blk * 128;
            int half_w = lane >> 4, r_off = lane & 15;
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                if (nt * 8 < active_B) {
                    sw[s_off0 * 16 + groupID]     = acc[nt][0];
                    sw[s_off0 * 16 + groupID + 8] = acc[nt][2];
                    sw[s_off1 * 16 + groupID]     = acc[nt][1];
                    sw[s_off1 * 16 + groupID + 8] = acc[nt][3];
                    __syncwarp();
                    #pragma unroll
                    for (int kk = 0; kk < 8; kk += 2) {
                        int s = nt * 8 + kk + half_w;
                        if (s < active_B) g_logits[(size_t)s * 128000 + row_base + r_off] = sw[(kk + half_w) * 16 + r_off];
                    }
                    __syncwarp();
                }
                if (acc[nt][0] > bv[nt][0]) { bv[nt][0] = acc[nt][0]; bi[nt][0] = r_lo; }
                if (acc[nt][2] > bv[nt][0]) { bv[nt][0] = acc[nt][2]; bi[nt][0] = r_hi; }
                if (acc[nt][1] > bv[nt][1]) { bv[nt][1] = acc[nt][1]; bi[nt][1] = r_lo; }
                if (acc[nt][3] > bv[nt][1]) { bv[nt][1] = acc[nt][3]; bi[nt][1] = r_hi; }
            }
        }
        // REQUIRED barrier: inside the loop each warp uses s_red_v[warp*128 .. +127] as logits-transpose
        // scratch, while the argmax writes below go to s_red_v[warp*B + s] -> for warps 1..3 that lands
        // INSIDE warp 0's scratch region. Without this barrier a lagging warp 0 clobbers the other warps'
        // argmax candidates (wrong greedy token) and they clobber its pending logits (spurious logits),
        // i.e. cross-stream garbage tokens whenever B >= 9 with full logits (CPU sampling / grammar).
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float v = bv[nt][k]; int idx = bi[nt][k];
                for (int off = 16; off >= 4; off >>= 1) {
                    float ov = __shfl_down_sync(0xffffffff, v, off); int oi = __shfl_down_sync(0xffffffff, idx, off);
                    if (ov > v) { v = ov; idx = oi; }
                }
                if (groupID == 0) { int s = nt * 8 + tid_in_group * 2 + k; s_red_v[warp_in_blk * B + s] = v; s_red_i[warp_in_blk * B + s] = idx; }
            }
        }
        __syncthreads();
        if (tid < active_B) {
            int s = tid; float best_v = s_red_v[s]; int best_i = s_red_i[s];
            for (int w = 1; w < 4; ++w) { if (s_red_v[w * B + s] > best_v) { best_v = s_red_v[w * B + s]; best_i = s_red_i[w * B + s]; } }
            g_argmax_val[s * 512 + blockIdx.x] = best_v; g_argmax_idx[s * 512 + blockIdx.x] = best_i;
        }
        __syncthreads();
    } else {
        int tid = threadIdx.x, warp_in_blk = tid >> 5, lane = tid & 31;
        int global_warp = blockIdx.x * 4 + warp_in_blk, total_warps = gridDim.x * 4;
        const int4* wq4 = (const int4*)W_qs;
        float best_v[B]; int best_i[B];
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
                int4 wv = __ldg(wr + k); float wd = __half2float(__ldg(dr + (k >> 1)));
                #pragma unroll
                for (int s = 0; s < B; ++s) {
                    int4 xv = __ldg(((const int4*)(g_xqs + s * 7680)) + k);
                    float xd = __ldg(g_xd + s * 240 + (k >> 1));
                    acc[s] = fmaf((float)dp16(wv, xv), wd * xd, acc[s]);
                }
            }
            #pragma unroll
            for (int s = 0; s < B; ++s) {
                float v = warp_reduce_sum(acc[s]);
                if (lane == 0) {
                    if (s < active_B) g_logits[(size_t)s * 128000 + row] = v;
                    if (v > best_v[s]) { best_v[s] = v; best_i[s] = row; }
                }
            }
        }
        for (int s = 0; s < B; ++s) {
            if (lane == 0) { s_red_v[warp_in_blk * B + s] = best_v[s]; s_red_i[warp_in_blk * B + s] = best_i[s]; }
        }
        __syncthreads();
        if (tid < active_B) {
            int s = tid; float bv = s_red_v[s]; int bi = s_red_i[s];
            for (int w = 1; w < 4; ++w) { if (s_red_v[w * B + s] > bv) { bv = s_red_v[w * B + s]; bi = s_red_i[w * B + s]; } }
            g_argmax_val[s * 512 + blockIdx.x] = bv; g_argmax_idx[s * 512 + blockIdx.x] = bi;
        }
        __syncthreads();
    }
}

// ============================================================================
// UNIFIED PAGED Q8_0 MULTI-STREAM DECODE MEGAKERNEL (B = 1, 2, 4, 8, 16, 32)
// Handles arbitrary per-stream context up to 256K tokens!
// ============================================================================
template <int B, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128, 6)
lfm3_paged_decode_megakernel(
    const LayerWeightsGPU* __restrict__ layers,
    const int8_t*          __restrict__ tok_embd_qs,
    const half*            __restrict__ tok_embd_d,
    const float*           __restrict__ output_norm,
    const float*           __restrict__ inv_freq_full,
    const float*           __restrict__ inv_freq_swa,
    PagedKVPoolGPU                      kv,
    PagedDecodeScratchGPU               st,
    int                                 active_B,
    int                                 n_steps,
    int*                   __restrict__ out_tokens,
    float                               eps)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float s_buf[512];
    __shared__ int   s_idx[128];

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    for (int step = 0; step < n_steps; ++step) {
        // 0. Embedding + Layer 0 norm + quant
        embed_norm0_quant_batched<B>(tok_embd_qs, tok_embd_d, layers[0].attn_norm,
                                     st.g_res, st.g_xqs, st.g_xd, st.g_tokens, eps, s_buf);
        grid.sync();

        for (int l = 0; l < 24; ++l) {
            const LayerWeightsGPU L = layers[l];

            if (L.type == 0) {
                // CONV layer
                if constexpr (B == 1) {
                    gemv_q8_k2048_hw16(L.conv_in_qs, L.conv_in_d, st.g_xqs, st.g_xd, st.g_ffn, 6144);
                    grid.sync();
                    int slot0 = st.g_slot_ids[0];
                    float* c_state = kv.conv_state + ((size_t)slot0 * 13 + L.state_idx) * 2048 * 6;
                    fused_shortconv_and_quant_2048(st.g_ffn, L.conv_w, c_state, st.g_xqs, st.g_xd);
                    grid.sync();
                    gemv_q8_k2048_blk(L.conv_out_qs, L.conv_out_d, st.g_xqs, st.g_xd, st.g_act, 2048, s_buf);
                    grid.sync();
                } else {
                    gemm_q8_batched<B, 2048, true>(L.conv_in_qs, L.conv_in_d, st.g_xqs, st.g_xd, st.g_bcx, 6144, 6144, s_buf);
                    grid.sync();
                    paged_shortconv_update<B>(st.g_bcx, L.conv_w, kv.conv_state, st.g_slot_ids, active_B, L.state_idx, st.g_act);
                    grid.sync();
                    quant_2048_batched<B>(st.g_act, st.g_xqs, st.g_xd);
                    grid.sync();
                    gemm_q8_batched<B, 2048, true>(L.conv_out_qs, L.conv_out_d, st.g_xqs, st.g_xd, st.g_act, 2048, 2048, s_buf);
                    grid.sync();
                }
            } else {
                // ATTN layer (FULL Paged Q8_0 or SWA-256 FP16)
                bool is_swa = (L.type == 2);
                if constexpr (B == 1) {
                    gemv_q8_k2048_hw16(L.qkvg_qs, L.qkvg_d, st.g_xqs, st.g_xd, st.g_qkvg, 3088);
                } else {
                    gemm_q8_batched<B, 2048, true>(L.qkvg_qs, L.qkvg_d, st.g_xqs, st.g_xd, st.g_qkvg, 3088, 3088, s_buf);
                }
                grid.sync();

                const float* ifreq = is_swa ? inv_freq_swa : inv_freq_full;
                paged_qknorm_rope_kvstore<B>(st.g_qkvg, L.q_norm, L.k_norm, ifreq,
                                             kv, L.state_idx, is_swa, st.g_slot_ids, st.g_pos, active_B, eps);
                grid.sync();

                // Compute adaptive Split-KV count maximizing SM saturation across ALL B=1..32!
                int max_pos = 0;
                for (int s = 0; s < active_B; ++s) max_pos = max(max_pos, st.g_pos[s]);
                int max_seq = is_swa ? min(max_pos + 1, 256) : (max_pos + 1);
                // g_attn_partial holds 4096 head-splits -> max 256 / active_B splits per head (8 @ B=32, 16 @ B=16, 56 @ B=1)!
                int max_sp_cap = max(1, min(56, 256 / active_B));
                int n_splits = 1;
                if (is_swa) {
                    int target_sp = max(1, ((int)gridDim.x + 4 * active_B - 1) / (4 * active_B));
                    n_splits = min(max_sp_cap, min(target_sp, max(1, (max_seq + 63) / 64)));
                } else if (active_B <= 8) {
                    int max_sp = max(1, min(max_sp_cap, (int)gridDim.x / (4 * active_B)));
                    n_splits = min(max_sp, max(1, (max_seq + 15) / 16));
                } else {
                    // For B=9..32: allow up to max_sp_cap (8 at B=32, 16 at B=16) so ALL SMs stay 100% busy
                    // AND long thinking streams (e.g. 10K tok) split across 4-8 blocks instead of stalling 37 SMs!
                    int min_waves_sp = max(1, (2 * (int)gridDim.x + 4 * active_B - 1) / (4 * active_B));
                    int by_len_sp    = max(1, (max_seq + 511) / 512);
                    int want_sp      = max(min(min_waves_sp, by_len_sp), max_seq / 1024);
                    n_splits = min(max_sp_cap, max(1, want_sp));
                }

                paged_gqa4_part1<B>(st.g_qkvg, kv, st.g_attn_partial, st.g_xqs, st.g_xd,
                                    st.g_slot_ids, st.g_pos, active_B, L.state_idx, is_swa, n_splits);
                grid.sync();
                if (n_splits > 1) {
                    paged_gqa4_part2_quant<B>(st.g_qkvg, st.g_attn_partial, st.g_xqs, st.g_xd, active_B, n_splits);
                    grid.sync();
                }

                if constexpr (B == 1) {
                    gemv_q8_k2048_blk(L.wo_qs, L.wo_d, st.g_xqs, st.g_xd, st.g_act, 2048, s_buf);
                } else {
                    gemm_q8_batched<B, 2048, true>(L.wo_qs, L.wo_d, st.g_xqs, st.g_xd, st.g_act, 2048, 2048, s_buf);
                }
                grid.sync();
            }

            // Sandwich norm + residual + ffn_norm + quant
            fused_sandwich_res_prenorm_batched<B>(st.g_act, st.g_res, L.post_attn_norm, L.ffn_norm,
                                                  eps, st.g_xqs, st.g_xd, s_buf);
            grid.sync();

            // FFN Gate + Up + SwiGLU + Down
            if constexpr (B == 1) {
                fused_gate_up_swiglu(L.ffn_gu_qs, L.ffn_gu_d, st.g_xqs, st.g_xd, st.g_ffn);
                grid.sync();
                quant_7680_4blks(st.g_ffn, st.g_xqs, st.g_xd);
                grid.sync();
                gemv_q8_down_7680(L.ffn_down_qs, L.ffn_down_d, st.g_xqs, st.g_xd, st.g_act, s_buf);
                grid.sync();
            } else {
                gemm_q8_batched<B, 2048, false>(L.ffn_gu_qs, L.ffn_gu_d, st.g_xqs, st.g_xd, st.g_gu, 15360, 15360, s_buf);
                grid.sync();
                swiglu_and_quant_7680_batched<B>(st.g_gu, st.g_xqs, st.g_xd);
                grid.sync();
                gemm_q8_batched<B, 7680, true>(L.ffn_down_qs, L.ffn_down_d, st.g_xqs, st.g_xd, st.g_act, 2048, 2048, s_buf);
                grid.sync();
            }

            const float* next_pre_w = (l < 23) ? layers[l + 1].attn_norm : output_norm;
            fused_sandwich_res_prenorm_batched<B>(st.g_act, st.g_res, L.post_ffw_norm, next_pre_w,
                                                  eps, st.g_xqs, st.g_xd, s_buf);
            grid.sync();
        }

        // LM Head + Argmax (optional full logits write!)
        if constexpr (B == 1) {
            lm_head_and_argmax<WRITE_LOGITS>(tok_embd_qs, tok_embd_d, st.g_xqs, st.g_xd,
                                             st.g_logits, st.g_argmax_val, st.g_argmax_idx, s_buf, s_idx);
        } else {
            paged_lm_head_and_argmax<B, WRITE_LOGITS>(tok_embd_qs, tok_embd_d, st.g_xqs, st.g_xd,
                                                      st.g_logits, st.g_argmax_val, st.g_argmax_idx,
                                                      active_B, s_buf, s_idx);
        }
        grid.sync();

        int global_warp = blockIdx.x * 4 + warp_in_blk;
        if (global_warp < active_B) {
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
                if (out_tokens) out_tokens[step * active_B + s] = bi;
            }
        }
        grid.sync();
    }
}
