#include "gguf_loader.hpp"
#include "lfm3_kernels.cuh"
#include <cstdio>

enum ProfSlot {
    P_EMBED = 0, P_CONV_IN, P_QUANT_2048, P_CONV_OUT,
    P_QKVG, P_QKNORM_ROPE, P_ATTN_FULL, P_ATTN_SWA, P_WO,
    P_SANDWICH, P_GATE_UP, P_QUANT_7680, P_FFN_DOWN, P_LM_HEAD, P_COUNT
};

__global__ void __launch_bounds__(128, 6)
lfm3_profile_v2(
    const LayerWeightsGPU* __restrict__ layers,
    const int8_t* __restrict__ tok_embd_qs, const half* __restrict__ tok_embd_d,
    const float* __restrict__ output_norm, const float* __restrict__ inv_freq_full,
    const float* __restrict__ inv_freq_swa, LFM3StateGPU st,
    int token_id, int pos, float eps, unsigned long long* __restrict__ prof_cycles)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float s_red[24];
    __shared__ int   s_red_i[4];

    int tid = threadIdx.x;
    bool is_rec = (blockIdx.x == 0 && tid == 0);
    unsigned long long t0 = 0;
    auto tic = [&]() { if (is_rec) t0 = clock64(); };
    auto toc = [&](int slot) { if (is_rec) prof_cycles[slot] += (clock64() - t0); };

    tic();
    embed_norm0_quant_blk0(tok_embd_qs, tok_embd_d, layers[0].attn_norm, st.g_res, st.g_xqs, st.g_xd, token_id, eps, s_red);
    grid.sync();
    toc(P_EMBED);

    for (int l = 0; l < 24; ++l) {
        const LayerWeightsGPU L = layers[l];
        if (L.type == 0) {
            tic();
            float* c_state = st.conv_state + (size_t)L.state_idx * 2048 * 6;
            fused_inproj_shortconv(L.conv_in_qs, L.conv_in_d, L.conv_w, c_state, st.g_xqs, st.g_xd, st.g_act, s_red);
            grid.sync();
            toc(P_CONV_IN);

            tic();
            quant_2048_blk0(st.g_act, st.g_xqs, st.g_xd);
            grid.sync();
            toc(P_QUANT_2048);

            tic();
            gemv_q8_k2048_blk(L.conv_out_qs, L.conv_out_d, st.g_xqs, st.g_xd, st.g_act, 2048, s_red);
            grid.sync();
            toc(P_CONV_OUT);
        } else {
            bool is_swa = (L.type == 2);
            tic();
            gemv_q8_k2048_blk(L.qkvg_qs, L.qkvg_d, st.g_xqs, st.g_xd, st.g_qkvg, 3088, s_red);
            grid.sync();
            toc(P_QKVG);

            tic();
            half* kc = is_swa ? (st.k_cache_swa  + (size_t)L.state_idx * 256 * 4 * 128)
                              : (st.k_cache_full + (size_t)L.state_idx * st.max_seq_len * 4 * 128);
            half* vc = is_swa ? (st.v_cache_swa  + (size_t)L.state_idx * 256 * 4 * 128)
                              : (st.v_cache_full + (size_t)L.state_idx * st.max_seq_len * 4 * 128);
            const float* ifreq = is_swa ? inv_freq_swa : inv_freq_full;
            qknorm_rope_kvstore(st.g_qkvg, L.q_norm, L.k_norm, ifreq, kc, vc, pos, is_swa ? (pos & 255) : pos, eps);
            grid.sync();
            toc(P_QKNORM_ROPE);

            tic();
            int start_pos = is_swa ? max(0, pos - 255) : 0;
            int seq_len = pos - start_pos + 1;
            int n_splits = min(min(st.max_splits, (int)gridDim.x / 4), max(1, (seq_len + 7) / 8));
            gqa4_splitkv_part1(st.g_qkvg, kc, vc, st.g_attn_partial, st.g_xqs, st.g_xd, start_pos, seq_len, n_splits, is_swa);
            grid.sync();
            if (n_splits > 1) {
                gqa4_splitkv_part2_quant(st.g_qkvg, st.g_attn_partial, st.g_xqs, st.g_xd, n_splits);
                grid.sync();
            }
            toc(is_swa ? P_ATTN_SWA : P_ATTN_FULL);

            tic();
            gemv_q8_k2048_blk(L.wo_qs, L.wo_d, st.g_xqs, st.g_xd, st.g_act, 2048, s_red);
            grid.sync();
            toc(P_WO);
        }

        tic();
        fused_sandwich_res_prenorm_blk0(st.g_act, st.g_res, L.post_attn_norm, L.ffn_norm, eps, st.g_xqs, st.g_xd, s_red);
        grid.sync();
        toc(P_SANDWICH);

        tic();
        fused_gate_up_swiglu(L.ffn_gu_qs, L.ffn_gu_d, st.g_xqs, st.g_xd, st.g_ffn);
        grid.sync();
        toc(P_GATE_UP);

        tic();
        quant_7680_4blks(st.g_ffn, st.g_xqs, st.g_xd);
        grid.sync();
        toc(P_QUANT_7680);

        tic();
        gemv_q8_down_7680(L.ffn_down_qs, L.ffn_down_d, st.g_xqs, st.g_xd, st.g_act, s_red);
        grid.sync();
        toc(P_FFN_DOWN);

        tic();
        const float* next_pre_w = (l < 23) ? layers[l + 1].attn_norm : output_norm;
        fused_sandwich_res_prenorm_blk0(st.g_act, st.g_res, L.post_ffw_norm, next_pre_w, eps, st.g_xqs, st.g_xd, s_red);
        grid.sync();
        toc(P_SANDWICH);
    }

    tic();
    lm_head_and_argmax<false>(tok_embd_qs, tok_embd_d, st.g_xqs, st.g_xd,
                              st.g_logits, st.g_argmax_val, st.g_argmax_idx, s_red, s_red_i);
    grid.sync();
    if (blockIdx.x == 0 && tid < 32) {
        float bv = -1e30f; int bi = 0;
        for (int b = tid; b < (int)gridDim.x; b += 32) {
            float v = st.g_argmax_val[b];
            if (v > bv) { bv = v; bi = st.g_argmax_idx[b]; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int   oi = __shfl_down_sync(0xffffffff, bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (tid == 0) *st.g_next_token = bi;
    }
    toc(P_LM_HEAD);
}

int main() {
    ModelWeightsGPU model;
    gguf::load_lfm3_gguf("E:\\Lmstudio\\lmstudio-community\\LFM3-1.7B-GGUF\\LFM3-1.7B-Q8_0.gguf", model, false);
    LFM3StateGPU st; st.alloc(4096);
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int max_bpsm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_bpsm, lfm3_profile_v2, 128, 0));
    int grid = prop.multiProcessorCount * max_bpsm;

    unsigned long long* d_prof; CUDA_CHECK(cudaMalloc(&d_prof, P_COUNT * sizeof(unsigned long long)));
    float eps = model.cfg.rms_eps; int tok = 597, pos = 128;
    void* args[] = { &model.d_layers, &model.tok_embd_qs, &model.tok_embd_d, &model.output_norm,
                     &model.inv_freq_full, &model.inv_freq_swa, &st, &tok, &pos, &eps, &d_prof };
    for (int i = 0; i < 10; ++i)
        CUDA_CHECK(cudaLaunchCooperativeKernel((void*)lfm3_profile_v2, dim3(grid), dim3(128), args, 0, 0));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemset(d_prof, 0, P_COUNT * sizeof(unsigned long long)));
    cudaEvent_t ev0, ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    int reps = 30;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < reps; ++i)
        CUDA_CHECK(cudaLaunchCooperativeKernel((void*)lfm3_profile_v2, dim3(grid), dim3(128), args, 0, 0));
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float total_ms = 0; CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
    double per_tok_ms = total_ms / reps;

    unsigned long long h_prof[P_COUNT]; CUDA_CHECK(cudaMemcpy(h_prof, d_prof, sizeof(h_prof), cudaMemcpyDeviceToHost));
    unsigned long long sum_cyc = 0; for (int i = 0; i < P_COUNT; ++i) sum_cyc += h_prof[i];

    const char* names[P_COUNT] = {
        "embed+norm0", "13x conv_in+shortconv", "13x quant_2048", "13x conv_out_proj",
        "11x qkvg_proj", "11x qknorm+rope+kv", "6x full_attn+gate", "5x swa_attn+gate", "11x wo_proj",
        "48x sandwich_blk0", "24x gate+up+swiglu", "24x quant_7680", "24x ffn_down", "1x lm_head+argmax"
    };
    double bytes_mb[P_COUNT] = {
        0.002, 13*13.37, 0.0, 13*4.46, 11*6.72, 0.0, 0.0, 0.0, 11*4.46, 0.0, 24*33.42, 0.0, 24*16.71, 278.53
    };
    printf("V2 Total (ctx=128, grid=%d): %.3f ms (%.1f tok/s)\n", grid, per_tok_ms, 1000.0 / per_tok_ms);
    printf("%-22s | %7s | %5s | %8s | %8s\n", "Stage", "Time ms", "%Tot", "Size MB", "Eff GB/s");
    printf("-----------------------+---------+-------+----------+---------\n");
    for (int i = 0; i < P_COUNT; ++i) {
        double frac = (double)h_prof[i] / (double)sum_cyc;
        double stage_ms = per_tok_ms * frac;
        double gbs = (bytes_mb[i] > 0.1) ? (bytes_mb[i] / stage_ms) : 0.0;
        printf("%-22s | %7.3f | %4.1f%% | %8.2f | %8.1f\n", names[i], stage_ms, frac * 100.0, bytes_mb[i], gbs);
    }
    return 0;
}
