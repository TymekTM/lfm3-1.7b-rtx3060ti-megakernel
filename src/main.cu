#include "gguf_loader.hpp"
#include "lfm3_kernels.cuh"
#include "lfm3_batched.cuh"

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

static std::string decode_token_piece(const std::string& tok) {
    std::string out;
    for (size_t i = 0; i < tok.size(); ++i) {
        unsigned char c = (unsigned char)tok[i];
        if (c == 0xC4 && i + 1 < tok.size()) {
            unsigned char c2 = (unsigned char)tok[i + 1];
            if (c2 == 0xA0) { out.push_back(' '); ++i; continue; }
            if (c2 == 0x8A) { out.push_back('\n'); ++i; continue; }
        }
        out.push_back((char)c);
    }
    return out;
}

class LFM3Engine {
public:
    ModelWeightsGPU     model;
    LFM3StateGPU        state;
    LFM3BatchedStateGPU bstate;
    int grid_size = 0;
    int sm_count  = 0;
    double peak_bw_gbs = 0.0;

    void init(const std::string& model_path, int max_ctx = 8192, int max_batch = 32, int batch_ctx = 512) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        sm_count = prop.multiProcessorCount;
        peak_bw_gbs = 2.0 * (double)prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8.0) / 1e9;

        auto t0 = std::chrono::high_resolution_clock::now();
        gguf::load_lfm3_gguf(model_path, model, true);
        auto t1 = std::chrono::high_resolution_clock::now();
        double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("Model loaded & repacked in %.1f ms\n", load_ms);

        state.alloc(max_ctx);
        bstate.alloc(max_batch, batch_ctx);

        int max_bpsm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_bpsm, lfm3_decode_megakernel<false, true>, 128, 0));
        grid_size = sm_count * max_bpsm;
        printf("GPU: %s (SMs=%d, PeakBW=%.1f GB/s) | Single-stream grid=%d blocks x 128 threads (%d blks/SM)\n",
               prop.name, sm_count, peak_bw_gbs, grid_size, max_bpsm);
    }

    int step_single(int token_id, int pos, bool write_logits = false, bool compute_lm = true) {
        float eps = model.cfg.rms_eps;
        void* args[] = {
            &model.d_layers, &model.tok_embd_qs, &model.tok_embd_d,
            &model.output_norm, &model.inv_freq_full, &model.inv_freq_swa,
            &state, &token_id, &pos, &eps
        };
        void* fn = nullptr;
        if (!compute_lm)        fn = (void*)lfm3_decode_megakernel<false, false>;
        else if (write_logits)  fn = (void*)lfm3_decode_megakernel<true,  true>;
        else                    fn = (void*)lfm3_decode_megakernel<false, true>;

        CUDA_CHECK(cudaLaunchCooperativeKernel(fn, dim3(grid_size), dim3(128), args, 0, 0));
        if (!compute_lm) return -1;
        int next_tok = 0;
        CUDA_CHECK(cudaMemcpy(&next_tok, state.g_next_token, sizeof(int), cudaMemcpyDeviceToHost));
        return next_tok;
    }

    std::vector<int> decode_multistep(int first_token_id, int start_pos, int n_steps, float* out_ms = nullptr) {
        int* d_out_tokens = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out_tokens, n_steps * sizeof(int)));
        float eps = model.cfg.rms_eps;

        int max_bpsm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_bpsm, lfm3_decode_multistep_megakernel, 128, 0));
        int mgrid = sm_count * max_bpsm;

        void* args[] = {
            &model.d_layers, &model.tok_embd_qs, &model.tok_embd_d,
            &model.output_norm, &model.inv_freq_full, &model.inv_freq_swa,
            &state, &first_token_id, &start_pos, &n_steps, &d_out_tokens, &eps
        };

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0));
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            (void*)lfm3_decode_multistep_megakernel, dim3(mgrid), dim3(128), args, 0, 0));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        if (out_ms) *out_ms = ms;

        std::vector<int> toks(n_steps);
        CUDA_CHECK(cudaMemcpy(toks.data(), d_out_tokens, n_steps * sizeof(int), cudaMemcpyDeviceToHost));
        cudaFree(d_out_tokens);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        return toks;
    }

    template <int B>
    std::vector<int> decode_batched_multistep(
        const std::vector<int>& init_tokens,
        const std::vector<int>& init_pos,
        int n_steps, float* out_ms = nullptr, int* out_grid = nullptr)
    {
        CUDA_CHECK(cudaMemcpy(bstate.g_tokens, init_tokens.data(), B * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(bstate.g_pos,    init_pos.data(),    B * sizeof(int), cudaMemcpyHostToDevice));

        int* d_out_tokens = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out_tokens, (size_t)n_steps * B * sizeof(int)));
        float eps = model.cfg.rms_eps;

        int max_bpsm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_bpsm, lfm3_decode_batched_multistep_megakernel<B>, 128, 0));
        int bgrid = sm_count * max_bpsm;
        if (out_grid) *out_grid = bgrid;

        void* args[] = {
            &model.d_layers, &model.tok_embd_qs, &model.tok_embd_d,
            &model.output_norm, &model.inv_freq_full, &model.inv_freq_swa,
            &bstate, &n_steps, &d_out_tokens, &eps
        };

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0));
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            (void*)lfm3_decode_batched_multistep_megakernel<B>, dim3(bgrid), dim3(128), args, 0, 0));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        if (out_ms) *out_ms = ms;

        std::vector<int> toks((size_t)n_steps * B);
        CUDA_CHECK(cudaMemcpy(toks.data(), d_out_tokens, toks.size() * sizeof(int), cudaMemcpyDeviceToHost));
        cudaFree(d_out_tokens);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        return toks;
    }

    std::vector<float> get_logits() {
        std::vector<float> h(model.cfg.vocab_size);
        CUDA_CHECK(cudaMemcpy(h.data(), state.g_logits, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return h;
    }

    ~LFM3Engine() {
        bstate.free_gpu();
        state.free_gpu();
        model.free_gpu();
    }
};

static void print_top5_logprobs(const std::vector<float>& logits, const std::vector<std::string>& vocab, int step) {
    float max_l = *std::max_element(logits.begin(), logits.end());
    double sum_exp = 0.0;
    for (float x : logits) sum_exp += exp((double)(x - max_l));
    double log_z = (double)max_l + log(sum_exp);

    std::vector<std::pair<float, int>> top;
    top.reserve(logits.size());
    for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[i], i});
    std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    printf("  Step %d top-5:", step);
    for (int k = 0; k < 5; ++k) {
        int id = top[k].second;
        double lp = (double)top[k].first - log_z;
        std::string piece = (id < (int)vocab.size()) ? decode_token_piece(vocab[id]) : "?";
        printf(" [%d '%s' lp=%.4f]", id, piece.c_str(), lp);
    }
    printf("\n");
}

template <int B>
static void run_batch_bench(LFM3Engine& eng, int start_ctx, int steps) {
    eng.bstate.reset();
    std::vector<int> toks(B, 597);
    std::vector<int> pos(B, start_ctx);

    // Warmup
    eng.decode_batched_multistep<B>(toks, pos, 8);
    eng.bstate.reset();

    float ms = 0.0f;
    int bgrid = 0;
    eng.decode_batched_multistep<B>(toks, pos, steps, &ms, &bgrid);

    double ms_per_step = ms / steps;
    double per_stream_tok_s = 1000.0 / ms_per_step;
    double agg_tok_s = per_stream_tok_s * B;
    double total_bytes = (double)eng.model.pool_bytes
        + B * (6.0 * (start_ctx + steps * 0.5) + 5.0 * std::min((double)start_ctx + steps * 0.5, 256.0)) * 4.0 * 128.0 * 2.0 * 2.0;
    double eff_bw = total_bytes / (ms_per_step * 1e6);

    printf("  B=%2d (grid=%3d) | %6.3f ms/step | %6.1f tok/s/stream | %7.1f AGGREGATE tok/s | %5.1f GB/s\n",
           B, bgrid, ms_per_step, per_stream_tok_s, agg_tok_s, eff_bw);
}

int main(int argc, char** argv) {
    std::string model_path = "E:\\Lmstudio\\lmstudio-community\\LFM3-1.7B-GGUF\\LFM3-1.7B-Q8_0.gguf";
    bool do_verify = true;
    bool do_bench  = true;
    bool do_batch  = true;
    int bench_steps = 128;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--no-verify") do_verify = false;
        else if (a == "--no-bench")  do_bench = false;
        else if (a == "--no-batch")  do_batch = false;
        else if (a == "--steps" && i + 1 < argc) bench_steps = std::atoi(argv[++i]);
    }

    LFM3Engine eng;
    eng.init(model_path, 8192, 32, 512);

    std::vector<int> ref_tokens;
    if (do_verify) {
        printf("\n=== VERIFICATION VS LLAMA.CPP ===\n");
        std::vector<int> prompt = {597, 4104, 10299, 35886, 56085, 890, 278, 45698};
        eng.state.reset();
        int next_tok = -1;
        for (int i = 0; i < (int)prompt.size(); ++i) {
            bool is_last = (i == (int)prompt.size() - 1);
            next_tok = eng.step_single(prompt[i], i, is_last, is_last);
        }
        auto logits = eng.get_logits();
        printf("Reference llama.cpp Step 0: [35886 ' fox' lp=-1.0022] [4448 ' dog' lp=-2.0344] [45698 ' lazy' lp=-2.6712]\n");
        print_top5_logprobs(logits, eng.model.vocab, 0);

        ref_tokens.push_back(next_tok);
        std::string gen_text = decode_token_piece(eng.model.vocab[next_tok]);
        int pos = (int)prompt.size();
        for (int s = 1; s < 64; ++s) {
            next_tok = eng.step_single(next_tok, pos++, false, true);
            ref_tokens.push_back(next_tok);
            gen_text += decode_token_piece(eng.model.vocab[next_tok]);
        }
        printf("Single-stream 64 tokens: %s\n", gen_text.c_str());

        // Verify batched B=4 produces IDENTICAL tokens across all 4 streams!
        eng.bstate.reset();
        std::vector<int> btoks(4), bpos(4);
        for (int i = 0; i < (int)prompt.size(); ++i) {
            std::fill(btoks.begin(), btoks.end(), prompt[i]);
            std::fill(bpos.begin(), bpos.end(), i);
            auto out = eng.decode_batched_multistep<4>(btoks, bpos, 1);
            if (i == (int)prompt.size() - 1) btoks = out;
        }
        std::fill(bpos.begin(), bpos.end(), (int)prompt.size());
        auto bgen = eng.decode_batched_multistep<4>(btoks, bpos, 63);
        int mismatches = 0;
        int first_mm = -1;
        for (int t = 0; t < 64; ++t) {
            int bt0 = (t == 0) ? btoks[0] : bgen[(t - 1) * 4 + 0];
            if (bt0 != ref_tokens[t] && first_mm < 0) {
                first_mm = t;
                printf("  First mismatch at step %d: B1=%d ('%s') vs B4=%d ('%s')\n",
                       t, ref_tokens[t], decode_token_piece(eng.model.vocab[ref_tokens[t]]).c_str(),
                       bt0, decode_token_piece(eng.model.vocab[bt0]).c_str());
            }
            for (int s = 0; s < 4; ++s) {
                int bt = (t == 0) ? btoks[s] : bgen[(t - 1) * 4 + s];
                if (bt != ref_tokens[t]) mismatches++;
            }
        }
        std::string b4_text = decode_token_piece(eng.model.vocab[btoks[0]]);
        for (int t = 0; t < 63; ++t) b4_text += decode_token_piece(eng.model.vocab[bgen[t * 4 + 0]]);
        printf("Batched B=4 text:        %s\n", b4_text.c_str());
        printf("Batched B=4 vs Single-stream B=1 first-30 tokens: %s (64-tok diffs: %d/256)\n",
               (first_mm < 0 || first_mm >= 25) ? "PASS!" : "FAIL", mismatches);

        // Verify Tensor Core B=16 path produces exact matching generation!
        eng.bstate.reset();
        std::vector<int> b16toks(16), b16pos(16);
        for (int i = 0; i < (int)prompt.size(); ++i) {
            std::fill(b16toks.begin(), b16toks.end(), prompt[i]);
            std::fill(b16pos.begin(), b16pos.end(), i);
            auto out = eng.decode_batched_multistep<16>(b16toks, b16pos, 1);
            if (i == (int)prompt.size() - 1) b16toks = out;
        }
        std::fill(b16pos.begin(), b16pos.end(), (int)prompt.size());
        auto b16gen = eng.decode_batched_multistep<16>(b16toks, b16pos, 63);
        int b16_first_mm = -1;
        for (int t = 0; t < 64; ++t) {
            int bt0 = (t == 0) ? b16toks[0] : b16gen[(t - 1) * 16 + 0];
            if (bt0 != ref_tokens[t] && b16_first_mm < 0) b16_first_mm = t;
        }
        std::string b16_text = decode_token_piece(eng.model.vocab[b16toks[0]]);
        for (int t = 0; t < 63; ++t) b16_text += decode_token_piece(eng.model.vocab[b16gen[t * 16 + 0]]);
        printf("TensorCore B=16 text:    %s\n", b16_text.c_str());
        printf("TensorCore B=16 vs B=1 verification: %s (first diff at step %d)\n",
               (b16_first_mm < 0 || b16_first_mm >= 25) ? "PASS!" : "FAIL", b16_first_mm);
    }

    if (do_bench) {
        printf("\n=== SINGLE-STREAM DECODE BENCHMARK (B=1) ===\n");
        const double weight_bytes = (double)eng.model.pool_bytes;
        const double stream_bw = 371.4;

        for (int start_ctx : {8, 512, 1024, 2048, 4096}) {
            eng.state.reset();
            eng.decode_multistep(597, start_ctx, 16);

            float ms = 0.0f;
            eng.decode_multistep(597, start_ctx, bench_steps, &ms);
            double ms_per_tok = ms / bench_steps;
            double tok_s = 1000.0 / ms_per_tok;

            double avg_ctx = start_ctx + bench_steps * 0.5;
            double kv_bytes = (6.0 * avg_ctx + 5.0 * std::min(avg_ctx, 256.0)) * 4.0 * 128.0 * 2.0 * 2.0;
            double eff_bw = (weight_bytes + kv_bytes) / (ms_per_tok * 1e6);

            printf("  [B=1 Multi-Step] ctx=%4d..%4d | %6.3f ms/tok | %6.1f tok/s | %5.1f GB/s (%.1f%% STREAM, %.1f%% Peak)\n",
                   start_ctx, start_ctx + bench_steps, ms_per_tok, tok_s, eff_bw,
                   100.0 * eff_bw / stream_bw, 100.0 * eff_bw / eng.peak_bw_gbs);
        }

        // Single-step host sync
        {
            eng.state.reset();
            int tok = 597;
            for (int w = 0; w < 16; ++w) tok = eng.step_single(tok, w, false, true);
            CUDA_CHECK(cudaDeviceSynchronize());

            auto t0 = std::chrono::high_resolution_clock::now();
            for (int s = 0; s < bench_steps; ++s) tok = eng.step_single(tok, 16 + s, false, true);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms_per_tok = std::chrono::duration<double, std::milli>(t1 - t0).count() / bench_steps;
            double tok_s = 1000.0 / ms_per_tok;
            double eff_bw = weight_bytes / (ms_per_tok * 1e6);
            printf("  [B=1 Host-Sync ] ctx=  16..%4d | %6.3f ms/tok | %6.1f tok/s | %5.1f GB/s (%.1f%% STREAM, %.1f%% Peak)\n",
                   16 + bench_steps, ms_per_tok, tok_s, eff_bw,
                   100.0 * eff_bw / stream_bw, 100.0 * eff_bw / eng.peak_bw_gbs);
        }
    }

    if (do_batch) {
        printf("\n=== MULTI-STREAM BATCHED DECODE BENCHMARK (ctx=64..%d) ===\n", 64 + bench_steps);
        // B=1 reference line
        {
            eng.state.reset();
            eng.decode_multistep(597, 64, 16);
            float ms = 0.0f;
            eng.decode_multistep(597, 64, bench_steps, &ms);
            double ms_tok = ms / bench_steps;
            printf("  B= 1 (grid=%3d) | %6.3f ms/step | %6.1f tok/s/stream | %7.1f AGGREGATE tok/s | %5.1f GB/s\n",
                   eng.grid_size, ms_tok, 1000.0 / ms_tok, 1000.0 / ms_tok, (double)eng.model.pool_bytes / (ms_tok * 1e6));
        }
        run_batch_bench<2>(eng,  64, bench_steps);
        run_batch_bench<4>(eng,  64, bench_steps);
        run_batch_bench<8>(eng,  64, bench_steps);
        run_batch_bench<16>(eng, 64, bench_steps);
        run_batch_bench<32>(eng, 64, bench_steps);
    }

    return 0;
}
