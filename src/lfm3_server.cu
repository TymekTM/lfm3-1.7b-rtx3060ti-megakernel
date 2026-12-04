#include "server.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>

static void print_usage() {
    printf("Usage: lfm3_server.exe [options]\n"
           "  --model <path>      Path to LFM3-1.7B-Q8_0.gguf (default: E:\\Lmstudio\\lmstudio-community\\LFM3-1.7B-GGUF\\LFM3-1.7B-Q8_0.gguf)\n"
           "  --host <ip>         Bind address (default: 0.0.0.0 for LAN access)\n"
           "  --port <num>        HTTP port (default: 8080)\n"
           "  --kv-mb <num>       Paged Q8_0 KV cache pool size in MB (default 4200, auto-capped to the free WDDM VRAM budget)\n"
           "  --pp-chunk <num>    Prefill chunk/block size (default: 4096)\n"
           "  --verify            Run tokenizer + Tensor-Core Prefill + Paged Q8_0 Decode verification\n"
           "  --bench-longctx     Run 128K+ PP and 128K+ Multi-Stream Decode benchmarks\n"
           "  --verify-batch      Multi-stream isolation test (same prompt in B slots must decode identically)\n"
           "      --vb-ctx <n>    prompt length for --verify-batch (default 6000)\n"
           "      --vb-B <n>      streams for --verify-batch (default 32)\n"
           "      --vb-steps <n>  decode steps for --verify-batch (default 256)\n"
           "  --no-serve          Exit after --verify / --bench-longctx without starting HTTP server\n");
}

static void run_verification(LFM3ServerEngine& eng) {
    printf("\n=== 1. BPE TOKENIZER VERIFICATION VS LLAMA.CPP ===\n");
    std::string test_str = "The quick brown fox jumps over the lazy";
    auto ids = eng.tokenizer.encode(test_str, false);
    std::vector<int> expected = {597, 4104, 10299, 35886, 56085, 890, 278, 45698};
    printf("  Input:    \"%s\"\n  Encoded:  [", test_str.c_str());
    for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? ", " : "", ids[i]);
    printf("]\n  Expected: [597, 4104, 10299, 35886, 56085, 890, 278, 45698]\n");
    printf("  Tokenizer match: %s\n", (ids == expected) ? "PASS 100% EXACT!" : "DIFF!");

    std::string pl = "Zażółć gęślą jaźń — test wydajności LFM3 na RTX 3060 Ti!";
    auto pl_ids = eng.tokenizer.encode(pl, false);
    std::string pl_dec = eng.tokenizer.decode(pl_ids);
    printf("  Polish UTF-8 round-trip (%zu tokens): %s\n", pl_ids.size(), (pl_dec == pl) ? "PASS 100% EXACT!" : "FAIL!");

    printf("\n=== 2. TENSOR-CORE PREFILL + PAGED Q8_0 DECODE VERIFICATION ===\n");
    int slot = eng.kv_mgr.alloc_slot();
    int first_tok = eng.prefill.prefill_chunk(
        eng.model, eng.kv_mgr, slot, ids.data(), 0, (int)ids.size(), true, eng.d_scratch.g_logits);

    // Check Step 0 top-5 logprobs
    std::vector<float> logits(128000);
    CUDA_CHECK(cudaMemcpy(logits.data(), eng.d_scratch.g_logits, 128000 * sizeof(float), cudaMemcpyDeviceToHost));
    float max_l = *std::max_element(logits.begin(), logits.end());
    double sum_e = 0.0;
    for (float x : logits) sum_e += exp((double)(x - max_l));
    double log_z = max_l + log(sum_e);
    std::vector<std::pair<float, int>> top;
    top.reserve(128000);
    for (int i = 0; i < 128000; ++i) top.push_back({logits[i], i});
    std::partial_sort(top.begin(), top.begin() + 5, top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
    printf("  llama.cpp ref: [35886 ' fox' -1.0022] [4448 ' dog' -2.0344] [45698 ' lazy' -2.6712]\n");
    printf("  TC Prefill:   ");
    for (int k = 0; k < 5; ++k) {
        printf(" [%d '%s' %.4f]", top[k].second, eng.tokenizer.decode_token(top[k].second).c_str(), top[k].first - log_z);
    }
    printf("\n");

    // Generate 63 more tokens via Paged Q8_0 Decode Megakernel!
    std::vector<int> gen = {first_tok};
    int cur_tok = first_tok;
    int cur_pos = (int)ids.size();
    eng.kv_mgr.ensure_capacity(slot, cur_pos + 64);

    int h_slots[MAX_SLOTS] = {slot};
    int h_toks[MAX_SLOTS]  = {cur_tok};
    int h_pos[MAX_SLOTS]   = {cur_pos};
    for (int i = 1; i < MAX_SLOTS; ++i) { h_slots[i] = slot; h_toks[i] = 0; h_pos[i] = 0; }
    CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_slot_ids, h_slots, MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_tokens,   h_toks,  MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_pos,      h_pos,   MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));

    int* d_out_toks = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out_toks, 63 * sizeof(int)));
    eng.run_paged_decode_dispatch(1, false, 63, d_out_toks);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> rest(63);
    CUDA_CHECK(cudaMemcpy(rest.data(), d_out_toks, 63 * sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_out_toks);
    gen.insert(gen.end(), rest.begin(), rest.end());
    printf("  Generated 64 tokens:\n  %s\n", eng.tokenizer.decode(gen).c_str());

    // Multi-chunk prefill continuity test: split 8 tokens as (4 + 4) vs (8)!
    int slot2 = eng.kv_mgr.alloc_slot();
    eng.prefill.prefill_chunk(eng.model, eng.kv_mgr, slot2, ids.data(),     0, 4, false, eng.d_scratch.g_logits);
    int tok_split = eng.prefill.prefill_chunk(eng.model, eng.kv_mgr, slot2, ids.data() + 4, 4, 4, true, eng.d_scratch.g_logits);
    printf("  Multi-chunk split (4+4 vs 8) first token: %d vs %d => %s\n",
           tok_split, first_tok, (tok_split == first_tok) ? "PASS!" : "DIFF!");

    eng.kv_mgr.free_slot(slot);
    eng.kv_mgr.free_slot(slot2);
}

// Multi-stream isolation test: the SAME long Polish prompt is prefilled into B separate slots
// (separate KV pages, SWA rings and conv states) and decoded together with WRITE_LOGITS=true.
// Every stream sees bit-identical inputs, so every stream must produce bit-identical tokens.
// Additionally, at every step the full logits row written for CPU sampling must agree with
// the in-register GPU argmax (no logit may exceed the value at the GPU-chosen token).
static bool run_batch_isolation_test(LFM3ServerEngine& eng, int ctx_tokens, int B, int steps) {
    printf("\n=== MULTI-STREAM ISOLATION TEST: B=%d x %d-token Polish prompt, %d decode steps ===\n",
           B, ctx_tokens, steps);
    static const char* para[] = {
        "Wczoraj wieczorem w Krakowie odbyło się spotkanie mieszkańców dotyczące remontu ulicy Długiej, "
        "na którym urzędnicy przedstawili harmonogram prac i odpowiadali na pytania o objazdy.",
        "Zespół badawczy z Politechniki Warszawskiej opisał nową metodę kompresji danych pomiarowych, "
        "która pozwala zmniejszyć zużycie pamięci o czterdzieści procent bez utraty dokładności.",
        "Pani Zofia, emerytowana nauczycielka języka polskiego, od lat prowadzi w bibliotece kółko "
        "czytelnicze, gdzie dzieci rozmawiają o książkach, wierszach i własnych opowiadaniach.",
        "Prognoza pogody na najbliższy tydzień przewiduje przelotne opady śniegu na południu kraju, "
        "a na Pomorzu silny wiatr z porywami dochodzącymi do siedemdziesięciu kilometrów na godzinę.",
        "W sprawozdaniu finansowym spółka wykazała wzrost przychodów o dwanaście procent rok do roku, "
        "jednak zarząd ostrzega przed rosnącymi kosztami energii i wynagrodzeń w drugim półroczu.",
        "Żółw błotny jest gatunkiem chronionym w Polsce; jego populacja zmniejszyła się z powodu "
        "osuszania mokradeł, dlatego przyrodnicy tworzą dla niego nowe, bezpieczne siedliska.",
    };
    const int n_para = (int)(sizeof(para) / sizeof(para[0]));

    std::vector<int> ids = {eng.tokenizer.bos_id};
    for (int i = 0; (int)ids.size() < ctx_tokens; ++i) {
        std::string line = "Akapit " + std::to_string(i + 1) + ". " + para[i % n_para] + "\n";
        auto t = eng.tokenizer.encode(line, false);
        ids.insert(ids.end(), t.begin(), t.end());
    }
    ids.resize(ctx_tokens);
    {
        std::string q = "\nPytanie: streść powyższy tekst po polsku w trzech zdaniach.\nOdpowiedź:";
        auto t = eng.tokenizer.encode(q, false);
        ids.insert(ids.end(), t.begin(), t.end());
    }
    const int P = (int)ids.size();

    auto prefill_all = [&](int slot) -> int {
        int pos = 0, tok = -1;
        while (pos < P) {
            int T = std::min(eng.pp_chunk_size, P - pos);
            bool last = (pos + T == P);
            int t = eng.prefill.prefill_chunk(eng.model, eng.kv_mgr, slot, ids.data() + pos, pos, T, last,
                                              eng.d_scratch.g_logits);
            if (last) tok = t;
            pos += T;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!eng.kv_mgr.ensure_capacity(slot, P + steps + 1))
            throw std::runtime_error("isolation test: KV pool too small");
        eng.kv_mgr.slot_seq_len[slot] = P;
        return tok;
    };

    // ---- Solo B=1 reference (informational: B=1 uses different GEMV kernels) ----
    std::vector<int> solo;
    {
        int slot = eng.kv_mgr.alloc_slot();
        int first = prefill_all(slot);
        int h_slots[MAX_SLOTS], h_toks[MAX_SLOTS], h_pos[MAX_SLOTS];
        for (int i = 0; i < MAX_SLOTS; ++i) { h_slots[i] = slot; h_toks[i] = (i == 0) ? first : 0; h_pos[i] = (i == 0) ? P : 0; }
        CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_slot_ids, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_tokens,   h_toks,  sizeof(h_toks),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_pos,      h_pos,   sizeof(h_pos),   cudaMemcpyHostToDevice));
        int* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, steps * sizeof(int)));
        eng.run_paged_decode_dispatch(1, false, steps, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());
        solo.resize(steps + 1);
        solo[0] = first;
        CUDA_CHECK(cudaMemcpy(solo.data() + 1, d_out, steps * sizeof(int), cudaMemcpyDeviceToHost));
        cudaFree(d_out);
        eng.kv_mgr.free_slot(slot);
    }

    // ---- Batched B streams ----
    std::vector<int> slots(B);
    std::vector<int> first(B);
    auto tp0 = std::chrono::steady_clock::now();
    for (int s = 0; s < B; ++s) {
        slots[s] = eng.kv_mgr.alloc_slot();
        if (slots[s] < 0) throw std::runtime_error("isolation test: no free slot");
        first[s] = prefill_all(slots[s]);
    }
    double pp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    printf("  Prefilled %d x %d tokens in %.1f s (%.0f tok/s); KV pages used: %d/%d\n",
           B, P, pp_sec, B * (double)P / pp_sec, eng.kv_mgr.used_pages(), eng.kv_mgr.gpu.num_pages);

    int prefill_mismatch = 0;
    for (int s = 1; s < B; ++s) if (first[s] != first[0]) ++prefill_mismatch;

    int h_slots[MAX_SLOTS], h_toks[MAX_SLOTS], h_pos[MAX_SLOTS];
    for (int i = 0; i < MAX_SLOTS; ++i) {
        h_slots[i] = (i < B) ? slots[i] : slots[0];
        h_toks[i]  = (i < B) ? first[i] : 0;
        h_pos[i]   = (i < B) ? P : 0;
    }
    CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_slot_ids, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_tokens,   h_toks,  sizeof(h_toks),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_pos,      h_pos,   sizeof(h_pos),   cudaMemcpyHostToDevice));

    std::vector<std::vector<int>> gen(B);
    for (int s = 0; s < B; ++s) gen[s].push_back(first[s]);
    std::vector<float> logits((size_t)B * 128000);
    long long logit_errors = 0, logit_rows_bad = 0, stream_divergences = 0;
    int first_bad_step = -1;

    for (int step = 0; step < steps; ++step) {
        // Alternate between the full-logits kernel (CPU sampling / grammar) and the argmax-only kernel
        bool wl = (step % 4) != 3;
        eng.run_paged_decode_dispatch(B, wl, 1, nullptr);
        CUDA_CHECK(cudaMemcpy(h_toks, eng.d_scratch.g_tokens, B * sizeof(int), cudaMemcpyDeviceToHost));
        if (wl) CUDA_CHECK(cudaMemcpy(logits.data(), eng.d_scratch.g_logits, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int s = 0; s < B; ++s) {
            int bad = 0;
            if (wl) {
                const float* row = logits.data() + (size_t)s * 128000;
                float ref = row[h_toks[s]];
                for (int v = 0; v < 128000; ++v) if (row[v] > ref) ++bad;
            }
            if (bad) { logit_errors += bad; ++logit_rows_bad; if (first_bad_step < 0) first_bad_step = step; }
            gen[s].push_back(h_toks[s]);
            if (h_toks[s] != h_toks[0]) { ++stream_divergences; if (first_bad_step < 0) first_bad_step = step; }
        }
    }

    int diverged_streams = 0;
    for (int s = 1; s < B; ++s) if (gen[s] != gen[0]) ++diverged_streams;
    int solo_match = 0;
    while (solo_match < (int)solo.size() && solo_match < (int)gen[0].size() && solo[solo_match] == gen[0][solo_match]) ++solo_match;

    printf("  Solo  (B=1): %s\n", eng.tokenizer.decode(solo).c_str());
    printf("  Batch (s=0): %s\n", eng.tokenizer.decode(gen[0]).c_str());
    for (int s = 1; s < B; ++s) {
        if (gen[s] != gen[0]) {
            printf("  Batch (s=%d, DIVERGED): %s\n", s, eng.tokenizer.decode(gen[s]).c_str());
            break;
        }
    }
    printf("  Prefill first-token mismatches across slots: %d\n", prefill_mismatch);
    printf("  Streams diverging from stream 0:             %d / %d (token mismatches: %lld)\n",
           diverged_streams, B - 1, stream_divergences);
    printf("  Logit rows inconsistent with GPU argmax:     %lld (spurious logits: %lld)\n",
           logit_rows_bad, logit_errors);
    printf("  Solo vs batch common prefix:                 %d / %d tokens (informational)\n",
           solo_match, steps + 1);
    if (first_bad_step >= 0) printf("  First failing decode step: %d\n", first_bad_step);

    for (int sid : slots) eng.kv_mgr.free_slot(sid);
    bool ok = (prefill_mismatch == 0 && diverged_streams == 0 && logit_rows_bad == 0);
    printf("  RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static void run_longctx_benchmarks(LFM3ServerEngine& eng) {
    printf("\n====================================================================\n");
    printf(" HIGH-CONTEXT PROMPT PROCESSING (PP) BENCHMARK (chunk=%d)\n", eng.pp_chunk_size);
    printf("====================================================================\n");

    std::vector<int> dummy_prompt(131072);
    for (int i = 0; i < 131072; ++i) dummy_prompt[i] = 597 + (i % 4000);

    // Warmup cuBLAS + FlashAttn TC
    {
        int s = eng.kv_mgr.alloc_slot();
        eng.prefill.prefill_chunk(eng.model, eng.kv_mgr, s, dummy_prompt.data(), 0, std::min(512, eng.pp_chunk_size), true, eng.d_scratch.g_logits);
        eng.kv_mgr.free_slot(s);
    }

    int max_cap_toks = eng.kv_mgr.gpu.num_pages * KV_PAGE_SIZE;
    int pp_lengths[] = {4096, 16384, 32768, 65536, 131072};
    for (int L : pp_lengths) {
        if (L + 256 > max_cap_toks) {
            printf("  PP %6d tok: skipped (exceeds KV pool capacity %d)\n", L, max_cap_toks);
            continue;
        }
        int s = eng.kv_mgr.alloc_slot();
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        int pos = 0;
        while (pos < L) {
            int T = std::min(eng.pp_chunk_size, L - pos);
            bool last = (pos + T == L);
            eng.prefill.prefill_chunk(eng.model, eng.kv_mgr, s, dummy_prompt.data() + pos, pos, T, last, eng.d_scratch.g_logits);
            pos += T;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        printf("  PP %6d tok (chunk=%4d) | %6.2f s | %8.1f tok/s | KV used: %.1f MB\n",
               L, eng.pp_chunk_size, sec, L / sec, (double)L * 6.375 / 1024.0);
        fflush(stdout);
        eng.kv_mgr.free_slot(s);
    }

    printf("\n====================================================================\n");
    printf(" HIGH-CONTEXT MULTI-STREAM DECODE BENCHMARK (Paged Q8_0 KV Pool)\n");
    printf("   Pool capacity: %d KV tokens (%.1f MB VRAM)\n",
           max_cap_toks, eng.kv_mgr.pool_vram_bytes / (1024.0 * 1024.0));
    printf("====================================================================\n");

    struct Cfg { int B; int ctx_per_stream; };
    Cfg tests[] = {
        {1,    8192},
        {1,   32768},
        {1,   65536},
        {1,  131072},
        {1,  196608},
        {2,  131072}, // 256K total KV!
        {3,  131072}, // 384K total KV!
        {4,  131072}, // 512K total KV!
        {4,   98304}, // 384K total KV!
        {8,   49152}, // 384K total KV!
        {16,  24576}, // 384K total KV!
        {32,  12288}, // 384K total KV!
    };

    const int dec_steps = 64;
    const double weight_bytes = (double)eng.model.pool_bytes;
    int* d_out_toks = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out_toks, (size_t)dec_steps * MAX_SLOTS * sizeof(int)));

    for (auto tc : tests) {
        int total_kv = tc.B * (tc.ctx_per_stream + dec_steps + 256);
        if (total_kv > max_cap_toks) {
            printf("  B=%2d x %6d tok (total %6dK): skipped (pool cap %dK)\n",
                   tc.B, tc.ctx_per_stream, (tc.B * tc.ctx_per_stream) / 1024, max_cap_toks / 1024);
            continue;
        }
        std::vector<int> slots(tc.B);
        bool ok = true;
        for (int i = 0; i < tc.B; ++i) {
            slots[i] = eng.kv_mgr.alloc_slot();
            if (slots[i] < 0 || !eng.kv_mgr.ensure_capacity(slots[i], tc.ctx_per_stream + dec_steps + 16)) {
                ok = false; break;
            }
        }
        if (!ok) {
            for (int sid : slots) if (sid >= 0) eng.kv_mgr.free_slot(sid);
            continue;
        }

        int h_slots[MAX_SLOTS], h_toks[MAX_SLOTS], h_pos[MAX_SLOTS];
        for (int i = 0; i < MAX_SLOTS; ++i) {
            h_slots[i] = (i < tc.B) ? slots[i] : slots[0];
            h_toks[i]  = 597;
            h_pos[i]   = (i < tc.B) ? tc.ctx_per_stream : 0;
        }
        CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_slot_ids, h_slots, MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_tokens,   h_toks,  MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_pos,      h_pos,   MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));

        // Warmup 4 steps
        eng.run_paged_decode_dispatch(tc.B, false, 4, d_out_toks);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Reset positions and time dec_steps
        CUDA_CHECK(cudaMemcpy(eng.d_scratch.g_pos, h_pos, MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0));
        eng.run_paged_decode_dispatch(tc.B, false, dec_steps, d_out_toks);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);

        double ms_step = ms / dec_steps;
        double per_stream = 1000.0 / ms_step;
        double agg = per_stream * tc.B;
        // Exact DRAM traffic: weights + B * (6 FULL Q8 KV + 5 SWA FP16 KV)
        double avg_ctx = tc.ctx_per_stream + dec_steps * 0.5;
        double kv_bytes = tc.B * (avg_ctx * 6528.0 + 5.0 * 256.0 * 4.0 * 128.0 * 4.0);
        double eff_bw = (weight_bytes + kv_bytes) / (ms_step * 1e6);

        printf("  B=%2d x %3dK ctx (total %3dK KV) | %6.2f ms/step | %6.1f tok/s/str | %7.1f AGG tok/s | %5.1f GB/s\n",
               tc.B, tc.ctx_per_stream / 1024, (tc.B * tc.ctx_per_stream) / 1024,
               ms_step, per_stream, agg, eff_bw);
        fflush(stdout);

        for (int sid : slots) eng.kv_mgr.free_slot(sid);
    }
    cudaFree(d_out_toks);
}

int main(int argc, char** argv) {
    std::string model_path = "E:\\Lmstudio\\lmstudio-community\\LFM3-1.7B-GGUF\\LFM3-1.7B-Q8_0.gguf";
    std::string host = "0.0.0.0";
    int port = 8080;
    size_t kv_mb = 4200;
    int pp_chunk = 4096;
    bool do_verify = false;
    bool do_bench  = false;
    bool do_serve  = true;
    bool do_verify_batch = false;
    int  vb_ctx = 6000, vb_B = 32, vb_steps = 256;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--model"    && i + 1 < argc) model_path = argv[++i];
        else if (a == "--host"     && i + 1 < argc) host = argv[++i];
        else if (a == "--port"     && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--kv-mb"    && i + 1 < argc) kv_mb = (size_t)std::atoll(argv[++i]);
        else if (a == "--pp-chunk" && i + 1 < argc) pp_chunk = std::atoi(argv[++i]);
        else if (a == "--verify")        do_verify = true;
        else if (a == "--bench-longctx") do_bench = true;
        else if (a == "--no-serve")      do_serve = false;
        else if (a == "--verify-batch")  do_verify_batch = true;
        else if (a == "--vb-ctx"   && i + 1 < argc) vb_ctx   = std::atoi(argv[++i]);
        else if (a == "--vb-B"     && i + 1 < argc) vb_B     = std::max(1, std::min(MAX_SLOTS, std::atoi(argv[++i])));
        else if (a == "--vb-steps" && i + 1 < argc) vb_steps = std::max(1, std::atoi(argv[++i]));
    }

    LFM3ServerEngine eng;
    eng.init(model_path, kv_mb, pp_chunk);

    int exit_code = 0;
    if (do_verify) run_verification(eng);
    if (do_verify_batch && !run_batch_isolation_test(eng, vb_ctx, vb_B, vb_steps)) exit_code = 2;
    if (do_bench)  run_longctx_benchmarks(eng);

    if (do_serve) {
        LFM3HttpServer srv(eng);
        srv.serve(host, port);
    }

    eng.shutdown();
    return exit_code;
}
