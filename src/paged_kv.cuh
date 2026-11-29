#pragma once

#include "gguf_loader.hpp"
#include <vector>
#include <cstdint>
#include <stdexcept>

// ============================================================================
// Unified Paged Q8_0 KV Cache Pool for LFM3-1.7B (supports 128K-256K+ multi-stream!)
//
// LFM3-1.7B has ONLY 6 FULL attention layers (4 KV heads, head_dim = 128):
//   - Page size = 256 tokens
//   - Exact Q8_0 per-32-dim quantization: 128 int8 + 4 half scales = 136 B / (tok, kv_head)
//   - Per 256-token page (all 6 FULL layers, K + V):
//       k_qs: 6 * 256 * 4 * 128 = 786,432 B (128-byte aligned per token/head!)
//       v_qs: 6 * 256 * 4 * 128 = 786,432 B
//       k_d:  6 * 256 * 4 * 4 * 2 = 49,152 B
//       v_d:  6 * 256 * 4 * 4 * 2 = 49,152 B
//       TOTAL = 1,671,168 B = 1.594 MiB/page = 6.375 KB/token!
//   - In 4.5 GB VRAM: ~2,820 pages = ~722,000 KV tokens simultaneously across all streams!
//     (e.g., 5x 128K streams, or 2x 256K + 16x 12K, or 32x 22K!)
// ============================================================================

static constexpr int KV_PAGE_SIZE      = 256;
static constexpr int KV_PAGE_SHIFT     = 8;
static constexpr int KV_PAGE_MASK      = 255;
static constexpr int MAX_CTX_TOKENS    = 262144; // 256K native LFM3 context!
static constexpr int MAX_PAGES_PER_SEQ = MAX_CTX_TOKENS / KV_PAGE_SIZE; // 1024 entries (4 KB/slot)
static constexpr int MAX_SLOTS         = 32;

// POD struct passed by value into CUDA kernels
struct PagedKVPoolGPU {
    int num_pages = 0;
    int max_slots = MAX_SLOTS;

    // Unified Paged Q8_0 KV pool for 6 FULL attention layers:
    //   k_qs[page][layer 0..5][tok 0..255][kvh 0..3][dim 0..127]
    //   k_d [page][layer 0..5][tok 0..255][kvh 0..3][sub 0..3]  (4 scales per 128 dims!)
    int8_t* k_qs = nullptr;
    half*   k_d  = nullptr;
    int8_t* v_qs = nullptr;
    half*   v_d  = nullptr;

    // Page table per slot: [MAX_SLOTS, MAX_PAGES_PER_SEQ] -> physical page index
    int* page_table = nullptr;

    // Per-slot fixed recurrent & sliding-window states (constant O(1) size even at 256K!):
    //   13 CONV layers: [MAX_SLOTS, 13, 2048, 6] float32 (20.9 MB for 32 slots)
    //    5 SWA layers:  [MAX_SLOTS, 5, 256, 4, 128] fp16  (83.9 MB for 32 slots)
    float* conv_state  = nullptr;
    half*  k_cache_swa = nullptr;
    half*  v_cache_swa = nullptr;
};

class PagedKVManager {
public:
    PagedKVPoolGPU gpu;
    std::vector<int> free_pages;
    std::vector<std::vector<int>> slot_pages; // host mirror of page_table per slot
    std::vector<int> slot_seq_len;            // current token count per slot
    std::vector<bool> slot_active;
    size_t pool_vram_bytes = 0;

    void init(size_t kv_budget_mb, int max_slots_req = MAX_SLOTS) {
        gpu.max_slots = max_slots_req;
        const size_t bytes_per_page = (size_t)6 * KV_PAGE_SIZE * 4 * (128 + 128 + 4 * 2 + 4 * 2); // 1,671,168 B
        size_t budget_bytes = kv_budget_mb * 1024ULL * 1024ULL;
        int n_pages = (int)(budget_bytes / bytes_per_page);
        if (n_pages < 16) n_pages = 16;
        gpu.num_pages = n_pages;

        size_t qs_bytes = (size_t)n_pages * 6 * KV_PAGE_SIZE * 4 * 128;
        size_t d_bytes  = (size_t)n_pages * 6 * KV_PAGE_SIZE * 4 * 4 * sizeof(half);

        CUDA_CHECK(cudaMalloc(&gpu.k_qs, qs_bytes));
        CUDA_CHECK(cudaMalloc(&gpu.v_qs, qs_bytes));
        CUDA_CHECK(cudaMalloc(&gpu.k_d,  d_bytes));
        CUDA_CHECK(cudaMalloc(&gpu.v_d,  d_bytes));
        CUDA_CHECK(cudaMemset(gpu.k_d, 0, d_bytes));
        CUDA_CHECK(cudaMemset(gpu.v_d, 0, d_bytes));
        CUDA_CHECK(cudaMalloc(&gpu.page_table, (size_t)max_slots_req * MAX_PAGES_PER_SEQ * sizeof(int)));
        CUDA_CHECK(cudaMemset(gpu.page_table, 0xff, (size_t)max_slots_req * MAX_PAGES_PER_SEQ * sizeof(int)));

        size_t conv_bytes = (size_t)max_slots_req * 13 * 2048 * 6 * sizeof(float);
        size_t swa_bytes  = (size_t)max_slots_req * 5 * 256 * 4 * 128 * sizeof(half);
        CUDA_CHECK(cudaMalloc(&gpu.conv_state,  conv_bytes));
        CUDA_CHECK(cudaMalloc(&gpu.k_cache_swa, swa_bytes));
        CUDA_CHECK(cudaMalloc(&gpu.v_cache_swa, swa_bytes));
        CUDA_CHECK(cudaMemset(gpu.conv_state, 0, conv_bytes));

        pool_vram_bytes = 2 * qs_bytes + 2 * d_bytes + conv_bytes + 2 * swa_bytes;

        free_pages.resize(n_pages);
        for (int i = 0; i < n_pages; ++i) free_pages[i] = n_pages - 1 - i;
        slot_pages.assign(max_slots_req, {});
        slot_seq_len.assign(max_slots_req, 0);
        slot_active.assign(max_slots_req, false);

        printf("Paged Q8_0 KV Pool initialized: %d pages x %d tok = %d total KV tokens (%.1f MB VRAM, max %d slots)\n",
               n_pages, KV_PAGE_SIZE, n_pages * KV_PAGE_SIZE, pool_vram_bytes / (1024.0 * 1024.0), max_slots_req);
    }

    int alloc_slot() {
        for (int s = 0; s < gpu.max_slots; ++s) {
            if (!slot_active[s]) {
                slot_active[s] = true;
                slot_seq_len[s] = 0;
                slot_pages[s].clear();
                // Zero conv_state for this slot
                size_t slot_conv_bytes = (size_t)13 * 2048 * 6 * sizeof(float);
                CUDA_CHECK(cudaMemset(gpu.conv_state + (size_t)s * 13 * 2048 * 6, 0, slot_conv_bytes));
                return s;
            }
        }
        return -1;
    }

    void free_slot(int s) {
        if (s < 0 || s >= gpu.max_slots || !slot_active[s]) return;
        for (int p : slot_pages[s]) free_pages.push_back(p);
        slot_pages[s].clear();
        slot_seq_len[s] = 0;
        slot_active[s] = false;
    }

    // Ensure slot `s` has enough physical KV pages allocated to hold `needed_tokens` tokens
    bool ensure_capacity(int s, int needed_tokens, cudaStream_t stream = 0) {
        if (needed_tokens > MAX_CTX_TOKENS) return false;
        int needed_pages = (needed_tokens + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        int cur_pages = (int)slot_pages[s].size();
        if (needed_pages <= cur_pages) return true;
        int add = needed_pages - cur_pages;
        if ((int)free_pages.size() < add) return false;

        std::vector<int> newly_alloc(add);
        for (int i = 0; i < add; ++i) {
            int p = free_pages.back();
            free_pages.pop_back();
            slot_pages[s].push_back(p);
            newly_alloc[i] = p;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            gpu.page_table + (size_t)s * MAX_PAGES_PER_SEQ + cur_pages,
            newly_alloc.data(), add * sizeof(int), cudaMemcpyHostToDevice, stream));
        return true;
    }

    int used_pages() const { return gpu.num_pages - (int)free_pages.size(); }
    int total_kv_tokens_used() const {
        int tot = 0;
        for (int s = 0; s < gpu.max_slots; ++s) if (slot_active[s]) tot += slot_seq_len[s];
        return tot;
    }

    void free_gpu() {
        if (gpu.k_qs) { cudaFree(gpu.k_qs); gpu.k_qs = nullptr; }
        if (gpu.v_qs) { cudaFree(gpu.v_qs); gpu.v_qs = nullptr; }
        if (gpu.k_d)  { cudaFree(gpu.k_d);  gpu.k_d  = nullptr; }
        if (gpu.v_d)  { cudaFree(gpu.v_d);  gpu.v_d  = nullptr; }
        if (gpu.page_table)  { cudaFree(gpu.page_table);  gpu.page_table  = nullptr; }
        if (gpu.conv_state)  { cudaFree(gpu.conv_state);  gpu.conv_state  = nullptr; }
        if (gpu.k_cache_swa) { cudaFree(gpu.k_cache_swa); gpu.k_cache_swa = nullptr; }
        if (gpu.v_cache_swa) { cudaFree(gpu.v_cache_swa); gpu.v_cache_swa = nullptr; }
    }
};
