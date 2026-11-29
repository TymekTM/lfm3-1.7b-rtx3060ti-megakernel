#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <stdexcept>
#include <algorithm>

#ifndef CUDA_CHECK
#define CUDA_CHECK(x) do { \
    cudaError_t err = (x); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)
#endif

// Exact LFM3-1.7B architectural constants (validated against GGUF metadata on load)
struct LFM3Config {
    int n_layers        = 24;
    int hidden_size     = 2048;
    int ffn_size        = 7680;
    int n_heads         = 16;
    int n_kv_heads      = 4;
    int head_dim        = 128;
    int vocab_size      = 128000;
    int shortconv_k     = 7;      // l_cache = 7 (state = 6)
    int swa_window      = 256;
    float rms_eps       = 1e-5f;
    float rope_base     = 1000000.0f;
    float rope_base_swa = 10000.0f;
    int bos_token_id    = 124894;
    int eos_token_id    = 124900;

    // Per-layer type: 0 = CONV, 1 = FULL_ATTN, 2 = SWA_ATTN
    int layer_type[24]  = {};
    int kv_layer_idx[24] = {};   // index into full KV cache (0..5) or swa KV cache (0..4)
    int conv_layer_idx[24] = {}; // index into conv state (0..12)
    int n_conv_layers   = 0;
    int n_full_layers   = 0;
    int n_swa_layers    = 0;
};

// GPU-resident per-layer weight pointers (all Q8_0 repacked to 16-byte aligned Split-Scale!)
struct LayerWeightsGPU {
    int type;         // 0 = CONV, 1 = FULL, 2 = SWA
    int state_idx;    // conv_idx (0..12) or full_idx (0..5) or swa_idx (0..4)

    // Pre/post RMS norms (F32, 2048)
    const float* attn_norm;
    const float* post_attn_norm;
    const float* ffn_norm;
    const float* post_ffw_norm;

    // CONV layer weights:
    //   in_proj repacked as channel-interleaved [2048][3][2048] (B_j, C_j, X_j contiguous per channel j)
    const int8_t* conv_in_qs;    // [2048 * 3, 2048]
    const half*   conv_in_d;     // [2048 * 3, 64]
    const float*  conv_w;        // [2048, 7] F32
    const int8_t* conv_out_qs;   // [2048, 2048]
    const half*   conv_out_d;    // [2048, 64]

    // ATTN layer weights:
    //   qkvg concatenated [Q(2048) | K(512) | V(512) | Gate(16)] = [3088, 2048]
    const int8_t* qkvg_qs;       // [3088, 2048]
    const half*   qkvg_d;        // [3088, 64]
    const float*  q_norm;        // [128] F32
    const float*  k_norm;        // [128] F32
    const int8_t* wo_qs;         // [2048, 2048]
    const half*   wo_d;          // [2048, 64]

    // FFN weights (all 24 layers):
    //   gate_up repacked as channel-interleaved [7680][2][2048] (Gate_j, Up_j contiguous per channel j)
    const int8_t* ffn_gu_qs;     // [7680 * 2, 2048]
    const half*   ffn_gu_d;      // [7680 * 2, 64]
    const int8_t* ffn_down_qs;   // [2048, 7680]
    const half*   ffn_down_d;    // [2048, 240]
};

struct ModelWeightsGPU {
    LFM3Config cfg;
    uint8_t* d_pool = nullptr;
    size_t   pool_bytes = 0;

    LayerWeightsGPU* d_layers = nullptr;
    LayerWeightsGPU  h_layers[24];

    // Tied embedding / LM head: [128000, 2048]
    const int8_t* tok_embd_qs = nullptr;
    const half*   tok_embd_d  = nullptr;
    const float*  output_norm = nullptr; // [2048]
    const float*  inv_freq_full = nullptr; // [64] precomputed RoPE inv_freq for FULL layers
    const float*  inv_freq_swa  = nullptr; // [64] precomputed RoPE inv_freq for SWA layers

    std::vector<std::string> vocab;
    std::vector<std::string> merges;
    std::vector<int32_t>     token_types;

    void free_gpu() {
        if (d_pool)   { cudaFree(d_pool);   d_pool = nullptr; }
        if (d_layers) { cudaFree(d_layers); d_layers = nullptr; }
    }
};

namespace gguf {

struct TensorInfo {
    std::string name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t dtype; // 0=F32, 1=F16, 8=Q8_0
    uint64_t offset;
};

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;      // IEEE 754 fp16
    int8_t   qs[32];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

inline uint32_t read_u32(std::ifstream& f) { uint32_t v; f.read((char*)&v, 4); return v; }
inline uint64_t read_u64(std::ifstream& f) { uint64_t v; f.read((char*)&v, 8); return v; }
inline float    read_f32(std::ifstream& f) { float v;    f.read((char*)&v, 4); return v; }
inline std::string read_str(std::ifstream& f) {
    uint64_t n = read_u64(f);
    std::string s(n, '\0');
    if (n > 0) f.read(&s[0], n);
    return s;
}

inline size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: throw std::runtime_error("Unsupported GGUF scalar type");
    }
}

inline void skip_value(std::ifstream& f, uint32_t t) {
    if (t == 8) { read_str(f); return; }
    if (t == 9) {
        uint32_t et = read_u32(f);
        uint64_t cnt = read_u64(f);
        if (et == 8) {
            for (uint64_t i = 0; i < cnt; ++i) read_str(f);
        } else {
            f.seekg(cnt * scalar_size(et), std::ios::cur);
        }
        return;
    }
    f.seekg(scalar_size(t), std::ios::cur);
}

inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

// Unpack raw GGUF Q8_0 rows [M, K] into split arrays: qs[M, K] and d[M, K/32]
inline void unpack_q8_0(const BlockQ8_0* src, int8_t* dst_qs, uint16_t* dst_d, int M, int K) {
    int nb = K / 32;
    for (int r = 0; r < M; ++r) {
        const BlockQ8_0* srow = src + (size_t)r * nb;
        int8_t* qrow = dst_qs + (size_t)r * K;
        uint16_t* drow = dst_d + (size_t)r * nb;
        for (int b = 0; b < nb; ++b) {
            drow[b] = srow[b].d;
            memcpy(qrow + b * 32, srow[b].qs, 32);
        }
    }
}

inline void load_lfm3_gguf(const std::string& path, ModelWeightsGPU& out, bool verbose = true) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open GGUF file: " + path);

    char magic[4];
    f.read(magic, 4);
    if (memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file");
    uint32_t ver = read_u32(f);
    uint64_t n_tensors = read_u64(f);
    uint64_t n_kv = read_u64(f);
    if (verbose) printf("Loading GGUF v%u: %llu tensors, %llu KV pairs from %s\n", ver, n_tensors, n_kv, path.c_str());

    LFM3Config& cfg = out.cfg;
    std::vector<uint32_t> head_count_kv;
    std::vector<uint8_t>  swa_pattern;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = read_str(f);
        uint32_t t = read_u32(f);
        if (key == "lfm3.block_count") cfg.n_layers = (int)read_u32(f);
        else if (key == "lfm3.embedding_length") cfg.hidden_size = (int)read_u32(f);
        else if (key == "lfm3.feed_forward_length") cfg.ffn_size = (int)read_u32(f);
        else if (key == "lfm3.attention.head_count") cfg.n_heads = (int)read_u32(f);
        else if (key == "lfm3.attention.key_length") cfg.head_dim = (int)read_u32(f);
        else if (key == "lfm3.vocab_size") cfg.vocab_size = (int)read_u32(f);
        else if (key == "lfm3.shortconv.l_cache") cfg.shortconv_k = (int)read_u32(f);
        else if (key == "lfm3.attention.sliding_window") cfg.swa_window = (int)read_u32(f);
        else if (key == "lfm3.attention.layer_norm_rms_epsilon") cfg.rms_eps = read_f32(f);
        else if (key == "lfm3.rope.freq_base") cfg.rope_base = read_f32(f);
        else if (key == "lfm3.rope.freq_base_swa") cfg.rope_base_swa = read_f32(f);
        else if (key == "tokenizer.ggml.bos_token_id") cfg.bos_token_id = (int)read_u32(f);
        else if (key == "tokenizer.ggml.eos_token_id") cfg.eos_token_id = (int)read_u32(f);
        else if (key == "lfm3.attention.head_count_kv" && t == 9) {
            uint32_t et = read_u32(f); (void)et;
            uint64_t cnt = read_u64(f);
            head_count_kv.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) head_count_kv[j] = read_u32(f);
        } else if (key == "lfm3.attention.sliding_window_pattern" && t == 9) {
            uint32_t et = read_u32(f); (void)et;
            uint64_t cnt = read_u64(f);
            swa_pattern.resize(cnt);
            f.read((char*)swa_pattern.data(), cnt);
        } else if (key == "tokenizer.ggml.tokens" && t == 9) {
            uint32_t et = read_u32(f); (void)et;
            uint64_t cnt = read_u64(f);
            out.vocab.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) out.vocab[j] = read_str(f);
        } else if (key == "tokenizer.ggml.merges" && t == 9) {
            uint32_t et = read_u32(f); (void)et;
            uint64_t cnt = read_u64(f);
            out.merges.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) out.merges[j] = read_str(f);
        } else if (key == "tokenizer.ggml.token_type" && t == 9) {
            uint32_t et = read_u32(f); (void)et;
            uint64_t cnt = read_u64(f);
            out.token_types.resize(cnt);
            f.read((char*)out.token_types.data(), cnt * sizeof(int32_t));
        } else {
            skip_value(f, t);
        }
    }

    if (cfg.n_layers != 24 || cfg.hidden_size != 2048 || cfg.ffn_size != 7680 || cfg.head_dim != 128) {
        throw std::runtime_error("Unexpected LFM3 dimensions for this specialized kernel!");
    }

    cfg.n_conv_layers = cfg.n_full_layers = cfg.n_swa_layers = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        if (head_count_kv[l] == 0) {
            cfg.layer_type[l] = 0;
            cfg.conv_layer_idx[l] = cfg.n_conv_layers++;
        } else if (swa_pattern[l]) {
            cfg.layer_type[l] = 2;
            cfg.kv_layer_idx[l] = cfg.n_swa_layers++;
            cfg.n_kv_heads = (int)head_count_kv[l];
        } else {
            cfg.layer_type[l] = 1;
            cfg.kv_layer_idx[l] = cfg.n_full_layers++;
            cfg.n_kv_heads = (int)head_count_kv[l];
        }
    }

    std::unordered_map<std::string, TensorInfo> tmap;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti{};
        ti.name = read_str(f);
        ti.n_dims = read_u32(f);
        for (uint32_t d = 0; d < ti.n_dims; ++d) ti.dims[d] = read_u64(f);
        ti.dtype = read_u32(f);
        ti.offset = read_u64(f);
        tmap[ti.name] = ti;
    }

    uint64_t pos = (uint64_t)f.tellg();
    uint64_t data_base = (pos + 31ULL) & ~31ULL;

    auto read_raw = [&](const std::string& name, void* dst, size_t nbytes) {
        auto it = tmap.find(name);
        if (it == tmap.end()) throw std::runtime_error("Missing tensor: " + name);
        f.seekg(data_base + it->second.offset, std::ios::beg);
        f.read((char*)dst, nbytes);
    };

    // Compute exact total GPU pool size
    auto q8_sz = [](int M, int K) -> size_t {
        return align256((size_t)M * K) + align256((size_t)M * (K / 32) * 2);
    };
    auto f32_sz = [](int N) -> size_t {
        return align256((size_t)N * sizeof(float));
    };

    size_t total_pool = 0;
    total_pool += q8_sz(cfg.vocab_size, cfg.hidden_size); // token_embd
    total_pool += f32_sz(cfg.hidden_size);                // output_norm
    total_pool += f32_sz(64) * 2;                         // inv_freq_full, inv_freq_swa
    for (int l = 0; l < 24; ++l) {
        total_pool += f32_sz(2048) * 4;                   // 4 sandwich norms
        total_pool += q8_sz(7680 * 2, 2048);              // fused gate+up
        total_pool += q8_sz(2048, 7680);                  // ffn_down
        if (cfg.layer_type[l] == 0) {
            total_pool += q8_sz(2048 * 3, 2048);          // fused shortconv in_proj (interleaved B,C,X)
            total_pool += f32_sz(2048 * 7);               // conv weights
            total_pool += q8_sz(2048, 2048);              // out_proj
        } else {
            total_pool += q8_sz(3088, 2048);              // fused Q(2048)+K(512)+V(512)+Gate(16)
            total_pool += f32_sz(128) * 2;                // q_norm, k_norm
            total_pool += q8_sz(2048, 2048);              // wo
        }
    }

    if (verbose) {
        printf("LFM3-1.7B: %d layers (%d CONV, %d FULL, %d SWA), pool = %.2f MB\n",
               cfg.n_layers, cfg.n_conv_layers, cfg.n_full_layers, cfg.n_swa_layers,
               total_pool / 1e6);
    }

    // Build entire repacked buffer on host, then single cudaMemcpy H2D!
    std::vector<uint8_t> h_pool(total_pool, 0);
    CUDA_CHECK(cudaMalloc(&out.d_pool, total_pool));
    out.pool_bytes = total_pool;

    size_t cursor = 0;
    auto alloc_f32 = [&](int N, float*& h_ptr, const float*& d_ptr) {
        h_ptr = (float*)(h_pool.data() + cursor);
        d_ptr = (const float*)(out.d_pool + cursor);
        cursor += f32_sz(N);
    };
    auto alloc_q8 = [&](int M, int K, int8_t*& h_qs, uint16_t*& h_d, const int8_t*& d_qs, const half*& d_d) {
        h_qs = (int8_t*)(h_pool.data() + cursor);
        d_qs = (const int8_t*)(out.d_pool + cursor);
        cursor += align256((size_t)M * K);
        h_d  = (uint16_t*)(h_pool.data() + cursor);
        d_d  = (const half*)(out.d_pool + cursor);
        cursor += align256((size_t)M * (K / 32) * 2);
    };

    // Scratch buffer for raw Q8_0 reads (max tensor is token_embd: 128000 * 64 * 34 = 278.5 MB)
    std::vector<BlockQ8_0> raw_buf(128000ULL * 64);

    // 1. Global tensors
    {
        int8_t* h_qs; uint16_t* h_d;
        alloc_q8(cfg.vocab_size, cfg.hidden_size, h_qs, h_d, out.tok_embd_qs, out.tok_embd_d);
        read_raw("token_embd.weight", raw_buf.data(), (size_t)cfg.vocab_size * (cfg.hidden_size / 32) * 34);
        unpack_q8_0(raw_buf.data(), h_qs, h_d, cfg.vocab_size, cfg.hidden_size);

        float* h_onorm;
        alloc_f32(2048, h_onorm, out.output_norm);
        read_raw("output_norm.weight", h_onorm, 2048 * sizeof(float));

        // Precompute RoPE inverse frequencies from rope_freqs.weight + bases
        float rf[64];
        read_raw("rope_freqs.weight", rf, 64 * sizeof(float));
        float *h_if_full, *h_if_swa;
        alloc_f32(64, h_if_full, out.inv_freq_full);
        alloc_f32(64, h_if_swa,  out.inv_freq_swa);
        for (int i = 0; i < 64; ++i) {
            double theta_full = pow((double)cfg.rope_base, -2.0 * i / 128.0);
            h_if_full[i] = (float)(theta_full / (double)rf[i]);
            double theta_swa  = pow((double)cfg.rope_base_swa, -2.0 * i / 128.0);
            h_if_swa[i]  = (float)theta_swa;
        }
    }

    // 2. Per-layer tensors
    std::vector<BlockQ8_0> raw_buf2(7680ULL * 64);
    for (int l = 0; l < 24; ++l) {
        LayerWeightsGPU& L = out.h_layers[l];
        memset(&L, 0, sizeof(L));
        L.type = cfg.layer_type[l];
        L.state_idx = (L.type == 0) ? cfg.conv_layer_idx[l] : cfg.kv_layer_idx[l];
        std::string p = "blk." + std::to_string(l) + ".";

        float* hf;
        alloc_f32(2048, hf, L.attn_norm);      read_raw(p + "attn_norm.weight", hf, 2048 * 4);
        alloc_f32(2048, hf, L.post_attn_norm); read_raw(p + "post_attention_norm.weight", hf, 2048 * 4);
        alloc_f32(2048, hf, L.ffn_norm);       read_raw(p + "ffn_norm.weight", hf, 2048 * 4);
        alloc_f32(2048, hf, L.post_ffw_norm);  read_raw(p + "post_ffw_norm.weight", hf, 2048 * 4);

        // Fused Gate + Up: channel-interleaved [Gate_j, Up_j] for j = 0..7679!
        {
            int8_t* h_qs; uint16_t* h_d;
            alloc_q8(7680 * 2, 2048, h_qs, h_d, L.ffn_gu_qs, L.ffn_gu_d);
            read_raw(p + "ffn_gate.weight", raw_buf.data(),  (size_t)7680 * 64 * 34);
            read_raw(p + "ffn_up.weight",   raw_buf2.data(), (size_t)7680 * 64 * 34);
            for (int j = 0; j < 7680; ++j) {
                unpack_q8_0(raw_buf.data()  + (size_t)j * 64, h_qs + (size_t)(2*j + 0) * 2048, h_d + (size_t)(2*j + 0) * 64, 1, 2048);
                unpack_q8_0(raw_buf2.data() + (size_t)j * 64, h_qs + (size_t)(2*j + 1) * 2048, h_d + (size_t)(2*j + 1) * 64, 1, 2048);
            }
        }
        // FFN Down [2048, 7680]
        {
            int8_t* h_qs; uint16_t* h_d;
            alloc_q8(2048, 7680, h_qs, h_d, L.ffn_down_qs, L.ffn_down_d);
            read_raw(p + "ffn_down.weight", raw_buf.data(), (size_t)2048 * 240 * 34);
            unpack_q8_0(raw_buf.data(), h_qs, h_d, 2048, 7680);
        }

        if (L.type == 0) {
            // CONV layer: interleave in_proj rows [B_j, C_j, X_j] for j = 0..2047!
            int8_t* h_qs; uint16_t* h_d;
            alloc_q8(2048 * 3, 2048, h_qs, h_d, L.conv_in_qs, L.conv_in_d);
            read_raw(p + "shortconv.in_proj.weight", raw_buf.data(), (size_t)6144 * 64 * 34);
            for (int j = 0; j < 2048; ++j) {
                unpack_q8_0(raw_buf.data() + (size_t)(0*2048 + j) * 64, h_qs + (size_t)(3*j + 0) * 2048, h_d + (size_t)(3*j + 0) * 64, 1, 2048);
                unpack_q8_0(raw_buf.data() + (size_t)(1*2048 + j) * 64, h_qs + (size_t)(3*j + 1) * 2048, h_d + (size_t)(3*j + 1) * 64, 1, 2048);
                unpack_q8_0(raw_buf.data() + (size_t)(2*2048 + j) * 64, h_qs + (size_t)(3*j + 2) * 2048, h_d + (size_t)(3*j + 2) * 64, 1, 2048);
            }

            alloc_f32(2048 * 7, hf, L.conv_w);
            read_raw(p + "shortconv.conv.weight", hf, 2048 * 7 * 4);

            alloc_q8(2048, 2048, h_qs, h_d, L.conv_out_qs, L.conv_out_d);
            read_raw(p + "shortconv.out_proj.weight", raw_buf.data(), (size_t)2048 * 64 * 34);
            unpack_q8_0(raw_buf.data(), h_qs, h_d, 2048, 2048);
        } else {
            // ATTN layer: concatenate Q(2048) + K(512) + V(512) + Gate(16) = 3088 rows!
            int8_t* h_qs; uint16_t* h_d;
            alloc_q8(3088, 2048, h_qs, h_d, L.qkvg_qs, L.qkvg_d);
            // Q: rows 0..2047
            read_raw(p + "attn_q.weight", raw_buf.data(), (size_t)2048 * 64 * 34);
            unpack_q8_0(raw_buf.data(), h_qs + 0ULL * 2048, h_d + 0ULL * 64, 2048, 2048);
            // K: rows 2048..2559
            read_raw(p + "attn_k.weight", raw_buf.data(), (size_t)512 * 64 * 34);
            unpack_q8_0(raw_buf.data(), h_qs + 2048ULL * 2048, h_d + 2048ULL * 64, 512, 2048);
            // V: rows 2560..3071
            read_raw(p + "attn_v.weight", raw_buf.data(), (size_t)512 * 64 * 34);
            unpack_q8_0(raw_buf.data(), h_qs + 2560ULL * 2048, h_d + 2560ULL * 64, 512, 2048);
            // Gate: rows 3072..3087
            read_raw(p + "attn_gate.weight", raw_buf.data(), (size_t)16 * 64 * 34);
            unpack_q8_0(raw_buf.data(), h_qs + 3072ULL * 2048, h_d + 3072ULL * 64, 16, 2048);

            alloc_f32(128, hf, L.q_norm); read_raw(p + "attn_q_norm.weight", hf, 128 * 4);
            alloc_f32(128, hf, L.k_norm); read_raw(p + "attn_k_norm.weight", hf, 128 * 4);

            alloc_q8(2048, 2048, h_qs, h_d, L.wo_qs, L.wo_d);
            read_raw(p + "attn_output.weight", raw_buf.data(), (size_t)2048 * 64 * 34);
            unpack_q8_0(raw_buf.data(), h_qs, h_d, 2048, 2048);
        }
    }

    CUDA_CHECK(cudaMemcpy(out.d_pool, h_pool.data(), total_pool, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&out.d_layers, sizeof(out.h_layers)));
    CUDA_CHECK(cudaMemcpy(out.d_layers, out.h_layers, sizeof(out.h_layers), cudaMemcpyHostToDevice));
    if (verbose) printf("Uploaded repacked model to GPU (%.2f MB).\n", total_pool / 1e6);
}

} // namespace gguf
