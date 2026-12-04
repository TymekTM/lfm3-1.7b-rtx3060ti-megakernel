#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include "gguf_loader.hpp"
#include "paged_kv.cuh"
#include "lfm3_paged_decode.cuh"
#include "lfm3_prefill.cuh"
#include "tokenizer.hpp"
#include "json_schema.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <ctime>
#include <cstring>

#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")

// WDDM residency budget for the DXGI adapter matching this CUDA device (matched by LUID).
// Budget = how much local VRAM the OS lets THIS process keep resident (it already subtracts what
// other processes hold); usage = what this process currently has resident. Exceeding the budget
// makes WDDM demote our allocations to system memory -> PCIe-bound kernels.
static bool query_wddm_vram_budget(const cudaDeviceProp& prop, size_t& budget, size_t& usage) {
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&factory))) return false;
    LUID luid;
    std::memcpy(&luid, prop.luid, sizeof(LUID));
    IDXGIAdapter3* adapter = nullptr;
    bool ok = false;
    if (SUCCEEDED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), (void**)&adapter))) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
        if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            budget = (size_t)info.Budget;
            usage  = (size_t)info.CurrentUsage;
            ok = true;
        }
        adapter->Release();
    }
    factory->Release();
    return ok;
}

// Device-wide VRAM in use by ALL processes (desktop compositor, browsers, wallpaper apps, ...) via NVML.
// Loaded dynamically from the driver's nvml.dll so there is no link-time dependency.
static bool query_nvml_vram_used(size_t& used, size_t& total) {
    struct NvmlMemory { unsigned long long total, free, used; };
    typedef int (*FnInit)();
    typedef int (*FnShutdown)();
    typedef int (*FnByBus)(const char*, void**);
    typedef int (*FnMemInfo)(void*, NvmlMemory*);
    HMODULE h = LoadLibraryA("nvml.dll");
    if (!h) return false;
    auto init     = (FnInit)    GetProcAddress(h, "nvmlInit_v2");
    auto shutdown = (FnShutdown)GetProcAddress(h, "nvmlShutdown");
    auto by_bus   = (FnByBus)   GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2");
    auto mem_info = (FnMemInfo) GetProcAddress(h, "nvmlDeviceGetMemoryInfo");
    bool ok = false;
    if (init && shutdown && by_bus && mem_info && init() == 0) {
        char bus_id[64] = {0};
        void* dev = nullptr;
        NvmlMemory m = {};
        if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), 0) == cudaSuccess &&
            by_bus(bus_id, &dev) == 0 && mem_info(dev, &m) == 0) {
            used = (size_t)m.used;
            total = (size_t)m.total;
            ok = true;
        }
        shutdown();
    }
    FreeLibrary(h);
    return ok;
}

// ============================================================================
// Thread-Safe Timestamped Server Logger
// ============================================================================
inline std::mutex& srv_log_mutex() { static std::mutex m; return m; }

inline void srv_log(const char* level, const char* fmt, ...) {
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_s(&tm_buf, &tt);

    std::lock_guard<std::mutex> lk(srv_log_mutex());
    printf("[%02d:%02d:%02d.%03d] [%s] ", tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec, (int)ms.count(), level);
    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
    printf("\n");
    fflush(stdout);
}

// ============================================================================
// Minimal, Zero-Dependency JSON Parser & Serializer (handles 1MB+ 128K prompts!)
// ============================================================================
namespace minijson {

struct Value {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::vector<std::string> keys; // preserves exact insertion order for JSON Schema properties!
    std::unordered_map<std::string, Value> obj;

    bool has(const std::string& k) const { return type == OBJ && obj.count(k) > 0; }
    const Value& at(const std::string& k) const { static Value nil; auto it = obj.find(k); return it == obj.end() ? nil : it->second; }
    std::string as_str(const std::string& def = "") const { return type == STR ? str : def; }
    double as_num(double def = 0.0) const { return type == NUM ? num : def; }
    int as_int(int def = 0) const { return type == NUM ? (int)num : def; }
    bool as_bool(bool def = false) const { return type == BOOL ? b : def; }
};

struct Parser {
    const std::string& s;
    size_t i = 0;

    void skip_ws() { while (i < s.size() && (s[i]==' '||s[i]=='\t'||s[i]=='\r'||s[i]=='\n')) ++i; }

    std::string parse_str() {
        std::string out;
        if (i >= s.size() || s[i] != '"') return out;
        ++i;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                char c = s[i++];
                if (c == 'n') out.push_back('\n');
                else if (c == 'r') out.push_back('\r');
                else if (c == 't') out.push_back('\t');
                else if (c == '"' || c == '\\' || c == '/') out.push_back(c);
                else if (c == 'b') out.push_back('\b');
                else if (c == 'f') out.push_back('\f');
                else if (c == 'u' && i + 4 <= s.size()) {
                    uint32_t cp = (uint32_t)std::strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                    i += 4;
                    // Handle UTF-16 surrogate pairs (\uD800..\uDBFF + \uDC00..\uDFFF)
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        uint32_t lo = (uint32_t)std::strtoul(s.substr(i + 2, 4).c_str(), nullptr, 16);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            i += 6;
                        }
                    }
                    LFM3Tokenizer::append_utf8(out, cp);
                } else out.push_back(c);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i < s.size() && s[i] == '"') ++i;
        return out;
    }

    Value parse_val() {
        skip_ws();
        Value v;
        if (i >= s.size()) return v;
        char c = s[i];
        if (c == '"') { v.type = Value::STR; v.str = parse_str(); return v; }
        if (c == '{') {
            v.type = Value::OBJ; ++i;
            skip_ws();
            if (i < s.size() && s[i] == '}') { ++i; return v; }
            while (i < s.size()) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (i < s.size() && s[i] == ':') ++i;
                if (v.obj.find(k) == v.obj.end()) v.keys.push_back(k);
                v.obj[std::move(k)] = parse_val();
                skip_ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; break; }
                break;
            }
            return v;
        }
        if (c == '[') {
            v.type = Value::ARR; ++i;
            skip_ws();
            if (i < s.size() && s[i] == ']') { ++i; return v; }
            while (i < s.size()) {
                v.arr.push_back(parse_val());
                skip_ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; break; }
                break;
            }
            return v;
        }
        if (c == 't' && s.compare(i, 4, "true") == 0)  { v.type = Value::BOOL; v.b = true;  i += 4; return v; }
        if (c == 'f' && s.compare(i, 5, "false") == 0) { v.type = Value::BOOL; v.b = false; i += 5; return v; }
        if (c == 'n' && s.compare(i, 4, "null") == 0)  { v.type = Value::NUL;  i += 4; return v; }
        // Number
        size_t start = i;
        if (s[i] == '-') ++i;
        while (i < s.size() && (isdigit((unsigned char)s[i]) || s[i]=='.' || s[i]=='e' || s[i]=='E' || s[i]=='+' || s[i]=='-')) ++i;
        v.type = Value::NUM;
        v.num = std::strtod(s.substr(start, i - start).c_str(), nullptr);
        return v;
    }
};

inline Value parse(const std::string& s) { Parser p{s, 0}; return p.parse_val(); }

inline std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf;
        } else out.push_back((char)c);
    }
    return out;
}

} // namespace minijson

// ============================================================================
// Sampling helper (CPU top-k / top-p / temp / repeat_penalty when temp > 0)
// ============================================================================
struct SamplingParams {
    float temperature    = 0.0f;
    float top_p          = 0.95f;
    int   top_k          = 50;
    float repeat_penalty = 1.0f;
    int   max_tokens          = 512;
    int   max_thinking_tokens = 0; // 0 = auto (max_tokens - 768 reserve for JSON/answer)
    uint64_t seed             = 42;
    std::vector<std::string> stop_strings;
};

inline int sample_from_candidates(
    std::vector<std::pair<float, int>>& cand,
    const SamplingParams& p,
    std::mt19937_64& rng)
{
    int V_c = (int)cand.size();
    if (V_c == 0) return 0;
    if (p.temperature <= 1e-5f || V_c == 1) {
        auto it = std::max_element(cand.begin(), cand.end(),
                                   [](const auto& a, const auto& b) { return a.first < b.first; });
        return it->second;
    }

    int k = (p.top_k > 0) ? std::min(p.top_k, V_c) : std::min(128, V_c);
    if (V_c > k) {
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(k);
    } else {
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    float max_l = cand[0].first;
    float inv_t = 1.0f / p.temperature;
    double sum = 0.0;
    double probs_buf[256];
    std::vector<double> probs_dyn;
    double* probs = probs_buf;
    if (k > 256) { probs_dyn.resize(k); probs = probs_dyn.data(); }
    for (int i = 0; i < k; ++i) {
        probs[i] = exp((double)(cand[i].first - max_l) * inv_t);
        sum += probs[i];
    }
    if (sum <= 0.0) return cand[0].second;
    for (int i = 0; i < k; ++i) probs[i] /= sum;

    double cum = 0.0;
    int keep = k;
    for (int i = 0; i < k; ++i) {
        cum += probs[i];
        if (cum >= (double)p.top_p) { keep = i + 1; break; }
    }
    double norm = 0.0;
    for (int i = 0; i < keep; ++i) norm += probs[i];
    std::uniform_real_distribution<double> dist(0.0, norm);
    double r = dist(rng);
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return cand[i].second;
    }
    return cand[keep - 1].second;
}

inline int sample_logits_cpu(
    std::vector<float>& logits,
    const SamplingParams& p,
    const std::vector<int>& recent_tokens,
    std::mt19937_64& rng,
    std::vector<std::pair<float, int>>& cand,
    const json_schema::SchemaConstraint* constraint = nullptr,
    const json_schema::SchemaTokenIndex* tok_idx = nullptr)
{
    const int V = (int)logits.size();
    if (p.repeat_penalty != 1.0f && !recent_tokens.empty()) {
        int start = std::max(0, (int)recent_tokens.size() - 256);
        for (int i = start; i < (int)recent_tokens.size(); ++i) {
            int id = recent_tokens[i];
            if (id >= 0 && id < V) {
                if (logits[id] > 0.0f) logits[id] /= p.repeat_penalty;
                else                   logits[id] *= p.repeat_penalty;
            }
        }
    }

    // While inside <think>...</think> with an active JSON Schema, block premature EOS so model closes </think>
    if (constraint && constraint->waiting_for_think_end && tok_idx) {
        if (tok_idx->eos_id >= 0 && tok_idx->eos_id < V) logits[tok_idx->eos_id] = -1e30f;
        if (tok_idx->eot_id >= 0 && tok_idx->eot_id < V) logits[tok_idx->eot_id] = -1e30f;
    }

    const bool use_grammar = (constraint && constraint->is_constraining_now() && tok_idx);

    // Single-pass max scan (auto-vectorized, ~25 us over 128K floats)
    float max_l = -1e30f;
    int argmax_id = 0;
    const float* lp = logits.data();
    for (int i = 0; i < V; ++i) {
        if (lp[i] > max_l) { max_l = lp[i]; argmax_id = i; }
    }

    if (!use_grammar) {
        if (p.temperature <= 1e-5f) return argmax_id;
        float cutoff = max_l - 16.0f * p.temperature;
        cand.clear();
        for (int i = 0; i < V; ++i) {
            if (lp[i] >= cutoff) cand.push_back({lp[i], i});
        }
        return cand.empty() ? argmax_id : sample_from_candidates(cand, p, rng);
    }

    // ---- CONSTRAINED DECODING (Lazy Logit-Sorted Verification + First-Byte Bucket Fallback!) ----
    if (p.temperature <= 1e-5f) {
        // 95%+ of steps: top-1 argmax is already schema-valid -> tested 1 token!
        if (constraint->accepts_token(*tok_idx, argmax_id)) return argmax_id;

        // Fast pass: check high-probability tokens within [max_l - 10, max_l]
        cand.clear();
        float cut = max_l - 10.0f;
        for (int i = 0; i < V; ++i) {
            if (lp[i] >= cut) cand.push_back({lp[i], i});
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& kv : cand) {
            if (constraint->accepts_token(*tok_idx, kv.second)) return kv.second;
        }
    } else {
        // Fast pass for temp > 0: check all tokens >= max_l - 16*T
        float eff_t = std::max(p.temperature, 0.05f);
        float cutoff = max_l - 16.0f * eff_t;
        cand.clear();
        float best_valid = -1e30f;
        for (int i = 0; i < V; ++i) {
            if (lp[i] >= cutoff && constraint->accepts_token(*tok_idx, i)) {
                cand.push_back({lp[i], i});
                if (lp[i] > best_valid) best_valid = lp[i];
            }
        }
        if (!cand.empty()) {
            // If best valid token was significantly below unconstrained max_l, widen band once for exactness
            if (best_valid < max_l - 2.0f * eff_t) {
                float cut2 = best_valid - 16.0f * eff_t;
                for (int i = 0; i < V; ++i) {
                    if (lp[i] >= cut2 && lp[i] < cutoff && constraint->accepts_token(*tok_idx, i)) {
                        cand.push_back({lp[i], i});
                    }
                }
            }
            return sample_from_candidates(cand, p, rng);
        }
    }

    // Smart Fallback Scan: inspect ONLY tokens whose first byte is legally accepted by the PDA!
    bool fb[256];
    constraint->compute_allowed_first_bytes(fb);
    cand.clear();
    float best_l = -1e30f;
    int best_id = -1;

    // Check EOS / EOT if PDA is in DONE state
    if (constraint->state.can_finish_eos(constraint->schema)) {
        if (tok_idx->eos_id >= 0 && tok_idx->eos_id < V) {
            float v = lp[tok_idx->eos_id];
            cand.push_back({v, tok_idx->eos_id});
            if (v > best_l) { best_l = v; best_id = tok_idx->eos_id; }
        }
        if (tok_idx->eot_id >= 0 && tok_idx->eot_id < V && tok_idx->eot_id != tok_idx->eos_id) {
            float v = lp[tok_idx->eot_id];
            cand.push_back({v, tok_idx->eot_id});
            if (v > best_l) { best_l = v; best_id = tok_idx->eot_id; }
        }
    }

    for (int b = 0; b < 256; ++b) {
        if (!fb[b]) continue;
        for (int tid : tok_idx->by_first_byte[b]) {
            if (p.temperature <= 1e-5f && lp[tid] <= best_l) continue; // greedy pruning!
            if (constraint->accepts_token(*tok_idx, tid)) {
                if (lp[tid] > best_l) { best_l = lp[tid]; best_id = tid; }
                if (p.temperature > 1e-5f) cand.push_back({lp[tid], tid});
            }
        }
    }
    if (best_id < 0) {
        // Should never happen for valid schema; emit EOS to terminate safely
        return (tok_idx->eos_id >= 0) ? tok_idx->eos_id : argmax_id;
    }
    if (p.temperature <= 1e-5f) return best_id;
    return sample_from_candidates(cand, p, rng);
}

// ============================================================================
// Continuous-Batching GPU Inference Engine & Scheduler
// ============================================================================
struct GenRequest {
    uint64_t id = 0;
    std::string endpoint;
    bool is_stream = false;
    bool enable_thinking = false;
    std::vector<int> prompt_tokens;
    SamplingParams   params;
    json_schema::SchemaConstraint constraint;

    // Stream output queue (GPU thread pushes, HTTP thread pops)
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int> out_tokens;
    bool finished = false;
    std::string finish_reason = "stop";
    std::atomic<bool> cancelled{false};

    // Timing & reasoning stats
    int prompt_n = 0;
    int predicted_n = 0;
    int reasoning_tokens = 0;
    bool seen_think_end = false;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
};

class LFM3ServerEngine {
public:
    ModelWeightsGPU               model;
    LFM3Tokenizer                 tokenizer;
    json_schema::SchemaTokenIndex tok_idx;
    PagedKVManager                kv_mgr;
    PagedDecodeScratchGPU         d_scratch;
    LFM3PrefillEngine             prefill;

    int sm_count = 0;
    int grid_size = 0;
    int pp_chunk_size = 4096;
    double peak_bw_gbs = 0.0;

    // Scheduler state
    struct ActiveSlot {
        int slot_id = -1;
        std::shared_ptr<GenRequest> req;
        bool in_prefill = true;
        int  prefill_pos = 0;
        int  cur_pos = 0;
        int  reserved_prompt_pages = 0;
        int  last_token = 0;
        int  gen_count = 0;
        std::vector<int> generated_tokens;
        std::mt19937_64 rng;
        std::chrono::steady_clock::time_point t_prefill_start;
        std::chrono::steady_clock::time_point t_decode_start;
    };

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::vector<ActiveSlot> active;
    std::atomic<bool> stop_flag{false};
    std::thread worker_thread;

    // Live telemetry
    std::atomic<uint64_t> next_req_id{1};
    std::atomic<int> stat_active_streams{0};
    std::atomic<int> stat_queued_requests{0};
    std::atomic<int> stat_total_kv_tokens{0};
    std::atomic<double> stat_last_decode_tps{0.0};
    std::atomic<double> stat_last_pp_tps{0.0};

    void init(const std::string& model_path, size_t kv_mb = 4500, int pp_chunk = 4096) {
        pp_chunk_size = pp_chunk;
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        sm_count = prop.multiProcessorCount;
        peak_bw_gbs = 2.0 * (double)prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8.0) / 1e9;

        auto t0 = std::chrono::high_resolution_clock::now();
        gguf::load_lfm3_gguf(model_path, model, true);
        tokenizer.init(model.vocab, model.merges, model.token_types,
                       model.cfg.bos_token_id, model.cfg.eos_token_id);
        tok_idx.init(tokenizer);
        auto t1 = std::chrono::high_resolution_clock::now();
        printf("Model + BPE Tokenizer (%zu vocab, %zu merges) ready in %.1f ms\n",
               tokenizer.id_to_token.size(), tokenizer.merge_rank.size(),
               std::chrono::duration<double, std::milli>(t1 - t0).count());

        // Auto-cap KV pool so that model + KV pool + scratch stay INSIDE what is physically free.
        // Under WDDM cudaMemGetInfo() (and the DXGI budget) ignore VRAM held by other processes:
        // the desktop compositor, browsers and wallpaper apps keep 1.5-3 GB resident and touch it every
        // frame. Over-committing makes WDDM page OUR allocations over PCIe on every submission and the
        // multi-kernel Tensor-Core prefill collapses ~20x (10.7K -> 0.5K tok/s on a 6K prompt).
        // Measured on RTX 3060 Ti: fast up to 3200 MB pool, paging at 3664 MB with 1.56 GB desktop usage.
        // => available = DXGI budget - device-wide used (NVML, all processes) - our scratch reserve.
        const size_t MB = 1024ULL * 1024ULL;
        size_t prefill_scratch_mb = ((size_t)pp_chunk_size * (2048 * 4 + (2048 + 2048 + 15360 + 7680) * 2)
                                     + (size_t)15360 * 2048 * 2) / MB;
        // decode scratch (~45 MB incl. 16 MB logits) + cuBLAS workspace/handles + headroom for desktop growth
        size_t reserve_mb = prefill_scratch_mb + 600;
        size_t avail_mb = 0;
        size_t budget = 0, usage = 0, dev_used = 0, dev_total = 0;
        bool have_budget = query_wddm_vram_budget(prop, budget, usage);
        bool have_nvml   = query_nvml_vram_used(dev_used, dev_total);
        if (have_budget && have_nvml) {
            avail_mb = (budget > dev_used) ? (budget - dev_used) / MB : 0;
            printf("VRAM: WDDM budget %.0f MB, in use by all processes %.0f MB (this process %.0f MB) -> %zu MB available\n",
                   budget / (double)MB, dev_used / (double)MB, usage / (double)MB, avail_mb);
        } else if (have_nvml) {
            size_t cap = dev_total * 92 / 100; // WDDM keeps ~8% of local VRAM out of reach
            avail_mb = (cap > dev_used) ? (cap - dev_used) / MB : 0;
            printf("VRAM: %.0f MB total, in use by all processes %.0f MB -> %zu MB available\n",
                   dev_total / (double)MB, dev_used / (double)MB, avail_mb);
        } else if (have_budget) {
            avail_mb = (budget > usage) ? (budget - usage) / MB : 0;
            printf("VRAM: WDDM budget %.0f MB, used by this process %.0f MB -> %zu MB available (other processes unknown!)\n",
                   budget / (double)MB, usage / (double)MB, avail_mb);
        } else {
            size_t free_vram = 0, total_vram = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
            avail_mb = free_vram / MB;
            printf("Free VRAM after model load (cudaMemGetInfo): %zu MB\n", avail_mb);
        }
        size_t safe_max_mb = (avail_mb > reserve_mb + 256) ? (avail_mb - reserve_mb) : 256;
        if (kv_mb == 0 || kv_mb > safe_max_mb) {
            printf("Auto-sizing KV pool to %zu MB (requested %zu MB; reserve %zu MB for scratch) to avoid WDDM paging\n",
                   safe_max_mb, kv_mb, reserve_mb);
            kv_mb = safe_max_mb;
        }
        kv_mgr.init(kv_mb, MAX_SLOTS);
        d_scratch.alloc(MAX_SLOTS);
        prefill.init(pp_chunk_size);

        int max_bpsm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_bpsm, lfm3_paged_decode_megakernel<1, false>, 128, 0));
        grid_size = sm_count * max_bpsm;
        printf("GPU: %s (SMs=%d, PeakBW=%.1f GB/s) | Paged Megakernel grid=%d (%d blks/SM)\n",
               prop.name, sm_count, peak_bw_gbs, grid_size, max_bpsm);
    }

    // Launch Paged Multi-Stream Decode step for arbitrary active_B (1..32)
    template <int B, bool WRITE_LOGITS>
    void launch_paged_decode_t(int active_B, int n_steps = 1, int* d_out_tokens = nullptr) {
        float eps = model.cfg.rms_eps;
        int max_bpsm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_bpsm, lfm3_paged_decode_megakernel<B, WRITE_LOGITS>, 128, 0));
        int bgrid = sm_count * max_bpsm;
        void* args[] = {
            &model.d_layers, &model.tok_embd_qs, &model.tok_embd_d,
            &model.output_norm, &model.inv_freq_full, &model.inv_freq_swa,
            &kv_mgr.gpu, &d_scratch, &active_B, &n_steps, &d_out_tokens, &eps
        };
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            (void*)lfm3_paged_decode_megakernel<B, WRITE_LOGITS>, dim3(bgrid), dim3(128), args, 0, 0));
    }

    void run_paged_decode_dispatch(int active_B, bool write_logits, int n_steps = 1, int* d_out_tokens = nullptr) {
        if (write_logits) {
            if      (active_B <= 1)  launch_paged_decode_t<1,  true>(active_B, n_steps, d_out_tokens);
            else if (active_B <= 2)  launch_paged_decode_t<2,  true>(active_B, n_steps, d_out_tokens);
            else if (active_B <= 4)  launch_paged_decode_t<4,  true>(active_B, n_steps, d_out_tokens);
            else if (active_B <= 8)  launch_paged_decode_t<8,  true>(active_B, n_steps, d_out_tokens);
            else if (active_B <= 16) launch_paged_decode_t<16, true>(active_B, n_steps, d_out_tokens);
            else                     launch_paged_decode_t<32, true>(active_B, n_steps, d_out_tokens);
        } else {
            if      (active_B <= 1)  launch_paged_decode_t<1,  false>(active_B, n_steps, d_out_tokens);
            else if (active_B <= 2)  launch_paged_decode_t<2,  false>(active_B, n_steps, d_out_tokens);
            else if (active_B <= 4)  launch_paged_decode_t<4,  false>(active_B, n_steps, d_out_tokens);
            else if (active_B <= 8)  launch_paged_decode_t<8,  false>(active_B, n_steps, d_out_tokens);
            else if (active_B <= 16) launch_paged_decode_t<16, false>(active_B, n_steps, d_out_tokens);
            else                     launch_paged_decode_t<32, false>(active_B, n_steps, d_out_tokens);
        }
    }

    void start_scheduler() {
        stop_flag = false;
        worker_thread = std::thread([this]() { scheduler_loop(); });
    }

    void stop_scheduler() {
        stop_flag = true;
        q_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(std::shared_ptr<GenRequest> req) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            pending.push_back(std::move(req));
        }
        q_cv.notify_one();
    }

    void scheduler_loop() {
        std::vector<float> h_logits(128000);
        std::vector<std::pair<float, int>> samp_cand;
        samp_cand.reserve(1024);
        int h_slots[MAX_SLOTS], h_toks[MAX_SLOTS], h_pos[MAX_SLOTS];
        auto last_batch_log = std::chrono::steady_clock::now();

        while (!stop_flag) {
            try {
                // 1. Admit pending requests if free slots & reserved KV pages exist
                {
                    std::unique_lock<std::mutex> lk(q_mu);
                    if (active.empty() && pending.empty()) {
                        q_cv.wait(lk, [&]() { return stop_flag || !pending.empty(); });
                        if (stop_flag) break;
                    }
                    // Compute unallocated pages already reserved by currently prefilling slots
                    int unalloc_reserved = 0;
                    for (const auto& a : active) {
                        if (a.in_prefill) {
                            int already = (int)kv_mgr.slot_pages[a.slot_id].size();
                            if (a.reserved_prompt_pages > already) unalloc_reserved += (a.reserved_prompt_pages - already);
                        }
                    }

                    while (!pending.empty() && (int)active.size() < MAX_SLOTS) {
                        auto req = pending.front();
                        if (req->cancelled) { pending.pop_front(); continue; }
                        int need_pages = ((int)req->prompt_tokens.size() + 256 + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
                        int avail_pages = (int)kv_mgr.free_pages.size() - unalloc_reserved;
                        if (need_pages > avail_pages) {
                            break; // wait for running slots to finish and free pages
                        }
                        int sid = kv_mgr.alloc_slot();
                        if (sid < 0) break;
                        pending.pop_front();
                        unalloc_reserved += need_pages;

                        ActiveSlot as;
                        as.slot_id = sid;
                        as.req = req;
                        as.in_prefill = true;
                        as.prefill_pos = 0;
                        as.cur_pos = 0;
                        as.reserved_prompt_pages = need_pages;
                        as.rng.seed(req->params.seed);
                        as.t_prefill_start = std::chrono::steady_clock::now();
                        req->prompt_n = (int)req->prompt_tokens.size();
                        active.push_back(std::move(as));
                    }
                    stat_queued_requests = (int)pending.size();
                }

                // Remove cancelled slots
                for (auto it = active.begin(); it != active.end(); ) {
                    if (it->req->cancelled) {
                        srv_log("CANCEL", "req=#%llu slot=%d prompt=%d gen=%d",
                                (unsigned long long)it->req->id, it->slot_id, it->req->prompt_n, it->gen_count);
                        kv_mgr.free_slot(it->slot_id);
                        it = active.erase(it);
                    } else ++it;
                }

                stat_active_streams = (int)active.size();
                stat_total_kv_tokens = kv_mgr.total_kv_tokens_used();
                if (active.empty()) continue;

                // Count decoding vs prefilling slots
                std::vector<int> dec_indices;
                int prefill_idx = -1;
                for (int i = 0; i < (int)active.size(); ++i) {
                    if (active[i].in_prefill) { if (prefill_idx < 0) prefill_idx = i; }
                    else dec_indices.push_back(i);
                }

                // 2. Run ONE prefill chunk if any slot is in prefill
                if (prefill_idx >= 0) {
                    auto& as = active[prefill_idx];
                    int rem = (int)as.req->prompt_tokens.size() - as.prefill_pos;
                    int chunk_cap = dec_indices.empty() ? pp_chunk_size : std::min(pp_chunk_size, 2048);
                    int T = std::min(rem, chunk_cap);
                    bool is_last = (as.prefill_pos + T == (int)as.req->prompt_tokens.size());

                    if (!kv_mgr.ensure_capacity(as.slot_id, as.prefill_pos + T)) {
                        srv_log("WARN", "req=#%llu slot=%d OOM during prefill at pos=%d/%d -> finishing length",
                                (unsigned long long)as.req->id, as.slot_id, as.prefill_pos, as.req->prompt_n);
                        finish_slot(as, "length");
                    } else {
                        auto tc0 = std::chrono::steady_clock::now();
                        int greedy_tok = prefill.prefill_chunk(
                            model, kv_mgr, as.slot_id,
                            as.req->prompt_tokens.data() + as.prefill_pos,
                            as.prefill_pos, T, is_last, d_scratch.g_logits);
                        if (!is_last) CUDA_CHECK(cudaDeviceSynchronize());
                        auto tc1 = std::chrono::steady_clock::now();
                        double chunk_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                        if (chunk_ms > 0.01) stat_last_pp_tps = T * 1000.0 / chunk_ms;

                        as.prefill_pos += T;
                        kv_mgr.slot_seq_len[as.slot_id] = as.prefill_pos;
                        if (is_last) {
                            as.in_prefill = false;
                            as.cur_pos = (int)as.req->prompt_tokens.size();
                            auto now = std::chrono::steady_clock::now();
                            as.req->prompt_ms = std::chrono::duration<double, std::milli>(now - as.t_prefill_start).count();
                            as.t_decode_start = now;
                            double pp_tps = as.req->prompt_ms > 0.01 ? (as.req->prompt_n * 1000.0 / as.req->prompt_ms) : 0.0;
                            srv_log("PP", "req=#%llu slot=%d %d tok in %.1f ms (%.0f tok/s) | active=%zu queued=%d kv=%d/%d",
                                    (unsigned long long)as.req->id, as.slot_id, as.req->prompt_n, as.req->prompt_ms, pp_tps,
                                    active.size(), stat_queued_requests.load(), kv_mgr.used_pages(), kv_mgr.gpu.num_pages);

                            int tok = greedy_tok;
                            bool need_cpu = (as.req->params.temperature > 1e-5f || as.req->params.repeat_penalty != 1.0f ||
                                             as.req->constraint.active);
                            if (need_cpu) {
                                CUDA_CHECK(cudaMemcpy(h_logits.data(), d_scratch.g_logits, 128000 * sizeof(float), cudaMemcpyDeviceToHost));
                                tok = sample_logits_cpu(h_logits, as.req->params, as.generated_tokens, as.rng, samp_cand,
                                                        &as.req->constraint, &tok_idx);
                            }
                            // Auto-close </think> with 768-token reserve before max_tokens (or explicit max_thinking_tokens)
                            if (as.req->enable_thinking && !as.req->seen_think_end && tok_idx.think_end_id >= 0) {
                                int auto_cap = (as.req->params.max_tokens > 768)
                                               ? (as.req->params.max_tokens - 768)
                                               : (as.req->constraint.active ? std::max(64, as.req->params.max_tokens - 256) : as.req->params.max_tokens);
                                int think_cap = (as.req->params.max_thinking_tokens > 0)
                                                ? std::min(as.req->params.max_thinking_tokens, auto_cap)
                                                : auto_cap;
                                if (as.gen_count + 1 >= think_cap && tok != tok_idx.think_end_id) {
                                    tok = tok_idx.think_end_id;
                                    srv_log("THINK_CAP", "req=#%llu slot=%d forced </think> at gen=%d (max=%d, reserve=%d)",
                                            (unsigned long long)as.req->id, as.slot_id, as.gen_count + 1,
                                            as.req->params.max_tokens, as.req->params.max_tokens - (as.gen_count + 1));
                                }
                            }
                            emit_token(as, tok);
                        }
                    }
                }

                // 3. Run ONE batched multi-stream decode step for ALL decoding slots simultaneously!
                if (!dec_indices.empty()) {
                    std::vector<int> dec_valid;
                    dec_valid.reserve(dec_indices.size());
                    bool need_logits = false;
                    for (int idx : dec_indices) {
                        auto& as = active[idx];
                        if (as.req->finished || as.req->cancelled) continue;
                        if (as.cur_pos + 1 >= MAX_CTX_TOKENS || !kv_mgr.ensure_capacity(as.slot_id, as.cur_pos + 1)) {
                            srv_log("WARN", "req=#%llu slot=%d hit KV/ctx limit at pos=%d -> finishing length",
                                    (unsigned long long)as.req->id, as.slot_id, as.cur_pos);
                            finish_slot(as, "length");
                            continue;
                        }
                        int i = (int)dec_valid.size();
                        h_slots[i] = as.slot_id;
                        h_toks[i]  = as.last_token;
                        h_pos[i]   = as.cur_pos;
                        if (as.req->params.temperature > 1e-5f || as.req->params.repeat_penalty != 1.0f ||
                            as.req->constraint.is_constraining_now()) {
                            need_logits = true;
                        }
                        dec_valid.push_back(idx);
                    }

                    int active_B = (int)dec_valid.size();
                    if (active_B > 0) {
                        for (int i = active_B; i < MAX_SLOTS; ++i) {
                            h_slots[i] = h_slots[0];
                            h_toks[i]  = 0;
                            h_pos[i]   = 0;
                        }

                        CUDA_CHECK(cudaMemcpy(d_scratch.g_slot_ids, h_slots, MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_scratch.g_tokens,   h_toks,  MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_scratch.g_pos,      h_pos,   MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice));

                        auto td0 = std::chrono::steady_clock::now();
                        run_paged_decode_dispatch(active_B, need_logits, 1, nullptr);
                        CUDA_CHECK(cudaMemcpy(h_toks, d_scratch.g_tokens, active_B * sizeof(int), cudaMemcpyDeviceToHost));
                        auto td1 = std::chrono::steady_clock::now();
                        double step_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                        if (step_ms > 0.01) stat_last_decode_tps = active_B * 1000.0 / step_ms;

                        for (int i = 0; i < active_B; ++i) {
                            auto& as = active[dec_valid[i]];
                            if (as.req->finished) continue;
                            as.cur_pos += 1;
                            kv_mgr.slot_seq_len[as.slot_id] = as.cur_pos;

                            int tok = h_toks[i];
                            bool slot_cpu = (as.req->params.temperature > 1e-5f || as.req->params.repeat_penalty != 1.0f ||
                                             as.req->constraint.is_constraining_now());
                            if (!need_logits && as.req->constraint.waiting_for_think_end && tok_idx.is_stop(tok) && tok_idx.think_end_id >= 0) {
                                // Model tried to emit EOS inside <think> at temp=0 -> close </think> cleanly so JSON follows!
                                tok = tok_idx.think_end_id;
                            } else if (need_logits && (slot_cpu || (as.req->constraint.waiting_for_think_end && tok_idx.is_stop(tok)))) {
                                // Ultra-fast greedy + grammar shortcut: if temp==0 & repeat==1 & argmax is accepted, skip 512KB D2H!
                                bool skip_d2h = (as.req->params.temperature <= 1e-5f && as.req->params.repeat_penalty == 1.0f &&
                                                 as.req->constraint.is_constraining_now() && as.req->constraint.accepts_token(tok_idx, tok));
                                if (!skip_d2h) {
                                    CUDA_CHECK(cudaMemcpy(h_logits.data(), d_scratch.g_logits + (size_t)i * 128000,
                                                          128000 * sizeof(float), cudaMemcpyDeviceToHost));
                                    tok = sample_logits_cpu(h_logits, as.req->params, as.generated_tokens, as.rng, samp_cand,
                                                            &as.req->constraint, &tok_idx);
                                }
                            }
                            // Auto-close </think> with 768-token reserve before max_tokens (or explicit max_thinking_tokens)
                            if (as.req->enable_thinking && !as.req->seen_think_end && tok_idx.think_end_id >= 0) {
                                int auto_cap = (as.req->params.max_tokens > 768)
                                               ? (as.req->params.max_tokens - 768)
                                               : (as.req->constraint.active ? std::max(64, as.req->params.max_tokens - 256) : as.req->params.max_tokens);
                                int think_cap = (as.req->params.max_thinking_tokens > 0)
                                                ? std::min(as.req->params.max_thinking_tokens, auto_cap)
                                                : auto_cap;
                                if (as.gen_count + 1 >= think_cap && tok != tok_idx.think_end_id) {
                                    tok = tok_idx.think_end_id;
                                    srv_log("THINK_CAP", "req=#%llu slot=%d forced </think> at gen=%d (max=%d, reserve=%d)",
                                            (unsigned long long)as.req->id, as.slot_id, as.gen_count + 1,
                                            as.req->params.max_tokens, as.req->params.max_tokens - (as.gen_count + 1));
                                }
                            }
                            emit_token(as, tok);
                        }

                        auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration<double>(now - last_batch_log).count() >= 2.0) {
                            last_batch_log = now;
                            double agg_tps = stat_last_decode_tps.load();
                            srv_log("BATCH", "B=%d (active=%zu queued=%d) | %.1f agg tok/s (%.1f/str) | kv=%d/%d tok (%d/%d pg) | cpu_samp=%d",
                                    active_B, active.size(), stat_queued_requests.load(),
                                    agg_tps, agg_tps / active_B,
                                    kv_mgr.total_kv_tokens_used(), kv_mgr.gpu.num_pages * KV_PAGE_SIZE,
                                    kv_mgr.used_pages(), kv_mgr.gpu.num_pages, (int)need_logits);
                        }
                    }
                }

                // Reclaim finished slots immediately
                for (auto it = active.begin(); it != active.end(); ) {
                    if (it->req->finished) {
                        double pp_tps  = it->req->prompt_ms > 0.01 ? (it->req->prompt_n * 1000.0 / it->req->prompt_ms) : 0.0;
                        double dec_tps = it->req->decode_ms > 0.01 ? (it->req->predicted_n * 1000.0 / it->req->decode_ms) : 0.0;
                        srv_log("DONE", "req=#%llu slot=%d reason=%s pp=%d(%.0f t/s) gen=%d(%.1f t/s) | active=%zu kv_pg=%d/%d",
                                (unsigned long long)it->req->id, it->slot_id, it->req->finish_reason.c_str(),
                                it->req->prompt_n, pp_tps, it->req->predicted_n, dec_tps,
                                active.size() - 1, kv_mgr.used_pages() - (int)kv_mgr.slot_pages[it->slot_id].size(), kv_mgr.gpu.num_pages);
                        kv_mgr.free_slot(it->slot_id);
                        it = active.erase(it);
                    } else ++it;
                }
                stat_active_streams = (int)active.size();
                stat_total_kv_tokens = kv_mgr.total_kv_tokens_used();
            } catch (const std::exception& e) {
                srv_log("ERR", "scheduler_loop exception: %s", e.what());
                for (auto& a : active) {
                    finish_slot(a, "error");
                    kv_mgr.free_slot(a.slot_id);
                }
                active.clear();
                stat_active_streams = 0;
                stat_total_kv_tokens = 0;
            }
        }
    }

    void emit_token(ActiveSlot& as, int tok) {
        as.last_token = tok;
        as.gen_count++;
        as.generated_tokens.push_back(tok);

        // Advance JSON Schema PDA & track reasoning tokens
        if (as.req->constraint.active) {
            as.req->constraint.commit_token(tok_idx, tok);
        }
        if (as.req->enable_thinking && !as.req->seen_think_end) {
            as.req->reasoning_tokens++;
            if (tok == tok_idx.think_end_id) {
                as.req->seen_think_end = true;
            }
        }

        bool is_eos = tokenizer.is_stop_token(tok);
        bool hit_max = (as.gen_count >= as.req->params.max_tokens);

        {
            std::lock_guard<std::mutex> lk(as.req->mu);
            if (!is_eos) {
                as.req->out_tokens.push_back(tok);
                as.req->predicted_n = as.gen_count;
            }
            if (is_eos || hit_max) {
                auto now = std::chrono::steady_clock::now();
                as.req->decode_ms = std::chrono::duration<double, std::milli>(now - as.t_decode_start).count();
                as.req->finished = true;
                as.req->finish_reason = is_eos ? "stop" : "length";
            }
        }
        as.req->cv.notify_one();
    }

    void finish_slot(ActiveSlot& as, const std::string& reason) {
        {
            std::lock_guard<std::mutex> lk(as.req->mu);
            auto now = std::chrono::steady_clock::now();
            as.req->decode_ms = std::chrono::duration<double, std::milli>(now - as.t_decode_start).count();
            as.req->finished = true;
            as.req->finish_reason = reason;
        }
        as.req->cv.notify_one();
    }

    void shutdown() {
        stop_scheduler();
        prefill.free_gpu();
        d_scratch.free_gpu();
        kv_mgr.free_gpu();
        model.free_gpu();
    }
};

// ============================================================================
// Native Winsock2 HTTP/1.1 + SSE LAN Server (OpenAI + llama.cpp drop-in!)
// ============================================================================
class LFM3HttpServer {
public:
    static constexpr int MAX_PENDING_QUEUE = 128;

    LFM3ServerEngine& eng;
    SOCKET listen_sock = INVALID_SOCKET;
    std::atomic<bool> running{false};
    std::atomic<bool> shutting_down{false};

    explicit LFM3HttpServer(LFM3ServerEngine& e) : eng(e) {}

    static bool send_all(SOCKET sock, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            int n = send(sock, data + sent, (int)std::min(len - sent, (size_t)65536), 0);
            if (n <= 0) return false;
            sent += (size_t)n;
        }
        return true;
    }

    static bool send_json(SOCKET sock, int code, const std::string& body) {
        const char* reason = "OK";
        if (code == 400) reason = "Bad Request";
        else if (code == 404) reason = "Not Found";
        else if (code == 503) reason = "Service Unavailable";
        else if (code >= 500) reason = "Internal Server Error";
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << reason << "\r\n"
            << "Content-Type: application/json; charset=utf-8\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
        if (code == 503) oss << "Retry-After: 2\r\n";
        oss << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n" << body;
        std::string resp = oss.str();
        return send_all(sock, resp.data(), resp.size());
    }

    static std::string decode_chunked_stream(SOCKET sock, std::string& buf) {
        std::string out;
        char tmp[8192];
        size_t pos = 0;
        while (true) {
            size_t crlf = buf.find("\r\n", pos);
            while (crlf == std::string::npos) {
                int n = recv(sock, tmp, sizeof(tmp), 0);
                if (n <= 0) return out;
                buf.append(tmp, n);
                crlf = buf.find("\r\n", pos);
            }
            size_t chunk_sz = (size_t)std::strtoull(buf.c_str() + pos, nullptr, 16);
            pos = crlf + 2;
            if (chunk_sz == 0) break;
            while (buf.size() < pos + chunk_sz + 2) {
                int n = recv(sock, tmp, sizeof(tmp), 0);
                if (n <= 0) break;
                buf.append(tmp, n);
            }
            size_t avail = (buf.size() > pos) ? std::min(chunk_sz, buf.size() - pos) : 0;
            out.append(buf, pos, avail);
            pos += avail;
            if (pos + 2 <= buf.size() && buf[pos] == '\r' && buf[pos + 1] == '\n') pos += 2;
        }
        return out;
    }

    static std::string extract_msg_content(const minijson::Value& cv) {
        if (cv.type == minijson::Value::STR) return cv.str;
        if (cv.type == minijson::Value::ARR) {
            std::string out;
            for (const auto& part : cv.arr) {
                if (part.type == minijson::Value::STR) {
                    if (!out.empty()) out.push_back('\n');
                    out += part.str;
                } else if (part.type == minijson::Value::OBJ && part.has("text")) {
                    if (!out.empty()) out.push_back('\n');
                    out += part.at("text").as_str();
                }
            }
            return out;
        }
        return "";
    }

    static bool send_sse_headers(SOCKET sock) {
        const char* hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        return send_all(sock, hdr, strlen(hdr));
    }

    // Check UTF-8 completeness so SSE chunks never split multi-byte Polish chars!
    static size_t valid_utf8_prefix_len(const std::string& s) {
        size_t n = s.size();
        if (n == 0) return 0;
        // Walk back up to 3 bytes to check if tail is an incomplete UTF-8 sequence
        size_t i = n;
        while (i > 0 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) --i;
        if (i == 0) return n; // invalid/continuation only, flush
        unsigned char lead = (unsigned char)s[i - 1];
        size_t expected = 1;
        if ((lead & 0x80) == 0) expected = 1;
        else if ((lead & 0xE0) == 0xC0) expected = 2;
        else if ((lead & 0xF0) == 0xE0) expected = 3;
        else if ((lead & 0xF8) == 0xF0) expected = 4;
        size_t have = n - (i - 1);
        return (have >= expected) ? n : (i - 1);
    }

    static void print_lan_ips(int port) {
        char hostname[256] = {};
        if (gethostname(hostname, sizeof(hostname)) == 0) {
            addrinfo hints{}, *res = nullptr;
            hints.ai_family = AF_INET;
            hints.ai_socktype = SOCK_STREAM;
            if (getaddrinfo(hostname, nullptr, &hints, &res) == 0) {
                for (addrinfo* p = res; p; p = p->ai_next) {
                    char ip[INET_ADDRSTRLEN] = {};
                    sockaddr_in* sin = (sockaddr_in*)p->ai_addr;
                    inet_ntop(AF_INET, &sin->sin_addr, ip, sizeof(ip));
                    printf("  LAN endpoint: http://%s:%d/v1\n", ip, port);
                }
                freeaddrinfo(res);
            }
        }
    }

    void handle_client(SOCKET sock) {
        try {
            handle_client_inner(sock);
        } catch (const std::exception& e) {
            srv_log("ERR", "handle_client exception: %s", e.what());
            send_json(sock, 500, "{\"error\":{\"message\":\"" + minijson::escape(e.what()) + "\",\"type\":\"server_error\"}}");
        } catch (...) {
            srv_log("ERR", "handle_client unknown exception");
            send_json(sock, 500, "{\"error\":{\"message\":\"Internal server error\",\"type\":\"server_error\"}}");
        }
        closesocket(sock);
    }

    void handle_client_inner(SOCKET sock) {
        int flag = 1;
        setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, (const char*)&flag, sizeof(flag));
        DWORD timeout_ms = 600000; // 10 min timeout for huge 128K-256K prompts
        setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeout_ms, sizeof(timeout_ms));

        // Read HTTP headers
        std::string raw;
        raw.reserve(4096);
        char buf[8192];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos) {
            int n = recv(sock, buf, sizeof(buf), 0);
            if (n <= 0) return;
            raw.append(buf, n);
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 65536 && hdr_end == std::string::npos) return;
        }

        std::string hdrs = raw.substr(0, hdr_end);
        std::string body = raw.substr(hdr_end + 4);

        // Parse request line
        size_t sp1 = hdrs.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? hdrs.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) return;
        std::string method = hdrs.substr(0, sp1);
        std::string path   = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qm = path.find('?');
        if (qm != std::string::npos) path = path.substr(0, qm);

        // Parse Content-Length or Transfer-Encoding: chunked (case-insensitive)
        std::string hdrs_low = hdrs;
        std::transform(hdrs_low.begin(), hdrs_low.end(), hdrs_low.begin(), [](unsigned char c){ return (char)tolower(c); });
        bool is_chunked = (hdrs_low.find("transfer-encoding:") != std::string::npos &&
                           hdrs_low.find("chunked") != std::string::npos);
        if (is_chunked) {
            body = decode_chunked_stream(sock, body);
        } else {
            size_t content_len = 0;
            size_t cl_pos = hdrs_low.find("content-length:");
            if (cl_pos != std::string::npos) {
                content_len = (size_t)std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10);
            }
            while (body.size() < content_len) {
                int n = recv(sock, buf, sizeof(buf), 0);
                if (n <= 0) break;
                body.append(buf, n);
            }
            if (body.size() > content_len && content_len > 0) body.resize(content_len);
        }

        // CORS preflight
        if (method == "OPTIONS") {
            send_json(sock, 200, "{}");
            return;
        }

        if (method == "GET" && path == "/health") {
            if (shutting_down.load()) {
                send_json(sock, 503, "{\"status\":\"reloading\"}");
            } else {
                send_json(sock, 200, "{\"status\":\"ok\"}");
            }
            return;
        }

        if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            std::string resp =
                "{\"object\":\"list\",\"data\":[{\"id\":\"lfm3-1.7b\",\"object\":\"model\","
                "\"owned_by\":\"liquid-ai\",\"max_context\":262144}]}";
            send_json(sock, 200, resp);
            return;
        }

        if (method == "GET" && (path == "/slots" || path == "/metrics")) {
            char j[640];
            snprintf(j, sizeof(j),
                "{\"active_streams\":%d,\"queued_requests\":%d,\"max_slots\":%d,\"kv_tokens_used\":%d,\"kv_tokens_capacity\":%d,"
                "\"kv_pages_used\":%d,\"kv_pages_total\":%d,\"last_decode_tps\":%.1f,\"last_pp_tps\":%.1f}",
                eng.stat_active_streams.load(), eng.stat_queued_requests.load(), MAX_SLOTS,
                eng.stat_total_kv_tokens.load(), eng.kv_mgr.gpu.num_pages * KV_PAGE_SIZE,
                eng.kv_mgr.used_pages(), eng.kv_mgr.gpu.num_pages,
                eng.stat_last_decode_tps.load(), eng.stat_last_pp_tps.load());
            send_json(sock, 200, j);
            return;
        }

        if (method == "POST" && path == "/tokenize") {
            auto j = minijson::parse(body);
            std::string content = j.at("content").as_str();
            bool add_special = j.at("add_special").as_bool(false);
            auto ids = eng.tokenizer.encode(content, add_special);
            std::ostringstream oss;
            oss << "{\"tokens\":[";
            for (size_t k = 0; k < ids.size(); ++k) { if (k) oss << ","; oss << ids[k]; }
            oss << "]}";
            send_json(sock, 200, oss.str());
            return;
        }

        if (method == "POST" && path == "/detokenize") {
            auto j = minijson::parse(body);
            std::vector<int> ids;
            for (const auto& x : j.at("tokens").arr) ids.push_back(x.as_int());
            std::string text = eng.tokenizer.decode(ids);
            send_json(sock, 200, "{\"content\":\"" + minijson::escape(text) + "\"}");
            return;
        }

        bool is_chat   = (method == "POST" && path == "/v1/chat/completions");
        bool is_oai_cm = (method == "POST" && path == "/v1/completions");
        bool is_llama  = (method == "POST" && path == "/completion");

        if (is_chat || is_oai_cm || is_llama) {
            // Return HTTP 503 if server is reloading or queue is saturated (client retries cleanly!)
            if (shutting_down.load() || eng.stat_queued_requests.load() >= MAX_PENDING_QUEUE) {
                srv_log("503", "%s %s rejected (shutting_down=%d queued=%d)",
                        method.c_str(), path.c_str(), (int)shutting_down.load(), eng.stat_queued_requests.load());
                send_json(sock, 503, "{\"error\":{\"message\":\"Server busy or reloading\",\"type\":\"server_busy\"}}");
                return;
            }

            auto j = minijson::parse(body);
            auto req = std::make_shared<GenRequest>();
            req->id = eng.next_req_id.fetch_add(1);
            req->endpoint = path;

            // Parse enable_thinking (top-level OR chat_template_kwargs.enable_thinking)
            bool thinking = false;
            if (j.has("enable_thinking")) {
                thinking = j.at("enable_thinking").as_bool(false);
            } else if (j.has("chat_template_kwargs") && j.at("chat_template_kwargs").has("enable_thinking")) {
                thinking = j.at("chat_template_kwargs").at("enable_thinking").as_bool(false);
            }
            req->enable_thinking = thinking;

            // Build prompt tokens
            if (is_chat) {
                std::vector<ChatMessage> msgs;
                for (const auto& m : j.at("messages").arr) {
                    msgs.push_back({m.at("role").as_str("user"), extract_msg_content(m.at("content"))});
                }
                std::string formatted = eng.tokenizer.format_chat(msgs, thinking);
                req->prompt_tokens = eng.tokenizer.encode(formatted, false);
            } else {
                std::string prompt = j.at("prompt").as_str();
                req->prompt_tokens = eng.tokenizer.encode(prompt, false);
            }
            if (req->prompt_tokens.empty()) req->prompt_tokens.push_back(eng.tokenizer.bos_id);

            // Check hard KV capacity so huge prompts return HTTP 400 instead of starving the queue forever
            int max_pool_toks = eng.kv_mgr.gpu.num_pages * KV_PAGE_SIZE;
            if ((int)req->prompt_tokens.size() + 256 > std::min(max_pool_toks, MAX_CTX_TOKENS)) {
                srv_log("400", "req=#%llu prompt_tok=%zu exceeds KV capacity (%d)",
                        (unsigned long long)req->id, req->prompt_tokens.size(), std::min(max_pool_toks, MAX_CTX_TOKENS));
                send_json(sock, 400, "{\"error\":{\"message\":\"Prompt exceeds server KV cache capacity\",\"type\":\"invalid_request_error\"}}");
                return;
            }

            // Parse response_format (json_schema / json_object)
            std::string schema_mode = "none";
            if (j.has("response_format") && j.at("response_format").type == minijson::Value::OBJ) {
                const auto& rf = j.at("response_format");
                std::string rtype = rf.at("type").as_str();
                if (rtype == "json_schema") {
                    const minijson::Value* schema_v = nullptr;
                    if (rf.has("json_schema") && rf.at("json_schema").has("schema")) {
                        schema_v = &rf.at("json_schema").at("schema");
                    } else if (rf.has("schema")) {
                        schema_v = &rf.at("schema");
                    }
                    if (!schema_v) {
                        srv_log("400", "req=#%llu response_format json_schema missing schema", (unsigned long long)req->id);
                        send_json(sock, 400, "{\"error\":{\"message\":\"response_format.json_schema.schema is required\",\"type\":\"invalid_request_error\"}}");
                        return;
                    }
                    auto compiled = json_schema::JsonSchema::compile(*schema_v);
                    if (!compiled.valid) {
                        srv_log("400", "req=#%llu invalid json_schema: %s", (unsigned long long)req->id, compiled.error.c_str());
                        send_json(sock, 400, "{\"error\":{\"message\":\"Invalid json_schema: " + minijson::escape(compiled.error) + "\",\"type\":\"invalid_request_error\"}}");
                        return;
                    }
                    req->constraint.init_schema(std::move(compiled), thinking);
                    schema_mode = "json_schema";
                } else if (rtype == "json_object") {
                    req->constraint.init_schema(json_schema::JsonSchema::make_any_object(), thinking);
                    schema_mode = "json_object";
                }
            }

            req->params.temperature    = (float)j.at("temperature").as_num(is_chat ? 0.1 : 0.0);
            req->params.top_p          = (float)j.at("top_p").as_num(0.95);
            req->params.top_k          = j.at("top_k").as_int(50);
            req->params.repeat_penalty = (float)j.at("repeat_penalty").as_num(j.at("repetition_penalty").as_num(1.0));
            int req_max = j.has("max_tokens") ? j.at("max_tokens").as_int(512)
                        : (j.has("max_completion_tokens") ? j.at("max_completion_tokens").as_int(512)
                        : j.at("n_predict").as_int(512));
            req->params.max_tokens     = (req_max > 0) ? req_max : 512;
            int req_think_cap = j.has("max_thinking_tokens") ? j.at("max_thinking_tokens").as_int(0)
                              : (j.has("thinking_budget") ? j.at("thinking_budget").as_int(0) : 0);
            req->params.max_thinking_tokens = (req_think_cap > 0) ? req_think_cap : 0;
            req->params.seed           = (uint64_t)j.at("seed").as_num(42);
            if (j.has("stop")) {
                if (j.at("stop").type == minijson::Value::STR) req->params.stop_strings.push_back(j.at("stop").str);
                else if (j.at("stop").type == minijson::Value::ARR) {
                    for (const auto& x : j.at("stop").arr) if (x.type == minijson::Value::STR) req->params.stop_strings.push_back(x.str);
                }
            }
            bool stream = j.at("stream").as_bool(false);
            req->is_stream = stream;

            srv_log("REQ", "#%llu %s %s stream=%d think=%d fmt=%s pp=%zu max=%d temp=%.2f | active=%d queued=%d",
                    (unsigned long long)req->id, method.c_str(), path.c_str(), (int)stream, (int)thinking,
                    schema_mode.c_str(), req->prompt_tokens.size(), req->params.max_tokens, req->params.temperature,
                    eng.stat_active_streams.load(), eng.stat_queued_requests.load());

            eng.submit(req);
            long long created_ts = (long long)std::time(nullptr);

            if (stream) {
                send_sse_headers(sock);
                std::string utf8_buf;
                std::string full_text;
                bool ok = true;
                bool in_think = thinking;
                bool strip_post_think_nl = false;
                size_t max_stop_len = 0;
                for (const auto& ss : req->params.stop_strings) max_stop_len = std::max(max_stop_len, ss.size());

                auto emit_sse_piece = [&](const std::string& piece, bool is_reasoning) -> bool {
                    if (piece.empty()) return true;
                    std::string chunk;
                    if (is_chat) {
                        const char* field = is_reasoning ? "reasoning_content" : "content";
                        chunk = "data: {\"id\":\"chatcmpl-lfm3\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts) +
                                ",\"model\":\"lfm3-1.7b\",\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" +
                                minijson::escape(piece) + "\"},\"finish_reason\":null}]}\n\n";
                    } else if (is_oai_cm) {
                        chunk = "data: {\"id\":\"cmpl-lfm3\",\"object\":\"text_completion\",\"created\":" + std::to_string(created_ts) +
                                ",\"model\":\"lfm3-1.7b\",\"choices\":[{\"index\":0,\"text\":\"" +
                                minijson::escape(piece) + "\",\"finish_reason\":null}]}\n\n";
                    } else {
                        chunk = "data: {\"content\":\"" + minijson::escape(piece) + "\",\"stop\":false}\n\n";
                    }
                    return send_all(sock, chunk.data(), chunk.size());
                };

                while (ok) {
                    std::vector<int> batch_toks;
                    bool done = false;
                    std::string reason;
                    {
                        std::unique_lock<std::mutex> lk(req->mu);
                        req->cv.wait(lk, [&]() { return !req->out_tokens.empty() || req->finished; });
                        while (!req->out_tokens.empty()) { batch_toks.push_back(req->out_tokens.front()); req->out_tokens.pop_front(); }
                        done = req->finished;
                        reason = req->finish_reason;
                    }

                    bool hit_stop_str = false;
                    for (int tid : batch_toks) {
                        if (is_chat && in_think && tid == eng.tok_idx.think_end_id) {
                            // Flush any buffered reasoning before switching to content
                            if (!utf8_buf.empty()) {
                                if (!emit_sse_piece(utf8_buf, true)) { req->cancelled = true; ok = false; break; }
                                utf8_buf.clear();
                            }
                            in_think = false;
                            strip_post_think_nl = true;
                            continue;
                        }
                        std::string s = eng.tokenizer.decode_token(tid);
                        if (strip_post_think_nl) {
                            strip_post_think_nl = false;
                            if (s == "\n") continue;
                            if (!s.empty() && s[0] == '\n') s.erase(0, 1);
                        }
                        utf8_buf += s;
                    }
                    if (!ok) break;

                    // Check stop strings inside utf8_buf (buffer tail so stop strings never leak!)
                    if (!in_think && max_stop_len > 0) {
                        for (const auto& ss : req->params.stop_strings) {
                            if (ss.empty()) continue;
                            size_t p = utf8_buf.find(ss);
                            if (p != std::string::npos) {
                                std::string before = utf8_buf.substr(0, p);
                                utf8_buf.clear();
                                if (!before.empty()) emit_sse_piece(before, false);
                                hit_stop_str = true;
                                req->cancelled = true;
                                reason = "stop";
                                break;
                            }
                        }
                    }

                    if (!hit_stop_str) {
                        size_t hold = (!done && !in_think && max_stop_len > 1) ? (max_stop_len - 1) : 0;
                        size_t avail = (utf8_buf.size() > hold) ? (utf8_buf.size() - hold) : 0;
                        size_t flush_n = done ? utf8_buf.size() : valid_utf8_prefix_len(utf8_buf.substr(0, avail));
                        if (flush_n > 0) {
                            std::string piece = utf8_buf.substr(0, flush_n);
                            utf8_buf.erase(0, flush_n);
                            full_text += piece;
                            if (!emit_sse_piece(piece, is_chat && in_think)) { req->cancelled = true; ok = false; break; }
                        }
                    }

                    if (done || hit_stop_str) {
                        if (reason.empty()) reason = hit_stop_str ? "stop" : "stop";
                        if (is_chat) {
                            std::string fin = "data: {\"id\":\"chatcmpl-lfm3\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                              std::to_string(created_ts) + ",\"model\":\"lfm3-1.7b\","
                                              "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + reason + "\"}]}\n\ndata: [DONE]\n\n";
                            send_all(sock, fin.data(), fin.size());
                        } else if (is_oai_cm) {
                            std::string fin = "data: {\"id\":\"cmpl-lfm3\",\"object\":\"text_completion\",\"created\":" +
                                              std::to_string(created_ts) + ",\"model\":\"lfm3-1.7b\","
                                              "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + reason + "\"}]}\n\ndata: [DONE]\n\n";
                            send_all(sock, fin.data(), fin.size());
                        } else {
                            char fin[256];
                            snprintf(fin, sizeof(fin),
                                "data: {\"content\":\"\",\"stop\":true,\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,"
                                "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f}}\n\n",
                                req->prompt_n, req->prompt_ms, req->predicted_n, req->decode_ms,
                                req->decode_ms > 0.01 ? (req->predicted_n * 1000.0 / req->decode_ms) : 0.0);
                            send_all(sock, fin, strlen(fin));
                        }
                        break;
                    }
                }
            } else {
                // Non-streaming: wait until finished
                std::vector<int> all_toks;
                std::string reason;
                while (true) {
                    std::unique_lock<std::mutex> lk(req->mu);
                    req->cv.wait(lk, [&]() { return !req->out_tokens.empty() || req->finished; });
                    while (!req->out_tokens.empty()) {
                        all_toks.push_back(req->out_tokens.front());
                        req->out_tokens.pop_front();
                    }
                    if (req->finished) { reason = req->finish_reason; break; }
                }

                std::string reasoning_text;
                std::string content_text;
                if (is_chat && thinking) {
                    bool after_think = false;
                    bool strip_nl = false;
                    for (int tid : all_toks) {
                        if (!after_think && tid == eng.tok_idx.think_end_id) {
                            after_think = true;
                            strip_nl = true;
                            continue;
                        }
                        std::string s = eng.tokenizer.decode_token(tid);
                        if (!after_think) {
                            reasoning_text += s;
                        } else {
                            if (strip_nl) {
                                strip_nl = false;
                                if (s == "\n") continue;
                                if (!s.empty() && s[0] == '\n') s.erase(0, 1);
                            }
                            content_text += s;
                        }
                    }
                    // Fallback if </think> appeared as literal text
                    if (!after_think) {
                        size_t tp = reasoning_text.find("</think>");
                        if (tp != std::string::npos) {
                            content_text = reasoning_text.substr(tp + 8);
                            reasoning_text.resize(tp);
                            if (!content_text.empty() && content_text[0] == '\n') content_text.erase(0, 1);
                        }
                    }
                } else {
                    for (int tid : all_toks) content_text += eng.tokenizer.decode_token(tid);
                }

                for (const auto& ss : req->params.stop_strings) {
                    size_t p = content_text.find(ss);
                    if (!ss.empty() && p != std::string::npos) { content_text.resize(p); reason = "stop"; }
                }
                double pp_tps  = req->prompt_ms > 0.01 ? (req->prompt_n * 1000.0 / req->prompt_ms) : 0.0;
                double dec_tps = req->decode_ms > 0.01 ? (req->predicted_n * 1000.0 / req->decode_ms) : 0.0;

                std::ostringstream oss;
                if (is_chat) {
                    oss << "{\"id\":\"chatcmpl-lfm3\",\"object\":\"chat.completion\",\"created\":" << created_ts
                        << ",\"model\":\"lfm3-1.7b\","
                        << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" << minijson::escape(content_text) << "\"";
                    if (thinking) {
                        oss << ",\"reasoning_content\":\"" << minijson::escape(reasoning_text) << "\"";
                    }
                    oss << "},\"finish_reason\":\"" << reason << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << req->prompt_n << ",\"completion_tokens\":" << req->predicted_n
                        << ",\"total_tokens\":" << (req->prompt_n + req->predicted_n)
                        << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << req->reasoning_tokens << "}},"
                        << "\"timings\":{\"prompt_n\":" << req->prompt_n << ",\"prompt_ms\":" << req->prompt_ms
                        << ",\"prompt_per_second\":" << pp_tps << ",\"predicted_n\":" << req->predicted_n
                        << ",\"predicted_ms\":" << req->decode_ms << ",\"predicted_per_second\":" << dec_tps << "}}";
                } else if (is_oai_cm) {
                    oss << "{\"id\":\"cmpl-lfm3\",\"object\":\"text_completion\",\"created\":" << created_ts
                        << ",\"model\":\"lfm3-1.7b\","
                        << "\"choices\":[{\"index\":0,\"text\":\"" << minijson::escape(content_text)
                        << "\",\"finish_reason\":\"" << reason << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << req->prompt_n << ",\"completion_tokens\":" << req->predicted_n
                        << ",\"total_tokens\":" << (req->prompt_n + req->predicted_n) << "}}";
                } else {
                    oss << "{\"content\":\"" << minijson::escape(content_text) << "\",\"stop\":true,"
                        << "\"timings\":{\"prompt_n\":" << req->prompt_n << ",\"prompt_ms\":" << req->prompt_ms
                        << ",\"prompt_per_second\":" << pp_tps << ",\"predicted_n\":" << req->predicted_n
                        << ",\"predicted_ms\":" << req->decode_ms << ",\"predicted_per_second\":" << dec_tps << "}}";
                }
                send_json(sock, 200, oss.str());
            }
            return;
        }

        srv_log("404", "%s %s", method.c_str(), path.c_str());
        send_json(sock, 404, "{\"error\":\"Not found\"}");
    }

    void serve(const std::string& host, int port) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");

        listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listen_sock == INVALID_SOCKET) throw std::runtime_error("socket() failed");

        int opt = 1;
        setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons((u_short)port);
        if (host == "0.0.0.0" || host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
        else inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

        if (bind(listen_sock, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
            closesocket(listen_sock);
            throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port));
        }
        if (listen(listen_sock, SOMAXCONN) == SOCKET_ERROR) {
            closesocket(listen_sock);
            throw std::runtime_error("listen() failed");
        }

        eng.start_scheduler();
        running = true;

        printf("\n====================================================================\n");
        printf(" LFM3-1.7B Custom CUDA Server listening on http://%s:%d\n", host.c_str(), port);
        if (host == "0.0.0.0") print_lan_ips(port);
        printf(" Endpoints: /v1/chat/completions, /v1/completions, /completion,\n");
        printf("            /v1/models, /tokenize, /detokenize, /slots, /health\n");
        printf("====================================================================\n\n");
        fflush(stdout);

        while (running) {
            sockaddr_in caddr{};
            int clen = sizeof(caddr);
            SOCKET csock = accept(listen_sock, (sockaddr*)&caddr, &clen);
            if (csock == INVALID_SOCKET) {
                if (!running) break;
                continue;
            }
            std::thread([this, csock]() { handle_client(csock); }).detach();
        }

        closesocket(listen_sock);
        eng.stop_scheduler();
        WSACleanup();
    }
};
