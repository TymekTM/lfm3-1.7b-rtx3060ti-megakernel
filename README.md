# LFM3-1.7B Custom CUDA Megakernel & High-Context LAN Server (RTX 3060 Ti / Ampere `sm_86`)

Zero-dependency custom CUDA inference engine & drop-in OpenAI / `llama.cpp` LAN HTTP/SSE server purpose-built for **Liquid AI LFM3-1.7B (`Q8_0` GGUF)** on **NVIDIA Ampere (`sm_86`, RTX 3060 Ti 8 GB)**.

Achieves **93.5% of measured STREAM DRAM bandwidth** at `B=1` (**188.8 tok/s** vs `124–141 tok/s` in `llama.cpp`), **2,716 tok/s** at `B=32` short context, **11,644 tok/s** prompt processing (bypassing the GeForce `FP16→FP32` Tensor Core 1/2-rate limiter natively in CUDA), **588,288 tokens** of unified Paged `Q8_0` KV cache in 8 GB VRAM (running `4 × 128K` or `32 × 12K` streams concurrently!), and **token-level JSON Schema constrained decoding** with `<think>...</think>` handoff and auto-closing.

---

## Why `llama.cpp` Left ~55% Bandwidth on the Table (and What This Megakernel Fixes)

`LFM3-1.7B` is a **24-layer hybrid architecture**:
- **13 ShortConv (`k=7`) layers** (`0,1,3,5,7,9,11,13,15,17,19,21,23`)
- **6 Full Attention layers** (`2,6,10,14,18,22`, GQA 16Q/4KV, `head_dim=128`, partial NeoX RoPE 64/128, `freq_base=1e6`)
- **5 SWA-256 Attention layers** (`4,8,12,16,20`, window 256, full NeoX RoPE 128/128, `freq_base=1e4`)
- Sandwich RMSNorm (`attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`), QK-RMSNorm, head-wise sigmoid gate, `hidden=2048`, `ffn=7680` (SwiGLU), tied `128,000` vocab.

Because a 1.7B model executes **~300 tiny kernel launches per token**, WDDM/CUDA launch latency + unaligned `34-byte` `block_q8_0` loads + separate RMSNorm/RoPE/SwiGLU/ShortConv passes bottleneck `llama.cpp` to ~45% memory bandwidth on RTX 3060 Ti.

### Key Architectural Optimizations
1. **Persistent Cooperative Megakernel (`grid = 228` = `38 SMs × 6 blk/SM`, 0 B register spills):**
   - Entire 24-layer forward pass + LM-head + argmax executes inside a **single `cudaLaunchCooperativeKernel`** synchronized via `grid.sync()` — zero host/WDDM launch overhead between layers.
2. **16B-Aligned Split-Scale `Q8_0` Weight Repacking (`src/gguf_loader.hpp`):**
   - Splits `block_q8_0` into coalesced 16-byte `int4` `W_qs` + `half` `W_d`, channel-interleaves `conv_in` (`B,C,X`) and `ffn_gu` (`G,U`), and concatenates `W_qkvg` (`3088 × 2048`).
3. **Ampere INT8 Tensor Core Batched Decode (`src/lfm3_batched.cuh`, `src/lfm3_paged_decode.cuh`):**
   - `B = 1`: half-warp `__dp4a` GEMV (`188.8 tok/s`, **347.2 GB/s** = 93.5% STREAM).
   - `B = 2, 4, 8`: weight-reusing multi-stream `__dp4a`.
   - `B = 16, 32`: coalesced `LDG.E.128` + 4-shuffle 4×4 transpose + unthrottled Ampere INT8 Tensor Core **`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`** (~130 TOPS, no GeForce limiter!) + coalesced SMEM LM-head logits writer.
4. **Unified Paged `Q8_0` KV Cache Pool (`src/paged_kv.cuh`):**
   - Page size `256` tokens, token-contiguous layout `[page][6 full layers][4 kvh][256 tok][128 dims]` = **`6.375 KB/tok`** (`816 MB` per `128K` context!).
   - SWA-256 layers use compact per-slot FP16 ring buffers (`2.62 MB/slot`).
   - Adaptive Split-KV FlashDecoding (`n_splits` up to 56 for `B=1`, up to 8 for `B=32`) saturates all 38 SMs and breaks long-stream stragglers.
   - Auto-sizes KV pool to the WDDM budget minus VRAM held by *all* processes (NVML) minus scratch, so the pool never pushes the GPU into WDDM paging (~434K KV tokens on 8 GB RTX 3060 Ti with ~1.6 GB used by the desktop). Over-committing VRAM made prefill ~20x slower (0.5K vs 10.5K tok/s).
5. **Unthrottled `FP16→FP16` Tensor Core Chunked Prefill (`src/lfm3_prefill.cuh`):**
   - GeForce Ampere throttles `FP16→FP32` Tensor Core (`HMMA.F32`) to 1/2 rate (`32.4 TFLOPS`), while `FP16→FP16` (`HMMA.F16`) runs at full **`64.8 TFLOPS`**.
   - Uses `CUBLAS_COMPUTE_16F` for projections + custom `flash_attn_prefill_paged_q8_tc_kernel` (`mma.m16n8k32` INT8 for `Q@K^T` + per-tile `mma.m16n8k16.f16` accumulated into FP32 `O[]` for `P@V`) — **+46% faster PP without any driver hacks**, matching `llama.cpp` top-1 logprob to `0.0001` (`-1.0021` vs `-1.0022`, 64/64 exact tokens).
6. **Zero-Dependency Fast JSON Schema Constrained Decoder + `<think>` Handoff (`src/json_schema.hpp`):**
   - Byte-level Pushdown Automaton (PDA, ~512 B stack copy, zero heap allocs) + pre-indexed 128K vocab first-byte buckets + lazy logit-sorted verification (checks 1–50 tokens instead of 128,000 on 99% of steps!).
   - Supports `object` (exact `properties` order preserved, no extra properties), `required` + optional fields, `array` (`minItems`/`maxItems`), `string` (`minLength`/`maxLength` in exact Unicode code points, Polish multi-token UTF-8 safe), `integer`, `number`, `boolean`, `null`, `enum` (strings & ints), `$defs`/`$ref`, `anyOf` nullable, and `json_object`.
   - Seamlessly handles `enable_thinking: true` (inactive inside `<think>...</think>`, activates immediately after `</think>`), splits `message.reasoning_content` + `usage.completion_tokens_details.reasoning_tokens`, and auto-closes `</think>` 768 tokens before `max_tokens` (or at explicit `max_thinking_tokens`).

---

## Verified Benchmarks (RTX 3060 Ti 8 GB, Windows 11 WDDM, CUDA 12.8)

### 1. Short-Context Multi-Stream Decode (`lfm3_engine.exe`, stock clocks)
| Batch (`B`) | `llama.cpp` | This Megakernel | Speedup |
|---:|---:|---:|---:|
| **`B = 1`** | `124.1 – 141.5 tok/s` | **`188.8 tok/s`** (`347.2 GB/s`, 93.5% STREAM) | **+36% to +52%** |
| **`B = 2`** | `258.8 tok/s` | **`348.7 tok/s`** (`174.3/str`) | **+35%** |
| **`B = 4`** | `452.2 tok/s` | **`669.0 tok/s`** (`167.2/str`) | **+48%** |
| **`B = 8`** | `766.4 tok/s` | **`1,113.7 tok/s`** (`139.2/str`) | **+45%** |
| **`B = 16`** (INT8 TC) | `941.0 tok/s` | **`1,774.4 tok/s`** (`110.9/str`) | **+89%** |
| **`B = 32`** (INT8 TC) | `~1,050 tok/s` | **`2,715.7 tok/s`** (`84.9/str`) | **~2.5×** |

### 2. High-Context Prompt Processing (`lfm3_server.exe --pp-chunk 4096`)
| Prompt Length | Time | Throughput | Paged Q8_0 KV Used |
|---:|---:|---:|---:|
| **1,020 tok** | `0.10 s` | **`9,982 tok/s`** | `6.4 MB` |
| **4,096 tok** | `0.35 s` | **`11,644 tok/s`** | `25.5 MB` |
| **16,384 tok** | `1.71 s` | **`9,585 tok/s`** | `102.0 MB` |
| **32,768 tok** | `4.10 s` | **`7,988 tok/s`** | `204.0 MB` |
| **65,536 tok** | `12.18 s` | **`5,383 tok/s`** | `408.0 MB` |
| **131,072 tok** | `39.43 s` | **`3,324 tok/s`** | `816.0 MB` |

### 3. High-Context Multi-Stream Decode (`lfm3_server.exe`, 588K KV pool in 8 GB VRAM, +600 MHz GDDR6)
| Config | Total Live KV | Per-Stream | Aggregate Decode |
|---|---:|---:|---:|
| `B = 1 × 8K` | `8K` | `146.2 tok/s` | **`146.2 tok/s`** |
| `B = 1 × 32K` | `32K` | `126.7 tok/s` | **`126.7 tok/s`** |
| `B = 1 × 64K` | `64K` | `105.4 tok/s` | **`105.4 tok/s`** |
| `B = 1 × 128K` | `128K` | `80.4 tok/s` | **`80.4 tok/s`** |
| `B = 1 × 192K` | `192K` | `63.3 tok/s` | **`63.3 tok/s`** |
| `B = 2 × 128K` | `256K` | `54.5 tok/s` | **`109.1 tok/s`** |
| `B = 4 × 128K` | **`512K`** | `32.4 tok/s` | **`129.6 tok/s`** |
| `B = 16 × 24K` | `384K` | `35.0 tok/s` | **`559.3 tok/s`** |
| `B = 32 × 12K` | `384K` | `31.6 tok/s` | **`1,010.9 tok/s`** |

*(Verified in sustained 11+ minute real-world production workload at `B=32` with `<think>` + JSON Schema: **0 errors**, **8,535 tok/s** median steady-state PP during active `B=32`, **311 ms** median TTFT, **1,327 agg tok/s** average decode up to **2,075 agg tok/s**.)*

---

## Build & Run (Windows / CUDA 12.x + MSVC 2022)

### Build LAN Server (`lfm3_server.exe`)
```bat
build.bat
```
Or manually:
```bat
nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math -Isrc src\lfm3_server.cu -o lfm3_server.exe -lcublas -lws2_32
```

### Build Standalone Short-Ctx Megakernel Benchmark (`lfm3_engine.exe`)
```bat
nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math -Isrc src\main.cu -o lfm3_engine.exe
```

### Launch LAN Server
```bat
lfm3_server.exe --model path\to\LFM3-1.7B-Q8_0.gguf --host 0.0.0.0 --port 8080 --pp-chunk 4096
```

CLI flags:
- `--model <path>` — Path to `LFM3-1.7B-Q8_0.gguf`
- `--host <ip>` — Bind address (`0.0.0.0` for LAN)
- `--port <int>` — HTTP port (default `8080`)
- `--kv-mb <int>` — Paged Q8_0 KV pool size in MB (`0` = auto; any value is capped to what fits without WDDM paging, see the startup `VRAM:` log line)
- `--pp-chunk <int>` — Prefill chunk size (default `4096`)
- `--verify` — Verify BPE tokenizer + Tensor-Core Prefill + Paged Decode vs `llama.cpp`
- `--bench-longctx` — Run 4K–128K PP and multi-stream 8K–512K KV decode benchmarks
- `--no-serve` — Exit after `--verify` / `--bench-longctx`

---

## HTTP / OpenAI / `llama.cpp` API Endpoints
- `POST /v1/chat/completions` — OpenAI Chat Completions (streaming SSE & non-streaming), supports `response_format` (`json_schema` / `json_object`), `enable_thinking` & `chat_template_kwargs.enable_thinking`, `max_thinking_tokens` / `thinking_budget` (auto-closes `</think>` 768 tokens before `max_tokens`), `message.reasoning_content`, `usage.completion_tokens_details.reasoning_tokens`
- `POST /v1/completions` — OpenAI raw text completions
- `POST /completion` — `llama.cpp`-compatible raw completions
- `POST /tokenize` & `POST /detokenize` — Native LFM3 GPT-2 byte-level BPE tokenizer
- `GET /v1/models` — Model metadata (`lfm3-1.7b`, `max_context: 262144`)
- `GET /slots` (alias `/metrics`) — Live active streams, queue depth, KV pool usage, decode/PP tok/s
- `GET /health` — Health check (`200 ok` / `503 reloading`)
- Returns HTTP `503 Service Unavailable` with `Retry-After: 2` when queue (`>= 128`) is saturated.

---

## Repository Structure
- `src/gguf_loader.hpp` — Zero-dependency GGUF v3 reader & 16B-aligned Q8_0 repacker
- `src/lfm3_kernels.cuh` — Single-stream (`B=1`) persistent cooperative megakernel
- `src/lfm3_batched.cuh` — Multi-stream (`B=2..32`) INT8 Tensor Core megakernel
- `src/paged_kv.cuh` — Unified Paged Q8_0 KV pool + SWA-256 FP16 ring buffer manager
- `src/lfm3_paged_decode.cuh` — Dynamic-batch Paged Q8_0 decode megakernel (`B=1..32`)
- `src/lfm3_prefill.cuh` — Unthrottled `FP16→FP16` Tensor Core chunked prefill + FlashAttention
- `src/tokenizer.hpp` — Full LFM3 byte-level BPE tokenizer + ChatML template formatter
- `src/json_schema.hpp` — High-speed byte-level JSON Schema PDA constrained decoder
- `src/server.hpp` — Continuous-batching scheduler + Winsock2 HTTP/1.1 + SSE server
- `src/lfm3_server.cu` — Server entrypoint, verification & long-context benchmark CLI
- `src/main.cu` — Standalone short-context megakernel CLI
- `bench_hw.cu`, `profile_stages.cu` — Low-level GPU STREAM & stage profiling tools
- `test_json_schema.py`, `test_think_cap.py`, `test_sse_and_503.py`, `test_highkv_b32.py` — End-to-end validation suites
