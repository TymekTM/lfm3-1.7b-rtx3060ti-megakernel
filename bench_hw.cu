#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

namespace cg = cooperative_groups;

#define CUDA_CHECK(x) do { \
    cudaError_t err = (x); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// 1. Pure STREAM read bandwidth (128-bit vectorized loads)
__global__ void stream_read_kernel(const int4* __restrict__ src, float* __restrict__ out, size_t n_vec) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    int acc = 0;
    for (size_t i = idx; i < n_vec; i += stride) {
        int4 v = __ldg(src + i);
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 0x7fffffff) out[blockIdx.x] = (float)acc;
}

// 2. Cooperative grid.sync() latency test
__global__ void coop_sync_bench(int iters, int* dummy) {
    cg::grid_group grid = cg::this_grid();
    for (int i = 0; i < iters; ++i) {
        grid.sync();
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) *dummy = iters;
}

// 3. Tiny empty kernel for CUDA Graph gap latency
__global__ void empty_kernel(int* dummy) {
    if (threadIdx.x == 0 && blockIdx.x == 0) (*dummy)++;
}

// 4. Repacked Q8_0 GEMV (Layout A: qs is [M, K] row-major int8, scales is [M, K/32] half)
// Each warp computes 1 output row (or 2 rows) using __dp4a with Q8_1 quantized x in shared memory
// Wait: let's test BOTH:
//   (A) Q8_0 weights * FP32 x (dequant in registers -> FMA)
//   (B) Q8_0 weights * Q8_1 x (__dp4a int8x4!)
//   (C) Striped / K-tile layout for maximum coalescing on small M!

// Test B1: 1 warp per row, K-stride = 32*16 = 512 per iter, int4 loads (16 int8s per thread)
// Wait: 32 threads * 16 bytes = 512 bytes = 16 Q8_0 blocks!
// If 2 threads share 1 Q8_0 block (each thread loads 16 int8s = int4 = half a block of 32):
// Thread lane 0..31: blk = lane >> 1 (0..15), half_blk = lane & 1 (0 or 1).
// Each thread reads 16 consecutive int8s (128-bit LDG.E.128!) -> 32 threads read 512 consecutive bytes (100% coalesced!!).
// Scale for that half-block is scales[row * (K/32) + base_blk + (lane >> 1)]!
// For x_q8 (int8[K]) and x_scale (float[K/32]) in smem:
// Each thread loads int4 from smem_x_q8 -> 4x __dp4a -> multiply by (w_scale * x_scale) -> accumulate!
template <int WARPS_PER_BLOCK, int ROWS_PER_WARP>
__global__ void gemv_q8_dp4a_kernel(
    const int8_t* __restrict__ W_qs,     // [M, K] 16-byte aligned
    const half*   __restrict__ W_d,      // [M, K/32]
    const int8_t* __restrict__ X_qs,     // [K]
    const float*  __restrict__ X_d,      // [K/32]
    float*        __restrict__ Y,        // [M]
    int M, int K)
{
    extern __shared__ char smem[];
    int8_t* s_xqs = (int8_t*)smem;
    float*  s_xd  = (float*)(smem + K);

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    // Load X into shared memory
    for (int i = tid * 16; i < K; i += bdim * 16) {
        *(int4*)(s_xqs + i) = *(const int4*)(X_qs + i);
    }
    int n_blocks = K >> 5;
    for (int i = tid; i < n_blocks; i += bdim) {
        s_xd[i] = X_d[i];
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row_base = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROWS_PER_WARP;
    if (row_base >= M) return;

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    int half_blk = lane & 1;
    int blk_in_step = lane >> 1; // 0..15

    const int4* x_vec = (const int4*)s_xqs;

    for (int k_blk = 0; k_blk < n_blocks; k_blk += 16) {
        int b = k_blk + blk_in_step;
        int4 xv = x_vec[(b << 1) + half_blk];
        float xd = s_xd[b];

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = row_base + r;
            if (row < M) {
                const int4* w_row = (const int4*)(W_qs + (size_t)row * K);
                int4 wv = __ldg(w_row + (b << 1) + half_blk);
                float wd = __half2float(__ldg(W_d + (size_t)row * n_blocks + b));
                int dp = 0;
                dp = __dp4a(wv.x, xv.x, dp);
                dp = __dp4a(wv.y, xv.y, dp);
                dp = __dp4a(wv.z, xv.z, dp);
                dp = __dp4a(wv.w, xv.w, dp);
                acc[r] = fmaf((float)dp, wd * xd, acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = row_base + r;
        if (row < M) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, off);
            }
            if (lane == 0) Y[row] = v;
        }
    }
}

// Persistent / Multi-SM strided version (exact grid = N_SM * blocks_per_sm, zero wave quantization!)
template <int WARPS_PER_BLOCK, int ROWS_PER_WARP>
__global__ void gemv_q8_dp4a_persistent_kernel(
    const int8_t* __restrict__ W_qs,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ X_qs,
    const float*  __restrict__ X_d,
    float*        __restrict__ Y,
    int M, int K)
{
    extern __shared__ char smem[];
    int8_t* s_xqs = (int8_t*)smem;
    float*  s_xd  = (float*)(smem + K);

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blocks = K >> 5;
    for (int i = tid * 16; i < K; i += bdim * 16) {
        *(int4*)(s_xqs + i) = *(const int4*)(X_qs + i);
    }
    for (int i = tid; i < n_blocks; i += bdim) {
        s_xd[i] = X_d[i];
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int total_warps = gridDim.x * WARPS_PER_BLOCK;
    int global_warp = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    int half_blk = lane & 1;
    int blk_in_step = lane >> 1;
    const int4* x_vec = (const int4*)s_xqs;

    for (int row_base = global_warp * ROWS_PER_WARP; row_base < M; row_base += total_warps * ROWS_PER_WARP) {
        float acc[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

        for (int k_blk = 0; k_blk < n_blocks; k_blk += 16) {
            int b = k_blk + blk_in_step;
            int4 xv = x_vec[(b << 1) + half_blk];
            float xd = s_xd[b];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int row = row_base + r;
                if (row < M) {
                    const int4* w_row = (const int4*)(W_qs + (size_t)row * K);
                    int4 wv = __ldg(w_row + (b << 1) + half_blk);
                    float wd = __half2float(__ldg(W_d + (size_t)row * n_blocks + b));
                    int dp = 0;
                    dp = __dp4a(wv.x, xv.x, dp);
                    dp = __dp4a(wv.y, xv.y, dp);
                    dp = __dp4a(wv.z, xv.z, dp);
                    dp = __dp4a(wv.w, xv.w, dp);
                    acc[r] = fmaf((float)dp, wd * xd, acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = row_base + r;
            if (row < M) {
                float v = acc[r];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_down_sync(0xffffffff, v, off);
                }
                if (lane == 0) Y[row] = v;
            }
        }
    }
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    double peak_bw = 2.0 * (double)prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8.0) / 1e9;
    printf("GPU: %s (sm_%d%d), SMs=%d, L2=%.1f MB, MemBus=%d-bit, MemClk=%.0f MHz, PeakBW=%.1f GB/s, Coop=%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0), prop.memoryBusWidth,
           prop.memoryClockRate / 1000.0, peak_bw, prop.cooperativeLaunch);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // 1. STREAM Read BW on 1.84 GB (exact model size)
    size_t stream_bytes = 1840ULL * 1024 * 1024;
    size_t n_vec = stream_bytes / sizeof(int4);
    int4* d_buf;
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_buf, stream_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_buf, 1, stream_bytes));

    for (int w = 0; w < 5; ++w)
        stream_read_kernel<<<prop.multiProcessorCount * 8, 256>>>(d_buf, d_out, n_vec);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(ev0));
    int reps = 20;
    for (int r = 0; r < reps; ++r)
        stream_read_kernel<<<prop.multiProcessorCount * 8, 256>>>(d_buf, d_out, n_vec);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    double stream_bw = (double)stream_bytes * reps / (ms * 1e6);
    printf("\n[1] STREAM Read (1.84 GB): %.3f ms/pass => %.1f GB/s (%.1f%% of %.1f GB/s theoretical)\n",
           ms / reps, stream_bw, 100.0 * stream_bw / peak_bw, peak_bw);

    // 2. Cooperative grid.sync() latency
    int* d_dummy;
    CUDA_CHECK(cudaMalloc(&d_dummy, sizeof(int)));
    int max_bpsm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_bpsm, coop_sync_bench, 256, 0));
    int coop_grid = prop.multiProcessorCount * min(max_bpsm, 4);
    int sync_iters = 1000;
    void* args[] = { &sync_iters, &d_dummy };
    CUDA_CHECK(cudaLaunchCooperativeKernel((void*)coop_sync_bench, dim3(coop_grid), dim3(256), args, 0, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    CUDA_CHECK(cudaLaunchCooperativeKernel((void*)coop_sync_bench, dim3(coop_grid), dim3(256), args, 0, 0));
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    printf("[2] Cooperative grid.sync() (%d blocks x 256, max_bpsm=%d): %.3f us/sync\n",
           coop_grid, max_bpsm, ms * 1000.0 / sync_iters);

    // 3. CUDA Graph kernel gap latency (200 empty kernels)
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 200; ++i) empty_kernel<<<1, 32, 0, stream>>>(d_dummy);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < 10; ++i) CUDA_CHECK(cudaGraphLaunch(graphExec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < 50; ++i) CUDA_CHECK(cudaGraphLaunch(graphExec, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    printf("[3] CUDA Graph empty kernel gap: %.3f us/kernel (200 kernels = %.3f ms)\n",
           ms * 1000.0 / (50 * 200), ms / 50.0);

    // 4. GEMV benchmark on all LFM3-1.7B shapes!
    struct Shape { const char* name; int M; int K; };
    Shape shapes[] = {
        {"out_proj / wo",   2048, 2048},
        {"qkvg",            3088, 2048},
        {"in_proj",         6144, 2048},
        {"gate+up",        15360, 2048},
        {"ffn_down",        2048, 7680},
        {"lm_head",       128000, 2048},
    };
    int8_t* d_xqs; float* d_xd; float* d_y;
    CUDA_CHECK(cudaMalloc(&d_xqs, 8192));
    CUDA_CHECK(cudaMalloc(&d_xd, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, 128000 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_xqs, 1, 8192));
    CUDA_CHECK(cudaMemset(d_xd, 0, 512 * sizeof(float)));

    printf("\n[4] Repacked Aligned Q8_0 GEMV (__dp4a + LDG.E.128) across LFM3-1.7B shapes:\n");
    printf("    %-15s | %6s x %4s | %7s | %8s | %8s | %8s\n",
           "Layer", "M", "K", "Size MB", "Std GB/s", "Pers GB/s", "Pers us");
    int8_t* W_qs = (int8_t*)d_buf;
    half*   W_d  = (half*)(W_qs + 1024ULL * 1024 * 1024); // plenty of room in 1.84GB

    for (auto& s : shapes) {
        size_t bytes = (size_t)s.M * s.K + (size_t)s.M * (s.K / 32) * 2;
        size_t smem = s.K + (s.K / 32) * sizeof(float);
        int iters = (s.M > 50000) ? 40 : 400;

        // Standard grid (4 warps/block, 2 rows/warp = 8 rows/block)
        int grid_std = (s.M + 7) / 8;
        for (int w = 0; w < 10; ++w)
            gemv_q8_dp4a_kernel<4, 2><<<grid_std, 128, smem>>>(W_qs, W_d, d_xqs, d_xd, d_y, s.M, s.K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i)
            gemv_q8_dp4a_kernel<4, 2><<<grid_std, 128, smem>>>(W_qs, W_d, d_xqs, d_xd, d_y, s.M, s.K);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_std = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms_std, ev0, ev1));
        double bw_std = (double)bytes * iters / (ms_std * 1e6);

        // Persistent exact-SM grid (38 * 8 = 304 blocks, 4 warps/block, 2 rows/warp)
        int grid_pers = prop.multiProcessorCount * 8;
        for (int w = 0; w < 10; ++w)
            gemv_q8_dp4a_persistent_kernel<4, 2><<<grid_pers, 128, smem>>>(W_qs, W_d, d_xqs, d_xd, d_y, s.M, s.K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i)
            gemv_q8_dp4a_persistent_kernel<4, 2><<<grid_pers, 128, smem>>>(W_qs, W_d, d_xqs, d_xd, d_y, s.M, s.K);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_pers = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms_pers, ev0, ev1));
        double bw_pers = (double)bytes * iters / (ms_pers * 1e6);

        printf("    %-15s | %6d x %4d | %7.2f | %8.1f | %8.1f | %8.1f\n",
               s.name, s.M, s.K, bytes / 1e6, bw_std, bw_pers, ms_pers * 1000.0 / iters);
    }

    return 0;
}
