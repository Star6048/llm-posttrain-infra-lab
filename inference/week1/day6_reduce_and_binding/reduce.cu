// Week 1 - Day 6（周六·推理侧）：Parallel Reduce 三版本演进
// 对齐：AIInfraGuide 模块二（经典算子：Reduce）
//
// 编译与运行（Colab L4）：
//     nvcc -O3 inference/week1/day6_reduce_and_binding/reduce.cu -o /tmp/reduce
//     /tmp/reduce

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA Error at %s:%d -> %s\n", __FILE__, __LINE__,\
                    cudaGetErrorString(err));                                 \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

constexpr int BLOCK_SIZE = 256;

// ============================================================================
// 版本 1：朴素版（每个线程直接对全局输出 atomicAdd —— 严重竞争，作为反面基线）
// ============================================================================
__global__ void reduce_v1_global_atomic(const float* __restrict__ in, float* __restrict__ out, int n) {
    // TODO:
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) atomicAdd(out, in[idx]);
}

// ============================================================================
// 版本 2：Shared Memory 树形归约（避免线程束分化：从大步长 s = blockDim.x/2 折半到 1）
// 每个 Block 归约出 1 个局部和，再 atomicAdd 到 out（或写入 block_sums）
// ============================================================================
__global__ void reduce_v2_shared_mem(const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float smem[BLOCK_SIZE];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // TODO:
    // 1. 搬运数据到 smem[tid]（越界补 0.0f）并 __syncthreads()
    // 2. for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //        if (tid < s) smem[tid] += smem[tid + s];
    //        __syncthreads();
    //    }
    // 3. if (tid == 0) atomicAdd(out, smem[0]);
}

// ============================================================================
// 版本 3：Grid-Stride Loop + Warp Shuffle (__shfl_down_sync) 高性能归约
// 思想：
// 1. 每个线程先在寄存器里用 Grid-Stride Loop 累加多个元素（减少 Block 数与启动开销）
// 2. Warp 内用 __shfl_down_sync 归约（无需 Shared Memory 和 __syncthreads）
// 3. 每个 Warp 的 lane 0 将结果写入极小的 smem[32]，再由第 0 个 Warp 做最终归约
// ============================================================================
__device__ __forceinline__ float warp_reduce_sum(float val) {
    // TODO:
    // for (int offset = 16; offset > 0; offset >>= 1) {
    //     val += __shfl_down_sync(0xffffffff, val, offset);
    // }
    // return val;
    return val;
}

__global__ void reduce_v3_warp_shuffle(const float* __restrict__ in, float* __restrict__ out, int n) {
    // TODO:
    // 1. 寄存器累加（Grid-Stride Loop）：
    //    float sum = 0.0f;
    //    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    //        sum += in[i];
    //    }
    // 2. Warp 内归约：sum = warp_reduce_sum(sum);
    // 3. 跨 Warp 汇总（最多 32 个 Warp）：
    //    __shared__ float warp_sums[32];
    //    int lane = threadIdx.x & 31;
    //    int warp_id = threadIdx.x >> 5;
    //    if (lane == 0) warp_sums[warp_id] = sum;
    //    __syncthreads();
    //    if (warp_id == 0) {
    //        int num_warps = (blockDim.x + 31) / 32;
    //        sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
    //        sum = warp_reduce_sum(sum);
    //        if (lane == 0) atomicAdd(out, sum);
    //    }
}

template <typename LaunchFn>
std::pair<float, float> bench_reduce(LaunchFn launch, float* d_out, int warmup = 5, int iters = 50) {
    for (int i = 0; i < warmup; ++i) {
        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
        launch();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float total_ms = 0.0f;
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_ms += ms;
    }
    CUDA_CHECK(cudaGetLastError());

    float result = 0.0f;
    CUDA_CHECK(cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return {total_ms / iters, result};
}

int main() {
    const int N = 1 << 24;  // 16M floats = 64 MB（只读 64 MB）
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h_in(N);
    double ref_sum = 0.0;
    for (int i = 0; i < N; ++i) {
        h_in[i] = static_cast<float>((i % 10) + 1) * 0.01f;  // 保持数值量级，减少 FP32 累加误差
        ref_sum += h_in[i];
    }

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    int full_grid = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int tuned_grid = 1024;  // 配合 V3 的 Grid-Stride Loop

    auto report = [&](const char* name, std::pair<float, float> res) {
        float ms = res.first;
        float val = res.second;
        double rel_err = std::fabs(static_cast<double>(val) - ref_sum) / std::fabs(ref_sum);
        double bw_gbs = (static_cast<double>(bytes) * 1e-9) / (ms * 1e-3);
        printf("%-22s | %s (rel_err=%.2e) | %8.4f ms | %8.2f GB/s\n",
               name, rel_err < 1e-3 ? "PASS" : "FAIL", rel_err, ms, bw_gbs);
    };

    printf("Reference sum (FP64) = %.4f\n", ref_sum);
    report("V1 Global Atomic", bench_reduce([&]() {
        reduce_v1_global_atomic<<<full_grid, BLOCK_SIZE>>>(d_in, d_out, N);
    }, d_out, 2, 10));  // V1 较慢，减少重复次数

    report("V2 Shared Memory", bench_reduce([&]() {
        reduce_v2_shared_mem<<<full_grid, BLOCK_SIZE>>>(d_in, d_out, N);
    }, d_out));

    report("V3 Warp Shuffle", bench_reduce([&]() {
        reduce_v3_warp_shuffle<<<tuned_grid, BLOCK_SIZE>>>(d_in, d_out, N);
    }, d_out));

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
