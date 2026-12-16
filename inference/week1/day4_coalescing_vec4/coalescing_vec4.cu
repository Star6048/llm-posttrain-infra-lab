// Week 1 - Day 4（周四·推理侧）：合并访存（Memory Coalescing）与 float4 向量化读写
// 对齐：AIInfraGuide 模块二（CUDA 性能优化基础）
//
// 编译与运行（Colab L4）：
//     nvcc -O3 inference/week1/day4_coalescing_vec4/coalescing_vec4.cu -o /tmp/coalescing_vec4
//     /tmp/coalescing_vec4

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

// 版本 1：合并访存标量版（每个线程读写连续相邻的 float）
__global__ void copy_scale_coalesced(const float* __restrict__ in,
                                     float* __restrict__ out,
                                     float scale,
                                     int n) {
    // TODO: 实现 out[idx] = in[idx] * scale（相邻 thread 访问相邻地址）
}

// 版本 2：float4 向量化合并访存版（每个线程一次 128-bit 读写 4 个 float）
// 提示：将指针强转为 const float4* / float4*，线程数可缩减为原来的 1/4；
//       别忘了处理 n 不是 4 的倍数时的尾部元素！
__global__ void copy_scale_float4(const float* __restrict__ in,
                                  float* __restrict__ out,
                                  float scale,
                                  int n) {
    // TODO:
    // 1. int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    // 2. int vec_n = n / 4;
    // 3. if (idx4 < vec_n) { float4 v = reinterpret_cast<const float4*>(in)[idx4]; ... }
    // 4. 尾部元素（idx4 == 0 或最后几个线程）补齐
}

// 版本 3：故意破坏合并访存（Strided Access）
// 让相邻线程跨步访问（步长 stride = 32），直观观察带宽断崖式下跌！
__global__ void copy_scale_strided(const float* __restrict__ in,
                                   float* __restrict__ out,
                                   float scale,
                                   int n,
                                   int stride) {
    // TODO:
    // 设 tid = blockIdx.x * blockDim.x + threadIdx.x
    // 为了保证覆盖全部 [0, n) 且相邻线程访问跨步为 stride（假设 n 能被 stride 整除）：
    // int group = tid / (n / stride);
    // int pos   = tid % (n / stride);
    // int mapped_idx = pos * stride + group;
    // if (tid < n) { out[mapped_idx] = in[mapped_idx] * scale; }
}

template <typename LaunchFn>
float benchmark_kernel(LaunchFn launch, int warmup = 5, int iters = 50) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

bool verify_output(const float* d_out, const std::vector<float>& h_in, float scale) {
    int n = static_cast<int>(h_in.size());
    std::vector<float> h_out(n);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (std::fabs(h_out[i] - h_in[i] * scale) > 1e-5f) {
            fprintf(stderr, "Mismatch at %d: got %f, expected %f\n", i, h_out[i], h_in[i] * scale);
            return false;
        }
    }
    return true;
}

int main() {
    const int N = 1 << 24;  // 16M floats = 64 MB（1 读 1 写共 128 MB）
    const float scale = 2.5f;
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);
    const double moved_bytes = 2.0 * static_cast<double>(bytes);

    std::vector<float> h_in(N);
    for (int i = 0; i < N; ++i) h_in[i] = static_cast<float>(i % 256) * 0.1f;

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    const int block = 256;

    // 1. Coalesced FP32
    CUDA_CHECK(cudaMemset(d_out, 0, bytes));
    float ms_coal = benchmark_kernel([&]() {
        int grid = (N + block - 1) / block;
        copy_scale_coalesced<<<grid, block>>>(d_in, d_out, scale, N);
    });
    bool ok_coal = verify_output(d_out, h_in, scale);

    // 2. float4 Vectorized
    CUDA_CHECK(cudaMemset(d_out, 0, bytes));
    float ms_vec4 = benchmark_kernel([&]() {
        int vec_n = (N + 3) / 4;
        int grid = (vec_n + block - 1) / block;
        copy_scale_float4<<<grid, block>>>(d_in, d_out, scale, N);
    });
    bool ok_vec4 = verify_output(d_out, h_in, scale);

    // 3. Strided (stride = 32)
    CUDA_CHECK(cudaMemset(d_out, 0, bytes));
    const int stride = 32;
    float ms_stride = benchmark_kernel([&]() {
        int grid = (N + block - 1) / block;
        copy_scale_strided<<<grid, block>>>(d_in, d_out, scale, N, stride);
    });
    bool ok_stride = verify_output(d_out, h_in, scale);

    auto bw = [&](float ms) { return (moved_bytes * 1e-9) / (ms * 1e-3); };
    printf("%-22s | %6s | %8.4f ms | %8.2f GB/s\n", "Coalesced FP32", ok_coal ? "PASS" : "FAIL", ms_coal, bw(ms_coal));
    printf("%-22s | %6s | %8.4f ms | %8.2f GB/s\n", "Vectorized float4", ok_vec4 ? "PASS" : "FAIL", ms_vec4, bw(ms_vec4));
    printf("%-22s | %6s | %8.4f ms | %8.2f GB/s\n", "Strided (stride=32)", ok_stride ? "PASS" : "FAIL", ms_stride, bw(ms_stride));

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return (ok_coal && ok_vec4 && ok_stride) ? 0 : 1;
}
