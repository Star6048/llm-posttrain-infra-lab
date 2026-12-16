// Week 1 - Day 2（周二·推理侧）：CUDA Vector Add 与有效显存带宽实测
// 对齐：AIInfraGuide 模块一（GPU 硬件概论）+ 模块二（CUDA 编程入门）
//
// 编译与运行（Colab L4）：
//     nvcc -O3 inference/week1/day2_cuda_vector_add/vector_add.cu -o /tmp/vector_add
//     /tmp/vector_add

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

// 任务 1：完成朴素 Vector Add Kernel：c[idx] = a[idx] + b[idx]
__global__ void vector_add_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c,
                                  int n) {
    // TODO:
    // 1. 计算全局线程索引 idx = blockIdx.x * blockDim.x + threadIdx.x
    // 2. 边界检查 if (idx < n)
    // 3. 执行 c[idx] = a[idx] + b[idx]
}

int main() {
    // 16M 个 float（每个数组 64 MB，共 2 读 1 写 = 192 MB，足以打满 L2 并测出 HBM 带宽）
    const int N = 1 << 24;
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h_a(N), h_b(N), h_c(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        h_a[i] = static_cast<float>(i % 100) * 0.5f;
        h_b[i] = static_cast<float>((i * 3) % 100) * 0.25f;
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    // 任务 2：设置合理的 block_size（如 256）和 grid_size（向上取整）
    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;

    // Warmup（消除首次 CUDA 初始化与上下文开销）
    for (int i = 0; i < 5; ++i) {
        vector_add_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // 任务 3：使用 cudaEvent 精确计时（重复 iters 次取平均）
    const int iters = 50;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        vector_add_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    float avg_ms = total_ms / iters;

    // 拷回 CPU 做精度校验
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    int errors = 0;
    for (int i = 0; i < N; ++i) {
        float ref = h_a[i] + h_b[i];
        if (std::fabs(h_c[i] - ref) > 1e-5f) {
            if (errors < 5) {
                fprintf(stderr, "Mismatch at %d: got %f, expected %f\n", i, h_c[i], ref);
            }
            ++errors;
        }
    }

    // 计算有效带宽：每次执行读 a、读 b、写 c，共 3 * bytes 字节
    // TODO: 确认下面公式的单位换算为什么是 1e-9 / (avg_ms * 1e-3)
    double total_bytes_moved = 3.0 * static_cast<double>(bytes);
    double effective_bw_gbs = (total_bytes_moved * 1e-9) / (avg_ms * 1e-3);

    printf("N = %d (%.1f MB per array)\n", N, bytes / (1024.0 * 1024.0));
    printf("Verification: %s (errors=%d)\n", errors == 0 ? "PASS" : "FAIL", errors);
    printf("Avg Kernel Time: %.4f ms | Effective Bandwidth: %.2f GB/s\n", avg_ms, effective_bw_gbs);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return errors == 0 ? 0 : 1;
}
