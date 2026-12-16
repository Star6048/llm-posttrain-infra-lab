"""
Week 1 - Day 6（周六·推理侧）：将自定义 CUDA Reduce 算子绑定到 PyTorch

学习目标：
1. 掌握 torch.utils.cpp_extension.load_inline 快速即时编译（JIT）CUDA 扩展；
2. 对接 PyTorch Tensor（检查 is_cuda / is_contiguous / dtype）；
3. 对比自定义 Warp Shuffle Reduce 与 PyTorch 原生 torch.sum 的精度与带宽。

运行方式（在 Colab L4 上执行）：
    python inference/week1/day6_reduce_and_binding/bind_torch.py
"""

from __future__ import annotations

import sys
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    // TODO: 填入你刚在 reduce.cu 写好的 Warp Shuffle 归约逻辑
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void reduce_sum_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    // TODO: 填入 Grid-Stride Loop + Warp Shuffle + Shared Memory 跨 Warp 汇总逻辑
    // （为了让你先跑通绑定流程，下面留作骨架；请替换成你的完整实现！）
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        sum += in[i];
    }
    sum = warp_reduce_sum(sum);

    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp_id] = sum;
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = (blockDim.x + 31) / 32;
        sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) atomicAdd(out, sum);
    }
}

torch::Tensor cuda_reduce_sum(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");

    auto out = torch::zeros({1}, x.options());
    const int n = static_cast<int>(x.numel());
    if (n == 0) return out.squeeze(0);

    const int block = 256;
    const int grid = std::min(1024, (n + block - 1) / block);
    reduce_sum_kernel<<<grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out.squeeze(0);
}
"""

CPP_DECL = "torch::Tensor cuda_reduce_sum(torch::Tensor x);"


def benchmark_cuda_fn(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> None:
    if not torch.cuda.is_available():
        print("当前环境未检测到 CUDA GPU，请在 Colab L4 上运行本脚本以测试 CUDA 扩展编译与测速。")
        sys.exit(0)

    print("正在 JIT 编译自定义 CUDA 扩展（首次编译约需 15–30 秒）...")
    ext = load_inline(
        name="week1_day6_reduce_ext",
        cpp_sources=CPP_DECL,
        cuda_sources=CUDA_SRC,
        functions=["cuda_reduce_sum"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )

    n = 1 << 24  # 16M floats = 64 MB
    x = torch.randn(n, device="cuda", dtype=torch.float32) * 0.01

    ref = torch.sum(x)
    out = ext.cuda_reduce_sum(x)

    # 精度检查
    ok = torch.allclose(out, ref, rtol=1e-3, atol=1e-3)
    print(f"精度校验: {'PASS' if ok else 'FAIL'} | custom={out.item():.6f} vs torch.sum={ref.item():.6f}")

    # 性能对比
    bytes_read = x.numel() * x.element_size()
    ms_custom = benchmark_cuda_fn(lambda: ext.cuda_reduce_sum(x))
    ms_torch = benchmark_cuda_fn(lambda: torch.sum(x))

    bw_custom = (bytes_read * 1e-9) / (ms_custom * 1e-3)
    bw_torch = (bytes_read * 1e-9) / (ms_torch * 1e-3)
    print(f"Custom Warp Shuffle Reduce: {ms_custom:.4f} ms | {bw_custom:.2f} GB/s")
    print(f"PyTorch torch.sum         : {ms_torch:.4f} ms | {bw_torch:.2f} GB/s")
    print("\n进阶挑战：尝试把 float4 向量化读取融合进 reduce_sum_kernel，看看能否逼近甚至追平 torch.sum！")


if __name__ == "__main__":
    main()
