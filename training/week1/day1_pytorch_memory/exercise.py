"""
Week 1 - Day 1（周一·训练侧）：PyTorch 张量内存布局与 Autograd 底层

学习目标（建议耗时 2–2.5 小时）：
1. 理解 Tensor 的 storage、stride、offset、is_contiguous()；
2. 掌握 view() vs reshape() 的底层区别（零拷贝 vs 隐式拷贝）；
3. 熟练使用 torch.einsum 编写多头注意力/批量矩阵运算；
4. 区分 torch.no_grad() 与 torch.inference_mode()，并掌握中间激活显存释放与监控。

运行测试：
    python training/week1/day1_pytorch_memory/test_day1.py
"""

from __future__ import annotations

import torch


def compute_linear_index_from_stride(tensor: torch.Tensor, indices: tuple[int, ...]) -> int:
    """
    任务 1：根据 tensor 的 storage_offset() 和 stride()，手算给定多维下标在一维底层 storage 中的偏移位置。

    公式：
        offset = tensor.storage_offset() + sum(i * s for i, s in zip(indices, tensor.stride()))

    提示：
        可与 tensor.untyped_storage() 或 tensor[indices].item() 对照理解为什么 transpose 无需拷贝内存。
    """
    # TODO: 实现基于 stride 和 storage_offset 的线性索引计算
    raise NotImplementedError("请在 Day 1 任务 1 中实现 compute_linear_index_from_stride")


def safe_transpose_and_flatten_last_two(x: torch.Tensor) -> tuple[torch.Tensor, bool, bool]:
    """
    任务 2：理解 view vs reshape 与 contiguous。
    给定形状为 (B, S, H, D) 的 4D 张量 x（类似多头注意力的 Q/K/V）：
    1. 将第 1 维和第 2 维转置得到 t，形状为 (B, H, S, D)；
    2. 判断 t 是否内存连续：t_is_contig = t.is_contiguous()；
    3. 将 t 安全地重塑为 (B, H, S * D) 得到 out（注意直接 t.view(...) 会发生什么？）；
    4. 判断 out 与原张量 x 是否共享底层内存：shares_memory = (out.data_ptr() == x.data_ptr())。

    返回：(out, t_is_contig, shares_memory)
    """
    # TODO: 实现转置、连续性检查、重塑与内存共享检测
    raise NotImplementedError("请在 Day 1 任务 2 中实现 safe_transpose_and_flatten_last_two")


def einsum_attention_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """
    任务 3：使用 torch.einsum 实现 Scaled Dot-Product Attention 的打分矩阵。
    输入：
        q: (B, H, S_q, D)
        k: (B, H, S_k, D)
    输出：
        scores: (B, H, S_q, S_k)，满足 scores = (q @ k^T) / sqrt(D)

    要求：必须使用 torch.einsum 完成点积部分，不能直接调用 torch.matmul / @。
    """
    # TODO: 使用 torch.einsum 实现 QK^T / sqrt(D)
    raise NotImplementedError("请在 Day 1 任务 3 中实现 einsum_attention_scores")


def einsum_batched_bilinear(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    任务 4：使用 torch.einsum 实现批量双线性形式：out[b] = x[b]^T @ w @ y[b]。
    输入：
        x: (B, M)
        w: (M, N)
        y: (B, N)
    输出：
        out: (B,)
    """
    # TODO: 使用一行 torch.einsum 实现
    raise NotImplementedError("请在 Day 1 任务 4 中实现 einsum_batched_bilinear")


def compare_grad_modes(weight: torch.Tensor, x: torch.Tensor) -> dict[str, dict[str, bool]]:
    """
    任务 5：对比三种上下文模式对张量属性的影响：
    - "default": 正常开启梯度
    - "no_grad": with torch.no_grad():
    - "inference_mode": with torch.inference_mode():

    在每种模式下计算 y = x @ weight.T，并记录：
        {
            "requires_grad": y.requires_grad,
            "is_inference": y.is_inference(),
        }
    提示：注意 weight.requires_grad 为 True 时，三种模式下 requires_grad 与 is_inference 的差异。
    """
    # TODO: 返回包含 "default" / "no_grad" / "inference_mode" 三个键的字典
    raise NotImplementedError("请在 Day 1 任务 5 中实现 compare_grad_modes")


def measure_activation_memory_bytes(
    dim: int = 1024,
    num_layers: int = 4,
    batch_size: int = 32,
    use_no_grad: bool = False,
) -> int:
    """
    任务 6：观察开启梯度 vs no_grad 时，前向传播保存中间激活（Activations）的显存差异。
    如果当前有 CUDA 设备：
        1. 清空显存统计并同步：torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        2. 在 GPU 上构建 num_layers 层 Linear(dim, dim) + ReLU 串联前向
        3. 记录前向后的 torch.cuda.memory_allocated() - baseline（即新增分配的显存字节数）
    如果当前在本地 CPU：
        返回一个估算值（开启梯度时返回 num_layers * batch_size * dim * 4，关闭梯度返回 0），
        方便本地 CPU 也能跑通结构验证；上 Colab L4 后可看到真实 GPU 显存差异！
    """
    # TODO: 实现 GPU 真实显存测量（及 CPU 降级逻辑）
    raise NotImplementedError("请在 Day 1 任务 6 中实现 measure_activation_memory_bytes")


if __name__ == "__main__":
    print("提示：请直接运行 test_day1.py 来检验你的实现：")
    print("    python training/week1/day1_pytorch_memory/test_day1.py")
