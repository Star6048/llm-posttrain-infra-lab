"""Week 1 - Day 1 自动化校验脚本（支持本地 CPU 与 Colab GPU）"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exercise as ex  # noqa: E402


def test_task1_stride_index() -> None:
    base = torch.arange(24, dtype=torch.float32)
    # 构造一个带 slice 偏移 + transpose 的非连续视图
    view = base[2:20].view(3, 2, 3).transpose(0, 2)
    idx = (2, 1, 1)
    linear_idx = ex.compute_linear_index_from_stride(view, idx)
    assert isinstance(linear_idx, int), "返回类型必须是 int"
    assert base[linear_idx].item() == view[idx].item(), (
        f"stride 索引计算错误：base[{linear_idx}]={base[linear_idx].item()} != view[{idx}]={view[idx].item()}"
    )
    print("[PASS] Task 1: stride & storage_offset 线性索引")


def test_task2_view_vs_reshape() -> None:
    x = torch.randn(2, 5, 4, 8)
    out, t_is_contig, shares_memory = ex.safe_transpose_and_flatten_last_two(x)
    expected = x.transpose(1, 2).reshape(2, 4, 40)
    assert out.shape == (2, 4, 40), f"期望形状 (2, 4, 40)，实际 {out.shape}"
    assert torch.allclose(out, expected), "数值与 transpose + reshape 不一致"
    assert t_is_contig is False, "transpose(1, 2) 后的张量应当是非连续的"
    assert shares_memory is False, "非连续张量合并维度会产生拷贝，不应共享原 data_ptr"
    print("[PASS] Task 2: view vs reshape 与内存共享检测")


def test_task3_einsum_attention() -> None:
    torch.manual_seed(0)
    q = torch.randn(2, 4, 6, 16)
    k = torch.randn(2, 4, 9, 16)
    out = ex.einsum_attention_scores(q, k)
    ref = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    assert out.shape == ref.shape, f"形状不匹配: {out.shape} vs {ref.shape}"
    assert torch.allclose(out, ref, atol=1e-5), "einsum 注意力打分数值不匹配"
    print("[PASS] Task 3: einsum Scaled Dot-Product Attention")


def test_task4_einsum_bilinear() -> None:
    torch.manual_seed(1)
    x = torch.randn(5, 7)
    w = torch.randn(7, 9)
    y = torch.randn(5, 9)
    out = ex.einsum_batched_bilinear(x, w, y)
    ref = ((x @ w) * y).sum(dim=-1)
    assert out.shape == (5,), f"形状不匹配: {out.shape}"
    assert torch.allclose(out, ref, atol=1e-5), "双线性计算结果不匹配"
    print("[PASS] Task 4: einsum 批量双线性形式")


def test_task5_grad_modes() -> None:
    w = torch.randn(8, 4, requires_grad=True)
    x = torch.randn(3, 4)
    res = ex.compare_grad_modes(w, x)
    assert res["default"] == {"requires_grad": True, "is_inference": False}, f"default 异常: {res['default']}"
    assert res["no_grad"] == {"requires_grad": False, "is_inference": False}, f"no_grad 异常: {res['no_grad']}"
    assert res["inference_mode"] == {"requires_grad": False, "is_inference": True}, (
        f"inference_mode 异常: {res['inference_mode']}"
    )
    print("[PASS] Task 5: default / no_grad / inference_mode 对比")


def test_task6_activation_memory() -> None:
    mem_grad = ex.measure_activation_memory_bytes(dim=512, num_layers=6, batch_size=32, use_no_grad=False)
    mem_nograd = ex.measure_activation_memory_bytes(dim=512, num_layers=6, batch_size=32, use_no_grad=True)
    assert mem_grad > mem_nograd, f"开启梯度保存中间激活后，显存应显著大于 no_grad ({mem_grad} vs {mem_nograd})"
    device_tag = "CUDA" if torch.cuda.is_available() else "CPU-fallback"
    print(f"[PASS] Task 6 ({device_tag}): grad={mem_grad / 1024:.1f} KB vs no_grad={mem_nograd / 1024:.1f} KB")


def main() -> None:
    tests = [
        test_task1_stride_index,
        test_task2_view_vs_reshape,
        test_task3_einsum_attention,
        test_task4_einsum_bilinear,
        test_task5_grad_modes,
        test_task6_activation_memory,
    ]
    passed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except NotImplementedError as e:
            print(f"[TODO] {fn.__name__}: {e}")
        except AssertionError as e:
            print(f"[FAIL] {fn.__name__}: {e}")
    print(f"\n结果汇总：{passed}/{len(tests)} 项通过。")
    if passed != len(tests):
        sys.exit(1)


if __name__ == "__main__":
    main()
