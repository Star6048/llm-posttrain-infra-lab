"""Week 1 - Day 3 训练模板自动化校验脚本（含收敛性与断点续训检验）"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_template as tt  # noqa: E402


def test_task1_cosine_lr() -> None:
    cfg = tt.TrainConfig(lr=1e-3, min_lr=1e-4, warmup_steps=4, max_steps=14)
    assert math.isclose(tt.get_cosine_lr(0, cfg), 2.5e-4, rel_tol=1e-6), "step=0 warmup lr 不对"
    assert math.isclose(tt.get_cosine_lr(3, cfg), 1e-3, rel_tol=1e-6), "warmup 末步应达到峰值 lr"
    assert math.isclose(tt.get_cosine_lr(4, cfg), 1e-3, rel_tol=1e-6), "余弦起点应等于峰值 lr"
    mid = tt.get_cosine_lr(9, cfg)
    assert math.isclose(mid, 5.5e-4, rel_tol=1e-6), f"余弦中点应为 5.5e-4，实际 {mid}"
    assert math.isclose(tt.get_cosine_lr(14, cfg), 1e-4, rel_tol=1e-6), "超过 max_steps 应返回 min_lr"
    print("[PASS] Task 1: Linear Warmup + Cosine Decay LR")


def test_task2_3_checkpoint_io() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = tt.TinySeqModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # 走一步产生 optimizer state（exp_avg / exp_avg_sq）
    x = torch.randint(0, 64, (4, 8), device=device)
    loss = model(x).sum()
    loss.backward()
    opt.step()

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "step_7.pt"
        tt.save_checkpoint(ckpt_path, model, opt, global_step=7)
        assert ckpt_path.exists(), "Checkpoint 文件未生成"

        model2 = tt.TinySeqModel().to(device)
        opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
        step = tt.load_checkpoint(ckpt_path, model2, opt2, device=device)
        assert step == 7, f"恢复的 global_step 应为 7，实际 {step}"
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2), "模型参数恢复不一致"
        assert len(opt2.state) == len(opt.state), "优化器动量状态未正确恢复"
    print("[PASS] Task 2 & 3: Checkpoint 保存与恢复")


def test_task4_training_and_resume() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = tt.TrainConfig(
        batch_size=16,
        grad_accum_steps=2,
        max_steps=16,
        lr=1e-2,
        min_lr=1e-3,
        warmup_steps=3,
        max_grad_norm=1.0,
        use_bf16=True,
        seed=42,
    )
    dataset = tt.SyntheticLMDataset(num_samples=256, seq_len=16, vocab_size=64, seed=42)

    # 1. 连续训练 16 步，验证 Loss 明显下降
    torch.manual_seed(cfg.seed)
    model_full = tt.TinySeqModel().to(device)
    res_full = tt.train_steps(model_full, dataset, cfg, device=device)
    assert res_full["global_step"] == 16, f"应训练 16 步，实际 {res_full['global_step']}"
    assert len(res_full["loss_history"]) == 16
    assert res_full["loss_history"][-1] < res_full["loss_history"][0] * 0.75, (
        f"Loss 下降不足：{res_full['loss_history'][0]:.4f} -> {res_full['loss_history'][-1]:.4f}"
    )

    # 2. 训练 8 步保存断点 -> 加载后继续跑到 16 步
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = Path(tmpdir) / "ckpt_8.pt"
        torch.manual_seed(cfg.seed)
        model_split = tt.TinySeqModel().to(device)
        res_part1 = tt.train_steps(model_split, dataset, cfg, device=device, stop_at_step=8, save_to=ckpt)
        assert res_part1["global_step"] == 8

        model_resumed = tt.TinySeqModel().to(device)
        res_part2 = tt.train_steps(model_resumed, dataset, cfg, device=device, resume_from=ckpt)
        assert res_part2["global_step"] == 16
        assert len(res_part2["loss_history"]) == 8
        assert res_part2["loss_history"][-1] < res_part1["loss_history"][0] * 0.75

    print(
        f"[PASS] Task 4 ({device.type}): Loss {res_full['loss_history'][0]:.3f} -> "
        f"{res_full['loss_history'][-1]:.3f}，断点续训校验通过"
    )


def main() -> None:
    tests = [test_task1_cosine_lr, test_task2_3_checkpoint_io, test_task4_training_and_resume]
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
