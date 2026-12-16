"""
Week 1 - Day 3（周三·训练侧）：纯手写工业级 PyTorch 标准训练模板

学习目标（建议耗时 2–2.5 小时）：
不依赖 Hugging Face Trainer / Lightning，纯手写一个可复用的训练引擎，涵盖：
1. 自定义 Dataset & DataLoader（pin_memory / drop_last / reproducible seed）
2. bf16 自动混合精度（torch.amp.autocast）
3. 梯度累积（Gradient Accumulation：注意 loss 缩放与尾批处理）
4. 梯度裁剪（torch.nn.utils.clip_grad_norm_）
5. Warmup + Cosine Decay 学习率调度器（手写公式）
6. 完整的 Checkpoint 保存与断点续训（model / optimizer / scheduler / global_step / rng_state）

运行测试：
    python training/week1/day3_train_template/test_day3.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class TrainConfig:
    batch_size: int = 16
    grad_accum_steps: int = 2
    max_steps: int = 20
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    use_bf16: bool = True
    seed: int = 42


class SyntheticLMDataset(Dataset):
    """一个极简自回归/序列回归玩具数据集，方便在 CPU 和 L4 上秒级验证训练循环。"""

    def __init__(self, num_samples: int = 512, seq_len: int = 16, vocab_size: int = 64, seed: int = 42) -> None:
        g = torch.Generator().manual_seed(seed)
        # 构造一个有规律的序列：x[t+1] = (x[t] + 1) % vocab_size（让模型能明显降低 loss）
        starts = torch.randint(0, vocab_size, (num_samples, 1), generator=g)
        offsets = torch.arange(seq_len + 1).unsqueeze(0)
        seq = (starts + offsets) % vocab_size
        self.inputs = seq[:, :-1]
        self.targets = seq[:, 1:]

    def __len__(self) -> int:
        return self.inputs.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx]


class TinySeqModel(nn.Module):
    """用于测试训练引擎的轻量序列模型。"""

    def __init__(self, vocab_size: int = 64, d_model: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        h = h + self.net(h)
        return self.lm_head(h)


def get_cosine_lr(step: int, cfg: TrainConfig) -> float:
    """
    任务 1：手写 Linear Warmup + Cosine Decay 学习率调度公式。
    约定：
    - step 从 0 开始计数（优化器更新步数）；
    - 当 step < cfg.warmup_steps 时，线性从 0（或 lr * (step + 1) / warmup_steps）升到 cfg.lr；
      为便于单测统一，约定：lr = cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    - 当 step >= cfg.max_steps 时，返回 cfg.min_lr；
    - 中间区间做标准余弦退火：
      progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
      coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
      lr = cfg.min_lr + coeff * (cfg.lr - cfg.min_lr)
    """
    # TODO: 实现 Warmup + Cosine Decay 学习率计算
    raise NotImplementedError("请在 Day 3 任务 1 中实现 get_cosine_lr")


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    extra: dict[str, Any] | None = None,
) -> None:
    """
    任务 2：保存断点 Checkpoint（必须包含 model_state_dict、optimizer_state_dict、global_step）。
    提示：先 path.parent.mkdir(parents=True, exist_ok=True)，再用 torch.save(...)。
    """
    # TODO: 实现 Checkpoint 保存
    raise NotImplementedError("请在 Day 3 任务 2 中实现 save_checkpoint")


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> int:
    """
    任务 3：加载 Checkpoint，恢复 model 和 optimizer 状态，并返回恢复后的 global_step。
    提示：使用 torch.load(path, map_location=device, weights_only=False)。
    """
    # TODO: 实现 Checkpoint 恢复
    raise NotImplementedError("请在 Day 3 任务 3 中实现 load_checkpoint")


def train_steps(
    model: nn.Module,
    dataset: Dataset,
    cfg: TrainConfig,
    device: torch.device,
    resume_from: Path | None = None,
    save_to: Path | None = None,
    stop_at_step: int | None = None,
) -> dict[str, Any]:
    """
    任务 4：编写核心训练循环，要求包含：
    1. 构建 AdamW 优化器（lr=cfg.lr, weight_decay=cfg.weight_decay）
    2. 如果 resume_from 不为 None，调用 load_checkpoint 恢复状态和 global_step
    3. 构建 DataLoader（batch_size=cfg.batch_size, shuffle=False 以便单测验证断点续训确定性，pin_memory=(device.type=='cuda')）
    4. 外层按优化器更新步（global_step）循环直到 target_steps = stop_at_step or cfg.max_steps：
       - 根据 get_cosine_lr(global_step, cfg) 手动更新 optimizer.param_groups 中的 lr
       - optimizer.zero_grad(set_to_none=True)
       - 内层做 cfg.grad_accum_steps 次微批（micro-batch）前向+反向：
         * 使用 torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled)
           （提示：CPU 在 PyTorch >= 2.0 也支持 bfloat16 autocast；CUDA 若不支持 bf16 可自动关闭）
         * 计算 CrossEntropyLoss：loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))
         * 按梯度累积缩放：(loss / cfg.grad_accum_steps).backward()
         * 累加真实微批 loss 用于日志统计
       - 梯度裁剪：grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
       - optimizer.step()
       - global_step += 1，记录 loss_history、lr_history、grad_norm_history
    5. 如果 save_to 不为 None，调用 save_checkpoint 保存断点
    6. 返回 {"global_step": ..., "loss_history": [...], "lr_history": [...], "grad_norm_history": [...]}
    """
    # TODO: 实现带 AMP、梯度累积、梯度裁剪、Cosine LR 与断点续训的训练循环
    raise NotImplementedError("请在 Day 3 任务 4 中实现 train_steps")


if __name__ == "__main__":
    print("提示：请运行 test_day3.py 检验你的训练模板：")
    print("    python training/week1/day3_train_template/test_day3.py")
