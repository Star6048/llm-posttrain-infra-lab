# LLM Post-Training & AI Infra Lab

面向 **AI Infra + Post-Training 双修** 的 1 个月（每天 2–2.5 小时）动手实验仓库。

## 双轨并行节奏

| 时间 | 轨道 | 主线内容 |
| :--- | :--- | :--- |
| **周一 / 三 / 五** | **训练侧 (`training/`)** | PyTorch 底层与工程规范 → MiniMind 架构与 SFT → 手写 LoRA / DPO / GRPO → Qwen-1.5B 真实后训练闭环 |
| **周二 / 四 / 六** | **推理侧 (`inference/`)** | 紧跟 [AIInfraGuide](https://caomaolufei.github.io/AIInfraGuide/guides)：GPU 硬件 → CUDA 性能优化与核心算子 → Profiling → KV Cache / PagedAttention / vLLM |
| **周日** | **复盘与缓冲 (`notes/`)** | 补完本周遗留 + Git 提交复盘 + 2–3 道 C++ LeetCode + 3 道 AIInfraGuide 面试宝典 |

---

## Week 1 进度清单

### 训练侧 (`training/week1/`)
- [ ] **Day 1（周一）**：PyTorch 张量内存与 Autograd 底层（[exercise.py](training/week1/day1_pytorch_memory/exercise.py) / [test_day1.py](training/week1/day1_pytorch_memory/test_day1.py)）
- [ ] **Day 3（周三）**：纯手写 PyTorch 标准训练模板（[train_template.py](training/week1/day3_train_template/train_template.py) / [test_day3.py](training/week1/day3_train_template/test_day3.py)）
- [ ] **Day 5（周五）**：精读 MiniMind 模型结构与 Tensor Shape 流转（[shape_trace_template.md](training/week1/day5_minimind_shapes/shape_trace_template.md)）

### 推理侧 (`inference/week1/`)
- [ ] **Day 2（周二）**：GPU 硬件概论 + CUDA Vector Add 有效带宽实测（[vector_add.cu](inference/week1/day2_cuda_vector_add/vector_add.cu)）
- [ ] **Day 4（周四）**：合并访存（Coalescing）与 `float4` 向量化读写对比（[coalescing_vec4.cu](inference/week1/day4_coalescing_vec4/coalescing_vec4.cu)）
- [ ] **Day 6（周六）**：Reduce 三版本演进（Global → Shared → Warp Shuffle）+ PyTorch C++ 扩展绑定（[reduce.cu](inference/week1/day6_reduce_and_binding/reduce.cu) / [bind_torch.py](inference/week1/day6_reduce_and_binding/bind_torch.py)）

### 周日复盘 (`notes/`)
- [ ] **Day 7（周日）**：完成 [week1_review.md](notes/week1_review.md) 与代码推送

---

## 算力节约规范（300 Colab CU / 月）

1. **本地写代码、调语法**：Python 单测（CPU 可跑的部分）与文档阅读全部在本地完成，不消耗任何 CU。
2. **Colab 仅跑 GPU 实验**：打开 [colab/run_on_colab.ipynb](colab/run_on_colab.ipynb)，切到 **L4 GPU** 跑 CUDA 编译测速或 PyTorch GPU 实验，跑完立刻记录数据并 **Disconnect and delete runtime**。
3. **每日提交**：每完成一天练习，把实测数据填回对应 `README.md` / `notes/` 并做一次 `git commit`。

## 目录结构

```text
.
├── colab/                  # Colab 一键启动与 GPU 验证 Notebook
├── training/               # 训练侧（周一/三/五）
│   └── week1/
│       ├── day1_pytorch_memory/
│       ├── day3_train_template/
│       └── day5_minimind_shapes/
├── inference/              # 推理侧（周二/四/六，紧跟 AIInfraGuide）
│   └── week1/
│       ├── day2_cuda_vector_add/
│       ├── day4_coalescing_vec4/
│       └── day6_reduce_and_binding/
└── notes/                  # 月计划速查表、每周复盘与面试题笔记
```
