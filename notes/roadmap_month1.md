# 第 1 个月双轨学习日程速查表（每天 2–2.5 小时）

> 节奏：**周一/三/五 = 训练侧**｜**周二/四/六 = 推理侧（紧跟 [AIInfraGuide](https://caomaolufei.github.io/AIInfraGuide/guides)）**｜**周日 = 缓冲 + 复盘 + 刷题**  
> 本月预估总算力：**55–75 Colab CU**

## Week 1：双轨筑基（~8–10 CU）
- **周一（训练）**：PyTorch 张量底层（`stride`/`contiguous`/`view` vs `reshape`/`einsum`/`no_grad` vs `inference_mode`/显存观察）
- **周二（推理）**：AIInfraGuide 模块一（GPU 硬件概论）+ 模块二（CUDA 编程入门）→ L4 跑 Vector Add 测有效带宽
- **周三（训练）**：纯手写 PyTorch 标准训练模板（DataLoader + bf16 AMP + 梯度累积 + 梯度裁剪 + Cosine LR + Checkpoint）
- **周四（推理）**：AIInfraGuide 模块二（CUDA 性能优化基础）→ `float4` 向量化 + 合并 vs 非合并访存对比
- **周五（训练）**：精读 MiniMind 模型结构源码，画出完整 Tensor Shape 流转表
- **周六（推理）**：AIInfraGuide 模块二（经典算子：Reduce）→ Global/Shared/Warp Shuffle 三版本 + PyTorch 绑定
- **周日（复盘）**：补遗留 + Git 提交 + 2 道 C++ LeetCode + 3 道面试宝典

## Week 2：核心手写（~10–15 CU）
- **周一（训练）**：脱稿手写 `RMSNorm` + `RoPE` + `GQA` + `SwiGLU` 并跑通单测
- **周二（推理）**：AIInfraGuide 模块二（Softmax）→ CUDA 手写 Row-wise Safe Softmax & 推导 Online Softmax
- **周三（训练）**：精读 MiniMind SFT 数据代码（Chat Template、`-100` Label Mask、Padding Mask）
- **周四（推理）**：CUDA 手写 Fused RMSNorm，绑定 PyTorch 对比 Eager 实现耗时
- **周五（训练）**：Colab L4 跑通 MiniMind 小规模 SFT，接入 WandB 监控曲线
- **周六（推理）**：AIInfraGuide 模块二（GEMM）→ 手写 Naive & Tiled SGEMM，算 GFLOPS 对比 cuBLAS
- **周日（复盘）**：总结 Memory-bound vs Compute-bound 算子表 + 刷题 + 面试宝典

## Week 3：后训练核心算法 ∥ Attention、Profiling 与 KV Cache（~10–12 CU）
- **周一（训练）**：纯 PyTorch 手写 `LoRALinear`（初始化、缩放、冻结、`merge_weights`）
- **周二（推理）**：AIInfraGuide 模块二（Attention / FlashAttention）→ PyTorch 模拟分块 FlashAttention 数值对齐
- **周三（训练）**：纯 PyTorch 手写 `DPO Loss`（Policy vs Ref sequence logprob、Prompt mask、$\beta$）
- **周四（推理）**：AIInfraGuide 模块二（Profiling 工具链）→ `torch.profiler` + `nsys profile` 本地读 Trace
- **周五（训练）**：纯 PyTorch 手写 `GRPO` 核心逻辑（Group 采样、组内 Advantage 归一化、Clip + `k3` KL）
- **周六（推理）**：AIInfraGuide 模块四（推理基础 + KV Cache）→ 给手写 LLM 补上 Prefill + Decode KV Cache
- **周日（复盘）**：整理推导笔记 + 刷题 + 面试宝典

## Week 4：真实模型闭环（~25–35 CU）
- **周一（训练）**：Qwen2.5-1.5B 显存手算 vs 实测 + 搭轻量评测集（GSM8K 200 题 / Countdown）测 Base Pass@1
- **周二（推理）**：AIInfraGuide 模块四（PagedAttention & Continuous Batching）画 Block Table 与调度图
- **周三（训练）**：Unsloth / TRL 跑通 Qwen2.5-1.5B LoRA SFT 基线并评测对比
- **周四（推理）**：AIInfraGuide 模块四（vLLM 框架）→ Colab L4 压测 vLLM vs HF `generate()`（TTFT/TPOT/吞吐）
- **周五（训练）**：Unsloth / TRL 跑通 Qwen2.5-1.5B GRPO 小实验（150–250 steps）+ 统计 Rollout vs 训练耗时占比
- **周六（推理）**：AIInfraGuide 模块四（量化 / 投机解码 / PD 分离概览）梳理推理优化全局知识图谱
- **周日（验收）**：完善全月 README + 1 小时闭卷手撕自测（GQA+KV Cache、CUDA Softmax、DPO Loss、PagedAttention）
