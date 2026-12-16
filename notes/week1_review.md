# Week 1 复盘与自测记录

> 建议在周日花 2–2.5 小时完成：补遗留（1h）+ 整理本表与推送 GitHub（0.5h）+ 刷题与面试宝典（1h）。

## 1. 本周实测数据汇总

### 训练侧（PyTorch & MiniMind）
- Day 1 `test_day1.py` 是否全部通过：- [ ]
- Day 3 `test_day3.py`（含断点续训一致性）是否全部通过：- [ ]
- Day 5 MiniMind 模型总参数量 & 关键层维度是否全部核对完成：- [ ]
- 本周在 PyTorch 上踩过的最大坑：
  - （写下报错/误解与根因）

### 推理侧（CUDA & GPU 硬件，Colab L4）
| 实验 | 版本 | 耗时 (ms) | 有效带宽 (GB/s) | 占 L4 理论峰值(~300 GB/s)比例 |
| :--- | :--- | :---: | :---: | :---: |
| Day 2 Vector Add | Naive FP32 | | | |
| Day 4 Coalescing | Naive Coalesced | | | |
| Day 4 Coalescing | `float4` 向量化 | | | |
| Day 4 Coalescing | 非合并访存（Strided） | | | |
| Day 6 Reduce | V1 Global Memory | | | |
| Day 6 Reduce | V2 Shared Memory | | | |
| Day 6 Reduce | V3 Warp Shuffle | | | |
| Day 6 Reduce | PyTorch `torch.sum` | | | |

---

## 2. 硬件与概念默写检查（闭卷回答）

1. **GPU 存储层级**：从快到慢排序 `Register / Shared Memory / L1 / L2 / HBM`，分别说明作用域（Thread / Block / Grid）。
   - 答：
2. **Warp 与 SIMT**：为什么一个 Block 的线程数通常设成 32 的整数倍（如 128/256）？什么是 Warp Divergence？
   - 答：
3. **PyTorch `view` vs `reshape`**：什么时候 `view` 会报错？`transpose()` 之后为什么通常要 `.contiguous()`？
   - 答：
4. **混合精度与梯度累积**：在梯度累积 `accum_steps=4` 时，为什么 Loss 要除以 4？`optimizer.zero_grad(set_to_none=True)` 比默认 `False` 好在哪里？
   - 答：

---

## 3. C++ LeetCode & AIInfraGuide 面试宝典打卡

### 本周 C++ LeetCode（2–3 题）
1. 题号 / 题名：________｜思路与复杂度：________
2. 题号 / 题名：________｜思路与复杂度：________
3. 题号 / 题名：________｜思路与复杂度：________

### 本周 AIInfraGuide 面试宝典（3 题）
1. 题目：________｜核心要点：________
2. 题目：________｜核心要点：________
3. 题目：________｜核心要点：________

## 4. 本周 Colab 算力消耗
- 本周消耗 CU：____ / 预算 8–10 CU
- 剩余本月 CU：____
