# Week 1 - Day 6（周六·推理侧）：Reduce 三版本演进 + PyTorch 绑定

## 1. 今日阅读（45 分钟，本地 0 CU）
打开 [AIInfraGuide](https://caomaolufei.github.io/AIInfraGuide/guides) 精读：
- **模块二：CUDA 编程与算子优化 → 经典算子实现（Reduce）**

重点关注：
- 为什么折半归约时要从 `s = blockDim.x / 2` 递减，而不是相邻元素两两相加（Warp Divergence + Bank Conflict）？
- `__shfl_down_sync(0xffffffff, val, offset)` 如何在寄存器之间直接通信、省掉 Shared Memory 读写与同步？

## 2. 今日动手（1.5 小时，Colab L4 ~3 CU）
1. 补全 `reduce.cu` 中的 V1 / V2 / V3 三个版本，在 Colab L4 上运行对比：
   ```bash
   nvcc -O3 inference/week1/day6_reduce_and_binding/reduce.cu -o /tmp/reduce
   /tmp/reduce
   ```
2. 运行 `bind_torch.py`，体验将手写 CUDA Kernel 接入 PyTorch 并与 `torch.sum` 赛跑：
   ```bash
   python inference/week1/day6_reduce_and_binding/bind_torch.py
   ```
3. **进阶加餐**（如果还有 20 分钟）：在 V3 中结合 Day 4 的 **`float4` 向量化读取**，并尝试支持 `bf16` 输入 + `fp32` 累加（大模型里 RMSNorm / Softmax 的真实写法）。

## 3. 实验数据记录

| 版本 | 精度校验 | 平均耗时 (ms) | 有效带宽 (GB/s) |
| :--- | :---: | :---: | :---: |
| V1 Global Atomic | | | |
| V2 Shared Memory | | | |
| V3 Warp Shuffle | | | |
| PyTorch `torch.sum` | PASS | | |
