# Week 1 - Day 4（周四·推理侧）：合并访存与 `float4` 向量化读写

## 1. 今日阅读（1 小时，本地 0 CU）
打开 [AIInfraGuide](https://caomaolufei.github.io/AIInfraGuide/guides) 精读：
- **模块二：CUDA 编程与算子优化 → 性能优化基础**（重点看 Global Memory 合并访存、Cache Line / 128B Transaction、向量化访存 `LDG.E.128`、Shared Memory Bank Conflict）

## 2. 今日动手（1–1.5 小时，Colab L4 ~2 CU）
1. 补全 `coalescing_vec4.cu` 中的三个 Kernel：`copy_scale_coalesced`、`copy_scale_float4`、`copy_scale_strided`；
2. 在 Colab L4 编译运行：
   ```bash
   nvcc -O3 inference/week1/day4_coalescing_vec4/coalescing_vec4.cu -o /tmp/coalescing_vec4
   /tmp/coalescing_vec4
   ```
3. 进阶实验：把 `stride` 改成 `2 / 4 / 8 / 16 / 32`，观察带宽下降曲线。

## 3. 实验数据记录

| Kernel 版本 | 校验状态 | 平均耗时 (ms) | 有效带宽 (GB/s) | 相对 Coalesced 加速比 |
| :--- | :---: | :---: | :---: | :---: |
| Coalesced FP32 | | | | 1.00x |
| Vectorized `float4` | | | | |
| Strided (`stride=32`) | | | | |

**面试高频思考题**：
1. 同样读 64 MB 数据，为什么 `stride=32` 会慢数倍甚至十倍？（从 Warp 的 32 字节 Sector / 128 字节 Cache Line 事务数回答）
   - 答：
2. `float4` 向量化读取对首地址内存对齐有什么硬性要求？
   - 答：
