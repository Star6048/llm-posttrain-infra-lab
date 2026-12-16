# Week 1 - Day 2（周二·推理侧）：GPU 硬件概论 + CUDA Vector Add 带宽实测

## 1. 今日阅读（1 小时，本地 0 CU）
打开 [AIInfraGuide](https://caomaolufei.github.io/AIInfraGuide/guides) 精读：
- **模块一：前置知识 → GPU 硬件概论**
- **模块二：CUDA 编程与算子优化 → CUDA 编程入门**

边读边在脑中建立映射：
- 软件概念：`Grid` → `Block` → `Warp (32 threads)` → `Thread`
- 硬件实体：`GPU` → `SM` → `Warp Scheduler / CUDA Core`
- 内存层级：`HBM (Global)` → `L2 Cache` → `L1 / Shared Memory` → `Register`

## 2. 今日动手（1–1.5 小时，Colab L4 ~2 CU）
1. 在本地补全 `vector_add.cu` 中的 `vector_add_kernel`；
2. 上传或 `git push` 后，打开 `colab/run_on_colab.ipynb` 切 L4 运行：
   ```bash
   nvcc -O3 inference/week1/day2_cuda_vector_add/vector_add.cu -o /tmp/vector_add
   /tmp/vector_add
   ```
3. 尝试把 `block_size` 分别改成 `64 / 128 / 256 / 512 / 1024`，观察耗时与带宽变化。

## 3. 实验数据记录

| GPU 型号 | `block_size` | 平均耗时 (ms) | 有效带宽 (GB/s) | 占理论峰值比例（L4 ≈ 300 GB/s） |
| :--- | :---: | :---: | :---: | :---: |
| | 128 | | | |
| | 256 | | | |
| | 512 | | | |

**思考题**：为什么 `N` 如果设太小（比如 `N = 1024`），测出来的“有效带宽”会非常低甚至失真？
- 答：
