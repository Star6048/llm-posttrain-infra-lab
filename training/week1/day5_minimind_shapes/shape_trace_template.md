# Week 1 - Day 5（周五·训练侧）：精读 MiniMind 模型结构与 Tensor Shape 流转

> **建议耗时**：2 小时（纯本地阅读与推导，**0 CU 消耗**）  
> **目标**：把现代 Decoder-only LLM（Llama / Qwen / MiniMind 架构）的每一行张量变换彻底印在脑子里，为下周周一脱稿手写 `RMSNorm + RoPE + GQA + SwiGLU` 做好准备。

## 1. 拉取参考仓库（只读学习，不提交进本仓库）

```bash
# 建议克隆到本仓库外的目录，或 _scratch/（已被 .gitignore 忽略）
git clone https://github.com/jingyaogong/minimind.git _scratch/minimind
```

重点精读文件：`_scratch/minimind/model/model_minimind.py`（只看 Dense 架构部分，MoE 可先扫一眼留到后续）。

---

## 2. 符号约定

假设一个 Batch 的配置如下：
- `B`: batch_size
- `S`: seq_len（序列长度）
- `V`: vocab_size（词表大小）
- `D`: hidden_size（隐藏层维度）
- `H`: num_attention_heads（Query 头数）
- `H_kv`: num_key_value_heads（GQA 的 KV 头数，满足 `H % H_kv == 0`，令 `n_rep = H // H_kv`）
- `d`: head_dim = `D // H`
- `I`: intermediate_size（SwiGLU FFN 中间维度）

---

## 3. 请边读源码边填写完整 Tensor Shape 流转表

| 阶段 / 模块 | 输入 Shape | 权重 Shape | 输出 Shape | 核心操作 / 备注 |
| :--- | :--- | :--- | :--- | :--- |
| Token Embedding (`embed_tokens`) | `(B, S)` | | | 查表，是否与 `lm_head` 共享权重？ |
| Pre-Attention `RMSNorm` | `(B, S, D)` | | | 为什么比 LayerNorm 少算什么？ |
| `q_proj` | `(B, S, D)` | | | 再 `view + transpose` 成什么形状？ |
| `k_proj` / `v_proj` | `(B, S, D)` | | | 注意 `H_kv` 与 `H` 的区别 |
| `apply_rotary_pos_emb` (RoPE) | `Q: ?`, `K: ?` | `cos/sin: ?` | | 为什么 V 不加 RoPE？ |
| KV Cache 拼接（Decode 阶段） | `past_k: ?`, `k: ?` | — | | 拼接在哪个维度 (`dim=?`)？ |
| `repeat_kv` (GQA) | `(B, H_kv, S_kv, d)` | — | | 内存是拷贝还是广播？ |
| Attention Score `Q @ K^T / sqrt(d)` | | — | | 加 Causal Mask 前后数值怎么变？ |
| Attention Output `attn @ V` | | — | | `transpose + contiguous + view` 回 `(B, S, D)` |
| `o_proj` + Residual | `(B, S, D)` | | | |
| Pre-FFN `RMSNorm` | `(B, S, D)` | | | |
| SwiGLU FFN (`gate_proj`, `up_proj`, `down_proj`) | `(B, S, D)` | `gate: ?`, `up: ?`, `down: ?` | | 公式：`down(SiLU(gate(x)) * up(x))` |
| Final `RMSNorm` + `lm_head` | `(B, S, D)` | | `(B, S, V)` | |

---

## 4. 精读必答的 5 个关键问题（面试高频）

1. **为什么现代 LLM 普遍用 Pre-Norm（RMSNorm 在子层前）而不是原始 Transformer 的 Post-Norm？**
   - 答：
2. **GQA 相比 MHA 到底省了训练算力，还是主要省了推理显存（KV Cache）？具体省了多少倍？**
   - 答：
3. **RoPE 的相对位置性质是如何通过复数乘法 / 旋转矩阵体现的？外推时为什么要做 YaRN / NTK 缩放？**
   - 答：
4. **SwiGLU 为什么有 3 个线性层（`gate`, `up`, `down`），而标准 FFN 只有 2 个？为了保持总参数量近似不变，中间维度 `I` 通常设成 `D` 的多少倍（如 `8/3 * D`）？**
   - 答：
5. **计算一下 MiniMind 默认小模型（查看其 `MiniMindConfig`）的总参数量，并核对与 `sum(p.numel() for p in model.parameters())` 是否一致：**
   - 你的手算结果：________
   - 代码实测结果：________
