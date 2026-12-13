# 技术依据与课程对应

课程：课堂材料 `L8系统优化的两个案例.pdf` 第 35、48、49 页。
对应路径：基准 → 应用调优 → 系统/运行时诊断 → 算子优化 → 综合验证。

- Qwen 官方模型：https://huggingface.co/Qwen/Qwen3.5-0.8B
- 固定模型配置：https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json
- Transformers 官方文档：https://huggingface.co/docs/transformers/model_doc/qwen3_5
- 本项目适配的上游实现：https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/models/qwen3_5/modeling_qwen3_5.py
- FLA 原始实现：https://github.com/fla-org/flash-linear-attention
- SDPA 官方文档：https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- PyTorch Profiler：https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html

原始论文（已核对标题与 arXiv 标识）：

- Gated Delta Networks: Improving Mamba2 with Delta Rule，https://arxiv.org/abs/2412.06464 。作为混合架构与并行实现的背景，不把其他模型的质量结果移用到 Qwen3.5。
- FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness，https://arxiv.org/abs/2205.14135 。用于解释访存与分块思想；本实验的 FLA 是线性注意力库，不等同于 FlashAttention，也未声称 SDPA 实际选择了特定 FlashAttention 内核。

相关工作的跨硬件数字不直接当作本实验加速对照；本项目不是新注意力算法研究。
