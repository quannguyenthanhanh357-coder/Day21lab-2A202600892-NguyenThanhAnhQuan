# System Architecture — QLoRA Training Pipeline

This document explains the technical architecture of the QLoRA training pipeline used in this lab.

```
+-------------------------------------------------------------+
|                     Raw Input Dataset                       |
|        (5CD-AI/Vietnamese-alpaca-gpt4-gg-translated)        |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|                     Dataset Processing                      |
|       - Format to Alpaca Template (Inst, Input, Output)     |
|       - Analyze token lengths (p95 = 480 tokens)            |
|       - Split into 90% Training / 10% Evaluation            |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|                     Model Initialization                    |
| - Load Qwen2.5-3B-Instruct in NF4 4-bit Precision           |
| - Apply Double Quantization (save ~0.37 bits/parameter)     |
| - Load Tokenizer with correct pad_token and padding side     |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|                     LoRA Adapter Setup                      |
| - Target linear layers: q_proj, v_proj                      |
| - Configure ranks: r=8, r=16, r=64                         |
| - Alpha configured as lora_alpha = 2 * r                    |
| - Enable Gradient Checkpointing (reduce VRAM footprint)     |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|                          Training                           |
| - TRL SFTTrainer with Unsloth fast Triton/CUDA kernels       |
| - Paged AdamW 8-bit Optimizer (paged_adamw_8bit)            |
| - Warmup ratio: 10%, Cosine learning rate scheduler        |
+-------------------------------------------------------------+
```

## 🛠️ Key Technical Innovations
1. **NF4 (NormalFloat4) Quantization**: An information-theoretically optimal quantization format for normally distributed data (like neural network weights), yielding higher accuracy than standard 4-bit Float/Integer.
2. **Double Quantization (DQ)**: Quantizes the quantization constants of the 4-bit blocks, reducing the memory footprint by an additional 0.37 bits per parameter.
3. **Paged Optimizers**: Leverages NVIDIA unified memory to dynamically page optimizer states (Paged AdamW 8-bit) to CPU RAM during peak VRAM usage spikes, preventing Out-Of-Memory (OOM) crashes.
4. **Unsloth Speedups**: Uses highly-optimized Triton/CUDA manual autograd kernels to bypass PyTorch's slow Python autograd, reducing VRAM usage by up to 60% and speeding up training by 2-5x.
5. **Gradient Checkpointing**: Stashes intermediate activation tensors and re-computes them during the backward pass instead of caching all activations, saving massive VRAM during training.
