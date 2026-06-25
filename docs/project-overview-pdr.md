# Project Overview — LoRA/QLoRA Fine-tuning Lab (Day 21)

## 📌 Context
This project contains the implementation of the **Day 21 QLoRA Fine-tuning Lab** (VinUniversity - AICB Course Phase 2 Track 3). The objective is to configure, train, and analyze parameter-efficient adapters (LoRA) on the quantized base model to adapt it for general instruction-following tasks in Vietnamese.

## 🎯 Objectives
1. **Model Adaptation**: Fine-tune the base model `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` using LoRA/QLoRA.
2. **Dataset**: Clean and format the `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated` dataset to Alpaca format.
3. **Rank Comparison**: Experiment with three ranks ($r=8$, $r=16$, $r=64$) to evaluate the trade-offs across trainable parameters, training time, peak VRAM usage, and perplexity.
4. **Clean Code**: Stripping execution outputs from the submit notebooks.

## 📊 Summary of Experiments
- **Best Adapter configuration**: Rank $r=16$ with $\alpha=32$ (scaling factor of 2) achieves the lowest perplexity of **5.21** on the evaluation set.
- **Overfitting at $r=64$**: Increasing rank to $64$ causes mild overfitting (perplexity increases from 5.21 to 5.37), showing diminishing returns on small datasets.
- **VRAM footprints**: Training is extremely efficient due to QLoRA (NF4 4-bit, Double Quantization, Paged Optimizers, and Gradient Checkpointing), maintaining peak VRAM around **5.4 GB to 5.9 GB** on Tesla T4 GPU.
