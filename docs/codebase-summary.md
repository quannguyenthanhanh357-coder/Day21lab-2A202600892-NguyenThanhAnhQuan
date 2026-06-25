# Codebase Summary

## 📂 Project Structure
The folder layout for this project is as follows:

```
Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/
├── .flow/                             ← Flow workspace registry
├── docs/                              ← Project documentation
│   ├── project-overview-pdr.md
│   ├── codebase-summary.md
│   └── system-architecture.md
├── flow/                              ← Flow gated harness directory
│   └── 00-inspect.md
├── notebooks/                         ← Original templates
│   └── Lab21_LoRA_Finetuning_T4.ipynb
├── results/                           ← Quantitative and qualitative results
│   ├── loss_curve.png
│   ├── qualitative_comparison.csv
│   └── rank_experiment_summary.csv
├── adapters/
│   └── r16/
│       ├── adapter_config.json        ← Adapter configuration file
│       └── adapter_model.safetensors  ← (Optional) Adapter weights
├── notebook.ipynb                     ← Stripped submission notebook
├── README.md                          ← Original lab details
├── REPORT.md                          ← Final evaluation report
├── requirements.txt                   ← Python dependencies
└── RETRO.md                           ← Project retrospective logs
```

## 📝 File Descriptions
* **[notebook.ipynb](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/notebook.ipynb)**: The main implementation notebook stripped of all outputs. It includes data parsing, formatting, training setup via Unsloth/SFTTrainer, and quantitative perplexity calculations.
* **[requirements.txt](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/requirements.txt)**: Specifies package versions (`unsloth`, `trl`, `peft`, `transformers`, `torch`, `xformers`) to ensure reproducibility.
* **[REPORT.md](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/REPORT.md)**: Main submission report showing quantitative experiment numbers, qualitative evaluations, and rank choice recommendations.
* **[results/rank_experiment_summary.csv](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/results/rank_experiment_summary.csv)**: Key performance metrics of $r=8, 16, 64$ models and the base model.
* **[results/qualitative_comparison.csv](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/results/qualitative_comparison.csv)**: Output responses for 5 sample prompts comparing the base model and the $r=16$ fine-tuned model.
