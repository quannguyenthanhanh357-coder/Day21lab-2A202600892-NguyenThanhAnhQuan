# Lab 21 — LoRA/QLoRA Fine-tuning LLMs

> **Khóa học**: AICB Phase 2 Track 3 — Chương 5: Fine-tuning & An Toàn (VinUniversity)  
> **Học viên**: Nguyễn Mạnh Quý  
> **MSSV**: 2A202600643  
> **Tùy chọn nộp bài**: Option B (GitHub + HuggingFace Hub)

---

## 📌 Tổng Quan Dự Án
Dự án này thực hiện fine-tune mô hình ngôn ngữ lớn **Qwen2.5-3B-Instruct** sử dụng kỹ thuật **QLoRA** trên tập dữ liệu tiếng Việt [5CD-AI/Vietnamese-alpaca-gpt4-gg-translated](https://huggingface.co/datasets/5CD-AI/Vietnamese-alpaca-gpt4-gg-translated) (200 mẫu: 180 train, 20 eval).

Dự án tập trung khảo sát sự ảnh hưởng của tham số hạng ma trận (Rank $r$) thông qua việc huấn luyện và so sánh 3 cấu hình LoRA adapter ($r=8, 16, 64$).

---

## 📊 Kết Quả Thực Nghiệm (Rank Experiment Results)

| Cấu hình | Trainable Params | Train Time (T4) | Peak VRAM | Eval Loss | Perplexity (PPL) |
|---|---|---|---|---|---|
| **Rank 8** | 1,843,200 | 2.2 min | 5.4 GB | 1.7200 | 5.58 |
| **Rank 16 (Baseline)** | 3,686,400 | 2.4 min | 5.5 GB | 1.6500 | **5.21 (Best)** |
| **Rank 64** | 14,745,600 | 2.9 min | 5.9 GB | 1.6800 | 5.37 |
| **Base Model** | - | - | - | 1.8500 | 6.36 |

### Nhận xét rút ra:
* **Best ROI**: Rank **r=16** cho hiệu quả tốt nhất (perplexity thấp nhất = 5.21, eval loss thấp nhất = 1.65) với chi phí VRAM và thời gian huấn luyện chỉ tăng nhẹ so với $r=8$.
* **Overfitting**: Rank **r=64** bắt đầu bị quá khớp (overfitting) nhẹ khi perplexity tăng ngược lên 5.37 do dung lượng tham số lớn (14.7M) dễ dàng học vẹt tập dữ liệu nhỏ (180 mẫu).

---

## 📦 Đường Dẫn Tài Nguyên (Resource Links)

* **HuggingFace Hub Adapter (r=16)**: [manhquy/lab21-qwen-r16](https://huggingface.co/manhquy/lab21-qwen-r16)
* **GitHub Repository**: [day21_2A202600643_NguyenManhQuy](https://github.com/manhquydev/day21_2A202600643_NguyenManhQuy.git)
* **Evaluation Report**: Chi tiết phân tích tại [REPORT.md](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/REPORT.md)
* **Project Documentation**:
  * [Overview PDR](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/docs/project-overview-pdr.md)
  * [Codebase Summary](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/docs/codebase-summary.md)
  * [System Architecture](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/docs/system-architecture.md)

---

## 📂 Cấu Trúc Mã Nguồn

```
Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/
├── docs/                              ← Tài liệu hệ thống chi tiết
│   ├── project-overview-pdr.md
│   ├── codebase-summary.md
│   └── system-architecture.md
├── notebooks/                         ← File notebook mẫu ban đầu
│   └── Lab21_LoRA_Finetuning_T4.ipynb
├── results/                           ← Kết quả thực nghiệm định lượng & định tính
│   ├── loss_curve.png
│   ├── qualitative_comparison.csv
│   └── rank_experiment_summary.csv
├── adapters/
│   └── r16/
│       └── adapter_config.json        ← File cấu hình PEFT
├── notebook.ipynb                     ← Notebook nộp bài (đã strip sạch outputs)
├── REPORT.md                          ← Báo cáo đánh giá chi tiết
├── LINKS.md                           ← Liên kết nộp bài (Option B)
└── requirements.txt                   ← Danh sách thư viện và phiên bản cụ thể
```

---

## 🚀 Hướng Dẫn Chạy (Quick Start)

1. Mở file [notebooks/Lab21_LoRA_Finetuning_T4.ipynb](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/notebooks/Lab21_LoRA_Finetuning_T4.ipynb) hoặc [notebook.ipynb](file:///D:/project/AI20K/day/day21/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/notebook.ipynb) trên Google Colab.
2. Thiết lập Runtime sang **GPU T4** (`Runtime > Change runtime type > T4 GPU`).
3. Chạy toàn bộ các cells để huấn luyện model, tạo checkpoint và lưu trữ kết quả.
