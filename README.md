# SLMtoForm: Trích xuất & Chuẩn hóa Dữ liệu Điền Biểu mẫu Tiếng Việt theo Lược đồ Động từ Văn bản Nhiễu bằng SLM

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.6%2Bcu124-ee4c2c.svg)](https://pytorch.org/)
[![Base Model](https://img.shields.io/badge/SLM-Qwen2.5--0.5B--Instruct-6f42c1.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![VRAM](https://img.shields.io/badge/Peak%20Inference%20VRAM-1.19%20GB-10b981.svg)](#)

Mã nguồn thực nghiệm, bộ dữ liệu benchmark khóa cứng, **2 adapter LoRA đã huấn luyện sẵn (`Iter 4a Max-F1` & `Iter 4b Safe-DPO`)**, biểu đồ 300 DPI và toàn văn bài báo khoa học (`.md`, `.docx`, `.tex`) cho bài toán **Schema-Conditioned Vietnamese Text-to-Form Alignment from Noisy Text using Quantized Small Language Models**.

---

## 1. Kết quả chính (Measured on GTX 1650 4 GB VRAM)

| Mô hình / Cấu hình | PhoATIS Clean (F1 / NHR) | PhoATIS No-Accent (F1 / NHR) | PhoATIS Chat-Noisy (F1 / NHR) | PhoNER Zero-Shot Clean (F1 / NHR) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `JointIDSF + PhoBERT-v2` (135M) | 91.49% / 1.12% | 12.66% / 4.01% | 12.34% / 5.29% | N/A | 1,849 MB |
| `Cascade (Restorer → JointIDSF)` | 90.97% / 1.12% | 90.77% / 1.12% | 84.65% / 1.28% | N/A | 1,849 MB |
| `GLiNER multi-v2.1` (209M, Zero-shot) | 12.17% / 0.80% | 5.29% / 0.16% | 3.58% / 0.00% | 26.13% / 8.41% | 1,142 MB |
| `Qwen2.5-0.5B` Gốc (3-shot) | 20.90% / 50.76% | 6.39% / 50.52% | 6.35% / 51.48% | 7.54% / 61.86% | 1,160 MB |
| `Qwen2.5-3B 4-bit` Gốc (3-shot) | 70.79% / 7.48% | 47.78% / 10.34% | 40.79% / 11.02% | 46.51% / 14.78% | 2,380 MB |
| **`Ours: Iter 4a (Max-F1, r=32)`** | **93.61% / 1.68%** | **86.84% / 3.45%** | **84.27% / 3.37%** | **38.32% / 4.87%** | **1,195 MB** |
| **`Ours: Iter 4b (Safe-DPO)`** | **89.45% / 1.12%** | **81.95% / 0.88%** | **81.09% / 0.72%** | **28.57% / 1.24%** | **1,195 MB** |

- **Đã đóng gói sẵn 2 mô hình LoRA trong repo** (chỉ cần clone về là chạy test/demo ngay, không cần train lại):
  - `slm_viet_form_research/checkpoints/qwen25_0_5b_iter4a_sft_full_r32/` — **Chế độ Max-F1** (tối ưu Recall/F1 cao nhất).
  - `slm_viet_form_research/checkpoints/qwen25_0_5b_iter4b_best_sft_dpo/` — **Chế độ Safe-DPO** (tối ưu chống bịa đặt vào ô trống, `NHR = 0.72%`, `100% Schema Compliance`).

---

## 2. Cấu trúc Thư mục

```text
SLMtoForm/
├── BAI_BAO_SLM_DIEN_FORM_TIENG_VIET.md     # Bài báo hoàn chỉnh (Markdown)
├── BAI_BAO_SLM_DIEN_FORM_TIENG_VIET.docx   # Bài báo hoàn chỉnh (Word, nhúng 5 hình 300 DPI)
├── BAI_BAO_SLM_DIEN_FORM_TIENG_VIET.tex    # Bài báo hoàn chỉnh (LaTeX chuẩn IEEEtran 2 cột)
├── run_trained_slm_demo.py                 # Chạy thử nghiệm thực tế đầu-cuối + xuất đơn Word .docx
├── create_template.py                      # Tạo mẫu đơn hành chính Word (.docx)
├── templates/don_xin_nghi_phep.docx        # Mẫu biểu mẫu hành chính
├── output/don_nghi_phep_slm_finetuned.docx # Kết quả biểu mẫu do SLM điền tự động
├── requirements.txt
└── slm_viet_form_research/
    ├── src/
    │   ├── schemas.py                      # Định nghĩa 82 khe PhoATIS & 10 thực thể PhoNER
    │   ├── noise_engine.py                 # Bộ sinh nhiễu 3 cấp độ (Clean / No-Accent / Chat-Noisy)
    │   ├── metrics.py                      # 7 tiêu chí đánh giá & Paired Bootstrap (1,000 resamples)
    │   ├── data_pipeline.py                # Tạo tập train SFT/DPO, benchmark test & trích xuất 7 đặc trưng
    │   ├── run_baselines.py                # Huấn luyện & đánh giá 7 cấu hình Baseline
    │   ├── train_and_optimize_slm.py       # Chuỗi huấn luyện QLoRA SFT + Symmetric Calibrated Anchor-DPO
    │   ├── generate_figures.py             # Sinh 5 biểu đồ nghiên cứu 300 DPI
    │   └── write_full_paper.py             # Tự động xuất bài báo .md và .docx từ JSON thực nghiệm
    ├── checkpoints/
    │   ├── qwen25_0_5b_iter4a_sft_full_r32/# Adapter LoRA Max-F1 (r=32) đã huấn luyện sẵn
    │   └── qwen25_0_5b_iter4b_best_sft_dpo/# Adapter LoRA Safe-DPO đã huấn luyện sẵn
    ├── data/processed/
    │   ├── benchmarks/                     # 7 tập Dev/Test khóa cứng (PhoATIS + PhoNER)
    │   └── dataset_and_feature_stats.json  # Thống kê 7 đặc trưng ngôn ngữ–cấu trúc
    ├── results/                            # Toàn bộ kết quả JSON thực nghiệm & dự đoán
    └── figures/                            # 5 biểu đồ khoa học 300 DPI
```

---

## 3. Cài đặt Môi trường

```bash
git clone https://github.com/NguyenNgocHoang-N23DCCN021-PTIT/SLMtoForm.git
cd SLMtoForm

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Cài PyTorch hỗ trợ CUDA 12.4 (hoặc CPU nếu không có GPU):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## 4. Hướng dẫn Sử dụng Nhanh

### A. Chạy thử ngay mô hình đã huấn luyện (Không cần train lại)
Chạy demo 4 kịch bản thực tế (đặt vé nhiễu nặng, hồ sơ y tế Zero-shot, đơn xin nghỉ phép xuất file Word `.docx`, và bẫy All-Null chống bịa đặt):

```bash
python run_trained_slm_demo.py
```

*(Tự động tải mô hình nền `Qwen/Qwen2.5-0.5B-Instruct` từ Hugging Face và nạp adapter LoRA `iter4b_best_sft_dpo` trong `slm_viet_form_research/checkpoints/`.)*

### B. Tự kéo bộ dữ liệu VinAI và tái tạo toàn bộ Pipeline (Train & Test từ đầu)

1. **Kéo 2 bộ dữ liệu gốc của VinAI:**
```bash
git clone https://github.com/VinAIResearch/JointIDSF.git slm_viet_form_research/data/raw/JointIDSF
git clone https://github.com/VinAIResearch/PhoNER_COVID19.git slm_viet_form_research/data/raw/PhoNER_COVID19
```

2. **Tạo dữ liệu SFT/DPO đa nhiễu & trích xuất 7 đặc trưng:**
```bash
python slm_viet_form_research/src/data_pipeline.py
```

3. **Chạy toàn bộ 4 nhóm Baseline (7 cấu hình):**
```bash
python slm_viet_form_research/src/run_baselines.py
```
*(Ghi chú: Baseline `Qwen2.5-3B` sử dụng [Ollama](https://ollama.com/) cục bộ với `ollama pull qwen2.5:3b`.)*

4. **Huấn luyện & đánh giá chuỗi SLM lặp (`Iter 1 → Iter 4b`) + kiểm định Paired Bootstrap:**
```bash
python slm_viet_form_research/src/train_and_optimize_slm.py
```
*(Mẹo: nếu muốn train lại từ đầu thay vì dùng checkpoint có sẵn, hãy đổi tên hoặc xóa thư mục tương ứng trong `slm_viet_form_research/checkpoints/`.)*

5. **Tái tạo toàn bộ 5 biểu đồ 300 DPI và xuất lại bài báo Word/Markdown:**
```bash
python slm_viet_form_research/src/generate_figures.py
python slm_viet_form_research/src/write_full_paper.py
```

---

## 5. Lưu ý Tối ưu Phần cứng trên GPU 4 GB (GTX 1650 / Turing `sm_75`)
- Trên GPU không có Tensor Cores (như NVIDIA GTX 1650), sử dụng lượng tử hóa **`4-bit NF4` kết hợp `bnb_4bit_compute_dtype=torch.float32`** cho tốc độ nhanh hơn **$6.33\times$** so với `FP16` (`1,344.7 ms` so với `8,515.7 ms`).
- Toàn bộ mã huấn luyện trong `train_and_optimize_slm.py` đã cấu hình sẵn `PagedAdamW8bit`, `batch_size=1`, `grad_accum=16` và tính trước *Reference Log-Probabilities* để giữ đỉnh VRAM dưới `2.0 GB` (an toàn dưới ngưỡng phân trang WDDM 3.5 GB trên Windows).

---

## 6. Nguồn Dữ liệu & Trích dẫn
- **PhoATIS & JointIDSF:** Dao, M. H., Truong, T. H., & Nguyen, D. Q. (INTERSPEECH 2021) — https://github.com/VinAIResearch/JointIDSF
- **PhoNER_COVID19:** Truong, T. H., Dao, M. H., & Nguyen, D. Q. (NAACL-HLT 2021) — https://github.com/VinAIResearch/PhoNER_COVID19
- **Base SLM:** Qwen2.5-0.5B-Instruct (Alibaba Qwen Team, 2024) — https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
