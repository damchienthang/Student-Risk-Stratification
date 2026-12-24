# Student Risk Stratification — Cross-Domain OOD Generalization & RiskSight Web

Hệ thống phân tầng mức độ rủi ro học tập của sinh viên (4 mức: `Low`, `Medium`, `High`, `Very High`), kết hợp bài toán **Tổng quát hóa Ngoài miền (Zero-Shot OOD)** trên kiến trúc **DataMart 22 cột chuẩn hóa** theo quy chế đào tạo tín chỉ Việt Nam (Thông tư 08/2021/TT-BGDĐT), **đối sánh 11 mô hình thuộc 6 hệ thuật toán**, **phân tích lỗi 6 chiều**, các kỹ thuật **ML hiện đại** (`TreeSHAP`, `Temperature Scaling`, `Conformal Prediction LAC`) và ứng dụng web **RiskSight** (FastAPI + Jinja2 + SQLite).

**Chạy trên Google Colab:**

| Notebook | Nội dung | Link |
| :--- | :--- | :---: |
| `02_eda_multidataset` | EDA so sánh 3 bộ dữ liệu | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1xFJ2FiCXioHGCyBr35uyQQuukKE6OwYg) |
| `04_multidataset_modeling` | In-Domain & Zero-Shot OOD | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/17uAqc_cIp0xQCQ-yVcFqg96jZ1yf0K44) |
| `05_benchmark_and_error_analysis` | 11 mô hình, phân tích lỗi, 5-Fold CV | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1wnOQ5vUl8azp0egSvASXdMaZkitUD16z?usp=sharing) |

---

## 1. Dữ Liệu & Kiến Trúc DataMart

Ba bộ dữ liệu chuẩn quốc tế được ánh xạ về cùng 22 cột trong [`data/processed/DataMart_Student_Risk_Flat_Master.csv`](data/processed/DataMart_Student_Risk_Flat_Master.csv) (tổng **34,253** mẫu):

| Nguồn (`dataset_source`) | Bối cảnh giáo dục | Số mẫu | Vai trò OOD |
| :--- | :--- | :---: | :--- |
| **OULAD** | Đại học từ xa / E-learning (UK) | 28,785 | Train / Validation |
| **UCI_Dropout** | Đại học tín chỉ (Bồ Đào Nha) | 4,424 | Test OOD 1 (Blind Predict) |
| **UCI_Perf** | Phổ thông K-12 (Cortez & Silva) | 1,044 | Test OOD 2 (Blind Predict) |

Chi tiết đặc tả schema và quy tắc ánh xạ:
- [`data/DataMart_ChuanHoa_Student_Risk_VN_v2.xlsx`](data/DataMart_ChuanHoa_Student_Risk_VN_v2.xlsx)
- [`ETL_How_Action.md`](ETL_How_Action.md)

---

## 2. Cấu Trúc Thư Mục

```text
.
├── data/
│   ├── DataMart_ChuanHoa_Student_Risk_VN_v2.xlsx
│   ├── raw/                                # OULAD, uci_dropout/, uci_student_performance/
│   └── processed/                          # *_datamart.csv & DataMart_Student_Risk_Flat_Master.csv
├── notebooks/
│   ├── 01_data_cleaning.ipynb              # Tiền xử lý thô & gán nhãn OULAD
│   ├── 01b_etl_oulad.ipynb                 # ETL OULAD → DataMart 22 cột
│   ├── 01c_etl_uci_dropout.ipynb           # ETL UCI Dropout → DataMart 22 cột
│   ├── 01d_etl_uci_perf.ipynb              # ETL UCI Perf → DataMart 22 cột
│   ├── 01e_etl_datamart_merge.ipynb        # Hợp nhất & QA Master DataMart
│   ├── 02_eda_multidataset.ipynb / .py     # EDA so sánh 3 bộ dữ liệu
│   ├── 03_modeling.py                      # Đánh giá 4 mô hình OULAD (23 đặc trưng) → model_metrics.json
│   ├── 04_multidataset_modeling.ipynb / .py# In-Domain & Zero-Shot OOD → multidataset_benchmark.json
│   ├── 05_benchmark_and_error_analysis.ipynb / .py  # 11 mô hình, lỗi 6 chiều, TreeSHAP, Calibration, LAC, 5-Fold CV
│   └── models/                             # *.json (tracked) & *.pkl (gitignored)
├── src/                                    # Backend FastAPI, SQLModel (3 bảng), services & RiskSight UI
├── visuals/                                # Biểu đồ EDA, benchmark, phân tích lỗi, ERD & ảnh UI
├── main.py                                 # Entrypoint FastAPI web server (RiskSight)
├── ETL_How_Action.md                       # Tài liệu kỹ thuật ETL & OOD alignment
├── requirements.txt
└── README.md
```

---

## 3. Tóm Tắt Kết Quả Thực Nghiệm

- **OULAD (23 đặc trưng, 4 mô hình cốt lõi tích hợp web):** LightGBM dẫn đầu Validation F1 (`84.03%`), XGBoost nhỉnh hơn trên Test F1 (`84.98%`) & AUC (`98.89%`), Random Forest dẫn đầu Balanced Accuracy (`89.86%`). Kết quả lưu tại `notebooks/models/model_metrics.json`.
- **In-Domain & Zero-Shot OOD (12 đặc trưng bất biến):** Trên `UCI_Dropout` (nhãn thực tế `Graduate`/`Enrolled`/`Dropout`), Logistic Regression dẫn đầu cả In-Domain (`67.35%`) lẫn Zero-Shot OOD từ OULAD (`34.18%`). Kết quả lưu tại `notebooks/models/multidataset_benchmark.json`.
- **Benchmark mở rộng 11 mô hình & Phân tích lỗi ([Google Colab](https://colab.research.google.com/drive/1wnOQ5vUl8azp0egSvASXdMaZkitUD16z?usp=sharing)):**
  - `HistGradientBoosting` đạt Macro F1 cao nhất trên OULAD Test (**`85.01%`**); `Stacking Ensemble` hạ tỷ lệ bỏ sót nguy hiểm xuống thấp nhất (**`2.86%`**); `Tabular ResNet` (PyTorch) đạt `78.61%`.
  - **Ablation Study** xác nhận rò rỉ cấu trúc nhãn ở `OULAD` (`0.90 → 0.35`) và `UCI_Perf` (`1.00 → 0.48`) khi bỏ tỷ lệ đạt TC, GPA và CPA, trong khi `UCI_Dropout` giữ nguyên (`0.67 → 0.67`).
  - **Kiểm định chéo phân tầng 5 vòng (Round 1–5, Mean ± Std):** trên OULAD, LightGBM đạt Macro F1 `85.00% ± 1.30%`, 4 mô hình dẫn đầu chênh nhau nhỏ hơn độ lệch chuẩn; trên UCI Dropout, Stacking Ensemble đạt `69.42% ± 1.47%`. Lớp thiểu số High là nguồn biến động chính (F1-High ± 3–5 điểm).
  - **ML hiện đại:** `Temperature Scaling` giảm `ECE` của LightGBM **77%** (`0.0219 → 0.0050`); `Split Conformal Prediction (LAC)` đạt độ phủ tổng thể **`92.70%`** ($\alpha=0.10$) và **`95.43%`** ($\alpha=0.05$). Chi tiết lưu tại `notebooks/models/benchmark_and_error_analysis.json`.

---

## 4. Cài Đặt & Chạy Thực Nghiệm / Web App

```bash
pip install -r requirements.txt

# 1. EDA đa nguồn, huấn luyện mô hình & phân tích lỗi mở rộng
python notebooks/02_eda_multidataset.py
python notebooks/03_modeling.py
python notebooks/04_multidataset_modeling.py
python notebooks/05_benchmark_and_error_analysis.py

# 2. Khởi chạy web RiskSight (CSDL SQLite 3 bảng: users, student_risk, inference_logs)
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```
