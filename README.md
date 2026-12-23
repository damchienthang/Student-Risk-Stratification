# Student Risk Stratification — Cross-Domain OOD Generalization & RiskSight Web

Hệ thống phân tầng mức độ rủi ro học tập của sinh viên (4 mức: `Low`, `Medium`, `High`, `Very High`), tập trung vào bài toán **Tổng quát hóa Ngoài miền (Out-of-Distribution / Cross-Domain Generalization)** trên kiến trúc **DataMart 22 cột chuẩn hóa** theo quy chế đào tạo tín chỉ Việt Nam (Thông tư 08/2021/TT-BGDĐT), kèm ứng dụng web **RiskSight** (FastAPI + Jinja2 + SQLite).

---

## 1. Dữ Liệu & Kiến Trúc DataMart

Ba bộ dữ liệu chuẩn quốc tế được ánh xạ về cùng 22 cột trong [`data/processed/DataMart_Student_Risk_Flat_Master.csv`](data/processed/DataMart_Student_Risk_Flat_Master.csv) (tổng **34,253** mẫu):

| Nguồn (`dataset_source`) | Bối cảnh giáo dục | Số mẫu | Vai trò OOD |
| :--- | :--- | :---: | :--- |
| **OULAD** | Đại học từ xa / E-learning (UK) | 28,785 | Train / Validation |
| **UCI_Dropout** | Đại học tín chỉ (Bồ Đào Nha) | 4,424 | Test OOD 1 (Blind Predict) |
| **UCI_Perf** | Phổ thông K-12 (Cortez & Silva) | 1,044 | Test OOD 2 (Blind Predict) |

Chi tiết đặc tả schema và quy tắc ánh xạ xem tại:
- [`data/DataMart_ChuanHoa_Student_Risk_VN_v2.xlsx`](data/DataMart_ChuanHoa_Student_Risk_VN_v2.xlsx)
- [`ETL_How_Action.md`](ETL_How_Action.md)

---

## 2. Cấu Trúc Thư Mục

```text
.
├── data/
│   ├── DataMart_ChuanHoa_Student_Risk_VN_v2.xlsx
│   ├── raw/                        # OULAD, uci_dropout/, uci_student_performance/
│   └── processed/                  # *_datamart.csv & DataMart_Student_Risk_Flat_Master.csv
├── notebooks/
│   ├── 01_data_cleaning.ipynb      # Tiền xử lý thô OULAD
│   ├── 01B_ETL_OULAD.ipynb         # ETL OULAD → DataMart 22 cột
│   ├── 01C_ETL_UCI_Dropout.ipynb   # ETL UCI Dropout → DataMart 22 cột
│   ├── 01D_ETL_UCI_Perf.ipynb      # ETL UCI Perf → DataMart 22 cột
│   ├── 01B_ETL_DataMart.ipynb      # Gộp & QA Master DataMart
│   ├── 02B_eda_multidataset.py     # EDA so sánh 3 bộ dữ liệu
│   ├── 03_modeling.py              # Đánh giá 4 mô hình OULAD (23 đặc trưng) → model_metrics.json
│   ├── 04_multidataset_modeling.py # In-Domain & Zero-Shot OOD → multidataset_benchmark.json
│   └── models/                     # *.json (tracked) & *.pkl (gitignored, sinh lại khi chạy script)
├── src/                            # Backend FastAPI, services, schemas, web templates & static
├── visuals/                        # Biểu đồ EDA, đánh giá OULAD & Zero-Shot OOD
├── main.py                         # Entrypoint FastAPI web server (RiskSight)
├── ETL_How_Action.md               # Tài liệu kỹ thuật ETL & OOD alignment
├── requirements.txt
└── README.md
```

---

## 3. Tóm Tắt Kết Quả Thực Nghiệm

- **OULAD (23 đặc trưng, Validation / Test):** LightGBM dẫn đầu Validation F1 (`84.03%`), XGBoost nhỉnh hơn trên Test F1 (`84.98%`) & AUC (`98.89%`), Random Forest dẫn đầu Balanced Accuracy (`89.86%`). Chi tiết lưu tại `notebooks/models/model_metrics.json`.
- **In-Domain & Zero-Shot OOD (12 đặc trưng bất biến):** Trên `UCI_Dropout` (nhãn thực tế `Graduate`/`Enrolled`/`Dropout`), Logistic Regression dẫn đầu cả In-Domain (`67.35%`) lẫn Zero-Shot OOD từ OULAD (`34.18%`). *(Lưu ý: `OULAD_datamart` và `UCI_Perf` có target-construction leakage từ ETL nên In-Domain F1 tiệm cận `100%`.)* Chi tiết lưu tại `notebooks/models/multidataset_benchmark.json`.

---

## 4. Cài Đặt & Chạy Thực Nghiệm / Web App

```bash
pip install -r requirements.txt

# 1. EDA đa nguồn & huấn luyện lại toàn bộ mô hình (sinh file *.pkl và *.json)
python notebooks/02B_eda_multidataset.py
python notebooks/03_modeling.py
python notebooks/04_multidataset_modeling.py

# 2. Khởi chạy web RiskSight (/, /sandbox, /model, /about, /admin)
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```
