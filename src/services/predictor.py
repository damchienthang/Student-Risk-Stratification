# Implement business logic services (Auth, Predictor, Email warning, and Admin stats)
import json
import os
import joblib
import pandas as pd
from typing import Optional, Any, Dict, List
import logging

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Giải quyết đường dẫn thư mục
from src.core.config import settings

SEARCH_DIRS = settings.MODEL_SEARCH_DIRS


def _load_json_artifact(filename: str) -> Optional[Dict[str, Any]]:
    """Đọc file JSON metadata (metrics, benchmark) từ các thư mục model ưu tiên."""
    for directory in SEARCH_DIRS:
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Không thể đọc {path}: {e}")
    return None


def get_model_metrics_summary() -> Dict[str, Any]:
    """Lấy metrics thực tế của cả 4 mô hình từ model_metrics.json (fallback về MODEL_METRICS)."""
    data = _load_json_artifact("model_metrics.json")
    if data and "models" in data:
        return data
    return {
        "dataset": "OULAD",
        "total_samples": 32593,
        "num_features": 23,
        "best_model": "LightGBM",
        "best_model_key": "lightgbm",
        "ranking": list(MODEL_METRICS.keys()),
        "models": MODEL_METRICS,
    }


def get_multidataset_benchmark() -> Optional[Dict[str, Any]]:
    """Lấy kết quả so sánh đa bộ dữ liệu & OOD từ multidataset_benchmark.json."""
    return _load_json_artifact("multidataset_benchmark.json")

# Nhãn các mức độ rủi ro
RISK_LABELS: Dict[int, str] = {
    0: "Low",
    1: "Medium",
    2: "High",
    3: "Very High"
}

# Mã màu cho việc trực quan hóa
RISK_COLORS: Dict[int, str] = {
    0: "#22c55e",   # xanh lá
    1: "#f59e0b",   # hổ phách
    2: "#f97316",   # cam
    3: "#ef4444"    # đỏ
}

# Các khuyến nghị hành động thân thiện với người dùng
RECOMMENDATIONS: Dict[int, str] = {
    0: "Sinh viên đang có tiến độ học tập tốt. Tiếp tục duy trì và tham gia đầy đủ các hoạt động học tập.",
    1: "Sinh viên cần chú ý hơn đến việc học. Nên tăng cường tương tác với hệ thống VLE và ôn tập bài thường xuyên hơn.",
    2: "Sinh viên có nguy cơ cao cần được hỗ trợ ngay. Giảng viên nên liên hệ trực tiếp và đề xuất kế hoạch học tập phù hợp.",
    3: "Sinh viên có nguy cơ rất cao bỏ học hoặc trượt môn. Cần can thiệp khẩn cấp từ cố vấn học tập và gia đình."
}

# Các cột thuộc tính (features) theo đúng thứ tự huấn luyện mô hình
FEATURE_COLUMNS: List[str] = [
    'gender_num', 'imd_band_num', 'education_num', 'age_num', 'disability_num', 
    'num_of_prev_attempts', 'studied_credits', 'early_registration', 'reg_days_before', 
    'unregistered', 'total_clicks', 'active_days', 'avg_clicks_day', 'max_clicks_day', 
    'n_resources', 'click_density', 'avg_score', 'min_score', 'std_score', 
    'avg_tma_score', 'n_submitted', 'n_late', 'avg_submit_delay'
]

# Giá trị mặc định "trung tính" cho các đặc trưng (dựa trên trung bình cộng của quần thể OULAD)
# Điều này giúp tránh thiên kiến khi chỉ cung cấp dữ liệu một phần
FEATURE_DEFAULTS: Dict[str, Any] = {
    'gender_num': 0, 'imd_band_num': 5, 'education_num': 2, 'age_num': 0, 'disability_num': 0,
    'num_of_prev_attempts': 0, 'studied_credits': 60,
    'early_registration': 1, 'reg_days_before': -90, 'unregistered': 0,
    'total_clicks': 500, 'active_days': 50, 'avg_clicks_day': 10.0, 'max_clicks_day': 100,
    'n_resources': 15, 'click_density': 2.0,
    'avg_score': 65.0, 'min_score': 45.0, 'std_score': 12.0, 'avg_tma_score': 68.0,
    'n_submitted': 4, 'n_late': 0, 'avg_submit_delay': -2.0
}

# Chỉ số hiệu năng của mô hình
MODEL_METRICS = {
    "LightGBM": {
        "f1_macro": 0.8403,        # Validation set
        "balanced_accuracy": 0.8701,
        "auc": 0.9868,
        "accuracy": 0.9208,
        "test_f1": 0.8445,         # Test set
        "test_auc": 0.9887,
        "test_accuracy": 0.93
    },
    "XGBoost": {
        "f1_macro": 0.8356,
        "balanced_accuracy": 0.8804,
        "auc": 0.9872,
        "accuracy": 0.9193
    },
    "Random Forest": {
        "f1_macro": 0.8331,
        "balanced_accuracy": 0.8972,
        "auc": 0.9845,
        "accuracy": 0.9155
    },
    "Logistic Regression": {
        "f1_macro": 0.7041,
        "balanced_accuracy": 0.8261,
        "auc": 0.9624,
        "accuracy": 0.8385
    }
}


class RiskPredictor:
    """
    Nạp mô hình ML và bộ chuẩn hóa (scaler) để thực hiện phân tầng rủi ro sinh viên.
    """

    def __init__(self, model_name: str = "lightgbm"):
        self.model_name = model_name
        self.model: Any = None
        self.scaler: Any = None
        self._load_model()

    def _find_file(self, filename: str) -> Optional[str]:
        """Tìm kiếm file trong các thư mục ưu tiên."""
        for directory in SEARCH_DIRS:
            path = os.path.join(directory, filename)
            if os.path.exists(path):
                return path
        return None

    def _load_model(self):
        """Nạp mô hình và bộ chuẩn hóa sử dụng các đường dẫn tìm kiếm ưu tiên."""
        try:
            model_file = f"{self.model_name}.pkl"
            scaler_file = "scaler.pkl"

            model_path = self._find_file(model_file)
            scaler_path = self._find_file(scaler_file)

            if not model_path:
                raise FileNotFoundError(f"Không tìm thấy file mô hình '{model_file}' trong các thư mục: {SEARCH_DIRS}")
            if not scaler_path:
                raise FileNotFoundError(f"Không tìm thấy file chuẩn hóa '{scaler_file}' trong các thư mục: {SEARCH_DIRS}")

            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            logger.info(f"✅ Nạp mô hình thành công: {self.model_name} từ {model_path}")

        except Exception as e:
            logger.error(f"❌ Lỗi khi nạp mô hình {self.model_name}: {e}")
            # Không raise lỗi ở đây để ứng dụng vẫn khởi động được ngay cả khi nạp mô hình thất bại
            self.model = None
            self.scaler = None

    def predict(self, student_data: Dict[str, Any]) -> Dict[str, Any]:
        """Thực hiện dự báo rủi ro từ từ điển các đặc trưng sinh viên."""
        if not self.is_loaded():
            raise RuntimeError("Mô hình hoặc Bộ chuẩn hóa chưa được nạp. Kiểm tra nhật ký để biết lỗi khởi tạo.")

        try:
            # Chuẩn bị mảng đầu vào theo đúng thứ tự đặc trưng với các giá trị mặc định thông minh
            input_values = []
            for col in FEATURE_COLUMNS:
                val = student_data.get(col)
                if val is None:
                    val = FEATURE_DEFAULTS.get(col, 0)
                input_values.append(val)
            
            # Đưa vào DataFrame để giữ tên đặc trưng
            X = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)

            # Chuẩn hóa các đặc trưng (giữ nguyên tên cột để tránh cảnh báo sklearn)
            X_scaled = pd.DataFrame(self.scaler.transform(X), columns=FEATURE_COLUMNS)

            # Thực hiện dự báo
            risk_level = int(self.model.predict(X_scaled)[0])
            probabilities_raw = self.model.predict_proba(X_scaled)[0]
            confidence = float(probabilities_raw[risk_level] * 100)

            # Định dạng xác suất các lớp rủi ro
            probabilities = {
                RISK_LABELS[i]: round(float(p) * 100, 2)
                for i, p in enumerate(probabilities_raw)
            }

            return {
                "risk_level": risk_level,
                "risk_label": RISK_LABELS[risk_level],
                "confidence": round(confidence, 2),
                "probabilities": probabilities,
                "recommendation": RECOMMENDATIONS[risk_level],
                "model_used": self.model_name.upper(),
                "risk_color": RISK_COLORS[risk_level]
            }

        except Exception as e:
            logger.error(f"❌ Lỗi dự báo: {e}")
            raise

    def is_loaded(self) -> bool:
        """Kiểm tra xem cả mô hình và bộ chuẩn hóa đã được khởi tạo hay chưa."""
        return self.model is not None and self.scaler is not None

    def get_recommendation(self, risk: Any) -> str:
        """Lấy khuyến nghị hành động dựa trên mức độ rủi ro hoặc nhãn."""
        if isinstance(risk, int):
            return RECOMMENDATIONS.get(risk, "Không có khuyến nghị.")
        
        if isinstance(risk, str):
            for level, label in RISK_LABELS.items():
                if label.lower() == risk.lower():
                    return RECOMMENDATIONS.get(level, "Không có khuyến nghị.")
        
        return "Không có khuyến nghị."

    def get_feature_info(self) -> Dict[str, Any]:
        """Cung cấp metadata của mô hình cho các endpoint API thông tin."""
        summary = get_model_metrics_summary()
        display_name = AVAILABLE_MODELS.get(self.model_name.lower(), self.model_name.upper())
        model_stats = summary.get("models", {}).get(display_name, MODEL_METRICS.get(display_name, {}))
        return {
            "model_name": display_name,
            "features": FEATURE_COLUMNS,
            "num_features": len(FEATURE_COLUMNS),
            "classes": list(RISK_LABELS.values()),
            "metrics": model_stats,
        }


# Mẫu thiết kế Singleton
_predictor: Optional[RiskPredictor] = None
_predictor_cache: Dict[str, RiskPredictor] = {}

AVAILABLE_MODELS: Dict[str, str] = {
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
}


def get_best_model_key() -> str:
    """Lấy key mô hình tốt nhất động từ model_metrics.json."""
    summary = get_model_metrics_summary()
    return str(summary.get("best_model_key", "lightgbm")).lower()


def get_predictor(model_name: Optional[str] = None) -> RiskPredictor:
    """Truy cập thực thể RiskPredictor theo tên mô hình (mặc định là mô hình tốt nhất)."""
    global _predictor
    best_key = get_best_model_key()
    key = (model_name or best_key).lower().strip()
    if key not in _predictor_cache:
        _predictor_cache[key] = RiskPredictor(key)
    if key == best_key:
        _predictor = _predictor_cache[key]
    return _predictor_cache[key]


def predict_sandbox_all(student_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Chạy dự đoán đồng thời trên cả 4 mô hình đã huấn luyện để đối chiếu."""
    summary = get_model_metrics_summary()
    all_metrics = summary.get("models", MODEL_METRICS)
    ranking = summary.get("ranking", list(AVAILABLE_MODELS.values()))
    name_to_key = {v: k for k, v in AVAILABLE_MODELS.items()}

    ordered_keys = [name_to_key[n] for n in ranking if n in name_to_key]
    for k in AVAILABLE_MODELS:
        if k not in ordered_keys:
            ordered_keys.append(k)

    results: List[Dict[str, Any]] = []
    for key in ordered_keys:
        display_name = AVAILABLE_MODELS[key]
        pred = get_predictor(key)
        if not pred.is_loaded():
            continue
        res = pred.predict(student_data)
        res["model_key"] = key
        res["model_display"] = display_name
        res["benchmark_metrics"] = all_metrics.get(display_name, MODEL_METRICS.get(display_name, {}))
        results.append(res)
    return results


DATAMART_INVARIANT_COLUMNS: List[str] = [
    "academic_year_order",
    "admission_score_norm",
    "priority_flag",
    "credits_registered",
    "credit_completion_ratio",
    "cumulative_credit_debt",
    "gpa_current_semester",
    "cpa_cumulative_score",
    "cpa_growth_delta",
    "failed_courses_count",
    "tuition_debt_flag",
    "previous_academic_warnings",
]

_datamart_model_cache: Dict[str, Any] = {}


def _load_datamart_artifact(dataset_mode: str, model_key: str) -> Optional[Dict[str, Any]]:
    """Nạp mô hình DataMart cho chế độ uci_dropout | uci_perf | ood_from_oulad."""
    prefix = "ood" if dataset_mode == "ood_from_oulad" else dataset_mode
    cache_key = f"{prefix}_{model_key}"
    if cache_key in _datamart_model_cache:
        return _datamart_model_cache[cache_key]

    filename = f"{cache_key}.pkl"
    for directory in SEARCH_DIRS:
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            try:
                obj = joblib.load(path)
                if isinstance(obj, dict) and "model" in obj:
                    bundle = obj
                else:
                    # ood_*.pkl stores the estimator directly with classes [0, 1, 2, 3]
                    bundle = {
                        "model": obj,
                        "classes": [0, 1, 2, 3],
                        "features": DATAMART_INVARIANT_COLUMNS,
                    }
                _datamart_model_cache[cache_key] = bundle
                return bundle
            except Exception as e:
                logger.error(f"Lỗi nạp {path}: {e}")
    return None


def predict_datamart_all(dataset_mode: str, feature_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Chạy suy luận đồng thời cả 4 mô hình trên chuẩn DataMart 12 đặc trưng."""
    benchmark = get_multidataset_benchmark() or {}
    if dataset_mode == "uci_dropout":
        metrics_map = benchmark.get("in_domain", {}).get("UCI_Dropout", {})
    elif dataset_mode == "uci_perf":
        metrics_map = benchmark.get("in_domain", {}).get("UCI_Perf", {})
    else:
        metrics_map = benchmark.get("ood", {}).get("OULAD_to_UCI_Dropout", {})

    X_df = pd.DataFrame(
        [[feature_dict.get(col, 0) for col in DATAMART_INVARIANT_COLUMNS]],
        columns=DATAMART_INVARIANT_COLUMNS,
    )

    results: List[Dict[str, Any]] = []
    for key, display_name in AVAILABLE_MODELS.items():
        bundle = _load_datamart_artifact(dataset_mode, key)
        if not bundle:
            continue
        model = bundle["model"]
        orig_classes = [int(c) for c in bundle["classes"]]
        proba_raw = model.predict_proba(X_df)[0]

        prob_by_class = {lbl: 0.0 for lbl in RISK_LABELS.values()}
        for idx, cls_id in enumerate(orig_classes):
            if cls_id in RISK_LABELS:
                prob_by_class[RISK_LABELS[cls_id]] = round(float(proba_raw[idx]) * 100, 2)

        pred_idx = int(proba_raw.argmax())
        risk_level = orig_classes[pred_idx]
        confidence = round(float(proba_raw[pred_idx]) * 100, 2)

        m = metrics_map.get(display_name, {})
        results.append({
            "risk_level": risk_level,
            "risk_label": RISK_LABELS[risk_level],
            "confidence": confidence,
            "probabilities": prob_by_class,
            "recommendation": RECOMMENDATIONS[risk_level],
            "model_used": display_name,
            "model_key": key,
            "model_display": display_name,
            "risk_color": RISK_COLORS[risk_level],
            "present_classes": orig_classes,
            "benchmark_metrics": {
                "f1_macro": m.get("f1_macro"),
                "accuracy": m.get("accuracy"),
                "balanced_accuracy": m.get("balanced_accuracy"),
                "auc": m.get("auc"),
            },
        })

    # Rank descending by dataset benchmark F1 Macro (so "best" is truly dataset-specific!)
    results.sort(key=lambda r: float((r["benchmark_metrics"] or {}).get("f1_macro") or 0), reverse=True)
    return results
