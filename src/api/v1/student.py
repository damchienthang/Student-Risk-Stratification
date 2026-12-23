from fastapi import APIRouter, Request, HTTPException
from sqlmodel import Session, select
from src.core.database import engine
from src.models.student_risk import StudentRisk
from src.services.student_service import student_service
from src.core.security import get_current_user, is_student
from src.schemas.student import DataMartSandboxRequest, SandboxPredictRequest
from src.services.predictor import (
    AVAILABLE_MODELS,
    MODEL_METRICS,
    get_predictor,
    predict_datamart_all,
    predict_sandbox_all,
)

router = APIRouter()


@router.post("/predict-sandbox")
async def predict_sandbox(payload: SandboxPredictRequest):
    """Dự đoán thử nghiệm trực tiếp từ 23 đặc trưng sinh viên (không yêu cầu đăng nhập)."""
    feature_dict = payload.features.model_dump()
    model_key = (payload.model_name or "best").lower().strip()
    if model_key == "best":
        from src.services.predictor import get_best_model_key
        model_key = get_best_model_key()

    if model_key not in AVAILABLE_MODELS and model_key != "all":
        raise HTTPException(status_code=400, detail=f"Mô hình không hợp lệ: {model_key}")

    comparison = predict_sandbox_all(feature_dict)
    if not comparison:
        raise HTTPException(status_code=503, detail="Chưa có mô hình nào được nạp. Vui lòng chạy notebooks/03_modeling.py.")

    if model_key == "all":
        primary = comparison[0]
    else:
        primary = next((r for r in comparison if r["model_key"] == model_key), None)
        if not primary:
            raise HTTPException(status_code=503, detail=f"Mô hình '{model_key}' chưa sẵn sàng.")

    is_correct = None
    if payload.actual_risk_level is not None:
        is_correct = (primary["risk_level"] == payload.actual_risk_level)

    return {
        "primary": primary,
        "comparison": comparison,
        "features": feature_dict,
        "actual_risk_level": payload.actual_risk_level,
        "is_correct": is_correct,
        "all_model_metrics": MODEL_METRICS,
    }


@router.post("/predict-sandbox-datamart")
async def predict_sandbox_datamart(payload: DataMartSandboxRequest):
    """Dự đoán thử nghiệm cho UCI Dropout, UCI Perf, hoặc Zero-Shot OOD (12 đặc trưng DataMart)."""
    mode = payload.dataset_mode.lower().strip()
    if mode not in ("uci_dropout", "uci_perf", "ood_from_oulad"):
        raise HTTPException(status_code=400, detail=f"Chế độ dữ liệu không hợp lệ: {mode}")

    model_key = (payload.model_name or "best").lower().strip()
    if model_key not in AVAILABLE_MODELS and model_key not in ("best", "all"):
        raise HTTPException(status_code=400, detail=f"Mô hình không hợp lệ: {model_key}")

    feature_dict = payload.features.model_dump()
    comparison = predict_datamart_all(mode, feature_dict)
    if not comparison:
        raise HTTPException(
            status_code=503,
            detail="Chưa có mô hình DataMart/UCI. Vui lòng chạy notebooks/04_multidataset_modeling.py.",
        )

    if model_key in ("best", "all"):
        primary = comparison[0]
    else:
        primary = next((r for r in comparison if r["model_key"] == model_key), comparison[0])

    is_correct = None
    if payload.actual_risk_level is not None:
        is_correct = (primary["risk_level"] == payload.actual_risk_level)

    return {
        "dataset_mode": mode,
        "primary": primary,
        "comparison": comparison,
        "features": feature_dict,
        "actual_risk_level": payload.actual_risk_level,
        "is_correct": is_correct,
    }


@router.get("/query/{student_id}")
async def query_student(student_id: str, request: Request):
    """Query student risk data by student ID (admin/student use)."""
    user_session = get_current_user(request)
    if not user_session:
        raise HTTPException(status_code=401, detail="Vui lòng đăng nhập")

    # Constraint: Student only queries themselves
    if is_student(user_session):
        if user_session["username"] != student_id:
            raise HTTPException(status_code=403, detail="Bạn chỉ có thể xem dữ liệu của chính mình")

    try:
        sid_int = int(student_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Mã sinh viên không hợp lệ")

    report = student_service.get_student_report(sid_int)
    if not report:
        raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên")
    
    return report
