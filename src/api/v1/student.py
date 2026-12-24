from datetime import datetime
import json
from fastapi import APIRouter, Request, HTTPException
from sqlmodel import Session, select
from src.core.database import engine
from src.models.inference_log import InferenceLog
from src.models.student_risk import StudentRisk
from src.models.user import User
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


def _resolve_user_id(request: Request, session: Session):
    user_session = get_current_user(request)
    if not user_session:
        return None
    user = session.exec(select(User).where(User.username == user_session["username"])).first()
    return user.id if user else None


def _save_inference_log(
    request: Request,
    dataset_mode: str,
    primary: dict,
    feature_dict: dict,
):
    """Persist each sandbox prediction to inference_logs safely without failing inference."""
    try:
        raw_conf = float(primary.get("confidence", 0.0))
        conf_pct = round(raw_conf * 100.0 if raw_conf <= 1.0 else raw_conf, 2)
        if dataset_mode == "oulad":
            avg_score = float(feature_dict.get("avg_score", 0.0) or 0.0)
            total_clicks = int(feature_dict.get("total_clicks", 0) or 0)
            summary_keys = (
                "studied_credits",
                "num_of_prev_attempts",
                "avg_score",
                "min_score",
                "n_submitted",
                "n_late",
                "avg_submit_delay",
            )
        else:
            gpa = float(feature_dict.get("gpa_current_semester", 0.0) or 0.0)
            avg_score = round(gpa * 25.0, 2)
            total_clicks = 0
            summary_keys = (
                "gpa_current_semester",
                "cpa_cumulative_score",
                "credit_completion_ratio",
                "failed_courses_count",
                "tuition_debt_flag",
            )
        summary = {k: feature_dict.get(k) for k in summary_keys if k in feature_dict}
        model_used = str(primary.get("model_key") or primary.get("model_name") or "lightgbm")

        with Session(engine) as session:
            user_id = _resolve_user_id(request, session)
            log = InferenceLog(
                user_id=user_id,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                dataset_mode=dataset_mode,
                model_used=model_used,
                avg_score=avg_score,
                total_clicks=total_clicks,
                risk_level=int(primary["risk_level"]),
                risk_label=str(primary["risk_label"]),
                confidence=conf_pct,
                input_summary=json.dumps(summary, ensure_ascii=False),
            )
            session.add(log)
            session.commit()
    except Exception as exc:
        print(f"[WARN] Could not save inference_log: {exc}")


@router.post("/predict-sandbox")
async def predict_sandbox(payload: SandboxPredictRequest, request: Request):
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

    _save_inference_log(request, "oulad", primary, feature_dict)

    return {
        "primary": primary,
        "comparison": comparison,
        "features": feature_dict,
        "actual_risk_level": payload.actual_risk_level,
        "is_correct": is_correct,
        "all_model_metrics": MODEL_METRICS,
    }


@router.post("/predict-sandbox-datamart")
async def predict_sandbox_datamart(payload: DataMartSandboxRequest, request: Request):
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

    _save_inference_log(request, mode, primary, feature_dict)

    return {
        "dataset_mode": mode,
        "primary": primary,
        "comparison": comparison,
        "features": feature_dict,
        "actual_risk_level": payload.actual_risk_level,
        "is_correct": is_correct,
    }


@router.get("/history")
async def get_student_history(request: Request):
    """Lấy tối đa 50 lượt dự đoán gần nhất của người dùng đang đăng nhập."""
    user_session = get_current_user(request)
    if not user_session:
        raise HTTPException(status_code=401, detail="Vui lòng đăng nhập")

    with Session(engine) as session:
        user = session.exec(select(User).where(User.username == user_session["username"])).first()
        if not user:
            return []
        logs = session.exec(
            select(InferenceLog)
            .where(InferenceLog.user_id == user.id)
            .order_by(InferenceLog.id.desc())
            .limit(50)
        ).all()
        return [
            {
                "id": log.id,
                "timestamp": log.timestamp,
                "dataset_mode": log.dataset_mode,
                "model_used": log.model_used,
                "risk_level": log.risk_level,
                "risk_label": log.risk_label,
                "confidence": log.confidence,
                "avg_score": log.avg_score,
                "total_clicks": log.total_clicks,
            }
            for log in logs
        ]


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
