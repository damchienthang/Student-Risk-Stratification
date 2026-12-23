# Implement FastAPI sub-routers for Auth, Student queries, and Admin endpoints
from fastapi import APIRouter, HTTPException
from src.schemas.student import HealthResponse, ModelInfoResponse
from src.services.predictor import (
    get_predictor,
    get_model_metrics_summary,
    get_multidataset_benchmark,
)

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health_check():
    try:
        predictor = get_predictor()
        summary = get_model_metrics_summary()
        return HealthResponse(
            status="healthy",
            model_loaded=predictor.is_loaded(),
            model_name=summary.get("best_model", predictor.model_name.upper()),
            version="2.0.0"
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))

@router.get("/models/info", response_model=ModelInfoResponse)
async def get_model_info():
    try:
        predictor = get_predictor()
        return ModelInfoResponse(**predictor.get_feature_info())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/models/comparison")
async def get_model_comparison():
    """Trả về kết quả so sánh đầy đủ cả 4 mô hình (OULAD + Multi-Dataset OOD)."""
    return {
        "oulad": get_model_metrics_summary(),
        "multidataset_ood": get_multidataset_benchmark(),
    }
