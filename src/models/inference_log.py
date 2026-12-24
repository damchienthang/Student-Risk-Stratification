from typing import ClassVar, Optional
from sqlmodel import Field, SQLModel


class InferenceLog(SQLModel, table=True):
    __tablename__: ClassVar[str] = "inference_logs"

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: Optional[int] = Field(default=None, foreign_key="users.id", index=True)
    timestamp: str = Field(index=True)
    dataset_mode: str = Field(default="oulad", index=True)
    model_used: str = Field(default="lightgbm")
    avg_score: float = Field(default=0.0)
    total_clicks: int = Field(default=0)
    risk_level: int
    risk_label: str
    confidence: float
    input_summary: Optional[str] = Field(default=None)
