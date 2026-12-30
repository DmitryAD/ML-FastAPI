"""Схемы данных для задачи churn."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Amount = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0)]
Flag = Annotated[int, Field(ge=0, le=1)]
Region = Literal["europe", "asia", "america", "africa"]
Device = Literal["mobile", "desktop", "tablet"]
Payment = Literal["card", "paypal", "crypto"]


class FeatureVectorChurn(BaseModel):
    """Признаки клиента, вход для предсказания."""

    model_config = ConfigDict(extra="forbid", strict=True)

    monthly_fee: Amount
    usage_hours: Amount
    support_requests: Count
    account_age_months: Count
    failed_payments: Count
    region: Region
    device_type: Device
    payment_method: Payment
    autopay_enabled: Flag


class DatasetRowChurn(FeatureVectorChurn):
    churn: Flag


class RawDatasetRow(BaseModel):
    """Для просмотра CSV до заполнения пропусков. Все колонки обязательны."""

    monthly_fee: Amount | None
    usage_hours: Amount | None
    support_requests: Count | None
    account_age_months: Count | None
    failed_payments: Count | None
    region: Region | None
    device_type: Device | None
    payment_method: Payment | None
    autopay_enabled: Flag | None
    churn: Flag | None


class ClassDistribution(BaseModel):
    """Распределение churn по классам: количество строк и доля."""

    counts: dict[int, int]
    shares: dict[int, float]


class DatasetInfo(BaseModel):
    n_rows: int
    n_columns: int
    columns: list[str]
    churn_distribution: ClassDistribution


class SplitPart(BaseModel):
    n_rows: int
    churn_distribution: ClassDistribution


class SplitInfo(BaseModel):
    train: SplitPart
    test: SplitPart
