"""Deterministic LoRA rank-8 weight-merge parity, tabular lead ranking, and anomaly detection kit."""

from lora_ml_kit.lora import HAS_TORCH, PureLoRALinear
from lora_ml_kit.schemas import (
    AnomalySample,
    AnomalyScoreResult,
    DataProvenance,
    LeadFeatures,
    LeadRankResult,
    LoRAConfig,
    LoRAParityReport,
    MLKitAuditReport,
)
from lora_ml_kit.tabular import (
    GradientBoostedLeadRanker,
    IsolationForestAnomalyDetector,
    build_synthetic_lead_dataset,
    build_synthetic_telemetry_dataset,
)

__version__ = "0.1.0"

__all__ = [
    "AnomalySample",
    "AnomalyScoreResult",
    "DataProvenance",
    "GradientBoostedLeadRanker",
    "HAS_TORCH",
    "IsolationForestAnomalyDetector",
    "LeadFeatures",
    "LeadRankResult",
    "LoRAConfig",
    "LoRAParityReport",
    "MLKitAuditReport",
    "PureLoRALinear",
    "__version__",
    "build_synthetic_lead_dataset",
    "build_synthetic_telemetry_dataset",
]
