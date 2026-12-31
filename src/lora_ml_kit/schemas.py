"""Typed schemas and validation contracts for LoRA adapters and tabular Machine Learning (ML)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List


class DataProvenance(str, Enum):
    """Explicit data provenance tag so synthetic demo fixtures are never mistaken for live CRM data."""

    SYNTHETIC_DEMO = "synthetic_demo"
    USER_SUPPLIED = "user_supplied"


@dataclass(frozen=True)
class LoRAConfig:
    """Configuration for a Low-Rank Adaptation (LoRA) linear projection layer."""

    in_features: int
    out_features: int
    rank: int = 8
    alpha: float = 16.0
    freeze_base: bool = True

    def __post_init__(self) -> None:
        if self.in_features <= 0 or self.out_features <= 0:
            raise ValueError("in_features and out_features must be positive integers.")
        if self.rank <= 0:
            raise ValueError("rank must be a positive integer.")
        if self.rank > min(self.in_features, self.out_features):
            raise ValueError("rank cannot exceed min(in_features, out_features).")
        if self.alpha <= 0.0:
            raise ValueError("alpha must be a positive float.")

    @property
    def scaling(self) -> float:
        """Return the LoRA update scaling factor alpha / rank."""
        return self.alpha / float(self.rank)


@dataclass(frozen=True)
class LoRAParityReport:
    """Verification report comparing unmerged LoRA forward pass against merged base weights."""

    rank: int
    alpha: float
    in_features: int
    out_features: int
    max_abs_diff: float
    tolerance: float
    parity_passed: bool
    base_weights_frozen: bool
    torch_available: bool


@dataclass(frozen=True)
class LeadFeatures:
    """Structured tabular lead record for gradient-boosted lead scoring."""

    lead_id: str
    engagement_score: float
    company_size_log: float
    response_speed_hours: float
    intent_signals: int
    budget_verified: bool
    provenance: DataProvenance = DataProvenance.SYNTHETIC_DEMO

    def __post_init__(self) -> None:
        if not self.lead_id.strip():
            raise ValueError("lead_id must be a non-empty string.")
        if not (0.0 <= self.engagement_score <= 100.0):
            raise ValueError("engagement_score must be between 0.0 and 100.0.")
        if self.company_size_log < 0.0:
            raise ValueError("company_size_log must be non-negative.")
        if self.response_speed_hours < 0.0:
            raise ValueError("response_speed_hours must be non-negative.")
        if self.intent_signals < 0:
            raise ValueError("intent_signals must be non-negative.")

    def to_vector(self) -> List[float]:
        """Convert structured fields to a deterministic numeric feature vector."""
        return [
            self.engagement_score / 100.0,
            self.company_size_log,
            1.0 / (1.0 + self.response_speed_hours),
            float(self.intent_signals),
            1.0 if self.budget_verified else 0.0,
        ]


@dataclass(frozen=True)
class LeadRankResult:
    """Ranked lead prediction emitted by the tabular gradient-boosted ranker."""

    lead_id: str
    probability: float
    rank_position: int
    tier: str


@dataclass(frozen=True)
class AnomalySample:
    """Numeric telemetry point evaluated by the isolation-score anomaly detector."""

    sample_id: str
    features: List[float]
    provenance: DataProvenance = DataProvenance.SYNTHETIC_DEMO

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id must be a non-empty string.")
        if not self.features:
            raise ValueError("features must contain at least one numeric value.")


@dataclass(frozen=True)
class AnomalyScoreResult:
    """Anomaly detection result with normalized isolation score in [0.0, 1.0]."""

    sample_id: str
    anomaly_score: float
    is_anomaly: bool
    threshold: float


@dataclass(frozen=True)
class MLKitAuditReport:
    """Top-level audit payload combining LoRA parity, lead ranking, and anomaly detection."""

    lora_parity: LoRAParityReport
    lead_ranking_auc: float
    top_leads: List[LeadRankResult]
    flagged_anomalies: List[AnomalyScoreResult]
    synthetic_data_notice: str = (
        "All built-in tabular datasets and LoRA weight matrices use deterministic synthetic demo data."
    )
    metadata: Dict[str, str] = field(default_factory=dict)
