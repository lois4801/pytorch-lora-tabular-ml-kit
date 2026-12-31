import pytest

from lora_ml_kit.schemas import (
    AnomalySample,
    DataProvenance,
    LeadFeatures,
    LoRAConfig,
)


def test_lora_config_scaling_and_validation() -> None:
    cfg = LoRAConfig(in_features=16, out_features=16, rank=8, alpha=16.0)
    assert cfg.scaling == 2.0

    with pytest.raises(ValueError, match="rank cannot exceed"):
        LoRAConfig(in_features=4, out_features=8, rank=6)

    with pytest.raises(ValueError, match="alpha must be a positive"):
        LoRAConfig(in_features=8, out_features=8, rank=4, alpha=0.0)


def test_lead_features_vector_and_bounds() -> None:
    lead = LeadFeatures(
        lead_id="lead-001",
        engagement_score=80.0,
        company_size_log=3.2,
        response_speed_hours=1.0,
        intent_signals=4,
        budget_verified=True,
    )
    vec = lead.to_vector()
    assert len(vec) == 5
    assert vec[0] == pytest.approx(0.8)
    assert vec[2] == pytest.approx(0.5)
    assert lead.provenance is DataProvenance.SYNTHETIC_DEMO

    with pytest.raises(ValueError, match="engagement_score"):
        LeadFeatures(
            lead_id="bad-1",
            engagement_score=120.0,
            company_size_log=2.0,
            response_speed_hours=1.0,
            intent_signals=1,
            budget_verified=False,
        )


def test_anomaly_sample_validation() -> None:
    with pytest.raises(ValueError, match="at least one numeric"):
        AnomalySample(sample_id="s1", features=[])
