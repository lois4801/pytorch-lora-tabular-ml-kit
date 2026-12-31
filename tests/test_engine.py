from pathlib import Path

import pytest

from lora_ml_kit.lora import PureLoRALinear
from lora_ml_kit.schemas import LoRAConfig
from lora_ml_kit.tabular import (
    GradientBoostedLeadRanker,
    IsolationForestAnomalyDetector,
    build_synthetic_lead_dataset,
    build_synthetic_telemetry_dataset,
)


def test_lora_rank8_merge_parity_and_frozen_base_weights() -> None:
    cfg = LoRAConfig(in_features=16, out_features=12, rank=8, alpha=16.0)
    layer = PureLoRALinear(cfg, seed=7)

    # Train adapter for 6 steps and confirm loss drops while base weights stay frozen
    x = [0.25] * 16
    target = [0.5] * 12
    loss_start = layer.adapter_step(x, target, learning_rate=0.05)
    loss_end = loss_start
    for _ in range(6):
        loss_end = layer.adapter_step(x, target, learning_rate=0.05)

    assert loss_end < loss_start
    assert layer.base_weights_unchanged()

    report = layer.verify_merge_parity(num_vectors=10, tolerance=1e-10)
    assert report.parity_passed is True
    assert report.max_abs_diff <= 1e-10
    assert report.base_weights_frozen is True


def test_lora_adapter_save_and_load_roundtrip(tmp_path: Path) -> None:
    cfg = LoRAConfig(in_features=8, out_features=8, rank=4, alpha=8.0)
    src = PureLoRALinear(cfg, seed=11)
    adapter_file = src.save_adapter(tmp_path / "adapter.json")

    dst = PureLoRALinear(cfg, seed=11)
    dst.lora_a = [[0.0] * 8 for _ in range(4)]
    dst.load_adapter(adapter_file)

    sample = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]
    assert dst.forward(sample) == pytest.approx(src.forward(sample))


def test_gradient_boosted_lead_ranker_auc_and_ordering() -> None:
    leads, labels = build_synthetic_lead_dataset(seed=42)
    ranker = GradientBoostedLeadRanker(n_estimators=15, learning_rate=0.35).fit(leads, labels)
    probs = ranker.predict_proba(leads)
    auc = ranker.roc_auc_score(labels, probs)
    assert auc >= 0.90

    ranked = ranker.rank_leads(leads)
    assert ranked[0].probability >= ranked[-1].probability
    assert ranked[0].rank_position == 1
    assert ranked[0].tier == "HOT"


def test_isolation_forest_flags_clear_outliers() -> None:
    samples = build_synthetic_telemetry_dataset(seed=42)
    detector = IsolationForestAnomalyDetector(n_trees=40, subsample_size=24, threshold=0.60, seed=42).fit(samples)
    results = {r.sample_id: r for r in detector.detect_anomalies(samples)}

    assert results["spike-latency"].is_anomaly is True
    assert results["spike-drop"].is_anomaly is True
    normal_flagged = sum(1 for k, r in results.items() if k.startswith("norm-") and r.is_anomaly)
    assert normal_flagged <= 3
