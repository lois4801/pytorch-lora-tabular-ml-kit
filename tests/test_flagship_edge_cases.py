import pytest

from lora_ml_kit.cli import main as cli_main, run_full_demo
from lora_ml_kit.lora import PureLoRALinear
from lora_ml_kit.schemas import LoRAConfig
from lora_ml_kit.tabular import (
    GradientBoostedLeadRanker,
    IsolationForestAnomalyDetector,
    build_synthetic_lead_dataset,
    build_synthetic_telemetry_dataset,
)


def test_lora_config_scaling_ratio():
    cfg = LoRAConfig(in_features=8, out_features=4, rank=4, alpha=16.0)
    assert cfg.scaling == pytest.approx(4.0)


def test_lora_base_weights_remain_frozen_after_adapter_steps():
    cfg = LoRAConfig(in_features=6, out_features=4, rank=2, alpha=4.0, freeze_base=True)
    layer = PureLoRALinear(cfg, seed=7)
    x = [0.5, -0.2, 0.8, 0.1, -0.4, 0.3]
    target = [1.0, 0.0, 0.5, -0.5]
    loss0 = layer.adapter_step(x, target, learning_rate=0.05)
    for _ in range(15):
        loss_last = layer.adapter_step(x, target, learning_rate=0.05)
    assert layer.base_weights_unchanged() is True
    assert loss_last < loss0


def test_lora_merge_parity_matches_unmerged_forward():
    cfg = LoRAConfig(in_features=6, out_features=4, rank=2, alpha=4.0)
    layer = PureLoRALinear(cfg, seed=13)
    x = [0.3, 0.7, -0.5, 0.2, 0.1, -0.9]
    layer.adapter_step(x, [0.2, 0.4, 0.6, 0.8], learning_rate=0.05)
    y1 = layer.forward(x)
    y2 = layer.forward_merged(x)
    for a, b in zip(y1, y2):
        assert a == pytest.approx(b, abs=1e-9)


def test_lora_deterministic_seed_reproducibility():
    cfg = LoRAConfig(in_features=5, out_features=3, rank=2, alpha=4.0)
    l1 = PureLoRALinear(cfg, seed=99)
    l2 = PureLoRALinear(cfg, seed=99)
    assert l1.forward([1.0, 2.0, 3.0, 4.0, 5.0]) == l2.forward([1.0, 2.0, 3.0, 4.0, 5.0])


def test_gbt_lead_ranker_probabilities_bounded_and_sorted():
    leads, labels = build_synthetic_lead_dataset(seed=11)
    ranker = GradientBoostedLeadRanker(n_estimators=12, learning_rate=0.3).fit(leads, labels)
    probs = ranker.predict_proba(leads)
    assert all(0.0 <= p <= 1.0 for p in probs)
    ranked = ranker.rank_leads(leads)
    scores = [r.probability for r in ranked]
    assert scores == sorted(scores, reverse=True)


def test_gbt_roc_auc_above_random():
    leads, labels = build_synthetic_lead_dataset(seed=42)
    ranker = GradientBoostedLeadRanker(n_estimators=15, learning_rate=0.35).fit(leads, labels)
    auc = GradientBoostedLeadRanker.roc_auc_score(labels, ranker.predict_proba(leads))
    assert auc > 0.70


def test_isolation_forest_scores_bounded_zero_to_one():
    samples = build_synthetic_telemetry_dataset(seed=42)
    det = IsolationForestAnomalyDetector(n_trees=25, subsample_size=24, threshold=0.62, seed=42).fit(samples)
    scores = [det.anomaly_score(s) for s in samples]
    assert all(0.0 <= sc <= 1.0 for sc in scores)


def test_isolation_forest_detects_at_least_one_anomaly():
    samples = build_synthetic_telemetry_dataset(seed=42)
    det = IsolationForestAnomalyDetector(n_trees=30, subsample_size=24, threshold=0.58, seed=42).fit(samples)
    results = det.detect_anomalies(samples)
    assert any(r.is_anomaly for r in results)


def test_synthetic_datasets_are_deterministic():
    l1, y1 = build_synthetic_lead_dataset(seed=5)
    l2, y2 = build_synthetic_lead_dataset(seed=5)
    assert y1 == y2 and len(l1) == len(l2)


def test_run_full_demo_returns_audit_report():
    rep = run_full_demo(rank=4, alpha=8.0, seed=7)
    assert rep.lora_parity.max_abs_diff < 1e-6


def test_cli_main_runs_with_json_flag(capsys):
    rc = cli_main(["demo", "--rank", "8", "--alpha", "16", "--json"])
    assert rc == 0
    assert len(capsys.readouterr().out.strip()) > 0


def test_lora_adapter_save_and_load_roundtrip(tmp_path):
    cfg = LoRAConfig(in_features=4, out_features=3, rank=2, alpha=4.0)
    l1 = PureLoRALinear(cfg, seed=1)
    x = [0.2, -0.4, 0.6, 0.8]
    l1.adapter_step(x, [1.0, 0.5, -0.2], learning_rate=0.05)
    out_file = tmp_path / "adapter.json"
    l1.save_adapter(out_file)
    l2 = PureLoRALinear(cfg, seed=1)
    l2.load_adapter(out_file)
    assert l1.forward(x) == pytest.approx(l2.forward(x), abs=1e-9)
