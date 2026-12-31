"""Command-Line Interface (CLI) and JSON audit reporting for pytorch-lora-tabular-ml-kit."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import List, Optional

from lora_ml_kit.lora import PureLoRALinear
from lora_ml_kit.schemas import LoRAConfig, MLKitAuditReport
from lora_ml_kit.tabular import (
    GradientBoostedLeadRanker,
    IsolationForestAnomalyDetector,
    build_synthetic_lead_dataset,
    build_synthetic_telemetry_dataset,
)


def run_full_demo(rank: int = 8, alpha: float = 16.0, seed: int = 42) -> MLKitAuditReport:
    """Run LoRA parity verification, tabular lead ranking, and anomaly detection on synthetic demo data."""
    cfg = LoRAConfig(in_features=16, out_features=16, rank=rank, alpha=alpha)
    layer = PureLoRALinear(cfg, seed=seed)
    parity = layer.verify_merge_parity(num_vectors=12, tolerance=1e-10, seed=seed + 1)

    leads, labels = build_synthetic_lead_dataset(seed=seed)
    ranker = GradientBoostedLeadRanker(n_estimators=18, learning_rate=0.35).fit(leads, labels)
    probs = ranker.predict_proba(leads)
    auc = round(ranker.roc_auc_score(labels, probs), 4)
    ranked = ranker.rank_leads(leads)[:5]

    telemetry = build_synthetic_telemetry_dataset(seed=seed)
    detector = IsolationForestAnomalyDetector(n_trees=40, subsample_size=24, threshold=0.60, seed=seed).fit(telemetry)
    flagged = [r for r in detector.detect_anomalies(telemetry) if r.is_anomaly]

    return MLKitAuditReport(
        lora_parity=parity,
        lead_ranking_auc=auc,
        top_leads=ranked,
        flagged_anomalies=flagged,
        metadata={"seed": str(seed), "package_version": "0.1.0"},
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lora-ml-kit",
        description="Run deterministic LoRA merge parity, lead ranking, and anomaly detection audit reports.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run full synthetic ML & LoRA audit demo.")
    demo_p.add_argument("--rank", type=int, default=8)
    demo_p.add_argument("--alpha", type=float, default=16.0)
    demo_p.add_argument("--seed", type=int, default=42)
    demo_p.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output.")

    parity_p = sub.add_parser("parity", help="Verify LoRA unmerged vs merged weight parity.")
    parity_p.add_argument("--in-features", type=int, default=16)
    parity_p.add_argument("--out-features", type=int, default=16)
    parity_p.add_argument("--rank", type=int, default=8)
    parity_p.add_argument("--alpha", type=float, default=16.0)

    args = parser.parse_args(argv)
    if args.command == "demo":
        report = run_full_demo(rank=args.rank, alpha=args.alpha, seed=args.seed)
        if args.as_json:
            print(json.dumps(asdict(report), indent=2))
        else:
            print(
                f"LoRA Parity: {'PASS' if report.lora_parity.parity_passed else 'FAIL'} "
                f"(max_diff={report.lora_parity.max_abs_diff:.2e}) | "
                f"Lead ROC-AUC: {report.lead_ranking_auc:.4f} | "
                f"Anomalies Flagged: {len(report.flagged_anomalies)}"
            )
        return 0 if report.lora_parity.parity_passed else 1

    if args.command == "parity":
        cfg = LoRAConfig(
            in_features=args.in_features,
            out_features=args.out_features,
            rank=args.rank,
            alpha=args.alpha,
        )
        report = PureLoRALinear(cfg, seed=42).verify_merge_parity()
        print(json.dumps(asdict(report), indent=2))
        return 0 if report.parity_passed else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
