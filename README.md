<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
  <img src="assets/hero-light.svg" alt="pytorch-lora-tabular-ml-kit — LoRA rank-8 weight merge parity, tabular lead ranking, and anomaly detection" width="1000">
</picture>

<br/>

[![CI](https://github.com/lois4801/pytorch-lora-tabular-ml-kit/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/pytorch-lora-tabular-ml-kit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-1D4ED8?style=flat-square)
![Dependencies](https://img.shields.io/badge/runtime%20deps-0%20required-059669?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)
[![Live App](https://img.shields.io/badge/Live%20App-Locentra%20AI-059669?style=flat-square)](https://locentra.lodeeka.com)

<p>A fast, deterministic Python toolkit for <strong>Low-Rank Adaptation (LoRA) rank-8 weight-merge parity</strong>, <strong>gradient-boosted tabular lead ranking</strong>, and <strong>Isolation Forest anomaly detection</strong>—built for reproducible Continuous Integration (CI) verification.</p>

</div>

<img src="assets/divider.svg" alt="" width="100%">

> [!TIP]
> **Recruiter quick check:** review the 4 scoped [Merged Pull Requests](https://github.com/lois4801/pytorch-lora-tabular-ml-kit/pulls?q=is%3Apr+is%3Amerged), confirm green Continuous Integration (CI) on Python 3.11 & 3.12, then explore [Locentra AI](https://locentra.lodeeka.com) to see tabular Machine Learning (ML) ranking and anomaly scoring live in production.

> [!IMPORTANT]
> **Honest Scope Note:** All built-in tabular datasets and LoRA weight matrices in this public repository use **deterministic synthetic demo data** (explicitly tagged `DataProvenance.SYNTHETIC_DEMO`). An optional `TorchLoRALinear` PyTorch wrapper is provided alongside the pure-Python `PureLoRALinear` implementation so GitHub Actions CI runs in seconds without downloading a 2 GB Graphics Processing Unit (GPU) PyTorch wheel.

## 1. What This Repository Is For (Plain English)

Production Machine Learning (ML) teams need proof that three things work reliably before shipping a release:
1. **Fine-Tuned Adapters Merge Cleanly**: When you fine-tune a small Low-Rank Adaptation (LoRA) adapter on top of frozen base weights, merging the adapter back into the base weights must produce the exact same mathematical output (within `1e-10`).
2. **Tabular Lead Ranking Works Deterministically**: Gradient-boosted decision stumps score and rank business leads into `HOT`, `WARM`, and `NURTURE` tiers with verifiable Receiver Operating Characteristic Area Under Curve (ROC-AUC) quality.
3. **Anomaly Detection Catches Outliers**: An Isolation Forest flags sudden telemetry spikes without relying on fragile hardcoded thresholds.

This repository packages the generic, Intellectual Property (IP)-safe patterns applied in **[Locentra AI](https://locentra.lodeeka.com)** (`/api/ml/rank-leads`, `/api/ml/anomalies`) and Jay Lois's local PyTorch LoRA fine-tuning suite (`23/23` passing tests).

## 2. Animated Workflow Process

<p align="center">
  <img src="assets/workflow-process.gif" alt="LoRA Rank-8 Parity and Tabular ML Workflow" width="900">
</p>

**Plain-English Explanation:** Every run begins by validating input shapes and feature bounds (`LoRAConfig` and `LeadFeatures`). Next, the **Local PyTorch LoRA** pattern trains compact low-rank matrices `A` and `B` while keeping base weights `W` 100% frozen, then proves that merging `W + (alpha / r) * B @ A` matches the unmerged forward pass within `1e-10`. In parallel, the **Locentra AI** tabular pattern fits a gradient-boosted lead ranker and an Isolation Forest anomaly detector, outputting a single JSON audit report.

## 3. Animated Architecture & Data Flow

<p align="center">
  <img src="assets/architecture-data-flow.gif" alt="Architecture and Data Flow into Locentra AI" width="900">
</p>

**Plain-English Explanation:** Structured customer features (engagement score, company size, response speed, intent signals, budget verification) flow through typed provenance validation into the model engine, while compact LoRA adapter weights are stored separately as JSON so the frozen base model never changes. Verified outputs mirror the live scoring endpoints served by **[Locentra AI](https://locentra.lodeeka.com)**.

## 4. Quickstart & Command-Line Interface (CLI)

```bash
pip install -e ".[dev]"
pytest -v

# Run full synthetic ML & LoRA audit report as JSON
lora-ml-kit demo --rank 8 --alpha 16 --json

# Verify rank-8 LoRA weight-merge parity directly
lora-ml-kit parity --rank 8 --alpha 16
```

<details>
<summary><strong>Click to expand sample JSON audit output</strong></summary>

```json
{
  "lora_parity": {
    "rank": 8,
    "alpha": 16.0,
    "in_features": 16,
    "out_features": 16,
    "max_abs_diff": 2.22e-16,
    "tolerance": 1e-10,
    "parity_passed": true,
    "base_weights_frozen": true,
    "torch_available": false
  },
  "lead_ranking_auc": 1.0,
  "synthetic_data_notice": "All built-in tabular datasets and LoRA weight matrices use deterministic synthetic demo data."
}
```

</details>

## 5. Design Decisions, Tradeoffs & Known Limitations

- **Zero-Dependency Core + Optional PyTorch Wrapper**: Pure-Python matrix math keeps CI execution under 1 second and eliminates 2 GB GPU wheel downloads, while `TorchLoRALinear` preserves drop-in `torch.nn.Module` compatibility when PyTorch is installed.
- **Frozen Base Snapshot Verification**: `PureLoRALinear` retains an immutable initialization snapshot so unit tests mathematically assert zero drift in base weights `W` after adapter updates.
- **Synthetic Demo Data Only**: Built-in datasets are seeded synthetic generators for deterministic CI testing, not live customer records.
- **CPU-Scale Design**: Pure-Python boosting and isolation trees are designed for clarity, auditability, and small-to-medium tabular verification rather than multi-million-row distributed training.

## 6. Logical Pull Request (PR) Breakdown

| PR | Branch | Scope | Link |
|---|---|---|---|
| **PR #1** | `feat/core-schemas` | Typed dataclasses, provenance enum, and numeric/shape validation | [View PR #1](https://github.com/lois4801/pytorch-lora-tabular-ml-kit/pull/1) |
| **PR #2** | `feat/core-engine` | Pure-Python + optional PyTorch LoRA layer, gradient-boosted ranker, and Isolation Forest | [View PR #2](https://github.com/lois4801/pytorch-lora-tabular-ml-kit/pull/2) |
| **PR #3** | `feat/cli-and-reporting` | `lora-ml-kit` CLI, JSON audit report, and integration tests | [View PR #3](https://github.com/lois4801/pytorch-lora-tabular-ml-kit/pull/3) |
| **PR #4** | `docs/animated-readme-and-architecture` | Animated Dark/Light SVG hero banners, 2 studio-grade GIFs, and executive README | [View PR #4](https://github.com/lois4801/pytorch-lora-tabular-ml-kit/pull/4) |

---
Part of Jay Lois's **[Technical Proof Dossier](https://github.com/lois4801/ai-engineering-proof-hub)** · Live Portfolio: **[engrjaylois.lodeeka.com](https://engrjaylois.lodeeka.com)**
