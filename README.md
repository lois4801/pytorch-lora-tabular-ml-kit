<div align="center">

<img src="assets/hero-banner.svg" alt="pytorch-lora-tabular-ml-kit — Deep Cobalt Night & Electric Mint" width="1000">

<br/>

[![CI](https://github.com/lois4801/pytorch-lora-tabular-ml-kit/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/pytorch-lora-tabular-ml-kit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-0B1528?style=flat-square&labelColor=2DD4BF)
![Dependencies](https://img.shields.io/badge/dependencies-0%20runtime-1E293B?style=flat-square)
![Tests](https://img.shields.io/badge/tests-22%20passing-10B981?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)

<p><strong>LoRA Adapter & Tabular ML Kit</strong> — Pure-Python LoRA weight-merge parity verifier, gradient-boosted lead ranker with ROC-AUC, and Isolation Forest telemetry anomaly detector.</p>

</div>

---

## 1. Architecture & Workflow Visuals

### Visual 1: Architecture Data Flow

<div align="center">
  <img src="assets/architecture-data-flow.gif" alt="pytorch-lora-tabular-ml-kit — Architecture Data Flow" width="940">
</div>

**What this visual shows and why it matters:** Connects low-rank LoRA adapter verification alongside Gradient-Boosted Lead Ranking and Isolation Forest Anomaly Detection inside one auditable ML pipeline.

### Visual 2: Workflow Process

<div align="center">
  <img src="assets/workflow-process.gif" alt="pytorch-lora-tabular-ml-kit — Workflow Process" width="940">
</div>

**What this visual shows and why it matters:** Demonstrates adapter gradient steps, exact weight-merge parity validation, ROC-AUC ranking, and anomaly flagging.

---

## 2. Why This Matters

ML engineers regularly span both LLM adaptation (verifying LoRA base-weight freezing and merge numerical parity) and core tabular ML (lead conversion ranking and operational anomaly detection). This zero-dependency kit implements all three algorithms from first principles with deterministic seeds and JSON adapter serialization.

---

## 3. Module & Capability Matrix

| Module | Core Primitives | Guarantees & Failure Modes Handled |
| --- | --- | --- |
| `lora.py` | PureLoRALinear | Frozen base matrix, low-rank adapter steps, JSON save/load, and exact merge parity checks |
| `tabular.py` | GradientBoostedLeadRanker, IsolationForestAnomalyDetector | From-scratch GBT ranking with ROC-AUC and Isolation Forest outlier scoring |
| `schemas.py / cli.py` | LoRAConfig, MLKitAuditReport, lora-ml-kit CLI | Typed ML reports and runnable JSON benchmark demo |

---

## 4. Quickstart & Runnable Walkthrough

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
lora-ml-kit demo --rank 8 --alpha 16 --json
```

---

## 5. Verification & Quality Summary

| Check | Status | Details |
| --- | --- | --- |
| Automated Test Suite | Passing (`22` tests) | Covers core paths, boundary conditions, failure/recovery, adversarial inputs, and CLI smoke tests |
| Visual Identity | Bespoke Luxury Theme | `Deep Cobalt Night & Electric Mint` animated SVG hero (`assets/hero-banner.svg`) + animated workflow visual(s) |
| Runtime Footprint | `0 runtime` | Deterministic, local-first execution with reproducible seeds |
| Security & IP Hygiene | Verified (`0` leaks) | Zero secrets, zero private URLs, zero external credentials — see [`SECURITY.md`](SECURITY.md) |

---

## 6. Security & Scope Boundary

This repository is strictly a **standalone, synthetic open-source reference kit** designed for reproducible engineering verification, architecture evaluation, and CI testing. It contains **no production credentials, no private endpoints, and no proprietary application internals**. See [`SECURITY.md`](SECURITY.md) for responsible disclosure guidelines and [`LICENSE`](LICENSE) for MIT licensing terms.
## Multi-Language Implementations

Alongside the primary Python package in `src/`, this repository includes native, zero-dependency ports of its core domain engine under `implementations/`:

| Language | Folder | Local Verification Command |
| :--- | :--- | :--- |
| **TypeScript** | `implementations/typescript/` | `node --test implementations/typescript/index.test.ts` |
| **Go** | `implementations/go/` | `cd implementations/go && go test ./...` |
| **Java 21** | `implementations/java/` | `javac implementations/java/*.java && java -cp implementations/java CoreEngineTest` |
| **C11** | `implementations/c/` | `gcc -std=c11 -Wall -Wextra -Werror implementations/c/test_core.c -o /tmp/test_core && /tmp/test_core` |
| **C# / .NET 8** | `implementations/csharp/` | `dotnet test implementations/csharp/CoreEngine.csproj` |
| **SQLite SQL** | `implementations/sql/` | `sqlite3 :memory: < implementations/sql/schema.sql` |
