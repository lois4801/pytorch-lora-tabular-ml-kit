"""Deterministic tabular lead ranking (gradient-boosted stumps) and isolation-score anomaly detection."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from lora_ml_kit.schemas import (
    AnomalySample,
    AnomalyScoreResult,
    LeadFeatures,
    LeadRankResult,
)


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class _DecisionStump:
    feature_idx: int
    threshold: float
    left_value: float
    right_value: float

    def predict_one(self, vec: Sequence[float]) -> float:
        return self.left_value if vec[self.feature_idx] <= self.threshold else self.right_value


class GradientBoostedLeadRanker:
    """Lightweight gradient-boosted decision-stump ranker for tabular B2B lead scoring."""

    def __init__(self, n_estimators: int = 18, learning_rate: float = 0.35) -> None:
        if n_estimators <= 0:
            raise ValueError("n_estimators must be positive.")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.base_score: float = 0.0
        self.stumps: List[_DecisionStump] = []

    def fit(self, leads: Sequence[LeadFeatures], labels: Sequence[int]) -> "GradientBoostedLeadRanker":
        if not leads or len(leads) != len(labels):
            raise ValueError("leads and labels must be non-empty and have equal length.")
        xs = [lead.to_vector() for lead in leads]
        ys = [1.0 if y else 0.0 for y in labels]
        pos_rate = min(max(sum(ys) / len(ys), 1e-4), 1.0 - 1e-4)
        self.base_score = math.log(pos_rate / (1.0 - pos_rate))
        raw_scores = [self.base_score for _ in ys]
        self.stumps = []

        n_features = len(xs[0])
        for _ in range(self.n_estimators):
            residuals = [y - _sigmoid(f) for y, f in zip(ys, raw_scores)]
            best_stump: Optional[_DecisionStump] = None
            best_sse = float("inf")

            for f_idx in range(n_features):
                col = sorted(set(row[f_idx] for row in xs))
                if len(col) == 1:
                    continue
                thresholds = [(col[i] + col[i + 1]) / 2.0 for i in range(len(col) - 1)]
                for thresh in thresholds:
                    left_r = [r for row, r in zip(xs, residuals) if row[f_idx] <= thresh]
                    right_r = [r for row, r in zip(xs, residuals) if row[f_idx] > thresh]
                    if not left_r or not right_r:
                        continue
                    l_val = sum(left_r) / len(left_r)
                    r_val = sum(right_r) / len(right_r)
                    sse = sum((r - l_val) ** 2 for r in left_r) + sum((r - r_val) ** 2 for r in right_r)
                    if sse < best_sse:
                        best_sse = sse
                        best_stump = _DecisionStump(f_idx, thresh, l_val, r_val)

            if best_stump is None:
                break
            self.stumps.append(best_stump)
            for i, row in enumerate(xs):
                raw_scores[i] += self.learning_rate * best_stump.predict_one(row)
        return self

    def predict_proba(self, leads: Sequence[LeadFeatures]) -> List[float]:
        probs: List[float] = []
        for lead in leads:
            vec = lead.to_vector()
            score = self.base_score + sum(
                self.learning_rate * stump.predict_one(vec) for stump in self.stumps
            )
            probs.append(_sigmoid(score))
        return probs

    def rank_leads(self, leads: Sequence[LeadFeatures]) -> List[LeadRankResult]:
        probs = self.predict_proba(leads)
        paired = sorted(zip(leads, probs), key=lambda item: item[1], reverse=True)
        results: List[LeadRankResult] = []
        for idx, (lead, prob) in enumerate(paired, start=1):
            tier = "HOT" if prob >= 0.7 else ("WARM" if prob >= 0.4 else "NURTURE")
            results.append(
                LeadRankResult(
                    lead_id=lead.lead_id,
                    probability=round(prob, 4),
                    rank_position=idx,
                    tier=tier,
                )
            )
        return results

    @staticmethod
    def roc_auc_score(labels: Sequence[int], probabilities: Sequence[float]) -> float:
        """Compute exact Receiver Operating Characteristic Area Under Curve (ROC-AUC)."""
        positives = [p for y, p in zip(labels, probabilities) if y == 1]
        negatives = [p for y, p in zip(labels, probabilities) if y == 0]
        if not positives or not negatives:
            raise ValueError("ROC-AUC requires at least one positive and one negative label.")
        wins = 0.0
        for p in positives:
            for n in negatives:
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        return wins / float(len(positives) * len(negatives))


@dataclass
class _IsoNode:
    size: int
    split_attr: Optional[int] = None
    split_val: Optional[float] = None
    left: Optional["_IsoNode"] = None
    right: Optional["_IsoNode"] = None


def _avg_path_length(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


class IsolationForestAnomalyDetector:
    """Deterministic pure-Python Isolation Forest anomaly detector."""

    def __init__(self, n_trees: int = 40, subsample_size: int = 32, threshold: float = 0.62, seed: int = 42) -> None:
        self.n_trees = n_trees
        self.subsample_size = subsample_size
        self.threshold = threshold
        self.seed = seed
        self.trees: List[_IsoNode] = []
        self._effective_sample_size: int = 2

    def _build_tree(self, data: List[List[float]], depth: int, max_depth: int, rng: random.Random) -> _IsoNode:
        n = len(data)
        if depth >= max_depth or n <= 1:
            return _IsoNode(size=n)
        n_features = len(data[0])
        attrs = list(range(n_features))
        rng.shuffle(attrs)
        for attr in attrs:
            vals = [row[attr] for row in data]
            lo, hi = min(vals), max(vals)
            if hi > lo:
                split = rng.uniform(lo, hi)
                left_data = [row for row in data if row[attr] < split]
                right_data = [row for row in data if row[attr] >= split]
                return _IsoNode(
                    size=n,
                    split_attr=attr,
                    split_val=split,
                    left=self._build_tree(left_data, depth + 1, max_depth, rng),
                    right=self._build_tree(right_data, depth + 1, max_depth, rng),
                )
        return _IsoNode(size=n)

    def _path_length(self, node: _IsoNode, vec: Sequence[float], depth: int) -> float:
        if node.split_attr is None or node.split_val is None or node.left is None or node.right is None:
            return float(depth) + _avg_path_length(node.size)
        if vec[node.split_attr] < node.split_val:
            return self._path_length(node.left, vec, depth + 1)
        return self._path_length(node.right, vec, depth + 1)

    def fit(self, samples: Sequence[AnomalySample]) -> "IsolationForestAnomalyDetector":
        if len(samples) < 4:
            raise ValueError("IsolationForestAnomalyDetector requires at least 4 samples.")
        matrix = [list(s.features) for s in samples]
        rng = random.Random(self.seed)
        self._effective_sample_size = min(self.subsample_size, len(matrix))
        max_depth = max(1, int(math.ceil(math.log2(self._effective_sample_size))))
        self.trees = []
        for _ in range(self.n_trees):
            sub = rng.sample(matrix, self._effective_sample_size)
            self.trees.append(self._build_tree(sub, 0, max_depth, rng))
        return self

    def anomaly_score(self, sample: AnomalySample) -> float:
        if not self.trees:
            raise RuntimeError("Detector must be fitted before scoring.")
        avg_h = sum(self._path_length(t, sample.features, 0) for t in self.trees) / len(self.trees)
        c_n = _avg_path_length(self._effective_sample_size)
        return 2.0 ** (-avg_h / c_n) if c_n > 0 else 0.0

    def detect_anomalies(self, samples: Sequence[AnomalySample]) -> List[AnomalyScoreResult]:
        results: List[AnomalyScoreResult] = []
        for s in samples:
            score = self.anomaly_score(s)
            results.append(
                AnomalyScoreResult(
                    sample_id=s.sample_id,
                    anomaly_score=round(score, 4),
                    is_anomaly=score >= self.threshold,
                    threshold=self.threshold,
                )
            )
        return results


def build_synthetic_lead_dataset(seed: int = 42) -> Tuple[List[LeadFeatures], List[int]]:
    """Generate a deterministic synthetic B2B lead dataset for reproducible tests and demos."""
    rng = random.Random(seed)
    leads: List[LeadFeatures] = []
    labels: List[int] = []
    for idx in range(40):
        high_intent = idx % 2 == 0
        eng = rng.uniform(62.0, 96.0) if high_intent else rng.uniform(10.0, 52.0)
        size = rng.uniform(2.5, 4.8) if high_intent else rng.uniform(0.5, 2.6)
        resp = rng.uniform(0.2, 4.0) if high_intent else rng.uniform(8.0, 36.0)
        signals = rng.randint(3, 7) if high_intent else rng.randint(0, 2)
        budget = high_intent or (rng.random() < 0.15)
        leads.append(
            LeadFeatures(
                lead_id=f"syn-lead-{idx + 1:03d}",
                engagement_score=round(eng, 2),
                company_size_log=round(size, 2),
                response_speed_hours=round(resp, 2),
                intent_signals=signals,
                budget_verified=budget,
            )
        )
        labels.append(1 if high_intent else 0)
    return leads, labels


def build_synthetic_telemetry_dataset(seed: int = 42) -> List[AnomalySample]:
    """Generate deterministic normal telemetry plus two clear outlier spikes."""
    rng = random.Random(seed)
    samples = [
        AnomalySample(
            sample_id=f"norm-{i + 1:02d}",
            features=[round(rng.gauss(100.0, 6.0), 2), round(rng.gauss(25.0, 2.5), 2)],
        )
        for i in range(30)
    ]
    samples.append(AnomalySample(sample_id="spike-latency", features=[420.0, 140.0]))
    samples.append(AnomalySample(sample_id="spike-drop", features=[-85.0, 210.0]))
    return samples
