"""Deterministic Low-Rank Adaptation (LoRA) linear projection layer with optional PyTorch wrapper."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

from lora_ml_kit.schemas import LoRAConfig, LoRAParityReport

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional heavy dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


def _matvec(matrix: Sequence[Sequence[float]], vec: Sequence[float]) -> List[float]:
    return [sum(w * x for w, x in zip(row, vec)) for row in matrix]


def _matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    rows = len(a)
    inner = len(b)
    cols = len(b[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


class PureLoRALinear:
    """Pure-Python deterministic LoRA linear layer: y = W*x + (alpha / r) * B * (A * x).

    Base weights W remain frozen during adapter training steps so adapter deltas
    can be serialized independently and merged losslessly into W for zero-overhead inference.
    """

    def __init__(self, config: LoRAConfig, seed: int = 42) -> None:
        self.config = config
        rng = random.Random(seed)
        scale_w = 1.0 / math.sqrt(config.in_features)
        scale_a = 1.0 / math.sqrt(config.in_features)

        self.base_weight: List[List[float]] = [
            [rng.uniform(-scale_w, scale_w) for _ in range(config.in_features)]
            for _ in range(config.out_features)
        ]
        self.lora_a: List[List[float]] = [
            [rng.uniform(-scale_a, scale_a) for _ in range(config.in_features)]
            for _ in range(config.rank)
        ]
        # Non-zero small initialization for deterministic parity & gradient tests
        self.lora_b: List[List[float]] = [
            [rng.uniform(-0.05, 0.05) for _ in range(config.rank)]
            for _ in range(config.out_features)
        ]
        self._base_snapshot: List[List[float]] = [list(row) for row in self.base_weight]

    def forward(self, x: Sequence[float]) -> List[float]:
        """Compute unmerged LoRA forward pass: W*x + scaling * B*(A*x)."""
        if len(x) != self.config.in_features:
            raise ValueError(f"Expected vector of length {self.config.in_features}, got {len(x)}.")
        base_out = _matvec(self.base_weight, x)
        low_rank = _matvec(self.lora_a, x)
        delta_out = _matvec(self.lora_b, low_rank)
        s = self.config.scaling
        return [b + s * d for b, d in zip(base_out, delta_out)]

    def merged_weight(self) -> List[List[float]]:
        """Return effective merged matrix W_merged = W + scaling * (B @ A)."""
        delta = _matmul(self.lora_b, self.lora_a)
        s = self.config.scaling
        return [
            [self.base_weight[i][j] + s * delta[i][j] for j in range(self.config.in_features)]
            for i in range(self.config.out_features)
        ]

    def forward_merged(self, x: Sequence[float]) -> List[float]:
        """Compute inference forward pass using the merged weight matrix."""
        if len(x) != self.config.in_features:
            raise ValueError(f"Expected vector of length {self.config.in_features}, got {len(x)}.")
        return _matvec(self.merged_weight(), x)

    def adapter_step(
        self,
        x: Sequence[float],
        target: Sequence[float],
        learning_rate: float = 0.05,
    ) -> float:
        """Run one Mean Squared Error (MSE) gradient step updating only LoRA A and B (W stays frozen)."""
        if len(target) != self.config.out_features:
            raise ValueError(f"Expected target of length {self.config.out_features}, got {len(target)}.")
        pred = self.forward(x)
        err = [p - t for p, t in zip(pred, target)]
        loss = sum(e * e for e in err) / float(self.config.out_features)

        s = self.config.scaling
        h = _matvec(self.lora_a, x)
        # Gradients wrt B and A under MSE loss
        grad_b = [
            [(2.0 / self.config.out_features) * err[i] * s * h[r] for r in range(self.config.rank)]
            for i in range(self.config.out_features)
        ]
        grad_h = [
            sum((2.0 / self.config.out_features) * err[i] * s * self.lora_b[i][r] for i in range(self.config.out_features))
            for r in range(self.config.rank)
        ]
        grad_a = [
            [grad_h[r] * x[j] for j in range(self.config.in_features)]
            for r in range(self.config.rank)
        ]

        for i in range(self.config.out_features):
            for r in range(self.config.rank):
                self.lora_b[i][r] -= learning_rate * grad_b[i][r]
        for r in range(self.config.rank):
            for j in range(self.config.in_features):
                self.lora_a[r][j] -= learning_rate * grad_a[r][j]
        return loss

    def base_weights_unchanged(self) -> bool:
        """Verify that frozen base weights W have zero drift from initialization."""
        return self.base_weight == self._base_snapshot

    def verify_merge_parity(
        self,
        num_vectors: int = 8,
        tolerance: float = 1e-10,
        seed: int = 101,
    ) -> LoRAParityReport:
        """Compare unmerged LoRA forward pass against merged weight forward pass across random inputs."""
        rng = random.Random(seed)
        max_diff = 0.0
        for _ in range(num_vectors):
            vec = [rng.uniform(-1.0, 1.0) for _ in range(self.config.in_features)]
            y_unmerged = self.forward(vec)
            y_merged = self.forward_merged(vec)
            for a, b in zip(y_unmerged, y_merged):
                diff = abs(a - b)
                if diff > max_diff:
                    max_diff = diff
        return LoRAParityReport(
            rank=self.config.rank,
            alpha=self.config.alpha,
            in_features=self.config.in_features,
            out_features=self.config.out_features,
            max_abs_diff=max_diff,
            tolerance=tolerance,
            parity_passed=max_diff <= tolerance,
            base_weights_frozen=self.base_weights_unchanged(),
            torch_available=HAS_TORCH,
        )

    def save_adapter(self, path: str | Path) -> Path:
        """Serialize only the compact LoRA adapter matrices A and B plus config to JSON."""
        out = Path(path)
        payload = {
            "config": {
                "in_features": self.config.in_features,
                "out_features": self.config.out_features,
                "rank": self.config.rank,
                "alpha": self.config.alpha,
                "freeze_base": self.config.freeze_base,
            },
            "lora_a": self.lora_a,
            "lora_b": self.lora_b,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def load_adapter(self, path: str | Path) -> None:
        """Load previously serialized LoRA adapter matrices A and B into this layer."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = payload["config"]
        if (
            cfg["in_features"] != self.config.in_features
            or cfg["out_features"] != self.config.out_features
            or cfg["rank"] != self.config.rank
        ):
            raise ValueError("Adapter dimensions do not match target LoRALinear layer.")
        self.lora_a = payload["lora_a"]
        self.lora_b = payload["lora_b"]


if HAS_TORCH:  # pragma: no cover - exercised when PyTorch is installed

    class TorchLoRALinear(nn.Module):
        """Optional PyTorch nn.Module LoRA linear adapter matching PureLoRALinear semantics."""

        def __init__(self, config: LoRAConfig) -> None:
            super().__init__()
            self.config = config
            self.base = nn.Linear(config.in_features, config.out_features, bias=False)
            if config.freeze_base:
                for param in self.base.parameters():
                    param.requires_grad = False
            self.lora_a = nn.Parameter(torch.randn(config.rank, config.in_features) * 0.05)
            self.lora_b = nn.Parameter(torch.zeros(config.out_features, config.rank))

        def forward(self, x: Any) -> Any:
            delta = (x @ self.lora_a.t()) @ self.lora_b.t()
            return self.base(x) + self.config.scaling * delta

        @torch.no_grad()
        def merged_linear(self) -> Any:
            merged = nn.Linear(self.config.in_features, self.config.out_features, bias=False)
            merged.weight.copy_(self.base.weight + self.config.scaling * (self.lora_b @ self.lora_a))
            return merged
