"""Continual Learning Experience Replay Mixer & CP-MoE Consistency Guard.

Implements Phase 0 Continual Learning Contract:
  - Enforces 70% foundation replay / 30% live_stream mixing from WhyShard v1
    sliding window shards so new real-world streams never erase core skills.
  - CP-MoE (Consistency-Preserving MoE) Guard anchors MoE router gate weights
    and shared expert parameters to the foundation snapshot with weight
    `cp_moe_consistency_weight` (0.05), allowing routed experts to absorb new
    domains while preserving foundation routing stability.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from why.config import WhyConfig
from why.data.r2_window import WhyRecord


@dataclass
class ReplayBatchStats:
    total_samples: int = 0
    foundation_samples: int = 0
    live_stream_samples: int = 0

    @property
    def foundation_ratio(self) -> float:
        return self.foundation_samples / max(self.total_samples, 1)

    @property
    def live_stream_ratio(self) -> float:
        return self.live_stream_samples / max(self.total_samples, 1)


class ContinualReplayMixer:
    """Mixes Foundation Replay records (70%) with Real-Time Live Stream records (30%)."""

    def __init__(
        self,
        foundation_records: List[WhyRecord],
        live_records: List[WhyRecord],
        cfg: WhyConfig,
        seed: int = 2026,
    ):
        if not foundation_records:
            raise ValueError("foundation_records must be non-empty for replay mixing.")
        if not live_records:
            raise ValueError("live_records must be non-empty for continual streaming.")

        replay_cfg = cfg.data["continual_replay"]
        self.foundation_ratio = float(replay_cfg["foundation_replay_ratio"])
        self.live_ratio = float(replay_cfg["live_stream_ratio"])
        self.seq_len = cfg.pretrain.micro_batch_seq_len

        self.foundation_pool = foundation_records
        self.live_pool = live_records
        self._rng = random.Random(seed)
        self.stats = ReplayBatchStats()

    def _fit_seq(self, tokens: List[int]) -> List[int]:
        if len(tokens) >= self.seq_len:
            return tokens[: self.seq_len]
        return tokens + [0] * (self.seq_len - len(tokens))

    def sample_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, List[str]]:
        """Sample a mixed batch strictly tracking the 70/30 replay contract."""
        rows: List[List[int]] = []
        tiers: List[str] = []

        for _ in range(batch_size):
            # Deterministic-ratio steering: pull whichever tier is behind target ratio
            if self.stats.total_samples == 0:
                pick_foundation = self._rng.random() < self.foundation_ratio
            else:
                pick_foundation = self.stats.foundation_ratio < self.foundation_ratio

            if pick_foundation:
                rec = self._rng.choice(self.foundation_pool)
                self.stats.foundation_samples += 1
                tiers.append("foundation")
            else:
                rec = self._rng.choice(self.live_pool)
                self.stats.live_stream_samples += 1
                tiers.append("live_stream")

            self.stats.total_samples += 1
            rows.append(self._fit_seq(rec.tokens))

        return torch.tensor(rows, dtype=torch.long, device=device), tiers


class CPMoEConsistencyGuard:
    """Consistency-Preserving MoE (CP-MoE) regularization against catastrophic forgetting.

    Snapshots MoE router gates and shared-expert projections from the foundation
    checkpoint and penalizes excessive drift during continual streaming updates.
    """

    def __init__(self, slots: nn.ModuleList, weight: float = 0.05):
        self.weight = weight
        self.anchor_params: Dict[str, torch.Tensor] = {}
        for name, param in slots.named_parameters():
            if not param.requires_grad:
                continue
            # Anchor router gates + shared experts + embeddings (routed experts stay plastic!)
            if any(k in name for k in ("ffn.gate", "shared_experts", "attn.wkv_a", "attn.wq_a")):
                self.anchor_params[name] = param.detach().clone()

    def compute_consistency_loss(self, slots: nn.ModuleList) -> torch.Tensor:
        """Compute CP-MoE consistency penalty across anchored MoE routing/shared weights."""
        if not self.anchor_params or self.weight <= 0.0:
            first_p = next(slots.parameters())
            return torch.zeros((), device=first_p.device, dtype=torch.float32)

        losses = []
        param_map = dict(slots.named_parameters())
        for name, anchor in self.anchor_params.items():
            cur = param_map[name]
            losses.append(F.mse_loss(cur.float(), anchor.to(cur.device, dtype=torch.float32)))
        return self.weight * torch.stack(losses).mean()
