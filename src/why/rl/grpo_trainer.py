"""Async GRPO Trainer (prime-rl Trainer Tier) over Why? Logical Slots + SparseLoCo Sync.

Computes Group Relative Policy Optimization (GRPO) updates on verified rollouts:
  - Group-normalized advantages A_i = (r_i - mean(r)) / (std(r) + 1e-6)
  - Clipped surrogate policy objective + reference-policy KL regularization
  - Runs directly on Phase 1 `LogicalSlot` (MoE + MLA + Final-Stage MTP)
  - Syncs distributed RL Trainer nodes over WAN using Phase 1 `DecoupledSparseLoCoSyncer`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from why.config import WhyConfig
from why.model.slots import wan_boundary_transfer
from why.rl.orchestrator import VerifiedRollout


@dataclass
class GRPOStepMetrics:
    grpo_loss: float
    mean_kl: float
    mean_reward: float
    positive_logprob_mean: float
    negative_logprob_mean: float


def compute_sequence_logprobs(
    slots: nn.ModuleList,
    prompt_tokens: List[int],
    completion_tokens: List[int],
    cfg: WhyConfig,
    device: torch.device,
) -> torch.Tensor:
    """Compute mean log-probability of completion tokens given prompt tokens."""
    full_seq = (prompt_tokens + completion_tokens)[: cfg.pretrain.micro_batch_seq_len]
    prompt_len = min(len(prompt_tokens), len(full_seq) - 1)
    toks = torch.tensor([full_seq], dtype=torch.long, device=device)

    device_type = device.type
    dtype = torch.bfloat16 if (cfg.pretrain.precision == "bf16" and device_type == "cuda") else torch.float32
    quant_mode = cfg.pretrain.parallelism.activation_quantization
    dummy_bytes: List[int] = []

    with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
        h = toks
        for idx, slot in enumerate(slots):
            h, _ = slot(h, tokens=None, use_checkpoint=False)
            if idx < len(slots) - 1:
                h = wan_boundary_transfer(h, mode=quant_mode, byte_log=dummy_bytes)

        # Logits at [prompt_len - 1 .. len - 2] predict completion tokens [prompt_len .. len - 1]
        comp_logits = h[:, prompt_len - 1 : -1, :].float()
        comp_targets = toks[:, prompt_len:]
        log_probs = F.log_softmax(comp_logits, dim=-1)
        token_lp = torch.gather(log_probs, dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)
        return token_lp.mean()


class AsyncGRPOTrainer:
    """Trainer tier for `prime-rl` 3-tier async RL using Why? Logical Slots."""

    def __init__(
        self,
        policy_slots: nn.ModuleList,
        ref_slots: nn.ModuleList,
        cfg: WhyConfig,
        lr: float = 2e-4,
        beta_kl: float = 0.04,
        clip_eps: float = 0.2,
    ):
        self.policy_slots = policy_slots
        self.ref_slots = ref_slots
        self.ref_slots.eval()
        for p in self.ref_slots.parameters():
            p.requires_grad_(False)

        self.cfg = cfg
        self.beta_kl = beta_kl
        self.clip_eps = clip_eps
        self.optimizer = torch.optim.AdamW(policy_slots.parameters(), lr=lr, weight_decay=0.01)

    def train_group_step(
        self,
        rollouts: List[VerifiedRollout],
        device: torch.device,
    ) -> GRPOStepMetrics:
        """Run one GRPO policy gradient update over a group of verified rollouts."""
        if len(rollouts) < 2:
            raise ValueError("GRPO requires at least 2 verified rollouts in a group.")

        rewards = torch.tensor([r.verified_reward for r in rollouts], dtype=torch.float32, device=device)
        adv = (rewards - rewards.mean()) / (rewards.std().clamp(min=1e-4))

        # Cache old & reference sequence log-probs without grad
        old_lps: List[torch.Tensor] = []
        ref_lps: List[torch.Tensor] = []
        with torch.no_grad():
            for r in rollouts:
                old_lps.append(
                    compute_sequence_logprobs(
                        self.policy_slots, r.packet.prompt_tokens, r.packet.completion_tokens, self.cfg, device
                    )
                )
                ref_lps.append(
                    compute_sequence_logprobs(
                        self.ref_slots, r.packet.prompt_tokens, r.packet.completion_tokens, self.cfg, device
                    )
                )

        self.policy_slots.train()
        self.optimizer.zero_grad(set_to_none=True)

        total_obj = torch.zeros((), dtype=torch.float32, device=device)
        kl_vals: List[float] = []
        pos_lps: List[float] = []
        neg_lps: List[float] = []

        for idx, r in enumerate(rollouts):
            cur_lp = compute_sequence_logprobs(
                self.policy_slots, r.packet.prompt_tokens, r.packet.completion_tokens, self.cfg, device
            )
            ratio = torch.exp((cur_lp - old_lps[idx]).clamp(-10.0, 10.0))
            surr1 = ratio * adv[idx]
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv[idx]
            # Approximate non-negative KL(policy || ref)
            log_r = (ref_lps[idx] - cur_lp).clamp(-10.0, 10.0)
            kl = torch.exp(log_r) - log_r - 1.0

            loss_i = -(torch.minimum(surr1, surr2) - self.beta_kl * kl)
            total_obj = total_obj + loss_i / len(rollouts)

            kl_vals.append(float(kl.detach().item()))
            if float(adv[idx].item()) >= 0:
                pos_lps.append(float(cur_lp.detach().item()))
            else:
                neg_lps.append(float(cur_lp.detach().item()))

        total_obj.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_slots.parameters(), 1.0)
        self.optimizer.step()
        for m in self.policy_slots.modules():
            if hasattr(m, "update_aux_free_bias"):
                m.update_aux_free_bias()

        return GRPOStepMetrics(
            grpo_loss=float(total_obj.detach().item()),
            mean_kl=sum(kl_vals) / max(len(kl_vals), 1),
            mean_reward=float(rewards.mean().item()),
            positive_logprob_mean=sum(pos_lps) / max(len(pos_lps), 1),
            negative_logprob_mean=sum(neg_lps) / max(len(neg_lps), 1),
        )
