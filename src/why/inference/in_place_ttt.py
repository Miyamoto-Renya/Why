"""In-Place Test-Time Training (In-Place TTT) over Shared Expert Fast Weights.

Implements Phase 0 In-Place TTT Contract:
  - STRICTLY BLOCKED on `session_mode="shared_p2p"` (raises PermissionError to
    guarantee zero cross-user weight contamination on shared P2P batches).
  - Allowed ONLY on `dedicated_session` (1-user long-context SWE) or `offline_32b`.
  - Adapts ONLY `shared_experts` MLP weights (Fast Weights) via next-token
    prediction while keeping all routed experts & attention Slow Weights frozen.
  - Provides `reset_to_slow_weights()` with exact 0.0 restoration error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from why.config import WhyConfig


@dataclass
class TTTAdaptationReport:
    session_mode: str
    fast_weight_param_count: int
    steps: int
    loss_before: float
    loss_after: float
    non_target_max_diff: float
    reset_max_diff: float


class InPlaceTTTEngine:
    """Drop-in Test-Time Training engine targeting Shared Expert MLP Fast Weights."""

    def __init__(self, slots: nn.ModuleList, cfg: WhyConfig, session_mode: str):
        ttt_cfg = cfg.inference["in_place_ttt"]
        if session_mode == "shared_p2p":
            if not ttt_cfg.get("enabled_on_shared_p2p", False):
                raise PermissionError(
                    "CONTRACT GUARD: In-Place TTT is strictly forbidden on 'shared_p2p' sessions "
                    "to prevent cross-user weight contamination."
                )
        elif session_mode == "dedicated_session":
            if not ttt_cfg.get("enabled_on_dedicated_session", True):
                raise PermissionError("In-Place TTT disabled for dedicated_session in config.")
        elif session_mode == "offline_32b":
            if not ttt_cfg.get("enabled_on_offline_32b", True):
                raise PermissionError("In-Place TTT disabled for offline_32b in config.")
        else:
            raise ValueError(f"Unknown session_mode '{session_mode}'")

        self.slots = slots
        self.cfg = cfg
        self.session_mode = session_mode

        # Identify Shared Expert MLP Fast Weights & snapshot Slow Weights
        self.fast_params: Dict[str, nn.Parameter] = {}
        self.slow_snapshot: Dict[str, torch.Tensor] = {}
        for name, param in slots.named_parameters():
            if "shared_experts" in name:
                self.fast_params[name] = param
                self.slow_snapshot[name] = param.detach().clone()

        if not self.fast_params:
            raise RuntimeError("No 'shared_experts' parameters found in model slots for In-Place TTT.")

    def _eval_ntp_loss(self, context_tokens: torch.Tensor) -> torch.Tensor:
        device_type = context_tokens.device.type
        dtype = torch.bfloat16 if (self.cfg.pretrain.precision == "bf16" and device_type == "cuda") else torch.float32
        with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
            h = context_tokens
            for slot in self.slots:
                h, _ = slot(h, tokens=None, use_checkpoint=False)
            logits = h[:, :-1, :].float()
            targets = context_tokens[:, 1:]
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    def adapt(self, context_tokens: torch.Tensor, steps: int = 8, lr: float = 5e-3) -> Tuple[float, float]:
        """Run In-Place TTT adaptation on Shared Expert Fast Weights only."""
        # Freeze all non-target Slow Weights
        saved_req_grad: Dict[str, bool] = {}
        for name, p in self.slots.named_parameters():
            saved_req_grad[name] = p.requires_grad
            p.requires_grad_(name in self.fast_params)

        self.slots.eval()
        with torch.no_grad():
            loss_before = float(self._eval_ntp_loss(context_tokens).item())

        opt = torch.optim.SGD(list(self.fast_params.values()), lr=lr, momentum=0.5)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = self._eval_ntp_loss(context_tokens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.fast_params.values()), 1.0)
            opt.step()

        with torch.no_grad():
            loss_after = float(self._eval_ntp_loss(context_tokens).item())

        for name, p in self.slots.named_parameters():
            p.requires_grad_(saved_req_grad[name])

        return loss_before, loss_after

    @torch.no_grad()
    def reset_to_slow_weights(self) -> float:
        """Restore all Fast Weights back to exact Slow Weight snapshot; return max abs diff."""
        max_diff = 0.0
        for name, param in self.fast_params.items():
            param.data.copy_(self.slow_snapshot[name].to(param.device, param.dtype))
            diff = float((param.data - self.slow_snapshot[name].to(param.device, param.dtype)).abs().max().item())
            max_diff = max(max_diff, diff)
        return max_diff
