"""MTP Self-Speculative Decoding Engine (pooled Data Plane Pattern).

Offsets WAN pipeline round-trip latency across serial P2P inference nodes by
using the Final-Stage MTP head to draft future tokens and verifying them in a
single parallel pipeline pass. Guarantees 100% lossless greedy equivalence to
standard 1-token-per-pass autoregressive decoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn

from why.config import WhyConfig


@dataclass
class DecodingResult:
    generated_tokens: List[int]
    pipeline_forward_passes: int
    drafts_proposed: int
    drafts_accepted: int

    @property
    def acceptance_rate(self) -> float:
        return self.drafts_accepted / max(self.drafts_proposed, 1)

    @property
    def tokens_per_pass(self) -> float:
        return len(self.generated_tokens) / max(self.pipeline_forward_passes, 1)


@torch.no_grad()
def _run_slots_inference(
    slots: nn.ModuleList,
    tokens: torch.Tensor,
    cfg: WhyConfig,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Run one full pipeline forward pass returning (main_logits, mtp_logits)."""
    device_type = tokens.device.type
    dtype = torch.bfloat16 if (cfg.pretrain.precision == "bf16" and device_type == "cuda") else torch.float32

    with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
        h = tokens
        mtp_logits = None
        for slot in slots:
            h, mtp_logits = slot(h, tokens=tokens if slot.is_last else None, use_checkpoint=False)
    return h.float(), [m.float() for m in (mtp_logits or [])]


@torch.no_grad()
def greedy_decode_baseline(
    slots: nn.ModuleList,
    prompt: torch.Tensor,
    max_new_tokens: int,
    cfg: WhyConfig,
) -> DecodingResult:
    """Standard 1-token-per-WAN-pass autoregressive greedy decoding."""
    slots.eval()
    seq = prompt.clone()
    generated: List[int] = []

    for _ in range(max_new_tokens):
        main_logits, _ = _run_slots_inference(slots, seq, cfg)
        next_tok = int(main_logits[0, -1].argmax(dim=-1).item())
        generated.append(next_tok)
        seq = torch.cat([seq, torch.tensor([[next_tok]], device=seq.device, dtype=torch.long)], dim=1)

    return DecodingResult(
        generated_tokens=generated,
        pipeline_forward_passes=max_new_tokens,
        drafts_proposed=0,
        drafts_accepted=0,
    )


@torch.no_grad()
def mtp_speculative_decode(
    slots: nn.ModuleList,
    prompt: torch.Tensor,
    max_new_tokens: int,
    cfg: WhyConfig,
) -> DecodingResult:
    """Lossless MTP Self-Speculative Decoding reducing P2P pipeline round-trips.

    On each pass:
      1. Main head emits verified token `t1` at position `-1`.
      2. Final-Stage MTP head predicts draft token `d1` (next-next token) using
         `t1` via `mtp_blocks[0]` on the final node (0 extra WAN hops!).
      3. Next pipeline pass verifies `[t1, d1]` in parallel:
         - If main head agrees with `d1`, we accept BOTH `d1` AND the bonus
           token `t2` (2 tokens in 1 WAN pass!) and draft again from `t2`.
         - Otherwise we emit the exact main-head token at `t1` (100% lossless!).
    """
    slots.eval()
    seq = prompt.clone()
    generated: List[int] = []
    passes = 0
    drafts_proposed = 0
    drafts_accepted = 0

    last_slot = slots[-1]
    has_mtp = getattr(last_slot, "num_mtp_layers", 0) > 0

    def _draft_from_final_slot(hidden_last: torch.Tensor, tok_id: int) -> int:
        # Local draft on final node (0 WAN hops): predict token after `tok_id`
        tok_t = torch.tensor([[tok_id]], device=seq.device, dtype=torch.long)
        emb = last_slot.mtp_tok_embeddings(tok_t)
        h_mtp = last_slot.mtp_blocks[0](hidden_last, emb)
        logits_d = last_slot.lm_head(h_mtp)
        return int(logits_d[0, -1].argmax(dim=-1).item())

    # Initial prefill pass
    device_type = seq.device.type
    dtype = torch.bfloat16 if (cfg.pretrain.precision == "bf16" and device_type == "cuda") else torch.float32

    def _forward_with_last_hidden(inp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
            h = inp
            for idx, slot in enumerate(slots):
                if idx < len(slots) - 1:
                    h, _ = slot(h, tokens=None, use_checkpoint=False)
                else:
                    h = slot.layer(h)
                    logits = slot.lm_head(slot.norm(h))
        return logits.float(), h

    logits, last_h = _forward_with_last_hidden(seq)
    passes += 1

    tok = int(logits[0, -1].argmax(dim=-1).item())
    generated.append(tok)
    seq = torch.cat([seq, torch.tensor([[tok]], device=seq.device, dtype=torch.long)], dim=1)

    while len(generated) < max_new_tokens:
        if not has_mtp or (max_new_tokens - len(generated)) < 2:
            logits, last_h = _forward_with_last_hidden(seq)
            passes += 1
            tok = int(logits[0, -1].argmax(dim=-1).item())
            generated.append(tok)
            seq = torch.cat([seq, torch.tensor([[tok]], device=seq.device, dtype=torch.long)], dim=1)
            continue

        # Propose 1 draft token locally on final slot (0 WAN hops)
        draft_tok = _draft_from_final_slot(last_h[:, -1:, :], tok)
        drafts_proposed += 1

        # Verify draft_tok in a single parallel pipeline pass
        cand_seq = torch.cat([seq, torch.tensor([[draft_tok]], device=seq.device, dtype=torch.long)], dim=1)
        logits, last_h = _forward_with_last_hidden(cand_seq)
        passes += 1

        # Position -2 predicts the token after `seq[-1]` (verifying `draft_tok`)
        verified_tok = int(logits[0, -2].argmax(dim=-1).item())
        if verified_tok == draft_tok:
            drafts_accepted += 1
            generated.append(draft_tok)
            # Bonus token from position -1!
            bonus_tok = int(logits[0, -1].argmax(dim=-1).item())
            if len(generated) < max_new_tokens:
                generated.append(bonus_tok)
                seq = torch.cat([cand_seq, torch.tensor([[bonus_tok]], device=seq.device, dtype=torch.long)], dim=1)
                tok = bonus_tok
            else:
                seq = cand_seq
                tok = draft_tok
        else:
            # Draft rejected: emit exact verified_tok (lossless!) and rewind last_h to -2:-1
            generated.append(verified_tok)
            seq = torch.cat([seq, torch.tensor([[verified_tok]], device=seq.device, dtype=torch.long)], dim=1)
            last_h = last_h[:, :-1, :]
            tok = verified_tok

    return DecodingResult(
        generated_tokens=generated[:max_new_tokens],
        pipeline_forward_passes=passes,
        drafts_proposed=drafts_proposed,
        drafts_accepted=drafts_accepted,
    )
