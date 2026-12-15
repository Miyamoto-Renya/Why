"""Slot-Partitioned DeepSeek-V3-style Sparse MoE + MLA + Final-Stage MTP Model.

Designed directly from Phase 0 contracts:
- Every logical slot (0 .. n_layers - 1) is an independent nn.Module so that
  heterogeneous GPUs (16 / 24 / 32 / 48 / 80+ GiB) can dynamically pack 1..K
  consecutive slots without ever splitting MoE experts across WAN.
- Slot 0 owns token embeddings + pluggable Stage-0 encoders (SigLIP 2 / physical)
  + dense warm-up layers.
- Slots 1 .. n_layers-2 each own ONE complete MoE + MLA layer (all routed +
  shared experts colocated in local VRAM -> 0 WAN All-to-All).
- Slot n_layers-1 owns the final layer + final RMSNorm + LM Head + MTP head
  (receiving shifted token IDs directly to keep TorchTitan MTP compatible with PP).
- Stage boundaries support FP8/INT8 activation quantization with exact byte tracking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from why.config import ModelConfig, WhyConfig


# -----------------------------------------------------------------------------
# Activation Quantization for 80 Mbps WAN Pipeline Boundaries
# -----------------------------------------------------------------------------


@dataclass
class QuantizedActivation:
    """Serialized FP8/INT8 activation payload crossing a WAN pipeline boundary."""

    data: torch.Tensor          # 1 byte/element (float8_e4m3fn or int8)
    scale: torch.Tensor         # float32 per-token or per-tensor scale
    orig_dtype: torch.dtype
    is_fp8: bool

    @property
    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size() + self.scale.numel() * self.scale.element_size()


def quantize_activation(x: torch.Tensor, mode: str = "fp8") -> QuantizedActivation:
    """Compress hidden states to 1 byte/element before crossing a WAN PP hop."""
    orig_dtype = x.dtype
    if mode == "fp8" and hasattr(torch, "float8_e4m3fn"):
        # Per-tensor absmax scaling into FP8 E4M3 range (max 448.0)
        amax = x.detach().abs().amax().clamp(min=1e-6)
        scale = (amax / 448.0).to(torch.float32)
        q = (x.detach().float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return QuantizedActivation(data=q, scale=scale, orig_dtype=orig_dtype, is_fp8=True)

    # Fallback: symmetric INT8 (also 1 byte/element, exact same 80 Mbps wire size)
    amax = x.detach().abs().amax().clamp(min=1e-6)
    scale = (amax / 127.0).to(torch.float32)
    q = (x.detach().float() / scale).round().clamp(-127, 127).to(torch.int8)
    return QuantizedActivation(data=q, scale=scale, orig_dtype=orig_dtype, is_fp8=False)


def dequantize_activation(payload: QuantizedActivation) -> torch.Tensor:
    return (payload.data.float() * payload.scale).to(payload.orig_dtype)


class _WANBoundaryQuant(torch.autograd.Function):
    """Straight-through estimator for 1-byte FP8/INT8 activation transfer across WAN."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, mode: str, stats: List[int]) -> torch.Tensor:
        payload = quantize_activation(x, mode=mode)
        stats.append(payload.nbytes)
        return dequantize_activation(payload)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None, None


def wan_boundary_transfer(x: torch.Tensor, mode: str, byte_log: List[int]) -> torch.Tensor:
    """Apply 1-byte WAN activation quantization and record wire bytes."""
    if mode == "none":
        byte_log.append(x.numel() * x.element_size())
        return x
    return _WANBoundaryQuant.apply(x, mode, byte_log)


# -----------------------------------------------------------------------------
# Core Building Blocks (DeepSeek-V3 MLA + Aux-loss-free Sparse MoE + MTP)
# -----------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D_rope]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _build_rope_cache(seq_len: int, rope_dim: int, theta: float, device: torch.device, dtype: torch.dtype):
    half = rope_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, half]
    return freqs.cos().to(dtype)[None, None, :, :], freqs.sin().to(dtype)[None, None, :, :]


class MLAAttention(nn.Module):
    """Multi-head Latent Attention (DeepSeek-V3 style compressed KV cache)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.q_lora_rank = cfg.q_lora_rank
        self.kv_lora_rank = cfg.kv_lora_rank
        self.qk_nope_head_dim = cfg.qk_nope_head_dim
        self.qk_rope_head_dim = cfg.qk_rope_head_dim
        self.v_head_dim = cfg.v_head_dim
        self.rope_theta = cfg.rope_theta

        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(self.q_lora_rank)
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * qk_head_dim, bias=False)

        self.wkv_a = nn.Linear(self.dim, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_norm = RMSNorm(self.kv_lora_rank)
        self.wkv_b = nn.Linear(
            self.kv_lora_rank, self.n_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )
        self.wo = nn.Linear(self.n_heads * self.v_head_dim, self.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq_b(self.q_norm(self.wq_a(x)))
        q = q.view(B, T, self.n_heads, self.qk_nope_head_dim + self.qk_rope_head_dim).transpose(1, 2)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        kv_compressed = self.wkv_a(x)
        c_kv, k_rope = kv_compressed.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.wkv_b(self.kv_norm(c_kv)).view(B, T, self.n_heads, self.qk_nope_head_dim + self.v_head_dim)
        kv = kv.transpose(1, 2)
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        cos, sin = _build_rope_cache(T, self.qk_rope_head_dim, self.rope_theta, x.device, x.dtype)
        q_rope = _apply_rotary_emb(q_rope, cos, sin)
        k_rope = _apply_rotary_emb(k_rope.unsqueeze(1).expand(B, self.n_heads, T, self.qk_rope_head_dim), cos, sin)

        q_full = torch.cat([q_nope, q_rope], dim=-1)
        k_full = torch.cat([k_nope, k_rope], dim=-1)

        out = F.scaled_dot_product_attention(q_full, k_full, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.v_head_dim)
        return self.wo(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class AuxLossFreeMoE(nn.Module):
    """TorchTitan-aligned Fine-grained Sparse MoE with Packed 3D Expert Weights & Grouped GEMM.

    Matches `torchtitan/models/deepseek_v3/flavors.py` parameter layout (`w1_EFD`,
    `w2_EDF`, `w3_EFD`) and eliminates Python for-loops / CUDA-CPU `.nonzero()` syncs:
      - Fast Path A: `torch._grouped_mm` (Ampere/Hopper SM80+ native grouped GEMM)
      - Fast Path B: Zero-loop vectorized batched `torch.bmm` across all experts (T4/CPU)
    All experts of this layer remain strictly colocated inside the same Logical Slot
    (zero WAN All-to-All communication).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.dim = cfg.dim
        self.moe_hidden_dim = cfg.moe_hidden_dim
        self.num_experts = cfg.num_experts
        self.top_k = cfg.router_top_k
        self.route_scale = cfg.router_route_scale
        self.route_norm = cfg.router_route_norm
        self.bias_update_speed = cfg.router_bias_update_speed

        self.gate = nn.Linear(cfg.dim, cfg.num_experts, bias=False)
        # Aux-loss-free dynamic load balancing bias (updated AFTER backward/step)
        self.register_buffer("expert_bias", torch.zeros(cfg.num_experts, dtype=torch.float32))
        self.register_buffer("last_expert_load", torch.zeros(cfg.num_experts, dtype=torch.float32))

        self.shared_experts = SwiGLUFFN(cfg.dim, cfg.moe_hidden_dim * cfg.num_shared_experts)

        # TorchTitan-style packed 3D routed expert weights:
        # w1_EFD: [E, F, D], w2_EDF: [E, D, F], w3_EFD: [E, F, D]
        self.w1_EFD = nn.Parameter(torch.empty(cfg.num_experts, cfg.moe_hidden_dim, cfg.dim))
        self.w2_EDF = nn.Parameter(torch.empty(cfg.num_experts, cfg.dim, cfg.moe_hidden_dim))
        self.w3_EFD = nn.Parameter(torch.empty(cfg.num_experts, cfg.moe_hidden_dim, cfg.dim))
        nn.init.trunc_normal_(self.w1_EFD, std=0.02)
        nn.init.trunc_normal_(self.w2_EDF, std=0.02)
        nn.init.trunc_normal_(self.w3_EFD, std=0.02)

        # Probe native grouped_mm availability (requires SM80+ on CUDA)
        self._use_grouped_mm = (
            hasattr(torch, "_grouped_mm")
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(0)[0] >= 8
        )

    def _routed_forward_batched_bmm(
        self,
        flat_x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_w: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-Python-loop vectorized batched GEMM across all E experts simultaneously."""
        N, D = flat_x.shape
        E = self.num_experts
        K = self.top_k

        flat_experts = topk_idx.reshape(-1)                           # [N*K]
        flat_weights = topk_w.reshape(-1)                             # [N*K]
        token_ids = torch.arange(N, device=flat_x.device).repeat_interleave(K)  # [N*K]

        # Sort assignments by expert ID on GPU
        order = torch.argsort(flat_experts)
        s_experts = flat_experts[order]
        s_tokens = token_ids[order]
        s_weights = flat_weights[order]
        s_x = flat_x[s_tokens]                                        # [N*K, D]

        counts = torch.bincount(s_experts, minlength=E)               # [E]
        max_cap = int(counts.max().item())
        if max_cap == 0:
            return torch.zeros_like(flat_x)

        # Compute within-expert slot position [0 .. count_e - 1] purely vectorized on GPU
        starts = counts.cumsum(0) - counts                            # [E]
        within_pos = torch.arange(s_experts.numel(), device=flat_x.device) - starts[s_experts]

        # Scatter into dense [E, max_cap, D] buffer -> 3 fused cuBLAS bmm calls for ALL experts
        compute_dtype = self.w1_EFD.dtype if not torch.is_autocast_enabled() else torch.get_autocast_dtype(flat_x.device.type)
        x_buf = torch.zeros((E, max_cap, D), device=flat_x.device, dtype=compute_dtype)
        x_buf[s_experts, within_pos] = s_x.to(compute_dtype)

        w1 = self.w1_EFD.to(compute_dtype)
        w3 = self.w3_EFD.to(compute_dtype)
        w2 = self.w2_EDF.to(compute_dtype)

        h1 = torch.bmm(x_buf, w1.transpose(1, 2))                     # [E, max_cap, F]
        h3 = torch.bmm(x_buf, w3.transpose(1, 2))                     # [E, max_cap, F]
        y_buf = torch.bmm(F.silu(h1) * h3, w2.transpose(1, 2))        # [E, max_cap, D]

        # Gather back & weighted scatter-add to tokens
        s_y = y_buf[s_experts, within_pos] * s_weights.to(compute_dtype).unsqueeze(-1)
        out = torch.zeros((N, D), device=flat_x.device, dtype=compute_dtype)
        out.index_add_(0, s_tokens, s_y)
        return out

    def _routed_forward_grouped_mm(
        self,
        flat_x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_w: torch.Tensor,
    ) -> torch.Tensor:
        """Native SM80+ `torch._grouped_mm` path (zero padding, zero Python loops)."""
        N, D = flat_x.shape
        E = self.num_experts
        K = self.top_k

        flat_experts = topk_idx.reshape(-1)
        flat_weights = topk_w.reshape(-1)
        token_ids = torch.arange(N, device=flat_x.device).repeat_interleave(K)

        order = torch.argsort(flat_experts)
        s_experts = flat_experts[order]
        s_tokens = token_ids[order]
        s_weights = flat_weights[order]

        compute_dtype = torch.bfloat16 if torch.is_autocast_enabled() else flat_x.dtype
        s_x = flat_x[s_tokens].to(compute_dtype)
        offs = torch.bincount(s_experts, minlength=E).cumsum(0, dtype=torch.int32)

        h1 = torch._grouped_mm(s_x, self.w1_EFD.to(compute_dtype).transpose(1, 2), offs=offs)
        h3 = torch._grouped_mm(s_x, self.w3_EFD.to(compute_dtype).transpose(1, 2), offs=offs)
        s_y = torch._grouped_mm(F.silu(h1) * h3, self.w2_EDF.to(compute_dtype).transpose(1, 2), offs=offs)
        s_y = s_y * s_weights.to(compute_dtype).unsqueeze(-1)

        out = torch.zeros((N, D), device=flat_x.device, dtype=compute_dtype)
        out.index_add_(0, s_tokens, s_y)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat_x = x.view(-1, D)

        # Sigmoid scoring + aux-loss-free bias for routing selection
        raw_scores = torch.sigmoid(self.gate(flat_x).float())
        biased_scores = raw_scores + self.expert_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)

        # Gather unbiased weights for actual combination
        topk_w = torch.gather(raw_scores, dim=-1, index=topk_idx)
        if self.route_norm:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        topk_w = (topk_w * self.route_scale).to(x.dtype)

        # Record expert load during training; actual bias update happens AFTER backward()
        if self.training:
            with torch.no_grad():
                counts = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts).float()
                self.last_expert_load.copy_(counts)

        shared_out = self.shared_experts(flat_x)
        if self._use_grouped_mm and flat_x.is_cuda:
            routed_out = self._routed_forward_grouped_mm(flat_x, topk_idx, topk_w)
        else:
            routed_out = self._routed_forward_batched_bmm(flat_x, topk_idx, topk_w)

        out = shared_out + routed_out.to(shared_out.dtype)
        return out.view(B, T, D)

    @torch.no_grad()
    def update_aux_free_bias(self) -> None:
        """Update aux-loss-free load balancing bias AFTER backward/step."""
        avg_load = self.last_expert_load.mean()
        if avg_load > 0:
            self.expert_bias.add_(self.bias_update_speed * torch.sign(avg_load - self.last_expert_load))


class WhyTransformerLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, is_moe: bool):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.attn = MLAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim)
        self.ffn = AuxLossFreeMoE(cfg) if is_moe else SwiGLUFFN(cfg.dim, cfg.dense_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class WhyMTPBlock(nn.Module):
    """DeepSeek-V3 Multi-Token Prediction block owned exclusively by the final slot."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.enorm = RMSNorm(cfg.dim)
        self.hnorm = RMSNorm(cfg.dim)
        self.eh_proj = nn.Linear(cfg.dim * 2, cfg.dim, bias=False)
        self.block = WhyTransformerLayer(cfg, is_moe=True)
        self.mtp_norm = RMSNorm(cfg.dim)

    def forward(self, hidden: torch.Tensor, shifted_emb: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([self.hnorm(hidden), self.enorm(shifted_emb)], dim=-1)
        h = self.eh_proj(combined)
        h = self.block(h)
        return self.mtp_norm(h)


class Stage0MultimodalSlot(nn.Module):
    """Pluggable Stage-0 encoder slot (Real SigLIP 2 AnyRes Vision + PhysicalPatchEncoder).

    Instantiated ONLY on LogicalSlot(slot_id=0) -> 0 bytes multimodal VRAM on Stages 1..N-1.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.vision_enabled = cfg.stage0_encoders.vision_enabled
        self.physical_enabled = cfg.stage0_encoders.physical_slot_enabled
        if self.vision_enabled:
            from why.model.multimodal import SigLIP2AnyResEncoder

            self.vision_encoder = SigLIP2AnyResEncoder(
                out_dim=cfg.dim,
                model_name=cfg.stage0_encoders.vision_encoder,
                dynamic_res=cfg.stage0_encoders.vision_dynamic_res,
                freeze_vision=cfg.stage0_encoders.vision_freeze_steps > 0,
            )
        if self.physical_enabled:
            from why.model.multimodal import PhysicalPatchEncoder

            self.physical_encoder = PhysicalPatchEncoder(in_channels=8, patch_size=8, out_dim=cfg.dim)

    def forward(
        self,
        tok_emb: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        physical_series: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.vision_enabled and pixel_values is not None:
            v_toks = self.vision_encoder(pixel_values).to(tok_emb.dtype)
            n_v = min(v_toks.shape[1], tok_emb.shape[1])
            tok_emb = torch.cat([v_toks[:, :n_v, :], tok_emb[:, n_v:, :]], dim=1)
        if self.physical_enabled and physical_series is not None:
            p_toks = self.physical_encoder(physical_series).to(tok_emb.dtype)
            n_p = min(p_toks.shape[1], tok_emb.shape[1])
            tok_emb = torch.cat([p_toks[:, :n_p, :], tok_emb[:, n_p:, :]], dim=1)
        return tok_emb


# -----------------------------------------------------------------------------
# Logical Slot Modules & Elastic Heterogeneous Slot Packer
# -----------------------------------------------------------------------------


class LogicalSlot(nn.Module):
    """One atomic pipeline slot (0 .. n_layers - 1) that can be placed on any GPU."""

    def __init__(self, slot_id: int, cfg: ModelConfig):
        super().__init__()
        self.slot_id = slot_id
        self.n_layers = cfg.n_layers
        self.is_first = slot_id == 0
        self.is_last = slot_id == cfg.n_layers - 1

        if self.is_first:
            self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
            self.stage0_encoders = Stage0MultimodalSlot(cfg)

        is_moe = slot_id >= cfg.n_dense_layers
        self.layer = WhyTransformerLayer(cfg, is_moe=is_moe)

        if self.is_last:
            self.norm = RMSNorm(cfg.dim)
            self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
            self.num_mtp_layers = cfg.num_mtp_layers
            if cfg.num_mtp_layers > 0:
                # Lightweight embedding copy on final slot so MTP needs only int32 token IDs over WAN
                self.mtp_tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
                self.mtp_blocks = nn.ModuleList([WhyMTPBlock(cfg) for _ in range(cfg.num_mtp_layers)])

    def forward(
        self,
        x: torch.Tensor,
        *,
        tokens: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        physical_series: Optional[torch.Tensor] = None,
        use_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        if self.is_first:
            x = self.stage0_encoders(
                self.tok_embeddings(x),
                pixel_values=pixel_values,
                physical_series=physical_series,
            )

        if use_checkpoint and self.training and x.requires_grad:
            x = grad_checkpoint(self.layer, x, use_reentrant=False)
        else:
            x = self.layer(x)

        if not self.is_last:
            return x, None

        main_logits = self.lm_head(self.norm(x))
        mtp_logits: Optional[List[torch.Tensor]] = None
        if self.num_mtp_layers > 0 and tokens is not None:
            mtp_logits = []
            prev_h = x
            for depth, mtp_block in enumerate(self.mtp_blocks, start=1):
                # Shift tokens left by `depth` (pad tail with 0)
                shifted = F.pad(tokens[:, depth:], (0, depth), value=0)
                shifted_emb = self.mtp_tok_embeddings(shifted)
                prev_h = mtp_block(prev_h, shifted_emb)
                mtp_logits.append(self.lm_head(prev_h))
        return main_logits, mtp_logits


def build_logical_slots(cfg: WhyConfig) -> nn.ModuleList:
    """Build all `n_layers` logical slots using the exact Phase 0 contract."""
    return nn.ModuleList([LogicalSlot(i, cfg.model) for i in range(cfg.model.n_layers)])


@dataclass
class NodeSlotAssignment:
    node_id: str
    vram_gib: float
    tflops_tier: str
    slot_ids: List[int]


def pack_slots_for_heterogeneous_nodes(
    node_vram_gib: List[Tuple[str, float, str]],
    cfg: WhyConfig,
) -> List[NodeSlotAssignment]:
    """Dynamically pack `logical_slots` across arbitrary heterogeneous GPUs.

    Hardware-agnostic & scale-agnostic: larger GPUs (32/48/80 GiB) automatically
    pack multiple consecutive slots to minimize WAN pipeline hops.
    """
    total_slots = cfg.pretrain.parallelism.logical_slots
    slot_vram = cfg.pretrain.slot_static_vram_gib
    min_vram = cfg.pretrain.min_worker_vram_gib

    eligible = [(nid, vram, tier) for nid, vram, tier in node_vram_gib if vram >= min_vram]
    if not eligible:
        raise ValueError(f"No nodes meet min_worker_vram_gib={min_vram}")

    # Compute slot capacity per node (reserve ~30% VRAM for activations & buffers)
    capacities = []
    for nid, vram, tier in eligible:
        usable = vram * 0.70
        cap = max(1, int(usable // max(slot_vram, 1e-6)))
        capacities.append((nid, vram, tier, cap))

    total_cap = sum(c[3] for c in capacities)
    if total_cap < total_slots:
        raise ValueError(
            f"Insufficient cluster VRAM capacity ({total_cap} slots) for {total_slots} logical slots."
        )

    assignments: List[NodeSlotAssignment] = []
    cursor = 0
    for idx, (nid, vram, tier, cap) in enumerate(capacities):
        if cursor >= total_slots:
            break
        remaining_slots = total_slots - cursor
        remaining_nodes = len(capacities) - idx
        # Balanced packing: respect node capacity while spreading evenly if plenty of nodes
        take = min(cap, max(1, math.ceil(remaining_slots / remaining_nodes)))
        take = min(take, remaining_slots)
        assignments.append(
            NodeSlotAssignment(
                node_id=nid,
                vram_gib=vram,
                tflops_tier=tier,
                slot_ids=list(range(cursor, cursor + take)),
            )
        )
        cursor += take

    return assignments


def compute_why_loss(
    main_logits: torch.Tensor,
    mtp_logits: Optional[List[torch.Tensor]],
    tokens: torch.Tensor,
    mtp_loss_scale: float = 0.3,
) -> Tuple[torch.Tensor, float, float]:
    """Compute main NTP loss + DeepSeek-V3 shifted MTP loss."""
    # Main next-token prediction: logits[:, :-1] -> tokens[:, 1:]
    main_loss = F.cross_entropy(
        main_logits[:, :-1, :].reshape(-1, main_logits.size(-1)),
        tokens[:, 1:].reshape(-1),
    )
    mtp_loss_val = 0.0
    total_loss = main_loss

    if mtp_logits:
        mtp_losses = []
        for depth, logits_d in enumerate(mtp_logits, start=1):
            shift = depth + 1
            if tokens.size(1) <= shift:
                continue
            l_d = F.cross_entropy(
                logits_d[:, :-shift, :].reshape(-1, logits_d.size(-1)),
                tokens[:, shift:].reshape(-1),
            )
            mtp_losses.append(l_d)
        if mtp_losses:
            mtp_mean = torch.stack(mtp_losses).mean()
            mtp_loss_val = float(mtp_mean.detach().item())
            total_loss = main_loss + mtp_loss_scale * mtp_mean

    return total_loss, float(main_loss.detach().item()), mtp_loss_val


def save_slot_checkpoint(slot: LogicalSlot, path: str | Path) -> Path:
    """Save a single LogicalSlot in standard safetensors format (for churn hot-swap)."""
    from safetensors.torch import save_file

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in slot.state_dict().items()}
    save_file(tensors, str(out_path))
    return out_path


def load_slot_checkpoint(slot: LogicalSlot, path: str | Path, device: torch.device) -> None:
    """Hot-swap a LogicalSlot state from safetensors."""
    from safetensors.torch import load_file

    tensors = load_file(str(path), device=str(device))
    slot.load_state_dict(tensors, strict=True)
