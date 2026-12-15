"""Real Stage-0 Multimodal Encoders: SigLIP 2 (AnyRes Dynamic-Res) & PhysicalPatchEncoder.

Strictly instantiated ONLY on Pipeline Stage 0 (`LogicalSlot(slot_id=0)`),
keeping Stages 1..N-1 at 0 bytes of multimodal VRAM overhead.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUProjector(nn.Module):
    """2-layer SwiGLU multimodal projector aligning encoder features to Why? `d_model`."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        hidden = max(out_dim, in_dim)
        self.w1 = nn.Linear(in_dim, hidden, bias=False)
        self.w3 = nn.Linear(in_dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SigLIP2AnyResEncoder(nn.Module):
    """Real HuggingFace SigLIP 2 Vision Encoder with AnyRes dynamic-resolution tiling.

    - Loads real pretrained SigLIP 2 vision tower (e.g. `google/siglip2-base-patch16-224`
      or `google/siglip2-so400m-patch14-384`) when available, with an exact-interface
      lightweight patch-conv fallback for offline/stub unit testing.
    - AnyRes tiling: splits high-res code screenshots / charts into `[global_thumb,
      tile_1, ..., tile_K]`, encodes each tile through SigLIP 2, pools spatial tokens,
      and projects into `d_model`.
    - Freezes vision backbone weights by default (`freeze_vision=True`) so only the
      compact SwiGLU projector trains during early alignment.
    """

    def __init__(
        self,
        out_dim: int,
        model_name: str = "google/siglip2-base-patch16-224",
        dynamic_res: bool = True,
        tile_size: int = 224,
        max_tiles: int = 4,
        freeze_vision: bool = True,
        pool_tokens_per_tile: int = 16,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.model_name = model_name
        self.dynamic_res = dynamic_res
        self.tile_size = tile_size
        self.max_tiles = max_tiles
        self.pool_tokens_per_tile = pool_tokens_per_tile
        self.backend = "stub_patch_conv"
        self.vision_model: Optional[nn.Module] = None

        vision_hidden = 768
        if not model_name.startswith("stub"):
            try:
                from transformers import AutoModel  # type: ignore

                full = AutoModel.from_pretrained(model_name)
                v_mod = getattr(full, "vision_model", full)
                vision_hidden = int(getattr(v_mod.config, "hidden_size", 768))
                self.tile_size = int(getattr(v_mod.config, "image_size", tile_size))
                if freeze_vision:
                    for p in v_mod.parameters():
                        p.requires_grad_(False)
                self.vision_model = v_mod
                self.backend = f"hf:{model_name}"
            except Exception:
                self.vision_model = None

        if self.vision_model is None:
            # Lightweight offline fallback with identical [B, 3, H, W] -> [B, N, vision_hidden] API
            self.stub_conv = nn.Conv2d(3, vision_hidden, kernel_size=16, stride=16, bias=False)

        self.projector = SwiGLUProjector(vision_hidden, out_dim)

    def _split_anyres_tiles(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Convert [B, 3, H, W] into [B * num_tiles, 3, tile_size, tile_size]."""
        B, C, H, W = pixel_values.shape
        ts = self.tile_size
        thumb = F.interpolate(pixel_values, size=(ts, ts), mode="bilinear", align_corners=False)
        if not self.dynamic_res or (H <= ts and W <= ts):
            return thumb

        # 2x2 high-res quadrant crops + global thumbnail (capped at max_tiles)
        mid_h, mid_w = H // 2, W // 2
        crops = [
            pixel_values[:, :, :mid_h, :mid_w],
            pixel_values[:, :, :mid_h, mid_w:],
            pixel_values[:, :, mid_h:, :mid_w],
            pixel_values[:, :, mid_h:, mid_w:],
        ]
        tiles = [thumb] + [
            F.interpolate(c, size=(ts, ts), mode="bilinear", align_corners=False)
            for c in crops[: max(0, self.max_tiles - 1)]
        ]
        # [B, T_tiles, 3, ts, ts] -> [B * T_tiles, 3, ts, ts]
        return torch.stack(tiles, dim=1).reshape(-1, C, ts, ts)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode raw RGB image tensor [B, 3, H, W] -> [B, N_vis_tokens, out_dim]."""
        B = pixel_values.shape[0]
        tiles = self._split_anyres_tiles(pixel_values)
        num_tiles = tiles.shape[0] // B

        if self.vision_model is not None:
            v_dtype = next(self.vision_model.parameters()).dtype
            out = self.vision_model(pixel_values=tiles.to(v_dtype))
            feats = out.last_hidden_state  # [B*num_tiles, S, H_v]
        else:
            x = self.stub_conv(tiles.to(self.stub_conv.weight.dtype))
            feats = x.flatten(2).transpose(1, 2)

        # Adaptive spatial token pooling per tile to keep Stage-0 sequence length bounded
        feats = feats.transpose(1, 2)  # [B*num_tiles, H_v, S]
        pooled = F.adaptive_avg_pool1d(feats, self.pool_tokens_per_tile).transpose(1, 2)
        pooled = pooled.reshape(B, num_tiles * self.pool_tokens_per_tile, -1)
        return self.projector(pooled.to(self.projector.w1.weight.dtype))


class PhysicalPatchEncoder(nn.Module):
    """1D Convolutional Patch Encoder for raw multi-channel physical/sensor streams.

    Converts continuous numerical time-series `[B, T_phys, C_in]` into
    `[B, N_patches, out_dim]` tokens seamlessly injected into Stage 0.
    """

    def __init__(self, in_channels: int = 8, patch_size: int = 8, out_dim: int = 512):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.conv = nn.Conv1d(in_channels, out_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, series: torch.Tensor) -> torch.Tensor:
        # series: [B, T_phys, C] -> adapt channels if needed
        B, T, C = series.shape
        if C < self.in_channels:
            pad = torch.zeros((B, T, self.in_channels - C), device=series.device, dtype=series.dtype)
            series = torch.cat([series, pad], dim=-1)
        elif C > self.in_channels:
            series = series[:, :, : self.in_channels]

        # [B, C, T] -> 1D patch conv -> [B, N_patches, out_dim]
        x = series.transpose(1, 2).to(self.conv.weight.dtype)
        if x.shape[-1] < self.patch_size:
            x = F.pad(x, (0, self.patch_size - x.shape[-1]))
        patches = self.conv(x).transpose(1, 2)
        return self.norm(patches)
