"""Decoupled DiLoCo Async Quorum + SparseLoCo 2-bit Compression + Byzantine Filter.

Directly imports and reuses `ChunkingTransform` and `TopKCompressor` from the
vendored `pretrain/SparseLoCo/src/tplr/sparseloco.py` repository, combining them
with `OpenDecoupledDiloco`-style fragment-based asynchronous quorum merging and
permissionless P2P Byzantine attack defense.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from why.config import SecurityConfig, SyncConfig, VENDOR_PATHS


def _load_vendored_sparseloco():
    """Import vendored SparseLoCo module directly without triggering unused tplr.__init__ deps."""
    mod_path = VENDOR_PATHS["sparseloco"] / "tplr" / "sparseloco.py"
    spec = importlib.util.spec_from_file_location("_why_vendored_sparseloco", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load vendored SparseLoCo at {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_sparseloco_mod = _load_vendored_sparseloco()
ChunkingTransform = _sparseloco_mod.ChunkingTransform
TopKCompressor = _sparseloco_mod.TopKCompressor


@dataclass
class CompressedParamPayload:
    name: str
    idx: torch.Tensor
    val: torch.Tensor
    encoded_shape: Tuple[int, ...]
    orig_shape: Tuple[int, ...]
    quant_params: Optional[Tuple]
    raw_bf16_bytes: int
    wire_bytes: int


@dataclass
class CompressedSlotSubmission:
    peer_id: str
    slot_id: int
    step: int
    params: Dict[str, CompressedParamPayload]

    @property
    def raw_bf16_bytes(self) -> int:
        return sum(p.raw_bf16_bytes for p in self.params.values())

    @property
    def wire_bytes(self) -> int:
        return sum(p.wire_bytes for p in self.params.values())


@dataclass
class SyncStepMetrics:
    slot_id: int
    quorum_submitted: int
    quorum_accepted: int
    quorum_rejected: int
    rejected_peers: List[str] = field(default_factory=list)
    blacklisted_peers: List[str] = field(default_factory=list)
    raw_bf16_bytes: int = 0
    wire_bytes: int = 0

    @property
    def compression_ratio(self) -> float:
        return self.raw_bf16_bytes / max(self.wire_bytes, 1)


class SparseLoCoSlotCompressor:
    """Wraps vendored SparseLoCo `ChunkingTransform` + `TopKCompressor` with Error Feedback.

    Natively supports 1D, 2D, and TorchTitan-style 3D packed MoE weights (`w1_EFD`,
    `w2_EDF`, `w3_EFD`) by flattening >=3D tensors to 2D `(E*out, in)` for chunking.
    """

    @staticmethod
    def _to_chunkable_view(t: torch.Tensor) -> torch.Tensor:
        if t.ndim >= 3:
            return t.reshape(-1, t.shape[-1])
        return t

    def __init__(self, slot: nn.Module, sync_cfg: SyncConfig):
        self.sync_cfg = sync_cfg
        # Register 2D-projected shapes with ChunkingTransform so 3D MoE tensors work cleanly
        params_2d = [
            nn.Parameter(self._to_chunkable_view(p.data), requires_grad=True)
            for p in slot.parameters()
            if p.requires_grad
        ]
        self.transform = ChunkingTransform(
            [{"params": params_2d}],
            chunk_size=sync_cfg.chunk_size,
            use_dct=sync_cfg.use_dct,
        )
        self.compressor = TopKCompressor(
            use_quantization=sync_cfg.use_quantization,
            n_bins=sync_cfg.quantization_bins,
            range_in_sigmas=sync_cfg.quantization_range,
            use_randomk=False,
        )
        # Error feedback accumulators per parameter (kept on same device as param)
        self.error_buffers: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(p.data)
            for name, p in slot.named_parameters()
            if p.requires_grad
        }
        self._bits_per_val = max(1, int(math.ceil(math.log2(max(sync_cfg.quantization_bins, 2)))))

    @torch.no_grad()
    def compress_pseudo_gradients(
        self,
        peer_id: str,
        slot_id: int,
        step: int,
        offload_params: Dict[str, torch.Tensor],
        current_slot: nn.Module,
    ) -> CompressedSlotSubmission:
        """Compute delta = theta_offload - theta_current, apply Error Feedback, and compress."""
        payloads: Dict[str, CompressedParamPayload] = {}

        for name, param in current_slot.named_parameters():
            if not param.requires_grad:
                continue
            delta = offload_params[name].to(param.device, param.dtype) - param.data
            orig_shape = tuple(delta.shape)
            raw_bf16_bytes = delta.numel() * 2

            # Error feedback accumulation: e_t = decay * e_{t-1} + delta
            err = self.error_buffers[name].to(param.device, param.dtype)
            err.mul_(self.sync_cfg.error_decay).add_(delta)

            # Encode (flatten 3D MoE -> 2D) -> TopK + Quantize -> Decompress locally
            err_2d = self._to_chunkable_view(err)
            encoded = self.transform.encode(err_2d)
            idx, val, enc_shape, quant_params = self.compressor.compress(encoded, self.sync_cfg.top_k)

            # Reconstruct transmitted tensor to subtract from error feedback buffer
            reconstructed_enc = self.compressor.decompress(idx, val, enc_shape, encoded, quant_params)
            reconstructed = self.transform.decode(reconstructed_enc).reshape(orig_shape)
            err.sub_(reconstructed)
            self.error_buffers[name] = err

            # Exact wire bytes:
            n_kept = idx.numel()
            val_bytes = int(math.ceil(n_kept * self._bits_per_val / 8.0))
            idx_bytes = n_kept * 2
            meta_bytes = (self.sync_cfg.quantization_bins * 4 + 8) if quant_params is not None else 0
            wire_bytes = val_bytes + idx_bytes + meta_bytes

            payloads[name] = CompressedParamPayload(
                name=name,
                idx=idx.cpu(),
                val=val.cpu(),
                encoded_shape=tuple(enc_shape),
                orig_shape=orig_shape,
                quant_params=quant_params,
                raw_bf16_bytes=raw_bf16_bytes,
                wire_bytes=wire_bytes,
            )

        return CompressedSlotSubmission(
            peer_id=peer_id,
            slot_id=slot_id,
            step=step,
            params=payloads,
        )

    @torch.no_grad()
    def decompress_submission(
        self,
        submission: CompressedSlotSubmission,
        ref_slot: nn.Module,
    ) -> Dict[str, torch.Tensor]:
        """Decompress a peer's SparseLoCo submission back into dense pseudo-gradients."""
        dense: Dict[str, torch.Tensor] = {}
        ref_map = dict(ref_slot.named_parameters())

        for name, payload in submission.params.items():
            ref_p = ref_map[name]
            encoded_ref = self.transform.encode(self._to_chunkable_view(ref_p.data))
            rec_enc = self.compressor.decompress(
                payload.idx.to(ref_p.device),
                payload.val.to(ref_p.device),
                payload.encoded_shape,
                encoded_ref,
                payload.quant_params,
            )
            dense[name] = self.transform.decode(rec_enc).reshape(payload.orig_shape).float()
        return dense


class ByzantineGradientFilter:
    """Permissionless P2P Byzantine Defense (NaN/Inf + L2 Norm + Median Cosine Similarity)."""

    def __init__(self, sec_cfg: SecurityConfig):
        self.cfg = sec_cfg
        self.violations: Dict[str, int] = {}
        self.blacklist: set[str] = set()

    def is_blacklisted(self, peer_id: str) -> bool:
        return peer_id in self.blacklist

    def _record_violation(self, peer_id: str) -> None:
        self.violations[peer_id] = self.violations.get(peer_id, 0) + 1
        if self.violations[peer_id] >= self.cfg.max_consecutive_violations:
            self.blacklist.add(peer_id)

    def _record_clean(self, peer_id: str) -> None:
        self.violations[peer_id] = 0

    @torch.no_grad()
    def filter_and_merge(
        self,
        peer_grads: Dict[str, Dict[str, torch.Tensor]],
    ) -> Tuple[Optional[Dict[str, torch.Tensor]], List[str], List[str]]:
        """Filter out malicious/corrupted pseudo-gradients and return verified mean.

        Uses 3-stage defense designed specifically for sparse stochastic gradients:
          1. Blacklist & NaN/Inf rejection
          2. Relative L2 norm outlier rejection (> 3.5x peer median norm) + soft clip
          3. Pairwise median cosine similarity (immune to sparse zero-median collapse)
        """
        raw_candidates: Dict[str, Tuple[torch.Tensor, float]] = {}
        rejected: List[str] = []
        param_names: Optional[List[str]] = None

        # Stage 1: Blacklist + NaN/Inf check
        for peer_id, g_dict in peer_grads.items():
            if self.is_blacklisted(peer_id):
                rejected.append(peer_id)
                continue
            if param_names is None:
                param_names = list(g_dict.keys())

            flat = torch.cat([g_dict[k].reshape(-1) for k in param_names])
            if not torch.isfinite(flat).all():
                self._record_violation(peer_id)
                rejected.append(peer_id)
                continue

            l2_norm = float(flat.norm().item())
            if l2_norm == 0.0 or l2_norm > self.cfg.max_grad_l2_norm * 5.0:
                self._record_violation(peer_id)
                rejected.append(peer_id)
                continue

            raw_candidates[peer_id] = (flat, l2_norm)

        if not raw_candidates or param_names is None:
            return None, [], rejected

        # Stage 2: Relative L2 norm outlier rejection (catches exploding attacks at any scale)
        candidates: Dict[str, torch.Tensor] = {}
        if len(raw_candidates) >= 3:
            norms = sorted(v[1] for v in raw_candidates.values())
            median_norm = norms[len(norms) // 2]
            norm_ceiling = max(median_norm * 3.5, 1e-6)
        else:
            norm_ceiling = self.cfg.max_grad_l2_norm * 5.0

        for peer_id, (flat, l2_norm) in raw_candidates.items():
            if l2_norm > norm_ceiling:
                self._record_violation(peer_id)
                rejected.append(peer_id)
                continue
            if l2_norm > self.cfg.max_grad_l2_norm:
                scale = self.cfg.max_grad_l2_norm / l2_norm
                flat = flat * scale
                for k in param_names:
                    peer_grads[peer_id][k] = peer_grads[peer_id][k] * scale
            candidates[peer_id] = flat

        if not candidates:
            return None, [], rejected

        # Stage 3: Pairwise median cosine similarity (immune to sparse coordinate-median zeros)
        if len(candidates) >= 3:
            pids = list(candidates.keys())
            normed = torch.stack(
                [candidates[pid] / candidates[pid].norm().clamp(min=1e-8) for pid in pids],
                dim=0,
            )  # [M, P]
            cos_mat = normed @ normed.T  # [M, M]

            accepted_peers: List[str] = []
            for i, peer_id in enumerate(pids):
                others = [float(cos_mat[i, j].item()) for j in range(len(pids)) if j != i]
                others.sort()
                med_cos = others[len(others) // 2]
                if med_cos <= self.cfg.cosine_outlier_threshold:
                    self._record_violation(peer_id)
                    rejected.append(peer_id)
                else:
                    self._record_clean(peer_id)
                    accepted_peers.append(peer_id)
        else:
            accepted_peers = list(candidates.keys())
            for pid in accepted_peers:
                self._record_clean(pid)

        if not accepted_peers:
            return None, [], rejected

        # Average verified gradients
        merged: Dict[str, torch.Tensor] = {}
        inv_n = 1.0 / len(accepted_peers)
        for k in param_names:
            merged[k] = sum(peer_grads[pid][k] for pid in accepted_peers) * inv_n

        return merged, accepted_peers, rejected


class DecoupledSparseLoCoSyncer:
    """Asynchronous Fragment Syncer combining OpenDecoupledDiloco + SparseLoCo + Byzantine Defense."""

    def __init__(
        self,
        canonical_slot: nn.Module,
        sync_cfg: SyncConfig,
        sec_cfg: SecurityConfig,
    ):
        self.canonical_slot = canonical_slot
        self.sync_cfg = sync_cfg
        self.compressor = SparseLoCoSlotCompressor(canonical_slot, sync_cfg)
        self.security = ByzantineGradientFilter(sec_cfg)
        self.outer_momentum_buf: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(p.data, dtype=torch.float32)
            for name, p in canonical_slot.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def merge_quorum(
        self,
        slot_id: int,
        submissions: List[CompressedSlotSubmission],
        expected_groups: int,
    ) -> Tuple[bool, SyncStepMetrics]:
        """Decompress, filter Byzantine peers, check quorum, and apply Outer Nesterov SGD."""
        min_quorum = max(1, int(math.ceil(expected_groups * self.sync_cfg.quorum_ratio)))
        raw_bytes = sum(s.raw_bf16_bytes for s in submissions)
        wire_bytes = sum(s.wire_bytes for s in submissions)

        if len(submissions) < min_quorum:
            return False, SyncStepMetrics(
                slot_id=slot_id,
                quorum_submitted=len(submissions),
                quorum_accepted=0,
                quorum_rejected=0,
                blacklisted_peers=sorted(self.security.blacklist),
                raw_bf16_bytes=raw_bytes,
                wire_bytes=wire_bytes,
            )

        # Decompress each submission
        peer_grads: Dict[str, Dict[str, torch.Tensor]] = {}
        for sub in submissions:
            if self.security.is_blacklisted(sub.peer_id):
                continue
            peer_grads[sub.peer_id] = self.compressor.decompress_submission(sub, self.canonical_slot)

        merged, accepted, rejected = self.security.filter_and_merge(peer_grads)

        # Include already-blacklisted peers that tried to submit
        for sub in submissions:
            if sub.peer_id not in peer_grads and sub.peer_id not in rejected:
                rejected.append(sub.peer_id)

        if merged is None or not accepted:
            return False, SyncStepMetrics(
                slot_id=slot_id,
                quorum_submitted=len(submissions),
                quorum_accepted=0,
                quorum_rejected=len(rejected),
                rejected_peers=rejected,
                blacklisted_peers=sorted(self.security.blacklist),
                raw_bf16_bytes=raw_bytes,
                wire_bytes=wire_bytes,
            )

        # Apply Outer Nesterov SGD: theta_new = theta_old - outer_lr * g_nesterov
        lr = self.sync_cfg.outer_lr
        mu = self.sync_cfg.outer_momentum
        nesterov = self.sync_cfg.outer_nesterov

        for name, param in self.canonical_slot.named_parameters():
            if not param.requires_grad:
                continue
            g = merged[name].to(param.device, dtype=torch.float32)
            buf = self.outer_momentum_buf[name].to(param.device)
            buf.mul_(mu).add_(g)
            self.outer_momentum_buf[name] = buf
            update = g.add(buf, alpha=mu) if nesterov else buf
            param.data.copy_((param.data.float() - lr * update).to(param.dtype))

        return True, SyncStepMetrics(
            slot_id=slot_id,
            quorum_submitted=len(submissions),
            quorum_accepted=len(accepted),
            quorum_rejected=len(rejected),
            rejected_peers=rejected,
            blacklisted_peers=sorted(self.security.blacklist),
            raw_bf16_bytes=raw_bytes,
            wire_bytes=wire_bytes,
        )
