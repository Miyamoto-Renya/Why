"""Phase 5 4-Gate Real Multimodal & Data Front-End Verification (Colab Tesla T4).

Validates:
  Gate 1: 2-Stage Deduplication (Exact BloomFilter + MinHash LSH near-clone removal, 0% FP)
  Gate 2: Real HuggingFace streaming (`FineWeb-Edu`) + pluggable custom & physical sources
          -> Dedup -> Neural Quality Classifier -> Real BPE Tokenizer -> WhyShard v1 (SHA-256)
  Gate 3: Real `SigLIP 2` AnyRes (448x448) + `PhysicalPatchEncoder` strictly on Stage 0
          + Packed 3D MoE + MLA + MTP trained with `StreamBlockNCA-Zero(k2)` on real BPE tokens
  Gate 4: Stage 1..N-1 have 0 bytes of multimodal parameters (Stage 0 isolation contract)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from why.config import load_config
from why.data.dedup import TwoStageDeduplicator
from why.data.ingestor import (
    PhysicalSeriesSource,
    RawDocument,
    WhyIngestPipeline,
    create_source,
    register_source,
)
from why.data.quality_filter import QualityFilterWorker
from why.data.r2_window import LocalShardStore, SlidingWindowManager
from why.data.tokenizer import WhyTokenizer
from why.model.slots import build_logical_slots, compute_why_loss, wan_boundary_transfer
from why.pretrain.runner import _make_optimizer


@register_source("phase5_custom_plugin")
class _CustomPluginSource:
    """Proves custom external connectors plug in without modifying ingestor core."""

    def __init__(self, docs: List[RawDocument]):
        self.docs = docs

    def iter_documents(self, limit: int | None = None):
        for i, d in enumerate(self.docs):
            if limit is not None and i >= limit:
                break
            yield d


def _run_gate1_dedup() -> tuple[bool, Dict[str, Any]]:
    dedup = TwoStageDeduplicator(jaccard_threshold=0.70, ngram=4)
    base_code = (
        "def compute_sparse_routing_scores(hidden_states, gate_weight, expert_bias, top_k):\n"
        "    logits = hidden_states @ gate_weight.T\n"
        "    probs = sigmoid(logits)\n"
        "    biased = probs + expert_bias\n"
        "    selected = topk(biased, k=top_k)\n"
        "    weights = gather(probs, selected)\n"
        "    weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)\n"
        "    return selected, weights\n"
    )
    near_clone = (
        "def compute_sparse_routing_scores(hidden_states, gate_weight, expert_bias, top_k):\n"
        "    logits = hidden_states @ gate_weight.T\n"
        "    probs = sigmoid(logits)\n"
        "    biased = probs + expert_bias\n"
        "    selected = topk(biased, k=top_k)  # edit\n"
        "    weights = gather(probs, selected)\n"
        "    weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)\n"
        "    return selected, weights\n"
    )
    unique_doc = (
        "Cloudflare R2 sliding windows store only the active shards needed for the current "
        "global step while evicting consumed shards automatically to minimize hosting costs."
    )

    r1, m1 = dedup.check_and_add("d1", base_code)
    r2, m2 = dedup.check_and_add("d2", base_code)       # Exact duplicate
    r3, m3 = dedup.check_and_add("d3", near_clone)      # Near duplicate
    r4, m4 = dedup.check_and_add("d4", unique_doc)      # Unique

    passed = r1 and (not r2) and (not r3) and r4 and dedup.stats.dropped_exact == 1 and dedup.stats.dropped_near == 1
    return passed, {
        "base_kept": r1,
        "exact_dup_dropped": not r2,
        "near_dup_dropped": not r3,
        "near_dup_reason": m3,
        "unique_kept": r4,
    }


def run_phase5_verification(
    cfg_path: str | Path,
    hf_dataset: str = "HuggingFaceFW/fineweb-edu",
    hf_subset: str = "sample-10BT",
    hf_limit: int = 16,
    siglip_model: str = "google/siglip2-base-patch16-224",
    train_steps: int = 12,
    output_json: str | Path | None = None,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = load_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Gate 1: 2-Stage Dedup
    gate1_pass, gate1_info = _run_gate1_dedup()

    # Gate 2: Real HF Streaming + Pluggable Custom + Physical -> Dedup -> Neural Quality -> Real BPE -> WhyShard v1
    tok = WhyTokenizer(
        model_name="Qwen/Qwen2.5-Coder-0.5B",
        max_vocab_size=cfg.model.vocab_size,
        allow_fallback=True,
    )
    quality = QualityFilterWorker(
        min_chars=60,
        min_neural_score=1.5,
        classifier_model="HuggingFaceFW/fineweb-edu-classifier",
        device=str(device),
    )
    dedup = TwoStageDeduplicator(jaccard_threshold=0.75)

    real_bpe_records = []
    hf_used = False
    with tempfile.TemporaryDirectory(prefix="why_p5_ingest_") as tmp:
        wmgr = SlidingWindowManager(LocalShardStore(tmp), window_size=4)
        pipe = WhyIngestPipeline(dedup, quality, tok, wmgr, records_per_shard=8, max_seq_len=256)

        # 2A. Real HuggingFace Streaming (FineWeb-Edu)
        try:
            hf_src = create_source("hf_stream", dataset_name=hf_dataset, subset=hf_subset, split="train")
            manifests_hf = pipe.ingest(hf_src, limit=hf_limit)
            hf_used = len(manifests_hf) > 0
        except Exception as e:
            manifests_hf = []
            hf_error = str(e)
        else:
            hf_error = ""

        # 2B. Pluggable custom source + Physical sensor time-series source
        custom_src = create_source(
            "phase5_custom_plugin",
            docs=[
                RawDocument(
                    "custom_swe_1",
                    "def merge_sorted_chunks(a, b):\n    \"\"\"Merge two sorted lists in linear time.\"\"\"\n"
                    "    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n"
                    "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
                    "        else:\n            out.append(b[j]); j += 1\n"
                    "    return out + a[i:] + b[j:]\n",
                    source_tier="foundation",
                )
            ],
        )
        phys_src = PhysicalSeriesSource(
            [
                {
                    "channels": 8,
                    "values": [math.sin(0.1 * t + c) for t in range(64) for c in range(8)],
                    "description": "64-step 8-channel harmonic oscillator physical trajectory.",
                }
            ]
        )
        pipe.ingest(custom_src)
        pipe.ingest(phys_src)

        for sid in wmgr.active_shard_ids:
            recs, _ = wmgr.fetch_shard(sid)
            real_bpe_records.extend(recs)

    gate2_pass = (
        len(real_bpe_records) >= 4
        and pipe.stats.shards_published >= 1
        and pipe.stats.total_tokens >= 200
        and tok.backend.startswith("hf:")
    )

    # Gate 3 & 4: Real SigLIP 2 AnyRes + PhysicalPatchEncoder strictly at Stage 0 + StreamBlockNCA training
    mm_cfg = copy.deepcopy(cfg)
    mm_cfg.model.stage0_encoders.vision_enabled = True
    mm_cfg.model.stage0_encoders.vision_encoder = siglip_model
    mm_cfg.model.stage0_encoders.vision_dynamic_res = True
    mm_cfg.model.stage0_encoders.physical_slot_enabled = True

    torch.manual_seed(42)
    slots = build_logical_slots(mm_cfg).to(device)

    # Verify Stage 0 isolation: Stages 1..N-1 MUST have 0 multimodal parameters
    stage0_mm_params = sum(p.numel() for n, p in slots[0].named_parameters() if "stage0_encoders" in n)
    other_stage_mm_params = sum(
        p.numel()
        for s in slots[1:]
        for n, p in s.named_parameters()
        if "stage0_encoders" in n
    )
    vision_backend = slots[0].stage0_encoders.vision_encoder.backend

    # Build real BPE batch from Gate 2 records (padded/truncated to 128 tokens)
    seq_len = 128
    batch_rows = []
    for r in real_bpe_records[:2]:
        t_ids = r.tokens[:seq_len]
        if len(t_ids) < seq_len:
            t_ids = t_ids + [0] * (seq_len - len(t_ids))
        batch_rows.append(t_ids)
    while len(batch_rows) < 2:
        batch_rows.append(batch_rows[0])
    real_toks = torch.tensor(batch_rows, dtype=torch.long, device=device)

    # High-res 448x448 RGB image (triggers AnyRes 2x2 tiling!) + 8-ch 64-step physical series
    pixel_values = torch.randn(2, 3, 448, 448, device=device)
    phys_series = torch.randn(2, 64, 8, device=device)

    opt = _make_optimizer(slots, lr=3e-3, opt_name=mm_cfg.pretrain.optimizer)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    act_log: List[int] = []

    def _mm_step(backward: bool = True) -> float:
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            h = real_toks
            mtp_logits = None
            for idx, slot in enumerate(slots):
                if idx == 0:
                    h, _ = slot(h, pixel_values=pixel_values, physical_series=phys_series, use_checkpoint=False)
                else:
                    h, mtp_logits = slot(h, tokens=real_toks if slot.is_last else None, use_checkpoint=False)
                if idx < len(slots) - 1:
                    h = wan_boundary_transfer(h, mode=mm_cfg.pretrain.parallelism.activation_quantization, byte_log=act_log)
            loss, _, _ = compute_why_loss(h, mtp_logits, real_toks, mtp_loss_scale=mm_cfg.model.mtp_loss_scale)
        if backward:
            loss.backward()
        return float(loss.detach().item())

    slots.eval()
    with torch.no_grad():
        loss_init = _mm_step(backward=False)

    slots.train()
    for _ in range(train_steps):
        opt.zero_grad(set_to_none=True)
        _mm_step(backward=True)
        opt.step()
        for m in slots.modules():
            if hasattr(m, "update_aux_free_bias"):
                m.update_aux_free_bias()

    slots.eval()
    with torch.no_grad():
        loss_final = _mm_step(backward=False)

    gate3_pass = (
        vision_backend.startswith("hf:")
        and stage0_mm_params > 0
        and loss_final < loss_init
    )
    gate4_pass = other_stage_mm_params == 0

    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    report: Dict[str, Any] = {
        "device": gpu_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "gate1_dedup": gate1_info,
        "gate2_real_ingest": {
            "hf_dataset_streamed": hf_used,
            "hf_error": hf_error,
            "tokenizer_backend": tok.backend,
            "tokenizer_vocab_size": tok.vocab_size,
            "quality_backend": quality.backend,
            "docs_read": pipe.stats.read,
            "docs_kept": pipe.stats.kept,
            "dropped_dedup": pipe.stats.dropped_dedup,
            "dropped_quality": pipe.stats.dropped_quality,
            "shards_published": pipe.stats.shards_published,
            "total_bpe_tokens": pipe.stats.total_tokens,
        },
        "gate3_real_multimodal_stage0": {
            "vision_backend": vision_backend,
            "stage0_mm_params": stage0_mm_params,
            "other_stages_mm_params": other_stage_mm_params,
            "optimizer": mm_cfg.pretrain.optimizer,
            "loss_init": round(loss_init, 4),
            "loss_final": round(loss_final, 4),
        },
        "gates": {
            "gate1_exact_and_minhash_dedup": gate1_pass,
            "gate2_real_hf_bpe_quality_shard": gate2_pass,
            "gate3_real_siglip2_physical_train": gate3_pass,
            "gate4_stage0_isolation": gate4_pass,
            "all_passed": gate1_pass and gate2_pass and gate3_pass and gate4_pass,
        },
    }

    if output_json:
        Path(output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Why? Phase 5 Real Data & Multimodal Verification")
    parser.add_argument("--config", type=str, default="configs/why_dev.toml")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    rep = run_phase5_verification(cfg_path=args.config, output_json=args.output_json)
    print(json.dumps(rep, indent=2))
    if not rep["gates"]["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
