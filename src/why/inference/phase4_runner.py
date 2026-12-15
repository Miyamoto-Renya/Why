"""Phase 4 4-Gate Verification & Colab GPU Inference / MTP / In-Place TTT Benchmark.

Validates:
  Gate 1: Elastic Heterogeneous Regional Pool (why_128b.toml 64 layers across KR/JP/TW/SG)
          + Failover Rebalance + Confidential 32B Offline Routing
  Gate 2: Colab GPU MTP Self-Speculative Decoding (100% lossless equivalence to baseline
          greedy decoding + real draft acceptance + WAN pipeline round-trip reduction)
  Gate 3: Colab GPU In-Place TTT (shared_p2p strictly blocked + dedicated_session Shared
          Expert adaptation lowers loss + non-target Slow Weights 0.0 diff + exact 0.0 reset)
  Gate 4: Unified `why` CLI end-to-end verification across both why_128b.toml and why_dev.toml
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from why.config import PROJECT_ROOT, WhyConfig, load_config
from why.inference.in_place_ttt import InPlaceTTTEngine
from why.inference.pool import ElasticInferencePool, InferenceNode
from why.inference.speculative import greedy_decode_baseline, mtp_speculative_decode
from why.model.slots import build_logical_slots
from why.pretrain.runner import _forward_pipeline, _make_optimizer


def _run_gate1_elastic_pool() -> tuple[bool, Dict[str, Any]]:
    cfg128 = load_config(PROJECT_ROOT / "configs" / "why_128b.toml")
    pool = ElasticInferencePool(cfg128)

    # Heterogeneous global nodes (varying VRAM, regions, RTT, auth)
    pool.register_node(InferenceNode("kr-32g", "KR", free_vram_gib=32.0, rtt_ms=12.0))
    pool.register_node(InferenceNode("jp-24g", "JP", free_vram_gib=24.0, rtt_ms=28.0))
    pool.register_node(InferenceNode("kr-24g", "KR", free_vram_gib=24.0, rtt_ms=15.0))
    pool.register_node(InferenceNode("tw-16g", "TW", free_vram_gib=16.0, rtt_ms=35.0))
    pool.register_node(InferenceNode("sg-48g", "SG", free_vram_gib=48.0, rtt_ms=55.0))
    pool.register_node(InferenceNode("us-80g", "US", free_vram_gib=80.0, rtt_ms=160.0))      # Excluded (region)
    pool.register_node(InferenceNode("kr-unauth", "KR", free_vram_gib=48.0, rtt_ms=5.0, auth_valid=False))  # Excluded (auth)

    allocs = pool.build_pool()
    all_layers = [lid for a in allocs for lid in a.layer_ids]
    regions_used = {a.region for a in allocs}

    # Failover test: evict kr-32g and verify pool rebalances cleanly using sg-48g!
    rebalanced = pool.evict_and_rebalance("kr-32g")
    rebal_layers = [lid for a in rebalanced for lid in a.layer_ids]
    rebal_nodes = [a.node_id for a in rebalanced]

    # Dual-mode routing test
    r_conf = pool.route_request(confidential=True, local_gpu_vram_gib=24.0)
    r_pub = pool.route_request(confidential=False, dedicated_session=False)
    r_ded = pool.route_request(confidential=False, dedicated_session=True)

    passed = (
        all_layers == list(range(64))
        and "US" not in regions_used
        and "kr-unauth" not in [a.node_id for a in allocs]
        and rebal_layers == list(range(64))
        and "kr-32g" not in rebal_nodes
        and r_conf.mode == "offline_32b"
        and r_conf.in_place_ttt_allowed is True
        and r_pub.mode == "p2p_128b_pool"
        and r_pub.in_place_ttt_allowed is False
        and r_ded.in_place_ttt_allowed is True
    )
    return passed, {
        "initial_pool": [{"node": a.node_id, "region": a.region, "vram": a.free_vram_gib, "n_layers": len(a.layer_ids)} for a in allocs],
        "after_failover_pool": [{"node": a.node_id, "region": a.region, "vram": a.free_vram_gib, "n_layers": len(a.layer_ids)} for a in rebalanced],
        "confidential_route": {"mode": r_conf.mode, "model_id": r_conf.model_id, "ttt_allowed": r_conf.in_place_ttt_allowed},
        "shared_p2p_ttt_allowed": r_pub.in_place_ttt_allowed,
        "dedicated_p2p_ttt_allowed": r_ded.in_place_ttt_allowed,
    }


def run_phase4_verification(
    cfg_path: str | Path,
    warmup_steps: int = 20,
    max_new_tokens: int = 16,
    ttt_steps: int = 10,
    output_json: str | Path | None = None,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = load_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Gate 1: Elastic Heterogeneous Regional Pool + Failover + Dual-Mode Routing
    gate1_pass, gate1_info = _run_gate1_elastic_pool()

    # Build Why-Dev Logical Slots & briefly warm up on a structured code motif so MTP learns next-next tokens
    torch.manual_seed(42)
    slots = build_logical_slots(cfg).to(device)
    opt = _make_optimizer(slots, lr=3e-3, opt_name=cfg.pretrain.optimizer)
    motif = [12, 24, 36, 48, 60, 72, 84, 96]
    train_seq = torch.tensor([(motif * 16)[:64]], dtype=torch.long, device=device)
    act_log: List[int] = []

    slots.train()
    for _ in range(warmup_steps):
        opt.zero_grad(set_to_none=True)
        loss, _, _ = _forward_pipeline(slots, train_seq, cfg, act_log, use_autocast=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(slots.parameters(), 1.0)
        opt.step()

    # -------------------------------------------------------------------------
    # Gate 2: Colab GPU MTP Self-Speculative Decoding (Lossless + Round-trip Reduction)
    # -------------------------------------------------------------------------
    prompt = torch.tensor([motif[:6]], dtype=torch.long, device=device)
    base_res = greedy_decode_baseline(slots, prompt, max_new_tokens=max_new_tokens, cfg=cfg)
    spec_res = mtp_speculative_decode(slots, prompt, max_new_tokens=max_new_tokens, cfg=cfg)

    lossless_exact = base_res.generated_tokens == spec_res.generated_tokens
    pass_reduction_pct = (
        (base_res.pipeline_forward_passes - spec_res.pipeline_forward_passes)
        / max(base_res.pipeline_forward_passes, 1)
        * 100.0
    )
    gate2_pass = (
        lossless_exact
        and spec_res.drafts_accepted > 0
        and spec_res.pipeline_forward_passes < base_res.pipeline_forward_passes
    )

    # -------------------------------------------------------------------------
    # Gate 3: Colab GPU In-Place TTT (Guard + Shared Expert Adaptation + 0.0 Reset)
    # -------------------------------------------------------------------------
    shared_p2p_blocked = False
    try:
        InPlaceTTTEngine(slots, cfg, session_mode="shared_p2p")
    except PermissionError:
        shared_p2p_blocked = True

    # Snapshot a non-target Slow Weight to verify 0.0 untouched diff
    non_target_name, non_target_param = next(
        (n, p) for n, p in slots.named_parameters() if "shared_experts" not in n
    )
    non_target_before = non_target_param.detach().clone()

    # Brand-new unseen private codebase snippet (disjoint token IDs [500..560])
    unseen_repo = [501, 507, 513, 519, 525, 531, 537, 543]
    unseen_ctx = torch.tensor([(unseen_repo * 8)[:64]], dtype=torch.long, device=device)

    ttt = InPlaceTTTEngine(slots, cfg, session_mode="dedicated_session")
    loss_before, loss_after = ttt.adapt(unseen_ctx, steps=ttt_steps, lr=5e-2)
    non_target_max_diff = float((non_target_param.detach() - non_target_before).abs().max().item())
    reset_max_diff = ttt.reset_to_slow_weights()

    gate3_pass = (
        shared_p2p_blocked
        and (loss_after < loss_before)
        and (non_target_max_diff == 0.0)
        and (reset_max_diff == 0.0)
    )

    # -------------------------------------------------------------------------
    # Gate 4: Unified `why` CLI End-to-End Verification
    # -------------------------------------------------------------------------
    cli_ok = True
    for cfile in ("configs/why_128b.toml", "configs/why_dev.toml"):
        p = subprocess.run(
            [sys.executable, "-m", "why.cli", "verify", "--config", str(PROJECT_ROOT / cfile)],
            capture_output=True,
            text=True,
        )
        if p.returncode != 0:
            cli_ok = False

    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    report: Dict[str, Any] = {
        "device": gpu_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "gate1_elastic_pool": gate1_info,
        "gate2_mtp_speculative": {
            "max_new_tokens": max_new_tokens,
            "lossless_exact_match": lossless_exact,
            "baseline_wan_passes": base_res.pipeline_forward_passes,
            "mtp_speculative_wan_passes": spec_res.pipeline_forward_passes,
            "wan_roundtrip_reduction_pct": round(pass_reduction_pct, 1),
            "drafts_proposed": spec_res.drafts_proposed,
            "drafts_accepted": spec_res.drafts_accepted,
            "acceptance_rate": round(spec_res.acceptance_rate, 3),
            "tokens_per_wan_pass": round(spec_res.tokens_per_pass, 2),
        },
        "gate3_in_place_ttt": {
            "shared_p2p_blocked": shared_p2p_blocked,
            "fast_weight_params": sum(p.numel() for p in ttt.fast_params.values()),
            "unseen_repo_loss_before": round(loss_before, 4),
            "unseen_repo_loss_after": round(loss_after, 4),
            "non_target_slow_weight_diff": non_target_max_diff,
            "reset_max_abs_diff": reset_max_diff,
        },
        "gate4_unified_cli": {"verify_both_configs_passed": cli_ok},
        "gates": {
            "gate1_elastic_regional_pool": gate1_pass,
            "gate2_mtp_speculative_decoding": gate2_pass,
            "gate3_in_place_ttt_adapt_and_reset": gate3_pass,
            "gate4_unified_cli": cli_ok,
            "all_passed": gate1_pass and gate2_pass and gate3_pass and cli_ok,
        },
    }

    if output_json:
        Path(output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Why? Phase 4 Inference 4-Gate Verification")
    parser.add_argument("--config", type=str, default="configs/why_dev.toml")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    report = run_phase4_verification(cfg_path=args.config, output_json=args.output_json)
    print(json.dumps(report, indent=2))
    if not report["gates"]["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
