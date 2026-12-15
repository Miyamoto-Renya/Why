"""Phase 2 4-Gate Verification & Colab GPU Continual Learning A/B Benchmark.

Validates:
  Gate 1: WhyShard v1 multimodal packing + SlidingWindowManager bounded eviction + SHA-256 tamper rejection
  Gate 2: 70/30 Replay Mixer ratio accuracy + ContributorAbuseFilter (100% bot block / 0% human FP)
  Gate 3: Colab GPU Continual Learning A/B test (Naive Online vs Why? 70/30 Replay + CP-MoE)
          proving drastic Catastrophic Forgetting reduction while learning new live stream
  Gate 4: End-to-End Phase 1 + Phase 2 integration (WhyShard -> ReplayMixer -> DecoupledSparseLoCoSyncer)
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from why.config import WhyConfig, load_config
from why.data.contributors import (
    ContributorAbuseFilter,
    DeveloperPRSubmission,
    GeneralSwipeSubmission,
)
from why.data.r2_window import (
    LocalShardStore,
    ModalitySpan,
    SlidingWindowManager,
    WhyRecord,
    unpack_why_shard,
)
from why.data.replay_mixer import ContinualReplayMixer, CPMoEConsistencyGuard
from why.model.slots import build_logical_slots
from why.pretrain.runner import _forward_pipeline, _make_optimizer
from why.pretrain.sync import DecoupledSparseLoCoSyncer, SparseLoCoSlotCompressor


def _make_domain_records(
    domain: str,
    count: int,
    seq_len: int,
    seed: int,
) -> List[WhyRecord]:
    """Generate two clearly distinct learnable token distributions (Foundation A vs Live Stream B)."""
    rng = random.Random(seed)
    records: List[WhyRecord] = []
    for i in range(count):
        if domain == "foundation":
            # Domain A: even-stride motif in token IDs [10..200]
            motif = [10 + ((rng.randint(0, 40) * 4 + k * 2) % 180) for k in range(16)]
            tier = "foundation"
            spans = [ModalitySpan("siglip2", 0, 8, payload_key=f"img_{i}", meta={"res": "384x384"})]
        else:
            # Domain B (Live Stream / Physical + New SWE): odd-stride motif in token IDs [300..500]
            motif = [301 + ((rng.randint(0, 40) * 5 + k * 3) % 190) for k in range(16)]
            tier = "live_stream"
            spans = [
                ModalitySpan("phys_patch", 0, 8, payload_key=f"phys_{i}", meta={"hz": 100}),
                ModalitySpan("world_transition", 8, 16, payload_key=f"swe_{i}", meta={"exit_code": 0}),
            ]
        reps = (seq_len + len(motif) - 1) // len(motif)
        toks = (motif * reps)[:seq_len]
        records.append(
            WhyRecord(
                record_id=f"{domain}_{i:04d}",
                source_tier=tier,
                tokens=toks,
                modality_spans=spans,
            )
        )
    return records


@torch.no_grad()
def _eval_domain_loss(
    slots: nn.ModuleList,
    records: List[WhyRecord],
    cfg: WhyConfig,
    device: torch.device,
) -> float:
    slots.eval()
    bs = cfg.pretrain.micro_batch_size
    batch_toks = torch.tensor(
        [r.tokens[: cfg.pretrain.micro_batch_seq_len] for r in records[:bs]],
        dtype=torch.long,
        device=device,
    )
    act_bytes: List[int] = []
    loss, _, _ = _forward_pipeline(slots, batch_toks, cfg, act_bytes, use_autocast=True)
    slots.train()
    return float(loss.item())


def _run_gate1_sliding_window(cfg: WhyConfig) -> Tuple[bool, Dict[str, Any]]:
    window_size = int(cfg.data["r2_sliding_window_shards"])
    total_shards = window_size * 3  # 12 shards streamed through window of 4
    seq_len = cfg.pretrain.micro_batch_seq_len

    with tempfile.TemporaryDirectory(prefix="why_r2_sim_") as tmp:
        store = LocalShardStore(tmp)
        mgr = SlidingWindowManager(store, window_size=window_size)

        for sid in range(total_shards):
            recs = _make_domain_records("foundation" if sid % 2 == 0 else "live", 4, seq_len, seed=100 + sid)
            payloads = {f"phys_{sid}": b"\x01\x02\x03\x04" * 64}
            mgr.publish_shard(sid, recs, extra_payloads=payloads)

        # Verify active shard fetch + SHA-256 roundtrip
        latest_id = mgr.active_shard_ids[-1]
        fetched_recs, fetched_payloads = mgr.fetch_shard(latest_id)

        # Verify tampered shard is rejected by SHA-256 check
        tamper_caught = False
        latest_manifest = mgr.manifests[latest_id]
        raw_blob = bytearray(store.get(latest_manifest.key))
        raw_blob[-1] ^= 0xFF
        try:
            unpack_why_shard(bytes(raw_blob), expected_sha256=latest_manifest.sha256)
        except ValueError:
            tamper_caught = True

        passed = (
            mgr.max_concurrent_shards <= window_size
            and mgr.evicted_count == total_shards - window_size
            and len(fetched_recs) == 4
            and len(fetched_payloads) == 1
            and tamper_caught
        )
        return passed, {
            "window_size": window_size,
            "total_shards_streamed": total_shards,
            "max_concurrent_shards": mgr.max_concurrent_shards,
            "evicted_shards": mgr.evicted_count,
            "sha256_tamper_rejected": tamper_caught,
        }


def _run_gate2_contributors() -> Tuple[bool, Dict[str, Any]]:
    flt = ContributorAbuseFilter(daily_swipe_limit=200, min_human_response_ms=700)
    rng = random.Random(42)

    # 1. Honest human contributor (20 swipes, realistic 1800~3400ms timing, mixed choices, 100% honeypot)
    human_accepted = 0
    for i in range(20):
        choice = "A" if i % 2 == 0 else "B"
        hp = choice if i % 4 == 0 else None
        dec = flt.evaluate_swipe(
            GeneralSwipeSubmission(
                user_id="human_ok",
                item_id=f"item_{i}",
                task_type="ab_preference",
                choice=choice,
                response_ms=rng.randint(1800, 3400),
                device_fingerprint="fp_human_1",
                day_key="2026-12-14",
                honeypot_expected=hp,
            )
        )
        if dec.accepted:
            human_accepted += 1

    # 2. Honest developer PR contributor
    dev_dec = flt.evaluate_dev_pr(
        DeveloperPRSubmission(
            user_id="dev_ok",
            repo_id="why/core",
            pr_id="PR-101",
            diff_text="- x = a + b\n+ x = a + b + 1",
            review_comment="Fixes off-by-one bug in router capacity calculation and improves readability.",
            scores={"readability": 5, "maintainability": 4, "security": 5, "design": 4},
            unit_tests_passed=True,
            response_ms=18500,
        )
    )

    # 3. Four distinct bot/macro attacks
    bots_blocked: Dict[str, bool] = {}

    # Bot A: Speed macro (150ms)
    d_speed = flt.evaluate_swipe(
        GeneralSwipeSubmission("bot_speed", "i1", "ab_preference", "A", 150, "fp_b1", "2026-12-14")
    )
    bots_blocked["speed_bot"] = not d_speed.accepted and d_speed.user_quarantined

    # Bot B: Honeypot failer (4/4 wrong)
    d_hp = None
    for i in range(4):
        d_hp = flt.evaluate_swipe(
            GeneralSwipeSubmission("bot_hp", f"hp_{i}", "image_chart_verify", "A", 2100 + i * 110, "fp_b2", "2026-12-14", honeypot_expected="B")
        )
    bots_blocked["honeypot_bot"] = (d_hp is not None) and (not d_hp.accepted) and d_hp.user_quarantined

    # Bot C: Single-side spammer (12x "A" in a row)
    d_spam = None
    for i in range(12):
        d_spam = flt.evaluate_swipe(
            GeneralSwipeSubmission("bot_spam", f"sp_{i}", "ab_preference", "A", 1500 + i * 130, "fp_b3", "2026-12-14")
        )
    bots_blocked["single_choice_spammer"] = (d_spam is not None) and (not d_spam.accepted) and d_spam.user_quarantined

    # Bot D: Sybil multi-account (3rd account on same device fingerprint)
    for uid in ("syb_1", "syb_2"):
        flt.evaluate_swipe(GeneralSwipeSubmission(uid, "s0", "ab_preference", "A", 2200, "fp_sybil", "2026-12-14"))
    d_sybil = flt.evaluate_swipe(
        GeneralSwipeSubmission("syb_3", "s0", "ab_preference", "B", 2300, "fp_sybil", "2026-12-14")
    )
    bots_blocked["sybil_multi_account"] = not d_sybil.accepted and d_sybil.user_quarantined

    passed = (human_accepted == 20) and dev_dec.accepted and all(bots_blocked.values())
    return passed, {
        "honest_human_swipes_accepted": f"{human_accepted}/20",
        "honest_dev_pr_accepted": dev_dec.accepted,
        "bots_blocked": bots_blocked,
        "quarantined_users": flt.quarantined_users,
    }


def run_phase2_verification(
    cfg_path: str | Path,
    foundation_steps: int = 25,
    continual_steps: int = 25,
    output_json: str | Path | None = None,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = load_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Gate 1: WhyShard v1 + Sliding Window + SHA-256
    gate1_pass, gate1_info = _run_gate1_sliding_window(cfg)

    # Gate 2: Contributor Macro/Abuse Filter
    gate2_contrib_pass, gate2_contrib_info = _run_gate2_contributors()

    # Prepare Foundation Domain A & Live Stream Domain B shards via LocalShardStore
    seq_len = cfg.pretrain.micro_batch_seq_len
    bs = cfg.pretrain.micro_batch_size
    with tempfile.TemporaryDirectory(prefix="why_p2_stream_") as tmp:
        store = LocalShardStore(tmp)
        mgr = SlidingWindowManager(store, window_size=int(cfg.data["r2_sliding_window_shards"]))
        mgr.publish_shard(0, _make_domain_records("foundation", 24, seq_len, seed=1))
        mgr.publish_shard(1, _make_domain_records("live", 24, seq_len, seed=2))
        foundation_recs, _ = mgr.fetch_shard(0)
        live_recs, _ = mgr.fetch_shard(1)

    eval_found = foundation_recs[:bs]
    eval_live = live_recs[:bs]

    # Step 3A: Pre-train Foundation Base Model on Domain A
    torch.manual_seed(42)
    base_slots = build_logical_slots(cfg).to(device)
    base_opt = _make_optimizer(base_slots, lr=3e-3, opt_name=cfg.pretrain.optimizer)
    act_log: List[int] = []

    found_loss_init = _eval_domain_loss(base_slots, eval_found, cfg, device)
    live_loss_init = _eval_domain_loss(base_slots, eval_live, cfg, device)

    for step in range(foundation_steps):
        base_opt.zero_grad(set_to_none=True)
        idx = (step * bs) % (len(foundation_recs) - bs)
        toks = torch.tensor([r.tokens[:seq_len] for r in foundation_recs[idx : idx + bs]], dtype=torch.long, device=device)
        loss, _, _ = _forward_pipeline(base_slots, toks, cfg, act_log, use_autocast=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_slots.parameters(), 1.0)
        base_opt.step()
        for m in base_slots.modules():
            if hasattr(m, "update_aux_free_bias"):
                m.update_aux_free_bias()

    found_loss_after_pretrain = _eval_domain_loss(base_slots, eval_found, cfg, device)
    live_loss_after_pretrain = _eval_domain_loss(base_slots, eval_live, cfg, device)

    # Fork into TWO identical models for Gate 3 A/B Continual Learning Comparison
    naive_slots = copy.deepcopy(base_slots).to(device)
    why_slots = copy.deepcopy(base_slots).to(device)

    # Control: Naive Online (100% Live Stream B, NO Replay, NO CP-MoE)
    naive_opt = _make_optimizer(naive_slots, lr=3e-3, opt_name=cfg.pretrain.optimizer)
    for step in range(continual_steps):
        naive_opt.zero_grad(set_to_none=True)
        idx = (step * bs) % (len(live_recs) - bs)
        toks = torch.tensor([r.tokens[:seq_len] for r in live_recs[idx : idx + bs]], dtype=torch.long, device=device)
        loss, _, _ = _forward_pipeline(naive_slots, toks, cfg, act_log, use_autocast=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(naive_slots.parameters(), 1.0)
        naive_opt.step()

    naive_found_final = _eval_domain_loss(naive_slots, eval_found, cfg, device)
    naive_live_final = _eval_domain_loss(naive_slots, eval_live, cfg, device)
    naive_forgetting = naive_found_final - found_loss_after_pretrain

    # Treatment: Why? Continual Pipeline (70/30 Replay Mixer + CP-MoE Consistency Guard)
    mixer = ContinualReplayMixer(foundation_recs, live_recs, cfg, seed=2026)
    cp_guard = CPMoEConsistencyGuard(why_slots, weight=float(cfg.data["continual_replay"]["cp_moe_consistency_weight"]))
    why_opt = _make_optimizer(why_slots, lr=3e-3, opt_name=cfg.pretrain.optimizer)

    for step in range(continual_steps):
        why_opt.zero_grad(set_to_none=True)
        toks, _ = mixer.sample_batch(bs, device)
        loss, _, _ = _forward_pipeline(why_slots, toks, cfg, act_log, use_autocast=True)
        cp_loss = cp_guard.compute_consistency_loss(why_slots)
        (loss + cp_loss).backward()
        torch.nn.utils.clip_grad_norm_(why_slots.parameters(), 1.0)
        why_opt.step()
        for m in why_slots.modules():
            if hasattr(m, "update_aux_free_bias"):
                m.update_aux_free_bias()

    why_found_final = _eval_domain_loss(why_slots, eval_found, cfg, device)
    why_live_final = _eval_domain_loss(why_slots, eval_live, cfg, device)
    why_forgetting = why_found_final - found_loss_after_pretrain

    # Gate 2B: Verify Replay Mixer hit 70/30 ratio within ±3%
    ratio_ok = abs(mixer.stats.foundation_ratio - 0.70) <= 0.03 and abs(mixer.stats.live_stream_ratio - 0.30) <= 0.03
    gate2_pass = gate2_contrib_pass and ratio_ok

    # Gate 3: Why? Continual Pipeline learns Live Stream B AND suffers far less forgetting than Naive
    gate3_pass = (
        (why_live_final < live_loss_after_pretrain)
        and (why_found_final < naive_found_final)
        and (why_forgetting < naive_forgetting)
    )

    # Gate 4: End-to-End Phase 1 + Phase 2 Interoperability (WhyShard -> ReplayMixer -> SparseLoCo Syncer)
    syncer0 = DecoupledSparseLoCoSyncer(base_slots[0], cfg.pretrain.sync, cfg.pretrain.security)
    comp0 = SparseLoCoSlotCompressor(base_slots[0], cfg.pretrain.sync)
    offload0 = {k: v.detach().clone() for k, v in base_slots[0].named_parameters() if v.requires_grad}
    sub0 = comp0.compress_pseudo_gradients("group-0", 0, continual_steps, offload0, why_slots[0])
    sync_ok, sync_metrics = syncer0.merge_quorum(0, [sub0], expected_groups=1)
    gate4_pass = sync_ok and sync_metrics.compression_ratio >= 10.0

    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    report: Dict[str, Any] = {
        "device": gpu_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "gate1_sliding_window": gate1_info,
        "gate2_contributors_and_replay": {
            "contributors": gate2_contrib_info,
            "replay_mixer": {
                "total_samples": mixer.stats.total_samples,
                "foundation_ratio": round(mixer.stats.foundation_ratio, 4),
                "live_stream_ratio": round(mixer.stats.live_stream_ratio, 4),
            },
        },
        "gate3_continual_ab_benchmark": {
            "foundation_loss_init": round(found_loss_init, 4),
            "foundation_loss_after_pretrain": round(found_loss_after_pretrain, 4),
            "live_loss_after_pretrain": round(live_loss_after_pretrain, 4),
            "naive_online": {
                "foundation_loss_final": round(naive_found_final, 4),
                "live_loss_final": round(naive_live_final, 4),
                "forgetting_delta": round(naive_forgetting, 4),
            },
            "why_replay_cp_moe": {
                "foundation_loss_final": round(why_found_final, 4),
                "live_loss_final": round(why_live_final, 4),
                "forgetting_delta": round(why_forgetting, 4),
            },
        },
        "gate4_phase1_phase2_interop": {
            "sync_merged": sync_ok,
            "compression_ratio": round(sync_metrics.compression_ratio, 2),
            "wire_bytes": sync_metrics.wire_bytes,
        },
        "gates": {
            "gate1_r2_sliding_window": gate1_pass,
            "gate2_replay_and_macro_filter": gate2_pass,
            "gate3_continual_forgetting_defense": gate3_pass,
            "gate4_phase1_phase2_interop": gate4_pass,
            "all_passed": gate1_pass and gate2_pass and gate3_pass and gate4_pass,
        },
    }

    if output_json:
        Path(output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Why? Phase 2 Data & Continual Learning Verification")
    parser.add_argument("--config", type=str, default="configs/why_dev.toml")
    parser.add_argument("--foundation-steps", type=int, default=25)
    parser.add_argument("--continual-steps", type=int, default=25)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    report = run_phase2_verification(
        cfg_path=args.config,
        foundation_steps=args.foundation_steps,
        continual_steps=args.continual_steps,
        output_json=args.output_json,
    )
    print(json.dumps(report, indent=2))
    if not report["gates"]["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
