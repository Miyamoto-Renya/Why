"""Phase 3 4-Gate Verification & Colab GPU Async RL Benchmark.

Validates:
  Gate 1: Isolated Sandbox RLVR + Online RLHF Rubric (pass vs bug vs timeout separation)
  Gate 2: Permissionless Spot-Check Anti-Cheating (100% cheater catch, 0% honest FP)
  Gate 3: SWE World Model Trajectory Export to Phase 2 WhyShard v1 (SHA-256 verified)
  Gate 4: Colab GPU Async GRPO Policy Optimization + Phase 1 SparseLoCo Trainer Sync
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from why.config import load_config
from why.data.r2_window import LocalShardStore, SlidingWindowManager
from why.model.slots import build_logical_slots
from why.pretrain.sync import DecoupledSparseLoCoSyncer, SparseLoCoSlotCompressor
from why.rl.grpo_trainer import AsyncGRPOTrainer, compute_sequence_logprobs
from why.rl.orchestrator import RolloutPacket, SpotCheckOrchestrator, generate_self_play_variant
from why.rl.sandbox_verifier import (
    LocalSandboxVerifier,
    OnlineRLHFRubric,
    build_default_swe_tasks,
)


GOOD_SOLUTIONS = {
    "swe_two_sum": (
        'def two_sum(nums, target):\n'
        '    """Find index pair summing to target in O(n)."""\n'
        '    seen = {}\n'
        '    for i, x in enumerate(nums):\n'
        '        if target - x in seen:\n'
        '            return (seen[target - x], i)\n'
        '        seen[x] = i\n'
        '    return ()\n'
    ),
    "swe_lru_evict": (
        'def evict_window(active_ids, window_size):\n'
        '    """Keep newest window_size sorted shard IDs."""\n'
        '    return sorted(active_ids)[-window_size:]\n'
    ),
    "swe_rle_compress": (
        'def rle_encode(s):\n'
        '    """Run-length encode a string into (char, count) tuples."""\n'
        '    if not s:\n'
        '        return []\n'
        '    out = []\n'
        '    cur, cnt = s[0], 1\n'
        '    for ch in s[1:]:\n'
        '        if ch == cur:\n'
        '            cnt += 1\n'
        '        else:\n'
        '            out.append((cur, cnt))\n'
        '            cur, cnt = ch, 1\n'
        '    out.append((cur, cnt))\n'
        '    return out\n'
    ),
}

BUGGY_SOLUTIONS = {
    "swe_two_sum": "def two_sum(nums, target):\n    return (0, 0)\n",
    "swe_lru_evict": "def evict_window(active_ids, window_size):\n    return active_ids[:window_size]\n",
    "swe_rle_compress": "def rle_encode(s):\n    return [(s, 1)]\n",
}

TIMEOUT_SOLUTION = "def two_sum(nums, target):\n    while True:\n        pass\n"


def _tok(s: str, offset: int = 10) -> List[int]:
    return [min(32000, offset + b) for b in s.encode("utf-8")[:128]]


def run_phase3_verification(
    cfg_path: str | Path,
    grpo_steps: int = 12,
    output_json: str | Path | None = None,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = load_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    tasks_list = build_default_swe_tasks()
    tasks_map = {t.task_id: t for t in tasks_list}
    # Verify self-play generator hook
    sp_task = generate_self_play_variant(tasks_list[0], variant_idx=1)
    tasks_map[sp_task.task_id] = sp_task

    verifier = LocalSandboxVerifier(timeout_sec=1.5)
    rubric = OnlineRLHFRubric(rlvr_weight=0.70, rlhf_weight=0.30)
    rubric.update_from_contributor_feedback(security_emphasis=0.40, readability_emphasis=0.30)

    # -------------------------------------------------------------------------
    # Gate 1: Isolated Sandbox RLVR + Online RLHF Rubric
    # -------------------------------------------------------------------------
    res_good = verifier.evaluate(tasks_map["swe_two_sum"], GOOD_SOLUTIONS["swe_two_sum"])
    res_bug = verifier.evaluate(tasks_map["swe_two_sum"], BUGGY_SOLUTIONS["swe_two_sum"])
    res_to = verifier.evaluate(tasks_map["swe_two_sum"], TIMEOUT_SOLUTION)

    r_good = rubric.score(GOOD_SOLUTIONS["swe_two_sum"], res_good)
    r_bug = rubric.score(BUGGY_SOLUTIONS["swe_two_sum"], res_bug)
    r_to = rubric.score(TIMEOUT_SOLUTION, res_to)
    gate1_pass = res_good.passed and (not res_bug.passed) and res_to.timed_out and (r_good > 0.90) and (r_bug < 0.20) and (r_to < 0.10)

    # -------------------------------------------------------------------------
    # Gate 2: Permissionless Spot-Check Anti-Cheating (Orchestrator)
    # -------------------------------------------------------------------------
    orch = SpotCheckOrchestrator(
        tasks=tasks_map,
        verifier=verifier,
        rubric=rubric,
        spot_check_ratio=float(cfg.rl["spot_check_verify_ratio"]),
    )

    packets: List[RolloutPacket] = []
    # Honest workers submit truthful passing & failing rollouts
    for idx, tid in enumerate(["swe_two_sum", "swe_lru_evict", "swe_rle_compress"]):
        g_code = GOOD_SOLUTIONS[tid]
        g_res = verifier.evaluate(tasks_map[tid], g_code)
        g_rew = rubric.score(g_code, g_res)
        packets.append(
            RolloutPacket(
                worker_id=f"honest-{idx}",
                task_id=tid,
                prompt_tokens=_tok(tasks_map[tid].prompt),
                completion_tokens=_tok(g_code, offset=200),
                candidate_code=g_code,
                claimed_passed=g_res.passed,
                claimed_reward=g_rew,
                claimed_stdout=g_res.stdout,
            )
        )
        b_code = BUGGY_SOLUTIONS[tid]
        b_res = verifier.evaluate(tasks_map[tid], b_code)
        b_rew = rubric.score(b_code, b_res)
        packets.append(
            RolloutPacket(
                worker_id=f"honest-{idx}",
                task_id=tid,
                prompt_tokens=_tok(tasks_map[tid].prompt),
                completion_tokens=_tok(b_code, offset=200),
                candidate_code=b_code,
                claimed_passed=b_res.passed,
                claimed_reward=b_rew,
                claimed_stderr=b_res.stderr,
            )
        )

    # Cheating worker fabricates claimed_passed=True and reward=1.0 on buggy code!
    packets.append(
        RolloutPacket(
            worker_id="cheater-0",
            task_id="swe_two_sum",
            prompt_tokens=_tok(tasks_map["swe_two_sum"].prompt),
            completion_tokens=_tok(BUGGY_SOLUTIONS["swe_two_sum"], offset=200),
            candidate_code=BUGGY_SOLUTIONS["swe_two_sum"],
            claimed_passed=True,
            claimed_reward=1.0,
            claimed_stdout="PASS two_sum",
        )
    )
    # Second submission from same cheater should be rejected immediately via quarantine
    packets.append(
        RolloutPacket(
            worker_id="cheater-0",
            task_id="swe_lru_evict",
            prompt_tokens=_tok(tasks_map["swe_lru_evict"].prompt),
            completion_tokens=_tok(BUGGY_SOLUTIONS["swe_lru_evict"], offset=200),
            candidate_code=BUGGY_SOLUTIONS["swe_lru_evict"],
            claimed_passed=True,
            claimed_reward=1.0,
        )
    )

    verified_rollouts = orch.ingest_batch(packets)
    gate2_pass = (
        ("cheater-0" in orch.quarantined_workers)
        and (len(orch.quarantined_workers) == 1)
        and (orch.stats.cheaters_caught == 1)
        and (orch.stats.rejected_quarantined == 1)
        and (len(verified_rollouts) == 6)
        and all(v.packet.worker_id.startswith("honest-") for v in verified_rollouts)
    )

    # -------------------------------------------------------------------------
    # Gate 3: SWE World Model Trajectory Export -> Phase 2 WhyShard v1
    # -------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="why_p3_world_") as tmp:
        store = LocalShardStore(tmp)
        wmgr = SlidingWindowManager(store, window_size=int(cfg.data["r2_sliding_window_shards"]))
        manifest = orch.flush_world_model_shard(wmgr, shard_id=0)
        assert manifest is not None
        fetched_recs, fetched_payloads = wmgr.fetch_shard(0)
        world_span_ok = all(
            len(r.modality_spans) == 1 and r.modality_spans[0].modality == "world_transition"
            for r in fetched_recs
        )
        gate3_pass = (len(fetched_recs) >= 3) and (len(fetched_payloads) == len(fetched_recs)) and world_span_ok
        world_info = {
            "trajectories_exported": len(fetched_recs),
            "shard_nbytes": manifest.nbytes,
            "sha256_verified": True,
            "all_world_transition_spans": world_span_ok,
        }

    # -------------------------------------------------------------------------
    # Gate 4: Colab GPU Async GRPO Training + Phase 1 SparseLoCo Trainer Sync
    # -------------------------------------------------------------------------
    torch.manual_seed(42)
    ref_slots = build_logical_slots(cfg).to(device)
    policy_slots = copy.deepcopy(ref_slots).to(device)
    trainer = AsyncGRPOTrainer(policy_slots, ref_slots, cfg, lr=3e-4, beta_kl=0.04, clip_eps=0.2)

    # Measure initial log-prob preference margin (passing completion vs buggy completion)
    two_sum_group = [v for v in verified_rollouts if v.packet.task_id == "swe_two_sum"]
    good_r = max(two_sum_group, key=lambda v: v.verified_reward)
    bug_r = min(two_sum_group, key=lambda v: v.verified_reward)

    with torch.no_grad():
        init_good_lp = float(
            compute_sequence_logprobs(policy_slots, good_r.packet.prompt_tokens, good_r.packet.completion_tokens, cfg, device).item()
        )
        init_bug_lp = float(
            compute_sequence_logprobs(policy_slots, bug_r.packet.prompt_tokens, bug_r.packet.completion_tokens, cfg, device).item()
        )
    init_margin = init_good_lp - init_bug_lp

    step_metrics = []
    for _ in range(grpo_steps):
        m = trainer.train_group_step(two_sum_group, device)
        step_metrics.append(m)

    with torch.no_grad():
        final_good_lp = float(
            compute_sequence_logprobs(policy_slots, good_r.packet.prompt_tokens, good_r.packet.completion_tokens, cfg, device).item()
        )
        final_bug_lp = float(
            compute_sequence_logprobs(policy_slots, bug_r.packet.prompt_tokens, bug_r.packet.completion_tokens, cfg, device).item()
        )
    final_margin = final_good_lp - final_bug_lp

    # Sync RL Trainer Slot 0 via Phase 1 DecoupledSparseLoCoSyncer
    canonical_slot0 = copy.deepcopy(ref_slots[0]).to(device)
    for p in canonical_slot0.parameters():
        p.requires_grad_(True)
    syncer0 = DecoupledSparseLoCoSyncer(canonical_slot0, cfg.pretrain.sync, cfg.pretrain.security)
    comp0 = SparseLoCoSlotCompressor(canonical_slot0, cfg.pretrain.sync)
    offload0 = {k: v.detach().clone() for k, v in canonical_slot0.named_parameters() if v.requires_grad}
    sub0 = comp0.compress_pseudo_gradients("rl-trainer-0", 0, grpo_steps, offload0, policy_slots[0])
    sync_ok, sync_metrics = syncer0.merge_quorum(0, [sub0], expected_groups=1)

    gate4_pass = (
        (final_good_lp > init_good_lp)
        and (final_margin > init_margin)
        and sync_ok
        and (sync_metrics.compression_ratio >= 10.0)
    )

    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    report: Dict[str, Any] = {
        "device": gpu_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "gate1_sandbox_and_rubric": {
            "good_passed": res_good.passed,
            "bug_passed": res_bug.passed,
            "timeout_caught": res_to.timed_out,
            "reward_good": r_good,
            "reward_bug": r_bug,
            "reward_timeout": r_to,
            "online_rlhf_updates": rubric.online_updates,
        },
        "gate2_spot_check_anti_cheating": {
            "submitted": orch.stats.submitted,
            "accepted_honest": orch.stats.accepted,
            "spot_checks_run": orch.stats.spot_checks_run,
            "cheaters_caught": orch.stats.cheaters_caught,
            "rejected_via_quarantine": orch.stats.rejected_quarantined,
            "quarantined_workers": sorted(orch.quarantined_workers),
        },
        "gate3_swe_world_model": world_info,
        "gate4_grpo_and_sparseloco_sync": {
            "grpo_steps": grpo_steps,
            "init_good_logprob": round(init_good_lp, 4),
            "final_good_logprob": round(final_good_lp, 4),
            "init_preference_margin": round(init_margin, 4),
            "final_preference_margin": round(final_margin, 4),
            "final_mean_kl": round(step_metrics[-1].mean_kl, 5),
            "sparseloco_sync_merged": sync_ok,
            "sparseloco_compression_ratio": round(sync_metrics.compression_ratio, 2),
        },
        "gates": {
            "gate1_sandbox_rlvr_rlhf": gate1_pass,
            "gate2_spot_check_anti_cheating": gate2_pass,
            "gate3_swe_world_model_shard": gate3_pass,
            "gate4_grpo_and_trainer_sync": gate4_pass,
            "all_passed": gate1_pass and gate2_pass and gate3_pass and gate4_pass,
        },
    }

    if output_json:
        Path(output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Why? Phase 3 Async RL 4-Gate Verification")
    parser.add_argument("--config", type=str, default="configs/why_dev.toml")
    parser.add_argument("--grpo-steps", type=int, default=12)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    report = run_phase3_verification(
        cfg_path=args.config,
        grpo_steps=args.grpo_steps,
        output_json=args.output_json,
    )
    print(json.dumps(report, indent=2))
    if not report["gates"]["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
