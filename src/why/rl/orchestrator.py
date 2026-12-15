"""prime-rl 3-Tier Orchestrator: Spot-Check Anti-Cheating + SWE World Model Trajectory Exporter.

Handles untrusted global Rollout workers:
  1. Accepts RolloutPackets containing candidate code and locally claimed RLVR scores.
  2. Independently re-runs a random `spot_check_verify_ratio` subset (plus forced
     verification for new/untrusted workers) inside a trusted `LocalSandboxVerifier`.
  3. Immediately quarantines cheating workers that fabricate passing scores, discarding
     their entire rollout batch before it reaches the GRPO Trainer.
  4. Exports verified (state, action, next_state) SWE execution trajectories into
     Phase 2's `WhyShard v1` (`world_transition` modality) for World Model training.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from why.data.r2_window import ModalitySpan, ShardManifest, SlidingWindowManager, WhyRecord
from why.rl.sandbox_verifier import (
    LocalSandboxVerifier,
    OnlineRLHFRubric,
    SandboxExecutionResult,
    SWETask,
)


@dataclass
class RolloutPacket:
    worker_id: str
    task_id: str
    prompt_tokens: List[int]
    completion_tokens: List[int]
    candidate_code: str
    claimed_passed: bool
    claimed_reward: float
    claimed_stdout: str = ""
    claimed_stderr: str = ""


@dataclass
class VerifiedRollout:
    packet: RolloutPacket
    verified_reward: float
    spot_checked: bool
    exec_result: Optional[SandboxExecutionResult] = None


@dataclass
class OrchestratorStats:
    submitted: int = 0
    accepted: int = 0
    rejected_cheating: int = 0
    rejected_quarantined: int = 0
    spot_checks_run: int = 0
    cheaters_caught: int = 0
    world_trajectories_buffered: int = 0


class SpotCheckOrchestrator:
    """CPU Orchestrator tier bridging Rollout workers, Trainer, and SWE World Model."""

    def __init__(
        self,
        tasks: Dict[str, SWETask],
        verifier: LocalSandboxVerifier,
        rubric: OnlineRLHFRubric,
        spot_check_ratio: float = 0.10,
        seed: int = 2026,
    ):
        self.tasks = tasks
        self.verifier = verifier
        self.rubric = rubric
        self.spot_check_ratio = spot_check_ratio
        self._rng = random.Random(seed)

        self.quarantined_workers: Set[str] = set()
        self.worker_clean_checks: Dict[str, int] = {}
        self.stats = OrchestratorStats()
        self._world_records: List[WhyRecord] = []
        self._world_payloads: Dict[str, bytes] = {}

    def _encode_text_to_tokens(self, text: str, max_len: int = 256) -> List[int]:
        # Deterministic byte-level fallback tokenizer for trajectory packing
        return [min(32000, b + 10) for b in text.encode("utf-8")[:max_len]]

    def _record_world_transition(
        self,
        task: SWETask,
        packet: RolloutPacket,
        exec_res: SandboxExecutionResult,
    ) -> None:
        """Buffer a verified (state, action, next_state) SWE world-model trajectory."""
        state_toks = self._encode_text_to_tokens(task.starter_code, max_len=128)
        action_toks = self._encode_text_to_tokens(packet.candidate_code, max_len=192)
        next_toks = self._encode_text_to_tokens(
            f"exit={exec_res.exit_code}\n{exec_res.stdout}\n{exec_res.stderr}",
            max_len=128,
        )
        full_toks = state_toks + action_toks + next_toks
        payload_key = f"swe_tr_{len(self._world_records):05d}"
        meta_blob = json.dumps(
            {
                "task_id": task.task_id,
                "passed": exec_res.passed,
                "exit_code": exec_res.exit_code,
                "runtime_ms": exec_res.runtime_ms,
                "trace_hash": exec_res.trace_hash,
            }
        ).encode("utf-8")

        self._world_payloads[payload_key] = meta_blob
        self._world_records.append(
            WhyRecord(
                record_id=f"world_{task.task_id}_{len(self._world_records):05d}",
                source_tier="live_stream",
                tokens=full_toks,
                modality_spans=[
                    ModalitySpan(
                        modality="world_transition",
                        token_start=len(state_toks),
                        token_end=len(full_toks),
                        payload_key=payload_key,
                        meta={"passed": exec_res.passed, "exit_code": exec_res.exit_code},
                    )
                ],
                extra_payload_sizes={payload_key: len(meta_blob)},
            )
        )
        self.stats.world_trajectories_buffered += 1

    def ingest_batch(self, packets: List[RolloutPacket]) -> List[VerifiedRollout]:
        """Verify incoming rollouts, catch cheating workers via spot-checks, and buffer trajectories."""
        verified: List[VerifiedRollout] = []

        for pkt in packets:
            self.stats.submitted += 1
            if pkt.worker_id in self.quarantined_workers:
                self.stats.rejected_quarantined += 1
                continue

            task = self.tasks[pkt.task_id]
            # Always spot-check unverified workers at least once, plus probabilistic ratio
            must_check = (
                self.worker_clean_checks.get(pkt.worker_id, 0) < 1
                or self._rng.random() < self.spot_check_ratio
            )

            if must_check:
                self.stats.spot_checks_run += 1
                exec_res = self.verifier.evaluate(task, pkt.candidate_code)
                actual_reward = self.rubric.score(pkt.candidate_code, exec_res)

                # Cheating detection: fabricated pass flag or inflated reward (>0.15 gap)
                if (pkt.claimed_passed != exec_res.passed) or (abs(pkt.claimed_reward - actual_reward) > 0.15):
                    self.quarantined_workers.add(pkt.worker_id)
                    self.stats.rejected_cheating += 1
                    self.stats.cheaters_caught += 1
                    # Retroactively purge any unverified packets from this cheater in the same batch
                    verified = [v for v in verified if v.packet.worker_id != pkt.worker_id]
                    continue

                self.worker_clean_checks[pkt.worker_id] = self.worker_clean_checks.get(pkt.worker_id, 0) + 1
                self._record_world_transition(task, pkt, exec_res)
                verified.append(
                    VerifiedRollout(
                        packet=pkt,
                        verified_reward=actual_reward,
                        spot_checked=True,
                        exec_result=exec_res,
                    )
                )
                self.stats.accepted += 1
            else:
                verified.append(
                    VerifiedRollout(
                        packet=pkt,
                        verified_reward=pkt.claimed_reward,
                        spot_checked=False,
                        exec_result=None,
                    )
                )
                self.stats.accepted += 1

        return verified

    def flush_world_model_shard(
        self,
        window_mgr: SlidingWindowManager,
        shard_id: int,
    ) -> Optional[ShardManifest]:
        """Export buffered SWE world-model trajectories into Phase 2 WhyShard v1."""
        if not self._world_records:
            return None
        manifest = window_mgr.publish_shard(
            shard_id=shard_id,
            records=list(self._world_records),
            extra_payloads=dict(self._world_payloads),
        )
        self._world_records.clear()
        self._world_payloads.clear()
        return manifest


def generate_self_play_variant(base_task: SWETask, variant_idx: int) -> SWETask:
    """Self-Play problem generator hook to prevent high-throughput rollout exhaustion."""
    seed_hash = hashlib.sha256(f"{base_task.task_id}_{variant_idx}".encode()).hexdigest()[:6]
    return SWETask(
        task_id=f"{base_task.task_id}_sp_{seed_hash}",
        prompt=f"{base_task.prompt} (Self-Play Variant #{variant_idx}: handle edge cases cleanly.)",
        starter_code=base_task.starter_code,
        test_code=base_task.test_code,
        difficulty="hard",
    )
