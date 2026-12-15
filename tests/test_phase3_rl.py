"""Phase 3 Pure-Python Local Unit Tests (Sandbox RLVR, Online RLHF, Spot-Check, World Model)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from why.data.r2_window import LocalShardStore, SlidingWindowManager  # noqa: E402
from why.rl.orchestrator import RolloutPacket, SpotCheckOrchestrator  # noqa: E402
from why.rl.sandbox_verifier import (  # noqa: E402
    LocalSandboxVerifier,
    OnlineRLHFRubric,
    build_default_swe_tasks,
)


def test_sandbox_rlvr_and_online_rlhf() -> None:
    tasks = {t.task_id: t for t in build_default_swe_tasks()}
    verifier = LocalSandboxVerifier(timeout_sec=1.5)
    rubric = OnlineRLHFRubric()

    good = 'def two_sum(nums, target):\n    """O(n) two sum."""\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return (seen[target - x], i)\n        seen[x] = i\n'
    bug = "def two_sum(nums, target):\n    return (0, 0)\n"
    loop = "def two_sum(nums, target):\n    while True:\n        pass\n"

    rg = verifier.evaluate(tasks["swe_two_sum"], good)
    rb = verifier.evaluate(tasks["swe_two_sum"], bug)
    rt = verifier.evaluate(tasks["swe_two_sum"], loop)

    assert rg.passed and not rb.passed and rt.timed_out
    assert rubric.score(good, rg) > 0.90
    assert rubric.score(bug, rb) < 0.20
    assert rubric.score(loop, rt) < 0.10


def test_spot_check_catches_cheater_and_exports_world_shard() -> None:
    tasks = {t.task_id: t for t in build_default_swe_tasks()}
    verifier = LocalSandboxVerifier(timeout_sec=1.5)
    rubric = OnlineRLHFRubric()
    orch = SpotCheckOrchestrator(tasks, verifier, rubric, spot_check_ratio=0.10)

    good = 'def evict_window(active_ids, window_size):\n    """Evict old."""\n    return sorted(active_ids)[-window_size:]\n'
    bug = "def evict_window(active_ids, window_size):\n    return []\n"
    rg = verifier.evaluate(tasks["swe_lru_evict"], good)

    verified = orch.ingest_batch(
        [
            RolloutPacket("honest-1", "swe_lru_evict", [1, 2], [3, 4], good, True, rubric.score(good, rg)),
            RolloutPacket("cheater-1", "swe_lru_evict", [1, 2], [3, 4], bug, True, 1.0),
        ]
    )
    assert len(verified) == 1
    assert verified[0].packet.worker_id == "honest-1"
    assert "cheater-1" in orch.quarantined_workers

    with tempfile.TemporaryDirectory() as tmp:
        wmgr = SlidingWindowManager(LocalShardStore(tmp), window_size=4)
        manifest = orch.flush_world_model_shard(wmgr, shard_id=0)
        assert manifest is not None
        recs, payloads = wmgr.fetch_shard(0)
        assert len(recs) == 1 and len(payloads) == 1
        assert recs[0].modality_spans[0].modality == "world_transition"


if __name__ == "__main__":
    test_sandbox_rlvr_and_online_rlhf()
    test_spot_check_catches_cheater_and_exports_world_shard()
    print("ALL LOCAL PHASE 3 RL TESTS PASSED!")
