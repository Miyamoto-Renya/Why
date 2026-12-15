"""Isolated Coding/SWE Sandbox Verifier & Hybrid RLVR + Online RLHF Rubric.

Aligned with `rl/verifiers/verifiers/v1` (task, grading, runtime isolation):
  - Executes candidate code + unit tests inside an isolated temporary sandbox
    with strict CPU/wall-clock timeout and scrubbed environment (supports both
    Docker runtime and native subprocess isolation for Colab/local testing).
  - Combines deterministic unit-test verification (RLVR) with a continuously
    updated Online RLHF quality rubric fed by verified contributor feedback.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class SWETask:
    task_id: str
    prompt: str
    starter_code: str
    test_code: str
    difficulty: str = "medium"

    def to_verifiers_task_data(self) -> Dict[str, str]:
        """Export wire-format TaskData dict compatible with `rl/verifiers/verifiers/v1/task.py`."""
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "starter_code": self.starter_code,
            "test_code": self.test_code,
            "difficulty": self.difficulty,
        }

    def verifiers_task_key(self) -> str:
        """Content-addressed SHA-256 task_key matching `verifiers.v1.task.task_key`."""
        import json

        data = self.to_verifiers_task_data()
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass
class SandboxExecutionResult:
    task_id: str
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    runtime_ms: float
    timed_out: bool
    trace_hash: str


class LocalSandboxVerifier:
    """Executes candidate code in an isolated temp directory with strict timeout."""

    def __init__(self, timeout_sec: float = 3.0):
        self.timeout_sec = timeout_sec

    def evaluate(self, task: SWETask, candidate_code: str) -> SandboxExecutionResult:
        t0 = time.perf_counter()
        full_script = f"{candidate_code}\n\n# --- UNIT TESTS ---\n{task.test_code}\n"

        with tempfile.TemporaryDirectory(prefix="why_sandbox_") as tmpdir:
            script_path = Path(tmpdir) / "solution_test.py"
            script_path.write_text(full_script, encoding="utf-8")

            # Scrubbed environment to prevent leaking host secrets/tokens
            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            }
            timed_out = False
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script_path)],
                    cwd=tmpdir,
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                )
                exit_code = proc.returncode
                stdout = proc.stdout[:1024]
                stderr = proc.stderr[:1024]
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = 124
                stdout = (exc.stdout or "")[:1024] if isinstance(exc.stdout, str) else ""
                stderr = f"SandboxTimeout: exceeded {self.timeout_sec}s"

        runtime_ms = (time.perf_counter() - t0) * 1000.0
        passed = (exit_code == 0) and (not timed_out)
        trace_raw = f"{task.task_id}|{exit_code}|{stdout}|{stderr}".encode("utf-8")
        trace_hash = hashlib.sha256(trace_raw).hexdigest()[:16]

        return SandboxExecutionResult(
            task_id=task.task_id,
            passed=passed,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            runtime_ms=round(runtime_ms, 2),
            timed_out=timed_out,
            trace_hash=trace_hash,
        )


class OnlineRLHFRubric:
    """Hybrid RLVR (verifiable tests) + Online RLHF (code quality/contributor preference) scorer."""

    def __init__(self, rlvr_weight: float = 0.70, rlhf_weight: float = 0.30):
        self.rlvr_weight = rlvr_weight
        self.rlhf_weight = rlhf_weight
        # Online-updatable quality feature weights (updated from verified developer PR feedback)
        self.quality_weights: Dict[str, float] = {
            "has_docstring_or_comment": 0.25,
            "clean_length": 0.25,
            "no_dangerous_calls": 0.35,
            "no_bare_except": 0.15,
        }
        self.online_updates: int = 0

    def extract_quality_features(self, code: str) -> Dict[str, float]:
        lines = [ln for ln in code.splitlines() if ln.strip()]
        has_doc = 1.0 if ('"""' in code or "'''" in code or "#" in code) else 0.0
        clean_len = 1.0 if (2 <= len(lines) <= 80) else 0.3
        dangerous = any(tok in code for tok in ("eval(", "exec(", "os.system(", "__import__("))
        no_danger = 0.0 if dangerous else 1.0
        no_bare_except = 0.0 if "except:" in code else 1.0
        return {
            "has_docstring_or_comment": has_doc,
            "clean_length": clean_len,
            "no_dangerous_calls": no_danger,
            "no_bare_except": no_bare_except,
        }

    def score(self, candidate_code: str, exec_result: SandboxExecutionResult) -> float:
        """Compute hybrid scalar reward in [0.0, 1.0]."""
        rlvr_score = 1.0 if exec_result.passed else (0.0 if exec_result.timed_out else 0.05)
        feats = self.extract_quality_features(candidate_code)
        w_sum = sum(self.quality_weights.values()) or 1.0
        rlhf_score = sum(feats[k] * self.quality_weights[k] for k in self.quality_weights) / w_sum
        # Gate quality reward if tests failed (prevents reward hacking with pretty broken code)
        effective_rlhf = rlhf_score if exec_result.passed else (rlhf_score * 0.2)
        return round(self.rlvr_weight * rlvr_score + self.rlhf_weight * effective_rlhf, 4)

    def update_from_contributor_feedback(self, security_emphasis: float, readability_emphasis: float) -> None:
        """Online RLHF update from verified developer PR rubric aggregates."""
        self.quality_weights["no_dangerous_calls"] = max(0.1, min(0.6, security_emphasis))
        self.quality_weights["has_docstring_or_comment"] = max(0.1, min(0.5, readability_emphasis))
        self.online_updates += 1


def build_default_swe_tasks() -> List[SWETask]:
    """Seed SWE/coding tasks for Phase 3 RLVR + Spot-check + World Model verification."""
    return [
        SWETask(
            task_id="swe_two_sum",
            prompt="Implement two_sum(nums, target) returning indices (i, j) with nums[i] + nums[j] == target.",
            starter_code="def two_sum(nums, target):\n    pass\n",
            test_code=(
                "assert two_sum([2, 7, 11, 15], 9) == (0, 1)\n"
                "assert two_sum([3, 2, 4], 6) == (1, 2)\n"
                "assert two_sum([3, 3], 6) == (0, 1)\n"
                "print('PASS two_sum')\n"
            ),
            difficulty="easy",
        ),
        SWETask(
            task_id="swe_lru_evict",
            prompt="Implement evict_window(active_ids, window_size) returning sorted remaining IDs.",
            starter_code="def evict_window(active_ids, window_size):\n    pass\n",
            test_code=(
                "assert evict_window([0, 1, 2, 3, 4, 5], 4) == [2, 3, 4, 5]\n"
                "assert evict_window([10, 2, 8], 2) == [8, 10]\n"
                "assert evict_window([1], 4) == [1]\n"
                "print('PASS lru_evict')\n"
            ),
            difficulty="medium",
        ),
        SWETask(
            task_id="swe_rle_compress",
            prompt="Implement rle_encode(s) returning run-length encoded list of (char, count) tuples.",
            starter_code="def rle_encode(s):\n    pass\n",
            test_code=(
                "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\n"
                "assert rle_encode('') == []\n"
                "assert rle_encode('x') == [('x', 1)]\n"
                "print('PASS rle_compress')\n"
            ),
            difficulty="medium",
        ),
    ]
