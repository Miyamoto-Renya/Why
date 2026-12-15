"""Contributor Data Schemas (General Swipe + Developer PR) & Real-Time Macro/Abuse Filter.

Implements Phase 0 Security Contract for permissionless human data collection:
  - General Contributors: Mobile swipe (A/B preference, image/chart check),
    capped at 200 items/day, 2-3s/item target.
  - Developer Contributors: Real-world bug fixes, refactoring, PR reviews
    (readability, maintainability, security, architecture) + RLVR test pass flag.
  - Real-time Macro Filter: Speed bot rejection, low-variance timing detection,
    Honeypot golden-item accuracy gate, single-choice spam detection, and
    multi-account device fingerprint spoofing detection.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple


@dataclass
class GeneralSwipeSubmission:
    user_id: str
    item_id: str
    task_type: str              # "ab_preference" | "image_chart_verify"
    choice: str                 # "A" | "B" | "reject" | "pass"
    response_ms: int
    device_fingerprint: str
    day_key: str                # e.g. "2026-12-14"
    honeypot_expected: Optional[str] = None


@dataclass
class DeveloperPRSubmission:
    user_id: str
    repo_id: str
    pr_id: str
    diff_text: str
    review_comment: str
    scores: Dict[str, int]      # {"readability": 1..5, "maintainability": 1..5, "security": 1..5, "design": 1..5}
    unit_tests_passed: bool
    response_ms: int


@dataclass
class FilterDecision:
    accepted: bool
    reason: str
    user_quarantined: bool = False


@dataclass
class _UserTelemetry:
    daily_counts: Dict[str, int] = field(default_factory=dict)
    recent_choices: Deque[str] = field(default_factory=lambda: deque(maxlen=12))
    recent_ms: Deque[int] = field(default_factory=lambda: deque(maxlen=12))
    honeypot_total: int = 0
    honeypot_correct: int = 0
    quarantined: bool = False


class ContributorAbuseFilter:
    """Real-time macro & Sybil filter for untrusted global contributor streams."""

    def __init__(
        self,
        daily_swipe_limit: int = 200,
        min_human_response_ms: int = 700,
        min_honeypot_accuracy: float = 0.75,
        honeypot_warmup: int = 4,
        max_accounts_per_fingerprint: int = 2,
    ):
        self.daily_swipe_limit = daily_swipe_limit
        self.min_human_response_ms = min_human_response_ms
        self.min_honeypot_accuracy = min_honeypot_accuracy
        self.honeypot_warmup = honeypot_warmup
        self.max_accounts_per_fingerprint = max_accounts_per_fingerprint

        self._users: Dict[str, _UserTelemetry] = {}
        self._fp_to_users: Dict[str, Set[str]] = {}
        self.stats: Dict[str, int] = {"accepted": 0, "rejected": 0}

    def _get_user(self, user_id: str) -> _UserTelemetry:
        if user_id not in self._users:
            self._users[user_id] = _UserTelemetry()
        return self._users[user_id]

    def evaluate_swipe(self, sub: GeneralSwipeSubmission) -> FilterDecision:
        u = self._get_user(sub.user_id)
        if u.quarantined:
            self.stats["rejected"] += 1
            return FilterDecision(False, "user_quarantined", user_quarantined=True)

        # 1. Sybil / Multi-account fingerprint check
        fp_users = self._fp_to_users.setdefault(sub.device_fingerprint, set())
        fp_users.add(sub.user_id)
        if len(fp_users) > self.max_accounts_per_fingerprint:
            u.quarantined = True
            self.stats["rejected"] += 1
            return FilterDecision(False, "sybil_fingerprint_limit", user_quarantined=True)

        # 2. Daily fatigue / bot cap (200/day)
        day_cnt = u.daily_counts.get(sub.day_key, 0)
        if day_cnt >= self.daily_swipe_limit:
            self.stats["rejected"] += 1
            return FilterDecision(False, "daily_limit_exceeded", user_quarantined=False)

        # 3. Inhuman macro speed check
        if sub.response_ms < self.min_human_response_ms:
            u.quarantined = True
            self.stats["rejected"] += 1
            return FilterDecision(False, "macro_speed_too_fast", user_quarantined=True)

        # 4. Honeypot golden-question verification
        if sub.honeypot_expected is not None:
            u.honeypot_total += 1
            if sub.choice == sub.honeypot_expected:
                u.honeypot_correct += 1
            if u.honeypot_total >= self.honeypot_warmup:
                acc = u.honeypot_correct / u.honeypot_total
                if acc < self.min_honeypot_accuracy:
                    u.quarantined = True
                    self.stats["rejected"] += 1
                    return FilterDecision(False, "honeypot_accuracy_failed", user_quarantined=True)

        # 5. Robotic constant-interval / single-side spam detection
        u.recent_choices.append(sub.choice)
        u.recent_ms.append(sub.response_ms)
        if len(u.recent_choices) == 12 and len(set(u.recent_choices)) == 1:
            u.quarantined = True
            self.stats["rejected"] += 1
            return FilterDecision(False, "single_choice_spam_bot", user_quarantined=True)
        if len(u.recent_ms) >= 8:
            mean_ms = sum(u.recent_ms) / len(u.recent_ms)
            var_ms = sum((t - mean_ms) ** 2 for t in u.recent_ms) / len(u.recent_ms)
            if var_ms < 25.0:  # < 5ms std dev across 8+ swipes is a timer script
                u.quarantined = True
                self.stats["rejected"] += 1
                return FilterDecision(False, "robotic_timing_variance", user_quarantined=True)

        u.daily_counts[sub.day_key] = day_cnt + 1
        self.stats["accepted"] += 1
        return FilterDecision(True, "ok", user_quarantined=False)

    def evaluate_dev_pr(self, sub: DeveloperPRSubmission) -> FilterDecision:
        """Validate developer PR/review submissions (RLVR + RLHF quality)."""
        if not sub.diff_text.strip() or len(sub.review_comment.strip()) < 15:
            self.stats["rejected"] += 1
            return FilterDecision(False, "empty_or_trivial_pr_submission")
        required_axes = {"readability", "maintainability", "security", "design"}
        if not required_axes.issubset(sub.scores.keys()):
            self.stats["rejected"] += 1
            return FilterDecision(False, "missing_rubric_axes")
        if any(not (1 <= int(sub.scores[k]) <= 5) for k in required_axes):
            self.stats["rejected"] += 1
            return FilterDecision(False, "invalid_rubric_score_range")
        if sub.response_ms < 2000:
            self.stats["rejected"] += 1
            return FilterDecision(False, "dev_review_too_fast")

        self.stats["accepted"] += 1
        return FilterDecision(True, "ok")

    @property
    def quarantined_users(self) -> List[str]:
        return sorted(uid for uid, u in self._users.items() if u.quarantined)
