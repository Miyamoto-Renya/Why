"""Phase 2 Pure-Python Local Tests (WhyShard v1, Sliding Window, Contributor Filter)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from why.data.contributors import (  # noqa: E402
    ContributorAbuseFilter,
    DeveloperPRSubmission,
    GeneralSwipeSubmission,
)
from why.data.r2_window import (  # noqa: E402
    LocalShardStore,
    ModalitySpan,
    SlidingWindowManager,
    WhyRecord,
    pack_why_shard,
    unpack_why_shard,
)


def test_whyshard_roundtrip_and_sha256() -> None:
    recs = [
        WhyRecord(
            record_id="r0",
            source_tier="foundation",
            tokens=[1, 2, 3, 4, 5],
            modality_spans=[ModalitySpan("siglip2", 0, 2, "img0")],
        ),
        WhyRecord(
            record_id="r1",
            source_tier="live_stream",
            tokens=[10, 20, 30],
            modality_spans=[ModalitySpan("phys_patch", 0, 3, "p0")],
        ),
    ]
    blob, digest = pack_why_shard(recs, extra_payloads={"img0": b"jpeg_bytes", "p0": b"sensor_bytes"})
    out_recs, out_payloads = unpack_why_shard(blob, expected_sha256=digest)
    assert len(out_recs) == 2
    assert out_recs[0].tokens == [1, 2, 3, 4, 5]
    assert out_recs[1].modality_spans[0].modality == "phys_patch"
    assert out_payloads["p0"] == b"sensor_bytes"

    # Tamper detection
    bad = bytearray(blob)
    bad[-1] ^= 0x01
    try:
        unpack_why_shard(bytes(bad), expected_sha256=digest)
        raise AssertionError("Expected SHA-256 tamper rejection")
    except ValueError:
        pass


def test_sliding_window_bounded_eviction() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalShardStore(tmp)
        mgr = SlidingWindowManager(store, window_size=4)
        for sid in range(12):
            mgr.publish_shard(sid, [WhyRecord(f"r{sid}", "foundation", [sid, sid + 1])])
        assert mgr.max_concurrent_shards == 4
        assert mgr.evicted_count == 8
        assert mgr.active_shard_ids == [8, 9, 10, 11]
        recs, _ = mgr.fetch_shard(11)
        assert recs[0].tokens == [11, 12]


def test_contributor_abuse_filter() -> None:
    flt = ContributorAbuseFilter(daily_swipe_limit=2, min_human_response_ms=700)
    # Normal human accepted up to daily limit
    assert flt.evaluate_swipe(GeneralSwipeSubmission("u1", "i1", "ab_preference", "A", 2100, "fp1", "2026-12-14")).accepted
    assert flt.evaluate_swipe(GeneralSwipeSubmission("u1", "i2", "ab_preference", "B", 2400, "fp1", "2026-12-14")).accepted
    assert not flt.evaluate_swipe(GeneralSwipeSubmission("u1", "i3", "ab_preference", "A", 2200, "fp1", "2026-12-14")).accepted

    # Speed bot quarantined
    dec = flt.evaluate_swipe(GeneralSwipeSubmission("bot1", "i1", "ab_preference", "A", 120, "fp2", "2026-12-14"))
    assert not dec.accepted and dec.user_quarantined

    # Developer PR accepted
    dev_dec = flt.evaluate_dev_pr(
        DeveloperPRSubmission(
            "dev1", "why/core", "PR-1", "+ fix", "Validates memory bounds in slot packer.",
            {"readability": 5, "maintainability": 5, "security": 5, "design": 5}, True, 5000
        )
    )
    assert dev_dec.accepted


if __name__ == "__main__":
    test_whyshard_roundtrip_and_sha256()
    test_sliding_window_bounded_eviction()
    test_contributor_abuse_filter()
    print("ALL LOCAL PHASE 2 DATA TESTS PASSED!")
