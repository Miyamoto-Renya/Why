"""Phase 5 Pure-Python Local Tests (Exact+MinHash Dedup, Tokenizer, Quality Filter, Pluggable Ingestor)."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from why.data.dedup import TwoStageDeduplicator  # noqa: E402
from why.data.ingestor import (  # noqa: E402
    GitHubPRSource,
    PhysicalSeriesSource,
    RawDocument,
    WebRSSSource,
    WhyIngestPipeline,
    create_source,
    register_source,
)
from why.data.quality_filter import QualityFilterWorker  # noqa: E402
from why.data.r2_window import LocalShardStore, SlidingWindowManager  # noqa: E402
from why.data.tokenizer import MULTIMODAL_SPECIAL_TOKENS, WhyTokenizer  # noqa: E402


def test_two_stage_dedup_exact_and_near() -> None:
    dedup = TwoStageDeduplicator(jaccard_threshold=0.70, ngram=4)
    doc_a = (
        "def shard_pack(records, compression_level):\n"
        "    header = build_json_header(records)\n"
        "    tokens = flatten_uint32_tokens(records)\n"
        "    return compress_blob(header, tokens, compression_level)\n"
    )
    doc_near = (
        "def shard_pack(records, compression_level):\n"
        "    header = build_json_header(records)\n"
        "    tokens = flatten_uint32_tokens(records)\n"
        "    return compress_blob(header, tokens, compression_level) # edited\n"
    )
    doc_unique = (
        "StreamBlockNCA-Zero reduces optimizer state memory by 500x using factored second moments "
        "and 64x64 tiled spatial diffusion-reaction with exact Philox stochastic rounding."
    )
    assert dedup.check_and_add("a", doc_a)[0] is True
    assert dedup.check_and_add("a2", doc_a)[0] is False
    assert dedup.check_and_add("a_near", doc_near)[0] is False
    assert dedup.check_and_add("u", doc_unique)[0] is True
    assert dedup.stats.dropped_exact == 1
    assert dedup.stats.dropped_near == 1


def test_quality_filter_and_tokenizer() -> None:
    qf = QualityFilterWorker(min_chars=50)
    assert qf.evaluate("too short").passed is False
    assert qf.evaluate("spam\n" * 10).passed is False
    good = "Multi-head Latent Attention compresses key-value states into a low-rank latent vector for long-context SWE."
    assert qf.evaluate(good).passed is True

    tok = WhyTokenizer(model_name="nonexistent-local-offline", max_vocab_size=32768, allow_fallback=True)
    ids = tok.encode(good)
    assert len(ids) > 10
    assert set(MULTIMODAL_SPECIAL_TOKENS) == set(tok.special_token_ids.keys())


def test_pluggable_connectors_and_ingest_pipeline() -> None:
    @register_source("unit_test_custom")
    class _UnitSource:
        def iter_documents(self, limit=None):
            yield RawDocument(
                "u1",
                "Distributed asynchronous quorum synchronization prevents straggler stalls across global P2P workers.",
                "foundation",
            )

    xml_sample = (
        "<rss><channel><item><title>Decoupled SparseLoCo Paper</title>"
        "<description>Low-bandwidth 2-bit top-k error feedback achieves 55x compression for WAN pretraining.</description>"
        "</item></channel></rss>"
    )
    pr_sample = [
        {
            "number": 42,
            "title": "Fix activation checkpointing MoE bias update",
            "body": "Move aux-loss-free bias update after backward pass so recomputation matches forward routing.",
            "diff": "+ self.update_aux_free_bias()",
        }
    ]
    phys_sample = [
        {"channels": 4, "values": [math.cos(0.1 * i) for i in range(64)], "description": "4-ch physical trace"}
    ]

    with tempfile.TemporaryDirectory() as tmp:
        wmgr = SlidingWindowManager(LocalShardStore(tmp), window_size=4)
        pipe = WhyIngestPipeline(
            TwoStageDeduplicator(),
            QualityFilterWorker(min_chars=40),
            WhyTokenizer("nonexistent-offline", max_vocab_size=32768, allow_fallback=True),
            wmgr,
            records_per_shard=4,
        )
        pipe.ingest(create_source("unit_test_custom"), flush=False)
        pipe.ingest(WebRSSSource("https://example.invalid/rss", injected_xml=xml_sample), flush=False)
        pipe.ingest(GitHubPRSource("why/core", injected_items=pr_sample), flush=False)
        pipe.ingest(PhysicalSeriesSource(phys_sample), flush=True)

        assert pipe.stats.kept == 4
        assert pipe.stats.shards_published == 1
        recs, payloads = wmgr.fetch_shard(0)
        assert len(recs) == 4
        assert len(payloads) == 1
        assert any(s.modality == "phys_patch" for r in recs for s in r.modality_spans)


if __name__ == "__main__":
    test_two_stage_dedup_exact_and_near()
    test_quality_filter_and_tokenizer()
    test_pluggable_connectors_and_ingest_pipeline()
    print("ALL LOCAL PHASE 5 INGEST, DEDUP, & PLUGGABLE CONNECTOR TESTS PASSED!")
