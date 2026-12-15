"""Pluggable Data Source Registry & End-to-End Ingestion Pipeline -> WhyShard v1.

Zero hardcoded sources: any custom source implementing `DataSourceConnector` can
be registered via `@register_source("name")` and streamed through:
  Connector -> TwoStageDeduplicator -> QualityFilterWorker -> WhyTokenizer
            -> WhyShard v1 -> SlidingWindowManager (Local or Cloudflare R2)

Built-in configurable connectors:
  - `hf_stream`       : Any HuggingFace dataset via `datasets.load_dataset(..., streaming=True)`
  - `github_pr`       : Real-time GitHub public PR / commit diff stream
  - `web_rss`         : Live RSS/Atom/arXiv XML feed stream
  - `physical_series` : Multi-channel physical/sensor numerical time-series stream
"""

from __future__ import annotations

import json
import struct
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Type

from why.data.dedup import TwoStageDeduplicator
from why.data.quality_filter import QualityFilterWorker
from why.data.r2_window import ModalitySpan, ShardManifest, SlidingWindowManager, WhyRecord
from why.data.tokenizer import WhyTokenizer


@dataclass
class RawDocument:
    doc_id: str
    text: str
    source_tier: str = "foundation"          # "foundation" | "live_stream" | "contributor_dev"
    modality_spans: List[ModalitySpan] = field(default_factory=list)
    extra_payloads: Dict[str, bytes] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)


class DataSourceConnector(Protocol):
    def iter_documents(self, limit: Optional[int] = None) -> Iterator[RawDocument]: ...


# -----------------------------------------------------------------------------
# Dynamic Plugin Registry (Zero Hardcoded Sources)
# -----------------------------------------------------------------------------

SOURCE_REGISTRY: Dict[str, Type[Any]] = {}


def register_source(name: str) -> Callable[[Type[Any]], Type[Any]]:
    """Register any custom DataSourceConnector plugin by name."""
    def _decorator(cls: Type[Any]) -> Type[Any]:
        SOURCE_REGISTRY[name] = cls
        return cls
    return _decorator


def create_source(name: str, **kwargs: Any) -> DataSourceConnector:
    if name not in SOURCE_REGISTRY:
        raise KeyError(f"Unknown data source '{name}'. Registered: {sorted(SOURCE_REGISTRY.keys())}")
    return SOURCE_REGISTRY[name](**kwargs)


# -----------------------------------------------------------------------------
# Built-in Configurable Connectors (4 Modalities / Domains)
# -----------------------------------------------------------------------------


@register_source("hf_stream")
class HuggingFaceStreamSource:
    """Streams any HuggingFace dataset without full disk download (`streaming=True`)."""

    def __init__(
        self,
        dataset_name: str,
        subset: Optional[str] = None,
        split: str = "train",
        text_field: str = "text",
        source_tier: str = "foundation",
    ):
        self.dataset_name = dataset_name
        self.subset = subset
        self.split = split
        self.text_field = text_field
        self.source_tier = source_tier

    def iter_documents(self, limit: Optional[int] = None) -> Iterator[RawDocument]:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(self.dataset_name, self.subset, split=self.split, streaming=True)
        for idx, row in enumerate(ds):
            if limit is not None and idx >= limit:
                break
            text = str(row.get(self.text_field, "") or "")
            if not text.strip():
                continue
            yield RawDocument(
                doc_id=f"hf:{self.dataset_name}:{idx}",
                text=text,
                source_tier=self.source_tier,
                meta={"dataset": self.dataset_name, "subset": self.subset},
            )


@register_source("github_pr")
class GitHubPRSource:
    """Fetches live PR/commit metadata from any public GitHub repo via REST API (or injected records)."""

    def __init__(
        self,
        repo: str,
        token: Optional[str] = None,
        injected_items: Optional[List[Dict[str, Any]]] = None,
    ):
        self.repo = repo
        self.token = token
        self.injected_items = injected_items

    def iter_documents(self, limit: Optional[int] = None) -> Iterator[RawDocument]:
        if self.injected_items is not None:
            items = self.injected_items
        else:
            url = f"https://api.github.com/repos/{self.repo}/pulls?state=all&per_page={min(limit or 20, 50)}"
            headers = {"User-Agent": "Why-Data-Ingestor/0.1", "Accept": "application/vnd.github+json"}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                items = json.loads(resp.read().decode("utf-8"))

        for idx, pr in enumerate(items):
            if limit is not None and idx >= limit:
                break
            title = pr.get("title", "")
            body = pr.get("body") or ""
            diff = pr.get("diff", "")
            text = f"# PR {pr.get('number', idx)} ({self.repo}): {title}\n{body}\n{diff}".strip()
            yield RawDocument(
                doc_id=f"gh:{self.repo}:pr:{pr.get('number', idx)}",
                text=text,
                source_tier="contributor_dev",
            )


@register_source("web_rss")
class WebRSSSource:
    """Streams live articles/papers from any RSS or Atom XML feed (e.g., arXiv cs.LG/cs.SE)."""

    def __init__(self, feed_url: str, injected_xml: Optional[str] = None):
        self.feed_url = feed_url
        self.injected_xml = injected_xml

    def iter_documents(self, limit: Optional[int] = None) -> Iterator[RawDocument]:
        if self.injected_xml is not None:
            xml_text = self.injected_xml
        else:
            req = urllib.request.Request(self.feed_url, headers={"User-Agent": "Why-Data-Ingestor/0.1"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                xml_text = resp.read().decode("utf-8", errors="replace")

        root = ET.fromstring(xml_text)
        entries = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
        for idx, item in enumerate(entries):
            if limit is not None and idx >= limit:
                break
            title = (item.findtext("title") or item.findtext("{http://www.w3.org/2005/Atom}title") or "").strip()
            desc = (
                item.findtext("description")
                or item.findtext("{http://www.w3.org/2005/Atom}summary")
                or ""
            ).strip()
            yield RawDocument(
                doc_id=f"rss:{idx}:{title[:24]}",
                text=f"{title}\n\n{desc}".strip(),
                source_tier="live_stream",
            )


@register_source("physical_series")
class PhysicalSeriesSource:
    """Streams multi-channel continuous physical/sensor time-series as `phys_patch` WhyRecords."""

    def __init__(self, series_list: List[Dict[str, Any]]):
        self.series_list = series_list

    def iter_documents(self, limit: Optional[int] = None) -> Iterator[RawDocument]:
        for idx, item in enumerate(self.series_list):
            if limit is not None and idx >= limit:
                break
            values: List[float] = item["values"]          # flattened T * C floats
            channels = int(item.get("channels", 4))
            steps = len(values) // max(channels, 1)
            desc = item.get("description", f"Physical sensor trace {idx} ({channels}ch, {steps} steps)")
            payload_key = f"phys_{idx:05d}"
            raw_bytes = struct.pack(f"<{len(values)}f", *values)

            yield RawDocument(
                doc_id=f"phys:{idx:05d}",
                text=f"<|phys_start|> {desc} <|phys_end|>",
                source_tier="live_stream",
                modality_spans=[
                    ModalitySpan(
                        modality="phys_patch",
                        token_start=0,
                        token_end=8,
                        payload_key=payload_key,
                        meta={"channels": channels, "steps": steps},
                    )
                ],
                extra_payloads={payload_key: raw_bytes},
            )


# -----------------------------------------------------------------------------
# End-to-End Ingestion Orchestrator -> WhyShard v1 + SlidingWindowManager
# -----------------------------------------------------------------------------


@dataclass
class IngestStats:
    read: int = 0
    kept: int = 0
    dropped_dedup: int = 0
    dropped_quality: int = 0
    shards_published: int = 0
    total_tokens: int = 0


class WhyIngestPipeline:
    """Chains any DataSourceConnector -> Dedup -> Quality -> BPE -> WhyShard v1 -> R2/Local Window."""

    def __init__(
        self,
        dedup: TwoStageDeduplicator,
        quality: QualityFilterWorker,
        tokenizer: WhyTokenizer,
        window_mgr: SlidingWindowManager,
        records_per_shard: int = 16,
        max_seq_len: int = 2048,
    ):
        self.dedup = dedup
        self.quality = quality
        self.tokenizer = tokenizer
        self.window_mgr = window_mgr
        self.records_per_shard = records_per_shard
        self.max_seq_len = max_seq_len
        self.stats = IngestStats()
        self._next_shard_id = 0
        self._buf_records: List[WhyRecord] = []
        self._buf_payloads: Dict[str, bytes] = {}

    def flush(self) -> Optional[ShardManifest]:
        """Publish any buffered records as a WhyShard v1 shard."""
        if not self._buf_records:
            return None
        m = self.window_mgr.publish_shard(
            self._next_shard_id,
            self._buf_records,
            extra_payloads=self._buf_payloads or None,
        )
        self._next_shard_id += 1
        self.stats.shards_published += 1
        self._buf_records = []
        self._buf_payloads = {}
        return m

    def ingest(
        self,
        source: DataSourceConnector,
        limit: Optional[int] = None,
        bypass_quality_for_physical: bool = True,
        flush: bool = True,
    ) -> List[ShardManifest]:
        manifests: List[ShardManifest] = []

        for doc in source.iter_documents(limit=limit):
            self.stats.read += 1

            # 1. Exact + MinHash LSH Deduplication
            ok_dedup, _ = self.dedup.check_and_add(doc.doc_id, doc.text)
            if not ok_dedup:
                self.stats.dropped_dedup += 1
                continue

            # 2. Quality Filter (CPU heuristic + 4-6 GiB GPU neural scorer)
            is_phys = any(s.modality == "phys_patch" for s in doc.modality_spans)
            if not (bypass_quality_for_physical and is_phys):
                q_res = self.quality.evaluate(doc.text)
                if not q_res.passed:
                    self.stats.dropped_quality += 1
                    continue

            # 3. Real BPE Tokenization
            toks = self.tokenizer.encode(doc.text, max_length=self.max_seq_len)
            if not toks:
                continue

            rec = WhyRecord(
                record_id=doc.doc_id,
                source_tier=doc.source_tier,
                tokens=toks,
                modality_spans=doc.modality_spans,
                extra_payload_sizes={k: len(v) for k, v in doc.extra_payloads.items()},
            )
            self._buf_records.append(rec)
            self._buf_payloads.update(doc.extra_payloads)
            self.stats.kept += 1
            self.stats.total_tokens += len(toks)

            if len(self._buf_records) >= self.records_per_shard:
                m = self.flush()
                if m is not None:
                    manifests.append(m)

        if flush:
            m = self.flush()
            if m is not None:
                manifests.append(m)

        return manifests
