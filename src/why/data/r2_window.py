"""WhyShard v1 Binary Format & Cloudflare R2 / Local Sliding Window Store.

Supports all Why? modalities (text/code, SigLIP 2 vision spans, physical/raw
sensor patches, and SWE world-transition trajectories) in a single SHA-256
verified binary shard format.

Dual-backend design:
  - LocalShardStore: Zero-credential local/Colab disk backend for Phase 2 testing
  - R2ShardStore: Production Cloudflare R2 (S3-compatible via boto3) backend
    activated with 4 env vars (R2_ENDPOINT_URL, R2_ACCESS_KEY_ID,
    R2_SECRET_ACCESS_KEY, R2_BUCKET) with zero code changes.
"""

from __future__ import annotations

import array
import hashlib
import json
import os
import struct
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

SHARD_MAGIC = b"WHY1"
VALID_TIERS = {"foundation", "live_stream", "contributor_general", "contributor_dev"}


@dataclass
class ModalitySpan:
    modality: str          # "siglip2" | "phys_patch" | "world_transition"
    token_start: int
    token_end: int
    payload_key: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WhyRecord:
    record_id: str
    source_tier: str
    tokens: List[int]
    modality_spans: List[ModalitySpan] = field(default_factory=list)
    extra_payload_sizes: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_tier not in VALID_TIERS:
            raise ValueError(f"Invalid source_tier '{self.source_tier}'. Expected one of {VALID_TIERS}")


@dataclass
class ShardManifest:
    shard_id: int
    key: str
    sha256: str
    nbytes: int
    num_records: int
    total_tokens: int
    tier_counts: Dict[str, int]


def pack_why_shard(records: List[WhyRecord], extra_payloads: Optional[Dict[str, bytes]] = None) -> Tuple[bytes, str]:
    """Serialize WhyRecords into a compressed WhyShard v1 binary blob + SHA-256 hex digest."""
    meta_records = []
    flat_tokens: List[int] = []

    for rec in records:
        offset = len(flat_tokens)
        flat_tokens.extend(int(t) for t in rec.tokens)
        meta_records.append(
            {
                "record_id": rec.record_id,
                "source_tier": rec.source_tier,
                "tok_offset": offset,
                "tok_len": len(rec.tokens),
                "modality_spans": [asdict(s) for s in rec.modality_spans],
                "extra_payload_sizes": rec.extra_payload_sizes,
            }
        )

    payload_blob = b""
    payload_index: Dict[str, Tuple[int, int]] = {}
    if extra_payloads:
        chunks = []
        cursor = 0
        for k, v in extra_payloads.items():
            payload_index[k] = (cursor, len(v))
            chunks.append(v)
            cursor += len(v)
        payload_blob = b"".join(chunks)

    header = {
        "version": 1,
        "num_records": len(records),
        "total_tokens": len(flat_tokens),
        "records": meta_records,
        "payload_index": payload_index,
    }
    header_bytes = zlib.compress(json.dumps(header, separators=(",", ":")).encode("utf-8"), level=1)
    if flat_tokens:
        if _HAS_NUMPY:
            raw_tok_buf = np.asarray(flat_tokens, dtype="<u4").tobytes()
        else:
            arr = array.array("I", flat_tokens)
            raw_tok_buf = arr.tobytes()
        tok_bytes = zlib.compress(raw_tok_buf, level=1)
    else:
        tok_bytes = b""
    extra_bytes = zlib.compress(payload_blob, level=1) if payload_blob else b""

    body = (
        SHARD_MAGIC
        + struct.pack("<III", len(header_bytes), len(tok_bytes), len(extra_bytes))
        + header_bytes
        + tok_bytes
        + extra_bytes
    )
    digest = hashlib.sha256(body).hexdigest()
    return body, digest


def unpack_why_shard(
    blob: bytes,
    expected_sha256: Optional[str] = None,
) -> Tuple[List[WhyRecord], Dict[str, bytes]]:
    """Verify SHA-256 and deserialize a WhyShard v1 binary blob."""
    if expected_sha256 is not None:
        actual = hashlib.sha256(blob).hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                f"WhyShard SHA-256 integrity failure: expected {expected_sha256[:12]}..., got {actual[:12]}..."
            )

    if len(blob) < 16 or blob[:4] != SHARD_MAGIC:
        raise ValueError("Invalid WhyShard v1 magic header.")

    h_len, t_len, e_len = struct.unpack("<III", blob[4:16])
    pos = 16
    header = json.loads(zlib.decompress(blob[pos : pos + h_len]).decode("utf-8"))
    pos += h_len

    tok_raw = zlib.decompress(blob[pos : pos + t_len]) if t_len > 0 else b""
    pos += t_len
    total_toks = header["total_tokens"]
    if total_toks > 0:
        if _HAS_NUMPY:
            flat_tokens = np.frombuffer(tok_raw, dtype="<u4").tolist()
        else:
            arr = array.array("I")
            arr.frombytes(tok_raw)
            flat_tokens = arr.tolist()
    else:
        flat_tokens = []

    extra_raw = zlib.decompress(blob[pos : pos + e_len]) if e_len > 0 else b""
    extra_payloads: Dict[str, bytes] = {}
    for k, (off, length) in header.get("payload_index", {}).items():
        extra_payloads[k] = extra_raw[off : off + length]

    records: List[WhyRecord] = []
    for m in header["records"]:
        off = m["tok_offset"]
        length = m["tok_len"]
        spans = [ModalitySpan(**s) for s in m.get("modality_spans", [])]
        records.append(
            WhyRecord(
                record_id=m["record_id"],
                source_tier=m["source_tier"],
                tokens=flat_tokens[off : off + length],
                modality_spans=spans,
                extra_payload_sizes=m.get("extra_payload_sizes", {}),
            )
        )
    return records, extra_payloads


# -----------------------------------------------------------------------------
# Dual-Backend ShardStore (Local Disk & Cloudflare R2 S3 API)
# -----------------------------------------------------------------------------


class ShardStore(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def get(self, key: str) -> bytes: ...
    def delete(self, key: str) -> None: ...
    def list_keys(self, prefix: str = "") -> List[str]: ...


class LocalShardStore:
    """Zero-credential local/Colab disk backend mirroring R2 object semantics."""

    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def put(self, key: str, data: bytes) -> None:
        self._path(key).write_bytes(data)

    def get(self, key: str) -> bytes:
        p = self._path(key)
        if not p.exists():
            raise KeyError(f"Shard not found in LocalShardStore: {key}")
        return p.read_bytes()

    def delete(self, key: str) -> None:
        p = self._path(key)
        if p.exists():
            p.unlink()

    def list_keys(self, prefix: str = "") -> List[str]:
        keys = []
        for p in self.root.rglob("*"):
            if p.is_file():
                rel = str(p.relative_to(self.root)).replace("\\", "/")
                if rel.startswith(prefix):
                    keys.append(rel)
        return sorted(keys)


class R2ShardStore:
    """Production Cloudflare R2 S3-compatible backend (requires boto3 + 4 env vars)."""

    def __init__(
        self,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        bucket: str,
    ):
        import boto3  # type: ignore

        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name="auto",
        )

    @classmethod
    def from_env(cls) -> "R2ShardStore":
        missing = [
            k
            for k in ("R2_ENDPOINT_URL", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
            if not os.environ.get(k)
        ]
        if missing:
            raise EnvironmentError(f"Missing Cloudflare R2 environment variables: {missing}")
        return cls(
            endpoint_url=os.environ["R2_ENDPOINT_URL"],
            access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            bucket=os.environ["R2_BUCKET"],
        )

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def get(self, key: str) -> bytes:
        resp = self.client.get_object(Bucket=self.bucket, Key=key)
        return resp["Body"].read()

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def list_keys(self, prefix: str = "") -> List[str]:
        keys: List[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return sorted(keys)


# -----------------------------------------------------------------------------
# Sliding Window Manager (Strictly Bounded R2 Storage Footprint)
# -----------------------------------------------------------------------------


class SlidingWindowManager:
    """Manages active WhyShard v1 objects in [head, head + window_size), auto-evicting old shards."""

    def __init__(self, store: ShardStore, window_size: int, prefix: str = "shards"):
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.store = store
        self.window_size = window_size
        self.prefix = prefix.strip("/")
        self.manifests: Dict[int, ShardManifest] = {}
        self.evicted_count: int = 0
        self.max_concurrent_shards: int = 0

    def _shard_key(self, shard_id: int) -> str:
        return f"{self.prefix}/shard_{shard_id:08d}.why1"

    def publish_shard(
        self,
        shard_id: int,
        records: List[WhyRecord],
        extra_payloads: Optional[Dict[str, bytes]] = None,
    ) -> ShardManifest:
        """Pack, upload to store, and evict any shard outside the sliding window."""
        blob, digest = pack_why_shard(records, extra_payloads=extra_payloads)
        key = self._shard_key(shard_id)
        self.store.put(key, blob)

        tier_counts: Dict[str, int] = {}
        total_tokens = 0
        for r in records:
            tier_counts[r.source_tier] = tier_counts.get(r.source_tier, 0) + 1
            total_tokens += len(r.tokens)

        manifest = ShardManifest(
            shard_id=shard_id,
            key=key,
            sha256=digest,
            nbytes=len(blob),
            num_records=len(records),
            total_tokens=total_tokens,
            tier_counts=tier_counts,
        )
        self.manifests[shard_id] = manifest

        # Evict oldest shards whenever active window exceeds window_size
        while len(self.manifests) > self.window_size:
            oldest_id = min(self.manifests.keys())
            old_m = self.manifests.pop(oldest_id)
            self.store.delete(old_m.key)
            self.evicted_count += 1

        active_now = len(self.store.list_keys(prefix=f"{self.prefix}/"))
        self.max_concurrent_shards = max(self.max_concurrent_shards, active_now)
        return manifest

    def fetch_shard(self, shard_id: int) -> Tuple[List[WhyRecord], Dict[str, bytes]]:
        """Download and SHA-256 verify an active shard."""
        if shard_id not in self.manifests:
            raise KeyError(f"Shard {shard_id} is not in the active sliding window.")
        manifest = self.manifests[shard_id]
        blob = self.store.get(manifest.key)
        return unpack_why_shard(blob, expected_sha256=manifest.sha256)

    @property
    def active_shard_ids(self) -> List[int]:
        return sorted(self.manifests.keys())
