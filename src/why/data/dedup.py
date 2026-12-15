"""2-Stage Distributed Deduplication Engine: Exact Hash (Bloom Filter) + MinHash LSH.

Designed to run on lightweight CPU contributor PCs (Map) and shard builders (Reduce):
  - Stage 1 (Exact Dedup): 64-bit SHA-256 prefix + bit-array BloomFilter for O(1)
    exact document/paragraph deduplication.
  - Stage 2 (Near-Dedup): 5-gram shingling + 128-permutation MinHash + 16x8 LSH
    banding to catch copy-pasted boilerplate and renamed-variable code clones.
  - Supports 2-tier (Foundation + Rolling Live) deduplication for continual streaming.
"""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+")
_MERSENNE_PRIME = (1 << 61) - 1


class BloomFilter:
    """Compact pure-Python bit-array Bloom Filter (zero external deps)."""

    def __init__(self, num_bits: int = 1 << 20, num_hashes: int = 4):
        if num_bits < 64:
            raise ValueError("num_bits must be >= 64")
        self.num_bits = num_bits
        self.num_hashes = num_hashes
        self._bits = bytearray((num_bits + 7) // 8)
        self.count = 0

    def _hashes(self, key_bytes: bytes) -> List[int]:
        digest = hashlib.sha256(key_bytes).digest()
        h1, h2 = struct.unpack("<QQ", digest[:16])
        return [(h1 + i * h2) % self.num_bits for i in range(self.num_hashes)]

    def __contains__(self, key: str | bytes) -> bool:
        kb = key.encode("utf-8") if isinstance(key, str) else key
        for idx in self._hashes(kb):
            if not (self._bits[idx >> 3] & (1 << (idx & 7))):
                return False
        return True

    def add(self, key: str | bytes) -> bool:
        """Add key; returns True if newly inserted, False if probably already present."""
        kb = key.encode("utf-8") if isinstance(key, str) else key
        positions = self._hashes(kb)
        already = all(bool(self._bits[idx >> 3] & (1 << (idx & 7))) for idx in positions)
        for idx in positions:
            self._bits[idx >> 3] |= 1 << (idx & 7)
        if not already:
            self.count += 1
        return not already


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _shingle_hashes(text: str, ngram: int = 5) -> Set[int]:
    """Build 64-bit hashed word/identifier n-grams (falls back to char n-grams for short text)."""
    norm = _normalize_text(text)
    tokens = _WORD_RE.findall(norm)
    if len(tokens) >= ngram:
        grams = (" ".join(tokens[i : i + ngram]) for i in range(len(tokens) - ngram + 1))
    else:
        k = max(3, min(ngram, len(norm)))
        grams = (norm[i : i + k] for i in range(max(1, len(norm) - k + 1)))

    out: Set[int] = set()
    for g in grams:
        h = struct.unpack("<Q", hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest())[0]
        out.add(h % _MERSENNE_PRIME)
    return out


class MinHashLSHIndex:
    """128-permutation MinHash with 16x8 LSH banding for near-duplicate detection."""

    def __init__(
        self,
        num_perm: int = 128,
        num_bands: int = 16,
        jaccard_threshold: float = 0.75,
        ngram: int = 5,
    ):
        if num_perm % num_bands != 0:
            raise ValueError("num_perm must be divisible by num_bands")
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.jaccard_threshold = jaccard_threshold
        self.ngram = ngram

        # Deterministic universal hash coefficients (a_i * x + b_i) mod P
        self._a: List[int] = []
        self._b: List[int] = []
        for i in range(num_perm):
            seed = hashlib.sha256(f"why_minhash_{i}".encode()).digest()
            a, b = struct.unpack("<QQ", seed[:16])
            self._a.append((a % (_MERSENNE_PRIME - 1)) + 1)
            self._b.append(b % _MERSENNE_PRIME)

        self._buckets: List[Dict[bytes, List[str]]] = [{} for _ in range(num_bands)]
        self._signatures: Dict[str, List[int]] = {}

    def compute_signature(self, text: str) -> List[int]:
        shingles = _shingle_hashes(text, ngram=self.ngram)
        if not shingles:
            return [0] * self.num_perm
        sig = []
        for a, b in zip(self._a, self._b):
            sig.append(min((a * x + b) % _MERSENNE_PRIME for x in shingles))
        return sig

    @staticmethod
    def estimate_jaccard(sig_a: List[int], sig_b: List[int]) -> float:
        matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
        return matches / max(len(sig_a), 1)

    def _band_keys(self, sig: List[int]) -> List[bytes]:
        keys: List[bytes] = []
        r = self.rows_per_band
        for b in range(self.num_bands):
            chunk = sig[b * r : (b + 1) * r]
            keys.append(hashlib.blake2b(struct.pack(f"<{r}Q", *chunk), digest_size=8).digest())
        return keys

    def query_and_insert(self, doc_id: str, text: str) -> Tuple[bool, Optional[str], float]:
        """Check if text is a near-duplicate; if unique, index it.

        Returns:
            (is_duplicate, matched_doc_id_or_None, max_jaccard)
        """
        sig = self.compute_signature(text)
        bkeys = self._band_keys(sig)

        candidates: Set[str] = set()
        for b, bk in enumerate(bkeys):
            for cid in self._buckets[b].get(bk, ()):
                candidates.add(cid)

        best_id: Optional[str] = None
        best_sim = 0.0
        for cid in candidates:
            sim = self.estimate_jaccard(sig, self._signatures[cid])
            if sim > best_sim:
                best_sim = sim
                best_id = cid

        if best_sim >= self.jaccard_threshold:
            return True, best_id, best_sim

        # Unique -> insert into LSH index
        self._signatures[doc_id] = sig
        for b, bk in enumerate(bkeys):
            self._buckets[b].setdefault(bk, []).append(doc_id)
        return False, None, best_sim


@dataclass
class DedupStats:
    seen: int = 0
    kept: int = 0
    dropped_exact: int = 0
    dropped_near: int = 0


class TwoStageDeduplicator:
    """Combines Exact BloomFilter + MinHash LSH across Foundation & Live streams."""

    def __init__(
        self,
        bloom_bits: int = 1 << 20,
        num_perm: int = 128,
        num_bands: int = 16,
        jaccard_threshold: float = 0.75,
        ngram: int = 5,
    ):
        self.bloom = BloomFilter(num_bits=bloom_bits)
        self.lsh = MinHashLSHIndex(
            num_perm=num_perm,
            num_bands=num_bands,
            jaccard_threshold=jaccard_threshold,
            ngram=ngram,
        )
        self.stats = DedupStats()

    def check_and_add(self, doc_id: str, text: str) -> Tuple[bool, str]:
        """Returns (accepted, reason)."""
        self.stats.seen += 1
        norm = _normalize_text(text)
        exact_hash = hashlib.sha256(norm.encode("utf-8")).digest()[:8]

        if exact_hash in self.bloom:
            self.stats.dropped_exact += 1
            return False, "exact_duplicate"

        is_near, matched_id, sim = self.lsh.query_and_insert(doc_id, norm)
        if is_near:
            self.stats.dropped_near += 1
            return False, f"near_duplicate(match={matched_id},jaccard={sim:.2f})"

        self.bloom.add(exact_hash)
        self.stats.kept += 1
        return True, "unique"
