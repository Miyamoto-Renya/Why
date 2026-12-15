"""Elastic Heterogeneous Inference Pool Scheduler (kalavai-client Control Plane Pattern).

Implements Phase 0 Inference Contract:
  - Hardware-agnostic & scale-agnostic: allocates `n_layers` (e.g. 64) proportionally
    across any authenticated, healthy regional GPU combination meeting
    `min_pool_total_vram_gib` (e.g. >= 88 GiB for 4-bit 128B).
  - Reserves `reserved_vram_buffer_gib` per node for KV cache & In-Place TTT.
  - Supports instant failover rebalancing when a node drops.
  - Dual-mode routing: confidential SWE jobs route to Offline 32B Distill; public
    requests route to the lowest-RTT regional P2P 128B pool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from why.config import WhyConfig


@dataclass
class InferenceNode:
    node_id: str
    region: str
    free_vram_gib: float
    rtt_ms: float
    auth_valid: bool = True
    healthy: bool = True


@dataclass
class LayerAllocation:
    node_id: str
    region: str
    rtt_ms: float
    free_vram_gib: float
    layer_ids: List[int]


@dataclass
class ServingRouteDecision:
    mode: str                    # "offline_32b" | "p2p_128b_pool"
    model_id: str
    in_place_ttt_allowed: bool
    allocations: List[LayerAllocation]


class ElasticInferencePool:
    """Regional heterogeneous GPU pool manager with failover & dual-mode routing."""

    def __init__(self, cfg: WhyConfig):
        self.cfg = cfg
        inf = cfg.inference
        self.allowed_regions = set(inf["regional_pairing"])
        self.min_pool_vram = float(inf["min_pool_total_vram_gib"])
        self.reserved_buf = float(inf["in_place_ttt"]["reserved_vram_buffer_gib"])
        self.n_layers = cfg.model.n_layers
        self.offline_model_id = str(inf["offline_distill"]["model_id"])
        self.offline_min_vram = float(inf["offline_distill"]["min_single_gpu_vram_gib"])

        self.nodes: Dict[str, InferenceNode] = {}
        self.active_allocations: List[LayerAllocation] = []

    def register_node(self, node: InferenceNode) -> None:
        self.nodes[node.node_id] = node

    def _eligible_nodes(self) -> List[InferenceNode]:
        elig = [
            n
            for n in self.nodes.values()
            if n.auth_valid
            and n.healthy
            and (n.region in self.allowed_regions or "LOCAL" in self.allowed_regions)
            and (n.free_vram_gib > self.reserved_buf + 2.0)
        ]
        # Prefer lowest RTT regional peers first, then higher VRAM to minimize serial hops
        elig.sort(key=lambda n: (n.rtt_ms, -n.free_vram_gib))
        return elig

    def build_pool(self) -> List[LayerAllocation]:
        """Select minimal low-RTT regional node set >= min_pool_total_vram_gib and allocate layers."""
        elig = self._eligible_nodes()
        selected: List[InferenceNode] = []
        total_vram = 0.0
        for n in elig:
            selected.append(n)
            total_vram += n.free_vram_gib
            if total_vram >= self.min_pool_vram:
                break

        if total_vram < self.min_pool_vram:
            raise RuntimeError(
                f"Insufficient regional pool VRAM ({total_vram:.1f} GiB < {self.min_pool_vram:.1f} GiB)."
            )

        # Allocate layers proportionally to usable VRAM (free_vram - reserved_buffer)
        usables = [max(1.0, n.free_vram_gib - self.reserved_buf) for n in selected]
        sum_usable = sum(usables)
        raw_counts = [self.n_layers * (u / sum_usable) for u in usables]
        counts = [max(1, int(math.floor(c))) for c in raw_counts]

        # Adjust rounding remainder to sum exactly to n_layers
        diff = self.n_layers - sum(counts)
        order = sorted(range(len(selected)), key=lambda i: raw_counts[i] - counts[i], reverse=(diff > 0))
        idx = 0
        while diff != 0:
            i = order[idx % len(order)]
            if diff > 0:
                counts[i] += 1
                diff -= 1
            elif counts[i] > 1:
                counts[i] -= 1
                diff += 1
            idx += 1

        allocations: List[LayerAllocation] = []
        cursor = 0
        for node, cnt in zip(selected, counts):
            allocations.append(
                LayerAllocation(
                    node_id=node.node_id,
                    region=node.region,
                    rtt_ms=node.rtt_ms,
                    free_vram_gib=node.free_vram_gib,
                    layer_ids=list(range(cursor, cursor + cnt)),
                )
            )
            cursor += cnt

        self.active_allocations = allocations
        return allocations

    def evict_and_rebalance(self, failed_node_id: str) -> List[LayerAllocation]:
        """Mark a node unhealthy and immediately rebuild the regional pipeline pool."""
        if failed_node_id in self.nodes:
            self.nodes[failed_node_id].healthy = False
        return self.build_pool()

    def route_request(
        self,
        *,
        confidential: bool = False,
        dedicated_session: bool = False,
        local_gpu_vram_gib: float = 24.0,
    ) -> ServingRouteDecision:
        """Dual-mode router: Offline 32B for confidential SWE vs Regional P2P 128B Pool."""
        ttt_cfg = self.cfg.inference["in_place_ttt"]
        if confidential:
            if local_gpu_vram_gib < self.offline_min_vram:
                raise RuntimeError(
                    f"Offline 32B requires >= {self.offline_min_vram} GiB local GPU (got {local_gpu_vram_gib})."
                )
            return ServingRouteDecision(
                mode="offline_32b",
                model_id=self.offline_model_id,
                in_place_ttt_allowed=bool(ttt_cfg["enabled_on_offline_32b"]),
                allocations=[],
            )

        allocs = self.active_allocations or self.build_pool()
        ttt_ok = bool(ttt_cfg["enabled_on_dedicated_session"]) if dedicated_session else bool(ttt_cfg["enabled_on_shared_p2p"])
        return ServingRouteDecision(
            mode="p2p_128b_pool",
            model_id=str(self.cfg.project["model_id"]),
            in_place_ttt_allowed=ttt_ok,
            allocations=allocs,
        )
