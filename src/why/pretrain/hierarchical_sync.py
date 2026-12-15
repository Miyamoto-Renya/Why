"""2-Tier Hierarchical Regional Syncer (100,000+ GPU Scalability over WAN).

Eliminates the single central Syncer ingress bottleneck (~20k GPUs):
  Tier 1 (RegionalSyncer: KR-JP / EU / US):
    - Collects SparseLoCo 2-bit submissions from local regional pipeline groups
    - Runs regional ByzantineGradientFilter + DecoupledSparseLoCoSyncer
    - Re-compresses the single verified regional delta with SparseLoCo 2-bit
    - Transmits ONE compact TCP payload to the GlobalRootSyncer
  Tier 2 (GlobalRootSyncer):
    - Receives 1 payload per region over real TCP (`TCPSlotSyncServer`)
    - Runs global ByzantineGradientFilter + Outer Nesterov SGD
    - Reduces root ingress bandwidth by `N_groups_per_region`x!
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from why.config import SecurityConfig, SyncConfig
from why.pretrain.sync import (
    CompressedSlotSubmission,
    DecoupledSparseLoCoSyncer,
    SparseLoCoSlotCompressor,
    SyncStepMetrics,
)
from why.pretrain.tcp_transport import TCPSlotSyncServer, tcp_submit_payload


@dataclass
class HierarchicalSyncReport:
    regions_merged: int
    total_worker_submissions: int
    regional_wire_bytes_in: int
    global_root_wire_bytes_in: int
    root_bandwidth_reduction_x: float
    global_merged_ok: bool
    regional_rejected_peers: List[str]
    global_rejected_regions: List[str]


class RegionalSyncer:
    """Tier-1 regional aggregator filtering local Byzantine peers and re-compressing for root."""

    def __init__(
        self,
        region_id: str,
        canonical_slot: nn.Module,
        sync_cfg: SyncConfig,
        sec_cfg: SecurityConfig,
    ):
        self.region_id = region_id
        self.local_slot = copy.deepcopy(canonical_slot)
        self.syncer = DecoupledSparseLoCoSyncer(self.local_slot, sync_cfg, sec_cfg)
        self.uplink_compressor = SparseLoCoSlotCompressor(self.local_slot, sync_cfg)

    @torch.no_grad()
    def aggregate_and_compress_for_root(
        self,
        slot_id: int,
        step: int,
        submissions: List[CompressedSlotSubmission],
        expected_groups: int,
    ) -> Tuple[bool, SyncStepMetrics, CompressedSlotSubmission | None]:
        """Verify regional peers, merge locally, and produce 1 compressed uplink payload."""
        offload = {k: v.detach().clone() for k, v in self.local_slot.named_parameters() if v.requires_grad}
        ok, metrics = self.syncer.merge_quorum(slot_id, submissions, expected_groups=expected_groups)
        if not ok:
            return False, metrics, None

        uplink_sub = self.uplink_compressor.compress_pseudo_gradients(
            peer_id=f"region:{self.region_id}",
            slot_id=slot_id,
            step=step,
            offload_params=offload,
            current_slot=self.local_slot,
        )
        return True, metrics, uplink_sub


class GlobalRootSyncer:
    """Tier-2 global root aggregator receiving 1 compressed TCP payload per region."""

    def __init__(
        self,
        canonical_slot: nn.Module,
        sync_cfg: SyncConfig,
        sec_cfg: SecurityConfig,
    ):
        self.canonical_slot = canonical_slot
        self.syncer = DecoupledSparseLoCoSyncer(canonical_slot, sync_cfg, sec_cfg)
        self._inbox: List[CompressedSlotSubmission] = []

    def run_tcp_global_round(
        self,
        slot_id: int,
        regional_payloads: List[CompressedSlotSubmission],
    ) -> Tuple[bool, SyncStepMetrics, int]:
        """Receive regional payloads over real TCP sockets and execute global Outer Nesterov merge."""
        received: List[CompressedSlotSubmission] = []

        def _handler(sub: CompressedSlotSubmission):
            received.append(sub)
            return {"ack": True, "region": sub.peer_id}

        srv = TCPSlotSyncServer(_handler)
        host, port = srv.start()
        try:
            for sub in regional_payloads:
                resp, _ = tcp_submit_payload(host, port, sub)
                assert resp["ack"] is True
        finally:
            srv.stop()

        ok, metrics = self.syncer.merge_quorum(
            slot_id=slot_id,
            submissions=received,
            expected_groups=len(regional_payloads),
        )
        return ok, metrics, srv.bytes_received
