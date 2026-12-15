"""Hardware-Aware Unified Worker Client (`why worker`).

Probes local GPU/CPU hardware and registers with the CoordinatorServer to
automatically take on the optimal role for its tier:
  - >= 8 GiB GPU (NVIDIA CUDA / AMD ROCm) -> `pretrain_slot` (or inference pool)
  - 4 .. 8 GiB GPU                        -> `quality_classifier` (neural doc filter)
  - < 4 GiB / CPU-only PC                 -> `cpu_ingest_verifier` (dedup + WhyShard + RL sandbox)
"""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from why.network.coordinator import classify_worker_role, coordinator_post


@dataclass
class HardwareProfile:
    hostname: str
    cpu_cores: int
    gpu_name: str
    vram_gib: float
    tflops_est: float
    backend: str               # "cuda" | "rocm" | "cpu"
    recommended_role: str
    tflops_tier: str


def probe_local_hardware(
    override_vram_gib: Optional[float] = None,
    override_tflops: Optional[float] = None,
) -> HardwareProfile:
    """Detect local GPU/CPU capabilities without crashing if torch is absent."""
    cpu_cores = os.cpu_count() or 1
    hostname = platform.node() or "why-node"
    gpu_name = "CPU-only"
    vram_gib = 0.0
    tflops_est = float(cpu_cores) * 0.2
    backend = "cpu"

    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gib = round(props.total_memory / (1024**3), 2)
            backend = "rocm" if torch.version.hip is not None else "cuda"
            # Rough FP16/BF16 TFLOPS estimate from SM count
            tflops_est = round(max(10.0, props.multi_processor_count * 1.6), 1)
    except Exception:
        pass

    if override_vram_gib is not None:
        vram_gib = float(override_vram_gib)
    if override_tflops is not None:
        tflops_est = float(override_tflops)

    role, tier = classify_worker_role(vram_gib, tflops_est)
    return HardwareProfile(
        hostname=hostname,
        cpu_cores=cpu_cores,
        gpu_name=gpu_name,
        vram_gib=vram_gib,
        tflops_est=tflops_est,
        backend=backend,
        recommended_role=role,
        tflops_tier=tier,
    )


def join_cluster(
    coordinator_url: str,
    node_id: str,
    auth_token: str = "why-p2p-token",
    region: str = "KR",
    bw_mbps: float = 80.0,
    listen_host: str = "127.0.0.1",
    listen_port: int = 0,
    standby: bool = False,
    override_vram_gib: Optional[float] = None,
    override_tflops: Optional[float] = None,
) -> Dict[str, Any]:
    """Probe hardware and register with the live CoordinatorServer."""
    hw = probe_local_hardware(override_vram_gib=override_vram_gib, override_tflops=override_tflops)
    resp = coordinator_post(
        coordinator_url,
        "/register",
        {
            "auth_token": auth_token,
            "node_id": node_id,
            "region": region,
            "vram_gib": hw.vram_gib,
            "tflops_est": hw.tflops_est,
            "bw_mbps": bw_mbps,
            "host": listen_host,
            "port": listen_port,
            "standby": standby,
        },
    )
    return {"hardware": asdict(hw), "registration": resp}
