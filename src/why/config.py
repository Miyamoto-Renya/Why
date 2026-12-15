"""Phase 0 Contract Loader, Runtime Validator, and Vendor Path Registry.

Loads `configs/why_128b.toml` or `configs/why_dev.toml` through the exact same
typed configuration path and enforces all Phase 0 architectural invariants.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = PROJECT_ROOT / "vendor"

VENDOR_PATHS: Dict[str, Path] = {
    "sparseloco": VENDOR_ROOT / "pretrain" / "SparseLoCo" / "src",
    "open_diloco": VENDOR_ROOT / "pretrain" / "OpenDecoupledDiloco",
    "torchtitan": VENDOR_ROOT / "pretrain" / "torchtitan",
    "agora": VENDOR_ROOT / "pretrain" / "agora" / "agora" / "src",
    "stream_block_nca": VENDOR_ROOT / "pretrain" / "stream-block-nca",
    "prime_rl": VENDOR_ROOT / "rl" / "prime-rl",
    "verifiers": VENDOR_ROOT / "rl" / "verifiers",
    "kalavai": VENDOR_ROOT / "inference" / "kalavai-client",
    "pooled": VENDOR_ROOT / "inference" / "pooled",
}


def register_vendor_paths() -> Dict[str, bool]:
    """Add available vendor repository source roots to sys.path."""
    available: Dict[str, bool] = {}
    for name, path in VENDOR_PATHS.items():
        exists = path.exists()
        available[name] = exists
        if exists:
            p_str = str(path)
            if p_str not in sys.path:
                sys.path.append(p_str)
    return available


@dataclass
class Stage0EncodersConfig:
    vision_enabled: bool = False
    vision_encoder: str = "google/siglip2-so400m-patch14-384"
    vision_dynamic_res: bool = True
    vision_param_budget_b: float = 0.40
    vision_freeze_steps: int = 50000
    physical_slot_enabled: bool = False


@dataclass
class ModelConfig:
    backbone: str
    dim: int
    vocab_size: int
    max_context_length: int
    n_layers: int
    n_dense_layers: int
    n_heads: int
    dense_hidden_dim: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rope_theta: float
    yarn_scaling_factor: float
    num_experts: int
    num_shared_experts: int
    moe_hidden_dim: int
    router_top_k: int
    router_score_func: str
    router_num_expert_groups: int
    router_num_limited_groups: int
    router_route_scale: float
    router_route_norm: bool
    aux_loss_coeff: float
    router_bias_update_speed: float
    num_mtp_layers: int
    mtp_loss_scale: float
    mtp_stage_placement: str
    stage0_encoders: Stage0EncodersConfig = field(default_factory=Stage0EncodersConfig)


@dataclass
class ParallelismConfig:
    wan_allow_expert_parallel: bool
    logical_slots: int
    dynamic_slot_packing: bool
    elastic_min_groups: int
    elastic_max_groups: int
    tflops_tier_matching: bool
    pipeline_schedule: str
    activation_quantization: str
    local_multi_gpu_backend: str


@dataclass
class SyncConfig:
    algorithm: str
    inner_steps: int
    quorum_ratio: float
    fragment_count: int
    outer_lr: float
    outer_momentum: float
    outer_nesterov: bool
    error_decay: float
    chunk_size: int
    top_k: int
    use_dct: bool
    use_quantization: bool
    quantization_bins: int
    quantization_range: int


@dataclass
class SecurityConfig:
    byzantine_filter: str
    max_grad_l2_norm: float
    cosine_outlier_threshold: float
    max_consecutive_violations: int
    churn_hotswap_timeout_sec: int


@dataclass
class StressTestConfig:
    simulate_bandwidth_mbps: float = 80.0
    simulate_node_churn_prob: float = 0.0
    simulate_byzantine_node_ratio: float = 0.0


@dataclass
class PretrainConfig:
    precision: str
    optimizer: str
    master_weights_offload: str
    activation_checkpointing: bool
    min_worker_vram_gib: float
    slot_static_vram_gib: float
    micro_batch_seq_len: int
    micro_batch_size: int
    grad_accum_steps: int
    parallelism: ParallelismConfig
    sync: SyncConfig
    security: SecurityConfig
    stress_test: StressTestConfig = field(default_factory=StressTestConfig)


@dataclass
class WhyConfig:
    raw: Dict[str, Any]
    project: Dict[str, Any]
    model: ModelConfig
    pretrain: PretrainConfig
    data: Dict[str, Any]
    rl: Dict[str, Any]
    inference: Dict[str, Any]

    def validate_contracts(self) -> List[str]:
        """Enforce all Phase 0 immutable architectural contracts.

        Raises ValueError on any contract violation. Returns a list of verified
        invariant descriptions on success.
        """
        checks: List[str] = []

        # Contract 1: WAN Expert Parallelism is strictly forbidden
        if self.pretrain.parallelism.wan_allow_expert_parallel:
            raise ValueError(
                "CONTRACT VIOLATION: wan_allow_expert_parallel MUST be false "
                "(All-to-All MoE routing over WAN is prohibited)."
            )
        checks.append("WAN Expert All-to-All strictly disabled")

        # Contract 2: MTP must live exclusively on the final logical slot
        if self.model.num_mtp_layers > 0 and self.model.mtp_stage_placement != "final_stage":
            raise ValueError(
                "CONTRACT VIOLATION: mtp_stage_placement MUST be 'final_stage' "
                "to maintain TorchTitan + Pipeline Parallelism compatibility."
            )
        checks.append("MTP isolated to final logical slot")

        # Contract 3: Logical slots must align 1:1 with Decoupled DiLoCo fragments
        if self.pretrain.parallelism.logical_slots != self.pretrain.sync.fragment_count:
            raise ValueError(
                f"CONTRACT VIOLATION: logical_slots ({self.pretrain.parallelism.logical_slots}) "
                f"!= fragment_count ({self.pretrain.sync.fragment_count})."
            )
        if self.pretrain.parallelism.logical_slots != self.model.n_layers:
            raise ValueError(
                f"CONTRACT VIOLATION: logical_slots ({self.pretrain.parallelism.logical_slots}) "
                f"must equal n_layers ({self.model.n_layers}) for 1-layer-per-slot MoE colocation."
            )
        checks.append(f"Logical slots == fragments == n_layers ({self.model.n_layers})")

        # Contract 4: Fine-grained MoE group divisibility
        if self.model.num_experts % self.model.router_num_expert_groups != 0:
            raise ValueError(
                "CONTRACT VIOLATION: num_experts must be divisible by router_num_expert_groups."
            )
        checks.append(
            f"MoE {self.model.num_experts} experts cleanly grouped into "
            f"{self.model.router_num_expert_groups} groups"
        )

        # Contract 5: Continual learning replay ratio sums to 1.0
        replay = self.data.get("continual_replay", {})
        r_sum = float(replay.get("foundation_replay_ratio", 0.0)) + float(
            replay.get("live_stream_ratio", 0.0)
        )
        if abs(r_sum - 1.0) > 1e-6:
            raise ValueError(
                f"CONTRACT VIOLATION: continual_replay ratios must sum to 1.0 (got {r_sum})."
            )
        checks.append("Continual learning replay ratios sum to 1.0")

        # Contract 6: Shared P2P inference must NOT enable In-Place TTT
        ttt = self.inference.get("in_place_ttt", {})
        if ttt.get("enabled_on_shared_p2p", False):
            raise ValueError(
                "CONTRACT VIOLATION: In-Place TTT MUST be disabled on shared P2P batches "
                "to prevent cross-user weight contamination."
            )
        checks.append("In-Place TTT isolated from shared P2P batches")

        # Contract 7: SparseLoCo quantization sanity
        if self.pretrain.sync.use_quantization and self.pretrain.sync.quantization_bins < 2:
            raise ValueError("CONTRACT VIOLATION: quantization_bins must be >= 2.")
        checks.append(
            f"SparseLoCo compression ready (chunk={self.pretrain.sync.chunk_size}, "
            f"top_k={self.pretrain.sync.top_k}, bins={self.pretrain.sync.quantization_bins})"
        )

        return checks


def load_config(path: str | Path) -> WhyConfig:
    """Load and validate a Why? TOML specification."""
    cfg_path = Path(path)
    raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))

    m_raw = dict(raw["model"])
    s0_raw = m_raw.pop("stage0_encoders", {})
    model_cfg = ModelConfig(**m_raw, stage0_encoders=Stage0EncodersConfig(**s0_raw))

    p_raw = dict(raw["pretrain"])
    par_cfg = ParallelismConfig(**p_raw.pop("parallelism"))
    sync_cfg = SyncConfig(**p_raw.pop("sync"))
    sec_cfg = SecurityConfig(**p_raw.pop("security"))
    stress_raw = p_raw.pop("stress_test", {})
    stress_cfg = StressTestConfig(**stress_raw) if stress_raw else StressTestConfig()

    pretrain_cfg = PretrainConfig(
        **p_raw,
        parallelism=par_cfg,
        sync=sync_cfg,
        security=sec_cfg,
        stress_test=stress_cfg,
    )

    cfg = WhyConfig(
        raw=raw,
        project=raw["project"],
        model=model_cfg,
        pretrain=pretrain_cfg,
        data=raw["data"],
        rl=raw["rl"],
        inference=raw["inference"],
    )
    cfg.validate_contracts()
    return cfg
