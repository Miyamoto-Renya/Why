"""Native Config & Launcher Generators for External Daemon/CLI Vendor Repos.

Bridges `configs/why_128b.toml` / `why_dev.toml` directly to the 4 external
daemon/CLI open-source stacks without duplicating their runtimes in Python:
  1. `pretrain/agora`         -> `run.json` + `agora_cli.py` launch command
  2. `rl/prime-rl`            -> `prime-rl` 3-tier Rollout/Orchestrator/Trainer TOML
  3. `inference/kalavai-client` -> regional heterogeneous GPU worker pool spec
  4. `inference/pooled`       -> Deno/WebGPU speculative decoding CLI command
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from why.config import PROJECT_ROOT, VENDOR_PATHS, WhyConfig


def build_agora_launch_spec(cfg: WhyConfig, seeds: List[str] | None = None) -> Dict[str, Any]:
    """Generate native `vendor/pretrain/agora/run.json` + CLI command from WhyConfig."""
    agora_cli = VENDOR_PATHS["agora"].parents[1] / "agora_cli.py"
    run_json = {
        "run_config": cfg.project["model_id"],
        "auth_server": "https://coordinator.why-network.local/auth",
        "prom_gateway": "https://coordinator.why-network.local/metrics",
        "seeds": seeds or ["seed-kr-1.why-network.local:9000", "seed-jp-1.why-network.local:9000"],
        "why_pipeline": {
            "logical_slots": cfg.pretrain.parallelism.logical_slots,
            "activation_quantization": cfg.pretrain.parallelism.activation_quantization,
            "wan_allow_expert_parallel": cfg.pretrain.parallelism.wan_allow_expert_parallel,
            "sync_algorithm": cfg.pretrain.sync.algorithm,
            "inner_steps": cfg.pretrain.sync.inner_steps,
        },
    }
    return {
        "vendor_present": agora_cli.exists(),
        "entrypoint": str(agora_cli),
        "run_json": run_json,
        "command": ["python3", str(agora_cli), "join", "--run-json", "agora_run.json"],
    }


def build_prime_rl_launch_spec(cfg: WhyConfig) -> Dict[str, Any]:
    """Generate native `rl/prime-rl` 3-tier async RL launch spec from WhyConfig."""
    prime_root = VENDOR_PATHS["prime_rl"]
    return {
        "vendor_present": prime_root.exists(),
        "repo_root": str(prime_root),
        "prime_rl_config": {
            "model_id": cfg.project["model_id"],
            "rollout_ratio": cfg.rl["rollout_node_ratio"],
            "trainer_ratio": cfg.rl["trainer_node_ratio"],
            "verifiers_repo": str(VENDOR_PATHS["verifiers"]),
            "spot_check_verify_ratio": cfg.rl["spot_check_verify_ratio"],
            "local_docker_sandbox": cfg.rl["local_docker_sandbox"],
        },
        "command": ["uv", "run", "--project", str(prime_root), "prime-rl", "--config", "prime_rl_why.toml"],
    }


def build_kalavai_launch_spec(cfg: WhyConfig) -> Dict[str, Any]:
    """Generate native `inference/kalavai-client` regional pool spec."""
    kalavai_root = VENDOR_PATHS["kalavai"]
    return {
        "vendor_present": kalavai_root.exists(),
        "repo_root": str(kalavai_root),
        "pool_spec": {
            "pool_name": f"{cfg.project['model_id']}-regional-pool",
            "allowed_regions": cfg.inference["regional_pairing"],
            "min_pool_total_vram_gib": cfg.inference["min_pool_total_vram_gib"],
            "dynamic_layer_allocation": cfg.inference["dynamic_layer_allocation"],
            "quantization": cfg.inference["quantization"],
        },
        "command": ["kalavai", "pool", "start", "--config", "kalavai_pool.json"],
    }


def build_pooled_launch_spec(cfg: WhyConfig) -> Dict[str, Any]:
    """Generate native `inference/pooled` (TypeScript/Deno) speculative decoding launcher."""
    pooled_root = VENDOR_PATHS["pooled"]
    return {
        "vendor_present": pooled_root.exists(),
        "repo_root": str(pooled_root),
        "speculative_draft_source": cfg.inference["speculative_draft_source"],
        "command": ["deno", "task", "serve", "--model", cfg.project["model_id"], "--speculative", "mtp"],
    }


def export_all_launcher_specs(cfg: WhyConfig, out_dir: str | Path | None = None) -> Dict[str, Any]:
    """Build (and optionally write) native launch specs for all 4 external daemon/CLI stacks."""
    specs = {
        "agora": build_agora_launch_spec(cfg),
        "prime_rl": build_prime_rl_launch_spec(cfg),
        "kalavai": build_kalavai_launch_spec(cfg),
        "pooled": build_pooled_launch_spec(cfg),
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "agora_run.json").write_text(json.dumps(specs["agora"]["run_json"], indent=2), encoding="utf-8")
        (out / "all_launchers.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
    return specs
