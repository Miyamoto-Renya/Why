"""Unified `why` CLI spanning Phases 0-4 (verify, pretrain, data, rl, serve)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from why.config import PROJECT_ROOT, load_config, register_vendor_paths


def cmd_verify(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    checks = cfg.validate_contracts()
    vendors = register_vendor_paths()
    summary = {
        "model_id": cfg.project["model_id"],
        "config": str(Path(args.config)),
        "contracts_verified": checks,
        "vendor_repos_present": vendors,
        "status": "OK",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_pretrain(args: argparse.Namespace) -> int:
    from why.pretrain.runner import run_phase1_stress_test

    rep = run_phase1_stress_test(args.config, num_groups=args.groups, outer_rounds=args.rounds)
    print(json.dumps(rep, indent=2))
    return 0 if rep["gates"]["all_passed"] else 1


def cmd_data(args: argparse.Namespace) -> int:
    from why.data.phase2_runner import run_phase2_verification

    rep = run_phase2_verification(args.config)
    print(json.dumps(rep, indent=2))
    return 0 if rep["gates"]["all_passed"] else 1


def cmd_rl(args: argparse.Namespace) -> int:
    from why.rl.phase3_runner import run_phase3_verification

    rep = run_phase3_verification(args.config, grpo_steps=args.grpo_steps)
    print(json.dumps(rep, indent=2))
    return 0 if rep["gates"]["all_passed"] else 1


def cmd_serve(args: argparse.Namespace) -> int:
    from why.inference.phase4_runner import run_phase4_verification

    rep = run_phase4_verification(args.config)
    print(json.dumps(rep, indent=2))
    return 0 if rep["gates"]["all_passed"] else 1


def cmd_worker(args: argparse.Namespace) -> int:
    from dataclasses import asdict
    from why.worker import join_cluster, probe_local_hardware

    if args.probe or not args.coordinator:
        hw = probe_local_hardware(
            override_vram_gib=args.override_vram,
            override_tflops=args.override_tflops,
        )
        print(json.dumps(asdict(hw), indent=2))
        return 0

    res = join_cluster(
        coordinator_url=args.coordinator,
        node_id=args.node_id,
        auth_token=args.auth_token,
        region=args.region,
        override_vram_gib=args.override_vram,
        override_tflops=args.override_tflops,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_join(args: argparse.Namespace) -> int:
    from why.dashboard import launch_join_dashboard

    return launch_join_dashboard(
        node_id=args.node_id,
        coordinator_url=args.coordinator,
        region=args.region,
        port=args.port,
        open_browser=not args.no_browser,
        dry_run=args.dry_run,
        override_vram_gib=args.override_vram,
        upload_cap_mbps=args.upload_cap,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="why", description="Why? Unified Distributed AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    default_cfg = str(PROJECT_ROOT / "configs" / "why_128b.toml")

    p_ver = sub.add_parser("verify", help="Verify Phase 0 contracts and vendor repositories")
    p_ver.add_argument("--config", default=default_cfg)
    p_ver.set_defaults(func=cmd_verify)

    p_pre = sub.add_parser("pretrain", help="Run Phase 1 elastic pre-training / stress test")
    p_pre.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "why_dev.toml"))
    p_pre.add_argument("--groups", type=int, default=5)
    p_pre.add_argument("--rounds", type=int, default=4)
    p_pre.set_defaults(func=cmd_pretrain)

    p_dat = sub.add_parser("data", help="Run Phase 2 R2 sliding window & continual replay benchmark")
    p_dat.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "why_dev.toml"))
    p_dat.set_defaults(func=cmd_data)

    p_rl = sub.add_parser("rl", help="Run Phase 3 async GRPO + Spot-check + World Model verification")
    p_rl.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "why_dev.toml"))
    p_rl.add_argument("--grpo-steps", type=int, default=12)
    p_rl.set_defaults(func=cmd_rl)

    p_srv = sub.add_parser("serve", help="Run Phase 4 elastic inference + MTP speculative + In-Place TTT")
    p_srv.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "why_dev.toml"))
    p_srv.set_defaults(func=cmd_serve)

    p_wrk = sub.add_parser("worker", help="Probe local hardware and auto-join Coordinator by VRAM tier")
    p_wrk.add_argument("--probe", action="store_true", help="Only probe hardware and print assigned role")
    p_wrk.add_argument("--coordinator", type=str, default=None, help="Coordinator HTTP URL")
    p_wrk.add_argument("--node-id", type=str, default="why-worker-0")
    p_wrk.add_argument("--auth-token", type=str, default="why-p2p-token")
    p_wrk.add_argument("--region", type=str, default="KR")
    p_wrk.add_argument("--override-vram", type=float, default=None)
    p_wrk.add_argument("--override-tflops", type=float, default=None)
    p_wrk.set_defaults(func=cmd_worker)

    p_join = sub.add_parser("join", help="One-click join: auto-detect hardware and open local 127.0.0.1 dashboard")
    p_join.add_argument("--coordinator", type=str, default=None, help="Coordinator HTTP URL")
    p_join.add_argument("--node-id", type=str, default="why-worker-local")
    p_join.add_argument("--region", type=str, default="AUTO")
    p_join.add_argument("--port", type=int, default=7860)
    p_join.add_argument("--upload-cap", type=int, default=40, help="Upload bandwidth cap in Mbps")
    p_join.add_argument("--override-vram", type=float, default=None)
    p_join.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    p_join.add_argument("--dry-run", action="store_true", help="Print detected hardware/role JSON and exit")
    p_join.set_defaults(func=cmd_join)

    args = parser.parse_args(argv)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
