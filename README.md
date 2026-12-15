# Why? — Elastic Permissionless P2P 128B MoE (16B Active) VLM & SWE Stack

<p align="center">
  <b>English</b> | <a href="./README.ko.md">한국어</a>
</p>

**Why?** is a hardware-agnostic, scale-agnostic, permissionless peer-to-peer (P2P) distributed training, reinforcement learning, and inference framework designed to train and serve a **128.7B total / 15.9B active Sparse MoE + MLA + MTP + Multimodal (VLM & Physical)** foundation model across heterogeneous consumer GPUs (`>= 8 GiB` NVIDIA CUDA & AMD ROCm) over residential internet connections (`>= 80 Mbps`).

---

## Core Architecture & Design Highlights

| Component | Specification |
| :--- | :--- |
| **Language Backbone** | DeepSeek-V3–style **Packed 3D Sparse MoE** (`128.73B` total / `15.90B` active, `64` layers, `128` routed + `2` shared experts, Aux-loss-free bias balancing) + **MLA** (`kv_lora_rank=512`) + **Final-Stage MTP** (`1` depth) |
| **Multimodal Front-End (Stage 0 Only)** | **`SigLIP 2`** (`SO400M`, AnyRes dynamic-resolution tiling) + **`PhysicalPatchEncoder`** (1D Conv multi-channel time-series) — strictly isolated to Stage 0 (`0 bytes` overhead on Stages 1–63) |
| **Primary Optimizer** | **`StreamBlockNCA-Zero(k2)`** (cross-backend CUDA + ROCm JIT Triton, `~0.014 B/param` persistent state, exact Philox-4x32-10 BF16 Stochastic Rounding, backward streaming grad-freeing) — unlocks **native 8 GiB+ GPU pre-training** |
| **WAN Pre-training Sync** | Zero WAN Expert All-to-All (`1` MoE layer colocated per logical slot) · **1-byte FP8** TCP 1F1B pipeline boundaries · **`OpenDecoupledDiloco`** async quorum + **`SparseLoCo`** 2-bit compression (`~55×`) · **2-Tier Hierarchical Regional Syncer** · 3-stage **Byzantine defense** |
| **Data & Continual Learning** | Pluggable `DataSourceConnector` registry (`hf_stream`, `github_pr`, `web_rss`, `physical_series`) · **Exact Bloom + MinHash LSH** deduplication · Neural quality filter · Real BPE tokenizer · **`WhyShard v1`** (`~2.8M tok/s`) · **Cloudflare R2 Sliding Window** · **70/30 Replay + `CP-MoE`** |
| **Asynchronous RL & World Model** | 3-tier Rollout / Orchestrator / Trainer (**GRPO + SparseLoCo**) · Isolated coding sandbox (**RLVR + Online RLHF**) · **Spot-Check anti-cheating** · Automated SWE `(state, action, next_state)` trajectory export |
| **Distributed Inference & Privacy** | Regional heterogeneous VRAM-proportional layer allocation with instant failover · **MTP lossless self-speculative decoding** · **32B offline distilled mode** + **`In-Place TTT`** (Shared Expert Fast Weights, strictly blocked on shared P2P batches) |

---

## Empirical Verification Highlights (Colab Tesla T4 GPU — 24/24 Gates Passed)

Full experimental tables and methodology are documented in **[docs/BENCHMARKS.md](./docs/BENCHMARKS.md)** ([한국어](./docs/BENCHMARKS.ko.md)).

- **Packed 3D MoE Speedup:** **`7.10×`** (`E=32, K=4`) and **`8.08×`** (`E=64, K=8`) faster than naive per-expert Python dispatch.
- **`StreamBlockNCA-Zero(k2)` vs `AdamW` vs `Adafactor`:** **`501×`** smaller optimizer state (`1.05 MiB` vs `526.37 MiB`), **`+44.5%`** deeper loss reduction than `AdamW` (`11.7007` vs `12.3282`), and **`1.14×`** faster warm execution.
- **WAN Bandwidth & Byzantine Immunity:** **`56.19×`** SparseLoCo 2-bit compression (`~6.83s / 500 steps` at 80 Mbps per 128B slot), **`100%`** Byzantine attack rejection (`0%` honest false positives), and **`4.0×`** root ingress reduction via 2-tier regional sync.
- **OS-Level Fault Tolerance:** Survived live **`SIGKILL` (`kill -9`)** of a running TCP pipeline stage process with seamless `safetensors` hot-swap recovery (`Loss: 13.78 → 0.0485 → [kill -9] → 0.0014`).
- **Continual Learning & Inference:** **`72.0%`** catastrophic forgetting reduction via `70/30 Replay + CP-MoE`; **`43.8%`** WAN round-trip reduction via lossless MTP speculative decoding; **`0.0`** restoration error on `In-Place TTT`.

---

## Repository Structure

```text
Why/
├── README.md                 # Project overview (English)
├── README.ko.md              # Project overview (Korean)
├── pyproject.toml            # Package definition (`why-model`)
├── .gitignore                # Excludes vendor/, caches, .env, checkpoints, shards
├── configs/
│   ├── why_128b.toml         # Production Why-128B-A16B specification (Single Source of Truth)
│   └── why_dev.toml          # Identical-schema scaled spec for local/Colab verification
├── docs/
│   ├── ARCHITECTURE.md       # Formal system architecture & immutable contracts (EN)
│   ├── ARCHITECTURE.ko.md    # Formal system architecture & immutable contracts (KO)
│   ├── BENCHMARKS.md         # Consolidated empirical verification report (EN)
│   └── BENCHMARKS.ko.md      # Consolidated empirical verification report (KO)
├── src/why/
│   ├── config.py             # Typed TOML loader, contract validator, & vendor registry
│   ├── cli.py                # Unified CLI (`why verify|pretrain|data|rl|serve|worker`)
│   ├── launchers.py          # Native config generators for agora, prime-rl, kalavai, pooled
│   ├── worker.py             # Hardware-aware auto-role worker client (8G+ / 4-6G / CPU)
│   ├── model/                # LogicalSlot MoE+MLA+MTP (`slots.py`) & SigLIP 2 / Physical (`multimodal.py`)
│   ├── pretrain/             # StreamBlockNCA JIT Triton, SparseLoCo sync, TCP 1F1B, 2-tier syncer
│   ├── data/                 # Dedup, BPE tokenizer, quality filter, pluggable ingestor, WhyShard/R2, replay
│   ├── rl/                   # Sandbox verifier, Online RLHF rubric, Spot-check orchestrator, GRPO
│   ├── inference/            # Elastic regional pool, MTP speculative decoding, In-Place TTT
│   └── network/              # HTTP Coordinator server, auth, heartbeat churn watchdog
├── tests/                    # 7 local unit & integration test suites
└── vendor/                   # 9 upstream open-source repositories (pristine .git preserved)
    ├── pretrain/             # agora, OpenDecoupledDiloco, SparseLoCo, stream-block-nca, torchtitan
    ├── rl/                   # prime-rl, verifiers
    └── inference/            # kalavai-client, pooled
```

---

## Quickstart

```bash
# 1. Verify all Phase 0 architectural contracts and 9 vendored repositories
PYTHONPATH=src python3 -m why.cli verify --config configs/why_128b.toml

# 2. Probe local hardware and check automatic P2P worker role assignment
PYTHONPATH=src python3 -m why.cli worker --probe

# 3. Run all 7 local unit & integration test suites
for t in tests/test_*.py; do python3 "$t" || exit 1; done
```

---

## Documentation

- **System Architecture & Immutable Contracts:** [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) | [docs/ARCHITECTURE.ko.md](./docs/ARCHITECTURE.ko.md)
- **Empirical Benchmarks & Verification Report:** [docs/BENCHMARKS.md](./docs/BENCHMARKS.md) | [docs/BENCHMARKS.ko.md](./docs/BENCHMARKS.ko.md)
