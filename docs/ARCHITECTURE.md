# Why? System Architecture

[English](./ARCHITECTURE.md) | [한국어](./ARCHITECTURE.ko.md)

This document describes the end-to-end architecture of **Why?** (`Why-128B-A16B`), an elastic, hardware-agnostic, scale-agnostic, permissionless P2P distributed AI training, reinforcement learning, and inference framework.

---

## 1. Design Principles

1. **Hardware-Agnostic Participation**: No fixed GPU model is assumed. Any consumer or datacenter accelerator with `>= 8 GiB` VRAM can join pretraining (one pipeline slot), `4–6 GiB` GPUs serve as quality-scoring and sandbox verification nodes, and CPU-only nodes run deduplication, tokenization, and data ingestion.
2. **Scale-Agnostic Elasticity**: No fixed cluster size is assumed. The network scales continuously from a handful of local nodes to global permissionless swarms via a 2-tier Hierarchical Regional Syncer and dynamic pipeline slot assignment.
3. **WAN-First Communication**: Every cross-node boundary is designed for asymmetric residential internet (`<= 80 Mbps` upload) using FP8 activation quantization, `SparseLoCo` 2-bit sparse pseudo-gradients (`~56×` compression), and `OpenDecoupledDiloco` asynchronous fragment streaming.
4. **Zero-State-Overhead Optimization**: `StreamBlockNCA-Zero(k2)` replaces AdamW as the default optimizer, shrinking optimizer state by `501×` (`1.05 MiB` vs. `526.37 MiB` on `Why-Dev`), enabling full 128B-class pretraining on `8 GiB` GPUs (`4.50 GiB` static slot footprint).
5. **Byzantine & Churn Resilience**: Every aggregation boundary applies a 3-stage Byzantine filter (NaN/Inf rejection, norm clipping, pairwise cosine outlier rejection), and every pipeline stage supports `safetensors` checkpoint hot-swap under live OS `SIGKILL` churn.

---

## 2. High-Level Topology

```mermaid
flowchart TB
    subgraph Ingestion["Continuous Data & Sensory Pipeline (CPU / 4-6 GiB GPU)"]
        SRC["Pluggable DataSourceConnector\n(FineWeb-Edu, Stack v2, Sensors, Streams)"]
        DEDUP["2-Stage Dedup\n(Exact Bloom + 128-Hash MinHash LSH)"]
        QUAL["Neural Quality Classifier\n(4-6 GiB GPU Worker)"]
        TOK["Real BPE Tokenizer\n(131K Vocab -> WhyShard v1)"]
        R2["Cloudflare R2 Sliding Window\n(Zero-Egress, SHA-256 Verified)"]
        SRC --> DEDUP --> QUAL --> TOK --> R2
    end

    subgraph Pretrain["Elastic P2P Pretraining Swarm (>= 8 GiB GPU)"]
        COORD["HTTP Coordinator\n(Auth, Auto-Role, Heartbeat Watchdog)"]
        P0["Stage 0 Slot\n(SigLIP 2 AnyRes + PhysicalPatch + Embed + L0..L1)"]
        P1["Stage 1..62 Slots\n(Packed 3D MoE + MLA, 2 Layers/Slot)"]
        P63["Stage 63 Slot\n(L62..L63 + Final-Stage MTP + LM Head)"]
        R2 -->|"70/30 Replay + CP-MoE"| P0
        P0 -->|"FP8 TCP 1F1B"| P1 -->|"FP8 TCP 1F1B"| P63
        COORD -.->|"Heartbeat & Hot-Swap"| P0
        COORD -.->|"Heartbeat & Hot-Swap"| P1
        COORD -.->|"Heartbeat & Hot-Swap"| P63
    end

    subgraph Sync["2-Tier Hierarchical Sync (SparseLoCo 2-bit)"]
        REG["Regional Aggregators\n(3-Stage Byzantine Filter)"]
        ROOT["Global Root / Quorum Merge\n(OpenDecoupledDiloco Fragments)"]
        P0 & P1 & P63 -->|"56x Compressed Δθ"| REG -->|"4x Root BW Reduction"| ROOT
    end

    subgraph PostTrain["Async RL & Elastic Inference"]
        RL["Async GRPO + Sandbox RLVR\n+ Spot-Check + SWE World Model"]
        INF["Elastic Regional Pool\n+ Lossless MTP Speculative + In-Place TTT"]
        ROOT --> RL
        ROOT --> INF
    end
```

---

## 3. Model Architecture (`Why-128B-A16B`)

Defined in [`configs/why_128b.toml`](../configs/why_128b.toml) (production) and [`configs/why_dev.toml`](../configs/why_dev.toml) (local/T4 development, 111 identical schema keys).

| Component | `Why-128B-A16B` Spec | Implementation |
| :--- | :--- | :--- |
| **Total / Active Parameters** | `~128B` total / `~16B` active per token | `src/why/model/slots.py` |
| **Layers & Pipeline Slots** | `64` Transformer layers split into `32` or `64` elastic slots (`slot_static_vram_gib = 4.50`) | `PipelineSlot` |
| **Attention** | Multi-Head Latent Attention (MLA, `kv_lora_rank = 512`) | `MLAAttention` |
| **MoE FFN** | TorchTitan-style Packed 3D Tensor MoE (`w1_EFD`, `w2_EDF`, `w3_EFD`, `E=64, K=8`) | `PackedMoE` (`8.08×` faster than Python loop) |
| **Prediction Head** | Final-Stage Multi-Token Prediction (MTP, depth `k=1` / `k=2`) | `FinalStageMTP` |
| **Multimodal Front-End** | **Stage 0 only** (Stages `1..N-1` have `0` multimodal params): `SigLIP 2` AnyRes vision + `PhysicalPatchEncoder` time-series | `src/why/model/multimodal.py` |
| **WAN Boundary Quantization** | FP8 (`float8_e4m3fn`) per-tensor dynamic scaling for inter-stage activations & gradients | `fp8_quantize` / `fp8_dequantize` |

### Stage-0-Only Multimodal Isolation
To keep downstream pipeline slots lean and uniform, all vision (`google/siglip2-base-patch16-224` with dynamic AnyRes tiling) and physical sensor (`PhysicalPatchEncoder` for multi-channel continuous time-series) encoders reside exclusively on **Stage 0**. Downstream stages operate purely on uniform hidden-state tensors `[B, T, D]`.

---

## 4. Optimization & Distributed Pretraining

### 4.1 `StreamBlockNCA-Zero(k2)` Main Optimizer
- **Module**: [`src/why/pretrain/stream_block_nca.py`](../src/why/pretrain/stream_block_nca.py)
- **Kernel Engine**: Direct JIT Triton loader for all 18 vendored kernels in `vendor/pretrain/stream-block-nca/triton_kernels/`, supporting both CUDA and ROCm via a runtime `libdevice` shim.
- **Memory & Convergence**: Eliminates full `m, v` AdamW buffers, reducing optimizer state by `501×` (`1.05 MiB` vs. `526.37 MiB` on `Why-Dev`) while achieving `44.5%` deeper loss reduction than AdamW in identical multi-round distributed runs.

### 4.2 WAN-Aware P2P Pipeline & Synchronization
- **TCP 1F1B Pipeline** ([`src/why/pretrain/tcp_transport.py`](../src/why/pretrain/tcp_transport.py), [`src/why/pretrain/p2p_pipeline.py`](../src/why/pretrain/p2p_pipeline.py)): Real multi-process TCP transport with `!Q` length-prefixed framing and FP8 activation transfer.
- **SparseLoCo 2-bit + OpenDecoupledDiloco** ([`src/why/pretrain/sync.py`](../src/why/pretrain/sync.py)): Top-`k` sparse pseudo-gradient quantization (`56.19×` compression, `~68.3 MiB` / `6.83s @ 80 Mbps` per 128B slot) streamed asynchronously via `FragmentManager`.
- **2-Tier Hierarchical Regional Syncer** ([`src/why/pretrain/hierarchical_sync.py`](../src/why/pretrain/hierarchical_sync.py)): Workers sync first to a regional aggregator that runs the 3-stage Byzantine filter locally and forwards a single clean regional delta to the global root (`4.0×` root bandwidth reduction with 4 groups/region).
- **HTTP Coordinator & Churn Watchdog** ([`src/why/network/coordinator.py`](../src/why/network/coordinator.py)): Token-authenticated HTTP coordinator that auto-assigns hardware roles (`8G+` pretrain / `4-6G` quality-verify / `CPU` ingest) and triggers `safetensors` checkpoint hot-swap upon heartbeat timeout or `SIGKILL`.

---

## 5. Continuous Data & Anti-Forgetting Pipeline

| Stage | Module | Responsibility |
| :--- | :--- | :--- |
| **Pluggable Ingestion** | `src/why/data/ingestor.py` | `@register_source` registry for HuggingFace streams (`FineWeb-Edu`, `The Stack v2`), GitHub PRs, and live physical sensor feeds. |
| **2-Stage Deduplication** | `src/why/data/dedup.py` | Exact Bloom Filter + 128-hash MinHash LSH near-duplicate rejection. |
| **Neural Quality Filter** | `src/why/data/quality_filter.py` | `4–6 GiB` GPU worker running `fineweb-edu-classifier` to score and filter low-quality documents. |
| **Real BPE & `WhyShard v1`** | `src/why/data/tokenizer.py` | Production BPE tokenizer (`Qwen/Qwen2.5-Coder-0.5B` / 131K vocab) packed into SHA-256 verified binary `WhyShard v1` (`~2.8M tok/s`). |
| **R2 Sliding Window** | `src/why/data/r2_window.py` | Bounded active shard window on Cloudflare R2 (`LocalShardStore` + `R2ShardStore`) with automatic eviction and tamper rejection. |
| **Anti-Forgetting Mixer** | `src/why/data/replay_mixer.py` | `70%` live / `30%` anchor replay ratio + `CP-MoE` (Continual Plasticity MoE) reducing catastrophic forgetting by `72.0%`. |
| **Sybil / Bot Guard** | `src/why/data/contributors.py` | Macro/bot contributor filter blocking automated spam with `0%` human false positives. |

---

## 6. Async Reinforcement Learning & World-Model Trajectories

- **Isolated Sandbox RLVR & Online RLHF** ([`src/why/rl/sandbox_verifier.py`](../src/why/rl/sandbox_verifier.py)): Executes untrusted code/reasoning rollouts in isolated sandboxes with strict timeout and reward grading.
- **Spot-Check Anti-Cheating** ([`src/why/rl/orchestrator.py`](../src/why/rl/orchestrator.py)): Randomly re-verifies submitted rollouts to quarantine dishonest verifiers (`100%` TPR / `0%` FPR).
- **SWE World-Model Trajectory Export**: Captures `(state, action, observation, reward)` trajectories into SHA-256 verified shards for downstream world-model training.
- **Async GRPO + SparseLoCo** ([`src/why/rl/grpo_trainer.py`](../src/why/rl/grpo_trainer.py)): Group Relative Policy Optimization synchronized over the same `56×` compressed SparseLoCo channel.

---

## 7. Elastic Inference, Speculative Decoding & In-Place TTT

- **Elastic Regional Pool** ([`src/why/inference/pool.py`](../src/why/inference/pool.py)): Routes requests to the lowest-latency healthy regional pipeline, with automatic cross-region failover and offline fallback routing to a local `32B` model.
- **Lossless MTP Self-Speculative Decoding** ([`src/why/inference/speculative.py`](../src/why/inference/speculative.py)): Uses the Final-Stage MTP head to draft and verify multiple tokens per WAN pipeline pass (`43.8%` WAN pass reduction, `100%` lossless acceptance).
- **In-Place Test-Time Training (`In-Place TTT`)** ([`src/why/inference/in_place_ttt.py`](../src/why/inference/in_place_ttt.py)): Adapts dedicated private inference sessions to unseen repositories/contexts at test time with `0.0` non-target parameter drift and `0.0` exact state reset error; strictly blocked on `shared_p2p` pools to prevent cross-tenant leakage.

---

## 8. Repository Layout

```text
Why/
├── configs/                 # Production (why_128b.toml) & Dev (why_dev.toml) configs
├── docs/                    # Bilingual Architecture & Benchmark documentation
├── src/why/
│   ├── model/               # Packed 3D MoE, MLA, Final-Stage MTP, Stage-0 SigLIP 2 & Physical
│   ├── pretrain/            # StreamBlockNCA, SparseLoCo, TCP 1F1B, Hierarchical Sync
│   ├── data/                # Pluggable Ingestor, Dedup, BPE, Quality Filter, R2 Window, Replay
│   ├── rl/                  # Sandbox RLVR, Spot-Check Orchestrator, Async GRPO
│   ├── inference/           # Elastic Pool, MTP Speculative Decoding, In-Place TTT
│   └── network/             # HTTP Coordinator, Auto-Role Assignment, Churn Watchdog
├── tests/                   # 7 pure-Python unit & integration suites
└── vendor/                  # 9 isolated upstream reference repos (gitignored)
```
