# Why? Empirical Benchmarks & Verification Report

[English](./BENCHMARKS.md) | [한국어](./BENCHMARKS.ko.md)

All results below were empirically measured on **Google Colab NVIDIA Tesla T4 (15 GiB VRAM)** and local CPU test suites using `Why-Dev` (`68.99M` parameters, identical 111-key schema to `Why-128B-A16B`). Every phase gate passed **24 / 24** (`100%`).

---

## 1. Executive Summary

| Verification Suite | Environment | Gates | Key Verified Result |
| :--- | :--- | :---: | :--- |
| **Packed 3D MoE Kernel** | Colab T4 | PASS | `8.08×` forward+backward speedup (`E=64, K=8`: `72.15 ms → 8.93 ms`) |
| **Optimizer 3-Way A/B** | Colab T4 | PASS | `StreamBlockNCA-Zero(k2)`: `501×` smaller opt state, `+44.5%` deeper loss drop vs. AdamW |
| **Phase 1: Elastic Pretraining** | Colab T4 | 4 / 4 | `56.19×` SparseLoCo 2-bit, `100%` Byzantine TPR / `0%` FPR, `2/2` `safetensors` hot-swap |
| **Phase 2: Live Data & Replay** | Colab T4 | 4 / 4 | `72.0%` catastrophic forgetting reduction (`70/30` + `CP-MoE`), `~2.8M tok/s` `WhyShard v1` |
| **Phase 3: Async RL & World Model** | Colab T4 | 4 / 4 | Sandbox RLVR+RLHF, `100%` Spot-Check cheater quarantine, `56.57×` GRPO sync |
| **Phase 4: Inference & In-Place TTT** | Colab T4 | 4 / 4 | `43.8%` WAN pass reduction (lossless MTP), `0.0` `In-Place TTT` reset drift |
| **Phase 5: Real Data & Multimodal** | Colab T4 | 4 / 4 | Live `FineWeb-Edu` + `Qwen2.5` BPE + `SigLIP 2` (`94.49M`) AnyRes + Physical Series |
| **Phase 6: Live Network & SIGKILL** | Colab T4 | 4 / 4 | Real 4-process TCP 1F1B, live OS `SIGKILL(-9)` hot-swap, `4.0×` hierarchical root BW cut |
| **Post-NCA Full Regression** | Colab T4 | 16 / 16 | Phases 1–4 re-verified end-to-end with `StreamBlockNCA-Zero(k2)` as main optimizer |
| **Local Unit & Integration Suites** | Local CPU | 7 / 7 | All `tests/test_*.py` suites pass `100%` |

---

## 2. Core Kernel & Optimizer Benchmarks

### 2.1 Packed 3D Tensor MoE vs. Legacy Python Loop (Colab T4)

| Configuration | Legacy Python For-Loop | Packed 3D Tensor (`w1_EFD`/`w2_EDF`/`w3_EFD`) | Speedup |
| :--- | :---: | :---: | :---: |
| `E=32, K=4` | `38.93 ms` | `5.48 ms` | **`7.10×`** |
| `E=64, K=8` | `72.15 ms` | `8.93 ms` | **`8.08×`** |

### 2.2 3-Way Optimizer A/B (`Why-Dev` 68.99M, 4 Groups × 5 Rounds × 10 Steps)

All three runs started from the exact same initial total loss (`13.7386`) under identical distributed SparseLoCo 2-bit synchronization.

| Optimizer | Opt State Size | Peak VRAM | Quorum Merges | Final Total Loss (Δ) | Main Loss | MTP Loss | Warm Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`StreamBlockNCA-Zero(k2)`** (`lr=3e-3`) | **`1.05 MiB`** (`501×` smaller) | **`5.457 GiB`** | `18 / 20` | **`11.7007` (`-2.038`)** | **`8.9049`** | **`9.3194`** | **`46.30 s`** (`1.14×` faster) |
| `AdamW` (`lr=3e-3`) | `526.37 MiB` | `5.722 GiB` | `18 / 20` | `12.3282` (`-1.410`) | `9.3548` | `9.9112` | `52.89 s` |
| `Adafactor` (best tuned `lr=0.05`) | `0.82 MiB` | `6.630 GiB` | `11 / 20` | `13.1142` (`-0.624`) | `9.9670` | `10.4906` | `54.33 s` |

> `StreamBlockNCA-Zero(k2)` achieved **`+44.5%` deeper loss reduction** than `AdamW` while reducing optimizer state memory by **`501×`**, enabling `Why-128B-A16B` pretraining on `8 GiB` GPUs (`4.50 GiB` static slot footprint).

---

## 3. Phase-by-Phase GPU Verification Gates (Colab T4)

### Phase 1 — Elastic Pretraining, SparseLoCo & Byzantine Defense
- **Setup**: 5 worker groups × 4 distributed rounds.
- **Convergence**: Total Loss `13.698 → 12.220` (Main `10.523 → 9.358`, MTP `10.583 → 9.538`).
- **WAN Efficiency**: FP8 inter-stage activation `524,292 B` (`0.50 MiB`); SparseLoCo 2-bit **`56.19×`** compression (`~68.3 MiB` / `6.83 s @ 80 Mbps` per 128B slot).
- **Resilience**: Byzantine filter **`16 / 16` (`100%` TPR, `0%` FPR)**; Churn `2 / 2` `safetensors` hot-swap; `16 / 16` quorum merges.

### Phase 2 — Continuous Data Window, Anti-Forgetting & Bot Guard
- **Runtime / Peak VRAM**: `24.23 s` / `3.649 GiB`.
- **R2 Sliding Window**: `12` shards rotated through `window=4` (`max_concurrent=4`, `evicted=8`, SHA-256 tamper rejected).
- **Serialization**: `WhyShard v1` 200k tokens pack + unpack + SHA-256 in `~52–70 ms` (**`~2.8M tok/s`**).
- **Bot Defense**: `4 / 4` automated macro bots blocked (`0%` human false positive).
- **Continual Learning A/B**:
  - Naive fine-tuning forgetting delta: `+11.6626`
  - **Why? (`70/30` Replay + `CP-MoE`)** forgetting delta: **`+3.2685`** (**`72.0%` forgetting reduction**; Live Loss `21.1349 → 12.8633`).

### Phase 3 — Async GRPO, Sandbox RLVR & SWE World-Model Trajectories
- **Runtime / Peak VRAM**: `9.21 s` / `1.762 GiB`.
- **Sandbox RLVR + Online RLHF**: Graded rewards `1.0000` (correct) vs. `0.0786` (buggy) vs. `0.0436` (timeout).
- **Spot-Check Anti-Cheating**: **`100%`** dishonest verifier quarantine (`0%` honest false positive).
- **World-Model Export**: `3` SWE trajectories packed into SHA-256 verified shard (`999 B`).
- **GRPO Convergence**: 12 steps improved log-probability `-10.5633 → -5.7243`, preference margin `+0.1192 → +7.3995`, SparseLoCo sync **`56.57×`**.

### Phase 4 — Elastic Inference, Lossless MTP Speculative Decoding & In-Place TTT
- **Runtime / Peak VRAM**: `12.42 s` / `1.297 GiB`.
- **Regional Pool & Failover**: 64-layer elastic regional pool with automatic failover (`sg-48g`) and local `32B` offline fallback.
- **Lossless MTP Self-Speculative Decoding**: WAN pipeline passes reduced `16 → 9` (**`43.8%` reduction**), `7 / 7` (`100%`) lossless acceptance, `1.78` tokens/pass.
- **In-Place TTT**: Strictly blocked on `shared_p2p` pools; on dedicated sessions, unseen repo loss dropped `19.6690 → 16.1942` with **`0.0`** non-target parameter drift and **`0.0`** exact state reset error.

### Phase 5 — Real Data Ingestion, BPE & Stage-0 SigLIP 2 Multimodal
- **Runtime / Peak VRAM**: `17.06 s` / `1.142 GiB`.
- **2-Stage Dedup**: Exact Bloom + 128-hash MinHash LSH (`jaccard=0.83` near-duplicate caught).
- **Live HuggingFace Pipeline**: `HuggingFaceFW/fineweb-edu` stream → `Qwen/Qwen2.5-Coder-0.5B` BPE + `fineweb-edu-classifier` (`18` docs → `4` shards, `3,908` BPE tokens).
- **Stage-0 Multimodal**: Real `hf:google/siglip2-base-patch16-224` (`94.49M` params) + `448×448` AnyRes + 8-channel physical time-series trained with `StreamBlockNCA-Zero(k2)` (`13.8202 → 2.5700`); Stages `1–3` verified to carry **`0`** multimodal parameters.

### Phase 6 — Live HTTP Coordinator, Real Multi-Process TCP 1F1B & `SIGKILL` Hot-Swap
- **Runtime**: `53.74 s`.
- **HTTP Coordinator**: Enforced `401` token auth, auto-assigned `8G / 6G / CPU` hardware roles, and executed heartbeat churn hot-swap.
- **Real 4-Process TCP 1F1B**: `1.57 MB` wire transfer across 4 independent OS processes; loss `13.7780 → 0.0485`.
- **Live OS `SIGKILL(-9)` Recovery**: Killed Stage 1 (`PID 679`) mid-training; replacement worker (`PID 767`) booted from `slot_1.safetensors` and continued convergence (`0.0244 → 0.0014`).
- **2-Tier Regional Syncer**: 3 regions × 4 groups = 12 workers; `3 / 3` Byzantine workers rejected locally at regional aggregators with **`4.0×` root bandwidth reduction**.

---

## 4. Post-`StreamBlockNCA-Zero(k2)` Full Regression (Colab T4)

After promoting `StreamBlockNCA-Zero(k2)` to the default optimizer across `configs/why_128b.toml` and `configs/why_dev.toml`, all 4 core phases were re-executed end-to-end:

| Suite | Runtime (T4) | Gates Passed | Status |
| :--- | :---: | :---: | :---: |
| Phase 1 (cold Triton JIT) | `73.40 s` | `4 / 4` | **PASS** |
| Phase 2 | `12.79 s` | `4 / 4` | **PASS** |
| Phase 3 | `4.97 s` | `4 / 4` | **PASS** |
| Phase 4 | `4.43 s` | `4 / 4` | **PASS** |
| **Total** | — | **`16 / 16`** | **100% PASS** |
