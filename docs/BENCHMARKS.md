# Why? Benchmarks & Empirical Evaluation

[English](./BENCHMARKS.md) | [한국어](./BENCHMARKS.ko.md)

This report presents empirical measurements for **Why?** (`Why-128B-A16B` architecture) evaluated on **NVIDIA Tesla T4 (15 GiB VRAM)** GPUs using a **69M-parameter reference configuration** (`configs/why_dev.toml`) that shares the exact same model, communication, and synchronization codepath as the 128B production configuration (`configs/why_128b.toml`).

---

## 1. Optimizer Memory & Convergence

To allow consumer `8 GiB` GPUs to participate in 128B-class pretraining, **Why?** uses **StreamBlockNCA** (a streaming Triton-kernel optimizer that eliminates full AdamW `m, v` momentum/variance buffers) as its default optimizer.

![Distributed Optimizer Benchmark](./assets/optimizer_benchmark.svg)

*Setup: 69M reference model, 4 distributed worker groups × 5 synchronization rounds × 10 local steps, 2-bit sparse pseudo-gradient synchronization (`SparseLoCo`), identical initial loss (`13.7386`).*

| Optimizer | Optimizer State Memory | Peak VRAM | Final Total Loss (Δ) | Wall-Clock Time |
| :--- | :---: | :---: | :---: | :---: |
| **StreamBlockNCA (Default)** (`lr=3e-3`) | **`1.05 MiB`** (`501×` smaller) | **`5.46 GiB`** | **`11.70` (`-2.04`)** | **`46.3 s`** (`1.14×` faster) |
| **AdamW** (`lr=3e-3`) | `526.37 MiB` | `5.72 GiB` | `12.33` (`-1.41`) | `52.9 s` |
| **Adafactor** (tuned `lr=0.05`) | `0.82 MiB` | `6.63 GiB` | `13.11` (`-0.62`) | `54.3 s` |

- **Key Result**: `StreamBlockNCA` shrinks optimizer state by **`501×`** compared to `AdamW` while achieving **`44.5%` deeper loss reduction** in the same number of distributed rounds, lowering the static VRAM footprint of a single `Why-128B-A16B` pipeline slot to **`4.50 GiB`**.

---

## 2. Mixture-of-Experts (MoE) Kernel Throughput

Replacing naive per-expert Python loops with TorchTitan-style **Packed 3D Tensor MoE** kernels (`w1_EFD`, `w2_EDF`, `w3_EFD`) removes host-side dispatch overhead:

![Packed 3D MoE Speedup](./assets/moe_kernel_speedup.svg)

| Expert Configuration | Python For-Loop | Packed 3D Tensor MoE | Speedup |
| :--- | :---: | :---: | :---: |
| 32 Experts (Top-4 Active) | `38.93 ms` | `5.48 ms` | **`7.10×`** |
| 64 Experts (Top-8 Active) | `72.15 ms` | `8.93 ms` | **`8.08×`** |

---

## 3. Distributed Systems, Data & Inference Benchmarks

All subsystems below were verified end-to-end on NVIDIA Tesla T4 GPUs:

| Subsystem | Metric | Measured Result |
| :--- | :--- | :--- |
| **WAN Gradient Compression** | 2-bit sparse pseudo-gradient sync (`SparseLoCo`) | **`56.19×`** compression (`~68.3 MiB` / `6.8 s @ 80 Mbps` per 128B slot) |
| **WAN Activation Transfer** | Inter-stage FP8 (`float8_e4m3fn`) quantization | **`0.50 MiB`** per micro-batch boundary |
| **Hierarchical Regional Sync** | 2-tier regional aggregation (3 regions × 4 groups) | **`4.0×`** global root bandwidth reduction |
| **Byzantine Fault Tolerance** | 3-stage filter (NaN/Inf, norm clip, pairwise cosine) | **`100%`** malicious update rejection / **`0%`** false positives |
| **Live Fault Recovery** | Mid-training process termination (`SIGKILL`) + `safetensors` reload | **`100%`** automatic hot-swap with continued convergence |
| **Binary Shard I/O** | Token pack + unpack + SHA-256 verification (200k tokens) | **`~2.8M tokens/s`** (`52–70 ms`) |
| **Continual Learning** | Catastrophic forgetting (`70/30` replay + Continual Plasticity MoE) | **`72.0%`** forgetting reduction vs. naive fine-tuning (`+11.66 → +3.27`) |
| **Data Quality & Spam Guard** | Exact Bloom + MinHash LSH dedup, neural quality filter, bot filter | **`100%`** automated bot blocking / **`0%`** human false positives |
| **Async RL Verification** | Isolated sandbox execution + random Spot-Check auditing | **`100%`** dishonest verifier quarantine / **`0%`** honest false positives |
| **Lossless Speculative Decoding** | Multi-Token Prediction (MTP) self-speculative decoding over WAN | **`43.8%`** fewer WAN pipeline passes (`100%` lossless acceptance) |
| **Test-Time Adaptation** | In-Place Test-Time Training (`In-Place TTT`) on private sessions | **`0.0`** non-target drift, **`0.0`** reset error, blocked on shared pools |
| **Stage-0 Multimodal Isolation** | `SigLIP 2` dynamic-resolution vision + 8-ch physical time-series | **`0`** multimodal parameters on downstream pipeline stages (`1..N-1`) |

---

## 4. `Why-128B-A16B` Training Time Projections

Based on `16B` active parameters per token (`96 GFLOPs/token`), conservative **`35%` effective GPU utilization** (accounting for WAN 1F1B pipeline bubbles, FP8 quantization, and `< 5%` `SparseLoCo` sync overhead):

![Training Time Projection](./assets/training_time_projection.svg)

| Participating GPUs | GPU Tier | Daily Throughput | `1T` Tokens (Base MVP) | `5T` Tokens (Production) |
| :--- | :--- | :---: | :---: | :---: |
| **640 GPUs** (10 replicas) | `8–16 GiB` Consumer (`30 TFLOPS` eff.) | `17.3B tok/day` | **58.0 days** | 289 days |
| **3,200 GPUs** (50 replicas) | `8–16 GiB` Consumer (`30 TFLOPS` eff.) | `86.4B tok/day` | **11.6 days** | **58.0 days** |
| **6,400 GPUs** (100 replicas) | `8–16 GiB` Consumer (`30 TFLOPS` eff.) | `172.8B tok/day` | **5.8 days** | **29.0 days** |
| **3,200 GPUs** (50 replicas) | High-End (`100 TFLOPS` eff.) | `288.0B tok/day` | **3.5 days** | **17.4 days** |
