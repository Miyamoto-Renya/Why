# Why? — 탄력적 비허가 P2P 128B MoE (16B 활성) VLM & SWE 프레임워크

<p align="center">
  <a href="./README.md">English</a> | <b>한국어</b>
</p>

**Why?**는 가정용 인터넷(`>= 80 Mbps`)으로 연결된 전 세계 이기종 소비자용 GPU(`>= 8 GiB` NVIDIA CUDA 및 AMD ROCm)를 기종·인원수 제약 없이 탄력적으로 묶어, **총 128.7B / 활성 15.9B Sparse MoE + MLA + MTP + 멀티모달(VLM·물리)** 파운데이션 모델을 분산 사전학습·강화학습·추론하기 위한 오픈소스 프레임워크입니다.

---

## 핵심 아키텍처 및 설계 요약

| 구성 요소 | 확정 스펙 |
| :--- | :--- |
| **언어 백본** | DeepSeek-V3 스타일 **Packed 3D Sparse MoE** (총 `128.73B` / 활성 `15.90B`, `64`레이어, `128` Routed + `2` Shared Expert, Aux-loss-free 밸런싱) + **MLA** (`kv_lora_rank=512`) + **최종 스테이지 MTP** (`1` depth) |
| **멀티모달 앞단 (Stage 0 전용)** | **`SigLIP 2`** (`SO400M`, AnyRes 동적 해상도 타일링) + **`PhysicalPatchEncoder`** (1D Conv 다채널 시계열) — Stage 0 단독 격리 (Stage 1~63 VRAM 부담 `0 B`) |
| **메인 옵티마이저** | **`StreamBlockNCA-Zero(k2)`** (CUDA + ROCm 공용 JIT Triton, `~0.014 B/param` 영구 상태, Philox-4x32-10 비트 단위 BF16 Stochastic Rounding, 역전파 스트리밍 그래디언트 즉시 해제) — **8 GiB+ GPU 네이티브 사전학습 해금** |
| **WAN 사전학습 동기화** | WAN Expert All-to-All 원천 금지 (논리 슬롯당 MoE 1레이어 통째 적재) · **1-byte FP8** TCP 1F1B 파이프라인 · **`OpenDecoupledDiloco`** 비동기 쿼럼 + **`SparseLoCo`** 2-bit 압축(`~55×`) · **2단 계층 리전 Syncer** · 3단 **Byzantine 방어** |
| **데이터 · 지속 학습** | 플러그인형 `DataSourceConnector` 레지스트리(`hf_stream`, `github_pr`, `web_rss`, `physical_series`) · **Exact Bloom + MinHash LSH** 중복제거 · 신경망 품질 분류기 · 실전 BPE 토크나이저 · **`WhyShard v1`**(`~2.8M tok/s`) · **Cloudflare R2 슬라이딩 윈도우** · **70/30 리플레이 + `CP-MoE`** |
| **비동기 RL · 월드 모델** | 3단 분리 Rollout / Orchestrator / Trainer (**GRPO + SparseLoCo**) · 격리 코딩 샌드박스 (**RLVR + Online RLHF**) · **Spot-Check 부정행위 차단** · SWE `(state, action, next_state)` 궤적 자동 축적 |
| **분산 추론 · 보안** | 인접 지역 이기종 GPU VRAM 비례 동적 레이어 배치 및 장애 자동 우회 · **MTP 무손실 자체 추측 디코딩** · 기밀 작업용 **32B 오프라인 증류 모드** + **`In-Place TTT`** (Shared Expert Fast Weights, 공용 P2P 배치 자동 차단) |

---

## 실물 검증 하이라이트 (Colab Tesla T4 GPU — 24/24 관문 통과)

상세 실험 수치와 검증 방법론은 **[docs/BENCHMARKS.ko.md](./docs/BENCHMARKS.ko.md)** ([English](./docs/BENCHMARKS.md))에 정리되어 있습니다.

- **Packed 3D MoE 가속:** 기존 Python 루프 대비 **`7.10×`** (`E=32, K=4`) 및 **`8.08×`** (`E=64, K=8`) 속도 향상.
- **`StreamBlockNCA-Zero(k2)` vs `AdamW` vs `Adafactor`:** 옵티마이저 상태 **`501×`** 절감(`1.05 MiB` vs `526.37 MiB`), `AdamW` 대비 **`+44.5%`** 더 깊은 Loss 수렴(`11.7007` vs `12.3282`), Warm 실행 **`1.14×`** 가속.
- **WAN 대역폭 · Byzantine 방어:** `SparseLoCo` 2-bit **`56.19×`** 압축(128B 1슬롯 80 Mbps 기준 `~6.83초 / 500스텝`), 악성 공격 **`100%`** 차단(정상 오탐 `0%`), 2단 계층 리전 Syncer로 루트 수신 대역폭 **`4.0×`** 절감.
- **OS 레벨 장애 내성:** 실행 중인 TCP 파이프라인 프로세스에 실제 **`SIGKILL` (`kill -9`)** 주입 후 `safetensors` 핫스왑으로 무중단 수렴 (`Loss: 13.78 → 0.0485 → [kill -9] → 0.0014`).
- **지속 학습 · 추론:** `70/30 리플레이 + CP-MoE`로 치명적 망각 **`72.0%`** 감소 · 무손실 MTP 추측 디코딩으로 WAN 왕복 **`43.8%`** 절감 · `In-Place TTT` 원복 오차 **`0.0`**.

---

## 저장소 구조

```text
Why/
├── README.md                 # 프로젝트 안내 (영문)
├── README.ko.md              # 프로젝트 안내 (국문)
├── pyproject.toml            # 패키지 정의 (`why-model`)
├── .gitignore                # vendor/, 캐시, .env, 체크포인트, 샤드 제외
├── configs/
│   ├── why_128b.toml         # 실전 Why-128B-A16B 단일 진실 공급원 스펙
│   └── why_dev.toml          # 로컬/Colab 검증용 동일 스키마 축소 스펙
├── docs/
│   ├── ARCHITECTURE.md       # 공식 시스템 아키텍처 및 불변 규약 (영문)
│   ├── ARCHITECTURE.ko.md    # 공식 시스템 아키텍처 및 불변 규약 (국문)
│   ├── BENCHMARKS.md         # 통합 실물 검증 및 벤치마크 리포트 (영문)
│   └── BENCHMARKS.ko.md      # 통합 실물 검증 및 벤치마크 리포트 (국문)
├── src/why/
│   ├── config.py             # TOML 로더, 불변 규약 런타임 가드, 벤더 레지스트리
│   ├── cli.py                # 통합 CLI (`why verify|pretrain|data|rl|serve|worker`)
│   ├── launchers.py          # 외부 데몬/CLI 네이티브 설정 생성기 (agora, prime-rl, kalavai, pooled)
│   ├── worker.py             # 기기 사양 자동 감지 역할 배정 워커 (8G+ / 4-6G / CPU)
│   ├── model/                # LogicalSlot MoE+MLA+MTP (`slots.py`) & SigLIP 2 / 물리 (`multimodal.py`)
│   ├── pretrain/             # StreamBlockNCA JIT Triton, SparseLoCo, TCP 1F1B, 2단 계층 Syncer
│   ├── data/                 # 중복제거, 실전 BPE, 품질필터, 플러그인 수집기, WhyShard/R2, 리플레이
│   ├── rl/                   # 격리 샌드박스, Online RLHF, Spot-check 오케스트레이터, GRPO
│   ├── inference/            # 탄력 지역 추론 풀, MTP 추측 디코딩, In-Place TTT
│   └── network/              # HTTP 코디네이터 서버, 인증, 하트비트 이탈 워치독
├── tests/                    # 로컬 7종 단위·통합 테스트
└── vendor/                   # 외부 업스트림 오픈소스 9개 격리 (원본 .git 보존)
    ├── pretrain/             # agora, OpenDecoupledDiloco, SparseLoCo, stream-block-nca, torchtitan
    ├── rl/                   # prime-rl, verifiers
    └── inference/            # kalavai-client, pooled
```

---

## 빠른 시작

```bash
# 1. Phase 0 불변 규약 및 9개 벤더 저장소 연동 검증
PYTHONPATH=src python3 -m why.cli verify --config configs/why_128b.toml

# 2. 로컬 하드웨어 프로브 및 자동 P2P 역할 확인
PYTHONPATH=src python3 -m why.cli worker --probe

# 3. 로컬 7종 단위·통합 테스트 전체 실행
for t in tests/test_*.py; do python3 "$t" || exit 1; done
```

---

## 문서 안내

- **시스템 아키텍처 및 불변 규약:** [docs/ARCHITECTURE.ko.md](./docs/ARCHITECTURE.ko.md) | [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- **통합 실물 벤치마크 및 검증 리포트:** [docs/BENCHMARKS.ko.md](./docs/BENCHMARKS.ko.md) | [docs/BENCHMARKS.md](./docs/BENCHMARKS.md)
