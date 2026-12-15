# Why? 시스템 아키텍처

[English](./ARCHITECTURE.md) | [한국어](./ARCHITECTURE.ko.md)

이 문서는 하드웨어·규모에 구애받지 않는 무허가(Permissionless) P2P 분산 AI 사전학습·강화학습·추론 프레임워크 **Why?** (`Why-128B-A16B`)의 전체 아키텍처를 기술합니다.

---

## 1. 핵심 설계 원칙

1. **하드웨어 비종속 참여 (Hardware-Agnostic)**: 특정 GPU 모델을 가정하지 않습니다. `8 GiB` 이상의 VRAM을 가진 모든 소비자·데이터센터 GPU는 사전학습(파이프라인 슬롯 1개)에 참여할 수 있으며, `4–6 GiB` GPU는 데이터 품질 평가 및 샌드박스 검증 노드로, CPU 전용 노드는 중복 제거·토크나이징·데이터 수집 노드로 자동 배정됩니다.
2. **규모 비종속 탄력성 (Scale-Agnostic)**: 고정된 클러스터 크기를 가정하지 않습니다. 2계층 지역 계층적 동기화(Hierarchical Regional Syncer)와 동적 슬롯 배치를 통해 소수의 로컬 노드부터 글로벌 P2P 스웜까지 연속적으로 확장됩니다.
3. **WAN 우선 통신 설계 (WAN-First)**: 비대칭 가정용 인터넷(`업로드 <= 80 Mbps`) 환경을 기준으로 FP8 활성화 양자화, `SparseLoCo` 2-bit 희소 의사-그래디언트(`~56×` 압축), `OpenDecoupledDiloco` 비동기 프래그먼트 스트리밍을 적용했습니다.
4. **옵티마이저 상태 제로화**: `StreamBlockNCA-Zero(k2)`를 메인 옵티마이저로 채택하여 옵티마이저 상태 메모리를 AdamW 대비 `501×` 절감(`Why-Dev` 기준 `1.05 MiB` vs. `526.37 MiB`)함으로써 `8 GiB` GPU에서도 128B급 사전학습(정적 슬롯 점유 `4.50 GiB`)이 가능합니다.
5. **비잔틴 및 이탈(Churn) 내성**: 모든 집계 경계에 3단계 비잔틴 필터(NaN/Inf 차단, 노름 클리핑, 쌍별 코사인 이상치 제거)를 적용하고, 실제 OS `SIGKILL` 이탈 상황에서도 `safetensors` 체크포인트 기반 무중단 핫스왑을 지원합니다.

---

## 2. 전체 시스템 토폴로지

```mermaid
flowchart TB
    subgraph Ingestion["실시간 데이터 & 물리 감각 파이프라인 (CPU / 4-6 GiB GPU)"]
        SRC["플러거블 DataSourceConnector\n(FineWeb-Edu, Stack v2, 센서, 스트림)"]
        DEDUP["2단계 중복 제거\n(Exact Bloom + 128-Hash MinHash LSH)"]
        QUAL["신경망 품질 분류기\n(4-6 GiB GPU 워커)"]
        TOK["실전 BPE 토크나이저\n(131K Vocab -> WhyShard v1)"]
        R2["Cloudflare R2 슬라이딩 윈도우\n(Zero-Egress, SHA-256 무결성 검증)"]
        SRC --> DEDUP --> QUAL --> TOK --> R2
    end

    subgraph Pretrain["탄력적 P2P 사전학습 스웜 (>= 8 GiB GPU)"]
        COORD["HTTP 코디네이터\n(인증, 자동 역할 배정, 하트비트 감시)"]
        P0["Stage 0 슬롯\n(SigLIP 2 AnyRes + PhysicalPatch + Embed + L0..L1)"]
        P1["Stage 1..62 슬롯\n(Packed 3D MoE + MLA, 슬롯당 2레이어)"]
        P63["Stage 63 슬롯\n(L62..L63 + Final-Stage MTP + LM Head)"]
        R2 -->|"70/30 리플레이 + CP-MoE"| P0
        P0 -->|"FP8 TCP 1F1B"| P1 -->|"FP8 TCP 1F1B"| P63
        COORD -.->|"하트비트 & 핫스왑"| P0
        COORD -.->|"하트비트 & 핫스왑"| P1
        COORD -.->|"하트비트 & 핫스왑"| P63
    end

    subgraph Sync["2계층 지역 동기화 (SparseLoCo 2-bit)"]
        REG["지역 집계기 (Regional Aggregator)\n(3단계 비잔틴 필터 로컬 실행)"]
        ROOT["글로벌 루트 / 정족수 병합\n(OpenDecoupledDiloco 프래그먼트)"]
        P0 & P1 & P63 -->|"56x 압축 Δθ"| REG -->|"루트 대역폭 4x 절감"| ROOT
    end

    subgraph PostTrain["비동기 RL & 탄력적 추론"]
        RL["비동기 GRPO + 샌드박스 RLVR\n+ Spot-Check + SWE 월드 모델"]
        INF["지역 탄력 추론 풀\n+ 무손실 MTP 투기적 디코딩 + In-Place TTT"]
        ROOT --> RL
        ROOT --> INF
    end
```

---

## 3. 모델 아키텍처 (`Why-128B-A16B`)

프로덕션 설정([`configs/why_128b.toml`](../configs/why_128b.toml))과 개발·검증 설정([`configs/why_dev.toml`](../configs/why_dev.toml))이 111개의 동일한 스키마 키를 공유합니다.

| 구성 요소 | `Why-128B-A16B` 사양 | 구현 모듈 |
| :--- | :--- | :--- |
| **전체 / 활성 파라미터** | 전체 `~128B` / 토큰당 활성 `~16B` | `src/why/model/slots.py` |
| **레이어 & 파이프라인 슬롯** | `64`개 Transformer 레이어를 `32` 또는 `64`개 탄력 슬롯으로 분할 (`slot_static_vram_gib = 4.50`) | `PipelineSlot` |
| **어텐션** | Multi-Head Latent Attention (MLA, `kv_lora_rank = 512`) | `MLAAttention` |
| **MoE FFN** | TorchTitan 방식 Packed 3D Tensor MoE (`w1_EFD`, `w2_EDF`, `w3_EFD`, `E=64, K=8`) | `PackedMoE` (기존 Python 루프 대비 `8.08×` 가속) |
| **예측 헤드** | Final-Stage Multi-Token Prediction (MTP, depth `k=1` / `k=2`) | `FinalStageMTP` |
| **멀티모달 프론트엔드** | **Stage 0 전용** (Stage `1..N-1`은 멀티모달 파라미터 `0`): `SigLIP 2` AnyRes 비전 + `PhysicalPatchEncoder` 시계열 | `src/why/model/multimodal.py` |
| **WAN 경계 양자화** | 스테이지 간 활성화·그래디언트 FP8 (`float8_e4m3fn`) 동적 스케일 양자화 | `fp8_quantize` / `fp8_dequantize` |

### Stage-0 전용 멀티모달 격리
후속 파이프라인 슬롯의 메모리와 연산을 균일하게 유지하기 위해, 모든 비전(`google/siglip2-base-patch16-224` 동적 AnyRes 타일링) 및 물리 센서(`PhysicalPatchEncoder` 다채널 연속 시계열) 인코더는 **Stage 0에만** 배치됩니다. Stage 1 이후의 모든 노드는 균일한 `[B, T, D]` 히든 텐서만 처리합니다.

---

## 4. 최적화 및 분산 사전학습

### 4.1 `StreamBlockNCA-Zero(k2)` 메인 옵티마이저
- **모듈**: [`src/why/pretrain/stream_block_nca.py`](../src/why/pretrain/stream_block_nca.py)
- **커널 엔진**: `vendor/pretrain/stream-block-nca/triton_kernels/`의 18개 Triton 커널을 직접 JIT 로드하며, 런타임 `libdevice` 심(shim)을 통해 CUDA와 ROCm을 모두 지원합니다.
- **메모리 & 수렴성**: AdamW의 `m, v` 상태 버퍼를 제거하여 옵티마이저 상태를 `501×` 절감(`Why-Dev` 기준 `1.05 MiB` vs. `526.37 MiB`)하면서도, 동일 조건 분산 학습에서 AdamW 대비 `44.5%` 더 깊은 손실 감소를 달성했습니다.

### 4.2 WAN 친화 P2P 파이프라인 & 동기화
- **TCP 1F1B 파이프라인** ([`src/why/pretrain/tcp_transport.py`](../src/why/pretrain/tcp_transport.py), [`src/why/pretrain/p2p_pipeline.py`](../src/why/pretrain/p2p_pipeline.py)): `!Q` 길이 프리픽스 프레이밍과 FP8 활성화 전송을 사용하는 실제 멀티프로세스 TCP 파이프라인입니다.
- **SparseLoCo 2-bit + OpenDecoupledDiloco** ([`src/why/pretrain/sync.py`](../src/why/pretrain/sync.py)): Top-`k` 희소 의사-그래디언트 양자화(`56.19×` 압축, 128B 슬롯당 `~68.3 MiB` / `80 Mbps` 기준 `6.83초`)와 `FragmentManager` 비동기 스트리밍을 결합했습니다.
- **2계층 지역 계층적 동기화** ([`src/why/pretrain/hierarchical_sync.py`](../src/why/pretrain/hierarchical_sync.py)): 각 워커가 지역 집계기에 먼저 동기화하여 3단계 비잔틴 필터를 로컬에서 수행한 뒤, 정제된 지역 델타 1개만 글로벌 루트로 전송합니다(지역당 4그룹 기준 루트 대역폭 `4.0×` 절감).
- **HTTP 코디네이터 & 이탈 감시자** ([`src/why/network/coordinator.py`](../src/why/network/coordinator.py)): 토큰 인증 기반 HTTP 코디네이터가 하드웨어 스펙(`8G+` 사전학습 / `4-6G` 품질·검증 / `CPU` 수집)에 따라 역할을 자동 배정하고, 하트비트 타임아웃이나 `SIGKILL` 발생 시 `safetensors` 체크포인트로 즉시 핫스왑합니다.

---

## 5. 실시간 데이터 & 망각 방지 파이프라인

| 단계 | 모듈 | 역할 |
| :--- | :--- | :--- |
| **플러거블 수집기** | `src/why/data/ingestor.py` | `@register_source` 레지스트리로 HuggingFace 스트림(`FineWeb-Edu`, `The Stack v2`), GitHub PR, 물리 센서 피드를 자유롭게 연결 |
| **2단계 중복 제거** | `src/why/data/dedup.py` | Exact Bloom Filter + 128-Hash MinHash LSH 유사 중복 문서 제거 |
| **신경망 품질 필터** | `src/why/data/quality_filter.py` | `4–6 GiB` GPU 워커가 `fineweb-edu-classifier`로 문서 품질을 채점하고 저품질 문서 차단 |
| **실전 BPE & `WhyShard v1`** | `src/why/data/tokenizer.py` | 실전 BPE 토크나이저(`Qwen/Qwen2.5-Coder-0.5B` / 131K)로 SHA-256 검증 바이너리 `WhyShard v1` 패킹(`~2.8M tok/s`) |
| **R2 슬라이딩 윈도우** | `src/why/data/r2_window.py` | Cloudflare R2 상의 제한된 활성 샤드 윈도우(`LocalShardStore` + `R2ShardStore`), 자동 만료 및 변조 차단 |
| **망각 방지 믹서** | `src/why/data/replay_mixer.py` | `70%` 실시간 / `30%` 앵커 리플레이 비율 + `CP-MoE`로 파국적 망각 `72.0%` 감소 |
| **시빌 / 봇 방어** | `src/why/data/contributors.py` | 자동화 매크로·봇 기여자를 `0%` 인간 오탐으로 차단 |

---

## 6. 비동기 강화학습 & 월드 모델 궤적

- **격리 샌드박스 RLVR & 온라인 RLHF** ([`src/why/rl/sandbox_verifier.py`](../src/why/rl/sandbox_verifier.py)): 신뢰할 수 없는 코드·추론 롤아웃을 격리된 샌드박스에서 타임아웃과 함께 실행·채점합니다.
- **Spot-Check 부정행위 방지** ([`src/why/rl/orchestrator.py`](../src/why/rl/orchestrator.py)): 제출된 롤아웃을 무작위 재검증하여 악성 검증자를 격리합니다(`100%` 탐지 / `0%` 오탐).
- **SWE 월드 모델 궤적 추출**: `(상태, 행동, 관측, 보상)` 궤적을 SHA-256 검증 샤드로 저장하여 월드 모델 학습에 재사용합니다.
- **비동기 GRPO + SparseLoCo** ([`src/why/rl/grpo_trainer.py`](../src/why/rl/grpo_trainer.py)): Group Relative Policy Optimization 업데이트를 동일한 `56×` 압축 SparseLoCo 채널로 동기화합니다.

---

## 7. 탄력적 추론, 투기적 디코딩 & In-Place TTT

- **지역 탄력 추론 풀** ([`src/why/inference/pool.py`](../src/why/inference/pool.py)): 가장 지연 시간이 낮은 정상 지역 파이프라인으로 요청을 라우팅하며, 장애 시 타 지역 자동 페일오버 및 오프라인 `32B` 로컬 폴백을 지원합니다.
- **무손실 MTP 자가 투기적 디코딩** ([`src/why/inference/speculative.py`](../src/why/inference/speculative.py)): Final-Stage MTP 헤드로 WAN 파이프라인 1회 통과당 다중 토큰을 초안·검증하여 WAN 왕복 횟수를 `43.8%` 절감(`100%` 무손실 수락)합니다.
- **In-Place Test-Time Training (`In-Place TTT`)** ([`src/why/inference/in_place_ttt.py`](../src/why/inference/in_place_ttt.py)): 전용 프라이빗 추론 세션에서 미지의 저장소·컨텍스트에 즉시 적응하며, 비대상 파라미터 오차 `0.0` 및 세션 종료 시 완전 초기화 오차 `0.0`을 보장합니다(`shared_p2p` 풀에서는 테넌트 간 오염 방지를 위해 원천 차단).

---

## 8. 저장소 구조

```text
Why/
├── configs/                 # 프로덕션 (why_128b.toml) & 개발 (why_dev.toml) 설정
├── docs/                    # 영문/국문 아키텍처 및 벤치마크 문서
├── src/why/
│   ├── model/               # Packed 3D MoE, MLA, Final-Stage MTP, Stage-0 SigLIP 2 & 물리 인코더
│   ├── pretrain/            # StreamBlockNCA, SparseLoCo, TCP 1F1B, 2계층 지역 동기화
│   ├── data/                # 플러거블 수집기, 중복 제거, BPE, 품질 필터, R2 윈도우, 리플레이
│   ├── rl/                  # 샌드박스 RLVR, Spot-Check 오케스트레이터, 비동기 GRPO
│   ├── inference/           # 탄력 추론 풀, MTP 투기적 디코딩, In-Place TTT
│   └── network/             # HTTP 코디네이터, 자동 역할 배정, 이탈 감시자
├── tests/                   # 7종 순수 Python 단위·통합 테스트 스위트
└── vendor/                  # 9개 업스트림 참조 저장소 격리 디렉토리 (.gitignore 처리)
```
