# 06 — Decision Model Serving: 연산, 메모리, 정책

[목차](README.md) · [다음](07-labs.md)

## 1. 제거하는 연산과 남는 연산

dense Transformer에서 활성 선형 가중치 수를 P_act라 두고 multiply-add=2 FLOPs로 세면 토큰당 선형 연산은 약 2P_act다. embedding lookup, attention score/value, normalization 등은 별도로 계산한다. MoE에서는 shared expert, router, 실제 활성 expert, attention projection을 구분한다.

causal full attention의 QK^T 및 AV, 유효 삼각형만 연산한다는 이상적 가정에서 L layer, Q head H_q, head dim d_h, T tokens이면

```math
F_{\mathrm{attn}}\approx 2LH_q d_h T(T+1)
```

QK와 AV 각각 valid pair당 2d_h FLOPs. kernel이 실제 수행하는 padding/tiling, bidirectional attention, GQA의 memory traffic, hybrid/recurrent 구조에 따라 달라진다.

```math
F_{\mathrm{prefill}}\approx 2P_{\mathrm{act}}T+F_{\mathrm{attn}}
```

9B 모든 파라미터가 선형 활성 가중치라고 단순 가정하고 T=2048이면 선형 비용 약 36.864 TFLOPs. 실제 9B 모델의 측정치가 아니다. 출력 M개의 생성은 보통 prefill에서 첫 토큰을 얻고 M-1번 추가 decode forward를 수행한다. 출력 1개와 pooling 간 차이는 작을 수 있지만 긴 생성 대비 반복 스케줄링과 weight traffic을 줄일 여지가 크다.

LM head V×d에서 마지막 token의 전체 vocab projection은 2Vd FLOPs, K×d classifier는 2Kd FLOPs. V=150000, d=4096, K=4 예시에서 각각 약 1.229 GFLOPs와 32768 FLOPs. first-token API가 내부에서도 subset projection만 수행하는지는 소스/프로파일로 확인한다.

## 2. GPU 메모리

full-attention KV cache의 이상적인 토큰당 바이트는 2 L H_kv d_h b이다. L=32, H_kv=8, d_h=128, b=2이면 131072 B =128 KiB/token, 8192 tokens에서는 1 GiB. TP shard/복제, block padding, hybrid layers에 따라 다르다. pooling이라고 모든 KV/activation workspace가 사라지지는 않는다. cache가 필요한 기간과 prefix reuse 지원은 runner별로 확인.

9B × 2 bytes =18 GB ≈16.76 GiB의 raw BF16 weight estimate. 여기에 vision/head, activation, temporary buffers, CUDA graph, allocator 여유가 더해진다. quantization은 VRAM과 bandwidth를 줄일 수 있지만 confidence tail을 변경할 수 있으므로 calibration을 다시 평가한다.

## 3. 다중 질문 비용

공통 상태 길이 T, 질문 길이 Q_i. per-question strategy는 prefix reuse가 없다면 sum(T+Q_i)를 backbone에 입력한다. joint 전략은 T+sum(Q_i) 근처의 길이와 별도 head를 처리한다. 예: T=4096, 질문 8개, Q_i=128이면 33792 대 5120 tokens(단순 입력량 6.6배). 이는 속도비가 아니다. attention의 길이 제곱 항, 캐시 hit, 동시 batching, schema head의 비용이 존재한다.

## 4. Serving 병목 지도

```mermaid
flowchart LR
  A["Ingress / auth"] --> B["Admission / length cap"]
  B --> C["Tokenizer / multimodal preprocess"]
  C --> D["Queue / dynamic batch"]
  D --> E["Backbone prefill"]
  E --> F["Readout / score normalization"]
  F --> G["Calibrator / policy"]
  G --> H["Response / review"]
```

T_e2e = ingress + preprocessing + queue + device + readout + policy + serialization. 초당 tasks/questions/input tokens, p50/p95/p99 latency, queue time, GPU SM/HBM, peak memory, saturation goodput을 분리한다. output tok/s는 pooling 모델 비교의 공통 지표가 아니다. CPU tokenization과 JSON/schema validation도 별도 계측한다.

Little's law L=λW: 평균 100 req/s, 평균 0.08s면 평균 in-flight 8. 평균 관계이지 p99 SLO나 max-num-seqs의 직접 설정값이 아니다.

prefill-only workload는 P/D 분리로 얻는 decode 보호 효과가 거의 없을 수 있다. TP는 모델 수용 또는 single-request latency가 필요한 경우, replica/DP는 처리량이 필요한 경우 우선 비교한다. pooling prefix caching, chunked prefill, graph 지원은 버전별로 다르므로 생성 모델 설정을 복사하지 않는다.

## 5. Generic on-prem architecture

```mermaid
flowchart TD
  A["API gateway"] --> B["Hard policy / rule screening"]
  B -->|Definitive violation| X["Block"]
  B -->|Needs semantic judgment| C["Decision service"]
  C --> D["Calibration + cost policy"]
  D -->|Low risk| E["Allow"]
  D -->|High risk| X
  D -->|Ambiguous| F["Stronger model / human review"]
  C -->|Timeout or invalid| G["Explicit failure policy"]
  F --> D2["Final policy"]
  D2 --> E
  D2 --> X
```

키워드 미탐지를 안전으로 단정하지 않는다. 위 flow는 semantic scope가 정책으로 정의되어 있다는 가정이며, 고위험 영역은 전체 semantic 검사 또는 표본 감사를 추가한다. 모델 출력은 신뢰할 수 없는 값으로 처리한다: 질문/선택지 ID, 확률 범위/합, schema, policy version, timeout, input truncation, retry budget 검사. 사용자 텍스트와 정책을 별도 경계에 두며 도구 실행 권한은 deterministic authorization으로 검사한다.

Cascade의 평균 비용은 c_rule+c_decision+r_fallback*c_fallback (모든 요청이 decision에 간다는 단순 가정). 평균 latency 식도 유사하지만 p99는 fallback 경로를 실제 측정한다. 장애 시 fail-open/closed는 정책 소유자의 결정이며 암묵적 allow 금지. 공개 교재에는 사내 정책이나 실데이터를 포함하지 않는다.

## 6. 버전 고정과 실험

공식 [vLLM 0.35 guide](https://docs.vllm.ai/en/v0.35.0/models/structured_decisions_models/) 예제에 따라 독립 테스트 환경에서 후보를 각각 실행한다.

```bash
vllm serve Cloudflare/clef-flash
vllm serve vllm-sr/d3-mini
```

위는 별도 프로세스/포트에서 각각 실행할 시작점이며 실제 GPU 실행은 이 교재 작성 시 수행하지 않았다. 이미지 digest, checkpoint SHA, tokenizer, precision, runner, API schema를 기록하고 해당 버전 문서의 요청 예제를 그대로 사용해 smoke test. 배포 전 license, remote code, 입력 길이, GPU backend, quantization, batching 지원 여부를 확인한다.
