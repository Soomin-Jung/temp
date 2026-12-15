# 06. 구현하고 반증하기

[목차](README.md) · [CPU 실습 코드](labs.py)

## 1. 실행

~~~bash
python -m pip install torch
python labs.py
~~~

네트워크, 모델 가중치, GPU 없이 실행하도록 작성했다(패키지 사전 설치 필요). 장난감 데이터에서의 결과는 실제 모델 학습 성능을 의미하지 않는다.

| 실습 | 구현 | 검증 목표 |
|---|---|---|
| 1 | bigram conditional counts | 확률의 합과 smoothing |
| 2 | causal attention | 미래 token 변경이 이전 hidden에 영향을 주지 않음 |
| 3 | linear attention | batch causal 계산과 recurrent update 일치 |
| 4 | tiny decoder | embedding → norm/attention → FFN → logits → CE |
| 5 | KV 및 FLOPs | context 길이/heads/dtype 변경 |

## 2. Causal mask 반증

동일 prefix 뒤에 다른 token을 붙인 두 입력을 만든다. 평가 모드에서 미래 token만 바꿨을 때 이전 hidden이 변한다면 causal mask, position 또는 다른 sequence-level 연산을 확인한다. Causal mask를 제거하면 일반적으로 이 성질이 깨진다.

## 3. Linear attention 반증

positive feature map을 사용해 직접 causal weighted sum을 만들고 고정 state recurrence와 비교한다. 둘은 같은 kernelized attention 정의에서 일치해야 한다. softmax attention과 동일하다는 검증은 아니다.

## 4. Tiny decoder 학습

toy token sequence에서 shifted input/label로 next-token CE를 계산한다. 모델의 파라미터가 업데이트되는 과정과 evaluation 시 sampling을 분리해서 본다. 아래 코드의 LayerNorm/MHA는 교육용으로, 현대 GQA/RoPE/RMSNorm checkpoint를 그대로 구현한 것이 아니다.

확장: MHA→GQA, LayerNorm→RMSNorm, GELU/SiLU→SwiGLU, learned position→RoPE를 각각 교체하고 파라미터 및 output shape를 비교한다. architecture를 바꾸면 공정한 quality 비교를 위해 재학습이 필요하다.

## 5. 실제 모델 구조 추적

공개 모델의 config.json과 model.safetensors.index.json을 고정 revision에서 확보한다. transformers AutoConfig와 model.named_modules()로 module 구조를 확인하되, 큰 checkpoint를 무조건 로드하지 않는다. meta-device initialization 또는 shape metadata 활용을 고려한다. custom code의 실행은 신뢰성과 provenance를 별도로 검토한다.

다음 항목을 기록한다.

~~~text
model_revision,engine_revision,layer_id,mixer_type,q_heads,kv_heads,
head_dim,cache_dtype,cache_bytes_per_token,state_bytes_per_sequence,
expert_count,active_experts,intermediate_dim,loop_count
~~~

config가 동일하더라도 actual engine kernel, cache spec, parallelism에 따라 메모리/latency가 달라진다. [최신 사례](notes/2026-12-16-frontier.md)에서 의문을 선택하여 실제 소스와 profiler로 확인한다.

## 6. 연습문제

- bigram에서 unseen pair의 확률이 왜 0인가? smoothing의 부작용은?
- attention을 제거하면 왜 token 간 정보 교환이 제한되는가?
- GQA에서 KV cache를 절반으로 줄여도 FLOPs가 절반이 아닌 이유는?
- recurrent state와 sparse attention을 결합하는 이유는?
- 같은 active parameter의 MoE 두 모델이 다른 memory/latency를 갖는 이유는?
- 동일 weight를 4회 loop하면 FLOPs와 weight memory가 어떻게 변화하는가?
- MTP와 speculative decoding, RL reasoning은 어떻게 다른가?

답을 수식, shape, code, 실험의 네 가지 방법으로 표현한다.
