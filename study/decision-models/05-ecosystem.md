# 05 — 2026-12-16 기술 동향: 제품과 실행 방식

[목차](README.md) · [다음](06-serving.md)

공식 문서 및 공개 preprint 기준. 제품명과 실행 전략은 서로 다르므로 버전별 matrix를 읽어야 한다. 비공개 모델의 head 구조나 학습 데이터는 추측하지 않는다.

| 모델 / API | 확인된 특성 | 근거 |
|---|---|---|
| TypeSafe Jev | System One: 상태, 질문, typed 결과, 코드 기반 행동 | [Jev](https://www.typesafeai.org/jev), [2026-11-03 설명](https://typesafe.ai/blog/dont-call-it-a-decision-model) |
| Cloudflare Clef / Clef-Flash | Qwen 계열 backbone의 표현 위 joint schema head; 공개 checkpoint | [발표](https://blog.cloudflare.com/clef-decision-models/), [Flash](https://huggingface.co/Cloudflare/clef-flash) |
| Cloudflare Clef-Omni | Qwen3-Omni thinker + joint head, pooling path | [vLLM 0.35](https://docs.vllm.ai/en/v0.35.0/models/structured_decisions_models/) |
| vLLM Semantic Router D3 | Qwen3.5 기반 answer-code readout, 질문별 평가, classification | [D3 모델](https://docs.vllm.ai/en/v0.35.0/api/vllm/model_executor/models/d3/) |
| Liquid AI d1-3B | 첫 응답 토큰을 판단으로 사용하는 post-trained 모델, generate runner | [vLLM 0.35](https://docs.vllm.ai/en/v0.35.0/models/structured_decisions_models/) |
| 일반 Qwen | next-token strategy 비교군 | [vLLM 0.35](https://docs.vllm.ai/en/v0.35.0/models/structured_decisions_models/) |
| OpenAI Decisions API | 선택지 판단 API, 공개 가이드상 gpt-6-luna 사용 | [API guide](https://developers.openai.com/api/docs/guides/decisions) |

Clef-Flash 공개 카드상 9B급 멀티모달이며, Cloudflare 발표는 backbone 고정과 low-rank adapter 및 routing head 학습을 기술한다. 모델 코드와 논문/카드를 기반으로 재현할 수 있는 부분부터 검토한다. D3와 Clef의 weights license 및 remote code 요구 여부는 실제 배포 시 별도로 확인한다.

## 흐름

- 2026년 가을: Jev가 structured judgment 계약을 제품화. TypeSafe는 모델의 판단과 코드의 결정을 구분하는 System One 용어를 사용한다.
- 2026-10-13: [Artificial Analysis Decision Index v1](https://artificialanalysis.ai/articles/artificial-analysis-decision-index) 소개.
- 2026-10-22: [OpenAI Decisions API 활용 발표](https://openai.com/index/decisions-api/).
- 2026년 11~12월: [Decision Index v2.1](https://artificialanalysis.ai/methodology/decision-index), [vLLM v0.33](https://docs.vllm.ai/en/v0.33.0/models/structured_decisions_models/) 및 [v0.35](https://docs.vllm.ai/en/v0.35.0/models/structured_decisions_models/) 문서로 실행 생태계 확대 확인.

vLLM 0.35 기준 /v1/systemone 및 text-only /v1/decisions 경로가 문서화되어 있다. 호환 API가 모든 모델의 모든 modality, field, joint option을 보장하지 않는다. Clef 계열 pooling과 D3 classify, Liquid d1 generate 전략 차이를 확인하고 고정 버전에서 smoke test 한다.

## 벤치마크의 발전과 한계

Decision Index v2.1은 문서 판단/추출, workplace 판단, tool 선택, 지식·기권, reasoning 객관식, 의미 동등 표현 안정성을 종합한다. 정확도 외 confidence 관련 점수도 활용한다. 순위는 갱신되므로 이 교재에는 고정 순위를 복제하지 않는다. [방법론](https://artificialanalysis.ai/methodology/decision-index)과 [현재 결과](https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index)를 같이 읽는다.

[Decision Models Are Fast but Lenient Judges (2026-12-07, preprint)](https://arxiv.org/abs/2612.12159): 비교 모델이 모두 풀 수 있었던 97개 질문에서 파생한 142개 오답에 대해 Jev의 오답 거부율 63.4%, Luna-think 93.7%를 보고한다. 객관식 선택 능력과 단독 응답 검증 능력은 동일하지 않다. 임계값을 높이면 오답뿐 아니라 정답도 거부할 수 있다. 이 수치는 특정 평가 집합의 결과이지 전체 보안 위험 탐지율이 아니다.

## 확인 순서

모델 카드 → 라이선스 → config/architecture → runtime 버전 지원표 → 소스 readout → tokenizer → API payload → 실제 checkpoint 테스트 → local benchmark. 문서 지원과 GPU 실행 검증을 혼동하지 않는다.
