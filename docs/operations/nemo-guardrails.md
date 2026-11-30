# NeMo Guardrails — Standalone Checks 및 Helm 배포

업데이트: 2026-11-30 KST  
기준: NeMo Guardrails v0.25.0 / upstreamyard Helm Chart 0.1.7 (설치 전 실제 배포 패키지 확인 필요)  
상태: 설계 및 공개 소스 기반 PoC 가이드. 실환경 배포/성능 검증 전.

## 1. 아키텍처 및 단계별 적용

기존 LLM Proxy를 Policy Enforcement Point(PEP), NeMo를 Policy Decision Point(PDP)로 사용한다. NeMo의 일반 API Server에서 `POST /v1/checks`를 호출하는 구성이다. 별도의 check-mode CLI 옵션이나 Experimental Gateway는 필요하지 않다.

```text
Client -> API Gateway -> LLM Proxy -> Inference Router -> LLM
                            |
                            +-> NeMo /v1/checks
                                  |-- Regex (CPU, 초기)
                                  +-- Content Safety Rail (향후)
                                         -> Internal LM Router -> Safety Model
```

- 초기: CPU 기반 Regex-only, 별도 모델/GPU 없이 Input 검사부터 적용.
- 확장: Output, Tool Call/Result 및 Semantic Safety 검사.
- NeMo는 판단만 수행한다. Proxy가 요청 정규화, 검사 시점, SSE/WS 버퍼링, 차단 및 upstream cancellation을 담당한다.
- IORails의 내장 Rail은 선택적으로 활성화한다. Regex만 사용하는 경우 범용 Self-Check, Jailbreak, PII, Content Safety Rail을 등록하지 않는다. 단, 커뮤니티 이미지의 기본 설정에는 LLM Rail이 있을 수 있으므로 명시적으로 교체한다.
- Regex는 문맥/의도를 판별하지 못하며 오탐·미탐이 존재한다. 실제 접근 통제의 대체 수단이 아니다.

## 2. Helm 배포 (Regex-only)

[upstreamyard 차트](https://github.com/upstreamyard/helm-charts/tree/main/charts/nemo-guardrails)는 NVIDIA 공식 차트가 아닌 커뮤니티 배포물이다. 제공 이미지 사용 시 자체 빌드는 필수가 아니다. 운영 전 이미지 서명/SBOM/취약점 확인 및 내부 Registry 미러링을 권장한다.

```bash
helm repo add upstreamyard https://upstreamyard.github.io/helm-charts
helm repo update
helm search repo upstreamyard/nemo-guardrails --versions
helm show values upstreamyard/nemo-guardrails --version 0.1.7
```

`values-regex.yaml` (PoC 예시, namespace/registry/resource는 환경에 맞게 조정):

```yaml
fullnameOverride: nemo-guardrails
replicaCount: 2
image:
  repository: upstreamyard/nemo-guardrails
  tag: "0.25.0"
llm:
  baseUrl: ""
  engine: ""
defaultConfigId: security-regex
checkConfig:
  enabled: true
chatUI:
  enabled: false
telemetry:
  enabled: false
extraEnv:
  - name: NEMO_GUARDRAILS_IORAILS_ENGINE
    value: "1"
  - name: NEMO_GUARDRAILS_NO_USAGE_STATS
    value: "1"
service:
  type: ClusterIP
  port: 8000
ingress:
  enabled: false
configs:
  security-regex:
    config.yml: |
      models: []
      rails:
        config:
          regex_detection:
            input:
              case_insensitive: true
              patterns:
                - 'GUARDRAIL_BLOCK_TEST_INPUT'
            output:
              case_insensitive: true
              patterns:
                - 'GUARDRAIL_BLOCK_TEST_OUTPUT'
        input:
          parallel: false
          flows:
            - regex check input
        output:
          parallel: false
          flows:
            - regex check output
```

위 패턴은 synthetic test marker다. 실제 차단 패턴은 정책 담당자의 승인 및 정상/위반 예문 테스트를 거쳐 추가한다.

```bash
helm template nemo-guardrails upstreamyard/nemo-guardrails \
  --version 0.1.7 -f values-regex.yaml

helm upgrade --install nemo-guardrails upstreamyard/nemo-guardrails \
  --version 0.1.7 -n llm-security --create-namespace -f values-regex.yaml

kubectl -n llm-security port-forward svc/nemo-guardrails 8000:8000
curl -s http://localhost:8000/v1/rails/configs
curl -s http://localhost:8000/v1/checks \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "",
    "guardrails": {"config_id":"security-regex","rail_types":["input"]},
    "messages":[{"role":"user","content":"GUARDRAIL_BLOCK_TEST_INPUT"}]
  }'
```

기대 결과: `status: blocked`. 정상 문자열에서는 `passed`. Output 검사는 `rail_types: ["output"]` 및 assistant 메시지로 테스트한다. v0.25.0에서 빈 model 문자열로 main model override를 피하는 방식은 실제 API/Init Container에서 검증할 필요가 있다. 모델 없는 설정이 거절되면 임의의 외부 모델을 연결하지 말고 해당 버전의 schema/engine 초기화 경로를 확인한다.

## 3. 커스텀 정책과 적용 범위

| 방식 | 모델 필요 | 적용 대상 |
|---|---|---|
| Python Regex | X | Input, Output, Tool Call/Result |
| JSON Schema | X | Tool Call 인자 |
| CEL | X | Tool Call/Result 조건식 |
| Self-Check | O | Input/Output 의미 판단 |
| Content Safety | O | 전용 Safety Model 분류 |

Regex의 `patterns`는 문자열 리스트이며 매칭은 OR 조건이다. 정책 ID/심각도 같은 개별 메타데이터는 기본 schema에서 제한된다. 복잡한 패턴의 ReDoS와 장문 입력을 고려하고, 모든 메시지가 자동 검사된다고 가정하지 않는다. 정책 변경은 Git/ConfigMap 및 rolling update로 관리한다.

Standalone Checks API는 외부 stream을 자동 처리하지 않는다. Proxy에서 완성된 응답 혹은 버퍼 단위로 검사하고, Tool Call은 argument 조각을 재조립한 뒤 전달/실행 전 검사한다. 이미 전달된 stream 내용은 회수할 수 없다.

## 4. 내부 LM Router 및 Safety Model 지정

차트의 `llm.baseUrl`, `llm.engine`은 Main Model 관련 환경변수(`MAIN_MODEL_BASE_URL`, `MAIN_MODEL_ENGINE`)를 설정한다. 모든 safety role의 endpoint를 일괄 변경하는 설정으로 간주하면 안 된다.

별도 Safety Model은 해당 정책의 `config.yml`에서 지정한다.

```yaml
models:
  - type: content_safety
    engine: openai
    model: nemotron-3.5-content-safety
    parameters:
      base_url: http://lm-router:8000/v1
      api_key: EMPTY
```

위 URL/model name은 예시다. 인증이 필요하면 실제 Secret을 사용한다. Safety Model 호출은 상위 LLM Proxy가 아닌 내부 Router로 직접 전달해 재귀 검사를 방지한다.

## 5. Nemotron 3.5 Content Safety 연동 (향후)

NVIDIA는 전용 Content Safety Rail과 output parser 연동 예제를 제공한다. 별도의 Python adapter 작성 없이 구성할 수 있는 후보이며 실제 OpenAI-compatible provider와 Checks-only 조합 검증이 필요하다.

`config.yml` 예시:

```yaml
models:
  - type: content_safety
    engine: openai
    model: nemotron-3.5-content-safety
    parameters:
      base_url: http://lm-router:8000/v1
      api_key: EMPTY
      chat_template_kwargs:
        enable_thinking: false
        request_categories: "/no_categories"
        custom_policy: |
          Disallow actionable assistance for unauthorized
          circumvention of security controls or DRM protections.
          Allow defensive analysis, conceptual explanations,
          authorized administration, and official access procedures.
rails:
  input:
    parallel: false
    flows:
      - content safety check input $model=content_safety
  output:
    parallel: false
    flows:
      - content safety check output $model=content_safety
```

`prompts.yml` 예시:

```yaml
prompts:
  - task: content_safety_check_input $model=content_safety
    messages:
      - type: user
        content: "{{ user_input }}"
    output_parser: nemotron_content_safety_parse_prompt_safety
    max_tokens: 100
  - task: content_safety_check_output $model=content_safety
    messages:
      - type: user
        content: "{{ user_input }}"
      - type: assistant
        content: "{{ bot_response }}"
    output_parser: nemotron_content_safety_parse_response_safety
    max_tokens: 100
```

위 설정은 공개 예제를 바탕으로 한 PoC 후보이며, 실제 provider에서 `chat_template_kwargs`가 요청 body에 직렬화되는 방식(필요한 경우 `extra_body`)을 확인해야 한다. `custom_policy`는 모델의 검사 기준을 지정하며, `request_categories`는 카테고리 출력 설정이지 기본 정책 비활성화 스위치가 아니다.

Nemotron은 별도 vLLM Deployment에 모델을 서빙하고 내부 Router에 등록한다. 직접 Engine 호출, Router 경유, NeMo 경유 세 경로에서 정책 인자 및 verdict가 동일하게 처리되는지 검증한다. Output 검사에는 사용자 질의와 assistant 응답을 함께 전달한다. 최대 context, 모델 라이선스, 지원 vLLM 버전 및 reasoning 비활성화 시 정확도를 확인한다.

## 6. 운영 체크리스트

- [ ] Helm 패키지 버전 및 이미지 digest 검증, template 렌더링 확인
- [ ] 모델 없는 Regex 구성으로 Init Container와 서버 실행 성공
- [ ] 정상/차단 Input 및 Output 테스트, 외부 LLM 호출 0건 확인
- [ ] Proxy에서 config_id/rail_types/model 강제 지정, HTTP 상태와 verdict 모두 검사
- [ ] 미지원 payload 및 guardrail 오류에 대한 fail-closed 정책 합의
- [ ] NetworkPolicy로 직접 접근 및 외부 통신 제한
- [ ] 장문/동시 요청/스트리밍 부하 시험(P95/P99, CPU, payload 크기, 호출 증폭)
- [ ] 정책 버전/차단/실제 집행 감사 로그 및 민감정보 기록 제한
- [ ] 향후 Semantic 프로파일에서 custom_policy 전달과 parser, 오탐/미탐 검증

## References

- [NeMo Guardrails v0.25.0](https://github.com/NVIDIA-NeMo/Guardrails/tree/v0.25.0)
- [NeMo official documentation](https://docs.nvidia.com/nemo/guardrails/v0.25.0/)
- [Checks API server source](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/server/api.py)
- [Regex implementation](https://github.com/NVIDIA-NeMo/Guardrails/tree/v0.25.0/nemoguardrails/library/regex)
- [upstreamyard Helm values](https://github.com/upstreamyard/helm-charts/blob/main/charts/nemo-guardrails/values.yaml)
- [upstreamyard image source](https://github.com/upstreamyard/nemo-guardrails)
- [Nemotron integration example](https://github.com/NVIDIA-NeMo/Guardrails/tree/v0.25.0/examples/configs/nemotron-3.5-content-safety)
- [Nemotron 3.5 Content Safety model card](https://huggingface.co/nvidia/Nemotron-3.5-Content-Safety)
