# NeMo Guardrails 입력 검사

2026-12-30 · NeMo Guardrails 0.25.0 · Python 3.12 · CPU 전용 검증

장문 요청을 검사하는 서비스의 후보로 **2안인 IORails와 Vectorscan 조합**을 선택했다. 요청 형식은 `POST /v1/checks`, 룰은 `rails.config.regex_detection.input.patterns`를 유지한다. 모델을 호출하지 않으므로 사용자 의도를 분류할 수 없다. 차단으로 확정할 수 있는 패턴만 등록하고 넓은 후보 탐지 룰은 별도로 검증한다.

| 무엇을 확인할 때 | 문서와 소스 |
|---|---|
| 기본·1안·2안의 응답 시간, 처리량, 타임아웃 | [성능 비교와 재현 방법](records/2026-12-30-benchmark.md) |
| 비동기 처리, 스레드, 룰 문법과 오류 처리 | [실행 구조와 룰 작성](architecture.md) |
| wheel 반입, 이미지 빌드, 배포와 롤백 | [폐쇄망 빌드 및 운영](offline-build.md) |
| 실제 구현 | [입력 검사 모듈](src/dtgpt_vectorscan.py) · [서버 시작](src/serve.py) · [빌드 시 연결 변경](install_overlay.py) |
| 룰 변경과 검증 | [예시 YAML](config/config.yml) · [API 테스트](tests/smoke.py) |
| 기존 커뮤니티 Helm 차트와 모델 기반 검사 검토 | [Helm 및 Safety Model 기록](helm-and-models.md) |

## 어떤 구성을 선택할 것인가

| 구분 | 실행 엔진 | 입력 매칭 | 유지보수 범위 |
|---|---|---|---|
| 기본 | LLMRails | Python `re` | 순정 코드와 YAML |
| 1안 | LLMRails | Vectorscan Custom Action | [사용자 액션](tests/custom/config.py)과 [Colang 흐름](tests/custom/flows.co) 관리 |
| 2안 | IORails | 내장 Regex Rail이 별도 Vectorscan 모듈 호출 | 설치된 매니페스트의 대상 한 줄과 자체 코드 관리 |

먼저 **순정 이미지에서 IORails만 활성화한 대조군**을 확인한다. 이 구성으로 지연과 처리량 목표를 충족한다면 upstream 변경 없이 운영할 수 있다. 긴 입력에서 룰 순회가 계속 병목이라면 2안을 검증한다. 기존 Flows가 IORails에서 실행되는지 확인하고 기능 회귀와 판정 오류가 없는 상태에서 전환한다.

## 프록시가 확인할 응답

```mermaid
flowchart TD
    A["프록시에서 검사할 사용자 텍스트 선택"] --> B["POST /v1/checks"]
    B --> C{"HTTP 및 응답 형식 정상?"}
    C -->|예| D{"status 판정"}
    C -->|아니요| E["검사 장애로 분류"]
    D -->|passed| F["추론 요청 전달"]
    D -->|blocked| G{"reason 확인"}
    G -->|정책 일치| H["요청 차단"]
    G -->|검사 실패 또는 포화| E
    D -->|기타| E
```

샘플 설정으로 서버를 실행한 후 다음 요청은 HTTP 200과 `status=blocked`를 반환한다. 같은 요청에서 `content`를 `오늘 날씨`로 바꾸면 `passed`가 반환된다.

```bash
curl -sS http://127.0.0.1:8000/v1/checks \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "",
    "guardrails": {"config_ids":["config"],"rail_types":["input"]},
    "messages": [{"role":"user","content":"DRM 해제"}]
  }'
```

`model`은 이 버전의 필수 필드다. 예제는 빈 문자열을 사용한다. 단일 설정 모드에서 `config_ids`는 설정 디렉터리 이름과 맞춘다. 프록시가 설정 ID, 검사 유형과 모델 필드를 고정한다. 이 예제는 텍스트 입력만 검사한다. 출력, 도구 인자, 이미지와 여러 메시지의 전체 검사 범위는 별도 검증이 필요하다.

## 검증 범위

- **확인함** — 고정된 wheel 74개로 오프라인 설치, 패치 적용, 프로세스 내부 API 판정 26건, 룰 컴파일 횟수, 헬스체크, 합성 부하 비교.
- **현장 확인 필요** — 대상 베이스 이미지의 빌드 및 CPU 호환성, Kubernetes 배포, 실제 요청 분포의 P95/P99, 프록시 오류 처리와 정책 승인.

[저장소 목차](../../README.md)
