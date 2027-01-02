# NeMo Guardrails 입력 검사

2027-01-02 · NeMo Guardrails 0.25.0 · Python 3.12 · CPU 전용 검증

장문 요청을 검사하는 서비스의 후보로 **2안인 IORails와 Vectorscan 조합**을 선택했다. 요청 형식은 `POST /v1/checks`, 룰은 `rails.config.regex_detection.input.patterns`를 유지한다. 모델을 호출하지 않으므로 사용자 의도를 분류할 수 없다. 차단으로 확정할 수 있는 패턴만 등록하고 넓은 후보 탐지 룰은 별도로 검증한다.

[운영 로그 재생 결과](records/2027-01-02-checks.md)에서 Pod 20개, 동시성 32의 정상 판정 평균 응답시간은 4,500 ms에서 44.5 ms로 줄었다. 기존 100건의 HTTP 타임아웃률은 70%였고 2안 10,000건에서는 타임아웃이 없었다. 일부 시험에서 발생한 스캔 포화는 검사 오류로 따로 집계한다.

## 읽는 순서

| 순서 | 문서 | 읽으면서 확인할 질문 |
|---|---|---|
| 1 | 이 문서의 [구성 비교](#어떤-구성을-선택할-것인가)와 [응답 판정](#프록시가-확인할-응답) | 기본·1안·2안은 무엇이 다르고, 프록시는 정책 차단과 검사 장애를 어떻게 구분하는가? |
| 2 | [합성 시험과 재현 방법](records/2026-12-30-benchmark.md) | 매칭 엔진만 바꿨을 때와 NeMo 실행 경로까지 바꿨을 때 `/v1/checks`의 지연·처리량·시간 초과는 어떻게 달라지는가? |
| 3 | [실행 구조와 룰 작성](architecture.md) | 어떤 작업이 이벤트 루프에 남는가? Vectorscan에 기존 정규식을 옮길 때 무엇을 검증해야 하는가? |
| 4 | [폐쇄망 빌드 및 운영](offline-build.md) | 사내 PyPI로 빌드하고 기존 Helm 차트에 어떻게 배포하는가? |
| 5 | [운영 로그 재생 결과](records/2027-01-02-checks.md) | Pod 수와 동시성별 지연, 타임아웃, 스캔 포화를 어떻게 해석하는가? |

## 작업별 바로가기

- **운영 로그로 지연을 측정할 때**는 [DB 벤치마크 실행법](db-benchmark.md)에 따라 [bench_db.py](tools/bench_db.py)를 실행한다. 한국시간 기준일(기본 2027-01-01)부터 최신 1,000건의 두 JSONB 필드를 합쳐 실제 입력 길이별 응답 시간과 검사 실패를 집계한다.
- **2안을 처음 배포할 때**는 [폐쇄망 빌드 절차](offline-build.md)의 1~3절을 순서대로 진행한다. [Dockerfile](Dockerfile)로 이미지를 한 번 빌드한 뒤 아래 예제 요청으로 통과와 차단을 모두 확인한다.
- **룰만 변경할 때**는 [탐지 조건과 전처리](architecture.md#security-regex-입력-정책)를 확인하고 [Helm 설정](values-vectorscan.yaml)의 `configs.security-regex`를 기존 values에 반영한 뒤 `helm upgrade`를 실행한다. 이미지 재빌드는 필요 없다. 배포 후 [API 판정](#프록시가-확인할-응답)을 확인한다.
- **코드를 검토할 때**는 [빌드 시 호출 대상 변경](install_overlay.py) → [서버 시작 및 설정 검증](src/serve.py) → [요청별 입력 검사](src/dtgpt_vectorscan.py) 순으로 읽는다.

[기존 Helm 구성과 Safety Model 검토 기록](helm-and-models.md)은 참고 자료다. 2안은 같은 upstreamyard 차트에 자체 이미지와 모델 없는 입력 정책을 사용한다.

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

다음 예시는 vLLM-proxy가 원문과 정규화본을 한 메시지로 전달한 경우다. `drm우회`가 일치해 HTTP 200과 `status=blocked`가 반환된다. `content`를 `DRM 해제`로 바꾸면 일반 그룹의 행위 목록에 해제가 없어 `passed`가 반환된다.

```bash
curl -sS http://127.0.0.1:8000/v1/checks \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "",
    "guardrails": {"config_ids":["security-regex"],"rail_types":["input"]},
    "messages": [{"role":"user","content":"D.R.M 우 회\ndrm우회"}]
  }'
```

`model`은 이 버전의 필수 필드다. 예제는 빈 문자열을 사용한다. `config_ids`에는 Helm의 `configs` 아래 지정한 ID를 넣는다. 생략하면 `defaultConfigId`를 사용한다. 프록시가 설정 ID, 검사 유형과 모델 필드를 고정한다. 이 예제는 텍스트 입력만 검사한다. 출력, 도구 인자, 이미지와 여러 메시지의 전체 검사 범위는 별도 검증이 필요하다.

## 검증 범위

- **확인함** — 고정된 wheel 74개로 오프라인 설치, 패치 적용, [정책 판정 437건](tests/security_regex.py), 기본 API 시험 26건, 룰 컴파일 횟수, 헬스체크, 합성 부하 비교.
- **운영 환경에서 측정함** — Kubernetes에서 운영 로그를 재생해 Pod 수와 동시성별 평균 응답시간 및 HTTP 타임아웃률 확인.
- **추가 확인 필요** — 동일 표본의 판정 일치율, P95/P99, 스캔 포화율, 프록시 오류 처리와 정책 승인.

[저장소 목차](../../README.md) · [다음 ② 성능 비교와 재현 방법](records/2026-12-30-benchmark.md)
