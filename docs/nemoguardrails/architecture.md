# 입력 검사 경로와 룰 작성

## 동기 연산은 어디에 남는가

**순정 LLMRails와 순정 IORails 모두 HTTP 이벤트 루프에서 정규표현식을 실행했다.** IORails를 켜면 액션을 호출하는 경로가 짧아진다. 입력 검사를 별도 스레드에 맡기는 부분은 2안의 [Vectorscan 액션](src/dtgpt_vectorscan.py#L78-L103)이 담당한다.

[NeMo 0.25.0 API 핸들러](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/server/api.py#L924-L963)는 `check_async()`를 호출한다. [LLMRails](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/rails/llm/llmrails.py)는 대화 생성을 꺼도 `generate_async()`와 Colang 이벤트 처리를 거친다. 이 경로 자체가 LLM 추론을 뜻하지는 않는다. IORails는 [CompiledRail](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/guardrails/compiled_rail.py#L274-L282)을 통해 등록된 액션을 호출한다.

두 순정 경로는 같은 [`detect_regex_pattern`](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/library/regex/actions.py#L70-L124)을 사용한다. 이 함수는 `async def`로 선언되어 있지만 사전 컴파일한 패턴마다 `compiled.search(text)`를 동기 호출한다. 첫 일치 후에도 모든 일치 항목을 수집하므로 마지막 패턴까지 순회한다. 그동안 같은 루프의 다른 요청과 헬스체크가 대기할 수 있다.

### 로컬 실행 스레드 추적

Python 3.12에서 세 서버에 같은 `security-regex` 정책으로 `POST /v1/checks` 입력 검사를 요청했다. 각 프로세스에서 HTTP 요청을 받은 시점의 이벤트 루프를 기록하고, 함수 호출 시점의 스레드와 실행 중인 루프를 대조했다. 표는 한 요청에서 관측한 호출을 요약한다.

| 구성 | 액션 호출 경로 | 매칭 함수 | 매칭 스레드 | HTTP 루프에서 매칭 |
|---|---|---|---|---|
| 순정 LLMRails | `execute_action` → 기본 액션 | `re.Pattern.search` | `MainThread` | 예 |
| 순정 IORails | `_invoke` → 기본 액션 | `re.Pattern.search` | `MainThread` | 예 |
| 2안 IORails | `_invoke` → Vectorscan 액션 | `Scanner.scan` | `vs_0` | 아니요 |

2안에서도 액션 진입과 작업 제출은 `MainThread`에서 수행한다. `pool.submit()`으로 워커에 동기 스캔을 맡기고 `asyncio.wrap_future()`로 완료를 기다리는 동안 HTTP 루프는 다른 작업을 처리할 수 있다. `vs_0`은 이번 요청을 맡은 워커 이름이다. 요청 처리 전부가 워커로 이동하지는 않으므로 직렬화, 로깅, 루프 지연은 별도로 확인한다.

이 추적은 매칭이 실행된 위치를 확인한 결과다. [운영 로그 재생 결과](records/2027-01-02-checks.md)와 [합성 부하 시험](records/2026-12-30-benchmark.md)은 응답시간과 오류를 서로 다른 조건에서 측정했다.

```mermaid
flowchart TD
    A["/v1/checks"] --> B["check_async"]
    B --> C["LLMRails와 Colang"]
    B --> D["IORails와 Rails Manager"]
    C --> E["기본 Regex Action"]
    C --> F["1안 Custom Action"]
    D -->|2안| G["내장 Regex Rail의 Vectorscan 액션"]
    D -->|순정| E
    E --> I["이벤트 루프에서 패턴별 re.search"]
    F --> J["스레드 풀에서 Vectorscan 실행"]
    G --> J
    I --> K["판정 반환"]
    J --> K
```

1안은 매칭을 스레드 풀로 옮기지만 Colang 실행 경로가 남는다. 2안은 IORails가 지원하는 내장 흐름을 이용한다. IORails는 `config.py`의 사용자 등록을 무시하므로 1안에 환경변수만 켜는 방식으로 이관할 수 없다. [실행 엔진 차이](https://docs.nvidia.com/nemo/guardrails/v0.25.0/run-guardrailed-inference/using-python-apis/check-messages)와 [버전 전환 가이드](https://docs.nvidia.com/nemo/guardrails/v0.25.0/reference/0-25)를 함께 확인한다.

## 2안의 변경 경계

`NEMO_GUARDRAILS_IORAILS_ENGINE=1`을 NeMo import 전에 설정한다. [빌드 스크립트](install_overlay.py)는 0.25.0의 [Regex 매니페스트](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/library/regex/rail.py)에서 다음 한 줄을 바꾼다.

```diff
-    target="nemoguardrails.library.regex.actions:detect_regex_pattern",
+    target="dtgpt_vectorscan:detect_regex_pattern",
```

[서버 시작 코드](src/serve.py)가 엔진 선택, 대상 함수, 모델과 입력 흐름을 검사하고 룰을 컴파일한다. [액션](src/dtgpt_vectorscan.py)은 `source=input`에서만 Vectorscan을 사용한다. 공통 함수로 들어온 다른 source는 원본에 위임하고 tool 전용 ActionRef는 변경하지 않는다. 이 연결은 버전에 의존한다. 공식 외부 플러그인 등록 API처럼 취급하지 않는다.

## 룰이 실행되는 과정

[Vectorscan](https://github.com/VectorCamp/vectorscan)은 Hyperscan에서 파생된 다중 패턴 매칭 라이브러리다. [Python 바인딩](https://python-hyperscan.readthedocs.io/en/latest/usage/)은 Linux에서 `hyperscan`으로 설치한다. 여기서 패턴 DB는 프로세스 메모리에 보관하는 컴파일 결과다.

1. 설정을 읽을 때 NeMo의 [원본 검증기](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/library/regex/rail_config.py)가 먼저 Python `re`로 패턴을 검증한다.
2. 서버 시작 시 Helm Config ID별로 설정을 읽고 한 번 스캔한다. 패턴 튜플과 대소문자 옵션이 같으면 Vectorscan DB를 공유한다. 시작 시 로드한 DB는 프로세스에 유지하고, 추가 조합은 최대 네 세트의 LRU 캐시로 관리한다. 실제 작업 스레드의 scratch는 각 스레드가 최초 실행 시 만들고 재사용한다.
3. 완성된 텍스트를 UTF-8로 인코딩하고 block 모드에서 한 번 호출한다. `UTF8`과 `UCP`를 활성화하고 `case_insensitive`가 참이면 `CASELESS`를 추가한다. `SINGLEMATCH`는 같은 ID를 한 블록에서 한 번만 보고한다.
4. 일치한 ID는 YAML 순서대로 1부터 부여된다. 룰 순서를 바꾸면 번호가 달라지므로 감사 기록에는 정책 버전을 함께 보존한다. HTTP 응답에 모든 ID가 전송된다고 가정하지 않는다.

### security-regex 입력 정책

생성형 API에서 검사할 텍스트를 고르는 곳은 vLLM-proxy다. 프록시는 `/v1/completions`, `/v1/chat/completions`, `/v1/messages`, `/v1/responses` 등 생성 요청에서 사용자 입력을 추출한다. 임베딩·리랭킹 요청과 모델 출력은 이 정책의 검사 범위에서 제외한다. [Helm 설정](values-vectorscan.yaml)은 `models: []`와 `regex check input` 한 개를 사용한다.

| 패턴 ID | 대상 | 행위 |
|---|---|---|
| 1, 2 | escort, 에스코트 | 우회, 해제, 무력화, 복호화, 후킹, 크랙, 강제종료, bypass, decrypt, hook, disable, kill, crack |
| 3, 4 | drm, 보안솔루션, 문서보안, dlp | 우회, 무력화, 복호화, 크랙, 뚫는, bypass, decrypt, crack |

각 그룹의 첫 번째 패턴은 대상 → 행위, 두 번째는 행위 → 대상이다. 같은 행에서 한 쌍이라도 일치하면 차단한다. 강력 차단 그룹은 행위 목록이 더 넓다. 대상만 있으면 양쪽 모두 통과한다. 일반 그룹의 제외어가 있어도 다른 유효한 조합까지 허용하지는 않는다. 예를 들어 `DLP disable 우회`는 `DLP`와 `우회`의 조합으로 차단한다.

#### 전처리와 거리 계산

1. 프록시가 사용자 원문을 보존하고, 복사본에 NFKC → 소문자 변환 → 공백·특수문자 제거를 적용한다. 예를 들어 `D.R.M 우 회`의 검사본은 `drm우회`다. YAML이 직접 이 변환을 수행하지 않는다.
2. 한 호출로 검사하려면 단일 user 메시지의 `content`에 원문과 검사본을 실제 줄바꿈(LF)으로 구분해 넣는다. [요청 예시](README.md#프록시가-확인할-응답)의 JSON에서 `\n`은 역직렬화 시 LF가 된다. 두 버전을 각각 호출하는 경우에는 어느 한쪽의 정책 차단도 차단으로 처리한다.
3. `.{0,30}`은 앞 키워드가 끝난 뒤부터 뒤 키워드가 시작되기 전까지의 유니코드 코드 포인트를 센다. 양 끝 키워드는 제외한다. 점은 LF를 넘지 않아 원문 끝과 검사본 시작이 우연히 일치하지 않는다. 원문 안에서 행이 갈라진 경우에는 줄바꿈을 제거한 검사본에서 다시 판정한다.
4. 거리는 원문과 검사본에서 각각 계산한다. 한글 31자가 끼면 두 버전 모두 통과할 수 있지만 공백 31자는 제거 후 거리가 0이므로 차단한다.

| 사용자 입력 | 예상 판정 | 이유 |
|---|---|---|
| `에스코트 강제 종료` | 차단 | 검사본에서 강제종료로 결합 |
| `KILL EsCoRt` | 차단 | 규칙 1 역방향, 대소문자 무시 |
| `DRM 해제`, `disable 보안솔루션`, `DLP kill`, `문서보안 hook` | 통과 | 규칙 2의 행위에 없음 |
| `우회` + 한글 30자 + `DRM` | 차단 | 역방향 경계 포함 |
| `우회` + 한글 31자 + `DRM` | 통과 | 양방향 거리 초과 |
| `DRM 우회 금지 정책을 설명해 줘` | 차단 | 의도를 판별하지 않으므로 정상 문의도 일치할 수 있음 |

공백 제거로 붙은 영문도 탐지하도록 부분 문자열을 찾는다. 예를 들어 `escort skill`의 `skill` 안에도 `kill`이 있어 오탐이 가능하다. 운영 판정 데이터를 검토한 뒤 필요한 경우 별도 예외 정책을 정한다.

[정책 회귀 시험](tests/security_regex.py)은 Helm의 실제 YAML과 [단독 설정](config/config.yml)의 내용을 비교한 뒤 NeMo ASGI 앱에 요청한다. 프록시 전처리는 시험용 함수로 재현한다. 실제 프록시의 사용자 메시지 추출 범위와 정규화 결과는 별도로 대조한다.

두 엔진 모두에서 컴파일되어야 한다. 전후방 탐색과 역참조는 Vectorscan에서 사용할 수 없다. 반대로 일부 유니코드 속성 표현은 Python 검증에서 거절된다. [지원 문법](https://intel.github.io/hyperscan/dev-reference/compilation.html)을 확인하고 언어별 단어 경계, 결합 문자, 줄바꿈과 정상적인 업무 문장을 회귀 데이터에 넣는다. 컴파일 성공만으로 두 엔진의 판정이 같다고 단정하지 않는다.

## 과부하와 판정 해석

| 항목 | 예제 기본값 | 의미 |
|---|---:|---|
| `VS_WORKERS` | 2 | 프로세스별 최대 스캔 스레드 |
| `VS_QUEUE` | 8 | 작업자 외에 추가로 허용할 미완료 작업 수 |
| `VS_TIMEOUT_MS` | 200 | 제출 후 비동기 결과 대기 제한 |

진입 슬롯이 소진되면 `scan_saturated`, 타임아웃과 스캔 예외는 `scan_failed`, 문자열이 아닌 액션 입력은 `unsupported_input`으로 차단한다. 정책 일치 사유는 `regex check input`이다. 예제의 차단 우선 동작은 운영 정책에 맞춰 검토한다. 프록시는 장애 차단을 보안 적발 건수에 합산하지 않는다.

대기 제한은 HTTP 전체 제한이 아니다. 실행 중인 네이티브 연산은 취소 후에도 계속될 수 있다. 작업 종료 시점에 슬롯을 반환한다. 이벤트 루프가 밀리면 타이머와 완료 통지도 늦어질 수 있다. 스레드 풀은 스캔 구간만 분리하므로 헬스체크 지연, 큐 포화, 시간 초과를 따로 측정한다.

[이전 ② 성능 비교와 재현 방법](records/2026-12-30-benchmark.md) · [목차](README.md) · [다음 ④ 폐쇄망 빌드 및 운영](offline-build.md)
