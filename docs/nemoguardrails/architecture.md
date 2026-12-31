# 입력 검사 경로와 룰 작성

## 동기 연산은 어디에 남는가

[0.25.0의 API 핸들러](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/server/api.py)는 `check_async()`를 기다린다. 기본 [LLMRails](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/rails/llm/llmrails.py)는 대화 생성을 끈 상태에서도 `generate_async()`와 Colang 이벤트 처리를 거친다. 이 경로 자체가 LLM 추론을 뜻하지는 않는다.

[기본 Regex 액션](https://github.com/NVIDIA-NeMo/Guardrails/blob/v0.25.0/nemoguardrails/library/regex/actions.py)은 사전 컴파일된 패턴을 순회하며 `compiled.search(text)`를 동기 호출한다. 호출 스레드가 이벤트 루프를 실행하고 있다면 검사 중 다른 코루틴이 대기한다. 이벤트 생성, 직렬화, 상세 로그 포맷팅에도 CPU 시간이 든다. 아래 실험은 전체 지연을 측정했으며 각 함수의 CPU 점유율은 측정하지 않았다.

```mermaid
flowchart TD
    A["/v1/checks"] --> B["check_async"]
    B --> C["LLMRails와 Colang"]
    B --> D["IORails와 Rails Manager"]
    C --> E["기본 Regex Action"]
    C --> F["1안 Custom Action"]
    D --> G["2안 내장 Regex Rail"]
    D --> H["원인 구분용 순정 IORails"]
    E --> I["패턴별 re.search"]
    H --> I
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

### 패턴을 옮길 때

[샘플](config/config.yml)은 양방향 조건을 각각 한 줄에 둔다. 하나라도 일치하면 차단한다. YAML의 작은따옴표로 역슬래시를 보존한다.

| 예시 | 예상 판정 | 확인할 점 |
|---|---|---|
| `Drm 해제` | 차단 | 대소문자 무시 |
| `우회`와 `DRM` 사이에 한글 30자 | 차단 | 역방향 경계 포함 |
| `DRM`과 `해제` 사이에 한글 31자 | 통과 | 30자 제한 초과 |
| `DRM`과 `해제` 사이에 줄바꿈 | 통과 | 기본 점 문자는 LF를 포함하지 않음 |
| `DRM 해제 금지 정책을 설명해 줘` | 차단 | 문맥을 구분하지 못하는 오탐 후보 |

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
