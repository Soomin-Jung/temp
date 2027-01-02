# PostgreSQL 로그로 입력 길이별 /v1/checks 지연 측정

[bench_db.py](tools/bench_db.py)는 기존 생성 로그를 읽어 한 행당 한 번씩 NeMo 입력 검사 API를 호출한다. 이미지에 포함된 파일은 `/app/tools/bench_db.py`다. 운영 서버가 시작할 때 자동 실행되지는 않는다.

## 1. 실행 위치와 준비

[빌드 절차](offline-build.md)에 따라 스크립트와 PostgreSQL 드라이버가 포함된 이미지로 한 번 갱신한다. DB 계정은 측정용 프로세스에만 전달한다. 사용자 메시지와 도구 정의가 포함되므로 대상 서비스의 접근 제어, 요청 본문 로깅 및 추적 설정을 먼저 확인한다.

- 같은 Pod에서 실행하면 기본 주소 `http://127.0.0.1:8000`으로 Pod 하나를 측정한다. 클라이언트도 같은 Pod의 CPU와 메모리를 쓴다.
- 여러 레플리카의 처리와 네트워크 영향을 보려면 별도 벤치마크 Pod에서 허가된 내부 Service를 `--base-url http://서비스명:8000`으로 지정한다. 끝에 `/v1/checks`는 자동으로 붙는다. HTTP 연결을 재사용하므로 모든 레플리카에 균등하게 분산된다고 가정할 수 없다.
- 운영 로그로 부하를 주기 전 격리된 환경에서 시작한다. `--demo`는 DB에 연결하지 않고 합성 데이터를 사용하지만 지정한 API는 실제로 호출한다.

```bash
/opt/venv/bin/python /app/tools/bench_db.py --demo --limit 100
```

예약된 정책 ID는 `security-regex`다. 검사 전에 `일반 문서` 통과와 `DRM 우회` 정책 차단을 확인한다. 실패하면 DB를 열지 않는다. 두 요청은 집계에서 제외한다. 설정 ID, 검사 종류와 모델은 아래처럼 고정한다.

```json
{
  "model": "",
  "guardrails": {"config_ids": ["security-regex"], "rail_types": ["input"]},
  "messages": [{"role": "user", "content": "[{\"content\":\"예시\"}]\n{\"tools\":[]}"}]
}
```

### 다른 네임스페이스의 순정 NeMo 확인

이미 벤치마크 의존성이 설치된 Pod라면 이미지를 다시 빌드하지 않고 최신 스크립트만 임시로 복사할 수 있다. 로컬의 `docs/nemoguardrails`에서 실행한다. `inference`는 벤치마크 Pod가 있는 네임스페이스 예시다.

```bash
POD=bench-pod-name
kubectl exec -i -n inference "$POD" -c nemo-guardrails -- \
  sh -c 'cat > /tmp/bench_db.py' < tools/bench_db.py
```

아래는 벤치마크 Pod 안에서 `test` 네임스페이스의 `nemo-guardrails` Service를 호출하는 예시다. 실제 Service 이름과 네임스페이스, Service 포트로 바꾼다. `--preflight-only`는 위의 두 요청만 보낸 뒤 DB 연결과 리포트 생성 없이 종료한다.

```bash
BASE=http://nemo-guardrails.test:8000
/opt/venv/bin/python /tmp/bench_db.py --base-url "$BASE" --preflight-only
```

순정 NeMo 0.25.0의 LLMRails는 차단 시 `reason`을 생략하고 `rail`에 `regex check input`을 반환할 수 있다. 구버전 스크립트는 이를 `unknown_block`으로 분류했다. 최신 스크립트에서도 같은 오류가 나면 해당 Service의 `security-regex` 입력 정책과 응답의 `rail`, `reason`을 확인한다.

두 배포를 비교할 때는 같은 벤치마크 Pod에서 각각의 Service로 호출한다. 양쪽의 패턴과 측정 옵션을 맞추고, 아래 DB 재생 명령에서도 임시 파일 경로와 `--base-url "$BASE"`를 유지한다.

## 2. 한국시간 기준일 이후 최신 1,000건 재생

기본 범위는 **2027-01-01 00:00:00 KST 이상**이다. 해당 범위 안에서 최신 1,000건까지 읽는다. 기준일을 바꾸려면 `--since-kst 20270102`처럼 지정한다. 매 실행의 `run.json`에 날짜와 DB 시간 제한을 기록한다.

셸에서 아래 예시의 접속 변수만 실제 값으로 바꾼다. 테이블은 `테이블명` 또는 `스키마명.테이블명` 형식이다. 호스트는 `PGHOST` 또는 `DBHOST`를 사용한다. 아래 첫 명령은 기본 동시성 1로 측정한다.

```bash
export PGHOST=db.internal PGPORT=5432 PGUSER=log_reader
export PGDATABASE=example PGLOGTABLE=public.generation_log
/opt/venv/bin/python /app/tools/bench_db.py --prompt-password
```

대화형 터미널에서 비밀번호를 입력한다. 자동화 시 읽기 전용 계정과 보호된 `PGPASSFILE`을 사용하고 `--prompt-password`를 뺀다. 기존 libpq의 TLS 설정을 따른다. 출력 파일, 이미지, Git 및 명령 인자에 비밀번호를 넣지 않는다.

```bash
/opt/venv/bin/python /app/tools/bench_db.py --prompt-password \
  --normalize --limit 1000 --concurrency 4 --timeout-ms 10000 --batch-size 16
```

| 옵션 | 기본값 | 의미 |
|---|---|---|
| `--since-kst` | 2027-01-01 | 한국시간 자정 포함. YYYYMMDD 또는 YYYY-MM-DD |
| `--naive-tz` | KST | 시간대가 없는 timestamp 열에 저장된 시각의 기준. UTC로 저장했다면 UTC 지정 |
| `--db-timeout-ms` | 60000 | 이 DB 연결의 문장별 제한 시간(ms). HTTP 제한과 독립적 |
| `--explain` | 꺼짐 | 예상 실행 계획만 출력하고 종료. API 호출과 리포트 작성 생략 |
| `--limit` | 1000 | 최신 행부터 최대 이 수만큼 재생 |
| `--concurrency` | 1 | 한 번에 진행할 HTTP 요청 수 |
| `--batch-size` | 16 | 서버 커서에서 읽어 미리 직렬화할 행 수. 동시성 이상으로 설정 |
| `--normalize` | 꺼짐 | 원문 두 필드에 NFKC·소문자·영숫자 및 한글 등을 남긴 정규화본 추가 |
| `--timeout-ms` | 10000 | 클라이언트에서 응답 본문까지 기다리는 전체 제한. 서버의 스캔 제한과 별도 |
| `--output-dir` | `/tmp` | 새 리포트 디렉터리를 만들 쓰기 가능한 부모 경로 |

### 조회와 문자열 구성

```sql
SELECT COALESCE(user_msg::text, 'null'), COALESCE(user_opt::text, 'null')
FROM <테이블>
WHERE request_time >= '2027-01-01 00:00:00+09:00'
ORDER BY request_time DESC
LIMIT 1000
```

- 대화 이력, 역할, 도구 스키마와 옵션을 그대로 포함한 두 JSON 텍스트를 LF 하나로 구분해 단일 사용자 메시지로 전송한다. SQL NULL도 `null`로 보존한다. 각 필드 자체가 문자열, 배열, 객체, 숫자여도 동일하게 처리한다. 데이터 타입이 JSONB이므로 공백과 키 순서는 최초 전송한 텍스트와 달라질 수 있다.
- `--normalize`를 켜면 필드별로 정규화하여 비어 있지 않고 원문과 다른 버전을 LF로 추가한다. 원문과 정규화본을 합친 실제 전송 `content`의 글자 수로 분류한다. 토큰 수나 HTTP 전송 바이트 수와는 다르다.
- 사용자 메시지만 선별하는 운영 경로와 비교하면 도구 설명이나 과거 대화 때문에 길이와 차단 비율이 커질 수 있다. 로그의 차단 정답은 알 수 없으므로 성능과 응답 분포를 측정하는 용도로 사용한다.
- 읽기 전용 트랜잭션의 서버 커서를 통해 조회한다. 실행 중 트랜잭션이 열려 있으므로 고부하 환경에서는 읽기 복제본을 권장한다. 기본 DB 문장 제한은 60초다. 긴 요청에서는 `--batch-size`를 줄여 메모리와 커서 유휴 시간을 조절한다. 매 실행마다 최신 행을 다시 조회하므로 서로 다른 실행의 샘플이 달라질 수 있다.

### SQLSTATE 57014 확인

`57014`는 PostgreSQL의 쿼리 취소다. 60초 직후 실패하면 `statement_timeout`을 의심할 수 있다. DB 로그에서 시간 초과인지 외부 취소인지 확인한다. `--timeout-ms`는 HTTP 전용이다.

```bash
/opt/venv/bin/python /app/tools/bench_db.py --prompt-password --explain --since-kst 20270101
```

- `--explain`은 같은 SELECT에 `EXPLAIN`만 붙인다. `ANALYZE`를 실행하지 않는다. 실제 응답 시간은 별도로 측정한다.
- 일반적인 단일 열 B-tree에서 `Limit` 아래 `Index Scan Backward`와 `Index Cond`가 보이면 날짜 범위와 정렬에 인덱스를 활용하는 계획이다. 인덱스 정의에 따라 순방향 스캔도 가능하다. 전체 순차 조회와 별도 정렬이 보이면 인덱스 정의, 통계와 파티션 구성을 확인한다.
- `request_time` 열에는 함수나 형변환을 적용하지 않는다. 하한으로 NULL이 제외되므로 기본 B-tree 역순과 일치하도록 `DESC`로 정렬한다. [PostgreSQL 인덱스 정렬](https://www.postgresql.org/docs/current/indexes-ordering.html)
- `timestamptz`에는 오프셋이 적용된다. `timestamp without time zone`은 오프셋을 무시하므로 UTC 시각을 저장했다면 `--naive-tz UTC`를 붙인다. 이때 기본 하한의 바인딩 값은 `2026-12-31 15:00:00+00:00`이다. [PostgreSQL 시간 타입](https://www.postgresql.org/docs/current/datatype-datetime.html)
- 벤치마크 의존성이 이미 포함된 Pod에서 스크립트만 시험하려면 저장소의 `docs/nemoguardrails`에서 아래 명령을 실행한다. Pod 내부에서는 `/app/tools/bench_db.py` 대신 `/tmp/bench_db.py`를 사용한다. 파일은 Pod 교체 시 사라질 수 있다.

```bash
kubectl exec -i -n inference POD_NAME -c nemo-guardrails -- \
  sh -c 'cat > /tmp/bench_db.py' < tools/bench_db.py
```

## 3. 결과 해석

[운영 로그 재생 결과](records/2027-01-02-checks.md)에서 Pod 수와 동시성별 비교 예시를 볼 수 있다. `TOTAL` 행의 `avg_ms`와 `all_avg_ms`를 구분하고, `timeout`과 `scan_saturated`는 각각 전체 요청 수 `n`으로 나눠 발생률을 계산한다.

요청 JSON을 인코딩한 후 `POST`를 시작하기 직전부터 응답 본문을 전부 받은 직후까지 단조 시계로 측정한다. DB 조회, 정규화, 직렬화와 응답 JSON 판독은 측정에서 제외한다. 연결 수립과 네트워크, 서버 대기 및 처리 시간은 포함한다. 실패한 요청은 재시도하지 않는다.

출력 표에서 `n = passed + blocked + errors`다. 구간은 1,024, 4,096, 8,192, 16,384, 32,768, 65,536, 131,072, 262,144, 524,288자에서 나뉜다. 표본이 있는 구간과 전체 합계만 표시한다. 백분위수는 정렬 후 순위 올림 방식이며, 구간별 표본이 적으면 P99가 최댓값과 같아질 수 있다.

| 파일 | 확인할 내용 |
|---|---|
| `summary.csv` | 구간별 건수, 평균·P50·P90·P95·P99·최대 ms와 실패 사유별 건수 |
| `samples.csv` | 조회 순번, 글자 수, 구간, UTF-8 바이트, HTTP 상태, 판정 분류, 소요 ms |
| `run.json` | 입력 모드, 실제 건수, 동시성, 구간 경계와 타임아웃 |

콘솔과 일반 지연 열은 정상 판정만 포함한다. `status`가 `blocked`이면 `reason`이 `regex check input`인 경우만 정책 차단으로 센다. `reason`이 없거나 `null` 또는 빈 문자열이면 `rail`에 같은 기준을 적용한다. CSV의 `all_*` 열은 실패와 시간 초과까지 포함한 관측 시간이다. 시간 초과의 관측 시간은 서버의 실제 완료 시간이 아니다. HTTP 200이어도 `scan_saturated`와 `scan_failed`는 오류다. 오류가 있는 경우 파일을 쓴 후 종료 코드 1을 반환한다. 연결 준비나 DB 조회 자체가 실패하면 리포트를 완성하지 않는다.

리포트에 원문, 응답 본문, 인증정보를 쓰지 않는다. 기본 출력은 Pod 재생성 시 사라질 수 있다. 콘솔 마지막의 `Reports` 경로를 복사해 필요하면 다음처럼 내려받는다.

```bash
kubectl cp -n inference -c nemo-guardrails \
  POD_NAME:/tmp/nemo-bench-XXXXXXXX ./nemo-report
```

[목차](README.md) · [탐지 규칙](architecture.md) · [합성 벤치마크와 비교](records/2026-12-30-benchmark.md)
