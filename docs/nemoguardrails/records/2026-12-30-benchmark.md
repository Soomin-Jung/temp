# NeMo 0.25.0 입력 검사 성능 비교

2026-12-30 · Linux x86_64 · Python 3.12.16 · Vectorscan 5.4.12 · GPU 미사용

**장문 동시 검사에서는 정상 판정을 반환한 요청 수가 핵심이다.** 1안은 스캐너를 스레드로 분리했지만 정상 요청 24건 중 11건을 시간 초과로 차단했다. 2안은 같은 조건의 두 실험에서 각각 24건 모두 통과했다. 실제 정책의 오탐률이나 운영 클러스터의 수용량은 이 결과로 산정할 수 없다.

## 기본, 1안, 2안

[최초 측정 원본](2026-12-30-checks.txt) 기준이다. p50은 프로세스 내부 ASGI 요청 시간의 중앙값이다. 동시성 4 지표는 네 요청씩 여섯 묶음으로 측정했다.

| 조건 | 기본 · LLMRails + re | 1안 · LLMRails + Custom Action | 2안 · IORails + Vectorscan |
|---|---:|---:|---:|
| 1,024자 단일 p50 | 48.388 ms | 41.818 ms | 0.996 ms |
| 32,768자 단일 p50 | 391.475 ms | 281.779 ms | 1.838 ms |
| 1,024자 동시 4 정상 처리량 | 19.74건/초 | 21.04건/초 | 376.99건/초 |
| 32,768자 동시 4 정상 처리량 | 2.46건/초 | 2.30건/초 | 293.03건/초 |
| 32,768자 동시 4 최대 루프 지연 | 1,827.09 ms | 1,013.54 ms | 10.45 ms |
| 32,768자 동시 4 예상 판정 불일치 | 0/24 | 11/24 | 0/24 |

[새 가상환경 재시험](2026-12-30-recheck.txt)에서도 동일한 잠금 파일을 사용했다. 아래는 32,768자 입력만 추린 결과다.

| 재시험 지표 | 기본 | 1안 | 2안 |
|---|---:|---:|---:|
| 단일 p50 | 425.903 ms | 263.918 ms | 1.749 ms |
| 동시 4 정상 처리량 | 2.59건/초 | 2.61건/초 | 302.15건/초 |
| 동시 4 최대 루프 지연 | 1,738.39 ms | 940.69 ms | 8.82 ms |
| 동시 4 예상 판정 불일치 | 0/24 | 11/24 | 0/24 |

## 개선 구간 구분

원인 구분용 대조군 `io_re`는 매니페스트를 변경하지 않고 IORails만 켠다. 최초 측정 32,768자 단일 p50은 기본 391.475 ms, 대조군 42.015 ms, 2안 1.838 ms였다. 실행 경로와 매칭 구현을 각각 바꿀 때 지연이 줄었다. 두 엔진의 로깅·이벤트·결과 처리 방식도 달라 이 차이를 특정 함수 한 곳의 비용으로 해석할 수 없다.

[엔진 단독 측정](2026-12-30-engine.txt)은 [별도 스크립트](../tests/bench_engine.py)로 수행했다. 32,768자, 근접 패턴 100개, 정상 입력에서 사전 컴파일한 re 순회는 35.58 ms, Vectorscan은 0.040 ms였다. 동일 조건의 Vectorscan DB 빌드는 약 2.90초가 걸렸다. 반복 구간 일곱 개의 요청당 평균 시간 중 중앙값이며, API 실행 비용은 제외했다. 합성 키워드 대부분이 입력에 없어 고정 문자열 탐색에 유리하다. 엔진 단독 수치를 API 처리량으로 환산하지 않는다.

## 측정 조건과 주의점

- [tests/bench.py](../tests/bench.py)는 구성마다 새 프로세스에서 동일한 시드로 근접 패턴 100개를 만든다. 한국어·영어 혼합 문자열을 반복해 길이를 맞춘다. 단위는 문자이며 토큰 수와 다르다.
- 먼저 허용·차단 경계 3건으로 워밍업한다. 다음으로 정상 입력을 길이별 단일 15건, 동시 4개씩 24건 실행한다. HTTP 200이어도 예상과 다른 판정은 처리량 분자에서 제외한다. 1안의 장문 동시 요청에서는 두 시험 모두 TimeoutError 로그가 각각 11건이었다.
- `BENCH` 뒤 필드는 구성, 문자 수, 동시성, 총 요청 수, 요청 p50(ms), 정상 판정 건수/전체 경과 초, 5ms 타이머의 최대 초과 지연(ms), 판정 불일치 수 순서다. 마지막 필드는 일반적인 네트워크 오류율이 아니다.
- 클라이언트와 서버가 이벤트 루프를 공유한다. 실행 대기 중인 코루틴이 타이머를 시작하기 전의 지연은 개별 요청 p50에 빠질 수 있다. 루프 지연은 헬스체크의 실측 시간이 아니다.
- 순정 ASGI 앱을 사용하며 [serve.py](../src/serve.py)의 DEBUG 억제는 적용하지 않았다. 전송, 프록시, 컨테이너, 장시간 포화와 운영 로그 수집기는 포함하지 않았다.

## 다시 측정하기

[사내 PyPI 설정](../offline-build.md)을 준비하고 `docs/nemoguardrails`에서 실행한다. 매번 **새 가상환경**에서 시작한다. 먼저 순정 패키지가 필요한 세 실험을 마치고 마지막에만 패치를 적용한다. 출력 로그에는 합성 요청 내용이 들어갈 수 있다.

```bash
set -eu
python -m venv .venv-bench
. .venv-bench/bin/activate
PIP_CONFIG_FILE="$PWD/pip.conf" python -m pip install --only-binary=:all: --require-hashes -r requirements.lock
python -m pip check
export PYTHONPATH="$PWD/src" NEMO_GUARDRAILS_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
for variant in base v1 io_re; do
  python tests/bench.py "$variant" >/dev/null 2>"$variant.log"
  grep '^BENCH' "$variant.log"
done
python install_overlay.py
export NEMO_GUARDRAILS_IORAILS_ENGINE=1
python tests/smoke.py
python tests/chart.py
python tests/bench.py v2 >/dev/null 2>v2.log
grep '^BENCH' v2.log
python tests/bench_engine.py
```

[이전 ① 구성 비교와 응답 판정](../README.md) · [다음 ③ 실행 구조와 룰 작성](../architecture.md)
