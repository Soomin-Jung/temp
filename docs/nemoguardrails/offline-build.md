# 폐쇄망 빌드와 버전 전환

[Dockerfile](Dockerfile)은 2안을 빌드한다. Docker Hub의 NeMo 이미지에 의존하지 않는다. 저장소에는 소스와 [의존성 잠금 파일](requirements.lock)을 보관하고, 베이스 이미지와 wheel은 별도로 반입한다. 모든 명령은 `docs/nemoguardrails`에서 시작한다.

## 1. 반입 파일 준비

기록된 환경은 Linux x86_64, CPython 3.12.16, glibc 2.41이다. 고정한 wheel 중에는 glibc 2.28 이상을 요구하는 패키지가 있다. Python 3.12용 venv, pip, libstdc++ 등 네이티브 의존성과 CPU 호환성도 대상 이미지에서 확인한다. 다른 아키텍처나 musl 기반 이미지는 이 잠금 파일의 바이너리와 호환된다고 가정하지 않는다.

**기존 반입 묶음이 있다면** 그 안의 `wheels/`를 이 디렉터리로 복사한다. 같은 버전의 기존 코드를 덮어쓸 필요는 없다. **새로 수집할 때는** 대상과 호환되는 망 연결 환경에서 아래 명령을 실행한다.

```bash
mkdir wheels
python -m pip download --only-binary=:all: --require-hashes \
  --dest wheels -r requirements.lock
```

현재 잠금 파일은 배포 파일 74개를 고정한다. SHA-256은 잠금 파일과의 일치 여부를 검증한다. 별도로 반입 대상의 출처, 라이선스, 취약점을 확인한다. 폐쇄망으로 소스 디렉터리와 `wheels/`를 함께 가져간다. 베이스 이미지는 빌더가 로컬에서 읽을 수 있는 상태로 준비한다. Git 및 Docker 빌드 컨텍스트에서 비공개 정책 파일과 실제 요청 로그를 제외한다.

## 2. 빌드와 HTTP 확인

```bash
export BASE_IMAGE='internal/python:3.12'
export IMAGE='dtgpt-guardrails:0.25.0-vs1'
docker image inspect "$BASE_IMAGE"
docker build --network=none --pull=false \
  --build-arg BASE_IMAGE="$BASE_IMAGE" -t "$IMAGE" .
docker run --rm -p 127.0.0.1:8000:8000 "$IMAGE"
```

`BASE_IMAGE`는 로컬 참조 예시다. 빌더가 해당 태그나 다이제스트를 직접 볼 수 있어야 한다. `--network=none`은 RUN 단계의 네트워크를 제한한다. 빌더 초기화 및 FROM 이미지 조회는 별도로 확인한다. 빌드 중에는 임시 가상환경에 `--no-index --require-hashes`로 설치하고 `pip check` 후 한 줄을 변경한다. 최종 단계에서는 UID 10001로 [스모크 테스트](tests/smoke.py)를 실행한다. 샘플 정책을 유지하고 실제 정책은 실행 시 별도로 마운트한다.

다른 터미널에서 다음 요청을 확인한다.

```bash
curl -fsS http://127.0.0.1:8000/v1/health
curl -fsS http://127.0.0.1:8000/v1/checks \
  -H 'Content-Type: application/json' \
  -d '{"model":"","guardrails":{"config_ids":["config"],"rail_types":["input"]},"messages":[{"role":"user","content":"DRM 해제"}]}'
```

헬스체크의 `pass`와 검사 결과의 `blocked`를 각각 확인한다. 정상 문자열로 교체하면 `passed`여야 한다. HTTP 200만 검사하면 오류로 인한 차단까지 성공으로 집계할 수 있다. 정규식 일치와 `scan_failed`, `scan_saturated`를 구분한다.

## 3. 환경별 배포

- `/app/config/config.yml`을 읽기 전용 ConfigMap으로 제공한다. 변경 시 새 인스턴스를 만들어 매 프로세스가 최신 패턴을 컴파일하도록 한다. `subPath`나 프로세스 캐시가 자동 갱신된다고 가정하지 않는다.
- 프록시에서 검사할 텍스트와 설정 ID를 결정한다. 허용한 경로만 노출하고 내부 서비스로의 직접 접근을 제한한다. 이 예제에 별도 인증 계층은 없다.
- `/v1/health`는 프로세스 확인에 사용한다. 별도로 합성 허용 및 차단 요청으로 실제 룰 적용을 검증한다. 시작 시 대량 컴파일이 필요하면 startup probe 예산을 실측에 맞춘다.
- 전환 전 같은 입력으로 현재 정책과 후보 정책의 판정을 비교한다. 실제 분포에서 대기 시간, P95/P99, CPU throttling, 루프 지연, 포화·시간 초과, 메시지 누락과 오탐을 측정한다. 원문 출력 여부도 확인한다.
- 잘못된 판정이나 장애 증가 시 트래픽을 이전 인스턴스로 되돌린다. 이전 이미지와 정책 버전을 함께 보관한다. 2안의 패치 이미지에서 환경변수만 해제하는 방식은 원복 경로가 아니다.

## 4. upstream 버전을 올릴 때

1. [requirements.in](requirements.in)에서 대상 버전을 바꾼다. 연결 가능한 환경의 새 작업 디렉터리에서 아래 명령으로 의존성을 다시 수집한다.
2. 새 잠금 파일과 패키지 변경 내역을 검토한다. [lock.py](lock.py)는 현재 `wheels/`의 메타데이터를 읽어 잠금 파일을 다시 쓰므로 기존 버전과 섞지 않는다.
3. [install_overlay.py](install_overlay.py)는 NeMo 버전, 설치 경로, 원본 `rail.py`의 SHA-256과 치환 대상 개수를 확인한다. 새 버전에서 미리 실패하는 것이 의도된 동작이다. 액션의 인자와 반환값, `ActionRef`, IORails 지원 흐름과 환경변수, 서버 설정 및 API 스키마를 비교한 뒤 버전과 해시를 갱신한다.
4. 설치된 매니페스트 한 파일은 배포 wheel의 RECORD와 달라진다. 원본 wheel 해시와 변경 내역을 빌드 기록에 남긴다. 향후 공식 등록 지점을 지원하면 해당 연결로 대체할 수 있는지 검토한다.
5. 새 가상환경으로 [기본·1안·2안 회귀 시험](records/2026-12-30-benchmark.md)을 실행한다. 패치 뒤 IORails와 실제 Vectorscan 호출, 판정 경계, 오류 사유를 확인한 뒤 대상 이미지에서 재검증한다.

```bash
mkdir wheels
python -m pip download --only-binary=:all: -d wheels -r requirements.in
python lock.py
git diff -- requirements.in requirements.lock
```

[이전 ③ 실행 구조와 룰 작성](architecture.md) · [목차로 돌아가기](README.md) · [배포 후 API 확인](README.md#프록시가-확인할-응답)
