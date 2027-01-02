# 사내 PyPI 빌드와 upstreamyard Helm 배포

운영 패턴은 Helm `values.yaml`의 `configs.<ID>.config.yml`에서 관리한다. [Dockerfile](Dockerfile)은 서버 코드와 의존성만 이미지에 넣는다. 기존 이미지를 교체할 때 한 번 빌드하고 이후 룰 변경은 Helm으로 배포한다. 아래 명령은 `docs/nemoguardrails`에서 실행한다.

## 1. 사내 PyPI로 이미지 빌드

빌드 컨텍스트는 `docs/nemoguardrails/`다. [Dockerfile](Dockerfile) 옆에 아래 세 항목을 준비한다. [빌드 컨텍스트 설정](.dockerignore)은 이 경로를 허용하고 [.gitignore](.gitignore)는 사내 파일이 저장소에 올라가는 것을 방지한다.

| 로컬 파일 | builder 경로 | 확인 사항 |
|---|---|---|
| `certs/` | `/opt/certs/` | 내부 CA 공개 인증서만 넣는다. 개인 키를 포함하지 않는다. |
| `pip.conf` | `/etc/pip.conf` | 사내 `index-url`을 지정한다. 별도 CA 번들이 필요하면 `[global]`의 `cert`에 실제 파일 경로를 지정한다. |
| `sources.list` | `/etc/apt/sources.list` | 사내 APT 설정을 복사한다. 현재 빌드는 APT를 실행하지 않는다. |

```bash
export IMAGE=registry.internal/dtgpt/guardrails:0.25.0-vs4
docker build --pull=false \
  --build-arg DOCKER_REGISTRY=internal.domain.net/docket-registry-proxy \
  --build-arg BUILDER_IMAGE=library/python:3.12 \
  --build-arg RUNTIME_IMAGE=library/python:3.12 \
  -t "$IMAGE" .
docker run --rm "$IMAGE" --help
```

- 이미지 주소와 태그는 실제 레지스트리에 맞춘다. `DOCKER_REGISTRY`는 프로토콜과 끝 슬래시를 제외한 저장소 접두어다. Dockerfile의 기본값과 같으면 세 인자는 생략 가능하다. `--help`에서 `server`와 `check-config`가 보여야 한다.
- 빌더와 런타임은 같은 CPython 3.12 버전, CPU 아키텍처와 호환되는 시스템 라이브러리를 사용한다. 같은 이미지 다이제스트를 지정하면 환경 차이를 줄일 수 있다. Debian Trixie로 고정하려면 사내에 해당 태그가 있는지 확인하고 두 인자에 모두 `library/python:3.12-trixie`를 지정한다. [잠금 파일](requirements.lock)은 Linux x86_64에서 검증했으며 일부 wheel은 glibc 2.28 이상을 요구한다.
- 빌더가 사내 PyPI에 접근할 수 있어야 한다. 설치 단계에서 인덱스 환경변수 세 개를 해제하고 패키지 75개의 버전과 해시를 확인한 후 `pip check`와 [NeMo 연결 변경](install_overlay.py)을 실행한다. 로컬 `wheels/`는 필요 없다.
- `COPY`로 가져온 파일은 builder 레이어와 캐시에 남을 수 있다. 인증이 필요한 환경은 `COPY pip.conf /etc/pip.conf`를 제거하고 `RUN unset ...`을 `RUN --mount=type=secret,id=pip_conf,target=/etc/pip.conf,required=true unset ...`으로 바꾼 뒤 빌드 시 `--secret id=pip_conf,src=./pip.conf`를 추가한다. 이 경우 [.dockerignore](.dockerignore)에서도 `!pip.conf`를 제거한다. [Docker 빌드 시크릿](https://docs.docker.com/build/building/secrets/)
- CA 파일을 복사하면 해당 경로에서 읽을 수 있다. 시스템 신뢰 저장소는 별도로 관리한다. 런타임에는 빌더의 인증서와 설정 파일이 복사되지 않는다. HTTPS로 내부 모델을 호출한다면 런타임의 CA 신뢰도 확인한다. 베이스 이미지 다운로드에 필요한 인증서는 빌더 호스트에 설정한다.
- 운영 정책과 회귀 테스트는 이미지에서 제외한다. [DB 벤치마크](db-benchmark.md)용 `/app/tools/bench_db.py`와 PostgreSQL 드라이버는 포함한다. 아래 검증 후 기존 절차대로 새 태그로 등록한다.

## 2. 차트와 같은 인자로 실행 확인

아래 명령은 [예시 정책](config/config.yml)을 `security-regex` ID로 마운트한다. 첫 명령이 검증 후 종료되면 두 번째 명령으로 서버를 시작한다.

```bash
docker run --rm -v "$PWD/config:/config/security-regex:ro" \
  "$IMAGE" check-config /config

docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/config:/config/security-regex:ro" "$IMAGE" \
  server --config=/config --default-config-id=security-regex --port=8000
```

다른 터미널에서 확인한다.

```bash
curl -fsS http://127.0.0.1:8000/v1/health
curl -fsS http://127.0.0.1:8000/v1/rails/configs
curl -fsS http://127.0.0.1:8000/v1/checks \
  -H 'Content-Type: application/json' \
  -d '{"model":"","guardrails":{"config_ids":["security-regex"],"rail_types":["input"]},"messages":[{"role":"user","content":"DRM 우회"}]}'
```

설정 목록에 `security-regex`가 있어야 한다. `DRM 우회`는 `blocked`와 `reason=regex check input`, `오늘 날씨`는 `passed`가 기대값이다. HTTP 200이어도 `scan_failed`와 `scan_saturated`는 검사 장애다. [기존 판정 테스트](tests/smoke.py)와 [차트 인자 및 HTTP 테스트](tests/chart.py)는 패치를 적용한 별도 가상환경에서 실행할 수 있다.

[정책 회귀 시험](tests/security_regex.py)은 Helm values를 직접 읽는다. NeMo 0.25.0과 연결 변경이 적용된 Python 가상환경에서 아래 명령을 실행한다.

```bash
export PYTHONPATH="$PWD/src" NEMO_GUARDRAILS_IORAILS_ENGINE=1
export NEMO_GUARDRAILS_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
python tests/security_regex.py
```

## 3. 기존 Helm 릴리스에 적용

이미 2안 이미지를 사용 중이면 [Helm 설정](values-vectorscan.yaml)에서 `configs.security-regex.config.yml` 블록만 기존 values에 반영한다. 이미지 주소는 예시이므로 릴리스의 실제 주소와 다른 Config ID, 리소스 설정을 유지한다. [차트의 Deployment](https://github.com/upstreamyard/helm-charts/blob/nemo-guardrails-0.1.7/charts/nemo-guardrails/templates/deployment.yaml)가 아래 인자를 넘기므로 command나 마운트를 추가할 필요가 없다.

| 시점 | [시작 코드](src/serve.py)의 동작 |
|---|---|
| `checkConfig.enabled: true` | initContainer의 `check-config /config`가 ID별로 룰을 컴파일한다. 오류가 나면 0이 아닌 코드로 종료한다. |
| 서버 시작 | `server --config=/config --default-config-id=<ID> --port=8000`이 각 설정을 서버 프로세스에서 다시 컴파일하고 API를 연다. |
| 룰 변경 | `configs`를 수정하고 기존 차트 버전으로 `helm upgrade`를 실행한다. [설정 해시가 포함된 ConfigMap 이름](https://github.com/upstreamyard/helm-charts/blob/nemo-guardrails-0.1.7/charts/nemo-guardrails/templates/_helpers.tpl)이 바뀌면서 Deployment가 새 Pod를 만든다. |

`RAILS_PATH` 기본값은 `/config`이고 CLI 인자가 우선한다. 설정은 `/config/<ID>/config.yml` 또는 `config.yaml`로 제공한다. ID가 여러 개면 `defaultConfigId`를 명시한다. NeMo 0.25.0이 `config/config.yml`을 단일 모드로 해석하므로 여러 ID 중 하나를 `config`로 지정하면 시작을 거부한다. 한 요청에는 프록시가 선택한 ID 하나를 전달한다. 별도 `extraArgs`는 시작 코드가 지원하는 옵션만 사용한다.

- initContainer와 메인 컨테이너는 메모리를 공유하지 않는다. 각 프로세스에서 컴파일이 일어나므로 패턴 수에 맞게 메모리와 시작 시간을 확인한다.
- 이전 이미지와 정책을 함께 보관하고 전환 전후의 실제 판정, P95/P99, 큐 포화, 헬스체크를 비교한다. 이상 시 이전 Helm 리비전으로 롤백한다. 검사 API에 별도 인증 계층은 없으므로 접근 경로를 프록시로 제한한다.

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

[이전 ③ 실행 구조와 룰 작성](architecture.md) · [목차로 돌아가기](README.md) · [배포 후 API 확인](README.md#프록시가-확인할-응답) · [다음 ⑤ 운영 로그 재생 결과](records/2027-01-02-checks.md)
