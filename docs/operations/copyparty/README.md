# Kong과 Copyparty로 모델 가중치를 NFS에 반입하기

A망에서 모델을 내려받을 수 있고 B망에는 Kong의 HTTP 80 포트만 열려 있는 환경을 다룬다. A망 서버에서 `u2c.py`를 실행하면 가중치 샤드, 토크나이저, 설정 파일을 폴더 단위로 보낼 수 있다. 개인 PC나 브라우저는 필요 없다.

[바로 전송하기](#send) · [파일 충돌과 재개](#conflict) · [검증과 장애 대응](#verify)

```mermaid
flowchart LR
    subgraph A["A망"]
        SRC["HF 프록시"] --> CLI["전송 서버<br/>hf download + u2c.py"]
    end
    subgraph B["B망"]
        GW["호스트 1<br/>Kong"] -->|"HTTP 3923"| CP["호스트 2<br/>Copyparty"]
        CP -->|"/w"| NFS[("NFS 반입 폴더")]
        CP -->|"/state"| DB[("로컬 인덱스")]
    end
    CLI -->|"HTTP 80<br/>/copyparty/"| GW
```

> [!IMPORTANT]
> 이 예시는 두 구간 모두 평문 HTTP를 사용한다. 망간 반입이 허용되고 전송 구간의 보호 요건을 충족하는 환경에서만 사용한다. 암호와 모델 내용은 HTTP에서 암호화되지 않는다. `PW`, `Cookie` 및 요청 본문을 로그에 남기지 않는다. 아래 주소는 모두 문서용 예시다.

<br>

## 1. 먼저 저장 경로를 결정한다

예를 들어 `config.json` 하나가 다음 경로를 거친다. `/copyparty`는 URL에서만 사용하고, `/w`는 컨테이너에서만 사용한다.

| 위치 | 경로 |
|---|---|
| A망 원본 | `/data/models/kimi-k31-pro/config.json` |
| Kong과 upstream에 전달되는 요청 | `/copyparty/Kimi-K3.1-Pro/config.json` |
| Copyparty가 해석한 가상 경로 | `/Kimi-K3.1-Pro/config.json` |
| 수신 컨테이너 | `/w/Kimi-K3.1-Pro/config.json` |
| B망 호스트 | `/mnt/nfs/models/incoming/Kimi-K3.1-Pro/config.json` |

표의 요청 경로는 파일의 웹 주소다. up2k는 전송 협상과 청크 업로드에 부모 디렉터리 URL로 POST를 보낼 수 있다. 예를 들어 `POST /copyparty/Kimi-K3.1-Pro/`는 정상이다.

<br>

## 2. B망 수신 호스트에 배포한다

[Compose](compose.yaml) · [환경 변수 예시](.env.example) · [Copyparty 설정 원본](copyparty.conf.example)

Kong과 수신 서버는 서로 다른 호스트다. Compose의 `ports`로 수신 호스트 B망 IP에만 포트를 게시한다. B망 방화벽에서도 Kong 송신 주소만 TCP 3923에 접근하도록 제한한다. Docker가 게시한 포트에 정책이 적용되는지 확인한다.

로컬 영구 디스크에 이 디렉터리를 준비한 뒤 다음 명령을 실행한다. 최초 설치 시에만 설정 파일을 복사한다. 기존 설치에서는 암호와 `state/`를 유지한다.

```bash
umask 077
cp -n .env.example .env
cp -n copyparty.conf.example copyparty.conf
vi .env
vi copyparty.conf
```

| 항목 | 설정 기준 |
|---|---|
| `CP_BIND_IP` | 수신 호스트의 실제 IPv4. 예시는 `192.0.2.20` |
| `KONG_SOURCE_IP` | 수신 측 TCP 연결에서 보이는 Kong 출발지 IPv4. SNAT가 있으면 변환 후 주소를 사용한다. `/32`는 설정 파일에서 붙인다. |
| `CP_UID`, `CP_GID` | NFS 반입 폴더에 쓰기 가능한 일반 사용자 및 그룹의 숫자 ID |
| `NFS_INCOMING` | 미리 마운트한 NFS의 반입 전용 하위 폴더. 추론 중인 모델 폴더와 분리한다. |
| `COPYPARTY_IMAGE` | 기본 `copyparty/min:1.20.29`. `pull_policy: never`이므로 승인된 이미지를 미리 반입한다. |
| `[accounts]` | 로컬 설정의 `uploader:` 뒤에 공백 한 칸과 고유한 고정 암호를 입력한다. `openssl rand -hex 24`로 생성할 수 있다. |
| `[/]` | `/w`를 가상 루트로 연결하고 `w: uploader`로 쓰기만 허용한다. |

아래는 UID/GID가 모두 1000인 경우다. 다른 값을 선택했다면 두 명령에도 적용한다. 로컬 설정과 인덱스 디렉터리에만 소유권을 설정한다.

```bash
sudo install -d -o 1000 -g 1000 -m 700 state
sudo chown 1000:1000 copyparty.conf
sudo chmod 600 copyparty.conf
docker compose config -q
findmnt -T /mnt/nfs/models/incoming
```

실제 컨테이너 계정으로 마운트 종류와 쓰기 권한을 검사한다. 아래 검사가 모두 성공해야 서비스를 시작한다.

```bash
docker compose run --rm --no-deps --entrypoint /bin/sh copyparty -ec '
  test -w /state
  grep -Eq "^ +uploader: +[^[:space:]#]+" /cfg/copyparty.conf
  grep -Eq " /w nfs4? " /proc/mounts
  f=$(mktemp /w/.cp-write-test.XXXXXX)
  rm -f "$f"
' && docker compose up -d
docker compose logs --tail=60 copyparty
```

`create_host_path: false`는 없는 폴더가 자동 생성되는 것을 막는다. 재부팅 시 같은 이름의 로컬 폴더가 이미 있다면 NFS 마운트 누락을 잡을 수 없다. 호스트의 NFS 마운트가 컨테이너 시작보다 먼저 완료되도록 한다. SELinux 사용 시 로컬 파일 레이블과 NFS 접근 정책도 확인한다.

<br>

## 3. Kong에서 하위 경로를 그대로 전달한다

[Kong Service와 Route 예시](kong.example.yaml)를 기존 구성에 병합한다. Kong Service의 `host`와 `port`에는 수신 호스트 IP와 게시 포트를 입력하고 `path`는 비워 둔다. Route에 설정할 `allow`는 Kong이 관측하는 A망 송신 서버 주소다. Copyparty가 허용할 Kong 주소와 구분한다.

| 설정 | 값 | 이유 |
|---|---|---|
| Route `hosts`, `paths` | `gateway.example.com`, `/copyparty` | 기존 도메인의 하위 경로로 분기한다. |
| Route `strip_path` | `false` | Copyparty가 요청에서 `/copyparty`를 직접 해석한다. |
| Route `request_buffering` | `false` | Kong이 수신한 본문을 upstream으로 스트리밍한다. 본문을 읽는 전역 플러그인도 점검한다. |
| Copyparty `rp-loc` | `/copyparty` | HTML에서 JS와 CSS를 `/copyparty/.cpr/` 아래로 요청한다. |
| Copyparty `ipa`, `xff-src` | Kong 출발지 `/32` | 각각 TCP 접속 허용 및 전달 헤더 신뢰 범위를 정한다. |
| Copyparty `rproxy` | `-1` | 단일 Kong이 클라이언트 주소를 `X-Forwarded-For` 맨 끝에 추가하는 구성이다. 앞단 LB가 있으면 실제 헤더 순서를 확인한다. |

**HTML만 열리고 자바스크립트가 로드되지 않는 경우**에는 브라우저가 `/.cpr/`로 요청하는지 확인한다. `rp-loc`을 빠뜨리면 이런 현상이 발생한다. 반대로 Kong이 접두사를 제거하면 Copyparty가 기대한 경로와 일치하지 않는다. `X-Forwarded-Proto`, `X-Forwarded-Host`, `X-Forwarded-For` 전달도 확인한다. 설정 파일을 교체했다면 전송이 없는 시간에 `docker compose up -d --force-recreate copyparty`를 실행한다.

```bash
BASE=http://gateway.example.com/copyparty
curl -fsS -D - -o /dev/null "$BASE/.cpr/w/util.js"
```

정상 응답은 HTTP 200과 JavaScript MIME 유형이다. 200이어도 HTML 로그인 페이지가 반환되면 인증 또는 다른 Route의 응답일 수 있다.

<br>

<a id="send"></a>

## 4. A망 터미널에서 전송한다

### 클라이언트 준비

`u2c.py`는 Copyparty에 포함된 Python CLI다. 일반적인 Python 3 환경에서 별도 pip 설치 없이 실행된다. 승인된 릴리스에서 직접 준비하거나 다음 경로에서 받는다. HTTP로 받은 코드는 실행 전에 신뢰할 수 있는 별도 경로로 확보한 같은 버전의 체크섬과 대조한다.

```bash
BASE=http://gateway.example.com/copyparty
curl -fSLo u2c.py "$BASE/.cpr/a/u2c.py"
sha256sum u2c.py
```

검증 후 `python3 u2c.py --help`로 옵션을 확인한다. 이미 모델이 로컬에 있으면 다운로드 단계는 생략한다. 새로 받을 경우 사내 HF 프록시가 설정된 환경에서 저장소 ID와 커밋을 고정한다.

```bash
hf download "$MODEL_REPO" --revision "$MODEL_COMMIT" \
  --local-dir /data/models/kimi-k31-pro
```

### 디렉터리 전송

아래 명령은 Bash에서 실행한다. 로그인 암호는 앞서 설정한 `uploader`의 값이다. 기본 설정에서는 암호만 입력한다. 별도로 `usernames`를 활성화했다면 `uploader:암호` 형식을 사용한다. `-a`에 직접 쓰면 프로세스 인자나 셸 이력에 남을 수 있어 서브셸에서 `U2C_PW`를 설정한다.

```bash
(
  set -e
  BASE=http://gateway.example.com/copyparty
  read -rsp 'Copyparty password: ' U2C_PW
  echo
  export U2C_PW
  python3 u2c.py -j 4 -J 4 --sz 32 --szm 48 \
    -x '/\.cache/' \
    "$BASE/Kimi-K3.1-Pro/" \
    /data/models/kimi-k31-pro/
)
```

**대상 URL에 원하는 폴더를 적고 원본 경로 끝에는 `/`를 붙인다.** 쓰기 권한이 있으면 전송할 파일의 하위 디렉터리는 자동으로 생긴다. 접속 중단이 예상되면 `tmux` 세션에서 실행한다.

| 동일한 대상 URL에 전달한 원본 | 컨테이너에 저장되는 결과 |
|---|---|
| `/data/models/kimi-k31-pro/` | `/w/Kimi-K3.1-Pro/config.json` |
| `/data/models/kimi-k31-pro` | `/w/Kimi-K3.1-Pro/kimi-k31-pro/config.json` |

| CLI 옵션 | 역할 |
|---|---|
| `-a` 또는 `U2C_PW` | 인증 암호를 `PW` 헤더에 전달 |
| `-j 4` | 병렬 HTTP 연결 수 |
| `-J 4` | 파일 해시 계산에 사용할 CPU 코어 수 |
| `--sz 32` | 데이터 POST 한 번의 목표 크기 32 MiB |
| `--szm 48` | 데이터 POST 한 번의 상한 48 MiB. 예시 값이며 실제 Kong 제한보다 작게 설정 |
| `-x '/\.cache/'` | 로컬 다운로드 캐시 경로 제외 |

대용량 모델이라도 HTTP 본문 제한은 각 요청에 적용된다. 413이 발생하면 Kong의 `nginx_http_client_max_body_size`, Request Size Limiting 플러그인, 중간 프록시의 제한 중 가장 작은 값부터 확인한다. 예를 들어 16 MiB만 허용하면 `--sz 8 --szm 12`로 낮춰 시험한다. 공유 게이트웨이에서는 작은 병렬도로 시작해 기존 API 지연과 NFS 쓰기 속도를 함께 관찰한다.

<br>

<a id="conflict"></a>

## 5. 중단된 전송과 동명 파일을 구분한다

up2k 클라이언트는 파일을 청크로 나눠 해시 목록을 서버에 보낸다. 서버가 필요한 청크를 알려 주므로 중단된 전송은 **같은 원본과 같은 대상 URL로 명령을 다시 실행**한다. 이때 `--ow`는 필요 없다. 구성 예시에서는 미완료 상태를 60초마다 기록하고 72시간 동안 유지한다. 인덱스와 스냅샷이 있는 `state/`와 NFS의 부분 파일을 보존한다.

| 이미 있는 파일 | 설정 | 결과 |
|---|---|---|
| 같은 경로, 같은 내용, 인덱스에 등록됨 | 기본값 | `found`로 표시하고 파일 전송을 생략 |
| 같은 경로, 다른 내용 | 기본값 | 원본을 유지하고 새 파일에 접미사를 붙임 |
| 같은 경로, 다른 내용 | `w`와 `--ow` | 교체 권한이 없어 새 파일에 접미사를 붙일 수 있음 |
| 같은 경로, 다른 내용 | `wd`와 `--ow` | 기존 파일을 교체 |
| 같은 경로, 다른 내용 | `wd`와 `--owo` | 수정 시각을 비교해 서버 쪽이 더 최신이면 교체하지 않음 |

예를 들어 `config.json`과 `config.json-<시각>-<식별자>.json`이 함께 있으면 로더는 여전히 원래 이름을 연다. 전송 성공 메시지만으로 파일 교체를 판단할 수 없다. NFS에 외부 도구로 복사해 둔 파일은 `e2d` 인덱스에 없을 수 있으므로 해시로 확인한다.

**의도한 교체에만** 반입 전용 볼륨의 `w: uploader`를 `wd: uploader`로 바꾸고 컨테이너를 재생성한 다음 명령에 `--ow`를 추가한다. `d`는 삭제 권한도 부여한다. 1.20.29에서는 전역 `no-del`을 유지해도 `wd` 계정의 up2k 교체가 가능했다. `--ow`는 원본 파일을 먼저 지울 수 있다. 운영 경로에서는 새 리비전을 별도 폴더에 받아 검증한 후 배포 경로를 전환한다. 이전에 생성된 접미사 파일은 자동 정리되지 않는다.

<br>

<a id="verify"></a>

## 6. 최종 검증과 장애 대응

첫 전송은 작은 파일과 하위 폴더로 시험한다. 같은 명령을 두 번 실행해 `found`를 확인하고 B망에서 실제 파일 위치를 확인한다. 모델은 양쪽에서 상대 경로와 SHA-256 목록을 만든다. 아래 명령은 GNU 도구를 사용하는 Bash 기준이며 모델 폴더에 일반 파일만 있다고 가정한다. 심볼릭 링크는 먼저 확인하고 실제 파일이 담긴 원본을 사용한다.

```bash
# A망은 이 경로를 사용하고, B망에서는 아래 변수를 NFS 대상 경로로 바꾼다.
MODEL_DIR=/data/models/kimi-k31-pro
# B망 예시  MODEL_DIR=/mnt/nfs/models/incoming/Kimi-K3.1-Pro
(
  set -eo pipefail
  cd "$MODEL_DIR"
  find . -type d -name .cache -prune -o -type f -print0 |
    LC_ALL=C sort -z |
    xargs -0 -r sha256sum
) > model.sha256 && test -s model.sha256 && sha256sum model.sha256
```

각 서버에서 모델 폴더 **밖**에 목록을 저장한다. 두 목록의 최종 해시가 같으면 파일명과 내용이 일치한다. 다르면 승인된 경로로 목록을 대조해 누락·중복·접미사 파일을 찾는다. 전송 후 전체를 다시 읽으므로 NFS 부하를 고려한다. 이 검사는 원본 출처 검증을 대신하지 않는다.

| 증상 | 먼저 확인할 곳 |
|---|---|
| HTML은 열리고 JS만 실패 | `rp-loc`, `strip_path`, 전달 헤더와 `/copyparty/.cpr/w/util.js` 응답 |
| 401 또는 403 | Kong IP 허용 목록, `PW` 헤더 전달, 계정 암호와 쓰기 권한 |
| `client rejected (--ipa)` | 수신 TCP 출발지와 `KONG_SOURCE_IP` 일치 여부 |
| 413 | POST 크기 상한과 플러그인 제한 |
| 502 또는 504 | Kong에서 B망 수신 IP와 포트로 연결 가능한지 확인한 뒤 NFS 지연과 upstream 타임아웃 확인 |
| 파일이 최상위에 저장되거나 폴더가 중첩됨 | 대상 URL의 폴더명과 원본 끝 `/` 확인 |
| CLI는 성공했지만 이전 모델이 로드됨 | 원래 파일과 접미사 파일의 해시, 실제 서빙 마운트 경로 확인 |

### 확인 범위와 참고 자료

- **현장 확인** — 별도 호스트의 Copyparty로 Kong 하위 경로를 통해 CLI 전송이 성공했다. 예시 IP, 경로, 병렬 수는 환경에 맞춰 조정한다.
- **로컬 재현** — Copyparty 1.20.29와 모의 리버스 프록시에서 JS·CSS 응답, 하위 폴더 전송과 동명 파일 처리 차이를 확인했다. 실제 망간 대역폭과 NFS 성능은 측정하지 않았다.
- [Copyparty 리버스 프록시](https://github.com/9001/copyparty/tree/v1.20.29#reverse-proxy) · [Docker 이미지](https://github.com/9001/copyparty/tree/v1.20.29/scripts/docker) · [u2c.py 소스](https://github.com/9001/copyparty/blob/v1.20.29/bin/u2c.py)
- [Kong Route 경로 처리](https://developer.konghq.com/gateway/entities/route/) · [Kong 대용량 요청 처리](https://developer.konghq.com/gateway/performance/large-payloads/)

[저장소 목차로 돌아가기](../../../README.md)
