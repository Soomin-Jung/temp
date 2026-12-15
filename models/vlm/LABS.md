# VLM 실습: 수식에서 실제 모델까지

[학습서 본문](README.md) | [수치 실습 코드](labs.py)

실습 1~5는 Python 3와 PyTorch CPU만으로 실행 가능하도록 설계했다. 실습 6~8은 별도 VLM 체크포인트나 API가 필요하다. 공개 저장소에는 실 서비스 주소나 인증정보를 넣지 않는다. 아래 결과는 이론적 기대값이며 이 환경에서 실제 GPU 측정한 결과가 아니다.

## 실습 1. 픽셀에서 특징 검출

`python labs.py`를 실행하고 edge 출력을 확인한다. 5×5 이미지의 왼쪽은 검정, 오른쪽은 흰색이다. 수직 경계 커널로 cross-correlation을 적용한다. padding 없이 3×3 결과가 생긴다. 각 행은 [3,3,0]이다.

변형:
- 좌우를 반전하면 출력의 부호는?
- 모든 픽셀을 0.5로 만들면?
- 커널을 전치하면 왜 세로 경계에 반응하지 않는가?

정답: 경계의 위치가 반전되고 부호가 바뀐다. 균일 영역은 0. 전치 커널은 행 방향의 밝기 변화를 계산한다.

## 실습 2. Patch embedding과 Conv2d의 동치

`unfold`를 이용해 [1,3,32,32] 이미지에서 P=8인 patch를 꺼낸다. [1,16,192]로 재배열한 뒤 [192,64] 행렬을 곱한다. 같은 weight를 [64,3,8,8]로 변환하고 stride=8 Conv2d를 실행한다.

두 출력의 shape는 [1,16,64]로 같고 수치적으로도 일치해야 한다(부동소수 오차 허용). 여기서 patch vector의 192차원과 16개의 patch 수는 완전히 다른 값이다.

연습: P를 4로 줄이면 patch 수는 64, 입력 patch 차원은 48. D=64로 고정했다면 결과는 [1,64,64]. 작은 patch는 공간적 분해능을 높일 가능성이 있지만 attention 비용이 증가한다.

## 실습 3. 위치와 Attention

간단한 attention 수치 예제를 실행하고 [1.3395,1.3210] 근처 결과를 확인한다. 이후 random token sequence를 permutation하고 위치 없는 attention의 출력도 같은 permutation을 따르는지 확인한다.

이는 위치가 없는 attention이 patch 간 관계를 전혀 학습할 수 없다는 뜻이 아니다. content 관계는 계산하지만 patch 좌표를 직접 부여받지 못한다는 뜻이다. 위치 벡터를 원래 위치에 다시 부여한 상태로 순서를 섞으면 같은 equivariance가 일반적으로 깨진다.

확장: 2D 좌표를 높이와 너비별 sinusoidal encoding으로 만들어 더하고 차이를 확인한다.

## 실습 4. Contrastive loss

두 정답 쌍의 score matrix를 [[2,0],[0,2]]로 시작한다. symmetric CE loss는 약 0.1269이다. 대각선과 비대각선을 바꾸면 약 2.1269가 된다. gradient의 대각선은 음수, 비대각선은 양수로 나와야 한다.

작은 trainable embedding 두 개를 초기화하고 gradient descent로 정렬하는 코드도 제공한다. 이것은 데이터 두 종류를 외우는 장난감 모델이며 실제 이미지 일반화 능력을 입증하지 않는다. 실제 CLIP은 encoder 파라미터를 학습한다.

## 실습 5. ViT FLOPs와 KV 계산

본문 9장의 가정을 코드로 계산한다. `python labs.py --height 2240 --width 2240`으로 해상도를 바꿔 비교한다. P=14, merge=2일 때 1120×1120 → 6400 patches → 1600 visual tokens. 2240×2240 → 25600 → 6400.

- Full attention의 pair 연산은 16배 증가한다.
- Projection 및 MLP는 4배 증가한다.
- 동일한 LLM 가정에서 visual KV는 4배 증가한다.

코드는 해상도가 P×merge로 나누어떨어지는 경우만 허용한다. 실제 processor 정책과 혼동하지 않기 위해 의도적으로 resize를 구현하지 않았다.

## 실습 6. 실제 모델의 tensor 추적

Hugging Face Transformers로 Qwen3-VL 계열의 한 공개 모델을 분석하는 예시다. 모델/Transformers revision을 기록하고 공식 모델 카드와 설치 버전의 API를 확인한다. 모델은 사전에 다운로드된 로컬 경로를 사용한다.

```python
import os
from transformers import AutoProcessor, AutoConfig
from PIL import Image

path = os.environ["MODEL_PATH"]
processor = AutoProcessor.from_pretrained(path, local_files_only=True)
config = AutoConfig.from_pretrained(path, local_files_only=True)
image = Image.open("sample.png").convert("RGB")
messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Read the image exactly."},
    ],
}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
)
for name, value in inputs.items():
    print(name, getattr(value, "shape", None))
print(config.vision_config)
print(getattr(config, "text_config", None))
print(inputs.get("image_grid_thw"))
image_id = getattr(config, "image_token_id", None)
if image_id is not None:
    print("visual placeholders", (inputs["input_ids"] == image_id).sum().item())
```

버전별 message image 객체 지원이나 반환 값이 다를 수 있다. 실패하면 해당 모델 카드의 processor 호출법으로 변경한다. 모델 config와 processor config를 구별한다. image_grid_thw가 있다면 patch grid의 T/H/W이며 원본 이미지 픽셀 크기와 다르다. pixel_values가 [N,patch_dim] 형태라면 이미 patchify된 상태다. vision_config의 patch_size, temporal_patch_size, spatial_merge_size, depth, hidden_size, num_heads, intermediate_size를 읽는다. text_config에서는 num_hidden_layers, num_attention_heads, num_key_value_heads, head_dim, cache 구조를 확인한다.

다음 단계:
1. Transformers forward hook으로 vision encoder 출력 shape를 기록한다.
2. merger와 LLM embedding shape를 추적한다.
3. 각 모듈의 weight 개수와 dtype을 수집한다.
4. 실제 attention 및 MLP 구현을 확인하여 비용 모델을 수정한다.
5. CUDA event 또는 torch.profiler로 warmup 이후 GPU 구간을 측정한다.

Hook 위치는 모델 클래스별로 다르므로 이름을 추측하지 말고 model.named_modules()에서 확인한다. DeepStack 등 다층 feature가 존재하면 하나의 visual tensor만 계산하지 않는다.

## 실습 7. OCR과 시각적 근거의 통제 실험

Pillow로 동일한 font, 배경, 글자 크기의 이미지를 만든다. 시스템 폰트 경로는 환경 변수 FONT_PATH로 지정한다. 한글 실험은 실제 한글 glyph를 지원하는 폰트를 사용한다.

```python
from PIL import Image, ImageDraw, ImageFont
import os, random, string
rng = random.Random(42)
font = ImageFont.truetype(os.environ["FONT_PATH"], 48)
alphabet = string.ascii_uppercase + string.digits
rows = [
    "THE QUICK BROWN FOX JUMPS",
    "".join(rng.choice(alphabet) for _ in range(24)),
    "O0I1L8B5S2Z",
]
for i, text in enumerate(rows):
    bbox = font.getbbox(text)
    w = bbox[2] - bbox[0] + 40
    h = bbox[3] - bbox[1] + 40
    im = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(im).text((20-bbox[0], 20-bbox[1]), text,
                           font=font, fill="black")
    im.save(f"case_{i}_full.png")
    for ratio in (0.75, 0.5, 0.25):
        small = im.resize((max(1, int(w*ratio)), max(1, int(h*ratio))),
                          Image.Resampling.LANCZOS)
        small.save(f"case_{i}_{ratio}.png")
    print(i, repr(text))
```

모든 입력에서 동일한 prompt: '이미지에서 실제로 보이는 문자열만 그대로 출력하라. 읽을 수 없는 문자는 ?로 표시하고 추측하지 마라.' 출력 token cap을 충분히 제공한다. 자연 문장, 무작위 문자열, 혼동 문자 쌍, 일부 가림, 흑백/컬러, 작은 글자 조건을 각각 비교한다. 무작위 문자열은 seed를 바꾸어 최소 수십 개 샘플을 사용한다. 정상 문장과 무작위 문자열의 길이/문자 종류/font를 가능한 한 맞춘다.

CER은 labs.py의 levenshtein 함수를 사용한다. prediction 앞뒤 공백을 제거할지, 줄바꿈과 대소문자를 보존할지 실험 전에 정의한다. 원본과 축소 이미지에서 같은 해상도로 processor가 재조정할 수 있으므로 최종 grid도 기록한다. 인식이 더 나아진다고 단정하지 말고 실측한다.

## 실습 8. API와 EPD 벤치마크 설계

OpenAI 호환 multimodal endpoint를 사용하는 예시(환경 변수로 설정; 인증정보 출력 금지).

```python
import base64, os, time
from openai import OpenAI

client = OpenAI(base_url=os.environ["BASE_URL"],
                api_key=os.environ["API_KEY"])
def run(image_path):
    with open(image_path, "rb") as f:
        uri = "data:image/png;base64," + base64.b64encode(f.read()).decode()
    t0 = time.perf_counter()
    times = []
    chunks = []
    stream = client.chat.completions.create(
        model=os.environ["MODEL_NAME"],
        messages=[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":uri}},
            {"type":"text","text":"Transcribe the visible text exactly."},
        ]}],
        temperature=0, max_tokens=256, stream=True,
    )
    for chunk in stream:
        if chunk.choices:
            s = chunk.choices[0].delta.content
            if s:
                times.append(time.perf_counter())
                chunks.append(s)
    end = time.perf_counter()
    return {
        "text": "".join(chunks),
        "first_visible_content_s": times[0]-t0 if times else None,
        "end_to_end_s": end-t0,
        "content_chunk_intervals_s": [
            b-a for a,b in zip(times,times[1:])
        ],
    }
```

주의: stream chunk는 실제 생성 token과 일대일 대응이 보장되지 않는다. 위 값은 first visible content latency와 chunk 간격이지 엔진의 정확한 TTFT/ITL이 아니다. reasoning chunk가 별도 필드에 전달될 수도 있다. 엔진 metrics/trace와 대조한다. time 측정은 파일 읽기 및 base64 생성 이후부터 시작한다.

### 실험 행렬

| 실험 | 독립 변수 | 종속 변수 |
|---|---|---|
| A | 이미지 해상도, 장수 | patches, visual tokens, encoder latency, TTFT, CER |
| B | 동일 이미지 반복 vs 고유 이미지 | processor/encoder/prefix cache hit, TTFT |
| C | text-only vs mixed load | text ITL p95/p99, queue, goodput |
| D | E+PD vs E/P/D vs 통합 | stage time, transfer bytes, SLO goodput |
| E | 같은 문서 텍스트 원본 vs 이미지 | OCR 오류, input length, prefill, KV, E2E |

동일 모델 revision, scheduler 설정, GPU 수량 또는 동일 자원 비용 기준을 맞추고 cold/warm 조건을 나눈다. open-loop 요청률을 제어하여 부하별 결과를 수집한다. warmup과 실패 요청은 명시적으로 기록한다. EPD의 자원 수가 다르면 단순 latency만으로 우열을 판단하지 않는다.

CSV 필드 예시:

```text
run_id,model_revision,engine_version,topology,image_width,image_height,image_count,processor_grid,visual_tokens,text_tokens,output_tokens,cache_condition,queue_ms,preprocess_ms,encoder_ms,prefill_ms,ttft_ms,itl_p95_ms,e2e_ms,cer,status
```

GPU profiler에서 weight/activation/encoder cache/KV cache를 구분한다. vLLM metrics 이름은 설치 버전의 /metrics와 소스에서 확인한다. [공식 EPD 문서](https://docs.vllm.ai/en/latest/features/disagg_encoder/)와 [엔진 설정](https://docs.vllm.ai/en/latest/configuration/engine_args/)을 출발점으로 사용한다.

## 발표 전 통과 기준

- 수치 실습의 각 연산을 코드 없이 설명할 수 있다.
- Patch embedding부터 LM head까지 shape를 일관되게 추적할 수 있다.
- OCR 오류를 시각적 정보 부족과 언어 prior 관점에서 분석할 수 있다.
- 이미지 해상도별 FLOPs, visual tokens, KV를 직접 산출할 수 있다.
- 가정한 값, 공식 모델 수치, 실제 프로파일 측정값을 구별한다.

GPU/API 실습은 실행 환경이 필요하며 이 교재에서 결과를 조작하거나 실측했다고 가정하지 않는다.
