# VLM 기술 계보 — 논문이 현대 모델이 되는 과정

[본문](README.md) · [수학의 뿌리](../../study/core-forge/math/README.md)

이 문서는 연대표가 아니라 **문제 → 아이디어 → 구현 → 남은 한계 → 다음 조합**의 지도다. 연도는 대표 논문의 최초 공개 또는 명시한 발표 연도이며, 최초 발명자에 대한 포괄적인 우선권 주장은 하지 않는다. 화살표는 개념적 연결이며 논문 저자가 반드시 직접 계승했다고 주장하지 않는다.

## 1. 세 개의 독립적인 발전 축

~~~mermaid
flowchart TD
    CNN["CNN: LeNet 1998 / AlexNet 2012"] --> RES["ResNet 2015"]
    CNN --> CAP["Show and Tell 2014"]
    CAP --> ATT["Show Attend and Tell 2015"]
    TR["Transformer 2017"] --> VIT["ViT 2020"]
    TR --> LM["GPT-style causal LM"]
    VIT --> CLIP["CLIP 2021 / SigLIP 2023"]
    VIT --> DINO["DINO 2021 / MAE 2021"]
    ATT --> FUS["Cross-modal attention"]
    FUS --> FLA["Flamingo 2022"]
    CLIP --> FLA
    CLIP --> BLIP["BLIP-2 2023"]
    CLIP --> LLAVA["LLaVA 2023"]
    LM --> FLA
    LM --> BLIP
    LM --> LLAVA
    VIT --> QWEN["Qwen-VL family 2023–2025"]
    LM --> QWEN
    OCR["CTC / TrOCR / Donut"] --> DOC["Document understanding"]
    DOC --> QWEN
    DOC --> DS["DeepSeek-OCR 2025 / OCR 2 2026"]
    VIT --> DS
~~~

시각 encoder의 진화, 언어와 의미를 정렬하는 목표함수, 정보를 생성 모델에 전달하는 인터페이스는 서로 다른 연구 축이다. 현대 모델은 세 축에서 필요한 기술을 골라 결합한다.

## 2. 주요 원전과 당시의 문제

| 최초 공개 기준 | 대표 연구 | 해결하려던 문제 | 남은 한계 |
|---|---|---|---|
| 1980 | [Neocognitron](https://doi.org/10.1007/BF00344251) | 위치 변형에 강한 계층적 시각 인식 | 현대 대규모 학습과 다름 |
| 1998 | [LeNet / Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791) | 문자 인식을 학습 가능한 convolution으로 구현 | 제한된 문자/작업 |
| 2006 | [CTC](https://doi.org/10.1145/1143844.1143891) | 입력 프레임과 정답 문자 경계의 alignment 없이 학습 | 독립성 가정, 문서 구조 자체는 해결하지 않음 |
| 2012 | [AlexNet](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) | 큰 이미지 분류에서 CNN, GPU, ReLU의 실용성 | 분류 label 중심 |
| 2013 | [DeViSE](https://papers.nips.cc/paper_files/paper/2013/hash/7cce53cf90577442771720a370c3c723-Abstract.html) | 이미지와 단어의 의미 공간 연결 | 생성형 대화가 아님 |
| 2014 | [Show and Tell](https://arxiv.org/abs/1411.4555) | CNN feature를 LSTM에 전달해 문장 생성 | 한정된 전역 표현 |
| 2015 | [Show, Attend and Tell](https://arxiv.org/abs/1502.03044) | 단어마다 다른 이미지 영역 참조 | recurrent decoder와 caption 과제 |
| 2015 | [ResNet](https://arxiv.org/abs/1512.03385) | 깊은 모델 학습의 degradation 문제 | 이미지와 언어 결합은 별개 |
| 2015 | [VQA](https://arxiv.org/abs/1505.00468) | 이미지에 대한 질문 응답의 데이터/평가 | dataset bias |
| 2017 | [Transformer](https://arxiv.org/abs/1706.03762) | recurrence 없이 attention으로 sequence 변환 | 시각 입력 표현은 별도 설계 |
| 2019 | [ViLBERT](https://arxiv.org/abs/1908.02265), [LXMERT](https://arxiv.org/abs/1908.07490) | 이미지와 언어 사이의 token/region 상호작용 | detector region 의존 등 |
| 2020 | [ViT](https://arxiv.org/abs/2010.11929) | 이미지 patch를 Transformer 시퀀스로 처리 | 대규모 학습, 고해상도 비용 |
| 2021 | [CLIP](https://arxiv.org/abs/2103.00020), [ALIGN](https://arxiv.org/abs/2102.05918) | 자연어 감독으로 대규모 이미지 표현 학습 | retrieval/classification과 생성은 다름 |
| 2021 | [DINO](https://arxiv.org/abs/2104.14294), [MAE](https://arxiv.org/abs/2111.06377) | label 없이 시각적 표현 학습 | 언어 정렬은 별도 |
| 2021 | [TrOCR](https://arxiv.org/abs/2109.10282), [Donut](https://arxiv.org/abs/2111.15664) | 이미지에서 문자열/문서 구조 직접 생성 | 문서 특화 데이터 |
| 2022 | [Flamingo](https://arxiv.org/abs/2204.14198), [BLIP](https://arxiv.org/abs/2201.12086) | pretrained LM 연결, interleaved few-shot 또는 학습 목표 통합 | visual bottleneck, 구조 복잡성 |
| 2023 | [BLIP-2](https://arxiv.org/abs/2301.12597), [LLaVA](https://arxiv.org/abs/2304.08485) | frozen backbone 사이 효율적 bridge, visual instruction tuning | 해상도와 세밀한 인식 |
| 2023 | [SigLIP](https://arxiv.org/abs/2303.15343), [Qwen-VL](https://arxiv.org/abs/2308.12966) | pairwise 정렬 loss, 다국어/grounding 등 VLM 확장 | 압축 및 해상도 tradeoff |
| 2024 | [Qwen2-VL](https://arxiv.org/abs/2409.12191), [LLaVA-OneVision](https://arxiv.org/abs/2408.03326) | 다양한 해상도/영상/멀티이미지 | token budget, temporal fidelity |
| 2025 | [Qwen2.5-VL](https://arxiv.org/abs/2502.13923), [Qwen3-VL](https://arxiv.org/abs/2511.21631) | window attention, 개선된 위치·시간 표현, 다층 feature | 장문서/영상 비용과 grounding |
| 2025 | [DeepSeek-OCR](https://arxiv.org/abs/2510.18234) | 시각적 문맥 압축으로 문서 복원 | 압축률과 정확도의 교환 |
| 2026 | [DeepSeek-OCR 2](https://arxiv.org/abs/2601.20552) | 시각 토큰의 의미 중심 재배열을 통한 문서 해석 | 범용 VLM의 완전한 해결책은 아님 |

2026년까지의 대표 이정표를 선별한 표이며 최신 모델 전체나 비공개 구조를 망라하지 않는다.

## 3. 아이디어가 결합되는 순간을 해부

### 3.1 CNN + LSTM → captioning

Show and Tell의 핵심은 이미지 분류용 CNN의 표현을 LSTM의 문장 생성 조건으로 사용한다는 것이다. 기존 encoder-decoder의 입력을 문장이 아닌 이미지로 교체한다. 목적함수는 다음 문장의 정답 토큰 확률을 최대화한다. 한 벡터로 압축한 이미지의 세부 정보는 부족할 수 있다.

Show Attend and Tell은 CNN의 공간 feature $a_i$를 유지하고, decoder 시점 t의 상태를 통해 각 영역 점수 $e_{ti}$를 계산한다.

~~~math
\alpha_{ti}=\frac{\exp(e_{ti})}{\sum_j\exp(e_{tj})},
\qquad c_t=\sum_i\alpha_{ti}a_i
~~~

이 attention context가 다음 단어 생성에 영향을 준다. Transformer의 dot-product attention과 같은 수식이라고 말할 수는 없지만 **생성 시점에 필요한 정보를 동적으로 선택**한다는 공통 원리가 있다.

### 3.2 Transformer + patch embedding → ViT

언어 Transformer는 단어 시퀀스를 받는다. ViT는 이미지의 patch를 펼쳐 projection하고 위치를 부여한다. 이 조합은 이미지도 sequence로 처리할 수 있게 만들었지만, 공간적 지역성이라는 CNN의 강한 inductive bias를 약화시킨다. 따라서 학습 규모, augmentation, positional encoding 및 attention pattern이 중요해진다.

### 3.3 ViT + 대규모 이미지-텍스트 쌍 → CLIP/SigLIP

CLIP의 새 핵심은 단순히 ViT를 쓰는 것이 아니다. CNN encoder도 실험했다. **자연어 문장을 supervision으로 활용**하고 정답 이미지-문장 쌍을 유사하게 만드는 contrastive objective가 핵심이다. SigLIP은 같은 문제에서 배치 softmax 기반 목적함수를 pairwise sigmoid 방식으로 변경한다. 시각 feature의 유용성은 이 학습 목표에서 나오며, 고정된 CLIP encoder를 언어 모델과 연결하는 것만으로 정확한 OCR이 보장되지는 않는다.

### 3.4 Pretrained vision + pretrained LM: 서로 다른 세 가지 bridge

| 논문 | 조합 | 어떤 문제를 해결? | 대표 비용 |
|---|---|---|---|
| Flamingo | vision encoder + Perceiver Resampler + gated cross-attention + LM | 여러 이미지와 텍스트가 섞인 few-shot 입력 | visual cross-attention 및 bridge |
| BLIP-2 | frozen image encoder + Q-Former + frozen LM | 소수의 학습 가능한 query로 feature 추출/정렬 | 고정 query bottleneck |
| LLaVA 원형 | CLIP ViT + linear projection + Vicuna + visual instruction tuning | 단순한 연결부로 시각 대화 | visual tokens의 LLM context 비용 |

Flamingo의 Resampler는 가변 길이 visual sequence를 제한된 latent로 바꾼다. BLIP-2의 Q-Former는 query와 이미지 feature 사이 attention을 학습하며 두 단계 학습을 사용한다. LLaVA는 원형에서 선형 projection을 사용하고, 후속 LLaVA-1.5는 MLP connector를 채택한다. 이들은 단일 계보의 순차적 대체재가 아니라 각기 다른 인터페이스 설계다.

### 3.5 OCR + VLM → 문서 구조 생성

CTC는 문자 경계 alignment 문제를 풀었다. TrOCR은 이미지 encoder와 autoregressive text decoder를 결합하고, Donut은 외부 OCR 없이 구조화된 문서 표현을 생성하는 접근을 보였다. 범용 VLM의 문서 이해는 이러한 문제의식과 이미지-언어 학습, 고해상도 처리, instruction tuning을 결합한다. **정확한 판독과 추론은 서로 다른 평가 축**이다.

### 3.6 Qwen-VL에서 Qwen3-VL까지

| 세대 | 기존 기술과 새 조합 | 이유 |
|---|---|---|
| Qwen-VL | vision encoder + 위치를 고려한 cross-attention adapter + LLM | 시각 인식과 grounding, 다국어 |
| Qwen2-VL | Naive Dynamic Resolution + MRoPE | 이미지 크기와 시간/공간 정보 보존 |
| Qwen2.5-VL | window attention 중심 vision encoder + absolute time 관련 위치 개선 | 긴 이미지/영상 비용과 temporal grounding |
| Qwen3-VL | interleaved MRoPE + DeepStack + textual timestamp alignment | 다양한 시각 계층 정보와 시공간 표현 개선 |

DeepStack의 개념적 차이는 마지막 encoder 층만 사용하는 대신 여러 층의 시각 표현을 LLM의 초기 계층으로 전달한다는 것이다. 원본 논문의 실제 layer index와 checkpoint 구현을 분리해서 확인한다. 서로 다른 세대에서 attention 패턴이나 patch 크기가 바뀔 수 있으므로 공통 숫자를 가정하지 않는다.

### 3.7 DeepSeek-OCR → OCR 2

DeepSeek-OCR은 시각 feature 압축과 텍스트 복원을 결합하여 이미지 기반 context compression 가능성을 연구했다. OCR 2는 DeepEncoder V2에서 시각 토큰의 의미 중심 순서를 학습하는 접근을 제시한다. 2D 문서에서 의미 있는 reading order가 고정 raster order와 다를 수 있다는 문제의식에 주목하라. 이를 일반 VLM이 완전히 사람처럼 읽는다는 증거로 확대 해석하지 않는다.

## 4. 논문을 합치는 연습: 가상의 VLM 설계

목표: 작은 글자를 포함한 문서 QA를 높은 처리량으로 서비스한다.

~~~mermaid
flowchart LR
    I["Dynamic resolution"] --> V["Pretrained ViT"]
    V --> M["Learned 2x2 merger"]
    M --> L["Causal LLM"]
    C["Image-text contrastive data"] -. "Encoder pretraining" .-> V
    O["OCR + layout + VQA data"] -. "Generative tuning" .-> L
~~~

- ViT: 이미지 내 관계 모델링.
- CLIP/SigLIP: 시각적 표현의 자연어 정렬에 유용한 사전학습.
- LLaVA-style insertion: 기존 causal LM 구조 활용.
- Dynamic resolution: 작은 문자의 증거 보존.
- Merger: LLM context 비용 절감.
- Document supervision: 정확한 문자와 구조 생성 목표.

여기서 각 논문을 복사하면 자동으로 성능이 향상되는 것이 아니다. encoder의 patch 수, connector output dimension, positional encoding, LLM token budget, 학습 데이터와 loss mask가 호환되어야 한다. 학습되지 않은 merger를 삽입하면 기존 의미 정렬을 훼손할 수 있다.

### 연산 비교

시각 입력 N=6400, 2×2 merger 이후 M=1600, 텍스트 S=1000을 가정한다. insertion은 LLM self-attention에서 (S+M) 길이를 처리한다. 별도 cross-attention은 해당 layer에서 S×M의 시각-텍스트 score를 계산하지만 LLM self-attention의 시퀀스 길이는 S로 유지할 수 있다. decoder가 M visual features에 접근하는 경로는 layer마다 다를 수 있어 정확한 비용은 해당 구조를 기준으로 합산한다.

실험에서 merger 비율만 1→2→4로 바꿔보려면 해당 조건에서 적절히 학습된 connector가 필요하다. inference-only에서 임의로 압축률을 변경하는 실험과 학습된 architecture 간 비교를 구별한다.

## 5. 독립 검증 체크리스트

논문 하나를 읽을 때마다 다음 카드를 채운다.

| 항목 | 기록할 내용 |
|---|---|
| 문제 정의 | 무엇이 기존 방식에서 불가능하거나 비쌌는가? |
| 선행 기술 | 논문의 직접 인용과 별개로 개념적 선행 연구는 무엇인가? |
| 신규 기여 | architecture, loss, data, kernel 중 무엇을 바꿨는가? |
| 수학 | 동일한 shape에서 입력이 어떻게 변하는가? |
| 구현 | config revision, 실제 module, weight, forward 함수 |
| 검증 | ablation, baseline, workload, metric, failure case |
| 계보 | 후속 기술이 무엇을 유지/교체/결합하는가? |

후속 모델이 성능이 높다는 것과 특정 구성요소가 성능 개선의 원인이라는 것은 다르다. 후자는 통제된 ablation 또는 재현이 필요하다.

## 6. 읽는 순서

1. LeNet → Show and Tell → Show Attend and Tell: 특징과 생성의 결합.
2. Transformer → ViT → CLIP → SigLIP: 시퀀스 처리와 정렬의 수학.
3. Flamingo → BLIP-2 → LLaVA: connector 설계의 비교.
4. TrOCR → Donut → Qwen2-VL → Qwen3-VL → DeepSeek-OCR 2: 문서와 고해상도.
5. [비용 및 serving 본문](README.md), [실험](LABS.md).

원문은 위 표의 DOI/arXiv 링크를 사용한다. 자료 작성 기준 2026-12-16. 대표 원전의 서지와 공개 초록을 참고했으며 모든 paper의 full-text/코드를 revision별로 재현한 audit은 아니다.
