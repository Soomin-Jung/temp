# Experiment record

> [!NOTE]
> 모든 실측은 이 양식을 복제한다. 공개 저장소에 내부 주소, 고객사 자료, prompt 원문, credential, 구매 원가 또는 비공개 서비스 수치를 기록하지 않는다.

## Identification
- Run ID / timestamp / duration:
- Hypothesis and falsification criterion:
- Hardware SKU / node count / topology:
- Driver / CUDA / NCCL / PyTorch / FlashInfer:
- Image digest / vLLM commit:
- Model revision / tokenizer / draft:
- Exact launch command (redacted):
- TP / EP / DP / PP / DCP:
- PDD connector / cache format / graph mode:
- Workload distribution / arrival mode / seed:
- Quality dataset / sampling / prefix cache definition:
- Warmup / repeat count:

## Results

| metric | baseline | candidate | delta / CI |
|---|---:|---:|---:|
| uncached input tok/s/GPU | | | |
| output tok/s/GPU | | | |
| SLO goodput/GPU | | | |
| TTFT p50/p95/p99 | | | |
| ITL p50/p95/p99 | | | |
| queue time | | | |
| cache resident tokens | | | |
| GPU memory peak (max rank) | | | |
| preemption / errors | | | |
| real acceptance length | | | |
| GPU joules/token | | | |
| quality regression | | | |

## Evidence
- Kernel timeline / top kernels:
- HBM / SM / NCCL / host evidence:
- Reproduction steps:
- Confounders:
- Falsification result:
- Decision: adopt / reject / inconclusive
- Rollback plan:
