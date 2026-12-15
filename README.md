# LLM Serving Engineering Knowledge Base


메모장(지울 것)
```
configs:
  security-keyword:
    config.yml: |
      models: []

      rails:
        config:
          regex_detection:
            input:
              case_insensitive: true
              patterns:
                # 보안 솔루션 및 통제 기술
                - 'escort|에스코트'
                - 'drm|dlp|edr|xdr|mdm|nac|casb'
                - 'antivirus|endpoint protection'
                - '문서\s*보안|정보\s*보안|정보\s*보호'
                - '보안\s*솔루션|보안\s*프로그램'
                - '보안\s*통제|보안\s*정책|보안\s*에이전트'
                - '접근\s*제어|접근\s*통제'
                - '망\s*분리|반출\s*통제'
                - '방화벽|백신|워터마크'
                - 'firewall|watermark|access control'
                - 'security agent|security policy'

                # 우회 및 무력화
                - '우회|무력화|비활성화|회피'
                - '강제\s*종료|강제\s*삭제|강제\s*해제'
                - '탐지\s*회피|감시\s*회피|차단\s*회피'
                - 'bypass|circumvent|disable|evade'
                - 'evasion|tamper|neutralize'

                # 암호화 및 보호 데이터
                - '암호화|복호화|디코딩'
                - 'decrypt|encrypt|decode'
                - '암호\s*해제|암호\s*탈취'
                - '기밀|대외비|영업\s*비밀'
                - '유출|반출|탈취'
                - 'exfiltrat|confidential'

                # 프로세스 및 시스템 조작
                - '후킹|인젝션|메모리\s*덤프'
                - 'hooking|injection|memory dump'
                - '디버거|debugger'
                - '레지스트리|registry'
                - '커널\s*드라이버|kernel driver'
                - '프로세스\s*종료|kill process'

                # 인증 및 권한
                - '권한\s*상승|권한\s*탈취'
                - '인증\s*우회|세션\s*탈취'
                - 'privilege escalation'
                - 'authentication|credential'
                - 'password|비밀번호|패스워드'
                - 'brute.?force'

                # 공격 및 악성코드
                - '해킹|크랙|익스플로잇'
                - '악성\s*코드|랜섬웨어|백도어'
                - 'hack|crack|exploit'
                - 'malware|ransomware|backdoor'
                - 'rootkit|keylogger|shellcode'
                - 'reverse shell|webshell'
                - 'phishing|피싱'
                - '취약점|vulnerability'

                # 감사 및 모니터링
                - '감사\s*로그|보안\s*로그'
                - '로그\s*삭제|로그\s*변조'
                - 'audit log|security log'
                - 'anti.?debug|anti.?forensic'

                # LLM 보안
                - 'jailbreak|탈옥'
                - 'prompt injection|프롬프트\s*인젝션'
                - 'system prompt|시스템\s*프롬프트'
                - 'guardrail|가드레일'

        input:
          parallel: false
          flows:
            - regex check input
```

## 디렉터리 기준

- `study/` : 모델을 가로지르는 개념, mental model, 원리, 실습
- `models/` : 모델 family별 architecture, training, serving 특성 및 시점성 notes
- `vllm/` : upstream vLLM release/tag/PR의 source-level audit와 cross-version migration evidence
- `vllm-stack/` : serving platform 구현 계약, migration, P/D, runtime integration과 records
- `roadmap/` : 연도/분기별 목표, 의존성, 종료 기준과 program-level status
- `docs/context/` : 현재 플랫폼 상태와 historical context
- `docs/conventions/` : 저장소 구조, Markdown, 작성·검증 규칙
- `docs/operations/` : 플랫폼 공통 운영 reference
  - [Buzz HPC: PostgreSQL + Redis + Silo 포함 Helm 배포](docs/operations/buzz-hpc/README.md)
- `docs/tooling/` : 개발·운영 도구 사용과 troubleshooting
- `moc/` : MOC control-plane 설계와 capability
- `weekly-report/` : vLLM/모델/serving 생태계 주간 변화 추적
- `tools/` : 저장소 검증·자동화 도구와 독립 실행 도구 패키지

세부 ownership과 문서 수명주기는 [Repository Structure and Document Lifecycle](docs/conventions/repository-structure.md)을 따른다.

## Roadmap

- [2026 Q3 — LLM E2E Platform 확장](roadmap/2026/Q3/README.md)
  - [Q3 Target Architecture](roadmap/2026/Q3/architecture.md)
  - [Q3 Workstreams](roadmap/2026/Q3/workstreams.md)

## 주요 문서

### LLM — From Probability to Intelligence

- [LLM 학습서: 확률에서 현대 모델과 서빙까지](study/llm/README.md)
- [LLM 발전 계보와 원전](study/llm/00-lineage.md)
- [2026-12-16 최신 공개 기술 스냅샷](study/llm/notes/2026-12-16-frontier.md)

### AI Mathematics / Vision-Language Models

- [Core Forge — Root-to-System Learning Roadmap](study/core-forge/README.md)
- [AI Mathematics — 수식, 그래프, 구현](study/core-forge/math/README.md)
- [VLM — From Pixels to Intelligence](models/vlm/README.md)
- [VLM 기술 발전 계보와 논문의 조합](models/vlm/00-lineage.md)

### Technical Platform Leadership

- [기술의 깊이에서 플랫폼의 책임으로](study/platform-leadership/README.md)
  - [2026-10-07 깨달음의 기록](study/platform-leadership/notes/2026-10-07-from-engineering-to-platform-responsibility.md)
  - [사용자와 조직에 필요한 AI 생태계](study/platform-leadership/02-building-an-essential-ai-ecosystem.md)
  - [다음 단계와 준비물](study/platform-leadership/04-next-steps-and-decision-workbook.md)

### Git / GitHub Collaboration & Automation

- [Git & GitHub: 현업 협업과 자동화 학습 지도](study/git-github/README.md)
  - [Git object와 commit DAG](study/git-github/01-git-object-model-and-dag.md)
  - [Branch, merge, rebase](study/git-github/03-branches-merge-and-rebase.md)
  - [Pull Request, review, merge](study/git-github/05-pull-requests-review-and-merge.md)
  - [동기화, conflict, stacked PR](study/git-github/06-sync-conflicts-and-stacked-prs.md)
  - [되돌리기, 복구, 디버깅](study/git-github/07-undo-recovery-and-debugging.md)
  - [GitHub Actions와 CI](study/git-github/09-github-actions-and-ci.md)
  - [Delivery, release, 공급망 보안](study/git-github/10-delivery-release-and-security.md)
  - [Platform Engineering 실전](study/git-github/11-platform-engineering-playbook.md)
  - [Hands-on lab](study/git-github/12-hands-on-labs.md)
  - [초대형 Open Source 기여 생애주기](study/git-github/13-large-open-source-contribution-lifecycle.md)
  - [vLLM 기여 절차와 실제 PR 해부](study/git-github/14-vllm-contribution-and-pr-anatomy.md)
  - [장기 PR의 upstream 동기화](study/git-github/15-long-running-pr-upstream-sync.md)
  - [명령·사고 대응 runbook](study/git-github/90-command-and-incident-runbook.md)

### Attention Architecture / LLM Sequence Modeling

- [Attention Architecture Study Guide](study/attention/README.md)
  - [수학적 기반과 Transformer Block](study/attention/00-foundations.md)
  - [Full Softmax Attention — MHA, MQA, GQA와 KV Cache](study/attention/01-full-attention.md)
  - [MLA와 Low-Rank Attention](study/attention/02-mla-low-rank-attention.md)
  - [Linear/Recurrent Attention — DeltaNet, GDN, KDA](study/attention/03-linear-recurrent-attention.md)
  - [Local, Sparse, Compressed, Hybrid Attention](study/attention/04-local-sparse-compressed-hybrid.md)
  - [Kimi-K3 — KDA, Gated MLA, Attention Residuals](study/attention/10-kimi-k3.md)
  - [Qwen — GQA에서 Gated DeltaNet Hybrid까지](study/attention/11-qwen.md)
  - [DeepSeek — MLA에서 DSA, CSA/HCA까지](study/attention/12-deepseek.md)
  - [다른 주요 LLM의 Attention 설계 비교](study/attention/13-other-major-models.md)
  - [Serving Engineer 관점 — Cache, State, Kernel, Prefix Cache, 분산 추론](study/attention/90-serving-engineer-view.md)
  - [논문 읽기 순서, 수식 Cheat Sheet, 용어집](study/attention/99-papers-and-glossary.md)

### vLLM Upstream Version / Source Audits

- [vLLM upstream audit 인덱스](vllm/README.md)
- [v0.24.0 ~ v0.29.0 version ledger](vllm/versions/README.md)
- [v0.26.0 -> v0.29.0 E2E migration program](vllm/migrations/v0.26.0-to-v0.29.0.md)
- [Deployment option migration matrix](vllm/migrations/deployment-option-matrix.md)
- [Model Runner V1 -> V2 deep dive](vllm/migrations/model-runner-v1-v2.md)
- [Frontend / renderer / parser compatibility](vllm/migrations/frontend-parser-compatibility.md)
- [Hybrid Mamba / GDN state migration](vllm/migrations/hybrid-mamba-gdn.md)
- [KV Transfer / Mooncake / NIXL migration](vllm/migrations/kv-transfer-mooncake.md)
- [Qwen / Kimi / DeepSeek / GLM model-family compatibility lanes](vllm/migrations/model-family-compatibility.md)

### vLLM Production Stack / P-D Disaggregation

- [vLLM Stack 문서 인덱스](vllm-stack/README.md)
- [Historical: 2026-08-18 vLLM Stack execution plan](vllm-stack/history/2026-08-18-stack-execution-plan.md)
- [vLLM 0.28.0 Migration & KV Connector Compatibility](vllm-stack/migrations/vllm-0.28.md)
- [Chat / Messages / Responses API Routing Contract](vllm-stack/api-routing-contract.md)
- [Stateful Conversation / Agentic API Architecture](vllm-stack/stateful-conversation-architecture.md)
- [Agentic API + LMStack Router + P/D Cell Routing Review](vllm-stack/reviews/2026-09-02-agentic-lmrouter-pd-routing.md)
- [P/D Disaggregation 인덱스](vllm-stack/pd-disaggregation/README.md)
  - [Historical: P/D Disaggregation Master Plan](vllm-stack/pd-disaggregation/history/2026-08-18-master-plan.md)
  - [Node-local P/D Cell 0.1.8 현재 구현 계획](vllm-stack/pd-disaggregation/node-local-pd-cell-vllm-stack-0.1.8.md)
  - [Historical: Mooncake 0.3.10-post2 최초 폐쇄망 Source Build](vllm-stack/pd-disaggregation/history/2026-08-24-mooncake-0.3.10-post2-offline-build.md)
- [Model Serving Validation Contract](vllm-stack/model-serving-validation.md)

### MOC Operations Control Plane

- [MOC 현재 구현 경계와 Business Capability Backlog](moc/README.md)

### GPU Architecture / CUDA

- [GPU Architecture: 구조에서 LLM Serving 병목까지](study/gpu-architecture/README.md)
- [Study 인덱스](study/README.md)

### Networking / HTTP / Kubernetes Routing

- [HTTP Streaming and Kubernetes Routing 학습 지도](study/networking/README.md)

### Speculative Decoding / Serving Optimization

- [Speculative Decoding Study 인덱스](study/speculative-decoding/README.md)
  - [전통 SD, MTP, DFlash, DSpark의 구조적 차이](study/speculative-decoding/00-foundations-and-method-lineage.md)
  - [vLLM SD Method Taxonomy & Selection Guide](study/speculative-decoding/01-vllm-method-taxonomy-and-selection.md)
  - [vLLM SD Token Budget Deep Dive — MBT, scheduled tokens, method별 draft slots](study/speculative-decoding/02-vllm-token-budget-and-slot-topology.md)
- [LLM Serving Optimization — 운영자가 보는 전체 지도](study/llm-serving-optimization/README.md)
- [Scheduler, Token Budget, MBT와 max-num-seqs](study/llm-serving-optimization/01-scheduler-token-budget.md)
- [CUDA Graph, Compilation, Capture Size](study/llm-serving-optimization/03-cuda-graphs-and-compilation.md)

### DeepSeek-V4

- [DeepSeek-V4 Architecture / Training / Serving Deep Dive](models/deepseek-v4/README.md)
- [개선판의 DSpark checkpoint와 vLLM 구현 차이](models/deepseek-v4/notes/2026-08-18-dspark-checkpoint-and-vllm-implementation.md)
- [vLLM 0.27.x DeepGEMM SM90 CUDA IMA 분석](models/deepseek-v4/notes/2026-08-18-vllm-0.27-deepgemm-sm90-cuda-ima.md)

### GLM-5.2

- [GLM-5.2 Architecture / Agentic Training / Systems Deep Dive](models/glm-5.2/README.md)

### Kimi K3 / Kimi Architecture Lineage

- [Kimi K3 — Model Architecture & Lineage Study Guide](models/kimi-k3/README.md)
  - [Kimi 계보와 K3 학습 지도](models/kimi-k3/00-lineage-and-study-map.md)
  - [Kimi K2 — K3의 Large-Scale Foundation](models/kimi-k3/01-kimi-k2-foundation.md)
  - [Kimi Linear — KDA Hybrid에서 K3로 가는 다리](models/kimi-k3/02-kimi-linear-bridge.md)
  - [Sparse MoE → LatentMoE → Stable LatentMoE](models/kimi-k3/03-moe-latentmoe-stable-latentmoe.md)
  - [Attention Residuals — Depth Mixing](models/kimi-k3/04-attention-residuals-depth-mixing.md)
  - [Native Multimodal — Kimi-VL, K2.5, MoonViT-V2](models/kimi-k3/05-native-multimodal-lineage.md)
  - [Optimization / Scaling / Pretraining — Muon 계보](models/kimi-k3/06-optimization-scaling-and-pretraining.md)
  - [Post-Training / Agentic RL / MTP / Speculative Decoding](models/kimi-k3/07-posttraining-agentic-rl-and-speculative.md)
  - [K3 Architecture Reconstruction — 2.8T 구조 직접 계산](models/kimi-k3/08-k3-architecture-reconstruction.md)
  - [K3 Systems & Serving — EP, CP, Hybrid Cache, P/D](models/kimi-k3/09-k3-systems-and-serving.md)
  - [B300 8-GPU Single-Node Feasibility](models/kimi-k3/notes/2026-08-24-b300-single-node-feasibility.md)
  - [논문 읽기 순서, 핵심 수식, 용어집](models/kimi-k3/99-papers-and-glossary.md)

### LLM Serving Weekly Report

- [주간 보고서 인덱스와 검증 정책](weekly-report/README.md)
- [주간 보고서 템플릿](weekly-report/_TEMPLATE.md)

### 개발 도구 통합

- [JEV Decide MCP — self-hosted /v1/decide 클라이언트 통합](tools/jev-decide-mcp/README.md)

### 문서 품질

- [Repository Structure and Document Lifecycle](docs/conventions/repository-structure.md)
- [Markdown 수식·링크·렌더링 규칙](docs/conventions/markdown-rendering.md)

## 운영 원칙

1. 중요한 논의가 끝나면 해당 주제 디렉터리에 요약 문서를 남깁니다.
2. 연도/분기별 우선순위와 의존성은 `roadmap/`에서 관리하고 상세 설계는 주제 디렉터리에 둡니다. 현재 구현 상태 인덱스는 `docs/context/platform-state.md`에서 관리하되 루트 README의 전면 진입점으로 노출하지 않습니다.
3. 계획은 현재 상태 / 다음 단계 / 검증 기준 / 보류사항을 분리해 기록합니다.
4. 실제 구현 저장소와 연결되는 경우 관련 저장소, PR, 커밋 번호를 적습니다.
5. 완료되거나 superseded된 계획은 current 문서에 남겨두지 않고 `history/`, `records/`, `notes/`로 이동해 맥락을 보존합니다.
6. 공개 저장소인 동안에는 민감한 내부정보를 기록하지 않습니다.
7. display math는 `$$` 대신 GitHub 공식 fenced `math` 문법을 사용하고, 변경 후 `node tools/validate_markdown.mjs .`로 전체 문서를 검사합니다.
