# AI Platform Engineering — 실무 기록

이 저장소는 서비스 운영, 배포 검증, 소스 버전 감사, 아키텍처 의사결정 및 실행 도구를 관리한다. 학술 교재와 일반 개념의 정본은 [study-ai — AI Engineering Encyclopedia](https://github.com/Soomin-Jung/study-ai)로 분리했다.

| 영역 | 역할 |
|---|---|
| [study-ai](https://github.com/Soomin-Jung/study-ai) | 수학, AI, LLM, VLM, pooling, decision, guardrails, inference, deployment, hardware, architecture |
| [vLLM](vllm/README.md) | upstream release/tag/PR와 migration audit |
| [vLLM Stack](vllm-stack/README.md) | 플랫폼 구현 계약, PDD, connector, runtime integration |
| [MOC](moc/README.md) | control-plane 설계와 capability |
| [Platform state](docs/context/platform-state.md) | 상태와 의사결정 맥락 |
| [Roadmap](roadmap/README.md) | 분기 목표와 workstream |
| [Weekly report](weekly-report/README.md) | 시점별 생태계 변화 |
| [Study index](study/README.md) | 이전 교재 경로 및 실무 학습 자료 |
| [Model records](models/README.md) | 모델 관련 운영 기록과 학술 정본 링크 |

## 운영 및 도구

- [NeMo Guardrails](docs/operations/nemo-guardrails.md)
- [Buzz HPC](docs/operations/buzz-hpc/README.md)
- [Prometheus](docs/operations/prometheus/README.md)
- [GPU maintenance](docs/operations/rhel-nvidia-gpu-maintenance.md)
- [JEV Decide MCP](tools/jev-decide-mcp/README.md)
- [Jira classifier](tools/jira-platform-ticket-classifier/README.md)
- [Claude Code tooling](docs/tooling/claude-code-startup-troubleshooting.md)
- [Git/GitHub](study/git-github/README.md) · [Platform leadership](study/platform-leadership/README.md)

[이관 목록](docs/conventions/study-ai-migration.md) · [저장소 규약](docs/conventions/repository-structure.md) · [Markdown 규약](docs/conventions/markdown-rendering.md) · [이전 전체 README](https://github.com/Soomin-Jung/temp/blob/a700045beb4162728e56a5bf89cfdbcf4eb4cf35/README.md).

이 저장소는 공개 범위다. 새로운 운영 기록은 고객사 내부 식별 정보, 자격증명, 로그 원문 등을 제외한 재현 가능한 형태로 작성한다.
