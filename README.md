# AI Platform Engineering

서비스 운영, 배포 검증, 소스 버전 감사, 아키텍처 의사결정 및 실행 도구를 관리하는 실무 저장소다.

| 영역 | 역할 |
|---|---|
| [vLLM](vllm/README.md) | upstream release/tag/PR와 migration audit |
| [vLLM Stack](vllm-stack/README.md) | 플랫폼 구현 계약, PDD, connector, runtime integration |
| [MOC](moc/README.md) | control-plane 설계와 capability |
| [Platform state](docs/context/platform-state.md) | 상태와 의사결정 맥락 |
| [Roadmap](roadmap/README.md) | 분기 목표와 workstream |
| [Weekly report](weekly-report/README.md) | 시점별 생태계 변화 |
| [Study](study/README.md) | 실무 학습 자료 |
| [Model records](models/README.md) | 모델 운영 기록 |

## 운영 및 도구

- [Copyparty 모델 반입](docs/operations/copyparty/README.md) — Kong 하위 경로, NFS 저장, CLI 이어 올리기와 무결성 검증
- [NeMo Guardrails](docs/nemoguardrails/README.md) — CPU 입력 검사, Vectorscan, 폐쇄망 빌드와 성능 비교
- [Buzz HPC](docs/operations/buzz-hpc/README.md)
- [Prometheus](docs/operations/prometheus/README.md)
- [GPU maintenance](docs/operations/rhel-nvidia-gpu-maintenance.md)
- [JEV Decide MCP](tools/jev-decide-mcp/README.md)
- [Jira classifier](tools/jira-platform-ticket-classifier/README.md)
- [Claude Code tooling](docs/tooling/claude-code-startup-troubleshooting.md)

[저장소 규약](docs/conventions/repository-structure.md) · [Markdown 규약](docs/conventions/markdown-rendering.md)

공개 저장소에 내부 식별 정보, 자격증명, 로그 원문이나 비공개 정책을 게시하지 않는다.
