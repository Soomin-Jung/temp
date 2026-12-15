# 저장소의 역할과 문서 수명주기

2026-12-16 개정. [study-ai](https://github.com/Soomin-Jung/study-ai)가 범용 AI 학술 지식의 정본이며 temp는 실무 프로젝트와 운영 기록의 정본이다.

<br>

## 정본의 소유권

| 경로 | 책임 |
|---|---|
| [study-ai](https://github.com/Soomin-Jung/study-ai) | 범용 수학, AI, 모델 구조, 추론, 하드웨어, 플랫폼 원리, 학술 논문 리뷰 |
| study/ | 기존 이관 안내, 실무 발표와 학습 기록, Git/GitHub, 리더십 |
| models/ | 실제 모델 적용 사례, 장애 기록, 시점별 분석과 이관 안내 |
| vllm/ | 버전/tag/PR별 upstream source audit 및 migration |
| vllm-stack/ | 실제 플랫폼 구현 계약, PDD, KV connector, runtime integration |
| moc/ | control-plane 설계와 capability |
| roadmap/ | 분기 목표, 의존성, 종료 조건 |
| docs/context/ | 현재 플랫폼 상태와 의사결정 맥락 |
| docs/operations/ | 운영 절차, 설정, troubleshooting |
| docs/tooling/ | 도구 사용과 문제 해결 |
| weekly-report/ | 날짜가 있는 생태계 변화 |
| tools/ | 실행 코드 및 자동화 |

범용 개념의 새 설명은 study-ai에 작성한다. temp의 구현 문서는 필요한 원리를 짧게 요약하고 해당 정본을 연결한다. 특정 운영 환경의 설정, 실측, 실패, 제약은 temp에 남긴다.

<br>

## 버전과 기록

공개 source/tag에서 확인한 내용, 현장 실측, 설계 가정, 미검증 추론을 분리한다. 현재 플랫폼 상태는 [platform-state](../context/platform-state.md)에 두며 과거 기록이 현재 상태를 선언하지 않도록 한다.

- history: 대체된 설계와 과거 판단.
- records: 장애, validation, benchmark.
- reviews: 고정 source revision을 기준으로 한 검토.
- notes: 특정 시점의 모델 및 생태계 관찰.

안정적인 개념과 현재 계약은 날짜 없는 의미 기반 파일명을 사용한다. 날짜 자체가 문서의 정체성인 사건은 날짜를 파일명에 포함한다.

<br>

## 기존 이관 경로

[이관 목록](study-ai-migration.md)의 Markdown은 해당 경로를 유지하면서 study-ai의 정본을 안내한다. 과거 commit의 원문 링크를 보존한다. 그림과 실행 코드는 기존 참조 및 실습의 호환성을 위해 남길 수 있다. 이미 이관된 본문을 다시 temp에 작성하지 않는다.

공개 저장소에 내부 주소, 실제 자격증명, 고객 식별 정보, 내부 로그나 비공개 정책을 새로 게시하지 않는다. 공개된 Git history 자체를 삭제하는 작업은 별도 검토 없이는 하지 않는다.

[Markdown 규칙](markdown-rendering.md) · [기존 규약 원본](https://github.com/Soomin-Jung/temp/blob/912c04af064676eef5e58a22a238e2956c564dce/docs/conventions/repository-structure.md).
