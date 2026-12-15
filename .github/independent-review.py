import pathlib, subprocess, re, json, posixpath, urllib.parse, shutil, sys
mode=sys.argv[1]
root=pathlib.Path("target")
other=pathlib.Path("source")
def read(p):return p.read_text(encoding="utf-8")
def write(p,s):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding="utf-8")
def git(root,*args):return subprocess.check_output(["git","-C",str(root),*args])
def paths(r):return [r/p for p in git(r,"ls-files","-z").decode().split("\0") if p]
study=root if mode=="study" else other
temp=other if mode=="study" else root
# Map historic paths before removing obsolete migration metadata.
mapping={}
for p in (study/"migration").glob("*.json"):
    for x in json.loads(read(p))["migrated"]:mapping[x["source"]]=x["target"]
for p in paths(temp):
    rel=p.relative_to(temp).as_posix()
    if rel.startswith("study/attention/"):
        mapping[rel]="llm/attention/"+rel.removeprefix("study/attention/")
# For temp run, migration manifests may already be removed in current study checkout.
if mode=="study":
    moved=[]
    for p in paths(temp):
        rel=p.relative_to(temp).as_posix()
        if not rel.startswith("study/attention/"):continue
        dest=root/mapping[rel]
        dest.parent.mkdir(parents=True,exist_ok=True)
        assert not dest.exists(),str(dest)
        shutil.copyfile(p,dest)
        assert p.read_bytes()==dest.read_bytes()
        moved.append((rel,mapping[rel],len(p.read_bytes())))
    assert len(moved)==7
    print("MOVED="+json.dumps(moved,ensure_ascii=False))
    for p in (root/"migration").glob("*"):
        if p.is_file():p.unlink()
    p=root/"tools/check.py";s=read(p)
    s=re.sub(r'for p in ROOT.glob\("migration/\*\.json"\):.*?(?=for p in ROOT.rglob\("\*\.svg"\):)',"",s,flags=re.S)
    s=s.replace("migration targets and SVG XML checked","SVG XML checked")
    write(p,s)
    p=root/"README.md";s=read(p)
    s=s.replace(" · [이관 기록](migration/README.md)","")
    s=re.sub(r"실제 운영 계약, 내부 환경, 장애 및 프로젝트 기록은 \[temp\]\([^)]+\)에 둔다\.", "실제 운영 계약, 비공개 환경과 프로젝트 기록은 이 교재의 범위에 포함하지 않는다.",s)
    write(p,s)
    p=root/"CONTRIBUTING.md";s=read(p).replace("실제 고객·운영 환경 정보와 장애 기록은 temp에서 관리한다.","실제 고객·운영 환경 정보와 비공개 장애 기록은 이 저장소에 게시하지 않는다.").replace("이관된 문서는 원전 재검토 전 상태를 유지한다.","기존 교재의 원전 재검토 여부를 명시한다.")
    write(p,s)
    p=root/"llm/attention/README.md";s=read(p)
    s=s.replace("분류: "+chr(96)+"study/attention"+chr(96),"분류: "+chr(96)+"llm/attention"+chr(96))
    s+="\n<br>\n\n## 원리와 최신 구현을 연결하는 교재\n\n- [점수에서 가중합까지](05-from-score-to-attention.md)\n- [Attention 상태와 물리 비용](06-state-and-cost.md)\n- [순환 상태와 선택적 조회](07-recurrence-and-sparsity.md)\n- [실행 경계와 2026년 backend 동향](08-runtime-and-backends.md)\n- [종합 마스터 노트](LLM-serving-hardware-attention-master-notes.md) — 2026년 11월 작성 사례와 수치 유도\n- [기술교류회 발표 설계](presentation-session-01-hardware-attention-kv-cache.md)\n\n기존 모델별 사례는 작성 시점의 분석으로 읽고, 최신 checkpoint의 config와 실제 backend 선택을 확인한다.\n"
    write(p,s)
else:
    # Validate copied graphics against the newly published canonical destination before deleting.
    removed=[]
    for p in paths(root):
        rel=p.relative_to(root).as_posix()
        if rel.startswith("study/attention/"):
            q=other/("llm/attention/"+rel.removeprefix("study/attention/"))
            assert q.is_file(),str(q)
            if p.suffix!=".md":assert p.read_bytes()==q.read_bytes()
            removed.append(rel);p.unlink()
    assert len(removed)==7
    for p in [root/"docs/conventions/study-ai-cleanup-audit.json",root/"docs/conventions/study-ai-migration.md"]:p.unlink()
    # The two older Qwen documents were only redirect pages; restore unique historical text.
    for rel in ["qwen4-35b-a3b-study/01-foundations.md","qwen4-35b-a3b-study/02-token-mixing.md"]:
        s=git(root,"show","912c04af064676eef5e58a22a238e2956c564dce:"+rel).decode()
        s=re.sub(r"\$\$(.*?)\$\$",lambda m:"\n\n"+chr(96)*3+"math\n"+m[1].strip()+"\n"+chr(96)*3+"\n\n",s,flags=re.S)
        s=s.replace(r"\operatorname",r"\mathrm")
        s=re.sub(r"^다음: \[3부.*$", "",s,flags=re.M)
        s=re.sub(r"^## 7\. 확인 문제[^\n]*\n[\s\S]*?(?=^## 원전)","",s,flags=re.M)
        write(root/rel,s)
    write(root/"README.md", """# AI Platform Engineering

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

- [NeMo Guardrails](docs/operations/nemo-guardrails.md)
- [Buzz HPC](docs/operations/buzz-hpc/README.md)
- [Prometheus](docs/operations/prometheus/README.md)
- [GPU maintenance](docs/operations/rhel-nvidia-gpu-maintenance.md)
- [JEV Decide MCP](tools/jev-decide-mcp/README.md)
- [Jira classifier](tools/jira-platform-ticket-classifier/README.md)
- [Claude Code tooling](docs/tooling/claude-code-startup-troubleshooting.md)

[저장소 규약](docs/conventions/repository-structure.md) · [Markdown 규약](docs/conventions/markdown-rendering.md)

공개 저장소에 내부 식별 정보, 자격증명, 로그 원문이나 비공개 정책을 게시하지 않는다.
""")
    write(root/"study/README.md","""# 실무 학습 자료

- [Git/GitHub](git-github/README.md)
- [Platform leadership](platform-leadership/README.md)
- [LLM frontier snapshot](llm/notes/2026-12-16-frontier.md)
""")
    write(root/"models/README.md","""# 모델 운영 및 사례 기록

| 모델 | 기록 |
|---|---|
| DeepSeek V4 | [DSpark](deepseek-v4/notes/2026-08-18-dspark-checkpoint-and-vllm-implementation.md), [DeepGEMM](deepseek-v4/notes/2026-08-18-vllm-0.27-deepgemm-sm90-cuda-ima.md) |
| GLM 5.2 | [배포 맥락](glm-5.2/notes/historical-deployment-context.md) |
| Kimi K3 | [B300 단일 노드 검토](kimi-k3/notes/2026-08-24-b300-single-node-feasibility.md) |
| Qwen3 Reranker | [모델 및 장애 기록](qwen3-reranker/README.md) |
| Qwen4 초판 | [기초](../qwen4-35b-a3b-study/01-foundations.md), [token mixing](../qwen4-35b-a3b-study/02-token-mixing.md) |
""")
    p=root/"docs/conventions/repository-structure.md";s=read(p)
    s=re.sub(r"2026-12-16 개정\..*","2026-12-16 개정. 이 저장소는 실무 프로젝트와 운영 기록을 관리한다.",s,count=1)
    s=re.sub(r"^\| \[study-ai\].*\n","",s,flags=re.M)
    s=re.sub(r"^범용 개념의 새 설명은.*$","구현 계약과 운영에 필요한 원리를 문서화한다. 특정 환경의 설정, 실측, 실패와 제약을 분리한다.",s,flags=re.M)
    s=re.sub(r"## 기존 이관 경로[\s\S]*?(?=공개 저장소에)","## 자료 관리\n\n현재 운영에 필요한 자료와 독립적인 기록을 유지한다. 중복 자료는 내용과 의존성을 확인하고 정리한다.\n\n",s)
    s=s.replace("및 미확인 이관 자료","").replace("시점별 분석과 이관 안내","시점별 분석")
    write(p,s)
    print("REMOVED_ATTENTION="+json.dumps(removed,ensure_ascii=False))
# Link rewrite for all tracked text and new moved markdown.
link=re.compile(r"(!?\[[^\]\n]*\]\()([^)\s]+)(\))")
cross="temp" if mode=="study" else "study-ai"
crossurl=re.compile(r"https?://(?:www\.)?github\.com/Soomin-Jung/"+re.escape(cross)+r"(?=/|$)",re.I)
changed=[]
for p in sorted(root.rglob("*")):
    if not p.is_file() or ".git" in p.relative_to(root).parts:continue
    if p.suffix not in (".md",".txt",".json",".py",".yml",".yaml",".mjs",".sh",".svg",".toml"):continue
    try:s=read(p)
    except UnicodeDecodeError:continue
    orig=s;rel=p.relative_to(root).as_posix()
    if p.suffix==".md":
        if mode=="study":
            s=re.sub(r"^> 이관 원본:.*\n","",s,flags=re.M)
            # Assessment headings: retain technical validation sections, remove only explicit quizzes.
            lines=s.splitlines();out=[];skip=0;fence=None
            for line in lines:
                f=re.match(r"^\s*(\x60{3,}|~{3,})(.*)$",line)
                if f:
                    if not fence:fence=f[1]
                    elif f[1][0]==fence[0] and len(f[1])>=len(fence) and not f[2].strip():fence=None
                    if not skip:out.append(line)
                    continue
                h=re.match(r"^(#{1,6})\s+(.+)$",line) if not fence else None
                if skip:
                    if not h or len(h[1])>skip:continue
                    skip=0
                if h and rel.startswith("llm/attention/"):
                    name=re.sub(r"^\s*\d+(?:[.-]\d+)*[.)]?\s*","",h[2])
                    if re.match(r"^(?:자기\s*점검|자가\s*점검|학습\s*점검|복습\s*질문|확인\s*과제|퀴즈|이 문서를 읽고 나서 답할 수 있어야 하는 질문|이번 회차를 듣고 직접 답해야 하는 질문)",name):
                        skip=len(h[1]);continue
                out.append(line)
            s="\n".join(out)+"\n"
        def sub(m):
            t=m[2];label=m[1][2 if m[1].startswith("![") else 1:-2]
            if mode=="study" and re.match(r"(?:\.\./)*migration/(?:README\.md)?$",t):return ""
            if mode=="temp" and not re.match(r"^(?:[a-z]+:|/|#)",t,re.I):
                local=posixpath.normpath(posixpath.join(posixpath.dirname(rel),urllib.parse.unquote(t.split("#",1)[0])))
                if local=="study/attention" or local.startswith("study/attention/"):return label
            if not crossurl.match(t):
                if mode=="study" and t.startswith("https://github.com/Soomin-Jung/study-ai/blob/main/"):
                    dest=t.split("/blob/main/",1)[1]
                    path,sep,anchor=dest.partition("#")
                    if (root/path).is_file():return m[1]+posixpath.relpath(path,posixpath.dirname(rel) or ".")+(sep+anchor if sep else "")+m[3]
                if mode=="temp" and re.match(r"(?:\.\./)*[^)]*(?:study-ai-migration\.md|study-ai-cleanup-audit\.json)$",t):return ""
                return m[0]
            if mode=="study":
                match=re.match(r"https://github\.com/Soomin-Jung/temp/(?:blob|tree)/[^/]+/(.+)",t,re.I)
                if match:
                    path,sep,anchor=match[1].partition("#");dest=mapping.get(urllib.parse.unquote(path)) or mapping.get(urllib.parse.unquote(path).rstrip("/")+"/README.md")
                    if dest and (root/dest).exists():return m[1]+posixpath.relpath(dest,posixpath.dirname(rel) or ".")+(sep+anchor if sep else "")+m[3]
            return label if label.lower()!=cross.lower() else ("운영 기록" if mode=="study" else "학술 참고자료")
        s=link.sub(sub,s)
        # The original notes use Markdown and relative paths; update old local target paths after moving.
        if mode=="study" and rel.startswith("llm/attention/") and p.name in ("LLM-serving-hardware-attention-master-notes.md","presentation-session-01-hardware-attention-kv-cache.md"):
            s=re.sub(r"(?m)^## (?!#)",r"## ",s)
            # Insert actual visual spacing before headings outside fenced blocks.
            lines=s.splitlines();out=[];fence=None
            for line in lines:
                f=re.match(r"^\s*(\x60{3,}|~{3,})(.*)$",line)
                if f:
                    if not fence:fence=f[1]
                    elif f[1][0]==fence[0] and len(f[1])>=len(fence) and not f[2].strip():fence=None
                if not fence and re.match(r"^#{1,2} ",line) and out and out[-1].strip()!="<br>":
                    while out and not out[-1].strip():out.pop()
                    if out and out[-1]!="---" and out[-1]!="<br>":out.extend(["","<br>",""])
                out.append(line)
            s="\n".join(out)+"\n"
    # Catch raw cross URLs and literal repository name in prose. Do not rewrite generic temporary variable names.
    s=re.sub(crossurl.pattern+r"[^\s<>\"')\]]*","",s,flags=re.I)
    if mode=="temp":
        s=re.sub(r"(?i)\b(?:Soomin-Jung/)?study-ai\b","학술 참고자료",s)
    else:
        s=re.sub(r"(?i)\bSoomin-Jung/temp\b","운영 기록",s)
        s=re.sub(r"(?<![\w/])(?:\x60temp\x60|temp)(?=\s*(?:저장소|에서 관리|에 (?:남|보존|분리|기록|유지)|의 (?:운영|기록|기존|원본)|와 분리|쪽))","운영 기록",s)
    if s!=orig:
        write(p,s);changed.append(rel)
# Report counterpart mentions including generic bare temp occurrences for manual inspection.
hits=[]
for p in sorted(root.rglob("*")):
    if not p.is_file() or ".git" in p.relative_to(root).parts or p.suffix not in (".md",".txt",".json",".py",".yml",".yaml",".mjs",".sh",".svg",".toml"):continue
    try:s=read(p)
    except UnicodeDecodeError:continue
    pat=r"\bstudy-ai\b" if mode=="temp" else r"\btemp\b"
    for i,line in enumerate(s.splitlines(),1):
        if re.search(pat,line,re.I):hits.append([p.relative_to(root).as_posix(),i,line[:220]])
print("CROSS_REMAIN="+json.dumps(hits,ensure_ascii=False))
print("CHANGED="+json.dumps(changed,ensure_ascii=False))
