import json, re, subprocess, pathlib, posixpath, difflib, urllib.parse, collections
T=pathlib.Path("temp-src")
S=pathlib.Path("study-src")
OLD="a700045beb4162728e56a5bf89cfdbcf4eb4cf35"
MIG="31e1690be3f8527338fb799e7bda3408ba2ff90f"
SRC="3464d478ba395a559e3652588f7f10eb1d6e93b3"
DST="deed75938916ba7ff2fcc938c9c9c2845db99660"
def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args])
def blob(root,rev,path):
    return git(root,"show",rev+":"+path)
def allpaths(root,rev):
    return set(git(root,"ls-tree","-r","--name-only",rev).decode().splitlines())
mapping={}
for p in sorted((S/"migration").glob("*.json")):
    d=json.loads(p.read_text())
    assert d["source_commit"]==OLD
    for item in d["migrated"]:
        assert item["source"] not in mapping
        mapping[item["source"]]=item["target"]
assert len(mapping)==151
oldpaths=allpaths(T,OLD)
srcpaths=allpaths(T,SRC)
dstpaths=allpaths(S,DST)
migpaths=allpaths(S,MIG)
assert set(mapping)<=oldpaths&srcpaths and set(mapping.values())<=dstpaths&migpaths
link=re.compile(r"(!?\[[^\]\n]*\]\()([^)\s]+)(\))")
quiz=re.compile(r"^(?:자기\s*점검|자가\s*점검|학습\s*점검|복습\s*질문|확인\s*(?:과제|문제|질문)|검증\s*과제|퀴즈|자기\s*검증\s*(?:질문|과제)|손계산\s*과제|self[- ]assessment)(?:\s*[:：(\-–—]|$)",re.I)
def normal(data, drop_quiz=False):
    lines=data.decode("utf-8").splitlines()
    out=[]; fence=None; skip=0
    for line in lines:
        f=re.match(r"^\s*(\x60{3,}|~{3,})(.*)$",line)
        if f:
            if not fence: fence=f[1]
            elif f[1][0]==fence[0] and len(f[1])>=len(fence) and not f[2].strip(): fence=None
            if not skip: out.append(line.rstrip())
            continue
        h=re.match(r"^(#{2,6})\s+(.+)$",line) if not fence else None
        if skip:
            if not h or len(h[1])>skip: continue
            skip=0
        if not fence and drop_quiz and h:
            name=re.sub(r"^\s*\d+(?:[.-]\d+)*[.)]?\s*","",h[2]).strip()
            if quiz.match(name): skip=len(h[1]); continue
        if not fence and drop_quiz and re.match(r"^\s*(?:손으로 설명할 질문|확인 과제|학습 점검 질문|자기점검|자기 점검)\s*[:：]",line): continue
        if not fence and (not line.strip() or line.strip()=="<br>" or line.startswith("> 이관 원본:")): continue
        if not fence: line=link.sub(r"\1LINK\3",line)
        out.append(line.rstrip())
    return out
def coverage(a,b):
    m=difflib.SequenceMatcher(None,a,b,autojunk=False)
    missing=[x for op,i,j,k,l in m.get_opcodes() if op in ("delete","replace") for x in a[i:j]]
    return len(a),missing
report=[]
for source,target in sorted(mapping.items()):
    old=blob(T,OLD,source)
    current=blob(T,SRC,source)
    migrated=blob(S,MIG,target)
    latest=blob(S,DST,target)
    row={"source":source,"target":target}
    if not source.endswith(".md"):
        row["status"]="exact-asset" if old==current==migrated==latest else "retain-asset-difference"
    elif not current.startswith("# 문서 이관 안내".encode()) or ("https://github.com/Soomin-Jung/study-ai/blob/main/"+target).encode() not in current:
        row["status"]="retain-source-changed"
    else:
        n,missing=coverage(normal(old),normal(migrated))
        n2,missing2=coverage(normal(migrated,True),normal(latest,True))
        row.update(original_lines=n,missing_at_migration=len(missing),missing_since_migration=len(missing2))
        if not missing and not missing2:
            row["status"]="verified"
        else:
            row["status"]="retain-content-difference"
            row["missing_examples"]=[x[:160] for x in (missing+missing2)[:4]]
    report.append(row)
# Legacy Qwen4 files were not part of the original 151-item manifest.
for p,q in [("qwen4-35b-a3b-study/01-foundations.md","models/qwen4-35b-a3b/chapters/01-foundations.md"),("qwen4-35b-a3b-study/02-token-mixing.md","models/qwen4-35b-a3b/chapters/02-architecture.md")]:
    old=blob(T,"912c04af064676eef5e58a22a238e2956c564dce",p)
    new=blob(S,DST,q)
    n,missing=coverage(normal(old,True),normal(new,True))
    report.append({"source":p,"target":q,"status":"retain-legacy-rewritten","original_lines":n,"missing_lines":len(missing)})
# Plan: delete only byte-identical assets and verified Markdown, with no missing meaningful lines.
delete={r["source"]:r["target"] for r in report if r["status"] in ("verified","exact-asset")}
# If the retained files reference a deleted asset, use the canonical external URL.
# A directory link changes only if its entire subtree is being removed.
dirs={}
for p,q in delete.items():
    if p.endswith("/README.md") and q.endswith("/README.md"):
        a=p.removesuffix("/README.md"); b=q.removesuffix("/README.md")
        if not any(x.startswith(a+"/") and x not in delete for x in srcpaths): dirs[a]=b
rewrite={}
for p in sorted(srcpaths-set(delete)):
    if not p.endswith(".md"): continue
    raw=blob(T,SRC,p).decode("utf-8")
    def sub(m):
        t=m[2]
        if t.startswith(("#","http:","https:","mailto:","/")): return m[0]
        path,sep,anchor=t.partition("#")
        resolved=posixpath.normpath(posixpath.join(posixpath.dirname(p),urllib.parse.unquote(path)))
        if resolved in delete:
            url="https://github.com/Soomin-Jung/study-ai/blob/main/"+delete[resolved]
        elif resolved in dirs:
            url="https://github.com/Soomin-Jung/study-ai/tree/main/"+dirs[resolved]
        else: return m[0]
        return m[1]+url+(sep+anchor if sep else "")+m[3]
    new=link.sub(sub,raw)
    if new!=raw: rewrite[p]=new
# Check non-Markdown retained references to removed relative files by explicit path or basename for scripts.
# All non-Markdown exact assets are held back if a surviving executable references the old path.
for p in list(delete):
    if p.endswith(".md"): continue
    name=posixpath.basename(p)
    refs=[]
    for q in srcpaths-set(delete):
        if q.endswith((".py",".sh",".mjs",".yaml",".yml",".json",".toml",".def")):
            data=blob(T,SRC,q)
            if p.encode() in data or (posixpath.dirname(p)==posixpath.dirname(q) and name.encode() in data):
                refs.append(q)
    if refs:
        delete.pop(p)
        next(r for r in report if r["source"]==p).update(status="retain-executable-reference",references=refs)
# Recompute directory mappings and rewrites after asset holds.
dirs={}
for p,q in delete.items():
    if p.endswith("/README.md") and q.endswith("/README.md"):
        a=p.removesuffix("/README.md"); b=q.removesuffix("/README.md")
        if not any(x.startswith(a+"/") and x not in delete for x in srcpaths): dirs[a]=b
rewrite={}
for p in sorted(srcpaths-set(delete)):
    if not p.endswith(".md"): continue
    raw=blob(T,SRC,p).decode("utf-8")
    new=link.sub(sub,raw)
    if new!=raw: rewrite[p]=new
summary=dict(collections.Counter(r["status"] for r in report))
audit={"source_original":OLD,"temp_before":SRC,"study_migrated":MIG,"study_current":DST,"summary":summary,"deleted":sorted(delete),"rewritten":sorted(rewrite),"items":report}
print("AUDIT_SUMMARY="+json.dumps({"summary":summary,"delete":len(delete),"rewritten":len(rewrite),"retained":[{k:v for k,v in r.items() if k!="missing_examples"} for r in report if r["source"] not in delete]},ensure_ascii=False))
# Prepare a reviewable tree on the audit branch, not main. The final main commit is made only after review.
for p in delete: (T/p).unlink()
for p,new in rewrite.items(): (T/p).write_text(new,encoding="utf-8")
(T/"docs/conventions/study-ai-cleanup-audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
migration=T/"docs/conventions/study-ai-migration.md"
migration.write_text(migration.read_text()+"\n## 2026-12-16 중복 파일 삭제 감사\n\n원본과 이관 시점 및 최신 study-ai 본문을 비교하여 검증된 파일 "+str(len(delete))+"개만 삭제했다. 차이가 확인되거나 비교가 충분하지 않은 파일은 보존했다. 삭제 및 유지의 파일별 근거: [감사 결과](study-ai-cleanup-audit.json). 이전 본문은 Git history에서 복구할 수 있다.\n",encoding="utf-8")
print("AUDIT_CHANGED="+json.dumps({"deleted":sorted(delete),"rewritten":sorted(rewrite)},ensure_ascii=False))
