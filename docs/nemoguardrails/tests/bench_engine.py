"""Synthetic warm single-thread scan comparison. Python 3.12 + hyperscan 0.9.1."""

import random
import re
import statistics
import string
import sys
import time

import hyperscan as hs

flag = hs.HS_FLAG_SINGLEMATCH | hs.HS_FLAG_UTF8 | hs.HS_FLAG_UCP | hs.HS_FLAG_CASELESS


def measure(fn):
    runs = 1
    while True:
        t = time.perf_counter()
        for _ in range(runs):
            fn()
        d = time.perf_counter() - t
        if d >= 0.012:
            break
        runs *= 2
    out = []
    for _ in range(7):
        t = time.perf_counter()
        for _ in range(runs):
            fn()
        out.append((time.perf_counter() - t) * 1000 / runs)
    return statistics.median(out)


def bench(n, size, kind):
    rng = random.Random(120)
    tokens = [
        "".join(rng.choices(string.ascii_uppercase, k=5)) for i in range(n - 1)
    ] + ["DRM"]
    patterns = [
        t if kind == "keyword" else t + r".{0,30}(?:해제|변경|disable)" for t in tokens
    ]
    assert len(set(patterns)) == n
    py = [re.compile(p, re.IGNORECASE) for p in patterns]
    db = hs.Database(mode=hs.HS_MODE_BLOCK)
    start = time.perf_counter()
    db.compile(
        expressions=[p.encode() for p in patterns], ids=list(range(n)), flags=[flag] * n
    )
    build = (time.perf_counter() - start) * 1000
    scratch = hs.Scratch(db)

    def runpy():
        return [i for i, p in enumerate(py) if p.search(text)]

    def runhs():
        found = []
        db.scan(
            text.encode(),
            match_event_handler=lambda i, *args: found.append(i),
            scratch=scratch,
        )
        return sorted(found)

    base = "고객 요청을 검토합니다. Please review access logs. 사용 권한 확인과 document status 123.\n"
    for hit in [False, True]:
        end = "DRM 설정 변경" if hit else ""
        text = (base * (size // len(base) + 1))[: size - len(end)] + end
        assert runpy() == runhs() == ([n - 1] if hit else [])
        a, b = measure(runpy), measure(runhs)
        print(
            kind,
            n,
            len(text),
            len(text.encode()),
            "hit" if hit else "miss",
            f"{a:.5f} {b:.5f} {a / b:.1f}x {build:.1f}ms",
            flush=True,
        )


if __name__ == "__main__":
    print(sys.version, hs.__version__)
    print("pattern count chars bytes case re_ms vectorscan_ms speedup build_ms")
    for kind in ["keyword", "near"]:
        for size in [1024, 32768]:
            for n in (1, 10, 100, 500):
                bench(n, size, kind)
