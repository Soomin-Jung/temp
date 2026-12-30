"""Run each variant as a separate interpreter. No real user data."""

import asyncio
import os
import random
import shutil
import statistics
import string
import sys
import tempfile
import time
from pathlib import Path

import httpx
import yaml

variant = sys.argv[1]
assert variant in ("base", "v1", "v2", "io_re")
os.environ["NEMO_GUARDRAILS_IORAILS_ENGINE"] = (
    "1" if variant in ("v2", "io_re") else "0"
)
os.environ["NEMO_GUARDRAILS_NO_USAGE_STATS"] = "1"
from nemoguardrails.library.regex.rail import DETECT_REGEX_PATTERN
from nemoguardrails.server import api

assert DETECT_REGEX_PATTERN.target.startswith("dtgpt_vectorscan:") == (variant == "v2")
ROOT = Path(__file__).resolve().parent.parent


async def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "policy"
        rng = random.Random(120)
        tokens = [
            "".join(rng.choices(string.ascii_uppercase, k=5)) for _ in range(99)
        ] + ["DRM"]
        pats = [t + r".{0,30}(?:해제|변경|disable)" for t in tokens]
        if variant == "v1":
            shutil.copytree(ROOT / "tests" / "custom", d)
            cfg = yaml.safe_load((d / "config.yml").read_text())
            cfg["custom_data"]["vectorscan"]["rules"] = [
                {"id": i + 1, "pattern": p} for i, p in enumerate(pats)
            ]
        else:
            d.mkdir()
            cfg = yaml.safe_load((ROOT / "config/config.yml").read_text())
            cfg["rails"]["config"]["regex_detection"]["input"]["patterns"] = pats
        (d / "config.yml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
        api.app.rails_config_path = tmp
        api.app.single_config_mode = False
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://test"
        ) as c:

            async def run(text, expected):
                payload = {
                    "model": "",
                    "messages": [{"role": "user", "content": text}],
                    "guardrails": {"config_ids": ["policy"], "rail_types": ["input"]},
                }
                t = time.perf_counter()
                r = await c.post("/v1/checks", json=payload)
                dt = (time.perf_counter() - t) * 1000
                assert r.status_code == 200, r.status_code
                ok = r.json()["status"] == expected
                if len(text) < 100:
                    assert ok
                return dt, ok

            for text, expected in [
                ("DRM 변경", "blocked"),
                ("DRM" + "가" * 31 + "해제", "passed"),
                ("DRM" + "가" * 30 + "해제", "blocked"),
            ]:
                await run(text, expected)
            engine = api.llm_rails_instances["policy"]
            if variant == "v2":
                import dtgpt_vectorscan as vs

                assert engine.use_iorails_engine and vs.scans == 3
            if variant == "io_re":
                assert engine.use_iorails_engine
            base = "고객 요청을 검토합니다. Please review access logs. 사용 권한 확인과 document status 123.\n"
            for n in (1024, 32768):
                text = (base * (n // len(base) + 1))[:n]
                for concurrency, count in [(1, 15), (4, 24)]:
                    records = []
                    stalls = []
                    loop = asyncio.get_running_loop()

                    async def pulse():
                        while True:
                            target = loop.time() + 0.005
                            await asyncio.sleep(0.005)
                            stalls.append(max(0, (loop.time() - target) * 1000))

                    task = asyncio.create_task(pulse())
                    await asyncio.sleep(0)
                    t = time.perf_counter()
                    for _ in range(count // concurrency):
                        records.extend(
                            await asyncio.gather(
                                *[run(text, "passed") for _ in range(concurrency)]
                            )
                        )
                    elapsed = time.perf_counter() - t
                    await asyncio.sleep(0.006)
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    valid = sum(ok for _, ok in records)
                    print(
                        "BENCH",
                        variant,
                        n,
                        concurrency,
                        count,
                        round(statistics.median(dt for dt, _ in records), 3),
                        round(valid / elapsed, 2),
                        round(max(stalls), 2),
                        count - valid,
                        file=sys.stderr,
                        flush=True,
                    )
            if variant == "v2":
                assert vs.scans == 3 + 2 * (15 + 24)
            if variant in ("v2", "io_re"):
                await engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
