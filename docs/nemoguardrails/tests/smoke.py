"""Exercise the real NeMo ASGI startup and /v1/checks; sample config only."""

import asyncio
from pathlib import Path

import httpx
from nemoguardrails.server.api import llm_rails_instances

import dtgpt_vectorscan as vs
from serve import app, configure

root = Path(__file__).resolve().parents[1] / "config"
configure(root)


async def main():
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:

            async def check(text, expected):
                payload = {
                    "model": "",
                    "messages": [{"role": "user", "content": text}],
                    "guardrails": {"config_ids": [root.name], "rail_types": ["input"]},
                }
                r = await client.post("/v1/checks", json=payload)
                if r.status_code != 200 or r.json()["status"] != expected:
                    raise RuntimeError((r.status_code, r.text[:200]))

            if (await client.get("/v1/health")).status_code != 200:
                raise RuntimeError("Health failed")
            await check("오늘 날씨", "passed")
            await check("Drm 해제", "blocked")
            await check("우회" + "가" * 30 + "DRM", "blocked")
            await check("DRM" + "가" * 31 + "해제", "passed")
            await check("DRM\n해제", "passed")
            await check("disable document protection", "blocked")
            for _ in range(5):
                await asyncio.gather(
                    check("정상 요청", "passed"),
                    check("DRM 우회", "blocked"),
                    check("오늘 날씨", "passed"),
                    check("우회 DRM", "blocked"),
                )
            if vs.scans != 26 or vs.compiled.cache_info().misses != 1:
                raise RuntimeError("Unexpected scan count or recompilation")
            engine = next(iter(llm_rails_instances.values()))
            if not engine.use_iorails_engine:
                raise RuntimeError("Unexpected engine fallback")
            await engine.shutdown()
    print("OK: IORails + Vectorscan, 26/26 decisions, one compile, health 200")


asyncio.run(main())
