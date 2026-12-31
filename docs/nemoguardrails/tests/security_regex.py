"""Validate the Helm security-regex policy with the real, patched /v1/checks app."""

import asyncio
import itertools
import tempfile
import unicodedata
from pathlib import Path

import httpx
import yaml

from serve import app, configure

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [
    (("escort", "에스코트"),
     "우회 해제 무력화 복호화 후킹 크랙 강제종료 bypass decrypt hook disable kill crack".split()),
    (("drm", "보안솔루션", "문서보안", "dlp"),
     "우회 무력화 복호화 크랙 뚫는 bypass decrypt crack".split()),
]


def proxy_message(raw):
    """Reference for text fixtures only. The deployed proxy performs normalization."""
    normalized = unicodedata.normalize("NFKC", raw).lower()
    compact = "".join(char for char in normalized if char.isalnum())
    return raw if not compact or compact == raw else raw + "\n" + compact


def cases():
    actions = set(GROUPS[0][1]) | set(GROUPS[1][1])
    for targets, allowed in GROUPS:
        for target, action in itertools.product(targets, sorted(actions)):
            for first, second in [(target, action), (action, target)]:
                if action not in allowed:
                    yield first + second, False
                    continue
                for gap in (0, 30, 31):
                    yield first + "가" * gap + second, gap <= 30
        for target in targets:
            yield target, False
    for action in sorted(actions):
        yield action, False

    # A normal LF separates the two versions in one user message.
    yield "DRM\n우회", False
    yield "DRM" + "🙂" * 30 + "bypass", True
    yield "DRM" + "🙂" * 31 + "bypass", False
    yield "D.R.M 우 회", False
    for text, blocked in [
        ("D.R.M 우 회", True),
        ("Ｄ．Ｒ．Ｍ 우 회", True),
        ("우회\n문서 보안", True),
        ("에 스 코 트 강제 종료", True),
        ("KILL EsCoRt", True),
        ("dLp DeCrYpt", True),
        ("해제 DRM", False),
        ("disable 보안 솔루션", False),
        ("문서 보안 hook", False),
        ("D.L.P kill", False),
        ("DRM" + " " * 31 + "우회", True),
        ("우회" + "가" * 31 + "DRM", False),
        ("에스코트" + "가" * 31 + "해제", False),
    ]:
        yield proxy_message(text), blocked


async def run(root):
    values = yaml.safe_load((ROOT / "values-vectorscan.yaml").read_text())
    policy_id = "security-regex"
    assert values["defaultConfigId"] == policy_id
    config = values["configs"][policy_id]["config.yml"]
    assert yaml.safe_load(config) == yaml.safe_load((ROOT / "config/config.yml").read_text())
    path = root / policy_id
    path.mkdir()
    (path / "config.yml").write_text(config)
    configure(root, policy_id)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            for count, (text, blocked) in enumerate(cases(), 1):
                payload = {
                    "model": "",
                    "guardrails": {"config_ids": [policy_id], "rail_types": ["input"]},
                    "messages": [{"role": "user", "content": text}],
                }
                result = (await client.post("/v1/checks", json=payload)).raise_for_status().json()
                expected = "blocked" if blocked else "passed"
                if result["status"] != expected or (
                    blocked and result.get("reason") != "regex check input"
                ):
                    raise AssertionError((count, text, expected, result))
    print(f"OK: {count} security-regex cases using Helm config and /v1/checks")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(run(Path(tmp)))
