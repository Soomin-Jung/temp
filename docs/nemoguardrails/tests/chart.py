"""Run the chart commands against temporary projected volumes and a live HTTP server."""

import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
ENTRY = [sys.executable, str(ROOT / "src/serve.py")]


def mount(root, policy, pattern, filename="config.yml"):
    # Reproduce the two levels of symlinks in a Kubernetes ConfigMap volume.
    path = root / policy
    data = path / "..2026"
    data.mkdir(parents=True)
    (path / "..data").symlink_to(data.name)
    (path / filename).symlink_to(f"..data/{filename}")
    cfg = yaml.safe_load((ROOT / "config/config.yml").read_text())
    cfg["rails"]["config"]["regex_detection"]["input"]["patterns"] = [pattern]
    (data / filename).write_text(yaml.safe_dump(cfg))


def run_server(root, default, expected):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = ["server", f"--config={root}", f"--default-config-id={default}",
            f"--port={port}", "--host=127.0.0.1"]
    proc = subprocess.Popen(ENTRY + args)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode}")
                try:
                    client.get("/v1/health").raise_for_status()
                    break
                except httpx.ConnectError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("server did not start")
            ids = client.get("/v1/rails/configs").raise_for_status().json()
            assert {entry["id"] for entry in ids} == set(expected)
            for policy in [None, *expected]:
                for text in [*expected.values(), "ordinary message"]:
                    rail = {"rail_types": ["input"]}
                    if policy:
                        rail["config_ids"] = [policy]
                    payload = {"model": "", "guardrails": rail,
                               "messages": [{"role": "user", "content": text}]}
                    r = client.post("/v1/checks", json=payload).raise_for_status().json()
                    block = text == expected[policy or default]
                    assert r["status"] == ("blocked" if block else "passed"), r
                    if block:
                        assert r["reason"] == "regex check input", r
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main():
    os.environ.update(NEMO_GUARDRAILS_IORAILS_ENGINE="1", NEMO_GUARDRAILS_NO_USAGE_STATS="1",
                      HF_HUB_OFFLINE="1", RAILS_PATH="/unused")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mount(root, "alpha", "ALPHA_ONLY")
        run_server(root, "alpha", {"alpha": "ALPHA_ONLY"})
        mount(root, "beta", "BETA_ONLY", "config.yaml")
        subprocess.run(ENTRY + ["check-config", tmp], check=True, timeout=30)
        run_server(root, "beta", {"alpha": "ALPHA_ONLY", "beta": "BETA_ONLY"})
        mount(root, "broken", "(?=unsupported)example")
        for args, message in [
            (["server", "--config", tmp, "--default-config-id=missing"], "Unknown --default-config-id"),
            (["server", "--config", tmp], "Multiple configurations require"),
            (["check-config", tmp + "/missing"], "Missing configuration directory"),
            (["check-config", tmp], "Invalid configuration: broken"),
        ]:
            result = subprocess.run(ENTRY + args, capture_output=True, text=True, timeout=30)
            assert result.returncode and message in result.stderr, result
    print("OK: chart init, single/multiple IDs, default, HTTP isolation and startup errors")


if __name__ == "__main__":
    main()
