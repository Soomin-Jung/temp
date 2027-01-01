"""Entrypoint for the upstreamyard config check and NeMo 0.25.0 server."""

import argparse
import logging
import os
from pathlib import Path

if os.getenv("NEMO_GUARDRAILS_IORAILS_ENGINE") != "1":
    raise RuntimeError("Set NEMO_GUARDRAILS_IORAILS_ENGINE=1 before importing NeMo")
# NeMo can register its own handlers. Respect the chart's log threshold globally.
level = os.getenv("NEMO_GUARDRAILS_LOG_LEVEL", "WARNING").upper()
logging.disable(max(logging.DEBUG, logging.getLevelNamesMapping()[level] - 1))

import uvicorn
from nemoguardrails import Guardrails, LLMRails, RailsConfig
from nemoguardrails.guardrails.iorails import IORails
from nemoguardrails.library.regex.rail import DETECT_REGEX_PATTERN
from nemoguardrails.server.api import app

import dtgpt_vectorscan as vs


def has_config(path):
    return any((path / name).is_file() for name in ("config.yml", "config.yaml"))


def discover(root):
    """Keep each chart mount separate. Never merge sibling policies."""
    if not root.is_dir():
        raise ValueError(f"Missing configuration directory: {root}")
    policies = {
        p.name: p
        for p in sorted(root.iterdir())
        if p.is_dir() and not p.name.startswith((".", "_")) and has_config(p)
    }
    if has_config(root):
        if policies:
            raise ValueError("Do not mix root and per-ID configuration files")
        return {root.name: root}
    if not policies:
        raise ValueError(f"No <id>/config.yml or <id>/config.yaml under {root}")
    # NeMo 0.25 treats <root>/config/config.yml as single-config mode.
    if len(policies) > 1 and "config" in policies:
        raise ValueError("Rename the reserved 'config' ID when using multiple IDs")
    return policies


def configure(root, default_id=None, *, check_only=False):
    if (
        LLMRails is not Guardrails
        or DETECT_REGEX_PATTERN.target != "dtgpt_vectorscan:detect_regex_pattern"
    ):
        raise RuntimeError("NeMo engine or regex manifest mismatch")
    policies = discover(root)
    if default_id is not None and default_id not in policies:
        raise ValueError(f"Unknown --default-config-id: {default_id}")
    if not check_only and len(policies) > 1 and default_id is None:
        raise ValueError("Multiple configurations require --default-config-id")

    for policy_id, path in policies.items():
        try:
            cfg = RailsConfig.from_path(str(path))
            reason = IORails.unsupported_reason(cfg)
            flows = list(cfg.rails.input.flows)
            # Keep the CPU-only policy strict. NeMo selects the engine per config.
            if policy_id == "security-regex" and (
                reason or cfg.models or flows != ["regex check input"]
            ):
                raise ValueError(reason or "Expected a model-free regex input configuration")
            if reason and (cfg.rails.tool_call.per_tool or cfg.rails.tool_result.per_tool):
                raise ValueError(f"Per-tool rails require IORails: {reason}")

            # Warm only input regex rails, including those in mixed policies.
            # Loading a semantic policy must not call its model during startup.
            if "regex check input" in flows:
                vs.warm_up(cfg)
        except Exception as exc:
            raise RuntimeError(f"Invalid configuration: {policy_id}") from exc
        engine = "LLMRails fallback" if reason else "IORails"
        print(f"Loaded policy: {policy_id} ({engine})", flush=True)

    if not check_only:
        app.default_config_id = default_id or next(iter(policies))
        # For one policy the API uses the directory basename as its ID.
        api_root = next(iter(policies.values())) if len(policies) == 1 else root
        app.rails_config_path = str(api_root)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    root = os.getenv("RAILS_PATH", "/config")
    check = commands.add_parser("check-config", allow_abbrev=False)
    check.add_argument("config", type=Path, nargs="?", default=root)
    server = commands.add_parser("server", allow_abbrev=False)
    server.add_argument("--config", type=Path, default=root)
    server.add_argument("--default-config-id")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    if args.command == "check-config":
        configure(args.config, check_only=True)
        return
    configure(args.config, args.default_config_id)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
