"""Load the upstream ASGI app and preflight the input rail once per worker."""

import logging
import os
from pathlib import Path

if os.getenv("NEMO_GUARDRAILS_IORAILS_ENGINE") != "1":
    raise RuntimeError("Set NEMO_GUARDRAILS_IORAILS_ENGINE=1 before importing NeMo")
logging.disable(logging.DEBUG)
from nemoguardrails import Guardrails, LLMRails, RailsConfig
from nemoguardrails.guardrails.iorails import IORails
from nemoguardrails.library.regex.rail import DETECT_REGEX_PATTERN
from nemoguardrails.server.api import app

import dtgpt_vectorscan as vs

root = Path(
    os.getenv("RAILS_PATH", str(Path(__file__).resolve().parent.parent / "config"))
).resolve()
if (
    LLMRails is not Guardrails
    or DETECT_REGEX_PATTERN.target != "dtgpt_vectorscan:detect_regex_pattern"
):
    raise RuntimeError("NeMo engine or regex manifest mismatch")
cfg = RailsConfig.from_path(str(root))
reason = IORails.unsupported_reason(cfg)
if reason or cfg.models or list(cfg.rails.input.flows) != ["regex check input"]:
    raise RuntimeError(reason or "Expected a model-free regex input configuration")
vs.scanner_for(cfg).scan("warm up")
app.rails_config_path = str(root)
app.default_config_id = root.name
