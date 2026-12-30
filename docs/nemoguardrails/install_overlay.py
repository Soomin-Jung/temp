"""Build step only. Modify the disposable image venv, never a live server."""

import hashlib
import sys
from importlib.metadata import distribution
from pathlib import Path

d = distribution("nemoguardrails")
if d.version != "0.25.0":
    raise SystemExit(
        "Review the NeMo version and rerun contract tests before updating."
    )
root = Path(d.locate_file("nemoguardrails")).resolve()
if sys.prefix == sys.base_prefix or not root.is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("Requires a separate build venv.")
f = root / "library/regex/rail.py"
src = f.read_bytes()
if (
    hashlib.sha256(src).hexdigest()
    != "eafe303653fd69576d9d8871e360ef9e64a50f1eff6a612e0642f671bf21c161"
):
    raise SystemExit("Unexpected upstream regex manifest. Review diff before applying.")
old = b'target="nemoguardrails.library.regex.actions:detect_regex_pattern"'
new = b'target="dtgpt_vectorscan:detect_regex_pattern"'
if src.count(old) != 1:
    raise SystemExit("Manifest target changed.")
out = src.replace(old, new)
compile(out, str(f), "exec")
f.write_bytes(out)
for p in (f.parent / "__pycache__").glob("rail.*.pyc"):
    p.unlink()
print(f"Installed single manifest change: {f}")
