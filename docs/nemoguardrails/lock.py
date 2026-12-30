from email.parser import BytesParser
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

out = {}
for w in Path("wheels").glob("*.whl"):
    with ZipFile(w) as z:
        meta = BytesParser().parsebytes(
            z.read(next(p for p in z.namelist() if p.endswith(".dist-info/METADATA")))
        )
    name = meta["Name"].lower()
    if name in out:
        raise ValueError(f"Duplicate {name}. Start with an empty wheel directory.")
    out[name] = (
        f"{name}=={meta['Version']} --hash=sha256:{sha256(w.read_bytes()).hexdigest()}"
    )
if not out:
    raise ValueError("Missing wheels")
Path("requirements.lock").write_text("\n".join(out[k] for k in sorted(out)) + "\n")
print("locked", len(out))
