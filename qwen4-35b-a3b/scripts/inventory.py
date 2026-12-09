import json, pathlib, struct, math, sys
root = pathlib.Path(sys.argv[1])
seen = set()
for p in sorted(root.rglob("*.safetensors")):
    with p.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 100_000_000:
            raise ValueError(f"Unexpected header length: {p}")
        hdr = json.loads(f.read(size))
    for name, item in hdr.items():
        if name == "__metadata__":
            continue
        dims = item["shape"]
        start, end = item["data_offsets"]
        key = (str(p.relative_to(root)), name)
        if key in seen:
            raise ValueError(key)
        seen.add(key)
        print(p.name, name, item["dtype"], dims,
              math.prod(dims), end-start, sep="\t")
