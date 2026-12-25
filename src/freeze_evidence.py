import hashlib
import json
import time
from pathlib import Path

import os
ROOT = Path(os.environ.get("SATELLITE_FUSION_ROOT", Path(__file__).resolve().parents[1]))
SNAP = ROOT / "freeze_v1"

if not ROOT.exists():
    raise FileNotFoundError(f"Project root not found: {ROOT}")

if SNAP.exists():
    raise FileExistsError(
        f"{SNAP} already exists. Refusing to overwrite freeze evidence."
    )

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

files = (
    sorted((ROOT / "runs").glob("*.json"))
    + sorted((ROOT / "runs").glob("*.pt"))
    + sorted((ROOT / "results").rglob("*.csv"))
    + sorted((ROOT / "results").rglob("*.png"))
    + [ROOT / "data/processed/cache_seed42_cell1.npz"]
)

files = sorted({p for p in files if p.is_file()})

if not files:
    raise RuntimeError("No evidence files found. Freeze was not created.")

manifest = {
    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    "test_evaluated": False,
    "file_count": len(files),
    "files": []
}

for path in files:
    manifest["files"].append({
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": sha256(path)
    })

rows = []
for jf in sorted((ROOT / "runs").glob("*.json")):
    with open(jf, "r") as f:
        record = json.load(f)

    args = record.get("args", {})
    rows.append({
        "file": jf.name,
        "model": args.get("model"),
        "d": args.get("d"),
        "moddrop": args.get("moddrop"),
        "seed": args.get("seed"),
        "params": record.get("params"),
        "best_epoch": record.get("best_epoch")
    })

# Create the snapshot only after all source evidence has been read and hashed.
SNAP.mkdir(parents=False, exist_ok=False)

with open(SNAP / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

with open(SNAP / "SHA256SUMS.txt", "w") as f:
    for item in manifest["files"]:
        f.write(f"{item['sha256']}  {item['path']}\n")

with open(SNAP / "run_inventory.json", "w") as f:
    json.dump(rows, f, indent=2)

print("Freeze evidence created:", SNAP)
print("Files hashed:", len(manifest["files"]))
print("Run records:", len(rows))
print("Test evaluated:", manifest["test_evaluated"])
