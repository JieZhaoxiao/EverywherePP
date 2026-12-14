"""Load the original images and validate each published panel by filename."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ASSETS = Path(__file__).resolve().parent / "assets"


def load_labels(path=None):
    with Path(path or DATA / "labels.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        name = row["filename"]
        if not name.endswith(".png") or Path(name).name != name or "\\" in name:
            raise ValueError(f"Invalid filename {name!r}")
        for field in ("label", "targeted_label"):
            row[field] = int(row[field])
            if not 0 <= row[field] < 1000:
                raise ValueError(f"Invalid {field} for {name}")
        if row["label"] == row["targeted_label"]:
            raise ValueError(f"Identical source and target for {name}")
    if not rows or len({r["filename"] for r in rows}) != len(rows):
        raise ValueError("Labels must contain unique, nonempty filenames")
    return rows


def load_data(ranking_path=None):
    rows = load_labels()
    names = {r["filename"] for r in rows}
    if len(names) != 1000 or len(rows) != 1000:
        raise ValueError("Expected 1000 unique filenames in data/labels.csv")
    ranks = json.loads(Path(ranking_path or ASSETS / "rankings_M4.json").read_text(encoding="utf-8"))
    if set(ranks) != names:
        raise ValueError("Ranking filenames do not match data/labels.csv")
    for name, rank in ranks.items():
        if rank is not None and (not all(type(i) is int for i in rank) or sorted(rank) != list(range(16))):
            raise ValueError(f"Invalid window ranking for {name}")
    return rows, ranks


def panels():
    return json.loads(Path(__file__).with_name("panels.json").read_text(encoding="utf-8"))


def clean_pixels(filename):
    import numpy as np
    from PIL import Image
    with Image.open(DATA / "images" / filename) as im:
        return np.array(im.resize((224, 224), Image.Resampling.BICUBIC).convert("RGB"))


def verify():
    import numpy as np
    from PIL import Image
    inputs = json.loads((ASSETS / "INPUTS.json").read_text(encoding="utf-8"))
    for rel, digest in inputs.items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed experiment input: {rel}")
    print("Verified labels, prompts, class names, rankings and panel settings")
    upstream = json.loads((ASSETS / "UPSTREAM_FILES.json").read_text(encoding="utf-8"))
    for rel, digest in upstream["files"].items():
        path = ROOT / "TransferAttack" / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or changed upstream file: {rel}")
    print(f"Verified {len(upstream['files'])} TransferAttack files at {upstream['commit']}")
    rows, ranks = load_data()
    names = {r["filename"] for r in rows}
    folders = ["data/images", *panels()]
    if len(folders) != 7:
        raise ValueError("Expected one clean set and six evaluated panels")
    expected = {}
    for line in (ASSETS / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        if rel in expected:
            raise ValueError(f"Duplicate manifest entry {rel}")
        expected[rel] = digest
    if set(expected) != {f"{folder}/{name}" for folder in folders for name in names}:
        raise ValueError("Incomplete or unexpected manifest entries")
    for folder in folders:
        if {p.name for p in (ROOT / folder).glob("*.png")} != names:
            raise ValueError(f"Filename mismatch in {folder}")
    peak = {folder: 0 for folder in folders[1:]}
    for row in rows:
        name = row["filename"]
        clean = clean_pixels(name).astype(np.int16)
        for folder in folders:
            rel = f"{folder}/{name}"
            path = ROOT / rel
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected[rel]:
                raise ValueError(f"SHA256 mismatch in {rel}")
            if folder == "data/images":
                continue
            with Image.open(path) as im:
                if im.format != "PNG" or im.mode != "RGB" or im.size != (224, 224):
                    raise ValueError(f"Unexpected PNG format in {rel}")
                distance = int(np.abs(np.asarray(im, dtype=np.int16) - clean).max())
            if distance > 16:
                raise ValueError(f"Pixel bound exceeded in {rel}: {distance}")
            peak[folder] = max(peak[folder], distance)
    print(f"Verified {len(expected)} PNGs. Missing rankings with random fallback: {sum(r is None for r in ranks.values())}")
    for folder, bound in peak.items():
        print(f"{folder}: {len(rows)} images, maximum pixel change {bound}/255")
