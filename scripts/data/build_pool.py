"""Import downloaded sources into one image pool with P1 v0 labels.

For every downloaded source in data/sources.yaml this reads the YOLO export,
maps each class through the source's class_map, and writes:

  data/interim/pool/images/<uid><ext>   one file per distinct byte-identical image
  data/interim/manifest.csv             one row per (source, file) occurrence

uid is the first 16 hex chars of the image's SHA-1, so byte-identical files
from different sources share one uid. Boxes are stored per occurrence as JSON
([[class, cx, cy, w, h], ...], normalised). Polygon labels (segmentation
exports) are converted to their bounding boxes.

Unknown source classes stop the run: every class must be mapped explicitly.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMG_EXT, INTERIM, RAW, p1_classes, sources  # noqa: E402

POOL = INTERIM / "pool" / "images"
MANIFEST = INTERIM / "manifest.csv"
FIELDS = ["uid", "source_id", "role", "orig_split", "file", "orig_stem",
          "width", "height", "n_boxes", "boxes", "orig_classes"]
RF_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$")


def parse_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text().split("\n"):
        v = line.split()
        if not v:
            continue
        c, xs = int(v[0]), [float(x) for x in v[1:]]
        if len(xs) == 4:
            out.append((c, *xs))
        elif len(xs) >= 6 and len(xs) % 2 == 0:  # polygon -> bbox
            px, py = xs[0::2], xs[1::2]
            x0, x1, y0, y1 = min(px), max(px), min(py), max(py)
            out.append((c, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
        else:
            raise ValueError(f"unparseable label line in {path}: {line!r}")
    return out


def import_source(src: dict, classes: list[str], rows: list[dict]) -> dict:
    edir = RAW / src["id"] / "export"
    if not (edir / ".complete").exists():
        return {"source": src["id"], "status": "not downloaded"}
    names = yaml.safe_load((edir / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    cmap = src.get("class_map") or {}
    unknown = sorted({n for n in names if n not in cmap})
    if unknown and src["role"] != "negative":
        raise SystemExit(f"{src['id']}: unmapped classes {unknown}; add them to class_map")
    n_img = 0
    for split_dir in sorted(p for p in edir.iterdir() if p.is_dir()):
        for img in sorted((split_dir / "images").glob("*")):
            if img.suffix.lower() not in IMG_EXT:
                continue
            data = img.read_bytes()
            uid = hashlib.sha1(data).hexdigest()[:16]
            dst = POOL / f"{uid}{img.suffix.lower()}"
            if not dst.exists():
                shutil.copyfile(img, dst)
            with Image.open(dst) as im:
                w, h = im.size
            boxes, orig = [], []
            for c, cx, cy, bw, bh in parse_label(split_dir / "labels" / f"{img.stem}.txt"):
                name = names[c]
                orig.append(name)
                p1 = None if src["role"] == "negative" else cmap.get(name)
                if p1 is not None:
                    boxes.append([p1, round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)])
            rows.append({
                "uid": uid, "source_id": src["id"], "role": src["role"],
                "orig_split": split_dir.name, "file": img.name,
                "orig_stem": RF_SUFFIX.sub("", img.stem), "width": w, "height": h,
                "n_boxes": len(boxes), "boxes": json.dumps(boxes),
                "orig_classes": json.dumps(sorted(set(orig))),
            })
            n_img += 1
    bad = [b for r in rows if r["source_id"] == src["id"] for b in json.loads(r["boxes"]) if b[0] not in classes]
    if bad:
        raise SystemExit(f"{src['id']}: class_map targets not in p1_classes: {sorted({b[0] for b in bad})}")
    return {"source": src["id"], "status": "imported", "images": n_img}


def main() -> None:
    POOL.mkdir(parents=True, exist_ok=True)
    classes = p1_classes()
    rows: list[dict] = []
    for src in sources():
        if src["kind"] != "roboflow":
            print(f"[skip] {src['id']}: kind {src['kind']} has no importer yet")
            continue
        print(import_source(src, classes, rows))
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} occurrences, {len({r['uid'] for r in rows})} distinct files -> {MANIFEST}")


if __name__ == "__main__":
    main()
