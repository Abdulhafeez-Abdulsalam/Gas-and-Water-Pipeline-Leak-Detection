"""Materialise a split as an Ultralytics-style YOLO dataset (symlinks, no copies).

  python scripts/data/export_yolo.py                      # pooled 70/15/15 split
  python scripts/data/export_yolo.py --lofo gas-leak      # leave-one-family-out fold

Writes data/processed/<name>/{images,labels}/{train,val,test}/ and data.yaml.
Negative and background images get no label file, which Ultralytics treats
as background.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import INTERIM, PROCESSED, SPLITS, p1_classes  # noqa: E402

POOL = INTERIM / "pool" / "images"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lofo", help="held-out family for a leave-one-family-out fold")
    ap.add_argument("--drop-unspecified", action="store_true",
                    help="drop leak_unspecified boxes (and images left with none) instead of keeping the class")
    a = ap.parse_args()

    base = SPLITS / "p1_v0"
    rows = {r["uid"]: r for r in csv.DictReader(open(base / "labels.csv"))}
    if a.lofo:
        fold = json.loads((base / "lofo" / f"{a.lofo}.json").read_text())
        assign = {u: "train" for u in fold["train"]} | {u: "test" for u in fold["test"]}
        name = f"p1_v0_lofo_{a.lofo}"
    else:
        assign = {u: r["split"] for u, r in rows.items()}
        name = "p1_v0"
    classes = p1_classes()
    if a.drop_unspecified:
        classes = [c for c in classes if c != "leak_unspecified"]
        name += "_nounspec"
    cid = {c: i for i, c in enumerate(classes)}

    out = PROCESSED / name
    if out.exists():
        shutil.rmtree(out)
    files = {p.stem: p for p in POOL.iterdir()}
    n = {}
    for uid, split in assign.items():
        boxes = [b for b in json.loads(rows[uid]["boxes"]) if b[0] in cid]
        if a.drop_unspecified and rows[uid]["type"] == "leak" and not boxes:
            continue
        img = files[uid]
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        (out / "images" / split / img.name).symlink_to(img)
        if boxes:
            (out / "labels" / split / f"{uid}.txt").write_text(
                "".join(f"{cid[c]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))
        n[split] = n.get(split, 0) + 1
    splits = sorted(n)
    cfg = {"path": str(out), "names": dict(enumerate(classes))}
    for s in splits:
        cfg["val" if s == "val" else s] = f"images/{s}"
    if "val" not in cfg and "test" in cfg:
        cfg["val"] = "images/test"   # Ultralytics requires a val entry
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"{out}: {n}")


if __name__ == "__main__":
    main()
