"""Flag stock-photo watermarks (Shutterstock, Alamy, ...) with OCR.

Several leak sources were scraped from the web; a detector trained on them can
learn the watermark as a shortcut. make_splits.py keeps flagged clusters in
train only.

OCR is slow (seconds per image), so one image per duplicate cluster is read:
the largest member. A cluster is flagged if that image shows a stock keyword.
Each image is read twice (as is and inverted, since stock watermarks are
semi-transparent white text), with sparse-text segmentation (--psm 11).

Keywords were chosen on the 133 v11 val/test images plus 40 b-pavve images:
"©", ".com" and "www." matched OCR noise far more often than real marks and
are not used. Tesseract misreads "shutterstock" as "shutterstuck",
"shuttersteck" etc., so the pattern is loose.

Incremental: images already in watermarks.csv are kept, and clusters with an
audited member are skipped (use --fresh to redo everything). make_splits.py
flags a cluster if any member is flagged, so re-clustering needs no re-run.

Output: data/interim/watermarks.csv (uid, source_id, watermark, hits).
Needs the tesseract binary (apt-get install tesseract-ocr).
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import INTERIM, load_registry  # noqa: E402

POOL = INTERIM / "pool" / "images"
KEYWORDS = re.compile(
    r"shut+er|sh?utterst|stock|alamy|dreamstime|getty|depositphoto|123rf|freepik|vecteezy|adobe|image\s*id",
    re.I)
MIN_SIDE = 640   # upscale smaller images so watermark text is legible
# D-Fire is surveillance/fire footage published as CC0; no stock watermarks.
DEFAULT_SKIP = ["dfire_smoke"]


def _ocr(job):
    uid, name = job
    with Image.open(POOL / name) as im:
        g = ImageOps.autocontrast(im.convert("L"))
    s = min(g.size)
    if s < MIN_SIDE:
        f = MIN_SIDE / s
        g = g.resize((round(g.width * f), round(g.height * f)))
    txt = " ".join(pytesseract.image_to_string(x, config="--psm 11") for x in (g, ImageOps.invert(g)))
    hits = sorted({m.lower() for m in KEYWORDS.findall(txt)})
    return uid, hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=DEFAULT_SKIP, help="source ids not to audit")
    ap.add_argument("--fresh", action="store_true", help="ignore earlier results")
    a = ap.parse_args()
    out = INTERIM / "watermarks.csv"
    done = {}
    if out.exists() and not a.fresh:
        done = {r["uid"]: r for r in csv.DictReader(open(out))}

    roles = {s["id"]: s["role"] for s in load_registry()["sources"]}
    clusters = {r["uid"]: r["cluster"] for r in csv.DictReader(open(INTERIM / "clusters.csv"))}
    members: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in csv.DictReader(open(INTERIM / "manifest.csv")):
        if roles.get(r["source_id"]) in ("leak_pool", "negative") and r["source_id"] not in a.skip:
            members[clusters[r["uid"]]][r["uid"]] = r
    names = {p.stem: p.name for p in POOL.iterdir()}
    picks = [max(m.values(), key=lambda r: (int(r["width"]) * int(r["height"]), r["uid"]))
             for m in members.values() if not done.keys() & m.keys()]
    print(f"OCR on {len(picks)} cluster images ({len(done)} earlier results kept)")
    t = time.time()
    with mp.Pool() as pool:
        res = dict(pool.imap_unordered(_ocr, [(r["uid"], names[r["uid"]]) for r in picks], chunksize=4))
    for r in picks:
        hits = res[r["uid"]]
        done[r["uid"]] = {"uid": r["uid"], "source_id": r["source_id"],
                          "watermark": int(bool(hits)), "hits": " ".join(hits)}
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "source_id", "watermark", "hits"])
        w.writeheader()
        w.writerows(done[u] for u in sorted(done))
    n = sum(bool(h) for h in res.values())
    print(f"{n}/{len(picks)} new images flagged in {time.time() - t:.0f}s -> {out}")


if __name__ == "__main__":
    main()
