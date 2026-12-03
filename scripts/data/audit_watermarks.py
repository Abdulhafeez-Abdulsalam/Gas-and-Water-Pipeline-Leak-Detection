"""Flag stock-photo watermarks (Shutterstock, Alamy, ...) with OCR.

Several leak sources were scraped from the web; a detector trained on them can
learn the watermark as a shortcut. make_splits.py keeps flagged clusters in
train only.

Sources marked web_scraped in the registry have every distinct image read
(the largest copy of a cluster is often a crop without the mark); other
sources have one image per duplicate cluster read, the largest member.
make_splits.py flags a cluster if any member is flagged.
Each image is read twice (as is and inverted, since stock watermarks are
semi-transparent white text), with sparse-text segmentation (--psm 11).

Keywords were chosen on the 133 v11 val/test images plus 40 b-pavve images:
"©", ".com" and "www." matched OCR noise far more often than real marks and
are not used. Tesseract misreads "shutterstock" as "shutterstuck",
"shuttersteck" etc., so the pattern is loose.

Incremental: results are appended as they finish, images already in
watermarks.csv are kept, and clusters with an audited member are skipped, so
an interrupted run resumes (use --fresh to redo everything). Leak-source
clusters are read first. make_splits.py
flags a cluster if any member is flagged, so re-clustering needs no re-run.

Output: data/interim/watermarks.csv (uid, source_id, watermark, hits).
Needs the tesseract binary (apt-get install tesseract-ocr).
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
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
FIELDS = ["uid", "source_id", "watermark", "hits"]
os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # one tesseract thread per worker process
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
    if out.exists() and a.fresh:
        out.unlink()
    if out.exists():
        done = {r["uid"]: r for r in csv.DictReader(open(out))}

    reg = load_registry()["sources"]
    roles = {s["id"]: s["role"] for s in reg}
    web = {s["id"] for s in reg if s.get("web_scraped")}
    clusters = {r["uid"]: r["cluster"] for r in csv.DictReader(open(INTERIM / "clusters.csv"))}
    members: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in csv.DictReader(open(INTERIM / "manifest.csv")):
        if roles.get(r["source_id"]) in ("leak_pool", "negative") and r["source_id"] not in a.skip:
            members[clusters[r["uid"]]][r["uid"]] = r
    names = {p.stem: p.name for p in POOL.iterdir()}
    picks = {r["uid"]: r for m in members.values() for r in m.values()
             if r["source_id"] in web and r["uid"] not in done}
    for m in members.values():
        if not any(r["source_id"] in web for r in m.values()) and not done.keys() & m.keys():
            r = max(m.values(), key=lambda r: (int(r["width"]) * int(r["height"]), r["uid"]))
            picks[r["uid"]] = r
    picks = list(picks.values())
    picks.sort(key=lambda r: (roles[r["source_id"]] != "leak_pool", r["uid"]))
    print(f"OCR on {len(picks)} cluster images ({len(done)} earlier results kept)")
    t = time.time()
    src = {r["uid"]: r["source_id"] for r in picks}
    new = not out.exists()
    n = 0
    with open(out, "a", newline="") as f, mp.Pool() as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        jobs = [(r["uid"], names[r["uid"]]) for r in picks]
        for i, (uid, hits) in enumerate(pool.imap_unordered(_ocr, jobs, chunksize=2), 1):
            row = {"uid": uid, "source_id": src[uid], "watermark": int(bool(hits)), "hits": " ".join(hits)}
            w.writerow(row)
            f.flush()
            done[uid] = row
            n += bool(hits)
            if i % 100 == 0:
                print(f"{i}/{len(picks)} read, {n} flagged, {time.time() - t:.0f}s", flush=True)
    with open(out, "w", newline="") as f:     # rewrite sorted
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(done[u] for u in sorted(done))
    print(f"{n}/{len(picks)} new images flagged in {time.time() - t:.0f}s -> {out}")


if __name__ == "__main__":
    main()
