"""Build the P1 v0 label table and leakage-free splits.

Inputs: data/interim/manifest.csv, data/interim/clusters.csv, data/sources.yaml,
        data/interim/watermarks.csv (optional; from audit_watermarks.py)

Rules (see docs/datasets.md for the reasoning):
  * Sources with role quarantine/excluded are dropped. Negative sources can
    restrict which images they contribute (keep_if_orig_classes_subset).
  * One representative image per duplicate cluster, in every split. Augmented
    copies made by Roboflow never reach val/test, and train has no duplicates.
    Representative preference: has leak boxes > specific (not leak_unspecified)
    labels > from a source/split without Roboflow augmentation > larger image.
  * Class refinement: if a cluster's other members agree on exactly one
    specific class, the representative's leak_unspecified boxes take it.
  * Image types: leak (has boxes), explicit_negative (from a negative source,
    or labelled only "no leak"), background (no boxes but from a leak source;
    possibly a crop that cut the leak out). Background images go to train only.
  * Clusters with a stock-photo watermark go to train only (shortcut risk).
  * Splits are assigned per cluster, stratified by the representative's
    primary class / negative source, targeting 70/15/15 of images.
  * Leave-one-family-out folds: test = clusters made only of one source family;
    clusters shared with other families are dropped from that fold.

Outputs (committed; no images):
  data/splits/p1_v0/labels.csv        uid, cluster, split, type, boxes, flags
  data/splits/p1_v0/{train,val,test}.txt
  data/splits/p1_v0/lofo/<family>.json
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import INTERIM, RAW, SPLITS, load_registry  # noqa: E402

SEED = 20261203
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
OUT = SPLITS / "p1_v0"
LOFO_MIN = 30   # leak clusters a family needs to get its own fold
SPECIFIC = {"vapour_plume", "liquid_leak", "pipe_damage"}


def augmented(src: dict, orig_split: str) -> bool:
    """True when Roboflow generated this file as an augmented training copy."""
    vj = RAW / src["id"] / "version.json"
    if not vj.exists() or orig_split != "train":
        return False
    aug = json.loads(vj.read_text())["version"].get("augmentation") or {}
    return bool(aug)


def main() -> None:
    reg = {s["id"]: s for s in load_registry()["sources"]}

    def family(source_id: str) -> str:
        return reg[source_id].get("family", source_id)

    order = {sid: i for i, sid in enumerate(reg)}
    clusters = {r["uid"]: r["cluster"] for r in csv.DictReader(open(INTERIM / "clusters.csv"))}
    wm_path = INTERIM / "watermarks.csv"
    watermarked = set()
    if wm_path.exists():
        watermarked = {r["uid"] for r in csv.DictReader(open(wm_path)) if r["watermark"] == "1"}

    occ = []
    for r in csv.DictReader(open(INTERIM / "manifest.csv")):
        src = reg[r["source_id"]]
        if src["role"] in {"quarantine", "excluded"}:
            continue
        keep = src.get("keep_if_orig_classes_subset")
        if keep is not None and not set(json.loads(r["orig_classes"])) <= set(keep):
            continue
        r["boxes"] = json.loads(r["boxes"])
        r["orig_classes"] = json.loads(r["orig_classes"])
        r["augmented"] = augmented(src, r["orig_split"])
        r["cluster"] = clusters[r["uid"]]
        occ.append(r)

    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for r in occ:
        by_cluster[r["cluster"]].append(r)

    def rank(r: dict):
        classes = {b[0] for b in r["boxes"]}
        return (bool(r["boxes"]), bool(classes & SPECIFIC) or not classes,
                not r["augmented"], int(r["width"]) * int(r["height"]), -order[r["source_id"]])

    reps, refined = [], 0
    for cid, members in by_cluster.items():
        rep = dict(max(members, key=rank))
        specific = {b[0] for m in members for b in m["boxes"] if b[0] in SPECIFIC}
        if len(specific) == 1:
            cls = next(iter(specific))
            new = [[cls, *b[1:]] if b[0] == "leak_unspecified" else b for b in rep["boxes"]]
            refined += sum(b[0] == "leak_unspecified" for b in rep["boxes"])
            rep["boxes"] = new
        roles = {reg[m["source_id"]]["role"] for m in members}
        explicit_neg = "negative" in roles or any(
            "no leak" in m["orig_classes"] and not m["boxes"] for m in members)
        if rep["boxes"]:
            rep["type"] = "leak"
        elif explicit_neg:
            rep["type"] = "explicit_negative"
        else:
            rep["type"] = "background"
        rep["n_members"] = len(members)
        rep["families"] = sorted({family(m["source_id"]) for m in members})
        rep["sources"] = sorted({m["source_id"] for m in members})
        rep["watermark"] = any(m["uid"] in watermarked for m in members)
        classes = Counter(b[0] for b in rep["boxes"])
        rep["stratum"] = classes.most_common(1)[0][0] if classes else f"{rep['type']}:{rep['source_id']}"
        reps.append(rep)

    # stratified assignment by cluster
    rng = random.Random(SEED)
    rng.shuffle(reps)
    reps.sort(key=lambda r: r["stratum"])
    counts: dict[str, Counter] = defaultdict(Counter)
    for r in reps:
        if r["type"] == "background" or r["watermark"]:
            r["split"] = "train"
        else:
            c = counts[r["stratum"]]
            tot = sum(c.values()) + 1
            r["split"] = max(RATIOS, key=lambda s: RATIOS[s] * tot - c[s])
        counts[r["stratum"]][r["split"]] += 1

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["uid", "cluster", "split", "type", "stratum", "source_id", "sources", "families",
              "n_members", "watermark", "augmented", "width", "height", "boxes"]
    with open(OUT / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(reps, key=lambda r: r["uid"]):
            w.writerow({**r, "sources": ";".join(r["sources"]), "families": ";".join(r["families"]),
                        "watermark": int(r["watermark"]), "augmented": int(r["augmented"]), "boxes": json.dumps(r["boxes"])})
    for s in RATIOS:
        (OUT / f"{s}.txt").write_text("".join(f"{r['uid']}\n" for r in sorted(reps, key=lambda r: r["uid"]) if r["split"] == s))

    # leave-one-family-out folds (leak families only)
    lofo = OUT / "lofo"
    lofo.mkdir(exist_ok=True)
    fam_counts = Counter(r["families"][0] for r in reps if len(r["families"]) == 1 and r["type"] == "leak")
    for fam, n in sorted(fam_counts.items()):
        if n < LOFO_MIN:
            continue
        test = [r["uid"] for r in reps if r["families"] == [fam] and r["type"] != "background" and not r["watermark"]]
        train = [r["uid"] for r in reps if fam not in r["families"]]
        dropped = sum(1 for r in reps if fam in r["families"] and r["families"] != [fam])
        (lofo / f"{fam}.json").write_text(json.dumps(
            {"held_out_family": fam, "train": sorted(train), "test": sorted(test),
             "dropped_shared_clusters": dropped}, indent=1))
    print(f"{len(occ)} occurrences -> {len(reps)} cluster representatives; {refined} boxes refined")
    print(Counter((r["split"], r["type"]) for r in reps))


if __name__ == "__main__":
    main()
