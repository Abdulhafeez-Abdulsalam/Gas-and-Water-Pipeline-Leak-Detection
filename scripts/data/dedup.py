"""Find near-duplicate images across all sources and group them into clusters.

Two stages, calibrated on known augmented copies in the Roboflow exports
(see docs/datasets.md, "Deduplication"):

1. Candidates: 64-bit perceptual hash (pHash) of the grayscale image under
   all 8 rotations/mirrors (some sources were augmented with 90-degree turns
   and flips). Pairs within CANDIDATE_MAX bits become candidates.
   Copies measured 0-18 bits apart; unrelated images 22-42. Pairs that share
   a filename stem inside one source (Roboflow keeps the upload name) are
   also candidates, which catches sheared/rotated copies the hash misses.
2. Verification: ORB keypoints matched with a ratio test and a RANSAC
   homography. Copies measured 372-816 inlier matches; unrelated images 0-10.
   Within one source, pairs within AUTO_ACCEPT bits are accepted without ORB
   and low-texture pairs within LOW_TEXTURE_MAX bits are accepted (video
   frames, plain backgrounds). Across sources these shortcuts merged dark
   night scenes from D-Fire with unrelated photos, so cross-source pairs
   need ORB evidence: >= CROSS_AUTO_INLIERS with a near-identical hash, or
   >= CROSS_MIN_INLIERS otherwise. Over-merging only costs diversity; a
   missed merge leaks, so the bars stay low.

Quarantined and excluded sources are left out so they cannot bridge
clusters of sources that are used.

Accepted pairs are merged with union-find. Outputs:
  data/interim/dedup_pairs.csv   every candidate pair with its evidence
  data/interim/clusters.csv      uid -> cluster id and size
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import sys
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import INTERIM, load_registry  # noqa: E402

POOL = INTERIM / "pool" / "images"
CANDIDATE_MAX = 20
AUTO_ACCEPT = 4
MIN_INLIERS = 40
CROSS_MIN_INLIERS = 50
CROSS_AUTO_INLIERS = 20
LOW_TEXTURE_KP = 30
LOW_TEXTURE_MAX = 10
ORB_WIDTH = 320
ORB_FEATURES = 500

_desc: dict = {}


NEIGHBOURS = 10           # max hash candidates proposed per image
MIRRORED = {4, 5, 6, 7}   # variant indices that include a mirror
STEM_GROUP_MAX = 12       # larger same-stem groups are generic names (1.jpg ...)


def _hashes(path: Path) -> list[int]:
    """pHash of the 8 dihedral variants: rotations 0/90/180/270, then mirrored."""
    with Image.open(path) as im:
        g = im.convert("L")
    out = []
    for base in (g, ImageOps.mirror(g)):
        for k in range(4):
            out.append(int(str(imagehash.phash(base.rotate(90 * k, expand=True))), 16))
    return out


def _orb(path: Path, mirror: bool = False):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return np.zeros((0, 2), np.float32), None
    if mirror:
        g = cv2.flip(g, 1)
    g = cv2.resize(g, (ORB_WIDTH, max(1, int(ORB_WIDTH * g.shape[0] / g.shape[1]))))
    kp, d = cv2.ORB_create(ORB_FEATURES).detectAndCompute(g, None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), d


def _features(path: Path):
    return path.stem, _hashes(path), _orb(path)


def _inliers(a, b) -> int:
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(pa) < 8 or len(pb) < 8:
        return 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8:
        return len(good)
    src = pa[[g.queryIdx for g in good]]
    dst = pb[[g.trainIdx for g in good]]
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0


def _verify(job):
    ua, ub, dist, mirrored, same_source = job
    if same_source and dist <= AUTO_ACCEPT:
        return ua, ub, dist, int(mirrored), -1, 1
    a = _desc[ua]
    b = _orb(POOL / _desc[ub][2], mirror=True) if mirrored else _desc[ub][:2]
    n = _inliers(a[:2], b)
    if same_source:
        low_texture = min(len(a[0]), len(b[0])) < LOW_TEXTURE_KP
        ok = n >= MIN_INLIERS or (low_texture and dist <= LOW_TEXTURE_MAX)
    else:
        ok = n >= CROSS_MIN_INLIERS or (dist <= AUTO_ACCEPT and n >= CROSS_AUTO_INLIERS)
    return ua, ub, dist, int(mirrored), n, int(ok)


class DSU:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main() -> None:
    roles = {s["id"]: s["role"] for s in load_registry()["sources"]}
    src: dict[str, str] = {}
    groups: dict[tuple[str, str], set[str]] = {}
    with open(INTERIM / "manifest.csv", newline="") as f:
        for r in csv.DictReader(f):
            if roles[r["source_id"]] in ("quarantine", "excluded"):
                continue
            src.setdefault(r["uid"], r["source_id"])   # byte-identical files: first source wins
            groups.setdefault((r["source_id"], r["orig_stem"]), set()).add(r["uid"])
    files = sorted(p for p in POOL.iterdir() if p.stem in src)
    print(f"{len(files)} images: computing hashes and ORB features")
    with mp.Pool() as pool:
        feats = pool.map(_features, files, chunksize=64)
    uids = [f[0] for f in feats]
    name = {p.stem: p.name for p in files}
    for uid, _, (pts, d) in feats:
        _desc[uid] = (pts, d, name[uid])
    V = np.array([f[1] for f in feats], dtype=np.uint64).T   # (8, N)
    idx = {u: i for i, u in enumerate(uids)}

    def dist(i: int, j: int) -> tuple[int, bool]:
        d = np.bitwise_count(V[0, i] ^ V[:, j])
        k = int(np.argmin(d))
        return int(d[k]), k in MIRRORED

    # Each image proposes its K nearest neighbours within CANDIDATE_MAX, plus every
    # image within AUTO_ACCEPT. Bounding K keeps verification linear in N; union-find
    # still joins larger duplicate groups through chains of neighbours.
    jobs, seen = [], set()
    n = len(uids)
    for i in range(n):
        d = np.bitwise_count(V[0, i] ^ V).min(axis=0)          # (N,)
        d[i] = 255
        near = np.nonzero(d <= AUTO_ACCEPT)[0]
        cand = np.nonzero(d <= CANDIDATE_MAX)[0]
        if len(cand) > NEIGHBOURS:
            cand = cand[np.argsort(d[cand], kind="stable")[:NEIGHBOURS]]
        for j in set(near.tolist()) | set(cand.tolist()):
            a, b = (i, j) if i < j else (j, i)
            if (uids[a], uids[b]) in seen:
                continue
            seen.add((uids[a], uids[b]))
            dij, mir = dist(a, b)
            jobs.append((uids[a], uids[b], dij, mir, src[uids[a]] == src[uids[b]]))
    n_hash = len(jobs)

    # same filename stem inside one source
    for g in groups.values():
        if 1 < len(g) <= STEM_GROUP_MAX:
            g = sorted(g, key=idx.get)
            for a in range(len(g)):
                for b in range(a + 1, len(g)):
                    if (g[a], g[b]) not in seen:
                        seen.add((g[a], g[b]))
                        dij, mir = dist(idx[g[a]], idx[g[b]])
                        jobs.append((g[a], g[b], dij, mir, src[g[a]] == src[g[b]]))
    print(f"{len(jobs)} candidate pairs ({n_hash} by hash, {len(jobs) - n_hash} by stem): verifying with ORB")
    with mp.Pool() as pool:  # forked workers inherit _desc
        results = pool.map(_verify, jobs, chunksize=256)

    dsu = DSU(uids)
    with open(INTERIM / "dedup_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid_a", "uid_b", "phash_dist", "mirrored", "orb_inliers", "accepted"])
        for r in results:
            w.writerow(r)
            if r[-1]:
                dsu.union(r[0], r[1])
    roots = {u: dsu.find(u) for u in uids}
    size: dict[str, int] = {}
    for r in roots.values():
        size[r] = size.get(r, 0) + 1
    with open(INTERIM / "clusters.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "cluster", "cluster_size"])
        for u in uids:
            w.writerow([u, roots[u], size[roots[u]]])
    acc = sum(r[-1] for r in results)
    print(f"accepted {acc}/{len(results)} pairs; {len(size)} clusters from {len(uids)} images")


if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
