# P1 datasets

How the data for P1 (the leakage-free benchmark extending SPE-234818-MS) is
assembled. The source registry is [`data/sources.yaml`](../data/sources.yaml);
current counts are in [`data/reports/p1_v0_summary.md`](../data/reports/p1_v0_summary.md).

Images are **not** in git. Everything under `data/raw`, `data/interim` and
`data/processed` is rebuilt by the scripts below. Git holds the registry, the
split lists (image ids + labels, no pixels) and the reports.

## Rebuild from scratch

```bash
pip install -r scripts/data/requirements.txt
export ROBOFLOW_API_KEY=...            # not needed in the cloud environment (proxy injects it)
python scripts/data/fetch_roboflow.py   # data/raw/<source>/
python scripts/data/build_pool.py       # data/interim/pool + manifest.csv
python scripts/data/dedup.py            # data/interim/clusters.csv
python scripts/data/audit_watermarks.py # data/interim/watermarks.csv (optional, slow)
python scripts/data/make_splits.py      # data/splits/p1_v0/
python scripts/data/report.py           # data/reports/p1_v0_summary.md
python scripts/data/export_yolo.py      # data/processed/p1_v0/ (YOLO layout, symlinks)
```

`make_splits.py` uses a fixed seed, so the same inputs give the same splits.

## Sources and decisions

Every source was inspected (contact sheets of random images with boxes drawn)
before it was mapped. Decisions are recorded in each registry entry's
`content` field.

| Source | Role | What it is | Mapping |
|---|---|---|---|
| gas-leak/pipeline-leak-prediction v11 | leak pool | The exact version used in SPE-234818-MS | gas→vapour_plume, water→liquid_leak, crack→pipe_damage, leak→leak_unspecified, "no leak"→dropped |
| gas-leak/pipeline-leak-prediction v12 ("Phase 2") | leak pool | Later version; gas/water/crack collapsed into "leak" | leak→leak_unspecified (refined via duplicates, below) |
| pipe-leak/pipe-leak-yshqq v6 | leak pool | Water jets and sprays from pipes | leak→liquid_leak |
| b-pavve/pipe-leak v1 | leak pool | Origin of v11's crack/gas/water classes (identical to zbxxx/pipe-leak) | as v11 |
| chandu-kamtam/leak-detection v1 | leak pool | Web pipeline photos; origin of "leak/no leak" (same as madupu-srilekha) | leak→leak_unspecified |
| test-f49sx/leaks-d4eln v4 | leak pool | CCTV frames of liquid spilling from drums onto concrete | leak→liquid_leak |
| demo-7vcic/gas-leak-x7van, fooyin-university/gas-leak | leak pool | Small visible-plume sets | gas/plume→vapour_plume |
| mariem-vgz4r/object-detection-pipeline v1 | negative | Intact pipelines ("pipeline" boxes, no leak boxes) | boxes dropped |
| D-Fire (Roboflow mirror ukw-zvbya/dfire-2-full v2) | negative | Smoke-only and empty images; fire images excluded | boxes dropped |
| leak-adhw8/leak-pzu8f v1 | quarantine | Letterboxed video frames of water drips; each stream tiled into many small boxes | held out until relabelled |
| nattahnuch/leaking v4 | excluded | Water seepage on concrete bridges/tunnels, not pipelines | not used |
| Gas-DB (RT-CAN) | negative, **not yet downloaded** | RGB frames of real invisible-gas leaks | see "Still to obtain" |

Checked and skipped: `dooropen/leak-6xwrk` (does not exist), `holonas/pipeline-leak-prediction-zpzet`
and `827/leakage-vwf8n` (no images), `pipe-leaking-detection-bknml/pipe-leaking` (no exportable
version), `zbxxx/pipe-leak` and `madupu-srilekha-vxlzg/pipeline_leakage_detection` (duplicates of
pulled sources), `uweeaai/d-fire-ehbj2` (no exportable version).

## Classes (P1 v0)

v0 is a coarse, automatic mapping so the benchmark can be built now:

- `vapour_plume`: visible white plume (steam, condensation, flashing release). **Not** natural gas,
  which is invisible in RGB.
- `liquid_leak`: water or other liquid as a jet, spray, drip or pool.
- `pipe_damage`: crack, hole or rupture without a visible release.
- `leak_unspecified`: source said only "leak". Use `export_yolo.py --drop-unspecified` to train
  without it.

Planned v1 (manual relabelling): split `liquid_leak` into `liquid_jet` and `liquid_pool_stain`,
and resolve every `leak_unspecified` box.

## Deduplication

Copies of the same photo appear within and across sources (Roboflow augmentation
makes 3 copies of every training image; datasets were forked from each other).
Filenames cannot be used to group them: Roboflow keeps upload names, and names
like `10.jpg` were reused by different uploads.

`dedup.py` matches images in two stages, calibrated on known copies (same
upload, one original) versus random pairs from v11 and v12:

| Measure | Copies | Different images |
|---|---|---|
| pHash distance (64-bit) | 0–18 | 22–42 |
| ORB inlier matches (RANSAC homography) | 372–816 | 0–10 |

1. Candidates: each image's 10 nearest images by pHash (over all 8
   rotations/mirrors), within 20 bits, plus everything within 4 bits; plus
   pairs sharing a filename stem inside one source.
2. Verification within one source: accept if pHash ≤ 4, or ≥ 40 ORB
   inliers, or (too little texture for keypoints and pHash ≤ 10).
3. Verification across sources: accept if ≥ 50 ORB inliers, or pHash ≤ 4
   with ≥ 20 inliers. The hash-only and low-texture shortcuts merged dark
   D-Fire night scenes with unrelated photos when applied across sources.
4. Union-find turns accepted pairs into clusters. Quarantined and excluded
   sources are not clustered, so they cannot bridge clusters.

Checks: 32 random accepted pairs from the weakest evidence bands (ORB 40–99,
hash-only, low-texture) were all true copies or frames of one video. All
cross-source false merges found by inspection came from the shortcuts in
step 3, now removed. The thresholds stay low on purpose: a false merge only
costs diversity, a missed merge leaks a copy into the test set.

## Splits

- **One image per cluster, in every split.** Augmented copies never reach
  val/test, and train has no duplicates. Train-time augmentation belongs in the
  trainer.
- **Label refinement:** if a cluster's other members agree on one specific
  class (e.g. the v11 copy says `vapour_plume`), the representative's
  `leak_unspecified` boxes take that class.
- **Watermark audit:** OCR (tesseract) for stock keywords on every image of
  web-scraped sources and one image per cluster elsewhere. It caught all
  known Shutterstock clusters, but a visual check of 30 unflagged web
  images still found 2 stock marks (Getty, Dreamstime) plus captioned
  infographics, so treat the flag as a lower bound.
- **Train-only images:** background images (no boxes, from a leak source)
  and stock-watermarked clusters (the model could learn the watermark as a
  shortcut). Nearly all background images are yshqq drone shots of intact
  HDPE pipe, but about 1 in 24 in a random sample showed an unlabelled
  spray, so they are not trusted as test negatives until relabelled.
- **Pooled split:** 70/15/15 of clusters, stratified by primary class or
  negative source, seed `20261203`.
- **Leave-one-family-out folds** (`data/splits/p1_v0/lofo/`): test on one
  source family, train on the others; clusters shared across families are
  dropped from that fold. A family is a lineage (`family` in the registry):
  v11, v12, b-pavve and chandu are one family (`web_pipeline`) because v11
  and v12 were built from the other two. Families with at least 30 leak
  clusters get a fold. This measures generalisation to unseen sources,
  which a random split cannot.

## Licences

Every Roboflow source states CC BY 4.0 (read from the Roboflow API on
2026-12-03); D-Fire is CC0 except images prefixed `PublicDataset`, which keep
their original terms. Attribution for each source is in `data/sources.yaml`.

**Overlays:** many web images carry baked-in grey rectangles, arrows or
captions, often placed over the leak (they are in the uploads, not Roboflow
augmentation). Like watermarks they are a shortcut a detector can learn;
v1 relabelling should flag them. Augmented copies: for some clusters only
Roboflow's augmented copies exist (v11 exports only augmented training
images), so a few val/test images are greyscale or colour-shifted copies;
`labels.csv` marks them in `augmented`.

**Caveat:** several leak sources were scraped from the web and include stock
photos (Shutterstock watermarks are visible in SPE-234818-MS figures). A
CC BY label on Roboflow cannot relicense those. Do not redistribute
watermarked images; publish ids and the rebuild scripts instead.

## Still to obtain

| Data | Why | How |
|---|---|---|
| Gas-DB RGB frames | Shows RGB detectors miss invisible gas (P1 control) | Google Drive serves files from per-download hosts this environment cannot allow. Download the folder from the [RT-CAN README](https://github.com/logic112358/RT-CAN) and upload it, or allow `*.googleusercontent.com` in the environment settings. Data licence unstated: ask the authors before redistribution. |
| Steam / fog / exhaust negatives | Look-alikes for `vapour_plume` | No open set found; capture in the lab |
| Lab test set (300–500 images) | Licence-clean, never-seen headline test | Capture on a simple rig: water jets, drips, pools, steam leaks |
