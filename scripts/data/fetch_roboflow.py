"""Download Roboflow Universe sources listed in data/sources.yaml.

Each source lands in data/raw/<id>/ as:
  version.json   the version metadata (splits, preprocessing, augmentation)
  export/        the extracted YOLO export

Authentication: the Roboflow API key is sent as a bearer token. In the cloud
environment the network proxy injects it; locally, set ROBOFLOW_API_KEY.

Usage:
  python scripts/data/fetch_roboflow.py            # all Roboflow sources
  python scripts/data/fetch_roboflow.py --only rf_gasleak_v11 rf_gasleak_v12
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, sources  # noqa: E402

API = "https://api.roboflow.com"
FORMAT = "yolov11"


def session() -> requests.Session:
    s = requests.Session()
    key = os.environ.get("ROBOFLOW_API_KEY")
    if key:
        s.headers["Authorization"] = f"Bearer {key}"
    return s


def resolve_version(s: requests.Session, src: dict) -> int:
    if src.get("version"):
        return int(src["version"])
    r = s.get(f"{API}/{src['workspace']}/{src['project']}", timeout=60)
    r.raise_for_status()
    vers = r.json().get("versions", [])
    if not vers:
        raise RuntimeError(f"{src['id']}: project has no exportable version")
    return max(int(v["id"].split("/")[-1]) for v in vers)


def export_link(s: requests.Session, base: str, tries: int = 60) -> str:
    for _ in range(tries):
        r = s.get(f"{base}/{FORMAT}", timeout=120)
        if r.status_code == 200:
            link = r.json().get("export", {}).get("link")
            if link:
                return link
        elif r.status_code != 202:
            raise RuntimeError(f"export request failed: HTTP {r.status_code} {r.text[:200]}")
        time.sleep(5)
    raise TimeoutError("export not ready after waiting")


def fetch(src: dict, force: bool = False) -> None:
    out = RAW / src["id"]
    done = out / "export" / ".complete"
    if done.exists() and not force:
        print(f"[skip] {src['id']} already downloaded")
        return
    s = session()
    ver = resolve_version(s, src)
    base = f"{API}/{src['workspace']}/{src['project']}/{ver}"
    meta = s.get(base, timeout=60)
    meta.raise_for_status()
    out.mkdir(parents=True, exist_ok=True)
    (out / "version.json").write_text(json.dumps(meta.json(), indent=2))

    link = export_link(s, base)
    zpath = out / "export.zip"
    # The export link is a signed storage URL: fetch it without the API header.
    with requests.get(link, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(zpath, "wb") as f:
            shutil.copyfileobj(r.raw, f, length=1 << 20)
    edir = out / "export"
    if edir.exists():
        shutil.rmtree(edir)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(edir)
    zpath.unlink()
    done.write_text(f"{src['workspace']}/{src['project']}/{ver} {FORMAT}\n")
    n = sum(1 for p in edir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"[ok] {src['id']}: v{ver}, {n} images")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    failed = []
    for src in sources(kind="roboflow", only=a.only):
        try:
            fetch(src, a.force)
        except Exception as e:  # keep going; report at the end
            failed.append(src["id"])
            print(f"[fail] {src['id']}: {e}")
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
