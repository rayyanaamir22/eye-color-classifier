"""Pack everything Colab needs to train into dist/bundle.tar.gz.

    python colab/make_bundle.py

Contents: the eyecolor package, configs, pyproject.toml, the manifest and
only the crops the manifest uses (no raw downloads), plus bundle_info.json
(git commit, crop counts) so the notebook can show which data it is using.
Rebuild and re-upload after relabelling, so Colab trains on the new labels.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "bundle.tar.gz"
MANIFEST = ROOT / "data" / "processed" / "manifest.csv"


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    if not MANIFEST.exists():
        raise SystemExit("no manifest; run the data_engineering steps first")
    df = pd.read_csv(MANIFEST)
    used = df[df["split"] != "excluded"]
    missing = [p for p in used["crop_path"] if not (ROOT / "data" / p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} crops in the manifest are missing on disk, e.g. {missing[0]}; rerun crop")

    info = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", "eyecolor", "configs")),
        "crops": int(len(used)),
        "splits": used["split"].value_counts().to_dict(),
        "label_status": used["label_status"].value_counts().to_dict(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUT, "w:gz") as tar:
        for path in sorted((ROOT / "eyecolor").glob("*.py")) + sorted((ROOT / "configs").glob("*.yaml")):
            tar.add(path, arcname=str(path.relative_to(ROOT)))
        tar.add(ROOT / "pyproject.toml", arcname="pyproject.toml")
        tar.add(MANIFEST, arcname="data/processed/manifest.csv")
        for p in used["crop_path"]:
            tar.add(ROOT / "data" / p, arcname=f"data/{p}")
        blob = json.dumps(info, indent=2).encode()
        ti = tarfile.TarInfo("bundle_info.json")
        ti.size = len(blob)
        tar.addfile(ti, io.BytesIO(blob))
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1e6:.0f} MB, {info['crops']} crops, "
          f"commit {info['git_commit']}{' (uncommitted code changes!)' if info['git_dirty'] else ''}")
    print("Upload it to /content/ in Colab (or to the Drive folder the notebook uses).")


if __name__ == "__main__":
    main()
