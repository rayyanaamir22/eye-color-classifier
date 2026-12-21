"""Paths and config shared by the data-engineering steps."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
CROPS_DIR = INTERIM / "crops"
CROPS_CSV = INTERIM / "crops.csv"
GROUPS_CSV = INTERIM / "groups.csv"
CONFLICTS_CSV = INTERIM / "conflicts.csv"
LABELS_DIR = DATA / "labels"
OVERRIDES_CSV = LABELS_DIR / "overrides.csv"
QUEUE_CSV = LABELS_DIR / "queue.csv"
PROCESSED = DATA / "processed"
MANIFEST_CSV = PROCESSED / "manifest.csv"
REPORTS = DATA / "reports"
SOURCES_YAML = Path(__file__).resolve().parent / "sources.yaml"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_sources(enabled_only: bool = True) -> list[dict]:
    with open(SOURCES_YAML) as f:
        sources = yaml.safe_load(f).get("sources") or []
    names = [s["name"] for s in sources]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"duplicate source names in sources.yaml: {sorted(dupes)}")
    return [s for s in sources if s.get("enabled", True)] if enabled_only else sources


def source_dir(src: dict) -> Path:
    if src["kind"] == "local":
        p = Path(src["path"])
        return p if p.is_absolute() else ROOT / p
    return RAW / src["name"]


def iter_labelled_images(root: Path):
    """Yield (image_path, raw_label) for a <root>/[split/]<label>/<image> tree.

    The label is the image's parent folder name. Roboflow "folder" exports put
    a train/valid/test level above it; those splits are ignored because we
    re-split by duplicate group.
    """
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in IMAGE_EXTS and p.is_file():
            yield p, p.parent.name


_RF_URL = re.compile(r"roboflow\.com/([^/?#]+)/([^/?#]+)(?:/(?:dataset|model)/(\d+))?")


def parse_roboflow_url(url: str) -> tuple[str, str, int | None]:
    """universe.roboflow.com/<workspace>/<project>[/dataset/<v>] -> (workspace, project, version)."""
    m = _RF_URL.search(url)
    if not m:
        raise ValueError(f"not a Roboflow Universe URL: {url}")
    ws, proj, ver = m.groups()
    return ws, proj, int(ver) if ver else None
