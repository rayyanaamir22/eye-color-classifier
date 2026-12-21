"""Step 1: download every enabled Roboflow source into data/raw/<name>/.

    python -m data_engineering.ingest --add https://universe.roboflow.com/ws/project/dataset/3
    python -m data_engineering.ingest            # download anything not yet downloaded
    python -m data_engineering.ingest --only rf_eye_color_bc6ji --force

Needs ROBOFLOW_API_KEY in the environment or in a .env file at the repo root.
After each download it prints how the dataset's class names map to our
canonical labels, so you can fix label_map in sources.yaml.
"""

from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter

from dotenv import load_dotenv

from eyecolor.labels import normalize_label

from .common import ROOT, SOURCES_YAML, iter_labelled_images, load_sources, parse_roboflow_url, source_dir


def add_source(url: str) -> None:
    ws, proj, ver = parse_roboflow_url(url)
    name = "rf_" + proj.replace("-", "_")
    if any(s["name"] == name for s in load_sources(enabled_only=False)):
        raise SystemExit(f"{name} is already in sources.yaml")
    # Appended as text so the comments in sources.yaml survive.
    block = (
        f"\n  - name: {name}\n"
        f"    kind: roboflow\n"
        f"    workspace: {ws}\n"
        f"    project: {proj}\n"
        f"    version: {ver if ver is not None else 'latest'}\n"
        f"    url: {url}\n"
        f"    license: unknown\n"
        f"    enabled: true\n"
        f"    holdout: false\n"
        f"    label_map: {{}}\n"
    )
    with open(SOURCES_YAML, "a") as f:
        f.write(block)
    print(f"added {name} to {SOURCES_YAML.relative_to(ROOT)}; set its license and check label_map")


def label_summary(src: dict) -> None:
    counts = Counter(lbl for _, lbl in iter_labelled_images(source_dir(src)))
    mapping = src.get("label_map") or {}
    print(f"  {src['name']}: {sum(counts.values())} images")
    for raw, n in sorted(counts.items()):
        canon = normalize_label(raw, mapping)
        print(f"    {raw!r:>20} x{n:<6} -> {canon or 'UNSURE (add to label_map)'}")


def download(src: dict, api_key: str, force: bool) -> None:
    from roboflow import Roboflow

    dest = source_dir(src)
    if dest.exists() and any(dest.iterdir()) and not force:
        print(f"  {src['name']}: already downloaded")
        return
    if dest.exists():
        shutil.rmtree(dest)
    project = Roboflow(api_key=api_key).workspace(src["workspace"]).project(src["project"])
    version = src.get("version")
    if version in (None, "latest"):
        version = max(int(str(v.version).split("/")[-1]) for v in project.versions())
        print(f"  {src['name']}: using latest version {version}; pin it in sources.yaml for reproducibility")
    if getattr(project, "type", "classification") == "object-detection":
        # Boxes around eyes, each labelled with a colour: download as YOLO and cut the boxes out.
        tmp = dest.parent / f"_{src['name']}_yolo"
        if tmp.exists():
            shutil.rmtree(tmp)
        project.version(int(version)).download("yolov8", location=str(tmp), overwrite=True)
        n = boxes_to_folder(tmp, dest, src.get("box_pad", BOX_PAD))
        shutil.rmtree(tmp)
        print(f"  {src['name']}: detection project, cut out {n} labelled eye boxes")
        if src.get("locate") != "eye_crops":
            print(f"  {src['name']}: if the boxes are single eyes, set `locate: eye_crops` in sources.yaml")
    else:
        # "folder" is Roboflow's classification export: <split>/<class>/<image>.
        project.version(int(version)).download("folder", location=str(dest), overwrite=True)


BOX_PAD = 0.25  # grow each box by this fraction per side, so the crop step sees some sclera


def boxes_to_folder(yolo_dir, dest, pad: float = BOX_PAD) -> int:
    """Turn a YOLO export (<split>/images, <split>/labels, data.yaml) into <dest>/<split>/<class>/<image>."""
    import cv2
    import yaml

    names = yaml.safe_load((yolo_dir / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    n = 0
    for label_file in sorted(yolo_dir.glob("*/labels/*.txt")):
        split = label_file.parent.parent.name
        images = [p for p in label_file.parent.parent.joinpath("images").glob(label_file.stem + ".*")]
        img = cv2.imread(str(images[0])) if images else None
        if img is None:
            continue
        h, w = img.shape[:2]
        for k, line in enumerate(label_file.read_text().split("\n")):
            parts = line.split()
            if len(parts) != 5:  # skip empty lines and polygon labels
                continue
            cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            x0, x1 = int((cx - bw / 2 - bw * pad) * w), int((cx + bw / 2 + bw * pad) * w)
            y0, y1 = int((cy - bh / 2 - bh * pad) * h), int((cy + bh / 2 + bh * pad) * h)
            crop = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
            if crop.size == 0:
                continue
            out = dest / split / str(names[cls]) / f"{label_file.stem}_{k}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), crop)
            n += 1
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--add", metavar="URL", help="append a Roboflow Universe dataset to sources.yaml and exit")
    p.add_argument("--only", nargs="*", help="source names to process")
    p.add_argument("--force", action="store_true", help="re-download even if present")
    p.add_argument("--summary", action="store_true", help="only print label summaries of downloaded sources")
    args = p.parse_args(argv)

    if args.add:
        add_source(args.add)
        return

    load_dotenv(ROOT / ".env")
    sources = [s for s in load_sources() if not args.only or s["name"] in args.only]
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    for src in sources:
        if src["kind"] == "roboflow" and not args.summary:
            if not api_key:
                raise SystemExit("ROBOFLOW_API_KEY is not set (put it in .env; see .env.example)")
            download(src, api_key, args.force)
        if source_dir(src).exists():
            label_summary(src)
        else:
            print(f"  {src['name']}: no data at {source_dir(src)}")


if __name__ == "__main__":
    main()
