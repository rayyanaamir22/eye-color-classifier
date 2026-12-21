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
    # "folder" is Roboflow's classification export: <split>/<class>/<image>.
    project.version(int(version)).download("folder", location=str(dest), overwrite=True)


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
