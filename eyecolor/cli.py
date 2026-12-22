"""`eyecolor` command line.

  eyecolor preview                       live webcam view of the iris crops the model will see
  eyecolor crop IMAGE [-o D]             run preprocessing on one image and save the crops
  eyecolor train CONFIG [--resume]       train one model tier (configs/tiny|fast|accurate.yaml)
  eyecolor evaluate RUN_DIR              full report for a trained run (e.g. runs/fast)
  eyecolor cleanup CONFIG [--folds 5]    out-of-fold predictions to find label errors

Export and model inference arrive in Phase 3.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .preprocess import IrisCrop, IrisExtractor, load_rgb


def _draw(frame_bgr: np.ndarray, crops: list[IrisCrop]) -> np.ndarray:
    for c in crops:
        cx, cy = (round(v) for v in c.eye.center)
        colour = (0, 200, 0) if c.usable and not c.flags else (0, 165, 255) if c.usable else (0, 0, 255)
        cv2.circle(frame_bgr, (cx, cy), round(c.eye.radius), colour, 1)
        if c.eye.contour is not None:
            cv2.polylines(frame_bgr, [np.round(c.eye.contour).astype(np.int32)], True, (255, 200, 0), 1)
    return frame_bgr


def _strip(crops: list[IrisCrop], size: int) -> np.ndarray:
    tiles = []
    for c in sorted(crops, key=lambda c: c.eye.side):
        tile = cv2.cvtColor(cv2.resize(c.image, (size, size)), cv2.COLOR_RGB2BGR)
        label = f"{c.eye.side} cov={c.coverage:.2f}"
        cv2.putText(tile, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        if c.flags:
            cv2.putText(tile, ",".join(c.flags)[:30], (4, size - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
        tiles.append(tile)
    while len(tiles) < 2:
        tiles.append(np.zeros((size, size, 3), np.uint8))
    return np.hstack(tiles)


def cmd_preview(args: argparse.Namespace) -> None:
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"could not open camera {args.camera}")
    t0 = time.monotonic()
    with IrisExtractor(video=True) as ex:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV is BGR; the pipeline is RGB
            crops = ex.extract(rgb, int((time.monotonic() - t0) * 1000))
            _draw(frame, crops)
            cv2.imshow("eyecolor preview (q to quit)", frame)
            cv2.imshow("model input", _strip(crops, 224))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


def cmd_crop(args: argparse.Namespace) -> None:
    rgb = load_rgb(args.image)
    if rgb is None:
        raise SystemExit(f"could not read {args.image}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with IrisExtractor() as ex:
        crops = ex.extract(rgb)
    for i, c in enumerate(crops):
        p = out / f"{Path(args.image).stem}_{c.eye.side}_{i}.png"
        cv2.imwrite(str(p), cv2.cvtColor(c.image, cv2.COLOR_RGB2BGR))
        print(f"{p}  method={c.eye.method} r={c.eye.radius:.1f}px wb={c.wb_method} "
              f"gains={tuple(round(g, 2) for g in c.gains)} coverage={c.coverage:.2f} flags={c.flags}")
    if not crops:
        print("no eyes found")


def cmd_train(args: argparse.Namespace) -> None:
    from .train import run_train
    run_train(args.config, args.manifest, args.data_root, args.out, args.epochs, args.device,
              args.resume, args.limit_batches, args.set)


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .evaluate import EVAL_SPLITS, run_evaluate
    run_evaluate(args.run, args.manifest, args.data_root, tuple(args.splits or EVAL_SPLITS), args.device)


def cmd_cleanup(args: argparse.Namespace) -> None:
    from .train import run_cleanup
    run_cleanup(args.config, args.folds, args.manifest, args.data_root, args.out, args.epochs,
                args.device, args.limit_batches, args.set)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--manifest", default="data/processed/manifest.csv")
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", help="cuda | mps | cpu (default: best available)")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="eyecolor")
    sub = p.add_subparsers(dest="cmd", required=True)
    pv = sub.add_parser("preview", help="live webcam view of preprocessed iris crops")
    pv.add_argument("--camera", type=int, default=0)
    pv.set_defaults(fn=cmd_preview)
    pc = sub.add_parser("crop", help="preprocess one image and save its iris crops")
    pc.add_argument("image")
    pc.add_argument("-o", "--out", default="data/debug")
    pc.set_defaults(fn=cmd_crop)
    pt = sub.add_parser("train", help="train one model tier")
    pt.add_argument("config")
    pt.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    pt.add_argument("--out", help="run directory (default runs/<config name>)")
    pt.add_argument("--epochs", type=int, help="override the config's epoch count")
    pt.add_argument("--limit-batches", type=int, default=0, help="smoke test: stop each epoch after N batches")
    pt.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="config overrides, e.g. data.batch_size=16")
    _common(pt)
    pt.set_defaults(fn=cmd_train)
    pe = sub.add_parser("evaluate", help="evaluate a trained run's best.pt")
    pe.add_argument("run")
    pe.add_argument("--splits", nargs="*", help="default: val test ood_test webcam_test (those present)")
    _common(pe)
    pe.set_defaults(fn=cmd_evaluate)
    pk = sub.add_parser("cleanup", help="k-fold out-of-fold predictions for label review")
    pk.add_argument("config")
    pk.add_argument("--folds", type=int, default=5)
    pk.add_argument("--out", help="default runs/cleanup-<config name>")
    pk.add_argument("--epochs", type=int)
    pk.add_argument("--limit-batches", type=int, default=0)
    pk.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="config overrides, e.g. data.num_workers=2")
    _common(pk)
    pk.set_defaults(fn=cmd_cleanup)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
