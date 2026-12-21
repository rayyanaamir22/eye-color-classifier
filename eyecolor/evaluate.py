"""Metrics, prediction and the evaluation report.

    eyecolor evaluate runs/fast            # best.pt on every evaluation split

Writes runs/<name>/eval.json, eval.md and predictions_<split>.csv. Reported per split:
  * coarse and fine accuracy and macro-F1, confusion matrices
  * calibration (ECE): do 80%-confidence predictions come true ~80% of the time?
  * coarse accuracy per source, and for sharp vs blurry crops (checks the
    "pixelated = light eyes" shortcut is gone)
  * CPU latency for one crop
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import IGNORE, EyeDataset, load_manifest, targets
from .labels import COARSE_CLASSES, FINE_CLASSES

EVAL_SPLITS = ("val", "test", "ood_test", "webcam_test")


# ----------------------------------------------------------------------------
# Metrics (numpy only)
# ----------------------------------------------------------------------------

def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    keep = y != IGNORE
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y[keep], p[keep]), 1)
    return cm


def macro_f1(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    present = cm.sum(1) > 0  # only classes that occur in the labels
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1[present].mean()) if present.any() else float("nan")


def accuracy(cm: np.ndarray) -> float:
    return float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan")


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    keep = y != IGNORE
    probs, y = probs[keep], y[keep]
    if len(y) == 0:
        return float("nan")
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (conf > lo) & (conf <= hi)
        if b.any():
            total += b.mean() * abs((pred[b] == y[b]).mean() - conf[b].mean())
    return float(total)


def head_metrics(probs: np.ndarray, y: np.ndarray, classes) -> dict:
    cm = confusion(y, probs.argmax(1), len(classes))
    return {"n": int(cm.sum()), "accuracy": accuracy(cm), "macro_f1": macro_f1(cm),
            "ece": ece(probs, y), "confusion": cm.tolist()}


def selection_score(metrics: dict) -> float:
    """What 'best epoch' means: coarse macro-F1, plus half the fine macro-F1."""
    fine = metrics["fine"]["macro_f1"]
    return metrics["coarse"]["macro_f1"] + 0.5 * (0.0 if np.isnan(fine) else fine)


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------

@torch.no_grad()
def predict(model, df: pd.DataFrame, data_root, size: int, device, batch_size: int = 128,
            num_workers: int = 0) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(EyeDataset(df, data_root, size, train=False), batch_size=batch_size,
                        num_workers=num_workers)
    pc, pf = [], []
    for x, *_ in loader:
        c, f = model(x.to(device))
        pc.append(c.softmax(1).cpu())
        pf.append(f.softmax(1).cpu())
    return torch.cat(pc).numpy(), torch.cat(pf).numpy()


def evaluate_df(model, df, data_root, size, device, **kw) -> tuple[dict, np.ndarray, np.ndarray]:
    pc, pf = predict(model, df, data_root, size, device, **kw)
    yc, yf = targets(df)
    return {"coarse": head_metrics(pc, yc, COARSE_CLASSES),
            "fine": head_metrics(pf, yf, FINE_CLASSES)}, pc, pf


def sharpness(path: Path) -> float:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return float(cv2.Laplacian(g, cv2.CV_64F).var()) if g is not None else float("nan")


@torch.no_grad()
def cpu_latency_ms(model, size: int, runs: int = 50) -> float:
    m = model.to("cpu").eval()
    x = torch.rand(1, 3, size, size)
    for _ in range(5):
        m(x)
    t = time.perf_counter()
    for _ in range(runs):
        m(x)
    return (time.perf_counter() - t) / runs * 1000


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def _cm_md(cm, classes) -> str:
    head = "| label \\ predicted | " + " | ".join(classes) + " |"
    sep = "|---" * (len(classes) + 1) + "|"
    rows = [f"| **{c}** | " + " | ".join(str(v) for v in r) + " |" for c, r in zip(classes, cm)]
    return "\n".join([head, sep, *rows])


def run_evaluate(run_dir: str | Path, manifest: str | Path, data_root: str | Path,
                 splits: tuple[str, ...] = EVAL_SPLITS, device: str | None = None) -> dict:
    from .model import build_model
    from .train import pick_device

    run_dir = Path(run_dir)
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    size = cfg["data"]["size"]
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}})
    model.load_state_dict(ckpt["model"])
    dev = pick_device(device)
    model.to(dev)

    all_df = load_manifest(manifest)
    report = {"run": str(run_dir), "epoch": ckpt["epoch"], "splits": {}}
    md = [f"# Evaluation: {run_dir.name}", "", f"Checkpoint: epoch {ckpt['epoch']}", ""]
    for split in splits:
        df = all_df[all_df["split"] == split].reset_index(drop=True)
        if df.empty:
            continue
        metrics, pc, pf = evaluate_df(model, df, data_root, size, dev)
        hit = pc.argmax(1) == targets(df)[0]
        per_source = {s: float(hit[(df["source"] == s).to_numpy()].mean()) for s in df["source"].unique()}
        sharp = np.array([sharpness(Path(data_root) / p) for p in df["crop_path"]])
        sharp_hi = sharp >= np.nanmedian(sharp)
        metrics["coarse_accuracy_by_source"] = per_source
        metrics["coarse_accuracy_sharp_vs_blurry"] = {"sharp": float(hit[sharp_hi].mean()),
                                                      "blurry": float(hit[~sharp_hi].mean())}
        report["splits"][split] = metrics

        pred = df[["crop_id", "source", "coarse", "fine"]].copy()
        pred["pred_coarse"] = [COARSE_CLASSES[i] for i in pc.argmax(1)]
        pred["confidence"] = pc.max(1)
        pred["pred_fine"] = [FINE_CLASSES[i] for i in pf.argmax(1)]
        pred["fine_confidence"] = pf.max(1)
        pred.to_csv(run_dir / f"predictions_{split}.csv", index=False)

        c, f = metrics["coarse"], metrics["fine"]
        md += [f"## {split} ({c['n']} crops)", "",
               "| head | accuracy | macro-F1 | ECE |", "|---|---|---|---|",
               f"| coarse | {c['accuracy']:.3f} | {c['macro_f1']:.3f} | {c['ece']:.3f} |",
               f"| fine ({f['n']} with fine labels) | {f['accuracy']:.3f} | {f['macro_f1']:.3f} | {f['ece']:.3f} |",
               "", "Coarse accuracy by source: " + ", ".join(f"{k} {v:.3f}" for k, v in per_source.items()),
               "", f"Coarse accuracy, sharp vs blurry half: {metrics['coarse_accuracy_sharp_vs_blurry']['sharp']:.3f}"
               f" vs {metrics['coarse_accuracy_sharp_vs_blurry']['blurry']:.3f}",
               "", "Coarse confusion:", "", _cm_md(c["confusion"], COARSE_CLASSES),
               "", "Fine confusion:", "", _cm_md(f["confusion"], FINE_CLASSES), ""]

    report["cpu_latency_ms"] = cpu_latency_ms(model, size)
    md += [f"CPU latency (1 crop, batch 1): {report['cpu_latency_ms']:.2f} ms", ""]
    (run_dir / "eval.json").write_text(json.dumps(report, indent=2))
    (run_dir / "eval.md").write_text("\n".join(md))
    print("\n".join(md))
    return report
