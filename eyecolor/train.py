"""Training and cross-validated label clean-up.

    eyecolor train configs/fast.yaml                 # -> runs/fast/{best.pt,last.pt,history.csv,metrics.json}
    eyecolor train configs/fast.yaml --resume        # continue after an interruption
    eyecolor cleanup configs/fast.yaml --folds 5     # out-of-fold predictions for label review

Safe to leave running: last.pt is written after every epoch, so Ctrl-C or a
crash loses at most one epoch (use --resume). Training stops early once the
validation score hasn't improved for `patience` epochs.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from .data import IGNORE, EyeDataset, balanced_sampler, load_manifest
from .evaluate import evaluate_df, selection_score
from .labels import COARSE_CLASSES, FINE_CLASSES
from .model import build_model, count_parameters

DEFAULT_MANIFEST = "data/processed/manifest.csv"
DEFAULT_DATA_ROOT = "data"


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply ``section.key=value`` strings, e.g. ``data.batch_size=16`` (values parsed as YAML)."""
    for item in overrides or []:
        key, _, value = item.partition("=")
        if not _:
            raise ValueError(f"override must look like section.key=value: {item!r}")
        node = cfg
        *parents, last = key.strip().split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[last] = yaml.safe_load(value)
    return cfg


def save_atomic(obj, path: Path) -> None:
    """Write to a temp file, then rename: an interrupted save never leaves a broken checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _fmt_time(s: float) -> str:
    h, rem = divmod(int(s), 3600)
    return f"{h}h{rem // 60:02d}m" if h else f"{rem // 60}m{rem % 60:02d}s"


def train(cfg: dict, train_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: str | Path,
          data_root: str | Path = DEFAULT_DATA_ROOT, device: str | None = None, resume: bool = False,
          limit_batches: int = 0) -> dict:
    """Train one model; returns the best validation metrics. ``limit_batches`` is for smoke tests."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d, t = cfg["data"], cfg["train"]
    seed_everything(t.get("seed", 0))
    dev = pick_device(device)

    model = build_model(cfg).to(dev)
    workers = d.get("num_workers", 4)
    loader_kw = dict(num_workers=workers, persistent_workers=workers > 0, pin_memory=dev.type == "cuda")
    train_loader = DataLoader(EyeDataset(train_df, data_root, d["size"], train=True),
                              batch_size=d["batch_size"], sampler=balanced_sampler(train_df, t.get("seed", 0)),
                              drop_last=len(train_df) > d["batch_size"], **loader_kw)

    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps_per_epoch = min(len(train_loader), limit_batches) if limit_batches else len(train_loader)
    total, warmup = t["epochs"] * steps_per_epoch, t.get("warmup_epochs", 1) * steps_per_epoch

    def lr_lambda(step):  # linear warm-up, then cosine decay to 1% of the peak
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ce_coarse = nn.CrossEntropyLoss(label_smoothing=t.get("label_smoothing", 0.0), ignore_index=IGNORE)
    ce_fine = nn.CrossEntropyLoss(label_smoothing=t.get("label_smoothing", 0.0), ignore_index=IGNORE)
    w_fine = t.get("fine_loss_weight", 0.5)
    use_amp = dev.type == "cuda" and t.get("amp", True)  # mixed precision: big speed-up on CUDA GPUs
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best, best_metrics, stale, history = 0, -1.0, None, 0, []
    if resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch, best, stale = ck["epoch"] + 1, ck["best"], ck["stale"]
        best_metrics, history = ck.get("best_metrics"), ck.get("history", [])
        if ck.get("finished"):
            print(f"{out}: already finished ({len(history)} epochs, best score {best:.4f}); nothing to do")
            return {"best_score": best, "best_metrics": best_metrics, "epochs_run": len(history)}
        print(f"resumed after epoch {ck['epoch'] + 1} (best score {best:.4f})")

    print(f"{cfg['name']}: {cfg['model']['arch']} ({count_parameters(model) / 1e6:.2f}M params) on {dev}, "
          f"{len(train_df)} train / {len(val_df)} val crops, {steps_per_epoch} steps/epoch, size {d['size']}")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    t_start = time.time()

    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        t0, seen, run_loss = time.time(), 0, 0.0
        for step, (x, yc, yf, _) in enumerate(train_loader):
            if limit_batches and step >= limit_batches:
                break
            x, yc, yf = x.to(dev, non_blocking=True), yc.to(dev), yf.to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lc, lf = model(x)
                loss = ce_coarse(lc.float(), yc)
                if (yf != IGNORE).any():  # a batch with no fine labels would give NaN
                    loss = loss + w_fine * ce_fine(lf.float(), yf)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(x)
            seen += len(x)
        train_time = time.time() - t0

        metrics, _, _ = evaluate_df(model, val_df.head(limit_batches * d["batch_size"]) if limit_batches else val_df,
                                    data_root, d["size"], dev)
        score = selection_score(metrics)
        row = {"epoch": epoch + 1, "loss": run_loss / max(1, seen), "lr": sched.get_last_lr()[0],
               "val_coarse_f1": metrics["coarse"]["macro_f1"], "val_coarse_acc": metrics["coarse"]["accuracy"],
               "val_fine_f1": metrics["fine"]["macro_f1"], "val_fine_acc": metrics["fine"]["accuracy"],
               "score": score, "img_per_s": seen / max(train_time, 1e-9), "epoch_s": time.time() - t0}
        history.append(row)
        improved = score > best
        if improved:
            best, best_metrics, stale = score, metrics, 0
            save_atomic({"model": model.state_dict(), "config": cfg, "epoch": epoch + 1,
                         "coarse_classes": COARSE_CLASSES, "fine_classes": FINE_CLASSES}, out / "best.pt")
        else:
            stale += 1
        finished = epoch + 1 == t["epochs"] or stale >= t.get("patience", 10**9)
        save_atomic({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                     "scaler": scaler.state_dict(), "config": cfg, "epoch": epoch, "best": best, "stale": stale,
                     "best_metrics": best_metrics, "history": history, "finished": finished}, out / "last.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        (out / "status.json").write_text(json.dumps({
            "name": cfg["name"], "epochs_done": epoch + 1, "epochs": t["epochs"], "best_score": best,
            "best_epoch": max(history, key=lambda r: r["score"])["epoch"], "finished": finished,
            "last": {k: row[k] for k in ("val_coarse_f1", "val_fine_f1", "img_per_s", "epoch_s")},
        }, indent=2, default=float))

        done = epoch + 1 - start_epoch
        eta = (time.time() - t_start) / done * (t["epochs"] - epoch - 1)
        print(f"epoch {epoch + 1:>3}/{t['epochs']}  loss {row['loss']:.4f}  "
              f"val coarse F1 {row['val_coarse_f1']:.3f} acc {row['val_coarse_acc']:.3f}  "
              f"fine F1 {row['val_fine_f1']:.3f}  {row['img_per_s']:.0f} img/s  "
              f"{_fmt_time(row['epoch_s'])}/epoch  ETA {_fmt_time(eta)}{'  *best*' if improved else ''}", flush=True)
        if stale >= t.get("patience", 10**9):
            print(f"no improvement for {stale} epochs, stopping early")
            break

    summary = {"best_score": best, "best_metrics": best_metrics, "epochs_run": len(history)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"done: best score {best:.4f} -> {out / 'best.pt'}")
    return summary


def run_train(config: str, manifest: str = DEFAULT_MANIFEST, data_root: str = DEFAULT_DATA_ROOT,
              out: str | None = None, epochs: int | None = None, device: str | None = None,
              resume: bool = False, limit_batches: int = 0, overrides: list[str] | None = None) -> dict:
    cfg = apply_overrides(load_config(config), overrides)
    if epochs:
        cfg["train"]["epochs"] = epochs
    train_df = load_manifest(manifest, ("train",))
    val_df = load_manifest(manifest, ("val",))
    return train(cfg, train_df, val_df, out or f"runs/{cfg['name']}", data_root, device, resume, limit_batches)


def assign_folds(df: pd.DataFrame, k: int, seed: int = 0) -> np.ndarray:
    """Fold index per row; whole duplicate groups stay in one fold."""
    groups = df["group_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    fold_of = {g: i % k for i, g in enumerate(groups)}
    return df["group_id"].map(fold_of).to_numpy()


def run_cleanup(config: str, folds: int = 5, manifest: str = DEFAULT_MANIFEST, data_root: str = DEFAULT_DATA_ROOT,
                out: str | None = None, epochs: int | None = None, device: str | None = None,
                limit_batches: int = 0, overrides: list[str] | None = None) -> Path:
    """Train ``folds`` models, each predicting the train+val crops it never saw.

    Crops whose label disagrees with a confident out-of-fold prediction are the
    likeliest label errors. Folds already finished are skipped, so rerunning
    the same command resumes. Writes <out>/predictions.csv for
    `python -m data_engineering.report --queue-predictions`.
    """
    from .evaluate import predict

    cfg = apply_overrides(load_config(config), overrides)
    if epochs:
        cfg["train"]["epochs"] = epochs
    root = Path(out or f"runs/cleanup-{cfg['name']}")
    pool = load_manifest(manifest, ("train", "val"))
    pool["fold"] = assign_folds(pool, folds, cfg["train"].get("seed", 0))
    dev = pick_device(device)
    parts = []
    for k in range(folds):
        fold_dir = root / f"fold{k}"
        pred_path = fold_dir / "oof_predictions.csv"
        if pred_path.exists():
            print(f"fold {k}: already done")
            parts.append(pd.read_csv(pred_path))
            continue
        held = pool[pool["fold"] == k].reset_index(drop=True)
        print(f"=== fold {k + 1}/{folds}: training on {len(pool) - len(held)}, predicting {len(held)} ===")
        train(cfg, pool[pool["fold"] != k].reset_index(drop=True), held, fold_dir, data_root, device,
              resume=True, limit_batches=limit_batches)
        ck = torch.load(fold_dir / "best.pt", map_location="cpu", weights_only=False)
        model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}})
        model.load_state_dict(ck["model"])
        if limit_batches:
            held = held.head(limit_batches * cfg["data"]["batch_size"])
        pc, pf = predict(model.to(dev), held, data_root, cfg["data"]["size"], dev)
        p = held[["crop_id", "source", "coarse", "fine", "label_status"]].copy()
        p["pred_coarse"] = [COARSE_CLASSES[i] for i in pc.argmax(1)]
        p["confidence"] = pc.max(1)
        p["p_label"] = [pc[i, COARSE_CLASSES.index(c)] for i, c in enumerate(held["coarse"])]
        p["pred_fine"] = [FINE_CLASSES[i] for i in pf.argmax(1)]
        p["fine_confidence"] = pf.max(1)
        p["fold"] = k
        p.to_csv(pred_path, index=False)
        parts.append(p)
    preds = pd.concat(parts, ignore_index=True)
    preds.to_csv(root / "predictions.csv", index=False)
    disagree = (preds["pred_coarse"] != preds["coarse"]) & (preds["confidence"] >= 0.8)
    print(f"{len(preds)} out-of-fold predictions -> {root / 'predictions.csv'}; "
          f"{int(disagree.sum())} confident coarse disagreements (confidence >= 0.8)")
    return root / "predictions.csv"
