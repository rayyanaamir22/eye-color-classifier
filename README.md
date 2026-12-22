# eye-color-classifier

Lightweight eye-colour classification that runs on a webcam, plus the tooling to build a clean dataset for it.

It predicts two things for each eye:

- **coarse**: `dark` / `intermediate` / `light` (reliable)
- **fine**: `amber` / `blue` / `brown` / `gray` / `green` / `hazel` (best effort; even people disagree on hazel vs green)

> This is a fun classifier, **not** a security feature. Eye colour is visible in any photo, has only a handful of values, and a printed picture fools it. The browser "gate" demo is a toy.

See [plan.md](plan.md) for the full design and the reasoning behind it.

## Status

| Phase | What | State |
|---|---|---|
| 0 | Clean-up, new project layout | done |
| 1 | Data engineering (`data_engineering/`) + shared preprocessing (`eyecolor/preprocess.py`) | done, waiting for datasets |
| 2 | Training and evaluation (tiny / fast / accurate tiers) | jobs ready, not yet trained |
| 3 | ONNX export + lightweight inference CLI | not started |
| 4 | Browser demo (MediaPipe + onnxruntime-web) | not started |

## Setup

MediaPipe and PyTorch don't support the newest Python releases yet, so use **Python 3.10–3.12**.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # add ,train for Phase 2: pip install -e ".[dev,train]"
cp .env.example .env              # then paste your Roboflow API key into .env
pytest
```

The first run downloads MediaPipe's Face Landmarker model (~4 MB) to `~/.cache/eyecolor/`.

## See what the model will see

```bash
eyecolor preview                  # webcam: iris rings + the exact crops the model gets
eyecolor crop path/to/photo.jpg   # save the crops for one image to data/debug/
```

Each crop is the iris ring only. The pupil, eyelids and glare are greyed out, and the colours are white-balanced using the white of the eye, so warm or cool room lighting matters less.

## Building the dataset

All data lives in `data/` (git-ignored). The steps, in order:

```bash
# 1. Register datasets (repeat per URL), then set each one's licence and label_map in data_engineering/sources.yaml
python -m data_engineering.ingest --add https://universe.roboflow.com/<workspace>/<project>/dataset/<version>

# 2. Download, and print how each dataset's class names map to ours
python -m data_engineering.ingest

# 3. Find, crop and normalise every iris
python -m data_engineering.crop

# 4. Group near-duplicates (augmented copies, re-uploads) so they can't leak across splits
python -m data_engineering.dedupe

# 5. Build the manifest: train/val/test 80/10/10 by duplicate group, plus held-out sources
python -m data_engineering.build_manifest

# 6. Check the result: counts, licences, quality flags, and sample grids per label
python -m data_engineering.report --grids --queue-conflicts
```

### Labelling

```bash
python -m data_engineering.label_tool                                  # unreviewed crops
python -m data_engineering.label_tool --queue data/labels/queue.csv    # conflicts / model disagreements first
```

Keys: `1`–`6` fine colour, `d`/`i`/`l` coarse only (when you're unsure of the fine colour), `Enter` accept the shown label, `x` reject, `s` skip, `b` back, `q` quit. Decisions are saved as you go to `data/labels/overrides.csv`. Rerun `build_manifest` afterwards.

Judge the iris ring, not the pupil or the lashes. If you hesitate between two fine colours, use the coarse key.

### Your own test set

Real webcam frames are the target, so keep a small set the model never trains on:

1. Save frames as `data/webcam_test/<label>/<anything>.jpg` (only of people who agreed).
2. Set `enabled: true` on the `webcam_test` source in `sources.yaml`.
3. Rerun `crop` → `dedupe` → `build_manifest`. These crops get their own `webcam_test` split.

## Training

Install the training extras once: `pip install -e ".[dev,train]"`. Every job picks the best device
automatically (CUDA, then Apple MPS, then CPU) and writes to `runs/<name>/` (git-ignored).

| Job | Command | Model | Time on an M2 (measured speed, 30–40 epochs) |
|---|---|---|---|
| Baseline | `eyecolor train configs/tiny.yaml` | 60k-param CNN, 64 px | ~5 min |
| Default | `eyecolor train configs/fast.yaml` | MobileNetV3-Small, 112 px | ~10 min |
| Label clean-up | `eyecolor cleanup configs/fast.yaml --folds 5` | 5 × `fast` | ~45 min |
| Accurate | `eyecolor train configs/accurate.yaml` | EfficientNet-B0, 224 px | ~1.5 h |

Times are upper bounds: training stops early once validation stops improving.

**Recommended order**

```bash
source .venv/bin/activate
mkdir -p runs
caffeinate -i eyecolor train configs/tiny.yaml   | tee runs/tiny.log     # keeps the Mac awake while it runs
caffeinate -i eyecolor train configs/fast.yaml   | tee runs/fast.log
eyecolor evaluate runs/tiny && eyecolor evaluate runs/fast              # compare: fast should clearly beat tiny

# Find likely label errors, review them, rebuild the manifest, retrain
caffeinate -i eyecolor cleanup configs/fast.yaml --folds 5 | tee runs/cleanup.log
python -m data_engineering.report --queue-predictions runs/cleanup-fast/predictions.csv --min-conf 0.8
python -m data_engineering.label_tool --queue data/labels/queue.csv
python -m data_engineering.build_manifest
caffeinate -i eyecolor train configs/fast.yaml --out runs/fast-clean | tee runs/fast-clean.log

# The slow one, on the cleaned labels
caffeinate -i eyecolor train configs/accurate.yaml | tee runs/accurate.log
eyecolor evaluate runs/accurate
```

**If something stops it** (Ctrl-C, sleep, crash): rerun the same command with `--resume`; at most one
epoch is lost. `cleanup` resumes by itself, skipping finished folds.

**What a run leaves behind:** `best.pt` (best epoch by validation score), `last.pt` (for resuming),
`history.csv` (one row per epoch), `metrics.json`. `eyecolor evaluate` adds `eval.md`, a readable report
(accuracy, macro-F1, confusion matrices, calibration, accuracy per source and for sharp vs blurry
crops, CPU latency), and `predictions_<split>.csv`.

**Reading the log line:** `val coarse F1` is the main score (dark / intermediate / light, averaged
over classes so that a rare class counts as much as a common one); `fine F1` is the same for the six
colours. `*best*` marks the epoch saved to `best.pt`.

**Out of memory on `accurate`:** lower `data.batch_size` in `configs/accurate.yaml` (32 → 16).

### Training on Colab instead

Same jobs, on a free T4 GPU, with every epoch checkpointed to Google Drive:

1. `python colab/make_bundle.py` → `dist/bundle.tar.gz` (code, configs, manifest and the crops it uses; ~190 MB).
2. Open `colab/eyecolor_train.ipynb` in Colab, choose a **T4** runtime, upload the bundle to `/content/`.
3. Run cells 1–3, then the job cells in order. Stop any job cell whenever you like: the last finished epoch
   is on Drive (`MyDrive/eye-color-classifier/runs/`), and rerunning the cell resumes it.
4. Run the last cell to download `eyecolor-results.zip`, then `python colab/import_results.py ~/Downloads/eyecolor-results.zip`.

After relabelling, rebuild and re-upload the bundle so Colab trains on the new labels (the notebook warns if a
run is resumed on a different bundle than it started with).

## Layout

```
eyecolor/            shared Python package: labels, preprocessing, data/augmentation, model, train, evaluate, CLI
configs/             training configs: tiny, fast, accurate
colab/               Colab notebook, bundle builder, results importer
data_engineering/    dataset pipeline: sources.yaml, ingest, crop, dedupe, build_manifest, label_tool, report
tests/               pytest suite (runs on synthetic images, no data or network needed)
plan.md              design and roadmap
```

## Data credits

The training data comes from these Roboflow Universe datasets, all licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- [Eye Color](https://universe.roboflow.com/fashion-by4cb/eye-color-bc6ji) by fashion-by4cb
- [Eye Color](https://universe.roboflow.com/guide-mnmib/eye-color-zugdl) by guide-mnmib
- [Eye Color Analysis Test](https://universe.roboflow.com/ash-l9xgp/eye-color-analysis-test) by ash-l9xgp

Changes made: images were cropped to the iris, white-balanced and masked; near-duplicates were
grouped; unusable crops were removed; some labels were corrected; class names were mapped to a
common label set (see `data_engineering/sources.yaml`). The images themselves are not
redistributed in this repository.
