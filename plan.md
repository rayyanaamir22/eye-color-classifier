# Eye-Colour Classifier: Rebuild Plan

## Context

The repo held a one-off eye-colour classifier that worked badly. Auditing it found these root causes:

1. **The training data and the inference input didn't match.** `utils/test_classifier.py` resized the *whole webcam frame* to 128×128, but the model was trained on eye crops. This alone explains most of the bad live results.
2. **Colour channels were in the wrong order.** OpenCV gives BGR, but Keras `ImageDataGenerator` trained on RGB.
3. **There was no augmentation, no lighting normalisation, and a single noisy Roboflow source.** The model was `Conv→Conv→Flatten→Dense(128)`, which produced an 88 MB `.h5` (committed to git) that overfits easily.
4. **No proper evaluation was done.** There was no test-set run, no confusion matrix, and near-duplicate or augmented Roboflow images probably leaked across splits.
5. **Security: a Roboflow API key is hard-coded** in `training_scripts/hazel_eyes.ipynb` and sits in git history.

The goal is to rebuild it as follows:
- A clean dataset pipeline that merges several Roboflow datasets into one standard format.
- Training with a few size/accuracy tiers.
- Lightweight inference that runs on a webcam or a small device.
- A static browser demo with a toy "eye-colour gate". It must be clearly labelled as not real security, because eye colour isn't secret, has only a few values, and a photo fools it.

The draft `plan.md` in the repo (a login gate with a backend) is replaced by this plan.

## Key decisions (and why)

| Choice | Decision | Why |
|---|---|---|
| Training framework | **PyTorch + `timm`** (Apple MPS on Mac) | Biggest library of pretrained small models, clean ONNX export, and it avoids the fragile `tensorflow-macos`/`metal` setup. |
| Finding the iris | **MediaPipe Face Landmarker** (iris landmarks 468–477), Python *and* JS | The same model runs in training preprocessing and in the browser, so crops match exactly. It also gives eyelid landmarks for blink/open-eye checks. |
| Colour normalisation | **Sclera-referenced white balance** (gray-world fallback) + an iris ring mask (drops the pupil, eyelids and specular glare) | Lighting colour is the biggest real-world error source. The white of the eye is a built-in reference for "white". |
| Model format | **ONNX** for every target | One file runs with `onnxruntime` in Python (laptop, Raspberry Pi) and `onnxruntime-web` in the browser (WebAssembly, with WebGPU when available). This beats TF.js because we train in PyTorch, and we don't need to compile any WebAssembly ourselves since ORT-web already is WebAssembly. |
| Labels | **Two heads**: coarse `dark / intermediate / light` + fine `amber, blue, brown, gray, green, hazel` | Coarse is reliable. Fine is best effort, since even humans confuse hazel/green and gray/blue. A sample can have a coarse label only when the fine label is unsure. Mapping: brown→dark; amber, hazel, green→intermediate; blue, gray→light. |
| Demo | **Static site (Vite + TypeScript)**, deployable to GitHub Pages, fully on-device | No server and no images leave the browser. |

### Model tiers (same two-head output, same ONNX interface)
- `tiny`: a ~60k-parameter CNN at 64 px. Runs in well under a millisecond and doubles as a sanity baseline. If the bigger models can't beat it, something is wrong. (Originally an MLP on LAB colour histograms; changed so every tier has the same image-in, two-heads-out interface and the browser never computes histograms.)
- `fast` (default): MobileNetV3-Small at 112 px, exported to INT8/FP16 ONNX at about 1–2 MB. This is the webcam / browser / Pi target.
- `accurate`: EfficientNet-B0 or ConvNeXt-Nano at 224 px. Slower, but leaves room for the accuracy gains you asked about.

All tiers also get "free" accuracy at inference time: average both eyes, average probabilities over N frames, and only predict when quality checks pass (eye open, iris ≥ ~20 px, sensible brightness).

## Repo layout (new)

```
data_engineering/          # everything to do with building the dataset
  sources.yaml             # one entry per Roboflow dataset: workspace/project/version, licence, label→canonical map
  ingest.py                # downloads each source (ROBOFLOW_API_KEY from env / .env, never committed)
  crop.py                  # runs eyecolor.preprocess on raw images → iris crops + crop_method/quality metadata
  dedupe.py                # perceptual-hash dedupe within + across sources (Roboflow exports contain augmented copies)
  build_manifest.py        # → data/processed/manifest.csv (path, source, fine, coarse, label_status, group_id, split)
  label_tool.py            # keyboard-driven review/relabel tool (OpenCV window: 1–6 fine, d/i/l coarse-only, x reject)
  report.py                # class counts per source, sample grids, disagreement queue
eyecolor/                  # installable Python package (pyproject.toml)
  labels.py                # canonical classes + coarse mapping (single source of truth)
  preprocess.py            # landmarks → iris crop → mask → white balance → tensor
  data.py, model.py        # Dataset/augmentations; timm backbone + two heads
  train.py, evaluate.py    # config-driven; metrics, confusion matrices, calibration
  export.py                # ONNX export + quantisation + parity check vs PyTorch
  infer.py                 # CLI: `eyecolor webcam|image|bench --model fast.onnx`
configs/ tiny.yaml fast.yaml accurate.yaml
web/                       # Vite + TS demo (MediaPipe Tasks Vision + onnxruntime-web)
  src/preprocess.ts        # mirror of preprocess.py
  src/main.ts, src/gate.ts # live overlay + toy "unlock if your colour matches" mode
tests/                     # unit tests + Python↔JS preprocessing parity fixtures
data/, runs/, *.onnx, .env → .gitignore
```

## Phases

### Phase 0: Clean-up and safety
- **You:** revoke/rotate the leaked Roboflow key in the Roboflow dashboard. Removing it from the notebook isn't enough, because it's still in git history.
- Delete `training_scripts/hazel_eyes.ipynb`, `utils/`, `dataset/data.yaml` (unused YOLO config), `models/eye_color_v0.h5` and `requirements.txt`. Add `pyproject.toml` (torch, timm, mediapipe, opencv-python, onnx, onnxruntime, albumentations, roboflow, imagehash, pandas), a fixed `.gitignore`, `.env.example` and a new README.
- Replace the repo's `plan.md` with this plan.
- Optionally strip the `.h5` and the key from history with `git filter-repo` (ask before doing it, since it rewrites history).

### Phase 1: Data engineering (`data_engineering/`)
1. You give me the Roboflow dataset URLs. For each one I add a `sources.yaml` entry with its licence and a label map to our canonical classes (unknown or odd labels → `unsure`).
2. `ingest.py` downloads each source in `folder` format into `data/raw/<source>/`.
3. `crop.py` runs the shared preprocessing:
   - Full-face images use MediaPipe iris crops.
   - Close-up eye images (where face detection fails) fall back to Hough-circle / centre crop, and the method is recorded.
   - Unusable images are rejected.
4. `dedupe.py` clusters near-duplicates with perceptual hashing, across sources too. The cluster becomes `group_id`, so **splits are done by group**: no augmented copy of a training image ever lands in val/test (the likely v0 "overfitting").
5. `build_manifest.py` writes one manifest. Splits are 80/10/10 by group, plus **one whole source held out** as an out-of-distribution test, plus `data/webcam_test/`: about 50 frames of you and consenting friends, the real target domain.
6. Localisation for dataset images that aren't full faces (half-faces, masks, macro shots): Haar eye boxes, then the most iris-like circle in each box. Landmark results whose iris/eye-width ratio is implausible fall back to this too. Broken crops get rejected in review.
7. Labelling loop:
   - You label a few hundred in `label_tool.py` to set the standard.
   - I take over: I review crop grids myself and use model-assisted pre-labels.
   - `report.py` queues samples where a trained model confidently disagrees with the source label, for review.

### Phase 2: Training and evaluation (`eyecolor/`)
- Augmentations aimed at real webcams: colour temperature / white-balance jitter, brightness, blur, JPEG, small rotation and scale, horizontal flip. No hue shifts big enough to change the eye colour.
- **Random downscale/pixelation for every class.** In the first source, light eyes are mostly tiny upscaled images and brown eyes are sharp photos, so without this the model can learn "pixelated means light eyes". Also report accuracy split by image sharpness to confirm the shortcut is gone.
- Loss: CE(coarse) + CE(fine, masked when unsure), with class-balanced sampling and label smoothing.
- `evaluate.py` reports macro-F1 per head, confusion matrices, per-source accuracy, OOD-source and webcam-set accuracy, calibration (ECE) and latency.
- Order: train `tiny` → `fast` → `accurate`. Compare in one table in the README.

### Phase 3: Export and lightweight inference
- `export.py` writes ONNX (opset 17). Inputs and outputs are `input[1,3,H,W]` → `coarse_probs`, `fine_probs`. It also produces an FP16/INT8 variant and asserts that the PyTorch vs ONNX outputs match within a tolerance.
- `eyecolor/infer.py`: webcam overlay (both eyes, smoothed prediction, quality warnings), single image, and `bench` (FPS per tier).
- Golden fixtures: a few images with expected crop tensors saved as `.npy`, used by the parity tests in Python and JS.

### Phase 4: Web demo (`web/`)
- `getUserMedia` → MediaPipe Face Landmarker (WASM) → `preprocess.ts` → onnxruntime-web. Start on the main thread; move to a Web Worker only if the frame rate suffers.
- The UI shows the live iris rings, coarse and fine bars, and guidance ("move closer", "too dark", "open eyes").
- **Toy gate:** pick a "key colour", and it "unlocks" after about 15 stable frames with ≥ 0.85 confidence and a detected blink. A banner says this is a demo, not authentication. No backend.
- `npm run build` → GitHub Pages workflow. The `fast` ONNX model is copied into `web/public/models/`.

## Verification
- `pytest`: label mapping, preprocessing on fixtures, manifest has no `group_id` in more than one split, ONNX parity.
- `node`/vitest: `preprocess.ts` output matches the Python `.npy` fixtures within 1e-3.
- `eyecolor evaluate --config configs/fast.yaml`: target coarse macro-F1 ≥ 0.90 on the in-distribution test set. Report OOD and webcam numbers honestly, without tuning on them.
- `eyecolor bench --model fast.onnx`: ≥ 30 FPS end to end on a laptop CPU.
- Manual check: `eyecolor webcam` and `npm run dev` in `web/`. Check in person under warm and cool lighting, and confirm the gate unlocks only for the matching colour.

## Inputs needed from you
- Roboflow dataset URLs (and a fresh API key in a local `.env`).
- About 30–60 minutes of initial labelling in `label_tool.py`, plus the small webcam test set.
