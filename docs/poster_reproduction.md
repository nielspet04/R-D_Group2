# Reproducing the Group 2 poster evidence and pipelines

Repository: [nielspet04/R-D_Group2](https://github.com/nielspet04/R-D_Group2).
The poster package is local in `presentation/poster/`, which the repository intentionally ignores. Numerical source artifacts, videos and trained weights are also not distributed through Git. This guide describes actual merged module locations and distinguishes code availability from weight/run availability.

## Installation and data

Use the root README for dataset access through KU Leuven ManGO. Do not fetch public official hidden-test labels. Store the supplied labels at `data/raw/EPIC_100_train.csv`, and supply the course video-info table for timestamp auditing. Raw video locations can be overridden by CLI flags.

For CPU data checks and poster assets:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib opencv-python-headless
python -m src.data_processing --annotations data/raw/EPIC_100_train.csv
python scripts/evaluate_sta_model_0.py
python -m unittest tests.test_evaluation tests.test_sta2.test_sta2_sampling -v
```

The split is by participant using seed 42. The expected development sizes are 59,767 training and 7,450 validation events. The prior script writes fractional metrics to `results/tables/sta_model_0_frequency.json`; multiply by 100 once for percent display. It uses training-only label frequencies and an action vocabulary defined by the supplied labels.

For model execution on the Linux GPU environment, use `environment-sta2.yml` (Conda, Python 3.11, PyTorch 2.5.1/CUDA 11.8) and retain the recorded run environment. For AR also install Hugging Face `transformers`; the actual module lives below `ar_baseline_videomae/src`, not root `src/ar`. A generic CPU setup is sufficient for the focused checks but not a claim that the pretrained backbone has been run.

## Pretrained and trained weights

- AR loads `MCG-NJU/videomae-base-finetuned-kinetics` through Hugging Face Transformers; [official model card](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics), [VideoMAE repository](https://github.com/MCG-NJU/VideoMAE).
- STA2 uses the official **V-JEPA 2.1 ViT-G, 384-pixel** checkpoint with encoder and predictor. Obtain it from the [official model table](https://github.com/facebookresearch/vjepa2#models); check identity against the selected run's recorded hashes. The local architecture is `configs/sta2/data_backbone.yaml`; vendored sources and revisions are recorded in `configs/sta2/source_provenance.json`.
- The JFAA reference design is credited at [CorrineQiu/JFAA](https://github.com/CorrineQiu/JFAA). The vendored source closure is already under `src/sta2/vendor/vjepa21`; `scripts/vendor_sta2.py` refuses to overwrite an existing closure.
- **Team fine-tuned checkpoints are not public artifacts in this checkout.** The original STA2 handoff documents `results/sta2/full-h100-62771307/checkpoints/best.pt`, epoch 5, SHA-256 `9890d287eb4e9a7b6da61c470adcff955859b5e1d372e71821ca026e11a12610`. Recover that exact file and its history/run manifests from the team archive/VSC to reproduce the documented result. This guide does not claim that a weight download exists when it does not.
- The AR competition report does not establish a selected checkpoint or hash. Reproducing its exact submitted-system score needs the selected run's checkpoint and inference provenance from the AR owner. The four local standalone evaluation JSONs reproduce the poster chart without rerunning AR.

## STA2 preprocessing and evaluation

First audit the media's actual timelines. Set task-specific shell variables to existing paths:

```bash
export GROUP2_RAW_DIR=/absolute/path/to/the/supplied/videos
export GROUP2_VIDEO_INFO=/absolute/path/to/EPIC_100_video_info.csv
export GROUP2_BACKBONE=/absolute/path/to/vjepa2_1_vitG_384.pt
export GROUP2_HEAD=/absolute/path/to/the/verified/best.pt

python scripts/build_sta2_metadata.py \
  --annotations data/raw/EPIC_100_train.csv \
  --raw-dir "$GROUP2_RAW_DIR" \
  --video-info "$GROUP2_VIDEO_INFO" \
  --output-dir results/sta2/timelines

python scripts/evaluate_sta2.py \
  --checkpoint "$GROUP2_HEAD" \
  --backbone-checkpoint "$GROUP2_BACKBONE" \
  --backbone-config configs/sta2/data_backbone.yaml \
  --annotations data/raw/EPIC_100_train.csv \
  --train-split data/processed/EPIC_100_train_participant_split.csv \
  --validation-split data/processed/EPIC_100_validation_participant_split.csv \
  --split validation \
  --raw-dir "$GROUP2_RAW_DIR" \
  --metadata results/sta2/timelines/manifest.json \
  --output-dir results/sta2/poster-validation
```

These commands require the verified model weights, complete media and a suitable GPU environment. They were not executed as part of poster generation. The evaluator preserves IDs, uses strictly legal STA observations and training-only fallback priors, and performs artifact verification. It must not be pointed at the hidden-test table for local label-based tuning. Training is implemented in `scripts/train_sta2.py` with `configs/sta2/main.yaml`; all-label retraining capability does not prove a completed run.

## AR evaluation location

The AR package is rooted at `ar_baseline_videomae/src/ar/`. With a verified checkpoint and complete validation media:

```bash
PYTHONPATH=ar_baseline_videomae/src python -m ar.train \
  --val_csv data/processed/EPIC_100_validation_participant_split.csv \
  --video_root "$GROUP2_RAW_DIR" \
  --out_dir results/ar-poster-validation \
  --frames 16 --crop 224 \
  --eval_only --ckpt /absolute/path/to/the/selected/ar/best.pt --export
```

Supply the head/augmentation/loss flags matching that checkpoint's saved config. The displayed four-run table uses saved `metrics_eval.json` files, not a generic default command. Do not use the historical `--skip_missing` wrapper as proof of complete submission coverage. AR decode failures, boundaries and full score-vector export need checkpoint-specific provenance; a Top-5 CSV cannot reconstruct 97/300 full scores.

The course submission tools are `scripts/export_sta2.py`, `scripts/validate_sta_submission.py` and `scripts/validate_codabench_bundle.py`. Existing handoff documentation covers checkpoint/input hashes and exact export checks. Nothing in this poster workflow uploads a bundle.

## Rebuild the poster package

After obtaining the local poster folder and its saved source results:

```bash
.venv/bin/python presentation/poster/build_assets.py
node presentation/poster/export.mjs
```

`build_assets.py` uses Matplotlib for the quantitative SVG, creates editable architecture/timing SVGs, verifies the source data and real examples, and generates an offline `index.html` with embedded assets. Edit `template.html` and `poster.css`, then rebuild; do not edit the generated HTML alone.

`export.mjs` uses Playwright Core and a local Chromium-family browser. In Codex it finds the bundled module path and Microsoft Edge automatically. Elsewhere, set `POSTER_NODE_MODULES` to a directory containing `playwright-core` and `POSTER_BROWSER` to the browser executable. Export size is 1920 × 1080, mapped to a 20 × 11.25 inch landscape PDF. The browser blocks network asset loading. Use Poppler `pdftoppm` to render and inspect the resulting single page.

Evidence, speaking notes, defense notes and the rehearsal timer are documented in the package README. Human rehearsals and the current Group 2 room/time slot must be confirmed by the team. The user's final preference removes the GitHub QR code from the poster.
