# EPIC-KITCHENS-100 action understanding

R&D Experience project for the 2026-2027 HCVISION course. The project covers
two video-understanding tasks on EPIC-KITCHENS-100:

- Action Recognition (AR): predict the verb and noun of a trimmed action.
- Short-Term Action Anticipation (STA): predict the next action using video up
  to one second before the action starts.

## Project structure

```text
.
|-- ar_baseline_videomae/   # Action-recognition model, scripts, and run reports
|-- data/
|   |-- raw/               # Original EPIC-KITCHENS data; never edit in place
|   `-- processed/         # Reproducible derived data and metadata
|-- docs/
|   `-- reference/         # Course brief, dataset guide, and lecture slides
|-- monitoring/            # Local and hosted training dashboard
|-- notebooks/             # Exploration, prototyping, and visualisation
|-- results/
|   |-- figures/           # Generated plots and figures
|   `-- tables/            # Generated result tables
|-- scripts/               # Standalone entry points and pipelines
|-- slurm/                 # VSC job launchers
|-- src/                   # Reusable, testable Python code
|-- supabase/              # Hosted dashboard API and database migrations
|-- tests/                 # Python and hosted dashboard checks
|-- .gitignore
|-- README.md
`-- requirements.txt
```

Keep raw data immutable. Put reusable logic in `src/`, then import it from
notebooks or scripts. Generated outputs belong in `results/` and should be
recreatable from committed code and configuration.

Presentation decks, assets, archives, and speaker notes stay local in
`presentation/` and are excluded from Git.

## Final report

The [STA2 results for the paper](docs/sta2_results_for_paper.md) record the
validation comparisons, selected scoring recipe, hidden-test inference,
submission provenance, and benchmark results still awaiting evaluation.
The AR experiments also provide [report tables](ar_baseline_videomae/results/report_figs/tables.md)
and a [figure/table generation script](ar_baseline_videomae/scripts/make_report.py).

## Environment setup

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`.

## Download the videos

Authenticate with your KU Leuven R-number and download the downscaled videos:

```bash
python scripts/download_kitchen_mango.py
```

The downloader stores the videos under
`data/raw/EPIC-KITCHENS/videos_640x360/`. Existing files are skipped. Store the
provided annotation CSV files under `data/raw/EPIC-KITCHENS/annotations/`.

To fetch a repaired ManGO collection into a separate VSC scratch directory:

```bash
python scripts/download_kitchen_mango.py \
  --output-dir "$VSC_SCRATCH/epic_sta/raw_fixed"
```

Use `--overwrite` to refresh existing files in the chosen destination. Downloads
are staged, checked against the remote object size, and renamed into place only
after a complete transfer. The size check does not validate video decoding or
prove that the ManGO source has been repaired. Interrupted downloads can be retried.
Point extraction's `--raw-dir` at the new directory. Keep the annotations, split
and feature output root unchanged when retrying existing failed shards with
`--resume`. This reuse assumes the repaired dataset retains the same video IDs,
timing and preprocessing; a changed video definition needs separate feature outputs.

## Live VSC training dashboard

The local Training Observatory combines your Slurm queue, epoch curves, GPU
samples, configuration, and log tails in one SQLite-backed browser view.
It uses SSH and the Python standard library; no webserver runs on VSC.
Follow the detailed [VSC dashboard stappenplan](docs/vsc_dashboard_stappenplan.md)
for the demo, SSH/MFA setup, monitored submission, and daily use.

```bash
python scripts/monitor_demo.py
python scripts/dashboard.py --snapshot results/monitoring/demo.json --db results/monitoring/demo.sqlite3
```

Open `http://127.0.0.1:8790`. This example uses synthetic data only.

The dashboard also discovers STA2 JSON histories, shows execution attempts, and
compares up to six experiments. W&B is optional: append
`--wandb-project YOUR_TEAM/YOUR_PROJECT` to a live command, or use
`--wandb-only --wandb-project YOUR_TEAM/YOUR_PROJECT` without SSH. Install
`requirements-monitoring.txt` and configure `WANDB_API_KEY` privately first.
See the [combined dashboard setup](docs/vsc_dashboard_stappenplan.md#11-combined-dashboard-and-optional-wb)
for publication, replay, database migration and current validation limits.

For the phone-accessible version that works with the PC off and without an
interactive VSC session, follow the [hosted dashboard setup](docs/hosted_dashboard_setup.md).
The website and Supabase API are deployed; six historical runs have been imported.
Update the VSC checkout using Git, then configure the private upload-key file
for automatic uploads from future training starts or resumes. W&B is optional.

When the repository is open through VS Code Remote SSH, run the dashboard in
the remote VSC terminal and forward port `8790` in VS Code:

```bash
python scripts/dashboard.py --local-root "$PWD" \
  --db results/monitoring/vsc.sqlite3 --interval 120
```

## Working conventions

- Name notebooks in execution order, for example
  `01-initial-data-exploration.ipynb`.
- Refactor stable notebook logic into functions in `src/`.
- Add a script in `scripts/` for each reproducible training or evaluation
  pipeline.
- Commit after each logical change with a descriptive message.
- Never commit raw videos, processed datasets, model checkpoints, credentials,
  or generated results.

## STA Model 0 frequency baseline

The first STA baseline predicts the training-set verb and noun frequencies for
every validation event. It does not read video. Its purpose is to verify the
participant split, score-vector format, valid verb-noun action mapping, and
class-mean Top-5 recall before training a video model.

Create the participant split if it is not already present:

```bash
python -m src.data_processing
```

Run the hand-checkable metric tests and evaluate Model 0:

```bash
python -m unittest discover -s tests -v
python scripts/evaluate_sta_model_0.py
```

The generated metric file is written to
`results/tables/sta_model_0_frequency.json`. Generated results are ignored by
Git and should be reproducible from the committed code.

