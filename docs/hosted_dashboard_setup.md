# Hosted dashboard setup (free prototype)

The website is deployed at <https://training-observatory.pages.dev/> and the three Supabase Edge Functions are deployed. GitHub owner sign-in, VSC API connectivity and imports of six runs (46 epochs at the time of import) have been verified. Automatic uploads require this Git version on VSC and the private credential environment described below. No training job is started by setup.

You need one free Supabase project, one free Cloudflare Pages project and GitHub sign-in. Your PC is only needed for this one-time build/deployment. Afterwards the website runs independently; the uploader runs inside actual VSC training allocations. Free Supabase projects can pause after inactivity; local training files/outbox remain recoverable.

## 1. Create the free database/API project

1. Create a Supabase account at <https://supabase.com/dashboard> and a **Free** project, preferably in an EU region. Keep the database password private. Do not enable paid add-ons.
2. In the project's **SQL Editor**, run these repository files in order:
   - `supabase/migrations/202611190001_monitor.sql`
   - `supabase/migrations/202611190002_read.sql`
   - `supabase/migrations/202611280001_pending_jobs.sql`
3. In project settings, copy the project URL and **publishable** `sb_publishable_...` key. Neither is the database password nor the secret/service-role key.
4. In PowerShell, from this repository, run:

```powershell
python scripts/hosted_setup.py --supabase-url https://YOUR_REF.supabase.co --publishable-key YOUR_PUBLISHABLE_KEY
```

This creates ignored public configuration and `results/monitoring/hosted-bootstrap.sql`. Run that SQL in the Supabase SQL Editor to create the research project/source profile. Preserve the generated project ID. Re-running setup reuses it.

## 2. Deploy the three Edge Functions

The Supabase CLI is a pinned project dependency. On Windows PowerShell, run `npm.cmd ci` once from the repository root, then use `npx.cmd supabase` (the bare `supabase` command need not exist). Official installation reference: <https://supabase.com/docs/guides/local-development/cli/getting-started>. Run these commands from the repository root:

```text
npx.cmd supabase login
npx.cmd supabase link --project-ref YOUR_REF
npx.cmd supabase functions deploy monitor-ingest monitor-read monitor-admin --remote=YOUR_REF --use-api --yes
```

The tracked `supabase/config.toml` sets custom upload authentication on `monitor-ingest` and user-JWT verification on the two browser functions. **Do not disable verification on read/admin to fix a login problem.** Ingestion always verifies the custom upload token in code, despite not requiring a browser JWT.

The functions use the provider's server-only `SUPABASE_URL` and service-role/secret key environment. The normal hosted Edge environment supplies the legacy service-role key; the code also supports the new default secret-key configuration. If your project does not provide a usable server key automatically, set it privately in Edge Function secrets under the supported name. Never put it into frontend config or VSC.

Set the function secret `MONITOR_ALLOWED_ORIGINS` to the final exact Pages URL after step 3. It may contain comma-separated exact approved origins; do not use `*`. Keep it in the provider secret settings, not the website bundle.

## 3. Build and publish the website

Install Node dependencies on the laptop (not on VSC):

```powershell
npm.cmd ci
$env:MONITOR_PUBLIC_CONFIG = "configs/monitoring-hosted.local.json"
npm.cmd run build
```

This builds public website files in `dist/`. SQL, Edge Functions, trainers and uploader scripts are ordinary repository files. No ZIP packaging or patch installer is needed.

Without configured public project settings, the website shows an explicit setup message; it does not pretend to be connected.

The existing Cloudflare Pages project uses Direct Upload. To update it, upload the built `dist/` folder through its deployment screen, or run `npx.cmd wrangler pages deploy dist --project-name training-observatory` after signing in to Cloudflare. Keep builds on your development PC; no Node installation is required on VSC. Updating the Git repository does not redeploy this existing Direct Upload website automatically. A switch to Cloudflare Git integration requires a new Pages project; see <https://developers.cloudflare.com/pages/get-started/direct-upload/>.

After the URL is known, set Supabase Edge secret `MONITOR_ALLOWED_ORIGINS=https://YOUR_NAME.pages.dev` and the Supabase Auth site URL to the same origin. Allow that exact sign-in callback URL. No web server runs on VSC for this setup.

## 4. Configure login and owner membership

In Supabase Auth, enable GitHub sign-in following <https://supabase.com/docs/guides/auth/social-sign-in/auth-github>. Create the GitHub OAuth application with the **Supabase Auth callback URL shown by the provider**, not an improvised callback. Store the GitHub client secret only in Supabase Auth settings. No repository-write scope is required for dashboard viewing.

Open the Pages URL, choose **Sign in with GitHub**, and return to the website. Initially you have no research-project membership. The sign-in panel shows your Supabase **user UUID**. Copy that UUID; it is not a secret key.

Repeat the public setup command with the same project settings and the user UUID:

```powershell
python scripts/hosted_setup.py --supabase-url https://YOUR_REF.supabase.co --publishable-key YOUR_PUBLISHABLE_KEY --owner-id YOUR_USER_UUID
```

Run the regenerated `results/monitoring/hosted-bootstrap.sql` in the Supabase SQL Editor. Then refresh the website. Only explicitly authorized project members can read results; being logged into GitHub alone is insufficient. For teammates who should share all this project's results, add their Supabase user UUIDs to `project_members` with role `viewer` using the owner/admin route or SQL Editor. For private runs, use the separate-project workflow below. Do not grant public table access.

### Private runs for a teammate (including Niels)

Membership is project-wide: adding a teammate as a viewer to your project lets
them read all its runs. For private runs, give that teammate a separate research
project **inside the existing Supabase backend**. No extra Supabase or Cloudflare
account/project is required. The website discovers accessible research projects
using the signed-in user's row-level permissions. Your configured default project
is used only when that user is a member; otherwise their own project opens. The
Project selector lists only projects they can access.

Have the teammate sign in at <https://training-observatory.pages.dev/> and provide
the displayed User ID. Prepare their SQL locally:

```powershell
python scripts/hosted_private_setup.py --user-id TEAMMATE_USER_UUID --name "Niels - VSC training" --output results/monitoring/niels-private-project.sql
```

Run the generated SQL in the existing project's SQL Editor, or with the installed
CLI: `npx.cmd supabase db query --remote=YOUR_REF --file results/monitoring/niels-private-project.sql --yes`.
The script checks that the user exists, creates a stable private project/source
profile, and makes that user the sole project **owner**. This lets them create and
revoke their own upload keys. It does not add them to your original project or add
you to theirs. Re-running the same command reuses their project. Existing shared
memberships, if any, must be reviewed separately; this command never removes them.
Backend administrators retain administrative database access.

Build and redeploy the website from step 3 after updating the project-discovery
code. No SQL schema migration or Edge Function update is needed for this feature.
The teammate then refreshes the website, opens **Uploader setup → Manage uploader
keys**, and creates their own **Training uploads only** key. They download and
transfer it privately to **their own VSC account** using step 5. Do not reuse
another person's upload key: the key determines which project receives a run.

On their VSC account, update the checkout while preserving any local edits, then
configure:

```bash
export RND_MONITOR_API_URL="https://kdhaypsvbagfsxhgzqmu.supabase.co/functions/v1/monitor-ingest"
export RND_MONITOR_UPLOAD_KEY_FILE="$HOME/.config/rd-dashboard/upload-key"
python scripts/monitor_upload.py --probe
```

Export/source these settings in the shell that submits their next training job.
For existing saved runs use the dry-run/backfill workflow in step 8; an already
running training process cannot pick up newly exported variables. Their runs
appear in their private project after a successful upload. Verify with each
person's own sign-in that only their project appears. No retraining is needed to
import saved completed epochs.

## 5. Create the VSC upload credential

In the website expand **Uploader setup → Manage uploader keys**. Select the VSC source profile, use the **Training uploads only** scope and create a key. Download it using **Download key file**. It is shown only at creation. Do not paste it into this chat, a Slurm script or Git.

Transfer that file to your VSC account using your normal private transfer method, to:

```text
~/.config/rd-dashboard/upload-key
```

In the VSC shell:

```bash
mkdir -p ~/.config/rd-dashboard
chmod 700 ~/.config/rd-dashboard
chmod 600 ~/.config/rd-dashboard/upload-key
export RND_MONITOR_API_URL="https://YOUR_REF.supabase.co/functions/v1/monitor-ingest"
export RND_MONITOR_UPLOAD_KEY_FILE="$HOME/.config/rd-dashboard/upload-key"
```

Only the path is exported. The key is read by the uploader from its file. Revoking a key in the website stops future uploads using it but preserves collected results. Keys currently expire after 180 days; issue a replacement privately when needed.

### Niels: configure the existing key on VSC

If you have the raw training-uploader token rather than a transferred file,
enter it at a hidden Bash prompt on VSC. Do not put the token in command text,
Git, chat or a batch script. The following stores it privately outside the repo:

```bash
mkdir -p "$HOME/.config/rd-dashboard"
chmod 700 "$HOME/.config/rd-dashboard"
read -rsp "Paste uploader key (hidden), then Enter: " rnd_upload_key
printf '\n'
(umask 077; printf '%s\n' "$rnd_upload_key" > "$HOME/.config/rd-dashboard/upload-key")
unset rnd_upload_key
chmod 600 "$HOME/.config/rd-dashboard/upload-key"
```

Run the `read` line first, paste only the token at its prompt and press Enter,
then run the remaining lines. For a downloaded key file, transfer it privately
and use the file directly instead. The file must contain only the raw token.

Create the reusable non-secret environment file:

```bash
cat > "$HOME/.config/rd-dashboard/env" <<'ENV'
export RND_MONITOR_API_URL="https://kdhaypsvbagfsxhgzqmu.supabase.co/functions/v1/monitor-ingest"
export RND_MONITOR_UPLOAD_KEY_FILE="$HOME/.config/rd-dashboard/upload-key"
ENV
chmod 600 "$HOME/.config/rd-dashboard/env"
source "$HOME/.config/rd-dashboard/env"
cd "$VSC_DATA/R-D_Group2"
"$VSC_DATA/miniconda3/envs/rd_sta2/bin/python" scripts/monitor_upload.py --probe
```

Success is `API authentication and database connection succeeded.` This checks
the current host only. Source this env file before future compact submissions
with `sbatch --export=ALL` to enable the trainer's integrated uploader.

Already-submitted job **62936500** cannot inherit settings exported later.
Do not restart it for monitoring. Once its run directory exists, the optional
finite CPU helper can upload log tails and import completed epochs every minute:

```bash
mkdir -p logs
sbatch --export=ALL slurm/monitor_follow.slurm \
    --job-id 62936500 --run-dir results/sta2/compact-a100-62936500
```

The helper requests one CPU, 1 GB and up to 12 hours, no GPU. It may queue and
adds a separate CPU charge. Its Conda path was corrected to
`$VSC_DATA/miniconda3/envs/rd_sta2`; transfer that updated launcher first.
Check `logs/dashboard-upload-HELPER_JOB_ID.out` for the compute-node probe.
The helper can send log snapshots before the first epoch; scientific metrics appear only when the trainer saves history. If the
training job already ended, use the one-shot `monitor_backfill.py --run-dir
results/sta2/compact-a100-62936500 --upload` instead of starting a follower.
Dashboard project membership is separate from possession of an uploader key.

### Deploy the live-log update

The hosted Slurm panel now reads a bounded 16,000-byte log snapshot per attempt.
Existing deployments need all three parts of this update before starting the new
uploader, in this order:

1. In the existing Supabase project's SQL Editor, run
   `supabase/migrations/202612010001_log_tails.sql` once. Existing training results
   and project-member access rules are retained.
2. From the development checkout, sign in with `npx supabase login` if necessary,
   then deploy the updated functions:

   ```bash
   npx supabase functions deploy monitor-ingest monitor-read --remote=kdhaypsvbagfsxhgzqmu --use-api --yes
   ```

3. Build using your existing public configuration and deploy `dist/` to the
   existing Cloudflare Pages project as in step 3:

   ```bash
   MONITOR_PUBLIC_CONFIG=configs/monitoring-hosted.local.json npm run build
   ```

4. Transfer the updated Python monitoring files to VSC. For a job already running
   without the integrated uploader, use the CPU follower from step 5 (only one
   follower per run). A newly started trainer sends log snapshots through its
   existing uploader automatically; the training process polls every 30 seconds
   and the upload worker sends roughly every minute. The browser refreshes every
   30 seconds. An unchanged log does not generate another upload.

The panel shows the file's last modification time and follows the newest lines
while you are at the bottom. Scrolling up keeps your reading position. Log text
is displayed literally, including any HTML-like text. Missing or temporarily
unavailable log snapshots do not prevent metrics from loading.

This checkout's tests verified the new migration and upload pipeline locally.
Applying it to the live website requires a signed-in Supabase/Cloudflare session;
updating this repository alone does not deploy the hosted dashboard. No GPU job
needs to be restarted for this monitoring update.

## 6. Update the VSC code and check connectivity

Use Git to update the VSC checkout. Commit or otherwise preserve any local code edits first. The update includes the monitoring hooks and preserves the newer STA2 final-training support. The private key stays at `~/.config/rd-dashboard/upload-key`, outside the repository. Do not reset/clean the checkout or replace training output.

```bash
cd "$VSC_DATA/R-D_Group2"
git switch STA2_dev
git pull --ff-only origin STA2_dev
export RND_MONITOR_API_URL="https://kdhaypsvbagfsxhgzqmu.supabase.co/functions/v1/monitor-ingest"
export RND_MONITOR_UPLOAD_KEY_FILE="$HOME/.config/rd-dashboard/upload-key"
```

Export these two values in the shell used for submission. To reuse them across terminals, put the exports in `~/.config/rd-dashboard/env` and run `source ~/.config/rd-dashboard/env` before submitting. The file contains an endpoint and credential path, never the key itself. Use the root-level `scripts/` from this checkout; the earlier staging copies under `tmp/` are no longer used.

From the updated VSC project directory and its usual Python environment:

```bash
python scripts/monitor_upload.py --probe
```

Success confirms authenticated HTTPS/API/database access **from that shell's host**. Separately check it from an existing permitted compute allocation: login-node connectivity does not prove training-node connectivity. If site rules/network access prohibit outbound publication, retain local monitoring and use one-shot imports from an approved connected environment. Do not bypass restrictions or start a permanent login-node process.

No cloud packages need installing in the GPU environment. The uploader uses Python's standard library.

## 7. Day-to-day use

Export the two non-secret environment values in the shell that submits training (step 5), then use your existing monitored submission command. An unconfigured upload endpoint/key leaves API publication disabled. Variables do not carry over to unrelated terminals.

**The following commands submit real GPU jobs with their existing resource requests**; use them only when you intend to train:

```bash
python scripts/submit_monitored.py --model gru
# Or the existing STA2 full H100 workflow:
python scripts/submit_monitored.py --job-type sta2-full-h100
```

`--dry-run` inspects submission without creating a job. Do not restart a healthy running job solely for monitoring. New code takes effect on new starts/resumes. The actual allocation owns the uploader; no separate interactive monitoring session stays open. Existing numerical/model/checkpoint settings are unchanged.

Open the Pages URL on your phone and sign in. You can now close your PC. The website's **Refresh view** reads stored cloud observations; it does not force a VSC update or execute scheduler commands.

Job-reported progress and actual scheduler state are separate. A missing final heartbeat is not proof of success or failure. `training_finished` means Python training finished; baseline evaluation and the batch script may still fail later. A batch-exit report is still not a confirmed Slurm accounting result.

## 8. Existing histories, retries and scheduler snapshots

### Automatically follow a job that started without upload settings

An already-running Python process cannot acquire newly exported settings. For
such a job, `slurm/monitor_follow.slurm` runs a separate finite CPU batch helper,
with no GPU request and no interactive session. It sends changed log tails and imports saved completed epochs
every minute using the same stable import identity, including before the first saved epoch. It does not publish
within-epoch metrics, heartbeats or scheduler state, and never reports job success
from a missing queue entry. Native history/checkpoint files are unchanged.

From VSC Bash after pulling this branch and configuring the endpoint/key path:

```bash
mkdir -p logs
sbatch --export=ALL slurm/monitor_follow.slurm \
  --job-id 62771307 --run-dir results/sta2/full-h100-62771307
```

This submits one CPU job (one core, 1 GB, up to 12 hours) using the existing
project account/batch partition. It may queue. It first probes the API from its
compute host; check `logs/dashboard-upload-HELPER_JOB_ID.out` for
`Compute-node API probe succeeded`. Compute-host outbound connectivity is not
verified by the login-host probe. If the site's network/policy does not permit
this upload, do not bypass it. The helper fails visibly on initial probe failure.

The helper stops after two successful history uploads with the target absent
from a successful queue query, or after 11.9 hours. Scheduler errors and transient
history/upload errors are retried within that limit. Local outboxes survive
failures. A longer training run needs another helper after that limit (or an
explicitly chosen longer batch wall time and matching `--max-hours`, within site
limits). Closing the PC does not stop a submitted helper. Future training jobs
should inherit the two upload environment variables and use the integrated
uploader instead; no helper is needed once that path is verified.

Historical import default is dry run:

```bash
python scripts/monitor_backfill.py --run-dir results/sta2/YOUR_RUN
python scripts/monitor_backfill.py --run-dir results/sta2/YOUR_RUN --upload
```

Import leaves the original history unchanged, stores a persistent mapping under the run's `monitoring/api-import/`, and reuses event IDs on repeat imports. Imported scientific histories are represented by a distinct historical attempt. A history file alone never invents a successful job completion. Import old histories before relying on a new cloud resume chain; a parent attempt absent from the cloud must be uploaded/reconciled first. Legacy imported attempts are deliberately not guessed to be a new runtime attempt's parent.

New attempts store event files under `monitoring/attempts/ATTEMPT/api-outbox/`. On retry the server deduplicates committed IDs. To replay a stopped uploader:

```bash
python scripts/monitor_upload.py --attempt-dir PATH_TO_ATTEMPT --dry-run
python scripts/monitor_upload.py --attempt-dir PATH_TO_ATTEMPT --once
```

The background worker retries network/server/rate-limit failures with backoff. Authentication failures retain the outbox and stop requests; replace/reconfigure credentials and replay. Permanently rejected batches are retained under `api-quarantine/` for diagnosis; do not delete them as a repair. `upload-status.json` contains only sanitized status, not the key.

For an explicit one-shot Slurm snapshot, create a **Scheduler snapshots only** key and use its separate credential file:

```bash
RND_MONITOR_UPLOAD_KEY_FILE="$HOME/.config/rd-dashboard/scheduler-key" \
  python scripts/monitor_scheduler_upload.py --root "$PWD"
```

This performs one upload, including pending jobs without any training files.
Queue observations still upload if accounting is unavailable. The dashboard
shows the waiting reason and Slurm's estimated start time in Brussels time;
`N/A` appears as **Not available yet**. Estimates can change. Once running, the
actual start replaces the estimate. A job leaving the queue becomes `UNKNOWN`
until accounting confirms its terminal state.

### Keep pending jobs updated while the PC is off

Create a **Scheduler snapshots only** key for the same VSC profile as your
training key. Save it privately on VSC as
`~/.config/rd-dashboard/scheduler-key` and apply `chmod 600` to that file.
Keep the existing training key and upload environment configured as before.
An alternative scheduler credential path can be set with
`RND_MONITOR_SCHEDULER_KEY_FILE`.

After pulling the updated checkout on VSC, submit the separate finite CPU helper:

```bash
mkdir -p logs
sbatch --export=ALL slurm/monitor_scheduler.slurm
```

This submits one CPU job (one core, 1 GB, no GPU, up to 12 hours). It polls your
account's Wice queue/accounting every five minutes once allocated, including jobs
submitted directly with `sbatch`. The helper can itself queue; updates begin
when it starts. Read `logs/dashboard-queue-HELPER_JOB_ID.out` to verify uploads.
It uses the existing `rd_sta2` Conda environment, like the history-follow helper.
The helper stops after 11.9 hours; submit another helper when monitoring is
needed beyond that. No permanent login-node process or cron is installed.
Compute-host scheduler access and outbound HTTPS must work from that allocation.
Do not run this helper under the training key: scheduler writes require their
separate scope.

**Refresh view** reads the latest stored snapshot, without querying VSC.
Observations older than 15 minutes are marked stale. Queue/accounting failures
are shown separately, and existing rows remain available during an outage.
An expired successful collection is shown as **stale**, rather than a green
**ok**. The recovery panel includes a one-shot upload command and a helper-status
check. If a new job is absent while an old pending job is marked stale, restore
the VSC uploader first; refreshing or redeploying the website cannot collect it.
For linked training runs, the newest dated observation from the job list or
experiment detail wins, so a previous estimate embedded in the overview cannot
override a newer queue estimate.
Large snapshots are uploaded in chunks without dropping jobs after the first
200. A complete snapshot is declared only after its last chunk.

If the helper is `PENDING` with `user env retrieval failed requeued held`, Slurm
failed to retrieve its login environment before starting the script, so there may
be no output file yet. This is distinct from an uploader/API error. Retry that
specific helper once with `scontrol -M wice release HELPER_JOB_ID`, then check its
queue state and `logs/dashboard-queue-HELPER_JOB_ID.out`. Do not submit duplicate
helpers while the original is held. A one-shot scheduler upload from your normal
VSC shell can refresh the dashboard while resolving the batch startup failure.
If the hold recurs, inspect the submission environment (including
`SBATCH_GET_USER_ENV`) and contact cluster support; a successful `sbatch` reply
alone does not confirm that collection has started. See
[Slurm's environment retrieval documentation](https://slurm.schedmd.com/sbatch.html#OPT_get-user-env).

To upgrade an existing hosted deployment, apply only the new
`202611280001_pending_jobs.sql` migration, redeploy `monitor-ingest` and
`monitor-read`, then build and redeploy the frontend using steps 2–3. The
migration preserves existing histories, credentials and observations. Use the
updated uploader on VSC after the backend/frontend are deployed.

## 9. Free-plan maintenance, exports and rollback

The static page stays independently hosted, but free Supabase projects may pause for inactivity. Resume through the provider dashboard, then replay local outboxes. Do not generate fake keepalive traffic. Check provider usage/quotas before importing large histories or adding many viewers.

Scientific epochs/configurations remain stored until explicit cleanup. Raw telemetry can be reduced to hourly aggregates after 7 days, keeping aggregates for 30 days. Run this owner maintenance SQL periodically, or schedule it through Supabase's supported database Cron UI:

```sql
select public.monitor_retention();
```

No cron task is installed automatically. Keep a database export before migrations and periodically during research: use the provider's documented CLI/export procedure (<https://supabase.com/docs/guides/platform/backups>). Do not assume automatic backups are included in Free. Native training histories/checkpoints remain on VSC. Comparisons have a CSV export; the authenticated read API also exposes a portable full experiment JSON export.

To roll back, unset `RND_MONITOR_API_URL` and keep the existing local dashboard workflow. Preserve unsent event files. Restore compatible previous static/function code; do not drop scientific database rows or delete training output. The PC-independent phone view still depends on available provider service and an uploaded source observation; it cannot retrieve data that was never sent.

## 10. Verification record

Run checks from the repository root:

```powershell
python -m unittest discover -s tests -p 'test_monitor*.py' -v
npm.cmd run test:db
npm.cmd run test:projects
npm.cmd run test:scheduler
npm.cmd run test:logs
npm.cmd run test:contracts
deno check supabase/functions/monitor-ingest/index.ts supabase/functions/monitor-read/index.ts supabase/functions/monitor-admin/index.ts
npm.cmd run build
```

Database tests use an embedded real Postgres engine (PGlite) and exercise SQL migrations, row-level policies, denied writes, idempotency, transactional rollback, resume projection and revocation. They simulate the request's user UUID; they do not verify hosted Supabase JWT gateway/OAuth behavior. Python tests cover durable files, contract parity, failure isolation and replay; Deno validates the shared Edge contracts/types.

Live GitHub owner sign-in, the VSC shell connectivity probe and six historical imports are verified. Compute-node outbound connectivity, free-project pause/restore and actual GPU/DDP integration remain unverified. PyTorch is absent from the local development shell. No real VSC job is submitted by the build/test commands above.

27 November 2026: private-project discovery was deployed to the existing Pages
production site. Niels's account is the sole owner of his separate research
project; the original project retains its original membership. Production HTML
and both JavaScript bundles matched the tested local build. The 42 Python
monitoring tests, database isolation checks, hosted account-switching tests and
build passed. Niels still needs to configure his own VSC upload key; no training
or upload from his VSC account was performed during this setup.

28 November 2026: the pending-job migration, updated `monitor-ingest`/`monitor-read`
functions and frontend were deployed. Production HTML and all three JavaScript
files matched the tested build. All 52 Python monitoring checks, shared event
contracts, Postgres scheduler/RLS regressions, existing database checks, hosted
account-switching checks, type checks and the frontend build passed. Browser QA
used a local fixture containing pending jobs with/without an estimate and a
running job, and confirmed filtering and details without console errors.
The production database retained its six experiments, six attempts and 51 epochs.
The first live VSC scheduler upload is not yet verified; it requires the updated
VSC helper, a separate scheduler key and working VSC access.
