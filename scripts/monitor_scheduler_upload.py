"""Upload Slurm observations once, or poll within a finite CPU allocation."""
import argparse
from datetime import datetime, timezone
import getpass
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.monitor_snapshot import collect_scheduler
from src.monitoring.outbox import Outbox
from src.monitoring.outbox import file_lock
from src.monitoring.api_contracts import encode, identifier
from src.monitoring.api_transport import UploadError, configuration
from scripts.monitor_upload import run


def enqueue(outbox, snapshot):
    """Chunk without truncation. Only the final event declares completeness."""
    stamp = datetime.fromtimestamp(snapshot['collected_at'], timezone.utc).isoformat().replace('+00:00', 'Z')
    sources = {name:{'status':value['status'], 'complete':value.get('complete', False)}
               for name,value in snapshot['sources'].items()}
    chunks, chunk = [], []
    for job in snapshot['jobs']:
        if chunk and (len(chunk) >= 200 or len(encode(chunk + [job])) > 128*1024):
            chunks.append(chunk)
            chunk = []
        chunk.append(job)
    chunks.append(chunk)
    for index, jobs in enumerate(chunks):
        payload = {'cluster':snapshot['cluster'], 'jobs':jobs}
        if index == len(chunks)-1:
            payload['sources'] = sources
        outbox.append('scheduler_snapshot', payload, observed_at=stamp)


def upload_snapshot(root, cluster):
    directory = root / 'results/monitoring/scheduler-api' / getpass.getuser() / cluster
    outbox = Outbox(directory, identifier('scheduler:'+cluster), identifier('scheduler-producer:'+getpass.getuser()+':'+cluster))
    snapshot = collect_scheduler(cluster)
    enqueue(outbox, snapshot)
    with file_lock(directory / 'api-upload.lock', timeout=0):
        run(argparse.Namespace(probe=False, attempt_dir=directory, dry_run=False, once=True))
    states = ', '.join(name+'='+value['status'] for name,value in snapshot['sources'].items())
    print(f"Uploaded {len(snapshot['jobs'])} jobs ({states}).", flush=True)


def follow(root, cluster, interval, max_hours):
    deadline = time.monotonic() + max_hours*3600
    while time.monotonic() < deadline:
        try:
            upload_snapshot(root, cluster)
        except UploadError as error:
            print('Scheduler upload deferred: '+error.code+'. Local outbox retained.', flush=True)
            if not error.retryable:
                raise
        if not interval:
            return
        time.sleep(min(interval, max(0, deadline-time.monotonic())))
    print('Scheduler helper time limit reached; dashboard observations will become stale.', flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--cluster',default='wice')
    parser.add_argument('--interval',type=int,default=0,help='0: one upload; otherwise poll at least 60 seconds apart')
    parser.add_argument('--max-hours',type=float,default=11.9)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', args.cluster):
        parser.error('Invalid cluster')
    if (args.interval and args.interval < 60) or not 0 < args.max_hours <= 168:
        parser.error('Use --interval 0 or >=60 and --max-hours in (0,168]')
    if args.dry_run:
        print('No scheduler query or upload performed.')
        return
    configuration()
    directory = args.root / 'results/monitoring/scheduler-api' / getpass.getuser() / args.cluster
    directory.mkdir(parents=True, exist_ok=True)
    with file_lock(directory / 'scheduler-collector.lock', timeout=0):
        follow(args.root, args.cluster, args.interval, args.max_hours)


if __name__=='__main__':
    try:
        main()
    except (UploadError,OSError,ValueError) as error:
        print('Scheduler upload stopped: '+(error.code if isinstance(error,UploadError) else type(error).__name__)+'. Local data retained.',file=sys.stderr)
        raise SystemExit(1)
