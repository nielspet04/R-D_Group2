"""Bounded Slurm log snapshots, sent through the existing durable outbox."""
from datetime import datetime, timezone
import hashlib
import json

from scripts.monitor_snapshot import find_log, tail
from .outbox import atomic


def queue_log(outbox, root, job_id, log_path=None, job_name=None):
    path = find_log(root, job_id, log_path, job_name)
    if path is None:
        return False
    text = tail(path).replace('\x00', '')
    fingerprint = hashlib.sha256(text.encode('utf-8')).hexdigest()
    state_path = outbox.directory / 'log-snapshot.json'
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    if previous.get('fingerprint') == fingerprint:
        return False
    stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat().replace('+00:00', 'Z')
    outbox.append('log_tail', {'text':text}, observed_at=stamp)
    atomic(state_path, {'fingerprint':fingerprint})
    return True
