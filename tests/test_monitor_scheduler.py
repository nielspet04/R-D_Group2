"""Read-only queue discovery and finite scheduler publication regressions."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.monitor_snapshot import collect_scheduler
from scripts.monitor_scheduler_upload import enqueue, follow, main
from src.monitoring.api_contracts import new_event
from src.monitoring.api_transport import UploadError
from src.monitoring.outbox import Outbox


class SchedulerTests(unittest.TestCase):
    def replies(self, queue, accounting='', failed_accounting=False):
        return [subprocess.CompletedProcess([], int(failed_accounting), accounting, 'unavailable' if failed_accounting else ''),
                subprocess.CompletedProcess([], 0, queue, '')]

    def test_pending_without_files_or_estimate_and_partial_accounting(self):
        with patch('scripts.monitor_snapshot.subprocess.run', side_effect=self.replies(
                '62942741|sta2-test|PENDING|gpu_a100|0:00||Priority|N/A|2026-11-28T14:00:00\n', failed_accounting=True)) as run:
            snapshot = collect_scheduler()
        job = snapshot['jobs'][0]
        self.assertEqual((job['job_id'], job['state'], job['reason']), ('62942741', 'PENDING', 'Priority'))
        self.assertIsNone(job['estimated_start_at'])
        self.assertIsNone(job['started_at'])
        self.assertEqual(job['submitted_at'], '2026-11-28T14:00:00Z')
        self.assertTrue(snapshot['sources']['squeue']['complete'])
        self.assertEqual(snapshot['sources']['sacct']['status'], 'error')
        self.assertEqual(run.call_args.kwargs['env']['TZ'], 'UTC')
        self.assertNotIn('--start', run.call_args.args[0])

    def test_estimated_and_actual_start_are_separate_and_queue_wins(self):
        accounting = '42|job|PENDING|gpu|0:00||0:0|2026-11-28T10:00:00|2026-11-28T15:00:00|Unknown|1:00:00\n'
        for state, start, expected in [('PENDING', '2026-11-28T16:00:00', 'estimated_start_at'), ('RUNNING', '2026-11-28T15:30:00', 'started_at')]:
            with self.subTest(state=state), patch('scripts.monitor_snapshot.subprocess.run', side_effect=self.replies(
                    f'42|job|{state}|gpu|0:00||Priority|{start}|2026-11-28T10:00:00\n', accounting)):
                job = collect_scheduler()['jobs'][0]
            self.assertEqual(job[expected], start+'Z')
            self.assertIsNone(job['started_at' if expected=='estimated_start_at' else 'estimated_start_at'])

    def test_absence_never_fabricates_completion_but_accounting_can_confirm_cancel(self):
        for state, expected in [('PENDING', 'UNKNOWN'), ('CANCELLED by 123', 'CANCELLED')]:
            with patch('scripts.monitor_snapshot.subprocess.run', side_effect=self.replies('', f'42|job|{state}|gpu|0:00||0:0\n')):
                self.assertEqual(collect_scheduler()['jobs'][0]['state'], expected)

    def test_queue_failure_retains_accounting_state(self):
        replies = [subprocess.CompletedProcess([], 0, '42|job|RUNNING|gpu|1:00|node|0:0\n', ''),
                   subprocess.CompletedProcess([], 1, '', 'unavailable')]
        with patch('scripts.monitor_snapshot.subprocess.run', side_effect=replies):
            snapshot = collect_scheduler()
        self.assertEqual(snapshot['jobs'][0]['state'], 'RUNNING')
        self.assertFalse(snapshot['sources']['squeue']['complete'])

    def test_malformed_queue_is_incomplete_and_does_not_retire_accounting_jobs(self):
        with patch('scripts.monitor_snapshot.subprocess.run', side_effect=self.replies(
                '42|job||gpu|0:00||Priority\n', '42|job|RUNNING|gpu|1:00|node|0:0\n')):
            snapshot = collect_scheduler()
        self.assertEqual(snapshot['jobs'][0]['state'], 'RUNNING')
        self.assertEqual(snapshot['sources']['squeue']['status'], 'partial')
        self.assertFalse(snapshot['sources']['squeue']['complete'])

    def test_chunked_upload_keeps_all_jobs_and_only_last_chunk_is_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            outbox = Outbox(Path(directory), 'scheduler', 'producer')
            enqueue(outbox, {'cluster':'wice', 'collected_at':100,
                            'sources':{'squeue':{'status':'ok','complete':True}, 'sacct':{'status':'error','complete':False}},
                            'jobs':[{'job_id':str(i), 'state':'PENDING', 'estimated_start_at':None} for i in range(451)]})
            events = [json.loads(p.read_text()) for p in sorted(outbox.events.glob('*.json'))]
        self.assertEqual([len(e['payload']['jobs']) for e in events], [200,200,51])
        self.assertTrue(all('sources' not in e['payload'] for e in events[:-1]))
        self.assertEqual(events[-1]['payload']['sources']['sacct']['status'], 'error')
        self.assertEqual(len({e['observed_at'] for e in events}), 1)

    def test_contract_rejects_bad_nested_fields_and_times(self):
        for job in [{'job_id':'1','state':'PENDING','estimated_start_at':'N/A'},
                    {'job_id':'1','state':'PENDING','estimated_start_at':'2026-11-28T15:00:00'},
                    {'job_id':'1','state':'PENDING','secret':'private'},
                    {'job_id':1,'state':'PENDING'}]:
            with self.subTest(job=job), self.assertRaises(ValueError):
                new_event('e','a',1,'scheduler_snapshot',{'cluster':'wice','jobs':[job]})

    @patch('scripts.monitor_scheduler_upload.time.sleep')
    @patch('scripts.monitor_scheduler_upload.time.monotonic', side_effect=[0,0,10,20,30,3601])
    @patch('scripts.monitor_scheduler_upload.upload_snapshot', side_effect=[UploadError('network',True),None])
    def test_finite_helper_retries_transient_failure(self, upload, monotonic, sleep):
        follow(Path('.'), 'wice', 300, 1)
        self.assertEqual(upload.call_count, 2)

    @patch('scripts.monitor_scheduler_upload.upload_snapshot', side_effect=UploadError('http_403'))
    def test_helper_stops_for_rejected_credentials(self, upload):
        with self.assertRaises(UploadError):
            follow(Path('.'), 'wice', 300, 1)

    def test_dry_run_never_queries_or_uploads(self):
        with patch('sys.argv', ['monitor_scheduler_upload.py','--root','.','--dry-run']), patch('scripts.monitor_scheduler_upload.configuration') as config, patch('scripts.monitor_scheduler_upload.upload_snapshot') as upload:
            main()
        config.assert_not_called()
        upload.assert_not_called()


if __name__=='__main__':
    unittest.main()
