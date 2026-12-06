"""CPU preparation, frozen-input checks and advanced export for the selected STA recipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXPERIMENT = ROOT / 'results/sta2/selected-action-test-62771307'
CHECKPOINT_SHA256 = '9890d287eb4e9a7b6da61c470adcff955859b5e1d372e71821ca026e11a12610'
COURSE_SHA256 = 'b88a87c285d8c004e36c55a2eea021324a9649823ef80c9463896ca7c0325412'
RUNTIME_FILES = ('scripts/sta2_selected_test.py', 'scripts/sta2_submission_preflight.py',
    'scripts/evaluate_sta2.py', 'scripts/export_sta2.py', 'scripts/validate_sta_submission.py',
    'src/sta2/artifacts.py', 'src/sta2/action_scoring.py', 'src/sta2/evaluation.py',
    'slurm/sta2_selected_test_h100.slurm', 'slurm/sta2_selected_test_a100.slurm')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def input_paths():
    return {
        'STA_CKPT': ROOT / 'results/sta2/full-h100-62771307/checkpoints/best.pt',
        'BACKBONE': Path('/data/leuven/397/vsc39706/sta2/checkpoints/vjepa2_1_vitG_384.pt'),
        'BACKBONE_CONFIG': ROOT / 'configs/sta2/data_backbone.yaml',
        'ANNOTATIONS': ROOT / 'data/raw/EPIC_100_train.csv',
        'TRAIN_SPLIT': ROOT / 'data/processed/EPIC_100_train_participant_split.csv',
        'VAL_SPLIT': ROOT / 'data/processed/EPIC_100_validation_participant_split.csv',
        'RAW_DIR': Path('/scratch/leuven/397/vsc39706/epic_sta/raw_fixed'),
        'METADATA': Path('/scratch/leuven/397/vsc39706/epic_sta/sta2_test_timelines_62771307/manifest.json'),
        'COURSE_TEST': ROOT / 'data/raw/EPIC_100_test.csv',
    }


def prepare():
    path = EXPERIMENT / 'preparation/preflight.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'preflight_passed': False}) + '\n')
    environment = {**os.environ, **{key: str(path) for key, path in input_paths().items()},
        'PREP': str(EXPERIMENT / 'preparation'), 'STA2_REQUIRE_ACTION_LOGITS': '1',
        'STA2_SELECTION_EVIDENCE': str(ROOT / 'results/sta2/reference-compact-20261206/final-recipe-02pp.json'),
        'STA2_ACTION_WEIGHT': '0.5'}
    # Do not let an unrelated candidate from a previous shell alter discovery.
    environment.pop('PREDICTIONS', None)
    subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/sta2_submission_preflight.py')],
        cwd=ROOT, env=environment, check=True)
    report = json.loads(path.read_text())
    if report.get('preflight_passed') is not True:
        raise ValueError('CPU preflight did not pass')
    report['runtime_source_sha256'] = {name: sha256(ROOT / name) for name in RUNTIME_FILES}
    path.write_text(json.dumps(report, indent=2) + '\n')


def verify_preflight(path, *, paths=None, root=ROOT):
    """Check cheap immutable identities before spending GPU time; evaluator hashes backbone."""
    paths = input_paths() if paths is None else paths
    report = json.loads(Path(path).read_text())
    if report.get('preflight_passed') is not True or report.get('reusable_predictions') != []:
        raise ValueError('Need passing CPU preflight and no reusable retained test artifact')
    course = report['course_test']
    if (report['checkpoint_sha256'] != CHECKPOINT_SHA256 or course['sha256'] != COURSE_SHA256
            or course['events'] != 9668):
        raise ValueError('Selected checkpoint or course test identity changed')
    if (report['predecode_context_counts']['video_error'] != 0
            or report['predecode_context_counts']['no_context'] != 28):
        raise ValueError('Inspect course test media/audit and expected 28 no-context events before inference')
    for key, supplied in report['paths'].items():
        if paths[key].resolve() != Path(supplied).resolve():
            raise ValueError(f'Input path changed: {key}')
    if paths['COURSE_TEST'].resolve() != Path(course['path']).resolve():
        raise ValueError('Course test path changed')
    checks = {'STA_CKPT': CHECKPOINT_SHA256, 'COURSE_TEST': COURSE_SHA256,
        'BACKBONE_CONFIG': report['backbone_config_sha256'], 'METADATA': report['metadata_sha256'],
        **{key: report['verified']['split_hashes'][field] for key, field in
            (('ANNOTATIONS', 'annotations'), ('TRAIN_SPLIT', 'train_split'), ('VAL_SPLIT', 'validation_split'))}}
    for key, digest in checks.items():
        if sha256(paths[key]) != digest:
            raise ValueError(f'Input contents changed: {key}')
    recipe = report['selected_recipe']
    if recipe['action_weight'] != 0.5 or sha256(recipe['validation_evidence']) != recipe['validation_evidence_sha256']:
        raise ValueError('Frozen validation recipe changed')
    validation = json.loads(Path(recipe['validation_evidence']).read_text())
    validation_sources = validation.get('source_sha256', {})
    if not validation_sources or any(sha256(source) != digest for source, digest in validation_sources.items()):
        raise ValueError('Validation evidence source changed or is inaccessible on this node')
    sources = report.get('runtime_source_sha256', {})
    if set(sources) != set(RUNTIME_FILES) or any(sha256(root / name) != digest for name, digest in sources.items()):
        raise ValueError('Runtime source changed since CPU preflight; prepare and quote again')
    print('PASS frozen checkpoint, course test, splits, audit, recipe and runtime sources', flush=True)
    return report


def check_test_metrics(metrics):
    if (metrics.get('schema_version') != 2 or metrics.get('split') != 'test'
            or metrics.get('checkpoint_sha256') != CHECKPOINT_SHA256
            or metrics.get('fresh_reload_verified') is not True
            or metrics.get('action_retention', {}).get('reload_verified') is not True
            or metrics.get('test_events') != 9668 or metrics.get('prior_fallback_count') != 28
            or metrics.get('event_counts_by_status', {}).get('video_error') != 0):
        raise ValueError('Inspect test coverage, independent reload, retained logits and fallback/video-error counts before export')


def export(run_dir):
    from scripts.export_sta2 import export_submission
    paths = input_paths()
    preflight = json.loads((run_dir / 'preflight.json').read_text())
    if sha256(run_dir / 'validation-selection.json') != preflight['selected_recipe']['validation_evidence_sha256']:
        raise ValueError('Copied validation selection differs from the frozen preflight')
    check_test_metrics(json.loads((run_dir / 'verified/metrics.json').read_text()))
    provenance = export_submission(argparse.Namespace(
        checkpoint=paths['STA_CKPT'], backbone_checkpoint=paths['BACKBONE'],
        annotations=paths['ANNOTATIONS'], train_split=paths['TRAIN_SPLIT'], validation_split=paths['VAL_SPLIT'],
        events=paths['COURSE_TEST'], predictions=run_dir / 'verified/predictions.pt',
        output=run_dir / 'submission_sta.pt', action_weight=0.5,
        validation_evidence=run_dir / 'validation-selection.json'))
    names = ('verified/predictions.pt', 'verified/metrics.json', 'preflight.json',
        'validation-selection.json', 'submission_sta.pt', 'submission_sta.pt.provenance.json')
    (run_dir / 'SHA256SUMS').write_text(''.join(f'{sha256(run_dir / name)}  {name}\n' for name in names))
    print(f"Exported and independently validated {provenance['events']} advanced STA predictions: {run_dir / 'submission_sta.pt'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'check', 'export'))
    parser.add_argument('--preflight', type=Path, default=EXPERIMENT / 'preparation/preflight.json')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args(argv)
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'check':
        verify_preflight(args.preflight)
    elif args.run_dir is None:
        parser.error('export requires --run-dir')
    else:
        export(args.run_dir.resolve())


if __name__ == '__main__':
    main()
