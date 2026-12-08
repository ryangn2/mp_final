#!/usr/bin/env python3
"""Assemble the README section 5 staging tree for one final method, ready for project_submission.py.

Copies the tracked hand-in files (submission/: README, report.pdf, AI record, models/manifest.json, code/README.md),
a git-archive snapshot of the committed source under code/, the exact Kaggle CSV and receipt, the Test result ZIP,
all ten Val report folders (the packer recomputes the Val means from them), the selected Dev report folders and Test
prediction previews, and extra analyses under evaluation/analysis/.

    python scripts/colab/stage_submission.py --method t2p_final3 --config configs/track2_plus/final3.json \
        --csv outputs/kaggle/t2p_final3_test.csv --receipt outputs/kaggle/t2p_final3_receipt.json \
        --results outputs/test_results.zip --dev 000 001 002 --val 001 005 009 --test 000 012 019 \
        --analysis outputs/nested_audit --out /content/stage/submission
"""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from course_metrics import summarize
from track2_io import scene_ids

REPORT = 'evaluation/reports/evaluation/default'
SOURCE = ['methods', 'src', 'scripts', 'configs', 'tests', 'requirements.txt']


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    (shutil.copytree if source.is_dir() else shutil.copy2)(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--csv', type=Path, required=True, help='Exact CSV uploaded to Kaggle')
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True, help='package_submission.py output')
    for split in ('dev', 'val', 'test'):
        parser.add_argument(f'--{split}', nargs=3, required=True, help='Scene numbers, e.g. 000 001 002')
    parser.add_argument('--analysis', type=Path, nargs='*', default=[])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out, outputs = args.out, ROOT / 'outputs' / args.method
    if out.exists():
        shutil.rmtree(out)
    hand_in = ROOT / 'submission'
    for name in ['README.md', 'report.pdf', 'ai_collaboration.jsonl', 'models/manifest.json']:
        copy(hand_in / name, out / name)
    archive = subprocess.run(['git', 'archive', '--format=tar', 'HEAD', *SOURCE], cwd=ROOT, check=True,
                             capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(out / 'code', **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))
    copy(hand_in / 'code/README.md', out / 'code/README.md')
    copy(ROOT / args.config, out / 'code/final_config.json')
    copy(args.results, out / 'test_results.zip')
    copy(args.csv, out / 'kaggle_submission.csv')
    copy(args.receipt, out / 'kaggle_receipt.json')
    for scene in scene_ids('val'):
        copy(outputs / scene / REPORT, out / 'evaluation/val' / scene / REPORT)
    selection = {split: [f'{split}_scene_{n}' for n in getattr(args, split)] for split in ('dev', 'val', 'test')}
    for scene in selection['dev']:
        copy(outputs / scene / REPORT, out / 'evaluation/dev' / scene / REPORT)
    for scene in selection['test']:
        copy(outputs / scene / 'evaluation/prediction_preview', out / 'evaluation/test' / scene / 'prediction_preview')
    for path in args.analysis:
        copy(path, out / 'evaluation/analysis' / path.name)
    summary = summarize(out / 'evaluation/val', 'val')
    (out / 'evaluation/val_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'evaluation/evidence_selection.json').write_text(json.dumps(dict(
        schema='cs498.track2.evidence_selection.v1', final_method=args.method, final_config='code/final_config.json',
        **selection), indent=2) + '\n')
    print('STAGED', out, 'Val mean', round(summary['means']['benchmark'], 3), 'missing', summary['missing'])


if __name__ == '__main__':
    main()
