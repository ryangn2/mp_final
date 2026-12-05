#!/usr/bin/env python3
"""Run a track2_plus variant on a split: run_method, evaluate (Val/Dev), then summarize. Resumable.

    python scripts/colab/run_variant.py --config configs/track2_plus/table_legs.json --split val --jobs 5
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from track2_io import scene_ids


def run(command, log, env):
    start = time.monotonic()
    with open(log, 'w') as stream:
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    return code, round(time.monotonic() - start, 1)


def process(scene, args, name, env, logs):
    evaluation = ROOT / 'outputs' / name / scene / 'evaluation'
    metrics = evaluation / 'reports/evaluation/default/metrics.json'
    if metrics.is_file() and json.loads(metrics.read_text()).get('passed'):
        return scene, 'done', None
    if not (evaluation / 'mesh_manifest.json').is_file():
        code, seconds = run([sys.executable, 'scripts/student/run_method.py', '--method', 'methods.track2_plus:predict',
                             '--scene', scene, '--output-root', str(ROOT / 'outputs' / name)], logs / f'{scene}.method.log', env)
        if code:
            return scene, f'method failed ({code})', seconds
    if args.split == 'test':
        return scene, 'exported', None
    code, seconds = run([sys.executable, 'scripts/student/evaluate.py', '--manifest', str(evaluation / 'mesh_manifest.json')],
                        logs / f'{scene}.evaluate.log', env)
    if code:
        return scene, f'evaluate failed ({code})', seconds
    return scene, round(json.loads(metrics.read_text())['final_score'], 2), seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'val', 'test'], default='val')
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    name = json.loads(args.config.read_text())['name']
    env = dict(os.environ, TRACK2_PLUS_CONFIG=str(args.config.resolve()), MPLBACKEND='Agg')
    env.setdefault('BLENDER_EXECUTABLE', str(ROOT / 'env/blender/blender-4.2.0-linux-x64/blender'))
    logs = ROOT / 'outputs' / name / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    scenes = args.scenes or scene_ids(args.split)
    with ThreadPoolExecutor(args.jobs) as pool:
        for scene, status, seconds in pool.map(lambda s: process(s, args, name, env, logs), scenes):
            print(scene, status, seconds, flush=True)
    if args.split != 'test' and not args.scenes:
        subprocess.run([sys.executable, 'scripts/student/summarize_scores.py', '--predictions', str(ROOT / 'outputs' / name),
                        '--split', args.split, '--output', str(ROOT / 'outputs' / name / f'{args.split}_summary.json')], cwd=ROOT)


if __name__ == '__main__':
    main()
