"""Run the provided baseline over a whole split, overlapping CPU evaluation with GPU inference.

Resumable: a scene whose manifest validates (and, for Dev/Val, whose report passed) is skipped.
Each step appends a record to outputs/<algorithm>/batch_<split>.jsonl and logs to outputs/<algorithm>/_logs/.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src')]
from track2_io import scene_ids, validate_scene

# Needed only for --reuse-stages-from fusion sweeps and Fire3D re-export; final GLBs, fused
# objects/*/points.npz and evaluation/ reports are kept.
PRUNABLE = ['intermediates/perception/rgbd', 'intermediates/perception/proposals', 'intermediates/reconstruction']
_ledger_lock = threading.Lock()


def du(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink()) if path.exists() else 0


def record(ledger, **entry):
    entry['utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    with _ledger_lock, ledger.open('a') as stream:
        stream.write(json.dumps(entry) + '\n')
    print(json.dumps(entry), flush=True)


def run_logged(command, log):
    start = time.monotonic()
    with log.open('w') as stream:
        code = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
    return code, round(time.monotonic() - start, 1)


def inferred(scene_dir, data_root):
    try:
        validate_scene(scene_dir / 'evaluation/mesh_manifest.json', data_root)
        return True
    except Exception:
        return False


def evaluated(scene_dir):
    report = scene_dir / 'evaluation/reports/evaluation/default/metrics.json'
    return report.is_file() and json.loads(report.read_text()).get('passed') is True


def prune(scene_dir, ledger, scene):
    sizes = {name: du(scene_dir / name) for name in PRUNABLE}
    for name in PRUNABLE:
        shutil.rmtree(scene_dir / name, ignore_errors=True)
    record(ledger, scene=scene, step='prune', freed_bytes=sizes, kept_bytes=du(scene_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'val', 'test'], required=True)
    parser.add_argument('--scenes', nargs='+', help='Subset of the split; default is every scene')
    parser.add_argument('--algorithm-name', default='baseline')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/scenes')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--jobs', type=int, default=1, help='Concurrent inference processes sharing the GPU')
    parser.add_argument('--keep-intermediates', nargs='*', default=[], help='Scenes to leave unpruned')
    parser.add_argument('--no-prune', action='store_true')
    parser.add_argument('--min-free-gb', type=float, default=8.0, help='Stop launching scenes below this free disk')
    args = parser.parse_args()
    scenes = args.scenes or scene_ids(args.split)
    if not set(scenes) <= set(scene_ids(args.split)):
        raise ValueError(f'Scenes must belong to {args.split}')
    run_root = args.output_root.resolve() / args.algorithm_name
    logs = run_root / '_logs'
    logs.mkdir(parents=True, exist_ok=True)
    ledger = run_root / f'batch_{args.split}.jsonl'
    os.environ.setdefault('BLENDER_EXECUTABLE', str(ROOT / 'env/blender/blender-4.2.0-linux-x64/blender'))
    os.environ['MPLBACKEND'] = 'Agg'
    # Serializes Pi3X/Florence/SAM2 across concurrent scenes; Fire3D overlaps (≈6 GB peak each on L4).
    os.environ.setdefault('TABLETOP_GPU_LOCK', str(run_root / '_gpu.lock'))
    evaluate_split = args.split != 'test'

    def finish(scene, scene_dir):
        """CPU tail: Blender evaluation (Dev/Val only), then pruning."""
        if evaluate_split and not evaluated(scene_dir):
            code, seconds = run_logged([sys.executable, 'scripts/student/evaluate.py', '--manifest',
                str(scene_dir / 'evaluation/mesh_manifest.json'), '--data-root', str(args.data_root)],
                logs / f'{scene}.evaluate.log')
            score = None
            if code == 0:
                metrics = json.loads((scene_dir / 'evaluation/reports/evaluation/default/metrics.json').read_text())
                score = metrics.get('final_score')
            record(ledger, scene=scene, step='evaluate', code=code, seconds=seconds, score=score)
        if not args.no_prune and scene not in args.keep_intermediates:
            prune(scene_dir, ledger, scene)

    def infer(scene):
        scene_dir = run_root / scene
        if not inferred(scene_dir, args.data_root):
            free = shutil.disk_usage(args.output_root.resolve()).free / 1e9
            if free < args.min_free_gb:
                record(ledger, scene=scene, step='infer', code='skipped_low_disk', free_gb=round(free, 1))
                return None
            code, seconds = run_logged([sys.executable, 'scripts/student/run_baseline.py', '--scene', scene,
                '--algorithm-name', args.algorithm_name, '--data-root', str(args.data_root),
                '--output-root', str(args.output_root)], logs / f'{scene}.infer.log')
            record(ledger, scene=scene, step='infer', code=code, seconds=seconds, bytes=du(scene_dir))
            if code != 0:
                return None
        return evaluator.submit(finish, scene, scene_dir)

    # One CPU worker: Blender already uses every core, and evaluation then trails inference by one scene.
    with ThreadPoolExecutor(1) as evaluator, ThreadPoolExecutor(args.jobs) as inference:
        tails = [f for f in inference.map(infer, scenes) if f is not None]
        for tail in tails:
            tail.result()
    done = [s for s in scenes if inferred(run_root / s, args.data_root)]
    print('BATCH_DONE', args.split, f'{len(done)}/{len(scenes)} inferred', flush=True)


if __name__ == '__main__':
    main()
