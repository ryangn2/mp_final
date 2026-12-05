#!/usr/bin/env python3
"""Re-run only the fuse stage with overridden fusion settings, reusing another run's RGB-D and proposals.

    python scripts/colab/fuse_variant.py --name fuse_group50 --source percep_v2_keep \
        --fusion '{"group_mask_filter": {"enabled": true, "max_child_area": 0.8, "child_inside": 0.8,
                   "min_children": 2, "min_cover": 0.5}}' --split val --jobs 6
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from track2_io import scene_ids, scene_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--source', default='percep_v2_keep', help='Algorithm whose rgbd/ and proposals/ are reused')
    parser.add_argument('--fusion', default='{}', help='JSON merged into the fusion settings')
    parser.add_argument('--split', default='val')
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    data, outputs = ROOT / 'data/scenes', ROOT / 'outputs'
    config = json.loads((outputs / args.source / 'perception_config.json').read_text())
    config['fusion'].update(json.loads(args.fusion))
    path = outputs / args.name / 'perception_config.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Settings differ from the existing run; choose another --name')
    path.write_text(json.dumps(config, indent=2))
    logs = outputs / args.name / 'logs'
    logs.mkdir(exist_ok=True)

    def fuse(scene):
        if (outputs / args.name / scene / 'intermediates/perception/objects.json').is_file():
            return scene, 'done'
        source = outputs / args.source / scene / 'intermediates/perception'
        command = [config['python'], str(ROOT / 'scripts/baseline/run.py'), '--config', str(path),
                   '--scene', scene_path(data, scene).relative_to(data).as_posix(), '--algorithm-name', args.name,
                   '--output-root', str(outputs), '--stages', 'fuse', '--reuse-stages-from', str(source)]
        with open(logs / f'{scene}.fuse.log', 'w') as stream:
            return scene, subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode

    with ThreadPoolExecutor(args.jobs) as pool:
        for scene, status in pool.map(fuse, args.scenes or scene_ids(args.split)):
            print(scene, status, flush=True)


if __name__ == '__main__':
    main()
