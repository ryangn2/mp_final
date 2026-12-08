#!/usr/bin/env python3
"""Add objects whose tracks only a relaxed track-frame threshold keeps, without touching the other meshes.

The baseline keeps a fused track only if it was seen in at least 25% of the frames (48 of 192). On Val, the small
objects it misses are in view and unoccluded in every frame; the detector simply fires on them in 29-47 frames.
`prepare` copies a fuse run made with a lower threshold (fuse_variant.py) and keeps only the rescued objects, the
ones seen in fewer frames than the default threshold, for a Fire3D-only pass (`--stages fire3d --fusion-run`).
`add` appends their meshes to the baseline scene under fresh IDs, so a track2_plus run on the result differs from
the final method only by the rescued objects.

    python scripts/colab/rescue_tracks.py prepare --source fuse_frac15 --split val
    python scripts/colab/rescue_tracks.py add --rescued fire3d_rescue --name base_rescue --split val
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from baselines.pi3x_fusion.common import sha256
from track2_io import scene_ids

PERCEPTION = 'intermediates/perception'


def default_minimum(run):
    """The unrelaxed track-frame threshold for this run (perception_v2 defaults)."""
    config = json.loads((ROOT / 'configs/baselines/perception_v2.yaml').read_text())['fusion']
    frames = len(json.loads((run / 'input/frames.json').read_text())['frames'])
    return max(int(config['minimum_track_views']), math.ceil(config['minimum_track_fraction'] * frames))


def prepare(args, scene):
    source = ROOT / 'outputs' / args.source / scene / PERCEPTION
    objects = json.loads((source / 'objects.json').read_text())
    minimum = default_minimum(source)
    rescued = [o for o in objects['objects'] if len(o['observed_frames']) < minimum]
    run = ROOT / 'outputs/rescue_runs' / scene
    if run.exists():
        shutil.rmtree(run)
    if not rescued:
        print(scene, 'nothing rescued')
        return
    shutil.copytree(source, run, copy_function=os.link)
    (run / 'objects.json').unlink()
    (run / 'objects.json').write_text(json.dumps(dict(objects, objects=rescued), indent=2))
    print(scene, 'rescued', [(o['object_id'], o['family'], len(o['observed_frames'])) for o in rescued])


def add(args, scene):
    base = ROOT / 'outputs' / args.base / scene
    target = ROOT / 'outputs' / args.name / scene
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(base / 'evaluation', target / 'evaluation', copy_function=os.link,
                    ignore=shutil.ignore_patterns('reports'))
    shutil.copytree(base / PERCEPTION / 'objects', target / PERCEPTION / 'objects', copy_function=os.link)
    new = ROOT / 'outputs' / args.rescued / scene / 'evaluation'
    if not (new / 'mesh_manifest.json').is_file():
        print(scene, 'no rescued meshes; baseline unchanged')
        return
    manifest = json.loads((target / 'evaluation/mesh_manifest.json').read_text())
    source = ROOT / 'outputs/rescue_runs' / scene
    next_id = max(e['instance_id'] for e in manifest['meshes']) + 1
    added = []
    for entry in json.loads((new / 'mesh_manifest.json').read_text())['meshes']:
        identity, next_id = next_id, next_id + 1
        glb = target / 'evaluation' / f'meshes/obj_{identity:03d}.glb'
        shutil.copy2(new / entry['glb_path'], glb)
        manifest['meshes'].append(dict(entry, instance_id=identity, glb_path=f'meshes/obj_{identity:03d}.glb',
                                       sha256=sha256(glb)))
        points = source / 'objects' / f"obj_{entry['instance_id']:03d}"
        if points.is_dir():  # observed points for table grounding's support test
            shutil.copytree(points, target / PERCEPTION / 'objects' / f'obj_{identity:03d}', copy_function=os.link)
        added.append((entry['instance_id'], identity, entry['category']))
    (target / 'evaluation/mesh_manifest.json').unlink()
    (target / 'evaluation/mesh_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(scene, 'added (source id, new id, category)', added)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'add'])
    parser.add_argument('--source', default='fuse_frac15', help='Fuse run with the relaxed threshold (prepare)')
    parser.add_argument('--base', default='baseline', help='Algorithm whose scenes receive the objects (add)')
    parser.add_argument('--rescued', default='fire3d_rescue', help='Fire3D run on the rescued objects (add)')
    parser.add_argument('--name', default='base_rescue', help='New base algorithm (add)')
    parser.add_argument('--split', default='val')
    parser.add_argument('--scenes', nargs='+')
    args = parser.parse_args()
    for scene in args.scenes or scene_ids(args.split):
        (prepare if args.action == 'prepare' else add)(args, scene)


if __name__ == '__main__':
    main()
