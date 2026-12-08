#!/usr/bin/env python3
"""Amodal table box for Fire3D (idea C): regenerate only the table from a box that reaches the estimated floor.

Fire3D generates each object inside a cube fitted to its observed-points box. The table's observed box stops just
below its top, because the legs and underside are rarely seen, so Fire3D never generates them. `prepare` copies a
completed perception run twice with only the table object left: `ctrl` keeps the observed box, `amodal` lowers its
bottom to the floor estimate. Both then go through Fire3D (`--stages fire3d --fusion-run`), so the pair differs only
in the box. `swap` puts a regenerated table into the baseline scene under the baseline table's ID, giving a base
algorithm that track2_plus post-processing reads like the baseline.

    python scripts/colab/amodal_table.py prepare --source percep_keep2 --floor-from t2p_final3 --split val
    python scripts/colab/amodal_table.py swap --table-run fire3d_tamodal --name base_tamodal --split val
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from baselines.pi3x_fusion.common import sha256
from track2_io import scene_ids

PERCEPTION = 'intermediates/perception'


def table_object(objects, min_extent=0.6):
    """Same rule as support.find_table: the widest object labelled table, else the widest overall."""
    def width(o):
        lo, hi = o['bbox_world']
        return min(hi[0] - lo[0], hi[1] - lo[1])
    tables = [o for o in objects if o.get('family') == 'table' and width(o) >= min_extent]
    candidates = tables or [o for o in objects if width(o) >= min_extent]
    return max(candidates, key=width) if candidates else None


def floor_estimate(report):
    table = json.loads(report.read_text()).get('table_completion', {}) if report.is_file() else {}
    floor = table.get('floor_estimate_m')
    return 0.0 if floor is None else float(floor)


def prepare(args, scene):
    source = ROOT / 'outputs' / args.source / scene / PERCEPTION
    objects = json.loads((source / 'objects.json').read_text())
    table = table_object(objects['objects'])
    if table is None:
        print(scene, 'no table candidate')
        return
    floor = floor_estimate(ROOT / 'outputs' / args.floor_from / 'reports' / f'{scene}.json')
    for variant in ('ctrl', 'amodal'):
        run = ROOT / 'outputs/amodal_runs' / variant / scene
        if run.exists():
            shutil.rmtree(run)
        shutil.copytree(source, run, copy_function=os.link)
        box = [list(table['bbox_world'][0]), list(table['bbox_world'][1])]
        if variant == 'amodal':
            box[0][2] = min(box[0][2], floor)
        (run / 'objects.json').unlink()
        (run / 'objects.json').write_text(json.dumps(dict(objects, objects=[dict(table, bbox_world=box)]), indent=2))
    print(scene, 'table', table['object_id'], 'observed z', [round(v, 3) for v in (table['bbox_world'][0][2],
          table['bbox_world'][1][2])], 'floor', round(floor, 3))


def swap(args, scene):
    """Baseline scene with its table mesh replaced by the regenerated one (same ID, so reports stay comparable)."""
    base = ROOT / 'outputs' / args.base / scene
    report = json.loads((ROOT / 'outputs' / args.floor_from / 'reports' / f'{scene}.json').read_text())
    table_id = report['table_completion']['table_id']
    new = ROOT / 'outputs' / args.table_run / scene / 'evaluation'
    if not (new / 'mesh_manifest.json').is_file():
        print(scene, 'no regenerated table')
        return
    generated = json.loads((new / 'mesh_manifest.json').read_text())['meshes']
    if len(generated) != 1:
        print(scene, 'expected one regenerated mesh, got', len(generated))
        return
    target = ROOT / 'outputs' / args.name / scene
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(base / 'evaluation', target / 'evaluation', copy_function=os.link,
                    ignore=shutil.ignore_patterns('reports'))
    shutil.copytree(base / PERCEPTION / 'objects', target / PERCEPTION / 'objects', copy_function=os.link)
    manifest = json.loads((target / 'evaluation/mesh_manifest.json').read_text())
    glb = target / 'evaluation' / f'meshes/obj_{table_id:03d}.glb'
    glb.unlink()
    shutil.copy2(new / generated[0]['glb_path'], glb)
    for entry in manifest['meshes']:
        if entry['instance_id'] == table_id:
            entry.update({k: generated[0][k] for k in ('bbox_dataset_world_m', 'vertices', 'faces')}, sha256=sha256(glb))
    (target / 'evaluation/mesh_manifest.json').unlink()
    (target / 'evaluation/mesh_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(scene, 'table', table_id, 'z', [round(v, 3) for v in (generated[0]['bbox_dataset_world_m'][0][2],
          generated[0]['bbox_dataset_world_m'][1][2])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'swap'])
    parser.add_argument('--source', default='percep_keep2', help='Completed perception run (prepare)')
    parser.add_argument('--floor-from', default='t2p_final3', help='track2_plus run whose reports hold the floor/table')
    parser.add_argument('--base', default='baseline', help='Algorithm whose scene the table is swapped into (swap)')
    parser.add_argument('--table-run', help='Fire3D algorithm holding the regenerated table (swap)')
    parser.add_argument('--name', help='New base algorithm (swap)')
    parser.add_argument('--split', default='val')
    parser.add_argument('--scenes', nargs='+')
    args = parser.parse_args()
    for scene in args.scenes or scene_ids(args.split):
        (prepare if args.action == 'prepare' else swap)(args, scene)


if __name__ == '__main__':
    main()
