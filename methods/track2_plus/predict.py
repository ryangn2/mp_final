"""Track 2 post-processing on cached baseline reconstructions.

The variant comes from the JSON file named by TRACK2_PLUS_CONFIG (default: configs/track2_plus/table_legs.json).
predict() reads the baseline GLBs and perception outputs for the scene, applies the enabled modules and returns
{instance_id: dataset-world Trimesh}. Every module writes what it did to a per-scene report.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from baselines.mesh_output import load_textured_meshes
from .clean import clean_meshes, repair_invalid
from .collide import place_objects
from .nested import drop_nested
from .support import complete_table, drop_floor_patches, find_table, ground_table

DEFAULT_CONFIG = ROOT / 'configs/track2_plus/table_legs.json'


def load_config():
    return json.loads(Path(os.environ.get('TRACK2_PLUS_CONFIG', DEFAULT_CONFIG)).read_text())


def predict(scene):
    cfg = load_config()
    outputs = ROOT / 'outputs'
    base = outputs / cfg['base_algorithm'] / scene.scene_uid
    loaded = load_textured_meshes(base / 'evaluation/mesh_manifest.json')
    entries = [entry for entry, _ in loaded]
    meshes = {entry['instance_id']: mesh for entry, mesh in loaded}
    report = {'config': cfg}
    if cfg.get('drop_floor', {}).get('enabled'):
        report['drop_floor'] = {}
        entries, meshes = drop_floor_patches(entries, meshes, cfg['drop_floor'], report['drop_floor'])
    if cfg.get('clean', {}).get('enabled'):
        report['clean_dropped_area'] = {}
        meshes = clean_meshes(meshes, cfg['clean'], report['clean_dropped_area'])
    if cfg['table_completion']['enabled']:
        rgbd = None
        depth = cfg.get('depth_algorithm')  # one name or a list (Val and Test reruns live in different roots)
        for algorithm in (depth if isinstance(depth, list) else [depth]) + [cfg['base_algorithm']]:
            folder = outputs / algorithm / scene.scene_uid / 'intermediates/perception/rgbd' if algorithm else None
            if folder is not None and folder.is_dir():
                rgbd = folder
                break
        report['table_completion'] = {'rgbd': str(rgbd) if rgbd else None}
        table_cfg = cfg['table_completion']
        if table_cfg.get('mode', 'legs') == 'ground':
            objects = base / 'intermediates/perception/objects'
            observed = {i: np.load(objects / f'obj_{i:03d}' / 'points.npz')['xyz'] for i in meshes
                        if (objects / f'obj_{i:03d}' / 'points.npz').is_file()}
            meshes = ground_table(entries, meshes, rgbd, observed, table_cfg, report['table_completion'])
        else:
            meshes = complete_table(entries, meshes, rgbd, table_cfg, report['table_completion'])
    placement = cfg.get('placement', {})
    if placement.get('enabled'):
        table = report.get('table_completion', {})
        floor = table.get('floor_estimate_m')
        report['placement'] = {}
        meshes = place_objects(meshes, table.get('table_id'), table.get('observed_top_m'),
                               placement['floor_fallback_m'] if floor is None else floor, placement, report['placement'])
    if cfg.get('clean', {}).get('repair_invalid'):
        repaired = {i: repair_invalid(mesh, cfg['clean']['max_components']) for i, mesh in meshes.items()}
        meshes = {i: mesh for i, (mesh, _) in repaired.items()}
        report['repaired_components'] = {i: n for i, (_, n) in repaired.items() if n}
    if cfg.get('drop_nested', {}).get('enabled'):
        table = report.get('table_completion', {}).get('table_id', find_table(entries, meshes))
        report['drop_nested'] = {}
        objects = base / 'intermediates/perception/objects'
        observed = {i: np.load(objects / f'obj_{i:03d}' / 'points.npz')['xyz'] for i in meshes
                    if (objects / f'obj_{i:03d}' / 'points.npz').is_file()}
        meshes = drop_nested(meshes, table, cfg['drop_nested'], report['drop_nested'], observed)
    destination = outputs / cfg['name'] / 'reports'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f'{scene.scene_uid}.json').write_text(json.dumps(report, indent=2, default=float) + '\n')
    return meshes
