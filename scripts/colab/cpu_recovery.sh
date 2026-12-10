#!/usr/bin/env bash
# Rebuild on a CPU runtime what the hand-in needs but the HF outputs backup lacks (the backup skips visualizations,
# previews and Dev runs), then stage the t2p_rescue version. Idempotent; every product is backed up to HF.
# Run after `CPU_ONLY=1 DATA_SPLITS="dev val test" bash /content/startup.sh`, with HF_TOKEN set:
#   bash scripts/colab/cpu_recovery.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source env/tools/.venv/bin/activate
export MPLBACKEND=Agg BLENDER_EXECUTABLE=$PWD/env/blender/blender-4.2.0-linux-x64/blender
DEV="000 001 002" VAL="002 005 008" TEST="000 013 019"
backup() {  # backup <folder under outputs/> [glob ...]
  /usr/bin/python3 - "$@" <<'EOF'
import sys
from huggingface_hub import HfApi
folder, patterns = sys.argv[1], sys.argv[2:] or None
HfApi().upload_folder(repo_id='RNg-ML/mp_final-outputs', repo_type='dataset', folder_path=f'outputs/{folder}',
                      path_in_repo=f'outputs/{folder}', allow_patterns=patterns, commit_message=f'CPU recovery: {folder}')
print('BACKED UP', folder, flush=True)
EOF
}

echo "== restore outputs"
/usr/bin/python3 - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download('RNg-ML/mp_final-outputs', repo_type='dataset', local_dir='.', max_workers=32, allow_patterns=[
    'outputs/baseline/dev_scene_00[012]/*', 'outputs/t2p_rescue/*', 'outputs/t2p_rescue_container/*',
    'outputs/kaggle/t2p_rescue*', 'outputs/diagnostics/*'])
print('RESTORED')
EOF

echo "== Dev: no rescued tracks on dev 000-002, so base_rescue is the baseline (depth linked for table grounding)"
for s in $DEV; do
  [ -f outputs/base_rescue/dev_scene_$s/evaluation/mesh_manifest.json ] || \
    python scripts/colab/rescue_tracks.py add --rescued fire3d_rescue --name base_rescue --split dev --scenes dev_scene_$s
  mkdir -p outputs/base_rescue/dev_scene_$s/intermediates/perception
  ln -sfn "$PWD/outputs/baseline/dev_scene_$s/intermediates/perception/rgbd" \
    outputs/base_rescue/dev_scene_$s/intermediates/perception/rgbd
done
for c in rescue rescue_container; do
  python scripts/colab/run_variant.py --config configs/track2_plus/$c.json --split dev \
    --scenes dev_scene_000 dev_scene_001 dev_scene_002 --jobs 3
done
backup t2p_rescue 'dev_scene_*/**'
backup t2p_rescue_container 'dev_scene_*/**'

echo "== Val evidence scenes: re-evaluate where the restored report lacks its visualizations"
for v in t2p_rescue t2p_rescue_container; do
  for s in $VAL; do
    d=outputs/$v/val_scene_$s/evaluation/reports/evaluation
    if [ ! -d "$d/default/visualizations" ]; then
      [ -d "$d/default_noviz" ] || mv "$d/default" "$d/default_noviz"
      python scripts/student/evaluate.py --manifest outputs/$v/val_scene_$s/evaluation/mesh_manifest.json
      python - "$d" <<'EOF'
import json, sys
new, old = (json.load(open(f'{sys.argv[1]}/{n}/metrics.json'))['final_score'] for n in ('default', 'default_noviz'))
assert abs(new - old) < 1e-9, f'score changed on re-evaluation: {old} -> {new}'
print('re-evaluated', sys.argv[1], new)
EOF
    fi
  done
  backup $v 'val_scene_00[258]/evaluation/reports/evaluation/default/**'
done

echo "== Test previews"
for v in t2p_rescue t2p_rescue_container; do
  for s in $TEST; do
    [ -d outputs/$v/test_scene_$s/evaluation/prediction_preview ] || \
      python scripts/student/preview_outputs.py --manifest outputs/$v/test_scene_$s/evaluation/mesh_manifest.json
  done
  backup $v 'test_scene_*/evaluation/prediction_preview/**'
done

echo "== stage t2p_rescue"
bash scripts/colab/handin.sh t2p_rescue configs/track2_plus/rescue.json 59589714 25.69389
backup handin 't2p_rescue/**'
echo CPU_RECOVERY_DONE
