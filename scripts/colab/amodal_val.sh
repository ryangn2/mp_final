#!/usr/bin/env bash
# Idea C on Val: table-only Fire3D from the observed box (ctrl) and from the floor-anchored box (amodal), swapped
# into the baseline scenes, then the unchanged final3 post-processing and evaluation for both.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env/tools/.venv/bin/activate
export MPLBACKEND=Agg TABLETOP_GPU_LOCK=
python scripts/colab/amodal_table.py prepare --source percep_keep2 --floor-from t2p_final3 --split val
for variant in ctrl amodal; do
  ls -d outputs/amodal_runs/$variant/*/ | xargs -n 1 basename | xargs -P 3 -I{} sh -c "python scripts/baseline/run.py --stages fire3d \
    --fusion-run outputs/amodal_runs/$variant/{} --scene val/\$(echo {} | sed s/val_//) \
    --algorithm-name fire3d_t$variant --output-root outputs > outputs/amodal_runs/$variant/{}.log 2>&1 \
    && echo FIRE3D_OK $variant {} || echo FIRE3D_FAIL $variant {}"
  python scripts/colab/amodal_table.py swap --table-run fire3d_t$variant --name base_t$variant --split val
done
for variant in tctrl tamodal; do
  python scripts/colab/run_variant.py --config configs/track2_plus/$variant.json --split val --jobs 4
done
echo AMODAL_DONE
