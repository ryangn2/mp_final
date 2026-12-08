#!/usr/bin/env bash
# Rescued small objects on Val: Fire3D on the tracks only fuse_frac15 keeps, added to the baseline scenes, then the
# unchanged final3 post-processing and evaluation (t2p_rescue vs t2p_final3 differ only by the added objects).
set -euo pipefail
cd "$(dirname "$0")/../.."
source env/tools/.venv/bin/activate
export MPLBACKEND=Agg TABLETOP_GPU_LOCK=
python scripts/colab/rescue_tracks.py prepare --source fuse_frac15 --split val
ls -d outputs/rescue_runs/*/ 2>/dev/null | xargs -n 1 basename | xargs -P 3 -I{} sh -c "python scripts/baseline/run.py \
  --stages fire3d --fusion-run outputs/rescue_runs/{} --scene val/\$(echo {} | sed s/val_//) \
  --algorithm-name fire3d_rescue --output-root outputs > outputs/rescue_runs/{}.log 2>&1 \
  && echo FIRE3D_OK {} || echo FIRE3D_FAIL {}"
python scripts/colab/rescue_tracks.py add --rescued fire3d_rescue --name base_rescue --split val
python scripts/colab/run_variant.py --config configs/track2_plus/rescue.json --split val --jobs 4
echo RESCUE_DONE
