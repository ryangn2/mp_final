#!/usr/bin/env bash
# Colab bootstrap for mp_final on an L4 (default) or A100 runtime.
#
# In a Colab cell (secrets need "Notebook access" enabled in the Secrets panel):
#   from google.colab import userdata; import os
#   os.environ['GH_TOKEN'] = userdata.get('GH_TOKEN')
#   os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')   # build cache lives in a private HF dataset
#   !bash /content/startup.sh          # restore build from the cache if present, else full build (~2.5 h)
#   !bash /content/startup.sh --save   # after a full build: upload the built envs to the cache (~25 GB raw)
#   CPU_ONLY=1 bash /content/startup.sh  # CPU runtime: tools/evaluation/Blender only (post-processing, evaluation, packaging)
# To use Google Drive instead, mount it and run with CACHE_REPO= (empty) so $ARCHIVE is used.
#
# The full build outlives colab-mcp's 30 s call limit; launch it with nohup and poll the log.
set -euo pipefail

REPO_URL=https://github.com/ryangn2/mp_final.git
REPO_DIR=${REPO_DIR:-/content/mp_final}
CACHE_REPO=${CACHE_REPO-RNg-ML/mp_final-colab-cache}
PARTS_DIR=/content/build_cache
ARCHIVE=${ARCHIVE:-/content/drive/MyDrive/mp_final_colab/build_env.tar.gz}
DATA_SPLITS=${DATA_SPLITS:-dev val test}
CONDA_ROOT=/opt/miniforge
UV_PYTHON_DIR=/root/.local/share/uv/python
CPU_ONLY=${CPU_ONLY:-}

# Colab's kernel exports an inline matplotlib backend that subprocesses cannot load.
export MPLBACKEND=Agg
# Build native extensions once for A100 (sm_80) and L4 (sm_89); flash-attn's sm_80 kernels run on both.
export TORCH_CUDA_ARCH_LIST="8.0;8.9" FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=${MAX_JOBS:-4}

# Weights in cache/ are re-downloaded and checksum-verified on restore, so only slow-to-build parts are kept.
# The uv-managed Python lives outside the repo but every venv links to it.
pack_envs() {
  tar -C / -cf - "${REPO_DIR#/}/env" "${REPO_DIR#/}/third_party" "${UV_PYTHON_DIR#/}" | pigz
}

have_archive() {
  if [[ -n "$CACHE_REPO" ]]; then
    [[ -n "${HF_TOKEN:-}" ]] || { echo "WARN: HF_TOKEN unset, cannot read private $CACHE_REPO" >&2; return 1; }
    python3 - "$CACHE_REPO" <<'EOF'
import sys
from huggingface_hub import HfApi
try:
    files = HfApi().list_repo_files(sys.argv[1], repo_type='dataset')
except Exception:
    sys.exit(1)
sys.exit(0 if any(f.startswith('build_env.tar.gz.part-') for f in files) else 1)
EOF
  else
    [[ -f "$ARCHIVE" ]]
  fi
}

save_archive() {
  if [[ -n "$CACHE_REPO" ]]; then
    : "${HF_TOKEN:?Set HF_TOKEN from Colab Secrets first (see header)}"
    # 4 GB parts keep upload_large_folder resumable if the runtime drops mid-upload.
    rm -rf "$PARTS_DIR" && mkdir -p "$PARTS_DIR"
    pack_envs | split -b 4G -d - "$PARTS_DIR/build_env.tar.gz.part-"
    du -sh "$PARTS_DIR"
    python3 - "$CACHE_REPO" "$PARTS_DIR" <<'EOF'
import sys
from huggingface_hub import HfApi
repo, folder = sys.argv[1:]
api = HfApi()
api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
api.upload_large_folder(repo_id=repo, repo_type='dataset', folder_path=folder)
print('UPLOADED', repo, api.list_repo_files(repo, repo_type='dataset'))
EOF
    rm -rf "$PARTS_DIR"
  else
    [[ -d /content/drive/MyDrive ]] || { echo "Mount Google Drive first (see header)" >&2; exit 1; }
    mkdir -p "$(dirname "$ARCHIVE")"
    pack_envs > "$ARCHIVE.partial"
    mv "$ARCHIVE.partial" "$ARCHIVE"
    ls -lh "$ARCHIVE"
  fi
}

restore_archive() {
  if [[ -n "$CACHE_REPO" ]]; then
    python3 - "$CACHE_REPO" "$PARTS_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type='dataset', local_dir=sys.argv[2],
                  allow_patterns=['build_env.tar.gz.part-*'])
EOF
    if [[ -n "$CPU_ONLY" ]]; then  # skip the GPU environments (perception, Fire3D)
      # evaluation.sh below installs Blender and the evaluation env if they are missing.
      cat "$PARTS_DIR"/build_env.tar.gz.part-* | pigz -dc | tar -C / -xf - --wildcards \
        "${REPO_DIR#/}/env/tools/*" "${UV_PYTHON_DIR#/}/*"
    else
      cat "$PARTS_DIR"/build_env.tar.gz.part-* | pigz -dc | tar -C / -xf -
    fi
    rm -rf "$PARTS_DIR"
  else
    pigz -dc "$ARCHIVE" | tar -C / -xf -
  fi
}

# --- Repository -------------------------------------------------------------
: "${GH_TOKEN:?Set GH_TOKEN from Colab Secrets first (see header)}"
git config --global credential.helper '!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f'
git config --global user.name "ryangn2"
git config --global user.email "ryangn2@illinois.edu"
if [[ -d "$REPO_DIR/.git" ]]; then
  git -C "$REPO_DIR" pull --ff-only || echo "WARN: git pull skipped (local changes or diverged)"
else
  git clone -q "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

if [[ "${1:-}" == "--save" ]]; then
  save_archive
  exit 0
fi

if [[ -z "$CPU_ONLY" ]]; then
  nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader \
    || { echo "No GPU attached: switch the runtime to L4 or A100 (or set CPU_ONLY=1)" >&2; exit 1; }
fi

# --- System packages --------------------------------------------------------
# Colab's Python ships a stub ensurepip, so venv creation fails without this package.
PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
dpkg -s "python${PYV}-venv" >/dev/null 2>&1 \
  || { apt-get -qq update >/dev/null; apt-get -qq install -y "python${PYV}-venv" ffmpeg pigz >/dev/null; }

# --- Environments: restore or build ----------------------------------------
if [[ -n "$CPU_ONLY" ]]; then
  if [[ ! -x env/tools/.venv/bin/python ]]; then
    have_archive || { echo "CPU_ONLY needs the build cache" >&2; exit 1; }
    echo "Restoring the CPU environments from ${CACHE_REPO:-$ARCHIVE}"
    restore_archive
  fi
elif [[ ! -x env/fire3d/.conda/bin/python ]] && have_archive; then
  echo "Restoring built environments from ${CACHE_REPO:-$ARCHIVE}"
  restore_archive
  source env/tools/.venv/bin/activate
  # Weights are not archived; both scripts skip what exists and verify checksums.
  PYTHONPATH="$PWD/src" env/baseline_2d/.venv/bin/python -m baselines.pi3x_fusion.prepare_models
  (source env/fire3d/activate.sh && PYTHONPATH="$PWD/src" HF_HUB_DISABLE_XET=1 \
    "$CONDA_PREFIX/bin/python" -m baselines.fire3d_recon.prepare_models)
elif [[ ! -x env/fire3d/.conda/bin/python ]]; then
  echo "No build cache at ${CACHE_REPO:-$ARCHIVE}: full build (~2.5 h, flash-attn compile dominates)"
  if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
    curl -fsSL -o /tmp/miniforge.sh \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash /tmp/miniforge.sh -b -p "$CONDA_ROOT" && rm /tmp/miniforge.sh
  fi
  export PATH="$CONDA_ROOT/bin:$PATH"
  bash scripts/setup/tools.sh
  source env/tools/.venv/bin/activate
  bash scripts/setup/perception.sh
  bash scripts/setup/reconstruction.sh
  # Reclaim build caches; the disk is ~113 GB and the setup budget is ~120 GiB.
  conda clean -a -y -q >/dev/null; rm -rf env/fire3d/.conda/pkgs /root/.cache/uv /root/.cache/pip
  echo "Build done. Run 'bash startup.sh --save' to cache it and skip this next time."
else
  echo "Environments already present; skipping build"
fi

source env/tools/.venv/bin/activate
bash scripts/setup/evaluation.sh
# The HF CDN drops long HTTP/2 transfers (the 1.2 GB Test zip failed every time via urllib), so fetch
# with resumable HTTP/1.1 first; download_data.py reuses a cached archive whose checksum matches.
fetch_archives() {
  python - "$1" <<'EOF' | while read -r name size url; do
import json, sys
for r in json.load(open('data/dataset_manifest.json'))['archives']:
    if r['split'] == sys.argv[1]:
        print(r['filename'], r['bytes'], r['url'])
EOF
    mkdir -p data/downloads
    for attempt in $(seq 1 20); do
      [[ "$(stat -c %s "data/downloads/$name" 2>/dev/null || echo 0)" == "$size" ]] && break
      curl -fsSL --http1.1 -C - -o "data/downloads/$name" "$url" || echo "WARN: $name attempt $attempt interrupted"
    done
  done
}
declare -A SCENE_COUNT=([dev]=30 [val]=10 [test]=20)
for split in $DATA_SPLITS; do
  # The zips are deleted below, so skip splits already extracted rather than re-download them.
  [[ "$(ls -d data/scenes/"$split"/scene_* 2>/dev/null | wc -l)" == "${SCENE_COUNT[$split]}" ]] && continue
  fetch_archives "$split"
  python data/download_data.py --split "$split"
done
# Extracted scenes are what the tools read; the zips only cost disk.
rm -rf data/downloads

# --- Verify -----------------------------------------------------------------
if [[ -n "$CPU_ONLY" ]]; then
  python -c "import numpy, trimesh; print('tools env ok')"
  echo "READY (CPU). export BLENDER_EXECUTABLE=$PWD/env/blender/blender-4.2.0-linux-x64/blender"
  exit 0
fi
env/baseline_2d/.venv/bin/python -c \
  "import torch; assert torch.cuda.is_available(); print('perception torch', torch.__version__, 'cuda ok')"
(source env/fire3d/activate.sh && "$CONDA_PREFIX/bin/python" - <<'EOF'
import torch, nvdiffrast.torch as dr
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 8, 64, device='cuda', dtype=torch.bfloat16)
flash_attn_func(q, q, q); dr.RasterizeCudaContext()
print('fire3d torch', torch.__version__, 'flash-attn + nvdiffrast ok on', torch.cuda.get_device_name(0))
EOF
)
python scripts/student/run_baseline.py --scene dev_scene_000 --check
df -h / | tail -1
echo "READY. export BLENDER_EXECUTABLE=$PWD/env/blender/blender-4.2.0-linux-x64/blender"
