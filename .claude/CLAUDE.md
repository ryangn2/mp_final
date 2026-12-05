# mp_final: notes for Claude

CS498 Track 2: posed RGB video → complete, textured, instance-separated 3D scene. `README.md` covers the workflow and
`final_track2_handout.pdf` is authoritative. The user develops on macOS and runs GPU work on Google Colab through
the `colab-mcp` server (`.mcp.json`), billed to paid compute units on their Gmail account.

`PLAN.md` holds the roadmap, current status and phase schedule; update its Status section when milestones land.
Log real AI-assisted decisions in `submission/ai_collaboration.jsonl` (graded). Record only what the user actually
decided, and mark anything unconfirmed as such.

## Colab runtime
- **L4** is the default. An A100 40 GB (12 vCPU, 83 GB RAM) was *not* faster for the baseline: Test scenes took 25–32
  min each at `--jobs 2` on 2026-12-03, similar to L4, because of the GPU lock (see below). Use it only when no L4 is
  available. Do not use T4 (FlashAttention-2 needs
  sm_80+), G4/Blackwell (torch 2.5.1/cu121 and flash-attn 2.7.3 have no sm_120 kernels) or TPUs (the stack is CUDA-only).
- Measured on L4: baseline `dev_scene_000` 14m15s with peak GPU ≈5.9 GB; `evaluate.py` ≈5 min on CPU; benchmark
  54.94 (Dev reference mean 45.45). Scenes with large objects take longer: Fire3D's CPU remesh of a 12.5M-face mesh
  pushed `val_scene_001` to 36 min.
- Batch runs: `scripts/colab/batch_baseline.py --split <split> [--jobs 2]` is resumable, overlaps Blender evaluation
  with the next scene, writes `outputs/<alg>/batch_<split>.jsonl` and prunes intermediates.
- **Throughput is limited by `TABLETOP_GPU_LOCK`, not by the GPU or CPU.** `batch_baseline.py` sets the lock. Perception
  geometry/proposals and all of Fire3D's GPU sections (`fps_planning`, `dino_fusion`, `geometry_flows`,
  `pbr_flows_and_bake`) take it, so GPU work runs one process at a time and `--jobs N` cannot help. Work inside the
  lock is mostly single-threaded Python: GPU ≈30% busy, one core at 100%.
- Setting `TABLETOP_GPU_LOCK=` (empty) disables the lock. On 2026-12-03 on the A100, extra unlocked lanes ran scenes in
  13–22 min alongside the locked batch, raising throughput from ~5 to ~8+ scenes/h. Four or five lanes kept the GPU at
  88–100% with ≤13.3 GB used. Next time, run the whole batch unlocked at `--jobs 4`. Still unchecked: whether
  unlocked outputs are identical to locked ones.
- Per-scene stage timings are in `<scene>/evaluation/reports/inference_timings.json`.
- Disk is 113 GB, with ~30 GB free after full setup (`cache/` weights alone are 54 GB). A finished scene is ≈1.4–2 GB,
  of which `intermediates/reconstruction` is ≈1.5 GB; after pruning, ≈0.24 GB per scene remains.
- The runtime bills hourly even when idle; remind the user to disconnect when work is done.

## Bootstrap: `startup.sh` (repo root, untracked)
- Restores `env/`, `third_party/` and the uv-managed Python from the build cache, then re-downloads checksum-verified
  weights. Otherwise it does the full build: ~2.5 h, of which flash-attn's 84 sm_80 kernels take ~1.5 h.
- The build cache is the **private HF dataset `RNg-ML/mp_final-colab-cache`**: 3 pigz tar parts, 12.3 GB, uploaded
  2026-11-16 from the working L4 build. It needs the `HF_TOKEN` Colab secret (fine-grained, write). `--save` re-packs and
  re-uploads it after any environment change. It is a private cache, never the course results repo.
- Drive (`CACHE_REPO=` plus a mounted Drive) is the fallback. `drive.mount` failed with "credential propagation was
  unsuccessful" in the user's Firefox even with third-party cookies allowed.
- Restore onto a fresh L4 was verified on 2026-11-19: ≈15 min to a working stack (HF cache ≈1 min, extraction, then
  ≈10 min of weight downloads).
- The HF CDN drops the 1.2 GB Test zip mid-transfer (`download_data.py` failed its checksum twice; curl hit HTTP/2
  INTERNAL_ERROR). `startup.sh` now pre-fetches archives with `curl --http1.1 -C -` in a retry loop.
- After a page reload, Colab secrets can need **Notebook access** re-enabled (`userdata.get` times out otherwise).
  The VM disk survives page reloads and session restarts; only "Disconnect and delete runtime" or recycling wipes it.
- Build env vars: `TORCH_CUDA_ARCH_LIST="8.0;8.9" FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=4`. Colab needs
  `python3.X-venv` (its ensurepip is a stub) and Miniforge at `/opt/miniforge` (no conda preinstalled).

## Driving Colab via colab-mcp
- Call `open_colab_browser_connection` first; the cell tools appear after that.
- `run_code_cell` aborts after 30 s without output. Run longer work as a background job and poll with short cells:
  ```python
  def bg(name, cmd, cwd='/content/mp_final'):  # log ends with "__EXIT <code>"
      log = f'/content/logs/{name}.log'
      subprocess.Popen(['bash', '-lc', f'export MPLBACKEND=Agg; ( {cmd} ) > {log} 2>&1; echo "__EXIT $?" >> {log}'],
                       cwd=cwd, start_new_session=True)
  ```
- Colab's kernel exports `MPLBACKEND=module://matplotlib_inline.backend_inline`. Subprocesses must use `Agg`, or the
  perception `visualize` stage crashes, which marks the whole baseline run failed even though Fire3D finishes.
- Do not put a heredoc inside `bg()`: its terminator lands on the line with the wrapper's closing `)`, bash fails to
  parse, and no log is created. Write a script file and run that instead.
- Outputs backup: private HF dataset `RNg-ML/mp_final-outputs`, mirroring `outputs/` (pruned scenes plus Kaggle
  rehearsal). Restore it with `snapshot_download(..., local_dir='/content/mp_final')` before resuming a batch.
  Run HF helpers with the kernel's `/usr/bin/python3`, not `python3` after `source env/tools/.venv/bin/activate`;
  the tools venv has no `huggingface_hub`. This killed the chained Val→Test script on 2026-11-20.
  Back up during long batches, not only at the end: the L4 VM was recycled mid-Test and lost two finished scenes. A
  `/content/periodic_backup.py` loop now uploads every 40 min, skipping bulky intermediates.
- Never kill `startup.sh` mid-run: an interrupted `apt-get` left Colab's system Python 3.13 half-upgraded
  (`dpkg was interrupted`). Fix it with `apt-get install --reinstall libpython3.13-stdlib; apt-get -f install -y`.
  Guard launch cells against double runs (check `pgrep` first), and delete one-shot launch cells after use.
- Switching the runtime type in the dialog does not swap a running VM. Use "Disconnect and delete runtime", then
  Connect. Verify the GPU with `nvidia-smi` before launching anything: the T4 cannot run this stack.
- `%%bash` output appears only when the cell ends. In `!` commands, `pkill -f "pat"` kills its own shell; bracket the
  first character (`"[n]vidia-smi"`).
- GitHub auth: Colab secret `GH_TOKEN` → kernel env var → git credential helper. Never put the token in URLs, files or
  cell output.

## Repo gotchas
- `tests/test_release_layout.py::test_clean_student_root_and_media_preflight` requires the repo root to hold only the
  five handout files, so it fails while `PLAN.md`/`startup.sh` sit there. This is known and ignored for now. Keep new
  notes out of the root (this file lives in `.claude/` for that reason).
- Use a new `--algorithm-name` per changed configuration; the frozen Fire3D profile is protected by protocol assertions.
