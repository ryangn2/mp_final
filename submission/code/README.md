# Final method `{FINAL}`: reproduction

`{FINAL}` builds on the unchanged course baseline (Pi3X + Florence-2/SAM2 perception, frozen Fire3D generation). It
adds a track rescue (a second fusion at a 15% track-frame threshold, Fire3D on the added tracks only) and a
post-processing package, `methods/track2_plus/` (entry point `methods.track2_plus:predict`), configured by
`final_config.json` (= `{CONFIG}`). No model was trained; `models/manifest.json` pins every checkpoint by URL and
SHA-256.

## Environment
Google Colab, NVIDIA L4 (24 GB) or A100 (40 GB). Set up the course environment as in the course README section 2
(`scripts/setup/{tools,perception,reconstruction,evaluation}.sh`, then both `prepare_models` modules, then
`data/download_data.py --split <split>`); a full build takes about 2.5 h on Colab, most of it compiling
flash-attn. Build flags: `TORCH_CUDA_ARCH_LIST="8.0;8.9" FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=4`. Python dependencies
are listed in `requirements.txt` and the setup scripts.

## Commands (repository root, `source env/tools/.venv/bin/activate`, `export MPLBACKEND=Agg`)
Shown for `val`; Test is identical with `test` (no evaluation step).

1. Baseline meshes (`baseline`; prunes depth maps after each scene):

       python scripts/colab/batch_baseline.py --split val --jobs 2

2. Depth maps for the floor estimate. The batch run prunes `rgbd/`, so re-run only the Pi3X geometry stage under
   `geom_val` / `geom_test` (`final_config.json` lists the depth sources in order):

       python scripts/baseline/run.py --config outputs/geom_val/perception_config.json --scene val/scene_000 \
           --algorithm-name geom_val --output-root outputs --stages geometry      # every scene

   (`perception_config.json` is `configs/baselines/perception_v2.yaml` with absolute `input_root` and `python`,
   as `scripts/student/run_baseline.py` writes it.)

3. Track rescue: fresh perception with intermediates kept, a second fusion at fraction 0.15, Fire3D on the added
   tracks only, then the added meshes appended to the baseline scenes as `base_rescue`:

       python scripts/baseline/run.py --scene val/scene_000 --algorithm-name percep_val --output-root outputs \
           --stages geometry proposals fuse                                       # every scene
       python scripts/colab/fuse_variant.py --name fuse_frac15 --source percep_val \
           --fusion '{"minimum_track_fraction": 0.15}' --split val
       python scripts/colab/rescue_tracks.py prepare --source fuse_frac15 --split val
       python scripts/baseline/run.py --stages fire3d --fusion-run outputs/rescue_runs/val_scene_000 \
           --scene val/scene_000 --algorithm-name fire3d_rescue --output-root outputs   # every rescued scene
       python scripts/colab/rescue_tracks.py add --rescued fire3d_rescue --name base_rescue --split val

4. Final method, evaluation and Val summary (resumable; 5-15 min per scene, mostly Blender evaluation):

       python scripts/colab/run_variant.py --config {CONFIG} --split val
       # writes outputs/{FINAL}/<scene>/... and outputs/{FINAL}/val_summary.json ({VAL})

5. Test export and packaging:

       python scripts/colab/run_variant.py --config {CONFIG} --split test
       python scripts/student/validate_submission.py --predictions outputs/{FINAL} --split test
       python scripts/student/export_kaggle.py --predictions outputs/{FINAL} --split test \
           --output outputs/kaggle/{FINAL}_test.csv --device cpu
       python scripts/student/package_submission.py --predictions outputs/{FINAL} --output outputs/test_results.zip
       python scripts/student/kaggle_receipt.py --csv outputs/kaggle/{FINAL}_test.csv --submission-id {SUB} \
           --output outputs/kaggle/{FINAL}_receipt.json

## Controlled variants and analyses
Each `configs/track2_plus/*.json` switches one module (see the report's ablation table) and runs with the same
`run_variant.py` command under its own name: `final2.json` (no nested removal), `final3.json` (no rescue),
`rescue.json`, `rescue_nonest.json`, `rescue_container.json`. The diagnostic scripts in `scripts/colab/`
(`nested_audit.py`, `audit_csv.py`, `rescue_fate.py`, `align_residuals.py`, `collision_causes.py`,
`held_out_support.py`, `miss_taxonomy.py`, `split_ceiling.py`, `test_defects.py`) produce the failure analysis;
`scripts/colab/stage_submission.py` assembles this hand-in.
