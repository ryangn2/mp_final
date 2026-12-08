# Final method `t2p_final3`: reproduction

`t2p_final3` post-processes the unchanged course baseline (Pi3X + Florence-2/SAM2 perception, frozen Fire3D
generation). Its code is `methods/track2_plus/` (entry point `methods.track2_plus:predict`), configured by
`final_config.json` (= `configs/track2_plus/final3.json`). No model was trained; `models/manifest.json` pins every
checkpoint by URL and SHA-256.

## Environment
Google Colab, NVIDIA L4 (24 GB). Set up the course environment as in the course README section 2
(`scripts/setup/{tools,perception,reconstruction,evaluation}.sh`, then both `prepare_models` modules, then
`data/download_data.py --split <split>`); a full build takes about 2.5 h on Colab, most of it compiling
flash-attn. Build flags: `TORCH_CUDA_ARCH_LIST="8.0;8.9" FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=4`. Python dependencies
are listed in `requirements.txt` and the setup scripts.

## Commands (repository root, `source env/tools/.venv/bin/activate`, `export MPLBACKEND=Agg`)
1. Baseline meshes for a split (`baseline`; prunes depth maps after each scene):

       python scripts/colab/batch_baseline.py --split val --jobs 2
       python scripts/colab/batch_baseline.py --split test --jobs 2

2. Depth maps for the floor estimate. The batch run prunes `rgbd/`, so re-run only the Pi3X geometry stage under
   `geom_val` / `geom_test` (same input, same model; `final_config.json` lists the depth sources in order and falls
   back to the baseline's own `rgbd/` if it was kept):

       python scripts/baseline/run.py --config outputs/geom_val/perception_config.json --scene val/scene_000 \
           --algorithm-name geom_val --output-root outputs --stages geometry      # every scene; test -> geom_test

   (`perception_config.json` is `configs/baselines/perception_v2.yaml` with absolute `input_root` and `python`,
   as `scripts/student/run_baseline.py` writes it.)

3. Final method, evaluation and Val summary (resumable; about 5 min per scene, mostly Blender evaluation):

       python scripts/colab/run_variant.py --config configs/track2_plus/final3.json --split val
       # writes outputs/t2p_final3/<scene>/... and outputs/t2p_final3/val_summary.json (40.057)

4. Test export and packaging:

       python scripts/colab/run_variant.py --config configs/track2_plus/final3.json --split test
       python scripts/student/validate_submission.py --predictions outputs/t2p_final3 --split test
       python scripts/student/export_kaggle.py --predictions outputs/t2p_final3 --split test \
           --output outputs/kaggle/t2p_final3_test.csv --device cpu
       python scripts/student/package_submission.py --predictions outputs/t2p_final3 --output outputs/test_results.zip
       python scripts/student/kaggle_receipt.py --csv outputs/kaggle/t2p_final3_test.csv --submission-id 59511990 \
           --output outputs/kaggle/t2p_final3_receipt.json

## Controlled variants and analyses
Each `configs/track2_plus/*.json` switches one module (see the report's ablation table) and runs with the same
`run_variant.py` command under its own name. `final2.json` is `final3.json` without nested-prediction removal.
`scripts/colab/nested_audit.py` (census of nested prediction pairs) and `scripts/colab/audit_csv.py` (CSV collision
audit) produce the failure analysis; `scripts/colab/stage_submission.py` assembles this hand-in.
