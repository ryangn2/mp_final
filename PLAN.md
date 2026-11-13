# Final Track 2 — code summary + 3-week improvement roadmap

## Context
CS498 Final Track 2: posed RGB video (192 frames, 512²) → separate, textured, world-space meshes per object, plus the table. Deadline **Dec 9, 2026**. This is an AI-assisted project: log real AI interactions in `ai_collaboration.jsonl`, which is graded under the report.

Baseline Val means (`configs/baseline_reference.json`):

| Metric | Weight | Val | Test |
|---|---:|---:|---:|
| matching | 20% | 0.43 | 0.23 |
| scene geometry | 20% | 0.57 | — |
| object geometry | 20% | 0.20 | — |
| scene appearance | 15% | 0.49 | — |
| object appearance | 15% | 0.16 | — |
| **collision-free** | 10% | **0.00** | — |
| benchmark | | 33.7 | 25.2 |

Full numeric credit needs 0.75 per metric on both Val and Test. Below 0.75, credit is linear.

The user develops on macOS. The campus Linux GPU will be ready by the end of week 1. Goals: week 2 = cheap wins; week 3 = experimental idea, then full Val, report and finishing touches.

## Code structure (summary)
- `scripts/student/`: supported CLIs.
  - `run_baseline.py`: perception, then reconstruction.
  - `run_method.py`: imports `methods.X:predict`, calls `predict(load_scene())`, then `export_scene()`.
  - Also: `evaluate.py`, `summarize_scores.py`, `export_kaggle.py`, `check_kaggle_submission.py`, `preview_outputs.py`, `validate_submission.py`, `package_submission.py`, `project_submission.py`.
- `src/track2_io.py`: input/output contract.
  - `RGBScene` exposes `rgb(i)` and `calibration` (K, camera_to_world_cv, etc.).
  - `export_scene` takes `{id: trimesh}` and writes GLBs. It keeps PBR textures and bakes vertex colors into a texture.
- `src/baselines/pipeline.py`: stage runner. Stages are geometry → proposals → fuse → (visualize ‖ fire3d).
  - `pi3x_fusion/geometry.py`: Pi3X RGB-D conditioned on the given poses. Metric scale comes from a Sim(3) fit to the camera centers.
  - `pi3x_fusion/proposals.py`: Florence-2 boxes and captions, then SAM2 masks.
  - `pi3x_fusion/fuse.py` + `consensus.py` + `instance_filter.py`:
    - masks are lifted to 3D;
    - frames are associated in order with Hungarian matching (several magic thresholds are hard-coded, `fuse.py:48-57`);
    - points are voxel-fused, then refined by multi-view consensus;
    - tracks must appear in ≥25% of frames, then 3D NMS runs at IoU 0.65.
    - Output: `objects/obj_NNN/points.npz`.
  - `fire3d_recon/*`: each object is generated inside a unit cube placed at its observed-points AABB, scaled by the max extent × 1.1 (`conditioning.py:14-22`). Uses DINOv3/AnyUp conditioning and a PBR bake.
    - Locked by `frozen.py` and `protocol.py` hash/assert checks.
  - `mesh_output.py`, `glb_budget.py`: GLB export and the 20 MB fit.
- `src/evaluation/`: local scorer, identical to Kaggle.
  - `portable_metric.py`: `match_instances`, `collision_free`, `evaluate_scene`.
  - `local_features.py`: 5 mm voxelization (`voxelize`).
- `configs/baselines/perception_v2.yaml` (JSON format) and `fire3d_recon.yaml`. `tests/` holds student checks.

### Key weaknesses found
1. **No table logic.** The table is just another Florence detection.
   - If it is missed or fragmented, no support object is matched, so `support_complete=False` and collision is 0 for that scene.
   - Its cloud has holes under objects (`make_owner`).
2. **No collision or floor handling anywhere.** Objects are generated independently, and the observed-only AABB means their bottoms often float above or sink into the table.
3. **No pose refinement.** Placement comes only from the observed-surface AABB: no yaw, no scale fit, no ICP.
4. **Matching generalizes poorly** (Val 0.43 → Test 0.23). The 25% track-fraction and 100-point minimums drop briefly seen or small objects. Matching recall also multiplies both object-level metrics.

## Architecture decision
Build an **unrestricted method package**, `methods/track2_plus/`, run through `run_method.py`. It wraps the unchanged baseline and adds post-processing:

- `predict(scene)` finds or creates the baseline intermediates for `scene.scene_uid`.
  - It runs `scripts/student/run_baseline.py` as a subprocess under a fixed `--algorithm-name` if they are missing.
  - It loads the fused points and the textured world meshes, using `baselines.mesh_output.load_textured_meshes` / `DATASET_FROM_GLTF`. Verify the axis convention on the first run.
  - It applies the post-processing modules below and returns `{id: trimesh}`.
- This leaves the Fire3D frozen profile untouched. Post-processing variants rerun in seconds to minutes per scene, without regenerating meshes.
- Each module is switched on by a flag in `code/final_config.json`, so every module has a clean on/off ablation.
- Fusion-threshold changes go through a new perception config plus `--reuse-stages-from`. The fuse stage has no signature lock, so `rgbd/` and `proposals/` are reused. Only Fire3D reruns.

## Week 1 (Nov 5–9): setup + baseline reproduction
1. On the campus GPU, run the README §1–3 steps in order:
   - `tools.sh`, then `pytest tests -q`, then download dev/val/test;
   - `perception.sh`, `reconstruction.sh`, `evaluation.sh`;
   - set `BLENDER_EXECUTABLE`.
2. Run the baseline on all 10 Val scenes and about 5 Dev scenes (about 2.5 GPU-hours). Then run `evaluate.py` and `summarize_scores.py`, and check against the reference means.
3. Start the **full Test baseline run** in the background (20 scenes, about 3 hours). Export, validate and **make the first Kaggle submission early**: there is only one upload per UTC day, and this proves the pipeline end to end.
4. **Diagnostics notebook/script.** `evaluation/analysis/diagnose.py` reads each `matching.json`/`metrics.json` and reports:
   - per scene, whether the table was matched and its IoU;
   - FN/FP counts;
   - collision witnesses: object–table versus object–object;
   - how far object bottoms are from the table top.
   This decides which week-2 item comes first.
5. Copy `examples/` into `submission/` and start logging AI collaboration from day 1.

## Week 2 (Nov 10–16): cheap wins (post-processing, reuses baseline meshes)
Order by the diagnostics. The expected default order is below.

1. **Table / support estimation** (`methods/track2_plus/support.py`)
   - Fit the dominant horizontal plane with RANSAC on the scene points. Use `scene_segmented.npz` or the lifted `rgbd/`, with the plane normal near +Z.
   - Take the table top extent as the plane inliers' 2D footprint (convex or oriented box).
   - If the baseline produced no table-like instance, **synthesize a table mesh**: a top slab, plus legs or a support extrusion down to an estimated floor if floor points are visible. Check against Dev GT AABBs whether the GT table box includes the legs; that drives IoU ≥ 0.25.
   - Texture it from projected RGB, e.g. the mean color or a projected top texture.
   - If several table fragments exist, merge them.
2. **Support snapping** (`snap.py`)
   - For each foreground object, translate it in Z so its lowest point sits on the table plane + ε (about 3 mm, above the 5 mm grid core rule).
   - Optionally extend the object box down to the plane, since hidden bottoms are missing.
   - Keep everything at or above `floor_z - 2mm`.
3. **Collision resolver** (`collide.py`)
   - Voxelize all meshes with the evaluator's own `evaluation.local_features.voxelize`.
   - Find overlaps with `portable_metric.collision_free`.
   - Iteratively push colliding pairs apart along the minimum-penetration XY direction, or apply a small uniform shrink about the centroid as a fallback. Stop when the check passes.
   - Using the exact metric code avoids guessing the rule.
4. **Instance filter tuning** (new perception config + `--reuse-stages-from`)
   - Sweep `minimum_track_fraction` (0.25 → 0.10/0.15), `minimum_instance_points`, and the NMS IoU on Dev.
   - Also drop tiny or degenerate extras and table fragments, which raise FP.
   - Select on Dev, confirm on Val.

Exit criterion: each module ablated on all 10 Val scenes (baseline vs. +module vs. all), with a table in `evaluation/analysis/`. Make a Kaggle submission of the best variant.

## Week 3 (Nov 17–23): experimental idea → freeze → report
**Novel-idea candidate (recommended): visibility-aware post-generation alignment.**
- Fit a similarity transform (uniform scale + translation + yaw) of each Fire3D mesh to its fused observed points.
  - Use a one-sided observed→mesh Chamfer with a robust loss, constrained by the support plane (the bottom stays on the table) and by non-collision.
- This targets object geometry (0.20) and AABB-IoU matching directly. It adds no new model and does not touch the frozen Fire3D.
- Controls: none / translation-only / +scale / +yaw, all on full Val.
- Fallback idea if alignment doesn't help: PCA-oriented conditioning boxes, which would need a new Fire3D profile.

Then:
- **Freeze** the final config, chosen by the highest 10-scene Val mean.
- Run Test, then:
  - `validate_submission`;
  - Val rehearsal with `export_kaggle` and `check_kaggle_submission`;
  - Test CSV upload, `kaggle_receipt`, `package_submission`.
- Evidence: choose 3 Dev, 3 Val and 3 Test scenes. Copy the report folders, plus `preview_outputs` for Test.
- Fill in `report.tex`: method, controlled ablations, failures and limitations, reproducibility, AI collaboration.

## Buffer (Nov 24 – Dec 9)
- HF dataset upload (private until hand-in, then public), commit-pinned SHA, `project_submission.py` for the course ZIP.
- Verify anonymous download.
- Spare daily Kaggle slots in case of reruns.

## Critical files
- New: `methods/track2_plus/{__init__,predict,support,snap,collide,align}.py`, `configs/track2_plus/*.json`, `evaluation/analysis/diagnose.py`.
- Reuse (read-only):
  - `src/track2_io.py` (`load_scene`, `export_scene`)
  - `src/baselines/mesh_output.py` (`load_textured_meshes`, axis constants)
  - `src/baselines/layout.py` (`OutputLayout`, intermediate paths)
  - `src/evaluation/local_features.py` (`voxelize`)
  - `src/evaluation/portable_metric.py` (`collision_free`, `bbox_iou`, `PROTOCOL`)
- Never edit `PROTOCOL`, the renderer settings or the frozen baseline files. New variants always get a new `--algorithm-name` / output root.

## Verification
- Unit level: `python -m pytest tests -q` still passes. A small test asserts that the collision resolver output has zero overlaps under `collision_free`, and that every object's min Z ≥ the table plane.
- Per change: `run_method.py --method methods.track2_plus:predict --scene dev_scene_000`, then `evaluate.py`, then open `index.html` to check the visuals.
- Selection: `summarize_scores.py --split val` on all 10 scenes for every ablation. Failures stay in the mean.
- Submission: `check_kaggle_submission.py` on Val before any Test upload, then `validate_submission.py --split test`.
