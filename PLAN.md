# Final Track 2 — code summary + improvement roadmap

## Context
CS498 Final Track 2: posed RGB video (192 frames, 512²) → separate, textured, world-space meshes per object, plus the table. Deadline **Dec 9, 2026, 23:59 America/Chicago** (Dec 10 05:59 UTC). This is an AI-assisted project: log real AI interactions in `submission/ai_collaboration.jsonl`, which is graded under the report.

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

Test benchmark 25.2 is the reference. Our own baseline upload scored **25.16264 on Kaggle** (2026-12-05).

Full numeric credit needs 0.75 per metric on both Val and Test. Below 0.75, credit is linear.

The user develops on macOS. GPU work runs on **Google Colab (A100 now, L4 before)** through the `colab-mcp` server; see `.claude/CLAUDE.md` for runtime choice, bootstrap and gotchas.

## Hand-in (2026-12-09)
- **Two versions** (student decision): `t2p_rescue` (Kaggle 59589714, 25.69389) packaged now, and
  `t2p_rescue_container` (Val 41.697) packaged after its upload. Which one is final is the student's call after the
  container score. Evidence scenes: Dev 000/001/002, Val 002/005/008, Test 000/013/019.
- **Scheduled Kaggle upload of `t2p_rescue_container`:** GitHub Actions workflow `.github/workflows/kaggle_submit.yml`
  on `main`, cron 00:07/00:41/02:23/04:23 UTC Dec 10. It downloads the CSV from the private release
  `kaggle-t2p-rescue-container`, checks its SHA-256 and submits at most once, never after 05:59 UTC or into a used
  daily slot. Secret `KAGGLE_API_TOKEN` was set from the Colab secret. Kaggle allows 1 submission per UTC day; the
  deadline is 2026-12-10 05:59 UTC. Pushed to `main` (94265a5); CSV release asset uploaded (136,363,735 B, SHA-256
  `f6c05bd5…4616`). Dry run 48261847907 passed (hash OK, Kaggle auth OK, refused the used Dec 9 slot as designed).
  Check the run after 00:07 UTC with `gh run list -R ryangn2/mp_final --workflow kaggle_submit.yml`.
- **Kaggle `t2p_rescue_container` (2026-12-10 00:29 UTC): public 28.09532**, ID **59626818** (workflow run
  48440075365, triggered by hand at 00:28 UTC because the 00:07 cron had not started). Best Test score of all entries.
- **Final hand-in: `t2p_rescue_container`** (student decision, Dec 10). Built on the L4 after the A100 VM was lost
  (`scripts/colab/cpu_recovery.sh`, then `handin.sh`), all on 2026-12-10 UTC:
  - Its Val evidence scenes came back from the HF backup with visualization pages but only 12 render PNGs each, so
    the first `results.zip` had 90 broken image links. Re-evaluated Val 002/005/008 (scores unchanged: 47.19, 54.39,
    36.35) and restaged: 0 warnings.
  - `results.zip` (622,922,167 B, SHA-256 `a9a3f359…e38a`) is in `RNg-ML/cs498-track2-results` at commit
    `91363a60f8f5002aff586d5b9c4cf6150300b376`; the dataset is **public**, and an anonymous download of that revision
    matched the hash.
  - Report: `submission/report_t2p_rescue_container.pdf` (f177065, code commit 3a136636).
  - Course ZIP `outputs/handin/ryangn2_track2.zip` (1,647,530 B, SHA-256 `734886bf…dcd6`, 145 entries) is also in the
    private `RNg-ML/mp_final-outputs` backup.
  - Left to the student: select 59626818 as final on Kaggle, upload the course ZIP before 23:59 CST, disconnect.
- **Credential exposure (Dec 9 ≈08:31 UTC):** a curl timeout traceback printed the GitHub token in a Colab cell output
  (cleared within a minute). Rotate the GitHub token and update the `GH_TOKEN` Colab secret (done by the student, Dec 9).
- **Dev 000–002 have no rescued tracks**, so on Dev `t2p_rescue` reduces to the `t2p_final3` post-processing.
- **Pipeline:** `scripts/colab/handin.sh <method> <config> <submission id> <score>` (Test previews, Test ZIP,
  receipt, staging, `results.zip`), then `scripts/colab/report_values.py` + latexmk for the report version, then
  `project_submission.py` for the course ZIP. HF results dataset: `RNg-ML/cs498-track2-results` (private until
  hand-in, then public and ungated).
- `tests/test_release_layout.py::test_clean_student_root_and_media_preflight` cannot pass in this repo: the tracked
  `.gitignore` and `.mcp.json` sit in the root too, so moving `PLAN.md` alone would not help.

## Status (2026-12-08)
- **Done:**
  - Colab environment fully built: perception, Fire3D reconstruction (flash-attn 2.7.3, nvdiffrast, spconv, …) and Blender evaluation.
  - Build cache uploaded to the private HF dataset `RNg-ML/mp_final-colab-cache` (12.3 GB). `startup.sh` restores from it; restore onto a fresh VM takes ≈15 min.
  - **Baseline reproduced on `dev_scene_000`:**

    | | dev_scene_000 (L4) | Dev reference mean |
    |---|---:|---:|
    | matching | 0.80 | 0.66 |
    | scene geometry | 0.72 | 0.59 |
    | object geometry | 0.51 | 0.38 |
    | scene appearance | 0.54 | 0.52 |
    | object appearance | 0.41 | 0.32 |
    | collision-free | 0.00 | 0.01 |
    | **benchmark** | **54.94** | 45.45 |

  - **Val baseline (2026-11-20): benchmark mean 33.67 over 10/10 scenes**, matching the 33.7 reference.
    Per scene: 000 28.77, 001 22.57, 002 37.85, 003 32.98, 004 45.87, 005 38.78, 006 34.54, 007 34.84, 008 29.92,
    009 30.53. Component means: matching 0.430, scene geometry 0.572, object geometry 0.197, scene appearance 0.487,
    object appearance 0.159, collision-free 0.00 (zero on every scene, a clear target for improvement).
    `outputs/baseline/val_summary.json` holds the full summary.
  - **Test baseline (2026-12-03, A100): 20/20 scenes inferred and VALID.**
  - **Kaggle baseline upload (2026-12-05): 25.16264.** CSV `outputs/kaggle/baseline_test.csv` (in the HF backup):
    149,729,918 bytes, SHA-256 `24ab17f5e5a6fd225b8939525a56120b85ba782617ced89e258a2473e4419c58`, 40,960 rows.
  - Kaggle rehearsal on `val_scene_000` passed: `check_kaggle_submission` reports FORMAT OK, and its score equals
    `evaluate.py` exactly.
  - Outputs (pruned) are backed up to the private HF dataset `RNg-ML/mp_final-outputs` under `outputs/`.
- **Kaggle baseline submission ID: 59406932** (from the student, 2026-12-05). The `KAGGLE_API_TOKEN` Colab secret
  lets `kaggle competitions submissions -c cs498-fall-2026-track2-reconstruction` list submissions on the VM; never
  print the token. The baseline receipt goes to `outputs/kaggle/baseline_receipt.json`, **not**
  `submission/kaggle_receipt.json`, which is reserved for the final selected entry.
- **Val diagnostics (2026-12-05)**, from the backed-up baseline reports and GT/pred feature bounds:
  - 74 foreground GT objects: **25 matched, 25 overlapped by a prediction at IoU 0.05–0.25, 24 with no overlapping
    prediction** (small: median 6.7 cm max extent). Only 51 tracks survive the 48-frame rule (≈17 of them table
    pieces), so ~34 foreground predictions exist for 74 objects.
  - **Table:** the GT table object includes its legs (box z 0 → 0.72 m; ≈18% of its surface points lie below 0.6 m).
    In 000, 001, 005, 008, 009 perception observed only the tabletop (observed-points z 0.709–0.748), so Fire3D made a
    slab, IoU 0.02–0.08, `support_complete=False`, and collision is 0 for the scene. In the other 5 scenes the legs
    were observed (points from z 0.14–0.19) and the table matched at IoU 0.47–0.80. GT `floor_z` is −0.006 in every
    Val scene. Any table bottom ≤ ~0.5 m would pass the 0.25 IoU threshold in the slab scenes.
  - **Why the legs go unseen: camera elevation, not detection.** Each scene is a constant-height orbit. Missed tables
    are exactly the steep orbits: 2.2–2.8 m high, pitched 51–57° down. Matched tables are 1.8–2.1 m, 38–45° down.
    From the steep orbits the tabletop hides the legs in every frame, so no multi-view accumulation (TSDF, 3DGS,
    feature volumes) can recover them; only amodal completion with a floor estimate can.
  - **Split shift:** steep orbits (≥48°) are 2/30 Dev, 5/10 Val, **10/20 Test** (53–59°). In the Test baseline, 8 of
    those 10 have tabletop-only tables, 1 is partial (to 0.45 m) and `test_scene_000` has no large table track at all.
    This likely explains much of the Val→Test matching drop (0.43 → 0.23). Dev underrepresents steep views, so check
    table fixes on Val.
  - **Floor estimate (no GT):** the histogram mode of predicted-depth heights in a 0.6 m band around the predicted
    table gives 0.014 / 0.031 (steep 000 / 001) and 0.002 / 0.007 (shallow 002 / 003), against GT −0.006, always
    slightly high, which is the safe side for the floor-penetration rule. `scene_segmented.npz` holds object points
    only, so the floor needs `rgbd/`: a geometry-only rerun for Test, or the z=0 fallback.
  - **Rerun reproducibility:** `outputs/percep_v2_keep` (geometry + proposals + fuse, intermediates kept) gives the
    same objects and families as the baseline on `val_scene_000`, with point counts within 0.2–0.8%. The GPU stages are
    not bit-deterministic. Geometry + proposals take ≈12 min per batch of 4 scenes; fuse ≈1 min per scene on CPU.
  - **Post-processing control:** `t2p_passthrough` (re-export of the baseline GLBs through `run_method`) scores
    33.665 on Val, identical per scene. Re-export is score-neutral.
  - **Table legs pilot (`t2p_table_legs`, 000/001):** the table now matches (`support_complete=True`, one FP fewer),
    but the scene score drops (28.77→28.42, 22.57→22.10). The evaluator averages object geometry/appearance over
    *all* matched pairs, the table included, and the slab+legs table scores only 0.27–0.28 (CD 6 cm, F1@1cm
    0.06–0.10). Collision stays 0 because every matched object still collides. Table matching only pays once
    snapping/collision resolution earn collision credit (capped by recall, ≈ +3 points per scene).
  - **Table top (corrected):** the table mesh's *bounding box* top is 4–13 cm above the observed tabletop, but its
    top *surface* (median of upward-facing samples, central footprint) is within 0.5–2 cm except 005 (+7.7 cm). The
    box is inflated by geometry above the top: either a top ~3 cm high over ~40% of the area (000, 002) or small
    central protrusions 4–11 cm tall (003–005), likely tabletop objects baked into the table by generation.
    Ordinary objects' mesh boxes match their observed boxes within ~1 cm (median top +0.5, bottom −0.4,
    xy 0.2 cm), so no blanket re-alignment is needed. Cause of the table's mismatch: Fire3D was trained with each
    object centred in a cube built from its full (amodal) box, but the baseline gives it the *observed* (modal) AABB.
    For a tabletop-only observation the "object" to complete is a 4 cm slab, so Fire3D generates one (see "How
    Fire3D is integrated"). (`conditioning_points: 0` means no pre-subsampling, not "no point conditioning".)
  - **Collision:** nearly every prediction is non-free even where the table matched, so collision stays 0 without
    snapping and collision resolution.
  - **Merged groups (most of the 25 low-IoU objects):** the overlapping prediction is 2–4× the GT object's size and
    covers a cluster. Track labels show the cause: "two blue blocks", "small blue objects", "two small plants".
    Florence's region-proposal and phrase-grounding tasks return group boxes, SAM2 masks the group, and 3D association
    absorbs the members into one track.
  - Two thin plates sit at IoU 0.23–0.24 with the right size; vertical snapping should push them over 0.25.
- **Known test failure:** `test_release_layout.py::test_clean_student_root_and_media_preflight` fails because `PLAN.md`/`startup.sh` sit in the repo root. Fix it on Dec 9 (move both out of the root).

## Results so far (Val, 10 scenes; updated 2026-12-05 late evening)
| Variant (`outputs/<name>`) | What it does | Val mean | Notes |
|---|---|---:|---|
| `t2p_passthrough` | re-export baseline GLBs | **33.665** | control; identical to the baseline per scene |
| `t2p_table_legs` (pilot, 000/001 only) | add box legs to slab tables | — | 28.77→28.42, 22.57→22.10: the matched table dilutes object means |
| `t2p_table_ground` | ground the table: top → observed tabletop, bottom → estimated floor (affine if it has legs, shift + legs if a slab) | 34.414 (+0.75) | tables match **10/10** (was 5/10) |
| `t2p_table_top` | + table top measured within ±5 cm of the observed top (median) | 34.646 | fixes 005 (34.79→37.42) but breaks 009 (35.74→31.90): see "hollow slabs" below |
| `t2p_clean` | + drop tiny mesh fragments (keep the 256 largest components) | 34.766 | score-neutral alone; makes every object a valid collision solid |
| `t2p_place` (snap + lift + push ≤3 cm) | + snap objects to the top, resolve collisions by moving objects | — (9/10) | **loses matches**: 000 −6.4, 003 −7.4, 006 −5.5; dropped |
| `t2p_carve` | + dent the table under objects instead of lifting | — (partial) | no help: the evaluator fills the open table component with its convex hull; stopped |
| `t2p_lower` | + lower the whole table top under resting objects (≤3 cm), lift/push objects ≤1 cm | 37.861 | collision 0 → 0.244 |
| **`t2p_lower75`** | `t2p_lower` with the table top as the 75th percentile of up-facing heights | **38.779 (+5.11)** | **best; every Val scene beats the baseline (+1.8 … +8.9)** |
| **`t2p_final`** (`configs/track2_plus/final.json`) | `t2p_lower75` + repair of evaluator-invalid meshes after placement + floor estimates >0.1 m fall back to z=0 | **38.779** | Val GLBs byte-identical to `t2p_lower75` (both additions are no-ops on Val); they fix test_003 (flattened table split into 652 components) and test_008 (floor estimate 0.217 m). **Current candidate.** |

`t2p_lower75` component means vs control: matching 0.430→0.448, scene geometry 0.572→0.723, object geometry
0.197→0.197, scene appearance 0.487→0.447, object appearance 0.159→0.152, **collision 0→0.244** (cap: recall 0.448).
Per scene: 000 37.62, 001 25.85, 002 43.36, 003 34.82, 004 50.55, 005 45.81, 006 42.50, 007 37.08, 008 33.22, 009 36.97.

**Findings of the Dec 5 evening session:**
- **Collision was 0 for a reason unrelated to placement.** 22 of 46 Val baseline meshes (≥1 in every scene) split into
  513–2015 evaluator components (Fire3D meshes have ~1–4k non-manifold edges; the evaluator joins faces only across
  edges shared by exactly two faces). >512 components → `invalid_solid` → `collision_ready=False` → C=0 for the whole
  scene. `clean.py` keeps the 256 largest components (≥98.3% of the area). Test meshes come from the same pipeline.
- **005 regression:** `mesh_top` kept samples above the mesh's mid-height; with protrusions to 0.87 m over a 0.70–0.76 m
  slab, it measured 0.81 (protrusions), not the 0.73 top, and shifted the table 7.7 cm down.
- **Hollow slabs:** generated slab tables are double-walled shells: ~50% of up-facing area is the outer top, ~50% the
  inner face of the bottom wall (009: 0.71/0.76 m; 008: 0.73/0.76; 006: 0.71/0.75). A median flips between them.
- **Moving objects costs matches.** Many matches sit just above IoU 0.25; a 5–10 mm lift or 3 cm push loses one
  (≈ −6 points) while a collision-free object earns ≈ +1.4. Lower the support instead; move objects ≤1 cm.
- Collision headroom left: recall 0.448 − 0.244 ≈ +2 points; the rest needs better recall.
- Scene appearance fell 0.487 → 0.447 (007, 009 at ≈0.37 under lowering): unexplained, worth a look.
- **Test (`t2p_final`, 2026-12-06 01:20 UTC):** 20/20 exported, `validate_submission` VALID on all 20, every object a
  complete collision solid under the evaluator's rule. Remaining Test collisions are almost all object–object
  (38 pairs vs 1 table–object): overlapping/merged-group predictions that the 1 cm move cap leaves alone.
  CSV: `outputs/kaggle/t2p_final_test.csv`, exported on the L4 (the A100 VM was lost mid-export): 141,874,400 bytes,
  SHA-256 `5176668c0177031dd5e58d7d3a11b891ef7815ff9a4e2b7f35dfa245b41b5f58`, 40,960 unique Test IDs.
- **Kaggle `t2p_final` upload (2026-12-06 04:19 UTC, student-authorized): public 26.78335** (baseline 25.16264,
  +1.62). Submission ID **59422039**; receipt `outputs/kaggle/t2p_final_receipt.json` (CSV + receipt backed up to
  HF). The Test gain is much smaller than on Val (+5.11); the final pick still goes by the Val mean.
- **Why Test gained only +1.62 (diagnosed Dec 6 evening, `scripts/colab/audit_csv.py`, prediction-only):**
  - The Kaggle score averages all 20 Test scenes (handout: "no separate hidden subset"), so this is not subset noise.
  - The export is sound: decoding the uploaded CSV gives every collision record `complete` (no 600 s timeouts;
    baseline voxelization took 5–36 s per scene) in 19 of 20 scenes, and the table candidate reaches the floor in all 19.
  - **Collision credit collapsed on Test.** Non-table predictions that are collision-free: Val 64% (23/36), Test
    26% (19/72); object–object colliding pairs per scene: 0.8 vs 1.75. With lower Test recall too, the C gain is
    ≈+0.5 points instead of Val's +2.4.
  - The Test collisions are **nested predictions**: 30 of 38 object pairs have one box ≥50% inside the other (20 at
    ≥80%): a merged-group mesh around a member, or a tiny part inside an object (volume ratio 27–362). On Val GT, in
    6 of 7 nested pairs the smaller box matched and the larger (group, ratio 1.7–5.6) did not; the exception was a
    part 13× smaller than a matched object.
  - **`test_scene_019`: a 4.2 × 4.2 × 0.12 m floor detection** (obj 6). It exceeds the evaluator's 1M voxel-run
    budget (all objects `budget_exceeded` → C = 0, in the baseline too), wins `find_table` over the real tabletop
    (obj 2, z 0.71–0.76, never grounded), is a false positive, and dominates the 100k scene samples. Only scene with
    such an object (Val max xy extent 1.26 m).
  - Fixes (Dec 6 night): `drop_floor` (support.py: drop meshes > 2.5 m wide and < 0.3 m tall; no-op on Val) and
    `drop_nested` (nested.py: for colliding pairs with containment ≥ 0.5, drop the larger box if the volume ratio
    ≤ 8, else the smaller). Configs `final2.json` (+floor), `final3.json` (+floor +nested), Val screen
    `nested_screen.json` (nested drop on the `t2p_final` GLBs, which equals `final3` on Val since `drop_floor` is a
    no-op there).
  - **Val screen (`nested_screen`, full evaluator, 10 scenes): 38.779 → 40.024 (+1.25).** 003 +2.89, 005 +3.01,
    007 +3.22, 009 +3.33; the other 6 scenes are unchanged, and none regress. Gains come from matching +0.023
    (precision) and collision +0.081; geometry and appearance are flat (scene geometry −0.001). All 6 dropped Val
    predictions were unmatched. The `t2p_nested` Val outputs were lost with a recycled VM before backup (re-run
    ≈25 min if the report needs them).
  - **Test `t2p_final3` (Dec 7):** 019 drops the floor patch and grounds the real table (obj 2, z 0.085–0.742);
    24 nested predictions dropped across 17 scenes; non-table predictions free (pre-export check) 19/72 → 43/48.
    Outputs backed up to HF `outputs/t2p_final3`.
  - **Kaggle `t2p_final3` upload (2026-12-07 22:13 UTC, student-authorized): public 25.64205**, *below*
    `t2p_final` (26.78335) despite Val +1.25. Submission ID **59511990**, CSV SHA-256 `db06231f…577d`
    (117,248,215 B; backed up to HF). `drop_nested` fired 24× on Test vs 6× on Val, so its Val-derived rule likely
    drops matched Test predictions (e.g. real objects inside containers). Report it as a failure; per the handout the
    final pick still goes by Val mean, so **`t2p_final3` is frozen** (student, Dec 7), with no tuning on Test feedback.
  - **Final Val run of `t2p_final3` (Dec 7, end to end from the baseline GLBs, depth from the new `geom_val`
    geometry-only rerun, backed up): 40.057** (screen 40.024; differences come from GPU-nondeterministic floor
    estimates). Means: matching 0.471, scene geometry 0.723, object geometry 0.197, scene appearance 0.446, object
    appearance 0.152, collision 0.325. Per scene: 000 37.62, 001 25.85, 002 43.37, 003 37.72, 004 50.87, 005 48.82,
    006 42.50, 007 40.30, 008 33.22, 009 40.30. Summary: `outputs/t2p_final3/val_summary.json` (HF backup).
  - **Dev evidence (Dec 7, L4):** baseline on `dev_scene_000–002` (rgbd kept; backed up without reconstruction
    intermediates), then `t2p_final3`: 000 54.91→64.15, 001 64.59→68.03, 002 52.09→54.13 (collision 0→0.8/0.8/0.6).
    But **`drop_nested` misfires on Dev**: of 4 drops, 1 removed an FP (000); in 001 the fragment branch (ratio 15.7)
    deleted a matched object inside a larger one; in 002 a dropped "group" was itself matched (−1 TP) and another
    drop swapped which prediction matched. Matching F1 fell in 001 (1.00→0.89) and 002 (0.80→0.75). With Test's
    −1.14, this says the 7-pair Val rule does not generalize: a report failure case. Selection stays by Val mean.
  - **`drop_nested` diagnosis (Dec 8; student chose "diagnose + report", final3 stays frozen):** controlled ablation
    `t2p_final2` (= final3 without `drop_nested`, same baseline GLBs and `geom_val` depth): Val **38.812** vs 40.057
    (+1.25 from 4 scenes: 003 +2.89, 005 +3.01, 007 +3.22, 009 +3.33); Dev 000 61.55→64.15 (+2.59), 001 71.68→68.03
    (−3.65), 002 54.79→54.13 (−0.66). Census (`scripts/colab/nested_audit.py`, `outputs/nested_audit/`) of all
    colliding non-table pairs before the drop: Val 8 pairs, every one with an FP member (6 group boxes, 1 fragment,
    1 both-FP), **zero pairs of two distinct GT objects**; Dev 4 pairs = 2 duplicates of one GT (correct drops; the
    partner takes over the match, so "1 FP removed" above undercounted) + 2 pairs of distinct GT objects (wrong drops).
    Threshold sweep: Val 5/0 for ratio 4–12; Dev 2 correct/2 wrong at every ratio for min_contain ≤ 0.7 and 0/2 at
    ≥ 0.8 (TP pairs nest tighter than duplicates). Verdict: flawed premise, not tuning; predicted categories are all
    `unknown`, so no label cue exists. Report subsection + `figures/nested_census.pdf`.
  - **Kaggle `t2p_final2` (2026-12-08 19:25 UTC, student-authorized diagnostic): public 27.51488**, ID 59562943, CSV
    SHA-256 `89c3462a…74e6` (141,146,419 B; receipt `outputs/kaggle/t2p_final2_receipt.json`, backed up). So on Test
    `drop_nested` costs −1.87 and `drop_floor` gains +0.73 (vs `t2p_final` 26.78). Test census: 23 of the 24 drops
    reproduced, 7 via the fragment branch at ratios 10.6–362, 11 of 23 do not free the partner on their own.
    By the handout's Val rule the final stays `t2p_final3` (Val 40.06 vs 38.81) unless the student decides otherwise.
  - **Ideas C and E (Dec 8 evening; student asked to explore C and E and to see a novelty pitch first).** Fresh Val
    perception with intermediates kept (`percep_keep2`, backed up without rgbd/proposals).
    - **E, visibility-aware retention (falsified):** opt-in `visibility_track_fraction` in fuse (frustum + predicted-
      depth occlusion test). Proxy (`proxy_matching.py`, 10 Val scenes): control 28 TP/13 FP (F1 0.488); vis50 and
      vis30 identical to control; frac15 33/17 (0.532); frac10 33/22 (0.515); pts50 = control. Diagnosis: every
      object frac15 rescues is in view and unoccluded in all 192 frames, seen by the detector in only 29–47, so the
      bottleneck is per-frame detection recall, not visibility.
    - **`t2p_rescue` (frac15, add-only):** Fire3D only on the rescued tracks (`scripts/colab/rescue_tracks.py`,
      10 objects in 6 scenes), appended to the baseline scenes, then final3 post-processing. **Val 41.117 vs 40.057**
      (+1.06; TP 25→27, FP 6→6; 002 +7.09, 003 +4.25, 001 −0.41, 008 −0.36). New Val best, so by the Val rule it
      becomes final once Test is done: Test perception (`percep_test15`) + rescue + export started 23:50 UTC.
      **The student accepted `t2p_rescue` as the final (Dec 9).** That L4 VM was recycled before any Test output was
      backed up; the chain restarted on a fresh A100 at ≈02:30 UTC Dec 9 (`percep_test` → `fuse_test15` → rescue).
    - **Diagnostics (Dec 9, CPU, after a critique of the Dec 8 plan).**
      - **D0, fate of the rescued Val objects:** 9 were added, not 10 (6 scenes). 3 matched (002 box, 003 ball,
        006 box), 3 stayed FPs (001 box, 003 0.33 m "cup", 008 table fragment), 3 were removed by `drop_nested`'s
        fragment branch (005 ×2, 008). The rescued objects also made `drop_nested`'s group branch drop *existing*
        predictions: 001 (an FP, a wash), 002 (an FP group box, which gave +1 TP −1 FP, the +7.09) and 006 (a TP, replaced
        by the rescued object matching a different GT, net 0). So the gain depends on `drop_nested`, which cost
        −1.87 on Test. E2 has headroom of at most 3 FPs, worth roughly +0.2–0.3 on the Val mean.
      - **Rescue × `drop_nested` (2×2, same base GLBs, full evaluator; `configs/track2_plus/rescue_nonest.json`):**

        | | no `drop_nested` | `drop_nested` |
        |---|---|---|
        | no rescue | `t2p_final2` 38.812 (TP 25 / FP 11) | `t2p_final3` 40.057 (25 / 6) |
        | rescue | `t2p_rescue_nonest` **41.057** (31 / 14) | `t2p_rescue` **41.117** (27 / 6) |

        Without `drop_nested` the rescue adds **6 TPs and 3 FPs** (+2.25); with it only 2 TPs (+1.06). So the three
        rescued objects that D0 found "dropped" were real (005 ball, 005 box, 008 box), as was 006's box, whose
        match `drop_nested` had swapped. The rescue precision is 6/9. Once rescued objects are present,
        `drop_nested` is worth only +0.06 on Val (it removes 4 TPs along with 8 FPs), and it already cost −1.87 on
        Test and misfired on Dev. By the Val rule `t2p_rescue` stays final (41.117 vs 41.057); switching to
        `t2p_rescue_nonest` would be a student decision justified by Dev evidence, not Test feedback.
        Per scene, rescue without/with nest: 001 −0.55/−0.41, 002 +3.83/+7.10, 003 +4.15/+4.26,
        005 +8.57/−0.02, 006 +3.89/+0.04, 008 +2.56/−0.36.
      - **D3, observed → mesh residuals (trimmed translation ICP):** the Fire3D meshes are already aligned with the
        observations: median 1.4 mm, p80 2.7 mm, median ICP shift 0.06 mm, 1 of 45 objects above 5 mm. Pose
        refinement (F) is dropped. After post-processing, 5 of 33 objects sit 6–16 mm off their observations: these
        are moves made by placement's collision resolution, not misplaced generation.
      - **D4, collision causes:** 26 of 27 matched objects in `t2p_rescue` (24/25 in final3) are already
        collision-free; the one exception collides with an FP. Collision credit on Val is capped by recall, not by
        sinking or contact.
      - **E2 prototype, held-out geometric support (negative, stopped at the gate):**
        `scripts/colab/held_out_support.py`. The support test uses only frames where the track had no detection,
        with self-occlusion and `geom_val` depth. Thresholds were fixed beforehand on the 26 well-supported small
        tracks: confidence floor 0.835, tol 16.3 mm, ρ = 0.817 (positives' p10). Outcome on the 9 rescued objects:
        TPs 002 and 006 kept, **TP 003 ball rejected** (ratio 0.57); FP 003 "cup" rejected (0.38), FP 001 box
        rejected only for lack of visible held-out frames, **FP 008 table fragment kept** (1.00: a real surface, the
        wrong instance). With the 2×2 below, the three objects `drop_nested` had removed turn out to be TPs: E2 kept the
        005 ball (0.94) and 008 box (1.00) and rejected the 005 box (only 17 visible frames). So E2 kept 4 of 6 TPs and
        rejected 2 of 3 FPs. The TPs and FPs do not separate, so no Val variant was built. This confirms that geometric
        persistence cannot flag real-surface/wrong-instance FPs. Outputs: `outputs/diagnostics/` (HF backup).
      - **D5, idea C (`t2p_tamodal` vs `t2p_tctrl`):** the hallucinated-support explanation is **not supported**.
        Scene-geometry precision 0.630→0.547 *and* recall 0.712→0.583 both fall; the table's own F1 falls
        0.543→0.431. The suspected post-processing confound is minor: both branches anchor the top to the observed
        points (a slab is shifted and gets legs, a tall table gets a vertical affine to the floor). Only 001/005/008
        switched branch, with mixed results (+0.74, −4.35, +2.69). The observed table boxes (from `fuse_frac15`,
        a proxy for `percep_keep2`) split the scenes in two:
        - top-only boxes (000/001/005/008/009, 2–4 cm tall): C lowers the cube centre by ≈0.35 m; mean −1.27;
        - boxes already reaching 0.14–0.20 m (002/003/004/006/007): C moves the centre by only ≈0.08 m, yet the
          mean is −1.36, with recall falling more than precision (−0.10 vs −0.04).

        Regenerating with the same box reproduces the scores almost exactly (`tctrl` − `final3`: 0.00 ± 0.01 in
        8 scenes, +2.03 in 000, +0.12 in 009), so these deltas are not sampling noise. Working explanation: Fire3D's
        table is sensitive to where the conditioning cube sits relative to the observed points; moving the cube off
        the observed box degrades the reconstruction of the observed part too, rather than completing the unseen
        part.
      - **D6, miss taxonomy on `t2p_rescue` Val** (`scripts/colab/miss_taxonomy.py`, analysis only). Of 47 unmatched
        foreground GT objects (74 − 27 TP):
        - **22 near-misses, all merged groups:** one prediction covers the object at IoU 0.05–0.24 with 2.3–19× its
          volume. 11 of those predictions are matched to a neighbour. None is partial or offset.
        - **11 track only:** a `fuse_frac15` track overlaps the object but no prediction does. Some are the
          `drop_nested` drops (005 IoU 0.46/0.55, 006 0.33).
        - **14 no track:** each still has 290–5,200 unassigned predicted-depth points in its box (every 8th frame),
          often next to a group instance that owns the rest.

        The limit is **under-segmentation of touching small objects**, not detection thresholds or box accuracy.
      - **D6b, can geometry split the groups?** (`scripts/colab/split_ceiling.py`). The 31 group tracks touch 90
        GT objects. Most are a single connected component even at 5 mm, so a connectivity split recovers only about
        3 more objects (002/6, 003/3, 003/5). Removing the support plane with RANSAC first (the standard tabletop
        recipe) makes it worse (26 → 13–16 matches), because it cuts the objects' own bottoms.
        Splitting would need instance cues such as per-frame single-object masks or appearance;
        group-mask suppression (Dec 6) was already tried without gain. **Experiments stop here.** The report presents
        this as the limitation analysis, discussing standard clustering (RANSAC plane removal + Euclidean/DBSCAN,
        k-means-type methods) rather than HDBSCAN.
      - **What the groups are** (GT names from the Val `scene.blend`, analysis only; `figures/merged_groups.png`):
        procedurally built arrangements of abstract props from a small pool (P-series: base/riser/disc stacks,
        pillar+beam bridges, bins/basins/trays/bowls), each carrying one realistic "payload" (N-series: clock,
        pepper, avocado…), settled into contact. The same props recur across scenes, e.g. the base/riser/disc/clock
        tower in 001 and 004.
      - **Significance (paired over the 10 Val scenes; Val was also the selection set, so its gains are inflated):**
        `t2p_final` − baseline +5.11 (10/10 scenes, Wilcoxon p = 0.002, bootstrap 95% CI [+3.7, +6.5]); `t2p_rescue` −
        baseline +7.45 (10/10, p = 0.002, CI [+5.5, +9.4]). The later single steps are not significant:
        rescue − final3 +1.06 (3 of 6 changed scenes better, p = 0.69, CI [−0.1, +2.7]); rescue − nonest +0.06
        (p = 0.95). `drop_nested` looked significant on Val (final3 − final2 +1.25, t-test p = 0.04, 4/4 changed scenes)
        yet cost −1.87 on Test. Test only gives a 20-scene aggregate (no per-scene scores, so no test of
        significance): `t2p_final` +1.62 over the baseline vs +5.11 on Val.
      - **Test fates under `t2p_rescue`** (`scripts/colab/test_defects.py`, prediction-only, `figures/test_defects.png`,
        `outputs/diagnostics/test_defects.json`): 112 candidates → 72 kept. Of 20 rescued objects, 10 survive.
        Post-processing also drops 6 original objects that `t2p_final3` kept: the group branch now removes a
        container once a rescued object sits inside it. The figure shows `drop_floor` correctly removing the
        019 floor patch and a floor patch the rescue itself admitted in 013, and `drop_nested` removing a real
        container while keeping its contents (000). Under the D6 finding (containers are GT objects in these
        scenes), that is a lost match.
      - **Nesting in the Val GT itself:** 21 GT pairs have intersection-over-minimum ≥ 0.5, so 19 of 74 foreground
        objects (26%) sit inside another GT box. Every larger member is a container (PASSIVE body). Their 3D IoU is
        ≤ 0.23, so the baseline's class-agnostic NMS (IoU 0.65) never touches nested pairs. Any IoMin-based
        suppression must keep both boxes in these pairs. Boxes alone cannot tell a merged-group box from a real
        container.
      - **Container check (`t2p_rescue_container`, student-requested Dec 9; `nested.py` `container_check`, thresholds
        fixed before the screen: residual ≥ 0.3 of the larger object's observed points outside its nested members'
        boxes (+1 cm), surrounding them in ≥ 8 of 12 xy sectors). Val **41.697** vs `t2p_rescue` 41.117 (+0.58), TP
        27→30, FP 6→8, collision 0.350→0.279. Only 3 scenes change:
        - 005 +5.59: two real containers are protected, so the three rescued TPs inside them survive;
        - 008 +3.49: a protected bowl;
        - 002 −3.27: a group box (plank bridge, labelled "skateboard/bench") passes as a container, adding an FP and
          collisions.

        Not significant (2 of 3 changed scenes better, bootstrap CI [−0.65, +2.05]). By the Val-mean rule it is the
        new best; switching is the student's call.
      - **Florence labels as a prior** (vote shares of the fused tracks, analysis only): on tracks matching one GT
        object, the share of container words (bowl/box/tray/basin/…) is 0.50 for GT containers vs 0.01 for other
        objects (12 vs 16 tracks). Count/plural words ("two blue blocks") are only a weak group cue: 0.32 for group
        tracks vs 0.15 for singles, with heavy overlap. Composite arrangements get single-object names ("bench",
        "stool", "skateboard"), so labels would confirm those merges.
      - **Kaggle `t2p_rescue` (2026-12-09 07:36 UTC, student-authorized): public 25.69389**, ID **59589714**,
        CSV SHA-256 `111ef190bfe3c6dd…82be` (119,006,339 B). Receipt `outputs/kaggle/t2p_rescue_receipt.json`; CSV
        and receipt backed up to HF. That is +0.05 over `t2p_final3` (25.64), as the Test fates predicted: on Test
        `drop_nested` removes half of the rescued objects. Whether `t2p_rescue_container` replaces it is pending the
        student's decision.
      - **Final selection (student, Dec 9): `t2p_rescue`** by the Val rule (not `t2p_rescue_nonest`); Kaggle upload
        of its Test CSV authorized.
      - **VM recycled again ≈05:10 UTC Dec 9**, after the 04:52 backup had already captured all 20 `t2p_rescue` Test
        scenes. Restored on a fresh A100: `validate_submission` VALID 20/20; CSV export started 05:54 UTC.
    - **C, amodal table box (negative):** table-only Fire3D with the observed box (`t2p_tctrl`, Val 40.269) vs the
      box lowered to the floor estimate (`t2p_tamodal`, 38.953): −1.32, scene geometry 0.726→0.672; the generated
      tables grow tall but wrong. Regenerating the table alone moves 000 by +2.0, so C needs its own control.
  - GPU note: six concurrent geometry/baseline runs OOM the 22 GB L4 at load (≈3.5 GB each); keep ≤4 lanes.
  - Note: `percep_v2_keep` (Val depth) is not in the HF backup, so `t2p_final` cannot be re-run from the baseline on
    Val; Val screens chain on the `t2p_final` GLBs instead.
- **Next levers (Dec 6):** (1) object–object overlaps: `matching` is instance F1, so dropping a duplicate/group
  prediction that mostly contains other predictions can raise precision *and* collision credit; screen on Val.
  (2) the scene-appearance drop under table lowering. (3) recall (perception) for the remaining collision headroom.

`t2p_table_ground` component means vs control: matching 0.430→0.448, scene geometry 0.572→0.606, object
geometry 0.197→0.189, scene appearance 0.487→0.483, object appearance 0.159→0.153, collision 0→0.
Per scene: 000 +1.69, 001 +1.55, 002 +1.41, 003 −0.45, 004 +0.76, **005 −3.99**, 006 +0.51, 007 +0.11, 008 +0.67,
009 +5.22. Object geometry/appearance dip because the matched table pair now enters their means.

Perception screen (fuse-only, proxy vs the rerun control `percep_v2_keep`: 29 TP / 13 FP):
- `fuse_group50` (group-mask filter, `min_cover` 0.5): 29 TP / 15 FP, so no gain. Shelved unless a diagnosis
  shows why the group masks escape the rule.

Code (branch `track2-plus`, pushed): `methods/track2_plus/{__init__,predict,support,clean,collide}.py`,
`configs/track2_plus/*.json`, `scripts/colab/{batch_baseline,run_variant,fuse_variant,proxy_matching}.py`, and the
`group_mask_filter` option in `src/baselines/pi3x_fusion/fuse.py` (off by default). The VM checks files out from
`origin/track2-plus` (`git checkout origin/track2-plus -- methods/track2_plus configs/track2_plus`).
Test floor estimates come from `outputs/geom_test` (Test geometry-only rerun, 20/20, backed up to HF);
`lower75.json` lists `depth_algorithm: [percep_v2_keep, geom_test]`.

## How Fire3D is integrated (and its levers)
Fire3D is only the reconstruction stage; its released weights are used as-is and its own perception model
(amodal oriented boxes, 6-DoF pose) is **not loaded**.
1. **Conditioning** (`fire3d_recon/selective_conditioning.py`): for each fused object, `canonical_transform` builds
   a cube from the *observed* AABB (uniform max extent × 1.1, no rotation). Every point gets DINOv3+AnyUp features
   averaged over its visible, depth-consistent frames. FPS picks 1024 context points per object, from that object's
   own points only (`utils/object_cond.py:sample_object_feats`).
2. **Reconstruct** (`runtime.py`): SS flow → 8³ occupancy → shape flow (HC-VAE 8³×64) → TRELLIS.2 SC-VAE 32³ →
   mesh at 512 → world via `local_to_world`.
3. **Texture** (`texture.py`): PBR flow → decode → remesh (band 2.0) → 100k faces, 512² UV bake.
4. **Export** (`mesh_output.py`): GLBs + manifest.

Training contract (`training/datasets/scene_objects_dataset_*`): object transform = one uniform scale + rotation +
translation of the object's full box, with small translation/rotation/scale noise. So the baseline's uniform scale
matches, but its **modal, unrotated box does not**. That explains the slab tables and caps table detail (32³ over a
1.25 m cube ≈ 4 cm cells).

Levers, in order of cost: (a) Fire3D's inputs (points, instance masks, boxes in `objects.json`); (b) the wrapper
(transform, seeds, number of samples), which needs a new documented frozen profile (allowed, README lines 103–108);
(c) post-processing of the GLBs. Retraining is out of scope: only inference weights are available, and there are 4 days.
Of the Fire3D paper's own limitations, the relevant ones here are segmentation errors passing into generation, the
single sample (no hypothesis scoring), and independent per-object generation (collisions). Camera pose is not a
bottleneck here, because the dataset supplies the poses.

## Compute and storage (A100, unlocked)
- Full inference: ≈13–22 min per scene with `TABLETOP_GPU_LOCK=` (unlocked), about 8 scenes/h at `--jobs 4`.
  Val ≈1.3 h, Test ≈2.5 h. Needed only for perception/fusion changes.
- **Post-processing variants need no inference.** `batch_baseline.py` prunes only `rgbd/`, `proposals/` and
  `intermediates/reconstruction`, so every Val and Test scene keeps its fused `objects/*/points.npz` and baseline GLBs.
  A variant costs only CPU plus Blender evaluation (≈5 min per scene, in parallel lanes on 12 vCPUs):
  ≈15–25 min for a full Val ablation, well under an hour for a Test re-export.
- Fusion-threshold sweeps through `--reuse-stages-from` need `rgbd/`/`proposals/`, which were pruned. A perception-only
  Val rerun (`--stages geometry proposals fuse`, ≈30% of scene time) restores them. A perception variant that wins
  the proxy screen still needs full Fire3D inference: Val ≈1.3 h, Test ≈2.5 h.
- **Disk:** ≈30 GB free on the 113 GB VM. A finished scene is ≈1.4–2 GB before pruning, ≈0.24 GB after. Back up
  finished outputs to `RNg-ML/mp_final-outputs` during long runs, not only at the end.
- Disconnect the runtime when idle; it bills hourly.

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
   - Confirmed on `dev_scene_000`: collision-free 0.00 even with matching at 0.80.
3. **No pose refinement.** Placement comes only from the observed-surface AABB: no yaw, no scale fit, no ICP.
4. **Matching generalizes poorly** (Val 0.43 → Test 0.23). The 25% track-fraction and 100-point minimums drop briefly seen or small objects. Matching recall also multiplies both object-level metrics.

## Architecture decision
Build an **unrestricted method package**, `methods/track2_plus/`, run through `run_method.py`. It wraps the unchanged baseline and adds post-processing:

- `predict(scene)` loads the cached baseline outputs for `scene.scene_uid` (pruned scenes keep everything it needs).
  - If they are missing, it runs `scripts/student/run_baseline.py` as a subprocess under a fixed `--algorithm-name`.
  - It loads the fused points and the textured world meshes, using `baselines.mesh_output.load_textured_meshes` / `DATASET_FROM_GLTF`. Verify the axis convention on the first run.
  - It applies the post-processing modules below and returns `{id: trimesh}`.
- This leaves the Fire3D frozen profile untouched. Post-processing variants rerun in minutes per scene, without regenerating meshes.
- Each module is switched on by a flag in a `configs/track2_plus/<variant>.json` file (selected with
  `TRACK2_PLUS_CONFIG`; each variant writes to its own `outputs/<name>`), so every module has a clean on/off ablation.
- **Dev loop split:**
  - Post-processing is CPU-only (trimesh plus the evaluator's `voxelize` / `collision_free`).
  - Prototype it on the Mac against 2–3 Val scenes pulled from the HF backup.
  - Score on Colab: the official renders need the Linux Blender there.

## Sprint schedule (Dec 5–9, times in CT)
Kaggle allows one upload per UTC day; the quota resets at **18:00 CT**. Slots: Dec 5, 6, 7, 8 at 18:00, plus Dec 9
18:00–23:59 for emergencies only.

| When | Work | Exit / Kaggle |
|---|---|---|
| **Dec 5 (done)** | Submission ID 59406932 confirmed via the Kaggle API; baseline receipt in `outputs/kaggle/baseline_receipt.json` (backed up). Diagnostics (above). Val perception rerun with intermediates kept (`percep_v2_keep`). Method skeleton + control (33.665). Table grounding (34.414). Proxy scorer calibrated. Group filter screened (no gain). | Slot skipped: no Test-validated variant. |
| **Dec 5 (evening, done)** | 005/009 regressions diagnosed and fixed (`top_percentile`). Test geometry-only rerun 20/20 (`geom_test`, backed up). Code committed on `track2-plus`. Found the invalid-solid cause of C=0; `clean` + `lower` placement → **`t2p_lower75` 38.78 on Val**. Test export of `t2p_lower75` started. | Uploaded `t2p_final` (= `t2p_lower75` + repair/floor clamp) in the Dec 6 UTC slot: **26.78335** (ID 59422039). Next slot opens 18:00 CT Dec 6. |
| **Dec 6** | **CPU:** `snap.py` (objects onto the grounded tabletop surface, then the floor rule) and `collide.py` (joint translation to remove voxel collisions, verified with the evaluator's `voxelize`/`collision_free`) on top of `t2p_table_ground`. Tables now match in 10/10 scenes, so collision credit is reachable everywhere. **GPU:** Fire3D amodal-box test: copy the fusion run, set the table's `bbox_world` bottom to the estimated floor, run `--stages fire3d --fusion-run` on the 5 steep Val scenes + 1 shallow; compare its table with `t2p_table_ground`. | If grounding + snap + collide beats 34.41 on Val: Test post-process → `validate_submission` → `export_kaggle` → **upload at 18:00** (pipeline check). |
| **Dec 7** | **Experimental idea (Fire3D input fidelity):** per object, several box hypotheses (observed vs floor-anchored for the table; optionally yaw from the observed footprint) through the cheap SS stage, each scored against the object's observed points (visible parts only) + the floor constraint; only the best gets shape and texture. Needs a new documented frozen profile and one Fire3D rerun per split (Val ≈1 h, Test ≈2 h). Fallback if it doesn't beat the Dec 6 best: keep post-processing only. | Upload the best Val variant at 18:00. |
| **Dec 8** | **Freeze** the config with the highest 10-scene Val mean. If it needs Fire3D reruns, start Test inference **first thing** (≈2 h), then post-process. Run `validate_submission`, `export_kaggle` and `check_kaggle_submission` on Val. Run `package_submission` and `kaggle_receipt`. Select the evidence scenes (3 Dev, 3 Val, 3 Test; `preview_outputs` for Test) and write most of `report.tex`: method, controlled ablations, failures and limitations, reproducibility (Colab setup and `startup.sh`), AI collaboration. | **Final upload at 18:00**, and select it on Kaggle. |
| **Dec 9** | Finish the report. Move `PLAN.md`/`startup.sh` out of the root so `pytest tests -q` passes. Run `project_submission --prepare-hf-results`, upload `results.zip` to a **public** HF results dataset (not the private caches), record the full 40-character commit SHA, build the course ZIP, check that anonymous download works, and upload to the course site **by evening**. | Use the 18:00–23:59 slot only for an emergency re-upload of the *same* frozen method. |

- **Rules:**
  - Choose the final version by the 10-scene Val mean, never by the Kaggle score. Daily uploads are pipeline checks only.
  - Use a new `--algorithm-name` per variant.
  - Back up to HF during long runs, and disconnect the runtime when idle.

### Hypotheses and their status (each with a controlled Val ablation)
| # | Hypothesis | Status |
|---|---|---|
| A | Support grounding: anchor the table to observed top + estimated floor | **Done: +0.75**, tables 10/10 |
| B | Snapping + joint collision resolution | **Done: +4.1 on top of A** (`t2p_lower75` 38.78) via fragment cleanup + table lowering; snapping/large moves hurt |
| C | Fire3D input fidelity: amodal (floor-anchored) boxes + SS-stage hypothesis scoring | Experimental idea (Dec 6 test, Dec 7 full) |
| D | Group-mask suppression | Tried at `min_cover` 0.5: no proxy gain; shelved pending a diagnosis |
| E | Visibility-aware track retention | Untested; only matters if the missing small objects are among dropped tracks |
| F | Mesh-to-points alignment | Shelved: ordinary objects are already within ~1 cm of their observed boxes |

Older design notes for D, E and the table/collision modules follow.

0. **Group-mask suppression (perception; tried, no gain at `min_cover` 0.5).**
   - In fuse, drop a proposal mask when two or more other masks from the same frame lie mostly inside it and together
     cover most of its area. Label-free; a tray holding blocks survives because the blocks cover little of it.
   - It is the ByteTrack/DEVA idea in this setting: unreliable (group) proposals may neither start nor extend tracks.
   - Fuse-only, so it is screened with the proxy once proposals are kept. Splitting merged tracks creates new objects,
     so a winner needs full Fire3D inference (Val ≈1.3 h, Test ≈2.5 h).
   - **Deprioritized by the diagnostics:** SAM2 video propagation (it would propagate the group masks too and does not
     fix the table) and appearance re-ID (needs DINO features in a new GPU proposals stage).
1. **Visibility-aware track retention (perception; secondary).** Frustum *and* depth-test (occlusion) visibility,
   reusing the projection and depth check in `consensus.py:refine`. It helps only if the 24 missing small objects are
   among the dropped tracks; the kept-proposals rerun answers that.
   - Today `instance_filter.required_track_frames` keeps a track only if it appears in ≥ max(`minimum_track_views`,
     ⌈0.25 × 192⌉ = 48) frames. An object that is often occluded or out of view fails this even with good observations.
   - New rule: support = observed frames ÷ frames in which the track's bbox lies in the camera frustum. Implement it
     as a new config key in `instance_filter.py`, with the default path byte-identical.
   - **Cheap screening:** `match_instances` scores only AABB IoU, and Fire3D places each mesh inside the
     observed-points AABB. So the fused-point AABBs from `objects.json`, scored with `match_instances` against Val GT
     (`evaluation/analysis/proxy_matching.py`), give a matching proxy without Fire3D. Calibrate the proxy against the
     baseline's real Val matching first.
   - **Decision gate (Dec 6 evening):** on the permissive Val run, re-fuse (`--stages fuse --reuse-stages-from`, or
     filter offline) for: `minimum_track_fraction` {0.25, 0.15, 0.10}; `minimum_instance_points` {100, 50}, swept
     separately; and the visibility rule. Report precision and recall separately. Only a variant that clearly raises
     proxy matching without an FP blow-up gets full inference.
2. **Dedicated table + joint placement (structure and collision).**
   - `support.py`: RANSAC on the scene points with the normal near +Z. Choose the tabletop by its extent and its
     position under the objects, not just any horizontal plane. Merge the table fragments, fill holes under objects
     from the plane plus the boundary, and always export one dedicated support instance (legs/extrusion if the GT
     table boxes include them; check on Dev).
   - `collide.py`: optimize small translations of **all** objects together, minimizing displacement from their
     observed positions, subject to resting on the plane and having no collisions. This avoids pushing objects one at
     a time. Verify with the evaluator's `voxelize`/`collision_free`, with a small shrink as the fallback.
3. **Visibility-aware alignment (geometry).**
   - Fit a similarity transform (translation, then +uniform scale, then +yaw) of each Fire3D mesh to its fused points.
   - Loss: robust one-sided observed→mesh Chamfer + a placement prior (do not drift far from the observed location)
     + a collision term, with the bottom kept on the plane. Unobserved parts of the mesh are never penalized.
   - This targets object geometry (0.20) and AABB-IoU matching. It adds no model and leaves the frozen Fire3D untouched.
   - Controls: none / translation-only / +scale / +yaw, all on full Val.

### Per-GT failure report (`diagnose.py`)
For each Val GT object it records:
- the best-IoU kept prediction;
- the best-IoU candidate from the permissive run, with that candidate's frame count and point count;
- predicted instances nearby (duplicates);
- the center offset and bbox IoU.

Each failure gets one class: never detected/associated; dropped by track fraction; dropped by point minimum; split or
duplicated; matched but poor geometry; misplaced. These classes tell apart the problems post-processing can fix and
the ones that need a perception change.

### Kept out (report limitations / future work)
- Tracklet-graph stitching with DINO embeddings. The current association already forbids merging masks that coexist
  in a frame and merges reappearances, so the gain is uncertain and fuse.py would need a rewrite.
- SAM2 video propagation. Proposals use `SAM2ImagePredictor` per frame; propagation means a new proposals stage and
  full reruns.
- Confidence-weighted or reprojection-filtered fusion, adaptive voxel size, silhouette-based refinement (Test masks
  are pruned).

## Critical files
- Written: `methods/track2_plus/{__init__,predict,support}.py`, `configs/track2_plus/*.json` (variant chosen with
  `TRACK2_PLUS_CONFIG`), `scripts/colab/{run_variant,fuse_variant,proxy_matching}.py`, `group_mask_filter` in
  `src/baselines/pi3x_fusion/fuse.py` (off by default).
- Next: `methods/track2_plus/{snap,collide}.py`; a Fire3D box-hypothesis wrapper with its own frozen profile
  (Dec 7); the final config copied to `submission/code/final_config.json` at packaging.
- Existing: `scripts/colab/batch_baseline.py` (batch runner; reuse its lane/backup pattern for method runs).
- Reuse (read-only):
  - `src/track2_io.py` (`load_scene`, `export_scene`)
  - `src/baselines/mesh_output.py` (`load_textured_meshes`, axis constants)
  - `src/baselines/layout.py` (`OutputLayout`, intermediate paths)
  - `src/baselines/resources.py` (`gpu_lease`, `TABLETOP_GPU_LOCK`)
  - `src/evaluation/local_features.py` (`voxelize`)
  - `src/evaluation/portable_metric.py` (`collision_free`, `bbox_iou`, `PROTOCOL`)
- Never edit `PROTOCOL`, the renderer settings or the frozen baseline files. New variants always get a new `--algorithm-name` / output root.

## Verification
- Unit level: `python -m pytest tests -q` passes, apart from the known root-layout failure until the Dec 9 cleanup. A small test asserts that the collision resolver output has zero overlaps under `collision_free`, and that every object's min Z ≥ the table plane.
- Per change: `run_method.py --method methods.track2_plus:predict --scene val_scene_000`, then `evaluate.py`, then open `index.html` to check the visuals. The baseline reference point for that scene is 28.77.
- Selection: `summarize_scores.py --split val` on all 10 scenes for every ablation. Failures stay in the mean.
- Submission: `check_kaggle_submission.py` on Val before any Test upload, then `validate_submission.py --split test`.
