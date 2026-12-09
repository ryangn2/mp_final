# CS498 Track 2 hand-in: `{FINAL}`

- **Report:** `report.pdf`.
- **Final method:** `{FINAL}`, chosen by the ten-scene Val mean ({VAL}; baseline 33.665). It keeps the course
  baseline's perception and frozen Fire3D generation and adds:
  - a track rescue: tracks seen in at least 15% of frames (instead of 25%) get their own Fire3D pass and are added to
    the scene;
  - post-processing in five steps: floor-patch removal, fragment cleanup, table grounding (amodal completion from the
    observed top and an estimated floor), support-aware collision resolution (lower the table under resting objects,
    move objects at most 1 cm), and nested-prediction removal{CONTAINER_NOTE}.
- **Code:** `code/` is a snapshot of the committed source; `code/final_config.json` is the exact configuration and
  `code/README.md` gives the reproduction commands.
- **Models:** `models/manifest.json` pins every checkpoint (unchanged course-baseline weights) by HTTPS URL and
  SHA-256.
- **Kaggle:** final entry {SUB} (public {KAGGLE}). The exact CSV and receipt are in the results archive.
- **Results archive:** `results_location.json` gives the Hugging Face dataset, the full revision and the SHA-256 of
  `results.zip` (Val/Dev reports, Test previews, Test meshes, Kaggle CSV and receipt).
- **AI collaboration:** `ai_collaboration.jsonl`.
