# CS498 Track 2 hand-in: `t2p_final3`

- **Report:** `report.pdf`.
- **Final method:** `t2p_final3`, chosen by the ten-scene Val mean (40.057; baseline 33.665). It post-processes the
  unchanged course baseline in five steps: floor-patch removal, fragment cleanup, table grounding (amodal completion
  from the observed top and an estimated floor), support-aware collision resolution (lower the table under resting
  objects, move objects at most 1 cm), and nested-prediction removal.
- **Code:** `code/` (snapshot of the committed source; `code/final_config.json` is the exact configuration).
  `code/README.md` gives the exact reproduction commands.
- **Models:** `models/manifest.json` pins every checkpoint (unchanged course-baseline weights) by HTTPS URL and
  SHA-256.
- **Kaggle:** final entry 59511990 (public 25.64205); the exact CSV and receipt are in the results archive.
- **Results archive:** `results_location.json` gives the Hugging Face dataset, the full revision and the SHA-256 of
  `results.zip` (Val/Dev reports, Test previews, Test meshes, Kaggle CSV and receipt).
- **AI collaboration:** `ai_collaboration.jsonl`.
