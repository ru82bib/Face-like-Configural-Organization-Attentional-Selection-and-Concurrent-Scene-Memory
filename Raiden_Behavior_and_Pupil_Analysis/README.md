# Raiden behavioral and pupil analysis

One bundle for the final cohort: **20 participants, 80 sessions, 5,760 linked encoding–recognition trials**. No raw recordings, original behavioral files, stimulus files, original participant IDs, or ID crosswalks are included. Keep the unpacked intermediate tables on approved lab storage.

## 1. Rerun both analyses from the included intermediate data

Unzip, then open a terminal in `Raiden_Behavior_and_Pupil_Analysis/`. An AES-ZIP-compatible tool such as 7-Zip or Keka is needed for the encrypted download. The password is provided separately through lab storage. Python 3.11–3.14 and R (`Rscript` on PATH) are required.

```sh
python -m pip install -r requirements.txt
Rscript -e 'install.packages(c("jsonlite", "digest"), repos="https://cloud.r-project.org")'
python run_all.py
```

This runs the Python and R analyses and checks against saved aggregate results. Outputs are in `rerun/`; use `--output NEW_DIRECTORY` for a new run instead of overwriting. The main behavior analyses include all 20 participants. R independently recomputes and compares the main estimates, and runs the same-session baseline comparisons and selected sensitivity analyses. Pupil logistic fits are independently implemented in both languages.

- `behavior/data/behavior_trials.csv`: validated, reduced trial ledger for encoding and recognition accuracy/RT, matched baselines, 4-choice d′, and sensitivity checks. See `behavior/README.md` for current vs historical outputs.
- `pupil/data/blinded_pupil_features.csv`: one outcome-blind row per encoding trial, including the native right-eye area means, within-block standardized features and eligibility flags. It uses the same release-specific participant codes as the behavioral ledger. The two tables join on `participant, session, trial`; correctness enters only in the analysis stage. There are 4,662 strict trials and 4,296 in the display-contained sensitivity, with all 20 participants contributing.
- `pupil/analysis_plan.md`: extraction windows, masks, model definitions and correction families. `pupil/reference/` contains the reference statistics and diagnostics.

## 2. Optionally start with authorized raw eye data

Use this path on lab storage if you have the original project and frozen QC. The extractor reads ioHub HDF5 pupil/blink events, using the previously verified native EDF–HDF pairing and clock/QC tables. It does not open recognition responses. It uses the audited native windows from −200 to 0 ms and +200 to +400 ms relative to encoding display onset. The actual EDF and HDF files, raw behavioral files, and acquisition QC/manifest are not shipped. This option starts from those saved upstream audits rather than rebuilding the EDF–HDF linkage.

```sh
python -m pip install -r requirements-extraction.txt
python run_all.py --project-root PROJECT_ROOT --output PROJECT_ROOT/results/NEW_RUN_FOLDER
```

Replace both placeholders with real paths. `PROJECT_ROOT` must contain `Raiden/data/data/`, the frozen acquisition artifacts at `results/raiden_qc_20261201/`, and the verified original-ID behavior ledger and manifest at `results/raiden_behavior_20261201/results_v2/`. The extraction depends specifically on `qc_manifest.json`, `canonical_runs.csv`, `eye_trial_qc.csv`, `eye_recording_qc.csv`, `eye_session_qc.csv`, `condition_keys.csv`, `native_window_spotchecks.csv`, and `native_edf_pairing_qc.csv`. The supplied raw extractor is the original implementation. Raw sources are only read. The new feature CSV and blinded receipt are saved first under `NEW_RUN_FOLDER/reextracted_features/`; subsequent model fits use the authorized original-ID ledger and validate it against its manifest. The behavioral rerun in this command still starts from the packaged intermediate data. Neither workflow overwrites the original sources or result folders.

To extract only (without opening any recognition outcomes):

```sh
python pupil/extract_pupil.py PROJECT_ROOT NEW_PRIVATE_FEATURES_DIRECTORY
```

`verification.json` records the release checks. Estimates are exploratory observational associations, not causal or out-of-sample predictive claims.
