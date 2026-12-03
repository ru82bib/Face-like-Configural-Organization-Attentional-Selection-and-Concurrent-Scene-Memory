# Raiden behavioral analysis — Python, R, and rerun data

This internal research bundle reproduces the behavioral results for all 20 completed participants, 80 sessions, and 5,760 linked study–test trials. It starts from the included `data/behavior_trials.csv`. It needs no raw PsychoPy files, original project directory, eye-tracking files, or pupil-analysis package. The ZIP does not rebuild or reverify the original raw-file links or response-clock checks; those checks were performed upstream when constructing the verified ledger.

## Run the analysis

Extract the ZIP and open a terminal in the extracted folder (the folder containing `run_all.py`). Install Python 3.11–3.14 and R (with `Rscript` on PATH). R uses base packages only. Tested versions are recorded in `verification.json`.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

This runs all the Python and R entry points, then compares aggregate rerun outputs against `reference/`. Use a fresh extraction for each complete run; the scripts will not overwrite a completed run. The scripts also work individually in the order and working directories shown in `run_all.py`. The R verification scripts recompute the statistical results independently from the packaged data and compare them to the outputs produced by the Python scripts. The matched-baseline and selected sensitivity analyses are implemented in R.

## Which outputs to use

- **Recognition accuracy:** `results_v2/contrasts.csv` (endpoint `accuracy`), `cell_descriptives.csv`, and `item_order_sensitivity.csv`.
- **Current all-20 RT analysis:** `results_v3/rt_contrasts.csv` for encoding target hits and both correct-choice and all-choice recognition RT. RT rows in `results_v2/` reproduce the historical minimum-count sensitivity, not the current RT results.
- **Matched same-session no-item baseline:** `matched_baseline_accuracy/matched_accuracy.csv` and `direct_face_nonface.csv`.
- **Supplementary model-based 4-choice d′:** `recognition_dprime/condition_summary.csv` and `pairwise_comparisons.csv`. The two subdirectories rerun the exploratory subset comparisons; neither changes the primary sample.
- **Sparse-cell and RT-tail review:** `extreme_trial_audit/`. These are review flags, not primary exclusions.

## Included data and privacy

The ledger is a reduced copy of the validated behavioral trial table. `participant` and `image` are release-specific codes for people and repeated background items; they do not match the project codes. `trial` and `recognition_trial` are the original within-session phase ordinals; `session` is 1–4. `instruction` is face (F) or non-face (N) search. `cell` is face/non-face target (FT/NT), face/non-face distractor (FD/ND), or no-item baseline under face/non-face search (BF/BN). `central` and `role` describe the central item and its assigned role. `correct_key` and `recognition_key` are display positions 1–4; `recognition_correct` and `encoding_press` are binary. `*_rt_ms` is a validated software RT in milliseconds; blank means no recorded RT. `*_rt_status` preserves the timing-audit eligibility status. `previous_*` columns flag known earlier exposure to the studied background; `restart_session` identifies affected sessions for sensitivity checks. `data/ledger_receipt.json` records the column allowlist and SHA-256 verified by the runner.

No raw recordings, original participant identifiers, mapping keys, stimulus files or filenames, logs, or absolute timestamps are included. The trial-level measures are pseudonymized, not guaranteed anonymous; keep this bundle on approved lab storage.
