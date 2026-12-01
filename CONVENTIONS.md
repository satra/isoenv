# Instructions for the local coding agent

You are working offline on a private tabular machine-learning codebase. Never add code that
downloads anything or calls an outside service; every model is already on disk.

## Running code
- Run code and tests only through `run-ml` (it is on PATH), e.g. `/run run-ml pytest -q`.
  Do not install packages.
- The GPU is shared with you (the coding model). Keep test runs small. For heavy jobs, ask the
  user to run `./setup.sh run --stop-llm --restore -- <command>`.
- Local model files: TabPFN 2.5 in `models/tabpfn/`; TabICLv2 in the Hugging Face cache.
  Always build these models with `pydra_ext.models.tabicl_v2()` / `TabPFNv25()`, which refuse to download.

## pydra-ml (the maedbhk fork, in `vendor/pydra-ml`)
- Command: `pydraml --specfile spec.json` (one word).
- A spec is JSON. Model entries in `clf_info` are `["module", "ClassOrFunction", {params}]`, one per
  model; any importable function that returns a scikit-learn-style model works, e.g.
  `["pydra_ext.models", "tabicl_v2", {"n_estimators": 8}]`. A single model gets the built-in
  pipeline (imputation, one-hot, optional oversampling, scaling, optional feature selection). A list of
  steps instead runs exactly as written (imblearn sampler steps allowed) and must not be combined
  with oversampling_method or feature_selection.
- Upstream pydra-ml (pydra 1.0) is installed separately: run it with `run-upstream` (e.g.
  `/run run-upstream pydraml --specfile spec_upstream.json`). Convert a fork spec with
  `run-upstream python -m pydra_ext.convert_spec in.json -o out.json` and read every printed note.
  In upstream specs, preprocessing, samplers and feature selection are steps in a clf_info list.
- An optional 4th element in a model entry is a parameter grid (GridSearchCV).
- Keys: filename, x_indices, target_vars, group_var, n_splits, test_size, clf_info, permute,
  gen_feature_importance, gen_permutation_importance, permutation_importance_n_repeats,
  permutation_importance_scoring, gen_shap, nsamples, l1_reg, plot_top_n_shap, metrics.
  Optional (defaults): split_method ("group_shuffle_split"), feature_selection (false),
  feature_selection_strategy ("intersection"), oversampling_method (null = none;
  "smote", "random_over", "smote_tomek", "smote_enn").
- For TabICL/TabPFN: keep feature_selection false and gen_feature_importance false (they have no
  built-in importances). Use gen_permutation_importance or gen_shap (slow: keep nsamples small).
- Resampling happens inside each training fold (imblearn Pipeline). Never resample before splitting.
- For rare outcomes without groups use `"split_method": "stratified_kfold"` with `"test_size": null`.
- Run `pydraml` from the project folder: the spec's `filename` is relative to it and results
  (`out-*`, `cache-wf`, `messages`) are written there. Never commit those folders.
- The fork carries one local commit "Local fixes from isoenv"; keep its behaviour.

## Notebooks (spec generator)
- A Jupyter notebook generates the spec JSON files; `pydraml` runs them. pydra does not call Jupyter.
- Edit the paired `.py` file (jupytext percent format), not the `.ipynb` JSON; then
  `/run run-ml jupytext --sync <notebook>.py`.
- After changing the generator, regenerate one spec, check it loads with `json.load`, and run a
  small version (n_splits 1-2, gen_shap false) before anything large.

## Imbalanced data
- Report metrics that respect the rare class: average_precision_score, roc_auc_score,
  balanced_accuracy_score, f1_score. Plain accuracy is misleading.
- Choose decision thresholds on training data only, never on the test split.
- Synthetic rows (SMOTE, MedPFN) must never enter validation or test data.
- Always compare against no resampling and against class_weight="balanced".
- `pydra_ext.samplers.MedPFNOversampler` expects the raw table (before one-hot encoding).

## Style
- Small, focused changes; keep existing function signatures; add or update a pytest for each change.
- Tests must not need model files: use stub generators as in `extensions/tests/test_samplers.py`.
