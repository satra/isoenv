# The maedbhk fork of pydra-ml (in `vendor/pydra-ml`)

An older pydra-ml with its own spec format, in an environment of its own.

- Run it with `run-ml`, e.g. `run-ml pydraml --specfile spec.json`; never with `run-upstream`.
- A spec is JSON. Model entries in `clf_info` are `["module", "ClassOrFunction", {params}]`, one per
  model; any importable function that returns a scikit-learn-style model works, e.g.
  `["pydra_ext.models", "tabicl_v2", {"n_estimators": 8}]`. A single model gets the built-in
  pipeline (imputation, one-hot, optional oversampling, scaling, optional feature selection). A list of
  steps instead runs exactly as written (imblearn sampler steps allowed) and must not be combined
  with oversampling_method or feature_selection.
- Specs for the fork and for current pydra-ml differ. Convert a fork spec with
  `run-upstream python -m pydra_ext.convert_spec in.json -o out.json` and read every printed note.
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
