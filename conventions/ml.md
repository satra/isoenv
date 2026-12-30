# Machine learning notes for the local coding agent

Read these together with `general.md`. Every model file is already on disk.

## Running code
- Run machine learning code and tests only through `run-upstream` (it is on PATH), e.g.
  `run-upstream pytest -q`; in aider, `/run run-upstream pytest -q`.
- The GPU is shared with you (the coding model). Keep test runs small. For heavy jobs, ask the
  user to run `ml.sh run --stop-llm --restore -- <command>`.
- Local model files: TabPFN 2.5 in `models/tabpfn/`; TabICLv2 in the Hugging Face cache.
  Always build these models with `pydra_ext.models.tabicl_v2()` / `TabPFNv25()`, which refuse to download.

## pydra-ml (in `vendor/pydra-ml-upstream`)
- Command: `pydraml --specfile spec.json` (one word), from the project folder: the spec's `filename` is
  relative to it, and results (`out-*`, `cache-wf`, `messages`) are written there.
- A spec is JSON. Each `clf_info` entry is one model, or a list of steps (preprocessing, imblearn
  samplers, feature selection, model) that runs exactly as written: `["module", "ClassOrFunction", {params}]`.
  An optional 4th element is a parameter grid (GridSearchCV).
- Columns that hold categories go in `categorical_vars` (names, or `"auto"`). A single model then gets skrub's
  TableVectorizer in front; a list of steps must handle categories in its first step.
- With `"permute": [false, true]`, pydra-ml shuffles the labels 1000 times by default: 1000 extra fits per model and split.
  Set `"n_permutations": 20` while testing a spec. Tell the user the number of fits before a full run.
- TabICL and TabPFN have no built-in importances: keep gen_feature_importance false. Use
  gen_permutation_importance or gen_shap (slow: keep nsamples small).
- Resampling happens inside each training fold. Never resample before splitting.

## Notebooks (spec generator)
- A Jupyter notebook generates the spec JSON files; `pydraml` runs them. pydra does not call Jupyter.
- Edit the paired `.py` file (jupytext percent format), not the `.ipynb` JSON; then
  `/run run-upstream jupytext --sync <notebook>.py`.
- After changing the generator, regenerate one spec, check it loads with `json.load`, and run a
  small version (n_splits 1-2, gen_shap false) before anything large.

## Imbalanced data
- Report metrics that respect the rare class: average_precision_score, roc_auc_score,
  balanced_accuracy_score, f1_score. Plain accuracy is misleading.
- Choose decision thresholds on training data only, never on the test split.
- Synthetic rows (SMOTE, MedPFN) must never enter validation or test data.
- Always compare against no resampling and against class_weight="balanced".
- `pydra_ext.samplers.MedPFNOversampler` expects the raw table (before one-hot encoding).

## Tests
- Tests must not need model files: use stub generators as in `extensions/tests/test_samplers.py`.
