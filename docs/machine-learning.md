# Machine learning tools (`ml.sh`) and Clef (`clef.sh`)

Both are optional, and work without the coding assistant. Like every isoenv script, they ask before
running while the machine is connected to the internet (see the README).

## 1. Install

```bash
./ml.sh install                  # while online, on the GPU machine
./ml.sh doctor --smoke           # after disconnecting
```

| | What you get | Folder |
|---|---|---|
| `./ml.sh install` | newest scikit-learn, skrub, statsmodels, imbalanced-learn, SHAP, TabICLv2, and pydra-ml with the pydra version senselab uses | `envs/ml-upstream` |
| add `--with-tabpfn` | also TabPFN 2.5 and MedPFN (synthetic rows for rare outcomes). MedPFN needs one exact TabPFN version, which does not load with scikit-learn 1.10 and accepts skrub only up to 0.10, so this holds scikit-learn at 1.9 and skrub at 0.10 | `envs/ml-upstream` |
| add `--with-fork` | also the older maedbhk fork of pydra-ml with isoenv's fixes, TabPFN and MedPFN | `envs/ml` |

Run it on the GPU machine itself, or one with the same NVIDIA driver, so the right PyTorch is chosen.
On a machine without a GPU, name the CUDA version instead: `TORCH_BACKEND=cu128 ./ml.sh install`. To install in the container, put
`./container.sh` in front: `TORCH_BACKEND=cu128 ./container.sh ml.sh install`.

**Already using isoenv?** `run-ml` still means the fork and `run-upstream` still means current pydra-ml,
so existing specs keep running where they did. A plain `./ml.sh install` no longer installs the fork, and
leaves an existing `envs/ml` and `vendor/pydra-ml` alone. It rebuilds `envs/ml-upstream`, so add `--with-tabpfn` if
your specs for current pydra-ml use TabPFN or MedPFN.

## 2. Use

```bash
./run-upstream pytest -q                                  # any command, in the environment
./run-upstream pydraml --specfile my-spec.json
./ml.sh kernel                                            # offer it in Jupyter
```

The coding model fills most of the GPU, so hand the GPU to a large job and take it back afterwards:

```bash
cd workspace/my-project
../../ml.sh run --stop-llm --restore -- pydraml --specfile specs/my-spec.json
```

Run pydra-ml from your project folder: it looks for the data file named in the spec relative to the folder
you run from, and writes its results (`out-*`, `cache-wf`, `messages`) there. In the container, that folder must be in
`workspace/` or given with `--share`.

Jupyter starts the kernel by itself, so a notebook does not go through isoenv's internet check.

### Which pydra-ml

isoenv installs the `master` branch of nipype/pydra-ml. It works with scikit-learn 1.10, handles columns that hold categories,
and takes pydra from a fixed commit of satra/pydra, the one senselab uses.

`PYDRA_ML_UPSTREAM_REPO` and `PYDRA_ML_UPSTREAM_REF` choose the repository and the branch, tag or commit.
A branch may point uv at commits of other repositories in its `pyproject.toml` (`[tool.uv.sources]`); the
install follows that.

```bash
PYDRA_ML_UPSTREAM_REF=my-branch ./ml.sh install --only repos envs
```

### Columns that hold categories

Name them in the spec, or use `"auto"` for every feature column that is not numeric:

```json
"x_indices": ["age", "bmi", "site", "stage"],
"categorical_vars": ["site", "stage"]
```

A single model is then placed after skrub's `TableVectorizer`, filling in of missing values, and scaling, all fitted on the
training part of each split. A list of steps is used as written, so its first step must handle categories. Details are in
`vendor/pydra-ml-upstream/README.md`, with an example in `examples/classification_mixed_spec.json` there.

### Statistics

Since December 2026, pydra-ml uses new defaults, so scores and p-values differ from older runs:

- Splits keep the proportion of each class (`"stratify": "auto"`).
- With `"permute": [false, true]`, each model is compared with chance by shuffling the labels 1000 times. That is 1000 extra
  fits per model and split: 50,000 for one model with 50 splits. A small example with 4,000 quick fits ran longer than 100 seconds
  on 4 CPU cores, and TabICL or TabPFN would take far longer. Set `"n_permutations": 20` while trying a spec, and use at
  least 1000 for results you report.
- `"revised_statistics": true` corrects several calculations.

To get the older behavior, set `"stratify": false`, `"n_permutations": 0` and `"revised_statistics": false`. The reasons are
under "Statistics" in `vendor/pydra-ml-upstream/README.md`.

### Tabular foundation models in a spec

```json
"clf_info": [
  ["pydra_ext.models", "tabicl_v2", {"n_estimators": 8}],
  ["sklearn.ensemble", "RandomForestClassifier", {"class_weight": "balanced"}]
]
```

With `--with-tabpfn`, `["pydra_ext.models", "TabPFNv25", {}]` works too.

- TabICL and TabPFN have no built-in feature importances, so keep `gen_feature_importance` false for them.
  Use permutation importance or SHAP. SHAP is slow with these models: 1 split, 143 test rows and 6 features
  took about 3.5 minutes on a 4-core CPU with `nsamples: 50`.
- Prefer `average_precision_score`, `roc_auc_score` and `balanced_accuracy_score` over accuracy for rare outcomes.

## 3. The spec-generator notebook

Keep using Jupyter as you do now; the notebook writes the spec files and `pydraml` runs them.

- To let the notebook use this ML toolbox, register it once, then pick the kernel
  "Python (agentic-ml-upstream, offline)" in Jupyter:
  ```bash
  ./ml.sh kernel
  ```
- The assistant edits notebook files poorly (they are stored as JSON). Pair the notebook with a
  plain Python file and let the assistant edit that:
  ```bash
  ./run-upstream jupytext --set-formats ipynb,py:percent workspace/my-project/spec_generator.ipynb
  ./run-upstream jupytext --sync workspace/my-project/spec_generator.py   # after the assistant's edits
  ```

## 4. The maedbhk fork

`./ml.sh install --with-fork` installs it in its own environment. Run it with `./run-ml <command>` or
`./ml.sh run --fork -- <command>`; its Jupyter kernel is `./ml.sh kernel --fork`.

### Its spec format

pydra-ml reads a spec file (JSON) and runs every model in `clf_info` with repeated train/test
splits, optionally also with shuffled labels (`"permute": [false, true]`) to show what chance
performance looks like. Example:

```json
{
  "filename": "my_data.csv",
  "x_indices": ["age", "bmi", "lab_a", "lab_b", "site"],
  "target_vars": ["outcome"],
  "group_var": null,
  "n_splits": 5,
  "test_size": 0.25,
  "clf_info": [
    ["pydra_ext.models", "tabicl_v2", {"n_estimators": 8}],
    ["pydra_ext.models", "TabPFNv25", {}],
    ["sklearn.ensemble", "RandomForestClassifier", {"class_weight": "balanced"}]
  ],
  "permute": [false, true],
  "oversampling_method": "smote",
  "feature_selection": false,
  "gen_feature_importance": false,
  "gen_permutation_importance": true,
  "permutation_importance_n_repeats": 5,
  "permutation_importance_scoring": "average_precision",
  "gen_shap": false,
  "nsamples": 50,
  "l1_reg": "aic",
  "plot_top_n_shap": 10,
  "metrics": ["roc_auc_score", "average_precision_score", "balanced_accuracy_score"]
}
```

Notes:
- With a rare outcome, add `"split_method": "stratified_kfold"` (and `"test_size": null`) so every
  test split contains some positive cases; the default random split can produce a test split with
  none, which stops the run. With a grouping column (`group_var`, e.g. subject ID), keep the default.
- `oversampling_method` can be `null` (none), `"smote"`, `"random_over"`, `"smote_tomek"` or `"smote_enn"`.
  Resampling is done only on the training part of each split, never on the test part.
- Prefer `average_precision_score`, `roc_auc_score` and `balanced_accuracy_score` over accuracy.
- TabICL and TabPFN have no built-in feature importances, so keep `feature_selection` and
  `gen_feature_importance` false for them. Use **permutation importance** or **SHAP** instead:
  both work with any model. SHAP is slow with these models: in our test, 1 split, 143 test rows
  and 6 features took about 3.5 minutes on a 4-core CPU with `nsamples: 50`. Time grows with rows,
  features and `nsamples`, so start small or use a GPU run.
- **MedPFN** is available as `pydra_ext.samplers.MedPFNOversampler`. It is not yet an
  `oversampling_method` choice in pydra-ml; adding it is a good first task for the assistant
  ("add 'medpfn' to oversample_data, applied to the raw table before one-hot encoding").

### Fixes isoenv makes to the fork

The setup applies `patches/pydra-ml-fixes.patch` to the fork as one commit named
"Local fixes from isoenv". Each fix was tested on the fork's breast-cancer example:

| Problem in the fork | Fix |
|---|---|
| `x_indices` was ignored, so every column (including IDs) became a feature, and specs using a subset crashed | only the listed columns are used |
| `oversampling_method: null` crashed | `null` means no resampling |
| Turning off feature selection crashed | works |
| Metrics other than F1/precision/recall (e.g. average precision, balanced accuracy) came out empty | all scikit-learn metrics work |
| F1/precision/recall used a decision threshold tuned on the test data, which inflates scores | off by default (`adjust_threshold=False`) |
| With shuffled labels, feature selection could keep zero features and the final model crashed | falls back to the union of selected features |
| Report crashed with pandas 3, and SHAP plots were labeled with the wrong feature names | fixed |
| Without feature selection, the final model could silently drop columns (e.g. missing-value indicators) | final model uses every column |
| A model entry with a 4th element (a grid of settings to search) had stopped working | works again |
| Multi-class outcomes: ROC AUC failed | uses one-vs-rest; binary-only metrics give a clear message |
| A model given as a list of steps (e.g. imputer, scaler, model) crashed, and `oversampling_method` was silently ignored for it | lists of steps run as written (sampler steps allowed); combining them with the built-in options gives a clear message |
| Text columns would be dropped by future pandas versions | detected in a future-proof way |
| Older specs without the newer keys crashed; the fork's own tests failed | sensible defaults; the fork's tests pass again, plus new ones (6/6) |

To skip the patch: `PYDRA_ML_PATCH=0 ./ml.sh install --with-fork --only repos`. If you edit `vendor/pydra-ml`
yourself, put your work on a branch (`git switch -c my-work`); re-running `install` refuses to touch
uncommitted or unsaved work.

### Moving a fork spec to current pydra-ml

Upstream pydra-ml (github.com/nipype/pydra-ml) has moved on since the fork split from it (March 2025):
it now uses pydra 1.0, supports imbalanced-learn sampler steps in pipelines, weights skewed
regression targets (`balance_target`), and fixed several report problems that are still in the fork
(an invalid between-model comparison test, wrong SHAP summary statistics, SHAP based on labels
instead of probabilities, unseeded shuffled-label runs, merged names for similar models).

Everything the fork adds can be written for upstream, except stratified folds:

| Fork spec setting | In upstream |
|---|---|
| built-in preprocessing (fill in missing values, one-hot encode text columns, scale) | `pydra_ext.fork_compat.preprocessor` and `.scaler` steps |
| `oversampling_method` | an imbalanced-learn step, e.g. `["imblearn.over_sampling", "SMOTE", {"random_state": 42}]` |
| `feature_selection` | a `pydra_ext.fork_compat.select_from_model` step. Cross-validation is identical; the final model selects features on all data instead of combining the per-split choices (`feature_selection_strategy` has no equivalent) |
| `split_method: "stratified_kfold"` | repeated random splits that keep the class proportions (upstream's default), so the test sets differ |
| any other `split_method` | `"stratify": false`, which gives the fork's splits |
| a grid of settings (4th element) | works; upstream tunes the whole pipeline, which can change scores. `"revised_statistics": false` gives the patched fork's scores |
| threshold-tuned F1/precision/recall | not offered (it inflated scores; see the fixes above) |

Convert a spec written for the fork, and optionally run it on upstream straight away:

```bash
cd workspace/my-project
../../ml.sh convert specs/my_fork_spec.json                 # writes specs/my_fork_spec_upstream.json
../../ml.sh convert specs/my_fork_spec.json --run --stop-llm --restore   # convert, free the GPU, run
```

`convert` prints every way the result can differ from the fork (see the table above), and how many extra fits the comparison
with chance will take. Read that before you use `--run`. It refuses to
continue in the one case upstream cannot handle: a single feature column that is text. A spec that uses
TabPFN or MedPFN needs `./ml.sh install --with-tabpfn`.

Tested by running a spec on the original fork and its converted version on upstream (mixed number
and text columns with missing values, SMOTE, feature selection, two models, 4 splits): ROC AUC was
identical to 4 decimals on every split. A second spec (no feature selection, SMOTE-Tomek, a grid of
settings), converted and run with `convert --run` with the network blocked, matched the
patched fork to 6 decimals on ROC AUC, average precision and balanced accuracy for every split. With pydra-ml
from December 23, 2026, three converted specs again matched it to 6 decimals on every split: one with feature selection, one
with a text column first, and a grid of settings with `"revised_statistics": false`.

## 5. Clef: ask a decision question

Clef is a decision model: it answers multiple-choice questions with probabilities. Install it with
`./clef.sh install`.

Describe your situation and the options in a small JSON file (see `tools/example_decision.json`), then:

```bash
./clef.sh decide --stop-llm --restore tools/example_decision.json
```

Loading Clef takes a minute or more, and the command above loads it every time (you can give it
several files at once; they share one load). To ask many questions, load it once and keep it running:

```bash
./clef.sh serve --stop-llm          # load once (frees the coding model's GPU memory first)
./clef.sh decide question1.json          # answers immediately, no loading
./clef.sh decide question2.json question3.json
./clef.sh stop                      # free the GPU again; `./assistant.sh serve` restarts the coding model
```

The Clef server listens only on this machine (port 8090, or the next free one; `CLEF_PORT` to choose)
and needs the same password as the coding model. Clef-flash and the default coding model don't fit on
the GPU together; with `LLM_PROFILE=coder30b-lite` they might (not yet measured).

Clef returns a probability for each option. Treat it as a second opinion to test with
cross-validation, not as a statistical result. The default is the smaller **Clef-flash**
(`CLEF_VARIANT=flash`, 19 GB download, about 8 GB of GPU memory, measured); `CLEF_VARIANT=full` downloads the larger Clef
(54 GB download, about 16 GB of GPU memory, an estimate). Both are shrunk to 4-bit precision when loaded so they fit
the GPU. (The "clef-4bit" files on Hugging Face are for Apple computers only, so they are not used.)
Questions with images or videos need the `torchvision` package (installed by `install`; if an older
setup lacks it, text questions still work and `./clef.sh install --only envs` while online adds it).
