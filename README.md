# isoenv: an offline AI coding assistant for tabular machine learning

This package sets up, on one Linux machine with a 24 GB NVIDIA GPU:

- **A coding assistant that runs on your own machine.** You describe a change in plain
  English ("add a balanced-accuracy column to the spec generator") and it edits your code. It is
  an open model (Qwen3-Coder) driven by a terminal tool called **aider**. Your code never leaves
  the machine.
- **A machine-learning toolbox** for your experiments: **pydra-ml** (Maedbh King's fork, which runs
  cross-validated model comparisons from a JSON "spec" file), the tabular foundation models
  **TabICLv2** and **TabPFN 2.5**, **MedPFN** (which creates realistic synthetic patients/rows to
  rebalance rare outcomes), **skrub** (cleaning messy tables) and **imbalanced-learn**.
- **Clef**, a "decision model" that answers multiple-choice questions with probabilities
  (e.g. "which strategy for a 5 %-positive outcome: SMOTE, class weights, or MedPFN?").

You connect to the internet **once** to download everything. After that you can switch the
network off: all work happens locally.

---

## 1. Get the package

Either clone it from GitHub:

```bash
git clone https://github.com/satra/isoenv.git
cd isoenv
```

or download it as an archive (GitHub: "Code" → "Download ZIP"), unpack it, and `cd` into the folder.

## 2. What the machine needs

- Linux with an NVIDIA GPU (24 GB) and its driver installed (`nvidia-smi` should work).
- About 70 GB of free disk (about 110 GB if you choose the large Clef model).
- `git` and `curl`. Everything else (Python, packages) is installed for you by **uv**, a fast Python
  installer; the setup installs uv itself if it is missing.

## 3. Step one, while online: download everything

```bash
./setup.sh fetch
```

This takes a while (roughly 55 GB of downloads: the coding model 19 GB, Clef-flash 19 GB, the
Python packages about 15 GB). **Run it on the GPU machine itself** (or one with the same NVIDIA
driver), so the GPU versions of the packages are chosen. It:
1. downloads pydra-ml (the maedbhk fork, branch `master`) and MedPFN, and applies a small set of
   bug fixes to pydra-ml as one separate, reviewable commit (see section 9);
2. creates five separate Python environments in `envs/` (separate because their packages
   conflict): the coding model server, the coding assistant, the ML toolbox, and Clef;
3. downloads the model files into `models/` and records exactly which versions were downloaded
   in `locks/`.

## 4. Step two: switch the network off and check

```bash
./setup.sh doctor --require-offline --smoke
```

Every line should say `[ok]`. `--smoke` actually runs TabICLv2 on toy data and asks the coding model
one question, which proves the offline setup works end to end. If a line says `[!!]`, it tells you what
is missing.

> The software is told to stay offline (and never sends usage statistics), but that is a safety
> rail, not a wall. For a guarantee, block outgoing traffic at the machine or network level.

## 5. Daily use

Put your code in `workspace/`, ideally as a git repository (copy it in, or `git clone` from a local
server):

```bash
cp -r /path/to/my-project workspace/
./setup.sh agent                        # starts the coding model, then opens the assistant
```

- If `workspace/` holds several projects, choose one: `./setup.sh agent --dir workspace/my-project`.
- Type requests in plain English. Every change the assistant makes is saved as a git commit,
  so you can review it (`git log -p`) or undo it (`git revert`).
- Inside the assistant, `/run run-ml pytest -q` runs your tests in the ML environment.
- To run anything yourself in the ML environment: `./run-ml <command>`, e.g. `./run-ml pydraml --help`.

### Sharing the GPU (important)

The coding model fills about 21 of the 24 GB of GPU memory, so large ML jobs can't run at the same
time. The workflow is: **edit with the assistant, then hand the GPU to your job**:

```bash
cd workspace/my-project
../../setup.sh run --stop-llm --restore -- pydraml --specfile specs/my-spec.json
```

Run jobs from your project folder: pydra-ml looks for the data file named in the spec relative
to the folder you run from, and writes its results (`out-*`, `cache-wf`, `messages`) there.

`--stop-llm` shuts the coding model down (and waits until its memory is free), the job runs, and
`--restore` starts the coding model again (about half a minute). Other options:
- `./setup.sh stop` / `./setup.sh serve` stop and start the coding model by hand.
- `LLM_PROFILE=coder30b-lite` uses a smaller version of the coding model (about 15 GB) so that small
  jobs can run next to it. Set it both when downloading (`fetch`) and when using it. Code quality is
  a little lower.

## 6. Running pydra-ml with the foundation models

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

Notes for imbalanced outcomes:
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

## 7. The spec-generator notebook

Keep using Jupyter as you do now; the notebook writes the spec files and `pydraml` runs them.

- To let the notebook use this ML toolbox, register it once, then pick the kernel
  "Python (agentic-ml, offline)" in Jupyter:
  ```bash
  ./setup.sh kernel
  ```
- The assistant edits notebook files poorly (they are stored as JSON). Pair the notebook with a
  plain Python file and let the assistant edit that:
  ```bash
  ./run-ml jupytext --set-formats ipynb,py:percent workspace/my-project/spec_generator.ipynb
  ./run-ml jupytext --sync workspace/my-project/spec_generator.py   # after the assistant's edits
  ```

## 8. Asking Clef a decision question

Describe your situation and the options in a small JSON file (see `tools/example_decision.json`), then:

```bash
./setup.sh decide --stop-llm --restore tools/example_decision.json
```

Loading Clef takes a minute or more, and the command above loads it every time (you can give it
several files at once; they share one load). To ask many questions, load it once and keep it running:

```bash
./setup.sh clef-serve --stop-llm          # load once (frees the coding model's GPU memory first)
./setup.sh decide question1.json          # answers immediately, no loading
./setup.sh decide question2.json question3.json
./setup.sh clef-stop                      # free the GPU again; `./setup.sh serve` restarts the coding model
```

The Clef server listens only on this machine (port 8090, or the next free one; `CLEF_PORT` to choose)
and needs the same password as the coding model. Clef-flash and the default coding model don't fit on
the GPU together; with `LLM_PROFILE=coder30b-lite` they might (not yet measured).

Clef returns a probability for each option. Treat it as a second opinion to test with
cross-validation, not as a statistical result. The default is the smaller **Clef-flash**
(`CLEF_VARIANT=flash`, 19 GB download, about 6 GB of GPU memory, an estimate); `CLEF_VARIANT=full` downloads the larger Clef
(54 GB download, about 16 GB of GPU memory, an estimate). Both are shrunk to 4-bit precision when loaded so they fit
the GPU. (The "clef-4bit" files on Hugging Face are for Apple computers only, so they are not used.)
Questions with images or videos need the `torchvision` package (installed by `fetch`; if an older
setup lacks it, text questions still work and `./setup.sh fetch --only envs` while online adds it).

## 9. Changes made to pydra-ml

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

To skip the patch: `PYDRA_ML_PATCH=0 ./setup.sh fetch --only repos`. If you edit `vendor/pydra-ml`
yourself, put your work on a branch (`git switch -c my-work`); re-running `fetch` refuses to touch
uncommitted or unsaved work.

## 10. The fork compared with upstream pydra-ml

Upstream pydra-ml (github.com/nipype/pydra-ml) has moved on since the fork split from it (March 2025):
it now uses pydra 1.0, supports imbalanced-learn sampler steps in pipelines, weights skewed
regression targets (`balance_target`), and fixed several report problems that are still in the fork
(an invalid between-model comparison test, wrong SHAP summary statistics, SHAP based on labels
instead of probabilities, unseeded shuffled-label runs, merged names for similar models).

Everything the fork adds can be written as an upstream pipeline, **except stratified splits**:

| Fork spec setting | In upstream |
|---|---|
| built-in preprocessing (fill in missing values, one-hot encode text columns, scale) | `pydra_ext.fork_compat.preprocessor` and `.scaler` steps |
| `oversampling_method` | an imbalanced-learn step, e.g. `["imblearn.over_sampling", "SMOTE", {"random_state": 42}]` |
| `feature_selection` | a `pydra_ext.fork_compat.select_from_model` step. Cross-validation is identical; the final model selects features on all data instead of combining the per-split choices (`feature_selection_strategy` has no equivalent) |
| `split_method: "stratified_kfold"` | **no equivalent**: upstream always uses a random (group) split |
| threshold-tuned F1/precision/recall | not offered (it inflated scores; see section 9) |

### Using upstream pydra-ml

`fetch` also installs upstream pydra-ml, unmodified, in its own environment (`envs/ml-upstream`,
because it needs pydra 1.0), with the same toolbox: TabICL, TabPFN, MedPFN, skrub, imbalanced-learn.
To leave it out: `PYDRA_ML_UPSTREAM=0 ./setup.sh fetch`.

Convert a spec written for the fork, and optionally run it on upstream straight away:

```bash
cd workspace/my-project
../../setup.sh convert specs/my_fork_spec.json                 # writes specs/my_fork_spec_upstream.json
../../setup.sh convert specs/my_fork_spec.json --run --stop-llm --restore   # convert, free the GPU, run
```

`convert` prints every way the result can differ from the fork (see the table above). It refuses to
continue in the one case upstream cannot handle: a text column as the first feature column. Other ways to
use the upstream environment:
- `./run-upstream <command>` runs anything in it, e.g. `./run-upstream pydraml --specfile spec.json`;
- `./setup.sh run --upstream --stop-llm --restore -- <command>` is the same with GPU hand-over;
- `./setup.sh kernel --upstream` adds a Jupyter kernel "Python (agentic-ml-upstream, offline)".

Tested by running a spec on the original fork and its converted version on upstream (mixed number
and text columns with missing values, SMOTE, feature selection, two models, 4 splits): ROC AUC was
identical to 4 decimals on every split. A second spec (no feature selection, SMOTE-Tomek, a grid of
settings), converted and run with `setup.sh convert --run` with the network blocked, matched the
patched fork to 6 decimals on ROC AUC, average precision and balanced accuracy for every split.

## 11. Moving everything to a machine with no internet

On the online machine, after `fetch`:

```bash
./setup.sh bundle /data/agentic-offline.tar
```

Copy the file over, then on the offline machine:

```bash
mkdir agentic && tar -xf agentic-offline.tar -C agentic && cd agentic
./setup.sh fetch --offline --only envs      # rebuilds the environments from the included package cache
./setup.sh doctor --smoke
```

The bundle contains everything except `workspace/` (your code) and any pydra-ml result folders,
including the `uv` program and its own copies of Python, so the offline machine needs nothing
installed. Both machines need the same kind of processor (x86-64 Linux) and compatible NVIDIA drivers.

## 12. What has and has not been tested

Tested in a machine without a GPU, with the network blocked:
- `fetch` building all the environments, then `bundle`, unpacking on a "new machine" with no
  `uv` or Python installed, and rebuilding everything offline;
- all tests in the rebuilt environment (extensions and pydra-ml; now 14 and 6);
- with the real model files: TabICLv2 and TabPFN 2.5 fit and predict; MedPFN oversampling
  (a 267:19 split became 267:267), including the mixed number/text tables pydra-ml passes;
- pydra-ml with TabICLv2 inside a spec, including SHAP and permutation importance;
- aider starting with our settings and instructions; the coding-model server installing with its
  GPU libraries; re-running `fetch` safely.

Not yet tested, because they need a GPU: the coding model actually answering (llama.cpp or vLLM),
aider editing code with it, Clef, and the GPU memory figures above.
Run `./setup.sh doctor --smoke` first; it checks each of these.

## 13. Settings

Set these as environment variables, e.g. `LLM_PROFILE=coder30b-lite ./setup.sh fetch`.

| Setting | Default | Meaning |
|---|---|---|
| `LLM_PROFILE` | `coder30b` | coding model size: `coder30b` (~21 GB) or `coder30b-lite` (~15 GB) |
| `LLM_BACKEND` | `llamacpp` | program that serves the coding model; `vllm` is the alternative (see below) |
| `CLEF_VARIANT` | `flash` | `flash` (small) or `full` |
| `PYDRA_ML_REPO`, `PYDRA_ML_REF` | maedbhk fork, `master` | which pydra-ml to use |
| `PYDRA_ML_PATCH` | `1` | apply the fixes in section 9 |
| `PYDRA_ML_UPSTREAM` | `1` | also install upstream pydra-ml (`envs/ml-upstream`); `0` to skip |
| `PYDRA_ML_UPSTREAM_REPO`, `PYDRA_ML_UPSTREAM_REF` | nipype/pydra-ml, `master` | which upstream to use |
| `MEDPFN_REF` | `v0.1.0` | MedPFN version |
| `LLAMA_CPP_CUDA_TAG` | `cu124` | CUDA version of the prebuilt coding-model server |
| `TORCH_BACKEND` | chosen automatically | force a PyTorch build, e.g. `cu128` (needed only when `fetch` runs on a machine without the target GPU) |
| `LLM_PORT` | `8080` | local port of the coding model (only reachable from this machine, password-protected). If 8080 is taken by another program, the next free port is used automatically |
| `CLEF_PORT` | `8090` | local port of the Clef server (`clef-serve`); the next free port is used if it is taken |

**llama.cpp or vLLM?** Both can serve the coding model. llama.cpp (the default) starts in under a
minute and uses a predictable amount of GPU memory, which suits stopping and restarting it for each
job. vLLM takes a few minutes to start but answers faster when several assistants work at once.
Choose it with `LLM_BACKEND=vllm` (also `VLLM_GPU_UTIL`, default 0.90 of GPU memory;
`VLLM_KV_DTYPE`, default `auto`).

## Folder layout

| Folder | Contents |
|---|---|
| `workspace/` | your code (the assistant only works here) |
| `envs/` | the five Python environments: `llm` (coding model server), `agent` (aider), `ml` (fork), `ml-upstream` (upstream pydra-ml), `clef` |
| `models/` | downloaded model files |
| `vendor/` | source code: `pydra-ml` (fork + fixes), `pydra-ml-upstream` (unmodified), `MedPFN` |
| `extensions/` | `pydra_ext`: offline model wrappers, the MedPFN oversampler, skrub helpers, tests |
| `patches/` | the pydra-ml fixes |
| `locks/` | exact versions of every package, repository and model downloaded |
| `cache/` | saved package downloads, so environments can be rebuilt offline |
