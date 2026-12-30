"""Convert a spec written for the maedbhk pydra-ml fork into an upstream (nipype) pydra-ml spec
that builds the same per-split pipeline.

usage:  python -m pydra_ext.convert_spec fork_spec.json -o upstream_spec.json [--data file.csv]

The fork turns each single-model clf_info entry into
    preprocessor -> [oversampling] -> scaler -> [SelectFromModel] -> model
and upstream needs those steps spelled out. Spec keys upstream doesn't have (split_method,
oversampling_method, feature_selection, feature_selection_strategy) become pipeline steps or
are reported as differences.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FORK_ONLY = ("split_method", "oversampling_method", "feature_selection", "feature_selection_strategy")
SAMPLERS = {  # fork oversample_data(): all use random_state=42, sampling_strategy="auto"
    "smote": ["imblearn.over_sampling", "SMOTE", {"random_state": 42}],
    "random_over": ["imblearn.over_sampling", "RandomOverSampler", {"random_state": 42}],
    "smote_tomek": ["imblearn.combine", "SMOTETomek", {"random_state": 42}],
    "smote_enn": ["imblearn.combine", "SMOTEENN", {"random_state": 42}],
}
FORK_DEFAULTS = {"split_method": "group_shuffle_split", "feature_selection": False,
                 "feature_selection_strategy": "intersection", "oversampling_method": None}
LABEL_METRICS = {"f1_score", "precision_score", "recall_score"}


def column_types(data_file: Path, x_indices, target_vars):
    """Numeric vs text column positions within X, decided exactly as the fork's read_file does."""
    import pandas as pd

    data = pd.read_csv(data_file)
    X = data.iloc[:, x_indices] if isinstance(x_indices[0], int) else data[x_indices]
    numeric = [i for i, c in enumerate(X.columns) if pd.api.types.is_numeric_dtype(X[c])]
    text = [i for i, c in enumerate(X.columns) if i not in numeric
            and (pd.api.types.is_object_dtype(X[c]) or pd.api.types.is_string_dtype(X[c]))]
    all_features = [c for c in data.columns if c not in list(target_vars)]
    return list(X.columns), numeric, text, all_features


def convert(spec: dict, data_file: Path) -> tuple[dict, list[str]]:
    notes: list[str] = []
    s = {**FORK_DEFAULTS, **spec}
    cols, num, cat, all_features = column_types(data_file, s["x_indices"], s["target_vars"])

    if cols != all_features:
        notes.append("x_indices is not 'all non-target columns'. The ORIGINAL fork ignored x_indices "
                     f"and used all {len(all_features)} non-target columns; this upstream spec uses the "
                     f"{len(cols)} listed in x_indices (the intended behaviour).")
    other = [c for i, c in enumerate(cols) if i not in num and i not in cat]
    if other:
        notes.append(f"columns neither numeric nor text are dropped, as in the fork: {other}")
    if cat and num and max(num) > min(cat):
        notes.append("numeric and text columns are interleaved: the fork's scaler then scales the "
                     "wrong columns. Reproduced as-is; put numeric columns first in the CSV to fix it.")
    if len(cols) == 1 and cat:
        notes.append("STOP: the only feature is a text column. Upstream passes that to the model as plain "
                     "text (for text vectorizers), not as a table, so the fork's steps do not fit it.")

    sampler = s["oversampling_method"]
    if sampler not in (None, "none") and sampler not in SAMPLERS:
        raise ValueError(f"unknown oversampling_method {sampler!r}")

    models = s["clf_info"] if isinstance(s["clf_info"][0], list) else [s["clf_info"]]
    new_clf = []
    for m in models:
        if isinstance(m[0], list):  # already a multi-step pipeline: upstream runs it as given
            notes.append(f"multi-step clf_info entry kept unchanged: {[st[1] for st in m]} "
                         "(the original fork crashed on these)")
            new_clf.append(m)
            continue
        steps = [["pydra_ext.fork_compat", "preprocessor",
                  {"numeric_indices": num, "categorical_indices": cat}]]
        if sampler not in (None, "none"):
            steps.append(SAMPLERS[sampler])
        steps.append(["pydra_ext.fork_compat", "scaler",
                      {"numeric_indices": num, "categorical_indices": cat}])
        if s["feature_selection"]:
            steps.append(["pydra_ext.fork_compat", "select_from_model",
                          {"estimator": list(m[:3]), "threshold": "mean"}])
        steps.append(list(m))  # model, incl. optional 4th element = param grid
        new_clf.append(steps)

    out = {k: v for k, v in spec.items() if k not in FORK_ONLY}
    out["clf_info"] = new_clf

    if s["split_method"] == "stratified_kfold":
        notes.append("split_method 'stratified_kfold': upstream draws repeated random splits that keep the class "
                     "proportions, not folds, so the test sets differ from the fork's.")
        if out.get("test_size") is None:
            out["test_size"] = round(1 / s["n_splits"], 4)
            notes.append(f"test_size was null (k-fold); set to 1/n_splits = {out['test_size']}")
    else:
        out.setdefault("stratify", False)
        notes.append("stratify is set to false, so the splits are the fork's. Remove it to use upstream's default, "
                     "which keeps the class proportions in every split.")
    if {True, False} <= set(s.get("permute", [])) and "n_permutations" not in out:
        fits = 1000 * s["n_splits"] * len(models)
        notes.append(f"comparison with chance: upstream shuffles the labels 1000 times by default, up to {fits:,} "
                     'extra model fits here. Add "n_permutations": 20 for a trial run, or 0 to skip it.')
    if s["feature_selection"]:
        notes.append("feature selection: cross-validation scores match. The FINAL model differs: the fork "
                     f"keeps features chosen across splits ('{s['feature_selection_strategy']}'); upstream "
                     "re-runs SelectFromModel on all data.")
    if sampler not in (None, "none"):
        notes.append("oversampling: cross-validation matches. Upstream's final model is also fit with "
                     "oversampling; the fork's final model was not.")
    if LABEL_METRICS & set(s["metrics"]):
        notes.append("f1/precision/recall: the fork tuned the decision threshold on each test split "
                     "(optimistic); upstream uses the model's predicted labels, so these will be lower.")
    if any(len(m) == 4 for m in models if not isinstance(m[0], list)):
        notes.append("param-grid (4th element) entries: the original fork could not run these. Upstream tunes the whole "
                     'pipeline by default; add "revised_statistics": false to tune the model step alone, as the '
                     "patched fork does.")
    return out, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--data", help="CSV to inspect (default: the spec's filename, relative to the "
                                   "current folder, then to the spec's folder)")
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text())
    data = Path(a.data or spec["filename"])
    if not data.exists() and not a.data:
        data = Path(a.spec).parent / spec["filename"]
    out, notes = convert(spec, data)
    Path(a.output).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.output}")
    for n in notes:
        print(" -", n)
    return 1 if any(n.startswith("STOP") for n in notes) else 0


if __name__ == "__main__":
    sys.exit(main())
