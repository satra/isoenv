import json

import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline

from pydra_ext.convert_spec import convert, main


def make_csv(tmp_path, text_first=False):
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"a": rng.randn(80), "b": rng.randn(80)})
    df.loc[::9, "b"] = np.nan
    df["site"] = rng.choice(["X", "Y"], 80)
    if text_first:
        df = df[["site", "a", "b"]]
    df["y"] = (df["a"] > 0.8).astype(int)
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    return p, df


def spec_for(df, **kw):
    s = {"filename": "d.csv", "x_indices": [c for c in df.columns if c != "y"], "target_vars": ["y"],
         "group_var": None, "n_splits": 3, "test_size": 0.25,
         "clf_info": [["sklearn.linear_model", "LogisticRegression", {"max_iter": 500}]],
         "permute": [False], "metrics": ["roc_auc_score"], "feature_selection": True,
         "oversampling_method": "smote"}
    s.update(kw)
    return s


def build(steps):
    import importlib
    return Pipeline([(f"{i}", getattr(importlib.import_module(st[0]), st[1])(**(st[2] if len(st) > 2 else {})))
                     for i, st in enumerate(steps)])


def test_builds_fork_pipeline_and_drops_fork_keys(tmp_path):
    p, df = make_csv(tmp_path)
    out, notes = convert(spec_for(df), p)
    steps = out["clf_info"][0]
    assert [s[1] for s in steps] == ["preprocessor", "SMOTE", "scaler", "select_from_model", "LogisticRegression"]
    assert steps[0][2] == {"numeric_indices": [0, 1], "categorical_indices": [2]}
    assert not {"split_method", "oversampling_method", "feature_selection"} & set(out)
    X = df.drop(columns="y").to_numpy(dtype=object)
    pipe = build(steps).fit(X, df["y"])  # the steps really build and fit
    assert pipe.predict_proba(X).shape == (80, 2)


def test_no_selection_no_sampler_and_param_grid(tmp_path):
    p, df = make_csv(tmp_path)
    s = spec_for(df, feature_selection=False, oversampling_method=None,
                 clf_info=[["sklearn.linear_model", "LogisticRegression", {}, {"C": [0.1, 1]}]])
    out, notes = convert(s, p)
    steps = out["clf_info"][0]
    assert [x[1] for x in steps] == ["preprocessor", "scaler", "LogisticRegression"]
    assert steps[-1][3] == {"C": [0.1, 1]}


def test_existing_pipeline_kept_and_stratified_noted(tmp_path):
    p, df = make_csv(tmp_path)
    user = [["sklearn.impute", "SimpleImputer"], ["sklearn.svm", "SVC"]]
    out, notes = convert(spec_for(df, clf_info=[user], split_method="stratified_kfold", test_size=None), p)
    assert out["clf_info"] == [user]
    assert out["test_size"] == round(1 / 3, 4)
    assert any("stratified" in n for n in notes)


def test_splits_and_permutations(tmp_path):
    p, df = make_csv(tmp_path)
    out, notes = convert(spec_for(df, permute=[False, True]), p)
    assert out["stratify"] is False and "n_permutations" not in out
    assert any("3,000 extra" in n for n in notes)
    out, notes = convert(spec_for(df, permute=[False, True], n_permutations=20), p)
    assert not any("extra model fits" in n for n in notes)
    out, _ = convert(spec_for(df, split_method="stratified_kfold", test_size=None), p)
    assert "stratify" not in out  # upstream's default keeps class proportions


def test_text_first_column(tmp_path):
    p, df = make_csv(tmp_path, text_first=True)
    out, notes = convert(spec_for(df), p)
    assert out["clf_info"][0][0][2] == {"numeric_indices": [1, 2], "categorical_indices": [0]}
    assert not any(n.startswith("STOP") for n in notes)


def test_single_text_column_stops(tmp_path, capsys):
    p, df = make_csv(tmp_path)
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(spec_for(df, x_indices=["site"])))
    assert main([str(sp), "-o", str(tmp_path / "o.json"), "--data", str(p)]) == 1
    assert "STOP" in capsys.readouterr().out


def test_unknown_sampler_rejected(tmp_path):
    p, df = make_csv(tmp_path)
    with pytest.raises(ValueError):
        convert(spec_for(df, oversampling_method="adasyn"), p)
