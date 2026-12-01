"""Building blocks that reproduce the maedbhk pydra-ml fork's built-in pipeline in upstream
pydra-ml, where `clf_info` is a list of steps and every step is [module, function, {params}].

The fork builds, for each model:  preprocessor -> [sampler] -> scaler -> [SelectFromModel] -> model
Upstream can express the same thing as a multi-step clf_info using these factories (JSON can't
hold ColumnTransformers or nested estimators, but it can name a function that builds them).
The code below is copied from the fork (pydra_ml/tasks.py: impute_data, standardize_data,
custom_pipeline_CV) so the fitted pipelines are the same.
"""
from __future__ import annotations


def preprocessor(numeric_indices, categorical_indices):
    """Fork `impute_data`: mean-impute numeric columns (+ missing indicators); constant-impute
    and one-hot encode text columns (rare categories < 10 % grouped); drop everything else."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    numeric = Pipeline([("imputer", SimpleImputer(strategy="mean", add_indicator=True))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=None, add_indicator=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                 drop="if_binary", min_frequency=0.1)),
    ])
    return ColumnTransformer(
        [("num_imputation", numeric, list(numeric_indices)),
         ("cat_imputation", categorical, list(categorical_indices))],
        remainder="drop")


def scaler(numeric_indices, categorical_indices):
    """Fork `standardize_data`, applied after `preprocessor`.

    Note (same as the fork): it selects columns by their ORIGINAL positions, which only lines
    up with the preprocessed table when all numeric columns come before the text columns."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler

    return ColumnTransformer(
        [("num_scaler", StandardScaler(), list(numeric_indices)),
         ("cat_passthrough", "passthrough", list(categorical_indices))],
        remainder="passthrough")


def select_from_model(estimator, threshold="mean"):
    """Fork feature selection: SelectFromModel(<the same model>, threshold='mean').
    `estimator` is a [module, class, {params}] entry, like a clf_info model."""
    import importlib

    from sklearn.feature_selection import SelectFromModel

    module, cls = estimator[0], estimator[1]
    params = estimator[2] if len(estimator) > 2 else {}
    est = getattr(importlib.import_module(module), cls)(**params)
    return SelectFromModel(estimator=est, threshold=threshold)
