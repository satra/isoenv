import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from pydra_ext.samplers import MedPFNOversampler


class FakeGen:
    """Stands in for MedPFNGenerator: resamples real rows of the requested classes."""
    seen = None

    def fit(self, df, *, target, categorical_columns=None):
        FakeGen.seen = (df.copy(), categorical_columns)
        self.df, self.t = df, target

    def sample(self, n, *, class_counts=None, random_state=None):
        assert sum(class_counts.values()) == n
        rows = [self.df[self.df[self.t] == k].sample(c, replace=True, random_state=0)
                for k, c in class_counts.items()]
        return pd.concat(rows).reset_index(drop=True)

    def close(self):
        pass


def data():
    rng = np.random.RandomState(0)
    X = rng.randn(300, 4)
    y = np.r_[np.zeros(280, int), np.ones(20, int)]
    X[y == 1] += 1.5
    return X, y


def test_balances_classes_ndarray():
    X, y = data()
    Xr, yr = MedPFNOversampler(generator_factory=FakeGen).fit_resample(X, y)
    assert Xr.shape == (560, 4) and (yr == 0).sum() == (yr == 1).sum() == 280
    np.testing.assert_array_equal(Xr[:300], X)  # originals kept, in order


def test_mixed_types_with_missing_values_reach_generator():
    X, y = data()
    df = pd.DataFrame(X, columns=list("abcd"))
    df["site"] = np.where(np.arange(300) % 3, "A", "B")
    df["grade"] = np.arange(300) % 4
    df.loc[5, "a"] = np.nan
    Xr, yr = MedPFNOversampler(generator_factory=FakeGen, categorical=["grade"]).fit_resample(df, y)
    seen, cats = FakeGen.seen
    assert not pd.api.types.is_numeric_dtype(seen["x4"]) and seen["x0"].isna().sum() == 1
    assert cats == ["x5"]  # "grade" is column 5, renamed for MedPFN
    assert list(Xr.columns) == list(df.columns) and Xr["grade"].dtype == df["grade"].dtype
    assert (yr == 1).sum() == 280


def test_ratio_strategy_and_noop():
    X, y = data()
    _, yr = MedPFNOversampler(generator_factory=FakeGen, sampling_strategy=0.5).fit_resample(X, y)
    assert (yr == 1).sum() == 140
    Xb, yb = np.r_[X, X], np.r_[np.zeros(300, int), np.ones(300, int)]
    Xr, yr = MedPFNOversampler(generator_factory=FakeGen).fit_resample(Xb, yb)
    assert len(yr) == 600


def test_length_mismatch_raises():
    X, y = data()
    with pytest.raises(ValueError):
        MedPFNOversampler(generator_factory=FakeGen).fit_resample(X, y[:-1])


def test_in_pipeline_before_encoding():
    X, y = data()
    df = pd.DataFrame(X, columns=list("abcd"))
    df["site"] = np.where(np.arange(300) % 3, "A", "B")
    df.loc[7, "b"] = np.nan
    enc = make_column_transformer(
        (SimpleImputer(), list("abcd")), (OneHotEncoder(handle_unknown="ignore"), ["site"]))
    pipe = Pipeline([("oversample", MedPFNOversampler(generator_factory=FakeGen)),
                     ("encode", enc), ("clf", LogisticRegression())])
    pipe.fit(df, y)
    assert pipe.predict(df).shape == (300,)  # sampler is skipped at predict time


def test_mixed_object_array_keeps_numbers_numeric():
    """pydra-ml passes X.values: one object array holding numbers and text."""
    X, y = data()
    arr = np.empty((300, 3), dtype=object)
    arr[:, 0], arr[:, 1] = X[:, 0], X[:, 1]
    arr[:, 2] = np.where(np.arange(300) % 2, "A", "B")
    Xr, yr = MedPFNOversampler(generator_factory=FakeGen).fit_resample(arr, y)
    seen, cats = FakeGen.seen
    assert pd.api.types.is_numeric_dtype(seen["x0"]) and pd.api.types.is_numeric_dtype(seen["x1"])
    assert not pd.api.types.is_numeric_dtype(seen["x2"])
    assert Xr.shape == (560, 3) and Xr.dtype == object


def test_non_string_column_names_are_restored():
    X, y = data()
    df = pd.DataFrame(X)  # integer column names
    Xr, _ = MedPFNOversampler(generator_factory=FakeGen, categorical=[3]).fit_resample(df, y)
    assert list(Xr.columns) == [0, 1, 2, 3]
    assert FakeGen.seen[1] == ["x3"]
