import numpy as np
import pandas as pd
import pytest

from pydra_ext import preprocess


def test_table_vectorizer_builds_and_runs():
    df = pd.DataFrame({"age": [30, 40, np.nan, 50], "site": ["A", "B", "A", "C"],
                       "when": pd.to_datetime(["2020-01-01", "2021-02-03", "2022-03-04", "2023-04-05"])})
    out = preprocess.table_vectorizer().fit_transform(df)
    assert out.shape[0] == 4


def test_models_refuse_to_download(tmp_path, monkeypatch):
    from pydra_ext import models
    monkeypatch.setenv("TABPFN_MODEL_CACHE_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        models.tabpfn_ckpt()
