"""skrub-based preprocessing that works with pandas frames (keep column names/dtypes)."""
from __future__ import annotations


def table_vectorizer(**params):
    """skrub.TableVectorizer: dates, high-cardinality strings and categoricals -> numeric.
    Put it BEFORE the sampler/model in an imblearn Pipeline so it is fit on train folds only."""
    from skrub import TableVectorizer

    return TableVectorizer(**params)


def cleaner(**params):
    from skrub import Cleaner

    return Cleaner(**params)
