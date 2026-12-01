"""Tabular foundation models that load ONLY from local files (never download).

In a pydra-ml spec:  ["pydra_ext.models", "tabicl_v2", {"n_estimators": 8}]
"""
from __future__ import annotations

import os
from pathlib import Path


def _hf_file(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, local_files_only=True)  # error if not fetched


def tabicl_v2(**params):
    """TabICLv2 classifier from the local checkpoint."""
    from tabicl import TabICLClassifier

    params.setdefault("model_path", _hf_file("jingang/TabICL", "tabicl-classifier-v2-20260212.ckpt"))
    params.setdefault("allow_auto_download", False)
    return TabICLClassifier(**params)


def tabicl_v2_regressor(**params):
    from tabicl import TabICLRegressor

    params.setdefault("model_path", _hf_file("jingang/TabICL", "tabicl-regressor-v2-20260212.ckpt"))
    params.setdefault("allow_auto_download", False)
    return TabICLRegressor(**params)


def tabpfn_ckpt(kind: str = "classifier") -> str:
    root = Path(os.environ.get("TABPFN_MODEL_CACHE_DIR", "models/tabpfn"))
    p = root / f"tabpfn-v2.5-{kind}-v2.5_default.ckpt"
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing - run `./setup.sh fetch --only models` while online")
    return str(p)


def TabPFNv25(**params):
    """TabPFN 2.5 classifier pinned to the local checkpoint."""
    from tabpfn import TabPFNClassifier

    params.setdefault("model_path", tabpfn_ckpt("classifier"))
    return TabPFNClassifier(**params)
