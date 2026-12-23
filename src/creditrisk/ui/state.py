# -*- coding: utf-8 -*-
"""界面状态与缓存：数据/模型缓存键包含文件指纹，避免可变对象共享。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ..config import DEFAULT_DATASET
from ..data.loader import Dataset, load_dataset
from ..data.schema import FEATURE_COLUMNS
from ..scorecard.model import ScorecardParams
from ..training import PipelineBundle, fit_pipeline


def current_params() -> ScorecardParams:
    """当前侧边栏模型参数（由 app.py 写入）。"""
    params = st.session_state.get("scorecard_params")
    if isinstance(params, ScorecardParams):
        return params
    return ScorecardParams()


def _dataset_stat(path: str) -> tuple[int, int]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"数据文件不存在: {p}\n请先运行: python scripts/prepare_data.py 生成数据。"
        )
    stat = p.stat()
    return int(stat.st_mtime_ns), int(stat.st_size)


@st.cache_data(show_spinner=False)
def _load_dataset_cached(path: str, mtime_ns: int, size: int) -> Dataset:
    return load_dataset(path)


def get_dataset() -> Dataset:
    """加载（带缓存）建模数据与来源记录。"""
    path = str(DEFAULT_DATASET)
    mtime_ns, size = _dataset_stat(path)
    return _load_dataset_cached(path, mtime_ns, size)


@st.cache_resource(show_spinner="正在构建评分卡模型，请稍候…")
def _fit_bundle(
    params: ScorecardParams, path: str, mtime_ns: int, size: int
) -> PipelineBundle:
    dataset = load_dataset(path)
    sha = dataset.meta.sha256_csv if dataset.meta else None
    return fit_pipeline(dataset.df, params=params, data_sha256=sha)


def get_bundle() -> PipelineBundle:
    """按当前参数与数据指纹获取（缓存的）模型流水线。"""
    path = str(DEFAULT_DATASET)
    mtime_ns, size = _dataset_stat(path)
    return _fit_bundle(current_params(), path, mtime_ns, size)


def get_bundle_or_none() -> PipelineBundle | None:
    """构建失败时在页面给出错误并返回 None。"""
    try:
        return get_bundle()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"模型构建失败：{exc}")
        return None


@st.cache_data(show_spinner="正在计算全局 SHAP 值…")
def _global_shap_cached(
    params: ScorecardParams,
    path: str,
    mtime_ns: int,
    size: int,
    sample_size: int = 2000,
) -> tuple[np.ndarray, pd.DataFrame, tuple[int, ...]]:
    bundle = _fit_bundle(params, path, mtime_ns, size)
    dataset = load_dataset(path)
    X = dataset.df.loc[:, list(FEATURE_COLUMNS)]
    sample = X.sample(n=min(int(sample_size), len(X)), random_state=42)
    sv = bundle.explainer.shap_values(sample)
    X_woe = bundle.model.transform_to_woe(sample)
    return sv, X_woe, tuple(int(i) for i in sample.index.tolist())


def get_global_shap(sample_size: int = 2000):
    """确定性抽样（seed=42）的全局 SHAP 值，按参数/数据指纹缓存。"""
    path = str(DEFAULT_DATASET)
    mtime_ns, size = _dataset_stat(path)
    return _global_shap_cached(current_params(), path, mtime_ns, size, sample_size)
