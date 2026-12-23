# -*- coding: utf-8 -*-
"""字段定义与校验：全项目唯一事实源。"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
)

# 中文特征名（界面展示用）
FEATURE_CN: dict[str, str] = {
    "LIMIT_BAL": "信用额度",
    "SEX": "性别",
    "EDUCATION": "教育程度",
    "MARRIAGE": "婚姻状况",
    "AGE": "年龄",
    "PAY_0": "还款状态-上月",
    "PAY_2": "还款状态-2月前",
    "PAY_3": "还款状态-3月前",
    "PAY_4": "还款状态-4月前",
    "PAY_5": "还款状态-5月前",
    "PAY_6": "还款状态-6月前",
    "BILL_AMT1": "账单金额-上月",
    "BILL_AMT2": "账单金额-2月前",
    "BILL_AMT3": "账单金额-3月前",
    "BILL_AMT4": "账单金额-4月前",
    "BILL_AMT5": "账单金额-5月前",
    "BILL_AMT6": "账单金额-6月前",
    "PAY_AMT1": "还款金额-上月",
    "PAY_AMT2": "还款金额-2月前",
    "PAY_AMT3": "还款金额-3月前",
    "PAY_AMT4": "还款金额-4月前",
    "PAY_AMT5": "还款金额-5月前",
    "PAY_AMT6": "还款金额-6月前",
}

TARGET = "default_payment"
TARGET_CN = "是否违约"

PAY_COLUMNS: tuple[str, ...] = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")

# 类别型特征（其余视为数值型）
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
)

# PAY_* 还款状态：<=0 视为正常；1 延迟 1 个月；>=2 视为严重延迟
PAY_MAP: dict[int, int] = {-2: 0, -1: 0, 0: 0, 1: 1}

# 类别取值 -> 中文语义标签
CATEGORY_LABELS: dict[str, dict[str, str]] = {
    "SEX": {"1": "男", "2": "女"},
    "EDUCATION": {"1": "研究生", "2": "大学", "3": "高中", "4": "其他"},
    "MARRIAGE": {"1": "已婚", "2": "单身", "3": "其他"},
}
PAY_LABELS: dict[str, str] = {"0": "正常（≤0）", "1": "延迟 1 月", "2": "严重延迟（≥2）"}


class SchemaError(ValueError):
    """数据或字段不符合约定。"""


def feature_columns() -> list[str]:
    """建模特征列（固定顺序，不含目标列）。"""
    return list(FEATURE_COLUMNS)


def cn_name(feature: str) -> str:
    """特征英文名 -> 中文名。"""
    return FEATURE_CN.get(feature, feature)


def category_label(feature: str, key: str) -> str:
    """类别取值 key -> 语义标签。"""
    if feature in PAY_COLUMNS:
        return PAY_LABELS.get(key, key)
    return CATEGORY_LABELS.get(feature, {}).get(key, key)


def map_pay_series(s: pd.Series) -> pd.Series:
    """把 PAY_* 原始值映射为 0=正常 / 1=延迟1月 / 2=严重延迟；缺失直接报错。"""
    values = pd.to_numeric(s, errors="coerce")
    if values.isna().any():
        raise SchemaError(f"还款状态列 {getattr(s, 'name', '?')} 存在缺失或非数值")
    numeric = values.to_numpy(dtype=float)
    mapped = np.where(numeric <= 0, 0, np.where(numeric == 1, 1, 2))
    return pd.Series(mapped.astype(int), index=s.index, name=s.name)


def validate_frame(df: pd.DataFrame, *, require_target: bool = True) -> None:
    """校验建模数据框：列齐全、特征为有限数值、目标为 0/1。"""
    if not isinstance(df, pd.DataFrame):
        raise SchemaError("输入必须是 pandas.DataFrame")
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"缺少特征列: {missing}")
    if require_target and TARGET not in df.columns:
        raise SchemaError(f"缺少目标列: {TARGET}")

    # 缺失值
    na_cols = [c for c in FEATURE_COLUMNS if df[c].isna().any()]
    if na_cols:
        raise SchemaError(f"特征存在缺失值: {na_cols}")

    # 数值类型与有限性
    for c in FEATURE_COLUMNS:
        try:
            values = pd.to_numeric(df[c], errors="raise").to_numpy(dtype=float)
        except (ValueError, TypeError) as exc:
            raise SchemaError(f"特征 {c} 含非数值内容") from exc
        if not np.isfinite(values).all():
            raise SchemaError(f"特征 {c} 含无穷值")

    if require_target:
        target = pd.to_numeric(df[TARGET], errors="coerce")
        if target.isna().any():
            raise SchemaError(f"目标列 {TARGET} 存在缺失或非数值")
        bad = sorted(set(target.unique()) - {0, 1})
        if bad:
            raise SchemaError(f"目标列 {TARGET} 只能取 0/1，发现: {bad}")
