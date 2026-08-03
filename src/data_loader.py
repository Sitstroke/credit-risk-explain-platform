# -*- coding: utf-8 -*-
"""数据加载模块。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "credit_card_clean.csv"

# 中文特征名（界面展示用）
FEATURE_CN = {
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

# 类别型特征（其余视为数值型）
CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """加载清洗后的建模数据。"""
    path = Path(path) if path else DEFAULT_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"数据文件不存在: {path}\n"
            "请先运行: python scripts/prepare_data.py 生成数据。"
        )
    df = pd.read_csv(path, encoding="utf-8-sig")
    df[TARGET] = df[TARGET].astype(int)
    return df


def get_feature_columns() -> list[str]:
    """返回建模特征列（不含目标列）。"""
    return [c for c in FEATURE_CN.keys()]


def cn_name(feature: str) -> str:
    """特征英文名 -> 中文名。"""
    return FEATURE_CN.get(feature, feature)
