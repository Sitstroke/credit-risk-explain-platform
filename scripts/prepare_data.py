# -*- coding: utf-8 -*-
"""
数据准备脚本：将 UCI「default of credit card clients」xls 数据转为干净的 CSV。

用法：
    python scripts/prepare_data.py

产物：
    data/credit_card_clean.csv  —— 清洗后的建模数据集（utf-8-sig 编码，Excel 可直接打开）

如果 xls 文件不存在（例如换机器后没带数据），脚本会回退到内置的
模拟数据生成器，保证整个平台仍然可以运行演示。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# 原始 xls 文件的两个候选名
XLS_CANDIDATES = [
    DATA_DIR / "default of credit card clients.xls",
    DATA_DIR / "default_of_credit_card_clients.xls",
]

OUT_CSV = DATA_DIR / "credit_card_clean.csv"

# 建模使用的中文特征名（用于界面展示）
FEATURE_CN = {
    "LIMIT_BAL": "信用额度(台币)",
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


def load_raw_xls() -> pd.DataFrame | None:
    """读取原始 xls 数据；失败返回 None。"""
    for path in XLS_CANDIDATES:
        if path.exists():
            df = pd.read_excel(path, header=1)
            return df
    return None


def generate_synthetic_data(n: int = 30000, seed: int = 42) -> pd.DataFrame:
    """模拟数据生成器：无 xls 时回退使用（仅供演示，勿用于真实业务）。"""
    rng = np.random.default_rng(seed)
    n = int(n)

    limit_bal = rng.integers(10000, 1000000, n)
    sex = rng.integers(1, 3, n)
    education = rng.choice([1, 2, 3, 4], n, p=[0.15, 0.45, 0.35, 0.05])
    marriage = rng.choice([1, 2, 3], n, p=[0.45, 0.5, 0.05])
    age = rng.integers(21, 65, n)
    pay = rng.integers(-1, 8, size=(n, 6))  # 6 期还款状态

    logit = (
        -4.0
        + 0.9 * (pay[:, 0] > 0)
        + 0.6 * (pay[:, 1] > 0)
        + 0.4 * (pay[:, 2] > 0)
        + 0.25 * np.log1p(limit_bal) / 6.0
        - 0.3 * (limit_bal > 300000)
        + 0.2 * (education == 4)
        - 0.15 * np.log(age - 19)
        + rng.normal(0, 1.0, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    default = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(
        {
            "ID": np.arange(1, n + 1),
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,
        }
    )
    for i in range(6):
        df[f"PAY_{i if i == 0 else i + 1}"] = pay[:, i]
        df[f"BILL_AMT{i + 1}"] = rng.integers(0, 200000, n)
        df[f"PAY_AMT{i + 1}"] = rng.integers(0, 150000, n)
    df[TARGET] = default
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名、删除 ID、做基础清洗。"""
    df = df.rename(columns={"default payment next month": TARGET})
    df = df.drop(columns=["ID"], errors="ignore")
    df[TARGET] = df[TARGET].astype(int)
    # 教育程度 0 / 5 / 6 归并为「其他」(4)
    if "EDUCATION" in df.columns:
        df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3]), 4)
    # 婚姻状况 0 归并为「其他」(3)
    if "MARRIAGE" in df.columns:
        df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2]), 3)
    return df


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    raw = load_raw_xls()
    if raw is not None:
        df = clean(raw)
        print(f"使用真实 UCI 数据: {df.shape[0]} 行 x {df.shape[1]} 列")
    else:
        df = clean(generate_synthetic_data())
        print(f"xls 不存在，使用【模拟数据】: {df.shape[0]} 行 x {df.shape[1]} 列")
        print("提示: 下载原始数据放入 data/ 目录后重新运行本脚本即可切换为真实数据。")

    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存: {OUT_CSV}")
    print(f"违约样本占比: {df[TARGET].mean():.2%}")


if __name__ == "__main__":
    sys.exit(main())
