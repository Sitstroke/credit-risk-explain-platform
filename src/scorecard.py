# -*- coding: utf-8 -*-
"""
评分卡核心模块。

完整实现银行信用评分卡的建模链路：
    变量分箱 → WOE 编码 → IV 特征筛选 → 逻辑回归 → 标准评分刻度(offset/factor)

评分刻度约定（可在构造时调整）：
    基准分 base_points = 600 分 对应 odds = 1:50（违约概率约 1.96%）
    PDO = 20：odds 每翻一倍，评分增加 20 分
    评分公式：score = offset - factor * ln(odds)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from data_loader import CATEGORICAL_FEATURES, cn_name

LN2 = math.log(2)

# PAY_* 还款状态：-2/-1/0 视为正常；1 延迟 1 个月；>=2 视为严重延迟
PAY_MAP = {-2: 0, -1: 0, 0: 0, 1: 1}


@dataclass
class BinInfo:
    """单个特征分箱后的信息。"""

    feature: str
    bins: list[tuple[str, str]] = field(default_factory=list)  # (箱标签, 区间描述)
    woe: dict[str, float] = field(default_factory=dict)  # 箱标签 -> WOE
    iv: float = 0.0
    bad_rate_by_bin: dict[str, float] = field(default_factory=dict)
    count_by_bin: dict[str, int] = field(default_factory=dict)
    is_categorical: bool = False


class ScorecardModel:
    """评分卡模型。"""

    def __init__(
        self,
        n_bins: int = 6,
        base_points: float = 600.0,
        target_odds: float = 50.0,
        pdo: float = 20.0,
        min_iv: float = 0.02,
        random_state: int = 42,
    ):
        self.n_bins = n_bins
        self.base_points = base_points
        self.target_odds = target_odds
        self.pdo = pdo
        self.min_iv = min_iv
        self.random_state = random_state

        self.bin_infos: dict[str, BinInfo] = {}
        self.selected_features: list[str] = []
        self.model: LogisticRegression | None = None
        self.factor: float = 0.0
        self.offset: float = 0.0
        self.intercept_: float = 0.0
        self.coef_: dict[str, float] = {}
        self.feature_iv_: pd.Series | None = None
        self.train_metrics_: dict = {}

    # ------------------------------------------------------------------ 分箱
    def _bin_numeric(self, s: pd.Series) -> tuple[list[str], dict[str, str]]:
        """等频分箱（qcut），返回 (箱标签列表, 标签->区间描述)。"""
        n = self.n_bins
        # 去重后的分位数（重复边界会导致箱数减少）
        try:
            bins = pd.qcut(s, q=min(n, s.nunique()), duplicates="drop")
        except ValueError:
            # 极端情况（如所有值相同）：单箱
            bins = pd.Series(["全部"], index=s.index)
        labels = [str(b) for b in bins]
        desc = {str(b): str(b) for b in pd.unique(bins)}
        return labels, desc

    def _bin_categorical(self, s: pd.Series) -> tuple[list[str], dict[str, str]]:
        """类别特征：每个取值一箱。"""
        labels = [str(v) for v in s]
        desc = {str(v): str(v) for v in sorted(s.unique())}
        return labels, desc

    def _compute_woe_iv(self, labels: list[str], y: pd.Series) -> tuple[dict, dict, dict, float]:
        """按箱计算 good/bad、WOE、IV。WOE = ln(坏占比 / 好占比)。"""
        df = pd.DataFrame({"bin": labels, "y": y.values})
        tab = (
            df.groupby("bin")["y"]
            .agg(count="count", bad="sum")
            .reset_index()
        )
        tab["good"] = tab["count"] - tab["bad"]
        good_tot = tab["good"].sum() + 0.5 * len(tab)
        bad_tot = tab["bad"].sum() + 0.5 * len(tab)
        woe: dict[str, float] = {}
        bad_rate: dict[str, float] = {}
        count_map: dict[str, int] = {}
        iv = 0.0
        for _, row in tab.iterrows():
            g = row["good"] + 0.5
            b = row["bad"] + 0.5
            good_pct = g / good_tot
            bad_pct = b / bad_tot
            w = math.log(bad_pct / good_pct) if bad_pct > 0 and good_pct > 0 else 0.0
            woe[str(row["bin"])] = w
            bad_rate[str(row["bin"])] = row["bad"] / row["count"]
            count_map[str(row["bin"])] = int(row["count"])
            iv += (bad_pct - good_pct) * w
        return woe, bad_rate, count_map, float(iv)

    # ------------------------------------------------------------------ 主流程
    @staticmethod
    def preprocess_pay(X: pd.DataFrame) -> pd.DataFrame:
        """把 PAY_* 映射为 0=正常 / 1=延迟1月 / 2=严重延迟。"""
        X = X.copy()
        for c in X.columns:
            if c.startswith("PAY_"):
                X[c] = X[c].map(PAY_MAP).fillna(2).astype(int)
        return X

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ScorecardModel":
        X = self.preprocess_pay(X)
        y = pd.Series(np.asarray(y), index=X.index)

        # 1) 分箱 + WOE/IV
        iv_records: list[tuple[str, float]] = []
        for feat in X.columns:
            is_cat = feat in CATEGORICAL_FEATURES
            labels, desc = self._bin_categorical(X[feat]) if is_cat else self._bin_numeric(X[feat])
            woe, bad_rate, count_map, iv = self._compute_woe_iv(labels, y)
            self.bin_infos[feat] = BinInfo(
                feature=feat,
                bins=[(k, desc[k]) for k in sorted(desc)],
                woe=woe,
                iv=iv,
                bad_rate_by_bin=bad_rate,
                count_by_bin=count_map,
                is_categorical=is_cat,
            )
            iv_records.append((feat, iv))

        self.feature_iv_ = (
            pd.Series(dict(iv_records)).sort_values(ascending=False).rename("IV")
        )
        # 2) IV 特征筛选
        self.selected_features = [f for f, iv in iv_records if iv >= self.min_iv]

        # 3) WOE 矩阵 + 逻辑回归
        X_woe = self.transform_to_woe(X)
        lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=self.random_state)
        lr.fit(X_woe, y)
        self.model = lr
        self.coef_ = dict(zip(self.selected_features, lr.coef_[0]))
        self.intercept_ = float(lr.intercept_[0])

        # 4) 评分刻度
        self.factor = self.pdo / LN2
        self.offset = self.base_points - self.factor * math.log(self.target_odds)

        # 5) 训练集指标
        proba = lr.predict_proba(X_woe)[:, 1]
        self.train_metrics_ = {
            "auc": float(roc_auc_score(y, proba)),
            "ks": float(self._compute_ks(y, proba)),
            "default_rate": float(y.mean()),
            "n_selected": len(self.selected_features),
            "iv_total": float(self.feature_iv_.sum()),
        }
        return self

    @staticmethod
    def _compute_ks(y: pd.Series, proba: np.ndarray) -> float:
        order = np.argsort(-proba)
        y_sorted = np.asarray(y)[order]
        n = len(y_sorted)
        n_bad = y_sorted.sum()
        n_good = n - n_bad
        cum_bad = np.cumsum(y_sorted) / n_bad
        cum_good = np.cumsum(1 - y_sorted) / n_good
        return float(np.max(np.abs(cum_bad - cum_good)))

    # ------------------------------------------------------------------ 转换
    def transform_to_woe(self, X: pd.DataFrame) -> pd.DataFrame:
        """把原始特征矩阵映射为 WOE 矩阵（仅入选特征列）。"""
        X = self.preprocess_pay(X)
        out = pd.DataFrame(index=X.index)
        for feat in self.selected_features:
            info = self.bin_infos[feat]
            labels = X[feat].astype(str) if info.is_categorical else self._bin_numeric(X[feat])[0]
            out[feat] = [info.woe.get(str(l), 0.0) for l in labels]
        return out

    # ------------------------------------------------------------------ 预测
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "模型未训练，请先调用 fit()"
        X_woe = self.transform_to_woe(X)
        return self.model.predict_proba(X_woe)[:, 1]

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """标准信用评分（分数越高风险越低）。"""
        assert self.model is not None, "模型未训练，请先调用 fit()"
        X_woe = self.transform_to_woe(X)
        log_odds = self.model.decision_function(X_woe)  # ln(odds)
        return self.offset - self.factor * log_odds

    def score_components(self, X: pd.DataFrame) -> pd.DataFrame:
        """返回每个入选特征对每个样本的【分数贡献】（-factor * coef * woe）。"""
        assert self.model is not None, "模型未训练，请先调用 fit()"
        X_woe = self.transform_to_woe(X)
        comp = pd.DataFrame(index=X.index)
        for feat in self.selected_features:
            comp[feat] = -self.factor * self.coef_[feat] * X_woe[feat]
        return comp

    # ------------------------------------------------------------------ 评分卡表
    def get_scorecard_table(self) -> pd.DataFrame:
        """生成评分卡明细表：特征 | 分箱 | 样本数 | 违约率 | WOE | IV | 回归系数 | 分数贡献。"""
        rows: list[dict] = []
        for feat in self.selected_features:
            info = self.bin_infos[feat]
            coef = self.coef_.get(feat, 0.0)
            for label, desc in info.bins:
                woe = info.woe.get(label, 0.0)
                rows.append(
                    {
                        "特征": cn_name(feat),
                        "特征代码": feat,
                        "分箱": desc,
                        "样本数": info.count_by_bin.get(label, 0),
                        "违约率": round(info.bad_rate_by_bin.get(label, 0.0), 4),
                        "WOE": round(woe, 4),
                        "IV": round(info.iv, 4),
                        "回归系数": round(coef, 4),
                        "分数贡献": round(-self.factor * coef * woe, 1),
                    }
                )
        return pd.DataFrame(rows)

    def get_base_score(self) -> float:
        """基准分：截距对应的分数。"""
        return self.offset - self.factor * self.intercept_

    # ------------------------------------------------------------------ 持久化
    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "ScorecardModel":
        return joblib.load(path)
