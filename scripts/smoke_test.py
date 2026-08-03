# -*- coding: utf-8 -*-
"""端到端冒烟测试：训练评分卡 -> SHAP 全局/局部解释 -> 生成示例图。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from data_loader import TARGET, get_feature_columns, load_data  # noqa: E402
from explain import RiskExplainer  # noqa: E402
from scorecard import ScorecardModel  # noqa: E402
from visualize import set_chinese_font  # noqa: E402

set_chinese_font()


def main() -> None:
    t0 = time.time()
    df = load_data()
    X = df[get_feature_columns()]
    y = df[TARGET]

    # 1) 训练评分卡
    sc = ScorecardModel(n_bins=6, min_iv=0.02).fit(X, y)
    print(f"[1] 评分卡训练完成，耗时 {time.time() - t0:.2f}s")
    print(f"    指标: {sc.train_metrics_}")
    print(f"    入选特征({len(sc.selected_features)}): {sc.selected_features}")
    print(f"    factor={sc.factor:.4f} offset={sc.offset:.4f} 基准分={sc.get_base_score():.2f}")

    # 2) 评分卡明细表
    table = sc.get_scorecard_table()
    print(f"[2] 评分卡明细表共 {len(table)} 行，前 8 行：")
    print(table.head(8).to_string(index=False))

    # 3) SHAP 解释器
    expl = RiskExplainer(sc, X)
    print(f"[3] SHAP 解释器就绪，基准分={expl.base_score:.2f}")

    # 4) 全局图
    X_s = X.sample(5000, random_state=1)
    fig = expl.global_bar_plot(X_s)
    fig.savefig(ROOT / "assets" / "shap_bar.png", dpi=100)
    print("[4] 已保存全局 bar 图 -> assets/shap_bar.png")

    fig2 = expl.global_beeswarm(X_s.sample(3000, random_state=1))
    fig2.savefig(ROOT / "assets" / "shap_beeswarm.png", dpi=100)
    print("    已保存 beeswarm 图 -> assets/shap_beeswarm.png")

    # 5) 单客户局部解释
    row = df.iloc[0]
    proba = float(sc.predict_proba(row.to_frame().T)[0])
    score = float(sc.predict_score(row.to_frame().T)[0])
    print(f"[5] 样本0: 违约概率={proba:.4f} 信用评分={score:.2f}")

    fig3 = expl.local_waterfall(row)
    fig3.savefig(ROOT / "assets" / "waterfall_example.png", dpi=100)
    print("    已保存 waterfall 图 -> assets/waterfall_example.png")

    brk = expl.local_score_breakdown(row)
    print("    分数分解（前 5）：")
    print(brk.head(5).to_string(index=False))

    print("    自然语言说明：")
    for line in expl.local_text(row, proba, score):
        print("    " + line)

    # 6) 全量评分分布
    scores = sc.predict_score(X)
    print(f"[6] 全量评分范围: {scores.min():.1f} ~ {scores.max():.1f}")

    print("\n✅ 端到端验证通过，全部 OK！")


if __name__ == "__main__":
    main()
