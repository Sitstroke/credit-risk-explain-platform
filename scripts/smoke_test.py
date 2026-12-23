# -*- coding: utf-8 -*-
"""端到端冒烟测试：训练评分卡 → 样本外评估 → SHAP 全局/局部解释 → 输出示例图。

输出写入 artifacts/（不覆盖受版本控制的文件），不访问网络。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib.pyplot as plt  # noqa: E402

from creditrisk.config import ARTIFACTS_DIR  # noqa: E402
from creditrisk.data.loader import load_dataset  # noqa: E402
from creditrisk.data.schema import FEATURE_COLUMNS  # noqa: E402
from creditrisk.training import fit_pipeline  # noqa: E402
from creditrisk.viz.fonts import set_chinese_font  # noqa: E402


def main() -> int:
    set_chinese_font()
    t0 = time.time()
    dataset = load_dataset()
    bundle = fit_pipeline(
        dataset.df, data_sha256=dataset.meta.sha256_csv if dataset.meta else None
    )
    print(f"[1] 流水线完成，耗时 {time.time() - t0:.2f}s；切分：{bundle.report.split_sizes}")
    for name in ("train", "validation", "test"):
        m = getattr(bundle.report, name)
        print(f"    {name}: AUC={m.auc:.4f} KS={m.ks:.4f} Brier={m.brier:.4f}")

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    model, explainer = bundle.model, bundle.explainer

    X = dataset.df.loc[:, list(FEATURE_COLUMNS)]
    sample = X.sample(min(2000, len(X)), random_state=42)
    sv = explainer.shap_values(sample)
    fig = explainer.plot_global_bar_from_values(sv)
    fig.savefig(ARTIFACTS_DIR / "shap_bar.png", dpi=100)
    plt.close(fig)
    print(f"[2] 全局 bar 图 -> {ARTIFACTS_DIR / 'shap_bar.png'}")

    X_woe = model.transform_to_woe(sample)
    fig2 = explainer.plot_beeswarm_from_values(sv, X_woe)
    fig2.savefig(ARTIFACTS_DIR / "shap_beeswarm.png", dpi=100)
    plt.close(fig2)
    print(f"[3] 全局 beeswarm 图 -> {ARTIFACTS_DIR / 'shap_beeswarm.png'}")

    row = dataset.df.iloc[0][list(FEATURE_COLUMNS)]
    expl = explainer.explain(row.to_frame().T)
    proba, score = float(expl.proba[0]), float(expl.score[0])
    fig3 = explainer.plot_waterfall(expl.explanations[0])
    fig3.savefig(ARTIFACTS_DIR / "waterfall_example.png", dpi=100)
    plt.close(fig3)
    print(f"[4] 样本0 违约概率={proba:.4f} 信用评分={score:.2f}")

    print("[5] 分数分解（前 5）：")
    print(explainer.reason_table(expl.explanations[0], row).head(5).to_string(index=False))
    print("[6] 自然语言说明：")
    for line in explainer.reason_text(expl.explanations[0], row, proba, score):
        print("    " + line)

    scores = model.predict_score(X)
    print(f"[7] 全量评分范围: {scores.min():.1f} ~ {scores.max():.1f}")
    print("端到端验证通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
