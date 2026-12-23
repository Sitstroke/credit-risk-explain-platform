# 风控决策解释平台（Credit Risk Scorecard + SHAP）

面向金融科技学习与演示的完整可运行项目：用标准的银行信用评分卡建模链路
（分箱 → WOE/IV → 逻辑回归 → 评分刻度），叠加 **SHAP 可解释性分析**，
做成一个交互式 **Streamlit Web 平台**，展示“这个客户为什么被拒/通过”。

> 数据：UCI「default of credit card clients」台湾信用卡违约数据集（30000 样本，23 特征）

---

## 功能一览

| 页面 | 功能 |
|---|---|
| 数据概览 | 数据集说明、数据来源提示、违约率分布、数据预览 |
| 评分卡构建 | 分箱/WOE/IV 全流程、训练/验证/留出测试三套指标、IV 排序、评分卡明细表、评分分布 |
| 全局解释 | SHAP 变量重要性 bar 图、beeswarm 分布图（确定性抽样并按参数缓存） |
| 单客户审批解释 | 随机抽取/手动输入 → 违约概率 + 信用评分 + 审批结论 + waterfall 图 + 分数分解 + 自然语言说明 |
| A 股量化分析（可选模块） | akshare 拉取行情 → K 线/均线/RSI/MACD → 个股多因子评分 → 双均线策略回测 |

---

## 界面与设计系统

界面沿用 Apple 风格设计系统（大留白、`#f5f5f7` 画布上的纯白卡片、单一主色 `#0071e3`、胶囊按钮，
数据密集区域把次要文字加深到 `#424245`），所有样式集中在 `src/creditrisk/ui/theme.css`，
Streamlit 主题写在 `.streamlit/config.toml`。要点：

- **统一外壳**：页面顶部是「眉题 + 大标题 + 说明 + 信息 chips + 自绘流程插画」的横幅；侧边栏为品牌 logo、
  导航、「决策配置」参数（分箱与筛选 / 评分刻度）、实时审批口径卡（当前刻度下的通过/复核分数与 PD）
  以及「恢复默认参数」按钮。
- **组件层**：`src/creditrisk/ui/components.py` 提供指标卡、提示条、评分弧（拒绝/复核/通过三区间 +
  指针 + 居中分数）、影响条表格与原因卡；动态文本统一做 HTML 转义。
- **操作逻辑**：评分卡页可用分段控件切换 训练集 / 验证集 / 留出测试集 查看指标；单客户页用分段控件
  切换随机抽取与手动输入（手动输入按「基本信息 / 6 期还款状态 / 账单与还款金额」三张卡分组），
  结论区左边是评分弧、右边是结论与三张指标卡，下方瀑布图与原因卡并排；A 股参数从侧栏移到页面内的参数卡，
  并在顶部给出数据来源（在线 / 本地缓存 / 模拟行情）提示。
- **图表主题**：`src/creditrisk/viz/style.py` 统一 Plotly 与 Matplotlib 配色、网格、字号与悬停样式；
  IV 图改为横向棒棒糖图，评分分布图加了均值与阈值参考线；SHAP 图配色统一为蓝→红。
- **动效**：卡片入场淡入上移（60ms 错峰）、按钮与卡片悬停微抬、导航过渡 180ms；
  `prefers-reduced-motion: reduce` 下全部关闭。无自定义前端脚本。
- **素材**：图标（Lucide 0.545.0，ISC）与纸纹贴图（Transparent Textures）下载后放在
  `src/creditrisk/ui/assets/`，品牌 logo、favicon 与两张页头插画为自绘 SVG；运行时不请求外网。
  来源与许可见 `src/creditrisk/ui/assets/CREDITS.md`。
- **审批文案**：决策标签去掉 emoji，改用语义色块与 SVG 图标；解释层新增 `Reason` 结构与
  `reason_items()`，界面卡片与自然语言说明共用同一份排序结果。

---

## 快速开始

```bash
# 1. 进入项目目录
cd credit-risk-explain-platform

# 2. （可选）创建虚拟环境
python -m venv .venv
# Windows: .venv\Scripts\activate

# 3. 安装（核心 + 测试工具）
pip install -e ".[dev]"
# 需要 A 股页面时再安装可选依赖
pip install -e ".[astock]"

# 4. （可选）重建数据与来源记录；data/ 已带清洗后的 CSV
python scripts/prepare_data.py

# 5. 启动平台
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。

> 也可以不执行 `pip install -e .`：`app.py` 与 `scripts/` 在未安装时会临时把 `src/`
> 加入导入路径，`streamlit run app.py` 仍可直接启动；安装后脚本与测试更省心。
> 依赖下限：Python 3.10+、Streamlit 1.49+（页面使用 `width="stretch"`）。

---

## 目录结构

```
credit-risk-explain-platform/
├── app.py                       # 薄入口：页面注册、全局侧边栏
├── pyproject.toml               # 依赖、可选依赖 [astock]/[dev]、pytest/ruff 配置
├── data/
│   ├── default of credit card clients.xls   # 原始 UCI 数据
│   ├── credit_card_clean.csv                # 清洗后的建模数据（列结构不变）
│   └── credit_card_clean.csv.meta.json      # 数据来源记录（来源/行数/指纹）
├── scripts/
│   ├── prepare_data.py          # 数据清洗 + 来源记录写入
│   └── smoke_test.py            # 端到端冒烟，示例图写入 artifacts/
├── src/creditrisk/
│   ├── config.py                # 路径与运行开关
│   ├── data/
│   │   ├── schema.py            # 字段/取值/校验的唯一事实源
│   │   ├── loader.py            # 数据加载、来源记录校验
│   │   └── prepare.py           # 清洗与模拟数据生成
│   ├── scorecard/
│   │   ├── binning.py           # 分箱规则（训练时保存边界/类别映射）
│   │   ├── woe.py               # WOE/IV
│   │   ├── metrics.py           # AUC/KS/Brier
│   │   └── model.py             # 评分卡模型、评分刻度、持久化
│   ├── training.py              # 训练/验证/留出切分、拟合与评估报告
│   ├── decision.py              # 审批策略（PD 阈值口径）
│   ├── explain/
│   │   └── risk_explainer.py    # SHAP 解释、分数影响、原因文本与图
│   ├── viz/{fonts,charts}.py    # 中文字体与 Plotly 图表
│   ├── ui/
│   │   ├── controls.py          # 全局侧边栏参数
│   │   ├── state.py             # 数据/模型/SHAP 缓存
│   │   └── pages/               # 五个页面脚本
│   └── astock/                  # 可选 A 股模块（akshare 惰性导入）
│       ├── market_data.py       # 行情拉取/校验/缓存/模拟兜底
│       ├── indicators.py        # MA/RSI/MACD/波动率/量比
│       ├── scoring.py           # 多因子评分
│       └── backtest.py          # 双均线回测
└── tests/                       # pytest（全部离线）
```

---

## 方法说明

### 1. 评分卡建模链路
1. **分箱**：数值变量在**训练集**上用等频分位数确定边界并保存（含 `-inf/+inf` 端边），
   预测时只按已保存的边界映射，不再根据输入数据重新计算分位数；类别变量按训练集取值建映射，
   未出现过的取值按中性 `WOE = 0` 处理并在界面提示。
2. **WOE/IV**：每箱计算 `WOE = ln(坏占比 / 好占比)`（加 0.5 平滑防除零），
   `IV = Σ(坏占比 − 好占比) × WOE`；按 `IV ≥ min_iv` 筛选特征（默认 0.02）。
3. **逻辑回归**：以 WOE 矩阵为输入训练 `LogisticRegression`（默认 C=1.0）。
4. **评分刻度**：
   - `factor = PDO / ln(2)`，`offset = 基准分 − factor × ln(基准odds)`
   - 默认 600 分对应 odds(好:坏)=50，PDO=20（odds 翻倍加 20 分）
   - `score = offset − factor × ln(odds_bad)`，`ln(odds_bad) = intercept + Σ coefᵢ·WOEᵢ`

### 2. 训练/验证/留出测试与评估口径
- 数据按目标分层切分为 **训练 60% / 验证 20% / 留出测试 20%**（seed=42）。
- 分箱、WOE/IV、特征筛选与逻辑回归**只在训练集拟合**；验证集与留出测试集只用于评估。
- 数据集没有时间字段，无法做真正的跨时间验证（OOT）；界面与文档统一称“留出测试集”，
  不使用“OOT”表述。
- SHAP 背景数据同样取自训练集。

### 3. SHAP 可解释性
- 用 `shap.LinearExplainer` 对逻辑回归做 Shapley 分解，得到每个特征对 `ln(odds)` 的贡献；
  失败时回退到线性模型解析式 `coef × (x − 背景均值)`，两者在测试中校验一致。
- **换算为分数影响**：`分数影响ᵢ = −factor × SHAPᵢ`（正分推高信用分，负分拉低）。
- 可加性恒等式：`信用评分 = 基准分 + Σ分数影响`。
- **全局解释**：bar 图（|SHAP| 均值排序）、beeswarm（方向 + 分布）；默认对 2000 条
  确定性随机样本（seed=42）计算并缓存。
- **局部解释**：一次计算同时给出 waterfall 图、分数分解表与自然语言结论；文本里的特征值
  带分箱语义（如“还款状态-上月：严重延迟（≥2）”）。

### 4. 演示审批策略
- 默认策略沿用旧版分数阈值在参考刻度（600 分 / odds=50 / PDO=20）下的含义：
  `score ≥ 650` 通过、`550 ≤ score < 650` 人工复核、`< 550` 拒绝。
- 内部以 PD 阈值保存（通过 ≤ 0.352%，复核 ≤ 10.16%），调整评分刻度参数后自动换算展示的
  分数阈值，风险口径保持不变。实际部署需按银行风险偏好与监管要求标定。

### 5. A 股量化分析（可选模块）
- **数据源**：akshare（新浪财经优先，东方财富备选）；`akshare` 仅在进入 A 股页面并调用时导入。
- **校验**：股票代码严格匹配 `sh/sz/bj + 6 位数字`，日期必须为合法 `YYYYMMDD` 且开始不晚于结束。
- **缓存**：真实行情缓存到 `data/astock_cache/`，CSV 与 `.meta.json` 成对写入（原子替换）；
  缺少/损坏来源记录的缓存不会命中。模拟行情（几何布朗运动，确定性种子）**不写入缓存**。
- **指标**：MA5/10/20/60、RSI(14)、MACD(12,26,9)、年化波动率、量比。
- **多因子评分**：动量 / 趋势 / 波动 / 量能 / 回撤 五因子加权（0-100 分 + 评级）。
- **双均线回测**：金叉买入/死叉卖出，信号**次日生效**（`position = signal.shift(1)`）；
  输出收益、年化、夏普、最大回撤（以初始资金为基准），并与买入持有对比。

---

## 模型效果（默认参数，重构后实测）

默认参数：`n_bins=6, base_points=600, target_odds=50, pdo=20, min_iv=0.02`，切分 seed=42。

| 数据集 | 样本数 | AUC | KS | Brier |
|---|---|---|---|---|
| 训练集 | 18000 | 0.7711 | 0.4173 | 0.1360 |
| 验证集 | 6000 | 0.7619 | 0.3919 | 0.1382 |
| 留出测试集 | 6000 | 0.7579 | 0.3955 | 0.1392 |

入选特征 14 个（IV ≥ 0.02），IV 总和约 3.85。数值随参数调整变化，界面可实时重训。

---

## 数据来源与模拟兜底

- `data/credit_card_clean.csv` 由原始 xls 清洗得到，清洗过程不改变字段含义与顺序；
  配套的 `credit_card_clean.csv.meta.json` 记录来源、行数、违约率与 CSV 的 sha256。
- 若原始 xls 缺失，`scripts/prepare_data.py` 会生成 **模拟数据**（固定 seed=42），
  并在来源记录与“数据概览”页明确标注“仅供演示，不代表真实客户”。加载时若来源记录缺失、
  无法解析或与 CSV 指纹不一致，会以当前 CSV 为准并显示警告。
- 旧的缺陷修复说明：单客户行预测曾因每次按输入重新计算分位数，导致数值特征（如信用额度）
  的 WOE 恒为 0；现单条与批量预测结果完全一致。

---

## 开发与测试

```bash
# 全量测试（不联网；A 股走离线模拟）
CREDITRISK_ASTOCK_OFFLINE=1 pytest -q

# 代码检查
ruff check .

# 端到端冒烟（指标 + 示例图 -> artifacts/，不覆盖受版本控制的文件）
python scripts/smoke_test.py
```

- 测试覆盖：分箱上下文无关性/越界/未知类别、评分恒等式与单条/批量一致、模型保存加载与版本校验、
  分层切分与无泄漏、SHAP 可加性与原因文本、PD 口径审批策略、数据准备与来源记录、
  A 股输入校验/缓存来源/回测信号滞后、Streamlit `AppTest` 五个页面渲染。
- CI 配置位于 `.github/workflows/ci.yml`（Python 3.10/3.12）。

---

## 与旧版的主要行为差异

1. 单客户审批页的违约概率/评分/解释会与旧版不同——旧版对单条输入重算分位数使数值特征失效，
   现在使用训练集保存的分箱边界，结果与批量预测一致（这是修复，不是参数变化）。
2. 界面展示的 AUC/KS 改为验证集/留出测试集口径（默认参数下留出测试集 AUC ≈ 0.758），
   不再展示训练集内样本指标作为唯一指标。
3. 审批阈值改以 PD 口径保存；默认刻度下与原 650/550 分结论一致，调整基准分/PDO 后仍保持同一风险口径。
4. A 股模块拆为可选包：非法股票代码/日期会被拒绝；模拟行情不再写入缓存；不再改写全局
   `requests` 代理设置；回测支持任意均线周期且信号次日生效。
5. 重命名/新增的接口：`ScorecardParams`/`ScorecardModel`/`RiskExplainer`/`DecisionPolicy`、
   `creditrisk.training.fit_pipeline`、`creditrisk.astock.market_data.fetch_stock_data`（返回
   `MarketData`）。旧的顶层 `src/*.py` 模块、`requirements.txt` 与 `scripts/app_test.py` 已移除。

---

## 扩展方向

1. **接入更多中国数据**：用 `tushare`（需 token）补充财报、北向资金、龙虎榜等数据。
2. **可解释性升级**：加入 LIME 对比、反事实解释（counterfactual）。
3. **自动化报告**：一键导出 PDF/HTML 版“客户审批说明”与“个股分析报告”。
4. **上线部署**：Streamlit 部署到云端（Streamlit Community Cloud / 内网服务器）。
5. **模型对比**：加入 XGBoost/LightGBM，用 SHAP 对比线性与树模型的解释差异。
6. **策略扩展**：把双均线回测升级为多策略对比（动量/网格/止损），加参数寻优。

---

## 免责声明

本项目仅用于**教学与学习演示**，审批阈值、评分刻度均为演示配置，
不构成任何真实的信贷审批建议。真实业务需按监管要求（如巴塞尔协议）标定与验证。
