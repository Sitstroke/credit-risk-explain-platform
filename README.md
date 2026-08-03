# 🏦 风控决策解释平台（Credit Risk Scorecard + SHAP）

一个面向金融科技学生的**完整可运行**项目：用标准的银行信用评分卡建模链路
（分箱 → WOE/IV → 逻辑回归 → 评分刻度），再叠加 **SHAP 可解释性分析**，
做成一个交互式 **Streamlit Web 平台**，让风控人员能直观看到
**"这个客户为什么被拒/通过"**。

> 数据：UCI「default of credit card clients」台湾信用卡违约数据集（30000 样本，23 特征）

---

## ✨ 功能一览

| 页面 | 功能 |
|---|---|
| 📊 数据概览 | 数据集说明、违约率分布、数据预览 |
| 🏦 评分卡构建 | 分箱/WOE/IV 全流程、AUC/KS 指标、IV 排序、评分卡明细表、评分分布 |
| 🔍 全局解释 | SHAP 变量重要性 bar 图、beeswarm 分布图 |
| 🧑 单客户审批解释 | 输入/随机抽取客户 → 违约概率 + 信用评分 + 审批结论 + waterfall 图 + 分数分解 + 自然语言说明 |
| 📈 A 股量化分析 | akshare 拉取真实 A 股行情 → K 线/均线/RSI/MACD → 个股多因子评分 → 双均线策略回测 |

---

## 🚀 快速开始

```bash
# 1. 进入项目目录
cd credit-risk-explain-platform

# 2. （可选）创建虚拟环境
python -m venv .venv
# Windows: .venv\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 准备数据（真实 UCI 数据或自动生成模拟数据）
python scripts/prepare_data.py

# 5. 启动平台
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。

> 提示：`data/default of credit card clients.xls` 已随项目提供（真实数据）。
> 若该文件缺失，`prepare_data.py` 会自动用内置模拟数据兜底，平台仍可运行演示。

---

## 📁 目录结构

```
credit-risk-explain-platform/
├── app.py                    # Streamlit 主应用（五个页面）
├── requirements.txt
├── README.md
├── data/
│   ├── default of credit card clients.xls   # 原始 UCI 数据
│   ├── credit_card_clean.csv                # 清洗后的建模数据
│   └── astock_cache/                        # A 股行情缓存（自动生成）
├── scripts/
│   ├── prepare_data.py       # 数据清洗（含模拟数据兜底生成器）
├── src/
│   ├── data_loader.py        # 数据加载、中文特征名
│   ├── scorecard.py          # 评分卡核心：分箱/WOE/IV/LR/评分刻度
│   ├── explain.py            # SHAP 解释器：SHAP 值 ⇄ 分数影响
│   ├── astock.py             # A 股模块：行情拉取/指标/多因子评分/回测
│   └── visualize.py          # 中文字体、IV 图、评分分布图
```

---

## 🧮 方法说明（简历/答辩可讲）

### 1. 评分卡建模链路
1. **分箱**：数值变量等频分箱（`pd.qcut`），类别变量按取值分箱；`PAY_*` 还款状态
   先合并为 0=正常 / 1=延迟1月 / 2=严重延迟。
2. **WOE/IV**：每箱计算 `WOE = ln(坏占比 / 好占比)`（加 0.5 平滑防除零），
   `IV = Σ(坏占比 − 好占比) × WOE`；按 `IV ≥ min_iv` 筛选特征（默认 0.02）。
3. **逻辑回归**：以 WOE 矩阵为输入训练 `LogisticRegression`。
4. **评分刻度**：
   - `factor = PDO / ln(2)`，`offset = 基准分 − factor × ln(基准odds)`
   - 默认 600 分对应 odds=1:50，PDO=20（odds 翻倍加 20 分）
   - `score = offset − factor × ln(odds)`，其中 `ln(odds) = intercept + Σ coefᵢ·WOEᵢ`

### 2. SHAP 可解释性
- 用 `shap.LinearExplainer` 对逻辑回归做精确 Shapley 分解，得到每个特征对
  `ln(odds)` 的贡献 `shapᵢ`。
- **换算为分数影响**：`分数影响ᵢ = −factor × shapᵢ`（正分推高信用分，负分拉低）。
- **全局解释**：bar 图（|SHAP| 均值排序）、beeswarm（方向 + 分布）。
- **局部解释**：waterfall 图、分数分解表、面向业务人员的自然语言结论。

### 3. 演示审批规则（可在 `app.py` 中修改）
- `score ≥ 650` → ✅ 通过；`550 ≤ score < 650` → ⚠️ 人工复核；`< 550` → ❌ 拒绝。

### 4. A 股量化分析模块
- **数据源**：akshare（新浪财经优先，东方财富备选），结果缓存到 `data/astock_cache/`；
  在线数据源不可用时自动回退为模拟行情，保证任何环境可演示。
- **技术指标**：MA5/10/20/60、RSI(14)、MACD(12,26,9)、年化波动率、量比。
- **个股多因子评分**：动量 / 趋势 / 波动 / 量能 / 回撤 五因子加权（0-100 分 + 评级），
  参考了评分卡“分档打分”的思想。
- **双均线回测**：金叉买入/死叉卖出，输出收益、年化、夏普、最大回撤，并与买入持有对比。

---

## 📊 模型效果（默认参数）

| 指标 | 数值（约） |
|---|---|
| AUC | ≈ 0.77 |
| KS | ≈ 0.43 |
| 入选特征 | 8~12 个（IV ≥ 0.02） |

实际数值随分箱数与 IV 阈值略有波动，可在侧边栏调整参数实时重训。

---

## 💡 扩展方向（把它变成你的作品）

1. **接入更多中国数据**：用 `tushare`（需 token）补充财报、北向资金、龙虎榜等数据。
2. **可解释性升级**：加入 LIME 对比、反事实解释（counterfactual）。
3. **自动化报告**：一键导出 PDF/HTML 版「客户审批说明」与「个股分析报告」。
4. **上线部署**：Streamlit 部署到云端（Streamlit Community Cloud / 内网服务器）。
5. **模型对比**：加入 XGBoost/LightGBM，用 SHAP 对比线性与树模型的解释差异。
6. **策略扩展**：把双均线回测升级为多策略对比（动量/网格/止损），加参数寻优。

---

## ⚠️ 免责声明

本项目仅用于**教学与学习演示**，审批阈值、评分刻度均为演示配置，
不构成任何真实的信贷审批建议。真实业务需按监管要求（如巴塞尔协议）标定与验证。
