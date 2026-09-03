---
name: synth-did
description: 基于合成双重差分法 (Synthetic Difference-in-Differences, SDID, or Synthetic DID) 的全量评估 / 因果推断分析。接受面板数据 + 指定格式 JSON 配置输入，支持多指标、多处理单元、区块设计与交错采用 (staggered adoption)，智能体先审查修复数据质量再运行脚本，输出三段式 Markdown 报告（含趋势图、权重图、ATT 估计表）。
---

# Synthetic Difference-in-Differences (SDID) 分析

**脚本只做执行，审查和修复由智能体完成。**

估计器实现适配自 [synthdid.py](https://github.com/d2cml-ai/synthdid.py)（Arkhangelsky et al., 2021, AER；staggered adoption 遵循 Clarke et al., 2023），已 vendor 进 `scripts/sdid.py`，无需 pip 安装 synthdid 包。

## 触发场景

当用户提到以下关键词时，智能体调用此技能：

- "合成双重差分"
- "SDID"
- "synthetic difference-in-differences"
- "synthetic DID"
- "synth-did"
- "synthdid"

## Workflow

### Step 0: 技能安装 & 环境检查

按照 INSTALLATION.md 的要求，执行安装和检查。特别注意 Python 版本强制要求 3.10 及以上。

#### 检查结果汇总

检查完成后，汇总输出如下格式：

```
## 环境检查结果

| 检查项 | 状态 |
|--------|------|
| synth-did 技能 | 已安装 |
| Python 环境 | Python 3.x.x (3.10+) |
| pandas | 已安装 |
| numpy | 已安装 |
| scipy | 已安装 |
| matplotlib | 已安装 |

所有依赖检查通过，开始执行分析流程。
```

### Step 1: 收集评估信息

若用户未指定 JSON 配置文件，则展示以下内容给用户，让其按此规范填写（**不要在用户未指定的情况下自行猜测输入文件是什么**）：

```jsonc
{
  // ===== 必选字段 =====

  "evaluation_design": {            // 评估方案设计（必选）
    "aa_period": [                   // AA期（干预前）[开始, 结束]
      "2025-01-01",
      "2025-01-14"
    ],
    "ab_period": [                   // AB期（干预后）[开始, 结束]
      "2025-01-15",
      "2025-01-30"
    ]
  },

  "metric_info": [                  // 评估指标列表（必选，仅支持原子指标）
    {
      "name": "订单量",               // 指标含义（在报告中显示的名称）
      "type": "原子指标",             // 指标类型（当前仅支持 "原子指标"）
      "field": "order_count"         // 原子指标列名
    }
  ],

  "column_mapping": {              // 数据源列名映射（必选）
    "id_column": "city_id",         // 单元标识列名
    "treatment_indicator_column": "treatment",  // 干预指示列名（0-1 变量）
    "date_column": "date"           // 日期列名
  },

  "data": "data.csv",              // 数据源：CSV 路径 或 SQL 语句（含空格则视为 SQL）

  // ===== 可选字段 =====

  "covariates": {                  // 协变量（可选，用于提高估计精度）
    "numeric": ["temperature"],   // 数值型协变量
    "categorical": ["city_tier"]  // 类别型协变量（自动转为哑变量，drop-first 基准水平）
  },
  "cov_method": "optimized",       // 协变量调整方式："optimized"（默认）或 "projected"

  "inference": {                   // 标准误推断（可选）
    "method": "placebo",           // "placebo"（默认，处理单元少时推荐）/ "bootstrap"（处理单元多时推荐）/ "jackknife"（要求每个干预队列 ≥2 个处理单元）/ "none"
    "n_reps": 200                  // 重抽样次数（placebo/bootstrap）
  },

  "background": {                  // 背景信息（可选，仅用于报告展示，不影响评估结果）
    "treated_unit_info": "前20个城市",
    "control_units_info": "后30个城市",
    "business_background": "评估城市政策对业务指标的影响",
    "business_objective": "量化政策干预的因果效应，支持后续运营决策",
    "policy_change": "2025年1月15日起实施新政策"
  }
}
```

将用户填写的 JSON 保存为 `config.json`，供后续分析使用。

> **重要：** 当前版本**仅支持原子指标**。若用户要求评估复合指标（比率型指标），请告知：SDID 对复合指标没有像 Ratio-DID 那样的专门评估处理（待后续迭代），脚本遇到 `"type": "复合指标"` 会**显式报错中止**；复合指标评估请改用 `diff-in-diff` 技能。

在有了明确的标准化 JSON 输入后，智能体执行以下步骤：
读入 JSON → 若 `data` 为字符串：包含空格且含 `SELECT`/`FROM` 关键词则视为 SQL，调用 `sql_executor.py` 从 bigdata 拉取结果写为 CSV；否则视为 CSV 路径读取 → 确认 `column_mapping`, `metric_info[].field`, `covariates`。

> **SQL 数据源前提：** 需本地浏览器（Chrome / Edge / Arc）已登录 `bigdata.xiaojukeji.com`，且 `scripts/get_ddc_cookie.py` 能正常获取 DDC ticket。SQL 建议使用列别名（`SELECT city_id, date, treatment, order_count FROM ...`），避免 `SELECT *`。

> **注意：** SDID 要求面板数据。数据中必须包含 0-1 干预指示变量，且为**吸收态**（单元从 0 变 1 后保持 1）。支持**区块设计**（所有处理单元在同一时间干预）与**交错采用**（不同处理单元在 AB 期内不同时间干预），以 CSV 干预指示列为准。

### Step 2: 审查并修复 CSV

以下步骤中，**禁止更改 JSON 配置 `data` 以外的字段**；如需修复，**复制一份 CSV 数据文件，并对新的 CSV 进行修改**。

**总体目标：** 让 CSV 格式规范，确保 `date_column` 的值能与 JSON `aa_period`/`ab_period` 字段比较，`treatment_indicator_column` 为 0-1 数值且满足吸收态（处理组单元仅在干预后为 1，干预前与其余单元恒为 0）。

先用以下命令快速诊断（**即使快速诊断未显示问题，也不能跳过后续的审查步骤**）：

```python
import pandas as pd
df = pd.read_csv("data.csv")
print("date:", df[date_col].dtype, df[date_col].head(3).tolist())
print("treated:", df[treated_col].value_counts().to_dict())
print("treated units:", df[df[treated_col].astype(str).str.lower().isin(['true','1'])][id_col].unique().tolist())
print("dup unit-time:", int(df.duplicated(subset=[id_col, date_col]).sum()))
print("outcome cols:", {v: df[v].dtype for v in outcome_vars})
print("nulls:", df.isnull().sum().to_dict())
```

**步骤 1 — 日期列：** 结合 `aa_period`、`ab_period`、CSV 日期列名和日期数据理解日期列语义，尝试转为可与 AA/AB 期比较的格式。失败则报错。

**步骤 2 — 干预时间与吸收态：** 以 CSV 的干预指示列（0-1 值）为准确定评估对象。`ab_period[0]` 为最早干预开始时间，确保 CSV 中处理组在干预前为 0、干预后为 1，且每个单元干预列从 0 变 1 后不再变回 0（吸收态）。不同处理单元可在 AB 期内的不同时间点开始干预（staggered adoption），脚本会自动按队列分解 ATT。若处理组在 AA 期内已为 1，说明干预时间早于 `ab_period[0]`，需修正干预列或调整期间设置。

**注意：** JSON 的 AA/AB 期区间必须是 CSV 数据时间范围的子集。CSV 中无任何处理组（干预列全为 0）则报错。

**步骤 3 — 干预列格式合规：** 确保为 0/1 整数或布尔型（`True`/`False`→`1`/`0`，`Yes`/`No`→`1`/`0`）。全为空或缺失则报错。

**步骤 4 — 结果变量列检查：** 确保 `metric_info` 中各指标对应的列存在且为数值类型。缺失列则报错。同一单元-时间出现多行时，脚本会对结果变量按均值聚合、对干预列取 max、对类别协变量取首个值（并打印提示）；若该语义不符合业务逻辑，请在审查阶段先行聚合。

**步骤 4.5 — 协变量列检查（如配置）：** 数值型协变量需为数值类型；类别型协变量自动按 drop-first 转为哑变量（排序后的首个水平为基准水平）。注意两类风险：
- **处理组独占水平：** 若某类别水平只出现在处理组单元中，其哑变量与干预指示共线，会吸收处理效应——脚本会打印 WARNING，应移除该协变量或合并水平。
- **时间不变类别 + projected：** 不随时间变化的类别协变量在 `cov_method="projected"` 下会被 TWFE 回归的单元固定效应吸收（脚本打印 INFO），不影响结果；如需其发挥作用可改用 `optimized`。

**步骤 5 — 单元格级缺失值检查：** 检查结果变量列与协变量列是否存在单元格级缺失（NaN/NA/空值/整行缺失），并观察缺失是否集中于特定处理组或特定时期。

- **若无缺失：** 直接进入 Step 3。
- **若有缺失：** 向用户汇报缺失情况（各列缺失数量、缺失在处理组/对照组及 AA/AB 期上的分布模式），并请用户结合业务逻辑选择处理方式：
  - 线性插值（按单元内时间序列插值）——**脚本默认行为**：数值列自动插值、类别列单元内前后填充（ffill/bfill），丢弃仍无法修复的对照单元，并在报告中披露
  - 全 0 填充（将缺失值替换为 0）
  - 剔除单元（删除含缺失的整个单元，维持面板结构）
  - 剔除时期（删除含缺失的整个时期，维持样本量）
  - 其他自定义方式（由用户描述）

  除脚本默认插值外，其余方式均需智能体复制并修改 CSV 后进入 Step 3。
- **必须提醒用户：** SDID 的权重求解与 ATT 计算基于完整的单元×时间结果矩阵，任何残留缺失都会使该指标评估**显式报错中止**；处理组单元存在无法修复的缺失（如整段序列为空）时脚本同样报错中止。

**兜底：** 尽最大努力修复；仅当 `aa_period`/`ab_period` 缺失或处理单元完全不可确定时向用户报错。

### Step 3: 执行分析

若用户未指定输出目录，则默认为智能体当前工作目录下的 `sdid_output/`。执行分析脚本：

```bash
python3 scripts/run_analysis.py --input <config.json> --output-dir <dir> [--seed 42] [--vcov-method placebo|bootstrap|jackknife|none] [--n-reps 200] [--compare] [--no-event-study] [--bonferroni]
```

命令行 `--vcov-method` / `--n-reps` 会覆盖 JSON `inference` 字段。其余开关仅由命令行控制（不在 JSON 配置中）：`--compare` 额外报告 SC / DID 点估计作为参考（默认不报告）；`--no-event-study` 关闭事前平行趋势诊断（默认开启）；`--bonferroni` 开启事前逐期检验的 Bonferroni 多重检验修正（默认关闭）。

### Step 4: 展示结果

三段式 Markdown 报告：背景 → 评估方案 → 评估分析（含趋势图、单元/时间权重、P-value、事前平行趋势诊断、分队列 ATT 分解）。

事前平行趋势诊断采用 Clarke et al. (2023) 推荐的 SDID 事件研究法（默认开启）：δ_t =（当期组间差距）−（λ 加权的事前基线组间差距），SE 来自与主推断相同的重抽样方案（placebo / bootstrap / jackknife），置信区间按 2-sigma 法则构造。判定规则与 diff-in-diff 一致：逐期检验事前 δ_t（α=0.05），显著期数为 0 → 通过，否则存疑。Bonferroni 多重检验修正默认关闭。

## Output

| 文件 | 说明 |
|------|------|
| `sdid_report.md` | 三段式报告 |
| `sdid_trend_{指标}.png` | 处理组 vs 合成对照时间趋势图（含 AA 期时间权重阴影；staggered 设计按队列分子图） |
| `sdid_weights_{指标}.png` | 对照单元 ω 权重 + AA 期 λ 时间权重图 |
| `sdid_event_{指标}.png` | SDID 事件研究图（δ_t 散点折线 + 2-sigma 灰色置信域；staggered 设计含分队列细线） |
| `sdid_event_study_{指标}.csv` | 事件研究逐期 δ / SE / 置信区间 / p 值表 |
| `sdid_unit_weights_{指标}.csv` | 对照单元权重表 |
| `sdid_time_weights_{指标}.csv` | AA 期时间权重表 |
| `sdid_estimates.csv` | ATT / 标准误 / t / p-value 估计结果汇总表 |
