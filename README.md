# 合成双重差分法 (SDID) 分析技能

## 简介

`synth-did` 是一项基于合成双重差分法（Synthetic Difference-in-Differences, SDID）的全量评估 / 因果推断技能。准备一份面板数据和一份 JSON 配置，告诉智能体即可自动完成全流程。

SDID 结合合成控制法（SCM）与双重差分法（DID）的优点：同时对**对照单元**（ω 权重）和**事前时期**（λ 权重）做数据自适应加权，在加权意义下放松平行趋势假设，对异质性处理效应更稳健。估计器实现适配自 [synthdid.py](https://github.com/d2cml-ai/synthdid.py)（Arkhangelsky et al., 2021, AER；staggered adoption 遵循 Clarke et al., 2023），已 vendor 进 `synth-did/scripts/sdid.py`，无需 pip 安装 synthdid 包。

支持：

- **区块设计**（所有处理单元同一时间干预）与**交错采用**（staggered adoption，不同单元不同时间干预，自动按队列分解 ATT）
- **多指标评估**：原子指标（复合指标暂不支持，待后续迭代）
- **协变量调整**：数值型 + 类别型（自动哑变量化），optimized / projected 两种方式
- **多种推断**：placebo / bootstrap / jackknife 标准误
- **事前平行趋势诊断**：Clarke et al. (2023) SDID 事件研究图
- **估计量对比**：可选同时报告 SC、DID 点估计

## JSON 配置文件

### 示例

```jsonc
{
  // ===== 必选字段 =====

  "evaluation_design": {            // 评估方案设计（必选）
    "aa_period": [                   // AA期（干预前）[开始, 结束]
      "2025-01-01",
      "2025-01-31"
    ],
    "ab_period": [                   // AB期（干预后）[开始, 结束]
      "2025-02-01",
      "2025-02-14"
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

  "data": "example_data.csv",      // 数据源：CSV 路径 或 SQL 语句（含空格则视为 SQL）

  // ===== 可选字段 =====

  "covariates": {                  // 协变量（可选，用于提高估计精度）
    "numeric": ["temperature"],     // 数值型协变量
    "categorical": ["city_tier"]    // 类别型协变量（自动转为哑变量，drop-first 基准水平）
  },
  "cov_method": "optimized",       // 协变量调整方式："optimized"（默认）或 "projected"

  "inference": {                   // 标准误推断（可选）
    "method": "placebo",           // "placebo"（默认，处理单元少时推荐）/ "bootstrap"（处理单元多时推荐）/ "jackknife"（要求每个干预队列 ≥2 个处理单元）/ "none"
    "n_reps": 200                  // 重抽样次数（placebo/bootstrap）
  },

  "background": {                  // 背景信息（可选，仅用于报告展示，不影响评估结果）
    "treated_unit_info": "city01、city02",
    "control_units_info": "其余23个城市",
    "business_background": "评估城市补贴政策对业务指标的影响",
    "business_objective": "量化政策干预的因果效应，支持后续运营决策",
    "policy_change": "2025年2月1日起实施城市补贴政策"
  }
}
```

### 必选 vs 可选

| 字段 | 必选 | 说明 |
|------|------|------|
| `evaluation_design` | ✅ | 评估方案 |
| `metric_info` | ✅ | 指标列表，当前仅支持原子指标（`type: "原子指标"`，`field` 为列名）。**暂不支持复合指标**：传入 `"type": "复合指标"` 脚本报错；复合指标评估请使用 [diff-in-diff 技能](https://git.xiaojukeji.com/DATASCIENCEPUBLIC/did_skill)（Ratio-DID） |
| `column_mapping` | ✅ | 数据源重要列名映射 |
| `data` | ✅ | CSV 文件路径 或 SQL 查询语句 |
| `covariates` | ❌ | 协变量。数值型直接使用；类别型自动哑变量化。`cov_method` 选 `"optimized"`（默认，权重与协变量系数联合优化）或 `"projected"`（先对协变量做 TWFE 投影再在残差上加权） |
| `inference` | ❌ | 标准误推断方法与重抽样次数，默认 `placebo` + 200 次 |
| `background` | ❌ | 背景信息，不影响分析 |

> 以下开关仅由命令行控制（不放在 JSON 配置中）：事前平行趋势诊断默认开启（`--no-event-study` 关闭）；Bonferroni 多重检验修正默认关闭（`--bonferroni` 开启）；SC / DID 点估计对比默认不报告（`--compare` 开启）。

### 说明：SQL 语句作为数据源

除 CSV 文件路径外，`data` 字段也支持直接填写 SQL 查询语句，脚本会自动从「提取工具」平台 ( https://bigdata.xiaojukeji.com/ddc_fetch_tools/sql.html ) 拉取结果并以 CSV 格式保存在本地。例如：

```jsonc
"data": "SELECT city_id, `date`, treatment, order_count, revenue FROM ds_center_dev.sdid_test_data"
```

SQL 语句中需包含空格和 `SELECT`/`FROM` 关键字（脚本以此区分 SQL 和 CSV 路径）。执行流程：

1. 从本地浏览器（Chrome/Edge/Arc）获取 bigdata Cookie
2. 将 SQL 包裹为 `to_json(collect_list(struct(*)))` 并提交查询任务；若取数平台不支持该语法，尝试以 `collect_list(named_struct(...))` 直接查表，结果仍为单行 JSON；若前两种策略均因引擎兼容性失败（如老 Hive 不支持 `collect_list`），回退为 `COLLECT_SET` + `CONCAT_WS` 管道分隔打包，绕过语法限制
3. 轮询任务状态直至完成，拉取结果并解析为 CSV
4. 后续分析流程与 CSV 数据源一致

**前提条件**：

- 本地浏览器（Chrome/Edge/Arc）已登录 `bigdata.xiaojukeji.com` 且 `ddc_ticket` cookie 当前有效
- SQL 建议使用列别名，避免 `SELECT *`；注意 `date` 等保留字需用反引号包裹

## CSV 数据文件

面板数据格式，每行一个单元在一个时间点上的观测值。至少需要 `column_mapping` 指定的三列 + 各指标的 `field` 列。

### 示例

```csv
city_id,date,treatment,order_count,revenue,temperature,city_tier
city01,2025-01-01,0,144.17,6574.49,11.72,一线
city01,2025-01-02,0,147.16,6698.57,12.18,一线
...
city01,2025-02-01,1,160.35,7319.55,9.83,一线
...
city25,2025-02-14,0,112.94,5123.77,10.51,三线
```

### 列说明

| 列名（示例） | 建议类型 | 对应 JSON 字段 | 是否必需 | 说明 |
|-------------|---------|-------------|---------|------|
| `city_id` | string / int | `column_mapping.id_column` | ✅ | 单元标识，每个单元取值唯一 |
| `date` | date | `column_mapping.date_column` | ✅ | 时间列，建议用 `yyyy-mm-dd` 格式 |
| `treatment` | int (0/1) | `column_mapping.treatment_indicator_column` | ✅ | 干预指示列：0 (未干预) / 1 (已干预)，需满足**吸收态**（单元从 0 变 1 后保持 1）。区块设计：处理组在 AB 期起统一为 1；交错采用：各处理单元在 AB 期内各自的起始时间为 1 |
| `order_count` | float | `metric_info[0].field` | ✅ | 原子型评估指标，或复合型评估指标的分子 or 分母，列名任意，需在 `metric_info[...].field` 中对应声明 |
| `revenue`, ... | float | `metric_info[...].field` | ❌ | 同上 |
| `temperature`, `city_tier`, ... | float / string | `covariates.numeric` / `covariates.categorical` | ❌ | 协变量 |

其他多余列（如有）会被忽略。

## 怎么用

告诉智能体：

> "调用 synth-did 技能，进行 SDID 评估，配置是 xxx.json，将输出保存在 sdid_output/ 目录下"

智能体会自动：

1. 🐍 检查 Python 环境（Python ≥ 3.10），缺包自动安装
2. 📋 加载 JSON，若 `data` 字段是 SQL 则从 bigdata 拉取数据写为 CSV，确认列映射
3. 🔍 审查数据质量（日期格式、干预标记、吸收态、缺失值等），尽可能自动修复
4. 📊 对每个指标分别运行 SDID 分析（ω/λ 权重估计、ATT 与标准误、事件研究诊断）
5. 📝 生成三段式 Markdown 报告

也可以直接命令行运行：

```bash
python3 synth-did/scripts/run_analysis.py --input test_input/example_config.json --output-dir test_output --seed 42
# 可选：--vcov-method placebo|bootstrap|jackknife|none  --n-reps 200
#       --compare  --no-event-study  --bonferroni
```

## 输出

- `sdid_report.md` — 三段式报告（背景 / 评估方案 / 评估分析，含事前平行趋势诊断）
- `sdid_trend_{指标}.png` — 处理组 vs 合成对照时间趋势图（含 AA 期 λ 时间权重阴影；staggered 设计按队列分子图）
- `sdid_weights_{指标}.png` — 对照单元 ω 权重 + AA 期 λ 时间权重图
- `sdid_event_{指标}.png` — SDID 事件研究图（δ_t 散点折线 + 2-sigma 灰色置信域）
- `sdid_event_study_{指标}.csv` — 事件研究逐期 δ / SE / 置信区间 / p 值表
- `sdid_unit_weights_{指标}.csv` — 对照单元权重表
- `sdid_time_weights_{指标}.csv` — AA 期时间权重表
- `sdid_estimates.csv` — ATT / 标准误 / t / p-value 估计结果汇总表

## 注意事项

| 项目 | 说明 |
|------|------|
| 数据审查 | 智能体会自动诊断并修复常见数据质量问题。处理组单元与干预时间以 CSV 的干预指示列为准（需为吸收态 0→1），最早干预时间须落在 `ab_period` 内 |
| 估计方法 | 合成双重差分（SDID，Arkhangelsky et al. 2021）：对对照单元估计 ω 权重、对事前时期估计 λ 权重，ATT 为双重加权后的差分 |
| 交错采用 | 不同处理单元可在 AB 期内不同时间开始干预，自动分队列估计并按 N1×T1 加权汇总，报告中给出分队列 ATT 分解表 |
| 复合指标 | 暂不支持（比率型指标没有像 Ratio-DID 那样的专门评估处理，待后续迭代）。传入 `"type": "复合指标"` 脚本显式报错；请改用 diff-in-diff 技能 |
| 协变量 | 数值型直接进入；类别型自动哑变量化（drop-first）。`optimized` 为权重与协变量系数联合优化（默认）；`projected` 先用对照组 TWFE 回归剔除协变量变异。注意：仅出现于处理组的类别水平会与干预指示共线（脚本会 WARNING） |
| 标准误 | `placebo`（默认，处理单元少时推荐）、`bootstrap`（处理单元多时推荐）、`jackknife`（要求每个干预队列 ≥2 个处理单元）；placebo 对照单元不足、jackknife 条件不满足时自动回退 bootstrap |
| 事前平行趋势诊断 | Clarke et al. (2023) SDID 事件研究：δ_t =（当期组间差距）−（λ 加权的事前基线组间差距），SE 来自与主推断相同的重抽样，2-sigma 置信区间；逐期检验事前 δ_t（α=0.05），显著期数为 0 → 通过。Bonferroni 多重检验修正默认关闭 |
