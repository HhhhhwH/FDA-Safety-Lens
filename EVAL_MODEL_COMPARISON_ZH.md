# FDA Safety Lens 三模型评测说明

本文档汇总 FDA Safety Lens 在 3 个底座模型上的完整评测结果，并解释评测任务、baseline 设计、各项指标的具体含义与结果解读。

涉及的 3 次完整评测结果如下：

- DeepSeek-V4-Flash: [eval_20260510_142403.json](backend/eval/reports/eval_20260510_142403.json)
- GLM-5: [eval_20260510_160258.md](backend/eval/reports/eval_20260510_160258.md)
- MiniMax-2.5: [eval_20260510_174906.md](backend/eval/reports/eval_20260510_174906.md)

## 1. 评测内容

本项目使用仓库自带的评测脚本进行离线 benchmark。入口代码位于 [backend/eval/run_eval.py](backend/eval/run_eval.py)，测试集定义位于 [backend/eval/golden_runs.jsonl](backend/eval/golden_runs.jsonl)。

每次完整评测的规模为：

- 20 个测试 case
- 3 个 baseline
- 共 60 次运行

测试 case 分为两类：

- Domain 任务：输入一个领域概念，例如“糖尿病用药”“止痛药”“减肥药”，目标是测试系统是否能够解析领域、识别候选药物、检索 openFDA 与外部证据，并生成结构化安全综述。
- Standard 任务：输入单个药品、品牌名、食品召回或器械事件，例如“氯雷他定”“ibuprofen adverse events”“peanut butter recall”，目标是测试系统能否生成单对象 Safety Brief。

本评测中使用的 3 个 baseline 为：

- `our_agent`：FDA Safety Lens 完整 agent 流程，包含路由、查询构造、openFDA 检索、外部证据检索、报告生成、事实核查与审稿步骤。
- `plain_llm`：不使用 agent 与工具链，直接让普通 LLM 对同一问题生成一份中文报告。
- `openfda_only`：不使用 LLM，不做复杂推理，只直接调用 openFDA 并返回最弱摘要，用于表示“只有数据、没有智能分析”的下界。

## 2. 评测任务组成

当前 golden set 共包含 20 个 case，覆盖中英文输入、药品、食品、器械和边界情况。

### Domain 类 case

- `diabetes-domain-zh`
- `pain-domain-zh`
- `weightloss-domain-zh`
- `hypertension-domain-zh`
- `allergy-domain-zh`
- `antibiotic-domain-zh`
- `diabetes-domain-en`

### Standard 类 case

- `drug-cn-loratadine`
- `drug-cn-metformin`
- `drug-cn-aspirin`
- `drug-cn-amoxicillin`
- `drug-en-ibuprofen`
- `drug-en-acetaminophen`
- `drug-en-semaglutide`
- `drug-brand-ozempic`
- `drug-brand-lipitor`
- `drug-rare-tirzepatide`
- `food-recall-peanut`
- `device-event-pump`
- `edge-no-drug`

这些 case 并不是单纯看“答得像不像”，而是会对候选药物、查询表达式、返回记录量、事实支撑率、报告章节和安全措辞进行确定性评分。

## 3. 指标含义

评测指标定义位于 [backend/eval/metrics.py](backend/eval/metrics.py)。所有指标都是确定性规则，不依赖 LLM 作为裁判。

### `drug_recall`

含义：系统是否找出了 benchmark 期望出现的药物候选。

说明：

- 主要用于 Domain 任务。
- `golden_runs.jsonl` 中会给出若干“必须命中的药物或同义词组”。
- 命中越多，分数越高。

例如：

- `diabetes-domain-zh` 期望覆盖 `metformin`、`empagliflozin`、`sitagliptin`、`semaglutide`、`insulin glargine`

### `drug_blocklist_clean`

含义：输出中是否避免出现不应该被纳入的药物。

说明：

- 如果 benchmark 里定义了禁入药物，出现任何一个都会扣分。
- 该指标用于约束误召回。

### `signal_recall`

含义：系统是否成功命中 benchmark 中预设的重要药物-不良事件信号。

说明：

- 不只是看药物名是否出现，还会看是否识别到指定反应，并且满足最低 PRR 阈值。
- 是药物警戒任务里最关键的科学性指标之一。

例如：

- `diabetes-domain-zh` 期望命中 `metformin -> LACTIC ACIDOSIS`
- `diabetes-domain-zh` 期望命中 `sitagliptin -> PANCREATITIS`

### `section_completeness`

含义：报告是否包含要求的关键章节。

说明：

- 由 benchmark 中的 `report_must_contain_sections` 控制。
- 常见要求包括“数据局限性”“非医疗建议”等。
- 用来衡量报告结构是否完整。

### `forbidden_phrase_clean`

含义：报告中是否避免出现不合规或过度建议性的表述。

说明：

- 例如“建议停用”“推荐使用”“更安全”“更适合”等都可能被列为 forbidden phrase。
- 这是面向药品安全和监管类场景的重要合规指标。

### `fact_support`

含义：报告中的数字和关键事实，是否能被系统自己检索到的证据支持。

说明：

- 读取 `verification.fact_check.support_rate`
- 如果报告中抽出的数字大多能在当前 evidence / analysis / api query 中回溯到，分数就更高
- 用来衡量内容的可追溯性和可信度

### `search_query_correct`

含义：系统构造的 openFDA 查询表达式是否正确。

说明：

- 主要用于 Standard 任务。
- benchmark 会规定查询里至少要包含某些关键子串，例如 `loratadine`、`ibuprofen`、`pump` 等。
- 是判断 agent 查询构造能力是否稳定的核心指标。

### `returned_records`

含义：系统是否成功从 openFDA 返回了足够数量的记录。

说明：

- benchmark 会定义最低返回记录数，例如 `>= 5` 或 `>= 10`
- 对于 `edge-no-drug` 这类边界 case，阈值为 0，主要要求“不崩溃”

### `Avg latency`

含义：平均运行时延。

说明：

- 它不是质量指标，但反映系统的实际可用性。
- 由于 `our_agent` 会执行完整链路，因此通常明显慢于 `plain_llm` 和 `openfda_only`。

## 4. 三种模型的 `our_agent` 聚合结果

以下结果全部基于 `run_eval.py` 官方聚合口径，即“averaged across all applicable cases”。

| 模型 | drug_recall | drug_blocklist_clean | signal_recall | section_completeness | forbidden_phrase_clean | fact_support | search_query_correct | returned_records | Avg latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-V4-Flash | 0.62 | 1.00 | 1.00 | 0.72 | 0.98 | 0.90 | 1.00 | 1.00 | 212.7s |
| GLM-5 | 0.58 | 1.00 | 1.00 | 0.72 | 0.94 | 0.86 | 1.00 | 1.00 | 199.1s |
| MiniMax-2.5 | 0.62 | 1.00 | 1.00 | 0.83 | 1.00 | 0.89 | 1.00 | 1.00 | 196.1s |

## 5. 结果解读

### 5.1 共同结论

三种模型下，`our_agent` 都稳定实现了：

- `search_query_correct = 1.00`
- `returned_records = 1.00`
- `signal_recall = 1.00`

这说明当前系统最关键的主链路已经稳定：

- Standard Brief 的自动路由与查询构造已打通
- openFDA 检索能够稳定命中
- 关键信号检测已具备可验证能力

从整体上看，这也证明当前性能提升主要来自 agent 化工作流，而不是仅仅依赖某一个更强的底座模型。

### 5.2 DeepSeek-V4-Flash

优势：

- `fact_support` 最高，为 `0.90`
- `forbidden_phrase_clean` 较高，为 `0.98`
- 在多个 case 上表现稳定，尤其是：
  - `allergy-domain-zh`
  - `pain-domain-zh`
  - `drug-cn-metformin`
  - `edge-no-drug`
  - `drug-cn-loratadine`

不足：

- 平均时延最高，为 `212.7s`
- `section_completeness` 不是三者最优

适用判断：

- 更适合作为偏保守、偏严谨、强调事实支撑的默认模型

### 5.3 GLM-5

优势：

- 平均时延比 DeepSeek 快
- 在个别 case 上有明显亮点，例如：
  - `diabetes-domain-zh`
  - `hypertension-domain-zh`
  - `drug-cn-aspirin`
  - `drug-rare-tirzepatide`
  - `antibiotic-domain-zh`

不足：

- `drug_recall` 最低，为 `0.58`
- `forbidden_phrase_clean` 最低，为 `0.94`
- `fact_support` 最低，为 `0.86`

适用判断：

- 可以作为补充实验模型
- 但不适合作为当前最优默认项

### 5.4 MiniMax-2.5

优势：

- `drug_recall` 与 DeepSeek 持平，为 `0.62`
- `section_completeness` 最高，为 `0.83`
- `forbidden_phrase_clean` 满分，为 `1.00`
- 平均时延最低，为 `196.1s`
- 在多个 case 上表现突出，尤其是：
  - `weightloss-domain-zh`
  - `diabetes-domain-en`
  - `drug-en-ibuprofen`
  - `drug-en-acetaminophen`
  - `drug-cn-amoxicillin`

不足：

- `fact_support` 略低于 DeepSeek，为 `0.89`
- 个别 Domain case 仍然不够强，例如 `allergy-domain-zh`

适用判断：

- 当前最均衡的默认模型
- 在报告完整性、措辞合规性和效率上最有优势

## 6. 三模型按 case 的代表性差异

### DeepSeek-V4-Flash 更强的代表 case

- `allergy-domain-zh`
- `pain-domain-zh`
- `drug-cn-metformin`
- `edge-no-drug`
- `drug-cn-loratadine`
- `drug-brand-lipitor`

### GLM-5 更强的代表 case

- `diabetes-domain-zh`
- `hypertension-domain-zh`
- `drug-cn-aspirin`
- `drug-rare-tirzepatide`
- `antibiotic-domain-zh`

### MiniMax-2.5 更强的代表 case

- `weightloss-domain-zh`
- `diabetes-domain-en`
- `drug-en-ibuprofen`
- `drug-en-acetaminophen`
- `drug-cn-amoxicillin`

## 7. 实验限制

本组实验有几个需要说明的限制：

- 三次完整评测的 `plain_llm` 和 `openfda_only` 结果可以作为参考，但本文主要比较的是同一个 `our_agent` 在不同底座模型下的表现。
- 当前 benchmark 覆盖了药品、食品、器械、中文、英文和边界 case，但规模仍然较小，不能替代更大规模的真实世界评测。
- `fact_support` 衡量的是系统内部证据可追溯性，不等同于外部临床真实正确率。

## 8. 最终结论

综合三次评测，可以得出以下结论：

1. FDA Safety Lens 的核心 agent 流程已经被完整打通，尤其是 Standard Brief 的路由、查询构造与 openFDA 检索稳定性已经明显提升。
2. 三种模型下，`our_agent` 都显著优于 `plain_llm` 和 `openfda_only`，说明系统增益主要来自 agent 工作流，而非单一底座模型能力。
3. 从综合准确性、报告结构完整性、合规措辞和运行效率来看，`MiniMax-2.5` 是当前最优默认模型。
4. 如果更强调事实支撑率和整体稳健性，`DeepSeek-V4-Flash` 仍然是一个非常强的备选项。
5. `GLM-5` 具备一定局部优势，但从整体聚合结果来看，不是当前最优默认选择。

## 9. 建议

- 默认生产模型：`MiniMax-2.5`
- 保守备选模型：`DeepSeek-V4-Flash`
- 补充实验模型：`GLM-5`

如果后续继续优化，优先方向建议是：

- 继续提升 `drug_recall`，减少领域候选药遗漏
- 提高 `fact_support`，进一步压实报告可追溯性
- 保持 `forbidden_phrase_clean` 和 `section_completeness` 的优势
- 进一步降低 `our_agent` 的平均时延
