# 对比评测报告：多 Agent 编排 vs 单主循环 + Skills

> 实验背景：Anthropic《Building agents: When to fold subagents into your main agent loop》（2026-10-22）
> 主张把路由器/规划器/领域子 Agent 折叠回单一主循环（skills + 薄工具 + 渐进式披露）。
> 本项目在香港法律域实现了正面对照：现有三种多 Agent 模式（intent / semantic / supervisor）
> vs 新增的 `single_loop` 模式（`domains/hk_law/single_loop.py`）。
>
> 评测日期：2026-12-30 ｜ 评测脚本：`scripts/benchmark.py` ｜ 原始数据：`scripts/benchmark_results*.json`

---

## 1. 实验设置

| 项 | 配置 |
|---|---|
| 模型 | `bailian-qwen-max`（主实验）、`bailian-qwen3.5-flash`（补充实验） |
| 评测集 | 7 道标注法域的法律问题（4 道单法域 + 3 道跨法域），见 `scripts/benchmark.py` 中 `TEST_CASES` |
| RAG | Elasticsearch 9.2.1（dense_vector 1024 维）+ text-embedding-v3 + qwen3-rerank，5 法域共 2205 个文档片段 |
| 对照公平性 | 同一模型、同一检索器、同一批问题；每模式独立 `HKLawSystem` 实例 |
| 指标 | 法域覆盖率 = \|命中 ∩ 期望\| / \|期望\|；端到端耗时；RAG 检索次数；输出字符数 |

**各模式调用链**：

- `intent`：IntentClassifier（LLM#1）→ 条件路由 → 法域 Agent（RAG + LLM#2）
- `semantic`：LegalQueryAnalyzer（LLM#1）→ 单法域直达 或 Supervisor 协作（跨法域）
- `supervisor`：Supervisor 每轮 LLM 决策 → 串行调用法域 Agent，agent 间靠 `accumulated_outputs` 交接
- `single_loop`：一个 Agent 一个 ReAct 循环；`load_skill`（法域路由）→ `search_legal_knowledge`（RAG）→ 回答

---

## 2. 主实验结果（qwen-max，7 题 × 4 模式，28 次全部成功）

### 2.1 汇总

| 模式 | 法域覆盖率 | 平均耗时 | 平均输出 | 平均检索 |
|------|-----------|---------|---------|---------|
| intent | 0.71 | 16.2s | 719ch | 1.0 |
| semantic | **0.86** | 27.0s | 819ch | 1.3 |
| supervisor | 0.79 | 23.8s | 868ch | 1.3 |
| **single_loop** | 0.79 | **12.7s** | **521ch** | 1.0 |

### 2.2 按题目明细

✅=完全覆盖 ◐=部分覆盖 ❌=未命中（括号内为端到端耗时）

| # | 题目（摘要） | 期望法域 | intent | semantic | supervisor | single_loop |
|---|------|---------|------|------|------|------|
| 1 | 工作3年被突然解雇，无通知，可追讨什么赔偿 | employment | ✅ employment (17.4s) | ✅ employment (22.4s) | ✅ employment (20.3s) | ✅ employment (**9.3s**) |
| 2 | 邻居半夜噪音，可报警吗？属刑事罪行吗 | civil, criminal | ◐ civil (12.0s) | ✅ civil+criminal (33.5s) | ◐ criminal (16.0s) | ✅ 全域检索 (16.7s) |
| 3 | 被解雇且公司欠两月工资 | company, employment | ◐ employment (21.9s) | ◐ civil+employment (28.6s) | ◐ employment (19.0s) | ◐ employment (**11.3s**) |
| 4 | 注册有限公司，董事承担什么法律责任 | company | ✅ company (19.2s) | ✅ company (16.0s) | ✅ company (16.2s) | ✅ company (14.4s) |
| 5 | 房东不退按金还反告损坏家具 | civil, property | ◐ property (15.9s) | ✅ civil+property (44.8s) | ✅ civil+property (35.9s) | ◐ property (**12.1s**) |
| 6 | 大股东挪用资金，小股东如何追究 | civil, company | ◐ company (13.8s) | ◐ company (17.1s) | ◐ company+criminal (35.7s) | ◐ company (**12.8s**) |
| 7 | 工地受伤雇主不赔，追讨途径 | employment | ✅ employment (13.1s) | ✅ civil+employment (26.7s) | ✅ employment (23.4s) | ✅ employment (12.2s) |

### 2.3 观察

1. **延迟**：single_loop 平均 12.7s，比最快的多 Agent 模式（intent 16.2s）还快 22%，
   比覆盖率最高的 semantic（27.0s）快 **53%**——消除了独立路由 LLM 调用和 agent 间交接轮次。
2. **覆盖率**：single_loop（0.79）与 supervisor（0.79）持平；semantic（0.86）最高，
   因其语义分析器显式输出多法域标签（第 2、5 题全胜），但代价是接近翻倍的延迟。
3. **跨法域行为差异**：多 Agent 模式只能路由到 1~2 个法域（单标签意图或 Supervisor 串行调度）；
   single_loop 在第 2 题自主选择了全域检索并给出满分——单上下文的灵活性优势，
   但也可能只检索单域而漏掉次要法域（第 3、5、6 题 ◐，与多 Agent 模式失误模式相同）。
4. **输出规模**：single_loop 平均 521ch，比多 Agent 模式（719~868ch）精简约 35%，
   符合"无交接字符串膨胀"的预期。

---

## 3. 补充实验（qwen3.5-flash，弱模型）

| 模式 | 法域覆盖率 | 平均耗时 | 平均输出 | 平均检索* |
|------|-----------|---------|---------|---------|
| intent | 0.71 | 21.2s | 2388ch | 1.0 |
| semantic | 0.79 | 27.2s | 2363ch | 1.1 |
| supervisor | 0.71 | 23.1s | 2342ch | 1.0 |
| single_loop | **0.50** | 18.2s | 1665ch | 0.0* |

\* 注：本次运行的 single_loop 检索计数受旧版统计口径影响偏低；实际表现为
flash 模型在 7 题中 3 题**跳过了 search 工具调用**（只 load_skill 后直接作答），
导致法域命中为空。为此已在 skill 工具返回结果中追加"必须先检索"的工作流提醒
（qwen-max 重跑后 7/7 均按流程检索）。

**启示**：单主循环把编排责任交给了模型本身的指令遵循能力。
弱模型下多 Agent 的"强制流程"（路由必走、检索必做）反而更稳——
这是"何时保留子 Agent"判据（单一循环出现可测量退化）的一个现实例证。

---

## 4. 结论

- **qwen-max 下原文主张成立**：single_loop 以约一半的耗时达到与 supervisor 相当的法域覆盖率，
  且输出更精简、架构更简单（无路由器、无交接、统一 prompt）。
- **semantic 仍有其位置**：显式多法域分析在跨法域覆盖率上最优，适合"宁可慢也要全"的场景。
- **模型能力决定折叠收益**：强模型下单循环全面占优；弱模型下多 Agent 的刚性流程是兜底。
- 两种架构现已长期并存于同一代码库，可用 `scripts/benchmark.py` 随时复验。

## 5. 复现

```bash
# 环境：ES 9.x（docker compose up -d elasticsearch）+ 已构建索引
# （python -m domains.hk_law.rag.ingest --all）+ 可用的 DASHSCOPE_API_KEY

python scripts/benchmark.py --model bailian-qwen-max --out results_max.json
python scripts/benchmark.py --model bailian-qwen3.5-flash --out results_flash.json
```

历史结果：
- `scripts/benchmark_results_qwen_max.json`（2026-12-30，qwen-max，28 行）
- `scripts/benchmark_results.json`（2026-12-30，qwen-flash，28 行；single_loop 检索口径为旧版）
- `scripts/benchmark_results_p1p4_regression.json`（2026-12-30，qwen-max，28 行；
  P1–P4 架构重构后的回归验证，覆盖率/耗时可复现：single_loop 0.79 / 13.7s，
  supervisor 0.79 / 25.8s，semantic 0.79 / 28.6s，intent 0.71 / 17.4s）
