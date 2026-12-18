# 02 · 本地全盘实证审计：`DS-1017 / DS-1214 / GLM-5.4 / Kimi3.1 / Qwen3.8` 电报体光谱与 `Qwen3.8-Flash-Next` 改写 A/B 实验

> **成文时间**：2026-12-15  
> **证据纪律**：全部指标均来自本地原始轨迹实算，严格锁定冻结分母、标明精确文件路径与行号，严格区分 **已核实事实（Verified Facts）** 与 **未验证假说（Unverified Hypotheses）**。

---

## 1. 本地跨模型 × 跨赛道“电报体”全景实测

### 1.1 什么是“电报体（Telegraphic Style）”及统一量化口径

所谓“电报体”，指重度 RL 压缩模型在 `<think>` 内系统性省去英语冠词（`a / an / the`）、不定式 `to`、系动词 `be`、主语及口语衔接词，把思维过程压成连珠炮式的碎词短句（如 `"We need solve. Need understand shape factor concentric spheres?"` 或 `"I need respond code block complete function. Should think nuances."`）。

为保证跨模型、跨赛道横向可比，本审计采用统一确定性口径（仅统计英文轮次：`ASCII 字母 >= 40` 且 `ASCII > 3×中文`，词数 `>= 40` 词）：
- **冠词占比 `art%`**：`(the + a + an) / total_words`（自然英语通常 `4%–9%`，重度电报体跌至 `0.2%–2.2%`）；
- **不定式 `to%` & 系动词 `be%`**：功能词留存标尺；
- **无主语电报句占比 `subjless%`**：以 `Need / Should / Check / Read / Solve / Infer` 等动词直接起句的短句占比；
- **口语衔接密度 `conv/100w`**：`Let's / Let me / Wait, / Okay, / We need to / Therefore` 等自然独白过渡词每百词频次；
- **电报体触发率 `tele%`**：满足 `art < 2.0% 且 (to < 1.0% 或 subjless > 20%)` 的轮次比例；
- **零生成 `<think>` PPL**：固定 `Qwen3.8-Flash-Next`（`/v1/completions`, `echo=True, logprobs=1`）对 `<think>` token 区间计算的困惑度，直接量化与目标学生分布的契合度。

### 1.2 全景实测总表（Verified Facts）

| 模型 / 赛道 / 桶 | 样本量 (英文轮) | 冠词 `art%` | `to%` | `be%` | 无主语句 `subj%` | 口语衔接 `/100w` | 电报触发率 `tele%` | 中位字符 | 首段 `<think>` PPL (`Qwen-Next`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`DS-1017`｜SciCode (`ds1017_main_1232`)** | 400 | **2.07%** | 0.93% | 1.62% | 9.0% | 0.93 | **50.2%** | 40,675 | **4.98** *(2K字: 3.86)* |
| **`DS-1017`｜SciCode (`ds1017_brand_rec_69`)** | 69 | **2.68%** | 1.01% | 1.97% | 7.4% | 1.07 | **34.8%** | 38,807 | — |
| **`DS-1017`｜SciCode (`track_b_evol`)** | 400 | **1.92%** | 0.74% | 1.62% | 7.5% | 0.94 | **63.5%** | 33,979 | — |
| **`DS-1017`｜SciCode (`track_b_repo`)** | 400 | **2.21%** | 0.85% | 1.77% | 7.2% | 0.97 | **46.0%** | 44,089 | — |
| **`DS-1017`｜Agent AutomationBench-120** | 2,624 | **8.26%** | 1.35% | 2.79% | 6.9% | 3.24 | **0.5%** | 3,807 | **3.29** *(中位 2.75)* |
| **`DS-1017`｜Agent τ³-Banking (仅助手轮)** | 198 | **7.91%** | 1.90% | 3.14% | 2.0% | 3.65 | **0.0%** | 1,864 | — |
| **`DS-1017`｜Agent JobBench-main12** | 144 | **5.31%** | 0.80% | 1.76% | 8.2% | 1.92 | **8.3%** | 1,109 | 7.07 *(N=3 探索短轮)* |
| **`DS-1017`｜CAD/3D Native Swift** | 36 | **5.54%** | 1.44% | 1.94% | 4.3% | 2.04 | **2.8%** | 1,629 | — |
| **`DS-1214`｜Agent Frozen-48 (全量 48 题)** | 167 | **2.24%** | 0.48% | 1.21% | 13.9% | 1.56 | **35.3%** | 1,039 | *(全轮均值 1.76)* |
| **`GLM-5.4`｜Agent Frozen-48 (全量 48 题)** | 210 | **1.62%** | 0.56% | 0.97% | 11.7% | 1.23 | **57.1%** | 1,913 | — |
| **`Kimi3.1`｜Agent Frozen-48 (全量 48 题)** | 239 | **0.63%** | 0.51% | 0.45% | 20.3% | 0.61 | **88.3%** | 1,514 | *(T-500 全轮 6.47)* |
| **`Kimi3.1`｜SciCode (`v1_prod`)** | 201 | **1.11%** | 0.80% | 0.98% | 9.8% | 0.63 | **73.6%** | 11,761 | **7.53** *(中位 7.56)* |
| **`Kimi3.1`｜Multimodal (`v1_prod`)** | 400 | **2.10%** | 1.36% | 1.53% | 12.5% | 1.50 | **32.8%** | 9,803 | — |
| **`Kimi3.1`｜STEM Knowledge (`v1_prod`)** | 369 | **3.43%** | 0.86% | 1.90% | 9.2% | 1.67 | **26.3%** | 15,732 | — |
| **`Qwen3.8-27B` (`base27b`)｜Frozen-48** | 105 | **4.43%** | 0.66% | 1.83% | 6.3% | 1.34 | **10.5%** | 2,398 | — |
| **`Qwen3.8-Flash-Next`｜SciCode `fast_replay_v3`** | 400 | **3.97%** | 1.06% | 1.85% | 3.0% | 1.58 | **12.8%** | 7,461 | **2.25** *(NatEN; 2K字 1.62)* |
| **`Qwen3.8-Flash-Next`｜SciCode `self_replay`** | 400 | **1.19%** | 0.89% | 1.28% | 6.6% | 0.69 | **59.2%** | 63,393 | **3.65** *(We_need 模式)* |
| **`Qwen3.8-Flash-Next`｜STEM/MM (`v1_prod`)** | 296 | **5.96%** | 1.43% | 2.40% | 9.0% | 1.67 | **18.2%** | 4,046 | — |

### 1.3 开场指纹分布核查（SciCode 10K 全量逐行统计）

| 桶名 | 总行数 | `We need / Need` 开场（DS 电报指纹） | `I need / Should` 开场（Kimi 电报指纹） | 自然英语开场（`Let me / The user / Okay`） | 其他 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ds1017_main_1232` | 1,232 | **1,232 (100.0%)** | 0 | 0 | 0 |
| `ds1017_brand_rec_69` | 69 | **69 (100.0%)** | 0 | 0 | 0 |
| `track_b_evol_scicode` | 1,468 | **1,468 (100.0%)** | 0 | 0 | 0 |
| `ext_stem_to_code` *(v3 双师混编)* | 1,503 | **1,215 (80.8%)** | **288 (19.2%)** | 0 | 0 |
| `qwen_self_replay` *(单轮长思考自采)* | 765 | **638 (83.4%)** | 0 | 123 (16.1%) | 4 |
| `qwen_fast_replay_v3` *(快采 4/4)* | 1,112 | **207 (18.6%)** | 0 | **868 (78.1%)** | 37 |

---

## 2. 三大核心实锤发现（附逐字引证）

### 发现 1：`DS-1017` 呈剧烈“任务模态分化”——单轮代码 100% 重度电报体，多轮 Agent / CAD 几乎完全正常

- **单轮科学编程（重度电报体，与同事抽查 `DS-v4.1-1214` 多模态样本完全同源）**：
  - 原始裸采 `ds1017_rollouts.jsonl:1`（`server_model: deepseek-v4-1-flash-261017`）：
    > `"We need answer with code likely explanation maybe. Need solve. Need be careful overlapping occurrences?..."`
  - 入库桶 `dataset_sft_10k.jsonl:3256`（`ds1017_main_1232`）：
    > `"We need answer with Python code only likely. Need implement function. Need infer exact requested names/signatures?..."`
- **多轮工具调用 Agent（几乎零电报体，完整自然英语）**：
  - `automation_bench_hr.jsonl:6#m101`（`AB-120` 冠词 `8.26%`、电报率 `0.5%`）：
    > `"Both emails verified. Content correct. [...] That's fine; the deliverable is the email to the right recipient with correct content. The From is the system's authenticated sender."`
  - `tau3_bench_banking_knowledge.jsonl:14#traj_m39`（`τ³-Banking` 冠词 `7.91%`、电报率 `0.0%`）：
    > `"I found the interesting doc: 'Credit Card Rewards Points Rounding Policy' [...] Wait, there's actually a math error in this policy."`

### 发现 2：在同批多轮 Agent 硬题（`Frozen-48`）上，压缩严重度呈清晰阶梯

按语言自然度从最自然到最极端电报体排列（同批 34 题交集 & 48 题全量一致）：
1. **`Qwen3.8-27B Base`**：冠词 `4.42%–4.43%`，完整自然独白 + 结构化代码审计笔记；
2. **`DS-1017`（仅限 Agent 赛道）**：`AB-120 / τ³` 冠词 `7.9%–8.3%`（电报率 `<1%`），`JobBench` `5.31%`；
3. **`DS-v4.1-1214`**：Agent `Frozen-48` 冠词 `2.24%`（电报率 `35.3%`），紧凑但仍具分点结构；但在单轮多模态 10-opt 上进一步加重成极度电报体（同事抽查中位 1,151 tok：`"We need solve. Need understand shape factor concentric spheres?..."`）；
4. **`GLM-5.4`**：Agent `Frozen-48` 冠词 `1.62%`（电报率 `57.1%`）；
5. **`Kimi K3.1 Pro`**：**全赛道无差别极度电报体**——Agent `Frozen-48` 冠词低至 **`0.63%`**（34 题交集仅 `0.38%`）、电报率 **`88.3%`**、单轮反比 Qwen 长 `5.2×`，且 `17.9%`（`35/196`）思考轮含第三人称 `"Kimi"` 品牌自指；SciCode 冠词 `1.11%`、电报率 `73.6%`。

### 发现 3：`Qwen3.8-Flash-Next` 自身已在纯文本/难题上存在“双模式分裂”，而 `Qwen3.8-27B` 底座是干净自然英语

- **已核实事实**：
  - 在多模态视觉（`rollouts_qwen_wave1_2800.jsonl:1-3`）与快速简单代码（`source_d_qwen_fast_replay.jsonl:1-4`）上，`Qwen3.8-Flash-Next` 输出标准自然英语（`"The user wants me to carefully analyze the diagram..."`）；
  - 但在纯文本多选 `mmlu_pro_210.jsonl`（**`210/210 = 100%`**）、难题 `calibration_360_qwen65k_rollouts.jsonl`，以及直调本地 `Qwen3.8-Flash-Next` 服务问 `"Solve: what is 17 * 23?"` 时，模型原生思考会切入 `"We need answer user: ... Simple arithmetic. Need final concise with reasoning."` 模式；
  - 有趣的是，即使在 `Qwen3.8-Flash-Next` 自身评估下，其自然英语 `<think>` 的首段 PPL（`2.25` / 2K 字 `1.62`）依然明显低于其 `"We need..."` 模式的 PPL（`3.65`），说明自然英语模式仍是其更低困惑度、更顺滑的骨干分布。
- **工程含义**：当微调目标学生就是 **`Qwen3.8-Flash-Next`** 时，用 `Qwen3.8-Flash-Next`（`enable_thinking=False`）本身来改写异构电报体可实现 100% 训推底座同源对齐；**但必须在改写提示词和自动化门禁中显式拦截 `We need / Need` 式回退**，防止改写器把 Kimi 电报体改成 DS 电报体。

---

## 3. 前序 `Qwen3.8-Flash-Next` Agent 因果改写小试摘要（V0 → V1 → V2）

在 `targeted_500_v2.jsonl` 分层抽取的 `N = 10` 条 Kimi Agent 轨迹（`44` 轮 `<think>`）上，此前已完成零外网成本的 V0 / V1 / V2 对照（完整记录见本地 `31-qwen-next-rewrite-kimi-telegraph-pilot-20261215.md`）：

| 组别 | `<think>` PPL (tok加权 / 轨中位) | `action` PPL (未改动作) | 冠词占比 | 关键发现 |
| --- | :---: | :---: | ---: | --- |
| **V0 · Kimi Raw** | `6.47` / `7.08` | `1.179` | `0.17%` | 动作本身干净，但 `<think>` 分布距离极远（原生 Qwen 的 `5.0×`） |
| **V1 · Qwen-Next 裸改写（无上下文）** | `3.98` / `4.16` (`-38.6%`) | `1.212` | `7.86%` | 书面膨胀 `1.56×`；末轮误执行成对用户回复并编造路径；1 轮误翻中文 |
| **V2 · Qwen-Next 因果前缀改写** | **`2.98` / `2.91` (`-53.9%`)** | **`1.203`** | **`3.92%`** | 根治 V1 全部 3 项隐患；`slice5` 最低达 `1.79`（追平 `DS-1214 1.76`）；暴露超长轮（`>2.8K`）透传与 `0.43×` 过度压缩两类长尾，需分段改写 + 门禁封堵 |
| **参照 · `DS-v4.1-1214` / 原生 `Qwen-Next`** | `1.76` / `1.30` | `1.407` / `1.104` | `2.14%` / `2.57%` | 对齐天花板基准 |

---

## 4. 受控 A/B 实测：纯 `(Q, A)` 答案条件重建提示词 vs 教师草稿驱动的因果混合提示词（`Qwen3.8-Flash-Next` 改写器）

针对微调目标就是 **`Qwen3.8-Flash-Next`** 这一前提，我们在本机 `Qwen3.8-Flash-Next`（`enable_thinking=False`, `temperature=0.2`）上对 **`N = 8` 题全配对样本**（`4` 题重度电报体 `Kimi3.1` SciCode [`v1_prod`] + `4` 轮重度电报体 `Kimi3.1` Agent [`targeted_500_v2`]）做了三臂受控 A/B，并逐条开箱阅读了全部 `8/8` 原文：

- **Arm 0（`Raw Kimi`）**：原始 Kimi 电报体 `<think>`；
- **Arm 1（`QA-Rebuild`）**：原封不动使用 纯 `(Q, A)` 答案条件重建提示词（仅输入 `Question + Answer`，要求以无 Markdown 内心独白重建思考过程、不暴露已知答案）；
- **Arm 2（`Hybrid-Trace`）**：融合 无 Markdown 内心独白风格约束（内心独白、禁 Markdown、直接返回）与**严格因果的教师草稿输入**（输入 `Question/Context + 本轮电报体草稿`，**不展示最终答案或未来工具调用**，要求 `keep all steps, including unsuccessful trials`）。

### 4.1 量化主表（`Qwen3.8-Flash-Next` 零生成双 PPL + 文风/泄露全检）

| 赛道 & 实验组 | 样本量 | **`think` PPL** *(越低越贴合 Next)* | **`answer/action` PPL** *(越低因果保真越高)* | 冠词 `art%` | 长度比 (`vs Raw`) | Markdown 泄露题数 | 电报回退开场 | **元提示/答案泄露** |
| :--- | :---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: |
| **SciCode · Arm 0 `Raw Kimi`** | 4 | `7.50` | `1.288` | `0.07%` | `1.00×` | `2/4` | `4/4` | `0/4` |
| **SciCode · Arm 1 `QA-Rebuild`** | 4 | **`1.55`** (`-79.3%`) | `1.336` | `8.63%` | `1.56×` | **`3/4`** | `0/4` | **`2/4` (50%!)** |
| **SciCode · Arm 2 `Hybrid-Trace`** | 4 | `2.64` (`-64.8%`) | **`1.322`** | `9.34%` | `1.72×` | `2/4` | `0/4` | `1/4` *(草稿回声)* |
| **Agent · Arm 0 `Raw Kimi`** | 4 | `9.25` | `2.413` | `1.50%` | `1.00×` | `0/4` | `2/4` | `0/4` |
| **Agent · Arm 1 `QA-Rebuild`** | 4 | **`2.77`** (`-70.1%`) | **`3.701` (`+1.29` 暴涨!)** | `13.25%` | **`0.54×` (腰斩)** | `0/4` | `0/4` | `0/4` *(但隐性剧透参数)* |
| **Agent · Arm 2 `Hybrid-Trace`** | 4 | `3.19` (`-65.5%`) | **`2.611` (`+0.20` 稳住)** | `11.11%` | `1.37×` | `0/4` | `0/4` | **`0/4`** |
| **全集 · Arm 0 `Raw Kimi`** | 8 | `8.38` | `1.851` | `0.78%` | `1.00×` | `2/8` | `6/8` | `0/8` |
| **全集 · Arm 1 `QA-Rebuild`** | 8 | **`2.16`** | `2.518` | `10.94%` | `1.05×` | `3/8` | `0/8` | `2/8` |
| **全集 · Arm 2 `Hybrid-Trace`** | 8 | `2.92` | **`1.967`** | `10.23%` | `1.54×` | `2/8` | `0/8` | `1/8` |

#### 逐题明细（`N = 8`）

| 题号 | 赛道 | `Raw` (`tPPL` / `aPPL`) | `QA-Rebuild` (`tPPL` / `aPPL` / `md`) | `Hybrid-Trace` (`tPPL` / `aPPL` / `md`) | 关键开箱现象 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `scicode_L255` | SciCode | `7.34` / `1.17` | `1.79` / `1.20` / `0` | `4.02` / `1.20` / `0` | **`QA-Rebuild` 泄露 `"The provided answer matches..."`**；`Hybrid` 照译 Kimi 机械开场拉高 `tPPL` |
| `scicode_L253` | SciCode | `6.03` / `1.46` | `1.49` / `1.59` / `2` | `2.68` / `1.49` / `0` | **`QA-Rebuild` 两次泄露 `"The provided answer uses..."`** 且 `aPPL` 更高 (`1.59` vs `1.49`) |
| `scicode_L232` | SciCode | `5.85` / `1.22` | `1.55` / `1.27` / `5` | `2.10` / `1.23` / `4` | 两者均泄露 LaTeX/Markdown；`Hybrid` 完整保留了 `T=10000, N=10000 => 2.4GB` 内存估算 |
| `scicode_L241` | SciCode | `10.80` / `1.30` | `1.39` / `1.27` / `11` | `1.77` / `1.38` / `7` | `Hybrid` `1/4` 触及 `max_tokens=1600` 截断并出现 `"re-read the prompt's draft notes"` 回声 |
| `agent_L43_m2` | Agent | `13.49` / `3.40` | `2.87` / **`5.59`** / `0` | `4.39` / **`3.71`** / `0` | `QA-Rebuild` 丢掉 10-turn 预算与并行读规划，导致真实工具动作 `aPPL` 暴涨 `+2.19` |
| `agent_L15_m5` | Agent | `1.80` / `1.29` | `2.85` / `1.34` / `0` | **`1.75`** / `1.41` / `0` | **`QA-Rebuild` 丢光全部 TTL 时钟算术推导**并直接复读工具参数 5 个文件名；`Hybrid` 完整保留且 `tPPL` 优于原文 |
| `agent_L44_m2` | Agent | `10.53` / `1.98` | `2.85` / `2.10` / `0` | `3.05` / **`1.99`** / `0` | `Hybrid` `aPPL` 几乎无损 (`1.98 → 1.99`)，保留中文题干约束与并行探索策略 |
| `agent_L45_m2` | Agent | `11.18` / `2.99` | `2.51` / **`5.77`** / `0` | `3.57` / **`3.34`** / `0` | `QA-Rebuild` `aPPL` 暴涨 `+2.78`，丢弃工具约束与排障预算规划 |

### 4.2 开箱逐条审计抓出的三大实锤结论

1. **实锤 1（粉红大象 + `arXiv:2607.14552` 答案泄露复现）**：尽管 纯 `(Q, A)` 重建提示词明确写了 `"you should NOT let anyone know that you already know the answer"`，在 SciCode 上仍有 **`2 / 4 (50%)`** 的 `QA-Rebuild` 输出直接把 `"The provided answer"` 写进了 `<think>`：
   - `scicode_L255`：`"...implement Ridge regression within LOOCV. The provided answer matches this interpretation perfectly."`
   - `scicode_L253`：`"...Refining the code to match the style of the provided answer which is concise and uses np.float64 explicitly in sum. The provided answer uses: permittivities = np.asarray(...)"`
2. **实锤 2（多轮 Agent 上纯 `(Q, A)` 严重掏空推理深度并拉爆 `action` PPL）**：
   - 在 `agent_L15_m5` 中，原始教师在调 5 个并行 `read_file` 前，先完整推演了 Test 1 的滑动/硬过期时钟逻辑（`clock=100, sliding=15, hard_max=35, hard expiry=135, advance(13)->113...`）；`QA-Rebuild` 仅看工具调用 JSON，把整段核心推演删到零，缩水成 384 字空壳，并在末尾直接抄出答案里的 5 个文件名（事后剧透），全组 Agent 长度腰斩至 `0.54×`、`action` PPL 恶化 **`2.413 → 3.701`**；
   - 而 `Hybrid-Trace` 完整保留了全部时钟算术与 `10`-turn 预算决策，将 `action` PPL 稳稳压在 **`2.611`**（`agent_L44_m2` 几乎零损失 `1.98 → 1.99`）。
3. **实锤 3（揭示 `QA-Rebuild` 在 SciCode 上 `tPPL` 更低 `1.55 vs 2.64` 的真实原因，以及如何两全其美）**：
   - `QA-Rebuild` `tPPL` 极低（`1.39–1.79`，直逼原生 `Qwen-Next` 地板），核心原因是它以 `Qwen-Next` 原生语感起手（`"The user wants a Python function to calculate..."`）；
   - `Hybrid-Trace` `tPPL` 偏高（`2.64`）不是因为保留了推理步骤，而是因为我们逐字翻译了 Kimi 开头的机械模板废话（`"I need to respond with a single complete python code block containing all required function definitions, keeping it clean and without external tools..."`），同时 `1/4` 样本因输入提示写了 `"draft notes"` 产生了 `"re-read the prompt's draft notes"` 回声，且**两组在 SciCode 上都分别有 `3/4` 和 `2/4` 忽视了软性“禁 Markdown”指令**！

---

## 5. 定版落地规格：面向 `Qwen3.8-Flash-Next` 的 V3 生产改写提示词与 5 道硬门禁

结合 V2 因果前缀小试 + 本次 `QA-Rebuild` vs `Hybrid-Trace` 实证，面向 **`Qwen3.8-Flash-Next`** 微调的离线改写生产配方正式收敛为 **V3（因果草稿保真 + 剥离机械开场 + 零粉红大象 + 5 道硬门禁）**：

### 5.1 推荐生产提示词（`Qwen3.8-Flash-Next`, `enable_thinking=False`, `temperature=0.2`）

```text
System Prompt:
You are converting a solver's compressed scratchpad for the current step into natural, grammatical first-person inner monologue.
Requirements:
1. Preserve every substantive reasoning step, equation, numerical check, variable/file name, edge-case analysis, tool-budget plan, and unsuccessful trial or self-correction from the scratchpad.
2. Start naturally by framing the task or current observation in plain first-person English (omit robotic boilerplate about output formatting like "I need respond code block only").
3. Write strictly in complete, grammatical prose (proper articles a/an/the, infinitive "to", and subjects). Never copy telegraphic fragments.
4. Use plain-text paragraphs only: do NOT use Markdown bold (**), headings (#), fenced code blocks (```), or LaTeX display blocks ($$).
5. Output ONLY the inner monologue directly with no preface, meta-commentary, or mention of any scratchpad, draft, or answer.
```

> **输入铁律（防 `2607.14552` 与 `2612.02919` 剧透）**：
> - **单轮任务（SciCode / STEM / 多模态）**：输入 `Question` + `Teacher <think>`（超 `1,800` 字符按自然段分块），**绝不喂 `Gold Answer / Code`**；
> - **多轮 Agent**：第 `t` 轮只喂截断后的因果历史 `messages[0:t]` + 本轮 `Teacher <think>`，**绝不喂本轮 `tool_calls` 参数、未来轮观测或最终提交结果**；
> - **极少数“有好动作/好答案、完全无 `<think>`”的补链场景**：才启用答案条件重建思路，但仍须按 `Actions Without Reasons`（`arXiv:2612.02919`）**遮蔽下一步具体工具参数**并用冻结 `Qwen-Next` 对真实动作的条件 PPL 筛优 + 严禁 `"provided answer"` 泄露。

### 5.2 上训前必过的 5 道自动化硬门禁

1. **零泄露门禁（正则必杀）**：命中 `provided answer|given answer|draft notes|scratchpad|original notes|rewrit|telegraph|\bKimi\b|\bDeepSeek\b` 一律打回重试（`temperature=0.35`，最多 2 次，仍不过则剔除）。
2. **纯文本 / 去 Markdown 门禁**：扫描 `**`、`` ``` ``、`^#{1,4} `、`$$`；要求严格纯独白赛道（如多模态/单轮数学）直接拦截重试或安全剥壳。
3. **反电报 & 反原样透传门禁**：强制 `article_pct >= 3.0%`、句首无 `^(We need (?!to\b)|Need |I need (?!to\b)|Should )` 回退，且 `SequenceMatcher(rewritten, raw) <= 0.80`（堵死 `Qwen-Next` 在长轮偷懒照抄原文或滑回 `"We need..."` 习气）。
4. **保真与防腰斩门禁**：超 `1,800` 字符按自然段分块、`max_tokens = max(1024, int(raw_tok * 2.2) + 512)`；强制 `finish_reason == "stop"`、`0.85 <= char_ratio <= 1.85`、关键数字/标识符召回 `>= 0.90`。
5. **零生成双 PPL 准入门禁（基于 `Qwen3.8-Flash-Next`）**：必须同时满足 **`think_ppl_after <= 0.65 * think_ppl_before`**（或 `<= 2.5`）且 **`answer_or_action_ppl_after - before <= +0.10`**（防止改写掏空推理导致后续动作脱节）。

---

## 6. 证据边界：已核实事实 vs 未验证假说

- **已核实事实（Verified Facts）**：
  - `DS-1017` 单轮 SciCode `100%` 电报体 vs Agent `AB-120 (0.5%)` / `τ³ (0.0%)` 自然英语；
  - `Qwen3.8-Flash-Next` 在纯文本/难题上存在双模式分裂（`mmlu_pro_210` `210/210` `"We need..."`，自然英语段首段 PPL `2.25` 优于 `"We need..."` 段 `3.65`）；
  - `Qwen3.8-Flash-Next` 改写 Kimi 电报体时，`QA-Rebuild` 虽然 `tPPL` 最低（SciCode `1.55`、Agent `2.77`），但在 SciCode 上发生 **`2/4` 显式 `"The provided answer"` 泄露 + `3/4` Markdown 泄露**，在 Agent 上长度腰斩 `0.54×`、丢光算术推演并将 `action` PPL 拉爆 **`2.413 → 3.701`**；
  - `Hybrid-Trace` 将 Agent `action` PPL 稳在 `2.611`、全集 `<think>` PPL 从 `8.38` 降至 `2.92`，但需剥离 Kimi 机械格式开场并加 `0`-meta 与分段硬门禁。
- **未验证假说（Unverified Hypotheses & Next Step）**：
  - V3 生产提示词能否在单轮 SciCode 上把 `Hybrid` 的 `tPPL` 进一步压进 `<= 1.8` 且保持 `0/N` 泄露与 `0/N` Markdown，以及真实 `N=500–1,000` 微调后 `Qwen3.8-Flash-Next` 在下游榜单（SciCode / Agent / 多模态）的净涨点幅度，尚待下一轮小规模微调 A/B 实测闭环验证。

