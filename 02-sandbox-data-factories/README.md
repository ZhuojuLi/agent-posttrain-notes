# Track 02 · Verifiable Sandbox Data Factories & Zero-Variance Recovery

**可验证沙盒数据工厂、四轴能力分桶与全错难题（Zero-Variance）回收**

[← Root Index](../README.md) · [LESSONS.md](../LESSONS.md) · [PAPERS.md](../PAPERS.md)

> **Scope / 范围**：Automated post-training data closed loops; `E1–E4 × A1–A5` four-axis and `C1–C6` three-axis orthogonal Agent capability bucketing; executable Python `assert` synthesis with `+52.5 pt` scaling headroom; negative zero-variance (all-wrong) recovery through neutral scientific-spec hints (`Arm A v2`, not raw-label rewriting); SciCode-to-multimodal transfer guardrails; cold-start multi-turn Agent harness data synthesis; post-Oct 2026 open-source Agent SFT dataset & license intake auditing (`Nex-N3` `352,652` rows / `23,643` multi-turn trajectories); 3-plane decoupled data-flywheel architecture (`Data / Control / Factory Plane`, `N01–N37` normative acceptance matrix); and First-Principles outer-loop flywheel pruning with critical absorption of 11 foundation-model post-training principles + 65+ H2 2026 papers.
>
> 本专题把“错题”视为待审计的状态转移系统，而非可直接模仿的答案：先隔离评测、验真标签与环境，再以独立多标签归因、学生可达性筛选、执行/扰动/过程负控和严格训练账本形成闭环。核心边界是：**答案正确、程序可跑、文本干净、任务完成，都不能单独推出轨迹可训。**

## 2. Core Methodologies & Engineering Architecture / 核心方法论与架构体系

### 2.1 Unified control loop / 统一闭环：从证据到训练资产

整套系统可压缩为一条带反馈的验证管线，而非一次性的“生成—过滤—蒸馏”：

```text
License + decontamination + frozen evaluation
        ↓
Harness/environment baseline → repeated-run noise floor δ
        ↓
Independent multi-label failure attribution → cross-domain capability buckets
        ↓
Task/environment synthesis → executable verifier + process evidence
        ↓
Student-first ZPD screen → teacher solve / recovery / replay routing
        ↓
Sandbox + mutation + negative-control + concurrency + blind-audit gates
        ↓
Three-field train JSONL + one-to-one qualification/verifier sidecars
        ↓
SFT / RLVR / Stop-DPO / Action-Contrast DPO → frozen independent re-evaluation
        └──────────────── failure evidence returns to attribution ────────────────┘
```

闭环的控制对象必须分层：模型权重、Agent Harness、Serving/Infra、任务生成器分别版本化；测模型时锁死 Harness SHA，改 Harness 时锁死模型权重。候选改动只有在收益超过重复基线测得的经验噪声地板 \(\delta\) 时才接受，或由明确 token 节省证明其价值；否则记入 ledger，避免反复探索已证伪路径。Serving 改动另过静态检查、16 个固定种子探针的 `max|Δlogp|` 无损验收、256K 多轮隔离零崩溃压测，不能拿吞吐提升替代数值等价。[方法来源](agent-posttrain-data-and-eval-2026h2-20261212/05_harness_rsi_rrsi_modularrsi_2026h2.md)

### 2.2 Orthogonal capability coordinates / 正交能力坐标

单轮与多轮使用两套兼容坐标，共同原则是**环境、能力、难度、卫生分离，能力谓词独立判定**：

| 坐标层 | 工程定义 | 对造数的约束 |
| --- | --- | --- |
| 单轮轴 1 | `C1..C6` 六个通用原子能力，独立布尔、多标签共现 | 一道题可同时保留多个能力证据，禁止 `if/elif` 单选瀑布 |
| 单轮轴 2 | `Subject / Modality` 静态学科与模态元数据 | 只描述载体，不冒充底层能力 |
| 单轮轴 3 | `M1..M4` 失效机制；`M4` 隔离疑似脏题 | 先排除数据/标签问题，再解释能力缺口 |
| Agent 轴 1 | `E1` 代码终端、`E2` 有状态多工具、`E3` 多轮用户与规则、`E4` 深度检索与长程专业交付 | 组织 Benchmark、环境及终态验证方式 |
| Agent 轴 2 | `A1` 主动探索、`A2` 多源约束融合、`A3` 有状态精准落地、`A4` 自验证与恢复、`A5` 视界/并发/预算 | 同一 `A_i` 必须跨多个 `E_j` 同步造题，防背场景 |
| Agent 轴 3 | 短程 `1–5` 轮、中程 `6–20` 轮、长程 `20+` 轮；锚点 `≤15%`、ZPD、双方全错隔离区 | 防止短样本淹没长程规划，分开 SFT 与 RLVR 头寸 |
| Agent 轴 4 | 独立 RootFS、防联网抄答案、0-Echo、协议与去污门禁 | 属前置基础设施/卫生条件，绝不混入能力桶 |

`A2` 的跨载体冲突、`A4` 的 `Execute → Verify → Fix`、`A5` 的并发与停止效率均应显式入题；异常恢复轨与顺风轨分桶，不能用平均表现互相掩盖。`E/A` 规格由 440 题多环境配对实测落位，并对 72 道失败轨迹做独立多标签统计；三轴体系则由 960 条跨领域轨迹验证。[Agent 分类学](agent-data-bucketing-and-atomic-taxonomy-20261214/02_orthogonal_4axis_agent_taxonomy_and_empirical_mapping.md) · [三轴实证](posttrain-closed-loop-and-3axis-taxonomy-20261210/01_2026h2_3axis_capability_taxonomy_and_drift_elimination.md)

### 2.3 Environment and verifier factory / 环境与验证器工厂

每个可训练环境标准化为五元组：

$$
\mathcal E=(\text{Task Dataset},\ \text{Agent Harness},\ \text{Stateful Environment},\ \text{Action/Tool Space},\ \text{Programmatic Verifier}).
$$

代码任务以 `<meta>/<problem>/<reference_code>/<test_suite>` 承载；工具任务以 SQLite、FastAPI/MCP、用户模拟器和真实状态迁移承载；办公任务以 OOXML 可执行规则、公式重算和产物检查承载。验证必须拆成四个物理独立的门：**结构合法、验证器忠实、当前学生可解、并发基建可靠**。镜像启动或单次 `passed=True` 只覆盖其中极小部分。[Coding 工厂](agent-posttrain-data-and-eval-2026h2-20261212/02_coding_terminal_agent_data_2026h2.md) · [Tool/Office 工厂](agent-posttrain-data-and-eval-2026h2-20261212/03_tool_policy_and_work_agent_data_2026h2.md)

科学代码的关键执行细节是模块隔离而非裸拼接：

```python
exec(compile(code, "candidate_solution.py", "exec"),
     {"__name__": "candidate_solution"})
# 在同一命名空间执行官方 test_suite；诊断保留 err[-800:]
```

AST 将顶层 `assert` 改为聚合诊断 `[MULTI_ASSERT_DIAG]`，一次暴露全部失败断言；Stub 突变与返回值 `1.15x+0.05` 微扰负责戳穿空实现和宽容差。隐藏测试、蜜罐、洁净环境重跑、未见初始状态/布局复测共同抑制 Reward Hacking。任何验证器上线前必须做换金标、错返回值、空实现和异常观测负控，误放率硬门 `<1.0%`。[执行断言复盘](posttrain-closed-loop-and-3axis-taxonomy-20261210/03_exec_assert_4source_scaling_and_50pt_acceptance.md)

### 2.4 Difficulty and reliability are separate measurements / 难度与可靠性分离

对 \(n\) 次 rollout、其中 \(c\) 次通过，报告无偏的

$$
\mathrm{pass@}k=1-\frac{\binom{n-c}{k}}{\binom nk},
$$

同时单独记录 \(k\) 次全部通过的 \(\mathrm{pass}^{k}=\mathbb E[\prod_{i=1}^{k}\mathbf 1(V(y_i)=1)]\)。前者问“能力边界是否可达”，后者问“策略是否可重复交付”；不能用一次成功或 \(\mathrm{pass@1}\) 代替稳定性。工具/政策任务用 `k=4` 同时报 `pass@1 / pass@4 / pass^4`，并保存环境初态、工具返回、终态与重放结果。

学生优先筛选的目的不是堆全难题，而是找到“教师可靠会、学生尚未稳定会”的 ZPD。扩产门为 Teacher `pass@1 ≥80–85%`、Student 约 `25–45%`、负控 `<1.0%`、并发 `0%` 抖动、20 题闭卷抽检无隐式接口契约。基础设施超时与容器异常进入 WAL/重跑账本，训练时 mask，不应武断记成学生负奖励。[冷启动规格](agent-posttrain-data-and-eval-2026h2-20261212/README.md)

### 2.5 Negative zero-variance recovery / 全错组的可验证回收

对组内奖励 \(r_i\)，典型组归一化优势为

$$
\hat A_i=\frac{r_i-\mu_G}{\sigma_G+\epsilon}.
$$

全错组 \(r_i=0\) 使 \(\mu_G=\sigma_G=0\)，因而 \(\hat A_i=0\)：这就是 negative zero-variance，继续采样不会自动产生学习梯度。但“全错”还可能由截断、毒标签、裁判假阴性或环境故障造成，必须先法医拆分，不能立刻喂答案。

恢复流水线为：

1. **Stage 0 · 零成本伪失败剥离**：先查去污/盲测隔离；仅当参考输出不含预期 `nan/inf` 或独立复核判错时才启用该卫生拒绝；对 `finish_reason="length"` 以 `65,536` token 重跑 `pass@2`；教师已答对但仅因品牌、重复或长度合规拒批者，直接做分布内精炼。
2. **Stage 1 · 三方自洽**：联合审查题面、物理/数学约束、参考实现/金标与双方错解；公式量纲、守恒律、样例、随机种子、API 契约任一冲突即进入修复/隔离池，禁止引导式 SFT。
3. **Stage 2 · 双模式诊断**：先定位 `first_error`。仅学生自产轨迹前段真实可执行、错误较晚且不超过两轮修复时用 `Local-repair`；早崩、错误假设锁死或跨家族前缀偏移时，改用 `Hint-restart`。
4. **Arm A v2 · 中性科学规格**：从执行差异提炼**零代码、零数字答案常量、零禁止否定句**的正向物理/算法规格；开全新无历史会话，仅凭原题与规格闭卷 `Pass@4` 重解；入库物理剥离规格卡。
5. **Stage 3 · 分布内重写**：只向精炼器提供原题与已通过的核心思路骨架，补足关键变换动机、验算锚点和自然推导，去除对诊断上下文/规格的依赖。
6. **Stage 4 · 硬门与路由**：原单测、扰动差分、变量归一化 AST、独立盲审、动态元词/规格短语/题干归因审计共同验真；仅保留一条最短且完整、过程合格的正向轨迹。仍不能闭卷复现者留作 `problem + gold/test harness + verifier` 的 RLVR 种子，不强榨成 SFT。

完整门控见[回收工程规格](all-wrong-problem-recovery-20261209/03_recovery_pipeline_gates_and_pilot_spec.md)。白盒 OPSD 的 logit-KL、教师置信度加权或学生支撑投影不能简单等同于黑盒 prompt 蒸馏；后者把特权信息直接暴露给生成器，必须额外证明剥离后的上下文自洽与学生可达性。[机制边界](all-wrong-problem-recovery-20261209/01_literature_verification_and_gap_analysis.md)

### 2.6 Training contract and credit assignment / 训练契约与信用分配

训练 JSONL 顶层严格只有 `["uuid","messages","tools"]`；`verifiers.jsonl` 与资格 sidecar 按 UUID 一对一旁挂，包含 `turn_loss_mask`、验证器版本和内容哈希。SFT/RLVR 做 `50/50` 零重叠切分，监督 token 账本只计应学习的 assistant 输出，排除 `role="tool"` 观测。

监督损失按全局可训集合 \(M\) 归一化：

$$
\mathcal L=-\frac1{|M|}\sum_{t\in M}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

坏步保留报错上下文但置 `loss:false`，禁止空 `<think>`、畸形工具 JSON、丢失尾轮和中段系统消息入训；长上下文压缩采用全局 `1/|M|` 与跨段 GAE，而非段均值。稀疏 MoE/QSA 进入 RLVR 时锁定 `TITO + R³`、冻结确定性 `torch.topk` Indexer、`IcePop (β=2)`，避免重分词、专家路由和稀疏索引在训推间翻转。

同题多采样可零额外生成地产生 `Stop-DPO`：`chosen` 必须正常停止、过程验证合格，`rejected` 必须有超时、重复尾循环或明确错误归因；长度只在资格与证据并列后作末级排序。`Action-Contrast DPO` 对齐首个分叉动作，如澄清、查政策、回读或修复，而非给整条长轨一个含糊偏好。[多轮卫生](agent-posttrain-data-and-eval-2026h2-20261212/03_tool_policy_and_work_agent_data_2026h2.md)

### 2.7 Nine-dimensional qualification ledger / 九维正交资格账本

多模态与 Agent 共用以下 sidecar 语义；未检查项一律 `UNKNOWN`，绝不默认真：

| 字段 | 独立含义 |
| --- | --- |
| `answer_pass` | 最终答案/终态通过其实际验证器 |
| `hygiene_pass` | 文本卫生通过，不等于 native、faithful 或可训 |
| `provenance_verified` | 来源、版本、生成参数及内容哈希可核验 |
| `observation_verified` | 视觉、工具返回及状态观察有独立证据 |
| `reasoning_verified` | 关键推导、计算与动作因果成立 |
| `shortcut_reviewed` | 元博弈、格式示例、窥测与盲猜风险已裁定 |
| `normal_stop` | 明确 `finish_reason == "stop"`；缺失即 `UNKNOWN` |
| `sft_eligible` | 上述必要条件全部为真才可导出 |
| `dpo_eligible` | 在 SFT 合格之上，`rejected` 还有独立失败归因 |

候选生成与严格训练导出分离；导出时重新校验资格、三字段 schema、UUID 唯一性和 sidecar parity。验收凭据绑定 `(prompts, images/envs, gold, verifier, candidate_pool)` 的 SHA-256，上游任一变化即作废。[资格账本](scicode-to-multimodal-transfer-retrospective-20261214/README.md)

## 3. Key Empirical Findings & Quantitative Decisions / 关键实证结论与定量定案

### 3.1 Attribution and executable scaling / 归因与可执行扩量

- **多标签不是标注偏好，而是测量有效性前提**：真实错题中 `50.1%` 有两个及以上共存错因；单选分类换序可令桶占比摆动约 `30–50 pp`，而最终对错裁判一致性 `κ=0.85–0.93`，细粒度单选错因仅 `κ=0.05–0.35`。本地 960 条轨迹的正/逆序漂移由 `29.9 pp` 降为 **`0.00 pp`**。[实证](posttrain-closed-loop-and-3axis-taxonomy-20261210/01_2026h2_3axis_capability_taxonomy_and_drift_elimination.md)
- **四级差距放大不可混分母**：原始 `22,532` 题粗筛剔除 `37%` 后余 `14,188`；360 题 `65K` 抽样中学生/教师为 `45.3%/85.0%`，含 `52.5%` 硬失败、`40.3%` 超 32K 过度思考、`45.3%` 撞 65K 截断；20 道自造新题为 `60.0%/100.0%`；最终 5,479 条独立包为 **学生 `34.5%` vs 教师 `85.0%/87.0%`**，可教空间 `+50.5～+52.5 pt`，不是训练后涨幅。[四级验收](posttrain-closed-loop-and-3axis-taxonomy-20261210/03_exec_assert_4source_scaling_and_50pt_acceptance.md)
- **验证器修复有独立反事实收益**：模块命名空间隔离使闭卷通过由 `18/20` 到 `20/20`；聚合断言使两轮修复从约 `57.2%` 提至 `66.8–69.9%`。其中外源高难路线净收 `2,298/3,400=67.6%`，存量升维净收 `1,013/1,450=69.9%`，后者双教师过审 `971/1,013=95.9%`。
- **底盘也要验稳**：2,000 道首遍已过题补跑至 `Pass@4`，抓出 `557/2,000=27.9%` 运气通过题；教师蒸馏净增 497 条稳固样本，同时永久拉黑这 557 个自回放 ID。
- **万级扩量不是同种子反复 Evol**：四源异构采用 `20:55:25` 难度金字塔、17 个科研库专题且每专题 `≤35` 题、约 `20%` `Pass@4=4/4` 且 `≤14.5K` token 的真会回放；题干 Embedding 余弦 `≤0.85`、变量归一化 AST Jaccard `≤0.80`，500 次金标扰动负控 `0/500` 误放。

### 3.2 Controlled recovery decision / 全错回收受给定案

两套原始池先推翻了“失败即能力缺口”：SciCode 双错池 249 条中，`9/9` `stdout_nan_inf` 全为误杀；185 条跨家族拒批里 `40/185=21.6%` 明确指向题面公式/算例错误；上游 60 题深查则是 `45.0%` 题面/标签噪声、`18.3%` 裁判假阴性，仅 `35.0%` 真能力缺口。另一 884 题双错池的学生缓存中，`761/1,748=43.5%` 是长度截断，SciCode 在 32K 下达 `70.6%`；教师另有 `146+` 条 MCQ 已答对却被质量门误拒。[原始尸检](all-wrong-problem-recovery-20261209/02_local_all_wrong_pool_forensics.md)

| 30 题同预算指标 | Arm A v2：中性规格闭卷重解 | Arm B：Raw-Label 逆向补 CoT |
| --- | ---: | ---: |
| 沙盒/门控回收 | **`46.7% (14/30)`** | 沙盒 `16/30`，过防泄密门后仅 **`10.0%`** |
| 独立盲检上帝视角/伪推导 | **`0.0% (0/14)`** | **`80.0% (8/10)`** |
| 中位思考长度 | `38.2K → 11.9K`，压缩 `3.21×` | 复杂推导空洞坍缩约 `90–98%` |
| 相对参考实现的归一化 AST 相似度 | 中位 `0.24` | 中位 `0.79`，呈换皮复刻 |

因此生产定案是 **Arm A v2 胜出、Arm B 禁用**。44 道洁净自包含双错题全量扩推净收 **`19/44=43.2%`**，另有 9 道 `nan/inf` 误杀由规则零成本捞回；其余转 RLVR/学科补课。迁移到 HLE/视觉后，又发现朴素正则漏掉 `8/29=27.6%` 隐蔽剥卡残留，故增加动态题干元词、规格连续短语、虚构题干归因和浅思考跳步检查，并可替换为同题洁净兄弟轨迹。[A/B 与扩推](all-wrong-problem-recovery-20261209/04_empirical_arm_a_vs_b_and_4layer_hygiene_results.md)

### 3.3 Cold-start production quantities / Agent 冷启动试产定量

| 决策面 | 定量规格与硬门 |
| --- | --- |
| 评测锚点 | Terminal-Bench 4.1 `66` 题；tau2 `279` 题（`50/115/114`）+ tau3-Banking `97` 题、约 `700` 文档/`195K` token；JobBench `65 main/63 easy` |
| 裁判边界 | 前两者以程序/DB/政策断言为主；JobBench 是 LLM judge 与每题 `>35` 项二值 rubric，必须锁裁判版本、提示和轨迹，不是确定性验证器 |
| 双轨试产 | Coding/Terminal `N=48`：24 CLI + 24 仓级；Tool/Office `N=60`：30 状态工具/政策/故障 + 30 异构办公产物 |
| 采样与负控 | Coding `k=3`、5 臂容器负控 `<1%`；Tool/Office `k=4`、4 类状态/产物负控 `<1%`；均含 `3×` 并发稳定性检查 |
| 扩产放行 | Teacher `≥80–85%`、Student `25–45%`、并发 `0%` 抖动、20 题闭卷零隐式契约、三字段与旁挂验证器完整 |
| 可复用规模 | OpenThoughts-Agent `100K SFT + 5K RL`；TerminalTraj `32K` 镜像/`50K+` 轨迹；SWE-rebench V2 `32K+` 任务、20 语言；AWM `1,000` SQLite+MCP 应用 |
| 办公实证 | OfficeRL `675` 条可执行 OOXML 规则，SpreadsheetBench `42.0→60.8%`（`+18.8 pp`），PPT-Eval `32.5→52.5%`（`+20.0 pp`） |

基线还须记录 `Model vs Harness vs Env` 三路归因。冗长治理以综合负载实测的约 `148K` 输出 token、`25.8–26.1 min/题` 为病灶画像，但不能错标成单一 Coding 榜单结论；优先剪答后 slack 与重复尾循环，保留前期诊断骨架。[Benchmark 核验](agent-posttrain-data-and-eval-2026h2-20261212/01_benchmarks_and_harness_verification.md) · [试产总纲](agent-posttrain-data-and-eval-2026h2-20261212/README.md)

### 3.4 Post-Oct 2026 open-source intake, 3-plane flywheel specification & outer-loop pruning / 开源语料准入、三平面飞轮规范与外环精简

- **开源 Agent 语料默认 `sft_eligible=UNKNOWN`，入库必过协议与过程双门**：对 `Nex-N3-266B-Base-Tiny-SFT`（`352,652` 行 / `23,643` 条多轮轨迹）及 2026 年 10 月后发布的开源 Agent SFT 数据集与可执行环境开展分层体检，明确开源许可证传染边界、合成框架指纹与未验过程风险，严禁凭社区质量标签直接放行。[Nex-N3 与开源 Agent 数据目录](nex-n3-and-post-oct-2026-agent-sft-datasets-20261217/README.md) · [结构化目录 JSON](nex-n3-and-post-oct-2026-agent-sft-datasets-20261217/catalog.json)
- **三平面物理隔离与 `N01–N37` 规范验收矩阵**：综合 18 篇 2026 前沿 Agent 数据工厂论文，将自进化飞轮解耦为 **Data Plane / Control Plane / Factory Plane**，用 `DATA_READY -> RUNTIME_READY -> TRAINING` 显式状态机与 4 份最小 JSON 契约阻断未验样本混入训练池。[三平面数据飞轮规范](data-flywheel-nex-factory-and-rsi-spec-20261218/README.md) · [`N01–N37` 验收矩阵](data-flywheel-nex-factory-and-rsi-spec-20261218/03_normative_acceptance_matrix_n01_n37.md)
- **半自动双人工阀门闭环、外环五步裁剪与 11 条基座后训练原则批判性吸收**：实证否决无人值守全自动晋级（`NO-GO`），确立「不可变安全底线 vs 可证伪经验启发式」分层；砍掉无消费端的离线 DPO 分支及中段催收尾提示词→剥离→`loss=False` 自抵消链；实测揭露上下文蒸馏的两大 P0 泄漏——**`21.2%` (`11/52` vs 裸控 `0/64`) `<think>` 悬空因果引用已剥离规则**与 **`+246` 字节 `user[0]` 残留泄漏**；同时复现将 `--verify "pytest -q"` 委托给 LLM CLI 包装器时「`5 FAILED` 仍返回 `rc=0`」的假绿灯陷阱，强制改用 Python `subprocess.run(["bash", "-lc", ...])` 直取退出码并保留 `APPROVE_TRAIN / APPROVE_PROMOTE` 双人工阀门。配合 65+ 篇 2026 H2 文献审计（厘清 `ROPD 2605.07396` 在线 Rubric-RL 与离线 SFT 混淆、`Sequential Beats Joint`、`ZGCM-1.5` 行数 `64%` = 监督 token `27.2%` 配比坍缩及 `vllm` MTP/GDN 状态回滚缺陷）与 11 条后训练原则长程视觉适配（`27B` 目标尺度三槽并行 Surgical LoRA、跨波次 `max_exposures==1` + MinHash 语义去重、仅错误源轮 `loss=False` + 硬空转过滤、`0/k` 环境故障 vs 能力天花板自动分流及每包 `50+20` 闭卷原轨盲审）。[外环裁剪总纲](closed-loop-flywheel-pruning-and-11-principles-20261226/README.md) · [2026 H2 文献与推理引擎审计](closed-loop-flywheel-pruning-and-11-principles-20261226/01_2026h2_arch_opd_mtp_and_sequential_sft_evidence.md) · [11 条原则批判性吸收](closed-loop-flywheel-pruning-and-11-principles-20261226/02_critical_absorption_11_posttrain_principles.md)

## 4. Negative Controls & Falsified Hypotheses / 负控实验、证伪假设与反模式避坑

| 被证伪的直觉或反模式 | 失效机制与证据 | 替代硬门 |
| --- | --- | --- |
| “镜像能跑、测试能执行，就可训练” | 任务可过易饱和、判分可不忠实、并发可抖动，四者会互相伪装 | 结构/验证器/ZPD/基建四门物理拆分；学生先筛与并发重放 |
| “`passed=True` 证明轨迹正确” | 验证器只证明实际覆盖的性质；终态对可能来自盲猜、窥测或错误过程 | 答案、观察、推理、来源、停止、捷径分别记账；未知不晋级 |
| “全错就是最值得答案蒸馏的难题” | 零方差之外还混有 `43.5%` 截断、`45.0%` 题/标噪声、`18.3%` 假阴性 | 先零成本恢复与三方自洽，真不会且不可闭卷恢复者留 RLVR |
| “Raw-Label 逆向补 CoT 是高产正样本” | 沙盒通过不等于前向可生成；`80%` 盲检泄密，AST 相似度 `0.79` | 全面禁用；用无代码/无常数的中性规格与全新闭卷会话 |
| “删掉 Hint 字样就没有依赖” | Hint 被利用时可不进入显式 CoT；跨域正则仍漏 `27.6%` 剥卡痕迹 | 题干动态词表、连续规格短语、归因幻觉、神秘常数/跳步与独立盲审并联 |
| “优先锁学生前缀局部续写” | 早崩或错误建模会造成 Prefix Poisoning；跨家族前缀又带来分布偏移 | 先定位 `first_error`，仅晚错且学生自产前段可执行时局部修复，否则重启 |
| “单标签细错因可直接驱动造数” | 共存错因被顺序吞掉；换序漂移可达 `30–50 pp` | 独立并行多标签，L2 症状仅作证据；同一能力跨环境合成 |
| “裸短答案 PPL 高就应降权” | 99,631 条上 PPL 与质量仅 `ρ=-0.1102`，与长度却 `ρ=-0.7071`；短 boxed 好题 `95.2%` 被误伤 | 条件化完整思考、UUID 关联、按 turn/长度分桶，仅审每层 Top `1%` 离群 |
| “标点剥离 13-gram 是通用去污器” | 0/1 矩阵与 import 头造成 `52/52` 假阳性，字符串分支还漏多模态 list | 递归消息块；低熵公式/标准 import 豁免；真实文本泄漏检出保持 `100%` |
| “社区 verifier 标真、模型认可金标即可信” | 玩具夹具、坏工具与答案泄漏并存；错误金标获模型 `31/41=76%` 牵强认同 | 全量程序健康扫 + 至少 8 条人工直读 + 跨家族闭卷验标 + 微扰负控 |
| “四选一 `Pass@4≥1` 代表进入 ZPD” | 随机猜至少中一次的概率 \(1-(3/4)^4=68.36\%\) | 优先剥选项改开放题；保留选项则 `k=16`，至少 `7/16` 且单侧二项 `p<0.10` |
| “多模态 shortest-correct 与 Stop-DPO 可直接照搬代码域” | 短轨更易跳过读图；Pass@k 放大猜中幸存者，长度比不能证明 rejected 错因 | 先过程/视觉证据，再比长度；chosen 正常停且过审，rejected 独立归因 |
| “严格低通过率等于高质量难例” | 多模态 `strict-ZPD` 元博弈/盲猜命中 `51.3%`，高于主包 `44.7%` | `difficulty_band`、实际选中 rep、`trajectory_quality` 三列分开 |
| “全局压短可治理长程空转” | 粗暴长度惩罚损害前期搜索与 CoT 可监控性，文献报告可降 `7–35 pp` | 只砍答后 slack、重复尾循环；同题紧致/超时配对并监控长思考监督占比 |
| “段均值压缩损失等价于全局长轨损失” | 段数偏差约 `7×`、摘要方差膨胀 `10–30×`，实测可致 `-6.4 pp` | 全局可训 token `1/|M|`、跨段信用分配、工具观测不计 SUP |
| “默认空字典或非空答案可兜底验真” | 缺验证器时曾把任意非空错答放行；冲突布尔也曾被当真 | 严格三态 `True/False/UNKNOWN`；缺凭据 UNKNOWN、冲突即 False |
| “文档改完、正例单测全绿即可解冻历史包” | 初版 `15/15` 与 `25/25` 全过后，红队仍发现未闭环绕过和新缺陷 | 独立边界红队、反过拟合复审；最终 `15/15 + 32/32` 也只认证新管线，历史包继续冻结 |
| “高分教师整轨克隆总优于失败轨” | 教师考分不预测学生可学性；黄金路径 SFT 不教回溯，强专家整轨还可能与模型/Harness 拟合争抢 | On-policy 失败分叉、坏轮 mask、多 Harness 混训、过程合格的恢复轨 |
| “公开可下载即可商用入训” | 多套资产为 NC、AGPL、Research-only 或 eval-only/no-distillation；同名基准也有版本/实体混淆 | 每仓许可证与上游传递审查；评测/canary 永久只读去污，NC 代码仅洁净室借鉴模式 |

多模态复盘给出了最完整的迁移反证：2,000 条 SFT 中 `44.7%` 含合成题元博弈词、`54.9%` 含放弃/盲猜词、`54.0%` 含像素式坐标；风险富集的 36 题原图审计仅 `3 KEEP / 17 DOWNGRADE_OR_CLEAN / 16 REJECT`，且正则零命中的 11 题也仅 1 题 KEEP。`Pass@2..7` 波次看图拒收率 `68.8%`，高于首波 `25.0%`；生成器另有 `14/180` 题出现互斥门概率和超过 `100%`。这些数字不能直接外推全包合格率，但足以否定“终答对 + 文本净 = 可训”。[完整迁移复盘](scicode-to-multimodal-transfer-retrospective-20261214/README.md)

数据预处理也有静默失败：旧默认 `2,048` thinking 阈值曾把 `10/10` 长思考样本覆写为空标签且零报错；生产必须显式选择 `error/drop/flag`，默认预算锁 `65,536`，禁止空写，并校验 train/val SHA-256 零重叠。多模态欠思考与代码过度反刍需双向治理：前者中位 `2.1K` vs 文本 `22.3K` token，经视觉证据盘点有效思考 `+45.1%`；后者可从同题 rollout 建 543 对 Stop-DPO，中位 `45,869→13,761` token、`3.33×` 压缩。[五项管线深坑](posttrain-closed-loop-and-3axis-taxonomy-20261210/02_five_data_pipeline_traps_and_ppl_forensics.md)

## 5. Complete Track Report Index / 本专题完整报告索引

### 5.1 Agent bucketing and atomic taxonomy / Agent 分桶与原子分类学

| 报告 | 核心内容 |
| --- | --- |
| [专题总纲](agent-data-bucketing-and-atomic-taxonomy-20261214/README.md) | 六项工程裁决、440 题落位、四轴边界与跨载体防过拟合 |
| [01 · 前沿实验室数据分桶](agent-data-bucketing-and-atomic-taxonomy-20261214/01_frontier_labs_agent_bucketing_2026h2.md) | 环境模态、原子行为、任务工厂、验证器与 Reward Hacking 防线 |
| [02 · 四轴分类学与实测映射](agent-data-bucketing-and-atomic-taxonomy-20261214/02_orthogonal_4axis_agent_taxonomy_and_empirical_mapping.md) | `E1–E4 × A1–A5`、72 道失败轨迹、多标签与视界/难度控制轴 |

### 5.2 Agent post-training data, evaluation and RSI / Agent 数据、评测与四维 RSI

| 报告 | 核心内容 |
| --- | --- |
| [专题总纲](agent-posttrain-data-and-eval-2026h2-20261212/README.md) | 九条裁决、三锚点 Harness、`N=48+N=60` 试产、许可证及统一交付契约 |
| [01 · Benchmark 与 Harness 核验](agent-posttrain-data-and-eval-2026h2-20261212/01_benchmarks_and_harness_verification.md) | 版本、任务数、验证器、协议、实体消歧与冷启动基建红线 |
| [02 · Coding/Terminal 数据](agent-posttrain-data-and-eval-2026h2-20261212/02_coding_terminal_agent_data_2026h2.md) | 可执行环境工厂、ZPD、失败分叉、长程 MoE/QSA RL 与效率校准 |
| [03 · Tool/Policy/Office/Visual 数据](agent-posttrain-data-and-eval-2026h2-20261212/03_tool_policy_and_work_agent_data_2026h2.md) | 状态沙盒、故障注入、`pass^k`、OOXML、视觉文档与多轮卫生 |
| [04 · Serving/Infra RSI](agent-posttrain-data-and-eval-2026h2-20261212/04_redrsi_serve_and_infra_rsi_2026h2.md) | 新闻稿证据隔离、缓存/热更新、级联无损门禁与系统自进化边界 |
| [05 · Harness/Joint RSI](agent-posttrain-data-and-eval-2026h2-20261212/05_harness_rsi_rrsi_modularrsi_2026h2.md) | RRSI、模块化 Harness、噪声地板、Alternating Freeze 与共进化失配 |

### 5.3 Negative zero-variance recovery / 全错难题回收

| 报告 | 核心内容 |
| --- | --- |
| [专题总纲](all-wrong-problem-recovery-20261209/README.md) | 六项核心裁决、双错池结论、SFT/RLVR 边界与 A/B 最终结果 |
| [01 · 文献核验与机制盲区](all-wrong-problem-recovery-20261209/01_literature_verification_and_gap_analysis.md) | OPSD、特权信息、可达性、回溯、Hint 不忠实与黑盒迁移鸿沟 |
| [02 · 双错池实证尸检](all-wrong-problem-recovery-20261209/02_local_all_wrong_pool_forensics.md) | 249+884 池的误杀、毒题、截断、标签陷阱与原始案例 |
| [03 · 回收管线与硬门](all-wrong-problem-recovery-20261209/03_recovery_pipeline_gates_and_pilot_spec.md) | Stage 0–4、三方自洽、双模式恢复、七道门控与 30 题实验规格 |
| [04 · A/B、扩推与四层零痕迹](all-wrong-problem-recovery-20261209/04_empirical_arm_a_vs_b_and_4layer_hygiene_results.md) | `46.7%` vs `10.0%`、`80%` 伪推导、`19/44` 净回收及跨域残留审计 |

### 5.4 Closed loop and three-axis taxonomy / 自动化闭环与三轴体系

| 报告 | 核心内容 |
| --- | --- |
| [专题总纲](posttrain-closed-loop-and-3axis-taxonomy-20261210/README.md) | 七条实证裁决、`0.00pp` 漂移、`+52.5pt` 空间与万级扩量配方 |
| [01 · 三轴能力分桶](posttrain-closed-loop-and-3axis-taxonomy-20261210/01_2026h2_3axis_capability_taxonomy_and_drift_elimination.md) | `C1..C6 × Subject/Modality × M1..M4` 与 960 条轨迹实证 |
| [02 · 五大管线深坑](posttrain-closed-loop-and-3axis-taxonomy-20261210/02_five_data_pipeline_traps_and_ppl_forensics.md) | 思考抹空、PPL 长度混淆、去污假阳性、金标自偏见、MCQ 蒙对与 Stop-DPO |
| [03 · 可执行 assert 与四源扩量](posttrain-closed-loop-and-3axis-taxonomy-20261210/03_exec_assert_4source_scaling_and_50pt_acceptance.md) | 沙盒清洗、模块隔离、聚合断言、脆弱题净化、5,479→10,000 扩量 |

### 5.5 SciCode-to-multimodal transfer / 科学代码向多模态迁移

| 报告 | 核心内容 |
| --- | --- |
| [迁移复盘与过程资格账本](scicode-to-multimodal-transfer-retrospective-20261214/README.md) | 2,800 候选/2,000 SFT 取证、六项 P0 纠偏、九维账本、Agent 防线与 Round 2 红队 |

### 5.6 Post-Oct 2026 open-source Agent SFT datasets & Nex-N3 audit / Nex-N3 与 2026 Q4 开源 Agent 数据集审计

| 报告 | 核心内容 |
| --- | --- |
| [Nex-N3 与 2026.10+ 开源 Agent SFT 语料及可执行环境准入审计](nex-n3-and-post-oct-2026-agent-sft-datasets-20261217/README.md) | `Nex-N3-266B-Base-Tiny-SFT`（`352,652` 行 / `23,643` 多轮轨迹）结构拆解、许可证商用红绿灯与 `sft_eligible=UNKNOWN` 预准入门禁 |
| [结构化开源数据集与环境目录（`catalog.json`）](nex-n3-and-post-oct-2026-agent-sft-datasets-20261217/catalog.json) | 机器可读的数据集规模、工具协议、沙盒依赖、许可证分类与风险标签 |

### 5.7 Three-plane data flywheel, Nex factory deep dive & `N01–N37` spec / 三平面数据飞轮与 `N01–N37` 验收规范

| 报告 | 核心内容 |
| --- | --- |
| [三平面数据飞轮与有界 RSI 工程规范总纲](data-flywheel-nex-factory-and-rsi-spec-20261218/README.md) | `Data / Control / Factory Plane` 三平面解耦、`DATA_READY -> RUNTIME_READY -> TRAINING` 状态机与 4 份最小 JSON 契约 |
| [01 · Nex 数据工厂架构深拆](data-flywheel-nex-factory-and-rsi-spec-20261218/01_nex_data_factory_deep_dive.md) | 合成拓扑、多工具沙盒编排、质量过滤漏斗与可迁移模块边界 |
| [02 · 2026 前沿 18 篇 Agent 数据工厂全景对比](data-flywheel-nex-factory-and-rsi-spec-20261218/02_frontier_2026_data_factories_survey.md) | 18 篇 2026 代表性 Agent 数据工厂论文的环境构建、验证器设计与合成经济性横评 |
| [03 · `N01–N37` 规范化准入与放行验收矩阵](data-flywheel-nex-factory-and-rsi-spec-20261218/03_normative_acceptance_matrix_n01_n37.md) | 覆盖去污、结构、验证器负控、并发、血缘与训练张量对齐的 37 项硬验收条款 |

### 5.8 Outer-loop flywheel pruning, 2026 H2 literature audit & 11 principles / 半自动飞轮外环裁剪、2026 H2 证据与 11 条原则吸收

| 报告 | 核心内容 |
| --- | --- |
| [半自动数据飞轮闭环审计与第一性原理外环五步裁剪](closed-loop-flywheel-pruning-and-11-principles-20261226/README.md) | 6 项无人值守 `NO-GO` 证据、安全底线 vs 经验启发式拆解、上下文蒸馏 `21.2%` 悬空 CoT 引用与 `+246B` `user[0]` 泄漏、均匀 CE 基线优先及 `bash -lc` vs LLM-CLI `rc=0` 假阳性门禁 |
| [01 · 2026 H2 65+ 论文与推理引擎审计（Hybrid-GDN / OPD / Rubric-RL / MTP）](closed-loop-flywheel-pruning-and-11-principles-20261226/01_2026h2_arch_opd_mtp_and_sequential_sft_evidence.md) | Hybrid-GDN/双视觉冻结、`ROPD 2605.07396` 在线 Rubric-RL 辨析、`Sequential Beats Joint` / `LMOPD` / `Nemotron 3.5` / `MiniMax-M4`、`ZGCM-1.5` 行数 vs SUP 坍缩及 `vllm` MTP/GDN 状态回滚修复 |
| [02 · 11 条基座后训练原则的长程视觉/代码 Agent 批判性吸收](closed-loop-flywheel-pruning-and-11-principles-20261226/02_critical_absorption_11_posttrain_principles.md) | `27B` 三槽并行 Surgical LoRA 替代小模型代理、跨波次 `max_exposures==1` + MinHash 去重、仅错误源轮 `loss=False` + 硬空转剔除、`0/k` 故障/天花板分流及 `50+20` 闭卷盲审 |
| [跨专题联动 · 五域 `domain_split_v5` 沙盒合成、单裁判 `86.4%` 虚高去水与双引擎 Gate-L3 `Budget-GSB`](../04-3d-cad-and-visual-agents/domain-split-3d-synthesis-and-snapshot-ladder-20261226/README.md) | 容器 `T1–T8` 事实契约（`Flash -48%` 耗时、`Kimi 0%→37.5%` 洁净完赛 `7G:0S:1B`）、跨家族像素门消除 `86.4%` 单臂 VLM 虚高、`0`-byte 哨兵剥离及紧预算 `Bo4` Gate-L3 技术正确性门禁 |

> **Release invariant / 总放行不变量**：先证明评测与训练隔离，再证明验证器会拒绝错误；先证明观察与推导可见且成立，再讨论答案、长度和偏好；先冻结其他变量并越过噪声地板，再宣称数据或 Harness 改动带来增益。任何一步为 `UNKNOWN`，都只能进入待审/隔离队列，不能静默转成训练正样本。
