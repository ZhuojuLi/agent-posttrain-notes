# Track 01 · Multi-Turn Agent Trajectory Refinery & NLL Selection

**多轮 Agent 轨迹质量度量、7 阶精炼与正确性门控 NLL 调权**

[← Root Index](../README.md) · [LESSONS.md](../LESSONS.md) · [PAPERS.md](../PAPERS.md)

> **Scope / 范围**：本专题解决的不是“如何把成功轨迹洗得更短、更漂亮”，而是如何把真实多轮 Agent episode 转化为**因果忠实、动作正确、长程完整、对当前学生可学且训练时可精确执行**的监督信号。核心方法覆盖 Multi-turn Agent trace quality metrics（NLL、PPL、IFD、Token Entropy、Excess Loss、ZPD、D² coreset）、7-stage pragmatic SFT refinery（50K → 10K/20K 精选蓝图）、Anti-Overcleaning Stop Gate、long-horizon windowing & context compaction、correctness-gated NLL block weighting（Pass-2 Δ_think）、Delayed Conditional Information Loss（DCIL）与 Think-Masked Lookahead Gate（$S_{\mathrm{LA}}^{\neg\mathrm{th}}$ + QuickXplain-IPGR）、chat-template 分档思考预算与双视觉冻结（`freeze_vit + freeze_aligner`）跨范式审计、RL-compressed telegraphic CoT distillation，以及 student-centered multi-turn ReAct episodes。
>
> **Unified invariant / 统一不变量**：**先判断动作对不对，再判断是否值得学，最后才判断模型是否尚未学会。** Correctness precedes usefulness; usefulness precedes learnability. NLL 只回答第三个问题，不能替代真实工具回执、环境验证或过程裁判。
>
> **Evidence boundary / 证据边界**：Route-A v2.2 清洗、Val 隔离与 Arrow 缓存已有生产实测；900 源 Prefill 与 Pass-2 已有模型内生指标实测。Stage-6 NLL 调权的下游净收益、50K → 10K/20K 终选集、V3 CoT 改写的大规模训练收益仍是**待等预算 A/B 验证方案**，不能写成已经涨点。学生中心 correction SFT、分支偏好与完整 episode RL 在对应报告中同样是后续路线，不代表已经启动。

---

## 核心方法论与架构体系 · Core Methodologies & Engineering Synthesis

### 1. 从“文本样本”升级为“可恢复因果 Episode” · From Text Samples to Recoverable Causal Episodes

多轮 Agent 的基本训练单位应写为：

$$
e=\left(q,\{r_k,a_k,o_k,s_k\}_{k=1}^{K},v\right),
\qquad a_k=(c_k,n_k,\alpha_k,f_k),
$$

其中 `r_k` 是思考，`a_k` 包含自然语言内容 `c_k`、工具名 `n_k`、可执行参数 `α_k` 与格式 `f_k`，`o_k` 是真实环境观察，`s_k` 是可恢复状态，`v` 是独立验收结果。第 `k` 轮只能依赖当时实际可见的历史 `h_{≤k}`；任何来自未来动作、隐藏断言、最终答案或后续观察的信息都构成因果泄漏。

`s_k` 不能只等于文件快照。完整状态至少包括：工作区字节、进程与环境、浏览器/场景、相机和虚拟时钟、消息前缀、图片字节、工具 schema、采样参数、剩余预算及 compaction 后的真实请求。每轮用内容寻址 manifest 绑定 `workspace_tree_hash`、`message_prefix_hash`、replay log、图片、验证器和镜像摘要；证据所属状态与交付状态不一致时，证据失效。

主指标因此不是单轮 answer accuracy，而是：

$$
\mathrm{Accepted@1}(e)=\mathbb{1}\{
 e\ \text{是 root、独立、无人工接管运行}
\}\times\mathbb{1}\{\text{正式交付}\}\times
\prod_{g\in G_{\mathrm{required}}}\mathbb{1}\{g(e)=1\}.
$$

它要求一次完整“生成 → 执行 → 观察 → 修改 → 复验 → 交付”episode 通过全部必要验收。`pass^k` 只能诊断稳定性，不能替代预先定义的第一次独立运行。`assisted` 分支永不进入 root Accepted@1；`fail`、`infra_unknown`、`budget_exhausted` 分账记录，基础设施未知项不能暗中转成学生失败或从分母消失。

这一任务定义把后续所有组件串起来：**快照使学生状态可分支，真实回执使动作可判错，字段化 Prefill 使难度可定位，过程验收使高价值恢复可识别，最终等预算 episode 评测才决定训练是否有效。** 相关任务契约见[学生中心总览](3d-agent-student-centered-react-and-35b-20261124/student-centered-overview.md)与[基础设施复核](3d-agent-student-centered-react-and-35b-20261124/opus-infrastructure-review.md)。

### 2. 七阶精炼与四层精选的统一主干 · One Pipeline: Seven Refinery Stages + Four Selection Layers

7-stage refinery 与 50K → 10K/20K coreset 不是两套互相替代的流程：前者先形成**可信全量基线**，后者再从可信池中选择高杠杆子集；Stage-6 则是基线之外的可选加权臂。

| 阶段 | 输入 → 输出 | 核心动作与不可破坏的契约 |
|---|---|---|
| **Stage 0 · Capture & CPU Audit** | 原始 session → 可归一化轨迹 | 在真实 API 请求/响应层采集，而非盲信客户端日志；统一 ChatML、工具声明和角色边界；纯 CPU 行为画像、4 套外榜 13-gram 去污、间接题面还原、Schema Adapter 试跑。遇 compaction、工具哈希变化或前缀断裂必须切段。 |
| **Stage 1 · Deterministic Semantics** | 归一化轨迹 → 确定性候选与硬红线 | 用真实工具回执标准化执行结果，识别失败编辑、缺参报错和“管道 exit 0 但业务失败”；处理确证作弊、极端循环与协议破坏，不能用终态 pass 反推每步正确。 |
| **Stage 2 · Context Adjudication** | 仅召回候选 → `{AE, EF, FP, NEI}` + 风险侧表 | 本地语境裁判只看前序可见信息，区分正常诊断报错、意外工具错误、虚假进度与无新信息循环；高成本 Judge 不全量扫描，风险标记与动作结论分开保存。 |
| **Stage 3 · Action Masks & Tiers** | 判定 → `0.0 / 0.75 / 1.0 / 2.0` 监督档 | ChatML 控制符隔离；错误 assistant 步可保留在上下文但置 `loss=0`；正常复现 bug、首次运行测试等诊断动作不得误 mask；`2.0` 只给成功回执支持的高价值恢复，任何失败回执拥有否决权。 |
| **Stage 4 · Atomic Windowing & Group Split** | 源轨迹 → 64K 段 + 无泄漏 Train/Val | 工具调用与观察作为原子事务，history 只作 `loss=0` 上下文，绝不截断 CoT；按 `effective_task_hash` 建全局连通分量，再分层切 Val，源、组、段三口径都不能交叉。 |
| **Stage 5 · Real Cache Gates** | JSONL → 训练框架真实 Arrow 缓存 | Gate A 查 schema/template/mask，Gate B 查四档及派生权重，Gate C 查条数、长度、JSON 和 Arrow 账本，Gate D 打印并核对平台隐式预处理；不能只验证“导出前 JSONL 看起来正确”。 |
| **Route A → Stage 6** | 干净全量基线先开训；并行可选 NLL 臂 | Route A 不等 NLL 研究完成。Stage-6 仅在已验证干净且有价值的动作上调整权重，独立 sidecar 输出，等 token/步数/算力预算外榜胜出后才转正。 |

在该可信池上，50K → 10K/20K 的四层精选依次为：

1. **Layer 0 · Structure & Behavior**：去退化复读、无恢复死循环、带错收尾、零观察接地和无效切窗残片；保护实质性错误恢复。
2. **Layer 1 · Model-Intrinsic Value**：目标模型单次/双次 Prefill，计算六区域 NLL、Token Entropy、IFD/Observation PMI、Excess Loss、Δ_think；用少量真实 Pass@k 锚定 ZPD，而不是拍脑袋设全池阈值。
3. **Layer 2 · Difficulty × Diversity Coreset**：任务语义、代码 AST/技术栈、工具转移骨架三视角表征，运行 D² Pruning 或带权 Facility Location，并施加难度金字塔、仓库上限和分布漂移约束。
4. **Layer 3 · Narrow-Band Adjudication**：只把高 NLL + 低熵的“自信冲突”及其他边界样本送给多维 Rubric/Pairwise Judge；终选仍按源轨迹原子导出，指标放 sidecar。

因此，**删减不是目的，保留有效监督分布才是目的**。完整方法分别见[七阶精炼手册](agent-sft-refinery-and-nll-block-weighting-20261217/README.md)与[高杠杆精选总纲](agent-trace-quality-metrics-and-selection-20261217/README.md)。

### 3. 轨迹质量度量的统一数学栈 · Unified Mathematics of Trace Quality

#### 3.1 NLL/PPL：只在正确 Mask 与 NLL 空间计算 · NLL/PPL under Correct Masks

对监督 token 集合 `M`：

$$
\ell_t=-\ln p_\theta(y_t\mid x,y_{<t}),\qquad
\mathrm{NLL}_\theta=\frac{1}{|M|}\sum_{t\in M}\ell_t,
\qquad \mathrm{PPL}_\theta=\exp(\mathrm{NLL}_\theta).
$$

NLL 线性可加，PPL 指数放大；均值、差分、残差和分位数一律在 NLL 空间完成。`loss=0` 的历史、system/user/tool、错误 assistant 步和缺失思考导致的不可信轮次不得混入难度统计，但仍可作为条件上下文。

多轮轨迹不能做“一整条 Mean NLL”。每个 assistant 步按模板 AST 对齐为六个不重叠区域：`reasoning`、`content`、`tool_name`、`tool_args`、`tool_free_text`、`format`。其中 `tool_free_text` 是工具 JSON 中的 summary/message 等自由文本，必须与真正可执行的 `tool_args` 分离，否则长总结会把简单命令伪装成高难动作。主难度信号采用 `tool_args + content`，格式符只作诊断。

为消除长度、步数和切窗混淆，仅在 Train 的 `(shard, region)` 内拟合：

$$
\mathrm{NLL}_i=\alpha_{s,r}+\beta_1\log(1+n_{\mathrm{tok},i})
+\beta_2\log(1+n_{\mathrm{step},i})+\beta_3\,\mathrm{is\_split}_i+\varepsilon_i,
\qquad p_i=\mathrm{Percentile}(\varepsilon_i).
$$

首版生产方案要求 `sem_tokens >= 32`，并排除开局首步冷启动尖峰。**跨教师、跨语料直接比较 reasoning NLL 没有共同难度坐标系。** 数学基础见[指标基础分册](agent-trace-quality-metrics-and-selection-20261217/01_metrics_foundations.md)，生产残差方案见[NLL 调权手册](agent-sft-refinery-and-nll-block-weighting-20261217/README.md)。

#### 3.2 Entropy、IFD 与 Excess Loss：分离“不会”“分歧”和“不可学” · Separating Uncertainty, Conflict and Irreducible Noise

Token Entropy 描述整个预测分布，而非教师 token 单点概率：

$$
H(p_t)=-\sum_{v\in\mathcal V}p_t(v)\ln p_t(v),\qquad
\mathrm{Conflict}_t=\max(0,\ell_t-H(p_t)).
$$

- 低 NLL + 低熵：已掌握冗余，只留规范锚点。
- 低 NLL + 高熵：摇摆命中，可加固决策边界。
- 高 NLL + 高熵：潜在 ZPD 分叉点，但仍需过程与可学习性验证。
- 高 NLL + 低熵：自信冲突，可能是顽固错误先验，也可能是脏标签；必须同时加 `H < τ_H` 门控，避免把高熵远尾词误判为自信冲突，再用 Excess Loss 和窄口 Judge 分流。

IFD 用“指令是否帮助预测答案”修正文本固有怪异度。两个常见形式必须全池固定其一，不能混称排序等价：

$$
\mathrm{IFD}_{loss}=\frac{\mathrm{NLL}(A\mid Q)}{\mathrm{NLL}(A)},\qquad
\mathrm{IFD}_{ppl}=\frac{\mathrm{PPL}(A\mid Q)}{\mathrm{PPL}(A)}
=\exp(\mathrm{NLL}(A\mid Q)-\mathrm{NLL}(A)).
$$

两者共享 `IFD=1` 的错配红线，但并不严格单调等价。多轮场景不能把全部工具观察剥掉再算无条件 PPL；应使用 Step-IFD 与观察信息增益：

$$
\Delta_{obs}(k)=\mathrm{NLL}(a_k\mid h_{<k})
-\mathrm{NLL}(a_k\mid h_{<k},o_{k-1}).
$$

`Δ_obs ≤ 0` 提示工具结果未被利用或该轮是无效观察，但仍需结合动作语义审查。

Excess Loss 引入同口径参考模型，估计目标模型相对参考模型的**可约损失**：

$$
\Delta\ell_t=\ell_{\theta_{target},t}-\ell_{\theta_{ref},t}.
$$

目标高、参考低且 `Δℓ ≫ 0`，才是“参考模型认为干净合理、目标尚未学会”的黄金候选；两者都高通常是不可约噪声、随机字面量、格式 OOD 或坏标签。原始 NLL 不是可学习性的充分统计量。

#### 3.3 Pass-2 Δ_think 与 ZPD：连接静态指标和真实策略 · Dual-Pass CoT Utility and On-Policy Calibration

设第 `k` 轮思考为 `r_k`、动作为 `a_k`：

$$
\Delta_{think}(a_k)=
\mathrm{NLL}_{no\text{-}think}(a_k)-
\mathrm{NLL}_{with\text{-}think}(a_k).
$$

- `Δ_think ≫ 0`：思考显著降低正确动作不确定性，含有可迁移信息。
- 两者都低且 `Δ_think ≈ 0`：动作本来就会，思考可能是冗余。
- `Δ_think < 0`：思考反而带偏动作，需隔离审查。

保留思考的 Pass-1 与真实训练条件一致，适合一致性检查和生产加权；清空思考的 Pass-2 消除“思考已经写出命令，模型只需抄写”的条件塌缩，更接近裸策略难度。二者不是互相矛盾的选择，而是回答不同问题。

Prefill 始终基于教师历史，看不到学生自己走偏后的状态分布。因此需在 **500–2,000 条**可执行锚点上，用与部署一致的模型、模板、思考保留和预算跑 `Pass@4/8`：`4/4` 是饱和区，`1–2/4` 附近是 Strict-ZPD，`0/4` 混合能力断层与坏题/坏验证器。再将这些真实能力带反推为各领域 Prefill 分位阈值。Pass@k 只标定难度，不认证轨迹质量。

#### 3.4 D² Coreset：难度必须受多样性约束 · Difficulty Must Be Diversity-Constrained

对清洗后的轨迹构建三视角向量，在稀疏 k-NN 图上以可学习价值分 `x_i` 初始化 D² Pruning。选中 `s*` 后，对近邻执行反向抑制：

$$
x_j\leftarrow x_j-\gamma\exp\!\left(-\frac{d^2(s^*,j)}{\sigma^2}\right)x_{s^*},
\qquad j\in\mathcal N(s^*).
$$

这使同簇高分重复轨迹不再反复占额。工程起点为 **15%–20% 基础锚点 / 55%–65% ZPD / 15%–25% 强验证挑战题**，单仓库占比 `≤1%–2%`，并以

$$
\mathrm{TV}(P_{sel},P_{target})=
\frac12\sum_c|P_{sel}(c)-P_{target}(c)|<0.04\text{–}0.05
$$

审计领域、语言和难度边际分布。它们是待预注册和 A/B 调整的工程先验，不是跨任务普适常数。裸 k-Center 会偏爱最孤立的脏点；若使用 Facility Location，需非负相似度与非负质量项才能保留次模优化保证。

### 4. 正确性门控 NLL 分块调权 · Correctness-Gated NLL Block Weighting

Stage-6 把“对不对 / 值不值 / 还不会”编码成三个独立因子：字段基重 `b_f ∈ {reasoning:0.7, content:1.0, tool_calls:2.0}`、语义处置档 `t_i ∈ {0,0.75,1,2}`、NLL 乘子 `m_i`。未归一化权重为：

$$
\hat w_i=\min(b_{f_i}\,t_i\,m_i,4.0).
$$

硬约束如下：

1. `hard_mask` 或 `t_i=0` ⇒ `m_i=0`，**零权重永久不可逆**。
2. `t_i=0.75`、风险未决或未通过 outcome verification ⇒ `m_i≤1`，失败与风险只降不升。
3. `t_i=2` ⇒ `m_i=1`，已强化恢复步不再叠加 NLL 倍增，避免与 `tool_calls=2.0` 形成失控叠乘。
4. 仅对 `t_i=1`、已验证干净、实质动作且 `sem_tokens>=32` 的块：残差分位 `p≤0.20` 可用 `m=0.4–0.5` 回收已掌握梯度；`p≥0.80` 可用 `m=1.2–1.3` 轻度强化；中间为 `1.0`。

为防止调权偷偷改变全局有效学习率或九语料配比，每个分片 `s` 单独重归一：

$$
\alpha_s=\frac{\sum_{i\in s}w^{base}_i n_i}
{\sum_{i\in s}\hat w_i n_i},\qquad
w_i=\alpha_s\hat w_i,
$$

使调权前后 `Σ w_i n_i` 对齐基线监督预算。NLL 元数据必须放独立 sidecar，不改正式三字段 JSONL；硬 mask、分片预算、最终权重和缓存透传都要可回放。

训练侧同时采用**全局有效监督 token 归一化**，不能对每窗、每微批分别取均值后再等权平均。否则短摘要段、64K 残片与稀疏 assistant token 会获得错误梯度尺度；这与 compaction 拆段后的坍缩是同一机制。Stage-6 是不阻塞 Route-A 的实验臂，只有等预算外部 Agent 评测胜出才可成为默认配方。

### 5. 长程切窗、前缀复用与 Compaction · Long-Horizon Windows, Prefix Reuse and Compaction

长程治理按信息损失从低到高执行：

1. **Prefix Folding / Tree Training**：同题多轨和学生分支共享严格前缀，在真实请求层校验 system、tools 与消息哈希。Tree Packing/Shared Prefix Attention 只有在梯度还原严格等价于独立序列时才可使用，不能把“节省 KV”误当成改变训练目标。
2. **单条 Tool Output 截断**：保留关键头尾、错误和状态字段，大日志优先落盘并按需重读；不得删除后续动作所依赖的证据。
3. **Observation Masking**：近 `M` 轮保留原始观察，旧观察替换为带可重读引用的占位符；保留调用结构和因果链。
4. **Compaction 断点拆样本**：摘要轮共同入训，新窗口头部重注入根规则、任务状态、已改文件、关键测试和剩余预算；优先使用线上真实触发并跑通的原生 compaction，而非事后拼接“理想摘要”。
5. **极长尾处置**：仍不可训练时才按预注册规则丢弃或进入轮数课程，禁止 DataLoader 从右侧静默切掉最终交付，也禁止从左侧删掉 system/tools。

所有窗口都必须保持工具事务原子性、assistant 合法终止和全局 token 归一。学生分支恢复时，应注入同一条已记录动作比较工具结果和定帧截图，而不是要求模型随机续写逐字一致。长程完整方案见[轨迹治理总纲](long-horizon-agent-trajectory-curation-20261215/README.md)与[论文深拆](long-horizon-agent-trajectory-curation-20261215/01_2026h2_papers_trajectory_curation_masking_compaction.md)。

### 6. 学生中心纠偏、分支偏好与多轮 RL · Student-Centered Corrections, Branch Preferences and Multi-Turn RL

纯教师成功轨迹主要覆盖“基本正确 → 少量抛光 → 成功”，学生部署时却处于“自己已经写错、上下文含失败修改和错误观察”的状态。解决分布失配的主链是：

```text
student root rollout
→ locate first critical error under a pre-registered rule
→ restore the exact pre-error snapshot
→ teacher reads only the visible prefix and performs a local correction
→ student resumes from the corrected branch
→ independent final acceptance
```

训练时保留学生错误前缀作为 `loss=0` 上下文，只监督教师纠偏、学生后续真实恢复及复验；偏好数据使用同前缀原动作/纠偏动作分支，而不是把两条不同题目的成败轨迹拼成 DPO 对。每个前缀多次续跑估计方差，同一 case 的分支按聚类做配对比较或 cluster bootstrap。纠偏方不可读取原始后续、隐藏验收或答案代码，`assisted=true` 写入后不可改。

晋级顺序固定为：**当前混合 SFT → 真实修复与动作选择性 mask → 学生状态教师纠偏 SFT → 同前缀分支偏好 → 完整 episode outcome RL → 独立视觉过程信号**。每一级先在新 dev 上证明 Accepted@1 增量，再进入下一级；不能同时改变数据、偏好、RL、视觉奖励和学生基座。失败采集、RL rollout、评测与部署统一模型、思考配置、历史保留、compaction 和预算，不同配置不得混入同一优势组。

35B-A3B 的推理、MoE 全参训练和 smoke 文档属于历史候选路线；后续已定 dense 27B 为主线。激活参数较少可能加速 rollout，并不等价于全参数训练、优化器状态、专家通信和 checkpoint 都按小模型成本运行。详见[执行就绪裁决](3d-agent-student-centered-react-and-35b-20261124/execution-readiness.md)与[视觉范围联合复核](3d-agent-student-centered-react-and-35b-20261124/visual-scope-readiness.md)。

### 7. RL 压缩电报体 CoT 的因果保真蒸馏 · Causal Distillation of RL-Compressed Telegraphic CoT

结果导向 RLVR 与长度惩罚倾向先删除冠词、助词、主语等低熵语法脚手架，保留高熵变量绑定和决策记号。异构学生直接 SFT 时有双重失配：表层梯度被迫模仿残缺句法，隐式跳步却无法通过文本克隆迁移。可监控性下降意味着“教师自己看得懂”不等于“学生能 reconstruct 推理”。

四条路线按可用接口选择：

- **有 logits / 可训练教师**：跨词表 On-Policy Distillation、Purified OPSD；多轮 Agent 可对自由文本思考 muted，而保留动作和状态监督。
- **黑盒教师**：用学生同系模型做微创风格校正，或用无答案中性规格重新求解；每一步只暴露因果前缀。
- **存量离线 SFT**：采用 V3 `Hybrid-Trace`，输入 `Question/Context + 当前轮教师草稿`，禁止最终答案、未来观察、本轮真实工具参数和提交结果；保留算术、变量、失败试探、自我纠错与预算规划，只重写语言表面。
- **确定性 Verifier 赛道**：重压缩教师只用于可解性验真与 ZPD 选题，直接训练学生原生 RLVR，避免跨分布 CoT 克隆。

V3 上训前五道硬门：**零元提示/答案/教师身份泄漏；纯文本与 Markdown 约束；反电报与反原样透传；完整停止、长度和关键标识符保真；双 PPL 因果准入**。最后一条要求 `think_ppl_after ≤ 0.65 × before`（或 `≤2.5`），同时 `answer/action PPL` 增量不超过 `+0.10`。低 think PPL 只是分布贴近，若动作条件 PPL 恶化，说明改写掏空了推理，必须拒绝。详见[电报体蒸馏总纲](rl-compressed-telegraphic-cot-distillation-20261215/README.md)与[V3 实证规格](rl-compressed-telegraphic-cot-distillation-20261215/02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md)。

### 8. 生产交付合同与停手门禁 · Production Contracts and the Anti-Overcleaning Stop Gate

正式样本顶层严格为 `uuid / messages / tools`；动作标签、NLL、风险、来源和哈希放一对一 sidecar。报告必须分开呈现五本账：

1. `effective_task_hash` 独立有效任务组；
2. `source_uuid` 独立源轨迹；
3. `uuid` 64K 训练段；
4. 有监督 assistant 步与工具调用；
5. 去历史、去 mask 后的独有监督 token。

“源数占比”不能替代“监督 token 占比”，多 rollout 源也不能冒充独立任务。Train/Val 必须同时通过源、组、段三口径零交集；真实缓存必须复核最终 mask 和权重，而不是只查预处理输入。

**Anti-Overcleaning Stop Gate** 要求以下四类条件全部满足后冻结数据、立即训练：

- 参数 JSON 解析错、未声明工具、ChatML 边界泄漏均为 `0`；
- 安全红线、`2.0` 池确定性失败编辑、原生/历史 mask 反转均为 `0`；
- Val 三口径交集为 `0`，子域覆盖完整，Gate B/C/D 在真实 Arrow 上 `100%` 匹配；
- 后续任何新清洗规则必须同时提供全量分母与真实原案、展示落入正权重尤其 `2.0` 的实例、影响 `>=0.1%` 监督步或命中硬安全红线，否则进入 backlog，由真实外榜失败归因驱动下一轮。

另以 `20–30` 条分层原轨做逐轮因果盲审，检查 token-level mask、合法终止、有效 token 比例、无伪造完成和无隐藏作弊。该门禁防止“规则命中数量”代替真实伤害，也防止无限清洗延迟唯一有决策价值的端到端训练实验。

---

## 关键实证结论与定量定案 · Key Empirical Findings & Verified Decisions

### 1. 生产包、缓存与算力实测 · Production Package, Cache and Compute Receipts

| 定案 | 定量证据 | 直接工程决定 |
|---|---|---|
| **Route-A v2.2 已形成可训练干净基线** | 初始九语料为 `42,652` 有效任务组、`50,214` 源、`78,383` 段、`1,830,535` 监督 assistant 步、`1,972,250` 监督工具调用；总输入 `3.4861B` tokens，含 `23.15%` 切窗历史重复，去历史与 mask 后独有监督 `1.0837B`。v2.2 删除 `1,224` 源（`2.44%`），留 `48,990` 源、`75,209` Train + `1,183` Val 段。 | 报告五本账，禁止只报“剩余 5 万条”。[精炼手册](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) |
| **真实缓存而非源 JSONL 才是最终验收对象** | `11/11` Arrow（9 Train + 2 Val）全部通过：`>65,536` 为 `0`、JSON 错 `0`，导出前后所有实际权重逐条 `100%` 一致。 | Gate B/C/D 是发布阻塞项；显式关闭高 PPL 自动降权与长思考清空。[缓存验收](agent-sft-refinery-and-nll-block-weighting-20261217/01_dual_blind_audit_and_tail_verification.md) |
| **小规模精准修补胜过扩大规则** | 确证作弊/极端循环清理含目标仓联网 `964` 源、历史对象泄漏 `255` 源等；`248` 个失败编辑由 `2.0→0.0`。Val 修复后某终端域从 `0→122` 源，重复头部 Top-1 占比 `19.74%→0.82%`，源/组/段重叠均为 `0`。 | 失败回执否决强化；有效任务连通分量切分；不凭字符串规则盲删。[双路审计与回执](agent-sft-refinery-and-nll-block-weighting-20261217/01_dual_blind_audit_and_tail_verification.md) |
| **Stop Gate 有全量尾部复核支撑** | 缺顶层参数的剩余候选约 `90%` 实际执行成功；真正报错仅 `21/1.97M` 调用，约 `0.001%`。三类“疑似尾巴”的真实缺陷合计 `<0.02%`，低于 `0.1%` 新规则准入线。 | 聚合命中数不是缺陷率；看完原案且过 P0 后停止开放排雷。[尾部闭环](agent-sft-refinery-and-nll-block-weighting-20261217/01_dual_blind_audit_and_tail_verification.md) |
| **目标模型 Prefill 成本可测、可续跑** | `900` 源 / `1,625` 窗 / `74.36M` tokens，稳态 `34,548 tok/s`、`0` 报错；Pass-2 为 `180` 源 / `301` 窗 / `9.54M` tokens，`36,991 tok/s`。对早期 Train 快照 `77,288` 窗 / `3.437B` tokens 的估算为三组 TP=8 副本约 `4.0–8.0h` 单 Pass，正式前仍需小批量标定。 | 单次前向可全量提取指标，Judge 与 On-Policy 只投锚点/灰区。[Prefill Pilot](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) · [算力审计](agent-trace-quality-metrics-and-selection-20261217/03_empirical_nll_ppl_forensics_and_compute.md) |

注意：精选蓝图使用早期 Train 快照 `49,572` 源 / `77,288` 窗；v2.2 是后续清洗与重切分后的 `48,990` 源 / `75,209 + 1,183` 段。二者是不同冻结分母，不能拼接计算留存率。

### 2. NLL/PPL 法医结论 · What the Model-Intrinsic Metrics Actually Measured

| 实证问题 | 结果 | 定案 |
|---|---|---|
| **高 NLL 能否抓错或直接加权？** | 在 `372` 个同时含正常监督步与 `scale=0` 错误步的配对源中，错误步平均 NLL `0.5938`，反而低于正常步 `0.6984`；只有 `36.3%` 的源错误步 NLL 更高。带作弊风险的正权重窗口 NLL 中位数 `0.7690`，高于随机基线 `0.7065`。 | NLL 不是 correctness signal；先过回执和语义门，风险步只降不升。[Pilot 反例](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) |
| **原始 PPL 是否代表答案难度？** | `99,631` 条科学问答中，`Spearman(answer_tokens, ppl)=-0.7071`；`≤16` token 短答有 `92.63%` 进入 Top 50%，并占 Top 1% 的 `99.90% (996/997)`。 | 必须长度残差化、分桶和字段聚合，禁止全池裸 PPL Top-K。[科学 PPL 复核](agent-trace-quality-metrics-and-selection-20261217/03_empirical_nll_ppl_forensics_and_compute.md) |
| **高 NLL 是否偏向错误轮和短轨？** | `7,728` 条 SWE 轨迹的前 `1,000` 条 / `83,769` 步中，`Spearman(num_steps, token_mean_nll)=-0.4549`；报错动作轮 NLL `0.3093`，高于正常轮 `0.2753`（`+12.4%`），而恢复轮 `0.2623`，低于对照 `0.2796`。 | 裸 Hardest-First 会富集短轨和错误动作，却漏掉部分黄金恢复。[SWE 法医审计](agent-trace-quality-metrics-and-selection-20261217/03_empirical_nll_ppl_forensics_and_compute.md) |
| **整轨均值会被什么稀释？** | `71.36M` assistant tokens 中，`tool_format` 占 `20.83%`、NLL 仅 `0.0300`；`tool_args` 占 `77.08%`、NLL `0.3039`，是格式区 `10.1×`。九语料 `reasoning_content` 占 assistant 字符 `38.0%–86.7%`。 | 必须六区域拆分；清空思考会丢失监督主干，保留思考又需防动作条件塌缩，因此使用双视角。[字段实测](agent-trace-quality-metrics-and-selection-20261217/03_empirical_nll_ppl_forensics_and_compute.md) |
| **跨教师 reasoning NLL 能否排序？** | 全部 Pilot 单步 Top-15 尖峰（`3.05–5.28`）中，`15/15` 都是同一电报体语料的极短开局 `ls` 步；最高 `5.28` 来自约 15 token 的短步。另一片原始长度相关 `Spearman=+0.408`，残差化后降至 `+0.018`。 | 只在 `(shard, region)` 内做残差分位，短语义块不进入主排序。[跨语料 Pilot](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) |
| **CoT 是否对动作预测有真实功能增益？** | Pass-2 清思考后，`99.7%` 窗口的动作 NLL 恶化方向为正；平均动作 NLL 增加 `0.1117`，`tool_args` 增加 `0.1284`。不同语料增益可差 `6×` 以上。 | Δ_think 是功能指标，不应以“思考越短越好”替代；生产 Pass-1 保留思考。[Pass-2 消融](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) |
| **64K 后继窗首步是否必须全删？** | `707` 个非首窗段中，含首步与去首步均值仅差 `0.0117`（`0.6995 vs 0.6878`）。 | 首步从峰值/主排序中排除即可，不能借此把合法窗口全部作废。[切窗消融](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) |

### 3. 受控消融与端到端复盘 · Controlled Ablations and End-to-End Postmortems

- **动作级 mask 优于整轨成败二值过滤。** 文献复核中的 SRFT 对 `5,000` 条已解决 + `5,000` 条未解决轨迹标注：通过轨迹仍有 `4.1%` 有害步，未通过轨迹仍有 `93.0%` 有效步。SWE-bench Verified 上，传统 RFT 为 `30.9%`，无 mask 混入未解决轨迹降至 `28.5%`，保留上下文但 mask 有害步的 SRFT 达 `32.2%`。这支持“错误上下文可留，错误动作梯度不留”，但不是本仓库九语料的本地涨点。[SFT 配方调研](agent-sft-lessons-and-data-recipes-20261125/README.md)

- **难度课程与结构质量有独立收益。** SWE-Lego 报告轮数与通过率相关 `r=-0.95`，步级错误 mask + 累积式难度课程合计 `+3.8pp`；OpenThoughts3 的 `1,000+` 组消融支持少而精来源、按任务特性选难度，而非按最短耗时。Kimi-Dev 用 `5,016` 条多轮轨迹配合单轮技能先验达到 `48.6% Pass@1`。这些是已核验文献结果，落地时仍需本任务 A/B。[配方与消融汇总](agent-sft-lessons-and-data-recipes-20261125/README.md)

- **终态验证不能替代轨迹图和过程验收。** TraceGate 在 `192` 条干净轨迹上注入 `1,242` 个确定性过程故障：Outcome-only 召回 `50.6%`，扁平消息规则 `75.0%`，类型化轨迹图 `93.7%`、F1 `0.968`。因此独立终验是必要条件，不是过程正确性的充分条件。[长程治理总纲](long-horizon-agent-trajectory-curation-20261215/README.md)

- **压缩与剪枝必须保持因果和 Loss 口径。** 文献复核记录轮次依赖 DAG 剪枝约省 `40%` 轮、`48%` token 并 `+1.7pp`；相对地，CompactionRL 中拆段后按段均摊 Loss 导致 `-6.4pp`。 Observation Masking 的相关研究报告观测约占 `84%` tokens，简单 mask 可减半成本并打平或略超摘要。结论不是“压缩越好”，而是只删无因果贡献内容，并全局按有效 token 归一。[长程论文深拆](long-horizon-agent-trajectory-curation-20261215/01_2026h2_papers_trajectory_curation_masking_compaction.md) · [工程汇总](long-horizon-agent-trajectory-curation-20261215/README.md)

- **首版学生中心复盘否定了“训练完成即质量/效率提升”。** `10,697` 条 Peer-Baseline + `249` 条完整 ReAct 后，dev 从 `0/12→2/12`（`+16.7pp`，题族 bootstrap 95% CI `[0,+33.3]`），test 从 `1/48→3/48`（`+4.2pp`，95% CI `[0,+10.4]`）。test generation 无净增（`1/24→1/24`），repair 与 local edit 各仅 `0/12→1/12`；观察 tokens 从 `27,466,997→56,801,489`，约 `2.07×`。当时真实修复、学生状态纠偏均为 `0`，所以下一步是先补快照、请求、动作 mask 和新 dev/test，不是直接放大 RL。[首版缺口复核](3d-agent-student-centered-react-and-35b-20261124/gap-analysis.md) · [联合执行裁决](3d-agent-student-centered-react-and-35b-20261124/execution-readiness.md)

- **教师身份不能推出全任务电报体。** 实测 DS-1017 单轮 SciCode 呈重度压缩，但 AutomationBench `N=2,624` 英文轮电报率仅 `0.5%`，另一 banking Agent 集 `N=198` 为 `0.0%`。相同 Frozen-48 上，不同教师电报率从学生基座 `10.5%` 到强压缩教师 `88.3%` 不等。处理必须按 `(teacher, task modality)` 分桶，禁止按模型名全量改写或全量直灌。[跨模型实测](rl-compressed-telegraphic-cot-distillation-20261215/02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md)

- **N=8 配对改写小试定案为 Hybrid-Trace，而非最低 PPL 臂。** `QA-Rebuild` 虽把 SciCode think PPL 降至 `1.55`、Agent 降至 `2.77`，但 SciCode 有 `2/4` 显式答案泄漏、`3/4` Markdown 泄漏；Agent 长度缩至 `0.54×`，真实 action PPL 从 `2.413` 恶化到 `3.701`。`Hybrid-Trace` 将全集 think PPL 从 `8.38→2.92`，Agent action PPL 为 `2.611`，保留算术和试错。该结果足以否决纯 `(Q,A)` 生产路线，但不足以宣称真训涨点；下一阶段仍是 `N=500–1,000` 受控微调。[A/B 全量开箱](rl-compressed-telegraphic-cot-distillation-20261215/02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md)

- **跨轮延迟条件信息损失（DCIL）需要 Think-Masked Lookahead 与 QuickXplain-IPGR 联合门控。** 同轮动作 NLL 无法检出“规划参数在后续轮次才被消费”的跨轮删除伤害；引入 $S_{\mathrm{LA}}^{\neg\mathrm{th}}$（遮蔽未来 `<think>` 复述短路）后，在严格等长 `M2 v2`（`n=108`）与剂量效应（Spearman `0.800 / 0.820`）上验证可分性，配合 `cal30_extra`（`θ=3.7726`）双 `test120` 样本外保形校准（`M5 3.33–5.00% ≤ 5%`、`M4 7.76–8.62% ≤ 10%`）及 QuickXplain-IPGR（反单调冗余下 `25/25` vs LOO `16/25`，`p=0.00391`）；在 AppWorld `40×6×3=720` SQLite SFT 评测中保持 `Pass@1` 等价（`60.83% vs 60.83%`）并在可解子集减少 `-26.19%` 重复回读（`p=0.0146`），该方法严格定位于离线 SFT 轨迹审计与压缩准入。[DCIL 与 Lookahead 总览](lookahead-nll-gate-and-dcil-20261222/README.md) · [核心数学与实验论证](lookahead-nll-gate-and-dcil-20261222/01_dcil_think_masked_lookahead_and_ipgr.md)

- **CoT 控长与多模态/长程跨范式 SFT 的正负证据边界。** 零重训聊天模板默认档位校准（`xhigh` → 无提示默认 `medium`）在通用评测上实现输出 token `-25.8%`、延迟 `-19%`、净胜率 `+6.0%`；训练侧采用分档在策略采样（视觉代码 `low` + 通用任务随机 `4500/5000/8192` `medium` 预算 + `40%` 监督 token 保留 `xhigh` 深思考回放），优于 3 类被证伪压缩路径（外部短脚本正文坍缩 `-58%`、23-token 假 `<think>` 配 `tw=0` 跌 `-14.17pp`、低通过率预算 RLVR 早期发散），并规避自定义 `w_R` 被覆盖导致的 `</think>` 梯度膨胀 `11–60×`。跨范式红队对比（`≤32K` 多模态 LoRA+Aligner vs `128K` 长程全参 SFT）进一步确认：无自然图像 VL 护栏回放与独立 `aligner_lr`/零权重衰减时，必须默认双冻结（`freeze_vit=True, freeze_aligner=True`），且严格拆解 `PASS_CLEAN` 去污 ≠ 标签正确（无争议真值率 `66.7%`）及 `normal_stop=False` vs `sft_eligible=True` 门禁。[模板控长与双冻结跨范式审计](cot-length-template-and-dual-freeze-sft-20261225/README.md)

### 4. 硬验收线与使用状态 · Acceptance Thresholds and Their Status

| 门禁 | 硬线 | 状态与适用范围 |
|---|---|---|
| **Refinery Stop Gate** | JSON/工具/ChatML 结构错误 `0`；安全与 mask 方向硬伤 `0`；Val 三口径交集 `0`；真实缓存 `100%`；新规则影响 `>=0.1%` 或硬安全红线 | 已在 v2.2 生产包闭环，属于当前工程定案。[门禁原文](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) |
| **Snapshot Restore** | 至少 `20` 个前缀，覆盖三类任务及拖动中/server 运行中；R1/R2 与原记录关键哈希和定帧状态一致，通过线 `100%`，再重复 `10` 次统计漂移；`infra_unknown >5%` 阻断分析 | 学生分支实验的预注册验收建议，不代表旧日志已经通过。[基础设施审稿](3d-agent-student-centered-react-and-35b-20261124/opus-infrastructure-review.md) |
| **多轨汇总** | 每轨冻结题集 `≥60`、验证器与人工一致率 `≥90%`、连续两个 checkpoint 可复现、请求与快照完整率 `100%`；无题集记 `N/A` | 审稿提出的汇总门槛，非普适定律；主表始终分轨报 Accepted@1，不能用等权平均掩盖单轨退化。[视觉验收审稿](3d-agent-student-centered-react-and-35b-20261124/opus-visual-scope-review.md) |
| **V3 CoT Rewrite** | `article_pct≥3%`、文本相似度 `≤0.80`、`finish_reason=stop`、字符比 `0.85–1.85`、关键数字/标识符召回 `≥0.90`；think PPL 降至 `≤65%` 或 `≤2.5`，action/answer PPL 增量 `≤+0.10` | 小试后定版的生产准入规格；大规模真训收益待验证。[V3 门禁](rl-compressed-telegraphic-cot-distillation-20261215/02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md) |
| **Coreset Composition** | 锚点 `15–20%` / ZPD `55–65%` / 挑战 `15–25%`；单仓 `≤1–2%`；`TV<0.04–0.05`；Judge 仅约 `1.5K–3K` 灰区 | 50K → 10K/20K 的推荐起点，需用锚点标定和等预算训练调整，不能冒充已验证最优配比。[精选蓝图](agent-trace-quality-metrics-and-selection-20261217/README.md) |

---

## 负控实验、证伪假设与反模式避坑 · Negative Controls, Falsified Hypotheses and Guardrails

| 被证伪或受限的直觉 | 失败机理与负控证据 | 替代硬护栏 |
|---|---|---|
| **“NLL 越高，样本越错”** | 错误步平均 NLL 反而低于正常步；NLL 只衡量学生与教师 token 的分歧，不知道环境语义。 | 正确性由工具回执、执行验证和语境裁判决定；NLL 仅在 correctness pass 后使用。[实证](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) |
| **“专选最高 NLL/PPL 就是专选高价值难题”** | 短答垄断 PPL Top 1%，报错动作轮 NLL 虚高，恢复轮反而更低；随机哈希、UUID 和协议 OOD 也会制造高损失。 | 长度/步数残差化、字段级尾部聚合、Excess Loss、随机字面量屏蔽和 ZPD 标定。[实证](agent-trace-quality-metrics-and-selection-20261217/03_empirical_nll_ppl_forensics_and_compute.md) |
| **“整轨 Mean NLL 足够比较多轮轨迹”** | 大量低损格式符、代码抄写和历史内容会稀释少数关键决策；`tool_args` NLL 是格式区 `10.1×`。 | 六区域拆分 + Step p90/max + Top-10%/20% Token NLL + 高熵分叉统计。[数学基础](agent-trace-quality-metrics-and-selection-20261217/01_metrics_foundations.md) |
| **“跨教师 reasoning NLL 可直接排名”** | 电报体口音和极短开局可让普通 `ls` 达到 `5.28`，Top-15 全被同一语料占据；这是 style/token-length confounding。 | `(teacher/shard, region)` 内分位或残差；跨源优先比较清思考动作层和 Excess Loss。[负控](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) |
| **“Top-k 熵特征天然稳定，k=1 也能做 HES”** | `k=1` 时二元熵在九语料中卡于 `0.690–0.693≈ln2`，数学饱和，不再提供有效排序。 | 弃用该实现做排序；使用足够分布信息的全词表熵，并对 HES 做分片饱和/方差检查。[盲审结论](agent-sft-refinery-and-nll-block-weighting-20261217/01_dual_blind_audit_and_tail_verification.md) |
| **“终态测试通过，过程就一定干净”** | Outcome-only 对过程故障召回仅 `50.6%`；通过轨迹仍有 `4.1%` 有害步，还可能有作弊、无效探索和虚假完成报告。 | 类型化轨迹图、L3/L4 反作弊、动作级 mask、终验与过程盲审并行。[TraceGate 汇总](long-horizon-agent-trajectory-curation-20261215/README.md) |
| **“失败轨迹全丢、成功轨迹全留最保险”** | 未解决轨迹仍有 `93.0%` 有效步；无 mask 混入使 `30.9%→28.5%`，而 SRFT 升至 `32.2%`。 | 保留完整因果上下文，只屏蔽确证有害 assistant 步；成功轨迹同样逐步审查。[SRFT 消融](agent-sft-lessons-and-data-recipes-20261125/README.md) |
| **“凡工具报错，前后动作都应 mask”** | 首次运行测试/渲染复现 bug 是核心诊断技能；正常恢复轮的 NLL 还可能更低，误 mask 会精准删除黄金恢复。 | 区分诊断性报错、偶发意外错误与未恢复死循环；保留“诊断 → 读错 → 修复 → 复验”。[错误 mask 规则](long-horizon-agent-trajectory-curation-20261215/README.md) |
| **“清洗规则越多越好，命中就应删除”** | 缺参数候选约 `90%` 实际成功；多数“All tests pass”候选是带例外范围的如实汇报。字符串规则缺乏语境会高率误杀。 | 全量分母 + 原案 + 正权重实例 + `>=0.1%` 或安全红线；达到 Stop Gate 立即开训。[尾部复核](agent-sft-refinery-and-nll-block-weighting-20261217/01_dual_blind_audit_and_tail_verification.md) |
| **“自定义 loss_scale 会被训练平台原样尊重”** | 隐式预处理可把高 PPL 再降至 `0.3×`，并把 `>2048` token 思考替换为空块，直接抵消或破坏上游策略。 | Gate D 打印生效配置，关闭冲突开关；以真实 Arrow 中最终 token、mask 和权重验收。[Gate D](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) |
| **“改写后 think PPL 越低，CoT 就越好”** | QA-Rebuild PPL 最低，却泄漏答案、删光时钟算术和预算规划，使 Agent action PPL `2.413→3.701`。 | 同时约束因果内容召回、无未来泄漏和 answer/action PPL；采用教师草稿驱动 Hybrid-Trace。[配对负控](rl-compressed-telegraphic-cot-distillation-20261215/02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md) |
| **“提示模型不要暴露已知答案，就能安全用 (Q,A) 反推 CoT”** | 小试仍有 `2/4` 显式泄漏；相关可验证推理研究报告答案条件事后合理化最高造成 `-27pp`。 | 禁止裸 `(Q,A)` 重建；使用真实前向草稿、遮蔽未来参数、条件 PPL 筛优和逐题验真。[文献红线](rl-compressed-telegraphic-cot-distillation-20261215/01_2026h2_papers_compressed_cot_and_heterogeneous_distillation.md) |
| **“异构强教师的电报体可直接高权重蒸馏”** | 高 PPL 表层风格劫持梯度，隐式跳步无法迁移；本地视觉 SFT 触发电报文风时报告 MMMU-Pro 额外下降 `5.3–8.6pp`。 | 按任务模态检测；因果改写、同源/on-policy distillation，或只对动作/ verifier 信号训练。[机理与实测](rl-compressed-telegraphic-cot-distillation-20261215/README.md) |
| **“压缩后每段独立取 Loss 均值仍等价”** | 短摘要段与长原始段被等权，稀疏监督 token 改变梯度尺度；CompactionRL 负控为 `-6.4pp`。 | 跨段、跨微批、跨 DP 全局有效 token 归一；摘要轮共同入训，根规则重注入。[长程门禁](long-horizon-agent-trajectory-curation-20261215/README.md) |
| **“把 ReAct 压成题目→最终代码，再做单轮代码 RL 即可”** | 训练分布删除观察、错误、修改和复验，无法学习学生自身错误状态下的恢复；首版 generation 无净增，token 约翻倍。 | 完整 episode、学生状态局部纠偏、动作选择性 mask、同前缀分支与最终多轮 outcome RL。[学生中心复核](3d-agent-student-centered-react-and-35b-20261124/agent-episode-student-centered-research.md) |
| **“最短耗时/最少轮数是最佳轨迹筛选器”** | 它系统删除排错、检查和恢复，优化的是表面成本而不是 Accepted@1；早期按 wall-time 选优与浅层能力复盘一致。 | 第一阶段成本只记录；按结构质量、可学习难度和轮数课程分层，停止决策单独监督。[经验调研](agent-sft-lessons-and-data-recipes-20261125/README.md) |
| **“教师榜单分高，蒸馏效果必然好”** | 教师与学生先验、语言风格和动作分布的可模仿性不同；OpenThoughts3 与长程调研均记录中分教师可胜过更高分教师。 | 用同学生短 SFT、Δ_think、Excess Loss 和下游等预算 A/B 选教师，不用教师自身跑分代替。[配方证据](agent-sft-lessons-and-data-recipes-20261125/README.md) |
| **“早期加入 token/轮数/时间惩罚会自然提效”** | 质量尚未稳定时会激励少检查、早交付和上下文焦虑，恰好删除多轮 Agent 的核心价值。 | 第一阶段 Accepted@1 优先，成本仅诊断；先教 `REVISE vs STOP` 和首绿即停，再研究受控效率目标。[任务定义](3d-agent-student-centered-react-and-35b-20261124/agent-episode-student-centered-research.md) |
| **“多轨等权平均可以代表整体 Agent 质量”** | 成熟轨提升可掩盖另一轨退化；没有题集的轨记 `0` 更是把缺失证据误作失败。 | 分轨 Accepted@1、样本量、CI 和配对差值；无题集记 `N/A`，显著单轨退化阻断发布。[视觉范围复核](3d-agent-student-centered-react-and-35b-20261124/visual-scope-readiness.md) |

---

## 本专题完整报告索引 · Complete Track Report Index

以下索引覆盖本专题全部 **11 个顶层报告目录、32 份 Markdown 报告**。链接均以本 README 所在目录为基准。

### `3d-agent-student-centered-react-and-35b-20261124/`

| 报告 | 定位与核心内容 |
|---|---|
| [README · 学生中心 Episode 与 35B-A3B 调研总纲](3d-agent-student-centered-react-and-35b-20261124/README.md) | 原始调研、工程复核与历史模型路线的导航；明确 dense 27B 后续主线及 correction/RL 的证据边界。 |
| [完整 Agent Episode 与学生中心纠偏研究](3d-agent-student-centered-react-and-35b-20261124/agent-episode-student-centered-research.md) | 定义完整生成—执行—观察—修改—复验 episode、Accepted@1 和第一阶段质量优先原则。 |
| [四阶段执行方案](3d-agent-student-centered-react-and-35b-20261124/executable-four-stage-plan.md) | 多模态多轮工具 Agent 的任务、训练、评测与分阶段实验起点；参数须由 Accepted@1 再标定。 |
| [联合执行就绪裁决](3d-agent-student-centered-react-and-35b-20261124/execution-readiness.md) | 先补请求/快照/账本、模型 smoke、新 dev/test 与 mutation，再做 correction、偏好和 RL。 |
| [主 Agent 缺口分析](3d-agent-student-centered-react-and-35b-20261124/gap-analysis.md) | 首版 `0/12→2/12`、`1/48→3/48`、token 约翻倍及真实纠偏为零的端到端复盘。 |
| [35B-A3B 模型可得性核查](3d-agent-student-centered-react-and-35b-20261124/model-availability.md) | 历史候选权重、配置与完整性核查；文件清单一致不等于推理加载和训练验收。 |
| [基础设施独立审稿](3d-agent-student-centered-react-and-35b-20261124/opus-infrastructure-review.md) | per-turn manifest、至少 20 前缀 restore、assisted 隔离、分支统计、mutation 与公平配对协议。 |
| [视觉范围与验收独立审稿](3d-agent-student-centered-react-and-35b-20261124/opus-visual-scope-review.md) | 三轨 Accepted@1、N/A 规则、汇总门槛、分轨验证器和最小端到端 smoke。 |
| [35B-A3B 学生与思考档位调研](3d-agent-student-centered-react-and-35b-20261124/student-35b-a3b-reasoning-research.md) | MoE rollout 与全参训练成本边界、教师/学生思考配置建议；属于候选研究而非当前切换决定。 |
| [学生中心训练路线整理](3d-agent-student-centered-react-and-35b-20261124/student-centered-overview.md) | 三轨范围、教师成功轨迹与学生失败状态失配、局部纠偏和 A→F 晋级顺序。 |
| [视觉范围与 MoE Smoke 原始方案](3d-agent-student-centered-react-and-35b-20261124/visual-agent-scope-and-moe-smoke.md) | 三轨任务边界及模板/模型能力纠偏；27B 配置不能直接迁移到 MoE。 |
| [视觉范围与 MoE 联合复核](3d-agent-student-centered-react-and-35b-20261124/visual-scope-readiness.md) | 三轨成熟度、统计口径、模型配置例外、零更新往返与 smoke 准入边界。 |

### `agent-sft-lessons-and-data-recipes-20261125/`

| 报告 | 定位与核心内容 |
|---|---|
| [多轮 Agent / 代码 / 视觉返修 SFT 经验与数据配方](agent-sft-lessons-and-data-recipes-20261125/README.md) | 22 篇代表性研究对照首版问题；覆盖单轮技能先验 + ReAct、SRFT、难度课程、STOP、防模式串扰、验证毒性与数据配比。 |

### `agent-sft-refinery-and-nll-block-weighting-20261217/`

| 报告 | 定位与核心内容 |
|---|---|
| [七阶精炼、防泄题与正确性门控 NLL 调权手册](agent-sft-refinery-and-nll-block-weighting-20261217/README.md) | 50,214 源生产主干、900 源 Prefill/Pass-2、六区域残差 NLL、四档语义权重、Gate A–D 与 Stop Gate。 |
| [双路独立盲审、v2.2 缓存验收与尾部闭环](agent-sft-refinery-and-nll-block-weighting-20261217/01_dual_blind_audit_and_tail_verification.md) | 交叉审计共识、P0 修补、11/11 Arrow 精确透传、残余候选全量原案复核及反过度清洗证据。 |

### `agent-trace-quality-metrics-and-selection-20261217/`

| 报告 | 定位与核心内容 |
|---|---|
| [50K → 10K/20K 高杠杆精选总纲](agent-trace-quality-metrics-and-selection-20261217/README.md) | 四层算力漏斗、双路 Prefill、ZPD 标定、D² coreset、难度金字塔、窄口 Judge 与交付合同。 |
| [01 · 指标数学基础](agent-trace-quality-metrics-and-selection-20261217/01_metrics_foundations.md) | NLL/PPL、IFD 两变体、Token Entropy、观察 PMI、Excess Loss、Δ_CoT、梯度方法成本、D²/Facility Location 与 TV。 |
| [02 · 2025–2026 H2 前沿调研](agent-trace-quality-metrics-and-selection-20261217/02_frontier_2026_survey.md) | 55+ 篇核验文献与实验室实践；覆盖 HES、SFTProbe、TQS、FPRT、验证器和 Judge 评分格式。 |
| [03 · 本地 NLL/PPL 法医审计与算力](agent-trace-quality-metrics-and-selection-20261217/03_empirical_nll_ppl_forensics_and_compute.md) | 99,631 科学问答、7,728 SWE 轨迹、九语料字段/思考占比、长度与报错混淆、真实部署拓扑和 Prefill 成本。 |
| [04 · 独立验证审计](agent-trace-quality-metrics-and-selection-20261217/04_verification_audit.md) | 三轮终审、30 篇一手文献抽检、数学与磁盘统计复现；记录阻断项修正及最终 ALL PASS。 |

### `long-horizon-agent-trajectory-curation-20261215/`

| 报告 | 定位与核心内容 |
|---|---|
| [长程 Agent 原始轨迹治理总纲](long-horizon-agent-trajectory-curation-20261215/README.md) | 前缀折叠、四层清洗、报错重试 mask、观察压缩、全局 token 归一和 `3+1` 上训 sanity checks。 |
| [01 · 2026 H2 轨迹清洗、Mask 与 Compaction 论文深拆](long-horizon-agent-trajectory-curation-20261215/01_2026h2_papers_trajectory_curation_masking_compaction.md) | 真实请求采集、Tree Training、分叉采样、TraceGate、Over-Editing、DAG 剪枝及 compaction 训练等价性。 |
| [02 · 前沿实验室上下文与数据实践](long-horizon-agent-trajectory-curation-20261215/02_frontier_labs_agent_context_and_data_practices.md) | 上下文编辑、工具结果清理、持久化状态、Default-FAIL、根规则重注入、Prompt Cache 与多脚手架治理。 |

### `rl-compressed-telegraphic-cot-distillation-20261215/`

| 报告 | 定位与核心内容 |
|---|---|
| [RL 压缩电报体 CoT 审计与跨家族蒸馏总纲](rl-compressed-telegraphic-cot-distillation-20261215/README.md) | 跨模型/跨任务电报体光谱、两条红线、四条处理路线及 QA-Rebuild vs Hybrid-Trace 裁决。 |
| [01 · 压缩 CoT 与异构蒸馏论文深拆](rl-compressed-telegraphic-cot-distillation-20261215/01_2026h2_papers_compressed_cot_and_heterogeneous_distillation.md) | RLVR/长度惩罚机理、可监控性退化、答案条件反推风险、OPD/OPSD、Muted Distillation 与离线抢救。 |
| [02 · 跨模型实测与改写 A/B](rl-compressed-telegraphic-cot-distillation-20261215/02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md) | 统一电报体量化、零生成双 PPL、N=8 全配对开箱、V3 因果改写提示词和五道生产硬门。 |

### `cot-rewrite-phase-weighting-vs-low-lr-sft-20261219/`

| 报告 | 定位与核心内容 |
|---|---|
| [多轮 Agent SFT 实验复盘：为什么改写和加权没能取代均匀 CE？](cot-rewrite-phase-weighting-vs-low-lr-sft-20261219/README.md) | CoT 自改写与块级投影证伪、6 单元结构解剖、普通 Agent 与小红书 3D 超长思考跨家族压缩反转、Qwen3.8-27B 64K 六臂全参微调（`F-lowLR` vs `Arm C` / `E-lin` / `Q-ppl` / `A-CE`）及生产落地边界。 |

### `gdn-control-gates-bf16-sparsity-and-optimal-stopping-20261220/`

| 报告 | 定位与核心内容 |
|---|---|
| [压缩防遗忘的数学与实证（Part II）：从 91.6% BF16 零位移到 0.095% GDN 控制门的跨臂重置反转](gdn-control-gates-bf16-sparsity-and-optimal-stopping-20261220/README.md) | 4 条压缩防遗忘数学主线与 27B 排除清单、0-GPU 四象限 / `Schulman k3` 与 `26.9B` BF16 权重普查（`F-lowLR` `91.60%` 零位移、否决朴素确定性 BF16 WiSE）、同预算 `LateStop` 单轮/多轮停时实测，以及 `0.095%` GDN 控制门（`R2`）与 `R2+R1` 跨臂重置反转。 |

### `latestop-replay-kl-gdn-2x2-and-3d-pruning-falsification-20261221/`

| 报告 | 定位与核心内容 |
|---|---|
| [终局验证与证伪复盘（Part III）：LateStop 边界、Replay-KL 失败、GDN 2×2 析因与超长 3D 剪枝 NO-GO](latestop-replay-kl-gdn-2x2-and-3d-pruning-falsification-20261221/README.md) | Opus 5.5 × Astra 6.3 `C1–C12` 终局闭环（`1 CONFIRMED / 5 SCOPED / 5 FALSIFIED / 1 PLATFORM-BLOCKED`）、`2,466` 对 `LateStop` 逐题翻转与 `39/40` 严格 Schema 取证、`F-std` 完整 `2×2` 析因（`IFBench I=+7.00 pp`）、`F-lowLR LateStop` 选型反转、3 种子多轮 `qwen3_coder` `length→tool_calls` 静默截断隐患、`Arm Replay-KL` 证伪及 `N=20` 超长 3D 保守原位剪枝 `NO-GO`。 |

### `lookahead-nll-gate-and-dcil-20261222/`

| 报告 | 定位与核心内容 |
|---|---|
| [README · Think-Masked Lookahead Gate 与跨轮延迟条件信息损失（DCIL）执行总览](lookahead-nll-gate-and-dcil-20261222/README.md) | 离线 SFT 轨迹压缩准入边界、DCIL 问题定义、保形风险门控结论与诚实适用范围声明。 |
| [01 · DCIL、Think-Masked Lookahead（$S_{\mathrm{LA}}^{\neg\mathrm{th}}$）与 QuickXplain-IPGR 完整论证](lookahead-nll-gate-and-dcil-20261222/01_dcil_think_masked_lookahead_and_ipgr.md) | DCIL 数学形式化、严格等长 `M2 v2`（`n=108`）与剂量效应（`0.800/0.820`）、QuickXplain-IPGR `25/25` vs LOO `16/25`（`p=0.00391`）、`cal30_extra`（`θ=3.7726`）双 `test120` 保形校准，以及 AppWorld `40×6×3=720` SQLite SFT 评测（`Pass@1 60.83% vs 60.83%`，可解切片 `-26.19%` 回读 `p=0.0146`）。 |

### `cot-length-template-and-dual-freeze-sft-20261225/`

| 报告 | 定位与核心内容 |
|---|---|
| [27B Hybrid-GDN 聊天模板思考档位校准、CoT 压缩反例与双视觉冻结跨范式 SFT 红队审计](cot-length-template-and-dual-freeze-sft-20261225/README.md) | 零重训模板默认档位（`xhigh → medium`：输出 `-25.8%`、净胜率 `+6.0%`）、分档在策略预算采样 + `40%` 监督 token `xhigh` 回放、3 条被证伪压缩路线与 `</think>` `11–60×` 权重膨胀陷阱，以及 `≤32K` 多模态 LoRA+Aligner vs `128K` 长程全参 SFT 的双冻结（`freeze_vit + freeze_aligner`）、`PASS_CLEAN ≠ 标签正确`（`66.7%`）与 `normal_stop` 准入审计。 |
| [跨专题联动 · 超长 `/compact` 3D 语料（原生 `<=8K` 思考 = `0.00%`）次末态 `S0→Edit→S1` 快照阶梯短思考重合成](../04-3d-cad-and-visual-agents/domain-split-3d-synthesis-and-snapshot-ladder-20261226/03_penultimate_snapshot_ladder_short_cot_resynthesis.md) | `3DCodeFactory` 全量 `28,602` 行 / `5,857` 轨普查（`39.2%` `compact_task` 摘要轮、剔除 vs `loss=False` 掩码 `>4K` 漫游前缀）、断网 Docker 回退 `k ∈ {1,2,3,5,8}` 提取 L1 可渲染次末态 `S0`、在策略 `medium` 动作锚定前向 `<think>` 与 `G1–G3` 反幻觉门禁。 |
