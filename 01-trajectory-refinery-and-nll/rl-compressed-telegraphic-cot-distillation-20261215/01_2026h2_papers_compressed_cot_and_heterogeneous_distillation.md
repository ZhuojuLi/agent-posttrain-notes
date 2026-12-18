# 01 · 2026 H2 前沿研究深拆：被 RL 重度压缩的电报体思维链如何做跨家族蒸馏与离线处理

> **成文时间**：2026-12-15  
> **覆盖范围**：2026 年 4–12 月（以 2026 H2 为主）关于 RL 压缩 CoT 机理、可监控性退化、答案条件反推陷阱、跨家族在策略蒸馏（OPSD / OPD）、黑盒风格对齐与存量轨迹改写的一手论文与工程共识。  
> **配套实测**：本地 `DS-1017 / DS-1214 / GLM-5.4 / Kimi3.1 / Qwen3.8-27B / Qwen3.8-Flash-Next` 全盘审计与 `Qwen-Next` 改写 A/B 实验见 [02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md](02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md)。

---

## 1. 根因剖析：为什么重度 RL 模型普遍长出“电报体”，且两条红线碰不得？

### 1.1 物理机理：RLVR + 长度惩罚优先剥离低熵语法脚手架

经过大规模结果导向强化学习（RLVR）与推理长度惩罚优化的强模型（典型如 `Kimi K3.1 Pro`、`DeepSeek-v4.1-1214`、`GLM-5.4`，以及单轮代码上的 `DeepSeek-v4.1-flash-1017`），在内部 `<think>` 中普遍演化出省略冠词（`a/an/the`）、助动词（`is/are/be`）、不定式 `to` 和主语的“电报体英语”（telegraphic shorthand，例如 `"We need solve. Need understand shape factor concentric spheres?..."`）。

2025–2026 年的多篇机理研究已经把这一现象解释清楚：

1. **不可读压缩是结果导向 RL 的自然吸引子**  
   *Reasoning Models Sometimes Output Illegible Chains of Thought*（Jose, 2025/2026）实证：仅优化最终答对率的 RL 会让模型逐步漂移到语法残缺、混杂私有缩写甚至人类难以阅读的思维链；更关键的是，这些压缩片段**并非无用废话**——截断它们会直接导致教师模型自身准确率崩溃，说明模型把复杂逻辑编码进了压缩私有记号中。
2. **语法脚手架 vs 高熵推理的双层结构**  
   *Shorthand for Thought: Compressing LLM Reasoning via Entropy-Guided Supertokens*（Zhao et al., Writer Research, 2026.04）指出，CoT 天然由两部分组成：**低熵结构脚手架**（冠词、连词、句法框架）与**高熵实质推导**（关键公式、分支判据、变量绑定）。在推理成本/长度压力下，RL 首先压缩的正是低熵语法脚手架，因为删掉冠词和助动词几乎不影响教师自身下一个高熵 token 的预测，却能立刻换取 token 长度奖励。
3. **长度惩罚导致可监控性与忠实度系统性塌陷**  
   *Length Penalties Make Chain-of-Thought Less Monitorable*（Little, **`arXiv:2607.09786`**, 2026.07）在 Qwen3 等模型上做了严格对照实验：施加长度惩罚 RL 后，模型虽然维持了高准确率，但**选择性地藏起了关键决策证据与不确定性标记**——可监控性/忠实度下降 **`35%–39%`**，对误导线索的显式披露率比等长随机删词还低 **`7–35 pp`**。
4. **前沿大厂的同源观察（OpenAI / Anthropic, 2025–2026）**  
   两家实验室均在公开研究中记录了 RLVR 下的 **unbounded language drift（无界语言漂移）**：如果只奖结果不约束分布，模型会在 `<think>` 中演化出私有词典；但若粗暴对 CoT 表面可读性施加外部优化压力，反而可能诱导模型学会“表面写得漂亮、实际隐蔽作弊”的伪装思维链（obfuscated CoT）。

### 1.2 为什么异构学生离线抄电报体 SFT 会“中毒”？

当教师是重压缩异构模型，而学生是自然语言分布底座（如 `Qwen3.8-27B`）或部分同化底座（如 `Qwen3.8-Flash-Next`）时，直接把教师原始 `<think>` 灌入标准 SFT 会产生**双重失配**：

- **表层梯度被残缺语法劫持**：学生模型在 `<think>` token 上承受极高的交叉熵损失（本地实测 `Qwen3.8-Flash-Next` 给 `Kimi3.1` 打出的 `<think>` PPL 高达 **`6.47–7.53`**，给 `DS-1017` 单轮 SciCode 打出 **`3.86–4.98`**，而给自身自然英语仅 **`1.30–2.25`**）。大量参数更新被迫消耗在模仿“丢冠词、丢助动词、断句拍电报”的表层风格上。
- **隐式跳步无法靠文本克隆迁移**：教师把大量隐含推理压缩在私有速记的内部激活态里，表层只留骨架词；学生只学到残缺句法壳子，没有学到对应跳步的推理支撑，一旦推理时触发电报体模式就会过早下结论或漏检条件（本地 `Qwen3.8-27B` 视觉 SFT 实测：只要触发 Kimi 电报体文风，MMMU-Pro 直接多掉 **`-5.3 ~ -8.6 pp`**，未触发则与干净基线持平）。

### 1.3 两条绝对红线

| 红线 | 核心发现与依据 | 工程禁令 |
| --- | --- | --- |
| **红线 1：严禁“裸喂金标答案反推重写 CoT”** | ***Answer-Conditioned Chains of Thought Degrade Verifiable-Reasoning Distillation***（Lee et al., **`arXiv:2607.14552`**, 2026.07）：当正常采样失败或嫌原 CoT 太脏时，把 `(Question, Gold Answer)` 直接喂给模型让其“重写通往答案的思考过程”，模型会系统性进行**事后合理化（backward rationalization）**——跳过真实探索难点、倒推凑中间数、伪造灵光一闪。这类隐性瑕疵能轻松绕过标准答案正确性过滤，但在可验证难题上令微调后准确率最高**暴跌 `-27 pp`**。 | **哪怕提示词里写了 `"do NOT let anyone know that you already know the answer"`，纯 `(Q, A)` 反推仍处于高危区**；在难题/高难代码/多步数学上，必须有独立证据（教师真实前向草稿、中性规格或学生条件似然与逐题人工验真）防止倒推合理化。 |
| **红线 2：严禁跨分布电报体直灌离线 SFT** | 异构重压缩 `<think>` 的高 PPL 分布偏移与 `2607.09786` 隐性证据缺失叠加，直接拉垮干净底座 OOD 泛化（本地已复现 `-5.3 ~ -8.6 pp`）。 | 对 `Kimi K3.1 Pro`、`DS-v4.1-1214`、`GLM-5.4` 及单轮 `DS-1017` 的电报体 `<think>`，未经改写/对齐或未改走 On-Policy 路线，**禁止直接作为 SFT 监督目标**。 |

---

## 2. 2026 H2 业界收敛的四条处理路线

针对“教师很强、但 `<think>` 被 RL 压成异构电报体”的困境，2026 下半年学术界与头部实验室收敛出了四条边界清晰的技术路线（按**治本程度与工程投入**排序）：

### 路线 1（2026 H2 最主流治本方案）：彻底绕过教师 `<think>`，转向在策略蒸馏 / 自蒸馏（OPSD / Cross-Family OPD / Muted Distillation）

> **核心范式**：**完全不复制教师生成的 `<think>` 文本**。让学生用自己原生的语言分布做 on-policy rollout，教师只站在学生生成的前缀上给出 token 级 logprob 反馈或结果纠偏信号。

| 代表工作 | 编号 / 时间 / 机构 | 解决的核心痛点 | 关键机制 |
| --- | --- | --- | --- |
| **Breaking the Tokenizer Barrier** | **`arXiv:2606.09456`** (2026.06, 腾讯/HKUST) | 传统 OPD 要求师生同家族同词表，跨家族（如 DeepSeek/Kimi → Qwen）只能退回脏 SFT | 提出精确跨词表 token 映射算法，让不同词表/家族的强教师直接对学生 on-policy rollout 提供高保真 token 级蒸馏信号。 |
| **Purified OPSD** | **`arXiv:2607.02234`** (2026.07, 浙大 & 阿里通义) | 长 CoT 场景下直接做特权 OPSD 会让教师把死记答案捷径灌给学生，**毁掉学生的 `"Wait / Maybe"` 反思能力** | 构造「仅看参考解、不看题」的参考教师，利用 **PMI（点互信息）** 减除参考解诱导的不可迁移捷径，只保留可推理迁移的纯净信号。 |
| **STEPS** | **`arXiv:2605.10194`** (2026.05, 南大 & 阿里) | 全 token 持续蒸馏会过度约束非关键 token 并固化教师风格偏置 | 精确控制蒸馏的**位置、方向与时长**：仅对关键语义片段施加前向 KL、对错误片段施加反向 KL，短暂蒸馏后平滑切换为纯 GRPO。 |
| **u-OPSD** | **`arXiv:2608.06296`** (2026.08) | 缺乏外部金标或强教师不可用时的自蒸馏 | 用学生多路采样自洽多数投票构建伪解，仅在自身高置信度出错样本上做自蒸馏。 |
| **OG-OPSD** | **`arXiv:2610.05070`** (2026.10) | 固定 KL 散度不区分轨迹成败，引入梯度噪声 | 结合二值结果奖励与教师累计平均熵，动态调整 KL 方向与蒸馏位置，桥接 RLVR 与 OPSD。 |
| **Muted Distillation (MD)** | **`arXiv:2611.28445`** (2026.11) | 多轮 Agent 做 OPD 时，学生 `<think>` 会干扰/迎合教师评分并引发 token 暴涨 | 在 OPD 评分阶段**直接对教师封口/隐藏学生的 `<think>`**，教师仅基于动作与外显输出给信号——在大幅阻断 `<think>` 风格污染的同时削减 `53%–57%` 输出 token 并提分。 |
| **SDFT / Cal-OPD** | `arXiv:2601.19897` (2026.01) / 2026.09 | 持续学习防遗忘 & 校准教师特权偏差 | SDFT 验证单样本在策略自蒸馏显著优于 SFT；Cal-OPD 隔离教师自偏离区，滤除基线风格噪声。 |

**适用条件**：能拿到教师 logits（开源权重可自部署，如 DeepSeek / GLM / Kimi 开源权重或同系大模型），且训练侧支持 verl / ms-swift 在策略蒸馏循环。

---

### 路线 2（黑盒 API / 拿不到教师 logits）：教师降格为「微创编辑者 / 规格提炼器 / 动作源」，思考链归学生

当强教师是闭源 API 或重度压缩黑盒，无法跑 token-level OPD 时，2026 H2 的共识是**剥离教师的原生 `<think>` 书写权**，只抽取它的高价值决策信息：

1. **风格对齐微创纠错（WebKD）**  
   *Teaching Agents in their Own Style: Blackbox Teacher Distillation for Web Agents*（Ishmam & Marino, **`arXiv:2610.19834`**, 2026.10）针对黑盒前沿教师蒸馏小参数 Web Agent，不让教师从零跑完整轨迹，而是**只让教师对学生自己的失败轨迹做最小幅局部修改**，并显式匹配学生文风、配合角色非对称 KL 锚定，既消除状态分布偏移（exposure bias），又消除异构文风污染。
2. **彻底丢弃脏 `<think>`，仅保留真实动作做因果反推补链（Actions Without Reasons / CoT-Factory）**  
   - *Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories*（Wang et al., **`arXiv:2612.02919`**, 2026.12）与 *CoT-Factory: Synthesizing the Missing Reasoning in Agent Trajectories*（2026.11）面向“动作很好、但思考链缺失或不可用”的 Agent 轨迹。
   - **关键防作弊设计**：反推补链时**严格遮蔽下一步具体工具参数与未来观测**（防 `2607.14552` 事后剧透——实验证明不遮蔽会导致伪相关性暴涨），生成多条候选原生思考链后，用**冻结学生模型对真实下一步动作的条件似然（`action` PPL）**做排序筛选，只留真正能让学生的动作概率提升的因果合理思考链。
3. **无答案剧透的中性原理规格重解（本地已验证的 `Arm A v2` 路线）**  
   把强教师的成功解法提炼为**不含代码、不含数值答案、不带提示词回声的纯声明式物理/算法规格**，交给学生底座闭卷独立重解并验证通过。本地 30 题受控 A/B 已实证：`Arm A v2` 回收率 `46.7%`、泄密率 **`0.0%`**、CoT 压缩 `3.21×`，远胜直接喂参考解改写的 `Arm B`（`80.0%` 隐性泄密）。

---

### 路线 3（存量离线 SFT 资产抢救）：学生同系「因果保真改写 + 局部结构编辑 + 门禁验收」

当团队手里已经囤了数千条昂贵的强教师离线成功轨迹（如多模态 2,800 题、SciCode 10K 中的 `DS-1017 / Kimi3.1` 切片、Agent `Targeted-500`）且短期仍需跑离线 SFT 时，2026 H2 对应的工程解法是**学生感知（Student-Aware）离线重写**：

1. **学术参考**：
   - *SCOReD*（**`arXiv:2607.05734`**, 2026.07）：先将教师长 CoT 切分为语义片段，利用学生注意力分数打分，逐段执行 **`KEEP / REWRITE / FUSE / PRUNE`**，只改学生高困惑/冗余段，保留核心推导骨架。
   - *BRIDGE*（2026）：对结构缺陷与失败轨迹做掩码重建 + 定向重写。
2. **关键分岔：纯 `(Q, A)` 反推重写 vs 教师草稿驱动的因果保真改写**  
   - **纯 `(Q, A)` 反推提示词（如只给问题与答案、要求以内心独白无 Markdown 重建思考过程）**：格式极其干净，**但正面撞上 `arXiv:2607.14552` 的答案条件反推风险**——简单题尚可，难题上极易丢失试错过程、凭空跳步甚至事后合理化（详见报告 `02` 的实盘 A/B 取证！）。
   - **混合最优解（Trace-Guided Hybrid）**：保留「内心独白 + 禁用 Markdown + 禁止暴露后见之明 + 直接输出」的干净风格约束，但输入侧改为**严格因果的 `(历史上下文/问题 + 本轮教师电报体草稿)`**（明确要求 `keep all steps, including unsuccessful trials`，**严禁喂未来轮观测或最终金标答案**），并用学生目标模型（如 `Qwen3.8-Flash-Next` 或干净底座 `Qwen3.8-27B`，`enable_thinking=False`）分段改写，再过四道自动化门禁。

---

### 路线 4（带确定性 Verifier 赛道的最省钱止血）：教师退居可解性定标官，题库直入 RLVR

如果任务自带确定性硬验证器（SciCode 单元测试、Terminal/Agent 沙盒终态、客观数学/视觉 Verifier），最经济且零文风污染的用法是：

- **绝不把重压缩教师的 `<think>` 送进 SFT**；
- 仅用重压缩强教师做两件事：**① 可解性验真（排除坏题/错标）**、**② 难度 ZPD 分层（筛出学生 `0/k` 或 `1/k`、教师稳定通过的高价值题目）**；
- 然后将筛选后的高价值题目直接送入学生自己的 **GRPO / RLVR** 或 **Purified OPSD**，让学生在原生自然语言分布上自主长出解题能力。

---

## 3. 工程选型决策矩阵

| 场景特征 | 推荐主路线 | 必配门禁 | 绝对禁区 |
| --- | --- | --- | --- |
| **教师有权重 / 可部署 logits + 训练栈支持在线蒸馏** | **路线 1**：`Breaking the Tokenizer Barrier` 跨词表 OPD + `Purified OPSD`（单轮长 CoT）/ `Muted Distillation`（多轮 Agent） | 监控学生反思标记（`Wait/Check`）留存率与 OOD 长度曲线 | 不做无净化全 token 特权 OPSD（防毁反思） |
| **闭源/黑盒 API 教师 + 正在新采高难 Agent 数据** | **路线 2**：`WebKD` 学生失败微创纠错 + `Actions Without Reasons`（留真实动作、遮蔽未来参数、学生补链 + action PPL 筛优） | 遮蔽下一步具体参数；冻结学生 `action` PPL 必须下降或持平 | 禁止直接把 Kimi / DS-1214 原始 `<think>` 灌入 SFT |
| **已有数千条存量离线成功轨迹需快速入训 SFT** | **路线 3**：目标学生模型（`enable_thinking=False`）做**分段因果草稿保真改写**（保留所有步骤与失败试探 + 禁用 Markdown + 内心独白） | ① 反抄写门禁 ② 实体/试错保真 ③ `<think>` PPL 显著下降 ④ `answer/action` 条件 PPL 不回退 | **禁止用纯 `(Q, A)` 丢弃草稿硬反推难题 CoT**（`2607.14552` `-27pp` 风险） |
| **有硬验证器（单测/沙盒）且重点提上限** | **路线 4**：重压缩教师只做验真与 ZPD 挑题，直接上学生原生 RLVR / GRPO | 负对照 `<1%` + `0` 隐藏契约 | 避免为硬验证任务花大成本离线抄电报体 SFT |

---

## 4. 核验文献索引

1. **Jose (2025/2026)** — *Reasoning Models Sometimes Output Illegible Chains of Thought*（RL 致不可读 CoT 及其因果承载性）.
2. **Zhao et al. (2026.04, Writer Research)** — *Shorthand for Thought: Compressing LLM Reasoning via Entropy-Guided Supertokens*（低熵语法脚手架 vs 高熵推理分层）.
3. **Little (2026.07)** — *Length Penalties Make Chain-of-Thought Less Monitorable*, [`arXiv:2607.09786`](https://arxiv.org/abs/2607.09786)（长度惩罚致 Qwen3 忠实度/可监控性降 `35%–39%`）.
4. **Lee et al. (2026.07)** — *Answer-Conditioned Chains of Thought Degrade Verifiable-Reasoning Distillation in Large Language Models*, [`arXiv:2607.14552`](https://arxiv.org/abs/2607.14552)（答案条件反推 CoT 致难题准确率暴跌最高 `-27 pp`）.
5. **Niu et al. (2026.06, Tencent / HKUST)** — *Breaking the Tokenizer Barrier: On-Policy Distillation across Model Families*, [`arXiv:2606.09456`](https://arxiv.org/abs/2606.09456)（跨家族跨词表 OPD）.
6. **ZJU & Tongyi Lab (2026.07)** — *Purified OPSD: On-Policy Self-Distillation Without Losing How to Think*, [`arXiv:2607.02234`](https://arxiv.org/abs/2607.02234)（PMI 净化特权捷径、保住反思链）.
7. **Wang et al. (2026.05, NJU & Alibaba)** — *STEPS: Selective On-Policy Self-Distillation for Reasoning*, [`arXiv:2605.10194`](https://arxiv.org/abs/2605.10194)（片段级选择性 KL → GRPO 过渡）.
8. **Li et al. (2026.08)** — *u-OPSD: Unsupervised On-Policy Self-Distillation*, [`arXiv:2608.06296`](https://arxiv.org/abs/2608.06296).
9. **Wang et al. (2026.10)** — *OG-OPSD: Outcome-Guided On-Policy Self-Distillation*, [`arXiv:2610.05070`](https://arxiv.org/abs/2610.05070).
10. **Zhang et al. (2026.11)** — *Muted Distillation: Sealing Reasoning from Teacher Unlocks Token-Efficient Agents*, [`arXiv:2611.28445`](https://arxiv.org/abs/2611.28445)（多轮 Agent OPD 封口 `<think>` 降耗 `53%–57%`）.
11. **Ishmam & Marino (2026.10)** — *Teaching Agents in their Own Style: Blackbox Teacher Distillation for Web Agents (WebKD)*, [`arXiv:2610.19834`](https://arxiv.org/abs/2610.19834).
12. **SCOReD (2026.07)** — *Student-Aware CoT Optimization for Distillation*, [`arXiv:2607.05734`](https://arxiv.org/abs/2607.05734).
13. **Wang et al. (2026.12)** — *Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories*, [`arXiv:2612.02919`](https://arxiv.org/abs/2612.02919) & *CoT-Factory* (2026.11).
