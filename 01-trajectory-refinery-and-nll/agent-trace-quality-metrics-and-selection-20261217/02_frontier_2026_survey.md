# 2025–2026 H2 前沿实验室与学术界 Post-Training SFT / Agent 轨迹质量度量与高杠杆子集筛选调研报告

> 公开整理版 · 2026-12-17。环境路径、内部服务地址与私有分片代号已泛化脱敏；详细核验与跨分册导航见 [总纲 README.md](README.md)。


> **调研基准日期**：2026-12-17  
> **核心目标**：系统梳理 2025–2026 H2（重点聚焦 **2026 年 7–12 月最新文献** 及 2025–2026 H1 里程碑技术报告）各大前沿实验室与顶会/arXiv 研究在 **Post-Training SFT / Agent 多轮轨迹质量评估与高价值子集筛选** 上的已验证方法，直接服务于 **将 ~50K Agent 轨迹池精炼至最高增益的 10K–20K（20%–40%）子集以训练 Qwen 系模型**，并通过低成本底层指标漏斗大幅压缩昂贵 Frontier LLM-as-a-Judge 开销。  
> **事实完整性说明**：本报告中所有论文标题、arXiv ID、发布日期（YYYY-MM）、机构/作者、实验数值与 URL 均来自本轮实时联网检索核验；凡各大实验室未公开内部筛选公式、阈值或留存比例之处，均显式标注为**「未公开披露」**，严禁推测补全。

---

## 执行摘要：2026 H2 的五大范式跃迁

综合 2025–2026 H2 的工业技术报告与学术论文，Agent 与推理轨迹 SFT 数据筛选已形成五个明确共识：

1. **从「只看终局通过（Outcome-Only）」转向「过程结构收敛（Process-Level Structural Quality）」**：2026 下半年多篇针对 SWE/Code Agent 的实证研究（PKU & Huawei 的 **TQS** [`arXiv:2610.13152`]、**Han (2026-07)** [`arXiv:2607.17205`]、NVIDIA **Nemotron 3 Ultra** [`arXiv:2606.15007`]、ByteDance Seed **Rubric-Based GRM** [`arXiv:2604.16335`]）一致证明：即便最终单测通过，轨迹内部的无效探索、编辑-测试死循环、错误重试与意图-动作脱节仍会严重污染模仿学习；**线性时间、零 LLM-Judge 成本的结构化过程指标**（如 TQS、error-retry rate、7 项反模式启发式规则）即可稳定筛选出超越随机与全量基准的子集。
2. **从「均值 PPL/NLL」转向「高熵分叉点（Forking-Point Entropy）+ 步级熵曲线诊断 + 早期微扰探针」**：均值困惑度/NLL 在长推理与噪声轨迹上存在明显失真（[`arXiv:2506.01317`], [`arXiv:2509.18577`]）。2026 年最具落地价值的突破集中在**局部信息量**：Alibaba/USTC 的 **High-Entropy Sum (HES)**（[`arXiv:2605.22389`]）仅靠单次前向累加前 **0.5% 最高熵 Token**，选出 **Top 20%** 数据即匹配 100% 全量效果；**Entropy Trajectory Shape**（[`arXiv:2603.18940`]）通过对步骤前缀做多次短补全采样计算经验答案熵，证明步级熵单调收敛形态远比均值熵更能预测推理可靠性；NeurIPS 2026 的 **SFTProbe**（[`arXiv:2611.00554`]）仅评估轨迹前 **5%** Token 的低秩损失盆微扰，将筛选耗时从数周压至数小时，**5K** 样本追平 **89K** 精洗数据、**7.5K** 反超 **+2.5%**。
3. **从「绝对难度」转向「学生可达性（Reachability / ZPD）」与「避免 SFT 熵坍缩（Entropy Collapse）」**：单向追高学生 NLL 容易选入噪声或教师分布过远的不可学样本。NeurIPS 2026 的 **FPRT**（[`arXiv:2611.09042`]）强调仅在学生失败分叉点之后选择**学生可复现（Reachable）**的教师纠偏轨迹；**OSW-FT**（[`arXiv:2609.00734`]）与 **Uncertainty-Guided Progressive Contraction**（[`arXiv:2610.12933`]，仅用 **0.22%** 优化预算实现 **>450×** 训练曝光压缩）将学习者当前状态纳入动态筛选/加权；**CurioSFT**（[`arXiv:2602.02244`]）与 **Plasticity-Ceiling**（[`arXiv:2512.11470`]）则警示过度刚性的 SFT 模仿会导致熵坍缩，削弱后续 RL 天花板。
4. **「严格通过过滤悖论」与多样性不可替代**：NVIDIA 的 **OpenCodeReasoning**（[`arXiv:2504.01943`]）和 **Open-SWE-Traces**（[`arXiv:2606.16038`]，EMNLP 2026 Findings）揭示了关键反直觉现象——盲目执行过滤或彻底剔除未完全解决的调试轨迹会破坏推理路径与排错模式的多样性；**TDScaling**（[`arXiv:2602.03219`]）证明固定预算下通过 **Domain Entropy / Reasoning Mode Entropy / Cumulative Action Complexity** 扩展多样性，其性能天花板高于单纯堆量。
5. **分层漏斗（Tiered Funnel）+ 专用中尺寸 Verifier + 评分格式纪律**：工业界普遍放弃对全量池调用 Frontier LLM-as-a-Judge，而是采用 **L0 零成本确定性结构过滤 → L1 单次 Prefill 模型内生指标（HES/分段NLL/早段探针/多样性）→ L2 专用 30B MoE Verifier 或边界样本 Rubric Judge**。华为/Monash 的 **SWE-Critix**（[`arXiv:2610.13356`]）证明基于 `Qwen3-30B-A3B` 经 SFT+RL 训练的通用轨迹验证器可将判断准确率从 **57% → 66% → 78%**；而 **The Format is the Filter**（[`arXiv:2610.17158`]）警告在必须使用 LLM Judge 时，二元打分会导致 **77%–78%** 的样本在最高分平局而退化为随机抽样，0–100 标量有效分辨率会塌缩至仅 **7–12** 个等用档位，必须改用结构化多维度 Rubric 或成对排序。

---

## 第一部分：2025–2026 H2 头部实验室 Post-Training 与 Agent 轨迹筛选实践

下表与分节严格区分各实验室**已公开披露的技术方案**与**未公开的内部实现细节**。

### 1.1 Qwen（阿里巴巴通义实验室）

- **已公开里程碑与文献**：
  - **Qwen3 Technical Report**（2025-05，[`arXiv:2505.09388`](https://arxiv.org/abs/2505.09388)）
  - **Qwen3-Coder**（480B-A35B-Instruct，2025-07 发布）与 **Qwen3.5**（如 `Qwen3.5-397B-A17B` / `Qwen3.5-Plus`，2026-02 发布，混合 Gated DeltaNet 线性注意力 + MoE）
  - **Qwen3-Coder-Next Technical Report**（2026-02 发布模型 / 2026-03 论文，[`arXiv:2603.00729`](https://arxiv.org/abs/2603.00729)，80B 总参 / 3B 激活 MoE，256K 上下文，SWE-Bench Verified 突破 70%+）
  - **Alibaba Group & USTC 关联数据筛选研究**：*Unified Data Selection for LLM Reasoning*（2026-05，[`arXiv:2605.22389`](https://arxiv.org/abs/2605.22389)）
- **已公开披露的 SFT / Agent 轨迹筛选做法**：
  1. **两阶段查询-响应过滤（Qwen3 Stage 1 Long-CoT Cold Start，[`arXiv:2505.09388`]）**：
     - **Query Filtering**：利用 `Qwen2.5-72B-Instruct` 剔除不可客观验证的查询、包含多个无关子问题的拼接查询，以及最关键的**「难度与必要性门控」——直接移除 `Qwen2.5-72B-Instruct` 在不使用 CoT 时就能答对的简单题**，强制冷启动 SFT 只学习真正需要多步推理的难题。
     - **Response Filtering**：对 `QwQ-32B` 生成的候选长链条，系统性清除逻辑错误、无限循环/重复尾、猜答案（guesswork）与格式异常，仅保留逻辑连贯且通过终答/单测校验的轨迹；在 Stage 3（Thinking Mode Fusion）中则通过目标推理模型的拒绝采样（Rejection Sampling）合成 thinking 数据，并与非 thinking 通用数据独立策展混合。
  2. **大规模可执行环境与闭环模拟器过滤（Qwen3-Coder-Next，[`arXiv:2603.00729`]）**：
     - 将真实 GitHub PR 映射为隔离的可执行 Docker 环境，合成约 **800,000（800K）条可验证编程任务**。
     - 除标准单测/编译执行验证外，引入基于 **Mini-SWE-agent** 的专用用户模拟器构建闭环轨迹验证管道，结合编译器输出、运行时错误与环境状态过滤掉幻觉和无效路径，并刻意保留**从执行错误中成功恢复（error recovery）**的高质量片段。
     - 面向 Web/UI Agent 轨迹，结合 Playwright 驱动 Chromium 渲染、Vite 依赖构建与 VLM 截图布局审查进行多阶段视觉与结构质检。
  3. **阿里体系最新公开的模型内生筛选指标（[`arXiv:2605.22389`]）**：提出 **High-Entropy Sum (HES)**（仅对 Top 0.5% 高熵 Token 求和），证明仅需 **Top 20%** 子集即可匹配全量推理 SFT 效果（详见 2.3 节）。
- **未公开披露部分**：Qwen3.5 / Qwen3-Coder-Next 在从 800K 可验证任务合成轨迹下采样至最终 SFT 混合配方时，内部是否以及如何组合 NLL/PPL、HES、结构分与模型打分的具体数学公式与截断比例**未公开披露**。

---

### 1.2 DeepSeek

- **已公开里程碑与文献**：
  - **DeepSeek-V3 Technical Report**（2024-12，[`arXiv:2412.19437`](https://arxiv.org/abs/2412.19437)）
  - **DeepSeek-R1**（2025-01，[`arXiv:2501.12948`](https://arxiv.org/abs/2501.12948)）
  - **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models**（2025-12，[`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)）
  - **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence**（2026-04 发布 / 2026-06 arXiv，[`arXiv:2606.19348`](https://arxiv.org/abs/2606.19348)）；以及后续更新 **DeepSeek-V4.1-Flash**（2026-09，[`arXiv:2609.19969`](https://arxiv.org/abs/2609.19969)）
  - **核验说明**：截至 2026 年 12 月，**DeepSeek-R2 尚未正式发布，也无官方 arXiv 技术报告**；DeepSeek 2026 年主线转向支持原生 1M 上下文并内置高推理模式（如 V4-Pro-Max）的 **DeepSeek-V4** 系列。
- **已公开披露的 SFT / Agent 轨迹筛选做法**：
  1. **迭代式冷启动与可读性/语言一致性门控（DeepSeek-R1，[`arXiv:2501.12948`]）**：采用 `Cold-Start SFT → 推理 RL (GRPO) → 中间检查点 Rejection Sampling 构建新 SFT → 最终 RL` 的迭代闭环；明确过滤过长冗余（overthinking）、格式异常及**中途混杂语言（language mixing）**的推理链，并对数学/代码提示执行基于基准集的 n-gram 去污。
  2. **大规模 Agentic 任务合成与“工具中思考”（DeepSeek-V3.2，[`arXiv:2512.02556`]）**：构建自动化环境合成管道，生成 **>1,800 个独立交互环境**与 **>85,000 条复杂指令**，将推理（thinking）原生嵌入工具调用前后（thinking with tools）；过滤层采用**测试套件无回归执行验证** + 环境反馈硬拦截（剔除死胡同、语法错、未处理工具异常）+ 规则/Rubric 生成式混合过滤。
  3. **领域专家隔离培养 + On-Policy Distillation（OPD）+ 真实会话采集（DeepSeek-V4，[`arXiv:2606.19348`]）**：
     - 放弃单一混合 RL 池，转为两阶段后训练：先独立训练数学、代码、通用与 **Agent** 领域专家模型，再通过 **On-Policy Distillation (OPD)** 进行 token 级统一蒸馏融合。
     - 高难度 Agent 轨迹大量采自内部/合作开发者真实 coding agent 会话与高星 GitHub 仓库，结合辅助智能体自动搭建验证环境；上线前执行**环境构建成功校验、动作/单测匹配打分与轨迹级去重（trajectory-level deduplication）**。
     - 在协议层面引入带特殊分隔符（如 `|DSML|`）的**原生 XML 工具调用格式**以显著降低长轨迹 JSON 转义错误，并在轨迹日志中保留 per-token logprobs 与路由元数据支持高精度信用分配。
- **未公开披露部分**：DeepSeek-V3.2 / V4 拒绝采样与 SFT 轨迹池内部具体的 PPL/NLL 阈值、困难度分桶比例以及 Rubric Judge 确切提示词与留存率**未公开披露**。

---

### 1.3 Moonshot AI（Kimi）

- **已公开里程碑与文献**：
  - **Kimi k1.5**（2025-01，[`arXiv:2501.12599`](https://arxiv.org/abs/2501.12599)）
  - **Kimi K2: Open Agentic Intelligence**（2025-07，[`arXiv:2507.20534`](https://arxiv.org/abs/2507.20534)，1T 总参 / 32B 激活 MoE）
  - **Kimi-Dev: Agentless Training as Skill Prior for SWE-Agents**（2025-09，[`arXiv:2509.23045`](https://arxiv.org/abs/2509.23045)）
  - **Kimi K2.5: Visual Agentic Intelligence**（2026-02，[`arXiv:2602.02276`](https://arxiv.org/abs/2602.02276)）
- **已公开披露的 SFT / Agent 轨迹筛选做法**：
  1. **仿真 + 真实沙箱双轨合成与 Rubric Judge 漏斗（Kimi K2，[`arXiv:2507.20534`]）**：形式化定义工具规范（计算器、浏览器、数据库、代码沙箱），算法化扩展用户目标与系统提示；混合轻量仿真环境与真实代码沙箱生成长程多轮交互轨迹，再由 **LLM-as-a-Judge 依据严格任务 Rubric 打分** + **可执行单测/编译器硬校验**双管齐下，剔除损坏工具循环、冗余搜索死循环与未达成目标的轨迹。
  2. **技能先验前置（Kimi-Dev，[`arXiv:2509.23045`]）**：先通过结构化、单轮可验证的 Agentless 训练注入文件定位、代码编辑与自反思技能先验，再迁移至多轮 Agent 轨迹训练，降低多轮长程 SFT 的探索噪声。
  3. **Zero-Vision SFT 的反直觉发现（Kimi K2.5，[`arXiv:2602.02276`]）**：K2.5 发现在 SFT 阶段加入人工设计的视觉轨迹反而损害泛化，因而采用纯文本工具代理（用 IPython 代码操作视觉像素任务）的 **Zero-Vision SFT**，将跨模态与多智能体并行编排（Agent Swarm）能力主要交由联合预训练与后续 RL 阶段完成。
- **未公开披露部分**：Kimi K2 / K2.5 的 LLM-as-a-Judge 具体淘汰比例、是否存在基于目标模型 NLL/熵的前置漏斗**未公开披露**。

---

### 1.4 ByteDance Seed

- **已公开里程碑与文献**：
  - **Seed-Thinking-v1.5**（2025-04，[`arXiv:2504.13914`](https://arxiv.org/abs/2504.13914)）
  - **Seed1.5-VL Technical Report**（2025-05，[`arXiv:2505.07062`](https://arxiv.org/abs/2505.07062)）
  - **Seed-Coder: Let the Code Model Curate Data for Itself**（2025-06，[`arXiv:2506.03524`](https://arxiv.org/abs/2506.03524)）
  - **AgentDiet**（PKU & ByteDance，2025-09，[`arXiv:2509.23586`](https://arxiv.org/abs/2509.23586)）
  - **Beyond Verifiable Rewards: Rubric-Based GRM for Reinforced Fine-Tuning SWE Agents**（ETH Zurich & ByteDance Seed，2026-04，[`arXiv:2604.16335`](https://arxiv.org/abs/2604.16335)）
- **已公开披露的 SFT / Agent 轨迹筛选做法**：
  1. **SFT 配方规模与自研 Verifier 拒绝采样（Seed-Thinking-v1.5，[`arXiv:2504.13914`]）**：公开了 **400K SFT 数据构成**（300K 可验证数学/代码 + 100K 不可验证通用/写作），通过模型合成 + 人工标注 + 自定义 **Seed-Verifier 拒绝采样**过滤低质 LongCoT 轨迹。
  2. **模型自治代码数据筛选（Seed-Coder，[`arXiv:2506.03524`]）**：大幅减少人工启发式规则，采用 **Tree-sitter 语法硬过滤 + LLM 质量打分模型**自动剔除低质样本与轨迹对。
  3. **从终局二元奖励升级至 Rubric-Based Generative Reward Model（GRM）（[`arXiv:2604.16335`]）**：明确指出仅靠单测通过/失败（terminal verifiable rewards）对 SWE Agent 中间多步行为毫无约束力，因此构建基于人工设计 Rubric 细则的 **GRM**，专门在多轮 RFT/SFT 轨迹收集阶段对中间调试、工具调用和收敛行为进行打分与过滤，抑制坏模式、强化良性工作流。
  4. **轨迹冗余裁剪（AgentDiet，[`arXiv:2509.23586`]）**：自动检测并剪除多轮编码轨迹中过时、冗余的工具输出和重复文件读取，压缩上下文噪声同时不损任务成功率。
- **未公开披露部分**：ByteDance 内部旗舰商用 Seed 模型在百万级 Agent 轨迹池中下采样 SFT 子集的确切公式、阈值与多模型打分权重**未公开披露**。

---

### 1.5 Zhipu AI（智谱 GLM）

- **已公开里程碑与文献**：
  - **GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models**（2025-08，[`arXiv:2508.06471`](https://arxiv.org/abs/2508.06471)）
  - **GLM-5: from Vibe Coding to Agentic Engineering**（2026-02，[`arXiv:2602.15763`](https://arxiv.org/abs/2602.15763)）
- **已公开披露的 SFT / Agent 轨迹筛选做法**：
  1. **GLM-4.5 四重自动化 Agentic SFT 过滤管道（[`arXiv:2508.06471`]）**：
     - 整合真实工具 API、MCP Server 与 LLM 模拟工具，配合用户模拟器生成多轮轨迹。
     - **Prompt 粗筛与难度缩放**：基于序列/响应长度指标**直接过滤掉底部 50% 低质/过短 Prompt**，并对高难 Prompt 做多轨迹响应采样（response-level scaling）以择优提取最佳推理路径。
     - **格式、协议与终态硬控**：清除重复、截断、结构非法样本；严格校验 JSON/XML 工具调用参数序列化合法性及沙箱终态达成，剔除基础设施故障引发的伪失败轨迹与死循环。
     - **多 Judge 集成与 Reward Model 过滤**：客观任务校验执行真值，主观/开放任务使用 RM，Agent 轨迹引入**多名 LLM Judge Agent 联合判定**任务意图达成后方可入库。
  2. **GLM-5 与异步 RL 框架 `slime`（[`arXiv:2602.15763`]）**：向长程「Agentic Engineering」演进，将轨迹质量过滤从离线 SFT 延伸为 `slime` 异步 rollout 数据缓冲区内的**在线准入控制（admission control）**，动态拦截数百步交互中的 reward-hacking 与损坏轨迹。
- **未公开披露部分**：GLM-4.5 / 4.6 / 5 在多 Judge 投票之外是否使用目标模型 NLL/熵指标做二次排序及确切留存比**未公开披露**。

---

### 1.6 NVIDIA（Nemotron / OpenCodeReasoning / Open-SWE-Traces / NeMo Curator）

NVIDIA 是 2025–2026 年在 **工程级轨迹启发式规则与反直觉消融实验** 上披露最详尽的开源工业界代表：

- **已公开里程碑与文献**：
  - **OpenCodeReasoning**（2025-04，[`arXiv:2504.01943`](https://arxiv.org/abs/2504.01943)，~735K Python 样本 / ~28K 题）与 **OpenCodeReasoning-II**（2025-07，[`arXiv:2507.09075`](https://arxiv.org/abs/2507.09075)，2.5M 题-解-自评三元组）
  - **Nemotron 3 Ultra**（2026-06，[`arXiv:2606.15007`](https://arxiv.org/abs/2606.15007)，550B 总参 / 55B 激活 Hybrid Mamba-Transformer MoE，1M 上下文，SFT + RL + Multi-teacher On-Policy Distillation [MOPD]）
  - **Open-SWE-Traces**（2026-06，[`arXiv:2606.16038`](https://arxiv.org/abs/2606.16038)，EMNLP 2026 Findings，9 门语言 **207,489 条** Agent 轨迹）
  - **NeMo Curator & NeMo Data Designer**（[`https://docs.nvidia.com/nemo/curator/latest`](https://docs.nvidia.com/nemo/curator/latest) / [`https://github.com/NVIDIA-NeMo/Curator`](https://github.com/NVIDIA-NeMo/Curator)）
- **已公开披露的核心工程实践与实证发现**：
  1. **Nemotron 3 Ultra 的 7 项确定性 SWE 轨迹启发式分析器（Per-Trajectory Heuristic Analyzer，[`arXiv:2606.15007`]）**：对来自 OpenHands / SWE-agent / mini-SWE-agent 的原始 `Nemotron-SFT-SWE` 轨迹逐条执行零模型成本的规则判定：
     - ① **Submission Integrity**：必须以合法提交动作正常结束；
     - ② **Disallowed Git Operations**：禁止 `push`、`pull`、`fetch`、`clone`、`cherry-reflog`、`fsck`、`remote`、`ls-remote` 等越权/作弊 Git 操作；
     - ③ **Edit-Test Loop Anti-Patterns**：拦截反复回滚自身修改或在 `edit → test → edit` 间无收敛抖动的死循环；
     - ④ **Lost-in-Exploration**：剔除将绝大多数轮次耗费在读文件/搜索仓库却极少或从未尝试编辑代码的“迷航轨迹”；
     - ⑤ **Tool-Call Hygiene**：惩罚并丢弃畸形/非法工具调用率过高的轨迹；
     - ⑥ **Debug-Artifact Detection**：扫描最终补丁是否残留 `print(`、`pdb`、`breakpoint()` 等调试垃圾；
     - ⑦ **Verification Checks**：确保执行了代码编辑的轨迹确实运行过测试而非盲目提交。
  2. **两大关键反直觉发现——警惕“过度洁癖式终局过滤”**：
     - **Execution Filtering Paradox（OpenCodeReasoning，[`arXiv:2504.01943`]）**：在竞赛编程蒸馏中，单纯以代码执行通过与否做严厉过滤反而**降低了 LiveCodeBench 准确率**，因为过度过滤削弱了指令与解题推理路径的多样性。
     - **Unresolved Traces 的调试增益（Open-SWE-Traces，[`arXiv:2606.16038`]）**：采用双模合成（MiniMax-M2.5 生成显式 thinking 轨迹 + Qwen3.5-122B 生成 non-thinking 行为轨迹）并严格校验开源许可（MIT/Apache/BSD）；实验发现**适度保留未完全解决补丁的轨迹反而提升了 Agent 鲁棒性**，因为模型从中接触到了真实复杂的报错反馈与多轮排错动力学。
  3. **NeMo Curator 分布式管线**：基于 Ray + vLLM 提供 Generation / Transformation / Declarative（NeMo Data Designer）三类合成与过滤模式，并结合 NeMo Gym 与 NeMo RL (RLVR) 形成可验证环境闭环。

---

### 1.7 Anthropic / OpenAI / Google DeepMind（公开披露与封闭边界）

> **重要透明度声明**：截至 2026-12，Anthropic、OpenAI 与 Google DeepMind **均未公开**其旗舰闭源模型（Claude / GPT / Gemini 系列）内部用于 post-training SFT 轨迹筛选的具体数学公式、困惑度/熵截断阈值或子集采样比例。以下仅总结其公开工程博文与论文中**可直接迁移至轨迹质量评估**的已验证方法论：

- **Anthropic**：
  - 旗舰工程指南 ***Demystifying evals for AI agents***（2026-01，[`https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents`](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)）确立了工业界 Agent 轨迹评测的黄金标准：
    - 严格区分 **Transcript（完整多轮轨迹：思考、工具调用、中间观察）** 与 **Outcome（最终环境真实状态）**，反对轻信模型自述；
    - 倡导**三层 Grader 金字塔**：**Code-based Graders**（快、廉价、客观但脆弱）→ **Model-based / LLM-as-a-Judge**（处理代码风格、防过度工程等定性维度，须定期用人类基准校准）→ **Human Graders**（高成本金标准，仅用于抽检与校准）；
    - 用 `pass@k`（至少成功一次，适合人类监督/采样）与 `pass^k`（连续 $k$ 次全成，适合全自动一致性）分离随机性，并强调工程团队**必须人工阅读抽样 Transcript** 以发现代码 grader 的误杀或模型的作弊捷径。
- **OpenAI**：
  - 发布 ***SWE-Lancer: Can Frontier LLMs Earn $1 Million from Real-World Freelance Software Engineering?***（2025-02，[`arXiv:2502.12115`](https://arxiv.org/abs/2502.12115)），覆盖 >1,400 个源自 Upwork 的真实任务（独立开发任务经工程师三重验证的端到端测试 + 管理决策评估），凸显真实端到端执行环境与复杂业务验收相对于玩具单测的不可替代性。其内部 Codex / GPT-5 SFT 轨迹筛选配方**未公开披露**。
- **Google DeepMind**：
  - 公开战略强调将大规模算力重心转向多步执行与工具使用的 Agentic Post-Training 及合成数据管线，并在安全侧发布 *AI Control Roadmap*（沙箱隔离、持续轨迹监控与双重控制视角）；其内部 Gemini 轨迹质量筛选指标**未公开披露**。

---

## 第二部分：2025–2026 H2 SFT 与 Agent 轨迹数据筛选核心指标与方法综述

围绕将 **50K 轨迹精选至 10K–20K** 且**先靠底层低成本指标过滤再精准投放 LLM Judge** 的工程目标，我们将 2025–2026 H2（重点 2026 H2）的学术突破归纳为四大支柱。

### 2.1 多轮 Agent / SWE / Tool-Use 轨迹过程质量度量与信用分配

2026 年学术界最显著的共识是：**二元终局通过率（Binary Outcome Pass）既粗粒度又具误导性**——大量通过单测的轨迹仍充斥冗余读文件、死循环与错误重试。

1. **TQS — 零 LLM-Judge 的线性时间结构收敛打分（2026-10，[`arXiv:2610.13152`](https://arxiv.org/abs/2610.13152)，北大 & 华为）**：
   - *Quality, Not Just Outcome: A Structural Scoring Framework for Selecting Coding-Agent Trajectories for Supervised Fine-Tuning* 在 **155,144 条已通过测试的公开代码 Agent 轨迹**上验证：围绕**「结构化收敛（Structured Convergence）」**提出映射到 $[0,1]$ 的 $O(n)$ 线性时间评分器 $\text{TQS}(\tau)$，包含 3 大维度 + 1 项脏模式护栏：
     - **Information Focus**：*Observation Entropy Collapse (OEC)*（追踪 Agent 观测文本香农熵是否随轮次下降，衡量是否有效滤除噪声、收敛到任务相关证据）与 *Progressive Scope Narrowing (PSN)*（在滑动窗口上以 Kendall 秩相关系数 $\tau_K$ 衡量 Agent 触达的文件范围是否逐步收窄至目标修改文件）；
     - **Intent–Action Alignment (IAC)**：衡量文本规划/意图与实际发出的工具调用之间的一致性；
     - **Policy Dynamics**：*Tool Transition Entropy (TTE)*（相邻工具调用转移的归一化香农熵，惩罚单一工具反复空转或单调循环）、*Solution Commitment Point (SCP)*（首次实质性无错文件编辑出现在轨迹相对进度中的位置，以高斯型曲线奖励落在 20%–50% 诊断-实施平衡窗口内的轨迹，惩罚过早盲改与迟迟不改）、*Post-Error Diversity (PED)*（报错或测试失败后紧邻动作与文件访问范围的多样性，区分健康的换策略排错与僵化死循环）；
     - **Dirty Pattern Indicator (DPI)**：封顶惩罚护栏，打击强制中断、异常终止与工具死循环。
   - **实证结论**：按 TQS 百分位截断（如 Top 10%/20%/50%）训练的代码 Agent，在等量 Token/规模条件下，于 **SWE-Bench-Verified** 上一致击败随机采样与低分轨迹子集，且完全省去 LLM Judge 成本。
2. **Efficiency & Style 双轴评估与 `error-retry rate` 主导效应（2026-07，[`arXiv:2607.17205`](https://arxiv.org/abs/2607.17205)，Yunze Han）**：
   - *A Systematic Evaluation of Trajectory Data Curation for LoRA Fine-Tuning of Code Agents* 在 `Qwen2.5-Coder-7B-Instruct` + SWE-trajectory 上系统消融了两大质量维度：**Efficiency**（`error-retry rate` [动作→报错→相似动作重试的循环率] + `step-count ratio`）与 **Style**（`action diversity` + `observation utilization`）。
   - **核心发现与评测边界**：因 7B 规模模型在端到端 SWE 基准上解决率接近零，论文采用 **held-out 轨迹交叉熵损失（held-out CE loss）** 作为主代理指标（而非端到端 SWE-bench 解决率）：① **`error-retry rate` 是压倒性主导子指标**，单靠这一指标筛选的效果与完整复合指标几乎一致（$\Delta < 0.2\%$）；② 存在**规模依赖的质量-数量权衡**：极小样本规模下数据量占优，但当规模达到 2,000 条轨迹时，TopQ 相对随机采样的 held-out CE 优势扩大至 **3.6%**（$p = 0.016$）。其向端到端 SWE 解决率的迁移增益仍需在更强模型与真实执行基准上实测确认。
3. **专用小激活 MoE 验证器替代 Frontier Judge — SWE-Critix（2026-10，[`arXiv:2610.13356`](https://arxiv.org/abs/2610.13356)，华为莱布尼茨研究中心 & 莫纳什大学）**：
   - *SWE-Critix: Post-Training Generalist Verifiers for Assessing Coding-Agent Trajectories* 以 **`Qwen3-30B-A3B`**（总参 30B、仅 3B 激活！）为基座，采用 SFT + RL 训练面向长程代码轨迹的通用验证器，输出任务完成判定与自然语言归因。
   - **实证数据**：在留出测试集上的轨迹完成分类准确率从基座 **57% → SFT 后 66% → RL 后 78%**。这对我们具有极高工程参考价值：在本地部署一个 30B-A3B 专用轨迹判别器，比向外部闭源 Frontier LLM 支付全量 50K 长上下文调用费便宜 1–2 个数量级。
4. **过程奖励、四阶段合成过滤与轨迹多样性（2025-09 – 2026-06）**：
   - **SWE-TRACE**（2026-04，[`arXiv:2604.14820`](https://arxiv.org/abs/2604.14820)）固化了四阶段任务/轨迹硬过滤：① Docker 环境合法性 → ② 可复现 fail-to-pass（防代码崩溃）→ ③ Issue 一致性（防测试/修复方案文本泄漏）→ ④ 难度与稳定性过滤（剔除平凡与非确定性任务），并结合 Rubric PRM 提升轨迹 token 效率。
   - **SWE-PRM**（2025-09，[`arXiv:2509.02360`](https://arxiv.org/abs/2509.02360)，CMU & IBM）定义了代码 Agent 低效行为分类学（动作循环、偏离无关子目标），用于过程纠偏与污染拦截。
   - **TDScaling**（2026-02，[`arXiv:2602.03219`](https://arxiv.org/abs/2602.03219)，中科院深圳先进院/Qoder）针对 MCP 工具调用与代码 Agent，指出纯量扩张遭遇早期瓶颈，提出以 **Domain Entropy**、**Reasoning Mode Entropy** 与 **Cumulative Action Complexity** 三项指标驱动轨迹多样性演化，在 BFCL、$\tau^2$-Bench、CodeCI、BIRD 上显著抬升固定预算下的性能上限。
5. **步级/轮级信用分配与工具 Token 失衡陷阱（2026-05 – 2026-11）**：
   - **TRACE**（2026-07，[`arXiv:2607.13988`](https://arxiv.org/abs/2607.13988)，UW-Madison & Microsoft Research）提出无需额外 Critic 模型的轮级信用分配：利用冻结参考模型在每个工具调用边界计算标准答案对数概率比（log-ratio state value），取时间差分（TD）作为每一步动作的贡献分。这一数学机制**可直接改造为离线多轮轨迹“有效推进步占比”的零 Judge 打分器**！
   - **SIOP**（2026-05，[`arXiv:2605.04984`](https://arxiv.org/abs/2605.04984)）与 **GDCR/SAPO**（2026-05，[`arXiv:2605.29697`](https://arxiv.org/abs/2605.29697)）分别通过无验证器的语义结局聚类与实体-关系图距离评估中间步骤贡献。
   - **TACA — When Credit Turns Against Tools**（2026-11，[`arXiv:2611.11330`](https://arxiv.org/abs/2611.11330)）针对 **Agentic RL（如多轮 GRPO / RLVR）** 揭示了为何工具调用能力会在强化学习中反向退化：核心机制是 **`tool-token imbalance`——失败/错误轨迹每轮往往包含比正确轨迹更多的工具相关 token**（源于冗余循环、冗长误调用与 `failure-driven retries`），在标准 token-mean 聚合（`aggregation amplification`）下更长的失败轨迹获得更高更新权重，使工具相关 token 的整体净信用被系统性拉负（negative net tool credit），进而惩罚并抑制模型调用工具。论文提出 **TACA**（Advantage Projection / Decision Contrast / Supervised Replay）修复推理到工具转折处的信用分配。这一机制反过来印证：**在 SFT 阶段就通过 Tier 0 过滤掉“失败重试型工具冗长轨迹”**，不仅能提升模仿质量，更能防止后续 Agentic RL 中的负向工具信用污染。
   - **Skill Entropy**（2026-08，[`arXiv:2608.05139`](https://arxiv.org/abs/2608.05139)，Princeton/CMU/Stanford/Oxford）量化长程任务中动态切换不同原子技能的组合难度，用于筛选高技能组合价值的长程轨迹。

---

### 2.2 模型感知（Model-Aware）难度、可学性筛选与“高 NLL 噪声陷阱”破解

早期的经典基线奠定了模型感知筛选的谱系：**RHO-Loss**（[`arXiv:2206.02016`](https://arxiv.org/abs/2206.02016)）与 **Rho-1**（[`arXiv:2404.07965`](https://arxiv.org/abs/2404.07965)，选择性对高超额损失 token 算 loss）、**IFD**（[`arXiv:2308.12032`](https://arxiv.org/abs/2308.12032)，10% 数据超越全量）、**DEITA**（[`arXiv:2312.15685`](https://arxiv.org/abs/2312.15685)）、**LESS**（[`arXiv:2402.04333`](https://arxiv.org/abs/2402.04333)，5% 梯度相似度定向子集）、**SelectIT**（[`arXiv:2402.16705`](https://arxiv.org/abs/2402.16705)），以及 2025 Q1 震惊社区的极简推理样本范式 **s1 / s1K**（[`arXiv:2501.19393`](https://arxiv.org/abs/2501.19393)，1,000 题替代 59K 池）、**LIMO**（[`arXiv:2502.03387`](https://arxiv.org/abs/2502.03387)，817 题激发长链推理）与 **LIMR**（[`arXiv:2502.11886`](https://arxiv.org/abs/2502.11886)，RL 样本影响度量）。

然而在面对**真实多源异构 Agent 轨迹（如 50K 池）**时，直接使用「目标模型高 PPL / 高 NLL」或样本级 IFD 会触发严重的**“高 NLL 噪声陷阱”**：损坏轨迹、胡言乱语、错乱格式或超出目标模型能力带的教师跳跃步骤同样呈现极高 NLL。2025 下半年至 2026 H2 的研究系统攻克了这一问题：

1. **揭示并修复样本级 PPL / IFD 的噪声脆弱性**：
   - **T-SHIRT**（2025-06，[`arXiv:2506.01317`](https://arxiv.org/abs/2506.01317)，马里兰大学，NeurIPS）：指出样本级 IFD 两大缺陷——忽略 token 级信息差异、容易被表层词法特征与局部噪声欺骗。通过**仅对高信息量 token 计算评分 + 局部邻域质量一致性校验（neighborhood consistency）**，仅用 **5%** 数据即在 8 个基准上平均超越全量 SFT **最高 +5.48 分**。
   - **Prior-based Noisy Text Data Filtering**（2025-09，[`arXiv:2509.18577`](https://arxiv.org/abs/2509.18577)，延世大学，ICLR 2026）：直接实证 PPL/NLL 在面对噪声或 OOD 样本时的固有脆弱性，并提出无推理成本的词频先验过滤作为前置噪声闸门。
   - **Massive SFT Study**（2025-06，[`arXiv:2506.14681`](https://arxiv.org/abs/2506.14681)，>1,000 次受控 SFT 实验）：证实困惑度/损失特征比“训练数据与下游基准的表层相似度”更能准确预测对齐收益，但前提是有效分离噪声与可学超额损失。
2. **2026 H2 四大核心模型感知筛选范式（专攻“选目标模型不会但学得会的高增益子集”）**：
   - **SFTProbe（2026-11，[`arXiv:2611.00554`](https://arxiv.org/abs/2611.00554)，NeurIPS 2026，UCLA Baharan Mirzasoleiman 团队）** 及前作 **TEMP**（2026-06，[`arXiv:2606.26797`](https://arxiv.org/abs/2606.26797)，ICML 2026）：
     - 发现推理轨迹的质量、难度与多样性在**极早期即已显现**！通过对模型参数施加轻量低秩微扰（low-rank loss basin perturbation），仅需追踪每条推理轨迹前 **5%** token 的损失指纹即可精准预测其训练价值，将原本耗时数周的 generate-then-filter 压缩至**数小时**。
     - **实证结果**：仅 **5K** 样本即追平经重度过滤的 **89K** `OpenThoughts-Math` 数据集；**7.5K** 样本反超 89K 全量 **+2.5%** 准确率，并在物理推理上超越 IPhO 2025 银牌模型。
   - **FPRT — 失败画像与可达轨迹筛选（2026-11，[`arXiv:2611.09042`](https://arxiv.org/abs/2611.09042)，NeurIPS 2026，中南大学）**：
     - 精准刻画小模型蒸馏大模型时的“分布失配”痛点：教师的复杂自我纠偏路径学生往往复现不了，硬学反而过拟合。
     - 通过对学生模型重复采样建立**失败画像（error rate + error consistency）**，再基于**分叉点可达性（Branching Point Reachability）**——即只评估**分叉点之后紧邻的初始纠偏步骤对学生是否可复现**，而非对整条轨迹平均打分（整条平均会稀释关键转折信号）。
   - **Uncertainty-Guided Progressive Contraction（2026-10，[`arXiv:2610.12933`](https://arxiv.org/abs/2610.12933)）**：
     - 两阶段渐进收缩：① 离线阶段用蒙特卡洛推理树暴露过程级不确定性，做教师知情的池压缩；② SFT 在线阶段依据学生演进状态做学习者感知的动态路由。最终以低至 **0.22%** 的全量 SFT 优化预算（**>450×** 训练曝光缩减）维持甚至提升复杂推理能力。
   - **OSW-FT（2026-09，[`arXiv:2609.00734`](https://arxiv.org/abs/2609.00734)）**、**ICA（2025-10，[`arXiv:2510.12658`](https://arxiv.org/abs/2510.12658)，MSRA，ICLR）** 与 **UDS（2025-10，[`arXiv:2510.16882`](https://arxiv.org/abs/2510.16882)，ICML）**：
     - **OSW-FT** 通过轻量推理 rollout 估计学生当前成功率，对专家轨迹动态施加 ZPD 权重；
     - **ICA** 将少量精选验证集塞入 In-Context，零额外参考模型近似计算 Holdout Loss（RHO-Loss 的无参考模型轻量化演进）；
     - **UDS** 用 logits 矩阵核范数（nuclear norm）刻画单样本信息量/内部多样性，配合轻量嵌入缓存控制样本间多样性。
3. **SFT 筛选必须兼顾后续 RL 塑性（Plasticity & Anti-Entropy-Collapse）**：
   - **Plasticity-Ceiling**（2025-12，[`arXiv:2512.11470`](https://arxiv.org/abs/2512.11470)，西湖大学 & 华为诺亚方舟，ACL）确立了 `SFT-then-RL` 顺序范式下专家轨迹利用率与验证损失共同决定 RL 天花板；
   - **CurioSFT**（2026-02，[`arXiv:2602.02244`](https://arxiv.org/abs/2602.02244)）警示过度僵化的 SFT 会导致**熵坍缩（Entropy Collapse）**，锁死策略探索空间；通过熵引导自适应自蒸馏，在关键推理分叉 token 保留探索熵、在事实 token 稳定概率，实现 SFT 向高增益 RL 的平滑过渡。

---

### 2.3 Thinking / Reasoning 轨迹质量度量（Token 效率、Overthinking 与熵动力学）

针对 Qwen 等带 `<think>` / `reasoning_content` 思维链的推理与 Agent 模型，2025–2026 H2 涌现出四个具有代表性的熵动力学与效率度量思路（注意严格区分**单次 Prefill 零生成指标**、**前缀采样诊断指标**与 **RL 长度控制方法向 SFT 清洗的启发式迁移**）：

1. **HES — High-Entropy Sum（2026-05，[`arXiv:2605.22389`](https://arxiv.org/abs/2605.22389)，USTC & Alibaba Group）【单次 Prefill 零生成】**：
   - **核心洞察**：长 CoT 中 95%+ 的 token 都是低熵句法填充词，平均熵会被长度稀释。真正承载逻辑规划、反思和假设分支的是极少数**高熵分叉点（Forking Points）**。
   - **计算方式**：单次前向传播获取所有推理 token 的预测熵，仅对**排名前 0.5% 的最高熵 token 求和**（Training-free、Judge-free）。
   - **实证结论**：仅选 **Top 20% HES** 数据做 SFT 即完全追平 100% 全量数据；而用低 HES 子集训练则导致推理能力显著退化。
2. **Entropy Trajectory Shape — 步级经验答案熵收敛形态（2026-03，[`arXiv:2603.18940`](https://arxiv.org/abs/2603.18940)，Xinghao Zhao）【需前缀短补全采样，非单次 Prefill】**：
   - **核心机制与成本**：**并非零生成单次 Prefill 指标**。原文在推理链的每个步骤前缀 $(s_0, s_1, \dots, s_k)$ 处自回归采样 $m$ 次短答案补全（如 $m=5$），由这 $m$ 次采样终答的经验分布计算每步香农熵 $H_k$，构成熵轨迹 $(H_0, H_1, \dots, H_N)$。
   - **核心洞察**：单条推理链的可靠性不由标量总熵降幅或终步置信度决定，而由**步级熵轨迹的下降形态（是否单调收敛、有无后段违背单调性的熵飙升）**决定。受限于前缀补全开销，原文方法适合小规模高价值/边界带诊断；若想将其改造为单次 Prefill 的逐段 token-entropy 趋势代理，须明确视为**未经原文验证的低成本工程近似（待 Pilot 校验）**。
3. **Adaptive Entropy-Sparing (AES) — 区分有效反思与 Overthinking 冗余尾（2026-11，[`arXiv:2611.11901`](https://arxiv.org/abs/2611.11901)，NeurIPS）【RL 效率控制方法，可启发式迁移至 SFT 清洗】**：
   - 原文是面向 Large Reasoning Models（LRMs）的 **RL 效率后训练方法**，旨在解决长度惩罚中的“信用混淆（credit confounding）”难题：利用局部 token 条件熵作为未来推理成本的代理，以高熵转折点区分必要推导步与冗余的自我怀疑后缀，在 8 个推理基准上将推理长度**最高压缩 52.9%** 的同时提升平均准确率。
   - **面向离线 SFT 的迁移边界**：直接将该思想用于离线 SFT 数据集识别/标记尾部循环自疑（"wait"/"alternatively"）的注水段属于**工程启发式适配**，而非原文直接评测的离线 SFT 过滤器。
4. **单 Token 答案熵分层路由（Complexity-Aware Fine-Tuning，2025-06，[`arXiv:2506.21220`](https://arxiv.org/abs/2506.21220)）【单次前向】与长链路线多样性（Select2Reason，2025-05，[`arXiv:2505.17266`](https://arxiv.org/abs/2505.17266)）**：
   - 仅用单 token 答案熵即可对题目复杂度进行可靠分层（ROC AUC = 0.73），将重型推理轨迹定向投放至高复杂桶，在**减少 81% 训练数据**的情况下超越标准 SFT；Select2Reason 则验证保留包含真实回溯与多分支探索的精简 10% 预算子集优于全量训练。

---

### 2.4 分层混合漏斗（Cheap Statistical/Model-Metric Funnel → Targeted LLM-as-a-Judge）最佳实践

综合上述工业与学术证据，2026 年最经济高效、且能最大化压低 Frontier LLM Judge 成本的 **三层递进筛选漏斗** 架构如下：

- **Tier 0｜零 GPU 成本的确定性卫生与过程结构漏斗（CPU 线性时间，覆盖 100% = 50K 池）**：
  - 执行格式/Schema/去重/去污硬校验，加上 **Nemotron 3 Ultra 的 7 项启发式反模式过滤**（[`arXiv:2606.15007`]：防 Edit-Test 死循环、Lost-in-Exploration、越权 Git、调试残留、畸形工具调用）+ **Han 的 `error-retry rate`**（[`arXiv:2607.17205`]）+ **PKU/Huawei 的线性时间 TQS 结构收敛打分**（[`arXiv:2610.13152`]：Information Focus、Intent-Action Alignment、Policy Dynamics、DPI）。
  - *预期效果*：在 $0 LLM-Judge 成本下直接剥离约 30%–45% 的结构腐败、空转、刷屏与低质量“侥幸通过”轨迹。
- **Tier 1｜单次 Prefill 模型内生指标与反噪声学习区（ZPD）漏斗（本地 GPU 前向推理，零生成，$0 外部 API 费）**：
  - 使用目标模型（如本地 Qwen 检查点）对 Tier 0 通过的轨迹做一次无生成前向计算，同时提取四组正交信号：
    1. **分域 NLL / 超额损失防噪声门控**：在工程上将 `<think>` 思考区、`<tool_call>` 动作区与最终答复区分开计算 NLL（避免不同区域语法/格式复杂度相互稀释，同时结合 `TACA` [`arXiv:2611.11330`] 的警示在 Tier 0/1 拦截冗长失败重试工具轨迹以免污染后续 RL 工具信用）；严禁只取最高 NLL，应结合**上下界截断（去过易 + 去极端 OOD 噪声）**，或参照 **RHO-Loss / T-SHIRT**（[`arXiv:2506.01317`]）用基座与强参考模型/邻域一致性的差值识别“未学会但可学”的 ZPD 样本，并可借助 **SFTProbe**（[`arXiv:2611.00554`]）前 5% 前缀探针快速评估；
    2. **思考质量高熵分叉指标**：单次 Prefill 直接计算 **HES（Top 0.5% 高熵 Token 和，[`arXiv:2605.22389`]）**；结合 **AES**（[`arXiv:2611.11901`]）的局部条件熵转折启发式规则检测后段循环自疑尾巴（并可在 Pilot 中检验用单次 Prefill 步级 token 熵趋势近似 **Entropy Trajectory Shape** [`arXiv:2603.18940`] 的效果；原文采样型熵曲线仅建议用于 Tier 2 小规模边界样本诊断）；
    3. **轮级进展度量（可选参考模型）**：借鉴 **TRACE**（[`arXiv:2607.13988`]）评估工具调用轮次间信息增益；
    4. **复杂度与多样性配额（Anti-Collapse Coreset）**：参照 **TDScaling**（[`arXiv:2602.03219`]）与 **UDS**（[`arXiv:2510.16882`]），按领域/仓库/工具组合/推理模式熵与语义嵌入做分层多样性采样，防止 Top-K 分数全部坍缩到同质化超长轨迹；同时按 **Open-SWE-Traces**（[`arXiv:2606.16038`]）与 **Qwen3-Coder-Next**（[`arXiv:2603.00729`]）经验，保留适量**干净的报错-恢复（error-recovery）**样本。
- **Tier 2｜定向低成本 Verifier / 边界样本 Frontier Rubric Judge（仅覆盖 10%–25% 争议/边界带）**：
  - 对 Tier 0–1 综合分明显极优的高置信核心区可直接放行，明显劣质区直接淘汰；**仅将中间灰区/边界带送入模型评判**，使 Judge 账单直接压缩 **75%–90%**。
  - **执行载体优选**：优先部署或微调类似 **SWE-Critix**（[`arXiv:2610.13356`]，`Qwen3-30B-A3B`，78% 准确率）的本地中尺寸专用验证器作为第一道模型审校，仅对极高价值或高分歧样本动用 Frontier LLM。
  - **评分格式铁律（[`arXiv:2610.17158`], Anthropic 2026-01, ByteDance [`arXiv:2604.16335`]）**：绝对避免对 Frontier Judge 使用粗暴二元通过/不通过（**77%–78%** 的样本会在最高分发生平局，导致 Top-K 截断退化为随机抽样）或无锚点 0–100 打分（名义 101 档实际有效分辨率塌缩至仅 **7–12** 个等用档位，Rényi 有效档位 $\alpha=1$ 为 9.1–12.4、$\alpha=2$ 为 7.0–9.9）；必须使用**分维度结构化 Rubric（如定位准确性、工具调用必要性、恢复合理性、无作弊/无过度工程）**或**组内成对排序（Pairwise Ranking）**，并用人工抽检 Transcript 定期校准。

---

## 第三部分：综合对比矩阵（18 项已验证前沿研究与实验室实践）

| # | 来源 / 日期 | 领域 | 核心指标 / 筛选机制 | 计算成本 | 关键实证发现（均经原文核验） | 对我方 50K→10K–20K Qwen Agent SFT 的直接适用性 |
|---|---|---|---|---|---|---|
| 1 | **TQS** (PKU & Huawei, 2026-10)<br>[`arXiv:2610.13152`](https://arxiv.org/abs/2610.13152) | Agent-SWE | $O(n)$ 结构收敛分：Information Focus (`OEC` 观测熵坍缩 / `PSN` Kendall $\tau_K$ 范围收窄) + `IAC` 意图-动作对齐 + Policy Dynamics (`TTE` 工具转移熵 / `SCP` 首次编辑落点 / `PED` 错后多样性) + `DPI` 脏模式护栏 | **极低**（纯 CPU 线性扫描，零 LLM Judge） | 在 155,144 条通过测试的 SWE 轨迹池上，Top-$p\%$（如 10%/20%）TQS 子集在 SWE-Bench Verified 上一致击败等量随机与低分子集 | **极高（Tier 0 核心）**：可直接针对我方 50K 多轮轨迹事件日志零成本落地，先杀“侥幸通过的烂过程” |
| 2 | **Han (2026)** (2026-07)<br>[`arXiv:2607.17205`](https://arxiv.org/abs/2607.17205) | Agent-SWE (Code LoRA) | 两轴质量分：Efficiency (`error-retry rate`, `step-count ratio`) + Style (`action diversity`, `observation utilization`) | **极低**（纯 CPU 规则统计） | 在 `Qwen2.5-Coder-7B` 上以 **held-out 轨迹 CE loss** 为主代理指标（非端到端 SWE 解决率）：$N=2\text{K}$ 时 TopQ 胜随机 **3.6%**（$p=0.016$），单指标 `error-retry rate` 几乎等价复合分（$\Delta < 0.2\%$） | **极高（Tier 0 核心，代理指标已验）**：最简高杠杆单指标，适配 Qwen 代码/终端轨迹（端到端解决率增益需在 Pilot 实测） |
| 3 | **Nemotron 3 Ultra** (NVIDIA, 2026-06)<br>[`arXiv:2606.15007`](https://arxiv.org/abs/2606.15007) | Agent-SWE | 7 项 Per-Trajectory Heuristic Analyzer（提交完整性、禁用 Git、Edit-Test 死循环、Lost-in-Exploration、工具卫生、调试残留、测试校验） | **极低**（纯 CPU 确定性规则） | 用于工业级 `Nemotron-SFT-SWE` 清洗（支撑 550B/55B MoE 1M 上下文 Agent 能力）；*具体单规则淘汰比例未公开* | **极高（Tier 0 核心）**：最完整可抄作业的工业级 SWE/Terminal 反模式黑名单 |
| 4 | **HES — Unified Data Selection** (USTC & Alibaba, 2026-05)<br>[`arXiv:2605.22389`](https://arxiv.org/abs/2605.22389) | Reasoning (Long-CoT) | **High-Entropy Sum (HES)**：仅累加轨迹中前 **0.5%** 最高熵 Token 的预测熵（无训练、无 Judge） | **低**（单次本地 GPU Prefill，无生成） | **Top 20% HES 子集完全匹配 100% 全量 SFT 效果**；低 HES 子集显著损害推理性能 | **极高（Tier 1 核心）**：阿里自家在 Qwen 推理体系验证的标杆指标，直接对应 50K→10K (20%) 目标 |
| 5 | **SFTProbe** (Jin & Mirzasoleiman et al., NeurIPS 2026, 2026-11)<br>[`arXiv:2611.00554`](https://arxiv.org/abs/2611.00554) | Reasoning (Math/Physics) | 低秩损失盆微扰 + 仅追踪每条轨迹前 **5%** token 损失指纹（延续 ICML 2026 TEMP [`arXiv:2606.26797`](https://arxiv.org/abs/2606.26797)） | **极低–低**（筛选耗时从数周压至数小时） | **5K** 样本追平 **89K** 重过滤 OpenThoughts-Math；**7.5K** 反超 89K **+2.5%** 准确率 | **高（Tier 1 加速）**：长上下文（64K）轨迹可先用前缀 5%–10% 低秩微扰做快速粗筛，省去全序列打分算力 |
| 6 | **SWE-Critix** (Huawei & Monash, 2026-10)<br>[`arXiv:2610.13356`](https://arxiv.org/abs/2610.13356) | Agent-SWE Verifier | 基于 `Qwen3-30B-A3B` 经 SFT + RL 训练的通用轨迹验证器（输出判定 + 自然语言解释） | **中低**（30B 总参 / 3B 激活本地推理，远低于闭源 Frontier Judge） | 长程代码轨迹完成分类准确率：**57%（基座）→ 66%（SFT）→ 78%（RL）** | **极高（Tier 2 替代昂贵 Judge）**：证明可用我方现有 Qwen 小激活 MoE 承接主力模型审校，大幅削减外部 API 费用 |
| 7 | **FPRT** (CSU, NeurIPS 2026, 2026-11)<br>[`arXiv:2611.09042`](https://arxiv.org/abs/2611.09042) | Reasoning Distillation | 学生失败画像（错误率 + 错误一致性）+ **分叉点可达性评分**（仅评 divergence 后初始步骤的学生可复现度） | **中**（需学生采样 + 局部对数概率计算） | 克服整条轨迹平均打分导致的信号稀释与教师分布失配，在 GSM8K/MATH 及 OOD 基准刷新蒸馏 SOTA | **高（Tier 1 ZPD 校准）**：防止单纯挑“高 NLL 难样本”选入 Qwen 目标模型完全学不会的跳跃式教师轨迹 |
| 8 | **Progressive Contraction** (Yang et al., 2026-10)<br>[`arXiv:2610.12933`](https://arxiv.org/abs/2610.12933) | Reasoning Post-Training | 两阶段收缩：教师蒙特卡洛推理树过程不确定性池压缩 + SFT 在线学习者感知动态路由 | **中**（离线树评估换取极低训练算力） | 仅用标准全量 SFT **0.22%** 优化预算（**>450×** 训练曝光压缩）即可维持或提升复杂推理表现 | **中高（概念迁移）**：启发“离线池压缩 + 训练中动态权重/课程路由”两级架构 |
| 9 | **Entropy Trajectory Shape** (Zhao, 2026-03)<br>[`arXiv:2603.18940`](https://arxiv.org/abs/2603.18940) | Reasoning (CoT) | 在每步前缀采样 $m=5$ 次短补全计算经验答案熵 $H_k$，以**步级熵曲线下降形态与单调性违背**评估可靠性 | **中**（需多前缀短自回归补全采样，**非单次 Prefill**） | 步级经验熵收敛形态对单链正确性的预测力显著强于标量总熵降幅或终步置信度 | **中（仅适用小规模边界诊断）**：全量 50K 跑前缀采样过贵；若改为单次 Prefill 步级 token 熵趋势代理则属未验证假设，须 Pilot 校验 |
| 10 | **AES — Adaptive Entropy-Sparing** (Jiang et al., NeurIPS, 2026-11)<br>[`arXiv:2611.11901`](https://arxiv.org/abs/2611.11901) | Reasoning (RL Efficiency) | RL 长度控制：用局部 token 条件熵代理未来推理成本，高熵转折点区分必要步与冗余 Overthinking 后缀 | **低–中**（原文用于 RL 惩罚；离线 SFT 为启发式适配） | 跨 8 个推理基准将推理长度**最高压缩 52.9%**，同时提升平均准确率，避免误伤有效探索 | **中高（启发式迁移至 Tier 1）**：可启发式改造用于标记/剔除离线 SFT 轨迹尾部的循环自疑“注水思考”（非原文直接评测场景） |
| 11 | **TDScaling** (SIAT/CAS/Qoder, 2026-02)<br>[`arXiv:2602.03219`](https://arxiv.org/abs/2602.03219) | Agent / Tool-Use (MCP) | **Domain Entropy** + **Reasoning Mode Entropy** + **Cumulative Action Complexity** 驱动的多样性演化 | **低–中**（统计/嵌入多样性 + 沙箱） | 固定训练预算下打破纯堆量瓶颈，在 BFCL、$\tau^2$-Bench、CodeCI、BIRD 上抬升泛化上限 | **极高（Tier 1 多样性配额）**：50K 压到 10K–20K 时防止工具类型、仓库与动作模式坍缩的必选约束 |
| 12 | **TRACE** (UW-Madison & MSRA, 2026-07)<br>[`arXiv:2607.13988`](https://arxiv.org/abs/2607.13988) | Multi-Turn Tool Agent | 无 Critic 轮级信用分配：冻结参考模型计算工具调用边界上的标准答案 log-prob ratio 差分（TD 状态值增量） | **低–中**（冻结参考模型单次前向，无 Critic 训练） | 解决长程多轮工具任务终局奖励稀疏与高方差问题，精准量化单个工具轮次的信息推进贡献 | **高（Tier 1 进阶指标）**：可改造为离线多轮轨迹「有效工具轮次占比」打分器，区分高效调用与空转调用 |
| 13 | **TACA — When Credit Turns Against Tools** (2026-11)<br>[`arXiv:2611.11330`](https://arxiv.org/abs/2611.11330) | Multi-Turn Tool Agent (RL) | 诊断 Agentic RL 中失败轨迹携带**更多**工具 token（`tool-token imbalance` + `failure-driven retries`）致工具净信用为负，以 Advantage Projection / Decision Contrast / Supervised Replay 修复 | **低–中**（Agentic RL 信用分配算法） | 解释多轮 RLVR 中工具调用能力反向退化机制：冗长失败重试轨迹在 token-mean 聚合下权重更高，系统性拉负工具信用 | **高（SFT→RL 防护逻辑）**：强化在 SFT Tier 0 提前清除“失败重试型工具冗长轨迹”的必要性，保护后续 RL 工具能力 |
| 14 | **T-SHIRT** (UMD, NeurIPS, 2025-06)<br>[`arXiv:2506.01317`](https://arxiv.org/abs/2506.01317) | General SFT (IFD 升级) | Token 选择性信息量过滤 + 局部邻域质量一致性校验（克服样本级 IFD 词法噪声误选） | **低**（单次前向 + 轻量近邻检索） | 仅用 **5%** 精选子集在 8 个基准上平均超越 100% 全量训练 **最高 +5.48 分** | **高（Tier 1 反噪声）**：直接修补传统 IFD/PPL 易被脏文本和孤立异常点欺骗的缺陷 |
| 15 | **The Format is the Filter** (Vanguard, 2026-10)<br>[`arXiv:2610.17158`](https://arxiv.org/abs/2610.17158) | SFT Data Curation (LLM Judge) | 系统对比二元、1–5、0–100 与成对排序等 LLM-as-a-Judge 评分格式对 Top-K 数据筛选的影响 | **极低**（纯提示与协议设计） | 二元打分在 **77%–78%** 样本上触发最高分平局退化为随机抽签；0–100 实际有效分辨率塌缩为仅 **7–12** 个等用档位 | **极高（Tier 2 Judge 设计铁律）**：直接指导我方省钱且高区分度地设计边界样本 Rubric / Pairwise Judge |
| 16 | **Rubric-Based GRM** (ETH & ByteDance Seed, 2026-04)<br>[`arXiv:2604.16335`](https://arxiv.org/abs/2604.16335) | Agent-SWE | 基于人工设计多维 Rubric 的生成式奖励模型（GRM），评估并过滤多轮 SWE 中间行为轨迹 | **中–高**（生成式 Judge 推理） | 弥补二元终局测试奖励无法约束过程行为的缺陷，经轨迹过滤与 RFT 稳定提升 SWE 终测准确率 | **中高（Tier 2 Rubric 范本）**：适合作为 Tier 2 边界样本（10%–25%）精细裁决的 Rubric 蓝图 |
| 17 | **Open-SWE-Traces** (NVIDIA, EMNLP 2026 Findings, 2026-06)<br>[`arXiv:2606.16038`](https://arxiv.org/abs/2606.16038) | Agent-SWE (Multilingual) | 9 语言 207,489 条双模合成轨迹（Thinking + Non-Thinking）、严格开源许可过滤、保留部分未解决调试轨迹 | **高**（大规模多模型 rollout 合成） | 反直觉发现：**适度包含未完全解决补丁的轨迹优于纯通过过滤**，增强真实排错反馈鲁棒性 | **高（配比警示）**：提醒 50K→10K–20K 筛选不可“一刀切”删光所有含报错/恢复的轨迹，需保底错误恢复比例 |
| 18 | **Qwen3 + Qwen3-Coder-Next** (Alibaba, 2025-05 / 2026-03)<br>[`arXiv:2505.09388`](https://arxiv.org/abs/2505.09388) / [`arXiv:2603.00729`](https://arxiv.org/abs/2603.00729) | Reasoning & Agent-SWE | 剔除无需 CoT 即可答对的简单题 + 800K Docker 可验证 PR 任务 + Mini-SWE-agent 闭环过滤 + 错误恢复片段留存 | **高**（大规模沙箱验证） | 支撑 `Qwen3-Coder-Next` 以仅 **3B 激活参数**（80B MoE）在 SWE-Bench Verified 突破 **70%+**；*内部 SFT 压缩公式未公开* | **极高（目标体系对齐）**：直接贴合我方 Qwen 架构与生态范式，明确“去过易 + 留恢复 + 闭环验”原则 |

*(注：其余文中核验并引用的关键补充文献——DeepSeek-V3.2 [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)、DeepSeek-V4 [`arXiv:2606.19348`](https://arxiv.org/abs/2606.19348)、Kimi K2 [`arXiv:2507.20534`](https://arxiv.org/abs/2507.20534)、Kimi K2.5 [`arXiv:2602.02276`](https://arxiv.org/abs/2602.02276)、GLM-4.5 [`arXiv:2508.06471`](https://arxiv.org/abs/2508.06471)、GLM-5 [`arXiv:2602.15763`](https://arxiv.org/abs/2602.15763)、Anthropic Evals 2026-01 [`anthropic.com`](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)、CurioSFT [`arXiv:2602.02244`](https://arxiv.org/abs/2602.02244)、OSW-FT [`arXiv:2609.00734`](https://arxiv.org/abs/2609.00734)、ICA [`arXiv:2510.12658`](https://arxiv.org/abs/2510.12658)、UDS [`arXiv:2510.16882`](https://arxiv.org/abs/2510.16882)、SWE-TRACE [`arXiv:2604.14820`](https://arxiv.org/abs/2604.14820)、OpenCodeReasoning [`arXiv:2504.01943`](https://arxiv.org/abs/2504.01943)——均已纳入正文分析。)*

---

## 第四部分：面向我方「50K → 10K–20K Qwen Agent SFT」的落地建议（事实 vs 待验证假设）

### 已验证事实（可直接作为工程设计原则）
1. **切勿用单纯“高 NLL/PPL”排序挑选 10K–20K**：多篇文献（[`arXiv:2506.01317`], [`arXiv:2509.18577`], [`arXiv:2611.09042`]）证实，未经过滤的高 NLL 会混入噪声/格式损坏/教师分布不可达的样本；必须先过 **Tier 0 结构收敛与反模式硬过滤**（TQS + Nemotron 7 规则 + `error-retry rate`），再在干净池内使用模型内生指标。
2. **单次 Prefill 同时提取 3 类已验证正交底层信号最具性价比**：在一次无生成前向推理中同步采集 **① 分区域 NLL（`<think>` vs `<tool_call>` vs final answer，防不同区域语法密度互淹）**、**② HES（Top 0.5% 高熵 Token 和，[`arXiv:2605.22389`]）**、**③ 早期前缀（前 5%–10%）损失特征（参考 `SFTProbe` [`arXiv:2611.00554`]）**，即可在不调用任何外部 Frontier Judge 的前提下实现高质量排序。（注：原文采样型 `Entropy Trajectory Shape` [`arXiv:2603.18940`] 需多前缀短补全，不属单次 Prefill；若用单次 Prefill 逐轮 token 熵趋势做低成本近似，归入下方待验证假设。）
3. **20%（10K）到 40%（20K）区间与文献最优区间高度吻合**：HES（Top 20% 追平 100%）、TQS（Top 10%–20% 在 SWE-Bench Verified 击败随机/低分）、SFTProbe（5K–7.5K 追平/反超 89K）、Han（$N=2\text{K}$ 时 TopQ 在 held-out CE 上拉开 3.6% 显著差距）共同表明，从 50K 精选 10K–20K 是有实证支撑的高杠杆甜点区。
4. **LLM Judge 必须“窄口投放 + 结构化 Rubric/成对比较 + 本地 30B MoE 优先”**：仅对 Tier 0–1 边界灰区（例如排在 20%–50% 分位之间的 10K–15K 候选）调用验证器，并严格避开二元打分（77%–78% 顶分平局）与无锚点 0–100 打分（有效分辨率塌缩为 7–12 档，[`arXiv:2610.17158`]）。

### 待 Pilot 实验验证的假设（建议在 50K 池中先跑小规模消融验证）
1. **假设 A（HES、单次 Prefill 步级熵趋势与结构分在多轮 Agent 轨迹中的最优组合）**：HES（[`arXiv:2605.22389`]）主要在数学/推理单轮 Long-CoT 上验证，Han（[`arXiv:2607.17205`]）主要在 held-out CE 代理指标上验证，AES（[`arXiv:2611.11901`]）原为 RL 长度控制方法，而用单次 Prefill 步级 token 熵趋势近似采样型 `Entropy Trajectory Shape`（[`arXiv:2603.18940`]）更是未经验证的工程代理。迁移到 64K 多轮 SWE/Terminal Agent 轨迹时，应对**助理思维段 + 工具决策段**分别计算特征，并在 2K–5K Pilot SFT 上通过真实外部基准消融确定 `TQS + error-retry rate + HES + 分段 NLL + 步级熵趋势/尾部冗余规则` 的最佳组合。
2. **假设 B（失败-恢复轨迹与未解轨迹的最佳配比）**：结合 Open-SWE-Traces（[`arXiv:2606.16038`]）与 Qwen3-Coder-Next（[`arXiv:2603.00729`]）结论，在 10K–20K 最终子集中保留约 5%–15% 含**干净一次性报错后成功修正**的轨迹是否优于 0% 容错子集，需在真实外部基准（如 SWE-bench / Terminal-Bench）上实测确认。
3. **假设 C（SFT 子集对后续 RL 塑性的保留效应）**：参照 CurioSFT（[`arXiv:2602.02244`]）与 Plasticity-Ceiling（[`arXiv:2512.11470`]），建议在评估 10K vs 20K SFT 子集时，不仅看 SFT 后 Pass@1，也监测 Pass@k 与关键分叉 token 熵值，确保筛选后的高分样本不引发熵坍缩。

---

## 参考文献清单（全部经本轮联网检索核验）

1. **Qwen3 Technical Report** (2025-05) — https://arxiv.org/abs/2505.09388
2. **Qwen3-Coder-Next Technical Report** (2026-03) — https://arxiv.org/abs/2603.00729
3. **DeepSeek-V3 Technical Report** (2024-12) — https://arxiv.org/abs/2412.19437
4. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** (2025-01) — https://arxiv.org/abs/2501.12948
5. **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** (2025-12) — https://arxiv.org/abs/2512.02556
6. **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** (2026-06) — https://arxiv.org/abs/2606.19348
7. **DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression** (2026-09) — https://arxiv.org/abs/2609.19969
8. **Kimi k1.5: Scaling Reinforcement Learning with LLMs** (2025-01) — https://arxiv.org/abs/2501.12599
9. **Kimi K2: Open Agentic Intelligence** (2025-07) — https://arxiv.org/abs/2507.20534
10. **Kimi-Dev: Agentless Training as Skill Prior for SWE-Agents** (2025-09) — https://arxiv.org/abs/2509.23045
11. **Kimi K2.5: Visual Agentic Intelligence** (2026-02) — https://arxiv.org/abs/2602.02276
12. **Seed-Thinking-v1.5: Advancing Superb Reasoning Models with Reinforcement Learning** (2025-04) — https://arxiv.org/abs/2504.13914
13. **Seed1.5-VL Technical Report** (2025-05) — https://arxiv.org/abs/2505.07062
14. **Seed-Coder: Let the Code Model Curate Data for Itself** (2025-06) — https://arxiv.org/abs/2506.03524
15. **Beyond Verifiable Rewards: Rubric-Based GRM for Reinforced Fine-Tuning SWE Agents** (2026-04) — https://arxiv.org/abs/2604.16335
16. **GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models** (2025-08) — https://arxiv.org/abs/2508.06471
17. **GLM-5: from Vibe Coding to Agentic Engineering** (2026-02) — https://arxiv.org/abs/2602.15763
18. **OpenCodeReasoning: Advancing Data Distillation for Competitive Coding** (2025-04) — https://arxiv.org/abs/2504.01943
19. **OpenCodeReasoning-II: A Simple Test Time Scaling Approach via Self-Critique** (2025-07) — https://arxiv.org/abs/2507.09075
20. **Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning** (2026-06) — https://arxiv.org/abs/2606.15007
21. **Open-SWE-Traces: Advancing Dual-Mode Multilingual Distillation for Software Engineering Agents** (2026-06, EMNLP 2026 Findings) — https://arxiv.org/abs/2606.16038
22. **NVIDIA NeMo Curator Documentation & Repository** — https://docs.nvidia.com/nemo/curator/latest ; https://github.com/NVIDIA-NeMo/Curator
23. **Anthropic Engineering: Demystifying evals for AI agents** (2026-01) — https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents
24. **SWE-Lancer: Can Frontier LLMs Earn $1 Million from Real-World Freelance Software Engineering?** (OpenAI, 2025-02) — https://arxiv.org/abs/2502.12115
25. **Quality, Not Just Outcome: A Structural Scoring Framework for Selecting Coding-Agent Trajectories for Supervised Fine-Tuning (TQS)** (2026-10) — https://arxiv.org/abs/2610.13152
26. **A Systematic Evaluation of Trajectory Data Curation for LoRA Fine-Tuning of Code Agents** (2026-07) — https://arxiv.org/abs/2607.17205
27. **SWE-Critix: Post-Training Generalist Verifiers for Assessing Coding-Agent Trajectories** (2026-10) — https://arxiv.org/abs/2610.13356
28. **SWE-TRACE: Optimizing Long-Horizon SWE Agents Through Rubric Process Reward Models and Heuristic Test-Time Scaling** (2026-04) — https://arxiv.org/abs/2604.14820
29. **When Agents go Astray: Course-Correcting SWE Agents with PRMs (SWE-PRM)** (2025-09) — https://arxiv.org/abs/2509.02360
30. **Reducing Cost of LLM Agents with Trajectory Reduction (AgentDiet)** (2025-09) — https://arxiv.org/abs/2509.23586
31. **Beyond Quantity: Trajectory Diversity Scaling for Code Agents (TDScaling)** (2026-02) — https://arxiv.org/abs/2602.03219
32. **TRACE: Turn-level Reward Assignment via Credit Estimation for Long-Horizon Agents** (2026-07) — https://arxiv.org/abs/2607.13988
33. **Self-Induced Outcome Potential: Turn-Level Credit Assignment for Agents without Verifiers (SIOP)** (2026-05) — https://arxiv.org/abs/2605.04984
34. **Beyond Trajectory Rewards: Step-level Credit Assignment for Agentic Search via Graph Modeling (GDCR/SAPO)** (2026-05) — https://arxiv.org/abs/2605.29697
35. **When Credit Turns Against Tools: Transition-Aware Credit Assignment in Agentic Reinforcement Learning (TACA)** (2026-11) — https://arxiv.org/abs/2611.11330
36. **Toward Skill-Native LLMs: Skill Entropy for Benchmarking and Training Long-Horizon Reasoning** (2026-08) — https://arxiv.org/abs/2608.05139
37. **Unified Data Selection for LLM Reasoning (HES)** (2026-05) — https://arxiv.org/abs/2605.22389
38. **Entropy trajectory shape predicts LLM reasoning reliability** (2026-03) — https://arxiv.org/abs/2603.18940
39. **Adaptive Entropy-Sparing for Efficient Reasoning (AES)** (2026-11, NeurIPS) — https://arxiv.org/abs/2611.11901
40. **Reasoning Quality Emerges Early: Data Curation for Reasoning Models (TEMP)** (2026-06, ICML 2026) — https://arxiv.org/abs/2606.26797
41. **From Weeks to Hours: Fast and Principled SFT Data Generation for Reasoning LLMs (SFTProbe)** (2026-11, NeurIPS 2026) — https://arxiv.org/abs/2611.00554
42. **Failure Profiling and Reachable Trajectory Selection for Reasoning Distillation (FPRT)** (2026-11, NeurIPS 2026) — https://arxiv.org/abs/2611.09042 ; https://github.com/visresearch/FPRT
43. **Learning More by Training Less: Uncertainty-Guided Progressive Contraction for Efficient Reasoning Post-Training** (2026-10) — https://arxiv.org/abs/2610.12933
44. **Online Self-Weighted Fine-Tuning (OSW-FT)** (2026-09) — https://arxiv.org/abs/2609.00734
45. **The Format is the Filter: Scoring Format Fixes What an LLM Judge Can Express** (2026-10) — https://arxiv.org/abs/2610.17158
46. **Entropy-Preserving Supervised Fine-Tuning via Adaptive Self-Distillation for Large Reasoning Models (CurioSFT)** (2026-02) — https://arxiv.org/abs/2602.02244
47. **Complexity-aware fine-tuning** (2025-06) — https://arxiv.org/abs/2506.21220
48. **Select2Reason: Efficient Instruction-Tuning Data Selection for Long-CoT Reasoning** (2025-05) — https://arxiv.org/abs/2505.17266
49. **T-SHIRT: Token-Selective Hierarchical Data Selection for Instruction Tuning** (2025-06, NeurIPS) — https://arxiv.org/abs/2506.01317
50. **Prior-based Noisy Text Data Filtering: Fast and Strong Alternative For Perplexity** (2025-09, ICLR 2026) — https://arxiv.org/abs/2509.18577
51. **Massive Supervised Fine-tuning Experiments Reveal How Data, Layer, and Training Factors Shape LLM Alignment Quality** (2025-06) — https://arxiv.org/abs/2506.14681
52. **Utility-Diversity Aware Online Batch Selection for LLM Supervised Fine-tuning (UDS)** (2025-10, ICML) — https://arxiv.org/abs/2510.16882
53. **Holdout-Loss-Based Data Selection for LLM Finetuning via In-Context Learning (ICA)** (2025-10, ICLR) — https://arxiv.org/abs/2510.12658
54. **Rethinking Expert Trajectory Utilization in LLM Post-training for Mathematical Reasoning (Plasticity-Ceiling)** (2025-12, ACL) — https://arxiv.org/abs/2512.11470
55. **经典前置基线核验**：RHO-Loss (2022-06, https://arxiv.org/abs/2206.02016)、Rho-1 (2024-04, https://arxiv.org/abs/2404.07965)、IFD (2023-08, https://arxiv.org/abs/2308.12032)、DEITA (2023-12, https://arxiv.org/abs/2312.15685)、LESS (2024-02, https://arxiv.org/abs/2402.04333)、SelectIT (2024-02, https://arxiv.org/abs/2402.16705)、s1 (2025-01, https://arxiv.org/abs/2501.19393)、LIMO (2025-02, https://arxiv.org/abs/2502.03387)、LIMR (2025-02, https://arxiv.org/abs/2502.11886)。
