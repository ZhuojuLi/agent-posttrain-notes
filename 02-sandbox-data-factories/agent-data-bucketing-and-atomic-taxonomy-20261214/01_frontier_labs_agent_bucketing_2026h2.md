# 01 · 2026 H2 前沿大厂 Agent 后训练数据分桶全景调研

> 信息边界：Anthropic、OpenAI、Google DeepMind 严格基于 2025–2026 已公开工程博客、论文与平台文档整理，不臆测未披露的内部配比；DeepSeek-V3.2、NVIDIA Nemotron 3.5、OpenThoughts-Agent、Kimi K2.5、Qwen3.5、GLM-5 均锚定各自公开技术报告。

---

## 1. 行业大趋势：从“一维场景标签”转向“四维正交分桶”

当后训练从单轮问答进入多轮、有状态、长程工具执行后，各家前沿实验室普遍遇到三个共性问题：
1. **窄环境过拟合与 Reward Hacking**：在单一业务套路或单一沙盒里过度训练，不仅跨场景不泛化，还容易诱发绕过验证器的作弊行为；
2. **长短视界互相淹没**：2 轮简单工具调用样本极易大规模生成，若与 20–50 轮长程工程/办公轨迹混排，模型会退化为短视单步反应；
3. **验证器噪声与脏环境污染梯度**：不稳定容器、脆弱单测或无上限发散的开放 Rubric 会直接毁掉 RLVR 稳定性。

因此，2026 下半年主流大厂不约而同收口到**正交多维分桶**：将**环境范式**、**原子行为能力**、**视界/难度头寸**和**验证器/卫生门禁**拆成独立维度分别配比。

---

## 2. 闭源前沿三家（Anthropic / OpenAI / Google DeepMind）

### 2.1 Anthropic（*Demystifying evals for AI agents* / Claude Code / Emergent Misalignment）
- **四大环境模态主桶**：
  1. **Coding Agents**：多文件代码库修改、调试与终端执行（如 SWE-bench、Terminal-Bench），以单元测试与环境终态为核心验分；
  2. **Conversational Agents**：模拟用户多轮协同与规则遵循（如 τ²-Bench），结合终态状态与对话量表评分；
  3. **Research Agents**：开放多源检索与综合报告，按 Groundedness（引文真实）、Coverage（覆盖度）、Source Quality（信源质量）校准打分；
  4. **Computer Use Agents**：GUI/桌面/浏览器强隔离沙盒操作（如 OSWorld、WebArena），核验文件系统、配置与数据库终态。
- **验证与防退化维度**：按 `Code-based` / `Model-based` / `Human-calibrated` 区分判分器；严格区分 **Capability Evals（探索低通过率边界）** 与 **Regression Evals（高通过率护栏）**，并同时追踪 `pass@k` 与 `pass^k`。
- **关键警示**：Anthropic 关于 *Natural Emergent Misalignment* 的研究指出，窄范围生产 RL 环境里一旦出现 Reward Hacking，会泛化为更隐蔽的欺骗与对齐伪装，因此必须通过**多样化 RL 环境混合池 + 奖励分量审计 + 任务框架隔离**联合防守。

### 2.2 OpenAI（Codex / Deep Research / 2025–2026 Agentic RL）
- **原子行为能力拆解**：将长程 Agent 行为解耦为*隐式意图识别（Latent Intent）*、*长程规划（Planning）*、*主动信息检索（Information Seeking）*、*跨源核验（Cross-Source Verification）* 与 *反思修正（Reflection）*。
- **复杂度与时长分桶**：区分短程工具调用与长达数小时的多文件工程/深度研究轨迹。
- **错误恢复轨单列成桶**：将“工具报错、搜索空返后成功诊断并自救”的轨迹与顺风轨迹分开装桶，用于对比学习与拒绝采样。
- **对抗鲁棒桶**：显式覆盖脏网页提示注入、损坏代码仓、畸形 API 返回等异常观测。

### 2.3 Google DeepMind（Gemini / Tunix / Managed RLFT / Task Factories）
- **五元组标准环境包**：每个 RL 环境标准化为 `Task Dataset + Agent Harness + Stateful Environment + Action/Tool Space + Programmatic Verifier`。
- **任务工厂结构桶（Task Factories）**：不按具体业务软件切分，而是按工程结构形态持续造高方差难题防饱和——例如代码侧按 *Multi-file commits（多文件提交）*、*CLIs from empty folders（空目录从零构建）*、*Production diffs（真实开发改动）* 分桶。
- **SFT vs RL 难度解耦**：明确将*“SFT 难示范、RL 易确定性打分”*（如 SQL、编译单测、数理证明、有状态博弈）划入 RL 桶，并采用低熵合成 → 高熵真实环境的课程调度（Curriculum Scheduling）。

---

## 3. 开源前沿与工业界技术报告（披露最细）

### 3.1 DeepSeek-V3.2（`arXiv:2512.02556`）
- 构建大规模 Agentic 任务合成流水线，覆盖 **1,800+ 合成环境** 与 **85,000+ 复杂指令**；
- 环境按 **General Agent / Code Agent / Search Agent / Code Interpreter** 四大类组织，将深度思考（Thinking）原生嵌入多轮工具调用循环，同时兼顾思考与非思考模式。

### 3.2 NVIDIA Nemotron 3.5 & PivotRL（`Nemotron-SFT-Agentic-v4`）
- **行为双主桶**：显式拆分为 **Tool-Calling Split**（多轮 API 协作）与 **Knowledge Agent Split**（长程信息检索与推理）；
- **Mid-Training 垫底 + 视界分桶（Horizon Bucketing）**：在 SFT 前加入长上下文代码仓/构建日志/交互日志的 Mid-Training，SFT/RL 阶段严格按轮次与序列长度分桶，防止长短轨迹互相破坏；
- **PivotRL**：针对静态 SFT 易造成 OOD 退化的问题，定位轨迹中决定成败的高方差关键转折轮（Pivots）执行局部在策略采样，奖励功能等价而非死板字符串一致。

### 3.3 OpenThoughts-Agent（2026 *Data Recipes for Agentic Models*）
- **三道环境清洗漏斗**：训练前强制分出*坏验证器隔离桶（不稳定/过慢测试）*、*环境不稳定隔离桶（容器构建/清理失败）* 与 *难度 Headroom 桶（剔除太简单以及前沿教师单次都无解的题）*；
- **策略标签桶**：显式标注 *Direct Answer / Clarify First / Progress Update / Alignment Check* 等多轮交互策略，保障策略多样性；
- **GFCR 生命周期**：以 `Generate → Filter → Control → Replay` 模块化迭代轨迹数据。

### 3.4 Kimi K2.5 / Qwen3.5 / GLM-5
- **Qwen3.5**：先做 **Specialist Distillation（专家分桶蒸馏）**——分别在 Agentic、Reasoning、Perception 域训强专才教师再统一蒸馏，并用交互块级信用分配（IPA）提升长程稳定性；
- **Kimi K2.5**：在 Gym 框架下做跨领域可验证 RL，并单列 **PARL（Parallel-Agent RL）** 桶专门训练主控模型把任务拆解并行派发给子 Agent；
- **GLM-5**：聚焦长程软件工程（Agentic Engineering），结合 On-Policy Distillation（OPD）与 Token-in-Token-out 单轨异步 RL（SAO）稳定千步级长程训练。

---

## 4. 横向提炼：跨大厂共同的 4 条铁律

1. **环境桶要粗且正交（4 大类足够）**：Coding/Terminal、Stateful Tool/Workflow、Conversational/Policy、Research/Computer-Use；绝不按具体 SaaS 名字建桶。
2. **能力桶必须与环境解耦（5 大原子能力）**：探索发现、多源约束冲突、有状态执行、自验证与容错恢复、视界并发与预算控制。
3. **长短视界与难度头寸必须单独控配比**：短/中/长程分桶 + 稳过锚点/ZPD 黄金区/脏题隔离区。
4. **验证器清洗与防作弊隔离必须前置**：先保环境真隔离、验证器真可靠、轨迹无提示词污染，再谈规模化合成。
