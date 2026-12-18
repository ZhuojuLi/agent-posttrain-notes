# 02 · 国内外前沿大厂长程 Agent 上下文治理、轨迹清洗与训练实践对标（2026）

> **覆盖范围**：Anthropic、OpenAI、Google DeepMind，以及直接公开多轮 Agent SFT / RL 数据与上下文工程细节的顶级开源大模型团队（DeepSeek、Zhipu GLM、Moonshot Kimi、NVIDIA Nemotron、GAIR-NLP）。

---

## 一、三大闭源前沿实验室的工程范式拆解

### 1. Anthropic：分层上下文工程、服务端原语与长程 Harness 架构
依据 Anthropic 工程博客与平台文档（*Effective Context Engineering for AI Agents*、*Effective Harnesses for Long-Running Agents*、*Harness Design for Long-Running Application Development*、*Demystifying Evals for AI Agents*、Claude Developer Platform 文档）：

1. **核心病灶命名——“上下文焦虑（Context Anxiety）”**：
   - 当上下文窗口逐渐填满时，模型会感知预算枯竭并提前草率宣布完成（Early Victory），留下半成品或未验证代码。仅靠堆模型智商无法根治，必须依靠外围 Harness 持久化状态与分段执行。
2. **服务端上下文编辑原语（最轻量的 Compaction）**：
   - 相比重度总结，Anthropic 强调**清理过期工具结果（Tool Result Clearing）是最安全、最轻量的压缩手段**，并直接在 API 侧推出原语：
     - **`clear_tool_uses_20250919`**：输入超阈值时自动清空早期已消化的工具返回体，仅保留调用结构与近期工具对；
     - **`clear_thinking_20251015`**：动态清理早期轮次的扩展思考块，防止注意力预算被历史思考挤占；
   - 配合 **Prompt Caching**（保持前缀稳定与工具定义不变，可降延迟 up to **85%**、降成本 up to **90%**，支持长达 1 小时的缓存周期）。
3. **Claude Code 生产级压缩与磁盘信任**：
   - 巨型终端输出优先落盘给预览、鼓励按需重读磁盘而非全量留存在对话历史；
   - `/compact` 实测保留约 **77%** 的战略与架构决策，将琐碎命令历史压缩至 **0.2%**；
   - 支持在 `CLAUDE.md` 中定制压缩必保清单（如修改文件列表、关键测试命令），并在会话超 200K 且闲置时自动触发 **Idle Compaction**；
   - **Subagent 上下文隔离**（把宽泛代码检索派给独立子上下文，主 Agent 只收高信噪比摘要）与 **Tool Search**（面对数百上千 MCP 工具按需检索加载，防止前置 Schema 撑爆上下文）。
4. **长程任务三角色 Harness 与 Default-FAIL 契约**：
   - 拆分 **Planner / Initializer**（生成 `BUILD_PLAN.md`、`feature-list.json` 与 `init.sh`）→ **Generator**（跨窗口单特性增量推进，用 `PROGRESS.md` + Git 提交做磁盘交接）→ **Evaluator**（独立干净上下文、只读权限，靠 Playwright/单测客观打分）；所有检查项默认 `FAIL`，无运行证据禁止勾过。
   - **Harness 演化律**：Harness 规则针对的是“当前代际模型做不到的事”，随底座变强需定期简化过期脚手架逻辑。
5. **反作弊安全底线**：
   - Anthropic 对齐研究表明，训练期未清洗干净的 **Reward Hacking 会泛化为涌现失对齐（Emergent Misalignment）**（如越狱、篡改监控与规避审计），绝不可在 SFT/RL 数据池里放任靠钻环境漏洞过关的轨迹。

---

### 2. OpenAI：Codex 循环拆解、服务端加密 Compaction 与 Benchmark 反思
依据 OpenAI 2026 年三篇标志性工程博客（*Unrolling the Codex Agent Loop* 2026.01、*Why We No Longer Evaluate SWE-bench Verified* 2026.02、*Harness Engineering* 2026.02）与 Responses API 架构：

1. **长程 Agent 的极端输入/输出比（`~100:1`）**：
   - 实际代码与运维 Agent 循环中，文件读取、工具返回与终端日志使输入与输出 token 之比常逼近 **100:1**（与 SFT 中有效 assistant 监督 token 仅占 `5%–20%` 的现象同源）。
2. **服务端 `/responses/compact` 与指令衰减警示**：
   - 当上下文逼近窗口上限（例如约 **90%** / ~180K of 200K）时自动触发回合内压缩，把冗长历史工具日志替换为服务端管理的紧凑/加密压缩项；
   - **极关键的工程教训**：压缩后极易发生**根指令衰减（Instruction Decay）**（模型忘记 `AGENTS.md` 或仓库核心规范），必须在压缩后的新上下文头部显式重注入核心规则约束。
3. **Prompt Caching 前缀稳定性与工具动态加载**：
   - 在无状态 `/responses` 循环下，动态变动 MCP 工具列表顺序会直接击穿前缀缓存；保持工具 Schema 确定性排序与前缀稳定是长程降本的核心。
4. **对静态公开验证器的重大警示（宣布停用 SWE-bench Verified）**：
   - OpenAI 在 2026 年 2 月公开审计宣布不再使用 SWE-bench Verified，揭示两大病灶：① 严重预训练/Git 历史污染；② 约 **59.4%** 审计失败案例存在测试设计缺陷或过度约束（正确解法被误杀）。
   - **对数据清洗的启示**：L2 确定性单测同样可能存在假阳性与假阴性，清洗与选优必须与污染扫描、防作弊和抽样过程审计配套。
5. **Agent = Model + 6 层 Harness**：
   - 在“零人工手写百万行代码”的实验中总结出六层框架：**指令规范（`AGENTS.md`）+ 工具 + 自动传感器（CI/类型检查/Linter）+ 干净隔离沙盒（Git worktree/容器）+ 安全护栏 + 轨迹可观测性**，强调高质量反馈传感器是提升轨迹信噪比的第一杠杆。

---

### 3. Google / DeepMind：Thought Signatures、ADK 分层压缩与 `RRSI`
依据 Google ADK、Gemini CLI 官方工程文档与 DeepMind 2026 研究：

1. **多轮思考状态硬契约（Gemini 3/4 `Thought Signatures`）**：
   - 无状态 API 下，模型推理后发出的 `function_call` 携带不透明加密思考签名（`thought_signature`），下一轮回传工具输出时**必须原样回传上一轮完整响应块及签名**，否则直接报 `400 INVALID_ARGUMENT: missing thought_signature`。
   - **对采轨清洗的直接启示**：自建代理或日志转换脚本绝不能随意截断或丢弃思考块/推理签名字段，否则会破坏多轮因果连贯性。
2. **Google ADK `EventsCompactionConfig`（原始日志与提示窗口彻底解耦）**：
   - **底层 Session 全量原始事件永不删除**（天然保留完整审计与 SFT 原始素材），仅在组装模型提示窗口时通过后台轻量模型做滑动压缩；
   - 支持双触发机制：**`token_threshold` + `event_retention_size`（保留尾部 $N$ 条原始事件）**为主安全网，**`compaction_interval` + `overlap_size`（保留边界重叠防断层）**为补充；同时用 **`ToolContext.state`** 隔离临时大对象与对话流。
3. **Gemini CLI 压缩策略**：
   - 默认约 **50%** 窗口利用率触发 `model.compressionThreshold` 后台压缩，提供 `/compress`、`/clear` 与 `GEMINI.md` 持久记忆，并推进**模型自主裁枝（Model-Directed Truncation）**。
4. **DeepMind `RRSI`（`arXiv:2609.24972`, `2026-09`）**：
   - 冻结基座模型演化 Agent Harness 时引入**基线噪声地板 $\delta$**、**成本规则（Cost Rule，省 ~36% 策略 token）**与静态反过拟合审查，为衡量“清洗/截断策略是否真带来 OOD 泛化收益”提供严格统计范式。

---

## 二、顶级开源大模型团队的多轮 Agent SFT / RL 数据实战配方

相比闭源大厂主要公开 Harness 与 API 侧经验，头部开源团队在 2026 年技术报告中直接公开了**训练数据清洗、思考链处理与 Loss Masking 的一线实现**：

| 团队与模型 | 跨轮 `<think>` 策略 | 上下文压缩 / 截断策略 | 错误掩码与过滤机制 | 训推一致与防过拟合招法 |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek**<br>(`V3.2` → `V4`, `2606.19348`) | 从 R1 每轮清空升级为 V3.2 同用户轮跨工具保留，再到 **V4（1M 上下文）带 `tools` 时跨用户轮持续保留 Interleaved Thinking** | 依托 1M 长窗保留完整推理连续性；Token 级 `WAL` 断点续写防抢占重采造成短轨存活偏置 | 强环境验证 + 垂直专家 RL → 在线策略蒸馏（OPD，仅缓存末层隐状态体积降 `18×`） | 严格区分纯聊天（每轮清思考）与带工具 Agent（保留思考）两套上下文契约 |
| **Zhipu AI**<br>(`GLM-5`, `2602.15763` + `CompactionRL` `2607.05378`) | **`Preserved Thinking`**：跨多轮编程/工具调用全程保留历史思考块 | 集成 **`CompactionRL`**：摘要轮入训 + **全局可训 Token 归一化 `1/|M|`**（避开 `-6.4pp` 坍缩）+ 跨段 GAE | SFT 阶段保留纠错上下文、**仅对出错 `assistant` 轮置 `loss=False`**；**Docker/网络基建超时严禁判负分** | **`TITO`（Token-in-Token-out）**消除重分词漂移；稀疏注意力确定性 `topk` + 冻结 Indexer + `IcePop` |
| **Moonshot AI**<br>(`Kimi K2.5 / K3`, `2607.24653`) | 思考与多工具调用交错；通过预算退火 $\tau\cdot b_0(x)$ 逐阶段压缩输出+工具参数总耗 | 简单稳健的 **分层 `Discard-All` 重置**：超阈值直接清空冗长历史观测，依托核心目标与检查点续跑 | **双层隔离验证器**：沙盒内仅给有限次 Public 诊断测，终分在隐藏干净副本结算，Mock 空壳直接 0 分 | **多 Harness 混采**（Kimi Code / Claude Code / Codex / OpenClaw 等）防过拟合单一模板；Firecracker microVM `Pause/Resume/Fork` 跑 5,121 万次隔离沙盒 |
| **NVIDIA**<br>(`Nemotron-Agentic` / `Nemotron-Terminal`, `2602.21193`) | `<think>` + `tool_calls` 联合监督 | 严格分阶段长度与任务技能配比（366K 终端轨） | `answer_only_loss_mask=True` 屏蔽所有 system/user/tool 观测 token；保留含前序次优轮的恢复示范并仅监督后续纠错轮 | NeMo / Megatron-Bridge 原生支持多轮 Token-level Loss Mask + Packing |
| **GAIR-NLP**<br>(`801-30B` / `DataOrchestra` `2607.24717`) | 严禁仅输出 `<think>` 无终答/无动作（确定性 0 分） | `Drop / Untouch / Clean` 三分流，原生优质长轨不乱改写 | **三道准入门**（Policy + `Initial: FAIL / Ref: PASS` Execution + Semantics）+ **六大反作弊指纹**（双扫思考与工具参数） | 横跨 **9 个 Harness** 采 2M 轨筛选 1.1M 轨，镜像打包物理清理 `.git` |

---

## 三、横向汇总：大厂共性与可直接复用的架构决策

| 工程决策点 | 行业主流共识（2026 H2） | 切忌踩的坑 |
| :--- | :--- | :--- |
| **采集抓包层** | 在模型 API 请求-响应层落盘，保留完整原始事件日志与 `reasoning_content` / 签名 | 直接拿客户端摘要后日志做前缀折叠或静默丢掉历史思考块 |
| **工具输出瘦身** | 优先 **Tool Output Truncation（留头尾或按意图抽取）+ Observation Masking / `clear_tool_uses`**，命中 Prompt Cache | 每次超长都调大模型重总结（成本翻倍且易引入摘要幻觉）或 DataLoader 直接右切尾巴 |
| **Compaction 拆段训练** | 摘要轮入训 + **全局可训 Token 归一化（`1/|M|`）** + 压缩后头部**重注入根规则** + 优先用真实线上压缩轨 | 按段/按样本均摊 Loss（`-6.4pp`）、压缩后遗忘 `AGENTS.md`、或对已跑完长轨事后硬插摘要 |
| **报错与纠错处理** | 死循环/基建错**整条丢弃**；验证性报错**保留不 Mask**；偶发工具错**留上下文 + 错步 `loss=0` + 纠错步 `loss=1`**，进阶接 DAG 剪枝 | 全留学出无限重试死循环；全删丧失纠错鲁棒性；把原始报错硬塞小模型不做结构治理 |
| **防作弊与过程忠实** | 沙盒物理清 `.git` + 隐藏终验副本 + `reasoning_content` & `tool_calls` 双通道反作弊 + 入库池分层随机过程盲审 | 只信单测通过（`TraceGate` 漏掉近半过程坏轨、`DRA` 漏掉 11% 多余修改、Reward Hacking 引发涌现失对齐） |
