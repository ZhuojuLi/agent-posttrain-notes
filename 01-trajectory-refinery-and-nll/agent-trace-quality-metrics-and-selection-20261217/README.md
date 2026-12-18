# 多轮 Agent SFT 数据质量度量与高杠杆精选工程手册（50K → 10K / 20K 实战蓝图）

> **面向读者**：刚完成 ~50K 源轨迹（`49,572` Train 源 / `77,288` 个 64K 窗口，总计 `~3.437B` Qwen3.8 tokens）卫生与去污清洗、此前未系统学过 NLL/PPL 指标体系，希望结合团队参考脚本的本地实测代码与 2025–2026 下半年（H2）前沿 SOTA，为 **`Qwen3.8-Flash-Next`** 打造一套**算力精明、可立刻落地、有硬实证背书**的 `50K → 10K/20K` 黄金子集筛选方案的后训练工程师。  
> **公开整理版**：`2026-12-17`（环境路径、内部端点与私有分片代号已按 [PROVENANCE.md](../../PROVENANCE.md) 泛化脱敏）｜**合规声明**：所有引用文献、本地代码与磁盘实测均经独立三轮核验；全程严格只读、零凭据/密钥输出、严守 Holdout 隔离与顶层三字段交付契约 `["uuid", "messages", "tools"]`。

---

## 专题分册与独立核验导航

| 序号 | 分册文档 | 核心内容 | 核验状态 |
| :---: | :--- | :--- | :---: |
| **总纲** | [**`README.md`（本文）**](README.md) | 零基础直觉讲义、本地磁盘实证铁证、大厂与 2026 H2 精粹、四层 `50K → 10K/20K` 落地方案与消融验证设计 | **ALL PASS** |
| **01** | [**`01_metrics_foundations.md`**](01_metrics_foundations.md) | 基础与进阶指标完整数学推导：NLL/PPL、IFD/Observation PMI、Token 熵与 $2\times 2$ 矩阵、层级与字段聚合、双视角 $\Delta_{\text{CoT}}$、RHO-Loss/Excess Loss、EL2N/LESS 算力真相、零成本行为指标与 $\mathbb{D}^2$ 核心集 | **PASS** |
| **02** | [**`02_frontier_2026_survey.md`**](02_frontier_2026_survey.md) | 2025–2026 H2 前沿实验室（Qwen / DeepSeek / Kimi / Seed / GLM / NVIDIA / Anthropic·OpenAI·DeepMind）与 55+ 篇核验文献全景调研（含 TQS、HES、SFTProbe、FPRT、AES、TACA、SWE-Critix、The Format is the Filter 等 18 行矩阵） | **PASS** |
| **03** | [**`03_empirical_nll_ppl_forensics_and_compute.md`**](03_empirical_nll_ppl_forensics_and_compute.md) | 参考管线源码剖析 + `99,631` 科学 PPL（`Spearman=-0.7071`）与 `7,728` SWE 步级 NLL（`Spearman=-0.4549`、报错轮 `+12.4%`、`10.1×` 格式稀释）磁盘复现 + 9 语料异质性与 `TP=8` 精确算力账 | **PASS** |
| **04** | [**`04_verification_audit.md`**](04_verification_audit.md) | 独立核验员三轮终审台账：30 篇核心 arXiv 一手复核、数学推导与磁盘数值复现、拦截并闭环修正 5 项阻断误差、5 条跨报告统一裁决规则与零凭据安全审计 | **终审签发** |

---

## 执行摘要（1 分钟看懂）

当前我方 9-Corpus 64K 交付包已完成去污、协议与事务完整性清洗，但 `ledger.json` (L17-L29) 明确显示全部 `78,383` 段的语义质量状态均为 `"UNKNOWN"`。要从 5 万条源轨迹压榨出收益最高的 1–2 万条，必须先避开两个最昂贵的直觉陷阱：

1. **为什么不能直接拿顶级闭源 AI（Frontier LLM-as-a-Judge）全量扫 5 万条？**
   - **算力与账单黑洞**：`49,572` 源轨迹（`77,288` 窗口）合计 **`3.437B` 输入 tokens**。哪怕不计生成开销，全量送外部 Frontier API 也是十亿级 token 账单，且 64K 超长轨迹极易触发裁判注意力衰减；更糟的是，其中相当比例是「`Qwen3.8-Flash-Next` 早就会的简单题」或「纯 CPU 几分钟就能抓出的死循环/复读废轨」。
   - **裁判格式本身会失效**：2026-10 实证研究 *The Format is the Filter*（[`arXiv:2610.17158`](https://arxiv.org/abs/2610.17158)）证实，用二元打分会令 **`77%–78%`** 的样本在顶分平局（Top-K 退化为随机抽签），无锚点 `0–100` 打分有效分辨率塌缩到仅 **`7–12` 档**。Frontier Judge 只能以**多维 Rubric / 成对排序（Pairwise）**窄口投放在最有价值的 **1.5K–3K 争议/标定带**。
2. **为什么也不能直接拿目标模型原始 PPL / NLL 排 Top 20%？**
   - **本地磁盘铁证一（短答垄断）**：我们对团队参考管线 用 `Qwen3.8-Flash-Next` 跑出的 `99,631` 条科学问答 PPL 做全量验算，发现长度与 PPL 呈极端负相关 **`Spearman(answer_tokens, ppl) = -0.7071`**——仅占全库 `9.65%` 的超短答（`<=16 tok`）有 `92.63%` 涌入 Top 50%，并垄断了 Top 1% 的 **`99.90%`**（`996/997`），而 `83.07%` 的完整长推导详答被错杀！
   - **本地磁盘铁证二（报错轮虚高、恢复轮更低）**：我们对 参考脚本 用 `Qwen3.8-27B` 跑出的 `7,728` 条 SWE 轨迹（前 1,000 条 / `83,769` 步）做实测，发现轨迹 NLL 与步数强负相关 **`Spearman(num_steps, token_mean_nll) = -0.4549`**；引发工具报错的错误轮 NLL 比正常轮高 **`+12.4%`**（`0.3093` vs `0.2753`），而紧随报错后的黄金恢复轮 NLL 反而更低（`0.2623` vs `0.2796`）。裸取高 NLL 会精准收割**短轨迹 + 报错垃圾 + 随机哈希/OOD 噪声**！
   - **本地磁盘铁证三（格式稀释与 CoT 盲区）**：SWE 轨迹中 XML `tool_format` 占 `20.83%` token 但平均 NLL 仅 `0.0300`，而承载决策的 `tool_args` 达 `0.3039`（**`10.1×`**）；同时我方 9-Corpus 中 `reasoning_content` 占 assistant 字符的 **`38.0%–86.7%`**，清空思考会直接盲视主干，保留思考又会引发动作 NLL 塌缩——必须用**双路 Prefill + 排除 `loss_scale=0.0` + 强弱对照 Excess Loss** 破解。

### 四层算力精明漏斗全景图（50K 源 / 77K 窗口 → 10K / 20K 黄金交付集）

```mermaid
flowchart TD
    S0["输入：49,572 Train 源轨迹 / 77,288 个 64K 窗口 (约 3.437B tokens)"]
    T0["Tier 0 纯 CPU 结构与行为漏斗 (分钟级, 0 GPU, $0)：TQS 结构收敛 + Nemotron 7 反模式 + error-retry rate + 轻量 rep_4/rep_8；显式保护实质 loss_scale=2.0 低重试恢复配额"]
    T1A["Tier 1a 本地 Prefill Pass 1 全量保留思考 (77.3K 窗, 3.437B tok)：Qwen3.8-Flash-Next (TP=8 on vllm-0.32.0-tp8, 3x8xH100 约 4.0-8.0h, $0) 提取 6 区域 NLL (排除 loss_scale=0.0) + 双域 HES"]
    T1B["Tier 1b 分层双保险 (约 25K-35K 候选)：Pass 2 清思考 Prefill (+1.1-2.3h) 算无剧透动作 NLL 与 Delta_think + Qwen3.8-27B (+1.5-2.5h) 算 Excess Loss + 分片长度残差化"]
    Q1["淘汰或缩减：象限 I 已掌握冗余 (仅留 10%-15% 锚点) + 双高不可约噪声 / IFD 大于 1 / Delta_think 小于 0"]
    T2["Tier 2 多视角 D2 核心集与难度金字塔 (纯 CPU, 分钟级)：Prompt + 语言/库/AST + 工具骨架；15%-20% 锚点 / 55%-65% ZPD / 15%-25% 挑战 (单仓 ≤ 2%, TV 小于 0.05)"]
    T3A["Tier 3a 本地 $0 边界复核 (8K-12K 灰区)：Qwen3.8-Flash-Next (参考 SWE-Critix) 紧凑摘要多维 Rubric 初筛 + 同桶替补回补"]
    T3B["Tier 3b 定向高精 Judge (仅 1.5K-3K, 省 90%+ API 费)：强模型推理池 强模型对象限 III 自信冲突终裁 + 终选集分层标定 (5 维 Rubric / Pairwise，禁用二元与 0-100)"]
    OUT["输出：10K / 20K 黄金 SFT 交付包 (源轨迹原子导出，严格三字段 uuid/messages/tools + 指标与 SHA256 sidecar)"]

    S0 --> T0
    T0 --> T1A
    T1A --> T1B
    T1B --> Q1
    T1B --> T2
    T2 --> T3A
    T3A --> T3B
    T3B --> OUT
```

---

## 第一部分：后训练核心指标从零到一通透讲义

### 1.1 NLL 与 PPL：给工程师的物理直觉、手感表与 Prefill vs Rollout

自回归 LLM 在每个位置 $t$ 看到全部前文 $c_{<t}=(x, y_{<t})$ 后，在词表 $\mathcal{V}$（注意：Qwen3 约 $151\text{K}$，而我方真实目标模型 **`Qwen3.8-Flash-Next` 实测词表为 $|\mathcal{V}| = 248{,}320$**）上输出概率分布 $p_\theta(\cdot \mid c_{<t})$，然后看**教师轨迹实际写下的 token $y_t$** 被自己赋了多少概率 $p_\theta(y_t \mid c_{<t})$：

1. **Token 级负对数似然（Token NLL / Surprisal，惊奇度）**：
   $$\ell_t = -\ln p_\theta(y_t \mid x, y_{<t}) \in [0, +\infty)$$
   PyTorch 交叉熵与 vLLM/SGLang 返回的 `logprob` 均以自然对数 $\ln$ 为底（单位 **nats**；换算 **bits** 除以 $\ln 2 \approx 0.6931$）。它衡量「模型看到教师写下 $y_t$ 有多吃惊」：$p\to 1 \Rightarrow \ell_t\to 0$，$p\to 0 \Rightarrow \ell_t\to +\infty$。
2. **序列级平均 NLL（Cross-Entropy Loss）**：只对损失掩码 $m_t=1$ 的监督 assistant 区域求均值（标准等权 SFT 的 `train/loss` 即为此值）：
   $$\text{NLL}_\theta(y \mid x) = \frac{1}{|M|} \sum_{t: m_t=1} \ell_t, \qquad |M| = \sum_{t=1}^{T} m_t$$
3. **困惑度（Perplexity, PPL）**：
   $$\text{PPL}_\theta(y \mid x) = \exp\bigl(\text{NLL}_\theta(y \mid x)\bigr) = \left(\prod_{t: m_t=1} p_\theta(y_t \mid x, y_{<t})\right)^{-\frac{1}{|M|}} \in [1, +\infty)$$
   **物理直觉（等效均匀分支因子）**：$\text{PPL}=4.0$ 意味着模型预测这段文本时，平均每个 token **等价于在 4 个等概率候选词里抓阄**（猜对率 $25\%$）；$\text{PPL}=1.05$ 则是近乎倒背如流。

> **统计铁律**：NLL 线性可加，PPL 指数爆炸（NLL 从 $2 \to 5$ 只增 $3$，PPL 却从 $7.4 \to 148.4$）。**一切均值、分位数、相减、分桶必须在 NLL 空间完成，最后给人类看直觉时再取 $\exp$ 转 PPL**；绝不可对各步 PPL 取算术平均！

#### 工程师必背：NLL / PPL 数值手感速查表

| NLL (nats) | 单步等效概率 $p = e^{-\text{NLL}}$ | PPL $= e^{\text{NLL}}$（等效几选一） | 在多轮 Agent / Code 轨迹中的典型对应 |
| :---: | :---: | :---: | :--- |
| **0.05** | **95.1%** | **1.05** | 倒背如流：XML/JSON 骨架符号、固定 boilerplate、常见 `import` |
| **0.10** | **90.5%** | **1.11** | 极度熟练：常规语法补全、模型早已掌握的简单题（**冗余主产区**） |
| **0.30** | **74.1%** | **1.35** | 熟练略有自由度：常规 bash 参数、顺滑推理衔接（长 SWE 轨迹 `tool_args` 均值附近） |
| **0.50** | **60.7%** | **1.65** | 轻度犹豫：中等难度轨迹整体均值常落此处（局部关键步有高峰） |
| **1.00** | **36.8%** | **2.72** | 明确分叉（~3 选 1）：决定排查方向、选择关键工具参数 |
| **1.50** | **22.3%** | **4.48** | 显著困难（~4–5 选 1）：生疏库 API、复杂竞态/根因定位、非平凡算法转折 |
| **2.30** | **10.0%** | **10.0** | 10 选 1 高度意外：核心洞察转折，或开始出现风格/协议分歧 |
| **3.00** | **4.98%** | **20.1** | **`<5%` 警报线**（参考脚本默认 `high_nll_threshold=3.0`）：强烈意外异常点 |
| **5.00** | **0.67%** | **148.4** | 极度意外：大概率是随机哈希/UUID/私密路径、协议 OOD、错误动作或错标 |
| **10.00** | **0.0045%** | **22,026** | 几乎零概率：乱码、tokenizer 边界断裂、上下文污染或严重逻辑错乱 |

#### Teacher-Forcing Prefill vs Autoregressive Rollout

| 维度 | Teacher-Forcing Prefill（零生成单次前向） | Autoregressive Rollout（自回归闭环生成） |
| :--- | :--- | :--- |
| **执行方式** | 将完整历史+教师轨迹一次送入，利用因果掩码**并行一次前向**算出全部 token 的 `prompt_logprobs`（`max_tokens=1`） | 从初始问题逐 token 串行解码，每轮调真实沙盒/工具拿反馈再续写 |
| **硬件瓶颈与成本** | **Compute-bound**，Tensor Core 满载；**$1\times$ 基准成本**（77K 64K 窗口 3 节点小时级全扫完） | **Memory-bandwidth-bound** + 沙盒阻塞；**$20\times\text{–}100\times$ 成本**（`Pass@4` 再乘 $4\times$），且静态语料无沙盒 |
| **能测什么 / 盲区** | **全量一筛低成本雷达**：测给定路径每步惊奇度与熵；盲区是条件在教师正确前缀上，看不到自回归**暴露偏差（Exposure Bias）** | **精密显微镜**：测独立闭环真实 `Pass@k` 与跑偏雪崩；但在小答案空间仍需防盲猜假阳 |

---

### 1.2 条件 PPL vs 无条件 PPL 与 IFD（Instruction-Following Difficulty）

如果一条回复里充满生僻私有路径（`/srv/acme_v4/k8s_9f3a.yaml`），即使不给问题 $Q$，这段文本自身也极难预测（无条件 $\text{PPL}(A)=18$）；给了 $Q$ 后降到 $3.0$。另一条回复是流畅 Python 代码（$\text{PPL}(A)=2.5$），但结合报错日志推导出该补丁很难（$\text{PPL}(A\mid Q)=2.2$）。裸排条件 PPL 会把“长得怪的简单题”排在“真难题”前面。

**Cherry LLM**（Li et al., NAACL 2024, [`arXiv:2308.12032`](https://arxiv.org/abs/2308.12032)）提出 **IFD** 剔除文本固有怪异度，**Superfiltering**（ACL 2024, [`arXiv:2402.00530`](https://arxiv.org/abs/2402.00530)）进一步证明大小模型在 IFD 排序上具强一致性。IFD 有两种常见写法：
1. **Loss 比值形式（Cherry LLM 原论文）**：$\text{IFD}_{\text{loss}}(Q,A) = \dfrac{\text{NLL}_\theta(A\mid Q)}{\text{NLL}_\theta(A)}$
2. **PPL 比值形式（与逐 token 负点互信息等价）**：$\text{IFD}_{\text{ppl}}(Q,A) = \dfrac{\text{PPL}_\theta(A\mid Q)}{\text{PPL}_\theta(A)} = \exp\bigl(\text{NLL}_\theta(A\mid Q)-\text{NLL}_\theta(A)\bigr) = \exp\left(-\dfrac{1}{N}\text{PMI}_\theta(Q;A)\right)$

> **严密提醒（两者排序不等价！）**：$\text{IFD}_{\text{loss}}$ 与 $\text{IFD}_{\text{ppl}}$ **仅共享同一条错配红线 $\text{IFD}=1.0$**（$a/b > 1 \iff e^{a-b} > 1 \iff a > b$），但样本排序并不单调等价——例如 $(s_{\text{cond}}, s_{\text{direct}})=(0.4, 0.5)$ 与 $(2.0, 2.5)$ 的 $\text{IFD}_{\text{loss}}$ 均为 $0.80$，但 $\text{IFD}_{\text{ppl}}$ 分别为 $0.905$ 与 $0.607$。工程落地须全池固定同一种定义。

- **三区间判读**：低 IFD（如 `<0.3`）= 给指令就能轻松套出（太简单/复述，裁剪）；中高 IFD（`0.5–0.95`）= 指令确实帮忙但仍难推演（高价值候选）；**$\text{IFD} > 1.0$（警报红线）** = 给了指令反而更难预测答案（条件互信息为负，指向答非所问/错标/幻觉，直接隔离）。
- **多轮 Agent 改造**：绝不能把全部 assistant 轮拼在一起算无条件 $\text{PPL}(A)$（剥离工具观察 $o_{k-1}$ 会令所有正常动作失真暴涨）。应推广为单步对比与**观察信息增益（Observation PMI）**：
  $$\Delta_{\text{obs}}(k) = \text{NLL}_\theta(a_k \mid h_{<k}) - \text{NLL}_\theta(a_k \mid h_{<k}, o_{k-1})$$
  若 $\Delta_{\text{obs}}(k) \le 0$，说明新工具输出对下一步毫无帮助，常对应无效废步或无视报错的盲目发散。

---

### 1.3 Token 熵 $H(p_t)$、80/20 分叉法则与 NLL × Entropy 四象限矩阵

NLL 只盯着标准答案 $y_t$ 一根柱子，不知道其余 24.8 万个词怎么分布。同样 $\ell_t=3.0$（$p=5\%$），**“20 个候选均匀犹豫各 5%”** 与 **“模型 94% 笃定另一个动作、强烈反对教师”** 含义截然相反！这就需要不依赖标签的 **Token 香农熵**：
$$H(p_t) = -\sum_{v \in \mathcal{V}} p_t(v)\ln p_t(v) \in [0, \ln |\mathcal{V}|]$$
$H=0$ 表示 100% 押注单 token；$H=\ln K$ 等价于 $K$ 选 1 均匀犹豫。**工程注意**：不要经 HTTP 传 `top_logprobs=20`（会低估平坦分布且把 3.44B tokens 膨胀成数百 GB JSON），应在本地服务端 softmax 后直接规约输出全词表标量 $H(p_t)$。

**80/20 分叉法则**：Wang et al.（2025，清华 & 阿里 Qwen 团队，*Beyond the 80/20 Rule*）发现推理轨迹中约 **80%** 是低熵机械填空 token，真正决定思路转向的是约 **20% 的高熵分叉 token（Forking Tokens）**；RLVR 仅更新这 20% 即可在大模型上超越全量更新。对 SFT 选样同样适用：**轨迹含金量不看长度，看高熵分叉点上示范的质量**。

#### Surprisal（NLL）× Entropy（$H$）的 $2\times 2$ 黄金诊断矩阵

| | **低熵 Low $H(p_t)$（模型很自信）** | **高熵 High $H(p_t)$（模型犹豫 / 策略分叉点）** |
| :--- | :--- | :--- |
| **低 NLL**<br>（与教师一致） | **【象限 I：已掌握 / 高度冗余】**<br>胸有成竹且与教师一致（$H<0.2, \ell<0.2$）。<br>**处置**：**大比例裁剪**，仅留 10%–15% 规范锚点稳分布，绝不花 Judge 费。 | **【象限 II：弱自信命中】**<br>模型在几条路间摇摆（如 0.38 vs 0.35），教师与 Top-1 吻合。<br>**处置**：**中高价值**，加固决策边界、降低推理方差。 |
| **高 NLL**<br>（与教师分歧大） | **【象限 III：自信冲突 — 高危双刃剑！】**<br>模型 92% 押注别的动作，教师只占 1%。必分裂为两极：① **错标/错误步/格式 OOD**；② **反直觉黄金纠偏**（推翻模型顽固错误先验）。<br>**处置**：**严禁盲选或全删！** 先用 Excess Loss 劈开，剩余少量核心灰区**优先交 Frontier Judge 仲裁**。 | **【象限 IV：真正能力盲区 / ZPD 黄金区】**<br>模型“自知不知道”（分布平坦），教师给出清晰可验证前进路径。<br>**处置**：**最高 SFT 边际收益区！** 结构健康且非不可约噪声时，作为 10K–20K 子集绝对主力入选。 |

> **带低熵门控的自信冲突度（精准锁定象限 III）**：
> $$\text{Conflict}_t = \max\bigl(0,\ \ell_t - H(p_t)\bigr), \qquad \text{Quadrant-III Gate}:\ H(p_t) < \tau_H \ \land\ \text{Conflict}_t > \tau_c$$
> 均匀犹豫时 $\ell_t = H(p_t) \Rightarrow \text{Conflict}_t = 0$。**必须叠加上界门控 $H(p_t) < \tau_H$（如 $\tau_H \approx 0.5$）**——否则在高熵平坦分布（如 $H=2.0$）遇到极远尾生僻词（$p=10^{-4}, \ell_t\approx 9.2$）时 $\ell_t - H(p_t)$ 同样很高，加上低熵门控才能严格劈开「自信冲突」与「高熵远尾异常」。

---

### 1.4 多轮轨迹层级聚合、四字段解剖与保留/清空 `<think>` 双视角

1. **均值稀释算例**：一条 20 轮、12,000 监督 token 的黄金 SWE 轨迹，若 95%（11,400 tok）为常规读写与模板（$\text{NLL}=0.12$），仅 5%（600 tok）是决定成败的 3 个关键根因/补丁步（$\text{NLL}=2.80$），全局均值被摊薄至：
   $$\overline{\text{NLL}}_{\text{traj}} = \frac{11400\times 0.12 + 600\times 2.80}{12000} = \mathbf{0.254}$$
   反而不如一条 1,000 token 均值 `0.30` 的水轨迹！改看 **Top-5% Token NLL (`2.80`)**、**Top-10% Token NLL（平坦背景 `1.46`，次高尾 `0.30` 时约 `~1.55`）**、**Step p90/Top-20% 步均值**与 **High-Entropy Token NLL**，差距瞬间拉开数倍。
2. **四字段解剖（必须按 token 偏移无重叠切分）**：
   - `reasoning_content`（`<think>`，常占 50%–87%）：测推演陌生度，但极度敏感于教师文风；
   - `tool_name`（1–5 tok/轮）：策略含金量密度最高，在整轮均值中几乎隐身，须单独统计；
   - `tool_arguments`：最硬核可执行技能载荷，但内部混杂高确定性 JSON/XML 壳与不可压缩哈希，必须剥离 `tool_format`；
   - `content`：最终总结，单独过高常提示输出格式/语言风格 OOD。
3. **【核心分水岭】保留 `<think>` vs 清空 `<think>` 测的是两件完全不同的事**：
   - **模式 A：保留 `<think>`（Reasoning-Conditioned）** $\text{NLL}_{\text{with-think}}(a_k) = \text{NLL}_\theta(a_k \mid Q, h_{<k}^{\text{with }r}, r_k)$。因当轮 `<think>` 已剧透了要改哪个文件、敲哪条命令，动作 NLL 会发生**思考链条件塌缩（Collapse）**跌至 `0.05–0.15`，**不能**直接当动作难度用；但它是绝佳的**逻辑一致排雷器**（给了完整思考、动作仍高 NLL = 想做自相矛盾）和 **思考域 HES 采集通道**。
   - **模式 B：清空 `<think>`（Reasoning-Masked）** $\text{NLL}_{\text{no-think}}(a_k) = \text{NLL}_\theta(a_k \mid Q, a_{<k}, o_{<k})$。去掉剧透，直测“仅凭历史环境交互预测下一步动作”的真实策略难度，且天然**跨教师文风公平**。
   - **双视角差分——思考链功能增益（$\Delta_{\text{think}}$ / $\Delta_{\text{CoT}}$）**：
     $$\Delta_{\text{think}}(a_k) = \text{NLL}_{\text{no-think}}(a_k) - \text{NLL}_{\text{with-think}}(a_k)$$
     $\Delta_{\text{think}} \gg 0$ = 思考实打实降低了行动不确定性（真金 CoT）；$\approx 0$ 且双低 = 过度思考水字数；**$\Delta_{\text{think}} < 0$** = 思考反而把正确动作带偏（有害/幻觉 CoT，直接淘汰）。

---

### 1.5 倒 U 型 ZPD 曲线、Excess Loss（RHO-Loss / Rho-1）与 LESS/EL2N 算力真相

1. **为什么无脑取 Top-PPL 必翻车？** 数据边际收益与原始 NLL 呈经典**倒 U 型（Goldilocks / ZPD）曲线**：

```text
  SFT 边际能力增益
       ▲
       │              ╭───────╮
       │            ╭─╯  ZPD  ╰─╮   ← 黄金学习带：目标模型尚未掌握、
       │          ╭─╯  黄金区间  ╰─╮    但具备先验基础且信号干净可学
       │        ╭─╯               ╰──╮
       │     ╭──╯                    ╰───╮
       │ ────╯                           ╰───────► 负增益 / 破坏分布！
       └────┴────────────────────────┴───────────► 原始 NLL / PPL
         低 NLL (<0.15)          中高 NLL      极高 NLL 尾 (Top 5%-10%)
       [已掌握冗余区]          [可学习难题区]    [错标/报错轮/OOD格式/哈希/黑箱跳跃]
```

   Sorscher et al.（NeurIPS 2022, *Beyond Neural Scaling Laws*）亦从解析理论上证明数据裁剪存在相变：有噪场景下盲目保留最难/离群样本会显著恶化泛化误差。原始 NLL 把「可学黄金难题」与「不可约噪声」死死粘在一起，必须引入**可学习性（Learnability）**维度将其劈开。

2. **破局核心：双模型 Excess Loss（RHO-Loss & Rho-1）**：引入同家族更强参考模型（或池外 2K–3K 黄金样本轻 LoRA 模型）$\theta_{\text{ref}}$，用超额损失代替绝对损失（Mindermann et al., ICML 2022 [`arXiv:2206.02016`](https://arxiv.org/abs/2206.02016)；Lin et al., NeurIPS 2024 [`arXiv:2404.07965`](https://arxiv.org/abs/2404.07965)）：
   $$\text{ExcessLoss}_t = \ell_{\theta_{\text{target}}}(y_t \mid x, y_{<t}) - \ell_{\theta_{\text{ref}}}(y_t \mid x, y_{<t})$$

   | 目标模型 $\mathcal{L}_{\text{target}}$ | 参考强模型 $\mathcal{L}_{\text{ref}}$ | Excess Loss ($\Delta$) | 物理本质 | 选样处置 |
   | :---: | :---: | :---: | :--- | :--- |
   | 低 | 低 | $\approx 0$ | 大家都已掌握（语法/简单题） | 大幅裁剪，仅留少量锚点 |
   | **高** | **低** | **显著为正（$\Delta \gg 0$）** | **可学黄金难题！** 强模型认为顺理成章，唯独目标模型不会 | **最高优先级入选！** |
   | 高 | 高 | $\approx 0$ 或微弱 | **不可约噪声 / 错解 / 随机哈希 / 怪格式**（连强模型都懵） | **坚决剔除或隔离** |
   | 低 | 高 | 显著为负（$\Delta < 0$） | 目标模型专属记忆样本，或与参考模型风格/领域分布不一致 | 核查泄漏或风格偏差 |

   - *跨家族词表对齐*：若 $\theta_{\text{ref}}$ 词表与目标模型不同，严禁直接相减 token NLL，必须换算为与切词无关的**每字节比特数（BPB）**按轮/字段相减：$\text{BPB}_\theta(u\mid c) = \frac{\sum_{t\in u}\ell_{\theta,t}}{\text{bytes}(u)\cdot\ln 2}$。

3. **梯度/影响力方法（EL2N / LESS）在 50K 64K 长轨迹上的性价比真相**：
   - **EL2N**（Paul et al., NeurIPS 2021）：单 token 展开为 $\|p_t - e_{y_t}\|_2 = \sqrt{1 - 2p_t(y_t) + \sum_v p_t(v)^2}$。当模型极度自信选错（象限 III 错标，$p_t(y_t)=0, p_t(v^*)=1$）时取**全局最大值 $\sqrt{2}\approx 1.414$**，而高熵均匀犹豫时仅 $<1.0$——数学上严格证明 **EL2N 对脏标注高度敏感**，不适合有噪 Agent 轨迹！
   - **LESS**（Xia et al., ICML 2024, [`arXiv:2402.04333`](https://arxiv.org/abs/2402.04333)）：通过短暂 LoRA warmup 保存 $T$ 个 checkpoint，对候选训练样本 $z$ 取 Adam 预条件更新方向 $\tilde{\Gamma}(z, \theta_t)=P\,\Gamma(z;\theta_t)$，对验证样本 $z'$ 取**原始 SGD LoRA 梯度** $\tilde{\nabla}\mathcal{L}(z', \theta_t)=P\,\nabla_{\theta_{\text{LoRA}}}\mathcal{L}(z';\theta_t)$，按阶段平均学习率 $\bar{\eta}_t$ 加权累加余弦相似度：
     $$\text{Score}_{\text{LESS}}(z) = \max_{z' \in \mathcal{D}_{\text{val}}} \sum_{t=1}^{T} \bar{\eta}_t \, \cos\bigl(\tilde{\nabla}\mathcal{L}(z', \theta_t),\ \tilde{\Gamma}(z, \theta_t)\bigr)$$

   | 方法 | 50K 64K 全量相对算力 | 额外前置条件 | 抗噪声能力 | 50K → 10K–20K 综合 ROI 结论 |
   | :--- | :---: | :--- | :---: | :--- |
   | **纯 CPU 结构与行为特征（Tier 0）** | **~0 GPU**（分钟级） | 无 | 高 | **★★★★★ 必做第一关** |
   | **Single-Prefill（6 区域 NLL + 熵/HES）** | **$1\times$**（1 次前向） | 目标模型即可 | 中 | **★★★★★ 必做主干** |
   | **双路 Prefill + Excess Loss（$\Delta_{\text{think}}$ / RHO）** | **$2\times$**（2 次前向） | 同家族强参考模型 | **极高** | **★★★★★ 最高性价比核心武器** |
   | **LESS（LoRA 梯度相似度，4 ckpts）** | **$15\times\text{–}35\times$**（逐样 Backward） | 需干净、无泄漏 $\mathcal{D}_{\text{val}}$ | 中高 | **★★★☆☆ 不推荐 50K 全量一筛**（仅宜 20K→3K 专项补短板） |
   | **全量 On-Policy Rollout（Pass@4）** | **$80\times\text{–}400\times$** + 沙盒 | 需全量可运行 Docker | 高 | **★★☆☆☆ 静态 50K 不可行**（仅作外部非 Holdout dev 标定） |
   | **全量 Frontier LLM-Judge** | **十亿级外部 API Token** | 外部高额预算 | 高（看 Rubric） | **★☆☆☆☆ 全量极亏；★★★★★ 仅限 1.5K–3K 精准仲裁** |

---

### 1.6 零成本行为指标、三视角 $\mathbb{D}^2$ 多样性核心集与难度金字塔

1. **7 组纯 CPU 零成本过程行为指标**（0 GPU，分钟级扫完 50K）：

| 维度 | 核心定义 | 健康高价值轨迹 | 异常红线 / 典型病态 |
| :--- | :--- | :--- | :--- |
| **1. 步效与死循环率** | 相似连续动作占比 $\frac{\#\{k:\ \text{sim}(a_k,a_{k-1})>0.9\}}{S-1}$ 与空转读步 | 重复调用 `<5%`，推进有方向 | 同一失败命令连撞、盲目刷屏、`A→B→A→B` 震荡 |
| **2. 错误-恢复比 (ERR)** | $\text{ERR}=\frac{\#\text{Resolved Errors}}{\#\text{Total Errors}}$ + `unresolved_tail_error` | **真实报错 $\to$ 定位根因 $\to$ 实质修改并测通**（加分！） | 报错连撞 $\ge 3$ 次不改思路，或**末步带错强行宣称成功**（淘汰！） |
| **3. 工具转移熵** | 一阶马尔可夫条件熵 $H_{\text{trans}}=-\sum_{u,v}P(u,v)\ln P(v\mid u)$ | `search → read → edit → test` 健康闭环 | $H_{\text{trans}}\approx 0$ 机械单一刷屏，或改完代码从不跑测 |
| **4. 思考-动作配比** | $\text{RAR}=\frac{\text{tokens}(r)}{\text{tokens}(a+\text{content})}$ 与 `reasoning_code_ratio` | 思考高层规划、简洁有力 | 单轮 `>16K` 退化 Overthinking，或在 `<think>` 里整段抄代码再重贴 |
| **5. N-gram 重复度** | $\text{rep}_n = 1 - \frac{|\text{Unique}(G_n)|}{|G_n|}$（含 2K 滑窗 max `rep_8`） | 正常技术文本/代码无局部复读 | 局部或全局 `rep_8 > 0.25`（退化复读机/模板卡死） |
| **6. 观察实体接地率** | 上轮工具输出新增实体（路径/行号/异常名）在下轮命中率 | 报错后迅速引用行号/符号排查 | 无视报错自说自话（Open-loop Hallucination） |
| **7. 64K 切窗边界质量** | `tool_call_id` 事务成对、监督占比 $\frac{\text{tok}(\text{loss}>0)}{\text{total}}$ | 事务完整、有效监督轮 $\ge 3$ | 事务拦腰截断，或 32K 全为 `loss=0` 历史尾部仅剩 1 句总结 |

2. **三视角融合向量 + 四大核心集采样算法对比（防 Top-10K 坍缩到 2 个冷门高 NLL 仓库）**：
   只拿首轮 User Prompt 做 Embedding 远远不够，必须拼接 **① 任务与核心报错语义向量 + ② 编程语言/依赖库/补丁 AST 签名 + ③ 工具 2/3-gram 转移骨架与报错恢复模式** 三视角表征：

| 核心集算法 | 数学机理 | 优势 | 致命短板 / 工程边界 |
| :--- | :--- | :--- | :--- |
| **分层配额 + 单仓上限** | 按 `(shard × domain × lang)` 分桶，强制单 Repo $\le 1\%\text{–}2\%$ | 100% 可控、极快 | 无法发现同仓库内细粒度子簇重复 |
| **$k$-Center Greedy** (ICLR 2018) | $\min_{|S|=k}\max_{i\in V}\min_{j\in S} d(i,j)$（每次选最远点） | 严格几何覆盖半径 | **【高危】最嗜好孤立离群脏数据！** 绝不可裸用 |
| **带权 Facility Location** (Nemhauser 1978) | $F(S)=\sum_{i\in V}\max_{j\in S}\text{sim}(i,j)+\lambda\sum_{j\in S}q(j)$<br>**前提：须保证 $\text{sim}(i,j)\ge 0$ 且 $q(j)\ge 0,\ \lambda\ge 0$** | 严格享有 **$(1-1/e)\approx 63.2\%$** 次模最优下界；兼顾主流簇且抗离群噪 | 全量矩阵大需分域或稀疏 $k$-NN；若直接用负余弦值或未平移 z-score 会破坏次模单调性 |
| **$\mathbb{D}^2$ Pruning** (ICLR 2024) | 稀疏 $k$-NN 图以去噪可学难度作初值，选中 $s^*$ 后按高斯核向近邻发送负向抑制更新 | **原生统一“难度 × 多样性”**，轻松扩至数万到百万级，与我方现有脚本契合 | 节点初值须用去噪可学分（Excess Loss 等），不可用原始噪 NLL |

3. **难度金字塔 + Total Variation 漂移硬门禁**：严禁全选极难样本（易诱发过度思考和基础协议变脆），按 **15%–20% 高规范基础锚点 + 55%–65% 核心 ZPD 主力 + 15%–25% 强验证前沿挑战题** 混合，强制单仓库上限 $\le 1\%\text{–}2\%$，并锁定领域/语言/难度边际分布漂移 $\text{TV}(P_{\text{sel}}, P_{\text{target}}) = \frac{1}{2}\sum_c |P_{\text{sel}}(c) - P_{\text{target}}(c)| < 0.05$。

---

### 1.7 64K 多轮 Agent 轨迹指标 10 大防坑速查表

| # | 陷阱 | 受影响指标 | 核心解药 |
| :-: | :--- | :--- | :--- |
| **1** | **长度偏置与短答虚高** | 均值 NLL/PPL | 严禁跨长度裸比！按 `(shard × domain × length_bucket)` 残差化/分位数归一化 |
| **2** | **多轮历史稀释** | 轨迹 Mean NLL | 改看 `tool_args` 字段 NLL、Step p90 / Top-20% 步、Top-10% Token NLL 与高熵分叉 NLL |
| **3** | **思考链条件塌缩** | 含 `<think>` 动作 NLL | Pass 1 保思考拿 6 区域 + HES + 自洽排雷；Pass 2 清思考拿无剧透动作 NLL + $\Delta_{\text{think}}$ |
| **4** | **模板/协议 OOD 膨胀** | 裸 NLL / IFD | 统一标准 ChatML；AST 剥离 `tool_format`；用同模板 Excess Loss 抵消格式偏移 |
| **5** | **64K 切窗边界失真** | 后继窗口首轮 NLL | `window_idx > 0` 冷启动首轮剥离出峰值统计；按 `source_uuid` 聚合再原子筛选 |
| **6** | **随机哈希/UUID 污染** | Max / p95 / 高 NLL 比 | Excess Loss 自动抵消（强弱模型双高）；单模型打分正则掩码 SHA/UUID/时间戳 |
| **7** | **象限 III 自信冲突混杂** | 裸 NLL / EL2N | 低熵门控 $H(p_t)<\tau_H \land \text{Conflict}_t>\tau_c$ 单独劈出，Excess Loss 初筛 + Frontier Judge 终裁 |
| **8** | **暴露偏差失明** | 所有 Prefill 指标 | 结合外部非 Holdout 可执行 dev 集相关性校准，提高前中期战略定调轮权重 |
| **9** | **跨教师文风偏置** | 裸 CoT NLL | 按 `(shard/source × domain)` 桶内标准化，跨源横向主看无思考动作 NLL + Excess Loss |
| **10** | **多样性坍缩或收割离群噪** | 裸 Top-K / $k$-Center | Tier 0 + Excess Loss 先截极端高噪尾，再用多视角 $\mathbb{D}^2$ / 非负 Facility Location + TV 门禁 |

---

## 第二部分：实地解剖 参考脚本源码与本地实证铁证

我们对团队参考管线 在 `${SHARED_DATA}/reference_corpora/` 中的 4 套生产脚本及真实磁盘产出进行了全量只读审计（零修改、全数值独立复现），得出最贴近我方真实语料分布的一手工程结论。

### 2.1 参考管线四套指标脚本深度拆解

1. **单次因果 Prefill 步级 + 5 区域无重叠 NLL 引擎 — `calc_step_mean_nll.py` (L1-L886)（`VERSION=4`）**
   - **亮点设计（极值得复用）**：通过改写 Jinja AST（`MarkAssistantBranches` (L261-L298) + `MarkFieldExpressions` (L184-L203)）注入随机 UUID nonce 标记，绕过正则误匹配，硬断言零字符改写，再用 fast tokenizer `offset_mapping` 将每个监督 token 严格无重叠地划入 `content`、`tool_name`、`tool_args`、`tool_format`（补集）及 `tool_call` 合集；单次发送至 vLLM `/v1/completions`（`prompt_logprobs=0, max_tokens=1`），同步产出 10 维 `stepwise_nll`（含 `step_top10pct_nll`、`step_high_nll_ratio > 3.0`）、10 维 `fieldwise_nll` 与 12 维 `trajectory_metrics`，具备 `flock`、防漂移 `.meta.json` 与 CUDA OOM 熔断机制。
   - **四大局限（照搬必踩坑）**：① `L161` **强制清空 `reasoning_content=""`**，完全丢弃 CoT 质量与 $\Delta_{\text{think}}$；② 仅取 1 个真实 token logprob，**未算 Token 熵 $H(t)$**；③ 聚合轨迹 NLL 时**未排除 `loss_scale=0.0` 错误/历史轮**且未做步数去混淆；④ 默认 `workers=1` 且每行写完调用 JuiceFS `os.fsync`（`L784-L786`），吞吐仅 ~`26.2K` tok/s（`7,728` 轨跑了 `6.31h`）。
2. **零生成最终回答 PPL 排序器 — `score_vendor_ppl.py` (L1-L310)**
   - 删去所有 `reasoning`/`reasoning_content`，用 `Qwen3.8-Flash-Next`（`enable_thinking=False`，`VLLM_API_KEY` 环境变量鉴权）异步批打分最终 `assistant.content`，对 `99,631` 条科学问答取裸 PPL Top 50% 后再送下游 GSB 裁判（`build_merged_openai.py` (L115-L217)）。其轻量偏移索引输出设计很好，但**无长度分桶直接截 Top 50% 造成了严重短答偏置**（见下节铁证一）。
3. **纯 CPU CoT 重复度与效率过滤 — `utils.py` (L8-L46) & `export_openai_jsonl.py` (L16-L22)**
   - 定义 `rep_n = 1 - |unique token n-grams| / (L - n + 1)`（`n ∈ {4, 8, 16}`）与 `reasoning_code_ratio`，在 ThreeJS `3,445 → 3,356`（`97.42%`）清洗中采用 `reasoning_length <= 30,000`、`reasoning_code_ratio <= 3.0`、`rep_8 <= 0.03`、`rep_4 <= 0.18`（`manifest` (L5-L31)）。**关键互补价值**：正好填补了我方 `v3_reasoning_loop_audit.py` (L43) 仅扫描 `>=48K` 字符巨型 CoT 的 `2K–14K` 轻度复读盲区（但多轮 Agent 代码 diff 会合法复述，阈值须按领域重标定）。
4. **工具形态与增广脚本**：
   - `mark_duplicate_tool_calls.py` (L24-L55)：对 `len(tools)>3` 的轨迹，只要同工具名连续 `>=3` 轮就把整段（含第 1、2 轮）记入 `duplicates`。对比我方 `mark_duplicate_noop_turns()` (L1397-L1453)（严格同参同输出屏蔽第 `>=2` 轮），参考脚本版不能直接用来屏蔽（会误杀正常连续 `read_file`/`grep`），仅作多样性退化特征；双方均缺微调死循环与 `A→B→A→B` 振荡检测。
   - `add_extra_tools.py` (L34-L81)：随机抽 `30%` 轨迹在 `tools` 末尾追加 5 个虚构干扰工具 schema（训练期负样本抗干扰增广，非质量筛选指标；导出须剥离顶层 `extra_tools` 键）。
   - `add_assistant_loss.py` (L27-L65)：简版 4 档加权，相比我方 `v3_stage3_weight_and_flags.py` (L9-L245) 缺少原生 `step_loss_mask=0` 单向继承保护与 `2.0` 实质修改恢复过滤。

---

### 2.2 本地真实磁盘数据复现的 3 条硬核铁证

#### 铁证一：裸 PPL 排序严重偏向超短答案（`ppl_scientific_correct.jsonl`，`n = 99,631`，`Qwen3.8-Flash-Next`）

全量实测 **`Spearman(answer_tokens, ppl) = -0.7071`**（P50 PPL `2.163`，P99 `55.13`，Max `4.02×10^7`）：

| `answer_tokens` 长度桶 | 样本数（占比） | 桶内中位 PPL | 落入 Top 50% (`>=2.163`) 比例 | 落入 Top 1% (`>=55.13`) 比例 | 占全库 Top 1% 份额（合计 100.00%） |
|---|---:|---:|---:|---:|---:|
| **`<= 16 tok`（裸短答/公式）** | 9,612 (9.65%) | **6.679** | **92.63%** (`8,904`) | 10.36% (`996`) | **`99.90%` (`996/997`)** |
| `17–64 tok` | 7,018 (7.04%) | 2.567 | 68.71% (`4,822`) | 0.00% (`0`) | 0.00% (`0/997`) |
| `65–256 tok` | 42,173 (42.33%) | 2.487 | 69.18% (`29,176`) | 0.00% (`1`) | 0.10% (`1/997`) |
| **`> 256 tok`（完整推导详答）** | 40,828 (40.98%) | **1.652** | **16.93%** (`6,914`) | 0.00% (`0`) | 0.00% (`0/997`) |

#### 铁证二：SWE 多轮轨迹中裸高 NLL 同时富集“短轨迹”和“工具报错轮”，反而压低恢复轮（`swe-annotated-v5.nll-window250000.jsonl`，前 1,000 条 / `83,769` 步，`Qwen3.8-27B`）

- **步数长度强负相关**：**`Spearman(num_steps, token_mean_nll) = -0.4549`**（`step_mean_nll` 为 `-0.3671`；`Spearman(tool_args_token_count, tool_args_mean_nll) = -0.2852`）。原因：长程轨迹后期积累了代码与报错上下文，条件概率自然走高。
- **报错轮显著更高、恢复轮反而更低**：
  - 引发 `tool.has_error == True` 的动作轮（`n = 7,010`）：`step_mean_nll` 均值 **`0.3093`** vs 无报错轮（`n = 76,759`）**`0.2753`**（高出 **`+12.4%`**）；`step_high_nll_ratio (>3.0)` 为 **`0.0298`** vs **`0.0257`**（按未舍入均值高出 **`+15.7%`**）。
  - 紧随报错后的恢复轮（`n = 7,010`）：`step_mean_nll` 均值仅 **`0.2623`**（vs 正常 `0.2796`），`tool_args_mean_nll` 仅 **`0.4048`**（vs 正常 `0.4453`）——因为报错日志已给出清晰修复线索，反而降低了条件惊奇度！

#### 铁证三：模板格式稀释 `10.1×` + 我方 9-Corpus 分片极端异质（CoT 占 `38.0%–86.7%`）

- **全量 `7,728` 条 SWE 轨迹（`71,359,657` 计分 tokens）5 区域 NLL 解剖**：单步 NLL 呈极端右偏（`step_median_nll ≈ 1e-6 ~ 3e-4`，而 `step_top10pct_nll` 达 `2.3–7.5`），XML 壳在短步中可占 `36%–57%`，严重拉低裸步均值：

| 区域 | 总 Token 数 | 占计分 Token 比例 | Token 加权 Mean NLL | 工程解读 |
|---|---:|---:|---:|---|
| `tool_format` | 14,860,764 | **20.83%** | **0.0300** | 纯 XML 标签分隔符，几乎确定性输出，严重稀释裸 `step_mean_nll` |
| `tool_name` | 1,352,421 | 1.90% | 0.0684 | 3 工具 SWE 环境中函数名极易预测 |
| **`tool_args`** | **55,004,644** | **77.08%** | **0.3039** | 承载核心动作决策（NLL 为 `tool_format` 的 **`10.1×`**） |
| `tool_call` (合集) | 71,217,829 | 99.80% | 0.2423 | 含格式稀释后的整体工具调用均值 |
| `content` | 141,828 | 0.20% | **0.8669** | 最终总结/自然语言回复，熵最高（为 `tool_format` 的 **`28.9×`**） |

- **我方 9-Corpus Train 集（`49,572` 源 / `77,288` 段）实测结构异质性**（`verifiers.jsonl` 全扫 + 每分片 20 行 CoT 抽样）：

| 分片 ID | 领域 | Train 源 / 段 | 全量段均 Token | 0 报错段占比 | 含 `2.0` 恢复段占比 | 抽样 CoT 字符占比 (`rc_char%`) |
|---|---|---:|---:|---:|---:|---:|
| `01_nex_n3_v3_64k_decontam` | term+swe+repo | 18,300 / 37,613 | 50,015 | 5.4% | 41.5% | **55.1%** |
| `02_swe_at_scale_v3_64k` | swe | 2,354 / 2,392 | 24,600 | 5.6% | 69.1% | 44.1% |
| `03_nemotron_swe_v3_5_v3_64k` | swe | 4,911 / 7,440 | 50,287 | 22.5% | 34.0% | 50.5% |
| `04_terminal_multi_cfg_v3_64k` | terminal | 841 / 843 | 11,671 | 88.2% | 3.5% | 38.0% |
| `05_repo_synthesis_v3_64k` | repo | 818 / 4,059 | 60,007 | **0.0%** | 49.3% | **80.7%** |
| `06_terminal_reflex_v3_64k` | terminal | 8,813 / 8,821 | 20,271 | **95.3%** | **0.1%** | **86.7%** |
| `07_mixed_agent_clean_v3_64k` | term+swe+repo | 1,201 / 2,522 | 53,305 | 4.8% | 52.0% | **85.1%** |
| `08_open_swe_multi` | swe | 7,918 / 8,753 | 37,856 | 6.4% | 55.1% | **59.9%** |
| `09_swe_review_curated` | swe | 4,416 / 4,845 | 46,581 | 13.1% | 35.3% | **75.2%** |

> **直接工程结论**：`06_terminal_reflex`（`95.3%` 零报错、`86.7%` 字符在 CoT 中）与 `05_repo_synthesis`（`0%` 零报错、均长 `60K`）完全不在同一统计尺度！① 任何全局单一阈值都会错杀整片语料，**必须按 `shard_id × domain × length_bucket` 分层标准化**；② 清空 `reasoning_content` 会盲视主力分片 `55%–87%` 的核心内容，因此 Pass 1 必须保留 `<think>`。

---

### 2.3 我方现有工具资产 vs 参考管线资产与关键能力缺口对照表

| 能力维度 | 我方现有资产（已就绪，可复用） | 参考管线本地脚本 | 共同缺口（本次 50K→10K/20K 必须补齐） |
| :--- | :--- | :--- | :--- |
| **去污/红线/64K 事务切分/4 档权重** | **完备**：`v3_p0_rules_and_annotate.py` (L1397-L1453)、`v3_stage3_weight_and_flags.py` (L9-L245)、`v3_stage5_verify_and_package.py` | 仅简版 `add_assistant_loss.py` | 补齐 TQS 结构收敛分、Nemotron 7 反模式、`error-retry rate` 与微调/振荡循环检测 |
| **CoT 文本复读检测** | `v3_reasoning_loop_audit.py` (L43)（仅扫 `>=48K` 字符） | `utils.py` (L8-L46)（全长度 `rep_4/8/16`） | 把轻量 token `rep_4/rep_8` 与 `cot_to_action_ratio` 补齐到 `2K–14K` 区间（按域标定阈值） |
| **多轮单次 Prefill 步级/区域 NLL** | `ppl_anomaly_prescreen.py` (L1-L1050)（含二维分桶，但仅打分**最后 1 轮**） | `calc_step_mean_nll.py` (L1-L886)（全轨 AST 5 区域，但清空 CoT） | 升级 `calc_step_mean_nll_v2`：① 支持**保留 CoT 6 区域**；② **剔除 `loss_scale=0.0` 轮**；③ 同步算 **Token 熵 $H(t)$ / HES**；④ 步数长度残差化 |
| **可学习性（Excess Loss）与 $\Delta_{\text{think}}$** | Agent 域缺失 | 仅单模型裸 PPL（`-0.707` 偏置） | 双路 Prefill 算 $\Delta_{\text{think}}$ + 目标模型 vs `Qwen3.8-27B` 强参考算 Excess Loss |
| **多视角多样性核心集（$\mathbb{D}^2$）** | `partition_and_d2_curate.py` (L79-L100)（已有 $\mathbb{D}^2$ + TV `<0.043` 审计，但仅编码首条 User Prompt） | 缺失 | 扩展特征提取器纳入 `repo/lang + tool_ngram + error/recovery_pattern` + 质量加权 |
| **`$0` 多节点并发框架** | `run_stage2_full_qwennext.py` (L1-L15)（3 节点实测 `48.38 verdicts/s`） | `workers=1` + 逐行 `fsync` | 直接复用我方动态工作窃取并发框架跑 `TP=8` 长序列 Prefill + 轻量 sidecar 落盘 |

---

## 第三部分：大厂与 2025–2026 下半年（H2）最新工作精粹

本节仅收录经独立联网核验通过的技术报告与顶会/arXiv 论文；各大厂未公开的内部公式与截断比例一律显式注明「未公开披露」。

### 3.1 前沿实验室 Agent SFT 轨迹筛选公开实践与披露边界

| 实验室 / 代表报告 | 已公开披露的核心轨迹筛选机制 | 未公开披露边界 |
| :--- | :--- | :--- |
| **Qwen（阿里通义）**<br>Qwen3 ([`2505.09388`](https://arxiv.org/abs/2505.09388)), Qwen3-Coder-Next ([`2603.00729`](https://arxiv.org/abs/2603.00729)), HES ([`2605.22389`](https://arxiv.org/abs/2605.22389)) | ① 冷启动 Query 门控：**直接踢掉不用 CoT 就能答对的简单题**；② 800K GitHub PR Docker 可执行任务 + Mini-SWE-agent 闭环过滤，**刻意保留从执行错误中成功恢复的片段**；③ 阿里/USTC 提出 **HES**（Top 0.5% 高熵和，选 Top 20% 追平全量）。 | 800K 下采样至最终 SFT 混合配方的内部综合打分公式与截断比例**未公开披露**。 |
| **DeepSeek**<br>R1 ([`2501.12948`](https://arxiv.org/abs/2501.12948)), V3.2 ([`2512.02556`](https://arxiv.org/abs/2512.02556)), V4 ([`2606.19348`](https://arxiv.org/abs/2606.19348)), V4.1-Flash ([`2609.19969`](https://arxiv.org/abs/2609.19969)) | ① 过滤 overthinking 与语言混杂；② V3.2 合成 `>1,800` 环境 / `>85K` 指令，无回归单测 + 规则/Rubric 过滤；③ V4 转向分域专家 + **On-Policy Distillation (OPD)**，真实会话采样 + 轨迹级去重 + 原生 XML 工具格式降低转义错误。*(注：截至 2026-12，DeepSeek-R2 无官方发布)* | 拒绝采样与 SFT 池内部 PPL/NLL 阈值、困难度分桶比例与 Judge 留存率**未公开披露**。 |
| **Moonshot（Kimi）**<br>K2 ([`2507.20534`](https://arxiv.org/abs/2507.20534)), Kimi-Dev ([`2509.23045`](https://arxiv.org/abs/2509.23045)), K2.5 ([`2602.02276`](https://arxiv.org/abs/2602.02276)) | 仿真+真实沙箱双轨合成，用**严格 Rubric LLM-Judge + 编译器/单测硬校验**清除死循环；Kimi-Dev 先 Agentless 注入定位/编辑先验；K2.5 采用 Zero-Vision SFT 避免人工视觉轨迹伤泛化。 | Judge 具体淘汰比例及是否前置 NLL/熵漏斗**未公开披露**。 |
| **ByteDance Seed**<br>Seed1.5-Thinking ([`2504.13914`](https://arxiv.org/abs/2504.13914)), Seed-Coder ([`2506.03524`](https://arxiv.org/abs/2506.03524)), Rubric-GRM ([`2604.16335`](https://arxiv.org/abs/2604.16335)) | 400K SFT（300K 可验证+100K 通用）配 Seed-Verifier 拒绝采样；Tree-sitter 语法硬过滤；**Rubric-Based GRM** 专门在多轮 RFT/SFT 阶段对中间调试、工具调用和收敛行为打分，打破纯终局奖励盲区；**AgentDiet** ([`2509.23586`](https://arxiv.org/abs/2509.23586)) 剪除冗余工具输出。 | 百万级轨迹下采样确切权重与阈值**未公开披露**。 |
| **Zhipu（智谱 GLM）**<br>GLM-4.5 ([`2508.06471`](https://arxiv.org/abs/2508.06471)), GLM-5 ([`2602.15763`](https://arxiv.org/abs/2602.15763)) | GLM-4.5 直接过滤底部 50% 低质/过短 Prompt、严控序列化与基础设施伪失败、多 Judge Agent 联合判定；GLM-5 借 `slime` 框架把轨迹准入推进到异步 RL 在线拦截。 | 多 Judge 之外是否叠加 NLL/熵排序及留存比**未公开披露**。 |
| **NVIDIA（披露最详尽）**<br>OpenCodeReasoning ([`2504.01943`](https://arxiv.org/abs/2504.01943)), Nemotron 3 Ultra ([`2606.15007`](https://arxiv.org/abs/2606.15007)), Open-SWE-Traces ([`2606.16038`](https://arxiv.org/abs/2606.16038)) | ① **Nemotron 3 Ultra 7 项确定性 SWE 规则**：提交完整性、禁用作弊 Git（`push/pull/fetch/clone/reflog/fsck/remote`）、Edit-Test 死循环、Lost-in-Exploration 迷航、工具卫生、调试残留（`print/pdb/breakpoint`）、编辑后必测；② **反直觉发现**：`Open-SWE-Traces`（9 语言 207,489 轨）实证**保留部分未解决调试轨迹显著优于纯通过过滤**（SWE-bench Verified Thinking `55.3%→58.1%`，Multilingual `40.5%→47.6%`）。 | Nemotron 3 Ultra 单条启发式规则的确切淘汰比例**未公开披露**。 |
| **Anthropic / OpenAI / DeepMind** | Anthropic *Demystifying evals for AI agents*（2026-01, [`anthropic.com`](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)）确立三层 Grader 金字塔（Code → Model Rubric → Human 抽检）、严格区分 Transcript 与 Outcome、用 `pass@k` vs `pass^k` 分离随机性；OpenAI **SWE-Lancer**（[`2502.12115`](https://arxiv.org/abs/2502.12115)）强调真实端到端验收不可替代。 | Claude / GPT / Gemini 内部 SFT 轨迹筛选公式、PPL/熵阈值与采样比**均未公开披露**。 |

---

### 3.2 2026 下半年（H2）核心方法精粹与对比矩阵

2026 H2 学术界完成了四大范式跃迁：**① 零 Judge 过程结构收敛打分**、**② 局部高熵分叉与早段可达性探针**、**③ 专用小激活 MoE 验证器 + 评分格式纪律**、**④ 反坍缩多样性与 RL 工具信用前置防护**。下表汇总 12 篇最直接服务我方 50K→10K/20K 选样的已核验核心工作：

| 方法 / 来源 / 日期 | 定位与核心机制（精确核验版） | 计算成本 | 关键实证结果与边界说明 | 我方漏斗落位 |
| :--- | :--- | :---: | :--- | :--- |
| **TQS** (PKU & Huawei, 2026-10)<br>[`arXiv:2610.13152`](https://arxiv.org/abs/2610.13152) | $O(n)$ 线性时间结构收敛分 $[0,1]$：Information Focus（`OEC` = Observation Entropy Collapse 观测熵坍缩 + `PSN` = Progressive Scope Narrowing Kendall $\tau_K$ 范围收窄）+ `IAC`（Intent–Action Alignment 意图-动作对齐）+ Policy Dynamics（`TTE` = Tool Transition Entropy 工具转移熵 + `SCP` = Solution Commitment Point 首次实质编辑落点 20%–50% 窗口 + `PED` = Post-Error Diversity 错后动作/文件多样性）+ `DPI`（Dirty Pattern Indicator 脏模式护栏） | **极低**<br>(纯 CPU) | 155,144 条通过测试 SWE 轨迹验证：Top 10%/20%/50% TQS 子集在 SWE-Bench Verified 上一致击败等量随机与低分，零 LLM Judge | **Tier 0 核心** |
| **Han (2026)** (2026-07)<br>[`arXiv:2607.17205`](https://arxiv.org/abs/2607.17205) | Efficiency（`error-retry rate` + `step-count ratio`）与 Style（`action diversity` + `observation utilization`）双轴消融 | **极低**<br>(纯 CPU) | `Qwen2.5-Coder-7B` 上以 **held-out 轨迹 CE loss** 为主代理指标（非端到端 SWE 通过率）：`error-retry rate` 单指标几乎等价全复合分（$\Delta<0.2\%$）；$N=2\text{K}$ 时 TopQ 胜随机 `3.6%`（$p=0.016$） | **Tier 0 核心**（端到端收益须 Pilot 实测） |
| **HES** (USTC & Alibaba, 2026-05)<br>[`arXiv:2605.22389`](https://arxiv.org/abs/2605.22389) | **High-Entropy Sum**：单次 Prefill 累加轨迹中前 **0.5%** 最高熵 token 的香农熵，克服 95%+ 低熵填空稀释 | **低**<br>(单次 Prefill) | **Top 20% HES 子集完全匹配 100% 全量推理 SFT 效果**；低 HES 子集显著损害推理能力 | **Tier 1a 核心** |
| **SFTProbe** (UCLA, NeurIPS 2026, 2026-11)<br>[`arXiv:2611.00554`](https://arxiv.org/abs/2611.00554) | 延续 ICML 2026 **TEMP** ([`2606.26797`](https://arxiv.org/abs/2606.26797))：施加轻量低秩微扰，仅追踪每条轨迹**前 5% token** 损失指纹预测训练价值 | **极低–低**<br>(数周→数小时) | 仅 **5K** 样本追平 **89K** 重过滤 OpenThoughts-Math；**7.5K** 反超 89K **`+2.5%`** | **Tier 1 加速备选**（超长池快筛） |
| **FPRT** (中南大学, NeurIPS 2026, 2026-11)<br>[`arXiv:2611.09042`](https://arxiv.org/abs/2611.09042) | 学生失败画像（错误率+一致性）+ **分叉点可达性**（只评 divergence 后初始纠偏步的学生可复现度，防整轨平均稀释） | **中**<br>(采样+局部对数概率) | 防止把教师跳跃过大的不可学轨迹塞进小模型，在 GSM8K/MATH 与 OOD 基准刷新蒸馏 SOTA | **Tier 1 ZPD 理念对齐** |
| **T-SHIRT** (UMD, NeurIPS, 2025-06)<br>[`arXiv:2506.01317`](https://arxiv.org/abs/2506.01317) | Token 选择性信息量过滤 + 局部邻域质量一致性校验（配合 ICLR 2026 [`2509.18577`](https://arxiv.org/abs/2509.18577) 共同攻克裸 PPL/IFD 噪声脆弱性） | **低**<br>(前向+近邻) | 仅用 **5%** 数据在 8 基准上平均超越全量 SFT **最高 `+5.48` 分** | **Tier 1 反噪声加固** |
| **AES** (HIT 深圳, NeurIPS 2026, 2026-11)<br>[`arXiv:2611.11901`](https://arxiv.org/abs/2611.11901) | **RL 效率后训练算法**：用局部 token 条件熵代理未来成本，以高熵转折点区分必要推导与冗余自疑尾 | **低–中**<br>(原文用于 RL) | 跨 8 基准推理长度**最高压缩 `52.9%`** 且提升平均准确率；*注意：迁移至离线 SFT 裁剪尾部注水自疑属工程启发式适配* | **Tier 1 启发式检测**（待 Pilot 校验） |
| **Entropy Trajectory Shape** (2026-03)<br>[`arXiv:2603.18940`](https://arxiv.org/abs/2603.18940) | **非单次 Prefill！** 在每步前缀采样 $m=5$ 次短补全估算经验答案熵 $H_k$，以单调下降形态预测可靠性 | **中**<br>(多前缀短生成) | 单调收敛链显著更准（GSM8K `93.2%` vs `81.7%`，MATH-500 `63.7%` vs `30.4%`）；*若改为单次 Prefill 步级 token 熵趋势代理则属待验假设* | **仅小规模边界诊断** |
| **TACA** (NeurIPS 2026, 2026-11)<br>[`arXiv:2611.11330`](https://arxiv.org/abs/2611.11330) | **Agentic RL 信用分配**：揭示失败轨迹携带**更多**工具 token（`tool-token imbalance` + `failure-driven retries`），在 token-mean 聚合下造成负净工具信用、抑制工具调用 | **低–中**<br>(RL 信用修复) | 反向印证：**必须在 SFT Tier 0 提前清退失败重试型冗长工具轨迹**，避免污染后续 RLVR 工具能力 | **Tier 0 清洗铁证** |
| **TDScaling** (中科院深圳/Qoder, 2026-02)<br>[`arXiv:2602.03219`](https://arxiv.org/abs/2602.03219) | 以 **Domain Entropy** + **Reasoning Mode Entropy** + **Cumulative Action Complexity** 三维驱动轨迹多样性 | **低–中**<br>(统计+嵌入) | 打破纯堆量早期瓶颈，在 BFCL、$\tau^2$-Bench、CodeCI、BIRD 上抬升固定预算上限 | **Tier 2 多样性约束** |
| **SWE-Critix** (Huawei & Monash, 2026-10)<br>[`arXiv:2610.13356`](https://arxiv.org/abs/2610.13356) | 基于 **`Qwen3-30B-A3B`**（仅 3B 激活！）经 SFT+RL 训练通用长程代码轨迹验证器 | **中低**<br>(本地 3B 激活) | 轨迹完成分类准确率从基座 **`57% → SFT 66% → RL 78%`**，比闭源 Frontier Judge 便宜 1–2 个数量级 | **Tier 3a 本地主力复核** |
| **The Format is the Filter** (Vanguard, 2026-10)<br>[`arXiv:2610.17158`](https://arxiv.org/abs/2610.17158) | 实证评测二元、1–5、0–100 与 Pairwise 评分格式对 Top-K 数据筛选的影响 | **极低**<br>(提示协议) | 二元打分引发 **`77%–78%`** 顶分平局退化为随机；0–100 标量有效分辨率塌缩至 **`7–12` 档**（Rényi $\alpha=1$: 9.1–12.4, $\alpha=2$: 7.0–9.9） | **Tier 3b Judge 铁律** |

*(补充前沿启发：**TRACE** [`arXiv:2607.13988`](https://arxiv.org/abs/2607.13988) 冻结参考模型轮级 TD 进展分可改造为离线工具推进度打分；**CurioSFT** [`arXiv:2602.02244`](https://arxiv.org/abs/2602.02244) 与 **Plasticity-Ceiling** [`arXiv:2512.11470`](https://arxiv.org/abs/2512.11470) 提示 SFT 筛选不能过度刚性导致熵坍缩，否则会拉低后续 RL 天花板；**Progressive Contraction** [`arXiv:2610.12933`](https://arxiv.org/abs/2610.12933) 以 `0.22%` 预算压缩 `>450×` 训练曝光启发了课程路由方向。)*

---

## 第四部分：我们的 5 万源轨迹（7.7 万窗口）→ 1 万 / 2 万精选落地方案

### 4.1 必须严格遵守的 5 条核心设计裁决

面向我方真实交付资产（Route-A v2.1 Train **`49,572` 源 / `77,288` 个 64K 窗口 / `1.067B` 唯一监督 token / `~3.437B` 总序列 token**，见 `group_split_receipt.json` (L12-L23)），落地架构严格执行以下 5 条统一裁决，彻底消除理论、文献与本地数据间的潜在冲突：

1. **规则 1（错轮剔除 vs 恢复保护）**：计算轨迹难度 NLL **必须剔除 `loss_scale == 0.0` 轮次**（防 `+12.4%` 高 NLL 报错轮虚抬分数）；Tier 0 坚决淘汰高 `error-retry rate`、Edit-Test 振荡、低 `PED` 与 `unresolved_tail_error` 轨迹；**通过结构标签（含实质 `loss_scale == 2.0` 恢复轮且低重试率）显式保护 10%–15% 良性纠错配额**，绝不靠裸 NLL 碰运气。
2. **规则 2（双路 Prefill 顺序）**：因我方 9-Corpus CoT 占比高达 `38.0%–86.7%`，**Pass 1 全量保留 `reasoning_content`**（单次前向拿全 6 区域 NLL + 思考/动作双域 HES + 思考-动作矛盾排雷）；对 Tier 0 + Pass 1 胜出的 **~25K–35K 候选**再补跑 **Pass 2 清空思考 Prefill**（token 减量 `24%–29%`），提取无剧透 `tool_args_nll_no_think` 与思考增益 $\Delta_{\text{think}}$。
3. **规则 3（静态无沙盒池的双锚定替代）**：我方 50K 池全部为静态历史轨迹（`answer_pass=UNKNOWN`），不具备池内在线 Docker 重放 `Pass@4` 条件。改用**双锚定**：① 用外部/内部**非 Holdout** 可执行 dev 评测集（严守 Holdout 隔离红线）检验代理指标与真实 `Pass@4` 相关性；② 在 50K 池内用 **Base-vs-Strong Excess Loss**（`Qwen3.8-Flash-Next` vs `Qwen3.8-27B`）+ **1K–2K 分层 Rubric 抽检标定**。
4. **规则 4（真实硬件基线统一与压测门禁）**：目标模型 **`Qwen3.8-Flash-Next`** 实测为 **`180.000B` 总参 / `335.28 GiB` BF16**（不含 `ngram_ple` 仍有 `239.85 GiB`）、**`6.00B–6.64B` 激活**、**`vocab_size = 248,320`**，集群标准部署拓扑为 **`TP=8` on `vllm-0.32.0-tp8`**（`--profile flash-next-256k`，每台 8×H100 节点 **1 副本**，3 节点 = **3 副本**；原生支持 vLLM `prompt_logprobs=0`）——**切勿与 `qwen4-sglang-deploy/SKILL.md` (L19-L26) 中的 `Qwen4-35B-A3B`（`105.87 GiB`, ~3B 激活, SGLang `DP=4×TP=2`）混淆！** 全量启动前必跑 **`N=5` 对齐核验 + `N=50` 条 64K 极端长样本吞吐/显存实测**。
5. **规则 5（分级窄口 Judge）**：拆为 **Tier 3a（`$0` 本地）**——用本地 `Qwen3.8-Flash-Next`（或轻量微调验证器，参考 `SWE-Critix`）对 **8K–12K** 边界灰区做紧凑摘要多维 Rubric 初审；**Tier 3b（定向高精）**——仅对 **1.5K–3K** 象限 III 自信冲突与分层标定集调用 **内部强模型推理池（`${INTERNAL_LLM_API}` 优先）**强模型做多维 Rubric / Pairwise 终裁。

---

### 4.2 四层漏斗详细执行配方与精确算力账

#### Tier 0｜纯 CPU 零成本结构去噪与良性纠错保护（`49.6K` 源 → `~35K–40K` 源，`0 GPU`，分钟级，`$0`）
- **输入**：`77,288` Train 64K 窗口 + `verifiers.jsonl`，按 `source_uuid` 聚合计算全部特征写入独立 sidecar（绝不改写主训练 JSONL）：
  1. **硬拦截黑名单（Nemotron 7 规则 + Han + TACA 防护）**：拦截 `unresolved_tail_error`、违规作弊 Git（`push/pull/fetch/clone/reflog/fsck/remote`）、Edit-Test 振荡死循环、`A→B→A→B` 参数微调死循环、高 `error-retry rate`（清退失败重试型冗长工具轨，保护后续 RL 工具信用）、Lost-in-Exploration 迷航轨、最终补丁 `pdb/breakpoint()` 残留、以及低监督占比残片；
  2. **TQS 线性结构收敛打分（[`2610.13152`](https://arxiv.org/abs/2610.13152)）**：计算 `OEC`、`PSN`（Kendall $\tau_K$）、`IAC`、`TTE`、`SCP`（首次实质编辑落点）、`PED`（错后多样性）与 `DPI` 护栏；
  3. **全长度 CoT 复读与效率扫描**：将 参考脚本 `utils.py` (L8-L46) 的 token `rep_4 / rep_8`（加 2K 滑窗最大值）与 `cot_to_action_ratio` 覆盖到 `2K–14K` 区间（按 `shard_id` 设动态分位红线，避免误杀合法代码 diff）；
  4. **显式保护标签**：为「含实质 `loss_scale == 2.0` 恢复轮 + `error-retry rate` 低 + 无末步残错 + 高 `PED`」的轨迹打上 `clean_recovery=True`，在下游锁定 **10%–15%** 保护配额。

#### Tier 1｜双路本地零生成 Prefill 与可学习性 ZPD 分流（`Qwen3.8-Flash-Next` `TP=8`，`$0` 外部 API）

- **三模型硬件规格核验卡（严防张冠李戴）**：

| 模型名称 | 权重体积 (BF16) / 总参 | 激活参数 / 词表 | 真实集群拓扑与引擎 | 在本方案中的角色 |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen3.8-Flash-Next`**<br>(`config.json` (L1-L132), `index.json`) | **`335.28 GiB` / `180.000B`**<br>*(不含 `ngram_ple` 仍有 `239.85 GiB`)* | **`6.00B–6.64B`** / **`248,320`** | **`TP=8` on `vllm-0.32.0-tp8`**<br>(`--profile flash-next-256k`, 1 副本/8×H100) | **主目标学生模型**（Pass 1/2 Prefill + Tier 3a 边界复核） |
| **`Qwen3.8-27B`**<br>(`config.json` (L1-L120)) | `51.75 GiB` (`55.56 GB`) / `27B` Dense | `~27B` / `248,320` | 多副本 `DP=2×TP=4` 或 `DP=4×TP=2` (vLLM) | **同词表强参考模型**（Excess Loss / RHO-Loss 逐 token 对齐） |
| **`Qwen4-35B-A3B`**<br>(`qwen4-sglang-deploy` (L19-L26)) | `105.87 GiB` / `35B` MoE | `~3B` / `248,320` | SGLang `DP=4×TP=2`（~53 GiB/卡） | **非本任务目标模型！** 仅列此防与 Flash-Next 混淆 |

- **实测吞吐锚点与精确算力账**：依据我方 Stage-2 生产回执（`stage2_qwennext_summary.json` & `active_stage2_job_ids.json`）：3 台 `8×H100`（`3 × TP=8`，`vllm-0.32.0-tp8`）在混有 `5.32M` 解码 token 的短 prompt 负载下实测 **`92,486` prompt tok/s**（**`30.8K`/节点**）。零生成 Prefill（`max_tokens=1`）消除解码带宽争抢、长序列打满 TensorCore，但需承担 `vocab=248,320` LM-Head 与 `TP=8` 词表通信开销，保守外推单台 `8×H100` (`1×TP=8`) **`40K–80K` tok/s**，3 台合计 **`120K–240K` tok/s**（上线前以 `N=50` 64K 压测锁定实值）：

| 打分方案（目标：`77,288` Train 64K 窗口） | Prefill 总 Token | 模型与真实集群拓扑 | 预估持续吞吐 | 预估墙钟耗时 | 外部费用 |
| :--- | ---: | :--- | :---: | :---: | :---: |
| *对照基线*：参考原脚本 (`workers=1`, `Qwen3.8-27B`) | `~2.55B`（清 CoT） | 单端点 Dense 27B | `~26K` tok/s（实测） | ~`27.2 h`（过慢） | `$0` |
| **Pass 1 单节点基线**（全量保留 `<think>`） | **`3.437B`**（0 滑窗） | `1×8×H100` (`Qwen3.8-Flash-Next`, `TP=8`) | `40K–80K` tok/s | **`11.9 – 23.9 h`** | **`$0`** |
| **Pass 1 推荐 3 节点**（全量保留 `<think>`） | **`3.437B`**（0 滑窗） | `3×8×H100` (`3×TP=8`, `vllm-0.32.0-tp8`) | `120K–240K` tok/s | **`4.0 – 8.0 h`** | **`$0`** |
| **分层双 Pass（推荐）**：77K 保思考 + ~30K 候选清思考 | **`4.44B`**（省 `24–29%`） | `3×8×H100` (`3×TP=8`, `Qwen3.8-Flash-Next`) | `120K–240K` tok/s | **`5.1 – 10.3 h`** | **`$0`** |
| *备选全量双 Pass*：77K 保思考 + 77K 清思考 | `5.99B` | `3×8×H100` (`3×TP=8`, `Qwen3.8-Flash-Next`) | `120K–240K` tok/s | `6.9 – 13.9 h` | `$0` |
| **强参考 Excess Loss（强烈推荐）**：初筛 25K–30K 对照 | **`+1.10B`** | `3×8×H100` (`Qwen3.8-27B` 多副本) | `120K–200K` tok/s | **`+1.5 – 2.5 h`**<br>*(全量 `+4.8–8.0h`)* | **`$0`** |

- **特征工程与 ZPD 分流公式（在 `loss_scale > 0` 有效步上计算）**：
  1. **6 区域 NLL + 长度残差化**：在 参考脚本 AST 基础上保留 `reasoning` 区域，排除 `loss_scale == 0.0` 轮及 `window_idx > 0` 冷启动首轮，按 `shard_id × domain × log(num_steps)` 做 OLS 残差化 / 桶内分位数，彻底抹平 `Spearman = -0.455` 长度偏置与分片尺度差；
  2. **双域 HES（[`2605.22389`](https://arxiv.org/abs/2605.22389)）**：服务端原地规约全词表标量 $H(p_t)$，分别累加 `reasoning` 与 `tool_args` 前 `0.5%` 高熵分叉 token 和；
  3. **Pass 2 $\Delta_{\text{think}}$ 与 Excess Loss 双斩噪声**：剔除 $\Delta_{\text{think}} < 0$（带偏 CoT）、`IFD > 1.0` 错配与目标/参考双高不可约噪声（低 Excess Loss 极端高 NLL 尾）；
  4. **四象限分流**：象限 I（低残差 NLL + 低熵 + 低 Excess Loss）仅留 `10%–15%` 高规范基础锚点；象限 IV（高残差动作 NLL + 高 HES + 正 Excess Loss）直升核心主力；**象限 III（满足低熵门控 $H(p_t)<\tau_H \land \text{Conflict}_t > \tau_c$ 且参考模型无压倒共识）**单独打标送入 Tier 3 仲裁。

#### Tier 2｜多视角 $\mathbb{D}^2$ 多样性核心集与难度金字塔（纯 CPU，分钟级）
- 直接扩展我方现成 `partition_and_d2_curate.py` (L430-L643)，将向量表示从「仅首条 user prompt」升级为**三视角联合向量**（`首轮任务+核心报错语义` + `编程语言/依赖库/补丁 AST` + `工具 2/3-gram 转移骨架与报错恢复类型`）；
- 以 Tier 0+1 融合去噪价值分（TQS + 残差动作 NLL + 双域 HES + Excess Loss + $\Delta_{\text{think}}$）作为节点初值，按 **`source_uuid` 源轨迹粒度**运行质量加权 **$\mathbb{D}^2$ Pruning**（或非负单调 Facility Location），锁死：
  - **难度金字塔配比**：`15%–20%` 基础锚点 + `55%–65%` 核心 ZPD 主力（含 `10%–15%` `clean_recovery` 保护配额）+ `15%–25%` 强参考背书的高难挑战题；
  - **反坍缩硬约束**：单仓库占比 $\le 1\%\text{–}2\%$，领域/语言/分片边际分布漂移 **`TV < 0.05`**，保留固定随机种子与 SHA256 回放锁；先产出 `10K` / `20K` 主候选 + `20%` 同桶有序替补队列，避免把 Judge 浪费在近重复样本上。

#### Tier 3｜分级窄口模型审校与终裁定稿（省下 90%+ 外部 API 账单）
- **Tier 3a（`$0` 本地边界复核，覆盖 `8K–12K` 边界/灰区）**：复用 `run_stage2_full_qwennext.py` (L1-L15) 并发队列，用本地 `Qwen3.8-Flash-Next`（后续可按 `SWE-Critix` [`2610.13356`](https://arxiv.org/abs/2610.13356) 思路微调专用 30B MoE 裁判）读取轨迹结构化紧凑摘要（首尾任务、关键编辑 diff、报错与恢复片段、工具序列），按多维 Rubric 打分淘汰隐蔽敷衍/伪修复轨迹，并从同桶替补位自动补齐。
- **Tier 3b（定向高精 强模型推理池 Judge，仅覆盖 `1.5K–3K`）**：优先直连内网 内部强模型推理池 `${INTERNAL_LLM_API}`（严禁硬编码/打印密钥，429/5xx 自动回退），聚焦两类最高杠杆对象：① **象限 III 低熵高冲突样本**（精准区分“隐蔽错标”与“推翻模型顽固偏见的黄金纠偏”）；② **终选 10K/20K 集的分层抽检标定**（如每分片 50–100 条）。**强制遵守 [`2610.17158`](https://arxiv.org/abs/2610.17158) 评分格式铁律**：禁用二元通过/不通过（`77%–78%` 顶分平局）与无锚点 `0–100`（有效档位塌缩为 `7–12` 档），改用下表 **5 维锚定 Rubric（每维 1–4 锚点，合成 5–20 离散高分辨分）** 或 **同桶 2–4 条组内 Pairwise 排序**，并辅以工程师人工抽读 50–100 条原始 Transcript 校准：

| Rubric 维度 | 1 分（直接淘汰 / 严重缺陷） | 4 分（黄金示范标杆） |
| :--- | :--- | :--- |
| **1. 根因定位与证据接地** | 盲目猜测、无视报错日志或编造不存在的文件/符号 | 精准引用报错行号与代码上下文，迅速收窄至真实根因 |
| **2. 工具调用必要性** | 大量重复读文件、无意义命令空转或畸形工具调用 | 每次调用均带来新信息或实质状态推进，节奏紧凑 |
| **3. 报错恢复实质性** | 撞错重试不改思路、绕开报错或末步带错强行宣称修复 | 遇真实报错后改变假设、做出实质代码/命令修正并验证通过 |
| **4. 思考-动作-结论自洽性** | `<think>` 规划与实际工具调用/补丁矛盾，或存在逻辑跳跃 | 思考链精炼忠实，关键决策与补丁/最终总结高度一致 |
| **5. 工程洁净与无作弊** | 改测试迎合、禁用 Git 作弊、残留 `pdb/print` 或过度工程 | 最小必要修改、完整回归验证、零作弊与调试残留 |

- **原子交付**：按入选 `source_uuid` 完整导出对应全部 64K 窗口，主训练文件严格保持顶层三字段 `["uuid", "messages", "tools"]`，全部 Tier 0–3 指标与哈希回执写入独立 sidecar，过 `v3_stage5_verify_and_package.py` 3-Gate 验收。

---

### 4.3 现有脚本复用映射与上线前强制防雷门禁

| 落地模块 | 直接复用基础 | 最小必要改造 |
| :--- | :--- | :--- |
| Tier 0 行为/复读/TQS | `v3_p0_rules_and_annotate.py` + 参考脚本 `utils.py` | 新增纯 CPU `tier0_tqs_and_behavior_profile.py`，一次流式产出 `rep_4/8`、TQS 7 子分、Nemotron 7 规则、`error-retry rate` 与 `clean_recovery` 标签 |
| Tier 1 双路 Prefill | 参考脚本 `calc_step_mean_nll.py` + 我方 `run_stage2_full_qwennext.py` | 改造 `calc_step_mean_nll_v2.py`：① 开关控制保留/清空 `reasoning_content`；② 排除 `loss_scale=0.0` 聚合；③ 服务端原地输出标量熵 $H(p_t)$ 与 HES；④ 轻量 sidecar 批量 `fsync` + 多节点工作窃取（每 `TP=8` 节点 `4–8` 并发） |
| Tier 2 多视角 $\mathbb{D}^2$ | `partition_and_d2_curate.py` | 扩展特征提取拼接 `tool_ngram + lang/repo + recovery_type`；导入 Tier 0+1 综合质量初值与单仓硬上限 |
| Tier 3 分级 Judge | `run_stage2_full_qwennext.py` + 强模型推理池 客户端 | 替换提示词为 5 维锚定 Rubric / Pairwise 协议，接入分层抽检与替补替换账本 |

**上线前 5 条强制工程门禁**：
1. **`N=5` 对齐核验**：启动前确认 `vllm-0.32.0-tp8`（`--profile flash-next-256k`）在启用 Chunked Prefill 时 `prompt_logprobs=0` 的长度与 token 索引零漂移；
2. **`N=50` 极端 64K 压测（必做！）**：`Qwen3.8-Flash-Next` 在 `TP=8` 下每卡权重约 `~42 GiB`（含 `ngram_ple`），80GB H100 仅余 `~35–40 GiB/卡` 给 KV/SSM 状态与 `vocab=248,320` 分片 logits（`~4 GB/卡`）；必须先用 50 条 `60K–65K` 真实样本实测 `max_num_batched_tokens=8192/16384` 下的显存峰值、零 OOM 并发度与真实 tok/s，再推算全量排期；
3. **禁止 HTTP 传 `top_logprobs=20`**：标量熵 $H(p_t)$ 仅在 GPU 服务端对监督 span 原地规约，绝不跨网传输逐词分布；
4. **解除逐行 `fsync` 与复制正文的 I/O 陷阱**：仅按 `uuid` 写出 `~300–500 MB` 轻量指标 sidecar，本地盘缓存每 32–64 条批量刷盘；
5. **物理节点与清卡红线**：实时查 `nvidia-smi`、避开同事占卡节点（避开他人在用节点）与 A100 SM80（仅用物理 **SM90 H800/H100**），跑完立即清卡并核验 `0 MiB | FREE`。

---

### 4.4 如何用实证证明“精选 1–2 万打赢随机 2 万与全量 5 万”？（受控消融验证设计）

严格遵守 **Corpus ≠ Benchmark** 与 **Holdout 隔离** 纪律——绝不用池内静态 Val loss 单一吹嘘胜利，必须以**真实目标模型 + 真实外部可执行基准**定胜负：

1. **冻结 5 组受控 SFT 对照臂**（完全相同超参、学习率调度、batch size、Swift `loss_scale` 透传、随机种子与 64K 打包逻辑）：
   - **Arm 0（Baseline）**：未 SFT 的基座 `Qwen3.8-Flash-Next`；
   - **Arm 1（Random-20K）**：从 49.6K Train 池按分片自然比例随机抽 `20,000` 源轨迹；
   - **Arm 2（Naive-Top-NLL-20K）**：仅按裸高 NLL 截 Top `20,000`（反面对照组，验证长度/错轮陷阱）；
   - **Arm 3（Curated-10K & Curated-20K）**：本蓝图 Tier 0–3 产出的 `10,000`（20%）与 `20,000`（40%）黄金子集（同算力步数对比 + 同 Epoch 对比）；
   - **Arm 4（Full-50K）**：全量 `49,572` 源轨迹。
2. **评测矩阵与硬胜出判据（非 Holdout 外部真实基准 + 过程健康度）**：
   - **主战力指标（可执行真实基准，严禁触碰锁定 Holdout）**：SWE-bench Verified（及多语言子集）、Terminal-Bench / 真实命令行与工具调用基准、Repo 级代码任务，统一冻结推理温度、上下文上限与工具框架，同时报告 **`Pass@1`** 与 **`Pass@4`**（验证是否牺牲探索多样性）；
   - **防熵坍缩与 RL 塑性监控**（参考 `CurioSFT` / `Plasticity-Ceiling`）：对比各臂在外部 dev 集上的关键分叉 token 平均熵 $H_{\text{fork}}$、平均回复长度/工具步数（检验是否引发 overthinking 或过早放弃）与非合法工具调用率；
   - **辅助参考指标**：Route-A v2.1 Group-Disjoint Val 集（`639` 源 / `1,075` 段，0 重叠）上剔除 `loss_scale=0.0` 后的 `tool_args` NLL 仅作训练健康观测，不作为主胜出判据；
   - **胜出门槛**：`Curated-20K`（甚至 `Curated-10K`）在**主战力外部可执行基准的 `Pass@1` 与 `Pass@4` 上显著超越 `Random-20K` 与 `Naive-Top-NLL-20K`**，同时在仅用 `20%–40%` 数据与训练步数下**持平或反超 `Full-50K`**，且不出现平均工具步数暴涨、格式退化或分叉熵坍缩；对分差关键题目必须逐题抽读失败原案完成 L1–L4 归因。

---

## 第五部分：已验证事实 vs 待 Pilot 验证假设清单

严格遵循 **Facts ≠ Hypotheses** 纪律，明确区分可直接执行决策的硬事实与必须先经小规模 Pilot 实测的待验假设：

### 一、已验证事实（经代码、磁盘全扫、数学验算与 30 篇文献独立核验）

1. **裸 PPL 存在致命短答与错轮偏置**：本地 `99,631` 条科学题实测 `Spearman(answer_tokens, ppl) = -0.7071`，`<=16 tok` 占全库 Top 1% 的 **`99.90%`**（`996/997`）；本地 `7,728` 条 SWE 轨迹（前 1K / `83,769` 步）实测 `Spearman(num_steps, token_mean_nll) = -0.4549`，报错动作轮 NLL 高 **`+12.4%`**（`0.3093` vs `0.2753`），紧邻恢复轮反而更低（`0.2623` vs `0.2796`）。
2. **模板稀释与 CoT 占比事实**：SWE 轨迹中 `tool_format` 占 `20.83%` token 但平均 NLL 仅 `0.0300`，仅为 `tool_args`（`0.3039`）的 `1/10.1`；我方 9-Corpus Train 集（`49,572` 源 / `77,288` 段 / `~3.437B` tok）中 `reasoning_content` 占 assistant 字符 `38.0%–86.7%`，且全集所有语义质量字段当前均为 `"UNKNOWN"`。
3. **目标模型硬件规格与引擎兼容事实**：`Qwen3.8-Flash-Next` 实测 `180.000B` 总参 / **`335.28 GiB`** BF16 / `6.00B–6.64B` 激活 / `vocab_size = 248,320`，集群标准拓扑为 **`TP=8` on `vllm-0.32.0-tp8`**（原生支持 `prompt_logprobs=0`），Stage-2A 3 节点混合解码实测 `92,486` prompt tok/s（`30.8K`/节点）；绝不可与 `Qwen4-35B-A3B`（`105.87 GiB`, SGLang `DP=4×TP=2`）混算。
4. **前沿 SOTA 核验事实**：TQS（[`2610.13152`](https://arxiv.org/abs/2610.13152)）线性时间零 Judge 击败随机；HES（[`2605.22389`](https://arxiv.org/abs/2605.22389)）Top 20% 追平全量；SWE-Critix（[`2610.13356`](https://arxiv.org/abs/2610.13356)）30B-A3B RL 验证器达 `78%`；`Open-SWE-Traces`（[`2606.16038`](https://arxiv.org/abs/2606.16038)）保留部分未解调试轨提升 SWE-bench Verified（`55.3%→58.1%`）；`The Format is the Filter`（[`2610.17158`](https://arxiv.org/abs/2610.17158)）证实二元 `77%–78%` 平局与 0–100 塌缩至 `7–12` 档；`TACA`（[`2611.11330`](https://arxiv.org/abs/2611.11330)）揭示失败重试工具冗长轨在 RL 中造成负净工具信用。

### 二、待 Pilot 验证假设（全量放量与定稿前必先小样实测）

1. **假设 H1（`TP=8` 64K 零生成 Prefill 真实吞吐与显存水位）**：单节点 `40K–80K` tok/s（3 节点 `4.0–8.0h`）是从 Stage-2A 混合解码（`30.8K`/节点）外推的区间。**验证动作**：先跑 `N=5` 对齐校验 + `N=50` 条 64K 极端长轨迹实测 tok/s 与 OOM 边界并发度。
2. **假设 H2（多轮 Agent 场景下 HES / 残差动作 NLL / Excess Loss / TQS / $\Delta_{\text{think}}$ 的最优权重组合）**：HES 主要在单轮推理验证、Han 的 `error-retry rate` 主要以 held-out CE 为代理指标、AES 原为 RL 长度控制、用单次 Prefill 步级 token 熵趋势近似采样型 `Entropy Trajectory Shape`（[`2603.18940`](https://arxiv.org/abs/2603.18940)）更是工程近似。**验证动作**：抽取 1K–2K 分层 Pilot 集，以 强模型推理池 多维 Rubric + 人工 Transcript 抽检 + 外部非 Holdout dev 集为金标准，标定各分片特征权重与象限阈值（$\tau_H, \tau_c$）。
3. **假设 H3（良性报错-恢复轨迹的精确配比与 `rep_4/8` 分片红线）**：`clean_recovery` 保留 `10%–15%` 与各分片 `rep_8` 阈值是否最优，需在 2K–5K 小规模 Pilot 筛选 + 抽样人工核查误杀率后锁定。
4. **假设 H4（10K vs 20K 子集对后续 RLVR 塑性的影响）**：精选子集是否会在提升 `Pass@1` 的同时保留足够的 `Pass@k` 与分叉熵空间（无熵坍缩），需通过 4.4 节 `Curated-10K` vs `Curated-20K` vs `Random-20K` vs `Full-50K` 实测消融最终裁定。
