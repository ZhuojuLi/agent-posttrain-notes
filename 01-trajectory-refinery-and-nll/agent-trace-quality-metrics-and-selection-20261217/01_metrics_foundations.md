# 后训练 SFT 数据筛选与多轮 Agent 轨迹质量度量：基础与进阶指标体系指南

> 公开整理版 · 2026-12-17。环境路径、内部服务地址与私有分片代号已泛化脱敏；详细核验与跨分册导航见 [总纲 README.md](README.md)。


> **核心目标问题**：手头已有 **50,000 条已清洗的多轮 Agent / Code SFT 轨迹**（单条最长可达 64K token 或包含切窗片段），如何从中筛选出对目标模型（如 `Qwen3.8-Flash-Next`）边际收益最高的 **10,000–20,000 条黄金子集**？同时避免把昂贵的 Frontier LLM-Judge 预算浪费在“模型早就会”的简单冗余样本或“怎么训也学不会”的噪声垃圾上。

---

## 导读：四层漏斗全景视角

在工业级后训练中，**没有任何单一指标能同时度量“难度、干净度、过程质量与覆盖多样性”**。正确的做法是按计算成本从低到高构建**四层漏斗（Tiered Funnel）**，把每一分算力花在刀刃上：

```text
[50,000 条已清洗 Agent/Code 轨迹]
        │
        ▼  Layer 0｜零成本纯 CPU 轨迹结构与行为画像（分钟级，0 GPU）
        │  剔除退化复读(rep_8)、无效死循环、尾步带错结束、零观察接地、低效切窗残片
        ▼  (~42,000–45,000 条结构健康轨迹)
        │
        ▼  Layer 1｜单次 Teacher-Forcing Prefill 零生成打分（极低 GPU 成本）
        │  目标模型 + 可选参考模型一次前向：字段级 NLL/PPL、Token Entropy、IFD、Excess Loss
        │  配合 500–2,000 条沙盒锚点做 On-Policy Pass@k 标定 ZPD 区间
        ▼  ├─► 剔除「低 NLL + 低熵」冗余已掌握样本（仅保留 10%–15% 基础锚点）
        │  ├─► 剔除「双高不可约损失 / IFD > 1」噪声、格式错配与乱码样本
        │  └─► 仅将 ~2,000–3,000 条「高 NLL + 低熵」自信冲突灰区送入 Frontier LLM-Judge 精准仲裁
        ▼  (~22,000–28,000 条高学习价值候选池)
        │
        ▼  Layer 2｜多样性 × 难度联合核心集抽样（纯 CPU，分钟级）
        │  任务语义 + 代码 AST + 工具序列三视角融合向量 → D² Pruning / 带权 Facility Location
        │  + 难度金字塔分层配比 + 单仓库占比硬上限 + TV 分布漂移审计
        ▼
[10,000–20,000 条高杠杆 SFT 黄金子集]  ──► 省下 90%+ Judge 费用，最大化模型能力增量
```

下文将从**零基础直觉与精确数学**出发，循序渐进拆解每一层指标的本质、公式、工程用法与 64K 多轮 Agent 场景下的致命陷阱。

---

## 一、从零到一：基础指标的直觉与数学基石

### 1.1 Token 对数概率、NLL 与 PPL：给工程师的物理直觉

自回归大语言模型（LLM）在每一个位置 $t$ 做的事情其实非常简单：给定前面的所有上文 $c_{<t} = (x, y_{<t})$（包含系统提示、用户问题、历史多轮工具交互与当前已生成的前缀），模型在词表 $\mathcal{V}$（例如 Qwen3 系列约 $151{,}936$，而 **`Qwen3.8-Flash-Next` 实测词表高达 $|\mathcal{V}| = 248{,}320$**）上输出一个概率分布 $p_\theta(\cdot \mid c_{<t})$，然后看看**标准答案（教师轨迹）实际写下的那个 token $y_t$**，自己给了它多高的概率 $p_\theta(y_t \mid c_{<t})$。

#### 1. 三个核心定义与精确公式

1. **Token 级负对数似然（Token NLL / Surprisal，惊奇度）**：
   $$\ell_t = -\ln p_\theta(y_t \mid x, y_{<t}) \in [0, +\infty)$$
   - **单位说明**：PyTorch 交叉熵损失、vLLM / SGLang 接口返回的 `logprob` 均默认采用**自然对数 $\ln$**（信息论单位为 **nats**；若换算为以 2 为底的 **bits**，除以 $\ln 2 \approx 0.6931$ 即可，即 $1\text{ nat} \approx 1.4427\text{ bits}$）。
   - **直觉**：$\ell_t$ 衡量的是“**模型看到教师写下 $y_t$ 时有多吃惊**”。模型越笃定 $y_t$（$p \to 1$），惊奇度越趋近于 $0$；模型越觉得不可能（$p \to 0$），惊奇度趋向 $+\infty$。

2. **序列级平均 NLL（Sequence Mean NLL / Cross-Entropy Loss）**：
   在 SFT 中，我们只对需要模型学习的监督区域（即损失掩码 $m_t = 1$ 的 assistant 输出 token，不包括 user prompt 和 tool observation）求平均：
   $$\text{NLL}_\theta(y \mid x) = \frac{1}{|M|} \sum_{t=1}^{T} m_t \cdot \ell_t = -\frac{1}{|M|} \sum_{t: m_t=1} \ln p_\theta(y_t \mid x, y_{<t}), \qquad |M| = \sum_{t=1}^{T} m_t$$
   > **与 SFT 训练的直接关系**：你在训练日志里看到的 `train/loss`，在标准等权 SFT 下就是这个 $\text{NLL}_\theta(y \mid x)$！

3. **困惑度（Perplexity, PPL）**：
   $$\text{PPL}_\theta(y \mid x) = \exp\bigl(\text{NLL}_\theta(y \mid x)\bigr) = \left( \prod_{t: m_t=1} p_\theta(y_t \mid x, y_{<t}) \right)^{-\frac{1}{|M|}} \in [1, +\infty)$$
   - **核心物理直觉（等效均匀分支因子，Effective Branching Factor）**：PPL 并不是一个抽象指数，它是目标 token 概率的**几何平均数的倒数**。
   - **举个最通俗的例子**：如果某段代码的 $\text{PPL} = 4.0$，意味着模型在预测这段代码的每一个 token 时，平均而言**等价于在 4 个等概率候选词里抓阄**（平均每步猜对概率为 $1/4 = 25\%$）。如果 $\text{PPL} = 1.05$，说明模型几乎每一步都 95% 胸有成竹，近乎倒背如流。

#### 2. 工程师必背的“数值手感速查表”

拿到一个 NLL 或 PPL 数字时，立刻把它翻译成“预测概率”与“几选一”：

| NLL（nats） | 等效单步概率 $p = e^{-\text{NLL}}$ | PPL $= e^{\text{NLL}}$（等效几选一） | 工程直觉与在 Agent/Code 轨迹中的典型对应 |
| :---: | :---: | :---: | :--- |
| **0.05** | **95.1%** | **1.05** | 几乎背熟：JSON 花括号/键名、固定 boilerplate、常见 `import`、客套结束语 |
| **0.10** | **90.5%** | **1.11** | 极度熟练：常规代码语法补全、模型早已掌握的简单任务（**高度冗余区**） |
| **0.30** | **74.1%** | **1.35** | 熟练且略有措辞自由度：常规 bash 命令参数、顺滑的常规推理衔接 |
| **0.50** | **60.7%** | **1.65** | 轻度犹豫：中等难度完整轨迹的**整体均值**常落在此处（单步有局部高峰） |
| **1.00** | **36.8%** | **2.72** | 明确分叉（~3 选 1）：多轮 Agent 选择工具、决定排查方向的关键决策步 |
| **1.50** | **22.3%** | **4.48** | 显著困难（~4–5 选 1）：较陌生库 API、复杂 bug 根因定位、非平凡算法转折 |
| **2.30** | **10.0%** | **10.0** | 10 选 1 高度意外：关键核心洞察，或开始出现风格/约定分歧 |
| **3.00** | **4.98%** | **20.1** | **< 5% 概率警报线**（常见 `high_nll_threshold=3.0`）：模型强烈意外的异常点 |
| **5.00** | **0.67%** | **148.4** | 极度意外：大概率是随机哈希/UUID/路径、协议 OOD、幻觉错误或标签噪声 |
| **10.00** | **0.0045%** | **22,026** | 几乎零概率：乱码、tokenizer 边界断裂、上下文污染或严重逻辑错乱 |

> **关键细节**：NLL 是线性可加的（适合求均值、分位数、相减算差分），而 PPL 是指数放大的（$\text{NLL}$ 从 $2 \to 5$ 只增了 $3$，PPL 却从 $7.4$ 暴涨到 $148.4$）。因此**统计聚合（均值、标准差、相减、分桶）务必在 NLL 空间完成，最后展示给人类看直觉时再取 $\exp$ 转为 PPL**——千万不要先算每步 PPL 再对 PPL 求算术平均，否则一个异常高 PPL 步会直接把整条轨迹炸飞！

#### 3. Teacher-Forcing Prefill vs Autoregressive Generation

计算上述 NLL/PPL 时，只需要一次 **Teacher-Forcing Prefill（零生成单次前向）**，而不需要让模型逐字生成。两者的底层机理与适用场景天差地别：

| 维度 | Teacher-Forcing Prefill（零生成前向） | Autoregressive Generation（自回归 Rollout） |
| :--- | :--- | :--- |
| **执行方式** | 把完整历史 + 教师轨迹一次性送入模型，利用因果注意力掩码**单次并行前向**算出全部 $T$ 个位置的 $\log p_\theta(y_t \mid x, y_{<t})$（vLLM/SGLang 传 `max_tokens=1, prompt_logprobs=...`） | 从初始问题出发，逐 token 串行解码 $\hat{y}_t \sim p_\theta(\cdot \mid x, \hat{y}_{<t})$，每轮调用真实工具/Docker 沙盒拿到环境反馈后再继续生成 |
| **硬件瓶颈** | **Compute-bound**（计算密集），Tensor Core 满载，吞吐极高 | **Memory-bandwidth-bound**（显存带宽受限），每生成 1 个 token 需重读整套权重与 KV Cache，且受沙盒 I/O 阻塞 |
| **相对成本** | **$1\times$ 基准**（50K 条轨迹可在集群上小时级全扫完） | **$20\times \text{–} 100\times$**（做 Pass@4 更是再乘 $4\times$，且大量静态外部语料无沙盒可跑） |
| **能测什么** | 模型对**给定教师路径每一步**的静态惊奇度、不确定性分布（熵）与局部能力盲区 | 模型**自己独立走完闭环**的真实成功率（Pass@k），以及**暴露偏差（Exposure Bias）**——前一步走歪引发后面雪崩 |
| **核心盲区** | 每一步都“站在教师的肩膀上”（条件在教师正确前缀 $y_{<t}$），看不到模型自己跑偏后的滚雪球误差 | 成本极高；若无过程验证，在离散小答案空间可能把盲猜蒙对误判为能力已达标 |

**工程定位**：Prefill 是 **50K 全量一筛的低成本雷达**；Autoregressive Rollout 是 **500–2,000 条标定集与高危复检的精密显微镜**。

---

### 1.2 条件 PPL vs 无条件 PPL 与 IFD（Instruction-Following Difficulty）

#### 为什么不能直接用条件 $\text{PPL}(y \mid x)$ 排难度？

假设有两条轨迹：
- **轨迹 A**：目标回复里充斥着冷门私有仓库路径（`/srv/acme_v4/k8s_crd_9f3a.yaml`）、罕见正则与大量生僻符号。哪怕不给问题 $x$，这段文本自身就极难预测（无条件 $\text{PPL}(y) = 18.0$）；给了问题 $x$ 后，因为路径已经在问题里提过，条件 $\text{PPL}(y \mid x)$ 降到了 $3.0$。
- **轨迹 B**：目标回复是再正常不过的 Python/Bash 排查代码，语言本身极流畅（无条件 $\text{PPL}(y) = 2.5$）；但“结合报错日志 $x$ 想到去检查这个隐藏配置”对模型很难，给了问题 $x$ 后条件 $\text{PPL}(y \mid x)$ 仍高达 $2.2$。

如果直接按 $\text{PPL}(y \mid x)$ 从高到低排序，**轨迹 A（3.0）会被排在轨迹 B（2.2）前面**——你挑出来的不是“真难题”，而是“文本本身长得怪”的样本！

#### IFD 精确公式与信息论本质

**Cherry LLM**（Li et al., NAACL 2024, arXiv:2308.12032, *"From Quantity to Quality: Boosting LLM Performance with Self-Guided Data Selection for Instruction Tuning"*）提出 **IFD（Instruction-Following Difficulty）** 来剔除文本固有怪异度，随后 **Superfiltering**（Li et al., ACL 2024, arXiv:2402.00530）进一步证明小代理模型与大目标模型在 IFD 排序上具有强一致性（Weak-to-Strong Perplexity Consistency）。

给定指令 $Q$ 和包含 $N$ 个 token 的回答 $A$：
- **条件回答分数（Conditioned Answer Score）**：$s_\theta(A \mid Q) = \text{NLL}_\theta(A \mid Q) = -\frac{1}{N}\sum_{i=1}^{N}\ln p_\theta(a_i \mid Q, a_{<i})$
- **直接/无条件回答分数（Direct Answer Score）**：$s_\theta(A) = \text{NLL}_\theta(A) = -\frac{1}{N}\sum_{i=1}^{N}\ln p_\theta(a_i \mid a_{<i})$

IFD 在论文与工程实践中存在两个常见变体（注意：**两者仅共享相同的错配红线 $\text{IFD}=1.0$，排序并不严格单调等价**——Loss 比值对整体缩放不变，而 PPL 比值只取决于绝对 NLL 差值即每 token 负点互信息）：
1. **Loss 比值形式（Cherry LLM 原论文记号）**：
   $$\text{IFD}_{\text{loss}}(Q, A) = \frac{s_\theta(A \mid Q)}{s_\theta(A)} = \frac{\text{NLL}_\theta(A \mid Q)}{\text{NLL}_\theta(A)}$$
2. **PPL 比值形式（社区常见实现，与负点互信息直接等价）**：
   $$\text{IFD}_{\text{ppl}}(Q, A) = \frac{\text{PPL}_\theta(A \mid Q)}{\text{PPL}_\theta(A)} = \exp\Bigl(\text{NLL}_\theta(A \mid Q) - \text{NLL}_\theta(A)\Bigr) = \exp\left(-\frac{1}{N}\text{PMI}_\theta(Q; A)\right)$$
   其中 $\text{PMI}_\theta(Q; A) = \ln \frac{p_\theta(A \mid Q)}{p_\theta(A)}$ 是指令与回答的逐样本点互信息。举例来说，$(s_{\text{cond}}, s_{\text{direct}})=(0.4, 0.5)$ 与 $(2.0, 2.5)$ 的 $\text{IFD}_{\text{loss}}$ 均为 $0.80$，但 $\text{IFD}_{\text{ppl}}$ 分别为 $e^{-0.1}\approx 0.905$ 与 $e^{-0.5}\approx 0.607$；工程落地时应全池固定使用同一种定义。

#### 三区间物理判读（两种形式共享完全相同的红线 $\text{IFD} = 1.0$！）

因为对任意正数 $a, b > 0$，恒有 $a / b > 1 \iff e^a / e^b > 1 \iff a > b$：

| IFD 区间 | 数学含义 | 物理解读 | 选样策略 |
| :--- | :--- | :--- | :--- |
| **低 IFD**（如 $\text{IFD}_{\text{loss}} < 0.3$） | $\text{NLL}(A \mid Q) \ll \text{NLL}(A)$ | 指令 $Q$ 让模型毫不费力地就推出了 $A$（包括直接复述输入、模型已烂熟于心的套路） | **冗余/太简单**，大幅裁剪 |
| **中高 IFD**（如 $0.5 \text{–} 0.95$，具体视分位数定） | $\text{NLL}(A \mid Q) < \text{NLL}(A)$ 但依然接近 | 指令 $Q$ 确实在起正向引导作用，但即使给了 $Q$，模型仍然难以轻松生成 $A$——**真正的指令遵循/条件推理难题（Cherry 样本）** | **高优先核心候选** |
| **$\text{IFD} > 1.0$（警报红线！）** | $\text{NLL}(A \mid Q) > \text{NLL}(A)$（条件互信息为负！） | **给了指令 $Q$ 之后，模型反而更难预测 $A$！** 指令不仅没帮忙，反而在“阻碍”回答出现——强烈指向**答非所问、指令-回答错配、脏标注或幻觉** | **直接过滤或隔离审查** |

#### 多轮 Agent 轨迹的 IFD 改造关键

**切忌把多轮 Agent 的所有 assistant 轮次拼成一坨去算无条件 $\text{PPL}(A)$！** 因为第 $k$ 轮动作 $a_k$ 高度依赖第 $k-1$ 轮工具返回的环境观察 $o_{k-1}$（例如报错行号、搜索结果）。一旦剥离全部工具观察，正常动作的无条件 PPL 会失真暴涨。

在多轮 Agent 中，更合理的局部推广是**单步条件对比（Step-IFD）**与**观察信息增益（Observation PMI）**：
$$\text{IFD}_{\text{step}}(k) = \frac{\text{NLL}_\theta(a_k \mid h_{<k}, o_{k-1})}{\text{NLL}_\theta(a_k \mid \text{tool\_schema})}, \qquad \Delta_{\text{obs}}(k) = \text{NLL}_\theta(a_k \mid h_{<k}) - \text{NLL}_\theta(a_k \mid h_{<k}, o_{k-1})$$
- 如果 $\Delta_{\text{obs}}(k) \le 0$（看到新工具输出 $o_{k-1}$ 反而对下一步动作毫无帮助甚至更意外），往往意味着该轮工具调用是无效废步，或者 Agent 无视工具结果在“盲目发散”。

---

### 1.3 Token 熵 $H(p_t)$ 与 Surprisal（NLL）的 $2\times 2$ 黄金诊断矩阵

只看 NLL 有一个根本盲区：**NLL 只看了标准答案 $y_t$ 这一根柱子的高度，完全不知道模型其余 15 万个词的概率是怎么分布的**。

同样是 $\ell_t = 3.0$（模型给教师 token $y_t$ 的概率只有 $5\%$），以下两种心理状态截然不同：
- **状态 A（模型极度犹豫）**：模型把概率均摊给了 20 个工具或变量名，每个都是 $5\%$——模型诚实地表示“这里有多个合理分支，我不知道选哪条路”。
- **状态 B（模型极度固执地反对）**：模型给了另一个完全不同的动作 $94\%$ 的概率，只给教师答案 $5\%$——**模型自信地认为教师写错了（或者模型自己有着根深蒂固的错误先验）**！

#### 精确公式：Shannon Entropy 与工程近似

在位置 $t$，记模型的预测分布为 $p_t(v) = p_\theta(v \mid x, y_{<t})$：
- **Surprisal（单点惊奇度 / NLL）**：只看标准答案 $y_t$：
  $$\ell_t = -\ln p_t(y_t)$$
- **Token 香农熵（Shannon Entropy）**：度量模型自身预测分布的弥散程度（**完全不依赖标准答案 $y_t$**）：
  $$H(p_t) = -\sum_{v \in \mathcal{V}} p_t(v) \ln p_t(v) \in [0, \ln |\mathcal{V}|]$$
  - 当 $H(p_t) = 0$：模型 100% 押注单一 token；
  - 当 $H(p_t) = \ln K$：模型等价于在 $K$ 个候选间均匀犹豫（例如 $H = 0.693 \approx \ln 2$ 对应 2 选 1，$H = 1.61 \approx \ln 5$ 对应 5 选 1）。
- **推理端工程注意（Top-$K$ 截断熵 vs 全词表精确熵）**：
  - 若直接调用标准 OpenAI 兼容接口仅拉回 Top-$K$（如 $K=20$）logprobs，截断熵 $H_{\text{top-}K}(p_t) = -\sum_{i=1}^{K} p_{(i)} \ln p_{(i)}$ 在剩余概率质量 $p_{\text{rem}} = 1 - \sum_{i=1}^{K} p_{(i)}$ 很小时是极精确的下界；但遇到高熵平坦分布（$p_{\text{rem}} > 0.2$）时会低估真实熵。
  - **推荐做法**：在本地 vLLM / SGLang 评分脚本中，于 logits 刚做完 softmax 的 GPU 端直接规约算出全词表精确标量 $H(p_t)$ 随每个 token 返回（每 token 只多传输 1 个 float32，几乎零额外开销）。

#### “80/20 分叉法则”的实证支撑

Wang et al.（2025，清华大学与阿里 Qwen 团队，*"Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning"*）在推理轨迹上揭示了一个关键结构现象：
- 一条推理轨迹中约 **80% 的 token 属于低熵执行/填空 token**（沿着已确定思路机械补全）；
- 真正决定思路走向、触发探索与反思的是约 **20% 的高熵少数分叉 token（Forking Tokens）**。在 RLVR 中仅对这 20% 高熵分叉 token 做策略更新，就能在大尺寸模型（如 Qwen3-14B / 32B）上显著超越全量 token 更新，而只训 80% 低熵 token 则会导致推理能力急剧崩塌。

这一发现对 SFT 选样同样具有穿透性意义：**衡量一条轨迹的“含金量”，看的不是它有多长，而是它在高熵分叉决策点上提供了多少高质量、可学习的示范！**

#### Surprisal（NLL）× Entropy（$H$）的 $2\times 2$ 黄金诊断矩阵

| | **低熵 Low $H(p_t)$（模型很自信）** | **高熵 High $H(p_t)$（模型很犹豫 / 策略分叉点）** |
| :--- | :--- | :--- |
| **低 NLL**<br>（模型与教师一致） | **【象限 I：已掌握 / 高度冗余】**<br>模型胸有成竹且与教师完全一致（如 $H < 0.2,\ \ell < 0.2$）。<br>*典型*：样板语法、常规套路、简单题。<br>**选样决策**：**大比例裁剪**（仅留 10%–15% 锚点维持分布稳定，绝不浪费 Judge）。 | **【象限 II：弱自信正确 / 摇摆命中】**<br>模型在多个选项间摇摆（如 $0.38$ vs $0.35$），教师恰好与模型的 Top-1 一致。<br>*典型*：边界思路选型、尚未稳固的推理拐点。<br>**选样决策**：**中高价值**（用于加固决策边界、降低推理方差）。 |
| **高 NLL**<br>（模型与教师分歧大） | **【象限 III：自信冲突 — 高危双刃剑！】**<br>模型笃定另一个答案（如 Top-1 占 $92\%$），但教师给了概率仅 $1\%$ 的 token！<br>**必然分裂为两种截然相反的来源**：<br>① **脏数据/错误/OOD 约定**：标签 bug、教师走错步、不同框架工具格式差异；<br>② **反直觉黄金纠偏**：模型存在顽固错误先验，教师给出了真正的关键根因/冷门正解。<br>**选样决策**：**绝不盲选、绝不一刀切全删！** 用 Excess Loss 初步劈开，剩余少量核心灰区**优先分配给 Frontier LLM-Judge 仲裁**。 | **【象限 IV：真正的能力盲区 / ZPD 黄金学习区】**<br>模型“自知不知道”（多个工具/策略分布平坦），而教师给出了清晰、可验证的前进路径。<br>*典型*：复杂跨文件排错策略、多步规划转折、新组合工具用法。<br>**选样决策**：**最高 SFT 边际收益区！** 只要轨迹过程结构健康、非不可约噪声，应作为 10K–20K 子集的绝对主力优先入选。 |

> **一个极实用的衍生指标——带低熵门控的自信冲突度（Overconfident Disagreement）**：
> $$\text{Conflict}_t = \max\bigl(0,\ \ell_t - H(p_t)\bigr), \qquad \text{Quadrant-III Gate}:\ H(p_t) < \tau_H \ \land\ \text{Conflict}_t > \tau_c$$
> 数学上，当模型处于均匀犹豫状态（如 10 选 1 均摊，$p=0.1$）时，$\ell_t = H(p_t) = \ln 10$，恰好 $\text{Conflict}_t = 0$；而模型以高概率错押另一答案时，$\ell_t$ 极大且 $H(p_t)$ 极小，$\text{Conflict}_t$ 骤升。**工程防坑**：必须同时叠加上界门控 $H(p_t) < \tau_H$（如 $\tau_H \approx 0.5$），因为在高熵平坦分布（如 $H=2.0$）下若教师写下极冷门远尾词（$p=10^{-4},\ \ell_t\approx 9.2$），$\ell_t - H(p_t)$ 同样会很大；加上低熵门控才能严格把“象限 III 自信冲突”与“高熵远尾异常”干净劈开。

---

### 1.4 多轮 Agent 轨迹的层级聚合与字段解剖

把单轮文本的 Mean NLL 直接套到 64K 多轮 Agent 轨迹上，是工业界最常见的失败根源之一。

#### 1. 为什么 Mean Trajectory NLL 会彻底淹没关键决策？（量化稀释算例）

设想一条 20 轮、共 **12,000 个监督 token** 的高质量 SWE 排错轨迹：
- 其中 **11,400 个 token（95%）** 是大段读取后的代码抄写、常规 diff 上下文、JSON 结构符、客套总结，平均 $\text{NLL} = 0.12$；
- 真正决定成败的 **3 个关键决策点**（定位隐藏异步竞态根因、构造精准复现命令、写出 15 行核心补丁）仅占 **600 个 token（5%）**，平均 $\text{NLL} = 2.80$。

算一下它的**全局均值 NLL**：
$$\overline{\text{NLL}}_{\text{traj}} = \frac{11400 \times 0.12 + 600 \times 2.80}{12000} = \frac{1368 + 1680}{12000} = \mathbf{0.254}$$
而另一条毫无价值、全程啰嗦空转但只有 1,000 token（均值 $0.30$）的水轨迹，按全局 Mean NLL 居然稳赢这条 12K 黄金排错轨迹！而如果我们看 **Top-5% Token Mean NLL（2.80）** 或 **Top-10% Token Mean NLL（若其余背景均值为平坦 $0.12$ 则精确为 $\frac{600\times 2.80 + 600\times 0.12}{1200}=\mathbf{1.46}$；若背景次高 5% 尾部约 $0.30$ 则约 $\mathbf{1.55}$）**，两者瞬间拉开数倍差距。

#### 2. 多轮轨迹推荐聚合体系（尾部 + 轮次 + 字段三维切分）

1. **Token 尾部与分布聚合（Tail Aggregation）**：
   - **Top-$K\%$ Token Mean NLL**（推荐 $K \in \{10\%, 20\%\}$，与“20% 高熵分叉 token”呼应，抵抗长度稀释）；
   - **High-NLL Token Fraction**：$\text{Frac}_{>\tau} = \frac{1}{|M|}\sum_{t \in M}\mathbb{I}(\ell_t > \tau)$，常用双阈值 $\tau = 2.0$（中高度惊奇密度）与 $\tau = 3.0$（严重异常密度）；
   - **High-Entropy Token NLL**：只对全轨迹中熵排名前 20% 的 token 计算平均 NLL，直接精准度量**“模型在关键分叉点上的平均失误度”**！

2. **轮次级聚合（Step-level Aggregation）**：
   - 先对每个监督 Assistant 轮次 $s \in \{1, \dots, S\}$ 单独计算该轮均值 $\text{NLL}_s$ 与熵 $H_s$；
   - 跨轮次取 **$\text{p75}(\text{NLL}_s)$、$\text{p90}(\text{NLL}_s)$、$\max_s \text{NLL}_s$** 以及 **高难轮次计数** $\#\{s : \text{NLL}_s > \tau_{\text{step}}\}$。
   - 特别建议加权关注**前中期定调轮次（Early-to-Mid Strategic Turns）**，而非单纯把最后一步收尾总结混为一谈。

3. **字段级归因解剖（Field-level Attribution）**：
   每轮多轮 Thinking Agent 输出天然由 4 个语义功能截然不同的字段构成，必须通过字符/token 偏移对齐分开统计：

   | 字段区域 | Token 占比 | 典型 NLL / 熵特性 | 核心度量含义与防雷点 |
   | :--- | :---: | :--- | :--- |
   | **`reasoning_content`**（`<think>` 思考链） | 高（常占 50%–80%） | 自由度高、风格敏感，易被长段复述拉低均值 | 衡量**推演与反思路径的陌生度**；极易受不同教师文风影响，不能单独用于跨源难度排序 |
   | **`tool_name`**（工具名） | 极低（1–5 tokens/轮） | **策略含金量密度最高！** | 衡量**行动策略选择难度**（选 `edit` 还是 `pytest` 还是 `grep`）；在整轮均值中几乎隐身，必须单独提取统计！ |
   | **`tool_arguments`**（命令 / 路径 / 代码补丁） | 中高 | 内部高度异质：JSON 键名/引号 $\text{NLL} \approx 0.01$，语义代码/命令决定核心能力，哈希/随机路径易虚高 | **最硬核的可执行技能载荷**；理想做法是剥离 JSON 骨架符号并掩码随机哈希后再算载荷 NLL |
   | **`content`**（面向用户的最终回复/阶段陈述） | 中低 | 偏语言表达与总结格式 | 衡量**最终结论归纳与呈现对齐度**，单独过高常提示格式/语言风格 OOD |

#### 3. 【核心分水岭】保留 `reasoning_content` vs 清空/掩码 `reasoning_content`——测的是两个完全不同的东西！

这是多轮 Thinking Agent 评测与选样中**最容易被忽略、却最具决定性**的数学差异。设第 $k$ 轮包含思考链 $r_k$ 与工具动作 $a_k$：

- **模式 A：保留思考链（Reasoning-Conditioned Prefill）**
  $$\text{NLL}_{\text{with-think}}(a_k) = \text{NLL}_\theta\bigl(a_k \mid Q, h_{<k}^{\text{with } r}, r_k\bigr)$$
  - **物理意义**：模型在**已经完整读完教师当轮 `<think>`（里面往往已经写明了要改哪个文件、敲哪条命令）**之后，再预测动作 $a_k$ 有多意外。
  - **致命失真——思考链条件塌缩（Reasoning-Conditioned Collapse）**：因为 $r_k$ 已经剧透了答案，模型此时做的不是“解题决策”，而是“**照着 `<think>` 抄写成 JSON 工具调用的阅读理解**”！哪怕一道极难的 SWE 题，动作 NLL 也会瞬间塌缩到 $0.05\text{–}0.15$，让你误以为模型“早就会了”！
  - **正确用途**：**一致性排雷器！** 如果给了教师的完整思考链 $r_k$，动作 $a_k$ 的 NLL 依然极高，说明**想的和做的严重自相矛盾**（思考说改 A 文件，工具调用却改了 B 文件，或参数格式损坏）——这是定位逻辑断裂轨迹的利器。

- **模式 B：清空/掩码历史与当轮 `reasoning_content`（Reasoning-Masked / Action-Only Prefill）**
  $$\text{NLL}_{\text{no-think}}(a_k) = \text{NLL}_\theta\bigl(a_k \mid Q, a_{<k}, o_{<k}\bigr)$$
  - **物理意义**：剥离教师的内心独白剧透，直接考验模型**仅凭任务目标与历史环境交互 $(a_{<k}, o_{<k})$，能否直觉预测出下一步正确动作 $a_k$**（即裸策略惊奇度 Policy Surprisal）。
  - **核心优势**：
    1. 彻底消除思考剧透塌缩，真实暴露每一步行动决策的难度；
    2. **天然跨教师公平**：无论数据来自 DeepSeek、Claude、GLM 还是无 CoT 轨迹（思考链文风、长短差异极大），动作与环境交互骨架的口径完全一致，适合全池统一横向排序！

- **模式 C：双视角联合——思考链功能增益（CoT Utility Gain, $\Delta_{\text{CoT}}$）**
  如果预算允许跑双模式（仅 $2\times$ 单次 Prefill，仍远低于生成成本），相减即可直接量化**这条思考链本身有没有用**：
  $$\Delta_{\text{CoT}}(a_k) = \text{NLL}_{\text{no-think}}(a_k) - \text{NLL}_{\text{with-think}}(a_k)$$
  - **$\Delta_{\text{CoT}} \gg 0$**：思考链实打实大幅降低了正确动作的不确定性 $\implies$ **高含金量真思考链**；
  - **$\Delta_{\text{CoT}} \approx 0$ 且两者皆低**：不思考也能直接做对 $\implies$ 过度思考/废话 CoT；
  - **$\Delta_{\text{CoT}} < 0$**：加上思考链反而让正确动作更难预测 $\implies$ **有害/带偏/幻觉 CoT，直接淘汰！**

---

## 二、超越原始 NLL：可学习性、梯度影响力与 On-Policy 指标

### 2.1 为什么“无脑选 Top-PPL / 最难样本”一定会灾难性翻车？

许多初学者拿到 NLL/PPL 后的第一反应是：“按 PPL 从高到低截前 15,000 条，专挑模型最不会的训！”——在真实 50K 工业语料上，这种 **Hardest-First 策略几乎必定导致模型退步**。

根本原因在于数据边际收益与原始 NLL 之间呈经典的 **倒 U 型（Goldilocks / ZPD）曲线**：

```text
  SFT 边际能力增益
       ▲
       │               ╭───────╮
       │             ╭─╯  ZPD  ╰─╮   ← 黄金选样带：模型尚未掌握、
       │           ╭─╯  黄金区间  ╰─╮    但具备先验基础且信号干净可学
       │         ╭─╯               ╰─╮
       │       ╭─╯                   ╰──╮
       │    ╭──╯                        ╰───╮
       │ ───╯                               ╰───────► 负增益/破坏分布！
       └────┴─────────────────────────┴──────────────► 原始 NLL / PPL
         低 NLL（<0.15）           中高 NLL          极高 NLL 尾部（Top 5%–10%）
       [已掌握/冗余区]           [可学习难题区]       [残余错标/OOD格式/随机串/跳跃黑箱]
```

**极高 NLL 尾部为什么有毒？** 哪怕经过前期规则清洗，50K 语料中 Top 5%–10% 最高 NLL 轨迹仍会被四类毒物垄断：
1. **隐蔽残余错误**：未触发报错但逻辑错误的补丁、教师幻觉出的假参数、错误结论；
2. **协议与格式 OOD**：跨数据源残留的怪异系统提示、非标工具包装、非常规编码转义；
3. **高随机性不可压缩字面量**：长哈希串、UUID、随机测试数据、二进制/压缩输出；
4. **超跨度不可学习步骤**：教师跳过了 5 步关键推导直接拍出结果，目标模型缺乏前置桥梁只能死记硬背（引发过拟合）。

**理论佐证**：Sorscher et al.（NeurIPS 2022, *"Beyond Neural Scaling Laws: Beating Power Law Scaling via Data Pruning"*）从解析理论上证明了数据裁剪存在明确的**相变（Phase Transition）**——最优难度策略并非永远取最难，而是高度依赖数据充裕度与噪声水平：在数据受限或存在噪声时，盲目保留最难/离群样本会严重拖垮泛化误差，必须剔除不可学习的极端高难尾部。

**核心结论**：原始 NLL 把**“模型还不会的黄金难题”**与**“谁也学不会的垃圾噪声”**死死粘在一起。要把它们劈开，必须引入**可学习性（Learnability）**维度。

---

### 2.2 Excess Loss / 参考模型差分（RHO-Loss & Rho-1）

区分“黄金难题”与“不可约噪声”最简洁、工业界性价比最高的数学工具，就是引入第二个模型——**参考模型（Reference / Strong Model）$\theta_{\text{ref}}$**，用两者的损失之差代替绝对损失。

#### 1. 精确理论与公式

- **样本级 RHO-Loss（Reducible Holdout Loss）**（Mindermann et al., ICML 2022, *"Prioritized Training on Points that are Learnable, Worth Learning, and not yet Learnt"*）：
  $$\text{RHO-Loss}(x, y) = \underbrace{\mathcal{L}(y \mid x; \theta_{\text{target}})}_{\text{目标模型当前损失（Not yet learnt）}} - \underbrace{\mathcal{L}(y \mid x; \theta_{\text{ref}})}_{\text{不可约损失（Irreducible Loss：是否干净/可学）}}$$
- **Token 级 Excess Loss（Rho-1 Selective Language Modeling）**（Lin et al., NeurIPS 2024, *"Rho-1: Not All Tokens Are What You Need"*）：
  将这一思想下沉到每一个 token $t$：
  $$\text{ExcessLoss}_t = \ell_{\theta_{\text{target}}}(y_t \mid x, y_{<t}) - \ell_{\theta_{\text{ref}}}(y_t \mid x, y_{<t})$$
  在多轮 Agent 选样中，你可以对每条轨迹计算**正向超额损失均值**、**Top-20% Token Excess Loss** 或 **动作字段 Excess Loss**。

#### 2. 四象限精准分流表

| 目标模型 $\mathcal{L}_{\text{target}}$ | 参考/强模型 $\mathcal{L}_{\text{ref}}$ | Excess Loss ($\Delta = \mathcal{L}_{\text{target}} - \mathcal{L}_{\text{ref}}$) | 物理本质 | 选样处置 |
| :---: | :---: | :---: | :--- | :--- |
| 低 | 低 | $\approx 0$ | 大家都已掌握（基础语法/简单题） | 淘汰（留少量锚点） |
| **高** | **低** | **显著为正（$\Delta \gg 0$）** | **可学黄金难题！** 强参考模型认为这条决策顺理成章、干净清晰，唯独目标模型还没学会 | **最高优先级入选！** |
| 高 | 高 | $\approx 0$ 或微弱 | **不可约噪声 / 脏轨迹 / 随机哈希 / 怪异格式**（连强参考模型都一脸懵） | **坚决剔除或隔离** |
| 低 | 高 | 显著为负（$\Delta < 0$） | 目标模型专属记忆样本，或与参考模型风格/领域分布不一致 | 核查数据泄漏或风格偏差 |

#### 3. 面向 `Qwen3.8-Flash-Next` 的三种工程 $\theta_{\text{ref}}$ 构建方案

1. **方案 A（首选，同词表逐 token 零误差对齐）**：选用**同家族更大/更强模型**（如更大尺寸的同代旗舰权重，或已在高质量验证池上充分对齐的强版本）作为 $\theta_{\text{ref}}$。由于词表完全一致，直接逐 token 做 $\ell_{\text{target}, t} - \ell_{\text{ref}, t}$，还能精确算出动作字段、分叉 token 的超额损失！
2. **方案 B（Holdout 专属参考模型，严格还原 RHO-Loss）**：从 50K 池外选取 2,000–3,000 条经人工/真实验证确认的**高纯度目标分布黄金样本**（严禁使用锁死测试集！），在目标模型上跑轻量 LoRA 微调得到 $\theta_{\text{ho}}$ 作为 $\theta_{\text{ref}}$。此时 $\Delta$ 直接衡量**“这条训练轨迹与我们真正想要的黄金目标分布有多契合且尚未被当前模型学到”**。
3. **方案 C（跨家族/跨词表参考模型的字节级对齐）**：若 $\theta_{\text{ref}}$ 来自异构家族（Tokenizer 不同，token 无法 1-to-1 对齐），严禁直接相减平均 token NLL！必须统一换算为与切词无关的**每字节比特数（Bits-Per-Byte, BPB）**在轮次或字段粒度相减：
   $$\text{BPB}_\theta(u \mid c) = \frac{\sum_{t \in u} \ell_{\theta, t}}{\text{bytes}(u) \cdot \ln 2}, \qquad \Delta\text{BPB}(u) = \text{BPB}_{\text{target}}(u \mid c) - \text{BPB}_{\text{ref}}(u \mid c)$$

---

### 2.3 梯度与影响力选样（EL2N / GraNd / TracIn / LESS）：50K 规模的算力与 ROI 实账

除了基于前向概率（NLL/Entropy/Excess Loss）的方法，学术界还有一类基于**梯度与影响力函数（Gradient / Influence）**的方法，试图直接回答：“训练样本 $z$ 的这一次梯度更新，到底让验证集 $z'$ 的 loss 下降了多少？”

#### 1. 核心算法与精确公式

1. **GraNd 与 EL2N**（Paul, Ganguli & Dziugaite, NeurIPS 2021, *"Deep Learning on a Data Diet"*）：
   - **GraNd（梯度范数）**：$\text{GraNd}^{(t)}(x, y) = \mathbb{E}_{w_0}\bigl[\|\nabla_w \mathcal{L}(f(x; w_t), y)\|_2\bigr]$
   - **EL2N（误差 $L_2$ 范数，前向近似 GraNd）**：$\text{EL2N}^{(t)}(x, y) = \mathbb{E}_{w_0}\bigl[\|p(w_t, x) - y\|_2\bigr]$
   - **在 LLM SFT 中的隐藏数学陷阱**：将单 token 的 EL2N 展开为概率表达式：
     $$\|p_t - e_{y_t}\|_2 = \sqrt{(p_t(y_t) - 1)^2 + \sum_{v \neq y_t} p_t(v)^2} = \sqrt{1 - 2p_t(y_t) + \sum_{v \in \mathcal{V}} p_t(v)^2}$$
     观察极限值：当模型极度自信地选错（$p_t(y_t)=0$ 且某错误词概率 $=1$，即**象限 III 高 NLL 低熵**）时，EL2N 达到绝对最大值 $\sqrt{2} \approx 1.414$；而在高熵均匀不确定时仅约 $1.0$。这从数学上严格证明了 **EL2N 对脏标签和格式冲突高度敏感**——在干净图像分类集上有效，但在有噪 LLM 轨迹上极易优先收割错误样本！

2. **TracIn / TracInCP**（Pruthi et al., NeurIPS 2020, *"Estimating Training Data Influence by Tracing Gradient Descent"*）：
   $$\text{TracInCP}(z, z') = \sum_{c=1}^{C} \eta_c \, \bigl\langle \nabla_\theta \mathcal{L}(\theta_c, z),\ \nabla_\theta \mathcal{L}(\theta_c, z') \bigr\rangle$$
   通过累积多个训练 checkpoint $\theta_c$ 上训练样本与验证样本的梯度内积（乘学习率 $\eta_c$）来估计影响力。但在现代 LLM 上存在三大不可行障碍：① 全参数梯度维度 $D \sim 10^{10}\text{–}10^{11}$ 无法存储；② 现代 LLM 使用 **Adam** 而非纯 SGD；③ 变长序列导致短序列梯度范数虚高。

3. **LESS（Low-rank gradiEnt Similarity Search）**（Xia et al., ICML 2024, arXiv:2402.04333）：
   专门针对 LLM 指令微调破解了 TracIn 的全部三大障碍：
   - **LoRA 低秩预热**：用 5% 随机数据跑短暂 LoRA warmup，保存 $T$ 个 checkpoint（如 $T=4$），仅对 LoRA 参数求梯度（维度从数十 B 压到 ~100M）；
   - **Adam 预条件更新向量（候选训练集 $z$）与原始梯度（验证集 $z'$）的精确非对称配对**：由验证损失一阶泰勒展开 $\mathcal{L}(z'; \theta_{t+1}) - \mathcal{L}(z'; \theta_t) \approx -\eta_t \langle \nabla\mathcal{L}(z'; \theta_t),\ \Gamma(z; \theta_t)\rangle$ 可知，候选训练样本 $z$ 使用经 Adam 一阶矩 $\hat{m}_t$ 与二阶矩 $\hat{v}_t$ 预条件后的更新方向 $\Gamma(z; \theta_t) = \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$，而目标验证样本 $z'$ 保留原始 LoRA 梯度 $\nabla_{\theta_{\text{LoRA}}}\mathcal{L}(z'; \theta_t)$；
   - **随机投影 + 学习率加权余弦相似度**：用 Johnson-Lindenstrauss 随机投影矩阵 $P \in \mathbb{R}^{d \times D}$（如 $d = 8192$）将两边向量压至低维存入索引库，跨 checkpoint 按阶段平均学习率 $\bar{\eta}_t$ 加权累加余弦相似度（消除长短序列模长偏置）：
     $$\tilde{\Gamma}(z, \theta_t) = P\,\Gamma(z; \theta_t), \qquad \tilde{\nabla}\mathcal{L}(z', \theta_t) = P\,\nabla_{\theta_{\text{LoRA}}}\mathcal{L}(z'; \theta_t)$$
     $$\text{Score}_{\text{LESS}}(z) = \max_{z' \in \mathcal{D}_{\text{val}}} \sum_{t=1}^{T} \bar{\eta}_t \, \cos\bigl(\tilde{\nabla}\mathcal{L}(z', \theta_t),\ \tilde{\Gamma}(z, \theta_t)\bigr)$$

#### 2. 50K 长轨迹（均长 15K–30K，最高 64K）的真实成本与 ROI 对比

| 方法 | 50K 全量相对算力 | 需要额外条件 | 抗噪声能力 | 50K→10K–20K 综合 ROI 评价 |
| :--- | :---: | :--- | :---: | :--- |
| **Layer 0 纯 CPU 结构/行为特征** | **~0 GPU**（CPU 分钟级） | 无 | 高（硬清退循环/死锁） | **★★★★★ 必做第一关** |
| **Single-Prefill（NLL + Entropy + 字段拆分）** | **$1\times$**（仅 1 次前向） | 目标模型即可 | 中（需防高 NLL 噪声） | **★★★★★ 必做主干** |
| **双模型 Excess Loss（RHO-Loss / Rho-1）** | **$2\times$**（2 次前向） | 同家族强参考或 Holdout LoRA | **极高（天然去不可约噪）** | **★★★★★ 最高性价比核心武器** |
| **LESS（LoRA 梯度相似度，4 ckpts）** | **$15\times \text{–} 35\times$**（需逐样本 Backward + 64K 激活显存 + 投影） | **必须有干净、多维、无泄漏的 $\mathcal{D}_{\text{val}}$** | 中高（但易向小 $\mathcal{D}_{\text{val}}$ 过拟合塌缩） | **★★★☆☆ 仅适合小规模定向补短板**（如从 20K 精筛 3K 专项），**不推荐**做 50K 通用全量一筛 |
| **全量 On-Policy Rollout（Pass@4）** | **$80\times \text{–} 400\times$** + 沙盒集群 | 全部 50K 需可复现 Docker 环境（通常不具备） | 高（但仍需防盲猜假阳） | **★★☆☆☆ 全量不可行；★★★★★ 仅用于 1K 锚点标定** |
| **全量 Frontier LLM-Judge** | **极高 API 费用**（50K×20K tokens $\approx$ 10 亿输入 tokens！） | 外部商业 API 额度 | 高（取决于 Rubric 质量） | **★☆☆☆☆ 全量极亏；★★★★★ 仅用于 2K–3K 灰区仲裁** |

---

### 2.4 On-Policy Rollout（Pass@k 难度带）与 Single-Prefill 代理的协同法则

#### 1. Pass@k 的能力带分层规律（ZPD Sweet Spot）

在有可执行沙盒与确定性校验器的任务上，使用目标模型官方完整推理配置采样 $k=4$（或 $k=8$）次，天然将题目分为三个能力带：
- **4/4 全过（Trivial / Saturated）**：模型当前策略已稳定掌握。大规模 SFT 边际增益极低，仅保留 $\le 10\%\text{–}15\%$ 的优质规范轨迹作为防遗忘锚点；
- **1/4 – 2/4（或 1/4 – 3/4，Strict-ZPD 黄金带）**：模型已经摸到门径但尚不稳定——**SFT 与 RLVR 的最高效主战场**；
- **0/4 全错（Dead Zone）**：混杂着“真正的能力断层”与“题目/环境/校验器本身有病”，必须经强教师闭卷验证可解且过程忠实后才可入池。

> **重要警告**：`Pass@k` 只是**能力难度分层标签，绝不是轨迹质量认证！** 在小答案空间或弱校验环境里，高 $k$ 采样极易凭盲猜、元博弈或幻觉推理蒙对答案，必须叠加过程忠实度检查。

#### 2. “锚点标定法”：用 2% 的 Rollout 算力给 100% 的 Prefill 装上准星

既然无法对 50K 全部跑 Rollout，最佳实践是建立**Prefill 代理 $\leftrightarrow$ 真实 Pass@k 的经验校准桥**：
1. 从 50K 中按领域分层抽取 **500–2,000 条带有可运行验证环境的锚点任务**；
2. 对这些锚点**同时计算**：① 目标模型真实 On-Policy `Pass@4` 结果；② 零生成 Prefill 指标（清思考动作层 Top-20% NLL、Excess Loss、高熵分叉 NLL）；
3. 按 `Pass@4` 分组（`4/4` vs `1–2/4` vs `0/4`）绘制各 Prefill 指标的分布箱线图，直接反推出**每个领域精确对应 `1–2/4 ZPD` 的 Prefill 截断区间 $[\tau_{\text{low}}^{(d)}, \tau_{\text{high}}^{(d)}]$**；
4. 将标定好的区间推广到全部 50K 静态无沙盒语料。

这样你花不到 **2% 的 Rollout 算力**，就能把“拍脑袋猜 NLL 阈值”升级为**有真实闭环难度锚定的科学选样**！

---

## 三、零成本轨迹结构、过程行为与多样性指标（Pre-Prefill & Post-Scoring 层）

### 3.1 Agent 专属零成本过程行为质量指标（Pure CPU）

在启动任何一张 GPU 之前，纯 CPU 解析 JSONL 轨迹（50K 条数分钟即可扫完）就能抓出大量“高 NLL 伪难题”与“低质量废话轨迹”。以下是多轮 Agent/Code 轨迹最核心的 7 组行为指标：

| 指标维度 | 精确定义 / 计算方式 | 健康高质量轨迹特征 | 异常红线 / 典型病态 |
| :--- | :--- | :--- | :--- |
| **1. 步效与死循环率**<br>(Step Efficiency & Loop Rate) | $\text{LoopRate} = \frac{\#\{k:\ \text{sim}(a_k, a_{k-1}) > 0.9\}}{S-1}$；统计完全重复调用、连续 3 次同文件无效 `read/ls` 的空转步占比 | 推进有方向，重复调用占比极低（$< 5\%$），总步数贴近同域中位合理区间 | 反复执行同一失败命令（Thrashing）、盲目刷屏读取、空转步 $> 20\%$ 或超长僵死循环 |
| **2. 错误-恢复比**<br>(Error-Recovery Ratio, ERR) | $\text{ERR} = \frac{\#\text{Resolved Tool Errors}}{\#\text{Total Tool Errors}}$；另标 `unresolved_tail_error`（末 1–2 轮仍报错却草草结束） | **高价值纠错轨迹**：遇到真实报错 $\to$ 思考定位根因 $\to$ 改变策略并验证通过（$\text{ERR} \approx 1.0$ 且有实质修正） | 同一报错连撞 $\ge 3$ 次不改思路；或**末步带错却强行口头宣称“已修复”**（直接淘汰！） |
| **3. 工具多样性与转移熵**<br>(Tool Transition Entropy) | 统计唯一工具数及一阶转移矩阵的香农熵：<br>$H_{\text{trans}} = -\sum_{u,v} P(u,v)\ln P(v \mid u)$ | 呈现健康的工程闭环（`search → read → edit → test → verify`），$H_{\text{trans}}$ 处在中高合理区间 | $H_{\text{trans}} \approx 0$ 的机械单一工具刷屏（如连调 20 次 `bash` 无结构变化）或完全未调用测试/验证工具 |
| **4. 思考-动作配比**<br>(Reasoning-to-Action Ratio) | $\text{RAR} = \frac{\text{tokens}(r)}{\text{tokens}(a + \text{content})}$；`max_turn_cot_tokens`；`reasoning_code_ratio`（思考中代码块占比） | 思考简洁有力、紧扣当前报错与假设；思考中做高层规划，不在 `<think>` 里把整份代码抄一遍再在工具里重抄一遍 | 单轮 $> 16\text{K–}32\text{K}$ 退化性 Overthinking；`reasoning_code_ratio` 极高造成双倍无效 token 膨胀 |
| **5. N-gram 重复度**<br>(`rep_4`, `rep_8` 退化检测) | 对 `reasoning_content` 与 `content` 分别计算：<br>$\text{rep}_n = 1 - \frac{\lvert\text{Unique}(G_n)\rvert}{\lvert G_n\rvert}$<br>（长轨迹必须同时算 **2K-token 滑窗最大 `rep_8`** 防稀释！） | 正常技术文本与代码 `rep_8 < 0.05–0.10`，无局部复读 | 局部或全局 `rep_8 > 0.25` 几乎必为退化复读机死循环、模板卡死或日志原样粘贴 |
| **6. 观察-动作接地度**<br>(Observation Grounding) | 提取上轮工具输出 $o_{k-1}$ 中新出现的技术实体集合 $E_{\text{new}}(o_{k-1})$（路径、报错行号、函数名、异常类名），算下轮思考+动作的实体命中率 | 报错后下一轮迅速引用关键行号/符号展开针对性排查（开环率低） | 长期无视报错与文件内容、反复自说自话（**Open-loop Hallucination**） |
| **7. 切窗边界质量**<br>(Split-Window Hygiene) | 针对超 64K 切分后的子窗口检查：① `tool_call_id` 事务是否成对完整；② 监督有效比 $\frac{\text{tokens}(\text{loss}>0)}{\text{total\_tokens}}$；③ 残余有效监督轮数 | 事务原子完整、监督占比合理（如 $\ge 20\%$）、有效监督轮次 $\ge 3$ 轮 | 把 `tool_call` 与 `tool_result` 拦腰劈断；或 32K 全是 `loss=0` 历史、尾部仅剩 1 轮极短总结的低性价比残片 |

> **关键认知**：**“有报错”不等于“低质量”！** 在 Agent 训练中，包含**一次真实探索失败 $\to$ 精准阅读报错 $\to$ 实质性自我纠错并验证成功**的轨迹，往往比一帆风顺的“上帝视角直出”轨迹更有价值。Layer 0 应该精确区分“**良性纠错（加分）**”与“**死循环/带错收尾（扣分/淘汰）**”。

---

### 3.2 多样性与覆盖度：防止 Top-10K 高 NLL 坍缩到 2 个噪声仓库

#### 为什么必须把“多样性”和“难度”硬绑定？

在 50K 多源语料里，不同仓库和任务类型的基准难度存在巨大的结构性偏移。假设池中有 2 个极其晦涩的冷门内核/编译器仓库共占 3,000 条，它们的平均动作 NLL 和 Excess Loss 都系统性排在最前面。如果你只按难度/质量分截 Top-10K，这 2 个仓库会瞬间吞掉 **25%–30%** 的训练集配额，导致模型在主流 Python/Web/通用命令行任务上出现严重分布漂移甚至退步！

#### 1. 为多轮 Agent 轨迹构造“三视角融合表征”

只拿第一轮 User Prompt 做 Embedding 远远不够（两道看似相似的“修复报错”题，实际排查路径可能一个是 3 步改配置，一个是 25 步跨模块重构）。推荐对每条轨迹构建**三视角拼接表征**：
1. **任务语义向量**：首轮问题 + 核心错误摘要的稠密 Embedding（如 Qwen-Embedding / BGE）；
2. **代码与技术栈签名**：涉及语言、核心依赖库集合、修改补丁的 AST 节点/编辑模式直方图（TF-IDF / MinHash）；
3. **工具轨迹骨架签名**：工具调用 2-gram / 3-gram 转移频率向量 + 轮次数分桶 + 错误恢复模式（把“单文件小改”、“跨文件定位重构”、“环境依赖排障”、“测试驱动开发”在向量空间清晰分开）。

#### 2. 四大核心集采样算法深度对比

| 方法 | 数学目标 / 核心机理 | 优势 | 致命短板 / 适用边界 |
| :--- | :--- | :--- | :--- |
| **1. 显式分层配额 + 仓库上限**<br>(Stratified Quota & Cap) | 按 `(Domain × Language × TaskType)` 分桶设配额，强制单 Repo 占比 $\le 1\%\text{–}2\%$，桶内按质量/Excess-Loss 择优 | 极快、100% 可解释、可控，直接杜绝单一仓库霸榜 | 无法自动发现同一仓库内的细粒度子簇重复 |
| **2. $k$-Center Greedy**<br>（Sener & Savarese, ICLR 2018） | 最小化最大覆盖半径：<br>$\min\limits_{\lvert S \rvert=k}\max\limits_{i \in V}\min\limits_{j \in S} d(i, j)$<br>（每步选离当前已选集合最远的点） | 严格几何覆盖界，保证长尾边缘有代表 | **【高危陷阱】极度嗜好离群噪声点！** 最孤立的脏数据/乱码距离大家最远，会被最先选光；必须先强去噪，否则绝不可裸用 |
| **3. Facility Location（设施选址）**<br>（Nemhauser et al., 1978） | 最大化单调非负次模覆盖函数（需保证 $\text{sim}(i,j)\ge 0$ 如平移余弦/RBF 核，且质量项 $q(j)\ge 0,\ \lambda\ge 0$）：<br>$F(S) = \sum\limits_{i \in V}\max\limits_{j \in S}\text{sim}(i, j) + \lambda\sum\limits_{j \in S} q(j)$ | 在非负单调前提下，贪心（配 Lazy Greedy）严格享有 **$(1 - 1/e) \approx 63.2\%$** 全局最优下界；**天然兼顾稠密主流簇代表性，不被孤立离群噪声劫持！** | 全量 $50\text{K}\times 50\text{K}$ 相似度矩阵偏大，工程上需按大域分块或用稀疏 $k$-NN 图加速；若直接用可取负值的原始余弦相似度会破坏次模保证 |
| **4. $\mathbb{D}^2$ Pruning**<br>（Maharana et al., ICLR 2024） | 构建 $k$-NN 图，节点初值为难度/质量分 $x_i$：<br>① **前向消息传递**：融合邻域难度与密度；<br>② **迭代选最大 + 反向抑制传递**：选中 $s^*$ 后，按高斯核向近邻 $j \in \mathcal{N}(s^*)$ 发送负向衰减惩罚 $x_j \leftarrow x_j - \gamma e^{-d^2(s^*, j)/\sigma^2} x_{s^*}$ | **原生统一“难度（Difficulty）”与“多样性（Diversity）”**，基于稀疏 $k$-NN 图轻松扩展至数万到百万规模，自动压制同簇扎堆 | 需调邻域半径/核宽 $\sigma$ 与惩罚强度 $\gamma$；节点初值必须是**去噪后的可学习难度（如 Excess Loss）**，不能是原始噪 NLL |

#### 3. 难度金字塔与分布漂移审计（Total Variation Guardrail）

即使做好了多样性，也**严禁 100% 全选最难样本**（否则模型会变得爱过度思考、简单题过度发散、基础工具调用格式反而变脆）。推荐按**分层难度金字塔（Difficulty Pyramid）**组织最终 10K–20K 子集：
- **底层 15%–20%｜高质量基础锚点**：低-中难度、结构极规范、零错误的代表性轨迹（稳住基本盘、工具协议精度与输出简洁性）；
- **中层 55%–65%｜核心 ZPD 主力区**：校准后落在中高难度（对应 1/4–2/4 能力带）、高 Excess Loss、高分叉熵与良好错误恢复的轨迹（贡献绝大部分能力跃升）；
- **顶层 15%–25%｜经强验证的前沿挑战题**：高难度且**必须通过强参考模型低损确认、可执行验证器或 Judge 抽检背书**的复杂长程轨迹（拉升能力天花板）。

最后用 **总变差距离（Total Variation Distance, TV）** 对选中子集与目标期望配比做硬验收：
$$\text{TV}(P_{\text{sel}}, P_{\text{target}}) = \frac{1}{2}\sum_{c} \bigl|P_{\text{sel}}(c) - P_{\text{target}}(c)\bigr|$$
在领域、编程语言、难度带等属性上均应锁死低漂移门槛（例如工程常用 $\text{TV} < 0.04\text{–}0.05$），并留存确定性随机种子与 SHA256 回放清单以保证可复现。

---

## 四、多轮 64K Agent 轨迹指标失效模式与防坑手册

以下总结了将上述指标落地到 **64K 多轮 Agent / Code 轨迹**时最容易踩中的 **10 大工程陷阱**与对应解药：

| # | 失效模式 / 陷阱 | 受影响指标 | 底层机制与典型症状 | 可落地工程解法 |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **长度偏置与短答案虚高**<br>(Length Bias) | 序列均值 NLL / PPL | 短输出（如 20–50 tokens）缺乏上文自举（Self-Priming），均值方差极大且系统性偏高（实证中常见长度与 PPL 呈显著负相关，如 Spearman $\approx -0.6\text{ 到 }-0.7$）；而超长重复轨迹靠后半段自我抄写把均值拉到极低 | 严禁跨长度裸比均值！强制按 `(turn_type × length_bucket)` 分桶做分位数标准化（Bucketed Percentile），并优先用 Top-$K\%$ 尾部聚合替代全局均值 |
| **2** | **多轮历史稀释效应**<br>(History Dilution) | 整条轨迹 Mean NLL | 20–30 轮长轨迹里 95% 是常规读文件/样板代码（NLL $\approx 0.12$），真正决定成败的 2 步核心定位与补丁（NLL $\approx 2.8$）被彻底稀释成均值 $0.25$ | 引入 **Step-level p90/max**、**Top-10%/20% Token NLL**、**高熵分叉 Token NLL**，并单独切出 `tool_name` 与核心编辑参数字段 |
| **3** | **思考链条件塌缩**<br>(Reasoning-Conditioned Collapse) | 含 `<think>` 时的 `tool_call` NLL | 教师在 `<think>` 里已把下一步命令和补丁讲透，喂入 `<think>` 后再算动作 NLL，模型只需机械照抄，动作 NLL 全线塌缩至 $0.05\text{–}0.15$，真难题被误杀为“太简单” | 采用**双视角打分**：**清空 `reasoning_content`** 测真实动作策略难度；**保留 `reasoning_content`** 专测逻辑自洽性与思考信息增益 $\Delta_{\text{CoT}}$ |
| **4** | **协议与 System Prompt OOD 膨胀** | 原始 NLL / PPL / IFD | 多源拼合语料存在不同 System Prompt、XML vs JSON 工具壳、自定义特殊角色标记，模型在不熟悉的协议格式 token 上爆出 $\text{NLL} > 5.0$，制造大量“假高难” | 打分前统一归一化到目标模型标准 ChatML 与工具模板；统计载荷 NLL 时排除固定模板边界符与 JSON 键名；用同模板 **Excess Loss** 抵消固有格式偏移 |
| **5** | **64K 切窗边界失真**<br>(Split-Window Distortion) | 子窗口首轮 NLL、窗口均值 NLL | 超长轨迹切为多个 64K 窗口后，后继窗口丢失/折叠了早期关键上下文，导致窗口起始 1–2 轮因缺信息出现**伪高 NLL 尖峰**；另一些窗口前 32K 全是 `loss=0` 历史，仅剩极短尾部，统计噪声极大 | 将 `window_idx > 0` 的冷启动首轮单独标记/剥离出峰值统计；按**源轨迹 ID（Source Trajectory）**聚合所有子窗口指标再决策，并对低监督占比残片设硬门槛 |
| **6** | **高随机性字面量污染**<br>(Literal Noise) | 高 NLL 占比、Max/p95 NLL | Git Commit SHA、Docker ID、UUID、时间戳、私有长路径、内存地址天然不可预测（$\ell_t \in [5, 10]$），污染尾部高难排序 | **Excess Loss** 可自动抵消（参考模型在随机串上同样高 NLL，$\Delta \approx 0$）；同时在单模型打分中用正则掩码明显哈希/UUID/时间戳 token 不计入尾部聚合 |
| **7** | **自信冲突混杂**<br>(Quadrant III Conflation) | 原始 NLL、EL2N / GraNd | 仅靠高 NLL 或高 EL2N 会把“教师标错的垃圾”与“推翻模型错误先验的黄金洞察”混为一谈（EL2N 甚至在错标高自信冲突处取全局最大值 $\sqrt{2}$） | 用 **Token Entropy** 配合低熵门控单独劈出象限 III（$H(p_t)<\tau_H \land \text{Conflict}_t > \tau_c$），叠加强参考模型 **Excess Loss** 过滤明显脏数据，剩余少量真正分歧灰区精准路由给 **Frontier LLM-Judge** |
| **8** | **自回归暴露偏差失明**<br>(Exposure Bias Blindness) | 所有 Single-Prefill 指标 | Prefill 每步都基于教师正确历史，看不到模型自己第 2 轮走偏后后续雪崩的真实难度 | 在 500–2,000 条带沙盒锚点子集上跑真实 **On-Policy Pass@4**，将 Prefill 指标分位数精确锚定到真实 ZPD 区间；提高前中期关键分叉轮次的权重 |
| **9** | **跨教师文风偏置**<br>(Teacher Style Bias) | 原始 CoT NLL、未分层排序 | 同家族教师生成的轨迹天然 NLL 低（易被误判太简单而误删）；外源不同语风/啰嗦教师的 CoT 天然 NLL 高，导致精选子集向单一外源风格一边倒 | 按 `(source_teacher × domain)` 分层做 Z-score / 分位数归一化；跨源横向对比以**清思考动作层 NLL + Excess Loss** 为主，淡化纯 `<think>` 措辞风格分歧 |
| **10** | **多样性失衡或离群噪声收割** | 裸 Top-K、裸 $k$-Center Greedy | 裸 Top-K 会坍缩到 2 个高 NLL 噪声仓库；而直接套用 $k$-Center Greedy 会把最孤立的异常脏轨迹当作“最远点”优先收割 | 先用 Layer 0 行为门禁 + Excess Loss 截断极端不可约高噪尾部（Top 2%–5%），再用 **$\mathbb{D}^2$ Pruning 或带权 Facility Location** + 单仓库硬上限 + $\text{TV}$ 漂移审计 |

---

## 五、端到端工程落地速查蓝图（50K → 10K–20K 实战配方）

将上述体系浓缩为一套可立即执行的 4 步工程流水线（面向 `Qwen3.8-Flash-Next` 等混合思考 Agent 目标模型）：

1. **Step 1｜纯 CPU 零成本体检与行为清退（50K → ~43K）**
   - 计算 `rep_4` / 滑窗 `rep_8`、连续重复工具调用率、`ERR` 与 `unresolved_tail_error`、工具转移熵 $H_{\text{trans}}$、思考-动作比与思考抄代码率、观察实体接地率、64K 切窗事务原子性与监督占比。
   - **直接清退**：退化死循环、末步带错草草宣称成功、严重开环无视工具输出、切窗事务断裂或极低有效监督比残片。
   - **正向加分标签**：存在真实报错且成功实质性恢复（Substantive Recovery）的轨迹打上高价值标记。

2. **Step 2｜单次 Prefill 零生成全量特征提取 + 1K 锚点标定（43K 全扫）**
   - 用目标模型 `Qwen3.8-Flash-Next` 在本地 SGLang/vLLM 跑单次前向：
     - **通道 1（清思考模式）**：清空 `reasoning_content`，提取每轮 `tool_name`、`tool_arguments`、`content` 的 NLL、全词表 Token 熵 $H(p_t)$、Top-20% 尾部 NLL、Step p90 与高熵分叉 NLL；
     - **通道 2（含思考模式，可选/推荐）**：保留 `reasoning_content`，获取思考链自身统计、思考-动作一致性和 CoT 增益 $\Delta_{\text{CoT}}$；
     - **通道 3（参考模型 Excess Loss，强烈推荐）**：用同家族更强参考模型（或 2K 高纯度 Holdout LoRA 模型）跑一次同口径前向，算出字段级与尾部 **Excess Loss** $\Delta \ell$。
   - 同步在 500–2,000 条可验证沙盒锚点上跑真实 `Pass@4`，标定各域 `1–2/4 ZPD` 对应的精确 Excess Loss / 动作 NLL 区间。

3. **Step 3｜象限分流与极低成本精准 Judge（43K → ~24K 候选池）**
   - **象限 I（低动作 NLL + 低熵 + 低 Excess Loss）**：判为“模型已掌握”，仅分层保留 10%–15% 最规范基础锚点；
   - **不可约噪声（目标与参考模型双高 NLL，或局部 $\text{IFD}>1$，或 $\Delta_{\text{CoT}} < 0$）**：直接隔离淘汰；
   - **象限 IV（高动作 NLL + 高熵 + 显著正 Excess Loss）**：直接晋级核心候选池；
   - **象限 III（低熵门控 $H(p_t)<\tau_H$ 下的高 $\text{Conflict}_t = \max(0,\ell_t - H(p_t))$ 自信冲突，且参考模型存在一定不确定性）**：全池往往仅占 **5%–7%（约 2,000–3,000 条）**，集中火力投入 **Frontier LLM-Judge** 做精细过程裁决——**省下 90%+ Judge 费用**，精准捞出反直觉黄金纠偏样本，剔除残余隐蔽错案！

4. **Step 4｜融合多样性核心集与难度金字塔定稿（24K → 10K–20K 终选集）**
   - 构造「任务语义 + 代码 AST/库签名 + 工具序列骨架」三视角向量，结合校准后的可学习价值分运行 **$\mathbb{D}^2$ Pruning**（或分域带权 **Facility Location**）；
   - 叠加强制约束：**难度金字塔配比（约 15%–20% 锚点 / 55%–65% 核心 ZPD / 15%–25% 强验证挑战题）**、**单仓库占比硬上限（$\le 1\%\text{–}2\%$）**、以及 **$\text{TV} < 0.05$ 边际分布审计**；
   - 按源轨迹原子性导出最终 10K–20K SFT 训练集与完整指标审计 sidecar，交付训练！

---

## 关键参考文献（已核验）

1. **Cherry LLM / IFD**: Li et al., *"From Quantity to Quality: Boosting LLM Performance with Self-Guided Data Selection for Instruction Tuning"*, NAACL 2024 ([arXiv:2308.12032](https://arxiv.org/abs/2308.12032)).
2. **Superfiltering**: Li et al., *"Superfiltering: Weak-to-Strong Data Filtering for Fast Instruction-Tuning"*, ACL 2024 ([arXiv:2402.00530](https://arxiv.org/abs/2402.00530)).
3. **High-Entropy Minority Forking Tokens**: Wang et al. (Tsinghua & Qwen Team), *"Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning"*, 2025.
4. **Data Pruning Phase Transition**: Sorscher et al., *"Beyond Neural Scaling Laws: Beating Power Law Scaling via Data Pruning"*, NeurIPS 2022.
5. **RHO-Loss**: Mindermann et al., *"Prioritized Training on Points that are Learnable, Worth Learning, and not yet Learnt"*, ICML 2022.
6. **Rho-1 Excess Loss**: Lin et al., *"Rho-1: Not All Tokens Are What You Need"*, NeurIPS 2024.
7. **Data Diet (EL2N & GraNd)**: Paul, Ganguli & Dziugaite, *"Deep Learning on a Data Diet: Finding Important Examples Early in Training"*, NeurIPS 2021.
8. **TracIn / TracInCP**: Pruthi et al., *"Estimating Training Data Influence by Tracing Gradient Descent"*, NeurIPS 2020.
9. **LESS**: Xia et al., *"LESS: Selecting Influential Data for Targeted Instruction Tuning"*, ICML 2024 ([arXiv:2402.04333](https://arxiv.org/abs/2402.04333)).
10. **$k$-Center Core-Set**: Sener & Savarese, *"Active Learning for Convolutional Neural Networks: A Core-Set Approach"*, ICLR 2018.
11. **Submodular Greedy Guarantee**: Nemhauser, Wolsey & Fisher, *"An analysis of approximations for maximizing submodular set functions"*, 1978.
12. **$\mathbb{D}^2$ Pruning**: Maharana, Yadav & Bansal, *"$\mathbb{D}^2$ Pruning: Message Passing for Balancing Diversity & Difficulty in Data Pruning"*, ICLR 2024.
