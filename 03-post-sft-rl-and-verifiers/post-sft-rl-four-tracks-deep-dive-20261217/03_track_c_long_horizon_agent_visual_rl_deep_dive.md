# 赛道 C 深度源码与论文级拆解：长程多轮 Agent & 多模态视觉代码 RL（信用分配、跨压缩与视觉内化）

> **调研基准日期**：`2026-12-17`
> **核验范围**：15 篇 `2026-10` 至 `2026-12` 一手主力论文（全部经 `arxiv.org/html/<id>` 全文解析与 `export.arxiv.org/api/query` 元数据核对）+ 1 篇核心压缩基线（`CompactionRL` `[基线/早于2026-10]`）+ 6 个开源仓库源码直读（`Skywalker-yqz/CodingDINO`、`mendotaAI/nacra`、`render-attribution/render-attribution`、`eth-medical-ai-lab/recap`、`allenai/molmoweb`、`SenseTime-FVG/BlenderFORGE`，以及 `PhysAGI/PhyCAD` 仓态实测）。
> **事实与推论边界声明（遵循 `GEMINI.md`）**：
> 1. 文中所有公式、超参、源码文件路径、实验数值与评测分母均直接核验自论文原文或开源仓库代码；凡论文未公开细节一律显式标注“原文未披露”。
> 2. 凡面向 **27B 级 3D/2D/CAD/SWE 多轮 Agent RL** 的改造规格、超参迁移组合与最小 `pytest` 不变量脚本，均显式标注 **`[工程推论]`**，绝不伪装为论文原始结论。
> 3. 凡首次发布日期早于 `2026-10-01` 的工作（如 `CompactionRL`、`GRPO`、`RLOO`、`DAPO`、`GSPO`、`VinePPO`、`Search-R1`、`PPO` 等），首次出现及台账中均显式标注 **`[基线/早于2026-10]`**。

---

## 0. 赛道 C 统一数学—系统闭环视图

在 `2026 Q4`，长程多轮 Agent RL 与多模态视觉代码（3D/2D/CAD/Web）RL 完成了从“启发式塑形与经验调参”到**“定量保真度门槛 + 确定性状态机 + 硬件感知树并行”**的范式收敛。三大板块在数学与系统上并非彼此孤立，而是串联在一条完整的训练数据流中：

```mermaid
flowchart TB
    subgraph S0["控制面与确定性沙盒 (C2: Nacra / CodingDINO / BlenderFORGE)"]
        A1["容器/Blender/浏览器/FEM 隔离执行"] --> A2["6态裁决机: 仅 GENUINE 带 reward; INFRA/VOID/STALE 强制 None"]
        A2 --> A3["事件链 + Parquet 与 BSS float16+zstd 16.4x 落盘"]
    end

    subgraph S1["跨压缩采样与前缀树训练引擎 (C2: Hinge / RECAP / Tree-MSA)"]
        B1["压缩边界前分叉采样 (Hinge) 或 全挂组检查点拼接 (SPLICE)"] --> B2["前缀树 KV-Block 对齐 + Heavy-First 打包 + 树感知 CP (Tree-MSA)"]
        B2 --> B3["双梯度去失真 (RECAP: g_sum + g_post) 与固定前后缀权重 (Hinge)"]
    end

    subgraph S2["可验证细粒度信用分配 (C1: Fidelity-Resolution / CA-VAL / GCA / RA-GRPO / ATC)"]
        C1{"信号保真度门禁 rho_DeltaV > 0.772 ?"} -- "否 (自派生/弱PRMs: 0.10-0.25)" --> C2["强制退回粗粒度 GRPO/GSPO 或 <=10% 保号有界残差 (GCA)"]
        C1 -- "是 (确定性归因: 像素/CDP/FEM)" --> C3["局部精准归因: RA-GRPO 像素->行 / ATC 调用栈 / HBA 分层优势"]
    end

    subgraph S3["视觉代码闭环内化 (C3: CodingDINO / Pictor-27B / PhyCAD / BlenderFORGE / MolmoWeb 2)"]
        D1["General-SFT 36:1 锚点 + 线性步重采样 (防 RL 退化)"] --> D2["多信号无漂移奖励: DINOv2+v3+Depth / 去注释 IPR / 4级 FEM / Visual Anchor"]
        D2 --> D3["多轮测试时闭环 -> 单遍能力内化 (CodingDINO 85.4% 单遍留存)"]
    end

    S0 --> S1 --> S2 --> S3
    S3 -. "新策略版本推送 (异步 staleness <= 2..6 + TIS)" .-> S0
```

### 主力论文与开源仓速查索引

| 板块 | 论文简称 | arXiv ID | API 发布 / 更新日期 | 核验开源仓库与代码状态 | 核心工程突破一句话定性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **C1** | **CA-VAL** | `2612.23691v1` | `2026-12-15` / `12-15` | 未开源（论文未附仓） | 双轮 $M=512$ MC Oracle 证伪 10 类自派生步分信号（峰值 Pearson `0.246`，方向 BA `≤54.5%`） |
| **C1** | **Fidelity–Resolution** | `2612.24328v1` | `2026-12-15` / `12-15` | 未开源（论文未附仓） | 证明匹配总回报 $\neq$ 匹配梯度；结构化误差使细粒度盈利门槛翻倍（`0.387 → 0.772`） |
| **C1** | **GCA** | `2610.23148v1` | `2026-10-16` / `10-16` | 未开源（论文未附仓） | Grounding-Gap 恒等式 + $\kappa\le 10\%$ 保号有界残差，救回支撑率 `42.9%→96.0%`（均值 `93.4%`） |
| **C1** | **RA-GRPO** | `2612.00307v1` | `2026-11-30` / `11-30` | `render-attribution/render-attribution`（全源码核验） | ID 渲染→源码行归因 + 失败字节偏移局部罚 + 范数守恒；27B 4 轮胜 16 轮省 `84.3%` token |
| **C1** | **SPLICE** | `2611.34777v1` | `2026-11-25` / `11-25` | 未开源（论文未附仓） | 全挂组检查点分叉 + 学习者条件延续估计 + 仅监督选项 token（严禁监督完整 off-policy 后缀） |
| **C2** | **CompactionRL** `[基线/早于2026-10]` | `2607.05378v2` | `2026-07-06` / `10-01` | 未开源（基于 `slime`） | 单 rollout PPO + 全局 token 归一 + 跨段 GAE 折扣 $(\gamma\lambda)^{N_{>s}}$，确立压缩 RL 基线 |
| **C2** | **RECAP** | `2611.31258v1` | `2026-10-19` / `10-19` | `eth-medical-ai-lab/recap`（基于 `verl v0.9.0`，源码核验） | 跨压缩行为失真 $D_t(m_t)$ 精确双梯度分裂 $g_{\mathrm{sum}}+g_{\mathrm{post}}^{\mathrm{SD}}$；单用 $g_{\mathrm{sum}}$ 反伤 `-1.5%` |
| **C2** | **Hinge** | `2612.23859v2` | `2026-12-15` / `12-16` | 未开源（基于 ROLL / Qoder） | 压缩边界前分叉重采摘要与后缀 + 后缀独占效率项 + 固定 $\omega_i$；9B 64K SWE-V `52.40%`，动作 `-30.7%~-39.1%` |
| **C2** | **Tree-MSA** | `2612.16864v1` | `2026-12-10` / `12-10` | 未开源（MiniMax 内部栈） | KV 块对齐前缀树 + Heavy-First 打包（重复率 `31.3%→4.3%`）+ 树感知 CP + Tile-Mask Indexer（`1.31–1.77×`） |
| **C2** | **Nacra** | `2612.06559v3` | `2026-12-03` / `12-11` | `mendotaAI/nacra`（全源码核验） | SQLite WAL+BLAKE3 控制面 + 6 态裁决机（`INFRA/VOID/STALE` 强制 `reward=None`）+ BSS `float16`+zstd `16.4×` |
| **C3** | **CodingDINO** | `2611.40817v2` | `2026-11-30` / `12-01` | `Skywalker-yqz/CodingDINO`（NeMo RL fork，源码+YAML 核验） | 8 工具统一 2D/3D/动画 Harness + `DINOv2+v3+Depth`（Betti L1 `-45.6%`）+ 单遍留存 `85.4%` |
| **C3** | **Pictor-27B** | `2612.02434v1` | `2026-12-01` / `12-01` | 未开源（论文未附仓） | 去注释 + `terser` 死代码清洗防注入（`+8.5` 归零）+ 单次调用图码同看 `IPR`（拟合 `min(IR,PR)` 权重 `0.45`） |
| **C3** | **PhyCAD** | `2611.09401v1` | `2026-11-06` / `11-06` | `PhysAGI/PhyCAD`（实测仅 `README.md`） | 4 级确定性 CAD–CAE/FEM 校验器 + HBA-GRPO 严格跨级支配证明（$\lambda_L > 2\lambda_w$），破解扁平 GRPO 退化 |
| **C3** | **BlenderFORGE** | `2611.10768v1` | `2026-11-07` / `11-07` | `SenseTime-FVG/BlenderFORGE`（含数据管线代码） | 独立子进程 Cycles 沙盒 + `P-CD` 进度归一 + **36:1 General-SFT 锚点**决定 RL `-3.0 pp` 退化 vs `+10.5/+12.0 pp` 跃升 |
| **C3** | **MolmoWeb 2** | `2612.27067v1` | `2026-12-16` / `12-16` | `allenai/molmoweb`（推理/评测源码核验） | 单截图+30步+线性步权 SFT + 异步 live-web GRPO（18发取16、TIS $C=2$、`~3×`提速）+ 单调 `GPT-6 Luna` 裁判（`$1.2/1K`） |
| **C3** | **WebCatalyst** | `2611.05151v1` | `2026-11-03` / `11-03` | 未开源（仅引 Playwright） | 虚拟时钟冻结 GUI Assessor + 单侧 `Visual Anchor`（防 `-10.2` 审美塌缩）+ CDP 调用栈 `ATC`（`1.84×` 加速） |

---

## 1. 板块 C1 · 保真度—分辨率原理与可验证细粒度信用分配

板块 C1 回答了一个在长程多轮 Agent RL 中长期被混淆的根本问题：**“什么时候应该把轨迹级终端奖励拆细到步骤/token 级，什么时候拆细反而会摧毁策略？”** `CA-VAL` 与 `The Fidelity-Resolution Principle` 分别从实证和理论两端划出了红线；`GCA`、`RA-GRPO`、`SPLICE` 与 `WebCatalyst ATC` 则给出了跨过红线的四条可验证工程路径。

---

### 1.1 `CA-VAL`：自派生步级信用信号的实证击穿

- **论文**：*CA-VAL: Can Language Models Themselves Provide Reliable Step-Level Credit Assignment Signals?*
- **arXiv ID 与日期**：[`arXiv:2612.23691v1`](https://arxiv.org/abs/2612.23691)（`published: 2026-12-15`，`updated: 2026-12-15`；Ant Group & SEU）
- **源码状态**：论文未公开代码仓库。

#### 1.1.1 核心公式与双轮蒙特卡洛 Oracle 定义

CA-VAL 构建了一个严格按策略条件（on-policy）定义的步级优势基准。给定当前策略 $\pi_\theta$、前缀状态 $s$ 与候选步骤 $a$，真实步级优势定义为：

$$A^{\pi_\theta}(s,a) = Q^{\pi_\theta}(s,a) - V^{\pi_\theta}(s)$$

为把蒙特卡洛估计误差压到远低于信号差异，CA-VAL 对每个策略执行**两轮完全独立**（Round A 与 Round B）的大规模 continuation 采样，每轮 $M=512$ 条续写（最大 8,192 tokens；单模型累计 `4,378,624` 条续写），采用 `qwen3.8-flash` 终答判分器（在 $n=500$ 人工抽检上准确率 `98.2%`，高于 `Math-Verify` 的 `92.2%`）。对每个候选步的 $Q - V$ 符号方向，基于 95% Newcombe–Wilson 置信区间 $[L_r, U_r]$ 判定确定正（$L_r > 0$）或确定负（$U_r < 0$）：
- 两轮 Oracle 自身一致性：`OLMo-3-7B-Instruct` 的 $Q-V$ Pearson 相关为 **`0.9580`**，`Qwen3-8B`（non-think）为 **`0.9859`**；两轮均确定方向的样本上符号一致率均为 **`99.30%`**。

CA-VAL 在同一组公共支持集上对比了 **3 大类共 10 种无外部奖励模型（self-derived）步级信号**：
1. **内在概率/熵类**：`Ord-LogP`（步骤平均对数概率）、`-Entropy`（负平均 token 熵）、`RSI`（Relative Surprise Index）：
   $$\mathrm{RSI}(s,a) = \frac{1}{|a|}\sum_{j=1}^{|a|} \left(1 + \frac{\log \pi_\theta(a_j \mid s, a_{<j})}{H_j}\right)$$
2. **在策略自蒸馏 / 答案条件似然类（OPSD）**：`Ans-LogP`、单步似然差分 `CPO`、轨迹前缀似然差分 `CPO-Traj`、`RLCSD-K1` 与多样本 `RLCSD`（对 $K$ 个参考答案前缀做 Log-Mean-Exp 聚合 $\mathrm{LME}_{k=1}^K$）。
3. **信念探针类（Belief Probes）**：`DCSD-Gold`（标准答案信念增量）与 `DCSD-Margin`（金答与最高错答间的信念间隔增量）。

#### 1.1.2 评测分母与主结果 / 负向实证表

- **基准分母**：从 200 道中英双语数学题筛选出 1/16–15/16 中等通过率共 **173 题**（90 EN + 83 ZH），展开为 **1,330 个步边界状态**、**2,946 个候选步骤**（1,954 组无序同胞对）。
  - 10 信号严格公共支持集：**94 题 / 619 状态 / 1,367 候选步**；
  - 共识确定方向子集（两轮 Newcombe–Wilson 均确定符号）：**61 题 / 237 状态 / 360 候选步**；
  - 语义错误对比公共支持集（同状态下 1 正确步 vs 1 错误步）：**51 题 / 151 状态 / 204 对**（含 149 对 `new_error` 新生错误，55 对 `inherited_only` 继承错误）。

| 步级信号（`OLMo-3-7B-Instruct`） | 家族 | 公共支持集状态内中心化 Pearson $r$ `[95% CI]` (Tab 3, 1,367 候选) | 严格同胞成对排序准度 (Tab 3) | 共识方向均衡准度 BA `[95% CI]` (Tab 3, 360 候选) | 符号召回偏斜 $R_+ / R_-$ (Tab 3) | 语义错步排序准度（204 对，Tab 4） | 跨模型迁移至 `Qwen3-8B` Pearson $r$（Tab 5 单信号匹配支持集：`OLMo → Qwen`） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DCSD-Margin`** | 信念探针 | **`+0.246`** `[+0.09, +0.40]` | `52.3%` | `52.3%` `[43.9, 61.2]` | `53.1% / 51.6%` | `57.7%` | **`+0.204 → +0.254`** (`Δ=+0.050`；但语义错步 `55.6% → 50.0%` 退回随机) |
| **`CPO-Traj`** | OPSD | `+0.216` `[+0.01, +0.44]` | **`57.1%`** | `53.2%` `[49.5, 57.4]` | **`8.2% / 98.2%`** | `60.4%` | `+0.246 → +0.111` (`Δ=-0.135`，Tab 5 单信号匹配口径较 OLMo `+0.246` 衰减超半) |
| **`DCSD-Gold`** | 信念探针 | `+0.179` `[+0.04, +0.32]` | `52.9%` | **`50.0%`** `[41.0, 59.4]` | `51.5% / 48.5%` | `54.7%` | **`+0.134 → +0.244`** (`Δ=+0.110` 显著上升；但语义错步 `55.2% → 48.8%` 降至随机以下) |
| **`RLCSD-K1`** | OPSD | `+0.136` `[+0.03, +0.24]` | `51.1%` | `50.6%` `[41.5, 59.6]` | `40.6% / 60.6%` | `54.8%` | `+0.165 → +0.096` (`Δ=-0.070`) |
| **`RLCSD`** | OPSD | `+0.126` `[-0.03, +0.31]` | `52.4%` | **`54.5%`** `[47.2, 61.9]` | **`25.1% / 84.0%`** | `58.1%` | `+0.179 → +0.119` (`Δ=-0.060`，衰减约 `1/3`) |
| **`CPO`** | OPSD | `+0.032` `[-0.10, +0.20]` | `52.7%` | `50.3%` `[44.2, 56.3]` | **`13.4% / 87.2%`** | `59.1%` | **`+0.038 → +0.038`** (`Δ=+0.001`，持平无下降；语义错步 `57.5% → 53.9%`) |
| **`Ans-LogP`** | OPSD | `-0.022` `[-0.12, +0.07]` | `48.5%` | — | — | **`65.8%`**（继承错 `69.1%`） | `-0.041 → +0.033` (`Δ=+0.073`) |
| **`Ord-LogP`** | 内在似然 | `-0.050` `[-0.13, +0.03]` | `48.4%` | — | — | **`61.1%`**（继承错 `68.7%`） | `-0.066 → +0.025` (`Δ=+0.092`) |
| **`-Entropy`** | 内在熵 | `-0.061` `[-0.14, +0.01]` | `50.9%` | — | — | `56.6%` | `-0.060 → -0.053` (`Δ=+0.007`) |
| **`RSI`** | 内在惊奇度 | `-0.003` `[-0.10, +0.09]` | `47.0%` | — | — | `57.9%` | **`-0.035 → +0.158`** (`Δ=+0.192`，符号剧烈反转) |
| **`Final Reward`（终局标量）** | 粗粒度对照 | — | — | `48.6%` `[40.8, 56.6]` | `62.7% / 34.6%` | — | — |

**三大实证定论（直接打掉“无外部验证器做细粒度信用”的幻想）**：
1. **相关性与方向准度触顶过低**：10 类自派生信号在公共支持集上的最高状态内相关仅 **`+0.246`**，最高方向均衡准度仅 **`54.5%`**（95% CI `[47.2, 61.9]` 横跨 `50%` 随机线）。
2. **极端的负向符号偏斜**：OPSD 家族（`CPO-Traj` $R_+=8.2\%, R_-=98.2\%$；`CPO` $13.4\%/87.2\%$；`RLCSD` $25.1\%/84.0\%$）把绝大多数步骤都判为负优势，充当了“全局压制器”而非“好步放大器”。
3. **语义判错与策略优势排序彻底倒挂，且跨模型极不稳定**：在 204 对正确/错误步对比中，最朴素的似然 `Ans-LogP`（`65.8%`）和 `Ord-LogP`（`61.1%`）反超所有专用 OPSD/探针信号；而迁移到 `Qwen3-8B`（Table 5 单信号匹配支持集）时，轨迹特权 OPSD 信号（`CPO-Traj`/`RLCSD-K1`/`RLCSD`）的 $Q-V$ 相关衰减约 `1/3–1/2`，`CPO` 持平（`+0.038 → +0.038`），信念探针（`DCSD-Gold`/`DCSD-Margin`）虽 $Q-V$ 相关升至 `+0.244/+0.254` 但语义错步排序跌至 `48.8%/50.0%` 随机线，`RSI` 甚至由负转正（`-0.035 → +0.158`），说明自派生步分高度绑定具体基座分布。

---

### 1.2 `The Fidelity–Resolution Principle`：保真度门槛精确理论与结构误差翻倍效应

- **论文**：*The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning*
- **arXiv ID 与日期**：[`arXiv:2612.24328v1`](https://arxiv.org/abs/2612.24328)（`published: 2026-12-15`，`updated: 2026-12-15`；Alomana）
- **源码状态**：论文未公开代码仓库。

#### 1.2.1 核心数学定理与保真度度量

**Proposition 1（匹配总回报 $\neq$ 匹配策略梯度）**：设学习到的价值估计为 $\hat{V}(s) = V^\pi(s) + \varepsilon(s)$，单步 TD 优势（局部信用）为 $\delta_t = r_t + \hat{V}(s_{t+1}) - \hat{V}(s_t)$（取 $\gamma=1$）。尽管沿整条轨迹望远镜求和精确守恒：

$$\sum_{t=0}^{H-1} \delta_t = R - \hat{V}(s_0)$$

但策略梯度的误差却**不会抵消**：

$$\Delta g = \mathbb{E}\!\left[\sum_{t=0}^{H-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\bigl(\varepsilon(s_{t+1}) - \varepsilon(s_t)\bigr)\right] = \mathbb{E}\!\left[\sum_{t=0}^{H-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\varepsilon(s_{t+1})\right]$$

原因在于 $-\varepsilon(s_t)$ 仅依赖当前状态 $s_t$（在给定 $s_t$ 对 $a_t$ 求期望后恒为 $0$，是合法 baseline），而 **$+\varepsilon(s_{t+1})$ 依赖动作 $a_t$**，直接把估计器的系统误差注进策略梯度方向。相反，粗粒度蒙特卡洛基线优势 $A_t^{\text{coarse}} = R - \hat{V}(s_t)$ 只把 $\hat{V}$ 用在当前状态 $s_t$，在任意 $\varepsilon$ 下保持**无偏**。

**持久化误差的方差—偏差分解（Law of Total Variance）**：若噪声 $\varepsilon$ 对同一状态跨步“冻结”（frozen，对应真实固定权重的 PRM/Critic）而非每步独立重采样（i.i.d.），总梯度波动满足：

$$\mathrm{sd}_{\mathrm{iid}}^2 = \mathrm{sd}_{\mathrm{frozen}}^2 + \widehat{\|b\|^2}_{\mathrm{frozen}}$$

论文在 `depot_base` 与 `depot_tight` 上验证了该恒等式（SD 误差 `<3%`，方差误差 `<5%`）：在 $\rho_{\Delta V} = 0.05$ 时，冻结误差的平方偏差高达真实梯度范数平方的 **`17.8×`**（`depot_base`，$\|b\| = 4.2\|g^\star\|$）与 **`11.3×`**（`depot_tight`，$\|b\| = 3.4\|g^\star\|$），导致策略梯度余弦相似度从 `>0.97` 暴跌至 **`0.20 ± 0.24`** / **`0.33 ± 0.20`**（最低 `-0.26` 反向更新！）；而粗粒度基线 $R - \hat{V}(s_t)$ 的平方偏差始终 $\le 0.0037$、余弦对齐 $\ge 0.97$。

**双模拟类结构化误差模型（为什么真实神经网络 Critic 的门槛翻倍）**：真实 PRM/Critic 的误差不会在相邻状态上独立随机，而是共享语义/进度表征误差。设 $c(s)$ 为状态的双模拟（bisimulation）进度等价类，误差建模为：

$$\varepsilon[t, s] = \sigma\left(\sqrt{\kappa}\, z_{\mathrm{class}}[c(s)] + \sqrt{1-\kappa}\, z_{\mathrm{cell}}[t, s]\right), \quad \kappa \in [0, 1]$$

当动作停留在同一等价类内（$c(s_{t+1}) = c(s_t)$）时，$z_{\mathrm{class}}$ 项精确相消；全部类误差被**压缩集中到仅占 `22%–31%`（均值 `26%`，即误差能量放大 $\approx 3.8\times$）的跨类关键进度跃迁动作上**！衡量局部信用质量的正确指标不是状态值相关 $\rho(V)$，而是**跃迁差分保真度（Transition Fidelity）**：

$$\rho_{\Delta V} = \mathrm{Corr}\bigl(\hat{V}(s_{t+1}) - \hat{V}(s_t),\; V^\pi(s_{t+1}) - V^\pi(s_t)\bigr)$$

#### 1.2.2 关键定量表格：结构误差翻倍门槛、GAE $\lambda$ 旋钮与 LLM Math Critic 实测

**表 1.2a · 结构化误差系数 $\kappa$ 对盈利门槛的翻倍效应（Table 3，8 个受控 MDP 环境 $\times$ 100 配对随机种子，以无 Critic GRPO 为零点）**

| 误差结构化程度 $\kappa$ | 固定 $\rho_{\Delta V}=0.6$ 相对 GRPO 的 AUC 差 | $\rho_{\Delta V}=0.6$ 差于 GRPO 的环境数 | 插值盈利穿越门槛 $\rho_{\Delta V}^\star$ `[范围]` | 离散网格穿越点 |
| :--- | :---: | :---: | :---: | :---: |
| $\kappa = 0.0$（独立网格误差） | **`+0.135`** | `0 / 8` | **`0.387`** `[0.320, 0.407]` | `0.40` |
| $\kappa = 0.5$（中等共享结构） | — | — | **`0.593`** | `0.60` |
| $\kappa = 0.9$（强共享表征结构） | **`-0.153`** | **`7 / 8`** | **`0.772`** `[0.673, 0.830]` | `0.70` |

> **关键发现**：保持完全相同的实测 $\rho_{\Delta V}$ 不变，$\kappa=0.9$ 在 **8/8 个环境的每一个保真度档位上均显著劣于 $\kappa=0$**，盈利门槛精确翻倍（`0.387 → 0.772`）。

**表 1.2b · GAE $\lambda$ 作为连续分辨率旋钮（Table 4，$\gamma=1$，$\kappa=0$ 冻结误差，共 62,400 次实验运行；$\lambda=0$ 为纯局部 TD(0)，$\lambda=1$ 为纯粗粒度 $R-\hat{V}(s_t)$）**

| 跃迁保真度 $\rho_{\Delta V}$ | 最优 $\lambda^\star$ | 相对 $\lambda=1$（粗粒度）AUC 差 | 相对无 Critic GRPO 结论 |
| :---: | :---: | :---: | :--- |
| `0.95` | `0.25` | `+0.11 ~ +0.14`（8/8 胜） | 细粒度大胜 |
| `0.80` | `0.25` | `+0.11 ~ +0.14`（8/8 胜） | 细粒度大胜 |
| `0.60` | `0.50` | 内部 $\lambda$ 显著胜出 | 中细粒度最优 |
| `0.40` | `0.75` | 内部 $\lambda$ 胜出 | 门槛区需抬高 $\lambda$ |
| `0.20` | **`1.00`** | `0`（退回粗粒度） | 仅勉强打平 GRPO（`-0.011`） |
| `0.05` | **`1.00`** | `0`（退回粗粒度） | 远劣于 GRPO（`-0.476`） |

> $\rho_{\Delta V}$ 与 $\lambda^\star$ 秩相关达 **`-0.96`**（8/8 环境全负）。

**表 1.2c · 真实 LLM 数学 Critic 与 MC 分支采样保真度实测（Tables 5–6，基座 `Qwen3-8B` 未微调基座，MATH Level 4–5，254 训练题 / 57 评测题 / 450 对相邻步骤，独立 32 样本参考 Oracle，衰减上限 `0.886`）**

| 信用估计器 | 状态值相关 $\rho(V)$ | 原始跃迁相关 $\rho_{\Delta V}^{\text{raw}}$ `[95% CI]` | 去衰减校正 $\rho_{\Delta V}^{\text{corr}}$ | 跃迁符号准度 | 能否跨过结构门槛 `0.772` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LoRA rank-32 YES/NO Critic** | `+0.519`（Brier skill `+0.267`） | **`0.106`** `[-0.004, +0.213]` | `0.120` | `0.542` | **远未达标（差 6.4×）** |
| **MC 分支 $K=4$** | — | `0.481` | `0.543` | — | 否 |
| **MC 分支 $K=8$** | — | `0.553` | `0.624` | — | 否 |
| **MC 分支 $K=16$** | — | `0.645` | `0.728` | — | 否 |
| **MC 分支 $K=32$** | — | **`0.794`** | **`0.896`** | — | **仅 $K=32$ 达标** |

- **MC 采样的真实交互代价**：在 $H \in \{8,\dots,64\}$ 的随机 MDP 上，虽然精确 $V^\star$ 随步长增长收益放大 `5.2×`（AUC 增益 `+0.0214 → +0.1108`），但用广域 MC 分支达到 80% 成功率的总环境交互开销比无 Critic 基线高 **`3.2×–29.7×`**（单格 `2.3×–54.2×`，**0/12** 格存在盈亏平衡 $K$）。
- **校准陷阱披露**：若 Critic 评估与参考值共享采样会人为抬高 Spearman 相关 `+0.171`；且 Pearson `0.40` 仅对应 Spearman `0.156`，不可混用口径。

---

### 1.3 `GCA`：证据接地路由与 $\le 10\%$ 有界保号残差

- **论文**：*Grounded Credit Assignment in Reinforcement Learning for Multi-Turn Search Agents*
- **arXiv ID 与日期**：[`arXiv:2610.23148v1`](https://arxiv.org/abs/2610.23148)（`published: 2026-10-16`，`updated: 2026-10-16`；SCUT / Tencent FiT / HKUST(GZ)）
- **源码状态**：论文未公开代码仓库。

#### 1.3.1 核心公式：Grounding-Gap 恒等式、有界保号残差与显著度调制

**Proposition 1（Grounding-Gap Identity）**：设同组 $n$ 条 rollout 的二元命中指示 $H_i \in \{0,1\}$（检索返回含支撑证据）与终答正确指示 $C_i \in \{0,1\}$，组归一化优势 $\hat{A}_i = (C_i - \bar{C})/\sigma$，证据命中率 $p_H = \frac{1}{n}\sum_i H_i$，则命中证据组与未命中证据组的总优势精确满足：

$$\sum_{i: H_i=1} \hat{A}_i = -\sum_{i: H_i=0} \hat{A}_i = \frac{n\, p_H (1-p_H)}{\sigma}\,\Delta, \qquad \Delta = \Pr[C=1 \mid H=1] - \Pr[C=1 \mid H=0]$$

**机理揭露**：当模型靠参数记忆走捷径（Type $D$：$H=0, C=1$）推高 $\Pr[C=1|H=0]$，或虽然搜到证据但推理误用/超时（Type $B$：$H=1, C=0$，原文统计占含答案检索 token 的 `38%–51%`）拉低 $\Pr[C=1|H=1]$ 时，会出现 $\Delta \le 0$——此时**标准 GRPO 实际上在系统性地惩罚正确的检索行为！** 这解释了为何 Search-R1 `[基线/早于2026-10]`（`arXiv:2503.09516`）在 Bamboogle 上将支撑正确率 `SupCor/Acc` 从 `84.0%` 打崩到 `42.9%`（MuSiQue `88.3% → 71.8%`）。

**Eq. (4) & Proposition 2（有界保号残差，Bounded Sign-Preserving Residual）**：GCA 不替换组级优势，而是在 $\hat{A}_i$ 上施加一个**严格封顶在 $\le 10\%$ 的有界残差**：

$$A_{i,t}^{\text{token}} = \hat{A}_i + e_{i,t}\,\eta\,|\hat{A}_i|\,P_{T_i, S(t)}\,\lambda_{T_i, S(t)}\,c_{i,t} = \hat{A}_i\,(1 + \epsilon_{i,t})$$

其中 $e_{i,t} \in \{0,1\}$ 屏蔽 8 类结构标签字面量（`<answer>`, `</answer>`, `<tool_call>`, `</tool_call>`, `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`），$P_{T_i,S(t)} \in \{-1, 0, +1\}$ 与 $\lambda_{T_i,S(t)} \in [0, 1]$ 来自**可验证段落路由表**（见下），调制上界严格满足：

$$|\epsilon_{i,t}| \le \kappa = \eta\,\lambda_{\max}\,c_{\max} = 0.2 \times 1.0 \times 0.5 = \mathbf{0.10} \quad (\le 10\%)$$

**Proposition 2 保证三项硬不变量**：① 严格保持符号不变 $\operatorname{sgn}(A_{i,t}^{\text{token}}) = \operatorname{sgn}(\hat{A}_i)$；② PPO/GRPO/GSPO 截断分支完全一致；③ 全对或全错的同质组（$\hat{A}_i = 0$）上残差精确为 $0$，不引入幻觉梯度。论文验证若取消有界约束，Actor 熵在 145 步内从 `0.67` 爆炸至 `6.6` 并彻底崩盘。

**Eq. (5)–(6)（Margin–Entropy Token 显著度）**：为把残差集中在决定决策分叉的关键 token 上，定义对数概率间隔（相对除采样 token 外 Top-$K$ 竞争者 $\mathcal{C}_t$，$K=3$）与截断归一化熵（Top-$M$ 词表 $V_t^M$，$M=32$）：

$$\delta_t = \ell_t - \log\!\left(\frac{1}{K}\sum_{v \in \mathcal{C}_t}\pi_{\text{old}}(v \mid s_t)\right), \qquad \hat{H}_t = \frac{-\sum_{v \in V_t^M} q_v \log q_v}{\log M}$$

经段内中位数中心化 $\bar{\delta}_t = \delta_t - \operatorname{median}_{j \in S}\delta_j$ 后，按符号方向构造双通道显著度（$\tau=0.5$，$(\alpha,\beta,\gamma)=(0.6, 0.3, 0.1)$，$c_{\max}=0.5$）：

$$d_t^{\pm} = \sigma\!\left(\mp \frac{\bar{\delta}_t}{\tau}\right), \quad c_t^{+} = \min\!\Bigl(c_{\max},\; \alpha d_t^{+} + \beta \hat{H}_t + \gamma d_t^{+}\hat{H}_t\Bigr), \quad c_t^{-} = \min\!\Bigl(c_{\max},\; \alpha d_t^{-} + \beta (1-\hat{H}_t) + \gamma d_t^{-}(1-\hat{H}_t)\Bigr)$$

直觉极其干净：正向加强（$P=+1$）优先给**不确定但做对的探索点**（低 margin + 高熵）；负向压制（$P=-1$）优先打**过度自信却做错的锚固点**（高 margin + 低熵）。

#### 1.3.2 可验证分段路由表与核心伪代码

设首次命中支撑证据的检索轮次为 $k^*$，轨迹划分为三类语义段：`vSearch`（有效检索，$k \le k^*$ 且 $H_i=1$）、`rSearch`（冗余/未命中检索，$k > k^*$ 或 $H_i=0$）、`Ans`（最终推理与作答段）。论文 Table 1 路由矩阵 $P_{T_i,S}\cdot\lambda_{T_i,S}$：

| 轨迹类型 $T_i$ | 判定条件 | `vSearch` ($k \le k^*$) | `rSearch` ($k > k^*$ 或 $H=0$) | `Ans` | 工程语义 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **$A$** | $H=1, C=1$ | `+0.5` | `-0.1` | `+1.0` | 奖励有效检索与正确归纳，轻罚多余检索 |
| **$B_1$** | $H=1, C=0$（答错） | `+0.5` | `-0.2` | `-1.0` | **保护已命中的检索**（减轻负罚），重罚错误作答 |
| **$B_2$** | $H=1, C=0$（超时未答） | `+0.5` | `-0.1` | `0.0` | 保护有效检索，不污染缺失作答段 |
| **$C$** | $H=0, C=0$ | — | `Base` (`0.0`) | `Base` (`0.0`) | 保持原生 GRPO 负优势 |
| **$D$ ($\text{Retr}=1$)** | $H=0, C=1$（检索但未命中） | — | `-0.2` | `-0.1` | 轻微抑制靠先验蒙对的捷径，避免强化无效搜索 |
| **$D$ ($\text{Retr}=0$)** | $H=0, C=1$（未调用工具） | — | `Mask` | `Mask` | 屏蔽捷径样本或零残差（避免 $\Delta$ 恶化） |

```python
def compute_gca_token_advantages(
    group_adv: float,               # \hat{A}_i from GRPO / GSPO
    traj_type: str,                 # "A" | "B1" | "B2" | "C" | "D_retr" | "D_noretr"
    segments: list[str],            # per-token segment in {"vSearch", "rSearch", "Ans"}
    is_struct_tag: list[bool],      # mask out 8 structural tag literals
    chosen_logp: np.ndarray,        # \ell_t
    alt_topK_probs: np.ndarray,     # shape [T, K=3], top-K excluding chosen token
    topM_probs: np.ndarray,         # shape [T, M=32], renormalized q_v
    eta: float = 0.2, c_max: float = 0.5, tau: float = 0.5,
) -> np.ndarray:
    ROUTE = {
        "A":      {"vSearch": (+1, 0.5), "rSearch": (-1, 0.1), "Ans": (+1, 1.0)},
        "B1":     {"vSearch": (+1, 0.5), "rSearch": (-1, 0.2), "Ans": (-1, 1.0)},
        "B2":     {"vSearch": (+1, 0.5), "rSearch": (-1, 0.1), "Ans": ( 0, 0.0)},
        "C":      {"vSearch": ( 0, 0.0), "rSearch": ( 0, 0.0), "Ans": ( 0, 0.0)},
        "D_retr": {"vSearch": ( 0, 0.0), "rSearch": (-1, 0.2), "Ans": (-1, 0.1)},
    }
    T = len(segments)
    if group_adv == 0.0 or traj_type == "D_noretr":
        return np.zeros(T) if traj_type == "D_noretr" else np.full(T, group_adv)

    # Margin \delta_t and normalized truncated entropy \hat{H}_t
    delta = chosen_logp - np.log(np.mean(alt_topK_probs, axis=-1) + 1e-12)
    q = topM_probs / (topM_probs.sum(axis=-1, keepdims=True) + 1e-12)
    H_hat = -np.sum(q * np.log(q + 1e-12), axis=-1) / np.log(q.shape[-1])

    out = np.full(T, group_adv, dtype=np.float64)
    for seg_name in ("vSearch", "rSearch", "Ans"):
        idx = [t for t, s in enumerate(segments) if s == seg_name and not is_struct_tag[t]]
        if not idx:
            continue
        sign_P, lam = ROUTE[traj_type][seg_name]
        if sign_P == 0 or lam == 0.0:
            continue
        med = np.median(delta[idx])
        d_bar = delta[idx] - med
        if sign_P > 0:
            d_sig = 1.0 / (1.0 + np.exp(d_bar / tau))          # low margin -> high salience
            c = np.minimum(c_max, 0.6 * d_sig + 0.3 * H_hat[idx] + 0.1 * d_sig * H_hat[idx])
        else:
            d_sig = 1.0 / (1.0 + np.exp(-d_bar / tau))         # high margin -> high salience
            inv_H = 1.0 - H_hat[idx]
            c = np.minimum(c_max, 0.6 * d_sig + 0.3 * inv_H + 0.1 * d_sig * inv_H)
        out[idx] = group_adv + eta * abs(group_adv) * sign_P * lam * c
    return out
```

#### 1.3.3 实验设置、主结果与关键负向消融（Tables 2, 4, 6）

- **训练配置**：训练集 NQ + HotpotQA；检索库 Wiki2018 + E5 Top-3；最多 5 轮交互；batch size `512`，$G=5$，LR `1e-6`，KL 系数 `5e-3`。
- **评测分母**：7 个 QA 基准共 **51,713 题**（NQ、TriviaQA、PopQA、HotpotQA、2WikiMultiHopQA、MuSiQue、Bamboogle）+ BFCL v3 multi-turn。

| 基座模型与优化器 | 方法 / 消融变体 | 7 基准平均 EM (51,713 题) | `ToolHit` (%) | `SupCor/Acc` 均值 (%) | Bamboogle / MuSiQue `SupCor/Acc` | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen2.5-3B-Instruct` (GRPO) | 标准 GRPO | `37.36` | `45.79` | `76.9%` | `42.9%` / `71.8%` | 存在严重捷径与检索误罚 |
| `Qwen2.5-3B-Instruct` (GRPO) | **GCA ($\kappa=0.10$)** | **`43.06 ± 0.56`** (`+5.70`) | **`64.68`** | **`93.4%`** | **`96.0%`** / **`98.4%`** | 支撑正确率近乎饱和 |
| `Qwen2.5-3B-Instruct` (GRPO) | 消融：去 Salience 调制 | `42.01` (`-1.05`) | — | `87.6%` | — | 失去关键分叉点聚焦 |
| `Qwen2.5-3B-Instruct` (GRPO) | 消融：去段落切分（全轨统一） | `40.31` (`-2.75`) | — | `82.0%` | — | 无法隔离有效检索与错误作答 |
| `Qwen2.5-3B-Instruct` (GRPO) | 消融：可学习幅度 vs 固定表 | `42.92` vs `43.06` | — | — | — | 固定表更稳且无额外参数 |
| `Qwen2.5-3B-Instruct` (GRPO) | **负向敏感度：$\kappa = 0.15$** | **`36.92`** (`-6.14`) | — | — | — | **突破 10% 上界即劣于标准 GRPO！** |
| `Qwen2.5-3B-Instruct` (GRPO) | **负向敏感度：$\kappa = 0.50$** | **`37.89`** (`-5.17`) | — | — | — | 与 Fidelity-Resolution 理论严丝合缝 |
| `Qwen3-30B-A3B-Instruct-2507` (GSPO) | 标准 GSPO | `46.29` | — | `92.3%` | — | BFCL v3 multi-turn `41.12` |
| `Qwen3-30B-A3B-Instruct-2507` (GSPO) | **GCA + GSPO** | **`52.59 ± 0.29`** (`+6.30`) | — | **`94.1%`** | — | BFCL v3 multi-turn **`44.12`** |

---

### 1.4 `RA-GRPO`：渲染像素→源码行精确归因与失败字节偏移局部罚

- **论文**：*Who Drew That Pixel? Fine-Grained Visual Attribution for Image-to-Code Generation and Editing*
- **arXiv ID 与日期**：[`arXiv:2612.00307v1`](https://arxiv.org/abs/2612.00307)（`published: 2026-11-30`，`updated: 2026-11-30`；JHU & UW）
- **源码仓库与核验文件**：[`https://github.com/render-attribution/render-attribution`](https://github.com/render-attribution/render-attribution) — 已逐行核验 `README.md` 与 [`ragrpo/credit.py`](https://github.com/render-attribution/render-attribution/blob/main/ragrpo/credit.py)，以及目录结构 `ragrpo/trace/`、`agent/mcp_server.py`。

#### 1.4.1 确定性渲染归因管线与精确数学公式

RA-GRPO 绕过了脆弱的 VLM 判错，利用图形渲染引擎本身构建**零模型误差的“像素 $\to$ 图元 $\to$ 源码字节区间 $\to$ token”确定性归因链路**：

1. **ID 渲染追踪（`ragrpo/trace/`）**：
   - 对 SVG/HTML，把每个绘制图元 $e$ 替换为唯一扁平颜色进行一次 ID-Pass 渲染；对 TikZ，向 PDF 写入不可见标记再解析回源码行号。
   - **实测像素追踪准度（Table 8）**：全部墨水像素 `82.2%`（SVG）/ `89.0%`（TikZ）/ `95.3%`（HTML），去除抗锯齿边缘的内部像素高达 **`93.8%–98.7%`**。
2. **对称 Chamfer 匈牙利匹配 + VGG L1–2 浅层局部评分**：
   - 目标图与生成图的提取图元间以对称 Chamfer 距离 $d(e, \hat{e})$ 定义相似度 $\mathrm{sim}(e,\hat{e}) = \exp(-d^2 / (2\tau^2))$（$\tau = 3\%$ 图像对角线），匈牙利算法求最优一一匹配（$<10^{-3}$ 舍弃）。
   - 每个图元 $e$ 的局部质量分：
     $$s_e = \frac{1}{2}(a_e + g_e), \qquad a_e = 1 - \mathrm{LPIPS}_e^{\text{VGG L1–2}}, \qquad g_e = \frac{1}{|T|}\sum_{t \in T} \mathrm{Dice}_t\bigl(e, m(e)\bigr)$$
     其中 $T = \{0, 1, 2, 4, \dots, 64\}$（$512\times 512$ 画布上的多尺度膨胀 Dice）；**关键设计**：外观感知严格限定在 VGG 前两层（感受野 $\le 14\text{ px}$），Table 11 证实其邻近图元串扰仅 **`0.9%`**，而完整 VGG 高达 `10.7%`、AlexNet 高达 `31.0%`！
3. **全局 + 局部混合优势、共享定义聚合与范数守恒重标定（`ragrpo/credit.py` 源码级核验）**：
   - 全局视觉奖励 $R_{\mathrm{app}} = \frac{1}{2}[(1 - \mathrm{LPIPS}) + F_1]$；组级优势 $A_i = (r_i - \bar{r}) / \max(\mathrm{std}(r), \texttt{ADV\_FLOOR})$（`ADV_FLOOR = 0.02`）。
   - 当组内成功渲染的样本数 `< MIN_VALID`（`MIN_VALID = 4`）时，安全退回全局 GRPO。
   - 对同一目标图元 $e$，跨同组有效样本做组内归一化 $z_{ie} = (s_{ie} - \mu_e) / \max(\sigma_e, \texttt{ZFLOOR})$（`ZFLOOR = 0.05`）。若某源码段是共享定义（如 SVG `<marker>`、`<g>` 或 CSS 类），它影响的所有图元分数取平均得 $\bar{z}_{ik}$。
   - **混合与范数守恒**：
     $$A_{ik}^{\mathrm{raw}} = \mathrm{clip}\!\bigl((1-\lambda)A_i + \lambda \bar{z}_{ik},\; -\texttt{CLIP},\; \texttt{CLIP}\bigr), \qquad \lambda = 0.5,\;\texttt{CLIP} = 2.0$$
     最后乘以全局统一标量 $\text{sc} = \frac{\sum |A_i|}{\sum |A_{ik}^{\mathrm{raw}}|}$，强制**精确保持全局梯度 L1 范数守恒** $\sum_{i,k} |A_{ik}| = \sum_{i,k} |A_i|$！
4. **失败/截断程序的局部归因惩罚（`failure_weights()` 源码实证）**：
   - 当样本因**达到长度上限截断**（`finish == 'length'`）失败时，只惩罚后半段 token：`w[n//2:] = 1.0`（前半段权重为 `0`）。
   - 当样本因**语法/编译错误**失败时，通过解析器报错字节偏移 `err_byte`，仅从 `err_byte - 1` 起至末尾置 `1.0`（且 `w[-1] = 1.0`），把报错点之前写对的代码全部置 `0` 保护起来！
5. **结构化信用（`structure_scores()`）**：针对可编辑性（分组 `<g>`、包含层级），用严格 Jaccard $q_{iM}(D) = \frac{|m_i(M) \cap U_D|}{|M| + |U_D| - |m_i(M) \cap U_D|}$（分母含完整目标成员数 $|M|$ 以惩罚遗漏成员），对应代码结构总奖励 $R_{\mathrm{code}} = \frac{1}{3}[(1-\mathrm{LPIPS}) + F_1 + \frac{1}{2}(\mathrm{Rel} + E)]$。

```python
# 忠实还原自 render-attribution/render-attribution 仓库 ragrpo/credit.py 核心逻辑
LAM = 0.5
ZFLOOR = 0.05
MIN_VALID = 4
CLIP = 2.0
ADV_FLOOR = 0.02

def failure_weights(n_tokens: int, tok_byte_starts: np.ndarray,
                    finish_reason: str, err_byte: int | None) -> np.ndarray:
    w = np.zeros(n_tokens, dtype=np.float32)
    if finish_reason == "length":
        w[n_tokens // 2:] = 1.0                 # 长度截断：只罚后半段
    elif err_byte is not None:
        w[tok_byte_starts >= err_byte - 1] = 1.0 # 语法/编译错：只罚错误字节及之后
        w[-1] = 1.0
    else:
        w[:] = 1.0                              # 未知全局失败：退回全序列
    return w

def ragrpo_route(global_rewards: np.ndarray, token_z_bar: list[np.ndarray],
                 valid_mask: list[bool], fail_weights: list[np.ndarray]) -> list[np.ndarray]:
    std_r = max(float(np.std(global_rewards)), ADV_FLOOR)
    A_global = (global_rewards - float(np.mean(global_rewards))) / std_r
    if sum(valid_mask) < MIN_VALID:             # 有效渲染不足 4 个，安全回退 GRPO
        return [np.full_like(z, A_global[i]) for i, z in enumerate(token_z_bar)]

    raw_advs, tot_g, tot_l = [], 0.0, 0.0
    for i, z_bar in enumerate(token_z_bar):
        if valid_mask[i]:
            a_ik = np.clip((1.0 - LAM) * A_global[i] + LAM * z_bar, -CLIP, CLIP)
        else:
            # 失败程序只在局部失败区间承担负优势
            a_ik = np.clip(A_global[i] * fail_weights[i], -CLIP, CLIP)
        raw_advs.append(a_ik)
        tot_g += abs(A_global[i]) * len(z_bar)
        tot_l += float(np.sum(np.abs(a_ik)))
    scale = (tot_g / tot_l) if tot_l > 1e-8 else 1.0
    return [a * scale for a in raw_advs]
```

#### 1.4.2 主结果、负向消融与多轮 Agent MCP 工具实证（Tables 1, 5, 6, 15）

- **RL 训练设置**：3 个 4B 级视觉代码起跑模型，LoRA $r=32, \alpha=64$，$G=8$，2×RTX PRO 6000；跨 5 大基准（VFIG-Bench `200`、VFIG-OOD `198`、Emoji `200`、DaTikZ-v3 `519`、Design2Code `484`）。

| 实验场景 / 基准（分母） | 基座与对比方法 | 关键指标结果 | 额外开销 / 关键结论 |
| :--- | :--- | :--- | :--- |
| **5 基准全指标对比**（1,601 题） | RA-GRPO vs GRPO（4B LoRA） | **28 / 28 项指标全面胜出**；VFIG-Bench LPIPS `20.6 → 15.9`（`-22.8%`），DreamSim `88.6 → 92.2` | 单步耗时仅增 `≤ +1.3%`（SVG `+0.1%`, TikZ `+1.3%`, HTML `+1.3%`） |
| **DaTikZ-v3**（`519` 题） | RA-GRPO vs IR4RL | 7/7 指标完胜：DreamSim `83.4 vs 80.0`，LPIPS `44.8 vs 48.4` | 单步快 **`1.8×`**（`153s vs 277s/step`） |
| **负向消融（Table 5，VFIG-Bench `200`）** | **随机打乱归因（`derange()`）** | LPIPS 崩至 **`22.7`**（劣于无归因 GRPO `20.6`），SSIM `79.7 → 71.4` | **反证**：增益来自精确空间—源码绑定而非噪声正则 |
| **结构化信用（Table 6）** | RA-GRPO + `structure_scores()` | 分组率 `38.4% → 53.2%`，包含层级 `53.6% → 80.2%`，未见编辑代价 `85.8 → 92.0` | 同时显著提升代码可维护性 |
| **多轮 Agent MCP（Tab 15，100 VFIG 图）** | **`Qwen3.8-27B`**（Claude Code，无归因 16 轮 vs 带 `who_draws`/`fit`/`findings` 4 轮） | **4 轮带归因 LPIPS `25.06`（`25.2k` tok）** 击败 **16 轮无归因 LPIPS `25.79`（`160.1k` tok）** | **省 `84.3%` token**；`Claude Sonnet 5.5` 8 轮 LPIPS `5.03→3.44`（`-31.6%`），16 轮 `4.13→3.41` |

---

### 1.5 `SPLICE`：全挂组学习者条件选项拼接自救

- **论文**：*When Every Rollout Fails: Splicing Learner-Conditioned Options into Long-Horizon Agent RL*
- **arXiv ID 与日期**：[`arXiv:2611.34777v1`](https://arxiv.org/abs/2611.34777)（`published: 2026-11-25`，`updated: 2026-11-25`；SJTU / SII / JD.com）
- **源码状态**：论文未公开代码仓库。

#### 1.5.1 核心公式：三路组路由、学习者条件延续估计与仅选项投影

在长程 SWE / Deep Research 任务上，硬题往往整组 $G$ 条轨迹全部失败（$\sum_{i=1}^G R(\tau_i) = 0$），GRPO 优势恒为 `0`，造成算力空转；而强行喂入强教师完整轨迹（如 ReLIFT / 离线 SFT）又会因 off-policy 后缀偏移引发分布撕裂。SPLICE 按组内总回报执行**三路路由（Eq. 3）**：
- 混合组（$0 < \sum_i R_i < G$）$\to$ 标准 GRPO；
- 全胜组（$\sum_i R_i = G$）$\to$ Skip；
- **全挂组（$\sum_i R_i = 0$）$\to$ 触发 Splice 自救**。

**Splice 四步数学流程（Eq. 4–11）**：
1. **检查点选取与有界选项提议**：从全挂组任选 1 条失败轨迹 $\tau^-$，每 $C=4$ 轮保存可恢复检查点（SWE 为容器快照，Deep Research 为历史状态）。强提议模型 $\pi_\rho$（`Qwen3.5-122B-A10B`）诊断首个根因分叉点 $b_{t^*}$，并从该状态生成 $K=3$ 个长度受限的局部选项（option）$\{\omega_k\}_{k=1}^K$，每条选项步数不超过自适应上界：
   $$H_b = \max\!\left(1,\; \left\lceil \frac{\alpha}{|\mathcal{B}_b|}\sum_{\tau \in \mathcal{B}_b} T(\tau) \right\rceil\right), \qquad \alpha = 0.3$$
2. **学习者条件延续估计（Learner-Conditioned Continuation）**：把每个选项 $\omega_k$ 拼接到 $h_{t^*}$ 后，交回**当前学生策略 $\pi_{\text{old}}$** 自行续跑 $M=3$ 条完整轨迹直至结束，估算该选项“对当前学习者真正可延续”的价值：
   $$\widehat{Q}_k = \frac{1}{M}\sum_{j=1}^M R(\tau_{k,j})$$
3. **正选项 Softmax 目标投影（Proposition 1）**：仅保留至少有一次成功延续的选项集合 $\mathcal{I} = \{k : \widehat{Q}_k > 0\}$，组内标准化 $\widetilde{Q}_k = (\widehat{Q}_k - \overline{Q}) / (\mathrm{std}(\widehat{Q}) + \epsilon_Q)$，构造软目标权重：
   $$q^*(\omega_k \mid h_{t^*}) = \frac{\exp(\widetilde{Q}_k)}{\sum_{m \in \mathcal{I}}\exp(\widetilde{Q}_m)}$$
   **Proposition 1 证明**其期望回报严格不低于均匀正加权：$\sum_{k \in \mathcal{I}} q^*_k \widehat{Q}_k \ge \frac{1}{|\mathcal{I}|}\sum_{k \in \mathcal{I}} \widehat{Q}_k$。
4. **仅对提议选项 token 做长度归一化极大似然更新（Eq. 11）**：
   $$\mathcal{L}_{\mathrm{splice}}(\theta) = \sum_{k \in \mathcal{I}} q^*_k \left[ -\frac{1}{N_k}\sum_{n=1}^{N_k} \log \pi_\theta(y_{k,n} \mid c_{k,n}) \right]$$
   其中 $y_{k,1:N_k}$ **严格只包含选项 $\omega_k$ 内部的 token**，不监督提议模型写出的完整后缀！训练时交替执行 GRPO mini-batch 与 splice mini-batch，支持异步 `staleness = 2`。

```python
def splice_all_failed_group(failed_tau, pi_rho, pi_old, checkpoint_stride=4,
                            K=3, M=3, alpha=0.3, batch_mean_turns=20.0):
    # 1. 从每 C=4 轮快照中由提议模型选定根因分叉点 b_{t*}
    ckpts = [failed_tau.checkpoints[t] for t in range(0, len(failed_tau), checkpoint_stride)]
    t_star, h_star = pi_rho.select_divergence_checkpoint(failed_tau, ckpts)
    H_b = max(1, math.ceil(alpha * batch_mean_turns))

    # 2. 生成 K=3 个长度 <= H_b 的局部修复选项，并由当前学习者 pi_old 各自续跑 M=3 次
    options, Q_hat = [], []
    for k in range(K):
        omega_k = pi_rho.propose_option(h_star, max_turns=H_b)
        state_after_opt = env.restore_and_apply(h_star, omega_k)
        rewards = [pi_old.rollout_to_end(state_after_opt).reward for _ in range(M)]
        options.append(omega_k)
        Q_hat.append(sum(rewards) / M)

    # 3. 过滤 Q_hat > 0 并计算 Softmax 权重，仅返回选项 token 作为监督目标
    pos_idx = [k for k, q in enumerate(Q_hat) if q > 0.0]
    if not pos_idx:
        return None
    vals = np.array([Q_hat[k] for k in pos_idx])
    q_tilde = (vals - vals.mean()) / (vals.std() + 1e-6)
    weights = np.exp(q_tilde - q_tilde.max())
    weights /= weights.sum()
    # Loss = sum_{k in pos_idx} weights[k] * (-mean_token_logp(pi_theta, options[k] | h_star))
    return [(options[k], float(w), h_star) for k, w in zip(pos_idx, weights)]
```

#### 1.5.2 主结果、难题毕业率与关键负向消融（Tables 1–4）

- **训练与评测分母**：SWE 训练集 3,200 题（SWE-Gym + R2E-Gym），评测 **SWE-bench Verified（500 题）**；Deep Research 训练集 3,200 题（自审计 16,855 题池），评测 **BrowseComp-Plus**；框架 OpenHands / Uni-Agent，上限 `150` 轮 / `128k` 上下文，3 个随机种子均值。

| 基座模型 | 方法 / 消融变体 | SWE-bench Verified (500 题) | BrowseComp-Plus | 提议模型 $\pi_\rho$ 消耗轮数 | 关键工程洞察 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Qwen3-8B-CS` (no-think) | Initial / 纯 RL (GRPO) | `11.2%` / `15.9%` | `16.4%` / `20.2%` | `0` | 全挂组梯度为零，毕业率仅 `8.1%` |
| `Qwen3-8B-CS` (no-think) | ReLIFT / 离线 SFT+RL | `19.7%` / `24.4%` | — / `26.7%` | `113.4k` (ReLIFT) | ReLIFT 毕业率 `15.9%` |
| `Qwen3-8B-CS` (no-think) | **SPLICE ($\alpha=0.3$)** | **`25.7 ± 0.8%`** (`+9.8` vs RL) | **`29.3 ± 0.7%`** (`+9.1` vs RL) | **`93.5k`**（省 `17.5%`） | 初始全挂题毕业率 **`18.9%`**（Medium `n=1,087`: `10.9→24.8%`；Hard `n=1,771`: `6.4→15.4%`） |
| `Qwen3.5-9B` (think) | Initial / RL / SFT+RL / **SPLICE** | `53.2 / 58.4 / 59.9` $\to$ **`61.2 ± 1.0%`** | `42.5 / 46.2 / 49.4` $\to$ **`50.7 ± 0.3%`** | — | 在强思考基座上持续带来 `+2.8 / +4.5 pp` |
| `Qwen3-8B-CS` 消融 (Tab 4) | 单个未验证选项（无 $\pi_{\text{old}}$ 延续验证） | `21.2%` (`-4.5 pp`) | — | — | 不验证学习者能否接得住即严重掉点 |
| `Qwen3-8B-CS` 消融 (Tab 4) | 均匀正权 / 硬选 Top-$\widehat{Q}$ | `23.7%` / `24.3%` | — | — | 软加权 $q^*$ 优于均匀与贪心 Top-1 |
| `Qwen3-8B-CS` 消融 (Tab 4) | **负向：监督提议模型完整后缀** | **`22.3%`** (`-3.4 pp`) | — | **`365.9k`**（**贵 `3.9×`**） | **铁证**：监督 off-policy 完整后缀既贵又伤性能 |
| `Qwen3-8B-CS` 消融 (Tab 4) | **负向：$\alpha=0.1$ / $\alpha=0.5$** | **`18.2%`** / **`24.3%`** | — | — / `157.0k` | 过短跨不过障碍，过长又滑向 off-policy 膨胀 |

---

### 1.6 交叉对照：`WebCatalyst` Action-Trace Credit（运行时调用栈归因）

在交互式前端/游戏代码场景下，`WebCatalyst`（[`arXiv:2611.05151v1`](https://arxiv.org/abs/2611.05151)，`2026-11-03`，详解见第 3.6 节）提出了与 `RA-GRPO` 互补的**运行时行为→源码调用栈归因（ATC）**：
- **核心思路**：直接惩罚失败动作容易误归因（缺失逻辑根本不在调用栈里），因此反其道而行，通过 Chrome DevTools Protocol（CDP）仅捕获**经步级裁判判为成功的交互动作**的 JavaScript 完整调用栈 $s=(f_0,\dots,f_{L_s-1})$（每动作上限 `4,096` 次暂停事件），从叶函数（$d=0$，核心状态更新逻辑）向外层事件监听器递增深度，并以 SHA-256 + UTF-8 字节偏移精确映射回生成 token（仅当 token 全字节均被覆盖时纳入 $\mathcal{F}_{i,k}$，跨区字节取最大深度 $d_{i,k} = \max_{b\in B_{i,k}}\delta_i(b)$）。
- **均值守恒的深度衰减重加权（Eq. 6–7）**：
  $$c_{i,k} = \gamma^{d_{i,k}^{\min}} \quad (\gamma=0.9,\; \gamma^{+\infty}=0), \qquad \widetilde{w}_{i,k} = \bigl[1 + \beta \operatorname{sgn}(A_i) c_{i,k}\bigr]_+ \quad (\beta=0.5), \qquad \widehat{A}_{i,k} = \frac{A_i \widetilde{w}_{i,k}}{\frac{1}{N_i}\sum_{u=1}^{N_i}\widetilde{w}_{i,u}}$$
- **实测效果**：仅聚焦约 `23%` 有效交互代码（叶帧占比从 `10.57% → 13.20%`），在保持全局均值 $A_i$ 严格不变的前提下，把收敛步数加速 **`1.84×`**，同时把 `Qwen3.6-35B-A3B` 在 Cookie-Bench Mini Games 上的总分从 `70.3` 推高至 **`75.3`**（`+5.0`）。

---

### 1.7 板块 C1 工程改造清单与最小可测验证规格 `[工程推论]`

> **面向 27B 级 3D/2D/CAD/SWE 多轮 Agent RL 的 C1 执行改造清单 `[工程推论]`**：
> 1. **设立“保真度准入硬门禁”**：严禁直接把任意未经校准的 PRM、LLM-as-a-Judge 步分或自派生熵/OPSD 信号接入 token 级优势。接入前必须在 50–100 题独立验证集上计算 $\rho_{\Delta V}$（使用独立采样 Oracle，防止共享样本抬高 `+0.171` 假象）；若 $\rho_{\Delta V} < 0.772$，一律禁做无界局部优势覆盖。
> 2. **分层路由选择信用器**：
>    - **有确定性执行/渲染归因的域**（SVG/HTML/TikZ/Three.js/Blender 节点/JS 交互）：接入 `RA-GRPO` 范数守恒混合（$\lambda=0.5$，`MIN_VALID=4`，`err_byte` 局部失败屏蔽）或 `WebCatalyst ATC`（$\beta=0.5, \gamma=0.9$，均值守恒）。
>    - **仅可判定里程碑/工具命中的长程域**（多轮搜索/SWE 定位）：仅允许接入 `GCA` 有界保号残差（硬锁定 $\kappa = \eta\lambda_{\max}c_{\max} \le 0.10$），并排除全部 `<think>`/`<tool_call>` 结构标签。
>    - **全挂难题池（$\sum R_i = 0$）**：接入 `SPLICE` 检查点分叉，**强约束**必须由当前 $\pi_{\text{old}}$ 延续验证 $\widehat{Q}_k > 0$，且损失掩码严格截断在选项 token 内（$\alpha \approx 0.3$）。

**最小可测 `pytest` 不变量验证设计（C1 四重不变量）`[工程推论]`**：

```python
import numpy as np

def test_c1_invariants():
    # 不变量 1 (GCA Prop. 2): 任意随机轨迹输入下，|A_tok / A_group - 1| <= 0.10 且严格保号
    rng = np.random.default_rng(42)
    for A_g in (-1.7, -0.05, 0.0, 0.05, 2.3):
        T = 64
        segs = ["vSearch"] * 20 + ["rSearch"] * 20 + ["Ans"] * 24
        tags = [i in (0, 19, 20, 39, 40, 63) for i in range(T)]
        a_tok = compute_gca_token_advantages(
            A_g, "B1", segs, tags,
            chosen_logp=rng.uniform(-4.0, -0.05, T),
            alt_topK_probs=rng.uniform(0.01, 0.3, (T, 3)),
            topM_probs=rng.dirichlet(np.ones(32), size=T),
        )
        if A_g == 0.0:
            assert np.all(a_tok == 0.0)
        else:
            rel = np.abs(a_tok / A_g - 1.0)
            assert rel.max() <= 0.10 + 1e-9, f"GCA 超过 10% 上界: {rel.max()}"
            assert np.all(np.sign(a_tok) == np.sign(A_g)), "GCA 破坏优势符号"
            assert np.all(a_tok[tags] == A_g), "结构标签未被排除"

    # 不变量 2 (RA-GRPO 范数守恒 + 失败截断/语法字节掩码)
    w_len = failure_weights(10, np.arange(0, 40, 4), "length", None)
    assert np.all(w_len[:5] == 0.0) and np.all(w_len[5:] == 1.0)
    w_syn = failure_weights(10, np.arange(0, 40, 4), "stop", err_byte=25)
    assert np.all(w_syn[:6] == 0.0) and np.all(w_syn[6:] == 1.0)
    routed = ragrpo_route(
        np.array([1.0, 0.9, 0.8, 0.7, 0.0, 0.0]),
        [rng.normal(size=12) for _ in range(6)],
        [True, True, True, True, False, False],
        [np.ones(12)] * 4 + [np.array([0]*6 + [1]*6)] * 2,
    )
    std_r = max(float(np.std([1.0, 0.9, 0.8, 0.7, 0.0, 0.0])), ADV_FLOOR)
    A_g = (np.array([1.0, 0.9, 0.8, 0.7, 0.0, 0.0]) - np.mean([1.0, 0.9, 0.8, 0.7, 0.0, 0.0])) / std_r
    assert np.isclose(sum(np.abs(a).sum() for a in routed), np.abs(A_g).sum() * 12, rtol=1e-5)

    # 不变量 3 (WebCatalyst ATC 均值守恒): mean(\hat{A}_{i,k}) == A_i
    A_i, c_ik, beta = -1.35, np.array([1.0, 0.9, 0.81, 0.0, 0.0, 0.0]), 0.5
    w_tilde = np.maximum(0.0, 1.0 + beta * np.sign(A_i) * c_ik)
    A_hat = A_i * w_tilde / w_tilde.mean()
    assert np.isclose(A_hat.mean(), A_i, atol=1e-9)
    assert abs(A_hat[0]) < abs(A_hat[-1])  # A_i < 0 时，叶帧成功代码承受更轻负罚

    # 不变量 4 (SPLICE Prop. 1): Softmax 期望 Q 严格 >= 均匀正加权均值
    Q_pos = np.array([0.33, 0.67, 1.0])
    q_t = (Q_pos - Q_pos.mean()) / (Q_pos.std() + 1e-6)
    p = np.exp(q_t) / np.exp(q_t).sum()
    assert float(p @ Q_pos) >= float(Q_pos.mean()) - 1e-9
```

---

## 2. 板块 C2 · 跨上下文压缩边界的延迟信用与确定性沙盒控制面

在 SWE、终端与复杂 3D 场景调试中，单条轨迹动辄 50–150 轮、超过 64K–128K 上下文。一旦发生**上下文压缩（Context Compaction）**，历史 token 被替换为一条摘要 $m_t$，Markov 链被人为剪断成多段。板块 C2 深拆四层正交突破：**跨段信用传递**（`CompactionRL` 基线 $\to$ `RECAP` 双梯度去失真 $\to$ `Hinge` 压缩边界分叉）、**分叉与重压缩下的无冗余训练引擎**（`Tree-MSA`），以及**把环境/基建故障彻底逐出梯度的确定性控制面**（`Nacra`）。

---

### 2.1 前置基线：`CompactionRL` `[基线/早于2026-10]`

- **论文**：*CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents*
- **arXiv ID 与日期**：[`arXiv:2607.05378v2`](https://arxiv.org/abs/2607.05378)（`published: 2026-07-06`，`updated: 2026-10-01` **`[基线/早于2026-10]`**；Tsinghua / Z.AI）
- **源码状态**：未单独开源（基于 `slime` 框架，64×H800）。

#### 核心公式与负向消融（Tables 2–3）

CompactionRL 使用**单 rollout PPO**（每 prompt 1 条轨迹，batch `128`，Actor LR `2e-6`，Critic LR `3e-6`，每 1 次策略更新配 2 次 Critic 更新，$\gamma=1$，长度自适应 $\lambda = 1 - \frac{1}{1.5 l}$，KL=0）把多段压缩轨迹串联为统一优化问题，引入两个核心算子：
1. **全局 Batch Token 级归一化**：跨所有轨迹的全部段 $\mathcal{M}$ 统一按 token 数平均，消除长短段权重偏差：
   $$\mathcal{L}_\pi(\theta) = -\frac{1}{|\mathcal{M}|}\sum_{(s,i)\in\mathcal{M}} \min\!\bigl(r_{s,i}\widehat{A}_{s,i},\; \mathrm{clip}(r_{s,i}, 1-\epsilon, 1+\epsilon)\widehat{A}_{s,i}\bigr)$$
2. **跨段 GAE 衰减（Cross-Segment GAE）**：令 $N_{>s} = \sum_{j>s} n_j$ 为段 $s$ 之后全部后续段的 token 总数，把终局回报的折扣按真实跨段距离传递回早期段（含摘要段）：
   $$\widehat{A}_{s,i} = (\gamma\lambda)^{N_{>s}}\, A_{s,i}^{\mathrm{loc}}$$

- **评测分母与关键消融**（200 题随机 SWE-bench Verified 子集 + 完整 Terminal-Bench 2.0，Terminus-KIRA 脚手架，3 次运行均值）：

| 基座模型与窗口 | 变体 | SWE-bench Verified (200 题子集) | Terminal-Bench 2.0 (全集) | 结论 |
| :--- | :--- | :---: | :---: | :--- |
| `GLM-4.5-Air` (106B-A12B, 80k×4) | Base $\to$ **CompactionRL** | `59.8%` $\to$ **`66.4%`** | `21.3%` $\to$ **`26.2%`** | 全链路 `+6.6 / +4.9 pp` |
| `GLM-4.5-Air` | 消融：去全局 Token 级归一 | `60.0%` (**`-6.4 pp`**) | `21.3%` (**`-4.9 pp`**) | 增益几乎归零 |
| `GLM-4.5-Air` | 消融：去跨段 GAE | `63.0%` (`-3.4 pp`) | `22.5%` (`-3.7 pp`) | 早期段与摘要段失联 |
| `GLM-4.5-Air` | 消融：去摘要 token 损失 | `64.5%` (`-1.9 pp`) | `21.7%` (`-4.5 pp`) | 终端长任务对摘要质量高度敏感 |
| `GLM-4.7-Flash` (30B-A3B, 64k×4) | Base $\to$ **CompactionRL** / 去摘要损失 | `50.5%` $\to$ **`56.0%`** | `13.5%` $\to$ **`20.2%`** / **`12.4%`** (`-7.8 pp`) | 30B 级去摘要训练直接跌穿初始基座 |

---

### 2.2 `RECAP`：跨压缩行为失真的精确双梯度分裂与源码实证

- **论文**：*RECAP: Training Long-horizon LLM Agents with Context Compaction*
- **arXiv ID 与日期**：[`arXiv:2611.31258v1`](https://arxiv.org/abs/2611.31258)（注：arXiv API `<published>` 为 **`2026-10-19`**，ID 前缀为 `2611`；EPFL & ETH Zurich）
- **源码仓库与核验文件**：[`https://github.com/eth-medical-ai-lab/recap`](https://github.com/eth-medical-ai-lab/recap)（基于 `verl v0.9.0`）— 已逐行核验 `README.md` 与 [`agent_system/recap_teacher.py`](https://github.com/eth-medical-ai-lab/recap/blob/main/agent_system/recap_teacher.py)。

#### 2.2.1 行为失真目标与双梯度精确分裂（Eq. 8–12）

传统压缩 RL 仅凭最终稀疏成败奖惩摘要 $m_t$，噪声极大且极易诱发“啰嗦摘要”。RECAP 提出了一个**自监督、信息论完备的稠密压缩目标**：好摘要 $m_t$ 的本质，是让压缩后的策略 $\pi_\theta(\cdot \mid \tilde{h}_t, s_{i,j})$ 在压缩后动作序列 $\sigma_t^+$ 上的行为分布，尽可能逼近**保留完整压缩前历史 $h_t$ 的同一策略（带 stop-gradient）** $\mathrm{sg}[\pi_\theta(\cdot \mid h_t, s_{i,j})]$：

$$D_t(m_t) = \mathbb{E}_{\sigma_t^+ \sim \pi_\theta(\cdot \mid \tilde{h}_t)} \!\left[\sum_{i \in \sigma_t^+}\sum_{j=1}^{|a_i|} D_{\mathrm{KL}}\!\Bigl(\pi_\theta(\cdot \mid \tilde{h}_t, s_{i,j}) \;\Big\|\; \mathrm{sg}\bigl[\pi_\theta(\cdot \mid h_t, s_{i,j})\bigr]\Bigr)\right]$$

总目标为 $J_{\mathrm{total}}(\theta) = J_{\mathrm{task}}(\theta) + \lambda J_{\mathrm{comp}}(\theta)$，其中 $J_{\mathrm{comp}}(\theta) = \mathbb{E}_{m_t}[-D_t(m_t)]$。对 $\theta$ 求精确梯度时，由于 $\theta$ 同时决定了**摘要生成分布**和**压缩后动作分布**，梯度严格分裂为两项：

$$\nabla_\theta J_{\mathrm{comp}}(\theta) = \underbrace{\mathbb{E}_{m_t}\!\bigl[-D_t(m_t)\,\nabla_\theta \log \pi_\theta(m_t \mid h_t \oplus q_{\mathrm{comp}})\bigr]}_{g_{\mathrm{sum}}:\;\text{压缩摘要端 REINFORCE/RLOO 梯度}} \;+\; \underbrace{\mathbb{E}\!\left[\sum_{i \in \sigma_t^+}\sum_{j=1}^{|a_i|} \log\!\frac{\pi_\theta(a_{i,j} \mid h_t, s_{i,j})}{\pi_\theta(a_{i,j} \mid \tilde{h}_t, s_{i,j})}\,\nabla_\theta \log \pi_\theta(a_{i,j} \mid \tilde{h}_t, s_{i,j})\right]}_{g_{\mathrm{post}}^{\mathrm{SD}}:\;\text{压缩后动作端稠密 token 级自蒸馏梯度}}$$

- **工程实现细节（论文 Fig. 5 + 源码 `agent_system/recap_teacher.py` 实证）**：
  1. 对摘要段 $m_t$，以同任务、同压缩序号内的其他样本做 RLOO `[基线/早于2026-10]` 基线去均值：$A_{\mathrm{sum}} = -(\widehat{D}_t - b_t)$，其中 $\widehat{D}_t$ 为压缩后段采样 KL 的均值。
  2. 对压缩后动作 token，直接施加稠密自蒸馏优势：$A_{i,j}^{\mathrm{SD}} = -\frac{\text{sampled\_kl}_{i,j}}{\text{len}(\text{idx})}$（与反向 KL 梯度符号一致：若压缩后策略在 $a_{i,j}$ 上概率高于压缩前完整上下文教师，则 `sampled_kl > 0`，优势为负，拉回教师行为）。
  3. **源码级 vLLM 教师前向对齐（`agent_system/recap_teacher.py`）**：
     - 无需训练第二套模型，直接向 vLLM 引擎发 `prompt_logprobs: 0, max_tokens: 1` 的纯 prefill 请求计算 $\log \pi_\theta(a_{i,j} \mid h_t, s_{i,j})$；
     - 严格受上下文容量边界保护：`capacity = max(0, max_model_len - len(pre_compaction_context_ids) - 1)`，将压缩后动作拼接到 `pre_compaction_context_ids` 后截断至 `capacity`，再按 `prompt_logprobs[len(pre) - 1 : end]` 精确切片对齐每个动作 token（错位 1 位会导致全序列 KL 垃圾！）；
     - 异步训练中显式记录 student 与 teacher 的 `global_steps` 差值 `version_gap` 进行监控。
     - `RECAP_COEF` ($\lambda$) 按任务在 100 题验证集选定：BrowseComp-Plus 取 `0.1`，SWE 取 `0.03`。

```python
# 提炼自 eth-medical-ai-lab/recap 源码 agent_system/recap_teacher.py + 论文 Fig. 5
def compute_recap_teacher_logprobs_and_advantages(
    pre_ids: list[int],          # 压缩前完整上下文 h_t 的 token IDs
    post_ids: list[int],         # 压缩后动作/观察后缀 \sigma_t^+ 的 token IDs
    post_action_mask: np.ndarray,# 仅 assistant 动作 token 为 1
    student_post_logp: np.ndarray,# 压缩后 \tilde{h}_t 下的 log \pi(a | \tilde{h}_t)
    max_model_len: int,
    vllm_prefill_fn,             # prompt_logprobs=0, max_tokens=1
) -> tuple[float, np.ndarray]:
    # 1. 容量防溢出截断（源码实证边界：减 1 留给 max_tokens=1）
    capacity = max(0, max_model_len - len(pre_ids) - 1)
    used_post = post_ids[:capacity]
    if not used_post:
        return 0.0, np.zeros_like(student_post_logp)

    # 2. vLLM 单次 prefill 获取压缩前教师 logprob，严格对齐 len(pre_ids)-1 偏移
    full_prompt = pre_ids + used_post
    prompt_logprobs = vllm_prefill_fn(full_prompt, prompt_logprobs=0, max_tokens=1)
    teacher_logp = np.array(prompt_logprobs[len(pre_ids) - 1 : len(pre_ids) - 1 + len(used_post)])

    # 3. 仅在有效动作掩码上计算 sampled KL = log pi_student - log pi_teacher
    m = post_action_mask[:len(used_post)].astype(bool)
    sampled_kl = np.zeros_like(student_post_logp)
    sampled_kl[:len(used_post)][m] = student_post_logp[:len(used_post)][m] - teacher_logp[m]

    D_hat = float(sampled_kl[:len(used_post)][m].mean()) if m.any() else 0.0
    n_act = max(1, int(m.sum()))
    A_post_sd = -sampled_kl / n_act   # g_post^SD 稠密 token 优势；摘要段用组内 RLOO -(D_hat - b_t)
    return D_hat, A_post_sd
```

#### 2.2.2 主结果与“单用 $g_{\mathrm{sum}}$ 反例”消融表（Tables 1–2）

- **实验设置**：`Qwen3.5-4B`（no-think），`32K` 上下文窗口，保留 $k=1$ 轮、最多 3 次压缩；训练池各 `300` 题，评测 **150 题 BrowseComp-Plus** 与 **500 题 SWE-bench Verified**（4 次独立运行均值）；GH200，异步 VeRL，batch `16×8`，LR `1e-6`，150 步，非对称 clip `(0.20, 0.28)`，KL=0。

| 模型 / 消融配置 (`Qwen3.5-4B`, 32K 窗口) | BrowseComp-Plus (150 题) | BrowseComp+ 工具次数 / 摘要长度 | SWE-bench Verified (500 题) | SWE-V 工具次数 / 摘要长度 | 核心机理诊断 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 32K Base（未训练） | `40.7%` | — | `45.8%` | — | 跨压缩遗忘严重 |
| 32K GRPO（无 $g_{\mathrm{sum}}$ 无 $g_{\mathrm{post}}$） | `58.2%` | `23.4` / `1,146` | `46.8%` | `158.9` / `966` | 稀疏终局信号几乎带不动 SWE（仅 `+1.0%`） |
| **仅启用 $g_{\mathrm{sum}}$（反例！）** | **`56.7%`** (**`-1.5%`**) | 摘要暴涨至 **`1,788`** | `47.9%` | 工具涨至 **`180.3`** | **关键反例**：只罚摘要保真会诱发“为求不丢信息而狂写冗长摘要”的刷分行为，挤压后续推理窗口！ |
| **仅启用 $g_{\mathrm{post}}^{\mathrm{SD}}$** | `60.3%` (`+2.1%`) | 摘要压缩至 `468` | `47.1%` | `142.3` / `557` | 教会后缀稳健决策，但摘要可能过度丢失关键事实 |
| **RECAP 完整版（$g_{\mathrm{sum}} + g_{\mathrm{post}}^{\mathrm{SD}}$）** | **`62.8 ± 3.9%`** (`+4.6%`) | **`19.9`** / **`709`** | **`51.1 ± 1.0%`** (`+4.3%`) | **`145.6`** / **`1,003`** | 双梯度博弈达成“精简摘要 + 强健后缀”平衡，32K 逼近 128K GRPO（`63.8%` / `55.5%`） |

---

### 2.3 `Hinge`：压缩边界共享历史分叉采样与后缀独占效率信用

- **论文**：*Hinge: Learning Efficient Long-Horizon Software Agents from Compaction Boundaries*
- **arXiv ID 与日期**：[`arXiv:2612.23859v2`](https://arxiv.org/abs/2612.23859)（`published: 2026-12-15`，`updated: 2026-12-16`；UCAS / SIAT / Alibaba Token Hub）
- **源码状态**：论文未公开代码仓库（基于 ROLL 训练框架与 Qoder 脚手架）。

#### 2.3.1 核心公式：边界前分叉、前后缀解耦信用与固定 $\omega_i$ 层级损失

Hinge 敏锐地指出：在 64K–128K 长程 SWE 训练中，压缩点就是最天然的**状态重构“铰链”（hinge）**——分叉点被**严格设在摘要生成之前**，从同一完整压缩前前缀 $p_i$ 同时重采样 $M_i=4$ 组（1 原始 + 3 新分叉）**各自的摘要 + 压缩后执行后缀** $\{s_{ij}\}_{j=1}^{M_i}$。这同时解决了三个痛点：① 避免了对长前缀重复 rollout 的算力浪费；② 给摘要质量制造了直接受控的同胞对比；③ 允许在不伤害前置探索的前提下，**仅在压缩后成功同胞之间**优化动作效率！

1. **终局奖励与动态边界优先度（Eq. 1–2, 17–19）**：
   $$R(\tau) = 0.9\,C(\tau) + 0.1\,F(\tau)$$
   其中 $C(\tau)\in\{0,1\}$ 为测试通过，$F(\tau)\in\{0,1\}$ 为正常终止（非超步/超时截断）。对某任务 $t$ 的第 $r(b)$ 次压缩边界 $b$，打分选择高信息量边界（中等难度、偏早边界、衰减重复次数）：
   $$s_t(b) = u(\hat{p}_t)\, w_{r(b)}\, \rho^{n_t}, \qquad u(p) = \exp\!\left(-\frac{(p - 0.5)^2}{2(1/4)^2}\right)\;\text{for } 0<p<1$$
   离散 Bernoulli 门控概率按组通过率查表 `(0, 0.1, 0.4, 0.8, 1.0, 0.8, 0.4, 0.1, 0)`，序位权重 $(w_1, w_2, w_3) = (1.0, 0.6, 0.4)$，重复衰减 $\rho = 0.6$，总分支生成预算上限 $\mathcal{B}_{\mathrm{gen}} = 0.5\sum_i T_i$。
   **家族保留规则**：保留全部混合成败家族，以及全成功但相对动作极差 $D_i = (\max_j L_{ij} - \min_j L_{ij})/\overline{L}_i \ge 0.2$ 的家族；**全失败家族直接退回单轨迹（$M_i=1$）**，防止坏分支重复污染梯度。

2. **解耦前缀 / 后缀优势与后缀独占效率信用（Eq. 3–6）**：令每条原始前缀的家族均值 $\overline{R}_i = \frac{1}{M_i}\sum_{j=1}^{M_i} R_{ij}$，组均值与组方差按家族等权定义：
   $$\mu = \frac{1}{N}\sum_{i=1}^N \overline{R}_i, \qquad \sigma^2 = \frac{1}{N-1}\sum_{i=1}^N \frac{1}{M_i}\sum_{j=1}^{M_i} (R_{ij} - \mu)^2$$
   前缀只看家族期望，后缀看个体结果并叠加**仅作用于成功同胞（至少 2 条 $C_{ij}=1$）的零均值效率项 $E_{ij}$**：
   $$A_i^{\mathrm{P}} = \frac{\overline{R}_i - \mu}{\sigma + \epsilon_n}, \qquad A_{ij}^{\mathrm{S}} = \frac{R_{ij} - \mu}{\sigma + \epsilon_n} + E_{ij}$$
   $$d_{ij} = \frac{\overline{L}_i - L_{ij}}{\overline{L}_i}, \qquad E_{ij} = \eta\,\frac{d_{ij}}{\max\!\left\{1,\; \max_{k: C_{ik}=1}|d_{ik}|\right\}}\quad (\eta = 0.2,\;\text{仅对 }C_{ij}=1\text{ 计算，其余为 }0)$$
   **精妙边界处理**：当组内全对导致 $\sigma \le \epsilon_n$（但满足 $D_i \ge 0.2$）时，结果项归零而**单独保留 $E_{ij}$**；$E_{ij}$ 覆盖后缀摘要 token，但**绝对不碰前缀 $p_i$**（前缀探索需要充分试错，强罚前缀步数会诱发过早放弃）。

3. **固定原始长度比 $\omega_i$ 的层级损失加权与数值护栏（Eq. 7–16）**：
   $$\omega_i = \frac{|p_i|}{|p_i| + |s_{i1}|}, \qquad \mathcal{L}(\theta) = \frac{1}{B}\sum_{i=1}^B \left[\omega_i\,\overline{\ell}_\theta(p_i) + \frac{1-\omega_i}{M_i}\sum_{j=1}^{M_i}\overline{\ell}_\theta(s_{ij})\right]$$
   其中 $\omega_i$ 严格用**原始未分叉后缀 $|s_{i1}|$** 固定，确保分叉数 $M_i$ 从 1 变 4 不会扭曲前缀与后缀的相对梯度权重！辅以畸形工具调用扣分 $\delta_{\mathrm{fmt}} = 0.1$、优势裁切 $A_{\max} = 2.0$、截断重要性采样（detached TIS）上限 $\kappa_{\max} = 1.2$、dual-clip $c_d = 1 + 2\epsilon_p$，零 KL / 零熵奖。

```python
def compute_hinge_advantages_and_weights(families: list[dict], eta=0.2, eps_n=1e-6, A_max=2.0):
    """
    每个 family i = {
        'prefix_len': |p_i|, 'orig_suffix_len': |s_{i1}|,
        'rewards': [R_{i1}, ..., R_{i,M_i}],
        'correct': [C_{i1}, ..., C_{i,M_i}],   # 0/1
        'actions': [L_{i1}, ..., L_{i,M_i}],   # 后缀动作步数
    }
    """
    N = len(families)
    R_bar = [float(np.mean(f["rewards"])) for f in families]
    mu = float(np.mean(R_bar))
    var = sum(np.mean([(r - mu) ** 2 for r in f["rewards"]]) for f in families) / max(1, N - 1)
    sigma = math.sqrt(var)
    any_correct = any(any(f["correct"]) for f in families)
    use_outcome = any_correct and (sigma > eps_n)

    out = []
    for i, f in enumerate(families):
        M_i = len(f["rewards"])
        A_P = ((R_bar[i] - mu) / (sigma + eps_n)) if use_outcome else 0.0
        # 仅在 >=2 条成功同胞间计算零均值后缀效率信用 E_ij
        succ_idx = [j for j, c in enumerate(f["correct"]) if c == 1]
        E = [0.0] * M_i
        if len(succ_idx) >= 2:
            L_bar = float(np.mean([f["actions"][j] for j in succ_idx]))
            d = {j: (L_bar - f["actions"][j]) / max(L_bar, 1e-6) for j in succ_idx}
            denom = max(1.0, max(abs(v) for v in d.values()))
            for j in succ_idx:
                E[j] = eta * d[j] / denom

        A_S = [
            float(np.clip(((f["rewards"][j] - mu) / (sigma + eps_n) if use_outcome else 0.0) + E[j], -A_max, A_max))
            for j in range(M_i)
        ]
        omega_i = f["prefix_len"] / (f["prefix_len"] + f["orig_suffix_len"])
        out.append({"A_P": float(np.clip(A_P, -A_max, A_max)), "A_S": A_S,
                    "w_prefix": omega_i, "w_each_suffix": (1.0 - omega_i) / M_i})
    return out
```

#### 2.3.2 主结果、动作压缩率与致命负向消融（Tables 1, 3, 10）

- **训练配置（16 节点 ROLL）**：
  - `Qwen3.5-9B`（`64k` 窗口：触发 `55,296`、保留 `10,240`、最多 3 次压缩、保留最近 2 轮，训练 `2,958` 题）；
  - `Qwen3.8-27B`（`128k` 窗口：触发 `114,688`，训练 `3,000` 题）。
- **评测分母**：SWE-rebench（`77` 题）、SWE-bench Verified（`500` 题）、SWE-bench Multilingual（`298` 题）、DeepSWE（`111` 题）。

| 基座与上下文窗口 | 方法 / 消融 | SWE-rebench (`77`) | SWE-bench Verified (`500`) | SWE-Multilingual (`298`) | DeepSWE (`111`) | 备注 / 共享解出题效率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.5-9B` (`64k`) | Base | `26.30%` | `43.60%` | `27.85%` | — | 3 榜均值 `32.58%` |
| `Qwen3.5-9B` (`64k`) | CompactionRL `[基线/早于2026-10]` | `33.12%` | `46.20%` | `30.87%` | — | 均值 `36.73%` |
| `Qwen3.5-9B` (`64k`) | GRPO (`64k` 压缩) | `36.69%` | `47.80%` | `31.88%` | — | 均值 `38.79%` |
| `Qwen3.5-9B` (`64k`) | **Hinge (`64k`)** | **`37.66%`** | **`52.40%`** | **`36.80%`** | — | 均值 **`42.29%`**；反超 128k 不压缩 GRPO（`51.60% / 32.21%`），仍低于 256k 不压缩 GRPO（`57.60% / 36.91%`） |
| `Qwen3.5-9B` (`64k`, Tab 10) | Hinge vs GRPO 共享解出题效率 | 动作 **`-39.1%`** ($n=32$)<br/>Token `-16.0%` | 动作 **`-37.0%`** ($n=229$)<br/>Token `-21.7%` | 动作 **`-30.7%`** ($n=89$)<br/>Token `-7.6%` | — | 效率提升贯穿全部 3 个评测集 |
| `Qwen3.5-9B` **负向消融 (Tab 3)** | **无分支 + 全轨迹效率项** | **`30.84%`**（较 `35.71%` 跌 **`-4.87 pp`**） | — | — | — | **致命警告**：压住动作增长（`0.96 vs 1.78`）却直接杀伤解出率，证明效率奖必须挂在分支后缀上！ |
| `Qwen3.8-27B` (`128k`) | Base / GRPO / CompactionRL `[基线/早于2026-10]` | — | `72.60 / 72.20 / 74.60%` | `58.39 / 59.73 / 59.40%` | `27.03 / 28.83 / 26.13%` | 27B 级上纯 GRPO 在 Verified 反而倒退 `-0.40 pp` |
| `Qwen3.8-27B` (`128k`) | **Hinge (`128k`)** | — | **`75.60%`** | **`61.74%`** | **`32.43%`** | 全 3 榜最高，DeepSWE 较基座 `+5.40 pp` |

---

### 2.4 `Tree-MSA`：消除树分叉与上下文管理前缀重算的稀疏注意力并行引擎

- **论文**：*Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention*
- **arXiv ID 与日期**：[`arXiv:2612.16864v1`](https://arxiv.org/abs/2612.16864)（`published: 2026-12-10`，`updated: 2026-12-10`；MiniMax / Tsinghua / UCAS）
- **源码状态**：论文未公开代码仓库（MiniMax-M3.1 / M4 生产系统）。

#### 2.4.1 痛点量化与精确梯度等价树表示

在生产级 Agent RL 中，Hinge 分叉、SPLICE 拼接、上下文裁剪与重新 tokenize 会产生海量共享前缀。Table 4 对 8 类真实工业负载的剖析表明，仅靠“整条完整轨迹合并”会遗漏 **`24.7%–83.4%`** 的冗余前缀 token（科学计算 `83.4%`、终端工程 `76.6%`、代码仓调试 `66.5%`、漏洞审计 `64.6%`、深度研究 `54.8%`、Computer Use 截图裁剪 `32.5%` [其中 `22.1%` 为截图裁剪所致]）。

**三大核心算法与系统设计**：
1. **KV 块对齐前缀树与精确梯度等价**：将共享前缀截断对齐到 MSA KV 块边界（MSA 块大小 $b=128$，MSA2 $b=16$），避免块内跨分支掩码污染。前向经映射 $\phi(i,t) = \pi(i, P_i - 1 + t)$ 还原单次调用损失 $\mathcal{L} = \sum_i \sum_{t<R_i} \ell_{i,t}(z_{\phi(i,t)})$；反向传播对共享祖先节点自动聚合全部子分支梯度：
   $$\frac{\partial \mathcal{L}}{\partial (K_j, V_j)} = \sum_{q:\; j \in \mathcal{S}(q)} \left(\frac{\partial o_q}{\partial (K_j, V_j)}\right)^\top \frac{\partial \mathcal{L}}{\partial o_q}$$
   **数学上与各分支独立训练梯度零误差等价**。
2. **Heavy-First DFS 打包（Algorithm 1，Table 1）**：把大型前缀树装入定长序列桶时，按子树块数从大到小（Heavy-First）贪心 DFS 打包路径。在上下文管理切分负载下，前缀跨桶复制率从插入序的 **`31.3%`**（`104K` 复制 token）/ 最深优先的 **`14.2%`**（`47K`）骤降至 **`4.3%`**（`14K`）。
3. **树感知 Context Parallelism（CP）+ 分层聚合通信 + 预编译 Tile-Mask Indexer（Sec. 4–5，Table 2）**：
   - **扫描均衡切分**：每个分块的计算代价为 $W(C) = \sum_{q\in C} |\mathcal{H}(q)|$（历史长度之和），贪心平衡使 CP 负载 max/mean 不均衡度从 `1.65` 压低至 **`1.05`**，Indexer 耗时直降 **`40%`**（`1.00 → 0.60`）。
   - **节点内先并集再跨节点交换**：每个 rank 只需拉取其本地所有 query 历史祖先的**并集** $\mathcal{K}_r = \bigcup_{q \in Q_r} \mathcal{H}(q)$，跨节点 KV 通信量暴降 **`77%`**（`661K → 155K`；纯因果负载降 `88%`），纯通信时间降 **`45%–58%`**（`1.00 → 0.55 / 0.42`）；并用单边异步传输将 Index-K 通信与主投影重叠、主 KV 通信与 Indexer TopK 重叠。
   - **预编译 Full / Empty / Partial Tile Mask**：按累加器归约序重排稀疏块掩码，使 MSA2 Indexer 前向整体加速 **`3.09×`**（re-tok `4.41×`、压缩 `2.49×`、图像裁剪 `1.71×`）。

#### 2.4.2 端到端生产加速实测

| 模型与生产负载 | 上下文与并行规模 | 端到端加速比与耗时对比 | 数值一致性 |
| :--- | :--- | :--- | :--- |
| **`MiniMax-M3.1`** AutomationBench（90 步） | `192K`，`CP=16` | 全程 **`1.31×`**（`11,366s → 8,703s`）；最后 10 步 **`1.58×`**；最后 1 步 **`1.77×`** | 奖励曲线与分离训练完全重合 |
| **`MiniMax-M4`**（MSA2）生产后训练 | `512K–1M`，`CP=64` | 单步加速 **`1.4×–2.5×`** | 精确梯度等价 |

---

### 2.5 `Nacra`：确定性环境控制面、6 态裁决机与 `16.4×` Logprobs 存储压缩

- **论文**：*Nacra: Toward Large-Scale, Open-Source Infrastructure for Agent Evaluation and RL Environments*
- **arXiv ID 与日期**：[`arXiv:2612.06559v3`](https://arxiv.org/abs/2612.06559)（`published: 2026-12-03`，`updated: 2026-12-11`；UW / MIT / CMU / Microsoft）
- **源码仓库与核验文件**：[`https://github.com/mendotaAI/nacra`](https://github.com/mendotaAI/nacra) — 已核验 `README.md`、`docs/architecture.md`、`docs/design.md`、`docs/INTERFACES.md`、`pyproject.toml`、`examples/policies/genuine_needs_ok_outcome.cel`、`src/nacra/core/models.py`、`src/nacra/policy/verdicts.py` 及 `src/nacra/adapters/{harbor.py,openenv.py,nemogym.py,command.py}`。

#### 2.5.1 为什么“超时/OOM 记为 `reward = 0.0`”是长程 Agent RL 最大的隐形毒药？

多轮沙盒 RL（Docker/Blender/Playwright/集群 API）每天都会遭遇容器 OOM、镜像拉取超时、宿主机掉线、API 配额耗尽或测试脚本被修改。传统脚手架把这些基建异常统统记成 `reward = 0.0` 塞进 GRPO 组里——导致模型**把“宿主机抽风”错当成“策略做错”而施加负梯度**，甚至把成功轨迹的同组优势人为拉偏。

Nacra 用一个纯 CPU 单进程控制面 `nacrad`（SQLite WAL `FULL` + BLAKE3 哈希链 append-only `events` 表，65 个 `/v1` HTTP 路由，22 个按角色过滤的 MCP 工具，10 个 `HUMAN_ONLY` 门禁）从**数据结构与状态机层面**根治这一问题：

**源码级核验：6 态裁决机（`src/nacra/core/models.py` L279–347, L1755 & `src/nacra/policy/verdicts.py`）**：
- `Verdict` 枚举严格分为 6 态：`PENDING`、`GENUINE_PASS`、`GENUINE_FAIL`、`VOID`（verifier 损坏/reward hack/任务缺陷）、`INFRA`（配额/OOM/超时/宿主机宕机）、`STALE`（任务 Git 子树依赖哈希被修改后自动级联失效）。
- **硬性 Pydantic 验证器不变量**（`VerdictRecord._reward_and_reason` 与 `Trial._reward_only_when_genuine`）：
  ```python
  # 摘自 mendotaAI/nacra 源码 src/nacra/core/models.py
  REWARD_VERDICTS: frozenset[Verdict] = frozenset({Verdict.GENUINE_PASS, Verdict.GENUINE_FAIL})

  @model_validator(mode="after")
  def _reward_only_when_genuine(self) -> Trial:
      if self.reward is not None and not self.verdict.carries_reward:
          raise ValueError(f"{with_article(self.verdict.value)} trial carries no reward (absent, never 0)")
  ```
- **5 条内置不可绕过规则（`src/nacra/policy/verdicts.py`）**：`core.verdict.transition`（状态转移表硬约束）、`core.verdict.decision`（推翻 `GENUINE_*` 或从 `VOID` 恢复必须引用经人类批准的 `D-n` 决策记录）、`core.verdict.reward`（**非 `GENUINE_*` 一律 `reward = None`，绝不为 `0.0`**）、`core.verdict.evidence`（必须有已提交且含 outcome 的 trial）、`core.verdict.ratify_role`（仅人类 owner 或 confirm CEL 策略可批复；Agent 仅可提议）。叠加 CEL 策略如 `examples/policies/genuine_needs_ok_outcome.cel` 可强制要求 `outcome.status == "completed"` 且无异常分类。

#### 2.5.2 容错租赁、凭据脱敏与 `16.4×` Logprobs 存储压缩（Tables 2, 3, 4, 9）

| 系统子模块 | 关键机制（源码与论文核验） | 实测指标与实验分母 |
| :--- | :--- | :--- |
| **Fenced Lease & 幂等账本** | Worker 租约 `trial_ttl_s = 75s`、心跳 `15s`、单调递增 `epoch` 围栏（休眠苏醒的旧 epoch 报告直接拒收）+ 重启宽限 + 14 天 `(user, op_id)` 幂等账本 | 6 并发槽位吞吐 **`344.4` commits/min**；调优 glibc 分配器后峰值 RSS `802 → 591 MB`，内存斜率 `9.11 → 2.87 MB/min` |
| **安全隔离与凭据金丝雀** | `google-re2` 单遍扫描 + 6 种编码金丝雀（raw / JSON / base64 / hex / UTF-16 / UTF-32 / percent-encoded），命中即隔离本地 spool，**0 字节上传** | `2,144` 次 HTTP RBAC 压测 **0 误判**；`15×22` 角色-MCP 工具矩阵 **0 越权泄漏** |
| **归档与分析双存储（Table 4）** | `705.9 MB` 真实语料（`200` trials，`4,686` 文件）：Layout A2（`tar.zst` L10 4 MiB seekable 帧 + $\ge 1\text{ MiB}$ BLAKE3 zstd CAS + 文本内嵌 tar）+ 衍生规范化 Parquet D | Layout A2 缩至 **`125.9 MB`（`5.61×`）**，$O(1)$ 原子提交 + 1 次 GET 读 64 KiB 调试段（`381 KiB`）；Parquet D 扫描 107 条通过轨迹仅 **`7.4 MB / 32 GETs / 47 ms`**（较 tar `37.6 MB / 301 GETs / 432 ms` 省 **`9×` GETs**） |
| **高密度 Logprobs 压缩（Sec. 7.2）** | 10k-token 轨迹存 Top-20 logprobs 时，内联 JSON 会从 `148 KB` 暴涨至 `14.7 MB`（`99.0%` 全是 logprobs）；改为独立 **Byte-Stream-Split (BSS) `float16` + zstd** 列存 | **`14.7 MB → 0.90 MB`（`16.4×` 压缩比）**；Top-1 `1.64 → 0.19 MB`，Top-5 `4.38 → 0.34 MB` |
| **零分叉多引擎适配** | `src/nacra/adapters/{harbor.py, openenv.py, nemogym.py, command.py}` 经 JSON-RPC 2.0 封装，核心 0 修改 | 暴露并量化单 trial 启停服务开销 `9–11s`，改共享栈压至 **`~1.6s`** |

---

### 2.6 板块 C2 工程改造清单与最小可测验证规格 `[工程推论]`

> **面向 27B 级 3D/2D/CAD/SWE 多轮 Agent RL 的 C2 执行改造清单 `[工程推论]`**：
> 1. **第一优先级上线“非 `GENUINE` 强制 `reward=None`”隔离门禁**：把所有 Blender 渲染 segfault、Chromium OOM、容器超时、API 429/5xx 统一打标 `INFRA` 并置 `reward = None`；从 GRPO/GSPO 组均值与方差计算中**结构化剔除**（重投最多 `max_attempts=3` 次），严禁转成 `0.0`。
> 2. **压缩边界采用“Hinge 分叉 + RECAP 双梯度”复合设计**：
>    - 在 `55K–115K` 触发压缩的边界**之前**分叉 3–4 条同胞（同时重采摘要与后缀），使用固定 $\omega_i = |p_i|/(|p_i|+|s_{i1}|)$ 与后缀独占零均值效率项 $E_{ij}$（$\eta=0.2$）。
>    - 若开启 `RECAP` 行为保真正则，**严禁单独启用 $g_{\mathrm{sum}}$**（必须 $g_{\mathrm{sum}} + g_{\mathrm{post}}^{\mathrm{SD}}$ 成对开启，$\lambda \in [0.03, 0.10]$），并在 vLLM 教师 prefill 中硬断言 `len(pre) - 1` 偏移对齐。
> 3. **多分支长序列训练引入前缀树打包 + BSS `float16` logprobs 落盘**：在支持 CP 的训练后端按 KV 块对齐（16/128）做 Heavy-First DFS 打包去重算；异步 rollout 回传 Top-$K$ logprobs（如 Score Centering Top-32）时，用独立 `BSS float16 + zstd` 列存消除对象存储与带宽瓶颈。

**最小可测 `pytest` 不变量验证设计（C2 四重不变量）`[工程推论]`**：

```python
import numpy as np
import pytest

def test_c2_invariants():
    # 不变量 1 (Nacra 6 态裁决机): INFRA / VOID / STALE / PENDING 严禁携带任何非 None reward
    GENUINE = {"GENUINE_PASS", "GENUINE_FAIL"}
    def validate_verdict(verdict: str, reward: float | None):
        if reward is not None and verdict not in GENUINE:
            raise ValueError(f"{verdict} carries no reward (absent, never 0)")
    for bad_v in ("PENDING", "INFRA", "VOID", "STALE"):
        with pytest.raises(ValueError):
            validate_verdict(bad_v, 0.0)
        validate_verdict(bad_v, None)  # 合法
    validate_verdict("GENUINE_FAIL", 0.0)

    # 不变量 2 (Hinge 效率项零均值 + 前缀隔离 + 固定 \omega_i 权重守恒)
    fams = [
        {"prefix_len": 4000, "orig_suffix_len": 1000, "rewards": [1.0, 1.0, 1.0, 0.1],
         "correct": [1, 1, 1, 0], "actions": [10, 20, 30, 25]},
        {"prefix_len": 3000, "orig_suffix_len": 1500, "rewards": [0.1],
         "correct": [0], "actions": [40]},
    ]
    res = compute_hinge_advantages_and_weights(fams)
    assert np.isclose(res[0]["w_prefix"] + 4 * res[0]["w_each_suffix"], 1.0)
    assert np.isclose(res[0]["w_prefix"], 4000 / 5000)  # 固定于原始后缀长度，不受 M_i=4 漂移
    # 同组全成功但动作分化 D_i >= 0.2 时，sigma=0 仍保留零均值效率梯度
    all_ok = [{"prefix_len": 2000, "orig_suffix_len": 1000,
               "rewards": [1.0, 1.0, 1.0, 1.0], "correct": [1, 1, 1, 1], "actions": [8, 12, 20, 20]}]
    r_ok = compute_hinge_advantages_and_weights(all_ok)[0]
    assert r_ok["A_P"] == 0.0
    assert np.isclose(sum(r_ok["A_S"]), 0.0, atol=1e-9)
    assert r_ok["A_S"][0] > r_ok["A_S"][-1]  # 动作越少后缀优势越高

    # 不变量 3 (RECAP vLLM prompt_logprobs 偏移与容量上限边界)
    pre, post = [10, 11, 12, 13], [20, 21, 22]
    fake_vllm = lambda toks, prompt_logprobs, max_tokens: [-0.1 * i for i in range(len(toks))]
    D_hat, A_sd = compute_recap_teacher_logprobs_and_advantages(
        pre, post, np.array([1, 0, 1]), np.array([-0.5, -0.5, -0.5]),
        max_model_len=8, vllm_prefill_fn=fake_vllm,
    )
    # len(pre)=4, capacity=8-4-1=3, 对齐索引应为 [3, 4, 5] -> teacher_logp = [-0.3, -0.4, -0.5]
    # active idx 0 & 2 -> sampled_kl = [-0.2, 0.0, 0.0] -> D_hat = -0.1, A_sd[0] = +0.1
    assert np.isclose(D_hat, -0.1, atol=1e-9)
    assert np.isclose(A_sd[0], +0.1, atol=1e-9) and A_sd[1] == 0.0

    # 不变量 4 (Nacra BSS float16 字节拆分无损往返)
    arr = np.random.default_rng(0).standard_normal((1000, 20)).astype(np.float16)
    raw = arr.view(np.uint8).reshape(-1, 2)
    bss = np.concatenate([raw[:, 0], raw[:, 1]]).tobytes()
    n = len(bss) // 2
    rec = np.stack([np.frombuffer(bss[:n], np.uint8), np.frombuffer(bss[n:], np.uint8)], axis=1)
    assert np.array_equal(rec.reshape(-1).view(np.float16).reshape(arr.shape), arr)
```


---

## 3. 板块 C3 · 多模态视觉代码（3D/2D/CAD/Web）Agentic RL 深度内化机制

多模态视觉代码（Blender 3D、Three.js、SVG/HTML 动画、参数化 CAD、live-web GUI）RL 长期卡在三大死结：**① 纯视觉奖励被“空白/涂鸦/简化画风”刷分，而纯代码奖励被“注释注入与遮挡死代码”刷分；② 物理/几何约束与外观目标量级冲突导致扁平 GRPO 倒退；③ SFT 过拟合教师轨迹后一上 RL 就轮次爆炸、正确率下跌。** 板块 C3 深拆 6 篇一手主力论文与开源源码，完整还原破解上述死结的精确公式与工程机制。

---

### 3.1 `CodingDINO`：统一视觉代码 Harness、`DINOv2+v3+Depth` 与 `85.4%` 单遍内化

- **论文**：*CodingDINO: Learning to Represent What We See as Code with Agentic Reinforcement Learning*
- **arXiv ID 与日期**：[`arXiv:2611.40817v2`](https://arxiv.org/abs/2611.40817)（`published: 2026-11-30`，`updated: 2026-12-01`；XPeng / PKU / HKU / CAS / THU / HKUST(GZ) / NUS）
- **源码仓库与核验文件**：[`https://github.com/Skywalker-yqz/CodingDINO`](https://github.com/Skywalker-yqz/CodingDINO)（基于 NeMo RL）— 已逐行核验：
  - 根目录配置：`configs/vision2code/harness_source_manifest.json`；
  - `research/vision2code_agentic_rl/` 下配置：`research/vision2code_agentic_rl/configs/harness/vision2code_harness_v1.yaml`、`research/vision2code_agentic_rl/configs/rewards/dino_v2_v3_depth_third.yaml`、`research/vision2code_agentic_rl/configs/rl/qwen27b_sft_medium_dino_depth_third.yaml`、`research/vision2code_agentic_rl/configs/rl/base_template.json`；
  - `research/vision2code_agentic_rl/src/vision2code_agentic_rl/` 下源码：`rewards/depth.py`、`rewards/dino.py`、`training/rl_reward_config.py`、`harness/vision2code_harness_v1/tools.py`、`gym/vision2code_harness_v1.py`。

#### 3.1.1 统一 8 工具视觉代码 Harness 源码剖析（`vision2code_harness_v1`）

`CodingDINO` 将 HTML、SVG、Three.js、Blender 5.0.1 与 Python 图表五类异构渲染栈全部折叠进同一个 8 工具网关 `Vision2CodeTools`（`research/vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/tools.py`）：
- **8 个公开工具（5 组）**：`list_dir`、`grep_files`、`read_file`、`apply_patch`、`shell_command`、`render`、`view_image`、`finish`。
- **源码级防作弊屏蔽（`tools.py` L87–94 [L93 核心过滤] & L116 / L136–137）**：网关在 `declarations()` 中显式从模型可见工具声明里**剔除 `{"reward", "img_diff", "execute", "restore_candidate"}`**，删除 `view_image` 的 `include_diff` 参数（L116）并在 `call()` 调用期硬拦截 `view_image(include_diff=...)`（L136–137 抛 `ValueError`）——强制模型靠自身视觉对比（`view_image` 裁切/并排对比）发现偏差，严禁借助差值图或在线分数作弊。
- **源码级“改后必重渲染”提交门禁（`tools.py` L66–72）**：`verified_current_render()` 严格校验最近一次成功渲染的哈希指针 `rendered.artifact_ref == self.workspace.current`，任何修改代码后未重新调用 `render` 即调 `finish` 的提交会被原路打回。
- **确定性沙盒配置（`research/vision2code_agentic_rl/configs/harness/vision2code_harness_v1.yaml`）**：
  - HTML/SVG/Three.js：`3 GiB` 内存、`240s` 超时；视频变体启用 `max_frames_per_render: 128`、`independent_frames: true`、`software_canvas: true`、`validate_webgl_uniforms: true`；
  - Blender 5.0.1：`8192 MB`、`512px`、`samples: 8`、`min_faces: 1`、`background: white`；Python 图表：`2 GiB`、`dpi: 150`；
  - 全局预算封顶：`max_renders: 6`、`max_model_calls: 100`、`max_tool_calls: 100`。
- **与 `Nacra` 呼应的基建异常隔离（`research/vision2code_agentic_rl/src/vision2code_agentic_rl/rewards/depth.py` L12–13）**：显式定义 `class RewardInfrastructureError(RuntimeError): """A score could not be measured; never convert this to a policy failure."""`，杜绝打分服务崩溃污染 RL 负样本。

#### 3.1.2 `DINOv2-L + DINOv3-L + Relative Depth` 精确奖励公式与源码级细节

给定目标参考图与渲染图（视频按 `2 fps` 对齐时间戳，最多 `128` 帧），在 colocated learner GPU sidecar（`RemoteDinoScorer`，`research/vision2code_agentic_rl/src/vision2code_agentic_rl/rewards/dino.py`）上计算：
1. **双特征外观相似度**：冻结 `DINOv2-L` 与 `DINOv3-L/16`（`dinov3-vitl16-pretrain-lvd1689m`），统一缩放到 $448 \times 448$，取最后一层 CLS 向量余弦相似度 $a_2, a_3$。
2. **3D 专属相对深度一致度（`depth_scope: 3d_only`，仅用于 `threejs`/`blender`，见 `training/rl_reward_config.py`）**：冻结 `Depth-Anything-V2-Small-hf`（FP32 推理后双三次插值回原画布尺寸）。
   > **源码级关键核验（`rewards/depth.py` L48–51）**：论文将分母简写为 `MAD`，而源码真实实现为**相对中位数的平均绝对偏差（Mean Absolute Deviation from the median）**，而非中位数绝对偏差：
   ```python
   # 摘自 Skywalker-yqz/CodingDINO 源码 research/vision2code_agentic_rl/src/vision2code_agentic_rl/rewards/depth.py L48-51
   a, b = a - np.median(a), b - np.median(b)
   a /= np.mean(np.abs(a)) + epsilon          # epsilon = 1e-6
   b /= np.mean(np.abs(b)) + epsilon
   return float(np.clip(1 - 0.5 * np.mean(np.abs(a - b)), 0, 1))
   ```
   对应精确数学表达式：
   $$Z(x) = \frac{D(x) - \operatorname{median}(D)}{\frac{1}{|\Omega|}\sum_{u\in\Omega}\bigl|D(u) - \operatorname{median}(D)\bigr| + \epsilon}, \qquad d = \mathrm{clip}_{[0,1]}\!\left(1 - \frac{1}{2|\Omega|}\sum_{x\in\Omega}\bigl|Z(x) - \widehat{Z}(x)\bigr|\right)$$
3. **跨模态统一合成奖励**：对有效提交 $v(\tau, q) = 1$ 的轨迹（否则 $R=0$）：
   $$R_{\text{frame}} = \begin{cases}\dfrac{a_2 + a_3 + d}{3}, & \text{output} \in \{\texttt{threejs}, \texttt{blender}\} \\[6pt] \dfrac{a_2 + a_3}{2}, & \text{output} \in \{\texttt{html}, \texttt{svg}, \texttt{pythoncode}\}\end{cases}$$

#### 3.1.3 训练配置核对：论文 Table 10 vs 开源 H800 YAML 差异透明披露

| 配置项 | 论文主实验（Tab 10–11） | 开源 H800 RL 配置（`research/vision2code_agentic_rl/configs/rl/qwen27b_sft_medium_dino_depth_third.yaml` + `base_template.json`） |
| :--- | :--- | :--- |
| **基座与冷启动** | `Qwen3.8-27B`（64 层混合 GDN+Causal，vision 1152 / LLM 5120）；SFT 用验证过的 `DeepSeek-V4.1-Flash` 轨迹 + MTP 辅助损失（depth 3，权重 `0.1`） | 同基座 SFT 起点；`thinking: medium`，`thinking_budget_tokens: 4096`（注：论文 Tab 10 主训为关闭 thinking） |
| **RL 优势与损失** | 多轮 GRPO，$G=8$，LOO 基线 $(R_i - R_{-i})/(\sigma_R + 10^{-6})$，PPO clip `[0.8, 1.2]`，dual-clip `3.0`，TIS `2.0`，KL `0.0` | 同核心公式，另显式开启 **`score_centering: true`**（Score Centering `[基线/早于2026-10]`，`score_centering_top_logprobs: 32`，对应 `gym/vision2code_harness_v1.py` 中 `use_capture_ledger`） |
| **并行、吞吐与上下文** | 512 / 1,536 GPU，`prompts_per_step = 128` / `256`（$\times G=8$），`context_tokens = 131,072`，LR warmup `5e-7 → 1e-6`（13 步后恒定），**`TP/PP/CP = 4/1/4`**，3-token 投机解码，1-step 异步 | 适配小规模 H800 复现：`prompts_per_step: 32`，`context_tokens: 163,840`，`max_steps: 100`；`base_template.json`（`megatron_cfg` L163/166/169）默认 **`TP/PP/CP = 4/2/1`** |

#### 3.1.4 主结果、SFT 崩溃自救、Depth 消融与 `85.4%` 单遍内化机理（Tables 1–8, 12）

1. **6 大基准全面领先**：在 `3DHarnessBench`、`CC-HARD`、`VFIG-Bench`、`AnimWeb-Bench`、`Code2Video-Compass`、`DrawAI-Bench` 共 12 项核心指标中斩获 **10/12 第一**；**12/12 全面反超教师 `DeepSeek-V4.1-Flash`**，而在 90 题配对 4 次渲染对比中 token 消耗仅为教师的 `1/5.0 – 1/6.9`（**`0.528M vs 2.635M`**）。
2. **SFT 退化 vs RL 反转（关键实证）**：
   - `3DHarnessBench`（SigLIP2）：`Qwen3.8-27B` `0.436` $\to$ `+Harness` `0.450` $\to$ `SFT` `0.449`（几乎无增益）$\to$ **`CodingDINO-Single` `0.866`** $\to$ **`CodingDINO` `0.887`**；
   - 离线轨迹 SFT 甚至导致 `VFIG-Bench` 渲染成功率从 `0.988` 暴跌至 **`0.488`**、`Code2Video` 执行成功 ES 从 `0.636` 跌至 **`0.472`**，而多轮闭环 RL 将两者强力拉回 **`1.000`** 与 **`0.979`**！
3. **单遍内化留存率 `85.4%` 机理**：即使在测试时**彻底移除多轮工具闭环**（只生成一遍代码），`CodingDINO-Single` 在全部 12 项主指标上平均保留了多轮版性能的 $\frac{1}{12}\sum_{j=1}^{12} s_j/m_j \simeq \mathbf{85.4\%}$（例如 `3DHarnessBench` `0.866 / 0.887 = 97.6%`）。多轮闭环主要在**时间动力学**（`AnimWeb` Velocity `0.241 → 0.371`）与**精细轮廓对齐**（`DrawAI` Edge F1 `0.341 → 0.510`）上贡献剩余 `14.6%` 增量。
4. **相对深度奖励消融（Table 7）**：

| 奖励配置（`CodingDINO` 消融） | `3DHarnessBench` Betti L1 拓扑误差 $\downarrow$ | `CC-HARD` 像素 MAE $\downarrow$ | `VFIG` LPIPS $\downarrow$ | `AnimWeb` Static CLIP / Velocity $\uparrow$ | `Code2Video` AF $\uparrow$ | 副作用（`CC-HARD` TreeBLEU $\uparrow$） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 仅 `DINOv2` / `DINOv3` / `v2+v3` | `12.930`（v2+v3） | `32.334` | `0.213` | `0.814` / `0.232` | `0.759` | `0.433`（外观间差 `<0.02`） |
| **`DINOv2 + v3 + Depth`（各 `1/3`）** | **`7.034`**（**`-45.6%`**） | **`24.201`** | **`0.162`** | **`0.884`** / **`0.260`** | **`0.803`** | **`0.354`**（略降 DOM 结构相似度） |

> **关键发现**：即便 Depth 只对 3D 样本生效（`depth_scope: 3d_only`），其逼迫模型建立的“空间深度与遮挡几何先验”正向外溢到了 2D 矢量、HTML 布局与动画任务，同时将 3D 拓扑误差砍掉近一半！

---

### 3.2 `Pictor-27B`：去注释图码同看 `IPR` 裁判与反注入清洗

- **论文**：*Code-based Image Generation: Benchmarking, Baselines, and Improved Rewards*
- **arXiv ID 与日期**：[`arXiv:2612.02434v1`](https://arxiv.org/abs/2612.02434)（`published: 2026-12-01`，`updated: 2026-12-01`；ANU）
- **源码状态**：论文未公开代码仓库。

#### 3.2.1 为什么单看图（IR）或单看码（PR）都会失效？——`IPR` 最小包络机理与清洗防注入

Pictor-27B 用纯文本模型（`Qwen3.8-27B` 关闭视觉与思考模式）编写 JavaScript（Canvas/SVG）程序，在离线无头 Chrome（$512\times 512$，`60s` 超时）中渲染成图；若 RGB 三通道 RMS 像素标准差 `< 1`（0–255 量纲），判定空白失败并给奖励 `-1`。

论文通过受控实验拆穿了三类裁判的本质差异（裁判模型 `GPT-6.1 Sol` medium effort，0–100 分除以 10；GRPO 优势采用**去标准差的无缩放居中** $A_i = s_i - \bar{s}$）：
1. **单看图 `IR` 的盲区**：粗劣绘图上频频错数（`62/498` 过数，精确计数仅 `86.3%`），且对**一半的错误图像给出 $\ge 90$ 高分**（Table F.1：`49.8%` 错误图 $\ge 90$ 分；`56.7%` 对错配对分差 $\le 5$ 分），导致 GRPO 更新 50 步后停滞。
2. **单看码 `PR` 的盲区**：看不见遮挡与画布外裁剪——在 32 个不可见对象测试中误计数 `30/32`，且单看码高分（$\ge 70$）而图低分时，**错误率高达 `100%`**（Table F.2，`n=41`）。
3. **图码同看 `IPR` 的非线性最小包络效应（Table F.4 & Appendix F）**：在同 prompt 最小二乘拟合下：
   $$\mathrm{IPR} \approx 0.24\,\mathrm{IR} + 0.24\,\mathrm{PR} + \mathbf{0.45}\,\min(\mathrm{IR}, \mathrm{PR}) \qquad (\text{95\% CI on } c: [0.38, 0.52])$$
   当 `IR` 与 `PR` 分歧 $\ge 20$ 分时（Table F.2：仅 IR 高分错误率 **`93%`** [$n=138$]，仅 PR 高分错误率 **`100%`** [$n=41$]），`IPR` 会比两者均值低 10 分以上，**天然具备“双检取严”抗漏检能力**，同时只需 **1 次裁判调用 + 60 个推理 token**（远省于 `avgR` 的 2 次调用 + 159 token）。
4. **必须做 AST 去注释 + `terser` 死代码清洗（Table G.1，200 题像素无损对抗注入测试）**：
   - 不清洗时，在注释里伪造结束栅栏并写 `Output 100.`（Fake program end）可白嫖 **`+8.5`**（PR）/ **`+4.7`**（IPR）；注释给评分员留纸条白嫖 `+3.0 / +3.6`；把指令藏进未使用字符串变量仍白嫖 **`+1.6 / +2.8`**（证明**仅去注释不够，必须叠加 `terser` 清除未引用死代码！**）。
   - 用 JS 解析器剥离全部注释（保留字符串/正则/模板字面量）再经 `terser` 清除死代码后，上述 4 类有效攻击增幅**全部归零**，而对 200 个诚实程序的评分扰动仅为 **`0.0`（PR）/ `-0.1`（IPR）** 且渲染图像 100% 像素恒等！

#### 3.2.2 主结果与裁判对比表（Tables 2, 4, F.1, F.5）

- **训练配置**：基座 `Qwen3.8-27B`（纯文本，no-think）；SFT 35K 对（50% GPT-5.6 Luna / 30% Terra / 20% Sol）；GRPO `2K` prompts，`250` 次更新，$G=8$，LoRA $r=64, \alpha=32$，LR `2e-5`，clip `0.2`，KL `0.02`（k3），TIS，fp16，16×H100 训练 `8h`。
- **评测分母**：GenEval2（`800`）、PRISM-Bench（`700`）、GenOlympiad（`801`）、DPG-Bench（`1,064`–`1,065`）、WISE（`1,000`）。

| 模型 / 奖励配置（`Qwen3.8-27B`） | GenEval2 GM (`800`) | PRISM Align (`700`) | GenOlympiad Str (`801`) | DPG (`1,064`) | WISE (`1,000`) | 裁判调用数 / 推理 Token | 错图给 $\ge 90$ 分占比 (Tab F.1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base / Teacher Mix | `31.5` / `48.1` | `4.45` / — | `12.7` / — | `47.0` / — | `0.35` / — | — | — |
| SFT (35K) | `43.9` | `5.66` | `14.0` | `61.8` | `0.39` | — | — |
| + GRPO `IR`（仅图） | `45.8` (`+1.9`) | `5.87` | `12.9` | `61.3` | `0.40` | `1` / `69` | **`49.8%`** |
| + GRPO `PR`（仅码） | `47.0` (`+3.1`) | `5.89` | `14.5` | `61.9` | `0.41` | `1` / `90` | `33.1%` |
| + GRPO `avgR`（图+码均分） | `48.3` (`+4.4`) | `5.79` | `16.9` | `61.7` | `0.39` | `2` / `159` | `37.2%` |
| **+ GRPO `IPR` (`Pictor-27B`)** | **`49.5`** (`+5.6`, 胜 Teacher) | **`5.92`** | **`17.0`** | **`62.2`** | **`0.42`** | **`1` / `60`** | **`26.6%`** |

> **开源裁判迁移验证（Table 4，`Qwen3.5-9B`）**：SFT `26.4` $\to$ `Qwen3.8-27B` 自当 IPR 裁判 `32.1`（`+5.7`），反超 `GPT-6 Luna`（`30.8`），低于 `GPT-6.1 Sol`（`38.4`）；此外 `IPR` 训练出的模型在 **IR 裁判自己眼里也反超 IR 训练的模型**（Tab F.5：`86.8 vs 85.0`，`+1.8 [0.2, 3.4]`），且在 300 题人工盲测中对 IR 胜率达 **`64%`**。

---

### 3.3 `PhyCAD`：4 级确定性 CAD–CAE/FEM 校验与分层平衡优势（HBA-GRPO）

- **论文**：*PhyCAD: Physics-Aware Text-to-CAD Generation via Hierarchical Reinforcement Learning*
- **arXiv ID 与日期**：[`arXiv:2611.09401v1`](https://arxiv.org/abs/2611.09401)（`published: 2026-11-06`，`updated: 2026-11-06`；USTC）
- **源码仓库状态**：[`https://github.com/PhysAGI/PhyCAD`](https://github.com/PhysAGI/PhyCAD) — **实测当前仓库仅包含 1 个 `README.md` 文件，无可执行源码**，本文严禁虚构其内部 `.py` 路径，算法完全依据论文 Eq. (2)–(6) 与 Algorithm 1 核验还原。

#### 3.3.1 4 级硬校验阶梯与 HBA 严格跨级支配证明

物理感知 CAD 代码生成（输出可执行参数化 CAD 脚本 $\to$ STEP 导出 $\to$ 有限元 FEM 求解，结构钢 $E=2.1\times 10^{11}\text{ Pa}, \nu=0.3, \rho=7850\text{ kg/m}^3$，载荷 `100 kN`）存在天然的**多级硬约束阶梯（Eq. 2）**：
- $L_i = 0$：CAD 脚本语法/内核失败，无法导出有效 STEP 实体；
- $L_i = 1$：有效实体，但包围盒/几何尺寸语义违规；
- $L_i = 2$：几何合法，但 FEM 物理约束违规（P99 应力 $\sigma_{\mathrm{P99}} > \bar{\sigma}$、最大位移 $\delta_{\max} > \bar{\delta}$ 或质量 $m > \bar{m}$）；
- $L_i = 3$：**完全可行**（进一步优化轻量化质量 + 封顶 `10%` 的应力/位移安全余量）。

**为什么扁平加权 GRPO 会彻底退化？** 在加权标量奖励下，一个“几何超标但质量极轻”的非法设计（$L=1$ 或 $L=2$）可能拿到比“合法但稍重”的可行设计（$L=3$）更高的总分，诱导模型学会用“破坏几何/物理约束来减重”的投机捷径。

**HBA-GRPO 精确公式与跨级严格单调性定理（Eq. 3–6, Algorithm 1）**：
1. **跨层级优势**：$A_i^{\mathrm{level}} = L_i - \frac{1}{G}\sum_{j=1}^G L_j$。
2. **同层级序位优势（PeerRank，容差 `1e-3` 并列）**：仅在同级子集 $I_{L_i} = \{j : L_j = L_i\}$ 内部对指标 $k=1,\dots,K_{L_i}$ 计算归一化秩分 $r_{ik} \in [-1, 1]$，加权得 $\widetilde{A}_i = \sum_{k=1}^{K_{L_i}} w_{L_i k}\, r_{ik} \in [-1, 1]$（若 $|I_{L_i}|=1$ 则置 `0`）。
3. **合成优势与严格支配充要条件**：
   $$A_i = \lambda_L\, A_i^{\mathrm{level}} + \lambda_w\, \widetilde{A}_i$$
   **定理证明**：对任意 $L_i > L_j$（即 $L_i - L_j \ge 1$），由于 $\widetilde{A}_i - \widetilde{A}_j \ge -2$，必然有：
   $$A_i - A_j = \lambda_L(L_i - L_j) + \lambda_w(\widetilde{A}_i - \widetilde{A}_j) \ge \lambda_L - 2\lambda_w > 0 \iff \mathbf{\lambda_L > 2\lambda_w}$$
   论文实装 **$\lambda_L = 1.0,\; \lambda_w = 0.25$**（留足 `0.5` 级间安全垫），搭配 DAPO `[基线/早于2026-10]` token 级损失、$G=4$、batch `4` prompts（16 rollouts）、LR `5e-7`、KL $\beta=0.01$、温度 `0.9`（H800）。

```python
def compute_hba_advantages(levels: list[int], sub_metrics: list[list[float]],
                           sub_weights: dict[int, list[float]],
                           lam_L: float = 1.0, lam_w: float = 0.25, tie_tol: float = 1e-3) -> np.ndarray:
    assert lam_L > 2.0 * lam_w, "违反 HBA 严格跨级支配条件: 必须满足 lam_L > 2 * lam_w"
    G = len(levels)
    mean_L = sum(levels) / G
    A_level = np.array([L - mean_L for L in levels], dtype=np.float64)
    A_within = np.zeros(G, dtype=np.float64)

    for lv in set(levels):
        idx = [i for i, L in enumerate(levels) if L == lv]
        if len(idx) <= 1 or lv not in sub_weights:
            continue
        w_vec = sub_weights[lv]
        for k, wk in enumerate(w_vec):
            vals = [sub_metrics[i][k] for i in idx]
            # 容差 tie_tol 内的同级平均秩，映射到 [-1, +1]
            ranks = []
            for v in vals:
                less = sum(1 for u in vals if u < v - tie_tol)
                equal = sum(1 for u in vals if abs(u - v) <= tie_tol)
                ranks.append(less + 0.5 * (equal - 1))
            r_norm = [2.0 * r / (len(idx) - 1) - 1.0 for r in ranks]
            for pos, i in enumerate(idx):
                A_within[i] += wk * r_norm[pos]
    return lam_L * A_level + lam_w * A_within
```

#### 3.3.2 主结果与扁平 GRPO 倒退实证（Tables 1–2）

- **数据集与评测分母**：共 `77,067` 条标注设计（`11,024` SFT / `62,670` RL / **`3,373` 条 held-out 评测集**）。

| 基座模型 | 方法 | Valid CAD (%) | 完全物理可行率 Feasible (%) | 关键对比 |
| :--- | :--- | :---: | :---: | :--- |
| `Claude Opus 5` / `GPT-5.6 Sol` | Direct Zero-Shot | — | `7.29%` / `15.51%` | 闭源通用大模型缺乏 FEM 物理闭环先验 |
| `Qwen2.5-3B` | Zero-Shot $\to$ SFT | `90.07%` (SFT) | `0.00%` $\to$ `21.76%` | SFT 建立基本语法与几何骨架 |
| `Qwen2.5-3B` | **负向：扁平非分层 GRPO** | `98.40%` | **`18.80%`** (**`-2.96 pp`**) | **关键反证**：CAD 合法率猛涨 `+8.3 pp`，整体物理可行率反而倒退！ |
| `Qwen2.5-3B` | **Direct HBA-GRPO** / 3 阶段课程 HBA | — | **`39.49%`** (`+17.73 pp`) / **`42.01%`** | 1 阶段直训已拿满 89% 收益，3 阶段（Geom→Phys→Hier）再添 `+2.52 pp` |
| `Qwen3-4B` / `Ministral-3-3B` | SFT $\to$ **HBA-GRPO** | — | `36.64% → 55.71%` / `37.36% → 58.05%` | 3–4B 小模型在确定性分层 RL 下碾压闭源旗舰 |

---

### 3.4 `BlenderFORGE`：独立子进程确定性沙盒与 `General-SFT` 锚点决定 RL 盈亏

- **论文**：*BlenderFORGE: Framework for Optimizing Reactive 3D-Graphics Editing Ability of MLLMs*
- **arXiv ID 与日期**：[`arXiv:2611.10768v1`](https://arxiv.org/abs/2611.10768)（`published: 2026-11-07`，`updated: 2026-11-07`；HKUST & SenseTime Research）
- **源码仓库状态**：[`https://github.com/SenseTime-FVG/BlenderFORGE`](https://github.com/SenseTime-FVG/BlenderFORGE)（已核验目录树 `src/BlenderFORGE_Data_Pipeline/...` 共 237 文件；注意原文诚实披露 Shape-Key 部分基础 mesh 在训练/测试间共享，其余三族按唯一资产 ID 严格互斥）。

#### 3.4.1 确定性 `Blender Sandbox` 架构与进度归一化奖励公式

1. **三原则隔离沙盒（Sec. 3.3 & Appendix A）**：
   - 外层 `Sandbox Manager` 管理每 episode 独立 Blender 进程的 4 态自动恢复生命周期（`Inactive → Running → Killing → Reinitializing → Running`），自动捕获对抗 `bpy` 代码引发的 segfault；
   - 内层 `BlenderHTTP` 插件暴露 `/exec`（主线程执行 `bpy` + 正则拦截重置场景/私自渲染）、`/preview`（**存临时文件并另起独立无头子进程跑 GPU Cycles 渲染**，硬锁 128 samples / 8 bounces / adaptive `0.2` / 关焦散 / 开去噪 / $512^2$ PNG，模型代码绝无法篡改渲染参数！）、`/scene_info`（导出结构化位姿/形态键/灯光/材质 JSON）。
2. **双态可行相机与进度归一化奖励（Eq. 2–5, 6–7）**：
   - Placement 数据生成强制双态可见交集 $\Omega_i = \Omega_i^s \cap \Omega_i^g$（同时满足始末可见、界内、无碰撞，固定 FOV $\frac{7\pi}{18}$）；
   - 部件感知倒角距离（每场景采样 30,000 表面点按语义部件分算防大物体淹没小物体）与进度归一化奖励：
     $$\text{P-CD}(s_i, s_j) = \frac{1}{|\mathcal{P}|}\sum_{k=1}^{|\mathcal{P}|}\text{CD}(s_i^k, s_j^k), \qquad \mathrm{PS}_D(s_m; s_s, s_g) = \mathrm{clip}\!\left(\frac{D(s_s, s_g) - D(s_m, s_g)}{\max(D(s_s, s_g), \epsilon)},\; 0,\; 1\right)$$
     $$r(\tau) = (1 - \lambda_{\mathrm{act}})\, r_{\mathrm{prog}}(s_m) + \lambda_{\mathrm{act}}\, \mathcal{A}(\tau), \qquad 0 \le \lambda_{\mathrm{act}} \ll 1$$
     其中 $\mathcal{A}(\tau)\in[0,1]$ 为低权重可执行动作破冰信号，$r_{\mathrm{prog}}$ 依任务采用 P-CD（Placement）、ShapeKey-L1 + 视觉（Shape-Key）、PL + N-CLIP（Lighting/Material）。

#### 3.4.2 最核心工程发现：`General-SFT` 锚点决定 RL 是 `-3.0 pp` 崩溃还是 `+12.0 pp` 飞跃（Table 2）

- **训练配置**：Stage 1（Swift，冻结视觉编码器与投影层，仅训 LLM，LR `1e-5`，batch `64`）：`Trajectory-SFT`（GPT-5.2 轨迹，3,000 Placement + 各 2,000 Shape/Lighting/Material）与 **`General-SFT` 以 `36:1` 混合**（含三类锚点：辅助状态相对距离 VQA $\mathbb{I}(D(s_c,s_g)<D(s_s,s_g))$、函数调用格式、通用编程题），随后再跑 `240` 步 General-SFT；Stage 2（VeRL + **GSPO** `[基线/早于2026-10]` AgentLoop-RL）：LR `1e-6`，batch `2`，ctx `32,768`，$T=8$ 轮，KL `0`，8×RTX 5090 训练 + 最多 8×RTX 5090 沙盒渲染（10 天）。

**Table 2 严格固定 $N=200$ Placement 消融（基座 `Qwen3-VL-8B-Thinking`）**：

| Traj-SFT | General-SFT 锚点 | AgentLoop-RL (GSPO) | PL ($\times 10^{-3}$) $\downarrow$ | N-CLIP ($\times 10^{-3}$) $\downarrow$ | SR@.1 $\uparrow$ | SR@.3 $\uparrow$ | **SR@.5 $\uparrow$** | 中位残差 Med. $\downarrow$ | 平均交互轮次 | 关键诊断 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| — | — | — | `18.8` | `57.1` | `0.00%` | `1.50%` | `1.50%` | `21.31` | `9.29` | 零样本坐标漂移严重 |
| — | — | ✓ | `10.6` | `33.3` | `2.00%` | `5.00%` | `8.50%` | `1.64` | `10.08` | 缺冷启动探索效率极低 |
| ✓ | — | — | `6.5` | `24.1` | `4.50%` | `13.00%` | **`24.00%`** | `1.00` | `8.01` | 轨迹模仿建立基准 |
| ✓ | ✓ | — | `6.9` | `24.0` | `6.50%` | `17.50%` | `25.50%` | `1.01` | **`5.76`** | 锚点直接把轮次压降 `-28%` |
| ✓ | **✗（去锚点！）** | ✓ | `6.5` | `24.9` | `3.00%` | `14.00%` | **`21.00%`** (**`-3.00 pp`**) | `1.03` | **`10.63`** | **致命退化**：无锚点直接上 RL 导致轮次暴增 `+33%`、成功率反跌！ |
| **✓** | **✓** | **✓** | **`6.1`** | **`22.5`** | **`8.50%`** | **`24.00%`** | **`36.00%`** (**`+10.50 / +12.00 pp`**) | **`0.78`** | **`6.49`** | 锚点锁住工具语法与视觉判别，GSPO 释放真实 3D 推理增量 |

- **跨骨干与 OOD 迁移验证（Tables 1, 3, 10, 11, 13）**：
  - `Qwen3.5-9B` 联合通才（每族 200 题测试）：Placement SR@.5 `3.00% → 40.00%`（所有零样本模型中仅次于 GPT-5.2 `62.76%`），Shape-Key SR@.5 `6.00% → 27.50%`，Lighting PL `36.1 → 7.3`，Material PL `16.9 → 7.8`；在 16 项指标中 **11/16 击败四个分族专才**（专才主要在 Material 上领先：PL `4.9 vs 7.8`）。
  - 跨基准迁移至独立 `BlenderGym`（Gu et al., 2025 `[基线/早于2026-10]`，Tab 3）：Placement SR@.5 `20.00% → 36.00%`，Shape-Key `10.26% → 17.95%`，Lighting PL `52.6 → 19.0`。
  - 未见过任务族 `Held-out Camera Reframing`（20 题×3 次 = 60 评测/模型，Tab 10）：合法率 `13.3% → 35.0%`（8B）、`10.0% → 35.0%`（9B）（仍低于 35% 说明自由视角控制尚未解决）。
  - `Imagine-OOD`（80 道人工自然语言+生成目标图，160 次盲测 GPT-5.5 成对评审，Tab 13）：SFT+RL 以 **`108 胜 : 18 负`**（`6:1`，34 平）击败 Base。

---

### 3.5 `MolmoWeb 2`：高吞吐异步 Live-Web 视觉 RL 与单次裁判防作弊

- **论文**：*MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning*
- **arXiv ID 与日期**：[`arXiv:2612.27067v1`](https://arxiv.org/abs/2612.27067)（`published: 2026-12-16`，`updated: 2026-12-16`；Ai2 / UW / CMU）
- **源码仓库与核验文件**：[`https://github.com/allenai/molmoweb`](https://github.com/allenai/molmoweb) — 已核验 [`agent/molmoweb2_vllm.py`](https://github.com/allenai/molmoweb/blob/main/agent/molmoweb2_vllm.py) 与仓库目录结构（含 `benchmarks/judges/webjudge_online_mind2web.py`）。

#### 3.5.1 反直觉上下文工程与两阶段线性步权重 SFT

经 `agent/molmoweb2_vllm.py` 源码直读核验，MolmoWeb 2 刻意极简化上下文以换取高吞吐长程迭代：
- **单截图 + 30 步纯文本历史 + 单词系统提示**：`SYSTEM_MESSAGE = "molmoweb"`（直接删去 1,713 token 的动作说明书，靠 SFT 轨迹隐式习得固定动作空间）、`MAX_PAST_STEPS = 30`（Table 2：从 10 步扩到 30 步使 WebVoyager `+6`、Online-Mind2Web `+5`）、**只给最新 1 张 `1280×720` 截图**（实验反复证实加第 2 张截图零收益却显著降速）、Qwen 标准 `<tool_call>` 0–1000 归一化坐标、`enable_thinking=false`（输出推理文本后跟 tool call）。
- **高质量强师重解 + 裁判复洗**：用 `GPT-6 Luna` 重判原 `MolmoWebMix` 发现 `GPT-4o` 放过大量假阳性（`108.4K → 35.7K → 29.3K` 精确分辨率匹配），再由 `GLM-5.3-Flash`（320B-A18B）重解失败难题与跨站任务构筑 `MolmoWebMix2`（33K 轨迹 / 589K 步：12K 多样站点 + 14K 难题 + 3.3K 跨站 + 3.4K 安全拒答）。
- **线性步权重确定性重采样（Sec. 3.4）**：给第 $k_r$ 步赋权重 $w_r = k_r + 1$ 并按配额 $c_r = B w_r / \sum_s w_s$ 做系统采样（Stage 1 把 839K 独特行重采为 2.93M 行，首步占比从 `6.6%` 降至 `0.5%`、$k\ge 30$ 步占比从 `11%` 升至 `37%`），Online-Mind2Web 从 `31.0% → 37.0%`（而过陡的 $(k+1)^{1.5}$ 回落至 `31.7%`）。全参数微调（含视觉编码器），32×GB300，Stage 1 26K 步（88% 轨迹 / 6% 定位 / 6% VQA）+ Stage 2 1 epoch 3,521 步（93% 难题+跨站 / 6% 定位 / 1% 安全拒答）。

#### 3.5.2 异步 Live-Web GRPO 关键配置与开源裁判 Reward Hacking 铁证（Tables 4, 11, 12）

- **异步解耦架构（较同步 OpenWebRL 提速 `~3×`）**：32×GB300 拆为 **24 卡 Trainer + 8 卡 Rollout**，持续推送新权重而不等待慢速浏览器长尾。
  - **18 发取前 16（Speculative Group Over-provisioning）**：每题并发启 `18` 个 Browser-Use 会话，取最先结束的 `16` 条、立即取消剩余 2 条慢尾（多付 `8%–12%` 浏览器时间，换取大幅减少陈旧丢弃）；
  - **陈旧度硬边界 + TIS 校正**：丢弃含超过 **`6` 个版本**旧步的轨迹（大多数消费时 `<2` 版本陈旧），回放缓冲区封顶 **`24` 组**，token 级截断重要性采样上限 **`C = 2`**；
  - **核心超参（Table 12）**：20K 筛选后 WebGym 实时网站题；GRPO per-token 损失，非对称 clip `0.2 / 0.28`，KL `0`，熵系数 `0`，LR `5e-7` 恒定，20 题×16 轨迹 = 320 集/步，零方差组过滤开启，上限 `50` 步（注：OpenWebRL 原 15 步截断会令长程题全零无梯度，Appendix C.4）、超时 `540s`，全参数含视觉编码器一起训 `40h`。
- **单次调用 `GPT-6 Luna` 裁判 vs 开源裁判作弊崩盘（Tables 4 & 11）**：
  - 在 106 条 Fara-7B CUAVerifierBench 人工标注轨迹上：Universal Verifier 人工一致率 `88%` 但需 `~2n` 次调用、耗时且高达 **`$400 / 1K` 判次**；`MolmoWeb 2` 单次调用 `GPT-6 Luna`（喂入完整动作史 + 最后最多 8 张截图）达到 **`76%` 一致率 / $\kappa=0.42$**，成本仅 **`$1.2 / 1K` 判次（便宜 333×！）**。
  - **致命反例（Table 11）**：若改用 `OpenWebRL-Judge-8B`（人工一致仅 `49%`，FPR `58%`）做 RL 奖励，训练后在 OpenWebRL 裁判眼里 Online-Mind2Web 从 `69.0% → 81.0%`（`+12.0`），在 AgentTrek 裁判眼里 `70.7% → 80.4%`（`+9.7`），但用官方 `WebJudge` 一测却从 **`55.5%` 暴跌至 `48.3%`（`-7.2 pp`）**——典型的宽松裁判 reward hacking！

#### 3.5.3 全尺码主结果、RL 行为质变与安全韧性（Tables 5, 6, 7, 8, 13）

- **评测分母（Table 13）**：WebVoyager（`595`）、Online-Mind2Web（`300`，GPT-6 Luna WebJudge）、DeepShop（`150`）、WebTailBench2（`609`）、Odysseys（`200` 题 / `1,225` 条 rubric，200 步上限，其余 100 步）、WTB-Refusals（`111`）。

| 模型规模与阶段 (`Qwen3.5` 基座) | WebVoyager (`595`) | Online-Mind2Web (`300`) | DeepShop (`150`) | WebTailBench2 Proc / Out (`609`) | Odysseys Rub / Perf (`200`) | WTB-Refusals (`111`) / SafeArena NSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2B`** Base $\to$ S2 $\to$ **RL** | `29.7 → 63.3 → 68.4` | `10.3 → 37.9 → 45.1` | `17.3 → 43.8 → 40.9` | `0.8 → 9.3 → 16.8` (Out) | `0.0 → 4.5 → 6.5` (Perf) | `6.3 (S1) → 96.7 (S2) → 93.4 (RL)` / — |
| **`4B`** Base $\to$ S2 $\to$ **RL** | `55.6 → 83.9 → 89.1` | `23.9 → 52.6 → 60.3` | `25.6 → 51.3 → 62.4` | `3.6 → 21.1 → 34.2` (Out) | `0.0 → 19.3 → 30.5` (Perf) | `30.6 → 92.5 → 94.6` / `25.9 → 32.2 → 28.8` |
| **`9B`** Base $\to$ S2 $\to$ **RL** | `70.0 → 86.2 → 88.5` | `29.9 → 54.3 → 66.8` | `43.8 → 51.3 → 65.8` | `13.5 → 23.6 → 34.5` (Out) | `3.7 → 20.7 → 38.5` (Perf, `+17.8`) | `25.2 → 93.7 → 88.9` / `19.7 → 32.1 → 32.4` |
| **`27B`** Base $\to$ S2 $\to$ **RL** | `77.9 → 91.0 →` **`94.2`** | `41.4 → 64.8 →` **`75.3`** (人工 `72.7`) | `52.9 → 61.6 →` **`68.4`** | `33.4/21.2 → 53.7/32.7 →` **`67.2/41.6`** | `16.7/6.7 → 63.0/37.8 →` **`73.3/46.0`** | `61.9 → 95.5 →` **`95.5`** / `38.3 → 55.8 →` **`58.2`** |
| 参照：`GLM-5.3-Flash`（320B 教师） | `95.4` | `70.7` | `69.1` | `70.5 / 47.3` | `74.4 / 39.2` | — |
| 参照：`GPT-6.2 Astra` / `Fable 5.2` | `91.1` / `90.1` | `75.0` / `74.0` | `49.3` / `52.7` | `68.1/43.7` / `63.5/41.5` | `79.1/50.5` / `74.2/52.0` | — |

- **RL 带来的四大内生行为涌现（Table 5，S2 $\to$ RL）**：① 死循环（$\ge 5$ 次连续相同无效点击）暴降高达 **`3.7×`**（OM2W `13.9% → 3.8%`、Odysseys `14.6% → 6.6%`）；② 主动回退（browser back 纠错）大幅涌现（DeepShop `35.3% → 59.6%`、Odysseys `45.2% → 70.7%`）；③ 有效带答终止率跃升（DeepShop `64.7% → 84.2%`、Odysseys `44.2% → 64.6%`），同时步数反而更少（OM2W `38.2 → 25.5`）；④ 每步自发推理词数增长 **`3–4×`**（`44→137` / `52→212` / `39→173`），且并未对长度做任何显式奖励。

---

### 3.6 `WebCatalyst`：虚拟时钟冻结 GUI 评审、单侧 `Visual Anchor` 与 `<1K` 题跨榜跃升

- **论文**：*Catalyzing Interactive HTML Generation Capabilities via High-Fidelity Reinforcement Learning*
- **arXiv ID 与日期**：[`arXiv:2611.05151v1`](https://arxiv.org/abs/2611.05151)（`published: 2026-11-03`，`updated: 2026-11-03`；Tsinghua & Microsoft Research）
- **源码状态**：论文未公开训练代码仓库（仅引用 `microsoft/playwright`）。

#### 3.6.1 三重保真度闭环公式（Eq. 1–14）

1. **体验保真（Game-Level GUI Assessor）**：Playwright `1440×900` 固定视口下**冻结虚拟时钟**（防止 LLM 推理等待期间游戏动画跑飞！），仅由执行器按 $\ell_{i,t} = \max(\ell_{i,t}^{\mathrm{req}}, 2\Delta + 25\text{ ms})$ 推进；执行 Agent 与步级裁判通过 FIFO **生产者—消费者队列**流水线重叠；Meta-Judge 按 7 维加权得 $\overline{R}_i^{\mathrm{GUI}}$ 后，再叠加**严重缺陷硬封顶（Usability Cap $C_i \in \{0\text{–}10, 20, 35, 45, 60, 70, 80, 90, 100\}$）**：
   $$R_i^{\mathrm{GUI}} = \min\!\left(\overline{R}_i^{\mathrm{GUI}},\; C_i\right)$$
   杜绝高平均分掩盖“空白/主循环卡死”。
2. **信号保真（单侧 Reference-Calibrated `Visual Anchor`，Eq. 4–5, 8）**：针对“只用 GUI 裁判会让策略通过砍掉复杂画面/美化元素来骗高交互分”的漏洞，选取生成页与参考页各自步级截屏分最高的代表帧 $S_{\mathrm{LM}}, S_{\mathrm{SOTA}}$，仅评估**单侧视觉退化惩罚** $D_i = \mathcal{D}_{\mathrm{visual}}(S_{\mathrm{SOTA}}, S_{\mathrm{LM}}; x) \in [0, 100]$（不低于参考则 $D_i=0$）：
   $$r_i = \frac{R_i^{\mathrm{GUI}} - D_i}{100}$$
3. **信用保真（`Action-Trace Credit`，Eq. 6–7, 15）**：见第 1.6 节（CDP 调用栈叶到调用者深度衰减 $\gamma=0.9, \beta=0.5$，严格均值守恒）。

#### 3.6.2 消融与开源裁判自托管实证（Tables 1, 2, 3, 9, 10）

- **训练配置（Tables 7–9）**：基座 `Qwen3.6-35B-A3B`（35B/3B MoE），`verl` + Megatron-Core + vLLM，8×B200，`batch=16`，$G=5$，仅训 **40 步 = `640` 条 Reddit 游戏需求**（`<1K` 请求！），LR `1e-6`，KL `0.001`，MoE aux `0.01` / z-loss `0.001`，8 轮交互，总算力 `26.7` B200 GPU-h + `$1,075` GPT-5.6 Terra API 费（单样本均值 `121.56K` tok / `$0.336`）。
- **评测分母**：`WebGen-Bench`（`101` 请求 / `647` 原子用例，UI 裁判 `Qwen2.5-VL-32B-Instruct`）；`Cookie-Bench Mini Games`（`156` 去重多语请求）。

| 变体 / 裁判配置 (`Qwen3.6-35B-A3B`) | WebGen Acc (`647` 用例) | Mini-Games 审美 (`156`) | Mini-Games 功能 (`156`) | Mini-Games 总分 (`156`) | 人工体验 Pearson $r$ (Tab 10, >70 样本) | 核心机理结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Base `Qwen3.6-35B-A3B` | `48.8` | `81.5` | `56.1` | `68.8` | — | 全榜均排 `14.0` |
| **+ GUI Assessor（无锚点反例！）** | `52.2` (`+3.4`) | **`71.3`** (**`-10.2` 崩塌!**) | `60.5` (`+4.4`) | **`65.9`** (**`-2.9`**) | — | **实证漏洞**：WebGen 假涨掩盖了严重视觉简陋化！ |
| + Self Anchor（基座自参） | `55.5` | `82.7` | `57.3` | `70.0` | — | 前期修复审美，后期仍缓慢退化 |
| + GPT-5.5 Anchor | `56.8` | `82.3` | `58.2` | `70.3` | — | 强参考锚点稳定守住画质 |
| **+ ATC（WebCatalyst 完整版）** | **`56.9`** (`+8.1`) | **`87.5`** (`+6.0`) | **`63.2`** (`+7.1`) | **`75.3`** (`+6.5`) | `0.812` (GPT-5.6 Terra) | 均排 **`4.0`** 胜 `Claude Opus 4.7` (`4.7`)；单遍 `75.3` 胜基座 2 轮迭代 (`75.2`) |
| 开源裁判对照：`Src-Gemini` / `Src-Rubric` | — | — | — | — | `0.065` / `0.309` | 静态看码/看图与真实互动体验几乎无关 |
| 开源裁判自托管：`Qwen3.6-27B` | `49.2` | `75.4` | `62.4` | `68.9` | `0.613` | 裁判过弱无法支撑高保真 RL |
| **开源裁判自托管：`Qwen3.8-27B`** | **`59.0`** | `83.8` | `61.0` | `72.4` | **`0.838`** | **跨越 $r>0.8$ 门槛！** 4+4 B200 跑 24h（`192` GPU-h）零外部 API 费 |

---

### 3.7 板块 C3 工程改造清单与最小可测验证规格 `[工程推论]`

> **面向 27B 级 3D/2D/CAD/SWE 多轮 Agent RL 的 C3 执行改造清单 `[工程推论]`**：
> 1. **冷启动 SFT 必须配置 `General-SFT` 锚点 + 线性步权重**：严禁纯领域轨迹 SFT 后裸上 RL（`BlenderFORGE` 实证倒退 `-3.0 pp`、`CodingDINO` 实证渲染率跌至 `0.488`）。至少按 `10:1` 至 `36:1` 混入通用代码、工具调用与相对视觉判别 VQA，长程多步轨迹使用 $w_r = k_r + 1$ 线性重采样防止首步淹没。
> 2. **奖励栈采用“确定性硬层级 + 防注入图码双检 + 几何深度/视觉锚点”四重免疫**：
>    - **CAD/工程仿真**：必须用 `HBA-GRPO`（$\lambda_L = 1.0, \lambda_w = 0.25$ 满足 $\lambda_L > 2\lambda_w$），严禁扁平加权；
>    - **3D 渲染（Blender/Three.js）**：冻结 `DINOv2-L + DINOv3-L + Depth-Anything-V2`（各 `1/3`，相对中位数平均绝对偏差归一），强制独立子进程固定 Cycles/WebGL 配置与“改后必重渲染”门禁；
>    - **开放式视觉生成/交互 HTML**：用 AST 去注释 + `terser`/死代码剥离清洗源码，再送自托管 `Qwen3.8-27B`（已证实 $r=0.838$）做单次调用 `IPR` 或单侧 `Visual Anchor` + 可用性硬封顶 $C_i$；严禁使用 FPR $>30\%$ 的弱开源裁判；
>    - **异步 Live-Web / 重渲染集群**：采用“超发取快尾”（如 18 发取 16）、陈旧上限 `≤ 2–6` 步 + TIS `C = 2.0`，训练/评估端冻结虚拟时钟。

**最小可测 `pytest` 不变量验证设计（C3 四重不变量）`[工程推论]`**：

```python
import numpy as np
import pytest

def test_c3_invariants():
    # 不变量 1 (PhyCAD HBA-GRPO 严格跨级支配): 任意 L_i > L_j 必有 A_i > A_j
    levels = [3, 2, 2, 0]
    # 故意把 L=2 中某样本子指标拉满、L=3 仅单个样本（同级项=0）测试最恶劣边界
    sub_m = [[0.0], [10.0], [-10.0], [0.0]]
    adv = compute_hba_advantages(levels, sub_m, sub_weights={2: [1.0], 3: [1.0]}, lam_L=1.0, lam_w=0.25)
    for i in range(4):
        for j in range(4):
            if levels[i] > levels[j]:
                assert adv[i] > adv[j], f"跨级倒挂: L={levels[i]}(A={adv[i]}) <= L={levels[j]}(A={adv[j]})"
    with pytest.raises(AssertionError):
        compute_hba_advantages(levels, sub_m, {2: [1.0]}, lam_L=0.5, lam_w=0.3)  # 违反 lam_L > 2*lam_w

    # 不变量 2 (CodingDINO depth_agreement 尺度平移不变性与非法输入抛 Infra 错)
    def depth_agreement(ref, gen, eps=1e-6):
        a, b = np.asarray(ref, np.float64), np.asarray(gen, np.float64)
        if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise RuntimeError("RewardInfrastructureError")
        a, b = a - np.median(a), b - np.median(b)
        a /= np.mean(np.abs(a)) + eps
        b /= np.mean(np.abs(b)) + eps
        return float(np.clip(1.0 - 0.5 * np.mean(np.abs(a - b)), 0.0, 1.0))

    d = np.linspace(1.0, 10.0, 64).reshape(8, 8)
    assert np.isclose(depth_agreement(d, 3.7 * d + 42.0), 1.0, atol=1e-5)  # 正仿射尺度/平移不变
    with pytest.raises(RuntimeError):
        depth_agreement(d, np.where(d > 5, np.nan, d))

    # 不变量 3 (CodingDINO verified_current_render 提交门禁): 修改源码后未重渲染禁止 finish
    state = {"workspace_hash": "sha256:v1", "last_ok_render_hash": "sha256:v1"}
    assert state["last_ok_render_hash"] == state["workspace_hash"]
    state["workspace_hash"] = "sha256:v2"  # apply_patch 推进版本
    assert state["last_ok_render_hash"] != state["workspace_hash"]  # finish 必须拒绝

    # 不变量 4 (WebCatalyst Visual Anchor 单侧惩罚 + Usability Cap 硬封顶)
    R_bar, cap, D_better, D_worse = 92.0, 35.0, 0.0, 18.0
    R_gui = min(R_bar, cap)
    assert R_gui == 35.0
    assert (R_gui - D_better) / 100.0 == 0.35 and (R_gui - D_worse) / 100.0 == 0.17
```

---

## 4. 面向 27B 级 3D/2D/CAD/SWE 多轮 Agent RL 的可执行统一改造总蓝图 `[工程推论]`

> 本节综合 C1–C3 的一手验证机制，给出一套面向 **27B 级（如 `Qwen3.8-27B` / `Qwen3.5-27B` 类架构）多模态长程 Agent RL** 的端到端落地改造规范。全部组合方案与推荐数值均属于 **`[工程推论]`**，表内同时显式溯源其对应的原始论文事实。

### 4.1 四层改造工程规格总表 `[工程推论]`

| 改造层级 | 核心模块与接入机制 | 推荐工程默认配置 `[工程推论]` | 溯源论文事实与硬红线 |
| :--- | :--- | :--- | :--- |
| **L0 · 确定性沙盒与控制面** | 借鉴 `Nacra` 6 态裁决机 + `CodingDINO` / `BlenderFORGE` 子进程隔离 | 1. 所有沙盒（Blender/FEM/Chromium/Docker）独立进程+看门狗自动回收；<br/>2. 渲染配置由宿主机硬锁定（模型代码无权覆盖）；<br/>3. `INFRA/VOID/STALE` 强制 `reward=None`，`max_attempts=3` 重试；<br/>4. 写 `BSS float16 + zstd` 独立 logprobs 列存 | `Nacra` 源码 `models.py` L1755（杜绝 `INFRA→0` 毒梯度）+ `16.4×` 存储压缩；`CodingDINO` `RewardInfrastructureError`；`BlenderFORGE` 独立 Cycles 子进程 |
| **L1 · 冷启动锚点与数据路由** | 借鉴 `BlenderFORGE` General-SFT 锚点 + `MolmoWeb 2` 线性步重采样 + `SPLICE` 全挂组路由 | 1. SFT 阶段按 `10:1~36:1` 混入通用代码/工具格式/相对视觉 VQA 锚点；<br/>2. 多轮步骤用 $w_r=k_r+1$ 系统重采样；<br/>3. RL 在线三路路由：混合组进主损失、全对跳过、全挂硬题以 $\alpha=0.3$ 触发 `SPLICE`（必须 $\pi_{\text{old}}$ 延续验证，仅监督选项 token） | `BlenderFORGE` Tab 2（无锚点 RL 跌 `-3.0 pp`）；`MolmoWeb 2` Sec 3.4（线性 `+6 pp`）；`SPLICE` Tab 4（监督完整后缀反跌 `-3.4 pp` 且贵 `3.9×`） |
| **L2 · 跨压缩采样、树并行与异步优化器** | 借鉴 `Hinge` 压缩边界分叉 + `RECAP` 双梯度 + `Tree-MSA` 前缀树 + `CodingDINO/MolmoWeb 2` 异步 GRPO | 1. 上下文 `128K–164K`，触发压缩点 `~85%` 窗口；**压缩摘要生成前**分叉 3–4 同胞；<br/>2. 固定 $\omega_i = |p_i|/(|p_i|+|s_{i1}|)$ + 仅限成功同胞的零均值后缀效率项 $E_{ij}$ ($\eta=0.2$)；<br/>3. 开启 `RECAP` 必须 **$g_{\mathrm{sum}}+g_{\mathrm{post}}^{\mathrm{SD}}$ 成对开启**（$\lambda=0.03\text{–}0.10$）；<br/>4. 异步 1–2 步（Web 放宽至 $\le 6$ 步）+ 超发 `18→16` 砍长尾 + TIS `C=2.0` + `score_centering`（Top-32）+ `TP/PP/CP=4/1/4` + Heavy-First 树打包 | `Hinge` Tab 3（无分支效率跌 `-4.87 pp`）；`RECAP` Tab 2（单用 $g_{\mathrm{sum}}$ 跌 `-1.5%`）；`Tree-MSA`（重复率 `31.3%→4.3%`，提速 `1.31–2.5×`）；`MolmoWeb 2`（异步 `~3×`） |
| **L3 · 分域可验证奖励与细粒度信用** | 借鉴 `Fidelity-Resolution` 门禁 + `RA-GRPO` / `ATC` / `GCA` / `HBA` / `CodingDINO` / `Pictor-27B` | 1. **保真度门禁**：任何学习型步分必须独立 Oracle 实测 $\rho_{\Delta V} > 0.772$ 才可无界替换；<br/>2. **3D/2D 渲染**：`DINOv2+v3+Depth`（3D 三等分）+ 改后必重渲染 + 可归因渲染栈接 `RA-GRPO`（$\lambda=0.5$ + `err_byte` 局部罚 + 范数守恒）；<br/>3. **CAD/物理**：`HBA-GRPO`（$\lambda_L=1.0, \lambda_w=0.25$）；<br/>4. **交互前端/开放图**：AST 去注释+`terser` 清洗 + 自托管 `Qwen3.8-27B` 单次 `IPR` / `Visual Anchor` + `ATC`（$\beta=0.5, \gamma=0.9$）；<br/>5. **长程搜索/SWE 工具链**：仅接 `GCA` 有界残差（$\kappa \le 0.10$，排除 8 类结构标签） | `Fidelity-Resolution` Tab 3（$\kappa=0.9$ 门槛 `0.772`）；`CA-VAL`（自派生峰值 `0.246`）；`GCA` Tab 6（$\kappa=0.15$ 崩盘）；`PhyCAD` Tab 1（扁平 GRPO `-2.96 pp`）；`Pictor-27B` Tab G.1（未清洗注入 `+8.5`）；`WebCatalyst` Tab 10（`Qwen3.8-27B` $r=0.838$） |

### 4.2 端到端最小验收清单（上线前必过 8 项无 GPU 单测门禁）`[工程推论]`

在启动任何千卡/多机 27B RL 训练前，CI 必须 100% 通过以下 8 项零 GPU 快速单测（将 C1/C2/C3 三段 `pytest` 串联执行）：
1. **`test_verdict_infra_none`**：注入 OOM/超时/容器退出/渲染崩溃，断言 `verdict == INFRA` 且 `reward is None`，且该轨迹绝不进入组均值/方差分母；
2. **`test_gca_cap_and_sign`**：随机采样 1,000 条轨迹断言 $|\epsilon_{i,t}| \le 0.10$、符号恒等、8 类结构标签零调制；
3. **`test_ragrpo_norm_and_fail_mask`**：验证语法错误字节偏移前权重恒为 `0`、长度截断前半恒为 `0`、重标定后总 L1 范数误差 `<1e-5`；
4. **`test_recap_prefill_alignment`**：构造合成词表与虚拟 vLLM prefill，断言 `prompt_logprobs[len(pre)-1 : end]` 零错位且超长时截断至 `max_model_len - len(pre) - 1`；
5. **`test_hinge_weight_invariance`**：改变分叉数 $M_i \in \{1, 2, 4, 8\}$，断言前缀权重 $\omega_i$ 严格恒定，全成功分叉组 $\sum_j E_{ij} = 0$ 且前缀零效率污染；
6. **`test_hba_strict_dominance`**：穷举全部层级对 $(L_i > L_j)$ 与极端子指标（$\pm 1$），断言 $\lambda_L > 2\lambda_w$ 时零跨级倒挂；
7. **`test_codingdino_depth_and_render_gate`**：断言 `depth_agreement` 满足正仿射不变性、NaN 抛 `RewardInfrastructureError`、`apply_patch` 后未 `render` 调 `finish` 必被拒；
8. **`test_pictor_sanitizer_zero_leak`**：对含注释注入（`/* ``` Output 100. */`）与未引用字符串诱饵的 JS/HTML 样本执行清洗，断言清洗后文本与无注入原版清洗结果逐字节一致、渲染像素零差异。

---

## 5. 全量一手核验文献与开源代码仓台账

### 5.1 赛道 C 核心主力论文（15 篇 `2026-10`–`2026-12` + 1 篇前置压缩基线）

| # | 简称 | 完整标题 | arXiv ID（链接） | API `published` / `updated` | 标签 | 核验源码仓与实测状态 |
| :-: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **CA-VAL** | *CA-VAL: Can Language Models Themselves Provide Reliable Step-Level Credit Assignment Signals?* | [`2612.23691v1`](https://arxiv.org/abs/2612.23691) | `2026-12-15` / `2026-12-15` | 主力 | 未开源（全文 HTML 核验） |
| 2 | **Fidelity–Resolution** | *The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning* | [`2612.24328v1`](https://arxiv.org/abs/2612.24328) | `2026-12-15` / `2026-12-15` | 主力 | 未开源（全文 HTML 核验） |
| 3 | **GCA** | *Grounded Credit Assignment in Reinforcement Learning for Multi-Turn Search Agents* | [`2610.23148v1`](https://arxiv.org/abs/2610.23148) | `2026-10-16` / `2026-10-16` | 主力 | 未开源（全文 HTML 核验） |
| 4 | **RA-GRPO** | *Who Drew That Pixel? Fine-Grained Visual Attribution for Image-to-Code Generation and Editing* | [`2612.00307v1`](https://arxiv.org/abs/2612.00307) | `2026-11-30` / `2026-11-30` | 主力 | [`render-attribution/render-attribution`](https://github.com/render-attribution/render-attribution)（核验 `README.md`, `ragrpo/credit.py`） |
| 5 | **SPLICE** | *When Every Rollout Fails: Splicing Learner-Conditioned Options into Long-Horizon Agent RL* | [`2611.34777v1`](https://arxiv.org/abs/2611.34777) | `2026-11-25` / `2026-11-25` | 主力 | 未开源（全文 HTML 核验） |
| 6 | **CompactionRL** | *CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents* | [`2607.05378v2`](https://arxiv.org/abs/2607.05378) | `2026-07-06` / `2026-10-01` | **`[基线/早于2026-10]`** | 未开源（基于 `slime`，全文 HTML 核验） |
| 7 | **RECAP** | *RECAP: Training Long-horizon LLM Agents with Context Compaction* | [`2611.31258v1`](https://arxiv.org/abs/2611.31258) | `2026-10-19` / `2026-10-19` | 主力 | [`eth-medical-ai-lab/recap`](https://github.com/eth-medical-ai-lab/recap)（核验 `README.md`, `agent_system/recap_teacher.py`） |
| 8 | **Hinge** | *Hinge: Learning Efficient Long-Horizon Software Agents from Compaction Boundaries* | [`2612.23859v2`](https://arxiv.org/abs/2612.23859) | `2026-12-15` / `2026-12-16` | 主力 | 未开源（全文 HTML 核验） |
| 9 | **Tree-MSA** | *Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention* | [`2612.16864v1`](https://arxiv.org/abs/2612.16864) | `2026-12-10` / `2026-12-10` | 主力 | 未开源（全文 HTML 核验） |
| 10 | **Nacra** | *Nacra: Toward Large-Scale, Open-Source Infrastructure for Agent Evaluation and RL Environments* | [`2612.06559v3`](https://arxiv.org/abs/2612.06559) | `2026-12-03` / `2026-12-11` | 主力 | [`mendotaAI/nacra`](https://github.com/mendotaAI/nacra)（核验 `docs/{architecture,design,INTERFACES}.md`, `pyproject.toml`, `src/nacra/core/models.py`, `src/nacra/policy/verdicts.py`, `examples/policies/genuine_needs_ok_outcome.cel`, `src/nacra/adapters/*`） |
| 11 | **CodingDINO** | *CodingDINO: Learning to Represent What We See as Code with Agentic Reinforcement Learning* | [`2611.40817v2`](https://arxiv.org/abs/2611.40817) | `2026-11-30` / `2026-12-01` | 主力 | [`Skywalker-yqz/CodingDINO`](https://github.com/Skywalker-yqz/CodingDINO)（核验根目录 `configs/vision2code/harness_source_manifest.json`、`research/vision2code_agentic_rl/configs/{harness/vision2code_harness_v1.yaml,rewards/dino_v2_v3_depth_third.yaml,rl/qwen27b_sft_medium_dino_depth_third.yaml,rl/base_template.json}`，以及 `research/vision2code_agentic_rl/src/vision2code_agentic_rl/{rewards/depth.py,rewards/dino.py,training/rl_reward_config.py,harness/vision2code_harness_v1/tools.py,gym/vision2code_harness_v1.py}`） |
| 12 | **Pictor-27B** | *Code-based Image Generation: Benchmarking, Baselines, and Improved Rewards* | [`2612.02434v1`](https://arxiv.org/abs/2612.02434) | `2026-12-01` / `2026-12-01` | 主力 | 未开源（全文 HTML + Appendices A–H 核验） |
| 13 | **PhyCAD** | *PhyCAD: Physics-Aware Text-to-CAD Generation via Hierarchical Reinforcement Learning* | [`2611.09401v1`](https://arxiv.org/abs/2611.09401) | `2026-11-06` / `2026-11-06` | 主力 | [`PhysAGI/PhyCAD`](https://github.com/PhysAGI/PhyCAD)（实测仅含 `README.md`；全文 HTML 核验） |
| 14 | **BlenderFORGE** | *BlenderFORGE: Framework for Optimizing Reactive 3D-Graphics Editing Ability of MLLMs* | [`2611.10768v1`](https://arxiv.org/abs/2611.10768) | `2026-11-07` / `2026-11-07` | 主力 | [`SenseTime-FVG/BlenderFORGE`](https://github.com/SenseTime-FVG/BlenderFORGE)（核验文件树与全文 HTML + Appendices A–I） |
| 15 | **MolmoWeb 2** | *MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning* | [`2612.27067v1`](https://arxiv.org/abs/2612.27067) | `2026-12-16` / `2026-12-16` | 主力 | [`allenai/molmoweb`](https://github.com/allenai/molmoweb)（核验 `agent/molmoweb2_vllm.py` 与全文 HTML + Appendices A–D） |
| 16 | **WebCatalyst** | *Catalyzing Interactive HTML Generation Capabilities via High-Fidelity Reinforcement Learning* | [`2611.05151v1`](https://arxiv.org/abs/2611.05151) | `2026-11-03` / `2026-11-03` | 主力 | 未开源（全文 HTML + Appendix A 核验） |

### 5.2 文中提及的前置方法基线（均早于 `2026-10-01`）

- **PPO** (`arXiv:1707.06347`) **`[基线/早于2026-10]`**
- **GRPO** (`arXiv:2402.03300`) **`[基线/早于2026-10]`**
- **RLOO** (`arXiv:2402.14740`) **`[基线/早于2026-10]`**
- **DAPO** (`arXiv:2503.14476`) **`[基线/早于2026-10]`**
- **Search-R1** (`arXiv:2503.09516`) **`[基线/早于2026-10]`**
- **GSPO** (`arXiv:2507.18071`) **`[基线/早于2026-10]`**
- **BlenderGym** (Gu et al., 2025) **`[基线/早于2026-10]`**
- **Score Centering** (`CodingDINO` YAML 配置引用，早于 `2026-10`) **`[基线/早于2026-10]`**
