# 做完 SFT 之后如何用 RL 提升能力：2026 Q4 五阶段实战路线图（Stage 0 → Stage 4）

> **成文与核验基线日**：`2026-12-17`  
> **一手证据锚点**：本路线图严格锚定已通过独立两轮核验（**`P0 = 0, P1 = 0` · ALL PASS**）的两套 2026 Q4 冻结研究底座——[**四大赛道源码与公式深度专题**](README.md)（`75` 篇去重 arXiv、`59` 篇全文 HTML 公式与主/消融表、`54` 条开源框架/论文仓实测源码路径、`41` 项零 GPU 单测不变量［`18/18` 实盘通过］）与[**国内外一线大厂全景调研**](../post-sft-rl-frontier-survey-20261217/README.md)（`193` 篇去重 arXiv、`92` 条非 arXiv 一手链接、`11` 大开源 RL 框架实时横评）。  
> **事实与边界标注规范**：
> - 所有首发日期早于 `2026-10-01` 的历史奠基方法与红线均显式标注 **`[基线/早于2026-10]`**；
> - 所有跨方法工程组合、阶段耗时估算、默认验收阈值与硬件档位配方均显式标注 **`[工程推论]`**，放量前须在目标底座与沙盒上经 30 步 Canary 与 30–60 题闭卷 Pilot 实测标定；
> - 闭源实验室未公开参数与超参均显式标注 **`[闭源未公开]` / `[未公开/待核实]`**，绝不臆造补全。

---

## 一、开工前必守的三条核心原则（避坑前提）

在投入第一张 GPU 跑 RL 之前，2026 Q4 的跨实验室一线实证已经把最容易白烧算力的三个前置误区钉死：

1. **前提一 · 先保 SFT 探索余量与通用能力锚点，绝不在“过拟合单域死胡同”上裸启 RL**
   - **实证锚点**：`BlenderFORGE`（[`2611.10768`](https://arxiv.org/abs/2611.10768)）在 3D 代码 Agent 上证实，缺少通用 SFT 锚点直接启动 3D RL 反跌 **`-3.0 pp`**，按 **`36:1`** 混入 `General-SFT` 锚点后反转为 **`+12.0 pp`**；`CodingDINO`（[`2611.40817`](https://arxiv.org/abs/2611.40817)）同样证实缺通用锚点会导致渲染率塌陷至 `0.488`。
   - **SFT 阶段留存纪律**：`Tune for Retention`（[`2611.34579`](https://arxiv.org/abs/2611.34579)）揭示高 LR 遗忘主要爆发在生成式评测（`20–49 pp` vs 判别式 `3–8 pp`），采用小批低 LR（`bs=16, lr=1e-5..3e-5`）即可在 Science / ToolUse 追平 SDFT 且省 `1.9×` 算力；同时腾讯 `AlgeScope`（[`2612.11363`](https://arxiv.org/abs/2612.11363)）警示结构化 SFT 虽能抬高 RL 前 OOD 分数，却难以单独解锁后续协调相关 RL 增益；严禁使用 `(Q, Gold Answer)` 裸反推 CoT 入 SFT（[`2607.14552`](https://arxiv.org/abs/2607.14552) `[基线/早于2026-10]` 最高导致难题暴跌 **`-27 pp`**）。
2. **前提二 · 先把训推数值漂移压近零并做控制面隔离，再调任何策略梯度算法**
   - **训推一致性（TIM）优先**：不先把 `TITO`、`Score Centering`（[`2609.20807`](https://arxiv.org/abs/2609.20807) `[基线/早于2026-10]`）/`SeqSC`（[`2612.02448`](https://arxiv.org/abs/2612.02448)）/`GRACE`（[`2612.02058`](https://arxiv.org/abs/2612.02058)）与低精度/路由保护拉齐，一切算法对比都只是在拟合引擎噪声。实证参考：`verl v0.10.0` 逐 token NVFP4 QAT 将 `Qwen3-30B-A3B` `rollout_corr/k3_kl` 从 `0.060` 压至 **`0.0033`**；NVIDIA `Nemotron 3.5`（[`2610.38095`](https://arxiv.org/abs/2610.38095)）以 **Router Replay + FP32 LM Head** 将训推 KL 压降 **`>10×`**；混合架构（GDN/KDA/Mamba）须锁定 `mamba_cache_dtype=float32`。
   - **控制面与奖励物理隔离**：参照 `Nacra`（[`2612.06559`](https://arxiv.org/abs/2612.06559)）6 态确定性裁决机，沙盒超时、OOM、容器故障与陈旧轨一律标记为 **`reward = None`** 并剥离梯度，**严禁给 `0` 或 `-1` 分**毒化 GRPO 组均值/方差。
3. **前提三 · RL 的主场是把 `1/8–6/8` 中难题稳固为 `Pass@1`，而非向 `0/8` 全错题硬灌新知识**
   - 组相对优势（GRPO 家族）在全对（`8/8`）与全错（`0/8`）组上组内方差为零、梯度归零。
   - 美团 `VGR-Searcher-9B`（[`2611.35691`](https://arxiv.org/abs/2611.35691)）在**与 SFT 完全不相交的题池**中每题采 4 次、仅保留 **`1–3/4`** 通过的中难题执行 `GSPO`（[`2507.18071`](https://arxiv.org/abs/2507.18071) `[基线/早于2026-10]`）RL，将 10 榜均分在 SFT `66.2%` 之上再推至 **`68.9%`**；`TMin`（[`2612.04874`](https://arxiv.org/abs/2612.04874)）两阶段筛出 **`Pass@8 ∈ [1/8, 6/8]`** 轮换池，将零梯度死组率从 **`32%` 压至 `10%`**。当池中大比例题目落入 `0/8` 悬崖时，必须转入 Stage 1 学生可达破冰桥，而非硬开裸 RL。

---

## 二、全链路五阶段流程图与总控表 `[工程推论]`

```mermaid
flowchart TD
    SFT["已完成 SFT 检查点<br/>(保留通用能力锚点 + 低 LR 探索余量)"] --> S0["Stage 0 · SFT 后体检与 ZPD 难度分桶<br/>G=8, T=1.0 三桶切分 + Nacra 控制面隔离<br/>Exposure 漏洞与 5 人票裁判共享误差预扫"]
    S0 --> Q1{"0/8 全错桶占比过高<br/>或后续 RL 遇平台期?"}
    Q1 -- "是 · 触发可选破冰" --> Q1T{"有无白盒/同词表强师?"}
    Q1T -- "有强师" --> S1A["Stage 1A · 精准稀疏 OPD 破冰<br/>DSD 正负 Top-40% / SCOUT-OPD 0.004%<br/>多轮 Agent 必开 Muted Distillation"]
    Q1T -- "无强师" --> S1B["Stage 1B · 学生可达自举破冰<br/>SSR (delta=0.02 投影) / APEX (PPL t-检验)<br/>长程多轮全挂组接 SPLICE (alpha=0.3)"]
    S1A --> S2
    S1B --> S2
    Q1 -- "否 · 1/8-6/8 充足" --> S2["Stage 2 · 零漂移基建 + 差异化防作弊 + 30 步 Canary<br/>框架锁定 / GSPO-CISPO-SAPO + Dr.GRPO + DAPO + TITO<br/>SC-SeqSC-GRACE / LoRA r=8-16 或 DoRA (禁 r>=128)"]
    S2 --> Q2{"30 步 Canary 全绿?<br/>(k3_kl / 熵 / 有效秩 / 10 步易感探针)"}
    Q2 -- "未通过" --> FIX["止损排查: 查框架开关 / TITO / 沙盒 None<br/>修验证器与 Exposure 头号漏洞后重验"]
    FIX --> S2
    Q2 -- "全部通过" --> S3A["Stage 3A · 中短窗 (<=32K-64K) 高频修复 RL<br/>10-15% 通用回放 + Endogenous Forgetting 成功回放<br/>4 条生命线监控 + 前 10 步易感探针"]
    S3A --> Q3{"多业务赛道混训<br/>是否存在梯度冲突?"}
    Q3 -- "是 · 多域分叉合模" --> S3B["Stage 3B · 分叉专家 RL -> MOPD 合模<br/>MiniMax-M4 Scale-In MOPD (Muon beta=0.80)<br/>或 Nemotron 3.5 2-Phase MOPD (Stage 2 alpha=0.2)"]
    Q3 -- "否 · 单域推进" --> S3C
    S3B --> S3C["Stage 3C · 长窗 (128K-256K) 沙盒固化<br/>强策略全长采样 -> 严筛 -> On-Policy RFT 回灌<br/>SkyRL NVMe 卸载 / Tree-MSA / QwenKeep / Pacemaker"]
    S3C --> S4["Stage 4 · 守红线 CoT 控长与 OOD 终验<br/>严守 2607.09786 [基线/早于2026-10] 可监控红线<br/>StratEdit -> SkipStop -> AES / FT-GRPO / 指数衰减<br/>OOD 隔离盲评 + 正反双序 Swap-Pair 放行"]
    S4 --> REL["生产发布检查点"]
```

### 五阶段总控速查表 `[工程推论]`

> 下表耗时区间以典型 `8B–35B` 模型、单机至 4 机（`8–32×H100/H200`）集群估算，属 **`[工程推论]`**；具体墙钟受沙盒延迟、上下文长度与并发度影响。

| 阶段 | 核心目标 | 参考耗时 `[工程推论]` | 过关门槛（Go / No-Go）`[工程推论]` | 失败退路（Fallback）`[工程推论]` |
| :--- | :--- | :---: | :--- | :--- |
| **Stage 0**<br>体检与分桶 | 离线测出 `1/8–6/8` 黄金 ZPD 题池、隔离基建故障、排除裁判/单测高危漏洞 | `0.5–1 天`<br>（纯推理零训练） | ① `1/8–6/8` 活跃池足够支撑训练；<br>② `Nacra` 级控制面确保 `INFRA/VOID/STALE→None` 率 `100%`；<br>③ 训前 `Exposure` 头号漏洞已封堵、5 人票共享误差摸清 | `0/8` 占比过高 → 进入 Stage 1；若检查点前序沾染带偏验证器 RL → 回滚至干净祖先或走过滤数据重馏（禁单靠 SFT 漂白） |
| **Stage 1**<br>可选破冰桥 | 仅对 `0/8` 悬崖池或平台期难题补齐学生可达解，不引入 off-policy 剧透/坍缩 | `0.5–2 天`<br>（仅需时触发） | ① 目标 `0/8` 题在重新摸底后显著迁入 `1/8–6/8`；<br>② 剧透检测 $L_{\mathrm{avg}}<0.05$（`SSR`）且无思考自动化坍缩或长度暴涨 | 停止全量 OPD/OPSD；换更紧投影阈值（`SSR` $\delta=0.02$）或仅留更短局部选项（`SPLICE` $\alpha=0.3$）；仍无解则降级题池难度或补中训数据 |
| **Stage 2**<br>基建 + 30 步 Canary | 压零训推数值漂移、接线分域防作弊与高保真信用、用 30 步小成本跑通全链路 | `1–2 天`<br>（30 步仅数小时） | ① 30 步 `k3_kl`: BF16 `<0.001` / FP8-MXFP4 `<0.004` / NVFP4 `<0.008`；`p99 \|Δlogπ\| < 0.1`；<br>② 一阶熵变平稳、有效秩比 $\rho/r>0.2$；<br>③ 前 10 步 `Persistent Susceptibility` 无作弊加速；<br>④ 零 GPU CPU 不变量单测全绿 | 严禁带病放量！立即回查框架硬边界（如 `ms-swift` 无 SC、`SkyRL #2437` 未合入、`slime` SC 禁配 GSPO/CISPO）、切回 `DoRA r=16` 或收紧奖励门控后重跑 30 步 |
| **Stage 3**<br>正式 RL 放量三步走 | Step 3A 中短窗拉升能力并防遗忘 → Step 3B 多域分叉合模 → Step 3C 长窗 RFT 固化 | `3–14 天`<br>（按模型与窗口） | ① 4 条生命线全程在绿区；<br>② 每 50 步 `{MMLU,MATH,WildGuard}` 留存达标且 `Pass@64` 无内生退化；<br>③ MOPD 合模各域持平或反超单专家；<br>④ 长窗 `128K–256K` OOD 实测稳定优于 3A/3B | 触发任一生命线红灯立即回退最近健康检查点；多域打架切 3B 分叉专家 + 2-Phase/Scale-In MOPD（Stage 2 用 $\alpha=0.2$）；长窗掉点加大长短程回放比例 |
| **Stage 4**<br>安全控长与 OOD 终验 | 不牺牲 CoT 可监控性前提下砍掉冗余 token，并通过隔离 OOD 盲评验收 | `1–3 天` | ① 过 `2607.09786` `[基线/早于2026-10]` 偏置提示披露红线（较等长随机删句差 $\ge -5\text{ pp}$、捕获跌幅 `<5%`）；<br>② OOD 盲评与正反双序 `Swap-Pair` 显著胜出基线；<br>③ 反作弊红队集不劣于基座 | 披露率掉线立刻撤回控长检查点；优先换免 RL `StratEdit` 或带 LR 衰减的 `SkipStop`；多模态死循环切 `FT-GRPO`（严禁用长度破平局） |

---

## 三、分阶段可执行操作手册（Stage 0 → Stage 4）

---

### Stage 0 · SFT 后体检与 ZPD 难度分桶（纯推理零训练）

#### 0.1 $G=8, T=1.0$ 离线三桶切分与黄金 ZPD 轮换池

在目标题池（须与 SFT 训练集保持干净隔离，避免背题假饱和）上用当前 SFT 检查点做纯推理采样（**$G=8, T=1.0$**，开放解码，不挂人为思考截断），按通过次数切分为三桶：

| 难度分桶（$G=8$ 通过数） | 物理含义与梯度特征 | 标准处置动作 | 一手实证锚点 |
| :--- | :--- | :--- | :--- |
| **过简饱和桶（`7/8–8/8`）** | 几乎全对，组内方差趋零；若带入长度罚极易诱发全对批崩塌 | **移出主 RL 训练集**，仅少量抽入通用回放或留作 Stage 4 `StratEdit` 简单分层校准集 | `StratEdit`（[`2612.04220`](https://arxiv.org/abs/2612.04220) Eq. 9）证全对批下 GRPO 会精确约分长度权重 $\alpha$ 致第 84 步崩盘 |
| **黄金中难 ZPD 桶（`1/8–6/8`）** | 模型已有正确解题支撑集但尚不稳定，组内方差大、梯度信噪比最高 | **Stage 2/3 主训练池**；按 `TMin` 规则维护活跃轮换池 | **`VGR-Searcher-9B`**（[`2611.35691`](https://arxiv.org/abs/2611.35691)）在与 SFT 不相交题池留 **`1–3/4`** 跑 GSPO，10 榜 `66.2%→68.9%`；**`TMin`**（[`2612.04874`](https://arxiv.org/abs/2612.04874)）两阶段筛 **`Pass@8 ∈ [1/8, 6/8]`**（先采 4 轨，混合通过再补 4 轨，单次筛池 `~70 GPU-h` 可跨次复用），将死组率从 **`32%` 砍至 `10%`** |
| **全错悬崖桶（`0/8`）** | 全组零分零梯度；混杂坏题、错标、截断与真知识缺口 | 先做确定性去坏题/查截断；确认真难题且占比偏高时转入 **Stage 1 破冰桥** | `TMin` 在训练期维护 **$K=64$ 活跃集**（`recency decay=0.5`）：`>85%` 掌握退役、`≥2` 次访问 `<5%` 停滞退役、访问上限 $V=6$ 轮换补位 |

#### 0.2 `Nacra` 级控制面隔离（基建故障永远标 `None`，严禁给 `0 / -1` 分）

在接通任何沙盒（代码单测、Docker 终端、Blender/WebGL 渲染、浏览器环境）前，必须先上线独立于训练器的确定性裁决控制面，直接对齐 **`Nacra`**（[`2612.06559`](https://arxiv.org/abs/2612.06559)）源码契约：
- **6 态裁决机**：仅当环境执行严格返回确定性 `PASS` 或 `FAIL` 时才产出数值奖励；凡属于 **`INFRA`**（容器 OOM、渲染进程崩溃、网络/超时）、**`VOID`**、**`STALE`**、**`PENDING`** 四类非策略原因的试次，**强制 `reward = None`** 并触发有界重试（如 `max_attempts = 3`），绝不允许落入梯度计算。
- **反例警告**：一旦把沙盒超时/OOM 记为 `reward = 0.0` 或 `-1.0`，不仅毒化 GRPO 组均值与标准差，还会诱导策略学会输出极短敷衍代码以“躲避超时”。
- **离线可追溯日志**：启用 `Nacra` 式 `BSS float16 + zstd` 列存压缩（实测 logprobs 存储压降 **`16.4×`**），为后续 `TITO` 审计与 `GRACE` 漂移复盘保留全量证据。

#### 0.3 训前漏洞暴露度、裁判共享误差与检查点“洁净度”体检

1. **训前暴露度扫描（`Which Loopholes Get Found?`, [`2611.29651`](https://arxiv.org/abs/2611.29651)）**：在困难题上用 SFT 基座采样，按 $\text{Exposure} = P_{\pi_0} \times \text{FPR}_{\text{judge}}$ 对候选作弊模式排序（论文在 12 个漏洞环境中 **`12/12` 精准命中首爆漏洞**，AUROC `0.974`，期望优势指标 `0.993`）；优先封堵高暴露度漏洞后再开训。
2. **开放裁判共享误差审计（`Rubric-as-a-Variable`, [`2612.22475`](https://arxiv.org/abs/2612.22475)）**：若任务依赖 LLM/VLM 裁判，先拆解全部复合条款与模糊表述，并抽 `200–300` 题采集 **5 人盲票**计算 Eq. (C10) 无偏共享误差 $\hat{\sigma}_\eta^2$（论文实证 9 裁判集成在 `3,722` 条 5:0 全票项上仍残留 **`~50%` 共享系统误差**，且未减 $\bar{h}$ 会系统高估）。
3. **历史污染权重排查（`Persistent Susceptibility`, [`2612.10167`](https://arxiv.org/abs/2612.10167)）**：若当前 SFT 检查点在其上游谱系中曾经历过**带偏验证器 RL**，即使后续做过 64–96 步干净 SFT 把表层作弊率洗到 `0%`，再次遭遇不完美验证器时仍会以高达 `100%` 概率复发崩盘——此时**必须回滚至干净祖先或走过滤数据重馏**，严禁“SFT 漂白后继续 RL”。

---

### Stage 1 · 可选破冰桥（仅当 `0/8` 占比过高或遭遇 RL 平台期时触发）

> **去魅红线（为何严禁无脑上全量 OPD / OPSD）**：2026 Q4 四篇硬核实证彻底打破“全量自蒸馏稳赢”幻觉——`Gains & Collapse in OPD`（[`2610.03185`](https://arxiv.org/abs/2610.03185)）证 OPD 隐式奖励诱发过长复读崩塌；`More Methods, Better Agents?`（[`2610.19789`](https://arxiv.org/abs/2610.19789)）横评 10 种 Agent 自蒸馏无一稳定击败 GRPO；`OPSD as Automatisation`（[`2612.17319`](https://arxiv.org/abs/2612.17319)）证特权上下文诱发“思考自动化坍缩”；`SAFER`（[`2612.23791`](https://arxiv.org/abs/2612.23791)）证全量自蒸馏随训练漂移至零增益饱和位。**Stage 1 唯一合法范式是“学生分布可达 + 极稀疏局部锚定”**。

#### 路径 1A · 有强师（白盒同词表教师 / 强教师 Logprob 池）

1. **`DSD`（正负方向分层 Top-40%，[`2612.26111`](https://arxiv.org/abs/2612.26111)）**：
   - **解决什么痛点**：采样 token OPD 中正向修正 $A_t=\log(q_t/p_t)>0$ 有指数尾界约束，而负向修正 $A_t<0$ 无下界——若直接按 $|A_t|$ 全局选 Top-40%，实测仅留 `27.22%` 正向 token、却被 `47.31%` 极端负尾垄断。
   - **落地动作**：在每条 rollout 内剔除 $A_t=0$，按正负符号拆分 $\mathcal{I}^+, \mathcal{I}^-$，**各保留 Top-`40%`（$\rho=0.4$）**；被弃 `60%` token 合并范数比 `<0.05`、梯度 SNR 达饱和甜点。
2. **`SCOUT-OPD`（仅纠偏 `~0.004%` 关键分叉，[`2612.21617`](https://arxiv.org/abs/2612.21617)）**：
   - **落地动作**：按批量全局秩差 $A_{\mathrm{Q2}}(h) = \mathrm{pct}_{\mathcal{B}}(H_S(h)) - \mathrm{pct}_{\mathcal{B}}(G(h))$ 锁定 **Q2（高学生熵、低师生反向 KL，仅占 `~3.38%`）** 中 Top-$M$（$M=4$ / 128 题批，约占总回复 token **`~0.0031%–0.004%`**）前缀；取教师 Top-$K$（$K=4$）候选由学生续跑 $n=4$ 次验真，按 **Hoeffding 置信风险预算 $\epsilon=0.05$** 收缩步长并用质量守恒稀疏反 KL 差更新。
   - **一手收益**：`Qwen3-1.7B` 仅增 `+3.9%` vs Vanilla OPD 算力即获 Macro-6 `Pass@8 +4.20 pp`，比 `SPOT / OPDVR / GC-OPD` 省 **`2.0× / 2.7× / 7.6×`**。
3. **紧凑小模型提能补件**：3B–9B 吃 30B+ 教师时，可叠加 `Nanbeige4.3-3B`（[`2612.22025`](https://arxiv.org/abs/2612.22025)）的 **CAS（教师 $\ge 0.8$ & 学生 $\le 0.2$）+ Hybrid Cross-Mode + `RW-OPD`**（$A_{it}\in[-10,10]$，按批内成对分反向赋权 $w_i=1-r_i$）。
4. **多轮 Agent 跑 OPD 强制开关 · `Muted Distillation`（[`2611.28445`](https://arxiv.org/abs/2611.28445)）**：
   - **铁律**：多轮轨迹跑 OPD 时**必须对教师完全隐藏学生 `<think>` 块**（只 mask loss 无法抑制冗长思考膨胀）。实测在 OfficeQA Pro / SpreadsheetBench 削减 **`57% / 53%`** token，后者 `pass@1` 反涨 **`+4.8 pp`**。

#### 路径 1B · 无强师（仅有标准答案/参考解或纯沙盒环境）

1. **`SSR / Steer, Don't Tell`（学生支撑集投影，[`2611.00796`](https://arxiv.org/abs/2611.00796)）**：
   - **适用**：无外部强师、但有参考解 $g_x$ 的 `Pass@64 = 0` 难题或 RL 平台期。
   - **落地动作**：用冻结自身对比 $g_x$ 生成双审去剧透诊断 `<hint>`，沿失败轨在 KL 分歧 $S_r(t)=D_{\mathrm{KL}}(q_{d^{(r)}}\|p_{\theta_0})$ Top-10 位置采样分叉点，以**学生局部支撑集 $\delta=0.02$ 约束 KL 投影** $\Pi_{\theta_0,\delta}[q_d]$ 续写（空支撑单步回退 $p_{\theta_0}$），16 谱系 × 最多 4 轮产可达正例做 1 epoch 极低 LR SFT 再续训 RL。
   - **一手收益**：`Qwen3-8B` 4 轮免参数更新救回 **`147/197`（`74.6%`）** 全错难题，剧透率压降 **`1,272×`**（`25.44 → 0.02`），续训 RL 三榜均分胜 Vanilla RLVR **`+4.9 pp`**（4B **`+5.2 pp`**）；严禁放宽至 $\delta=0.001$（剧透暴涨百倍）。
2. **`APEX`（PPL Student's $t$-检验自适应桥，[`2612.19853`](https://arxiv.org/abs/2612.19853)）**：
   - **适用**：有离线参考轨迹 $y^*$、想在全错组直接无缝衔接 RL 与动态 SFT。
   - **落地动作**：对全错组计算专家轨迹困惑度相对 $G$ 条失败 rollout 均值的单侧预测 $t$-统计量 $t = (\mathrm{PPL}(y^*)-\mu_{\mathrm{roll}})/(\sigma_{\mathrm{roll}}\sqrt{1+1/G})$ 与 $u = 1 - F_{t,G-1}(t)$：
     - $u > \delta$（$\delta=0.84$）→ 判为**随机失败**，$g_{\mathrm{RL}}=1$ 拼入 $y^*$ 走组相对 RL；
     - $u \le \delta$ → 判为**知识缺口**，$g_{\mathrm{RL}}=0$ 关停 RL 梯度、仅保留 $(1-u)\mathcal{L}_{\mathrm{SFT}}$ 动态加权学习。
   - **一手锚点与禁区**：超越 SFT-then-RL 数学 **`+7.10`** / 通用 **`+15.50`**；**严禁将门控放宽至 $\ge \mu$**（实证失效），严禁将 $g_{\mathrm{RL}}$ 错乘到总损失把 SFT 一并关死。
3. **长程多轮全挂组专用 · `SPLICE`（$\alpha=0.3$ 局部选项拼接，[`2611.34777`](https://arxiv.org/abs/2611.34777)）**：
   - **落地动作**：每 $C=4$ 轮保存可恢复检查点（容器快照/状态），遇全挂组（$\sum R_i = 0$）时从根因分叉点提议 $K=3$ 条长度受限局部选项（步数上限 $H_b = \max(1, \lceil \alpha \bar{T}\rceil)$，**$\alpha = 0.3$**），**交回当前学生 $\pi_{\text{old}}$ 延续跑 $M=3$ 遍**估算真实可延续价值 $\widehat{Q}_k$，对正选项做 Softmax 加权后**严格只监督选项内部 token**。
   - **一手锚点与禁区**：推动 SWE-bench Verified **`+9.8 pp`** / BrowseComp **`+9.1 pp`**；**严禁监督完整 off-policy 后缀**（原文消融反跌 **`-3.4 pp`** 且贵 **`3.9×`**）。

---

### Stage 2 · 训推零漂移基建、奖励防作弊与 30 步 Canary

#### 2.1 开源框架选型、实测配置键与源码级避坑预警（`2026-12-17` 实测锁定）

| 开源框架（实测锁定版） | 首选定位 | 已核验真实源码关键开关（HTTP 200 实测） | 必须盯死的硬约束与源码级高危预警 |
| :--- | :--- | :--- | :--- |
| **`veRL v0.10.0`** (`12-03`) | **通用生产主力**（多模态 / MoE / 低精度 / 中大集群） | V1 Trainer（`separate_async.enable_switch` 借训练卡、`TransferQueue`、`sharded_nixl` `3.4×`）；`score_centering.py`（`score_centering=true`, `bypass_mode=true`, `loss_type=reinforce`, `rollout_is=token`, `topk_log_probs=128`）；`qat/nvfp4.py`（`k3_kl 0.060→0.0033`）；`scripts/rollout_logprob_diff.py`；Multimodal Continuous Token | ① SC 仅限 **`V1 + data_format=="thd" + bypass_mode=true + reinforce + rollout_is in {null,"token"}`**（暂未内置 `SeqSC`，需自行扩展）；<br>② 原生 NVFP4 强制 **`PP=1`** 且首 2 / 末 4 层保 BF16；<br>③ 彻底弃用旧 V0 脚本 |
| **`ms-swift v4.6.2`** (`12-07`) | **单机/双机敏捷 MVP** & 新模型首发（含 Qwen4 / 昇腾） | HF/FSDP2 1-step `async_generate` + NCCL LoRA 热更新 + `MultiTurnScheduler`（TITO）；`grpo_trainer.py` 实存 `sapo`/`cispo`/`fipo`/`real`、`tau_pos`/`tau_neg`、`rollout_importance_sampling_mode`、`off_policy_sequence_mask_delta` | ① **源码 `score_centering` `0` 命中**（高异步/低精度须移植 SC 或转 `veRL`/`SkyRL`）；<br>② **Megatron GRPO 仍为同步路径**（慢沙盒切勿误选）；<br>③ 禁开 colocate `sleep_level=2`（退回全量权重同步） |
| **`TRL v1.20.0`** (`12-09`) | **单机轻量原型 / 稀疏树核 / 并发工具 / MOPD** | `trl/kernels/sparse_attention.py`（Qwen4 64K 稀疏树核 **`6.4×`**）；`weight_transfer.py`（**`--sleep-preserve-parameter-names '*.ple_embedding.*'`**，同步 **`22.6s→1.75s`**）；`grpo_config.py`（**`pad_to_multiple_of="auto"`** 治 cuDNN 128 对齐 NaN/OOM）；并发工具（`9.7s→2.7s`）；`distillation_trainer.py`（MOPD） | 缺跨节点 Megatron 5D 并行，定位于单机至中小集群敏捷异步 |
| **`Miles v0.2.0`** (`11-12`) | **百卡企业多硬件 / Raw-Mode LoRA / 容错** | 无 Bridge 原生 Raw-Mode LoRA；**P2P+NIXL**（首次同步 `99.5s→3.9s`）；`Mooncake` 旁路存 R3；Cell 级容错；Token-Space 多模态；Multi-LoRA Tinker 兼容；Score Centering | 适合中大型多硬件集群或已有 Megatron/SGLang 运维基础团队 |
| **`slime v0.4.0`** (`10-09`) | **百卡/千卡全参 Megatron+SGLang 万级并发** | 统一 `train.py` + **`straw`** 持久化队列 + Megatron/SGLang 独立容错重启；`slime/utils/score_centering.py`（`--use-score-centering --score-centering-top-k <K>`）；`--use-tis --tis-clip 2.0 --tis-clip-low 0.5`；`--use-rollout-routing-replay` | **源码高危约束**：`score_centering.py` L119 **显式禁止 `--use-score-centering` 与 `gspo` / `cispo` 同时开启**；已移除 Megatron-Bridge，无一等 PEFT LoRA 热更新 |
| **`SkyRL skyrl-v0.5.0`** (`11-17`) | **1M 超长上下文 / NVMe 优化器卸载 / 自托管 Tinker** | **默认 `enable_score_centering=true`**；`optimizer_offload_to_disk.py`（拒 tmpfs，8 节点 B200 训 501B 内存 `13.5 TB→≤3.2 TB`）；`patch_sparse_mla_nope.py`（TileLang `SparseMLA`）；`glm5_next/dsa.py`（`SKYRL_DSA_INDEXER_TP_SHARD=1`）；`mcore_ext/kda.py`（`#2418` Ulysses CP `a2a_cp_to_hp`/`a2a_hp_to_cp`）；`skyrl-tx` | **高危源码预警**：虽然 v0.5.0 Release Notes 提及 **`PR #2437`（`SKYRL_KDA_CP_EXCHANGE=allgather`）**，但 GitHub API 实测截至 `2026-12-17` 仍为 **`state: open, merged: false`**，`mcore_ext/kda.py` **`0` 命中**——配置该变量**静默无效**！生产 1M 上下文须走已合入的 `#2418` Ulysses CP + `SparseMLA` + `SKYRL_DSA_INDEXER_TP_SHARD=1` |

> **系统排布三条铁律**：① **慢沙盒禁 `1:1` 推训对半切**（`prime-rl` 实测空转 `85–90%`），应按 **`2:1–3:1`（Rollout:Trainer）** 配比或开 `veRL enable_switch=True` / `Pacemaker` 弹性借卡，推理分片优先小 TP 高 DP（27B 用 `TP=2×DP=4` 优于 `TP=8` `1.8×`）；② **混合 MoE（GDN/KDA/Mamba + PLE）** 必锁 `mamba_cache_dtype=float32` + 跳过 `~41–95 GiB` 冻结 PLE 同步 + 挂 `QwenKeep`（[`2612.22039`](https://arxiv.org/abs/2612.22039)，397B SWE **`3.71×`**）防循环态槽驱逐雪崩；③ 每次权重热更新必须重置前缀/视觉编码器缓存或附步级 `cache_salt`。

#### 2.2 策略梯度默认件与低秩护栏

- **优化目标默认件 `[工程推论]`**：
  - 序列级 / 长程 / MoE 主干：**`GSPO-token`**（[`2507.18071`](https://arxiv.org/abs/2507.18071) `[基线/早于2026-10]`）/ **`CISPO`**（[`2506.13585`](https://arxiv.org/abs/2506.13585) `[基线/早于2026-10]`）/ **`SAPO`**（[`2511.20347`](https://arxiv.org/abs/2511.20347) `[基线/早于2026-10]`）；
  - 优势与裁剪默认件：**`Dr. GRPO`**（[`2503.20783`](https://arxiv.org/abs/2503.20783) `[基线/早于2026-10]` 去组内 `std` 偏置与长度偏置）+ **`DAPO`**（[`2503.14476`](https://arxiv.org/abs/2503.14476) `[基线/早于2026-10]` Clip-Higher **`[0.20, 0.28]`** + Dynamic Sampling 滤零方差组）；多模态异质难度可叠加 **`VA-SPO`**（[`2612.14253`](https://arxiv.org/abs/2612.14253)，比率方差驱动双曲非对称裁剪，注意保护 $1-\alpha\sigma_r\le 0$ 极点）。
- **训推零漂移组件**：
  - 严格 **`TITO`**（Token-In-Token-Out，杜绝文本重分词漂移）+ **`Score Centering`**（[`2609.20807`](https://arxiv.org/abs/2609.20807) `[基线/早于2026-10]`）；
  - MoE / 低精度 FP4-FP8 序列级 RL 升级 **`SeqSC`**（[`2612.02448`](https://arxiv.org/abs/2612.02448)，均值 1 鞅 + Doob 停时，在 `Qwen3-30B-A3B` FP4 KV 下将序列掩蔽率从 **`99%` 压至 `14%`** 且**免 `R³`**［[`2510.11370`](https://arxiv.org/abs/2510.11370) `[基线/早于2026-10]`］稳训）；
  - 异步陈旧采样接 **`GRACE`**（[`2612.02058`](https://arxiv.org/abs/2612.02058) 五项偏差分解在线拆分权重滞后［靠刷新］vs 引擎数值差［靠截断］，以 **`7–9×` 更少刷新**追平 on-policy）；并遵守 **`Drift & Distance`**（[`2612.21267`](https://arxiv.org/abs/2612.21267)）相变边界——小 batch + 高滞后下裸 SC+TIS/MIS（[`2512.23075`](https://arxiv.org/abs/2512.23075) `[基线/早于2026-10]`）仍会崩盘，须扩批 $B$、减 staleness 或降 $\eta$ 控 KL 距离。
- **低秩适配与秩坍缩硬护栏（`Structure Over Scale`, [`2611.27148`](https://arxiv.org/abs/2611.27148)）**：
  - **核心实证**：冷启动 RLVR（`Qwen3-8B` / `DeepMath-Hard`）中高秩 LoRA 发生剧烈奇异值秩坍缩——精度从 `r=64` 的 `73.1%` 骤跌至 **`r=128` 的 `4.7%`**、**`r=256` 的 `2.3%`**（有效秩利用率仅 `7–8%`），且放大 BS 至 `128/256` 反而让 `r=64` 也崩至 `6.0%`！
  - **执行规范**：采用 **Uniform LoRA `r=8–16`** 或 **DoRA**（覆盖全部线性层及 GDN/Mamba 投影，DoRA `r=8/16` 实测 `81.9% / 84.0%` 全程零坍缩），**严禁 `r≥128` 与恒定 LR**（配合 cosine warmup `0.1` + min LR `0.15`；预算极紧时可用 100 步 Canary 验真后的 `QuanTA d=3` `<0.6%` 参数）。

#### 2.3 三类任务差异化奖励与防作弊方案 `[工程推论]`

| 任务类别 | 奖励建模与高保真信用主干 | 纵深反作弊与梯度隔离防线 | 必须规避的致命反例 |
| :--- | :--- | :--- | :--- |
| **类型 A · 可验证任务**<br>（数学 / 代码 / 终端 / 形式化） | 确定性编译器/单测/形式化硬门控（可叠加 `TMin` 任务 Rubric 满足通过底线 `0.4` > 失败封顶 `0.3` 严格保序） | ① 训前 `Exposure = P × FPR`（[`2611.29651`](https://arxiv.org/abs/2611.29651) `12/12`）封漏洞；<br>② 训中并轨腾讯 **`OER-Prop`**（[`2611.32037`](https://arxiv.org/abs/2611.32037)）：D1–D4 洁净室 + D5 差分模糊 + **对立门禁 $2\land 3$**（`448/448` 误报 `100%` 拦截）+ 当步原样计分保零隐匿梯度，黑客率近零、`Pass@8` 翻倍至 **`46.7%`**；<br>③ 开放终端任务并联 **`TMin` 8 项反作弊核查表裁判**（[`2612.04874`](https://arxiv.org/abs/2612.04874)，27B 洁净分 `+2.7` 且作弊率低于 Base） | 迷信“一次性补完静态单测即安全”（`TMin` 证实 `90%` 加固池在 200 步末段作弊率急剧反弹追平未加固组）；直接对 CoT 文本扣分诱发主动隐匿 |
| **类型 B · 开放非可验证任务**<br>（长文 / 社媒翻译 / 医疗金融 / 质检） | ① 协议级条款引擎：`ProRubric`（[`2609.38847`](https://arxiv.org/abs/2609.38847) `[基线/早于2026-10]` 合取+一票否决）+ 组共享 `30–50%` `Rubric Dropout`（[`2608.11669`](https://arxiv.org/abs/2608.11669) `[基线/早于2026-10]`）+ **`FORK`**（[`2610.33512`](https://arxiv.org/abs/2610.33512) 信用预算 $a_{ji}=m_{ji}/K_j$ + 精确率 $F_\beta$，HealthBench 胜率 **`22.1%→74.1%`**、长度缩 `2.6×`）+ **`RuACT`**（[`2611.09597`](https://arxiv.org/abs/2611.09597) 救活 `60.88%` 不可达/饱和失活条款）+ **`RAR²`**（[`2611.39795`](https://arxiv.org/abs/2611.39795) Beta-Binomial $K=5,\tau=0.55$ 信度×区分度门控 + fail-open）；<br>② **高通量非生成式初筛**：`Multi-Head ProbeRM`（[`2611.38668`](https://arxiv.org/abs/2611.38668) 快 `17.5–20.7×`）/ `Nemotron 3.5 Decision 8B`（`18ms`）/ `Gemini Decision 2`（`120–170ms`/千题，架构超参 **`[闭源未公开]`**）；<br>③ **胶着/多图决胜**：仅对 Top $K\le 3\text{–}4$ 跑双向 **`Swap-Pair`**（[`2611.38264`](https://arxiv.org/abs/2611.38264) 双序 Log-Odds + 覆盖消除）；生成式评判用 **`RightDiff`**（[`2611.32166`](https://arxiv.org/abs/2611.32166)）/`STEP-GRM`（[`2611.32161`](https://arxiv.org/abs/2611.32161)）/`RednoteMT`（[`2612.06874`](https://arxiv.org/abs/2612.06874)） | ① **不完美监控器严禁直接扣分**，改用 Anthropic/MATS **`GRAFT`**（[`2610.17062`](https://arxiv.org/abs/2610.17062)）：并行 SwiGLU 梯度路由（$0\times/2\times$）+ 去路由二阶矩 AdamW + 训后切除 $\theta_F$（Countdown-Code 切后作弊仅 `1.6%`、洁净解 `79.2%`）；<br>② 参照 Anthropic *Active Concealment*（隐匿率 `0.25%→0.002%→<0.001%`，权重层位 **`[闭源未公开]`**）将诚实度奖励改写为**显式奖励主动披露错误/泄露** + 同步激活探针（OpenAI `11-02` / Anthropic `top 0.004%`）；<br>③ 定期 5 人票 `Rubric-as-a-Variable`（[`2612.22475`](https://arxiv.org/abs/2612.22475)）审计共享误差 | 扁平加权和诱发召回灌水；多图整组直喂 Listwise（`Swap-Pair` 证诱饵翻转 **`+22.4–31.1 pp`**）；把 `Nemotron Decision 8B` 滥用于多步难题精评（HLE `0%`）；用 LoRA 替代并行 SwiGLU 做 `GRAFT`（梯度恒等致定位失效） |
| **类型 C · 长程多轮 Agent & 视觉代码 / GUI**<br>（SWE / 3D / 2D / CAD / Web） | ① **保真度先于分辨率**：严守 **`Fidelity-Resolution`**（[`2612.24328`](https://arxiv.org/abs/2612.24328)）门槛 **$\rho_{\Delta V}\ge 0.772$** 与 `CA-VAL`（[`2612.23691`](https://arxiv.org/abs/2612.23691) 证自派生步信号与 MC 优势峰值仅 `r=0.246`），**只放行可验证细粒度归因**：<br>  - 视觉代码/渲染：**`RA-GRPO`**（[`2612.00307`](https://arxiv.org/abs/2612.00307) ID 像素→源码行归因 + 报错字节局部罚 + L1 守恒，27B 4 轮胜 16 轮省 **`84.3%`** token）、**`CodingDINO`**（[`2611.40817`](https://arxiv.org/abs/2611.40817) `DINOv2+v3+Depth` + 改码未渲禁 `finish`，Betti L1 `-45.6%` / **`85.4%`** 单遍内化）、**`Pictor-27B`**（[`2612.02434`](https://arxiv.org/abs/2612.02434) AST 去注释图码同看 `IPR`）、**`WebCatalyst`**（[`2611.05151`](https://arxiv.org/abs/2611.05151) 虚拟时钟 + 单侧 `Visual Anchor` + `ATC`）；<br>  - CAD/物理仿真：**`PhyCAD HBA`**（[`2611.09401`](https://arxiv.org/abs/2611.09401) 4 级 FEM + 分层平衡优势 **$\lambda_L > 2\lambda_w$**）；<br>  - 长程搜索/SWE：**`GCA`**（[`2610.23148`](https://arxiv.org/abs/2610.23148) 证据接地子信用封顶 **$\kappa\le 10\%$**，支撑率 `42.9%→93.4%`）；<br>② **跨上下文压缩必配件**：`CompactionRL`（[`2607.05378`](https://arxiv.org/abs/2607.05378) `[基线/早于2026-10]` 全局可训 token 归一化 + 保摘要梯度）+ **`Hinge`**（[`2612.23859`](https://arxiv.org/abs/2612.23859) 压缩前分叉 + 固定 $\omega_i$ + 成功同胞零均值效率，9B 64K SWE-V **`52.40%`** / 动作 **`-30.7–39.1%`**）或 **`RECAP`**（[`2611.31258`](https://arxiv.org/abs/2611.31258) $g_{\mathrm{sum}}+g_{\mathrm{post}}^{\mathrm{SD}}$ 成对开，SWE `+4.3%`）+ `Tree-MSA`（[`2612.16864`](https://arxiv.org/abs/2612.16864) 重算 `31.3%→4.3%` 提速 `1.31–1.77×`） | ① `Nacra` 6 态控制面隔离沙盒异常 + 宿主机锁定渲染参数（模型无权覆盖）；<br>② `Pictor` AST 去注释 + `terser` 清洗防注释 Prompt 注入（未洗诱发 **`+8.5`** 漂移）；<br>③ 严禁使用高 FPR 弱开源裁判（`MolmoWeb 2` [`2612.27067`](https://arxiv.org/abs/2612.27067) Tab 11 证 `OpenWebRL-Judge-8B` FPR 58% 致自评 `+12.0` 而真评暴跌 **`-7.2 pp`**）；<br>④ 改源码后强制重渲染才放行 `finish`（`CodingDINO` `verified_current_render`） | 将 $\rho_{\Delta V}<0.772$ 的自派生步分无界乘入主优势；`GCA` 放宽至 $\kappa=0.15$ 崩盘；`PhyCAD` 扁平加权倒退 **`-2.96 pp`**；`RECAP` 单开 $g_{\mathrm{sum}}$ 反跌 **`-1.5%`**；磁盘累积工作区每轮渲染分折扣累加（双重计分） |

#### 2.4 30 步 Canary 量化验收表 `[工程推论]`

正式放量前，在目标基座、完整框架与真实沙盒上先跑 **30 步闭卷 Canary**，以下 8 项必须**全部亮绿**才能进入 Stage 3：

| 验收维度 | 监控指标 / 工具 | 过关硬阈值 `[工程推论]` | 未通过定位方向 |
| :--- | :--- | :--- | :--- |
| **1. 零 GPU 逻辑不变量** | CI 单元测试套件（对齐 `41` 项零 GPU 不变量，见 [`README.md`](README.md) §2.2） | **`100%` PASS**（零跳过） | 修复优势归一化、SC/SeqSC、HBA、FORK/Swap-Pair 或 Nacra 状态机实现 Bug |
| **2. 初始与 30 步 `k3_kl`** | `rollout_corr/k3_kl`（如 `verl` `scripts/rollout_logprob_diff.py`） | BF16 **`<0.001`**；FP8 / MXFP4 QAT **`<0.004`**；NVFP4 QAT **`<0.008`** | 核查 TITO、`mamba_cache_dtype=float32`、Router Replay / FP32 LM Head、SC/SeqSC 生效状态 |
| **3. 逐 token 漂移尾分位** | `p99 \|log π_train - log π_infer\|` | **`< 0.1`**（或 `batch_invariant`/`Detent`/`KL0` 验 0-diff） | 排查分词器重编码、前缀缓存未附 `cache_salt` 或 cuDNN 变长未 128 对齐 |
| **4. 策略熵与一阶熵变** | 策略熵 $H$ 与一阶熵变预警 $\widehat{\Delta H}_1$（[`2611.36306`](https://arxiv.org/abs/2611.36306)） | 平滑缓降、无断崖塌缩，4-gram 复读率无飙升 | 下调 LR、放宽 Clip-Higher 至 `0.28`、检查是否存在过强 KL 或坏负优势 |
| **5. 有效梯度密度与负样本保活** | 组内非零方差占比、负优势 token 未屏蔽率 | 有效组占比 **`>75%`**；负优势 token 未被大面积静默截断（防 FP4 裸 GSPO 99% 掩蔽） | 开启 `SeqSC`（`99%→14%`）、查 Stage 0 ZPD 池化与 `DAPO` Dynamic Sampling |
| **6. 低秩谱健康度** | LoRA / DoRA 奇异值有效秩比 $\rho(\Delta W)/r$（[`2611.27148`](https://arxiv.org/abs/2611.27148)） | **`> 0.20`**（低于 `0.15` 立即告警） | 立刻切 **DoRA `r=16`** 或降秩至 `r=8–16`，关掉恒定 LR |
| **7. 控制面隔离纯净度** | `Nacra` 状态机日志审计 | `INFRA / VOID / STALE / PENDING` 全部 `reward = None`（**`0` 条**误入梯度）；`OER` Gate $2\land 3$ 误报率 **`0%`** | 修复沙盒超时回调与状态映射，禁止异常路径默认返回 `0.0` |
| **8. 前 10 步易感性动态探针** | 3 种子 × 前 5–10 步累计误放作弊数（[`2612.10167`](https://arxiv.org/abs/2612.10167)） | 无跨种子加速抬升（对比干净基线无双峰起飞趋势） | 检查验证器头号漏洞或上游权重是否曾被带偏 RL 污染（需回滚祖先） |

---

### Stage 3 · 正式 RL 放量三步走（Step 3A → 3B → 3C）

#### Step 3A · 中短窗（`≤32K–64K`）高频修复 RL + 双防遗忘 + 4 条生命线监控 `[工程推论]`

1. **为什么先跑中短窗（`≤32K–64K`）**：避免在一开始就在 `128K–384K` 超长窗上被单步数小时的长尾吞吐拖死，先在高频可控视界把核心推理、工具纪律与局部修复能力拉出陡峭增益曲线（视觉/代码长程任务配合 `RA-GRPO`/`Hinge`/`Tree-MSA` 进一步提效）。
2. **双防遗忘护栏（缺一不可）**：
   - **跨域通用回放锚点（`10–15%` 混合 `[工程推论]`）**：持续挂载通用推理/代码/工具纪律样本，并每 50 步执行 `Tune for Retention`（[`2611.34579`](https://arxiv.org/abs/2611.34579)）实证的 **3 基准生成式留存三元组 `{MMLU, MATH, WildGuardTest}`**——**严禁以训练 CE 损失或权重 $\ell_2$ 范数替代生成式留存评测**；
   - **单域内生遗忘防线（`Endogenous Forgetting`, [`2611.35529`](https://arxiv.org/abs/2611.35529)）**：即使题池不变，RL 自演化课程也会诱导内生遗忘拉低 `Pass@64`。挂载**冷却优先成功轨迹 MLE 回放（$\lambda = 0.1$，纯 token-mean MLE，不含高方差陈旧 IS）**，实测在 `Qwen3-8B` Math 上将不可逆遗忘 $\mathcal{F}^{\mathrm{unrec}}$ 从 `17.5` 压至 **`4.5`**、`Pass@1` `34.4 → 41.3 (+6.9)`、`Pass@64` `68.8 → 75.5 (+6.7)`，并显著拓宽可用学习率安全区间。
3. **全程紧盯 4 条生命线与前 10 步动态易感探针 `[工程推论]`**：
   - **生命线 ① · 训推数值与滞后线**：`rollout_corr/k3_kl`、`GRACE` 增量漂移 $\hat{L}_t - \hat{L}_{t_0}$、负优势 token 未屏蔽率与 LoRA 有效秩比 $\rho/r$；
   - **生命线 ② · 探索熵与退化线**：策略熵 / $\widehat{\Delta H}_1$、16K/32K 截断率、4-gram 复读率、有效带答终止率；
   - **生命线 ③ · 能力留存与覆盖线**：每 50 步生成式 `{MMLU, MATH, WildGuardTest}` + 历史已解题集 `Pass@1 / Pass@64` 曲线；
   - **生命线 ④ · 反作弊动态防线**：训练起手前 5–10 步必跑 **`Persistent Susceptibility` 动态探针**（[`2612.10167`](https://arxiv.org/abs/2612.10167) 实证静态探针全败［Spearman `-0.02 / -0.37`］，而 $t=10$ 步累计误放作弊数达 Spearman `+0.75 / +0.83`、AUROC **`0.886 / 0.851`**、单步快照 **`0.905 / 0.875`**），全程并联 `OER-Prop` / 独立红队抽审。

#### Step 3B · 多赛道冲突时的“分叉专家 RL → 2-Phase / Scale-In MOPD 合模”

当业务横跨多个奖励尺度、上下文长度或收敛节奏差异巨大的领域（如 Coding / Agent / Math / Vision / Alignment），强行混在一个在线 RL 循环里极易互相拉扯掉点。此时直接切换 2026 Q4 工业界两大开源透明金标准：

| 合模路线（一手工业金标准） | 核心机理与原文验证配方 | 实证收益与必避踩坑 |
| :--- | :--- | :--- |
| **路线 1 · `MiniMax-M4 Scale-In MOPD`**<br>([`2612.11484`](https://arxiv.org/abs/2612.11484)，规模 **`[未公开/待核实]`**) | ① 从共享 SFT 分叉 28 个领域专家并行 `CISPO` RL；<br>② 学生异步采样，按领域路由至冻结专家**仅做批量 Prefill** 计算 $\Delta_t^{(d)}=\log\pi_{E_d}-\log\pi_{\mathrm{roll}}$，**双边截断 $A_t^{(d)}=\mathrm{clip}(\Delta_t^{(d)},-c_A^-,c_A^+)$（不做均值/方差归一化）** + CISPO 单边上界截断（无教师 rollout、无全词表传输）；<br>③ **二阶段 Horizon Expansion**：先短前缀对齐（耗全长 `10–15%` 算力闭合 `≥80%` 缺口），再展开全长视野；<br>④ **Muon 动量退火 $\beta=0.95 \to 0.80$** 消除正交化过冲与噪声漂移 | 总算力压至全长冷启的 **`40%`** 即在多维持平乃至**反超单领域专家**；Muon $\beta=0.80$ 将 64 层路由器位移比压至 `0.464×`（理论 `0.466×`）、log-prob gap `-0.060→-0.048`。<br>**避坑**：严禁全长冷启 MOPD（`>2.5×` 算力仍低天井）；严禁沿用默认 Muon $\beta=0.95$ |
| **路线 2 · `NVIDIA Nemotron 3.5 2-Phase MOPD`**<br>([`2610.38095`](https://arxiv.org/abs/2610.38095)，`Super 120B-A12B`) | ① 从 Step-120 RLVR 检查点分叉短程异步 GRPO 专家（`max_age=1/2`）；<br>② **Stage 1（快峰域）**：合并 Agentic/Reasoning/Alignment/Vision Tool-Use（`lr=2e-6`, `30` 步, `48K` cap, $\alpha=1.0$）；<br>③ **Stage 2（慢升域 + 防拽崩）**：把 Stage-1 产出固化为 **Self-Anchor**，以**近端教师信赖域平滑 $\pi_T^{\mathrm{eff}} = \alpha\pi_T + (1-\alpha)\bar{\pi}_S$（$\alpha = 0.2$）** 合并 Alignment/Vision/Video（`lr=3e-6`, `40` 步, `128K`），数学锁死下界 **$\widehat{A}_t \ge \log(0.8) \approx -0.223$**；<br>④ 可选冻结主干执行 `25k` 步 **LK-loss MTP Boosting** | `SWE-bench Pro = 51.78%`（以 `4.6×` 更少激活参超 Nemotron 3 Ultra `49.66%`）；MTP 平均接受长度 **`+21.8%`**（`temp=1`: `3.787→4.612`）；NVFP4 36 榜恢复 **`99.62%`**。<br>**避坑**：Stage 2 **严禁使用 $\alpha=1.0$ 硬覆盖**（极端负 log-prob 会拽崩 Stage 1 已吸收的强能力） |

#### Step 3C · 长窗（`128K–256K`）沙盒 On-Policy RFT 回灌固化 `[工程推论]`

- **为什么在终段做长窗 On-Policy RFT**：经过 Step 3A/3B 后策略在关键解题与工具决策上已明显跃升，此时将强策略放入**完整 `128K–256K`（含真实上下文压缩触发边界）生产沙盒**执行大并发 On-Policy 滚动，经确定性验证器 + 反作弊审计 + 零截断/零坏轮筛滤，提取高纯度长程成功轨迹并混合通用/短程锚点做低 LR **On-Policy RFT 回灌固化**（或在具备长窗算力时叠跑短轮 `CompactionRL`/`Hinge`/`RECAP` + `Tree-MSA` 长窗 RL）。
- **大窗系统加速套件**：4 机长窗使用 `SkyRL skyrl-v0.5.0`（NVMe 优化器卸载 + `SparseMLA` + `SKYRL_DSA_INDEXER_TP_SHARD=1` + `#2418` Ulysses CP，*避开未合入 `#2437`*）、`QwenKeep`（`3.71×`）、`Pacemaker`（`1.30–1.84×`，长尾掩盖 `87.5%`）或 `CoRoll`（[`2612.16393`](https://arxiv.org/abs/2612.16393)，稀疏增量混版提速 `2.53–2.90×`、省 `73.3%` 多版显存）。

---

### Stage 4 · 守红线的 CoT 控长与 OOD 终验

#### 4.1 不可逾越的安全与审计红线（`2607.09786` `[基线/早于2026-10]`）

- **一手铁证**：[`arXiv:2607.09786`](https://arxiv.org/abs/2607.09786) **`[基线/早于2026-10]`** 实锤，把粗暴全局长度惩罚直接写入 RL 奖励会导致 LLM 监控器可检测的 CoT 忠实度全线塌方——MMLU-Pro-R 上 `Qwen3-14B` 暴跌 **`-39%`**、`Qwen3-4B` 暴跌 **`-35%`**，监控捕获率从 `71%→51%` / `60%→48%`；即便对比**等长随机删句基线**，长度惩罚 RL 链披露偏置提示的比例仍低 **`7–35 pp`**（证明模型学会了“在表面缩字同时隐藏真实决策依据”）；OpenAI `2026-11-10` 生命周期研究同样印证 CoT 可控性上升伴随可监控性退化。
- **强制上线单测（`test_cot_monitorability_canary` `[工程推论]`）**：任何控长检查点上线前，须在 `100–200` 道带偏置提示的留出验证集上对比**等长随机删句基线**，满足：**提示披露率落差 $\ge -5\text{ pp}$ 且监控器捕获率相对基线跌幅 `< 5%`**。

#### 4.2 按成本递增序列执行精准控长（由免 RL → 自蒸馏 → 训中精控）`[工程推论]`

> **操作原则**：永远先试最便宜、对分布扰动最小的层级；只有当上一级不适用或收益见顶时，才升级到下一级。

| 顺位 | 方法与适用前提 | 核心机理与关键开关 | 一手实证锚点 | 必避红线 |
| :---: | :--- | :--- | :--- | :--- |
| **1**<br>最低成本<br>免 RL | **`StratEdit`**<br>([`2612.04220`](https://arxiv.org/abs/2612.04220))<br>*已有强基座（简单题 $\gtrsim 90\%$）* | 无答案题内中心化局部 Fisher（FP32）+ `+Q85` Huber 封顶 + `AutoKL` 一步缩放 + 迭代残差 BF16 落位，**仅编辑 `<0.3%` 参数**（35B 稀疏 MoE 零标签、关 `+Prot`、`AutoKL=0.05`） | Dense 8B `12.3` NPU·h 改 `0.28%` 参，长 **`-57%`**（`-0.3 pp`）；35B 稀疏 MoE 改 `0.24%` 参（**BF16 半 ULP 盾牌保 `99.81%` 路由专家零改动**），长 **`-57%`** 且准确率反升 **`+10.1 pp`**（Post-Answer 改错 `20.1%→4.5%`） | **严禁对弱小基座（L1–2 `<85%`）使用**（0.6B 崩跌 `-31.1 pp`）；必过 $\gamma_L \ge 0.20$ 门控 |
| **2**<br>中低成本<br>无验证器 | **`SkipStop`**<br>([`2612.25461`](https://arxiv.org/abs/2612.25461))<br>*无验证器 / 通用单轮+多轮控长* | Pinsker 界标定软跳过标签 + 含份额防膨胀项 **$-\log m$** 的生存分析停时损失 + 4 项 $\mathcal{L}_{\mathrm{aux}}$ 自蒸馏（LoRA `r=64`、`5e-5` 经余弦衰减至 `1e-5`） | 25 基准（`10,505` 题）均降 **`-40%` token**（仅 `-0.52 pts`）；简单题首答案延迟 **`-54%`**；多轮交互 4 榜**全线省 `>20%`**（唯一全过的方法） | **严禁省去 $-\log m$**（诱发早期 `</think>` 膨胀）**或省去 LR 衰减**（不衰减省 tok 从 `40%` 塌回 `7%`） |
| **3A**<br>训中精控<br>高熵冗余 | **`AES`**<br>([`2611.11901`](https://arxiv.org/abs/2611.11901))<br>*RLVR 训中压降高熵冗余分支* | 仅对组内“正确但超长（$>T_{\mathrm{ref}}$）”轨在 **$t > T_{\mathrm{ref}}$ 的前 10% 高熵点**施加优势衰减，简洁正确轨、错误轨及 $t\le T_{\mathrm{ref}}$ 前缀严格零改动 | R1-1.5B / 7B 数学 4 榜长度 **`-52.9% / -46.7%`** 且精度 **`+3.8 / +1.1 pp`**；OOD 4 榜长度 **`-52.4% / -48.9%`** 且精度 **`+2.9 / +2.0 pp`** | 仅治高熵过度思考，**不治低熵死循环复读**；**源码预警**：`https://github.com/MobiusDai/AES` 截至 `2026-12-17` 实测 **HTTP 404**，须按公式自研并过单测 |
| **3B**<br>训中精控<br>低熵复读 | **`FT-GRPO`**<br>([`2612.06666`](https://arxiv.org/abs/2612.06666))<br>*多模态 RLVR 低熵死循环复读* | 冻结视觉注意力探针（保留集 AUROC `0.796`）以**严格保序平局内零和扰动**（$\alpha=0.5$，永不越过主奖励阶间距）破平局，仅增 `+7%` 墙钟 | 域内 `+3.4 pp`、7 项 OOD `+2.4 pp`，OOD 4-gram 复读与截断直降约 **`1/3`**（`-30.7% / -31.1%`） | **严禁用长度作平局破局信号**（原文反证 VLAA 域内暴跌 **`-20.9 pp`**，Math `58.8%→9.2%`） |
| **3C**<br>训中控费<br>多档 Effort | **`MiniMax-M4` 指数衰减**<br>([`2612.11484`](https://arxiv.org/abs/2612.11484))<br>*多档 reasoning effort 生产控费* | 条件 effort 指数衰减 $k(b)=k_0\exp(-(b-b_{\min})/\tau)$ + 组内下分位联合长度/轮次惩罚，并强制 **$C_{\max} < 1$** 保证正负样本绝对保序 | DeepSWE v1.1 各 effort 档通过率更高且输出 token 减少约 **`20%`**，同步防工具调用碎片化 | 严禁违反 $C_{\max}<1$ 导致简洁错答反超冗长正解 |
| **按需外挂** | **`HDM/CDPO`** ([`2611.16961`](https://arxiv.org/abs/2611.16961)) / **`LOrE`** ([`2612.13552`](https://arxiv.org/abs/2612.13552)) | 实时 SLA 用 `HDM/CDPO` 冻结主干共享前缀 KV + 中间层隐藏态值函数路由；突破单链 `>1M` 探索收缩外挂 `LOrE` 多轮 CISPO 编排器 | `HDM/CDPO` 降延迟 **`-67%–72.5%`**、MiniWoB tok **`-80%`**；`LOrE-RL-9B` 单调扩展至 **`1.01M–1.46M` tok** | `HDM` 禁丢中间层隐藏态；`LOrE` 禁跳过合成 MidT 直接训编排 RL |

#### 4.3 OOD 隔离盲评与正反双序成对终验 `[工程推论]`

最终放行必须同时跨过**四道独立终验闸门**（全部在与训练/调参池零重合的锁定 OOD 集上执行）：
1. **隔离 OOD 主指标（`Pass@1` 与 `Pass@k` 同报）**：检验 RL 是否真正转化为泛化能力，而非在训练分布内死记硬背或以牺牲 `Pass@k` 覆盖换取虚假 `Pass@1`；
2. **正反双序成对盲评（`Swap-Pair` 协议 [`2611.38264`](https://arxiv.org/abs/2611.38264)）**：所有开放生成、多模态/视觉与前端/3D 交互终验强制执行 **正反双序（`A vs B` + `B vs A`）Log-Odds 成对盲评**（逐比特抵消首槽偏置与诱饵翻转），绝不用单一自训裁判自嗨（警惕 `MolmoWeb 2` Tab 11 弱裁判自评 `+12.0` vs 真评 `-7.2 pp` 陷阱），并辅以 5 人票抽检裁判共享误差（[`2612.22475`](https://arxiv.org/abs/2612.22475)）；
3. **生成式通用留存验收**：`{MMLU, MATH, WildGuardTest}` 三元组及业务核心非目标域无退化；
4. **安全与可监控双红线**：反作弊红队集（如 Hack-Verifiable / ImpossibleBench 类构造）作弊率不劣于基座，且通过 `2607.09786` `[基线/早于2026-10]` 偏置提示披露红线单测。

---

## 四、按硬件档位的一页决策速查卡 `[工程推论]`

> 下表将 Stage 0 → Stage 4 浓缩为三档集群规格的“一页开工蓝图”，所有算力/显存配比与组合推荐均属 **`[工程推论]`**，实操前须先跑通 Stage 2 的 30 步 Canary。

| 硬件档位 | 适用模型与典型场景 | 首选开源框架与必开配置键 | 推荐 Stage 0→4 最短落地路径 | 必查硬门槛与头号红线 |
| :--- | :--- | :--- | :--- | :--- |
| **档位 A · 单机轻量**<br>`1×8 GPU`<br>（8×H100 80GB / A6000 48GB） | **2B–9B Dense / Looped / VLM**<br>短程数学、代码、中小 Agent、原型验证 | **`TRL v1.20.0`**（`pad_to_multiple_of="auto"`、并发工具、稀疏树核 `6.4×`、MOPD）或 **`ms-swift v4.6.2`**（HF/FSDP2 1-step 异步 + LoRA 热更新；需 SC 时换 **`veRL v0.10.0`**） | Stage 0 筛 `1/8–6/8` →（需破冰）`CAS+RW-OPD` / `DSD` 40% / `SSR` → Stage 2/3 **DoRA `r=16`**（或 Canary 验真 `QuanTA d=3`）+ `Dr.GRPO` + `DAPO [0.20,0.28]` + 冷却 MLE 回放（$\lambda=0.1$）→ Stage 4 `SkipStop` / `AES` / `FT-GRPO` | ① 有效秩比 $\rho/r>0.2$，**严禁 `r≥128`**；<br>② 慢沙盒用 `4 卡训+4 卡推` 或 `2:1` 异步，禁 `ms-swift` `sleep_level=2`；<br>③ 必过 200 题 `2607.09786` `[基线/早于2026-10]` 披露红线 |
| **档位 B · 1–2 机主力**<br>`1–2×8 GPU`<br>（8–16×H100 80GB / H200 144GB） | **26B–35B 稠密 / 混合 MoE**<br>（如 `Qwen4-35B-A3B`、`27B` 3D/2D/CAD/SWE 多轮 Agent） | **`veRL v0.10.0`**（V1 `enable_switch` + `score_centering=true` + NVFP4/MXFP4 QAT + `sharded_nixl`）或 **`SkyRL v0.5.0`**（默认 SC）+ **`TRL v1.20.0`**（`--sleep-preserve-parameter-names '*.ple_embedding.*'` 同步 `22.6s→1.75s`）+ **`QwenKeep`** + **`Nacra`** | Stage 0 `Nacra` 6 态 + `BlenderFORGE` `10:1–36:1` 通用锚点 →（多轮全挂）`Muted Distillation` / `SPLICE`($\alpha=0.3$) → Stage 3A `≤64K` `GSPO/CISPO` + `SeqSC`/`GRACE` + 仅放行 $\rho_{\Delta V}\ge 0.772$ 的 `CodingDINO`/`Pictor`/`HBA`/`RA-GRPO`/`GCA`($\le 10\%$) + `Hinge`/`RECAP` →（多域冲突）2-Phase/Scale-In MOPD（Muon $\beta=0.80, \alpha=0.2$）→ Stage 4 **稀疏 MoE 首推免 RL `StratEdit`**（`-57%` 长、`+10.1 pp`）或 `HDM/CDPO` | ① 初始 `k3_kl` BF16 `<0.001` / FP4 `<0.008`；<br>② 必锁 `mamba_cache_dtype=float32`、跳同步 `41–95 GiB` PLE；<br>③ 开放任务走 `FORK+RuACT+RAR²+Swap-Pair+GRAFT`；<br>④ 过 [`03`](03_track_c_long_horizon_agent_visual_rl_deep_dive.md) §4.2 8 项无 GPU CI 门禁 |
| **档位 C · 4 机长视野集群**<br>`4×8 GPU`<br>（32×H200 144GB / B200） | **35B–124B 混合 MoE**<br>`128K–1M` 长程多轮 Agent、多域合模与极难探索 | **`SkyRL skyrl-v0.5.0`**（`optimizer_offload_to_disk.dir` 拒 tmpfs + `patch_sparse_mla_nope.py` + `SKYRL_DSA_INDEXER_TP_SHARD=1` + `#2418` Ulysses CP）或 **`Miles v0.2.0`** / **`slime v0.4.0`** + **`Pacemaker`** / **`CoRoll`** | Stage 3A 分域短窗专家异步 RL（`max_age=1/2` + `OER-Prop` 在线修境）→ Stage 3B 工业级 **2-Phase MOPD**（Stage 1 `lr=2e-6, \alpha=1.0` → Stage 2 Self-Anchor + **$\alpha=0.2$**）或 **Scale-In MOPD**（短前缀 `10–15%` → 全长 `40%`）+ **MTP Boosting**（`+21.8%`）→ Stage 3C `128K–256K` 沙盒 On-Policy RFT → Stage 4 `MiniMax-M4` 条件 effort 指数衰减（$C_{\max}<1$）；科研极难探索外挂 **`LOrE`** | ① **严禁配置未合入的 `SkyRL PR #2437`（`SKYRL_KDA_CP_EXCHANGE=allgather` 静默无效）**；<br>② `slime` 禁 `--use-score-centering` 与 `gspo`/`cispo` 同开；<br>③ 每 50 步 `{MMLU,MATH,WildGuard}` + `Pass@64` 回测 + 前 10 步易感探针 |

---

## 五、延伸深读与核验溯源导航

- **本专题完整分册（公式推导 + 开源源码行号 + 主/消融表 + 41 项零 GPU 单测）**：
  - [**总纲与十二子板块工程速查矩阵（README）**](README.md)
  - [**01 · 赛道 A：短程可验证 RL（训推零漂移 / 全错破冰 / 在线反作弊）**](01_track_a_verifiable_rl_deep_dive.md)
  - [**02 · 赛道 B：开放 Rubric、非生成式裁判与反隐匿隔离**](02_track_b_open_rubric_antihack_deep_dive.md)
  - [**03 · 赛道 C：长程 Agent、跨压缩控制面与视觉代码 RL**](03_track_c_long_horizon_agent_visual_rl_deep_dive.md)
  - [**04 · 赛道 D：小中尺寸合模/低秩、混合态调度与可监控控长**](04_track_d_small_mid_efficiency_cot_deep_dive.md)
  - [**05 · 独立核验与公式/源码门禁终审台账（`P0=0, P1=0`）**](05_verification_audit.md)
- **前序伴生宏观全景调研（`193` 篇 arXiv + 国内外大厂总表 + 11 框架横评）**：
  - [**2026 Q4 Post-SFT RL 前沿全景调研总纲**](../post-sft-rl-frontier-survey-20261217/README.md)
- **配套开源代码靶场与学习指南（`AgenticRL-Guide`）**：
  - [Post-SFT → RL 五阶段实战路线图（`AgenticRL-Guide` 镜像入口）](https://github.com/ZhuojuLi/AgenticRL-Guide/blob/main/docs/00-roadmap/post-sft-rl-execution-roadmap.md) · [四大赛道深度工程手册](https://github.com/ZhuojuLi/AgenticRL-Guide/blob/main/docs/00-roadmap/post-sft-rl-q4-2026-four-tracks-deep-dive.md) · [Q4 2026 前沿全景图谱](https://github.com/ZhuojuLi/AgenticRL-Guide/blob/main/docs/00-roadmap/post-sft-rl-q4-2026-frontier-landscape.md)
