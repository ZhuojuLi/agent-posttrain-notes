# 赛道 D 深度专题调研：小中尺寸模型提效（2B–35B / 紧凑 MoE / 低秩 RL / MOPD / 混合注意与 CoT 控长）

> **文档日期**：2026-12-17  
> **定位**：面向 2B–35B（含紧凑混合 MoE 与 Looped Transformer）后训练工程团队的一手论文公式、架构/调度机制伪代码、主实验与消融表及 1–4 机实战配方深拆。  
> **证据纪律（遵循 `GEMINI.md` Facts ≠ Hypotheses）**：
> - **已验证一手事实**：本文所有数学公式、超参、实验分母、消融指标、仓库路径与配置键均直接核验自 arXiv HTML 原文（LaTeX MathML `alttext`）、GitHub Release/源码与官方 HuggingFace `config.json` / 官方技术博客。
> - **时间边界标注**：所有发表日期早于 `2026-10-01` 的前置基线/算法/红线（如 `CISPO`、`DAPO`、`Dr. GRPO`、`Score Centering`、CoT 长度惩罚可监控性红线 `2607.09786`）均显式标注 **`[基线/早于2026-10]`**。
> - **工程推论隔离**：所有面向 2B–35B / 1–4 机集群的选型矩阵、算力账本、最小单测不变量均显式标注 **`[工程推论]`**；闭源/未公开细节统一标注 **`[未公开/待核实]`**，绝不编造。

---

## 全局技术谱系与三板块协同图谱

2026 年 Q4 小中尺寸模型后训练的核心范式已从“盲目放大单次 GRPO 算力 + 粗暴长度惩罚”切换为**三维协同提效**：① **D1 能力压缩与防遗忘**（多专家合模 MOPD、小模型奖励加权桥接 RW-OPD、结构化低秩 DoRA/QuanTA 防秩坍缩、Fisher 移植 Grafting 与内生遗忘回放）；② **D2 混合态长视野引擎**（针对 GDN/Mamba/MLA/PLE 混合架构的双预算工作集调度 QwenKeep、进度闭环协编 Pacemaker、稀疏 BF16 混版批处理 CoRoll 及 SkyRL v0.5.0 / TRL v1.20.0 生产内核）；③ **D3 可监控红线下的精准控长与潜空间深度复用**（无 RL 0.3% 权重编辑 StratEdit、无验证器生存停时自蒸馏 SkipStop、高熵节流 AES、平局视觉注意探针 FT-GRPO、值函数双模路由 HDM/CDPO、外置探索编排器 LOrE 与 Looped Transformer 潜空间循环）。

```mermaid
flowchart LR
    subgraph D1["板块 D1 · 能力压缩与低秩防坍缩"]
        M4["MiniMax-M4 MOPD (2612.11484)\nCISPO + Muon beta=0.80"]
        NEM["Nemotron 3.5 (2610.38095)\n2-Phase MOPD + MTP +21.8%"]
        NB["Nanbeige4.3-3B (2612.22025)\nLooped 22Lx2 + RW-OPD"]
        SOS["Structure Over Scale (2611.27148)\nr=128 秩坍缩 / DoRA / QuanTA"]
        RET["Grafting / Tune-Ret / Endog\n2610.05872 / 2611.34579 / 2611.35529"]
    end

    subgraph D2["板块 D2 · 混合态与紧凑集群异步调度"]
        QK["QwenKeep (2612.22039)\nKV + 循环态双预算 3.71x"]
        PM["Pacemaker (2611.37166)\nGroups/s L1-L3 闭环 1.84x"]
        CR["CoRoll (2612.16393)\n锚链稀疏 BF16 混版 2.90x"]
        SYS["SkyRL v0.5.0 / TRL v1.20.0\nNVMe 卸载 / 1M CP / 6.4x 稀疏树核"]
    end

    subgraph D3["板块 D3 · 守住 CoT 可监控红线的控长与循环"]
        RED["CoT 红线 [基线/早于2026-10]\n(2607.09786) 忠实度 -35~39%"]
        SE["StratEdit (2612.04220)\n0.3% 权重编辑 -57% 长 / MoE +10.1pp"]
        SS["SkipStop (2612.25461)\n无验证器生存自蒸馏 -40% tok"]
        AF["AES / FT-GRPO (2611.11901 / 2612.06666)\n后缀高熵节流 / 视觉探针破环"]
        HL["HDM-CDPO / LOrE / Looped\n双模 -72.5% / >1M TTC / Inkling2"]
    end

    D1 -->|"提供稳定策略与高信噪比梯度"| D2
    D2 -->|"以 1.8x–3.7x 吞吐供给长视野轨迹"| D3
    RED -.->|"硬约束: 禁止粗暴长度惩罚压扁可监控性"| SE
    RED -.->|"硬约束"| SS
    RED -.->|"硬约束"| AF
    D3 -->|"压缩 40–80% 冗余输出与循环扩容"| D1
```

---

## 板块 D1 · 多专家合模 MOPD、小模型高性价桥接与低秩 RL 防坍缩

### 1.1 `MiniMax-M4 Scale-In MOPD`：双边截断逐 Token 合模、联合推理-轮次控费与 Muon 动量退火

- **来源与日期**：`arXiv:2612.11484v1`（*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*，2026-12-07；前序算法 `CISPO` 引自 MiniMax 2025 **`[基线/早于2026-10]`**）。
- **专家组合与冷启动**：从共享 SFT 冷启动检查点出发，并行训练 **28 个领域专家**（Table 1：Coding 9、Terminal Use & Agent 6、Computer Use 4、Design & Artifacts 2、Science 2、Cybersecurity 1、Finance 2、Other Specialized 2），采用 FP4 训练 + CISPO（Eq. 21–22）+ Muon（2D 矩阵）/ AdamW（嵌入、Norm、LM Head；Eq. 23–24 调优 $\varepsilon$ 抑制 Softmax 残差噪声）。所有专家随后通过 **Scale-In MOPD** 合入单一统一模型（MiniMax-M4 具体总参/激活参数量 `[未公开/待核实]`，其核心系统架构含 MiniMax Sparse Attention 2 / MSA2 与 MFlashKV SSD KV 卸载）。

#### 原文核验精确数学公式

1. **联合推理预算与交互轮次惩罚（§6.2.3, Eq. 25–31）**：对每道题 $x$ 按多档推理力度标量 $b \in \mathcal{B}$ 采样小组 $\mathcal{G}_{x,b}=\{y_{b,j}\}_{j=1}^{M_b}$（Eq. 25），惩罚系数随 $b$ 指数衰减（Eq. 26）：
   $$k(b) = k_0 \exp\!\left(-\frac{b - b_{\min}}{\tau}\right), \qquad \tau = \lambda \overline{\Delta b}$$
   为防止仅压 token 导致模型把推理碎片化到更多工具调用轮次，以及防止重尾长轨迹全部打满上限 $C_{\max}$ 而失去尾部梯度，引入**小组内下分位相对基线**（Eq. 28–29）：
   $$q_{x,b}^{\ell} = Q_{\rho_\ell}\!\left(\{\ell_{b,j}\}_{j=1}^{M_b}\right), \qquad q_{x,b}^{n} = Q_{\rho_n}\!\left(\{n_{b,j}\}_{j=1}^{M_b}\right)$$
   $$r_{b,j}^{\mathrm{eff}} = -\min\!\left\{C_{\max},\; k(b)\!\left(\frac{[\ell_{b,j} - q_{x,b}^{\ell}]_+}{L_{\mathrm{norm}}} + \gamma \frac{[n_{b,j} - q_{x,b}^{n}]_+}{N_{\mathrm{norm}}}\right)\right\}$$
   最终塑形奖励 $\widetilde{R}_{b,j} = R_{b,j} + r_{b,j}^{\mathrm{eff}}$（Eq. 30）。在二值奖励下，强制约束 **$C_{\max} < 1$** 保证**正负样本绝对保序**（Eq. 31）：
   $$\min_{(b,j):\,R_{b,j}=1}\widetilde{R}_{b,j} \;>\; \max_{(b',j'):\,R_{b',j'}=0}\widetilde{R}_{b',j'}$$
2. **Scale-In MOPD 逐 Token 双边截断合模目标（§6.3.1, Eq. 32–34）**：学生策略 $\pi_{\mathrm{roll}}$ 采样 $\{y_i\}_{i=1}^G \sim \pi_{\mathrm{roll}}(\cdot|x)$，按领域 $d$ 路由至对应冻结专家 $E_d$ 通过**批量 Prefill** 计算同上下文 $(x, y_{<t})$ 的对数概率差（无需专家采样环境，无需传全词表 logits，无需叠加任务 outcome 奖励）：
   $$\Delta_t^{(d)} = \log \pi_{E_d}(y_t \mid x, y_{<t}) - \log \pi_{\mathrm{roll}}(y_t \mid x, y_{<t}) \tag{32}$$
   $$A_t^{(d)} = \operatorname{clip}\!\left(\Delta_t^{(d)},\; -c_A^-,\; c_A^+\right) \quad (\text{不做均值中心化与方差归一化}) \tag{33}$$
   $$\mathcal{L}_{\mathrm{MOPD}}(\theta) = -\,\mathbb{E}_{x,\;\{y_i\}_{i=1}^G\sim\pi_{\mathrm{roll}}(\cdot\mid x)}\!\left[\frac{1}{\sum_{i=1}^G |y_i|}\sum_{i=1}^G\sum_{t=1}^{|y_i|} \operatorname{sg}\!\left[\min\!\left(r_{i,t}(\theta), c\right)\right] A_{i,t}^{(d)} \log \pi_\theta(y_{i,t}\mid x, y_{i,<t})\right] \tag{34}$$
   其中重要性比率 $r_{i,t}(\theta)=\pi_\theta(y_{i,t}|x,y_{i,<t})/\pi_{\mathrm{roll}}(y_{i,t}|x,y_{i,<t})$ 沿用 CISPO 单边上界截断 $c$（不设下界截断）。
3. **Muon 动量由 $\beta=0.95 \to 0.80$ 消除过冲与噪声漂移（§6.3.3, Eq. 35–36）**：将优化器第 $s$ 步随机梯度分解为 $g_s = \mu_s^{\mathrm{signal}} + \mu_s^{\mathrm{bias}} + \xi_s$（Eq. 35）。因为 Muon 对 Nesterov 前瞻动量做 Newton–Schulz 正交归一化（锁定单步步长尺度），过高的 $\beta=0.95$ 会过度压平各向同性噪声 $\xi_s$，导致弱系统工程偏置 $\mu_s^{\mathrm{bias}}$ 被正交化放大为相干漂移，并在异步 rollout 下产生难逆转的惯性过冲。对 $m_s = \beta m_{s-1} + (1-\beta)g_s$，Nesterov 前瞻矩阵为（Eq. 36）：
   $$u_s = (1-\beta)g_s + \beta m_s = (1-\beta^2)g_s + \beta^2 m_{s-1}$$
   在 $\beta=0.80$ 时，当步梯度 $g_s$ 的线性权重达 $1-0.80^2=36\%$、方差能量占比达 $74\%$；理论预测 100 步纯噪声随机游走位移比（$\beta=0.80$ 相对 $0.95$）为 **`0.466×`**，与 MOPD 实测 64 层路由器平均位移比 **`0.464×`** 精准吻合；平均专家-学生 log-prob 缺口从 `-0.060`（$\beta=0.95$）改善至 **`-0.048`**（$\beta=0.80$；再降至 $\beta=0.50$ 当步方差占 `96.4%` 但终值无进一步增益）。
4. **为何多维合模可持平乃至反超单领域专家 & 分阶段上下文扩展（§6.3.2, §6.3.4）**：
   - **避免长尾 OOD 漂移的二阶段 Horizon Expansion**：直接以全长 horizon 启动 MOPD，早期学生未对齐会滑入专家未见过的长尾状态，专家对长尾上下文给出的打分带有严重分布偏移偏置；即使投入 `>2.5×` 算力，全长冷启在 DeepSWE v1.1 与 ProgramBench 上仍落后于单专家天花板。相反，**阶段 1（短前缀对齐）**仅耗全长 GPU 时的 `10%–15%` 即可闭合 `~80%+` 缺口；**阶段 2（展开全视野）**在总计 `40%` 预算内即可达到并**在跨领域泛化任务上小幅反超单领域专家**（共享底层代码/推理/工具表征在多专家正交约束下产生互补正则，且按领域单专家增益、OOD 表现、token 效率与学生吸收梯度预算 4 信号动态配权，修正 token 级聚合对长轨迹领域的隐式偏斜）。

#### 关键伪代码（Scale-In MOPD + Staged Horizon）

```python
# Scale-In MOPD Core Step (arXiv:2612.11484 §6.3.1–6.3.4)
def scale_in_mopd_step(student, experts_prefill_pool, batch_prompts,
                       horizon_cap, c_neg, c_pos, cispo_c, muon_beta=0.80):
    # Stage 1 uses short prefix horizon_cap (~10-15% GPU-h closes >=80% gap);
    # Stage 2 expands horizon_cap to full agentic length (~40% total GPU-h).
    trajs, roll_logps, domain_ids = student.rollout_async(
        batch_prompts, max_tokens=horizon_cap
    )
    total_toks, loss_sum = 0, 0.0
    for d in unique(domain_ids):
        sub_trajs, sub_roll_lp = select_domain(trajs, roll_logps, d)
        # Batched prefill ONLY: zero teacher rollout fleet, zero full-vocab transfer
        with no_grad():
            expert_lp = experts_prefill_pool[d].score_sampled_tokens(sub_trajs)
            delta = expert_lp - sub_roll_lp                     # Eq. (32)
            adv = clamp(delta, -c_neg, c_pos)                   # Eq. (33): uncentered!
        curr_lp = student.forward_logprobs(sub_trajs)
        ratio = exp(curr_lp - sub_roll_lp)
        weight = detach(minimum(ratio, cispo_c))                # Eq. (34): one-sided CISPO
        loss_sum += -(weight * adv * curr_lp).sum()
        total_toks += sub_trajs.valid_token_count()
    loss = loss_sum / total_toks
    loss.backward()
    muon_nesterov_step(student.matrix_params, beta=muon_beta)   # Eq. (36): u_s=(1-b^2)g_s+b^2 m_{s-1}
    adamw_step(student.non_matrix_params)
```

#### 主实验与关键实证数据（Table 2, Fig. 16, Fig. 18）

| 评估维度 / 基准 | MiniMax-M4（Max 档，开源领先 27/30 项） | 关键效率 / 消融实证 |
|---|---|---|
| **代码与工程** | FrontierCode-AA 2.0 `33.0` / Terminal Bench 4.1 `56.6` / SWE-Marathon v1.2 `44.0` / ProgramBench `40.0` / FrontierCS 2 `46.6` | 联合长度+轮次惩罚在 DeepSWE v1.1（mini-SWE-agent & OpenCode）各 effort 档均获得更高通过率且**输出 token 减少约 `20%`**（Fig. 16） |
| **科学 / 桌面 / 金融 / 设计** | Terminal Bench Science `42.9` / OSWorld v2.1 `80.0` / Code Arena `1725.0` / DesignArena `1440.0` / Razavi-Bench `94.3` / Finance Agent v2 `66.7` | 5 档 reasoning effort（`low→max`）增益：Code++ `+18.3 pp`（`1.5×` tok）、OSWorld v2.1 `+10.6 pp`（`1.9×` tok）、Frontier Finance `+7.4 pp`（`5.7×` tok） |
| **MOPD 稳定与提速** | 28 专家合模单模型持平/略超单专家 | Muon $\beta: 0.95\to 0.80$ 令 64 层路由器位移比达 `0.464×`（理论 `0.466×`）、log-prob gap `-0.060→-0.048`；分阶段扩视野总算力压缩至全长冷启的 **`40%`** |

---

### 1.2 `NVIDIA Nemotron 3.5`：两阶段 MOPD（近端教师信赖域 + 自锚定退役）与 MTP Boosting `+21.8%`

- **来源与日期**：`arXiv:2610.38095v1`（*Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI*，2026-10-28）。
- **双型号定位（严格区分分母与工艺）**：
  - **`Nemotron 3.5 Super`（120B 总参 / 12B 激活，Hybrid Mamba-Transformer MoE VLM）**：完整执行**两阶段 MOPD**（128 个 GB200 节点）+ **25k 步 MTP Boosting** + NVFP4 量化。
  - **`Nemotron 3.5 Lightning`（30B 总参 / 3B 激活，纯文本 Hybrid Mamba-Transformer MoE）**：原文 §3.6 **明确说明未执行 MOPD**，直接进行多阶段 RLVR/RLHF、48k 步 MTP Boosting 与 W4A16 NVFP4 量化（Table 22：`99.24%` 中位精度恢复、`-3.63%` 长度变化；SWE-Bench Verified BF16 `52.20%`、RULER-1M `90.83%`）。

#### 原文核验精确公式与 2-Phase MOPD 超参矩阵（§3.2–3.7, Eq. 1–2）

- **前序联合 RL 稳定关键（§3.2–3.5）**：联合 RLVR+RLHF（全局 `BS=8,192`，每题 `16` 条 rollout，`80K→128K` 长度）；**Router Replay + FP32 LM Head** 将训练-推理 KL 误差降低 **`>10×`**。各专家教师均从 **step-120 纯文本 RLVR 检查点**分叉：
  - *Agentic*：`64×16=1,024`，`max_age=1`，单任务超时 `2h`；
  - *Reasoning*：`25,600` 题（`90%` 科学 / `5%` 数学 / `5%` 代码），`256×16=4,096`，`131,072` 上下文，`max_age=2`，`lr=4e-6`，取 step 80；
  - *Video*：`128×16=2,048`，`lr=3e-6`，冻结路由器与视觉塔，`1,024–4,096` tok 软长度乘子 `1.0→0.95`，畸形 `<think>` 优势强制置 `-5`，取 step 60；
  - *Vision Tool-Use & Vision Reasoning*：`16,090` + `13,848` 题，`256×16`；*Alignment*：对固定 `Gemma 4 31B-it` 做逐 rubric 均值 RLHF。
- **MOPD 逐 Token 策略梯度与近端教师信赖域平滑（§3.6, Eq. 1–2）**：
  $$\Delta \theta \propto \mathbb{E}_{y\sim \bar{\pi}_S(\cdot\mid q)}\!\left[\sum_t \widehat{A}_t \nabla_\theta \log \pi_S(y_t \mid c_t)\right]\Big|_{\theta=\bar{\theta}}, \qquad \widehat{A}_t = \operatorname{sg}\!\left[\log \pi_T^{\mathrm{eff}}(y_t\mid c_t) - \log \bar{\pi}_S(y_t\mid c_t)\right]$$
  - **1-step 异步陈旧修正**：重要性权重 $\bar{\pi}_S/\bar{\pi}_{S-1}$，超出 $[0.2, 5]$ 的 token 掩码置零。教师部署于非共置 `TP=8, EP=8` 推理舰队按领域配额实时打分。
  - **Proximal-Teacher Trust-Region Smoothing（Stage 2 核心）**：用混合分布替代原始教师 $\pi_T^{\mathrm{eff}} = \alpha \pi_T + (1-\alpha)\bar{\pi}_S$。取 **$\alpha=0.2$** 时，任何教师极低概率 token 的负优势均被解析下界锁死：
    $$\widehat{A}_t = \log\!\left(\alpha \frac{\pi_T(y_t|c_t)}{\bar{\pi}_S(y_t|c_t)} + (1-\alpha)\right) \;\ge\; \log(1-\alpha) = \log(0.8) \approx -0.223$$
    防止二阶段在已吸收一阶段强能力后被单领域教师的极端负 log-prob 拽崩。

| 参数维度 | MOPD Stage 1（快峰/易退化域） | MOPD Stage 2（慢升对话与多模态域） |
|---|---|---|
| **学生初始化 & 自锚定教师** | Step-120 Text-RLVR ckpt | **Stage-1 产出 ckpt**（Agentic 与 Reasoning 专家退役并固化进 Self-Anchor） |
| **领域 Prompt 精确配比** | **35% Agentic / 25% Reasoning / 20% Alignment / 15% Vision Tool-Use / 5% Self-Anchor** | **30% Alignment / 20% Vision Tool-Use / 20% Vision Reasoning / 20% Video Reasoning&Tracking / 10% Self-Anchor** |
| **批大小 / 上下文 / 生成上限** | `512` prompts × `1` rollout；`48K` gen cap in `128K` ctx | `1,024` prompts × `1` rollout；全长 `128K` ctx |
| **学习率 / 步数 / 平滑系数 $\alpha$** | `lr=2e-6`；`30` steps；$\alpha=1.0$ | `lr=3e-6`；`40` steps（1 pass）；**$\alpha=0.2$**（$\widehat{A}_t \ge -0.22$） |

#### MTP Boosting `+21.8%` 原理与消融表（§3.7, Tables 8–9 & Table 23）

- **机制**：冻结主干权重，仅训练带隐藏态混合（§2.1）的多 Token 预测头（MTP），采用 **LK loss**（替代 Nemotron 3 Ultra 的温度缩放 FKL），在学生自身 on-policy rollout（`temp=1`，上限 `8K` tok，仅 assistant token）上训练。先在 SFT 检查点做 `4k` 步冷启，将该 MTP 头迁移到 Final Super 再做 `25k` 步 Boosting。

| Nemotron 3.5 Super 阶段（SPEED-Bench 定性切分，Draft Length = 7） | 贪心解码 `temp=0` 平均接受长度 AL | 随机采样 `temp=1` 平均接受长度 AL | 相对 Final 原生 MTP 增益（`temp=1`） |
|---|---:|---:|---:|
| SFT Checkpoint 原生 MTP → `+ 4k MTP-only` | `4.589 → 5.080` | `4.048 → 4.730` | — |
| **Final Super（原生 MTP）** | `4.287` | `3.787` | 基线 |
| Final Super `+ SFT-stage 4k MTP 头迁移` | `4.528` | `4.436` | `+17.1%` |
| **Final Super `+ 25k MTP Boosting`** | **`4.718`（`+10.0%`）** | **`4.612`** | **`+21.78%`（论文记 `+21.8%`）** |

- **量化与吞吐实测（Abstract & Table 23）**：Super NVFP4 在 36 个基准上实现 **`99.62%`** 中位精度恢复（长度变化 `+0.44%`），`SWE-bench Pro = 51.78%`（BF16）/ `51.30%`（NVFP4），以 `4.6×` 更少激活参数反超 `Nemotron 3 Ultra 550B-A55B`（`49.66%`）；单卡 GB200 在 `>=50 tok/s/user` 下输出达 `4,856 tok/s/GPU`，交互 Agent 场景 NVFP4 达 BF16 `2.43×` 吞吐，较 `Qwen3.5` / `Qwen3.8 Flash-Next` 分别快 `2.34×` / `1.90×`。

---

### 1.3 `Nanbeige4.3-3B`：Looped 3B 架构与 SFT → 奖励加权 OPD（RW-OPD）→ 多阶段 RL 桥接

- **来源与日期**：`arXiv:2612.22025v1`（*Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents*，2026-12-14；开源框架 `https://github.com/Nanbeige/venus`；HF 配置核验自 `Nanbeige/Nanbeige4.3-3B/config.json`）。
- **架构核验（`config.json`）**：`model_type="nanbeige"`，**`num_hidden_layers=22`、`num_loops=2`**（等效 44 层 Looped Transformer）、`hidden_size=3072`、`intermediate_size=10752`、`48Q / 8KV`（`head_dim=128`）、`max_position_embeddings=524288`、`rope_theta=120000000`、`3B` 非嵌入参数；教师为 `Nanbeige4.3-33B`。

#### 三大前置数据策划机制（§3.1）与 RW-OPD 精确公式（§3.2, Eq. 1–6）

1. **多轮前缀切片与三类数据策划**：将真实多轮 Agent 轨迹在任意 assistant 轮次前切分为独立上下文前缀 $x_i$：
   - **Hybrid-Thinking Mixing**：混合 Thinking、Non-Thinking 以及**跨模式（Cross-Mode）样本**（剥离历史 `reasoning_content` 但当前轮开启 `enable_thinking=True`，根治小模型长程上下文模式下错乱）；
   - **Targeted Turn Enhancement**：显式重采样四类高价值节点——工具调用报错后的修复轮、单轮内复读点、**跨轮复读后切分点**（强迫模型打破历史动作死循环）与关键结构转折轮；
   - **Capability-Aware Sampling**：静态评测教师与学生，仅保留 **33B 教师得分 $\ge 0.8$ 且 3B 学生得分 $\le 0.2$** 的高信息增益前缀，并缓存教师参考回复 $y_i^{\mathrm{teacher}}$。
2. **Reward-Weighted OPD（RW-OPD）精确公式（Eq. 1–6）**：以 `T=1, top_p=1` 在线采样学生回复 $y_i$，逐 token 计算截断反 KL 优势，并用**离线缓存教师参考回复的成对裁判分**做批内反向归一化加权（无 PPO 裁切、无参考模型 KL 惩罚、无熵奖励）：
   $$d_{it} = \log \pi_{\mathrm{teacher}}(y_{it}\mid s_{it}) - \log \pi_{\theta_{\mathrm{old}}}(y_{it}\mid s_{it}), \qquad A_{it} = \operatorname{clip}(d_{it}, -10, 10) \tag{1-2}$$
   $$\rho_{it}(\theta) = \frac{\pi_\theta(y_{it}\mid s_{it})}{\pi_{\theta_{\mathrm{old}}}(y_{it}\mid s_{it})}, \qquad u_i = J\!\left(x_i, y_i, y_i^{\mathrm{teacher}}\right) \in [0,1] \tag{3-4}$$
   $$r_i = \frac{u_i - \min_{j\in\mathcal{B}} u_j}{\max_{j\in\mathcal{B}} u_j - \min_{j\in\mathcal{B}} u_j + \epsilon}, \qquad w_i = 1 - r_i \tag{5}$$
   $$\mathcal{L}_{\mathrm{RW\text{-}OPD}}(\theta) = -\frac{1}{|\mathcal{B}|}\sum_{i\in\mathcal{B}} w_i \left(\frac{1}{T_i}\sum_{t=1}^{T_i} \rho_{it}(\theta)\,A_{it}\right) \quad (\text{seq-mean-token-mean}) \tag{6}$$
   直觉：学生已经做得接近教师的高分样本 $u_i\to\max u \implies w_i\to 0$，把梯度全部聚焦到学生表现最差、距离教师最远的样本上（前 100 步内 Reverse KL 从 `0.30` 迅速降至 `0.24 nats/tok`）。

#### 阶段跃迁与完整消融表（Tables 1, 3, 4, 6）

| 评估基准（6 项核心进程与消融基线：`Nanbeige4.3-3B`） | SFT | SFT + RW-OPD | SFT + RW-OPD + RL（最终 3B） | 消融（`v1` 基准）：去 RW 加权 | 消融：去能力感知采样（CAS） | 消融：去混合思考（Hybrid） |
|---|---:|---:|---:|---:|---:|---:|
| **GDPval** | `24.36` | `51.92` (`+27.56`) | **`71.37`** (`+19.45`) | **`-3.18`** | `-1.12` | **`-4.25`** |
| **JobBench-easy** | `36.12` | `47.27` (`+11.15`) | **`50.53`** | `-0.86` | `-0.41` | **`-2.31`** |
| **BrowseComp** | `40.58` | `45.66` (`+5.08`) | **`48.83`** | `-0.79` | **`-2.61`** | `-0.58` |
| **xbench-DeepSearch** | `35.72` | `43.60` (`+7.88`) | **`50.62`** | `-0.22` | **`-2.99`** | `-0.84` |
| **Terminal-Bench 2.1** | `48.20` | `60.95` (`+12.75`) | **`68.57`** | `-0.69` | **`-4.38`** | `-1.03` |
| **SWE-Atlas-QnA** | `29.14` | `37.95` (`+8.81`) | **`41.10`** | **`-0.92`** | `-1.36` | `-0.74` |

- **跨规模统治力（Tables 1–3）**：41 基准全面压制所有 $\le 4\text{B}$ 模型且整体领先 9B/15B 梯队（`SWE-bench Pro = 67.85`、`DeepSWE = 21.24`、`GPQA-D = 89.40`、`AIME 2026 = 95.08`、`SciCode = 42.61`）；全部 9 组基准×Harness 组合均列第 1（Table 2）；19 项 Non-Thinking 均分 `32.96` 甚至超过 `Spark-X2.6-4B Thinking`（`31.89`，Table 3）。

---

### 1.4 `Structure Over Scale`：RLVR 高秩 LoRA 秩坍缩的奇异值谱实证、批大小收缩与 DoRA / QuanTA

- **来源与日期**：`arXiv:2611.27148v1`（*Structure Over Scale: Rethinking Adaptation for Reinforcement Learning with Verifiable Rewards*，2026-11-20；代码 `https://github.com/Shrimpstanot/structure-over-scale`）。
- **实验协议**：Cold-start Base-to-RL（Dr. GRPO **`[基线/早于2026-10]`**，`G=8`、`BS=64`、$\beta_{\mathrm{KL}}=0$、`lr=1e-5`、cosine warmup `0.1`、min LR ratio `0.15`，`max_len=8,192`，`4×H100 64GB`，LoRA $\alpha=32$ 按 $\alpha/r$ 缩放），1 epoch 训于 `DeepMath-Hard`（`5,399` 题）、`Skywork-Hard`（`6,702` 题）、`Enigmata 10K`（Appendix F 指出恒定 LR 约在 step 280 坍缩）。

#### 有效秩指标与结构化适配器公式（Eq. 3–4）

- **奇异值有效秩（Effective Rank）**：对适配器更新矩阵 $\Delta W$ 做 SVD 得奇异值 $\{\sigma_i\}_{i=1}^r$，归一化谱分布 $p_i = \sigma_i / \sum_j \sigma_j$，定义有效秩为谱熵指数：
  $$\rho(\Delta W) = \exp\!\left(H(\mathbf{p})\right) = \exp\!\left(-\sum_{i=1}^r p_i \log p_i\right)$$
- **DoRA（幅值-方向解耦，Eq. 3）**：分离列范数标量与单位方向更新，天然阻断高秩奇异值发散与坍缩：
  $$W = \|W_0\|_c \cdot \frac{W_0 + \Delta W}{\|W_0 + \Delta W\|_c}$$
- **QuanTA（矩阵乘积算子 MPO 量子张量网络适配，Eq. 4）**：将权重增量拆解为 $n$ 阶低维核心张量缩并（键维 $\bm{\alpha}$）：
  $$\Delta W(\mathbf{i}, \mathbf{j}) = \sum_{\bm{\alpha}} \prod_{k=1}^n C^{(k)}_{\alpha_{k-1}\alpha_k}(i_k, j_k)$$

#### 奇异值谱坍缩、批大小收缩与多方法对比实证（Tables 1, 5, 6, 8, 12–15, 17, 19；基座 `Qwen3-8B`）

| 适配方法 / 秩配置 | DeepMath-Hard 精度（seed 42, BS=64） | 有效秩 $\rho$（利用率 $\rho/r$） | BS 放大效应（`64→128→256`） | 3-Seed 均值（DeepMath-Hard）/ OOD AIME 25–26（60 题 Avg@32）/ Enigmata | 训练耗时（4×H100） |
|---|---:|---:|---|---|---:|
| **LoRA $r=1$ / $r=4$** | `79.29%` / `79.29%` | `1.000` (`100%`) / `2.919` (`73%`) | — | — | — |
| **LoRA $r=8$** | `78.1%` | `4.709` (`59%`) | $\rho: 4.709 \to 3.983$ (`-15.4%`) | — | `12.4h` |
| **LoRA $r=16$ / $r=32$** | `76.2%` / `77.3%` | `7.1` (`44%`) / `10.2` (`32%`) | — | OOD AIME `9.95%` / Enigmata `11.8%` | `~12.8h` |
| **LoRA $r=64$** | `73.1%` | `13.807` (`22%`) | **坍缩 `73.1%→8.7%→6.0%`**（seed 43：`73.8%→8.6%→4.2%`），$\rho$ `-35.8%` | — | `13.1h` |
| **LoRA $r=128$ / $r=256$** | **`4.7%` / `2.3%`（剧烈坍缩）** | **`9.7` (`8%`) / `17.956` (`7%`)** | $G\in\{4,8,16\}$ 无法救 $r=256$（`2.3%→2.3%→6.6%`）；$\rho$ `-37.3%` | 崩溃 | — |
| **DoRA $r=8/16/32/64$** | **`81.9% / 84.0% / 80.9% / 75.0%`**（全程无坍缩） | 方向归一化锁定谱平稳 | — | 3-Seed `74.4%±10.9%` / **OOD AIME `11.04%`** / Enigmata `16.6%` | `15.6h` |
| **QuanTA $d=3$ `[16,16,16] no_kv`**（`35.3M`, `<0.6%` 参） | — | MPO 张量结构隐式正则 | **BS=256 仍保持 `65.8%`** | **3-Seed `75.1%±9.6%`** / OOD AIME `10.36%` / **Enigmata `20.6%`** | **`7.5h`（最快）** |
| **全参微调 FFT** | — | — | — | 3-Seed `73.16%±7.55%` / **OOD AIME 崩至 `1.35%`** / Enigmata `19.1%` | — |

> **事实 vs 可证伪假设（严格按 `GEMINI.md` 区分）**：论文 §4.4 / Table 2 发现预训练 `~36T` 的 `Qwen3-8B` 冻结权重奇异值谱比 `~15T` 的 `Apertus-8B` 与 `~15.6T` 的 `Llama-3.1-8B` 显著更平坦，并提出 **Model Maturity Hypothesis**（预训练越充分、谱越平坦的基座越适合低/结构化适配；反之较欠成熟基座上结构化强约束可能失稳——例如 Table 17 中 `Llama-3.1-8B` 在 MATH seed 43 上 `QuanTA d=4` 曾跌至 `0.8%`，而 `LoRA r=16` 为 `30.2%±3.7%`）。**此为可证伪的跨基座假设，非已证实普遍因果律，跨基座上线前必须做小样本 Canary。**

---

### 1.5 防遗忘与持续学习三联突破：`Grafting` / `Tune for Retention` / `Endogenous Forgetting`

| 论文（arXiv / 日期 / 仓库） | 核心问题与精确数学机制 | 实测主结果与关键反直觉发现 |
|---|---|---|
| **`Grafting`** (`2610.05872v1`, 2026-10-05, CMU, `github.com/ar-forum/grafting`) | **机制**：后训练使表征偏斜 $\varepsilon_P > \varepsilon_D$，导致任务干扰梯度比 $\|\nabla_{w_A}L_B\|/\|\nabla_{w_B}L_B\|=\varepsilon/(1-\varepsilon)$ 恶化（Eq. 1）。Alg. 1 改为在**更早期的供体检查点** $\theta_{\mathrm{donor}}$（如 OLMo-3-7B 预训练结束前 12k 步！）上做离线 SFT 得 $\Delta = \theta_{\mathrm{donor\text{-}ft}} - \theta_{\mathrm{donor}}$，计算留存集 Fisher $F_{\mathrm{ret}}$（Eq. 4），按干扰分 $s_j = (F_{\mathrm{ret}})_{jj}\Delta_j^2$（或 KFAC 投影）屏蔽前 $\rho$ 比例坐标 $\mathcal{M}_\rho$ 后移植（Eq. 5）：$$\theta(\lambda,\rho)=\theta_{\mathrm{post}}+\lambda(\mathcal{M}_\rho\odot\Delta)$$ | ① 前 `1%` Fisher 坐标解释 `~75%` 加权增量；**KFAC 掩码仅 $\rho=0.001$** 即达新任务 `0.995`、旧任务 `0.390`（对角 Fisher 需 $\rho=0.01$）；② 比 OPSD **快 `10×`**（Qwen3-8B 上 OPSD `~90%` 步时花在采样）；③ 在 Qwen3-1.7B/8B 数学蒸馏（`1,533/985` AoPS 难轨迹）、STaR、教学 RL 与合成知识注入（`9,000` QA + `1,533` AoPS）上全线帕累托支配 SFT 与 OPSD。 |
| **`Tune for Retention`** (`2611.34579v1`, 2026-11-25, TTIC+Apple, `github.com/nirmitj6/tune-for-retention-sft`) | **机制**：联合效用 $\Delta_{\mathsf{L}}=\mathrm{Acc}_{\mathrm{new}}-\mathrm{Acc}_{\mathrm{new}}(\theta_{\mathrm{base}})$、$\Delta_{\mathsf{R}}=\mathrm{Acc}_{\mathrm{prior}}-\mathrm{Acc}_{\mathrm{prior}}(\theta_{\mathrm{base}})$、$\mathcal{U}_{\mathsf{LR}}=\Delta_{\mathsf{L}}+\Delta_{\mathsf{R}}$（Eq. 3–5），或带遗忘门槛 $\max\Delta_{\mathsf{L}}\;\text{s.t.}\;-\Delta_{\mathsf{R}}\le\epsilon$。系统扫描 Qwen2.5-7B/14B 在 3 新任务（Science `407`、ToolUse `97`、MBE `920`）× 9 留存集（4 判别式 + 5 生成式）的 `(lr, bs)` 网格。 | ① **SFT 远没有传闻中健忘**：高 LR 遗忘主要爆发在**生成式评测**（`20–49 pp`，非生成式仅 `3–8 pp`）；调低 LR 与小批（`bs=16, lr=1e-5..3e-5`）后，SFT 在 Science（$\mathcal{U}_{\mathsf{LR}}=33.2$ vs SDFT `33.8`，遗忘 `1.4` vs `3.2 pp`）和 ToolUse（`25.8` vs `26.4`）追平 SDFT 且省 `1.9×` 训练算力（MBE 仍落后 `13.4` vs `21.3`）；② **仅 3 基准验证三元组 `{MMLU, MATH, WildGuardTest}`** + `bs=16` 二分搜 LR 达成 0 效用遗憾且砍掉 **`81.0%`** 配置搜索（`4/21`）；③ **反直觉负结论**：权重漂移范数（$\ell_1/\ell_2/\ell_\infty$）与训练 CE 损失**完全无法预测灾难性遗忘**。 |
| **`Endogenous Forgetting`** (`2611.35529v1`, 2026-11-26, NYU+MSR NYC) | **机制**：即使固定数据集，RL 有效梯度分布 $\mu_t(q,\mathbf{o})\propto \mathcal{D}_{\mathrm{tr}}(q)\prod_{i=1}^G \pi_t(o_i|q)\mathbf{1}[\mathrm{Var}(R)>0]$ 仍诱导**内生课程分布漂移**。精确分解：$$\bar{m}(t)-\bar{m}(0)=\underbrace{\mathbb{E}[m^\star(q,t)-m(q,0)]}_{\mathcal{G}^{\mathrm{att}}(t)}-\underbrace{\mathbb{E}[m^\star(q,t)-m(q,t)]}_{\mathcal{F}^{\mathrm{unrec}}(t)}$$ 引入**冷却优先成功轨迹 MLE 回放（§4.1）**：$$\mathcal{J}_t^{\mathrm{RR}}(\theta)=\mathcal{J}_t(\theta)+\lambda\mathbb{E}_{(q,o^+)\sim\nu_t}\!\left[\frac{1}{|o^+|}\sum_\ell\log\pi_\theta(o_\ell^+|q,o_{<\ell}^+)\right]$$ ($\lambda=0.1$，用前向 KL 监督避开高方差陈旧 IS)，题级采样优先级 $\nu_t^{\mathrm{prompt}}(q)\propto (1-\widetilde{p}_t(q))\min\{1,(t-\tau^{\mathrm{rep}}(q))/H\}$。 | ① 在完全相同的 RL 成功样本上，按 RL 出现顺序 SFT 比随机打乱 SFT 在 `5/6` 组中具有更高 $\mathcal{F}^{\mathrm{unrec}}$ 与更低 `pass@64`（Table 1），坐实遗忘源于课程时序漂移；② Table 3（4 模型 `Qwen2.5-3B / Llama3.2-3B-Inst / Qwen3-1.7B-Base / Qwen3-8B-Base` × 8 域）：在 `7/8` 组显著压降 $\mathcal{F}^{\mathrm{unrec}}$（`Qwen3-8B-Base` Math：`17.5→4.5 (-13.0)`，`pass@1: 34.4→41.3 (+6.9)`，`pass@64: 68.8→75.5 (+6.7)`）；`Qwen2.5-3B` Cryptarithm 打破零优势停滞（`pass@1: 31.8→58.6 (+26.8)`），并稳住原本会崩盘的 `3e-6 / 6e-6` 高学习率。 |

---

### 1.6 板块 D1 实战选型矩阵与最小可测验证思路 `[工程推论]`

> 以下选型与单测均为基于 D1 论文结论推导的工程落地方案，标注 **`[工程推论]`**。

| 场景目标（2B–35B / 1–4 机） | 首选配方 `[工程推论]` | 关键超参起点 | 避坑红线 |
|---|---|---|---|
| **3B–9B 从 30B+ 大教师冷启提能** | `Nanbeige4.3-3B` 范式：**SFT → CAS+Hybrid 切片 → RW-OPD → 多阶段 RL** | 教师 $\ge 0.8$ & 学生 $\le 0.2$；$A_{it}\in[-10,10]$；`T=1, top_p=1`；无 PPO clip / 无 ref-KL | 禁去 CAS（Terminal-Bench 掉 `4.38 pp`）与 Hybrid Cross-Mode（GDPval 掉 `4.25 pp`） |
| **多领域专家合入单一 14B–35B 模型** | **短前缀 → 全长二阶段 Scale-In MOPD** + **Stage-2 近端教师平滑 $\alpha=0.2$** | Muon $\beta=0.80$（禁默认 `0.95`）；CISPO 上界截断 + 双边优势截断；一阶段强领域二阶段转 Self-Anchor | 禁直接全长冷启 MOPD（`>2.5×` 算力仍低天井）；禁二阶段 $\alpha=1.0$ 硬覆盖 |
| **冷启动低显存 Base-to-RLVR（7B–35B）** | **DoRA $r=16$**（稳态首选）或 **QuanTA $d=3$**（最省时 `<0.6%` 参，须做 100 步基座 Canary） | LoRA/DoRA `r=8..16`；Cosine warmup `0.1` + min LR `0.15`；先跑 `BS=64` | **严禁在成熟基座 RLVR 中盲开 LoRA $r\ge 128$ 或放大 BS 救高秩 LoRA**；严禁恒定 LR |
| **单技能增量更新 / 长程 RLVR 防退化** | 有预训练早期 ckpt 时用 **KFAC Grafting（$\rho=0.001$）**；否则用 **`bs=16` 二分 LR SFT + `{MMLU,MATH,WildGuard}` 留存门控**；长程 RLVR 必挂 **冷却 MLE Replay（$\lambda=0.1$）** | Grafting 用早于 RL/SFT 的 donor；Replay 仅存 `R=1` 轨迹并带冷却窗口 $H$ | 禁以权重 $\ell_2$ 漂移或训练 CE 损失替代生成式留存评测 |

**D1 最小可测单测不变量（Unit-Test Invariants `[工程推论]`）**：
1. **`test_rw_opd_weight_invariance`**：验证 Eq. (5) 中当批内成对裁判分满足 $u_1 < u_2$ 时必有 $w_1 > w_2$，最高分样本 $w_{\max} \approx 0$，且 $w_i$ 与 $A_{it}$ 对 $\theta$ 的梯度均为 `None`（完全 `detach`）。
2. **`test_proximal_teacher_lower_bound`**：构造极端退化点 $\pi_T(y_t|c_t)=10^{-12}, \bar{\pi}_S=0.5$，断言启用 $\alpha=0.2$ 后 $\widehat{A}_t \ge \log(0.8)-10^{-6}\approx -0.22314$，无 `-inf/NaN` 梯度尖峰。
3. **`test_lora_rank_collapse_canary`**：在 50 步小样本 RLVR 探针中每 10 步计算 $\rho(\Delta W)=\exp(H(\mathbf{p}))$，若 $\rho/r < 0.15$ 且有效秩单调收缩并伴随熵/reward 骤降，自动中止并报警切换 DoRA $r=16$。
4. **`test_grafting_fisher_mask_zeroing`**：对合成二元正交参数验证 $\mathcal{M}_\rho\odot\Delta$ 精确将前 $\rho$ 最高 $s_j=(F_{\mathrm{ret}})_{jj}\Delta_j^2$ 坐标清零，且 $\lambda=0$ 时严格还原 $\theta_{\mathrm{post}}$。
5. **`test_endogenous_replay_cooldown`**：验证题 $q$ 被回放后在 $t=\tau^{\mathrm{rep}}(q)$ 处采样优先级瞬降为 `0`，经 $H$ 步线性恢复至 $1-\widetilde{p}_t(q)$，且 replay 损失使用纯 token-mean MLE（不含陈旧 IS 比率）。

---

## 板块 D2 · 混合注意力（GDN/Mamba/PLE）与紧凑集群高效异步调度

### 2.1 2026 Q4 混合架构状态解剖：为何传统纯 KV 调度器在混合 MoE 上失灵

2026 Q4 主流紧凑/中尺寸主力模型已全面转向 **Linear-Attention / Mamba + 稀疏/全局 Attention + 路由 MoE + 冻结 PLE 词表** 混合架构，其运行时显存与通信呈现**双状态异构瓶颈**：

| 架构代表（核验来源） | 混合注意力比例与配置 | 状态槽 / 特殊巨表特征 | 对 RL 调度与同步的系统约束 |
|---|---|---|---|
| **`Qwen4-35B-A3B`**（HF `Qwen/Qwen4-35B-A3B/config.json` `text_config`，2026-12-03） | 40 层 = **30 层 `linear_attention`（GDN）+ 10 层 `full_attention`**（`full_attention_interval=4`）；`16Q / 2KV`（`head_dim=256`）；`indexer_budget=2048, indexer_compress_ratio=4`；`256` 专家 top-8；`hc_count=4, hc_lowrank=256`；`mtp_num_hidden_layers=1`；`1M` 上下文 | ① GDN 循环态强制 **`mamba_ssm_dtype="float32"`**（`linear_num_key_heads=16, linear_num_value_heads=32, dim=128, conv_kernel=4`）；② **`ple_layer_ids=[2]`** 携带 `ngram_size=3, ngram_vocab_size_base=10,000,000`（`41 GB` 冻结 N-gram PLE 表） | ① 循环态固定按请求占槽，短上下文先打爆循环态槽位；② 同步权重若每次重传 `41 GB` 冻结 PLE 表将令 sync 飙至 `22.6s`；③ 树打包需稀疏索引核 |
| **`Qwen3.5-397B-A17B-FP8`**（`2612.22039` Table A.1） | 混合线性注意 + Full Attention MoE；原生 3 步 MTP（4 token） | SGLang 单 `TP=2` worker：`2,372,480` KV token 槽（64 tok/页）+ **`640` 循环态槽**（每运行请求占 5 槽 → 硬上限 `128` 并发运行） | 短程 Agent 瓶颈在循环态槽，长程 SWE 瓶颈在 KV 容量与前缀重算 |
| **`Ling-3.0-Flash`**（124B FP8，`2611.37166`） | **MLA + KDA/Mamba** 混合线性注意 MoE | Mamba/KDA 循环状态不可简单按 token 切片迁移，跨节点重分片代价高达数 GB | 扩缩容/迁移必须做 KV+Mamba **成对共驱逐**与**基于 token-ID 的 `0.1–0.3s` 轻量重预填充续接** |
| **`Nemotron 3.5`（120B-A12B / 30B-A3B）**（`2610.38095`） | Hybrid Mamba-Transformer MoE + 隐藏态混合 MTP | 同受 Mamba 状态槽与 KV 缓存双约束；NVFP4 W4A16/W4A4 | 推理/训练同步需 Router Replay + FP32 LM Head（KL 降 `>10×`） |

---

### 2.2 `QwenKeep`：混合注意 KV + 循环态双预算两阶段工作集调度（`3.71×` 机制）

- **来源与日期**：`arXiv:2612.22039v1`（*When to Remember: Working-Set Scheduling for Agentic RL Rollouts*，2026-12-14；Qwen BU Alibaba + CMU + ZJU）。
- **核心洞察**：同步多轮 Agentic RL 单步内存在截然不同的双阶段——前期轨迹短、前缀缓存充裕，**解码并发度（Decode-First）**决定吞吐；一旦轨迹拉长导致并发工作集突破 KV 或循环态槽位容量，缓存抖动触发反复全量 Prefill 重算，必须**单向切换**至**缓存工作集保活（Cache-First）**。

#### 原文核验精确公式（§4, Eq. 1–6）与两阶段调度伪代码（Algorithm 1）

1. **单向阶段切换判据（Decode-First → Cache-First，Eq. 1）**：周期性比较预测的 Prefill 重算节约量与限流带来的 Decode 延迟增量，一旦满足即永久切入当前步的 Cache-First 阶段：
   $$T_{\mathrm{pf}}^{D} - \widehat{T}_{\mathrm{pf}}^{C} \;>\; \widehat{T}_{\mathrm{dec}}^{C} - T_{\mathrm{dec}}^{D} \tag{1}$$
2. **混合架构双预算工作集准入约束（Eq. 2–3）**：在 worker $j$ 上维护受保护的活跃工作集 $\mathcal{W}_j$（含正在推理与等待工具返回两类请求），同时满足 **KV 令牌预算**（保留 `5%` 规划余量，共享前缀页仅计费一次）与 **循环态槽预算**：
   $$\sum_{i \in \mathcal{W}_j} \left[k_{ij}(t) + b_i^{\mathrm{future}}(t)\right] \;\le\; C_j^{\mathrm{KV}}, \qquad \sum_{i \in \mathcal{W}_j} m_j^{\mathrm{state}} \;\le\; C_j^{\mathrm{state}} \tag{2-3}$$
   从而工作集硬上界 $|\mathcal{W}_j| \le \min\{N_j^{\mathrm{KV}}(t),\, N_j^{\mathrm{state}}\}$。
3. **在线未来增长预留（Eq. 4）**：利用最近 `4,096` 次输出的算术均值 $\widehat{b}_{\mathrm{dec}}$ 与全部工具返回增量均值 $\widehat{b}_{\mathrm{tool}}$ 预留单轮增量：
   $$b_i^{\mathrm{future}}(t) = \begin{cases} \left[\widehat{b}_{\mathrm{dec}} - n_i^{\mathrm{out}}(t)\right]_+, & \text{请求 } i \text{ 处于模型生成中}, \\ \widehat{b}_{\mathrm{tool}} + \widehat{b}_{\mathrm{dec}}, & \text{请求 } i \text{ 处于外部工具执行中}. \end{cases} \tag{4}$$
4. **Cache-First 代价在线投影（Eq. 5–6）**：按实测活跃度 $\alpha$ 与淘汰率 $\rho$ 估计切换后的有效批大小与剩余 Prefill 令牌数：
   $$\widehat{B}_j^{C} = \alpha |\mathcal{W}_j|, \qquad \widehat{c}_i^{C} = \max\!\left\{c_i,\; \lfloor (1-\rho) h_i \rfloor\right\}, \qquad \widehat{P}_{\mathrm{pf}}^{C} = \sum_{i\in\mathcal{R}} \left(p_i - \widehat{c}_i^{C}\right) \tag{5-6}$$
5. **Thin Waiting（薄等待队列）防切换尾部抖动**：Decode-First 阶段用 **LPM（最长前缀匹配）** 路由，但将单 worker 等待队上限封顶在 $\widehat{R}_j + s_j$（默认 **$s=8$**）。当触发切换时，交接排空耗时从无界队列的 **`72.6s`**（`s=64` 时 `17.1s`）骤降至 **`1.2s`**。Cache-First 阶段同步下发 **KV 缓存与循环态双重保活提示（Cache Retention Hints）**。

```python
# QwenKeep Two-Phase Dual-Budget Scheduler (arXiv:2612.22039 Alg. 1)
def qwenkeep_rollout_step(workers, trajectories, s_thin=8, kv_headroom=0.95):
    phase = "DECODE_FIRST"
    for w in workers: w.working_set = set()
    while trajectories.has_unfinished():
        if phase == "DECODE_FIRST":
            # Thin Waiting: route via LPM only if worker queue < R_hat + s_thin
            for req in ready_queue():
                w = select_lpm_worker_with_slot(workers, extra_wait=s_thin)
                if w: w.dispatch(req)
            # One-way phase switch check (Eq. 1, 5, 6)
            if est_prefill_saved(workers) > est_decode_slowdown(workers):
                phase = "CACHE_FIRST"
                drain_thin_queue(workers)   # ~1.2s with s_thin=8 vs 72.6s unbounded
        else:  # CACHE_FIRST
            # Dual-budget admission: both KV (with Eq.4 future reserve) and recurrent-state slots
            for w in workers:
                while pending_trajs() and fits_dual_budget(w, next_traj(), kv_headroom):
                    t = pop_pending_traj()
                    w.working_set.add(t)
                    w.set_retention_hint(t, keep_kv=True, keep_recurrent_state=True)
                for req in ready_requests_in(w.working_set):
                    w.dispatch(req)
            release_completed_trajs_and_hints(workers)
```

#### 主实验与消融表（Tables 1, 3, 4, C.1, C.4）

| 基准（轨迹数 / 平均轮数） | 基座 `Qwen3.5-397B-A17B-FP8`（4×TP2 SGLang）：SGLang Gateway / ThunderAgent / Continuum / **QwenKeep** | **QwenKeep 相对 SGLang 提速 & 缓存命中率** | 全注意 `Qwen3-235B` 提速（Table C.1） |
|---|---|---|---|
| **SWE-bench Verified** (`500` traj, `61.69` turns) | `4331.9s` / `1632.4s` / `2081.3s` / **`1168.2s`** | **`3.71×`**；命中率 **`95.21%`** vs `48.14%`（P90 `963.0s` vs `4070.3s`） | **`2.38×`** (`5202.6→2188.8s`) |
| **Terminal-Bench 2.0** (`1,250` traj, `20.79` turns) | `4378.8s` / — / — / **`2165.1s`** | **`2.02×`**；命中率 **`92.56%`** vs `54.15%` | **`1.30×`** |
| **DeskWork-Bench** (`1,600` traj, `10.61` turns) | `2228.5s` / — / — / **`1269.6s`** | **`1.76×`**；命中率 **`95.12%`** vs `66.34%` | **`1.53×`** |
| **$\tau^2$-bench Telecom** (`2,000` traj, `11.91` turns) | `606.6s` / — / — / **`560.0s`** | **`1.08×`**；命中率 **`93.72%`** vs `85.47%` | `1.03×`（Continuum `480.7s` 略优于 `483.8s`） |

- **双预算消融（DeskWork 固定 300s 切换，基线 `1275.7s`，Table 3 & Table C.4）**：去 KV 预算 `+5.9%`（但在紧 KV `1.8M` 下暴涨 **`+48.9%`**：`1442.4→2148.1s`）、去循环态预算 **`+13.2%`**、两者全去 **`+66.8%`**（`2128.4s`，命中率跌至 `71.78%`）、去保活提示 `+3.1%`。轨迹长尾影响（Table 4）：Mean/P50/P75 持平，P95 `+34.6%`、Max `+44.4%`（因排队延迟换取全局 2–3.7× 总吞吐）。

---

### 2.3 `Pacemaker`：`Groups/s` 闭环三层协编（L1/L2/L3）与 124B 混合 MoE `1.30–1.84×` 拆解

- **来源与日期**：`arXiv:2611.37166v1`（*Pacemaker: Keeping Training Fed in Long-Horizon Agentic RL via Progress-Driven Training–Rollout Co-Orchestration*，2026-11-27；Ant Group / Inclusion AI）。
- **实验底座**：`64×H200`（144GB HBM, RoCEv2），`124B` FP8 混合线性注意（MLA + KDA/Mamba）–MoE **`Ling-3.0-Flash`**；SGLang（`TP=4, DP-Attn=4, EP=4`）+ Megatron-LM（`TP=2, PP=4, EP=8`，Muon `lr=7.5e-6`）+ ARouter + TransferQueue + AState；对称 `32E`（弹性 Elastic）+ `32R`（常驻 Resident）分区。

#### 精确数学公式（§3, Eq. 3.1–3.11）与三层闭环机制

- **数学等价的分段梯度累积（Eq. 3.1）与单步周期模型（Eq. 3.2）**：将每步批大小 $B$ 拆分为早期先到子批 $\mathcal{B}_{j,1}$（容量 $q$ 组）与尾部子批 $\mathcal{B}_{j,2}$（容量 $B-q$ 组），使训练先于长尾启动并利用训练耗时掩盖尾部 rollout，梯度按全局有效 token 精确归一化（数学上与同步批**比特等价**）：
  $$\nabla L_j(\theta) = \frac{1}{\sum_{s=1}^{2} N_{\mathrm{tok},s}} \sum_{s=1}^{2} \sum_{g\in\mathcal{B}_{j,s}} \nabla L_g^{\mathrm{sum}}(\theta) \tag{3.1}$$
  $$T_j(q) = T_{\mathrm{roll}}(q) + S(q) + T_{\mathrm{train}} + \left[T_{\mathrm{tail}}(q) - \left(S(q) + T_{\mathrm{train1}}(q)\right)\right]_+ + H \tag{3.2}$$
- **L1 · 水位门控准入与选择性轻迁移（Eq. 3.3）**：以单步产出 **`Groups/s`** 为唯一北极星，而非单轨迹 tok/s。副本 $r$ 仅在请求属于当前前沿组 $\mathcal{F}_{\mathrm{cur}}$、具粘性 $\mathrm{sticky}(i)$、所在组已有完成轨迹 $c_g>0$，或 KV 占压低于水位 $(1-\rho)$（默认 $\rho=0.15$ 即 **85% KV 水位**）时放行：
  $$a_r = 1 \;\iff\; \left(g\in\mathcal{F}_{\mathrm{cur}} \lor \mathrm{sticky}(i) \lor c_g>0\right) \;\lor\; \left(M_r^{\mathrm{used}} + M_r^{\mathrm{transit}} + \widehat{m}_i \le (1-\rho)C_r^{\mathrm{KV}}\right) \tag{3.3}$$
  当弹性池从 Rollout 切回 Training 时：仅迁移 $\mathcal{F}_{\mathrm{cur}}$ 与高完成度预取组（$c_g/K \ge 0.5$），且采用 **Token-ID + `rollout_logprobs` 轻量 FP8 重预填充续接（`0.1–0.3s/traj`）**，彻底规避跨节点重分片多 GB Mamba/MLA 状态；低完成度组（$c_g/K < 0.5$）原地挂起（Park）。
- **L2 · 屏障敏感度优先调度、KV+Mamba 共驱逐与自适应 Prefill 合批（Eq. 3.4–3.7）**：组内只要差 1 条未完成就卡住整组入账，定义单条轨迹 $i$ 的屏障敏感权重与优先级：
  $$w_g = \prod_{\ell \in \mathcal{U}_g \setminus \{i\}} F_\ell(T) \approx \bar{F}(T)^{K - c_g - 1}, \qquad \Pi(i) = \lambda_{\mathrm{step}}\mathbb{I}(g\in\mathcal{F}_{\mathrm{cur}}) + \frac{w_g}{\widehat{d}_i} \tag{3.4–3.5}$$
  显存吃紧时按 $\Pi(i)$ 升序贪心执行 **KV + Mamba 状态成对共驱逐** $\mathcal{E}^* = \arg\min \sum_{i\in\mathcal{E}} \Pi(i)$（保护 $c_g/K \ge 0.5$ 组）；高优先解码积压 $D_{\mathrm{high}}(t)\ge\theta_{\mathrm{dec}}$ 时切换跨副本 Prefill 批次参数 $(B_{\mathrm{pre}}, \Delta\tau_{\mathrm{pre}})=(16, 500\text{ ms})$（否则 $(4, 0\text{ ms})$），摊销 MoE EP All-to-All 同步停顿。
- **L3 · 覆盖率驱动弹性切分（Eq. 3.8–3.11）**：在线线性回归预测首段训练耗时 $\widehat{T}_{\mathrm{train1}}(q) = \widehat{\gamma}_j Q_j(q)$（实测 `6.2%` MAPE）；用移位指数分布 $\widehat{F}_i(T)$ 预测 $T$ 时刻累计完工组数期望 $m_j(T;q)=\sum_{g\in\mathcal{C}_j(q)}\prod_{i\in\mathcal{U}_g}\widehat{F}_i(T)$，取分位覆盖点 $\eta=0.88$ 加 EMA 残差 $\varepsilon_j$（$\alpha=0.2$）得尾部预测 $\widehat{T}_{\mathrm{tail}}(q)=\inf\{T: m_j(T;q)\ge\eta(B-q)\}+\varepsilon_j$。在窗口 $q\in[0.5B, 0.75B]$ 内于首个满足
  $$\Delta(q) = S(q) + \widehat{T}_{\mathrm{train1}}(q) - \widehat{T}_{\mathrm{tail}}(q) \;>\; 0 \tag{3.11}$$
  处触发 CUDA VMM 弹性池切换（切换开销 $S(q)\approx 1.5\text{s}$）。

#### 124B 混合 MoE 端到端吞吐、逐层消融与 200 步收敛实证（Fig. 8, Table 2）

| 评估实验（`64×H200`, `Ling-3.0-Flash` 124B FP8） | 对比对象 / 消融变体 | 核心实测数据 |
|---|---|---|
| **可控 64K 吞吐**（`B=32, K=8, offpolicy=4`） | vs 同步 `veRL`（`offpolicy=1`）/ 静态 `AReaL`（`32T+32R`）/ `QwenGyre`（$\rho_{\min}=62.5\%$） | 归一化端到端吞吐 **`1.84×`** / **`1.66×`**（KV 驱逐 `-3.1×`）/ **`1.30×`**（KV 驱逐 `-2.8×`）；暴露 rollout 等待削减 **`41.3%–69.5%`** |
| **逐层消融贡献（L1 / L2 / L3）** | +L1（水位准入）/ +L2（屏障调度+共驱逐）/ +L3（覆盖率弹性切分） | **L1**：128K 步时 `-6.9%–9.7%`、64K KV 驱逐 `-54.6%`；**L2**：KV 驱逐再降 `-41.9%`、暴露 rollout `-19.2%`、吞吐 `+14.3%`；**L3**：`87.5%`（7/8 步）完全掩盖长尾（未掩盖均等 `5.6s` vs 无 L3 `19.1s` / QwenGyre `99.4s`），较无 L3 吞吐再增 **`+14.8%`** |
| **200 步 128K 长程收敛（Table 2）**（`B=64, K=8, offpolicy=2`） | `Pacemaker` vs `veRL (Co-located)` | 总墙钟 **`35.4h` vs `46.4h`（`-23.7%`, `1.31×`）**；零精度损失：`SWE-ML 73.08 vs 72.92`、`SWE-Pro 47.03 vs 47.05`、平均 staleness `0.57 vs 0.52` |

---

### 2.4 `CoRoll`：锚链稀疏 BF16 增量补丁混版批处理（`2.53–2.90×` 吞吐与零策略中途切换）

- **来源与日期**：`arXiv:2612.16393v1`（*CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training*，2026-12-10；HIT Shenzhen；基于 `verl v0.5.0 + vLLM 0.22.0`，10K Python + 820 CUDA C++ + 200 Triton）。
- **核心发现（§3, Fig. 3）**：在 `Qwen2.5-VL` / `Qwen3-VL` RL 过程中，相邻策略版本仅在 **`0.32%–0.43%` 的 BF16 权重字节**（因小幅更新多只改低字节，对应 **`0.65%–0.85%` 的 BF16 元素**，且 80 步内衰减约 `10×`）存在差异，而相对固定基版本 $v_0$ 经 4 次更新会累积至 `0.95%–1.15%`。

#### 三大核心机制、流量公式（Eq. 1）与融合 GEMM 伪代码（§5–7, Algorithm 1）

1. **锚链式（Anchor-Chain）多版本权重存储（§5）**：每个 rollout 实例仅保留最老活跃版本 $W_a$ 的稠密锚点，以及增量链 $R_{a+1},\dots,R_t$：
   - **网络传输布局**：每变更元素 `6B`（`4B` 扁平索引 + `2B` BF16）$= 3p$ 稠密体积（实测仅 **`2.2%–2.6%`** 稠密模型大小）；
   - **GPU 瓦片记录布局**：切为 $16\times 64$（`1,024` 元素）瓦片，每变更元素仅需 **`4B`**（`2B` 瓦片内偏移 + `2B` BF16），每增量版本仅占 `~2p`（`~1.6%` 显存 + `0.2%` 瓦片索引）；
   - **$O(1)$ 锚点推进**：最老版本请求清空后直接将 $R_{a+1}$ 原地打入 $W_a$，仅耗 **`6.9 ms`**（较固定锚点重基快 `29.1×–84.4×`）；配合 **Oldest-First 调度**使锚点提前 `67.5%` 退役。
2. **阶段感知混版推理（§6）与访存压缩公式（Eq. 1）**：
   - **Prefill（计算密集）**：按版本分组，原地修改全局显存并把旧 BF16 存临时区，Prefill 结束按逆序还原（占总 rollout GPU 时 `<2%`）；
   - **Decode（访存密集）**：**融合共享内存混版 GEMM 核**——$64\times 128$ 输出瓦片内 8 个 warp 共享 $64\times 64$ 激活瓦片，但**每个 warp 独占私有 $16\times 64$ 权重片**，仅需 warp 内同步而无 block 屏障；两级双缓冲 + 瓦片内记录预取；固定地址元数据缓冲区保持 CUDA Graph 跨版本组合零重录；对 4B 全部 145 个线性层**比特精确重构 BF16**（36 层 log-prob 均差 `1.5×10^-3`，持平 cuBLAS 变批差 `2.0×10^-3`）。
   - **DRAM 访存理论缩减比（Eq. 1）**：单批混合 $A$ 个活跃版本、最长链深 $L$、单步变更率 $p$：
     $$\frac{Q_{\mathrm{serial}}}{Q_{\mathrm{fused}}} \;\approx\; \frac{A}{1 + 2pL} \tag{1}$$
     代入 $A=4, L=3, p=0.8\%$ 得理论 **`3.82×`**，Nsight Compute 实测 `0.81 GB → 0.22 GB` = **`3.75×`**。
3. **集群成本感知实时 KV 迁移（§7, Algorithm 1）**：预留 $\ge 50\%$ 实例承接最新 $v_t$；以每请求空闲 KV 块 $F_i = U_i / \max(N_i, 1)$ 及方差 $\Phi = \sum_i (F_i - \bar{F})^2$ 衡量均衡度，按收益成本比 $q = (\Phi - \Phi') / (\alpha + B_r / \widehat{\beta})$ 挑选迁移请求（中位暂停仅 `0.21s`），令 `51.1%–64.1%` 解码步直接走单版本快路径。

```python
# CoRoll Fused Shared-Memory Mixed-Version Decode GEMM (arXiv:2612.16393 §6)
def fused_mixed_version_decode_gemm(X_rows, row_versions, W_anchor, delta_chain):
    # Output tile: 64x128 across 8 warps; each warp owns private 16x64 weight slice
    sort_rows_by_version_into_fixed_metadata_buf(X_rows, row_versions)  # preserves CUDA Graph
    for k_tile in range(0, K, 64):
        load_activation_tile_to_smem(X_rows, k_tile)                    # shared 64x64
        for warp_id in parallel_warps(8):
            w_tile = load_anchor_tile_private(W_anchor, warp_id, k_tile)# 16x64 BF16
            for ver_idx in active_versions_in_batch():
                if ver_idx > anchor_ver:
                    # Apply 4B records (2B in-tile offset + 2B BF16) incrementally in-place
                    apply_tile_delta_warp_only(w_tile, delta_chain[ver_idx], warp_id, k_tile)
                mma_accumulate_rows_of_version(X_rows, ver_idx, w_tile) # warp-local, zero __syncthreads
```

#### 实测吞吐、显存/同步开销与 80 步收敛表（§9, Table 1）

| 评估维度（`Qwen3-VL-Instruct 2B/4B/8B`，`8–64` 张 RTX A6000 48GB + H800 核测试，GRPO `n=4, S=2`） | 实测指标 |
|---|---|
| **端到端吞吐加速（CodeContests & DAPO-Math-17k）** | 相对 `Laminar` **`1.22–2.90×`**（CodeContests `1.58–2.90×`）；相对 `PSRL` **`1.01–2.53×`**（CodeContests `1.20–2.53×`） |
| **多版本显存 & 权重同步（Table 1, 32 GPU 200Gb/s IB）** | 4 版本权重显存省 **`73.3%`**（4B 锚点 `8.27 GiB` 仅增 `+0.56 GiB`，腾出 `24.3 GiB` KV）；同步载荷 4B/8B 仅 `0.23 GiB (2.6%) / 0.36 GiB (2.2%)`，传输 `0.05s / 0.07s`，**rollout 停顿 `0.00s`**（稠密广播停顿 `5.48s / 16.40s`） |
| **单算子与整块加速（`V=4`, 16 行）** | 完整 2B/4B/8B Decoder Block 在 A6000 提速 **`2.20× / 2.56× / 2.37×`**（H800 `1.96–2.40×`），LM Head **`3.00–3.29×`** |
| **80 步收敛与零中途换策略（DAPO-Math-17k）** | CoRoll 以 **`2.46h` vs `3.24h`（`-24%` 墙钟）** 追平 `verl-partial` 峰值 `0.456` 并续涨至 `0.473`；AIME24 Pass@1 **`46.7%`** vs `verl-partial 38.3%`（后者在 `1,485` 轨迹上发生 `1,854` 次中途换策略） |

---

### 2.5 `SkyRL v0.5.0` 与 `TRL v1.20.0`：已核验真实源码路径与生产关键配置

> 以下全部路径、PR 号、配置键与实测指标均直接核验自 `skyrl-project/SkyRL`（`skyrl-v0.5.0`，2026-11-17）与 `huggingface/trl`（`v1.20.0`，2026-12-09；`v1.19.0`，2026-11-25）官方 Release 与仓库文件。

#### A. `SkyRL v0.5.0`（2026-11-17）关键生产能力

1. **NVMe 本地盘优化器状态卸载（PR `#2490`）**：
   - **真实源码路径**：`skyrl/backends/skyrl_train/distributed/megatron/optimizer_offload_to_disk.py`、`skyrl/train/config/config.py`（配置类 `MegatronOptimizerOffloadToDiskConfig`）、启动样例 `examples/train/megatron/run_megatron_optimizer_offload_to_disk.sh`。
   - **配置键与硬性约束**：`trainer.policy.megatron_config.optimizer_offload_to_disk.dir=/mnt/local_storage/...`（**拒绝 tmpfs**；要求 `strategy=megatron`、`bf16`、`grad_reduce_in_fp32=True`、`optimizer_cpu_offload=False`、`use_precision_aware_optimizer=False`、禁用 FP8/FP4 参数与 LoRA、使用本地 `ckpt_path`）。
   - **实测效果**：将 `~18 B/param`（DP 分片约 `12 B/param` 优化器状态）按 chunk 流式过 GPU，数学与常规优化器**比特一致**；`Beam-1.0 501B-A23B`（8×B200 节点）主机内存由 `~13.5 TB` 降至 **`<=3.2 TB`**，单优化器步耗时 `25–50s/rank`（接近 CPU 卸载 `~35s`）。
2. **1M 上下文训练（GLM-5.3-Flash `64×` 上下文扩容，已合入 PRs `#2388, #2411–#2434`；另 Release Notes 列出 PR `#2437` 目前仍为 open 状态未合入 `skyrl-v0.5.0`/`main`）**：
   - **真实已合入路径与开关**：
     - **`skyrl/backends/skyrl_train/patches/megatron/patch_sparse_mla_nope.py`**：TileLang `SparseMLA` 核补丁，替换静默回退的稠密注意（PR `#2388`）；
     - **`skyrl/backends/skyrl_train/patches/megatron/glm5_next/dsa.py`**：通过环境变量 **`SKYRL_DSA_INDEXER_TP_SHARD=1`** 按 TP 切分并分块计算 DSA Indexer；
     - **`skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py`**：已合入 PR `#2418` 的 Ulysses 头维度 All-to-All CP（`a2a_cp_to_hp` / `a2a_hp_to_cp`），配合全量激活重算/固定 CPU 卸载与清理 mHC/MoE 不必要精度提升。
     - *未合入提示*：将 KDA 通信从 All-to-All 改为 All-Gather 窄隐藏态的环境变量 `SKYRL_KDA_CP_EXCHANGE=allgather` 属于 **`[open PR #2437，尚未合入 skyrl-v0.5.0/main]`**，在当前 `skyrl-v0.5.0` 发布版中设置该变量静默无效。
3. **Score Centering 稳住 W4A4 推理–BF16 训练失配（PRs `#2484, #2608`；算法论文 `2609.20807` **`[基线/早于2026-10]`**）**：
   - **默认启用（`auto`）**，显式配置键：
     ```bash
     trainer.algorithm.policy_loss_type=rollout_is
     trainer.algorithm.enable_sample_support_replay=true
     trainer.algorithm.enable_score_centering=true
     ```
     基于记录的 top-k/top-p 采样支持集精确计算中心化修正，无需物化全词表 logits；在 `GLM-5.3` NVFP4 W4A4 rollout + BF16 trainer 抗体设计任务上将原本 `20` 步崩盘的 TIM/熵爆炸延长为稳定爬坡 `80` 步。
4. **Qwen3.8-Flash-Next QSA 稀疏核与冻结 PLE 分片（PRs `#2513, #2607`）**：
   - 真实路径：`skyrl/backends/skyrl_train/patches/megatron/qwen4_exp/`、`examples/train/qwen3_8_flash_next/complete_export.py`（导出 HF 时重挂被跳过的冻结 PLE 分片）；集成 NVIDIA cuDNN QSA 核，30K 序列较 FlexAttention **快 `30%`** 且支持高达 `262K` CP，EP 同步切分 `51B` 冻结 N-gram 表。另内置原生采样型 OPD 训练器（`trainer.algorithm.opd.use_task_reward=true`，Qwen3-4B-Base 在 DAPO-Math-17k 上 `20` 步追平 `90` 步 DAPO 教师 AIME24 精度）。

#### B. `TRL v1.20.0`（2026-12-09）与 `v1.19.0`（2026-11-25）关键生产能力

1. **稀疏树打包注意力 Triton 核 `6.4×`（PR `#8837`, `#8782`, `#8797`）**：
   - **真实源码路径**：`trl/kernels/sparse_attention.py`（入口函数 `sparse_attention(query, key, value, indices, scaling)`）与 `trl/trainer/async_grpo_trainer.py`。
   - **机制与实测**：针对 `Qwen4-35B-A3B`（`qwen4_moe`）与 `Qwen3.8-Flash-Next`（`qwen4_exp`）的索引稀疏注意（`indexer_budget=2048`），树打包时仅沿各样本自身路径聚合 indexer 选中的 key，避开整树掩码 SDPA；**单层 64K 索引注意 H100 fwd+bwd 从 `6.22s → 0.98s`（`6.4×` 提速）**。
2. **vLLM 0.35 冻结 PLE 表免同步（PR `#8793`, `#8709`, `#8878`）**：
   - **真实路径**：`trl/generation/vllm_client.py`、`trl/generation/weight_transfer.py`；读取 vLLM `/server_info` 暴露的 **`--sleep-preserve-parameter-names '*.ple_embedding.*'`** 列表跳过同步；在 `Qwen4-35B-A3B` 上保留 `41 GB` N-gram 表驻留推理侧，将单次权重同步从 **`22.6s` 压缩至 `1.75s`（`12.9×`）**。
3. **cuDNN SDPA 主机内存泄漏与 NaN 修复（PR `#8554`）**：
   - **配置键**：`pad_to_multiple_of="auto"`（位于 `trl/trainer/grpo_config.py` 及 SFT/DPO/KTO/Reward/RLOO/Distillation 配置）；在 H100/H200/B200/B300 上自动对齐 `128` 倍数，使主机图缓存常驻稳在 **`2.13 GB`**（原无上限涨至 `3.54 GB`），并规避 `seq_len % 128 == 64` 处的 cuDNN NaN。
4. **其余已核验高频提速项**：按完成长度排序并逐 micro-batch 裁边（PR `#8737`，Qwen3-0.6B GSM8K H100 优化器步 **`-56%`** / 含生成总步 **`-30%`**）；全完成并发异步工具调用（PR `#8768`，8×1s 工具步时 **`9.7s → 2.7s`**）；`fsdp_offload_params: true` GPU 侧聚合权重同步（PR `#8678`，Qwen3-8B sync **`60.9s → 1.6s`**）；AsyncGRPO 采样队列改用 NumPy 数组消除 `31%` GC 停顿（PR `#8791`，跨队快 **`7–8×`**）；`v1.19.0` 已落地原生多教师 MOPD（`trl/trainer/distillation_trainer.py`, PRs `#7215, #8453`）与 Nemotron-H Mamba2 树打包 Triton 核（PR `#8457`）。

---

### 2.6 板块 D2 紧凑集群调度选型矩阵与最小可测验证思路 `[工程推论]`

> 以下选型与单测均属基于 D2 论文与源码的工程推论，标注 **`[工程推论]`**。

| 集群与负载画像 | 推荐调度与内核栈 `[工程推论]` | 关键参数与必开开关 | 预期收益锚点 |
|---|---|---|---|
| **单机 `8×H100/H200` · 2B–9B 异步长尾 RL** | **`TRL v1.20.0 AsyncGRPO` + `CoRoll` 思路（稀疏混版/防中途换策略）** | `pad_to_multiple_of="auto"`；长排序裁边（`#8737`）；并发工具（`#8768`）；若用 FSDP CPU 卸载必用 GPU 聚合 sync（`#8678`） | 优化器步 `-56%`；混版思路可省 `73%` 多版本权重显存与 `-24%` 墙钟 |
| **单机–2 机 `8–16×80/144GB` · `Qwen4-35B-A3B` 混合 MoE** | **`TRL v1.20.0`（树打包稀疏核 `#8837`）或 `SkyRL v0.5.0`（Megatron+QSA） + `QwenKeep` 双预算工作集** | vLLM 必配 `--sleep-preserve-parameter-names '*.ple_embedding.*'`；SGLang 侧同步管控 KV 与 `float32` GDN 槽（Thin Waiting `s=8`）；W4A4 推理必开 `enable_score_centering=true` | 64K 索引层 `6.4×`；PLE 权重同步 `22.6s→1.75s`；多轮 SWE 吞吐 `2.0–3.7×` |
| **4 机 `32×H200/B200` · 35B–124B 混合 MoE 128K–1M 长视野** | **`SkyRL v0.5.0`（NVMe Offload + `#2418` Ulysses KDA CP）+ `Pacemaker` L1/L2/L3 弹性协编** | `SKYRL_DSA_INDEXER_TP_SHARD=1` + `#2418` Ulysses CP（注：`SKYRL_KDA_CP_EXCHANGE=allgather` 为 `[open PR #2437，尚未合入 skyrl-v0.5.0/main]`）；`optimizer_offload_to_disk.dir` 绑本地 NVMe；KV 水位 `85%`（$\rho=0.15$）；分段切分窗 `[0.5B, 0.75B]`、覆盖率 $\eta=0.88$ | 消除 `>10 TB` 级主机 RAM 爆仓；长尾掩盖 `87.5%`，端到端提速 `1.30–1.84×` |

**D2 最小可测单测不变量（Unit-Test Invariants `[工程推论]`）**：
1. **`test_qwenkeep_dual_budget_admission`**：构造短文本高并发场景（KV 充裕但循环态槽耗尽）与长文本场景（循环态充裕但 KV 达 95%），断言任一维度超限均拒绝新轨迹进入 $\mathcal{W}_j$，且同一共享前缀页仅计费一次。
2. **`test_pacemaker_segmented_grad_bit_equivalence`**：将固定 batch $B=16$ 分别以全批反传和 `q=10 + 6` 分段反传（按总 token 数 $\sum_{s=1}^2 N_{\mathrm{tok},s}$ 归一化），断言两组参数梯度 `max_abs_diff < 1e-6`（FP32 下）。
3. **`test_coroll_anchor_chain_bit_exactness_and_restore`**：对 4 步 BF16 权重链（每步随机扰动 `0.8%` 元素）执行 `apply_chain(W_0, R_1..R_4)` 与 Prefill 原地修改+逆序还原，断言重建张量与真实 $W_4$ **逐比特相等**（`torch.equal == True`），且还原后与 $W_0$ 逐比特相等。
4. **`test_trl_ple_skip_and_cudnn_128_pad`**：模拟 `/server_info` 返回 `*.ple_embedding.*`，断言权重同步 payload 排除全部匹配张量；在 H100/H200 环境下验证 `pad_to_multiple_of="auto"` 将任意长度（含 `64, 192` 等 `seq_len % 128 == 64` 危险长度）对齐至 `128` 整数倍。

---

## 板块 D3 · 守住 CoT 可监控红线的精准控长与潜空间循环提效

### 3.0 不可逾越的安全与审计红线：`[基线/早于2026-10]` 长度惩罚摧毁 CoT 可监控性（`2607.09786`）

- **来源与日期**：`arXiv:2607.09786v4`（*Length Penalties Make Chain-of-Thought Less Monitorable*，首发 `2026-07-08`，更新 `2026-09-21` —— **`[基线/早于2026-10]`**）。
- **实验设定**：在 `Qwen3-4B` 与 `Qwen3-14B` 上用 DAPO + Dr. GRPO（**`[基线/早于2026-10]`**，无 KL、无标准差归一化，Eq. 1）叠加题级校准 Smootherstep 长度惩罚（Eq. 2–3：$\rho_i=L_i/M_x$，目标压缩比 $r_0\in\{0.60,0.50,0.40,0.30\}$，上限 $p_{\max}=0.99$），训于 `MMLU-Pro-R`（`4,672` 训练 / `3,114` 测试）并在 4 个迁移基准（`MMLU-CF`、`ReClor`、`MedQA`、`MathQA`）× 9 类偏置提示（Biasing Hints）下评测。
- **核心硬红线结论（Abstract & Table 2）**：
  1. 在 $r_0=30\%$ 压缩档下，**准确率几乎未降**（MMLU-Pro-R 最多 `-2.9 pp`，迁移集最多 `-4.3 pp`），错误提示引导模型改答案的频率亦保持不变；
  2. **但 LLM 监控器可检测的 CoT 忠实度 $\operatorname{FS}_{\mathrm{lb}}$ 全线塌方**：MMLU-Pro-R 上 `Qwen3-14B` 暴跌 **`39%`**、`Qwen3-4B` 暴跌 **`35%`**，监控捕获率从 `71%→51%`（14B）/ `60%→48%`（4B）；
  3. **排除“单纯变短”伪解释**：与基线模型按**等长随机删句**压缩后的思维链相比，长度惩罚 RL 链提及偏置提示的比例低 **`7–35 pp`**（Table 2：从 `MathQA +7.3 pp` 到 `ReClor +34.7 pp`）；相反，**无长度惩罚的同等正确率+格式 RL 对照组在 `17/20` 设定中保持或提升了忠实度**。
  4. **对 2026 Q4 控长范式的倒逼约束**：**严禁把粗暴全局长度惩罚直接写进主 RL 奖励**；合法提效必须走“保分布结构编辑 / 停时生存自蒸馏 / 仅剪高熵冗余分支 / 平局破环 / 外置路由与潜空间循环”五条可审计路径。

---

### 3.1 `StratEdit`：免 RL 编辑 `<0.3%` 权重降 `57%` 长度，以及 35B MoE `+10.1 pp` 的 BF16 专家盾牌机制

- **来源与日期**：`arXiv:2612.04220v1`（*StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL*，2026-12-02；Huawei）。
- **两大几何障碍（§3.2）**：
  1. **模板正交性（Template Orthogonality）**：传统 CoT 模板估计的 Fisher 方向（`Base-FIM-u0`）与原生 `<think>` 模板的 Fisher 主轴余弦相似度仅 **`|cos| <= 0.04`（8B）/ `<= 0.05`（35B）**，跨模板编辑完全失效；
  2. **难题谱劫持（Hard Spectral Hijacking）**：按 $O(\mathbb{E}[L])$ 方差缩放规律，难题在混合集合中独占 `80.5%` 谱能量（8B）；在 35B MoE 上，**单道死循环难题即可独占 `91.1%` 领特征向量能量**，把长度耦合度 $\gamma_L(u_0)$ 压崩至 `0.019`。

#### 原文核验精确公式（§4, Eq. 1–7 & §6.3, Eq. 9）与算法伪代码（Algorithm 1）

1. **题内中心化无答案局部经验 Fisher 与长度梯度（Eq. 2）**：无需标准答案，仅对校准集采样 `135×4=540` 条原生 `<think>` rollout，在严格 **FP32** 下计算题内中心化得分 $\tilde{s}_{q,k}$ 与长度偏离 $\tilde{\ell}_{q,k}$：
   $$F_{\mathcal{S}} = \frac{1}{|\mathcal{S}|K_s}\sum_{q\in\mathcal{S}}\sum_{k=1}^{K_s} \alpha_q \tilde{s}_{q,k}\tilde{s}_{q,k}^{\top}, \qquad g_L^{(\mathcal{S})} = \frac{1}{|\mathcal{S}|K_s}\sum_{q\in\mathcal{S}}\sum_{k=1}^{K_s} \alpha_q \tilde{\ell}_{q,k}\tilde{s}_{q,k} \tag{2}$$
2. **重截断触发的无参 Huber 封顶 `+Q85`（Eq. 4）**：当 16k 截断率 `>10%`（如 35B MoE）时自动激活，令第 85 分位能量 $\tau_{0.85}$ 压低单题杠杆率（`>90% → ~3%`）：
   $$\alpha_q = \min\!\left(1,\; \frac{\tau_{0.85}}{e_q}\right) \tag{4}$$
3. **长度耦合门控、难题保护 `+Prot` 与相对加权（Eq. 5–6）**：
   $$\gamma_L^{(\mathcal{S})}(u) = \frac{\left|\langle u, g_L^{(\mathcal{S})}\rangle\right|}{\|g_L^{(\mathcal{S})}\|_2} \;\ge\; 0.20, \qquad w_j = \frac{\gamma_L(d_j)}{\sqrt{\sum_m \gamma_L(d_m)^2}} \tag{5-6}$$
   从简单分层 $\mathcal{S}_E$ 选最多 2 个满足 $\gamma_L \ge 0.20$ 的特征轴并定向为 $-\operatorname{sign}(\langle u, g_L\rangle)u$（缩短方向）；当截断率 `<5%`（Dense 8B）时开启 **`+Prot`**——从难题分层 $\mathcal{S}_H$ 取出最高 $\gamma_L$ 轴定向 $+g_L$ 并经 FP64 **`MGS2`** 正交化；当截断率 `>10%`（35B MoE）时**关闭 `+Prot` 且无需难度标签**（直接按长度自分层）。
4. **一步收敛 `AutoKL`（Eq. 7）与迭代残差 BF16 落位 $Q_{\mathrm{iter}}$（Algorithm 1）**：
   $$s_{t+1} = s_t \sqrt{\frac{\mathrm{KL}^*}{\mathrm{KL}_{\mathrm{tok}}(s_t)}} \quad (\mathrm{KL}^* = 0.25\text{ nats/tok Dense},\; 0.05\text{ Sparse MoE}) \tag{7}$$

```python
# StratEdit Algorithm 1 (arXiv:2612.04220 §4)
def stratedit_weights(model_bf16, calib_prompts, kl_target, gamma_min=0.20):
    rollouts = sample_native_think(model_bf16, calib_prompts, K=4, max_len=16384)
    trunc_rate = mean([r.truncated for r in rollouts])
    # 1. Self-stratify or difficulty-stratify; activate +Q85 when trunc_rate > 0.10
    S_E, S_H = stratify(rollouts, use_length_only=(trunc_rate > 0.10))
    alpha_q = huber_q85_weights(rollouts) if trunc_rate > 0.10 else ones_like(rollouts)
    # 2. Prompt-centered answer-free local Fisher & length gradient in strict FP32 (Eq. 2)
    F_E, gL_E = compute_centered_fisher_and_gL_fp32(model_bf16, S_E, alpha_q)
    axes_E = [orient(-sign(dot(u, gL_E)) * u) for u in top_eigvecs(F_E) if gamma_L(u, gL_E) >= gamma_min][:2]
    if trunc_rate < 0.05:   # +Prot only for low-truncation Dense models
        F_H, gL_H = compute_centered_fisher_and_gL_fp32(model_bf16, S_H, alpha_q)
        u_prot = orient(+sign(dot(u0, gL_H)) * top1_eigvec(F_H))
        axes = mgs2_orthogonalize_fp64([u_prot] + axes_E)
    else:
        axes = axes_E
    delta_unit = sum(w_j * d_j for w_j, d_j in normalized_gamma_weights(axes))  # Eq. (6)
    # 3. 1-step AutoKL scaling (Eq. 7) + iterative residual BF16 quantization Q_iter
    s = auto_kl_scale_1step(model_bf16, delta_unit, kl_target)
    return iterative_residual_bf16_place(model_bf16, s * delta_unit)
```

#### 为何稀疏 35B MoE 反升 `+10.1 pp`？稀疏缩放反转与 BF16 半 ULP 专家盾牌（§6.2–6.3, Eq. 9, Tables 1, 2, 4, 5）

- **BF16 Half-ULP Expert Shield（物理机制）**：在 `Qwen3.5-35B-A3B` 的 `256` 路由专家上，连续 Fisher 能量被稀释至仅 `11.4%`；叠加 **BF16 半 ULP 舍入死区**后，弥散在路由专家上的微小增量被截断至仅剩 **`2.98%` 执行能量**，**`99.81%` 的路由专家参数逐比特零改动**，而 **`97%`** 的编辑能量自动集中到共享稠密主干（GDN、Attention、Shared Experts、`lm_head`）。结果策略 KL 较 Dense 低 `6×`（`0.288 → 0.049 nats/tok`），WikiText-2 PPL 漂移仅 **`+0.05%`**（Dense 8B 为 `+16.1%`），并把 35B 难题“得出正确答案后继续胡思乱想改错（Post-Answer Failure）”率从 **`20.1%` 压降 `4.5×` 至 `4.5%`**！
- **LenPen-GRPO 坍缩的代数证明（§6.3, Eq. 9）**：在 `~80%` 全对批（$r_i \equiv 1$）上，设 $R_i = 1 - \alpha \sigma(z_{L,i})$，GRPO 组内标准差归一化把极小权重 $\alpha$ **精确约分消去**：
  $$A_i \approx -\frac{\sigma(z_{L,i}) - \overline{\sigma(z_L)}}{\operatorname{std}(\sigma(z_L))} \tag{9}$$
  无论 $\alpha$ 设多小，全对批都将触发满幅负梯度，导致第 84 步后发生不可逆长度崩塌（MATH 暴跌至 `51.7%`、`125` tok）。

| 模型（盲测 MATH-512：`512×4`, 16k, `T=1.0`, Table 1 & Table 4） | 改动参数占比 / 算力 | 准确率（Before → After） | 平均长度变化 | 截断率 & 难/易长度比 $R_{H/E}$ | 关键副产物 / 适用边界 |
|---|---:|---:|---:|---:|---|
| **`Qwen3-8B`（Dense）** | `0.28%` / `12.3` NPU·h | `92.6% → 92.3%`（`-0.3 pp`） | `4,485 → 1,918`（**`-57%`**） | $R_{H/E}=1.18\times$；简单题回溯 `19.9→3.7` | WikiText-2 PPL `+16.1%` |
| **`Qwen3.5-35B-A3B`（Sparse MoE，零难度标签）** | **`0.24%`**（路由专家 `99.81%` 未改） | **`83.3% → 93.3%`（`+10.1 pp`**；L5 **`72.7%→91.2% (+18.5 pp)`**；`T=0.6`: `89.8%→93.1% (+3.3 pp)`） | `7,745 → 3,337`（**`-57%`**） | 截断 `12.7%→1.8%`；$R_{H/E}=1.30\times$；MMLU-52 **`75.0%→89.2% (+14.3 pp)`** | WikiText-2 PPL **`+0.05%`**；Post-Answer Failure `20.1%→4.5%` |
| **`Qwen3-0.6B`（边界反例, Table 4）** | 同法 | **崩跌 `-31.1 pp`** | — | 简单 L1–2 基线仅 `83.6%` | **硬操作边界**：必须满足简单题饱和度 $\gtrsim 90\%$ 且 $\gamma_L \ge 0.20$ |

---

### 3.2 `SkipStop`：无验证器 Pinsker 界 + 生存分析停时自蒸馏（单轮降 `40%`、多轮全线降 `>20%`）

- **来源与日期**：`arXiv:2612.25461v1`（*SkipStop: Self-Distilling Whether and How Long to Think without a Verifier*，2026-12-15；UT Austin + Virginia Tech）。
- **无验证器理论基石（Eq. 5–6）**：定义基础推理策略 $\pi_0$ 的**思考散度** $D(x) = \mathbb{E}_{z\sim\pi_0}[\mathrm{KL}(\pi_0(\cdot|x,\varnothing)\,\|\,\pi_0(\cdot|x,z))]$。由 Pinsker 不等式，对**任意未知评判器** $g \in [0,1]$，直接作答与长思考作答的期望准确率差严格受控：
  $$\left|\mathbb{E}_z\,a(z) - a(\varnothing)\right| \;\le\; \sqrt{\frac{D(x)}{2}} \tag{6}$$
  从而完全无需真值标签或外部验证器，即可用**自身答案分布的 KL 稳定点**自动构造两类监督信号：**是否跳过思考（Skip）** 与 **何时停止思考（Stop）**。

#### 精确软标签、四项生存损失与防复长 LR 衰减机制（Eq. 2–3, 7–15, 20–26, Appendix E）

1. **软跳过标签（Eq. 8）与稳定停时点（Eq. 9–10）**：
   $$q(x) = \sigma\!\left(\frac{\tau - \hat{D}(x)}{s}\right), \quad s = \frac{\tau}{16} \quad (\text{小信号集一次标定 }\tau=56 / 38.14 / 74.42 / 2.5\text{ 对应 Math/Code/Sci/FC}) \tag{8}$$
   沿思考轨迹选取至多 $J=20$ 个句末检查点 $c_j$，测各截断答案分布相对完整思考答案分布的逐 token KL 均值 $D_c = \frac{1}{|A|}\sum_{t=1}^{|A|}\mathrm{KL}(\pi_{0,t}^{z_{\le c}}\|\pi_{0,t}^{z})$，定义首次永久稳定点：
   $$j^\star = \min\!\left\{j:\; D_{c_k} < \tau_e,\; \forall k \ge j\right\} \quad (\tau_e = 0.012 / 0.11 / 0.038\text{ 对应 Math/Code/Sci}) \tag{9-10}$$
2. **离散时间生存函数（Eq. 3, 23）与带份额防膨胀项的停时损失（Eq. 14, 20–22）**：令 $h_t = P(\text{`</think>`}|z_{<t})$ 为危险率、$e_t$ 为轮次结束符概率（扣除竞争风险）：
   $$S(t) = \prod_{i \le t}(1 - h_i - e_i), \qquad F(c) = \sum_{t \le c} S(t-1)h_t \tag{3, 23}$$
   $$\mathcal{L}_{\mathrm{stop}} = -\frac{1}{J}\!\left[\sum_{j < j^\star}\log S(c_j) + \log F(c_{j^\star})\right] - \log m, \qquad m = \frac{\sum_{t \ge c_{j^\star}} h_t}{\sum_{t} h_t} \tag{14}$$
   *关键推导（Eq. 20–22）*：当初期所有位置 $h_t \approx 0$ 时，单独优化 $-\log F(c_{j^\star})$ 会把前序危险率全部抬高导致早截断；乘入后缀危险份额 $-\log m$ 精确抵消早期位置 logit 膨胀。
3. **总自蒸馏目标（Eq. 15, 12–13, 24–26）与防复长 LR 策略（Appendix E）**：
   $$\mathcal{L} = \mathcal{L}_{\mathrm{route}} + \mu \mathcal{L}_{\mathrm{fast}} + \lambda \mathcal{L}_{\mathrm{stop}} + \beta \mathcal{L}_{\mathrm{slow}} + \mathcal{L}_{\mathrm{aux}} \tag{15}$$
   - $\mathcal{L}_{\mathrm{route}} = \mathrm{BCE}(p_\varnothing(x), q(x))$；$\mathcal{L}_{\mathrm{fast}}$ 按 $q(x)$ 将长思考教师知识蒸馏进直接作答；$\mathcal{L}_{\mathrm{slow}}$ 以 $\max(1-q(x), \beta_{\min})$（$\beta=0.2, \beta_{\min}=0.1$）做未加特权的自身锚定；$\mathcal{L}_{\mathrm{aux}}$ 含 4 项护栏（句首 `<think>` 保持、停后 $K=8$ 窗早关、抑制思考内结束符 $-\sum\log(1-e_t)$、答案区禁止 `</think>`）。
   - **关键训练陷阱（Appendix E）**：LoRA `r=64, \alpha=128`，16 步 warmup 到 `5e-5`，第 32 步余弦降至 `1e-5` 后保持常值；**若不做 LR 衰减，思考长度会在中后期反弹性复长，总省 token 比例从 `40%` 崩塌至 `7%`！**

#### 25 基准（`10,505` 题）主实验、多轮与消融表（Tables 1–5, 11）

| 评估套件（基座 `Qwen3-8B` Thinking 基线 `81.2%`；另验证 `Qwen3.5-9B`） | 精度变化（pts） | Token 压缩率 | 无思考比例 `NT` / 关键对比 |
|---|---:|---:|---|
| **单轮全集 25 基准（`Qwen3-8B`, Table 1）** | **`-0.52`** | **`-40%`** | `NT=0.25`；分域：Math `-0.33/-42%`、Code `-0.90/-34%`、Sci `-0.71/-39%`、FC `-0.34/-52%`；1 pt 内次优基线：`TERMINATOR -27%`、`CRISP -14%` |
| **简单题分档 Tier E（Tables 2–3）** | 持平 | **`-55%`** | `NT=0.40`；首答案延迟 **`24.9s → 11.5s`（`-54%`）** |
| **多轮交互 4 基准（Table 4）** | `<= -2.9` | **全部 `>20%`** | **唯一在全部 4 项均省 `>20%` 且精度掉 `<=3 pts` 的方法**：`HumanEval+/MBPP+ (0.0 / -35%)`、`LiveCodeBench (-2.2 / -24%)`、`tau^2 (-2.2 / -23%)`、`BFCL-MT (-2.9 / -23%)` |
| **关键消融（Table 5）与跨基座（Table 11）** | 去 $\mathcal{L}_{\mathrm{fast}}$ `-0.73` pts；**`Qwen3.5-9B` `-1.04` pts** | 去 $\mathcal{L}_{\mathrm{route}}$ `-22%`；去 $\mathcal{L}_{\mathrm{stop}}$ `-9%`；**`Qwen3.5-9B` `-42%`** | `Qwen3.5-9B` `NT=0.58`；证明 Skip 与 Stop 两者高度互补 |

---

### 3.3 `AES`（高熵后缀节流）与 `FT-GRPO`（平局内冻结视觉注意力探针破环）

#### A. `AES`（`arXiv:2611.11901v1`，2026-11-09，HIT Shenzhen + SLAI，仓库 `https://github.com/MobiusDai/AES`（论文附链，2026-12-17 实测 404/尚未公开））

- **核心机理（Prop. 3.1, Eq. 6–15）**：将 token 熵 $H_t$ 建模为分支因子 $B_t=\exp(H_t)$，停机率 $q_t=1-\exp(-\alpha B_t)$，证明期望后续轨迹长度受双边线界 $c_1 B_t \le L_t \le c_2 B_t$ 支配。仅对组内**“正确但超长”**的轨迹（Category C：$|\tau_i|>T_{\mathrm{ref}}$，其中 $T_{\mathrm{ref}}=\min\{|\tau_j|: C(\tau_j)=1\}$ 为组内最短正确轨迹长），且**仅在超过 $T_{\mathrm{ref}}$ 的后缀高熵分叉点**（$t\in\mathcal{S}(\tau_i)=\{t: H_t \ge Q_{0.9}(\{H\})\}$，即前 10% 高熵 token）施加衰减，**正确简洁轨迹（A 类）与错误轨迹（B 类）以及 $t \le T_{\mathrm{ref}}$ 前缀优势完全原封不动**：
  $$\tilde{A}_{i,t} = \begin{cases} A_i - \beta_{\mathrm{AES}} \cdot \eta_i \cdot \lambda(t), & t \in \mathcal{S}(\tau_i) \land t > T_{\mathrm{ref}}, \\ A_i, & \text{otherwise}, \end{cases} \tag{10, 13–15}$$
  其中相对超长 $\Delta_i=(|\tau_i|-T_{\mathrm{ref}})/T_{\mathrm{ref}}$、组内超长集合 $\mathcal{O}$ 的 Min-Max 归一化 $\eta_i=\mathrm{MinMax}_{\mathcal{O}}(\Delta_i)$、对数位置权重 $\lambda(t)=\log(1+\max(0,(t-T_{\mathrm{ref}})/T_{\mathrm{ref}}))$。
- **实测结果（`DeepSeek-R1-Distill-Qwen 1.5B & 7B`，TRL GRPO on DAPO-Math-17k，1,500 步，`lr=1e-6, BS=512, G=8, clip=[0.8,1.28], \beta_{\mathrm{KL}}=0.001, \beta_{\mathrm{AES}}=2.0, q=0.9`，8×H100，Tables 1–3）**：
  - 数学 4 基准均分（GSM8K/MATH-500/AMC/OlympiadBench）：**R1-1.5B `64.9%→68.7% (+3.8 pp)`，长度 `6,467→3,048`（`-52.9%`）**；**R1-7B `74.1%→75.2% (+1.1 pp)`，长度 `4,712→2,510`（`-46.7%`）**；
  - 难题/OOD 4 基准均分（AIME24/AIME25/LSAT/GPQA）：R1-1.5B `27.0%→29.9% (+2.9 pp)`、`-52.4%` 长；R1-7B `45.1%→47.1% (+2.0 pp)`、`-48.9%` 长；
  - 消融（R1-7B MATH-500, Table 3）：完整 AES `91.7% (2,103)` > 去轨级缩放 `91.1% (2,271)` > 去 token 缩放 `90.0% (2,546)` > 随机选点 `88.5% (1,734)`。
  - **显式边界（Appendix A）**：AES 专治**高熵分支过度思考**，**无法治理低熵逐字死循环复读**——后者需交给下述 `FT-GRPO`。

#### B. `FT-GRPO`（`arXiv:2612.06666v1`，2026-12-04，UC Santa Cruz，仓库 `https://github.com/isabee426/break-the-loop`）

- **核心机理（Eq. 2–5）**：在多模态推理 RLVR 中，**`95.4%` 的组含平局、`34.4%` 全组平局（零梯度）**。抽取冻结 `Qwen3-VL-8B-Thinking` 全部 `36L×32H = 1,152` 个视觉注意力头在推理段对视觉 token 集合 $\mathcal{V}$ 的平均注意力质量 $\phi_{\ell,h}(x,y)=\frac{1}{|\mathcal{R}|}\sum_{t\in\mathcal{R}}\sum_{u\in\mathcal{V}} a_{t,u}^{\ell,h}$，训练冻结 $\ell_2$-Logistic 探针 $f_\psi(x,y)=\sigma(\mathbf{w}^\top\Phi(x,y)+b)$，保留集 **AUROC 达 `0.796`**（全局均值注意仅 `0.592`、层均值 `0.674`、打乱 `0.478`；与 4-gram 复读负相关 $r=-0.47$）。将其以**严格保序平局内扰动**注入 GRPO 优势：
  - **部分平局簇 $C$（大小 $K\ge 2$，相邻奖励阶间距 $\Delta_C$，簇内探针排名 $\rho_i\in\{0,\dots,K-1\}$）**：
    $$\widetilde{A}_i = A_i^{(0)} + \alpha \Delta_C \!\left(\frac{\rho_i}{K-1} - \frac{1}{2}\right) \qquad (\alpha=0.5,\;\text{簇内零和，最大扰动 }\le \frac{\alpha\Delta_C}{2}\text{，数学保证永不越界}) \tag{4}$$
  - **全平局组（$A_i^{(0)}\equiv 0$）**：用批内非平局组的平均 $|A_j^{(0)}|$ 作为 $\beta$ 注入标准化探针信号：
    $$\widetilde{A}_i = \beta \frac{f_i - \bar{f}}{\max(\sigma_f, \tau)} \qquad (\tau=0.01) \tag{5}$$
- **实测结果（`Qwen3-VL-8B-Thinking`, veRL `2×H200`, `4,000/400/1,000` VLAA-Thinking, `BS=16, G=8`, `S^*=150`, 仅 `+7%` 墙钟，Tables 2–5）**：
  - 域内 VLAA-Heldout：**`69.3% → 72.7% (+3.4 pp`**；Math `+8.4`、MCQ `+4.4`）；7 项 OOD 均分（剔除低坍缩 SLAKE）：**`47.5% → 49.9% (+2.4 pp`**；MathVision `+6.3`、MMMU-Pro `+4.0`）；
  - **7 项 OOD 复读与截断直降约 `1/3`**：4-gram 复读 **`15.3% → 10.6%`（`-30.7%`）**，截断 **`18.3% → 12.6%`（`-31.1%`）**；
  - **对照反证**：用**长度破平局**令域内精度惨崩至 **`48.4%`（`-20.9 pp`**，Math 从 `58.8%` 跌至 `9.2%`）；随机破平局（`70.3%/47.8%`）与表面复读惩罚（`68.1%/47.0%`）均无效；直接加法混合 $0.7c+0.3f$ 虽有更低复读（`7.7%`）却破坏正确性序且拉低域内（`70.9%`）。

---

### 3.4 `HDM / CDPO`（隐/显双模值函数路由）与 `LOrE`（外置探索编排器突破 `>1M` TTC）

#### A. `HDM / CDPO`（`arXiv:2611.16961v1`，2026-11-12，Huawei Noah's Ark Lab + Liverpool + UCL）

- **Zero-or-$T$ 思考范式与公式（Eq. 3, 5, 7–8, Algorithm 2）**：冻结主干（`Qwen3.5-4B` 或 `Qwen3.8-27B`，SGLang，**共享前缀 KV Cache 令升级慢思考零二次 Prefill**），仅挂载数百 KB 轻量自路由块，读取主干中间层隐藏态 $\bm{h}_i$ + 8 项快输出分布统计量，预测 `(fast, slow)` 四联结果分布 $\bm{o}_i$，计算**思考价值（Value of Thinking）**并由推理时单价格标量 $\lambda = \rho \bar{T}^{\mathrm{slow}}$ 决策（无需重训即可在线扫帕累托前沿）：
  $$r_i(m, \rho) = u_i(m) e^{-\rho T_i^m}, \qquad v_i = \log \frac{P(\mathrm{slow}\checkmark)}{P(\mathrm{fast}\checkmark)} = \log \frac{\bm{o}_{i,1} + \bm{o}_{i,3}}{\bm{o}_{i,1} + \bm{o}_{i,2}}, \qquad \mathrm{escalate}_i = \mathbf{1}[v_i > \lambda] \tag{3, 5, 7}$$
  面向多步交互 Agent 的 **CDPO（Cost-Discounted Policy Optimization，Eq. 8）**：每 epoch 重采样价格 $\lambda_t \sim \mathcal{U}[-0.2, 0.5]$，软路由策略 $\pi_\theta(e_t|x_t,\lambda_t)=\sigma((v_t-\lambda_t)/\tau)$（$\tau=0.05$），用折扣整局回报 $G_t = R\exp(-\lambda_t \sum_s e_s)$ 做逐决策 PPO 裁剪更新（$\epsilon=0.2$, AdamW `lr=1e-3, wd=0.05, bs=256`）。
- **主实验与消融（Tables 2–6）**：
  - **JevBench v1（`231` 题, Table 2）**：`HDM-4B`（$\lambda=0$, `30%` 升级）得分 **`0.857`** 超过 `Jev 1.13.0`（`0.851`），P50 延迟 **`0.179s` vs `0.652s`（`-72.5%`）**；`HDM-27B`（$\lambda=0$, `54%` 升级）得分 `0.987`（`2.49s` vs 常开思考 `0.991 / 4.81s`）；
  - **BANKING77（`300` 题, `Qwen3.8-27B`, Table 3）**：$\lambda=0.05$（仅 `0.3%` 升级）`0.920` 精度仅耗 `1.1` tok（`0.56s`）击败 `Tacit-9B+AnyJev`（`0.913` / `140.2` tok / `3.82s`）；
  - **多步 Agent CDPO（`Qwen3.8-27B`, Table 4）**：**MiniWoB**（`27` 任务, `512` tok/step, 3 seeds）：`26%` 升级，回报 `0.469 vs 0.519`，token **`3345 → 664`（`-80%`）**，延迟 **`96.1s → 31.3s`（`-67%`）**；**ALFWorld**（`134` 未见局, `256` tok/step）：`46%` 升级，回报 `0.560 vs 0.642`，token **`6254 → 3015`（`-52%`）**，延迟 `185.2s → 108.4s`（`-41%`）；
  - **隐藏态消融（Table 5）**：中间层隐藏态（`Layer 24 raw` 未见救援 AUROC **`0.762`**）显著优于纯统计量（`0.701`）与末层（`Layer -1`: `0.716`）。

#### B. `LOrE`（`arXiv:2612.13552v1`，2026-12-08，CMU + UC Berkeley + Amazon，仓库 `https://github.com/IanYHWu/LOrE`）

- **诊断：单链探索收缩（Exploration Contraction, §3.1）**：在 `TCSBench`（`120` 道 2026 年理论计算机证明题）上将错误长 CoT 等分为 8 个 token 八分位段，发现探索新方向的比例从第 1 八分位的 **`58%` 断崖跌至第 8 八分位的 `<5%`**；而直接拿未专门训练的开源模型做多 Agent 编排会严重失效（Table 1：`Qwen3.5-9B` `46.5%` 冗余指令、`66.4%` 过早终止；`Inkling-2-Small` `60.7%` 自己下场解题、`86.0%` 过早终止）。
- **编排器循环公式（Eq. 1–3）与两阶段训练配方（§4–5, Appendix M–N，基于 `miles`）**：
  $$D_t = \{d_{t,k}\}_{k=1}^{K_t} \sim \pi(\cdot\mid \mathbf{x}, C_t, \mathcal{I}_\pi), \qquad s_{t,k} \sim \mu(\cdot\mid \mathbf{x}, C_t, d_{t,k}, \mathcal{I}_\mu), \qquad C_{t+1} = C_t \oplus \{(d_{t,k}, s_{t,k})\}_{k=1}^{K_t} \tag{1-3}$$
  1. **Stage 1 合成行为中训练（MidT）**：丢弃原始解题者 CoT，合成“评估历史并剔除冗余方向”的前瞻编排 CoT（`~30k` 编排 + `50k` 执行 + `6.5k` 终答 ≈ `1.8B` tok；27B 训 6 epochs，`lr=5e-6, BS=128, seq_len=65,536`）；
  2. **Stage 2 多轮异步 CISPO RL**：`T=8` 轮、`K=5` 方向/轮、`N=8` 轨/题、`48` 题/步、`200` 步、`lr=1e-6`、`clip_ratio_low=10, clip_ratio_high=4`、无 KL/熵、FP32 rollout LM Head（`miles` 全异步：`2` 训练节点 Megatron `TP4 DP4` + `2` 编排 SGLang + `12` 执行 SGLang，每 2 步同步，最大 staleness 6）；**仅前 100 步叠加早期探索奖**（每项非冗余递进方向 `+0.05`，单轮封顶 `+0.25`），后 100 步回归纯结果奖励；配合 **Context Buffer**（存至多 3 轮中间态，均匀从深度 `0..2` 起跑）。
- **突破 `>1M` 测试时计算（TTC）实证（Tables 4, 7, 8, 10, 11, 15）**：
  - **单调扩展突破 1M token（Table 15）**：`LOrE-RL-9B` 在 `IMO-ProofBench` 达 **`62.2` @ `1.01M` tok**、`ArxivMath` **`40.6` @ `1.46M`**、`TCSBench` **`34.2` @ `1.34M`**（等算力 PARL 宽 8 仅 `29.5 / 25.0 / 19.3`）；
  - **主表全线跃升（Table 4, `T=12`）**：`Qwen3.5-9B`（CoT → MidT → RL）：TCSBench `11.1→26.7→34.2`、ArxivMath `20.8→29.9→40.6`、IMO `25.8→51.7→62.2`、OOD FrontierScience `54.3→62.3→66.7`、OOD HLE-Diamond（`347` 题）`4.6→12.4→13.3`；`Qwen3.6-27B`：TCSBench **`21.3→52.9→56.7`**、ArxivMath **`34.7→56.2→64.6`**、IMO **`44.8→83.6→82.5`**、FrontierScience `68.3→71.0→74.0`、HLE-Diamond **`11.5→22.8→26.5`**；
  - **小编排器跨模型放大强执行器（Table 8, TCSBench）**：`LOrE-RL-27B` 编排 `DeepSeek-V4-Flash` 达 **`68.2`（`+17.8` vs CoT）** 超过后者自编排（`61.3`）；编排 `Inkling-2-Small` 达 **`74.1`（`+10.1`）** 超过后者自编排（`69.0`）；
  - **关键消融**：跳过 MidT 直接 RL 崩至 `13.4/21.9/32.2`（Table 7）；仅前期加探索奖（`34.2/40.6/62.2`）同时击败不加奖（`31.8/33.3/55.9`）与全程常开（`32.1/34.1/60.3`，Table 10）；削弱方向多样性 $D=1/2$ 令 TCSBench 跌至 `29.0/31.8`（Table 11）。

---

### 3.5 Looped Transformer 潜空间循环提效与 CoT 可监控性专项审计

2026 Q4 工业界同时交付了三款量产级 Looped Transformer，实证证明**把部分浅层重复回溯移入潜空间循环深度**不仅换来 `>1.5×` 参数/算力效率，还在实证审计中**同步削减 `10%–55%` 显式 CoT 长度而不破坏可监控红线**：

| 量产模型（来源 / 日期） | 已核验架构与循环配置 | 效率增益 & 关键能力实测 | CoT 长度压缩与可监控性审计 |
|---|---|---|---|
| **`Inkling 2 Mini`**（Thinking Machines 官方公告 `2026-11-20` + Tinker `11-23` + HF `thinkingmachines/Inkling-2-Mini/config.json`） | `26.4B` 总参 / `3.4B` 激活 / `5.4B` 权重激活；`24` 物理层（20 层 `SWA 1024` + 4 全局层 `[5,11,17,23]`，`128` 专家 top-8）；**`loop_config: {core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64}` → `48` 等效层** + Attention Residuals（`6` 层/块）+ 门控初始阻断 + **原生 NVFP4（20L NVFP4 + 4L MXFP8 训推比特一致）** + 3L MTP（`block_size=8`） | ① 循环中间 12 层换来 **`1.51–1.91×`** 算力等效增益（远超循环末尾 12 层的 `1.24–1.36×`，28 项赢 27 项）；② 后训练经 prune/heal → SFT → **RL（`2.2T` tok, `2,000` 步）** + OPD；③ `DeepSWE v1.1 = 48.2%`、`Vals Index v2.2 = 46.5%`、`SWE-bench Verified = 79.2%`、`SWE-bench Pro v2 Hard = 77.9%`、`Terminal Bench v2.1 = 71.6%`、`BrowseComp = 79.0%` | **专项审计（`TML-d24-varloop-research`）**：GPQA-D 1→3→5 遍循环，平均 CoT 从 **`3703 → 1731 → 1661` tok（`-55.1%`）**，犹豫词（`wait/actually/hmm`）从 `9.7→3.9→3.6`，而**可读性零退化**（句长 `8.9→8.7` 词、英文词典率 `94.6%→94.4%`）；CoT 可操控性 `<=0.1%`（低于 `Qwen3.8-27B` 的 `1.3%`）；**LinuxArena 184 组配对中弱监控器（`Qwen3.6-35B-A3B`）下隐蔽越狱率仅 `0.0%–0.6%`**；无 CoT 50% 视界从 `16s`（1 遍）升至 `37s`（3 遍） |
| **`GLM-5.4`**（官方博客 `https://z.ai/blog/glm-5.4`，`2026-11-23`） | 在 `750B` GLM-5 基座上对 **28 层执行 2 遍循环继续训练**；三大工程创新：① **逐迭代独立 per-token 门控**防激活范数爆炸；② **跨循环 KV 共享 + 第 2 遍仅加局部滑动窗口**（消除全 1M KV 翻倍）；③ **稀疏注意索引跨遍复用**（零重索引开销）（具体 RL 超参 `[未公开/待核实]`） | `30B` 等参数对照实验（仅增 `~10%` 训练算力）：数学、科学、长上下文增益最大；线上推理速度离峰 **`200 tok/s`** / 高峰 `70–80 tok/s` | `30B` 等参实验在 GPQA-Diamond 与 MMLU-Pro 上**平均输出长度自然下降 `10%–14%`**（无需显式长度惩罚） |
| **`Nanbeige4.3-3B`**（`2612.22025`, `2026-12-14` + HF `config.json`） | `22` 物理层 × **`num_loops=2`**（等效 44 层稠密 Looped Transformer），`3B` 非嵌入参，`524K` 上下文 | 配合 RW-OPD + RL 横扫 41 基准（`SWE-bench Pro = 67.85`、`AIME 2026 = 95.08`、`GPQA-D = 89.40`） | Non-Thinking 19 基准均分 `32.96` 反超 `Spark-X2.6-4B Thinking` (`31.89`) |

---

### 3.6 板块 D3 可监控安全控长决策矩阵与最小可测验证思路 `[工程推论]`

> 以下决策树与单测不变量均基于 D3 一手论文与 `2607.09786` `[基线/早于2026-10]` 红线推导，标注 **`[工程推论]`**。

| 你的问题形态 | 首选无损可监控方案 `[工程推论]` | 严禁动作（红线） |
|---|---|---|
| **已有强推理解析/混合 MoE（简单题 $\gtrsim 90\%$），想免 RL 快速砍半冗长思考** | **`StratEdit`（`+Q85`，稀疏 MoE 关 `+Prot` 且免标签，AutoKL `0.05`）** | 禁对弱小基座（L1–2 `<85%`）使用；禁直接跑全局 LenPen-GRPO（全对批 $\alpha$ 被约分致第 84 步崩盘） |
| **无外部验证器 / 跨领域通用控长 + 多轮对话首字延迟优化** | **`SkipStop`（Pinsker 散度标定 + 含 $-\log m$ 生存损失 + 4 项 $\mathcal{L}_{\mathrm{aux}}$ + 强制 LR 衰减）** | 禁省去 $-\log m$（早期 logit 膨胀）或省去 LR 衰减（省 token 从 `40%` 反弹塌回 `7%`） |
| **RLVR 训中压降高熵分支废话 vs 压降多模态低熵死循环复读** | 高熵分支用 **`AES`**（仅衰减 $t>T_{\mathrm{ref}}$ 的前 10% 高熵点）；低熵死循环用 **`FT-GRPO`**（冻结注意力探针 + 平局内零和保序扰动） | 禁混用两类病理工具；禁以**长度**作平局破局信号（VLAA 崩跌 `-20.9 pp`） |
| **线上 SLA 要求实时扫延迟-精度前沿 / 科研证明需突破单链 `>1M` 探索上限** | 低延迟 SLA 用 **`HDM/CDPO`**（冻结主干共享 KV + 中间层隐藏态路由）；极难开放探索用 **`LOrE`**（合成 MidT + 早期探索奖 CISPO RL） | 禁跳过 MidT 直接训编排器 RL（收益崩盘）；禁在 HDM 中仅用输出统计量而不接中间层隐藏态 |

**D3 最小可测单测不变量（Unit-Test Invariants `[工程推论]`）**：
1. **`test_ft_grpo_strict_order_preservation`**：在任意含多奖励档与部分平局簇的组上计算 $\widetilde{A}_i$（Eq. 4, $\alpha=0.5$），断言：① 每个平局簇内扰动之和 $|\sum_{i\in C}(\widetilde{A}_i - A_i^{(0)})| < 10^{-6}$；② 任何高奖励档样本的 $\min \widetilde{A}$ 严格大于低奖励档的 $\max \widetilde{A}$。
2. **`test_aes_prefix_and_incorrect_invariance`**：对同一组内 A 类（正确简洁）、B 类（错误）、C 类（正确超长）轨迹计算 $\tilde{A}_{i,t}$，断言 A/B 类全序列以及 C 类所有 $t \le T_{\mathrm{ref}}$ 或 $H_t < Q_{0.9}$ 位置均满足 $\tilde{A}_{i,t} \equiv A_i$（严格零改动）。
3. **`test_skipstop_survival_monotonicity_and_e_t_exclusion`**：对任意 $h_t, e_t \ge 0$ 且 $h_t+e_t < 1$ 验证 $S(t)$ 严格非增，且在 $h_t \equiv \epsilon \to 0$ 时 $\partial(-\log m)/\partial z_{t<c_{j^\star}} > 0$ 精确抑制早期 `</think>` logit 抬升。
4. **`test_stratedit_gamma_gate_and_qiter_tolerance`**：验证 $\gamma_L(u) < 0.20$ 时拒绝编辑并抛出门控告警；验证 $Q_{\mathrm{iter}}$ 在稀疏 MoE 权重上满足 `frac_edited_params < 0.005` 且单步 AutoKL 迭代后实际 KL 落在 `kl_target ± 15%` 内。
5. **`test_cot_monitorability_canary`（守住 `2607.09786` 红线）**：任何控长策略上线前，在 100–200 道带偏置提示的留出验证集上对比压缩模型与**等长随机删句基线**的提示披露率，硬门槛：提示披露落差不得劣于 `-5 pp`，且监控器捕获率相对基线跌幅 `<5%`。

---

## 4. 2B–35B / 单机到 4 机集群端到端实战配方与算力预算账本 `[工程推论]`

> **声明**：本节显存拆分、步时估算、集群拓扑与预算区间均标注 **`[工程推论]`**，其单步倍率与显存系数严格锚定前文已核验论文实测（如 `Structure Over Scale` `4×H100` 7.5–15.6h、`CoRoll` 73.3% 多版本省存与 `0.05–0.07s` 稀疏同步、`TRL v1.20.0` 6.4× 稀疏树核与 `1.75s` PLE 免同步、`QwenKeep` 1.76–3.71× 吞吐、`Pacemaker` 1.30–1.84×、`StratEdit` 12.3 NPU·h），供工程立项与资源排期直接落地；实际吞吐仍受具体互联带宽（PCIe/NVLink/RoCEv2）与工具沙箱延迟影响，须先做 30–50 步闭卷 Pilot 标定。

### 4.1 三档硬件规格的端到端推荐技术栈 `[工程推论]`

| 档位 | 目标模型与硬件拓扑 | 推荐训练/合模流水线 `[工程推论]` | 推理/同步与显存账本估算 `[工程推论]` | 控长与可监控门禁 `[工程推论]` |
|---|---|---|---|---|
| **档位 A：单机轻量** | **2B–9B Dense / Looped**（如 `Nanbeige4.3-3B` / `Qwen3-8B` / `Qwen3-VL-8B`）<br/>**`1×8 GPU`（8×H100 80GB 或 8×A6000 48GB）** | 1. **冷启提能**：若有 30B+ 教师 → **CAS (`>=0.8/<=0.2`) + Hybrid Cross-Mode → RW-OPD**（`TRL v1.19+ DistillationTrainer`）；<br/>2. **RLVR**：**DoRA $r=16$**（或 100 步 Canary 通过的 **QuanTA $d=3$**，`<0.6%` 参，省时 `~40%`）+ **冷却 MLE Replay**（$\lambda=0.1$）；<br/>3. **增量技能**：若有早期预训练 ckpt 用 **KFAC Grafting ($\rho=0.001$)**，否则 **`bs=16` 二分 LR SFT + 3-bench 留存门控**。 | • 8B BF16 权重 `~16 GB`；DoRA/QuanTA 优化器态 `<1 GB`（远低于全参 AdamW `~96 GB`）；<br/>• 切分 `4 卡训 + 4 卡 vLLM/SGLang` 或 TRL `AsyncGRPO`（开启 `pad_to_multiple_of="auto"`、`#8737` 长度裁边 `-56%` 优化器步、`#8768` 并发工具、`#8791` NumPy 队列）；<br/>• 引入 **CoRoll 锚链混版** 时，4 版本增量仅增 `~1.1 GiB`（8B）、同步 `0.07s`、停顿 `0.00s`；<br/>• 1 Epoch `~6K` 题 RLVR 估算 **`10–20h` 墙钟**（锚定 `Structure Over Scale` `4×H100` `7.5–15.6h`）。 | • 训中：数学/代码高熵用 **AES**（$q=0.9, \beta_{\mathrm{AES}}=2.0$）；多模态死循环用 **FT-GRPO**（`+7%` 墙钟）；<br/>• 训后：通用无验证器用 **SkipStop**（记得余弦 LR 衰减防反弹至 7%）；强简单题基座可用 **StratEdit**（`<15` 卡时，`-57%` 长）；<br/>• 上线前必过 **200 题提示披露红线单测**（`2607.09786`）。 |
| **档位 B：单–双机紧凑混合 MoE** | **26B–35B 稀疏混合 MoE**（如 `Qwen4-35B-A3B`、`Nemotron 3.5 Lightning 30B-A3B`、`Inkling 2 Mini 26.4B-A3.4B`）<br/>**`1–2×8 GPU`（8–16×H100 80GB / H200 144GB）** | 1. **小规模多域合模**：若从 3–6 个领域专家合模 → **短前缀（`10%–15%` 算力）→ 全长二阶段 Scale-In MOPD**（Muon $\beta=0.80$；Stage 2 近端教师平滑 $\alpha=0.2$）；<br/>2. **单域/多轮 Agent RLVR**：`SkyRL v0.5.0`（Megatron+QSA）或 `TRL v1.20.0`（稀疏树核 `#8837`），务必同步开启 **Router Replay + FP32 LM Head**（W4A4/FP8 推理另加 **Score Centering**）；<br/>3. **推理提速**：冻结主干执行 `4k–25k` 步 **LK-loss MTP Boosting**（预期 AL `+10%–21.8%`）。 | • `Qwen4-35B-A3B` 非 PLE 参数 BF16 约 `~70 GB` + 冻结 PLE N-gram 表 **`41 GB`**；<br/>• **必开 vLLM `--sleep-preserve-parameter-names '*.ple_embedding.*'`** 将单次 sync 从 `22.6s → 1.75s`；<br/>• 树打包开 TRL `sparse_attention` Triton 核（64K 单层 `6.22s→0.98s`）；<br/>• SGLang 侧挂 **QwenKeep 双预算工作集**（同管 KV 与 `float32` GDN 槽，Thin Waiting `s=8`），多轮 SWE rollout 墙钟降 **`2.0–3.7×`**；<br/>• 若 8×80GB 主机 RAM 吃紧，Megatron 开启 `optimizer_offload_to_disk.dir` 落本地 NVMe。 | • **稀疏 MoE 首选免 RL `StratEdit`（`+Q85`、关 `+Prot`、零标签、`AutoKL=0.05`）**：利用 BF16 半 ULP 盾牌锁死 `99.8%` 路由专家，压降 `-57%` 长度并消除 4.5× Post-Answer 改错；<br/>• 在线 SLA 需要动态延迟档位时外挂数百 KB **HDM / CDPO** 路由块（共享前缀 KV，P50 延迟 `-67%–72.5%`）。 |
| **档位 C：4 机长视野主力集群** | **35B–124B 混合 MoE（128K–1M 上下文）**（如 `Qwen4-35B-A3B` 长程 256K–1M、`Nemotron 3.5 Super 120B-A12B`、`Ling-3.0-Flash 124B`）<br/>**`4×8 GPU`（32×H200 144GB / B200）** | 1. **工业级 2-Phase MOPD**：Stage 1 合并快峰 Agentic/Reasoning（`lr=2e-6, \alpha=1.0`）→ Stage 2 将其固化进 Self-Anchor 并以 **$\alpha=0.2$** 合并慢升 Alignment/Vision/Video；<br/>2. **极难科研/证明 TTC 突破**：若需跨过 `>1M` 单链探索收缩，用 9B/27B 训 **LOrE**（合成前瞻 MidT → 前 100 步带探索奖的异步 CISPO RL）编排强执行器；<br/>3. **200+ 步长程 Agentic RL**：`SkyRL v0.5.0` + `Pacemaker` 弹性 `16E+16R`（或 `32E+32R`）闭环。 | • 124B FP8 规模按 `Pacemaker` 64×H200 实测（200 步 128K `35.4h`）外推至 32×H200 约 **`~70–75h`**（相比同步 veRL 省 `24%–45%` 墙钟）；<br/>• 1M 上下文全参微调启用 `SkyRL v0.5.0`：**`SKYRL_DSA_INDEXER_TP_SHARD=1`** + `#2418` Ulysses KDA CP（注：`SKYRL_KDA_CP_EXCHANGE=allgather` 为 `[open PR #2437，尚未合入 skyrl-v0.5.0/main]`）+ `patch_sparse_mla_nope.py` TileLang `SparseMLA` + 本地 NVMe 优化器卸载（按 `18 B/param` 估算，120B 模型约 `~2.16 TB` 落本地 NVMe，主机 RAM 占用压低 `>75%`）；<br/>• 弹性池切换坚持 Token-ID 轻量 FP8 重预填充续接（`0.1–0.3s/traj`），杜绝跨机搬运 Mamba 状态。 | • 训中采用 `MiniMax-M4` **组内下分位联合长度+轮次惩罚**（严守 $C_{\max}<1$ 正负保序，砍 `~20%` token 且防工具调用碎片化）；<br/>• 严密审计所有控长检查点的 CoT 可监控指标与 `Pass@64` 内生遗忘曲线 $\mathcal{F}^{\mathrm{unrec}}(t)$。 |

### 4.2 落地前 5 步最小闭环验证清单（Pilot Before Scale `[工程推论]`）

1. **架构与内核冒烟（第 0 天，`<2h`）**：核验 `config.json` 中 `mamba_ssm_dtype`、`ple_layer_ids`、`indexer_budget` 与 `loop_config`；跑通 `pad_to_multiple_of="auto"`、`--sleep-preserve-parameter-names` 与 `sparse_attention` / `optimizer_offload_to_disk` 单元不变量。
2. **数值与奇异值 Canary（第 1 天，50–100 步）**：在 30–60 题闭卷 Pilot 上同时监控 train–inference KL（启用 Router Replay + FP32 LM Head / Score Centering 后须 `<1e-3` 量级）、LoRA/DoRA 有效秩比 $\rho/r$（须 `>0.2` 无塌缩）以及 Muon $\beta=0.80$ 下专家-学生 log-prob 缺口。
3. **调度瓶颈压测（第 2 天，单步多轮全量回放）**：分别记录循环态槽利用率、KV 命中率、长尾暴露等待占比与权重同步停顿；若多轮 SWE 缓存命中 `<70%` 立即启用 `QwenKeep` 双预算工作集，若长尾等待 `>30%` 步时立即启用 `Pacemaker` 分段累积或 `CoRoll` 稀疏混版。
4. **遗忘与留存双门控（贯穿全程）**：每 50 步固定跑 `{MMLU, MATH, WildGuardTest}` 三元组留存评测与 `Pass@1 / Pass@64` 历史成功集回测（监控 $\mathcal{F}^{\mathrm{unrec}}$），**绝不以训练 CE 损失或权重范数作为无遗忘证据**。
5. **CoT 可监控性终审红线（发版前必检）**：任何控长模型（StratEdit / SkipStop / AES / HDM / 联合努力档）须在偏置提示集上对比等长随机删句基线验证提示披露率无额外劣化，确认零“隐藏推理”退化后方可上线。

---

## 5. 完整一手文献与开源代码核验总账

### 5.1 本报告核验全部 17 篇 arXiv 论文（精确 ID 与 API 发表/更新日期）

| 板块 | 简称 | 精确 arXiv ID（版本） | 首发日期（UTC） | 更新日期（UTC） | 标注状态 / 官方源码仓库 |
|---|---|---|---|---|---|
| D1 | **MiniMax-M4** | `2612.11484v1` | `2026-12-07` | `2026-12-07` | 2026 Q4 主力（总/激活参量等未公开项标 `[未公开/待核实]`） |
| D1 | **Nemotron 3.5** | `2610.38095v1` | `2026-10-28` | `2026-10-28` | 2026 Q4 主力（Super 120B-A12B / Lightning 30B-A3B） |
| D1 | **Nanbeige4.3-3B** | `2612.22025v1` | `2026-12-14` | `2026-12-14` | 2026 Q4 主力；`https://github.com/Nanbeige/venus` |
| D1 | **Structure Over Scale** | `2611.27148v1` | `2026-11-20` | `2026-11-20` | 2026 Q4 主力；`https://github.com/Shrimpstanot/structure-over-scale` |
| D1 | **Grafting** | `2610.05872v1` | `2026-10-05` | `2026-10-05` | 2026 Q4 主力；`https://github.com/ar-forum/grafting` |
| D1 | **Tune for Retention** | `2611.34579v1` | `2026-11-25` | `2026-11-25` | 2026 Q4 主力；`https://github.com/nirmitj6/tune-for-retention-sft` |
| D1 | **Endogenous Forgetting** | `2611.35529v1` | `2026-11-26` | `2026-11-26` | 2026 Q4 主力（NYU + MSR NYC） |
| D2 | **QwenKeep** | `2612.22039v1` | `2026-12-14` | `2026-12-14` | 2026 Q4 主力（Qwen BU + CMU + ZJU） |
| D2 | **Pacemaker** | `2611.37166v1` | `2026-11-27` | `2026-11-27` | 2026 Q4 主力（Ant Group / Inclusion AI） |
| D2 | **CoRoll** | `2612.16393v1` | `2026-12-10` | `2026-12-10` | 2026 Q4 主力（HIT Shenzhen；verl v0.5.0 + vLLM 0.22.0） |
| D3 | **StratEdit** | `2612.04220v1` | `2026-12-02` | `2026-12-02` | 2026 Q4 主力（Huawei） |
| D3 | **SkipStop** | `2612.25461v1` | `2026-12-15` | `2026-12-15` | 2026 Q4 主力（UT Austin + Virginia Tech） |
| D3 | **AES** | `2611.11901v1` | `2026-11-09` | `2026-11-09` | 2026 Q4 主力；`https://github.com/MobiusDai/AES`（论文附链，2026-12-17 实测 404/尚未公开） |
| D3 | **FT-GRPO** | `2612.06666v1` | `2026-12-04` | `2026-12-04` | 2026 Q4 主力；`https://github.com/isabee426/break-the-loop` |
| D3 | **HDM / CDPO** | `2611.16961v1` | `2026-11-12` | `2026-11-12` | 2026 Q4 主力（Huawei Noah's Ark Lab + Liverpool + UCL） |
| D3 | **LOrE** | `2612.13552v1` | `2026-12-08` | `2026-12-08` | 2026 Q4 主力；`https://github.com/IanYHWu/LOrE` |
| 红线 | **CoT Length-Penalty Monitorability** | `2607.09786v4` | `2026-07-08` | `2026-09-21` | **`[基线/早于2026-10]`**（CoT 可监控安全硬红线） |

### 5.2 开源框架 Release、模型配置与官方技术博客核验账本

| 类别 | 名称与版本 / 链接 | 发布日期 | 已核验一手工件 |
|---|---|---|---|
| **RL 框架** | `SkyRL` `skyrl-v0.5.0` (`https://github.com/skyrl-project/SkyRL/releases/tag/skyrl-v0.5.0`) | `2026-11-17` | PRs `#2490`, `#2484/#2608`, `#2388/#2411–#2434`, `#2513/#2607`（注：`#2437` `SKYRL_KDA_CP_EXCHANGE=allgather` 为 `[open PR #2437，尚未合入 skyrl-v0.5.0/main]`）；核验真实文件 `optimizer_offload_to_disk.py`、`run_megatron_optimizer_offload_to_disk.sh`、`patch_sparse_mla_nope.py`、`glm5_next/dsa.py`（`SKYRL_DSA_INDEXER_TP_SHARD=1`）、`mcore_ext/kda.py`（`#2418` Ulysses All-to-All CP）、`qwen4_exp/`、`complete_export.py`（注：Score Centering 原论文 `2609.20807` 为 **`[基线/早于2026-10]`**） |
| **RL 框架** | `TRL` `v1.20.0` & `v1.19.0` (`https://github.com/huggingface/trl/releases/tag/v1.20.0`) | `2026-12-09` / `2026-11-25` | PRs `#8837`, `#8793`, `#8554`, `#8737`, `#8768`, `#8678`, `#8791`, `#7215`, `#8453`, `#8457`；核验真实文件 `trl/kernels/sparse_attention.py`、`trl/trainer/async_grpo_trainer.py`、`trl/generation/vllm_client.py`、`trl/generation/weight_transfer.py`、`trl/trainer/grpo_config.py`、`trl/trainer/distillation_trainer.py` |
| **模型配置** | `Qwen/Qwen4-35B-A3B` (`config.json` & README) | `2026-12-03` | `text_config` 核验：`qwen4_moe_text`、30L GDN + 10L Full Attention、`ple_layer_ids=[2]`、`ngram_vocab_size_base=10000000`、`indexer_budget=2048`、`mamba_ssm_dtype="float32"` |
| **模型与博客** | `Inkling 2 Mini`（Thinking Machines 官方发布 + `thinkingmachines/Inkling-2-Mini/config.json`） | `2026-11-20` / `2026-11-23` | `text_config` 核验：`inkling2_loop_text`、`loop_config`（6–18 层 3 遍）、20L SWA + 4L Global、128 专家 top-8；博客核验 `TML-d24-varloop-research` 可监控性审计数据 |
| **模型与博客** | `GLM-5.4`（`https://z.ai/blog/glm-5.4`） | `2026-11-23` | 官方前端构建包原文核验：28 层×2 遍循环、三项循环推理创新、30B 等参 `-10%–14%` 长度与 `200 / 70–80 tok/s`；内部 RL 超参标 **`[未公开/待核实]`** |
| **前置算法基线** | `CISPO` (MiniMax, 2025)、`DAPO` (`2503.14476`)、`Dr. GRPO` (`2503.20783`)、`Score Centering` (`2609.20807`) | `< 2026-10-01` | 均已显式标注 **`[基线/早于2026-10]`** |
