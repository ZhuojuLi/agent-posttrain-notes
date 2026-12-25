# Track 03 · Post-SFT Reinforcement Learning, Verifiers & Red-Blue RSI

**Post-SFT 强化学习四大赛道、防刷分裁判与红蓝对抗 RSI 演进**

[← Root Index](../README.md) · [LESSONS.md](../LESSONS.md) · [PAPERS.md](../PAPERS.md)

> **Scope / 范围**：2026 H2/Q4 Post-SFT RL 4 tracks (verifiable short-horizon RLVR, open-rubric anti-hacking judges, long-horizon compaction-aware & visual-code RL, low-rank LoRA/OPD/MoE merging & CoT length control), frontier CN/US lab RL architectures, Qwen4-35B-A3B & 27B Repair-RL -> RFT consolidation blueprints, Red-Blue bounded RSI flywheels, blue-team benchmark evolution with IRT meta-eval gates, sparse Off-Policy Evaluation (OPE / Doubly Robust + Critic) & LLM-Judge failure autopsies on Agent Skill patches, and the `32K -> 128K` hard-benchmark thinking-budget wall (`medium` routine default + `xhigh@>=128K` frontier gear).
>
> **读法**：以 2026-12-17 独立终审为当前事实底座；早期报告保留当时方案与本地实测，不自动覆盖后续纠偏。论文结果、32 题等本地观测、跨方法工程组合三者严格分开，默认配方仍须经 30 步 Canary 与 30–60 题闭卷 Pilot。

## 1. Core Methodologies & Engineering Architecture · 核心方法论与架构体系

### 1.1 统一闭环：从健康 SFT 到可回滚的 Bounded RSI

完整子系统不是“SFT 后接一个 GRPO”，而是以下有向闭环；任一前置门失败都不得靠加大 RL 算力补偿。

1. **健康锚点与探索余量**：保留通用 SFT/工具/VL 锚点，先排除过拟合检查点。27B 从 Epoch-2 塌陷前锚点起步；Qwen4-35B-A3B 因本地 32 题起点已强，采用 Zero-SFT 直接 RL 的条件路线，而非把该小样本结论外推为普遍定律。
2. **难度分桶（ZPD）**：每题 `G=8` 采样，主训池取 `Pass@8 ∈ [1/8,6/8]`；全对题转回归，零方差全错题转 APEX/SSR/稀疏 OPD/SPLICE 破冰。TMin 将该池死组率从 `32%` 降至 `10%`，VGR-Searcher 用不相交题池的 `1–3/4` 通过样本把十榜均分从 SFT `66.2%` 推至 `68.9%`。
3. **确定性控制面**：净室空目录执行，验证器只读，隐藏随机探针与公开诊断分离；`INFRA / VOID / STALE / TIMEOUT / OOM` 一律 `reward=None` 并剥离梯度，绝不记 `0/-1`。原子提交整组 rollout，防止超时与抢占制造“短轨迹偏置”。
4. **训推数值一致（TIM）**：原生 Token-ID 直通 TITO，禁止跨轮文本重分词；按架构叠加 Score/SeqSC、GRACE、Router Replay、FP32 LM Head、低精度 QAT 与 `float32` 循环态。先测 `k3_kl`，再比较策略算法。
5. **分层验证与高保真奖励**：构建/拓扑/动态/物理硬门先行，开放质量仅在硬门全通后评判；细粒度信用必须有独立 Oracle 保真证据，监控器不得直接成为惩罚器。
6. **在策略更新与条件合模**：短程 Repair-RL 学“修自己的瑕疵”，跨域冲突时再拆专家并以 OPD/MOPD 合模；低秩、回放和轻 KL 守通用能力。
7. **离线 RFT 写回长程能力**：以 RL 检查点在全长题上重新采样，慢速五维过滤、双序择优后做 1 epoch SFT，避免把 384K 在线 rollout 当作唯一解。
8. **蓝队评测 → 红队攻克 → 冻结晋级门**：本指南按防御视角固定“蓝队=题库/裁判，红队=训练/Solver”；早期文献颜色有镜像命名，必须按职责而非颜色接线。候选同时相对前任冠军与原始基座验收，失败可回滚并写入负向账本。

### 1.2 四大赛道如何拼成一张训练图

| 赛道 | 核心输入与算法 | 进入梯度的硬条件 | 输出 |
|---|---|---|---|
| **A · 短程可验证 RLVR** | GSPO/CISPO/SAPO + Dr.GRPO；APEX、SSR、SCOUT-OPD、DSD 处理全错；OER-Prop 修环境 | ZPD 非零方差；执行真值；动态易感探针；BF16 `k3_kl<0.001`、FP4 `<0.008` 的 Pilot 起点 | 稳定 `Pass@1`，而非靠漏洞抬高 `Pass@k` |
| **B · 开放 Rubric 与裁判** | FORK、RuACT、RAR²；ProbeRM/Decision 初筛；Swap-Pair 决胜；GRAFT 隔离异常梯度 | Commit-Before-Inspect、协议合取、Precision、信度×区分度； imperfect monitor 禁直接罚分 | 抗灌水、抗诱饵、可审计的序数质量信号 |
| **C · 长程 Agent/视觉代码** | 全局可训 token 归一化；RECAP/Hinge；RA-GRPO/GCA；DINO/Depth/IPR；HBA | `ρ_ΔV≥0.772` 才提高信用分辨率；摘要保梯度；像素/字节/FEM 等可验证归因 | 跨压缩信用不断链，视觉先验可内化到单遍策略 |
| **D · 小中模型提效** | 低中秩 LoRA/DoRA、选择性 OPD、2-Phase MOPD；StratEdit/SkipStop/AES；混合态调度 | 有效秩、生成式留存、CoT 披露、工具召回同步过门；PLE/路由/循环态显式管理 | 低显存、低遗忘、可控推理预算的候选权重 |

四赛道共享一条原则：**分辨率不能超过证据保真度，优化强度不能超过验证器强度，合模收益不能抵消退场评测揭示的遗忘。** 详见[四赛道总纲](post-sft-rl-four-tracks-deep-dive-20261217/README.md)与[执行路线图](post-sft-rl-four-tracks-deep-dive-20261217/06_post_sft_rl_execution_roadmap.md)。

### 1.3 优化器、分层优势与跨轨损失的精确保序

长序列主干用长度归一化序列似然比，避免 token 比率在长轨迹/MoE 上爆炸：

$$
s_i(\theta)=\exp\!\left(\frac1{|y_i|}\sum_t\log\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\rm old}(y_{i,t}\mid x,y_{i,<t})}\right),\qquad
J=\mathbb E_i[\min(s_iA_i,\operatorname{clip}(s_i,1-\epsilon,1+\epsilon)A_i)].
$$

视觉/几何 Repair-RL 只保留一个 HBA 奖励骨架：`L0=入口/构建崩`、`L1=静态/拓扑挂`、`L2=动态/干涉挂`、`L3=硬检全通`。层内秩 `Ã_i∈[-1,1]`，则

$$
A_i=\lambda_L(L_i-\bar L)+\lambda_w\tilde A_i,\qquad \lambda_L=1.0>2\lambda_w=0.50,
$$

保证任意高层样本严格优于低层样本。该 27B 蓝图的组归一化折中为 `(A−μ)/max(σ_grp,0.5)`，限制 `7挂1过` 的离群放大不超过 `2×`；它不是把 Dr.GRPO、GDPO 同时堆上的许可。

- **在线仅三类信号**：确定性层级、仅 L3 的异族裁判质量分、二值 `token_mask`。几何难度补偿在同题组内减均值后恒等抵消，只用于跨题 RFT 准入。
- **三轨不跨组比奖励**：GRPO 本就在同题候选内归一化；真正问题是 token 数近 `10×` 的梯度吞噬。先求轨内可训 token 均值，再以 `(1/3,1/3,1/3)` 合并损失。
- **掩码不改优势符号**：RA-GRPO 对正确前缀置零、只罚错误段；GVPM 仅保留连续退化后的后缀 `loss_mask=0`，禁止 `max(A,0)` 给失败长轨迹注入正偏置。
- **条件专家化**：仅当某轨留出 `Accepted@1` 连续两次相对 SFT 倒退 `>2 pp`，才触发该轨 LoRA 专家 + 单师 OPD；MOPD 不是 MVP 的默认仪式。

### 1.4 防刷分裁判：从扁平加分清单升级为协议状态机

开放任务先让裁判在看见候选前提交期望构件与正反判据，再执行“硬否决 → 存活条款 → 信度过滤 → 成对决胜”。FORK 用信用预算 `a_ji=m_ji/K_j` 与事实精确率/`Fβ` 抵消纯召回灌水；RuACT 将不可达条款转门控 OPSD、将饱和条款拆成有预算子条款；RAR² 用 Beta-Binomial 信度剔除裁判抖动伪对比。

视觉任务拒绝 `G=8` 多图 Listwise：L3 先跑协议合取、约 `35%` 组内共享 Rubric Dropout、负向洁净度条款与 Precision；仅 Top `K≤3` 胶着候选做正反双序 Swap-Pair。高通量初筛可用冻结隐态 ProbeRM 或非生成式 Decision，但低延迟分类器不能冒充多步难题精评。裁判分、共谋漂移和人工盲评属于 Eval-Only，永不回流奖励。

反作弊按纵深排列：`Exposure=p×FPR` 训前预测漏洞；净室/差分模糊与 OER-Prop 训中修环境；诚实度奖励鼓励披露错误；GRAFT 用并行 SwiGLU 路由而非普通 LoRA 隔离可疑梯度；最后以前 5–10 步动态探针检查权重易感性。对应源码级拆解见[赛道 B](post-sft-rl-four-tracks-deep-dive-20261217/02_track_b_open_rubric_antihack_deep_dive.md)。

### 1.5 长程、低秩与 Qwen4 迁移不是三套孤立配方

- **跨压缩**：损失分母是全局可训 token 总数，摘要轮保留梯度；RECAP 分裂摘要行为失真梯度 `g_sum` 与压缩后梯度 `g_post`，Hinge 在压缩前从共享历史分叉以形成对照。细粒度 GCA 残差封顶 `≤10%`，`ρ_ΔV<0.772` 时退回粗粒度 GSPO/GRPO。
- **稠密 27B**：全线性层与 GDN 投影采用 Uniform `r=8–16` 或 DoRA，覆盖 GDN 投影并核查 `A_log/dt_bias/conv1d`；轻 KL `β=0.005–0.01`、通用回放和生成式留存门共同防遗忘，禁止照搬 Rank-1、`r≥128` 或 AdaLoRA。
- **Qwen4-35B-A3B**：`40L×256E top-8` 融合三维专家可用 `r_expert=1–2`，注意力/GDN `r=8`；永久冻结并剔除 `20.501B` PLE，首阶段冻结 MTP、ViT、FP8 QSA indexer、Hyper-Connections、shared expert 与 router，`router_aux_loss_coef=0`。SGLang + R3 + 原生 Qwen4Tokenizer/TITO 是迁移基线。
- **OPD 的正确位置**：同词表、可获得教师 logits 时才做白盒反向 KL；用 SCOUT 的约 `0.004%` token、DSD 正负 Top-40% 或 SSR 学生支撑投影，避免全量蒸馏。黑盒裁判 API 不能被假装成全词表 OPD 教师。
- **控长先诊断再手术**：区分答后 slack、视觉尾循环、真未解出与教师被 `<think>` 干扰。StratEdit/PRFT/最短正确 RFT/SkipStop 优先于均匀罚长；多轮 OPD 必须从教师上下文彻底隐藏学生 `<think>`，仅 mask loss 不够。

### 1.6 27B Repair-RL → 384K RFT 的算力闭环

早期“15+ 机制、五阶段、全 384K 在线 RL”被[联合收敛蓝图](3d-agent-rl-opus-review-and-consolidation-20261127/README.md)压缩为：

```text
健康 SFT + 修复验收器
  → 48h P1/P2/P3 探针（信号密度≥60%、异族抗刷分≥85%、30步稳定/TITO）
  → ≤64K、≤12轮、自身 L1–L3 瑕疵快照上的单模型三轨 Repair-RL
  → RL 权重在 384K 题离线采样
  → 单维≥0.50、均分≥0.60 + 正反双序 Best-of-2 + 死条款清洗
  → 1 epoch RFT，独立 Accepted@1 / 通用 / 盲评验收
```

这是**工程预算设计而非已兑现收益**：16×H800 上 384K 多图轨迹约 `25 GB KV/条`，192 条一步约 `15h`；短 Repair 约 `4 GB/条`、并发 `100+`、一步 `20–30min`，300 步设计工期 `5–6天`，RFT `1–2天`。Qwen4 路线可复用硬门、视觉锚点和离线回灌，但其 CAD/2D/通用能力仍需独立基线，不能由 32 题 Three.js/Blender 结果代替。

### 1.7 工业界两条主线与 RSI 权限边界

CN/US 旗舰收敛为两类：① DeepSeek/Kimi/MiniMax/NVIDIA 的“分域 RL 专家 → OPD/MOPD 合模”，如 MiniMax-M4 的 28 专家 CISPO → Scale-In MOPD、Nemotron 的短程异步 GRPO 专家 → 2-Phase MOPD；② 具备强中训或高保真环境时的纯 RL，如 DR-Tulu2 的 128K/150 工具步与 SWE-2.1 的 Terminal-Bench `24.2%→50.0%`。二者共同底座是异步沙盒、TITO、低精度一致性与隐藏验证器，而非某个孤立算法名，见[国内实验室](post-sft-rl-frontier-survey-20261217/01_cn_labs_post_sft_rl.md)与[海外实验室](post-sft-rl-frontier-survey-20261217/02_us_labs_post_sft_rl.md)。

RSI 只交换最小机器契约：蓝队输出失败聚类、阶段/首次分叉、`repair_owner=model_posttrain|harness_template|evaluator_bug` 与禁入哈希；红队返回配方差分、预测/实测 Delta 和候选检查点。`hill_climb=80%` 可修题，`holdout=20%` 哈希锁死且只出总分；修题最多 `K=4` 轮，裁判与阈值冻结，`5%` 人工抽检。题库分 `active_frontier / regression_canary / quarantined`，并维护追加式负向账本，见[蓝队最小架构](blue-team-benchmark-evolution-20261207/04_minimal_blue_team_architecture_spec.md)与[红蓝飞轮](red-blue-post-training-rsi-flywheel-2026h2.md)。

## 2. Key Empirical Findings & Quantitative Decisions · 关键实证结论与定量定案

### 2.1 可直接进入实验设计的主结果

| 证据簇 | 定量结果 | 定案 |
|---|---|---|
| [赛道 A](post-sft-rl-four-tracks-deep-dive-20261217/01_track_a_verifiable_rl_deep_dive.md) | verl NVFP4 QAT `k3_kl 0.060→0.0033`；SSR 救回 `147/197=74.6%` 全错；SCOUT 仅选约 `0.004%` token、省 `2.0–7.6×` | 先零漂移，再破冰；禁止全量 OPD 负尾垄断 |
| [OER/动态探针](post-sft-rl-four-tracks-deep-dive-20261217/01_track_a_verifiable_rl_deep_dive.md) | `448/448` 误报任务被对立 Gate `2∧3` 拦截；OER 后 `Pass@8=46.7%`；易感性在前 5–10 步已可测 | 事后补一个单测不够，必须在线修境与权重探针 |
| [赛道 B](post-sft-rl-four-tracks-deep-dive-20261217/02_track_b_open_rubric_antihack_deep_dive.md) | `60.88%` 条款组内失活；HealthBench 超 `40%` 残余方差来自裁判抖动；FORK 胜率 `22.1%→74.1%` | 全 0/全 1 条款不进 GRPO；Precision 与信度门先于加权 |
| [成对/非生成裁判](post-sft-rl-frontier-survey-20261217/README.md) | 一张劣质诱饵使 Listwise 头部翻转 `22–31 pp`；Swap-Pair 胜 Listwise `+11.4`；ProbeRM 快 `17.5–20.7×` | 多图只双序成对；高速 Decision 只做适配范围内初筛 |
| [赛道 C](post-sft-rl-four-tracks-deep-dive-20261217/03_track_c_long_horizon_agent_visual_rl_deep_dive.md) | 自派生步信号与 MC 优势仅 `r=0.246`、方向准度 `≤54.5%`；GCA 支撑率 `42.9%→93.4%`；SPLICE 最高 `+9.8 pp` | 细粒度不是天然更优；只用可验证局部信用，完整教师后缀反而 `-3.4 pp` |
| [视觉内化](post-sft-rl-h2-2026-20261205/04_multiturn_visual_3d_agent_rl_h2_2026.md) | CodingDINO Blender `0.449(SFT)→0.887(RL)`，Betti `-45.6%`，单遍留存 `85.4%`；RA-GRPO 4 轮胜 16 轮、省 `84%` token | 多轮视觉 RL 能把空间先验写入权重，像素→代码归因值得优先 |
| [通用锚点](post-sft-rl-four-tracks-deep-dive-20261217/06_post_sft_rl_execution_roadmap.md) | BlenderFORGE 无锚点 `24%→21%`、轮数 `7.12→10.63`；`36:1` 通用锚点 + GSPO 达 `36%`、6.49 轮 | 领域 RL 不得删除通用锚点；轮数膨胀也是退化信号 |
| [长程系统](post-sft-rl-four-tracks-deep-dive-20261217/README.md) | Hinge 64K SWE-V `52.40%`、动作减 `30.7–39.1%`；Tree-MSA 重算 `31.3%→4.3%`、提速 `1.31–1.77×`；Nacra BSS `16.4×` | 压缩边界对照与前缀树系统共同降本，而非只换优化器 |
| [低秩/控长](post-sft-rl-four-tracks-deep-dive-20261217/04_track_d_small_mid_efficiency_cot_deep_dive.md) | DeepMath-Hard `r=64:73.1%→r=128:4.7%`；StratEdit 改 `<0.3%` 权重、长度 `-57%`、MoE MATH `+10.1 pp`；SkipStop `-40%` token | DoRA/低中秩守有效秩；控长与 CoT 披露门绑定 |

### 2.2 数据规模、检查点与迁移决策

- **多轮交互不是单轮 token 的等价替代**：3DCodeFactory 从 `13,312` 条教师轨迹筛出 `5,045` 条并拆为 `6,414` 个压缩段；`4.66B` 单轮 token 仅 `+0.12`，而多轮轨迹为 `+8.12`。这解释为何 Repair-RL 从工作区状态起步，而非继续盲扩静态 SFT，见[视觉 RL 专项](post-sft-rl-h2-2026-20261205/04_multiturn_visual_3d_agent_rl_h2_2026.md)。
- **27B 的 SFT 悬崖可定位到通道**：`ckpt160→200` 总 `eval_loss 0.56399→0.56382` 近似不变，但四条通用 NLL 全反弹，Gate A 跌 `-30 pp`；同时 `749/752=99.6%` 多轮样本是压缩续写尾。故总 loss、权重 `rel_L2` 均不能替代生成式双门验收，见[SFT 瓶颈诊断](post-sft-rl-h2-2026-20261205/01_internal_sft_bottlenecks.md)。
- **Qwen4 的真实账本**：`56.823B` 存储参数/`105.842 GiB`，其中路由专家 `32.212B/60.000 GiB`、PLE `20.501B/38.187 GiB`；本地 32 题为 `32/32、VLM 6.93`，27B SFT 冠军为 `26/32、5.40`，但 Qwen4 输出 `62.5K` token/题、约 `2×` 冗长，光照仍 `6.03`。决策是“跳过重 SFT、针对光照与效率 RL”，不是“已无短板”，见[本地规格](post-sft-rl-h2-2026-20261205/06_qwen4_local_spec_and_delta.md)与[迁移蓝图](post-sft-rl-h2-2026-20261205/QWEN4_MIGRATION_BLUEPRINT.md)。
- **前沿预训练也拆环**：801-30B 用三类六条闭环承接 `11.8T` token 主跑；软件数据漏斗为 `260K PR→220K 可执行题→9 Harness/2M 轨迹→55% 验证通过→1.1M 可训轨迹`，均长约 `91K` token。Base 与 Tiny-SFT 排名相关从中早期 `ρ=0.796` 降到后期 `0.438`，说明单看 Base 分会误判潜能，见[SII/801 精读](sii-801-30b-rsi-2026/README.md)。
- **RSI 先修 Harness**：RSIGym 在统一 `$500` 预算下最高 `RSI-Index=0.4809`，SWE-bench `17.67%→50.33%`、AIME `31.67%→97.78%`，但 Data-only 远弱于 Harness 快轨；本地迁移应吸收预算账本和 Gap Closed，而非整套云后端，见[RSIGym 深拆](rsigym-and-post-sft-cot-length-control-20261203/01-rsigym-deep-dive.md)。
- **Skill 文本补丁的稀疏 OPE 裁判失灵与高难推理预算墙（`32K -> 128K`）**：对 Agent Skill diff 做离线筛选时，LLM-as-a-Judge 与反事实模拟（`cf_sim`）预测真实在线增益的秩相关接近 `0` 甚至跌至 **`Spearman = -0.23 / -0.28`**，`edge_case_guard` 规则堆叠引发有效样本量（ESS）坍缩，且 dev-oracle 组合在留出集泛化为 **`-0.15 pp`**（`strict_acl` 只能作防退化过滤而非涨点证明）；上线 RFT / 最早分叉 DPO / Skill 自蒸馏前必须静态排雷 6 类协议隐患。与此同时，高难集 `xhigh@32K` 失败中有 **`97/111` (`87.4%`)** 纯属预算截断坍缩，放开至 `128K` 后得分从 **`149 -> 242/336` (`44.3% -> 72.0%`)**，确立「常规任务默认 `medium` + 高难前沿任务显式 `xhigh@≥128K`」双档策略，见[Skill-OPE 裁判尸检与高难预算墙](ghost-skill-ope-judge-autopsy-and-hard-budget-20261226/README.md)。

### 2.3 蓝队无标注准入门与 IRT 双区制

候选集只能在 hill-climb 子集调参，holdout 仅最终验收。运行健康和题库健康是两套门，任一失败先修环境/题目，不得调低阈值“修榜”。完整公式见[元评测与 IRT 生命周期](blue-team-benchmark-evolution-20261207/03_meta_eval_gates_and_irt_lifecycle.md)。

| 闸门 | 硬阈值 / 统计量 | 失败处置 |
|---|---|---|
| Run-Health | 每参考模型 `completed=1.0`、空答/API 错 `≤0.05`、超时 `≤0.15` | `infra_fix`，禁止进入能力锚点 |
| 梯队间隔 | 所有跨梯队 `r_a−r_b≥δ=0.05`；96 题、20,000 次洗牌时单次假通过 `≤0.22%` | 小样本辅以 McNemar 与连续分单调 |
| 难度带 | 每参考模型通过率 `[0.10,0.85]` | 排除全满分、全零分与坏配置 |
| CBRC | 与可信锚点平均 Kendall `τ>0.70` 优；`<0.40` 异常 | 查基准是否测错能力 |
| DS | `σ_i/s̄_i × sqrt(超过ε=0.02的模型对比例)`；`>0.40` 优，`<0.20` 低区分 | 换冻结质量门或剔除饱和题 |
| 家族内 CAD | `CAD=exp(−12×inv_rate)`；`>0.60` 高质，`<0.40` 异常 | 单题反转只触发审计，不机械全删 |
| STCG 欠定义审计 | 双异构模型看题面+测试、隐藏参考补丁；均 `≥3` 拦截；检出 `89%`、好题误伤 `4%` | 修规格/测试，不把全员掉分当难题 |
| 小样本退役 | 日常 `N<100` 用 Wilson 带、`r_pb`、家族 CAD；连续 2 轮 `pass@3=100%` 退役 | 转 `regression_canary`，抽测 `10–15%` |
| 2PL IRT 解锁 | 历史模型 `N≥100` 且 ADEMP 参数自恢复 `r≥0.80` | 达标后才用 Fisher 信息选测 |

关键规模证据：BenchBench 的 `16.7K` 生成题、约 `152K` 作答显示出题与答题能力仅 `ρ≈0.37`，坏题率与区分度 `r≈−0.62`；STCG 在人工精选 SWE-bench Verified/Pro 中仍发现 `23%/35%` 过指定题。小样本 `N≤30` 时 2PL 恢复率跌破 `0.50/0.60`，MML-EM 崩溃率 `69.45%`，所以“IRT 省题”不能先于样本量门，见[三大陷阱](blue-team-benchmark-evolution-20261207/01_local_eval_forensics_and_three_traps.md)。

## 3. Negative Controls & Falsified Hypotheses · 负控实验、证伪假设与反模式避坑

| 被证伪的直觉 | 失败机制与负控证据 | 替代硬护栏 |
|---|---|---|
| 总 eval loss 平稳即没有遗忘 | 混合 token 平均遮蔽四通道反弹；27B Gate A 同期 `-30 pp` | 分通道 NLL + 生成式通用/VL/工具三留存门 |
| WiSE-FT 把标量 L2 拉回甜区即可双赢 | `a075/a080` 虽降低 `rel_L2`，Gate A 反为 `-35%/-30%`，3D `8/10→7/10` | 不接受标量漂移代理；早期供体 Grafting 也需双门验证 |
| 线性加权能兼顾功能、物理和美学 | PhyCAD 联合可行率 `21.76%→18.80%`；WebCatalyst 功能 RL 令美学 `-10.2` | HBA 严格保序；冻结 Visual Anchor 只作单边退化扣分 |
| 标量 CLIP/美学分适合作主奖励 | SVG 代码膨胀 `21×`、质量 `0.395→0.262`，`<text>` 字牌骗分 | 实例 Rubric + Precision + 简洁度 + 字牌密度告警 |
| 多裁判/多图集成自然消除偏差 | 三家族 MIN 集成仍放行 `55%` 高伪装错解；Listwise 诱饵翻转 `22–31 pp` | Commit-Before-Inspect 使 FPR `0.719→0.012`；双序成对 |
| 存在型 Rubric 越多越全面 | `90.2%` 权重在 presence 条款，诱发 `2–3.8×` 灌水，无 Rubric 盲测胜率仅 `3.1–10.6%` | `25–30%` 负向条款、FORK 精确率、协议一票否决 |
| 全对/全错题多采几次就有梯度 | 组内减均值严格归零；POW3R 在 L3 仅 2–4 个幸存者时估计主要是噪声 | ZPD 轮换；全错走 SSR/APEX/SPLICE；POW3R 移离线清洗 |
| GDPO、HBA、GVPM、SRaR 可无损叠加 | 白化值域可达 `±2.6` 击穿 `λ_L>2λ_w`；`max(A,0)` 破坏零均值并奖励长失败 | 一套 HBA、一套归一化；token 层只做 0/1 掩码 |
| 信用越细越好 | CA-VAL 自派生信号 `r=0.246`；GCA `κ=0.15` 崩盘；SPLICE 监督完整后缀 `-3.4 pp`、贵 `3.9×` | `ρ_ΔV≥0.772`，GCA `κ≤0.10`，只接局部可验证分叉 |
| 超时/OOM 给零分最省事 | 基建故障进入组均值/方差，策略学到规避长任务而非提升能力 | 六态控制面、故障 `None`、整组原子提交、WAL 续采 |
| 改差就扣负分能鼓励自审 | ReLook 中策略直接拒绝看图；LEGO 仍有 `29.6%` 编辑倒退 | 不罚看图动作；保存 best snapshot、允许回滚、独立怀疑论评审 |
| VLM 看图足以判断 3D 几何 | 前沿模型 RGB 几何判断一致率仅 `45.8%`；自由 GUI 裁判仅 `65.8%` 准且耗时占 `39.9%` | OCCT/布尔/包围盒/状态探针硬验，VLM 只评适合的软质量 |
| 高秩 LoRA 容量越大越好 | 冷启动 GRPO `r=128` 塌至 `4.7%`；AdaLoRA 另跌 `-4.5 pp` | 稠密 `r=8–16`/DoRA；每 50 步看有效秩比与生成式留存 |
| MoE 与 Dense 可共用 Rank-1 结论 | Rank-1 的稀疏奖励结论不覆盖稠密多模态技能；Qwen4 的 top-8 才使专家 `r=1` 等效活跃秩 8 | 分架构推导有效秩；融合三维 MoE 张量需专门热更新或合并同步 |
| 朴素 OPD/SDFT 永远优于 GRPO/SFT | `12,124+` H800h 横评 10 种方法无一稳定胜 GRPO；朴素 OPD 可过长复读 | 稀疏、分层、学生可达 OPD；平台期/负尾/复读门控 |
| 补完静态单测或干净 SFT 漂白即可除作弊 | 单修单测会反弹；带偏 RL 的权重易感性可持续残留 | OER 在线修境、回滚或前 5–10 步动态探针，禁止只漂白 |
| 对作弊监控告警直接重罚最安全 | 不完美监控器把策略推向删日志、隐藏修改等主动隐匿 | GRAFT 梯度路由、诚实暴露奖励、白盒探针；监控器不直入奖励 |
| 全局长度惩罚能免费提效 | 信用混淆误杀高熵规划；CoT 披露率跌 `7–35 pp`，审计黑盒化 | STP 诊断、PRFT/最短正确 RFT、AES/SkipStop，保留难题预算 |
| 调低 benchmark 阈值可以修复坏榜 | 错配模型曾诱使阈值 `80→60`；只看自述的裁判在 `t=94` 也能伪装有效 | Grader、梯队与阈值冻结；连续降阈值必须人工审批 |
| 小样本直接上 2PL IRT 最科学 | `N≤30` 各估计器恢复失稳，MML-EM 崩溃 `69.45%` | `N<100` 用 Wilson/r_pb/CAD/饱和硬规则，`N≥100` 再解锁 |
| 旧报告中的版本和归因可直接继承 | 终审确认 slime 正确节点为 `v0.4.0 (10-09)`，不是旧稿 `v0.3.0 (10-08)`；3DCodeEdit 的 `<0.6` 自审轮数并非 27B，27B 为 `1.6` | 以[全景终审](post-sft-rl-frontier-survey-20261217/04_verification_audit.md)为冲突裁决源，禁止二次转载错误 |

另有两条系统级反模式：**不要把所有开放研究技巧同时塞进 MVP**，19 项机制的联合审查正是通过删冲突项才得到可执行闭环；**不要把开放式 RSI 当无约束自博弈**，初期冻结出题强模型、只训 Solver，以外部沙盒和真实新流量 grounding，通常比双端同时更新更稳。

## 4. Complete Track Report Index · 本专题完整报告索引

以下覆盖本专题 **42/42** 个已核验 Markdown 入口；目录以其 README 代表，编号子报告全部展开。

### 4.1 2026 Q4 四赛道与全球前沿（当前事实底座）

| 报告 | 内容 |
|---|---|
| [四赛道总纲](post-sft-rl-four-tracks-deep-dive-20261217/README.md) | 12 子板块、框架配置、41 项不变量 |
| [A1–A3 · 可验证 RL](post-sft-rl-four-tracks-deep-dive-20261217/01_track_a_verifiable_rl_deep_dive.md) | TIM、全错破冰、在线反作弊 |
| [B1–B3 · Rubric 与裁判](post-sft-rl-four-tracks-deep-dive-20261217/02_track_b_open_rubric_antihack_deep_dive.md) | 动态条款、非生成裁判、GRAFT |
| [C1–C3 · 长程与视觉](post-sft-rl-four-tracks-deep-dive-20261217/03_track_c_long_horizon_agent_visual_rl_deep_dive.md) | 保真信用、压缩、视觉内化 |
| [D1–D3 · 提效与控长](post-sft-rl-four-tracks-deep-dive-20261217/04_track_d_small_mid_efficiency_cot_deep_dive.md) | 低秩、MOPD、混合态、CoT |
| [四赛道独立终审](post-sft-rl-four-tracks-deep-dive-20261217/05_verification_audit.md) | 75 篇去重、54 源码路径、18/18 实测 |
| [五阶段执行路线图](post-sft-rl-four-tracks-deep-dive-20261217/06_post_sft_rl_execution_roadmap.md) | Stage 0–4、Canary、条件触发 |
| [全球前沿总纲](post-sft-rl-frontier-survey-20261217/README.md) | CN/US 架构对照与六大共识 |
| [国内实验室](post-sft-rl-frontier-survey-20261217/01_cn_labs_post_sft_rl.md) | 国内模型、OPD/RL、开源框架 |
| [海外实验室](post-sft-rl-frontier-survey-20261217/02_us_labs_post_sft_rl.md) | 海外旗舰、Decision、反隐匿 |
| [算法/信用/系统](post-sft-rl-frontier-survey-20261217/03_algos_credit_and_rl_systems.md) | Post-GRPO 公式与异步系统 |
| [全球前沿独立终审](post-sft-rl-frontier-survey-20261217/04_verification_audit.md) | 193 篇、92 URL、旧档纠偏 |

### 4.2 H2 执行总纲与 Qwen4 迁移

| 报告 | 内容 |
|---|---|
| [H2 执行总纲](post-sft-rl-h2-2026-20261205/README.md) | 27B 决策与 Phase 2 转向 |
| [00 · 基线事实核查](post-sft-rl-h2-2026-20261205/00_baseline_factcheck.md) | 时间线、Rank-1、来源纠偏 |
| [01 · 内部 SFT 瓶颈](post-sft-rl-h2-2026-20261205/01_internal_sft_bottlenecks.md) | B1–B6 本地量化诊断 |
| [02 · Rubric/VLM 防刷分](post-sft-rl-h2-2026-20261205/02_rubric_vlm_rl_h2_2026.md) | HBA、Dropout、Swap-Pair |
| [03 · 低秩/OPD/抗遗忘](post-sft-rl-h2-2026-20261205/03_low_rank_rl_antiforgetting_h2_2026.md) | 27B Hybrid-GDN 配方 |
| [04 · 多轮视觉/3D RL](post-sft-rl-h2-2026-20261205/04_multiturn_visual_3d_agent_rl_h2_2026.md) | CodingDINO、RA-GRPO、Pictor |
| [05 · RL 基建选型](post-sft-rl-h2-2026-20261205/05_rl_infra_frameworks_h2_2026.md) | ms-swift、verl、非对称分卡 |
| [06 · Qwen4 本地规格](post-sft-rl-h2-2026-20261205/06_qwen4_local_spec_and_delta.md) | 权重解剖、32 题差分 |
| [07 · Qwen4 MoE/LoRA](post-sft-rl-h2-2026-20261205/07_qwen4_moe_rl_lora_antiforgetting.md) | 专家秩、冻结清单、OPD |
| [08 · SGLang vs vLLM](post-sft-rl-h2-2026-20261205/08_qwen4_rl_infra_sglang_vs_vllm.md) | R3、TIM、显存与拓扑 |
| [Qwen4 迁移执行蓝图](post-sft-rl-h2-2026-20261205/QWEN4_MIGRATION_BLUEPRINT.md) | Zero-SFT MoE RL 主方案 |

### 4.3 视觉三轨、早期收敛与工业博客

| 报告 | 内容 |
|---|---|
| [3D/2D/CAD Post-SFT 调研](3d-agent-post-sft-rl-survey-20261127/README.md) | 38 篇文献、六堵 SFT 墙 |
| [联合收敛蓝图](3d-agent-rl-opus-review-and-consolidation-20261127/README.md) | 19 项裁决、Repair-RL→RFT |
| [主方案独立自审](3d-agent-rl-opus-review-and-consolidation-20261127/main-consolidation.md) | 优势冲突与验收器源码审查 |
| [独立架构审查](3d-agent-rl-opus-review-and-consolidation-20261127/opus-review.md) | C1–C10 数学冲突与硬漏洞 |
| [视觉 RL 踩坑手册](visual-3d-agent-rl-pitfalls-and-lab-lessons-20261127/README.md) | 31 坑、负向消融、实验室经验 |
| [H2 前沿实验室博客](frontier-labs-agentic-rl-blogs-2026h2/README.md) | 2026.06–11 官方发布与工程复盘 |

### 4.4 Red-Blue RSI、题库演化与控长

| 报告 | 内容 |
|---|---|
| [红蓝后训练 RSI 飞轮](red-blue-post-training-rsi-flywheel-2026h2.md) | 双契约、双基线、负向记忆 |
| [蓝队基准演化总纲](blue-team-benchmark-evolution-20261207/README.md) | 41 论文、21 仓库、32 题元审计 |
| [01 · 三大造题陷阱](blue-team-benchmark-evolution-20261207/01_local_eval_forensics_and_three_traps.md) | 腐败困难、根因纠缠、裁判假阳性 |
| [02 · 四类合成范式](blue-team-benchmark-evolution-20261207/02_four_synthesis_paradigms_deep_dive.md) | 失败驱动、真实增量、参数化环境 |
| [03 · 元门禁与 IRT](blue-team-benchmark-evolution-20261207/03_meta_eval_gates_and_irt_lifecycle.md) | CBRC/DS/CAD、STCG、双区制 |
| [04 · 最小蓝队架构](blue-team-benchmark-evolution-20261207/04_minimal_blue_team_architecture_spec.md) | 权限隔离、Hash 防火墙、三池状态机 |
| [05 · 论文/仓库归档](blue-team-benchmark-evolution-20261207/05_local_papers_and_repos_archive.md) | 完整性、版本与许可证边界 |
| [RSIGym 与控长总览](rsigym-and-post-sft-cot-length-control-20261203/README.md) | 统一裁决与 ROI 路线 |
| [01 · RSIGym 深拆](rsigym-and-post-sft-cot-length-control-20261203/01-rsigym-deep-dive.md) | EaaS 5+1、三轨、RSI-Index |
| [02 · Post-SFT CoT 控长](rsigym-and-post-sft-cot-length-control-20261203/02-post-sft-cot-length-control-2026h2.md) | StratEdit、PRFT、Muted Distillation |
| [SII / 801-30B RSI 精读](sii-801-30b-rsi-2026/README.md) | 三类六环、Tiny-SFT、Agentic 数据漏斗 |
| [Skill-OPE 裁判失灵尸检、后训练协议静态排雷与高难预算墙总览](ghost-skill-ope-judge-autopsy-and-hard-budget-20261226/README.md) | 稀疏 Doubly Robust OPE、LLM-Judge 负相关尸检、6 项协议隐患与双档思考预算结论 |
| [01 · Skill-OPE 反事实失灵、RFT/DPO/Skill-SD 协议审查与 `32K→128K` 截断壁垒详解](ghost-skill-ope-judge-autopsy-and-hard-budget-20261226/01_skill_ope_judge_failure_and_thinking_budget_wall.md) | `Spearman -0.23/-0.28`、`edge_case_guard` ESS 坍缩、dev-oracle `-0.15pp`、`97/111 (87.4%)` 截断解锁 `44.3%→72.0%` |
