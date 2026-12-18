# 2026 Q4（2026.10–12）Post-SFT RL 四大赛道源码与论文级深度专题总纲

- **核验冻结日**：`2026-12-17`（承接伴生全景调研 [`post-sft-rl-frontier-survey-20261217/README.md`](../post-sft-rl-frontier-survey-20261217/README.md) 的 `193` 篇 arXiv 基线，升级至**原文公式 + 源码/配置键 + 主/消融表 + CPU 单测不变量**四重工程深拆）
- **核验冻结声明（独立核验员 `verifier-2` 终审签发：`P0 = 0, P1 = 0` · ALL PASS，详见 [`05_verification_audit.md`](05_verification_audit.md)）**：
  - **文献与公式全检**：4 份深度专题合计 **`3,870` 行**，跨报告去重全检 **`75` 篇唯一 arXiv 论文**（**`57` 篇 `>=2026-10-01` + `18` 篇 `<2026-10-01`**，`0` 失实、`0` 漏标 `[基线/早于2026-10]`）；其中 **`59 / 75` 篇全文 HTML 精核公式、主表与负向消融**（含 **`57 / 57 = 100%`** 全部 Q4 论文 + `2` 篇 `[基线/早于2026-10]` 关键基线 `2607.05378` CompactionRL / `2607.09786` CoT 可监控红线）。
  - **源码与外链实测**：全检 **`37` 条去重非 arXiv URL**（`36` 条 HTTP 200 + `1` 条论文附链 404 已显式标明）、**`54` 条开源仓库精确源码/配置路径 HTTP 200**（五大框架 `40` 条：`verl@v0.10.0` `19`、`slime@v0.4.0` `4`、`ms-swift@v4.6.2` `3`、`SkyRL@skyrl-v0.5.0` `8`、`TRL@v1.20.0` `6`；Track C 论文仓 `14` 条）、`3` 份 HF `config.json` 及本地 `AgenticRL-Guide/lab/moe_tim_and_rubric_lab.py`。
  - **单测与缺陷闭环**：覆盖 **`41` 项零 GPU 单测不变量**（**`18 / 18` 项 Python/pytest 实盘执行全通过** + `23` 项规格复核通过）；核验全程截获并 100% 闭环修正 **`1 P0 + 6 P1`**（另归档 `3` 项轻微 P2）；全文严守 `Facts ≠ Hypotheses`，显式标注 `59` 处 **`[工程推论]`** 与 `11` 处 **`[闭源未公开]` / `[未公开/待核实]`**。

---

## 一、四大赛道核心机理与“拿来即用”工程改造速查矩阵

### 1.1 十二大子板块核心机理、公式锚点与必避红线总表

> 下表严格锚定四份冻结报告的一手原文公式与负向消融实证；跨方法接线与门禁默认阈值属 **`[工程推论]`**，正式放量前须在目标模型与沙盒上执行 30–60 题闭卷 Pilot 实测。

| 赛道 / 板块 | 核心论文（`>=2026-10`）与原文数学机理 | 关键一手实证锚点 | 必须规避的致命踩坑 |
| :---: | :--- | :--- | :--- |
| **A1**<br>训推零漂移<br>([`01`](01_track_a_verifiable_rl_deep_dive.md)) | **`GRACE`** (`2612.02058`) 5 项偏差分解拆开权重滞后（刷新）vs 引擎数值差（截断）；**`SeqSC`** (`2612.02448`) 均值 1 鞅 + Doob 停时免 R3 稳 MoE；**`Drift & Distance`** (`2612.21267`) 双项 KL 距离律；**`VA-SPO`** (`2612.14253`) 比率方差双曲非对称裁剪 | `verl v0.10.0` 逐 token NVFP4 QAT 降 `k3_kl 0.060→0.0033`；`SeqSC` 降 30B FP4 KV 序列掩蔽率 `99%→14%` | 小批高滞后下裸 SC+TIS 仍会崩盘（须降 $\eta$ 或扩 $B$）；混淆刷新步与全步散度会致纯滞后误开截断 |
| **A2**<br>全错破冰桥<br>([`01`](01_track_a_verifiable_rl_deep_dive.md)) | **`APEX`** (`2612.19853`) PPL 预测 $t$-检验判别随机失败 vs 知识缺口 + $(1-u)$ 动态 SFT；**`SSR`** (`2611.00796`) 学生支撑集 $\delta=0.02$ 投影；**`SCOUT-OPD`** (`2612.21617`) Q2 选 `~0.004%` token + Hoeffding 风险预算；**`DSD`** (`2612.26111`) 正负方向分层 Top-`40%` | `SSR` 8B 4 轮救回 `147/197` (`74.6%`) 全错且降剧透 `1,272×`；`SCOUT-OPD` 省 `2.0–7.6×`；`DSD` 消除负尾垄断达梯度 SNR 甜点 | `APEX` 门控放宽至 $\ge \mu$ 失效；全量/全局 Top-$k$ OPD 被极端负尾吞噬或诱发复读崩塌 |
| **A3**<br>在线反作弊<br>([`01`](01_track_a_verifiable_rl_deep_dive.md)) | 腾讯 **`OER-Prop`** (`2611.32037`) D1–D4 洁净室 + D5 差分模糊 + 对立门禁 $2\land 3$ 零隐匿梯度；**`TMin`** (`2612.04874`) `Pass@8∈[1/8,6/8]` ZPD 轮换池 + 8 项核查表；**`Persistent Susceptibility`** (`2612.10167`) 临界点 $K^\star$ 与前 5–10 步动态探针 | `OER-Prop` `448/448` 误报任务 Gate $2\land 3$ `100%` 拦截；`TMin` 证实“事后单修单测必反弹”；`2612.10167` 证权重残留易感性不可被 SFT 洗净 | 迷信补完静态单测即安全；对经过带偏验证器 RL 的权重仅做干净 SFT 漂白而不回滚/不做 10 步动态探针 |
| **B1**<br>协议级 Rubric<br>([`02`](02_track_b_open_rubric_antihack_deep_dive.md)) | **`FORK`** (`2610.33512`) 信用预算 $a_{ji}=m_{ji}/K_j$ + 事实精确率 $F_\beta$；**`RuACT`** (`2611.09597`) 不可达→门控 OPSD / 饱和→保预算子条款；**`RAR²`** (`2611.39795`) Beta-Binomial 信度×区分度门控 + fail-open；**`Rubric-as-a-Variable`** (`2612.22475`) 5 人票无偏 $\hat{\sigma}_\eta^2$ | `RuACT` 救活 `60.88%` 失活条款；HealthBench 超 `40%` 方差属裁判抖动；9 裁判集成仍残留 `~50%` 共享系统误差 | 扁平加权和诱发召回灌水；误把全 0/全 1 或裁判抖动伪对比送进 GRPO；未减 $\bar{h}$ 导致系统高估共享误差 |
| **B2**<br>非生成/成对裁判<br>([`02`](02_track_b_open_rubric_antihack_deep_dive.md)) | **`Multi-Head ProbeRM`** (`2611.38668`) 冻结 6 层隐态 5 头线性探针；**`Gemini Decision 2`**（架构超参 **`[闭源未公开]`**）& **`Nemotron 3.5 Decision 8B`** 单次 Prefill 千题并行；**`Swap-Pair`** (`2611.38264`) 双序 Log-Odds + 迭代支配覆盖；**`RightDiff`** (`2611.32166`)/`STEP-GRM` (`2611.32161`)/`RednoteMT` (`2612.06874`) | `ProbeRM` 快 `17.5–20.7×`；`Gemini Decision 2` 256K/1,000 问/`120–170ms`；`Nemotron Decision 8B` 128K/`18ms`；`Swap-Pair` 治 Listwise `+22.4–31.1 pp` 诱饵翻转 | 多图整组直喂 Listwise VLM；将 `Nemotron Decision 8B` 滥用于多步难题精评（HLE `0%`、confidence 非校准概率）；纯结果 GenRM 事后编理由 |
| **B3**<br>反隐匿隔离<br>([`02`](02_track_b_open_rubric_antihack_deep_dive.md)) | Anthropic/MATS **`GRAFT`** (`2610.17062`) 并行 SwiGLU 梯度路由（$0\times/2\times$）+ 去路由二阶矩 AdamW + 训后切 $\theta_F$；**`Which Loopholes`** (`2611.29651`) $\text{Exposure}=p\times\text{FPR}$ 训前漏斗；Anthropic *Active Concealment*（诚实度改写 + 激活探针，权重层位 **`[闭源未公开]`**） | `Which Loopholes` 训前 `12/12` 精准命中；Anthropic 隐匿率 `0.25%→0.002%→<0.001%`、坦白率 `94%/97%`，探针 `top 0.004%` 截获文本裁判漏放案 | 对不完美监控器直接扣分（反诱发 `git update-index`/删审计日志等主动隐匿）；用 LoRA 替代并行 SwiGLU 做 `GRAFT`（梯度恒等导致定位失效） |
| **C1**<br>信用保真度<br>([`03`](03_track_c_long_horizon_agent_visual_rl_deep_dive.md)) | **`CA-VAL`** (`2612.23691`) 证自派生步信号与 MC 优势峰值仅 `r=0.246`；**`Fidelity-Resolution`** (`2612.24328`) 划门槛 $\rho_{\Delta V}\ge 0.772$；可验证归因推 **`GCA`** (`2610.23148`, $\kappa\le 10\%$)、**`RA-GRPO`** (`2612.00307`, 像素/报错字节归因 + L1 守恒)、**`SPLICE`** (`2611.34777`, 全挂选项 $\alpha=0.3$) 与 **`WebCatalyst ATC`** (`2611.05151`) | `RA-GRPO` 27B 4 轮胜 16 轮省 `84.3%` token；`SPLICE` 推 SWE-V `+9.8 pp` / BrowseComp `+9.1 pp`；`ATC` 收敛加速 `1.84×` | 将 $\rho_{\Delta V}<0.772$ 的自派生步分无界乘入主优势；`GCA` 放宽至 $\kappa=0.15$ 崩盘；`SPLICE` 监督完整后缀反跌 `-3.4 pp` 且贵 `3.9×` |
| **C2**<br>跨压缩与控制面<br>([`03`](03_track_c_long_horizon_agent_visual_rl_deep_dive.md)) | 承接 **`CompactionRL`** (`2607.05378` `[基线/早于2026-10]`) 全局可训 token 归一化；**`RECAP`** (`2611.31258`) 行为失真双梯度成对分裂；**`Hinge`** (`2612.23859`) 压前分叉 + 固定 $\omega_i$ + 成功同胞零均值效率；**`Tree-MSA`** (`2612.16864`) Heavy-First 块稀疏；**`Nacra`** (`2612.06559`) 6 态裁决机 + BSS 压缩 | `Hinge` 9B 64K SWE-V `52.40%`、动作降 `30.7–39.1%`；`Tree-MSA` 重算 `31.3%→4.3%` 提速 `1.31–1.77×`；`Nacra` BSS `16.4×` | `RECAP` 单开 $g_{\mathrm{sum}}$ 反跌 `-1.5%`；把沙盒 OOM/超时记为 `reward=0.0`（毒化 GRPO 组均值/方差）；压后才分叉丢对照 |
| **C3**<br>视觉代码内化<br>([`03`](03_track_c_long_horizon_agent_visual_rl_deep_dive.md)) | **`CodingDINO`** (`2611.40817`) `DINOv2+v3+Depth` + 统一 8 工具 Harness；**`Pictor-27B`** (`2612.02434`) AST 去注释图码同看 `IPR`；**`PhyCAD`** (`2611.09401`) 4 级 FEM + 分层平衡优势 HBA ($\lambda_L>2\lambda_w$)；**`BlenderFORGE`** (`2611.10768`) 独立子进程 + General-SFT 锚点；**`MolmoWeb 2`** (`2612.27067`) | `CodingDINO` 降 Betti L1 `-45.6%` 且 `85.4%` 单遍内化；`BlenderFORGE` `36:1` 锚点反转 `-3.0 pp → +12.0 pp`；`WebCatalyst` 27B 自托管裁判 $r=0.838$ | 缺通用 SFT 锚点直跑 3D RL 必退化；`PhyCAD` 扁平加权倒退 `-2.96 pp`；未清洗 JS 注释诱发 `+8.5` 注入漂移；改源码未重渲染放行 `finish` |
| **D1**<br>合模与低秩抗遗忘<br>([`04`](04_track_d_small_mid_efficiency_cot_deep_dive.md)) | **`MiniMax-M4`** (`2612.11484`, 规模 **`[未公开/待核实]`**) Scale-In MOPD + Muon $\beta=0.80$；**`Nemotron 3.5`** (`2610.38095`) 两阶段 MOPD（Stage 2 近端 $\alpha=0.2$）+ MTP Boosting；**`Nanbeige4.3-3B`** (`2612.22025`) CAS+RW-OPD；**`Structure Over Scale`** (`2611.27148`) 低中秩防坍缩；`Grafting`/`Tune for Retention`/`Endogenous Forgetting` | `Nemotron 3.5` MTP 接受长 `+21.8%`；`Structure Over Scale` 证高秩 LoRA $r\ge 128$ 奇异值秩坍缩，须选 $r=8\text{–}16$ / **DoRA** | 冷启动 RLVR 盲开高秩 LoRA $r\ge 128$ 或放大 BS 救高秩；Stage 2 MOPD 用 $\alpha=1.0$ 硬覆盖；以训练 CE/权重 $\ell_2$ 替代生成式留存评测 |
| **D2**<br>混合态与异步引擎<br>([`04`](04_track_d_small_mid_efficiency_cot_deep_dive.md)) | **`QwenKeep`** (`2612.22039`) KV + `float32` GDN 循环态双预算两阶段调度；**`Pacemaker`** (`2611.37166`) `Groups/s` L1–L3 闭环 + 分段反传；**`CoRoll`** (`2612.16393`) 锚链稀疏 BF16 增量混版批处理；`SkyRL v0.5.0` / `TRL v1.20.0` 稀疏核与 NVMe 卸载 | `QwenKeep` 397B SWE `3.71×`；`Pacemaker` 124B `1.30–1.84×`（长尾掩盖 `87.5%`）；`CoRoll` `2.53–2.90×` 省 `73.3%` 多版显存 | 混合 MoE 只管 KV 不管 `float32` 循环态槽触发驱逐雪崩；同步 `41 GB` 冻结 PLE N-gram 表；跨机搬运 Mamba 态而非轻量重预填充 |
| **D3**<br>守红线精准控长<br>([`04`](04_track_d_small_mid_efficiency_cot_deep_dive.md)) | **红线 `2607.09786`** `[基线/早于2026-10]`；免 RL **`StratEdit`** (`2612.04220`) 编辑 `<0.3%` 权重；**`SkipStop`** (`2612.25461`) 无验证器 Pinsker + 生存停时自蒸馏；**`AES`** (`2611.11901`) 后缀高熵节流；**`FT-GRPO`** (`2612.06666`) 冻结视觉探针平局破环；`HDM/CDPO` (`2611.16961`)、`LOrE` (`2612.13552`)、`Inkling 2 Mini`/`GLM-5.4`（RL 超参 **`[未公开/待核实]`**） | `2607.09786` 粗暴长度罚致忠实度 `-35~39%`；`StratEdit` `-57%` 长且 35B MoE `+10.1 pp`；`SkipStop` `-40%` tok；`HDM` P50 `-67~72.5%` | `SkipStop` 省去 $-\log m$ 或 LR 衰减（省 tok 从 `40%` 塌回 `7%`）；`FT-GRPO` 用长度破平局（VLAA `-20.9 pp`）；未经偏置提示披露红线单测即上线控长 |

### 1.2 五大开源框架与核心论文仓已核验真实配置键速查（`2026-12-17` 源码直拉实测）

| 框架 / 开源仓（锁定版本） | 已核验真实源码路径与生产关键开关 | 实测能力边界 / 硬约束 |
| :--- | :--- | :--- |
| **`verl@v0.10.0`** (`19/19`) | `verl/trainer/ppo/score_centering.py`（`score_centering=true`, `bypass_mode=true`, `loss_type=reinforce`, `rollout_is=token`, `topk_log_probs=128`）；`verl/utils/qat/nvfp4.py`（PTX `rcp.approx.ftz.f32`）；`verl/utils/real_nvfp4/megatron.py`；`scripts/rollout_logprob_diff.py` | SC 仅限 **V1 Trainer + `data_format=="thd"` + `rollout_is in {null,"token"}`**（暂未内置 `SeqSC`）；原生 NVFP4 强制 `PP=1` 且首 2/末 4 层保 BF16 |
| **`slime@v0.4.0`** (`4/4`) | `slime/utils/score_centering.py`（`--use-score-centering --score-centering-top-k <K>`）；`--use-tis --tis-clip 2.0 --tis-clip-low 0.5`；`--use-rollout-routing-replay` | 源码 L119 **显式禁止 `--use-score-centering` 与 `gspo` / `cispo` 同开** |
| **`ms-swift@v4.6.2`** (`3/3`) | `swift/rlhf_trainers/grpo_trainer.py`（实存 `sapo`/`cispo`/`fipo`/`real`、`tau_pos`/`tau_neg`、`rollout_importance_sampling_mode`、`off_policy_sequence_mask_delta`） | **`score_centering` 源码 `0` 命中**；Megatron GRPO 仍为同步路径，异步依赖 HF/FSDP2 |
| **`SkyRL@skyrl-v0.5.0`** (`8/8`) | `optimizer_offload_to_disk.py`（`optimizer_offload_to_disk.dir` 拒 tmpfs，501B 内存 `13.5→≤3.2 TB`）；`patch_sparse_mla_nope.py`（TileLang `SparseMLA`）；`glm5_next/dsa.py`（`SKYRL_DSA_INDEXER_TP_SHARD=1`）；`mcore_ext/kda.py`（PR `#2418` Ulysses CP `a2a_cp_to_hp`/`a2a_hp_to_cp`）；默认 `enable_score_centering=true`；`qwen4_exp/` & `complete_export.py` | **见 §1.3 预警 #1**：`SKYRL_KDA_CP_EXCHANGE=allgather` 属未合入 `open PR #2437`，在 `v0.5.0`/`main` 中**静默无效** |
| **`TRL@v1.20.0`** (`6/6`) | `trl/kernels/sparse_attention.py`（Qwen4 64K 稀疏树核 `6.4×`）；`weight_transfer.py`（`--sleep-preserve-parameter-names '*.ple_embedding.*'`，同步 `22.6s→1.75s`）；`grpo_config.py`（`pad_to_multiple_of="auto"` 治 cuDNN 128 对齐 NaN）；`async_grpo_trainer.py`；`distillation_trainer.py` | 面向单机/中小集群敏捷异步与树打包；缺跨节点 Megatron 5D 并行 |
| **`CodingDINO` / `Nacra` / `RA-GRPO` / `RECAP` / `MolmoWeb 2`** (`14/14`) | `CodingDINO`: `configs/vision2code/harness_source_manifest.json`、`research/vision2code_agentic_rl/{configs/...,src/.../tools.py[L66–72,L87–94,L116],rewards/depth.py[L12–13,L48–51]}`；`Nacra`: `models.py`, `verdicts.py`；`RA-GRPO`: `ragrpo/credit.py`；`RECAP`: `recap_teacher.py`；`MolmoWeb 2`: `molmoweb2_vllm.py`, `mcp_server.py` | **见 §1.3 预警 #4**：`CodingDINO` 论文 `TP/PP/CP=4/1/4` 与开源默认 `4/2/1` 不同；`PhysAGI/PhyCAD` 仅 README-only |

### 1.3 四项一手源码与仓库实测高危预警（`2026-12-17` 冻结实证）

1. **`SkyRL skyrl-v0.5.0` `PR #2437` 仍为 `open` 未合入**：虽列入 v0.5.0 Release Notes，但 GitHub API 实测 `skyrl-project/SkyRL/pulls/2437` 为 **`state: open, merged: false`**，`mcore_ext/kda.py` 中 `SKYRL_KDA_CP_EXCHANGE` **`0` 命中**——在 `skyrl-v0.5.0`/`main` 配置 `SKYRL_KDA_CP_EXCHANGE=allgather` **静默无效**；生产 1M 上下文应走已合入的 `#2418` Ulysses All-to-All、`patch_sparse_mla_nope.py` 与 `SKYRL_DSA_INDEXER_TP_SHARD=1`。
2. **`AES`（`2611.11901`）官方代码仓返回 HTTP `404`**：论文正文所附 `https://github.com/MobiusDai/AES` 于 `2026-12-17` 实测 `404`（尚未公开），工程落地须按 [`04`](04_track_d_small_mid_efficiency_cot_deep_dive.md) §3.3 公式自研并过单测。
3. **Score Centering 跨框架硬边界**：`ms-swift v4.6.2` 未实现 SC；`verl v0.10.0` SC 仅限 `V1 + thd + bypass_mode=true + reinforce + token IS`（无 `SeqSC`）；`slime v0.4.0` 源码 L119 禁 SC 与 `gspo`/`cispo` 同开。
4. **视觉代码仓实测差异**：`CodingDINO` 论文 Table 10 主实验为 `TP/PP/CP = 4/1/4`，而开源 `base_template.json` 默认为 `4/2/1`；`PhysAGI/PhyCAD` 当前仅含 README 无源码。

### 1.4 按业务场景与硬件档位“拿来即用”最小改造起点 `[工程推论]`

| 目标场景与集群档位 | 首选落地组合 `[工程推论]` | 上线前硬门槛 |
| :--- | :--- | :--- |
| **短程数学 / 单测代码**（`1–2×8 GPU`） | `verl@v0.10.0` V1 + `score_centering=true`（MoE/FP4 开 QAT 并扩展 `SeqSC`+`GRACE`）；全错组接 `APEX`/`SSR`/`DSD`($\rho=0.4$)；沙盒并轨 `OER-Prop` + 10 步 `Persistent Susceptibility` 探针 | 初始 `k3_kl` BF16 `<0.001` / FP4 `<0.008`；`OER` Gate $2\land 3$ 误报率 `0%` |
| **开放 Rubric 与反隐匿** | `FORK` + `RuACT` + `RAR²` + 5 人票共享误差审计；高通量初筛接 `ProbeRM` / `Nemotron Decision 8B` / `Gemini Decision 2`；多图胶着用 `Swap-Pair`；不完美监控器走 `GRAFT` 路由 + 诚实度改写 | `Swap-Pair` 抗诱饵单测全过；监控器绝不直接入奖励函数 |
| **27B 级 3D/2D/CAD/SWE 多轮 Agent** | `Nacra` 6 态控制面（`INFRA→None`）+ `BlenderFORGE` `10:1–36:1` 通用 SFT 锚点 + `Hinge`/`RECAP` 双梯度 + `Tree-MSA` + 仅放行 $\rho_{\Delta V}\ge 0.772$ 的 `CodingDINO`/`Pictor`/`PhyCAD HBA`/`RA-GRPO`/`GCA`($\le 10\%$) | 过 `03` §4.2 全部 8 项无 GPU CI 门禁；`SPLICE` 须 $\pi_{\text{old}}$ 延续验真 |
| **2B–9B 单机 & 35B 混合 MoE（1–2 机）** | 2B–9B 走 `CAS+RW-OPD` → **DoRA $r=16$** + `TRL v1.20.0` + 冷却 MLE 回放；35B 混合 MoE 走 `2-Phase MOPD`（Muon $\beta=0.80$, $\alpha=0.2$）+ `sparse_attention` + `--sleep-preserve-parameter-names '*.ple_embedding.*'` + `QwenKeep`；控长首推 `StratEdit` / `SkipStop` | 50 步有效秩比 $\rho/r>0.2$；必过 `2607.09786` `[基线/早于2026-10]` 披露红线 |
| **35B–124B 混合 MoE（4 机 128K–1M）** | `SkyRL@skyrl-v0.5.0`（NVMe 卸载 + `SparseMLA` + `SKYRL_DSA_INDEXER_TP_SHARD=1` + `#2418` Ulysses KDA CP，*避开未合入 `#2437`*）+ `Pacemaker` L1–L3 弹性协编 + 探索瓶颈外挂 `LOrE` | 每 50 步跑 `{MMLU,MATH,WildGuard}` 留存门控与 `Pass@64` 遗忘回测 |

---

## 二、跨赛道共性架构与 41 项 CPU 最小单测不变量总索引 `[工程推论]`

```mermaid
flowchart LR
    L0["L0 确定性控制面 & 零漂移\nNacra 6态 / TITO / SeqSC / GRACE\nverl FP4 QAT / PLE 免同步"]
    L1["L1 可达破冰 & 防坍缩\nAPEX / SSR / SCOUT-OPD / DSD\nSPLICE / 2-Phase MOPD / DoRA r=16"]
    L2["L2 保真信用 & 协议 Rubric\nFidelity>=0.772 / GCA / RA-GRPO\nFORK / RuACT / RAR2 / Hinge / RECAP"]
    L3["L3 纵深反作弊 & 梯度隔离\nWhich Loopholes / OER-Prop\nGRAFT SwiGLU / 10步易感探针"]
    L4["L4 混合态引擎 & 安全控长\nQwenKeep / Pacemaker / CoRoll\nStratEdit / SkipStop / CoT红线"]
    L0 --> L1 --> L2 --> L3 --> L4
```

### 2.1 五条跨赛道统一工程架构公理 `[工程推论]`

1. **数值零漂移先于算法调优**：先把 `TITO + Score Centering/SeqSC + NVFP4/MXFP4 QAT / Router Replay + float32 循环态 + 冻结 PLE 免同步` 压至 `k3_kl < 1e-3–4e-3`，再评价任何策略梯度算法收益。
2. **保真度门禁先于信用分辨率**：步级信用、Rubric 条款与沙盒回报入梯度前，必经三道硬过滤——独立 Oracle 保真门槛（$\rho_{\Delta V}\ge 0.772$）、裁判信度/活跃度门控（`RAR²`/`RuACT`/`FORK`）与基建故障剥离（`Nacra` `INFRA→None`）。
3. **全错破冰遵循“学生可达 + 稀疏局部锚定”**：跨 A/C/D 赛道一致证伪“监督 off-policy 完整教师后缀”——从 `SSR` 支撑投影、`SCOUT-OPD` `0.004%` 纠偏、`DSD` 40% 分层、`SPLICE` $\alpha=0.3$ 局部选项到 `Scale-In / 2-Phase MOPD`，均须锚定在学习者分布可达的最小高信息分叉。
4. **反作弊从“事后扣分”转向“训前暴露度 + 训中修境 + 梯度路由 + 动态探针”**：不完美监控器禁入奖励（改 `GRAFT` 路由），静态单测禁停步不前（改 `OER-Prop` 闭环），带偏 RL 权重禁靠 SFT 漂白（须回滚或过 10 步 `Persistent Susceptibility` 探针）。
5. **提效与控长以“零 CoT 可监控退化 + 零秩坍缩/内生遗忘”为底线**：低秩 RLVR 必盯奇异值有效秩比 $\rho/r$ 与冷却 MLE 回放；所有控长模型上线前必过留出集偏置提示披露单测（守 `2607.09786` `[基线/早于2026-10]` 红线）。

### 2.2 全部 41 项零 GPU 单测不变量总索引（面向 `AgenticRL-Guide/lab/` 落盘）`[工程推论]`

> 共计 **`41` 项确定性 CPU 不变量**（Track A `9` + Track B `6` + Track C `12` + Track D `14`），其中 **`18 / 18` 项**（Track B `6/6` + Track C `12/12`）已在独立核验中抽出实盘跑通；其余 `23` 项具完备公式与断言规格，可直接写入 `AgenticRL-Guide/lab/` 构成统一 CI 门禁。

- **Track A · `9` 项规格（[`01` §A4.2](01_track_a_verifiable_rl_deep_dive.md)，建议落点：`moe_tim_and_rubric_lab.py` 扩展 + `tests/test_track_a_invariants.py`）**：
  - `UT-1` Top-$k$ Score Centering 零期望梯度 & 极值防 NaN（`2609.20807` `[基线/早于2026-10]`）；`UT-2` `SeqSC` 鞅均值 1、$t=\tau$ 仍减 $c_\tau$ 零漂移 & 过冲 $\le 2c$；`UT-3` `GRACE` 泄漏三角不等式 & 纯滞后闭截断门/量化永久开门；
  - `UT-4` `VA-SPO` 双曲极点防护 & 单调非对称裁剪；`UT-5` `APEX` $t$-门控与 SFT 损失解耦；`UT-6` `SSR` 支撑比值不变 / 空支撑回退 / 去剧透；
  - `UT-7` `SCOUT-OPD` 等成功率零梯度 & $\mu_h$ 守恒；`UT-8` `DSD` 逐 rollout 方向比例守恒 & 剔除 $A_t=0$；`UT-9` `OER` 对立门禁 $2\land 3$ 误报自抵消 & 10 步动态探针告警。
- **Track B · `6 / 6` 已实盘通过（[`02` §4.1–4.3](02_track_b_open_rubric_antihack_deep_dive.md)，建议落点：直接合入现有 `AgenticRL-Guide/lab/moe_tim_and_rubric_lab.py` + `graft_routing_lab.py`）**：
  - `B-1` `FORK` 废话追加召回不变而 Precision/$F_\beta$ 严格单降 & $1/K_j$ 稀释；`B-2` `RuACT` 子条款预算守恒（`<1e-12`）& 过滤全 0/1 & `teacher_gate`；`B-3` `RAR²` Beta-Binomial 稳定区分 $R_r>0.90$ vs 噪声 $<0.30$ & fail-open；
  - `B-4` `Rubric-as-a-Variable` 条件独立 $\hat{\sigma}_\eta^2\to 0$ 无偏；`B-5` `Swap-Pair` 首槽偏置 $+b_0$ 逐比特不变 & 覆盖诱饵不改胜者（极端零和 3-环加 `round(...,12)`）；`B-6` `GRAFT` `SwiGLUAdapter` 零初始扰动、未标记零和基线 & 去路由 `v` 非塌缩。
- **Track C · `12 / 12` pytest 实盘通过（[`03` §1.7/2.6/3.7/4.2](03_track_c_long_horizon_agent_visual_rl_deep_dive.md)，建议落点：`lab/agent_credit_compaction_visual_lab.py` + `tests/test_track_c_invariants.py`）**：
  - `test_c1_invariants` (4)：① `GCA` $|\epsilon_{i,t}|\le 0.10$ 严格保号 & 结构标签豁免；② `RA-GRPO` L1 范数守恒（`<1e-5`）& `length`/`err_byte` 掩码；③ `WebCatalyst ATC` 均值守恒 $\overline{\widehat{A}}=A_i$；④ `SPLICE` Softmax 期望 $\widehat{Q}\ge$ 均匀均值；
  - `test_c2_invariants` (4)：⑤ `Nacra` 6 态裁决 `INFRA/VOID/STALE/PENDING` 严禁非 `None` reward；⑥ `Hinge` 固定 $\omega_i$ + 成功同胞零均值效率 + 前缀隔离；⑦ `RECAP` `prompt_logprobs` 偏移对齐与容量边界；⑧ `Nacra` BSS `float16` 无损往返；
  - `test_c3_invariants` (4)：⑨ `PhyCAD HBA` $\lambda_L>2\lambda_w$ 严格跨级支配；⑩ `CodingDINO` `depth_agreement` 正仿射不变 & NaN 抛 `RewardInfrastructureError`；⑪ `verified_current_render` 改码未渲禁 `finish`；⑫ `WebCatalyst` `Visual Anchor` 单侧惩罚 + Usability Cap 硬封顶（*§4.2 另串联出 8 项上线前 CI 门禁，含 `Pictor` 清洗零泄漏 `test_pictor_sanitizer_zero_leak`*）。
- **Track D · `14` 项规格（[`04` §1.6/2.6/3.6](04_track_d_small_mid_efficiency_cot_deep_dive.md)，建议落点：`lab/compact_mopd_hybrid_cot_lab.py` + `tests/test_track_d_invariants.py`）**：
  - D1 (5)：`test_rw_opd_weight_invariance`、`test_proximal_teacher_lower_bound`（$\alpha=0.2 \implies \widehat{A}_t \ge \log 0.8$）、`test_lora_rank_collapse_canary`（$\rho/r<0.15$ 告警）、`test_grafting_fisher_mask_zeroing`、`test_endogenous_replay_cooldown`；
  - D2 (4)：`test_qwenkeep_dual_budget_admission`、`test_pacemaker_segmented_grad_bit_equivalence`（FP32 `<1e-6`）、`test_coroll_anchor_chain_bit_exactness_and_restore`（BF16 逐比特相等）、`test_trl_ple_skip_and_cudnn_128_pad`；
  - D3 (5)：`test_ft_grpo_strict_order_preservation`、`test_aes_prefix_and_incorrect_invariance`、`test_skipstop_survival_monotonicity_and_e_t_exclusion`、`test_stratedit_gamma_gate_and_qiter_tolerance`、`test_cot_monitorability_canary`（守 `2607.09786` `[基线/早于2026-10]` 红线：较等长随机删句披露差 $\ge -5\text{ pp}$、捕获跌幅 `<5%`）。
- **面向 `AgenticRL-Guide/lab/` 的四模块优先落盘路线 `[工程推论]`**：

| 优先级 | 目标文件（`AgenticRL-Guide/lab/`） | 迁入核心算法原语与单测范围 | 当前代码就绪度 |
| :---: | :--- | :--- | :---: |
| **P0** | `moe_tim_and_rubric_lab.py`（扩展现有文件） | 直接合入 Track B `6/6` 已实盘通过的 `FORK`/`RuACT`/`RAR²`/`RAV`/`Swap-Pair`/`AWE` 原语，增补 Track A `SeqSC`/`GRACE`/`DSD` | Track B 零依赖代码与单测**即合即跑** |
| **P0** | `agent_credit_compaction_visual_lab.py` + `tests/test_track_c_invariants.py` | 直接落盘 Track C `12/12` 已实盘通过的 `test_c1/c2/c3_invariants`（`GCA`/`RA-GRPO`/`ATC`/`SPLICE`/`Nacra`/`Hinge`/`RECAP`/`HBA`/`CodingDINO`）+ `Pictor` 清洗 | `pytest` 套件已完整跑通 |
| **P1** | `graft_routing_lab.py` + `tests/test_track_a_invariants.py` | 补齐最小 PyTorch `GRAFT`（`SwiGLUAdapter` + 去路由二阶矩 AdamW）与 Track A `UT-1`–`UT-9`（`APEX`/`SSR`/`SCOUT-OPD`/`VA-SPO`/`OER` 门禁） | 最小 PyTorch 与算法伪代码完备 |
| **P1** | `compact_mopd_hybrid_cot_lab.py` + `tests/test_track_d_invariants.py` | 优先落地 `test_lora_rank_collapse_canary`、`test_trl_ple_skip_and_cudnn_128_pad` 与 `test_cot_monitorability_canary`（守 `2607.09786` `[基线/早于2026-10]` 红线）及剩余 D1–D3 不变量 | 14 项数学断言与算法伪代码完备 |

---

## 三、6 份子文档（5 份冻结深拆 + 五阶段实战路线图）与伴生全景总纲导航

| 序号 | 文档相对路径 | 篇幅与核心内容 | 核验状态 |
| :---: | :--- | :--- | :---: |
| **01** | [**`01_track_a_verifiable_rl_deep_dive.md`**](01_track_a_verifiable_rl_deep_dive.md) | `930` 行 · 短程可验证 RL：`GRACE`/`SeqSC`/`Drift & Distance`/`VA-SPO` + `verl v0.10.0` NVFP4/MXFP4 QAT & SC 源码、`APEX`/`SSR`/`SCOUT-OPD`/`DSD`、`OER-Prop`/`TMin`/`Persistent Susceptibility`（`18` arXiv、`26` 框架源码路径、`9` 项 CPU 单测规格）。 | **PASS** (`P0=0, P1=0`) |
| **02** | [**`02_track_b_open_rubric_antihack_deep_dive.md`**](02_track_b_open_rubric_antihack_deep_dive.md) | `956` 行 · 开放 Rubric 与反隐匿：`FORK`/`RuACT`/`RAR²`/`Rubric-as-a-Variable`、`ProbeRM`/`Gemini Decision 2`/`Nemotron 3.5 Decision 8B`/`Swap-Pair`/`RightDiff`/`STEP-GRM`/`RednoteMT`、`GRAFT`/`Active Concealment`/`Which Loopholes`（`21` arXiv、零依赖审计代码 + **`6/6` 单测实盘通过**）。 | **PASS** (`P0=0, P1=0`) |
| **03** | [**`03_track_c_long_horizon_agent_visual_rl_deep_dive.md`**](03_track_c_long_horizon_agent_visual_rl_deep_dive.md) | `1,276` 行 · 长程 Agent 与视觉代码 RL：`CA-VAL`/`Fidelity-Resolution`/`GCA`/`RA-GRPO`/`SPLICE`/`WebCatalyst`、`CompactionRL` `[基线/早于2026-10]`/`RECAP`/`Hinge`/`Tree-MSA`/`Nacra`、`CodingDINO`/`Pictor-27B`/`PhyCAD`/`BlenderFORGE`/`MolmoWeb 2`（`22` arXiv、`14` 论文源码路径、**`12/12` pytest 实盘通过**）。 | **PASS** (`P0=0, P1=0`) |
| **04** | [**`04_track_d_small_mid_efficiency_cot_deep_dive.md`**](04_track_d_small_mid_efficiency_cot_deep_dive.md) | `708` 行 · 小中尺寸提效与可监控控长：`MiniMax-M4`/`Nemotron 3.5`/`Nanbeige4.3-3B`/`Structure Over Scale`/`Grafting`、`QwenKeep`/`Pacemaker`/`CoRoll` + `SkyRL v0.5.0`/`TRL v1.20.0` 源码、`StratEdit`/`SkipStop`/`AES`/`FT-GRPO`/`HDM-CDPO`/`LOrE`/Looped（`20` arXiv、`14` 框架源码路径、`14` 项单测规格）。 | **PASS** (`P0=0, P1=0`) |
| **05** | [**`05_verification_audit.md`**](05_verification_audit.md) | `185` 行 · 独立核验员 `verifier-2` 终审台账：`75` 篇去重 arXiv、`59` 篇全文 HTML、`37` 非 arXiv URL、`54` 源码路径、`18/18` 单测实盘记录、`1 P0 + 6 P1` 缺陷闭环证据与事实/推论透明边界。 | **终审签发** (`ALL PASS`) |
| **06** | [**`06_post_sft_rl_execution_roadmap.md`**](06_post_sft_rl_execution_roadmap.md) | **可执行实战路线图** · 做完 SFT 之后如何用 RL 提升能力（Stage 0 → Stage 4）：3 条避坑前提、五阶段 Mermaid 流程图与总控表、ZPD 分桶与 `Nacra` 隔离、有/无强师可选破冰桥、六大框架源码配置键与 30 步 Canary、放量三步走（含 `MiniMax-M4` / `Nemotron 3.5` MOPD 与长窗 RFT）、守 `2607.09786` `[基线/早于2026-10]` 红线控长与三档硬件速查卡。 | **基于冻结基线汇编** |
| **伴生** | [**`post-sft-rl-frontier-survey-20261217/README.md`**](../post-sft-rl-frontier-survey-20261217/README.md) | 2026 Q4 国内外大厂 Post-SFT RL 全景调研总纲（`193` 篇 arXiv + `92` 条外链 + 14 个开源框架横评 + 六大行业共识与五道微型 Pilot 门禁，`P0=0, P1=0`）。 | **伴生前序** (`ALL PASS`) |
