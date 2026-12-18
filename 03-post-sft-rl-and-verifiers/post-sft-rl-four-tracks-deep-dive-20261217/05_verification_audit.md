# 05 · 四大赛道深度专题调研独立事实核查与公式/源码门禁终审报告（Verification Audit Ledger）

- **核验日期**：`2026-12-17`
- **核验角色**：`verifier-2`（独立事实核查与公式/源码门禁验证员，全程只读核验 `01_*`–`04_*`，仅通过消息板向对应作者发出精确行号与一手反证打回修改、零越权编辑）
- **核验基准复用**：承接前序概览版 [04_verification_audit.md](../post-sft-rl-frontier-survey-20261217/04_verification_audit.md) 的 `193` 篇去重 arXiv 基线清单，并升级至**原文 HTML LaTeX 公式、主表与负向消融表逐格对账、开源仓精确源码路径/行号/配置键直拉核验、以及可执行单元测试不变量实盘运行**四重深核标准。
- **核验对象（4 份深度专题报告，共 `3,870` 行）**：
  1. [01_track_a_verifiable_rl_deep_dive.md](01_track_a_verifiable_rl_deep_dive.md)（`track-a`，`930` 行）
  2. [02_track_b_open_rubric_antihack_deep_dive.md](02_track_b_open_rubric_antihack_deep_dive.md)（`track-b`，`956` 行）
  3. [03_track_c_long_horizon_agent_visual_rl_deep_dive.md](03_track_c_long_horizon_agent_visual_rl_deep_dive.md)（`track-c`，`1,276` 行）
  4. [04_track_d_small_mid_efficiency_cot_deep_dive.md](04_track_d_small_mid_efficiency_cot_deep_dive.md)（`track-d`，`708` 行）
- **终审结论**：**全部 4 份深度专题报告均已通过独立硬核验并达成 `P0 = 0, P1 = 0`（ALL PASS）**。全流程共截获并推动闭环修正 **`1 处 P0 + 6 处 P1`（100% 实盘复核关闭）**，另记录 **`3 处轻微 P2`**（不阻断放行，完整留档备查）。

---

## 一、终审汇总看板（Executive Verification Scorecard）

| 报告文件 | 负责调研员 | 行数 | 核验轮次 | 唯一 arXiv 全检数<br>(`>=2026-10` / `<2026-10` / 失实) | HTML 全文公式/表格精核 | 非 arXiv 外链与源码路径实测 | 单测不变量与伪代码核验 | 初审缺陷<br>(`P0 / P1 / P2`) | 终审状态<br>(`P0 / P1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :---: |
| [01_track_a_verifiable_rl_deep_dive.md](01_track_a_verifiable_rl_deep_dive.md) | `track-a` | 930 | 1 (`#31→#35`) | **18** (`12` / `6` / `0`) | **12 / 12** 篇 Q4 全文 HTML（含 11 篇主力 + `2611.21791`） | 3 论文仓 + `verl@v0.10.0`(19) / `slime@v0.4.0`(4) / `ms-swift@v4.6.2`(3) 共 **26/26** 源码路径 HTTP 200 | 11 伪代码/配置块 + 9 项 CPU 不变量规格（`UT-1`–`UT-9`） | `0 / 0 / 2` | **PASS (`0 / 0`)** |
| [02_track_b_open_rubric_antihack_deep_dive.md](02_track_b_open_rubric_antihack_deep_dive.md) | `track-b` | 956 | 1 (`#32→#36`) | **21** (`15` / `6` / `0`) | **15 / 15** 篇 Q4 全文 HTML（11 主力 + 4 补充） | **13/13** 外链 HTTP 200（Google 3 / NVIDIA 3 / Anthropic 2 / 5 论文仓）+ 本地 `AgenticRL-Guide/lab/` 4 函数实存 | L543–840 零依赖 Python 审计代码实盘运行通过 **`6/6`** 不变量 | `0 / 0 / 1` | **PASS (`0 / 0`)** |
| [03_track_c_long_horizon_agent_visual_rl_deep_dive.md](03_track_c_long_horizon_agent_visual_rl_deep_dive.md) | `track-c` | 1,276 | 2 (`#34→#37→#38→#39`) | **22** (`15` / `7` / `0`) | **16 / 16** 篇（15 篇 Q4 + `2607.05378` 基线）全文 HTML | **7/7** 论文仓 HTTP 200（确认 `PhyCAD` 仅 README）+ **14/14** 仓库内源码/配置路径 HTTP 200 与精确行号对齐 | 3 组 CPU `pytest` 套件实盘运行通过 **`12/12`** 不变量 | `1 / 4 / 0` | **PASS (`0 / 0`)** |
| [04_track_d_small_mid_efficiency_cot_deep_dive.md](04_track_d_small_mid_efficiency_cot_deep_dive.md) | `track-d` | 708 | 2 (`#33→#40→#41→PASS`) | **20** (`16` / `4` / `0`) | **17 / 17** 篇（16 篇 Q4 + `2607.09786` 红线）全文 HTML | `SkyRL@v0.5.0`(8+PR API) / `TRL@v1.20.0`(6) 共 **14/14** 源码路径 + 3 份 HF `config.json` + 2 官博 + 7 论文仓（6×200 + 1×404 已标注） | 4 段核心算法伪代码 + 14 项最小可测不变量规格（D1:5 / D2:4 / D3:5） | `0 / 2 / 0` | **PASS (`0 / 0`)** |
| **跨报告去重总计** | **4 位调研员** | **3,870** | **1–2 轮/篇** | **75 篇去重全检**<br>（`57` 篇 `>=2026-10` + `18` 篇 `<2026-10`，**`0` 失实、`0` 漏标**） | **`59 / 75` 全文 HTML**<br>（其中 **`57 / 57 = 100%`** 的 `>=2026-10` 论文全文精核） | **37 条去重正文非 arXiv URL**（`36` HTTP 200 + `1` 论文附链 404 已标）+ **54 条开源仓精确源码/配置文件直拉实测** + 3 份 HF `config.json` + 1 本地实验脚本 | 实盘执行 **`18/18`** 项 Python/pytest 不变量 + 审查 **`23`** 项规格不变量 | **`1 P0 + 6 P1 + 3 P2`** | **ALL PASS (`P0=0, P1=0`)** |

> **核验工具链**：所有外网实测均经 `${WORKSPACE}` 标准化外网核验脚本调用 `https://export.arxiv.org/api/query`、`https://arxiv.org/html/<id>`（完整保留 LaTeXML `<math alttext="...">` 公式符号）、`https://raw.githubusercontent.com/<owner>/<repo>/<ref>/<path>`、GitHub Release 页面与 Pull Request API、Hugging Face `resolve/main/config.json` 与 `raw/main/README.md`，以及 Google / NVIDIA / Anthropic / Thinking Machines / Z.ai 官方页面与前端构建产物。

---

## 二、arXiv 文献全检、HTML 原文公式与主/消融表深核明细

### 2.1 全量去重与基线承接统计

- **跨报告总引用 vs 去重**：4 份报告合计引用 `81` 篇次 arXiv ID，跨赛道去重后为 **`75` 篇唯一 arXiv 论文**（`57` 篇首发日 `>= 2026-10-01`，`18` 篇 `< 2026-10-01`）。
- **基线清单复用**：`71 / 75` 篇复用自前序 `193` 篇概览调研已验真集合；本次深度调研新引入 **`4` 篇历史奠基/评测基线**并全部实测 arXiv API 与 `[基线/早于2026-10]` 标注：
  - `1707.06347`（`2017-07-20`，*Proximal Policy Optimization Algorithms*，Track C）
  - `2402.03300`（`2024-02-05`，*DeepSeekMath*，Track C）
  - `2503.09516`（`2025-03-12`，*Search-R1*，Track C）
  - `2510.25726`（`2025-10-29`，*The Tool Decathlon*，Track B）
- **跨月编号/首交日边界精确核验**：`2611.31258`（*RECAP*）arXiv 编号前缀为 `2611.*`，API `<published>` 为 `2026-10-19`，准确归属 `2026-10` 窗口且在 Track C 显式注明；全部 `18` 篇 `< 2026-10-01` 基线在每份出现它的报告中均**100% 显式标注 `[基线/早于2026-10]`**（无漏标）。

### 2.2 四大赛道原文 HTML 公式、符号与消融表深核台账（`57/57` Q4 论文 `100%` 覆盖）

#### Track A（`01_track_a_verifiable_rl_deep_dive.md`，12 篇 Q4 全文 HTML 核验）
- **A1 · 数值/采样失配与策略优化**：
  - `GRACE`（`2612.02058v2`, `2026-12-01`）：核验 Alg. 1 触发门控、五项偏差分解（Theorem 3.1：单前缀 I–III + 轨迹级 IV–V）与主表耗时 `94s / 98s / 106s / 112s` 及基座分母完全一致。
  - `SeqSC`（`2612.02448v1`, `2026-12-01`）：核验 Eq. 6–16 序列级中心化推导、30B FP4 KV 序列掩蔽率 `99% → 14%` 与 200 步曲线指标一致。
  - `Drift & Distance`（`2612.21267v1`, `2026-12-14`）：核验双 KL 定律、梯度分解与 `SkyRL + vLLM` 消融设置（Dr. GRPO 去标准差优势、普通 SGD、temp=1.0）。
  - `VA-SPO`（`2612.14253v1`, `2026-12-09`）：核验原文表内勘误（均值 `39.26` vs 算术平均 `39.42` 均已如实交叉说明）及裁剪率 `30.51% / 34.99%` 原文一致。
  - `RSC`（`2611.21791v1`, `2026-11-16`）：HTML 核验标题、作者与 L109 对比行数值口径。
- **A2 · 离线指导、支撑投影与蒸馏**：
  - `APEX`（`2612.19853v1`, `2026-12-12`）：核验 Eq. 4–12 PPL $t$-检验自适应门控与 Appendix A 全部超参。
  - `SSR`（`2611.00796v1`, `2026-10-31`）：核验学生支撑 KL 投影、`197/628` 题集、`1,272×` 泄漏压降及模型名 `Gpt-5.6-sol-xhigh` 一致。
  - `SCOUT-OPD`（`2612.21617v1`, `2026-12-14`）：核验 Eq. 13 Q2 Hoeffding 稀疏校准与 `2.0–7.6×` 相对提速口径。
  - `DSD`（`2612.26111v1`, `2026-12-16`）：核验方向分层梯度分解公式、相对增益与 `40%` SNR 甜点消融一致。
- **A3 · 坏验证器修复与持久易感性**：
  - `OER-Prop`（`2611.32037v1`, `2026-11-24`）：核验 D1–D5 缺陷状态机、代理奖励与 `448/448` Gate 2∧3 通过率及单修单测反弹实证。
  - `TMin`（`2612.04874v1`, `2026-12-03`）：核验核心公式、`Pass@8 ∈ [1/8, 6/8]` ZPD 池化与 Table 3 消融一致。
  - `Persistent Susceptibility`（`2612.10167v1`, `2026-12-07`）：核验 Eq. 1/3 一阶失控临界点 $K^\star$、超鞅界与 Tables 9–11 双重分离及前 10 步动态探针数据一致。

#### Track B（`02_track_b_open_rubric_antihack_deep_dive.md`，15 篇 Q4 全文 HTML 核验）
- **B1 · 开放式 Rubric 奖励设计与可靠性建模**：
  - `FORK`（`2610.33512v1`, `2026-10-24`）：核验信用预算分配 $a_{ji}=m_{ji}/K_j$、$F_\beta$ 目标与负向消融一致。
  - `RuACT`（`2611.09597v1`, `2026-11-06`）：核验不可达门控 OPSD 与饱和保预算子条款分解公式及主表一致。
  - `RAR²`（`2611.39795v1`, `2026-11-29`）：核验 Beta-Binomial 过离散参数 $\phi \ge 1/(K+1)$ 网格后验公式与消融一致。
  - `Rubric-as-a-Variable`（`2612.22475v1`, `2026-12-14`）：核验 Eq. C10 五评委无偏共享误差方差估计 $\hat{\sigma}_\eta^2$ 与大样本控因实证一致。
  - 补充论文 `MetaRubric`（`2610.02824v1`）、`What Makes a Good Rubric Reward?`（`2612.16829v1`）、`Verifier-Truth Gap`（`2612.20932v1`）均核验 HTML 原文结论。
- **B2 · 低延迟评委、生成式裁判与排序脆弱性**：
  - `Multi-Head ProbeRM`（`2611.38668v1`, `2026-11-28`）、`Swap-Pair`（`2611.38264v1`, `2026-11-27`，核验 `+22.4–31.1 pp` 诱饵翻转与双序 Log-Odds 覆盖规则）、`RightDiff`（`2611.32166v1`, `2026-11-24`）、`STEP-GRM`（`2611.32161v1`, `2026-11-24`）、`RednoteMT`（`2612.06874v1`, `2026-12-04`，核验 `Xiaohongshu Inc. + 浙江大学` 归属与指标）全部公式与主表一致。
  - 商业/开放模型官方实页核验：Google `Gemini Decision 2`（blog + 2 API docs：`256K` 上下文、`1,000` 问、`120–170ms`，未公开架构/训练超参全部显式标 `[闭源未公开]`）；NVIDIA `Nemotron 3.5 Decision 8B`（blog + BF16/NVFP4 HF README：实测核验 `37` 公开指数 + `5` 额外测试 = `42` 总项、`139 NVFP4 + 99 FP8` 层、`18ms`、Transformers 5.23 `26 opts / 64 questions` 上限完全吻合）。
- **B3 · 反 Reward Hacking 与机制可解释性防线**：
  - `GRAFT`（`2610.17062v1`, `2026-10-12` + Anthropic 官博）：核验并行 SwiGLU 梯度路由、去路由二阶矩 AdamW 与 LoRA 定位失效证明一致。
  - `Which Loopholes Get Found?`（`2611.29651v1`, `2026-11-22`）：核验 `12/12` 暴露度与期望优势漏斗预测实证一致。
  - Anthropic *Active Concealment*（`2026-12-15` 官页）：核验 SVG/正文实数 `0.25% → 0.002% → <0.001%`、`94% / 97%`、Template Lens、NLAs 与 top `0.004%` 特征均准确无误。

#### Track C（`03_track_c_long_horizon_agent_visual_rl_deep_dive.md`，15 篇 Q4 + 1 篇基线共 16 篇全文 HTML 核验）
- **C1 · 步级信用分配与可信度阈值**：
  - `CA-VAL`（`2612.23691v1`, `2026-12-15`）：初审捕获 Table 3 四处数值错位（`03-P1-1`）与 Table 5 `DCSD-Gold`/`CPO` 迁移方向写反（`03-P0-1`），二审逐格复核原文 Table 3/4/5 与单信号匹配支持集口径，全部精确对齐。
  - `Fidelity-Resolution Principle`（`2612.24328v1`, `2026-12-15`）：核验 Prop. 1 理论界与结构误差翻倍临界门槛 `0.387 → 0.772` 一致。
  - `GCA`（`2610.23148v1`, `2026-10-16`）：核验 Grounding-Gap 恒等式与 $\kappa \le 10\%$ 残差一致。
  - `RA-GRPO`（`2612.00307v1`, `2026-11-30`）：核验原文公式与 `27B` 4 轮胜 16 轮省 `84.3%` token 一致。
  - `SPLICE`（`2611.34777v1`, `2026-11-25`）与 `WebCatalyst ATC`（`2611.05151v1`, `2026-11-03`）公式与消融一致。
- **C2 · 上下文压缩、树打包与隔离裁决**：
  - `CompactionRL`（`2607.05378v1`, `2026-07-06` `[基线/早于2026-10]`）、`RECAP`（`2611.31258v1`, `2026-10-19`）、`Hinge`（`2612.23859v1`, `2026-12-15`，核验 9B 64K SWE-V `52.40%` 与动作 `-30.7%~-39.1%`）、`Tree-MSA`（`2612.16864v1`, `2026-12-10`，核验 Heavy-First `31.3% → 4.3%` 与 `1.31–1.77×`）、`Nacra`（`2612.06559v1`, `2026-12-03`，核验 6 态裁决与 BSS `16.4×`）公式与主表一致。
- **C3 · 视觉代码生成、3D/CAD 与视觉 Web Agent**：
  - `CodingDINO`（`2611.40817v1`, `2026-11-30`）：初审捕获论文 Table 10 `TP/PP/CP = 4/1/4` 与开源 `base_template.json` `4/2/1` 错置（`03-P1-4`），二审已精确分列；核验 Depth 降 Betti L1 `-45.6%` 与单遍保留率 `85.4%` 一致。
  - `Pictor-27B`（`2612.02434v1`, `2026-12-01`）、`PhyCAD`（`2611.09401v1`, `2026-11-06`，核验 HBA $\lambda_L > 2\lambda_w$）、`BlenderFORGE`（`2611.10768v1`, `2026-11-07`，核验 `36:1` General-SFT 锚点 `-3.0 pp` vs `+12.0 pp`）、`MolmoWeb 2`（`2612.27067v1`, `2026-12-16`）公式与实验表一致。

#### Track D（`04_track_d_small_mid_efficiency_cot_deep_dive.md`，16 篇 Q4 + 1 篇红线共 17 篇全文 HTML 核验）
- **D1 · 紧凑多域蒸馏、结构化适应与抗遗忘**：
  - `MiniMax-M4`（`2612.11484v1`, `2026-12-07`）、`Nemotron 3.5`（`2610.38095v1`, `2026-10-28`）、`Nanbeige4.3-3B`（`2612.22025v1`, `2026-12-14`）、`Structure Over Scale`（`2611.27148v1`, `2026-11-20`）、`Grafting`（`2610.05872v1`, `2026-10-05`）、`Tune for Retention`（`2611.34579v1`, `2026-11-25`）、`Endogenous Forgetting`（`2611.35529v1`, `2026-11-26`）全部公式、超参、有效秩与留存消融与原文一致；`MiniMax-M4` 未公开总/激活参数量等均显式标 `[未公开/待核实]`。
- **D2 · 混合态调度与低显存异步训练**：
  - `QwenKeep`（`2612.22039v1`, `2026-12-14`）、`Pacemaker`（`2611.37166v1`, `2026-11-27`）、`CoRoll`（`2612.16393v1`, `2026-12-10`）公式、双预算与长尾掩盖指标与原文一致；HF 实时核验 `Qwen/Qwen4-35B-A3B` `config.json`（`qwen4_moe_text`、`30L GDN + 10L Full Attention`、`ple_layer_ids=[2]`、`ngram_vocab_size_base=10000000`、`indexer_budget=2048`、`mamba_ssm_dtype="float32"`）及 `Nanbeige4.3-3B` `config.json` 全部准确。
- **D3 · CoT 可监控红线、精准控长与潜空间循环**：
  - `CoT Length-Penalty Monitorability`（`2607.09786v4`, `2026-07-08` `[基线/早于2026-10]`）：核验 Eq. 1–3 与 Table 2（`Qwen3-14B -39%` / `Qwen3-4B -35%` 忠实度塌方、`71%→51%` / `60%→48%` 捕获率暴跌）。
  - `StratEdit`（`2612.04220v1`, `2026-12-02`）、`SkipStop`（`2612.25461v1`, `2026-12-15`）、`AES`（`2611.11901v1`, `2026-11-09`）、`FT-GRPO`（`2612.06666v1`, `2026-12-04`，核验 raw HTML 中 `95.4%` 含平局 / `34.4%` 全平局、`0.796` AUROC 与 Eq. 4–5 保序扰动）、`HDM/CDPO`（`2611.16961v1`, `2026-11-12`）、`LOrE`（`2612.13552v1`, `2026-12-08`）公式与消融全部核验通过。
  - `Inkling 2 Mini`（`thinkingmachines.ai/news/inkling-2-mini/` + HF `config.json`：`inkling2_loop_text`、6–18 层 3 遍循环、20L SWA + 4L Global、128 专家 top-8）与 `GLM-5.4`（直拉 `https://z.ai/blog/assets/glm-5.4-BMkt6-kI.js` 前端构建包确认 28 层×2 遍循环、`-10%–14%` 长度与 `200 / 70–80 tok/s`，内部 RL 超参严标 `[未公开/待核实]`）全部实证无误。

---

## 三、开源框架、论文仓库源码路径与单测不变量实测总账

### 3.1 五大开源 RL 框架精确源码路径与配置键实测（`40/40` 源码路径 HTTP 200）

| 开源框架与锁定 Tag | 核验赛道 | 实测路径数 | 核心源码符号 / 行号 / 配置键一手实测证据 | 状态 |
| :--- | :---: | :---: | :--- | :---: |
| `verl-project/verl@v0.10.0` | Track A | **19 / 19** | `score_centering.py` 实核 `_TopKLogProbsFromLogits`(L102)、`TOPK_LOG_PROB_CHUNK_SIZE=4096`、`score_centering_auto_correction`(L293)、`data_format != "thd"`(L380)、v1 trainer check(L509–511)、`sc_log_support_mass`(L513)；`qat/nvfp4.py` 实核 PTX `rcp.approx.ftz.f32`；`real_nvfp4/megatron.py`、`distillation/losses.py`(`forward_kl_topk_tail`)、`docs/low_precision/{nvfp4,mxfp4_qat,qat}.md` 与 Release PRs `#8494/#8026/#8025/#8426` 全部一致 | **PASS** |
| `THUDM/slime@v0.4.0` | Track A | **4 / 4** | `slime/utils/score_centering.py` L119 显式禁止与 `gspo` / `cispo` 组合；其余 3 路径均 HTTP 200 | **PASS** |
| `modelscope/ms-swift@v4.6.2` | Track A | **3 / 3** | `grpo_trainer.py` 实核 `0` 命中 `score_centering`，实存 `sapo` / `cispo` / `fipo` / `real` / `tau_pos` / `tau_neg` 配置键 | **PASS** |
| `skyrl-project/SkyRL@skyrl-v0.5.0` | Track D | **8 / 8** (+`opd/config.py` & PR API) | 实核 `optimizer_offload_to_disk.py`、`MegatronOptimizerOffloadToDiskConfig`、`run_megatron_optimizer_offload_to_disk.sh`、`patch_sparse_mla_nope.py`（`SparseMLA` 10 命中）、`glm5_next/dsa.py`（`SKYRL_DSA_INDEXER_TP_SHARD` 3 命中）、`mcore_ext/kda.py`（`a2a_cp_to_hp`/`a2a_hp_to_cp` 各 2 命中、`SKYRL_KDA_CP_EXCHANGE` 0 命中）、`qwen4_exp/`、`complete_export.py`、`opd/config.py`(`use_task_reward`)；GitHub API 实核 `PR #2437` 仍为 `state: open, merged: false`（推动关闭 `04-P1-1`） | **PASS** |
| `huggingface/trl@v1.20.0` | Track D | **6 / 6** | 实核 `trl/kernels/sparse_attention.py`(`sparse_attention`)、`async_grpo_trainer.py`、`vllm_client.py`、`weight_transfer.py`(`--sleep-preserve-parameter-names`)、`grpo_config.py`(`pad_to_multiple_of="auto"`)、`distillation_trainer.py` 及 Release Notes PRs `#8837/#8793/#8554/#8737/#8768/#8678/#8791/#7215/#8453/#8457` | **PASS** |

### 3.2 论文开源仓、本地脚本与可执行单测实盘验证

- **正文去重非 arXiv URL 全检（`37` 条）**：**`36 / 37` HTTP 200**，唯一 `404` 为 `https://github.com/MobiusDai/AES`（`2611.11901` 论文附链，经 `04-P1-2` 已在 L568/L693 显式标为 `2026-12-17 实测 404/尚未公开`）。
- **论文仓内部精确代码路径与行号（`14 / 14` HTTP 200，Track C）**：
  - `render-attribution/render-attribution`: `ragrpo/credit.py`
  - `eth-medical-ai-lab/recap`: `agent_system/recap_teacher.py`
  - `mendotaAI/nacra`: `nacra/core/models.py`、`nacra/policy/verdicts.py`
  - `allenai/molmoweb`: `agent/molmoweb2_vllm.py`、`agent/mcp_server.py`
  - `Skywalker-yqz/CodingDINO`: `configs/vision2code/harness_source_manifest.json`（仓库根目录）、`research/vision2code_agentic_rl/configs/{harness/vision2code_harness_v1.yaml,rewards/dino_v2_v3_depth_third.yaml,rl/qwen27b_sft_medium_dino_depth_third.yaml,rl/base_template.json}`（4 配置文件，经 `03-P1-2` 补全前缀后全部 HTTP 200）、`research/vision2code_agentic_rl/src/vision2code_agentic_rl/{harness/vision2code_harness_v1/tools.py,rewards/depth.py,rewards/dino.py}`（经 `03-P1-3` 校准行号：`tools.py` L66–72 / L87–94 [L93] / L116 & L136–137；`depth.py` L12–13 / L48–51）
  - 另确认 `PhysAGI/PhyCAD` 仓实为 README-only（与 Track C 描述一致）、`SenseTime-FVG/BlenderFORGE` HTTP 200。
- **本地实验脚本核验（Track B）**：核验 `${WORKSPACE}/AgenticRL-Guide/lab/moe_tim_and_rubric_lab.py`（公开伴生仓 [`lab/moe_tim_and_rubric_lab.py`](https://github.com/ZhuojuLi/AgenticRL-Guide/blob/main/lab/moe_tim_and_rubric_lab.py)）真实存在且 4 处引用函数名完全匹配。
- **单元测试不变量实盘执行**：
  - Track B（L543–840 零依赖 Python 3 审计原语）：直接抽出运行，**`6 / 6` 项不变量实盘通过**。
  - Track C（`test_c1_invariants` / `test_c2_invariants` / `test_c3_invariants`）：直接抽出运行 `pytest`，**`12 / 12` 项不变量实盘通过**。
  - Track A（`UT-1`–`UT-9` 9 项 CPU 不变量与伪代码）与 Track D（D1/D2/D3 共 14 项不变量与 4 段伪代码）：逐项核对数学公式、边界条件与触发断言，全部自洽可落地。

---

## 四、全量 P0 / P1 / P2 缺陷截获与闭环台账

> 全部 **`1 处 P0 + 6 处 P1`** 均已由对应作者精确修改，并经 `verifier-2` 二审对照原文 HTML / GitHub Raw 源码逐项实测关闭；`3 处轻微 P2` 归档提示但不阻断发版。

| 编号 | 级别 | 报告与作者 | 涉及行号（初稿→终稿） | 初审发现问题 | 一手原文 / 源码实测反证 | 终审复核与闭环状态 |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: |
| `03-P0-1` | **P0** | `03` (`track-c`) | L103, L105 → L99–116 | **`CA-VAL`（`2612.23691`）Table 5 跨模型迁移结论写反**：将 `DCSD-Gold` 在 `Qwen3-8B` 上 Pearson $r$ 写为“下降”、将 `CPO` 写为“下降”，且 `CPO-Traj` `+0.246` 未区分单信号匹配支持集口径 | 原文 HTML Table 5：`DCSD-Gold` $Q-V$ Pearson 从 OLMo `+.134` **显著上升至 `+.244`（`Δ=+0.110`）**（下降的是语义错步排序 `55.2%→48.8%`）；`CPO` 为 `+.038→+.038`（`Δ=+.001` 持平）；`CPO-Traj` `+0.246` 为 Tab 5 匹配支持集口径（Tab 3 公共支持集为 `+0.216`） | **已闭环关闭**（`#37→#38→#39` 全表与口径对齐） |
| `03-P1-1` | **P1** | `03` (`track-c`) | L101, L103–105 → L99–116 | **`CA-VAL` Table 3 四处成对排序/方向准度张冠李戴** | 原文 Table 3：`DCSD-Margin` Strict Pair `52.3%`（误写 `52.9%`）；`DCSD-Gold` Strict Pair `52.9%` / Cons. BA `50.0%`（误写 `51.8%`/`51.6%`）；`RLCSD` Pearson `+0.126` / Strict Pair `52.4%`（误写 `53.1%`）；`CPO` Strict Pair `52.7%`（误写 `50.2%`） | **已闭环关闭**（`#38→#39` 逐格更正并补齐 `RLCSD-K1` 行） |
| `03-P1-2` | **P1** | `03` (`track-c`) | L877, L886, L912, L1258 → L877–905, L1259 | **`CodingDINO` 4 个配置文件路径缺失前缀，直访根路径均 HTTP 404** | 实测 `Skywalker-yqz/CodingDINO@main`：仅 `configs/vision2code/harness_source_manifest.json` 在根路径（200）；其余 4 个配置文件均位于 `research/vision2code_agentic_rl/configs/...`（200），源码位于 `research/vision2code_agentic_rl/src/vision2code_agentic_rl/...` | **已闭环关闭**（`#38→#39` 补全全部真实前缀并实测 200） |
| `03-P1-3` | **P1** | `03` (`track-c`) | L884–899 → L884–905 | **`CodingDINO` `tools.py` 与 `rewards/depth.py` 源码行号错位** | 实测源码：`tools.py` `verified_current_render()` 在 **L66–72**（误 L342–348），工具剔除在 **L87–94 (L93)**（误 L365–370），`include_diff` 拦截在 **L116 & L136–137**（误 L412–413）；`depth.py` `RewardInfrastructureError` 在 **L12–13**（误 L16–17），中位数归一 4 行在 **L48–51**（误 L52–55） | **已闭环关闭**（`#38→#39` 全部校准至真实行号） |
| `03-P1-4` | **P1** | `03` (`track-c`) | L916 → L917 | **`CodingDINO` 论文 Table 10 与开源 `base_template.json` `TP/PP/CP` 配置张冠李戴** | 实测 `2611.40817` Table 10 主实验为 **`TP/PP/CP = 4/1/4`**，而开源 `base_template.json` `megatron_cfg`（L163/166/169）默认实为 **`4/2/1`**（初稿将 `4/1/4` 误填至开源列） | **已闭环关闭**（`#38→#39` 精确拆分论文列与开源列） |
| `04-P1-1` | **P1** | `04` (`track-d`) | L415, L448, L659, L699 → L414–419, L452, L663, L703 | **`SkyRL v0.5.0` `SKYRL_KDA_CP_EXCHANGE=allgather` 在发布版与 `main` 均不存在，且 `SparseMLA` 补丁路径混写** | 实测 GitHub API `skyrl-project/SkyRL/pulls/2437` 仍为 **`open` (`merged: false`)**，虽列入 Release Notes 但未合入 `skyrl-v0.5.0`/`main`；`mcore_ext/kda.py` 中 `SKYRL_KDA_CP_EXCHANGE` **0 命中**（仅含 PR `#2418` Ulysses All-to-All `a2a_cp_to_hp`/`a2a_hp_to_cp`）；TileLang `SparseMLA` 补丁实位于 `patch_sparse_mla_nope.py`（10 命中），`glm5_next/dsa.py` 实为 `SKYRL_DSA_INDEXER_TP_SHARD=1`（3 命中） | **已闭环关闭**（`#40→#41→复核 PASS` 拆分 3 条真实路径与已合入开关，全篇将 `#2437` 标为未合入） |
| `04-P1-2` | **P1** | `04` (`track-d`) | L564, L689 → L568, L693 | **`AES`（`2611.11901`）仓库链接实测 HTTP 404 未标注仓态** | `https://github.com/MobiusDai/AES` 确系论文正文所附链，但 `2026-12-17` 实测返回 **HTTP 404**（尚未公开） | **已闭环关闭**（`#40→#41→复核 PASS` 两处均显式标注 `2026-12-17 实测 404/尚未公开`） |
| `01-P2-1` | P2 | `01` (`track-a`) | L511, L513 | `SSR`（`2611.00796`）正文引用的 `Table 3.3`/`Table 3.6` 对应主表编号为 Table 2 / Table 4 | 原文 Appendix C.3 自身沿用旧编号 `Table 3.3`，数据无误，不影响阅读 | 轻微 P2 留档（无需返工） |
| `01-P2-2` | P2 | `01` (`track-a`) | L748 | `OER-Prop` 伪代码 `d5_flagged` 集合与 `ev.mech` 略作类型简写 | 伪代码逻辑与原文状态机等价，无算法误导 | 轻微 P2 留档（无需返工） |
| `02-P2-1` | P2 | `02` (`track-b`) | L543–840 | `swap_pair_logodds_cover` 在构造“精确零和 3-环”的极端浮点 `1e-16` 处存在 tie-break 敏感性 | 非零间隔环路下完全平移不变；极端精确零和情形建议实现时增加 `round(..., 12)` | 轻微 P2 留档（无需返工） |

---

## 五、六大深度核验门禁终审判定与跨报告一致性校验

### 5.1 六大必杀/必改门禁终审判定表

| 门禁项 | 等级 | 核验要求 | 四份深度报告终审表现 | 判定 |
| :--- | :---: | :--- | :--- | :---: |
| **1. arXiv 真伪与公式/结论一致** | P0 | 零编造/错配 arXiv ID、零公式符号含义篡改、零结论写反 | `75/75` 去重 arXiv 经 API 验真；`57/57`（`100%`）Q4 论文经 HTML 原文公式与主/消融表核验；`03-P0-1`（`CA-VAL` Tab 5 方向写反）已彻底闭环关闭 | **PASS** |
| **2. 时间窗口红线** | P0 | 凡首发早于 `2026-10-01` 的历史基线须显式标注 `[基线/早于2026-10]` | 全量 `18/18` 篇 `<2026-10-01` 论文在所有出现赛道均 100% 标注 `[基线/早于2026-10]`；`2611.31258`（RECAP，实发 `2026-10-19`）跨月边界准确归类 | **PASS** |
| **3. 闭源边界与推论隔离** | P0 | 禁止编造闭源未公开超参，禁止将 `[工程推论]` 伪装成论文实证 | 全文共标注 **`59` 处 `[工程推论]`**（`01`:6 / `02`:18 / `03`:15 / `04`:20）与 **`11` 处 `[闭源未公开]`/`[未公开/待核实]`**（`02`:6 / `04`:5），对 `Gemini Decision 2`、`MiniMax-M4`、`GLM-5.4` 等未公开项严格留白 | **PASS** |
| **4. 实验数字与基座/分母对齐** | P1 | 关键收益数值须附基座模型/评测集分母且不张冠李戴 | 初审捕获的 `03-P1-1`（`CA-VAL` Tab 3）与 `03-P1-4`（`CodingDINO` Tab 10 vs 开源配置）均已闭环修复；全篇关键实验表均具精确基座、分母与口径说明 | **PASS** |
| **5. 开源代码路径、行号与配置键实测** | P1 | 引用的仓库路径、行号、配置键与 PR 状态须在对应版本真实存在 | `54/54` 源码/配置路径（5 框架 `40` 条 + Track C 论文仓 `14` 条）直拉 HTTP 200；捕获并关闭 `03-P1-2`/`03-P1-3`（`CodingDINO` 路径与行号）、`04-P1-1`（`SkyRL PR #2437` 虽在 Release Notes 但未合入）、`04-P1-2`（`MobiusDai/AES` 404 标注） | **PASS** |
| **6. 可落地伪代码与最小单测不变量** | P1 | 必须提供可直接指导落地的核心伪代码与可验证最小单测不变量 | 4 份报告均提供完整核心算法伪代码与单测不变量；其中 Track B（`6/6`）与 Track C（`12/12`）共计 **`18/18`** 项 Python/pytest 单元测试已实盘运行全通过 | **PASS** |

### 5.2 跨报告共享锚点一致性校验（Cross-Report Consistency）

核验员对 4 份深度报告共享引用的 **`5` 篇交叉 arXiv 论文**及共享开源框架/模型做了跨文件逐行对账：
1. **`2503.14476`（DAPO）**：出现于 Track A / C / D，均正确标注 `[基线/早于2026-10]`，静态裁剪与优势归一化口径一致。
2. **`2503.20783`（Dr. GRPO）**：出现于 Track A / D，均正确标注 `[基线/早于2026-10]`，去标准差优势口径一致。
3. **`2507.18071`（GSPO）**：出现于 Track A / C，均正确标注 `[基线/早于2026-10]`，序列级权重与 `slime` Score Centering 兼容性口径一致。
4. **`2609.20807`（Score Centering）**：出现于 Track A / D，均正确标注 `[基线/早于2026-10]`，支撑集重放与 W4A4/FP8 失配修复机制完全一致。
5. **`2612.10167`（Persistent Susceptibility）**：出现于 Track A / B，日期（`2026-12-07`）与核心结论（洁净 SFT 仅掩盖表层作弊而权重保留持久易感性，需回滚或做前 10 步动态探针）完全一致。
6. **跨赛道框架与模型锚点**：`verl v0.10.0`（`2026-12-03`）、`slime v0.4.0`（`2026-10-09`）、`ms-swift v4.6.2`（`2026-12-07`）、`SkyRL skyrl-v0.5.0`（`2026-11-17`）、`TRL v1.20.0`（`2026-12-09`）及 `Qwen4-35B-A3B` 混合架构参数在四份报告间 **100% 一致，零矛盾**。

---

## 六、事实边界与未核验尾部声明（Transparency & Scope Disclosure）

遵循 `Facts ≠ Hypotheses` 证据纪律，明确披露本次核验的边界与残余局限：

1. **已验证事实 vs 工程推论 / 闭源留白**：
   - 全部 `75` 篇 arXiv 元信息、`59` 篇全文 HTML 公式与主/消融表、`37` 条正文非 arXiv URL、`54` 条开源仓库精确文件/配置键、`3` 份 HF `config.json` 及 `18` 项实盘执行的 Python/pytest 单元测试均属**已验证一手事实**（冻结快照日期 `2026-12-17`）。
   - 四份报告中的集群硬件选型矩阵、算力与显存预算估算、跨方案接线组合及尚未独立跑通 GPU 端到端训练的单元测试规格，均已显式标注 **`[工程推论]`**，上线放量前须按工程规范先执行 30–60 题闭卷 Pilot 实测标定。
   - `Google Gemini Decision 2`、`MiniMax-M4`、`GLM-5.4`、Anthropic 内部训练管线等未公开架构细节与 RL 超参均已显式标注 **`[闭源未公开]` / `[未公开/待核实]`**，未做猜测填充。
2. **全检 vs 抽检覆盖边界**：
   - **`100%` 全检项**：全部 `75` 篇去重 arXiv ID 的存在性/日期/标题与时间红线标注；全部 `57/57` 篇 `>=2026-10-01` 论文的原文 HTML 下载与核心公式/表格精核；全部 `37` 条正文非 arXiv 外链与 `54` 条显式源码/配置文件路径可达性检查。
   - **未全文展开的 `<2026-10` 历史基线**：`18` 篇 `<2026-10-01` 基线中，深度核验了 `2` 篇直接构成核心机制或红线依据的全文 HTML（`2607.05378` CompactionRL、`2607.09786` CoT Monitorability），其余 `16` 篇经典基线（如 PPO `1707.06347`、GRPO `2402.03300`、DAPO `2503.14476` 等）经 arXiv API 核验元信息与时间标注，未逐篇重读全文附录。
   - **未包含真实 GPU 集群复现**：本次核验涵盖 CPU 级零依赖逻辑单测与源码/配置键静态校验，未在 H100/H200/B200 集群上实跑 35B–124B 模型训练或 Triton/TileLang 内核压测；此外 `SkyRL` `PR #2437`（`open`）与 `MobiusDai/AES`（`404`）状态均冻结于 `2026-12-17`，后续上游合并或开源后可按需刷新。
