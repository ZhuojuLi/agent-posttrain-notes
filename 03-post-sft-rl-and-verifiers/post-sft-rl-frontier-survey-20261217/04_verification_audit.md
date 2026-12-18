# 04 · 独立事实核查与质量门禁终审报告（Verification Audit Ledger）

- **核验日期**：`2026-12-17`
- **核验角色**：`verifier`（独立事实核查与质量门禁验证员，全程只读核验 `01_*` / `02_*` / `03_*`，仅退回作者修改、零越权编辑）
- **核验对象**：
  1. [01_cn_labs_post_sft_rl.md](01_cn_labs_post_sft_rl.md)（`cn-labs`，265 行）
  2. [02_us_labs_post_sft_rl.md](02_us_labs_post_sft_rl.md)（`us-labs`，333 行）
  3. [03_algos_credit_and_rl_systems.md](03_algos_credit_and_rl_systems.md)（`algos-systems`，478 行）
- **终审结论**：**全部 3 份报告均已通过 2 轮独立硬核验并达成 `P0 = 0, P1 = 0`（PASS）**。两轮审查共截获并推动闭环修正 **`2 处 P0 + 6 处 P1 + 10 处 P2`（合计 18 项问题，100% 实盘复核关闭）**。

---

## 一、终审汇总看板（Executive Verification Scorecard）

| 报告文件 | 负责调研员 | 核验轮次 | 唯一 arXiv 全检数<br>(`>=2026-10` / `<2026-10` / 失实) | 非 arXiv URL / 仓库实测数 | 深度原文/HTML/PDF/模型卡抽检 | 初审问题<br>(`P0 / P1 / P2`) | 终审状态<br>(`P0 / P1`) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| [01_cn_labs_post_sft_rl.md](01_cn_labs_post_sft_rl.md) | `cn-labs` | 2 | **39** (`23` / `16` / `0`) | **27**（含 10 GitHub、11 HF 模型卡、6 官博） | 23 篇全量摘要 + 18 篇 HTML/PDF 首页机构核验 + 11 份 HF README/原文数据精核 | `2 / 1 / 3` | **PASS (`0 / 0`)** |
| [02_us_labs_post_sft_rl.md](02_us_labs_post_sft_rl.md) | `us-labs` | 2 | **18** (`10` / `8` / `0`) | **54**（OpenAI/Anthropic/Google/NVIDIA/TML/Meta/Ai2/Cognition/Cursor 实页） | 18 篇全量摘要 + 18 篇官博/系统卡/HTML 正文关键数字与日期精核 | `0 / 3 / 3` | **PASS (`0 / 0`)** |
| [03_algos_credit_and_rl_systems.md](03_algos_credit_and_rl_systems.md) | `algos-systems` | 2 | **145** (`104` / `41` / `0`) | **11**（11 个开源 RL 框架 GitHub Release/Atom/Tag 实测） | 104 篇标题摘要对照 + 39 篇高密完整摘要/HTML 精核 + 9 组核心公式验算 + 7 份 Release Notes 指标精核 | `0 / 2 / 4` | **PASS (`0 / 0`)** |
| **跨报告去重总计** | **3 位调研员** | **2 轮/篇** | **193 篇去重全检**<br>（`134` 篇 `>=2026-10` + `59` 篇 `<2026-10`，**`0` 篇编造/失实**） | **92 条去重一手 URL**<br>（GitHub/HF/官博/系统卡） | 涵盖全部五大必杀门禁（真伪/日期/闭源边界/大厂覆盖/公式分母） | **`2 P0 + 6 P1 + 10 P2`** | **ALL PASS (`P0=0, P1=0`)** |

> **核验工具链**：所有外网校验均通过 `${WORKSPACE}` 标准化外网核验脚本直接调用 `https://export.arxiv.org/api/query`、`https://arxiv.org/html/...`、`https://arxiv.org/pdf/...`（`pdftotext`）、GitHub `releases.atom` / `tags.atom` / `commits/main.atom`、Hugging Face `raw/main/README.md` 及各大厂官方博客/System Card 实页，并同步交叉验证国内站点直连可达性。

---

## 二、Phase 1 既有研究归档基线与已知陷阱锚点表

在三位调研员交稿前，核验员先清点了 `${WORKSPACE}/research/` 下 10 份 2026.11–12 既有 RL 调研归档（含 `3d-agent-post-sft-rl-survey-20261127/`、`frontier-labs-agentic-rl-blogs-2026h2/`、`long-horizon-agent-trajectory-curation-20261215/`、`post-sft-rl-h2-2026-20261205/`、`rsigym-and-post-sft-cot-length-control-20261203/`、`rl-compressed-telegraphic-cot-distillation-20261215/` 等），建立前置精确锚点与防继承排雷表：

1. **既有研究归档 arXiv 批量体检**：从 10 个既有目录共抽出 `398` 个唯一 arXiv ID，对全部 `113` 个 `>=2610.*` ID 实测 `export.arxiv.org/api/query`，**113/113 均真实存在**，同时提前排雷两处编号前缀与 `<published>` 真实提交日错位案例：
   - **`2612.08011`（*TraceGate*）**：编号前缀为 `2612.*`，但 arXiv 官方 `<published>` 及 HTML `[Submitted on 14 Sep 2026]` 实为 **`2026-09-14`**（早于 `2026-10-01`，须标 `[基线/早于2026-10]`）；`03` 报告准确识别并严守该口径。
   - **`2611.31258`（*RECAP*）**：编号前缀为 `2611.*`，实际首交日为 **`2026-10-19`**（属 `2026-10` 窗口内）；`03` 报告按实际首交日准确归类。
2. **既有旧档常见误差排雷（已成功阻止在本次三份报告中沿袭）**：
   - **开源版本错位**：旧档 `frontier-labs-agentic-rl-blogs-2026h2/README.md` 曾将 `THUDM/slime` 10 月版本误记为 `v0.3.0 (2026-10-08)`；实时核验 GitHub `releases.atom` 确认 **`v0.4.0` 发布于 `2026-10-09`**（`v0.3.0` 实为 `2026-05-31`）。本次 `01` 与 `03` 全部精确写为 `v0.4.0 (2026-10-09)`。
   - **旧档二手数字误差**：旧档 `3d-agent-post-sft-rl-survey-20261127/README.md` L21 将 `3DCodeEdit`（`2610.38231`）中闭源前沿模型的自审轮数 `<0.6 轮` 误归到 `Qwen3.8-27B`（实为 `1.6 轮`）；本次 `03` 初稿继承了该误差，已在终审中被核验员捕获并彻底修正（见 §三 `03-P1-1`）。
   - **既有事实核查红线复用**：延用 [00_baseline_factcheck.md](../post-sft-rl-h2-2026-20261205/00_baseline_factcheck.md) 锚点——`LoRA Without Regret`（`2025-09-29`）、`On-Policy Distillation`（`2025-10-27`）、`ART·E`（`2025-04-29`）、`RULER`（`2025-07-11`）均严守 `[基线/早于2026-10]`；未出现不存在的“2026-06 HF Rubric-RL post-mortem”。
3. **2026-12-17 开源 RL 框架实时版本基线（GitHub `releases.atom` / `tags.atom` / `commits/main.atom` 实测）**：

| 开源框架仓库 | 2026-12-17 实测最新版本与发布日 | 核验渠道 | 跨报告一致性 |
| :--- | :--- | :--- | :---: |
| `verl-project/verl` | **`v0.10.0`** (`2026-12-03`)；前序 `v0.9.1` (`2026-09-20`) | GitHub Release 页面 & API | `01` / `03` 完全一致 |
| `THUDM/slime` | **`v0.4.0`** (`2026-10-09`)；`v0.3.2` (`08-28`)；`v0.3.0` (`05-31`) | GitHub Release 页面 & API | `01` / `03` 完全一致 |
| `radixark/miles` | **`v0.2.0`** (`2026-11-12`)；`v0.1.3` (`10-23`)；`v0.1.2` (`10-09`) | GitHub Release 页面 & API | `03` 完全一致 |
| `areal-project/AReaL` | **`v2.1.2`** (`2026-12-05`)；`v2.1.1` (`11-04`) | GitHub Release 页面 & API | `01` / `03` 完全一致 |
| `NVIDIA-NeMo/RL` | **`v0.8.0`** (`2026-11-06`)；`v0.7.0` (`07-29`) | GitHub Release 页面 & API | `02` / `03` 完全一致 |
| `skyrl-project/SkyRL` | **`skyrl-v0.5.0`** (`2026-11-17`)；`skyrl-v0.4.0` (`10-01`) | GitHub Release 页面 & API | `03` 完全一致 |
| `OpenRLHF/OpenRLHF` | **`v0.12.0`** (`2026-11-27`)；`v0.11.2` (`09-14`) | GitHub Release 页面 & API | `03` 完全一致 |
| `modelscope/ms-swift` | **`v4.6.2`** (`2026-12-07`)；`v5.0.0-dev1` (`12-12`)；`v4.6.1` (`11-13`) | GitHub `tags.atom` & Release | `01` / `03` 完全一致 |
| `alibaba/ROLL` | 无 GitHub Release/Tag；主干最新提交至 `2026-12-09`，版本提交 `(feat): publish v0.4.0.` 为 `2026-09-29` | GitHub `commits/main.atom` & `tags.atom` | `01` / `03` 完全一致 |
| `huggingface/trl` | **`v1.20.0`** (`2026-12-09`)；`v1.19.0` (`11-25`) | GitHub Release 页面 & API | `03` 完全一致 |
| `PrimeIntellect-ai/prime-rl` & `verifiers` | `prime-rl` **`v0.12.1`** (`2026-12-09`) / `prl-router-v0.1.3` (`12-17`)；`verifiers` **`v0.5.1`** (`12-10`) / `v0.5.0` (`12-05`) | GitHub `releases.atom` & `tags.atom` | `03` 完全一致 |
| `Tencent-Hunyuan/UniRL` | **`v0.2.0`** (`2026-10-19`)；`v0.1.0` (`2026-10-07`) | GitHub `releases.atom` & Release | `01` 完全一致 |
| `Tencent-Hunyuan/Hy-Memory` | `hy-memory-v2.0.5` (`2026-10-22`) → **`MemHub v1.0.8`** (`2026-11-21`) | GitHub `releases.atom` | `01` 完全一致 |
| `TencentCloudADP/youtu-agent` | `v0.1.4` (`11-06`) / `v0.1.5` (`11-09`) / **`v0.1.6`** (`12-09`) | GitHub `releases.atom` | `01` 完全一致 |

---

## 三、全量 P0 / P1 / P2 缺陷截获与修正闭环台账

### 3.1 `01_cn_labs_post_sft_rl.md`（国内大厂专项 · `cn-labs`）

- **核验范围**：全部 `39` 篇 arXiv ID（`23` 篇 `>=2026-10-01` + `16` 篇 `<2026-10-01` 均标 `[基线/早于2026-10]`）、`27` 条非 arXiv 链接、`18` 篇关键论文 HTML/PDF 第一页作者机构归属（确认 ByteDance Seed、Tencent Hunyuan/Hy Frontier/WeChat Vision/Hyra、Xiaohongshu、Meituan LongCat、StepFun、Alibaba Qwen、Huawei、MiniMax 归属实情）、`11` 份 HF 原始 `README.md` 与论文 HTML 高密数字（`Hy4`、`Hy4-flash`、`DeepSeek-V4.1-Flash-1214`、`Kimi-K3.1-Pro`、`LongCat-2.5`、`MiniMax-M4` Eq. 26 与 Table 2、`RednoteMT`、`WeMM-Ecom`、`VGR-Searcher`、`Terminal-RSI`、`Online Environment Repair`）。
- **初审截获与闭环记录（`#15` 打回 → `#16` 修正 → 实盘复核 PASS）**：

| 编号 | 级别 | 位置 | 初稿问题 | 一手核验反证 | 终稿复核状态 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `01-P0-1` | **P0** | L41, L147, L254 | **`AlgeScope`（`2612.11363`）核心结论写反**：称“结构化 SFT 可破局 / 可有效修复协调模式、重新释放 RL 增益” | `arXiv:2612.11363` Abstract 原文：`"improving pre-RL OOD performance and reducing structural errors. Nevertheless, these improvements do not translate into substantial subsequent RL gains... coordination-related RL learnability may be difficult to improve through post-training alone."` | **已闭环关闭**（L41/L147/L254 三处均已按原文负面警示同步修正） |
| `01-P0-2` | **P0** | L165 | **`RednoteMT`（`2612.06874`）合作机构错配**：写为 `Xiaohongshu Inc. + 北航/北邮/南大` | `arXiv:2612.06874v1` HTML 全部 16 位作者机构及高校作者邮箱（均为 `@zju.edu.cn` 域名）确认仅属 **`Xiaohongshu Inc. + Zhejiang University（浙江大学）`**，无北航/北邮/南大 | **已闭环关闭**（L165 已修正为 `Xiaohongshu Inc. + 浙江大学`） |
| `01-P1-1` | **P1** | L222 | **`Kimi K3.1 Pro` 指标出处张冠李戴**：将 `Terminal-Bench 4.1 = 68.2` 归入 `moonshotai/Kimi-K3.1-Pro` HF 官方模型卡 | 实测 `moonshotai/Kimi-K3.1-Pro` README 与官博均只有 `TB 4.0 = 65.7`；`TB 4.1 = 68.2` 实出自 `DeepSeek-V4.1-Flash-1214` 模型卡及 `MiniMax-M4` Table 2（而 Cognition `11-24` 口径为 `59.7`） | **已闭环关闭**（L222 已严格拆开官方卡与第三方横评口径并附两方差异） |
| `01-P2-1` | P2 | L148 | `PEvolve`（`2611.38135`）归类表述偏紧：直接挂作腾讯混元 `UniRL train_pe` 组路线 | 原文署名 `PEvolve Team`（导师 Tianyu Pang 现属腾讯混元），与 `UniRL` README 未互引 | **已优化**（改作“与 `UniRL train_pe` 形成免参数更新对照路线”） |
| `01-P2-2` | P2 | L145 | `https://hy.tencent.ai/research/hyra2` 经多出口探测（HTTP 567 / 拒绝连接）均不可达 | `arXiv:2611.11997` 原文提供可达开源仓 `Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyinv`（HTTP 200） | **已优化**（主链接改锚可达 GitHub 仓，仅旁注原主页） |
| `01-P2-3` | P2 | L107 | `Hy4` 的 `WorkIndex = 51.4` 实际公布在 `tencent/Hy4-flash` 模型卡对比段，而非 `tencent/Hy4` 模型卡 | 实测 `tencent/Hy4` README 无 `51.4`，`tencent/Hy4-flash` README 明确列出 `51.4 for Hy4` | **已优化**（L107 已补注出处） |

---

### 3.2 `02_us_labs_post_sft_rl.md`（海外大厂专项 · `us-labs`）

- **核验范围**：全部 `18` 篇 arXiv ID（终版含补入的 `2612.27067`：`10` 篇 `>=2026-10-01` + `8` 篇 `<2026-10-01`，全部透明标注预印本早于 2026-10 与官博/修订日期）、`54` 条非 arXiv 官方链接（OpenAI Deployment Safety Hub / Safety & Alignment、Anthropic Alignment / Institute / News / Research、Google DeepMind Blog、NVIDIA Developer / NeMo-RL、Thinking Machines Lab Blog / News / Tinker Changelog、Meta Research、Ai2 Blog / Paper PDF、Cognition Blog、Cursor Blog 全部实测可达）、18 篇高密度官博/论文正文指标精核（含 `Update-Aware 500K/40/0.008%`、`GPT-6.3 Chrome 60%→90%`、`Active Concealment 0.25%→0.002%→<0.001%`、`Scaling Agents 43K/5.3K/70%/41%`、`Gemini Decision 2 $0.10/120–170ms/79/1,000问`、`Nemotron 3.5 Super 2.83T/65.4B/step-120/2,847/25,600`、`DR Tulu 2 150步/44.6/57.8/39.0`、`MolmoWeb 2 10.3→37.9→45.1 vs 41.4`、`SWE-2 Flash/2.1` 与 `FrontierCode 2.0` 全表、`KL0` 覆盖模型列表、`xAI Grok 4.8 C/C++` 重写披露）。
- **初审截获与闭环记录（`#11` 打回 → `#13` 修正 → `#14` 复核 PASS）**：

| 编号 | 级别 | 位置 | 初稿问题 | 一手核验反证 | 终稿复核状态 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `02-P1-1` | **P1** | L32 | **对比对象缺省致歧义**：Ai2 总表将 `MolmoWeb 2` 简写为“2B 本地离线反超 27B” | `allenai.org/blog/molmoweb2` 原文：`MolmoWeb 2 2B`（`45.1%`）反超的是未做 MolmoWeb 2 RL 的 **`Qwen3.5-27B` 基座（`41.4%`）**，而非同族 `MolmoWeb 2 27B`（`75.3%`） | **已闭环关闭**（L32 已更正为“反超 `Qwen3.5-27B` 基座”） |
| `02-P1-2` | **P1** | L17 | **对比基线模糊**：执行总览写“在开源基座 Kimi K3 上用纯 RL 使 `Terminal-Bench 4.1` 翻倍至 `50.0%`” | `cognition.com/blog/swe-2-1`：`24.2% → 50.0%` 翻倍基线为前代 **`SWE-2`**（博文中未公布原始 `Kimi K3` 的 TB 4.1 分数） | **已闭环关闭**（L17 已明确写出“相对前代 `SWE-2`（`24.2%`）翻倍至 `50.0%`”） |
| `02-P1-3` | **P1** | L185 | **原文配比改写偏差**：将 `Nemotron 3.5 Super` Reasoning Teacher 描述为“每 256-prompt 批次含 `90%` 高难推理” | `arXiv:2610.38095` §3.3.2 原文：`"each 256-prompt batch containing 90% science, 5% mathematics, and 5% competitive-coding problems"`，总批大小 `256×16=4,096`、`max_trajectory_age=2` | **已闭环关闭**（L185 已按原文配比与批大小/陈旧度精确修正） |
| `02-P2-1` | P2 | L32, L231, L331 | L231 存在 `` `**2026-12-16**` `` 反引号排版误植且未挂 `MolmoWeb 2` 正式 arXiv 号 | 经 arXiv API 核实 `MolmoWeb 2` 正式编号为 `arXiv:2612.27067`（`2026-12-16`） | **已优化**（修复排版并同步补入 `arXiv:2612.27067` 与 03 互锚） |
| `02-P2-2` | P2 | L28, L121–129 | `Dream-RSI v2` 与 3 篇 Anthropic 预印本（`2608.25460` / `2609.19587` / `2610.00583`）时间标注格式不完全统一 | 四者均属早于 `2026-10-01` 首交但在 `10–11` 月发布官博/v2 | **已优化**（统一为 `[v1早于2026-10]` 与 `[预印本早于2026-10 / 官博2026-10/11]`） |
| `02-P2-3` | P2 | L153 | DeepMind 领导层四大 RL 支柱汇总未标明访谈公开渠道名 | 公开访谈来源含 CODE Summit 2026 / *Latent Space* / *Lenny's Newsletter* | **已优化**（L153 已补齐公开渠道溯源） |

---

### 3.3 `03_algos_credit_and_rl_systems.md`（算法、信用分配与系统专项 · `algos-systems`）

- **核验范围**：全部 `145` 篇 arXiv ID（`104` 篇 `>=2026-10-01` + `41` 篇 `<2026-10-01` 均标 `[基线/早于2026-10]`，**0 失实、0 日期错位**）、`11` 个开源 RL 框架最新 Release 页面与 Atom 源全检、`39` 篇高密核心论文完整摘要/HTML 指标核验（含 `GRACE`、`SeqSC`、`RSC`、`Detent`、`Gumbel Substitution`、`Certunda`、`DSD`、`SCOUT-OPD`、`DIGE`、`MinCPSD`、`APEX`、`FORK`、`MetaRubric`、`Swap-Pair`、`Rubric-as-a-Variable`、`Multi-Head ProbeRM`、`Which Loopholes Get Found?`、`CA-VAL`、`Fidelity-Resolution Principle`、`RA-GRPO`、`Hinge`、`SPLICE`、`MORL`、`Nacra`、`CodingDINO`、`Pictor-27B`、`Video-Coder`、`MolmoWeb2`、`SkipStop`、`FT-GRPO`、`HDM/CDPO`、`Pacemaker`、`CoRoll`、`QwenKeep`、`Unison` 等）、以及 `9` 组核心数学公式（`RLOO`、`CISPO`、`GSPO`、`SAPO` 含 $\mathrm{sech}^2$ 导数恒等式、`Score Centering` 尾缩放精确梯度恒等式、`GRACE` 三项偏差分解、`SeqSC`、`SDPO`、`RECAP` 行为失真与双梯度分裂）逐项验算。
- **初审截获与闭环记录（`#7` 打回 → `#8` 修正 → `#9` 复核 PASS）**：

| 编号 | 级别 | 位置 | 初稿问题 | 一手核验反证 | 终稿复核状态 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `03-P1-1` | **P1** | L268 | **`3DCodeEdit`（`2610.38231`）数值与对象张冠李戴**：写“揭示 27B 自我宽容偏置（自审平均 `<0.6` 轮仅 `33.0%`）” | 经核 `2610.38231` Table 5（及专题精读 [arxiv-2610.38231/README.md](../../archive/papers/arxiv-2610.38231/README.md) L92–96），`Qwen3.8-27B` 看渲染图自审为 **`1.6` 轮（`33.0%`）**；`<0.6` 轮（`0.3/0.5/0.6` 轮）对应闭源前沿 `GPT-6.1-sol`/`Opus 5.5`/`Sonnet 5.5`；`26.0%→50.3%` 与 `Kimi K3 46.8%` 分母为 `312` 题分析子集 | **已闭环关闭**（L268 已精确更正 27B 为 `1.6` 轮、前沿模型为 `0.3–0.6` 轮并补齐 `312` 题分母） |
| `03-P1-2` | **P1** | L314 | **`SkyRL v0.5.0` 硬件规模分母错误**：写“`8×B200` 训 501B MoE 主机内存 `13.5 TB → ≤3.2 TB`” | `SkyRL skyrl-v0.5.0` Release Notes 原文：`"Training Beam on 8 B200 nodes, host RAM usage drops from ~13.5 TB to <= 3.2 TB"`，实为 **`8 节点 B200`**（非单机 8 卡） | **已闭环关闭**（L314 已修正为 **`8 节点 B200`**） |
| `03-P2-1` | P2 | L265 | `CodingDINO` 单遍保留率 `85.4%` 与单项 `0.866` 混写在同一括号易误解分母 | `85.4%` 为 6 榜均值保留率，`0.866` 为 `3DHarnessBench` SigLIP2 单项（`0.866/0.887`） | **已优化**（L265 已清晰区分两项分母） |
| `03-P2-2` | P2 | L311 | `Miles` 的 `28→2 GiB`、`99.5s→3.9s` 未注引入小版本 | 实测出自 `Miles v0.1.3`（`2026-10-23`，仍在 10–12 月窗口内） | **已优化**（L311 已注明 `v0.1.3+`） |
| `03-P2-3` | P2 | L319 | `prime-rl` 配套 `verifiers` 仅写 `v0.5.0 (12-05)` | GitHub `releases.atom` 实测 `v0.5.1` 已于 `2026-12-10` 发布 | **已优化**（L319 已更新为 `v0.5.0/v0.5.1`） |
| `03-P2-4` | P2 | L321 | `alibaba/ROLL` 称“最新标签提交为 `2026-09-29` 的 `v0.4.0`” | 实测 `alibaba/ROLL/tags.atom` 为空，`v0.4.0` 为 `main` 分支 `09-29` commit `(feat): publish v0.4.0.` 而非 Git Tag | **已优化**（L321 已更正为“最新主干版本提交”） |

---

## 四、五大必杀质量门禁终审判定表

| 门禁项 | 等级 | 核验要求 | 三份报告终审表现 | 判定 |
| :--- | :---: | :--- | :--- | :---: |
| **1. 文献真伪与归属** | P0 | 零编造/错配 arXiv ID、标题、作者、结论或实验室归属 | `193/193` 去重 arXiv 经实时 API 验真；`92/92` 去重非 arXiv 链接核验；`01` 初审发现的 `AlgeScope` 结论反转与 `RednoteMT` 高校归属错配已全部闭环修复 | **PASS** |
| **2. 时间窗口纪律** | P0 | 严禁把 `<2026-10-01` 方案伪装成 Q4 新品，历史基线须显式标 `[基线/早于2026-10]` | `59/59` 篇 `<2026-10-01` 基线（含 `2612.08011` `09-14`、`2610.00583` `09-30` 等 ID/提交日跨月边界案例）均显式标注早于 2026-10 或注明预印本首交日与官博发布日 | **PASS** |
| **3. 闭源与推论边界** | P0 | 禁止对 OpenAI/Anthropic/字节/腾讯/小红书等闭源内部做法编造未公开超参或混淆事实与推论 | 三份报告均设置显式 `[闭源未公开]` / `[未公开/待核实]` 留白，且将公开一手指标与工程迁移推论分章隔离 | **PASS** |
| **4. 核心大厂覆盖度** | P1 | 必须实质覆盖字节、腾讯、小红书、OpenAI、Anthropic 及主要对照大厂（含无公开新文如实披露） | 国内覆盖字节/腾讯（含优图 Q4 公开边界披露）/小红书（含 `dots3`/`Relax` 时间切割）+ MiniMax/DeepSeek/Kimi/Qwen/智谱/美团/阶跃/蚂蚁/百度/华为；海外覆盖 OpenAI/Anthropic/DeepMind/NVIDIA/Thinking Machines/Meta/Ai2/Cognition + Cursor（如实披露 Q4 无公开新 RL 文）/xAI（如实披露仅公开 `Grok 4.8` C/C++ 重写与进入 RL） | **PASS** |
| **5. 公式、数值与分母** | P1 | 公式推导无误、收益数值与硬件/数据集分母一一对齐、出处不张冠李戴 | 9 组核心公式验算无误；初审捕获的 6 处 P1（`3DCodeEdit` 自审轮数、`SkyRL` 8 节点 B200、`MolmoWeb 2` 基座对比、`SWE-2.1` 基线对比、`Nemotron 3.5` 批次配比、`Kimi K3.1` TB 4.1 出处）已 100% 修正并复核 | **PASS** |

### 跨报告交叉锚点一致性校验（Cross-Report Consistency）

核验员对三份报告共享引用的 `9` 篇交叉 arXiv 论文（`2507.18071`、`2511.20347`、`2602.15763`、`2606.19348`、`2607.24653`、`2612.22039`、`2511.18397`、`2610.17062`、`2612.27067`）及 `5` 个共有开源框架（`veRL v0.10.0`、`slime v0.4.0`、`AReaL v2.1.2`、`NeMo RL v0.8.0`、`ms-swift v4.6.2`）做了跨文件对账：
- **日期、版本号、核心结论与指标口径 100% 一致，无跨文件自相矛盾**；
- `Kimi K3.1 Pro` 在 `Terminal-Bench 4.1` 上的不同评测脚手架口径（DeepSeek-1214/MiniMax-M4 表的 `68.2` vs Cognition 表的 `59.7`）已在 `01` L222 与 `02` 引用上下文中各自注明评测方与口径，无隐性冲突。

---

## 五、事实边界与未核验尾部声明（Transparency & Scope Disclosure）

遵循 `Facts ≠ Hypotheses` 证据纪律，明确披露本次核验的真实边界与残余局限：

1. **闭源大厂不可验证区（不可推断填补）**：OpenAI（`GPT-6.2/6.3 Astra`、`GPT-6 Cyber`）、Anthropic（`Claude Fable/Mythos 5.2`、`Haiku 5.5`、`Model 7`）、Google DeepMind（`Gemini 4 Carbon/Hydrogen/Neon/Titanium`）、Meta（`Muse Wonder / Spark Open`）、Cognition（`SWE-2 Flash/2.1`）、xAI（`Grok 4.8`）、字节（`Seed 2.2 Turbo` / `Seedream 5.5` / `Seed3D 3.0`）、腾讯旗舰（`Hy4`）、阿里（`Qwen4-Max/35B-A3B`）、DeepSeek（`V4.1-Flash-1017/1214` 增量配方）、Kimi（`K3.1 Pro`）、智谱（`GLM-5.4`）、阶跃（`Step 5`）与百度（`ERNIE 5.5`）的**内部 RL 策略目标函数、学习率/KL 调度、奖励权重与多域混合采样配比均未公开**；所有报告均已显式标灰留白，严禁将第三方推测视为实证。
2. **全检 vs 抽检覆盖说明**：
   - **100% 全检项**：全部 `193` 篇去重 arXiv ID 的存在性、精确 `<published>`/`<updated>` 日期、正式标题与 2026-10 时间界线标注；全部 `14` 个开源 RL 仓库的最新 Release/Tag/Commit 状态；`01`/`02` 全部 `81` 条非 arXiv URL 的可达性。
   - **高密精核抽检项**：对 `01`（23/23 篇摘要 + 18 篇机构 + 11 份模型卡/HTML）、`02`（18/18 篇摘要 + 18 份官博/系统卡/HTML）、`03`（39 篇高密核心论文完整摘要/HTML + 9 组核心公式 + 7 份 Release Notes）执行了原文级逐数字核验；对于 `03` 其余 `65` 篇已验证存在性、标题、日期与摘要主题一致的 post-Oct 论文，未逐一展开全文附录表格复算（且 Table 7.2 中 `2610.05070`、`2610.19834`、`2611.13306` 3 篇仅作索引收录而未在正文展开，其标题/日期/核心一句话摘要已核对无误）。
3. **第三方评测与时效性边界**：模型基准分数（如 `Terminal-Bench 4.0/4.1`、`FrontierCode 2.0`、`SWE-bench Pro`、`OSWorld V2.1`）高度依赖具体 Agent 脚手架、超时上限、reasoning effort 档位与裁判版本；本文档所有核验快照均冻结至 **`2026-12-17`**。
