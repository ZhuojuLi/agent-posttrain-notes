# Nex-N3 (`352K` / `23.6K` Multi-Turn) & Post-Oct 2026 Open-Source Agent SFT Datasets & Executable Environments Panorama

- **Snapshot Date**: `2026-12-17`
- **Track**: [Track 02 · Verifiable Sandbox Data Factories & Zero-Variance Recovery](../README.md)
- **Machine-Readable Companion**: [`catalog.json`](catalog.json)
- **Related Cross-Track References**:
  - [Track 01 · Long-Horizon Agent Trajectory Curation (`2026-12-15`)](../../01-trajectory-refinery-and-nll/long-horizon-agent-trajectory-curation-20261215/README.md)
  - [Track 01 · Seven-Stage SFT Refinery & NLL Block Weighting (`2026-12-17`)](../../01-trajectory-refinery-and-nll/agent-sft-refinery-and-nll-block-weighting-20261217/README.md)
  - [Track 02 · 2026-H2 Agent Benchmarks, Multi-Turn Synthesis & 4D RSI (`2026-12-12`)](../agent-posttrain-data-and-eval-2026h2-20261212/README.md)
  - [Track 03 · SII / GAIR-NLP `801-30B` RSI Deep Read (`2026-12`)](../../03-post-sft-rl-and-verifiers/sii-801-30b-rsi-2026/README.md)

> **Admission Status & Evidence Boundary / 准入状态与事实边界**：本报告基于 `2026-12-17` 对 Hugging Face Hub 元数据、原始 Dataset Card、GitHub 仓库与 arXiv 论文的一手核验，服务于长上下文（`256K`）多轮工具 Agent 后训练选源与真环境造数规划。**本目录收录的所有外部数据集在完成独立体检前一律处于 `sft_eligible: UNKNOWN`（研究候选集）状态，绝不代表已获准直接入训。** 任何实际引入均须依次通过只读全量分布体检、`>=8` 条分层完整原案直读、目标评测基准 13-gram/实体去污、过程忠实性精洗与真实训练模板 `loss_scale` Canary。

---

## 1. Executive Summary / 核心结论速览

1. **2026.12 `Nex-N3` 开源资产定性**：SII / Nex-AGI 于 `2026-12-06` 上传、`2026-12-08` 正式开源 [`nex-agi/Nex-N3-266B-Base-Tiny-SFT`](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-Tiny-SFT)（**`352,652` 条记录**，`8.49B` 序列 tokens / `7.44B` 监督 tokens，7 域含 **`23,643` 条多轮 `terminal / swe / repo_construction` 工具轨迹**）及预训练语料 [`nex-agi/Nex-N3-266B-Base-PretrainData`](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData)（`~513.9B` tokens，**`CC-BY-NC-SA-4.0` 非商用红线**）。需明确：`Tiny-SFT` 定位为**基座模型 1-epoch 潜能评估固定配方**，而非开箱即训的无毒商业后训练成品（本地全量体检已检出作弊、悬空尾轮与错误词典高误报等结构病灶，见 §2.1）；不可与 2025-11 旧版 `nex-agi/agent-sft` 混淆。
2. **2026 年 10 月后（重点 `2026.11–12`）的高质量开源资产必须严格二分：「现成多轮 SFT 轨迹集」vs.「可执行真环境 / Rollout & RL 任务池」**：
   - **P0 多轮 SFT 轨迹候选**：[`zgcagi/ZGCM-1.5-Data`](https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data)（`12-03`，`5,779` 条 256K 轨迹覆盖 12 大前沿 Agent 基准家族，MIT，**入训前必做严苛独立去污**）、[`Lego-X/ProgramGen`](https://huggingface.co/datasets/Lego-X/ProgramGen)（`11-27`，`2,585` 条 `DeepSeek-V4.1-Flash-1017` 全仓正/逆向重建轨迹 + Harbor 容器任务，Apache-2.0）、[`SWE-at-Scale/SWE-at-Scale-Trajectories`](https://huggingface.co/datasets/SWE-at-Scale/SWE-at-Scale-Trajectories)（`12-04`，`3,018` 条仓库零重叠单测修复轨迹，Apache-2.0）、[`Lego-X/LegoReview-Traj`](https://huggingface.co/datasets/Lego-X/LegoReview-Traj)（`12-08` 随论文公开，`59,338` 条已验真 PR 代码审查轨迹，Apache-2.0）、[`davinci-prover/agentic-prover-SFT`](https://huggingface.co/datasets/davinci-prover/agentic-prover-SFT)（`11-11`，`35,291` 条 Lean 4.35.0 编译器确定性验真轨迹，许可待核）。
   - **P1 可执行真环境 / Rollout & RL 候选**：[`harness-hub/UltraTerminal`](https://huggingface.co/datasets/harness-hub/UltraTerminal)（`11-27`，`4,923` 个 Harbor 任务，其中 `hard` 分片 `2,226` 题过六控检验且与 Terminal-Bench 4.1/2.1 零重叠）、[`harness-hub/automation-adapter-envs`](https://huggingface.co/datasets/harness-hub/automation-adapter-envs)（`11-24`，`1,397` 个知识工作/业务流 Harbor 任务）、[`harness-hub/UltraCyber`](https://huggingface.co/datasets/harness-hub/UltraCyber)（`12-02`，`6,470` 个多文件安全修复任务，MIT）、[`IQuestLab/RepoFactory`](https://huggingface.co/datasets/IQuestLab/RepoFactory)（`11-16`，`200` 个全仓重建 Harbor 镜像）、[`allenai/dr-tulu2-web`](https://huggingface.co/datasets/allenai/dr-tulu2-web) & [`dr-tulu2-finance`](https://huggingface.co/datasets/allenai/dr-tulu2-finance)（`11-30`，离线索引深度研究环境，ODC-BY）及 [`DonaldLamNL/ReleaseSynth`](https://github.com/DonaldLamNL/ReleaseSynth)（`12` 月版本演化任务合成管线）。
   - **P2 10 月边界强源与大版本更新**：[`nvidia/Nemotron-SFT-Agentic-v4`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4)（`10-14`，`634,562` 条通用工具+知识 Agent，OpenMDW-1.1）、[`dongguanting/Agent-Reflex-SFT-54K`](https://huggingface.co/datasets/dongguanting/Agent-Reflex-SFT-54K)（`10-09`，`54,663` 条工具反思恢复轨迹，MIT）、[`nvidia/Nemotron-SFT-Agentic-Finance-v1`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-Finance-v1)（`10-14`，`7,878` 条 SEC 财报工具调用）及 [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces)（`10-26` v2.0 更新）。
3. **同源教师自回放边界与假阳性排雷**：由 `Qwen3.8-Flash-Next` 生成的切片（如 `Jackrong/Agent-SWE-Traces-Qwen3.8-Flash`、`Open-SWE-Traces v2.0` 同名切片）对同模型学生仅具 **On-Policy 锚点回放**价值，不提供跨强教师能力上限跃升；无消息正文的遥测库（`freeinference_agentic_trace`）、仅 10 条展示库（`multimodal-knowledge-agent`）以及官方评测集轨迹（`Longtail-SWE-trajectories`、`UXInteract`）均已明确剔除。

---

## 2. Deep Profile of `Nex-N3` December 2026 Releases / `Nex-N3` 数据集深度档案

### 2.1 `nex-agi/Nex-N3-266B-Base-Tiny-SFT`

| Attribute | Verified Fact (as of `2026-12-17`) |
|---|---|
| **Hugging Face Repo** | <https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-Tiny-SFT> |
| **Companion Model / Paper / Code** | `nex-agi/Nex-N3-266B-Base` (265.4B total / 13.8B active MoE, 1M context) · [arXiv:2612.19608](https://arxiv.org/abs/2612.19608) · [sii-nex/Nex-N3-266B-Base](https://github.com/sii-nex/Nex-N3-266B-Base) |
| **Release & Activity** | `createdAt: 2026-12-06` · Public announcement `2026-12-08` · `lastModified: 2026-12-08` · Likes `105` · Downloads `579` |
| **Access & License** | `gated: auto`; original contributions `Apache-2.0`, upstream source licenses apply per subset |
| **Storage & Top-Level Schema** | `7.53 GiB` ZSTD Parquet (`8.09 GB` total), 7 domain shards sharing one Arrow schema: `messages` + `tools` (`null` on single-turn) + `metadata: {"domain": ...}`; assistant turns separate `reasoning_content` & `content` with `step_loss_mask: 1` (`null` on non-assistant); `arguments` & `parameters` serialized as JSON strings |

**Exact 7-Domain Breakdown (Official Dataset Card)**:

| Regime | `metadata.domain` | Shard File | Records | Mean Turns | Sequence Tokens | Supervised Tokens | Tools |
|---|---|---|---:|---:|---:|---:|:---:|
| Single-Turn Reasoning QA | `math` | `math.parquet` | 107,561 | 2.0 | 1,921,405,664 | 1,902,443,213 | — |
| Single-Turn Reasoning QA | `science` | `science.parquet` | 99,471 | 2.0 | 1,999,025,258 | 1,972,562,132 | — |
| Single-Turn Reasoning QA | `if` | `if.parquet` | 80,691 | 2.0 | 500,002,331 | 487,561,189 | — |
| Single-Turn Reasoning QA | `competitive_code` | `competitive_code.parquet` | 41,286 | 2.0 | 1,997,405,283 | 1,968,335,059 | — |
| **Multi-Turn Agent** | **`terminal`** | `terminal.parquet` | **9,626** | **47.8** | **278,949,158** | **122,625,194** | ✓ |
| **Multi-Turn Agent** | **`swe`** | `swe.parquet` | **7,729** | **168.6** *(max 549)* | **793,309,614** | **285,430,735** | ✓ |
| **Multi-Turn Agent** | **`repo_construction`** | `repo_construction.parquet` | **6,288** | **170.6** *(max 431)* | **997,910,816** | **698,437,555** | ✓ |
| **Total** | 7 domains | — | **352,652** | — | **8,488,008,124** | **7,437,395,077** | **23,643** |

**Local Empirical Audit Findings on the `23,643` Multi-Turn Subset (Why Raw Ingestion Is Unsafe)**:
- **Cheating & Credential Leaks**: `~12.76%` of `terminal` traces read `/tests/`, `/logs/verifier/`, or write `reward.txt` directly (`2,002` total cheating traces across the raw multi-turn pool), alongside `40` PEM private keys, `14` literal ChatML EOS injections, and `823` undeclared tool calls — requiring deterministic Stage-1 redlines (`Drop` confirmed cheating vs. consistent trajectory-internal secret replacement).
- **Overlong Horizon & Dangling Endings**: `70.9%` of `swe` exceeds `64K` tokens and `repo_construction` has median `583K` chars (`66.3% > 128K`); `97.4%` of `swe` ends with a dangling `submit({})` / unsupervised tail; `12,909` native `step_loss_mask=0` steps must be preserved monotonically (never flipped back to `1`).
- **High Error-Keyword False-Positive Rate**: Auditing `14,857` `has_error=True` candidates in `swe` revealed **`52.5%–66.7%` false positives** (source-code string echoes, normal grep/test pipelines, pre-fix bug reproduction), motivating 3-message local-context 4-tier weighting (`0.0 / 0.75 / 1.0 / 2.0`, see [Track 01 Refinery Manual](../../01-trajectory-refinery-and-nll/agent-sft-refinery-and-nll-block-weighting-20261217/README.md)).
- **Single-Turn QA Shards**: Contained model-brand contamination and `1.53%` 13-gram benchmark overlap risk; held out from multi-turn Agent SFT mixtures.

### 2.2 Sister & Legacy Dataset Disambiguation

| Dataset | Release Date | Scale / License / Gating | Positioning & Boundary |
|---|---|---|---|
| [`nex-agi/Nex-N3-266B-Base-PretrainData`](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData) | `2026-12-06` (`mod 12-15`) ★239 | `~513.9B` tokens (`862.77 GiB` Parquet + `46.25M`-file GitHub index + `L0→L5` processing traces); **`CC-BY-NC-SA-4.0`**; `gated: manual` | Pretraining / mid-training / annealing corpus — **strictly non-commercial (`NC-SA` redline)** |
| [`nex-agi/agent-sft`](https://huggingface.co/datasets/nex-agi/agent-sft) | `2025-11-18` (`mod 2025-12-09`) ★130 | `~69,008` rows (`10.1 GB`, `agentic_code / agent / tool_call / html / chat`); `ODC-BY`; un-gated | **Legacy late-2025 Nex-N1 release** (`DeepSeek-V3.1-Nex-N1`), distinct from Dec 2026 `Nex-N3` |

---

## 3. Post-October 2026 Open-Source Agent SFT Datasets & Executable Environments

### 3.1 Strictly Post-Oct 2026 (`2026.11–12`): Multi-Turn Agent & Coding SFT Trajectory Corpora

| # | Dataset & Paper | Created / Updated / Activity | Scale & Schema | Target Domains | Teacher / Harness / Verification | License | Admission Caveats (`sft_eligible: UNKNOWN`) |
|---|---|---|---|---|---|---|---|
| 1 | **[zgcagi/ZGCM-1.5-Data](https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data)** ([arXiv:2612.09708](https://arxiv.org/abs/2612.09708)) | `2026-12-03` (`mod 12-08`) ★99 ↓907 | **5,779 rows** (`5,769` train + `10` val), 256K ctx, native `<think>`, loss masks, multimodal images | **12 benchmark families**: `AutomationBench (1,500)`, `NL2Repo (1,160)`, `Workspace-Bench (739+img)`, `APEX-Agents (501)`, `SWE-Atlas-QnA (482)`, `FrontierFinance (407)`, `GDPval (314+img)`, `SkillsBench (248)`, `Terminal-Bench (208)`, `Toolathlon (80)`, `BioMysteryBench (77)`, `DeepSWE (63)` | `DeepSeek-V4.1-Flash`, `Qwen3.8-Max`, skill-assisted `Qwen3.8-Flash/27B`; solvability/rubric/decontam pipeline | **MIT** | Benchmaxxing study — **mandatory independent 13-gram & task-entity decontamination** against all target evaluation suites before any training use |
| 2 | **[Lego-X/ProgramGen](https://huggingface.co/datasets/Lego-X/ProgramGen)** ([arXiv:2612.03336](https://arxiv.org/abs/2612.03336)) | `2026-11-27` (`mod 12-03`) ★169 ↓19.6K | **2,585 trajectories** + **Harbor tasks** (Forward `2,142+` spec-to-repo & Reverse black-box CLI-to-repo) | Full repository construction (`repo_construction` / `NL2Repo`) | **`DeepSeek-V4.1-Flash-1017`** + OpenHands SDK 1.33, hidden-test score `>0.9` per trace | **Apache-2.0** *(upstream OSS licenses apply to repo files)* | Author-reported `Qwen3.8-27B` SFT gains across `NL2Repo`, `DeepSWE`, `SWE-bench Pro V2`, and `Terminal-Bench`; delivers both traces and runnable Harbor tasks |
| 3 | **[SWE-at-Scale/SWE-at-Scale-Trajectories](https://huggingface.co/datasets/SWE-at-Scale/SWE-at-Scale-Trajectories)** ([arXiv:2610.21359](https://arxiv.org/abs/2610.21359)) | `2026-12-04` (`mod 12-13`) ★135 ↓577 | **3,018 rows** (`train 2,723 / val 295` repo-disjoint; median `22.4K` tok / P90 `50.9K` / `24` actions) | Multi-file SWE bug repair (`77` repos, `14` domains; `95.7%` Python + TS/JS/C++) | `messages` with `reasoning_content`, `tool_calls`, and `FAIL_TO_PASS & PASS_TO_PASS` verified `patch` | **Apache-2.0** | Clean schema & repo-disjoint split; companion `7,552`-instance environment pool [`SWE-at-Scale/SWE-at-Scale`](https://huggingface.co/datasets/SWE-at-Scale/SWE-at-Scale) (`11-16`) |
| 4 | **[Lego-X/LegoReview-Traj](https://huggingface.co/datasets/Lego-X/LegoReview-Traj)** ([arXiv:2612.00862](https://arxiv.org/abs/2612.00862)) | Repo `09-20` / Paper public **`12-08`** ★36 ↓2.0K | **154,412** PR review traces (**59,338** verified for training) | Pull-request code review & defect localization Agent | `GLM-5.3-Flash` + OpenHands; grounded against real merged PR discussions & revision commits | **Apache-2.0** | Orthogonal code-exploration & review skill complement to patch-generation SWE |
| 5 | **[davinci-prover/agentic-prover-SFT](https://huggingface.co/datasets/davinci-prover/agentic-prover-SFT)** ([arXiv:2611.16433](https://arxiv.org/abs/2611.16433)) | `2026-11-11` (`mod 11-16`) ↓500 | **35,291** multi-turn proof traces (+ `4,030` RL tasks + midtrain) | Formal math theorem-proving tool Agent | **`DeepSeek-V4.1-Flash`** + Lean `4.35.0` compiler 100% deterministic verification | **Unspecified** *(confirm before commercial use)* | Full `messages` (`reasoning_content`), `tools`, and compiler-checked Lean source |
| 6 | **[zake7749/Qwen4-Max-Agentic-Trajectories](https://huggingface.co/datasets/zake7749/Qwen4-Max-Agentic-Trajectories)** | `2026-11-22` (`mod 11-24`) ★9 ↓2.0K | **1,722** thinking tool-use traces | **12 heterogeneous tool environments** (SQL `231`, Toolathlon `43`, CUA-Office `67`, EnvScaler `52`, EnvFactory `56`, DeepResearch `72`, Decline-Irrelevance `668`, Nemotron-v4 `134`, AWM `353`, NeMo-Gym `46`) | **`Qwen4-Max`** (cross-generation teacher); verified by per-env Verifier or Judge | **Mixed per config** (`MIT / Apache-2.0 / CC-BY-4.0 / OpenMDW-1.1`) | High environment diversity including `Decline-Irrelevance` (tool-abstention contrast); filter licenses & decontaminate per config |
| 7 | **[allenai/MolmoWebMix2](https://huggingface.co/datasets/allenai/MolmoWebMix2)** | `2026-12-01` (`mod 12-05`) ★45 ↓4.3K | **62,271** traces (`~1.0M` steps, `197 GB`, `1280×720` sequential screenshots) | Visual browser GUI Agent (`579` long-tail sites, multi-site workflows, safety refusals) | `GLM-5.3-Flash` / `Gemini-3-Flash` + `GPT-6 Luna` filter | **ODC-BY** | Fixed browser action space — suitable for visual GUI/web sub-tracks rather than arbitrary JSON CLI schemas |
| 8 | **[Jackrong/Agent-SWE-Traces-Qwen3.8-Flash](https://huggingface.co/datasets/Jackrong/Agent-SWE-Traces-Qwen3.8-Flash)** | `2026-12-03` (`mod 12-07`) ★37 ↓1.9K | **17,145** SWE traces (`2,419` repos, `906K` audited tool-call pairs) | SWE (curated from `Open-SWE-Traces v2.0`) | **`Qwen3.8-Flash-Next (xhigh)`** + Claude Code | **CC-BY-4.0** | **Same-model self-distillation caveat**: if student is `Qwen3.8-Flash-Next`, serves only as on-policy replay anchor |
| 9 | **[lambdasec/frame-agent-traces](https://huggingface.co/datasets/lambdasec/frame-agent-traces)** | `2026-12-01` ↓1.7K | **28,721** security-audit sessions (LogicBench `18K` + BAC-Bench `10K`) | Web auth / business-logic vulnerability auditing | Deterministic ground-truth advisory labels | **Unspecified** *(verify)* | Multiple `gen_run` rollouts over `30–32` advisories require strict task-cluster deduplication |
| 10 | **[Valen-Team/Roller-WildClawBench-Trajectories](https://huggingface.co/datasets/Valen-Team/Roller-WildClawBench-Trajectories)** ([arXiv:2611.40591](https://arxiv.org/abs/2611.40591)) | `2026-11-16` (`mod 12-15`) ↓2.7K | **1,680** traces across 7 harnesses with explicit SFT compaction window boundaries | Multi-harness Agent alignment (Claude Code / Codex / OpenCode) | GLM / DeepSeek / Kimi + **Roller** wire-level model-input capture | **MIT** | Derived from `WildClawBench` (**check eval contamination**); high methodological value on wire-request vs. session-log divergence |
| 11 | **[publicai-dev/Trajector-SWE-20K-sample](https://huggingface.co/datasets/publicai-dev/Trajector-SWE-20K-sample)** ([arXiv:2612.02919](https://arxiv.org/abs/2612.02919)) | `2026-11-07` (`mod 12-11`) ↓448 | **2,000** open sessions (`~89M` tok; full `20K` gated) | Real human developer coding-agent sessions | Organic developer traces + PII/secret pre-screen | **ODC-BY** | **Only `17.8%` of assistant turns contain non-empty `reasoning_content`** (`35.5%` sessions all-empty); requires causal CoT reconstruction + residual secret rescan |

**Single-Turn Reasoning SFT Companions (`2026.11`, Benchmarking `Nex-N3`'s 4 QA Shards)**:
- **[allenai/Dolci-Think-SFT-Clean-v2](https://huggingface.co/datasets/allenai/Dolci-Think-SFT-Clean-v2)** (`2026-11-03`, **ODC-BY**, `2,050,318` rows / `19.16B` tokens; purges `148,210` contradictory OT3-Math, identity-leak, and Tier-A contaminated rows).
- **[Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill](https://huggingface.co/datasets/Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill)** (`2026-11-21`, **Apache-2.0 / CC-BY-SA-4.0**, `6,095` rows at `max` effort).
- **[SII-GAIR-NLP/801-30B-A3B-tiny-sft-dataset](https://huggingface.co/datasets/SII-GAIR-NLP/801-30B-A3B-tiny-sft-dataset)** (`2026-11-01`, `gated: auto`, `271,349` single-turn rows across `math / IF / stem / code`, zero multi-turn agent rows).

---

### 3.2 Strictly Post-Oct 2026 (`2026.11–12`): Executable Environments & RL / Rollout Task Pools

| # | Resource & Paper | Created / Updated / Activity | Scale & Packaging | Domain Coverage & Decontamination Status | License | Target Post-Training Role |
|---|---|---|---|---|---|---|
| 1 | **[harness-hub/UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal)** | `2026-11-27` (`mod 12-08`) ★641 ↓40.1K | **4,923** runnable Harbor container tasks (reference solutions + private graders) | Coding, permission audits, knowledge work, automation; **`hard` split (`2,226` tasks)** passed 6-control Gate-2 verification with zero overlap against Terminal-Bench 4.1/2.1 (**exclude `dev_panel_100` & `quarantine_only`**) | `other` *(audit sub-source licenses)* | Real-container terminal Agent rollout & RLVR |
| 2 | **[harness-hub/automation-adapter-envs](https://huggingface.co/datasets/harness-hub/automation-adapter-envs)** | `2026-11-24` (`mod 11-26`) ★8 ↓12.9K | **1,397** Harbor file / office / business-workflow tasks | Investment banking `553`, corporate law `407`, consulting `103`, fin-ops `16`, app workflows `318`; use only `train 502` (9-point audited) + `train_automation 210` (3-test audited); **never train on `test*` splits** | `other` *(audit commercial terms)* | Office & enterprise workflow environment rollouts |
| 3 | **[harness-hub/UltraCyber](https://huggingface.co/datasets/harness-hub/UltraCyber)** (`v1.2-multifile-clean`) | `2026-12-02` (`mod 12-08`) ★365 ↓4.5K | **6,470** multi-file defensive security & authorization Harbor tasks (`train 5,878`) | Purged `947` single-function stubs; screened against CWE-bench, SEC-bench Pro, CyberDefense Bench, TB 4.1/2.1 | **MIT** | Multi-file security & systems terminal Agent rollouts / RL |
| 4 | **[IQuestLab/RepoFactory](https://huggingface.co/datasets/IQuestLab/RepoFactory)** ([arXiv:2611.21152](https://arxiv.org/abs/2611.21152)) | `2026-11-16` (`mod 11-17`) ★7 ↓2.6K | **200** verifiable full-repo Harbor environments + Docker images *(paper scale: `10,159`)* | From-scratch Python repository construction with unit-test verification | Unspecified *(verify; isolate oracle tests)* | `repo_construction` / `NL2Repo` real-sandbox rollouts |
| 5 | **[allenai/dr-tulu2-web](https://huggingface.co/datasets/allenai/dr-tulu2-web) & [dr-tulu2-finance](https://huggingface.co/datasets/allenai/dr-tulu2-finance)** ([arXiv:2612.02821](https://arxiv.org/abs/2612.02821)) | `2026-11-30` (`mod 12-10`) ↓10.5K / 1.7K | **1,131** Web (Wikipedia) + **100** Finance (SEC) tasks + local search index | Offline rate-limit-free Deep Research RL/rollout environments | **ODC-BY** | Long-horizon search & research Agent RL |
| 6 | **[inclusionAI/Skill-Venus-Data](https://huggingface.co/datasets/inclusionAI/Skill-Venus-Data)** ([arXiv:2611.38132](https://arxiv.org/abs/2611.38132)) | `2026-11-26` (`mod 12-10`) ★43 ↓2.0K | **964,775** skills + **70,000** skill-search training pairs + `250` end-to-end tasks | Dynamic runtime Agent skill retrieval & mounting | `other` *(verify)* | Dynamic skill-routing & tool discovery |
| 7 | **[DonaldLamNL/ReleaseSynth](https://github.com/DonaldLamNL/ReleaseSynth)** ([arXiv:2612.01824](https://arxiv.org/abs/2612.01824)) | `2026-12` (GitHub pipeline) | Open-source 3-stage pipeline (release mining → seed build → executable task synthesis); paper scale `45,262` tasks / `19,461` rollouts across `6,062` repos & `10` languages | Multi-file feature development mined from real version release transitions (**no pre-rolled SFT traces in repo**) | Open-source repo *(verify repo `LICENSE`)* | Blueprint for non-toy feature-level task synthesis |

---

### 3.3 October 2026 Releases & Major Oct–Dec Updates (Boundary Anchor Pools)

| # | Dataset & Paper | Release / Update | Scale | Domains & Teachers | License | Engineering Role |
|---|---|---|---|---|---|---|
| 1 | **[nvidia/Nemotron-SFT-Agentic-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4)** | `2026-10-14` (`mod 11-26`) ★50 ↓9.1K | **634,562 rows** (`tool_calling 549,605` + `knowledge_agent 84,957`, `18.88 GB`) | Single/multi-turn general tool calling & policy-doc knowledge Agents (`Qwen3.5-397B-A17B` & `GLM-5.2`) | **OpenMDW-1.1** | Largest commercially permissive Oct 2026 general tool-use SFT anchor pool |
| 2 | **[dongguanting/Agent-Reflex-SFT-54K](https://huggingface.co/datasets/dongguanting/Agent-Reflex-SFT-54K)** ([arXiv:2610.17953](https://arxiv.org/abs/2610.17953)) | `2026-10-09` (`mod 10-14`) ★4 ↓735 | **54,663 rows** (`2.6 GB`) | Verifier-validated multi-turn tool reflection, error recovery & user correction | **MIT** | Targeted error-diagnosis & recovery supervision (audit raw error masking before ingestion!) |
| 3 | **[nvidia/Nemotron-SFT-Agentic-Finance-v1](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-Finance-v1)** | `2026-10-14` (`mod 10-28`) ★34 ↓1.2K | **7,878 rows** (`A` hard `7,350` + `C` easy `528`) | Multi-turn SEC EDGAR retrieval & financial modeling (`DeepSeek-V4-Pro`, `Qwen3.5-397B-A17B`) | **OpenMDW-1.1** | Difficulty-stratified deterministic retrieval tool chain |
| 4 | **[nvidia/Nemotron-SFT-Instruction-Following-Chat-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v4)** + **[Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1)** | `2026-10-14` (`mod 11-26`) ↓14.5K | Chat/IF v4 + **100,000** conversational tool seeds | Multi-turn IF / length control + customer-service stateful tool simulation seeds | **OpenMDW-1.1** | Multi-turn instruction-following retention & `τ`-style stateful conversational environments |
| 5 | **[nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces)** (`v2.0`) | Created `04-16` / **`10-26` v2.0 update** (`mod 12-08`) ★315 ↓38.0K | **200K+** multi-harness SWE trajectories | 5 harnesses (OpenHands / SWE-agent / mini-SWE-agent / Claude Code / OpenCode) × multiple model families | **CC-BY-4.0** | Use `DeepSeek / MiniMax / GLM` slices for cross-teacher distillation; treat `Qwen3.8-Flash-Next` slice as self-replay only |

---

### 3.4 Audited Exclusions (Verified False Positives for Post-Oct 2026 Agent SFT Training)

| Candidate Repo | Verified Date | Exclusion Reason (Primary Card Inspection) |
|---|---|---|
| `harvardMadsys/freeinference_agentic_trace` | `2026-10-05` | **No message text released** — serving gateway latency & KV prefix-cache telemetry only |
| `google/multimodal-knowledge-agent` | `2026-11-09` | Contains only **10 showcase examples**, not a training corpus |
| `nebius/Longtail-SWE-trajectories` | `2026-10-07` | `6,666` evaluation rollouts on the official **Longtail-SWE `hard` benchmark** — training causes direct benchmark contamination |
| `Lego-X/UXInteract` | `2026-11-19` | **142-task interactive evaluation benchmark**, not an SFT training set |
| `LumineResearch/Lumine2-data` | `2026-11-30` | `8,788` hours (`41 TB`) AAA PC game video + keyboard/mouse logs (out-of-domain modality) |
| `LiquidAI/audio-fc` | `2026-12-02` | End-to-end audio function calling (out-of-domain modality) |
| `openbmb/UltraData-SFT-Agent-2609` / `Nemotron-Terminal-Corpus` / `OpenThoughts-Agent-SFT-100K` | `2026-02` – `2026-08` | Released prior to October 2026 (`UltraData-SFT-Agent-2609` `483K` Apache-2.0 remains a solid Q3 2026 bilingual reference) |

---

## 4. Mandatory 4-Gate Pre-Admission Protocol (`sft_eligible: UNKNOWN → TRUE`)

Before any candidate dataset in [`catalog.json`](catalog.json) enters a production SFT or RLVR manifest, it must pass all four empirical gates:

1. **Read-Only Full-Corpus Profile & `>=8` Stratified Raw-Sample Audits**: Measure turn counts, token quantiles, empty-`reasoning_content` rate, undeclared tools, broken JSON arguments, model-brand strings, and residual credentials/keys across full raw shards.
2. **SHA-256-Bound Multi-Benchmark Decontamination**: Run recursive 13-gram (with low-entropy matrix/import exemptions) + repo/entity decontamination against all active target benchmarks (`AutomationBench`, `τ²/τ³-Bench`, `JobBench`, `NL2RepoBench`, `Terminal-Bench 4.1`, `SWE-bench Pro V2`, `GAIA2/ARE`, and frozen internal evaluation suites).
3. **Seven-Stage Pragmatic Trajectory Refinement**: Enforce the 4 cheating/security redlines, trajectory-consistent secret replacement, 3-message local-context 4-tier action weighting (`0.0 / 0.75 / 1.0 / 2.0` while monotonically preserving native `step_loss_mask=0`), and atomic `64K/128K` tool-transaction windowing.
4. **Real Tokenizer & Training-Framework Tensor Canary**: Dry-run `>=10` converted trajectories through the exact target tokenizer, chat template, and training preprocessor — explicitly overriding silent framework defaults (`filter_overlong_thinking=False`, `max_thinking_tokens=65536`, `reduce_high_ppl_weight=False`) and asserting `loss: false → labels == -100` at tensor level.
