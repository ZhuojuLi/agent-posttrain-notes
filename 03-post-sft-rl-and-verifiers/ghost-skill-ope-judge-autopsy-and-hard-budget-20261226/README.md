# Sparse Skill-OPE (`GHOST`), LLM-Judge Counterfactual Autopsy & the `32K → 128K` Hard-Benchmark Thinking-Budget Wall

- **Snapshot Date**: `2026-12-26`
- **Track**: [Track 03 · Post-SFT Reinforcement Learning, Verifiers & Red-Blue RSI](../README.md)
- **Companion Technical Deep Dive**: [**01 · Sparse Sequential DR & Critic Design, Wave 1 Judge Autopsy, Wave 5 Static Protocol Review & `Hard-336` Budget-Wall Forensics**](01_skill_ope_judge_failure_and_thinking_budget_wall.md)
- **Related Cross-Track Note**: [Track 01 · CoT Length Calibration & Dual-Freeze SFT (`2026-12-25`)](../../01-trajectory-refinery-and-nll/cot-length-template-and-dual-freeze-sft-20261225/README.md)

> **Scope & Evidence-Class Separation / 范围与四类证据分账**：本报告汇总两项互补的实证与方法学审计：
> 1. **`GHOST` Skill-OPE 研究**（*Evaluating Agent Skill Edits as Sparse Policy Interventions*）：针对 Agent 过程性经验文件（`SKILL.md` 局部 diff）的稀疏序列双重稳健离线评估（Sparse Sequential DR）、LLM-as-a-Judge / 反事实模拟器失灵尸检，以及参数化技能内化协议（`LoRA-RFT / Earliest-Divergence DPO / Skill-SD`）的源码级静态排雷；
> 2. **`Hard-336` 冻结高难基准预算墙与出题校准研究**：`336` 题三轨（科学数理 `K=105` / 多模态图像 `M=120` / 长推导计算 `C=111`）在 `32K → 64K → 128K` 输出预算下的固定分母阶梯救援与跨家族遮图因果对照。
>
> **严格事实边界**：`Wave 1A`（`Qwen3-32B` 全流程含 held-out 测试）、`Wave 1B`（`gemma-4-12B-it` 离线与反事实模拟）及 `Hard-336` 阶梯预算/遮图对照为**已落盘实测证据**；`Wave 2`（`c1–c10` Critic 消融）截至快照仍在训练折运行中、尚未产出对比指标；`Wave 5`（参数化后训练 RFT/DPO/Skill-SD）**尚未启动 GPU 运行，仅作实验协议与静态代码漏洞审计**。原始运行回执仅本地留存（`*(raw run artifact retained locally)*`）。

---

## 1. Executive Synthesis / 六项核心实证与工程发现

| 议题 | 关键实测证据与统计口径 | 直接工程定案 |
|---|---|---|
| **1. 稀疏技能离线评估（Sparse DR + `strict_acl` 门禁）** | 仅在 `retrieval_events[t] == True`（实际检索被改 `SKILL.md`）的步骤累乘完整动作（`token_cap=1024`）重要性比并配 `Qwen3-4B` 分组交叉拟合 Critic（修复 `C-4` 未来回合总长 $H_i$ 泄漏）；任一协议前提违背（检索漂移、非自然终止、`touched < 16`、`ESS/N < 0.25`）直接 `route_online` 拒给伪离线分 | 未筛选 DR 在全集 `40` 候选上 $\rho \in [-0.013, +0.120]$；经 8 项 `strict_acl` 门禁筛选后，准入子集内排序 $\rho$ 升至 **`0.647`**（AppWorld `n=9`）与 **`0.775`**（Wave 1B SkillEvol `n=7`）——**门禁“拒评不可信候选”是离线 OPE 的核心价值来源** |
| **2. LLM-as-a-Judge 与反事实模拟（`cf_sim`）在技能补丁选择上全线失灵** | 文本/轨迹逐点与成对 LLM Judge 在 `SkillEvol` / `AppWorld` 上 Spearman $\rho$ 介于 **`-0.289` 至 `+0.160`**；`gpt-6.2-sol` 反事实模拟器（`≤8` 条抽样轨迹、`900 + 12×260` 字符摘要、`low` 档）在 Wave 1B `SkillEvol` 上跌至 **`-0.230`（全集 `n=43`）/ `-0.282`（准入 `n=7`）**，AppWorld 准入集 **`-0.178`** | LLM Judge 适合做**审题、静态可观测性与健康门禁**，严禁靠文本阅读“脑补”微小经验/提示改动在下游随机 rollout 中的反事实涨分；同时警惕预测零常数造成的 **“低 MAE（`0.0026`）零排序力”假象** |
| **3. 叠床架屋式 `edge_case_guard` 补丁最易击穿策略支撑集** | 四类 `SKILL.md` 补丁中，追加通用注意事项的 `edge_case_guard`（如“发送或访问数据前额外核验权限细节”）在三基准上 **ESS 存活率最低（`28.6%` SWE / `48.0%` AppWorld / `64.3%` SkillEvol）**，单步最大 $|\log(p_{\text{new}}/p_{\text{old}})|$ 中位数高达 `4.39–8.14`；而精简重写的 `concise_refactor` ESS 存活率达 **`66.7%–87.5%`** | 给 Agent 写技能库或系统提示补丁时**优先做减法（`concise_refactor`）与精确触发条件**（锁死前 8 行 `triggers/keywords` 头防检索混杂），严禁堆砌无条件全域插嘴的“安全废话护栏” |
| **4. 显式披露 Split-Half 噪声地板与零触发同分现象** | 三基准 `split_half_mae` 达 **`0.69 pp`（SkillEvol）/ `1.23 pp`（AppWorld）/ `0.25 pp`（SWE）**，与候选真实效应同量级；SkillEvol held-out 有 4 个候选得分与 baseline **精确到小数点后 6 位完全相同（`0.226234`）**，连 `full_rollout_oracle_dev` 选出的冠军在 `test_T4_T5_T6`（隐式触发/对抗/组合角色）上也掉至 **`-0.15 pp`** | 任何 Prompt / Harness / Skill 实验必须先报告**触发率、动作改变率与配对不一致题数（discordant pairs）**，并用未触及轨迹精确复用消零背景方差 |
| **5. 参数化技能内化（RFT / 最早分歧 DPO / `Skill-SD`）上线前 6 项静态排雷** | 静态源码审查肯定了同 cohort 数据平权（禁混 `dev_oracle_bank`）、运行时 `complete_action_token_ids` 直通（TITO）、`group_id` 留出选 LR 与 `VLLM_BATCH_INVARIANT=1` 评测纪律，同时在开训前抓出 **6 处实现隐患**（`<6` 组 `val→train` 回退泄漏、单步 `1024`-tok DPO 未做长度归一、FSDP 下 `disable_adapter()` 未核、Top-64 重归一条件 KL 漏管外部质量、`[-n_act:]` 尾部截齐无等长断言、`skill_sd_plus_ghost` 重复挂载语义混淆） | **docstring 设计良好 $\neq$ 训练脚本无漏洞**：引进任何 RFT / DPO / 自蒸馏脚本前，必须逐行核验空集回退分支、长度偏置与精确 span 切点断言 |
| **6. `Hard-336` 高难基准的 `32K` 思考预算墙与“双档位思考策略”闭环** | 在无工具 `32K` 主协议下，`qwen-flash-next`（默认 `xhigh`）在 `Hard-C` 仅得 **`9/111 (8.1%)`**（对比同场前沿模型 `79/111` / `83/111`），但其中 **`97/111 (87.4%)` 撞上 `32K` 输出截断墙**（占失分的 `97/102 = 95.1%`，自然结束子集 `9/14 = 64.3%`）；在固定 `336` 分母上把截断题补预算重跑（`64K` `141/141` 全回齐救回 `67` 题、`128K` `45/45` 全回齐再救 `26` 题），全卷成绩从 **`149/336 (44.35%) → 216/336 (64.29%) → 242/336 (72.02%, +27.68 pp)`**，反超 `32K` 前沿对照的 `235/336 (69.94%)` | 与 [Track 01 `template-v2` 实证](../../01-trajectory-refinery-and-nll/cot-length-template-and-dual-freeze-sft-20261225/README.md) 合流确立**双档位思考铁律**：**日常通用与常规工具步默认无提示 `medium`（省 `-25.8%` token 且涨 `+6.0%` 胜率），前沿重度推导难题显式开启 `xhigh` 并配足 `≥64K–128K` 输出预算**——严禁靠一刀切砍小 `max_tokens` 伪装“思考压缩” |

---

## 2. Quick Navigation / 阅读索引

- 稀疏序列 DR 公式、8 项 fail-closed 协议前提、8 项 `strict_acl` 准入门禁与 `Qwen3-4B` Critic `C-4` 未来信息泄漏修复 → [01 · §1](01_skill_ope_judge_failure_and_thinking_budget_wall.md#1-sparse-off-policy-evaluation-on-agent-skill-diffs-ghost)
- Wave 1A/1B 三基准离线 vs. Held-Out 完整对照表、`gpt-6.2-sol` 反事实模拟器负相关剖析与 `edge_case_guard` ESS 坍缩机制 → [01 · §2](01_skill_ope_judge_failure_and_thinking_budget_wall.md#2-empirical-autopsy-why-llm-judges--counterfactual-simulators-fail-on-skill-selection)
- Wave 5 参数化后训练（`LoRA-RFT` / 同题最早分歧 `DPO` / `Skill-SD` `arXiv:2604.10674`）实验契约与开训前 6 项代码隐患 → [01 · §3](01_skill_ope_judge_failure_and_thinking_budget_wall.md#3-static-protocol--code-risk-audit-for-parametric-skill-internalization-rft--dpo--skill-sd)
- `Hard-336` `32K → 64K → 128K` 阶梯救援账本、双档位思考策略、跨家族 `20/20` 遮图因果负控（`+45.00 pp, p=0.02246`）与伪对照公开撤回纪律 → [01 · §4](01_skill_ope_judge_failure_and_thinking_budget_wall.md#4-the-hard-benchmark-thinking-budget-wall-hard-336--benchmark-construction-guardrails)
