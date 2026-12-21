# Agent Post-Training Notes / Agent 后训练研究笔记

> **Working Research Notes & Small-Scale Experiment Scratchpad (Unpolished Drafts) / 个人技术调研草稿与小型实验随笔库**
>
> This repository serves as a working research scratchpad for literature reading notes, small-scale controlled pilot diagnostics, failure postmortems, and post-training / visual-code Agent experiment logs shared with collaborators. Notes are candid working drafts rather than formal publications.
>
> 本仓库用于沉淀文献阅读、小规模受控实验诊断、失败复盘，以及与协作者共享的后训练 / 视觉代码 Agent 实验记录。内容是坦率的工作草稿，不是正式出版物。
>
> - **Clean, Tested Open-Source Packages**: [`agent-traj-factory`](https://github.com/ZhuojuLi/agent-traj-factory) · [`AgenticRL-Guide`](https://github.com/ZhuojuLi/AgenticRL-Guide) · [`agentic-3d-bench`](https://github.com/ZhuojuLi/agentic-3d-bench) · [`ppt-agent-harness`](https://github.com/ZhuojuLi/ppt-agent-harness) · [`vllm-quant-serving-bench`](https://github.com/ZhuojuLi/vllm-quant-serving-bench)
> - **Live Interactive HTML Handbooks (GitHub Pages)**: [`https://zhuojuli.github.io/agent-posttrain-notes/`](https://zhuojuli.github.io/agent-posttrain-notes/) ([`data-factory-metrics-handbook`](https://zhuojuli.github.io/agent-posttrain-notes/data-factory-metrics-handbook/) · [`post-training-params-handbook`](https://zhuojuli.github.io/agent-posttrain-notes/post-training-params-handbook/)) · **Engineering Home**: [`https://zhuojuli.github.io/`](https://zhuojuli.github.io/)

## 1. Five Thematic Post-Training Tracks / 五大核心研究专题

### Summary matrix / 专题总览矩阵

| Track / 专题 | Scope / 研究范围 | Flagship empirical takeaway / 旗舰实证要点 |
|---|---|---|
| [**01 · Trajectory Refinery & NLL Selection**](01-trajectory-refinery-and-nll/README.md)<br>轨迹精炼与 NLL 选择 | Multi-turn trace metrics, seven-stage SFT refinement, anti-overcleaning, long-horizon curation, correctness-gated NLL block weighting, and compressed CoT distillation.<br>多轮轨迹度量、七阶 SFT 精炼、防过度清洗、长程轨迹整理、正确性门控 NLL 分块调权与压缩 CoT 蒸馏。 | Route-A v2.2 cleaning, validation isolation, Arrow caching, and 900-source Prefill / Pass-2 measurements have empirical support; downstream NLL-weighting gains and final 10K/20K selection remain A/B work.<br>Route-A v2.2 清洗、验证集隔离、Arrow 缓存及 900 源 Prefill / Pass-2 指标已有实测；NLL 调权的下游净收益与 10K/20K 终选仍待 A/B。 |
| [**02 · Verifiable Sandbox Data Factories**](02-sandbox-data-factories/README.md)<br>可验证沙盒数据工厂 | Orthogonal capability bucketing, executable verifiers, closed-loop data synthesis, failure attribution, and zero-variance all-wrong recovery.<br>正交能力分桶、可执行验证器、闭环数据合成、失败归因与零方差全错题回收。 | Executable Python `assert` synthesis reports **+52.5 pt scaling headroom**; Arm A v2 uses neutral scientific-spec hints rather than raw-label rewriting. Headroom is not a claimed downstream model gain.<br>可执行 Python `assert` 合成报告 **+52.5 pt 扩展余量**；Arm A v2 使用中性科学规格提示而非直接改写答案标签。扩展余量不等于下游模型涨点。 |
| [**03 · Post-SFT RL, Verifiers & Red-Blue RSI**](03-post-sft-rl-and-verifiers/README.md)<br>Post-SFT 强化学习、防刷分裁判与红蓝 RSI | Verifiable RLVR, anti-hacking open-rubric judges, long-horizon visual-code RL, efficient low-rank RL, bounded RSI, and blue-team benchmark evolution.<br>可验证 RLVR、防刷分开放 Rubric 裁判、长程视觉代码 RL、低秩高效 RL、有界 RSI 与蓝队评测演进。 | Local 32-item observations, literature-reported gains, and proposed engineering combinations are kept separate; default recipes still require a 30-step Canary and 30–60-item closed-book Pilot.<br>本地 32 题观测、文献作者报告与工程组合建议严格分账；默认配方仍须通过 30 步 Canary 与 30–60 题闭卷 Pilot。 |
| [**04 · 3D, CAD & Visual-Code Agents**](04-3d-cad-and-visual-agents/README.md)<br>3D、CAD 与视觉代码 Agent | Code-driven 3D animation, parametric CadQuery, high-fidelity 2D agents, active render / geometry verification, surgical cleaning, and family-isolated evaluation.<br>代码驱动 3D 动画、参数化 CadQuery、高精 2D Agent、主动渲染 / 几何验证、外科式清洗与题族隔离评测。 | A same-supervision 9B comparison favors **256K Native + HCPF-Lite, inference Static YaRN 1.5×, full-parameter SFT** on multiple metrics; this remains single-seed, short-run evidence, not completed 27B validation.<br>同监督预算 9B 对照在多指标上支持 **256K Native + HCPF-Lite、推理 Static YaRN 1.5×、全参 SFT**；但仍是单种子、短训证据，不代表 27B 已完成验证。 |
| [**05 · Distributed Training & Serving**](05-distributed-training-and-serving/README.md)<br>分布式训练与服务 | Multi-node Hopper parallelism, packing, five-ledger SFT loss accounting, chunked cross-entropy, and 384K training / 256K serving adaptation.<br>多机 Hopper 并行、Packing、五本账 SFT 损失核算、分块交叉熵及 384K 训练 / 256K 服务适配。 | Revision 3 / Option 2 is this track’s frozen execution baseline; chunked cross-entropy removes the monolithic **22.7 GiB BF16-logit** allocation. Later 9B evidence in Track 04 must not be rewritten as completed 27B training.<br>Revision 3 / Option 2 是本专题冻结的执行基准；分块交叉熵消除单体 **22.7 GiB BF16 logits** 分配。专题 04 的后续 9B 证据不得倒写为 27B 全量训练已完成。 |
| [**Archive / 归档**](archive/README.md) | Forty-two arXiv primary deep-reads and early drafts, retained for provenance and falsification history.<br>保存 42 篇 arXiv 单篇深读与早期草稿，用于来源追溯和证伪历史。 | Archived parameters and conclusions are historical evidence, not defaults that can override later audits.<br>归档参数与结论属于历史证据，不能覆盖后续终审。 |

### 01 — Correctness before usefulness before learnability / 先正确，再有用，最后可学

- **[Verification & falsification Part III: LateStop bounds, Replay-KL failure, GDN 2×2 factorial & 3D pruning NO-GO](01-trajectory-refinery-and-nll/latestop-replay-kl-gdn-2x2-and-3d-pruning-falsification-20261221/README.md)**: Opus 5.5 × Astra 6.3 `C1–C12` closure (`1 CONFIRMED / 5 SCOPED / 5 FALSIFIED / 1 PLATFORM-BLOCKED`) backed by `Exp 4A–4D` — single-turn `LateStop-12K/6K` lifts all 5 arms (`+7.99` to `+12.40 pp`, erasing `F-lowLR`'s raw OOD lead so all 4 SFT arms converge to `80.98–81.77%`), 3-seed multi-turn testing exposes a `6/3,167` `qwen3_coder` `length→tool_calls` silent truncation hazard, `F-std` 2×2 factorial isolates exploratory `IFBench` coupling (`+7.00 pp, p=0.0126`) with no production net gain, zero-filter `xhigh` `Arm Replay-KL` fails via `70.65%` 24K-capped replay tokens (`T_80 75→53.75%`), and conservative verbatim 3D CoT pruning hits `NO-GO` (`10/20 = 50%` blind fidelity at `-15.5%` tokens).<br>Opus 5.5 × Astra 6.3 对 `C1–C12` 的终局闭环（`Exp 4A–4D`）：单轮 `LateStop-12K/6K` 让五臂全线提升 `+7.99` 至 `+12.40 pp`（抹平 `F-lowLR` 裸跑 OOD 领先、四 SFT 臂收束至 `80.98%–81.77%`）；3 种子多轮复测暴露 `6/3,167` 例 `qwen3_coder` `length→tool_calls` 静默参数截断；`F-std` 完整 `2×2` 析因证实局部 `IFBench` 耦合（`+7.00 pp`）但无生产净增益；零过滤 `xhigh` `Arm Replay-KL` 因 `70.65%` 回放 token 撞 `24K` 上限被证伪（`T_80` 跌至 `53.75%`）；超长 3D 保守原位剪枝因盲审保真仅 `10/20 (50%)` 裁决 `NO-GO`。
- **[Compression anti-forgetting Part II: 91.6% BF16 zero-diff, optimal stopping & 0.095% GDN control-gate resets](01-trajectory-refinery-and-nll/gdn-control-gates-bf16-sparsity-and-optimal-stopping-20261220/README.md)**: zero-retraining diagnostics and interventions on the 7 `Qwen3.8-27B` checkpoints show `LateStop-12K/6K` closes `86.7%` of `Arm C`'s OOD gap within the same budget, `F-lowLR` leaves `91.60%` of BF16 weights bit-identical (`cos=0.3964`), and resetting `0.095%` GDN control gates (`R2`) recovers `49.8%` of `Arm C`'s OOD gap (`0.9%` single-step KL) yet inverts on `F-std` until paired with `</think>` readout `R1`.<br>延续前篇 7 组 `Qwen3.8-27B` checkpoint 的零重训诊断与干预：预算感知 `LateStop-12K/6K` 在同预算内将 `Arm C` 相对同策略 `Base` 缺口缩小 `86.7%`，`F-lowLR` 有 `91.60%` BF16 参数逐比特未动，重置 `0.095%` GDN 控制门（`R2`）在 `Arm C` 上挽回 `49.8%` OOD 缺口（单步 KL 仅降 `0.9%`）却在 `F-std` 上反转，追加重置 `</think>` 输出行（`R1`）后回升。
- **[CoT rewriting, phase-aware weighting vs. low-LR uniform CE (27B 64K 6-arm SFT)](01-trajectory-refinery-and-nll/cot-rewrite-phase-weighting-vs-low-lr-sft-20261219/README.md)**: across self-rewriting, anchor-protected projection, cross-family compression (standard Agent vs. ultra-long 3D CoTs), and 6-arm `Qwen3.8-27B` 64K SFT, low-LR uniform CE (`6e-7`) led the Pareto frontier while selective phase-entropy weighting inverted via `E+V` CE amplification (`+74.1%`) and higher OOD truncation.<br>围绕学生自改写、锚定投影、跨家族压缩（普通 Agent 与小红书 3D 超长思考）及 `Qwen3.8-27B` 64K 六臂全参微调，低学习率均匀 CE（`6e-7`）位于帕累托前沿，阶段选择性熵加权因 `E+V` 放大（`+74.1%`）与截断升高出现反转。
- **[SFT refinery and NLL block weighting](01-trajectory-refinery-and-nll/agent-sft-refinery-and-nll-block-weighting-20261217/README.md)** and its **[dual-blind audit](01-trajectory-refinery-and-nll/agent-sft-refinery-and-nll-block-weighting-20261217/01_dual_blind_audit_and_tail_verification.md)**: Pass-2 weighting is gated by action correctness; NLL cannot replace tool receipts, environment verification, or process judgment.<br>Pass-2 调权以动作正确性为门控；NLL 不能替代工具回执、环境验证或过程裁判。
- **[Empirical NLL/PPL forensics](01-trajectory-refinery-and-nll/agent-trace-quality-metrics-and-selection-20261217/03_empirical_nll_ppl_forensics_and_compute.md)** and **[verification audit](01-trajectory-refinery-and-nll/agent-trace-quality-metrics-and-selection-20261217/04_verification_audit.md)**: model-intrinsic difficulty is evidence about learnability, not proof that a trajectory is useful or valid.<br>模型内生难度只刻画可学性，不证明轨迹有用或有效。
- **[Long-horizon trajectory curation](01-trajectory-refinery-and-nll/long-horizon-agent-trajectory-curation-20261215/README.md)** and **[compressed-CoT empirical audit](01-trajectory-refinery-and-nll/rl-compressed-telegraphic-cot-distillation-20261215/02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md)**: preserve causal state and audit compression rather than optimizing for prettier or shorter traces.<br>保留因果状态并审计压缩，而不是单纯追求更短、更漂亮的轨迹。

### 02 — Treat wrong answers as state-transition systems / 把错题视为状态转移系统

- **[Executable-assert scaling and acceptance](02-sandbox-data-factories/posttrain-closed-loop-and-3axis-taxonomy-20261210/03_exec_assert_4source_scaling_and_50pt_acceptance.md)**: the +52.5 pt result is synthesis headroom under its stated setup, not a promise of downstream improvement.<br>+52.5 pt 是既定设置下的合成扩展余量，不是下游收益承诺。
- **[Arm A vs. Arm B and four-layer hygiene results](02-sandbox-data-factories/all-wrong-problem-recovery-20261209/04_empirical_arm_a_vs_b_and_4layer_hygiene_results.md)**: all-wrong recovery begins with label / environment verification, independent attribution, student-reachability screening, and negative controls.<br>全错回收先验真标签与环境，再做独立归因、学生可达性筛选和负控。
- **[Benchmark and harness verification](02-sandbox-data-factories/agent-posttrain-data-and-eval-2026h2-20261212/01_benchmarks_and_harness_verification.md)**: correct answers, runnable programs, clean text, or task completion alone do not establish trainability.<br>答案正确、程序可跑、文本干净或任务完成，均不能单独推出轨迹可训。

### 03 — Optimization strength must not exceed verifier strength / 优化强度不得超过验证器强度

- **[Four-track deep dive](03-post-sft-rl-and-verifiers/post-sft-rl-four-tracks-deep-dive-20261217/README.md)** and **[execution roadmap](03-post-sft-rl-and-verifiers/post-sft-rl-four-tracks-deep-dive-20261217/06_post_sft_rl_execution_roadmap.md)**: connect RLVR, anti-hacking judges, long-horizon visual RL, and efficient small / mid-model RL behind explicit gradient-admission gates.<br>以显式梯度准入门连接 RLVR、防刷分裁判、长程视觉 RL 与小中模型高效 RL。
- **[Verification audit](03-post-sft-rl-and-verifiers/post-sft-rl-four-tracks-deep-dive-20261217/05_verification_audit.md)**: invalid infrastructure outcomes are excluded from gradients rather than converted into punitive rewards; training–inference numerical consistency precedes algorithm comparisons.<br>基础设施无效样本剥离梯度而非记负奖励；先保证训推数值一致，再比较算法。
- **[Frontier survey](03-post-sft-rl-and-verifiers/post-sft-rl-frontier-survey-20261217/README.md)** and **[blue-team meta-evaluation gates](03-post-sft-rl-and-verifiers/blue-team-benchmark-evolution-20261207/03_meta_eval_gates_and_irt_lifecycle.md)**: literature results such as TMin’s reported dead-group reduction from 32% to 10% and VGR-Searcher’s reported 66.2% → 68.9% remain author-reported evidence, not local guarantees.<br>TMin 死组率 32% → 10%、VGR-Searcher 66.2% → 68.9% 等结果属于文献作者报告，不是本地收益保证。

### 04 — Verify behavior by changing state and measuring causally / 通过改变状态与因果测量验证行为

- **[Controlled 9B loss-weight report](04-3d-cad-and-visual-agents/3d-animation-agent/reports/exp-9b-loss-weight-gpu38-20261129/REPORT.md)**: the later 256K Native recommendation is multi-metric Pareto evidence under a bounded 9B setup, with explicit single-seed, short-run, and cross-scale limits.<br>后续 256K Native 推荐来自有边界的 9B 多指标 Pareto 证据，并明确受单种子、短训和跨规模外推限制。
- **[3D trajectory quality and surgical cleaning](04-3d-cad-and-visual-agents/3d-sft-data-cleaning-agent-20261207/04_3d_trajectory_quality_metric_and_surgical_cleaning.md)**: the `data_v4_pbr` forensics explain why high static-QA scores can coexist with post-training regression.<br>`data_v4_pbr` 取证解释静态 QA 高分与训后退化为何能够并存。
- **[Evaluation system](04-3d-cad-and-visual-agents/3d-agent-evaluation-system-20261122/README.md)** and **[RealHard6 / 3D-to-2D blueprint](04-3d-cad-and-visual-agents/3d-animation-agent/docs/REALHARD6-AND-3D-TO-2D-CAD-BLUEPRINT-20261127.md)**: `Accepted@1` is a conjunction of delivery, reconstruction, semantics, non-target preservation, and readability; statistical generalization is by family, not by frame or token.<br>`Accepted@1` 要求交付、重建、语义、非目标保持与可读性共同成立；统计外推单位是题族，而非帧或 token。

### 05 — Fix semantics before optimizing throughput / 先固定语义，再优化吞吐

- **[SFT mix and loss accounting](05-distributed-training-and-serving/3d-agent-sft-mix-loss-20261123/README.md)**: records, input tokens, supervised positions, loss scale, and loss reduction are five different ledgers; every mixture ratio must declare its denominator.<br>记录数、输入 token、监督位置、损失权重与损失归约是五本不同的账；任何配比都必须声明分母。
- **[Packing and parallelism retrospective](05-distributed-training-and-serving/3d-agent-training-efficiency-packing-parallelism-20261124/README.md)**: the 16×H800 analysis ties packing and TP / PP / DP choices to update semantics, communication, and memory peaks rather than treating topology as a pure speed switch.<br>16×H800 复盘把 Packing 与 TP / PP / DP 选择同时绑定更新语义、通信和显存峰值，而非把拓扑当作纯加速开关。
- **[Revision 3 / Option 2](05-distributed-training-and-serving/xhs-384k-to-200k-data-adaptation-20261127/README.md)** and **[independent 4-model verdict](05-distributed-training-and-serving/xhs-384k-to-200k-data-adaptation-20261127/CLEANROOM-4MODEL-VERDICT-384K-TRAIN-256K-SERVE.md)**: this track preserves 384K unsplit Static YaRN 1.5× full-parameter SFT with unified 256K sandbox serving as its dated execution baseline.<br>本专题保留“384K 不切分 Static YaRN 1.5× 全参 SFT + 统一 256K 沙盒服务”作为其日期明确的执行基准。

## 2. Cross-Cutting Knowledge Indices, Interactive Handbooks & Companion Code / 跨专题知识索引、交互手册与配套代码

### Knowledge indices / 知识索引

- **[LESSONS.md](LESSONS.md)** — 19 distilled post-training and visual-code Agent engineering lessons.<br>19 条后训练与视觉代码 Agent 工程经验。
- **[PAPERS.md](PAPERS.md)** — **132 deduplicated arXiv papers**, including **42 full primary single-paper deep-reads**.<br>132 篇去重 arXiv 论文，其中 42 篇具有一手单篇完整深读。
- **[PROVENANCE.md](PROVENANCE.md)** — provenance and evidence-lineage entry point.<br>来源与证据血缘入口。
- **[catalog/papers.json](catalog/papers.json)** and **[catalog/import-manifest.json](catalog/import-manifest.json)** — structured paper catalog and import manifest.<br>结构化论文目录与导入清单。
- **Interactive handbooks / 交互手册**: [Data-Factory Metrics Handbook](https://zhuojuli.github.io/agent-posttrain-notes/data-factory-metrics-handbook/) · [Post-Training Params Handbook](https://zhuojuli.github.io/agent-posttrain-notes/post-training-params-handbook/) · [All GitHub Pages handbooks](https://zhuojuli.github.io/agent-posttrain-notes/).

### Research-to-code bridge / 研究专题到代码仓库的桥接

| Research track / 研究专题 | Tested open-source companion(s) / 已测试开源配套 | Practical bridge & handbook / 实践桥接与手册 |
|---|---|---|
| [01 · Trajectory refinery](01-trajectory-refinery-and-nll/README.md) | [`agent-traj-factory`](https://github.com/ZhuojuLi/agent-traj-factory) | Trajectory construction, refinement, and measurement; pair with the [Data-Factory Metrics Handbook](https://zhuojuli.github.io/agent-posttrain-notes/data-factory-metrics-handbook/).<br>轨迹构建、精炼与度量；配合数据工厂指标手册。 |
| [02 · Sandbox data factories](02-sandbox-data-factories/README.md) | [`agent-traj-factory`](https://github.com/ZhuojuLi/agent-traj-factory) | Verifiable data production and receipt gates; use the [metrics handbook](https://zhuojuli.github.io/agent-posttrain-notes/data-factory-metrics-handbook/) to keep denominators and evidence explicit.<br>可验证数据生产与回执门控；用指标手册显式固定分母和证据。 |
| [03 · Post-SFT RL & verifiers](03-post-sft-rl-and-verifiers/README.md) | [`AgenticRL-Guide`](https://github.com/ZhuojuLi/AgenticRL-Guide) | RL training guidance, reward-shaping audits, and statistical evaluation; pair with the [Post-Training Params Handbook](https://zhuojuli.github.io/agent-posttrain-notes/post-training-params-handbook/).<br>RL 训练指南、奖励塑形审计与统计评测；配合后训练参数手册。 |
| [04 · 3D / CAD / visual-code Agents](04-3d-cad-and-visual-agents/README.md) | [`agentic-3d-bench`](https://github.com/ZhuojuLi/agentic-3d-bench) · [`ppt-agent-harness`](https://github.com/ZhuojuLi/ppt-agent-harness) | Executable 3D / CAD and visual-code evaluation harnesses; navigate through the [interactive handbook site](https://zhuojuli.github.io/agent-posttrain-notes/).<br>可执行 3D / CAD 与视觉代码评测框架；经交互手册站点统一导航。 |
| [05 · Distributed training & serving](05-distributed-training-and-serving/README.md) | [`vllm-quant-serving-bench`](https://github.com/ZhuojuLi/vllm-quant-serving-bench) · [`AgenticRL-Guide`](https://github.com/ZhuojuLi/AgenticRL-Guide) | Quantized-serving benchmarks and training-system guidance; pair with the [parameter handbook](https://zhuojuli.github.io/agent-posttrain-notes/post-training-params-handbook/).<br>量化服务基准与训练系统指南；配合参数手册。 |

These are conceptual and engineering bridges, not claims that every working note has a one-to-one packaged implementation.<br>上述对应关系是方法与工程桥接，不表示每份工作草稿都有一一对应的封装实现。

## 3. Standalone Collaborative Experiment / 独立协作实验

**[`nsp-exp/`](nsp-exp/README.md)** is a standalone collaborative experiment with its own evidence trail, kept separate from the five thematic tracks so that rounds and outcomes can be audited without mixing them into track-level conclusions.<br>`nsp-exp/` 是带独立证据链的协作实验，与五大专题分开保存，便于审计各轮过程与结果，避免混入专题级结论。

- **[Experiment guide / 实验入口](nsp-exp/README.md)** — scope and navigation.<br>实验范围与导航。
- **[Results ledger / 结果账本](nsp-exp/RESULTS.md)** — consolidated experimental outcomes.<br>汇总实验结果。
- **[Round index / 轮次索引](nsp-exp/rounds/README.md)** — round-by-round experiment history.<br>逐轮实验历史。
- **[Collaboration guide / 协作说明](nsp-exp/COLLABORATION.md)** — collaboration entry point and working conventions.<br>协作入口与工作约定。

## 4. Repository Tree, Evidence Boundaries & License / 仓库结构、证据边界与许可证

### Repository tree / 仓库结构

```text
agent-posttrain-notes/
├── 01-trajectory-refinery-and-nll/       # Trajectory quality, refinery & NLL / 轨迹质量、精炼与 NLL
├── 02-sandbox-data-factories/            # Verifiable data closed loops / 可验证数据闭环
├── 03-post-sft-rl-and-verifiers/         # RL, judges & bounded RSI / 强化学习、裁判与有界 RSI
├── 04-3d-cad-and-visual-agents/          # 3D, CAD & visual-code Agents / 3D、CAD 与视觉代码 Agent
├── 05-distributed-training-and-serving/  # Long-context training & serving / 长上下文训练与服务
├── archive/                              # Deep-reads & early drafts / 单篇深读与早期草稿
├── nsp-exp/                              # Standalone collaborative experiment / 独立协作实验
├── catalog/
│   ├── papers.json
│   └── import-manifest.json
├── LESSONS.md
├── PAPERS.md
├── PROVENANCE.md
├── LICENSE
└── README.md
```

### Temporal and evidence boundaries / 时间与证据边界

- **Dated snapshots, not timeless claims / 日期快照而非永恒结论.** Directory dates identify report snapshots. Later audits supply the current fact base where explicitly stated; earlier reports remain useful for their contemporaneous measurements and falsification history and must not silently overwrite later corrections.<br>目录日期标识报告快照；明确发布的后续终审构成当前事实底座。早期报告保留当时测量与证伪历史，不得静默覆盖后续纠偏。
- **Four evidence classes stay separate / 四类证据严格分账.** Local measurements, controlled pilots, literature-author reports, and proposed engineering designs are not interchangeable. Small samples, single seeds, short runs, scaling headroom, and cross-model extrapolation do not establish general downstream gains.<br>本地实测、受控 Pilot、文献作者报告与工程方案不可互换。小样本、单种子、短训、扩展余量及跨模型外推均不能单独证明普遍下游收益。
- **Desensitized public working notes / 公开草稿脱敏边界.** This index uses repository-relative links and aggregate technical descriptions; absolute host paths, personal identifiers, and internal network addresses or ports are outside the public reproduction contract.<br>本索引使用仓库相对链接与聚合技术描述；绝对主机路径、个人身份标识及内部网络地址或端口不属于公开复现契约。

### License / 许可证

Distributed under **Apache-2.0**. See **[LICENSE](LICENSE)**.<br>本仓库采用 **Apache-2.0** 许可证，详见 **[LICENSE](LICENSE)**。
