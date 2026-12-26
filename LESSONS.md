# 经验导读

以下要点从已有笔记中提炼，每条链接回原始研究或实验报告。它们适用于项目已记录的设置，具体参数与数字以对应文档为准。

## 1. 交付验收要在干净环境重跑

原目录能打开页面，不足以证明交付物完整。HTML 可能仍依赖留在工作区的 bundle、资源或服务。验收离线单文件时，复制到空目录冷加载，检查外部请求，再核对画面与状态。

来源：[旧 dev 交付失败诊断](04-3d-cad-and-visual-agents/3d-animation-agent/reports/round2-line-a-eval-20261124-001/old-dev-failure-diagnosis.md)、[首版失败复盘](archive/early-drafts/3d-agent-round1-failure-retrospective-and-round2-audit-20261125/README.md)。

## 2. 可运行、机制正确与过程忠实分别验证（跨模态总则）

程序执行成功不能代替动画质量，同样**最终答案通过、文本卫生通过或工具返回成功均不能代替推理过程忠实**。运动轨迹、接触与支撑、视觉读数、工具因果观察与逻辑推导需要不同证据。技术规则、答案校验与过程/视觉判断分别报告，未检项记 `UNKNOWN`，并保留失败样本与各自分母。

来源：[动画方法综述](04-3d-cad-and-visual-agents/3d-animation-methods-and-technique-selection-20261121.md)、[评估体系](04-3d-cad-and-visual-agents/3d-agent-evaluation-system-20261122/README.md)、[Eval v3](04-3d-cad-and-visual-agents/3d-animation-agent/reports/eval-v3-devtest-v2-20261125-001/REPORT.md)。

## 3. 修复数据必须真的包含缺陷

标成 repair 的任务可能只是健康场景检查。造数要覆盖真实缺陷、局部编辑、健康对照和从零生成，记录修复前后的证据；健康对照同时教会模型什么时候应该停止修改。

来源：[数据构造复盘](04-3d-cad-and-visual-agents/3d-agent-data-construction-retrospective-20261123/README.md)、[造数手册](04-3d-cad-and-visual-agents/3d-animation-agent/docs/DATA-PLAYBOOK.md)。

## 4. 训练轨迹需要保留真实请求上下文

仅从终端输出重建轨迹会遗漏 system、工具 schema、图片、历史思考或压缩边界。采集、转写、训练模板和推理协议需要对齐；转换后还要检查实际 tokenizer 渲染与监督位置。

来源：[采集来源审计](04-3d-cad-and-visual-agents/3d-animation-agent/reports/harness-data-provenance-20261124-001/REPORT.md)、[数据转换报告](04-3d-cad-and-visual-agents/3d-animation-agent/reports/sft-conversion-20261123-001/REPORT.md)、[参数规范](04-3d-cad-and-visual-agents/3d-animation-agent/docs/STANDARD-PARAMS.md)。

## 5. 配比要看监督与更新，不能只数记录

短单轮和长多轮混合时，记录数、输入 token、有效监督位置、权重和 loss reduction 会给出不同的“占比”。先把这几本账算清，再看批量、裁剪、重复曝光和分轨验证，才能解释某类行为为什么没学到。

来源：[配比与监督权重](05-distributed-training-and-serving/3d-agent-sft-mix-loss-20261123/README.md)、[Packing 与并行效率](05-distributed-training-and-serving/3d-agent-training-efficiency-packing-parallelism-20261124/README.md)。

## 6. 把及时收尾纳入能力定义

有些失败发生在已经通过检查之后：模型继续截图、微调和重验，最后超时。采集需要明确完成条件、轮数预算与自然结束标记；训练数据也应包含验通后交付、健康场景不乱改的行为。

来源：[首版失败与 Round 2 审查](archive/early-drafts/3d-agent-round1-failure-retrospective-and-round2-audit-20261125/README.md)、[多轮 SFT 文献经验](01-trajectory-refinery-and-nll/agent-sft-lessons-and-data-recipes-20261125/README.md)。

## 7. 教师写得更精炼，不一定更适合学生

跨模型改写思考链可能改变文体与 token 分布。NLL 可以辅助诊断这种变化，但 NLL 下降本身不能证明任务能力改善或没有遗忘。最终仍需训练后在留出任务与通用能力上做对照。

来源：[CoT 压缩问题](04-3d-cad-and-visual-agents/3d-animation-agent/reports/student-cot-projection-exp-20261125-001/COT-PRUNE-OFFPOLICY-ISSUE.md)、[NLL / 投影实验](04-3d-cad-and-visual-agents/3d-animation-agent/reports/student-cot-projection-exp-20261125-001/REPORT.md)、[Finetuning with Sampling](archive/papers/arxiv-2610.02140/README.md)。

## 8. 越过单轮简单脚本天花板：面向多文件复杂工程与原生参数同构

强基座（如 `Qwen3.8-27B`）已具备可观的单轮短代码生成基线，继续堆砌单文件玩具题几乎不提升复杂工程与审美上限，甚至会干扰长程多轮工具习惯。高收益蒸馏应聚焦：多模块工程组织（前端 ES6 多文件 + 本地静态服务、CAD 参数+零件+装配分模块与 `STEP` 零干涉验证）、保留原生 `auto-compact` 分段与第一人称 `<think>`、对坏轮仅置二值 `"loss": False` 保留纠错闭环，并遵循“不传多余定制参数、训推工具面与默认档位原生同构”原则。

来源：[三轨顶级交付规格 v2.0](04-3d-cad-and-visual-agents/3d-animation-agent/docs/THREE-TRACK-DELIVERABLE-SPEC.md)、[2026 样本学习与 v2.0 分类树](04-3d-cad-and-visual-agents/cad-2d-sample-study-and-taxonomy-v2-20261126/README.md)、[全链路管线对齐联合审核](04-3d-cad-and-visual-agents/three-track-pipeline-alignment-audit-20261126/README.md)、[单轮 vs 长程多轮证据](04-3d-cad-and-visual-agents/3d-animation-agent/reports/oneshot-vs-longhorizon-3dcodefactory-20261126/REPORT.md)。

## 9. SFT 之后的强化学习：严禁多机制叠床架屋，走“单模型三轨等权 Repair-RL（≤64K）→ 全长 384K RFT 回灌”

1. **去杂糅数学红线（同一优势张量只留唯一 `PhyCAD HBA` 骨架）**：将 `GDPO`（多指标白化求和）、`GVPM max(A,0)`（单边截断破坏零均值）、`SRaR`（轮次偏置击穿保序）与 `HBA` 叠加会直接破坏 $\lambda_L > 2\lambda_w$ 严格跨层保序与组内零均值平衡！在线奖励只保留 **确定性四层 $L \in \{0,1,2,3\}$ + $L_3$ 层内居中秩 $\tilde{A}_i \in [-1, 1]$（含相对强参考帧单边退化扣分）**，token 级只做二值 `loss_mask` 绝不乘加篡改优势符号。
2. **`2×8 H800` 物理算力现实：短程 `Repair-RL` 破局，离线 `RFT` 写回 `384K` 长程能力**：在 16 卡集群上直接跑从零 `384K` 多图在线 RL 单步需 ~15 小时（物理不可行）；改为从 SFT 自身 `L1–L3` 中等瑕疵快照起步跑 `≤64K`、`≤12` 轮 `Repair-RL`（单步 `20–30 分钟`，5–6 天跑完 300 步），再用该检查点采全长 `384K` 轨迹经五维门控 + 双序 `Best-of-2` 做 1 epoch `RFT` 回灌，即可在单周周期内兼得精修深度与长程稳定性。
3. **三轨同模按题组归一化 + 轨内 Token 均值 `(1/3, 1/3, 1/3)` 等权合并**：组相对优势本就在同题 $G$ 条候选内部算，三轨绝不跨组混比；只需先在每轨内部按可训输出 token 总数做均值、再按 `(1/3, 1/3, 1/3)` 等权求和（配 `10–15%` 通用 SWE 回放 + `low-var KL` $\beta=0.01$），防止 3D 长轨迹吞没 CAD 短轨迹梯度；仅当某轨连续两次评测倒退 `>2 pp` 时才解锁单轨 LoRA + `OPD` 备选。

来源：[主审 × Claude Opus 5.5 联合去杂糅与终极收敛蓝图](03-post-sft-rl-and-verifiers/3d-agent-rl-opus-review-and-consolidation-20261127/README.md)、[Opus 5.5 独立审查报告](03-post-sft-rl-and-verifiers/3d-agent-rl-opus-review-and-consolidation-20261127/opus-review.md)、[SFT 后强化学习全景调研 v3.0](03-post-sft-rl-and-verifiers/3d-agent-post-sft-rl-survey-20261127/README.md)、[2026 同源 31 大踩坑避坑大全](03-post-sft-rl-and-verifiers/visual-3d-agent-rl-pitfalls-and-lab-lessons-20261127/README.md)。

## 10. 视觉与几何验证器铁律：先补 4 处脚本硬漏洞，在线异族判秩，本地 27B 仅作影子共谋监控

1. **开 RL 前必须封死现行检查器的 4 处可刷分漏洞**：① `verify_xhs_output.cjs` 须用 `page.clock.install()` 冻结自转时钟并仅截 `<canvas>` 测 `MAD`（防自转或弹 HTML 框骗过交互检查）；② `cad_inspect.py` 中 `BRepAlgoAPI_Common.IsDone()=False` 必须判为干涉失败（防造病态几何绕过零干涉检查），且在线先跑 `--no-render` 秒级短路；③ `check_2d_v2.mjs` 须补普通 HTML 文本重叠与剥离伪装 `overflow: hidden` 检查；④ `threejs_rubric_judge.py` 须对齐 `11-26` 小红书多文件 `http.server` 契约。
2. **防同源自我共谋（Self-Judge Collusion）**：静态相关性高（`r=0.838`）不代表抗得住几百步对抗性 RL，且本地自托管 `27B` 裁判在 `16×H800` 上会占走一半显卡。在线仅对 $L_3$ 幸存样本（约占 30%–50%）调用**异族模型（如 `kimi-k3.1-pro`）**输出带前置 `"reasoning"` 的 Rubric 分并**只取层内秩**；本地 `27B` 仅作离线影子裁判监控 `27B 分 − 异族分` 漂移（`>0.15` 立即熔断回滚），正反双序成对盲评专用于离线 `Best-of-2` 与留出终审。

来源：[LEGO-Anything](archive/papers/arxiv-2609.36380/README.md)、[3DCodeEdit](archive/papers/arxiv-2610.38231/README.md)、[ManimCode](archive/papers/arxiv-2611.08294/README.md)、[AeSlides](archive/papers/arxiv-2604.22840/README.md)、[RULER](archive/papers/arxiv-2609.25270/README.md)、[InterWebCoder](archive/papers/arxiv-2610.28610/README.md)、[Anthropic 生产黑客复盘](archive/papers/arxiv-2511.18397/README.md)。

## 11. （历史过渡方案，已被第 12 条 Option 2 替代）原生 `256K` `HCPF-Lite@256K` 探索与 1 行分块 CE 补丁

> 注：本条记录的 `HCPF-Lite@256K` 切分与关闭 YaRN 策略已于 2026-11-27 晚被 4 模型独立裁决（第 12 条 **Revision 3 / Option 2**）正式废止并归档至 `archive/`；其中 **全参分块 CE `16384` + FP32 `main_grad` 省下 `22.7 GiB` 显存** 的实测机制继续沿用。

1. **拒绝非标 `200K` 中间数，确认原生 `256K`（`262,144`）为合理线上沙盒基准**。
2. **1 行修复全参分块 CE 释放 `22.7 GiB` 显存**：移除 `gdn_v3_plugin.py:213` 对 `output_layer.weight.requires_grad` 的拦截并保持 `PREC_AWARE=false`（FP32 `main_grad` 精确原地累加），在 `32×H100` 上直接解锁 `384K` 完整序列全参训练（含 `freeze_vit=false, freeze_aligner=false`）。

来源：[Rev 1/2 历史方案归档说明](05-distributed-training-and-serving/xhs-384k-to-200k-data-adaptation-20261127/archive/README.md)、[历史 Rev 2 联合审定原文](05-distributed-training-and-serving/xhs-384k-to-200k-data-adaptation-20261127/archive/joint-consolidation.md)、[A100 分块 CE 实测 JSON](05-distributed-training-and-serving/xhs-384k-to-200k-data-adaptation-20261127/archive/a100-experiments/exp1_gpu1_verified_results.json)。

## 12. Revision 3 / Option 2 终局定案：全链路 `Static YaRN 1.5×` 不切分硬训 `384K` + `256K` 统一沙盒，以及 `realhard6` 反作弊尸检（2026-11-28 唯一真值）

1. **Train Long (`384K` Unsplit), Synthesize & Serve Short (`256K` Sandbox)**：4 模型独立无尘室裁决与 `32×H100` 实测（`start-full-32g-s3-v1` Step 1 `peak_alloc=61.97 GiB / peak_reserved=73.48 GiB, loss=1.0625`）证实：`Qwen3.8-27B` 仅 `6.25%` 维度使用 RoPE，开启 **`Static YaRN 1.5×`**（`max_position_embeddings=393216, factor=1.5, original_max_position_embeddings=262144`）全参 SFT 后在 `≤256K` 残余误差 `<0.5%`，且彻底消灭 `HCPF-Lite` 切分造成的 `200K–384K` Off-Policy 因果泄漏。**全链路（Stage 1–4 与 `vLLM --max-model-len 327680`）严格锁定同一套 `Static YaRN 1.5×` `config.json`**；全新造数、评测与线上沙盒统一锁定 `256K (262,144)` + `auto-compact=208000 (80%)` + `max_output=32768` + `MAX_TOOL_RESULT_TOKENS=16384`，且压缩提示词严禁写死 `/384K` 或 `/256K` 分母。
2. **封堵 `ms-swift 4.5.2` 双暗坑与统一 7 通道 PyArrow Schema**：写入自定义 `loss_scale` 会静默绕过 `IgnoreEmptyThinkLossScale`，必须把空 `<think>` 拆分为 `{"loss": False, "loss_scale": 0.0}` + 正文 `{"loss": True, "loss_scale": w_ch}`；`validation.jsonl` 强制 `loss_scale=1.0` 确保分轨 `val_loss` 无偏；全轨统一为无顶层 `tools` 键的 7 通道 Schema（`--is_binary_loss_scale false`，`[8, 20, 20, 16]` 层切分 + 2D `(tok<=393216, img<=80)` 守卫）。

## 13. 2026-11-29 24 小时三大实证修订：`256K+HCPF-Lite` 全参反杀 `384K`、零增量包 10% 通用防遗忘、以及 `core20` 超时根因证伪

1. **`256K Native + HCPF-Lite` 训练 + 推理期零样本 `Static YaRN 1.5×` 在同监督预算下全线击败直接 `384K` 训练**：在完全匹配 `40.8M` 监督 token 下，`exp1b_lora256` 比 `exp1a_lora384` 快 `22.4%`、吞吐高 `+52.6%`、峰值激活显存低 `20.25 GiB`，且统一挂载 `Static YaRN 1.5×` 评测 `val_384k`（`2.53M` token）时在 `≤256K`（`1.2743` vs `1.2826`）与 **`>256K`（`1.2916` vs `1.2996`）** 均更优，沙盒首达 `L1=2/4`（vs `0/4`）。
2. **Hybrid GDN（75% GatedDeltaNet）模型绝不用 LoRA 替代全参**：`256K` 全参 SFT（`optimizer_cpu_offload=true`）仅比同长度 LoRA 慢 `7.8%`（仍比 `384K` LoRA 快 `16.4%`），但因能更新 `A_log / dt_bias / conv1d` 等线性递归核心状态，验证集 NLL 降幅多出 **`+40%`**（`1.2325` vs `1.2882`），`>256K` 动作 token 降幅近翻倍（`0.3368` vs `0.3586`），且显著抑制沙盒无止境 bash 循环。
3. **只看通用 NLL 会漏检“隐蔽行为遗忘”；`10%` 五域通用塞尾隙 packing 零增量包救回（但必须卡死 `coding` 源 `<think>` 长度）**：3 组 `0%` 通用模型通用 NLL 均低于基线，但 40 题 Live 生成全线暴跌（`agent_swe_tool` 全部塌缩至 `0/8`）。将 `10%` 五域通用塞进 `256K` 尾隙（`533` pack 零增量，`GatedDeltaNet` 已静态验明透传 `cu_seqlens` 严格跨文档隔离），保留 `99.6%` 3D NLL 收益（`1.2332` vs `1.2325`）并将 Live 通用拉升至 **`77.5%`**（`agent_swe_tool 100%`、`math_stem 100%`、`general_qa 95%`）。同时抓出 `coding` 锚点源平均 `<think>` 高达 `37,462` 字符导致截断的暗坑——27B 生产必须对 `coding`/`structured_json` 锚点 `<think>` 设 `≤2K` token 上限。
4. **Frontier v3.0 瓶颈在教师良率而非 27B 消化能力；`reasoning_effort=medium` 无法治愈 `core20` 超时**：27B Base 看 Frontier v3.0 黄金代码 NLL 仅 `0.4118`（`gt10=0.14%`），但 `kimi-k3.1-pro` Best-of-2 良率仅 `25%`（~$220–260/pass）且暴露 `cad_inspect.py` 2 处误报；健康 Chromium 沙盒复测证实 `27b_med` 虽恢复 `6.8` 次读渲染图/题与 `L2=2/4, L3+=1/4`，仍 `4/4` 撞 `2400s` 超时（单轮 `<think>` 高达 `100K` 字符），必须加 `--max-turns` 与显式收尾预算。

来源：[24 小时三大核心决策验证报告（2026-11-29）](04-3d-cad-and-visual-agents/3d-animation-agent/reports/exp-24h-20261129/REPORT.md)、[9B Loss 加权 Mini-A/B 报告](04-3d-cad-and-visual-agents/3d-animation-agent/reports/exp-9b-loss-weight-gpu38-20261129/REPORT.md)。
3. **`realhard6` 尸检与反作弊硬检教训**：纯肉眼看着色渲染图与静态零干涉无法阻止“透视分裂”（`xhs_anchor_agate_2d`）、“静态死壳假机构”（`xhs_anchor_press_cad`）与“文本喂饭公式题”（`hell6`）。真正能拉升 `Qwen3.8-27B` 跨越 `Qwen3.8-Max` 的高难轨迹，必须依赖 **CAD 解析内省（`BRepAdaptor_Surface` + `HLRBRep_Algo` 红线叠图 + `!common.IsDone()` 硬拦截 + 多相位/变参 `--probe`）** 与 **2D 统一相机投影（`projection25d.js` + `overlay_diff_2d.mjs` + `check_2d_v3.mjs` 去作弊后门 + 非 HUD 运动门禁）**。

来源：[4 模型无尘室独立裁决（Option 2）](05-distributed-training-and-serving/xhs-384k-to-200k-data-adaptation-20261127/CLEANROOM-4MODEL-VERDICT-384K-TRAIN-256K-SERVE.md)、[Option 2 CAD/2D 与混训配比总蓝图](05-distributed-training-and-serving/xhs-384k-to-200k-data-adaptation-20261127/OPTION2-CAD-2D-DATA-EVAL-MIX-MASTER-PLAN.md)、[`realhard6` 尸检与跨轨总方案档案](04-3d-cad-and-visual-agents/3d-animation-agent/docs/REALHARD6-AND-3D-TO-2D-CAD-BLUEPRINT-20261127.md)、[全工作区版本差异与改动对照清单](04-3d-cad-and-visual-agents/3d-animation-agent/docs/OPTION2-VERSION-DIFF-AND-CHANGE-CHECKLIST.md)。

## 14. 2026-12-10 跨领域后训练数据闭环实证铁律：三轴多标签零漂移分桶、四层剥卡门禁、二维分桶 PPL 与 `+52.5pt` 四源扩量

1. **跨榜归因必须用“独立并行多标签 + 三轴正交坐标”替代单选细类瀑布流**：单选分类在 `>50%` 多错因共存题上颠倒顺序即产生 `29.9pp–50pp` 漂移（`arXiv:2611.13140`）；改用 `C1..C6` 独立原子能力 × `学科/模态` × `M1..M4` 失效机制后，`960` 题实测顺序漂移恒为 **`0.00pp`**，且自动剥离 `M4` 疑似脏题不进合成线。
2. **双错题严禁喂答案补写 CoT（`Raw-Label` 盲检泄密率 `80%`），且 `Arm A v2` 剥离规格后必过四层 4-gram 零痕迹门禁**：仅拦“提示”二字仍会漏过 `27.6%` 的被剥离规格 4-gram 复述与 `"provided text in the prompt"` 归因幻觉；同时严禁在无 `<think>` 上下文时对裸短答案按 PPL 降权（`99,631` 条实测 `Spearman = -0.7071` 长度混淆，误伤 `95.2%` `\boxed{}` 简答题）。
3. **代码判分必须模块命名空间隔离（`__name__ = 'candidate_solution'`），扩至万级必须四源异构 + `20:55:25` 难度金字塔**：`5,479` 条科学代码包经独立验收确立黄金标尺（`Qwen3.8-Next 34.5%` vs `Kimi-3.1 85.0%` / `DeepSeek 87.0%`，`+52.5pt` 净空间，`0/500` 扰动负控误放）；`[MULTI_ASSERT_DIAG]` 全断言收集将两轮沙盒自修产率从 `57.2%` 提至 `66.8%–69.9%`，四源扩量强制题干 Embedding `<=0.85` 与归一化 AST `<=0.80`。

来源：[跨领域后训练数据闭环与三轴分桶档案](02-sandbox-data-factories/posttrain-closed-loop-and-3axis-taxonomy-20261210/README.md)、[双错题 30 题受控 A/B 实测结果](02-sandbox-data-factories/all-wrong-problem-recovery-20261209/04_empirical_arm_a_vs_b_and_4layer_hygiene_results.md)。

## 15. 2026-12-12 从单轮升级至 Agent 后训练与四维 RSI 铁律：低税冷启动、抗作弊状态沙盒、四维解耦与商用协议红线

1. **Agent 评测冷启动先按“基础设施税”分层，严防非确定性裁判盲区**：优先以 `Terminal-Bench 4.1`（66 题确定性容器）+ `tau2/tau3-Banking`（免 Docker 纯 Python `pass^k`）+ `JobBench`（2 vCPU/2 GB 轻容器）配合 `Harbor + EvalScope`（辅 `Inspect AI/OptStop` 控冗长成本）冷启动，把 KVM 重资产推迟至后期；同时切记 `JobBench` 采用 `grok-4.3` LLM-as-a-Judge 而非程序化测试，必须锁裁判版本、配 `<1%` 负对照与 `Commit-Before-Inspect` 门禁。
2. **多轮 Agent 造数与 MoE+QSA RL 防坍缩组合**：纯验证器 RL 会剧烈放大容器 Reward Hacking（`TMin`），必须串联 `HVTB` 蜜罐 + `Truthgate` 宿主机纯净重跑 + `5` 臂负对照；治理 `Qwen3.8-Flash-Next`（`~148k` 冗长）优先零在线 RL 层（轨迹级 `Stop-DPO + AC-DPO + SRFT 坏轮掩码 + Muted Distillation`，守住 `2607.09786` CoT 可监控性红线），进入稀疏 MoE+QSA 长程 RL 必须齐备 `TITO + R³ + 冻结确定性 topk + IcePop + CompactionRL 全局 1/|M| 归一化`；`SUP` 账本严禁混入 `role="tool"` 观测正文。
3. **四维 RSI 解耦（Serving $\perp$ Infra/Algorithm $\perp$ Frozen-Model Harness $\perp$ Model-Weight Data/RL）与商用协议硬红线**：演进 Harness 时锁定模型权重、评测数据/权重时锁定 Harness SHA（`Alternating Freeze`，避开 `2609.09134` 拟合争抢与 `CoEvo-RSI` 脑体失配），以 `RRSI`（Apache-2.0）重复基线噪声地板 $\delta$ + Cost Rule + `k=4` `P/C/N` 对比归因和 3 级 Serve-Cascade（静态 $\to$ 16 探针 `max|Δlogp|` 无损 $\to$ 256K 零崩溃）为首批零算力门禁；严格隔离非商用/强传染红灯池（`GAIR/OpenSWE` AGPL-3.0、`ModularRSI`/`APIGen-MT-5k` CC BY-NC、`HyperAgents`/`Vision2Web`/`SWE-CoWork` CC BY-NC-SA、`Toolathlon-Trajectories` 禁训）。

来源：[2026-H2 Agent 评测、多轮数据合成与四维 RSI 总纲](02-sandbox-data-factories/agent-posttrain-data-and-eval-2026h2-20261212/README.md)、[01 · 基准核验](02-sandbox-data-factories/agent-posttrain-data-and-eval-2026h2-20261212/01_benchmarks_and_harness_verification.md)、[02 · Coding/Terminal 数据](02-sandbox-data-factories/agent-posttrain-data-and-eval-2026h2-20261212/02_coding_terminal_agent_data_2026h2.md)、[03 · Tool/Office 数据](02-sandbox-data-factories/agent-posttrain-data-and-eval-2026h2-20261212/03_tool_policy_and_work_agent_data_2026h2.md)、[04 · 推理基建 RSI](02-sandbox-data-factories/agent-posttrain-data-and-eval-2026h2-20261212/04_redrsi_serve_and_infra_rsi_2026h2.md)、[05 · Harness/共进化 RSI](02-sandbox-data-factories/agent-posttrain-data-and-eval-2026h2-20261212/05_harness_rsi_rrsi_modularrsi_2026h2.md)。

## 16. 2026-12-14 Agent 数据分桶防过拟合铁律：`E1–E4` 环境归属与 `A1–A5` 原子能力正交解耦

1. **严禁拿具体软件症状当能力桶**：把“跨群聊/邮件改口”、“写进 `/tmp`”或“表头错行”直接当造数分桶会导致严重的单榜过拟合；大厂（Anthropic / OpenAI / DeepMind / DeepSeek-V3.2 / NVIDIA Nemotron / OpenThoughts-Agent）在 2026 H2 普遍采用**四轴正交分桶**：**横轴 `E1–E4` 环境范式**（代码终端 / 有状态多工具 / 多轮用户规则 / 深度检索与长程交付）管 Benchmark 归属，**纵轴 `A1–A5` 通用原子能力**（主动探索 / 多源约束冲突 / 有状态精准落地 / 自验证与恢复 / 视界并发与预算）管跨榜归因与跨载体造数。
2. **定量归因必须做独立多标签且防机械通胀**：统计写入行为时须剔除只读 `POST /query`、`POST /search`，禁止在零写入停摆题上机械叠加约束错因；440 题多环境实测与 27 题净差距池证实 `A1 (92.6%) × A5 (77.8%) × A4 (70.4%)` 为核心跨环境共现短板，而沙盒防作弊（拦下联网下包与翻宿主机盘抄 `jinja2`）及 0-Echo 防提示词回声（12/12 引导轨迹引用元标签）必须单列为工程门禁，绝不混入模型原子能力桶。

来源：[2026-H2 大厂 Agent 数据分桶标准与四轴分类学总纲](02-sandbox-data-factories/agent-data-bucketing-and-atomic-taxonomy-20261214/README.md)、[01 · 大厂分桶全景调研](02-sandbox-data-factories/agent-data-bucketing-and-atomic-taxonomy-20261214/01_frontier_labs_agent_bucketing_2026h2.md)、[02 · `E1–E4 × A1–A5` 规范与 440 题实测映射](02-sandbox-data-factories/agent-data-bucketing-and-atomic-taxonomy-20261214/02_orthogonal_4axis_agent_taxonomy_and_empirical_mapping.md)。

## 17. 2026-12-14 跨模态迁移排毒与红队代码加固铁律：验证器范围边界、九维过程资格与反过拟合门禁

1. **验证器通过只证明其覆盖性质，严禁把可执行代码捷径简化为通用的 `passed=True`**：从可执行科学代码迁往离散小答案空间的多模态视觉推理时，闭卷 `Pass@7/8` 拒绝采样叠加“选最短通过轨迹”与 `strict-ZPD` 难度加权，会系统性放大合成题元博弈（`44.7%`）、盲猜放弃（`54.9%`）、越界像素坐标幻觉（`54.0%`）与“逻辑错误但答案撞对”（36 题风险分层看图深审仅 `3/36` 原样 KEEP，`Wave2` 拒收率 `68.8%` vs `Wave1` `25.0%`）。
2. **文本卫生、难度分层、渲染真值与训练资格彻底解耦**：4 层文本清洗仅签发 `hygiene_pass` 且永久保留 `guided` 来源；sidecar 强制维护九维正交资格（`answer_pass / hygiene_pass / provenance_verified / observation_verified / reasoning_verified / shortcut_reviewed / normal_stop / sft_eligible / dpo_eligible`，未检记 `UNKNOWN`）；`Stop-DPO` 严禁把缺失 `finish_reason` 或未验过程的短轨迹当 `chosen`；所有验收凭据（盲检/去污/负控）必须绑定当前内容 SHA-256 哈希，且格式示例禁止出现具体答案值（改用抽象类型占位符）。
3. **文档改完且原有单测全绿 ≠ 代码准入安全（Round 2 红队复审教训）**：首轮整改后 `15/15` 自检与 `25/25` 单测全绿，仍被红队探针击穿 3 个 P0 代码绕过（无验证器时 `bool(ct.strip())` 默认放行非空错答、资格账本与严格导出脱钩、仅凭长度比循环认证 DPO `rejected_attributed`）；完成三态答案验真、证据优先排序、独立归因与严格三字段导出加固后，再经逐行复审剔除单样本过拟合正则（诚实守住 `15/16` REJECT / `0/3` KEEP，不靠脆正则凑 `100%`）并修复过滤后账面守恒，终达 `32/32` 单测全绿，同时继续冻结历史多模态包。
4. **防止向多轮 Agent 数据迁移时重踩同源陷阱**：终态测试过不代表中间工具观察真实；删纠错提示后须做逐轮信息因果性校验；最短成功轨迹不能跳过必要检查；分列首轮通过、多次通过与 `pass^k` 独立重放稳定性，并对学生成功池同步做分层随机过程盲审。

来源：[从可执行科学代码向多模态视觉与 Agent 迁移的后训练数据复盘（2026-12-14）](02-sandbox-data-factories/scicode-to-multimodal-transfer-retrospective-20261214/README.md)。

## 18. 2026-12-15 长程 Agent 轨迹清洗、步级错误掩码与压缩拆段铁律

1. **原始日志 ≠ 模型真实输入，且终态过关会漏掉近半过程坏轨**：现代 Agent 运行时（Claude Code / Codex / Antigravity 等）会后台自动压缩或裁剪历史（`Roller 2611.40591`），前缀折叠必须在 API 真实请求-响应层校验；仅靠终态验证召回仅 `50.6%`（`TraceGate 2612.08011`），通关补丁平均仍含 `11%` 非必要修改且 `89%` 改变行为（`DRA 2611.34875`），需叠加上下文外快照分叉、零裁判 `TQS` 结构打分、双通道（`reasoning_content + tool_calls`）防作弊与 `DataOrchestra` 干净轨 `Untouch` 纪律。
2. **报错重试绝不“全留”也不“全删”，必须按报错性质分流 + 步级 Loss Mask / DAG 剪枝**：连续 `>=3` 次雷同报错死循环与基建超时整条丢弃，复现 Bug/跑单测等验证性报错保留且不 Mask，偶发非预期工具错+自纠错保留上下文并仅将错步 `assistant` 置 `label=-100`（`SWE-Lego >+2pp`、`SRFT +3.7%`）；进阶可用轮次依赖 DAG 剪枝（`2609.18417` 省 `~40%` 轮 / `~48%` tok 反涨 `+1.7pp`），缺思考链轮次禁算梯度且逆补 CoT 必须隐藏下一步参数防事后剧透（`2612.02919`）。
3. **超长上下文严禁暴力切尾，Compaction 拆段必做全局 Token 归一化与根规则重注入**：环境观测占约 `84%` token（`The Complexity Trap 2508.21433`），优先按「单条工具留头尾/意图抽取 → Observation Masking / `clear_tool_uses` → 真实线上 Compaction 断点拆样本 → 极长尾丢弃 + 轮数课程」逐级消化；拆段训练必须用全局可训 Token 归一化 `1/|M|`（避开 `CompactionRL 2607.05378` 段均摊 `-6.4pp` 坍缩）+ Packing + 压缩后头部重注入核心规则（OpenAI Codex 教训），并守住跨轮 `<think>` 训推一致与 `2607.09786` CoT 可监控性红线。

来源：[长程 Agent 原始轨迹后训练数据处理：2026 H2 前沿研究与大厂工程实践总纲（2026-12-15）](01-trajectory-refinery-and-nll/long-horizon-agent-trajectory-curation-20261215/README.md)、[01 · 2026 H2 核心论文深拆](01-trajectory-refinery-and-nll/long-horizon-agent-trajectory-curation-20261215/01_2026h2_papers_trajectory_curation_masking_compaction.md)、[02 · 国内外前沿大厂实践对标](01-trajectory-refinery-and-nll/long-horizon-agent-trajectory-curation-20261215/02_frontier_labs_agent_context_and_data_practices.md)。

## 19. 2026-12-21 多轮 Agent SFT、推理停时与 CoT 剪枝终局验证铁律（Part I–III 闭环）

1. **单轮 `LateStop-12K/6K` 抹平低 LR 裸跑 OOD 领先，但多轮严禁两阶段 HTTP 代理**：预算感知 `LateStop-12K/6K`（`~75%` 预算闭合 `</think>`）在全部 5 个 27B 臂上稳定提升 `+7.99` 至 `+12.40 pp`（`GPQA S2-NN` 三 SFT 臂字面 `0` 翻转；全 4 基准真实干预胜负比 `11.5:1`，约 `0.77%` 提前停退化；严禁全程固定 `logit_bias`），使四个 SFT 臂收束至 `80.98%–81.77%`，综合 Agent 训练默认回归干净数据 + 均匀 CE（`F-std 2e-6` 与 `F-lowLR 6e-7` 按业务取舍并存）。但 3 种子 `960` 任务次多轮复测暴露了 **`6/3,167` 例 vLLM `qwen3_coder` 解析器将 `length` 静默改写为 `tool_calls`** 放出残缺 JSON 参数（`3/6` 失败）的致命隐患——多轮停时必须用引擎内 `</think>` 感知 token 级 `LogitsProcessor`，且所有 Agent 网关须立刻加装「执行前严格逐任务 JSON Schema 拦截」与「引擎原生 `finish_reason`/token 计数透传」。
2. **无偏采样 ≠ 健康训练目标，且单步 KL / 块级 NLL 抓不住长程与跨轮退化**：零过滤 `T=1.0, top_p=1.0` 采样高难度通用池做 `Arm Replay-KL`（`18.22%` 监督 token，峰值显存 `71.92 GiB`）时，`45.6%` 撞上 `24,576` 上限的样本在按 token 计损下膨胀为 **`70.65%`** 回放梯度，直接把 `T_80` 从 `75.00%` 打至 `53.75%`（`step_cap 8→20`）——回放审计必须按 **token 占比**（而非样本条数）并绑定 `T_80` 门禁。同时 `F-std` 完整 `2×2` 权重重置虽证实 `IFBench` 局部非加性耦合（`+7.00 pp, p=0.0126`），但无生产净增益（`O +0.55 pp p=0.626`, `T 70%<75%`），严禁将事后重置直接上生产。
3. **超长交互式 3D CoT 默认保留原始轨迹（`NO-GO`）**：即使退到零改写、逐句原位删除（`N=20`，`10` Blender + `10` Three.js），自然压缩比仅 `-15.5%`（`r_tok = 0.8448`，推翻 `0.45–0.65×` 设想），独立盲审 5 大不变量保真仍仅 **`10/20 (50.0%)`**（`Three.js 2/10` vs `Blender 8/10, p=0.023`），且全部 `10/10` 盲审失败样本穿透了本轮 `ACTION_PASS (20/20)` 与防稀释 `256`-token 分块 `max ΔA_hunk <= 0.08 (0/380)`——因为丢失的规划参数在后续轮次才被消费。

来源：[Part I · 改写/加权 vs 低 LR 均匀 CE](01-trajectory-refinery-and-nll/cot-rewrite-phase-weighting-vs-low-lr-sft-20261219/README.md)、[Part II · 压缩防遗忘数学与 GDN 门控重置](01-trajectory-refinery-and-nll/gdn-control-gates-bf16-sparsity-and-optimal-stopping-20261220/README.md)、[Part III · Exp 4A–4D 终局验证与证伪](01-trajectory-refinery-and-nll/latestop-replay-kl-gdn-2x2-and-3d-pruning-falsification-20261221/README.md)。

## 20. 2026-12-25 跨轮延迟信息损失（DCIL）离线门控、聊天模板思考档位校准与双视觉冻结铁律

1. **跨轮 CoT 剪枝不能只看同轮动作 NLL，必须用 Think-Masked Lookahead（$S_{\mathrm{LA}}^{\neg\mathrm{th}}$）与 QuickXplain-IPGR 拦截延迟条件信息损失（DCIL）**：多轮 Agent 思考中约半数关键规划在后续轮次才被消费，且未来轮 `<think>` 会复述掩盖缺失，必须遮蔽未来思考算前瞻动作 NLL 退化；在反单调冗余交互下 QuickXplain-IPGR 恢复极小充分集达 **`25/25`**（LOO 仅 `16/25, p=0.00391`），经 `cal30_extra`（`θ=3.7726`）双 `test120` 样本外保形校准守住风险上界（`M5 ≤ 5%`, `M4 ≤ 10%`），在 AppWorld `40×6×3=720` SQLite SFT 评测中保持 `Pass@1` 等价（`60.83% vs 60.83%`）并降低可解子集 `-26.19%` 重复回读（`p=0.0146`）——该机制严格定位于离线 SFT 轨迹审计与压缩准入，不冒充在线推理涨点器。
2. **CoT 控长优先走原生聊天模板默认档位校准 + 分档在策略采样 + `40%` 监督 token 深思考回放**：将未显式指定 `reasoning_effort` 时的默认渲染从 `xhigh` 切至 `medium`（零重训）即可在通用集实现输出 token **`-25.8%`**、延迟 **`-19%`**、净胜率 **`+6.0%`**；训练侧按任务分档（视觉代码执行用 `low`、通用推理用 `4500/5000/8192` 随机 `medium` 预算并保留 `40%` 监督 token 的 `xhigh` 深思考锚点），严格避开 3 条已证伪捷径（异源短脚本致代码正文坍缩 `-58%`、23-token 假 `<think>` 配 `tw=0` 致 `-14.17pp`、低通过率预算 RLVR 早发散）以及自定义 `w_R` 被静默覆盖引发的 `</think>` 梯度权重 **`11–60×` 膨胀陷阱**。
3. **无百万级自然图像 VL 护栏回放时，`freeze_vit=True + freeze_aligner=True` 是长程视觉代码 SFT 的强制默认底线**：跨范式红队审计表明，在合成渲染截图主导的 Agent SFT 中解冻 `aligner` 且无独立 `aligner_lr`/零权重衰减与自然图回放会导致多模态感知漂移；同时必须严格区分 `PASS_CLEAN` 13-gram 去污与标签真值（抽检无争议像素真值率仅 `66.7%`），禁止把 `normal_stop=False` 的截断切片硬编码为 `sft_eligible=True`。

来源：[Think-Masked Lookahead 与 DCIL 执行总览](01-trajectory-refinery-and-nll/lookahead-nll-gate-and-dcil-20261222/README.md)、[01 · DCIL、$S_{\mathrm{LA}}^{\neg\mathrm{th}}$ 与 QuickXplain-IPGR 完整论证](01-trajectory-refinery-and-nll/lookahead-nll-gate-and-dcil-20261222/01_dcil_think_masked_lookahead_and_ipgr.md)、[27B 模板控长校准与双视觉冻结跨范式红队审计](01-trajectory-refinery-and-nll/cot-length-template-and-dual-freeze-sft-20261225/README.md)。

## 21. 2026-12-26 三平面数据飞轮、第一性原理外环裁剪与 11 条基座后训练原则长程视觉适配铁律

1. **三平面物理解耦与半自动双人工阀门，严禁把确定性验证委托给 LLM-CLI 包装器退出码**：开源 Agent 语料（如 `Nex-N3` `352,652` 行 / `23,643` 多轮轨迹）入库一律初始置 `sft_eligible=UNKNOWN` 并核查许可证传染性；数据飞轮按 `Data / Control / Factory Plane` 与 `N01–N37` 矩阵隔离。实测把 `--verify "pytest -q"` 交给 LLM CLI 包装器时，即便底层 `5 FAILED`，CLI 仍因正常输出总结而返回 **`rc=0` (`succeeded=True`)** 制造假绿灯——状态机门禁必须由 Python `subprocess.run(["bash", "-lc", cmd])` 直判退出码，并保留 `APPROVE_TRAIN` 与 `APPROVE_PROMOTE` 双人工阀门。
2. **外环五步裁剪优先于内环堆叠，严防上下文蒸馏的 `21.2%` 悬空因果 CoT 引用与 `+246B` `user[0]` 残留泄漏**：区分「不可变安全底线」（去污、双视觉冻结、3 字段契约、1 步 `lr=0` 真实张量预检覆盖框架静默 `2048` 截思考/`0.3×` PPL 降权/无视 UUID 去重）与「可证伪启发式」；砍掉无消费端的离线 DPO 分支及「中段催收尾提示→剥离→`loss=False`」自抵消链；线上报文 A/B 抓出引导提示词剥离后仍有 **`21.2%` (`11/52` vs 裸控 `0/64`)** 的 `<think>` 显式引用已删规则（训练幻觉守规）及 **`+246` 字节**未剥净尾巴漏入 `user[0]`，必须强制 `0`-byte 差分断言并对命中剥离条款的思考轮做 `loss=False` 或 BoN 降序。
3. **批判性吸收 11 条后训练原则并对齐 2026 H2 文献边界**：① 放弃小模型代理外推，直接用目标尺度 **`27B` 三槽并行 Surgical LoRA**（`25.0M` iso-SUP，`~3.9h`）在 **监督 token（`SUP`）空间**定配比（防 `ZGCM-1.5` `64%` 通用行仅占 `27.2%` SUP 的饥饿坍缩）；② 合并跨波次包强制 **`max_exposures_per_unique_task == 1`** + 种子入口 5-gram MinHash（`Jaccard >= 0.65`）语义去重；③ 拒绝选最短字符/轮数幸存者，仅将**错误发起轮置 `loss=False` 而保留后续诊断与修复 `Edit` 轮 `loss=True`**，并在 BoN 中剔除连续同错 `>=4` 或 `Edit/Bash` 死磕 `>=3` 的硬空转轨迹；④ 自动产出 `zero_pass_triage.json` 拆分 `0/k` 容器/截断故障与模型先验天花板；⑤ 厘清 `ROPD 2605.07396` 实为在线 Rubric-RL 而非离线 SFT，遵循 `Sequential Beats Joint` 拒绝单阶段大锅饭混合 RL，锁死 Hybrid-GDN `vllm` MTP+前缀缓存状态回滚补丁（`#57128/#58368`），并在每包开训前执行 **`50` 单轮 + `20` 多轮闭卷分层原轨盲审**。

来源：[Nex-N3 与 2026.10+ 开源 Agent 数据集审计](02-sandbox-data-factories/nex-n3-and-post-oct-2026-agent-sft-datasets-20261217/README.md)、[三平面数据飞轮与 `N01–N37` 规范](02-sandbox-data-factories/data-flywheel-nex-factory-and-rsi-spec-20261218/README.md)、[半自动飞轮外环五步裁剪总纲](02-sandbox-data-factories/closed-loop-flywheel-pruning-and-11-principles-20261226/README.md)、[01 · 2026 H2 65+ 文献与推理引擎审计](02-sandbox-data-factories/closed-loop-flywheel-pruning-and-11-principles-20261226/01_2026h2_arch_opd_mtp_and_sequential_sft_evidence.md)、[02 · 11 条基座后训练原则批判性吸收](02-sandbox-data-factories/closed-loop-flywheel-pruning-and-11-principles-20261226/02_critical_absorption_11_posttrain_principles.md)。

## 22. 2026-12-26 Agent Skill 稀疏 OPE 裁判失灵尸检、后训练协议静态排雷与 `32K→128K` 高难思考预算墙铁律

1. **LLM-as-a-Judge 与反事实模拟无法预测 Agent Skill 文本补丁的真实在线收益**：在稀疏观测矩阵上采用 Doubly Robust + Critic 做离线策略评估（OPE）时，直接让 LLM 裁判或反事实推演（`cf_sim`）给 Skill diff 打分与真实在线涨点的秩相关接近 `0` 甚至反转至 **`Spearman = -0.23 / -0.28`**；堆叠防御性规则（`edge_case_guard`）会导致倾向得分失配与有效样本量（ESS）坍缩，而在开发集挑出的 dev-oracle 组合在留出集泛化为 **`-0.15 pp`**——离线门控（`strict_acl`）只能作**防退化安全筛（Fail-Closed）**，绝不能替代真实沙盒小流量 A/B。
2. **启动参数化技能内化（`LoRA-RFT` / 同题最早分歧 `DPO` / `Skill-SD`）前必须先过源码级静态排雷**：保留同 cohort 数据平权与运行时 `complete_action_token_ids` 直通（TITO），并在开训前显式封堵 6 项代码实现隐患——`<6` 个 `group_id` 时 `val→train` 静默回退泄漏选出过拟合高 LR、单步 `1,024`-tok `DPO` 对序列 logprob 求和未做长度归一、Top-64 独立重归一条件 JSD 漏管外部残差概率质量（需补 `1 - Σ p` 桶）、`Skill-SD` 重分词后 `[-n_act:]` 尾部截齐缺少等长断言（防边界 1–2 token 错位）、FSDP `FULL_SHARD` 下 `disable_adapter()` 未做双卡 logits 等价核验，以及 `skill_sd_plus_ghost` 重复挂载混淆内化收益与 `<8` 对 DPO 静默跳过无回执。
3. **高难基准 `xhigh@32K` 的伪能力瓶颈实为截断墙，确立「常规 `medium` + 高难 `xhigh@≥128K`」双档契约**：在 336 题高难评测集上，`xhigh` 档位配 `32K` 上限时的失败案例中有 **`97 / 111` (`87.4%`)** 纯属思考未闭合即撞上限截断；仅将单请求预算放开至 **`128K`**（零重训），通过数即从 **`149/336` (`44.3%`) 跃升至 `242/336` (`72.0%`, `+27.7 pp`)**。生产推理与评测必须执行双档解耦：日常交互与常规执行默认走精炼 `medium` 档控延迟，前沿高难推理与长程复杂构建显式挂 `xhigh` 并强制配套 `≥128K` 生成预算，严禁在 `32K` 截断墙内误判模型真实能力上限或采集截断残片入训。

来源：[Skill-OPE 裁判失灵尸检与高难预算墙总览](03-post-sft-rl-and-verifiers/ghost-skill-ope-judge-autopsy-and-hard-budget-20261226/README.md)、[01 · Skill-OPE 反事实失灵、协议审查与 `32K→128K` 预算壁垒详解](03-post-sft-rl-and-verifiers/ghost-skill-ope-judge-autopsy-and-hard-budget-20261226/01_skill_ope_judge_failure_and_thinking_budget_wall.md)。

## 23. 2026-12-26 五域专用 3D 合成契约（`domain_split_v5`）、单臂视觉裁判 `86.4%` 虚高去水与超长 `/compact` 语料次末态 `S0→Edit→S1` 快照阶梯重合成铁律

1. **分域精确容器事实契约（`<900` tok）全面击败笼统通用防错提示词，且必须配跨家族独立像素门去水**：笼统跨模态防错口号（`universal_v4`）在 `64 vs 64` 沙盒 A/B 中零净增益（`28 vs 29`, McNemar `p=1.0`）反拖慢 `P90 +9.2m`；改按真实离线容器 8 大暗坑（`bash -lc` `PATH`、无 `xauth`、`esbuild --format=iife`、Blender `3.4.1` `export_mesh.stl`、`manifold3d` 枚举、`wqy-zenhei.ttc` 中文字体、步进 `origRAF`）与 `<10s` 单次探针拆为 `H1..H5`（`0%` 2D）后，快教师 `Flash v5` 中位耗时降 **`-48%` (`24.3m → 12.6m`)**、`det_ok` 达 **`96.9%`**，强审美教师 `Kimi v5` 洁净入训率由 **`0/12 (0%)` 解锁至 `37.5%` (`5/8` 题)** 并在双序盲评中以 **`7G:0S:1B` (`100%` 互换一致)** 横扫。独立 `kimi3.2` 盲审同时抓出单臂 `glm-5.4` 绝对打分 **`86.4% (19/22)` 视觉虚高**（SFT 入库必过独立跨家族像素门），Stage-B 剥离哨兵实现裸学生 `system` 零字节残留（`6,791B`），且对 `kimi-k3.1-pro` 中后期 `71.5%` 原生 1-token 空 `<think>` 工具轮必须置 `loss=False`。
2. **短思考预算包必须物理剔除（Drop）而非仅 `loss=False` 掩码单轮 `>4,096` tok 的长思考轨迹，紧预算 `Bo4` 必串联 Gate-L3 技术裁判**：被 `loss=False` 掩码的 `53K` 字符漫游思考仍留在后续轮次自回归条件上下文中诱导推理超时；通用紧预算 `{4500, 5000, 8192}` 在策略 `Bo4` 除正反序 `AB+BA` GSB 胜出外，必须通过独立 Gate-L3 技术正确性审查（`technically_correct == True` 且 `score >= 8.0`）。
3. **超长 `/compact` 3D 语料（原生 `<=8,192` tok 完整轨迹 = `0 / 5,857 = 0.00%`）走动作锚定次末态 `S0→Edit→S1` 快照阶梯重合成**：全量 `28,602` 行 `3DCodeFactory` 中 `39.2%` 为 `compact_task`（`</summary>`）摘要轮，`<=64K` 短行 `100%` 为 `compact_recovery` 残尾（`51.9%` 零代码编辑），且 Turn-1 初始快照 `23/27` 无法通过 L1 渲染。标准解法是在断网容器内按时间序重放代码（排除第三方 `vendor/lib` 并去重状态历史），从终态 `S1` 回退 `k ∈ {1,2,3,5,8}` 步提取可渲染次末态 `S0`，用目标基座在策略 `medium` 档生成动作锚定前向 `<think>`（不设人为硬截断上限），并串联魔数 MIME、`G1`（`>=80%` 代码标识符接地精确率、零事后视角泄密）、`G2`（区间与跨度算术闭合）及 `G3`（`apply_edits(S0) == S1` 逐比特相等 + `>=4` 张真实渲染图回读 + 16-word shingle 零复读）四道硬门（管线与门禁已闭环，三臂 `1.00`-epoch H100 训练效果待实测）。

来源：[五域 `domain_split_v5`、H100 Surgical-76 LoRA 与次末态快照阶梯总纲](04-3d-cad-and-visual-agents/domain-split-3d-synthesis-and-snapshot-ladder-20261226/README.md)、[01 · 五域双教师锦标赛](04-3d-cad-and-visual-agents/domain-split-3d-synthesis-and-snapshot-ladder-20261226/01_wish16_non_separation_and_domain_split_v5_tournament.md)、[03 · `3DCodeFactory` 普查与次末态快照阶梯重合成](04-3d-cad-and-visual-agents/domain-split-3d-synthesis-and-snapshot-ladder-20261226/03_penultimate_snapshot_ladder_short_cot_resynthesis.md)。

## 24. 2026-12-26 单机 `1×8×H100` (`21.75 min`) 外科式 76 模块 Hybrid-GDN LoRA、缺失 `generation_config.json` 致 `top_k=-1` `3.2×` 复读坍缩与 `3.29×` 上层 GDN 能量倒挂铁律

1. **`27B` Hybrid-GDN `64K` 装箱 LoRA 最优迭代单元为单机 `1×8×H100` (`TP=4, PP=1, DP=2`) + 外科式 76 模块 + `20%` 3D SUP 剂量**：25 步 + `54 GB` BF16 合并总耗时仅 **`21.75 min`**（`35.0 s/step`，比 `2×A100` 快 `8.19×`，避免双机 `+61.5%` 卡时损耗）。在 Megatron-SWIFT `mcore_bridge` 中，唯一精确 `1:1` 映射 `76` 个 HF 模块的 `44` 个 Megatron 目标名为 `["linear_qkv", "linear_proj"] + [f"layers.{i}.self_attention.out_proj" for i in (48,49,50,52,53,54,56,57,58,60,61,62)]`（避开无 `'all-linear'` 时 `freeze_vit` 正则绕过及全开 `48` 层 GDN `+64.3%` 扰动膨胀，实现 `333/333` ViT+Aligner 与 `192/192` MLP `0`-bit 改动）。同硬件五臂四支柱闭卷评测确证 `20%` 3D `Slot 0` 净涨 `Frozen-30` **`+13.3 pp`**（`HTML-3D +40.0 pp`）、双家族盲评 **`12G:4S:7B` (`13/13` 同向、`0` 反转)**、`Tools 24/24`，而 `32%/45%` 3D 剂量使超时率由 `36.7% → 40.0% → 70.0%` 单调恶化。
2. **上线 vLLM 前必须 fail-closed 拦截 Megatron `checkpoint-*-merged` 静默漏导 `generation_config.json`（Trap #7a）与无权重 `mtp_num_hidden_layers`（Trap #2）**：`3/3` 个 Megatron 合并导出目录遗漏了基座的 `generation_config.json`（`top_k=20, top_p=0.95`）；当 `/v1/messages` 客户端未传采样参数时，vLLM 退化为 **`top_k=-1, top_p=1.0` 全词表 `248K` 无截断采样**，`6,637` 轮线上报文证实 `>45K` 上下文下严重复读死循环轮次暴增 **`3.2×` (`22–23 → 72–74`)**；补齐 `generation_config.json`、原子同步 `chat_template.jinja == tokenizer_config.json["chat_template"]` 并阻尼后复读轮次骤降 **`-95.5%` (`44 → 2`)**。
3. **警惕分布式融合 `linear_qkv` + `TP=4` `RowParallelLinear` 引发的 `3.29×` 上层 GDN 更新能量倒挂（Trap #7b）**：在完全相同的 `76` 个矩阵与 `r=32, lr=1e-5` 下，Megatron 单瓶颈 `linear_qkv`（`1×r=32` vs 本地 `3×r=32`）与 `TP=4` `RowParallelLinear` 叠加 `min_lr=1e-6`，使 `upper_gdn_out_proj` 吸收了全模型 **`49.1%` 的 `||ΔW||_F^2` 平方能量（本地的 `3.29×`）**，`q_proj` 萎缩至 `0.38×`；生产训练须用 `lr=7e-6 → min_lr=0.0` 并在合并期支持各向异性 `WiSE-FT`（`--gamma 1.0 --gamma-gdn 0.45..0.55`）校准层间能量分布。

来源：[02 · `1×8×H100` `21.75 min` Surgical-76 LoRA、Traps #1–#8 尸检与双引擎 `LoRA v6`](04-3d-cad-and-visual-agents/domain-split-3d-synthesis-and-snapshot-ladder-20261226/02_h100_surgical_lora_traps_1_to_8_and_dual_engine_v6.md)。
