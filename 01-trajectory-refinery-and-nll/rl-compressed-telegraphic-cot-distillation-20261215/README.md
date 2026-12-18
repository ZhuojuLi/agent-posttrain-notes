# RL 重度压缩“电报体”思维链（Telegraphic CoT）全盘实测审计与 2026 H2 跨家族蒸馏应对方案

> **成文时间**：2026-12-15  
> **适用对象**：面向 `Qwen3.8-Flash-Next`（及干净底座 `Qwen3.8-27B`）的后训练数据构造、异构强教师蒸馏（`Kimi K3.1 Pro` / `DeepSeek-v4.1-1214` / `DeepSeek-v4.1-flash-1017` / `GLM-5.4`）与存量离线 SFT 排毒改写。

---

## 文档导航

| 文件 | 核心内容 |
| --- | --- |
| [**README.md**](README.md)（本文） | 总纲、跨模型全盘实测结论、四条 2026 H2 路线速览、纯 `(Q, A)` 重建提示词实证裁决与生产改写落地规范 |
| [**01 · 2026 H2 前沿研究深拆**](01_2026h2_papers_compressed_cot_and_heterogeneous_distillation.md) | RL 压缩电报体机理、两条绝对红线（`2607.14552` 答案条件反推 `-27pp` / `2607.09786` 长度惩罚致可监控性掉 `35%–39%`）、四条处理路线（跨词表 OPD / Purified OPSD / Muted Distillation / WebKD / Actions Without Reasons / SCOReD）与选型矩阵 |
| [**02 · 本地全盘实证审计与 Qwen-Next 改写 A/B 实验**](02_empirical_audit_ds1017_ds1214_kimi_qwen_and_rewrite_pilot.md) | `DS-1017 / DS-1214 / GLM-5.4 / Kimi3.1 / Qwen3.8-27B / Qwen3.8-Flash-Next` 跨赛道量化光谱与原文引证、V0/V1/V2 因果改写小试，以及 `Qwen3.8-Flash-Next` 上 **纯 `(Q, A)` 重建提示词 vs 教师草稿驱动混合提示词** 的受控 A/B 实测 |

---

## 一、核心裁决摘要（严格区分已核实事实 vs 未验证假说）

### 1. 已核实事实（Verified Facts）

1. **`DS-1017` 并非全局电报体，而是剧烈的「任务模态分化」**：
   - **单轮科学编程（SciCode）**：**100% 重度电报体**（`ds1017_main_1232` `1,232/1,232`、`track_b_evol` `1,468/1,468` 均以 `"We need answer... Need implement..."` 起句，冠词 `1.92%–2.07%`，电报触发率 `50.2%–63.5%`，`Qwen-Next` 首段 `<think>` PPL `4.98`），与同事抽查的 `DS-v4.1-1214` 多模态电报体（`"We need solve. Need understand shape factor..."`）完全同源。
   - **多轮工具调用 Agent 与 CAD/3D**：**几乎完全是自然英语**（`AutomationBench-120` `N=2,624` 轮冠词 **`8.26%`**、电报率仅 **`0.5%`**；`τ³-Banking` `N=198` 轮冠词 **`7.91%`**、电报率 **`0.0%`**；CAD/3D 冠词 `5.54%`、电报率 `2.8%`）。
2. **多轮 Agent 硬题（`Frozen-48` 全量同题）压缩严重度阶梯**：
   - `Qwen3.8-27B Base`（冠词 `4.43%`, 电报 `10.5%`） < `DS-1017 Agent`（`5.3%–8.3%`, `0%–8.3%`） < `DS-1214`（`2.24%`, `35.3%`） < `GLM-5.4`（`1.62%`, `57.1%`） < **`Kimi K3.1 Pro`（`0.63%`, `88.3%`，全赛道无差别极度电报，且 `17.9%` 轮含 `"Kimi"` 品牌自指）**。
3. **`Qwen3.8-Flash-Next` 自身已在单轮文本/难题上存在“双模式分裂”**：
   - 视觉多模态与快采代码上是自然英语（`"The user wants me to carefully analyze..."`，首段 `<think>` PPL `2.25` / 2K 字 `1.62`）；
   - 但在单轮文本题（`mmlu_pro_210` `210/210`、`calibration_360` 及实测 `"17 * 23"`）会切换为 `"We need answer..."` DS 风格电报（连它自己给该模式打出的首段 PPL `3.65` 都显著高于自然英语模式的 `2.25`）。
   - **直接结论**：微调 **`Qwen3.8-Flash-Next`** 时，完全应该用 **`Qwen3.8-Flash-Next`（`enable_thinking=False`）** 作为同源改写器对齐其自然英语骨干分布，但必须加硬门禁拦住 `"We need / Need"` 回退与 Markdown 泄露。
4. **2026 H2 文献红线与四条应对路线**：
   - **两条红线**：`arXiv:2607.09786`（长度惩罚 RL 降 CoT 忠实度/可监控性 `35%–39%`）与 `arXiv:2607.14552`（纯答案条件反推 CoT 引发事后合理化，难题最高掉 **`-27 pp`**）。
   - **四条路线**：① **治本主流**：跨词表 OPD（`2606.09456`）+ `Purified OPSD`（`2607.02234`）+ Agent 封口 `Muted Distillation`（`2611.28445`）；② **黑盒 API**：`WebKD`（`2610.19834`）微创风格纠错 / `Actions Without Reasons`（2026.12）遮蔽未来参数反推补链 / `Arm A v2` 无答案中性规格重解；③ **存量离线 SFT 抢救**：`SCOReD`（`2607.05734`）+ 同系 `Qwen-Next` 因果前缀分段改写；④ **确定性 Verifier 赛道止血**：重压缩教师只做可解性验真与 ZPD 挑题，直接上学生原生 RLVR / GRPO。
5. **纯 `(Q, A)` 重建提示词 vs 教师草稿驱动混合提示词 A/B 实测结论（`Qwen3.8-Flash-Next`, `N = 8` 配对全开箱）**：
   - **`QA-Rebuild`（仅喂 `Q + A`）**：`<think>` PPL 降得最低（SciCode `7.50 → 1.55`，Agent `9.25 → 2.77`），但实锤暴露 **3 个硬伤**：① SciCode 上 **`2/4 (50%)`** 触发粉红大象泄露，直接把 `"The provided answer"` 写进 `<think>`（印证 `arXiv:2607.14552` 风险）；② SciCode 上 **`3/4`** 依然漏出 Markdown/LaTeX；③ **多轮 Agent 上灾难性掏空推演**（长度腰斩至 `0.54×`，删光时钟算术/预算规划并直接剧透工具文件名，令真实动作 `action` PPL 从 `2.413` 暴涨至 **`3.701`**，单题飙到 `5.59 / 5.77`）。
   - **`Hybrid-Trace`（因果喂 `Q + 教师草稿`，禁看答案/未来动作）**：全集 `<think>` PPL `8.38 → 2.92`，Agent `action` PPL 稳住 **`2.413 → 2.611`**，完整保留中间算术与试错步骤；暴露出的 `1/8` 草稿回声与照译 Kimi 机械格式开场问题，已在报告 `02 §5` 收敛为 **V3 生产改写提示词 + 5 道自动化硬门禁**。

### 2. 待验证假说（Unverified Hypotheses）

- **下游真实微调收益仍需小样本对照验收**：零生成 `<think>` PPL 下降与 `answer/action` 条件 PPL 保持属于 **L2/L3 级别分布与局部因果修复**；究竟能为 `Qwen3.8-Flash-Next` 在 SciCode / 多模态 / Agent 下游带来多少净涨点、以及纯 `(Q, A)` 重建 vs 教师草稿混合改写在真训后是否存在 `2607.14552` 式泛化分化，仍需 `N=500–1,000` 受控微调 A/B 最终定案。
