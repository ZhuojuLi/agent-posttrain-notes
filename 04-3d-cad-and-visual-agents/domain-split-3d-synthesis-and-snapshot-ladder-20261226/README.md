# 5-Domain Split 3D Synthesis (`domain_split_v5`), `21.8-Min` `1×8×H100` Surgical-76 Hybrid-GDN LoRA, Traps #1–#8 Autopsy & Penultimate `S0→S1` Snapshot-Ladder Short-CoT Re-Synthesis

**五域专用 3D 沙盒合成契约、双教师零残留蒸馏、`1×8×H100` 外科式 76 模块 LoRA 训推八大深坑尸检与超长 `/compact` 语料次末态快照阶梯重合成（2026-12-26）**

[← Track 04 Index](../README.md) · [Root Index](../../README.md) · [LESSONS.md](../../LESSONS.md)

> **Evidence & Epistemic Boundary / 证据与认识论边界**：
> - **`[VERIFIED FACT]`**：以下全部诊断均附固定分母、配对统计检验或字节/张量/报文级实测回执——包括 `16` 题 `64 vs 64` 通用 Harness 不分离根因拆解、`8` 题 `5` 臂双教师五域 `domain_split_v5` 沙盒锦标赛与跨家族双序盲评（`54/54` 次视觉读取，`7G:0S:1B`）、单一视觉裁判 `86.4% (19/22)` 虚高通胀实证、`1×8×H100` (`TP=4, PP=1, DP=2`) `21.75 min` 25 步 `64K` 装箱实测、同硬件 `5` 臂四支柱闭卷评测（`Slot 0` `20%` 3D 夺冠：`Frozen-30` `+13.3 pp`、`HTML-3D` `+40.0 pp`、跨家族盲评 `12G:4S:7B`、`333/333` ViT+Aligner 零比特改动）、分布式训推 **Traps #1–#8** 完整尸检（含缺失 `generation_config.json` 致 `top_k=-1` `3.2×` 复读坍缩的 `6,637` 轮报文取证与融合 `linear_qkv` + `RowParallelLinear` 引发的 `3.29×` 上层 GDN 能量倒挂）、双引擎 `LoRA v6` + `Hard-Eval v2` (`178` 题) 评测及 `Pure3D-Hard-32` 三角盲评（`124/124` 次调用），以及 `3DCodeFactory` 全量 `28,602` 行 / `5,857` 条完整轨迹的思考长度上限普查（原生 `max_think <= 8,192` 存活率为 **`0 / 5,857 = 0.00%`**）。
> - **`[PROPOSED / PIPELINE-VERIFIED, PENDING H100 TRAINING A/B]`**：第四部分提出的「动作锚定次末态快照阶梯（Penultimate `S0 → Edit → S1` Snapshot-Ladder，`LoRA v7`）」已完成断网容器时间序重放器、次末态 `S0` 回退提取器、在策略 `medium` 前向思考生成器、`G1–G3` 反幻觉门禁及 `1.00`-epoch 三臂等预算包构建代码闭环，**其端到端 H100 训练涨点仍待三臂受控 A/B 实测确认，绝不提前记为已实现模型涨点**。

---

## 1. 四大新生产方法与核心实证总览 · Executive Overview

在 27B 混合注意力基座（`Qwen3.8-27B`：`48` 层 `GatedDeltaNet` 线性递归层 + `16` 层全注意力层 + `333` 个 ViT/Aligner 视觉张量）的后训练迭代中，传统“通用跨模态系统提示词 + 单一教师采样 + 全线性层 LoRA + 直接混灌超长存量轨迹”路线同时遭遇了**合成效率墙、视觉虚高墙、分布式训推错配墙与超长思考截断墙**。本专题通过三份配套技术分册完整记录新生产体系的构建与证伪闭环：

```text
Stage A · 5-Domain Split Synthesis (H1..H5, 710–845 tok, 0% 2D)
  ├── Exact container facts (8 runtime traps T1–T8) + <10s self-check probes + 4-Beat cadence
  ├── Dual-teacher routing: Flash-Next (H3 CAD / H4 STL / H5 MP4, -48% wall time, 96.9% det_ok)
  │                         + kimi-k3.1-pro (H1/H2 Three.js & T3 Sculptural STL, 0%→37.5% clean stop, 7G:0S:1B)
  ├── Cross-family blind pixel gate (kimi3.2) eliminating 86.4% single-judge absolute score inflation
  └── Stage-B 0-byte sentinel strip (<v13_domain_harness_v5> → byte-identical bare student system, 0 leaks)
        │
        ▼
Stage B · Dual-Engine 64K Pack & Long-Horizon 3D Corpus Unlock
  ├── Engine 1 (Pure-3D Craft, ~18–20% SUP): Drop (never merely loss=False mask!) any trace w/ turn >4,096 think tok
  ├── Engine 2 (Tight-Budget General-GSB): On-policy Bo4 ({4500,5000,8192}) + Gate-L3 technical critic + swapped AB+BA
  └── Engine 3 (3DCodeFactory 28.6K Unlock — Penultimate S0→Edit→S1 Snapshot-Ladder):
        Docker chronological replay (k ∈ {1,2,3,5,8} rollback) → L1-verified S0 → On-policy medium forward CoT
        → Magic-byte MIME + G1 (>=80% id precision) + G2 (span math) + G3 (bit-exact Edit + >=4 renders)
        │
        ▼
Stage C · 21.8-Min 1×8×H100 Surgical-76 Hybrid-GDN LoRA & Fail-Closed Serving Hygiene
  ├── 1×8×H100 (TP=4, PP=1, DP=2, GA=4, 25 steps = 1.0 ep): 35.0 s/step, 8.19× faster than 2×A100
  ├── Exact 44 Megatron-Core ↔ 76 HF modules (16 Full-Attn + 12 upper GDN L48..L62 out_proj; 333/333 visual 0-bit diff)
  ├── Cure Trap #7b 3.29× upper-GDN energy inversion: lr=7e-6 → min_lr=0.0 + anisotropic WiSE-FT (γ_gdn=0.45..0.55)
  └── Cure Trap #7a missing generation_config.json (top_k=-1 3.2× rep loops → -95.5%) + synced chat_template_v3
```

---

## 2. 分册导航与核心定量定案 · Module Index & Key Quantitative Verdicts

| 分册 | 解决的核心生产瓶颈 | 关键实证数据与定案（`[VERIFIED FACT]` 除非注明） |
| --- | --- | --- |
| [**01 · `wish16` 不分离尸检与五域 `domain_split_v5` 双教师锦标赛**](01_wish16_non_separation_and_domain_split_v5_tournament.md) | 为何通用防错 Harness（`universal_v4`）在 `64 vs 64` 沙盒 A/B 中零增益且拖慢延迟？为何高审美强教师裸跑 `0/12` 可入训？单一视觉 VLM 裁判为何漏放 `86.4%` 瑕疵样本？ | • `universal_v4` vs `Bare`：`28/64` vs `29/64`（McNemar `p=1.0`），P90 延迟恶化 `+9.2m`；剥离裁判 `HTTP 424` 假零分、`8.4–8.5` 阈值压缩与 `_safe_float_score` 缺键置零四大评测污染<br>• 锁定 `eval-sandbox:modeling` 八大运行环境暗坑（`T1–T8`），构建精简 `710–845` tok 五域契约 `H1..H5`（`0%` 2D）<br>• `Flash v5` 中位耗时 **`-48%` (`24.3m → 12.6m`)**、`det_ok` **`96.9% (31/32)`**、未提交率降 `4.5×`；`Kimi v5` 洁净入训率由 **`0% (0/12)` 跃升至 `37.5%` (`5/8` 题)**，盲评视觉 GSB 以 **`7G:0S:1B` (`100%` 互换一致)** 横扫 `Flash v5`<br>• 跨家族盲审揭露单臂 `glm-5.4` 绝对分 **`86.4% (19/22)` 视觉虚高**；L3 报文审计证明 `kimi-k3.1-pro` 中后期 `71.5%` 1-token 空 `<think>` 属原生跳步策略（须置 `loss=False`） |
| [**02 · `1×8×H100` `21.8-Min` 外科式 76 模块 LoRA、训推 Traps #1–#8 尸检与双引擎 `LoRA v6`**](02_h100_surgical_lora_traps_1_to_8_and_dual_engine_v6.md) | 如何在 20 分钟级完成 `27B` `64K` 多模态 LoRA 闭环且保持 `333/333` 视觉权重零比特漂移？为何同为 `76` 模块的分布式 Megatron 检查点突然输给本地基线 `2G:0S:15B`？ | • `1×8×H100` (`TP=4, PP=1, DP=2, GA=4`) 25 步 + `54 GB` 合并实测 **`21.75 min`**（比 `2×A100` 快 `8.19×`，省去双机 `+61.5%` 卡时浪费）<br>• 同硬件五臂评测确证 **`Slot 0` (`20%` 3D : `4%` VL : `76%` Non-3D)** 夺冠：`Frozen-30` **`40.0% → 53.3% (+13.3 pp)`**、`HTML-3D` **`+40.0 pp` (`2/10 → 6/10`)**、双家族盲评 **`12G:4S:7B` (`13/13` 同向、`0` 反转)**、`Tools 24/24`、`333/333` ViT+Aligner `0`-bit 改动；3D 剂量升至 `32%`/`45%` 时超时单调恶化（`36.7% → 40.0% → 70.0%`）<br>• 闭环 **Traps #1–#8**：特别是 **Trap #7a**（Megatron 合并目录静默漏导 `generation_config.json` → vLLM 退化 `top_k=-1, top_p=1.0` → `6,637` 轮报文中复读轮次暴增 **`3.2×` [`22–23 → 72–74`]**，补齐+阻尼后 **`44 → 2 [-95.5%]`**）与 **Trap #7b**（融合 `linear_qkv` + `TP=4` `RowParallelLinear` + `min_lr=1e-6` 致 `upper_gdn_out_proj` 能量占比飙至 **`49.1%` [`3.29×`]**，`q_proj` 萎缩至 `0.38×`，经 `min_lr=0.0` + 各向异性 `WiSE-FT` 治愈）<br>• 构建双引擎 `LoRA v6`（物理剔除单轮 `>4,096` tok 长思考样本 + Gate-L3 验真紧预算 `Bo4` + `chat_template_v3`）与 `178` 题双语非选择题 `Hard-Eval v2`；`Pure3D-Hard-32` 三角盲评（`124/124` 次）揭示 `v6 / Slot 0 / Base` 在 `~13G:5S:13B` 处触及纯提示合成资产天花板 |
| [**03 · 超长 3D 语料普查与次末态 `S0→Edit→S1` 快照阶梯短思考重合成（`LoRA v7`）**](03_penultimate_snapshot_ladder_short_cot_resynthesis.md) | 面对 `28,602` 行 `200K–384K` 依赖 `/compact` 的高审美 `3DCodeFactory` 语料，如何在不引入长思考超时毒性的前提下解锁其程序化几何资产先验？ | • 全量普查证伪“直接筛选短思考原轨”：**`5,857` 条完整轨迹中 `max_think <= 8,192` tok 为 `0 / 5,857 (0.00%)`**；`39.2%` 训练行为 `compact_task` 摘要轮；`<=64K` 短行 `100%` 为 `compact_recovery` 残尾且 `51.9%` 零代码编辑；`loss_scale=0.1` 仍注入 `879`-tok 长思考梯度；盲 `4×` 自由压缩语义保真 `0/5`<br>• 运行时兼容性切分：Three.js 轨 **`98.6%` (`96/96` 去污候选)** 零 CDN 直接兼容 `three@0.187.0`（实测 `95,738` draws L1 通过）；Blender 轨 **`95.0%`** 因 `4.2 → 3.4.1` `Principled BSDF` v2 端口改名报错且 `0%` 原生导 `.stl`（可通过 20 行端口映射垫片二期解锁）<br>• **`[PIPELINE-VERIFIED, PENDING H100 A/B]`** 三家族会审收敛方案：断网 Docker 时间序重放（排除 `vendor/lib`、状态去重）→ 从终态 `S1` 回退 `k ∈ {1,2,3,5,8}` 步提取可渲染次末态 `S0` → 目标模型 `medium` 档在策略动作锚定前向 `<think>` 生成（不设人为硬截断上限）→ 魔数 MIME + `G1` (`>=80%` 标识符接地) + `G2` (区间跨度算术) + `G3` (`apply_edits(S0)==S1` + `>=4` 渲染图回读) + `1.00`-epoch 三臂等预算对照 |

---

## 3. 跨环节硬门禁速查表 · Production Release Gate Matrix

| 阶段 | 硬门禁条款 | 实证阻断的典型故障 |
| --- | --- | --- |
| **Stage 0 · 种子与语料去污** | 对全部目标评测集与禁止集执行 `exact + 13-gram` 零命中校验（`51,774` 索引 13-gram 实测 `0` 泄漏），显式剔除 `compact_task`（`</summary>`）摘要行 | 防止基准泄题与将 `70%` 压缩摘要轮误判为正常完赛轨迹 |
| **Stage A · 分域沙盒合成** | 按具体运行时挂载 `<900` tok 的 `H1..H5` 哨兵块，执行 `<10s` 单次确定性探针 + 独立跨家族盲评像素门（`craft >= 7.5, 0 fatals`） | 阻断通用口号拖慢 `+9.2m` P90、容器命令踩坑自旋及单臂视觉裁判 `86.4%` 虚高放行 |
| **Stage B · 零残留导出与长度净化** | 剥离 `<v13_domain_harness_v5>` 后 `system` 与 `user[0]` 相对裸学生契约 `0`-byte 差异、`<think>` 零哨兵/规则回声；空 `<think>` 工具轮置 `loss=False`；**物理剔除**任一轮 `<think> > 4,096` tok 的 3D 轨迹；`max_exposures == 1` | 阻断上下文蒸馏 `21.2%` 悬空引用、`data-convert` 静默去重吃掉重复行，以及被 `loss=False` 掩码的 `53K` 字符漫游前缀诱导推理期超时 |
| **Stage B+ · 次末态快照阶梯 (`G1–G3`)** | 图像魔数 MIME 真实匹配；零 `Task*`/`TodoWrite`/`<analysis>` 残留；`G1` 反引号/选择器标识符精确率 `>=80%`；`G2` 区间跨度算术闭合；`G3` `apply_edits(S0) == S1` 逐比特相等且回读 `>=4` 张真实渲染图；16-word shingle 零复读 | 阻断 JPEG 伪装 `.png` 多模态编码报错、Turn-1 残缺快照 L1 失败（`23/27`）、事后上帝视角伪推导与尺寸算术自相矛盾 |
| **Stage C · `1×8×H100` 外科式 LoRA** | 精确 `44` Megatron-Core（`linear_qkv`, `linear_proj`, 上层 12 个 `layers.{48..62}.self_attention.out_proj`）↔ `76` HF 模块；禁传 HF 专有名；`1.0/1.0/1.0` 均匀 CE + `split_ratio=0.0`；`lr=7e-6 → min_lr=0.0` + 各向异性 `WiSE-FT` (`γ_gdn=0.45..0.55`)；核验 `333/333` ViT+Aligner `0`-bit diff | 阻断 `freeze_vit` 正则绕过污染视觉编码器、全 `48` 层 GDN 扰动膨胀 `+64.3%` 及融合 QKV/`RowParallelLinear` 导致的 `3.29×` 上层 GDN 能量倒挂 |
| **Stage D · 推理起服前目录卫生** | `verify-serving-ckpt` fail-closed 核验：非纯 Adapter、`generation_config.json` 存在且 `top_k > 0`（如 `top_k=20, top_p=0.95`）、`chat_template.jinja == tokenizer_config.json["chat_template"]`、`mtp_num_hidden_layers` 与 `mtp.*` 权重一致；评测完节点显存归零 `0 MiB` | 阻断缺失 `generation_config.json` 引发的 `top_k=-1` 全词表采样 `3.2×` 复读死循环及 `mtp.*` 缺权重启动崩溃 |
