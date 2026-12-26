# 03 · Unlocking Long-Horizon 3D Corpora via Penultimate `S0 → Edit → S1` Snapshot-Ladder Short-CoT Re-Synthesis (`LoRA v7`)

**`3DCodeFactory` 全量 `28,602` 行取证普查（原生短思考完整轨迹 = `0.00%`）与动作锚定次末态快照阶梯重合成架构（2026-12-26）**

[← Prev: H100 Surgical LoRA & Traps #1–#8](02_h100_surgical_lora_traps_1_to_8_and_dual_engine_v6.md) · [Report Index](README.md) · [Track 04](../README.md)

> **Epistemic Status / 证据分级声明**：
> - **§1–§2 为 `[VERIFIED FACT]`**：基于 `CUDA_VISIBLE_DEVICES=""` 纯只读全量扫描 `3DCodeFactory` `train` 分区（`28,602` 行 / `5,316` 个 `task_group`，与 `val` 分区 `216` 个 `task_group` 零交集，未触碰任何 `val` 或 Holdout 文件）、精确 `Qwen3.8` 分词器统计、对 `12` 套评测集 `51,774` 个 13-gram 的零泄漏去污回执，以及断网 `eval-sandbox:modeling` 容器真实重放回执。
> - **§3–§4 为 `[PIPELINE-VERIFIED, PENDING H100 TRAINING A/B]`**：经三家族模型独立盲审收敛的 `A1`（单步终态）vs `A2`（次末态 `S0 → Edit → S1` 快照阶梯）重合成流水线、`G1–G3` 门禁与 `1.00`-epoch 三臂等预算包构建器已完成端到端工程实现与单测/预检闭环；其 H100 训练后的 `Pure3D-Hard-32` 净胜率提升属待跑受控实验假设。

---

## 1. 全量人口学取证：为什么不能直接从 `3DCodeFactory` 筛短思考轨迹或做软降权？ `[VERIFIED FACT]`

### 1.1 `28,602` 行训练集分段解剖与 `39.2%` `/compact` 摘要轮陷阱
对 `3DCodeFactory` 训练集 `28,602` 行（`32.11 GB`）按 `(track, segment_kind)` 全量精确分类：

| 轨道 (`track`) | `compact_before`（首段压缩前） | `compact_recovery`（压缩后续写） | `compact_task`（纯摘要请求，必剔除） | `main_direct`（未触发压缩完整轨） | 其他 | 合计训练行数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Blender** | `3,961` | `7,071` | `7,139` | `70` | `2` | **`18,243`** |
| **Three.js** | `2,095` | `3,976` | `3,976` | `37` | `1` | **`10,085`** |
| **Unknown/Mixed** | `0` | `171` | `103` | `0` | `0` | **`274`** |
| **总计** | `6,056` | `11,218` | **`11,218` (`39.2%`)** | `107`（共 `110` 非压缩行） | `3` | **`28,602`** |

- **`39.2%` 摘要伪完赛陷阱**：全库近四成训练行是单轮 `compact_task` 上下文压缩摘要请求（以 `</summary>` 结尾，非工具调用）。在早期 `370` 窗切片中，若仅按 `role == "assistant" and not tool_call and tok <= 64K and max_think <= 4096` 朴素过滤，`11` 条命中里有 **`7–8` 条（`~70%`）实为 `</summary>` 摘要轮假阳性**！
- **原生短思考完整轨迹严格为零（`0 / 5,857 = 0.00%`）**：使用精确 `Qwen3.8` 分词器对全部 **`5,857` 条**卫生合格完整轨迹（`1,969` Three.js + `3,674` Blender + `214` Mixed）扫描单轨最大可训 `<think>` 长度：
  - `max_trainable_think_tok <= 4,096`：**`0 / 5,857 (0.00%)`**；
  - `max_trainable_think_tok <= 8,192`：**`0 / 5,857 (0.00%)`**（在 `110` 条未压缩 `main_direct` 行中同样为 **`0 / 110`**）；
  - `<= 12,288` tok 仅 `42 / 5,857 (0.72%)`，`<= 16,384` tok 仅 `405 / 5,857 (6.91%)`。虽然普通微调轮思考中位数仅 `635` tok，但每条完整轨迹的开局架构规划轮均落在 `5.8K–32.4K` tok 尾部。
- **孤儿 `compact_recovery` 短残尾不可作从零生成主源**：全库 `484` 条 `<=220K` 字符的短 `compact_recovery` 行虽有 `435` 条满足 `<=64K` 与 `max_think <= 4,096`，但 `100%` 以 `"This session is being continued from a previous conversation..."` 开头，其中 **`51.9% (251/484)` 零 `Write`/`Edit` 代码修改**、`35.1%` 零图片，仅含收尾复制与汇报动作，无法教会模型从零构建三维几何。

### 1.2 为什么 `loss_scale=0.1` 软降权与无代码锚定的自由文本压缩双双失效？ `[VERIFIED FACT]`
1. **`loss_scale=0.1` 梯度算术**：一条典型 `9,000` tok 的超长 `<think>` 即使乘 `0.1` 权重，仍向单轮注入等效 **`879` 个完整权重长思考 token** 的正梯度，同时完整保留在全部后续轮次的自回归 KV 条件上下文中，持续拉长推理停时分布。
2. **无动作锚定自由 `4×` 压缩的 `0/5` 盲审坍缩**：对超长 3D `<think>` 做不看目标代码的自由 `4×` 文本压缩时，虽有 `4/5` 通过当轮动作 NLL 门（因大段 HTML/JS 代码语法可预测性稀释了关键几何常数的 NLL 尖峰），但独立五不变量盲审保真度为 **`0 / 5 (0%)`**（静默丢失部件坐标偏移、材质着色器参数与排错约束）。

---

## 2. 终态资产提取与跨引擎兼容性边界：Three.js 即插即用 vs Blender `4.2 → 3.4.1` 端口鸿沟 `[VERIFIED FACT]`

从 `4,796` 条 `<=3` 段的干净训练轨迹（涵盖多元素大场景 `cc-ddb2m`、单主体高精度载具/器物 `cc-asset500en` 与高精补充集 `cc-supp710`）中分层抽取 `240` 条（`140` Three.js + `100` Blender），经 `12` 套评测集 `51,774` 个 13-gram 与 `673` 个禁止键严苛去污后，获得 **`177` 条零泄漏候选（`96` Three.js + `81` Blender，`0` 命中）**：

| 维度 | Three.js 轨道（`96` 条去污准入） | Blender 轨道（`81` 条去污准入） | 工程决策 |
| --- | --- | --- | --- |
| 代码历史重建完整度 | **`138 / 140 (98.6%)`** 重建完整离线多文件/单文件场景（`0` CDN），`91/96` 补丁 `100%` 零冲突回放 | `79 / 81` 补丁 `100%` 回放，均含高审美程序化建模脚本 | 必须同时重放 `Write` + `Edit` + `Bash` heredoc/内联 Python 写盘 |
| `eval-sandbox:modeling` 直接兼容性 | **`96 / 96 (100.0%)` 原生兼容**（容器 `three@0.187.0 >= r180`，`Node v22.22.3`；断网 Docker 实测 `95,738` WebGL draws、`0` 控制台报错 L1 通过） | **仅 `2 / 81` 原样可跑**：**`95.0%`** 调用了 `Blender 4.2` `Principled BSDF` v2 端口名（`"Coat Weight"`, `"Specular IOR Level"` 等）在容器 **`Blender 3.4.1`** 中抛 `KeyError`；`35%` 依赖内置 Python 所缺的 `PIL/numpy`；**`0%` 原生导出 `.stl`** | **一期（`LoRA v7`）锁定 Three.js 轨**（同时覆盖 `H2` 参考图→3D 与 `H1` 纯文本→3D）；**二期**用 20 行 BSDF v2→v1 端口映射垫片 + `export_mesh.stl` + `manifold3d` 探针解锁 `cc-asset500en` 单主体雕塑 STL |

---

## 3. 三家族会审收敛方案：动作锚定次末态 `S0 → Edit → S1` 快照阶梯重合成 `[PIPELINE-VERIFIED, PENDING H100 A/B]`

为什么不能直接用轨迹第 1 轮（Turn-1）的初始草稿作起点 `S0`？对 `27` 条候选的 Turn-1 快照实测发现：**`23 / 27` 无法通过 Layer-1 渲染（尚处半成品骨架），其余 `4` 条与终态 `S1` 字符差距高达 `46K–80K` 字符（`0 / 4` 能表达为紧凑 `Edit`）**。

经三家族模型独立盲审收敛，我们构建了 **回退提取次末态 `S0` + 在策略 `medium` 动作锚定短思考生成** 的四步重合成流水线：

```text
1. 断网 Docker 时间序重放与次末态 S0 提取 (extract_xhs_penultimate_s0)
   - 仅遍历非 compact_task 段，在 --network=none 容器内重放全部代码变更；
   - 严格排除 vendor/、lib/、three.module.js 等第三方库文件，按交付物内容 SHA-256 去重状态序列 C_1..C_m；
   - 从已通过 L1 + 独立 kimi3.2 像素门 (craft >= 7.5, 0 fatals) 的终态 S1 = C_m 向前回退 k ∈ {1, 2, 3, 5, 8} 步，
     选取首个自身同样通过 L1 渲染校验且能生成紧凑差分的真实精修前状态 S0 = C_{m-k}，逐比特验证 apply_edits(S0) == S1。
        │
        ▼
2. 目标模型在策略 medium 动作锚定前向 <think> 推导 (零人为硬截断卡死)
   - 输入：(洁净用户题干/参考图, 代码锚点结构清单 CodeGroundingInventory, 即将执行的真实代码动作 a*)；
   - 由目标基座 Qwen3.8-27B 以原生 enable_thinking=True, reasoning_effort="medium" 生成第一人称前向架构规划推导
     （不设 2.8K/3.2K 人为硬 token 截断防分布失真，仅守物理单轮解码安全余量 <= 8,192 tok）；
   - 同时保留 H2（含参考图输入，严防把渲染目标图误作参考图泄露的粉红大象污染）与 H1（纯文本→3D 锚点）双模态覆盖。
        │
        ▼
3. 四道 Fail-Closed 反幻觉与多模态卫生硬门 (Hygiene + G1 + G2 + G3)
   - 魔数 MIME 与协议卫生：按文件头魔数（JPEG FF D8 FF vs PNG 89 50 4E 47）设置真实 data-URI MIME（拦截名为 reference-0.png 实为 JPEG 的编码异常）；
     彻底清零 Task*/TodoWrite/<analysis>/vendor Write 等非目标工具与压缩痕迹；
   - Gate G1（代码标识符接地精确率 >= 80%）：提取 <think> 中所有反引号标识符与 tag#id 选择器，要求至少 >= 4 个命中本轮真实代码 a*，
     精确率 >= 80%，且零事后视角泄密词（如 "in the provided code", "looking at the solution"）；
   - Gate G2（区间与跨度算术闭合）：正则捕获 <think> 中所有形如 `y = 3.4..8.4 (5.0m)` 的坐标区间与跨度声明，
     强制校验 `|b - a - span| <= tol`（拦截 `y=3.4..8.4 (4.4m)` 式伪算术幻觉）；
   - Gate G3（逐比特状态闭环 + 真实视觉反馈 + 防复读）：验证 `apply_edits(S0) == S1` 逐字节相等、轨迹内通过 Read 回读 `>= 4` 张真实沙盒多视角渲染图、
     `finish_reason == "stop"`，且通过 16-word shingle 滑窗振荡复读检测与 5 例多模态 Prefill-NLL 抽检。
```

---

## 4. 待执行 `1.00`-Epoch 三臂等预算受控 A/B 实验设计 `[PENDING H100 TRAINING A/B]`

为严格分离“高审美程序化三维代码先验本身（`A1`）”与“观察渲染瑕疵并执行局部精修 `S0 → Inspect → Edit → S1` 多轮闭环（`A2`）”各自的边际贡献，包构建器强制锁定完全相同的任务集合与精确 `1.00` epoch 预算（`196–200` 条 `64K` 装箱序列，`25` 步 `1×8×H100` Surgical-76 配置，全行过 18 道 fail-closed 包门禁）：

| 受控实验臂 | 3D 引擎构成（同配比替换） | 通用与护栏构成 | 回答的核心因果问题 |
| --- | --- | --- | --- |
| **`Arm 0` (`v6` Control)** | 现采五域 `domain_split_v5` 纯 3D 胜出轨迹（`0` `3DCodeFactory`） | 同批 Gate-L3 `Budget-GSB` + `VL-Guard` + `Tools` + `H1` 文本→3D 锚点 | 当前无存量解锁的基线水位 |
| **`Arm 1` (`v7-A1` One-Shot Build + Verify)** | 配对任务集 `S1` 动作锚定构建 + 多视角渲染自检完赛轨迹 | 与 `Arm 0` 完全一致 | 解锁博物馆级程序化 Three.js 几何/材质资产先验能否击穿 `Pure3D-Hard-32` 天花板？ |
| **`Arm 2` (`v7-A2` Two-State Snapshot-Ladder)** | **同一批任务集**的 `S0 → 多视角读图诊断 → 逐比特精确 Edit → S1 → 复验停机` 轨迹 | 与 `Arm 0` 完全一致 | 真实的次末态视觉纠偏阶梯是否比一步到位构建带来更高的多轮自修泛化与更低超时率？ |

**放行准则**：三臂统一经 `wise_ft_merge.py`（补齐 `generation_config.json` `top_k=20, top_p=0.95` + 同步 `chat_template_v3` + 各向异性 GDN 阻尼）并过 `verify-serving-ckpt` 后，在 `Hard-Eval v2` 四支柱（`Pure3D-Hard-32` 跨家族双序盲评 GSB + `Hard-Code-STEM-Exec-50` + `Tools-Hard-36` + `VL-Hard-Nec-60`）与 `General-Budget-GSB-60` 上同口径对比；仅当目标 3D 显著净胜且非 3D 四柱零统计退化时方可晋升新生产冠军。
