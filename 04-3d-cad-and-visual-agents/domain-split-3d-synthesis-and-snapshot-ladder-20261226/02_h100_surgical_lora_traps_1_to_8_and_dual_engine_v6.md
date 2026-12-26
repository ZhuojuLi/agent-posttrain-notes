# 02 · `21.8-Min` `1×8×H100` Surgical-76 Hybrid-GDN LoRA, Traps #1–#8 Root-Cause Autopsy & Dual-Engine `LoRA v6`

**单机 `1×8×H100` 21.8 分钟外科式 76 模块 LoRA、分布式训推八大深坑（Traps #1–#8）逐字节/张量/报文尸检与双引擎 `LoRA v6` + `Hard-Eval v2` 饱和三角验证（2026-12-26）**

[← Prev: `domain_split_v5` Tournament](01_wish16_non_separation_and_domain_split_v5_tournament.md) · [Report Index](README.md) · [Next: Penultimate Snapshot-Ladder (`LoRA v7`) →](03_penultimate_snapshot_ladder_short_cot_resynthesis.md)

---

## 1. 单机 `1×8×H100` (`TP=4, PP=1, DP=2`) 定容与同硬件五臂四支柱闭卷评测 `[VERIFIED FACT]`

### 1.1 为什么 `64K` 装箱 LoRA 选单机 `1×8×H100` 而非双机 `2×8×H100` 或 `2×A100`？
对 `Qwen3.8-27B`（`64` 层混合 GDN + ViT/Aligner，`64K` 序列 Packing，`global_batch_size=8`，`25` 步 = `1.0` epoch，含 `54 GB` BF16 权重合并落盘）的实测对比表明：
- **`2×A100-80G`（单槽 HF PEFT，`GA=16`）**：稳态 **`286.8 s/step`**，单轮耗时约 `3.85 小时`。
- **`1×8×H100-80G`（单机 NVSwitch，`TP=4, PP=1, DP=2, GA=4`）**：稳态 **`35.0 s/step`**（较 `2×A100` 提速 **`8.19×`**），`25` 步训练（`14.6 min`）+ 容器初始化与 `54 GB` BF16 合并导出总墙钟仅 **`21.75 min`**（与理论公式预测 `21.8 min` 误差仅 `0.2%`），流水线气泡 `0%`，无跨机通信与多机掉卡爆炸半径。
- **`2×8×H100-80G`（双机 16 卡）**：因初始化与 `54 GB` 权重合并占固定常数开销，双机仅将总墙钟缩至 `~17.6 min`（仅省 `~4 min`），却多消耗 **`+61.5%` GPU 卡时**（`4.69` vs `2.90` GPU-h）并使硬件故障暴露面翻倍。因此 **单机 `1×8×H100` (`TP=4, PP=1, DP=2`)** 确立为快速配方消融的标准算力单元。

### 1.2 同硬件 `1×8×H100` (`TP=4×2`, `256K`) 五臂四支柱闭卷总榜：确立 `20%` 3D 剂量最优解
将基座与 4 个不同 3D 监督占比 / 模块范围的 LoRA 合并检查点统一部署于完全一致的 `1×8×H100`（双 `TP=4` 实例满配、`256K` 上下文、`reasoning_effort="medium"`）下完成四支柱闭卷评测（评测完毕全部节点均销毁归零至 `0 MiB`）：

| 模型臂（`1×8×H100` 同口径评测） | 目标模块与扰动范数 `\|\|ΔW\|\|_F` | `VL-120` | `Tools-24` | `General-106` | `Frozen-30` L1 通过率（`HTML-3D` 子项 / 超时数） | 跨家族位置互换盲评视觉 GSB vs `Base` (`kimi3.2` / `glm-5.4`) | ViT+Aligner `0`-bit 核验 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`Qwen3.8-27B` Base** | Baseline (`0.0000`) | `87/120` (`72.5%`) | `23/24` (`95.8%`) | `80/106` | `12/30 (40.0%)` (`HTML 2/10`, `tmo=9`) | Baseline | N/A |
| **`LoRA v3 Slot 0 (20% 3D)` — 生产冠军** | **`76` 模块（`16` 全注意力 + 上层 `12` GDN，`0.2195`）** | `87/120` (`+0.0pp`) | **`24/24` (`100%`)** | `79/106` (`p=1.0`) | **`16/30 (53.3%, +13.3pp)`** (**`HTML 6/10 [+40pp]`**, `tmo=11`) | **`kimi3.2: 12G:4S:7B (+21.7%, 82.6% swap, MP4 3/3 横扫)`** / `glm: 11G:7S:5B`（**`13/13` 同向，`0` 反转**） | **`333/333` `0`-bit** |
| `LoRA v3 Slot 1 (32% 3D)` | `76` 模块（上层 `12` GDN，`0.2237`） | `90/120` (`+2.5pp`) | `24/24` (`100%`) | `82/106` | `11/30 (36.7%)` (`HTML 2/10`, `tmo=12`) | 单臂渲染均分回落 | **`333/333` `0`-bit** |
| `LoRA v3 Slot 2 (45% 3D)` | `76` 模块（上层 `12` GDN，`~0.23`） | `89/120` (`+1.7pp`) | `23/24` (`95.8%`) | `81/106` | `10/30 (33.3%)` (`HTML 4/10`, **`tmo=21`**) | 超时主导退化 | **`333/333` `0`-bit** |
| `Megatron LoRA v4 (32% 3D, 全 48 层 GDN)` | `80` 模块（全 `48` 层 GDN `out_proj`，**`0.3606`**） | `89/120` (`+1.7pp`) | `24/24` (`100%`) | `82/106` | `5/30 (16.7%)` (`HTML 2/10`, **`tmo=23`**) | `5` 完赛件 `1G:2S:2B` | **`333/333` ViT + `192/192` MLP `0`-bit** |

> *注：`Frozen-30` L1 分数采用修复 MP4 `ffprobe` `codec/pix_fmt` 字段透传 bug 后的统一真值口径（修复前因校验器漏填字段曾把 `4` 道合规 H.264 `yuv420p` MP4 误判假阴性，修复后所有臂同口径重算，净增益恒为 **`+13.3 pp`**）。*

**核心剂量效应结论**：在 `SUP`-token 配比空间中，**`20%` 3D : `4%` VL-Guard : `76%` Non-3D General+Tools** 是明确的倒 U 型最优点；将多轮长轨迹 3D 剂量推高至 `32%` 与 `45%` 会强化长程反复修补倾向，使沙盒超时率从 **`36.7% (11/30) → 40.0% (12/30) → 70.0% (21/30)`** 单调恶化。

---

## 2. 分布式训推八大深坑（Traps #1–#8）逐字节/张量/报文取证与根治 `[VERIFIED FACT]`

在将本地 `Slot 0` 的 `76` 模块配方迁移至分布式 Megatron-SWIFT `1×8×H100`（`LoRA v4` 与 `LoRA v5`）并上线 vLLM `0.32` 评测的过程中，我们遇到了一个极具迷惑性的反常现象：**尽管 `LoRA v5` 精确对齐了 `76` 个目标模块、`18.96%` 3D SUP 占比、零重复行与 `<=4,096` tok 单轮思考上限，它在 `Frozen-30` 盲评中却以 `2G:0S:15B (-76.5%, p=0.0023)` 惨败给 `Slot 0`！**

零 GPU 纯离线对全部 7 个检查点目录、全部 `76` 个更新权重矩阵及 `6,637` 轮线上 `/v1/messages` 交互报文（`wire_turns.jsonl`）做逐字节差分后，我们完整定位并封堵了 **Traps #1–#8**：

### 2.1 Traps #1–#6 与 #8（模块映射、导出 schema、静默去重与多面板评测头）
1. **Trap #1（Megatron-SWIFT `freeze_vit` 正则绕过与 HF/Megatron 命名断层）**：
   - 在 Megatron-SWIFT `tuners/base.py` 中，`freeze_vit=True` 与 `freeze_aligner=True` 的排除正则**仅在 `'all-linear'` 位于 `target_modules` 时生效**；若直接传裸后缀 `["qkv", "proj", "linear_fc1"]`，适配器会静默打入 `visual.blocks.*.attn.{qkv,proj}` 与 `visual.merger`！
   - 反之，若传入 HuggingFace PEFT 模块名（`linear_attn.`、`self_attn.`、`q_proj`、`k_proj`、`v_proj`、`o_proj`）或正则元字符，Megatron `mcore_bridge` 会匹配到 **`0` 个层**——因为在 `mcore_bridge`（`qwen3_next_gdn.py`）中，`GatedDeltaNet` 实际挂载在 `decoder.layers.<i>.self_attention` 下。
   - **唯一精确 `1:1` 映射（`44` 个 Megatron 模块 ↔ `76` 个 HF 模块）**：
     ```python
     UPPER12_GDN = (48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62)
     TARGET_MODULES_MCORE = ["linear_qkv", "linear_proj"] + [
         f"layers.{i}.self_attention.out_proj" for i in UPPER12_GDN
     ]
     ```
     合并后实测：`333/333` ViT+Aligner 张量、`192/192` LLM Dense MLP 张量与 `36/36` 早中层 GDN（`L0..L46`）均为 **`0`-bit 改动**。
2. **Trap #2（合并检查点漏导 `mtp.*` 权重致 vLLM 投机解码崩溃）**：Megatron `--merge_lora true` 导出 `54 GB` 主干权重时遗漏 `mtp.*` 张量，却在 `config.json` 中保留 `mtp_num_hidden_layers: 1`；开启 `speculative_config(method="mtp")` 即报 `KeyError: 'mtp.fc.weight'`。起服前须自动校验 `model.safetensors.index.json` 中是否存在 `mtp.*`。
3. **Trap #3（平台隐式 `0.7/1.0/2.0` `loss_scales`、`5%` 自动切 Val 与 `Swift 4.6.2` PyArrow IPC 缓存）**：默认预设会将 `reasoning/content/tool_calls` 设为 `0.7/1.0/2.0`（制造 `2.86×` 梯度倾斜）并偷偷切走 `5%` 样本；必须显式锁定 `1.0/1.0/1.0` Uniform CE 与 `split_dataset_ratio=0.0`，并用 `pyarrow.ipc.open_stream` 直读 `.arrow` 流以兼容 `datasets 4.x` 的 `_type: "List"/"Json"` 缓存校验。
4. **Trap #4（物理 GPU 掉出 PCIe 总线 `8 → 7` 卡预检与弹性满配回收）**：单卡硬件掉线会导致 `TP=4×2` 建组挂死；调度门禁须拦截可见卡数 `<8` 的降级节点，健康 8 卡节点强制满配 `instance_count = 8 // tp`，并用独立 `finally` 块保证完事归零 `0 MiB`。
5. **Trap #5（`data-convert` 按 `messages` 哈希静默去重）**：即便顶层 `uuid` 不同，相同 `messages` 的过采样副本仍被静默删行（`2,198 → 2,139`，吃掉 `59` 条 3D 样本）；数据包必须坚持 **`100%` 唯一任务（`max_exposures == 1`）**。
6. **Trap #6（未加层号前缀的 `"out_proj"` 击穿全部 `48` 层递归 GDN）**：全开 `48` 层 GDN `out_proj` 使总权重扰动 `||ΔW||_F` 膨胀 **`+64.3%` (`0.2195 → 0.3606`)**，破坏早中层长程状态记忆。
7. **Trap #8（多面板 HTML 评测头误读 `anim_chg_pct` 掩盖静态交互差分）**：`2×2` 面板中 Panel-2 测交互控件状态变化（`t2_chg_pct`），Panel-3/4 测时间动画变化（`anim_chg_pct`）；标题优先读取 `anim_chg_pct` 曾使纯交互无自转场景被误标为 `diff=0%`，现已拆分为两个正交指标前置读取 `t2_chg_pct`。

### 2.2 Trap #7a（P0 推理服务缺陷）：缺失 `generation_config.json` 触发 `top_k=-1` 全词表无截断 `3.2×` 复读坍缩
对 7 个检查点目录逐文件比对发现了一个 **`100%` 完美分割两组队列**的物理差异：
- `Base` 与 `3/3` 个本地 `ms-swift` 合并目录（`Slot 0/1/2`）均保留完整的 **`generation_config.json`**（`temperature: 1.0, top_k: 20, top_p: 0.95, eos_token_id: [248046, 248044]`）；
- **`3/3` 个 Megatron-SWIFT `checkpoint-*-merged` 目录（`bench-16`、`LoRA v4`、`LoRA v5`）全部静默遗漏了 `generation_config.json`！**
- 由于 Agent 客户端在 `/v1/messages` 请求中只传 `max_tokens=32000` 与 `effort="medium"` 而**不显式传 `top_k`/`top_p`**，vLLM 在缺失 `generation_config.json` 时退化为 **`top_k=-1, top_p=1.0` 全词表 `248,320` token 无截断采样**！

对 `Frozen-30` 全部 **`6,637` 轮**线上报文审计直接证实了其灾难性后果：

| 同硬件评测臂（`30` 题） | `generation_config.json` | 总交互轮数 | `>=20K` 字符长思考尖峰 | 严重复读死循环轮数 (`REP_RE`) | 命中 `32K` 输出截断次数 | 总输出 Tokens | 沙盒超时题数 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | **存在 (`top_k=20`)** | `1,210` | `67` | **`22`** | `9` | `2.68M` | `14 / 30` |
| `Slot 0` (`20%` 3D) | **存在 (`top_k=20`)** | `1,383` | `69` | **`23`** | `14` | `2.71M` | `11 / 30` |
| `Slot 1` (`32%` 3D) | **存在 (`top_k=20`)** | `1,432` | `65` | **`22`** | `17` | — | `12 / 30` |
| `LoRA v4` (`32%` 3D) | **缺失 (`top_k=-1`)** | `1,232` | **`120` (`1.8×`)** | **`72` (`3.2×`)** | **`30` (`2.1×`)** | — | **`23 / 30`** |
| `LoRA v5` (`19%` 3D) | **缺失 (`top_k=-1`)** | `1,380` | **`134` (`1.9×`)** | **`74` (`3.2×`)** | **`34` (`2.4×`)** | **`4.32M` (`+59%`)** | **`19 / 30`** |

逐案报文可见：一旦上下文越过 `~45K–61K` token（复读发作中位输入长度为 `61,604` tok），无 `top_k=20` 截断的词表尾部噪声积累直接触发多语种乱码与括号复读坍缩（如蜗轮蜗杆减速器第 33–39 轮坍缩为 `(109 (109 (109...`、`(tip-tip (tip-tip...`，最终磁盘仅留初测的 `12` 面方块）。当通过 `wise_ft_merge.py` 补齐 `generation_config.json`（`top_k=20, top_p=0.95`）并施加子空间阻尼后，同集严重复读轮次由 **`44` 轮骤降至 `2` 轮（`-95.5%`）**！所有推理入口现已加装 fail-closed 预检（`verify-serving-ckpt`），缺失 `generation_config.json`、`top_k <= 0` 或 `chat_template.jinja != tokenizer_config.json["chat_template"]` 直接拒绝起服。

### 2.3 Trap #7b（P0 训练期优化几何倒挂）：融合 `linear_qkv` + `TP=4` `RowParallelLinear` 引发 `3.29×` 上层 GDN 能量爆炸
即便完全排除推理配置缺陷，对 `LoRA v5` 与 `Slot 0` 全部 **`76` 个相同权重矩阵**逐层计算 `||W - W_base||_F^2` 能量分布，仍揭露了 **`8.6×` 的结构性优化倒挂**：

| 模块组（完全相同的 `76` 个 HF 矩阵） | 矩阵数 | 本地 PEFT `Slot 0` 平方能量占比 (`sum_sq`) | 分布式 Megatron `LoRA v5` 平方能量占比 (`sum_sq`) | `v5 / Slot 0` 能量比 |
| --- | ---: | ---: | ---: | ---: |
| **`upper_gdn_out_proj`（`L48–L62` 上层 12 个 GDN 状态输出）** | `12` | `23.7%` (`0.01144`) | **`49.1%` (`0.03761`)** | **`3.29×` 剧增** |
| **`full_attn_o_proj`（`16` 个全注意力输出层）** | `16` | `23.2%` (`0.01119`) | **`38.0%` (`0.02909`)** | **`2.60×` 剧增** |
| **`full_attn_q_proj`（`16` 个 Query 投影）** | `16` | **`43.8%` (`0.02112`)** | **`10.5%` (`0.00804`)** | **`0.38×` 饥饿** |
| `full_attn_k_proj` + `v_proj` | `32` | `9.2%` (`0.00446`) | `2.4%` (`0.00186`) | `0.42×` |
| **总计（`L0–L47` vs `L48–L63` 深度能量比）** | **`76`** | **`49.9% : 50.1%`（深度均衡）** | **`31.3% : 68.7%`（高层过载）** | 总能量 **`1.59×`** |

**机理与根治**：本地 PEFT 为 `Q, K, V` 分配 `3` 个独立 `r=32` 适配器（合计 `96` 秩），而 Megatron 将 `[Q, K, V]` 融合为单个 `r=32` 的 `linear_qkv` 瓶颈（容量缩至 `1/3`），同时 `TP=4` 下的 `RowParallelLinear`（`out_proj` 与 `o_proj`）获得跨分片有效秩放大，叠加 `min_lr=1e-6` 未归零尾步（`Slot 0` 在末 5 步余弦衰减至 `0.0`），将 `87.1%` 的更新能量灌入了 `upper_gdn_out_proj + o_proj`。**标准修正配方**：训练期使用 `lr=7e-6 → min_lr=0.0`（`25` 步 `1.0` epoch），合并期支持各向异性 **`WiSE-FT` 子空间阻尼**（`--gamma 1.0 --gamma-gdn 0.45..0.55`）精准对齐 `Slot 0` 的层间能量几何。

---

## 3. 双引擎 `LoRA v6`、`chat_template_v3`、`Hard-Eval v2` (`178` 题) 与 `Pure3D-Hard-32` 饱和三角 `[VERIFIED FACT]`

### 3.1 聊天模板四处隐患清理与双引擎 `LoRA v6` 包（`2,000` 唯一行，`15.18M` tok / `5.26M` SUP）
1. **`chat_template_v3_offensive.jinja`**：修复原厂/兼容模板的 4 项隐性缺陷——剥离空助手消息泄漏的字面量 `(no content)`、支持 `role="developer"` 不抛异常、修复 JSON 字符串型 `tool_call.arguments` 被包成 `<parameter=arguments>` 的错位、在未传 `reasoning_effort` 时静默默认 `medium` 的同时严格响应显式传入的 `low / xhigh / none` 与 `message.reasoning` 别名。
2. **Engine 1（Pure-3D 精工引擎，`18%` SUP，均 `7.08` 张审查渲染图/行）**：`0%` 2D、`0%` 低视觉密度 MP4、`100%` 经 `kimi3.2` 独立像素门核准；**彻底物理剔除（Drop，绝不仅置 `loss=False`！）任何含单轮 `<think> > 4,096` tok 的 3D 轨迹**（消除残留在自回归前缀中诱导长思考的 `53K` 字符被掩码漫游段）。
3. **Engine 2（紧预算进攻型 General-GSB 引擎，Gate-L3 技术验真）**：在 `{4500, 5000, 8192}` 紧预算下对基座跑在策略 `Bo4`，仅准入同时满足 `finish_reason == "stop"`、`think <= 0.50 * budget`、`answer >= 300` 字符、跨家族正反序 `AB+BA` 击败基座 **且通过独立 Gate-L3 技术正确性裁判（`technically_correct == True` 且 `score >= 8.0`）** 的样本（宁留高门槛精兵，绝不放行排版漂亮但代码/事实有误的伪简洁回答）。

### 3.2 `Hard-Eval v2` (`178` 题零选择题双语硬基准) 与 `Pure3D-Hard-32` 三角盲评结论
为消除旧评测集的选择题蒙对水分与简单题饱和，我们构建并硬化了 `178` 题 `Hard-Eval v2`（`50/50` 中英配平，`0%` 选择题，相对训练集 `0` 13-gram 泄漏）：
- **`Pure3D-Hard-32`**：`32` 道高耦合 Three.js / 参考图还原 / 参数化 CAD / 雕塑 STL 难题（确定性几何/交互子分 + 双序盲评 GSB）；
- **`Hard-Code-STEM-Exec-50`**：`50` 道可执行代码与科学计算题（防篡改沙盒封装任意 `callable` 入口，空白桩函数 `25/25` 零分拒绝）；
- **`Tools-Hard-36`**：精确参数、无序列表字段与可选工具调用门禁（误放率 `FAR = 0.0%`）；
- **`VL-Hard-Nec-60`**：遮挡图像盲猜准确率仅 **`3.05%`** 的强视觉必要性集，另配 `General-Budget-GSB-60`。

在完全补齐 `generation_config.json` 与模板对齐后，由 `kimi3.2` 对 **`LoRA v6`、`Slot 0` 与 `Base_tmplv2`** 在 `Pure3D-Hard-32` 上执行全盲三方循环位置互换三角评测（共 **`124 / 124` 次多模态调用，`85.5%` 正反序互换一致率**）：
- 三者收敛于统计等价平台（如 `LoRA v6` vs `Slot 0` 为 `13G:5S:13B`，vs `Base_tmplv2` 为 `13G:4S:14B`，`p = 1.0`；仅在复杂机械 CAD / Three.js 局部题材互有胜负）。
- **关键因果启示**：封堵 Traps #1–#8 并净化短思考格式后，仅靠数十条从零提示词现采的教师 3D 轨迹已触及**程序化三维几何资产先验的供给天花板**。要真正突破 `Pure3D-Hard-32` 的复杂造型与材质细节上限，必须把存量数千条博物馆级长程 3D 构建语料（`3DCodeFactory`）安全转化为不带长思考毒性的短思考训练样本——这直接引出了分册 03 的次末态快照阶梯重合成方法。
