# Track 04 · 3D Animation, Parametric CAD & Visual-Code Agents

**代码驱动 3D 动画 / 工业 CadQuery / 高精 2D 视觉 Agent 训练与主动渲染验证**

[← Root Index](../README.md) · [LESSONS.md](../LESSONS.md) · [PAPERS.md](../PAPERS.md)

本专题覆盖 **3D animation（Three.js/Blender）、parametric industrial CAD（CadQuery STEP B-Rep zero-interference）与 interactive 2D visual-code Agent post-training**。主线不是“生成一份能运行的代码”，而是把任务契约、真实工具轨迹、主动渲染/几何验证、外科式轨迹清洗、长上下文训练与独立题族评测闭合成同一套生产系统：active render verifiers 与 anti-cheat audits（`realhard6`）负责揭示假阳性，3D → CAD/2D 四阶段蒸馏负责迁移空间与长程工程能力，3D-Darwin 对 `data_v4_pbr` 的取证负责解释“静态 QA 高分、训后却退化”。文档同时收录 Frontier v3.0 taxonomies、`3d-animation-agent/docs` 与 `configs` 的任务规格，以及 30+ 份受控训练/评测报告。

> **读法 / Evidence discipline**：区分本地实测、文献作者报告、历史方案与后续实证建议。尤其注意：Revision 3 / Option 2 曾定案“384K 不切分训练 + 256K 沙盒”；更晚的 2026-11-29 同监督预算 9B 对照则推荐“256K Native + HCPF-Lite、推理 Static YaRN 1.5×、全参 SFT”。后者是多指标 Pareto 占优的受控证据，但仍是单种子、短训、9B 向 27B 外推，不能倒写成 27B 全量训练已经完成。

## 核心方法论与架构体系 / Core Methodologies & Engineering Architecture

### 1. 以任务有效性为第零层，以 Accepted@1 为主指标

统一顺序是 **T0 题目/资产/公开契约有效性 → 独立测量与 checker 校准 → 教师候选验收 → 训练准入 → 冻结题族上的配对模型比较**。T0 必须证明对象存在、缺陷可复现、公开 observation schema 完整、未修复初态会被拒绝；good / mutant / acceptable-alternative / healthy / forged-state 五类控制分别暴露误拒、漏检、实现过约束、误改与状态伪造。校准样本再分 `calibration_design` 与按 family 隔离的 `calibration_holdout`，checker、容差或裁判提示一变就版本化重跑。

对正式交付题，严格成功不是加权平均，而是合取：

$$
Accepted@1=\mathbb{1}[D\land R\land S\land N\land V_{\min}],\qquad
\overline A_{family}=\frac1F\sum_{f=1}^{F}\frac1{n_f}\sum_{i\in f}A_i .
$$

其中 `D` 为正式交付，`R` 为离线独立重建，`S` 为全部必要动画/几何语义，`N` 为修复与编辑的非目标保持，`Vmin` 为最低可读性。健康控制与缺输入阻断是**单列护栏**，不能靠“原样交付”向 Accepted 送分；unknown 不算成功，报告 `[S/N,(S+U_unknown)/N]`，若上下界足以翻转模型选择则结论为未决。`Functional@1` 仅作开发诊断，NLL、视觉偏好、成本、工具行为均与主指标分账。

统计外推单位是 **family，而非 case、trial、frame 或 token**。同一源资产、母问题、动作语义或变体模板构成连通谱系；同源派生、教师轨迹和隐藏 contract 不得跨 train/dev/test。正式 test 冻结前不跑任何系统；冻结后 native 与学生同 harness、工具、观察、预算、时间窗交错执行。全集默认 `R=1`，dev 用 `R=3` 分解方差，只有 trial 内方差占主导时才可在 test 冻结前统一改为 `R=3`。

### 2. 主动验证栈：从“看结果”升级为“改变状态并测量因果”

| 轨道 | 确定性硬验 | 主动视觉/状态探针 | 不能替代的承诺 |
| --- | --- | --- | --- |
| Three.js | 离线构建、源码/产物哈希、真实浏览器回读、无 CDN、自然 EOS | `renderAt(t)` 冻结时钟、乱序 seek、周期接缝位置与速度、ROI 帧差、完整视频与 640/1280 可读性 | 静帧不证明运动；作者自报 `stable/supported/camera_margin` 不证明独立真值 |
| Blender | 重开 `.blend`，检查对象、材质、相机、灯光与网格健康 | 多视角重渲染、BVH 接触/悬浮图、相机射线遮挡、亮度分位与 PBR 粗糙度/金属度分布 | 零异常不等于无浮空、深穿模、埋地、黑屏或平光 |
| CadQuery | AST 沙盒、CadQuery/OCCT 构建、STEP/3MF/STL/GLB 独立回读、水密 2-manifold、开放/非流形边为零、连通体与部件数 | `BRepAdaptor_Surface` 孔轴表、亚像素 `px/mm` 标尺、HLR 可见/隐藏线叠图、剖视/爆炸图、耦合参数 `--probe` | 不声称切片、实物打印、材料强度或装配公差已获认证 |
| 2D Canvas/SVG/GSAP | 本地依赖、模块/schema、MP4 可解码、禁 WebGL、Canvas/SVG 分别验收 | 共享 2.5D 投影与参考叠图、底层 transform/`getCTM()` 拦截、冻结输入件、隐藏无理数时刻、双视口文字碰撞 | KPI 看板、移动光点或静态零干涉不等于真实机构/叙事能力 |

CAD 的核心硬条件可写为：对全部指定相位 \(p\in\{0,.33,.67,1\}\) 与应分离零件对 \(i<j\)，要求 \(\operatorname{Vol}(B_i(p)\cap B_j(p))=0.0\ \mathrm{mm^3}\)，同时 `Common.IsDone()` 必须成功，失败时以体素与 `BRepExtrema` 兜底，不得把失败求交当成零干涉。包络、体积、点探针、Voxel IoU/Chamfer 与真值装配位姿联合测形状；修改 `DEFAULT_PARAMS` 后必须出现预期尺寸/体积响应且至少三个耦合子件联动，从机制上封死硬编码与“焊死装饰壳”。

2D 机构则直接验证 \(\Delta\theta_B/\Delta\theta_A=-N_A/N_B\)、连杆闭合误差 `≤0.5 px`、roller 包络包含于 slot，并对输入扰动后的输出响应做因果断言。Frontier v3.0 另设 `MAD≥1.5`、六帧最小 `SSIM≤0.985`、变化面积 `≥1.5%`、`1280×720` 与 `1440×900` 文本重叠 `≤10%`，删除允许裁切/重叠的后门；这些阈值须先经本地 good/bad 校准，而非普适定律。

### 3. 统一任务、轨迹与训练账本

每题以 `source_id / family_id / case_id / planned_trial_id` 标识谱系，以 `build / repair / edit / healthy / blocked` 区分任务形态；manifest 明写必要断言、可接受替代、负需求、缺失资产、期望阻断、预算向量和 `not_measured/not_run`。四个交付字段独立记录：`needs_http_server`、`bundle_mode`、`allow_network`、`motion_type`，避免把“离线”“单文件”“多文件源码”“连续运动”混为一谈。

采集端捕获真实 system、tools、逐次请求、压缩后的 messages、图像实际到达与终止原因；训练和推理逐 token 对齐模板、并行 tool results 合并、工具 schema、图片顺序、EOS、`renderAt` 与文件契约。长程段以同一 `task_key` 连接 `compact_before / compact_recovery`，剔除纯 `compact_task` 摘要请求但保留有效摘要轮；工作区状态账本保存 SE(3)、BOM、接口、已完成断言和下一步，单段窗口不封顶累计任务视界。

配比必须同时报记录数、更新步、输入 token、有效监督 token \(U\)、loss-weighted token、每题曝光、batch reduction 与梯度裁剪。对样本 \(i\) 可记 \(U_i=\sum_t m_{it}\)，真实优化目标近似 \(\mathcal L\propto\sum_{i,t}m_{it}w_{it}\ell_{it}\)，但 token 份额不自动等于梯度份额；`global_batch_size=1` 时更新步机会又是另一本账。禁止用“行数占比”替代有效监督，也不能把 tool×2 错称纯 Agent 决策加权——工具参数里大量是代码。

### 4. 3D → CAD/2D 的四阶段课程与后续实证校正

Revision 3 记录的课程是：**Stage 1** 以未切分 XHS 3D 筑基（64.2% Blender / 34.8% Three.js / 1.0% compact，留出 20%=1,063 任务）；**Stage 2** 以 600 CAD + 600 2D 退火（21.9% Blender / 12.2% Three.js / 22.8% CAD / 22.7% 2D / 2.5% Compact / 17.9% SWE）；**Stage 3** 做 `≤64K` Repair-RL（40% XHS / 25% CAD / 25% 2D / 10% SWE）；**Stage 4** 做 256K on-policy RFT，并回放 20% 384K XHS 与 15% SWE。其迁移逻辑是共享相机/坐标系、模块化工程、`Write→Render→Read→Edit` 与状态续接，而非假设 Three.js 渲染能力天然等于工业 CAD。

历史 Option 2 的 384K 配置为 Static YaRN 1.5×、`max_position_embeddings=393216`、原生 262144；256K 沙盒用 208000/80% 自动压缩、32768 输出、16384 工具回包和 `MAX_PIXELS=401408`。2026-11-29 的后续对照把生产建议改为 **256K Native + 100% 监督守恒 HCPF-Lite + 全参 SFT，超长推理再零样本挂 Static YaRN 1.5×**。因此四阶段的“能力顺序”仍可复用，具体窗口和配比必须在 27B Canary 上重新冻结，不能混用两个时代的配置名。

### 5. Frontier v3.0 与 3D-Darwin：难任务生产和轨迹净化双闭环

Frontier CAD 以 C-F1 混合工程图/去姿态 STEP（40%）、C-F2 多相位机构（25%）、C-F3 微扰多视图 0-STEP 逆向（15%）、C-F4 长程 ECO/多故障修复（20%）取代喂公式小件。常规准入为 `≥8` 零件型（C-F3 可 `≥6`）、`≥10` 放置实例、`≥200` B-Rep 面、`≥6` 类 OCCT 操作；C-F2 至少三个运动件、四相位零干涉和两组耦合探针。2D 以统一透视、真实求解器、多幕视差、对象恒常数据叙事和 256K 外科修复五类原型构成 25/25/18/12/20% 配额，要求 `≥6` 实质 ES 模块、1,500–3,500+ LoC、12–24 秒、`≥3` 幕与 3–5 个深耦合控件。反饱和过滤淘汰 Base≥0.70 或教师过轻采样高分的题，而不是把轮数本身当难度真值。

3D-Darwin 把清洗变成四级成本漏斗：**Stage 1** AST/轨迹拓扑拦截巨石脚本、孤儿续尾、尾循环与暴力覆写；**Stage 2** 以无头场景图、BT.709 光度直方图、相机可见度及 DINOv2/Depth/SigLIP 做零 API 遥测；**Stage 3** 对每个 `(Render_t,Critique_{t+1},CodeDiff_{t+1},Render_{t+1})` 计算 \(\Delta Q_t=Q_{t+1}-Q_t\)，区分真实视觉修复与盲目自夸/倒退；**Stage 4** 只对约 15–25% 幸存者启用经 Gold-100 校准的 VLM 评审，目标 Spearman `ρ≥0.80`、毒样本 FPR `≤5%`，新清洗算子对好样本误伤 FPR `≤2%`。

动作不是简单留/删，而是 **Drop / Untouch / Clean / Golden-Select**：不可恢复终态硬拒；好轨迹旁路防过洗；错误 assistant 与关联调用原子块可 `loss=False`，但保留排错上下文、有效恢复和有效压缩摘要；L4/L5 只裁剪思考或按真实渲染重写视觉评语，任何代码改动都必须 L7 沙盒重跑。最终以 `S_qual × S_LIMR × S_div` 精选 200–800 条 Golden Seed，次优难例转 Repair-RL；数据版本还须过五通道 NLL、20 步 LoRA micro-canary、10 题 3D 快测和通用 Gate A `<1 pp` 漂移门。

## 关键实证结论与定量定案 / Key Empirical Findings & Quantitative Decisions

### 1. 首版 ReAct 漏斗证明“链路通”，没有证明“配比有效”

[数据构造联合复盘](3d-agent-data-construction-retrospective-20261123/README.md)给出完整漏斗：512 个计划 case、1,536 次 trial、919 个技术候选、254 个初审主候选，最终 249 条；它们仅覆盖 82 个来源内 family、237 个不同 HTML，不是 249 个独立学生难点。任务构成为生成 221、所谓修复 23、局部编辑 5；23 条修复全部是健康控制，真实缺陷修复为 **0**。难度均只是 `prompt_complexity_only`，hard/medium 教师单次技术通过率 85.4%/86.8%，并未建立学生失败边界。

首版 16×H800、180224 长度、10,946 步、batch=1、1 epoch 中，ReAct 仅 249/10,946=**2.27% 更新步机会**。10.98%/12.14% 是 token 曝光口径，且 thinking 0.5 占 ReAct 监督位置 57.3%；若只算正文和工具调用则为 5.00%。249 条含 2,546 张图与 15,722,203 个监督 token，加权后 17,628,294.5 token，但 batch reduction、裁剪与 Adam 使“2.27%”也不能继续冒充精确梯度占比。见 [Fable 独立复算](3d-agent-data-construction-retrospective-20261123/fable-report.md)与[主报告](3d-agent-data-construction-retrospective-20261123/main-report.md)。

### 2. 受控训练与系统消融

| 决策 | 配对证据 | 定案及边界 |
| --- | --- | --- |
| 256K HCPF vs 384K 不切分 | 监督预算 40.87M vs 40.75M；256K LoRA 快 22.4%、吞吐高 52.6%、激活省 20.25 GiB；同一 YaRN 下 >256K NLL 1.2916 vs 1.2996 | [24h 报告](3d-animation-agent/reports/exp-24h-20261129/REPORT.md)推荐 256K Native+全参；9B 单种子短训，27B 仍需小步复核 |
| 全参 vs LoRA | 256K 全参仅慢 7.8%，NLL 降幅 0.1953 vs 0.1396（约多 40%）；>256K action NLL 0.3368 vs 0.3586，live 4/4 无 JS 语法错 | 正式 27B 优先 100% 全参；GDN 的 `A_log/dt_bias/conv1d` 不被 all-linear LoRA 覆盖是机制解释 |
| 10% 五域通用锚点 | 0% 三臂 Live 从 67.5% 降至 45/45/57.5%，`agent_swe_tool` 均 0/8；10% 后 Live 77.5%，该域 100%，保留 99.6% 3D NLL 收益 | 2,879 条填尾隙仍 533 packs、零增量步，仅多 7.8 分钟；通用 NLL 0.7278，不能把 NLL 单独当行为保持 |
| 有界样本 loss 加权 | Raw-U 与 Bounded 均 12/12 更新；同验证集 Bounded NLL `+0.0014`；真实任务技术通过均 0/12 | [Mini-A/B](3d-animation-agent/reports/exp-9b-loss-weight-gpu38-20261129/REPORT.md)不支持推广；既未证有效，也未证普遍无效 |
| 降 reasoning effort 治超时 | 修复 Chromium 后 27B medium 恢复 3/4 看图、均 6.8 次读图，却仍 4/4 超时，均 260.2 轮，单轮 think 最高 100,066 字符 | [同一报告](3d-animation-agent/reports/exp-24h-20261129/result.json)证伪“medium 即可”；硬设 max-turns/收尾预算，并在 SFT 监督验通后干净 EOS |
| Frontier 教师放量 | 27B Base 对黄金代码 NLL 0.4118、真实轨迹 1.0850；教师 4 题 Best-of-2 仅 1/4，单次 1/8=12.5% | 基座可消化不等于教师可盈利；先修两个 CAD 误报与压缩开销，再小批试产 |

### 3. `realhard6`：装配正确性比单件外观更断层

[四方盲测尸检](3d-animation-agent/docs/REALHARD6-AND-3D-TO-2D-CAD-BLUEPRINT-20261127.md)不是“谁 LoC 多”的榜单，而是工具机制的因果取证。T5 上强模型单件 `avg_part=0.7547`，装配却仅 0.0160、0/25 命中；另一模型用 253 轮、609K token、30 次压缩仍只有 0.0087。AGY 以 B-Rep 表面表、工程图标尺、HLR 红线和全对布尔求交达到 **0.9703、25/25**；T2 同样达到 **0.9387、36/36**，对照分别只有 0.0888 与 0.0049。T4 微扰卡盘所有前沿方仍 `<0.16`：AGY 0.1597 虽总装 `iou_full=0.8689`，却因把 60°/120° 烤进局部 STEP、只能被 `iou24` 的 90° 搜索评价而失分，并遭外轮廓对内部涡卷/锥齿致盲。

同一档案还显示长程 3D 的尺度：XHS 三案净轨迹 938K/1,161K/960K token、736/1,005/713 轮、287/359/299 次审图；AGY 两个 Three.js 案以 227K/214K、56/41 轮完整交付。结论不是“少看图更好”，而是**无结构压缩、无像素限流和无解析测量会让 token/轮数膨胀为失忆成本**；真正应保留的是可验证的状态推进。历史 `hell6` 喂闭式公式的高分及旧 Canary 的假阳性已由该报告正式废止/勘误。

### 4. 数据病理、外部分布与难度定量

- [本地病理审计](3d-sft-data-cleaning-agent-20261207/01_local_3d_data_pathology_and_qa_gaps.md)：`data_v4_pbr` 35,614 train、178.17M 监督 token、4,275 条 3D、7,542 张绑定图，父库语义 QA 4.51/5、P0=0；最佳学生却在 Blender 从 16/16 降至 10/16、VLM 5.81→4.00、GSB −43.8%，放宽 3600 秒也仅 12/16，通用 Gate A 相对前一检查点再跌 30 pp。
- 同一取证定位机制：415/747=55.6% 多轮样本在省略图后监督视觉评论；744/747=99.6% 是孤儿压缩续尾；786/786 Blender 先验无相机、无灯、无 render；`<think>` 占 68.45% 监督 token；1,058 个报错工具调用仍 `loss=True`。纯色规则命中 0/400，而亮度/对比度抓到 10/400 近黑与 7/400 灰平图。静态文本 QA 因而不可能替代执行、渲染和轮级因果审计。
- [2D/CAD 样本研究](cad-2d-sample-study-and-taxonomy-v2-20261126/README.md)：27B Base 简单 6–15 面 CAD 已 9/12，但 2D `visual_craft=3.00/5`、HUD 3.33/5、超时 50%；BenchCAD 40 件中 YZ/XZ 起草分别 40%/32.5%，即 **72.5% 非 XY**。这解释为何 v3 用 `XY35%/XZ35%/YZ30%` 纠偏，而非继续堆 XY 拉伸件。
- 外部真实分布也否决“单文件小球动画”代表 2D：12 个高端网页中位 192.4 KB、762 标签、24 个资产，`clip-path` 75%、平滑滚动 66.7%；MotionGraphicsBench 100 题有 714 条验证函数，ease 63%、hold 49%、rotate 49%、pivot 29%；Webdev 15 题平均 4.5 个里程碑、387 项检查。对应机读统计见 [sample analysis](cad-2d-sample-study-and-taxonomy-v2-20261126/sample_study_2026_analysis.json)。
- [公开基准边界](3d-and-cad-benchmarks-datasets-27b-boundaries-20261125/README.md)建议借验收而非整库倾倒：BenchCAD 17,900 程序/106 工业族适合家族隔离 OOD；Zero-To-CAD-100k/1M 提供高操作覆盖 Apache-2.0 种子；NC/SA、AGPL 或无 LICENSE 项目只作受限评测、方法参考或洁净室重写，不能默认入商训。
- 小样本功效须先算：12 family 的配对差标准差约 0.25–0.35 时，[Opus 审查](3d-agent-evaluation-system-20261122/opus-report.md)估 MDE 22–30 pp，真实 +10 pp 的检出率约 18%；通式为 \(MDE\approx(z_{.975}+z_{.80})\sigma_\Delta/\sqrt F\)。因此 12×4=48 case 只能判大效应与关键回归，不能细分冠军；50% 若仅 12 独立单元，Wilson 95% 区间约 25.4%–74.6%。

### 5. 五域 `domain_split_v5` 沙盒合成、`1×8×H100` (`21.75 min`) 外科式 76 模块 LoRA、训推 Traps #1–#8 与次末态快照阶梯（2026-12-26）

- **五域专用契约（`710–845` tok，`0%` 2D）与跨家族像素去水**：笼统通用防错提示词（`universal_v4`）在 `64 vs 64` 沙盒 A/B 中零净增益（`28 vs 29`, McNemar `p=1.0`）且拖慢 `P90 +9.2m`；改按真实容器事实（8 大暗坑 `T1–T8`）与 `<10s` 单次探针拆分为 `H1..H5` 后，`Flash v5` 中位耗时降 **`-48%` (`24.3m → 12.6m`)**、`det_ok` 升至 **`96.9% (31/32)`**，强审美教师 `Kimi v5` 洁净入训率由 **`0/12 (0%)` 解锁至 `37.5%` (`5/8` 题)** 并在位置互换盲评中以 **`7G:0S:1B` (`100%` 互换一致)** 横扫 `Flash v5`。同时抓出单臂 `glm-5.4` 绝对打分 **`86.4% (19/22)` 视觉虚高**（强制串联独立 `kimi3.2` 盲审像素门），导出阶段剥离哨兵块实现 `6,791B` 裸学生 `system` 零字节残留，并对 `kimi-k3.1-pro` 原生 `71.5%` 空 `<think>` 工具轮置 `loss=False`。见 [01 · 五域锦标赛](domain-split-3d-synthesis-and-snapshot-ladder-20261226/01_wish16_non_separation_and_domain_split_v5_tournament.md)。
- **单机 `1×8×H100` (`TP=4, PP=1, DP=2`) `21.75 min` 闭环、`20%` 3D 剂量最优解与 Traps #1–#8 根因尸检**：单机 8 卡 H100 `25` 步 `64K` 装箱 LoRA 含 `54 GB` BF16 合并仅需 **`21.75 min`**（较 `2×A100` 快 `8.19×`，避免双机 `+61.5%` 卡时损耗）。同硬件五臂四支柱评测确证 **`Slot 0` (`20%` 3D : `4%` VL : `76%` Non-3D，`76` 模块 = `16` 全注意力 + 上层 `12` GDN `L48..L62` `out_proj`，`333/333` ViT+Aligner `0`-bit diff)** 为生产冠军：`Frozen-30` **`40.0% → 53.3% (+13.3 pp)`**（`HTML-3D` **`+40.0 pp`**）、双家族盲评 **`12G:4S:7B` (`13/13` 同向、`0` 反转)**、`Tools 24/24`；3D 剂量升至 `32%/45%` 时超时单调恶化（`36.7% → 40.0% → 70.0%`）。逐字节/张量/报文（`6,637` 轮）差分彻底封堵 **Traps #1–#8**：尤其是 **Trap #7a**（Megatron `checkpoint-*-merged` 静默漏导 `generation_config.json` → vLLM 退化为 `top_k=-1, top_p=1.0` 全词表采样 → `>45K` 上下文严重复读轮次暴增 **`3.2×` [`22–23 → 72–74`]**，补齐+阻尼后 **`44 → 2 [-95.5%]`**）与 **Trap #7b**（融合 `linear_qkv` + `TP=4` `RowParallelLinear` + `min_lr=1e-6` 致 `upper_gdn_out_proj` 能量飙至 **`49.1% [3.29×]`**、`q_proj` 饥饿至 `0.38×`，经 `min_lr=0.0` + 各向异性 `WiSE-FT` 修复）。见 [02 · H100 外科式 LoRA 与 Traps #1–#8](domain-split-3d-synthesis-and-snapshot-ladder-20261226/02_h100_surgical_lora_traps_1_to_8_and_dual_engine_v6.md)。
- **双引擎 `LoRA v6`、`Pure3D-Hard-32` 饱和三角与 `3DCodeFactory` 次末态 `S0→Edit→S1` 快照阶梯重合成**：`LoRA v6`（物理剔除单轮 `>4,096` tok 长思考样本 + Gate-L3 验真紧预算 `Bo4` + `chat_template_v3`）在 `Pure3D-Hard-32` 三角盲评（`124/124` 次调用）中与 `Slot 0`、`Base_tmplv2` 收敛至统计等价（`~13G:5S:13B`），证明纯提示现采轨迹已触及几何资产先验上限。对 `3DCodeFactory` 全量 `28,602` 行 / `5,857` 条完整轨迹普查证伪原生短思考筛选（**`max_think <= 8,192` 存活率为 `0 / 5,857 = 0.00%`**，`39.2%` 为 `compact_task` 摘要轮，Three.js `98.6%` 直接兼容 `three@0.187.0` 而 Blender `95.0%` 卡于 `4.2→3.4.1` BSDF v2 端口改名）；三家族会审收敛出 **断网 Docker 回退 `k ∈ {1,2,3,5,8}` 提取 L1 可渲染次末态 `S0` + 目标模型在策略 `medium` 动作锚定前向 `<think>` + 魔数 MIME / `G1` (`>=80%` 标识符接地) / `G2` (区间跨度算术) / `G3` (`apply_edits(S0)==S1` + `>=4` 渲染图回读)** 管线（代码与门禁已闭环，三臂 `1.00`-epoch H100 训练待跑）。见 [03 · 次末态快照阶梯重合成](domain-split-3d-synthesis-and-snapshot-ladder-20261226/03_penultimate_snapshot_ladder_short_cot_resynthesis.md)。

## 负控实验、证伪假设与反模式避坑 / Negative Controls & Falsified Hypotheses

1. **“能跑/平均分高就成功”被证伪。** 初版 8 个修复/编辑 fixture 中 5 个未完成目标即通过；逐项源码审计只有 3 个真实成立的起始缺陷，另有 3 个 brief 与 fixture 不符、1 个目标含糊、1 个公开字段缺失。替代闸门是先做 T0，再让 good 必过、mutant 必拒、alternative 不误杀、healthy 不误改、forged-state 被交叉测量识破；必要项未测即不得 Functional 通过。见[最终复核](3d-agent-evaluation-system-20261122/opus-synthesis.md)。
2. **自报状态与稀疏定帧不是独立测量。** 一批 320 case 的 1,312 条断言全部读 Agent 自报状态；64 case 的 128 条断言在未命中固定时刻时直接 `return true`。摩天轮只看角度非零，漏掉 5.8 秒跳变后静止；替代物是真实对象矩阵/时钟/像素、接缝两侧速度与完整时间窗。best-of-3 会放大这种假阳性，而非修复它。
3. **pass@3、最快轨迹、更多轮/图/token 都不是 Accepted@1。** 同题三次把覆盖率从约 27–50% 抬至 66%，但 161/211 主候选按最短墙钟选出；采集后定帧/640 门禁又排除 384 条技术候选，其中至少 73 条源于健康 fixture 自身漂移。改为预注册“第一条完整合格轨迹”或质量选样，报告首次合格与第几次合格，失败轨迹可作恢复上下文但不得整体混入正样本。
4. **行数、token 曝光与训练 loss 都不能替代优化剂量或任务收益。** 首版 ReAct 的 12.14% 与 2.27% 回答不同问题；Round 2 单轮占 65.8%×2ep 还把多轮拖成首轮空想超时。 Bounded 加权虽用 \(w_i^0=clip((65536/\max(U_i,2048))^{1/4},0.55,2.55)\) 并令 \(E_U[w]=1\)，真实技术通过仍 0/12。替代物是同输入/图片/更新预算的 A/B、无加权 NLL、分轨 Accepted@1 与通用行为门。
5. **直接混灌外部“强轨迹”曾造成契约崩溃。** 9B 最终 30 题中，内联率 20/30→7/30、硬检查 5/30→0/30、超时 7/30→11/30；多文件、切片、步数与曝光同时变化，因此能否决照抄配方，却不能把伤害单独归因于 Blender 或“无 EOS”。历史 L3=0% 的依据是 217 分片仅 3 条完整 Three.js 主轨且文本已 302K–350K token；后续 384K 方案改变了窗口条件，不应把历史 0% 永固化。
6. **“导出成功”不等于监督正确。** 真实审计复现了图文由 `[A,I,B]` 错排成 `[A B,I]`、坏 JSON 变无参 Write 且可训、数学符号思考被当空思考、被掩末轮放行、剥尾消息未同步图片等。600/600 SWE 回放以提交工具结束，XHS 25 工具与自产/评测 6 工具也不一致。整改后以 39 项 pytest 与 9/9 2D 反例回归通过为 Gate 1；缓存还须绑定权重、模板、effort、像素和 verifier 指纹。见[联合管线审计](three-track-pipeline-alignment-audit-20261126/README.md)。
7. **静态 QA 高分和单条“看起来没错”不代表正边际收益。** 4.51/5 与 Blender −43.8% 并存；单轮 3D 即使技术通过 28/30，复杂视觉仍约 5.3–6.1。替代机制是逐轮 `loss_mask`、真实视觉 Call Gain、按基座难度与学习影响选种、独立 Three.js/Blender 配比及五域通用 Live 门，禁止全库 LLM 盲改代码。
8. **环境修复与推理档位不能混为模型能力。** 早期 core20 全零受缺失 Chromium 共享库污染；修复后 medium 仍 100% 超时，才证伪降档方案。另一处旧主报告曾误判训练默认 medium，联合复核模板证明不显式传参即默认 `xhigh`。所有负结论先冻结环境指纹、库依赖、预算和模板，避免把 infra error 记 0 或把未运行臂当失败。
9. **高 VLM 分也可被 Reward Hacking。** 透视分裂展柜曾获视觉 1.00/均值 0.910，假机构靠静态零干涉获 0.960，发光拓扑玩具获五维 1.000；机理分别是物件清单裁判、静态门无法识别焊死、任务天花板饱和。替代物是共享投影+叠图、主动拨动运动副、双基线反饱和及永久剔除静态 KPI/移动点伪高难。

## 本专题完整报告索引 / Complete Track Report Index

以下链接均以本文件为基准；索引保留历史报告以便追踪裁决演变，不代表每份旧方案仍生效。

### A. 跨报告研究、审计与蓝图

| 文档 | 核心内容 |
| --- | --- |
| [五域 `domain_split_v5`、`1×8×H100` 外科式 76 模块 LoRA 与次末态快照阶梯总纲（2026-12-26）](domain-split-3d-synthesis-and-snapshot-ladder-20261226/README.md) | 四大新生产方法架构、证据分级与 Stage 0–D 跨环节硬门禁矩阵 |
| [01 · `wish16` 不分离尸检与五域 `domain_split_v5` 双教师锦标赛](domain-split-3d-synthesis-and-snapshot-ladder-20261226/01_wish16_non_separation_and_domain_split_v5_tournament.md) | 容器 `T1–T8` 暗坑、`H1..H5` 契约、`-48%` 加速、`7G:0S:1B` 盲评与 `86.4%` 单裁判虚高去水 |
| [02 · `1×8×H100` `21.75 min` Surgical-76 LoRA、Traps #1–#8 尸检与双引擎 `LoRA v6`](domain-split-3d-synthesis-and-snapshot-ladder-20261226/02_h100_surgical_lora_traps_1_to_8_and_dual_engine_v6.md) | `Slot 0` `+13.3pp` / `12G:4S:7B`、`generation_config.json` `top_k=-1` `3.2×` 复读坍缩、`3.29×` GDN 能量倒挂与 `Hard-Eval v2` |
| [03 · `3DCodeFactory` 全量普查与次末态 `S0→Edit→S1` 快照阶梯短思考重合成](domain-split-3d-synthesis-and-snapshot-ladder-20261226/03_penultimate_snapshot_ladder_short_cot_resynthesis.md) | `0/5,857` 原生短思考证伪、Three.js `98.6%` vs Blender BSDF v2 鸿沟、Docker 回退 `S0` 与 `G1–G3` 门禁 |
| [数据构造联合复盘](3d-agent-data-construction-retrospective-20261123/README.md) | 249 条 ReAct 的分布、剂量与归因边界 |
| [数据构造主报告](3d-agent-data-construction-retrospective-20261123/main-report.md) | 采集漏斗与任务类型偏差 |
| [Fable 独立复算](3d-agent-data-construction-retrospective-20261123/fable-report.md) | loss、路径、记忆与门禁后移取证 |
| [评估体系联合汇总](3d-agent-evaluation-system-20261122/README.md) | Accepted@1、题族与 paired protocol |
| [评估主报告](3d-agent-evaluation-system-20261122/main-report.md) | 六层证据与现有检查器漏洞 |
| [Astra 独立评估](3d-agent-evaluation-system-20261122/astra-report.md) | 本地预检、文献与最小评估系统 |
| [外部评估报告一](3d-agent-evaluation-system-20261122/external-report.md) | 分层验收、资源预算与 OOD 建议 |
| [外部评估报告二](3d-agent-evaluation-system-20261122/external-report-2.md) | 校准拆分、MDE/power 与停止规则 |
| [外部报告二校对](3d-agent-evaluation-system-20261122/external-report-2-review.md) | 对建议、未知项与采纳范围的校正 |
| [Opus 独立审查](3d-agent-evaluation-system-20261122/opus-report.md) | fixture 逐题复算与统计功效 |
| [Opus 证据复核](3d-agent-evaluation-system-20261122/opus-synthesis.md) | T0 优先级与最终归属修正 |
| [公开基准与 27B 边界](3d-and-cad-benchmarks-datasets-27b-boundaries-20261125/README.md) | 3D/CAD 基准、数据集和许可矩阵 |
| [动画方法与技术选型](3d-animation-methods-and-technique-selection-20261121.md) | 运动、物理干预、镜头与视觉反馈 |
| [3D-Darwin 总纲](3d-sft-data-cleaning-agent-20261207/README.md) | 清洗 Agent 总裁决与全套导航 |
| [00 · GAIR 事实核查](3d-sft-data-cleaning-agent-20261207/00_gair_factcheck_and_opensource_inventory.md) | 一手来源、规模与协议勘误 |
| [01 · 本地数据病理](3d-sft-data-cleaning-agent-20261207/01_local_3d_data_pathology_and_qa_gaps.md) | `data_v4_pbr` 全量取证 |
| [02 · GAIR 机制深拆](3d-sft-data-cleaning-agent-20261207/02_gair_nlp_data_agents_deep_dive.md) | DataEvolve/ProX/LIMI/LIMR/MED |
| [03 · 前沿清洗横评](3d-sft-data-cleaning-agent-20261207/03_frontier_data_cleaning_agents_2025_2026.md) | 可复用、移植与跳过矩阵 |
| [04 · 质量与外科协议](3d-sft-data-cleaning-agent-20261207/04_3d_trajectory_quality_metric_and_surgical_cleaning.md) | L0–L7 漏斗、轮级 mask 与光度遥测 |
| [05 · 可复刻 Agent 规格](3d-sft-data-cleaning-agent-20261207/05_replicable_3d_data_evolve_agent_spec.md) | 四 Agent、schema、CLI 与 Canary |
| [06 · 论文/仓库归档](3d-sft-data-cleaning-agent-20261207/06_local_papers_and_repos_archive.md) | 48 篇论文、13 个参考仓及合规边界 |
| [2D/CAD 样本研究](cad-2d-sample-study-and-taxonomy-v2-20261126/README.md) · [机读统计](cad-2d-sample-study-and-taxonomy-v2-20261126/sample_study_2026_analysis.json) | 九个外部库实拉、能力缺口与 v2 树 |
| [3D→CAD/2D 总蓝图](distill-3d-to-2d-cad-blueprint-20261127/README.md) | 历史 Option 2 与四阶段总配方 |
| [01 · 上下文架构](distill-3d-to-2d-cad-blueprint-20261127/01-sandbox-context-spec.md) | 384K/256K、YaRN、压缩与装箱 |
| [02 · CAD 能力计划](distill-3d-to-2d-cad-blueprint-20261127/02-cad-capability-plan.md) | B-Rep/HLR、逆向装配与几何 RL |
| [03 · 2D 与混训计划](distill-3d-to-2d-cad-blueprint-20261127/03-2d-capability-and-mixing-plan.md) | 透视、真机构、反作弊与 U 配比 |
| [三轨数据工厂汇总](three-track-data-factory-strategy-20261126/README.md) | L1–L4、核心采样族与成本哨兵 |
| [数据工厂主提案](three-track-data-factory-strategy-20261126/main-report.md) | 三轨边界与初版方案 |
| [数据工厂 Astra 审核](three-track-data-factory-strategy-20261126/astra-report.md) | 217 分片、9B 消融与口径修正 |
| [Phase 1/2 并表复盘](three-track-data-factory-strategy-20261126/peer-baseline-phase1-phase2-retrospective-20261126.md) | 单轮上限、短思考与通用锚点 |
| [管线对齐联合审计](three-track-pipeline-alignment-audit-20261126/README.md) | P0 阻断、整改与 39+9 回归门 |
| [管线主审计](three-track-pipeline-alignment-audit-20261126/main-report.md) | 采集、转换、训练与推理断层 |
| [管线 Astra 审计](three-track-pipeline-alignment-audit-20261126/astra-report.md) | 真实样本复现与分母口径 |

### B. `3d-animation-agent`：配置、规范、案例与计划

| 类别 | 精确入口 |
| --- | --- |
| 文档总索引 | [docs/README.md](3d-animation-agent/docs/README.md) |
| Anim2D 分类树 | [v1.1](3d-animation-agent/configs/taxonomies/anim2d_tree_v1_1.json) · [v2.0](3d-animation-agent/configs/taxonomies/anim2d_tree_v2_0.json) · [v3.0](3d-animation-agent/configs/taxonomies/anim2d_tree_v3_0.json) |
| CadQuery 分类树 | [v1.1](3d-animation-agent/configs/taxonomies/cadquery_tree_v1_1.json) · [v2.0](3d-animation-agent/configs/taxonomies/cadquery_tree_v2_0.json) · [v3.0](3d-animation-agent/configs/taxonomies/cadquery_tree_v3_0.json) |
| 统一契约 | [contract_schema.json](3d-animation-agent/configs/taxonomies/contract_schema.json) |
| Frontier 与反作弊 | [FRONTIER v3.0](3d-animation-agent/docs/FRONTIER-2D-CAD-TASK-DESIGN-V3.md) · [realhard6 总档案](3d-animation-agent/docs/REALHARD6-AND-3D-TO-2D-CAD-BLUEPRINT-20261127.md) · [Canary 12/AGY](3d-animation-agent/docs/CANARY-12-AND-AGY-PROBE-REPORT-20261127.md) |
| 版本与交付 | [Option 2 差异清单](3d-animation-agent/docs/OPTION2-VERSION-DIFF-AND-CHANGE-CHECKLIST.md) · [三轨交付规格](3d-animation-agent/docs/THREE-TRACK-DELIVERABLE-SPEC.md) |
| 造数与训练标准 | [DATA-PLAYBOOK](3d-animation-agent/docs/DATA-PLAYBOOK.md) · [STANDARD-PARAMS](3d-animation-agent/docs/STANDARD-PARAMS.md) · [XHS 统一 SFT 标准](3d-animation-agent/docs/XHS-UNIFIED-SFT-STANDARD.md) · [XHS Rubric](3d-animation-agent/docs/XHS-TASK-AND-RUBRIC-SPEC.md) |
| 初始架构 | [architecture.md](3d-animation-agent/docs/architecture.md) |
| 四个案例拆解 | [C1 kinetic](3d-animation-agent/docs/kimi-case-01-kinetic.md) · [C2 speaker](3d-animation-agent/docs/kimi-case-02-speaker.md) · [C3 scroll](3d-animation-agent/docs/kimi-case-03-scroll.md) · [C4 crystals](3d-animation-agent/docs/kimi-case-04-crystals.md) |
| Harness 与参考 | [harness probes](3d-animation-agent/docs/kimi-harness-probes.md) · [reference case](3d-animation-agent/docs/kimi-reference.md) |

| 日期 | 计划文档 |
| --- | --- |
| 11-21 | [夜间采集](3d-animation-agent/docs/plans/2026-11-21-overnight-case-collection.md) · [ReAct 快启](3d-animation-agent/docs/plans/2026-11-21-react-teacher-fast-start.md) · [沙盒蒸馏试点](3d-animation-agent/docs/plans/2026-11-21-sandbox-distillation-pilot.md) · [朴素首版 SFT](3d-animation-agent/docs/plans/2026-11-21-simple-first-sft.md) |
| 11-22 | [通宵 ReAct 采集](3d-animation-agent/docs/plans/2026-11-22-overnight-react-collection.md) · [千条轨迹计划](3d-animation-agent/docs/plans/2026-11-22-scale-to-1000-react-trajectories.md) |
| 11-23 | [首版评测与失败簇](3d-animation-agent/docs/plans/2026-11-23-first-sft-evaluation-and-failure-clusters.md) |
| 11-24 | [新 dev/test 规格](3d-animation-agent/docs/plans/2026-11-24-line-c-new-devtest-spec.md) · [下一批数据](3d-animation-agent/docs/plans/2026-11-24-next-sft-data-plan.md) · [Round 2 训练方案](3d-animation-agent/docs/plans/2026-11-24-round2-27b-data-and-training-plan.md) |
| 11-25 | [Round 3 对齐总计划](3d-animation-agent/docs/plans/2026-11-25-round3-big-picture-alignment-plan.md) |
| 11-27 | [Repair-RL 与 RFT](3d-animation-agent/docs/plans/2026-11-27-post-sft-repair-rl-and-rft-plan.md) |

### C. `3d-animation-agent/reports`：完整实验与失败记录

| 报告 | 主题 |
| --- | --- |
| [报告总索引](3d-animation-agent/reports/README.md) | 全部实验入口与指标口径提醒 |
| [阶段整合总报告](3d-animation-agent/reports/CONSOLIDATED-REPORT-20261127.md) | 2026-11-23～27 决策汇总 |
| [24h 三决策验证](3d-animation-agent/reports/exp-24h-20261129/REPORT.md) · [result.json](3d-animation-agent/reports/exp-24h-20261129/result.json) | 256K/全参/10% 通用/超时 |
| [9B loss 加权 A/B](3d-animation-agent/reports/exp-9b-loss-weight-gpu38-20261129/REPORT.md) · [result.json](3d-animation-agent/reports/exp-9b-loss-weight-gpu38-20261129/result.json) | Raw-U 负控 |
| [训练管线烟测](3d-animation-agent/reports/training-pipeline-smoke-20261121/REPORT.md) | 双样本转换与模板验证 |
| [首版 SFT](3d-animation-agent/reports/first-sft-20261123-001/REPORT.md) · [ISSUES](3d-animation-agent/reports/first-sft-20261123-001/ISSUES.md) | 27B 全参长序列训练与运行问题 |
| [首版配对评测](3d-animation-agent/reports/first-sft-eval-20261123-001/REPORT.md) · [protocol](3d-animation-agent/reports/first-sft-eval-20261123-001/protocol.md) · [ISSUES](3d-animation-agent/reports/first-sft-eval-20261123-001/ISSUES.md) | 训后配对协议、结果与异常 |
| [ReAct SFT 转换](3d-animation-agent/reports/sft-conversion-20261123-001/REPORT.md) | Ready 数据、mask 与监督账本 |
| [Harness 数据溯源](3d-animation-agent/reports/harness-data-provenance-20261124-001/REPORT.md) | 历史上下文与真实请求来源 |
| [one-shot SFT 复核](3d-animation-agent/reports/peer-baseline-one-shot-sft-review-20261121.md) | 万级单轮底座效果 |
| [one-shot vs ReAct](3d-animation-agent/reports/peer-baseline-one-shot-vs-react-final-20261122.md) | 教师契约与轨迹对照 |
| [夜间采集报告](3d-animation-agent/reports/overnight-collection-report-20261122.md) | 采集漏斗与初审 |
| [双模型种子终报](3d-animation-agent/reports/seed-collection-final-report.md) | 首轮种子采集 |
| [one-shot 30 补测](3d-animation-agent/reports/oneshot30-checkpoint10946-20261124-001/REPORT.md) · [xhigh 补测](3d-animation-agent/reports/oneshot30-checkpoint10946-20261124-002-xhigh/REPORT.md) | checkpoint-10946 单轮表现 |
| [DeepSeek 教师 Canary](3d-animation-agent/reports/deepseek-teacher-canary-20261124-001/REPORT.md) | 沙盒教师链路实测 |
| [Round 2 Canary](3d-animation-agent/reports/round2-canary-20261124-001/REPORT.md) | 10 题全链路试产 |
| [Round 2 Line A](3d-animation-agent/reports/round2-line-a-eval-20261124-001/REPORT.md) · [旧 dev 诊断](3d-animation-agent/reports/round2-line-a-eval-20261124-001/old-dev-failure-diagnosis.md) | 基线、空答与 broken delivery |
| [Round 2 Line C](3d-animation-agent/reports/round2-line-c-seeds-20261124-001/REPORT.md) | 2D 与 CAD 冻结种子 |
| [Round 2 前置封口](3d-animation-agent/reports/round2-prep-20261125/REPORT.md) | 阶段 2 开工前阻断项 |
| [Round 2 v3 数据冻结](3d-animation-agent/reports/round2-phase2-curation-20261125/FREEZE-REPORT.md) | `round2-sft-27b-v3` 策展账本 |
| [Round 2 v3 全量评测](3d-animation-agent/reports/round2-v3-full-eval-20261126/REPORT.md) · [放宽窗口对照](3d-animation-agent/reports/round2-v3-relaxed-eval-20261126/REPORT.md) | 全参与超时窗口消融 |
| [CAD Phase 0](3d-animation-agent/reports/cad-print-seed-baseline-20261125-001/REPORT.md) | 简单件、轴向与 OCCT 基线 |
| [Eval v3 重评](3d-animation-agent/reports/eval-v3-devtest-v2-20261125-001/REPORT.md) | 新 devtest 与历史基线重算 |
| [学生 CoT 投影](3d-animation-agent/reports/student-cot-projection-exp-20261125-001/REPORT.md) · [off-policy 问题](3d-animation-agent/reports/student-cot-projection-exp-20261125-001/COT-PRUNE-OFFPOLICY-ISSUE.md) | NLL 体检与二次压缩副作用 |
| [XHS 单轮 vs 长程](3d-animation-agent/reports/oneshot-vs-longhorizon-3dcodefactory-20261126/REPORT.md) | 3DCodeFactory 策略拆解 |
| [XHS core20 长程评测](3d-animation-agent/reports/xhs-threejs-eval-core20-20261126/REPORT.md) · [3600s 原生基准](3d-animation-agent/reports/xhs-threejs-eval-core20-20261126-3600s-noprefix/REPORT.md) | 留出集、超时与视觉闭环 |
| [XHS 分段/视觉 token 审计](3d-animation-agent/reports/xhs-threejs-segment-audit-20261126/REPORT.md) | 压缩段与图片分布 |

---

**执行优先级 / Operating rule**：先修题与契约，再校准验证器；先跑 native、健康/阻断和基线对照，再按学生可重放失败造数；先做真实执行、渲染与轮级清洗，再按有效监督和更新预算配训练；最后用 family-paired Accepted@1、五域通用 Live、独立 OOD 与完整资源账共同放行。任何单一 loss、截图、VLM 总分、pass@k、行数或“教师很强”都不足以跨越这道门。
