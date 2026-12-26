# 01 · Why Generic Cross-Modal Harnesses Failed (`wish16` Forensics) & the 5-Domain Split `domain_split_v5` Dual-Teacher Tournament

**通用跨模态 Harness 不分离尸检、开源 3D/CAD/Blender 技能吸收、八大容器暗坑与五域 `domain_split_v5` 双教师沙盒锦标赛（2026-12-26）**

[← Report Index](README.md) · [Track 04](../README.md) · [Next: H100 Surgical LoRA & Traps #1–#8 →](02_h100_surgical_lora_traps_1_to_8_and_dual_engine_v6.md)

---

## 1. `wish16` (`64 vs 64`) 不分离取证：为何笼统通用防错提示词零净增益？ `[VERIFIED FACT]`

在切入分域架构之前，我们在 `16` 道四模态视觉/3D 代表题（Three.js 交互 3D、2D Canvas/SVG、参数化/雕塑 STL、科学动画 MP4；每题 `Bo4 = 64` 次完整容器 rollout）上对单块式跨模态通用系统提示词（`universal_v4`，堆叠通用 `edge_case_guard` 防错口号与统一检查清单）与零提示裸跑基线（`bare_baseline`）执行了逐轨迹配对审计：

| 指标（同题 `16` 题 × `Bo4 = 64` rollouts） | `bare_baseline` | `universal_v4`（通用跨模态 Harness） | 配对差异与统计结论 |
| --- | ---: | ---: | --- |
| 最终洁净准入数（`ADMITTED_CLEAN`） | `29 / 64` (`45.3%`) | `28 / 64` (`43.8%`) | **无统计分离（McNemar `p = 1.00`）** |
| 单题 `P90` 墙钟耗时 | 基线 | **`+9.2 min` 恶化** | 通用检查口号显著拉长自检回环 |
| STL 轨道平均交互轮数 | `55.8` 轮 | **`73.5` 轮（`+31.7%`）** | 模型在陌生容器命令试错与过度复检上空转 |
| 上下文蒸馏剥离后 `<think>` 悬空规则引用 | `0 / 64` (`0.0%`) | **`11 / 52` (`21.2%`)** | 剥离提示词后思考链仍显式复述已删条款 |

同时，逐案复核抓出了掩盖真实分布的 **4 类评测与归因污染**：
1. **上游视觉裁判 `HTTP 424` 假零分**：双盲 GSB 初跑中某外部裁判端点出现 `HTTP 424 Failed Dependency`，未加区分的聚合脚本曾将其静默记为 `0` 分平局；任何 `4xx/5xx/timeout` 必须显式标为 `JUDGE_INFRA_ERROR` 并重跑或走健康回退链，严禁折算为模型能力分。
2. **单一裁判在准入线附近的分数压缩与缺键静默置零**：单臂 `glm-5.4` 视觉分高度挤压在 `8.4–8.5` 窄带（恰卡在 `8.6 / 8.8` 硬门槛下方 `0.1–0.2` 分），且旧版 `_safe_float_score` 在 JSON 偶发缺子键时静默回退 `0.0` 制造假拒收。
3. **轮数上限与超时耦合**：强审美教师 `kimi-k3.1-pro` 裸跑 `6` 题 `12` 次 rollout 时，虽在已产出的 `7/7` 件上取得 **`8.70`** 的高审美均分，却因生成完美产物后继续做 `80+` 轮微调复检，导致 **`83.3% (10/12)` 未提交超时、洁净 SFT 准入率为 `0 / 12 (0.0%)`**。
4. **预筛代表作导致的 GSB 选择偏差**：仅挑每题最高分幸存者做 GSB（`p=0.21`）会掩盖整组未提交率与长尾超时差异；必须同时汇报全 rollout 分母的 `det_ok`、未提交率、P50 耗时与盲评 GSB。

---

## 2. 开源技能吸收、八大容器运行时暗坑（`T1–T8`）与五域 `domain_split_v5` 设计 `[VERIFIED FACT]`

我们对 11 个主流开源 3D/CAD/Blender 技能仓库（`threejs-skills`、`text-to-cad`、`cadquery-llm-skill`、`blender-mcp`、`Blender-MCP-Assembly-Skill`、`cc-blender-skill`、`manifold`、`mplcyberpunk` 等）及离线评测沙盒镜像 `eval-sandbox:modeling` 做了逐二进制实测盘点，确认 Agent 大量无效轮数并非源于“不懂几何概念”，而是踩中了 **8 个容器确定性暗坑（`T1–T8`）**：

| 编号 | 离线容器真实运行态暗坑 | 未告知时的典型 Agent 空转症状 | `domain_split_v5` 精确事实编码 |
| --- | --- | --- | --- |
| **T1** | 非登录 `bash -c` 会清空自定义 `PATH`（丢失 `/opt/node/bin`、`/opt/conda/bin`） | 反复报 `node/esbuild/cq-editor: command not found` 并尝试重装 | 强制使用 `bash -lc` 或显式绝对路径 |
| **T2** | 容器含 `Xvfb` 但**未安装 `xauth`**，`xvfb-run` 直接报 `xauth: not found` | 连续 5–10 轮排查 X11 权限 | 直接使用无 `xvfb-run` 的 Headless Chromium / `blender -b` 参数 |
| **T3** | 本地无 HTTP 服务直开 `index.html` 时，`type="module"` 跨文件加载触发本地文件协议 CORS 阻断 | 交付页面在干净空目录冷加载黑屏（`draws=0`） | 统一用 `esbuild --bundle --format=iife` 打包并内联进单文件 `index.html`（`0` CDN） |
| **T4** | 容器内为 **Blender `3.4.1`**，`bpy.types.WindowManager` 上存在伪属性陷阱使粗糙 `hasattr` 误判 4.x `wm.stl_export` | 脚本调用 4.x 导出算子崩溃，且 Blender 内置 Python 不含外部 `scipy/PIL` | 锁定 `bpy.ops.export_mesh.stl(filepath=...)` + Blender `3.4.1` `Principled BSDF` v1 端口名 |
| **T5** | `manifold3d` Python 绑定状态枚举为 `Error.NoError`（而非字符串 `"No error"`） | 布尔水密焊接自检脚本抛 `AssertionError` 误判网格损坏 | 内置 `manifold3d` 标准布尔焊接与 `trimesh` 水密/连通分量探针 |
| **T6** | 系统默认日文字体 `ipag.ttf` 缺简体中文扩展字，渲染中文 HUD/标注变方块豆腐（Tofu） | VLM 裁判因乱码直接判致命缺陷 | 显式绑定容器内置中文字体 `wqy-zenhei.ttc` |
| **T7** | SwiftShader 软光栅下直接连续 `requestAnimationFrame` 截图易截到首帧未初始化黑屏或 `dt=0` 静止帧 | Panel-2/3 交互与动画帧差为 `0%` | 注入可控步进 `origRAF` / `renderAt(t)` 确定性驱动多视角与多时刻采样 |
| **T8** | Blender 高分辨率体素重网格（Voxel Remesh）在大模型上耗时且面数暴涨 | 单次布尔合并耗尽 CPU 预算 | 用 `bpy/bmesh` 构造分件 + `manifold3d` 精确布尔焊接（实测快 **`2.7×`**、面数轻 **`56×`**） |

基于上述实测，我们将 2D HTML 完全剥离（`0%` 2D，避免 2D DOM 布局稀释 3D 空间几何梯度），为 5 个纯 3D/科学可视化子域分别设计了 **`710–845` token** 的超精简哨兵契约（包裹在 `<v13_domain_harness_v5>...</v13_domain_harness_v5>` 内，配套实测 **`0.40s–6.02s`** 的单次自检探针与固定 **4-Beat 收敛节拍** `Beat 1 架构/锚点 → Beat 2 主体构建 → Beat 3 单次组合探针与四视图审查 → Beat 4 达标即停`）：

| 域代号 | 目标交付形态 | 契约体积 | 核心机制与 `<10s` 单次确定性探针 |
| --- | --- | ---: | --- |
| **`H1`** | Interactive Three.js `0.187` (`index.html`) | `748` tok | 本地 `/opt/threejs` + `esbuild --format=iife` 单文件内联；`2×2` 四阶段拼图（初态/交互控件切换/轨道旋转/动画步进）+ WebGL `draws` 与 `0` console error 探针 |
| **`H2`** | Ref-Image → Three.js (`index.html`) | `710` tok | Turn-1 先读取参考图写出显式比例/部件/色彩 `LAYOUT_SPEC`，再用参考图与四视角渲染做并排 `2×2` 视觉差分对齐 |
| **`H3`** | Parametric Industrial CAD (`.stl`) | `793` tok | `CadQuery / build123d` 参数化特征建模 + `manifold3d` 布尔水密焊接；游标卡尺四视图阴影渲染 + 水密（`watertight=True`）、零自交、法向一致探针 |
| **`H4`** | Sculptural Blender `3.4.1` (`.stl`) | `845` tok | 纯 `bpy / bmesh` 曲面细分与程序化雕刻 + `export_mesh.stl` + `manifold3d` 焊接；四视角高对比度泥模/金属度检查图 |
| **`H5`** | Physics-Oracle Scientific Animation (`.mp4`) | `758` tok | Turn-1 先运行微分方程/守恒律数值求解写出 `oracle.json`（先验真物理，再做视觉呈现），经原始 RGB 管道直推 `ffmpeg` 输出 `yuv420p` H.264 MP4（`wqy-zenhei.ttc` 零乱码） |

---

## 3. 五臂双教师 `8` 题五域沙盒锦标赛与三大新发现 `[VERIFIED FACT]`

在覆盖全部 `H1..H5` 五域的固定 `8` 题纯 3D 代表切片（`2 H1 + 1 H2 + 2 H3 + 2 H4 + 1 H5`，`5` 道 T3 旗舰题 + `3` 道 T2 耦合题，中英各半）上，我们同口径对比了 `Qwen3.8-Flash-Next`（`Bo4 = 32` rollouts/臂）与 `kimi-k3.1-pro`（`Bo2 = 16` rollouts）：

| 实验臂（rollouts / 题数） | 确定性探针通过 `det_ok` | `ADMITTED_CLEAN`（rollouts / 题覆盖） | `P50` 耗时 | `P50` 轮数 | 精确思考 `P50` (tok) | 未提交率（超时/撞上限） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Flash Bare` (`32` / `8t`) | `25/32 (78.1%)` | `15/32 (46.9%)` / `5/8` | `24.3m` | `48` | `39,682` | `12.5% (4/32)` |
| `Flash universal_v4` (`32` / `8t`) | `24/32 (75.0%)` | `15/32 (46.9%)` / `6/8` | `29.3m` | `52` | `41,593` | `28.1% (9/32)` |
| **`Flash domain_split_v5`** (`32` / `8t`) | **`31/32 (96.9%)`** | **`18/32 (56.3%)`** / **`6/8`** | **`12.6m` (`-48%`)** | **`38` (`-21%`)** | **`30,784` (`-22%`)** | **`6.2% (2/32)` (`-4.5×` vs v4)** |
| `Kimi Bare` (`12` / `6t` 子集) | `7/12 (58.3%)` | **`0/12 (0.0%)`** / **`0/6`** | `40.1m` | `81` | `33,521` | `83.3% (10/12)` |
| **`Kimi domain_split_v5`** (`16` / `8t`) | `10/16 (62.5%)` | **`6/16 (37.5%)`** / **`5/8` (`+37.5 pp`)** | **`33.6m` (`-16%`)** | **`72` (`-11%`)** | **`19,744` (`-41%`)** | **`31.2% (5/16)` (`-52 pp`)** |
| **双教师 `v5` 并集（`Flash ∪ Kimi`）** | **`8 / 8 (100%)` 题** | **`8 / 8 (100%)` 题全覆盖** | — | — | — | — |

围绕锦标赛产物的三项深层盲审与反事实审计进一步确立了三条永久生产规范：

### 3.1 发现一：独立跨家族位置互换盲评 `Kimi v5` 以 `7G:0S:1B` 横扫，且揭露单臂 `glm-5.4` `86.4%` 视觉虚高
- 由从未参与首轮打分的独立多模态裁判 `kimi3.2` 对 `8` 道题的双教师胜出渲染四联图执行**位置互换（`AB` + `BA`）全盲视觉 GSB（共 `54/54` 次图像读取零报错）**：**`Kimi v5` 以 `7G : 0S : 1B`（`100%` 正反序互换一致，零翻转）** 击败 `Flash v5`（例如维多利亚铁艺玻璃棕榈宫 `45,252` WebGL draws 与哥特式玫瑰窗飞扶壁 `56,436` 水密三角面；`Flash v5` 唯一胜出题为 `#11` 涡轮增压器参数化叶轮 CAD，`Kimi v5` 在该题撞 `128` 轮上限未完赛）。
- 同时，`kimi3.2` 独立逐图盲审抓出：首轮单臂 `glm-5.4` 绝对打分放行的 `22` 件候选中，有 **`19 / 22 (86.4%)` 存在单臂绝对分虚高通胀**（对几何部件穿模、比例失调或低细节堆砌仍给出 `>=8.5` 分），而**成对位置互换 GSB 能有效抵消单裁判绝对尺度漂移**。因此正式生产准入强制改为：`Layer-1 确定性几何/交互探针 → 独立跨家族盲评像素门（craft >= 7.5 且 0 致命缺陷）`。

### 3.2 发现二：`kimi-k3.1-pro` 中后期 `71.5%` 1-token 空 `<think>` 工具轮的 L3 原生机制验证
- 对导出轨迹逐轮分词审计发现：`Kimi v5` 的工具调用轮中有 **`71.5%–75.2%`** 为仅含单个换行符的空 `<think>\n</think>` 块，集中出现在前期完整架构规划完成后的中后期常规执行/探针轮。
- 对比网关原始 SSE chunk 日志（L3 级证据）证实：这不是代理剥离或解析丢失，而是 `kimi-k3.1-pro` 在交错式思考（interleaved CoT）下对确定性常规工具动作的**原生跳步策略**。若在 `Qwen3.8-27B` `enable_thinking=True` 训练中直接对这些空 `<think>` 算交叉熵梯度，会教会学生模型在复杂轮次也过早闭合 `</think>`。因此必须对所有空思考 assistant 轮严格置 **`loss=False`**（仅保留工具上下文，不监督空思考闭合），并与 `100%` 含完整 `<think>` 的 `Flash v5` / 在策略 `Qwen3.8` 轨迹按真实 **SUP-token** 比例混合。

### 3.3 发现三：Stage-B 零字节残留裸学生契约还原（`0` 哨兵、`0` 悬空引用）
- Stage-B 导出器在轨迹入库前物理剥离 `<v13_domain_harness_v5>...</v13_domain_harness_v5>` 块：实测导出的 `V5-Flash` 与 `V5-Kimi` 数据包全部通过 `verify-pack`（`errors=0, orphans=0`），顶层严格三字段 `{"uuid", "messages", "tools"}`，导出后的 `system` 提示词长度恒为精确的 **`6,791` 字节**（与线上裸学生 `system` 逐字节 `100%` 一致，`user[0]` 零字节增量），且全包 `<v13_domain_harness_v5>` 哨兵残留为 **`0`**、对已剥离条款的 `<think>` 幻觉复述回声为 **`0`**。
