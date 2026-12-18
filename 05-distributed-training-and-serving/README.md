# Track 05 · Long-Context Distributed Training, Packing & Loss Accounting

**多机 Hopper 并行加速矩阵、五本账配比核算与 384K/256K 长上下文适配**

[← Root Index](../README.md) · [LESSONS.md](../LESSONS.md) · [PAPERS.md](../PAPERS.md)

> **Scope.** Multi-node Hopper (H100/H800) packing, gradient accumulation & TP/PP/DP parallelism speed matrix; 5-ledger SFT mix & supervised token loss accounting (records vs input tokens vs supervised positions vs loss scale vs loss reduction); chunked cross-entropy removing the monolithic 22.7 GiB BF16-logit allocation; and Revision 3 / Option 2 **384K unsplit Static YaRN 1.5× full-parameter SFT** paired with unified **256K sandbox serving**.
>
> **主线原则：先固定语义，再优化吞吐；先声明分母，再比较比例；先保存原始证据，再采纳架构结论。** 当前长上下文唯一执行基准是 Revision 3 / Option 2；归档中的 Rev 1/Rev 2 只用于追溯证伪过程与保留仍有效的一手测量，不能拿回旧参数覆盖现行方案。

## 核心方法论与架构体系 · Core Methodologies & Engineering Architecture

### 1. 一条端到端证据链，而不是三组孤立技巧

本专题把混合 SFT、分布式训练和长上下文服务闭合为同一套系统工程：

| 层 | 必须固定的对象 | 与其他层的耦合 |
|---|---|---|
| 数据血缘 | UUID、case/family、来源、交付哈希、训练/验证留出 | 决定独立覆盖、重复曝光与泄漏审计，不能用记录条数代替 |
| 模板与标签 | 完整渲染输入、`labels`、逐位置 `loss_scale`、字段边界 | 决定输入量、有效监督量和加权监督量三本不同的账 |
| 更新语义 | micro/global batch、累积窗口、DP/CP 归约、TP/PP 协作副本 | 决定逐样本归一化还是全窗口 token 归一化，进而改变实际配比 |
| 序列执行 | binpack、`cu_seqlens`、多模态 position IDs、图片上限 | 同时影响吞吐、跨样本隔离、优化步数和 PP0 显存尾部风险 |
| 并行与显存 | TP/PP/CP/DP、在途微批、重计算、优化器状态、LM-head 分块 | 拓扑不是纯性能开关；它改变气泡、通信、峰值位置和可运行上下文 |
| 行为与服务 | Accepted@1、执行率、NLL、压缩水位、输出与工具结果预算 | 训练上下文上限与活跃服务窗口解耦，但 RoPE 坐标系必须一致 |

[3D Agent 配比联合报告](3d-agent-sft-mix-loss-20261123/README.md)给出“记录到一次参数更新”的账目，[16×H800 提速复盘](3d-agent-training-efficiency-packing-parallelism-20261124/README.md)把同一账目延伸到 packing 与并行窗口，[Option 2 定版](xhs-384k-to-200k-data-adaptation-20261127/README.md)再把它们扩展为 384K 训练、256K 造数/评测/服务的统一规范。

### 2. 五本账：任何“ReAct 占比”都必须先回答分母是什么

令样本为 \(i\)，位置为 \(t\)，有效标签指示为 \(u_{it}\in\{0,1\}\)，监督权重为 \(w_{it}\)，逐位置交叉熵为 \(CE_{it}\)。至少同时维护：

$$
N_g=|\{i\in g\}|,\qquad I_g=\sum_{i\in g}T_i,\qquad U_g=\sum_{i,t}u_{it}
$$

$$
W_g=\sum_{i,t}u_{it}w_{it},\qquad S_g=\sum_{i,t}u_{it}w_{it}CE_{it}
$$

| 账本 | 回答的问题 | 不能推出的结论 |
|---|---|---|
| 记录数 \(N\) | 抽到某来源的频率；特定配置下也等于计划步份额 | 不能代表 token 剂量、计算成本或梯度贡献 |
| 完整输入 \(I\) | 模板化后的上下文处理量，含被 mask 的工具返回和视觉上下文 | 不能直接当监督 token；视觉 grid、padding 和 GPU 时间仍需另记 |
| 有效监督 \(U\) | 真正参与预测目标的位置数 | 不含权重差异，也不等于模型在这些位置上的实际损失 |
| 正权重和 \(W\) | 0.5/1/2 等 scale 配置了多少静态监督强度 | 不含 CE、梯度方向、裁剪、学习率和 Adam 状态 |
| 更新归约系数 | 在一个真实优化窗口内，先怎样聚合、最后除以什么 | 不能由全包静态比例替代；改 batch、packing、DP/CP 后必须重算 |

首版每步一条完整记录，目标是 \(L_i=S_i/U_i\)。此时来源的逐样本名义系数可写为 \(B_g=\sum_{i\in g}W_i/U_i\)，再计算 \(B_R/(B_A+B_R)\)；它与先汇总 \(W\) 再取份额不是同一个量。

当 `calculate_per_token_loss=true` 且一个更新窗口包含多个微批时，梯度按窗口有效标签总数归一化，概念上是 \(\sum_i S_i/\sum_i U_i\)。框架在流水线组广播并跨 DP/CP 归约有效计数；TP/PP 的协作副本只记一次。日志里的 loss 展示路径与反传缩放路径也必须分别核验。

因此，**记录配额、字段加权和梯度累积是三种不同干预**。把它们混成一个“提高 ReAct 比例”旋钮，会使实验无法归因。

### 3. 模板、字段边界与统一 Schema

- Swift 模板同步移位 `labels` 与 `loss_scale`；验收要求 `labels != -100` 与 `loss_scale > 0` 逐位置一致，并单独核对最终 EOS/结束标记。
- ReAct 最终权重是非空 thinking 0.5、正文及相应模板边界 1、assistant 工具调用 2；权重 0 的输入仍可提供后续决策条件并产生计算成本。
- 字段统计不能从渲染字符串遇 `</parameter>` 就截断：文件正文可能包含同字面标记。正确做法是从原生调用参数顺序和值重建字符区间，验证与 Ready 文本一致，再用同一次分词的 offsets 归属 token；跨边界 token 单列。
- Option 2 统一 PyArrow 结构为 `id / channel / images / messages`，消息保留 `role / content / loss / loss_scale`；工具定义预渲染进首条消息，不再依赖顶层 `tools` 键。
- 空 `<think>` 必须拆成显式 `loss=False, loss_scale=0` 的空思考段和带原权重的正文段；仅给消息自定义 `loss_scale` 会静默绕过空思考屏蔽。
- 训练集保留 channel 权重，验证集所有监督位置强制 `loss_scale=1`；否则按 channel 汇报的 NLL 会被训练权重污染，不再是可比较的无偏预测指标。

### 4. Packing、累积与并行必须联合设计

Megatron-SWIFT 的累积微批数不是独立参数：

$$
m=\frac{\mathrm{global\_batch\_size}}{\mathrm{micro\_batch\_size}\times DP}
$$

单样本流水线首版 \(m=1,PP=4\) 时只有 4/16 卡计算，形成 75% 气泡；1F1B 的近似利用率为 \(m/(m+PP-1)\)。PP4/m8 约 72.7%，PP2/m4 为 80%，PP2/m8 为 88.9%。

但只增加 \(m\) 不够：2.4K–171.5K 的长度抖动会造成 PP/DP 长短木桶等待并触发大量按长度编译。binpack 让微批长度齐平，配合全窗口 token 归一化，才同时改善调度与保持可解释的 loss 语义。

多模态 packing 的成立条件不是“把文本拼起来”：每条样本独立生成 3D mRoPE position IDs，纯文本补零视觉类型标记，视觉嵌入按 mask 回填；FA2 varlen、GDN 卷积和 chunked delta rule 都使用 `cu_seqlens` 阻断跨样本状态。Stage 2 前还要求 G0 `cu_seqlens` 单测先通过。

`packing_length` 与优化步数解耦：同一数据全集从 10,946 条记录变为 2,227/1,510/1,137/826 个 packs（65K/98K/131K/180K）。所以开启 packing 后必须同步重算 `train_iters`、epoch、warmup、保存间隔和学习率进度，不能沿用按记录步数制定的配方。

### 5. 384K 训练与 256K 服务共享坐标系，但不共享活跃窗口

Option 2 的“Train Long, Synthesize & Serve Short”包含两条不可拆开的约束：

1. **能力学习不切段。** 完整 XHS 384K 轨迹以 `max_position_embeddings=393216`、Static YaRN `factor=1.5` 直接全参 SFT，禁止为了塞入 256K 而制造新的因果前缀。
2. **交互预算有界。** 新 CAD/2D 数据、评测、修复 RL、RFT 采样及线上服务统一使用 262,144-token 沙盒，208K/80% 自动压缩，工具结果与输出预留明确预算。

全阶段和 vLLM 固定同一 RoPE 配置：原生窗口 262,144、目标 393,216、`mrope_interleaved=true`、`mrope_section=[11,11,10]`、`partial_rotary_factor=0.25`、`rope_theta=10000000`；不得在推理时剥离 `rope_scaling`，也不得换 Dynamic YaRN。

架构论据是：64 层中 48 层 GDN 不用 RoPE，16 层全注意力又只有 25% 旋转维，因此全网约 6.25% 维度受 RoPE 扩展直接影响。无尘室裁决进一步给出短高频段零偏移、仅 3.32% 头维度插值及全参适配后短窗残余差异小于 0.5% 的估计；这些属于**方案论证**，不能冒充本项目已经完成的长短窗行为消融。

## 关键实证结论与定量定案 · Key Empirical Findings & Quantitative Decisions

### 1. 首版 27B 混合 SFT 的真实五账

以下仅计 train；A 为 Peer-Baseline answer-only，R 为长多模态 ReAct，812 条 A validation 另列。数据来自[联合复核](3d-agent-sft-mix-loss-20261123/README.md)、[Astra 独立核算](3d-agent-sft-mix-loss-20261123/astra-report.md)与[codex-me 独立复算](3d-agent-sft-mix-loss-20261123/codex-me-report.md)。

| 一遍静态/更新账 | A | R | R / (A+R) |
|---|---:|---:|---:|
| 记录 \(N\) | 10,697 | 249 | **2.2748%** |
| 完整输入 \(I\) | 129,242,866 | 19,159,013 | **12.9102%** |
| 有效标签 \(U\) | 127,527,431 | 15,722,203 | **10.9754%** |
| 正权重和 \(W\) | 127,527,431 | 17,628,294.5 | **12.1444%** |
| 单条一步时 \(\sum W_i/U_i\) | 10,697 | 283.321612 | **2.5803%** |

R 每条平均 63,141 个有效标签，约为 A 的 5.30 倍；但首版 `mbs=gbs=1, DP=CP=1`、无 packing，使计划更新步份额仍由 249/10,946 决定。12.1444% 与 2.5803% 都正确，却回答不同问题，也都不是“实际梯度有百分之多少来自 R”。

覆盖账同样不能省略：249 个 case 对应 82 个声明题族、237 个交付哈希；42 条 R 与 A train 共用题源。血缘连边加入模板、协议和批次后只剩 43 个组件，说明 82 个 family 不等于 82 个独立试验。221/23/5 条分别属于 generation/repair/local edit，局部编辑仅占 R 有效标签 1.09%，其收益必须另验。

### 2. 工具监督主要集中在长文件正文，而不是工具名

R 的 0.5/1/2 三档分别有 9,006,875、305,799、6,409,529 个有效标签，占 R 权重和 **25.55% / 1.73% / 72.72%**。联合原生边界复核定位了 9,848 个工具段、12,450 次调用：

- `Write.content` 含 **4,176,462** 个完全位于参数值内的 token，占全部工具段 **65.1602%**。
- 乘工具调用权重 2 后，它占 R 全部权重和 **47.3836%**；这是静态监督权重，不是已证明的行为因果效应。
- 早期字符串解析与原生边界复算相差 8 个 token，集中在一个含字面闭合标记的文件正文；该差异证明字段审计必须使用原生参数边界。
- 若只把 `Write.content` 从 2 降到 1，R 的 \(W\) 从 17,628,294.5 降至 **13,451,832.5**，全包 R 权重份额变为 **9.54%**，而记录份额与 \(U\) 份额保持 2.2748%/10.9754%。
- 若所有工具调用都降为 1，R 的 \(W\) 降至 **11,218,765.5**；这是同时削弱工具名、包装和参数语法的另一项实验，不能与窄字段降权混称。

### 3. 两个短跑回答两个不同问题，晋级规则先于成绩冻结

原赔率对两倍赔率用于回答“固定算力下，更频繁曝光行为轨迹是否有益”；窄字段降权用于回答“相同记录下，减少长文件正文奖励能否改善选工具、读反馈、修复或停止”。

| R 份额（各列自己的分母） | m=1 | m=2 |
|---|---:|---:|
| 记录条次 | 2.2748% | **4.4484%** |
| 完整输入 | 12.9102% | **22.8681%** |
| 有效标签 | 10.9754% | **19.7799%** |
| 权重和 | 12.1444% | **21.6585%** |
| 单条一步名义系数 | 2.5803% | **5.0307%** |

m=2 的 498 是等效抽样条次，独立 R 仍为 249 条；需要区分新 UUID 覆盖与同一轨迹第二次曝光。等 GPU·小时与等有效标签预算回答不同问题，首轮采用前者，同时在共同 \(U\) 或步数附近做敏感性比较。

行为主门槛是冻结 dev **12 题/6 族**逐题配对 Accepted@1：首次正式交付、可运行、目标动作可读、必要断言和适用的非目标保持全部通过；先族内平均，再族间等权。预注册建议要求净增至少 2 题、改善覆盖至少 2 族、族宏平均上升，且无新增关键非目标破坏。

辅助护栏为 A 的 812 条 validation NLL 回退至多 **0.02 nat/token**，可执行子集执行率下降至多 **1 个百分点**。共同预算即停；小样本难分或护栏失败就保留原方案；锁定后仅以另外 **48 题/12 族**隐藏 test 做一次确认。上述是实验设计与硬门槛，**不是已经产生胜者的结果**。

### 4. 16×H800 首版瓶颈与实测加速矩阵

首版 TP4·PP4·DP1、无 packing、gbs=1 跑 10,946 条/148,401,879 输入 token，训练耗时 **17h48m47s**，含评测 17h56m41s；16 卡合计 **2,314 tok/s**，有效 MFU(6P) **2.36%**。约 2.25h（12.7%）耗在 FLA Triton 长度桶编译/autotune；R 虽只有 2.27% 行数，却贡献 49.1% 全注意力二次项 FLOPs。

代表子集固定为 256 条（250 A + 6 R），包含最长 171,524 token/30 图样本；65K binpack 后为 53 packs。稳态数字剔除第一步冷编译，统一缓存、数据 worker、BF16、分布式优化器和全层重计算。

| 点位 | 拓扑与配置 | 16卡稳态 tok/s | 相对首版 | Alloc / Reserved 峰值 | 判定 |
|---|---|---:|---:|---:|---|
| 基线 | TP4·PP4·DP1，无 packing，gbs1 | 2,314 | 1.00× | 52.3 / 63.8 GiB | 75% PP 气泡 |
| M1 | TP4·PP4·DP1，65K，gbs8/m8 | 5,623 | 2.43× | 53.98 / 57.73 GiB | PASS 5/5，省显存兜底 |
| M2 | M1 + VPP2 + P2P overlap | 6,034 | 2.61× | 55.80 / 60.73 GiB | PASS 5/5，较 M1 +7.3% |
| M3 | TP4·PP2·DP2，65K，gbs8/m4 | 6,485 | 2.80× | 63.56 / 66.37 GiB | PASS 5/5 |
| **M7** | M3 + CUDA causal_conv1d | **6,657** | **2.88×** | **63.56 / 66.37 GiB** | **PASS 5/5，冠军；纯65K 3.27×** |
| M4 | TP4·PP2·DP2，98K，gbs8 | — | — | Step1 51.5 / 57.6 GiB | Step2 OOM，差约 0.40 GiB |
| M8 | PP2 + VPP2，65K，gbs16/m8 | 5,374（已跑前缀） | 2.32× | 70.20 / 72.01 GiB | Step4 OOM，且更慢 |
| M9 | 无 VPP，65K，gbs16/m8 | 5,492（已跑前缀） | 2.37× | 63.56 / 68.12 GiB | 2/4 步触发限时，未提速 |
| M5 | TP8·PP1·DP2，65K，gbs8 | 5,376 | 2.32× | 55.59 / 58.21 GiB | 省约 8 GiB，但较 M7 慢约 20% |
| M6 | TP8·PP1·DP2，180K，gbs4 | 4,341 | 1.88× | 67.29 / 70.45 GiB | PASS 4/4，证明可跑而非最快 |

M7 的纯 65K 吞吐为 7,405 tok/s、MFU 7.55%；CUDA `causal_conv1d` 不增加显存并消除该卷积的长度桶重编译。M1/M2/M3/M7/M5 在相同 gbs=8、seed=42 下逐步 loss 于 BF16 舍入误差内对齐，证明这些布局/内核变化没有破坏数值语义；它不等于证明任意 packing 或归约配置都等价。

### 5. 分块 LM-head CE：显存可运行性与梯度精度一起验收

384K 下不分块词表并行 CE 会物化巨大 logits 与 FP32 CE 缓冲区；典型 `[196608, 62080]` BF16 logits 单项即约 **22.7 GiB**。在 TP4·CP2 配置中，完整瞬时分配估计达 **68.20 GiB**，曾出现前向勉强通过、反传再申请 1.58 GiB 时 OOM 的假象。

`LM_HEAD_LOSS_CHUNK_SIZE=16384` 将单体分配改为一串有界块：实测约 **15.1 GiB** 瞬时增量、每 16K chunk 约 **5.68 GiB**；在一条流水线观测中，末 stage 的 logits+FP32 CE 从 68.2 GiB 降到约 11.0 GiB。真正峰值因此前移到在途微批更多的 PP0/PP1，而不是继续盯末 stage。

[A100 隔离实测](xhs-384k-to-200k-data-adaptation-20261127/archive/a100-experiments/exp1_gpu1_verified_results.json)还否定了“分块天然逐比特等价”：相对未分块 FP32 Oracle，FP32 `main_grad` 的 wgrad 相对 L2 误差为 **1.11e-05（4 chunks）/2.10e-05（12 chunks）**；BF16 累加则为 2.24e-03/3.00e-03，约大 **142×**。所以 Option 2 锁定分块 CE + FP32 `main_grad` + AdamW，而非只改一行分块代码。

### 6. Option 2 的 384K 物理锚点与 256K 服务预算

原始账本记录了 `v1_dense` 18,108 段（17,384 train/724 validation、5,532 任务）与 `v1_full` 29,795 段（28,602 train/1,193 validation），其中 11,686 条为训练 compact_task。120 个执行段解剖的均长为 **343,319**，P50/P90 为 390,747/408,653；assistant thinking 与工具调用合计 **69.1%**，工具文本与视觉合计仅 23.5%。这直接否定“删旧图和工具输出即可无损失塞进短窗”的直觉。

现行 32×H100 全参训练拓扑为 **TP4·PP4·CP2·DP1**，SP 与全层重计算开启，正式均衡切层 **[8,20,20,16]**；384K pack 目标填充 94%，约 369.62K token/包，并加 `(tok<=393216, img<=80)` 二维守卫。优化器使用 AdamW(0.9/0.95)、weight decay 0.1、clip 1.0、FP32 main gradient 与 CPU offload。

在途 Step 1 已给出物理可行性锚点：`applied=True`、loss 1.0625、grad_norm 1.5135、17.82M 输入 token、11.58M 有效标签（65.0%）、峰值 **61.97 GiB allocated / 73.48 GiB reserved**。这证明单步完整 384K 可更新，不等于整轮吞吐、长期稳定性或最终质量已经验收；正式作业还需均衡切层与 Phase-0 清洗。

服务侧预算是硬算术：**208K 压缩水位 + 16.4K 工具结果 + 4K 缓冲 + 32.8K 输出 = 261.2K < 262,144**。vLLM 复用同份 Static YaRN 配置，可用 327,680（或 393,216）最大长度作突发缓冲，并启用 prefix caching 与对齐的 mamba cache；缓冲上限不提高沙盒的 208K 主动压缩水位。

| 阶段 | 锁定配比/课程 | 作用 |
|---|---|---|
| Stage 1 | 384K XHS，GBS48；64.2% Blender + 34.8% Three.js + 1.0% compact_384k；留出 20%=1,063 任务 | 学习完整长轨迹，Step 50/100 做 SWE 哨兵 |
| Stage 2 | Standard 600+600，GBS32，约 0.25–0.30× LR | 21.9% Blender、12.2% Three.js、22.8% CAD、22.7% 2D、2.5% Compact、17.9% SWE |
| Stage 3 | ≤64K Repair-RL，GSPO-token | 40% XHS + 25% CAD + 25% 2D + 10% SWE |
| Stage 4 | 256K on-policy RFT | 256K 沙盒采样 + 20% 未切分 384K XHS 回放 + 15% SWE |

## 负控实验、证伪假设与反模式避坑 · Negative Controls & Falsified Hypotheses

### 1. 被证伪的性能与配比启发式

| 直觉/反模式 | 实证或机制反证 | 替代硬规则 |
|---|---|---|
| `nvidia-smi` util=100% 就是算力打满 | 首版任意时刻 12/16 卡等待，功率仅 128–156W；根因是 PP4/m1 气泡 | 用同步后的全局 token/墙钟、每步功耗与 MFU 联合判断 |
| `padding_free` 仍主要浪费在 padding | mbs=1 时每条只补到 4 的倍数，并非主瓶颈 | 优先查流水线、编译、重计算、数据加载和活跃卡 HFU |
| 记录占比就是监督/更新占比 | R 同时是 2.2748% 记录、10.9754% 标签、12.1444% 权重、2.5803% 单步名义系数 | 所有配比必须带 \(N/I/U/W/\) reduction 分母 |
| 梯度累积越多越好 | M8/M9 的 gbs16 比 M7 更慢，前者 OOM、后者触发限时 | 以完整轨迹尾包和限时内稳定步数选点，不看理论气泡一项 |
| 去掉 PP 气泡必然最快 | TP8·PP1 省显存但 TP8>KV4 增加 QKV 通信，跨机 DP 后慢约 20% | 把网络拓扑、KV 组数与 DP overlap 一起实测 |
| pack 越长越好 | M4 在 154K ReAct 上 logits 需 17.84 GiB、仅余 17.44 GiB；M6 180K 可跑但仅 1.88× | 以最坏长尾样本验显存，以混合分布验吞吐 |
| 改短窗口自然提速 | 旧 200K 方案重复前缀，输入由约 6.2B 增至约 7.46B（+20%），估时 13.6→15.7 天/epoch | 同时报 packs、总输入 token、二次注意力和墙钟，不只报 optimizer step |

### 2. 数据清洗与压缩的负控

- **64K 删除不是中性过滤。** 167 条超长 R 轨迹带走 **80.46% 的 R 标签**，会把“长度控制”变成隐蔽的配方重写；必须报告过滤前后 \(N/I/U/W\) 与题族覆盖。
- **静默 Map 丢弃比显式失败更危险。** 旧流程删去 762/18,496 条（4.12%）；约 420/1,112（37.8%）compact_task 因超 393,216 被删，7 张极端长宽比图片也触发整条误删。Option 2 以 CPU Phase-0、异常图 letterbox、空思考瘦身和 100% 存活审计替代。
- **只删图片/工具输出无法解决长度。** 实测监督性 assistant 输出占 69.1%，激进删旧观测后中位长度仍约 302.7K；先按组件分词，再决定压缩对象。
- **自由文本摘要并非总优于确定性掩码。** 归档文献中的对照显示，保留近 10 轮原始观测、更早观测用规则占位，成本降低 52%，解决率 54.8% 对 53.8% 胜过滚动 LLM 摘要；后者抹平报错细节并使轨迹约长 15%。当前 Option 2 因而不把“摘要越智能越好”当前提。
- **逐段平均损失会放大小摘要段。** CompactionRL 消融报告短短末段被放大后下降 6.4 个百分点；跨段必须按全局有效可训 token 统一归一化。
- **屏蔽摘要生成段会破坏交接能力。** 对应文献消融在 Terminal-Bench 下降 7.8 个百分点；压缩样本中的 `<summary>` 是需要监督的能力，不只是上下文物件。
- **人工切口会制造 off-policy 因果泄漏。** 教师动作基于完整历史，若学生只看到被折叠前缀，却在训练中被要求复现后续动作，就等于监督“没看见也记得”。Rev 2 仍有 80.9% 验证执行段被对半切、596 个切口，故即使比 Rev 1 的 1,152 刀/2.591× 膨胀更好，也仍被 Option 2 废止。
- **实体级 OOD 占位符不是无害工程标记。** 自制 archived/updated 字符串在线上原生轨迹中零命中，还会破坏 prefix cache；滑动窗口直接让中间轮消失也会制造不可能的历史形状。最终路线是不切分黄金 384K 轨迹，而不是继续美化切口。

### 3. 显存、数值与框架反模式

- **CP>1 不是所有 packing 的默认加速器。** 当前镜像中，GDN 对含许多短样本的大 pack 会逐样本发起大量小通信；16×H800 的 65K 混合 packing 优先 CP1。384K Option 2 的 CP2 是为超长序列做的另一工作点，不能反推短包也应开 CP。
- **VPP 不是免费气泡优化。** PP4 的 M2 提速 7.3%，PP2 的 M8 却增加跨机 P2P 跳数与在途激活并 OOM；每个 PP 层数分别验收。
- **1D token 装箱不足以保护多模态显存。** 148 图长尾或两个高密包拼接可让未切分 ViT 所在 PP0 接近 93.7 GiB；必须用 token+图片数二维约束，并将 cap 80 纳入装箱本身。
- **分块 CE 与 BF16 梯度累加不可混搭为“等价实现”。** 142× 的 wgrad 误差放大已经给出负控；固定 FP32 `main_grad`，再对未分块 Oracle 做数值校验。
- **FP8 在此拓扑不是通用 Hopper 红利。** GDN 局部投影维 4,120 不能被 16 整除，且 padding-free 序列长也不满足 kernel 对齐约束，反传会硬失败；Option 2 明禁。
- **`tp_comm_overlap` 与当前 GDN 运行路径冲突。** 动态关闭 SP 并执行全长 all-gather 会破坏静态通信缓冲假设；不得以其他模型经验开启。
- **Option 2 同时禁用 VPP2、`recompute_num_layers=2` 和 Muon。** 前两者涉及在途批次/显存与框架计数风险，后者未经本配方验证；正式路径固定全层重计算、AdamW 和 CPU optimizer offload。
- **权重污染会伪造 channel 验证改善。** 因为框架先乘 `loss_scale` 再聚合 channel，验证必须统一 scale=1；训练加权 NLL 不能拿来当无偏质量门槛。

### 4. 不可省略的验收闸门

1. 每个优化步记录 UUID 流、累积/DP/CP 窗口、有效分母、各来源 \(W/D\) 与 \(S/D\)、LR、梯度范数、成功/跳过；发现泄漏、mask 错位或大量跳步立即停查。
2. 短跑按实际读到且成功更新的 UUID 记账：冻结顺序前 128/512/1,000 条只有 2/8/18 条 R，不能拿整轮 2.27% 外推短前缀。
3. 所有提速点先用最长、多图、超 65K 单条 pack 做负控，再看均值；冷编译、限时退出、未完成步和 OOM 必须保留在结果表。
4. 并行等价性至少在相同 gbs/seed 下逐 step 对 loss；packing 改变更新窗口后则重新声明语义，不声称与逐样本训练等价。
5. Phase-0 只裁约 335 条（1.93%）393K–402K 边际段中远端、无关、`loss=False` 且小于 10K 的刷屏日志；不得切分监督轨迹或牺牲 compact summary。
6. 压缩提示词不写死 `/384K` 或 `/256K` 分母；训练长窗、造数窗口、自动压缩水位和推理最大长度分别记账。
7. 无尘室四模型一致排序是**架构决策证据**，不是本项目三方案训练消融；同样，Step 1 可运行是**物理证据**，不是最终模型质量证据。
8. 归档报告中的原生 256K、HCPF-Lite、200K 及“384K 休眠备选”均为历史立场；执行时只认[Revision 3 / Option 2](xhs-384k-to-200k-data-adaptation-20261127/README.md)，防止不同日期的“最终定案”串联成矛盾配方。

## 本专题完整报告索引 · Complete Track Report Index

### A. 3D Agent SFT 配比与损失核算

| 报告 | 定位 | 状态/使用方式 |
|---|---|---|
| [联合调研总览](3d-agent-sft-mix-loss-20261123/README.md) | 五本账、字段复核、赔率/降权两臂设计与晋级门槛 | 本子专题主入口；静态事实与待跑实验分开阅读 |
| [Astra 独立报告](3d-agent-sft-mix-loss-20261123/astra-report.md) | 模板权重、长度过滤、覆盖、字段 token offsets 核算 | 一手独立核算；注意联合报告中的 8-token 边界修正 |
| [codex-me 独立报告](3d-agent-sft-mix-loss-20261123/codex-me-report.md) | 数据血缘、完整输入/标签盘点、Megatron reduction 源码语义 | 与 Astra 交叉验证；不能把名义系数解释成真实梯度 |
| [主调研方占位报告](3d-agent-sft-mix-loss-20261123/main-report.md) | 保留的独立报告结构 | **待完成，无实质结论；不可作为证据引用** |

### B. 多机训练效率、Packing 与并行矩阵

| 报告 | 定位 | 状态/使用方式 |
|---|---|---|
| [16×H800 训练复盘与提速矩阵](3d-agent-training-efficiency-packing-parallelism-20261124/README.md) | 首版耗时拆解、binpack/累积耦合、M1–M9 实测、loss 等价性 | 27B Dense 实测主证据；M7 为该工作点冠军，不外推为所有窗口最优 |

### C. 当前长上下文定版：Revision 3 / Option 2

| 报告 | 定位 | 状态/使用方式 |
|---|---|---|
| [Option 2 定版目录与参数速查](xhs-384k-to-200k-data-adaptation-20261127/README.md) | 384K 不切分 Static YaRN 1.5× 全参 SFT、256K 沙盒、四阶段课程 | **当前唯一权威执行基准** |
| [四模型无尘室裁决](xhs-384k-to-200k-data-adaptation-20261127/CLEANROOM-4MODEL-VERDICT-384K-TRAIN-256K-SERVE.md) | Option 1/2/3 独立比较、Train Long/Serve Short 与 RoPE 数学论证 | 架构选择依据；一致裁决不冒充本地行为消融 |
| [Option 2 CAD/2D/混训总蓝图](xhs-384k-to-200k-data-adaptation-20261127/OPTION2-CAD-2D-DATA-EVAL-MIX-MASTER-PLAN.md) | 10 类前置修复、数据契约、Canary、拓扑、精确配比与 Step-1 对账 | 工程实施规范；先过 §0 和 G0 闸门再扩大造数/训练 |

### D. 历史归档与仍有效的一手测量

> 下表完整覆盖已发布有效路径。归档内 Rev 1/Rev 2 的窗口、切分与优化器推荐均已被取代；只有明确标注的原始分词、故障取证和分块 CE 测量可跨版本复用。

| 精确路径 | 内容 | 当前效力 |
|---|---|---|
| [archive/README.md](xhs-384k-to-200k-data-adaptation-20261127/archive/README.md) | 版本演进、废止原因、归档清单与有效证据边界 | 归档导航；执行时返回 Option 2 |
| [archive/rev1-200k-README.md](xhs-384k-to-200k-data-adaptation-20261127/archive/rev1-200k-README.md) | 200K/HCPF 初版、组件长度与切分模拟 | **废止**；保留为“删观测即可短窗化”和虚假提速的反例 |
| [archive/2026h2-compaction-literature-deep-dive.md](xhs-384k-to-200k-data-adaptation-20261127/archive/2026h2-compaction-literature-deep-dive.md) | 确定性掩码、可训压缩、全局 token 归一化、行为失真文献 | 机制可复用；末尾 200K/185K 结论废止 |
| [archive/QWEN38-27B-32xH100-TRAINING-PLAN.md](xhs-384k-to-200k-data-adaptation-20261127/archive/QWEN38-27B-32xH100-TRAINING-PLAN.md) | 32×H100 旧方案、静默丢数据、PP/ViT 显存和硬件禁令取证 | 原生 256K 主路线已废止；故障机制与测量仍有价值 |
| [archive/joint-consolidation.md](xhs-384k-to-200k-data-adaptation-20261127/archive/joint-consolidation.md) | Rev 2 原生 256K + HCPF-Lite 联合定案 | **整体被 Option 2 取代**，不得恢复 256K 切分训练 |
| [archive/opus-review.md](xhs-384k-to-200k-data-adaptation-20261127/archive/opus-review.md) | 200K 步数/token/墙钟纠偏、OOD 占位符、BF16 分块累加负控 | 审查证据保留；其首选拓扑与 HCPF-Lite 建议不是现行规范 |
| [archive/empirical_audit_200k_ledger.json](xhs-384k-to-200k-data-adaptation-20261127/archive/empirical_audit_200k_ledger.json) | 原始分词分布、组件解剖、OOM/丢数据记录及旧模拟 | 原始账与故障段有效；旧 HCPF/ct_diet 模拟区禁止用于新决策 |
| [archive/a100-experiments/exp1_gpu1_verified_results.json](xhs-384k-to-200k-data-adaptation-20261127/archive/a100-experiments/exp1_gpu1_verified_results.json) | 16K 分块 CE 显存、FP32/BF16 main-grad 对 Oracle 的数值误差 | **长期有效的一手隔离实测**；支撑 16K 分块与 FP32 梯度 |

**推荐阅读顺序：**先用五本账锁定语义，再用 M1–M9 理解性能与显存的非单调性，随后以分块 CE 负控理解“可跑”与“数值可信”的差别，最后进入 Option 2；归档只在需要解释某条禁令或追溯原始测量时打开。
