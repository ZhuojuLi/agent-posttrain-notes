# 独立技术审计与事实核查报告（Verification Audit）

> 公开整理版 · 2026-12-17。环境路径、内部服务地址与私有分片代号已泛化脱敏；详细核验与跨分册导航见 [总纲 README.md](README.md)。


> **审计角色**：`verifier`（独立技术复核）  
> **审计日期**：`2026-12-17`  
> **审计对象**：
> - `01_metrics_foundations.md`（by `@metrics-foundations`）
> - `02_frontier_2026_survey.md`（by `@frontier-2026-survey`）
> - `03_empirical_nll_ppl_forensics_and_compute.md`（by `@local-ref_pipeline-audit`）
>
> **安全合规声明**：全流程对本地脚本与语料严格只读，未打印、记录或泄漏任何 API Key / 认证令牌 / 凭据；已对三份报告执行正则凭据扫描，结果均为 **`0 hits`**。

---

## 审计总结论（Round 2 最终状态：**ALL PASS — 全部 5 项阻塞错误与 6 项中等/轻微疏漏均已完成修正并逐项复核通过**）

| 报告 | Round 1 初审 | Round 2 复审 | 核验核心覆盖面与修正回执 |
|---|---|---|---|
| [01_metrics_foundations.md](01_metrics_foundations.md) | CONDITIONAL PASS (1 中等 + 4 轻微) | **PASS** | 全部数学推导与数值表验算无误；已按 Round-1 意见补全 LESS 的 $\bar{\eta}_t$ 与非对称 $\tilde{\nabla}\mathcal{L}(z') / \tilde{\Gamma}(z)$、修正 IFD 排序非等价说明、补齐 Facility Location 非负前提、为 $\text{Conflict}_t$ 补低熵门控、修正 Top-10% `1.46`/`~1.55` 算例并对齐 `Qwen3.8-Flash-Next` 词表 `248,320`。 |
| [02_frontier_2026_survey.md](02_frontier_2026_survey.md) | BLOCKED (**3 Blocking** + 3 中/轻) | **PASS** | 独立抽检 **30 篇** 2025–2026 论文 arXiv ID 与标题均真实存在（0 杜撰 ID）；3 项阻塞内容错（TQS 5 缩写、`Entropy Trajectory Shape` 方法/成本、`TACA` `tool-token imbalance` 定义）及 `2610.17158`（`7–12 档` / `77–78%` 平局）、`2607.17205`（held-out CE 代理指标）、`2611.11901`（RL 迁移声明）已全文同步修正并逐行复核通过。 |
| [03_empirical_nll_ppl_forensics_and_compute.md](03_empirical_nll_ppl_forensics_and_compute.md) | BLOCKED (**2 Blocking** + 1 轻微) | **PASS** | 二次凭据扫描均为 **`0 hits`**；参考脚本 四套脚本、`swe-annotated-v5` 全量/前 1K、`verifiers.jsonl` 9 分片、`ledger.json`、`group_split_receipt.json`、`stage2_qwennext_summary.json` 全部统计数独立复现无误；2 项阻塞错（`Qwen3.8-Flash-Next` 真实 `335.28 GiB / 180B / ~6.0–6.6B 激活 / TP=8 on vllm-0.32.0-tp8` 拓扑重算 + `ppl_scientific_correct` Top 1% `99.90% + 0.10% = 100.00%`）及 `+15.7%` 舍入均已修正复核通过。 |

---

## 一、Citation & Web Fact-Check（`02_frontier_2026_survey.md` & `01_metrics_foundations.md`）

### 1.1 独立联网抽检总表（共核验 30 篇文献，覆盖全部 12 篇重点 2026 H2 旗舰论文）

*(注：下表完整留档 Round-1 初审检出记录；表内全部 3 项 `FAIL (Blocking)` 与 2 项 `CAVEAT (Fix)` 均已在 Round-2 修正并复核 PASS，详见第五部分。)*

| # | 论文/模型 | 引用 arXiv ID / 日期 | ID 与标题真实性 | 核心方法 / 数值核验结果 | 判定 |
|---|---|---|---|---|---|
| 1 | **TQS** (PKU & Huawei) | `arXiv:2610.13152` (2026-10) | ✅ 真实（Sida Li et al.，155,144 条通过轨迹，线性时间零 Judge） | ❌ **BLOCKING**：正文把 5 个缩写全猜错！实为 `OEC = Observation Entropy Collapse`（非 Observation Efficiency）、`PSN = Progressive Scope Narrowing`（Kendall $\tau_K$，非 Path Specificity）、`TTE = Tool Transition Entropy`（非 Time-To-Edit）、`SCP = Solution Commitment Point`（非 Step-Cycle Penalty）、`PED = Post-Error Diversity`（非 Progressive Exploration Dynamics）。仅 `IAC`、`DPI` 正确。 | **FAIL (Blocking)** |
| 2 | **Han (2026)** | `arXiv:2607.17205` (2026-07) | ✅ 真实（Yunze Han，`Qwen2.5-Coder-7B-Instruct` + SWE-trajectory） | ⚠️ **MODERATE**：`error-retry rate` 主导（$\Delta < 0.2\%$）与 $N=2000$ 显著优势（`3.6%`, $p=0.016$）均属实，但**原文主指标是 held-out 轨迹 Cross-Entropy Loss**（因 7B 模型 SWE-bench 端到端通过率接近 0），报告未披露此关键限制。 | **CAVEAT (Fix)** |
| 3 | **Nemotron 3 Ultra** (NVIDIA) | `arXiv:2606.15007` (2026-06) | ✅ 真实（550B/55B Hybrid Mamba-Transformer LatentMoE, 1M context） | ✅ 7 项启发式规则（Submission Integrity、Disallowed Git、Edit-Test Loop、Lost-in-Exploration、Tool-Call Hygiene、Debug-Artifact、Verification Checks）全部核实。 | **PASS** |
| 4 | **HES** (USTC & Alibaba) | `arXiv:2605.22389` (2026-05) | ✅ 真实（Xiaoyuan Li et al., USTC & Alibaba Group） | ✅ 累加 Top 0.5% 高熵 token，Top 20% HES 匹配 100% 全量 SFT 效果，低 HES 退化——全部核实。 | **PASS** |
| 5 | **AES** (HIT Shenzhen) | `arXiv:2611.11901` (2026-11, NeurIPS 2026) | ✅ 真实（Cong Jiang et al., NeurIPS 2026） | ⚠️ **MINOR**：核心洞察与效果（长度降幅最高 52.9%、准确率最高 +3.8%）属实，但原文是 **RL 长度惩罚算法**（而非现成离线 SFT 清洗脚本），需明确标注用于 SFT 裁剪属于工程迁移。 | **PASS w/ Caveat** |
| 6 | **SFTProbe** (UCLA) | `arXiv:2611.00554` (2026-11, NeurIPS 2026) | ✅ 真实（Jin & Mirzasoleiman et al., NeurIPS 2026） | ✅ LoRA 低秩微扰 + 仅前 5% token；5K 追平 89K OpenThoughts-Math、7.5K 反超 +2.5%、物理超越 IPhO 银牌等价水平——全部核实。 | **PASS** |
| 7 | **TEMP** (ICML 2026) | `arXiv:2606.26797` (2026-06, ICML 2026) | ✅ 真实（*Reasoning Quality Emerges Early*） | ✅ 仅早期推理 token + 扰动检查点，减少高达 91% 处理文本、提升高达 1.7%——核实。 | **PASS** |
| 8 | **FPRT** (CSU) | `arXiv:2611.09042` (2026-11, NeurIPS 2026) | ✅ 真实（Yijun Zhu et al., Central South Univ., `visresearch/FPRT`） | ✅ 学生失败画像（错误率+一致性）+ 分叉后初始步骤可达性选择，GSM8K/MATH SOTA——全部核实。 | **PASS** |
| 9 | **TACA** (NeurIPS 2026) | `arXiv:2611.11330` (2026-11, NeurIPS) | ✅ 真实（Xiangyu Lu et al., *When Credit Turns Against Tools*） | ❌ **BLOCKING**：报告把 `tool-token imbalance` 误解为“工具 token 占比远小于思考 token 导致 SFT 梯度淹没”。原文是 **Agentic RL 信用分配论文**，`tool-token imbalance` 指**错误轨迹每轮包含比正确轨迹更多的工具 token，从而在 RL 中产生净负工具信用**（伴随 aggregation amplification 与 failure-driven retries）。 | **FAIL (Blocking)** |
| 10 | **SWE-Critix** (Huawei & Monash) | `arXiv:2610.13356` (2026-10) | ✅ 真实（*SWE-Critix: Post-Training Generalist Verifiers*） | ✅ 基于 `Qwen3-30B-A3B`，留出集分类准确率 **57% → SFT 66% → RL 78%** 全部精确核实。 | **PASS** |
| 11 | **The Format is the Filter** (Vanguard) | `arXiv:2610.17158` (2026-10) | ✅ 真实（Gondara et al., The Vanguard Group） | ⚠️ **MODERATE**：二元平局（实测 **77–78%** prompt 顶分平局）与 0–100 刻度塌缩结论属实，但报告 Line 248 写“塌缩为 **3–5 档**”与原文不符——原文实测有效粒度为 **7–12 档**（约为 1–5 标的 2–3×）。 | **CAVEAT (Fix)** |
| 12 | **TDScaling** (SIAT/CAS & Qoder) | `arXiv:2602.03219` (2026-02) | ✅ 真实（Guhong Chen et al., ACL Anthology） | ✅ Domain Entropy / Reasoning Mode Entropy / Cumulative Action Complexity，BFCL / $\tau^2$-Bench / CodeCI / BIRD——全部核实。 | **PASS** |
| 13 | **Open-SWE-Traces** (NVIDIA) | `arXiv:2606.16038` (2026-06, ACL Anthology) | ✅ 真实（Ahmad et al., 9 语言 207,489 条轨迹，MiniMax-M2.5 + Qwen3.5-122B） | ✅ 消融实证核实：**保留 unresolved 轨迹显著优于 resolved-only**（SWE-bench Verified Thinking `55.3%→58.1%`；Multilingual Thinking `40.5%→47.6%`；No-Thinking `49.6%→57.1%`）。 | **PASS** |
| 14 | **Entropy Trajectory Shape** | `arXiv:2603.18940` (2026-03) | ✅ 真实（Xinghao Zhao，单调熵轨迹在 GSM8K 93.2% vs 81.7%、MATH-500 63.7% vs 30.4%） | ❌ **BLOCKING**：报告（Lines 217, 224, 242, 264, 283）反复将其归为**单次 Prefill 零生成指标（与 HES 共享一次前向）**，完全错误！原文是通过**在每个推理步骤前缀处独立采样 $m$ 次（如 $m=5, \tau=0.7$）自回归补全并提取答案**，计算**每步答案分布香农熵** $H_k = -\sum_a \hat{p}_k(a)\log \hat{p}_k(a)$——属于多步生成探针，绝非零生成 Prefill！ | **FAIL (Blocking)** |
| 15–30 | **其余 16 篇核验**：Qwen3 (`2505.09388`)、Qwen3-Coder-Next (`2603.00729`, 800K/Mini-SWE-agent/70%+)、DeepSeek-V3.2 (`2512.02556`, >1800 env/>85K)、DeepSeek-V4 (`2606.19348`, 1.6T/49B & 284B/13B)、DeepSeek-V4.1-Flash (`2609.19969`)、Kimi K2.5 (`2602.02276`, Zero-Vision SFT)、GLM-5 (`2602.15763`, `slime`)、Seed1.5-Thinking (`2504.13914`, 400K=300K+100K)、Rubric-Based GRM (`2604.16335`)、Progressive Contraction (`2610.12933`, 0.17–0.22% / >450×)、TRACE (`2607.13988`)、GDCR/SAPO (`2605.29697`)、T-SHIRT (`2506.01317`, 5% / +5.48)、CurioSFT (`2602.02244`)、OSW-FT (`2609.00734`)、SWE-TRACE (`2604.14820`)、Wang et al. 80/20 Rule (NeurIPS 2025) | 全部 ID / 标题 / 核心主张经 `search_web` 独立核实 | ✅ 全部真实且核心数字吻合 | 无 Fabricated Citations。 | **PASS (16/16)** |

---

## 二、Math & Conceptual Rigor（`01_metrics_foundations.md`）

对报告 01 的全部数学定义、数值表与推导进行逐项验算：

1. **已通过验证（Exact PASS）**：
   - **Table 1.1 数值手感表（Lines 66–75）**：全部 10 行（NLL `0.05` 至 `10.00`）经 Python 验算与 $e^{-\text{NLL}}$、$e^{\text{NLL}}$ 精确吻合（`NLL=2.30` 对应 $e^{2.30}=9.974 \approx 10.0$）。
   - **IFD 信息论等价推导（Lines 117–118）**：$\text{IFD}_{\text{ppl}} = \exp(\text{NLL}(A|Q)-\text{NLL}(A)) = \exp(-\frac{1}{N}\text{PMI}(Q;A))$ 代数精确，且原论文 Cherry LLM (`arXiv:2308.12032`) 确为 $\text{IFD}(Q,A)=s_\theta(A|Q)/s_\theta(A)$（交叉熵均值比）。
   - **BPB 跨词表转换（Line 306）**：$\text{BPB}_\theta(u|c)=\frac{\sum_{t\in u}\ell_{\theta,t}}{\text{bytes}(u)\cdot \ln 2}$ 单位与换算精确。
   - **EL2N $\sqrt{2}$ 上界证明（Lines 320–321）**：$\|p_t - e_{y_t}\|_2 = \sqrt{1 - 2p_t(y_t) + \sum_v p_t(v)^2}$；在 $p_t(y_t)=0$ 且某错词 $p_t(v^*)=1$ 时取全局极大值 $\sqrt{2}\approx 1.4142$；在 $K$ 词均匀高熵分布下取 $\sqrt{1-1/K} < 1$（趋近 1.0）。代数完全严谨。
   - **Tool Transition Entropy（Line 381）**：$H_{\text{trans}} = -\sum_{u,v}P(u,v)\ln P(v|u) = H(V|U)$，即一阶马尔可夫链条件熵率，精确。

2. **需修正 / 补严的数学细节**：
   - **[MODERATE] LESS 公式疏漏（Lines 331–333）**：
     - 报告写为 $\text{Score}_{\text{LESS}}(z) = \max_{z' \in \mathcal{D}_{\text{val}}} \sum_{t=1}^{T} \cos(\tilde{\Gamma}(z', \theta_t), \tilde{\Gamma}(z, \theta_t))$。
     - 对照 Xia et al. (ICML 2024, `arXiv:2402.04333`) 原公式有两处不精确：(1) 跨 checkpoint 求和漏乘平均学习率权重 **$\bar{\eta}_t$**（$\sum_{t=1}^{T}\bar{\eta}_t \cos(\cdot,\cdot)$）；(2) 在 LESS 中，训练样本使用 Adam 预条件梯度投影 $\tilde{\Gamma}(z, \theta_t)$，而**验证样本使用原始 SGD 梯度投影 $\tilde{\nabla}\mathcal{L}(z', \theta_t)$**（且单任务是对验证集取平均梯度，多子任务才对各子任务取 $\max$）。建议按原论文补全。
   - **[MINOR] IFD “紧密等价”表述偏松（Lines 113–122）**：
     - $\text{IFD}_{\text{loss}} = a/b$ 与 $\text{IFD}_{\text{ppl}} = e^{a-b}$ **仅在红线 $1.0$ 处等价**（$a/b > 1 \iff e^{a-b} > 1 \iff a > b$），但**样本排序并不单调等价**！反例：$(a_1, b_1)=(0.2, 0.4)$ 得 $a/b=0.50, e^{a-b}=0.819$；而 $(a_2, b_2)=(2.0, 3.0)$ 得 $a/b=0.667, e^{a-b}=0.368$——两者排序完全相反！应改为“共享同一红线 $\text{IFD}=1.0$，但对相对比例与绝对差值的敏感度不同（排序不等价）”。
   - **[MINOR] Facility Location 次模 $(1-1/e)$ 保障缺少非负前提（Line 410）**：
     - $F(S) = \sum_{i\in V}\max_{j\in S}\text{sim}(i, j) + \lambda\sum_{j\in S} q(j)$ 满足 Nemhauser et al. (1978) 的 $(1-1/e)$ 贪心下界，**必须满足 $\text{sim}(i,j) \ge 0$ 且 $q(j) \ge 0, \lambda \ge 0$**（单调非降且非负）。若直接用可为负的原始余弦相似度或 z-score 化的 $q(j)$，会破坏单调性！应显式注明需截断/平移至非负。
   - **[MINOR] $\text{Conflict}_t = \max(0, \ell_t - H(p_t))$ 边界说明（Lines 177–178）**：
     - 若模型呈高熵平坦分布（如 20 个候选均匀 $H \approx 3.0$）但教师 token $y_t$ 落在极远尾部（$p=0.001, \ell_t=6.91$），此时 $\text{Conflict}_t = 3.91$ 同样很高但并非低熵。因此实操中若要严格隔离象限 III（高 NLL + 低熵），应搭配显式低熵门限（如 $H(p_t) < \tau_H$）。
   - **[MINOR] 算例数字与词表对齐（Lines 41, 194, 411）**：
     - Line 194：11,400 个均值 0.12 + 600 个均值 2.80，若其余 11,400 token 均为 0.12，则 Top-10% (1,200 token) 均值为 **1.46**（非 `~1.55`，除非注明 11,400 token 内高尾均值约 0.30）；
     - Line 41：Qwen2.5/3 词表为 ~151K，而本工作区实际目标模型 `Qwen3.8-Flash-Next` 词表为 **`248,320`**（见报告 03）；
     - Line 411：$\mathbb{D}^2$ Pruning 原论文反向消息传递核为 $\exp(-\gamma_r \|v_{s^*} - v_j\|^2) \cdot x_{s^*}'$（核宽在指数内，无额外外系数 $\gamma$，属轻微记号差异）。

---

## 三、Local Empirical & Code Verification（`03_empirical_nll_ppl_forensics_and_compute.md`）

### 3.1 独立源码与磁盘实证复现清单

*(注：下表完整留档 Round-1 初审检出记录；表内 2 项 `FAIL` 均已在 Round-2 修正并复核 PASS，详见第五部分。)*

| 核验项 | 报告 03 声明 | 独立只读实测结果 | 判定 |
|---|---|---|---|
| **凭据泄漏扫描** | 全程零凭据输出 | 正则全扫 `01/02/03` 三份报告：`0 hits` | **PASS** |
| **`calc_step_mean_nll.py`** | `VERSION=4`、清空 `reasoning_content=""`（L161）、Jinja AST 5 区域无重叠划分、`high_nll_threshold=3.0`（L836）、`workers=1`、`os.fsync`（L786） | 逐行读 `calc_step_mean_nll.py` (L78-L265) 及 `meta.json` (L1-L24) 完全吻合 | **PASS** |
| **`swe-annotated-v5.nll-window250000.jsonl` 全量 & 前 1,000 行** | `7,728` 轨、`664,591` 步、`71,359,657` tok、滑窗 `11` (`0.14%`)；区域：`tool_format 20.83% @ 0.0300`、`tool_name 1.90% @ 0.0684`、`tool_args 77.08% @ 0.3039`、`content 0.20% @ 0.8669`；前 1K：`83,769` 步、`Spearman=-0.4549`、报错轮 `0.3093` vs `0.2753` (`+12.4%`)、恢复轮 `0.2623` vs `0.2796` | 独立流式全扫 `3.5 GiB` 文件，**全部数值精确复现到小数点后 4 位**！（注：`hi_ratio` 未四舍五入增幅 `+15.7%`，四舍五入后 `2.98/2.57-1 = +16.0%`，属轻微舍入差异） | **PASS** |
| **`score_vendor_ppl.py`** | `enable_thinking=False`（L139–141）、删 `reasoning`/`reasoning_content`、`VLLM_API_KEY` 鉴权无硬编码 | 逐行读 `score_vendor_ppl.py` (L113-L220) 完全吻合 | **PASS** |
| **`ppl_scientific_correct.jsonl` 分布** | `n=99,631`, `Spearman=-0.7071`, `<=16 tok` `92.63%` 进 Top 50%，且**“独占 100.00% Top 1%”**（L13, L159）同时 `65–256 tok` 占 **`0.10%`**（L161） | `n=99,631`, `Spearman=-0.7071`, `p50=2.1630`, `p99=55.1255`, `<=16 tok` Top 50% `92.63%` 精确复现；❌ **但 Top 1% 占比列相加 = `100.10%`！** 实测 `>=p99 (55.1255)` 共 `997` 条：`<=16 tok` 占 **`996/997 = 99.90%`**，`65–256 tok` 占 **`1/997 = 0.10%`**（严格 Top 996 条同为 `995/996 = 99.90%` + `1/996 = 0.10%`） | **FAIL (Blocking)** |
| **`ThreeJS` `utils.py` & manifest** | `rep_4/rep_8/rep_16` 公式、`3,445 -> 3,356`、`89` 淘汰（`35/41/41/28` 重叠） | 读 `utils.py` (L1-L46) 与 `manifest` (L1-L45) 100% 吻合 | **PASS** |
| **`mark_duplicate_tool_calls.py` & `add_extra_tools.py`** | `len(tools)>3` 同名 3 连全标；30% 注入 5 个虚构工具 | 读源码完全吻合 | **PASS** |
| **我方 `group_split_receipt.json`、`ledger.json`、`verifiers.jsonl`、`posttrain-closed-loop/scripts/`** | `49,572` 源 / `77,288` 段 / `1,067,397,318` sup tok / `~3.437B` 总 tok；v2 全量 `50,214` / `78,383` / `3,486,085,434`；9 分片表与 8 个现成脚本 | 独立校验 `group_split_receipt.json`、`ledger.json`、全量扫描 `verifiers.jsonl`（按比例精确算得 `3.4371B`，9 分片 `mean_tok / zero_err% / has_2.0%` 逐行 100% 吻合），8 个脚本均在位 | **PASS** |
| **第 4 部分 `Qwen3.8-Flash-Next` 硬件拓扑与算力测算** | 声称 `Qwen3.8-Flash-Next` 仅 **`~3.5B` 激活**、因 `num_kv_heads=2` 适配 **`TP=2`（`~53 GiB` 权重/卡）**、单台 8×H100 可跑 **`DP=4 × TP=2`（4 副本/节点，3 节点 `12×TP=2`）**、参考 `qwen4-sglang-deploy/SKILL.md` | ❌ **CRITICAL BLOCKING ERROR**：将 **`Qwen4-35B-A3B` (`105.84 GiB` BF16, ~3B 激活, SGLang `DP=4×TP=2` ~53 GiB/卡)** 与 **`Qwen3.8-Flash-Next`** 严重张冠李戴！实测 `${MODEL_ROOT}/Qwen3.8-Flash-Next` 131 个 safetensors 总计 **`335.28 GiB`**（`experts = 229.69 GiB` + `ngram_ple = 95.43 GiB` + `attn/embed/other = 10.16 GiB`；**即使剥离 ngram_ple 仍有 `239.85 GiB`**），**物理上绝无可能装进 `TP=2`（160 GiB）**！激活参数实算约 **`5.5B–6.5B`**（routed experts `2.41B` + shared `0.24B` + linear_attn `2.09B` + full_attn `0.67B` + lm_head `0.64B`）。核查我方真实集群运行回执（`ORCHID_FLOW_V2_PILOT36_ZPD_CALIBRATION_REPORT_20261215.md#L32-L33`, `REAL_AB47_PILOT36_ZPD_CALIBRATION_REPORT_20261216.md#L38`, `active_stage2_job_ids.json`）：`Qwen3.8-Flash-Next`（`--profile flash-next-256k`）实际部署拓扑为 **`TP=8`（单台 8×H100 仅 1 个副本，3 台共 3 个副本）**，且引擎为 **`vllm-0.32.0-tp8`**（原生支持 vLLM `/v1/completions` `prompt_logprobs=0`）！ | **FAIL (Critical Blocking)** |

---

## 四、Cross-Report Consistency & 最终蓝图对齐规则（5 大冲突消解）

即使三份报告各自修正完毕，面向最终 **50K → 10K/20K Qwen3.8-Flash-Next Agent SFT** 蓝图时，三份报告之间仍存在 **5 处关键张力**，Coordinator 综合定稿必须采用如下统一裁决规则：

1. **张力 1：错误轮 / 重试率 vs 错误-恢复价值（`01` & `02` vs `03`）**
   - `01`（ERR）与 `02`（`Open-SWE-Traces` `2606.16038`、`Qwen3-Coder-Next` `2603.00729`）主张保留含真实报错后成功修复的轨迹；`02`（`Han 2607.17205`、`Nemotron 3 Ultra`、`TQS`）重罚 `error-retry rate` 与死循环；`03` 实证证明 `tool.has_error=True` 动作轮 NLL 偏高 **`+12.4%`**，而紧随报错后的恢复轮 NLL 反而更低（`0.2623`）。
   - **裁决规则**：① 轨迹难度聚合**必须剔除 `loss_scale == 0.0` 轮**，防止报错轮虚抬 NLL；② Tier 0 坚决淘汰高 `error-retry rate`、Edit-Test 振荡、低 `PED` 与 `unresolved_tail_error` 轨迹；③ 用结构标签（含实质 `loss_scale == 2.0` 恢复轮且低重试率）而非裸 NLL 显式保护良性报错-恢复配额。

2. **张力 2：Prefill 打分保留 vs 清空 `reasoning_content`（`01` vs `02` vs `03`）**
   - `01` 推荐 Pass 1 先清空思考（防思考链条件塌缩）；`02` 的 **HES (`2605.22389`)** 强依赖保留 `<think>` 计算高熵分叉点；`03` 实测我方 9-Corpus 中 `reasoning_content` 占 assistant 字符 **`38.0%–86.7%`**（多半核心分片达 `75%–87%`）。
   - **裁决规则**：**Pass 1 全量保留 `reasoning_content`**（一次前向同时拿到 6 区域 NLL + 思考/动作双域 HES + 思考-动作矛盾排雷）；对 Tier 0 + Pass 1 筛选后的 **~25K–35K 候选**补跑 **Pass 2 清空思考 Prefill**（token 减量 ~25%–29%），提取无剧透动作难度 `tool_args_nll_no_think` 与思考增益 $\Delta_{\text{think}}$。

3. **张力 3：On-Policy `Pass@4` 沙盒标定 vs 静态无沙盒语料现实（`01` vs `03`）**
   - `01` 建议从 50K 池抽 500–2,000 条带可执行沙盒的任务跑 `Pass@4`；但 `03` 与 `ledger.json` 证实我方 9-Corpus 50K 全部为**静态无沙盒历史轨迹**（`answer_pass = UNKNOWN`）。
   - **裁决规则**：50K 池内部不具备直接重放条件，改用 **双锚定替代**：① 用外部/内部非 Holdout 可执行评测 dev 集（严格遵守 Holdout 隔离红线）做离线代理相关性验证；② 在 50K 池内采用 **Base-vs-Strong Excess Loss**（`Qwen3.8-Flash-Next` vs `Qwen3.8-27B` 或更强参考）+ **1K–2K 分层 Rubric Judge 抽检标定**。

4. **张力 4：目标模型算力与词表基线统一（`01` & `03`）**
   - 统一目标模型精确规格：**`Qwen3.8-Flash-Next`**，`vocab_size = 248,320`（非 Qwen3 的 151K），全量权重 **`335.28 GiB`**（非 `Qwen4-35B-A3B` 的 `105.84 GiB`），集群标准部署为 **`TP=8`（1 副本 / 8×H100 节点，3 节点 = 3 副本）**、引擎 **`vllm-0.32.0-tp8`**（原生支持 `prompt_logprobs=0`，无需迁 SGLang 适配即可复用 参考脚本 `prompt_logprobs` 协议）。正式全量前必须先跑 **`N=50` 条 64K 实测吞吐基准**校准总耗时。

5. **张力 5：Tier 2 Judge 投放规模与工具选型（`01` vs `02`）**
   - `01` 提出仅对 2K–3K（5%–7%）高 Conflict 象限 III 调 Frontier Judge；`02` 提出 10%–25% 边界带并引入本地 30B MoE 专用验证器（`SWE-Critix`）+ 多维 Rubric / 成对排序（`2610.17158`）。
   - **裁决规则**：拆分为 **Tier 2a（`$0` 本地）**：对 8K–12K 边界/灰区用本地 `Qwen3.8-Flash-Next`（或微调验证器）跑紧凑摘要多维 Rubric 审校；**Tier 2b（定向高精 Judge）**：仅对 **1.5K–3K** 高 Conflict 象限 III 与抽检标定集调用 内部强模型推理池（`${INTERNAL_LLM_API}` 优先）强模型做多维 Rubric / Pairwise 终裁（严禁二元平局与无锚点 0–100）。

---

## 五、Round-1 → Round-2 修订闭环复核回执（全部 **RESOLVED & VERIFIED**）

- **`@frontier-2026-survey`（`02_frontier_2026_survey.md`，3 Blocking + 2 Moderate → 全部 VERIFIED）**：
  1. ✅ `[Blocking -> FIXED]` `TQS` (`arXiv:2610.13152`, L161–167, L258)：5 项缩写全部更正为 `OEC=Observation Entropy Collapse`、`PSN=Progressive Scope Narrowing`（Kendall $\tau_K$）、`TTE=Tool Transition Entropy`、`SCP=Solution Commitment Point`、`PED=Post-Error Diversity`；
  2. ✅ `[Blocking -> FIXED]` `Entropy Trajectory Shape` (`arXiv:2603.18940`, L14, L17, L217, L223–225, L244, L266, L285, L290)：已全文纠正为每步前缀采样 $m=5$ 次短补全估算经验答案熵（非单次 Prefill），并将单次 Prefill 步级 token 熵近似明确移入「待 Pilot 验证假设 A」；
  3. ✅ `[Blocking -> FIXED]` `TACA` (`arXiv:2611.11330`, L181, L243, L270)：已全文纠正为 Agentic RL 信用分配中“失败轨迹每轮工具 token 多于正确轨迹导致负净工具信用”；
  4. ✅ `[Moderate -> FIXED]` `The Format is the Filter` (`arXiv:2610.17158`, L17, L250, L272, L287)：已修正为 `7–12 档`（含 Rényi $\alpha=1$: 9.1–12.4, $\alpha=2$: 7.0–9.9）及 `77%–78%` 二元顶分平局率；
  5. ✅ `[Moderate -> FIXED]` `Han (2026-07)` (`arXiv:2607.17205`, L168–170, L259, L286, L290) 显式披露主指标为 held-out CE loss（`3.6%`, $p=0.016$），`AES` (`2611.11901`, L226–228, L267) 明确标注为 RL 长度控制算法（最高减长 52.9%）启发式迁移至 SFT。
- **`@local-ref_pipeline-audit`（`03_empirical_nll_ppl_forensics_and_compute.md`，2 Blocking + 1 Minor → 全部 VERIFIED）**：
  1. ✅ `[Blocking -> FIXED]` 第 4 部分及 TL;DR（L22, L293–327）：已与 `Qwen4-35B-A3B` (`105.87 GiB`, SGLang `DP=4×TP=2`) 明确切割，改为 `Qwen3.8-Flash-Next` 实测 `335.28 GiB / 180.0B / 6.00B–6.64B` 激活与真实 **`TP=8` on `vllm-0.32.0-tp8`** 拓扑；新增 `stage2_qwennext_summary.json` 实测锚点（经复核精确一致：`262,423,667` prompt tok + `5,317,417` completion tok / `2,837.44s` = `92,486` prompt tok/s across 3 nodes = `30.8K`/node），重算全部耗时（`1-node: 11.9–23.9h`, `3-node single: 4.0–8.0h`, `3-node tiered dual: 5.1–10.3h`, `3-node full dual: 6.9–13.9h`）并验算通过；
  2. ✅ `[Blocking -> FIXED]` `ppl_scientific_correct.jsonl` Top 1% 表（L13, L157–164）：修正为 `<=16 tok` **`99.90%` (`996/997`)**、`65–256 tok` **`0.10%` (`1/997`)**，合计精确 `100.00%`；同时更新 `step_high_nll_ratio` 为未舍入 `+15.7%`（L18, L121）；二次全扫 0 凭据泄漏。
- **`@metrics-foundations`（`01_metrics_foundations.md`，1 Moderate + 4 Minor → 全部 VERIFIED）**：
  1. ✅ `[Moderate -> FIXED]` LESS 公式（L330–333）：已补全平均学习率权重 $\bar{\eta}_t$ 与非对称 $\tilde{\nabla}\mathcal{L}(z', \theta_t)$ / $\tilde{\Gamma}(z, \theta_t)$；
  2. ✅ `[Minor -> FIXED]` IFD（L113–118）明确“仅共享红线 1.0、排序不等价”并附数值反例；Facility Location（L410）补充 $\text{sim}\ge 0, q(j)\ge 0$ 非负单调前提；$\text{Conflict}_t$（L176–178, L438, L465）补充低熵门控 $H(p_t)<\tau_H$；Line 194 算例写明平坦背景 `1.46` / 次高尾 `~1.55`；Line 41 对齐 `Qwen3.8-Flash-Next` 实测词表 `248,320`。

### 残留非阻塞注意事项（供 Coordinator 综合定稿）
1. **单次 Prefill 真实 64K 吞吐待 `N=50` 压测标定**：报告 03 的 `40K–80K` tok/s per `TP=8` 节点（`4.0–8.0h` on 3×8×H100）是从 Stage-2A 混合解码（`30.8K` prompt tok/s/node）外推的合理工程区间，上线全量前必须先跑 `N=50` 条 64K 极端长样本压测确认实测 tok/s 与显存水位。
2. **报告 01 与 03 的 Pass 顺序与无沙盒标定对齐**：请直接按第四部分 5 条裁决规则统一蓝图（Pass 1 保留 `reasoning_content` 同步拿 6 区域 NLL + 思考/动作双域 HES；Pass 2 清空思考仅扫 25K–35K 候选算无剧透动作 NLL + $\Delta_{\text{think}}$；静态 50K 池无在线 Docker 沙盒，以 Base-vs-Strong Excess Loss + 1K–2K 分层 Rubric 抽检 + 外部非 Holdout dev 集代理标定替代池内 `Pass@4`）。


---

## 六、Round-3 终稿合成复核回执（`README.md` — **PASS，准予交付**）

对 `@synthesizer` 产出的 [README.md](README.md)（`486` 行，`77.6 KB`）完成全量自动化扫描与逐行技术核验：

| 核验维度 | 核验结果 | 证据摘要 |
|---|---|---|
| **凭据与安全红线** | **PASS** | 凭据正则全扫 `0 hits`；无私有桌面协议链接；Holdout 隔离与三字段交付契约 `["uuid", "messages", "tools"]` 完整保留。 |
| **5 条跨报告裁决规则执行** | **PASS (5/5)** | ① 剔除 `loss_scale=0.0` + 显式保护 `clean_recovery` `2.0` 配额；② Pass 1 保思考（6 区域 + 双域 HES）→ Pass 2 清思考（~25K–35K 算 $\Delta_{\text{think}}$）；③ 静态无沙盒池双锚定（Excess Loss + 1K–2K Rubric + 外部非 Holdout dev）；④ `Qwen3.8-Flash-Next` 真实 `335.28 GiB / 180.000B / 6.00B–6.64B 激活 / TP=8 on vllm-0.32.0-tp8`（与 `Qwen4-35B-A3B` 显式区分）+ `N=5`/`N=50` 压测门禁；⑤ Tier 3a (`$0` 本地 8K–12K) + Tier 3b (`1.5K–3K` 强模型推理池 5 维 Rubric/Pairwise)。 |
| **反回退扫描（Round-1 全部已修 Bug）** | **PASS (0 回归)** | 确认 TQS 5 缩写、Entropy Trajectory Shape 非单次 Prefill、TACA RL 定义、`2610.17158` (`77–78%` 平局 / `7–12` 档)、Han held-out CE 披露、AES RL 迁移说明、LESS 公式、IFD 反例、Facility Location 非负前提、`Conflict_t` 低熵门控、`99.90% + 0.10% = 100.00%` Top 1% 表均零回归。 |
| **本地路径 链接与行号有效性** | **PASS (46/46)** | 全文 `46` 个 本地路径 链接对应磁盘文件 100% 存在，`0` 越界 `#L` 行号引用。 |
| **Mermaid 语法核验** | **PASS** | 1 个 `flowchart TD` 图块，全部 9 个节点标签均双引号包裹，无 HTML 标签与嵌套引号冲突，层级命名（Tier 0/1a/1b/2/3a/3b）与正文 100% 一致。 |

- **给 Coordinator 的轻微润色建议（非阻塞）**：正文第 4、323、366 行提及内部草稿文件名 `04_verification_audit.md`，转为面向用户的最终交付文档时可改为自然语言表述（如“经独立技术复核”）以保持对外整洁；第 392 行 `Qwen3.8-27B` 权重写作 `~54 GiB`（safetensors 实测为 `51.75 GiB / 55.56 GB`），如需精确可顺手微调为 `51.75 GiB (55.6 GB)`。
