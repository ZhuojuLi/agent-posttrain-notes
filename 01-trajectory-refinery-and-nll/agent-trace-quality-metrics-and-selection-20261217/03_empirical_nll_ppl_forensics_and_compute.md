# 本地代码库与团队参考管线 指标选样工程法医审计报告

> 公开整理版 · 2026-12-17。环境路径、内部服务地址与私有分片代号已泛化脱敏；详细核验与跨分册导航见 [总纲 README.md](README.md)。


> **审计性质**：严格只读（Read-Only）工程法医审计（未修改 `${SHARED_DATA}/` 与 `${WORKSPACE}/` 下任何脚本与数据；全程零凭据/密钥输出）。  
> **审计日期**：`2026-12-17`  
> **目标对象**：(A) 团队参考管线 在 `${SHARED_DATA}/reference_corpora/` 中的 NLL / PPL / 质量指标选样脚本与真实产出分布；(B) 我方 `${WORKSPACE}/` 现有 9-Corpus 64K Agent SFT 交付包（`50,214` 源 / `78,383` 段；Train 拆分 `49,572` 源 / `77,288` 段）与后训练闭环工具链；(C) 双方能力差值诊断与集群 H800/H100 单次 Prefill 打分吞吐/成本测算。

---

## 执行摘要（TL;DR）

1. **参考脚本 已建成的核心基础指标资产（4 套脚本）**：
   - **单次因果 Prefill 步级 + 区域级 NLL 引擎**：`calc_step_mean_nll.py` (L1-L886) 通过改写 Jinja AST（`MarkAssistantBranches` (L261-L298) + `MarkFieldExpressions` (L184-L203)）在**单次前向 Prefill** 中为整条多轮轨迹同步产出 `stepwise_nll`（10 维分布统计）与 `fieldwise_nll`（`content / tool_call / tool_name / tool_args / tool_format` 严格无重叠划分），已在 `7,728` 条 SWE 轨迹上全量跑通（`Qwen3.8-27B`，耗时 ~`6.31h`）。
   - **零生成最终回答内容 PPL 难度排序器**：`score_vendor_ppl.py` (L1-L310) 用 `Qwen3.8-Flash-Next` 在 `enable_thinking=False` 下批量打分 `99,631` 条科学问答并切出 `top50%_hard_scientific_correct.jsonl`；但实测暴露严重长度混淆（**`Spearman(answer_tokens, ppl) = -0.7071`**，`<=16 token` 短答 `92.63%` 落入 Top 50% 且占全库 Top 1% 的 **`99.90%`**（`996/997`））。
   - **CoT 重复率与推理/代码比过滤**：`utils.py` (L8-L46)、`eda.ipynb` (L40-L120) 与 `export_openai_jsonl.py` (L16-L22) 用 `reasoning_length <= 30,000`、`reasoning_code_ratio <= 3.0`、`rep_8 <= 0.03`、`rep_4 <= 0.18` 清洗单轮代码生成 CoT。
   - **工具调用形态标注与抗干扰增广**：`mark_duplicate_tool_calls.py` (L24-L55)（工具名连续 >=3 轮重复标记）、`add_extra_tools.py` (L34-L81)（30% 轨迹注入 5 个虚构干扰工具 schema）、`add_assistant_loss.py` (L27-L65)（4 档 `loss_scale`）。
2. **本次只读实测揭示的 3 个关键反直觉事实（直接制约选样策略）**：
   - **事实 A（模板格式稀释效应）**：在 `7,728` 条 SWE 轨迹（`71.36M` assistant tokens）中，XML 标签 `tool_format` 占 **`20.83%`** token 但平均 NLL 仅 **`0.0300`**；`tool_name` 占 `1.90%`（NLL `0.0684`）；真正承载决策不确定性的 `tool_args` 占 **`77.08%`**（NLL **`0.3039`**，为格式区的 **10.1×**），`content` 占 `0.20%`（NLL **`0.8669`**）。不做 `fieldwise_nll` 拆解会被短步 `tool_format`（占比可达 36%–57%）严重拉低。
   - **事实 B（原始高 NLL 同时富集“短轨迹”和“工具报错轮”）**：在 `swe-annotated-v5.nll-window250000.jsonl` 前 1,000 条（`83,769` 步）实测中，**轨迹 NLL 与总步数强负相关**（`Spearman(num_steps, token_mean_nll) = -0.4549`）；**引发 `tool.has_error=True` 的 assistant 轮次 `step_mean_nll` 比正常轮高 `+12.4%`**（`0.3093` vs `0.2753`，`high_nll_ratio` 为 `0.0298` vs `0.0257`，未舍入增幅 `+15.7%`），而紧跟报错后的恢复轮 NLL 反而更低（`0.2623` vs `0.2796`）。因此**裸按高 NLL 选样会同时偏向短轨迹并富集错误动作/噪声**，必须排除 `loss_scale=0.0` 轮次、按长度/步数分桶去混淆，并引入 Base-vs-Strong 超额损失（Excess Loss / RHO-Loss / IFD）。
   - **事实 C（清空 `reasoning_content` 在我方 9-Corpus 中会漏掉 55%–87% 监督主干）**：抽样 9 个分片显示，`reasoning_content` 占 assistant 字符的 **`38.0%–86.7%`**（其中 `06_terminal_reflex` `86.7%`、`07_mixed_agent_clean` `85.1%`、`05_repo_synthesis` `80.7%`、`09_swe_review` `75.2%`）。参考脚本的 `calc_step_mean_nll.py` 强制清空 `reasoning_content=""`，完全盲视 CoT 质量与「思考→动作」信息增益。
3. **我方现有资产与立即落地的算力估算**：
   - 我方已完成高质量基础设施（9 语料去污零泄露、4 档 `loss_scale` + Swift 透传补丁、64K 原子事务切分、`verifiers.jsonl` 完备 sidecar，以及 `posttrain-closed-loop/scripts/` 下现成可复用的 `ppl_anomaly_prescreen.py` 与 `partition_and_d2_curate.py` D² 多样性采样器），但**Agent SFT 尚未接入任何模型内生信息量指标（NLL / Entropy / Excess Loss / Δ_think）与轨迹级多样性核心集选样**。
   - 我方 `77,288` 条 Train 64K 窗口（总计 **`3.437B`** exact Qwen3.8 tokens，全部 `<= 65,280` 无需滑窗）在真实目标模型 **`Qwen3.8-Flash-Next`**（实测 `180.0B` 总参 / **`335.28 GiB`** BF16，主干激活 **`6.0B–6.6B`**，标准集群部署为 `--profile flash-next-256k` 的 **`TP=8` on `vllm-0.32.0-tp8`**，即每台 8×H100 节点 1 副本，原生支持 `prompt_logprobs=0`）上跑完 **单次完整保留思考 Prefill**：**1 台 8×H100 约 `11.9–23.9h`；3 台 8×H100（同 Stage-2 集群规模，3 个 `TP=8` 副本）约 `4.0–8.0h`（外网 API 成本 `$0`）**；若对初筛 `~30K` 候选补跑 Pass 2 清空思考以计算 `Δ_think`，3 台总计约 **`5.1–10.3h`**（全量 77K 双 Pass 约 `6.9–13.9h`）。正式放量前需先以 `N=50` 条 64K 实测吞吐标定。

---

## 第一部分：参考脚本 指标选样脚本深度解剖（代码 + 实测分布）

### 1.1 `calc_step_mean_nll.py`：单次因果 Prefill 的步级 + 区域级 NLL 引擎

- **源文件**：`calc_step_mean_nll.py` (L1-L886)（版本 `VERSION = 4`）、单测 `test_calc_step_mean_nll.py` (L1-L200)
- **实跑元信息**：`swe-annotated-v5.nll-window250000.jsonl.meta.json` (L1-L24)

#### (1) 核心算法与数学定义

1. **输入构造与思考清空（`normalize()` (L155-L174)）**：
   - 深拷贝 `messages` 与 `tools`，仅保留白名单键 `{"role", "content", "reasoning_content", "name", "tool_call_id", "tool_calls"}`。
   - **强制清空所有消息的推理字段**：`message["reasoning_content"] = ""`（`L161`），并将 JSON 字符串化的 `tool_calls[].function.arguments` 和 `tools[].function.parameters` 解析为 dict 对象以适配 Qwen ChatML Jinja 模板。写回输出 JSONL 时保留原始 `record`（含原 `reasoning_content`）不被修改。
   - **语义含义**：该脚本测的是 **“无 CoT 辅助下，仅凭历史观测（system/user/tool + 历史无思考动作）直接预测每步 content 与 tool_calls 的条件交叉熵”**。

2. **Jinja AST 零失真边界与子区域归因（`L177-L425`）**：
   - 相比正则匹配 `<tool_call>`（会被正文/参数里字面出现的 `<tool_call>` 骗过），参考脚本 在 `transformers._compile_jinja_template` 得到的 Jinja AST 上直接做两级 `NodeTransformer`：
     - `MarkAssistantBranches` (L261-L298)：精准定位 `message.role == "assistant"` 分支，首尾插入 `step_marker("begin"|"end", loop.index0)`。
     - `MarkAssistantRegions` (L205-L217) + `MarkFieldExpressions` (L184-L203)：在 `for ... in message.tool_calls` 循环体首尾插入 `step_boundary("tool_call", ...)`，并将 `content`/`message.content`、`tool_call.name`、`args_name`/`args_value` 输出表达式分别包裹为 `content`、`tool_name`、`tool_args`。
   - 渲染时使用随机 UUID nonce（`\x00<nonce>:<edge>:<kind>:<id>\x00`，`L330-L353`），剥离标记后硬断言 `"".join(pieces) == plain`（`L375-L376`），保证渲染文本逐字节零改写。
   - **剔除固定模板前后缀**：每条 assistant 块剔除 `--assistant-prefix`（默认 `<|im_start|>assistant\n<think>\n\n</think>\n\n`，`L838`）和 `--assistant-suffix`（`<|im_end|>`，`L840`）。
   - **精确 Token 边界与 `tool_format` 补集划分（`L220-L258`, `L394-L423`）**：
     - 全轨迹用 fast tokenizer 一次性编码并取 `offset_mapping`，`bisect_right/bisect_left` 定位 `[first, stop)` 并硬断言首尾 token 不跨出 `[a, b]`（防止混入角色头/结束符 token）。
     - 在每个 `tool_call` 区间内，用 `complement()` (L220-L232) 减去 `tool_name` 和 `tool_args`，剩余字符（如 `<tool_call>\n<function=`、`>\n<parameter=`、`</parameter>\n</function>\n</tool_call>`）全部归入 `tool_format`。
     - 跨区域 BPE token 按**字符覆盖最多者归属**，平局按语义优先级 `tool_args (3) > tool_name (2) > content (1) > tool_format (0)` 决断（`L245-L258`），保证 4 个原子区域对监督 token 形成**无间隙、无重叠、和守恒的完备划分**（`validate_scores()` (L623-L635) 强校验加权和恒等）。

3. **单次因果 Prefill + 250K 滑动窗口（`L424-L488`, `L503-L545`）**：
   - 利用自回归因果注意力，仅发送 `ids[:max_stop]` 到 vLLM `/v1/completions`（`prompt=ids`, `max_tokens=1`, `temperature=0`, `prompt_logprobs=0`, `add_special_tokens=False`），**一次前向即可同时得到全轨迹所有轮次的 exact token logprob**。
   - **严格取真实输入 token 概率（`token_logprob()` (L490-L500)）**：要求 `str(token_id)` 必须在 `prompt_logprobs[i]` 中，拒绝 top-1 替代或重新归一化；对数值有限性及 `<= 1e-6` 做硬检查。
   - **滑动窗口策略（`windows()` (L503-L510)）**：当 `len(ids) > capacity`（本次配置 `max_model_len=256000`, `max_prompt_tokens=250000`, `window_overlap=125000`, `long_context="sliding"`）时，首窗打分 ``1, end)`，后续窗以 `start = prev_end - overlap` 保留 125K 上下文、仅对新增 `[prev_end, end)` 计分，并将 `start > 0` 窗口内计分的 token 计入 `truncated_scored_tokens`。
   - **稳健工程设计**：`fcntl.flock` 独占锁、含 `tokenizer_sha256` + `template_sha256` + `source_mtime_ns/inode` 的 `.meta.json` 签名防漂移续跑、崩溃残行 `truncate()` 自愈、服务端 CUDA OOM 检测即刻全局停机不盲重试（[L445-L454`）。

4. **三级聚合统计公式（`L78-L135`）**：
   - **Token NLL**：$\ell_t = -\ln p(x_t \mid x_{<t})$（自然对数）。
   - **Step 级（`stepwise_nll`，10 字段）**：对单步非空 token NLL 集合 $\{\ell_t\}_{t=1}^m$，采用线性插值分位数与总体标准差（`statistics.pstdev`），输出：`step_token_count`、`step_sum_nll`、`step_mean_nll`、`step_std_nll`、`step_median_nll`、`step_p90_nll`、`step_p95_nll`、`step_max_nll`、`step_top10pct_nll`（取 $\lceil 0.1 m \rceil$ 个最高 NLL token 均值）、`step_high_nll_ratio`（严格大于 `high_nll_threshold=3.0`，即 $p < e^{-3} \approx 4.98\%$ 的 token 占比）。
   - **Field 级（`fieldwise_nll`，10 字段）**：`content`、`tool_call`（`tool_name ∪ tool_args ∪ tool_format`）、`tool_name`、`tool_args`、`tool_format` 各自的 `*_token_count` 与 `*_mean_nll`（空区为 `null`）。
   - **Trajectory 级（`trajectory_metrics`，12 字段）**：仅统计非空 assistant 步，输出 `num_steps`、`num_assistant_tokens`、`token_mean_nll`（token 加权总均值）、`step_mean_nll`（步均值等权平均）、`step_std_nll`、`step_median_nll`、`step_p90_nll`、`step_max_nll`、`step_top20pct_nll`（取 $\lceil 0.2 S \rceil$ 个最高 `step_mean_nll` 步均值）、`used_sliding_window`、`truncated_scored_tokens`、`truncated_scored_ratio`。

#### (2) 实测真实产出结构与全量分布（`swe-annotated-v5.nll-window250000.jsonl`）

- **文件与耗时回执**：
  - 源文件：`swe-annotated-v5.jsonl`（`3,139,676,170 B`，~`3.0 GiB`）
  - 产出文件：`swe-annotated-v5.nll-window250000.jsonl`（`3,662,316,427 B`，~`3.5 GiB`，**7,728 条轨迹**，**664,591 个非空 assistant 步**，**71,359,657 个计分 assistant tokens**）
  - 模型与端点：`Qwen3.8-27B`（Dense 64 层，`config.json` (L1-L142)），`${LOCAL_VLLM_URL}`，`.meta.json` 创建于 `2026-12-17 08:29:20`，产出文件最后写入于 `2026-12-17 14:47:41`，**墙钟跨度 `22,701s`（`6.31 小时`）**。
  - 滑窗触发率：仅 **`11 / 7,728`（`0.14%`）** 条轨迹触发 250K 滑窗，受有限历史影响的 token 仅 `13,113 / 71,359,657`（`0.018%`）。

- **全量 7,728 条轨迹核心指标分位数**：

| 指标 | 统计单位 | Min | P10 | P25 | P50 | P75 | P90 | P95 | P99 | Max | Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trajectory_metrics.token_mean_nll` | 7,728 轨迹 | 0.0892 | 0.1870 | 0.2214 | 0.2618 | 0.3095 | 0.3515 | 0.3768 | 0.4241 | 0.8971 | 0.2667 |
| `trajectory_metrics.step_mean_nll` | 7,728 轨迹 | 0.0755 | 0.2317 | 0.2563 | 0.2841 | 0.3127 | 0.3395 | 0.3558 | 0.3849 | 0.4467 | 0.2849 |
| `trajectory_metrics.step_p90_nll` | 7,728 轨迹 | 0.2455 | 0.4401 | 0.4797 | 0.5238 | 0.5711 | 0.6144 | 0.6430 | 0.6951 | 0.9186 | 0.5259 |
| `trajectory_metrics.step_top20pct_nll` | 7,728 轨迹 | 0.2656 | 0.4781 | 0.5180 | 0.5628 | 0.6070 | 0.6479 | 0.6736 | 0.7223 | 1.2602 | 0.5630 |
| `trajectory_metrics.num_steps` | 7,728 轨迹 | 10 | 39 | 56 | 80 | 109 | 140.3 | 162 | 206.7 | 298 | 86.0 |
| `trajectory_metrics.num_assistant_tokens` | 7,728 轨迹 | 629 | 3,246 | 5,100 | 7,898 | 11,934 | 16,876 | 20,664 | 29,618 | 45,744 | 9,234 |
| `stepwise_nll.step_high_nll_ratio` (>3.0) | 664,591 步 | 0.0000 | 0.0000 | 0.0000 | 0.0204 | 0.0400 | 0.0620 | 0.0769 | 0.1064 | 0.8135 | 0.0260 |

- **全量区域级（`fieldwise_nll`）Token 加权平均 NLL（揭示严重模板稀释）**：

| 区域 | 总 Token 数 | 占计分 Token 比例 | Token 加权 Mean NLL | 工程解读 |
|---|---:|---:|---:|---|
| `tool_format` | 14,860,764 | **20.83%** | **0.0300** | 纯 XML 标签分隔符，几乎确定性输出；在短步中可占 36%–57%，严重稀释裸 `step_mean_nll` |
| `tool_name` | 1,352,421 | 1.90% | 0.0684 | 3 工具 SWE 环境中函数名极易预测 |
| `tool_args` | 55,004,644 | **77.08%** | **0.3039** | 承载工具调用核心决策信息（NLL 为 `tool_format` 的 **10.1×**） |
| `tool_call` (合集) | 71,217,829 | 99.80% | 0.2423 | 含格式稀释后的整体工具调用均值 |
| `content` | 141,828 | 0.20% | **0.8669** | 仅最终总结/少量自然语言回复，熵值最高（为 `tool_format` 的 **28.9×**） |

- **真实样本结构摘录（Row 0 顶层与前 2 步，已脱敏不含原文）**：
```json
{
  "top_keys": ["_annotation", "messages", "metadata", "programming_language", "tools", "trajectory_metrics", "uuid"],
  "num_messages": 199,
  "num_tools": 3,
  "trajectory_metrics": {
    "num_steps": 99, "num_assistant_tokens": 7136,
    "token_mean_nll": 0.4005, "step_mean_nll": 0.3432, "step_std_nll": 0.2162,
    "step_median_nll": 0.3374, "step_p90_nll": 0.6379, "step_max_nll": 0.8872,
    "step_top20pct_nll": 0.6772, "used_sliding_window": false,
    "truncated_scored_tokens": 0, "truncated_scored_ratio": 0.0
  },
  "step_msg_idx_2": {
    "stepwise_nll": {"step_token_count": 37, "step_sum_nll": 32.8268, "step_mean_nll": 0.8872, "step_std_nll": 2.3384, "step_median_nll": 1.07e-6, "step_p90_nll": 2.7358, "step_p95_nll": 7.4718, "step_max_nll": 9.1953, "step_top10pct_nll": 7.3392, "step_high_nll_ratio": 0.1081},
    "fieldwise_nll": {"content_token_count": 0, "content_mean_nll": null, "tool_call_token_count": 37, "tool_call_mean_nll": 0.8872, "tool_name_token_count": 2, "tool_name_mean_nll": 0.0043, "tool_args_token_count": 14, "tool_args_mean_nll": 1.9099, "tool_format_token_count": 21, "tool_format_mean_nll": 0.2895}
  },
  "step_msg_idx_6_row2": {
    "stepwise_nll": {"step_token_count": 58, "step_mean_nll": 0.2767, "step_median_nll": 0.0003, "step_p90_nll": 0.6686, "step_max_nll": 4.3184, "step_high_nll_ratio": 0.0345},
    "fieldwise_nll": {"tool_name_token_count": 2, "tool_name_mean_nll": 0.0011, "tool_args_token_count": 35, "tool_args_mean_nll": 0.4573, "tool_format_token_count": 21, "tool_format_mean_nll": 0.0020}
  }
}
```
> **关键洞见**：可见单步 token NLL 呈极端右偏（`step_median_nll ≈ 1e-6 ~ 3e-4`，而 `step_p95` / `step_top10pct_nll` 达 `2.3–7.5`）。这证明**绝大多数工具调用 token 是确定性复制，真正决定动作路径分支的是每步占比仅 2%–10% 的高惊异度决策 token（`step_top10pct_nll`、`step_high_nll_ratio`、`tool_args_mean_nll`）**。

- **附加法医发现——NLL 与步数、工具报错、恢复轮的实测相关性（前 1,000 条 / 83,769 步）**：
  - **长度/步数强负相关**：`Spearman(num_steps, token_mean_nll) = -0.4549`，`Spearman(num_steps, step_mean_nll) = -0.3671`，`Spearman(tool_args_token_count, tool_args_mean_nll) = -0.2852`。原因：长轨迹后期积累了丰富的代码库/报错观测上下文，动作条件概率大幅提升，拉低整条轨迹平均 NLL。
  - **错误轮 NLL 显著更高，恢复轮 NLL 反而更低**：
    - 导致 `tool.has_error == True` 的动作轮（`n = 7,010`）：`step_mean_nll` 均值 **`0.3093`**（P50 `0.2812`、P90 `0.5836`），显著高于无报错轮（`n = 76,759`，均值 **`0.2753`**、P50 `0.2444`、P90 `0.5251`，高出 **`+12.4%`**）；`step_high_nll_ratio` 为 **`0.0298`（2.98%）** vs **`0.0257`（2.57%）**（按未舍入均值高出 **`+15.7%`**）。
    - 紧随报错后的恢复轮（`n = 7,010`）：`step_mean_nll` 均值 **`0.2623`**（vs 正常 `0.2796`），`tool_args_mean_nll` 均值 **`0.4048`**（vs 正常 `0.4453`）——因为工具报错信息直接给出了明确修复线索，反而降低了条件困惑度！
  - **直接推论**：**绝不可直接用 `top token_mean_nll` 或 `top step_mean_nll` 选 Agent SFT 轨迹**，否则会系统性偏好“短轨迹 + 高错误动作轮”并惩罚“长程修复成功轨迹”。

---

### 1.2 `score_vendor_ppl.py`：最终回答 Content PPL 难度打分与 Top 50% 选样

- **源文件**：`score_vendor_ppl.py` (L1-L310)
- **关联构建文件**：`build_merged_openai.py` (L24-L170)、`merged_openai.summary.json` (L1-L57)
- **真实打分产出**：`ppl_scientific_correct.jsonl`（`99,631` 行，`18 MB`）与 `vendor_00001_content_ppl.jsonl`（`221,598` 行，`39 MB`）

#### (1) 核心机制

1. **剥离思考并仅打分最终 `assistant.content`（`prepare()` (L113-L155)）**：
   - 将所有历史消息的 `reasoning` / `reasoning_content` 删除（`L132-L135`），用 `enable_thinking=False, add_generation_prompt=True` 渲染 `prefix`（`L139-L141`），拼接 `prefix + target["content"].strip()` 后联合 tokenize，利用 `offset_mapping` 取 `stop > len(prefix)` 的全部 token 位置（避免 prompt/answer 接缝 BPE 合并漂移）。
2. **异步批量零生成打分（`request_logprobs()` (L158-L201)）**：
   - 使用 `Qwen3.8-Flash-Next`（`${LOCAL_VLLM_URL}`，`concurrency=4, batch_size=16`，`prompt_logprobs=0, max_tokens=1, temperature=0`），通过 `VLLM_API_KEY` 环境变量鉴权（代码无硬编码密钥）。
   - 计算 `nll = sum(-logprob_i)` 与 `ppl = exp(nll / answer_tokens)`，写回轻量索引行（`line, uuid, input_end, input_bytes, answer_tokens, nll, ppl`），支持基于文件偏移与 SHA256 header 的断点续跑。
3. **下游选样链路（从 `ppl_scientific_correct.jsonl` 到 `merged_openai.jsonl`）**：
   - 从 `221,598` 条 `vendor.jsonl` 经 5 维质量筛选得到 `99,631` 条 `vendor_scientific_correct.jsonl` → 用 `score_vendor_ppl.py` 算 `Qwen3.8-Flash-Next` 无思考 `content` PPL → 取困难 Top 50% 得到 `top50%_hard_scientific_correct.jsonl`（`4.4 GB`，与 `10 GB` 原文件约 44%–50% 体积）→ 再用单模型答题 + GSB 裁判（`12,415` 条：`good=1,372`, `equally_good=2,659`, `bad=3,522`, `equally_bad=4,862`）+ 强教师答题与 `rec_cot.py` 重建 CoT → 最终由 `build_merged_openai.py` (L115-L217) 产出 `11,910` 条 `merged_openai.jsonl`。

#### (2) 实测样本结构与长度混淆定量证据

- **真实产出样例（前 3 行，`ppl_scientific_correct.jsonl`）**：
```json
{"type": "metadata", "version": 1, "model": "Qwen3.8-Flash-Next", "target": "final_assistant_content_no_thinking", "size": 10697270976}
{"line": 1, "uuid": "bca57285f2374afcafc42f4b6814616a", "input_end": 4950, "input_bytes": 4950, "answer_tokens": 68, "nll": 59.057250, "ppl": 2.383307}
{"line": 2, "uuid": "e5d7d453b1374609958c7f8278c52d51", "input_end": 146074, "input_bytes": 141124, "answer_tokens": 165, "nll": 261.495772, "ppl": 4.878427}
{"line": 3, "uuid": "facf88a09ce84512bdcdc680cd98f247", "input_end": 155341, "input_bytes": 9267, "answer_tokens": 273, "nll": 268.530512, "ppl": 2.674141}
```

- **全量 `99,631` 行分桶实测（验证裸 PPL 选“Top 50% 难题”的严重短答偏置）**：
  - 整体分布：`answer_tokens` P10=`18`、P50=`210`、P90=`634`、Max=`3,317`；`ppl` P10=`1.436`、P50=`2.163`、P90=`4.030`、P95=`6.801`、**P99=`55.13`**、**Max=`4.02×10^7`**。
  - **Spearman 相关系数**：**`Spearman(answer_tokens, ppl) = -0.7071`**！

| `answer_tokens` 长度桶 | 样本数（占比） | 桶内中位 PPL | 落入 Top 50%（`PPL >= 2.163`，`n=49,816`）比例 | 落入 Top 1%（`PPL >= 55.13`，`n=997`）比例 | 占全库 Top 1% 份额（合计 100.00%） |
|---|---:|---:|---:|---:|---:|
| `<= 16 tok`（裸短答/公式） | 9,612 (9.65%) | **6.679** | **92.63%** (`8,904`) | 10.36% (`996`) | **99.90%** (`996/997`) |
| `17–64 tok` | 7,018 (7.04%) | 2.567 | 68.71% (`4,822`) | 0.00% (`0`) | 0.00% (`0/997`) |
| `65–256 tok` | 42,173 (42.33%) | 2.487 | 69.18% (`29,176`) | 0.00% (`1`) | 0.10% (`1/997`) |
| `> 256 tok`（完整推导详答） | 40,828 (40.98%) | **1.652** | **16.93%** (`6,914`) | 0.00% (`0`) | 0.00% (`0/997`) |

*(注：按严格 Top 996 行统计结果一致：`<=16 tok` 占 `995/996 = 99.90%`，`65–256 tok` 占 `1/996 = 0.10%`，两档之和精确为 `100.00%`。)*

> **工程诊断**：在剥离 `<think>` 冷预测短答案时，前几个高熵决策 token 未被后续推导 token 摊薄，导致裸选“Top 50% 高 PPL”实质上保留了 **`92.63%`** 的超短答案、却淘汰了 **`83.07%`** 的长推导详答。若将该方法照搬到 Agent 选样，必须先做长度分桶残差化（如我方 `ppl_anomaly_prescreen.py` (L60-L64) 的二维分层）或使用思考条件化打分。

---

### 1.3 `CCORE-ThreeJS-3D-Scenes-Curated`：纯 CPU CoT 长度、重复度与代码比过滤

- **源文件**：`utils.py` (L1-L46)、`eda.ipynb` (L34-L120)、`export_openai_jsonl.py` (L1-L148)、`threejs_curated-filtered-3356.manifest.json` (L1-L45)
- **精确定义（全部基于 `Qwen3.8-27B` tokenizer）**：
  - `reasoning_length` = `len(encode(reasoning_content))`
  - `code_length` = `len(encode("\n".join(extract_code_blocks(content)) or content))`（无 Markdown 代码块时视整段回复为 HTML 代码）
  - `reasoning_code_ratio` = `reasoning_length / code_length`（衡量过度思考/输出效率比）
  - `code_block_ratio` = `reasoning_code_length / reasoning_length`（衡量 CoT 内代码草稿占比，未用于最终硬过滤）
  - `rep_n`（`n ∈ {4, 8, 16}`）= $1 - \frac{|\text{unique token } n\text{-grams}|}{L - n + 1}$（`utils.py#L8-L17`）
- **生产过滤阈值与淘汰账本（`export_openai_jsonl.py#L16-L22`，`manifest#L5-L31`）**：
  - `3,445` 源样本 → 保留 **`3,356`**（`97.42%`），淘汰 `89` 条（重叠计数）：`reasoning_length <= 30,000`（拦 35）、`reasoning_code_ratio <= 3.0`（拦 41）、`rep_8 <= 0.03`（拦 41）、`rep_4 <= 0.18`（拦 28）。
  - 导出严格遵守平台三字段契约 `{"uuid", "messages", "tools": []}`，校验无嵌套 `<think>` 标签并记录逐条 `messages_sha256` 与 `output_sha256`。
- **对 Agent 轨迹的可迁移性边界**：`rep_4` / `rep_8` 计算极快且能捕获中等长度（`2K–14K` token）的轻度复读循环——这恰好补齐了我方 `v3_reasoning_loop_audit.py` (L43) **仅扫描 `>= 48,000` 字符巨型 CoT** 的盲区；但多轮 Agent 轨迹不能直接套用 `rep_8 <= 0.03`（代码 diff/测试日志复述会导致更高合法 n-gram 重复，需按领域重标定阈值）。

---

### 1.4 `mark_duplicate_tool_calls.py`、`add_extra_tools.py` 与 `add_assistant_loss.py`

1. **`mark_duplicate_tool_calls.py` (L1-L126)**：
   - 仅检查顶层 `len(tools) > 3` 的轨迹（显式避开只有 `bash`/3 工具的 SWE 轨迹）。
   - 按 assistant 轮次追踪每个工具名连续出现次数（`tool` 返回不打断，其他角色或无调用打断）；一旦某工具名连续 `>= 3` 轮出现，将该连续段**全部轮次索引（含第 1、2 轮）**写入顶层 `duplicates` 列表。
   - **对比我方 `mark_duplicate_noop_turns()` (L1397-L1453)**：我方比对严格相同的 `(tool_name, canonical_sorted_args, normalized_output_sha256)` 且仅屏蔽第 `>= 2` 轮（`write_stdin` 轮询放宽至 `>= 3`），零误杀但会漏掉参数微调的死循环（如反复微调失败的 `str_replace_editor` 或 A→B→A→B 振荡）；参考脚本版本仅看工具名，若用于屏蔽会误伤合法连续 `read_file`/`grep`，仅适合作为“工具多样性退化 / 疑似死循环”辅助特征而非直接降权规则。
2. **`add_extra_tools.py` (L1-L165)**：
   - 用固定随机种子按 `uuid` 无放回抽取 `30%` 轨迹，在顶层 `tools` 末尾追加 5 个虚构的外部 SWE 工具定义（`search_issue_history`、`get_ci_run_report`、`lookup_package_advisories`、`compare_release_api_contracts`、`lookup_component_maintainers`，不生成调用或结果），并设 `extra_tools=True`。
   - **本质目的**：负样本工具抗干扰数据增广（训练模型在存在多个无关工具 schema 时拒绝幻觉调用），属于**训练期数据增广**而非质量筛选指标（注意：与我方红线“不为轨迹中实际调用的未声明工具编造 schema”并不冲突，但入库前需剥离顶层 `extra_tools` 字段以符合 `["uuid", "messages", "tools"]` 契约）。
3. **`add_assistant_loss.py` (L1-L127)**（顺带核查）：
   - 实现与我方早期同源的 4 档规则：`Action_Error -> 0.0`、`Execution_Failure -> 0.75`、报错后首条全成功工具轮 `-> 2.0`、其余 `-> 1.0`。与我方 v3 `v3_stage3_weight_and_flags.py` (L9-L245) 相比，**缺少**：(1) 原生 `step_loss_mask == 0` 单向继承保护；(2) `2.0` 恢复轮的“实质修改 vs 被动只读 `cat/ls/grep`”过滤（我方仅对实质修复/编辑/编译/重测给 `2.0`）；(3) 协议错误与超长退化循环 `0.0` 屏蔽；(4) 行为风险轮降顶 `1.0`。

---

## 第二部分：我方现有 9-Corpus 交付包与清洗资产全貌审计

### 2.1 当前 9-Corpus Unified-64K 交付包（v2 Clean & Route-A v2.1 拆分）

- **资产路径**：`README.md` (L1-L49)、`ledger.json` (L1-L547)、`recommended_mix_recipes.json` (L1-L89)、`group_split_receipt.json` (L1-L295)。
- **精确体量账本**：
  - **v2 Clean 全集**：`9` 个分片，**`50,214` 唯一源轨迹** → **`78,383` 个 64K 窗口段**（`59,719.37` 有效 `1/sqrt(n)` 段；另留存 `2,970` 条 128K 储备源），exact Qwen3.8 总序列 token **`3,486,085,434`（`3.486B`）**（均值 `44,475`，P50 `47,965`，P90 `64,864`，Max `65,280`），去重唯一监督 token **`1,083,671,023`（`1.084B`）**（Nex-N3 占 `56.55%`，8 个新扩增语料占 `43.45%`）。
  - **Route-A v2.1 防泄漏 Group-Disjoint 拆分**（剔除 3 条 Repo-Synthesis (Shard-05) `AF_UNIX oracle.sock` 共 20 段）：
    - **Train 集**：**`49,572` 源 / `77,288` 段**，唯一监督 token **`1,067,397,318`（`1.067B`）**，预估总序列 token **`~3.437B`**；
    - **Val 集**：`639` 源 / `1,075` 段，唯一监督 token `15,803,895`，`source_uuid / prompt_group_hash / uuid` 全部 **0 重叠**。
  - **4 档 `loss_scale` 分布（v2 全集）**：`0.0` 占 `821,041` 轮（`441.6M` tok，含切分历史与错误屏蔽）、`0.75` 占 `98,595` 轮（`54.0M` tok）、`1.0` 占 `1,676,423` 轮（`996.3M` tok）、`2.0` 占 `55,517` 轮（`33.4M` tok）。

- **各分片实测结构异质性（来自 `verifiers.jsonl` 全扫 + 20 行/分片 CoT 抽样）**：

| 分片 ID | 领域 | Train 源 / 段 | 全量段均 Token | 0 报错段占比 | 含 `2.0` 恢复段占比 | 抽样 CoT 轮占比 (`rc_turn%`) | 抽样 CoT 字符占比 (`rc_char%`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `01_nex_n3_v3_64k_decontam` | term+swe+repo | 18,300 / 37,613 | 50,015 | 5.4% | 41.5% | 95.3% | **55.1%** |
| `02_swe_at_scale_v3_64k` | swe | 2,354 / 2,392 | 24,600 | 5.6% | 69.1% | 95.7% | 44.1% |
| `03_nemotron_swe_v3_5_v3_64k` | swe | 4,911 / 7,440 | 50,287 | 22.5% | 34.0% | 98.7% | 50.5% |
| `04_terminal_multi_cfg_v3_64k` | terminal | 841 / 843 | 11,671 | 88.2% | 3.5% | 83.9% | 38.0% |
| `05_repo_synthesis_v3_64k` | repo | 818 / 4,059 | 60,007 | 0.0% | 49.3% | 88.5% | **80.7%** |
| `06_terminal_reflex_v3_64k` | terminal | 8,813 / 8,821 | 20,271 | **95.3%** | **0.1%** | **100.0%** | **86.7%** |
| `07_mixed_agent_clean_v3_64k` | term+swe+repo | 1,201 / 2,522 | 53,305 | 4.8% | 52.0% | 94.7% | **85.1%** |
| `08_open_swe_multi` | swe | 7,918 / 8,753 | 37,856 | 6.4% | 55.1% | 79.2% | **59.9%** |
| `09_swe_review_curated` | swe | 4,416 / 4,845 | 46,581 | 13.1% | 35.3% | 78.1% | **75.2%** |

> **关键现状诊断**：
> 1. **当前 9-Corpus 处于“卫生/协议/去污/事务结构全部 PASS，但轨迹价值排序与语义筛选近乎空白”的状态**——`ledger.json`（`L17-L29`）诚实标记所有 `78,383` 行的 `answer_pass / observation_verified / reasoning_verified / shortcut_reviewed / sft_eligible` 均为 `"UNKNOWN"`，`recommended_mix_recipes.json` 仅能给出全量 `1.0x` 自然混合或 `1/sqrt(n_parts)` 曝光平衡，无法在 `49.5K -> 10K/20K` 减量提质时区分高价值轨迹与平庸/冗余/错解轨迹。
> 2. **不同分片的结构差异极大**：如 `06_terminal_reflex_curated`（`8,813` 源、`95.3%` 零报错、`86.7%` 字符在 CoT 中）与 `05_repo_synthesis`（`818` 源但拆出 `4,059` 段、均值 `60K` tok、`0%` 零报错）完全不在同一分布尺度上——任何全局裸 NLL 或裸长度阈值都会把某一两个分片整体错杀或垄断！**所有基础指标选样必须按 `shard_id × domain × length_bucket` 分层标准化（z-score / 分位数）**。

### 2.2 我方现有可复用工具盘点（`posttrain-closed-loop` & `agent_trace_refinery_v3`）

经浅层列举与源码审计，我方已有 **两套互补的现成代码库**，无需从零造轮子：

1. **`posttrain-closed-loop` (L34-L50)（`${WORKSPACE}/skills/posttrain-closed-loop/scripts/` 下 8 个纯标准库/低依赖生产脚本）**：
   - `ppl_anomaly_prescreen.py` (L1-L1050)：**现成零生成 PPL 预筛与二维分桶工具**！相比 参考脚本的 `score_vendor_ppl.py`，已升级支持 `--include-thinking`（在 `<think>` 条件化下打分最终答案）、`--score-span full_assistant`、严格 `uuid` 关联、以及 `(turn_type ∈ {tool_call, assistant_text}) × (short_<=16 / medium_17_256 / long_>256)` 六宫格分层排雷。**局限**：目前仅打分**最后 1 条 assistant 消息**（单轮设计），尚无 参考脚本 `calc_step_mean_nll.py` 的全轨迹单次 Prefill 步级/区域级拆分能力。
   - `partition_and_d2_curate.py` (L1-L800)：**现成零依赖 D² 多样性核心集采样器 + 能力带路由器**！支持 `blake2b` 哈希词+双词 TF-IDF（或外接密集 `"embedding"` 向量）+ 分层 Hamilton 配额 k-means++ D² 采样 + Total Variation 分布漂移审计（`TV < 0.043`）+ SHA256 回放锁死。**局限**：当前向量仅编码**首条 user prompt**（`extract_prompt_text()` (L79-L100)），尚未纳入轨迹动作/工具序列/编程语言/报错模式签名。
   - 其余现成脚本：`decontaminate_v2.py`（矩阵/import 豁免去污）、`typed_verifier.py`、`universal_taxonomy_mapper.py`（3 轴能力坐标）、`scaffold_hygiene_and_stop_dpo.py`（4 层文本卫生与过程门控 Stop-DPO）、`swift_prep_and_audit.py`、`render_widescreen_report.py`。
2. **`agent_trace_refinery_v3` (L1-L163)（配套 `agent-trace-pragmatic-refinery` (L1-L79)）**：
   - `stage0_external_corpus_profiler.py` & `stage0_*adapters*.py`（schema 归一化与 4 套件去污）
   - `v3_p0_rules_and_annotate.py`（4 条永久安全红线、14 测试框架管道 `exit_code=0` 覆写、未声明工具 `0.0` 屏蔽、`duplicate_noop` 严格去重、行为风险入队）
   - `run_stage2_full_qwennext.py`（3×8×H100 节点 `Qwen3.8-Flash-Next` `$0` 异步工作窃取框架，已在 137,280 候选上实测 `48.38 verdicts/s`、总耗时 `47.3 min`）
   - `v3_reasoning_loop_audit.py`（`>=48K` 字符零误杀 CoT 退化循环检测，含 zlib 压缩率、120/80 字符滑窗重复、尾部 40% 振荡检测）
   - `v3_stage3_weight_and_flags.py`、`v3_stage4_unified_64k_splitter.py`（原子 `tool_call_id` 切分 + `dep_safe_folding`）、`v3_stage5_verify_and_package.py`（3-Gate + Swift 补丁验活）。

---

## 第三部分：三方能力差距分析（我方已有 vs 参考脚本 独有 vs 双方共同缺失）

### 3.1 端到端指标与工程能力全景对比矩阵

| 维度 / 信号 | 我方当前 9-Corpus Agent SFT | 参考管线本地脚本 | 双方共同缺失（2026 选样关键缺口） |
|---|---|---|---|
| **安全/去污/协议/事务完整性** | **已全量完备**：4 红线、全量去密、4 套件 0 重叠、原子 64K 切分、`dep_safe_folding`、3-Gate + Swift 补丁 | 仅做基本 schema/UUID 校验、无统一去污和 64K 事务切分 | 需补跑 Stage-2B LLM 行为作弊上下文终审（当前 deferred to v3.1） |
| **轮次报错与 4 档 `loss_scale`** | **已全量完备**：14 框架测试覆写 + `$0` QwenNext 4 分类裁判 + 实质恢复过滤 `0.0/0.75/1.0/2.0` + 保留原生 `step_loss_mask=0` | `add_assistant_loss.py` 有简版 4 档，缺实质恢复过滤与原生零掩码单向保护 | 缺少**轨迹级无进展浪费比**（wasted-turn ratio：未推进状态的空转步占比） |
| **长度/轮数/并行度/语言元特征** | **已全量完备**：`verifiers.jsonl` 已记录 `exact_qwen38_tokens`、`unique_supervised_tokens`、`error_rate`、`n_parts`、`parallel_txs`、`programming_language`、`prompt_group_hash` | `trajectory-char-token-stats.json` 基础统计 | 未计算 **CoT/Action 长度比**（Agent 版 `reasoning_code_ratio`）与单步信息密度 |
| **多轮单次 Prefill 步级 & 区域级 NLL** | **缺失**（`ppl_anomaly_prescreen.py` 仅支持单轮末句） | **已建成**：`calc_step_mean_nll.py`（Jinja AST 无重叠划分 5 区域 + 10 维步统计 + 12 维轨迹统计） | 1. **未包含 `reasoning_content` 区域 NLL**（参考脚本 强制清空）；<br>2. **未剔除 `loss_scale=0.0` 轮次**做轨迹聚合；<br>3. **未对 `num_steps`/token 长度做残差化去混淆**（实测 `Spearman=-0.455`） |
| **目标学生模型难度/学习增益评估** | **Agent 缺失**（仅在单轮 STEM `partition_and_d2_curate.py` 有 Pass@k ZPD） | `score_vendor_ppl.py` 用单模型裸 PPL 取 Top 50%（存在 `-0.707` 短答严重偏置） | **核心缺失**：**Base/Student vs Strong/Reference 超额损失（Excess Loss / RHO-Loss）与条件化 IFD**——单纯高 NLL 无法区分“真正难且有教学价值”与“错解/脏格式/不可学噪声” |
| **Token 级熵与决策不确定性（Entropy / Margin）** | **缺失** | **缺失**（仅取真实 token 1 个 `logprob`，丢弃分布形状） | **核心缺失**：Token 香农熵 $H(t)$、高熵分叉点占比（Forking-Token Ratio）、Top-1 概率间隔（区分“模型自信地错（高 NLL 低熵=强纠错信号）”与“纯随机噪声（高 NLL 高熵）”） |
| **思考-动作信息增益（CoT Faithfulness / $\Delta_{\text{think}}$）** | **缺失** | **缺失**（两脚本均剥离思考） | **核心缺失**：$\Delta_{\text{think}} = \text{NLL}(\text{action}\mid\text{hist}, \varnothing) - \text{NLL}(\text{action}\mid\text{hist}, \text{think})$，直接量化 CoT 是否真正降低了动作决策惊异度，捕获“胡言乱语/无效水字数/不忠实思考” |
| **CoT 文本重复与轻度循环检测** | **仅覆盖巨型 CoT**：`v3_reasoning_loop_audit.py` 仅检 `>=48K` 字符（~14K+ tok） | `utils.py` / `eda.ipynb` 计算全长度 `rep_4 / rep_8 / rep_16` + `reasoning_code_ratio` | 需将轻量 token `rep_4 / rep_8` 与单步 `reasoning / action` 比值补齐到 `2K–14K` token 区间（且按分片/领域标定阈值防误杀） |
| **重复/振荡工具调用循环检测** | 仅有严格同参同输出 `duplicate_noop`（零误杀但漏微调死循环） | `mark_duplicate_tool_calls.py` 仅看同工具名 3 连（易误杀合法探索） | 缺失**语义近似重复与周期振荡检测**（如编辑失败 3 连、`A→B→A→B` 循环、编辑-回退无效震荡、只读不改空转尾） |
| **轨迹级多样性核心集（Coreset）与去重** | `partition_and_d2_curate.py` 已有现成 D² + TV 审计，但仅编码首条 `user prompt` | **缺失**（无语义聚类/多样性采样） | 缺失**多视图轨迹表示的 D² / Facility-Location 核心集**：联合编码 `user_prompt` + `repo/lang` + `tool_call_ngram_signature` + `error/recovery_pattern` + 质量得分加权（Quality-Weighted Diversity） |
| **静态存量轨迹的 ZPD / 能力带标定** | 仅在可执行/可判题单轮任务有 `Pass@k` ZPD；静态 Agent 轨迹无在线沙盒重放 | 仅在科学问答用单模型重跑 + GSB 裁判（不适用于无环境 Agent 轨迹） | 缺失**无沙盒代理 ZPD 标定**：用“学生模型关键步条件困惑度 + 强参考模型超额损失 + 抽样真实 benchmark / 小规模前沿 Judge 校准”构建可验证的难易度-可学性二维平面 |

### 3.2 为什么必须先补齐“基础内生指标漏斗”，再定向调用前沿 LLM Judge？

直接对 `49,572` 源轨迹（`77,288` 段，`3.44B` tokens）全量跑前沿 LLM Judge 不仅 API 费用高昂，且长轨迹上下文易触发位置注意力衰减。结合本次实测，推荐构建 **3 层确定性 + 零外网费用 GPU 基础指标漏斗**，先将 `49.5K -> 10K/20K` 候选压缩并分层后，仅对边界不确定/高风险高分桶抽调前沿 Judge：

1. **Layer 0（纯 CPU，分钟级，`$0`）——补齐 参考脚本 轻量统计 + 轨迹行为效率指标**：
   - 为每条 `source_uuid` / segment 计算并写入侧表：单步与全轨 `rep_4 / rep_8`（覆盖 `<48K` 字符 CoT）、`cot_to_action_ratio`（Agent 版 `reasoning_code_ratio`）、近重复工具振荡率（`A→B→A→B` 及失败编辑连击）、无进展尾步占比、`loss_scale=0.0/0.75/1.0/2.0` 有效步结构、工具调用熵（Tool Diversity Entropy）。
2. **Layer 1（集群 `$0` 单次 Prefill，小时级）——升级版 `calc_step_mean_nll_v2`（融合 参考脚本 AST 划分 + 我方 Think/Loss-Mask 意识）**：
   - **保留 `reasoning_content`** 在一次 Prefill 中同时输出 6 区域统计：**`reasoning`** + `content` + `tool_name` + `tool_args` + `tool_format` + `tool_call`；
   - 聚合轨迹指标时**显式过滤 `loss_scale == 0.0`（历史段、Action_Error、协议错、循环屏蔽）**，仅在有效监督步上统计 `sup_tool_args_nll`、`sup_reasoning_nll`、`sup_step_top10pct_nll`；
   - **同时在 GPU/服务端顺带计算精确 Token 香农熵 $H(t)$ 与高置信纠错率（高 NLL 且低熵的 token 占比）**，避免 HTTP JSON 传 `top_logprobs` 爆带宽；
   - 对 `NLL` 按 `shard_id × domain × log(num_steps)` 做分桶残差化，彻底消除 `Spearman = -0.455` 的长度偏置。
3. **Layer 2（可选双前向，集群 `$0`）——防垃圾选样与 CoT 忠实度双保险**：
   - **Excess Loss（RHO-Loss / 强弱对照）**：在目标学生 `Qwen3.8-Flash-Next` 与更强参考模型（如 `Qwen3.8-27B` 或更强开源模型）间计算 $\Delta_{\text{excess}} = \text{NLL}_{\text{student}} - \text{NLL}_{\text{ref}}$（特别是 `tool_args` 与 `reasoning` 区）——**剔除两模型都高 NLL 的噪声/错解/坏格式轨迹，精准锁定“学生不会但强模型确信”的高可学 ZPD 轨迹**；
   - **Thought-to-Action Gain（$\Delta_{\text{think}}$）**：对初筛通过的 `~20K–30K` 候选补跑 1 次清空思考 Prefill，计算 $\Delta_{\text{think}} = \text{NLL}_{\text{no-think}}(\text{tool\_args}) - \text{NLL}_{\text{with-think}}(\text{tool\_args})$，淘汰“长篇 CoT 但对动作零增益”的水字数轨迹；
   - **质量加权分层 D² 核心集**：复用我方 `partition_and_d2_curate.py` (L430-L643)，扩展为“Prompt + 工具签名 + 报错模式 + 编程语言”多视图向量，按 `shard × domain` 分层保真（`TV < 0.043`）抽样 `10K / 20K` 核心集。

---

## 第四部分：集群 H800 / H100 单次 Prefill 打分吞吐与成本测算

### 4.1 目标数据量与模型计算画像（全部精确到实测参数）

| 项目 | 精确数值 | 来源证据 |
|---|---|---|
| 待打分目标规模（Route-A v2.1 Train） | **`49,572` 源 / `77,288` 个 64K 窗口段** | `group_split_receipt.json#L12-L23` |
| 全量 9-Corpus 规模（含 Val） | `50,214` 源 / `78,383` 段，总序列 **`3,486,085,434`** tok | `ledger.json#L34-L42` |
| Train 总序列 Token（保留全部 CoT） | **`~3.437B` tokens**（均长 `44,475`，Max `65,280`，**0 滑窗**） | `verifiers.jsonl` 全量扫描 + `group_split_receipt.json` |
| Train 总序列 Token（清空 CoT，参考脚本 模式） | **`~2.45B–2.60B` tokens**（约省 `24%–29%`） | 50 行实测 `clear/full = 0.757` + 9 分片 `rc_char%` |
| 目标模型 **`Qwen3.8-Flash-Next`** | `Qwen4ExpForConditionalGeneration`：**`180.000B` 总参 / `335.28 GiB` BF16**（131 分片：`routed_experts 120.80B` / 含 MTP 专家共 `229.69 GiB` + `ngram_ple 51.23B / 95.43 GiB` + `mtp 2.61B` + `linear_attn 2.09B` + `full_attn 0.62B` + `shared_expert 0.24B` + `other_text 0.70B` + `embed+lm_head 1.27B` + `vision 0.45B`；**即便不含 `ngram_ple` 仍有 `239.85 GiB`**，远超 `TP=2` 160 GiB 上限，必须 **`TP=8`**）。48 层（36 线性 + 12 QSA 全注意力 `indexer_budget=2048`），`hidden=2560`，512 专家激活 10 + 1 共享，`vocab=248,320` → **主干激活参数 `6.00B`（含 `lm_head` 为 `6.64B`，约 `12–13 GFLOPs/tok`）** | `Qwen3.8-Flash-Next/config.json` (L1-L132) & `model.safetensors.index.json` |
| 参照模型 **`Qwen3.8-27B`**（参考脚本 实跑） | `Qwen3_5ForConditionalGeneration`：64 层稠密（48 线性 + 16 全注意力），`hidden=5120`，`inter=17408`，`num_kv_heads=4` → **~27B 激活参数/token**（约 54 GFLOPs/tok，计算量为 Flash-Next 的 **~4.2×**） | `Qwen3.8-27B/config.json` (L1-L120) |

> **关键硬件区分警示**：切勿将 **`Qwen3.8-Flash-Next`（`335.28 GiB`, `180B` 总参, `~6.0B–6.6B` 激活, 集群部署 `TP=8` on `vllm-0.32.0-tp8`）** 与我方另一部署文档 `qwen4-sglang-deploy/SKILL.md` (L19-L26) 中的 **`Qwen4-35B-A3B`（`105.87 GiB`, ~3B 激活, SGLang `DP=4×TP=2`）** 混淆。两者虽共享 `Qwen4` 混合线性+QSA 家族命名，但体量差 **3.17×**，部署引擎与并行拓扑完全不同。

### 4.2 实测吞吐锚点与集群耗时估算（基于真实 `TP=8` `vllm-0.32.0-tp8` 拓扑）

- **实测锚点 1（我方 Stage-2 `Qwen3.8-Flash-Next` 真实 `TP=8` 集群运行回执）**：
  - 证据文件：`active_stage2_job_ids.json` 与 `stage2_qwennext_summary.json`。
  - 真实拓扑：3 台 `8×H100 80GB HBM3` 节点（`nodes 54, 57, 59`），`--profile flash-next-256k`（`flash-next-256k+mtp1`），引擎 **`vllm-0.32.0-tp8`**，**每台 8×H100 节点 1 个 `TP=8` 副本（3 节点 = 3 副本）**，单节点 64 并发（总并发 192）。
  - 实测吞吐：`2,837.44s` 内完成 `137,280` 条裁判请求，累计处理 **`262,423,667` prompt tokens** + **`5,317,417` completion tokens**（平均每条解码 ~39 tokens）。即便在存在 5.32M 自回归解码抢占显存带宽且平均 prompt 仅 `1.9K` 的混合负载下，3 节点仍持续跑出 **`92,486` prompt tok/s**（**单台 `8×H100 TP=8` 约 `30.8K` prompt tok/s**）。
- **实测锚点 2（参考脚本 `calc_step_mean_nll.py` 单并发保守下界）**：
  - `7,728` 条 SWE 轨迹（50 行外推约 **`595.8M`** 清空思考 Prefill tokens）在 `Qwen3.8-27B` 单端点（默认 `--workers 1` + 逐行 `os.fsync`）上墙钟耗时 `22,701s`（`6.31h`）→ **有效吞吐 `~26.2K` tok/s**。
- **实测锚点 3（参考脚本 `score_vendor_ppl.py` `Qwen3.8-Flash-Next` 短序列并发）**：
  - `99,631` 行科学题（`28.2M` answer tokens，估总 Prefill `~70M–100M` tokens）在 `concurrency=4, batch_size=16` 下约 **`33 min`（`~50 rows/s`）** 完成；`221,598` 行约 **`67 min`（`~55 rows/s`）** 完成。
- **64K 零生成 Prefill + `prompt_logprobs=0` 持续吞吐推算（`TP=8` 节点基准）**：
  - 相比 Stage-2A 混合解码（实测 `~30.8K` prompt tok/s/节点），零生成打分（`max_tokens=1`）完全消除了自回归 decode 带宽争抢，且 `44.5K` 均长序列能更充分打满 H100 TensorCore；但同时新增全序列 `vocab=248,320` LM-Head 投影（`1.27 GFLOPs/tok`）与 `TP=8` 词表并行 `log_softmax` 通信，以及 45K–64K 长上下文 Chunked Prefill 调度开销。
  - 综合折中估算：**单台 `8×H100`（`1 × TP=8` 副本）** 持续吞吐为 **`40K – 80K` prefill tok/s**（下限 `40K` 仅取 Stage-2A 实测混合解码速率的 `1.3×`，上限 `80K` 为 Chunked Prefill 调优后水平）；**3 台 `8×H100`（`3 × TP=8` 副本）** 合计 **`120K – 240K` prefill tok/s**。*(正式放量前必须先用 `N=50` 条真实 64K 轨迹实测单节点 tok/s 标定区间！)*

| 打分方案（目标：`77,288` Train 64K 窗口） | Prefill 总 Token | 模型与真实集群拓扑 | 预估持续吞吐 | 预估墙钟时间 | 外部 API 费用 |
|---|---:|---|---|---:|---:|
| **基准复刻**：参考原脚本（`workers=1`、`Qwen3.8-27B`） | `~2.55B`（清 CoT） | 单端点 Dense 27B | `~26K` tok/s（实测） | ~`27.2 h`（过慢，不建议） | `$0` |
| **方案 1（单节点基线）**：单次保留思考 Prefill（步级+6 区域 NLL） | **`3.437B`** | **1 台 8×H100** (`Qwen3.8-Flash-Next`, **`TP=8`**, `vllm-0.32.0-tp8`) | `40K–80K` tok/s | **`11.9 – 23.9 h`** | **`$0`** |
| **方案 1（推荐 3 节点）**：同上 | **`3.437B`** | **3 台 8×H100** (`3 × TP=8` 副本，同 Stage-2 规模) | `120K–240K` tok/s | **`4.0 – 8.0 h`** | **`$0`** |
| **方案 2A（分层双 Pass 算 $\Delta_{\text{think}}$，推荐）**：全量 77K 保留思考 + 初筛 ~30K 候选清空思考 | `3.437B + ~1.00B = 4.44B` | **3 台 8×H100** (`3 × TP=8`, `Qwen3.8-Flash-Next`) | `120K–240K` tok/s | **`5.1 – 10.3 h`** | **`$0`** |
| **方案 2B（全量双 Pass 算 $\Delta_{\text{think}}$）**：77K 保留思考 + 77K 清空思考 | `3.437B + 2.55B = 5.99B` | **3 台 8×H100** (`3 × TP=8`, `Qwen3.8-Flash-Next`) | `120K–240K` tok/s | **`6.9 – 13.9 h`** | **`$0`** |
| **方案 3（强弱对照 RHO-Loss / Excess Loss）**：在方案 1 基础上加跑 1 遍 `Qwen3.8-27B`（Dense ~54 GiB，可配 `DP=2×TP=4` 或 `DP=4×TP=2`） | 全量 `+3.437B`（或初筛 25K 子集 `+1.1B`） | **3 台 8×H100** (`Qwen3.8-27B`, 3 节点多副本) | `120K–200K` tok/s | 全量 `+4.8 – 8.0 h`；**初筛 25K 仅 `+1.5 – 2.5 h`** | **`$0`** |

### 4.3 落地实施前必须规避的 5 个工程坑

1. **超大词表（`vocab_size = 248,320`）LM-Head 与 335 GiB 权重叠加显存管理**：`Qwen3.8-Flash-Next` 在 `TP=8` 下权重分摊后约 `~42 GiB/卡`（含 `ngram_ple`，约 `~30 GiB/卡` 不含 `ngram_ple`），80GB H100 剩余约 `~35–40 GiB/卡` 用于 KV/SSM 状态与激活。尽管 `TP=8` 将 `65,280 × 248,320 × 2B ≈ 32.4 GB` 全词表 logits 分片到每卡 `~4 GB`，但在多请求并发时仍极易触发 OOM（这也是 参考脚本 在 `calc_step_mean_nll.py#L34-L36` 特别做 CUDA OOM 全局熔断的原因）。**必须**确认 `vllm-0.32.0-tp8` 启用 Chunked Prefill 并合理设置 `max_num_batched_tokens = 8192`（或 `16384`），正式全量前先跑 **`N=50` 条 `64K` 极端长样本压测**实测显存峰值与真实 tok/s。
2. **协议兼容性利好与核验边界（`vllm-0.32.0-tp8` 原生支持 vs SGLang 差异）**：`Qwen3.8-Flash-Next` 集群标准引擎 **`vllm-0.32.0-tp8`（`--profile flash-next-256k`）原生支持 参考脚本 两份脚本使用的 vLLM `/v1/completions` 接口（`prompt: list[int]`, `prompt_logprobs: 0`, `add_special_tokens: False`），无需迁移至 SGLang 即可直接复用！**仅需在启动前跑 `N=5` 条样本核验 `flash-next-256k` 在启用 Chunked Prefill 时 `prompt_logprobs` 长度与 token 对齐是否零漂移（另：若后续需在 `Qwen4-35B-A3B` 的 SGLang 镜像上打分，才需适配 SGLang `/generate` `return_logprob=True`）。
3. **Token 香农熵切忌走 HTTP JSON 传 `top_logprobs=20`**：`3.44B` tokens × 20 候选的 JSON 序列化体积将超过数百 GB，完全堵死 HTTP 与 Python JSON 解析器。正确做法：(a) **仅对监督区（assistant spans）**在 vLLM 服务端插件/离线批处理前向中直接用 `-(p * log_p).sum(-1)` 原地计算精确标量熵；或 (b) 退而求其次只对高价值筛选子集在本地服务端代理层聚合并仅回传每步标量统计，绝不跨网络落盘逐 token 分布。
4. **解除 参考脚本的逐行 `os.fsync` 与 `workers=1` 吞吐瓶颈**：`calc_step_mean_nll.py#L784-L786` 每写 1 条轨迹就对 JuiceFS 调一次 `os.fsync`，且默认 `workers=1`。面向 `77K` 段应采用**轻量 sidecar 索引输出**（不重复拷贝 13 GB 原始 `messages` 正文，只按 `uuid` 写出各步/各区域指标 JSONL，体积仅 ~`300–500 MB`）、本地盘缓存每 `32–64` 条批量 `fsync`、配合多节点动态工作窃取队列（复用 `run_stage2_full_qwennext.py` (L1-L15) 架构，每台 **`TP=8` 节点（单副本）保持 `4–8` 并发长序列流水线**以打满 Chunked Prefill 而不触发 KV 抢占）。
5. **物理节点安全、契约隔离与清卡红线**：集群独占节点须严格避开同事占卡节点（如 Stage-2 回执中的 在用独占节点白名单避让）及物理 A100 SM80（`Qwen4` 家族仅在物理 **SM90 H800/H100** 运行）；所有新算出的 NLL/熵/重复率/多样性分数只写独立 sidecar（严格按 `uuid` 与 `source_uuid` 对齐），**绝不污染主训练库 `["uuid", "messages", "tools"]` 顶层三字段契约**，且跑完 `--phase gpu` 后立即清卡并程序化核验 `0 MiB | FREE`。
