# CoT Length Calibration & Dual-Freeze Cross-Paradigm SFT Audit on 27B Hybrid-GDN Vision-Language Agents

- **Snapshot Date**: `2026-12-25`
- **Track**: [Track 01 · Multi-Turn Agent Trajectory Refinery & NLL Selection](../README.md)
- **Target Architecture**: `Qwen3.8-27B` (`Qwen3_5ForConditionalGeneration`: `48` `GatedDeltaNet` [GDN] linear-recurrence layers + `16` `Full-Attention` layers + `64` MLP layers + `27`-layer ViT + `44.84M` Visual Aligner/Merger = `333` `model.visual.*` tensors)

> **Scope & Desensitization Boundary / 范围与脱敏证据边界**：本报告整合两项针对 `Qwen3.8-27B` 混合线性注意力多模态 Agent 的配对实证与跨范式红队审计，涵盖多轨视觉代码与通用 Agent 评测套件（`3D/HTML/CAD/Video + VL + General + Tools`）上的正负对照结果。为保持公开技术笔记的中立性，文中统一以三种工程范式代称区分优化路径，不包含任何内部人员、机器或平台提交标识；未公开的原始训练快照与评测回执标注为 `*(raw run artifact retained locally)*`。

---

## 0. Three Post-Training Paradigms Compared / 三种对比训练范式定义

| Engineering Designation / 工程范式代称 | Parameter & Context Regime / 可训练参数与上下文 | Primary Optimization Target / 核心优化目标 |
|---|---|---|
| **`Paradigm-LoRA-Safe10`**<br>*(LLM-Only Safe-10 LoRA + Frozen Visual Stack)* | Freeze **all `333` `model.visual.*` tensors** (ViT + Aligner SHA-256 bit-locked) & freeze GDN recurrence gates (`in_proj_a/b`, `conv1d`, `norm`, `lm_head`, `mtp`); train `400` LLM linear modules (`r=64, α=128`, `435M` LoRA params, `≤12,288` seq len, `33` steps DDP + WiSE-FT $\gamma=0.5$) | Tiered `reasoning_effort` CoT length calibration (`xhigh → medium` template + `low/medium` on-policy SFT + `40%` supervised-token replay) across visual-code (`HTML/STL/MP4`) and General QA |
| **`Paradigm-MM`**<br>*(Multimodal `≤32K` FSDP2 LoRA + Unfrozen Aligner)* | Freeze ViT, 64 MLPs, lower-32/52 GDN & all `in_proj_qkv`; train `64` Full-Attn LoRA (`r=32`) + `12–24` Upper-GDN `out_proj` LoRA (`r=16`) + **full-parameter `44.84M` Visual Merger/Aligner** (`≤32,768` un-packed FSDP2, `18,683` unique rows / `27,360` exposures) | 10-dimension natural/synthetic image perception (`PerceptionBench-3000`) + 6-domain text retention (`reasoning/coding/html/pressure/tools`) |
| **`Paradigm-Agent`**<br>*(Long-Horizon `128K` Megatron-Core Full-SFT)* | **Full-parameter LLM SFT** (`freeze_llm=False`) with **dual visual freeze (`freeze_vit=True, freeze_aligner=True`)**, `128K` (`131,072`) binpack, `TP=4, PP=2, CP=2`, low LR (`6e-7` to `2e-6`), per-token uniform CE + `ignore_empty_think` | Multi-turn 20-tool sandbox visual-code engineering (`HTML / CadQuery STL / MP4` render-inspect-repair loops, up to `124K` tokens) + General & multi-turn tool retention |

---

## Part A · CoT Length Calibration: Positive Levers, Falsified Compression Routes & the Uniform-CE `</think>` Trap

### A.1 Positive Lever 1 (Zero Retraining): Chat-Template Default Effort Calibration (`xhigh → medium`)

In the stock `Qwen3.8-27B` Jinja chat template, omitting `reasoning_effort` (or passing `None`, `""`, or even `'none'/'off'`) silently defaulted to **`xhigh`**, injecting a 38-token deep-deliberation system instruction (*"Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives..."*). Under tight output budgets (`max_tokens ∈ {4500, 5000, 8192}`) or multi-step code generation, this caused severe overthinking, `finish_reason="length"` truncation, and zero-body (`txt=0`) failures.

`chat_template_v2.jinja` recalibrates effort routing **without modifying a single model weight**:
- **Unset / `None` / `""` / `'medium'` → Native unprompted `medium`** (injects zero extra system prompt);
- **Explicit `'xhigh'` / `'high'` / `'max'` → Preserves `xhigh` deep-thinking prompt** (on-demand deep reasoning remains intact);
- **Explicit `'low'` / `'minimal'` → Injects concise-thinking prompt** (*"Keep your thinking brief and focused..."*);
- **`'none'` / `'disabled'` / `'off'` / `'false'` / `'0'` → Sets `enable_thinking=False`** (emits `<think>\n\n</think>\n\n` in prefix, preventing accidental `xhigh` fallback);
- **Input hardening**: Strips historical `(no content)` tool-turn placeholders, normalizes OpenAI JSON-string `arguments` before XML rendering (preventing malformed `<parameter=arguments>`), updates both `chat_template.jinja` and `tokenizer_config.json["chat_template"]`, and passes a 20-case `ImmutableSandboxedEnvironment` fuzz suite plus 40+ real traffic replays with `0` crashes.
- *(Optional dynamic variant `chat_template_v2_toollow.jinja`)*: On deep tool turns (`messages >= 12`, `messages[-1].role == "tool"`) containing **no images/videos** and **no error keywords** (`Traceback`, `Error:`, `Exception`, `FAILED`, `exit code`), automatically routes that step to `low` effort while keeping error/visual diagnostic turns at `medium` (candidate A/B variant).

**Controlled Same-Weight, Same-Suite Causal A/B (`Config-v1 [xhigh default]` → `Config-v2 [medium default]` on identical `Paradigm-LoRA-Safe10` weights)**:
- **General 300-item suite**: Mean output tokens dropped **`1,500.40 → 1,112.84` (`-25.83%`, saving `116,269` generated tokens)**; mean latency dropped **`23.81s → 19.28s` (`-19.03%`)**; `fail_case` stayed `0`; blind pairwise GSB net win rate improved from `+1.7%` to **`+6.0%`** (`85:148:67` direct win over `Config-v1`).
- **Visual-code execution**: Interactive HTML blind human/expert pairwise evaluation beat `Config-v1` **`12:9:0` (`12` wins, `9` ties, `0` losses; `+57.1%` net win rate)**, and 3D STL CAD blind evaluation won **`7:15:3` (`+16.0%` net)** — confirming that curbing redundant pre-code rumination leaves more budget and focus for complete code delivery.

### A.2 Positive Lever 2: Tiered On-Policy Effort Sampling + `40%` Supervised-Token Deep-Thinking Replay

To internalize concise default reasoning into weights without erasing deep reasoning capability, `Paradigm-LoRA-Safe10` (`Stage A`, `1,941` packed rows, `33` steps in `16.5` min on `6×80GB` GPUs, exported via WiSE-FT $\gamma=0.5$) aligns generation effort, sandbox verification, and replay accounting:

1. **Domain-Tiered Native Student Sampling (Zero External Teacher CoT Splicing)**:
   - **Visual-Code (`HTML / MP4 / STL`)**: Sampled from `Qwen3.8-27B` under `reasoning_effort="low"`, `max_tokens=16384`, explicit code-richness prompt floors (`200–400` lines HTML, `150–320` lines `>=720p/24fps` MP4, `140–300` lines `>=2,000`-facet watertight multi-part STL), CPU-isolated sandbox execution (`45s` Playwright / `120s` Python video / `90s` CadQuery or Blender 4.2), and position-swapped visual judge `>= 7.0`. Resulting HTML median `<think>` is **`545` tokens** paired with **`4,683` code tokens** (`13.6%` think loss mass — **compressing `<think>`, never compressing deliverable code**).
   - **Budget-Conditioned General QA (`budget_gsb`)**: Sampled at `reasoning_effort="medium"` under **randomized deadline ceilings `max_tokens ∈ {4500, 5000, 8192}`** (`299` admitted rows, position-swapped GSB `>= 7.5` penalizing filler, tie-broken strictly without raw-length bias), yielding median `<think>` `545` tokens vs. answer `770` tokens (`47.25%` think mass) and teaching clean in-budget closure.
   - **Multi-Turn Tool Decisions (`deep_agent`)**: Sampled at `reasoning_effort="medium"`, `max_tokens=4096` (`220` rows), yielding median `<think>` of **`35` tokens** (output P50 `79` tokens).
2. **`40.0%` Weighted Supervised-Token Replay Lock Preserving `xhigh`**:
   - Mixture quotas are enforced by **weighted supervised tokens** (`eff_supervised`, never row count!), locking General replay at **`40.0%` (`±2%` hard assertion)** and asserting **`xhigh_nonreplay == 0`**.
   - Crucially, **`57.7%` (`698/1,210`) of the General replay pool retains native `xhigh` long-thinking trajectories** (median `~7.2K–7.6K` think tokens) labeled with `reasoning_effort="xhigh"`. Thus CoT length becomes a **context-conditioned multi-gear policy** rather than a globally lobotomized model, lifting General blind GSB by a further `+1.0%` net over `Config-v2` while passing the 612-item paired retention gate.

### A.3 Three Falsified CoT Compression Approaches (Empirical Postmortems)

| Falsified Route | Intervention Details | Measured Failure & Statistical Receipt | Mechanistic Root Cause |
|---|---|---|---|
| **1. External Short-Script Teacher Injection** | Mixed `1,084` external short-script 3D rows (`halo_sft` / `BlendNet`) & `<3,500`-char completions into 3D SFT (`4,117` rows) | **Deliverable body length collapsed `-58%`** (~`3,140` chars); `3DCodeBench` `exec_ok` rose `+15.09 pp` (`45.3%→60.4%, p=0.0022`) **while `Strict%` crashed `15.1% → 7.5%` (`-7.55 pp`, McNemar `p=0.0226`; `-8.17 pp` decontaminated, `p=0.0137`)** | Model generalized "brevity" from short teacher scripts to the final artifact, emitting trivial runnable stubs lacking geometric detail & watertightness. **Fix**: purge short-script corpora + enforce `MIN_CLEAN_GEN_CHARS = 3500`. |
| **2. Synthetic 23-Token Dummy `<think>` + `think_weight = 0.0`** | Set `think_weight=0.0` on `2,200–5,000` tok thinking; replaced Turn-2 repair `<think>` with a hardcoded `23`-token boilerplate sentence (`tw=0.0`, supervising only `</think>` + code) | Lost **`-14.17 pp` head-to-head blind GSB** against `Stage A` SFT (English `-6.25%`, Chinese **`-30.0%`**), failing the `h2h >= -1.5 pp` promotion gate *(note: a per-base JSON flag read `passed_gate: true` only because it omitted the h2h comparator)* | Severed the generative causal link between problem-specific planning and code while polluting KV context with repetitive boilerplate. *(A subsequent clean-only `tw=1.0/0.5` + `PARROT_RE` context-distillation rebuild stopped at `25/35` steps without saved weights and remains unverified.)* |
| **3. Low-Pass-Rate Budget RLVR (`CISPO`)** | Online `CISPO` (`r=32`, `lr=6e-6`, `kl_beta=0.035`, `0.45` SFT anchor, `25` steps) with cliff-only budget auditor (`lam_pars=0.0`, `-1.5` on `txt=0`, `-100` mask on `</think>` & EOS for $A<0$) | MP4/STL rollout pass rates were only **`13.0% / 15.6%`** (`stl_txt0 = 26.0%`); `mean_kl = 0.00023` (stalled), blind GSB dropped to **`-3.33%`** (`early_stop_divergence_at_R1`, rolled back to SFT); `v3 RFT+CISPO` (`22` steps) also lost **`-14.17 pp` h2h** | Even when the reward auditor (`lam_pars=0.0`) and structural-token masks are mathematically sound, running online RL when target-budget pass rate is `13–16%` starves positive variance (`0/G` dead groups) and amplifies negative-cliff noise. |

### A.4 The Uniform-CE `</think>` Weight-Inflation Trap (`11.5×–61.1×` Silent Overwrite)

In `Paradigm-MM` (`v4.2 B2` consolidated SFT across `18,683` unique rows / `27,360` exposures), `encode()` (`labels_for`) carefully budgeted per-domain `<think>` mass (`w_R ∈ {0.08, 0.25, 0.35}` for text, `0.55` for MM) and capped total `</think>` weight per sample at **`≤ 0.002`** to prevent premature thinking termination. However, the consolidated training loop discarded the returned weight tensor `_`:

```python
batch, y, _ = encode([x], proc)   # custom w_R and </think> <= 0.002 cap silently discarded!
mask = y.ne(-100); mask[:, 0] = False
w = mask.float() / mask.sum()     # per-sample uniform token CE overrides domain mass ledger
```

Recomputing exact token weights across all `18,683` unique training samples exposed two simultaneous, opposite distortions:
1. **Answer starvation on long-`<think>` multimodal pools**: In `hard` (`1,948` rows × `4.20×` oversampling = `8,176` exposures), `easy` (`1,546`), and `W5_mm` (`576`), `<think>` absorbed **`99.46%`**, **`99.08%`**, and **`97.87%`** of sample loss mass, shrinking final answer supervision to **`0.38%–1.94%`** (and inflating `reasoning` `5,520`-row `</think>` weight **`11.3×`** above the `0.00018` design mean).
2. **`11.5×–61.1×` `</think>` termination inflation on synthetic short-`<think>` tool pools**:
   - `tools_parallel` (`234` template-synthesized rows, median final-turn `<think>` only **`22` tokens**, `100% < 256` tokens): mean `</think>` weight jumped from `0.00079` to **`0.00907` (`11.5×`)** — `100.0%` of rows exceeded the `0.002` safety cap and `42.7%` spent `>1.0%` of total loss solely on closing `</think>`.
   - `tools_repaired` (`1,489` rows, median `8` assistant turns, final-turn `<think>` median `59` tokens): mean `</think>` weight jumped from `0.00015` to **`0.00916` (`61.1×`)** — `99.3%` exceeded `0.002` and `39.6%` exceeded `0.01`.

**Lesson**: Uniform per-token CE is clean and Pareto-competitive *when trajectories contain natural-length reasoning and global token normalization (`1/|M|`)*, but pairing **per-sample `1/n_i` normalization** with **rule-synthesized 22-token micro-`<think>` multi-turn rows** silently recreates severe `</think>` early-termination pressure—proving why actual DataLoader weight tensors (`effective_loss_observed`) must be asserted before `optimizer.step`.

---

## Part B · Cross-Paradigm Red-Team Audit (`Paradigm-MM <=32K LoRA+Aligner` vs. `Paradigm-Agent 128K Full-SFT`)

An independent 4-round read-only red-team review audited whether mechanisms from `Paradigm-MM` (`<=32K` FSDP2 narrow LoRA + unfrozen `44.84M` Visual Aligner + asymmetric module WiSE-FT + per-sample loss schedules + Bifurcation RPO) can be transplanted into `Paradigm-Agent` (`128K` Megatron-Core Full-SFT). **Verdict: zero cross-paradigm heuristics transfer verbatim without violating optimization or data invariants.**

### B.1 Why Dual Visual Freeze (`freeze_vit=True` + `freeze_aligner=True`) Is the Mandatory Default Admission Gate

Let the multimodal pathway be $z = V(x),\ h = M_\phi(z),\ y = F_\theta(h, t)$ for ViT $V$, Aligner/Merger $M_\phi$, and LLM $F_\theta$:

1. **`freeze_vit=True` (`REJECT` unfreezing — permanent hard redline)**: Narrow synthetic 3D/UI render distributions rapidly distort ViT visual features (backed by prior Full-SFT ViT-collapse incident history; ViT SHA-256 invariance must be verified pre/post-training).
2. **`freeze_aligner=True` (`HOLD_UNTIL_ABLATION` — mandatory default gate)**:
   - *Structural mismatch*: `Paradigm-MM` unfroze $\phi$ (`44.84M` FP32 params) while freezing **>99% of $\theta$** (no MLP, no lower GDN, no `in_proj_qkv`), using a dedicated Merger AdamW parameter group (`wd=0.0`, decoupled LR) and Direct-Gold `grad_scale=0.0` adapter isolation (`p.detach() + (p - p.detach()) * grad_scale`, blocking LoRA parameter gradients while preserving input-side Jacobians into $\phi$).
   - In contrast, `Paradigm-Agent` runs **full-parameter LLM updates ($\theta$ unfrozen)** with `aligner_lr=null, weight_decay=0.1`, and historical `T3` visual data (`7,619` images) was **100% synthetic 3D renders with zero clean natural-image VL guard replay** (pure text replay sends zero direct gradients through $M_\phi$). Unfreezing $\phi$ alongside full-parameter $\theta$ invites **bilateral interface co-drift** on synthetic renders while eroding natural-image OCR, counting, and spatial grounding.
   - *Zero single-variable proof on either side*: Neither historical 3D Full-SFT `V3` (where `freeze_aligner=False` was confounded with LR integral, `55:45` mix, and 2-stage schedule; `aligner rel_L2 = 0.52%–0.54%` proves weight movement, not positive gain) nor `Paradigm-MM` `v2B` (`55.70% → 56.47%` [`+0.77 pp`] on `PB-3000`, while `Depth` regressed `-0.91 pp` and `v3-Flagship` regressed `-1.73 pp` to `53.97%`) isolated Aligner unfreezing as a single variable. Meanwhile, `Paradigm-LoRA-Safe10` achieved strong visual-code & general performance with **all `333` visual tensors bit-frozen**.

### B.2 Post-Hoc Module-Asymmetric WiSE-FT & `128K` Binpack Loss-Weighting Traps

- **Co-Adaptation Trap in Post-Hoc Module Resetting (`HOLD_UNTIL_ABLATION`)**: `Paradigm-MM` merges `(α_M, α_F, 0, α_G_high)` only because its 64 MLPs and lower 32–52 GDN layers were **frozen throughout training** ($\Delta_{\text{MLP}} = 0, \Delta_{\text{LowGDN}} = 0$). Zeroing $\Delta_{\text{MLP}}$ or $\Delta_{\text{LowGDN}}$ *after* joint `128K` Full-SFT constructs an untested out-of-manifold weight combination (Merging Covariate Shift). Our prior `2×2` post-hoc reset experiment ([Part III](../latestop-replay-kl-gdn-2x2-and-3d-pruning-falsification-20261221/README.md)) directly demonstrated that single resets drop `T_80` / `AB-120` by `-10.0 pp`, double resets yield no net production gain (`+0.55 pp, p=0.626`), and `Paradigm-MM`'s own `v41_s2_noM` (stripping Stage-2 Merger delta post-hoc) dropped `panel_240` by `-2.42 pp` (`Hard 26→22`).
- **Three Fatal Distortions of Transplanting `Paradigm-MM`'s Per-Sample Loss Recipe into `128K` Binpack (`REJECT` verbatim copy)**:
  1. *`60×` Short-vs-Long Per-Token Weight Inversion*: Equalizing per-sample loss mass (`Σ w = 1.0` per row) gives a 2K-supervised-token short QA item **`60×` higher per-token gradient weight** than a 120K-supervised-token 3D trajectory, destroying supervised-token mixture ratios (and if packed sequences divide again by `N_valid`, gradient scale drifts with pack composition).
  2. *`~1,960×` Final-Turn Inflation & Causal Split-Window Corruption*: Assigning `w_last = 0.5` and `w_other = 0.5 / (N - 1)` across an $N=50$-turn trajectory gives a 100-token closing summary **`49 × (4000 / 100) = 1,960×`** higher per-token weight than an intermediate 4,000-token code synthesis turn—and on causal pre-compaction windows ending with a pending `tool_call`, falsely trains premature mid-task termination!
  3. *Source-Code Fact Check*: `Paradigm-MM`'s encoder actually sets default `<think>` mass to **`0.55` whenever an example contains images** (`0.08/0.25/0.35` applies only to text-only rows).

### B.3 Four Critical Metric & Data-Hygiene Deconflations

| Common Misconception / 常见口径混淆 | Verified Empirical & Source-Code Reality / 核实后的真实账本 | Mandatory Engineering Guardrail / 硬护栏 |
|---|---|---|
| **1. "Stage-1 `42% MM / 8% Direct` proves broad natural-image coverage"** | `text 0.50 / mm 0.42 / direct 0.08` is strictly a **Stage-1 sample loss-mass target** (which shifts to `0.58 / 0.42 / 0.00` once Direct closes), NOT unique natural-scene coverage (`hard` `1,948` unique rows were oversampled **`4.20×`** to fill `8,176` MM exposures, and `v2B` `Count` had `0/297` single-image natural dense counting items). | Report **5 separate ledgers**: unique tasks, rows/exposures, input tokens, unique supervised tokens (`SUP`), and effective weighted loss mass; cap per-pool `exposures / unique_tasks <= 2×` (`1×` default). |
| **2. "Bifurcation RPO uses a `15%` Text Anchor & reliably sharpens long CoT"** | Expanding `0.4 * mm + (0.6 / 1.35) * (pref + 0.20 * chosen + 0.15 * anchor)` yields global scalar weights **`40.00% MM + 44.44% Pref + 8.89% Chosen + 6.67% Text Anchor`** (NOT `15%`). Across executed 27B RPO runs (`44–47` steps, `rej_window=576`), `dpo_loss` stalled at **`0.698–0.726` ($\approx \ln 2 = 0.693$)** with negative margins (`-0.01` to `-0.06`), and final selection reverted to pure SFT (`+5.15 pp` on 602-item eval). | Do not launch 128K multi-turn RPO/DPO across incomparable workspace states; verify global expanded scalar weights and require same-prefix replayable state forks. |
| **3. "`PASS_CLEAN` blind decontamination = training-ready data quality"** | `Paradigm-MM`'s `18,683`-row snapshot passed `blind_decontam_gate` (`0.0%` collision across `249,478` benchmark texts & `85,755` image blobs), yet its own 48-item pixel blind audit found only **`66.7%` (`32/48`) uncontested ground-truth labels**, **`92.28%`** student self-generated comfort-zone saturation (`0/851` high-value correction items packed in `v2B`), **`43.9%` (`253/576`)** deprecated `dualimg`/`v5` synthetic shortcuts surviving inside `W5_mm`, and `9.23%–13.3%` programmatic JSON/ledger pseudo-CoT in historical `v11`. | Decontamination (`PASS_CLEAN`) only certifies **non-overlap with benchmarks**; label validity, visual grounding, and reasoning faithfulness must be audited independently via stratified raw-sample inspection. |
| **4. "`normal_stop=False` rows can be bulk-marked `sft_eligible=True`"** | In `Paradigm-Agent`'s 440-row `clean_r2` candidate pack (`300` independent 20-tool tasks), **`140/440` (`31.8%`)** rows had `normal_stop=False` alongside hardcoded `sft_eligible=True` (`58` causal pre-compaction windows with pending `tool_call`s + `82` external first-windows with `observation_verified="UNKNOWN"`), while prior replay (`1,841/1,950 = 94.41%`) lacked top-level `tools`. | Split `trajectory_normal_stop`, `window_is_terminal`, and `window_has_pending_tool_call` into orthogonal sidecar booleans (`UNKNOWN` never defaults to `True`); verify `loss=False → labels == -100` under `128K binpack + CP=2` at tensor level, align the 20-tool schema, and enforce early playable artifact commit to clear strict zero-timeout video gates. |
