# 01 · Nex Three-Generation Data Factory Deep Dive (`Nex-N1 → NexForge/N2 → 801-30B/Nex-N3`) & `Cowork-Gym` Benchmark

- **Snapshot Date**: `2026-12-18`
- **Navigation**: [← Specification Overview (`README.md`)](README.md) · [`02 · Frontier 2026 Survey`](02_frontier_2026_data_factories_survey.md) · [`03 · Acceptance Matrix N01–N37`](03_normative_acceptance_matrix_n01_n37.md)
- **Evidence Standard**: Based on primary arXiv full-text HTML reads (`2512.04987`, `2607.14186`, `2607.24717`, `2610.17670`, `2611.10719`, `2612.19608`) cross-checked against our local full-corpus empirical audit of `Nex-N3-266B-Base-Tiny-SFT` (`23,643` multi-turn trajectories; see [Nex-N3 Dataset Audit](../nex-n3-and-post-oct-2026-agent-sft-datasets-20261217/README.md)). Author-reported paper metrics and local engineering inferences are strictly separated.

---

## 1. Three Generations of the Nex / SII Data Factory & Independent `Cowork-Gym` Contrast

Between December 2025 and December 2026, the SII × Nex-AGI × GAIR-NLP research lineage evolved Agent data construction from **single-batch scaffold synthesis** to **pipeline-level meta-loop RSI (`L0–L7`)**:

| Generation | Primary Works & arXiv IDs | Core Paradigm | Bottleneck Solved | Author-Reported Empirical Highlights |
|---|---|---|---|---|
| **Gen 1: Framework & Topology Scaling** | **Nex-N1** ([arXiv:2512.04987](https://arxiv.org/abs/2512.04987), `2025-12`) | `NexAU` (declarative recursive ReAct runtime) + `NexA4A` (NL-to-multi-agent hierarchy generator) + `NexGAP` (real MCP seeds + information fusion + 7 tool-call format normalizers) | Escaping manual environment wiring across **complexity × diversity × realism** | Synthesized `200+` agent frameworks & environments (`1–34` graph nodes) across `7` tool schemas with batch iterative Quality Assessment Agents |
| **Gen 2: Requirement-Driven Task Factory** | **NexForge** ([arXiv:2607.14186](https://arxiv.org/abs/2607.14186), `2026-07`) $\to$ **Nex-N2 / N2.6 / NexRL** | **Requirement-Driven Synthesis**: starting from capability intent $I$ rather than a fixed repo/tool graph (`Demand Discovery → Distribution-Aware Task Compilation [DATC] → 3-step unprivileged CPU Docker instantiation → task-agnostic cleaning`) | Eliminating substrate-bound bias and per-domain custom pipeline rewrites | `Terminal-3.6K + Office-2K` lifted `Qwen3.5-35B-A3B Base` on TB 2.0 `22.5% → 52.0%` and GDPval `813 → 1338 Elo` (`58.4%` at `Terminal-43.2K`); `Nex-N2` (`397B`) reached TB 2.1 `75.3%` / GDPval `1585 Elo`; `Nex-N2.6` Known-Issue Replay cut reasoning repetition `16.0% → 1.6%` with `100%` tool-list adherence |
| **Gen 3: Pipeline-Level Meta-Loop RSI (`L0–L7`)** | **801-30B** ([arXiv:2611.10719](https://arxiv.org/abs/2611.10719), `2026-11`) + **Nex-N3-266B-Base** ([arXiv:2612.19608](https://arxiv.org/abs/2612.19608), `2026-12`) + **DataOrchestra** ([arXiv:2607.24717](https://arxiv.org/abs/2607.24717)) | **Validate `source × pipeline_version` instead of ad-hoc per-dataset sampling**: define `(quantifiable metric, mutable pipeline object)` at each Data Darwinism tier `L0–L7`; **`L7` Adversarial Blind Solver**; `801-30B` 3-class 6-loop RSI + **Negative-Memory Context Infrastructure** | Preventing multi-month `4,000+`-dataset audit drift and late-training noise dominance under cross-entropy | `264` pipeline validation experiments + `2,675` evals governed `4,000+` datasets; `L4` rewrite beat raw `300B` by `+3.12 MMLU-Pro`; `L7` blind-solver caught **`93,273 / 105,075` (`88.8%`)** statement gaps (plus a `0/171 → 152/171` grader bug), delivering `97,273` repo-build tasks (`35.35M` frozen tests) |
| **External Peer Benchmark (Non-Nex)** | **Cowork-Gym** ([arXiv:2610.17670](https://arxiv.org/abs/2610.17670), `2026-10`, Alibaba AgentScope `QwenPaw`) | `Builder + Isolated Verifier Constructor (V_code + V_LLM) + Issue Detector` + out-of-sandbox **Stateful User Simulator** (Harbor format) + **length-bucketed NLL / RSR 70% retention** + **On-Policy Distillation (OPD)** | Dynamic user requirements, shared workspace co-editing & SFT general-capability forgetting | Synthesized `64.9K` environments (`77,729 → 24,732` validity-filtered); length-bucketed **70% NLL / RSR selection** improved `9B / 27B / 35B-A3B` across the board (`9B/27B` NLL best, `35B-A3B` RSR best); OPD retained `~80%` Agent gain while beating SFT teacher `+4.54 pt` on GPQA-Diamond |

> **Attribution Note**: `Cowork-Gym` (`arXiv:2610.17670`, `agentscope-ai/Cowork-Gym`) originates from Alibaba AgentScope rather than Nex-AGI (it directly benchmarks against `Nex-N2-mini` in its Table 2) and provides independent ablations on length-bucketed NLL/RSR filtering and OPD anti-forgetting.

---

## 2. Six High-Value Mechanisms Worth Absorbing

### 2.1 Theoretical Anchor: Why Data Cleaning Grows *More* Valuable Late in Training (`Nex-N3` §3.1.2)

Decompose cross-entropy gradients into $g = (1 - \varepsilon) g_{\text{clean}} + \varepsilon g_{\text{noise}}$. As the model masters clean patterns, $\|g_{\text{clean}}\|$ decays, whereas mislabeled or corrupted samples incur unbounded negative log-likelihood penalties—causing fixed-rate noise $\varepsilon$ to **dominate late-stage parameter updates**. Switching to noise-robust bounded losses (MAE/GCE) downweights high-loss tokens indiscriminately and suppresses rare, high-value tail capabilities (the exact reason our Gate D disables framework-default `reduce_high_ppl_weight=True`). The principled solution is **retaining standard CE while driving $\varepsilon \to 0$ via pipeline-level verification**.

### 2.2 `source × pipeline_version` Meta-Loops (`Nex-N3` §3.2)

Instead of manually spot-checking individual JSONL dumps (which quickly go stale when rules evolve), validation attaches to **`source × pipeline_version`** across `L0–L7`:
- **`L2/L3` (Rule / Model Filtering)**: Precision/Recall on frozen diagnostic sets $\to$ iterate filter scripts/classifiers;
- **`L4` (Generative Rewriting / Folding)**: **Tri-State Open-Book Information Fidelity Test** (`closed-book` vs. `raw source` vs. `rewritten/folded text`: questions answerable from raw source but unanswerable after folding expose silent information loss) + nested Question Reconstruction;
- **`L5` (Reasoning Completion / Rollout Recipe)**: Reasoning–answer consistency + **Overfitting Sanity Check**;
- **`L7` (Executable Environment Synthesis)**: Builder $\leftrightarrow$ Reviewer loop + **Adversarial Blind-Solver Loop**.

### 2.3 `L5` Overfitting Sanity Check on `Qwen3.8-27B` (`Nex-N3` §3.2.2 Table 4)

A decisive empirical warning measured directly on **`Qwen3.8-27B`** (`JobBench` baseline **`40.78`**):
- **Diagnostic Protocol** *(must be strictly isolated in disposable `L5` sandboxes, never entering production `D_prod`!)*: Run the rollout recipe on isolated test tasks themselves, fine-tune a disposable proxy checkpoint, and re-evaluate on those exact tasks. If the model cannot even overfit and improve on the tasks it was rolled out on, **the sampling/filtering/harness recipe itself is toxic and must not be scaled**.
- **Author-Reported `Qwen3.8-27B` Results**:
  - Naive recipe (raw task × `16` rollouts × keep above-median × `7` mixed harnesses): **regressed to `37.93` (`-2.85`)**!
  - Repaired recipe (sub-problem decomposition × `4` rollouts × **keep $\le 2$ perfect traces per task** × **single canonical harness**): **rose to `43.86` (`+3.08`)** (`46.92` [`+6.14`] with a stronger generator).

### 2.4 `NexForge` `DATC` Sequential Compatibility Compilation ([arXiv:2607.14186](https://arxiv.org/abs/2607.14186) §3 & §5.4)

Given capability requirement $I$, scale $N$, and budget $B$:
1. **Demand Discovery** produces weighted task morphology profiles $\Phi = (t, d, \sigma, e, \ell, h)$ (task type, deliverable, asset strategy, runtime, language, difficulty) and realistic scenario pools $\mathcal{G}(I)$;
2. **Distribution-Aware Task Compilation (`DATC`)** sequentially prunes incompatible `{t, d, σ, e}` tuples (retaining only `~2.0%` of the Cartesian product). **Ablation proof**: instruction–scenario coherence is **`81.0%` with `DATC` vs. `7.0%` without `DATC`**; removing $\Phi$ causes mode collapse (Top-10 signatures take `78.5%`, effective types $\exp(H) \approx 3$, TB 2.0 `-3.6 pt`);
3. **Decoupled 3-Step Instantiation**: Material Mining $\to$ Blueprint Planning $\to$ Unprivileged CPU-only Docker workspace build & anti-leakage check.

### 2.5 `L7` Adversarial Blind-Solver Loop (`Nex-N3` §3.3.3)

Because both Environment Builders and Reviewers see hidden grading tests, they routinely assume implicit API contracts are "obvious" when the problem statement never stated them. Freezing the container, reference solution, and hidden tests, `L7` dispatches a **Blind Solver** (seeing *only* the problem statement and clean workspace) and triages failures into three buckets:
- `Model error` (solver violated an explicit requirement $\to$ keep statement unchanged);
- `Environment error` (container/grader bug $\to$ block delivery and fix infra; caught a `0/171 → 152/171` grader bug);
- `Statement gap` (missing/ambiguous/contradictory spec $\to$ **revise statement only, never weaken frozen tests**, tracing added constraints back to reference code so solver idiosyncrasies are not leaked).
- **Scale evidence**: **`93,273` of `105,075` tasks (`88.8%`) required statement revision** under blind solving!

### 2.6 `801-30B` Cost-Tiered Sub-Loops, Negative Memory & `Nex-N2.6` 0-Token Known-Issue Replay

Split RSI by cost frequency (**cheap high-frequency Debugging Loop** + **component-level Experience-to-Metric Loop** + **low-frequency full Headroom/Eval Loop**), maintain an append-only **Negative-Memory ledger** of falsified hypotheses so agents do not re-run dead ends, and convert historical online failures into deterministic prefix-replay unit gates (**Reasoning Repetition Rate** `16.0% → 1.6%`, **Tool-list Adherence** `100%`).

---

## 3. Where Public `Nex-N3` Downstream Hygiene Falls Short (Adopt vs. Reject Matrix)

Our full-corpus audit of `Nex-N3-266B-Base-Tiny-SFT` (`23,643` multi-turn rows) shows that while Nex excels at **upstream environment generation (`L5/L7`)**, its public SFT export is substantially looser on **downstream trace hygiene and token-mask accounting** than our 7-stage trajectory refinery ([Track 01 Refinery Manual](../../01-trajectory-refinery-and-nll/agent-sft-refinery-and-nll-block-weighting-20261217/README.md)):

| Dimension | Public `Nex-N3` / `NexForge` Practice & Observed Gaps | Our 7-Stage Pragmatic Refinery (`v3.2`) | Engineering Verdict |
|---|---|---|---|
| **Cheating & Secret Redlines** | Public `Tiny-SFT` leaked `2,002` cheating traces (`12.76%` of `terminal` reading `/tests/` or writing `reward.txt`), `40` PEM private keys, `14` literal ChatML EOS injections, and `823` undeclared tool calls; `NexForge` uses verifier-free task-agnostic trace cleaning | Stage-1 4 permanent redlines + `tool_call_id` 1-to-1 pairing + ChatML isolation (`0` leaks across `11/11` Arrow caches) | **REJECT verifier-free raw ingestion; enforce Stage-1 deterministic redlines** |
| **Step-Level Supervision Granularity** | Binary `step_loss_mask` only (`97.4%` of `swe` has dangling unsupervised `submit({})` tails; raw error-string rules suffer `52.5%–66.7%` source-echo false positives) | `$0` local 3-message window 4-class adjudication + monotonic `0.0 / 0.75 / 1.0 / 2.0` tiers + deterministic failed-edit `2.0 → 0.0` veto | **KEEP our 4-tier receipt-vetoed weighting as mandatory factory exit gate** |
| **64K Windowing & Leak-Free Val Split** | `terminal.parquet` repeats 4-turn `user` headers; indirect `instruction.md` prompts collapse `8,190` sources into `7` naive hashes; `624` cross-harness duplicate repo tasks | Stage-4 atomic tool-transaction `64K` windowing (`0` CoT mid-cuts) + shell-stripped indirect-prompt connected-component Val split (`0` source/group/segment overlap) | **KEEP connected-component task-group isolation** |
| **Training-Framework Tensor Audit** | Does not guard against training-framework silent overrides | Stage-5 Gate B/C/D verifying actual Arrow tensors and forcing `reduce_high_ppl_weight=False` & `filter_overlong_thinking=False` | **KEEP Gate D + `RUNTIME_READY` per-message weight assertions** |
| **Upstream Environment & Blind-Solve Factory** | **`NexForge` `DATC` + `L7` Blind Solver (`97,273` envs) + `L5` Overfitting Sanity Check (`<=2` traces/task, single harness)** | Previously relied primarily on refining external multi-turn corpora | **ABSORB lightweight `L7` blind-solve auditing, isolated `L5` proxy checks & `<=2` traces/task discipline** |
