# 2026 H2 Literature & Serving-Engine Audit: Hybrid-GDN Adaptation, On-Policy Distillation, Rubric RL, and MTP Invariants

> **Scope & Epistemic Hygiene**: All benchmark deltas, sample-efficiency multipliers, and ablation ratios cited below with `arXiv:YYMM.NNNNN` identifiers or upstream PR/issue numbers are **literature-reported by their respective authors** (or documented in public upstream serving repositories `vllm-project/vllm` and `sgl-project/sglang`). Every paper is tagged as `[2026 H2]` (July–December 2026, or H2 v2 revisions) or `[Pre-2026H2 Baseline]` (earlier foundational references retained for contrast). Engineering implications at the end of each cluster separate **literature-backed design priors** from **hypotheses requiring local target-scale verification**.

---

## 1. Cluster C1 — Hybrid-GDN (`3:1`) Adaptation, Visual Freezing, and Sequential SFT Interference

Modern long-horizon agent backbones increasingly adopt **3:1 Hybrid Linear-Recurrent + Full-Attention architectures** (such as Gated DeltaNet [GDN] interleaved with Softmax Grouped-Query Attention and a Vision Transformer + MLP Aligner tower). Post-training dynamics on these hybrid backbones differ sharply from standard dense-attention transformers.

### 1.1 Hybrid-GDN State Sensitivity, Long-Context Drift, and Low-LR Full-SFT Retention

| Reference | Tag | Reported Mechanism & Quantitative Finding (Author-Reported) | Post-Training Design Implication |
| :--- | :---: | :--- | :--- |
| **Going Linear** (`arXiv:2607.07706`) & **Linear Attention Survey** (`arXiv:2607.07953`) | `[2026 H2]` | Characterize recurrent state-decay projections (`in_proj_a/b`, `A_log`) and short `conv1d` kernels in DeltaNet-family layers: aggressive step sizes or state-unaligned truncations Perturb recurrent retention spectra across `64K–256K` horizons. | Treat GDN decay/gate projections as high-sensitivity state operators; avoid short-window truncated updates on long-horizon tasks. |
| **Qwen3.8-Next Technical Report** (`arXiv:2608.30320`) | `[2026 H2]` | Documents `3:1` GDN + Full-Attention scaling, native MTP head integration, and long-context stability requirements across reasoning and agentic tool use. | Anchor architecture baseline for `27B` / MoE hybrid-GDN adaptation. |
| **Attention Amnesia** (`arXiv:2606.11052`) | `[Pre-2026H2 Baseline]` | Short-context CoT-SFT collapses `256K` Needle-in-a-Haystack (NIAH) retrieval from **`67.2% -> 9.4%`** primarily via Softmax $W_Q, W_K$ projection drift (`QK-Restore` recovers long-range retrieval without erasing local CoT gains). | Never train long-horizon (`64K–128K`) agents solely on `<=12K`-truncated LoRA windows without long-context anchors or $W_Q/W_K$ drift monitoring. |
| **Tune for Retention** (`arXiv:2611.34579`) | `[2026 H2]` | Low-LR, small-batch Full-SFT reduces generative capability forgetting from **`20–49 pp` down to `1.4 pp`**; crucially, parameter-norm drift ($\ell_1 / \ell_2 / \ell_\infty$) and training CE loss **fail to predict generative forgetting**. | Weight-norm proximity is not a safety certificate; multi-pillar generative regression suites are mandatory even when $\Delta W$ looks small. |
| **Post-Training Science for SFT** (`arXiv:2609.01244`) & **Hybrid-LoRA** (`arXiv:2605.18822`) | `[2026 H2]` / `[Pre-2026H2]` | Optimal LoRA-to-Full-FT learning-rate ratio clusters near **`~33×`**; SFT validation NLL hits a floor around **`~2` epochs** beyond which instruction-following (`IFEval`) erodes; Muon yields `1.2–2.8×` flatter minima (`+0.09` IFEval). | Cap Full-SFT exposures (`<= 1–2` effective epochs, `max_exposures == 1` per unique synthesized task) and scale LR explicitly when switching between LoRA ablations and Full-SFT. |

### 1.2 Sequential SFT Conflict vs. RL Orthogonality & Merging Covariate Shift

| Reference | Tag | Reported Mechanism & Quantitative Finding (Author-Reported) | Post-Training Design Implication |
| :--- | :---: | :--- | :--- |
| **SFT Conflicts, RL Coexists** (`arXiv:2608.03573`) | `[2026 H2]` | Sequential SFT stages interfere destructively, averaging **`-23.1%`** prior-task retention (`~93%` dense parameter shift, update cosine `~1e-1`), whereas sequential/parallel on-policy RL stages coexist (**`+24.9%`**, `~20%` sparse shift, cosine `~1e-5`). | Do **not** daisy-chain sequential domain SFT checkpoints (`SFT_A -> SFT_B -> SFT_C`); rebuild unified single-stage multi-domain SFT packs from base weights instead. |
| **RL Heals SFT Forgetting** (`arXiv:2509.12235`) & **Grafting** (`arXiv:2610.05872`) | `[Pre-2026H2]` / `[2026 H2]` | On-policy RL partially restores representation subspaces bruised by SFT; `Grafting` merges clean-donor parameters off-policy **`~10×` faster** than full on-policy self-distillation (OPSD). | Post-SFT WiSE-FT / donor grafting is a valid stabilizer, provided each SFT candidate is first evaluated unmerged to avoid masking data regressions. |
| **Chain of Merges** (`arXiv:2508.21421`) & **LOT Merging** (`arXiv:2505.23859`) | `[Pre-2026H2 Baseline]` | Formalize **Merging Covariate Shift**: independently trained LoRA adapters or experts exhibit internal activation mismatch when summed linearly without activation alignment. | Multi-LoRA soup merging cannot substitute for unified supervised-token (`SUP`) mixture calibration on full-horizon trajectories. |
| **Structure Over Scale** (`arXiv:2611.27148`) | `[2026 H2]` | During cold-start RLVR, high-rank standard LoRA collapses sharply (**`r=64: 73.1% -> r=128: 4.7%`**), whereas magnitude-direction decoupled **DoRA at `r=16` reaches `84.0%`**. | When running adapter-based RLVR pilots, prefer low-to-moderate rank (`r=16..32`) or DoRA over unconstrained high-rank LoRA. |

### 1.3 Behavioral Visual Awakening Under Dual Visual Freeze (`freeze_vit + freeze_aligner`)

A recurring post-training pitfall on multimodal code agents is unfreezing the MLP visual aligner (`freeze_aligner=False`) on synthetic rendered screenshots (`Three.js` / `Blender` / `CadQuery`) without natural-image replay. H2 2026 literature strongly corroborates keeping both `ViT` and `Aligner` frozen during agentic visual-code SFT:

- **BlenderFORGE** (`arXiv:2611.10768` `[2026 H2]`): Keeping **`freeze_vit=True` and `freeze_aligner=True`** while mixing a **`36:1` General text/code anchor** lifts 3D scene placement accuracy from **`1.5% -> 25.5%` (SFT) `-> 36.0%` (RL)**—teaching *behavioral visual inspection* purely via language-backbone updates. Dropping the General anchor causes subsequent RL to regress by **`-3.0 pp`**.
- **Nemotron 3.5** (`arXiv:2610.38095` `[2026 H2]`): Freezes the vision encoder across post-training stages to preserve broad perceptual grounding during reasoning/agent specialization.
- **JoMe** (`arXiv:2604.14016`, v2 Nov 2026 `[2026 H2]`) & **SeGP-CL** (`arXiv:2603.12055` `[Pre-2026H2]`): Prove that the multimodal projector/aligner **forgets independently** under narrow visual domain shifts (recovering `+8.98%` under continual-learning projector Regularization).
- **MolmoWeb 2** (`arXiv:2612.27067` `[2026 H2]`): Demonstrates the scale required when *actually* unfreezing vision parameters on a 27B VLM agent—**`33K` trajectories / `2.93M` training rows paired with `12%` explicit natural-image grounding & VQA replay**. Below million-row multimodal replay scale, dual visual freeze (`freeze_vit=True, freeze_aligner=True`) is the strictly dominant engineering default (matching local red-team findings in [`cot-length-template-and-dual-freeze-sft-20261225`](../../01-trajectory-refinery-and-nll/cot-length-template-and-dual-freeze-sft-20261225/README.md)).

---

## 2. Cluster C2 — CoT Length Dynamics, Length-Penalty Pathologies, and Bounded Visual-Coding Horizons

### 2.1 Why Naive RL Length Penalties Break Faithfulness and Multimodal Grounding

| Reference | Tag | Reported Mechanism & Quantitative Finding (Author-Reported) | Post-Training Design Implication |
| :--- | :---: | :--- | :--- |
| **StratEdit** (`arXiv:2612.04220`) | `[2026 H2]` | Shows template-level effort control has near-zero Fisher overlap with reasoning weights (`|cos| <= 0.05`); proves algebraically that **LenPen-GRPO exact-cancels penalty weight $\alpha$ on all-correct (`Pass=1.0`) batches**; achieves `-57%` length & `+10.1 pp` MATH on sparse MoE via BF16 Expert Shield, but warns of **`+16.1%` WikiText-2 PPL drift on dense models**. | Use native chat-template `reasoning_effort` conditioning (`low / medium / xhigh`) first rather than blunt scalar RL length penalties. |
| **CoT Monitorability** (`arXiv:2607.09786`) | `[2026 H2]` | RL length penalties degrade CoT causal faithfulness by **`35%–39%`** and suppress hint/constraint verbalization by **`7–35 pp`**, encouraging opaque shortcuts. | Monitor reasoning faithfulness alongside token count; never optimize brevity via uncalibrated token-count penalties. |
| **FT-GRPO** (`arXiv:2612.06666`) | `[2026 H2]` | Length-based tie-breaking among correct VLM rollouts collapses accuracy by **`-20.9 pp`** (selecting blind guesses that skip visual verification); visual-attention probe tie-breaking cuts repetition **`-30.7%`** and truncation **`-31.1%`**. | Never pick shortest-char/shortest-turn winners blindly on visual tasks (`Task Success != Trajectory Quality`). |
| **MiniMax-M4** (`arXiv:2612.11484`) | `[2026 H2]` | Implements 5-tier reasoning effort; finds **per-turn length-only RL triggers multi-turn fragmentation hacking** (splitting one thought across 20 tiny tool calls), solved by a **joint total-length + turn-count quantile cap ($C_{\max} < 1$)** saving **`-20%`** tokens cleanly. | Budget constraints on multi-turn agents must couple cumulative tokens *and* turn count. |
| **HDM / CDPO** (`arXiv:2611.16961`), **SkipStop** (`arXiv:2612.25461`), **AES** (`arXiv:2611.11901`), **Conformal Thinking** (`arXiv:2602.03814`), **OPCD** (`arXiv:2602.12275`) | `[2026 H2]` / `[Pre-2026H2]` | Frozen `Qwen3.8-27B` Layer-24 probe achieves `AUROC 0.762` (`-80%` MiniWoB / `-52%` ALFWorld tokens via CDPO); `SkipStop` cuts **`-40%`** tokens across 25 benchmarks via Pinsker KL + survival hazard; `AES` prunes high-entropy suffixes (`-52.9%` length, `+3.8 pp`). | Post-answer redundant verification tails—not core spatial/algebraic derivations—are the safe target for CoT compression. |

### 2.2 The Bounded Visual-Coding Horizon Sweet Spot (`4–6` Visual Inspections vs. Blind 16-Turn Loops)

Across H2 2026 3D, CAD, SVG, and interactive web generation benchmarks, frontier papers converge on **bounded `Write -> Render -> Inspect -> Repair` loops (`4–6` visual renders)** rather than unconstrained 30-turn text-only retries:

- **CodingDINO** (`arXiv:2611.40817` `[2026 H2]`, evaluated on `Qwen3.8-27B`): Capping visual feedback at **`max_renders = 6`** lifts `3DHarnessBench` from **`0.436 -> 0.887`**. Notably, single-pass `CodingDINO-Single` already retains **`85.4%` overall / `97.6%` static-3D performance**, while multi-turn visual inspection specifically unlocks **kinematic/motion fidelity (`0.241 -> 0.371`)**.
- **RA-GRPO** (`arXiv:2612.00307` `[2026 H2]`, on `Qwen3.8-27B`): **`4` pixel-attributed visual-feedback turns outperform `16` blind retry turns** while cutting total token consumption by **`-84.3%`**.
- **Pictor-27B** (`arXiv:2612.02434` `[2026 H2]`): Demonstrates that code-only PR/AST judges suffer **`100%` false-approval error on low-visual-reward renders** (valid syntax producing blank, occluded, or overlapping geometry).
- **VHarness** (`arXiv:2611.17797` `[2026 H2]`): Achieves `4.5×` lower 3D Chamfer distance via multi-view render harnesses at `2–6×` token cost.
- **IterCAD** (`arXiv:2606.13368` `[Pre-2026H2]`, `arXiv:2608.24020` `[2026 H2]`) & **PhyCAD** (`arXiv:2611.09401` `[2026 H2]`): Enforce OpenCASCADE (OCCT) multi-view orthographic *"Look & Loop"* verification plus hierarchical B-rep alignment ($\lambda_L > 2\lambda_w$) rather than `stderr`-only execution checks.
- **WebCatalyst** (`arXiv:2611.05151`), **GVR-Coder** (`arXiv:2607.28073`), **CRAFT** (`arXiv:2611.00076`), **SPLICE** (`arXiv:2611.34777`), and **Hinge** (`arXiv:2612.23859` `[2026 H2]`, cutting `-30.7%` to `-39.1%` redundant actions around `64K` context-compaction boundaries): Confirm that interactive DOM/console + multi-view screenshot verification is necessary and sufficient within `<= 6` renders when paired with structured compaction.

---

## 3. Cluster C3 — `ROPD` Conflation Audit, White-Box OPD Stability, and Sequential vs. Naive Joint RL

### 3.1 Critical Audit: `ROPD` (`arXiv:2605.07396`) Is Online Rubric-RL, NOT Offline SFT Warmstart

Internal pipeline proposals occasionally cite **`ROPD` (*Rubric-based On-Policy Distillation*, `arXiv:2605.07396`, v1 May 2026 / v2 Nov 2026 `[2026 H2]`)** as justification for running cheap offline rubric-filtered SFT in place of white-box On-Policy Distillation (OPD). Reading the actual formulation refutes this conflation:

1. **What `ROPD` Actually Does**: `ROPD` is an **online on-policy RL loop** designed for **black-box API teachers** where token-level teacher logits are unavailable. At each training iteration, `ROPD` samples rollouts from both the black-box teacher and the current student policy, **contrastively induces task-specific textual rubrics** separating teacher from student behaviors (lifting reward-correctness AUC from `0.35 -> 0.90`), scores multiple student rollouts online with an LLM rubric judge, and updates the student via policy gradients (reporting up to `9.6×` rollout efficiency vs. token-logit OPD on tested reasoning suites).
2. **What `ROPD` Does NOT Do**: It is **not** an offline SFT dataset filter, and it is **not** judge-free—it requires continuous online LLM-judge compute per rollout group and remains exposed to rubric Goodharting over prolonged RL horizons. Related black-box contrastive alternatives (**Persistent Negatives** `arXiv:2609.30864`, **CriPO** `arXiv:2607.18082`, **RELAY** `arXiv:2610.17623` `[2026 H2]`) likewise operate as online RL or critique-guided policy updates rather than static SFT mixtures.

### 3.2 White-Box OPD Capabilities, Cross-Tokenizer Bridges, and Collapse Modes

- **Tokenizer & Access Constraints**: Standard white-box OPD (`k1` / `forward_kl_topk` in `verl`) requires **identical tokenizer vocabulary** and open-weight teacher forward passes. Distilling across heterogeneous open-weight tokenizers (e.g., cross-family teacher $\to$ `Qwen` student) requires byte/span projection bridges such as **EasyOPD** (`arXiv:2607.11012` `[2026 H2]`) + **Byte-Pair Matching (BPM)** (`arXiv:2607.22334` `[2026 H2]`, reporting **`+3.7 to +6.6 pts`** over sequence-level KD) or **SimCT** (`arXiv:2605.07711`). Closed-weight APIs cannot run token-logit OPD.
- **2026 H2 OPD Stability Warnings**:
  - **Distillation Dynamics** (`arXiv:2609.35259`): Learning rate and forward-vs-reverse KL divergence choice—not on-policy sampling alone—govern catastrophic forgetting.
  - **Gains & Collapse in OPD** (`arXiv:2610.03185`): Unconstrained reverse-KL OPD triggers implicit teacher reward-hacking and degenerate repetition collapse.
  - **Learning Dynamics of OPD** (`arXiv:2611.08016`): Without SFT format/tool pre-conditioning, OPD enters a *Conversion/Broadcast degeneration loop* on unfamiliar action schemas.
  - **DSD** (`arXiv:2612.26111`), **SCOUT-OPD** (`arXiv:2612.21617`), and **Muted Distillation** (`arXiv:2611.28445` `[2026 H2]`): `DSD` applies sign-stratified Top-40% token selection to stop unbounded negative-tail hijacking; `SCOUT-OPD` modifies only `~0.004%` (`Q2`) high-leverage tokens (`+4.20 pp`); `Muted Distillation` masks student `<think>` blocks from the multi-turn teacher context, cutting teacher prefill tokens by **`> 50%`** without degrading action supervision.

### 3.3 Refutation of Naive Single-Stage Joint `OPD + RLVR + Rubric RL`

A tempting architectural shortcut is summing white-box OPD KL loss, binary deterministic RLVR rewards, and LLM-Judge Rubric-RL scores into **one monolithic single-stage RL loop** across all domains simultaneously. Four landmark H2 2026 studies refute this design:

| Reference | Tag | Quantitative Evidence Against Monolithic Joint RL (Author-Reported) | Validated Multi-Stage / Multi-Expert Architecture |
| :--- | :---: | :--- | :--- |
| **Sequential Beats Joint** (`arXiv:2609.04108`, EMNLP 2026) | `[2026 H2]` | Naive joint `OPD + RLVR` suffers severe token-level gradient sign conflicts (**`~68.9%`** performance) vs. **`~80.6%`** for sequential **OPD-then-RL**. Single-loop fusion works *only* with explicit verifier gating/gradient projection (**OPDVR** `arXiv:2608.24696`, **VOPD** `arXiv:2611.30325`). | Run **SFT $\to$ OPD $\to$ RLVR** sequentially (or gate OPD KL strictly on verifier-failing rollouts). |
| **LMOPD** (`arXiv:2610.02359`) | `[2026 H2]` | Uniform multi-objective reward/teacher mixing on a `30B-A3B` backbone retains only **`~57%`** of top-priority domain gains vs. **`~90%`** under lexicographic / priority-constrained multi-teacher OPD. | Never sum heterogeneous domain rewards with flat scalar weights. |
| **Nemotron 3.5** (`arXiv:2610.38095`) | `[2026 H2]` | Trains domain-specialized RL/SFT teachers first, then merges via **2-Phase Multi-Teacher OPD (MOPD)** using a Stage-2 self-anchor ($\alpha = 0.2$, clipped advantage floor $\widehat{A}_t \ge -0.223$) to prevent regression. | **Parallel domain specialists $\to$ anchored MOPD consolidation**. |
| **MiniMax-M4** (`arXiv:2612.11484`) | `[2026 H2]` | Trains parallel CISPO domain specialists and consolidates them via **Scale-In MOPD** rather than running one giant heterogeneous online RL mixture. | Separate deterministic-verifier RLVR tracks from open-ended Rubric-RL tracks, then consolidate via MOPD. |

Supporting RLVR launch & stability gates from H2 2026 include:
- **Zone of Proximal Development (ZPD) Sampling**: **TMin** (`arXiv:2612.04874`: filtering prompts to `Pass@8 ∈ [1/8, 6/8]` cuts zero-gradient dead groups from `32% -> 10%`), **VGR-Searcher** (`arXiv:2611.35691`), **APEX** (`arXiv:2612.19853`), and **SSR** (`arXiv:2611.00796`, rescuing `74.6%` of `Pass@64 = 0` hard problems via staged sub-goal hints), alongside **Endogenous Forgetting** (`arXiv:2611.35529`);
- **Tool-Integrated / Multi-Turn Credit Assignment**: **GRACE** (`arXiv:2612.02058`), **SeqSC** (`arXiv:2612.02448`), **Step-Level Variance Control** (`arXiv:2612.21267`), **VA-SPO** (`arXiv:2612.14253`), and offline verifier-filtered **VfDPO** (`arXiv:2612.34066`) / **G2D** (`arXiv:2605.21266`).

### 3.4 Cross-Family Rubric RL Anti-Hacking Upgrades

Deploying vanilla single-judge Rubric RL (**RaR** `arXiv:2507.17746`, **Rubicon** `arXiv:2508.12790`, **Rubricon** `arXiv:2610.38220`) without cross-family isolation triggers severe Self-Preference Bias (SPB) and recall bloating:
- **Same-Family SPB**: **SPB Audit** (`arXiv:2604.06996`, `> 50%` false-pass inflation when policy and judge share model family) and **Who Judges Matters** (`arXiv:2609.17857` `[2026 H2]`, `+3.4 to +8.4 pp` same-family score inflation and `55.4%` AB/BA positional flips).
- **FORK** (`arXiv:2610.33512` `[2026 H2]`): Shows vanilla `RaR` encourages verbose "checklist stuffing" (recall bloat) that crashes blind human/external win rates to **`3.1%–7.1%`**; switching to unitized **Precision $\times F_\beta$** scoring restores blind win rates to **`68.0% / 74.1%`**.
- **RuACT** (`arXiv:2611.09597` `[2026 H2]`): Finds **`60.88%`** of static LLM-generated rubric items are inactive (zero variance across rollouts) unless pruned dynamically.
- **RAR²** (`arXiv:2611.39795` `[2026 H2]`): Uses a $K = 5$ Beta-Binomial uncertainty gate on `30B-A3B` to zero out `> 40%` noisy judge comparisons before policy gradient updates.
- **Rubric-as-a-Variable** (`arXiv:2612.22475` `[2026 H2]`): Demonstrates on 240 Chinese WildChat tasks across a **9-judge, 6-family ensemble** that even multi-family panels retain **`~50%` shared error** (`2.12×` co-error rate) when compound multi-clause criteria are bundled (`1.79×` higher MSE than atomic binary predicates). **Rule**: Decompose visual/open-ended rubrics into atomic binary items (`0/1`), enforce cross-family VLM judging, and score with Precision $\times F_\beta$ rather than additive checklist recall.

---

## 4. Cluster C4 — Supervised-Token Mixture Collapse, Long-Horizon Compaction, and MTP Serving Invariants

### 4.1 Row-Count vs. Supervised-Token-Count (`SUP`) Mixture Collapse

- **ZGCM-1.5-27B** (`arXiv:2612.09708` `[2026 H2]`, trained directly on `Qwen3.8-27B`): Audits a `23,996`-row (`1.08B`-token) hybrid agent + general SFT corpus and exposes a critical accounting trap: **`64.0%` General QA rows accounted for only `27.2%` of supervised assistant tokens (`SUP`)** because single-turn General responses (`~1–3K` tokens) are an order of magnitude shorter than multi-turn coding/agent trajectories (`~30–80K` tokens). Budgeting mixtures by row percentage silently starves general reasoning and instruction following, while uncalibrated agent dominance inflates average tool calls per task from **`49.36 -> 129.69`**.
- **Directed Transfer** (`arXiv:2609.39702` `[2026 H2]`): Across `751` controlled post-training runs, directional transfer maps yield **`+14 pp`** over uniform heuristics, and **`24` lightweight diagnostic probes recover `96%`** of full transfer-map predictive power.

### 4.2 Pure Self-Distillation Ceiling vs. Competence-Routed Hybrid Transfer

- **Why Pure On-Policy Self-Distillation Hits a Ceiling on Missing Priors**: **Does Self-Distillation Improve Reasoning?** (`arXiv:2610.18613`), **Thinking Switches** (`arXiv:2611.38946`), **TESD** (`arXiv:2610.38637`), **OG-OPSD** (`arXiv:2610.05070`), and **SR-OPSD** (`arXiv:2608.09745` `[2026 H2]`) show that pure self-distillation sharpens sampling modes already reachable within `Pass@k > 0`, but cannot synthesize missing spatial/API priors where `Pass@64 == 0`.
- **Competence-Routed Hybrid Recipe**: Route tasks with positive student support (`Pass@k > 0`) to native `27B` Rejection Fine-Tuning (RFT / OPSD), while routing `0/k` capability-ceiling tasks (such as complex `Three.js`/shader/CAD synthesis) to cross-family teachers via **CompassOPD** (`arXiv:2609.10154`, `+5.50 pts`), **SimpleOPD** (`arXiv:2608.14277`, **`+21.2 pts`** when masking special termination tokens `</think>` and `<|im_end|>` from cross-family KL spikes), **BSD** (`arXiv:2610.26397`), **ActionOPD** (`arXiv:2610.19820`), or **Distilled RL** (`arXiv:2607.17247`).

### 4.3 Screenshot Windowing & Source-Judged Compaction (`64K–128K`)

- **Active Screenshot Caps**: **Qwen-UI-Agent** (`arXiv:2607.28227`, `> 100`-turn GUI horizons), **Qwen-CUA** (`arXiv:2608.02352` `[2026 H2]`, capping at **`<= 20` active screenshots + blockwise history folding**), and **SATraj-OS** (`arXiv:2609.22178`) prevent visual-token KV/state saturation without truncating global task goals.
- **Compaction Faithfulness & Loss Normalization**:
  - **Source-Judged Compaction (`SJC`, `arXiv:2610.20927` `[2026 H2]`)**: Audits standard agent `/compact` summaries and finds **`67.7%` of summary claims lack verbatim backing** in prior observations; adding source-backed verification lifts post-compaction task continuation from **`13.0% -> 77.8%`**.
  - **CompactionRL** (`arXiv:2607.05378` `[2026 H2]`): Proves per-turn mean token loss normalization penalizes compact turns unfairly (`-6.4 pp` drop), requiring global sequence `1 / |M|` supervised-token normalization.
  - Complementary structured memory mechanisms (**TRACE** `arXiv:2609.10297`, **PACE** `arXiv:2612.07418` [`3%` KV retention], **RECAP** `arXiv:2611.31258`, **WAAC** `arXiv:2611.08865`) reinforce deterministic state checkpoints over free-form lossy prose summaries.

### 4.4 MTP Speculative Decoding & Hybrid-GDN Serving Invariants

| Reference / Upstream Issue | Tag | Verified Mechanism & Failure Mode | Production & Evaluation Guardrail |
| :--- | :---: | :--- | :--- |
| **Bebop** (`arXiv:2606.12370`), **Acceptance-Aware Draft** (`arXiv:2609.24150`), **Soft-MTP** (`arXiv:2610.38331`), **MTP-RL** (ACL 2026) | `[Pre-2026H2]` / `[2026 H2]` | When backbone weights shift during SFT/RL while the native MTP draft head stays frozen (or updates without end-to-end Total Variation alignment), draft acceptance collapses and distribution skew appears under non-exact rejection sampling. | Either co-train/re-align the MTP head on SFT rollouts or run **strict lossless target verification** during benchmark evaluation. |
| **`vllm-project/vllm` `#43559` & `#53912` (`v0.28.0`)** $\to$ Fixed in **PRs `#57128` & `#58368`** | `[2026 H2 Upstream Engine Audit]` | Combining **Prefix Caching (APC) + MTP speculative decoding on hybrid Mamba/GDN models** failed to roll back recurrent GDN state slots on rejected draft tokens, causing **`~20%` benchmark accuracy collapse** and degenerate `!!!!` token loops. | Pin serving engines to releases containing PRs **`#57128` + `#58368`**, or disable `APC + MTP` simultaneous activation on hybrid-GDN nodes until parity-tested. |
| **`vllm-project/vllm` `#53051`** (`GPUModelRunner._is_uniform_decode`) | `[2026 H2 Upstream Engine Audit]` | Omitting `num_prefills == 0` allowed short prefill requests matching `prompt_len == 1 + num_speculative_tokens` to enter `FULL` spec-decode CUDA graphs with `NULL_BLOCK_ID`, silently dropping all GDN recurrent state writes. | Include boundary-length prefill + multi-turn prefix-hit parity tests (`MTP ON` vs. `MTP OFF`, exact greedy match) before any benchmark run. |
| **SGLang `MambaRadixCache`** | `[2026 H2 Upstream Engine Audit]` | Radix prefix caching on hybrid recurrent models requires explicit recurrent-state snapshot branching at cached prefix boundaries, distinct from pure KV-cache paging. | Run a deterministic 32-prompt multi-turn tool+vision parity canary whenever changing serving engine flags (`MTP`, `APC`, `RadixCache`, or `TP` degree). |

---

## 5. Summary Decision Matrix: Literature-Backed Do's vs. Falsified Shortcuts

| Decision Axis | Falsified Shortcut | Evidence-Backed Engineering Standard |
| :--- | :--- | :--- |
| **SFT Mixture Accounting** | Mix datasets by row count (`64%` General rows = `27.2%` SUP tokens in `ZGCM-1.5`). | Budget and ablate strictly in **Supervised-Token (`SUP`)** percentages at target `27B` scale. |
| **Sequential Updates** | Chain sequential domain SFTs (`-23.1%` interference in `2608.03573`). | Rebuild single-stage multi-domain SFT packs from base; reserve sequential staging for **SFT $\to$ OPD $\to$ RL**. |
| **Vision Tower / Aligner** | Unfreeze `aligner` on synthetic 3D/HTML screenshots without million-row natural VL replay. | Enforce **`freeze_vit=True` + `freeze_aligner=True`** (`BlenderFORGE`, `Nemotron 3.5`, `JoMe`). |
| **CoT Length Control** | Scalar RL length penalties or shortest-char BoN selection (`-20.9 pp` VLM accuracy in `FT-GRPO`). | Tiered template `reasoning_effort` (`low/medium/xhigh`) + joint length/turn caps (`MiniMax-M4`) + suffix-only pruning. |
| **Post-SFT RL Architecture** | Single monolithic `OPD + RLVR + Rubric RL` loop (`68.9%` vs. `80.6%` in `Sequential Beats Joint`). | Separate deterministic RLVR from cross-family atomic `Precision * F_beta` Rubric RL (`FORK`, `RAR²`), then merge via anchored MOPD. |
| **Hybrid-GDN Serving** | Toggle `MTP + Prefix Caching` across benchmark runs without rollback fixes (`#57128/#58368`). | Freeze serving config during SFT ablations and pass `MTP ON vs. OFF` recurrent-state parity canaries first. |
