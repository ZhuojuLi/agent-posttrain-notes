# 01 · Sparse Skill-OPE (`GHOST`), Judge Counterfactual Failure Autopsy, Post-Train Protocol Risks & the `32K → 128K` Thinking-Budget Wall

> **Snapshot Date**: `2026-12-26` · **Navigation**: [← Folder Summary (`README.md`)](README.md) · [Track 03 Index](../README.md)  
> **Epistemic Discipline**: Sections §1–§2 and §4 report verified measurements from completed runs (`Wave 1A` `Qwen3-32B`, `Wave 1B` `gemma-4-12B-it` offline/CF-sim, and frozen `Hard-336` evaluation ledgers); `Wave 2` critic ablations (`c1–c10`) were mid-training at snapshot time (`UNKNOWN` final metrics); Section §3 is a **static pre-launch protocol & source-code audit** of an unexecuted post-training suite (`0` GPU runs claimed). Raw run files are marked `*(raw run artifact retained locally)*`.

---

## 1. Sparse Off-Policy Evaluation on Agent Skill Diffs (`GHOST`)

### 1.1 Problem Formulation & Pre-Cohort Candidate Freezing

When an agent maintains a library of procedural skill files (`SKILL.md`), iterative experience refinement proposes localized text patches (`≤ 4` atomic hunks per candidate). Running full multi-seed live sandbox benchmarks on dozens of candidate patches is prohibitively expensive, yet naive dense trajectory importance sampling suffers exponential variance explosion across multi-turn episodes.

**`GHOST`** models localized skill edits as **sparse policy interventions** over a shared logged behavior cohort:
- **Pre-Cohort SHA-256 Candidate Freeze**: Before collecting the shared evaluation cohort (`20` skill clusters × `3` seeds = `60` proposal attempts), `ProposalContext` exposes *only* `(cluster_id, current_skill, same_family_history, compacted_t1_trajectory, verifier_feedback, source_record_hashes)` (zero access to downstream roles `T2–T6` or candidate scores). Every valid `update` patch is text-normalized, sorted by SHA-256 into immutable IDs `candidate-000..N`, and deduplicated.
- **8-Line Trigger-Header Isolation**: Whenever an existing `SKILL.md` declares `triggers:` or `keywords:` in its first 250 characters, the proposer is instructed to preserve lines `1–8` verbatim unless explicitly modifying retrieval timing—cleanly decoupling **content edits** from **retrieval-trigger drift**.

### 1.2 Sparse Sequential Doubly Robust Estimator & 8 Fail-Closed Preconditions

Along a logged trajectory under behavior policy $\pi_b$ with target candidate policy $\pi_{\text{cand}}$, at any step $t$ where the modified skill was **not** retrieved (`retrieval_events[t] == False`), $\pi_{\text{cand}}(a_t \mid s_t) \equiv \pi_b(a_t \mid s_t)$ identically, so its local importance ratio is exactly $1$ and cancels out of the product. `GHOST` accumulates log-ratios **strictly on active retrieval steps** over complete serialized actions (`action_token_cap = 1024`, including termination tokens), clips cumulative weights at $c = 10$ ($\min(10, \exp(\sum_{t \in \mathcal{R}} \Delta \log \pi_t))$), and combines `replay_samples = 4` target draws with a group-cross-fitted return-to-go Critic $\hat{V}(s_t)$.

Crucially, **whenever offline assumptions fail, the estimator refuses to output a pseudo-precise score** and returns `protocol_status = "route_online"` (routing into a fixed-order online queue capped at `online_allowance = 16`):

| Protocol Precondition | Failure Code (`route_online`) | What It Guards Against |
|---|---|---|
| `support_ok` | `support_violation` | Out-of-support candidate actions where behavior logprobs underflow |
| `retrieval_stable` | `retrieval_drift` | Candidate patch altering *when* a skill is retrieved (breaking shared-state support) |
| `mask_match` | `mask_mismatch` | Runtime action/template mask divergence |
| `off_retrieval_policy_equal` | `off_retrieval_policy_mismatch` | Non-retrieved steps inadvertently altered by global prompt leakage |
| `exact_repeat_match` | `exact_repeat_mismatch` | Batch-invariance / replay cache mismatch on shared cohort |
| `natural_terminal` | `administrative_truncation` | Timeout or administrative step-cap truncation masquerading as terminal return |
| Finite likelihood & value | `missing_retrieval_quantity` / `nonfinite_*` | Missing or `NaN`/`Inf` behavior/target logprobs or critic predictions |
| Float64 ratio safety | `importance_ratio_overflow` | Cumulative log-ratio exceeding safe floating-point bounds |

### 1.3 `strict_acl` 8-Gate Empirical Screen + Grouped-Bootstrap LCB

Surviving offline candidates must pass all 8 fail-closed `strict_acl` diagnostics before ranking by the **5th-percentile Lower Confidence Bound (LCB)** of a 10,000-draw shared-index grouped bootstrap:
1. **`ratio_cutoff`** (validation 95th percentile of `max_t |log(p_target / p_behavior)|`, log-scale): `15.856` (`SkillEvol`), `24.845` (`AppWorld`), `10.435` (`SWE-rebench`);
2. **Touched-only `ess_fraction_floor >= 0.25`**: Computes $\text{ESS}/N$ **exclusively over `touched` trajectories**, preventing untouched weight-$1$ trajectories from artificially inflating ESS;
3. **`min_prefix_ess_fraction >= 0.25`**: Blocks late-horizon weight collapse hidden by episode averages;
4. **`min_touched_trajectories >= 16`**: Rejects small-touch-count high-variance candidates;
5. **`mean_weight ∈ [0.5, 2.0]`** on touched trajectories (blocks systematic underflow or blow-up);
6. **`max_clip_rate <= 0.15`** hitting the $c=10$ weight cap;
7. **`drift_tolerance == 0.0`** (zero retrieval-trigger drift);
8. **Strict finite check** (`NaN`/`Inf` rejected fail-closed).

### 1.4 Cross-Fitted Return-to-Go Critic & the `C-4` Future-Horizon Leakage Fix

Rather than prompting an LLM judge for heuristic scores, the Critic fine-tunes `Qwen3-4B-Instruct-2507` (`FP32` master LoRA `r=32, α=64` across `q,k,v,o,gate,up,down` + bounded scalar head `qmax * tanh(raw)` reading the final non-pad token) on **undiscounted return-to-go** $G_t = \sum_{k \ge t} r_k$ under **trajectory-balanced MSE** ($w_t = 1 / H_i$, normalized by exact window weight sum $\sum w_t$ so 100-step trajectories do not drown out 2-step trajectories):

- **The `C-4` Realized-Horizon Leakage Bug & Fix**: An early critic serialization header wrote `STEP {t} OF {H_i}` where $H_i$ was the episode's **actual realized total length**. Because $H_i$ is unknown at step $t$ and correlates strongly with early failure vs. full execution, feeding $H_i$ leaked future outcome information and broke Doubly Robust unbiasedness! The corrected serialization exposes only the fixed protocol constant `MAX {max_horizon}` (`REMAINING_BUDGET {max_horizon - t}`), reserves full token budget for the tail anchor (`PREDICT_UNDISCOUNTED_REMAINING_RETURN`) and `COMPLETE_ACTION` (`1,024` tokens), and left-truncates older `HISTORY`.
- **Salted Rank-Modulo 5-Fold Group Cross-Fitting**: Grouping by `group_id` (task family / repository) with zero train–predict group overlap (`label_based_early_stopping = False`). Sorting unique salted group SHA-256 digests and assigning `rank % 5` eliminated a raw hash-modulo skew (`{0:1, 1:3, 2:3, 3:16, 4:7}` across 30 SkillEvol groups) so fold sizes differ by `≤ 1`.
- **Paper Config vs. Executed Manifest Disclosure**: Frozen `submission_protocol.json` declared `lr=2e-5, eff_bs=64, action_temp=0.7`, whereas the executed Wave 1A/1B `training_manifest.json` ran `lr=1e-4, eff_bs=32 (micro_bs=2 × accum=16), max_length=6144, epochs=2` and policy `temperature=1.0` (`330 / 270 / 127` logged cohort episodes on `SkillEvol / AppWorld / SWE-rebench`). A 10-arm critic ablation suite (`c1–c10`, including intentional negative controls `c7_unweighted`, `c9_leaky_horizon`, and `c10_in_sample_leaky`) was mid-training at snapshot time and is recorded as `UNKNOWN` pending completion.

---

## 2. Empirical Autopsy: Why LLM Judges & Counterfactual Simulators Fail on Skill Selection

### 2.1 Offline Ranking (Spearman $\rho$ / MAE) Across Three Benchmarks

Evaluated on the common offline-scorable candidate sets (`Wave 1A`: `Qwen3-32B`; `Wave 1B`: `gemma-4-12B-it` with `VLLM_BATCH_INVARIANT=1`):

| Offline Evaluator | `SkillEvol` (`n=40`, W1A) $\rho$ / MAE | `AppWorld` (`n=40`, W1A) $\rho$ / MAE | `SWE-rebench` (`n=25`, W1A) $\rho$ / MAE | `SkillEvol` (`n=43`, W1B) $\rho$ / MAE |
|---|---|---|---|---|
| **LLM Text Pointwise (`judge_text_pointwise`)** | **`-0.110`** / `0.9309` | **`-0.034`** / `1.2073` | `+0.027` / `1.4188` | **`-0.110`** / `1.0555` |
| **LLM Text Pairwise (`judge_text_pairwise`)** | **`-0.289`** / `0.5058` | **`-0.127`** / `0.5074` | `+0.359` / `0.5000` | **`-0.134`** / `0.5304` |
| **LLM Trajectory Pointwise (`judge_traj_pointwise`)** | `+0.034` / `1.6509` | `+0.160` / `2.7909` | `+0.465` / `2.3068` | **`-0.080`** / `1.9878` |
| **LLM Trajectory Pairwise (`judge_traj_pairwise`)** | **`-0.098`** / `0.5023` | `+0.013` / `0.5075` | `+0.273` / `0.4893` | **`-0.186`** / `0.5265` |
| **LLM Counterfactual Sim (`gpt-6.2-sol` `cf_sim`, `common_all`)** | `+0.139` / `0.0042` | `+0.149` / `0.0500` | — | **`-0.230`** *(admitted `n=7`: **`-0.282`**)* |
| Pure Critic Direct Method (`pure_critic_dm`) | `+0.163` / `0.0026` | **`-0.171`** / `0.0066` | `+0.154` / `0.0035` | **`-0.306`** / `0.0030` |
| Naive One-Step Replay | `+0.198` / `0.0049` | `+0.327` / `0.0070` | `+0.183` / `0.0025` | `+0.068` / `0.0029` |
| Unscreened Sequential / Sparse DR | `-0.013` / `0.0066` | `+0.083` / `0.0143` | `+0.120` / `0.0232` | `+0.117` / `0.0066` |
| **`GHOST` Sparse DR (`strict_acl` Admitted Subset)** | `+0.271` (`n=15`) / `0.0089` | **`+0.647` (`n=9`)** / `0.0112` | `NaN` (`n=4`) / `0.0045` | **`+0.775` (`n=7`)** / `0.0067` |

**Three Forensic Lessons from Table 2.1**:
1. **Why 0-GPU LLM Counterfactual Simulation (`cf_sim`) Anti-Correlates (`-0.230 / -0.282`)**: Source-code inspection of `score_llm_cf_simulator.py` shows each candidate was judged on at most `8` evenly spaced touched trajectories, truncating task history to `900` chars, showing only the first `12` actions truncated to `260` chars each, capping the skill diff at `3,500` chars, and querying `gpt-6.2-sol` at `reasoning_effort="low"` for a scalar `cf_return ∈ [0,1]`. Without executing tools or observing state branching, reading truncated excerpts cannot predict how a wording tweak perturbs stochastic multi-turn policies.
2. **Low MAE $\neq$ Ranking Ability**: `pure_critic_dm` achieves the lowest MAE (`0.0026–0.0030`) simply by predicting near-zero constants when true candidate effects cluster near `0 ± 0.01`, yet its ranking correlation collapses to `-0.171` and `-0.306`.
3. **Screening Is the Signal**: Unscreened DR fails across the noisy 40-candidate pool (`-0.013` to `+0.117`); enforcing the 8 `strict_acl` support/ESS gates isolates the subset where importance weighting is statistically valid (`ρ = 0.647` on AppWorld, `0.775` on Wave 1B SkillEvol; `0.811` with switch-DR).

### 2.2 Held-Out Generalization, Split-Half Noise Floors & Exact Zero-Trigger Ties

- **Split-Half Label Noise Matches Typical Effect Sizes**: Splitting 4 evaluation seeds in half yielded empirical `split_half_mae` of **`0.69 pp`** (`SkillEvol` W1A; `0.50 pp` W1B), **`1.23 pp`** (`AppWorld`), and **`0.25 pp`** (`SWE-rebench`, where baseline is `1/155 = 0.65%`). Sub-`0.5 pp` differences without paired trigger reuse are indistinguishable from sampling noise.
- **Dev-Oracle `-0.15 pp` Drop & 6-Decimal Zero-Trigger Ties**: On `AppWorld` held-out (`840` episodes/workspace, exact untouched-trajectory reuse `max_diff = 0.0`), `full_rollout_oracle_dev`, `ghost_hybrid_mid`, and `ghost_hybrid_v2_mid` all selected `candidate-018` (**`+1.07 pp`**, `0.08214 → 0.09286`), while `judge_text_pointwise` (`-0.36 pp`) and `pure_critic_dm` (`-0.60 pp`) regressed. Yet on `SkillEvol` held-out (`test_T4_T5_T6`: implicit Context-Shift, Adversarial, and Multi-Skill Composition roles), **even `full_rollout_oracle_dev` (`candidate-032`) regressed `-0.15 pp`** (`0.226234 → 0.224717`), and **4 candidates (`002, 013, 019, 045`) scored `0.226234` to 6 decimal places**—because edits tuned on explicit practice tasks (`T1–T3`) failed to trigger or altered zero actions under implicit deployment prompts! *(Note: `__raw_trajectory_rag__`, retrieving raw trajectories without skill compression, reached `+3.93 pp` on AppWorld [`0.12143`] vs. `-0.27 pp` on SkillEvol.)*

### 2.3 Patch Taxonomy Autopsy: Why `edge_case_guard` Rule-Stacking Collapses ESS

| Edit Category | Benchmark (`W1A`) | Candidates | ESS Survival (`ESS/N >= 0.25`) | Median `max|log(p_new/p_old)|` | Mean Word-Change Fraction |
|---|---|---:|---:|---:|---:|
| **`concise_refactor`** *(tightening & deduplicating phrasing)* | `SkillEvol` / `SWE` / `AppWorld` | `16 / 11 / 6` | **`87.5% / 81.8% / 66.7%`** | `5.26 / 5.36 / 3.69` | `2.1% / 15.4% / 5.3%` |
| **`edge_case_guard`** *(appending "verify permissions/bounds before X")* | `SkillEvol` / `AppWorld` / `SWE` | `14 / 25 / 14` | **`64.3% / 48.0% / 28.6%`** *(lowest!)* | `7.24 / 5.43 / 4.39` *(W1B: `8.14` vs `2.85`)* | `3.4% / 13.9% / 16.1%` |
| **`retrieval_trigger`** / **`tool_workflow`** | `SkillEvol` (`AppWorld`) | `3 (7)` / `7` | **`100%` (`85.7%`) / `100%`** | `6.46 (14.05)` / `7.72` | `7.9% (17.0%)` / `3.8%` |

Inspection of raw diffs (e.g., appending *"and permissions before sending messages or accessing data"*) reveals why well-intentioned `edge_case_guard` rules backfire: unconditional cautionary clauses tax **every normal non-edge state** with extra verification steps, inflating $|\log(p_{\text{new}}/p_{\text{old}})|$, collapsing ESS below `0.25`, and yielding `0.0` net online gain.

---

## 3. Static Protocol & Code Risk Audit for Parametric Skill Internalization (`RFT / DPO / Skill-SD`)

> **Status**: Pre-launch static source audit of `run_wave5_posttrain.py` (`929` lines; `0` GPU runs executed at snapshot time).

### 3.1 Strong Protocol Design Principles Worth Reusing

1. **Exact Cohort Data Parity**: Trains parametric adapters (`LoRA r=32, α=64`) *exclusively* on the learning-phase cohort (`proposal_episodes + current_policy_episodes`), barring the much larger `dev_oracle_bank` (`2,496` SWE episodes vs. `127` cohort episodes) to prevent unequal-data strawman comparisons against non-parametric skill selection.
2. **Runtime Token-ID Passthrough (TITO) & Assistant-Only `-100` Masking**: Consumes logged `complete_action_token_ids` directly (`labels = [-100]*len(prompt) + action_ids[:1024]`, left-truncating prompt within `4,096` tokens) rather than decode-reencode round-trips, paired with `VLLM_BATCH_INVARIANT=1` evaluation and cross-domain forgetting tests (`AppWorld`-trained adapter evaluated on `SkillEvol`).
3. **Three Parametric Objectives**:
   - **`LoRA-RFT`**: Step-level SFT over passing episodes (`total_return > 0`), sweeping `lr ∈ {2e-5, 5e-5}` on a deterministic `group_id` validation split;
   - **Same-Task Earliest-Divergence `DPO`**: Pairs `win` (`return > 0`) vs. `lose` (`return <= 0`) within the **same `task_id`** at the **first step sharing an identical prompt string where `action_ids` diverge** (`beta=0.1` + `0.1 * nll_chosen` per-token anchor);
   - **`Skill-SD` (Skill-Conditioned Self-Distillation, `arXiv:2604.10674`)**: Uses the frozen base model (`disable_adapter()`) conditioned on the evolved-skill `teacher_prompt` to supervise the LoRA student on the baseline `student_prompt` via Top-64 symmetric JSD (`+ 0.25 * CE` on passing episodes only; pure JSD on failing episodes so failed actions are never hard-imitated via NLL).

### 3.2 Six Structural Implementation Pitfalls Identified Before GPU Launch

| # | Code-Level Pitfall Found in Static Audit | Failure Mechanism & Consequence | Required Fix Before Running |
|---|---|---|---|
| **1** | **`< 6` `group_id`s silently fall back to training loss for LR selection** (`val_groups = set(groups[::6]) if len(groups) >= 6 else set()`, `train_rows = [...] or data`) | When narrow slices have `< 6` task groups, `val_losses` is empty and `mean_val_loss` silently equals `mean_train_loss`, systematically selecting higher overfitting LRs (`5e-5`). | Require `len(val_groups) >= 2` or abort LR sweep fail-closed with an explicit reason code. |
| **2** | **Unnormalized single-step sequence logprob sum in `DPO`** (`_seq_logprob` sums up to `1,024` action tokens while `0.1 * nll_c` normalizes by length) | At earliest-divergence steps where `chosen` and `rejected` differ 3–5× in token count, longer `rejected` actions yield much more negative `pi_r`, creating systematic brevity bias. | Normalize DPO log-ratios by action length or filter pairs exceeding a length-ratio bound. |
| **3** | **Top-64 renormalized conditional JSD ignores outside-Top-64 probability mass** | Applying `softmax` independently over teacher Top-64 and student gathered Top-64 forces $\sum_{k=1}^{64} q_s(v_k) = 1$, leaving student probability mass placed outside teacher Top-64 unconstrained. | Append an explicit `1 - Σ_{top64} p` residual bucket (`BPM`-style mass conservation) in the KL/JSD computation. |
| **4** | **Silent `[-n_act:]` tail slicing in `Skill-SD` without span-length equality assertion** (`n_act = min(s_act.size(0), t_top_idx.size(0))`) | Re-tokenizing `teacher_prompt` after `SKILL.md` substitution can merge a boundary token with the action prefix, shifting `s_act` vs. `t_top_idx` by 1–2 tokens without raising an error! | Assert `s_act.size(0) == t_top_idx.size(0)` and slice exact token spans from `labels != -100` indices. |
| **5** | **Unverified `unwrap_model(m).disable_adapter()` inside FSDP `FULL_SHARD`** | Context-manager adapter toggling across sharded PEFT wrappers can deadlock or skip FSDP parameter all-gathers unless verified in a 2-GPU dry run. | Run a 1-step 2-GPU FSDP parity check verifying `ref_logits == standalone_base_logits`. |
| **6** | **Undocumented `skill_sd_plus_ghost` double-conditioning & silent `< 8`-pair DPO skip** | Re-mounting the evolved skill text onto a model already distilled to internalize that same skill confounds additive vs. redundant effects; `< 8` DPO pairs skip silently without a `skipped_reasons` ledger entry. | Separate `skill_sd_unchanged` (primary internalization arm) from `plus_ghost`, and log explicit skip receipts. |

---

## 4. The Hard-Benchmark Thinking-Budget Wall (`Hard-336`) & Benchmark Construction Guardrails

### 4.1 `Hard-336`: `87.4%` Truncation at `32K` vs. `+27.68 pp` Unlock at `128K`

On the frozen **`Hard-336`** benchmark (`K` deterministic science/math `105` + `M` rendered multimodal `120` + `C` long-derivation compute `111`, tool-free `max_tokens = 32,768` primary protocol; 95% CI half-width `±5.3 pp` overall), raw `32K` scores initially suggested a catastrophic capability gap on `Hard-C`:

| Model (Tool-Free `32K` Primary Protocol) | `Hard-K` (`/105`) | `Hard-M` (`/120`) | `Hard-C` (`/111`) | `Hard-C` Output Truncations | `Hard-C` Natural-Stop Accuracy | Share of `Hard-C` Losses Due to Truncation |
|---|---:|---:|---:|---:|---:|---:|
| **`qwen-flash-next` (`xhigh` default)** | `49/105` | **`91/120`** | **`9/111 (8.1%)`** | **`97/111 (87.4%)`** | **`9/14 (64.3%)`** | **`97/102 (95.1%)`** |
| **External Frontier Reference M1 (Proprietary Reasoning Model)** | `70/105` | `86/120` | **`79/111 (71.2%)`** | `0/111 (0.0%)` | `79/111 (71.2%)` | `0.0%` |
| **External Frontier Reference M2 (Cross-Family Open-Weight Flash)** | `68/105` | `N/A` | **`83/111 (74.8%)`** | `2/111 (1.8%)` | `83/109 (76.1%)` | `7.1%` |

To eliminate selection bias in the `9/14` natural-stop subset, **every truncated item was re-run at `64K` and `128K` output budgets under a strictly locked `336`-item denominator** (`0` unreturned receipts):

| Suite & Fixed Denominator | Model | `32K` Baseline | `64K` (`141/141` returned, `+67` rescued) | `128K` (`45/45` still-truncated returned, `+26` rescued) | `32K → 128K` Net Lift |
|---|---|---:|---:|---:|---:|
| **`Hard-336` Full Suite (`N=336`)** | `qwen-flash-next` | **`149/336 (44.35%)`** | **`216/336 (64.29%)`** *(45 still truncated)* | **`242/336 (72.02%)`** *(only 4 truncated)* | **`+27.68 pp`** *(surpasses Reference M1 `32K` `235/336 = 69.94%`!)* |
| **Public Anchor v5 (`N=259`)** | `qwen-flash-next` | `198/259 (76.45%)` | `218/259 (84.17%)` *(`48/48` returned)* | **`226/259 (87.26%)`** *(`18/18` returned)* | **`+10.81 pp`** |

### 4.2 Unified Two-Gear Thinking Policy (Synthesizing `template-v2` + `Hard-336`)

Combining [Track 01 `chat_template_v2`](../../01-trajectory-refinery-and-nll/cot-length-template-and-dual-freeze-sft-20261225/README.md) with `Hard-336` resolves the false dichotomy between "compress CoT everywhere" and "think forever":
1. **Gear 1 — Default Unprompted `medium` (or Conditional `toollow`) for Routine General & Multi-Turn Tool Execution**: Prevents `xhigh` overthinking on routine prompts (`-25.8%` output tokens, `-19%` latency, `+6.0%` General net win rate) and teaches clean in-budget closure under `4.5K–8K` ceilings via randomized-budget on-policy SFT.
2. **Gear 2 — Explicit `xhigh` Paired with `>= 64K–128K` Output Budget for Frontier Hard Reasoning**: Never slash `max_tokens` globally to fake shorter reasoning; preserve `xhigh` deep reasoning in `40%` supervised-token SFT replay and provision `>= 64K–128K` serving budgets on genuine long-derivation tasks, always logging **`length` truncations in a separate column from `wrong` reasoning errors**.

### 4.3 Four Benchmark-Construction & Evaluation Integrity Guardrails from `Hard-336`

1. **Family-Level Multi-Round Reject-and-Rewrite + `controls_pass`**: Candidate tasks are generated in 10-item `family` batches (`round 1 → round 2 → ...`); families that are trivially saturated (`8–10/10` solved), trigger abnormal `length` spikes, or fail deterministic perturbation negative controls (`controls_pass = 10/10` required on `Hard-C`) are returned for full specification rewrite rather than cherry-picked by post-hoc filtering.
2. **Cross-Family Image-Masking Causal Control (`+45.00 pp`, Exact McNemar `p = 0.02246`)**: Because screening visual necessity (`orig = correct ∧ masked = wrong`) with a single model family risks family-specific prior shortcuts, an independent 20-pair cross-family image-masking audit verified `15/20` original-image accuracy vs. `6/20` masked-image accuracy (`both_pass = 4`, `orig_only = 11`, `masked_only = 2`, `both_fail = 3`; net **`+45.00 pp`**, two-sided exact McNemar $p = 2 \sum_{k=11}^{13} \binom{13}{k} / 2^{13} = \mathbf{0.02246}$).
3. **Public Retraction of Cache-Reused Pseudo-Controls**: When an earlier masked-image batch accidentally hit cached responses from unmasked requests, the old masked scores and paired deltas were **explicitly retracted in the report** and re-executed with `20/20` verified independent request receipts—a mandatory guardrail whenever running ablation or no-image negative controls.
