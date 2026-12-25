# Critical Absorption of 11 Foundation-Model Post-Training Principles for Long-Horizon Visual & Code Agents

> **Purpose & Epistemic Scope**: Classic foundation-model post-training playbooks (distilled primarily from single-turn math/code/chat SFT and RLVR) codify 11 high-leverage engineering principles. While their philosophical core holds, **blindly transferring single-turn text/code heuristics onto a `27B` Hybrid-GDN + ViT multi-turn visual/3D/code agent (`64K–128K` context, 20-tool OCI sandbox)** caused concrete local regressions. This document evaluates all 11 principles side-by-side: **what holds universally**, **where naive transfer backfires**, and **the verified target-scale engineering rule**.

---

## Quick-Reference Absorption Matrix

| # | Foundation-Model Principle | What Holds Universally | Where Blind Transfer Backfires on Visual/Long-Horizon Agents | Verified Target-Scale Engineering Rule |
| :-: | :--- | :--- | :--- | :--- |
| **P1** | Eval before data; multi-seed small evals + regression guards | Never scale data blindly without frozen regression pillars and multi-seed variance tracking. | **Small-model (`1.5B–7B`) proxy ablations fail to predict `27B` Hybrid-GDN + ViT `Write->Render->Inspect` phase transitions**; harvesting raw live evaluation queries violates benchmark decontamination. | Run **direct `27B` 3-slot parallel Surgical LoRA (`~3.9h`, `25.0M` iso-SUP)** on a decontaminated wish-style suite (`k=2..3` seeds) + 3 frozen regression pillars. |
| **P2** | Programmatic verification over LLM judging | Deterministic verifiers (`--selftest 100%`, `FAR < 1%`) are mandatory for math, code assertions, JSON schemas, and file invariants. | **`det_ok=True` is severely incomplete for 3D/HTML/CAD/Video**: valid DOM/mesh scripts still render low-poly blocks, white-out exposure, occluded cameras, or inverted physics vectors. | Split by modality: **1-tier deterministic** for text/code/schema vs. **3-tier (`L1` deterministic floor + `L2` cross-family VLM atomic rubrics + `L3` frozen blind GSB)** for visual-code. |
| **P3** | Diversity from structured seed spaces, not high temperature | High sampling temperature produces lexical noise, not structural coverage; seed diversity must be engineered upstream. | Unconstrained LLM seed brainstorming clusters around repetitive toy templates (e.g., generic bouncing spheres or boilerplate dashboards). | Enforce an explicit **`Domain × ToolStack × Tier (T1/T2/T3)` quota matrix** (`Three.js / Canvas / bpy / manifold3d / CadQuery / ffmpeg`) blending real geometry specs with organic scenarios. |
| **P4** | Difficulty & ZPD management (drop `0/k` and `k/k`) | RLVR requires non-zero within-group reward variance (`Pass@k ∈ [1/k, (k-1)/k]`). | **Dropping all `0/k` student tasks during SFT permanently locks in the student's prior ceiling** on high-craft 3D/CAD; worse, `43.5%–70.6%` of apparent `0/k` pools in prior audits were actually `32K` truncations or sandbox faults! | Separate SFT expansion (`20% T1 / 50% T2 / 30% T3`) from RL ZPD filtering, and emit **`zero_pass_triage.json`** separating **infra faults** (fix sandbox) from **capability ceilings** (route to strong teacher). |
| **P5** | Mandatory deduplication & decontamination | Exact n-gram benchmark decontamination (`PASS_CLEAN`) is an immutable admission floor. | **Exact 13-gram matching misses near-paraphrase seed crowding** (`4.20×` / `×4` task oversampling across waves) and **`PASS_CLEAN != label correctness`** (`66.7%` uncontested GT in an audited `PASS_CLEAN` pool). | Combine 13-gram benchmark decontamination with **5-gram MinHash-LSH (`Jaccard >= 0.65`) / Embedding seed dedup** and enforce **`max_exposures_per_unique_task == 1`** across merged waves. |
| **P6** | Agent data = building reusable executable environments | Versioned OCI tool sandboxes + executable verifiers are the compounding capital asset of agent post-training. | **Jumping straight into online RL inside the sandbox at `13%–16%` base pass rate failed `0 / 3` times locally** (`-3.33%` to `-14.17 pp` via format/budget collapse). | Monetize environments in **two ordered stages**: Stage A verified multi-turn SFT (+ BoN) until pass rate crosses **`>= 50%–60%`**, then Stage B short-horizon (`<= 64K`) Repair-RL / RLVR on the same containers. |
| **P7** | Task success $\neq$ trajectory quality | Passing final verification does not make a noisy, looping, or lucky trajectory safe for SFT supervision. | **Selecting shortest-turn / shortest-char passing rollouts picks `<3,500`-char minimalist stubs or blind guesses (`3/36` KEEP)**; masking entire recovery chains erases self-repair skills. | Reject shortest-length winner selection; **mask ONLY the error-initiating action turn (`loss=False`) while keeping diagnostic & recovery `Edit` turns `loss=True`**, and reject `hard_spin` thrashing loops in BoN. |
| **P8** | Byte-exact train–deploy harness alignment | System prompts, tool schemas, observation formatting, and compaction boundaries must match deployment byte-for-byte. | **Context distillation (`guided` teacher $\to$ `bare` student prompt stripping) leaked `+246` bytes into `user[0]` and left `21.2%` (`11/52` vs. `0/64` control) dangling causal `<think>` citations**. | Assert `0`-byte prompt/schema diffs against production harness *and* scan/mask (`loss=False`) or reject `<think>` turns referencing stripped guidance clauses. |
| **P9** | Mixture ratio dominates single-dataset tweaks | Cross-domain mixture balance outweighs micro-tuning any single sub-dataset. | **Row-count mixture ratios collapse on hybrid single-turn + long-agent corpora** (`64.0%` General rows = `27.2%` supervised tokens), starving general reasoning and abstention. | Specify and ablate mixtures strictly in **Supervised-Token (`SUP`)** space (`35% / 45% / 55%` visual-code SUP against a frozen Non-3D SUP anchor) at target `27B` scale. |
| **P10** | End-to-end provenance & retention-funnel telemetry | Every sample needs cryptographic lineage from raw seed to training tensor, with stage-wise yield accounting. | Stuffing metadata fields into training JSONL breaks strict schema readers (`4`-key leak), while mutable shared directories corrupt funnel denominators. | Enforce **strict 3-key training JSONL (`uuid/messages/tools`)** paired with **immutable append-only sidecar ledgers** tracking `Seed -> Rollout -> L1 -> L2 -> BoN -> Tensor` conversion. |
| **P11** | Blend organic & synthetic data + human raw-trace reading | Automated metrics always harbor blind spots; mixing organic distributions and reading raw traces is irreplaceable. | Relying on `100%` automated hygiene pass rates (`70/70` schema-clean) missed `99.01%` `think_sup_ratio` rumination loops and `165/172` unmasked error turns. | Mandate a **`50` single-turn + `20` multi-turn stratified closed-book raw-trace audit** on every release pack before `APPROVE_TRAIN`. |

---

## Deep-Dive Engineering Specifications on the Four Highest-Leverage Adaptations

### 1. Direct Target-Scale (`27B`) 3-Slot Parallel Surgical LoRA vs. Small-Model Proxy Extrapolation (Principles 1 & 9)

Small proxy models (`1.5B–7B` dense) lack both the perceptual fidelity and the `64K` recurrent-attention state dynamics required to execute multi-turn `Write -> Headless Render -> Visual Read -> Surgical Edit` workflows. Mixture ratios tuned on small proxies fail to transfer to a `27B` Hybrid-GDN + ViT backbone.

Instead of running cheap-but-unpredictive small proxies or waiting days for sequential Full-SFT sweeps, run **direct target-scale (`27B`) iso-SUP Surgical LoRA ablations in parallel**:
- **Hardware & Packing Geometry**: Partition `6 × 80GB` GPUs into **`3` parallel 2-GPU slots (`SP=2`, `64K` sequence packing, `freeze_vit=True, freeze_aligner=True`)**, fixing total supervised tokens at **`25.0M` iso-SUP** across three visual-code mixture ratios (`35% / 45% / 55%` visual-code SUP blended against a frozen `13.74M`-SUP General/VL/Tool anchor). All three arms complete simultaneously in **`~3.9` hours** `*(raw run artifact retained locally)*`.
- **Promotion Rule**: Use the 3-slot `27B` Surgical LoRA sweep to lock the winning `SUP` mixture ratio and catch per-pillar regressions (General QA, natural-image VL, tool-memory, and abstention), then promote the winning manifest to a clean single-stage `128K` Full-SFT outer-loop checkpoint.

---

### 2. Automated `0/k` Failure Triage: Separating Sandbox Faults from Model-Prior Ceilings (Principles 2, 4 & 6)

In single-turn math RLVR, `0/k` prompts are routinely discarded as unsolvable or mislabeled. In containerized visual-code synthesis, discarding `0/k` tasks unexamined causes two symmetric disasters:
1. **Hiding broken infrastructure**: Historical audits of apparent all-wrong (`0/k`) agent batches revealed that **`43.5%–70.6%` of zero-score tasks were caused by `32K` thinking-budget truncations, missing container packages, headless WebGL/Xvfb timeouts, or transient proxy drops** (see also [`ghost-skill-ope-judge-autopsy-and-hard-budget-20261226`](../../03-post-sft-rl-and-verifiers/ghost-skill-ope-judge-autopsy-and-hard-budget-20261226/README.md)).
2. **Capping SFT at the student's existing prior**: When the student genuinely scores `0/4` under an adequate `128K` budget with `det_ok=True` (clean execution, valid renders, zero infra errors) but fails `L2` visual craft rubrics (e.g., flat lighting, missing kinematic constraints, or broken architectural proportions), that task represents the exact **capability gap SFT is meant to close** via cross-family teacher distillation.

Every rollout wave must emit an automated `zero_pass_triage.json` partitioning `0/k` tasks into three deterministic routing buckets:

| `0/k` Triage Bucket | Diagnostic Signature | Automated Routing Action |
| :--- | :--- | :--- |
| **`INFRA_OR_BUDGET_FAULT`** | `timed_out`, `oom`, `http_5xx`, `ModuleNotFoundError`, `Xvfb/WebGL init error`, or `finish_reason == "length"` at `< 128K` budget | **Quarantine & repair sandbox / raise budget to `128K`**, then re-queue; **never** label as "too hard" or feed broken retries to training. |
| **`SPEC_OR_VERIFIER_CONFLICT`** | Both student (`0/k`) *and* strong cross-family teacher (`0/k`) fail the exact same `L1` assertion despite non-empty renders | **Audit task seed & verifier assertion** for contradictory constraints or false-negative probes (`--selftest` repair). |
| **`MODEL_PRIOR_CEILING`** | Zero infra errors, `finish_reason == "stop"`, `L1 det_ok == True`, student `0/k` on `L2` visual rubric while cross-family teacher passes `L1 + L2` | **High-value SFT capability-expansion target**: admit verified bare-prompt teacher trajectory (with `max_exposures == 1`). |

---

### 3. Semantic Deduplication (`5-gram MinHash + Embedding`) & Cross-Wave `max_exposures == 1` (Principles 3, 5 & 10)

Exact n-gram decontamination against public benchmarks (`PASS_CLEAN`) is necessary but insufficient for multi-wave synthetic data factories:
- **Near-Paraphrase Crowding & Multi-Wave Oversampling**: Without semantic seed deduplication and cross-wave UUID/prompt tracking, iterative synthesis waves repeatedly sample near-identical scene specifications or re-pack surviving historical tasks (`4.20×` and `×4` effective oversampling observed in pre-audit packs), accelerating memorization and eroding `IFEval` instruction sensitivity (`Post-Training Science for SFT`, `arXiv:2609.01244`).
- **Two Mandatory Intake Assertions**:
  1. **Seed-Intake Semantic Dedup**: Run **5-gram character/token MinHash-LSH (`Jaccard >= 0.65` rejection threshold)** plus dense embedding cosine clustering across both active and historical seed registries before spending rollout compute.
  2. **Pack-Time Single-Exposure Gate**: Assert **`max_exposures_per_unique_task == 1`** across the entire merged SFT training manifest (keyed by canonicalized `task_id` and normalized `user[0]` prompt hash). If a task yields multiple passing trajectories in Best-of-$N$, select **at most `1` trajectory** for SFT and route contrasting pairs only if an active preference/RL consumer is scheduled.

---

### 4. Trajectory Hygiene: Error-Origin-Only `loss=False`, Hard-Spin Rejection, and the `50 + 20` Blind Audit (Principles 7, 8 & 11)

Multi-turn agent trajectories inevitably contain exploratory probes (`ls`, `grep`, `head`) alongside genuine tool-call mistakes (syntax errors, failed `Edit` search blocks, runtime tracebacks) followed by diagnostic recovery. Two naive extremes both degrade post-training:
- **Leaving all turns `loss=True`** directly trains the model to emit malformed JSON arguments, broken `Edit` anchors, and hallucinated CLI flags;
- **Masking the entire error-to-recovery span `loss=False`** (or picking only 1-turn shortest-char trajectories) strips away the model's ability to diagnose tracebacks and execute surgical code repairs!

#### 4.1 Granular Step Taxonomy & Best-of-$N$ Hard-Spin Rejection

```python
def classify_and_mask_agent_turns(turns: list[dict]) -> tuple[list[dict], bool]:
    """
    Apply error-origin-only loss=False masking and reject hard-spin thrashing trajectories.
    Returns (annotated_turns, trajectory_admitted).
    """
    consec_same_error = 0
    strict_edit_bash_thrash = 0
    prev_err_sig = None

    for i, turn in enumerate(turns):
        if turn["role"] != "assistant":
            continue
        obs = turns[i + 1] if (i + 1) < len(turns) else {}
        step_kind = classify_tool_outcome(turn, obs)
        # 1. Benign read/probe noise (e.g., grep returning rc=1 on 0 matches): keep loss=True
        if step_kind in ("CLEAN_STEP", "BENIGN_PROBE", "RECOVERY_DIAGNOSIS_OR_FIX"):
            turn["loss"] = True
            consec_same_error = 0
            prev_err_sig = None
        # 2. Genuine action error (malformed JSON, failed Edit anchor, syntax/runtime crash):
        #    mask ONLY the error-initiating assistant turn; keep subsequent recovery turns loss=True!
        elif step_kind == "ACTION_ERROR_ORIGIN":
            turn["loss"] = False
            err_sig = extract_error_signature(obs)
            consec_same_error = (consec_same_error + 1) if (err_sig == prev_err_sig) else 1
            prev_err_sig = err_sig
            if is_failed_edit_bash_cycle(turns, i):
                strict_edit_bash_thrash += 1

        if consec_same_error >= 4 or strict_edit_bash_thrash >= 3:
            return turns, False  # Reject buzzer-beater thrashing traces from SFT

    return turns, True
```

#### 4.2 Empirical Proof Why the `50 + 20` Closed-Book Stratified Blind Audit Is Non-Negotiable

In a pre-train audit of a `13.75M`-SUP multi-source release candidate that had already passed **`100%` (`70/70`) automated schema and deterministic hygiene gates**, a closed-book stratified raw-trace reading of **`50` single-turn rows + `20` multi-turn Agent trajectories** (sampled proportionally by supervised-token share across all source slices, hiding source labels during grading) uncovered two critical defects `*(raw run artifact retained locally)*`:

1. **Native `27B` On-Policy RFT Slice**: **`30 / 30` (`100.0%`) PASS** — clean reasoning-to-answer ratios, natural termination, zero phantom rule citations.
2. **Imported External STEM Reasoning Slice**: Exhibited **`99.01%` median `think_sup_ratio`** — degenerate multi-thousand-token self-doubt rumination loops inside `<think>` followed by a 1-line final answer, passing answer-matching verifiers while teaching pathological over-thinking.
3. **Imported Synthetic Reflection/Tool Slice**: Contained **`165 / 172` unmasked error-initiating assistant turns (`loss=True`)** and **`20 / 32` malformed tool-call JSON argument strings**, teaching syntax errors directly under full cross-entropy weight.

Surgically quarantining those two defective slices (and re-normalizing SUP ratios) lifted the blind-audit non-FAIL rate from **`95.7%` (`67/70`) to `100.0%` (`63/63`)** *before* a single GPU-hour of Full-SFT was spent. Automated gates verify formal properties; stratified human/closed-book raw-trace inspection (`50 + 20` per pack) remains the final irreducible defense before `APPROVE_TRAIN`.
