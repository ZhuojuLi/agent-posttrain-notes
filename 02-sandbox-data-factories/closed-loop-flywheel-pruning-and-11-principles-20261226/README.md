# Semi-Automated Post-Training Flywheel Audit & First-Principles Outer-Loop Pruning

> **Scope & Epistemic Status**: This directory synthesizes three linked engineering audits conducted across December 24–26, 2026 on a 27B Hybrid-GDN (`3:1` Gated DeltaNet + Full Attention) Vision-Language-Agent post-training stack:
> 1. **Closed-Loop Flywheel Readiness Audit & First-Principles Outer-Loop Pruning** (`README.md`, this document) — `[Local Empirical Audit + Proposed Control-Loop Contract]`;
> 2. **[2026 H2 Literature & Serving-Engine Audit (65+ Papers & Upstream PRs)](./01_2026h2_arch_opd_mtp_and_sequential_sft_evidence.md)** — `[Literature-Reported Numbers + Upstream Engine Bug Audit]`;
> 3. **[Critical Absorption of 11 Foundation-Model Post-Training Principles](./02_critical_absorption_11_posttrain_principles.md)** — `[Cross-Paradigm Principle Audit + Local Empirical Counterexamples]`.
>
> Unpublished raw rollout shards, wire-capture logs, and internal triage manifests referenced below are retained offline `*(raw run artifact retained locally)*`; see [`PROVENANCE.md`](../../PROVENANCE.md) for epistemic labeling rules.

---

## 1. Executive Verdict: Why Full Unattended RSI Is `NO-GO` Today

Before scaling an autonomous self-improving data flywheel (`synthesize -> verify -> repack -> train -> evaluate -> auto-promote`), we audited an active multi-track visual-code and general agent post-training pipeline end-to-end across its CLI orchestration, sidecar schemas, prompt transformations, and training-to-evaluation loop.

**Verdict**: Full unattended Recursive Self-Improvement (RSI) is **`NO-GO`**. Instead, high-velocity post-training requires a **thin semi-automated outer loop with two mandatory human valves (`APPROVE_TRAIN` and `APPROVE_PROMOTE`)** after stripping accumulated inner-loop complexity.

Six local empirical findings falsified unattended promotion readiness:

| # | Audited Failure Mode | Concrete Local Evidence `*(raw run artifact retained locally)*` | Why Unattended Automation Fails |
| :--- | :--- | :--- | :--- |
| **F1** | **Outer-loop decoupling (inner-loop churn without weight updates)** | Across a 4-day sprint of rapid inner-loop iterations (`rollout -> rejudge -> repack -> sign-off`), **`0` new-data SFT checkpoints** entered full 4-pillar evaluation (`3D/HTML/CAD/Video + VL + General + Tools`); intermediate benchmark runs instead recycled an earlier checkpoint via weight-space interpolation (WiSE-FT) or speculative decoding (MTP) adjustments. | Optimizing factory throughput metrics without closing the `Data Delta -> Trained Weights -> Multi-Track Eval` causal loop accumulates unverified distribution drift. |
| **F2** | **"False green lights" in sidecar eligibility flags** | In an audited 440-window SFT pack, **`140 / 440` (`31.8%`)** rows were split sub-trajectories or imported rows with `normal_stop=False`, yet sidecar converters hardcoded `observation_verified=True`, `reasoning_verified=True`, and `sft_eligible=True`. A separate 3-gate validator replaced interactive VLM rubric inspection with a 9-phrase static regex check. | Automated promotion reading boolean `sft_eligible` or umbrella `all_gates_passed` flags ingests unverified or truncated trajectories silently. |
| **F3** | **Mutable batch directories & cross-arm contamination** | A batch closure report recorded `4` admitted tasks (`sft_ready_tasks=4`), whereas only **`1 / 3` fresh tasks** actually passed verification; the remaining `3` originated from prior experimental arms or a hardcoded historical fixture in the shared output directory. Running `rejudge` mutated `verdicts.jsonl` in place. | Non-append-only directories corrupt denominator accounting and make cross-wave yield regressions invisible. |
| **F4** | **Broken regex prompt stripping (`--bare-regime`)** | Across `8 + 24 = 32` deep-craft visual-code seeds converted from specification-heavy prompts to "bare" user wishes via regex stripping, median bare prompt lengths remained **`1,560` and `953` chars** (vs. the `60–260` char bare target); **`7/8` and `23/24`** prompts still referenced deleted `scene_spec.md` or `src/` paths, `full_spec_context` lost **`32/32`** specification files during VLM judging, and teacher scaffolding still instructed Turn-1 `Read` on the deleted `task/scene_spec.md`. | Regex surgery on rich multi-file specifications creates contradictory agent observations (`FileNotFoundError` on Turn 1) and starves downstream judges of ground-truth specifications. |
| **F5** | **CLI & verification contract bugs** | Audited factory scripts emitted 4-key training JSONL (leaking `"model"` alongside `uuid/messages/tools`), used bare Python `assert` statements (bypassable under `python -O`), computed `blind-verify` deltas on intersection-only survivors (hiding dropped failures), and reported `all_3_gates_passed=True` while omitting Gate C. | Silent schema drift and survivor-conditioned metrics create optimistic bias in automated gatekeepers. |
| **F6** | **Off-policy harness crutch economics** | Synthesis workers relied on `2400s` container timeouts alongside `min(600, timeout_s)` proxy stream cutoffs, spending multi-hour wall-clock budgets retrying capability-ceiling tasks where student/teacher policies thrash. | Compute is dominated by retry tail latency rather than clean on-policy or single-pass verified rollouts. |

---

## 2. Five-Step First-Principles Outer-Loop Pruning

When a post-training pipeline stalls in inner-loop complexity, adding more LLM repair stages, heuristic token weights, or multi-gate wrappers degrades velocity further. Applying a strict five-step pruning sequence (`Question Requirements -> Delete -> Simplify -> Accelerate Outer Loop -> Automate Last`) separates true safety invariants from accumulated heuristic debt.

### Step ① — Question Requirements & Break "Rule Ratchets"

Post-training repositories frequently suffer from **rule ratcheting**: heuristics invented for a single 8-task pilot or transferred blindly from a different model paradigm are codified as permanent hard blockers (`[MANDATORY RULE]`), often without a named human owner or an empirical ablation at target scale. Every pipeline constraint must be partitioned into two disjoint tiers:

1. **Immutable Safety Floor (Never Bypassed)**:
   - **Holdout & benchmark isolation**: Programmatic allowlist gating before directory traversal plus 13-gram / matrix-aware benchmark decontamination (see [`03_normative_acceptance_matrix_n01_n37.md`](../data-flywheel-nex-factory-and-rsi-spec-20261218/03_normative_acceptance_matrix_n01_n37.md)).
   - **Public/credential hygiene & strict 3-key SFT contract**: Top-level SFT rows contain strictly `{"uuid", "messages", "tools"}`; all provenance, scores, and audit flags live in out-of-band sidecars.
   - **Dual visual freeze without natural-image guard replay**: On 27B Hybrid-GDN + ViT backbones trained on synthetic-render-heavy agent mixtures, `freeze_vit=True` and `freeze_aligner=True` remain mandatory defaults unless natural-image VL replay and isolated projector learning-rate / zero-weight-decay guards are verified (see [`cot-length-template-and-dual-freeze-sft-20261225`](../../01-trajectory-refinery-and-nll/cot-length-template-and-dual-freeze-sft-20261225/README.md)).
   - **Real tensor conversion sanity (`1-step lr=0` pre-flight)**: Offline training frameworks can silently mutate data via default flags—specifically:
     - `filter_overlong_thinking=2048` silently dropping deep-reasoning traces;
     - `reduce_high_ppl_weight=0.3` down-weighting novel tool-syntax tokens;
     - UUID-blind content deduplication collapsing `18 -> 10` canary rows across distinct system contexts;
     - `enable_thinking=None` stripping template `reasoning_effort` conditioning.
     All four defaults must be explicitly overridden and verified on serialized batch tensors before multi-hour GPU launches.

2. **Mutable Heuristics (Subject to Target-Scale A/B Falsification)**:
   - Cross-paradigm mixture ratios (e.g., copying row percentages from `<=32K` multimodal LoRA runs into `128K` long-horizon Full-SFT);
   - Rigid domain-agnostic motion thresholds (e.g., enforcing `moving_pair_frac >= 0.85` globally, which false-rejected physically accurate slow Keplerian orbital simulations at `0.3478`, or `distinct_states >= 5`, which false-rejected smooth `4`-keyframe ballistic trajectories);
   - Small-sample (`N = 6..12`) "miss-by-1" threshold patches tuned on noisy pilot subsets without Clopper–Pearson confidence bounds.

---

### Step ② — Delete Unconsumed Pipelines & Hidden Prompt/Masking "Fiberglass Mats"

Three classes of pipeline machinery consumed substantial engineering and inference budget while delivering zero or negative model value:

#### 2.1 Unconsumed Offline DPO & Duplicate Context-Window Exports
Generating offline DPO preference pairs, running pairwise DPO Arena LLM judges, and maintaining duplicate `128K` / `256K` export shards **before** an active DPO training consumer is wired—and while SFT target-budget pass rates remain below `50%–60%`—produces dead inventory. Similarly, manual shard-count arithmetic across parallel export variants (`296 - 42 = 254` rows) accidentally re-admitted **`40` quarantined overlong-CoT trajectories** (`62.64%` thinking token share; median `24,406` thinking tokens) into a candidate pack intended to hold only `214` concise primary rows. **Action**: Delete unconsumed DPO export branches and compute packs exclusively from immutable, content-addressed primary manifests.

#### 2.2 The Mid-Rollout Wrap-Up Prompt $\to$ Strip $\to$ `loss=False` Self-Canceling Chain
To prevent agents from exhausting turn budgets without emitting a final answer, an inner-loop patch injected a mid-rollout system reminder (*"hard-stop rule: wrap up now and write the final summary"*), ran an LLM scanner (`3,261` scan calls across `3,460` turns, flagging `93` causal-leak turns) to strip the injected prompt, and applied `loss=False` masking (`M1/D1`) to any assistant turn echoing the rule.
- **Why this backfires**: Setting `loss=False` on assistant turns that say *"Per the hard-stop rule, I'll stop here and write the final summary"* **zeros out gradients on the exact wrap-up decision token sequence** the trajectory was meant to teach, while leaving upstream exploratory turns supervised!
- **Action**: Delete mid-rollout wrap-up prompt injection and post-hoc LLM leak scanning. Enforce turn/token budgets natively in the rollout environment and retain only naturally terminating trajectories (`normal_stop=True`).

#### 2.3 Context Distillation Hazards: The `21.2%` Dangling Causal CoT Echo & `+246`-Byte `user[0]` Prompt Leak
Context distillation—giving the teacher rich execution/delivery instructions during rollout (`guided` arm) and stripping those instructions so the student sees only a concise user wish (`bare` arm)—is attractive in theory, but live wire-level A/B inspection (`52` guided trajectories vs. `64` bare negative-control trajectories on matched tasks) exposed **two severe P0 leaks** `*(raw run artifact retained locally)*`:

| Audited Dimension | Guided + Prompt-Strip Arm (`n = 52`) | Bare Negative-Control Arm (`n = 64`) | Training Hazard if Admitted Unchecked |
| :--- | :---: | :---: | :--- |
| **`system` prompt & tool schema** | `6,791` chars, `20` tools | `6,791` chars, `20` tools (byte-identical) | Safe (aligned). |
| **`user[0]` serialized prompt length** | **`9,417` chars (`+246` bytes leaked)** | **`9,171` chars** | Unstripped delivery-checklist tail leaked directly into `user[0]`, creating train–test prompt mismatch. |
| **Assistant `<think>` explicitly citing stripped rules** | **`11 / 52` (`21.2%`)** | **`0 / 64` (`0.0%`)** | **Dangling causal CoT references**: `<think>` says *"Per the instructions, avoid maintaining unsynchronized scratch/build HTML copies..."* when **no such rule exists in `system` or `user[0]`**—training the student to hallucinate phantom user constraints! |

> **Engineering Rule**: Context distillation is **unsafe** unless (a) `byte_diff(user_stripped, user_bare) == 0` is asserted programmatically before packing, and (b) assistant `<think>` blocks are scanned against stripped-instruction n-grams/clauses (`0.0%` false-positive calibrated on bare controls), routing hit turns to `loss=False` on `<think>` or tie-breaking Best-of-$N$ toward leak-free rollouts. When native bare pass rates already suffice, prefer direct bare on-policy/teacher rollouts over prompt surgery.

---

### Step ③ — Simplify to a Uniform-CE Baseline & Disaggregated Gate Telemetry

1. **Uniform CE (`weight = 1.0`) Before Multi-Curve Token Weighting**:
   Complex per-token loss schedules—power-law `<think>` decay curves, Stage-6 block-NLL multipliers, or multi-hour Prefill-NLL easy-sample pruning—must remain **disabled (`off` by default)** until a clean uniform-CE baseline (`weight = 1.0` across supervised assistant tokens, plus minimal deterministic `loss=False` masks on genuinely broken environment/error-origin turns) is established and any candidate weighting scheme beats uniform CE in an **iso-supervised-token (`iso-SUP`) A/B test** at target scale. In particular, custom token-weight overrides can silently disable framework protection on `</think>`, inflating `</think>` gradient mass by `11–61×` (see [`cot-length-template-and-dual-freeze-sft-20261225`](../../01-trajectory-refinery-and-nll/cot-length-template-and-dual-freeze-sft-20261225/README.md)).
2. **Disaggregate Umbrella Booleans & Report Exact Binomial Bounds**:
   Replace opaque summary flags (`all_gates_passed=True`, or denominator-free `FAR = 0.0%`) with four orthogonal, machine-checkable fields in every batch receipt:
   - `schema_integrity_pass`: strict 3-key JSONL, valid tool-call JSON arguments, `max_exposures_per_unique_task == 1`, zero stripped-prompt byte delta;
   - `tensor_pretrain_pass`: 1-step `lr=0` real training-tensor audit verifying supervised token counts, `loss=False` spans, `reasoning_effort` rendering, and frozen ViT/Aligner parameter groups;
   - `negative_control_report`: `{k_false_pass, n_independent_clusters, clopper_pearson_ucb95}` — note that `0 / 20` false passes yields a one-sided 95% Clopper–Pearson upper confidence bound of **`13.91%`**, far looser than `< 1%`; certifying `UCB95 < 1.0%` at `k = 0` requires **`n >= 299` independent task clusters**;
   - `experiment_gate_pass`: target-scale multi-pillar evaluation delta against the frozen baseline checkpoint.

---

### Step ④ — Close the 48-Hour Model-Level Outer Loop Before Inner-Loop Complexity

Factory throughput (`trajectories/day`) is a vanity metric until data changes routinely convert into evaluated model checkpoints:
1. **5-Minute Serving-Template Byte-Diff First**: Before attributing token savings or regressions to new SFT packs, diff the candidate `chat_template.jinja` against the live inference template (catching cases where `strict_medium_only` default effort is already active in serving, or conversely missing in evaluation).
2. **One Variable Per Outer-Loop Closure**: Never bundle new SFT data weights, WiSE-FT checkpoint interpolation ratios, and Multi-Token Prediction (MTP) speculative-decoding flags into a single unattributed evaluation jump. Close a clean `B_base` uniform-CE SFT checkpoint within **48 hours** first, then test serving/merging axes orthogonally.
3. **Track Outer-Loop Metrics**: Measure **causal outer-loop closures per week (`target >= 2/week`)** and **deleted-heuristic add-back rate (`target <= 10%`)**—if fewer than ~10% of deleted filters prove necessary to restore after real benchmark checks, pruning was too timid.

---

### Step ⑤ — Automate Last: Deterministic `bash -lc` Verification vs. `rc=0` LLM-CLI False Positives

When automating state transitions (`DATA_READY -> RUNTIME_READY -> APPROVE_TRAIN -> APPROVE_PROMOTE`), **never delegate a deterministic verification command (`--verify "pytest -q"`) to an LLM CLI wrapper and gate on the CLI wrapper's process exit code**.

#### Controlled Reproduction of the `rc=0` LLM-CLI Verifier Trap
In an isolated test harness containing `5` intentionally failing `pytest` assertions, invoking an LLM agent CLI wrapper as the verification runner produced the following structured state receipt `*(raw run artifact retained locally)*`:

```json
{
  "verify_runner": "llm_cli_wrapper",
  "verify_cmd": "pytest -q",
  "stdout_excerpt": "Ran pytest: 5 FAILED, 0 passed in 0.42s. Summary: five assertions failed...",
  "stage_returncodes": [0, 0, 0],
  "retries_used": 0,
  "succeeded": true
}
```

- **Root Cause**: An LLM CLI exits with return code `0` whenever *the CLI session itself* finishes generating its natural-language summary of the tool call without crashing—even when the underlying `pytest` command exited non-zero (`rc = 1`)! Any orchestrator checking `wrapper_proc.returncode == 0` silently marks broken code or corrupted data packs as **`VERIFIED / SUCCEEDED`**.
- **Mandatory Implementation Fix**: Execute verification commands directly via Python's `subprocess.run(["bash", "-lc", verify_cmd], check=False)` with explicit timeout and environment isolation, gating state transitions strictly on `proc.returncode == 0` and structured JSON receipt invariants:

```python
import subprocess
from dataclasses import dataclass

@dataclass(frozen=True)
class DeterministicVerifyResult:
    cmd: str
    returncode: int
    succeeded: bool
    timed_out: bool
    stdout_tail: str
    stderr_tail: str

def run_deterministic_gate(verify_cmd: str, timeout_s: int = 300) -> DeterministicVerifyResult:
    """Gate pipeline transitions strictly on direct subprocess exit code, NEVER an LLM wrapper."""
    try:
        proc = subprocess.run(
            ["bash", "-lc", verify_cmd],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return DeterministicVerifyResult(
            cmd=verify_cmd,
            returncode=proc.returncode,
            succeeded=(proc.returncode == 0),
            timed_out=False,
            stdout_tail=proc.stdout[-4000:],
            stderr_tail=proc.stderr[-4000:],
        )
    except subprocess.TimeoutExpired as exc:
        return DeterministicVerifyResult(
            cmd=verify_cmd,
            returncode=124,
            succeeded=False,
            timed_out=True,
            stdout_tail=(exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
            stderr_tail=(exc.stderr or "")[-4000:] if isinstance(exc.stderr, str) else "",
        )
```

---

## 3. Target Semi-Automated Architecture (Two Human Valves)

```
 [Immutable Seed & Sandbox Registry]
        │  (5-gram MinHash Jaccard < 0.65 + 13-gram Benchmark Decontam)
        ▼
 [Student-First B0-I Triage & Competence-Routed Synthesis]
   ├─ Pass@k >= threshold & clean ──► Native On-Policy RFT Pool
   ├─ 0/k Infra/Sandbox Fault     ──► zero_pass_triage.json -> Fix Container (NEVER Drop Blindly)
   └─ 0/k Model-Prior Ceiling     ──► Cross-Family Teacher Rollout (Bare Prompt; 0-Byte Leak Check)
        │
        ▼
 [3-Tier Modality-Aware Verification + 50+20 Blind Raw-Trace Canary]
   ├─ L1 Deterministic bash -lc Subprocess Probes (rc == 0; UCB95 Negative Control)
   ├─ L2 Cross-Family Interactive VLM Atomic Rubrics (Visual/3D/CAD/Video Only)
   └─ Error-Origin-Only loss=False + Hard-Spin Rejection + max_exposures == 1
        │
        ▼
 ╔══════════════════════════════════════════════════════════════════╗
 ║ HUMAN VALVE 1: APPROVE_TRAIN                                     ║
 ║ Inspects: 1-step lr=0 tensor receipt + SUP token mix + 50+20 log ║
 ╚══════════════════════════════════════════════════════════════════╝
        │
        ▼
 [Target-Scale 27B Uniform-CE SFT / 3-Slot Parallel Surgical LoRA Ablation]
        │  (freeze_vit=True, freeze_aligner=True; <= 48h Outer-Loop Turnaround)
        ▼
 [Frozen Multi-Pillar Regression + Blind GSB Evaluation (Serving Config Frozen)]
        │
        ▼
 ╔══════════════════════════════════════════════════════════════════╗
 ║ HUMAN VALVE 2: APPROVE_PROMOTE                                   ║
 ║ Inspects: 4-pillar score table + per-pillar retention + length   ║
 ╚══════════════════════════════════════════════════════════════════╝
```

---

## 4. Directory Navigation

| File | Primary Focus | Epistemic Tag |
| :--- | :--- | :--- |
| **[`README.md`](./README.md)** | Closed-loop flywheel audit (`F1–F6`), 5-step outer-loop pruning, `21.2%` dangling causal CoT hazard, `+246B` `user[0]` leak, and deterministic `bash -lc` vs. `rc=0` LLM-CLI gate contract | `[Local Empirical Audit + Control-Loop Spec]` |
| **[`01_2026h2_arch_opd_mtp_and_sequential_sft_evidence.md`](./01_2026h2_arch_opd_mtp_and_sequential_sft_evidence.md)** | Synthesis of 65+ H2 2026 papers & serving-engine PRs: Hybrid-GDN/ViT dynamics, `ROPD` (`2605.07396`) online Rubric-RL vs. offline SFT conflation, `Sequential Beats Joint` / `LMOPD` / `Nemotron 3.5` / `MiniMax-M4`, `ZGCM-1.5` row-vs-token mixture collapse, and `vllm` MTP/GDN rollback bugs | `[Literature Audit + Upstream Engine Forensics]` |
| **[`02_critical_absorption_11_posttrain_principles.md`](./02_critical_absorption_11_posttrain_principles.md)** | Critical evaluation of 11 foundation-model post-training principles: universal invariants vs. failure modes on long-horizon visual/3D/code agents (`27B` target-scale Surgical LoRA, `max_exposures==1` + MinHash dedup, error-origin `loss=False` + hard-spin filtering, `0/k` triage, and `50+20` blind trace audits) | `[Methodological Synthesis + Local Empirical Counterexamples]` |
