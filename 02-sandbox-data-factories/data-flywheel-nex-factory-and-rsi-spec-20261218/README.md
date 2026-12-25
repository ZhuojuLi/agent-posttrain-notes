# Data Flywheel, Agent Data Factory & RSI Control-Plane Architecture Specification (v2.2)

- **Snapshot Date**: `2026-12-18`
- **Track**: [Track 02 · Verifiable Sandbox Data Factories & Zero-Variance Recovery](../README.md)
- **Companion Sub-Reports**:
  - **[`01_nex_data_factory_deep_dive.md`](01_nex_data_factory_deep_dive.md)** — Three-generation Nex/SII data factory deep dive (`Nex-N1 → NexForge/N2 → 801-30B/Nex-N3`), `Cowork-Gym` comparison, `L5` Overfitting Sanity Check, `L7` Adversarial Blind-Solver, and downstream refinery gap analysis
  - **[`02_frontier_2026_data_factories_survey.md`](02_frontier_2026_data_factories_survey.md)** — Panorama survey of 18 primary 2026 arXiv Agent data factory papers across 4 paradigms and 6 counter-intuitive empirical laws
  - **[`03_normative_acceptance_matrix_n01_n37.md`](03_normative_acceptance_matrix_n01_n37.md)** — Normative offline acceptance matrix (`acceptance-matrix/v2.2`, `N01–N37`) under both `python` and `python -O`

> **Status & Honest Evidence Boundary / 状态与诚实边界声明**：本规范总结了经三轮双盲架构与红队评审定稿的后训练数据飞轮 v2.2 规范（`8` 项 `Δ-P0` 与 `8` 项 `Δ-P1` 条款已合入）。**必须明确区分规范设计与已执行状态**：截至本快照，四份 JSON 契约校验器与现场运行时 Canary 处于**规范定稿、待工程实例化与实测放行**状态（`contract_v2_execution_verified=false`, `runtime_canary_verified=false`, `production_approval_granted=false`）；外部论文指标（NexForge / ProgramGen / Terminal-RSI / Cowork-Gym 等）仅作机制参考，不冒充本地预设收益；所有外部 Harbor 环境池均维持 `sft_eligible=UNKNOWN`。中间评审往返底稿仅本地留存（`*(raw working draft retained locally)*`）。

---

## 0. Verified Empirical Baseline & Architectural Constraints (`F-1` to `F-6`)

All physical storage roots and internal endpoints are represented via logical aliases (`${DATA_PLANE_REPO}`, `${CONTROL_PLANE_REPO}`, `${DATA_VOLUME}`, `${DOCKER_DATA_ROOT}`, `${TRAIN_TMPDIR}`, `llm_pool_primary`).

| ID | Verified Disk / Source-Code Fact | Resulting Architectural Constraint |
|---|---|---|
| **F-1** | Production Route-A `v2.2` build receipt and 11-Arrow-cache verification conserve exact counts: Retained `48,990` sources / `76,392` segments / `1,049,638,774` (`1.0496B`) unique supervised tokens = **Train-only `48,229` sources / `75,209` segments / `1,033,070,251` (`1.0331B`)** + **Val-only `761` sources / `1,183` segments / `16,568,523` (`0.0166B`)**. Meanwhile `val_expansion_8corpora` (`630` segments) is a **strict subset** of `val_all_9corpora` (`1,183` − `553` `Nex-N3` segments). | `A0` baseline training allowlist admits **Train-only (`75,209` segments / `1.0331B` SUP)** exclusively; *both* physical Val Arrow views must be registered in `forbidden_for_train_digests`. |
| **F-2** | Actual Arrow export contains **10 distinct `(loss, scale)` observation classes**: 9 numeric values (`0.0 / 0.525 / 0.7 / 0.75 / 1.0 / 1.4 / 1.5 / 2.0 / 4.0`, where `4.0` [`53,600` turns] = `tool_calls 2.0 × tier 2.0`) plus `loss=False, scale=None` (`209,338` turns), after deterministically zeroing failed edits (`248`), failed cheat probes (`424`), self-claims (`2`), and missing required args (`1`). | The 9 numeric values are **non-injective**, and `scale=None` must never be silently collapsed into `0.0`; enforce **three separate weight ledgers** (base 12-pair ledger, pre-Stage-6 10-class export ledger, and expected/observed runtime effective loss) checked per message. |
| **F-3** | Framework loss-passthrough patch supports multiplicative `loss_scale` only at **`(assistant_message, mtype ∈ {reasoning_content, content, tool_calls})`** granularity (not sub-field token spans). | Stage-6 6-region splitting (`tool_args` vs. `tool_free_text`, etc.) is used for semantic scoring and projected via a versioned formula onto `(msg, mtype)` granularity. |
| **F-4** | Data-plane working tree lacked initial Git tracking, placed failed-edit zeroing inside a batch script rather than generic Stage-3, defined `all_3_gates_passed = gate_a and gate_b` (omitting Gate C/D), hardcoded `assert len(data) == 50214`, and used module-level monkey-patching. | ① Initialize Git with `provenance="retroactive_snapshot"` (never spoofing build-time SHA); ② run every data-plane job in an isolated OS process; ③ ban `assert` for validation (`python` and `python -O` must behave identically via explicit `ContractV2Error`); ④ abolish `all_3_gates_passed` in favor of independent gate booleans. |
| **F-5** | Public control-plane fork (`${CONTROL_PLANE_REPO}`) diverged across 15 core files: resource checks read top-level `reserved_gpus` instead of `resources`, `eval_compare` allowed single-baseline `promote_ready`, and legacy dual-boolean gates remained reachable, whereas `record_negative_memory()` already had `fcntl.flock` + `fsync` + idempotency + conflict rejection. | ① Port safety fixes semantically with regression tests; ② route all technical falsifications exclusively through `record_negative_memory()`; ③ require an authoritative `paired_metrics → regression_delta` adapter and block legacy dual-receipt fallback in production mode. |
| **F-6** | Host root partition `/` reached `89%` (`93 GiB` free) while `${DATA_VOLUME}` retained `2.5 TiB`. | Local container/Harbor jobs are gated on `PG-1` (`/` `<= 70%` with `${DOCKER_DATA_ROOT}` and `${TRAIN_TMPDIR}` verified on `${DATA_VOLUME}`); remote training jobs not using local Docker are unblocked once `RUNTIME_READY` passes. |

---

## 1. Three-Plane Decoupling & Three-State Admission Machine

### 1.1 Three-Plane Decoupling (Why Heavy Refineries Must NOT Live Inside `rsi/`)

| Plane | Repository & Runtime Scope | Core Responsibilities | Strictly Forbidden Cross-Boundary Actions |
|---|---|---|---|
| **Data Plane** | `${DATA_PLANE_REPO}` (isolated per-task OS processes) | Stage 0–4 normalization, decontamination, `$0` context adjudication, 4-tier masks, atomic `64K` windowing & leak-free Val split; Stage 5 Gates A/B/C & `D_expected`; optional Stage 6 projection; immutable shards + `refinery_receipt/v2` | Mutating control-plane state; reading locked holdout prompts (`H_locked`); leaking host paths or internal IPs into public receipts |
| **RSI Control Plane** | `${CONTROL_PLANE_REPO}/rsi` (pure Python 3.10+ stdlib, 0-GPU CPU) | Schema validator (`contract_v2.py`); pure-CPU structured JSON verdicts; `paired_metrics → regression_delta` adapter; `negative_memory` ledger; Ring 2–4 state transitions & `ring4_directives/v1` proposal tickets | Importing data-plane or factory libraries; running GPU judges or containers; auto-applying proposals or auto-mutating `champions.json` |
| **Factory Plane** | Isolated Harbor Workers (unprivileged containers) | `B0-I / B0-D / B1 / B2 / B3` source prechecks, sandbox builds, report-isolated verifiers, adversarial blind solving (`L7`), controlled rollouts, disposable `L5` diagnostics; `source_qualification/v1`, `l5_diagnostic_receipt/v1` & wire-level `Roller` call receipts | Delivering trajectories straight to training without Data-Plane refinement; accessing `H_locked` tasks |

- **Single Dependency Direction**: `Control Plane ← (read-only JSON receipts + directed SHA-256 lineage chain) ← Data Plane / Factory Plane`. Shared rule sets synchronize via `rules_version_sha` allowlists rather than cross-repo Python imports.

### 1.2 Three-State Admission Machine & Automatic Rollback

```text
BLOCKED
  ──[DATA_READY check: Gates A/B/C + D_expected + release lineage + 0 Train/Val overlap + 3-layer weight ledger]──▶ DATA_READY
        (Permits job creation, zero-step dry-run & live runtime tensor canary ONLY; optimizer.step HARD-BLOCKED!)
  ──[RUNTIME_READY check: D_effective + actual loaded Train allowlist + framework/patch/template digest + per-message effective_loss_observed == expected]──▶ RUNTIME_READY
  ──[Human production sign-off bound to (release_id + runtime_digest + training_config_digest) + pre-step-1 recheck]──▶ TRAINING
```

- **Rollback Invariants**:
  - Any mutation to shards, member indices, or refinery rules $\implies$ immediate rollback to **`BLOCKED`**.
  - Any mutation to container image, training framework, loss-passthrough patch, chat template, or training config $\implies$ immediate rollback to **`DATA_READY`** (invalidating prior runtime canaries and human sign-off).
- **Positive Conjunction for `promote_ready`**: Requires **two distinct frozen baselines (`base` AND `champion`)**, consistent evaluation environment (`not env_confounded`), valid paired count `>=` pre-registered floor, verified evidence/resume digests, and authoritative `paired_metrics → regression_delta` conversion. Even when `promote_ready` fires, it emits a candidate recommendation only and never auto-writes `champions.json`.
- **Directed Adjacent-Hop Lineage Chain**:
  `source_snapshot_digest → refinery_input_digest → canonical_dataset_digest → split_manifest_digest → {train_export_digest, val_export_digest} → arrow_manifest_digest → runtime_digest → checkpoint_id`.

---

## 2. Four Minimal Executable JSON Contracts (`contract_v2.py`)

All contracts enforce strict stdlib parsing: reject duplicate JSON keys, `NaN`/`Inf`, booleans masquerading as integers (`isinstance(x, bool)`), negative counts, and unknown fields; raise `ContractV2Error` (never `assert`) and emit `{command, contract_version, verdict, reason_codes, evidence_digest}`.

### 2.1 `refinery_receipt/v2`

1. **Identity & Provenance**: `schema_version="refinery_receipt/v2"`, `release_id`, `provenance ∈ {"built_at_sha", "retroactive_snapshot"}`, 40-hex `pipeline_git_sha` (`pipeline_dirty: false`), `recipe_digest`, `rules_version_sha`, `eval_registry_version` + `covered_eval_targets[]`.
2. **Conservation Ledger & Val Denylist**:
   - `ledger.{retained, train, val}.{sources, segments, unique_sup_tokens}` with exact `train + val == retained`;
   - `train_allowlist` binding per-shard `{uri, sha256, rows}` + `member_index_digest` + `task_cluster_index_digest`;
   - `val_views` explicitly declaring subset relations (e.g., `630`-row view `strict_subset_of` `1,183`-row view) and placing every Val shard SHA-256 into `forbidden_for_train_digests`;
   - `overlap_attestation` proving `0` intersection across `source_uuid / effective_task_group / uuid / canonical_content_digest`.
3. **Independent Gate Predicates (`A`, `B`, `C`, `D_expected`, `D_effective`)**:
   - Every applicable gate requires `passed is True ∧ expected > 0 ∧ checked == expected ∧ failed == 0` (`0/0/0` spoofing rejected; `D_effective` is non-waivable for production training);
   - Both `D_expected` and `D_effective` lock `reduce_high_ppl_weight=false`, `filter_overlong_thinking=false`, and `add_reasoning_effort="no"`.
4. **Three-Layer Weight Audit Ledger**:
   - `base_pair_histogram`: 12 `(mtype, tier)` combinations resolved in deterministic veto priority (**native mask / failed-edit veto / hard-zero tier override base weights**), asserting `failed_edit_positive_weight == 0` and `native_mask_reactivated == 0`;
   - `export_observation_histogram`: pre-Stage-6 10-class `(loss, scale)` counts preserving `loss=False, scale=None` distinct from numeric `0.0`;
   - `effective_loss_expected` (`DATA_READY`) vs. `effective_loss_observed` (`RUNTIME_READY`): verified **per `(sample_uuid, message_index, mtype)`** (never by global histogram alone, blocking swapped-message bugs). When `stage6.enabled=true`, `projection_version` binds the exact projection & per-shard renormalization (`max_shard_drift <= 0.20`), preserving all vetoed zero tiers and non-vetoed `tier=2.0` recovery steps unchanged.

### 2.2 `source_qualification/v1`

- **Lifecycle States**: `PRECHECK_PASSED → PILOT_ONLY → QUALIFIED → SUSPENDED`, plus terminal `REJECTED` and orthogonal `INFRA_INVALID` (`infra_invalid_rate > 0.10` pauses for infra repair without penalizing model metrics).
- **Four Mandatory Prechecks (`PRECHECK_PASSED`)**: (1) `license` bound to `source_snapshot_digest` with explicit `allowed_uses: {execute, rollout, train, retain, redistribute}` (`review_status="VERIFIED"`); (2) `rights_chain` covering upstream repos/assets; (3) `split_provenance` (`train` only; `dev/test/unknown` blocked); (4) `contamination` bound to `eval_registry_digest`.
- **Cluster-Level Clopper–Pearson Scaling Gate (`PILOT_ONLY → QUALIFIED`)**:
  - Let $n$ be the count of **independent task clusters** (repeated negative controls within the same cluster increase coverage, NOT $n$) and $k$ be clusters with $\ge 1$ false acceptance.
  - One-sided 95% Clopper–Pearson upper bound:
    $$
    \text{fa\_ucb95} = \begin{cases} \mathrm{BetaQuantile}(0.95,\ k+1,\ n-k) & 0 \le k < n \quad\big(= 1 - 0.05^{1/n}\text{ when }k=0\big), \\ 1.0 & k = n. \end{cases}
    $$
  - Scaling to `QUALIFIED` requires **`n_clusters >= 299` AND `fa_ucb95 < 0.01`** (e.g., $k=0 \implies n \ge 299$; $k=1 \implies n \ge 473$) plus all 8 qualification gates. A `30–60`-task Pilot remains capped at `PILOT_ONLY`.
- **Four Orthogonal Usage Flags** (auditor-derived, never self-reported): `sft_eligible / rlvr_eligible / opd_eligible / eval_eligible` (`eval_eligible=true` forces the other three to `false`).

### 2.3 `l5_diagnostic_receipt/v1` (Disposable Overfitting Sanity Proxy)

- **Four-Pool Isolation**: `D_fit`, `D_transfer`, `D_prod`, and `H_locked` (`worker_h_locked_access: "DENIED"`), certified via an independent `isolation_attestation` (worker self-attestation rejected).
- **Fail-Closed Production Ancestor Closure**: Scans `init_from`, optimizer resume state, merged LoRA/adapters, distillation teachers, and sidecars for `contaminated_by_L5`; missing or cyclic lineage immediately triggers `BLOCK`.
- **Atomic Quota Reservation**: Atomically reserves `uses_so_far < max_uses` on `D_transfer` before launch (`production_training_allowed=false`, `promote_chain_eligible=false`, `disposable_checkpoint=true`).

### 2.4 `ring4_directives/v1` (Governance & Negative Memory)

- **Directed State Machine**: `PROPOSED → {OPUS_REVIEWED, REJECTED, EXPIRED}` → `{ASTRA_REVIEWED, REJECTED, EXPIRED}` → `{HUMAN_APPROVED, REJECTED, EXPIRED}` → `{IMPLEMENTED, EXPIRED}`; terminal states (`REJECTED / EXPIRED / IMPLEMENTED`) are immutable.
- **Versioned Human Binding**: `auto_apply` is permanently `false`; human sign-off binds `(directive_digest, revision, evidence_digest, proposed_diff_digest, pr_ref)` via atomic `expected_revision` compare-and-swap (any diff edit increments `revision` and invalidates old approvals).
- **Lifecycle vs. Technical Falsification Separation**: Timed-out `EXPIRED` tickets record workflow expiry only and are **forbidden** from writing `ruled_out` entries into technical `negative_memory.jsonl` (which accepts only empirically falsified interventions via `record_negative_memory()`).

---

## 3. Pragmatic Agent Data Factory Ladder (`B0-I → B0-D → B1 → B2 → B3`)

1. **`B0-I` vs. `B0-D` Strict Single-Variable Split**:
   - `B0-I` (zero-training inference template, stopping policy, timeout & parser fixes — highest ROI priority) and `B0-D` (re-routing/re-mixing verified existing data) receive distinct `experiment_id`s bound to `baseline_id` and a single `intervention_field`. Failures attributable to `B0-I` or evaluator bugs must never be converted into data-synthesis quotas.
2. **`B1` (Single-Gap External Harbor Pool Pilot → Qualified Scale-Up)**:
   - Triggered only after `A0 + B0` confirm a genuine capability gap and host `PG-1` disk checks pass; admits **one** `PRECHECK_PASSED → PILOT_ONLY` Harbor pool at a time.
   - Incorporates **report-isolated verifier parsing** (`Nex-N3 L7`), **wire-level model-input capture** (`Roller`), **global `<= 2` trajectories per unique task** across teachers/waves, **component-local failure regeneration** (`ProgramGen`, replayed end-to-end in a clean container with failed turns masked `0.0`), and **three-scope atomic budget caps** (`per_task`, `per_source`, `per_week` counting failed/retried runs in full).
3. **`B2` (Narrow Custom Environment Construction — Post-Week-4 Only)**:
   - Unlocked only when `A0 + B0 + B1` leave an unaddressed high-value gap; builds a single narrow template family using coding-agent sandbox construction (`AutoEnvScaling`), isolated verifiers (`Cowork-Gym`), lightweight `DATC` compatibility filtering (`NexForge`), and traceable **independent `builder_id != blind_solver_id` `L7` blind-solve audits** (any statement edit requires a fresh blind-solve pass).
4. **`B3` (Environment Evolution & RLVR / OPD Reuse)**: Reuses `rlvr_eligible / opd_eligible` Harbor pools for zero-training proxy evolution (`RepoFactory`), rollout-time inline skills (`ZGCM-1.5`), and `OPD` anti-forgetting (`Cowork-Gym`).

---

## 4. Seven Uncompromising Stop-Loss Redlines

1. **Identity, Val-isolation, or per-message `effective_loss_observed` mismatch** $\implies$ hard-block `optimizer.step`.
2. **No unattended scheduling or auto-promotion**: Even after all control-plane gates pass, `champions.json` remains strictly human-approved.
3. **No scaling without cluster Clopper–Pearson certification** (`all_applicable_qualification_gates_passed ∧ n_clusters >= 299 ∧ fa_ucb95 < 0.01`).
4. **Template/stopping/timeout/grader root causes route to `B0-I` or infra fixes**, never to data synthesis.
5. **Two consecutive null rounds on the same axis or any 3-scope budget breach** $\implies$ trigger stop-loss review and archive into `negative_memory`.
6. **Any `H_locked` violation or `L5` diagnostic lineage entering a production ancestor closure** $\implies$ immediate `BLOCK` and checkpoint invalidation.
7. **Anti-Overcleaning Stop Gate ends open-ended data scrubbing only** — it never bypasses `RUNTIME_READY`, human production sign-off, or step-1 tensor verification.
