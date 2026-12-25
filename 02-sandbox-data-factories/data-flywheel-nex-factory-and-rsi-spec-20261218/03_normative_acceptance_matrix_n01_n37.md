# 03 · Normative Offline Acceptance Matrix (`acceptance-matrix/v2.2`: `N01–N37`)

- **Attachment Version**: `acceptance-matrix/v2.2` (`2026-12-18`)
- **Navigation**: [← Specification Overview (`README.md`)](README.md) · [`01 · Nex Deep Dive`](01_nex_data_factory_deep_dive.md) · [`02 · Frontier 2026 Survey`](02_frontier_2026_data_factories_survey.md)

## Execution & Fixture Binding Rules

1. **Dual-Mode Python Invariance**: Every applicable test group must pass identically under standard **`python`** AND optimized **`python -O`** (`PYTHONOPTIMIZE=1`). Validators must never rely on `assert`; all violations raise `ContractV2Error` and emit structured verdict JSON `{command, contract_version, verdict, reason_codes, evidence_digest}`.
2. **Fixture Serialization Classes**:
   - `canonical_json`: Valid JSON fixtures hashed over canonical UTF-8 JSON (`sort_keys=True`, `separators=(",", ":")`).
   - `raw_bytes`: Parser-level adversarial inputs (duplicate JSON keys, `NaN`/`Inf` literals in `N35`) stored byte-for-byte in `.raw` files and hashed directly over the exact bytes fed to the parser (never parse-then-reserialize).
   - `tests/fixtures/contract_v2/manifest.json` binds `(case_id, sub_case_id, fixture_format, fixture_path, input_fixture_digest)` using unique `<sub_case_id>.json|.raw` filenames.
3. **Exact Reason-Code & Branch Matching**: `sorted(set(actual_reason_codes)) == sorted(expected_reason_codes)`; multi-branch cases (`N04`, `N28`, `N34`) assert each `sub_case_id` independently.
4. **Phased Rollout Subsets**:
   - **Pre-`A0` First `optimizer.step` Mandatory Green Set**: `N01–N08`, `N15–N22`, `N35–N37` (19 groups covering member isolation, 3-layer weight ledgers, Gate D, strict parsing, and blocking legacy dual-receipt fallback).
   - **D3–D5 Control-Plane Port Mandatory Green Set**: `N13–N14`, `N29–N34` (8 groups).
   - **Pre-`B1/B2/L5` Activation Mandatory Green Set**: `N09–N12`, `N23–N28` (10 groups).

---

## Complete `N01–N37` Specification Table

| `case_id` | Phase | Minimal Fixture Scenario | `expected_verdict` | `expected_reason_codes` | `expected_side_effects` |
|---|---|---|---|---|---|
| **N01** | Pre-A0 | Physical `Val` shard SHA-256 appears inside `train_allowlist` | `BLOCK` | `["VAL_SHARD_IN_TRAIN_ALLOWLIST"]` | Reject transition to `DATA_READY` |
| **N02** | Pre-A0 | Legacy `v2.1` Arrow receipt bound to `v2.2` release package (broken adjacent-hop digest) | `BLOCK` | `["LINEAGE_LINK_MISMATCH"]` | Reject transition to `DATA_READY` |
| **N03** | Pre-A0 | Only legacy `all_3_gates_passed=true` supplied; independent `gates.{A,B,C,D_expected}` missing | `BLOCK` | `["LEGACY_AGGREGATE_GATE_REJECTED"]` | Reject transition to `DATA_READY` |
| **N04** | Pre-A0 | `N04a`: `D_expected` missing or flag mismatch; `N04b`: `D_effective` missing or live config drift | `N04a: BLOCK`<br>`N04b: BLOCK` | `N04a: ["GATE_D_EXPECTED_VIOLATION"]`<br>`N04b: ["GATE_D_EFFECTIVE_DRIFT"]` | `N04a` blocks `DATA_READY`; `N04b` rolls back to `DATA_READY` & blocks `optimizer.step` |
| **N05** | Pre-A0 | `base_pair_histogram` has `native_mask_reactivated > 0` or `failed_edit_positive_weight > 0` | `BLOCK` | `["PROTECTED_ZERO_WEIGHT_VIOLATION"]` | Reject transition to `DATA_READY` |
| **N06** | Pre-A0 | `base_pair_histogram` missing any of 12 `(mtype, tier)` keys or inconsistent with `export_observation_histogram` | `BLOCK` | `["WEIGHT_LEDGER_INCONSISTENT"]` | Reject transition to `DATA_READY` |
| **N07** | Pre-A0 | `stage6.enabled=true` without sidecar/projection version or with `projection_granularity` exceeding patch capability | `BLOCK` | `["STAGE6_CONTRACT_INVALID"]` | Reject transition to `DATA_READY` |
| **N08** | Pre-A0 | Valid `A0` baseline with `stage6.enabled=false` (all hard gates green, no NLL sidecar) | **`PASS`** | `[]` | Non-degenerate positive control; permit `DATA_READY` |
| **N09** | Pre-B1/B2 | `license: other` without `review_status="VERIFIED"` binding, or `phase="pilot"` claiming `QUALIFIED` | `BLOCK` | `["LICENSE_UNVERIFIED_OR_PILOT_OVERCLAIM"]` | Mark `REJECTED` / block scale-up |
| **N10** | Pre-L5 | Independent isolation attestation shows overlap `> 0` with `overlap_verdict="PASS"`, or `L5a=true, L5b=false` claiming `PASS` | `BLOCK` | `["L5_VERDICT_OR_ISOLATION_CONTRADICTION"]` | Block `L5` clearance |
| **N11** | Pre-L5 | Production `init_from` hits `contaminated_by_L5`, or `promote_ready` cites `L5` proxy scores | `BLOCK` | `["L5_LINEAGE_OR_PROMOTE_CONTAMINATION"]` | Block production training & candidate promotion |
| **N12** | Pre-L5 | New `L5` diagnostic requested when `D_transfer` quota is exhausted (`uses_so_far == max_uses`) | `BLOCK` | `["D_TRANSFER_QUOTA_EXHAUSTED"]` | Reject launch; quota counter unchanged |
| **N13** | D3–D5 | `ring4_directives` sets `auto_apply=true`, or jumps straight to `IMPLEMENTED` without approval / `pr_ref` | `BLOCK` | `["DIRECTIVE_APPROVAL_BYPASS"]` | Reject state transition; ledger untouched |
| **N14** | D3–D5 | Single baseline only (`champion_arm` missing or invalid) attempting to emit `promote_ready` | `BLOCK` | `["SINGLE_BASELINE_PROMOTE_FORBIDDEN"]` | Forbid `promote_ready` generation |
| **N15** | Pre-A0 | Val rows re-serialized into Train (different shard SHA, row count still `75,209`, but member/cluster index overlaps) | `BLOCK` | `["MEMBER_OR_CLUSTER_OVERLAP_DETECTED"]` | Reject transition to `DATA_READY` |
| **N16** | Pre-A0 | `train_allowlist` clean, but `630`-row Val subset omits `strict_subset_of` relation or is missing from `forbidden_for_train_digests` | `BLOCK` | `["VAL_VIEW_RELATION_OR_DENYLIST_VIOLATION"]` | Reject transition to `DATA_READY` |
| **N17** | Pre-A0 | Two messages swap `loss_scale` values (global histogram identical, but per-`(sample_uuid, msg_idx, mtype)` check mismatches) | `BLOCK` | `["PER_MESSAGE_WEIGHT_MISMATCH"]` | Reject transition to `RUNTIME_READY` |
| **N18** | Pre-A0 | Native `loss=False, scale=None` dropped or silently merged into numeric `0.0` bucket | `BLOCK` | `["NULL_SCALE_CLASS_CORRUPTED"]` | Reject transition to `DATA_READY` |
| **N19** | Pre-A0 | Valid `A1` item (`0.7 × 1.2 = 0.84` continuous scale) matching constrained per-shard renormalization within tolerance | **`PASS`** | `[]` | Positive Stage-6 control; permit `A1` `DATA_READY / RUNTIME_READY` |
| **N20** | Pre-A0 | `A1` shard renormalization reactivates native mask, failed-edit zero veto, or alters protected `tier=2.0` weight | `BLOCK` | `["RENORM_CORRUPTED_PROTECTED_TIER"]` | Mark `A1` batch `INVALID` |
| **N21** | Pre-A0 | State is only `DATA_READY` (lacking `RUNTIME_READY` and human sign-off), requesting first `optimizer.step` | `BLOCK` | `["OPTIMIZER_STEP_BEFORE_RUNTIME_READY"]` | Hard-block training launcher |
| **N22** | Pre-A0 | Runtime container/patch/template digest changed while attempting to reuse stale `RUNTIME_READY` canary | `BLOCK` | `["STALE_RUNTIME_CANARY"]` | Auto-rollback to `DATA_READY` & block `optimizer.step` |
| **N23** | Pre-B1/B2 | Only `100` independent clusters × `3` repeated negative controls = `300` runs (`k=0`), claiming `fa_ucb95 < 0.01` by run count (true cluster UCB95 `≈ 2.95%`) | `BLOCK` | `["CLUSTER_INDEPENDENCE_VIOLATED"]` | Block `QUALIFIED` promotion (cap at `PILOT_ONLY`) |
| **N24** | Pre-B1/B2 | Verified license bound to an older `source_snapshot_digest` after upstream snapshot changed | `BLOCK` | `["STALE_LICENSE_SNAPSHOT_BINDING"]` | Invalidate qualification & halt sampling |
| **N25** | Pre-L5 | `L5` diagnostic artifact enters production ancestor closure via LoRA merge, model soup, or distillation teacher | `BLOCK` | `["DERIVED_L5_ANCESTOR_CONTAMINATION"]` | Block training & release |
| **N26** | Pre-L5 | Production checkpoint ancestor lineage is incomplete, cyclic, or unresolvable | `BLOCK` | `["LINEAGE_INCOMPLETE_OR_CYCLIC"]` | Fail-closed `BLOCK` |
| **N27** | Pre-L5 | Missing independent `isolation_attestation` (worker self-reports `accessed=false` only) | `BLOCK` | `["SELF_ATTESTED_ISOLATION_REJECTED"]` | Block `L5` execution |
| **N28** | Pre-L5 | Exactly `1` `D_transfer` quota unit remains while two concurrent requests race to reserve | `N28a (winner): PASS`<br>`N28b (loser): BLOCK` | `N28a: []`<br>`N28b: ["D_TRANSFER_ATOMIC_QUOTA_EXCEEDED"]` | Assert `winner_count == 1` and final `uses_so_far == max_uses` |
| **N29** | D3–D5 | Terminal directive (`REJECTED` or `EXPIRED`) requested to transition to `IMPLEMENTED` | `BLOCK` | `["TERMINAL_DIRECTIVE_MUTATION_FORBIDDEN"]` | Reject mutation; ledger unchanged |
| **N30** | D3–D5 | `proposal` or patch diff modified after human sign-off while attempting to reuse prior `revision` approval | `BLOCK` | `["STALE_APPROVAL_AFTER_MODIFICATION"]` | Invalidate stale approval & block implementation |
| **N31** | D3–D5 | Concurrent writes of identical payload under the same `negative_memory` business ID | **`PASS` *(idempotent)*** | `[]` | Exactly `1` record persisted in `negative_memory.jsonl` |
| **N32** | D3–D5 | Concurrent/subsequent write of *conflicting* payload under an existing `negative_memory` business ID | `BLOCK` | `["NEGATIVE_MEMORY_ID_CONFLICT"]` | Reject conflicting write; original record intact |
| **N33** | D3–D5 | Directive times out to `EXPIRED` and workflow attempts to log `ruled_out` into technical `negative_memory` | `BLOCK` | `["EXPIRED_DIRECTIVE_NOT_TECH_FALSIFICATION"]` | Block technical negative-memory write; log ticket lifecycle only |
| **N34** | D3–D5 | Dual baselines present, but: `N34a` `env_confounded`, `N34b` `valid_pairs` `<` floor or `0`, `N34c` evidence/resume digest mismatch | `N34a/b/c: BLOCK` | `N34a: ["ENV_CONFOUNDED"]`<br>`N34b: ["INSUFFICIENT_VALID_PAIRS"]`<br>`N34c: ["EVIDENCE_OR_RESUME_DIGEST_MISMATCH"]` | Forbid `promote_ready` candidate generation |
| **N35** | Pre-A0 | Raw-bytes adversarial input: duplicate JSON keys, `NaN`/`Inf`, boolean-as-int, negative count, unknown field, or `0/0/0` gate spoofing | `BLOCK` | `["STRICT_SCHEMA_PARSE_FAILURE"]` | Fail-closed parser `BLOCK` |
| **N36** | Pre-A0 | Legacy dual-boolean receipts are `true` while `refinery_receipt/v2` is missing in production launch mode | `BLOCK` | `["LEGACY_GATE_FALLBACK_FORBIDDEN"]` | Refuse production launch |
| **N37** | Pre-A0 | `eval_registry_version` is stale and omits active target evaluation suites | `BLOCK` | `["EVAL_REGISTRY_COVERAGE_STALE"]` | Block data admission & external gain claims |
