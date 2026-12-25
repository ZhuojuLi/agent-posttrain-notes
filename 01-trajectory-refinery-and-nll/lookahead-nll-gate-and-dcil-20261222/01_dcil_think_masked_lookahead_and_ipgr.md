# 01 · Detecting Deferred Conditional Information Loss (DCIL) with Think-Masked Lookahead & QuickXplain-IPGR

> **Snapshot Date**: `2026-12-22` · **Backbone Evaluated**: Dense `Qwen3.8-27B` (Hybrid 48 GDN + 16 Full-Attention, `N0 = 0.0000`) & Shared MoE `Qwen3.8-Flash-Next`  
> **Navigation**: [← Folder Summary (`README.md`)](README.md) · [Track 01 Index](../README.md)  
> **Provenance Note**: Desensitized public edition integrating the Phase 0 pre-registered suite, dual independent architectural & red-team reviews, and Phase 1 (0-GPU) + Phase 2 (dedicated dual-replica `Qwen3.8-27B`) closures. Unpublished per-rollout JSONs and scoring scripts are marked `*(raw run artifact retained locally)*`.

---

## 0. Core Thesis

Compressing a multi-turn agent's historical chain-of-thought (`<think>`) causes silent downstream failures when deleted information is **deferred** (consumed first at future turn $t+k, k \ge 1$), **non-recoverable** from retained prefix or tool observations, and potentially **semantically implicit**. Myopic single-turn likelihood gates ($\Delta\text{NLL}(a_t)$) are structurally blind to such *Deferred Conditional Information Loss (DCIL)*. By leveraging completed historical trajectories available during offline SFT curation, **Think-Masked Lookahead ($S_{\text{LA}}^{\neg\text{th}}$)**—measuring null-calibrated local NLL spikes strictly over future tool *action payload* tokens while stripping unmodified future `<think>` blocks to block teacher-forced self-healing—recovers strong cross-turn detection signal whenever the scoring endpoint satisfies **zero-jitter determinism ($N_0 \approx 0$)**, and pairs with **Spike-Guided QuickXplain-IPGR** for guaranteed subset-minimal offline predicate restoration.

---

## 1. Problem Formulation, Failure Taxonomy ($F_1$–$F_3$) & Motivating Forensics

### 1.1 Formal Definition: Delayed Conditional Information Loss (DCIL)

Consider an executed multi-turn agent trajectory $\tau = (x_0, r_1, a_1, o_1, \dots, r_T, a_T, o_T)$, where at turn $t$, $r_t$ is internal reasoning (`<think>`), $a_t$ is the emitted tool action/code, and $o_t$ is the environment observation. Let $h_{<t} = (x_0, r_1, a_1, o_1, \dots, o_{t-1})$ denote prior history and $c_t = \mathcal{C}(r_t)$ a compressed version of $r_t$ deleting span set $\Delta_t = r_t \setminus c_t$.

The **turn-$k$ Delayed Conditional Information Loss** ($k \ge 1$) of compression $r_t \to c_t$ on future action $a_{t+k}$ under policy $P_\theta$ is defined as:

$$
\text{DCIL}_k(\tau; r_t \to c_t) \;\triangleq\; \sum_{j \in \mathcal{A}_{t+k}} \Big[ -\log P_\theta\!\big(a_{t+k,j} \mid h_{<t}, c_t, a_t, o_t, \dots, \tilde{r}_{t+k}, a_{t+k,<j}\big) + \log P_\theta\!\big(a_{t+k,j} \mid h_{<t}, r_t, a_t, o_t, \dots, \tilde{r}_{t+k}, a_{t+k,<j}\big) \Big]
$$

where $\mathcal{A}_{t+k}$ indexes **action parameter and code payload tokens only** (strictly excluding future `<think>` style tokens and XML/JSON tool-call wrapper tags), and $\tilde{r}_{t+1\dots t+k}$ denotes either unmodified future thinking (raw lookahead) or masked empty thinking $\tilde{r} = \varnothing$ (**Think-Masked Lookahead**, §2.2).

**Structural blindness of single-turn gates**: Any gate inspecting only $\Delta\text{NLL}(a_t)$ evaluates $k=0$. Whenever a deleted decision in $\Delta_t$ is first consumed at $k \ge 1$ (e.g., an interface contract or geometric scale derived during exploration and coded three turns later), $\mathbb{E}[\Delta\text{NLL}(a_t)] = 0$ identically.

### 1.2 Mechanistic Failure & Confound Taxonomy ($F_1$–$F_3$)

| Code | Failure / Confound Class | Mechanism | Empirical Evidence in This Study |
|---|---|---|---|
| **$F_1$** | **Dilution & Tail Washout** | Localized parameter loss ($L \approx 2$–$30$ tokens) averaged over a long action ($N \approx 10^3$–$10^4$ tokens) vanishes as $O(L/N)$. | Pilot 0 (`X19`: `a0_mean = -0.0022`, `u1_act_mean` collapses to `0.517` for $n_{\text{tok}} \ge 30$ while localized window peaks spike `+1.12` nats/tok). |
| **$F_{2a}$** | **Future-`<think>` Style Drift** | Scoring $\Delta\text{NLL}$ over future *thinking* tokens measures phrasing divergence rather than functional action loss. | Pilot 0 (`u1_u5_think.top5 = 0.260`, anti-correlated); Exp 1 (`u1_think_mean = 0.54–0.55`). |
| **$F_{2b\text{-th}}$** | **Teacher-Forced Future-`<think>` Self-Healing** | Retaining unmodified future `<think>_{t+1..t+k}` in the teacher-forced prefix re-injects deleted specs right before $a_{t+k}$, absorbing surprise before action tokens are scored. | Exp 1 ($k \in \{4,5\}$: raw $S_{\text{LA}}$ decays to `0.596`, whereas Think-Masked $S_{\text{LA}}^{\neg\text{th}}$ jumps **`+23.4 pp` to `0.830`**; overall `M1 vs M5` `+11.25 pp`, 95% CI `[+2.08, +20.73] pp`). |
| **$F_{2b\text{-obs}}$** | **Observation Re-Grounding** | Deleted entities returned verbatim in intervening observations $o_{t..t+k-1}$ (`M3`) are legitimately recovered from environment history without conditional loss. | Exp 1 (`obs-masked` ablation raises $S_{\text{LA}}$ by `+0.42` on `M3` [$n=6$] and `+0.60` on `M1`); Exp 2 (`Full-Obs` SWE `0/100` severe losses). |
| **$F_{3a}$** | **Online Cost-Shifting (Re-Read Self-Healing)** | In interactive environments with queryable tools, unprotected compression can preserve final pass rate by paying extra tool re-read calls and steps. | Exp 3 v1 (`P1`: `+18.7%` overall / `+66.7%` `P0-2/2` rereads); Exp 3 v2 (`P0-3/3`: `P4` cuts API re-reads **`-26.19%`** vs `P0`, `p = 0.0146`). |
| **$F_{3b}$** | **Offline-Safe / Online-Fail Blind Spot** | Offline teacher-forced scoring inspects only the recorded reference branch and cannot guarantee recovery along divergent online rollouts. | Exp 3 v2 (`P0 >= 0.5` solvable tasks: offline-safe fail **`7.62% (8/105)`** vs flagged **`16.00% (36/225)`**, exact Fisher **`p = 0.0380`**). |

### 1.3 Qualitative Motivating Forensics from 3D Verbatim Pruning (Pilot 0)

> **Scope Guardrail**: Prior 3D verbatim pruning pilots (`N=20`, [Part III](../latestop-replay-kl-gdn-2x2-and-3d-pruning-falsification-20261221/README.md), `-15.5%` tokens, `0/380` current-turn `256`-token hunk alarms, `10/20` blind-audit failures; `Pilot 0c` leak-free task-disjoint `SEDG_scoped = 0.7100`, `95% CI [0.465, 0.915]`) are used strictly as **qualitative mechanistic motivation**, never as headline statistical claims.

Two verified cases illustrate why cross-turn action-only local scanning is required:
1. **`X19` (Localized Deferred Parameter Spike in a `165,526`-Token Trace)**: Current-turn gates showed zero reaction (`a0_mean = -0.0022`, `a0_hunk256 = +0.0046`), yet among the top-5 most-surprised tokens in future turn `u1`'s code payload, **3/5 landed verbatim on the deleted bush scale parameters** (`'3' +1.123` in `0.30`, `' seed' +0.771` adjacent to `s=0.34`, `'4' +0.732` in `0.24`).
2. **`X16` (Zero-Literal-Overlap Implicit Semantic Dependency)**: Deleted reasoning sentences analyzed whether `DejaVu Sans Bold 110mm` width (`790mm`) would overflow a `650mm` inner frame. Neither a blind LLM judge (`PASS` false negative) nor our 0-GPU AST def-use graph (`SEDG = 0.00`) flagged any dependency, yet future `u1` lookahead spiked directly on the font-metrics measurement call (`'bb' +1.005`, `'text' +0.888`, `'len' +0.500` in `ft.getbbox`/`ft.getlength`).

---

## 2. Mathematical Methodology & Theoretical Guarantees

### 2.1 Calibrated Multi-Window Lookahead Statistic ($S_{\text{LA}}$)

To eliminate dilution ($F_1$), action-length confounding ($n_{\text{tok}}$), and multiple-window false-alarm inflation, we construct a three-level null-calibrated scan statistic fitted strictly on held-out `dev` benign deletions:

1. **Bit-Exact Suffix Token Alignment**: One forward pass on $\tau_{\text{orig}}$ (cached) and one on $\tau_{\text{cand}}$ extract `prompt_logprobs` token IDs; every future turn $k \in \{1,\dots,5\}$ is parsed directly inside the bit-exact suffix (`100.0%` token-ID equality asserted per scored position, excluding XML tool-call syntax tags).
2. **$N_0$ Jitter Floor & $N_1$ Category $\times$ Entropy Standardization**:
   - Measure $\varepsilon_{\text{num}}$ from identical-prompt repeat passes ($N_0$: $\tau_{\text{orig}}$ vs. $\tau_{\text{orig}}$), capped at $\min(\max(p_{99}, 10^{-4}), 0.05)$.
   - Rectify per-token surprise $\delta_i^+ = \max(\Delta\text{NLL}_i - \varepsilon_{\text{num}}, 0)$ and standardize via `dev`-fitted $(\hat{\mu}_{c,b}, \hat{\sigma}_{c,b})$ stratified by token category $c \in \{\text{number, identifier, keyword\_punct, string\_other}\}$ and baseline `orig_nll` bucket $b$ (edges `0.05, 0.25, 1.0`):
     $$
     \zeta_i = \frac{\delta_i^+ - \hat{\mu}_{c(i), b(i)}}{\hat{\sigma}_{c(i), b(i)}}.
     $$
3. **Multi-Scale Sliding Scan & $M_{\text{eff}}$-Bucketed Harmonic Mean $p$-Value**:
   - Over pre-registered grid $(k, w) \in \{1,2,3,4,5\} \times \{16,32,64\}$ (15 window tests on action payload tokens only), compute scan maxima:
     $$
     W_{k,w} = \max_s \frac{1}{\sqrt{w_{\text{eff}}}}\sum_{j=s}^{s+w_{\text{eff}}-1} \zeta_j, \qquad M_{\text{eff}} = \max\!\big(1, |\mathcal{A}_{t+k}| / w_{\text{eff}}\big).
     $$
   - Map $W_{k,w}$ to upper-tail empirical $p$-value $p_{k,w}$ against `dev` $N_1$ benign deletions stratified by $M_{\text{eff}}$ bucket (`<2, 2–8, 8–32, >=32`) with Laplace smoothing and exponential tail extrapolation, then aggregate via negative-log Harmonic Mean $p$-value (valid under arbitrary inter-window correlation):
     $$
     S_{\text{LA}} \;=\; -\log \text{HMP}\!\left(\{p_{k,w}\}_{k \in [1..5],\, w \in \{16,32,64\}}\right) \;=\; -\log\!\left(\frac{|\mathcal{G}|}{\sum_{(k,w)\in\mathcal{G}} p_{k,w}^{-1}}\right).
     $$

### 2.2 Think-Masked Lookahead ($S_{\text{LA}}^{\neg\text{th}}$)

In standard teacher-forced scoring of a compressed turn-$t$ trace, future turns $t+1\dots t+5$ still contain their unmodified original `<think>_{t+k}` blocks, which frequently restate deleted identifiers or constraints right before $a_{t+k}$ and heal $\Delta\text{NLL}(a_{t+k})$.

**Think-Masked Lookahead ($S_{\text{LA}}^{\neg\text{th}}$)** strips future `<think>_{t+1\dots t+5}` from *both* $\tau_{\text{orig}}$ and $\tau_{\text{cand}}$ while keeping all tool actions $a_{t\dots t+5}$ and environment observations $o_{t\dots t+4}$ intact (refitting the $N_1$ calibrator on `dev30` under the same masking). Removing future `<think>` tokens simultaneously **eliminates horizon decay** and **cuts scoring wall time by `-15.4%`** (`785s` vs. `928s` on Exp 1).

> **Transparent Pre-Registration Note**: `u1_no_think` was pre-registered as a self-healing ablation; promoting full-horizon `strip_future_think=True` to the primary detector on `test120` was a mechanistically derived post-ablation upgrade recalibrated strictly on `dev30` (and subsequently confirmed on a fresh Phase 2 run and independent `cal30_extra`).

### 2.3 Proposition 1: Local Scan SNR Lower Bound & Endpoint Determinism Condition

Suppose deleting $\Delta_t$ induces localized conditional information loss $I_{\text{loc}} = \sum_{j \in \mathcal{S}} \Delta_j > 0$ over a future action span $\mathcal{S}$ of length $|\mathcal{S}| = L$ inside an action of length $N \gg L$, while background tokens have per-token variance $\sigma_{\text{bg}}^2 + \sigma_{\text{num}}^2$ (benign contextual drift $\sigma_{\text{bg}}^2$ plus endpoint numerical/routing jitter $\sigma_{\text{num}}^2$):

- **Whole-action mean NLL** decays to zero with action length:
  $$
  \text{SNR}_{\text{mean}} = \frac{I_{\text{loc}} / N}{\sqrt{(\sigma_{\text{bg}}^2 + \sigma_{\text{num}}^2)/N}} = \frac{I_{\text{loc}}}{\sqrt{N(\sigma_{\text{bg}}^2 + \sigma_{\text{num}}^2)}} = O\!\left(N^{-1/2}\right) \to 0.
  $$
- **Localized window scan ($w \approx L$)** achieves:
  $$
  \text{SNR}_{\text{scan}}(w) = \frac{I_{\text{loc}}}{\sqrt{w(\sigma_{\text{bg}}^2 + \sigma_{\text{num}}^2)}}, \qquad \tau_{\text{EVD}} \approx \sqrt{2 \log(N/w)},
  $$
  requiring $I_{\text{loc}} \gtrsim \sqrt{2 w (\sigma_{\text{bg}}^2 + \sigma_{\text{num}}^2) \log(N/w)}$ for detection at fixed FPR.

**Two empirical consequences**:
1. **Horizon-dilution invariance**: Scan SNR degrades only as $O(\sqrt{\log N})$ rather than $O(\sqrt{N})$, yielding a $\sqrt{N / (w \log(N/w))}$ gain over mean NLL.
2. **Endpoint Determinism Prerequisite**: Whenever $\sigma_{\text{num}}$ approaches the single-sentence perturbation scale ($I_{\text{loc}} \sim 0.3$–$1.2$ nats), $\text{SNR}_{\text{scan}}$ falls below $\tau_{\text{EVD}}$ at every window width. Zero-jitter scoring ($N_0 \approx 0$) is therefore an operational prerequisite.

### 2.4 Algorithm 1 & Proposition 2: Spike-Guided QuickXplain-IPGR

Naive Leave-One-Out (`LOO`) tests each candidate span $u \in D$ ($|D|=M$) individually in $O(M)$ passes, failing catastrophically on **OR-backup pairs** (`M6`: two spans $\{A,B\}$ stating the same deferred spec, where deleting $A$ alone or $B$ alone is safe while deleting $\{A,B\}$ jointly fails).

**Spike-Guided QuickXplain-IPGR**:
1. *(Optional Hybrid pre-lock)* Pre-lock 0-GPU `SEDG_strict` unique-source high-IDF spans $L_0 \subseteq D$.
2. Delete all remaining candidates $A = D \setminus L_0$ simultaneously and score $S_{\text{LA}}^{\neg\text{th}}(A)$ in **1 pass**; if $S_{\text{LA}}^{\neg\text{th}}(A) \le \theta$, **terminate immediately** ($O(1)$ clean fast-path).
3. While $S_{\text{LA}}^{\neg\text{th}}(A) > \theta$ and $A \neq \varnothing$:
   - Decode top-spiking action tokens at peak turn $k^*$ (0 extra GPU) and rank $A = (u_0, \dots, u_{m-1})$ by overlap with the spiking window.
   - **Fast-path**: test $A \setminus \{u_0\}$; if $\le \theta$, lock $u_0$ and terminate.
   - **Prefix binary search**: maintain invariant $\text{UNSAFE}(A \setminus \{u_0\dots u_{\text{lo}-1}\})$ and $\text{SAFE}(A \setminus \{u_0\dots u_{\text{hi}-1}\})$ from $\text{lo}=1, \text{hi}=m$ (since $S_{\text{LA}}^{\neg\text{th}}(\varnothing) = 0 \le \theta$). Bisect $\text{mid} = \lfloor(\text{lo}+\text{hi})/2\rfloor$ until $\text{hi}-\text{lo}=1$; lock $u_{\text{lo}}$, remove it from $A$, and re-evaluate $S_{\text{LA}}^{\neg\text{th}}(A)$.

**Proposition 2 (Termination, Subset-Minimality & Complexity Boundaries)**:
Let $\phi(S) = \mathbb{I}[S_{\text{LA}}^{\neg\text{th}}(S) \le \theta]$ with $\phi(\varnothing) = 1$.
- **Unconditional Finite Termination**: Each outer iteration shrinks $|A|$ by 1 and re-verifies $\phi(A_{\text{final}}) = 1$, terminating in at most $O(M \log M)$ passes even if $\phi$ is non-monotone.
- **Subset-Minimal (Not Cardinality/Character-Minimum) Restoration**: Under monotonicity ($S_1 \subseteq S_2 \land \phi(S_2) \Rightarrow \phi(S_1)$), IPGR locks a **subset-minimal** restoration set of size $r$ in $O(1 + r \log M)$ passes. Subset-minimality does *not* guarantee minimum character count when alternative backup spans have unequal lengths.

---

## 3. Experiment 1 + Phase 2 Supplements: Controlled 6-Mechanism Detection & Calibration

### 3.1 Split Construction & Integrity Disclosures

Constructed from decontaminated public multi-turn SWE trajectories (`nvidia/Open-SWE-Traces`, `NVIDIA Nemotron-SWE`, `SWE-at-Scale`; `0` overlap across recorded `repo_cluster`, `effective_task_hash`, `uuid`, and `source_uuid`):
- `dev30`: `30` trajectories (`10/10/10`, `19` repo clusters) — fits $(\hat{\mu}_{c,b}, \hat{\sigma}_{c,b})$, $N_1$ tables, and TF-IDF.
- `cal30_extra` *(Phase 2 OOS calibrator)*: `30` disjoint trajectories (`10/10/10`, `30` independent repos, `90` `N1` benign spans, `0` overlap with `dev30` and `test120`) — sets finite-sample split-conformal threshold $\theta$.
- `test120`: `120` trajectories (`40/40/40`, `93` repo clusters; `91/120 = 75.8%` far-horizon $k \ge 2$).
- **Audit Disclosures**: (i) `5/19` dev and `42/93` test repo clusters use package-path or issue-prefix proxies; (ii) `M1` extracts rule-defined unique-source literal entities while `M5` excludes future-overlapping entities, so static `SEDG_scoped` (`0.9833*`) recovers the construction rule by design on `M1 vs M5` and cannot estimate natural causal accuracy; (iii) Phase 0 `M2` (`n=110`) exhibited a paraphrase length imbalance (`133.3` vs. `90.0` chars, `del_chars = 0.9045`), which was completely eliminated in Phase 2 **`M2 v2`** (`n=108`, `del_chars = 0.5000`, §3.3).

### 3.2 Main Detection Results on `test120` (3,000-Bootstrap Repo-Clustered 95% CIs)

`Paired Win` denotes within-trajectory $P(S_{\text{pos}} > S_{\text{neg}}) + 0.5 P(=)$.

| Method | `M1 vs M5` All (`n=120`) Paired Win [95% CI] | `M1 vs M5` Far $k\ge 2$ (`n=91`) Paired Win [95% CI] | `M1 vs M4` Same-Value Decoy (`n=116`) Paired Win [95% CI] | `M6` Backup Pair `delAB vs delA/B` (`n=21`) |
|---|---:|---:|---:|---:|
| **Length Controls** | | | | |
| `u1_u5_act_n_tok` (action token len) | `0.5000` (exact) | `0.5000` (exact) | `0.5000` (exact) | `0.5000` |
| **Myopic / Single-Turn Baselines** | | | | |
| `a0_mean` (Dense `27B` `¬th`) | `0.4750 [0.390, 0.561]` | `0.4396 [0.345, 0.531]` | `0.4914 [0.400, 0.583]` | `0.476 / 0.429` |
| `a0_hunk256` (Dense `27B` `¬th`) | `0.4667 [0.376, 0.555]` | `0.4286 [0.333, 0.526]` | `0.4914 [0.400, 0.583]` | `0.476 / 0.429` |
| `Stepwise-PPL` (`a0 + u1_th`) | `0.4750 [0.384, 0.565]` | `0.4615 [0.361, 0.563]` | `0.4310 [0.348, 0.518]` | `0.524 / 0.476` |
| `ASAP` (`u1..u5` first-8 tok) | `0.4667 [0.384, 0.556]` | `0.4725 [0.378, 0.573]` | `0.4483 [0.356, 0.545]` | `0.619 / 0.476` |
| **0-GPU Static & Dense Retrieval** | | | | |
| `TFIDF_cos` (`dev`-fitted IDF) | `0.7917 [0.718, 0.861]` | `0.8022 [0.716, 0.881]` | `0.5517 [0.460, 0.636]` | `0.548 / 0.881` |
| `BGE-M3` `fut_sim` (CPU) | `0.7917 [0.719, 0.863]` | `0.8571 [0.777, 0.928]` | `0.5603 [0.455, 0.656]` | `0.429 / —` |
| `SEDG_scoped` *(rule-circular on M1)* | `0.9833* [0.965, 0.996]` | `0.9890* [0.971, 1.000]` | `0.9052* [0.850, 0.951]` | `0.952* / 0.952*` |
| **Lookahead-NLL Variants** | | | | |
| `u1_u5_act_mean` (Dense `27B` `¬th`) | `0.6417 [0.567, 0.718]` | `0.6154 [0.525, 0.706]` | `0.5345 [0.445, 0.626]` | `0.762 / 0.714` |
| `S_LA_u1` ($k=1$ only, Dense `27B` `¬th`) | `0.5667 [0.488, 0.651]` | `0.4835 [0.396, 0.576]` | `0.5345 [0.448, 0.624]` | `0.786 / 0.833` |
| $S_{\text{LA}}$ (Dense `27B`, **unmasked**) | `0.6958 [0.617, 0.777]` | `0.6758 [0.588, 0.763]` | `0.6724 [0.585, 0.762]` | `0.762 / 0.738` |
| **$S_{\text{LA}}^{\neg\text{th}}$ (Dense `27B`, Think-Masked)** | **`0.8083 [0.744, 0.874]`** | **`0.7912 [0.713, 0.872]`** | **`0.6897 [0.608, 0.764]`** | **`0.810 / 0.857`** |
| $S_{\text{LA}}$ (Shared MoE `Flash-Next`, high $N_0$) | `0.5750 [0.492, 0.658]` | `0.5604 [0.461, 0.659]` | `0.5776 [0.486, 0.667]` | `0.571 / 0.476` |

- **Curing Horizon Self-Healing ($F_{2b\text{-th}}$)**: Unmasked $S_{\text{LA}}$ decays with distance ($k=1$: `0.759` $\to$ $k \in \{2,3\}$: `0.761` $\to$ $k \in \{4,5\}$: **`0.596`**), whereas $S_{\text{LA}}^{\neg\text{th}}$ eliminates horizon decay ($k=1$: `0.862` $\to$ $k \in \{2,3\}$: `0.750` $\to$ $k \in \{4,5\}$: **`0.830`**, **`+23.4 pp`**) and improves exact 5-way turn localization from `53.3% (64/120)` to `63.3% (76/120)` (`±1` turn: `70.8% → 80.0%`).
- **Length Residualization Controls (`M1 vs M5`)**: $S_{\text{LA}}^{\neg\text{th}}$ survives OLS residualization on `del_chars` (**`0.750 [0.680, 0.822]`**), OLS residualization on `shift_tokens` (**`0.617 [0.531, 0.711]`**, zero-shift intercept **`+2.431 [+1.240, +3.856]`**), tight char-matching `|Δchars| <= 20` (`n=93`: **`0.774 [0.698, 0.855]`**), and strictly reversed-char pairs (`M1 <= M5` chars, `n=50`: **`0.780 [0.674, 0.875]`**).
- **Serial `concurrency=1` MoE $N_0$ Check**: `269` strictly serial requests (`0` timestamp overlap, `21,312` token pairs) on the shared `Flash-Next` pool confirmed persistent repeat-pass tail jitter (`p99 = 0.4781` unmasked / `0.5780` masked, `max = 5.04–5.80`) and `0.6000` paired win on a 30-case balanced slice (vs. Dense `27B` `0.8333` with `N0 = 0.0000`), ruling out client-side batch concurrency while keeping shared-server traffic and MoE kernels explicitly scoped.

### 3.3 Strict Iso-Length `M2 v2` (`n = 108`) & Multi-Sentence Dose-Response (`46` Pairs)

Rebuilt in Phase 2 using a single symmetric arm-blind paraphrase prompt, equal-sized forbidden entity lists, verified `0` literal/AST/regex overlap (`SEDG == 0`), complete-sentence guards, and strict character/token parity (`max |Δchars| = 9 <= 10`, `del_chars` paired = **`0.5000`**, `shift_tokens` paired = **`0.5000`**):

| Method (`M2 v2`, `n=108` pairs, `85` clusters, `N0 = 0.0`) | Raw Paired Win [95% CI] | Unpaired AUROC [95% CI] | OLS Resid(`del_chars` / `shift_tok`) Paired | Exact Sign-Flip `p` (Mean `Δ`) | Emp `TPR@5%` | `@cal30_conf95` TPR / FPR |
|---|---:|---:|---:|---:|---:|---:|
| **`del_chars` / `shift_tokens` controls** | `0.5000` / `0.5000` | `0.4966` / `0.5269` | — | — | `0.046` / `0.037` | — |
| **CPU `SEDG_strict` / `SEDG_scoped`** | `0.5000 [0.500, 0.500]` | `0.5000` | — | — | `0.0000` | — |
| **CPU `TFIDF_cos`** | `0.5648 [0.463, 0.664]` | `0.5581` | — | — | `0.0556` | — |
| **CPU `BGE-M3` `fut_sim`** | `0.6111 [0.519, 0.699]` | `0.6249 [0.554, 0.693]` | — | — | `0.0926` | — |
| **`27B` Think-Masked ($S_{\text{LA}}^{\neg\text{th}}$)** | **`0.6111 [0.525, 0.697]`** | `0.5738 [0.524, 0.626]` | **`0.6296` / `0.6111`** | **`p = 0.0004`** (`+0.869`) | `0.1111` | `8.33% / 3.70%` |
| **`27B` Unmasked ($S_{\text{LA}}$)** | **`0.6389 [0.556, 0.717]`** | **`0.6256 [0.574, 0.679]`** | **`0.6481` / `0.6667`** | **`p = 0.0001`** (`+0.693`) | `0.0833` | `16.67% / 7.41%` |

**Multi-Sentence `M2 v2` Dose-Response (`46` Pairs across `18` Disjoint Trajectories: `{Dose 1: 18, Dose 2: 18, Dose 3: 10}`)**:

| Detector | Dose 1 (`n=18`) Paired / Unp / Emp `TPR@5%` | Dose 2 (`n=18`) Paired / Unp / Emp `TPR@5%` | Dose 3 (`n=10`) Paired / Unp / Emp `TPR@5%` | Dose 3 Exact Sign-Flip `p` |
|---|---|---|---|---:|
| **`27B` Think-Masked ($S_{\text{LA}}^{\neg\text{th}}$)** | `0.6111` / `0.6327` / `11.1%` | `0.6667` / `0.6636` / `11.1%` | **`0.8000` / `0.8200` / `50.0%`** | **`p = 0.0137`** (`+1.607`) |
| **`27B` Unmasked ($S_{\text{LA}}$)** | `0.7778` / `0.7099` / `11.1%` | `0.5000` / `0.5679` / `11.1%` | `0.7000` / **`0.5800` / `0.0%`** | `p = 0.9922` (`-0.010`) |
| **CPU `BGE-M3` `fut_sim`** | `0.5556` / `0.5586` / `5.6%` | `0.5000` / `0.5710` / `0.0%` | `0.8000` / `0.6800` / `30.0%` | — |
| **CPU `SEDG_strict`** | `0.5000` / `0.5000` / `0.0%` | `0.5000` / `0.5000` / `0.0%` | `0.5000` / `0.5000` / `0.0%` | — |

- **Honest Interpretation**: Eliminating the length shortcut proves a **real, non-length semantic signal** (`p <= 0.0004`, significantly beating `SEDG_strict = 0.5000`), while at single-sentence 15-word perturbation scale Dense `27B` lookahead ties CPU `BGE-M3 fut_sim` (`0.6111`) and does not pass G2 (`ΔTPR@5% >= +20 pp`). Across all dose-response pairs, Think-Masked climbs monotonically to **`0.8000` paired / `0.8200` unpaired** at Dose 3 while Unmasked suffers benign-tail inflation (`0.5800` unpaired / `0.0%` emp TPR@5%); within the `ge3 (n=10)` trajectories possessing all 3 doses, Dose 1 already started high (`0.90 / 0.81`) and Dose 2 peaked (`1.00 / 0.84`), so the full-pair monotonic curve combines multi-sentence SNR gain with subset composition.

### 3.4 Real Out-of-Sample Split-Conformal Calibration (`cal30_extra` $\to$ Dual `test120`)

| Think-Masked $S_{\text{LA}}^{\neg\text{th}}$ Threshold (`dev30` fit $\to$ `cal30_extra` OOS) | $\theta$ | Fresh Phase 2 `test120`: `M5` FPR / `M4` Decoy FPR / `M1` TPR | Original Exp 1 `test120`: `M5` FPR / `M4` Decoy FPR / `M1` TPR |
|---|---:|---|---|
| **`cal30_all_n1_conformal95`** *(finite-sample split-conformal)* | **`3.7726`** | **`3.33%` (`4/120`) / `7.76%` (`9/116`) / `25.00%` (`30/120`)** | **`5.00%` (`6/120`) / `8.62%` (`10/116`) / `27.50%` (`33/120`)** |
| `cal30_primary_m5_conformal95` | `3.8831` | `3.33%` (`4/120`) / `7.76%` (`9/116`) / `25.00%` (`30/120`) | `5.00%` (`6/120`) / `7.76%` (`9/116`) / `26.67%` (`32/120`) |
| `cal30_all_n1_p95` | `3.1779` | `5.83%` (`7/120`) / `10.34%` (`12/116`) / `38.33%` (`46/120`) | `7.50%` (`9/120`) / `12.07%` (`14/116`) / `36.67%` (`44/120`) |
| `dev_insample_p95_ref` *(biased in-sample reference)* | `3.0225` | `7.50%` (`9/120`) / `15.52%` (`18/116`) / `40.00%` (`48/120`) | `9.17%` (`11/120`) / `14.66%` (`17/116`) / `39.17%` (`47/120`) |

Split-conformal calibration (`theta = 3.7726`, zero test leakage) brings **both** benign `M5` FPR (`3.33%–5.00% <= 5%`) and same-value decoy `M4` FPR (`7.76%–8.62% <= 10%`) strictly below nominal bounds across both `test120` evaluations.

---

## 4. Combinatorial Restoration: QuickXplain-IPGR vs. $O(M)$ LOO vs. $2^5$ Exhaustive Oracle

> **Predicate Scope**: Safety ($S_{\text{LA}}^{\neg\text{th}} \le \theta = 3.0789$) is evaluated relative to the **same offline detector predicate**, validating combinatorial search correctness and forward-pass efficiency (end-to-end live execution is evaluated separately in §5.2).

| Pool | Method | Offline Safe Rate [95% CP CI] | Logged Candidate Forwards *(incl. LOO joint check)* | Mean Candidate Char Deletion % | Exact Oracle Subset Match | Mean Char Ratio to Oracle |
|---|---|---:|---:|---:|---:|---:|
| **`M=6`, `N=25`** *(21 M6 pairs)* | `O(M)` LOO | `16/25 = 64.0%` `[42.5%, 82.0%]` | `6.00` *(actual `6.96`)* | `76.01%` *(unsafe on 36%!)* | — | — |
| | `QuickXplain-IPGR` | **`25/25 = 100.0%`** `[86.3%, 100%]` | `5.60` *(max 19)* | `67.64%` | — | — |
| | `Hybrid-IPGR` | **`25/25 = 100.0%`** `[86.3%, 100%]` | **`3.24`** *(max 14; 10/25 = 1 fwd)* | `63.63%` | — | — |
| **`M=5`, `N=12`** *(12 M6 pairs)* | `O(M)` LOO | `8/12 = 66.7%` `[34.9%, 90.1%]` | `5.00` *(actual `6.00`)* | `70.93%` *(unsafe on 33%!)* | — | — |
| | `QuickXplain-IPGR` | **`12/12 = 100.0%`** `[73.5%, 100%]` | `4.33` *(max 13)* | `66.46%` | **`9/12 (75.0%)`** | **`93.14%`** |
| | `Hybrid-IPGR` | **`12/12 = 100.0%`** `[73.5%, 100%]` | **`2.58`** *(max 9; search space = 31)* | `58.78%` | — | — |

- **Statistical Significance**: On `M=6, N=25`, all 9 discordant cases favor IPGR over LOO (**`9:0`**, exact two-sided McNemar **`p = 0.00391`**).
- **Honest Boundaries**: Exact subset match (`9/12 = 75.0%`) is below the pre-registered `85%` gate because QuickXplain guarantees subset-minimality rather than character-minimum optimality (`T041/T042/T052` achieved `0.731/0.696/0.750` char ratios, yielding **`93.14%`** mean character efficiency). Across 21 `M6` backup pairs, IPGR locked `0/1/2` of $\{A,B\}$ in `11/5/5` cases.

---

## 5. Ecological Validity & Scope Boundaries: Full-Obs SWE (Exp 2) & Powered AppWorld (Exp 3 v2)

### 5.1 Experiment 2 + Track 2A v2: Natural Compression on Full-Observation SWE (`400` Trials)

- **Context-Blind Judge Hallucination Trap**: An initial LLM judge seeing `orig_th[:4500]`, `comp_th[:4500]`, and future actions *without* earlier prefix/tool observations labeled `185/400 (46.2%)` natural compressions as `FAIL`, against which $S_{\text{LA}}^{\neg\text{th}}$ scored `AUROC = 0.4647`. Case forensics showed that deleted identifiers (`PAGINATION_MODEL`, `.yamllint.yaml`, `primaryKey`) were **already verbatim in retained tool observations**.
- **Track 2A v2 Strict Causal Temporal Audit (`obs_{<first_k}`, `0/100` Truncation, 4th-Family `claude-sonnet-5-5`)**: Checking entity availability strictly prior to first use with zero field truncation confirmed **`0/100 (0.0%)` severe non-redundant losses (`severity >= 2`)** on both `C1` and `C3` natural compressors (`true_conditional_loss`: `2/100` on `C1` [descriptive $S_{\text{LA}}^{\neg\text{th}}$ AUROC `0.6020`], `5/100` on `C3` [`0.6274`]; `severity >= 1`: `5/100` [`0.7305`] and `6/100` [`0.6826`]). In full-observation SWE regimes, retained raw file reads provide massive natural redundancy.

### 5.2 Experiment 3 v2: Powered Live Counterfactual Branching on AppWorld (`40 × 6 × 3 = 720` SQLite Rollouts)

In `Regime 3B` (historical observations `>250` chars compacted, most recent observation verbatim), we replayed `40` deterministic AppWorld tasks (`19/19` scenarios) to `t_fork` in isolated SQLite sandboxes and rolled out `Qwen3.8-27B` across `6` compression policies × `3` paired seeds = **`720` live DB executions (`0` infra errors)** using OOS **`theta = 3.1779`**, `ipgr_max_iters = 20`, and **strict `P5 → P4` token-level matching** (`35/40` exact 0-token ties, `max |Δ| = 1` token, `mean |Δ| = 0.125` token):

| Policy (`n=120` live rollouts each, `theta=3.1779`) | Mean Comp. Ratio | Mean Offline $S_{\text{LA}}^{\neg\text{th}}$ | Offline-Safe Tasks | Live DB `Pass@1` [95% CP CI] | Pass `extra<=0` / `extra<=1` | Mean Extra Steps | Mean Reread APIs *(All / `P0-3/3`)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P0_uncompressed` | `0.00%` | `0.000` | `40/40 (100%)` | `66/120 = 55.00%` `[45.7%, 64.1%]` | `20.83%` / `30.83%` | `+1.992` | `2.733` / `1.750` |
| `P1_unprotected` | `53.50%` | `6.939` | `2/40 (5.0%)` | `71/120 = 59.17%` `[49.8%, 68.1%]` | `19.17%` / `25.83%` | `+2.342` | `2.683` / `1.896` |
| `P2_SEDG_locked` | `51.25%` | `4.899` | `2/40 (5.0%)` | `69/120 = 57.50%` `[48.2%, 66.5%]` | `17.50%` / `29.17%` | `+2.233` | `2.692` / `—` |
| `P3_IPGR_locked` | `39.54%` | `4.170` | `30/40 (75.0%)` | `66/120 = 55.00%` `[45.7%, 64.1%]` | `21.67%` / `28.33%` | `+2.150` | `2.842` / `—` |
| **`P4_Hybrid_locked`** | **`38.71%`** | **`3.935`** | **`30/40 (75.0%)`** | **`73/120 = 60.83%`** `[51.5%, 69.6%]` | **`25.00%` / `35.83%`** | **`+2.000`** | `2.733` / **`1.292`** |
| `P5_random_matched` *(token-matched to P4)* | `38.74%` | `5.605` | `7/40 (17.5%)` | **`73/120 = 60.83%`** `[51.5%, 69.6%]` | `24.17%` / `34.17%` | `+2.208` | `2.408` / `—` |

1. **Overall `Pass@1` Null Parity (`60.83% vs. 60.83%`, `p = 1.0000`)**: `P4_Hybrid_locked` and strict token-matched `P5_random_matched` tied identically (`73/120` vs. `73/120`, `14:14` discordant pairs, exact McNemar `p = 1.0000`, task/scenario permutation `p = 1.0000`), superseding the earlier v1 (`24×2`) `+14.58 pp` (`p = 0.0654`) small-sample trend. Under tight step budget `extra_steps <= 1`, `P4` (`35.83%`) shows a marginal `+10.00 pp` edge over unprotected `P1` (`25.83%`, McNemar `p = 0.0576`, task DP `p = 0.1205`) while remaining tied with `P5` (`34.17%`, `p = 0.8506`).
2. **Conditional Mechanism Signals on Solvable Task Slices**:
   - **$F_{3b}$ Risk Stratification**: On solvable tasks (`P0 >= 0.5`, `n = 22` tasks, `110` task×policy points), offline-safe rollouts fail online at **`7.62% (8/105)`** vs. **`16.00% (36/225)`** when flagged (**exact two-sided Fisher `p = 0.0380`**, `AUROC = 0.6105`; on `P0-3/3` [`n = 16`], `2.22% [2/90]` vs. `8.67% [13/150]`, `p = 0.0547`).
   - **$F_{3a}$ Tool Re-Read Reduction**: On `P0-3/3` (`16` tasks, `48` rollouts/policy), `P4_Hybrid_locked` reduces repeated read-API calls by **`-26.19%`** vs. `P0` (`1.292` vs. `1.750`, exact task permutation **`p = 0.0146`**, scenario permutation **`p = 0.0234`**).
3. **Final Methodological Boundary**: Because interactive online agents can dynamically re-query APIs and branch onto alternative valid action trajectories, enforcing teacher-forced reference fidelity ($S_{\text{LA}}^{\neg\text{th}} \le \theta$) does not raise overall live `Pass@1` above iso-token random locking. **$S_{\text{LA}}^{\neg\text{th}}$ + QuickXplain-IPGR is therefore strictly scoped to offline SFT / distillation trajectory auditing and compression gating**, where reference action fidelity is the training target and live environment re-querying does not exist; downstream SFT weight retraining ($E_{\text{train}}$) remains an explicit future A/B step.
