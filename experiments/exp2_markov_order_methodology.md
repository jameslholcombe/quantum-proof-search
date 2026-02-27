# Experiment 2: Effective Context Order of Tactic Distributions Under ReProver

## Status: Pre-Registration Document (v1.6) — STAGE 1 + STAGE 2 LOCKED

**Date:** 2026-02-18
**Authors:** James Holcombe
**Paper reference:** Section 4.1, Markov-truncated state preparation claim

### Changelog

- **v1.6 (2026-02-18): STAGE 2 LOCK — Case A confirmed.** Phase 0 complete: ReProver source code analysis shows encoder input is current proof state only (+ optional retrieved premises). No tactic history enters the model. Model is state-Markov by construction. Section 3.1 locked as Case A. Experiment reframes to goal-state diversity census and state-only vs. retrieval-augmented diagnostic ablation.
- **v1.5 (2026-02-18):** Unified $\Delta$NLL to always use forced-scored raw $\log p$ (not $\log \hat{\pi}$), eliminating inconsistency between table definition and out-of-beam handling. Updated checklist metric count (5 → 7). Added auditable git-log verification step for Stage 2 lock.
- **v1.4 (2026-02-18): STAGE 1 LOCK.** Formalized two-stage pre-registration (Stage 1: everything except Case selection; Stage 2: Case selection after Phase 0). Added $\Delta$NLL handling for gold tactic outside $\mathcal{C}_i$ (forced scoring with fallback). Declared fixed-retrieval as primary analysis for Case C threshold decisions. Labeled residual mass cutoff as practical heuristic with sensitivity at 0.05/0.10/0.15. Operationalized Case A collision matching (exact string match, $\geq 20$ groups minimum). Added replication extension (Section 10) with decision gate.
- **v1.3 (2026-02-18):** Replaced MC KL estimator with exact KL summation on finite support (MC was adding avoidable variance). Fixed sanity checks to use $\hat{\pi}$ notation. Simplified $\epsilon_{\text{floor}}$ justification, added pre-registered sensitivity check across floor values. Added Case A data-sparsity fallback (goal-state diversity census if collision pairs $< 20$).
- **v1.2 (2026-02-18):** Fixed candidate set rule: $\mathcal{C}_i$ always from full-context beam (was ambiguous across sections). Added $\hat{\pi}$-to-$\pi$ bridge in threshold justification via residual mass bounds. Added zero-probability floor ($\epsilon_{\text{floor}} = 10^{-20}$) with reporting rule. Labeled `state-only` baseline as diagnostic ablation with OOD caveat (applies in Cases B/C, not just Case A). Replaced exact zeros in $k{=}\text{full}$ row with empirical placeholders. Harmonized all metric definitions to use $\hat{\pi}$ on $\mathcal{C}_i$. Added residual mass and floor count to reported metrics.
- **v1.1 (2026-02-18):** Fixed KL→fidelity math (was $1 - D_{KL}/2$, now correctly $1 - \sqrt{D_{KL}/2}$). Qualified MC KL estimator bias. Made random variable definition executable (finite effective policy via beam + renormalization). Added OOD warning for Case A augmented inputs. Aligned bootstrap unit-of-analysis (problem-weighted throughout). Disambiguated `state-only` vs $k{=}0$. Scoped all claims to "for ReProver on miniF2F." Softened novelty claim.
- **v1.0 (2026-02-18):** Initial pre-registration.

---

## 1. Motivation

### 1.1 The claim under test

Section 4.1 of the paper claims that if the policy has Markov order $k$, the state preparation cost drops from $O(b^d)$ to $O(d \cdot b^{k+1})$. This is the single claim that determines whether the quantum algorithm is practical or merely a query-complexity curiosity. To our knowledge, no published work has measured the effective Markov order of tactic distributions in neural theorem provers.

### 1.2 Terminological precision

We use the term **"effective context order"** rather than "Markov order" throughout, because:

- ReProver conditions on the **proof state** $s_i$ (a Lean goal expression), not the raw tactic sequence.
- The proof state is a deterministic function of the full history: $s_i = f(g_0, \tau_1, \ldots, \tau_{i-1})$.
- What we actually measure is: how much does the conditional distribution $\pi(\tau_i \mid \tau_{1:i-1})$ change when we only condition on $\tau_{i-k:i-1}$?

The paper should refer to this as **"effective context order under the ReProver input architecture"** unless we can truly isolate raw tactic-history dependence (which would require a model that directly conditions on tactic strings, not proof states).

---

## 2. Random Variable Definition

> **MUST-FIX #1: This definition must be used consistently in all code and analysis.**

### 2.1 The distribution under study

At each proof step $i$, the model produces a distribution over **complete tactic strings** (not individual tokens). Specifically:

$$\pi_k(\tau_i) \equiv \pi(\tau_i \mid \text{context}_k(i))$$

where $\tau_i$ is a full tactic string (e.g., `"ring"`, `"apply mul_comm"`, `"simp [h1, h2]"`), and $\text{context}_k(i)$ is the context-level-$k$ input to the model (defined precisely in Section 3).

We do **not** model token-level next-token distributions. The reason: the paper's state preparation circuit prepares superpositions over tactic choices at each proof step (each $U_i$ in $A_\pi = U_d \cdots U_1$ selects a tactic), not over tokens within a tactic. The relevant branching factor $b$ is the number of candidate tactics, not the vocabulary size.

### 2.2 Operationalization: the finite effective policy

The model's output space is, in principle, the set of all token sequences up to some max length. In practice, we work with a **finite effective policy** defined by the decoding procedure:

1. **Candidate generation (ALWAYS from full context).** At each proof step $i$, run beam search with beam width $B = 64$ under the **full-context input** ($k = \text{full}$) to generate the candidate set $\mathcal{C}_i$ of top-$B$ complete tactic strings. A tactic string is "complete" when the model emits an EOS token or reaches the maximum generation length $L_{\max}$ (to be determined in Phase 0 from ReProver's config). **This same $\mathcal{C}_i$ is used for all context levels $k$.** Generating candidates from truncated contexts would produce different supports per $k$, making KL comparisons across context levels ill-defined.
2. **Scoring under each context level.** For each candidate $\tau \in \mathcal{C}_i$ and each context level $k$, compute $\text{score}_k(\tau, i) = \sum_{t=1}^{|\tau|} \log p_k(\tau_t \mid \tau_{<t}, \text{context}_k(i))$, the sum of token-level log-probabilities under context $k$.
3. **Renormalization.** Define $\hat{\pi}_k(\tau) = p_k(\tau) / Z_k$ where $Z_k = \sum_{\tau' \in \mathcal{C}_i} p_k(\tau')$ and $p_k(\tau) = \exp(\text{score}_k(\tau, i))$. The residual mass $1 - Z_k$ is tracked as a systematic uncertainty (see Section 5).
4. **Zero-probability floor.** If $p_k(\tau) = 0$ for any $\tau \in \mathcal{C}_i$ (i.e., the truncated-context model assigns zero unnormalized mass to a full-context candidate), replace with $p_k(\tau) = \epsilon_{\text{floor}} = 10^{-20}$ before renormalization. This prevents $-\infty$ in $\log \hat{\pi}_k$. The floor is small enough that it should not materially affect KL values in normal operation; its primary role is to make the computation well-defined in edge cases. **Report the count of floored entries per context level.** Additionally, as a **pre-registered sensitivity check**, re-run the KL computation with $\epsilon_{\text{floor}} \in \{10^{-10}, 10^{-15}, 10^{-30}\}$ and report whether any conclusion (Section 4.1 threshold decisions) changes. If results are sensitive to the floor, this indicates that the truncated model assigns near-zero mass to important full-context candidates — a finding worth reporting in its own right.

**Formally:** At proof step $i$, the candidate set is:

$$\mathcal{C}_i = \text{beam}_{B=64}(\text{context}_{\text{full}}(i))$$

and the effective policy under context level $k$ is:

$$\hat{\pi}_k(\tau) = \frac{\max(p_k(\tau),\, \epsilon_{\text{floor}})}{\sum_{\tau' \in \mathcal{C}_i} \max(p_k(\tau'),\, \epsilon_{\text{floor}})}, \quad \tau \in \mathcal{C}_i$$

**All divergence metrics in Sections 5–6 are computed over this shared finite support $\mathcal{C}_i$.** KL divergence is well-defined because all $\hat{\pi}_k$ share the same support and have strictly positive mass on every element.

This definition is used verbatim in `compute_distributions.py` and `measure_divergence.py`.

---

## 3. Context Level Definition

> **MUST-FIX #2: This formal spec must be written once and reused everywhere.**

### 3.1 Formal specification

**Lock status: STAGE 2 LOCKED (2026-02-18) — Case A (state-Markov)**

- **Stage 1 (LOCKED as of v1.5, before any data collection):** All metrics, thresholds, statistical procedures, candidate set rules, and decision mappings. These cannot change.
- **Stage 2 (LOCKED as of v1.6, 2026-02-18):** **Case A confirmed.** ReProver's encoder input contains only the current proof state (without retrieval) or proof state + retrieved premises (with retrieval). No tactic history enters the model. See `exp2_markov_order/phase0_findings.md` for full evidence.

**Phase 0 finding summary:** ReProver uses a T5 encoder-decoder (ByT5 tokenizer, max input 2048 bytes, max output 512 bytes). The encoder receives: (1) without retrieval: just the current proof state string $s_i$; (2) with retrieval: serialized retrieved premises concatenated before $s_i$. Retrieval is based on $(s_i, \text{file\_path}, \text{theorem\_name}, \text{theorem\_pos})$ — all current-step properties. Tactic history $(\tau_1, \ldots, \tau_{i-1})$ does not enter the model at any point. The model is **state-Markov by construction**.

**Consequence:** The original context-ablation experiment (varying $k$ to measure how tactic-history truncation affects the distribution) is inapplicable — there is no history to truncate. The experiment proceeds with the Case A protocol below.

The cases below are retained for completeness (Cases B/C would apply to other architectures), but **only Case A is active for ReProver**:

#### Case A: ReProver uses only the current goal state

If the encoder input is solely the goal state $s_i$:

| Context level | Input to encoder | Notes |
|---|---|---|
| `state-only` (baseline) | $s_i$ as formatted by ReProver | This IS the default model behavior |
| `state+history-k` | $s_i$ concatenated with $(\tau_{i-k}, \ldots, \tau_{i-1})$ | **NOT RUN** — see OOD warning below |

In this case, the model is **already effectively state-Markov**, and the experiment reframes to: *"How much does the goal-state representation vary across proof histories?"* — i.e., do different tactic prefixes leading to equivalent goals produce different model outputs?

**Collision matching algorithm (Case A only):**
1. For every proof step across all miniF2F proofs, extract the goal state string $s_i$ (the exact text fed to the encoder).
2. Group steps by exact string match on $s_i$. Two steps are a "collision pair" if they share the same goal state string but arise from different problems or different proof paths within the same problem.
3. For each collision group of size $\geq 2$: compute the model's output distribution $\hat{\pi}_{\text{full}}$ for each instance. Compute pairwise KL within the group (should be exactly 0 if the model is deterministic given the input string, confirming state-Markov behavior; non-zero values indicate hidden state or numerical nondeterminism).
4. **Minimum sample criterion:** Require $\geq 20$ collision groups with $\geq 2$ members each. If fewer, invoke the fallback below.

> **OOD WARNING:** The `state+history-k` condition appends tactic history to a model trained on state-only input. Any divergence observed could reflect **distribution shift from the unfamiliar prompt format**, not genuine context dependence. We therefore **do not run** this augmented condition. Under Case A, the only valid comparison is between the model's default (state-only) outputs across different proof histories that reach the same goal state (see Section 7 for the architecture sanity baseline).

> **Data sparsity fallback:** Comparing outputs for the same goal reached via different tactic histories requires goal-state collisions in the proof corpus. These may be rare — most proof steps produce unique goal states. If fewer than 20 goal-state collision pairs are found across all miniF2F proofs, the collision-based analysis is underpowered. In that case, apply the following fallback: **(a)** Report the collision count and abandon the collision analysis. **(b)** Instead, report a **goal-state diversity census**: for each proof depth $d$, count the number of distinct goal states across all problems. This measures the effective branching of the goal-state space, which bounds the circuit width needed for state preparation even if per-step Markov order cannot be measured. **(c)** State the Case A conclusion as: "ReProver is state-Markov by architecture; the relevant complexity parameter is the number of distinct goal states at each depth, not the tactic-history Markov order."

#### Case B: ReProver includes tactic history or retrieved premises

If the encoder input includes history or retrieved premises:

| Context level | Input to encoder | Formal definition |
|---|---|---|
| `state-only` | Goal state $s_i$ only, all other fields removed | Maximally ablated input (architecture sanity baseline, Section 7) |
| $k = 0$ | Goal state $s_i$ + non-history context (e.g., declaration, retrieved premises) but **no** tactic history | Ablated: history removed, other context retained |
| $k = 1$ | $k{=}0$ input + last 1 tactic $\tau_{i-1}$ | |
| $k = 2$ | $k{=}0$ input + last 2 tactics $(\tau_{i-2}, \tau_{i-1})$ | |
| $k = j$ | $k{=}0$ input + last $j$ tactics $(\tau_{i-j}, \ldots, \tau_{i-1})$ | |
| $k = \text{full}$ | Full unmodified model input | Reference distribution |

> **Disambiguation:** `state-only` removes **all** non-goal context (premises, declaration, history). $k{=}0$ removes only tactic history but retains other context fields. If ReProver's input has no non-history context beyond the goal state, then `state-only` and $k{=}0$ collapse to the same condition — note this explicitly in Phase 0 findings.

#### Case C: Retrieval-augmented (premises change with context)

If ReProver retrieves different premises depending on context:

| Context level $k$ | Retrieval behavior | Input to encoder |
|---|---|---|
| $k_{\text{fixed-retrieval}}$ | Fix premises to those retrieved under full context | Goal + truncated history + fixed premises |
| $k_{\text{free-retrieval}}$ | Allow re-retrieval under truncated context | Goal + truncated history + re-retrieved premises |

**Both variants must be reported** if Case C applies, as retrieval changes can confound the KL measurement (see Section 6.3).

**Primary vs. sensitivity (pre-registered):** If Case C applies, $k_{\text{fixed-retrieval}}$ is the **primary analysis** for threshold decisions (Section 4.1), because it isolates the effect of tactic-history truncation from retrieval changes. $k_{\text{free-retrieval}}$ is the **sensitivity analysis** — it shows the combined effect of truncation plus retrieval change, which is the realistic end-to-end impact but confounds two mechanisms. If the two disagree (primary passes threshold but sensitivity does not, or vice versa), report both and note the discrepancy in the paper.

### 3.2 Stage 2 lock record

**STAGE 2 LOCKED: 2026-02-18, Case A (state-Markov)**

- **Case:** A — ReProver uses only the current goal state (+ optionally retrieved premises).
- **Encoder input format (without retrieval):** `"{proof_state_string}"` — the pretty-printed tactic state, e.g., `"x y : ℕ\n⊢ x + y = y + x"`.
- **Encoder input format (with retrieval):** `"{premise_1_code}\n\n{premise_2_code}\n\n...\n\n{proof_state_string}"` — retrieved premise source code prepended to the proof state, respecting max input length.
- **Collision analysis vs. fallback:** To be determined in Phase 1 after extracting traces (depends on whether $\geq 20$ collision groups exist in miniF2F). Both protocols are pre-registered above.
- **Additional diagnostic:** State-only vs. retrieval-augmented comparison (Section 7), measuring the contribution of retrieved premises to the tactic distribution. This is the most informative remaining question given Case A.

**Evidence:** `exp2_markov_order/phase0_findings.md` documents the source code analysis. Key files: `tactic_generator.py:196-210` (state-only input), `tactic_generator.py:278-298` (retrieval-augmented input), `common.py:357-378` (`format_augmented_state`), `generation/datamodule.py:44-61` (training data format).

---

## 4. Pre-Registered Decision Thresholds

> **MUST-FIX #5: Thresholds tied to paper claims, declared before seeing data.**

### 4.1 Primary threshold

The paper's Markov-truncated state preparation claim (Section 4.1) asserts that $C_{\text{prep}} = O(d \cdot b^{k+1})$ is achievable for small $k$. We pre-register:

| Condition | Decision | Paper action |
|---|---|---|
| Mean $D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_k) < 0.01$ nats at $k \leq 3$ | **Truncated regime supported** | State in Section 4.1: "For ReProver on miniF2F, $k \leq 3$ suffices; generalization to other architectures/benchmarks remains open" |
| Mean $D_{KL} < 0.01$ nats at $k \in [4, 6]$ | **Moderate context dependence** | State: "For ReProver on miniF2F, effective context order is moderate ($k \approx 5$); $C_{\text{prep}} = O(d \cdot b^6)$" |
| Mean $D_{KL} < 0.01$ nats only at $k \geq 7$ | **Long-range dependence** | Downgrade claim: "For ReProver on miniF2F, Markov truncation is insufficient; practical advantage requires alternative state-prep strategies or architectures with shorter effective context" |
| $D_{KL} \approx 0$ at `state-only` | **Model is state-Markov** | Reframe: "ReProver on miniF2F is effectively state-Markov; the bottleneck is goal-state encoding, not history dependence. Other architectures may differ." |

> **Scope limitation:** All claims from this experiment are scoped to "ReProver on miniF2F." Generalization to other neural theorem provers (e.g., models that explicitly condition on tactic history, or models with different retrieval mechanisms) requires separate measurement.

### 4.2 Threshold justification

The threshold $D_{KL} = 0.01$ nats is justified by its implication for quantum state preparation fidelity. The full derivation is in Appendix A; we summarize the key steps and the bridge from our measured quantity ($\hat{\pi}$) to the paper's theoretical quantity ($\pi$).

**Theoretical bound (on true distributions $\pi$).** If we prepare the quantum state using $\pi_k$ instead of $\pi_{\text{full}}$, the Bhattacharyya coefficient gives fidelity $F \geq 1 - \sqrt{D_{KL}(\pi_{\text{full}} \| \pi_k) / 2}$. At $D_{KL} = 0.01$ nats, $F \geq 0.929$, meaning $\leq 8\%$ overhead in Grover iterations.

**Bridge to measured quantity ($\hat{\pi}$).** We measure $D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_k)$ on renormalized finite policies (Section 2.2), not $D_{KL}(\pi_{\text{full}} \| \pi_k)$ on true model distributions. The relationship between these depends on the residual mass $r_k = 1 - Z_k$ (the probability mass the model places outside $\mathcal{C}_i$ under context $k$):

- If $r_{\text{full}}$ and $r_k$ are both small (say $< 0.05$), then $D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_k) \approx D_{KL}(\pi_{\text{full}} \| \pi_k)$ up to $O(r)$ correction terms, and the threshold applies.
- If residual mass is large, the measured KL on $\hat{\pi}$ underestimates the true KL (we're ignoring the tails where the distributions may differ most).

**Pre-registered rule (practical heuristic):** The threshold $D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_k) < 0.01$ nats is applied only when the mean residual mass satisfies $\bar{r}_k < 0.10$. If $\bar{r}_k \geq 0.10$, we flag the result and report the threshold comparison as inconclusive for that context level. The 0.10 cutoff is a practical heuristic, not a formal bound — there is no tight closed-form relationship between residual mass and the gap $|D_{KL}(\hat{\pi}) - D_{KL}(\pi)|$. As a **pre-registered sensitivity check**, we also report threshold decisions at $\bar{r}_k < 0.05$ (strict) and $\bar{r}_k < 0.15$ (lenient). If conclusions change across these cutoffs, we report the range of residual mass values for which the conclusion holds.

### 4.3 Secondary threshold (top-1 agreement)

| Condition | Interpretation |
|---|---|
| Top-1 agreement $\geq 95\%$ at context $k$ | Truncation preserves the model's best guess |
| Top-1 agreement $\in [80\%, 95\%)$ | Truncation sometimes changes the best guess but KL may still be small |
| Top-1 agreement $< 80\%$ | Truncation substantially alters the model's behavior |

---

## 5. Divergence Measurement

### 5.1 Primary metric: Exact KL on finite support

Since $\hat{\pi}_{\text{full}}$ and $\hat{\pi}_k$ share the finite support $\mathcal{C}_i$ with $|\mathcal{C}_i| = B = 64$ elements (Section 2.2), and all probabilities are strictly positive (via the $\epsilon_{\text{floor}}$), we compute KL **exactly by summation**:

$$D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_k) = \sum_{\tau \in \mathcal{C}_i} \hat{\pi}_{\text{full}}(\tau) \left[\log \hat{\pi}_{\text{full}}(\tau) - \log \hat{\pi}_k(\tau)\right]$$

This is deterministic given the model outputs — no sampling, no variance, no standard error at the per-step level. Uncertainty enters only through aggregation across problems (Section 6.1, bootstrap).

**Scope caveat:** This measures KL between the *renormalized finite effective policies*, not between the full model distributions over all possible tactic strings. The candidate set $\mathcal{C}_i$ is determined by the full-context beam (Section 2.2), so tail mass outside $\mathcal{C}_i$ is not captured. We report residual mass $1 - Z_k$ per context level. If mean residual mass exceeds 10% for any $k$, we flag the result (see Section 4.2).

### 5.2 Validation metric: Union top-K (Method 1)

This provides an independent check using a wider support than the primary $\mathcal{C}_i$:

- From full context: get top-32 tactics with scores.
- From each truncated context level $k$: **independently** run beam search with beam width 32, yielding context-specific candidates.
- Take the union $\mathcal{U}_i$ of all these candidate sets across all context levels.
- Score every candidate $\tau \in \mathcal{U}_i$ under every context level (using forced decoding).
- Apply the same $\epsilon_{\text{floor}}$ and renormalization as Section 2.2, but over $\mathcal{U}_i$.
- Compute KL on this shared support $\mathcal{U}_i$, reporting residual mass per context level.

**Role:** Method 1 serves as a robustness check on the support choice. If KL computed on $\mathcal{U}_i$ agrees with the primary exact KL on $\mathcal{C}_i$ (Section 5.1), the support choice does not drive the result. Disagreement indicates that truncated-context models place significant mass on tactics outside the full-context beam — itself an informative finding.

### 5.3 Additional aligned metrics

> **HIGH-VALUE ADDITION #1: Multiple aligned metrics increase reviewer confidence.**

Report all of the following for each context level $k$:

| Metric | Definition | Why it matters |
|---|---|---|
| $D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_k)$ | Exact KL on $\mathcal{C}_i$ (primary, Section 5.1) | Directly measures information loss |
| $\Delta \text{NLL}(k)$ | $\log p_{\text{full}}(\tau^*) - \log p_k(\tau^*)$ via forced decoding, where $\tau^*$ is the actual proof tactic (see note below) | Cross-entropy gap on actual proof tactics |
| Top-1 agreement | $\mathbb{1}[\arg\max_{\mathcal{C}_i} \hat{\pi}_{\text{full}} = \arg\max_{\mathcal{C}_i} \hat{\pi}_k]$ | Coarsest but most interpretable |
| Top-5 overlap | $|\text{top5}_{\text{full}} \cap \text{top5}_k| / 5$ (within $\mathcal{C}_i$) | Measures diversity agreement |
| Total variation | $\frac{1}{2} \sum_{\tau \in \mathcal{C}_i} |\hat{\pi}_{\text{full}}(\tau) - \hat{\pi}_k(\tau)|$ | Bounded, symmetric alternative to KL |
| Residual mass | $1 - Z_k$ (unnormalized mass on $\mathcal{C}_i$ under context $k$) | Measures support mismatch / approximation quality |
| Floor count | Number of $\tau \in \mathcal{C}_i$ where $\epsilon_{\text{floor}}$ was applied under context $k$ | Flags cases where truncated model assigns ~0 to full-context candidates |

**$\Delta$NLL canonical definition and handling:** Unlike KL and TV (which operate on $\hat{\pi}$ over $\mathcal{C}_i$), $\Delta$NLL is **always** computed via forced decoding on the raw model log-probabilities $\log p_k$, regardless of whether $\tau^*$ is in $\mathcal{C}_i$. This makes $\Delta$NLL independent of the candidate set and beam width. Pre-registered handling:

1. **Forced scoring (always used):** Compute $\log p_k(\tau^*)$ by forced decoding (teacher-forcing the gold tactic token-by-token) under each context level $k$. $\Delta\text{NLL}(k) = \log p_{\text{full}}(\tau^*) - \log p_k(\tau^*)$.
2. **Report coverage:** Report the fraction of proof steps where $\tau^* \in \mathcal{C}_i$ (the "beam hit rate"). This is itself an informative metric of model quality.
3. **If forced scoring is infeasible** (e.g., the gold tactic cannot be tokenized or the model architecture doesn't support teacher forcing): exclude those steps from $\Delta$NLL computation and report the exclusion rate. If exclusion rate exceeds 30%, flag $\Delta$NLL as unreliable.

---

## 6. Statistical Analysis

### 6.1 Unit of analysis: problems, not steps

> **MUST-FIX #3: Steps within a proof are correlated. Report uncertainty at the problem level.**

Proof steps within a single problem share the same theorem, premise context, and proof structure. They are **not** independent samples. Therefore:

- **Aggregation procedure:** For each problem $p$, compute the mean KL across all proof steps of that problem: $\bar{D}_p = \frac{1}{n_p} \sum_{i=1}^{n_p} D_{KL}^{(p,i)}$. This produces one scalar per problem.
- **Grand mean:** The reported "Mean KL" is the **problem-weighted** mean: $\bar{D} = \frac{1}{P} \sum_{p=1}^{P} \bar{D}_p$, where $P$ is the number of problems. This weights each problem equally regardless of proof length.
- **Primary uncertainty quantification:** Bootstrap over problems.
  - Resample problems (with replacement) $B = 10{,}000$ times.
  - For each bootstrap sample, compute $\bar{D}$ over the resampled problem means.
  - Report the 2.5th and 97.5th percentiles as the 95% CI.
- **Error bars on figures:** $\pm 1$ SE from the bootstrap distribution.
- **Never** report SE computed by treating individual steps as independent.

> **Design choice:** Problem-weighted (not step-weighted) means are used because: (a) it prevents long proofs from dominating the estimate, and (b) it matches the bootstrap unit. Appendix B implements this exactly.

### 6.2 Stratification by proof depth

> **HIGH-VALUE ADDITION #2: Context dependence may grow with depth.**

Partition problems into depth bins:

| Bin | Proof depth (steps) | Expected count |
|---|---|---|
| Short | 1–4 | ~50–80 problems |
| Medium | 5–8 | ~40–60 problems |
| Long | 9+ | ~20–40 problems |

Report the KL decay curve separately for each bin. If context dependence grows with depth, this has direct implications for the $C_{\text{prep}}$ scaling (longer proofs may need larger $k$).

### 6.3 Retrieval confound logging

> **HIGH-VALUE ADDITION #3: Retrieval changes can confound KL.**

If ReProver uses premise retrieval:
- For each proof step and context level, log:
  - The set of retrieved premises (by name/ID).
  - The size of the retrieved premise set.
  - Whether the premise set changed relative to full context.
- Report: "Fraction of steps where truncation changed the retrieved premises" as a function of $k$.
- If this fraction is $> 5\%$, report KL results **both** with fixed retrieval and free retrieval (see Section 3.1, Case C).

---

## 7. Architecture Sanity Baseline (Diagnostic Ablation)

> **MUST-FIX #4: Distinguish architecture effects from true history dependence.**

### 7.1 State-only vs. full-model-input comparison

> **Classification: Diagnostic ablation, not a causal history-dependence test.** Removing context fields from a model trained with those fields is an out-of-distribution evaluation. If `state-only` diverges from `full`, this could reflect either (a) genuine use of context information, or (b) distributional shift from receiving an unfamiliar input format. Conversely, if they agree, it may mean the model is robust to input ablation rather than truly not using the context. This baseline informs but does not definitively resolve causal questions about history dependence.

Run the following diagnostic before the main experiment:

1. **Full model input:** The default ReProver input (whatever Phase 0 determines).
2. **State-only input:** Feed the model only the goal state $s_i$, with all other context (history, premises, declaration) removed.

Compare the two:
- If $D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_{\text{state-only}}) < 0.01$ nats on average:
  - **Interpretation (diagnostic):** "Under input ablation, ReProver's output distribution is insensitive to non-state context. This is consistent with — but does not prove — the model being effectively state-Markov."
  - Frame the paper result accordingly, noting the OOD caveat.
- If $D_{KL}$ is substantial:
  - **Interpretation (diagnostic):** "ReProver's output changes when non-state context is removed. This is consistent with — but does not prove — genuine use of history, since the change may partly reflect OOD effects."
  - Proceed with the full context-ablation experiment (which varies $k$ incrementally, staying closer to the training distribution) to determine the effective order.

### 7.2 Reporting

Always report this baseline prominently with the **"diagnostic ablation"** label. It is the coarsest test of whether context matters, but its OOD nature means conclusions must be hedged. The incremental context-level ablation ($k = 0, 1, 2, \ldots$) is the more reliable measurement because each step is a smaller distributional shift.

---

## 8. Experimental Protocol

### Phase 0: Investigate ReProver Architecture (~2 hours, MacBook)

**Goal:** Lock the context level definition (Section 3).

1. Clone ReProver repo, inspect source code:
   - `prover/search.py` — how proof search is orchestrated
   - `common.py` — `format_augmented_state()` or similar — what text gets fed to the encoder
   - Model config — ByT5-small? ByT5-base? Max input length?

2. Document the **exact encoder input format**:
   - Does the input include just the current goal state?
   - Does it include previous tactics? The declaration? Retrieved premises?
   - What gets tokenized and fed to the ByT5 encoder?

3. Lock the context level definition (Section 3.1) based on findings.

4. **Decision gate:** If ReProver is purely state-conditioned (Case A), reframe the experiment. If it includes history (Case B/C), proceed as planned.

**Deliverable:** Section 3.1 **STAGE 2 LOCKED** via git commit; `investigate_reprover.py` with documented findings.

### Phase 1: Environment Setup (~4-6 hours, MacBook)

**Goal:** Extract proof traces from miniF2F.

1. Install Lean 4 via elan (pin to exact toolchain).
2. Clone and build LeanDojo (pin to specific commit).
3. Clone miniF2F Lean 4 port (pin to LeanDojo-targeted commit).
4. Build mathlib4 (use cached oleans).
5. Run LeanDojo tracing on miniF2F.
6. **Verify:** Extract 1 proof trace, inspect the (state, tactic, context) tuple.

**Deliverable:** `versions.txt` with all pinned commits; `extract_traces.py` producing verified traces.

### Phase 2: Smoke Test on 20 Problems (~half day, MacBook)

**Goal:** Validate the full pipeline end-to-end.

1. Load ReProver checkpoint from HuggingFace.
2. Pick 20 solved miniF2F problems with varying depth (3–15 steps).
3. Extract proof traces.
4. For each proof step, at each context level:
   - Construct the model input.
   - Run forward pass, extract logits/scores.
   - Generate top-$B$ candidates from full-context model.
   - Score all candidates under all context levels.
5. Compute all divergence metrics (Section 5).
6. **Sanity checks:**
   - [ ] $D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_{\text{full}}) = 0$ exactly (numerical precision check — should be zero to machine epsilon since both sides are identical)
   - [ ] $\hat{\pi}_k$ sums to 1 for all $k$ after renormalization (to machine epsilon)
   - [ ] Top-1 tactic from full context matches actual proof tactic at a reasonable rate ($> 30\%$)
   - [ ] Residual mass $1 - Z_{\text{full}}$ is $< 0.10$ on average (the full-context beam captures most of the model's mass)
   - [ ] Floor count is 0 for $k = \text{full}$ (full-context model should assign positive mass to its own beam candidates)
7. **Decision gate:** Do the numbers make sense? Adjust protocol if needed.

**Deliverable:** Smoke test results; go/no-go decision for full run.

### Phase 3: Full Experiment (~6-12 hours, MacBook or Colab)

**Goal:** Produce publication-ready results.

Scale to all solved miniF2F problems (~150–200 problems, ~1000–3000 proof steps).

Run the identical protocol as Phase 2 on the full dataset. Additionally:
- Run depth-stratified analysis (Section 6.2).
- Run architecture sanity baseline (Section 7).
- Log retrieval behavior (Section 6.3) if applicable.
- Compute bootstrap CIs (Section 6.1).

**Deliverable:** All metrics computed; raw results saved.

### Phase 4: Analysis and Paper Integration (~2-3 hours)

**Goal:** Generate figures, tables, and paper text.

1. Generate the Markov decay curve (Section 9.1).
2. Generate the summary table (Section 9.2).
3. Generate depth-stratified curves (Section 9.3).
4. Draft ~1 page for the paper (new Section 7.1 or similar).
5. Update Section 4.1 to reference measured values.
6. Update Section 8 open problems.

**Deliverable:** `figures/markov_decay.pdf`, paper section draft.

---

## 9. Expected Outputs

### 9.1 Primary figure: Context order decay curve

- **X-axis:** Context level $k$ (0, 1, 2, 3, ..., full). Include `state-only` as a distinct point if it differs from $k{=}0$ (see Section 3.1 disambiguation).
- **Y-axis:** Mean $D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_k)$ (nats).
- **Error bars:** 95% bootstrap CI over problems (not steps).
- **Horizontal reference line:** $D_{KL} = 0.01$ nats (pre-registered threshold).
- **Inset or secondary panel:** Top-1 agreement (%) on the same x-axis.

### 9.2 Primary table: Summary statistics

| Context level | Mean KL (nats) | Median KL | 95% CI (bootstrap) | Top-1 agreement | $\Delta$NLL | Residual mass | Frac. problems $KL < 0.01$ |
|---|---|---|---|---|---|---|---|
| `state-only` | ? | ? | ? | ? | ? | ? | ? |
| $k = 0$ (see note) | ? | ? | ? | ? | ? | ? | ? |
| $k = 1$ | ? | ? | ? | ? | ? | ? | ? |
| $k = 2$ | ? | ? | ? | ? | ? | ? | ? |
| ... | | | | | | | |
| $k = \text{full}$ | ~0 (empirical) | ~0 | [empirical CI] | ~100% | ~0 | (reference) | ~100% |

> **Note:** `state-only` and $k{=}0$ may coincide if ReProver has no non-history context beyond the goal state. If so, report one row and note the equivalence. See Section 3.1 disambiguation.

### 9.3 Secondary figure: Depth-stratified curves

Three curves (short/medium/long proofs) on the same axes as Section 9.1, with shaded bootstrap CIs.

### 9.4 Possible outcomes and paper responses

All outcomes are publishable. The pre-registered responses (from Section 4):

| Outcome | Paper framing |
|---|---|
| KL drops fast ($k \leq 3$) | "For ReProver on miniF2F, $C_{\text{prep}} = O(d \cdot b^{k+1})$ with $k \leq 3$ is supported. Generalization to other architectures is an open question." |
| KL drops slowly ($k \in [4,6]$) | "For ReProver on miniF2F, moderate context order ($k \approx 5$); practical advantage narrower than the optimistic case." |
| KL drops very slowly ($k \geq 7$) | "For ReProver on miniF2F, Markov truncation insufficient; alternative state-prep strategies needed." |
| KL $\approx 0$ at `state-only` | "ReProver on miniF2F is effectively state-Markov; the bottleneck is goal-state encoding, not history." |
| KL grows with proof depth | "For ReProver on miniF2F, context order is depth-dependent; paper's constant-$k$ assumption needs qualification." |

---

## 10. External Validity: Replication Extension (Optional)

The primary experiment uses one model (ReProver) on one benchmark (miniF2F). This limits external validity. The following replication options are ranked by incremental effort, given that the main pipeline is already built.

### 10.1 Decision gate

After Phase 3 completes on ReProver+miniF2F, evaluate the replication options below. Proceed with at most one, chosen by the first that passes its feasibility check.

### 10.2 Option A: Second benchmark, same model (lowest effort)

LeanDojo can trace proofs from multiple sources. If LeanDojo tracing already works for miniF2F, extending to a second traced dataset may require minimal additional setup.

- **Candidate:** ProofNet (if LeanDojo supports it) or a curated subset of mathlib4 theorems with known proofs.
- **Feasibility check:** Can we extract $\geq 50$ solved proofs with $\geq 3$ steps each in $< 4$ hours of additional tracing?
- **What it adds:** Tests whether the KL decay curve shape is benchmark-specific or a property of the model.

### 10.3 Option B: Robustness under hyperparameter variation (free once pipeline runs)

Not a true replication, but tests whether the result is fragile:

- Vary beam width: $B \in \{32, 64, 128\}$.
- Vary temperature: $T \in \{0.5, 1.0, 1.5\}$ (if the model supports temperature scaling).
- Report whether the effective context order $k^*$ (the smallest $k$ where KL drops below threshold) changes.
- **What it adds:** If $k^*$ is stable across beam width and temperature, the result is robust to decoding hyperparameters. If not, the paper must qualify which operating regime the claim applies to.

### 10.4 Option C: Second model, same benchmark (highest effort)

Requires finding another step-by-step tactic model with a public checkpoint that can consume LeanDojo proof states.

- **Candidate:** If one exists at the time of the experiment (check HuggingFace, papers).
- **Feasibility check:** Can we load the model and run inference on one proof step in $< 2$ hours?
- **What it adds:** Tests whether the KL decay curve is model-specific or a property of the proof domain. This is the strongest form of external validity, but also the most likely to be infeasible.

### 10.5 Reporting

If any replication is run:
- Present the replication result alongside the primary result (same figure, separate curves or panels).
- If the replication agrees (same effective $k^*$ within 1): strengthen the paper claim accordingly.
- If it disagrees: report both, note the discrepancy, and do not generalize beyond "for ReProver on miniF2F."

If no replication is feasible within the time budget: state this explicitly in the paper's limitations section. The "for ReProver on miniF2F" scoping (Section 4.1) already hedges against this.

---

## 11. Compute Resources

| Platform | Use case | Notes |
|---|---|---|
| MacBook Pro (Apple Silicon) | Primary for all phases | ReProver ~220M params, runs on CPU/MPS |
| Google Colab | Backup for Phase 3 | If MacBook too slow for full run |

---

## 12. File Structure

```
paper_idea/experiments/
├── exp2_markov_order_methodology.md     # THIS DOCUMENT
├── README.md                            # Setup instructions, version pins
├── requirements.txt                     # Python deps
├── versions.txt                         # Pinned Lean, LeanDojo, mathlib, miniF2F commits
├── setup_lean.sh                        # Setup script
├── exp2_markov_order/
│   ├── config.yaml                      # All hyperparameters (references Section 3 definition)
│   ├── investigate_reprover.py          # Phase 0: inspect model, lock context definition
│   ├── extract_traces.py               # Extract proof traces from miniF2F via LeanDojo
│   ├── compute_distributions.py        # Run model at varying context levels (uses Section 2 definition)
│   ├── measure_divergence.py           # Compute all metrics (uses Section 2 definition)
│   ├── analyze.py                      # Generate figures + tables
│   └── sanity_checks.py               # Phase 2 sanity check suite
└── figures/
    └── markov_decay.pdf                # Output figure for paper
```

---

## 13. Verification Checklist

- [ ] Phase 0 complete: ReProver input format documented
- [ ] Section 3.1 **STAGE 2 LOCKED** — git commit created before any model inference on experimental data (verify: `git log --oneline | grep "Lock Section 3.1"`)
- [ ] Architecture sanity baseline run (Section 7): state-only vs. full input
- [ ] Phase 1 complete: can extract (state, tactic) from miniF2F proofs
- [ ] Smoke test (20 problems): all sanity checks pass (Section 8, Phase 2, step 6)
- [ ] Full run: all solved miniF2F problems processed
- [ ] Bootstrap CIs computed over problems (not steps)
- [ ] Depth-stratified analysis completed
- [ ] Retrieval confound logged (if applicable)
- [ ] All seven metrics reported (KL, $\Delta$NLL, top-1, top-5, TV, residual mass, floor count)
- [ ] Pre-registered thresholds applied; paper claims updated accordingly
- [ ] Sensitivity checks run ($\epsilon_{\text{floor}}$ variants, residual mass cutoff variants)
- [ ] Replication decision gate evaluated (Section 10); outcome recorded
- [ ] Figure generated, visually inspected
- [ ] Paper section drafted with measured values

---

## 14. Timeline

| Phase | Time | Platform | Gate |
|---|---|---|---|
| Phase 0: Investigate ReProver | ~2h | MacBook | Lock Section 3.1 |
| Phase 1: Lean/LeanDojo setup | ~4-6h | MacBook | Extract 1 verified trace |
| Phase 2: Smoke test (20 problems) | ~2-4h | MacBook | Sanity checks pass |
| Phase 3: Full experiment | ~6-12h | MacBook/Colab | All problems processed |
| Phase 4: Analysis + paper | ~2-3h | MacBook | Figure + section draft |
| Phase 5 (optional): Replication | ~4-8h | MacBook/Colab | Second benchmark or hyperparameter sweep |
| **Total (without replication)** | **~2-3 days** | | |
| **Total (with replication)** | **~3-4 days** | | |

---

## Appendix A: Derivation of KL Threshold

> **Note on notation:** This appendix works with the true model distributions $\pi_{\text{full}}$ and $\pi_k$ (over the full output space), which is the relevant object for the paper's quantum state preparation. The experiment measures $D_{KL}(\hat{\pi}_{\text{full}} \| \hat{\pi}_k)$ on renormalized finite policies. Section 4.2 provides the bridge between the two via residual mass bounds.

The threshold $D_{KL} = 0.01$ nats is justified as follows.

If we prepare the quantum state using $\pi_k$ instead of $\pi_{\text{full}}$, the prepared state is $|\Psi_k\rangle = \sum_\tau \sqrt{\pi_k(\tau)} |\tau\rangle$ instead of $|\Psi_{\text{full}}\rangle = \sum_\tau \sqrt{\pi_{\text{full}}(\tau)} |\tau\rangle$.

The fidelity between these states is:

$$F(|\Psi_{\text{full}}\rangle, |\Psi_k\rangle) = \left|\langle \Psi_{\text{full}} | \Psi_k \rangle\right| = \sum_\tau \sqrt{\pi_{\text{full}}(\tau) \cdot \pi_k(\tau)}$$

This is the Bhattacharyya coefficient $\text{BC}(\pi_{\text{full}}, \pi_k)$. By Pinsker's inequality and the relationship between TV and BC:

$$1 - F \leq \text{TV}(\pi_{\text{full}}, \pi_k) \leq \sqrt{D_{KL}/2}$$

At $D_{KL}(\pi_{\text{full}} \| \pi_k) = 0.01$: $\sqrt{0.01/2} \approx 0.071$, so $F \geq 0.929$.

The success probability of amplitude amplification scales as $\sin^2((2t+1)\theta)$ where $\sin^2(\theta) = p_{\text{success}}$. A fidelity drop of $\Delta F$ causes a relative change in $p_{\text{success}}$ of at most $O(\Delta F)$, and thus a relative change in the number of Grover iterations of at most $O(\Delta F / \sqrt{p_{\text{success}}})$. For $\Delta F \leq 0.07$, this is a modest overhead.

A stricter argument: the number of amplitude amplification iterations changes by a factor of at most $1/(1 - \Delta F)$, so at $\Delta F = 0.07$, we need $\approx 7.5\%$ more iterations — tolerable.

## Appendix B: Bootstrap Procedure (Pseudocode)

```python
def bootstrap_mean_kl(problem_kl_values, n_bootstrap=10000, seed=42):
    """
    problem_kl_values: dict mapping problem_id -> mean_kl_for_that_problem
    Returns: (mean, ci_lower, ci_upper)
    """
    rng = np.random.RandomState(seed)
    values = np.array(list(problem_kl_values.values()))
    n = len(values)

    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=n, replace=True)
        bootstrap_means.append(np.mean(sample))

    bootstrap_means = np.array(bootstrap_means)
    return (
        np.mean(values),
        np.percentile(bootstrap_means, 2.5),
        np.percentile(bootstrap_means, 97.5)
    )
```
