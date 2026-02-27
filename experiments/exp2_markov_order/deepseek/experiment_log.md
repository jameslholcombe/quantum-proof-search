# DeepSeek-Prover-V1.5 Experiment Log

**Experiment:** Markov Order Measurement — Case B Replication Arm
**Model:** deepseek-ai/DeepSeek-Prover-V1.5-RL (7B, BF16)
**Platform:** Google Colab Pro+ (targeted A100-40GB; ran on A100-SXM4-80GB)
**Data:** LeanDojo Benchmark 4, val.json (995 theorems with tactics, 4260 total steps, 4171 non-error)
**Started:** 2026-02-20
**Completed:** 2026-02-22

---

## Version Pins

| Component | Version/Commit | Notes |
|---|---|---|
| Model | `deepseek-ai/DeepSeek-Prover-V1.5-RL` | HF revision `40a760138c68038d9869a436077c16b654b1cc72` |
| LeanDojo Benchmark 4 | commit `29dcec074de168ac2bf835a77ef68bbe069194c5` | mathlib4 source commit |
| transformers | `5.0.0` | |
| torch | `2.10.0+cu128` | |
| CUDA | `12.8` | |
| Python | `3.12.12` | GCC 11.4.0 |
| GPU | NVIDIA A100-SXM4-80GB | 79.3 GB VRAM; model uses ~12.9 GB |

## Decisions Log

| Date | Decision | Rationale |
|---|---|---|
| 2026-02-20 | Extract theorem declarations from mathlib4 source | Using only `full_name` is very OOD; need actual `:= by` header |
| 2026-02-20 | Pilot with k ∈ {0, 3, full} before full k-grid | Save compute; only expand if signal is clear |
| 2026-02-20 | B=32 for primary, not 64 | Safe VRAM budget on A100-40GB |
| 2026-02-20 | Non-CoT prompt mode | Simpler; CoT adds confounding variable |
| 2026-02-20 | Force-scoring for ALL distributions (including k=full) | Ensures consistent probability object across all k levels |
| 2026-02-20 | Stratified random pilot (not first-100) | Avoid ordering bias; proportional short/medium/long allocation |
| 2026-02-20 | Pre-register failure policy: skip + report, halt at >5% | Prevents silent data loss; avoids retry-with-altered-params temptation |
| 2026-02-20 | Pre-write 3 outcome paragraphs before seeing results | Keeps paper claims disciplined; no post-hoc narrative fitting |

## Phase 0: Declaration Extraction

**Status:** COMPLETE
**Date:** 2026-02-20

- Script: `extract_theorem_declarations.py`
- Source files: 748 unique files for 995 theorems
- Extraction rule: scan from `start` line to first `:= by` (inclusive), never beyond
- Validation: assert no tactic keywords after `:= by`

### Results

| Metric | Value |
|---|---|
| Total theorems | 995 |
| Extracted successfully | 919 (92.4%) |
| — by_direct (`:= by` on same line) | 810 |
| — by_multiline (`:=\n  by`) | 2 |
| — term_rewrite (`:= term` → rewrite to `:= by`) | 107 |
| Fallback used | 76 (7.6%) |
| — fetch failure (batteries repo, 404) | 21 |
| — pattern not found | 55 |
| Validation warnings | **0** (no proof body leakage) |
| Output file | `theorem_declarations.json` (0.4 MB) |

### Findings

1. **93.7% of theorems use `:= by` directly** (measured on a 127-theorem sample). The rest use term-mode proofs with embedded `by` blocks.
2. **Batteries repo files (21 theorems) return 404** from the mathlib4 repo URL. These are in `leanprover-community/batteries`, a separate dependency. Fallback context used.
3. **55 theorems have patterns not captured by the extractor** — mostly unusual proof structures (deeply nested term-mode, `where` clauses, etc.). Fallback context used.
4. **0 validation warnings** — no extracted declaration contains tactic keywords after `:= by`. Safety constraint verified.
5. **Term-rewrite approach** (107 theorems): declarations ending with `:= term_expr` are rewritten to `:= by`. This is slightly OOD but consistent across all k levels, so relative KL measurements are unaffected.

### Fallback Context

For the 76 fallback theorems, the declaration is: `theorem {short_name} := by\n`. This provides the `theorem ... := by` structural cue but without the type signature. Since the tactic state comment (appended separately in the prompt) contains the full goal, the model still has semantic context about what to prove.

## Smoke Test (Phase 2) Gate Results

**Date:** 2026-02-21. All gates passed; experiment proceeded to pilot.

| Gate | Criterion | Result | Notes |
|---|---|---|---|
| G1: Self-consistency | KL(π_full \|\| π_full) < 1e-6 | **PASS** | Numerically zero as expected |
| G2: Support quality | Scores finite, mean \|C_i\| ≥ 2, singletons < 50% | **PASS** | Replaced residual-mass gate (see protocol deviation) |
| G3: Numerics | All entropies ≥ 0, no NaN/Inf | **PASS** | |
| G4: Non-trivial output | Mean entropy > 0.1 nats | **PASS** | |
| G5: Runtime | Time/step < 120s | **PASS** | A100-80GB (allocated, not the 40GB initially expected) |

## 100-Problem Pilot (Phase 3) Gate Results

**Date:** 2026-02-21. All gates passed; experiment expanded to full k-grid.

| Gate | Criterion | Result | Notes |
|---|---|---|---|
| P1: Support quality | Scores finite, mean \|C_i\| ≥ 2, singletons < 50% | **PASS** | Replaced residual-mass gate (see protocol deviation) |
| P2: Beam hit rate | Gold in C_i ≥ 15% | **PASS** | |
| P3: Signal check | KL(full \|\| k=0) > 0.001 | **PASS** | Clear signal: mean KL(0) >> 0.001 |
| P4: Runtime | Total < 6 hours | **PASS** | |
| P5: Data integrity | All checkpoints intact | **PASS** | |

## Pre-Registered Failure Policy

**Locked before first Colab run.**

If force-scoring fails on a step (tokenization error, OOM, NaN output, or any
exception during candidate generation or scoring):

1. **Record** the step with `error='scoring_failure'` and the exception message
2. **Skip** the step — do NOT retry with altered parameters (no beam reduction,
   no fallback scoring, no re-encoding)
3. **Report** failure rate at the end of each phase (smoke, pilot, full)
4. **HALT** if failure rate exceeds **5% of total steps** — this threshold is
   pre-registered and means the scoring pipeline has a systematic issue that
   must be debugged before results can be trusted

| Scenario | Action |
|---|---|
| Tokenization produces empty sequence | Record error, skip step |
| OOM during beam search | Record error, skip step (do NOT reduce beams) |
| NaN/Inf in force-scored log-probs | Record error, skip step |
| Model generates only comments/fences | Record 0 candidates, skip step |
| >5% steps fail in any phase | HALT experiment, debug pipeline |

## Pre-Registered Result Interpretation (3 Outcomes)

**Written before seeing any DeepSeek results. Locked.**

These three paragraphs are the ONLY interpretations we commit to. The actual
paper text will use whichever paragraph matches the observed data.

### Outcome A: KL(full || k=0) < 0.01 nats (DeepSeek ignores history)

> DeepSeek-Prover-V1.5 exhibits effectively state-Markov behavior despite
> architectural access to the full proof prefix. The KL divergence between the
> full-history distribution π_full and the zero-history distribution π_{k=0}
> is [X] nats [95% CI: a, b], well below the 0.01 nats pre-registered
> threshold. This means the decoder does not meaningfully condition on tactic
> history — the proof state alone determines the tactic distribution. Combined
> with the ReProver result (state-Markov by construction), this suggests that
> low effective context order is a property of the _task_ (Lean theorem proving),
> not an artifact of the model architecture.

### Outcome B: KL(full || k=0) > 0.01 but KL(full || k<=3) < 0.01 nats

> DeepSeek-Prover-V1.5 does condition on tactic history, with KL(full || k=0)
> = [X] nats [95% CI: a, b], indicating that the zero-history distribution
> diverges meaningfully from the full-history distribution. However, the
> divergence drops below the 0.01 nats threshold by k=[Y]: KL(full || k=[Y])
> = [Z] nats [95% CI: c, d]. This establishes an effective context order of
> k <= [Y] for tactic distributions in this model. The state preparation cost
> implication is O(d * b^{k+1}) rather than O(b^d), which for k=[Y] and the
> observed b_eff remains tractable. The most likely explanation is that the
> proof state captures most of the relevant information, with the last few
> tactics providing residual signal about local proof structure (e.g., "I just
> applied rw, so simp is likely next").

### Outcome C: KL(full || k=5) > 0.01 nats (history matters deeply)

> DeepSeek-Prover-V1.5 exhibits high effective context order for tactic
> distributions: KL(full || k=5) = [X] nats [95% CI: a, b] remains above the
> 0.01 nats threshold even at k=5. This means the full proof prefix carries
> decision-relevant information that cannot be summarized by the last 5 tactics
> plus the current proof state. The state preparation cost implication is less
> favorable than for the state-Markov case: O(d * b^{k+1}) with k > 5
> approaches the exponential regime. This finding would mean the Markov
> truncation result from the paper does not generalize to decoder-only
> architectures with full history access. This is itself an important
> finding — it would mean architecture choice matters for quantum tractability
> of the state preparation subroutine.

## Prompt Audit

**Status:** COMPLETE (2026-02-21)
**Verified against DeepSeek training format:** Yes — Cell 5 confirmed prompt invariance
across k levels (declaration and tactic state identical; only history block varies).
Forced-scoring consistency check passed (beam vs force-scored ranking agreement).

## Pre-Launch Guardrails

**Added:** 2026-02-20

| Guardrail | Location | Purpose |
|---|---|---|
| Declaration sanity checks | Cell 2 | Verify no proof body in declarations |
| Prompt invariance tests | Cell 5 | Verify only history changes across k |
| Canonicalization unit tests | Cell 4 | Test first-line extraction on edge cases |
| Forced-scoring consistency | Cell 5 | Compare beam vs force-scored ranking |
| Stratified pilot sampling | Cell 7 | Avoid ordering bias in 100-problem pilot |
| Reproducibility metadata | Cell 3 | Log model/tokenizer revisions, template hash |
| Failure policy (pre-registered) | Cell 4 + log | Skip + report, halt at >5% |
| Result interpretation template | Log | 3 pre-committed outcome paragraphs |

## Issues & Resolutions

| Date | Issue | Resolution |
|---|---|---|
| 2026-02-20 | Batteries repo files (21) return 404 from mathlib4 URL | Used fallback context; acceptable (2.1% of theorems) |
| 2026-02-20 | Initial extraction regex captured proof body from later theorems | Added boundary detection: stop scanning at new `theorem`/`lemma`/`def` at column 0 |
| 2026-02-20 | Term-mode proofs (`:= expr`) not recognized as having `:=` | Fixed `found_assign` tracking to detect `:=\n` (end-of-line assignment) |
| 2026-02-20 | **CRITICAL:** Residual mass computed from already-normalized probs (always ~0) | Fixed: now computed from raw unnormalized scores BEFORE renormalization. `residual = 1 - sum(exp(raw_scores))`. Unit tested with 5 cases. |
| 2026-02-20 | **CRITICAL:** Pre-registered halt policy (>5% failure) documented but not enforced | Fixed: `check_failure_rate` return value now raises `RuntimeError` (pilot) or prints warning (full) |
| 2026-02-20 | **CRITICAL:** ΔNLL metric missing (pre-registered in methodology Section 5.3) | Added: force-scores gold tactic under each k, computes ΔNLL(k) = log p_full(τ*) - log p_k(τ*), independent of candidate set |
| 2026-02-21 | Colab allocated A100-80GB, not 40GB as expected | No action needed — more VRAM is strictly better. Logged in versions.json. |
| 2026-02-21 | Google Drive path initially wrong (subdirectory mismatch) | Fixed path to `My Drive/deepseek_experiment/data/` |
| 2026-02-21 | `torch.cuda.mem_get_info` not available on older CUDA | Changed to `torch.cuda.get_device_properties(0).total_memory` |
| 2026-02-21 | Smoke test G2 initially failed (residual mass ≈ 1.0) | Replaced with support-quality checks (see protocol deviation). Reran smoke test — all gates passed. |
| 2026-02-22 | Cell 10 NameError: `compute_distribution` not defined after kernel restart | Fixed by inlining `_compute_dist` and `_compute_kl` helpers inside `final_analysis` so Cell 10 is self-contained |
| 2026-02-22 | Cell 10 epsilon-floor sensitivity ran locally instead of Colab | Created standalone `analyze_results.py`; results identical to Colab partial output |

## Protocol Deviation: Residual-Mass Gate (G2/P1)

**Date:** 2026-02-21
**Deviation:** Replaced residual-mass threshold gates (G2 < 0.10, P1 < 0.10) with support-quality checks (score finiteness, mean candidate count ≥ 2, singleton fraction < 50%).

**Rationale:** The pre-registered residual-mass gate (`1 - sum(exp(raw_scores)) < 0.10`) is not identifiable for decoder-only sequence scoring. DeepSeek generates multi-token tactic strings; the absolute probability of any specific token sequence is inherently tiny (e.g., a 15-token sequence at 0.6 avg per-token prob gives `0.6^15 ≈ 5e-4`). Even when the model is highly confident — 32 beams collapsing to 1-2 unique candidates — residual mass is ≈ 1.0. This was confirmed in smoke testing (mean residual = 1.00, all 5 gates otherwise healthy).

The gate was designed for ReProver's encoder-decoder architecture, which outputs shorter sequences with higher per-sequence probabilities. For decoder-only models, it provides no useful signal.

**Impact on primary metrics:** None. KL, TV, and ΔNLL are all computed on renormalized distributions within the candidate set. The relative ranking of candidates across k levels — which is what the experiment measures — is unaffected by the absolute probability scale.

**Replacement checks (actionable):**
- Scores finite (no NaN/Inf in raw log-probs)
- Mean |C_i| ≥ 2.0 (enough candidates for a non-degenerate distribution)
- Singleton fraction < 50% (majority of steps have ≥ 2 candidates)
- Floor-hit rate reported (how often ε-floor was applied)
- Residual mass still logged for transparency but not gated

## Mid-Run Observations (Pilot, 2026-02-21)

**Status:** Revisited with full-run data (2026-02-22). See "Full-Run Results" section
below for definitive numbers. These observations are retained for provenance.

### Observation 1: KL(3) > KL(0) anti-cooperation effect

Multiple theorems show steps where truncating to k=3 produces *higher* KL divergence
from the full-history distribution than k=0 (no history at all). Examples:

- `HurwitzZeta.hurwitzZetaEven_one_sub_two_mul_nat` step 10: KL(0)=16.0, KL(3)=17.4
- `HurwitzZeta.hurwitzZetaEven_one_sub_two_mul_nat` step 7: KL(0)=0.02, KL(3)=0.21
- `HNNExtension.NormalWord.unitsSMul_cancels_iff` step 6: KL(0)=0.08, KL(3)=0.30

**Tentative interpretation:** Partial history can be *misleading*, not just incomplete.
The model was trained with full prefix; giving it 3 out of 10 tactics is a different
kind of OOD than giving it zero. With zero history, the model falls back on the proof
state (which is always present and always correct). With partial history, it may attend
to a truncated context that implies a different proof strategy than the one actually
being followed.

**Implication for state preparation:** Step-level non-monotonicity does not
necessarily imply global non-monotonicity of aggregated KL. There may still be an
interior best k on average. The paper's Section 4.1 framing ("pick smallest k where
KL drops below threshold") remains valid if the aggregate KL curve is monotone —
even if individual steps violate monotonicity. However, if A_k is significant on the
full run, the practical recommendation shifts from "monotone threshold intuition" to
"empirical risk-cost tradeoff that may be depth- and architecture-dependent."

**Do not call the choice "strictly binary" (k=0 vs k=full) yet.** That's a
possible outcome but requires the aggregate data, not step-level anecdotes.

**OOD is a hypothesis, not a conclusion.** The truncated-context interpretation is
plausible, but competing causes must be ruled out before promoting it:
- Fixed full-context candidate support can penalize truncated contexts (candidates
  generated under k=full may have low probability under other k purely because the
  support was chosen for k=full)
- Floor effects (eps=1e-20) can inflate KL when truncated models assign near-zero
  mass to full-context candidates
- Small candidate sets (|C_i| = 2-4) make KL volatile

**Checklist before promoting anti-cooperation as a headline finding:**
1. Report A_k with CIs, primary filter |C_i| >= 3, step > k (in Cell 10)
2. Show mean AND median KL by k (in Cell 10)
3. For KL > 10 steps, report floor-hit rate and |C_i| (in Cell 10)
4. Run union-support sensitivity (Method 1 from methodology) on high-KL steps
5. Stratify by depth/step position — anti-cooperation may be a long-proof phenomenon

**Paper framing (if confirmed):**
"Context truncation can be anti-cooperative at specific steps: partial history may
diverge more from full-context behavior than no history. This makes effective context
order depth- and architecture-dependent, and suggests selecting k by empirical
risk-cost tradeoff rather than monotone threshold intuition."

**Pre-registered test for anti-cooperation (locked before full run):**
- Metric: $A_k = P(\text{KL}(k) > \text{KL}(0))$ on steps where $i \geq k+1$,
  with $|C_i| \geq 3$ (primary — small candidate sets make KL volatile).
- Sensitivity: also report with $|C_i| \geq 2$ threshold.
- Report $A_k$ by depth bin (short/medium/long) with bootstrap CI over problems.
- If $A_k > 0.10$ with CI excluding zero in any depth bin, report as a finding.
  Otherwise, treat as noise.

**To check on full run:**
- Is $A_k$ significant, or are the KL(k) > KL(0) cases rare outliers?
- Does k=5 fix the anti-cooperation, or does it persist?
- Is the effect concentrated at deep steps (as expected) or spread across all depths?
- Does the step-position recovery ratio go negative at certain depths?
- Do anti-cooperative steps have systematically lower |C_i| or higher floor counts?
- For steps with KL > 10: what fraction have floor hits? (floor-mismatch artifact check)
- Mean vs median KL: if mean >> median, the distribution is heavy-tailed and a
  few extreme steps dominate the average.

### Observation 2: Strong depth-dependent transition

KL(3) ≈ 0 at early steps (trivially, since k=3 captures full history for steps ≤ 3)
but grows substantially at deeper steps. The transition appears to start around step 4-6.
This is consistent across multiple theorems in the pilot.

**Implication for paper:** The effective context order is not a single number — it's
depth-dependent. The paper should report this as: "for proofs of depth ≤ D, k=Y
suffices; beyond that, state preparation cost grows." This bounds the regime where
quantum advantage survives more precisely than a single global k*.

### Observation 3: Short proofs are effectively state-Markov

Proofs of depth 1-3 consistently show KL ≈ 0 for all k levels, including k=0.
Examples from the full run (theorems 622-638):

- `Int.lt_floor_add_one` (depth=1): trivially state-Markov (single step)
- `Nat.two_mul_div_two_add_one` (depth=2): KL(0)=0.0000 at all steps
- `Int.ofNat_natAbs_of_nonpos` (depth=3): KL(0)=0.0000-0.0001

**Interpretation:** For short proofs, the proof state alone appears to determine
the tactic distribution. However, many of these zeros are **structural, not
informative**: at step $i \leq k$, KL(k) is trivially zero because $k$ tactics
capture the entire history. Additionally, low-support steps (|C_i| = 1-2) give
near-zero KL regardless of actual context dependence. The short-proof regime
is consistent with state-Markov behavior, but the evidence is weaker than the
raw zero counts suggest.

The interesting regime for context order measurement is the long-proof tail
(depth $\geq$ 9), where steps with $i > k$ and $|C_i| \geq 3$ provide genuinely
informative KL values.

### Observation 4: Deep proof case study — 43-step non-monotonic KL

`Equiv.Perm.closure_cycle_adjacent_swap` has 43 steps and shows qualitatively
different behavior from shorter proofs:

- KL values across steps are heterogeneous and non-monotonic in k
- At step 21: KL increases with k:
  KL(0)=4.06 → KL(1)=4.18 → KL(2)=4.46 → KL(3)=4.81 → KL(5)=6.54
  This is a clear anti-cooperation case.
- k=5 does not reliably reduce KL relative to k=0 at many steps

**What this shows clearly:**
1. Non-monotonic context behavior: KL(k) is not reliably decreasing in k.
2. Real anti-cooperation cases: some steps have KL(k) > KL(0), even for larger k.
3. Deep-step instability: later positions in long proofs can have large divergences
   even at k=5.

**What this does NOT prove by itself:**
1. Global failure of truncation — this is one theorem.
2. That k=0 is generally better — the fixed full-context candidate support
   can penalize other k values (candidates generated under k=full may have
   low probability under k=0 purely because k=0 sees a different distribution).

**Caveats for large KL spikes:**
1. Many are likely floor/support-mismatch events. With eps=1e-20, if a k-truncated
   model assigns near-zero mass to a full-context candidate, the floored value
   inflates KL substantially. Before interpreting any step with KL > 10, check
   floor_count_k and |C_i|.
2. Small candidate sets (|C_i| = 2-4) make KL volatile — one candidate's
   probability shift dominates. Use |C_i| >= 3 as the primary filter.

**What to report:** "Deep proofs exhibit heterogeneous, non-monotonic context
dependence; low-k truncation can misalign distributions at specific steps."
Keep claims scoped and statistical — A_k on the full run with |C_i| >= 3 and
floor-hit diagnostics is the right way to quantify this.

**To check on full run:**
- Is the anti-cooperation rate A_k significant across the full dataset?
- Does depth bin matter (concentrated in long proofs or spread)?
- Do anti-cooperative steps have systematically higher floor counts or lower |C_i|?
- Run union-support sensitivity (Method 1 from methodology) on high-KL steps
  before making strong claims.

### Observation 5: Candidate diversity and singleton dilution

~26% of steps produce only 1 unique candidate from 32 beams. These contribute trivial
KL=0 to all aggregates. Reporting must always separate singleton vs. multi-candidate
steps. The informative signal lives entirely in the multi-candidate steps.

### Thought: LLM Architecture in a Quantum Age

**EXPLORATORY / NON-PREREGISTERED.** These are post-hoc interpretive notes, not
pre-registered analyses. Clearly label as such in any paper text to avoid HARKing
concerns. Worth at most one paragraph in Discussion (Section 8).

The experiment is revealing an architectural design tension that becomes relevant only
when you consider quantum state preparation:

1. **State-Markov architectures (ReProver-style):** Encoder sees only current proof
   state. State preparation cost is O(d · b) — cheapest possible. The policy ignores
   history by construction, which means the quantum circuit doesn't need to encode it.
   Downside: may miss useful history-dependent heuristics.

2. **Full-prefix architectures (DeepSeek-style):** Decoder sees entire proof history.
   Richer classical policy (potentially higher p_success), but state preparation cost
   is O(d · b^{k+1}) with large k — potentially exponential. The quantum advantage in
   verifier queries gets eaten by state preparation.

3. **The anti-cooperation effect (if confirmed):** Makes intermediate truncation
   unreliable. You can't just "cheaply approximate" a full-prefix policy with k=3.
   This means the choice is starker: either design a state-Markov policy (cheap
   quantum state prep, possibly weaker classical performance) or accept expensive
   state preparation.

**Pareto frontier hypothesis (testable):**

Architectures sit on a frontier in two dimensions:
- **Axis 1 (classical strength):** $p_{\text{success}}$ (or pass@N on a standard
  benchmark).
- **Axis 2 (quantum encodability):** $C_{\text{prep}}$ proxy, estimated from the
  effective context order $k$ and branching factor $b_{\text{eff}}$: roughly
  $C_{\text{prep}} = O(d \cdot b_{\text{eff}}^{k+1})$.

Improving $p_{\text{success}}$ via richer full-prefix conditioning may increase
effective $k$, raising $C_{\text{prep}}$. State-Markov designs lower $C_{\text{prep}}$
but may cap $p_{\text{success}}$.

**To make this rigorous:** need matched $p_{\text{success}}$ measurements for both
arms on the same benchmark. Currently we have $C_{\text{prep}}$ proxy data (from this
experiment) but not comparable pass rates. Frame as "evidence toward a frontier" until
both axes are measured. A good figure would plot model points in
$(p_{\text{success}}, C_{\text{prep}}\text{-proxy})$ space with Pareto-optimal points
highlighted.

A purpose-built "quantum-friendly" prover might condition on a *fixed-size summary*
of the proof history (like an RNN hidden state of bounded dimension, or a learned
proof-state embedding) rather than the raw tactic prefix. This would give
$O(d \cdot b \cdot |\text{summary}|)$ state prep while potentially retaining the
benefits of history conditioning. Whether such architectures can match the classical
proving strength of full-prefix decoders is an open empirical question.

**Possible framing for Section 8 (one paragraph, clearly flagged as exploratory):**
> "Our experiments reveal that the effective context order — and hence the state
> preparation cost — is an architectural property, not just a task property. This
> suggests a classical-quantum Pareto frontier: richer conditioning (full proof
> prefix) may improve classical proving strength but raises the cost of quantum
> state preparation. State-Markov architectures sit at one extreme (cheap state
> prep, potentially capped $p_{\text{success}}$); full-prefix decoders sit at the
> other (expensive state prep, potentially higher $p_{\text{success}}$). Whether
> architectures exist that are simultaneously strong classical provers and cheap
> to encode quantumly — for instance, by conditioning on fixed-dimensional proof
> state summaries — is an open design question that our framework makes precise."

## Full-Run Results (Phase 3+4)

**Date:** 2026-02-22
**Input:** `full_results.json` (995 problems, 4260 total steps, 4171 non-error steps)
**K-grid:** k ∈ {0, 1, 2, 3, 5, full}
**Beams:** 32
**Analysis:** `results/analysis.json` (computed locally via `analyze_results.py`)

### Failure Rate

89 steps had errors (2.1% of 4260 total). Well below the pre-registered 5% halt
threshold. All 89 are `scoring_failure` type, concentrated in 2 very deep theorems:
`MeasureTheory.snorm_le_snorm_fderiv_of_eq_inner` (depth 98, 45/98 steps failed) and
`MeasureTheory.addHaar_image_le_mul_of_det_lt` (depth 62, 44/62 steps failed). No
other theorem had any failures. Cause unresolved. These steps are excluded from all
subsequent analysis.

### Overall Distribution Properties

| Metric | Value | 95% CI |
|---|---|---|
| Mean entropy | 0.750 nats | [0.724, 0.777] |
| Effective branching factor exp(H) | 2.1 | — |
| Mean top-1 probability | — | — |
| Singleton steps (\|C_i\|=1) | 683 / 4171 (16%) | — |
| Multi-candidate steps (\|C_i\|≥2) | 3488 / 4171 (84%) | — |

**Comparison to ReProver:** b_eff = 2.1 vs ReProver's 13.7. DeepSeek produces
much more concentrated distributions (lower entropy), likely because the decoder-only
model with full context makes sharper predictions. Fewer unique candidates emerge
from 32 beams: 16% of steps collapse to a single unique candidate (vs ~0% for
ReProver with 64 beams). The informative signal lives in the 84% multi-candidate
steps.

### Summary Table (All Steps, Problem-Weighted)

| k | Mean KL | Median KL | 95% CI | Top-1 Agree | TV | ΔNLL |
|---|---|---|---|---|---|---|
| 0 | 1.2292 | 0.4446 | [1.1267, 1.3342] | 65.2% | 0.3263 | 5.7321 |
| 1 | 0.5409 | 0.0000 | [0.4748, 0.6096] | 74.5% | 0.2299 | 1.8451 |
| 2 | 0.3357 | 0.0000 | [0.2850, 0.3878] | 79.6% | 0.1810 | 0.7758 |
| 3 | 0.2213 | 0.0000 | [0.1821, 0.2632] | 83.6% | 0.1419 | 0.4271 |
| 5 | 0.1153 | 0.0000 | [0.0867, 0.1460] | 88.7% | 0.0942 | 0.1964 |
| full | 0 | 0 | [0, 0] | 100% | 0 | 0 |

**Key observations:**
1. **Aggregate KL is monotonically decreasing** in k — more history always helps
   *on average*, even though individual steps violate monotonicity.
2. **Median KL = 0 for all k ≥ 1.** The distribution is extremely heavy-tailed:
   most problems have near-zero KL at any k, but a minority of long proofs drive
   the mean. This means the "average" effective context order is dominated by a
   tail of deep proofs.
3. **No k satisfies the pre-registered 0.01 nats threshold** at the aggregate level.
   Even KL(5) = 0.115 [0.087, 0.146] is an order of magnitude above 0.01.
   This aggregate number is misleading — see depth-stratified results below.

### Summary Table (Multi-Candidate Steps Only, Problem-Weighted)

| k | Mean KL | 95% CI |
|---|---|---|
| 0 | 1.5912 | [1.4605, 1.7262] |
| 1 | 0.7013 | [0.6162, 0.7865] |
| 2 | 0.4412 | [0.3733, 0.5119] |
| 3 | 0.2958 | [0.2392, 0.3570] |
| 5 | 0.1493 | [0.1125, 0.1888] |

Excluding singletons raises all means by ~30%, confirming that singleton dilution
(KL=0 by construction when \|C_i\|=1) pulls the aggregate down.

### Depth-Stratified Results (Multi-Candidate, Problem-Weighted)

This is the most important table. The three pre-registered outcomes map cleanly
to depth bins:

| Depth Bin | Problems | Steps (multi) | k=0 | k=1 | k=2 | k=3 | k=5 |
|---|---|---|---|---|---|---|---|
| Short (1-4) | 729 | 1128 | 0.91 [0.78, 1.04] | 0.16 [0.12, 0.20] | 0.03 [0.01, 0.04] | **0.00** [0.00, 0.00] | **0.00** [0.00, 0.00] |
| Medium (5-8) | 141 | 721 | 2.75 [2.45, 3.06] | 1.43 [1.20, 1.68] | 0.85 [0.66, 1.07] | 0.47 [0.30, 0.69] | **0.04** [0.02, 0.06] |
| Long (9+) | 125 | 1639 | 3.85 [3.55, 4.17] | 2.72 [2.43, 3.02] | 2.14 [1.89, 2.41] | 1.64 [1.40, 1.89] | 1.05 [0.84, 1.28] |

**Denominator note:** "Problems" column shows total problems in each depth bin. CIs are
computed over the subset with at least one multi-candidate step (|C_i| >= 2): 650/729
short, 141/141 medium, 125/125 long. The 79 excluded short problems had all-singleton
steps (every beam collapsed to 1 unique candidate), contributing no KL data.

**All three pre-registered outcomes are observed simultaneously, stratified by depth:**

- **Outcome A (short proofs, depth 1-4):** KL(3) = 0.000 [0.000, 0.000].
  k=3 captures full history by construction for these proofs (max 4 steps,
  so k=3 sees at least 3 of the ≤3 prior tactics). Effectively state-Markov.
  KL(0) = 0.91 shows history *does* matter for these proofs at k=0, but the
  relevant history is short and easily captured. 729 of 995 problems (73%)
  fall in this regime.

- **Outcome B (medium proofs, depth 5-8):** KL(5) = 0.037 [0.019, 0.058].
  Near but not below the 0.01 threshold. KL(3) = 0.47 is still large.
  Recovery ratio at k=5 is ~99% (1 - 0.037/2.75). 141 problems (14%).

- **Outcome C (long proofs, depth 9+):** KL(5) = 1.05 [0.84, 1.28].
  Over 100× the 0.01 threshold. Even k=5 captures only 73% of the history
  information (1 - 1.05/3.85). 125 problems (13%) but 1639 multi-candidate
  steps (47% of the informative data).

### Step-Position Transition

KL grows sharply with step position. At informative positions (step > k, \|C_i\| ≥ 3):

| Step | n | KL(0) | KL(1) | KL(3) | KL(5) | Recovery(5) |
|---|---|---|---|---|---|---|
| 1 | 532 | 2.15 | 0.00* | 0.00* | 0.00* | 1.00 |
| 4 | 227 | 3.68 | 1.99 | 0.59 | 0.00* | 1.00 |
| 6 | 146 | 4.23 | 2.89 | 1.55 | 0.32 | 0.92 |
| 8 | 108 | 6.28 | 3.94 | 2.75 | 1.68 | 0.73 |
| 10 | 87 | 5.33 | 4.67 | 3.06 | 2.08 | 0.61 |
| 15 | 33 | 5.57 | 5.26 | 3.13 | 2.43 | 0.56 |
| 20 | 15 | 5.48 | 6.09 | 5.10 | 4.16 | 0.24 |

(* = step ≤ k, trivially zero. Recovery = 1 - KL(5)/KL(0).)

Beyond step ~12, recovery ratios become erratic and occasionally negative (KL(k) >
KL(0) — the anti-cooperation effect). The sample sizes also shrink rapidly: only
15 multi-candidate steps at position 20, dropping to 3-4 beyond step 30.

### Anti-Cooperation: Full-Run Results

**CONFIRMED as a significant finding.** All A_k CIs exclude zero.

| k | Raw A_k (step-level) | Bootstrap Mean | 95% CI | A_k (\|C_i\|≥2, sensitivity) |
|---|---|---|---|---|
| 1 | 28.9% (505/1750) | 23.7% | [21.0%, 26.6%] | 30.0% (650/2169) |
| 2 | 26.4% (387/1468) | 22.1% | [19.1%, 25.4%] | 28.1% (501/1786) |
| 3 | 22.5% (278/1236) | 19.8% | [16.6%, 23.3%] | 23.6% (355/1507) |
| 5 | 19.2% (174/906) | 15.5% | [12.2%, 18.9%] | 20.1% (221/1099) |

**Note on raw vs bootstrap rates:** Raw A_k is the step-level rate (anti-cooperative
steps / eligible steps). Bootstrap mean is the problem-weighted estimate (each problem
contributes equally regardless of step count). Raw rates are higher because long proofs
contribute disproportionate steps AND have higher anti-cooperation. The bootstrap
mean and CI are the correct inferential estimates.

**Eligibility filter:** Primary analysis uses |C_i| >= 3 and step > k to exclude
low-support steps and structurally zero-KL positions. This reduces the eligible problem
count from the depth-bin totals (e.g., short proofs with depth <= k have no eligible
steps for that k).

**By depth bin (primary \|C_i\| ≥ 3). Format: raw step-rate (bootstrap mean) [CI].**

| k | Short (1-4) | Medium (5-8) | Long (9+) |
|---|---|---|---|
| 1 | 17.1% (16.9%) [11.1%, 22.6%] | 24.8% (24.8%) [19.9%, 29.7%] | 32.0% (30.3%) [27.3%, 33.3%] |
| 2 | 15.4% (15.4%) [5.8%, 25.0%] | 19.2% (20.6%) [15.1%, 26.1%] | 29.0% (26.9%) [23.9%, 29.8%] |
| 3 | — | 15.1% (18.1%) [12.1%, 24.0%] | 24.1% (21.9%) [18.8%, 25.1%] |
| 5 | — | 6.7% (5.0%) [0.0%, 10.0%] | 19.9% (18.7%) [15.0%, 22.4%] |

Anti-cooperation is concentrated in long proofs and decreases with k. At k=5 for
medium proofs, it drops to 6.7% raw (5.0% bootstrap mean) with CI touching zero —
marginal significance. For long proofs, even k=5 has ~20% raw (18.7% bootstrap mean)
anti-cooperation rate with CI firmly excluding zero.

**Floor-hit diagnostics for anti-cooperative steps:**
- k=1: 31% have floor hits, mean \|C_i\|=5.7
- k=2: 25% have floor hits, mean \|C_i\|=5.8
- k=3: 24% have floor hits, mean \|C_i\|=5.6
- k=5: 20% have floor hits, mean \|C_i\|=5.7

~70-80% of anti-cooperative steps have NO floor hits, meaning the effect is not
primarily a floor/support-mismatch artifact. The mean \|C_i\| of ~5.7 is above the
primary filter threshold of 3, so these are not trivially low-support cases.

**Remaining caveats:**
1. The fixed full-context candidate support (candidates from k=full scored under
   other k) can structurally penalize truncated contexts. Union-support Method 1
   from the methodology would address this but has not been run.
2. The OOD hypothesis (partial history is out-of-distribution for a model trained
   on full history) remains a plausible cause but has not been isolated from
   genuine context-dependence effects.
3. Bootstrap CIs use problem-level resampling. Within-problem step correlation
   means the effective sample size for step-level rates is smaller than the raw
   step count suggests.

### High-KL Spike Inspection (KL > 10 nats)

| k | Spikes | Floor-hit % | Mean \|C_i\| | Median \|C_i\| |
|---|---|---|---|---|
| 1 | 155 | 55% | 6.5 | 6 |
| 2 | 117 | 48% | 6.4 | 6 |
| 3 | 82 | 49% | 6.8 | 6 |
| 5 | 53 | 47% | 6.8 | 6 |

About half of KL > 10 steps have floor hits, so roughly half of extreme KL values
are plausibly floor-inflated. The other half have non-trivial candidate sets and no
floor hits — genuine large divergences. The spike count decreases monotonically with
k (155 → 53), confirming that more history reduces extreme divergences on average.

### Epsilon-Floor Sensitivity (Pre-Registered)

Re-computed KL at three alternate floor values (methodology Section 2.2):

| k | eps=1e-10 | eps=1e-15 | **default (1e-20)** | eps=1e-30 |
|---|---|---|---|---|
| 0 | 0.436 | 0.937 | **1.229** | 1.398 |
| 1 | 0.266 | 0.459 | **0.541** | 0.587 |
| 2 | 0.183 | 0.295 | **0.336** | 0.355 |
| 3 | 0.129 | 0.196 | **0.221** | 0.234 |
| 5 | 0.070 | 0.103 | **0.115** | 0.123 |

**Interpretation:**
1. **KL values are sensitive to floor choice** — especially at k=0, where the
   strictest floor (1e-10) roughly halves the KL from 1.23 to 0.44. This confirms
   that a meaningful fraction of KL(0) comes from floor-dominated candidates: the
   k=0 model (no history) assigns near-zero mass to some candidates that the
   full-context model considers plausible.
2. **Monotone ordering is preserved** across all floors: KL(0) > KL(1) > ... > KL(5)
   regardless of floor choice. No qualitative conclusion changes.
3. **No threshold decision changes:** Even at eps=1e-10, KL(5) = 0.070 — still well
   above 0.01 nats. The "long proofs don't satisfy truncation" conclusion is robust.
   For depth-stratified results, short proofs give KL(3)=0 regardless of floor
   (structurally zero, not floor-dependent). Medium-proof KL(5) would be lower under
   eps=1e-10 but was already near-threshold.
4. **The default floor (1e-20) is conservative** — it inflates KL relative to
   stricter floors. A reviewer concerned about floor effects would find the 1e-10
   results more favorable to the truncation claim, but still insufficient for long
   proofs.
5. **Convergence toward eps=1e-30:** KL barely changes between 1e-20 and 1e-30
   (e.g., 1.229 → 1.398 for k=0), suggesting diminishing floor impact at very
   small epsilons. The distribution is dominated by candidates with measurable
   probability, not floor-level artifacts.

### Residual-Mass Threshold Sensitivity (Pre-Registered)

All checks report "inconclusive" at all thresholds (strict 0.05, default 0.10,
lenient 0.15) because mean residual mass ≈ 1.0 for all k. See protocol deviation
note above. For decoder-only sequence scoring, the absolute unnormalized probability
of any multi-token sequence is inherently tiny, so `1 - sum(exp(raw_scores))` is
always near 1.0 regardless of model confidence.

**Impact on paper claims:** The pre-registered residual-mass gate was designed to
bound the gap between measured KL (on renormalized distributions) and true KL (on
full model distributions). Since the gate is uninformative for decoder-only models,
this bridge is not available. However:
- All metrics (KL, TV, ΔNLL, top-1 agreement) are computed on renormalized
  distributions over the shared candidate set $\mathcal{C}_i$ and are internally
  self-consistent.
- The epsilon-floor sensitivity check (above) provides an alternative robustness
  test that IS informative: it shows how much the floor contributes to KL, which
  partially addresses the "what if the true distribution differs?" concern.
- The paper should state: "Residual mass is not identifiable for decoder-only
  sequence scoring; all divergence metrics are computed on renormalized distributions
  over the beam candidate set. Floor sensitivity analysis (Table X) confirms that
  qualitative conclusions are robust to floor choice."

### Outcome Mapping

**Pre-registered outcomes vs observed data:**

| Outcome | Pre-registered criterion | Observed | Depth bin |
|---|---|---|---|
| **A** | KL(full \|\| k=0) < 0.01 | Not at aggregate, but KL(3)=0.000 for short proofs | Short (1-4), 73% of problems |
| **B** | KL(full \|\| k≤3) < 0.01 | KL(5)=0.037 for medium (near threshold) | Medium (5-8), 14% of problems |
| **C** | KL(full \|\| k=5) > 0.01 | KL(5)=1.05 for long proofs | Long (9+), 13% of problems |

**All three outcomes co-occur in the same dataset, stratified by proof depth.**
This was not pre-registered as a possibility (the outcomes were framed as mutually
exclusive alternatives). The depth-dependent framing is the correct way to report
this.

**Effective context order by depth (using pre-registered 0.01 nats threshold):**
- Short proofs (1-4 steps): k* = 3 (k=2 gives KL=0.026 — above threshold; k=3 gives 0.000)
- Medium proofs (5-8 steps): k* ≈ 5 (KL(5)=0.037, near but above threshold)
- Long proofs (9+ steps): k* > 5 (KL(5)=1.05, far above threshold)

Note: for short proofs k=2 nearly achieves negligible KL (0.026 nats), but applying
the pre-registered 0.01 threshold strictly gives k*=3.

### C_prep Implications

Using the paper's formula $C_{\text{prep}} = O(d \cdot b_{\text{eff}}^{k+1})$
with b_eff = 2.1:

| Proof regime | k* | C_prep | vs tree-structured O(b^d) |
|---|---|---|---|
| Short (d≤4) | 3 | O(d · 2.1⁴) ≈ O(78) at d=4 | vs O(2.1⁴) ≈ O(19) per layer |
| Medium (d≤8) | ~5 | O(d · 2.1⁶) ≈ O(686) at d=8 | vs O(2.1⁸) ≈ O(378) per layer |
| Long (d=15) | >5 | O(d · 2.1^{k+1}) with k>5 | grows with k |

**Critical caveat:** b_eff = 2.1 is much lower than ReProver's 13.7. This
dramatically changes the C_prep calculus: even with high effective context order k,
$2.1^{k+1}$ grows slowly. At k=5: $2.1^6 ≈ 86$, so $C_{\text{prep}} \approx 86d$.
For a 15-step proof, that's ~1290 gates. Compare to ReProver's $13.7^1 \approx 14d$
(k=0, state-Markov), giving ~210 gates for d=15.

The tradeoff between the two architectures is:
- **ReProver:** b_eff=13.7, k=0. C_prep = O(14d). Simple but wide branching.
- **DeepSeek:** b_eff=2.1, k=depth-dependent. C_prep grows with k but b_eff is
  small, so the base is manageable. The problem is that k itself grows with d.

For the paper's Pareto frontier discussion (exploratory), these two points are:
- ReProver: (b_eff=13.7, k=0) → C_prep proxy = 14d
- DeepSeek short: (b_eff=2.1, k=3) → C_prep proxy = 19d
- DeepSeek medium: (b_eff=2.1, k=5) → C_prep proxy = 86d
- DeepSeek long: (b_eff=2.1, k>5) → C_prep proxy grows rapidly with k

### Checklist Resolution

Revisiting the pilot-era checklist from Observation 1:

| Item | Status | Finding |
|---|---|---|
| 1. A_k with CIs, \|C_i\|≥3, step>k | **DONE** | A_k = 19-29%, all CIs exclude zero |
| 2. Mean AND median KL by k | **DONE** | Mean >> median at all k; heavy-tailed |
| 3. KL>10 floor-hit rate and \|C_i\| | **DONE** | ~50% floor hits; ~50% genuine |
| 4. Union-support sensitivity (Method 1) | **DONE** | Union KL ≥ original KL at all k (all CIs exclude zero). Original method underestimated divergence. See Phase 5 results. |
| 5. Stratify by depth/step position | **DONE** | Anti-cooperation concentrated in long proofs |

### Runtime

- Pilot (100 problems, k ∈ {0,3,full}): ~4 hours on A100-80GB
- Full run (995 problems, k ∈ {0,1,2,3,5,full}): ~18 hours on A100-80GB
- Analysis (Cell 10 equivalent): ~2 minutes on MacBook (CPU, no GPU needed)
- Union-support sensitivity (Cell 11, 50 theorems): ~11 hours on A100-80GB
- Multiple Colab disconnects during full run; checkpoint resume worked correctly
  each time (re-run Cells 1-4, then Cell 9 or Cell 11)

## Results Links

| File | Location | Status |
|---|---|---|
| val.json | Google Drive: `My Drive/deepseek_experiment/data/val.json` | Complete |
| theorem_declarations.json | `deepseek/theorem_declarations.json` | Complete |
| full_results.json | `deepseek/full_results.json` (15.5 MB) | Complete |
| analysis.json | `deepseek/results/analysis.json` | Complete (computed locally) |
| analyze_results.py | `deepseek/analyze_results.py` | Standalone analysis script |
| union_support_results.json | `deepseek/union_support_results.json` | Complete |
| union_support_analysis.json | `deepseek/results/union_support_analysis.json` | Complete (computed locally) |
| analyze_union_support.py | `deepseek/analyze_union_support.py` | Standalone analysis script |

---

## Phase 5: Union-Support Sensitivity (Cell 11)

### Motivation

The main experiment (Cells 6-9) generates candidates only under k=full
(full context), then scores those same candidates under truncated contexts
(k=0,1,2,3,5). A reviewer can argue this "one-sided support" overestimates
KL: candidates generated under full context might not include tactics that
truncated contexts would have generated, inflating the apparent divergence.

Cell 11 addresses this by implementing Method 1 from the pre-registered
methodology: generate B=32 candidates under EACH k level independently,
take the union of all candidate sets, and recompute KL on this shared support.

### Design

- **Scope:** Top 50 long-proof theorems (d >= 9) ranked by original KL(5).
  Long proofs are where the support-bias concern has the most bite.
- **Excluded:** 2 theorems with known high failure rates
  (`snorm_le_snorm_fderiv_of_eq_inner` depth 98, `addHaar_image_le_mul_of_det_lt`
  depth 62) — 89/160 steps failed in the full run.
- **Guard:** Asserts k_levels = {0,1,2,3,5,full} to prevent accidentally
  running on pilot results.
- **Per step:**
  1. Load k=full candidates from full_results.json
  2. Generate B=32 under each k ∈ {0,1,2,3,5} (5 beam searches)
  3. Take union of all 6 candidate sets
  4. Force-score union under all 6 k levels
  5. Compute KL on (a) union support and (b) full-context-only support
- **Checkpoints:** Per-theorem to Google Drive
- **Runtime:** ~10-12 hours on A100-80GB (estimated from mid-run ~37s/step)
- **Memory:** Added `torch.cuda.empty_cache()` per step and `gc.collect()`
  per theorem after early run showed GPU RAM climbing to 78/80 GB before
  forced eviction. Stabilized at ~45-50 GB.

### Mid-Run Observations (theorems 1-22 of 50) — PRELIMINARY

**Important caveats:**
- These observations are from 22/50 theorems and may not hold for the full run.
- Cell 11 selects the top 50 long-proof theorems ranked by original KL(5) —
  this is a *stress test* on the highest-divergence subset, not a random sample.
  Results do not generalize to the full 995-theorem population or to short/medium proofs.
- Final conclusions require the full run + `analyze_union_support.py` with
  bootstrap CIs.

**Preliminary pattern: union-support KL tends to go UP, not down.** In the
first 22 theorems, this is the opposite of the reviewer concern (that one-sided
support inflates KL). Whether this holds across all 50 remains to be seen.

Representative steps from theorems 18-22:

| Theorem | Step | Orig KL(5) | Union KL(5) | +New cands | Direction |
|---|---|---|---|---|---|
| AList.union_comm_of_disjoint | 6 | 0.086 | 0.329 | +11 | ↑ |
| AList.union_comm_of_disjoint | 9 | 0.000 | 11.156 | +22 | ↑↑ |
| AList.union_comm_of_disjoint | 13 | 0.000 | 9.970 | +20 | ↑↑ |
| Polynomial.isNilpotent_iff | 8 | 0.000 | 1.548 | +37 | ↑ |
| Polynomial.isNilpotent_iff | 11 | 11.192 | 18.663 | +30 | ↑ |
| Equiv.Perm.nodup_toList | 7 | 1.141 | 0.868 | +18 | ↓ |
| Equiv.Perm.nodup_toList | 13 | 4.320 | 4.319 | +14 | = |
| Equiv.Perm.nodup_toList | 18 | 5.731 | 5.206 | +7 | ↓ |
| Equiv.Perm.nodup_toList | 25 | 1.601 | 23.811 | +8 | ↑↑ |
| Batteries.RBNode.Path.zoom_del | 11 | 0.000 | 3.151 | +22 | ↑ |
| Batteries.RBNode.Path.zoom_del | 12 | 0.000 | 5.515 | +31 | ↑ |
| Turing.TM1to1.stepAux_read | 12 | 0.987 | 12.904 | +16 | ↑↑ |
| Turing.TM1to1.stepAux_read | 14 | 5.816 | 2.930 | +6 | ↓ |
| Turing.TM1to1.stepAux_read | 18 | 3.869 | 0.931 | +14 | ↓ |

**Preliminary interpretation (subject to revision after full run):**

1. **"Hidden divergence" pattern:** Some steps that showed KL≈0 on
   full-context-only support (orig=0.000) show large divergence on union
   support (union=9-11). The truncated model generates different tactics
   that the full-context model assigns near-zero probability to, suggesting
   the original method may underestimate divergence at these steps.

2. **Substantial novel candidates:** Truncated contexts typically generate
   15-30 new candidates per step not in the full-context candidate set.
   The candidate sets are substantially different, suggesting that
   context truncation changes not just the probabilities but the
   identity of generated tactics.

3. **Mixed direction:** Some steps show union KL < original (the concern
   direction); others show union KL > original. The upward direction
   appears more common in the first 22 theorems, but this needs
   confirmation with bootstrap CIs on the full 50-theorem run.

4. **Potential confound — n_full_cands:** Steps with very few full-context
   candidates (n_full_cands ≤ 2) may show inflated ΔKL due to
   renormalization effects. This needs stratification in the final analysis.

5. **Selection bias reminder:** These are the 50 highest-KL(5) long proofs.
   If the pattern holds, it means support bias is not inflating KL for the
   *hardest* cases. But it says nothing about short/medium proofs or
   lower-divergence long proofs.

### Hypothesized Mechanism: Attention Sink Redistribution (speculative)

The mid-run data shows two patterns that demand explanation:
- **Anti-cooperation:** Partial history (k=1-3) can produce *higher* KL than
  no history (k=0), as if incomplete context actively misleads the model.
- **Ghost candidates:** Truncated contexts generate tactics that are completely
  absent from the full-context candidate set (15-30 new candidates per step),
  and the full-context model assigns near-zero probability to these.

A plausible architectural mechanism is **causal self-attention redistribution**.
Xiao et al. (ICLR 2024, "Efficient Streaming Language Models with Attention
Sinks") showed that autoregressive transformers learn to dump excess attention
mass onto the first few tokens of the sequence — "attention sinks" — because
softmax requires weights to sum to 1. Barbero et al. (2024, "Why do LLMs attend
to the first token?") provided the mechanistic explanation: deep transformers
use these early anchor tokens as a "no-op" signal that prevents over-mixing of
representations across layers.

When we truncate the proof prefix (removing early tactic history), those anchor
tokens are removed. The attention mass that was parked on them must redistribute
over the remaining local context, which can shift hidden representations and
produce candidate tactics absent under full-context decoding. This is consistent
with our observations:

- **Anti-cooperation:** Partial history preserves *some* anchors but removes
  others, creating a "worst of both worlds" attention pattern that is neither
  the stable full-context pattern nor the clean no-context baseline.
- **Ghost candidates at deep steps:** At later proof steps, the model has built
  up layer-wise representations that depend on the attention pattern established
  at early tokens. Removing those tokens disrupts the representation more
  severely than at early steps (where little context exists anyway).
- **Depth dependence of k\*:** Short proofs have few prefix tokens, so there
  are fewer anchors to lose. Long proofs accumulate more anchor dependencies,
  making truncation more disruptive.

**This remains a hypothesis in this study.** Testing it would require:
- Attention-mass tracking across layers under full vs truncated contexts
- Length-preserving truncation controls (replace early tactics with padding
  tokens to separate positional from content effects)
- Ghost-candidate validity rates (are the new candidates from truncated
  contexts valid Lean tactics, or garbage?)

**References:**
- Xiao et al., "Efficient Streaming Language Models with Attention Sinks,"
  ICLR 2024.
- Barbero et al., "Why do LLMs attend to the first token?", 2024.



### Status: COMPLETE (2026-02-23)

50/50 theorems completed. 932 non-error steps analyzed.
Results: `union_support_results.json`, analysis: `results/union_support_analysis.json`.

### Final Results

#### KL Comparison: Original (full-context-only support) vs Union Support

All means computed on explicitly paired steps (same step set for both).

| k | Original | Union | Δ(U-O) | Δ% | Bootstrap 95% CI | ↑ | ↓ | = |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.11 | 15.34 | +11.23 | +273% | [+9.71, +12.24] * | 845 | 32 | 55 |
| 1 | 3.38 | 8.41 | +5.03 | +149% | [+4.17, +5.32] * | 748 | 72 | 112 |
| 2 | 2.90 | 5.88 | +2.98 | +103% | [+2.41, +3.25] * | 670 | 95 | 167 |
| 3 | 2.43 | 4.55 | +2.12 | +87% | [+1.67, +2.33] * | 608 | 105 | 219 |
| 5 | 1.87 | 3.11 | +1.24 | +66% | [+0.79, +1.36] * | 499 | 117 | 316 |

\* = bootstrap CI excludes zero. All five do.

**Conclusion (for this top-50 long-proof stress test): Union-support KL ≥
original KL at every k level.** For the highest-divergence subset where
support bias has the most bite, the one-sided support concern goes the wrong
way — the original method *underestimated* divergence, not overestimated it.
Original conclusions are conservative for these cases.

#### Parity Check: kl_original vs kl_full_only

These should be identical (both measure KL on the full-context candidate
subset), and they are: correlation = 1.0000, max |diff| = 0.0000 at all k.
The scoring pipeline is internally consistent.

#### Candidate Overlap

- Full-context candidates per step: mean 4.4, median 4
- Union candidates per step: mean 16.6, median 16
- **68% of union candidates are novel** from truncated contexts (mean 12.2 new per step)
- Steps with zero new candidates: 54/932 (5.8%)
- Per-k new candidate counts (order-dependent — each k is processed sequentially,
  so later k levels have fewer "new" candidates after earlier ones claimed overlaps):
  k=0: 3.1, k=1: 3.3, k=2: 2.6, k=3: 1.8, k=5: 1.4 (means per step).

#### Stratification by n_full_cands

The n_full_cands ≤ 2 confound is real but does not drive the headline:

| Bin | Steps | Mean Δ(KL5) | 95% CI | P(Δ>5) |
|---|---|---|---|---|
| n_full_cands = 1 | 141 (15%) | +2.16 | [+1.42, +3.02] | 14.2% |
| n_full_cands = 2 | 147 (16%) | +1.36 | [+0.77, +2.03] | 10.9% |
| n_full_cands ≥ 3 | 644 (69%) | +1.01 | [+0.77, +1.28] | 7.1% |

Even restricting to n_full_cands ≥ 3 only (the cleanest comparison), the
headline is: original KL(5) = 2.49, union KL(5) = 3.50, Δ = +1.01.
The effect is smaller but still positive and significant.

The n_full_cands = 1 steps (15% of total) are structurally interesting:
original KL = 0.000 by construction (only one candidate → distribution is
a point mass regardless of k). Union support reveals the "true" divergence
hidden by the singleton support.

#### Hidden Divergence

65/932 steps (7.0%) had original KL(5) ≈ 0 but union KL(5) > 0.1.
- Mean union KL(5) in these steps: 4.73, median 1.55, max 30.98
- 89% of these steps had n_full_cands = 1 (singleton full-context candidate)
- These are steps where the model's context dependence was entirely invisible
  on the original support — the single full-context candidate was also the
  top candidate under truncated context, masking the fact that the
  *rest* of the distribution differs dramatically.

#### Per-Theorem Summary

46/50 theorems show Δ ≥ 0 (union KL ≥ original KL).
4 show Δ < 0:
- `summable_indicator_mod_iff_summable` (d=12): Δ = -0.69
- `Nat.count_modEq_card` (d=12): Δ = -0.52
- `MeasureTheory.L1.setToL1_congr_left'` (d=9): Δ = -0.19
- `MeasureTheory.setLIntegral_tilted'` (d=13): Δ = -0.17

All four have small |Δ| (< 0.7 nats). The dominant pattern is clear.

#### Selection Bias Reminder

These 50 theorems were selected as the highest-KL(5) long proofs (d≥9).
This is a **stress test** on the subset where support bias has the most bite.
The finding that even here the original method underestimates KL is strong
evidence that support bias does not inflate our main-experiment conclusions.
However, these results do not directly generalize to short/medium proofs or
lower-divergence long proofs.

#### Runtime

- 50 theorems, 932 non-error steps
- ~37-50s per step (5 beam searches + 6 force-scorings)
- Total: ~11 hours on A100-SXM4-80GB
- GPU RAM stabilized at ~45-50 GB after adding `torch.cuda.empty_cache()`
  per step (initially climbed to 78/80 GB before forced eviction)

## Phase 6: Gold-Path Replay Proxy (Operational Truncation Impact)

Date: 2026-02-24

Added Cell 12 in `experiment.py` and mirrored analysis in
`analyze_results.py` to compute an operational truncation-impact proxy from
existing results (no additional model inference):

\[
\log p_{\text{replay},k} = \sum_i \log p_k(\tau_i^{\text{gold}} \mid \text{prompt}_{k,i}),
\quad
\Delta \log p_k = \log p_{\text{replay},k} - \log p_{\text{replay},\text{full}}.
\]

Interpretation:
- \(\Delta \log p_k < 0\): truncation makes replaying the recorded gold
  trajectory less likely than full context.
- This is a trajectory-replay proxy, **not** closed-loop \(p_{\text{success}}\).

Key outputs (from `results/analysis.json`):
- Coverage: 995/995 theorems with complete per-step gold log-probs.
- Fraction hurt (\(\Delta \log p_k < 0\)):
  - \(k=0\): 61.5%
  - \(k=1\): 40.7%
  - \(k=2\): 27.1%
  - \(k=3\): 20.2%
  - \(k=5\): 12.1%
- Long proofs (\(d \ge 9\)) median replay inflation vs full context:
  - \(k=3\): \(10^{12.13}\)
  - \(k=5\): \(10^{5.61}\)

Use in paper:
- Operational bridge between KL and proof-path recoverability.
- Still requires a separate closed-loop search experiment for direct
  \(p_{\text{success}}(k)\) measurement.

## Phase 7: Closed-Loop p_success(k) Pilot (Cell 13)

Date: 2026-02-24

### Design

Cell 13 measures **actual closed-loop proving success** under context
truncation by interacting with Lean through LeanDojo. For each theorem and
each context level k, the model generates tactics step-by-step, each verified
by the Lean kernel via LeanDojo's `Dojo.run_tac()`. Success = Lean returns
`ProofFinished`.

Config:
- k_levels: `['full', 0, 1, 2, 3, 5]` (all 6 context levels)
- 30 theorems (stratified by depth)
- 32 attempts per theorem per k-level
- step_beam = 8 (generate 8 tactic candidates per step, try each in Lean,
  take first accepted)
- temperature = 0.6, top_p = 0.95, max_new_tokens = 128
- dojo_timeout_sec = 300
- Verbose logging (prints first tactic per k for first attempt)
- Failure reason summary per k-level (mean steps, reason counts)
- Fail-fast Dojo init: probe once per theorem, skip all k-levels if init fails

### Colab Environment Setup — Lessons Learned

Setting up LeanDojo on Colab for interactive proving was significantly more
complex than the beam-search experiment (Cells 1-11), which only needed the
model and tokenizer. Key issues encountered and resolved:

#### lean-dojo version compatibility

- **LeanDojo Benchmark 4** (val.json) was traced with **lean-dojo 2.0.0**
  (confirmed from `ReProver/data/leandojo_benchmark_4/metadata.json`).
- lean-dojo 2.x requires Python <3.12. Colab runs Python 3.12.12.
- lean-dojo 4.20.0 is the only version installable on Python 3.12, but its
  REPL protocol is incompatible with 2.0.0-traced repos (produces
  `DojoInitError: Unexpected EOF` on every theorem).
- **Solution:** `pip install lean-dojo==2.2.0 --ignore-requires-python`.
  The Python 3.12 constraint is conservative (untested), not a real
  incompatibility — 2.2.0 imports and runs fine on 3.12.

#### Remote cache download

- lean-dojo 2.2.0's `cache.get()` downloads from
  `https://dl.fbaipublicfiles.com/lean-dojo/<repo-key>.tar.gz` (~2.5 GB).
- Download sometimes fails transiently. Manual `wget` to
  `~/.cache/lean_dojo/<repo-key>.tar.gz` followed by lean-dojo's own
  extraction logic works as a fallback.
- **Important:** Do NOT manually extract the tar.gz with `tar -xzf`. The
  tar.gz has a nested directory (`mathlib4/` inside the repo-key dir), and
  lean-dojo's `cache.get()` expects this nesting:
  `~/.cache/lean_dojo/<repo-key>/mathlib4/`. Flattening it breaks the
  `assert cache_path.exists()` check in `cache.py:57`.

#### Lean toolchain

- The benchmark requires `leanprover/lean4:v4.10.0-rc1` (from
  `lean-toolchain` in the traced repo).
- Colab's elan defaults to latest stable (v4.28.0). Must explicitly set:
  `elan default leanprover/lean4:v4.10.0-rc1`
- This setting is lost on every runtime restart.
- Toolchain mismatch alone does NOT cause the EOF error (tested both
  toolchains with lean-dojo 2.2.0 — same result when version was wrong).

#### Missing dependency build artifacts (ROOT CAUSE)

- The traced repo's `.lake/build/lib/` contains only `Mathlib/` oleans and
  `Lean4Repl.olean`. Dependency package oleans (Batteries, Qq, Aesop,
  ProofWidgets, Cli, ImportGraph) are NOT included in the distributed
  tar.gz. The traced repo ships with dependency source code in
  `.lake/packages/` but not the compiled artifacts — likely to reduce
  the archive size.
- `lake env` generates `LEAN_PATH` pointing to each package's
  `.lake/build/lib/` (e.g., `.lake/packages/batteries/.lake/build/lib/`),
  but these directories don't exist.
- Result: `lake env lean <file>` fails with
  `error: unknown module prefix 'Batteries'`, which causes LeanDojo's
  pexpect-based REPL to see an empty buffer → `DojoInitError: Unexpected EOF`.
- **Solution:** Build ALL 6 dependencies from source (source code IS present
  in `.lake/packages/`):
  ```
  cd <traced_repo>/mathlib4 && lake build Batteries Qq Aesop ProofWidgets Cli ImportGraph
  ```
  Building Batteries alone is NOT sufficient — the gate check still fails.
  All 6 must be built. Takes ~5-15 min on Colab. Only needed once per
  session (persists until runtime restart wipes the cache).

#### Setup order matters

Correct order for Colab setup:
1. `pip install lean-dojo==2.2.0 --ignore-requires-python` (triggers restart)
2. After restart: install elan, set toolchain to v4.10.0-rc1
3. Run Cells 1-4 (model, data, functions) — do this AFTER pip install to
   avoid losing model state to restart
4. Clear stale lean-dojo cache if re-running
5. Gate check: verify Dojo works on one theorem before running Cell 13
6. Build missing dependencies if needed

See `COLAB_CLOSED_LOOP_PSUCCESS_INSTRUCTIONS.md` for full step-by-step.

### Status

- Gate check PASSED after building all 6 dependency packages
  (Batteries alone was not sufficient; needed Qq, Aesop, ProofWidgets, Cli,
  ImportGraph as well). Dojo init succeeds, `run_tac("skip")` returns
  `TacticState`.
- Smoke test PASSED (2026-02-24). First theorem generates 6 candidates
  under k=full, first candidate: `refine Finset.card_le_card _`.
  Pipeline confirmed working end-to-end.
- Full run STARTED (2026-02-24). 50 theorems, 32 attempts, 6 k-levels.
  Checkpointing to Drive after each theorem.

### Config Changes (2026-02-24)

Prescreen was crashing at theorem #83 due to uncaught `DojoTacticTimeoutError`.
Additionally, original prescreen found mostly d=1 theorems (9 of 16 provable),
which are useless for measuring context truncation impact. Changes made:

1. **Bug fix:** Added `DojoTacticTimeoutError` to prescreen exception handler
2. **Incremental checkpointing:** Prescreen now saves after each theorem
   (was only saving at end, so crash = lost all progress)
3. **min_depth=3 filter:** Pool now excludes d=1-2 theorems (reduces 995 to 453)
4. **pool_size=995:** Screen all eligible theorems (453 after filter)
5. **attempts=8:** Doubled from 4 to give deeper theorems more chances
6. **num_theorems=50:** Increased from 30 for better statistical power

### Theoretical Notes (to address after run completes)

**Proposition A: p_success preservation bound.**
Connect Section 7 KL measurements to operational p_success guarantees via
Pinsker's inequality and the chain rule for KL over autoregressive trajectories:

$$p_{\text{success}}(k) \geq p_{\text{success}}(\text{full}) - \sqrt{\frac{1}{2}\sum_{i=1}^{d} \overline{\text{KL}}_i}$$

where $\overline{\text{KL}}_i = \mathbb{E}_{\tau_{<i} \sim \pi_{\text{full}}}[\text{KL}(\pi_{\text{full}}(\cdot|\tau_{<i}) \| \pi_k(\cdot|\tau_{i-k:i-1}))]$
are exactly the per-step KL values measured in Section 7.

Derivation:
1. |p_success(full) - p_success(k)| ≤ TV(π_full^traj, π_k^traj)  [TV bounds event probability gaps]
2. TV ≤ √(KL_traj / 2)  [Pinsker]
3. KL_traj = Σ_i KL_i  [chain rule for autoregressive factorization]

This directly bridges distributional measurements → operational guarantees.
Pinsker is known to be loose, so the bound will be conservative (predicted δ
larger than observed p_success drop). Compare against closed-loop data once
available.

**Proposition B: End-to-end truncation tradeoff.**
Truncation reduces C_prep but may degrade p_success. The truncated quantum
algorithm has lower total gate cost when:

$$\frac{2C_{\text{prep}}(k) + C_V}{\sqrt{p_{\text{success}}(k)}} < \frac{2C_{\text{prep}}(\text{full}) + C_V}{\sqrt{p_{\text{success}}(\text{full})}}$$

Substituting Proposition A's bound for p_success(k) gives a sufficient condition
purely in terms of measured KL, b_eff, k, and d. This formalizes the intuition
that Markov truncation is net-beneficial when the gate savings from reduced
C_prep outweigh the √p_success penalty from distributional mismatch.

With measured parameters: C_prep(k) = O(d · b_eff^{k+1}), b_eff = 2.1,
C_V ≈ 10^6. For short/medium proofs where KL(k) ≈ 0, the bound is trivially
satisfied (no p_success loss, only C_prep savings). For long proofs, the
tradeoff depends on the magnitude of Σ KL_i.

**Corollary candidate (after Theorem 1):**
If closed-loop data confirms p_success(k) ≈ p_success(full) for short/medium
proofs, the truncation tradeoff inequality becomes the paper's key practical
result — the exact decision boundary for when Markov truncation is
net-beneficial for the quantum algorithm:

$$\frac{2C_{\text{prep}}(k) + C_V}{\sqrt{p_{\text{success}}(k)}} < \frac{2C_{\text{prep}}(\text{full}) + C_V}{\sqrt{p_{\text{success}}(\text{full})}}$$

When p_success(k) ≈ p_success(full) (denominators cancel), this reduces to
C_prep(k) < C_prep(full), which is trivially satisfied by truncation. The
interesting regime is when truncation *does* degrade p_success — then the
inequality quantifies whether the C_prep savings outweigh the √p_success
penalty. Proposition A's Pinsker bound provides a sufficient condition using
only measured KL values.

**Existential claim (the punchline):** There exists $k \ll d$ such that the
above inequality holds. This is the empirically testable statement that makes
the whole framework practical — truncation to a small context window is not
just an approximation but a net improvement for the quantum algorithm's total
cost. The closed-loop data provides the first direct evidence: if
p_success(k=3) ≈ p_success(full) for short/medium proofs, then k=3 ≪ d
satisfies the inequality because C_prep(3) = O(d · b^4) ≪ C_prep(full) = O(b^d)
while √p_success barely changes. The KL measurements bound *how small* k can
be before p_success degrades; the closed-loop data validates whether the
degradation actually materializes.

Section 6.3 currently discusses this qualitatively. With the closed-loop data,
we can instantiate both sides with measured parameters and show the inequality
holds for short/medium proofs under measured (b_eff, k*, p_success(k)).

**Where these fit in the paper:**
- Proposition A → new result between Section 7.3 and 7.4, or in Section 4
  alongside the C_prep analysis
- Proposition B + Corollary → Section 6.3 (end-to-end analysis), using
  measured parameters. Could be a Corollary to Theorem 1.
- Closed-loop data → empirical validation that the bound is directionally
  correct (even if loose)

## Phase 8: Paper Tightening Plan (Post Closed-Loop)

**Date:** 2026-02-25
**Context:** Mid-run analysis (14/44 theorems) reveals that C_prep is negligible
relative to C_V at b_eff = 2.1 — the truncation tradeoff inequality holds
trivially, not through a delicate balance. The narrative needs recalibration:
the data landed in a friendly corner of the parameter space.

### Narrative recalibration

The original arc built toward "does the truncation tradeoff work?" The answer
is "trivially yes, because C_prep ≪ C_V." This deflates the theoretical
machinery around Propositions A/B. The new punchline should be:

> We identified C_prep as the potential dealbreaker. We measured it. It turns
> out to be negligible — not because of clever truncation, but because real
> provers have b_eff ≈ 2, not 32. The state preparation concern dissolves for
> concentrated policies. The actual bottleneck is purely C_V and κ.

The closed-loop data's primary value is confirming p_success(k) ≈ p_success(full)
for k ≥ 2, which means truncation is free lunch for short/medium proofs.

### Checklist for paper incorporation

1. **Freeze the evaluation cohort.**
   Use only theorem rows complete across all k (0,1,2,3,5,full) and state
   clearly this is conditional on the prescreened set. **Status:** Already
   frozen — prescreen caches to `closed_loop_prescreen.json` with
   `complete: True`; the 44 provable theorems (min_depth=3) are locked.
   Subsequent runs load from cache.

2. **Re-express the punchline as a certifiable condition.**
   Define
   $$\tau_k := \frac{2C_{\text{prep}}(k) + C_V}{2C_{\text{prep}}(\text{full}) + C_V}.$$
   The truncation inequality is equivalent to
   $$p_k > \tau_k^2 \cdot p_{\text{full}}.$$

3. **Use one-sided confidence bounds for $p_k$ and $p_{\text{full}}$.**
   For each $k$, compute lower bound $L_k$; for full compute upper bound
   $U_{\text{full}}$ (Clopper-Pearson or Wilson, pre-chosen).

4. **State and prove the certification theorem.**
   With probability $\geq 1 - \delta$, if
   $$L_k > \tau_k^2 \cdot U_{\text{full}},$$
   then truncation at $k$ is net beneficial.
   (Use CI coverage + union bound over all tested $k$.)

5. **Define the decision rule $k^*$.**
   $$k^* = \min\{k : L_k > \tau_k^2 \cdot U_{\text{full}}\}.$$
   This becomes the practical algorithmic output of the paper.

6. **Targeted extra sampling (if needed).**
   If any $k$ is marginal (CI straddles the threshold), consider additional
   attempts for that k-level to resolve.

7. **Main figure = pooled break-even plot.**
   Blended plot across k ∈ {0,1,2,3,5,full} as main figure; depth-stratified
   results go to text/table/appendix.

8. **Scope claims tightly.**
   "Certified on prescreened provable LeanDojo subset" + clear note that
   $C_{\text{prep}}$ is a proxy model (b_eff = exp(H), not exact gate count).

### Analysis and plotting scripts

- `analyze_closed_loop.py` — standalone analysis of checkpoint/results JSON
- `plot_closed_loop_break_even_aggregate.py` — pooled break-even figure

## Roadmap: Top-Tier Conference Preparation

**Date:** 2026-02-25
**Context:** External advice on what a top-tier venue (STOC/FOCS/QIP) would
require, and assessment of what's achievable in what timeframe. The current
paper is cross-disciplinary by design; these notes plan the path to
strengthening the theoretical core for a stronger venue, possibly as a
follow-up paper.

### What top-tier needs (external advice)

- Technical novelty with nontrivial new theorems experts can't deduce by
  composing known results
- Sharpened, formal assumptions and rigor (less or no fresh randomness,
  correlated/adversarial noise models)
- Tight upper and matching lower bounds under realistic complexity models
- Focus mainly on theory, minimizing empirical emphasis or moving it to
  appendix
- Clear, reproducible code/artifacts supporting theoretical claims

### Directions ranked by tractability

#### 1. End-to-end certification theorem with finite-sample bounds [NEAR-TERM]

**Tractability:** High — framework already sketched (Phase 8 items 2-5).
**What it requires:**
- Formal statement with Clopper-Pearson bounds on $p_k$ and $p_{\text{full}}$
- Union bound over tested k-levels for simultaneous coverage
- Concentration argument connecting finite-sample estimates to population
  quantities
- Rigorous statement of $k^* = \min\{k : L_k > \tau_k^2 \cdot U_{\text{full}}\}$
  with coverage guarantee

**Why it counts as novel:** Not trivially derivable because it involves the
specific interplay of measured quantities (b_eff, k, p_success) with the
quantum cost model. It's also the natural algorithmic output of the empirical
pipeline — the data feeds directly into the bound. This is a theorem that
*requires* the empirical framework to state.

**Target:** Include in current paper revision.

#### 2. Relax A3/A4: correlated and adversarial noise models [SUBSTANTIAL]

**Tractability:** Medium — multiple months of focused theoretical work.
**Why it matters:** The fresh-randomness assumption (A3) is the paper's most
criticizable vulnerability. Reviewers at theory venues will push on this.

**Two concrete paths:**

**(a) Correlated noise with bounded correlation length.** If PRM errors are
correlated within windows of size $\ell$ but independent across windows,
group $\ell$ calls into blocks and do block-level majority vote. Overhead
becomes $O(\ell / \epsilon^2)$ instead of $O(1/\epsilon^2)$. This is a real
theorem that isn't trivial because you need to handle coherent interaction
between correlated oracle calls within blocks. The correlation length $\ell$
becomes a new measurable parameter (analogous to how $k$ parameterizes
context dependence).

**(b) Adversarial noise with a budget.** If at most a $\delta$-fraction of
nodes along the solution path can have adversarial (worst-case) error, the
rest being bounded-error, you get a hybrid result. This connects to
fault-tolerant quantum computation ideas and would be genuinely novel in the
backtracking context. The theorem would characterize the critical
$\delta$-threshold below which quadratic speedup survives.

Either of these would meaningfully strengthen Theorem 3 and give something
a reviewer can't dismiss as "known techniques composed."

**Target:** Follow-up paper or major revision. Not current submission.

#### 3. Stronger lower bounds beyond BBBV [HARD — SEPARATE PAPER]

**Tractability:** Low — PhD-level theory contribution.
**What it would look like:** Prove that even given the full probability vector
of $\pi_\theta$ as classical advice, no quantum algorithm can achieve better
than $f(p_{\text{success}}, k, b)$ queries for policy family $\mathcal{F}$.
This requires new lower bound techniques — probably polynomial method or
adversary method arguments tailored to structured distributions.

**Why Theorem 2 is limited:** The current lower bound reduces to unstructured
search via a uniform-policy construction. This is tight for worst-case but
says nothing about structured policy families (heavy-tailed, compositionally
factored, etc.). A reviewer at QIP will note this gap.

**Possible approach:** Show that for the class of $k$-Markov policies with
branching factor $b$, the query complexity is $\Omega(1/\sqrt{p_{\text{success}}})$
even with full knowledge of the conditional probability tables. This would
require constructing hard verifier instances that are indistinguishable under
the advice, which is a genuine lower bound contribution.

**Target:** Future work. Explicitly flag in current paper as open (already
done in Section 9, Open Problem 3).

### Submission strategy

**Near-term (current paper + closed-loop data + certification theorem):**
Submit to a strong interdisciplinary venue (AAAI, IJCAI) or quantum
information journal (Quantum, npj Quantum Information, QST). The
cross-disciplinary framing is a strength at these venues. The empirical
methodology and novel measurements (concentration-context tradeoff,
anti-cooperation, closed-loop validation) are the differentiators.

**Follow-up (directions 2+3):**
A pure theory paper that cites the empirical results from the first
publication. Relaxing A3/A4 to correlated noise + proving advice-model lower
bounds would make a genuine STOC/QIP submission. The first paper establishes
the framework and measurements; the second paper deepens the theory.

This two-paper strategy lets the measurements get published (and cited) while
taking the necessary time on the harder theory. Trying to do everything in
one paper risks either delaying publication or diluting the theoretical
contribution with empirical bulk.

## Phase 9: Paper Incorporation (2026-02-26)

**Status:** COMPLETE

Closed-loop results (44 theorems, 41 complete-across-k, 32 attempts per
theorem per k-level) incorporated into paper.md:

1. **Abstract** — Added sentence on closed-loop validation finding
2. **Contributions** — Added item 6 (closed-loop validation)
3. **Paper organization** — Updated Section 7 description
4. **Section 6.3 Table 1a** — Added measured DeepSeek p_success(full) and
   p_success(k=5) by depth bin with footnote on prescreened subset
5. **Section 6.3 text** — Updated "revisit once matched measurements
   available" → reference to Section 7.5 validation
6. **New Section 7.5** — "Closed-loop success rate under truncation":
   setup, main results table (paired bootstrap CIs), depth-stratified
   table, break-even analysis, caveats
7. **Section 7.5 → 7.6** — Renumbered old implications section
8. **Limitation 1** — Replaced "closed-loop is next step" with reference
   to Section 7.5 findings; noted C_prep dissolves for concentrated policies
9. **Open Problem 4** — Noted partial resolution via Section 7.5
10. **Discussion** — Added paragraph: C_prep negligible at all k for
    b_eff=2.1, practical question is p_success preservation not C_prep
    minimization
11. **Conclusion** — Strengthened with empirical pipeline summary and
    key practical finding

**Key narrative:** C_prep is a non-issue for concentrated policies
(b_eff ≈ 2). The break-even condition collapses to p_success preservation.
k ≥ 2 suffices for short proofs, k = 5 for medium proofs. The actual
bottleneck is C_V and κ.

**Analysis scripts used:**
- `analyze_closed_loop.py` — produced `results/closed_loop_psuccess_local_analysis.json`
- `plot_closed_loop_break_even_aggregate.py` — produced break-even figure and data JSON
