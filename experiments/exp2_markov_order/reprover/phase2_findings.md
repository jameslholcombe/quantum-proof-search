# Phase 2 Findings: Smoke Test — ReProver Tactic Generator

**Date:** 2026-02-18
**Source:** LeanDojo Benchmark 4 val.json, 5 problems with proof depth 2-8

## 1. Model Configuration

| Parameter | Value |
|---|---|
| Model | `kaiyuy/leandojo-lean4-tacgen-byt5-small` |
| Parameters | 299,637,760 |
| Architecture | T5ForConditionalGeneration (ByT5 byte-level tokenizer) |
| Device | MPS (Apple Silicon GPU) |
| Beam width | 16 (smoke test; full experiment uses 64) |
| Max input seq len | 2048 |
| Max output seq len | 512 |
| Length penalty | 0.0 |

## 2. Problem Selection

5 problems selected from val.json with proof depths ranging from 2 to 8:

| # | Theorem | Depth |
|---|---|---|
| 1 | `WithLp.prod_nnnorm_eq_add` | 2 |
| 2 | `exists_sum_eq_one_iff_pairwise_coprime'` | 2 |
| 3 | `finrank_eq_one_iff_of_nonzero` | 3 |
| 4 | `List.findIdx_le_length` | 4 |
| 5 | `MeasureTheory.Lp.snorm_lim_le_liminf_snorm` | 8 |

## 3. Results

### 3.1 Accuracy

| Metric | Value |
|---|---|
| Top-1 accuracy | 4/19 = 21.1% |
| Top-5 accuracy | 5/19 = 26.3% |
| Top-16 accuracy | 5/19 = 26.3% |
| Total proof steps | 19 |

The 21.1% top-1 accuracy is reasonable for a small model on diverse problems. The ground truth tactic matched the model's top prediction at 4 steps (mostly `simp` and common tactics).

### 3.2 Distribution Properties

| Metric | Value |
|---|---|
| Mean entropy | 1.612 nats |
| Median entropy | 1.613 nats |
| Mean top-1 probability | 0.464 |
| Mean residual mass | 1.17e-16 (effectively 0) |
| Candidates per step | 16 (all steps) |

The distributions are well-formed:
- Renormalized probabilities sum to exactly 1 (residual mass < 1e-15)
- Entropies are all positive (min: 0.813 nats)
- No NaN or Inf values in any computed statistic

### 3.3 Timing

| Metric | Value |
|---|---|
| Mean per-step | 5.85s |
| Total time | 111.1s |
| Device | MPS (Apple Silicon) |

At ~6s/step with 16 beams, the full experiment with 64 beams on all val-split problems (~4260 steps) would take:
- 16 beams: ~4260 × 6s ≈ 7 hours
- 64 beams: likely ~4× slower ≈ 28 hours (may need to subsample or use Colab)

**Note:** CPU inference was untractably slow (>12 min for a single step with 64 beams). MPS provided critical acceleration.

## 4. Sanity Checks

All 5/5 checks passed:

| Check | Result |
|---|---|
| Distributions sum to ~1 | PASS (residual: 1.17e-16) |
| All entropies non-negative | PASS (min: 0.813) |
| Top-1 accuracy > 10% | PASS (21.1%) |
| All steps have ≥ 2 candidates | PASS (min: 16) |
| No NaN/Inf in statistics | PASS |

## 5. Key Observations

1. **The model generates reasonable tactics.** Even with only the goal state as input (no history, no retrieved premises), the top-1 prediction is often a plausible tactic for the given proof state.

2. **Distributions are moderately peaked.** Mean top-1 probability of 0.464 means the model assigns nearly half the probability mass to its best guess, with the rest spread across 15 alternatives. Entropy of ~1.6 nats corresponds to an effective support of ~5 equally-likely alternatives.

3. **Ground truth often not in top-16.** Top-16 accuracy of 26.3% means the actual tactic used in the proof appears in the beam only about 1/4 of the time. This is expected — Lean proofs often use specialized tactics that a general model may not prioritize, and there are many valid tactics at any given step.

4. **MPS works correctly.** The ByT5 model runs on Apple Silicon GPU without issues. This is the viable path for the full experiment.

## 6. Implications for the Paper

### 6.1 Finite Effective Policy Validation

The beam search with renormalization produces a valid probability distribution. The methodology's assumption of a "finite effective policy" over B=64 candidates is well-supported.

### 6.2 State-Only Sufficiency

Since ReProver is already state-Markov (Phase 0 finding), and the state-only model achieves reasonable top-1 accuracy (21.1%), the distributions from state-only inputs are meaningful for the paper's analysis.

### 6.3 Diagnostic Ablation Feasibility

The pipeline is end-to-end functional. We can now:
1. Scale up to the full val split with 64 beams
2. Load the retrieval-augmented model for comparison
3. Compute KL divergences between state-only and retrieval-augmented distributions

## 7. Next Steps

1. **Scale to full val split:** Run 64-beam inference on all ~995 theorems with tactics (4260 steps)
   - Estimated time: may need batching or Colab for 64 beams
   - Alternative: use 32 beams as compromise
2. **Download retrieval-augmented model:** `kaiyuy/leandojo-lean4-retriever-tacgen-byt5-small`
3. **Compute diagnostic ablation:** KL(π_retrieval || π_state-only) at each proof step
4. **Analyze:** Distribution divergence by proof depth, entropy correlation, etc.

## 8. Detailed Results

Full per-step results saved to `smoke_test_results.json` (JSON format with all candidate tactics, probabilities, entropy, timing, and ground-truth match information).
