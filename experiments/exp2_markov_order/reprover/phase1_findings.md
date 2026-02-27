# Phase 1 Findings: Environment Setup and Goal-State Diversity Census

**Date:** 2026-02-18
**Source:** LeanDojo Benchmark 4, downloaded from Zenodo (record 12740403)

## 1. Environment Setup

### Python Environment
- **Location:** `paper_idea/experiments/.venv/` (Python 3.10.4)
- **Key packages:** lean-dojo 4.20.0, transformers 5.2.0, torch 2.10.0, numpy, matplotlib, scipy

### Data
- **Source:** [LeanDojo Benchmark 4](https://zenodo.org/records/12740403) (Lean 4 / Mathlib)
- **Download:** 64.9 MB tarball → `data/leandojo_benchmark_4/`
- **Splits:** random/{train.json, val.json, test.json} + corpus.jsonl + metadata.json
- **Note:** No elan/Lean installation required — the benchmark includes pre-extracted proof traces

### Benchmark Data Format

Each theorem JSON entry contains:
```json
{
  "url": "https://github.com/leanprover-community/mathlib4",
  "commit": "...",
  "file_path": "Mathlib/...",
  "full_name": "Theorem.name",
  "start": [line, col],
  "end": [line, col],
  "traced_tactics": [
    {
      "tactic": "simp",
      "annotated_tactic": "simp",
      "state_before": "n : ℕ\n⊢ ...",
      "state_after": "..."
    },
    ...
  ]
}
```

## 2. Dataset Statistics

| Split | Theorems | With tactics | Steps | Unique states | Mean depth | Max depth |
|---|---|---|---|---|---|---|
| train | 118,517 | ~59,200 | 250,814 | 249,015 | 2.1 | 128 |
| val | 2,000 | 995 | 4,260 | 4,251 | 2.1 | 98 |
| test | 2,000 | 992 | 4,506 | 4,486 | 2.3 | 105 |

**Note:** ~50% of theorems have zero traced tactics (term-mode proofs, not tactic proofs). These are excluded from all analyses.

## 3. Goal-State Diversity Census (THE KEY FINDING)

### 3.1 Cross-Theorem Collisions

| Split | States in >1 theorem | Collision rate |
|---|---|---|
| val | **0** | 0.000 |
| test | **0** | 0.000 |
| train (5k sample) | N/A | 0.004 |

**Zero cross-theorem state collisions** in both val and test splits. No proof state string appears in more than one theorem.

### 3.2 Within-Theorem State Duplicates

| Split | Theorems with duplicates | Out of | Rate |
|---|---|---|---|
| val | 9 | 995 | 0.9% |
| test | 19 | 992 | 1.9% |

These are cases where the same goal-state string appears at two different depths within a single proof (e.g., a tactic that partially transforms the goal and returns to a similar-looking state). All 9 val-split duplicates involve a single state appearing exactly twice.

### 3.3 Per-Depth Diversity

In the val split, **every depth level has zero collision rate**:

| Depth | Total states | Unique states | Collision rate |
|---|---|---|---|
| 0 | 995 | 995 | 0.0000 |
| 1 | 639 | 639 | 0.0000 |
| 2 | 453 | 453 | 0.0000 |
| 3 | 338 | 338 | 0.0000 |
| 4 | 266 | 266 | 0.0000 |
| 5 | 216 | 216 | 0.0000 |
| ... | ... | ... | 0.0000 |

This pattern holds at every depth up to the maximum.

### 3.4 Depth Distribution

The proof depth distribution is highly concentrated at shallow depths:

| Depth | Count | Cumulative % |
|---|---|---|
| 0 (no tactics) | 1005 | 50.2% |
| 1 | 356 | 68.0% |
| 2 | 186 | 77.3% |
| 3 | 115 | 83.1% |
| 4 | 72 | 86.7% |
| 5 | 50 | 89.2% |
| 10+ | ~100 | 95.2%+ |
| 20+ | ~20 | 99.1%+ |

83% of theorems with tactics have proofs of depth ≤ 3.

## 4. Implications for the Paper

### 4.1 Markov Order Question: Trivially Answered

Per the methodology (Section 3.1, Case A):

1. **ReProver is state-Markov by architecture** (Phase 0 finding): k = 0 with respect to tactic history.
2. **Goal states are essentially unique** (this finding): the collision rate is < 0.5% overall and exactly 0% in the cross-theorem case.
3. **The data sparsity fallback applies** (methodology Section 3.1): we report the goal-state diversity census rather than attempting conditional distribution comparisons.

### 4.2 For the Paper's Quantum State Preparation Analysis

The zero-collision finding means:
- At each proof depth d, every proof step has a unique goal state
- The state preparation circuit U_d must handle as many distinct inputs as there are proofs reaching depth d
- There is no "re-use" of goal-state encoding across theorems
- The effective branching factor for state preparation equals the number of distinct proofs reaching that depth, not a smaller quantity from state sharing

**Paper conclusion:** "For the LeanDojo Benchmark 4 mathlib dataset, goal-state strings are nearly always unique across theorems (zero cross-theorem collisions in the val/test splits). The state preparation circuit at each depth must therefore encode as many distinct conditional distributions as there are proofs reaching that depth."

### 4.3 Remaining Experiment: Diagnostic Ablation

The remaining interesting analysis is the **state-only vs retrieval-augmented diagnostic** (methodology Section 7):
- Compare tactic distributions when the model sees only the goal state vs goal state + retrieved premises
- This measures whether state preparation needs to encode retrieval, or whether the goal state alone suffices

## 5. Available ReProver Checkpoints (HuggingFace)

| Model | Input | HuggingFace path |
|---|---|---|
| State-only tactic generator | Proof state | `kaiyuy/leandojo-lean4-tacgen-byt5-small` |
| Premise retriever | Proof state → embedding | `kaiyuy/leandojo-lean4-retriever-byt5-small` |
| Retrieval-augmented generator | Premises + state | `kaiyuy/leandojo-lean4-retriever-tacgen-byt5-small` |

The diagnostic ablation requires comparing models 1 and 3 on the same proof states.

## 6. Next Steps

1. Download state-only model checkpoint (`kaiyuy/leandojo-lean4-tacgen-byt5-small`)
2. Run smoke test: verify model generates reasonable tactics from val-split proof states
3. Download retrieval-augmented model + set up retriever for diagnostic ablation
4. Full experiment: compute distribution divergences for state-only vs retrieval-augmented
