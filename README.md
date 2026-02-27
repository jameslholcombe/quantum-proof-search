# Quantum Amplification of Learned Heuristics: Optimal Speedups for Verifier-Guided Proof Search

**Author:** James Holcombe (Georgia Institute of Technology)
**Paper:** [`holcombe2026_quantum_proof_search.pdf`](holcombe2026_quantum_proof_search.pdf)
**License:** MIT

---

## Paper Overview

Neural theorem provers work by sampling candidate proofs from a learned policy and checking them against a deterministic verifier (e.g., the Lean 4 type checker). Classically, finding a valid proof requires &Theta;(1/p\_success) verifier calls, where p\_success is the total probability mass the policy places on valid proofs.

This paper shows that **quantum amplitude amplification gives an optimal quadratic speedup** for this search problem: O(1/&radic;p\_success) verifier queries instead of O(1/p\_success), and proves this is tight.

### Core Idea

The classical policy provides a probability distribution over candidate proofs. Quantum mechanics takes the square root. By encoding the LLM policy's probability distribution into the amplitudes of a quantum state, amplitude amplification against a verifier oracle finds valid proofs quadratically faster.

**Division of labor:**
- **Classically:** Learn the distribution (train the policy)
- **Quantumly:** Search the distribution (amplify the probability of finding a valid solution)

### Main Results

| Result | Statement |
|---|---|
| **Theorem 1** (HBQPS) | A quantum algorithm finds a valid proof in O(1/&radic;p\_success) verifier queries with gate complexity O((2C\_prep + C\_V)/&radic;p\_success) |
| **Theorem 2** (Lower bound) | &Omega;(1/&radic;p\_success) is a matching lower bound via BBBV, so HBQPS is worst-case optimal |
| **Theorem 3** (Noisy oracles) | Quantum backtracking with a noisy PRM preserves quadratic scaling under a path-safe constant-gap condition, with O(1/&epsilon;^2 &middot; log d) overhead per oracle call |
| **Theorem 4** (Certification) | Paired bootstrap truncation certification rule for finite-sample truncation decisions |
| **Observation 1** (Scaling) | End-to-end quantum advantage requires &radic;p\_success < C\_class / (2C\_prep + C\_V); advantage is structural when C\_prep is controlled |

### Key Empirical Findings

The paper measures effective Markov order and branching concentration for two neural theorem provers on 995 LeanDojo theorems:

| Quantity | ReProver | DeepSeek-Prover-V1.5-RL |
|---|---|---|
| Architecture | ByT5 encoder-decoder | 7B decoder-only |
| Effective branching factor (b\_eff) | 13.7 | 2.1 |
| Effective Markov order (k\*) | 0 (by construction) | 3 (short), ~5 (medium), >5 (long) |
| State prep cost C\_prep per layer | 13.7 | 19.4 (short) / 85.8 (medium) |

**Closed-loop validation** on a 41-theorem prescreened provable cohort shows:
- k=5 truncation: no detectable decrease in proof success rate vs. full context
- k=2-3: retains most success (~4-6 pp drop)
- k=0: catastrophic (48% &rarr; 5%)
- At b\_eff = 2.1, C\_prep is negligible relative to C\_V &asymp; 10^6 at every tested k

**Bottom line:** For concentrated policies (b\_eff &asymp; 2), state preparation cost is a non-issue. The actual bottleneck is verifier gate cost C\_V and the quantum-to-classical hardware clock ratio &kappa;.

---

## Repository Structure

```
quantum-proof-search/
├── holcombe2026_quantum_proof_search.tex   # Paper source (LaTeX)
├── holcombe2026_quantum_proof_search.pdf   # Compiled paper
├── LICENSE                                 # MIT
├── README.md                               # This file
├── figures/
│   ├── plot_hbqps_circuit.py               # Figure 1 generation script
│   ├── hbqps_circuit.png                   # Circuit diagram (300 DPI)
│   └── hbqps_circuit.pdf                   # Circuit diagram (publication)
└── experiments/
    ├── exp2_markov_order_methodology.md     # Pre-registration document (v1.6)
    └── exp2_markov_order/
        ├── reprover/                       # Case A: state-Markov model
        │   ├── smoke_test.py               # Phase 2: 5-problem validation
        │   ├── run_full_experiment.py       # Phase 3: full 995-theorem run
        │   ├── analyze_results.py          # Phase 4: analysis & statistics
        │   ├── phase{0,1,2,4}_findings.md  # Per-phase findings
        │   └── results/                    # Output data (JSON, logs)
        └── deepseek/                       # Case B: history-conditioned model
            ├── experiment.py               # Main Colab experiment script
            ├── extract_theorem_declarations.py  # Data preparation
            ├── analyze_results.py          # KL divergence analysis
            ├── analyze_union_support.py     # Support sensitivity analysis
            ├── analyze_closed_loop.py       # Closed-loop p_success analysis
            ├── plot_closed_loop_break_even_aggregate.py  # Break-even figure
            ├── COLAB_INSTRUCTIONS.md        # Colab setup guide
            ├── COLAB_CLOSED_LOOP_PSUCCESS_INSTRUCTIONS.md  # Closed-loop guide
            ├── data/                       # Input data (val.json, declarations)
            └── results/                    # Output data (JSON, figures)
```

---

## Reproducing the Experiments

All experiments are part of **Experiment 2: Effective Context Order of Tactic Distributions**, which measures whether tactic distributions have low effective Markov order k (validating that state preparation cost scales as O(d &middot; b\_eff^(k+1)) instead of O(b^d)).

**Data source:** LeanDojo Benchmark 4 validation split (995 theorems, 4,260 tactic steps), pinned to mathlib4 commit `29dcec074de168ac2bf835a77ef68bbe069194c5`.

### Prerequisites

- Python 3.10+
- PyTorch
- Hugging Face Transformers
- NumPy
- Matplotlib (for figures only)

Create a virtual environment and install dependencies:

```bash
python -m venv experiments/.venv
source experiments/.venv/bin/activate
pip install torch numpy transformers matplotlib
```

You also need the LeanDojo Benchmark 4 validation split (`val.json`). The ReProver scripts expect it at a path relative to the script directory (see configuration in each script).

---

### Arm 1: ReProver (Case A — State-Markov)

ReProver's ByT5 encoder sees only the current proof state with no tactic history, making it state-Markov by construction (k=0). This arm characterizes distribution properties of a zero-context model.

**Model:** `kaiyuy/leandojo-lean4-tacgen-byt5-small` (~300M parameters, downloaded automatically from Hugging Face)

**Hardware:** Runs locally. The full experiment took ~29 hours on a MacBook with MPS GPU acceleration. A CUDA GPU will be faster.

#### Phase 2: Smoke test

Validates the pipeline on 5 problems with 16 beams:

```bash
cd experiments/exp2_markov_order/reprover
python smoke_test.py
```

**Expected output:** `smoke_test_results.json` — check for ~21% top-1 accuracy, ~1.6 nats mean entropy, no NaN/Inf values.

#### Phase 3: Full experiment

Runs all 995 theorems with 64 beams. Supports checkpointing and resume:

```bash
python run_full_experiment.py                    # Full run
python run_full_experiment.py --max-problems 50  # Quick test (first 50)
python run_full_experiment.py --resume           # Resume from checkpoint
python run_full_experiment.py --num-beams 32     # Fewer beams (faster)
```

**Output:** `results/full_experiment_results.json` (~40 MB) containing per-step distributions for all 995 theorems.

**Note:** The `data_path` in the script defaults to `../ReProver/data/leandojo_benchmark_4/random/val.json`. Update this path to point to your copy of `val.json` if it differs.

#### Phase 4: Analysis

Computes bootstrap confidence intervals, depth-stratified statistics, and paper-ready outputs:

```bash
python analyze_results.py
```

**Output:** `results/analysis.json` with summary statistics including mean entropy, effective branching factor, top-k accuracy, and depth-stratified breakdowns.

**Key results to verify:**

| Metric | Expected Value |
|---|---|
| Mean entropy | 2.615 nats [95% CI: 2.578, 2.650] |
| Effective branching factor | 13.7 |
| Top-1 accuracy | 11.6% |
| In-beam accuracy (64 beams) | 32.1% |
| Residual mass | ~10^-16 (effectively 0) |

---

### Arm 2: DeepSeek-Prover-V1.5-RL (Case B — History-Conditioned)

DeepSeek is a 7B decoder-only model that conditions on the full proof prefix. This arm measures effective Markov order by varying history length k and computing KL divergence.

**Model:** `deepseek-ai/DeepSeek-Prover-V1.5-RL` (7B parameters, ~14 GB VRAM)

**Hardware:** Requires an A100 GPU (40GB+). The experiment was run on Google Colab Pro+ with an A100.

#### Step 1: Prepare data

Extract theorem declarations from mathlib4 source (needed for prompt construction):

```bash
cd experiments/exp2_markov_order/deepseek
python extract_theorem_declarations.py
```

**Output:** `theorem_declarations.json` (919 extracted declarations, 76 fallback). This file is already included in the repo, so you can skip this step if you don't need to regenerate it.

#### Step 2: Run the main experiment on Colab

`experiment.py` is a cell-structured Python file (using `# %%` markers) designed for Google Colab.

1. **Upload data to Google Drive:**
   ```
   My Drive/deepseek_experiment/data/
   ├── val.json                    (LeanDojo val split, ~6.2 MB)
   └── theorem_declarations.json   (from step 1, ~381 KB)
   ```

2. **Create a Colab notebook:**
   - Open `experiment.py` in VS Code, which renders cell markers as notebook cells
   - Export as `.ipynb` (Command Palette > `Jupyter: Export Current Python File as Jupyter Notebook`)
   - Upload to Colab, or copy-paste cells manually

3. **Set runtime to A100 GPU** (Runtime > Change runtime type > A100)

4. **Run cells sequentially.** The experiment has go/no-go gates at every phase — do not bypass them.

**Total runtime:** ~20-24 hours of GPU time. The experiment checkpoints after every theorem, so Colab disconnections don't lose progress.

See [`COLAB_INSTRUCTIONS.md`](experiments/exp2_markov_order/deepseek/COLAB_INSTRUCTIONS.md) for detailed step-by-step instructions.

#### Step 3: Run analysis scripts locally

After downloading results from Colab, run analysis locally:

```bash
# Main KL divergence analysis
python analyze_results.py

# Union-support sensitivity analysis (on high-divergence long proofs)
python analyze_union_support.py

# Closed-loop p_success analysis
python analyze_closed_loop.py

# Generate break-even figure (Figure 2 in paper)
python plot_closed_loop_break_even_aggregate.py
```

**Key results to verify:**

| Metric | Expected Value |
|---|---|
| Mean entropy | 0.75 nats |
| Effective branching factor | 2.1 |
| KL(full &#124;&#124; k=3), short proofs | 0.00 nats |
| KL(full &#124;&#124; k=5), medium proofs | 0.04 nats |
| KL(full &#124;&#124; k=5), long proofs | 1.05 nats |

#### Step 4: Closed-loop proving validation

This runs DeepSeek in a closed loop with the Lean 4 kernel via LeanDojo to measure p\_success(k) directly.

See [`COLAB_CLOSED_LOOP_PSUCCESS_INSTRUCTIONS.md`](experiments/exp2_markov_order/deepseek/COLAB_CLOSED_LOOP_PSUCCESS_INSTRUCTIONS.md) for setup instructions. This requires both GPU access and a LeanDojo installation with the Lean 4 toolchain.

---

### Generating Figures

#### Figure 1: HBQPS circuit diagram

```bash
cd figures
python plot_hbqps_circuit.py
```

**Output:** `hbqps_circuit.png` (300 DPI) and `hbqps_circuit.pdf`

**Dependencies:** `matplotlib` only.

#### Figure 2: Break-even analysis

```bash
cd experiments/exp2_markov_order/deepseek
python plot_closed_loop_break_even_aggregate.py
```

**Output:** `results/closed_loop_break_even_aggregate.{png,pdf}`

**Requires:** Completed closed-loop results in `results/`.

---

### Compiling the Paper

```bash
pdflatex holcombe2026_quantum_proof_search.tex
```

The paper references figures from `figures/` and `experiments/exp2_markov_order/deepseek/results/`, so ensure those are generated before compiling.

---

## Pre-Registration

All analysis choices (depth bins, KL thresholds, bootstrap parameters, decision rules) were locked in [`experiments/exp2_markov_order_methodology.md`](experiments/exp2_markov_order_methodology.md) before data collection. This 45 KB document specifies the full experimental protocol at Stage 1 (design) and Stage 2 (locked decisions) granularity.

---

## Citation

```bibtex
@article{holcombe2026quantum,
  title={Quantum Amplification of Learned Heuristics: Optimal Speedups for Verifier-Guided Proof Search},
  author={Holcombe, James},
  year={2026}
}
```
