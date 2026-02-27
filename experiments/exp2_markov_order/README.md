# Experiment 2: Effective Context Order of Tactic Distributions

Measures the effective Markov order of neural theorem prover tactic distributions,
testing whether the paper's claim (Section 4.1) that state preparation cost drops
from O(b^d) to O(d * b^{k+1}) for small k is empirically supported.

## Directory Structure

```
exp2_markov_order/
├── reprover/                        # Case A: State-Markov (k=0 by construction)
│   ├── smoke_test.py                #   Phase 2: 5-problem validation
│   ├── run_full_experiment.py       #   Phase 3: full 995-theorem run
│   ├── analyze_results.py           #   Phase 4: analysis + paper outputs
│   ├── phase0_findings.md           #   Architecture analysis
│   ├── phase1_findings.md           #   Environment setup notes
│   ├── phase2_findings.md           #   Smoke test results
│   ├── smoke_test_results.json      #   Smoke test output
│   └── results/                     #   Full experiment output (COMPLETE)
│       ├── full_experiment_results.json
│       ├── experiment.log
│       └── nohup_output.log
│
├── deepseek/                        # Case B: History-Conditioned
│   ├── experiment.py                #   Main Colab script (A100 GPU)
│   ├── extract_theorem_declarations.py  # Data prep: theorem headers from mathlib4
│   ├── theorem_declarations.json    #   Extracted declarations (919/995)
│   ├── experiment_log.md            #   Tracking: decisions, gates, issues
│   ├── phase0_findings.md           #   Architecture analysis
│   ├── README.md                    #   Colab setup and execution guide
│   └── results/                     #   Results from Drive (NOT YET RUN)
│
└── README.md                        # This file
```

## Two Arms

### ReProver (Case A) — `reprover/`

**Status: ALL PHASES COMPLETE** (995 theorems, 4,260 steps, 64 beams, MacBook MPS)

ReProver's T5 encoder sees only the current proof state — no tactic history.
This arm characterizes distribution properties for a model that is state-Markov
by construction. Key results: mean entropy 2.615 nats [95% CI: 2.578, 2.650],
effective branching factor exp(H) = 13.7, top-1 accuracy 11.6%.

### DeepSeek-Prover-V1.5 (Case B) — `deepseek/`

**Status: DATA PREP COMPLETE, AWAITING COLAB RUN**

DeepSeek's decoder sees the full proof prefix. The experiment varies tactic
history length (k=0,1,2,3,5,full) and measures KL divergence to determine
the effective context order. If KL drops below 0.01 nats at k <= 3, the
paper's truncation claim is empirically supported for both model families.

## Methodology

Pre-registered: `../exp2_markov_order_methodology.md` (v1.6, Stages 1+2 locked)

## Data Source

LeanDojo Benchmark 4 (mathlib4): `../ReProver/data/leandojo_benchmark_4/random/val.json`
- 2000 theorems total, 995 with traced tactics, 4260 proof steps
- Pinned to mathlib4 commit `29dcec074de168ac2bf835a77ef68bbe069194c5`

## Next Steps

1. ~~Run `reprover/analyze_results.py` on the completed ReProver results~~ DONE
2. Upload data to Google Drive and run `deepseek/experiment.py` on Colab
3. Download DeepSeek results to `deepseek/results/`
4. Comparative analysis: ReProver (Case A) vs DeepSeek (Case B) KL curves
5. Write paper Section 9.2 with both arms' results
