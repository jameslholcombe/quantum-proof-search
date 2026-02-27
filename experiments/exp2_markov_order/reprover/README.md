# ReProver Experiment (Case A: State-Markov)

ReProver is state-Markov by construction: its T5 encoder sees only the current
proof state (goal + local context), with no access to tactic history. This arm
characterizes the tactic distribution properties of a k=0 model.

## Status: COMPLETE (all phases)

Full val-split run finished (995 theorems, 4,260 steps, 64 beams, MPS on MacBook).
Analysis complete: mean entropy 2.615 nats, effective branching factor 13.7.

## Scripts

| File | Purpose | Run from |
|---|---|---|
| `smoke_test.py` | Phase 2: 5-problem pipeline validation (16 beams) | This directory |
| `run_full_experiment.py` | Phase 3: full val-split (995 theorems, 64 beams) | This directory |
| `analyze_results.py` | Phase 4: bootstrap CIs, depth stratification, paper outputs | This directory |

All scripts expect to be run from this directory (`reprover/`).
Data path: `../../ReProver/data/leandojo_benchmark_4/random/val.json` (one level deeper
than original — scripts have hardcoded `../ReProver/...` which was correct before the
reorganization; update the path if re-running).

## Results

| File | Contents |
|---|---|
| `results/full_experiment_results.json` | Raw results: 995 theorems, per-step distributions |
| `results/analysis.json` | Phase 4 analysis: overall stats, depth-stratified, bootstrap CIs |
| `results/experiment.log` | Runtime log |
| `results/nohup_output.log` | Console output from nohup run |
| `smoke_test_results.json` | Phase 2 smoke test output (5 problems, 16 beams) |

## Findings (chronological)

| File | Phase | Summary |
|---|---|---|
| `phase0_findings.md` | Architecture analysis | ReProver is state-Markov by construction (ByT5 encoder, no history) |
| `phase1_findings.md` | Environment setup | LeanDojo install, goal-state diversity census |
| `phase2_findings.md` | Smoke test | 21.1% top-1 accuracy, 1.6 nats mean entropy |
| `phase4_findings.md` | Full analysis | 2.615 nats entropy, exp(H)=13.7, depth-stratified results |
