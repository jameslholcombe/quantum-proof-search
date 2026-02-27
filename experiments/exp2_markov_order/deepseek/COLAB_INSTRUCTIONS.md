# Running the DeepSeek Experiment on Google Colab

Step-by-step instructions. Read the whole thing before starting.

---

## Before You Start

You need:
- Google Colab Pro+ ($49.99/mo) — only the Pro+ tier reliably provides A100 GPUs
- Two files from this repo ready to upload

The experiment has hard go/no-go gates at every phase. If a gate fails the
notebook will halt with a RuntimeError. Do not bypass these — they exist to
prevent collecting bad data.

Total estimated runtime: ~20-24 hours of GPU time (pilot + full experiment).
Colab Pro+ sessions can disconnect, but the experiment checkpoints to Drive
after every theorem, so you can resume without losing work.

---

## Step 1: Prepare the Data Files

You need two files from this repository:

```
# File 1: LeanDojo val split (~6.2 MB)
paper_idea/experiments/ReProver/data/leandojo_benchmark_4/random/val.json

# File 2: Theorem declarations (~381 KB)
paper_idea/experiments/exp2_markov_order/deepseek/theorem_declarations.json
```

## Step 2: Upload to Google Drive

1. Open Google Drive in your browser
2. Create the folder structure: `My Drive/deepseek_experiment/data/`
3. Upload both files into the `data/` folder:

```
My Drive/
└── deepseek_experiment/
    └── data/
        ├── val.json                    (6.2 MB)
        └── theorem_declarations.json   (381 KB)
```

Verify both files appear in Drive before continuing.

## Step 3: Create the Colab Notebook

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. **File > Upload notebook** — but `experiment.py` is a Python file, not a
   notebook, so instead:
   - **File > New notebook**
   - Then **File > Upload** the `experiment.py` file to the Colab file browser
     (left sidebar, folder icon)
   - Alternatively, copy-paste the contents. The file uses `# %%` cell markers:
     each `# %%` starts a new code cell, each `# %% [markdown]` starts a
     markdown cell. Colab and VS Code both understand this format.

   **Easiest method:** Open `experiment.py` in VS Code, which will render it as
   a notebook with cell markers. Then export as `.ipynb` via the command palette
   (`Jupyter: Export Current Python File as Jupyter Notebook`) and upload that
   `.ipynb` to Colab directly.

3. **Runtime > Change runtime type > A100 GPU**
   - If A100 is not available, wait and try again. Do NOT use T4 or V100 —
     the model needs ~14 GB VRAM and beam search needs another ~4 GB.
   - L4 (24 GB) may work but has not been tested. A100-40GB is the target.

## Step 4: Run the Cells in Order

Run each cell sequentially. **Do not skip cells.** Each cell depends on the
previous ones.

### Cell 1: Setup & Dependencies (~1 min)

What happens:
- Imports packages (numpy, torch, transformers)
- Sets reproducibility seeds (42)
- Mounts Google Drive
- Sets CONFIG (num_beams=32, max_new_tokens=128)

What to check:
- "Google Drive mounted" message appears
- No import errors

### Cell 2: Load Data (~10 sec)

What happens:
- Loads val.json (995 theorems with tactics)
- Loads theorem_declarations.json (919 extracted, 76 fallback)
- Runs declaration sanity checks (verifies no proof body leakage)

What to check:
- "Loaded 995 theorems with tactics"
- "Declaration sanity check passed"
- If it errors with `FileNotFoundError`: your Drive folder path is wrong.
  Check that files are in `My Drive/deepseek_experiment/data/`.

### Cell 3: Load Model (~2-3 min)

What happens:
- Downloads and loads `deepseek-ai/DeepSeek-Prover-V1.5-RL` (7B, BF16)
- Logs version info (model revision, torch, CUDA, GPU type)
- Saves `versions.json` to Drive

What to check:
- "Model loaded on NVIDIA A100" (or similar A100 variant)
- "Model memory: ~14 GB"
- If OOM here: you don't have an A100. Check runtime type.

### Cell 4: Core Functions (instant)

What happens:
- Defines all experiment functions
- Runs canonicalization unit tests (12 test cases)
- Defines failure policy

What to check:
- "Canonicalization tests: 12/12 passed"
- If any test fails: DO NOT proceed. Something is wrong with the text
  extraction logic.

### Cell 5: Prompt Audit (~30 sec)

What happens:
- Builds sample prompts at k=0, k=1, k=3, k=full for one theorem
- Prints them with visible whitespace (dots for spaces)
- Runs prompt invariance test (declaration and tactic state identical across k)
- Generates a few candidates with beam search as a sanity check
- Runs forced-scoring consistency check (beam ranking vs force-scored ranking)

What to check:
- "PASSED: Declaration and tactic state identical across all k levels."
- The printed prompts should start with
  `Complete the following Lean 4 code:` followed by the Lean4 code fence
- Generated candidates should look like real Lean tactics (not garbage)
- Forced-scoring consistency: top-1 agreement should be True or close.
  Small ranking differences are expected (beam search is approximate).
  Pairwise rank agreement below 50% is a red flag.

**This is your last chance to visually verify before committing GPU hours.**
Scan the prompts. Make sure the format looks right. If anything is off, stop.

### Cell 6: Smoke Test (~10-15 min) -- HARD GATE

What happens:
- Runs 5 problems with depths 3-8
- Generates candidates (32 beams), force-scores under k=0, k=3, k=full
- Checks 5 gates:

| Gate | Criterion | What failure means |
|---|---|---|
| G1 | KL(full\|\|full) < 1e-6 | Scoring pipeline is broken |
| G2 | Mean residual mass < 0.10 | Beam doesn't capture enough distribution |
| G3 | All entropies >= 0, no NaN | Numerical issues |
| G4 | Mean entropy > 0.1 nats | Model outputs are degenerate |
| G5 | Time/step < 120s | Runtime infeasible |

What to check:
- ALL 5 gates must show "PASS"
- **If any gate fails: the notebook halts with RuntimeError.** This is
  intentional. Do not work around it. Debug the failure.

Common gate failures:
- G2 fails: model puts significant mass outside the 32-beam candidates.
  May need to increase beams (but watch VRAM).
- G5 fails: you're not on an A100, or something is wrong with batching.

### Cell 7: 100-Problem Pilot (~4-6 hours) -- CHECKPOINTED

What happens:
- Selects 100 problems via stratified random sampling (short/medium/long
  proportional to the full dataset)
- Runs full scoring pipeline: generate candidates (k=full), force-score
  under each k, compute ΔNLL for gold tactic
- Checkpoints to Drive after every theorem
- Checks failure rate against pre-registered 5% threshold

What to check:
- Progress prints: `[N/100] theorem_name (depth=D)`
- Per-step output: `Step S: C cands, gt=rank/NOT IN BEAM, H=X.XX, KL(0)=X.XXXX`
- ETA updates after the first few theorems

**If Colab disconnects during this cell:**
1. Reconnect to the same runtime (if possible) or start a new one
2. Re-run Cells 1-4 (setup, data, model, functions) — these are fast
3. Re-run Cell 7 — it reads the checkpoint from Drive and resumes where
   it left off. You'll see "Resuming: N theorems already done"

### Cell 8: Pilot Analysis (~10 sec) -- HARD GATE

What happens:
- Checks 5 pilot gates:

| Gate | Criterion | What failure means |
|---|---|---|
| P1 | Residual mass < 0.10 | Beam coverage insufficient |
| P2 | Beam hit rate >= 15% | Gold tactic rarely in candidates |
| P3 | KL(full\|\|k=0) > 0.001 | DeepSeek may not use history at all |
| P4 | Total time < 6 hours | Runtime infeasible for full run |
| P5 | No NaN/Inf in data | Data corruption |

- Reports per-k summary: KL, top-1 agreement, residual mass, ΔNLL
- Makes expansion decision based on KL values

What to check:
- Gate results
- **P3 is special:** if it fails (KL at k=0 is near zero), that's actually
  an interesting finding — DeepSeek doesn't use history. This is Outcome A
  from the pre-registered interpretations. The experiment may stop here.
- If all pass: the notebook decides whether to expand to the full k-grid
  (k=0,1,2,3,5,full)

### Cell 9: Full Experiment (~12-18 hours) -- CHECKPOINTED

What happens:
- Only runs if pilot passed
- Processes all 995 theorems with the full k-grid (k=0,1,2,3,5,full)
- Checkpoints to Drive after every theorem
- Checks failure rate at the end

What to check:
- Progress prints with ETA
- Same resume procedure if Colab disconnects (re-run Cells 1-4, then Cell 9)

**Runtime note:** This is a long run. Colab Pro+ sessions have a 24-hour
maximum and can still disconnect. The checkpointing means you may need 2-3
sessions. Each resume adds ~5 min overhead (re-loading model).

### Cell 10: Final Analysis (~1 min)

What happens:
- Loads whatever results exist (full or pilot)
- Computes bootstrap CIs over problems (10,000 resamples)
- Prints summary table with KL, TV, top-1 agreement, residual mass, ΔNLL
- Runs epsilon-floor sensitivity checks (1e-10, 1e-15, 1e-30)
- Runs residual-mass threshold sensitivity (strict 0.05, default 0.10, lenient 0.15)
- Reports entropy and effective branching factor (for C_prep comparison)
- Saves `analysis.json` to Drive

What to check:
- The KL decay curve across k values — this is the main result
- Whether sensitivity checks change any conclusions
- Residual mass levels per k (if high, KL conclusions are inconclusive)

### Cell 11: Union-Support Sensitivity (~10-16 hours, optional but recommended)

What happens:
- Runs Method 1 on the top 50 long-proof theorems (d >= 9):
  generate candidates under each k in {0,1,2,3,5}, take union support,
  rescore under all k, compare KL(original support) vs KL(union support)
- Saves `union_support_results.json`

What to check:
- Most important output: whether union-support KL is materially different from
  original KL(especially for k=5 in long proofs)
- This is compute-intensive; use checkpoint/resume exactly as with Cell 9

### Cell 12: Gold-Path Replay Proxy (~1-2 min)

What happens:
- Uses existing `full_results.json` (or pilot results) only
- Computes theorem-level replay likelihood under each k:
  `log p_replay_k = Σ_i log p_k(gold_tactic_i | prompt_k_i)`
- Reports truncation impact vs full context as log-prob deltas and
  log10 inflation factors
- Saves `replay_proxy_analysis.json`

What to check:
- Coverage (should be close to all theorems)
- Median log10 inflation by depth bin (especially long proofs)
- Reminder: this is a trajectory-replay proxy, not closed-loop `p_success`

## Step 5: Download Results

After the experiment completes, download from Google Drive:

```
My Drive/deepseek_experiment/
├── data/                           (keep on Drive, don't need to download)
├── versions.json                   # Model/library versions
├── smoke_test_results.json         # Smoke test gate results
├── pilot_100_results.json          # 100-problem pilot raw results
├── pilot_100_analysis.json         # Pilot gate results + decision
├── pilot_checkpoint.json           # (deleted after pilot completes)
├── full_results.json               # Full experiment (if expanded)
├── full_checkpoint.json            # (deleted after full completes)
├── analysis.json                   # Final analysis with bootstrap CIs
├── union_support_results.json      # Cell 11 output
├── union_support_analysis.json     # local post-processing output
└── replay_proxy_analysis.json      # Cell 12 output
```

Place the downloaded files in:
```
paper_idea/experiments/exp2_markov_order/deepseek/results/
```

## Troubleshooting

| Problem | Solution |
|---|---|
| `FileNotFoundError` on val.json | Check Drive path: `My Drive/deepseek_experiment/data/val.json` |
| OOM during model load | You're not on an A100. **Runtime > Change runtime type > A100** |
| OOM during beam search | Reduce `CONFIG['num_beams']` from 32 to 16 in Cell 1. Residual mass will increase — watch G2/P1 gates. |
| Smoke gate G5 (slow) | Check GPU: **Runtime > Manage sessions**. T4/V100 are too slow. |
| Colab disconnect mid-run | Normal. Reconnect, re-run Cells 1-4, then re-run the experiment cell. Checkpoint resumes automatically. |
| `RuntimeError: SMOKE TEST FAILED` | Read the gate outputs above the error. Fix the failing gate. Do not bypass. |
| `RuntimeError: HALT: ... failure rate` | Scoring pipeline has systematic issues. Check error messages in the step outputs. |
| Corrupt checkpoint | Delete `pilot_checkpoint.json` or `full_checkpoint.json` from Drive, re-run the cell from scratch. |
| A100 not available | Wait and retry. Availability varies by time of day. Early morning US Pacific tends to be best. |
| `torch.cuda.OutOfMemoryError` mid-run | Restart runtime, re-run Cells 1-4, resume from checkpoint. Transient OOM can happen on long runs. |

## What Success Looks Like

After a successful run, `analysis.json` will contain a table like:

```
     k    Mean KL              95% CI    Top-1       TV    Resid     ΔNLL
     0     0.XXXX [0.XXXX, 0.XXXX]   XX.X%   0.XXXX   0.XXXX   0.XXXX
     1     0.XXXX [0.XXXX, 0.XXXX]   XX.X%   0.XXXX   0.XXXX   0.XXXX
     2     0.XXXX [0.XXXX, 0.XXXX]   XX.X%   0.XXXX   0.XXXX   0.XXXX
     3     0.XXXX [0.XXXX, 0.XXXX]   XX.X%   0.XXXX   0.XXXX   0.XXXX
     5     0.XXXX [0.XXXX, 0.XXXX]   XX.X%   0.XXXX   0.XXXX   0.XXXX
  full          0            [0, 0]   100%        0        —        0
```

The key question: at what k does KL drop below 0.01 nats? See
`experiment_log.md` "Pre-Registered Result Interpretation" for the three
pre-committed outcome paragraphs.
