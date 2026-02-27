# Closed-Loop `p_success(k)` Pilot — Colab Runbook

Complete step-by-step instructions. Do every step in order. Do not skip steps.

---

## What This Does

Measures actual proof success rate under context truncation. The model
generates tactics step-by-step, each verified by the Lean kernel via
LeanDojo. Success = Lean returns `ProofFinished`.

Config: 30 theorems x 32 attempts x 6 k-levels = 5,760 proof attempts.
Plan for many hours. Checkpointing saves after each theorem.

---

## Fresh Session Setup (Steps 1-10)

### Step 1: Set Runtime

`Runtime -> Change runtime type -> A100 GPU`

---

### Step 2: Install lean-dojo (TRIGGERS RESTART)

**Do this before anything else.** It restarts the runtime.

```python
!pip install lean-dojo==2.2.0 --ignore-requires-python
```

Colab will show "Restart session" — **click it** (or let it auto-restart).

**Do NOT use lean-dojo 4.x.** It has an incompatible REPL protocol and
will cause `DojoInitError: Unexpected EOF` on every theorem.

---

### Step 3: Verify lean-dojo version

Run this in a **new cell after the restart**:

```python
!pip show lean-dojo | grep Version
```

**CHECKPOINT:** Must show `Version: 2.2.0`. If not, re-run Step 2.

---

### Step 4: Install elan + Lean toolchain

```bash
%%bash
sudo apt-get update -y -qq
sudo apt-get install -y -qq zstd

# Install elan (Lean version manager)
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y

# Install + set the exact toolchain this benchmark needs
/root/.elan/bin/elan toolchain install leanprover/lean4:v4.10.0-rc1
/root/.elan/bin/elan default leanprover/lean4:v4.10.0-rc1
```

---

### Step 5: Set PATH + verify Lean version

```python
import os
os.environ["PATH"] = os.path.expanduser("~/.elan/bin:") + os.environ["PATH"]
!lean --version
```

**CHECKPOINT:** Must show `Lean (version 4.10.0-rc1, ...)`.
If it shows 4.28.0 or anything else, re-run:
```python
!~/.elan/bin/elan default leanprover/lean4:v4.10.0-rc1
!lean --version
```

---

### Step 6: Run Cells 1-4

Run these notebook cells in order:

1. **Cell 1** — Setup & Drive mount (~1 min)
2. **Cell 2** — Load data (~10 sec)
3. **Cell 3** — Load model (~2-3 min)
4. **Cell 4** — Core functions (instant)

These load the model, data, and all helper functions Cell 13 depends on.

---

### Step 7: Clear stale LeanDojo cache

Skip this step on resume (you want to keep the cached repo). Only run on
first setup or if switching lean-dojo versions.

```python
!rm -rf ~/.cache/lean_dojo/
print("Cache cleared.")
```

---

### Step 8: Trigger traced repo download

This downloads ~2.5 GB (compressed) of traced mathlib4 repo. Takes ~5 min.
It will **fail with DojoInitError** after downloading — that's expected
(dependencies aren't built yet).

```python
import json
from lean_dojo import LeanGitRepo, Theorem, Dojo

with open('/content/drive/MyDrive/deepseek_experiment/data/val.json') as f:
    data = json.load(f)

p = data[0]
repo = LeanGitRepo(p['url'], p['commit'])
thm = Theorem(repo, p['file_path'], p['full_name'])

print(f"Testing: {p['full_name']}")
print(f"Repo: {p['url']} @ {p['commit'][:12]}")

try:
    with Dojo(thm, 300) as (dojo, init_state):
        print(f"SUCCESS - init state: {init_state}")
        response = dojo.run_tac(init_state, "skip")
        print(f"run_tac response type: {type(response).__name__}")
        print("\nGATE PASSED — skip Step 9, go to Step 10.")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")
    print("\nExpected on first run. Proceed to Step 9.")
```

Wait for it to finish (you'll see download progress). If you see `SUCCESS`,
the dependencies are already built — skip Step 9, go straight to Step 10.

**CHECKPOINT:** Cell finishes (either SUCCESS or DojoInitError). If it hangs
indefinitely or gives a network error, check disk space (`!df -h /root`)
and retry.

---

### Step 9: Build missing dependency oleans

The traced repo has Mathlib oleans but NOT dependency oleans. Without this
step, `lake env lean` fails with `error: unknown module prefix 'Batteries'`,
which causes `DojoInitError: Unexpected EOF`.

**All 6 packages must be built.** Batteries alone is not sufficient.

```bash
%%bash
export PATH="$HOME/.elan/bin:$PATH"

REPO=$(find /root/.cache/lean_dojo -name 'mathlib4' -type d | head -1)
if [ -z "$REPO" ]; then
    echo "ERROR: No traced repo found. Re-run Step 8."
    exit 1
fi

echo "Building in: $REPO"
cd "$REPO"

lake build Batteries Qq Aesop ProofWidgets Cli ImportGraph

echo ""
echo "Done building dependencies."
```

Takes ~5-15 min. Some warnings are OK. Errors are not.

**CHECKPOINT:** Output ends with `Done building dependencies.` and no errors.
If `lake build` fails, verify `lean --version` shows `4.10.0-rc1`.

---

### Step 10: Gate check (MUST PASS)

Re-run the exact same code from Step 8:

```python
import json
from lean_dojo import LeanGitRepo, Theorem, Dojo

with open('/content/drive/MyDrive/deepseek_experiment/data/val.json') as f:
    data = json.load(f)

p = data[0]
repo = LeanGitRepo(p['url'], p['commit'])
thm = Theorem(repo, p['file_path'], p['full_name'])

print(f"Testing: {p['full_name']}")
print(f"Repo: {p['url']} @ {p['commit'][:12]}")

try:
    with Dojo(thm, 300) as (dojo, init_state):
        print(f"SUCCESS - init state: {init_state}")
        response = dojo.run_tac(init_state, "skip")
        print(f"run_tac response type: {type(response).__name__}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")
    print("DO NOT proceed. See Troubleshooting below.")
```

**GATE:** You MUST see:
```
SUCCESS - init state: ...
run_tac response type: TacticState
```

**Do not proceed to Cell 13 until this passes.** If it fails, see
Troubleshooting at the bottom.

---

## Running Cell 13

### Step 11: Delete old checkpoint (if re-running)

Skip if this is your first run.

```python
from pathlib import Path
ckpt = Path('/content/drive/My Drive/deepseek_experiment/closed_loop_psuccess_checkpoint.json')
if ckpt.exists():
    ckpt.unlink()
    print("Checkpoint deleted.")
else:
    print("No checkpoint found (clean start).")
```

---

### Step 12: Smoke test (recommended)

Before the full run, test with a small budget. In the Cell 13 code,
temporarily change `CLOSED_LOOP_CONFIG`:

```python
'num_theorems': 3,
'attempts_per_theorem': 4,
```

Uncomment and run the Cell 13 call:

```python
closed_loop_raw, closed_loop_analysis = run_closed_loop_psuccess_pilot(
    problems,
    CLOSED_LOOP_CONFIG,
)
```

**What to look for:**
- Theorems should NOT all show `SKIPPED (DojoInitError)` — if they do,
  go back to Step 10.
- With `verbose: True`, you should see generated tactics printed.
- Failure reasons should be `all_rejected(LeanError)` or `max_steps`,
  not `DojoInitError`.
- Some `0/4 (0.0%)` is normal for hard theorems. Any non-zero success
  confirms the pipeline works.

---

### Step 13: Full run

Restore defaults in `CLOSED_LOOP_CONFIG`:

```python
'num_theorems': 30,
'attempts_per_theorem': 32,
```

Delete the smoke test checkpoint (Step 11), then re-run Cell 13.

---

## Resume After Disconnect

If Colab disconnects mid-run:

1. Reconnect runtime
2. **Step 4:** Re-install elan + toolchain (lost on restart)
3. **Step 5:** Set PATH + verify Lean version
4. **Step 6:** Re-run Cells 1-4 (model, data, functions)
5. Set elan default again:
   ```python
   import os
   os.environ["PATH"] = os.path.expanduser("~/.elan/bin:") + os.environ["PATH"]
   !elan default leanprover/lean4:v4.10.0-rc1
   ```
6. **Do NOT clear cache.** The traced repo is still there.
7. **Do NOT delete checkpoint.** That's your progress.
8. Check if dependency oleans survived:
   - Run Step 10 (gate check).
   - If it passes: re-run Cell 13 (it auto-resumes from checkpoint).
   - If `DojoInitError`: re-run Step 9 (rebuild deps), then Step 10.

**Note:** You do NOT need to re-run `pip install lean-dojo` on resume
unless the runtime was fully reset (lean-dojo persists across reconnects
within the same session).

---

## Expected Console Output

Per theorem (working):
```
[1/30] SomeTheorem (depth=3)
    [verbose k=full] 6 candidates, first='simp [totalDegree]'
  k=full: 3/32 (9.4%) in 45.2s  [mean_steps=2.1, proved:3, all_rejected(LeanError):29]
  k=   0: 1/32 (3.1%) in 43.8s  [mean_steps=1.8, proved:1, all_rejected(LeanError):31]
  ...
```

Per theorem (Dojo init fails):
```
[2/30] SomeOtherTheorem (depth=5)
  SKIP (DojoInitError: ...)
  k=full: SKIPPED
  ...
```

---

## Retrieve Results

Download from Drive:

```
My Drive/deepseek_experiment/
├── closed_loop_psuccess_results.json    # Raw per-theorem attempts
└── closed_loop_psuccess_analysis.json   # Summary + bootstrap CIs
```

Place in:
```
paper_idea/experiments/exp2_markov_order/deepseek/results/
```

---

## Troubleshooting

### `DojoInitError: Unexpected EOF` on gate check or all theorems

Check in this order:

1. **lean-dojo version wrong.** Must be 2.2.0 (NOT 4.x).
   ```python
   !pip show lean-dojo | grep Version
   ```
   If 4.x: `!pip install lean-dojo==2.2.0 --ignore-requires-python`
   (triggers restart — redo from Step 3).

2. **Dependency oleans not built.** The traced repo has Mathlib oleans
   but NOT Batteries/Qq/Aesop/ProofWidgets/Cli/ImportGraph. Re-run Step 9.
   Building Batteries alone is NOT sufficient — all 6 are needed.

3. **Wrong Lean toolchain.** `!lean --version` must show `4.10.0-rc1`.
   Fix: `!elan default leanprover/lean4:v4.10.0-rc1`

4. **Stale cache.** `!rm -rf ~/.cache/lean_dojo/` then redo Steps 8-10.

5. **Disk full.** `!df -h /root` — traced repo is ~18GB.

6. **Debug logging:**
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```
   Then re-run Step 10. Look for `lake env lean` in output — if it exits
   with status 1, the issue is missing dependencies (cause 2).

### `DojoInitError` on some theorems (not all)

Normal. A few theorems may fail (complex dependencies, timeouts). Cell 13
skips them. If >50% skip, there's a systemic issue — re-check setup.

### 0% success across all k-levels (no DojoInitError)

Model runs but doesn't find proofs. Check failure reasons:
- `all_rejected(LeanError)` — Lean rejects all candidates. Normal for hard theorems.
- `empty_tactic` — no usable tactic generated. Check prompt format.
- `max_steps` — 48 steps without closing proof.

### GPU utilization low

Expected. CPU/process-bound (Lean interaction), not GPU-bound.

### Very slow per-theorem time

First theorem is slowest (cache warmup). After: ~1-3 min per theorem per
k-level with step_beam=8.
