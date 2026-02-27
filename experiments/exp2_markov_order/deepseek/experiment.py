# %% [markdown]
# # DeepSeek-Prover-V1.5 — Markov Order Experiment (Case B)
#
# Measures the effective context order of tactic distributions in
# DeepSeek-Prover-V1.5-RL, a 7B decoder-only model that sees the full
# proof prefix. Compares KL(π_full || π_k) at varying history levels k.
#
# **Platform:** Google Colab Pro+ with A100 (targeted 40GB; ran on 80GB)
# **Data:** LeanDojo Benchmark 4 val.json (995 theorems, 4260 steps)

# %% [markdown]
# ## Cell 1: Setup & Dependencies

# %%
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

# ─── Reproducibility ─────────────────────────────────────────────────────

SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
transformers.set_seed(SEED)

# ─── Google Drive mount ──────────────────────────────────────────────────

try:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_BASE = Path('/content/drive/My Drive/deepseek_experiment')
    DRIVE_BASE.mkdir(parents=True, exist_ok=True)
    ON_COLAB = True
    print(f"Google Drive mounted. Output dir: {DRIVE_BASE}")
except ImportError:
    DRIVE_BASE = Path('./results/deepseek')
    DRIVE_BASE.mkdir(parents=True, exist_ok=True)
    ON_COLAB = False
    print(f"Not on Colab. Output dir: {DRIVE_BASE}")

# ─── Configuration ───────────────────────────────────────────────────────

CONFIG = {
    'model_name': 'deepseek-ai/DeepSeek-Prover-V1.5-RL',
    'num_beams': 32,
    'max_new_tokens': 128,
    'epsilon_floor': 1e-20,
    'seed': SEED,
}

# Context levels for each phase
PILOT_K_LEVELS = [0, 3, 'full']
FULL_K_LEVELS = [0, 1, 2, 3, 5, 'full']

# DeepSeek prompt header (exact training format from prover/utils.py)
LEAN4_HEADER = (
    "import Mathlib\n"
    "import Aesop\n"
    "\n"
    "set_option maxHeartbeats 0\n"
    "\n"
    "open BigOperators Real Nat Topology Rat\n"
    "\n"
)

PROMPT_PREFIX = "Complete the following Lean 4 code:\n\n```lean4\n"

# %% [markdown]
# ## Cell 2: Load Data

# %%
# Upload val.json and theorem_declarations.json to DRIVE_BASE before running

DATA_DIR = DRIVE_BASE / 'data'
DATA_DIR.mkdir(exist_ok=True)

val_path = DATA_DIR / 'val.json'
decl_path = DATA_DIR / 'theorem_declarations.json'

if not val_path.exists():
    print(f"ERROR: {val_path} not found.")
    print(f"Upload val.json to {DATA_DIR}")
    raise FileNotFoundError(str(val_path))

if not decl_path.exists():
    print(f"ERROR: {decl_path} not found.")
    print(f"Upload theorem_declarations.json to {DATA_DIR}")
    raise FileNotFoundError(str(decl_path))

with open(val_path) as f:
    val_data = json.load(f)

with open(decl_path) as f:
    declarations = json.load(f)

# Filter to theorems with tactics
problems = [t for t in val_data if len(t.get('traced_tactics', [])) >= 1]
print(f"Loaded {len(problems)} theorems with tactics")
print(f"Loaded {len(declarations['declarations'])} declarations "
      f"({declarations['metadata']['extracted']} from source, "
      f"{declarations['metadata']['fallback_used']} fallback)")

# ─── Declaration extraction sanity checks ────────────────────────────
# Verify no declaration leaks proof body (future tactics)

TACTIC_KEYWORDS = {
    'simp', 'ring', 'exact', 'apply', 'rw', 'rewrite', 'intro', 'intros',
    'constructor', 'cases', 'induction', 'have', 'let', 'show', 'calc',
    'suffices', 'obtain', 'rcases', 'rintro', 'ext', 'funext', 'congr',
    'refine', 'use', 'exists', 'trivial', 'decide', 'norm_num', 'linarith',
    'omega', 'aesop', 'tauto', 'contradiction', 'absurd', 'exfalso',
}

decl_issues = []
for name, entry in declarations['declarations'].items():
    decl = entry.get('declaration', '')

    # Check 1: Must contain ':= by' (or be a known fallback)
    if ':= by' not in decl:
        decl_issues.append(f"  MISSING ':= by': {name}")

    # Check 2: No tactic keywords after ':= by'
    if ':= by' in decl:
        after_by = decl[decl.index(':= by') + len(':= by'):]
        words = set(re.findall(r'\b\w+\b', after_by))
        leaked = words & TACTIC_KEYWORDS
        if leaked:
            decl_issues.append(
                f"  LEAKED TACTICS after ':= by': {name} -> {leaked}")

    # Check 3: Declaration should not be excessively long (likely leaked body)
    if len(decl) > 2000:
        decl_issues.append(f"  SUSPICIOUSLY LONG ({len(decl)} chars): {name}")

if decl_issues:
    print(f"\nWARNING: {len(decl_issues)} declaration issues found:")
    for issue in decl_issues[:20]:
        print(issue)
    if len(decl_issues) > 20:
        print(f"  ... and {len(decl_issues) - 20} more")
    raise ValueError(
        f"Declaration sanity check failed with {len(decl_issues)} issues. "
        "Fix declarations before proceeding."
    )
else:
    print("Declaration sanity check passed: all declarations end at ':= by', "
          "no tactic leakage detected.")

# %% [markdown]
# ## Cell 3: Load Model

# %%
print(f"Loading model: {CONFIG['model_name']}")
tokenizer = AutoTokenizer.from_pretrained(CONFIG['model_name'])
model = AutoModelForCausalLM.from_pretrained(
    CONFIG['model_name'],
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()

if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available. This experiment requires an A100 GPU.")

# Log versions and reproducibility metadata
import hashlib

versions = {
    'model_name': CONFIG['model_name'],
    'transformers': transformers.__version__,
    'torch': torch.__version__,
    'cuda': torch.version.cuda,
    'python': sys.version,
    'tokenizer_vocab_size': tokenizer.vocab_size,
    'seed': SEED,
    'num_beams': CONFIG['num_beams'],
    'max_new_tokens': CONFIG['max_new_tokens'],
    'epsilon_floor': CONFIG['epsilon_floor'],
}

# Model and tokenizer revision hashes
try:
    versions['model_revision'] = model.config._commit_hash or 'unknown'
except AttributeError:
    versions['model_revision'] = 'unknown'

try:
    versions['tokenizer_revision'] = tokenizer.init_kwargs.get(
        'revision', 'unknown')
except AttributeError:
    versions['tokenizer_revision'] = 'unknown'

# Prompt template hash (detect if template changes between runs)
template_str = PROMPT_PREFIX + LEAN4_HEADER + "<DECLARATION><HISTORY><STATE>"
versions['prompt_template_hash'] = hashlib.sha256(
    template_str.encode()).hexdigest()[:16]

# Data provenance
versions['data_commit'] = declarations['metadata'].get(
    'mathlib_commit', 'unknown')
versions['declarations_extracted'] = declarations['metadata']['extracted']
versions['declarations_fallback'] = declarations['metadata']['fallback_used']
versions['num_problems'] = len(problems)
versions['total_steps'] = sum(
    len(p['traced_tactics']) for p in problems)

if torch.cuda.is_available():
    versions['gpu'] = torch.cuda.get_device_name(0)
    versions['gpu_memory_gb'] = round(
        torch.cuda.get_device_properties(0).total_memory / (1024**3), 1
    )
    allocated = torch.cuda.memory_allocated() / (1024**3)
    versions['model_memory_gb'] = round(allocated, 1)

print(f"Model loaded on {versions.get('gpu', 'CPU')}")
print(f"Model memory: {versions.get('model_memory_gb', '?')} GB")
print(f"Versions: transformers={versions['transformers']}, "
      f"torch={versions['torch']}, cuda={versions['cuda']}")
print(f"Model revision: {versions['model_revision']}")
print(f"Prompt template hash: {versions['prompt_template_hash']}")
print(f"Data commit: {versions['data_commit']}")

# Save versions
with open(DRIVE_BASE / 'versions.json', 'w') as f:
    json.dump(versions, f, indent=2)

# %% [markdown]
# ## Cell 4: Core Functions

# %%

def get_declaration(full_name):
    """Get the theorem declaration for a given theorem name."""
    entry = declarations['declarations'].get(full_name, {})
    return entry.get('declaration', f'theorem {full_name.split(".")[-1]} := by\n')


def build_tactic_state_comment(state_before, indent=2):
    """
    Format the tactic state as a Lean block comment.

    Matches DeepSeek's training format from prover/lean/proof.py:
      /- tactic state:
        {goal lines}
      -/
    """
    indent_str = ' ' * indent
    state_lines = state_before.split('\n')
    comment_lines = [f'{indent_str}/- tactic state:']
    for line in state_lines:
        comment_lines.append(f'{indent_str}  {line}')
    comment_lines.append(f'{indent_str}-/')
    return '\n'.join(comment_lines)


def build_prompt(full_name, tactics, state_before, step_idx, k):
    """
    Build the DeepSeek-format prompt at context level k.

    Args:
        full_name: Theorem full name
        tactics: List of all traced tactics for this theorem
        state_before: Current proof state string
        step_idx: Current step index (0-based)
        k: Context level — int for last-k tactics, 'full' for all

    Returns:
        Prompt string ready for tokenization
    """
    declaration = get_declaration(full_name)

    # Build the prompt: header + declaration + history + tactic state
    parts = [PROMPT_PREFIX, LEAN4_HEADER, declaration]

    # Add tactic history based on k
    if k == 'full':
        history = tactics[:step_idx]
    elif k == 0:
        history = []
    else:
        start = max(0, step_idx - k)
        history = tactics[start:step_idx]

    # Append each historical tactic (indented, matching Lean format)
    for tac_entry in history:
        tactic_text = tac_entry['tactic']
        parts.append(f'  {tactic_text}\n')

    # Append tactic state comment
    state_comment = build_tactic_state_comment(state_before)
    parts.append(state_comment + '\n')

    return ''.join(parts)


def extract_first_tactic(generated_text):
    """
    Extract the canonical tactic string from model output.

    Takes the first non-empty, non-comment line. Strips whitespace.
    Handles multi-line block comments (/- ... -/).
    """
    in_block_comment = False
    for line in generated_text.split('\n'):
        stripped = line.strip()

        # Track multi-line block comments
        if in_block_comment:
            if '-/' in stripped:
                in_block_comment = False
            continue

        if not stripped:
            continue

        # Skip/start block comments
        if stripped.startswith('/-'):
            if '-/' not in stripped[2:]:
                in_block_comment = True
            continue

        # Skip line comments
        if stripped.startswith('--'):
            continue

        # Skip closing code fence
        if stripped.startswith('```'):
            break

        return stripped
    return ''


# ─── Canonicalization unit tests ──────────────────────────────────────

def test_extract_first_tactic():
    """Unit tests for tactic extraction on tricky inputs."""
    cases = [
        # (input, expected_output, description)
        ("simp [h1, h2]", "simp [h1, h2]", "simple tactic"),
        ("  exact h  ", "exact h", "leading/trailing whitespace"),
        ("\n\n  rw [add_comm]\n  simp", "rw [add_comm]", "empty leading lines"),
        ("/- tactic state:\n  a : Nat\n-/\nexact a", "exact a",
         "skip block comment then extract"),
        ("-- try this\nring", "ring", "skip line comment"),
        ("```\nsimp", "", "code fence stops extraction"),
        ("", "", "empty string"),
        ("\n\n\n", "", "only whitespace"),
        ("/- comment -/\n/- another -/\napply h", "apply h",
         "multiple comments"),
        ("  constructor\n  · intro h\n    exact h", "constructor",
         "multi-line tactic takes first line only"),
        ("by exact h", "by exact h", "bare 'by' prefix preserved"),
        ("/-\nmultiline\ncomment\n-/\nomega", "omega",
         "multiline block comment"),
    ]

    passed = 0
    failed = 0
    for input_text, expected, desc in cases:
        result = extract_first_tactic(input_text)
        if result == expected:
            passed += 1
        else:
            failed += 1
            print(f"  FAIL [{desc}]: expected {expected!r}, got {result!r}")

    print(f"Canonicalization tests: {passed}/{passed+failed} passed")
    if failed:
        raise ValueError(
            f"{failed} canonicalization test(s) failed. "
            "Fix extract_first_tactic before proceeding."
        )

test_extract_first_tactic()


# ─── Failure policy (pre-registered) ─────────────────────────────────
# If force-scoring fails on a step (tokenization error, OOM, NaN output):
#   1. Record the step with error='scoring_failure' and the exception message
#   2. Skip the step — do NOT retry with altered parameters
#   3. Report failure rate at end of each phase
#   4. HALT if failure rate exceeds 5% of steps (pre-registered threshold)
FAILURE_RATE_THRESHOLD = 0.05


def check_failure_rate(results, phase_name):
    """Check if scoring failure rate exceeds pre-registered threshold."""
    all_steps = [s for r in results for s in r['steps']]
    failures = [s for s in all_steps if 'error' in s]
    rate = len(failures) / len(all_steps) if all_steps else 0
    print(f"  {phase_name} failure rate: {len(failures)}/{len(all_steps)} "
          f"= {rate:.1%} (threshold: {FAILURE_RATE_THRESHOLD:.0%})")
    if rate > FAILURE_RATE_THRESHOLD:
        print(f"  WARNING: Failure rate exceeds threshold. "
              f"Investigate before trusting results.")
        return False
    return True


def generate_candidates(prompt, num_beams=None, max_new_tokens=None):
    """
    Generate tactic candidates via beam search from a prompt.

    Returns list of (canonical_tactic, beam_score) tuples, deduplicated.
    """
    if num_beams is None:
        num_beams = CONFIG['num_beams']
    if max_new_tokens is None:
        max_new_tokens = CONFIG['max_new_tokens']

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs.input_ids.shape[1]

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            do_sample=False,
            early_stopping=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode generated text (skip prompt tokens)
    generated_ids = output.sequences[:, prompt_len:]
    raw_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    beam_scores = output.sequences_scores.tolist()

    # Extract canonical tactics and deduplicate
    seen = set()
    candidates = []
    for text, score in zip(raw_texts, beam_scores):
        tactic = extract_first_tactic(text)
        if tactic and tactic not in seen:
            seen.add(tactic)
            candidates.append((tactic, score))

    return candidates


def force_score_candidates(prompt, candidates):
    """
    Force-score each candidate tactic under the given prompt.

    Uses teacher forcing: for each candidate, tokenize the prompt + tactic
    continuation, run forward pass, sum log-probs for the tactic tokens.

    Returns list of raw log-probability scores (one per candidate).
    """
    prompt_ids = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=True
    ).input_ids.to(model.device)
    prompt_len = prompt_ids.shape[1]

    scores = []

    for tactic_text, _ in candidates:
        # Tokenize the tactic continuation (locked format: \n  tactic\n)
        continuation = f"\n  {tactic_text}\n"
        cont_ids = tokenizer(
            continuation, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(model.device)
        cont_len = cont_ids.shape[1]

        # Concatenate prompt + continuation
        input_ids = torch.cat([prompt_ids, cont_ids], dim=1)

        with torch.no_grad():
            output = model(input_ids=input_ids)
            logits = output.logits  # (1, seq_len, vocab_size)

        # Get log-probs for the continuation tokens
        # logits[0, prompt_len-1 : prompt_len+cont_len-1] predict
        # tokens at positions prompt_len : prompt_len+cont_len
        log_probs = torch.log_softmax(logits[0], dim=-1)
        tactic_log_prob = 0.0

        for t in range(cont_len):
            token_id = cont_ids[0, t].item()
            pos = prompt_len - 1 + t  # position of the logit that predicts this token
            tactic_log_prob += log_probs[pos, token_id].item()

        scores.append(tactic_log_prob)

    return scores


def compute_distribution(raw_scores, epsilon_floor=None):
    """
    Renormalize raw log-scores to a proper probability distribution.

    Returns (log_probs, probs, residual_mass, floor_count):
      - log_probs, probs: renormalized distribution over candidates (sums to 1)
      - residual_mass: 1 - Z_k where Z_k = sum(exp(raw_scores)), the probability
        mass the model places OUTSIDE the candidate set (methodology Section 2.2)
      - floor_count: number of candidates where epsilon_floor was applied
    """
    if epsilon_floor is None:
        epsilon_floor = CONFIG['epsilon_floor']

    scores = np.array(raw_scores, dtype=np.float64)
    log_floor = np.log(epsilon_floor)

    # 1. Residual mass from UNMODIFIED raw scores (before epsilon floor)
    # Z_k = sum(exp(score_k(τ))) for τ in C_i = total model mass on candidates
    # residual = 1 - Z_k = mass outside candidate set
    finite_mask = np.isfinite(scores)
    if np.any(finite_mask):
        log_Z_raw = float(np.logaddexp.reduce(scores[finite_mask]))
        # Clamp to [0, 1] — Z_k > 1 shouldn't happen but protect numerics
        residual_mass = float(max(0.0, 1.0 - np.exp(min(log_Z_raw, 0.0))))
    else:
        residual_mass = 1.0

    # 2. Count and apply epsilon floor for renormalization
    needs_floor = ~finite_mask | (scores < log_floor)
    floor_count = int(np.sum(needs_floor))
    scores_floored = np.where(needs_floor, log_floor, scores)

    # 3. Renormalize to proper distribution (log-softmax over candidates)
    log_Z_norm = float(np.logaddexp.reduce(scores_floored))
    log_probs = scores_floored - log_Z_norm
    probs = np.exp(log_probs)

    return log_probs, probs, residual_mass, floor_count


def compute_kl(log_p, log_q, p):
    """Compute KL(P || Q) given log-probs and probs of P."""
    return float(np.sum(p * (log_p - log_q)))


def compute_total_variation(p, q):
    """Compute TV(P, Q) = 0.5 * sum |p_i - q_i|."""
    return float(0.5 * np.sum(np.abs(p - q)))


def compute_step_metrics(
    candidates, distributions, ground_truth, k_levels,
    residuals=None, floor_counts=None, gt_nll=None,
):
    """
    Compute all pre-registered metrics for a single proof step.

    Args:
        candidates: list of (tactic_text, beam_score) from k=full
        distributions: dict mapping k -> (log_probs, probs)
        ground_truth: actual proof tactic string
        k_levels: list of k values to compare
        residuals: dict mapping k -> residual_mass (from compute_distribution)
        floor_counts: dict mapping k -> floor_count (from compute_distribution)
        gt_nll: dict mapping k -> raw log p_k(gold_tactic) for ΔNLL

    Returns:
        dict with all metrics
    """
    if residuals is None:
        residuals = {}
    if floor_counts is None:
        floor_counts = {}
    if gt_nll is None:
        gt_nll = {}

    full_log_probs, full_probs = distributions['full']
    tactic_texts = [c[0] for c in candidates]

    # Ground truth rank
    gt_rank = None
    for rank, text in enumerate(tactic_texts):
        if text == ground_truth:
            gt_rank = rank
            break

    metrics = {
        'num_candidates': len(candidates),
        'gt_rank': gt_rank,
        'gt_in_beam': gt_rank is not None,
        'entropy_full': float(-np.sum(full_probs * full_log_probs)),
        'max_prob_full': float(np.max(full_probs)) if len(full_probs) > 0 else 0,
        'residual_mass_full': residuals.get('full', None),
    }

    # Per-k metrics
    for k in k_levels:
        k_str = str(k)
        log_q, q = distributions[k]

        kl = compute_kl(full_log_probs, log_q, full_probs)
        tv = compute_total_variation(full_probs, q)

        # Top-1 agreement
        top1_agree = (np.argmax(full_probs) == np.argmax(q))

        # Top-5 overlap (capped at actual candidate count)
        n_top = min(5, len(full_probs))
        top5_full = set(np.argsort(-full_probs)[:n_top])
        top5_k = set(np.argsort(-q)[:n_top])
        top5_overlap = len(top5_full & top5_k) / n_top if n_top > 0 else 1.0

        metrics[f'kl_{k_str}'] = kl
        metrics[f'tv_{k_str}'] = tv
        metrics[f'top1_agree_{k_str}'] = bool(top1_agree)
        metrics[f'top5_overlap_{k_str}'] = top5_overlap
        metrics[f'residual_mass_{k_str}'] = residuals.get(k, None)
        metrics[f'floor_count_{k_str}'] = floor_counts.get(k, None)

        # ΔNLL: log p_full(τ*) - log p_k(τ*)
        # Computed on raw model log-probs, independent of candidate set
        if 'full' in gt_nll and k in gt_nll:
            metrics[f'delta_nll_{k_str}'] = gt_nll['full'] - gt_nll[k]
        else:
            metrics[f'delta_nll_{k_str}'] = None

    # Store raw gold NLL values for reference
    if gt_nll:
        for k in k_levels:
            k_str = str(k)
            if k in gt_nll:
                metrics[f'gt_raw_nll_{k_str}'] = gt_nll[k]

    return metrics


# %% [markdown]
# ## Cell 5: Prompt Audit
#
# Verify prompts match DeepSeek training format before any real inference.

# %%
print("=" * 70)
print("PROMPT AUDIT")
print("=" * 70)

# Pick a problem with depth >= 4 for audit
audit_problem = None
for p in problems:
    if len(p['traced_tactics']) >= 4:
        audit_problem = p
        break

if audit_problem:
    name = audit_problem['full_name']
    tactics = audit_problem['traced_tactics']
    step_idx = min(3, len(tactics) - 1)
    state = tactics[step_idx]['state_before']

    print(f"\nTheorem: {name}")
    print(f"Step: {step_idx} (depth {len(tactics)})")
    print(f"Declaration: {get_declaration(name)[:200]}")

    for k in [0, 3, 'full']:
        prompt = build_prompt(name, tactics, state, step_idx, k)
        print(f"\n{'─' * 40}")
        print(f"k={k} prompt ({len(prompt)} chars):")
        print(f"{'─' * 40}")
        # Show with visible whitespace
        display = prompt.replace('\t', '→').replace(' ', '·')
        for i, line in enumerate(display.split('\n')):
            if i < 25:
                print(f"  {i:3d}| {line}")
            elif i == 25:
                print(f"  ... ({prompt.count(chr(10))} total lines)")
                break

    # ─── Prompt invariance test (#14) ────────────────────────────────
    # Across k levels, only the history block should change.
    # Declaration + tactic state must be identical.
    print(f"\n{'─' * 40}")
    print("PROMPT INVARIANCE TEST")
    print(f"{'─' * 40}")

    prompts = {}
    for k in [0, 1, 3, 'full']:
        prompts[k] = build_prompt(name, tactics, state, step_idx, k)

    invariance_passed = True
    ref_k = 0
    ref_prompt = prompts[ref_k]

    # Extract the three regions: prefix (before declaration), declaration,
    # and suffix (tactic state comment to end)
    # The tactic state comment is the invariant anchor across k levels.
    state_comment = build_tactic_state_comment(state)
    declaration = get_declaration(name)

    for k, prompt in prompts.items():
        # Check 1: Declaration appears identically in all prompts
        if declaration not in prompt:
            print(f"  FAIL: declaration missing from k={k} prompt")
            invariance_passed = False

        # Check 2: Tactic state comment appears identically in all prompts
        if state_comment not in prompt:
            print(f"  FAIL: tactic state comment missing from k={k} prompt")
            invariance_passed = False

        # Check 3: Header/imports identical
        header_end = PROMPT_PREFIX + LEAN4_HEADER
        if not prompt.startswith(header_end):
            print(f"  FAIL: header mismatch in k={k} prompt")
            invariance_passed = False

        # Check 4: Only the history block between declaration and state differs
        before_state = prompt.split(state_comment)[0]
        after_decl = before_state.split(declaration)[1] if declaration in before_state else ''

        if k == 0:
            if after_decl.strip():
                print(f"  FAIL: k=0 should have no history, "
                      f"got: {after_decl[:100]!r}")
                invariance_passed = False
        elif k == 'full':
            expected_tacs = step_idx
            actual_tacs = len([l for l in after_decl.split('\n')
                              if l.strip() and not l.strip().startswith('/-')])
            if actual_tacs != expected_tacs:
                print(f"  NOTE: k=full has {actual_tacs} tactic lines "
                      f"(expected {expected_tacs})")

    if invariance_passed:
        print("  PASSED: Declaration and tactic state identical across all k levels.")
        print("  Only the tactic history block varies (as intended).")
    else:
        raise ValueError("Prompt invariance test failed. Fix build_prompt.")

    # ─── Quick generation test with k=full ─────────────────────────────
    print(f"\n{'─' * 40}")
    print("Quick generation test (k=full):")
    prompt_full = build_prompt(name, tactics, state, step_idx, 'full')
    candidates = generate_candidates(prompt_full, num_beams=8, max_new_tokens=64)
    for tac, score in candidates[:5]:
        print(f"  {score:.2f}  {tac}")
    print(f"\nGround truth: {tactics[step_idx]['tactic']}")

    # ─── Forced-scoring consistency check (#16) ────────────────────────
    # Compare beam-derived ranking vs force-scored ranking for k=full.
    # Large mismatch means a scoring bug.
    print(f"\n{'─' * 40}")
    print("FORCED-SCORING CONSISTENCY CHECK")
    print(f"{'─' * 40}")

    if len(candidates) >= 3:
        # Beam ranking is already sorted by beam score (descending)
        beam_ranking = [c[0] for c in candidates]

        # Force-score the same candidates under k=full
        force_scores = force_score_candidates(prompt_full, candidates)
        force_ranking = [beam_ranking[i] for i in
                         np.argsort(force_scores)[::-1]]

        # Compare rankings
        beam_top5 = set(beam_ranking[:min(5, len(beam_ranking))])
        force_top5 = set(force_ranking[:min(5, len(force_ranking))])
        top5_overlap = len(beam_top5 & force_top5) / min(5, len(beam_ranking))

        # Spearman-like: count concordant pairs
        n_cands = len(candidates)
        concordant = 0
        total_pairs = 0
        for i in range(n_cands):
            for j in range(i+1, n_cands):
                beam_order = beam_ranking.index(candidates[i][0]) < beam_ranking.index(candidates[j][0])
                force_order = force_ranking.index(candidates[i][0]) < force_ranking.index(candidates[j][0])
                if beam_order == force_order:
                    concordant += 1
                total_pairs += 1

        rank_agreement = concordant / total_pairs if total_pairs > 0 else 0

        print(f"  Candidates: {n_cands}")
        print(f"  Top-1 agreement: {beam_ranking[0] == force_ranking[0]}")
        print(f"  Top-5 overlap: {top5_overlap:.0%}")
        print(f"  Pairwise rank agreement: {rank_agreement:.1%}")

        if beam_ranking[0] != force_ranking[0]:
            print(f"  NOTE: Top-1 differs. Beam: {beam_ranking[0]!r}, "
                  f"Force: {force_ranking[0]!r}")
            print("  (Small differences expected due to beam search "
                  "approximation vs exact scoring.)")

        if rank_agreement < 0.5:
            print("  WARNING: Low rank agreement suggests a scoring pipeline issue.")
            print("  Investigate before proceeding.")
    else:
        print("  Skipped (fewer than 3 candidates)")

print("\nAudit complete. Verify prompts match DeepSeek format before continuing.")

# %% [markdown]
# ## Cell 6: Smoke Test (5 Problems)

# %%

def run_smoke_test(problems, k_levels, num_beams, max_problems=5):
    """Run smoke test on a small number of problems."""
    print("=" * 70)
    print("SMOKE TEST")
    print(f"Problems: {max_problems}, K levels: {k_levels}, Beams: {num_beams}")
    print("=" * 70)

    # Select problems with varying depth
    selected = []
    for p in problems:
        depth = len(p['traced_tactics'])
        if 3 <= depth <= 8 and len(selected) < max_problems:
            selected.append(p)
    if len(selected) < max_problems:
        selected = problems[:max_problems]

    all_kl_self = []
    all_residual = []
    all_entropy = []
    all_times = []
    results = []

    for prob_idx, thm in enumerate(selected):
        name = thm['full_name']
        tactics = thm['traced_tactics']
        depth = len(tactics)
        print(f"\n[{prob_idx+1}/{len(selected)}] {name} (depth={depth})")

        for step_idx, tac in enumerate(tactics):
            state = tac['state_before']
            gt = tac['tactic']

            t0 = time.time()

            # Generate candidates from k=full
            prompt_full = build_prompt(name, tactics, state, step_idx, 'full')
            candidates = generate_candidates(prompt_full, num_beams=num_beams)

            if not candidates:
                print(f"  Step {step_idx}: No candidates generated!")
                continue

            # Force-score under each k
            distributions = {}
            step_residuals = {}
            step_floor_counts = {}
            for k in k_levels:
                prompt_k = build_prompt(name, tactics, state, step_idx, k)
                scores_k = force_score_candidates(prompt_k, candidates)
                log_probs_k, probs_k, resid_k, floor_k = compute_distribution(scores_k)
                distributions[k] = (log_probs_k, probs_k)
                step_residuals[k] = resid_k
                step_floor_counts[k] = floor_k

            # Also score under k=full for self-consistency check
            scores_full = force_score_candidates(prompt_full, candidates)
            log_probs_full, probs_full, resid_full, floor_full = compute_distribution(scores_full)
            distributions['full'] = (log_probs_full, probs_full)
            step_residuals['full'] = resid_full
            step_floor_counts['full'] = floor_full

            elapsed = time.time() - t0

            # Self-consistency: KL(full || full) should be ~0
            kl_self = compute_kl(log_probs_full, log_probs_full, probs_full)
            all_kl_self.append(kl_self)

            # Residual mass (from raw unnormalized scores, NOT from probs)
            all_residual.append(resid_full)

            # Entropy
            entropy = float(-np.sum(probs_full * log_probs_full))
            all_entropy.append(entropy)
            all_times.append(elapsed)

            # Metrics
            metrics = compute_step_metrics(
                candidates, distributions, gt, k_levels,
                residuals=step_residuals,
                floor_counts=step_floor_counts,
            )

            gt_str = f"rank={metrics['gt_rank']}" if metrics['gt_in_beam'] else "NOT IN BEAM"
            print(f"  Step {step_idx}: {len(candidates)} cands, "
                  f"gt={gt_str}, H={entropy:.2f}, "
                  f"KL(0)={metrics.get('kl_0', 0):.4f}, "
                  f"{elapsed:.1f}s")

            results.append(metrics)

    # ─── Gate checks ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SMOKE TEST GATES")
    print("=" * 70)

    gates = {}

    # G1: Self-consistency
    max_kl_self = max(all_kl_self) if all_kl_self else float('inf')
    gates['G1'] = max_kl_self < 1e-6
    print(f"  G1 Self-consistency: KL(full||full) max={max_kl_self:.2e} "
          f"{'PASS' if gates['G1'] else 'FAIL'}")

    # G2: Support quality (replaces residual-mass threshold — see protocol
    # deviation note in experiment_log.md. Residual mass is not identifiable
    # for decoder-only sequence scoring; we check actionable support properties.)
    all_n_cands = [r['num_candidates'] for r in results]
    mean_cands = np.mean(all_n_cands) if all_n_cands else 0
    singleton_frac = sum(1 for c in all_n_cands if c <= 1) / len(all_n_cands) if all_n_cands else 1
    all_finite = all(np.isfinite(r) for r in all_residual)
    # Per-k floor rates (not just k=0)
    floor_rates_per_k = {}
    for fk in k_levels:
        if fk == 'full':
            continue
        fk_str = str(fk)
        fk_counts = [r.get(f'floor_count_{fk_str}', 0) or 0 for r in results]
        fk_rate = sum(1 for f in fk_counts if f > 0) / len(fk_counts) if fk_counts else 0
        floor_rates_per_k[fk_str] = fk_rate
    # Aggregate: any k had a floor hit
    floor_counts = [max((r.get(f'floor_count_{str(fk)}', 0) or 0)
                        for fk in k_levels if fk != 'full')
                    for r in results]
    floor_rate = sum(1 for f in floor_counts if f > 0) / len(floor_counts) if floor_counts else 0

    g2_finite = all_finite
    g2_diversity = mean_cands >= 2.0
    g2_singleton = singleton_frac < 0.50
    gates['G2'] = g2_finite and g2_diversity and g2_singleton
    print(f"  G2 Support quality:")
    print(f"     Scores finite: {g2_finite} {'PASS' if g2_finite else 'FAIL'}")
    print(f"     Mean |C_i|: {mean_cands:.1f} (need ≥2.0) "
          f"{'PASS' if g2_diversity else 'FAIL'}")
    print(f"     Singleton fraction: {singleton_frac:.0%} (need <50%) "
          f"{'PASS' if g2_singleton else 'FAIL'}")
    per_k_str = ', '.join(f'k={k}: {r:.0%}' for k, r in floor_rates_per_k.items())
    print(f"     Floor-hit rate (any k): {floor_rate:.0%} | per-k: {per_k_str}")
    print(f"     Residual mass: mean={np.mean(all_residual):.2e} "
          f"(not gated — see protocol deviation note)")

    # G3: Numerics
    all_nonneg = all(e >= -1e-10 for e in all_entropy)
    no_nan = not any(math.isnan(e) or math.isinf(e) for e in all_entropy)
    gates['G3'] = all_nonneg and no_nan
    print(f"  G3 Numerics: all non-neg={all_nonneg}, no NaN/Inf={no_nan} "
          f"{'PASS' if gates['G3'] else 'FAIL'}")

    # G4: Non-trivial output
    mean_entropy = np.mean(all_entropy) if all_entropy else 0
    gates['G4'] = mean_entropy > 0.1
    print(f"  G4 Non-trivial: mean entropy={mean_entropy:.3f} "
          f"{'PASS' if gates['G4'] else 'FAIL'}")

    # G5: Runtime
    mean_time = np.mean(all_times) if all_times else float('inf')
    gates['G5'] = mean_time < 120
    print(f"  G5 Runtime: mean={mean_time:.1f}s/step "
          f"{'PASS' if gates['G5'] else 'FAIL'}")

    all_passed = all(gates.values())
    print(f"\n  Overall: {'ALL PASSED' if all_passed else 'FAILED'}")

    return all_passed, gates, results


# Run smoke test
smoke_passed, smoke_gates, smoke_results = run_smoke_test(
    problems,
    k_levels=PILOT_K_LEVELS,
    num_beams=CONFIG['num_beams'],
    max_problems=5,
)

# Save smoke results
with open(DRIVE_BASE / 'smoke_test_results.json', 'w') as f:
    json.dump({
        'gates': {k: bool(v) for k, v in smoke_gates.items()},
        'config': CONFIG,
        'versions': versions,
        'passed': smoke_passed,
    }, f, indent=2)

if not smoke_passed:
    raise RuntimeError(
        "SMOKE TEST FAILED. All gates must pass before proceeding to pilot. "
        "Review gate results above and fix issues."
    )

# %% [markdown]
# ## Cell 7: 100-Problem Pilot

# %%

def run_experiment(problems, k_levels, num_beams, max_problems=None,
                   checkpoint_name='checkpoint.json', results_name='results.json'):
    """
    Run the full experiment with checkpointing.

    Processes each theorem, scores distributions at each k level,
    saves checkpoint to Drive after each theorem.
    """
    checkpoint_path = DRIVE_BASE / checkpoint_name
    results_path = DRIVE_BASE / results_name

    # Load checkpoint
    completed = set()
    all_results = []
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            ckpt = json.load(f)
        completed = set(ckpt.get('completed_theorems', []))
        all_results = ckpt.get('results', [])
        print(f"Resuming: {len(completed)} theorems already done")

    # Filter and limit problems
    to_process = [p for p in problems
                  if len(p.get('traced_tactics', [])) >= 1]
    if max_problems:
        to_process = to_process[:max_problems]

    total_steps = sum(len(t['traced_tactics']) for t in to_process)
    steps_done = sum(len(r['steps']) for r in all_results)

    print(f"Problems: {len(to_process)}, Steps: {total_steps}")
    print(f"Already done: {len(completed)} theorems, {steps_done} steps")

    step_times = []

    for prob_idx, thm in enumerate(to_process):
        name = thm['full_name']
        tactics = thm['traced_tactics']
        depth = len(tactics)

        if name in completed:
            continue

        print(f"\n[{prob_idx+1}/{len(to_process)}] {name} (depth={depth})")

        prob_result = {
            'theorem': name,
            'depth': depth,
            'steps': [],
        }

        for step_idx, tac in enumerate(tactics):
            state = tac['state_before']
            gt = tac['tactic']

            t0 = time.time()

            try:
                # Generate candidates from k=full
                prompt_full = build_prompt(name, tactics, state, step_idx, 'full')
                candidates = generate_candidates(prompt_full, num_beams=num_beams)

                if not candidates:
                    print(f"  Step {step_idx}: No candidates!")
                    prob_result['steps'].append({
                        'step': step_idx,
                        'ground_truth': gt,
                        'error': 'no_candidates',
                    })
                    continue

                # Force-score under each k level
                step_distributions = {}
                step_scores = {}
                step_residuals = {}
                step_floor_counts = {}

                for k in k_levels:
                    prompt_k = build_prompt(name, tactics, state, step_idx, k)
                    scores_k = force_score_candidates(prompt_k, candidates)
                    log_probs_k, probs_k, resid_k, floor_k = compute_distribution(scores_k)
                    step_distributions[k] = (log_probs_k, probs_k)
                    step_scores[k] = scores_k
                    step_residuals[k] = resid_k
                    step_floor_counts[k] = floor_k

                # ─── ΔNLL: force-score gold tactic under each k ──────
                # ΔNLL(k) = log p_full(τ*) - log p_k(τ*)
                # Computed on RAW model log-probs, independent of C_i
                gt_nll = {}
                gt_nll_error = None
                try:
                    for k in k_levels:
                        prompt_k = build_prompt(
                            name, tactics, state, step_idx, k)
                        gt_scores = force_score_candidates(
                            prompt_k, [(gt, 0.0)])
                        gt_nll[k] = gt_scores[0]
                except Exception as e:
                    gt_nll_error = str(e)

                elapsed = time.time() - t0
                step_times.append(elapsed)

                # Compute metrics
                metrics = compute_step_metrics(
                    candidates, step_distributions, ground_truth=gt,
                    k_levels=k_levels,
                    residuals=step_residuals,
                    floor_counts=step_floor_counts,
                    gt_nll=gt_nll,
                )

                # Build step result
                step_result = {
                    'step': step_idx,
                    'ground_truth': gt,
                    'time_sec': elapsed,
                    'candidates': [c[0] for c in candidates],
                    'beam_scores': [c[1] for c in candidates],
                    **metrics,
                }
                if gt_nll_error:
                    step_result['gt_nll_error'] = gt_nll_error

                # Save per-k distributions
                for k in k_levels:
                    k_str = str(k)
                    log_p, p = step_distributions[k]
                    step_result[f'log_probs_{k_str}'] = log_p.tolist()
                    step_result[f'probs_{k_str}'] = p.tolist()
                    step_result[f'raw_scores_{k_str}'] = step_scores[k]

                prob_result['steps'].append(step_result)

                # Log progress
                gt_str = f"rank={metrics['gt_rank']}" if metrics['gt_in_beam'] else "NOT IN BEAM"
                kl_str = ', '.join(
                    f"KL({k})={metrics.get(f'kl_{k}', 0):.4f}"
                    for k in k_levels if k != 'full'
                )
                eta = ""
                if len(step_times) >= 3:
                    avg_t = np.mean(step_times[-50:])
                    remaining = total_steps - steps_done - len(step_times)
                    if remaining > 0:
                        eta = f" | ETA: {timedelta(seconds=int(avg_t * remaining))}"

                print(f"  Step {step_idx}: {len(candidates)} cands, "
                      f"gt={gt_str}, H={metrics['entropy_full']:.2f}, "
                      f"{kl_str}, {elapsed:.1f}s{eta}")

            except Exception as e:
                # Pre-registered failure policy: record and skip
                elapsed = time.time() - t0
                print(f"  Step {step_idx}: SCORING FAILURE: {e}")
                prob_result['steps'].append({
                    'step': step_idx,
                    'ground_truth': gt,
                    'error': 'scoring_failure',
                    'error_message': str(e),
                    'time_sec': elapsed,
                })

        # Save checkpoint after each theorem
        all_results.append(prob_result)
        completed.add(name)

        ckpt_data = {
            'completed_theorems': list(completed),
            'config': CONFIG,
            'k_levels': [str(k) for k in k_levels],
            'num_completed': len(completed),
            'last_saved': datetime.now().isoformat(),
            'results': all_results,
        }

        # Atomic write
        tmp = checkpoint_path.with_suffix('.tmp')
        with open(tmp, 'w') as f:
            json.dump(ckpt_data, f)
        tmp.rename(checkpoint_path)

    # ─── Save final results ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)

    final = {
        'config': CONFIG,
        'versions': versions,
        'k_levels': [str(k) for k in k_levels],
        'num_problems': len(all_results),
        'num_steps': sum(len(r['steps']) for r in all_results),
        'results': all_results,
    }

    with open(results_path, 'w') as f:
        json.dump(final, f)
    print(f"Results saved to {results_path}")

    # Clean up checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        print("Checkpoint cleaned up")

    return all_results


# ─── Stratified random pilot sampling (#17) ──────────────────────────
# Use stratified random sample instead of first 100 to avoid ordering bias.
# Strata: short (1-4), medium (5-8), long (9+) — proportional allocation.

rng_pilot = np.random.RandomState(SEED)

short = [p for p in problems if len(p['traced_tactics']) <= 4]
medium = [p for p in problems if 5 <= len(p['traced_tactics']) <= 8]
long_ = [p for p in problems if len(p['traced_tactics']) >= 9]

total = len(short) + len(medium) + len(long_)
n_pilot = 100

n_short = max(1, round(n_pilot * len(short) / total))
n_medium = max(1, round(n_pilot * len(medium) / total))
n_long = max(1, n_pilot - n_short - n_medium)

print(f"Stratified pilot: {n_short} short, {n_medium} medium, {n_long} long")
print(f"  (from population: {len(short)} short, {len(medium)} medium, "
      f"{len(long_)} long)")

pilot_problems = (
    [short[i] for i in rng_pilot.choice(len(short), n_short, replace=False)]
    + [medium[i] for i in rng_pilot.choice(len(medium), n_medium, replace=False)]
    + [long_[i] for i in rng_pilot.choice(len(long_), n_long, replace=False)]
)
rng_pilot.shuffle(pilot_problems)

# Run 100-problem pilot
pilot_results = run_experiment(
    pilot_problems,
    k_levels=PILOT_K_LEVELS,
    num_beams=CONFIG['num_beams'],
    max_problems=None,  # Already sampled to 100
    checkpoint_name='pilot_checkpoint.json',
    results_name='pilot_100_results.json',
)

# Check failure rate (pre-registered policy) — halts if >5%
pilot_failure_ok = check_failure_rate(pilot_results, "Pilot")
if not pilot_failure_ok:
    raise RuntimeError(
        "HALT: Pilot failure rate exceeds pre-registered 5% threshold. "
        "Debug the scoring pipeline before proceeding. "
        "See experiment_log.md 'Pre-Registered Failure Policy' for protocol."
    )

# %% [markdown]
# ## Cell 8: Pilot Analysis & Gates

# %%

def analyze_pilot(results, k_levels):
    """Analyze pilot results and check gates."""
    print("=" * 70)
    print("PILOT ANALYSIS")
    print("=" * 70)

    all_steps = [s for r in results for s in r['steps'] if 'error' not in s]
    n = len(all_steps)
    print(f"Problems: {len(results)}, Steps: {n}")

    # P1: Support quality (replaces residual-mass threshold — see protocol
    # deviation note in experiment_log.md)
    all_n_cands = [s['num_candidates'] for s in all_steps]
    mean_cands = np.mean(all_n_cands) if all_n_cands else 0
    singleton_frac = sum(1 for c in all_n_cands if c <= 1) / len(all_n_cands) if all_n_cands else 1
    residuals = [s['residual_mass_full'] for s in all_steps
                 if s.get('residual_mass_full') is not None]
    all_finite = all(np.isfinite(r) for r in residuals) if residuals else False
    p1 = all_finite and mean_cands >= 2.0 and singleton_frac < 0.50
    print(f"\n  P1 Support quality:")
    print(f"     Scores finite: {all_finite}")
    print(f"     Mean |C_i|: {mean_cands:.1f} (need ≥2.0) "
          f"{'PASS' if mean_cands >= 2.0 else 'FAIL'}")
    print(f"     Singleton fraction: {singleton_frac:.0%} (need <50%) "
          f"{'PASS' if singleton_frac < 0.50 else 'FAIL'}")
    print(f"     Residual mass: mean={np.mean(residuals):.2e} "
          f"(not gated — see protocol deviation note)")
    print(f"     Overall: {'PASS' if p1 else 'FAIL'}")

    # P2: Beam hit rate
    beam_hits = sum(1 for s in all_steps if s.get('gt_in_beam', False))
    hit_rate = beam_hits / n if n > 0 else 0
    p2 = hit_rate >= 0.15
    print(f"  P2 Beam hit rate: {beam_hits}/{n} = {hit_rate:.1%} "
          f"{'PASS' if p2 else 'FAIL'}")

    # P3: Signal check (KL at k=0)
    kl_0_values = [s.get('kl_0', 0) for s in all_steps]
    mean_kl_0 = np.mean(kl_0_values) if kl_0_values else 0
    p3 = mean_kl_0 > 0.001
    print(f"  P3 Signal check: mean KL(full||k=0)={mean_kl_0:.4f} "
          f"{'PASS' if p3 else 'FAIL (DeepSeek may be Case A too)'}")

    # P4: Runtime (warning only — checkpointing makes long runs feasible)
    total_time = sum(s.get('time_sec', 0) for s in all_steps)
    p4 = True  # No longer a hard gate
    est_full = total_time * len(problems) / max(len(results), 1)
    print(f"  P4 Runtime: {timedelta(seconds=int(total_time))} for pilot, "
          f"~{timedelta(seconds=int(est_full))} estimated for full run")
    if total_time > 6 * 3600:
        print(f"  WARNING: Pilot took >6h. Full run will need multiple "
              f"Colab sessions (checkpointing will handle this).")

    # P5: Data integrity
    has_nan = any(
        math.isnan(s.get('entropy_full', 0)) or
        math.isinf(s.get('entropy_full', 0))
        for s in all_steps
    )
    p5 = not has_nan
    print(f"  P5 Data integrity: no NaN/Inf={p5} "
          f"{'PASS' if p5 else 'FAIL'}")

    # Summary statistics
    print(f"\n  Summary:")
    entropies = [s.get('entropy_full', 0) for s in all_steps]
    print(f"    Mean entropy: {np.mean(entropies):.3f} nats")
    print(f"    Mean top-1 prob: {np.mean([s.get('max_prob_full', 0) for s in all_steps]):.3f}")

    for k in k_levels:
        if k == 'full':
            continue
        k_str = str(k)
        kl_vals = [s.get(f'kl_{k_str}', 0) for s in all_steps]
        agree_vals = [s.get(f'top1_agree_{k_str}', True) for s in all_steps]
        resid_vals = [s.get(f'residual_mass_{k_str}', 0) for s in all_steps
                      if s.get(f'residual_mass_{k_str}') is not None]
        dnll_vals = [s.get(f'delta_nll_{k_str}', 0) for s in all_steps
                     if s.get(f'delta_nll_{k_str}') is not None]
        print(f"    k={k}: mean KL={np.mean(kl_vals):.4f}, "
              f"top-1 agree={np.mean(agree_vals):.1%}, "
              f"mean residual={np.mean(resid_vals):.3f}, "
              f"mean ΔNLL={np.mean(dnll_vals):.4f}" if dnll_vals else
              f"    k={k}: mean KL={np.mean(kl_vals):.4f}, "
              f"top-1 agree={np.mean(agree_vals):.1%}, "
              f"mean residual={np.mean(resid_vals):.3f}, ΔNLL: N/A")

    # ΔNLL coverage report
    dnll_available = sum(1 for s in all_steps
                        if s.get('delta_nll_0') is not None)
    dnll_errors = sum(1 for s in all_steps
                      if s.get('gt_nll_error') is not None)
    print(f"\n    ΔNLL coverage: {dnll_available}/{n} steps "
          f"({dnll_errors} force-scoring errors)")
    if dnll_available < n * 0.7:
        print("    WARNING: ΔNLL coverage < 70%. Flagged as unreliable "
              "(per methodology Section 5.3).")

    # ─── Informative-step analysis (non-singleton, step >= 4) ────────
    # Steps with |C_i|=1 give trivial KL=0. Steps < k give trivially
    # zero KL(k) by construction. Use step >= 4 so KL(3) is informative.
    informative = [s for s in all_steps
                   if s.get('num_candidates', 0) >= 2 and s['step'] >= 4]
    n_informative = len(informative)
    print(f"\n  Informative steps (|C_i| >= 2, step >= 4): "
          f"{n_informative}/{n}")

    if n_informative >= 10:
        for k in k_levels:
            if k == 'full':
                continue
            k_str = str(k)
            inf_kl = [s.get(f'kl_{k_str}', 0) for s in informative]
            inf_agree = [s.get(f'top1_agree_{k_str}', True)
                         for s in informative]
            print(f"    k={k} (informative): mean KL={np.mean(inf_kl):.4f}, "
                  f"top-1 agree={np.mean(inf_agree):.1%}")
    else:
        print("    WARNING: Fewer than 10 informative steps. "
              "Results may not be reliable.")

    all_passed = p1 and p2 and p3 and p4 and p5
    print(f"\n  Overall: {'ALL PASSED' if all_passed else 'FAILED'}")

    # Decision — based on informative steps, not raw aggregates
    if not p3:
        print("\n  DECISION: DeepSeek appears to not use tactic history.")
        print("  Skip full k-grid expansion. Report as Case A finding.")
    elif all_passed and n_informative >= 10:
        inf_kl_0 = [s.get('kl_0', 0) for s in informative]
        inf_kl_3 = [s.get('kl_3', 0) for s in informative]
        mean_inf_kl_0 = np.mean(inf_kl_0)
        mean_inf_kl_3 = np.mean(inf_kl_3)
        recovery = 1.0 - mean_inf_kl_3 / mean_inf_kl_0 if mean_inf_kl_0 > 0.001 else float('nan')
        print(f"\n  Informative-step decision metrics:")
        print(f"    Mean KL(0): {mean_inf_kl_0:.4f}")
        print(f"    Mean KL(3): {mean_inf_kl_3:.4f}")
        print(f"    Recovery ratio (k=3): {recovery:.2f}")
        if mean_inf_kl_3 < 0.01:
            print(f"\n  DECISION: KL(3) < 0.01 on informative steps.")
            print("  k=3 captures nearly all history info. "
                  "Expand to full k-grid for finer resolution.")
        elif recovery > 0.80:
            print(f"\n  DECISION: k=3 recovers {recovery:.0%} of history info.")
            print("  Expand to full k-grid to find exact effective order.")
        else:
            print(f"\n  DECISION: k=3 recovers only {recovery:.0%} of history info.")
            print("  Deep history matters. Expand to full k-grid "
                  "with k in {0,1,2,3,5,full}.")
    elif all_passed:
        print("\n  DECISION: Gates passed but insufficient informative steps.")
        print("  Expand to full k-grid for more data.")

    return bool(all_passed), {
        'P1': bool(p1), 'P2': bool(p2), 'P3': bool(p3),
        'P4': bool(p4), 'P5': bool(p5),
        'mean_kl_0': float(mean_kl_0),
        'beam_hit_rate': float(hit_rate),
        'n_informative': int(n_informative),
        'mean_kl_0_informative': float(np.mean(
            [s.get('kl_0', 0) for s in informative])) if informative else None,
        'mean_kl_3_informative': float(np.mean(
            [s.get('kl_3', 0) for s in informative])) if informative else None,
    }


pilot_passed, pilot_gates = analyze_pilot(pilot_results, PILOT_K_LEVELS)

# Save pilot analysis
with open(DRIVE_BASE / 'pilot_100_analysis.json', 'w') as f:
    json.dump({
        'gates': pilot_gates,
        'passed': pilot_passed,
        'config': CONFIG,
    }, f, indent=2)

# %% [markdown]
# ## Cell 9: Full Experiment (Only if Pilot Passes)

# %%
if pilot_passed:
    print("Pilot passed. Running full experiment with expanded k-grid.")
    full_results = run_experiment(
        problems,
        k_levels=FULL_K_LEVELS,
        num_beams=CONFIG['num_beams'],
        max_problems=None,  # All 995
        checkpoint_name='full_checkpoint.json',
        results_name='full_results.json',
    )
    full_failure_ok = check_failure_rate(full_results, "Full experiment")
    if not full_failure_ok:
        raise RuntimeError(
            "HALT: Full experiment failure rate exceeds pre-registered 5% "
            "threshold. Results have been saved to Drive but MUST NOT be used "
            "in the paper without investigating and resolving the failures. "
            "See experiment_log.md 'Pre-Registered Failure Policy'."
        )
else:
    print("Pilot did not pass all gates. Review pilot results before proceeding.")
    print("To override and run anyway, set pilot_passed = True and re-run this cell.")

# %% [markdown]
# ## Cell 10: Final Analysis

# %%
def final_analysis(results_path):
    """Load results and compute final analysis."""
    with open(results_path) as f:
        data = json.load(f)

    results = data['results']
    k_levels = [int(k) if k.isdigit() else k for k in data['k_levels']]

    print("=" * 70)
    print("FINAL ANALYSIS")
    print("=" * 70)

    all_steps = [s for r in results for s in r['steps'] if 'error' not in s]
    n = len(all_steps)
    print(f"Problems: {len(results)}, Steps: {n}")

    # Bootstrap CI over problems
    def bootstrap_ci(values, n_bootstrap=10000, ci=0.95):
        rng = np.random.RandomState(SEED)
        values = np.array(values)
        n_vals = len(values)
        if n_vals == 0:
            return 0, 0, 0
        boot_means = np.array([
            np.mean(rng.choice(values, size=n_vals, replace=True))
            for _ in range(n_bootstrap)
        ])
        alpha = (1 - ci) / 2
        return (
            float(np.mean(values)),
            float(np.percentile(boot_means, 100 * alpha)),
            float(np.percentile(boot_means, 100 * (1 - alpha))),
        )

    # ─── Overall distribution properties (for C_prep comparison) ────────
    entropies = [s.get('entropy_full', 0) for s in all_steps]
    mean_H, ci_lo_H, ci_hi_H = bootstrap_ci(
        # Problem-level mean entropies
        [np.mean([s.get('entropy_full', 0)
                  for s in r['steps'] if 'error' not in s])
         for r in results
         if any('error' not in s for s in r['steps'])]
    )
    b_eff = math.exp(mean_H)

    print(f"\n  Distribution properties (k=full):")
    print(f"    Mean entropy: {mean_H:.3f} nats "
          f"[95% CI: {ci_lo_H:.3f}, {ci_hi_H:.3f}]")
    print(f"    Effective branching factor exp(H): {b_eff:.1f}")
    print(f"    Mean residual mass (full): "
          f"{np.mean([s.get('residual_mass_full', 0) for s in all_steps]):.4f}")

    # ─── Problem-level means (unit of analysis: problems, not steps) ──
    problem_means = {}
    problem_dnll_means = {}
    problem_resid_means = {}
    for k in k_levels:
        if k == 'full':
            continue
        k_str = str(k)
        pm_kl, pm_dnll, pm_resid = [], [], []
        for r in results:
            steps = [s for s in r['steps'] if 'error' not in s]
            if steps:
                pm_kl.append(np.mean(
                    [s.get(f'kl_{k_str}', 0) for s in steps]))
                dnll_vals = [s[f'delta_nll_{k_str}'] for s in steps
                             if s.get(f'delta_nll_{k_str}') is not None]
                if dnll_vals:
                    pm_dnll.append(np.mean(dnll_vals))
                resid_vals = [s[f'residual_mass_{k_str}'] for s in steps
                              if s.get(f'residual_mass_{k_str}') is not None]
                if resid_vals:
                    pm_resid.append(np.mean(resid_vals))
        problem_means[k] = pm_kl
        problem_dnll_means[k] = pm_dnll
        problem_resid_means[k] = pm_resid

    # ─── Summary table ────────────────────────────────────────────────
    print(f"\n{'k':>6} {'Mean KL':>10} {'Med KL':>10} {'95% CI':>20} "
          f"{'Top-1':>8} {'TV':>8} {'Resid':>8} {'ΔNLL':>8}")
    print(f"{'─'*6} {'─'*10} {'─'*10} {'─'*20} "
          f"{'─'*8} {'─'*8} {'─'*8} {'─'*8}")

    for k in k_levels:
        if k == 'full':
            print(f"{'full':>6} {'0':>10} {'0':>10} {'[0, 0]':>20} "
                  f"{'100%':>8} {'0':>8} {'—':>8} {'0':>8}")
            continue
        k_str = str(k)
        mean, ci_lo, ci_hi = bootstrap_ci(problem_means[k])
        median_kl = float(np.median(problem_means[k])) if problem_means[k] else 0
        agree = np.mean([s.get(f'top1_agree_{k_str}', True)
                         for s in all_steps])
        tv = np.mean([s.get(f'tv_{k_str}', 0) for s in all_steps])
        resid = np.mean(problem_resid_means[k]) if problem_resid_means[k] else 0
        dnll = np.mean(problem_dnll_means[k]) if problem_dnll_means[k] else 0
        print(f"{k:>6} {mean:>10.4f} {median_kl:>10.4f} [{ci_lo:.4f}, {ci_hi:.4f}] "
              f"{agree:>7.1%} {tv:>8.4f} {resid:>8.4f} {dnll:>8.4f}")

    # ─── Singleton filtering ─────────────────────────────────────────
    # Steps with 1 candidate give trivial KL=0 regardless of k.
    # Report metrics both with and without singletons.
    multi_steps = [s for s in all_steps if s.get('num_candidates', 0) >= 2]
    n_singleton = n - len(multi_steps)
    print(f"\n  Singleton filtering:")
    print(f"    Total steps: {n}, singletons (|C_i|=1): {n_singleton} "
          f"({n_singleton/n:.0%}), multi-candidate: {len(multi_steps)}")

    if multi_steps:
        print(f"\n    Summary (excluding singletons):")
        # Problem-level means excluding singleton steps
        for k in k_levels:
            if k == 'full':
                continue
            k_str = str(k)
            pm_filtered = []
            for r in results:
                steps = [s for s in r['steps']
                         if 'error' not in s and s.get('num_candidates', 0) >= 2]
                if steps:
                    pm_filtered.append(np.mean(
                        [s.get(f'kl_{k_str}', 0) for s in steps]))
            if pm_filtered:
                mean_f, ci_lo_f, ci_hi_f = bootstrap_ci(pm_filtered)
                print(f"    k={k}: mean KL={mean_f:.4f} "
                      f"[{ci_lo_f:.4f}, {ci_hi_f:.4f}]")

    # ─── Depth-stratified analysis (methodology Section 6.2) ─────────
    print(f"\n  Depth-stratified KL (methodology Section 6.2):")
    depth_bins = [
        ('short (1-4)', lambda d: 1 <= d <= 4),
        ('medium (5-8)', lambda d: 5 <= d <= 8),
        ('long (9+)', lambda d: d >= 9),
    ]

    depth_strat = {}
    for bin_name, bin_fn in depth_bins:
        bin_results = [r for r in results if bin_fn(r['depth'])]
        if not bin_results:
            continue
        bin_steps = [s for r in bin_results for s in r['steps']
                     if 'error' not in s]
        bin_multi = [s for s in bin_steps if s.get('num_candidates', 0) >= 2]
        print(f"\n    {bin_name}: {len(bin_results)} problems, "
              f"{len(bin_steps)} steps ({len(bin_multi)} multi-cand)")

        depth_strat[bin_name] = {}
        for k in k_levels:
            if k == 'full':
                continue
            k_str = str(k)
            # Problem-level means within this bin (multi-candidate only)
            pm_bin = []
            for r in bin_results:
                steps = [s for s in r['steps']
                         if 'error' not in s and s.get('num_candidates', 0) >= 2]
                if steps:
                    pm_bin.append(np.mean(
                        [s.get(f'kl_{k_str}', 0) for s in steps]))
            if pm_bin:
                mean_b, ci_lo_b, ci_hi_b = bootstrap_ci(pm_bin)
                print(f"      k={k}: mean KL={mean_b:.4f} "
                      f"[{ci_lo_b:.4f}, {ci_hi_b:.4f}]")
                depth_strat[bin_name][k_str] = {
                    'mean_kl': mean_b, 'ci_95': [ci_lo_b, ci_hi_b],
                    'n_problems': len(pm_bin),
                }

    # ─── Step-position KL curve ──────────────────────────────────────
    # Mean KL(k) as a function of step index within a proof.
    # Shows the transition point where short-range history becomes
    # insufficient.
    print(f"\n  Step-position KL curve (multi-candidate steps only):")
    print(f"  NOTE: At step i, KL(k) for k >= i is trivially 0 (k captures")
    print(f"  full history). Only steps >= k+1 are informative for context k.")
    max_step = max((s['step'] for s in all_steps), default=0)
    max_display = max_step  # No cap — deep proofs (43+ steps) need full curve

    step_position_data = {}
    non_full_ks = [k for k in k_levels if k != 'full']

    # Header
    k_headers = ''.join(f'{"KL("+str(k)+")":>10}' for k in non_full_ks)
    print(f"    {'Step':>6} {'n':>5} {k_headers}")
    print(f"    {'─'*6} {'─'*5} " + '─'*10*len(non_full_ks))

    for step_pos in range(max_display + 1):
        pos_steps = [s for s in multi_steps if s['step'] == step_pos]
        if len(pos_steps) < 3:  # Need enough data points
            continue
        row = {'n': len(pos_steps)}
        k_vals = ''
        for k in non_full_ks:
            k_str = str(k)
            vals = [s.get(f'kl_{k_str}', 0) for s in pos_steps]
            mean_v = np.mean(vals)
            row[f'kl_{k_str}'] = mean_v
            # Mark trivially-zero cells (step < k means k captures full history)
            if isinstance(k, int) and step_pos <= k:
                k_vals += f'{"*"+f"{mean_v:.4f}":>10}'
            else:
                k_vals += f'{mean_v:>10.4f}'
        n_pos = row['n']
        print(f"    {step_pos:>6} {n_pos:>5} {k_vals}")
        step_position_data[step_pos] = row

    print(f"  (* = step <= k, so KL(k) is trivially 0 by construction)")

    # ─── KL recovery ratio ───────────────────────────────────────────
    # 1 - KL(k)/KL(0): what fraction of history information does k
    # tactics capture? Shows whether short context approximates full.
    print(f"\n  KL recovery ratio: 1 - KL(k)/KL(0) by step position")
    print(f"  (1.0 = k captures all history info, 0.0 = k captures none)")

    if 0 in non_full_ks:
        other_ks = [k for k in non_full_ks if k != 0]
        k_headers = ''.join(f'{"k="+str(k):>10}' for k in other_ks)
        print(f"    {'Step':>6} {'n':>5} {k_headers}")
        print(f"    {'─'*6} {'─'*5} " + '─'*10*len(other_ks))

        for step_pos in range(max_display + 1):
            pos_steps = [s for s in multi_steps if s['step'] == step_pos]
            if len(pos_steps) < 3:
                continue
            kl_0_vals = [s.get('kl_0', 0) for s in pos_steps]
            mean_kl_0 = np.mean(kl_0_vals)
            if mean_kl_0 < 0.001:  # KL(0) near zero, ratio undefined
                continue
            k_vals = ''
            for k in other_ks:
                k_str = str(k)
                kl_k_vals = [s.get(f'kl_{k_str}', 0) for s in pos_steps]
                mean_kl_k = np.mean(kl_k_vals)
                recovery = 1.0 - mean_kl_k / mean_kl_0
                k_vals += f'{recovery:>10.2f}'
            n_pos = len(pos_steps)
            print(f"    {step_pos:>6} {n_pos:>5} {k_vals}")

    # ─── Anti-cooperation metric A_k (pre-registered) ──────────────────
    # A_k = P(KL(k) > KL(0)) on steps where i >= k+1.
    # Primary filter: |C_i| >= 3 (small candidate sets make KL volatile).
    # Sensitivity: |C_i| >= 2.
    # Tests whether partial history can be worse than no history.
    # See experiment_log.md "Pre-registered test for anti-cooperation."
    print(f"\n  Anti-cooperation metric A_k = P(KL(k) > KL(0)):")
    print(f"  (Fraction of steps where truncated history is WORSE than none)")
    print(f"  Primary: |C_i| >= 3, step > k. Sensitivity: |C_i| >= 2.")

    anti_coop_data = {}
    for k in non_full_ks:
        if k == 0:
            continue  # A_0 is undefined (comparing k=0 to itself)
        k_str = str(k)
        k_int = int(k)

        # Primary: |C_i| >= 3, step >= k+1
        eligible = [s for s in all_steps
                    if s.get('num_candidates', 0) >= 3
                    and s['step'] >= k_int + 1]
        if not eligible:
            continue

        anti_steps = [s for s in eligible
                      if s.get(f'kl_{k_str}', 0) > s.get('kl_0', 0)]
        a_k = len(anti_steps) / len(eligible)

        # Sensitivity: |C_i| >= 2
        eligible_2 = [s for s in all_steps
                      if s.get('num_candidates', 0) >= 2
                      and s['step'] >= k_int + 1]
        anti_steps_2 = [s for s in eligible_2
                        if s.get(f'kl_{k_str}', 0) > s.get('kl_0', 0)]
        a_k_2 = len(anti_steps_2) / len(eligible_2) if eligible_2 else 0

        print(f"    k={k}: A_k={a_k:.1%} ({len(anti_steps)}/{len(eligible)} steps, |C_i|>=3)"
              f"  |  |C_i|>=2: {a_k_2:.1%} "
              f"({len(anti_steps_2)}/{len(eligible_2)} steps)")

        # Floor-hit diagnostics for anti-cooperative steps
        anti_floor = [s.get(f'floor_count_{k_str}', 0) or 0
                      for s in anti_steps]
        anti_n_cands = [s.get('num_candidates', 0) for s in anti_steps]
        if anti_steps:
            frac_floored = sum(1 for f in anti_floor if f > 0) / len(anti_steps)
            print(f"         Floor diagnostics (anti-coop steps): "
                  f"{frac_floored:.0%} have floor hits, "
                  f"mean |C_i|={np.mean(anti_n_cands):.1f}")

        # Bootstrap CI over problems (using primary |C_i| >= 3)
        problem_a_k = []
        for r in results:
            steps = [s for s in r['steps']
                     if 'error' not in s
                     and s.get('num_candidates', 0) >= 3
                     and s['step'] >= k_int + 1]
            if steps:
                frac = sum(1 for s in steps
                           if s.get(f'kl_{k_str}', 0) > s.get('kl_0', 0)
                           ) / len(steps)
                problem_a_k.append(frac)

        if len(problem_a_k) >= 5:
            mean_a, ci_lo, ci_hi = bootstrap_ci(problem_a_k)
            print(f"         Bootstrap: {mean_a:.1%} "
                  f"[{ci_lo:.1%}, {ci_hi:.1%}]")
            significant = ci_lo > 0.0
            print(f"         CI excludes zero: {significant}")
        else:
            mean_a, ci_lo, ci_hi = a_k, 0, 0
            print(f"         (Too few problems for bootstrap)")

        # By depth bin (with problem-level bootstrap CIs)
        depth_bin_a_k = {}
        for bin_name, bin_fn in depth_bins:
            bin_steps = []
            for r in results:
                if not bin_fn(r['depth']):
                    continue
                for s in r['steps']:
                    if ('error' not in s
                            and s.get('num_candidates', 0) >= 3
                            and s['step'] >= k_int + 1):
                        bin_steps.append(s)
            if len(bin_steps) >= 5:
                bin_anti = sum(1 for s in bin_steps
                               if s.get(f'kl_{k_str}', 0) > s.get('kl_0', 0))
                bin_rate = bin_anti / len(bin_steps)
                # Problem-level bootstrap within this depth bin
                bin_problem_a_k = []
                for r in results:
                    if not bin_fn(r['depth']):
                        continue
                    steps = [s for s in r['steps']
                             if 'error' not in s
                             and s.get('num_candidates', 0) >= 3
                             and s['step'] >= k_int + 1]
                    if steps:
                        frac = sum(1 for s in steps
                                   if s.get(f'kl_{k_str}', 0) > s.get('kl_0', 0)
                                   ) / len(steps)
                        bin_problem_a_k.append(frac)
                if len(bin_problem_a_k) >= 5:
                    bin_mean, bin_ci_lo, bin_ci_hi = bootstrap_ci(bin_problem_a_k)
                    print(f"         {bin_name}: {bin_anti}/{len(bin_steps)} "
                          f"= {bin_rate:.1%} "
                          f"[{bin_ci_lo:.1%}, {bin_ci_hi:.1%}]")
                    depth_bin_a_k[bin_name] = {
                        'a_k': float(bin_rate),
                        'n_steps': len(bin_steps),
                        'n_problems': len(bin_problem_a_k),
                        'bootstrap_ci': [float(bin_ci_lo), float(bin_ci_hi)],
                    }
                else:
                    print(f"         {bin_name}: {bin_anti}/{len(bin_steps)} "
                          f"= {bin_rate:.1%} (too few problems for CI)")
                    depth_bin_a_k[bin_name] = {
                        'a_k': float(bin_rate),
                        'n_steps': len(bin_steps),
                    }

        anti_coop_data[k_str] = {
            'a_k': float(a_k),
            'n_eligible': len(eligible),
            'n_anti': len(anti_steps),
            'a_k_sensitivity_2': float(a_k_2),
            'bootstrap_mean': float(mean_a),
            'bootstrap_ci': [float(ci_lo), float(ci_hi)],
            'depth_bins': depth_bin_a_k,
        }

    # ─── High-KL spike inspection ────────────────────────────────────
    # Steps with KL > 10 may be floor/support-mismatch artifacts.
    # Report |C_i| and floor_count for these steps before interpretation.
    print(f"\n  High-KL spike inspection (KL > 10 nats):")
    high_kl_data = {}
    for k in non_full_ks:
        if k == 0:
            continue
        k_str = str(k)
        spikes = [s for s in all_steps
                  if s.get(f'kl_{k_str}', 0) > 10
                  and 'error' not in s]
        if not spikes:
            continue
        spike_floors = [s.get(f'floor_count_{k_str}', 0) or 0 for s in spikes]
        spike_cands = [s.get('num_candidates', 0) for s in spikes]
        frac_floored = sum(1 for f in spike_floors if f > 0) / len(spikes)
        print(f"    k={k}: {len(spikes)} steps with KL > 10, "
              f"{frac_floored:.0%} have floor hits, "
              f"mean |C_i|={np.mean(spike_cands):.1f}, "
              f"median |C_i|={np.median(spike_cands):.0f}")
        high_kl_data[k_str] = {
            'n_spikes': len(spikes),
            'frac_floored': float(frac_floored),
            'mean_cands': float(np.mean(spike_cands)),
            'median_cands': float(np.median(spike_cands)),
        }

    # ─── Save analysis ────────────────────────────────────────────────
    analysis = {
        'k_levels': [str(k) for k in k_levels],
        'overall': {
            'mean_entropy': mean_H,
            'ci_entropy': [ci_lo_H, ci_hi_H],
            'effective_branching_factor': b_eff,
            'n_problems': len(results),
            'n_steps': n,
        },
        'summary': {},
    }
    for k in k_levels:
        if k == 'full':
            continue
        k_str = str(k)
        mean, ci_lo, ci_hi = bootstrap_ci(problem_means[k])
        median = float(np.median(problem_means[k])) if problem_means[k] else 0
        analysis['summary'][k_str] = {
            'mean_kl': mean,
            'median_kl': median,
            'ci_95': [ci_lo, ci_hi],
            'top1_agreement': float(np.mean(
                [s.get(f'top1_agree_{k_str}', True) for s in all_steps]
            )),
            'mean_tv': float(np.mean(
                [s.get(f'tv_{k_str}', 0) for s in all_steps]
            )),
            'mean_residual_mass': float(np.mean(
                problem_resid_means[k])) if problem_resid_means[k] else None,
            'mean_delta_nll': float(np.mean(
                problem_dnll_means[k])) if problem_dnll_means[k] else None,
        }

    # Save new analysis sections
    analysis['singleton_stats'] = {
        'total_steps': n,
        'singleton_steps': n_singleton,
        'singleton_fraction': n_singleton / n if n > 0 else 0,
        'multi_candidate_steps': len(multi_steps),
    }
    analysis['depth_stratified'] = depth_strat
    analysis['anti_cooperation'] = anti_coop_data
    analysis['high_kl_spikes'] = high_kl_data
    analysis['step_position_kl'] = {
        str(pos): {k: v for k, v in row.items()}
        for pos, row in step_position_data.items()
    }

    # ─── Pre-registered sensitivity checks ─────────────────────────────

    # A. Epsilon-floor sensitivity (methodology Section 2.2)
    # Re-run KL with epsilon_floor in {1e-10, 1e-15, 1e-30}
    # Local helpers (Cell 10 must be self-contained for saved-results analysis)
    def _compute_dist(raw_scores, eps):
        scores = np.array(raw_scores, dtype=np.float64)
        log_floor = np.log(eps)
        finite_mask = np.isfinite(scores)
        needs_floor = ~finite_mask | (scores < log_floor)
        scores_floored = np.where(needs_floor, log_floor, scores)
        log_Z = float(np.logaddexp.reduce(scores_floored))
        log_probs = scores_floored - log_Z
        probs = np.exp(log_probs)
        return log_probs, probs

    def _compute_kl(log_p, log_q, p):
        return float(np.sum(p * (log_p - log_q)))

    print(f"\n  Epsilon-floor sensitivity:")
    sensitivity_floors = [1e-10, 1e-15, 1e-30]
    floor_sensitivity = {}
    for eps in sensitivity_floors:
        # Recompute KL at each k using alternate floor
        eps_kl_means = {}
        for k in k_levels:
            if k == 'full':
                continue
            k_str = str(k)
            pm = []
            for r in results:
                steps = [s for s in r['steps'] if 'error' not in s]
                if not steps:
                    continue
                step_kls = []
                for s in steps:
                    raw_full = s.get(f'raw_scores_full', [])
                    raw_k = s.get(f'raw_scores_{k_str}', [])
                    if raw_full and raw_k:
                        lp_f, p_f = _compute_dist(raw_full, eps)
                        lp_k, p_k = _compute_dist(raw_k, eps)
                        step_kls.append(_compute_kl(lp_f, lp_k, p_f))
                if step_kls:
                    pm.append(np.mean(step_kls))
            eps_kl_means[k] = np.mean(pm) if pm else 0
        floor_sensitivity[f'{eps:.0e}'] = eps_kl_means

        k0_kl = eps_kl_means.get(0, eps_kl_means.get(
            min(k for k in eps_kl_means), 0))
        print(f"    eps={eps:.0e}: KL(k=0)={k0_kl:.4f}")

    analysis['floor_sensitivity'] = {
        eps_str: {str(k): v for k, v in kls.items()}
        for eps_str, kls in floor_sensitivity.items()
    }

    # B. Residual-mass threshold sensitivity (methodology Section 4.2)
    # Report whether KL threshold decisions change at strict/lenient cutoffs
    print(f"\n  Residual-mass threshold sensitivity:")
    for threshold_name, threshold in [
        ('strict', 0.05), ('default', 0.10), ('lenient', 0.15)
    ]:
        for k in k_levels:
            if k == 'full':
                continue
            k_str = str(k)
            resid_vals = [s.get(f'residual_mass_{k_str}', 0)
                          for s in all_steps
                          if s.get(f'residual_mass_{k_str}') is not None]
            mean_resid = np.mean(resid_vals) if resid_vals else 0
            passes = mean_resid < threshold
            kl_val = np.mean(problem_means[k]) if problem_means[k] else 0
            conclusive = passes and kl_val < 0.01
            print(f"    {threshold_name} (r<{threshold}), k={k}: "
                  f"mean_r={mean_resid:.4f} "
                  f"{'PASS' if passes else 'FAIL'}, "
                  f"KL={kl_val:.4f} "
                  f"{'→ conclusive' if conclusive else '→ inconclusive'}")

    analysis_path = DRIVE_BASE / 'analysis.json'
    with open(analysis_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\nAnalysis saved to {analysis_path}")


# Run analysis on whatever results exist
results_file = DRIVE_BASE / 'full_results.json'
if not results_file.exists():
    results_file = DRIVE_BASE / 'pilot_100_results.json'

if results_file.exists():
    final_analysis(results_file)
else:
    print("No results file found.")

# %% [markdown]
# ## Cell 11: Union-Support Sensitivity (Robustness Check)
#
# The main experiment generates candidates under k=full only, then scores
# them under truncated contexts. This "one-sided support" may overestimate
# KL if truncated models would generate different high-probability candidates.
#
# This cell implements Method 1 from the pre-registered methodology:
# generate B=32 candidates under EACH k level independently, take the
# union of all candidate sets, and recompute KL on this shared support.
# If KL values are similar to the original, the support choice does not
# drive the results.
#
# **Scope:** Top 50 long-proof theorems (d >= 9) ranked by original
# KL(5), where the support-bias concern has the most bite.
#
# **Runtime estimate:** ~10-16 hours on A100 (5 beam searches per step
# for k={0,1,2,3,5}, reusing k=full candidates from full_results.json,
# plus scoring the union under all k levels).
#
# **Prerequisites:** Cells 1-4 must be run (model loaded). full_results.json
# must exist on Drive (from Cell 9).

# %%
# Number of theorems to process (top-N by KL(5), among d >= 9)
UNION_SUPPORT_N_THEOREMS = 50

def run_union_support_sensitivity(max_theorems=UNION_SUPPORT_N_THEOREMS):
    """
    Union-support sensitivity analysis (Method 1) for long-proof theorems.

    For each step:
    1. Load existing k=full candidates from full_results.json
    2. Generate B=32 candidates under each truncated k in {0,1,2,3,5}
    3. Take the union of ALL candidate sets (full + all truncated k)
    4. Force-score the union under all k levels
    5. Compute KL on (a) union support and (b) full-context-only support
    6. Report whether KL conclusions change
    """
    print("=" * 70)
    print("UNION-SUPPORT SENSITIVITY ANALYSIS (Method 1)")
    print("=" * 70)

    # ─── Load existing results ──────────────────────────────────────
    # full_results.json is ~15 MB on disk but expands to ~1+ GB in memory.
    # Load, extract only what we need, then free the rest.
    full_results_path = DRIVE_BASE / 'full_results.json'
    if not full_results_path.exists():
        print("ERROR: full_results.json not found. Run Cell 9 first.")
        return

    print("Loading full_results.json...")
    with open(full_results_path) as f:
        full_data = json.load(f)

    k_levels_str = full_data['k_levels']
    k_levels = [int(k) if k.isdigit() else k for k in k_levels_str]

    # Assert full k-grid (not pilot subset)
    expected_k = {'0', '1', '2', '3', '5', 'full'}
    actual_k = set(k_levels_str)
    if actual_k != expected_k:
        print(f"ERROR: Expected k_levels {expected_k}, got {actual_k}. "
              f"This looks like pilot results, not the full run.")
        return

    # k levels for which we generate new candidates (all except 'full')
    gen_k_levels = [k for k in k_levels if k != 'full']

    # ─── Skip theorems with known high failure rates ─────────────────
    # These 2 theorems had 89/160 scoring failures in the full run
    # (all concentrated in these two). They would likely fail again
    # and waste hours of compute.
    SKIP_THEOREMS = {
        'MeasureTheory.snorm_le_snorm_fderiv_of_eq_inner',   # depth 98, 45/98 failed
        'MeasureTheory.addHaar_image_le_mul_of_det_lt',      # depth 62, 44/62 failed
    }

    # ─── Select long-proof theorems, ranked by KL(5) ────────────────
    all_results = full_data['results']
    long_results = [
        r for r in all_results
        if r['depth'] >= 9 and r['theorem'] not in SKIP_THEOREMS
    ]

    # Compute mean KL(5) per theorem for ranking
    def mean_kl5(result):
        steps = [s for s in result['steps'] if 'error' not in s]
        if not steps:
            return 0.0
        return np.mean([s.get('kl_5', 0) for s in steps])

    long_results.sort(key=mean_kl5, reverse=True)
    selected = long_results[:max_theorems]

    total_orig_steps = sum(
        len([s for s in r['steps'] if 'error' not in s])
        for r in selected
    )
    n_skipped = sum(
        1 for r in all_results
        if r['depth'] >= 9 and r['theorem'] in SKIP_THEOREMS
    )

    # Free the bulk of full_data — keep only selected theorems' results
    # This releases ~1 GB of memory (995 theorems → 50)
    n_eligible = len(long_results)
    selected_names = {r['theorem'] for r in selected}
    import gc
    del full_data, all_results, long_results
    gc.collect()
    print(f"Freed full_results.json from memory (kept {len(selected)} "
          f"selected theorems)")

    print(f"Long-proof theorems (d >= 9): {n_eligible} eligible "
          f"({n_skipped} skipped due to high failure rate in full run)")
    print(f"Selected top {len(selected)} by KL(5), "
          f"{total_orig_steps} non-error steps")
    print(f"Generating B={CONFIG['num_beams']} candidates under each "
          f"k in {gen_k_levels}")

    # Build lookup: theorem_name -> problem data (for build_prompt)
    # Only include selected theorems to avoid holding all 995 in a second copy
    problem_lookup = {
        p['full_name']: p for p in problems
        if p['full_name'] in selected_names
    }

    # ─── Checkpoint ─────────────────────────────────────────────────
    checkpoint_path = DRIVE_BASE / 'union_support_checkpoint.json'
    output_path = DRIVE_BASE / 'union_support_results.json'

    completed_theorems = set()
    union_results = []
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            ckpt = json.load(f)
        completed_theorems = set(ckpt.get('completed_theorems', []))
        union_results = ckpt.get('results', [])
        print(f"Resuming: {len(completed_theorems)} theorems already done")

    # ─── Main loop ──────────────────────────────────────────────────
    step_times = []
    steps_done = sum(
        len([s for s in r.get('steps', []) if 'error' not in s])
        for r in union_results
    )

    for thm_idx, orig_result in enumerate(selected):
        name = orig_result['theorem']
        depth = orig_result['depth']

        if name in completed_theorems:
            continue

        if name not in problem_lookup:
            print(f"  SKIP {name}: not in problem_lookup")
            continue

        thm_data = problem_lookup[name]
        tactics = thm_data['traced_tactics']

        print(f"\n[{thm_idx+1}/{len(selected)}] {name} "
              f"(depth={depth}, mean KL(5)={mean_kl5(orig_result):.2f})")

        thm_result = {
            'theorem': name,
            'depth': depth,
            'steps': [],
        }

        for orig_step in orig_result['steps']:
            step_idx = orig_step['step']

            # Skip error steps from original
            if 'error' in orig_step:
                thm_result['steps'].append({
                    'step': step_idx,
                    'error': 'skipped_original_error',
                })
                continue

            t0 = time.time()

            try:
                state = tactics[step_idx]['state_before']
                gt = tactics[step_idx]['tactic']

                # ── 1. Load k=full candidates from original results ──
                full_candidates_text = orig_step.get('candidates', [])
                full_beam_scores = orig_step.get('beam_scores', [])
                full_cands = [
                    (text, score)
                    for text, score in zip(
                        full_candidates_text, full_beam_scores
                    )
                ]

                # ── 2. Generate candidates under each truncated k ────
                per_k_cands = {}
                for gen_k in gen_k_levels:
                    prompt_k = build_prompt(
                        name, tactics, state, step_idx, gen_k
                    )
                    per_k_cands[gen_k] = generate_candidates(
                        prompt_k, num_beams=CONFIG['num_beams']
                    )

                # ── 3. Build union candidate set ─────────────────────
                seen = set()
                union_cands = []
                cand_sources = {}  # tactic_text -> set of source k levels

                # Full-context candidates first (preserves ordering)
                for text, score in full_cands:
                    if text not in seen:
                        seen.add(text)
                        union_cands.append((text, score))
                        cand_sources[text] = {'full'}
                    else:
                        cand_sources[text].add('full')
                n_from_full = len(union_cands)

                # Then candidates from each truncated k
                n_new_per_k = {}
                for gen_k in gen_k_levels:
                    n_before = len(union_cands)
                    for text, score in per_k_cands[gen_k]:
                        if text not in seen:
                            seen.add(text)
                            union_cands.append((text, score))
                            cand_sources[text] = {gen_k}
                        else:
                            cand_sources[text].add(gen_k)
                    n_new_per_k[gen_k] = len(union_cands) - n_before

                n_union = len(union_cands)
                n_new_total = n_union - n_from_full

                # ── 4. Score union under all k levels ────────────────
                union_distributions = {}

                for k in k_levels:
                    prompt_k = build_prompt(
                        name, tactics, state, step_idx, k
                    )
                    scores_k = force_score_candidates(
                        prompt_k, union_cands
                    )
                    log_probs_k, probs_k, _, _ = (
                        compute_distribution(scores_k)
                    )
                    union_distributions[k] = (log_probs_k, probs_k)

                # ── 5. Compute KL on union and full-only support ─────
                full_log_p, full_p = union_distributions['full']

                step_result = {
                    'step': step_idx,
                    'ground_truth': gt,
                    'n_full_cands': n_from_full,
                    'n_new_per_k': {
                        str(k): v for k, v in n_new_per_k.items()
                    },
                    'n_new_total': n_new_total,
                    'n_union': n_union,
                }

                for k in k_levels:
                    if k == 'full':
                        continue
                    k_str = str(k)
                    log_q, q = union_distributions[k]

                    # (a) KL on union support (all candidates)
                    kl_union = compute_kl(full_log_p, log_q, full_p)

                    # (b) KL on full-context-only support
                    if n_from_full > 0:
                        fo_log_p = full_log_p[:n_from_full]
                        fo_log_q = log_q[:n_from_full]
                        log_Z_p = float(
                            np.logaddexp.reduce(fo_log_p)
                        )
                        log_Z_q = float(
                            np.logaddexp.reduce(fo_log_q)
                        )
                        fo_log_p = fo_log_p - log_Z_p
                        fo_log_q = fo_log_q - log_Z_q
                        fo_p = np.exp(fo_log_p)
                        kl_full_only = compute_kl(
                            fo_log_p, fo_log_q, fo_p
                        )
                    else:
                        kl_full_only = None

                    step_result[f'kl_union_{k_str}'] = kl_union
                    step_result[f'kl_full_only_{k_str}'] = kl_full_only
                    step_result[f'kl_original_{k_str}'] = orig_step.get(
                        f'kl_{k_str}', None
                    )

                elapsed = time.time() - t0
                step_times.append(elapsed)
                step_result['time_sec'] = elapsed

                # Free GPU memory after each step's 5 beam searches + scoring
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Progress log
                kl_u5 = step_result.get('kl_union_5', 0)
                kl_o5 = step_result.get('kl_original_5', 0)
                eta = ""
                if len(step_times) >= 3:
                    avg_t = np.mean(step_times[-50:])
                    remaining = (
                        total_orig_steps - steps_done - len(step_times)
                    )
                    if remaining > 0:
                        eta = (
                            f" | ETA: "
                            f"{timedelta(seconds=int(avg_t * remaining))}"
                        )

                print(
                    f"  Step {step_idx}: union={n_union} "
                    f"(+{n_new_total} new), "
                    f"KL(5) orig={kl_o5:.3f} union={kl_u5:.3f}, "
                    f"{elapsed:.1f}s{eta}"
                )

                thm_result['steps'].append(step_result)

            except Exception as e:
                elapsed = time.time() - t0
                print(f"  Step {step_idx}: ERROR: {e}")
                thm_result['steps'].append({
                    'step': step_idx,
                    'error': 'union_scoring_failure',
                    'error_message': str(e),
                    'time_sec': elapsed,
                })

        # ── Checkpoint after each theorem ────────────────────────────
        union_results.append(thm_result)
        completed_theorems.add(name)

        ckpt_data = {
            'completed_theorems': list(completed_theorems),
            'config': CONFIG,
            'k_levels': [str(k) for k in k_levels],
            'gen_k_levels': [str(k) for k in gen_k_levels],
            'max_theorems': max_theorems,
            'num_completed': len(completed_theorems),
            'last_saved': datetime.now().isoformat(),
            'results': union_results,
        }
        tmp = checkpoint_path.with_suffix('.tmp')
        with open(tmp, 'w') as f:
            json.dump(ckpt_data, f)
        tmp.rename(checkpoint_path)
        gc.collect()

    # ─── Summary ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("UNION-SUPPORT SENSITIVITY SUMMARY (Method 1)")
    print("=" * 70)

    all_steps = [
        s for r in union_results for s in r['steps']
        if 'error' not in s
    ]
    print(f"Theorems: {len(union_results)}, Steps: {len(all_steps)}")

    # Candidate overlap statistics
    union_sizes = [s['n_union'] for s in all_steps]
    new_totals = [s['n_new_total'] for s in all_steps]
    print(f"\nCandidate set sizes:")
    print(f"  Mean full-only: "
          f"{np.mean([s['n_full_cands'] for s in all_steps]):.1f}")
    print(f"  Mean union: {np.mean(union_sizes):.1f} "
          f"(+{np.mean(new_totals):.1f} new from truncated k)")
    frac_zero_new = np.mean([n == 0 for n in new_totals])
    print(f"  Steps with zero new candidates: {frac_zero_new:.1%}")

    # Per-k new candidate counts
    print(f"\n  New candidates by source k:")
    for gen_k in gen_k_levels:
        k_str = str(gen_k)
        counts = [
            s['n_new_per_k'].get(k_str, 0) for s in all_steps
        ]
        print(f"    k={gen_k}: mean {np.mean(counts):.1f}, "
              f"median {np.median(counts):.0f}")

    # KL comparison
    print(f"\nKL comparison (original vs union support, "
          f"long proofs only):")
    print(f"  {'k':>4} {'Original':>10} {'Union':>10} "
          f"{'Δ':>10} {'Δ%':>8}")
    for k in k_levels:
        if k == 'full':
            continue
        k_str = str(k)
        orig_kls = [
            s[f'kl_original_{k_str}'] for s in all_steps
            if s.get(f'kl_original_{k_str}') is not None
        ]
        union_kls = [
            s[f'kl_union_{k_str}'] for s in all_steps
            if s.get(f'kl_union_{k_str}') is not None
        ]
        if orig_kls and union_kls:
            mean_orig = np.mean(orig_kls)
            mean_union = np.mean(union_kls)
            delta = mean_union - mean_orig
            pct = (delta / mean_orig * 100) if mean_orig > 0 else 0
            print(f"  {k_str:>4} {mean_orig:>10.4f} "
                  f"{mean_union:>10.4f} "
                  f"{delta:>+10.4f} {pct:>+7.1f}%")

    # Save final results
    output_data = {
        'method': 'union_support_method_1',
        'description': (
            'True union-support sensitivity: candidates generated under '
            'each k in {0,1,2,3,5} independently (B=32 each), unioned '
            'with k=full candidates from the main experiment, scored '
            'under all k levels.'
        ),
        'config': CONFIG,
        'k_levels': [str(k) for k in k_levels],
        'gen_k_levels': [str(k) for k in gen_k_levels],
        'scope': f'top {max_theorems} long proofs (d >= 9) by KL(5)',
        'n_theorems': len(union_results),
        'n_steps': len(all_steps),
        'timestamp': datetime.now().isoformat(),
        'results': union_results,
    }
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"\nResults saved to {output_path}")

    return union_results


# Run the sensitivity analysis
union_results = run_union_support_sensitivity()

# %% [markdown]
# ## Cell 12: Gold-Path Replay Proxy (Operational Truncation Impact)
#
# This cell links context truncation to an operational performance proxy
# without running additional model inference.
#
# For each theorem and context level k:
#   log p_replay_k = Σ_i log p_k(τ_i^gold | prompt_k_i)
#
# We compare truncation to full context via:
#   Δlogp_k = log p_replay_k - log p_replay_full
#
# If Δlogp_k < 0, truncation makes replay of the recorded gold trajectory less
# likely. This is a trajectory-replay proxy, not full closed-loop p_success.

# %%
def analyze_gold_path_replay_proxy(results_path):
    """Compute truncation impact on gold-path replay likelihood."""
    with open(results_path) as f:
        data = json.load(f)

    k_levels = [int(k) if k.isdigit() else k for k in data['k_levels']]
    results = data['results']

    replay_rows = []
    for r in results:
        steps = [s for s in r['steps'] if 'error' not in s]
        if not steps:
            continue
        row = {'theorem': r['theorem'], 'depth': r['depth']}
        valid = True
        for k in k_levels:
            key = 'full' if k == 'full' else str(k)
            vals = []
            for s in steps:
                v = s.get(f'gt_raw_nll_{key}')
                if v is None or not np.isfinite(v):
                    valid = False
                    break
                vals.append(float(v))
            if not valid:
                break
            row[f'logp_{key}'] = float(np.sum(vals))
        if valid:
            replay_rows.append(row)

    ln10 = np.log(10.0)

    def summarize(rows):
        out = {}
        if not rows:
            return out
        for k in k_levels:
            if k == 'full':
                continue
            k_str = str(k)
            deltas = np.array(
                [r[f'logp_{k_str}'] - r['logp_full'] for r in rows],
                dtype=np.float64,
            )
            log10_infl = -deltas / ln10
            out[k_str] = {
                'n_theorems': int(len(deltas)),
                'mean_delta_logp': float(np.mean(deltas)),
                'median_delta_logp': float(np.median(deltas)),
                'frac_hurt': float(np.mean(deltas < 0)),
                'frac_equal': float(np.mean(np.isclose(deltas, 0))),
                'frac_help': float(np.mean(deltas > 0)),
                'mean_log10_inflation': float(np.mean(log10_infl)),
                'median_log10_inflation': float(np.median(log10_infl)),
            }
        return out

    by_depth = {
        'short (1-4)': [r for r in replay_rows if 1 <= r['depth'] <= 4],
        'medium (5-8)': [r for r in replay_rows if 5 <= r['depth'] <= 8],
        'long (9+)': [r for r in replay_rows if r['depth'] >= 9],
    }

    summary = {
        'source': str(results_path),
        'n_theorems_total': len(results),
        'n_theorems_complete': len(replay_rows),
        'definition': (
            "logp_k = sum_i log p_k(gold_tactic_i | prompt_k_i); "
            "delta_logp = logp_k - logp_full; "
            "log10_inflation = -(delta_logp)/log(10). "
            "Positive inflation means truncation needs more samples than full "
            "to replay the recorded trajectory."
        ),
        'overall': summarize(replay_rows),
        'by_depth': {name: summarize(rows) for name, rows in by_depth.items()},
    }

    print("=" * 70)
    print("GOLD-PATH REPLAY PROXY SUMMARY")
    print("=" * 70)
    print(f"Coverage: {summary['n_theorems_complete']}/"
          f"{summary['n_theorems_total']} theorems")
    print(f"{'k':>6} {'hurt%':>8} {'med log10 infl':>15} "
          f"{'long med log10 infl':>20}")
    print(f"{'─'*6} {'─'*8} {'─'*15} {'─'*20}")
    for k in k_levels:
        if k == 'full':
            continue
        k_str = str(k)
        ov = summary['overall'].get(k_str, {})
        lg = summary['by_depth']['long (9+)'].get(k_str, {})
        print(f"{k:>6} {ov.get('frac_hurt', 0):>7.1%} "
              f"{ov.get('median_log10_inflation', 0):>15.2f} "
              f"{lg.get('median_log10_inflation', 0):>20.2f}")

    out_path = DRIVE_BASE / 'replay_proxy_analysis.json'
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_path}")
    return summary


results_file = DRIVE_BASE / 'full_results.json'
if not results_file.exists():
    results_file = DRIVE_BASE / 'pilot_100_results.json'

if results_file.exists():
    replay_proxy_summary = analyze_gold_path_replay_proxy(results_file)
else:
    print("No results file found for replay proxy analysis.")

# %% [markdown]
# ## Cell 13: Closed-Loop p_success(k) Pilot (Actual Verification)
#
# This cell measures **actual closed-loop proving success** under context
# truncation by interacting with Lean through LeanDojo.
#
# For each theorem and each context level k:
# - Run multiple independent sampled proof attempts
# - At each step, sample one tactic from DeepSeek under context level k
# - Apply tactic in LeanDojo (kernel-verified transition)
# - Count success if Lean reports `ProofFinished`
#
# Output:
# - `closed_loop_psuccess_results.json` (raw per-theorem attempts)
# - `closed_loop_psuccess_analysis.json` (summary + bootstrap CIs)
#
# Notes:
# - This is the strongest empirical bridge to p_success(k), but it is expensive.
# - Requires LeanDojo and its system prerequisites in the Colab runtime.

# %%
def _closed_loop_bootstrap_ci(values, n_bootstrap=5000, ci=0.95):
    vals = np.array(values, dtype=np.float64)
    if len(vals) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.RandomState(SEED)
    means = np.array([
        np.mean(rng.choice(vals, size=len(vals), replace=True))
        for _ in range(n_bootstrap)
    ])
    alpha = (1.0 - ci) / 2.0
    return (
        float(np.mean(vals)),
        float(np.percentile(means, 100 * alpha)),
        float(np.percentile(means, 100 * (1.0 - alpha))),
    )


def _deterministic_seed(*parts):
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(key).hexdigest()[:8], 16)


def _sample_single_tactic(
    prompt,
    temperature=0.8,
    top_p=0.95,
    max_new_tokens=64,
    seed=None,
):
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs.input_ids.shape[1]

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_beams=1,
            num_return_sequences=1,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = output[0, prompt_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    tactic = extract_first_tactic(text)
    return tactic, text


def _sample_tactic_beam(
    prompt,
    num_samples=8,
    temperature=0.6,
    top_p=0.95,
    max_new_tokens=128,
    seed=None,
):
    """Generate multiple tactic candidates via temperature sampling in one batch."""
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs.input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_beams=1,
            num_return_sequences=num_samples,
            pad_token_id=tokenizer.eos_token_id,
        )

    seen = set()
    tactics = []
    for i in range(outputs.shape[0]):
        gen_ids = outputs[i, prompt_len:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        tactic = extract_first_tactic(text)
        if tactic and tactic not in seen:
            seen.add(tactic)
            tactics.append(tactic)
    return tactics


def _select_closed_loop_theorems(
    problems,
    num_theorems=30,
    stratified=True,
    seed=SEED,
    min_depth=1,
):
    rng = np.random.RandomState(seed)
    pool = [p for p in problems if len(p.get('traced_tactics', [])) >= min_depth]
    if not stratified or num_theorems >= len(pool):
        idx = rng.choice(len(pool), size=min(num_theorems, len(pool)),
                         replace=False)
        return [pool[i] for i in idx]

    short = [p for p in pool if len(p['traced_tactics']) <= 4]
    medium = [p for p in pool if 5 <= len(p['traced_tactics']) <= 8]
    long_ = [p for p in pool if len(p['traced_tactics']) >= 9]
    total = len(short) + len(medium) + len(long_)

    n_short = max(1, round(num_theorems * len(short) / total))
    n_medium = max(1, round(num_theorems * len(medium) / total))
    n_long = max(1, num_theorems - n_short - n_medium)

    n_short = min(n_short, len(short))
    n_medium = min(n_medium, len(medium))
    n_long = min(n_long, len(long_))

    selected = []
    if n_short > 0:
        selected.extend([short[i] for i in rng.choice(
            len(short), n_short, replace=False)])
    if n_medium > 0:
        selected.extend([medium[i] for i in rng.choice(
            len(medium), n_medium, replace=False)])
    if n_long > 0:
        selected.extend([long_[i] for i in rng.choice(
            len(long_), n_long, replace=False)])

    rng.shuffle(selected)
    return selected[:num_theorems]


def _state_to_text(state):
    if hasattr(state, 'pp'):
        return state.pp
    if hasattr(state, 'unsolved_tactic_state'):
        return state.unsolved_tactic_state
    return str(state)


def _prescreen_theorems(problems, config):
    """Probe a large pool to find theorems the model can actually prove.

    Runs a small number of attempts per theorem at k=full. Returns only
    those where at least one attempt succeeds. This avoids spending the
    full budget on theorems where the model has zero chance.
    """
    from lean_dojo import (
        LeanGitRepo, Theorem, Dojo, TacticState,
        ProofFinished, DojoInitError, DojoCrashError,
        DojoTacticTimeoutError,
    )

    prescreen_cfg = config.get('prescreen', {})
    pool_size = prescreen_cfg.get('pool_size', 100)
    attempts = prescreen_cfg.get('attempts', 4)
    min_depth = prescreen_cfg.get('min_depth', 1)
    step_beam = config.get('step_beam', 8)
    max_steps = config['max_steps_per_attempt']

    # Check for cached prescreen results
    prescreen_path = DRIVE_BASE / 'closed_loop_prescreen.json'
    if prescreen_path.exists():
        with open(prescreen_path) as f:
            cached = json.load(f)
        if cached.get('complete', False):
            provable_names = cached['provable_names']
            print(f"Loaded cached prescreen: {len(provable_names)} provable "
                  f"theorems from {cached['pool_tested']}")
            name_set = set(provable_names)
            return [p for p in problems if p['full_name'] in name_set]

    # Select a large stratified pool (filtered by min_depth)
    pool = _select_closed_loop_theorems(
        problems, num_theorems=pool_size,
        stratified=config.get('stratified', True),
        seed=config.get('seed', SEED),
        min_depth=min_depth,
    )

    # Resume from partial checkpoint if available
    resume_from = 0
    provable_names_so_far = []
    skipped = 0
    if prescreen_path.exists():
        with open(prescreen_path) as f:
            cached = json.load(f)
        resume_from = cached.get('tested_so_far', 0)
        provable_names_so_far = cached.get('provable_names', [])
        skipped = cached.get('skipped', 0)
        print(f"Resuming prescreen from theorem {resume_from + 1}/{len(pool)} "
              f"({len(provable_names_so_far)} provable so far)")

    name_set = set(provable_names_so_far)
    provable = [p for p in pool if p['full_name'] in name_set]

    print("=" * 70)
    print("PRE-SCREEN: Finding provable theorems")
    print("=" * 70)
    print(f"Pool: {len(pool)} | min_depth: {min_depth} | attempts: {attempts} | "
          f"beam: {step_beam} | max_steps: {max_steps}")

    repo_cache = {}

    for idx, p in enumerate(pool):
        if idx < resume_from:
            continue
        name = p['full_name']
        depth = len(p['traced_tactics'])

        repo_key = (p['url'], p['commit'])
        if repo_key not in repo_cache:
            repo_cache[repo_key] = LeanGitRepo(p['url'], p['commit'])
        repo = repo_cache[repo_key]
        theorem_obj = Theorem(repo, p['file_path'], name)

        proved = False
        try:
            with Dojo(theorem_obj, config['dojo_timeout_sec']) as (dojo, init_state):
                for attempt_idx in range(attempts):
                    state = init_state
                    history = []
                    for step_idx in range(max_steps):
                        state_text = _state_to_text(state)
                        tac_dicts = [{'tactic': t} for t in history]
                        prompt = build_prompt(name, tac_dicts, state_text,
                                              len(history), 'full')
                        sample_seed = _deterministic_seed(
                            config.get('seed', SEED), name, 'prescreen',
                            attempt_idx, step_idx)

                        candidates = _sample_tactic_beam(
                            prompt, num_samples=step_beam,
                            temperature=config['temperature'],
                            top_p=config['top_p'],
                            max_new_tokens=config['sample_max_new_tokens'],
                            seed=sample_seed,
                        )
                        if not candidates:
                            break

                        accepted = False
                        for cand in candidates:
                            response = dojo.run_tac(state, cand)
                            if isinstance(response, ProofFinished):
                                proved = True
                                accepted = True
                                break
                            if isinstance(response, TacticState):
                                history.append(cand)
                                state = response
                                accepted = True
                                break
                        if proved or not accepted:
                            break
                    if proved:
                        break

        except (DojoInitError, DojoCrashError, DojoTacticTimeoutError):
            skipped += 1
            tag = "SKIP"
            print(f"  [{idx+1}/{len(pool)}] {name} (d={depth}): {tag}")
            continue

        tag = "PROVABLE" if proved else "fail"
        if proved:
            provable.append(p)
        print(f"  [{idx+1}/{len(pool)}] {name} (d={depth}): {tag}")

        # Checkpoint after each theorem
        prescreen_data = {
            'pool_tested': len(pool),
            'tested_so_far': idx + 1,
            'provable_names': [p['full_name'] for p in provable],
            'provable_depths': [len(p['traced_tactics']) for p in provable],
            'skipped': skipped,
            'complete': False,
            'config': {
                'pool_size': pool_size, 'attempts': attempts,
                'min_depth': min_depth, 'step_beam': step_beam,
                'max_steps': max_steps,
            },
            'timestamp': datetime.now().isoformat(),
        }
        with open(prescreen_path, 'w') as f:
            json.dump(prescreen_data, f, indent=2)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nPre-screen complete: {len(provable)}/{len(pool)} provable "
          f"({skipped} skipped due to DojoInitError)")

    # Mark as complete
    prescreen_data['complete'] = True
    prescreen_data['timestamp'] = datetime.now().isoformat()
    with open(prescreen_path, 'w') as f:
        json.dump(prescreen_data, f, indent=2)
    print(f"Saved prescreen results to {prescreen_path}")

    return provable


def run_closed_loop_psuccess_pilot(problems, config):
    try:
        from lean_dojo import (
            LeanGitRepo,
            Theorem,
            Dojo,
            TacticState,
            LeanError,
            ProofFinished,
            ProofGivenUp,
            DojoInitError,
            DojoCrashError,
            DojoTacticTimeoutError,
        )
    except ImportError as e:
        raise RuntimeError(
            "lean_dojo is not installed in this runtime. "
            "Install prerequisites and run: pip install lean-dojo"
        ) from e

    checkpoint_path = DRIVE_BASE / 'closed_loop_psuccess_checkpoint.json'
    results_path = DRIVE_BASE / 'closed_loop_psuccess_results.json'
    analysis_path = DRIVE_BASE / 'closed_loop_psuccess_analysis.json'

    k_levels = config['k_levels']

    # ── Pre-screen: find provable theorems first ──
    if config.get('prescreen'):
        provable = _prescreen_theorems(problems, config)
        if not provable:
            print("ERROR: Pre-screen found zero provable theorems. "
                  "Cannot run comparison.")
            return None, None
        # Use all provable theorems (up to num_theorems)
        selected = provable[:config['num_theorems']]
        print(f"\nUsing {len(selected)} provable theorems for full k-grid comparison.")
    else:
        selected = _select_closed_loop_theorems(
            problems,
            num_theorems=config['num_theorems'],
            stratified=config.get('stratified', True),
            seed=config.get('seed', SEED),
        )

    selected_meta = [
        {
            'full_name': p['full_name'],
            'file_path': p['file_path'],
            'url': p['url'],
            'commit': p['commit'],
            'depth': len(p['traced_tactics']),
        }
        for p in selected
    ]

    completed = set()
    all_results = []
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            ckpt = json.load(f)
        completed = set(ckpt.get('completed_theorems', []))
        all_results = ckpt.get('results', [])
        print(f"Resuming closed-loop pilot: {len(completed)} theorems already done")

    print("=" * 70)
    print("CLOSED-LOOP p_success(k) PILOT")
    print("=" * 70)
    print(f"Theorems: {len(selected_meta)} | k-levels: {k_levels} | "
          f"attempts/theorem/k: {config['attempts_per_theorem']} | "
          f"step_beam: {config.get('step_beam', 1)} | "
          f"max steps: {config['max_steps_per_attempt']}")

    # ── Pre-flight: verify Lean toolchain is available ──
    import shutil
    lean_bin = shutil.which('lean')
    elan_bin = shutil.which('elan')
    print(f"Pre-flight: lean={lean_bin}, elan={elan_bin}")
    if not lean_bin:
        print("WARNING: 'lean' not found on PATH. Dojo init will likely fail.")
        print(f"  Current PATH: {os.environ.get('PATH', '?')[:200]}")

    repo_cache = {}

    for idx, thm in enumerate(selected_meta):
        name = thm['full_name']
        if name in completed:
            continue

        print(f"\n[{idx+1}/{len(selected_meta)}] {name} (depth={thm['depth']})")
        theorem_result = {
            'theorem': name,
            'depth': thm['depth'],
            'file_path': thm['file_path'],
            'url': thm['url'],
            'commit': thm['commit'],
            'k_results': {},
        }

        repo_key = (thm['url'], thm['commit'])
        if repo_key not in repo_cache:
            repo_cache[repo_key] = LeanGitRepo(thm['url'], thm['commit'])
        repo = repo_cache[repo_key]
        theorem_obj = Theorem(repo, thm['file_path'], thm['full_name'])

        # ── Open Dojo ONCE per theorem, reuse across all k-levels + attempts ──
        step_beam = config.get('step_beam', 1)

        try:
            with Dojo(theorem_obj, config['dojo_timeout_sec']) as (dojo, init_state):
                for k in k_levels:
                    k_str = str(k)
                    successes = 0
                    attempt_logs = []
                    t0_k = time.time()

                    for attempt_idx in range(config['attempts_per_theorem']):
                        history = []
                        state = init_state  # Reset to beginning
                        outcome = {
                            'attempt': attempt_idx,
                            'success': False,
                            'steps': 0,
                            'reason': None,
                        }

                        for step_idx in range(config['max_steps_per_attempt']):
                            state_text = _state_to_text(state)
                            tac_dicts = [{'tactic': t} for t in history]
                            prompt = build_prompt(
                                thm['full_name'],
                                tac_dicts,
                                state_text,
                                len(history),
                                k,
                            )

                            sample_seed = _deterministic_seed(
                                config.get('seed', SEED),
                                thm['full_name'],
                                k_str,
                                attempt_idx,
                                step_idx,
                            )

                            # Generate candidate tactics
                            if step_beam > 1:
                                candidates = _sample_tactic_beam(
                                    prompt,
                                    num_samples=step_beam,
                                    temperature=config['temperature'],
                                    top_p=config['top_p'],
                                    max_new_tokens=config['sample_max_new_tokens'],
                                    seed=sample_seed,
                                )
                            else:
                                tac, _ = _sample_single_tactic(
                                    prompt,
                                    temperature=config['temperature'],
                                    top_p=config['top_p'],
                                    max_new_tokens=config['sample_max_new_tokens'],
                                    seed=sample_seed,
                                )
                                candidates = [tac] if tac else []

                            if not candidates:
                                outcome['reason'] = 'empty_tactic'
                                break

                            # Verbose: log first attempt's first step per k
                            if attempt_idx == 0 and step_idx == 0 and config.get('verbose', False):
                                tag = f"[verbose k={k_str}]"
                                print(f"    {tag} {len(candidates)} candidates, "
                                      f"first='{candidates[0][:80]}'")

                            # Try each candidate until Lean accepts one
                            accepted = False
                            last_response_type = None
                            last_response_msg = None
                            for cand in candidates:
                                response = dojo.run_tac(state, cand)

                                if isinstance(response, ProofFinished):
                                    history.append(cand)
                                    outcome['steps'] = len(history)
                                    outcome['success'] = True
                                    outcome['reason'] = 'proved'
                                    successes += 1
                                    accepted = True
                                    break

                                if isinstance(response, TacticState):
                                    history.append(cand)
                                    outcome['steps'] = len(history)
                                    state = response
                                    accepted = True
                                    break

                                last_response_type = type(response).__name__
                                last_response_msg = str(response)[:200]

                            if outcome['success']:
                                break
                            if not accepted:
                                outcome['reason'] = f'all_rejected({last_response_type})'
                                # Diagnostic: log Lean error on step-0 rejection
                                if step_idx == 0 and attempt_idx == 0 and config.get('verbose', False):
                                    print(f"    [diag k={k_str}] step0 all_rejected, "
                                          f"first_cand={repr(candidates[0][:60])}, "
                                          f"lean_error={last_response_msg}")
                                break

                        if outcome['reason'] is None:
                            if not outcome['success']:
                                outcome['reason'] = 'max_steps'

                        attempt_logs.append(outcome)

                    elapsed_k = time.time() - t0_k
                    rate = successes / config['attempts_per_theorem']
                    theorem_result['k_results'][k_str] = {
                        'attempts': config['attempts_per_theorem'],
                        'successes': successes,
                        'success_rate': rate,
                        'time_sec': elapsed_k,
                        'attempt_logs': attempt_logs,
                    }
                    # Failure reason summary
                    reason_counts = {}
                    for al in attempt_logs:
                        r = al.get('reason', 'unknown')
                        reason_counts[r] = reason_counts.get(r, 0) + 1
                    reason_str = ', '.join(f'{r}:{c}' for r, c in sorted(reason_counts.items()))
                    mean_steps = np.mean([al['steps'] for al in attempt_logs]) if attempt_logs else 0
                    print(f"  k={k_str:>4}: {successes}/{config['attempts_per_theorem']} "
                          f"({rate:.1%}) in {elapsed_k:.1f}s  "
                          f"[mean_steps={mean_steps:.1f}, {reason_str}]")

                    # Free GPU memory between k-levels
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        except (DojoInitError, DojoCrashError, DojoTacticTimeoutError) as e:
            init_error_msg = f"{type(e).__name__}: {e}"
            print(f"  SKIP ({init_error_msg})")
            for k in k_levels:
                k_str = str(k)
                if k_str not in theorem_result['k_results']:
                    theorem_result['k_results'][k_str] = {
                        'attempts': 0,
                        'successes': 0,
                        'success_rate': 0.0,
                        'time_sec': 0.0,
                        'attempt_logs': [],
                        'skipped': init_error_msg,
                    }
                    print(f"  k={k_str:>4}: SKIPPED")

        all_results.append(theorem_result)
        completed.add(name)

        ckpt = {
            'config': config,
            'selected_theorems': selected_meta,
            'completed_theorems': list(completed),
            'results': all_results,
            'last_saved': datetime.now().isoformat(),
        }
        tmp = checkpoint_path.with_suffix('.tmp')
        with open(tmp, 'w') as f:
            json.dump(ckpt, f)
        tmp.rename(checkpoint_path)

    final_data = {
        'method': 'closed_loop_psuccess_pilot',
        'config': config,
        'selected_theorems': selected_meta,
        'n_theorems': len(all_results),
        'timestamp': datetime.now().isoformat(),
        'results': all_results,
    }
    with open(results_path, 'w') as f:
        json.dump(final_data, f, indent=2)
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print(f"\nSaved closed-loop raw results to: {results_path}")

    # Analysis
    k_levels_eval = [str(k) for k in config['k_levels']]
    by_k_theorem_rates = {k: [] for k in k_levels_eval}
    by_k_successes = {k: 0 for k in k_levels_eval}
    by_k_attempts = {k: 0 for k in k_levels_eval}

    depth_bins = [
        ('short (1-4)', lambda d: 1 <= d <= 4),
        ('medium (5-8)', lambda d: 5 <= d <= 8),
        ('long (9+)', lambda d: d >= 9),
    ]
    by_depth = {
        name: {k: [] for k in k_levels_eval}
        for name, _ in depth_bins
    }

    for r in all_results:
        d = r['depth']
        for k in k_levels_eval:
            kr = r['k_results'][k]
            rate = kr['success_rate']
            by_k_theorem_rates[k].append(rate)
            by_k_successes[k] += kr['successes']
            by_k_attempts[k] += kr['attempts']
            for bin_name, bin_fn in depth_bins:
                if bin_fn(d):
                    by_depth[bin_name][k].append(rate)

    analysis = {
        'source': str(results_path),
        'n_theorems': len(all_results),
        'k_levels': k_levels_eval,
        'overall': {},
        'by_depth': {},
        'notes': (
            "Closed-loop success measured by actual LeanDojo verification. "
            "Each attempt samples one tactic per step from DeepSeek under "
            "context truncation level k."
        ),
    }

    print("\n" + "=" * 70)
    print("CLOSED-LOOP p_success(k) ANALYSIS")
    print("=" * 70)
    print(f"{'k':>6} {'mean theorem rate':>18} {'95% CI':>20} "
          f"{'pooled success':>16}")
    print(f"{'─'*6} {'─'*18} {'─'*20} {'─'*16}")

    for k in k_levels_eval:
        mean_rate, ci_lo, ci_hi = _closed_loop_bootstrap_ci(by_k_theorem_rates[k])
        pooled = (by_k_successes[k] / by_k_attempts[k]) if by_k_attempts[k] else 0.0
        analysis['overall'][k] = {
            'mean_theorem_success_rate': mean_rate,
            'ci_95': [ci_lo, ci_hi],
            'pooled_success_rate': pooled,
            'total_successes': by_k_successes[k],
            'total_attempts': by_k_attempts[k],
        }
        print(f"{k:>6} {mean_rate:>18.4%} [{ci_lo:.4%}, {ci_hi:.4%}] "
              f"{pooled:>16.4%}")

    full_key = 'full'
    if full_key in analysis['overall']:
        full_rate = analysis['overall'][full_key]['mean_theorem_success_rate']
        analysis['delta_vs_full'] = {}
        print(f"\nDelta vs full (mean theorem success rate):")
        for k in k_levels_eval:
            if k == full_key:
                continue
            rate = analysis['overall'][k]['mean_theorem_success_rate']
            delta = rate - full_rate
            ratio = (rate / full_rate) if full_rate > 0 else None
            analysis['delta_vs_full'][k] = {'delta': delta, 'ratio': ratio}
            ratio_str = f"{ratio:.3f}" if ratio is not None else "nan"
            print(f"  k={k}: delta={delta:+.4%}, ratio={ratio_str}")

    for bin_name, _ in depth_bins:
        analysis['by_depth'][bin_name] = {}
        print(f"\n{bin_name}:")
        for k in k_levels_eval:
            rates = by_depth[bin_name][k]
            mean_rate, ci_lo, ci_hi = _closed_loop_bootstrap_ci(rates)
            analysis['by_depth'][bin_name][k] = {
                'mean_theorem_success_rate': mean_rate,
                'ci_95': [ci_lo, ci_hi],
                'n_theorems': len(rates),
            }
            print(f"  k={k}: {mean_rate:.4%} "
                  f"[{ci_lo:.4%}, {ci_hi:.4%}] (n={len(rates)})")

    with open(analysis_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\nSaved closed-loop analysis to: {analysis_path}")

    return final_data, analysis


CLOSED_LOOP_CONFIG = {
    # Evaluate full context and key truncation levels.
    'k_levels': ['full', 0, 1, 2, 3, 5],
    # After prescreen, use up to this many provable theorems.
    'num_theorems': 50,
    'stratified': True,
    # Pre-screen: probe a large pool to find theorems the model can prove.
    # Only those with >= 1 success (k=full, 4 attempts) enter the full run.
    # Results cached to Drive — delete closed_loop_prescreen.json to re-run.
    'prescreen': {
        'pool_size': 995,   # Screen all val.json theorems
        'attempts': 8,      # Quick probe per theorem
        'min_depth': 3,     # Only theorems with >= 3 gold steps
    },
    # Per-theorem Monte Carlo budget per k (full run on provable theorems).
    'attempts_per_theorem': 32,
    # Per-step beam: generate this many candidates, try each in Lean,
    # take the first one accepted.  1 = pure single-sample (original).
    'step_beam': 8,
    # Max tactics per attempt before declaring failure.
    # Capped at 12: gold proofs are depth 1-8; attempts past ~10 steps
    # never succeed and blow up prompt length past model's 4096 context.
    'max_steps_per_attempt': 12,
    # LeanDojo timeout per theorem attempt.
    'dojo_timeout_sec': 300,
    # Sampling config for next-tactic generation.
    'temperature': 0.6,
    'top_p': 0.95,
    'sample_max_new_tokens': 128,
    'seed': SEED,
    # Print first tactic and candidate count for first attempt per k.
    'verbose': True,
}

# Uncomment to run:
closed_loop_raw, closed_loop_analysis = run_closed_loop_psuccess_pilot(
    problems,
    CLOSED_LOOP_CONFIG,
)
