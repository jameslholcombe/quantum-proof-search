"""
Phase 2: Smoke Test for Markov Order Experiment

Tests the ReProver tactic generator on 20 val-split problems to verify:
1. Model generates reasonable tactics from proof states
2. Beam search produces scored candidate distributions
3. Top-1 tactic matches actual proof tactic at a reasonable rate
4. Distribution normalization and basic divergence metrics work

This script documents everything for later inclusion in the paper.
"""

import json
import math
import time
import torch
import numpy as np
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ─── Configuration ───────────────────────────────────────────────────────

MODEL_NAME = "kaiyuy/leandojo-lean4-tacgen-byt5-small"
DATA_PATH = "../ReProver/data/leandojo_benchmark_4/random/val.json"
NUM_PROBLEMS = 20         # Number of theorems to test
NUM_BEAMS = 64            # Beam search width (matches ReProver default)
MAX_INP_SEQ_LEN = 2048    # Encoder input length limit
MAX_OUP_SEQ_LEN = 512     # Decoder output length limit
LENGTH_PENALTY = 0.0      # Length penalty for beam search
EPSILON_FLOOR = 1e-20     # Floor for log probability (per methodology)

# Device selection: use MPS (Apple Silicon GPU) if available
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model():
    """Load the ReProver state-only tactic generator."""
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    model = model.to(DEVICE)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Device: {DEVICE}")
    return tokenizer, model


def generate_tactics(tokenizer, model, state, num_beams=NUM_BEAMS):
    """
    Generate tactic candidates with scores via beam search.

    Returns list of (tactic_string, log_probability) tuples,
    sorted by descending log probability.
    """
    tokenized = tokenizer(
        state,
        max_length=MAX_INP_SEQ_LEN,
        truncation=True,
        return_tensors="pt",
    )

    input_ids = tokenized.input_ids.to(DEVICE)
    attention_mask = tokenized.attention_mask.to(DEVICE)

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=MAX_OUP_SEQ_LEN,
            num_beams=num_beams,
            length_penalty=LENGTH_PENALTY,
            do_sample=False,
            num_return_sequences=num_beams,
            early_stopping=False,
            output_scores=True,
            return_dict_in_generate=True,
        )

    # Decode tactics and extract scores
    raw_texts = tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
    raw_scores = output.sequences_scores.tolist()

    # Deduplicate (keep first occurrence = highest score)
    seen = set()
    tactics = []
    for text, score in zip(raw_texts, raw_scores):
        # Remove premise markers (as ReProver does)
        text = text.replace("<a>", "").replace("</a>", "")
        if text not in seen:
            seen.add(text)
            tactics.append((text, score))

    return tactics


def log_softmax_scores(raw_scores):
    """
    Convert raw beam search log-scores to a proper probability distribution.

    The beam search scores are log-probabilities (sum of token log-probs).
    We renormalize over the candidate set to get a finite effective policy.
    """
    scores = np.array(raw_scores)
    # Log-softmax for numerical stability
    max_score = np.max(scores)
    log_probs = scores - max_score - np.log(np.sum(np.exp(scores - max_score)))
    return log_probs


def select_problems(data, num_problems=NUM_PROBLEMS, min_depth=2, max_depth=20):
    """
    Select problems with varying proof depths for the smoke test.
    Filters for theorems that have at least min_depth traced tactics.
    """
    candidates = [
        thm for thm in data
        if min_depth <= len(thm['traced_tactics']) <= max_depth
    ]

    # Sort by depth to get a diverse sample
    candidates.sort(key=lambda t: len(t['traced_tactics']))

    # Sample evenly across depth range
    if len(candidates) <= num_problems:
        return candidates

    step = len(candidates) / num_problems
    selected = [candidates[int(i * step)] for i in range(num_problems)]
    return selected


def main():
    print("=" * 70)
    print("PHASE 2: SMOKE TEST — ReProver Tactic Generator")
    print("=" * 70)
    print()

    # Load data
    print(f"Loading data from {DATA_PATH}")
    data = json.load(open(DATA_PATH))
    print(f"  Total theorems: {len(data)}")

    # Select problems
    problems = select_problems(data)
    print(f"  Selected {len(problems)} problems (depth range: "
          f"{min(len(t['traced_tactics']) for t in problems)}-"
          f"{max(len(t['traced_tactics']) for t in problems)})")
    print()

    # Load model
    tokenizer, model = load_model()
    print()

    # ─── Run smoke test ─────────────────────────────────────────────────

    results = []
    top1_matches = 0
    top5_matches = 0
    topB_matches = 0
    total_steps = 0

    all_residual_masses = []
    all_num_candidates = []

    print("Running inference on selected problems...")
    print("-" * 70)

    for prob_idx, thm in enumerate(problems):
        thm_name = thm['full_name']
        tactics = thm['traced_tactics']
        depth = len(tactics)

        print(f"\n[{prob_idx+1}/{len(problems)}] {thm_name} (depth={depth})")

        prob_result = {
            'theorem': thm_name,
            'depth': depth,
            'steps': [],
        }

        for step_idx, tac in enumerate(tactics):
            state = tac['state_before']
            ground_truth = tac['tactic']

            t0 = time.time()
            candidates = generate_tactics(tokenizer, model, state)
            elapsed = time.time() - t0

            # Extract scores and compute distribution
            tactic_texts = [c[0] for c in candidates]
            raw_scores = [c[1] for c in candidates]
            log_probs = log_softmax_scores(raw_scores)
            probs = np.exp(log_probs)

            # Check ground truth match
            gt_match_rank = None
            for rank, text in enumerate(tactic_texts):
                if text == ground_truth:
                    gt_match_rank = rank
                    break

            total_steps += 1
            if gt_match_rank == 0:
                top1_matches += 1
            if gt_match_rank is not None and gt_match_rank < 5:
                top5_matches += 1
            if gt_match_rank is not None:
                topB_matches += 1

            # Compute residual mass (probability mass outside top-B)
            residual_mass = 1.0 - np.sum(probs)  # Should be ~0 after renorm
            all_residual_masses.append(abs(residual_mass))
            all_num_candidates.append(len(candidates))

            step_result = {
                'step': step_idx,
                'ground_truth': ground_truth,
                'gt_rank': gt_match_rank,
                'num_candidates': len(candidates),
                'top5_tactics': tactic_texts[:5],
                'top5_probs': probs[:5].tolist(),
                'max_prob': float(probs[0]),
                'entropy': float(-np.sum(probs * log_probs)),
                'time_sec': elapsed,
            }
            prob_result['steps'].append(step_result)

            gt_str = f"rank={gt_match_rank}" if gt_match_rank is not None else "NOT IN TOP-B"
            print(f"  Step {step_idx}: {len(candidates)} candidates, "
                  f"top1='{tactic_texts[0][:40]}', "
                  f"gt={gt_str}, "
                  f"H={step_result['entropy']:.2f} nats, "
                  f"{elapsed:.1f}s")

        results.append(prob_result)

    # ─── Summary statistics ─────────────────────────────────────────────

    print()
    print("=" * 70)
    print("SMOKE TEST SUMMARY")
    print("=" * 70)

    print(f"\nProblems tested: {len(problems)}")
    print(f"Total proof steps: {total_steps}")
    print(f"Top-1 accuracy: {top1_matches}/{total_steps} = {top1_matches/total_steps:.1%}")
    print(f"Top-5 accuracy: {top5_matches}/{total_steps} = {top5_matches/total_steps:.1%}")
    print(f"Top-{NUM_BEAMS} accuracy: {topB_matches}/{total_steps} = {topB_matches/total_steps:.1%}")

    print(f"\nCandidate set statistics:")
    print(f"  Mean candidates per step: {np.mean(all_num_candidates):.1f}")
    print(f"  Min candidates: {min(all_num_candidates)}")
    print(f"  Max candidates: {max(all_num_candidates)}")

    # Collect all entropies
    all_entropies = [s['entropy'] for r in results for s in r['steps']]
    all_max_probs = [s['max_prob'] for r in results for s in r['steps']]
    all_times = [s['time_sec'] for r in results for s in r['steps']]

    print(f"\nDistribution statistics:")
    print(f"  Mean entropy: {np.mean(all_entropies):.3f} nats")
    print(f"  Median entropy: {np.median(all_entropies):.3f} nats")
    print(f"  Mean top-1 probability: {np.mean(all_max_probs):.3f}")
    print(f"  Mean residual mass (should be ~0): {np.mean(all_residual_masses):.2e}")

    print(f"\nTiming:")
    print(f"  Mean per-step: {np.mean(all_times):.2f}s")
    print(f"  Total: {sum(all_times):.1f}s")

    # ─── Sanity checks ──────────────────────────────────────────────────

    print()
    print("SANITY CHECKS:")
    passed = 0
    total_checks = 0

    # Check 1: Distributions sum to ~1
    total_checks += 1
    if np.mean(all_residual_masses) < 1e-6:
        print(f"  [PASS] Distributions sum to ~1 (mean residual: {np.mean(all_residual_masses):.2e})")
        passed += 1
    else:
        print(f"  [FAIL] Distributions don't sum to 1 (mean residual: {np.mean(all_residual_masses):.2e})")

    # Check 2: Entropies are non-negative
    total_checks += 1
    if all(e >= -1e-10 for e in all_entropies):
        print(f"  [PASS] All entropies non-negative (min: {min(all_entropies):.6f})")
        passed += 1
    else:
        print(f"  [FAIL] Negative entropy found (min: {min(all_entropies):.6f})")

    # Check 3: Top-1 accuracy is reasonable (>10% for a trained model)
    total_checks += 1
    top1_rate = top1_matches / total_steps
    if top1_rate > 0.10:
        print(f"  [PASS] Top-1 accuracy reasonable ({top1_rate:.1%})")
        passed += 1
    else:
        print(f"  [WARN] Top-1 accuracy low ({top1_rate:.1%}) — may be expected for hard problems")

    # Check 4: At least some candidates per step
    total_checks += 1
    if min(all_num_candidates) >= 2:
        print(f"  [PASS] All steps have ≥2 candidates (min: {min(all_num_candidates)})")
        passed += 1
    else:
        print(f"  [WARN] Some steps have <2 candidates (min: {min(all_num_candidates)})")

    # Check 5: No NaN/Inf in scores
    total_checks += 1
    has_bad = any(math.isnan(e) or math.isinf(e) for e in all_entropies)
    if not has_bad:
        print(f"  [PASS] No NaN/Inf in computed statistics")
        passed += 1
    else:
        print(f"  [FAIL] NaN or Inf found in statistics")

    print(f"\n  Result: {passed}/{total_checks} checks passed")

    # ─── Save detailed results ──────────────────────────────────────────

    output = {
        'config': {
            'model': MODEL_NAME,
            'num_beams': NUM_BEAMS,
            'max_inp_seq_len': MAX_INP_SEQ_LEN,
            'max_oup_seq_len': MAX_OUP_SEQ_LEN,
            'length_penalty': LENGTH_PENALTY,
            'num_problems': len(problems),
            'data_path': DATA_PATH,
            'device': DEVICE,
        },
        'summary': {
            'total_steps': total_steps,
            'top1_accuracy': top1_matches / total_steps,
            'top5_accuracy': top5_matches / total_steps,
            'topB_accuracy': topB_matches / total_steps,
            'mean_entropy': float(np.mean(all_entropies)),
            'median_entropy': float(np.median(all_entropies)),
            'mean_top1_prob': float(np.mean(all_max_probs)),
            'mean_candidates': float(np.mean(all_num_candidates)),
            'mean_time_per_step': float(np.mean(all_times)),
            'total_time': float(sum(all_times)),
            'sanity_checks_passed': f"{passed}/{total_checks}",
        },
        'results': results,
    }

    output_path = 'smoke_test_results.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nDetailed results saved to {output_path}")


if __name__ == "__main__":
    main()
