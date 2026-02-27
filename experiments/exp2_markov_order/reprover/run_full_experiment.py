"""
Phase 3: Full Experiment — State-Only Distribution Collection

Runs the ReProver state-only tactic generator on all val-split problems
with 64-beam search, collecting full tactic distributions for every proof step.

Features:
- Checkpointing: saves progress after each theorem, resumes from last checkpoint
- Structured output: per-step distributions saved in JSON for later analysis
- Logging: writes to both console and log file
- Timing: estimates remaining time based on running average

Usage:
    python run_full_experiment.py                    # Run full val split
    python run_full_experiment.py --max-problems 50  # Run first 50 problems
    python run_full_experiment.py --resume            # Resume from checkpoint
    python run_full_experiment.py --num-beams 32      # Use 32 beams (faster)
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ─── Configuration ───────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    'model_name': 'kaiyuy/leandojo-lean4-tacgen-byt5-small',
    'data_path': '../ReProver/data/leandojo_benchmark_4/random/val.json',
    'num_beams': 64,
    'max_inp_seq_len': 2048,
    'max_oup_seq_len': 512,
    'length_penalty': 0.0,
    'epsilon_floor': 1e-20,
    'min_depth': 1,          # Include all theorems with at least 1 tactic
}

OUTPUT_DIR = Path('results')
CHECKPOINT_FILE = OUTPUT_DIR / 'checkpoint.json'
RESULTS_FILE = OUTPUT_DIR / 'full_experiment_results.json'
LOG_FILE = OUTPUT_DIR / 'experiment.log'


# ─── Logging setup ───────────────────────────────────────────────────────

def setup_logging():
    """Configure logging to both file and console."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    logger = logging.getLogger('experiment')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # File handler (detailed)
    fh = logging.FileHandler(LOG_FILE, mode='a')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)-7s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    logger.addHandler(fh)

    # Console handler (concise)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(ch)

    return logger


# ─── Model ────────────────────────────────────────────────────────────────

def load_model(model_name, device):
    """Load the ReProver state-only tactic generator."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters())
    return tokenizer, model, param_count


def generate_tactics(tokenizer, model, state, config, device):
    """
    Generate tactic candidates with scores via beam search.

    Returns list of (tactic_string, raw_log_probability) tuples,
    sorted by descending log probability.
    """
    tokenized = tokenizer(
        state,
        max_length=config['max_inp_seq_len'],
        truncation=True,
        return_tensors="pt",
    )

    input_ids = tokenized.input_ids.to(device)
    attention_mask = tokenized.attention_mask.to(device)
    input_len = input_ids.shape[1]

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=config['max_oup_seq_len'],
            num_beams=config['num_beams'],
            length_penalty=config['length_penalty'],
            do_sample=False,
            num_return_sequences=config['num_beams'],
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
        text = text.replace("<a>", "").replace("</a>", "")
        if text not in seen:
            seen.add(text)
            tactics.append((text, score))

    return tactics, input_len


def compute_distribution(raw_scores, epsilon_floor):
    """
    Convert raw beam search log-scores to a proper probability distribution.

    Returns (log_probs, probs) as numpy arrays.
    """
    scores = np.array(raw_scores)
    # Log-softmax for numerical stability
    max_score = np.max(scores)
    log_probs = scores - max_score - np.log(np.sum(np.exp(scores - max_score)))
    probs = np.exp(log_probs)
    return log_probs, probs


def compute_step_metrics(tactic_texts, log_probs, probs, ground_truth):
    """Compute all pre-registered metrics for a single proof step."""
    # Entropy
    entropy = float(-np.sum(probs * log_probs))

    # Ground truth match
    gt_rank = None
    gt_log_prob = None
    for rank, text in enumerate(tactic_texts):
        if text == ground_truth:
            gt_rank = rank
            gt_log_prob = float(log_probs[rank])
            break

    # Residual mass (should be ~0 after renormalization)
    residual_mass = abs(1.0 - np.sum(probs))

    return {
        'entropy': entropy,
        'gt_rank': gt_rank,
        'gt_log_prob': gt_log_prob,
        'max_prob': float(probs[0]),
        'residual_mass': residual_mass,
        'num_candidates': len(tactic_texts),
    }


# ─── Checkpoint management ────────────────────────────────────────────────

def load_checkpoint():
    """Load checkpoint if it exists. Returns (completed_theorems, results)."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            ckpt = json.load(f)
        return set(ckpt.get('completed_theorems', [])), ckpt.get('results', [])
    return set(), []


def save_checkpoint(completed_theorems, results, config):
    """Save current progress to checkpoint file."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    ckpt = {
        'completed_theorems': list(completed_theorems),
        'config': config,
        'last_saved': datetime.now().isoformat(),
        'num_completed': len(completed_theorems),
        'results': results,
    }
    # Write to temp file first, then rename (atomic)
    tmp = CHECKPOINT_FILE.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        json.dump(ckpt, f, indent=2)
    tmp.rename(CHECKPOINT_FILE)


# ─── Main experiment ──────────────────────────────────────────────────────

def run_experiment(args):
    logger = setup_logging()

    logger.info("=" * 70)
    logger.info("PHASE 3: FULL EXPERIMENT — State-Only Distribution Collection")
    logger.info("=" * 70)
    logger.info(f"Started: {datetime.now().isoformat()}")

    # Device selection
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # Config
    config = DEFAULT_CONFIG.copy()
    if args.num_beams:
        config['num_beams'] = args.num_beams
    logger.info(f"Config: beams={config['num_beams']}, "
                f"max_inp={config['max_inp_seq_len']}, "
                f"max_oup={config['max_oup_seq_len']}")

    # Load data
    logger.info(f"Loading data from {config['data_path']}")
    with open(config['data_path']) as f:
        data = json.load(f)

    # Filter to theorems with tactics
    problems = [
        thm for thm in data
        if len(thm.get('traced_tactics', [])) >= config['min_depth']
    ]
    logger.info(f"Total theorems: {len(data)}")
    logger.info(f"Theorems with tactics: {len(problems)}")

    # Limit if requested
    if args.max_problems:
        problems = problems[:args.max_problems]
        logger.info(f"Limited to first {args.max_problems} problems")

    total_steps = sum(len(t['traced_tactics']) for t in problems)
    logger.info(f"Total proof steps to process: {total_steps}")

    # Load checkpoint
    completed_theorems, results = load_checkpoint()
    if completed_theorems:
        logger.info(f"Resuming from checkpoint: {len(completed_theorems)} theorems already done")
    else:
        logger.info("Starting fresh (no checkpoint found)")

    # Load model
    logger.info(f"Loading model: {config['model_name']}")
    tokenizer, model, param_count = load_model(config['model_name'], device)
    logger.info(f"  Parameters: {param_count:,}")
    logger.info(f"  Device: {device}")

    # ─── Run experiment ──────────────────────────────────────────────────

    step_times = []
    steps_done = sum(len(r['steps']) for r in results)
    steps_remaining = total_steps - steps_done

    logger.info(f"\nProcessing {len(problems)} theorems ({total_steps} steps)...")
    logger.info("-" * 70)

    for prob_idx, thm in enumerate(problems):
        thm_name = thm['full_name']
        tactics = thm['traced_tactics']
        depth = len(tactics)

        # Skip if already completed
        if thm_name in completed_theorems:
            continue

        logger.info(f"\n[{prob_idx+1}/{len(problems)}] {thm_name} (depth={depth})")

        prob_result = {
            'theorem': thm_name,
            'file_path': thm.get('file_path', ''),
            'depth': depth,
            'steps': [],
        }

        for step_idx, tac in enumerate(tactics):
            state = tac['state_before']
            ground_truth = tac['tactic']

            t0 = time.time()
            candidates, input_len = generate_tactics(
                tokenizer, model, state, config, device
            )
            elapsed = time.time() - t0
            step_times.append(elapsed)

            # Extract scores and compute distribution
            tactic_texts = [c[0] for c in candidates]
            raw_scores = [c[1] for c in candidates]
            log_probs, probs = compute_distribution(
                raw_scores, config['epsilon_floor']
            )

            # Compute metrics
            metrics = compute_step_metrics(
                tactic_texts, log_probs, probs, ground_truth
            )

            step_result = {
                'step': step_idx,
                'ground_truth': ground_truth,
                'input_token_len': input_len,
                'time_sec': elapsed,
                # Full distribution (needed for later KL computation)
                'tactics': tactic_texts,
                'log_probs': log_probs.tolist(),
                'probs': probs.tolist(),
                'raw_scores': raw_scores,
                # Metrics
                **metrics,
            }
            prob_result['steps'].append(step_result)

            # Progress logging
            gt_str = (f"rank={metrics['gt_rank']}"
                      if metrics['gt_rank'] is not None
                      else "NOT IN BEAM")
            eta = ""
            if len(step_times) >= 3:
                avg_time = np.mean(step_times[-50:])  # Rolling average
                remaining = steps_remaining - len(step_times) + steps_done
                if remaining > 0:
                    eta_sec = avg_time * remaining
                    eta = f" | ETA: {timedelta(seconds=int(eta_sec))}"

            logger.info(
                f"  Step {step_idx}: {metrics['num_candidates']} cands, "
                f"gt={gt_str}, H={metrics['entropy']:.2f}, "
                f"{elapsed:.1f}s{eta}"
            )

        # Save result and checkpoint after each theorem
        results.append(prob_result)
        completed_theorems.add(thm_name)
        save_checkpoint(completed_theorems, results, config)

    # ─── Summary ─────────────────────────────────────────────────────────

    logger.info("\n" + "=" * 70)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 70)

    # Aggregate statistics
    all_steps = [s for r in results for s in r['steps']]
    total = len(all_steps)

    if total == 0:
        logger.info("No steps processed.")
        return

    top1_matches = sum(1 for s in all_steps if s['gt_rank'] == 0)
    top5_matches = sum(1 for s in all_steps
                       if s['gt_rank'] is not None and s['gt_rank'] < 5)
    beam_matches = sum(1 for s in all_steps if s['gt_rank'] is not None)

    all_entropies = [s['entropy'] for s in all_steps]
    all_max_probs = [s['max_prob'] for s in all_steps]
    all_residuals = [s['residual_mass'] for s in all_steps]
    all_candidates = [s['num_candidates'] for s in all_steps]
    all_times = [s['time_sec'] for s in all_steps]

    summary = {
        'total_problems': len(results),
        'total_steps': total,
        'top1_accuracy': top1_matches / total,
        'top5_accuracy': top5_matches / total,
        'beam_accuracy': beam_matches / total,
        'mean_entropy': float(np.mean(all_entropies)),
        'median_entropy': float(np.median(all_entropies)),
        'std_entropy': float(np.std(all_entropies)),
        'mean_top1_prob': float(np.mean(all_max_probs)),
        'mean_residual_mass': float(np.mean(all_residuals)),
        'mean_candidates': float(np.mean(all_candidates)),
        'mean_time_per_step': float(np.mean(all_times)),
        'total_time_sec': float(sum(all_times)),
    }

    logger.info(f"\nProblems: {summary['total_problems']}")
    logger.info(f"Steps: {summary['total_steps']}")
    logger.info(f"Top-1 accuracy: {top1_matches}/{total} = "
                f"{summary['top1_accuracy']:.1%}")
    logger.info(f"Top-5 accuracy: {top5_matches}/{total} = "
                f"{summary['top5_accuracy']:.1%}")
    logger.info(f"Beam accuracy: {beam_matches}/{total} = "
                f"{summary['beam_accuracy']:.1%}")
    logger.info(f"Mean entropy: {summary['mean_entropy']:.3f} nats")
    logger.info(f"Mean top-1 prob: {summary['mean_top1_prob']:.3f}")
    logger.info(f"Mean time/step: {summary['mean_time_per_step']:.2f}s")
    logger.info(f"Total time: {timedelta(seconds=int(summary['total_time_sec']))}")

    # Sanity checks
    logger.info("\nSANITY CHECKS:")
    checks_passed = 0
    checks_total = 0

    checks_total += 1
    if np.mean(all_residuals) < 1e-6:
        logger.info(f"  [PASS] Distributions sum to ~1 "
                     f"(mean residual: {np.mean(all_residuals):.2e})")
        checks_passed += 1
    else:
        logger.info(f"  [FAIL] High residual mass: {np.mean(all_residuals):.2e}")

    checks_total += 1
    if all(e >= -1e-10 for e in all_entropies):
        logger.info(f"  [PASS] All entropies non-negative "
                     f"(min: {min(all_entropies):.6f})")
        checks_passed += 1
    else:
        logger.info(f"  [FAIL] Negative entropy: {min(all_entropies):.6f}")

    checks_total += 1
    has_bad = any(math.isnan(e) or math.isinf(e) for e in all_entropies)
    if not has_bad:
        logger.info("  [PASS] No NaN/Inf in statistics")
        checks_passed += 1
    else:
        logger.info("  [FAIL] NaN/Inf found")

    logger.info(f"\n  Result: {checks_passed}/{checks_total} passed")

    # ─── Save final results ──────────────────────────────────────────────

    output = {
        'config': config,
        'device': device,
        'started': datetime.now().isoformat(),
        'summary': summary,
        'sanity_checks': f"{checks_passed}/{checks_total}",
        'results': results,
    }

    with open(RESULTS_FILE, 'w') as f:
        json.dump(output, f, indent=2)
    logger.info(f"\nResults saved to {RESULTS_FILE}")

    # Clean up checkpoint on successful completion
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
        logger.info("Checkpoint cleaned up (experiment complete)")


def main():
    parser = argparse.ArgumentParser(
        description='Run full Markov order experiment on val split'
    )
    parser.add_argument(
        '--max-problems', type=int, default=None,
        help='Maximum number of problems to process (default: all)'
    )
    parser.add_argument(
        '--num-beams', type=int, default=None,
        help='Beam search width (default: 64)'
    )
    parser.add_argument(
        '--resume', action='store_true',
        help='Resume from checkpoint (default: auto-detect)'
    )
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
