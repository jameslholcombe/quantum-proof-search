"""
Phase 4: Analysis — Process experiment results and generate paper outputs.

Reads the full experiment results and produces:
1. Summary statistics table (for paper Section 9.2)
2. Distribution property analysis (entropy, accuracy by depth)
3. Bootstrap confidence intervals (per methodology Section 6.1)
4. Diagnostic ablation comparison (if retrieval-augmented results available)

Usage:
    python analyze_results.py                            # Analyze state-only results
    python analyze_results.py --ablation ablation.json   # Include diagnostic ablation
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from collections import defaultdict


RESULTS_DIR = Path('results')
FIGURES_DIR = Path('../figures')


def load_results(path):
    """Load experiment results JSON."""
    with open(path) as f:
        return json.load(f)


def bootstrap_ci(values, n_bootstrap=10000, ci=0.95, seed=42):
    """
    Compute bootstrap confidence interval.

    Per methodology Section 6.1: resample over problems (not steps),
    report 2.5th and 97.5th percentiles.
    """
    rng = np.random.RandomState(seed)
    values = np.array(values)
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0

    boot_means = np.array([
        np.mean(rng.choice(values, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])

    alpha = (1 - ci) / 2
    lower = float(np.percentile(boot_means, 100 * alpha))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha)))
    mean = float(np.mean(values))
    return mean, lower, upper


def compute_kl_divergence(log_p, log_q, p):
    """
    Compute KL(P || Q) given log-probabilities and probabilities of P.

    Per methodology Section 5.1: exact KL on finite support.
    """
    log_p = np.array(log_p)
    log_q = np.array(log_q)
    p = np.array(p)
    return float(np.sum(p * (log_p - log_q)))


def compute_total_variation(p, q):
    """Compute TV(P, Q) = 0.5 * sum |p_i - q_i|."""
    return float(0.5 * np.sum(np.abs(np.array(p) - np.array(q))))


def analyze_state_only(results):
    """
    Analyze state-only experiment results.

    Since ReProver is state-Markov by construction, the main analysis is:
    - Distribution properties (entropy, top-k accuracy) by proof depth
    - Effective branching factor estimation
    - Goal-state diversity implications
    """
    all_steps = []
    problem_stats = []

    for prob in results['results']:
        prob_entropies = []
        prob_top1 = []
        prob_beam = []

        for step in prob['steps']:
            all_steps.append(step)
            prob_entropies.append(step['entropy'])
            prob_top1.append(1 if step['gt_rank'] == 0 else 0)
            prob_beam.append(1 if step['gt_rank'] is not None else 0)

        if prob_entropies:
            problem_stats.append({
                'theorem': prob['theorem'],
                'depth': prob['depth'],
                'mean_entropy': np.mean(prob_entropies),
                'top1_rate': np.mean(prob_top1),
                'beam_rate': np.mean(prob_beam),
                'num_steps': len(prob_entropies),
            })

    # ─── Depth-stratified analysis ──────────────────────────────────────

    depth_groups = defaultdict(list)
    for ps in problem_stats:
        d = ps['depth']
        if d <= 4:
            depth_groups['short (1-4)'].append(ps)
        elif d <= 8:
            depth_groups['medium (5-8)'].append(ps)
        else:
            depth_groups['long (9+)'].append(ps)

    print("\n" + "=" * 70)
    print("STATE-ONLY DISTRIBUTION ANALYSIS")
    print("=" * 70)

    print(f"\nTotal problems: {len(problem_stats)}")
    print(f"Total steps: {len(all_steps)}")

    # Overall statistics
    all_entropies = [s['entropy'] for s in all_steps]
    all_max_probs = [s['max_prob'] for s in all_steps]

    mean_H, ci_low_H, ci_high_H = bootstrap_ci(
        [ps['mean_entropy'] for ps in problem_stats]
    )

    print(f"\nOverall distribution properties:")
    print(f"  Mean entropy: {mean_H:.3f} nats "
          f"[95% CI: {ci_low_H:.3f}, {ci_high_H:.3f}]")
    print(f"  Median entropy: {np.median(all_entropies):.3f} nats")
    print(f"  Effective support (exp(H)): {math.exp(mean_H):.1f} tactics")
    print(f"  Mean top-1 probability: {np.mean(all_max_probs):.3f}")

    # Accuracy
    top1_total = sum(1 for s in all_steps if s['gt_rank'] == 0)
    top5_total = sum(1 for s in all_steps
                     if s['gt_rank'] is not None and s['gt_rank'] < 5)
    beam_total = sum(1 for s in all_steps if s['gt_rank'] is not None)
    n = len(all_steps)

    print(f"\nAccuracy:")
    print(f"  Top-1: {top1_total}/{n} = {top1_total/n:.1%}")
    print(f"  Top-5: {top5_total}/{n} = {top5_total/n:.1%}")
    print(f"  In-beam: {beam_total}/{n} = {beam_total/n:.1%}")

    # By depth
    print(f"\nBy proof depth:")
    print(f"  {'Group':<16} {'Problems':>8} {'Steps':>8} "
          f"{'Mean H':>8} {'Top-1':>8} {'In-beam':>8}")
    print(f"  {'-'*16} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    for group_name in ['short (1-4)', 'medium (5-8)', 'long (9+)']:
        group = depth_groups.get(group_name, [])
        if not group:
            continue
        n_probs = len(group)
        n_steps = sum(ps['num_steps'] for ps in group)
        mean_h = np.mean([ps['mean_entropy'] for ps in group])
        top1_r = np.mean([ps['top1_rate'] for ps in group])
        beam_r = np.mean([ps['beam_rate'] for ps in group])
        print(f"  {group_name:<16} {n_probs:>8} {n_steps:>8} "
              f"{mean_h:>8.3f} {top1_r:>7.1%} {beam_r:>7.1%}")

    # ─── Implications for quantum state preparation ─────────────────────

    print(f"\n{'=' * 70}")
    print("IMPLICATIONS FOR QUANTUM STATE PREPARATION")
    print("=" * 70)

    print(f"\n1. ReProver is state-Markov by construction (k=0).")
    print(f"   → The Markov order question is trivially answered: k=0.")
    print(f"   → C_prep scaling: O(d × b^1) = O(d × b), not O(b^d).")

    eff_b = math.exp(mean_H)
    print(f"\n2. Effective branching factor: exp(H) ≈ {eff_b:.1f}")
    print(f"   → At each depth, the state-preparation circuit needs to")
    print(f"     encode ~{eff_b:.0f} meaningfully-weighted alternatives.")

    print(f"\n3. Distribution concentration:")
    print(f"   → Mean top-1 probability: {np.mean(all_max_probs):.3f}")
    print(f"   → {sum(1 for p in all_max_probs if p > 0.5)/n:.1%} of steps "
          f"have >50% mass on top tactic")
    print(f"   → {sum(1 for p in all_max_probs if p > 0.9)/n:.1%} of steps "
          f"have >90% mass on top tactic")

    return {
        'overall': {
            'mean_entropy': mean_H,
            'ci_entropy': [ci_low_H, ci_high_H],
            'effective_branching_factor': eff_b,
            'mean_top1_prob': float(np.mean(all_max_probs)),
            'top1_accuracy': top1_total / n,
            'top5_accuracy': top5_total / n,
            'beam_accuracy': beam_total / n,
        },
        'by_depth': {
            name: {
                'n_problems': len(group),
                'n_steps': sum(ps['num_steps'] for ps in group),
                'mean_entropy': float(np.mean(
                    [ps['mean_entropy'] for ps in group])),
                'top1_rate': float(np.mean(
                    [ps['top1_rate'] for ps in group])),
                'beam_rate': float(np.mean(
                    [ps['beam_rate'] for ps in group])),
            }
            for name, group in depth_groups.items() if group
        },
        'problem_stats': problem_stats,
    }


def main():
    parser = argparse.ArgumentParser(description='Analyze experiment results')
    parser.add_argument(
        '--results', type=str,
        default=str(RESULTS_DIR / 'full_experiment_results.json'),
        help='Path to results JSON'
    )
    parser.add_argument(
        '--ablation', type=str, default=None,
        help='Path to retrieval-augmented ablation results (optional)'
    )
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        print("Run run_full_experiment.py first.")
        sys.exit(1)

    results = load_results(results_path)
    print(f"Loaded results: {len(results['results'])} problems, "
          f"{results['summary']['total_steps']} steps")

    analysis = analyze_state_only(results)

    # Save analysis
    RESULTS_DIR.mkdir(exist_ok=True)
    analysis_path = RESULTS_DIR / 'analysis.json'
    # Convert problem_stats for JSON serialization
    serializable = {
        'overall': analysis['overall'],
        'by_depth': analysis['by_depth'],
    }
    with open(analysis_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\nAnalysis saved to {analysis_path}")

    if args.ablation:
        print(f"\nDiagnostic ablation analysis not yet implemented.")
        print(f"Ablation file: {args.ablation}")


if __name__ == "__main__":
    main()
