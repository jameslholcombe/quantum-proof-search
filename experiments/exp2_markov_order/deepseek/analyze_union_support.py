#!/usr/bin/env python3
"""
Analysis script for union-support sensitivity results (Cell 11).

Reads union_support_results.json, computes:
- Per-k KL comparison (original vs union vs full-only support) on paired steps
- Bootstrap CIs on the difference (union - original)
- Candidate overlap statistics
- Stratification by n_full_cands bins {1, 2, >=3}
- kl_original vs kl_full_only parity check
- Direction counts (how often union KL > original KL)
- Per-theorem summary
- Hidden divergence analysis

Usage:
    python analyze_union_support.py
    python analyze_union_support.py path/to/union_support_results.json
"""

import json
import sys
from pathlib import Path

import numpy as np

SEED = 42
SCRIPT_DIR = Path(__file__).parent
DEFAULT_RESULTS = SCRIPT_DIR / 'union_support_results.json'
OUTPUT_DIR = SCRIPT_DIR / 'results'


def bootstrap_ci(values, n_bootstrap=10000, ci=0.95):
    """Bootstrap CI for the mean of values."""
    rng = np.random.RandomState(SEED)
    values = np.array(values)
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    boot_means = np.array([
        np.mean(rng.choice(values, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])
    alpha = (1 - ci) / 2
    return (
        float(np.mean(values)),
        float(np.percentile(boot_means, 100 * alpha)),
        float(np.percentile(boot_means, 100 * (1 - alpha))),
    )


def analyze_union_support(results_path, output_dir=None):
    """Analyze union-support sensitivity results."""
    with open(results_path) as f:
        data = json.load(f)

    if output_dir is None:
        output_dir = OUTPUT_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = data['results']
    k_levels = [k for k in data.get('k_levels', ['0', '1', '2', '3', '5', 'full'])
                if k != 'full']
    scope = data.get('scope', 'unknown')

    # Collect all non-error steps
    all_steps = [
        s for r in results for s in r['steps']
        if 'error' not in s
    ]
    n_theorems = len(results)
    n_steps = len(all_steps)

    if n_steps == 0:
        print("ERROR: No non-error steps found. Nothing to analyze.")
        return {}

    print("=" * 70)
    print("UNION-SUPPORT SENSITIVITY ANALYSIS")
    print("=" * 70)
    print(f"Theorems: {n_theorems}, Non-error steps: {n_steps}")
    print(f"Scope: {scope}")
    print(f"Source: {results_path}")
    print()
    print("NOTE: This is a STRESS TEST on the highest-divergence long proofs,")
    print("not a random sample. Results bound the support-bias concern for")
    print("the hardest cases but do not generalize to the full population.")
    print()
    print("NOTE: Floor-hit counts are not available in Cell 11 output.")
    print("compute_distribution returns floor counts but they are not stored.")
    print("Spike attribution (floor-hit vs genuine) is therefore limited.")

    # ─── 1. Candidate overlap statistics ─────────────────────────────
    print("\n" + "─" * 50)
    print("1. CANDIDATE OVERLAP STATISTICS")
    print("─" * 50)

    full_cand_counts = [s['n_full_cands'] for s in all_steps]
    union_counts = [s['n_union'] for s in all_steps]
    new_counts = [s['n_new_total'] for s in all_steps]
    frac_new = [s['n_new_total'] / s['n_union'] if s['n_union'] > 0 else 0
                for s in all_steps]

    print(f"  Full-context candidates per step: "
          f"mean={np.mean(full_cand_counts):.1f}, "
          f"median={np.median(full_cand_counts):.0f}")
    print(f"  Union candidates per step:        "
          f"mean={np.mean(union_counts):.1f}, "
          f"median={np.median(union_counts):.0f}")
    print(f"  New from truncated k per step:    "
          f"mean={np.mean(new_counts):.1f}, "
          f"median={np.median(new_counts):.0f}")
    print(f"  Fraction new in union:            "
          f"mean={np.mean(frac_new):.1%}")
    print(f"  Steps with zero new candidates:   "
          f"{sum(1 for n in new_counts if n == 0)}/{n_steps} "
          f"({sum(1 for n in new_counts if n == 0) / n_steps:.1%})")

    # n_full_cands distribution
    n_fc1 = sum(1 for c in full_cand_counts if c == 1)
    n_fc2 = sum(1 for c in full_cand_counts if c == 2)
    n_fc3p = sum(1 for c in full_cand_counts if c >= 3)
    print(f"\n  n_full_cands distribution:")
    print(f"    =1: {n_fc1}/{n_steps} ({n_fc1/n_steps:.1%})")
    print(f"    =2: {n_fc2}/{n_steps} ({n_fc2/n_steps:.1%})")
    print(f"    >=3: {n_fc3p}/{n_steps} ({n_fc3p/n_steps:.1%})")

    # Per-k new candidate breakdown
    print(f"\n  New candidates by source k:")
    per_k_new_stats = {}
    for k_str in k_levels:
        counts = [s.get('n_new_per_k', {}).get(k_str, 0) for s in all_steps]
        mean_c = float(np.mean(counts))
        median_c = float(np.median(counts))
        print(f"    k={k_str}: mean={mean_c:.1f}, median={median_c:.0f}")
        per_k_new_stats[k_str] = {'mean': mean_c, 'median': median_c}

    # ─── 2. KL comparison table (paired steps) ──────────────────────
    print("\n" + "─" * 50)
    print("2. KL COMPARISON: ORIGINAL vs UNION vs FULL-ONLY SUPPORT")
    print("   (computed on explicitly paired steps)")
    print("─" * 50)

    kl_comparison = {}
    print(f"\n  {'k':>4}  {'Original':>10}  {'Union':>10}  {'Full-only':>10}  "
          f"{'Δ(U-O)':>10}  {'Δ%':>8}  {'Direction':>20}")

    for k_str in k_levels:
        orig_key = f'kl_original_{k_str}'
        union_key = f'kl_union_{k_str}'
        full_only_key = f'kl_full_only_{k_str}'

        # Use only paired steps (both orig and union present)
        paired = [s for s in all_steps
                  if s.get(orig_key) is not None
                  and s.get(union_key) is not None]

        if not paired:
            continue

        orig_vals = [s[orig_key] for s in paired]
        union_vals = [s[union_key] for s in paired]
        full_only_vals = [s[full_only_key] for s in paired
                          if s.get(full_only_key) is not None]

        mean_orig = float(np.mean(orig_vals))
        mean_union = float(np.mean(union_vals))
        mean_full_only = float(np.mean(full_only_vals)) if full_only_vals else None
        delta = mean_union - mean_orig
        pct = (delta / mean_orig * 100) if mean_orig > 0 else float('inf')

        # Direction counts
        n_up = sum(1 for s in paired
                   if s[union_key] > s[orig_key] + 0.001)
        n_down = sum(1 for s in paired
                     if s[union_key] < s[orig_key] - 0.001)
        n_same = len(paired) - n_up - n_down

        fo_str = f"{mean_full_only:.4f}" if mean_full_only is not None else "N/A"
        dir_str = f"↑{n_up} ↓{n_down} ={n_same}"

        print(f"  {k_str:>4}  {mean_orig:>10.4f}  {mean_union:>10.4f}  "
              f"{fo_str:>10}  {delta:>+10.4f}  {pct:>+7.1f}%  {dir_str:>20}")

        # Bootstrap CI on the difference (problem-level)
        problem_deltas = []
        for r in results:
            steps = [s for s in r['steps']
                     if 'error' not in s
                     and s.get(orig_key) is not None
                     and s.get(union_key) is not None]
            if steps:
                pm_orig = np.mean([s[orig_key] for s in steps])
                pm_union = np.mean([s[union_key] for s in steps])
                problem_deltas.append(pm_union - pm_orig)

        if problem_deltas:
            ci_mean, ci_lo, ci_hi = bootstrap_ci(problem_deltas)
        else:
            ci_mean, ci_lo, ci_hi = 0, 0, 0

        kl_comparison[k_str] = {
            'n_paired_steps': len(paired),
            'mean_original': mean_orig,
            'mean_union': mean_union,
            'mean_full_only': mean_full_only,
            'delta_mean': delta,
            'delta_pct': pct,
            'n_steps_up': n_up,
            'n_steps_down': n_down,
            'n_steps_same': n_same,
            'bootstrap_delta': {
                'mean': ci_mean,
                'ci_lower': ci_lo,
                'ci_upper': ci_hi,
            },
        }

    # Print bootstrap CIs
    print(f"\n  Bootstrap CIs on Δ(union - original), problem-level:")
    for k_str in k_levels:
        if k_str not in kl_comparison:
            continue
        bd = kl_comparison[k_str]['bootstrap_delta']
        ci_excludes_zero = (bd['ci_lower'] > 0) or (bd['ci_upper'] < 0)
        sig = " *" if ci_excludes_zero else ""
        print(f"    k={k_str}: Δ = {bd['mean']:+.4f} "
              f"[{bd['ci_lower']:+.4f}, {bd['ci_upper']:+.4f}]{sig}")

    # ─── 3. Parity check: kl_original vs kl_full_only ────────────────
    print("\n" + "─" * 50)
    print("3. PARITY CHECK: kl_original vs kl_full_only")
    print("   (these should be similar — both use full-context candidates only,")
    print("    but kl_full_only is renormalized over the full-only subset of the")
    print("    union while kl_original is from the main experiment)")
    print("─" * 50)

    parity_check = {}
    for k_str in k_levels:
        orig_key = f'kl_original_{k_str}'
        full_only_key = f'kl_full_only_{k_str}'

        paired_fo = [s for s in all_steps
                     if s.get(orig_key) is not None
                     and s.get(full_only_key) is not None]
        if not paired_fo:
            continue

        orig_v = np.array([s[orig_key] for s in paired_fo])
        fo_v = np.array([s[full_only_key] for s in paired_fo])
        abs_diff = np.abs(orig_v - fo_v)
        corr = float(np.corrcoef(orig_v, fo_v)[0, 1])

        print(f"  k={k_str}: n={len(paired_fo)}, "
              f"mean |orig - full_only| = {np.mean(abs_diff):.4f}, "
              f"max = {np.max(abs_diff):.4f}, "
              f"correlation = {corr:.4f}")

        parity_check[k_str] = {
            'n_paired': len(paired_fo),
            'mean_abs_diff': float(np.mean(abs_diff)),
            'max_abs_diff': float(np.max(abs_diff)),
            'correlation': corr,
        }

    # ─── 4. Stratify ΔKL(5) by n_full_cands ─────────────────────────
    print("\n" + "─" * 50)
    print("4. ΔKL(5) STRATIFIED BY n_full_cands")
    print("   (steps with few full-context candidates may show inflated ΔKL")
    print("    due to renormalization effects)")
    print("─" * 50)

    bins = [
        ('n_full_cands = 1', lambda s: s['n_full_cands'] == 1),
        ('n_full_cands = 2', lambda s: s['n_full_cands'] == 2),
        ('n_full_cands >= 3', lambda s: s['n_full_cands'] >= 3),
        ('n_full_cands <= 2', lambda s: s['n_full_cands'] <= 2),
    ]

    stratified_data = {}
    for bin_name, pred in bins:
        bin_steps = [s for s in all_steps
                     if pred(s)
                     and s.get('kl_original_5') is not None
                     and s.get('kl_union_5') is not None]
        if not bin_steps:
            print(f"\n  {bin_name}: no steps")
            stratified_data[bin_name] = {'n': 0}
            continue

        orig_v = [s['kl_original_5'] for s in bin_steps]
        union_v = [s['kl_union_5'] for s in bin_steps]
        deltas = [u - o for o, u in zip(orig_v, union_v)]
        n_up = sum(1 for d in deltas if d > 0.001)
        n_down = sum(1 for d in deltas if d < -0.001)
        n_same = len(deltas) - n_up - n_down
        p_spike = sum(1 for d in deltas if d > 5) / len(deltas)

        ci_mean, ci_lo, ci_hi = bootstrap_ci(deltas)

        print(f"\n  {bin_name}: {len(bin_steps)} steps")
        print(f"    Mean KL(5) original: {np.mean(orig_v):.4f}")
        print(f"    Mean KL(5) union:    {np.mean(union_v):.4f}")
        print(f"    Mean Δ:              {np.mean(deltas):+.4f} "
              f"[{ci_lo:+.4f}, {ci_hi:+.4f}]")
        print(f"    Direction:           ↑{n_up} ↓{n_down} ={n_same}")
        print(f"    P(ΔKL(5) > 5):      {p_spike:.1%} ({sum(1 for d in deltas if d > 5)}/{len(deltas)})")

        stratified_data[bin_name] = {
            'n': len(bin_steps),
            'mean_original': float(np.mean(orig_v)),
            'mean_union': float(np.mean(union_v)),
            'mean_delta': float(np.mean(deltas)),
            'bootstrap_ci': [ci_lo, ci_hi],
            'n_up': n_up,
            'n_down': n_down,
            'n_same': n_same,
            'p_delta_gt_5': p_spike,
        }

    # Headline means excluding n_full_cands <= 2
    print(f"\n  Recomputed headline (n_full_cands >= 3 only):")
    fc3_steps = [s for s in all_steps
                 if s['n_full_cands'] >= 3
                 and s.get('kl_original_5') is not None
                 and s.get('kl_union_5') is not None]
    if fc3_steps:
        mean_o = np.mean([s['kl_original_5'] for s in fc3_steps])
        mean_u = np.mean([s['kl_union_5'] for s in fc3_steps])
        print(f"    Mean KL(5) original: {mean_o:.4f}")
        print(f"    Mean KL(5) union:    {mean_u:.4f}")
        print(f"    Mean Δ:              {mean_u - mean_o:+.4f}")

    # ─── 5. Interpretation ───────────────────────────────────────────
    print("\n" + "─" * 50)
    print("5. INTERPRETATION")
    print("─" * 50)

    # Check dominant direction
    all_deltas_positive = all(
        kl_comparison[k]['delta_mean'] >= 0
        for k in kl_comparison
    )
    all_deltas_negative = all(
        kl_comparison[k]['delta_mean'] <= 0
        for k in kl_comparison
    )

    if all_deltas_positive:
        print("  Union-support KL >= original KL at all k levels.")
        print("  → One-sided support UNDERESTIMATED divergence.")
        print("  → Original conclusions are CONSERVATIVE (strengthened).")
    elif all_deltas_negative:
        print("  Union-support KL <= original KL at all k levels.")
        print("  → One-sided support OVERESTIMATED divergence.")
        print("  → Original conclusions need softening.")
    else:
        print("  Mixed direction across k levels.")
        print("  → Support choice effect is k-dependent.")

    # Check if n_full_cands <= 2 drives the effect
    if 'n_full_cands <= 2' in stratified_data and 'n_full_cands >= 3' in stratified_data:
        s_low = stratified_data['n_full_cands <= 2']
        s_high = stratified_data['n_full_cands >= 3']
        if s_low.get('n', 0) > 0 and s_high.get('n', 0) > 0:
            if abs(s_low['mean_delta']) > 2 * abs(s_high['mean_delta']):
                print(f"\n  CAUTION: ΔKL is much larger for n_full_cands <= 2 "
                      f"({s_low['mean_delta']:+.2f}) than >= 3 "
                      f"({s_high['mean_delta']:+.2f}).")
                print("  Low-candidate steps may inflate the headline numbers.")

    print("\n  Reminder: these are the top-50 highest-KL(5) long proofs.")
    print("  This is a stress test, not a population estimate.")

    # ─── 6. Per-theorem summary ──────────────────────────────────────
    print("\n" + "─" * 50)
    print("6. PER-THEOREM SUMMARY (KL(5) original vs union)")
    print("─" * 50)
    print(f"  {'Theorem':<55} {'d':>3}  {'Orig':>7}  {'Union':>7}  {'Δ':>7}")

    per_theorem = []
    for r in results:
        steps = [s for s in r['steps']
                 if 'error' not in s
                 and s.get('kl_original_5') is not None
                 and s.get('kl_union_5') is not None]
        if not steps:
            continue
        mean_orig = float(np.mean([s['kl_original_5'] for s in steps]))
        mean_union = float(np.mean([s['kl_union_5'] for s in steps]))
        delta = mean_union - mean_orig
        name = r['theorem']
        depth = r['depth']

        short_name = name if len(name) <= 53 else name[:50] + "..."
        print(f"  {short_name:<55} {depth:>3}  "
              f"{mean_orig:>7.3f}  {mean_union:>7.3f}  {delta:>+7.3f}")

        per_theorem.append({
            'theorem': name,
            'depth': depth,
            'n_steps': len(steps),
            'mean_kl5_original': mean_orig,
            'mean_kl5_union': mean_union,
            'mean_kl5_delta': delta,
        })

    # ─── 7. Hidden divergence ────────────────────────────────────────
    print("\n" + "─" * 50)
    print("7. HIDDEN DIVERGENCE: steps where original KL(5)≈0 but union KL(5)>0.1")
    print("─" * 50)

    hidden = [s for s in all_steps
              if s.get('kl_original_5') is not None
              and s.get('kl_union_5') is not None
              and s['kl_original_5'] < 0.01
              and s['kl_union_5'] > 0.1]
    print(f"  {len(hidden)}/{n_steps} steps ({len(hidden)/n_steps:.1%})")
    if hidden:
        hidden_kl_unions = [s['kl_union_5'] for s in hidden]
        hidden_new = [s['n_new_total'] for s in hidden]
        hidden_fc = [s['n_full_cands'] for s in hidden]
        print(f"  Union KL(5) in these steps: mean={np.mean(hidden_kl_unions):.2f}, "
              f"median={np.median(hidden_kl_unions):.2f}, "
              f"max={np.max(hidden_kl_unions):.2f}")
        print(f"  New candidates in these steps: mean={np.mean(hidden_new):.1f}")
        print(f"  n_full_cands in these steps: mean={np.mean(hidden_fc):.1f}, "
              f"n=1: {sum(1 for c in hidden_fc if c == 1)}, "
              f"n=2: {sum(1 for c in hidden_fc if c == 2)}, "
              f"n>=3: {sum(1 for c in hidden_fc if c >= 3)}")
    else:
        hidden_kl_unions = []
    print("  → These steps appeared context-independent on full-only support")
    print("    but show divergence when truncated-k candidates are included.")

    # ─── Save output ─────────────────────────────────────────────────
    output = {
        'source': str(results_path),
        'scope': scope,
        'selection_bias_note': (
            'Top-N long proofs ranked by original KL(5). '
            'This is a stress test, not a random sample.'
        ),
        'floor_hit_note': (
            'Floor-hit counts not available in Cell 11 output. '
            'compute_distribution return values were not stored.'
        ),
        'n_theorems': n_theorems,
        'n_steps': n_steps,
        'candidate_overlap': {
            'mean_full_cands': float(np.mean(full_cand_counts)),
            'mean_union_cands': float(np.mean(union_counts)),
            'mean_new_cands': float(np.mean(new_counts)),
            'frac_new_in_union': float(np.mean(frac_new)),
            'steps_zero_new': sum(1 for n in new_counts if n == 0),
            'n_full_cands_distribution': {
                'eq_1': n_fc1,
                'eq_2': n_fc2,
                'ge_3': n_fc3p,
            },
            'per_k_new': per_k_new_stats,
        },
        'kl_comparison': kl_comparison,
        'parity_check': parity_check,
        'stratified_by_n_full_cands': stratified_data,
        'per_theorem': per_theorem,
        'hidden_divergence': {
            'n_steps': len(hidden),
            'frac': len(hidden) / n_steps,
            'mean_union_kl5': float(np.mean(hidden_kl_unions)) if hidden_kl_unions else 0,
        },
    }

    output_path = output_dir / 'union_support_analysis.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nAnalysis saved to {output_path}")

    return output


if __name__ == '__main__':
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RESULTS
    if not path.exists():
        print(f"ERROR: {path} not found.")
        print("Run Cell 11 on Colab first, then download union_support_results.json.")
        sys.exit(1)
    analyze_union_support(path)
