#!/usr/bin/env python3
"""
Standalone analysis script for DeepSeek-Prover-V1.5 Markov order experiment.

Equivalent to Cell 10 of experiment.py but runs locally without GPU.
Reads full_results.json, computes all metrics, saves analysis.json.

Usage:
    python analyze_results.py
    python analyze_results.py path/to/results.json
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

SEED = 42

SCRIPT_DIR = Path(__file__).parent
DEFAULT_RESULTS = SCRIPT_DIR / 'full_results.json'
OUTPUT_DIR = SCRIPT_DIR / 'results'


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


def _compute_dist(raw_scores, eps):
    """Renormalize raw log-scores with a given epsilon floor."""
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
    """Compute KL(P || Q) given log-probs and probs of P."""
    return float(np.sum(p * (log_p - log_q)))


def final_analysis(results_path, output_dir=None):
    """Load results and compute final analysis."""
    with open(results_path) as f:
        data = json.load(f)

    results = data['results']
    k_levels = [int(k) if k.isdigit() else k for k in data['k_levels']]

    if output_dir is None:
        output_dir = OUTPUT_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FINAL ANALYSIS")
    print("=" * 70)

    all_steps = [s for r in results for s in r['steps'] if 'error' not in s]
    n = len(all_steps)
    print(f"Problems: {len(results)}, Steps: {n}")

    # ─── Overall distribution properties (for C_prep comparison) ────────
    mean_H, ci_lo_H, ci_hi_H = bootstrap_ci(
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
    multi_steps = [s for s in all_steps if s.get('num_candidates', 0) >= 2]
    n_singleton = n - len(multi_steps)
    print(f"\n  Singleton filtering:")
    print(f"    Total steps: {n}, singletons (|C_i|=1): {n_singleton} "
          f"({n_singleton/n:.0%}), multi-candidate: {len(multi_steps)}")

    if multi_steps:
        print(f"\n    Summary (excluding singletons):")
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
    print(f"\n  Step-position KL curve (multi-candidate steps only):")
    print(f"  NOTE: At step i, KL(k) for k >= i is trivially 0 (k captures")
    print(f"  full history). Only steps >= k+1 are informative for context k.")
    max_step = max((s['step'] for s in all_steps), default=0)
    max_display = max_step

    step_position_data = {}
    non_full_ks = [k for k in k_levels if k != 'full']

    k_headers = ''.join(f'{"KL("+str(k)+")":>10}' for k in non_full_ks)
    print(f"    {'Step':>6} {'n':>5} {k_headers}")
    print(f"    {'─'*6} {'─'*5} " + '─'*10*len(non_full_ks))

    for step_pos in range(max_display + 1):
        pos_steps = [s for s in multi_steps if s['step'] == step_pos]
        if len(pos_steps) < 3:
            continue
        row = {'n': len(pos_steps)}
        k_vals = ''
        for k in non_full_ks:
            k_str = str(k)
            vals = [s.get(f'kl_{k_str}', 0) for s in pos_steps]
            mean_v = np.mean(vals)
            row[f'kl_{k_str}'] = mean_v
            if isinstance(k, int) and step_pos <= k:
                k_vals += f'{"*"+f"{mean_v:.4f}":>10}'
            else:
                k_vals += f'{mean_v:>10.4f}'
        n_pos = row['n']
        print(f"    {step_pos:>6} {n_pos:>5} {k_vals}")
        step_position_data[step_pos] = row

    print(f"  (* = step <= k, so KL(k) is trivially 0 by construction)")

    # ─── KL recovery ratio ───────────────────────────────────────────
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
            if mean_kl_0 < 0.001:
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
    print(f"\n  Anti-cooperation metric A_k = P(KL(k) > KL(0)):")
    print(f"  (Fraction of steps where truncated history is WORSE than none)")
    print(f"  Primary: |C_i| >= 3, step > k. Sensitivity: |C_i| >= 2.")

    anti_coop_data = {}
    for k in non_full_ks:
        if k == 0:
            continue
        k_str = str(k)
        k_int = int(k)

        eligible = [s for s in all_steps
                    if s.get('num_candidates', 0) >= 3
                    and s['step'] >= k_int + 1]
        if not eligible:
            continue

        anti_steps = [s for s in eligible
                      if s.get(f'kl_{k_str}', 0) > s.get('kl_0', 0)]
        a_k = len(anti_steps) / len(eligible)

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

        # Bootstrap CI over problems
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
            bin_steps_ak = []
            for r in results:
                if not bin_fn(r['depth']):
                    continue
                for s in r['steps']:
                    if ('error' not in s
                            and s.get('num_candidates', 0) >= 3
                            and s['step'] >= k_int + 1):
                        bin_steps_ak.append(s)
            if len(bin_steps_ak) >= 5:
                bin_anti = sum(1 for s in bin_steps_ak
                               if s.get(f'kl_{k_str}', 0) > s.get('kl_0', 0))
                bin_rate = bin_anti / len(bin_steps_ak)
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
                    print(f"         {bin_name}: {bin_anti}/{len(bin_steps_ak)} "
                          f"= {bin_rate:.1%} "
                          f"[{bin_ci_lo:.1%}, {bin_ci_hi:.1%}]")
                    depth_bin_a_k[bin_name] = {
                        'a_k': float(bin_rate),
                        'n_steps': len(bin_steps_ak),
                        'n_problems': len(bin_problem_a_k),
                        'bootstrap_ci': [float(bin_ci_lo), float(bin_ci_hi)],
                    }
                else:
                    print(f"         {bin_name}: {bin_anti}/{len(bin_steps_ak)} "
                          f"= {bin_rate:.1%} (too few problems for CI)")
                    depth_bin_a_k[bin_name] = {
                        'a_k': float(bin_rate),
                        'n_steps': len(bin_steps_ak),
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
    print(f"\n  Epsilon-floor sensitivity:")
    sensitivity_floors = [1e-10, 1e-15, 1e-30]
    floor_sensitivity = {}
    for eps in sensitivity_floors:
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
                    raw_full = s.get('raw_scores_full', [])
                    raw_k = s.get(f'raw_scores_{k_str}', [])
                    if raw_full and raw_k:
                        lp_f, p_f = _compute_dist(raw_full, eps)
                        lp_k, p_k = _compute_dist(raw_k, eps)
                        step_kls.append(_compute_kl(lp_f, lp_k, p_f))
                if step_kls:
                    pm.append(np.mean(step_kls))
            eps_kl_means[k] = np.mean(pm) if pm else 0
        floor_sensitivity[f'{eps:.0e}'] = eps_kl_means

        # Print full table for this eps
        print(f"    eps={eps:.0e}:", end='')
        for k in k_levels:
            if k == 'full':
                continue
            print(f"  KL(k={k})={eps_kl_means.get(k, 0):.4f}", end='')
        print()

    analysis['floor_sensitivity'] = {
        eps_str: {str(k): v for k, v in kls.items()}
        for eps_str, kls in floor_sensitivity.items()
    }

    # Compare to default floor (1e-20) results
    print(f"\n    Comparison to default (eps=1e-20):")
    print(f"    {'k':>6}", end='')
    for eps in sensitivity_floors:
        print(f"  {'eps='+f'{eps:.0e}':>12}", end='')
    print(f"  {'default':>12}")
    print(f"    {'─'*6}" + f"  {'─'*12}" * (len(sensitivity_floors) + 1))
    for k in k_levels:
        if k == 'full':
            continue
        k_str = str(k)
        default_kl = bootstrap_ci(problem_means[k])[0] if problem_means[k] else 0
        print(f"    {k:>6}", end='')
        for eps in sensitivity_floors:
            eps_str = f'{eps:.0e}'
            eps_kl = floor_sensitivity[eps_str].get(k, 0)
            print(f"  {eps_kl:>12.4f}", end='')
        print(f"  {default_kl:>12.4f}")

    # B. Residual-mass threshold sensitivity (methodology Section 4.2)
    print(f"\n  Residual-mass threshold sensitivity:")
    resid_sensitivity = {}
    for threshold_name, threshold in [
        ('strict', 0.05), ('default', 0.10), ('lenient', 0.15)
    ]:
        resid_sensitivity[threshold_name] = {}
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
            resid_sensitivity[threshold_name][k_str] = {
                'mean_residual': float(mean_resid),
                'passes_threshold': bool(passes),
                'kl': float(kl_val),
                'conclusive': bool(conclusive),
            }
            print(f"    {threshold_name} (r<{threshold}), k={k}: "
                  f"mean_r={mean_resid:.4f} "
                  f"{'PASS' if passes else 'FAIL'}, "
                  f"KL={kl_val:.4f} "
                  f"{'→ conclusive' if conclusive else '→ inconclusive'}")

    analysis['residual_mass_sensitivity'] = resid_sensitivity

    # ─── Per-step quality metrics (p_success proxies) ─────────────────
    print(f"\n  Per-step quality metrics (p_success proxies):")
    print(f"  NOTE: These are quality proxies, NOT p_success estimates.")
    print(f"  Gold-in-beam = exact string match of gold tactic in B=32 candidates.")

    quality_data = {'overall': {}, 'by_depth': {}}
    total_steps_q = 0
    beam_hits = 0
    top1_matches = 0
    all_in_beam_problems = 0

    for r in results:
        steps = [s for s in r['steps'] if 'error' not in s]
        if not steps:
            continue
        hits = sum(1 for s in steps if s.get('gt_in_beam'))
        t1 = sum(1 for s in steps if s.get('gt_rank') == 0)
        total_steps_q += len(steps)
        beam_hits += hits
        top1_matches += t1
        if all(s.get('gt_in_beam') for s in steps):
            all_in_beam_problems += 1

    quality_data['overall'] = {
        'beam_hit_rate': beam_hits / total_steps_q if total_steps_q else 0,
        'top1_rate': top1_matches / total_steps_q if total_steps_q else 0,
        'all_in_beam_fraction': all_in_beam_problems / len(results),
        'n_steps': total_steps_q,
        'n_problems': len(results),
        'beam_width': data.get('config', {}).get('num_beams', 32),
    }
    if total_steps_q > 0:
        print(f"    Overall: beam hit {beam_hits}/{total_steps_q} "
              f"= {beam_hits/total_steps_q:.1%} (B=32), "
              f"top-1 {top1_matches}/{total_steps_q} "
              f"= {top1_matches/total_steps_q:.1%}")
    else:
        print(f"    Overall: no non-error steps found")
    print(f"    Problems with ALL gold in beam: "
          f"{all_in_beam_problems}/{len(results)} "
          f"= {all_in_beam_problems/len(results):.1%}")

    for bin_name, bin_fn in depth_bins:
        bin_results = [r for r in results if bin_fn(r['depth'])]
        if not bin_results:
            continue
        bin_total = 0
        bin_hits = 0
        bin_t1 = 0
        bin_all = 0
        problem_hit_rates = []
        for r in bin_results:
            steps = [s for s in r['steps'] if 'error' not in s]
            if not steps:
                continue
            hits = sum(1 for s in steps if s.get('gt_in_beam'))
            t1 = sum(1 for s in steps if s.get('gt_rank') == 0)
            bin_total += len(steps)
            bin_hits += hits
            bin_t1 += t1
            problem_hit_rates.append(hits / len(steps))
            if all(s.get('gt_in_beam') for s in steps):
                bin_all += 1
        mean_hit, ci_lo_hit, ci_hi_hit = bootstrap_ci(problem_hit_rates)
        quality_data['by_depth'][bin_name] = {
            'beam_hit_rate': bin_hits / bin_total if bin_total else 0,
            'top1_rate': bin_t1 / bin_total if bin_total else 0,
            'mean_problem_hit_rate': mean_hit,
            'hit_rate_ci': [ci_lo_hit, ci_hi_hit],
            'all_in_beam_fraction': bin_all / len(bin_results),
            'n_problems': len(bin_results),
            'n_steps': bin_total,
        }
        if bin_total > 0:
            print(f"    {bin_name}: beam hit {bin_hits}/{bin_total} "
                  f"= {bin_hits/bin_total:.1%}, "
                  f"top-1 {bin_t1}/{bin_total} = {bin_t1/bin_total:.1%}, "
                  f"all-in-beam {bin_all}/{len(bin_results)} "
                  f"= {bin_all/len(bin_results):.1%}")
        else:
            print(f"    {bin_name}: no non-error steps")

    analysis['quality_proxies'] = quality_data

    # ─── Gold-path replay proxy (operational truncation impact) ───────
    # This is not full closed-loop p_success. It measures how truncation changes
    # the probability of reproducing the recorded gold trajectory:
    #   log p_replay_k = sum_i log p_k(tactic_i^gold | state_i)
    # and compares k to full via log-prob deltas.
    print(f"\n  Gold-path replay proxy (operational truncation impact):")
    print(f"  NOTE: Proxy for trajectory reproduction, not end-to-end search p_success.")

    replay_theorems = []
    for r in results:
        steps = [s for s in r['steps'] if 'error' not in s]
        if not steps:
            continue
        rec = {'theorem': r['theorem'], 'depth': r['depth']}
        valid = True
        for k in k_levels:
            if k == 'full':
                key = 'full'
            else:
                key = str(k)
            vals = []
            for s in steps:
                v = s.get(f'gt_raw_nll_{key}')
                if v is None or not np.isfinite(v):
                    valid = False
                    break
                vals.append(float(v))
            if not valid:
                break
            rec[f'logp_{key}'] = float(np.sum(vals))
        if valid:
            replay_theorems.append(rec)

    ln10 = np.log(10.0)

    def replay_summary(rows):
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
            log10_infl = -deltas / ln10  # positive means more trials than full
            out[k_str] = {
                'n_theorems': int(len(deltas)),
                'mean_delta_logp': float(np.mean(deltas)),
                'median_delta_logp': float(np.median(deltas)),
                'frac_hurt': float(np.mean(deltas < 0)),   # truncation worse
                'frac_equal': float(np.mean(np.isclose(deltas, 0))),
                'frac_help': float(np.mean(deltas > 0)),   # truncation better
                'mean_log10_inflation': float(np.mean(log10_infl)),
                'median_log10_inflation': float(np.median(log10_infl)),
            }
        return out

    replay_data = {
        'n_theorems_complete': len(replay_theorems),
        'n_theorems_total': len(results),
        'overall': replay_summary(replay_theorems),
        'by_depth': {},
        'definition': (
            "logp_k = sum_i log p_k(gold_tactic_i | prompt_k_i); "
            "delta_logp = logp_k - logp_full; "
            "log10_inflation = -(delta_logp)/log(10). "
            "Positive inflation means truncation needs more samples than full "
            "to replay the recorded trajectory."
        ),
    }

    depth_rows = {
        'short (1-4)': [r for r in replay_theorems if 1 <= r['depth'] <= 4],
        'medium (5-8)': [r for r in replay_theorems if 5 <= r['depth'] <= 8],
        'long (9+)': [r for r in replay_theorems if r['depth'] >= 9],
    }
    for name, rows in depth_rows.items():
        replay_data['by_depth'][name] = replay_summary(rows)

    print(f"    Coverage: {replay_data['n_theorems_complete']}/"
          f"{replay_data['n_theorems_total']} theorems")
    print(f"    {'k':>6} {'frac_hurt':>10} {'med log10 infl':>15} "
          f"{'long med log10 infl':>20}")
    print(f"    {'─'*6} {'─'*10} {'─'*15} {'─'*20}")
    for k in k_levels:
        if k == 'full':
            continue
        k_str = str(k)
        overall_k = replay_data['overall'].get(k_str, {})
        long_k = replay_data['by_depth']['long (9+)'].get(k_str, {})
        print(f"    {k:>6} "
              f"{overall_k.get('frac_hurt', 0):>9.1%} "
              f"{overall_k.get('median_log10_inflation', 0):>15.2f} "
              f"{long_k.get('median_log10_inflation', 0):>20.2f}")

    analysis['replay_proxy'] = replay_data

    # ─── Pareto frontier data ─────────────────────────────────────────
    print(f"\n  Pareto frontier data (for paper Figure):")
    print(f"  Tier 1: internal proxy metrics (same dataset, LeanDojo val)")
    print(f"  Tier 2: published success rates (cross-benchmark, illustrative)")

    pareto = {
        'tier1_internal': {
            'deepseek': {
                'model': 'DeepSeek-Prover-V1.5-RL',
                'b_eff': b_eff,
                'beam_hit_rate': quality_data['overall']['beam_hit_rate'],
                'top1_rate': quality_data['overall']['top1_rate'],
                'beam_width': 32,
                'k_star_by_depth': {
                    'short (d<=4)': {'k': 3, 'c_prep_per_layer': b_eff**4},
                    'medium (d=5-8)': {'k': 5, 'c_prep_per_layer': b_eff**6},
                    'long (d>=9)': {'k': '>5', 'c_prep_per_layer': None},
                },
            },
            'reprover': {
                'model': 'ReProver (ByT5)',
                'b_eff': 13.7,
                'beam_hit_rate': 0.321,
                'top1_rate': 0.116,
                'beam_width': 64,
                'k_star': 0,
                'c_prep_per_layer': 13.7,
                'note': 'State-Markov by construction',
            },
        },
        'tier2_published': {
            'deepseek': {
                'benchmark': 'miniF2F-test',
                'pass_rate': 0.600,
                'source': 'Xin et al. 2024',
                'note': 'Different benchmark from Tier 1; illustrative only',
            },
            'reprover': {
                'benchmark': 'LeanDojo Benchmark 4 random val',
                'pass_rate': 0.512,
                'source': 'Yang et al. 2023',
                'note': 'Same benchmark as Tier 1',
            },
        },
    }

    # C_prep proxy for each depth regime
    for depth_name, k_star, d_typical in [
        ('short', 3, 3), ('medium', 5, 6), ('long', 8, 12)
    ]:
        c_prep_ds = d_typical * b_eff ** (k_star + 1)
        c_prep_rp = d_typical * 13.7
        print(f"    {depth_name} (d~{d_typical}): "
              f"DeepSeek C_prep~{c_prep_ds:.0f} (k={k_star}), "
              f"ReProver C_prep~{c_prep_rp:.0f} (k=0)")

    analysis['pareto'] = pareto

    # ─── End-to-end advantage scenarios ───────────────────────────────
    print(f"\n  End-to-end advantage scenarios (Observation 1):")
    print(f"  p_success values for DeepSeek are ASSUMPTIONS, not measurements.")
    C_V = 1e6  # illustrative T-gates for Lean kernel

    scenarios = []
    for name, p_s, k, b, d, p_source in [
        ('ReProver d=4', 0.512, 0, 13.7, 4, 'published'),
        ('DeepSeek d=4', 0.10, 3, b_eff, 4, 'assumed'),
        ('DeepSeek d=8', 0.01, 5, b_eff, 8, 'assumed'),
        ('DeepSeek d=15', 0.0001, 8, b_eff, 15, 'assumed'),
    ]:
        C_prep = d * b ** (k + 1)
        classical_trials = 1.0 / p_s
        quantum_trials = 1.0 / math.sqrt(p_s)
        quantum_gate_per_iter = 2 * C_prep + C_V
        classical_total_ops = classical_trials * C_V  # verifier-cost units
        quantum_total_ops = quantum_trials * quantum_gate_per_iter
        scenario = {
            'name': name,
            'p_success': p_s,
            'p_source': p_source,
            'k_star': k,
            'b_eff': b,
            'd': d,
            'C_prep': C_prep,
            'C_V': C_V,
            'classical_trials': classical_trials,
            'quantum_trials': quantum_trials,
            'quantum_gate_per_iter': quantum_gate_per_iter,
            'classical_verifier_ops': classical_total_ops,
            'quantum_total_gates': quantum_total_ops,
        }
        scenarios.append(scenario)
        print(f"    {name} (p={p_s}, {p_source}): "
              f"C_prep={C_prep:.0f}, "
              f"class_trials={classical_trials:.0f}, "
              f"quant_trials={quantum_trials:.0f}, "
              f"quant_gates/iter={quantum_gate_per_iter:.0f}")

    analysis['advantage_scenarios'] = scenarios

    # ─── Write output ────────────────────────────────────────────────
    analysis_path = output_dir / 'analysis.json'
    with open(analysis_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\nAnalysis saved to {analysis_path}")

    return analysis


if __name__ == '__main__':
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RESULTS
    if not results_path.exists():
        print(f"ERROR: {results_path} not found.")
        print(f"Usage: python {sys.argv[0]} [path/to/full_results.json]")
        sys.exit(1)

    print(f"Loading results from: {results_path}")
    final_analysis(results_path)
