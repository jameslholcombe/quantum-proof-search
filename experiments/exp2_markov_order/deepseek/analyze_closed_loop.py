#!/usr/bin/env python3
"""
Standalone analyzer for Cell 13 closed-loop p_success(k) outputs.

Supports both:
  - closed_loop_psuccess_results.json (final run)
  - closed_loop_psuccess_checkpoint*.json (in-progress run)

The script reproduces the core Cell 13 aggregates and adds:
  - completion-safe summaries (same theorem cohort across all k)
  - paired bootstrap CIs for delta vs full
  - theorem-level win/loss counts by k vs full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_SEED = 42
DEFAULT_BOOTSTRAP = 5000
SCRIPT_DIR = Path(__file__).parent
DEFAULT_RESULTS = SCRIPT_DIR / "results" / "closed_loop_psuccess_results.json"
DEFAULT_ANALYSIS_OUT = SCRIPT_DIR / "results" / "closed_loop_psuccess_local_analysis.json"

DEPTH_BINS = [
    ("short (1-4)", lambda d: 1 <= d <= 4),
    ("medium (5-8)", lambda d: 5 <= d <= 8),
    ("long (9+)", lambda d: d >= 9),
]


def _bootstrap_mean_ci(values: list[float], seed: int, n_bootstrap: int, ci: float = 0.95) -> tuple[float, float, float]:
    arr = np.array(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.RandomState(seed)
    means = np.array(
        [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_bootstrap)],
        dtype=np.float64,
    )
    alpha = (1.0 - ci) / 2.0
    return (
        float(np.mean(arr)),
        float(np.percentile(means, 100 * alpha)),
        float(np.percentile(means, 100 * (1.0 - alpha))),
    )


def _pick_default_input() -> Path:
    if DEFAULT_RESULTS.exists():
        return DEFAULT_RESULTS

    candidates = sorted((SCRIPT_DIR / "results").glob("closed_loop_psuccess_checkpoint*.json"))
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime)

    raise FileNotFoundError(
        "No closed-loop results/checkpoint file found. "
        "Pass --input with an explicit JSON path."
    )


def _load_input(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = json.load(f)
    if "results" not in data:
        raise ValueError(f"Input JSON is missing 'results': {path}")
    if "config" not in data:
        raise ValueError(f"Input JSON is missing 'config': {path}")
    return data


def _attempts_for_k(theorem_row: dict[str, Any], k: str) -> int:
    return int(theorem_row.get("k_results", {}).get(k, {}).get("attempts", 0))


def _rate_for_k(theorem_row: dict[str, Any], k: str) -> float:
    return float(theorem_row.get("k_results", {}).get(k, {}).get("success_rate", 0.0))


def _successes_for_k(theorem_row: dict[str, Any], k: str) -> int:
    return int(theorem_row.get("k_results", {}).get(k, {}).get("successes", 0))


def _rows_complete_across_k(rows: list[dict[str, Any]], k_levels: list[str]) -> list[dict[str, Any]]:
    return [r for r in rows if all(_attempts_for_k(r, k) > 0 for k in k_levels)]


def _build_summary(rows: list[dict[str, Any]], k_levels: list[str], seed: int, n_bootstrap: int) -> dict[str, Any]:
    overall: dict[str, Any] = {}
    by_depth: dict[str, Any] = {name: {} for name, _ in DEPTH_BINS}

    for k in k_levels:
        rows_k = [r for r in rows if _attempts_for_k(r, k) > 0]
        rates_k = [_rate_for_k(r, k) for r in rows_k]
        mean_rate, ci_lo, ci_hi = _bootstrap_mean_ci(rates_k, seed=seed, n_bootstrap=n_bootstrap)
        total_successes = int(sum(_successes_for_k(r, k) for r in rows_k))
        total_attempts = int(sum(_attempts_for_k(r, k) for r in rows_k))
        pooled = (total_successes / total_attempts) if total_attempts else 0.0
        overall[k] = {
            "mean_theorem_success_rate": mean_rate,
            "ci_95": [ci_lo, ci_hi],
            "pooled_success_rate": pooled,
            "total_successes": total_successes,
            "total_attempts": total_attempts,
            "n_theorems": len(rows_k),
        }

        for bin_name, bin_fn in DEPTH_BINS:
            rows_bin = [r for r in rows_k if bin_fn(int(r.get("depth", 0)))]
            rates_bin = [_rate_for_k(r, k) for r in rows_bin]
            b_mean, b_lo, b_hi = _bootstrap_mean_ci(rates_bin, seed=seed, n_bootstrap=n_bootstrap)
            by_depth[bin_name][k] = {
                "mean_theorem_success_rate": b_mean,
                "ci_95": [b_lo, b_hi],
                "n_theorems": len(rows_bin),
            }

    deltas_vs_full: dict[str, Any] = {}
    paired_deltas_vs_full: dict[str, Any] = {}
    if "full" in overall and overall["full"]["n_theorems"] > 0:
        full_mean = float(overall["full"]["mean_theorem_success_rate"])
        for k in k_levels:
            if k == "full":
                continue

            # Unpaired delta (matches Cell 13 style, using means by k).
            k_mean = float(overall[k]["mean_theorem_success_rate"])
            deltas_vs_full[k] = {
                "delta": k_mean - full_mean,
                "ratio": (k_mean / full_mean) if full_mean > 0 else None,
            }

            # Paired delta (recommended for claims).
            pair_rows = [r for r in rows if _attempts_for_k(r, "full") > 0 and _attempts_for_k(r, k) > 0]
            diffs = [_rate_for_k(r, k) - _rate_for_k(r, "full") for r in pair_rows]
            d_mean, d_lo, d_hi = _bootstrap_mean_ci(diffs, seed=seed, n_bootstrap=n_bootstrap)
            better = sum(1 for d in diffs if d > 0)
            worse = sum(1 for d in diffs if d < 0)
            same = sum(1 for d in diffs if d == 0)
            paired_deltas_vs_full[k] = {
                "mean_delta": d_mean,
                "ci_95": [d_lo, d_hi],
                "n_theorems": len(pair_rows),
                "n_better": better,
                "n_worse": worse,
                "n_same": same,
            }

    return {
        "overall": overall,
        "delta_vs_full_unpaired": deltas_vs_full,
        "delta_vs_full_paired": paired_deltas_vs_full,
        "by_depth": by_depth,
    }


def analyze(data: dict[str, Any], source_path: Path, seed: int, n_bootstrap: int) -> dict[str, Any]:
    rows = data["results"]
    k_levels = [str(k) for k in data["config"]["k_levels"]]
    complete_rows = _rows_complete_across_k(rows, k_levels)
    selected = data.get("selected_theorems", [])
    completed = set(data.get("completed_theorems", []))

    report = {
        "source": str(source_path),
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "k_levels": k_levels,
        "run_status": {
            "n_selected_theorems": len(selected) if isinstance(selected, list) else None,
            "n_completed_theorems_checkpoint": len(completed) if completed else None,
            "n_results_rows": len(rows),
            "n_complete_rows_across_all_k": len(complete_rows),
            "last_saved": data.get("last_saved"),
        },
        "analysis_available_rows": _build_summary(rows, k_levels, seed=seed, n_bootstrap=n_bootstrap),
        "analysis_complete_rows_only": _build_summary(complete_rows, k_levels, seed=seed, n_bootstrap=n_bootstrap),
    }
    return report


def _print_summary(report: dict[str, Any]) -> None:
    print("=" * 72)
    print("CLOSED-LOOP LOCAL ANALYSIS")
    print("=" * 72)
    rs = report["run_status"]
    print(f"Source: {report['source']}")
    print(
        "Rows: "
        f"{rs['n_results_rows']} total, "
        f"{rs['n_complete_rows_across_all_k']} complete-across-k"
    )
    if rs.get("n_selected_theorems") is not None:
        print(
            "Selection status: "
            f"selected={rs['n_selected_theorems']}, "
            f"completed(checkpoint)={rs.get('n_completed_theorems_checkpoint')}"
        )
    if rs.get("last_saved"):
        print(f"Last saved: {rs['last_saved']}")

    for tag in ("analysis_available_rows", "analysis_complete_rows_only"):
        print("\n" + "-" * 72)
        print(tag)
        print("-" * 72)
        overall = report[tag]["overall"]
        print(f"{'k':>6} {'mean theorem':>14} {'95% CI':>24} {'pooled':>10} {'n_thm':>8}")
        print(f"{'─'*6} {'─'*14} {'─'*24} {'─'*10} {'─'*8}")
        for k, stats in overall.items():
            ci = stats["ci_95"]
            print(
                f"{k:>6} "
                f"{stats['mean_theorem_success_rate']:>14.4%} "
                f"[{ci[0]:.4%}, {ci[1]:.4%}] "
                f"{stats['pooled_success_rate']:>10.4%} "
                f"{stats['n_theorems']:>8d}"
            )

        paired = report[tag]["delta_vs_full_paired"]
        if paired:
            print("\nPaired delta vs full (recommended):")
            for k, stats in paired.items():
                ci = stats["ci_95"]
                print(
                    f"  k={k}: Δ={stats['mean_delta']:+.4%} "
                    f"[{ci[0]:+.4%}, {ci[1]:+.4%}] "
                    f"(n={stats['n_theorems']}, "
                    f"better/worse/same="
                    f"{stats['n_better']}/{stats['n_worse']}/{stats['n_same']})"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze closed-loop p_success(k) outputs locally.")
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        help="Path to closed_loop_psuccess_results.json or checkpoint JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ANALYSIS_OUT,
        help=f"Output path for analysis JSON (default: {DEFAULT_ANALYSIS_OUT})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Bootstrap RNG seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP,
        help=f"Bootstrap samples (default: {DEFAULT_BOOTSTRAP})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input if args.input else _pick_default_input()
    input_path = input_path.resolve()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = _load_input(input_path)
    report = analyze(data, source_path=input_path, seed=args.seed, n_bootstrap=args.bootstrap)

    with output_path.open("w") as f:
        json.dump(report, f, indent=2)

    _print_summary(report)
    print(f"\nSaved analysis: {output_path}")


if __name__ == "__main__":
    main()
