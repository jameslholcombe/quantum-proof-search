#!/usr/bin/env python3
"""
Single-panel break-even plot (all proofs pooled) for:

    sqrt(p_k / p_full) > (2 C_prep(k) + C_V) / (2 C_prep(full) + C_V)

This is the clean "punchline" figure. Depth heterogeneity can be
reported in text/tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).parent
DEFAULT_INPUT = SCRIPT_DIR / "results" / "closed_loop_psuccess_results.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "results" / "closed_loop_break_even_aggregate.png"
DEFAULT_DATA_OUTPUT = SCRIPT_DIR / "results" / "closed_loop_break_even_aggregate_data.json"
DEFAULT_BOOTSTRAP = 5000
DEFAULT_SEED = 42


def _pick_input(path_arg: Path | None) -> Path:
    if path_arg is not None:
        return path_arg.resolve()
    if DEFAULT_INPUT.exists():
        return DEFAULT_INPUT.resolve()
    ckpts = sorted((SCRIPT_DIR / "results").glob("closed_loop_psuccess_checkpoint*.json"))
    if ckpts:
        return max(ckpts, key=lambda p: p.stat().st_mtime).resolve()
    raise FileNotFoundError("No closed-loop results/checkpoint JSON found; pass --input.")


def _load(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = json.load(f)
    if "config" not in data or "results" not in data:
        raise ValueError(f"Malformed closed-loop JSON: {path}")
    return data


def _attempts(row: dict[str, Any], k: str) -> int:
    return int(row.get("k_results", {}).get(k, {}).get("attempts", 0))


def _rate(row: dict[str, Any], k: str) -> float:
    return float(row.get("k_results", {}).get(k, {}).get("success_rate", 0.0))


def _complete_rows(rows: list[dict[str, Any]], k_levels: list[str]) -> list[dict[str, Any]]:
    return [r for r in rows if all(_attempts(r, k) > 0 for k in k_levels)]


def _cprep_proxy(k: int, d_ref: int, b_eff: float) -> float:
    # Proxy: C_prep(k)=d*b_eff^(min(k,d-1)+1), C_prep(full)=d*b_eff^d.
    k_eff = min(k, max(d_ref - 1, 0))
    return float(d_ref * (b_eff ** (k_eff + 1)))


def _required_retention(k: str, d_ref: int, b_eff: float, c_v: float) -> float:
    if k == "full":
        return 1.0
    k_int = int(k)
    c_k = _cprep_proxy(k_int, d_ref=d_ref, b_eff=b_eff)
    c_full = _cprep_proxy(d_ref - 1, d_ref=d_ref, b_eff=b_eff)
    return float((2.0 * c_k + c_v) / (2.0 * c_full + c_v))


def _bootstrap_retention_ci(
    p_k: np.ndarray,
    p_full: np.ndarray,
    seed: int,
    n_bootstrap: int,
) -> tuple[float, float, float]:
    if len(p_k) == 0 or len(p_full) == 0:
        return float("nan"), float("nan"), float("nan")

    rng = np.random.RandomState(seed)
    n = len(p_k)
    vals = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        mean_k = float(np.mean(p_k[idx]))
        mean_full = float(np.mean(p_full[idx]))
        if mean_full <= 0:
            vals.append(np.nan)
        elif mean_k <= 0:
            vals.append(0.0)
        else:
            vals.append(np.sqrt(mean_k / mean_full))
    arr = np.array([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _point_label(k: str) -> str:
    return "full" if k == "full" else k


def build_series(
    rows: list[dict[str, Any]],
    x_levels: list[str],
    d_ref: int,
    b_eff: float,
    c_v: float,
    seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    p_full = np.array([_rate(r, "full") for r in rows], dtype=np.float64)

    observed = []
    ci_lo = []
    ci_hi = []
    required = []
    beneficial = []

    for idx, k in enumerate(x_levels):
        if k == "full":
            obs = 1.0
            lo = 1.0
            hi = 1.0
        else:
            p_k = np.array([_rate(r, k) for r in rows], dtype=np.float64)
            obs, lo, hi = _bootstrap_retention_ci(
                p_k=p_k,
                p_full=p_full,
                seed=seed + 43 * (idx + 1),
                n_bootstrap=n_bootstrap,
            )
        req = _required_retention(k, d_ref=d_ref, b_eff=b_eff, c_v=c_v)
        observed.append(obs)
        ci_lo.append(lo)
        ci_hi.append(hi)
        required.append(req)
        beneficial.append(None if k == "full" else bool(obs > req))

    return {
        "x_levels": x_levels,
        "observed_retention": observed,
        "observed_ci_95": list(zip(ci_lo, ci_hi)),
        "required_retention": required,
        "beneficial": beneficial,
        "n_theorems": len(rows),
        "d_ref": d_ref,
        "b_eff": b_eff,
        "c_v": c_v,
    }


def make_plot(series: dict[str, Any], output_path: Path) -> None:
    x_levels = series["x_levels"]
    x = np.arange(len(x_levels))
    obs = np.array(series["observed_retention"], dtype=np.float64)
    req = np.array(series["required_retention"], dtype=np.float64)
    ci = np.array(series["observed_ci_95"], dtype=np.float64)
    lo = ci[:, 0]
    hi = ci[:, 1]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    ax.plot(x, req, color="black", ls="--", lw=1.2, label="Break-even threshold $\\tau_k$")
    ax.plot(x, obs, color="black", marker="o", markersize=5, lw=1.4,
            label="Observed $\\sqrt{p_k / p_{\\mathrm{full}}}$")
    if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
        ax.fill_between(x, lo, hi, color="black", alpha=0.12, label="95% bootstrap CI")

    ax.set_xticks(x)
    ax.set_xticklabels([_point_label(k) for k in x_levels])
    ax.set_xlabel("Context level $k$")
    ax.set_ylabel("$\\sqrt{p_k\\, /\\, p_{\\mathrm{full}}}$")
    ax.set_ylim(0.0, max(1.12, float(np.nanmax(np.concatenate([obs, req]))) * 1.12))

    ax.legend(loc="lower right", fontsize=9, frameon=True, edgecolor="0.8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-panel pooled break-even plot for closed-loop truncation.")
    parser.add_argument("input", nargs="?", type=Path, help="Closed-loop results/checkpoint JSON.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output figure path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--data-output",
        type=Path,
        default=DEFAULT_DATA_OUTPUT,
        help=f"Output JSON with plotted values (default: {DEFAULT_DATA_OUTPUT})",
    )
    parser.add_argument("--b-eff", type=float, default=2.1, help="b_eff for C_prep proxy (default: 2.1)")
    parser.add_argument("--c-v", type=float, default=1e6, help="C_V for threshold (default: 1e6)")
    parser.add_argument(
        "--d-ref",
        type=int,
        default=None,
        help="Reference depth d for C_prep proxy. Default: rounded mean depth of pooled rows.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Bootstrap seed (default: {DEFAULT_SEED})")
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP,
        help=f"Bootstrap samples (default: {DEFAULT_BOOTSTRAP})",
    )
    parser.add_argument(
        "--exclude-full",
        action="store_true",
        help="Exclude the full-context baseline point from the x-axis.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = _pick_input(args.input)
    data = _load(input_path)

    k_levels = [str(k) for k in data["config"]["k_levels"]]
    non_full = [k for k in k_levels if k != "full"]
    non_full = sorted(non_full, key=lambda s: int(s))
    x_levels = non_full if args.exclude_full else non_full + ["full"]

    rows = _complete_rows(data["results"], k_levels)
    if not rows:
        raise RuntimeError("No theorem rows complete across all k levels in input.")

    d_ref = args.d_ref
    if d_ref is None:
        mean_depth = float(np.mean([int(r["depth"]) for r in rows]))
        d_ref = max(1, int(round(mean_depth)))

    series = build_series(
        rows=rows,
        x_levels=x_levels,
        d_ref=d_ref,
        b_eff=args.b_eff,
        c_v=args.c_v,
        seed=args.seed,
        n_bootstrap=args.bootstrap,
    )

    output_path = args.output.resolve()
    make_plot(series=series, output_path=output_path)

    data_output = args.data_output.resolve()
    data_output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"source": str(input_path), "series": series}
    with data_output.open("w") as f:
        json.dump(payload, f, indent=2)

    print(f"Source rows (complete across k): {len(rows)}")
    print(f"d_ref used for C_prep proxy: {d_ref}")
    print(f"Saved plot: {output_path}")
    print(f"Saved plot data: {data_output}")


if __name__ == "__main__":
    main()
