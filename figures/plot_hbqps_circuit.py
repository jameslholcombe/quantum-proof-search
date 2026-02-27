#!/usr/bin/env python3
"""
Generate the HBQPS circuit diagram (Figure 1) for the paper.

Panel (a): State preparation A_pi — layer-by-layer controlled unitaries.
Panel (b): One Grover iteration — A_pi, O_V, A_pi^{-1}, S_0.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SCRIPT_DIR = Path(__file__).parent
OUTPUT_PNG = SCRIPT_DIR / "hbqps_circuit.png"
OUTPUT_PDF = SCRIPT_DIR / "hbqps_circuit.pdf"


def _draw_wire(ax, y, x0, x1, **kwargs):
    ax.plot([x0, x1], [y, y], color="black", lw=0.8, solid_capstyle="butt", **kwargs)


def _draw_gate(ax, x, y, label, width=0.6, height=0.5):
    rect = FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0.05", facecolor="white", edgecolor="black", lw=1.0,
        zorder=4,
    )
    ax.add_patch(rect)
    ax.text(x, y, label, ha="center", va="center", fontsize=9, zorder=5)


def _draw_control(ax, x, y_ctrl, y_tgt):
    ax.plot(x, y_ctrl, "o", color="black", markersize=5, zorder=5)
    ax.plot([x, x], [y_ctrl, y_tgt], color="black", lw=0.8, zorder=3)


def _draw_wide_gate(ax, x, y_top, y_bot, label, width=0.9):
    height = y_top - y_bot + 0.6
    rect = FancyBboxPatch(
        (x - width / 2, y_bot - 0.3), width, height,
        boxstyle="round,pad=0.05", facecolor="white", edgecolor="black", lw=1.0,
        zorder=4,
    )
    ax.add_patch(rect)
    mid = (y_top + y_bot) / 2
    ax.text(x, mid, label, ha="center", va="center", fontsize=10, zorder=5)


def panel_a(ax):
    """State preparation A_pi: layer-by-layer controlled unitaries."""
    # Wire positions (y-coordinates, top to bottom)
    wires = {1: 3.0, 2: 2.0, 3: 1.0, "d": 0.0}
    x_start = 0.0
    x_end = 6.5

    # Draw wires
    for label, y in wires.items():
        _draw_wire(ax, y, x_start, x_end)

    # Wire labels (left side)
    for label, y in wires.items():
        if label == "d":
            ax.text(x_start - 0.15, y, r"$|0\rangle_d$", ha="right", va="center", fontsize=10)
        else:
            ax.text(x_start - 0.15, y, rf"$|0\rangle_{label}$", ha="right", va="center", fontsize=10)

    # Output labels (right side)
    for label, y in wires.items():
        if label == "d":
            ax.text(x_end + 0.15, y, r"$|\tau_d\rangle$", ha="left", va="center", fontsize=10)
        else:
            ax.text(x_end + 0.15, y, rf"$|\tau_{label}\rangle$", ha="left", va="center", fontsize=10)

    # Dots between wire 3 and wire d
    for dot_y in [0.65, 0.5, 0.35]:
        ax.plot(x_start + 3.0, dot_y, ".", color="black", markersize=3)
        # Also dots at input/output
        ax.plot(x_start - 0.5, dot_y, ".", color="black", markersize=3)
        ax.plot(x_end + 0.5, dot_y, ".", color="black", markersize=3)

    # Gate positions
    gate_x = {1: 1.2, 2: 2.6, 3: 4.0, "d": 5.5}

    # U_1: unconditional on wire 1
    _draw_gate(ax, gate_x[1], wires[1], r"$U_1$")

    # U_2: controlled on wire 1, target wire 2
    _draw_gate(ax, gate_x[2], wires[2], r"$U_2$")
    _draw_control(ax, gate_x[2], wires[1], wires[2] + 0.25)

    # U_3: controlled on wires 1,2, target wire 3
    _draw_gate(ax, gate_x[3], wires[3], r"$U_3$")
    _draw_control(ax, gate_x[3], wires[1], wires[3] + 0.25)
    _draw_control(ax, gate_x[3], wires[2], wires[3] + 0.25)

    # U_d: controlled on all previous, target wire d
    _draw_gate(ax, gate_x["d"], wires["d"], r"$U_d$")
    _draw_control(ax, gate_x["d"], wires[1], wires["d"] + 0.25)
    _draw_control(ax, gate_x["d"], wires[2], wires["d"] + 0.25)
    _draw_control(ax, gate_x["d"], wires[3], wires["d"] + 0.25)

    # Dots on control line between wire 3 and wire d for U_d
    for dot_y in [0.65, 0.5, 0.35]:
        ax.plot(gate_x["d"], dot_y, ".", color="black", markersize=3)

    ax.set_xlim(-1.2, 7.3)
    ax.set_ylim(-0.7, 3.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) State preparation $A_\\pi = U_d \\cdots U_2 \\, U_1$",
                 fontsize=11, pad=10)


def panel_b(ax):
    """One Grover iteration: A_pi, O_V, A_pi^{-1}, S_0."""
    # Two wire bundles: tactic registers (bundled) and ancilla
    y_tac = 1.5   # tactic bundle
    y_anc = 0.3   # ancilla
    x_start = 0.0
    x_end = 8.0

    # Draw tactic bundle (double line to indicate multi-qubit)
    sep = 0.08
    _draw_wire(ax, y_tac + sep, x_start, x_end)
    _draw_wire(ax, y_tac - sep, x_start, x_end)

    # Draw ancilla wire
    _draw_wire(ax, y_anc, x_start, x_end)

    # Labels
    ax.text(x_start - 0.15, y_tac, r"$|0\rangle^{\otimes d}$",
            ha="right", va="center", fontsize=10)
    ax.text(x_start - 0.15, y_anc, r"$|{-}\rangle$",
            ha="right", va="center", fontsize=10)

    # Brace showing the repeat
    ax.annotate("", xy=(1.0, 2.3), xytext=(7.0, 2.3),
                arrowprops=dict(arrowstyle="<->", lw=1.0, color="black"))
    ax.text(4.0, 2.5, r"repeat $O(1/\sqrt{p_{\mathrm{success}}})$ times",
            ha="center", va="bottom", fontsize=9)

    # Gates spanning both wire bundles
    gate_positions = [
        (1.5, r"$A_\pi$"),
        (3.0, r"$O_V$"),
        (4.7, r"$A_\pi^{-1}$"),
        (6.2, r"$S_0$"),
    ]

    for gx, label in gate_positions:
        _draw_wide_gate(ax, gx, y_tac, y_anc, label, width=1.0)

    ax.set_xlim(-1.2, 8.5)
    ax.set_ylim(-0.4, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "(b) One Grover iteration of HBQPS",
        fontsize=11, pad=10,
    )


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "text.usetex": False,
    })

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 3.2))

    panel_a(ax_a)
    panel_b(ax_b)

    fig.tight_layout(w_pad=2.0)

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
