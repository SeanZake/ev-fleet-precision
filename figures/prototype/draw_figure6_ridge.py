"""Figure 6: compare the raw and post-sweep energy distributions with ridgelines."""

import argparse
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np

from .energy_data import compute, export_data, transform
from ..nature_style import apply_style, landed_report, panel

WIDTH, HEIGHT = 88, 94
INK, MUTED, RULE = "#142B3B", "#526975", "#DCE6EA"
RAW = ("#EDF4FC", "#327DD0", "#194B80")
FLIP = ("#E9F7F3", "#11A78C", "#096E5D")
BANDWIDTH = .20
TONES = 20


def ridge(ax, data, y, style, limits):
    """Use a common bandwidth on the plotted scale and a within-ridge colour scale."""
    values = transform(data)
    left = max(limits[0], float(values.min()) - 4 * BANDWIDTH)
    right = min(limits[1], float(values.max()) + 4 * BANDWIDTH)
    grid = np.linspace(left, right, 400)
    z = (grid[:, None] - values[None, :]) / BANDWIDTH
    pdf = np.mean(np.exp(-.5 * z*z), axis=1)
    ratio = pdf / pdf.max()
    top = y + .245 * ratio
    light, vivid, edge = style
    shades = LinearSegmentedColormap.from_list("ridge_shades", (light, vivid))
    ax.fill_between(grid, y, top, color=light, linewidth=0, zorder=2)
    tone = np.minimum(TONES - 1, np.floor(TONES * (ratio[:-1] + ratio[1:]) / 2)).astype(int)
    start = 0
    for level, run in groupby(tone):
        stop = start + sum(1 for _ in run)
        # Extend beneath the next band by one grid cell to avoid PDF hairlines.
        window = slice(start, stop + 2)
        ax.fill_between(grid[window], y, top[window],
                        facecolor=shades(level / (TONES - 1)), linewidth=0,
                        antialiased=False, zorder=2.1)
        start = stop

    ax.plot(grid, top, color=edge, lw=.51, solid_capstyle="round", zorder=3)
    q1, median, q3 = transform(np.quantile(data, [.25, .5, .75]))
    ax.plot([q1, q3], [y + .017]*2, color=edge, lw=1.35, solid_capstyle="round", zorder=5)
    ax.vlines(median, y + .002, y + .054, color="white", lw=1.45, zorder=6)
    ax.vlines(median, y - .010, y + .066, color=edge, lw=.65, zorder=7)


def plot(groups, out):
    spec = panel(placed_mm=WIDTH, height_mm=HEIGHT, draw_scale=1)
    apply_style(spec)
    plt.rcParams.update({
        "font.family": "Times New Roman", "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": MUTED, "xtick.color": MUTED, "axes.linewidth": .55,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    fig.text(5/WIDTH, 89.3/HEIGHT, "Energy distributions", fontsize=10.5, weight="bold")
    handles = [
        Patch(facecolor=RAW[1], edgecolor=RAW[2], linewidth=.45, label="Raw CIM"),
        Patch(facecolor=FLIP[1], edgecolor=FLIP[2], linewidth=.45, label="After flip sweep"),
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(5/WIDTH, 83.2/HEIGHT),
               ncol=2, frameon=False, fontsize=8.4, handlelength=1.05,
               handletextpad=.4, columnspacing=1.25, borderaxespad=0)

    ax = fig.add_axes([5/WIDTH, 12.4/HEIGHT, 78.7/WIDTH, 65.7/HEIGHT])
    limits = tuple(transform([-.44, 90]))
    ax.set(xlim=limits, ylim=(-.50, 3.59))
    ax.axvspan(limits[0], 0, facecolor="#FCF3EB", edgecolor="none", zorder=0)
    ax.axvline(0, color="#8596A2", lw=.65, ls=(0, (2, 2.2)), zorder=4)
    for y in (.56, 1.56, 2.56):
        ax.axhline(y, color=RULE, lw=.55, zorder=1)
    for i, ((case, width), rows) in enumerate(groups.items()):
        cy = 3 - i
        raw = np.array([r["raw_gap"] for r in rows])
        flip = np.array([r["post_flip_gap"] for r in rows])
        raw_n, post_n = np.count_nonzero(raw < 0), np.count_nonzero(flip < 0)
        assert (raw_n, post_n) == (sum(r["raw_below"] for r in rows),
                                   sum(r["post_flip_below"] for r in rows))
        print(f"{case} {width} bits: {raw_n} -> {post_n} of {len(rows)}"
              f" | raw limits {raw.min():.8f}, {raw.max():.8f}"
              f" | median {np.median(raw):.8f} -> {np.median(flip):.8f}")
        ax.text(.003, cy + .43, f"{case} · {width} bits", transform=ax.get_yaxis_transform(),
                fontsize=9.15, weight="bold", va="center")
        ax.text(.999, cy + .43, f"{raw_n} → {post_n} / {len(rows)}",
                transform=ax.get_yaxis_transform(), fontsize=8.5, ha="right", va="center",
                color="#914624" if post_n else MUTED)
        ridge(ax, raw, cy + .010, RAW, limits)
        ridge(ax, flip, cy - .341, FLIP, limits)
        if case == "RC101" and width == 14:
            x = transform(raw.max())
            ax.vlines(x, cy + .005, cy + .078, color=RAW[2], lw=1.0, zorder=6)
            ax.text(x - .08, cy + .103, f"{raw.max():.1f}",
                    color=RAW[2], fontsize=7.8, ha="right", va="bottom")
    ax.set_xticks(transform([-.3, 0, .1, 1, 10, 60]), ["−0.3", "0", "0.1", "1", "10", "60"])
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=8.4, length=2.25, pad=2.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("QUBO energy minus the feasible minimum", fontsize=8.5, labelpad=3.4)
    landed_report(fig, spec)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"fig_energy_redesign.{ext}", dpi=450,
                    bbox_inches=fig.bbox_inches, facecolor="white")
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--project", type=Path)
    args = cli.parse_args()
    out = Path(__file__).resolve().parent
    groups = compute(args.archive, args.project or args.archive.parent.parent)
    assert [len(rows) for rows in groups.values()] == [100, 100, 98, 100]
    export_data(groups, out)
    plot(groups, out)


if __name__ == "__main__":
    main()

