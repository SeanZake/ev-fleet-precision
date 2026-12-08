"""Figure 2: charge feasibility, empirical marginals, and dispatch optima."""
from collections import Counter
import csv
from fractions import Fraction
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from ..nature_style import apply_style, landed_report, panel
from .recover_combinations import CASES, LEVELS, OUT

ROOT = Path(__file__).resolve().parent
W, H = 238.5, 365
INK, MUTED, FRAME, GRID = "#253748", "#516474", "#8C9DAA", "#E2E9ED"
PRESSURE = {"loose": "#246C94", "medium": "#AC6522", "tight": "#81518E"}
FEASIBLE = "#18796C"
AREA = 4.4


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def label(fig, x, y, value, **style):
    return fig.text(x / W, y / H, value, va="center", **style)


def header(fig, y, letter, title):
    label(fig, 6, y, letter, fontweight="bold", fontsize=11)
    label(fig, 19, y, title, fontweight="bold", fontsize=10)


def frame(fig, x, y, w, h, **kwargs):
    axis = fig.add_axes((x / W, y / H, w / W, h / H), **kwargs)
    for spine in axis.spines.values():
        spine.set_color(FRAME)
        spine.set_linewidth(.6)
    axis.tick_params(top=False, right=False, colors=MUTED, length=2, pad=2.2)
    axis.set_axisbelow(True)
    return axis


OUTCOMES = ("F", "J", "X")


def correspondence(summary):
    """Fit symmetric correspondence analysis to mutually exclusive counts."""
    profile_keys = [(level, outcome) for level in LEVELS for outcome in OUTCOMES]
    table = np.zeros((len(CASES), len(profile_keys)), dtype=int)
    for i, case in enumerate(CASES):
        for j, level in enumerate(LEVELS):
            row = summary[level, case]
            fixed, joint, all_cover = (int(row[k]) for k in
                ("fixed_feasible", "joint_feasible", "coverage"))
            assert 0 <= fixed <= joint <= all_cover
            table[i, 3*j:3*j+3] = fixed, joint-fixed, all_cover-joint
    assert table.sum() == 82
    proportions = table / table.sum()
    row_mass, column_mass = proportions.sum(axis=1), proportions.sum(axis=0)
    assert all(row_mass > 0) and all(column_mass > 0)
    expected = np.outer(row_mass, column_mass)
    residual = (proportions - expected) / np.sqrt(expected)
    u, singular, vh = np.linalg.svd(residual, full_matrices=False)
    scale = np.sqrt(singular[:2])
    case_scores = u[:, :2] * scale / np.sqrt(row_mass[:, None])
    outcome_scores = vh[:2, :].T * scale / np.sqrt(column_mass[:, None])
    anchors = [CASES.index("C101"), CASES.index("R101")]
    signs = np.sign(case_scores[anchors, [0, 1]])
    assert all(signs != 0)
    case_scores *= signs
    outcome_scores *= signs
    inertia = 100 * singular[:2]**2 / np.sum(singular**2)

    with (OUT / "correspondence-counts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["instance", *(level[0].upper()+outcome for level, outcome in profile_keys)])
        writer.writerows((case, *row) for case, row in zip(CASES, table))
    with (OUT / "correspondence-scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kind", "label", "CA1", "CA2"))
        writer.writerows(("instance", case, *score) for case, score in zip(CASES, case_scores))
        writer.writerows(("outcome", level[0].upper()+outcome, *score)
                         for (level, outcome), score in zip(profile_keys, outcome_scores))
    return case_scores, outcome_scores, inertia, table, profile_keys


def profile_biplot(fig, summary):
    header(fig, 355, "a", "Feasibility profiles")
    cases, outcomes, inertia, table, keys = correspondence(summary)
    ax = frame(fig, 36.5, 213, 190, 125.5)
    ax.set(xlim=(-1.95, 2.32), ylim=(-1.52, 1.30), aspect="equal")
    ax.set_xticks((-1, 0, 1, 2))
    ax.set_yticks((-1, 0, 1))
    for draw_line in (ax.axhline, ax.axvline):
        draw_line(0, color="#C7D1D9", linestyle=(0, (2.1, 2.1)), linewidth=.58,
                  zorder=0)
    label(fig, 131.5, 192.5, f"CA1 ({inertia[0]:.1f}%)", ha="center", fontsize=8.5)
    label(fig, 10, 276, f"CA2 ({inertia[1]:.1f}%)", ha="center", rotation=90, fontsize=8.5)

    # Reuse a single arrow for exactly proportional count columns.
    groups = {}
    for i, (level, outcome) in enumerate(keys):
        profile = tuple(Fraction(int(value), int(table[:, i].sum())) for value in table[:, i])
        short = level[0].upper()+outcome
        if profile not in groups:
            groups[profile] = (outcomes[i], [])
        else:
            assert np.allclose(groups[profile][0], outcomes[i], atol=1e-12)
        groups[profile][1].append(short)
    outcome_offsets = {"LF": (4, -3, "left"), "LJ": (4, 2, "left"),
                       "LX": (4, -4, "left"), "MF": (4, 2, "left"),
                       "MJ": (3, -3, "left"), "MX": (-5, 2, "right"),
                       "TX": (4, -2, "left")}
    for xy, tags in groups.values():
        dx, dy, align = outcome_offsets[tags[0]]
        ax.annotate("", xy=xy, xytext=(0, 0),
                    arrowprops={"arrowstyle": "-|>", "color": "#B27668", "lw": .68,
                                "mutation_scale": 5.8, "shrinkA": 0, "shrinkB": 0},
                    zorder=1.5)
        ax.annotate("/".join(tags), xy, xytext=(dx, dy), textcoords="offset points",
                    ha=align, va="center", fontsize=7.1, color="#934A3C", zorder=4)

    case_offsets = {"C101": (-4, -16, "right"), "C102": (-4, 5, "right"),
                    "R101": (-5, 4, "right"), "R102": (-4, -3, "right"),
                    "RC101": (-2, 15, "right"), "RC102": (-4, -4, "right")}
    families = {"C": "#246C94", "R": "#75589A", "RC": "#18796C"}
    for case, xy in zip(CASES, cases):
        dx, dy, align = case_offsets[case]
        colour = families[case.rstrip("0123456789")]
        ax.scatter(*xy, s=19, facecolor=colour if case.endswith("101") else "white",
                   edgecolor=colour, linewidth=.8, zorder=3)
        ax.annotate(case, xy, xytext=(dx, dy), textcoords="offset points",
                    ha=align, va="center", fontsize=8, color=colour, fontweight="bold", zorder=4)


def combination_scatter(fig, combinations):
    header(fig, 179, "b", "Driving time and charging conflicts")
    counts = Counter((r["level"], float(r["excess_min"]), int(r["contested_slots"]))
                     for r in combinations)
    assert counts.total() == len(combinations)
    values = sorted({x for _, x, _ in counts})
    slots = sorted({y for _, _, y in counts})
    axis = frame(fig, 41, 48, 145, 90)
    top = frame(fig, 41, 142, 145, 21, sharex=axis)
    right = frame(fig, 190, 48, 40, 90, sharey=axis)
    axis.set(xlim=(-1.4, max(values) + 1.7), ylim=(-.52, max(slots) + .52))
    axis.set_xticks([0, 5, 10, 15, 20, 25])
    axis.set_yticks(slots)
    top.tick_params(bottom=False, labelbottom=False)
    right.tick_params(left=False, labelleft=False)
    top.set_ylim(0, 57)
    top.set_yticks([0, 50])
    right.set_xlim(0, 25.5)
    right.set_xticks([0, 10, 20])
    axis.axhspan(-.51, .5, color="#EAF4F0", zorder=0)
    axis.yaxis.grid(True, color=GRID, linewidth=.55, linestyle=(0, (2, 2)))
    by_time = [0] * len(values)
    by_slot = [0] * len(slots)
    for (level, colour), offset in zip(PRESSURE.items(), (-.27, 0, .27)):
        observations = [(x, y + offset, n) for (group, x, y), n in sorted(counts.items())
                        if group == level]
        x, y, n = zip(*observations)
        axis.scatter(x, y, s=[AREA*number for number in n], color=colour, alpha=.94,
                     linewidth=.34, edgecolors="white", zorder=3)
        freq_x = [sum(counts[level, x, slot] for slot in slots) for x in values]
        freq_y = [sum(counts[level, x, slot] for x in values) for slot in slots]
        top.bar(values, freq_x, width=.86, bottom=by_time, color=colour, linewidth=0)
        right.barh(slots, freq_y, height=.63, left=by_slot, color=colour, linewidth=0)
        by_time = list(map(sum, zip(by_time, freq_x)))
        by_slot = list(map(sum, zip(by_slot, freq_y)))
    assert sum(by_time) == sum(by_slot) == len(combinations)
    assert by_slot[0] == sum(int(r["contested_slots"]) == 0 for r in combinations)
    label(fig, 9, 93, "Contested charger slots", rotation=90, ha="center", fontsize=8.5)
    label(fig, 116, 28, "Excess over fastest full-coverage plan (min)", ha="center", fontsize=8.5)
    label(fig, 210, 146, f"n = {len(combinations)}", ha="center", fontsize=8.4)
    method_key = [Line2D([], [], marker="o", linestyle="none", markersize=4.1,
                         color=colour, label=level.title()) for level, colour in PRESSURE.items()]
    size_key = [Line2D([], [], marker="o", linestyle="none", markersize=(AREA*count)**.5,
                       color=MUTED, label=str(count)) for count in (1, 5, 10)]
    for handles, x, alignment in ((method_key, 9, "left"), (size_key, 230, "right")):
        fig.legend(handles=handles, loc=f"center {alignment}", bbox_to_anchor=(x/W, 14/H),
                   ncol=3, borderaxespad=0, handlelength=.63, handletextpad=.32,
                   columnspacing=.9, frameon=False, fontsize=8.3)


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    summary = {(r["level"], r["case"]): r for r in read("local-pool-summary.csv")}
    combinations = read("full-coverage-combinations.csv")
    assert len(summary) == 18 and len(combinations) == 82
    spec = panel(placed_mm=W*25.4/72, height_mm=H*25.4/72, body_pt=9)
    apply_style(spec)
    mpl.rcParams.update({"font.family": "Times New Roman", "font.size": 8.5,
                         "text.color": INK, "xtick.labelsize": 8.1, "ytick.labelsize": 8.1,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "savefig.bbox": None, "savefig.facecolor": "white"})
    fig = plt.figure(figsize=spec.figsize)
    profile_biplot(fig, summary)
    combination_scatter(fig, combinations)
    fig.canvas.draw()
    assert not landed_report(fig, spec)[1]
    for extension in ("pdf", "svg", "png"):
        fig.savefig(ROOT / "figures" / f"local-pool-transfer-optima.{extension}", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()

