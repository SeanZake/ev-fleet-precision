"""Combine the verified precision-certificate and joint-dispatch datasets."""
from collections import Counter
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from ..nature_style import apply_style, landed_report, panel

HERE = Path(__file__).resolve().parent
W, H = 504, 406
BITS = (4, 6, 8, 10, 12, 14)
TARGETS = ("J", "hJ")
TARGET_LABELS = ("J only", "h and J")
MODES = ("fixed", "joint")
POOLS = (("loose", "C101"), ("loose", "R101"), ("loose", "RC101"),
         ("medium", "C101"), ("medium", "R101"), ("tight", "C101"))
INK, FRAME, GRID = "#253748", "#8495A3", "#DFE6EB"
BLUE, PURPLE, TEAL, RUST = "#246C94", "#894D91", "#258578", "#AF533E"
THRESHOLD, REFERENCE = "#786359", "#84929F"
STATUS = {"Certified": TEAL, "Enumeration only": "#E4AE50", "Inferior state": RUST}
RETENTION = {"Exact": (TEAL, "o"), "Partial": (PURPLE, "o"), "Longer tie": (RUST, "D")}
FRACTIONS = {1/3: 13, .5: 19.5, 1: 39}
TRACES = (("#246C94", "o"), ("#BD7720", "s"), ("#70579B", "^"))
TOP_ROWS, BOTTOM_ROWS, ROW_HEIGHT = (312, 239), (103, 38), 54


def read_csv(name):
    with (HERE / "data" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verified_data():
    bounds = {(r["level"], r["case"], r["target"], int(r["bits"])): r
              for r in read_csv("precision-certificate-data.csv")}
    retention = {(r["mode"], r["level"], r["case"], r["target"], int(r["width"])): r
                 for r in read_csv("precision-source-data.csv")}
    gaps = {(r["target"], int(r["width"]), r["schedule"]): r
            for r in read_csv("rc101-energy-gaps.csv")}
    configurations = {(*pool, target, bit) for pool, target, bit in product(POOLS, TARGETS, BITS)}
    assert set(bounds) == configurations
    assert set(retention) == {(mode, *key) for mode, key in product(MODES, configurations)}
    for key, bound in bounds.items():
        record = retention["joint", *key]
        assert bound["original_optima"] == record["ref_opt_count"]
        assert bound["retained_optima"] == record["retained_count"]
        inferior = int(record["suboptimal_ground_count"]) + int(record["illegal_ground_count"])
        assert int(bound["inferior_ground_states"]) == inferior
        certified = Fraction(bound["ratio_exact"]) < 1
        assert bound["outcome"] == ("Certified" if certified else
                                    "Inferior state" if inferior else "Enumeration only")
    assert set(gaps) == set(product(TARGETS, BITS, ("Original optimum", "S1", "S2", "S3")))
    drive_losses = {float(r["extra_drive_min"]) for key, r in gaps.items()
                    if key[2] != "Original optimum"}
    assert len(drive_losses) == 1
    assert all(Fraction(gaps["hJ", 4, schedule]["energy_gap_exact"]) == 0
               for schedule in ("S1", "S2", "S3"))
    return bounds, retention, gaps, drive_losses.pop()


def label(fig, x, y, content, **style):
    return fig.text(x / W, y / H, content, va="center", **style)


def heading(fig, x, y, letter, title):
    label(fig, x, y, letter, fontweight="bold", fontsize=11.2)
    label(fig, x + 13, y, title, fontweight="bold", fontsize=10.4)


def axes_at(fig, x, y, w, *, height=ROW_HEIGHT, **options):
    axis = fig.add_axes((x / W, y / H, w / W, height / H), **options)
    for edge in axis.spines.values():
        edge.set_visible(True)
        edge.set_color(FRAME)
        edge.set_linewidth(.65)
    axis.minorticks_off()
    axis.tick_params(which="both", top=False, right=False, labeltop=False, labelright=False,
                     colors=FRAME, labelcolor=INK, length=2.3, pad=2.35)
    axis.set_axisbelow(True)
    return axis


def axis_legend(fig, x, y, handles, loc="center", columns=None):
    return fig.legend(handles=handles, loc=loc, bbox_to_anchor=(x / W, y / H),
                      ncol=columns or len(handles), fontsize=8.4, frameon=False,
                      borderaxespad=0, handlelength=1.12, handletextpad=.45,
                      columnspacing=.95, labelspacing=.8)


def plot_bounds(fig, bounds):
    heading(fig, 7, 396, "a", "Error bound relative to the energy gap")
    axis = axes_at(fig, 48, 239, 246, height=127)
    axis.set(xlim=(-.47, 5.47), ylim=(2.8e-4, 5.8), yscale="log")
    axis.set_xticks(range(len(BITS)), BITS)
    axis.set_yticks([.001, .01, .1, 1], ["0.001", "0.01", "0.1", "1"])
    axis.minorticks_off()
    axis.axhspan(1, 5.8, color="#FAEEE6", zorder=0)
    axis.yaxis.grid(True, linestyle=(0, (2, 2)), color=GRID, linewidth=.5)
    for boundary in range(len(BITS) - 1):
        axis.axvline(boundary + .5, color=GRID, linewidth=.55, zorder=1)
    axis.axhline(1, color=THRESHOLD, ls=(0, (3, 2)), linewidth=.85, zorder=2)

    values = {key: float(row["bound_over_gap"]) for key, row in bounds.items()}
    methods = {"J": (-.20, BLUE), "hJ": (.20, PURPLE)}
    markers = ("o", "s", "D", "^", "v", "P")
    pool_jitter = (-.105, -.061, .061, -.019, .021, .108)
    for target, (offset, colour) in methods.items():
        series = [[values[*pool, target, bit] for pool in POOLS] for bit in BITS]
        axis.boxplot(series, positions=[i + offset for i in range(len(BITS))],
                     widths=.28, capwidths=.14, patch_artist=True, manage_ticks=False,
                     whis=1.5, showfliers=False,
                     boxprops={"facecolor": mpl.colors.to_rgba(colour, .16),
                               "edgecolor": colour, "linewidth": .8},
                     medianprops={"color": colour, "linewidth": 1.4},
                     whiskerprops={"color": colour, "linewidth": .72},
                     capprops={"color": colour, "linewidth": .72}, zorder=2.4)

    for pool, marker, jitter in zip(POOLS, markers, pool_jitter):
        for index, bit in enumerate(BITS):
            xs = [index + methods[target][0] + jitter for target in TARGETS]
            ys = [values[*pool, target, bit] for target in TARGETS]
            axis.plot(xs, ys, color="#708290", alpha=.59, linewidth=.48, zorder=3)
            for x, y, target in zip(xs, ys, TARGETS):
                axis.scatter(x, y, s=15 if marker == "D" else 11.5, marker=marker,
                             facecolor=methods[target][1], edgecolor="white",
                             linewidth=.36, zorder=4)

    label(fig, 11, 302, "Bound / gap", ha="center", rotation=90)
    label(fig, 171, 220, "Input precision (bits)", ha="center")
    methods_key = [Rectangle((0, 0), 1, 1, edgecolor=colour,
                             facecolor=mpl.colors.to_rgba(colour, .16), linewidth=.8,
                             label=name)
                   for name, (_, colour) in zip(TARGET_LABELS, methods.values())]
    methods_key.append(Line2D([], [], color=THRESHOLD, ls=(0, (3, 2)), label="Threshold"))
    axis_legend(fig, 171, 378, methods_key)
    pools_key = [Line2D([], [], linestyle="none", marker=marker, markersize=4.0,
                        color="#4F6270", label=f"{level[0].upper()} {case}")
                 for marker, (level, case) in zip(markers, POOLS)]
    axis_legend(fig, 165, 203, pools_key)


def plot_certificate_counts(fig, bounds):
    heading(fig, 313, 396, "b", "Certificate and enumeration")
    for row, (target, name) in enumerate(zip(TARGETS, TARGET_LABELS)):
        y = TOP_ROWS[row]
        axis = axes_at(fig, 339, y, 154)
        label(fig, 416, y + ROW_HEIGHT + 9, name, ha="center", fontweight="bold")
        axis.set(xlim=(3.15, 14.85), ylim=(0, 6.28))
        axis.set_xticks(BITS)
        axis.set_yticks([0, 2, 4, 6])
        axis.tick_params(bottom=row == 1, labelbottom=row == 1)
        axis.yaxis.grid(True, linestyle=(0, (2, 2)), color=GRID, linewidth=.5)
        counts = [Counter(bounds[*pool, target, bit]["outcome"] for pool in POOLS) for bit in BITS]
        bottom = [0] * len(BITS)
        for category, colour in STATUS.items():
            heights = [counter[category] for counter in counts]
            axis.bar(BITS, heights, bottom=bottom, width=1.34, color=colour,
                     edgecolor="white", linewidth=.5, zorder=3)
            bottom = [base + increment for base, increment in zip(bottom, heights)]
        assert bottom == [6] * len(BITS)
    label(fig, 318, 302, "Candidate pools", ha="center", rotation=90)
    label(fig, 416, 220, "Input precision (bits)", ha="center")
    legend_handles = [Rectangle((0, 0), 1, 1, facecolor=colour, edgecolor="none",
                                label=category) for category, colour in STATUS.items()]
    fig.legend(handles=legend_handles, loc="center", bbox_to_anchor=(416 / W, 203 / H),
               ncol=3, fontsize=8.4, frameon=False, borderaxespad=0,
               handlelength=.55, handletextpad=.30, columnspacing=.50)


def plot_retention(fig, retention):
    heading(fig, 7, 186, "c", "Retention of original optima")
    columns = (56, 182)
    for x, name in zip(columns, TARGET_LABELS):
        label(fig, x + 56, 168, name, ha="center", fontweight="bold")
    for row, mode in enumerate(MODES):
        y = BOTTOM_ROWS[row]
        label(fig, 10, y + ROW_HEIGHT / 2, f"{mode.title()} dispatch", ha="center", rotation=90)
        for column, target in enumerate(TARGETS):
            axis = axes_at(fig, columns[column], y, 112)
            axis.set(xlim=(-.45, 5.45), ylim=(5.5, -.5))
            axis.set_xticks(range(len(BITS)), BITS)
            axis.set_yticks(range(len(POOLS)), [f"{level[0].upper()} {case}" for level, case in POOLS])
            axis.tick_params(bottom=row == 1, labelbottom=row == 1,
                             left=False, labelleft=column == 0, pad=3.0)
            axis.axhspan(-.5, 2.5, facecolor="#F1F7F7", zorder=0)
            axis.axhspan(4.5, 5.5, facecolor="#F4F1F8", zorder=0)
            axis.grid(axis="x", linestyle=(0, (1.3, 2.6)), color=GRID, linewidth=.45)
            for divider in (2.5, 4.5):
                axis.axhline(divider, color="#CBDAE1", linewidth=.52)
            for i, pool in enumerate(POOLS):
                for j, bit in enumerate(BITS):
                    record = retention[mode, *pool, target, bit]
                    colour, marker = RETENTION[record["display_status"]]
                    fraction = int(record["retained_count"]) / int(record["ref_opt_count"])
                    axis.scatter(j, i, s=FRACTIONS[fraction], marker=marker, facecolors=colour,
                                 edgecolors="white", linewidths=.48, zorder=3)
    label(fig, 175, 19, "Input precision (bits)", ha="center")
    markers = [Line2D([], [], ls="none", marker=marker, color=colour, markeredgecolor="white",
                      markersize=6.0, label=name) for name, (colour, marker) in RETENTION.items()]
    sizes = [Line2D([], [], ls="none", marker="o", color="#586B77",
                    markersize=area**.5, label=name)
             for (fraction, area), name in zip(FRACTIONS.items(), ("1/3", "1/2", "1"))]
    axis_legend(fig, 18, 7, markers, loc="center left")
    axis_legend(fig, 294, 7, sizes, loc="center right")


def plot_rc101(fig, gaps, loss):
    heading(fig, 313, 186, "d", "Loose RC101 energy gaps")
    row_bottoms = (BOTTOM_ROWS[0] + 6, BOTTOM_ROWS[1])
    for row, (target, name) in enumerate(zip(TARGETS, TARGET_LABELS)):
        y = row_bottoms[row]
        axis = axes_at(fig, 350, y, 144)
        label(fig, 422, y + ROW_HEIGHT + 8.5,
              name, ha="center", fontweight="bold")
        axis.set(xlim=(3.45, 14.6), ylim=(-.4, 5.5))
        axis.set_xticks(BITS)
        axis.set_yticks([0, 2, 4])
        axis.tick_params(bottom=row == 1, labelbottom=row == 1)
        axis.grid(axis="y", color=GRID, linewidth=.5)
        axis.axhline(0, color="#495D6C", linewidth=.75)
        axis.axhline(loss, color=REFERENCE, ls=(0, (3.5, 2.2)), linewidth=.75)
        if target == "hJ":
            axis.axvspan(3.56, 4.46, facecolor="#FAE8DF", zorder=0)
        for i, (colour, marker) in enumerate(TRACES):
            schedule = f"S{i+1}"
            axis.plot([bit + (i - 1) * .23 for bit in BITS],
                      [float(gaps[target, bit, schedule]["energy_gap"]) for bit in BITS],
                      color=colour, marker=marker, markersize=3.7, linewidth=.72,
                      markeredgecolor="white", markeredgewidth=.47)
    axes_midpoint = (row_bottoms[0] + ROW_HEIGHT + row_bottoms[-1]) / 2
    label(fig, 318, axes_midpoint, "Encoded energy gap", ha="center", rotation=90)
    label(fig, 422, 19, "Input precision (bits)", ha="center")
    handles = [Line2D([], [], color=colour, marker=marker, markersize=4,
                      markeredgecolor="white", label=f"S{i+1}")
               for i, (colour, marker) in enumerate(TRACES)]
    handles.append(Line2D([], [], color=REFERENCE, ls=(0, (3.5, 2.2)), label="Unrounded"))
    axis_legend(fig, 422, 7, handles)


def main():
    (HERE / "figures").mkdir(exist_ok=True)
    bounds, retention, gaps, loss = verified_data()
    spec = panel(placed_mm=W * 25.4 / 72, height_mm=H * 25.4 / 72, body_pt=8.5)
    apply_style(spec)
    mpl.rcParams.update({"font.family": "Times New Roman", "font.size": 8.6,
                         "xtick.labelsize": 8.4, "ytick.labelsize": 8.4,
                         "text.color": INK, "axes.labelcolor": INK,
                         "pdf.fonttype": 42, "svg.fonttype": "none",
                         "savefig.bbox": None, "savefig.facecolor": "white"})
    fig = plt.figure(figsize=spec.figsize)
    plot_bounds(fig, bounds)
    panel_a_artists = set(fig.get_children())
    plot_certificate_counts(fig, bounds)
    plot_retention(fig, retention)
    plot_rc101(fig, gaps, loss)
    fig.canvas.draw()
    assert len(fig.axes) == 9
    for axis in fig.axes:
        assert all(spine.get_visible() for spine in axis.spines.values())
        assert all(not (t.tick2line.get_visible() or t.label2.get_visible())
                   for t in axis.xaxis.get_major_ticks() + axis.yaxis.get_major_ticks())
    assert not landed_report(fig, spec)[1]
    for extension in ("pdf", "svg", "png"):
        fig.savefig(HERE / "figures" / f"precision-combined.{extension}", dpi=600)
    for artist in set(fig.get_children()) - panel_a_artists:
        artist.set_visible(False)
    crop_a = Bbox.from_extents(0, 195 / 72, 314 / 72, H / 72)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(HERE / "figures" / f"precision-panel-a.{extension}", bbox_inches=crop_a, dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()

