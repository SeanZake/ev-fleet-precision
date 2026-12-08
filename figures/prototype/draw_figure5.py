"""Figure 5: paired effects of the single-bit sweep on hardware candidates."""

import argparse
from collections import Counter
import csv
import json
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from ..nature_style import panel, apply_style, landed_report

INK, MUTED, GRID = "#172D3D", "#4E6471", "#DCE6EA"
BETTER, EQUAL, WORSE = "#247E8E", "#9CAEB6", "#B35030"
BG = "#FBFCFC"
METRICS = ("Vehicles off target", "Missing customers", "Repeated customers", "Slot conflicts")
FIELDS = ("vehicles", "missing", "repeated", "slots")
MATRIX_ORDER = (("R101", 8), ("R101", 14), ("RC101", 8), ("RC101", 14))
GAIN_SOFTNESS = .025
CHANGE_MAX = 24
CMAP = LinearSegmentedColormap.from_list("change", [BETTER, "#F4F6F6", WORSE], N=257)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def keys(row):
    return int(row["rep"]), int(row["candidate_index"])


def constraint_counts(bits, pool):
    routes = [r for r, x in zip(pool["candidates"], bits) if x]
    vehicles = Counter(r["vehicle"] for r in routes)
    customers = Counter(j for r in routes for j in r["route"])
    slots = Counter(tuple(s) for r in routes for s in r["slots"])
    return np.array([
        sum(vehicles[v] != 1 for v in range(1, pool["vehicles"] + 1)),
        sum(customers[j] == 0 for j in range(1, 26)),
        sum(customers[j] > 1 for j in range(1, 26)),
        sum(n > 1 for n in slots.values()),
    ], dtype=int)


def decode(archive, project):
    groups = {}
    for case, width in MATRIX_ORDER:
        matrix_id = f"{case}_ALNS100_J{width:02}"
        folder = archive / matrix_id
        swept = archive / "postprocessing_flip_sweep" / matrix_id
        matrix = np.loadtxt(folder / f"{matrix_id}_input_Q.csv", delimiter=",")
        assert np.array_equal(matrix, np.loadtxt(project / "UPLOAD" / f"{matrix_id}.csv", delimiter=","))
        pool = json.loads((project / "results" / case / "pool.json").read_text(encoding="utf-8"))
        n = len(pool["candidates"])
        metadata = csv_rows(swept / f"{matrix_id}_flip_sweep_candidates.csv")
        original = csv_rows(folder / f"{matrix_id}_candidates.csv")
        raw_keys = {keys(r): r for r in original}
        assert len(raw_keys) == len(original) == len(metadata)
        post = csv_rows(swept / f"{matrix_id}_binary_after_flip_sweep.csv")
        assert len(post) == len(metadata)
        paired_bits = {keys(r): np.array([int(x[f"x{i}"]) for i in range(n)])
                       for r, x in zip(metadata, post)}
        energies = {keys(r): r for r in metadata}
        assert energies.keys() == raw_keys.keys() == paired_bits.keys()
        pairs = []
        for f in sorted((folder / "spins").glob("rep_*_spins.csv")):
            rep = int(f.stem.split("_")[1])
            for i, vec in enumerate(csv_rows(f)):
                key = (rep, i)
                spins = np.array([int(vec[f"s{j}"]) for j in range(n)])
                assert np.isin(spins, [-1, 1]).all() and int(vec["aux_spin"]) == 1
                x, z = (spins + 1) // 2, paired_bits[key]
                assert np.isin(z, [0, 1]).all()
                raw_e, swept_e = float(x @ matrix @ x), float(z @ matrix @ z)
                meta = energies[key]
                assert abs(raw_e - float(raw_keys[key]["qubo_energy"])) < 1e-8
                assert abs(raw_e - float(meta["qubo_energy_hardware"])) < 1e-8
                assert abs(swept_e - float(meta["qubo_energy_after_flip_sweep"])) < 1e-8
                assert abs(raw_e - swept_e) < 1e-9 or raw_e > swept_e
                assert np.count_nonzero(x) == int(raw_keys[key]["n_selected"])
                before, after = constraint_counts(x, pool), constraint_counts(z, pool)
                pairs.append({"matrix": matrix_id, "rep": rep, "index": i,
                              "before": before, "after": after, "delta": after - before,
                              "raw_energy": raw_e, "after_energy": swept_e,
                              "gain": raw_e - swept_e if raw_e - swept_e > 1e-9 else 0.0})
        assert {(r["rep"], r["index"]) for r in pairs} == raw_keys.keys()
        groups[case, width] = pairs
    return groups


def source_csv(groups, out):
    fields = ["matrix", "rep", "index", "raw_energy", "after_energy", "gain"]
    fields += [f"{stage}_{name}" for stage in ("before", "after", "delta") for name in FIELDS]
    with (out / "figure5_paired_source.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for rows in groups.values():
            for r in rows:
                flat = {key: r[key] for key in fields[:6]}
                for stage in ("before", "after", "delta"):
                    flat.update({f"{stage}_{name}": v for name, v in zip(FIELDS, r[stage])})
                writer.writerow(flat)


def place(fig, x, y, w, h):
    return fig.add_axes([x / 180, y / 108, w / 180, h / 108])


def label(fig, x, y, words, **kwargs):
    fig.text(x / 180, y / 108, words, **kwargs)


def order_delta(r):
    return int(r["delta"][1] + r["delta"][2])


def gain_axis(v):
    return np.arcsinh(np.asarray(v) / GAIN_SOFTNESS)


def paired_scatter(fig, groups):
    label(fig, 3, 103, "a", fontsize=12, weight="bold")
    label(fig, 9, 103, "Energy and coverage after the flip sweep", fontsize=10.5, weight="bold")
    colours = {-1: BETTER, 0: EQUAL, 1: WORSE}
    marks = {-1: "^", 0: "o", 1: "D"}
    labels = {-1: "Fewer", 0: "Same", 1: "More"}
    handles = [Line2D([], [], ls="none", marker=marks[k], ms=4.6,
                      markerfacecolor=colours[k], markeredgecolor="none", label=labels[k])
               for k in (-1, 0, 1)]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(175.85 / 180, 104.0 / 108),
               ncol=3, frameon=False, fontsize=8.4, handlelength=1, handletextpad=.4,
               borderaxespad=0, columnspacing=1.1)

    ticks = np.array([0, .1, 1, 10, 60])
    bounds = [gain_axis(-.009), gain_axis(78)]
    for i, ((case, width), rows) in enumerate(groups.items()):
        ax = place(fig, 15.1 + (i * 41.0), 60.6, 37.75, 32)
        ax.set(xlim=bounds, ylim=(-26, 8.8))
        ax.set_xticks(gain_axis(ticks), ["0", "0.1", "1", "10", "60"])
        ax.set_yticks([-24, -16, -8, 0, 8], ["−24", "−16", "−8", "0", "+8"])
        ax.tick_params(axis="both", labelsize=7.55, length=2.15, pad=2.1)
        ax.tick_params(axis="x", top=False, labeltop=False)
        ax.tick_params(axis="y", right=False, labelright=False)
        if i:
            ax.tick_params(axis="y", left=False, labelleft=False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.55)
        ax.set_facecolor(BG)
        ax.grid(axis="y", lw=.55, ls=":", color=GRID)
        ax.axhline(0, color="#788B95", lw=.65, ls="--")
        ax.set_axisbelow(True)
        ax.text(0, 1.065, f"{case} · {width} bits", transform=ax.transAxes,
                fontsize=9.25, weight="bold", ha="left", va="bottom")
        counts = Counter((round(r["gain"], 9), order_delta(r), int(np.sign(r["delta"][3])))
                         for r in rows)
        for k in (0, -1, 1):
            data = [(gain, err, n) for (gain, err, slot), n in counts.items() if slot == k]
            if not data:
                continue
            x, y, n = np.array(data).T
            ax.scatter(gain_axis(x), y, s=10 + 7 * np.log2(n), c=colours[k], marker=marks[k],
                       edgecolors="white", linewidths=.32, zorder=2.3 + (k != 0))
    label(fig, 4.75, 75.2, "Change in incorrectly\ncovered customers", rotation=90,
          va="center", ha="center", fontsize=8.0)
    label(fig, 96, 51.9, "Energy decrease",
          ha="center", fontsize=8.5)


def change_norm(d):
    return .5 + .5 * np.arcsinh(np.asarray(d) / 2) / np.arcsinh(CHANGE_MAX / 2)


def draw_heatmap(fig, groups):
    label(fig, 3, 45.8, "b", fontsize=12, weight="bold")
    label(fig, 9, 45.8, "Change in constraint violations", fontsize=10.5, weight="bold")
    ax = place(fig, 28.0, 14.4, 116.6, 23.75)
    combined = np.concatenate([np.array([r["delta"] for r in batch]) for batch in groups.values()])
    assert np.max(np.abs(combined)) <= CHANGE_MAX
    idx = 0
    for j, ((case, width), rows) in enumerate(groups.items()):
        ordered = sorted(rows, key=lambda r: (order_delta(r), -r["gain"], r["rep"], r["index"]))
        ax.text(idx + len(ordered)/2, -.27, f"{case} · {width} bits",
                ha="center", va="bottom", fontsize=8.15)
        for metric in range(4):
            start = idx
            for val, runs in groupby(int(r["delta"][metric]) for r in ordered):
                span = sum(1 for _ in runs)
                ax.add_patch(Rectangle((start, metric + .11), span, .78,
                                       fc=CMAP(change_norm(val)), ec="none", antialiased=False))
                start += span
        idx += len(ordered)
        if j < 3:
            idx += 5
    ax.set(xlim=(0, idx), ylim=(4, 0))
    ax.set_xticks([])
    ax.set_yticks(np.arange(4)+.5, METRICS, fontsize=8.3)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines[:].set_visible(False)

    bx = place(fig, 147, 14.4, 30.0, 23.75)
    bx.set(xlim=(0, 3), ylim=(4, 0))
    bx.set_axis_off()
    for i, (name, colour) in enumerate([("Fewer", BETTER), ("Same", MUTED), ("More", WORSE)]):
        bx.text(i+.5, -.27, name, ha="center", va="bottom", fontsize=8.2, color=colour)
    for i, metric in enumerate(combined.T):
        counts = [np.count_nonzero(metric < 0), np.count_nonzero(metric == 0),
                  np.count_nonzero(metric > 0)]
        for j, (n, c) in enumerate(zip(counts, [BETTER, MUTED, WORSE])):
            bx.text(j+.5, i+.5, str(n), ha="center", va="center", fontsize=8.75,
                    color=c, weight="bold" if j != 1 else "normal")
    label(fig, 162, 45.8, "Candidates by direction", fontsize=8.4, weight="bold", ha="center")

    cx = place(fig, 74.5, 8.3, 46, 2.6)
    cx.set(xlim=(0, 1), ylim=(0, 1))
    cx.set_axis_off()
    for i in range(120):
        cx.add_patch(Rectangle((i/120, 0), 1/120, 1, fc=CMAP((i+.5)/120), lw=0,
                               antialiased=False))
    for val in (-24, -6, 0, 6, 24):
        x = change_norm(val)
        cx.plot([x,x], [0,-.4], lw=.5, color=MUTED, clip_on=False)
        cx.text(x, -.62, (f"{val:+d}" if val else "0").replace("-", "−"),
                va="top", ha="center", fontsize=7.6)
    label(fig, 70.3, 9.2, "After − raw (count)", va="center", ha="right", fontsize=8.2)


def make_figure(groups, out):
    spec = panel(placed_mm=180, height_mm=108, draw_scale=1)
    apply_style(spec)
    plt.rcParams.update({"font.family": "Times New Roman", "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": .55,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(180 / 25.4, 108 / 25.4), facecolor="white")
    paired_scatter(fig, groups)
    draw_heatmap(fig, groups)
    landed_report(fig, spec)
    for fmt in ("pdf", "svg", "png"):
        fig.savefig(out / f"fig_constraint_rates_redesign.{fmt}", dpi=450,
                    bbox_inches=fig.bbox_inches, facecolor="white")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--project", type=Path)
    args = cli.parse_args()
    out = Path(__file__).resolve().parent
    groups = decode(args.archive, args.project or args.archive.parent.parent)
    rows = [r for group in groups.values() for r in group]
    assert [len(batch) for batch in groups.values()] == [100, 100, 98, 100]
    print("Candidates:", len(rows), "strict energy decreases:", sum(r["gain"] > 0 for r in rows),
          "more clashing slots:", sum(r["delta"][3] > 0 for r in rows),
          "feasible before/after:", sum(not r["before"].any() for r in rows),
          sum(not r["after"].any() for r in rows))
    source_csv(groups, out)
    make_figure(groups, out)


if __name__ == "__main__":
    main()

