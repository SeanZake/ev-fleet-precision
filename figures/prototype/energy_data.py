"""Paired energy gaps on the archived QUBO matrices."""
import csv
import json
import numpy as np

from .draw_figure5 import decode

SOFTNESS, TOL = .05, 1e-9


def transform(value):
    return np.arcsinh(np.asarray(value) / SOFTNESS)

def compute(archive, project):
    blocks = {}
    for (case, width), records in decode(archive, project).items():
        matrix = records[0]["matrix"]
        q = np.loadtxt(archive / matrix / f"{matrix}_input_Q.csv", delimiter=",")
        exact = json.loads((project / "results" / case / "exact.json").read_text(encoding="utf-8"))
        best = exact["encodings"][str(width)]["best_legal_encoded_1based"]
        selections = [np.asarray(s, dtype=int) - 1 for s in best]
        floor = min(q[np.ix_(s, s)].sum() for s in selections)
        matrix_rows = []
        for r in records:
            raw = float(r["raw_energy"] - floor)
            after = float(r["after_energy"] - floor)
            if abs(raw) <= TOL:
                raw = 0.0
            if abs(after) <= TOL:
                after = 0.0
            assert after <= raw + TOL
            matrix_rows.append({
                "matrix": matrix, "rep": r["rep"], "candidate_index": r["index"],
                "minimum_feasible_qubo_energy": floor, "raw_qubo_energy": r["raw_energy"],
                "post_flip_qubo_energy": r["after_energy"], "raw_gap": raw, "post_flip_gap": after,
                "raw_below": int(raw < 0), "post_flip_below": int(after < 0),
                "crossed_below": int(raw >= 0 and after < 0),
            })
        blocks[case, width] = matrix_rows
    return blocks

def export_data(blocks, out):
    rows = [row for block in blocks.values() for row in block]
    with (out / "figure6_paired_source.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
