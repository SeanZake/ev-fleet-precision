"""Reconstruct the classical single-bit sweep and compare it with the archive."""

import csv
from pathlib import Path
import numpy as np


def refine(matrix, initial, tolerance=1e-12):
    """Visit bits in column order and repeat until an entire pass accepts no flip."""
    x = np.array(initial, dtype=np.int64, copy=True)
    diagonal = np.diag(matrix)
    interaction = matrix + matrix.T - 2 * np.diag(diagonal)
    while True:
        changed = False
        for i in range(len(x)):
            step = 1 - 2 * x[i]
            if step * (diagonal[i] + interaction[i] @ x) < -tolerance:
                x[i] += step
                changed = True
        if not changed:
            return x


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    archive = Path(__file__).resolve().parent / "archive"
    all_count = 0
    all_match = 0
    for folder in sorted(archive.glob("*_ALNS100_J*")):
        name = folder.name
        matrix = np.loadtxt(folder / f"{name}_input_Q.csv", delimiter=",")
        after = archive / "postprocessing_flip_sweep" / name
        meta = read_rows(after / f"{name}_flip_sweep_candidates.csv")
        binary = read_rows(after / f"{name}_binary_after_flip_sweep.csv")
        expected = {(int(r["rep"]), int(r["candidate_index"])): b
                    for r, b in zip(meta, binary, strict=True)}
        count = 0
        match = 0
        for path in sorted((folder / "spins").glob("rep_*_spins.csv")):
            repeat = int(path.stem.split("_")[1])
            for index, raw in enumerate(read_rows(path)):
                initial = [(int(raw[f"s{i}"]) + 1) // 2 for i in range(len(matrix))]
                archived = expected[repeat, index]
                original = [int(archived[f"x{i}"]) for i in range(len(matrix))]
                match += int(np.array_equal(refine(matrix, initial), original))
                count += 1
        assert count == len(expected)
        print(f"{name}: {match}/{count} identical refined vectors.")
        all_count += count
        all_match += match
    if all_count != 398 or all_match != all_count:
        raise SystemExit(f"Match failed: {all_match}/{all_count}.")


if __name__ == "__main__":
    main()
