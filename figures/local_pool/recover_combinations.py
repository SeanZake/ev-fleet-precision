"""Recover the exact full-coverage combinations and verify all feasible states."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal, localcontext
from itertools import product
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent / "data"
LEVELS = ("loose", "medium", "tight")
CASES = ("C101", "C102", "R101", "R102", "RC101", "RC102")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def recover(experiment, level, case, inventory):
    """Select exactly one plan per local vehicle and check full customer coverage."""
    root = experiment / "frozen"
    folder = root / level / case
    pool = read_json(folder / "pool.json")
    fixed = read_json(folder / "fixed.json")["reference"]
    joint = read_json(folder / "joint.json")
    model, joint = joint["model"], joint["reference"]
    routes = read_json(root / "bases" / (case + ".json"))["routes"]
    by_vehicle = defaultdict(list)
    for plan in pool["candidates"]:
        by_vehicle[plan["vehicle"]].append(plan)
    outside = list(pool["fixed_vehicles"].values())
    local = pool["local"]
    assert len(local) == len(set(local))
    assert model["variable_ids"] == [plan["id"] for plan in pool["candidates"]]
    assert int(inventory["variables"]) == len(model["variable_ids"])
    no_candidates = [v for v in local if not by_vehicle[v]]
    assert len(no_candidates) == len(inventory["empty_vehicles"].split())
    expected_customers = Counter(customer for route in routes for customer in route)
    assert all(count == 1 for count in expected_customers.values())
    best = {mode: ref["best_fleet_min"] for mode, ref in (("fixed", fixed), ("joint", joint))}
    feasible = {"fixed": {}, "joint": {}}
    states = []
    if not pool["fixed_errors"]:
        assert all(plan is not None for plan in outside)
        for choices in product(*(by_vehicle[v] for v in local)):
            plans = outside + list(choices)
            assert Counter(p["vehicle"] for p in plans) == Counter(
                i for i, route in enumerate(routes, 1) if route)
            if Counter(customer for plan in plans for customer in plan["route"]) != expected_customers:
                continue
            booked = Counter(tuple(slot) for plan in plans for slot in plan["slots"])
            clashes = sum(count > 1 for count in booked.values())
            selected = {plan["id"] for plan in choices}
            bits = "".join(str(int(plan_id in selected)) for plan_id in model["variable_ids"])
            cost = Decimal(model["baseline"]) + sum(
                Decimal(value) for bit, value in zip(bits, model["adjusted_cost"]) if bit == "1")
            fixed_ownership = all(set(plan["route"]) == set(routes[plan["vehicle"]-1]) for plan in choices)
            states.append(dict(level=level, case=case, bits=bits, driving_min=cost,
                               contested_slots=clashes, fixed_ownership=int(fixed_ownership)))
            if clashes == 0:
                feasible["joint"][bits] = cost
                if fixed_ownership:
                    feasible["fixed"][bits] = cost
    assert len(states) == int(inventory["order_covering_combinations"]), (level, case)
    assert len(feasible["joint"]) == int(inventory["joint_feasible_combinations"])
    for mode, ref in (("fixed", fixed), ("joint", joint)):
        assert feasible[mode] == {bits: Decimal(cost) for bits, cost in ref["cost_by_legal_state"].items()}, (level, case, mode)
        expected = Decimal(best[mode]) if best[mode] is not None else None
        assert min(feasible[mode].values(), default=None) == expected
    fastest = min((row["driving_min"] for row in states), default=None)
    for row in states:
        row["excess_min"] = row["driving_min"] - fastest
    return states, dict(level=level, case=case, coverage=len(states),
                        joint_feasible=len(feasible["joint"]), fixed_feasible=len(feasible["fixed"]),
                        fixed_best_min=best["fixed"], joint_best_min=best["joint"],
                        joint_minus_fixed_min=(Decimal(best["joint"]) - Decimal(best["fixed"])
                                               if best["fixed"] is not None else None))


def main():
    experiment = Path(sys.argv[1])
    archived_optima = Path(sys.argv[2])
    inventory = {(row["level"], row["case"]): row for row in
                 read_csv(experiment / "outputs" / "pool_inventory.csv")}
    assert set(inventory) == set(product(LEVELS, CASES))
    combinations, summary = [], []
    with localcontext() as context:
        context.prec = 64
        for level, case in product(LEVELS, CASES):
            states, counts = recover(experiment, level, case, inventory[level, case])
            combinations.extend(states)
            summary.append(counts)
        legacy = {(row["charging"], row["instance"]): row for row in read_csv(archived_optima)}
        for row in summary:
            if row["joint_feasible"] == 0:
                continue
            prior = legacy[row["level"], row["case"]]
            for name in ("fixed_feasible", "joint_feasible", "fixed_best_min",
                         "joint_best_min", "joint_minus_fixed_min"):
                assert Decimal(row[name]) == Decimal(prior[name]), (name, row, prior)
    assert len({(r["level"], r["case"], r["bits"]) for r in combinations}) == len(combinations)
    OUT.mkdir(exist_ok=True)
    write_csv("full-coverage-combinations.csv", combinations)
    write_csv("local-pool-summary.csv", summary)
    print("18 pools, combinations:", len(combinations))
    print("Counts by contested slots:", sorted(Counter(r["contested_slots"] for r in combinations).items()))
    print("Counts by window:", Counter(r["level"] for r in combinations))
    print("Counts by slot and window:", sorted(Counter((r["contested_slots"], r["level"]) for r in combinations).items()))
    print("Excess by unique cost:", sorted(Counter(round(r["excess_min"], 6) for r in combinations).items()))


if __name__ == "__main__":
    main()

