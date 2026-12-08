"""第 3～7 天入口。prepare → freeze → candidates → verify。"""
import argparse
import hashlib
import math
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from candidates import generate
from routing import Case, EPS, ROOT, SOURCE, csv_out, digest, occupied, read_json, write_json

COLUMNS = ["id","vehicle","action","move_order","route","demand","plug","slots","charge_from",
           "charge_to","depart_min","return_min","drive_min","km","wait_min","slack_min",
           "initial_kwh","charged_kwh","depart_kwh","use_kwh","return_kwh"]
def fingerprint(case):
    import json
    raw = json.dumps(case.cfg, sort_keys=True) + case.sha
    for file in ("gnn.py","routing.py","main.py"):
        raw += digest(ROOT/file)
    return hashlib.sha256(raw.encode()).hexdigest()

def prepare(case, folder):
    csv_out(folder/"customers.csv",case.nodes,list(case.nodes[0]))
    write_json(folder/"cost_matrix.json",dict(instance=case.name,unit="min",ids=[n["id"] for n in case.nodes],
                                               cost_matrix=case.travel,distance_km=case.km))
    write_json(folder/"parameters.json",dict(raw_source=SOURCE,sha256=case.sha,capacity=case.capacity,
                   fleet_upper_bound=case.limit,rows="depot 0 and customers 1..N",parameters=case.cfg))

def freeze(case, folder):
    path = folder/"initial_schedule.json"
    if path.exists():
        load_base(case,folder)
        print("  freeze: reuse verified baseline")
        return
    from gnn import fit_and_decode
    import torch
    model, base = fit_and_decode(case)
    plans = {}
    for v,route in enumerate(base["routes"],1):
        options = case.options(v,route)
        plans[str(v)] = options[0] if options else None
    base.update(instance=case.name,signature=fingerprint(case),preferred=plans,
                description="冻结分配、访问顺序、各车独立最早充电意向。冲突交给局部阶段。")
    torch.save(model.state_dict(),folder/"gcn_state.pt")
    write_json(path,base)
    (folder/"initial_schedule.sha256").write_text(digest(path),encoding="ascii")

def load_base(case,folder):
    path = folder/"initial_schedule.json"
    if digest(path) != (folder/"initial_schedule.sha256").read_text().strip():
        raise ValueError("初始调度内容已改变，须使用独立运行目录")
    base = read_json(path)
    if base["signature"] != fingerprint(case):
        raise ValueError("数据、参数或冻结程序已改变，请使用新的 --out 目录")
    return base

def candidates(case,folder):
    result = generate(case,load_base(case,folder))
    result["initial_schedule_sha256"] = digest(folder/"initial_schedule.json")
    write_json(folder/"pool.json",result)
    csv_out(folder/"candidates.csv",result["candidates"],COLUMNS)
    visits = [dict(candidate=p["id"], **s) for p in result["candidates"] for s in p["visits"]]
    csv_out(folder/"visits.csv", visits, ["candidate","customer","arrival","start","end","km_so_far","load_after","soc_kwh"])
    csv_out(folder/"conflicts.csv",result["conflicts"],["a","b","same_slots"])

def verify(case, folder):
    base = load_base(case,folder)
    pool = read_json(folder/"pool.json")
    if pool["initial_schedule_sha256"] != digest(folder/"initial_schedule.json"):
        raise ValueError("候选未使用当前冻结版本")
    jobs = [i for r in base["routes"] for i in r]
    assert sorted(jobs) == list(range(1,len(case.nodes)))
    local = pool["local"]
    fixed = {v:base["preferred"][str(v)] for v,r in enumerate(base["routes"],1) if r and v not in local}
    assert {int(v):p for v,p in pool["fixed_vehicles"].items()} == fixed
    block = set().union(*(occupied(p) for p in fixed.values()))
    assert block == {tuple(b) for b in pool["fixed_slots"]}
    rows = pool["candidates"]
    assert len({p["id"] for p in rows}) == len(rows)
    for p in rows:
        v = p["vehicle"]
        assert v in local and not occupied(p) & block
        matches = case.options(v,p["route"],block)
        assert any(all(p[k] == q[k] for k in q) for q in matches), p["id"]
        assert p["return_kwh"] >= case.cfg["reserve_kwh"]-EPS
        assert p["slack_min"] >= -EPS and p["demand"] <= case.capacity
        before,after = set(base["routes"][v-1]),set(p["route"])
        if p["action"] == "keep":
            assert p["route"] == base["routes"][v-1]
        elif p["action"] == "send":
            assert before-after == {p["move_order"]} and not after-before
        elif p["action"] == "receive":
            assert after-before == {p["move_order"]} and not before-after
        else:
            raise ValueError("未知动作")
    assert {(p["vehicle"],p["move_order"]) for p in rows if p["action"]=="send"} == (
        {(pool["source"],pool["move_order"])} if pool["receiver"] else set())
    assert {(p["vehicle"],p["move_order"]) for p in rows if p["action"]=="receive"} == (
        {(pool["receiver"],pool["move_order"])} if pool["receiver"] else set())
    fixed_count = joint = 0
    for combo in product(*[[p for p in rows if p["vehicle"]==v] for v in local]):
        plans = [*fixed.values(),*combo]
        if any(p is None for p in plans):
            continue
        assigned = Counter(i for p in plans for i in p["route"])
        reservations = [tuple(b) for p in plans for b in p["slots"]]
        if assigned != Counter(jobs) or len(reservations) != len(set(reservations)):
            continue
        joint += 1
        fixed_count += all(p["action"]=="keep" for p in combo)
    assert (fixed_count,joint) == (pool["fixed_feasible_count"],pool["joint_feasible_count"])
    return dict(instance=case.name,customers=len(jobs),vehicles=sum(bool(r) for r in base["routes"]),
                local=local,source=pool["source"],receiver=pool["receiver"],move_order=pool["move_order"],
                candidate_count=len(rows),conflict_pairs=len(pool["conflicts"]),fixed_feasible=fixed_count,
                joint_feasible=joint,teacher_fit=base["teacher_fit"],teacher_fallback=base["teacher_fallback"],
                decoding_changes=base["decoding_changes"],base_sha256=digest(folder/"initial_schedule.json"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=["all","prepare","freeze","candidates","verify"],default="all",nargs="?")
    parser.add_argument("--case",choices=["C101","R101","RC101"])
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--config",type=Path,default=ROOT/"config.json")
    args = parser.parse_args()
    cfg = read_json(args.config)
    for k in ("km_per_coordinate_unit","minutes_per_time_unit","speed_kmh","kwh_per_km","plug_kw",
              "slot_minutes","plugs","battery_kwh","epochs","hidden","learning_rate","neighbors"):
        if cfg[k] <= 0:
            parser.error(f"{k} must be positive")
    if not (2 <= cfg["customers"] <= 100 and 2 <= cfg["max_local_vehicles"] <= 4
            and cfg["max_options_per_vehicle"] >= 2 and 0 < cfg["charge_efficiency"] <= 1
            and 0 <= cfg["reserve_kwh"] < cfg["battery_kwh"]
            and all(0<=f<=1 for f in [*cfg["initial_soc_by_vehicle"],cfg["other_initial_soc"]])
            and cfg["charge_window_end"] > cfg["charge_window_start"]
            and (cfg["charge_window_end"]-cfg["charge_window_start"]) % cfg["slot_minutes"] == 0):
        parser.error("检查客户数、局部规模、SOC、电池/充电参数和时段边界")
    summary = []
    for name in ([args.case] if args.case else cfg["cases"]):
        case = Case(name,cfg)
        folder = args.out/name
        folder.mkdir(exist_ok=True,parents=True)
        if (folder/"initial_schedule.json").exists():
            load_base(case,folder)
        for step in (["prepare","freeze","candidates","verify"] if args.step=="all" else [args.step]):
            print(f"{name}: {step}",flush=True)
            if step == "prepare":
                prepare(case,folder)
            elif step == "freeze":
                freeze(case,folder)
            elif step == "candidates":
                candidates(case,folder)
            else:
                row = verify(case,folder)
                summary.append(row)
                print(row)
    if summary:
        file = f"summary_{args.case}.csv" if args.case else "summary.csv"
        csv_out(args.out/file,summary,list(summary[0]))

if __name__ == "__main__":
    main()

