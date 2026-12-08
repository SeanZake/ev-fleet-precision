"""对阶段三冻结的候选池进行双路精确枚举。Python 3.10+，只需标准库。"""
import argparse
import csv
from decimal import Decimal, getcontext
import json
from itertools import product
from pathlib import Path
import sys

from business import BusinessChecker
from energy import build_model, qubo_energy, ising_energy

MODES = ("fixed","joint")


def save_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding="utf-8")


def save_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def minima(values):
    if not values:
        return None, []
    best = min(values.values())
    return best,[bits for bits,value in values.items() if value == best]


def run_case(project,scenario,name,target):
    from routing import Case,digest,read_json
    from main import load_base
    data_dir = project/scenario/name
    params = read_json(data_dir/"parameters.json")
    case = Case(name,params["parameters"])
    base = load_base(case,data_dir)
    pool = read_json(data_dir/"pool.json")
    initial_hash = digest(data_dir/"initial_schedule.json")
    if pool["initial_schedule_sha256"] != initial_hash or params["sha256"] != case.sha:
        raise ValueError("冻结结果哈希不一致")
    local = pool["local"]
    active = {v for v,r in enumerate(base["routes"],1) if r}
    outside = {str(v):base["preferred"][str(v)] for v in active-set(local)}
    if not set(local)<=active or len(set(local))!=len(local) or outside != pool["fixed_vehicles"]:
        raise ValueError("组内或固定车辆与冻结结果不一致")
    ids = [p["id"] for p in pool["candidates"]]
    if len(ids)>12 or len(ids)!=len(set(ids)) or any(p["vehicle"] not in local for p in pool["candidates"]):
        raise ValueError("当前精确枚举支持至多 12 个唯一局部候选变量")
    matrix = json.loads((data_dir/"cost_matrix.json").read_text(encoding="utf-8"),parse_float=Decimal)
    if (matrix["unit"]!="min" or matrix["instance"]!=name
            or matrix["ids"]!=list(range(len(case.nodes)))):
        raise ValueError("代价矩阵与实例不匹配")
    checker = BusinessChecker(case,pool,base)
    models = {m:build_model(pool,matrix["cost_matrix"],range(1,len(case.nodes)),m) for m in MODES}
    valid = {m:{} for m in MODES}
    energies = {m:{} for m in MODES}
    state_table = []
    for bits in product((0,1),repeat=len(ids)):
        word = "".join(map(str,bits))
        physical = checker.check(bits)
        row = {"bits":word,"fleet_drive_min_if_joint_feasible":physical[0] if physical else ""}
        for mode,model in models.items():
            feasible = physical is not None and (mode=="joint" or physical[1])
            e = qubo_energy(bits,model["Q"],model["qubo_constant"])
            spin_e = ising_energy([2*x-1 for x in bits],model["h"],model["J"],model["ising_offset"])
            if e != spin_e:
                raise ValueError(f"{name}/{mode}/{word}: QUBO/Ising 能量不一致")
            plain = model["baseline"] + sum(c*x for c,x in zip(model["adjusted_cost"],bits))
            if (e == plain) != feasible or e < plain:
                raise ValueError(f"{name}/{mode}/{word}: 业务可行性与零惩罚判定不一致")
            if feasible:
                if e != physical[0]:
                    raise ValueError(f"{name}/{mode}/{word}: 业务行驶时间与能量不等")
                valid[mode][word] = physical[0]
            energies[mode][word] = e
            row.update({mode+"_feasible":int(feasible),mode+"_qubo":e,mode+"_ising":spin_e})
        state_table.append(row)

    results = []
    optimum_rows = []
    details = {}
    for mode in MODES:
        best,words = minima(valid[mode])
        ground,gwords = minima(energies[mode])
        if len(valid[mode]) != pool[mode+"_feasible_count"]:
            raise ValueError(f"{name}/{mode}: 与阶段三可行数不一致")
        if words and set(words)!=set(gwords):
            raise ValueError(f"{name}/{mode}: 业务与模型最优集合不一致")
        if not words and any(w in valid[mode] for w in gwords):
            raise ValueError("不可行实例不应出现合法最低能量状态")
        status = "MATCH" if words else "INFEASIBLE_POOL"
        def solution(w):
            return dict(bits=w,selected=[p["id"] for x,p in zip(w,pool["candidates"]) if x=="1"])
        details[mode]=dict(status=status,feasible_count=len(valid[mode]),fleet_best_min=best,
                           all_business_optima=[solution(w) for w in words],
                           min_energy=ground,all_ground_states=[solution(w) for w in gwords])
        for word in words:
            optimum_rows.append(dict(scenario=scenario, instance=name, mode=mode,
                                     bits=word, candidate_ids=" | ".join(solution(word)["selected"]),
                                     fleet_drive_min=best))
        results.append(dict(scenario=scenario,instance=name,mode=mode,variables=len(ids),
                            states=len(state_table),feasible_count=len(valid[mode]),best_fleet_min=best,
                            num_business_optima=len(words),ground_state_count=len(gwords),
                            min_qubo_ising_energy=ground,penalty=models[mode]["penalty"],status=status))
    target.mkdir(parents=True,exist_ok=True)
    input_hashes = {f:digest(data_dir/f) for f in ("pool.json","initial_schedule.json",
                                                   "parameters.json","cost_matrix.json")}
    report = dict(scenario=scenario,instance=name,inputs_sha256=input_hashes,variable_ids=ids,
                  fixed_routes={n:(p["route"] if p else None) for n,p in outside.items()},
                  results=details)
    save_json(target/"solutions.json",report)
    for mode,model in models.items():
        save_json(target/(mode+"_model.json"),model)
    save_csv(target/"states.csv",state_table)
    return results,optimum_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out",type=Path,help="默认当前脚本旁的 outputs 子目录")
    args=parser.parse_args()
    project=args.project.resolve()
    target=(args.out or Path(__file__).resolve().parent/"outputs").resolve()
    sys.path.insert(0,str(project))
    getcontext().prec=64
    rows=[]
    optima=[]
    for scenario in ("results","results_stress"):
        for name in ("C101","R101","RC101"):
            result,plans=run_case(project,scenario,name,target/scenario/name)
            rows.extend(result)
            optima.extend(plans)
    save_csv(target/"summary.csv",rows)
    with (target/"all_optima.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["scenario","instance","mode","bits","candidate_ids","fleet_drive_min"])
        writer.writeheader()
        writer.writerows(optima)
    for r in rows:
        print(r["scenario"],r["instance"],r["mode"],r["status"],
              "feasible",r["feasible_count"],"best_min",r["best_fleet_min"],
              "optima",r["num_business_optima"])
    print(target/"summary.csv")

if __name__=="__main__":
    main()

