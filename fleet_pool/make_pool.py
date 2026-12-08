import hashlib
import json
from pathlib import Path
from decimal import Decimal
import argparse
from search import old_plans, search, select, key
from inputs.routing import Case

HERE = Path(__file__).resolve().parent
INPUT = HERE/"inputs"
CASES = ("R101","RC101")
SEEDS = (2718,3141,5772)
ITERATIONS = 1000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(name):
    case = Case(name,read(INPUT/"config.json"))
    old = read(INPUT/name/"pool.json")
    frozen = INPUT/name/"initial_schedule.json"
    assert sha(frozen)==old["initial_schedule_sha256"]
    routes = read(frozen)["routes"]
    legacy = old_plans(old)
    out = HERE/"results"/name
    archives = {}
    logs = []
    # Paired equal-budget LNS control. Only adaptive output can enter the new pool.
    for adaptive in (True,False):
        archive = {}
        for seed in SEEDS:
            plans,stats = search(case,routes,seed,ITERATIONS,adaptive)
            archive.update(plans)
            logs.append(stats)
            print(name,adaptive,seed,stats["complete_plans"],round(stats["best_min"],4),flush=True)
        archives[adaptive]=archive
    save(out/"search_log.json",logs)
    keys,witnesses = select(legacy,archives[True])
    index = {k:i for i,k in enumerate(keys)}
    candidates = []
    for i,(v,r,blocks) in enumerate(keys):
        row = next(opt for opt in case.options(v,r) if key(opt)==(v,r,blocks))
        path = (0,)+r+(0,)
        row.update(index=i+1,drive_decimal=str(sum(Decimal(str(case.travel[a][b])) for a,b in zip(path,path[1:]))))
        candidates.append(row)
    legacy_keys = {k for p in legacy for k in p}
    def idx(p):
        return [index[k]+1 for k in p]
    counts = {}
    for adaptive,archive in archives.items():
        pkeys = {k for p in archive for k in p}
        counts["ALNS" if adaptive else "uniform_LNS"] = dict(plans=len(archive),vehicle_routes=len({k[:2] for k in pkeys}),
            distinct_sequences=len({k[1] for k in pkeys}),raw_candidates=len(pkeys),best_min=min(archive.values()))
    save(out/"pool.json",dict(instance=name,seeds=SEEDS,iterations=ITERATIONS,initial_sha256=sha(frozen),
         customers=25,vehicles=len(routes),candidates=candidates,witnesses=[idx(p) for p in witnesses],
         legacy_plans=[idx(p) for p in legacy],old_local_variables=len(old["candidates"]),
         old_jointly_used_fleet_columns=len(legacy_keys),raw_archive=counts))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",nargs="*",default=list(CASES))
    for name in parser.parse_args().cases:
        if name not in CASES:
            raise ValueError(name)
        build(name)
