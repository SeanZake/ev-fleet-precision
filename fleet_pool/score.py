"""Score raw software or hardware records with identical route and energy definitions."""
import argparse
import csv
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
from make_pool import HERE, CASES, read, sha
from experiment import poly


def load_models():
    models={}
    for case in CASES:
        folder=HERE/"results"/case
        exact=read(folder/"exact.json")
        pool=read(folder/"pool.json")
        for b,m in exact["encodings"].items():
            path=HERE/"UPLOAD"/m["file"]
            if sha(path)!=m["sha256"]:
                raise ValueError("Matrix checksum mismatch: "+path.name)
            scale=read(folder/f"J{int(b):02}_encoding.json")["output_denominator"]
            with path.open(encoding="ascii",newline="") as f:
                q=[[int(Fraction(x)*scale) for x in row] for row in csv.reader(f)]
            legal_min=poly(q,[i-1 for i in m["best_legal_encoded_1based"][0]])
            models[path.name]=pool,exact,q,legal_min
    return models


def write(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(raw,output):
    models=load_models()
    with raw.open(encoding="utf-8-sig",newline="") as f:
        records=csv.DictReader(f)
        if not {"matrix","submission","count","bitstring"}<=set(records.fieldnames or []):
            raise ValueError("Required columns: matrix,submission,bitstring,count")
        freq=Counter()
        for line,r in enumerate(records,2):
            b=r["bitstring"].strip()
            submission=r["submission"].strip()
            n=int(r["count"])
            if r["matrix"] not in models or len(b)!=100 or set(b)-set("01") or n<=0 or not submission:
                raise ValueError(f"Invalid row {line}")
            freq[r["matrix"],submission,b]+=n
    if not freq:
        raise ValueError("No sample records")
    groups=defaultdict(list)
    decoded=[]
    for (file,run,b),n in sorted(freq.items()):
        pool,exact,q,legal_min=models[file]
        idx=[i for i,bit in enumerate(b) if bit=="1"]
        chosen=[pool["candidates"][i] for i in idx]
        vs=Counter(r["vehicle"] for r in chosen)
        customers=Counter(j for r in chosen for j in r["route"])
        slots=Counter(tuple(s) for r in chosen for s in r["slots"])
        bad_vehicles=sum(vs[v]!=1 for v in range(1,pool["vehicles"]+1))
        bad_orders=sum(customers[j]!=1 for j in range(1,pool["customers"]+1))
        bad_slots=sum(v>1 for v in slots.values())
        feasible=not (bad_vehicles or bad_orders or bad_slots)
        cost=sum(Fraction(r["drive_decimal"]) for r in chosen)
        opt=Fraction(exact["exact_best_cost_ticks"],exact["cost_ticks_per_minute"])
        loss=cost-opt if feasible else None
        assert loss is None or loss>=0
        delta=poly(q,idx)-legal_min
        row=dict(matrix=file,submission=run,bitstring=b,count=n,feasible=int(feasible),
                 bad_vehicle_rows=bad_vehicles,bad_customer_rows=bad_orders,overbooked_slots=bad_slots,
                 selected_1based=" ".join(str(i+1) for i in idx),business_optimum=int(feasible and loss==0),
                 drive_min=float(cost) if feasible else "",loss_min=float(loss) if feasible else "",
                 below_all_legal_energy=int(delta<0),at_best_legal_energy=int(delta==0))
        decoded.append(row)
        groups[file,run].append(row)
    def summarize(file,run,rs):
        total=sum(r["count"] for r in rs)
        valid=[r for r in rs if r["feasible"]]
        nv=sum(r["count"] for r in valid)
        nh=sum(r["count"] for r in rs if r["business_optimum"])
        return dict(matrix=file,submission=run,reads=total,feasible_reads=nv,raw_feasible_rate=nv/total,
                    business_optimal_reads=nh,raw_business_optimum_rate=nh/total,
                    best_feasible_loss_min=min((r["loss_min"] for r in valid),default=""),
                    mean_feasible_loss_min=sum(r["count"]*r["loss_min"] for r in valid)/nv if nv else "",
                    no_feasible_reads=int(nv==0),
                    illegal_reads_below_every_legal_energy=sum(r["count"] for r in rs if r["below_all_legal_energy"]))
    per=[summarize(file,run,rs) for (file,run),rs in sorted(groups.items())]
    pooled=[summarize(file,"ALL",list(r for r in decoded if r["matrix"]==file)) for file in sorted({k[0] for k in groups})]
    output.mkdir(parents=True,exist_ok=True)
    write(output/"decoded.csv",decoded)
    write(output/"per_submission.csv",per)
    write(output/"pooled.csv",pooled)
    for row in pooled:
        print(row)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("raw",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    score(args.raw,args.output)
