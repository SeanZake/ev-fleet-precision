"""Audit the December 4 ZIP directly. Each exported row contributes once."""
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import statistics
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
BASE=OUT.parent
sys.path.insert(0,str(BASE))
from experiment import check_original

def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def near(x,y):
    assert abs(x-float(y))<1e-8,(x,y)

def run(with_cpu):
    archive=OUT/"archive"
    raw=[]
    audit=[]
    summary=[]
    batches=[]
    if with_cpu:
        cpudata=records(OUT/"cpu_reads.csv")
        times=records(OUT/"cpu_batches.csv")
    def data(k):
        return (archive/k).read_bytes()
    def rows(k):
        return records(archive/k)
    for task in rows("tasks_summary.csv"):
        name=task["matrix"]
        case=name.split("_")[0]
        bits=int(name[-2:])
        prefix=name+"/"+name
        after="postprocessing_flip_sweep/"+prefix
        q=np.loadtxt(archive/(prefix+"_input_Q.csv"),delimiter=",")
        file=BASE/"UPLOAD"/(name+".csv")
        m=next(r for r in records(BASE/"matrix_manifest.csv") if r["matrix"]==file.name)
        assert np.array_equal(q,np.loadtxt(file,delimiter=",")) and hashlib.sha256(file.read_bytes()).hexdigest()==m["sha256"]
        pool=read(BASE/"results"/case/"pool.json")
        ref=read(BASE/"results"/case/"exact.json")
        cost_opt=Fraction(ref["exact_best_cost_ticks"],ref["cost_ticks_per_minute"])
        optsets={tuple(sorted(p)) for p in ref["business_optima_1based"]}
        enc=ref["encodings"][str(bits)]
        gsets={tuple(sorted(p)) for p in enc["best_legal_encoded_1based"]}
        certified=enc["illegal_exclusion_certified"]
        def assess(stage,rep,idx,arr,count=1):
            x=np.asarray(arr,dtype=int)
            assert x.shape==(100,) and np.isin(x,[0,1]).all()
            chosen=np.flatnonzero(x).tolist()
            picks=[pool["candidates"][i] for i in chosen]
            vs=Counter(r["vehicle"] for r in picks)
            cs=Counter(j for r in picks for j in r["route"])
            ss=Counter(tuple(s) for r in picks for s in r["slots"])
            bv=sum(vs[v]!=1 for v in range(1,pool["vehicles"]+1))
            miss=sum(cs[j]==0 for j in range(1,26))
            dup=sum(cs[j]>1 for j in range(1,26))
            clash=sum(n>1 for n in ss.values())
            legal=check_original(pool["candidates"],chosen,25,pool["vehicles"])
            assert legal==(bv+miss+dup+clash==0)
            loss=sum(Fraction(r["drive_decimal"]) for r in picks)-cost_opt if legal else None
            ids=tuple(i+1 for i in chosen)
            assert (ids in optsets)==(loss==0)
            return dict(matrix=name,stage=stage,rep=rep,index=idx,count=count,bits="".join(map(str,x)),
                    energy=float(x@q@x),bad_vehicles=bv,missing_orders=miss,duplicate_orders=dup,
                    clashing_slots=clash,vehicle_ok=int(bv==0),orders_ok=int(miss+dup==0),slots_ok=int(clash==0),
                    feasible=int(legal),optimum=int(ids in optsets),exported_ground=int(ids in gsets) if certified else None,
                    drive_min=float(loss+cost_opt) if legal else None,loss_min=float(loss) if legal else None)
        idxrows=rows(prefix+"_candidates.csv")
        idxmap={(int(r["rep"]),int(r["candidate_index"])):r for r in idxrows}
        postmeta=rows(after+"_flip_sweep_candidates.csv")
        postbits=rows(after+"_binary_after_flip_sweep.csv")
        assert len(postmeta)==len(postbits)==len(idxrows)==len(idxmap)==int(task["total_candidates"])
        pp={(int(r["rep"]),int(r["candidate_index"])):(r,b) for r,b in zip(postmeta,postbits)}
        assert set(pp)==set(idxmap)
        runs=rows(prefix+"_runs.csv")
        assert len(runs)==10 and {int(r["rep"]) for r in runs}==set(range(1,11))
        aux=Counter()
        for r in runs:
            rep=int(r["rep"])
            spins=rows(f"{name}/spins/rep_{rep:03}_spins.csv")
            assert len(spins)==int(r["n_candidates"])
            local=[]
            for idx,vec in enumerate(spins):
                s=np.array([int(vec[f"s{i}"]) for i in range(100)])
                aux[int(vec["aux_spin"])]+=1
                assert int(vec["aux_spin"])==1 and np.isin(s,[-1,1]).all()
                x=(1+s)//2
                orig=assess("CIM",rep,idx,x)
                near(orig["energy"],idxmap[rep,idx]["qubo_energy"])
                assert sum(x)==int(idxmap[rep,idx]["n_selected"])
                meta,b=pp[rep,idx]
                y=np.array([int(b[f"x{i}"]) for i in range(100)])
                flip=assess("CIM+flip",rep,idx,y)
                near(orig["energy"],meta["qubo_energy_hardware"])
                near(flip["energy"],meta["qubo_energy_after_flip_sweep"])
                assert flip["energy"]<=orig["energy"]+1e-10
                delta=(1-2*y)*(np.diag(q)+(q+q.T)@y-2*np.diag(q)*y)
                assert delta.min()>-1e-9
                raw.extend([orig,flip])
                local.append(orig["energy"])
            near(min(local),r["best_qubo_energy_in_rep"])
        audit.append(dict(matrix=name,completed=len(runs),candidates=sum(aux.values()),positive_aux=aux[1],
            reducer_bits=task["precision_reducer_bits"],target_bits=task["target_bits"],sha256_host=m["sha256"],
            sha256_delivered=hashlib.sha256(data(prefix+"_input_Q.csv")).hexdigest(),float64_identical=True))
        if with_cpu:
            for i,r in enumerate(r for r in cpudata if r["matrix"]==name):
                raw.append(assess("CPU-SA",int(r["seed"]),i,list(r["bits"]),int(r["count"])))
        for stage in (["CIM","CIM+flip","CPU-SA"] if with_cpu else ["CIM","CIM+flip"]):
            subset=[r for r in raw if r["matrix"]==name and r["stage"]==stage]
            def stats(rr):
                n=sum(r["count"] for r in rr)
                f=[r for r in rr if r["feasible"]]
                counts={k:sum(r["count"]*r[k] for r in rr) for k in ["vehicle_ok","orders_ok","slots_ok","feasible","optimum"]}
                return dict(n=n,unique=len({r["bits"] for r in rr}),**counts,
                        export_ground=sum(r["count"]*r["exported_ground"] for r in rr) if certified else None,
                        best_E=min(r["energy"] for r in rr),best_drive_min=min((r["drive_min"] for r in f),default=None),
                        mean_loss_min=sum(r["loss_min"]*r["count"] for r in f)/counts["feasible"] if f else None)
            sub=[]
            for rep in sorted({r["rep"] for r in subset}):
                batch=dict(matrix=name,stage=stage,rep=rep,**stats([r for r in subset if r["rep"]==rep]))
                sub.append(batch)
            batches.extend(sub)
            agg=stats(subset)
            if stage=="CPU-SA":
                assert agg["n"]==2000
            else:
                field="best_qubo_energy_hardware" if stage=="CIM" else "best_qubo_energy_after_flip_sweep"
                near(agg["best_E"],task[field])
            summary.append(dict(matrix=name,stage=stage,groups=len(sub),**agg,groups_with_feasible=sum(r["feasible"]>0 for r in sub),
                median_group_best_E=statistics.median(r["best_E"] for r in sub),
                solve_wall_s=sum(float(r["seconds"]) for r in times if r["matrix"]==name) if stage=="CPU-SA" else None))
    write("matrix_audit.csv",audit)
    write("candidate_audit.csv",raw)
    write("per_group.csv",batches)
    write("time_quality.csv",summary)
    for r in summary:
        print(r["matrix"],r["stage"],{k:r[k] for k in ['n','unique','vehicle_ok','orders_ok','slots_ok','feasible','optimum','export_ground','best_E','best_drive_min','mean_loss_min','groups_with_feasible','solve_wall_s']})
if __name__=="__main__":
    run("--hardware-only" not in sys.argv)

