"""Independent physical replay, constrained MILP cross-check and final handoff."""
import csv
from itertools import product
from fractions import Fraction
import math
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import scipy
from scipy.optimize import milp, LinearConstraint, Bounds
import numpy as np
from make_pool import HERE, CASES, INPUT, read, sha, save
from experiment import business_model,spin_encode,cardinality_certificate,poly,COMMON
from score import write,load_models


def replay(name,rows):
    cfg=read(INPUT/"config.json")
    nodes={}
    for line in (INPUT/"data"/(name+".txt")).read_text(encoding="ascii").splitlines():
        fields=line.split()
        if len(fields)==2 and fields[0].isdigit():
            capacity=int(fields[1])
        if len(fields)==7 and fields[0].isdigit():
            i,x,y,d,a,b,t=map(int,fields)
            nodes[i]=(x,y,d,a,b,t)
    for row in rows:
        v=row["vehicle"]
        route=row["route"]
        assert len(set(route))==len(route) and all(1<=i<=25 for i in route)
        slots=row["slots"]
        nslots=len(slots)
        soc=(cfg["initial_soc_by_vehicle"][v-1] if v<=len(cfg["initial_soc_by_vehicle"]) else cfg["other_initial_soc"])
        initial=soc*cfg["battery_kwh"]
        if slots:
            plug=slots[0][0]
            s=slots[0][1]
            assert 1<=plug<=cfg["plugs"] and slots==[[plug,i] for i in range(s,s+nslots)] and s>=0
            begin=cfg["charge_window_start"]+cfg["slot_minutes"]*s
            end=begin+nslots*cfg["slot_minutes"]
            assert end<=cfg["charge_window_end"] and (begin,end)==(row["charge_from"],row["charge_to"])
        else:
            end=0
        now=max(end,nodes[0][3]*cfg["minutes_per_time_unit"])
        assert abs(now-row["depart_min"])<1e-8
        distance=0
        for a,b in zip([0]+route,route+[0]):
            km=math.dist(nodes[a][:2],nodes[b][:2])*cfg["km_per_coordinate_unit"]
            distance+=km
            now=max(now+km*60/cfg["speed_kmh"],nodes[b][3]*cfg["minutes_per_time_unit"])
            assert now<=nodes[b][4]*cfg["minutes_per_time_unit"]+1e-8
            now+=nodes[b][5]*cfg["minutes_per_time_unit"]
        charge=cfg["slot_minutes"]*cfg["plug_kw"]*cfg["charge_efficiency"]/60
        used=distance*cfg["kwh_per_km"]
        left=min(cfg["battery_kwh"],initial+nslots*charge)-used
        assert sum(nodes[i][2] for i in route)<=capacity
        assert left>=cfg["reserve_kwh"]-1e-8 and abs(left-row["return_kwh"])<1e-8
        assert max(0,math.ceil((cfg["reserve_kwh"]+used-initial-1e-8)/charge))==nslots
        assert abs(now-row["return_min"])<1e-8 and abs(distance*60/cfg["speed_kmh"]-float(row["drive_decimal"]))<1e-8


def solve_milp(pool):
    rows=pool["candidates"]
    mat=[[int(r["vehicle"]==v) for r in rows] for v in range(1,pool["vehicles"]+1)]
    mat.extend([[int(k in r["route"]) for r in rows] for k in range(1,pool["customers"]+1)])
    lo=[1]*len(mat)
    for slot in sorted({tuple(s) for r in rows for s in r["slots"]}):
        mat.append([int(list(slot) in r["slots"]) for r in rows])
        lo.append(0)
    res=milp([float(r["drive_decimal"]) for r in rows],integrality=np.ones(len(rows)),
             bounds=Bounds(0,1),constraints=LinearConstraint(mat,lo,np.ones(len(lo))),options={"mip_rel_gap":0})
    assert res.success and res.mip_gap<=1e-10
    return float(res.fun)


def test_certificate():
    # Check the lower bound against brute force on small fleet models at two widths.
    import random
    rng=random.Random(261)
    checks=0
    for trial in range(8):
        rows=[]
        for v in (1,2,3):
            rows.extend([dict(vehicle=v,route=[v],slots=[]),
                         dict(vehicle=v,route=[v%3+1],slots=[[1,v%2]]),
                         dict(vehicle=v,route=[v],slots=[[1,0]])])
        costs=[rng.randrange(1,9) for r in rows]
        q,mdl=business_model(rows,3,3,costs,1)
        for bits in (8,14):
            num,_=spin_encode(q,bits)
            good=[]
            bad=[]
            for p in product((0,1),repeat=len(rows)):
                ids=[i for i,x in enumerate(p) if x]
                selected=[rows[i] for i in ids]
                unique=lambda vals:len(vals)==len(set(vals))
                ok=(sorted(r["vehicle"] for r in selected)==[1,2,3] and
                    sorted(i for r in selected for i in r["route"])==[1,2,3] and
                    unique([tuple(s) for r in selected for s in r["slots"]]))
                (good if ok else bad).append(poly(num,ids))
            bound=cardinality_certificate(q,num,mdl,rows,min(good),True)
            assert 2*COMMON*bound<=min(bad)-min(good)
            checks+=1
    return checks


def finish():
    sw={}
    with (HERE/"results/software_score/pooled.csv").open(encoding="utf-8-sig") as f:
        sw={r["matrix"]:r for r in csv.DictReader(f)}
    manifest=[]
    validation=dict(scipy_version=scipy.__version__,small_exhaustive_certificate_checks=test_certificate(),cases={},
                    input_hashes={str(p.relative_to(INPUT)):sha(p) for p in sorted(INPUT.rglob("*")) if p.is_file() and "__pycache__" not in p.parts})
    for name in CASES:
        out=HERE/"results"/name
        p=read(out/"pool.json")
        d=read(out/"exact.json")
        rows=p["candidates"]
        replay(name,rows)
        milp_min=solve_milp(p)
        assert abs(milp_min-d["best_min"])<1e-8
        validation["cases"][name]=dict(independently_replayed=len(rows),milp_objective_min=milp_min,
                       dfs_objective_min=d["best_min"],covered_by_feasible_witnesses=len({i for w in p["witnesses"] for i in w}))
        write(out/"routes.csv",[dict(index=r["index"],vehicle=r["vehicle"],visit_order=" ".join(map(str,r["route"])),
              charge_from=r["charge_from"],charge_to=r["charge_to"],plug=r["plug"],slots=str(r["slots"]),
              drive_min=r["drive_decimal"],return_min=r["return_min"],return_kwh=r["return_kwh"]) for r in rows])
        for width,m in d["encodings"].items():
            sr=sw[m["file"]]
            below=int(sr["illegal_reads_below_every_legal_energy"])
            assert not (below and m["illegal_exclusion_certified"])
            classification=("all_ground_states_illegal_by_witness" if below else
                            "all_ground_states_legal_by_lower_bound" if m["illegal_exclusion_certified"] else "undetermined")
            manifest.append(dict(matrix=m["file"],case=name,model="J_only",host_bits=width,device_setting="native_14_requested",
                rows=100,columns=100,active_variables=m["active_variables"],strict_upper_nonzero=m["strict_upper_nonzero"],
                density_over_4950=m["upper_density"],components=len(m["component_sizes"]),reference_opt_min=d["best_min"],
                ground_classification=classification,ground_legal_loss_min=(m["min_over_legal_worst_loss_min"] if m["illegal_exclusion_certified"] else ""),
                sa_reads=sr["reads"],sa_feasible=sr["feasible_reads"],sa_business_optimal=sr["business_optimal_reads"],sha256=m["sha256"]))
    write(HERE/"matrix_manifest.csv",manifest)
    checks=[]
    for filename,(p,d,q,legal_min) in load_models().items():
        b="14" if "_J14." in filename else "8"
        i,j=next((a,b_) for a in range(100) for b_ in range(a+1,100) if q[a][b_])
        scale=read(HERE/"results"/p["instance"]/f"J{int(b):02}_encoding.json")["output_denominator"]
        for label,ids in (("zero",[]),("single_A",[i]),("single_B",[j]),("pair_AB",[i,j]),
                          ("business_optimum",[x-1 for x in d["business_optima_1based"][0]]),
                          ("min_energy_among_legal",[x-1 for x in d["encodings"][b]["best_legal_encoded_1based"][0]])):
            val=Fraction(poly(q,ids),scale)
            checks.append(dict(matrix=filename,probe=label,bitstring="".join("1" if k in ids else "0" for k in range(100)),
                               csv_energy=float(val),csv_energy_exact=str(val)))
    write(HERE/"energy_checks.csv",checks)
    save(HERE/"results/validation.json",validation)
    with (HERE/"hardware_samples_template.csv").open("w",encoding="ascii",newline="") as f:
        csv.writer(f).writerow(["matrix","submission","bitstring","count"])
    with ZipFile(HERE/"ALNS100_upload_4.zip","w",ZIP_DEFLATED) as z:
        for r in manifest:
            file=r["matrix"]
            z.writestr(ZipInfo(file), (HERE/"UPLOAD"/file).read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(HERE/"ALNS100_upload_4.zip") as z:
        assert sorted(z.namelist())==sorted(r["matrix"] for r in manifest)
        for file in z.namelist():
            assert z.read(file)==(HERE/"UPLOAD"/file).read_bytes()
    print(validation["cases"])


if __name__=="__main__":
    finish()
