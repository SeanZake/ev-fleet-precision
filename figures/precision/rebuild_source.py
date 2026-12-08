"""Generate source tables for the combined precision figure from exact experiments."""
import argparse
import csv
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

F = Fraction
BITS = (4, 6, 8, 10, 12, 14)
MODES = TARGETS = ("J", "hJ")
ORDER = LEVELS = {"loose": 0, "medium": 1, "tight": 2}
ATTACHMENTS = (("fixed", "Fixed dispatch"), ("joint", "Joint dispatch"))


def get_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def get_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def save_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def evaluate(root,baseline):
    comparison = [r for r in get_csv(root/"outputs/case_results.csv")
                  if r["mode"]=="joint" and r["reference_feasible"]=="1"]
    pools = sorted({(r["level"],r["case"]) for r in comparison},
                   key=lambda pool:(LEVELS[pool[0]],pool[1]))
    expected={(r["level"],r["case"],r["target"],int(r["width"])):r for r in comparison}
    assert len(comparison)==len(expected)==72 and len(pools)==6
    assert set(expected)=={(*pool,target,width) for pool,target,width in product(pools,TARGETS,BITS)}
    archived_reference={(r["level"],r["case"]):r for r in get_csv(baseline)}
    all_rows=[]
    for level,case in pools:
        frozen=get_json(root/"frozen"/level/case/"joint.json")
        detail=get_json(root/"outputs/details"/level/case/"joint.json")
        model,reference=frozen["model"],frozen["reference"]
        assert model["variable_ids"]==detail["variable_ids"]
        h=tuple(F(value) for value in model["h"])
        edges={(i,j):F(value) for i,row in enumerate(model["J"])
               for j,value in enumerate(row) if i<j and F(value)}
        n=len(h)
        states=tuple(product((-1,1),repeat=n))

        def evaluate_energy(spins,fields,couplings):
            return sum(f*s for f,s in zip(fields,spins))+sum(
                v*spins[i]*spins[j] for (i,j),v in couplings.items())
        def bitstring(spins):
            return "".join("1" if s>0 else "0" for s in spins)

        ref={bitstring(s):evaluate_energy(s,h,edges) for s in states}
        ref_min=min(ref.values())
        original={s for s,e in ref.items() if e==ref_min}
        assert original==set(reference["optima"])==set(detail["original_optima"])
        gamma=min(e-ref_min for s,e in ref.items() if s not in original)
        assert gamma>0
        old=archived_reference[level,case]
        assert abs(float(gamma)-float(old["gamma"]))<1e-10
        for experiment in detail["experiments"]:
            target,width=experiment["target"],experiment["width"]
            row=expected[level,case,target,width]
            step=F(experiment["step"])
            assert step>0 and F(row["full_scale"])==(2**(width-1)-1)*step
            fields=h if target=="J" else tuple(k*step for k in experiment["h_codes"])
            rounded={(i,j):k*step for i,j,k in experiment["J_codes"] if k}
            delta_h=sum(abs(a-b) for a,b in zip(h,fields))
            delta_j=sum(abs(rounded.get(key,0)-edges.get(key,0))
                        for key in rounded.keys()|edges.keys())
            bound=2*(delta_h+delta_j)
            if target=="J" and width in (8,14):
                assert abs(float(bound)-float(old[f"bound{width}"]))<1e-10
            ratio=bound/gamma
            assert ratio>0
            # Full enumeration also checks infeasible states in each local pool.
            quantum={bitstring(s):evaluate_energy(s,fields,rounded) for s in states}
            ground={s for s,e in quantum.items() if e==min(quantum.values())}
            assert ground=={state["bits"] for state in experiment["ground"]}
            assert len(ground)==int(row["ground_count"])
            assert len(ground&original)==int(row["retained_count"])
            inferior=len(ground-original)
            assert inferior==int(row["suboptimal_ground_count"])+int(row["illegal_ground_count"])
            assert not (ratio<1 and inferior)
            status="Certified" if ratio<1 else ("Inferior state" if inferior else "Enumeration only")
            all_rows.append(dict(level=level,case=case,target=target,bits=width,
                gamma_exact=str(gamma),gamma=float(gamma),twice_error_exact=str(bound),
                twice_error=float(bound),ratio_exact=str(ratio),bound_over_gap=float(ratio),
                original_optima=len(original),retained_optima=len(ground&original),
                inferior_ground_states=inferior,outcome=status))
    assert len(all_rows)==72 and len({(r["level"],r["case"],r["target"],r["bits"]) for r in all_rows})==72
    return pools,all_rows


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def load_source(folder):
    with (folder / "case_results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f)
                if row["mode"] == "joint" and row["reference_feasible"] == "1"]
    pools = sorted({(r["level"],r["case"]) for r in rows},
                   key=lambda pair: (ORDER[pair[0]],pair[1]))
    idx = {(r["level"],r["case"],r["target"],int(r["width"])):r for r in rows}
    assert len(pools) == 6 and len(idx) == len(rows) == 72
    assert set(idx) == {(*pool, mode, width) for pool,mode,width in product(pools,MODES,BITS)}
    for row in rows:
        assert row["lost_all"] == "0" and row["has_illegal"] == "0"
        assert sum(int(row[k]) for k in ("unchanged","lost_some_but_not_all","retained_with_worse")) == 1

    frozen = read_json(folder.parent / "frozen/loose/RC101/joint.json")
    detail = read_json(folder / "details/loose/RC101/joint.json")
    original = frozen["reference"]
    optimum, = original["optima"]
    routes = {k:Fraction(c) for k,c in original["cost_by_legal_state"].items()}
    competitors = sorted(routes.keys() - {optimum})
    assert len(competitors) == 3 and len({routes[k] - routes[optimum] for k in competitors}) == 1
    travel_loss = routes[competitors[0]] - routes[optimum]
    assert frozen["model"]["variable_ids"] == detail["variable_ids"]
    ref_fields = [Fraction(v) for v in frozen["model"]["h"]]
    ref_matrix = frozen["model"]["J"]
    ref_edges = [(i,j,Fraction(ref_matrix[i][j])) for i in range(len(ref_fields))
                 for j in range(i+1,len(ref_fields)) if Fraction(ref_matrix[i][j])]
    def energy(state, fields, edges):
        spins = [2*int(bit)-1 for bit in state]
        return sum(q*v for q,v in zip(fields,spins)) + sum(q*spins[i]*spins[j] for i,j,q in edges)
    gaps_ref = [energy(state,ref_fields,ref_edges)-energy(optimum,ref_fields,ref_edges)
                for state in competitors]
    assert gaps_ref == [travel_loss]*3
    gap_rows = []
    for experiment in detail["experiments"]:
        mode, width = experiment["target"], experiment["width"]
        if mode not in MODES or width not in BITS:
            continue
        step = Fraction(experiment["step"])
        codes = experiment["h_codes"]
        fields = ref_fields if codes is None else [v*step for v in codes]
        edges = [(i,j,v*step) for i,j,v in experiment["J_codes"]]
        energies = {"".join(state):energy(state,fields,edges)
                    for state in product("01",repeat=len(fields))}
        minimum = min(energies.values())
        exact_ground = {state for state,e in energies.items() if e == minimum}
        assert exact_ground == {solution["bits"] for solution in experiment["ground"]}
        assert optimum in exact_ground
        for state in [optimum,*competitors]:
            loss = routes[state]-routes[optimum]
            gap = energies[state]-minimum
            gap_rows.append(dict(target=mode,width=width,state=state,
                                 energy_gap_exact=str(gap),energy_gap=float(gap),
                                 extra_drive_min=float(loss)))
    assert len(gap_rows) == 48
    assert sum(r["energy_gap"] == 0 and r["extra_drive_min"] > 0 for r in gap_rows) == 3
    return pools, idx, rows, gap_rows, travel_loss


def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))

def retention_data(outputs,pools):
    rows = csv_rows(outputs/"case_results.csv")
    keys = {(r["mode"],r["level"],r["case"],r["target"],int(r["width"])):r for r in rows}
    assert len(rows)==len(keys)==432
    modes,levels,instances,targets,bits=(sorted({key[i] for key in keys}) for i in range(5))
    assert set(keys)==set(product(modes,levels,instances,targets,bits))
    finite={key for key,r in keys.items() if r["reference_feasible"]=="1"}
    expected={(mode,*pool,target,width)
              for (mode,_),pool,target,width in product(ATTACHMENTS,pools,MODES,BITS)}
    assert finite==expected and len(finite)==144
    outcomes={}
    exported=[]
    for key in sorted(finite):
        r=keys[key]
        flags={"Exact":int(r["unchanged"]),
               "Partial":int(r["lost_some_but_not_all"]),
               "Longer tie":int(r["retained_with_worse"])}
        assert sum(flags.values())==1 and r["lost_all"]==r["has_illegal"]=="0"
        retained,total=int(r["retained_count"]),int(r["ref_opt_count"])
        outcome=next(label for label,flag in flags.items() if flag)
        assert (retained<total)==(outcome=="Partial")
        outcomes[key]=(outcome,retained/total)
        exported.append({**r,"display_status":outcome,"retained_fraction":retained/total})
    return outcomes,exported


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment", type=Path)
    args = cli.parse_args()
    out = Path(__file__).resolve().parent / "data"
    pools, _, _, gaps, _ = load_source(args.experiment / "outputs")
    _, retention = retention_data(args.experiment / "outputs", pools)
    _, bounds = evaluate(args.experiment, out / "gap_bound_reference.csv")
    schedule_ids = {state: f"S{i+1}" for i, state in enumerate(
        sorted({row["state"] for row in gaps if row["extra_drive_min"] > 0}))}
    for row in gaps:
        row["schedule"] = schedule_ids.get(row["state"], "Original optimum")
    save_csv(out / "precision-certificate-data.csv", bounds)
    save_csv(out / "precision-source-data.csv", retention)
    save_csv(out / "rc101-energy-gaps.csv", gaps)
    print(f"Verified {len(bounds)} certificates, {len(retention)} retention rows and {len(gaps)} gaps.")


if __name__ == "__main__":
    main()
