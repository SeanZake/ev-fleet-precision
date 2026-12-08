"""Exact feasible route-set enumeration, Hamiltonian construction and export."""
from collections import Counter
import csv
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import random
from make_pool import HERE, INPUT, CASES, read, save, sha

WIDTHS = (8,14)
COMMON = 127*8191


def check_original(rows, indices, customers, vehicles):
    picked = [rows[i] for i in indices]
    reservations = [tuple(s) for r in picked for s in r["slots"]]
    return (sorted(r["vehicle"] for r in picked)==list(range(1,vehicles+1)) and
            sorted(j for r in picked for j in r["route"])==list(range(1,customers+1)) and
            len(reservations)==len(set(reservations)))


def legal_states(rows, vehicles, customers):
    groups = [[i for i,r in enumerate(rows) if r["vehicle"]==v] for v in range(1,vehicles+1)]
    groups.sort(key=len)
    orders = [sum(1<<(k-1) for k in r["route"]) for r in rows]
    slots = sorted({tuple(s) for r in rows for s in r["slots"]})
    blocks = [sum(1<<slots.index(tuple(s)) for s in r["slots"]) for r in rows]
    can_cover = [0]*(vehicles+1)
    for g in reversed(range(vehicles)):
        can_cover[g]=can_cover[g+1]
        for i in groups[g]:
            can_cover[g] |= orders[i]
    full = (1<<customers)-1
    def visit(g, used, booked, picked):
        if used | can_cover[g] != full:
            return
        if g == vehicles:
            yield tuple(sorted(picked))
            return
        for i in groups[g]:
            if not (used & orders[i] or booked & blocks[i]):
                yield from visit(g+1,used | orders[i],booked | blocks[i],picked+[i])
    return list(visit(0,0,0,[]))


def poly(q, chosen):
    return sum(q[i][i] for i in chosen)+sum(q[i][j] for i,j in combinations(sorted(chosen),2))


def business_model(rows, vehicles, customers, costs, unit):
    n = len(rows)
    groups = [tuple(i for i,r in enumerate(rows) if r["vehicle"]==v) for v in range(1,vehicles+1)]
    eq = set(groups)
    eq.update(tuple(i for i,r in enumerate(rows) if k in r["route"]) for k in range(1,customers+1))
    assert () not in eq
    centered = costs.copy()
    base = spread = 0
    for group in groups:
        low = min(costs[i] for i in group)
        spread += max(costs[i] for i in group)-low
        base += low
        for i in group:
            centered[i] -= low
    penalty = spread+unit
    q = [[0]*n for _ in range(n)]
    for i in range(n):
        q[i][i] = centered[i]
    for indices in sorted(eq):
        for i in indices:
            q[i][i] -= penalty
        for i,j in combinations(indices,2):
            q[i][j] += 2*penalty
    blocks = [set(map(tuple,r["slots"])) for r in rows]
    conflicts = []
    for i,j in combinations(range(n),2):
        if rows[i]["vehicle"]!=rows[j]["vehicle"] and blocks[i]&blocks[j]:
            q[i][j] += penalty
            conflicts.append((i,j))
    return q,dict(base=base,spread=spread,penalty=penalty,constant=base+penalty*len(eq),
                  centered=centered,eq=sorted(eq),conflicts=conflicts)


def spin_encode(q,bits):
    n=len(q)
    j4 = {(i,j):q[i][j] for i,j in combinations(range(n),2) if q[i][j]}
    h4 = [2*q[i][i] for i in range(n)]
    for (i,j),x in j4.items():
        h4[i]+=x
        h4[j]+=x
    a4=max(map(abs,[*h4,*j4.values()]))
    m=2**(bits-1)-1
    factor=COMMON//m
    rounded = {ij:round(Fraction(val*m,a4)) for ij,val in j4.items()}
    # Integer binary coefficients in units 1/(2*COMMON) of a cost tick.
    num = [[0]*n for _ in range(n)]
    for i,val in enumerate(h4):
        num[i][i]=COMMON*val
    for (i,j),code in rounded.items():
        t=a4*code*factor
        num[i][j]=2*t
        num[i][i]-=t
        num[j][j]-=t
    err = sum(abs(a4*code-m*j4[ij]) for ij,code in rounded.items())
    return num,dict(h4=h4,a4=a4,m=m,codes=[[i,j,c] for (i,j),c in rounded.items()],
                    j4=j4,error=Fraction(err,4*m))


def stats(q):
    n=len(q)
    graph=[set() for _ in q]
    for i,j in combinations(range(n),2):
        if q[i][j]:
            graph[i].add(j)
            graph[j].add(i)
    unseen=set(range(n))
    sizes=[]
    while unseen:
        todo=[unseen.pop()]
        size=0
        while todo:
            i=todo.pop()
            size+=1
            for j in graph[i]&unseen:
                unseen.remove(j)
                todo.append(j)
        sizes.append(size)
    edges=sum(map(len,graph))//2
    return dict(active_variables=sum(q[i][i]!=0 or bool(graph[i]) for i in range(n)),
                nonzero_diagonal=sum(q[i][i]!=0 for i in range(n)),strict_upper_nonzero=edges,
                upper_density=edges/(n*(n-1)/2),min_degree=min(map(len,graph)),
                max_degree=max(map(len,graph)),component_sizes=sorted(sizes,reverse=True))


def literal(val, places):
    if val == 0:
        return "-0.0"
    digits=str(abs(val)).zfill(places+1)
    return ("-" if val<0 else "")+digits[:-places]+"."+(digits[-places:].rstrip("0") or "0")


def write_matrix(path, q, places):
    with path.open("w",encoding="ascii",newline="") as f:
        w=csv.writer(f)
        for row in q:
            w.writerow([literal(x,places) for x in row])
    raw=path.read_bytes()
    lines=list(csv.reader(raw.decode("ascii").splitlines()))
    assert len(lines)==100 and all(len(row)==100 for row in lines) and raw.count(b'\r\n')==100
    assert all(Fraction(v)*10**places==q[i][j] for i,row in enumerate(lines) for j,v in enumerate(row))


def refine_bound(k,groups,lbs,model,low,scale,q,num,initial):
    # Split only near-threshold 14-bit cases. Discard a subtree once even its lower
    # bound exceeds the best feasible energy. No statistical solver enters this proof.
    extra=[set(row) for row in model["eq"] if tuple(row) not in {tuple(g) for g in groups}]
    conflicts={tuple(pair) for pair in model["conflicts"]}
    sizes=[len(g) for g in groups]
    suffix=[set() for _ in range(len(groups)+1)]
    sums=[]
    for g in groups:
        acc=[0]
        for val in sorted(lbs[i] for i in g):
            acc.append(acc[-1]+val)
        sums.append(acc)
    for ix in reversed(range(len(groups))):
        suffix[ix]=suffix[ix+1].union(groups[ix])
    pen=2*scale*model["penalty"]
    fixed=2*((model["base"]-model["constant"])*scale-low)
    @lru_cache(maxsize=None)
    def remaining(g,left):
        if g==len(groups):
            return 0 if left==0 else None
        choices=[]
        for t in range(min(sizes[g],left)+1):
            tail=remaining(g+1,left-t)
            if tail is not None:
                choices.append(tail+sums[g][t]+pen*(t-1)**2)
        return min(choices) if choices else None
    stack=[(0,k,(),0,0)]
    lower=None
    nodes=0
    while stack:
        g,left,sel,cost,past=stack.pop()
        nodes+=1
        if nodes>100000:
            return initial
        picked=set(sel)
        extra_pen=sum((len(row&picked)-1)**2 for row in extra
                      if len(row&picked)>1 or (not row&picked and row.isdisjoint(suffix[g])))
        extra_pen+=sum((i,j) in conflicts for i,j in combinations(sorted(sel),2))
        tail=remaining(g,left)
        if tail is None:
            continue
        val=fixed+cost+pen*(past+extra_pen)+tail
        # For an illegal completion there is always at least one violated constraint.
        # A second bound uses cheapest remaining individual scores, drops all group penalties.
        val=max(val,fixed+cost+sum(sorted(lbs[i] for i in suffix[g])[:left])+pen)
        if val>0:
            lower=val if lower is None else min(lower,val)
            continue
        if g==len(groups):
            if past+extra_pen:
                exact=2*(poly(num,sel)-low)
                lower=exact if lower is None else min(lower,exact)
            continue
        for t in range(min(sizes[g],left)+1):
            future=remaining(g+1,left-t)
            if future is None:
                continue
            family_bound=fixed+cost+pen*(past+extra_pen+(t-1)**2)+sums[g][t]+future
            if family_bound>0:
                lower=family_bound if lower is None else min(lower,family_bound)
                continue
            for choice in combinations(groups[g],t):
                stack.append((g+1,left-t,sel+choice,cost+sum(lbs[i] for i in choice),past+(t-1)**2))
    return max(initial,Fraction(lower,2*scale)) if lower is not None else initial


def cardinality_certificate(q,num,model,rows,low,refine):
    # Lower bound the quantized energy of every illegal binary string by its Hamming weight.
    n=len(q)
    scale=2*COMMON
    dif=[[num[i][j]-q[i][j]*scale for j in range(n)] for i in range(n)]
    prefix=[]
    for i in range(n):
        terms=sorted(min(0,dif[min(i,j)][max(i,j)]) for j in range(n) if j!=i)
        s=[0]
        for x in terms:
            s.append(s[-1]+x)
        prefix.append(s)
    margins=[]
    groups=[[i for i,r in enumerate(rows) if r["vehicle"]==v] for v in sorted({r["vehicle"] for r in rows})]
    for k in range(n+1):
        lbs=[2*(model["centered"][i]*scale+dif[i][i])+prefix[i][max(0,k-1)] for i in range(n)]
        # For each fleet occupancy, select the cheapest lower bounds within each vehicle.
        # The all-one occupancy of an illegal string must violate at least one other rule.
        dp={(0,False):0}
        for group in groups:
            acc=[0]
            for val in sorted(lbs[i] for i in group):
                acc.append(acc[-1]+val)
            nxt={}
            for (total,broken),lb in dp.items():
                for t in range(min(k-total,len(group))+1):
                    state=(total+t,broken or t!=1)
                    value=lb+acc[t]+2*scale*model["penalty"]*(t-1)**2
                    if state not in nxt or value<nxt[state]:
                        nxt[state]=value
            dp=nxt
        bound=min(lb+(0 if broken else 2*scale*model["penalty"])
                  for (total,broken),lb in dp.items() if total==k)
        fixed=(model["base"]-model["constant"])*scale
        margin=Fraction(2*(fixed-low)+bound,2*scale)
        if refine and margin<=0:
            margin=refine_bound(k,groups,lbs,model,low,scale,q,num,margin)
        margins.append(margin)
    return min(margins)


def run(name):
    pool=read(HERE/"results"/name/"pool.json")
    rows=pool["candidates"]
    n=len(rows)
    assert n==100
    legal=legal_states(rows,pool["vehicles"],pool["customers"])
    assert {i for p in legal for i in p}==set(range(n))
    assert all(check_original(rows,p,25,pool["vehicles"]) for p in legal)
    legacy=[tuple(sorted(i-1 for i in p)) for p in pool["legacy_plans"]]
    assert set(legacy)<=set(legal)
    decimals=[Decimal(r["drive_decimal"]) for r in rows]
    unit=10**max(-x.as_tuple().exponent for x in decimals)
    costs=[int(Fraction(x)*unit) for x in decimals]
    c={p:sum(costs[i] for i in p) for p in legal}
    best=min(c.values())
    q,model=business_model(rows,pool["vehicles"],25,costs,unit)
    assert all(poly(q,p)+model["constant"]==value for p,value in c.items())
    probes=[[],list(range(n))]
    rng=random.Random(177)
    probes += [sorted(rng.sample(range(n),rng.randrange(1,n))) for _ in range(30)]
    for p in probes:
        selected=set(p)
        violations=sum((len(selected.intersection(s))-1)**2 for s in model["eq"])
        violations+=sum(i in selected and j in selected for i,j in model["conflicts"])
        assert (not violations)==check_original(rows,p,25,pool["vehicles"])
        assert (poly(q,p)+model["constant"]==model["base"]+model["penalty"]*violations+
                sum(model["centered"][i] for i in p))
    baseline=min(c[p] for p in legacy)
    optimum=[p for p,x in c.items() if x==best]
    summary=dict(instance=name,raw_data_sha256=sha(INPUT/"data"/(name+".txt")),cost_ticks_per_minute=unit,
            exact_best_cost_ticks=best,old_best_min=baseline/unit,best_min=best/unit,
            business_optima_1based=[[i+1 for i in p] for p in optimum],legal_count=len(legal),
            old_legal_count=len(legacy),unique_vehicle_routes=len({(r["vehicle"],tuple(r["route"])) for r in rows}),
            unique_sequences=len({tuple(r["route"]) for r in rows}),vehicles=pool["vehicles"],
            distinct_order_sets=len({tuple(sorted(r["route"])) for r in rows}),reference_stats=stats(q),
            penalty_min=model["penalty"]/unit,exactly_one_rows=len(model["eq"]),
            cross_vehicle_charger_conflict_pairs=len(model["conflicts"]),encodings={})
    save(HERE/"results"/name/"reference_model.json",dict(cost_ticks_per_minute=unit,**model))
    encodings={b:spin_encode(q,b) for b in WIDTHS}
    places=len(str(max(abs(v) for matrix,_ in encodings.values() for row in matrix for v in row)))
    out=HERE/"UPLOAD"
    out.mkdir(exist_ok=True)
    for bits,(num,spin) in encodings.items():
        path=out/f"{name}_ALNS100_J{bits:02}.csv"
        write_matrix(path,num,places)
        # Compare binary polynomial to quantized spin-energy changes relative to x=0.
        jcodes=spin["codes"]
        for p in probes:
            s=set(p)
            delta=sum(spin["h4"][i]*spin["m"] for i in p)
            delta-=sum(spin["a4"]*code for i,j,code in jcodes if (i in s)!=(j in s))
            assert poly(num,p)==delta*(COMMON//spin["m"])
        energy={p:poly(num,p) for p in legal}
        low=min(energy.values())
        winners=[p for p,val in energy.items() if val==low]
        # For all illegal states E_ref >= base+P; shifts from J rounding are bounded by B.
        # Full H has the same spin constant; Ehat(p)=Eref(p)+sum (Jhat-J)*s_i*s_j.
        shift_zero=sum(Fraction(spin["a4"]*code,spin["m"])-spin["j4"][i,j] for i,j,code in jcodes)/4
        min_legal_hat=model["constant"]+shift_zero+Fraction(low,2*COMMON)
        margin_l1=model["base"]+model["penalty"]-spin["error"]-min_legal_hat
        margin_k=cardinality_certificate(q,num,model,rows,low,bits==14)
        margin=max(margin_l1,margin_k)
        meta=dict(file=path.name,sha256=sha(path),**stats(num),min_over_legal_count=len(winners),
                  business_optima_at_min_over_legal=len(set(winners)&set(optimum)),
                  min_over_legal_worst_loss_min=(max(c[p] for p in winners)-best)/unit,
                  best_legal_encoded_1based=[[i+1 for i in p] for p in winners],
                  illegal_exclusion_certified=margin>0,illegal_certificate_margin_min=float(margin/unit),
                  l1_bound_margin_min=float(margin_l1/unit),cardinality_bound_margin_min=float(margin_k/unit),
                  exported_units_per_minute=str(Fraction(2*COMMON*unit,10**places)),
                  J_nonzero_codes=sorted({code for _,_,code in jcodes if code}))
        assert meta["component_sizes"]==[100] and meta["min_degree"]>0
        summary["encodings"][bits]=meta
        save(HERE/"results"/name/f"J{bits:02}_encoding.json",dict(full_scale_4ticks=spin["a4"],
             field_4ticks=spin["h4"],couplings_0based=spin["codes"],max_code=spin["m"],
             output_denominator=10**places,common_grid_multiplier=COMMON))
    save(HERE/"results"/name/"exact.json",summary)
    print(name,summary["legal_count"],summary["best_min"],[(b,v["strict_upper_nonzero"],v["illegal_exclusion_certified"]) for b,v in summary["encodings"].items()])


if __name__=="__main__":
    for instance in CASES:
        run(instance)
