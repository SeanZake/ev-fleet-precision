"""从落盘模型、码值独立重算全部最低状态；自旋多项式展开为二进制多项式。"""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction as F
from math import lcm
from pathlib import Path
from prepare_precision import HERE, read, digest


def nearest_even(r):
    floor,rem=divmod(r.numerator,r.denominator)
    return floor + int(2*rem>r.denominator or (2*rem==r.denominator and floor%2==1))


def binary_minima(h,j):
    n=len(h)
    linear=[2*v for v in h]
    partners=[[] for _ in h]
    for a,b,v in j:
        linear[a]-=2*v
        linear[b]-=2*v
        partners[a].append((b,4*v))
    den=lcm(*(v.denominator for v in linear),*(v.denominator for group in partners for b,v in group))
    linear=[int(v*den) for v in linear]
    terms=[[(b,int(v*den)) for b,v in group] for group in partners]
    energy=[0]*(1<<n)
    for mask in range(1,len(energy)):
        bit=mask & -mask
        i=bit.bit_length()-1
        rest=mask-bit
        energy[mask]=energy[rest]+linear[i]+sum(v for b,v in terms[i] if rest & (1<<b))
    best=min(energy)
    return {format(k,f"0{n}b")[::-1] if n else "" for k,v in enumerate(energy) if v==best}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen",type=Path,default=HERE/"frozen")
    ap.add_argument("--out",type=Path,default=HERE/"outputs")
    args=ap.parse_args()
    protocol=read(HERE/"protocol.json")
    count=0
    with (args.out/"case_results.csv").open(encoding="utf-8-sig",newline="") as file:
        detail_rows={(r["level"],r["case"],r["mode"],r["target"],int(r["width"])):r for r in csv.DictReader(file)}
    for lv in protocol["charge_window_start_min"]:
        for case in protocol["case_sha256"]:
            for mode in protocol["modes"]:
                path=args.frozen/lv/case/(mode+".json")
                original=read(path)
                model=original["model"]
                h=list(map(F,model["h"]))
                edges=[(a,b,F(v)) for a,row in enumerate(model["J"]) for b,v in enumerate(row) if F(v)]
                scale=max([abs(v) for v in h]+[abs(v) for _,_,v in edges],default=F(0))
                out=read(args.out/"details"/lv/case/(mode+".json"))
                assert out["frozen_sha256"]==digest(path)
                assert binary_minima(h,edges)==set(original["reference"]["reference_ground"])
                expected={(t,b) for t in protocol["targets"] for b in protocol["widths"]}
                assert {(e["target"],e["width"]) for e in out["experiments"]}==expected
                for e in out["experiments"]:
                    width=e["width"]
                    step=scale/(2**(width-1)-1)
                    def encode(v):
                        return nearest_even(v/step) if step else 0
                    assert F(e["step"])==step and F(e["full_scale"])==scale
                    je=[(a,b,encode(v)) for a,b,v in edges]
                    assert je==[tuple(t) for t in e["J_codes"]]
                    hc=[encode(v) for v in h] if e["target"]=="hJ" else None
                    assert hc==e["h_codes"]
                    words=binary_minima(h if hc is None else [v*step for v in hc],[(a,b,k*step) for a,b,k in je])
                    assert words=={w["bits"] for w in e["ground"]}
                    legal=original["reference"]["cost_by_legal_state"]
                    opt=set(original["reference"]["optima"])
                    row=detail_rows[lv,case,mode,e["target"],width]
                    if legal:
                        flags=(words==opt,bool(words&opt and ((words & legal.keys())-opt)),not words&opt,
                               bool(words-legal.keys()),bool(words&opt and opt-words))
                        cols=["unchanged","retained_with_worse","lost_all","has_illegal","lost_some_but_not_all"]
                        assert all(int(row[k])==bool(v) for k,v in zip(cols,flags))
                        costs=[Decimal(legal[w])-Decimal(original["reference"]["best_fleet_min"]) for w in words if w in legal]
                        assert (Decimal(row["worst_legal_loss_min"]) if row["worst_legal_loss_min"] else None)==max(costs,default=None)
                    count+=1
    print("Independent binary-energy and rounding checks:",count)

if __name__=="__main__":
    main()

