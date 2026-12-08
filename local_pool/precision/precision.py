"""电脑端输入位宽实验。最近偶数舍入、基态枚举均采用精确整数/有理数。"""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import combinations, product
from collections import Counter
from math import lcm
from pathlib import Path
from prepare_precision import HERE, digest, read, save


def integer_ground(fields, edges):
    """将所有项乘同一个正公分母，精确比较能量。状态无关的偏移不影响基态。"""
    denom=lcm(*(x.denominator for x in fields),*(x.denominator for _,_,x in edges))
    h=[int(x*denom) for x in fields]
    interactions=[(i,j,int(v*denom)) for i,j,v in edges if v]
    best=None
    winners=[]
    for spins in product((-1,1),repeat=len(h)):
        energy=sum(v*s for v,s in zip(h,spins))
        energy+=sum(v*spins[i]*spins[j] for i,j,v in interactions)
        if best is None or energy<best:
            best=energy
            winners=[]
        if energy==best:
            winners.append("".join("1" if s==1 else "0" for s in spins))
    return winners


def quantize(h,edges,scale,width,target):
    maximum=2**(width-1)-1
    step=scale/maximum if scale else Fraction(0)
    def code(v):
        return round(v/step) if step else 0
    jcodes=[(i,j,code(v)) for i,j,v in edges]
    hcodes=[code(v) for v in h] if target=="hJ" else None
    fields=[k*step for k in hcodes] if hcodes is not None else h
    couplings=[(i,j,k*step) for i,j,k in jcodes]
    return fields,couplings,dict(full_scale=str(scale),step=str(step),maximum_code=maximum,
                                 h_codes=hcodes,J_codes=jcodes)


def classify(opt,cost,ground):
    orig=set(opt)
    win=set(ground)
    new_bad=(win & cost.keys())-orig
    hit=orig & win
    illegal=win-cost.keys()
    legal_costs=[cost[w] for w in win if w in cost]
    best=min(cost.values(),default=None)
    feasible=best is not None
    return dict(reference_feasible=int(feasible),reference_best_min=best,
                ground_count=len(win),retained_count=len(hit),ref_opt_count=len(orig),
                suboptimal_ground_count=len(new_bad),illegal_ground_count=len(illegal),
                unchanged=int(win==orig) if feasible else None,
                retained_with_worse=int(bool(hit and new_bad)) if feasible else None,
                lost_all=int(not hit) if feasible else None,
                has_illegal=int(bool(illegal)) if feasible else None,
                lost_some_but_not_all=int(bool(hit and orig-win)) if feasible else None,
                best_legal_loss_min=min(legal_costs)-best if legal_costs else None,
                worst_legal_loss_min=max(legal_costs)-best if legal_costs else None)


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def diagnose(pool, customers):
    outside=list(pool["fixed_vehicles"].values())
    groups=[[p for p in pool["candidates"] if p["vehicle"]==v] for v in pool["local"]]
    empty=[v for v,g in zip(pool["local"],groups) if not g]
    cover_ok=clean=0
    for local in product(*groups):
        plans=outside+list(local)
        if any(p is None for p in plans):
            continue
        if Counter(i for p in plans for i in p["route"]) != Counter(range(1,customers+1)):
            continue
        cover_ok+=1
        slots=[tuple(s) for p in plans for s in p["slots"]]
        clean+=len(slots)==len(set(slots))
    if clean!=pool["joint_feasible_count"]:
        raise ValueError("独立组合诊断与冻结结果不符")
    if clean:
        reason="可行"
    elif pool["fixed_errors"]:
        reason="组外冻结计划不可执行"
    elif empty:
        reason="至少一辆局部车没有候选"
    elif not cover_ok:
        reason="每车选一条后没有正确覆盖订单的组合"
    else:
        reason="所有订单覆盖正确的组合均抢桩"
    return dict(variables=len(pool["candidates"]),empty_vehicles=",".join(map(str,empty)),
                order_covering_combinations=cover_ok,joint_feasible_combinations=clean,reason=reason)


def paper_table(path,rows,primary):
    lines=["# 输入系数量化对联合调度候选池最优解的影响","",
           f"主对照模式为 {primary['mode']}，量化对象为 {primary['target']}。每格为场景数，末列单位为行驶分钟。","",
           "| 紧张程度 | 位宽 | 全部 | 参考可行 | 无解 | 集合完全保留 | 原优与更差合法解并列 | 原优全部退出 | 出现非法基态 | 部分原优退出 | 最坏合法损失 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        label={"loose":"宽松","medium":"中等","tight":"紧张"}[r["level"]]
        values=[r[k] for k in ("width","total_cases","feasible_cases","infeasible_cases","unchanged",
                "retained_with_worse","lost_all","has_illegal","lost_some_but_not_all")]
        loss=r["worst_observed_loss_min"]
        lines.append("| "+" | ".join([label,*map(str,values),format(loss,".6f") if loss is not None else "—"])+" |")
    lines.extend(["","现象统计仅使用原模型有合法解的场景。各指标独立计数，可能重叠。“部分原优退出”表示至少保留一个、也至少失去一个原业务最优方案。最坏合法损失是各合法量化基态较原最优值多走的最大分钟数。","",
                  "本表计算软件量化后能量最低的全部状态；上机采到这些状态的频率须另行测量。"])
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("mode","target","width","level"))].append(row)
    table=[]
    for (mode,target,width,level),members in groups.items():
        valid=[r for r in members if r["reference_feasible"]]
        line=dict(mode=mode,target=target,width=width,level=level,total_cases=len(members),
                  feasible_cases=len(valid),infeasible_cases=len(members)-len(valid))
        for key in ("unchanged","retained_with_worse","lost_all","has_illegal","lost_some_but_not_all"):
            line[key]=sum(r[key] for r in valid)
        losses=[r["worst_legal_loss_min"] for r in valid if r["worst_legal_loss_min"] is not None]
        line["cases_with_legal_ground"]=len(losses)
        line["worst_observed_loss_min"]=max(losses,default=None)
        table.append(line)
    return table


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen",type=Path,default=HERE/"frozen")
    ap.add_argument("--out",type=Path,default=HERE/"outputs")
    args=ap.parse_args()
    getcontext().prec=64
    protocol=read(HERE/"protocol.json")
    manifest=read(args.frozen/"manifest.json")
    if manifest["protocol_sha256"] != digest(HERE/"protocol.json"):
        raise ValueError("协议已改变，请重新建立独立的冻结结果")
    for name,expected in manifest["files"].items():
        if digest(args.frozen/name)!=expected:
            raise ValueError("输入内容不匹配: "+name)
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    inventory=[]
    for level in protocol["charge_window_start_min"]:
        for case_name in protocol["case_sha256"]:
            pool=read(args.frozen/level/case_name/"pool.json")
            inventory.append(dict(level=level,case=case_name,**diagnose(pool,manifest["config"]["customers"])))
            for mode in protocol["modes"]:
                path=args.frozen/level/case_name/(mode+".json")
                bundle=read(path)
                model,ref=bundle["model"],bundle["reference"]
                fields=[Fraction(v) for v in model["h"]]
                edges=[(i,j,Fraction(model["J"][i][j])) for i,j in combinations(range(len(fields)),2)
                       if Fraction(model["J"][i][j])]
                if set(integer_ground(fields,edges))!=set(ref["reference_ground"]):
                    raise ValueError("未量化整数枚举未通过第四步对照")
                cost={w:Decimal(c) for w,c in ref["cost_by_legal_state"].items()}
                scale=max([abs(x) for x in fields]+[abs(x) for _,_,x in edges],default=Fraction(0))
                experiments=[]
                model_hash=digest(path)
                for target in protocol["targets"]:
                    for width in protocol["widths"]:
                        h,j,codes=quantize(fields,edges,scale,width,target)
                        ground=integer_ground(h,j)
                        metrics=classify(ref["optima"],cost,ground)
                        rows.append(dict(level=level,case=case_name,mode=mode,target=target,
                                  width=width,variables=len(fields),penalty=model["penalty"],
                                  full_scale=str(scale),**metrics))
                        experiments.append(dict(target=target,width=width,**codes,ground=[
                            dict(bits=w,business_min=cost.get(w),original_optimum=w in ref["optima"],
                                 candidate_ids=[p for p,b in zip(model["variable_ids"],w) if b=="1"])
                            for w in ground]))
                save(args.out/"details"/level/case_name/(mode+".json"),dict(case=case_name,
                     mode=mode,level=level,frozen_sha256=model_hash,variable_ids=model["variable_ids"],
                     original_optima=ref["optima"],experiments=experiments))
    table=summarize(rows)
    primary=protocol["primary"]
    main_table=[r for r in table if r["mode"]==primary["mode"] and r["target"]==primary["target"]
                and r["width"] in primary["widths"]]
    write_csv(args.out/"core_table.csv",main_table)
    paper_table(args.out/"论文核心表.md",main_table,primary)
    write_csv(args.out/"pool_inventory.csv",inventory)
    write_csv(args.out/"all_counts.csv",table)
    write_csv(args.out/"case_results.csv",rows)
    save(args.out/"run_manifest.json",dict(protocol_sha256=manifest["protocol_sha256"],
         frozen_manifest_sha256=digest(args.frozen/"manifest.json"),analysis_sha256=digest(Path(__file__)),
         cases=len(protocol["case_sha256"])*len(protocol["charge_window_start_min"]),model_width_evaluations=len(rows)))
    print("case/model/target/width rows:",len(rows))
    for row in main_table:
        print(row["level"],row["width"],"feasible",row["feasible_cases"],"same",row["unchanged"],
              "lost_all",row["lost_all"],"has_illegal",row["has_illegal"])
    print(args.out/"core_table.csv")

if __name__=="__main__":
    main()

