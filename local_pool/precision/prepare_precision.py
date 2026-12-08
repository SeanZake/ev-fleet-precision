"""生成六个固定初始派单、十八个候选池，并用第四步方法计算参考答案。"""
import argparse
from decimal import Decimal, getcontext
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def make_reference(case, pool, baseline, mode):
    from business import BusinessChecker
    from energy import build_model, qubo_energy, ising_energy
    check = BusinessChecker(case,pool,baseline)
    travel = [[Decimal(str(v)) for v in row] for row in case.travel]
    model = build_model(pool,travel,range(1,len(case.nodes)),mode)
    ids = model["variable_ids"]
    if len(ids)>12 or len(set(ids))!=len(ids):
        raise ValueError("变量数或顺序有误")
    legal = {}
    minimum = None
    ground = []
    for bits in product((0,1),repeat=len(ids)):
        word = "".join(map(str,bits))
        physical = check.check(bits)
        ok = physical is not None and (mode == "joint" or physical[1])
        eq = qubo_energy(bits,model["Q"],model["qubo_constant"])
        ei = ising_energy([2*x-1 for x in bits],model["h"],model["J"],model["ising_offset"])
        plain = model["baseline"] + sum(x*c for x,c in zip(bits,model["adjusted_cost"]))
        if eq != ei or (eq == plain) != ok or eq < plain:
            raise ValueError(f"{case.name}/{mode}/{word} 参考能量检验失败")
        if ok:
            if eq != physical[0]:
                raise ValueError("参考能量与行驶时间不符")
            legal[word]=physical[0]
        if minimum is None or ei < minimum:
            minimum,ground=ei,[word]
        elif ei == minimum:
            ground.append(word)
    if len(legal)!=pool[mode+"_feasible_count"]:
        raise ValueError("业务可行数不一致")
    best=min(legal.values(),default=None)
    opt=[w for w,c in legal.items() if c==best]
    if legal and set(opt)!=set(ground):
        raise ValueError("候选池最优集合与参考基态不符")
    return model,dict(cost_by_legal_state=legal,best_fleet_min=best,optima=opt,reference_ground=ground)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=HERE.parent)
    parser.add_argument("--frozen",type=Path,default=HERE/"frozen")
    args=parser.parse_args()
    project=args.project.resolve()
    phase4=project/"exact"
    sys.path[:0]=[str(phase4),str(project)]
    from candidates import generate
    from main import load_base
    from routing import Case
    getcontext().prec=64
    spec=spec_from_file_location("step5_routing",project/"routing.py")
    local_routing=module_from_spec(spec)
    spec.loader.exec_module(local_routing)
    protocol=read(HERE/"protocol.json")
    local_routing.ROOT=HERE
    local_routing.HASHES=protocol["case_sha256"]
    if digest(project/"config.json")!=protocol["stage3_config_sha256"]:
        raise ValueError("第三步基础参数已改变，请核对研究版本")
    cfg=read(project/"config.json")
    frozen=args.frozen.resolve()
    files={}
    def keep(relative,data):
        path=frozen/relative
        save(path,data)
        files[relative]=digest(path)
    matched=0
    for case_name in protocol["case_sha256"]:
        study_case=local_routing.Case(case_name,cfg)
        old=case_name.endswith("101")
        if old:
            base=load_base(Case(case_name,cfg),project/"results"/case_name)
            allocation={k:v for k,v in base.items() if k not in ("preferred","signature","description")}
            origin="stage3 frozen"
        else:
            from gnn import fit_and_decode
            _,allocation=fit_and_decode(study_case)
            origin="one deterministic per-instance fit, stage3 implementation"
        allocation.update(instance=case_name,origin=origin)
        keep(f"bases/{case_name}.json",allocation)
        for level,start in protocol["charge_window_start_min"].items():
            case=local_routing.Case(case_name,dict(cfg,charge_window_start=start))
            routes=allocation["routes"]
            intent={str(v):next(iter(case.options(v,r)),None) for v,r in enumerate(routes,1)}
            base=dict(allocation,preferred=intent)
            pool=generate(case,base)
            tag=f"{level}/{case_name}"
            reuse=old and level in ("loose","tight")
            if reuse:
                scen="results" if level=="loose" else "results_stress"
                previous=read(project/scen/case_name/"pool.json")
                if (previous.pop("initial_schedule_sha256")!=digest(project/scen/case_name/"initial_schedule.json")
                        or json.loads(json.dumps(pool))!=previous):
                    raise ValueError("冻结候选池与第三步不一致")
            keep(tag+"/pool.json",pool)
            for mode in protocol["modes"]:
                model,ref=make_reference(case,pool,base,mode)
                if reuse:
                    earlier=phase4/"outputs"/scen/case_name
                    prev=read(earlier/(mode+"_model.json"))
                    prev_ref=read(earlier/"solutions.json")["results"][mode]
                    if (json.loads(json.dumps(model,default=str))!=prev
                            or set(ref["optima"])!={r["bits"] for r in prev_ref["all_business_optima"]}):
                        raise ValueError("第四步模型或最优解未复现")
                    matched+=1
                keep(tag+f"/{mode}.json",dict(model=model,reference=ref))
            print(level,case_name,"variables",len(pool["candidates"]),"feasible",pool["joint_feasible_count"],flush=True)
    scripts=[project/x for x in ("gnn.py","routing.py","candidates.py","main.py")]
    scripts.extend(phase4/x for x in ("energy.py","business.py"))
    save(frozen/"manifest.json",dict(protocol_sha256=digest(HERE/"protocol.json"),files=files,
          stage4_models_matched=matched, source_code={p.name:digest(p) for p in scripts},
          config=cfg,prepare_sha256=digest(Path(__file__))))
    print("Stage 4 models matched:",matched)

if __name__=="__main__":
    main()

