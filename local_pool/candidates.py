"""从冻结的派单与占桩意向中抽取一个局部联合调度问题。"""
from itertools import combinations, product
from routing import occupied

def select_vehicles(case, routes, intents):
    active = list(routes)
    def conflicts(v):
        return [w for w in active if w != v and occupied(intents[v]) & occupied(intents[w])]
    def risk(v):
        intent = intents[v]
        return (intent is not None, -len(conflicts(v)),
                intent["slack_min"] if intent else 0, v)
    source = min(active, key=risk)
    def near(v):
        return min(case.km[i][j] for i in routes[source] for j in routes[v])
    rivals = sorted(conflicts(source), key=risk)
    neighbors = sorted((v for v in active if v != source and v not in rivals),
                       key=lambda v:(near(v), -case.soc(v), v))
    local = [source] + (rivals[:1] + neighbors + rivals[1:])[:case.cfg["max_local_vehicles"]-1]
    return source, local, rivals

def matched_routes(case, routes, local, source, blocked):
    best = None
    # 只放开一个跨车订单，考察转出和接收双方的兼容性与行驶增量。
    for task in routes[source]:
        reduced = [i for i in routes[source] if i != task]
        donor = case.options(source, reduced, blocked)
        if not donor:
            continue
        for dest in local:
            if dest == source:
                continue
            for _, extended in case.insertions(routes[dest], task):
                receiver = case.options(dest, extended, blocked)
                if not receiver:
                    continue
                pair_choice = next(((a,b) for a,b in product(donor,receiver)
                                    if not occupied(a) & occupied(b)), None)
                if pair_choice is None:
                    continue
                delta = (donor[0]["drive_min"] + receiver[0]["drive_min"]
                         - case.route(routes[source])["drive_min"] - case.route(routes[dest])["drive_min"])
                key = (delta, task, dest, tuple(extended))
                if best is None or key < best[0]:
                    best = (key,task,dest,donor,receiver,pair_choice)
    return best

def generate(case, baseline):
    routes = {v:r for v,r in enumerate(baseline["routes"],1) if r}
    intents = {v:baseline["preferred"][str(v)] for v in routes}
    source, local, rivals = select_vehicles(case, routes, intents)
    outside = {v:p for v,p in intents.items() if v not in local}
    blocked = set()
    outside_errors = []
    for v,p in outside.items():
        if p is None:
            outside_errors.append(f"V{v} has no individually feasible base plan")
        elif occupied(p) & blocked:
            outside_errors.append(f"V{v} conflicts with an earlier fixed booking")
        blocked |= occupied(p)
    keep = {v:case.options(v,routes[v],blocked) for v in local}
    move = matched_routes(case, routes, local, source, blocked)
    chosen = {v:[] for v in local}
    def add(v, row, action, task=None):
        options = chosen[v]
        if row is None or len(options) >= case.cfg["max_options_per_vehicle"]:
            return
        key = (row["route"],row["slots"])
        if any((p["route"],p["slots"]) == key for p in options):
            return
        options.append(dict(row, id=f"V{v}-{len(options)+1}",action=action,move_order=task))

    for v in local:
        if keep[v]:
            add(v,keep[v][0],"keep")
    if move:
        _,task,dest,donor,receiver,witness = move
        add(source,witness[0],"send",task)
        add(dest,witness[1],"receive",task)
    for v in local:
        if keep[v]:
            add(v,keep[v][-1],"keep")
        for p in keep[v]:
            add(v,p,"keep")
    if move:
        for v,options,action in [(source,donor,"send"),(dest,receiver,"receive")]:
            for p in options:
                add(v,p,action,task)
    rows = [p for v in local for p in chosen[v]]
    fixed_count = joint_count = 0
    witness = None
    for combo in product(*(chosen[v] for v in local)):
        jobs = [i for p in combo for i in p["route"]] + [i for v in outside for i in routes[v]]
        if sorted(jobs) != list(range(1,len(case.nodes))) or outside_errors:
            continue
        if any(occupied(a) & occupied(b) for a,b in combinations(combo,2)):
            continue
        joint_count += 1
        if all(p["action"] == "keep" for p in combo):
            fixed_count += 1
        if witness is None:
            witness = [p["id"] for p in combo]
    edges = [dict(a=a["id"], b=b["id"], same_slots=sorted(occupied(a)&occupied(b)))
             for a,b in combinations(rows,2) if a["vehicle"] != b["vehicle"] and occupied(a)&occupied(b)]
    return dict(source=source,local=local,original_rivals=rivals,fixed_vehicles=outside,
                fixed_slots=sorted(blocked),fixed_errors=outside_errors,move_order=move[1] if move else None,
                receiver=move[2] if move else None, candidates=rows,conflicts=edges,
                fixed_feasible_count=fixed_count,joint_feasible_count=joint_count,
                joint_witness=witness)

