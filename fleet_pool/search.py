"""Generate and freeze a witnessed route/charging pool from complete ALNS solutions."""
from collections import Counter
from functools import lru_cache
from itertools import product
import math
import random


def key(row):
    return row["vehicle"], tuple(row["route"]), tuple(map(tuple, row["slots"]))


def compatible(plan):
    orders = [i for _, route, _ in plan for i in route]
    slots = [t for _, _, blocks in plan for t in blocks]
    return sorted(orders) == list(range(1, 26)) and len(slots) == len(set(slots))


def old_plans(pool):
    fixed = [key(r) for r in pool["fixed_vehicles"].values()]
    groups = [[key(r) for r in pool["candidates"] if r["vehicle"] == v] for v in pool["local"]]
    plans = [tuple(sorted(fixed + list(p))) for p in product(*groups) if compatible(fixed + list(p))]
    assert len(plans) == pool["joint_feasible_count"] and plans
    return plans


def search(case, start_routes, seed, iterations, adaptive=True):
    rng = random.Random(seed)
    vehicles = len(start_routes)
    @lru_cache(maxsize=None)
    def route_eval(route):
        r = case.route(route)
        return r["time_load_ok"], r["drive_min"]

    @lru_cache(maxsize=None)
    def slots(v, route):
        return tuple(tuple(map(tuple, opt["slots"])) for opt in case.options(v+1, route))

    def assign(routes):
        choices = [list(slots(v, r)) for v,r in enumerate(routes)]
        if not all(choices):
            return None
        for options in choices:
            rng.shuffle(options)
        order = sorted(range(vehicles), key=lambda v:len(choices[v]))
        result = [None]*vehicles
        def match(k, occupied):
            if k == vehicles:
                return tuple(result)
            v = order[k]
            for block in choices[v]:
                if occupied.isdisjoint(block):
                    result[v] = (v+1, routes[v], block)
                    solved = match(k+1, occupied.union(block))
                    if solved is not None:
                        return solved
            return None
        return match(0, set())

    def destroy(routes, mode, count):
        orders = [i for r in routes for i in r]
        if mode == 0:
            return rng.sample(orders, count)
        if mode == 1:
            pivot = rng.choice(orders)
            def related(i):
                return (case.travel[pivot][i] + .12*abs(case.nodes[pivot]["ready"]-case.nodes[i]["ready"])
                        + rng.uniform(0,14))
            return sorted(orders,key=related)[:count]
        savings = []
        for r in routes:
            path = (0,)+r+(0,)
            for a,i,b in zip(path,path[1:],path[2:]):
                savings.append((case.travel[a][i]+case.travel[i][b]-case.travel[a][b]+rng.uniform(0,20),i))
        return [i for _,i in sorted(savings,reverse=True)[:count]]

    def repair(partial, removed, regret):
        todo = list(removed)
        rng.shuffle(todo)
        while todo:
            must_fill = partial.count(()) == len(todo)
            ranked = []
            for i in (todo if regret else todo[:1]):
                ins = []
                for v,r in enumerate(partial):
                    if must_fill and r:
                        continue
                    for pos in range(len(r)+1):
                        new = r[:pos]+(i,)+r[pos:]
                        ok, length = route_eval(new)
                        if ok and slots(v,new):
                            ins.append((length-route_eval(r)[1]+rng.uniform(0,12),v,new))
                if not ins:
                    return None
                ins.sort()
                delta = ins[1][0]-ins[0][0] if len(ins)>1 else 1e5
                ranked.append((delta,i,ins[0]))
            _,i,(_,v,new) = max(ranked)
            partial[v] = new
            todo.remove(i)
        return tuple(partial) if all(partial) else None

    initial = tuple(map(tuple,start_routes))
    initial_plan = assign(initial)
    if initial_plan is None:
        raise ValueError("Frozen initial routing cannot be charged under this configuration")
    def cost(routes):
        return sum(route_eval(r)[1] for r in routes)
    current = best = initial
    current_cost = best_cost = cost(initial)
    archive = {initial_plan:current_cost}
    weights = [[1.0]*3,[1.0]*2]
    records = []
    accepted = valid = 0
    for t in range(iterations):
        if t % 50 == 0:
            uses = [[0]*3,[0]*2]
            rewards = [[0.0]*3,[0.0]*2]
        if t and t % 200 == 0:
            current = best if (t//200)%2 else initial
            current_cost = cost(current)
        d,r = [rng.choices(range(len(w)),weights=w)[0] for w in weights]
        removed = destroy(current,d,rng.randint(3,9))
        new = repair([tuple(i for i in route if i not in removed) for route in current],removed,r)
        plan = assign(new) if new is not None else None
        reward = 0.0
        if plan is not None:
            assert compatible(plan)
            valid += 1
            value = cost(new)
            novel = plan not in archive
            archive[plan] = value
            temp = 14*(.10**((t%200)/199))
            if value <= current_cost or rng.random()<math.exp((current_cost-value)/temp):
                accepted += 1
                reward = 3 if value<current_cost-1e-9 else (1 if novel else .25)
                current,current_cost = new,value
                if value<best_cost-1e-9:
                    best,best_cost,reward = current,value,8
        for axis,index in enumerate((d,r)):
            uses[axis][index] += 1
            rewards[axis][index] += reward
        if (t+1)%50 == 0:
            if adaptive:
                for axis,w in enumerate(weights):
                    for i in range(len(w)):
                        if uses[axis][i]:
                            w[i] = .75*w[i]+.25*max(.1,rewards[axis][i]/uses[axis][i])
            records.append(dict(iteration=t+1,uses=uses,rewards=rewards,weights=[x[:] for x in weights],
                                best_min=best_cost,accepted=accepted,feasible_proposals=valid))
    return archive, dict(seed=seed,adaptive=adaptive,iterations=iterations,initial_min=cost(initial),
                         best_min=best_cost,complete_plans=len(archive),
                         unique_vehicle_routes=len({(v,r) for p in archive for v,r,_ in p}),segments=records)


def select(legacy, archive, target=100):
    """Every new variable enters with an entire jointly feasible witness."""
    chosen = set()
    witnesses = []
    universe = sorted({k for p in [*legacy,*archive] for k in p})
    order_masks = {k:sum(1<<i for i in k[1]) for k in universe}
    slot_sets = {k:set(k[2]) for k in universe}
    degree = Counter()
    cap = 2*math.ceil(target/len(legacy[0]))
    def add(p):
        witnesses.append(p)
        for x in p:
            if x in chosen:
                continue
            chosen.add(x)
            for k in universe:
                if x!=k and (x[0]==k[0] or order_masks[x]&order_masks[k] or not slot_sets[x].isdisjoint(slot_sets[k])):
                    degree[k]+=1
    for p in legacy:
        add(p)
    add(min(archive,key=lambda p:(archive[p],p)))
    ordered = sorted(archive, key=lambda p:(archive[p],p))
    while len(chosen)<target:
        routes = {(v,r) for v,r,_ in chosen}
        seqs = {r for _,r in routes}
        groups = Counter(v for v,_,_ in chosen)
        best_score = best_plan = None
        for p in ordered:
            new = [k for k in p if k not in chosen]
            if not new or len(new)+len(chosen)>target or any(groups[v]>=cap for v,_,_ in new):
                continue
            fresh = sum((v,r) not in routes for v,r,_ in new)
            seq = sum(r not in seqs for _,r,_ in new)
            # Within one complete feasible plan no two newly added columns conflict.
            gain = sum(degree[k] for k in new)/len(new)
            score = (seq/len(new),fresh/len(new),gain,-sum(groups[v] for v,_,_ in new)/len(new),
                     -archive[p],len(new))
            if best_score is None or score>best_score:
                best_score,best_plan=score,p
        if best_plan is None:
            raise RuntimeError(f"Only {len(chosen)} witnessed alternatives fitted; increase search budget")
        add(best_plan)
    return sorted(chosen),witnesses
