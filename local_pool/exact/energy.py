"""建立参考模型；qubo_energy 与 ising_energy 只接收系数和状态。"""
from collections import Counter
from decimal import Decimal
from itertools import combinations, pairwise

ZERO = Decimal(0)


def build_model(pool, travel, customer_ids, mode):
    rows = pool["candidates"]
    n = len(rows)
    outside = list(pool["fixed_vehicles"].values())
    booked = Counter(tuple(slot) for p in outside if p for slot in p["slots"])
    delivered = Counter(i for p in outside if p for i in p["route"])
    groups = {v:tuple(i for i,p in enumerate(rows) if p["vehicle"]==v) for v in pool["local"]}

    def cost(row):
        return sum((travel[i][j] for i,j in pairwise([0,*row["route"],0])),ZERO)

    raw_costs = [cost(row) for row in rows]
    adjusted = raw_costs.copy()
    fixed_cost = sum((cost(p) for p in outside if p),ZERO)
    lower = fixed_cost
    spread = ZERO
    for group in groups.values():
        if group:
            values = [raw_costs[i] for i in group]
            lower += min(values)
            spread += max(values)-min(values)
            for i in group:
                adjusted[i] -= min(values)
    penalty = spread + 1  # 任何可行解 ≤ lower + spread；任何违规状态 ≥ lower + penalty
    linear = adjusted.copy()
    pairs = Counter()
    constant = lower
    if any(p is None for p in outside) or any(v>1 for v in booked.values()):
        constant += penalty  # 固定部分无法执行，所有状态永久违规
    constraints = {(idx,1) for idx in groups.values()}
    for client in customer_ids:
        idx = tuple(i for i,p in enumerate(rows) if client in p["route"])
        constraints.add((idx,1-delivered[client]))
    for idx,target in sorted(constraints):
        # P * (sum x - target)^2，空组 target=1 的常数罚也保留
        constant += penalty * target**2
        for i in idx:
            linear[i] += penalty*(1-2*target)
        for i,j in combinations(idx,2):
            pairs[i,j] += 2*penalty
    slot_sets = [{tuple(b) for b in p["slots"]} for p in rows]
    for i,row in enumerate(rows):
        if slot_sets[i].intersection(booked) or (mode=="fixed" and row["action"] != "keep"):
            linear[i] += penalty
    for i,j in combinations(range(n),2):
        if rows[i]["vehicle"] != rows[j]["vehicle"] and slot_sets[i] & slot_sets[j]:
            pairs[i,j] += penalty  # 一对冲突跨车候选仅罚一次
    q = [[ZERO]*n for _ in range(n)]
    for i,value in enumerate(linear):
        q[i][i] = value
    for (i,j),value in pairs.items():
        q[i][j] = value
    h = [v/2 for v in linear]
    couplers = [[ZERO]*n for _ in range(n)]
    offset = constant + sum(h,ZERO)
    for (i,j),value in pairs.items():
        couplers[i][j] = value/4
        h[i] += value/4
        h[j] += value/4
        offset += value/4
    return dict(variable_ids=[p["id"] for p in rows],mode=mode,penalty=penalty,
                outside_cost=fixed_cost,baseline=lower,adjusted_cost=adjusted,spread=spread,
                qubo_constant=constant,Q=q,ising_offset=offset,h=h,J=couplers,
                convention="Q and J upper triangle; diagonal of Q linear; s=2*x-1; bitstring left to right in variable_ids order",
                coefficient_units="decimal minutes, unquantized; exact relative to serialized arc costs")


def qubo_energy(bits,q,constant):
    chosen = [i for i,bit in enumerate(bits) if bit]
    return constant + sum((q[i][i] for i in chosen),ZERO) + sum((q[i][j] for i,j in combinations(chosen,2)),ZERO)


def ising_energy(spins,h,jmat,offset):
    energy = offset + sum((v*s for v,s in zip(h,spins)),ZERO)
    return energy + sum((jmat[i][j]*spins[i]*spins[j] for i,j in combinations(range(len(spins)),2)),ZERO)

