"""业务侧只使用客户坐标、路线时序、电量、车辆分配和预约；不用 QUBO 系数。"""
from collections import Counter
from decimal import Decimal
from itertools import pairwise
from math import hypot, isclose


def route_minutes(case, plan):
    """从原始坐标逐段复算，并交叉核验发车、时间窗、载重、电量和桩时段。"""
    cfg = case.cfg
    route = plan["route"]
    vehicle = plan["vehicle"]
    slots = [tuple(b) for b in plan["slots"]]
    depot = case.nodes[0]
    step = cfg["slot_minutes"]
    initial = case.soc(vehicle) * cfg["battery_kwh"]
    depart = depot["ready"] * case.unit
    if slots:
        plug, first = slots[0]
        end = first + len(slots)
        if (not 1 <= plug <= cfg["plugs"] or first < 0 or plan["plug"] != plug
                or slots != [(plug,i) for i in range(first,end)]):
            raise ValueError("无效或不连续的占桩格")
        begin_time = cfg["charge_window_start"] + first * step
        end_time = cfg["charge_window_start"] + end * step
        if (end_time > cfg["charge_window_end"] or
                (begin_time, end_time) != (plan["charge_from"], plan["charge_to"])):
            raise ValueError("充电时间与格号不符")
        depart = max(depart, end_time)
    elif any(plan[k] is not None for k in ("plug","charge_from","charge_to")):
        raise ValueError("空预约信息不一致")
    if len(set(route)) != len(route) or any(not 1 <= i < len(case.nodes) for i in route):
        raise ValueError("路线中有非法或重复客户")
    if sum(case.nodes[i]["demand"] for i in route) > case.capacity:
        raise ValueError("超载路线进入了冻结池")
    time = depart
    battery = min(cfg["battery_kwh"], initial + len(slots)*step/60*cfg["plug_kw"]*cfg["charge_efficiency"])
    minutes = Decimal(0)
    for i,j in pairwise([0,*route,0]):
        a,b = case.nodes[i],case.nodes[j]
        km = hypot(a["x"]-b["x"], a["y"]-b["y"]) * cfg["km_per_coordinate_unit"]
        leg = km * 60 / cfg["speed_kmh"]
        minutes += Decimal(str(leg))
        battery -= km * cfg["kwh_per_km"]
        start = max(time+leg,b["ready"]*case.unit)
        if start > b["due"]*case.unit + 1e-8:
            raise ValueError("违反客户或返场时窗")
        time = start + b["service"]*case.unit
    if battery < cfg["reserve_kwh"]-1e-8:
        raise ValueError("违反返场最低电量")
    for actual,key in [(minutes,"drive_min"),(depart,"depart_min"),(time,"return_min"),(battery,"return_kwh")]:
        if not isclose(float(actual),plan[key],rel_tol=0,abs_tol=1e-8):
            raise ValueError(f"路线重算与冻结字段 {key} 不一致")
    return minutes


class BusinessChecker:
    def __init__(self, case, pool, base):
        self.plans = pool["candidates"]
        self.outside = list(pool["fixed_vehicles"].values())
        self.customers = Counter(range(1,len(case.nodes)))
        self.vehicles = Counter(v for v,r in enumerate(base["routes"],1) if r)
        self.assigned = {v:set(r) for v,r in enumerate(base["routes"],1)}
        self.costs = [route_minutes(case,p) for p in self.plans]
        self.outside_cost = sum((route_minutes(case,p) for p in self.outside if p is not None),Decimal(0))

    def check(self,bits):
        local = [p for b,p in zip(bits,self.plans) if b]
        plans = self.outside + local
        if any(p is None for p in plans):
            return None
        if Counter(p["vehicle"] for p in plans) != self.vehicles:
            return None
        if Counter(i for p in plans for i in p["route"]) != self.customers:
            return None
        booked = [tuple(slot) for p in plans for slot in p["slots"]]
        if len(set(booked)) != len(booked):
            return None
        fixed = all(set(p["route"]) == self.assigned[p["vehicle"]] for p in local)
        total = self.outside_cost + sum(cost for cost,b in zip(self.costs,bits) if b)
        return total, fixed

