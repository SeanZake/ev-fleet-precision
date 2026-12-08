"""Solomon 实例、配送路线和充电状态的物理/时间核验。"""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EPS = 1e-8
SOURCE = "https://www.sintef.no/globalassets/project/top/vrptw/solomon/solomon-100.zip"
HASHES = {
    "C101": "a6da75152d182d60ecd2c6f854296f5be452f92282d096adebcf5d99a7f16516",
    "R101": "3f3655182bc0fe44ce5de65fdcd2ee2f9c7fb9ed055f923635151d9d6f76d3ed",
    "RC101": "ef6893ffd9746ad96de8e4da6e64e2c4ba6e08a1c7eb9457276a9f1caf01ca12",
}

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def csv_out(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Case:
    def __init__(self, name, cfg):
        self.name, self.cfg = name, cfg
        self.raw = ROOT / "data" / (name + ".txt")
        self.sha = digest(self.raw)
        if self.sha != HASHES[name]:
            raise ValueError(f"{name} 原始文件校验失败")
        self.nodes = []
        header = ["id", "x", "y", "demand", "ready", "due", "service"]
        for line in self.raw.read_text(encoding="ascii").splitlines():
            fields = line.split()
            if not fields or not fields[0].isdigit():
                continue
            if len(fields) == 2:
                self.limit, self.capacity = map(int, fields)
            elif len(fields) == 7 and int(fields[0]) <= cfg["customers"]:
                self.nodes.append(dict(zip(header, map(int, fields))))
        if [n["id"] for n in self.nodes] != list(range(cfg["customers"] + 1)):
            raise ValueError("客户编号缺失或顺序异常")
        self.km = [[math.hypot(a["x"] - b["x"], a["y"] - b["y"]) * cfg["km_per_coordinate_unit"]
                    for b in self.nodes] for a in self.nodes]
        self.travel = [[v * 60 / cfg["speed_kmh"] for v in row] for row in self.km]
        self.unit = cfg["minutes_per_time_unit"]

    def route(self, orders, depart=0):
        """时间窗以开始服务时刻为准，末端还须在仓库关闭前返回。"""
        depot = self.nodes[0]
        t = max(depart, depot["ready"] * self.unit)
        start = t
        previous = 0
        distance = waiting = 0.0
        load = sum(self.nodes[i]["demand"] for i in orders)
        slack = float("inf")
        trace = []
        for i in orders:
            node = self.nodes[i]
            distance += self.km[previous][i]
            arrival = t + self.travel[previous][i]
            service_start = max(arrival, node["ready"] * self.unit)
            waiting += service_start - arrival
            t = service_start + node["service"] * self.unit
            slack = min(slack, node["due"] * self.unit - service_start)
            trace.append(dict(customer=i, arrival=arrival, start=service_start, end=t,
                              km_so_far=distance, load_after=load-node["demand"]))
            load -= node["demand"]
            previous = i
        distance += self.km[previous][0]
        end = t + self.travel[previous][0]
        slack = min(slack, depot["due"] * self.unit - end)
        total_load = sum(self.nodes[i]["demand"] for i in orders)
        return dict(route=list(orders), depart_min=start, return_min=end, km=distance,
                    drive_min=distance*60/self.cfg["speed_kmh"], demand=total_load,
                    wait_min=waiting, slack_min=slack, time_load_ok=(slack >= -EPS and total_load <= self.capacity),
                    visits=trace)

    def insertions(self, route, task):
        for pos in range(len(route) + 1):
            new = route[:pos] + [task] + route[pos:]
            trip = self.route(new)
            if trip["time_load_ok"]:
                yield trip["drive_min"], new

    def soc(self, vehicle):
        special = self.cfg["initial_soc_by_vehicle"]
        return special[vehicle-1] if vehicle <= len(special) else self.cfg["other_initial_soc"]

    def options(self, vehicle, route, occupied=frozenset()):
        """每个候选取达到返场余量所需的最少连续整时段；充满后限幅。"""
        c = self.cfg
        initial = self.soc(vehicle) * c["battery_kwh"]
        use = self.route(route)["km"] * c["kwh_per_km"]
        step = c["slot_minutes"]
        gain = c["plug_kw"] * c["charge_efficiency"] * step / 60
        need = max(0, math.ceil((use + c["reserve_kwh"] - initial - EPS) / gain))
        if use + c["reserve_kwh"] > c["battery_kwh"] + EPS:
            return []
        slots = (c["charge_window_end"] - c["charge_window_start"]) // step
        starts = ((p, s) for s in range(slots - need + 1) for p in range(1, c["plugs"] + 1)) if need else [(0, 0)]
        rows = []
        for plug, s in starts:
            blocks = [(plug, i) for i in range(s, s + need)]
            if any(b in occupied for b in blocks):
                continue
            begin = c["charge_window_start"] + s * step
            end = begin + need * step
            trip = self.route(route, end if need else 0)
            energy = min(c["battery_kwh"], initial + need * gain)
            if not trip["time_load_ok"] or energy - use < c["reserve_kwh"] - EPS:
                continue
            for visit in trip["visits"]:
                visit["soc_kwh"] = energy - c["kwh_per_km"] * visit["km_so_far"]
            trip.update(vehicle=vehicle, plug=plug or None, slots=[list(b) for b in blocks],
                        charge_from=begin if need else None, charge_to=end if need else None,
                        initial_kwh=initial, charged_kwh=energy-initial, depart_kwh=energy,
                        use_kwh=use, return_kwh=energy-use)
            rows.append(trip)
        return rows

def occupied(row):
    return {tuple(b) for b in row["slots"]} if row else set()

def teacher_routes(case):
    routes = []
    order = sorted(range(1, len(case.nodes)), key=lambda i: (case.nodes[i]["due"], i))
    for i in order:
        feasible = []
        for k, route in enumerate(routes):
            before = case.route(route)["drive_min"]
            for cost, new in case.insertions(route, i):
                feasible.append((cost-before, k, new))
        if feasible:
            _, k, routes_k = min(feasible)
            routes[k] = routes_k
        else:
            if len(routes) >= case.limit or not case.route([i])["time_load_ok"]:
                raise ValueError("启发式伪标签无法构造合法路线")
            routes.append([i])
    return routes, order

