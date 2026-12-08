"""原无人机方案的两层加权 GCN，改为配送特征和可行插入解码。"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv
from routing import teacher_routes

FEATURES = ["to_depot", "from_depot", "mean_arc", "min_arc", "max_arc", "std_arc",
            "neighbor_density", "service", "x", "y", "demand", "ready", "due", "window_width"]

def graph(case):
    travel = np.asarray(case.travel)
    arcs = travel[1:, 1:]
    cut = np.percentile(arcs[arcs > 0], 30)
    scale = arcs.std() + 1e-8
    xs, edges, weights = [], [], []
    k = min(case.cfg["neighbors"], len(arcs)-1)
    for i, n in enumerate(case.nodes[1:]):
        distances = np.delete(arcs[i], i)
        xs.append([travel[i+1, 0], travel[0, i+1], distances.mean(), distances.min(),
                   distances.max(), distances.std(), (distances < cut).mean(), n["service"],
                   n["x"], n["y"], n["demand"], n["ready"], n["due"], n["due"]-n["ready"]])
        ranking = sorted((j for j in range(len(arcs)) if j != i), key=lambda j:(arcs[i,j],j))
        for j in ranking[:k]:
            edges.append([j, i])  # 汇聚本节点 K 个近邻的消息
            weights.append(np.exp(-arcs[i,j] / scale))
    xs = np.asarray(xs, dtype=np.float32)
    xs = (xs-xs.min(axis=0))/(np.ptp(xs,axis=0)+1e-8)
    return (torch.tensor(xs), torch.tensor(edges,dtype=torch.long).T.contiguous(),
            torch.tensor(weights,dtype=torch.float32))

class DeliverySchedulerGNN(nn.Module):
    def __init__(self, in_dim, hidden, vehicles):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.classifier = nn.Linear(hidden, vehicles)

    def forward(self, x, edges, weights):
        h = F.relu(self.conv1(x, edges, weights))
        h = F.relu(self.conv2(h, edges, weights))
        return self.classifier(h)

def fit_and_decode(case):
    c = case.cfg
    torch.manual_seed(c["seed"])
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    teacher, order = teacher_routes(case)
    labels = [0]*(len(case.nodes)-1)
    for k, route in enumerate(teacher):
        for i in route:
            labels[i-1] = k
    y = torch.tensor(labels)
    inp = graph(case)
    model = DeliverySchedulerGNN(len(FEATURES), c["hidden"], len(teacher))
    opt = torch.optim.Adam(model.parameters(), lr=c["learning_rate"])
    demand = torch.tensor([n["demand"] for n in case.nodes[1:]], dtype=torch.float32)
    demand /= demand.sum()
    target_load = demand @ F.one_hot(y, len(teacher)).float()
    for _ in range(c["epochs"]):
        logits = model(*inp)
        predicted_load = demand @ logits.softmax(dim=1)
        loss = F.cross_entropy(logits, y) + c["balance_weight"] * F.mse_loss(predicted_load, target_load)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        prob = model(*inp).softmax(dim=1).numpy()
    routes = [[] for _ in teacher]
    fallback = False
    for i in order:
        ranks = np.argsort(-prob[i-1], kind="stable")
        for k in ranks:
            choices = list(case.insertions(routes[k], i))
            if choices:
                _, routes[k] = min(choices)
                break
        else:
            # 某个贪心前缀堵死全部车辆时，从已知可行的伪标签整体恢复，并披露。
            fallback = True
            routes = teacher
            break
    pred = prob.argmax(axis=1)
    final_labels = {i: k for k, route in enumerate(routes) for i in route}
    return model, dict(routes=routes, teacher_routes=teacher, features=FEATURES,
                        probabilities=prob.tolist(), raw_vehicle=(pred+1).tolist(),
                        teacher_vehicle=(y+1).tolist(), teacher_fit=float((pred == labels).mean()),
                        decoding_changes=sum(int(pred[i-1]) != k for i,k in final_labels.items()),
                        teacher_fallback=fallback)

