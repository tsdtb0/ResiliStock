"""每周采购决策。求解器按百分之一货币单位或百分之一成本点计价。"""
from dataclasses import dataclass
import warnings
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class RetailRules:
    pack: np.ndarray
    display_min: np.ndarray
    display_max: np.ndarray
    storage: np.ndarray
    priority: np.ndarray
    pallet: np.ndarray
    enforce_pack: bool


@dataclass
class Market:
    names: list
    abc: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    cost: np.ndarray
    unit: np.ndarray
    hold: np.ndarray
    loss: np.ndarray
    lead: np.ndarray
    prob: np.ndarray
    capacity: np.ndarray
    normal_spend: float
    z: np.ndarray
    retail: RetailRules | None = None

    def overnight(self, closing):
        """最后一维为商品，返回各商品每夜费用，单位与采购求解一致。"""
        if self.retail is None:
            return closing * self.hold
        return np.maximum(0, closing - self.retail.display_max) * self.retail.storage * 100


def market(sku, cfg):
    suppliers = [cfg["suppliers"][k] for k in "ABC"]
    get = lambda k: np.array([s[k] for s in suppliers])
    c = sku.cost_pence.to_numpy()
    mu = sku["mean"].to_numpy()
    cost = np.rint(c[:, None] * get("factor")).astype(int)
    penalty = np.maximum(0, sku.reference_price.to_numpy() * 100 - c) * cfg["loss_factor"]
    return Market(list(sku.index), sku.abc.to_numpy(), mu, sku.sd.to_numpy(), c, cost,
                  c * cfg["holding_rate"] / 365, penalty, get("lead"), get("on_time"),
                  np.ceil(7 * mu.sum() * get("capacity_share")).astype(int), 7 * (c @ mu),
                  sku.abc.map({"A": 1.65, "B": 1.28, "C": .84}).to_numpy())


def delays(rng, probability, shape):
    on_time = rng.random(shape) < probability
    return np.where(on_time, 0, rng.integers(1, 8, size=shape))


def greedy(mode, m, position, fc, budget, caps, lead):
    """P1 固定目标按覆盖天数排序，P2 先排 ABC 再排覆盖天数。"""
    if mode == "P1":
        target = np.ceil(m.mu * (m.lead[0] + 7))
        ranking = np.argsort(position / np.maximum(m.mu, 1e-8), kind="stable")
    else:
        regular = next((i for i in range(3) if caps[i]), 0)
        cover = lead[regular] + 7
        target = np.ceil(cover * fc + m.z * m.sd * np.sqrt(cover))
        ranking = np.lexsort((position / np.maximum(fc, 1e-8), m.abc))
    room = caps.copy()
    q = np.zeros((len(position), 3), dtype=int)
    for i in ranking:
        need = max(0, int(target[i] - position[i]))
        pack = m.retail.pack[i] if m.retail and m.retail.enforce_pack else 1
        need = (need + pack - 1) // pack * pack
        for s in range(3):
            qty = min(need, room[s], budget // m.unit[i, s]) // pack * pack
            q[i, s] = qty
            room[s] -= qty
            budget -= qty * m.unit[i, s]
            need -= qty
    return q


def candidates(m, stock, incoming, fc, caps, lead, split_bc=False):
    """每个 SKU 允许空单、不同批量、不同货源或慢快组合。"""
    n = len(stock)
    pos = stock + incoming.sum(axis=0)
    protection = lead[0] + 7
    target = np.ceil(fc * protection + m.z * m.sd * np.sqrt(protection))
    gap = np.maximum(0, target.astype(int) - pos)
    # C 可以弥补低价供货抵达前的缺口，即使库存位置看似充足
    bridge = np.maximum(0, np.ceil(fc * lead[0]).astype(int)
                        - stock - incoming[:lead[0]].sum(axis=0))
    opt = [np.zeros((n, 3), dtype=int)]
    for k in range(3):
        size = gap if k < 2 else np.maximum(bridge, np.minimum(gap, np.ceil(fc * 7).astype(int)))
        for frac in (.25, .5, 1.0):
            choice = np.zeros((n, 3), dtype=int)
            choice[:, k] = np.ceil(size * frac).astype(int)
            opt.append(choice)
    for fast in (1, 2):
        q = np.zeros((n, 3), dtype=int)
        q[:, fast] = np.minimum(gap, np.maximum(bridge, (gap + 3) // 4))
        q[:, 0] = gap - q[:, fast]
        opt.append(q)
    if split_bc:
        # 探索性实验，保留原集合，另加 B 正常采购与 C 少量加急并用的选项
        short = np.maximum(0, np.ceil(fc * lead[1]).astype(int)
                           - stock - incoming[:lead[1]].sum(axis=0))
        for frac in (.25, .5, 1.0):
            total = np.ceil(gap * frac).astype(int)
            q = np.zeros((n, 3), dtype=int)
            q[:, 2] = np.minimum(short, total)
            q[:, 1] = total - q[:, 2]
            opt.append(q)
    choices = np.stack(opt, axis=1)
    if m.retail and m.retail.enforce_pack:
        # 在估值和求解前按每条供货线生成整批候选。容量尾数不能拼单。
        pack = m.retail.pack[:, None, None]
        lots = (choices + pack - 1) // pack
        # 拆单的快单优先占用整批，慢单补余量，避免不足一批的缺口被放大到两批。
        total = (choices.sum(axis=2) + pack[:, :, 0] - 1) // pack[:, :, 0]
        lots = np.minimum(lots, caps // pack)
        for k in (2, 1, 0):
            lots[:, :, k] = np.minimum(lots[:, :, k], total)
            total -= lots[:, :, k]
        return lots * pack
    return np.minimum(choices, caps)


def evaluate(options, m, stock, incoming, history, fc, lead, rng, draws,
             target=.9, penalty=0.0, a_penalty=0.0, *, priority=False, case_priority=False):
    """独立的 28 天前瞻抽样。每个方案共享需求、交期样本。"""
    n, k, _ = options.shape
    horizon = 28
    tail = history[-56:]
    starts = rng.integers(0, len(tail) - 6, size=(draws, 4))
    idx = (starts[:, :, None] + np.arange(7)).reshape(draws, horizon)
    base = tail.mean(axis=0)
    scale = np.divide(fc, base, out=np.ones_like(fc), where=base > 0)
    demand = tail[idx] * scale
    demand[:, :, base == 0] = fc[base == 0]
    eta = lead + delays(rng, m.prob, (draws, 3))
    # 当天到货已加进 stock，因此 incoming[0] 为零
    # 从累计净流量的历史最小值推算丢失销售，缺货不结转。
    net = stock + np.cumsum(incoming[None, :horizon, :] - demand, axis=1)
    received = np.arange(horizon)[None, :, None] >= eta[:, None, :]
    cum_q = (received.reshape(-1, 3).astype(float) @ options.reshape(-1, 3).T)
    net = net[:, :, :, None] + cum_q.reshape(draws, horizon, n, k)
    lost = np.maximum(0, -np.minimum.accumulate(net, axis=1))
    if m.retail:
        holding = m.overnight((net + lost).swapaxes(-1, -2)).sum(axis=1).mean(axis=0).T
    else:
        holding = (net + lost).sum(axis=1).mean(axis=0) * m.hold[:, None]
    shortage = lost[:, -1].mean(axis=0) * m.loss[:, None]
    premium = (options * (m.unit - m.cost[:, None])[:, None, :]).sum(axis=2)
    # 仅在选单时加入超出允许缺货量的影子价格（英镑/件）。
    if penalty or a_penalty or priority:
        allowed = (1 - target) * demand.sum(axis=1)[:, :, None]
        excess = np.maximum(0, lost[:, -1] - allowed)
        # 每个 SKU 单独计算超额缺货。A 类的附加项与全品类项共享目标。
        rate = penalty + a_penalty * (m.abc == "A")[:, None] if a_penalty else penalty
        slack = excess.mean(axis=0)
        shortage += 100 * rate * slack
        if priority:
            protected = m.retail.priority if case_priority else m.abc == "A"
            return holding + shortage + premium, slack * protected[:, None]
    return holding + shortage + premium


def solve(options, scores, unit, budget, caps, backend="scipy", gap=.002, *, priority=None):
    """求解每个 SKU 恰选一项的 0-1 规划。返回方案索引与周内金额。"""
    n, k, _ = options.shape
    spend = (options * unit[:, None, :]).sum(axis=2)
    if budget == 0 or not np.any(options):
        return np.zeros(n, dtype=int), spend
    # 第一阶段只比较受保护商品的预计超额缺货件数，预算不足时也有空单可行解。
    if priority is not None:
        first, _ = solve(options, priority, unit, budget, caps, backend, gap=0.)
        limit = priority[np.arange(n), first].sum()
    # 高成本但能减少目标缺口的候选必须保留。
    mask = np.zeros((n, k), dtype=bool)
    mask[:, 0] = True
    for i in range(n):
        seen = {tuple(options[i, 0])}
        for j in range(1, k):
            entry = tuple(options[i, j])
            helps = priority is not None and priority[i, j] < priority[i, 0] - 1e-8
            if (entry in seen or spend[i, j] > budget
                    or (not helps and scores[i, j] >= scores[i, 0] - 1e-8)):
                continue
            seen.add(entry)
            mask[i, j] = True
    owner, col = np.where(mask)
    groups = np.arange(n)[:, None] == owner[None, :]
    money = spend[owner, col]
    resources = np.vstack([money, options[owner, col].T])
    limits = np.r_[budget, caps]
    if priority is not None:
        resources = np.vstack((resources, priority[owner, col]))
        limits = np.r_[limits, limit + 1e-7]
    # 最小化相对不下单的成本增量
    objective = scores[owner, col] - scores[owner, 0]
    if backend == "scipy":
        def run_milp(**settings):
            return milp(objective, integrality=1, bounds=Bounds(0, 1), constraints=[
                LinearConstraint(groups.astype(float), 1, 1),
                LinearConstraint(resources, -np.inf, limits)
            ], options={"mip_rel_gap": gap, **settings})

        res = run_milp()
        if not res.success and res.status == 2 and priority is not None:
            # 浮点服务上限很紧时，预求解可能误报不可行。先用第一阶段的整单证明可行。
            witness = first[owner] == col
            if (np.array_equal(owner[witness], np.arange(n))
                    and (resources[:, witness].sum(axis=1) <= limits).all()):
                warnings.warn("已验证第一阶段订单可行，关闭预求解复核同一模型", RuntimeWarning)
                res = run_milp(presolve=False)
        if not res.success:
            raise RuntimeError("采购求解失败 " + res.message)
        chosen = res.x > .5
    elif backend == "pulp":
        try:
            import pulp
        except ImportError as exc:
            raise RuntimeError("先安装 requirements-extra.txt 才能使用 PuLP。") from exc
        model = pulp.LpProblem("weekly", pulp.LpMinimize)
        xs = [pulp.LpVariable(f"x{j}", cat="Binary") for j in range(len(owner))]
        model += pulp.lpDot(objective.tolist(), xs)
        for row in groups:
            model += pulp.lpSum(xs[j] for j in np.flatnonzero(row)) == 1
        for row, bound in zip(resources, limits):
            model += pulp.lpDot(row.tolist(), xs) <= float(bound)
        status = model.solve(pulp.PULP_CBC_CMD(gapRel=gap, msg=False, threads=1))
        if pulp.LpStatus[status] != "Optimal":
            raise RuntimeError("CBC 求解失败 " + pulp.LpStatus[status])
        chosen = np.array([x.value() > .5 for x in xs])
    else:
        raise ValueError("求解器需为 scipy 或 pulp")
    if (not np.array_equal(owner[chosen], np.arange(n))
            or (resources[:, chosen].sum(axis=1) > limits + 1e-6).any()):
        raise RuntimeError("未得到满足预算、产能和每件商品单选限制的解。")
    return col[chosen], spend


def optimize(m, stock, incoming, fc, history, budget, caps, lead, seed, cfg, backend):
    options = candidates(m, stock, incoming, fc, caps, lead, cfg.get("split_bc", False))
    case = cfg.get("case_priority", False)
    if case and (m.retail is None or cfg.get("a_priority")):
        raise ValueError("案例优先需要零售主数据，且不能同时开启 A 类优先")
    protect = cfg.get("a_priority", False) or case
    result = evaluate(options, m, stock, incoming, history, fc, lead,
                      np.random.default_rng(seed), cfg["planning_draws"],
                      cfg.get("service_target", .9), cfg.get("service_penalty", 0.0),
                      cfg.get("a_service_penalty", 0.0), priority=protect, case_priority=case)
    scores, priority = result if protect else (result, None)
    picks, costs = solve(options, scores, m.unit, budget, caps, backend, cfg["mip_gap"],
                         priority=priority)
    ii = np.arange(len(stock))
    selected = options[ii, picks]
    return selected, (options, scores, costs, picks)
