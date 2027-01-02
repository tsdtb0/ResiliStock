"""每日仿真顺序为到货、周初下单、满足需求、关账。"""
import numpy as np
import pandas as pd
from .planning import delays, greedy, optimize
from .forecast import adjust_stockouts, predict
from .metrics import resilience

DEMAND_MODES = ("requests", "fulfilled_only", "stockout_adjusted")

RULES = {"P1": "固定目标", "P2": "动态补货", "P3": "协同优化"}
SCENES = {"S0": "正常运营", "S1": "A 停接新单", "S2": "重点商品需求激增",
          "S3": "普通运输延迟", "S4": "复合风险"}


def ratio(a, b):
    return a / b if b else np.nan


def environment(cfg, m, scenario, y, test, seed):
    """外部冲击提前生成。采购程序只能读取当期已公布的状态及截至昨天的需求。"""
    demand = y.copy()
    size = len(y) - test
    event = np.zeros(size, dtype=bool)
    if scenario != "S0":
        event[cfg["event_offset"]:cfg["event_offset"] + cfg["event_days"]] = True
    if scenario in ("S2", "S4"):
        ix = np.ix_(np.flatnonzero(event) + test, m.abc == "A")
        demand[ix] = np.ceil(1.5 * demand[ix]).astype(int)
    lags = delays(np.random.default_rng([seed, 777]), m.prob, (size, 3))
    return demand, event, lags


def conditions(m, scenario, active, budget):
    cap, lead = m.capacity.copy(), m.lead.copy()
    if active:
        if scenario in ("S1", "S4"):
            cap[0] = 0
        if scenario == "S3":
            lead[:2] += 7
        if scenario == "S4":
            budget = budget * 80 // 100
    return cap, lead, budget


def recover(requested, filled, event, threshold):
    if not event.any():
        return np.nan, "na"
    first = int(np.flatnonzero(event)[-1]) + 1
    for t in range(first, len(filled)):
        sl = slice(max(0, t - 6), t + 1)
        if ratio(filled[sl].sum(), requested[sl].sum()) >= threshold:
            return t - first, "recovered"
    return np.nan, "censored"


def promised_incoming(t, pending, n, horizon=28):
    """采购时只见未收货订单的承诺日和数量，不见将来实际收货日。

    承诺日已过且未收货时，按已知的 1--7 天均匀迟到分布的条件均值
    （向上取整）更新估计。不会读取本单实际随机延迟。
    """
    incoming = np.zeros((horizon, n), dtype=int)
    for promised, qty in pending:
        if promised <= t:
            # 已处理当日收货，尚在途意味着至少还要等待一天。
            elapsed = t - promised
            # 仍未收货时，延迟天数在 [elapsed + 1, 7] 上均匀分布。
            eta = max(t + 1, promised + (elapsed + 1 + 7 + 1) // 2)
        else:
            eta = promised
        offset = eta - t
        if offset < horizon:
            incoming[offset] += qty
    return incoming


def simulate(mode, scenario, ratio_budget, seed, data, cfg, backend, trace=False, *, groups=None):
    days, test, y, m, winner = data
    n, horizon = len(m.names), len(y) - test
    demand, ev, lags = environment(cfg, m, scenario, y, test, seed)
    observation = cfg.get("demand_visibility", "requests")
    if observation not in DEMAND_MODES:
        raise ValueError(f"demand_visibility 必须属于 {DEMAND_MODES}")
    visibility = cfg.get("eta_visibility", "confirmed")
    if visibility not in ("confirmed", "promised"):
        raise ValueError("eta_visibility 必须为 confirmed 或 promised")
    # 每项保存承诺日、实际收货日及数量。实际日仅用于确认截至今天已发生的收货。
    pending = []
    budget_base = int(round(ratio_budget * m.normal_spend))
    stock = np.ceil(cfg["starting_days"] * m.mu).astype(int)
    initial = stock.copy()
    transit = np.zeros((horizon + 36 + int(m.lead.max()), n), dtype=int)
    units = np.zeros((horizon, n), dtype=int)
    ends = np.zeros_like(units)
    holds, losses, premiums, spend = np.zeros((4, horizon))
    ordered = np.zeros((n, 3), dtype=int)
    lines = nonmultiple = 0
    log = {"inventory": [], "orders": [], "weeks": [], "candidates": []}
    specific = {"scenario": scenario, "budget_ratio": ratio_budget, "seed": seed, "policy": mode}
    for t in range(horizon):
        date = days[t + test].date().isoformat()
        row = dict(specific, date=date)
        opening = stock.copy()
        arrived = transit[t].copy()
        stock += arrived
        if t % 7 == 0:
            cap, lead, budget = conditions(m, scenario, ev[t], budget_base)
            if visibility == "promised":
                pending = [order for order in pending if order[1] > t]
                visible = [(promise, qty) for promise, _, qty in pending]
                incoming = promised_incoming(t, visible, n)
                in_transit = sum((qty for _, qty in visible), np.zeros(n, dtype=int))
            else:
                incoming = transit[t:t + 28].copy()
                incoming[0] = 0
                in_transit = transit[t+1:].sum(axis=0)
            # 测试前两种模式共享销量代理。测试期只读本策略昨天及以前的可见记录。
            # 预测与 P3 的需求抽样必须使用同一份历史，评价仍用完整请求。
            if observation == "requests":
                history = demand[:test + t]
            else:
                observed = units[:t]
                if observation == "stockout_adjusted" and mode != "P1":
                    observed = adjust_stockouts(y[:test], observed, ends[:t])
                history = np.concatenate((y[:test], observed), axis=0)
            fc = predict(history, winner)
            if mode == "P3":
                q, info = optimize(m, stock, incoming, fc, history, budget, cap, lead,
                                   [seed, 123, t], cfg, backend)
                if trace:
                    opts, score, value, chosen = info
                    for i, sku in enumerate(m.names):
                        seen = set()
                        for j in range(opts.shape[1]):
                            plan = tuple(map(int, opts[i, j]))
                            if plan in seen:
                                continue
                            seen.add(plan)
                            log["candidates"].append(dict(row, sku=sku, option=j,
                                selected=int(j == chosen[i]), stock=int(stock[i]), inbound=int(in_transit[i]),
                                forecast=fc[i], a=plan[0], b=plan[1], c=plan[2], spend=value[i, j]/100,
                                expected_cost=score[i, j]/100, vs_skip=(score[i, 0]-score[i, j])/100))
            else:
                q = greedy(mode, m, stock + in_transit, fc, budget, cap, lead)
            paid = int((q * m.unit).sum())
            if paid > budget or (q < 0).any() or (q.sum(axis=0) > cap).any():
                raise RuntimeError(f"采购越界 {row}")
            if m.retail:
                lines += np.count_nonzero(q)
                nonmultiple += np.count_nonzero(q % m.retail.pack[:, None])
                if m.retail.enforce_pack and nonmultiple:
                    raise RuntimeError(f"未按商品订货倍数采购 {row}")
            ordered += q
            spend[t] = paid / 100
            premiums[t] = (q * (m.unit - m.cost[:, None])).sum() / 100
            eta = t + lead + lags[t]
            for j in range(3):
                transit[eta[j]] += q[:, j]
                if visibility == "promised" and q[:, j].any():
                    pending.append((t + lead[j], eta[j], q[:, j].copy()))
            if trace:
                totals = q.sum(axis=0)
                log["weeks"].append(dict(row, budget=budget/100, spent=paid/100,
                    free=(budget-paid)/100, a=int(totals[0]), b=int(totals[1]), c=int(totals[2]),
                    cap_a=int(cap[0]), cap_b=int(cap[1]), cap_c=int(cap[2])))
                for i, j in zip(*np.nonzero(q)):
                    arrival = days[test] + pd.Timedelta(days=int(eta[j]))
                    log["orders"].append(dict(row, sku=m.names[i], abc=m.abc[i], supplier="ABC"[j],
                        units=int(q[i, j]), unit_price=m.unit[i, j]/100,
                        spend=q[i, j]*m.unit[i, j]/100, eta=arrival.date().isoformat(),
                        stock=int(stock[i]), inbound=int(in_transit[i]),
                        forecast=m.mu[i] if mode == "P1" else fc[i]))
        req = demand[t + test]
        units[t] = np.minimum(stock, req)
        stock -= units[t]
        ends[t] = stock
        holds[t] = (m.overnight(stock).sum() if m.retail else stock @ m.hold) / 100
        losses[t] = (req - units[t]) @ m.loss / 100
        if (stock < 0).any() or not np.array_equal(opening + arrived, units[t] + stock):
            raise RuntimeError("库存守恒校验失败")
        if trace:
            for i, sku in enumerate(m.names):
                log["inventory"].append(dict(row, sku=sku, opening=int(opening[i]),
                    received=int(arrived[i]), demand=int(req[i]), filled=int(units[t,i]),
                    lost=int(req[i]-units[t,i]), closing=int(stock[i]), event=int(ev[t])))
    remaining = transit[horizon:].sum(axis=0)
    if not np.array_equal(initial + ordered.sum(axis=1), stock + units.sum(axis=0) + remaining):
        raise RuntimeError("在途与期末库存不平衡")
    req = demand[test:]
    ttr, state = recover(req.sum(axis=1), units.sum(axis=1), ev, cfg["recovery_target"])
    a = m.abc == "A"
    stats = dict(specific, total_cost=(holds + losses + premiums).sum(), holding=holds.sum(),
        lost_margin=losses.sum(), premium=premiums.sum(), spend=spend.sum(),
        demand=int(req.sum()), filled=int(units.sum()), fill=ratio(units.sum(), req.sum()),
        fill_a=ratio(units[:, a].sum(), req[:, a].sum()), avg_inventory=ends.mean(axis=0) @ m.cost / 100,
        stockout_days=int((units < req).sum()), emergency=ratio(ordered[:, 2].sum(), ordered.sum()),
        ttr=ttr, recovery=state, end_stock=int(stock.sum()), end_inbound=int(remaining.sum()))
    stats.update(resilience(req, units, a, cfg, scenario))
    if m.retail:
        r = m.retail
        key = r.priority
        stats.update(order_lines=lines, nonmultiple_lines=nonmultiple,
                     pallet_equivalent=(ordered.sum(axis=1) / r.pallet).sum(),
                     below_min=(ends < r.display_min).mean(),
                     priority_empty=(ends[:, key] == 0).mean(),
                     priority_below_min=(ends[:, key] < r.display_min[key]).mean(),
                     case_demand=int(req[:, key].sum()), case_filled=int(units[:, key].sum()),
                     fill_case=ratio(units[:, key].sum(), req[:, key].sum()))
    # 从所有种子的实际需求和履约矩阵分组，不用首个种子的流水代表全样本。
    if groups is not None:
        for name in np.unique(groups):
            mask = groups == name
            stats[f"demand_{name}"] = int(req[:, mask].sum())
            stats[f"lost_{name}"] = int((req[:, mask] - units[:, mask]).sum())
    return stats, log
