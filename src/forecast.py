"""周初只使用昨天及以前的记录，按 SKU 在验证期挑选预测方法。"""
import numpy as np
import pandas as pd


MODELS = ("MA28", "SES", "Croston", "SBA")


def adjust_stockouts(before, sold, closing):
    """只用截至当日可见的销售和库存。开售前无货的日子不参与均值估计。"""
    # 测试前没有可用库存记录，沿用历史销量代理。用未修正的历史避免递归放大。
    prior = before[-56:]
    if not len(sold):
        return sold.astype(float)

    def trailing(values):
        sums = np.vstack((np.zeros(values.shape[1]), values.cumsum(axis=0)))
        ends = np.arange(len(prior), len(values))
        return sums[ends] - sums[np.maximum(0, ends - 56)]

    total = trailing(np.vstack((prior, sold)))
    days = trailing(np.vstack((np.ones_like(prior, dtype=bool), sold + closing > 0)))
    fallback = np.broadcast_to(prior.mean(axis=0), sold.shape).copy()
    mean = np.divide(total, days, out=fallback, where=days > 0)
    return np.where(closing > 0, sold, np.maximum(sold, mean))


def intermittent(history, alpha=.12):
    """按非零事件更新需求量与间隔，第一次间隔从样本首日算起。"""
    rates = np.zeros(history.shape[1], dtype=float)
    for i, series in enumerate(history.T):
        days = np.flatnonzero(series > 0)
        if not days.size:
            continue
        gaps = np.diff(days, prepend=-1)
        weights = alpha * (1 - alpha) ** np.arange(days.size - 1, -1, -1)
        weights[0] += (1 - alpha) ** days.size
        rates[i] = (weights @ series[days]) / (weights @ gaps)
    return rates, (1 - alpha / 2) * rates


def estimates(history, extended=False):
    ma = history[-28:].mean(axis=0)
    # 指数平滑，用最近 56 天热启动，每日权重 0.12
    z = history[-56:]
    weights = .12 * .88 ** np.arange(len(z) - 1, -1, -1)
    weights[0] += .88 ** len(z)
    ses = weights @ z
    return np.stack((ma, ses, *intermittent(history)) if extended else (ma, ses))


def validate(y, val, test, sku, extended=False):
    models = MODELS if extended else MODELS[:2]
    abs_err = np.zeros((len(models), len(sku)))
    bias = np.zeros_like(abs_err)
    for t in range(val, test, 7):
        actual = y[t:min(test, t + 7)]
        errors = estimates(y[:t], extended)[:, None, :] - actual[None, :, :]
        abs_err += np.abs(errors).sum(axis=1)
        bias += errors.sum(axis=1)
    denom = y[val:test].sum(axis=0)
    winner = abs_err.argmin(axis=0)
    scores = []
    for j, model in enumerate(models):
        scores.append(pd.DataFrame({
            "sku": sku.index, "model": model, "chosen": winner == j,
            "mae": abs_err[j] / (test - val), "bias": bias[j] / (test - val),
            "wape": abs_err[j] / np.where(denom, denom, np.nan),
            "validation_units": denom}))
    return winner, pd.concat(scores, ignore_index=True)


def predict(history, winner):
    return estimates(history, bool(np.any(winner >= 2)))[winner, np.arange(len(winner))]
