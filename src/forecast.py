"""周初只使用昨天及以前的记录，按 SKU 在验证期挑选预测方法。"""
import numpy as np
import pandas as pd


def estimates(history):
    ma = history[-28:].mean(axis=0)
    # 指数平滑，用最近 56 天热启动，每日权重 0.12
    z = history[-56:]
    weights = .12 * .88 ** np.arange(len(z) - 1, -1, -1)
    weights[0] += .88 ** len(z)
    ses = weights @ z
    return np.stack((ma, ses))


def validate(y, val, test, sku):
    abs_err = np.zeros((2, len(sku)))
    bias = np.zeros_like(abs_err)
    for t in range(val, test, 7):
        actual = y[t:min(test, t + 7)]
        errors = estimates(y[:t])[:, None, :] - actual[None, :, :]
        abs_err += np.abs(errors).sum(axis=1)
        bias += errors.sum(axis=1)
    denom = y[val:test].sum(axis=0)
    winner = abs_err.argmin(axis=0)
    scores = []
    for j, model in enumerate(["MA28", "SES"]):
        scores.append(pd.DataFrame({
            "sku": sku.index, "model": model, "chosen": winner == j,
            "mae": abs_err[j] / (test - val), "bias": bias[j] / (test - val),
            "wape": abs_err[j] / np.where(denom, denom, np.nan),
            "validation_units": denom}))
    return winner, pd.concat(scores, ignore_index=True)


def predict(history, winner):
    return estimates(history)[winner, np.arange(len(winner))]
