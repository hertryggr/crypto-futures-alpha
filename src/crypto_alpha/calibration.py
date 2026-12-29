"""Денежная оценка сигналов по прогнозам, полученным вне обучения."""
import numpy as np
import pandas as pd

from .continuous import metrics
from .inference import folds
from .models import design, predict

NAMES = ["momentum", "volatility", "ridge", "no_momentum", "no_volatility", "rank"]
START = pd.Timestamp("2024-01-01", tz="UTC")
END = pd.Timestamp("2025-01-01", tz="UTC")
H = pd.Timedelta(hours=1)


def history(data, live):
    """Для 2023 года выбираем штраф на более раннем полугодии."""
    data = data.dropna().sort_index()
    times = data.index.get_level_values(0).unique()
    first = pd.Timestamp("2023-01-01", tz="UTC")
    inner = pd.Timestamp("2022-07-01", tz="UTC")
    val = times[(times >= inner) & (times+5*H < first)]
    x = design(data, "ridge")
    scores = {}
    for alpha in [.001, .01, .1, 1.]:
        p, _ = predict(x, data.target, inner, val, "ridge", alpha)
        scores[alpha] = metrics(p.unstack(), data.target.unstack().loc[val])[0].mean()
    alpha = max(scores, key=scores.get)
    past = data.loc[times[(times >= first) & (times+5*H < START)]].copy()
    for name in NAMES[2:]:
        x = design(data, name)
        for fit, _, dates in folds(times, first, START):
            pred, _ = predict(x, data.target, fit, dates, name, alpha)
            past.loc[pred.index, name] = pred
    panel = pd.concat([part[NAMES+["target"]] for part in [past, live]])
    if panel.isna().any().any() or not panel.index.is_unique:
        raise ValueError("Неполная история прогнозов")
    return panel, alpha


def calibrate(score, target, delay=1):
    """Полные исторические срезы. Все прогнозы одного месяца используют одну оценку."""
    score = score.dropna()
    z = score.sub(score.mean(axis=1), axis=0).div(score.std(axis=1, ddof=0), axis=0)
    y = target.reindex_like(z)
    y = y.sub(y.mean(axis=1), axis=0)
    bucket = (z.rank(axis=1, method="first")-1).to_numpy()
    bucket = pd.DataFrame(np.where(bucket < 3, 0, np.where(bucket >= 7, 2, 1)), index=z.index, columns=z.columns)
    result = {k: [] for k in ("linear", "shrink", "groups", "quadratic")}
    slopes = []
    for fit in pd.date_range(START, END, inclusive="left", freq="MS"):
        train = (z.index+(delay+4)*H < fit) & y.notna().all(axis=1)
        test = (z.index >= fit) & (z.index < fit+pd.offsets.MonthBegin())
        a, b = z.loc[train].to_numpy().ravel(), y.loc[train].to_numpy().ravel()
        if not len(a) or not np.isfinite(a).all():
            raise ValueError("Нужны завершённые прогнозы с ненулевой дисперсией")
        slope = (a*b).mean()
        slopes.append(slope*1e4)
        new = z.loc[test]
        result["linear"].append(new*slope)
        result["shrink"].append(new*slope/1.1)
        m = bucket.loc[train].to_numpy().ravel()
        means = np.array([b[m == i].mean() for i in range(3)])
        groups = means[bucket.loc[test].to_numpy(dtype=int)]
        result["groups"].append(pd.DataFrame(groups, index=new.index, columns=new.columns))
        beta = np.linalg.lstsq(np.c_[a, a*a-1], b, rcond=None)[0]
        result["quadratic"].append(beta[0]*new+beta[1]*(new**2-1))
    out = {}
    for k, parts in result.items():
        p = pd.concat(parts)
        out[k] = p.sub(p.mean(axis=1), axis=0)
    return out, slopes
