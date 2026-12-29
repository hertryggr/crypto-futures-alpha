"""Ежемесячное обучение на завершённых сделках."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .continuous import metrics, corr, summary
from .inference import bootstrap, folds
from .portfolio import ledger, weights

BASE = ["momentum", "reversal", "volatility", "relative_volume"]
MODELS = [
    "ridge",
    "raw",
    "price",
    "rank",
    "rolling",
    "decay",
    "interactions",
    "trees",
] + ["no_" + k for k in BASE]


def design(data, name):
    raw = data[BASE]
    x = raw.groupby(level=0).rank(pct=True)
    if name == "raw":
        return raw
    if name.startswith("no_"):
        return x.drop(columns=name[3:])
    if name == "interactions":
        r = x.reversal
        x = x.assign(
            square=r * r,
            risk=r * x.volatility,
            volume=r * x.relative_volume,
            market=r * raw.volatility.groupby(level=0).transform("median"),
        )
    return x


def predict(x, y, fit, dates, name, alpha):
    time = x.index.get_level_values(0)
    train = (time + pd.Timedelta(hours=5) < fit) & y.notna()
    if name == "rolling":
        train &= time >= fit - pd.DateOffset(months=12)
    train &= time >= pd.Timestamp("2022-01-01", tz="UTC")
    test = time.isin(dates)
    target = y[train]
    group = target.groupby(level=0)
    w = 1 / group.transform("size")
    if name == "decay":
        w *= np.exp2(-(fit - time[train]).total_seconds() / (180 * 86400))
    w /= w.sum()
    if name == "rank":
        target = group.rank(pct=True)
    elif name != "price":
        target = target - group.transform("mean")
    scale = StandardScaler().fit(x[train], sample_weight=w)
    model = Ridge(alpha=alpha)
    if name == "trees":
        model = HistGradientBoostingRegressor(
            max_iter=60,
            max_leaf_nodes=7,
            max_depth=3,
            min_samples_leaf=200,
            learning_rate=0.05,
            l2_regularization=1,
            early_stopping=False,
            random_state=42,
        )
        w *= len(w)
    model.fit(scale.transform(x[train]), target, sample_weight=w)
    pred = pd.Series(model.predict(scale.transform(x[test])), index=x.index[test])
    mass = w.groupby(level=0).sum()
    info = dict(
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        coef=getattr(model, "coef_", np.array([])).tolist(),
        effective=float(mass.sum() ** 2 / (mass @ mass)),
        last=str(time[train].max()),
    )
    return pred, info


def buffer(x):
    """Сохраняем прежний состав в пределах четырёх лучших с каждой стороны."""
    if (
        not x.index.is_monotonic_increasing
        or not x.index.is_unique
        or not x.columns.is_unique
    ):
        raise ValueError("Повторные или неупорядоченные данные")
    result = []
    prev = np.zeros(x.shape[1])
    ordered = x.sort_index(axis=1)
    for t, row in enumerate(ordered.to_numpy()):
        if (
            t
            and isinstance(x.index, pd.DatetimeIndex)
            and x.index[t] - x.index[t - 1] != pd.Timedelta(hours=4)
        ):
            prev.fill(0)
        valid = np.flatnonzero(np.isfinite(row))
        order = valid[np.argsort(row[valid], kind="stable")]
        w = np.zeros(len(row))
        n = len(order)
        if n >= 6:
            k = n // 3
            width = min(k + 1, n // 2)
            for sign, ids in [(1, order[::-1]), (-1, order)]:
                held = [i for i in ids[:width] if sign * prev[i] > 0]
                chosen = (held + [i for i in ids if i not in held])[:k]
                w[chosen] = sign / (2 * k)
        result.append(w)
        prev = w.copy()
    return pd.DataFrame(result, index=x.index, columns=ordered.columns)[x.columns]


def main(root):
    data = pd.read_parquet(root / "predictions.parquet").dropna().sort_index()
    times = data.index.get_level_values(0).unique()
    end = pd.Timestamp("2025-01-01", tz="UTC")
    start = end - pd.DateOffset(years=1)
    inner = start - pd.DateOffset(months=6)
    assert times.max() < end and len(times) == 6568
    val = times[(times >= inner) & (times + pd.Timedelta(hours=5) < start)]
    y = data.target.unstack()
    x = design(data, "ridge")
    grid = {}
    for a in [0.001, 0.01, 0.1, 1.0]:
        p, _ = predict(x, data.target, inner, val, "ridge", a)
        grid[a] = metrics(p.unstack(), y.loc[val])[0].mean()
    alpha = max(grid, key=grid.get)
    details = {}
    output = data.loc[times[times >= start]].copy()
    for name in MODELS:
        x = design(data, name)
        details[name] = []
        for fit, _, dates in folds(times, start, end):
            p, info = predict(x, data.target, fit, dates, name, alpha)
            output.loc[p.index, name] = p
            output.loc[p.index, "fit"] = fit.isoformat()
            details[name].append(info)
    assert output.notna().all().all() and len(output) == 21950
    output.to_parquet(root / "models.parquet")
    (root / "fits.json").write_text(json.dumps(details))
    y = output.target.unstack()
    risk = output.volatility.unstack().median(axis=1)
    threshold = (
        data.volatility.unstack()
        .loc[lambda z: z.index < start]
        .median(axis=1)
        .quantile(0.9)
    )
    ic, sp, net = {}, {}, {}
    results = {}
    for name in BASE + ["random", "blend"] + MODELS:
        s = output[name].unstack()
        ic[name], sp[name] = metrics(s, y)
        assert ic[name].notna().all()
        w = weights(s)
        costs = {}
        for rate in [0, 5, 10, 20]:
            book = ledger(w, y, rate)
            costs[rate] = book.after.mean() * 1e4
            if rate == 5:
                net[name] = book.after * 1e4
        smooth = ledger(buffer(s), y, 5)
        ranks = s.rank(axis=1, method="first")
        high = risk >= threshold
        results[name] = dict(
            cost=costs,
            turnover=ledger(w, y, 0).turnover.mean(),
            buffer=[
                smooth.turnover.mean(),
                smooth.gross.mean() * 1e4,
                smooth.after.mean() * 1e4,
            ],
            risk=[ic[name][m].mean() for m in (~high, high)],
            dispersion=s.std(axis=1).mean(),
            pearson=corr(s, y).mean(),
            stability=corr(s.iloc[1:], s.shift().iloc[1:]).mean(),
            profile=[y.where(ranks == i).stack().mean() * 1e4 for i in range(1, 11)],
            estimates=[s.where(ranks == i).stack().mean() for i in range(1, 11)],
            trimmed=sp[name][sp[name].abs() <= sp[name].abs().quantile(0.99)].mean(),
            monthly=ic[name].groupby(y.index.month).mean().tolist(),
        )
        if name in details:
            results[name]["effective"] = [v["effective"] for v in details[name]]
            if name in ("ridge", "rolling", "decay"):
                results[name]["coef"] = [v["coef"] for v in details[name]]
    ic, sp, net = map(pd.DataFrame, (ic, sp, net))
    delta = pd.concat(
        [
            frame.sub(frame.ridge, axis=0).mul(-1).add_suffix(tag)
            for frame, tag in [(ic, ""), (net, "_cost")]
        ],
        axis=1,
    )
    stats = summary(ic, sp)
    for k, v in results.items():
        v.update(stats[k])
        v["ci"] = {}
    for days in [7, 14]:
        ci = bootstrap(delta, days, 2000, 42)
        for k in results:
            results[k]["ci"][days] = ci.loc[[k, k + "_cost"]].values.tolist()
    results["selection"] = dict(grid=grid, alpha=alpha, threshold=threshold, n=len(y))
    (root / "models.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main(Path("data/history"))
