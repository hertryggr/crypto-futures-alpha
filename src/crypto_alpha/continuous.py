"""Сравнение сигналов на общих четырёхчасовых интервалах."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import factors, hourly
from .inference import bootstrap, folds
from .portfolio import ledger, weights
from .signal import targets


def corr(x, y):
    a = x.sub(x.mean(axis=1), axis=0)
    b = y.sub(y.mean(axis=1), axis=0)
    return (a*b).sum(axis=1)/(a.pow(2).sum(axis=1)*b.pow(2).sum(axis=1)).pow(.5)


def metrics(score, y):
    ic = corr(score.rank(axis=1), y.rank(axis=1))
    w = weights(score)
    spread = (w*y).sum(axis=1)*20000
    return ic, spread


def summary(ic, spread):
    return pd.DataFrame(dict(mean=ic.mean(), median=ic.median(), sd=ic.std(),
                             positive=(ic > 0).mean(), bp=spread.mean(),
                             median_bp=spread.median(),
                             lag1=ic.apply(lambda x: x.autocorr()))).round(6).to_dict("index")


def reversal(x, y, vol, later):
    ic, spread = metrics(x, y)
    w = weights(x)
    positive = ic > 0
    worst = spread.abs().idxmax()
    result = dict(n=len(ic), mean=ic.mean(), bp=spread.mean(),
                  positive=int(positive.sum()), conflicts=int((positive & (spread < 0)).sum()),
                  pearson=corr(x, y).mean(), association=ic.corr(spread),
                  long_bp=(w.clip(lower=0)*y).sum(axis=1).mean()*20000,
                  short_bp=(w.clip(upper=0)*y).sum(axis=1).mean()*20000,
                  skew=spread.skew(), kurtosis=spread.kurt(),
                  largest=[str(worst), spread[worst]], without=spread.drop(worst).mean(),
                  trimmed=spread[spread.abs() <= spread.abs().quantile(.99)].mean())
    for name, state in {"risk": vol.median(axis=1), "dispersion": y.std(axis=1)}.items():
        high = state >= state.quantile(.9)
        result[name] = [[ic[m].mean(), spread[m].mean()] for m in (~high, high)]
    full = x.notna().all(axis=1)
    order = x[full].rank(axis=1, method="first")
    result["profile"] = [y.loc[full].where(order == i).stack().mean()*10000
                         for i in range(1, x.shape[1]+1)]
    result["full"] = int(full.sum())
    result["omit"] = {}
    for symbol in x:
        a, b = metrics(x.drop(columns=symbol), y.drop(columns=symbol))
        result["omit"][symbol] = [a.mean(), b.mean()]
    valid = (later.notna() | x.isna()).all(axis=1)
    result["delay"] = [[r.mean() for r in metrics(x[valid], z[valid])]
                       for z in [y, later]]
    return result


def run(out: Path):
    meta = json.loads((out/"manifest.json").read_text())
    cfg = meta["config"]
    bars = pd.read_parquet(out/"bars.parquet")
    if bars.hour.max().year > 2024:
        raise ValueError("Reserved period")
    grid = pd.date_range(cfg["start"], cfg["end"], freq="4h", inclusive="left")
    base = factors(bars, cfg["min_quote_24h"])
    base.pop("relative_strength")
    scores = {k: v.reindex(grid) for k, v in base.items()}
    turnover = hourly(bars, "quote_volume")
    y = targets(bars).where((turnover.shift(-1)>0) & (turnover.shift(-5)>0)).reindex(grid)
    mask = scores["momentum"].notna()
    y = y.where(mask)
    rng = np.random.default_rng(cfg["seed"])

    def random_score():
        return pd.DataFrame(rng.random(mask.shape), index=grid, columns=mask.columns).where(mask)

    scores["random"] = random_score()
    scores["blend"] = (scores["momentum"].rank(axis=1)+scores["reversal"].rank(axis=1))/2
    valid = (mask.sum(axis=1) >= 6) & (y.notna() == mask).all(axis=1) & (y.nunique(axis=1)>1)
    available = pd.DataFrame({k: valid & (v.notna() == mask).all(axis=1)
                              & (v.nunique(axis=1)>1) for k, v in scores.items()})
    keep = available.all(axis=1)
    report = dict(individual=available.sum().to_dict(), common=int(keep.sum()),
                  breadth=mask.sum(axis=1).value_counts().to_dict(),
                  excluded=[str(t) for t in grid[~keep]])
    report["audit"] = dict(zero_hours=list(map(str, bars.hour[bars.quote_volume == 0].unique())),
                           accepted=bars.groupby("symbol").size().to_dict(),
                           ineligible=(~mask.iloc[7:]).sum().to_dict(),
                           zero_volume=bars.quote_volume.eq(0).groupby(bars.symbol).sum().to_dict(),
                           common_year=grid[keep].year.value_counts().to_dict())
    signals = {k: v[keep] for k, v in scores.items()}
    y = y[keep]
    frame = pd.concat({**signals, "target": y}, axis=1).stack(future_stack=True)
    t = frame.index.get_level_values(0)
    frame["available"] = t + pd.Timedelta(minutes=5)
    frame["exit"] = t + pd.Timedelta(hours=5)
    frame.to_parquet(out/"predictions.parquet")
    report["folds"] = [[str(fit.date()), len(train), len(test)] for fit, train, test in
                       folds(y.index, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp(cfg["end"]))]
    ic, spread = pd.DataFrame(), pd.DataFrame()
    for name, x in signals.items():
        ic[name], spread[name] = metrics(x, y)
    draws = [metrics(random_score()[keep], y)[0].mean() for _ in range(49)]
    report["random_50"] = np.percentile(draws+[ic.random.mean()], [5, 50, 95]).tolist()
    report["all"] = summary(ic, spread)
    for year in (2022, 2023, 2024):
        rows = ic.index.year == year
        report[str(year)] = summary(ic[rows], spread[rows])
    for key, values in [("ic", ic), ("bp", spread)]:
        report[key] = values.groupby(values.index.strftime("%Y-%m")).mean().round(6).to_dict()
    paired = pd.concat([ic, spread.add_suffix("_bp")], axis=1)
    paired["difference"] = ic.reversal - ic.momentum
    for days in (7, 14):
        report[f"ci{days}"] = bootstrap(paired, days, cfg["replications"], cfg["seed"]).round(6).T.to_dict()
    price = hourly(bars, "open").where(turnover>0)
    later = (price.shift(-6)/price.shift(-2)-1).loc[y.index].where(y.notna())
    for label, ix in [("reversal", y.index), ("jan23", y.loc["2023-01"].index),
                      ("pilot23", y.loc["2023-01"].index[7:-1])]:
        report[label] = reversal(signals["reversal"].loc[ix], y.loc[ix],
                                 signals["volatility"].loc[ix], later.loc[ix])
    report["costs"] = {}
    for name in signals:
        w = weights(signals[name])
        report["costs"][name] = {}
        for rate in [0, 5, 10, 20]:
            result = ledger(w, y, rate)
            report["costs"][name][rate] = [result.turnover.mean(), result.after.mean()*10000]
    ranks = {k: signals[k].rank(axis=1) for k in base}
    report["dependence"] = {}
    for i, a in enumerate(ranks):
        for b in list(ranks)[:i]:
            r = corr(ranks[a], ranks[b])
            report["dependence"][a+"_"+b] = [r.mean(), *r.groupby(r.index.year).mean()]
    matrix = pd.DataFrame(np.eye(len(ranks)), index=list(ranks), columns=list(ranks))
    for i, a in enumerate(ranks):
        for b in list(ranks)[:i]:
            matrix.loc[a, b] = matrix.loc[b, a] = report["dependence"][a+"_"+b][0]
    report["effective_dimension"] = len(matrix)**2 / (matrix**2).sum().sum()
    # Частная корреляция убирает лишь линейную связь с рангом импульса.
    r = corr(ranks["reversal"], ranks["momentum"])
    denom = ((1-r**2)*(1-ic.momentum**2)).clip(lower=0).pow(.5)
    partial = (ic.reversal-r*ic.momentum)/denom.where(denom > 1e-7)
    report["partial"] = [partial.mean(), int(partial.count())]
    report["monthly_rows"] = bars.groupby(bars.hour.dt.strftime("%Y-%m")).size().to_dict()
    return report


if __name__ == "__main__":
    out = Path("data/history")
    report = run(out)
    (out/"results.json").write_text(json.dumps(report, allow_nan=False, indent=2))
