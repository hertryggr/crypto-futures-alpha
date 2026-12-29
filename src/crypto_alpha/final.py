"""Однократная проверка протокола e3f49f1. Доходности в долях, кроме полей bp."""

import numpy as np
import pandas as pd

from .continuous import corr
from .features import hourly
from .inference import bootstrap, folds
from .information import final_panel, H, EXTRA
from .models import BASE, buffer, predict
from .optimization import optimize, risk
from .portfolio import ledger, weights
from .replay import payments

FIRST = pd.Timestamp("2025-01-01", tz="UTC")
END = pd.Timestamp("2026-01-01", tz="UTC")
GRID = pd.date_range(FIRST, END - 6 * H, freq="4h", inclusive="left")
SPECS = {
    "ridge": BASE,
    "without": [x for x in BASE if x != "volatility"],
    "full": BASE + EXTRA,
    "trees": BASE + EXTRA,
}


def forecasts(df):
    time = df.index.get_level_values(0)
    y = df.target.where(df.complete)
    x = df[BASE + EXTRA].groupby(level=0).rank(pct=True).fillna(0.5)
    scores = {k: df[k].unstack().reindex(GRID) for k in BASE[:3]}
    for name, fields in SPECS.items():
        first = FIRST - pd.DateOffset(years=1) if name == "ridge" else FIRST
        parts = []
        for fit, _, dates in folds(time.unique(), first, END):
            if len(dates):
                pred, info = predict(x[fields], y, fit, dates, name, 1.0)
                if pd.Timestamp(info["last"]) + 5 * H >= fit:
                    raise ValueError("Незрелая метка")
                parts.append(pred)
        p = pd.concat(parts).unstack()
        scores[name] = p.reindex(index=GRID, columns=scores["momentum"].columns)
        if name == "ridge":
            mu = calibrate(p, y.unstack()).reindex_like(scores[name])
    return scores, mu


def calibrate(p, y):
    z = p.sub(p.mean(axis=1), axis=0).div(
        p.std(axis=1, ddof=0).replace(0, np.nan), axis=0
    )
    product = z * y.sub(y.mean(axis=1), axis=0)
    out = []
    for fit in pd.date_range(FIRST, END, freq="MS", inclusive="left"):
        train = product.loc[product.index + 5 * H < fit]
        slope = np.nanmean(train.values) / 1.1
        if not np.isfinite(slope):
            raise ValueError("Нет истории калибровки")
        out.append(
            z.loc[(z.index >= fit) & (z.index < fit + pd.offsets.MonthBegin())] * slope
        )
    return pd.concat(out)


def targets(scores):
    out = {}
    for k, s in scores.items():
        active = s.count(axis=1) >= 6
        out[k] = (
            buffer(s)
            if k in ("without", "full")
            else weights(s.loc[active]).reindex(s.index, fill_value=0)
        )
    out["cash"] = out["ridge"] * 0
    return out


def drifted_weights(previous, entry, price, funding, fee):
    """Пересчитываем веса только открытых позиций по доступным ценам."""
    weights_now = np.zeros_like(previous)
    held = previous != 0
    if not held.any():
        return weights_now
    change = price[held] / entry[held] - 1
    payment = funding[held] / entry[held]
    capital = 1 - fee + previous[held] @ (change + payment)
    weights_now[held] = previous[held] * (1 + change) / capital
    return weights_now


def allocate(mu, bars, w, events):
    """Переоценка старых позиций только по данным на момент решения."""
    close = hourly(bars, "close").shift().reindex(columns=mu.columns)
    price = (
        hourly(bars, "open")
        .where(hourly(bars, "quote_volume") > 0)
        .reindex(columns=mu.columns)
    )
    hist = close.loc[close.index.hour % 4 == 0].pct_change(fill_method=None)
    entry = price.reindex(GRID + H).to_numpy()
    last = close.reindex(GRID).to_numpy()
    net_cash = np.zeros_like(entry)
    known = np.zeros_like(entry)
    if events is not None:
        row = (GRID + H).searchsorted(events.time, side="left") - 1
        col = mu.columns.get_indexer(events.symbol)
        use = (row >= 0) & (col >= 0) & (events.time <= GRID[row] + 5 * H).to_numpy()
        for a, mask in [
            (net_cash, use),
            (known, use & (events.time < GRID[row] + 4 * H).to_numpy()),
        ]:
            np.add.at(
                a, (row[mask], col[mask]), (-events.rate * events.mark).to_numpy()[mask]
            )
    prev = np.zeros(len(mu.columns))
    fee = 0.0
    spreads = []
    skipped = errors = 0
    opt = np.zeros_like(entry)
    scaled = {k: np.zeros_like(entry) for k in ("risk_ridge", "risk_opt", "gross_opt")}
    vol = w["volatility"].values
    stopped = None
    for i, t in enumerate(GRID):
        ids = np.flatnonzero(mu.iloc[i].notna())
        if len(ids) < 6:
            skipped += 1
        else:
            j = hist.index.searchsorted(t, side="right")
            x = hist.values[j - 180 : j, ids]
            if np.isfinite(x).all(axis=1).sum() < 60:
                skipped += 1
            else:
                c = risk(x)
                m = mu.iloc[i].values[ids]
                spreads.append(np.ptp(m) * 1e4)
                zero = np.zeros(len(m))
                check, _ = optimize(m, c, zero, shortcut=False)
                errors += int((abs(check).sum() > 1e-6) != (spreads[-1] > 10))
                old = drifted_weights(prev, entry[i - 1], last[i], known[i - 1], fee)
                opt[i, ids], _ = optimize(m, c, old[ids])
                v = vol[i, ids]
                for name, a in [
                    ("ridge", w["ridge"].values[i, ids]),
                    ("opt", opt[i, ids]),
                ]:
                    scale = (
                        min(1.0, np.sqrt(max(0, a @ c @ a) / (v @ c @ v)))
                        if v @ c @ v > 0
                        else 0
                    )
                    scaled["risk_" + name][i, ids] = scale * v
                scaled["gross_opt"][i, ids] = abs(opt[i]).sum() * v
        if not np.isfinite(entry[i, (prev != 0) | (opt[i] != 0)]).all():
            stopped = str(t)
            break
        prior = drifted_weights(prev, entry[i - 1], entry[i], net_cash[i - 1], fee)
        fee = 0.0005 * abs(opt[i] - prior).sum()
        prev = opt[i]
    for k, a in dict(opt=opt, **scaled).items():
        w[k] = pd.DataFrame(a, index=GRID, columns=mu.columns)
    w["gross_ridge"] = w["volatility"]
    return dict(
        mean=np.mean(spreads),
        maximum=max(spreads),
        above=sum(x > 10 for x in spreads),
        errors=errors,
        skipped=skipped,
        stopped=stopped,
        solved=len(spreads),
    )


def prefix(w, entry, y):
    """Останавливаемся при первой неизвестной сделке. Не ликвидируем задним числом."""
    bad = w.ne(0) & (entry.isna() | y.isna())
    if not bad.any().any():
        return w, {}
    i = np.flatnonzero(bad.any(axis=1))[0]
    size = abs(w.iloc[i][bad.iloc[i]]).sum()
    return w.iloc[:i], dict(
        time=str(w.index[i]),
        names=w.columns[bad.iloc[i]].tolist(),
        loss10=0.1 * size,
        loss100=size,
    )


def book(w, entry, y, events, delay):
    w, gap = prefix(w, entry, y)
    if w.empty:
        raise ValueError("Нет исполнимого префикса")
    cash = (
        payments(w, entry.loc[w.index], events, delay) if events is not None else None
    )

    def run(bp):
        b = ledger(w, y, bp, cash, close_last=not gap)
        return b, b.net if cash is not None else b.after

    b, r = run(5)
    equity = np.r_[1, (1 + r).cumprod()]
    exposure = w.abs().sum(axis=1)
    stats = dict(
        gap=gap,
        n=len(r),
        gross_bp=b.gross.mean() * 1e4,
        cost_bp=b.turnover.mean() * 5,
        return_bp=r.mean() * 1e4,
        total=equity[-1] - 1,
        volatility=r.std() * np.sqrt(2190),
        sharpe=r.mean() / r.std() * np.sqrt(2190) if r.std() else None,
        drawdown=(equity / np.maximum.accumulate(equity) - 1).min(),
        turnover=b.turnover.mean(),
        exposure=exposure.mean(),
        hhi=w.div(exposure.replace(0, np.nan), axis=0).pow(2).sum(axis=1).mean(),
        beta=(
            r.cov(y.BTCUSDT) / y.BTCUSDT.reindex(r.index).var()
            if y.BTCUSDT.reindex(r.index).var() > 0
            else None
        ),
        curve=(1 + r).cumprod().groupby(r.index.month).last().values,
    )
    for k in ("received", "paid", "funding"):
        stats[k + "_bp"] = b[k].mean() * 1e4 if cash is not None else None
    stats["costs"] = {}
    for bp in (1, 2, 5, 10, 20):
        a = r if bp == 5 else run(bp)[1]
        stats["costs"][bp] = [a.mean() * 1e4, (1 + a).prod() - 1]
    stats["break_even_bp"] = None
    if b.turnover.sum() > 0:
        from scipy.optimize import brentq

        def objective(bp):
            return run(bp)[1].mean()

        if objective(0) >= 0 and objective(100) <= 0:
            stats["break_even_bp"] = brentq(objective, 0, 100, xtol=1e-5)
    return stats, r * 1e4


def evaluate(bars, rates, events=None, limit=None):
    df = final_panel(bars, rates, limit)
    scores, mu = forecasts(df)
    w = targets(scores)
    vol = df.volatility.unstack().median(axis=1)
    threshold = vol.loc[vol.index < FIRST].quantile(0.9)
    high = vol.reindex(GRID) >= threshold
    eligible = scores["momentum"].notna()
    price = hourly(bars, "open").where(hourly(bars, "quote_volume") > 0)
    price = price.reindex(columns=eligible.columns)
    if events is not None:
        events = events.loc[events.symbol.isin(eligible.columns)]
    result = dict(
        admission=eligible.sum().to_dict(),
        threshold=threshold,
        width=eligible.sum(axis=1).value_counts().to_dict(),
        monthly_width=eligible.sum(axis=1).groupby(GRID.month).mean().values,
        solver=allocate(mu, bars, w, events),
        adjusted=events is not None,
    )
    if result["solver"]["stopped"]:
        raise ValueError("Разрыв исполнения оптимизатора")
    for delay in (1, 2):
        result[str(delay)] = evaluate_delay(
            price, eligible, w, scores, mu, events, high, delay
        )
    return result


def evaluate_delay(price, eligible, w, scores, mu, events, high, delay):
    """Проверяем исполнение с заданной задержкой без переобучения."""
    entry = price.shift(-delay).reindex(GRID)
    y = price.shift(-delay - 4).reindex(GRID) / entry - 1
    complete = (y.notna() | ~eligible).all(axis=1)
    label = y.where(eligible).where(complete, axis=0)
    series = {}
    rows = {}
    for name, pos in w.items():
        row, returns = book(pos, entry, y, events, delay)
        rows[name] = row
        series[name + "_bp"] = returns
        row["regime_bp"] = [
            returns[mask.reindex(returns.index)].mean() for mask in (~high, high)
        ]
    for name, score in dict(scores, opt=mu).items():
        ic = corr(score.rank(axis=1), label.rank(axis=1))
        linear = corr(score, label)
        series[name + "_ic"] = ic
        series[name + "_pearson"] = linear
        bins = np.ceil(
            score.rank(axis=1, method="first").div(score.count(axis=1), axis=0) * 3
        )
        rows[name].update(
            n_ic=ic.count(),
            ic=ic.mean(),
            pearson=linear.mean(),
            monthly=ic.groupby(GRID.month).mean().values,
            regime_ic=[ic[mask].mean() for mask in (~high, high)],
            thirds_bp=[
                label.where(bins == i).mean(axis=1).mean() * 1e4 for i in (1, 2, 3)
            ],
        )
    missing = (eligible & y.isna()).stack()
    return dict(
        rows=rows,
        intervals=paired_intervals(series),
        missing=[f"{t} {symbol}" for t, symbol in missing[missing].index],
    )


def paired_intervals(series):
    """Для каждой пары берём наблюдения на совпадающих датах."""
    series = series.copy()
    values = pd.DataFrame(series, index=GRID)
    for key in list(series):
        name, metric = key.rsplit("_", 1)
        if name.startswith(("risk_", "gross_")):
            continue
        controls = ["momentum", "volatility", "reversal"]
        if metric == "bp":
            controls += ["cash"]
            if name in ("ridge", "opt"):
                controls += ["risk_" + name, "gross_" + name]
        for ref in controls:
            if ref != name:
                series[key + "-" + ref] = values[key] - values[ref + "_" + metric]
    pairs = pd.DataFrame(series, index=GRID).dropna(axis=1, how="all")
    ci = pd.concat(
        [pairs.mean(), bootstrap(pairs, 7, 2000, 42), bootstrap(pairs, 14, 2000, 42)],
        axis=1,
    )
    return dict(zip(ci.index, ci.values))


def exclusions(bars, rates, limit):
    """Первая причина отказа на календаре, включая имена без торгов."""
    from .information import _funding_window
    from .features import eligibility

    close = hourly(bars, "close").shift()
    volume = hourly(bars, "quote_volume").shift()
    _, recent = _funding_window(rates, close.index, close.columns, 1)
    tests = {
        "history": close.rolling(25).count().eq(25),
        "trades": volume.gt(0),
        "liquidity": volume.rolling(24).sum().ge(1e7),
        "funding": recent,
        "rank": eligibility(close, volume, 1e7, recent, limit),
    }
    active = pd.DataFrame(True, index=GRID, columns=close.columns)
    counts = {}
    for key, test in tests.items():
        valid = test.loc[GRID]
        counts[key] = (active & ~valid).sum()
        active &= valid
    counts["eligible"] = active.sum()
    return pd.DataFrame(counts).to_dict("index")
