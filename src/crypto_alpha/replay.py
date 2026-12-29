"""Повторный расчёт фиксированных позиций с фактическими выплатами."""
import numpy as np
import pandas as pd

from .allocation import market, solve
from .inference import bootstrap, maximum_test
from .models import BASE, MODELS, buffer
from .portfolio import ledger, weights
from .settlement_data import verify_current

H = pd.Timedelta(hours=1)


def payments(w, entry, events, delay=1):
    """Расчёт до смены позиции. На вход подаётся уже сверенное расписание."""
    if not (entry.index.equals(w.index) and entry.columns.equals(w.columns)
            and entry.index.is_unique and entry.index.is_monotonic_increasing
            and entry.columns.is_unique and np.isfinite(w.values).all()
            and ((np.isfinite(entry.values) & (entry.values>0)) | (w.values==0)).all()):
        raise ValueError("Несовместимые позиции и цены входа")
    starts = entry.index + delay*H
    if (starts.to_series().diff().dropna() < 4*H).any():
        raise ValueError("Пересечение периодов удержания")
    if "unit" in events:
        unit = events.unit.to_numpy(float)
    else:
        if not (events.mark>0).all():
            raise ValueError("Неверная цена выплаты")
        unit = -events.mark.to_numpy(float)*events.rate.to_numpy(float)
    col = w.columns.get_indexer(events.symbol)
    if (events.duplicated(["symbol", "time"]).any() or events.time.isna().any()
            or (col < 0).any() or not np.isfinite(unit).all()):
        raise ValueError("Некорректное событие финансирования")
    row = starts.searchsorted(events.time, side="left") - 1
    use = (row >= 0) & (events.time <= starts[row]+4*H).to_numpy()
    idx = row[use], col[use]
    held = w.to_numpy()[idx]
    quantity = np.divide(held, entry.to_numpy()[idx], out=np.zeros_like(held,dtype=float), where=held!=0)
    flow = quantity*unit[use]
    # Разделяем поступления и списания до взаимозачёта по инструментам.
    return pd.DataFrame({
        "received": np.bincount(idx[0], flow.clip(min=0), minlength=len(w)),
        "paid": np.bincount(idx[0], (-flow).clip(min=0), minlength=len(w))
    }, index=w.index)


def performance(w, y, cash):
    before = ledger(w, y, 5)
    book = ledger(w, y, 5, cash)
    r = book.net.to_numpy()
    equity = np.r_[1, (1+r).cumprod()]
    dd = equity/np.maximum.accumulate(equity)-1
    lengths = np.diff(np.flatnonzero(dd == 0))
    spells = lengths[lengths > 1]
    sigma = r.std(ddof=1)
    downside = np.sqrt(np.mean(r.clip(max=0)**2))
    t = book.turnover.mean()
    exposure = w.abs().sum(axis=1)
    stats = {k: book[k].mean()*1e4 for k in ("gross","cost","received","paid","funding","net")}
    stats.update(before=before.after.mean()*1e4, turnover=t, total=equity[-1]-1,
        gross_total=(1+book.gross).prod()-1, before_total=(1+before.after).prod()-1,
        drawdown=dd.min(), vol=sigma*np.sqrt(2190), exposure=exposure.mean(),
        sharpe=r.mean()/sigma*np.sqrt(2190) if sigma else None,
        sortino=r.mean()/downside*np.sqrt(2190) if downside else None,
        beta=np.cov(r,y.BTCUSDT)[0,1]/y.BTCUSDT.var(),
        residual=w.sum(axis=1).abs().max(),
        recovery_hours=spells.mean()*4 if len(spells) else None,
        hhi=w.div(exposure.replace(0,np.nan),axis=0).pow(2).sum(axis=1).mean(),
        breakeven=(stats["gross"]+stats["funding"])/t if t else None,
        scenarios=[ledger(w,y,k,cash).net.mean()*1e4 for k in (1,2,5,10,20)])
    return stats, book.net*1e4


def replay(root, events, manifest):
    events = verify_current(events, manifest)
    live = pd.read_parquet(root/"models.parquet").sort_index()
    bars = pd.read_parquet(root/"bars.parquet")
    times = live.index.get_level_values(0).unique()
    paths = solve(root, positions_only=True)
    for name in BASE + ["random", "blend"] + MODELS:
        score = live[name].unstack()
        for rule, fn in [("buffer", buffer), ("equal", weights)]:
            key = name+"_"+rule
            positions = fn(score).to_numpy()
            if key in paths:
                np.testing.assert_allclose(paths[key], positions)
            paths[key] = positions
    paths["cash"] = np.zeros_like(paths["ridge_equal"])
    markets = {k:market(bars,times,k) for k in (1,2)}
    result = {}
    returns = pd.DataFrame(index=times)
    for key, positions in paths.items():
        delay = 2 if key.startswith("delay") else 1
        y, entry, _ = markets[delay]
        w = pd.DataFrame(positions, index=times, columns=y.columns)
        cash = payments(w, entry, events, delay)
        result[key], returns[key] = performance(w, y, cash)
    series = returns.copy()
    for name in ["momentum","volatility","ridge","no_momentum","no_volatility"]:
        series[name+"_vs_buffer"] = returns[name+"_cost"] - returns[name+"_buffer"]
    series["mv_vs_risk"] = returns.ridge_mv - returns.ridge_active_risk
    series["delay_vs_buffer"] = returns.delay - returns.delay_buffer
    # Дополнительные пары выбраны после просмотра итогов с выплатами.
    series["without_vol_vs_vol"] = returns.no_volatility_buffer - returns.volatility_equal
    series["without_mom_vs_mom"] = returns.no_momentum_buffer - returns.momentum_buffer
    for days in (7,14):
        limits = bootstrap(series, days, 2000, 42)
        for key in series:
            result.setdefault(key,{})["ci"+str(days)] = limits.loc[key].tolist()
    family = [name+"_"+k for name in ["momentum","volatility","ridge"]
              for k in ("equal","buffer","inverse","mv","cost")]
    result["maximum"] = maximum_test(returns[family])
    return result
