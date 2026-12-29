"""Сравнение распределений капитала для одного набора прогнозов."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .calibration import START, END, H, NAMES, history, calibrate
from .features import hourly
from .inference import bootstrap, maximum_test
from .models import buffer
from .optimization import risk, optimize, inverse
from .portfolio import ledger, weights

METHODS = ["shrink", "diag", "sample", "long", "ewma"]


def market(bars, times, delay=1):
    close = hourly(bars, "close").shift(1)
    price = hourly(bars, "open").where(hourly(bars, "quote_volume") > 0)
    entry = price.shift(-delay).loc[times]
    change = close.loc[times]/entry.shift(1)-1
    change.iloc[0] = 0
    y = price.shift(-delay-4).loc[times]/entry-1
    if y.isna().any().any() or change.isna().any().any():
        raise ValueError("Нет цены исполнения")
    return y, entry, change.to_numpy()


def covariance(bars, times):
    closes = hourly(bars, "close").shift(1).iloc[::4]
    r = closes.pct_change(fill_method=None)
    cov = {}
    stats = {}
    for method in METHODS:
        c = np.stack([risk(r.iloc[max(0,i-359):i+1].values, method)
                      for i in r.index.get_indexer(times)])
        ev = np.linalg.eigvalsh(c)
        cond = ev[:,-1]/ev[:,0]
        cov[method] = c
        stats[method] = [ev.min(), ev.max(), np.median(cond), cond.max(),
                         np.linalg.norm(np.diff(c,axis=0),axis=(1,2)).mean()]
    return cov, stats


def marked(events, entry, delay=1):
    """Множители денежного потока для единицы начального номинала."""
    out = []
    times = entry.index + delay*H
    idx = times.searchsorted(events.index, side="left")-1
    use = (idx >= 0) & (events.index <= times[-1]+4*H)
    for col in ["open", "low", "high"]:
        values = events[use].copy()
        values["cash"] = -values.rate*values[col]
        sums = values.groupby([times[idx[use]], "symbol"]).cash.sum().unstack()
        # Отсутствие события между выплатами известно по проверенному расписанию.
        flow = sums.reindex(index=times, columns=entry.columns, fill_value=0)
        if flow.isna().any().any():
            raise ValueError("Пропуск события")
        out.append(flow.to_numpy()/entry.to_numpy())
    return out


def allocate(mu, cov, change, y, beta, cost=.0005, cap=.2, hedge="", omit=None, btc=0,
             known=None, realized=None):
    """На момент решения доступна последняя закрытая свеча, но не цена входа."""
    prev = np.zeros(mu.shape[1])
    targets = []
    gains = []
    actual = []
    fee = 0.
    err = 0.
    for i, (signal, c, move, b) in enumerate(zip(mu, cov, change, beta)):
        # Между решением и исполнением возможны новые списания по старой позиции.
        paid = prev@known[i-1] if i and known is not None else 0.
        old = prev*(1+move)/(1-fee+prev@move+paid)
        if hedge == "penalty":
            c = c + np.outer(b,b)*c[btc,btc]
        ids = np.arange(len(prev)) != omit if omit is not None else np.ones(len(prev),bool)
        w = np.zeros_like(prev)
        w[ids], error = optimize(signal[ids], c[np.ix_(ids,ids)], old[ids],
                                 cost, cap, b[ids] if hedge == "limit" else None)
        err = max(err, error)
        # Фактический оборот становится известен только при исполнении.
        settled = prev@realized[i-1] if i and realized is not None else 0.
        prior = prev if not i else prev*(1+y[i-1])/(1-fee+prev@y[i-1]+settled)
        fee = .0005*np.abs(w-prior).sum()
        gains.append(signal@(w-old)-5*(w@c@w-old@c@old)-cost*abs(w-old).sum())
        actual.append((w-prior)@y[i]-fee)
        targets.append(w)
        prev = w
    link = np.corrcoef(gains,actual)[0,1] if np.std(gains)*np.std(actual)>0 else 0.
    return np.array(targets), [err, np.mean(gains)*1e4, link]


def variance(w, cov):
    return np.einsum("ij,ijk,ik->i",w,cov,w)


def evaluate(w, y, beta, c, flows, high, liquid):
    book = ledger(pd.DataFrame(w, index=y.index, columns=y.columns),y,5)
    net = book.after.to_numpy()
    gross = book.gross.to_numpy()
    capital = np.r_[1, (1+net).cumprod()]
    dd = capital/np.maximum.accumulate(capital)-1
    peaks = np.flatnonzero(dd==0)
    recovered = np.diff(peaks)
    recovered = recovered[recovered>1]
    cash, a, b = [w*f for f in flows]
    low = np.minimum(a,b).sum(axis=1)
    upper = np.maximum(a,b).sum(axis=1)
    t = book.turnover.to_numpy()
    pred = variance(w,c)
    exposure = abs(w).sum(axis=1)
    trades = t > 1e-6
    scale = np.sqrt(365*6)
    annual = net.std(ddof=1)*scale
    downside = np.sqrt(np.mean(net.clip(max=0)**2))
    btc = y.BTCUSDT.to_numpy()
    active = np.sign(w)*(abs(w)>1e-6)
    starts = ((np.diff(active,axis=0,prepend=0)!=0) & (active!=0)).sum()
    stats = dict(gross=gross.mean()*1e4, after=net.mean()*1e4, median=np.median(net)*1e4,
                 total=capital[-1]-1, gross_total=np.prod(1+gross)-1, vol=annual,
                 sharpe=net.mean()*scale**2/annual if annual else None,
                 sortino=net.mean()*scale/downside if downside else None,
                 drawdown=dd.min(), recovery_hours=recovered.mean()*4 if len(recovered) else None,
                 turnover=t.mean(), cost=t.mean()*5, exposure=exposure.mean(),
                 residual=abs(w.sum(axis=1)).max(), max_weight=abs(w).max(),
                 hhi=np.mean((w*w).sum(axis=1)/np.maximum(exposure,1e-8)**2),
                 beta=np.cov(net,btc)[0,1]/btc.var(ddof=1),
                 predicted_beta=abs((w*beta).sum(axis=1)).mean(),
                 predicted_rms=np.sqrt(pred.mean())*1e4, actual_rms=np.sqrt((gross**2).mean())*1e4,
                 variance_mae=abs(pred-gross**2).mean()*1e8,
                 idle=1-trades.mean(), hours=4*np.count_nonzero(active)/starts if starts else 0.,
                 breakeven=gross.mean()*1e4/t.mean() if t.mean() else None,
                 funding=[low.mean()*1e4,cash.sum(axis=1).mean()*1e4,upper.mean()*1e4],
                 regimes=[net[m].mean()*1e4 for m in (~high,high,~liquid,liquid)],
                 monthly=book.after.groupby(y.index.month).mean().to_numpy()*1e4)
    stats["scenarios"] = [ledger(pd.DataFrame(w,index=y.index,columns=y.columns),y,k).after.mean()*1e4
                          for k in (1,2,5,10,20)]
    return stats, book


def solve(root, *, positions_only=False):
    bars = pd.read_parquet(root/"bars.parquet")
    live = pd.read_parquet(root/"models.parquet").sort_index()
    times = live.index.get_level_values(0).unique()
    if (len(times)!=2195 or times.min()!=START or times.max()+6*H>=END or
            not times.to_series().diff().dropna().eq(4*H).all()):
        raise ValueError("Нарушена сетка решений")
    data = pd.read_parquet(root/"predictions.parquet")
    panel, alpha = history(data, live)
    matrices, diagnostic = covariance(bars,times)
    sigma = matrices["shrink"]
    btc = live.target.unstack().columns.get_loc("BTCUSDT")
    beta = matrices["sample"][:,:,btc]/matrices["sample"][:,btc,btc,None]
    if not positions_only:
        events = pd.read_parquet(root.parent/"marks/events.parquet")
        if len(events)!=10980 or events.rate.isna().any():
            raise ValueError("Проверить полноту финансирования")
    y, entry, change = market(bars,times)
    np.testing.assert_allclose(y,live.target.unstack())
    if not positions_only:
        flows = marked(events,entry)
    vol = data.volatility.unstack().median(axis=1)
    volume = hourly(bars,"quote_volume").shift().rolling(24).sum().median(axis=1).iloc[::4]
    high = (vol.loc[times] >= vol[vol.index<START].quantile(.9)).values
    liquid = (volume.loc[times] >= volume[volume.index<START].median()).values
    output = {"risk":diagnostic, "alpha2023":alpha}
    books = {}
    paths = {}
    for name in NAMES:
        score = panel[name].unstack()
        cal, slopes = calibrate(score,panel.target.unstack())
        s = score.loc[times]
        z = s.sub(s.mean(axis=1),axis=0).div(s.std(axis=1,ddof=0),axis=0)
        yy = y.sub(y.mean(axis=1),axis=0)
        product = (z*yy).mean(axis=1)*1e4
        omit = [(z.drop(columns=k)*yy.drop(columns=k)).mean(axis=1).mean()*1e4 for k in y]
        output["cal_"+name] = dict(slopes=slopes,
            span=np.ptp(cal["shrink"].values,axis=1).max()*1e4,
            average=product.mean(), trimmed=product[product.abs()<=product.abs().quantile(.99)].mean(), realized=product.groupby(times.month).mean().values,
            median=product.median(), regimes=[product[~high].mean(),product[high].mean()],
            omit=omit, stability=s.rank(axis=1).corrwith(s.rank(axis=1).shift(),axis=1).mean(),
            delta=cal["shrink"].diff().abs().mean().mean()*1e4,
            mse={k: ((v-yy)**2-yy**2).mean().mean()*1e8 for k,v in cal.items()})
        if name=="rank":
            continue
        mu = cal["shrink"].values
        eq = weights(s).values
        plans = {"equal":eq, "buffer":buffer(s).values}
        if name in NAMES[:3]:
            plans["inverse"] = np.stack([inverse(w,c) for w,c in zip(eq,sigma)])
            plans["calibrated"] = weights(cal["shrink"]).values
        tasks = {"cost":{}}
        if name in NAMES[:3]:
            tasks["mv"] = dict(cost=0.)
        if name=="ridge":
            tasks.update(limit=dict(hedge="limit"), penalty=dict(hedge="penalty", btc=btc),
                         small=dict(cap=.1), omit=dict(omit=y.columns.get_loc("XRPUSDT")))
            tasks.update({m:{} for m in METHODS[1:]})
            tasks.update({k:{} for k in cal if k!="shrink"})
        # Активные контроли добавлены после первого расчёта без позиций.
        if name == "ridge":
            tasks.update({"mv_"+k:dict(**params,cost=0.) for k, params in tasks.items()
                          if k in ["limit","penalty","small","omit","diag","sample","long","ewma"]})
            tasks["one"] = dict(cost=.0001)
        checks = {}
        for label, kwargs in tasks.items():
            c = matrices.get(label.removeprefix("mv_"),sigma)
            plans[label], checks[label] = allocate(cal.get(label,cal["shrink"]).values,c,
                                                   change,y.values,beta,**kwargs)
        opt = plans["cost"]
        plans["same_gross"] = eq*abs(opt).sum(axis=1)[:,None]
        ratio = np.sqrt(variance(opt,sigma)/variance(eq,sigma)).clip(max=1)
        plans["same_risk"] = eq*ratio[:,None]
        if name == "ridge":
            active = plans["mv"]
            plans["active_gross"] = eq*abs(active).sum(axis=1)[:,None]
            ratio = np.sqrt(variance(active,sigma)/variance(eq,sigma)).clip(max=1)
            plans["active_risk"] = eq*ratio[:,None]
        for label, w in plans.items():
            key = name+"_"+label
            paths[key] = w
            if positions_only:
                continue
            output[key], books[key] = evaluate(w,y,beta,matrices.get(label.removeprefix("mv_"),sigma),flows,high,liquid)
            if label in checks:
                output[key]["solver"] = checks[label]
        if name=="ridge":
            delayed, later, drift = market(bars,times,2)
            price = hourly(bars,"open")
            target = (price.shift(-6)/price.shift(-2)-1).reindex(score.index)
            adjusted = calibrate(score,target,2)[0]["shrink"]
            w, _ = allocate(adjusted.values,sigma,drift,delayed.values,beta)
            active, _ = allocate(adjusted.values,sigma,drift,delayed.values,beta,cost=0.)
            for key, positions in [("delay_mv",active),("delay", w),("delay_buffer",plans["buffer"])]:
                paths[key] = positions
                if positions_only:
                    continue
                output[key], _ = evaluate(positions,delayed,beta,sigma,marked(events,later,2),high,liquid)
    if positions_only:
        return paths
    np.savez_compressed(root/"positions.npz",**paths)
    comparisons = {}
    for name in NAMES[:-1]:
        a = books[name+"_cost"]
        for label in ["equal","buffer","same_gross","same_risk","cash"]:
            b = books[name+"_"+label] if label!="cash" else a*0
            comparisons[name+"_"+label] = (a.after-b.after)*1e4
            if label=="buffer":
                comparisons[name+"_turn"] = a.turnover-b.turnover
                comparisons[name+"_fee"] = 5*(a.turnover-b.turnover)
    for label in ["active_gross","active_risk","buffer","equal"]:
        comparisons["mv_"+label] = (books["ridge_mv"].after-books["ridge_"+label].after)*1e4
    family = pd.DataFrame({name+"_"+k:books[name+"_"+k].after*1e4 for name in NAMES[:3]
                           for k in ("equal","buffer","inverse","mv","cost")})
    output["maximum"] = maximum_test(family)
    for days in (7,14):
        result = bootstrap(pd.DataFrame(comparisons), days, 2000,42)
        output[f"mv_ci{days}"] = {k:result.loc["mv_"+k].tolist()
                                   for k in ("active_gross","active_risk","buffer","equal")}
        for name in NAMES[:-1]:
            output[f"ci{days}_{name}"] = {k:result.loc[name+"_"+k].tolist()
                for k in ("equal","buffer","same_gross","same_risk","cash","turn","fee")}
    return output


if __name__ == "__main__":
    root = Path("data/history")
    try:
        results = solve(root)
        def compact(value):
            if isinstance(value,dict):
                return {k:compact(v) for k,v in value.items()}
            if isinstance(value,(list,np.ndarray)):
                return [compact(x) for x in value]
            return float(f"{value:.8g}") if value is not None else None
        (root/"allocation.json").write_text(json.dumps(compact(results), allow_nan=False))
    except Exception as exc:
        print(f"::error::{exc}")
        raise
