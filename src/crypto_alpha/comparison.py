"""Сравнение прогнозов на одном календаре. Маска меток применяется после выбора весов."""
import numpy as np
import pandas as pd

from .information import EXTRA, guard, YEAR, STOP
from .models import BASE, buffer, predict
from .inference import folds, bootstrap, maximum_test
from .continuous import corr
from .portfolio import ledger, weights
from .replay import payments

SPECS = {"base":BASE, "without":[k for k in BASE if k!="volatility"],
         **{"add_"+k:BASE+[k] for k in EXTRA},
         "full":BASE+EXTRA, "trees":BASE+EXTRA,
         "lag":BASE+["flow","slow","amihud","residual"], "weak":BASE+EXTRA}


def fit_scores(df, specs=SPECS):
    time = df.index.get_level_values(0)
    guard(time,5)
    y = df.target.where(df.complete)
    ranks = df[BASE+EXTRA+["slow"]].groupby(level=0).rank(pct=True).fillna(.5)
    out = df.loc[time>=YEAR, BASE+EXTRA+["flow4","change"]].copy()
    coef = {}
    for name, fields in specs.items():
        coefs = []
        preds = []
        for fit, _, dates in folds(time.unique(),YEAR,STOP):
            if not len(dates):
                continue
            score, info = predict(ranks[fields], y, fit, dates, name, .1 if name=="weak" else 1.)
            preds.append(score)
            coefs.append(np.array(info["coef"])*1e4)
        out[name] = pd.concat(preds)
        if name in ("base","without","full","weak"):
            coef[name] = np.asarray(coefs)
    if out[list(specs)].isna().any().any():
        raise ValueError("Неполные прогнозы")
    return out,coef


def measure(w,y,entry,events):
    # Для отсутствующих имён вес равен нулю.
    if events is None:
        b = ledger(w,y,5)
        b["cost"] = b.turnover*.0005
        b["result"] = b.after
    else:
        b = ledger(w,y,5,payments(w,entry,events))
        b["result"] = b.net
    r = b.result
    equity = np.r_[1,(1+r).cumprod()]
    stats = {k:b[k].mean()*1e4 for k in ["gross","cost","result"]}
    stats.update(received=b.received.mean()*1e4 if events is not None else None,
                 paid=b.paid.mean()*1e4 if events is not None else None,
                 funding=b.funding.mean()*1e4 if events is not None else None,
                 turnover=b.turnover.mean(), total=equity[-1]-1,
                 sharpe=r.mean()/r.std()*np.sqrt(2190) if r.std() else None,
                 dd=(equity/np.maximum.accumulate(equity)-1).min(),
                 beta=r.cov(y.BTCUSDT)/y.BTCUSDT.var() if "BTCUSDT" in y else None)
    return b,stats


def factor_stats(x,y,base,adv):
    y = y.where(x.notna())
    rx,ry = x.rank(axis=1),y.rank(axis=1)
    ic = corr(rx,ry)
    low = adv.lt(adv.median(axis=1),axis=0)
    bins = np.ceil(rx.div(x.count(axis=1),axis=0)*3)
    # Проекция по всем парам для диагностики, она не участвует в прогнозах.
    ranks = pd.concat([v.where(x.notna()).rank(axis=1,pct=True).stack() for v in [*base,x,y]],axis=1)
    ranks = ranks-ranks.groupby(level=0).transform("mean")
    a,b = ranks.values[:,:4],ranks.values[:,4:]
    rem = b-a@np.linalg.lstsq(a,b,rcond=None)[0]
    omit = []
    for k in x:
        omit.append(corr(x.drop(columns=k).rank(axis=1),y.drop(columns=k).rank(axis=1)).mean())
    return dict(n=ic.count(),coverage=x.count().sum()/adv.count().sum(),ic=ic.mean(),
                pearson=corr(x,y).mean(),partial=np.corrcoef(rem.T)[0,1],
                monthly=ic.groupby(ic.index.month).mean().values,
                low=corr(x.where(low).rank(axis=1),y.where(low).rank(axis=1)).mean(),
                profile=[y.where(bins==i).mean(axis=1).mean()*1e4 for i in [1,2,3]],
                dependence=[corr(rx,v.where(x.notna()).rank(axis=1)).mean() for v in base],
                omit=[min(omit),max(omit)])


def spectrum(df):
    ranks = df[BASE+EXTRA].groupby(level=0).rank(pct=True).fillna(.5)
    index = ranks.index.get_level_values(0)
    rows = []
    prev = None
    for fit in pd.date_range(YEAR,STOP,freq="MS",inclusive="left"):
        x = ranks[(index+pd.Timedelta(hours=5)<fit)&df.complete].values
        z = (x-x.mean(0))/x.std(0)
        _,s,v = np.linalg.svd(z,full_matrices=False)
        p = s*s/(s@s)
        rows.append([*s,s[0]/s[-1],np.exp(-(p*np.log(p)).sum()),
                     abs(v[0]@prev) if prev is not None else None])
        prev = v[0]
    return rows


def compare(df, events, tag):
    scores, coef = fit_scores(df)
    complete = df.complete.groupby(level=0).first().reindex(scores.index.unique(level=0))
    times = complete[complete].index
    # Обучение могло содержать уже выбывшие имена. Не переносим пустые
    # столбцы из тренировочной матрицы в цены портфеля следующего года.
    validation = df.loc[scores.index]
    y,entry,adv = [validation[k].unstack().loc[times] for k in ("target","entry","adv")]
    base = [scores[k].unstack().loc[times] for k in BASE]
    index = df.index.get_level_values(0)
    breadth = df.groupby(level=0).size()
    info = dict(rows=len(df),train_dates=int((breadth.index<YEAR).sum()),n=len(times),
                lost=[str(t) for t in complete.index[~complete]],
                breadth=breadth.groupby(breadth.index.strftime("%Y-%m")).mean().values,
                median_adv=adv.stack().median(),mean_vol=base[2].stack().mean(),
                members=df[index>=YEAR].groupby(level=1).size().to_dict())
    output = {"sample":info,"spectrum":spectrum(df)}
    for name,v in coef.items():
        output["coef_"+name] = v
    results = {}
    positions = {}
    for name in scores:
        raw = scores[name].unstack()
        if name in EXTRA+["change","flow4"]:
            output["signal_"+name] = factor_stats(raw.loc[times],y,base,adv)
        # Нейтральный ранг только для доступных контрактов без нового признака.
        if name in EXTRA+["change","flow4"]:
            raw = raw.rank(axis=1,pct=True).fillna(.5).where(scores.momentum.unstack().notna())
        ic = corr(raw.loc[times].rank(axis=1),y.rank(axis=1))
        for mode,fn in [("equal",weights),("buffer",buffer)]:
            w = fn(raw).loc[times]
            b,stats = measure(w,y,entry,events)
            stats.update(ic=ic.mean(), half=[ic[times.month<=6].mean(),ic[times.month>6].mean()],
                         before=ledger(w,y,5).after.mean()*1e4)
            output[name+"_"+mode]=stats
            if mode=="buffer":
                results[name]=pd.DataFrame(dict(ic=ic,ret=b.result*1e4,
                    turnover=b.turnover,cost=b.cost*1e4,before=ledger(w,y,5).after*1e4))
                positions[name]=w
            if name=="volatility" and mode=="equal":
                positions["vol_equal"]=w
    di = {k:results[k]-results["base"] for k in SPECS if k!="base"}
    values = pd.concat(di,axis=1)
    for days in (7,14):
        limits=bootstrap(values,days,2000,42)
        for k,v in di.items():
            output[k+"_buffer"]["delta"+str(days)] = np.column_stack([v.mean(),limits.loc[k].values])
    output["maximum"]=maximum_test(pd.DataFrame({k:v.ret for k,v in di.items() if k not in ("lag","weak")}))
    return {tag+"_"+k:v for k,v in output.items()},positions,results
