"""Разделяем торговые решения и последующее движение капитала."""
import numpy as np
import pandas as pd

from .allocation import allocate, market, covariance
from .calibration import history, calibrate
from .comparison import measure, fit_scores, SPECS, buffer
from .information import H, YEAR
from .optimization import optimize
from .replay import payments


def multipliers(events,entry):
    """На единицу длинного номинала до следующего решения и до исполнения."""
    start = entry.index+H
    idx = start.searchsorted(events.time,side="left")-1
    use = (idx>=0)&(events.time<=start[idx]+4*H).to_numpy()
    r = idx[use]
    c = entry.columns.get_indexer(events.symbol[use])
    if (c<0).any() or events.mark.isna().any():
        raise ValueError("Неполная сверка")
    amount = -(events.rate[use].to_numpy(float)*events.mark[use].to_numpy(float))/entry.values[r,c]
    known = (events.time[use]<=entry.index[r]+4*H+pd.Timedelta(minutes=5)).to_numpy()
    out = []
    for value in (amount*known, amount):
        cash = np.zeros(entry.shape)
        np.add.at(cash,(r,c),value)
        out.append(cash)
    return out


def impact(trade, equity, adv, sigma, eta=.5):
    """Номинальная доля сделки, капитал и оборот в USDT, суточная волатильность."""
    if equity<=0 or (adv<=0).any() or not np.isfinite([trade,adv,sigma]).all():
        raise ValueError("Некорректные данные исполнения")
    part = np.abs(trade)*equity/adv
    return np.abs(trade)*eta*sigma*np.sqrt(part),part


def scenario(w,y,flow,adv,sigma,capital):
    prev = np.zeros(w.shape[1])
    equity = capital
    terms, fractions = [], []
    for i,(target,move,money,volume,risk) in enumerate(zip(w,y,flow,adv,sigma)):
        trade = abs(target-prev)
        cost,part = impact(trade,equity,volume,risk)
        fractions.extend(part[part>0])
        value = target*(1+move)
        if i==len(w)-1:
            closing,p = impact(value,equity,volume,risk)
            trade += abs(value)
            cost += closing
            fractions.extend(p[p>0])
        ret = target@(move+money)-.0005*trade.sum()-cost.sum()
        equity *= 1+ret
        if equity<=0:
            raise ValueError("Капитал исчерпан")
        prev = value/(1+ret)
        terms.append([4*trade.sum(),trade.sum(),cost.sum()*1e4,ret*1e4])
    return [*np.mean(terms,axis=0),equity/capital-1,*np.quantile(fractions,[.5,.95,1])]


def edge(mu,cov,y):
    width = np.ptp(mu,axis=1)*1e4
    numerical = np.array([optimize(m,c,np.zeros(len(m)),shortcut=False)[0]
                          for m,c in zip(mu,cov)])
    active = abs(numerical).sum(axis=1)>1e-6
    top = mu.argmax(axis=1)
    bottom = mu.argmin(axis=1)
    i = np.arange(len(top))
    spread = (y[i,top]-y[i,bottom])*1e4
    return dict(width=np.quantile(width,[0,.1,.5,.9,.99,1]), mean=width.mean(),
        above=(width>10).mean(),above2=(width>2).mean(),mismatch=int((active!=(width>10)).sum()),
        max_position=abs(numerical).sum(axis=1).max(), lag=np.corrcoef(width[1:],width[:-1])[0,1],
        realized=spread.mean(),hit=(spread>10).mean(),hist=np.histogram(width,bins=np.arange(0,12,.25))[0])


def accounting(root,df,events,positions):
    bars=pd.read_parquet(root/"bars.parquet")
    live=pd.read_parquet(root/"models.parquet").sort_index()
    pred=pd.read_parquet(root/"predictions.parquet")
    past,_=history(pred,live)
    mu=calibrate(past.ridge.unstack(),past.target.unstack())[0]["shrink"]
    y,entry,change=market(bars,mu.index)
    cov=covariance(bars,mu.index)[0]["shrink"]
    known,realized=multipliers(events,entry)
    out={"edge":edge(mu.values,cov,y.values)}
    out["edge"]["monthly"]=(mu.max(axis=1)-mu.min(axis=1)).groupby(mu.index.month).mean().values*1e4
    for bp in (1,5):
        old,_=allocate(mu.values,cov,change,y.values,cov[:,:,0],cost=bp*1e-4)
        new,_=allocate(mu.values,cov,change,y.values,cov[:,:,0],cost=bp*1e-4,known=known,realized=realized)
        item=dict(distance=abs(new-old).sum(axis=1).mean(),changed=(abs(new-old).max(axis=1)>1e-6).sum())
        for name,path in [("replay",old),("state",new)]:
            w=pd.DataFrame(path,index=y.index,columns=y.columns)
            book,item[name]=measure(w,y,entry,events)
            np.testing.assert_allclose((path*realized).sum(axis=1),book.funding,atol=1e-12)
        out["feedback"+str(bp)]=item
    adv,vol=[df[k].unstack().loc[y.index].values for k in ("adv","volatility")]
    for name in ("vol_equal","base","without","full"):
        w=positions[name]
        out["size_"+name]=[scenario(w.values,y.values,realized,adv,vol,10**p) for p in range(4,8)]
    stats={}
    for name in ("base","without"):
        w=positions[name]
        b,s=measure(w,y,entry,events)
        prev=(w*(1+y)).div(1+b.result,axis=0).shift().fillna(0)
        costs=(w-prev).abs()
        costs.iloc[-1]+=(w*(1+y)).abs().iloc[-1]
        pnl=w*(y+realized)-.0005*costs
        np.testing.assert_allclose(pnl.sum(axis=1),b.result,atol=1e-12)
        ret=b.result*1e4
        stats[name]=dict(month=ret.groupby(ret.index.month).mean().values,
            omit_month=[ret[ret.index.month!=m].mean() for m in range(1,13)],
            contribution=(pnl.mean()*1e4).to_dict(),trim=ret[ret.abs()<=ret.abs().quantile(.99)].mean(),
            gross_long=(w.clip(lower=0)*y).sum(axis=1).mean()*1e4,
            gross_short=(w.clip(upper=0)*y).sum(axis=1).mean()*1e4)
    stats["side_change"]=(np.sign(positions["base"])!=np.sign(positions["without"])).values.mean()
    stats["omit"]={}
    for symbol in y:
        sub=df[df.index.get_level_values(1)!=symbol]
        scores,_=fit_scores(sub,{k:SPECS[k] for k in ("base","without")})
        kept=events[events.symbol!=symbol]
        stats["omit"][symbol]=[measure(buffer(scores[k].unstack()),y.drop(columns=symbol),
            entry.drop(columns=symbol),kept)[1]["result"] for k in ("base","without")]
    out["ablation"]=stats
    return out
