import pandas as pd
import pytest
from crypto_alpha.archive import archive, ingest


def test_reject_future_before_request(tmp_path):
    with pytest.raises(ValueError):
        archive("BTCUSDT","2025-01",tmp_path)
    with pytest.raises(ValueError):
        ingest(dict(start="2024-01-01T00:00Z",end="2025-01-02T00:00Z"),tmp_path)

import numpy as np
from crypto_alpha.information import YEAR,H,guard,residuals,imbalance,funding_window,panel


def test_future_boundary():
    with pytest.raises(ValueError):
        guard([pd.Timestamp("2024-12-31 20:00Z")],5)


def test_lag_and_interval_change():
    t = pd.date_range(YEAR, periods=40,freq="h")
    ev = pd.DataFrame(dict(time=t[[0,8,16,24,28,30,32]],symbol="X",rate=.01))
    x,live = funding_window(ev,t,["X"],1)
    assert not live.iloc[0,0] and live.iloc[1,0]
    assert x.iloc[25,0]==.03 and x.iloc[31,0]==.05
    assert x.iloc[33,0]==.05
    ev.loc[6,"rate"]=.5
    later,_=funding_window(ev,t,["X"],1)
    pd.testing.assert_frame_equal(x.iloc[:33],later.iloc[:33])
    assert later.iloc[33,0]==.54


def test_signed_quote():
    q = pd.DataFrame([[4.,0.]])
    f = imbalance(pd.DataFrame([[3.,0.]]),q)
    assert f.iloc[0,0]==.5 and np.isnan(f.iloc[0,1])
    with pytest.raises(ValueError):
        imbalance(q*2,q)


def test_market_excludes_self_and_updates():
    x = np.arange(180)/1000
    df = pd.DataFrame(dict(a=2*x+.001,b=x,c=x,d=x))
    df.loc[170,"a"]+=.01
    df.loc[170,"d"]+=.03
    live = df.notna()
    live.loc[170,"d"]=False
    assert residuals(df,live).loc[170,"a"]==pytest.approx(.01)
    assert residuals(df,df.notna()).loc[170,"a"]==pytest.approx(-.01)


def sample():
    t = pd.date_range(YEAR-pd.Timedelta(days=30),periods=1000,freq="h")
    s = list("ABCDEFGH")
    b = pd.MultiIndex.from_product([t,s],names=["hour","symbol"]).to_frame(index=False)
    b["close"]=b["open"]=np.random.default_rng(42).uniform(99,101,len(b))
    b["quote_volume"]=1e6
    b["taker_buy_quote_volume"]=4e5
    e = b[b.hour.dt.hour%8==0][["hour","symbol"]].rename(columns={"hour":"time"}).copy()
    e["rate"]=.0001
    return b,e


def test_listing_gaps_and_future():
    b,e=sample()
    e=e[~((e.symbol=="A")&(e.time<YEAR))]
    d=panel(b,e,7)
    assert "A" not in d.loc[YEAR].index and "A" in d.loc[YEAR+4*H].index
    assert "H" not in d.loc[YEAR+4*H].index
    revised=b[~((b.symbol=="A")&(b.hour>=YEAR+9*H))].copy()
    revised.loc[revised.hour>=YEAR+8*H,"open"]=90
    changed=panel(revised,e,7)
    assert not changed.loc[YEAR+8*H].complete.any()
    pd.testing.assert_frame_equal(d.loc[:YEAR+8*H].drop(columns=["target","entry","complete"]),
                                  changed.loc[:YEAR+8*H].drop(columns=["target","entry","complete"]))
    assert "A" not in changed.loc[YEAR+12*H].index
    pytest.importorskip("sklearn")
    from crypto_alpha.comparison import fit_scores,BASE,EXTRA
    from crypto_alpha.models import buffer
    def decisions(df):
        pred=fit_scores(df,{"full":BASE+EXTRA})[0].full.unstack()
        return pred.loc[:YEAR+8*H],buffer(pred).loc[:YEAR+8*H]
    for old,new in zip(decisions(d),decisions(changed)):
        pd.testing.assert_frame_equal(old,new)


def test_analytic_rule_without_shortcut():
    from crypto_alpha.optimization import optimize
    for width in (.0004,.0009,.0012,.003):
        w,_=optimize(np.array([0,width]),np.eye(2)*.001,np.zeros(2),shortcut=False)
        assert bool(abs(w).sum()>1e-6)==(width>.001)


def test_capacity_units():
    pytest.importorskip("sklearn")
    from crypto_alpha.economics import impact
    trade=np.array([.1,-.1])
    cost,part=impact(trade,1e5,np.array([1e6,1e6]),np.array([.02,.02]))
    np.testing.assert_allclose(part,.01)
    np.testing.assert_allclose(cost,.0001)


def test_intervening_cash_and_future_feedback():
    pytest.importorskip("sklearn")
    from crypto_alpha.economics import multipliers,allocate
    t=pd.date_range(YEAR, periods=3,freq="4h")
    entry=pd.DataFrame(100.,index=t,columns=["A","B"])
    events=pd.DataFrame(dict(time=[YEAR+4*H,YEAR+5*H,YEAR+8*H],
                             symbol=["A","B","A"],rate=[.1,.2,.3],mark=[100]*3))
    known,real=multipliers(events,entry)
    np.testing.assert_allclose(known[0],[-.1,0])
    np.testing.assert_allclose(real[0],[-.1,-.2])
    mu=np.array([[.002,-.002],[.0015,-.0015],[.0015,-.0015]])
    z=np.zeros_like(mu)
    args=(mu,np.tile(np.eye(2)*.001,(3,1,1)),z,z,z)
    a=allocate(*args,known=known,realized=real)[0]
    known[1,0]=real[1,0]=0
    b=allocate(*args,known=known,realized=real)[0]
    np.testing.assert_allclose(a[:2],b[:2])
    assert np.abs(a[2]-b[2]).sum()>1e-4


def test_unit_cash_in_changing_cohort():
    pytest.importorskip("sklearn")
    from crypto_alpha.additional import units
    from crypto_alpha.replay import payments
    w=pd.DataFrame([[.5,-.5,0.]],columns=list("ABC"),index=[YEAR])
    p=pd.DataFrame([[10.,20.,np.nan]],columns=w.columns,index=w.index)
    ev=pd.DataFrame(dict(time=[YEAR+3*H]*3,symbol=list("ABC"),
                         mark=[11.,19.,1.],rate=[.01,.01,.5]))
    cash=payments(w,p,units(ev))
    np.testing.assert_allclose(cash,[[.00475,.0055]])
    pd.testing.assert_frame_equal(cash,payments(w,p,ev))
    with pytest.raises(ValueError):
        payments(w,p*0,units(ev))


def test_training_only_name_cannot_expand_execution_table():
    pytest.importorskip("sklearn")
    from crypto_alpha.comparison import fit_scores, BASE, buffer, measure
    bars,events=sample()
    bars["quote_volume"]+=np.arange(len(bars))
    df=panel(bars,events)
    df=df[~((df.index.get_level_values(0)>=YEAR)&(df.index.get_level_values(1)=="H"))]
    scores=fit_scores(df,{"base":BASE})[0]
    val=df.loc[scores.index]
    val=val[val.complete]
    w=buffer(scores.base.unstack()).loc[val.index.unique(level=0)]
    flow=events[(events.time>=YEAR)&(events.symbol!="H")].assign(unit=.001)
    assert "H" in df.entry.unstack() and "H" not in w
    b,_=measure(w,val.target.unstack(),val.entry.unstack(),flow)
    assert np.isfinite(b.result).all()


def test_published_comparisons():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]/"reports"
    d=json.loads((root/"information.json").read_text())
    rows=[v for v in d.values() if isinstance(v,dict) and "result" in v]
    assert len(rows)==80
    for v in rows:
        assert v["received"]-v["paid"]==pytest.approx(v["funding"],abs=1e-6)
        assert v["gross"]-v["cost"]+v["funding"]==pytest.approx(v["result"],abs=1e-6)
        assert v["turnover"]*5==pytest.approx(v["cost"],abs=1e-6)
    assert d["matched_full"]["n"]==d["wide_sample"]["n"]==2193
    assert len(d["lost_symbols"])==2
