import numpy as np
import pandas as pd
import pytest

from crypto_alpha.final import GRID, FIRST, END, H, calibrate, book
from crypto_alpha.information import final_panel, panel


def test_final_clock():
    assert GRID[0]==FIRST and GRID[-1]+6*H<END<=GRID[-1]+10*H
    frame = pd.DataFrame(dict(hour=[FIRST],time=[FIRST]))
    with pytest.raises(ValueError):
        panel(frame,frame)
    with pytest.raises(ValueError):
        final_panel(frame.assign(hour=END),frame)


def test_no_retrospective_exit():
    w = pd.DataFrame({"BTCUSDT":[.5,.5],"X":[-.5,-.5]}, index=GRID[:2])
    entry = w*0+1
    y = w*0
    y.iloc[1,0] = np.nan
    record, r = book(w,entry,y,None,1)
    assert record["gap"]["loss10"]==.05
    assert record["turnover"]==1 and r.iloc[0]==-5
    assert record["funding_bp"] is None


def test_purge_calibration():
    p = pd.DataFrame([[1,-1]]*3,index=[FIRST-6*H,FIRST-5*H,FIRST])
    y = p.copy()
    y.iloc[1:] *= -5
    assert calibrate(p,y).iloc[0,0]==pytest.approx(1/1.1)


def test_settlement_and_terminal_fee():
    w = pd.DataFrame({"BTCUSDT":[.5,.5],"X":[-.5,-.5]},index=GRID[:2])
    events = pd.DataFrame(dict(time=[FIRST+5*H],symbol=["BTCUSDT"],rate=[.01],mark=[2.]))
    row,_ = book(w,w*0+1,w*0,events,1)
    assert row["paid_bp"]==pytest.approx(50)
    assert row["turnover"]>1


def test_published_final():
    from pathlib import Path
    from hashlib import sha256
    import json
    root = Path("reports")
    audit = json.loads((root/"audit_2025.json").read_text())
    marks = json.loads((root/"marks_2025.json").read_text())
    assert sum(x["bars"]["n"] for x in audit["coverage"].values())==292450
    assert sum(x["rates"]["n"] for x in audit["coverage"].values())==marks["n"]==37739
    for market in ("ten","wide"):
        d = json.loads((root/f"net_{market}_2025.json").read_text())
        old = json.loads((root/f"{market}_2025.json").read_text())
        assert d["adjusted"] and not old["adjusted"]
        assert d["marks"]==marks["marks"]
        assert d["audit"]==sha256(json.dumps(audit,sort_keys=True).encode()).hexdigest()
        assert d["solver"]["errors"]==d["solver"]["above"]==0
        assert d["solver"]["solved"]==sum(d["width"].values())==len(GRID)
        assert all(sum(x.values())==len(GRID) for x in d["exclusions"].values())
        for lag in ("1","2"):
            rows = d[lag]["rows"]
            assert rows["opt"]["exposure"]==0
            assert rows["ridge"]["n_ic"]==len(GRID)-len(d[lag]["missing"])
            for name,r in rows.items():
                previous = old[lag]["rows"][name]
                assert r["gap"]==previous["gap"]
                assert r["gross_bp"]==previous["gross_bp"]
                assert r.get("monthly")==previous.get("monthly")
                assert r["funding_bp"]==pytest.approx(r["received_bp"]-r["paid_bp"],abs=1e-7)
                assert r["cost_bp"]==pytest.approx(5*r["turnover"])
                assert r["return_bp"]==pytest.approx(r["gross_bp"]+r["funding_bp"]-r["cost_bp"],abs=1e-6)
                assert r["total"]==pytest.approx(r["curve"][-1]-1,abs=1e-7)
                assert r["costs"]["5"]==[r["return_bp"],r["total"]]
                if r["gap"]:
                    assert market=="wide" and r["gap"]["names"]==["EOSUSDT"]
                    assert r["n"] in (841,842)
                else:
                    assert r["n"]==len(GRID)
            for metric in ("ic","bp"):
                key = "ridge_"+metric+"-momentum"
                if metric=="ic" or market=="ten":
                    field = "ic" if metric=="ic" else "return_bp"
                    assert d[lag]["intervals"][key][0]==pytest.approx(
                        rows["ridge"][field]-rows["momentum"][field],abs=1e-6)


def test_export_pagination_and_duplicate(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import export_2025 as api
    t = api.START
    symbol = "BTCUSDT"
    page = [dict(symbol=symbol,fundingTime=t+3600000*i,fundingRate="0") for i in range(1000)]
    urls = []
    def request(url):
        urls.append(url)
        return page if len(urls)==1 else []
    monkeypatch.setattr(api,"request",request)
    rows = api.download(symbol)
    assert rows[-1][-1] is None
    assert f"startTime={rows[-1][0]+1}" in urls[-1]
    monkeypatch.setattr(api,"request",lambda url: page[:1]*2)
    with pytest.raises(ValueError):
        api.download(symbol)
