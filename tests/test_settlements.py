"""Проверка данных и начисления выплат на границе смены позиций."""
from decimal import Decimal
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from crypto_alpha import funding
from crypto_alpha.portfolio import ledger
from crypto_alpha.settlement_data import (
    YEAR, load_export, pack_prices, price_hash, rate_hashes, unpack_prices,
)


def test_pagination_and_empty_prices(monkeypatch):
    first = YEAR.value//10**6
    calls = []

    def fetch(url):
        calls.append(url)
        start = 1000*(len(calls)-1)
        return json.dumps([dict(symbol="BTC", fundingTime=first+i, fundingRate="0.001",
                                markPrice="" if i<1000 else "13") for i in range(start,min(1001,start+1000))])
    monkeypatch.setattr(funding,"fetch",fetch)
    result = funding.settlements("BTC",YEAR,YEAR+pd.Timedelta(seconds=2))
    assert f"startTime={first+1000}&endTime={first+1999}" in calls[1]
    assert result.mark.isna().sum() == 1000 and result.mark.iloc[-1] == 13


@pytest.mark.parametrize("price",["0","-1","NaN","inf"])
def test_invalid_api_price(monkeypatch,price):
    event = dict(symbol="BTC", fundingTime=YEAR.value//10**6, fundingRate=".01",markPrice=price)
    monkeypatch.setattr(funding,"fetch",lambda url:json.dumps([event]))
    with pytest.raises(ValueError):
        funding.settlements("BTC",YEAR,YEAR+pd.Timedelta(hours=1))


def exported(tmp_path, rows):
    path = tmp_path/"data.zip"
    with ZipFile(path,"w") as z:
        z.writestr("BTC.csv","time,rate,mark,symbol\n"+rows)
    return load_export(path,["BTC"])[0]


ROW = "2024-01-01 08:00:00.006000+00:00,1e-4,10.00000001,BTC\n"


@pytest.mark.parametrize("rows",[ROW+ROW,ROW.replace("BTC","ETH"),ROW.replace("1e-4","nan"),
    ROW.replace("2024","2025"),ROW.replace("10.00000001","0"),ROW.replace("006000","006001"),
    ROW.replace("+00:00",""),ROW.replace(",BTC",",BTC,")])
def test_bad_export(tmp_path, rows):
    with pytest.raises(ValueError):
        exported(tmp_path, rows)


def test_import_and_transport(tmp_path):
    data = exported(tmp_path,ROW+"2022-01-01 00:00:00+00:00,0.0001,,BTC\n")
    assert pd.isna(data.mark.iloc[0])
    assert rate_hashes(data) != rate_hashes(data.assign(rate=Decimal(".00010001")))
    assert rate_hashes(data) != rate_hashes(data.assign(time=data.time+pd.Timedelta(milliseconds=1)))
    current = data[data.time>=YEAR]
    vector = pack_prices(current)
    schedule = current.drop(columns="mark")
    assert unpack_prices(schedule,vector,price_hash(current))[current.columns].equals(current)
    with pytest.raises(ValueError):
        unpack_prices(schedule,vector,price_hash(current.assign(mark=10.)))
    with pytest.raises(ValueError):
        unpack_prices(data,vector,price_hash(current))


def test_boundary_and_turnover():
    pytest.importorskip("sklearn")
    from crypto_alpha.replay import payments
    t = pd.date_range(YEAR, periods=2, freq="4h")
    w = pd.DataFrame([[.5,-.5],[-.5,.5]],index=t,columns=["A","B"])
    entry = w*0+100
    events = pd.DataFrame(dict(time=YEAR+pd.to_timedelta([1,5,5,6],unit="h"),
                               symbol=["A","A","B","A"], mark=[100,110,80,120],
                               rate=[.2,.01,.01,-.02]))
    cash = payments(w,entry,events)
    np.testing.assert_allclose(cash, [[.004,.0055],[0,.012]])
    book = ledger(w,w*0,5,cash)
    assert book.net.iloc[0] == pytest.approx(-.002)
    assert book.turnover.iloc[1] == pytest.approx(2+1/.998)
    changed = events.copy()
    changed.loc[3,"rate"] = .01
    updated = ledger(w,w*0,5,payments(w,entry,changed))
    pd.testing.assert_series_equal(updated.iloc[0],book.iloc[0])
    assert updated.received.iloc[1] == pytest.approx(.006)
    with pytest.raises(ValueError):
        payments(w,entry,events.assign(mark=np.nan))
    with pytest.raises(ValueError):
        ledger(w,w*0,5,cash.iloc[::-1])


def test_complete_schedule_required(tmp_path):
    from crypto_alpha.settlement_data import verify_current
    events = exported(tmp_path,ROW+ROW.replace("08:00","16:00"))
    manifest = dict(rates2024=rate_hashes(events), marks2024=price_hash(events))
    verify_current(events, manifest)
    for broken in [events.iloc[:1], events.assign(rate=Decimal("0")), events.assign(mark=10.)]:
        with pytest.raises(ValueError):
            verify_current(broken, manifest)


def test_published_manifest():
    from pathlib import Path
    import tomllib
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root/"reports/settlements.json").read_text())
    symbols = tomllib.loads((root/"configs/continuous.toml").read_text())["symbols"]
    for field in ("rates", "rates2024", "coverage"):
        assert set(manifest[field]) == set(symbols)
    for symbol in symbols:
        assert manifest["coverage"][symbol]["years"]["2024"] == [1098,1098]
    assert len(manifest["marks2024"]) == 64


def test_published_ledger():
    from pathlib import Path
    results = json.loads((Path(__file__).resolve().parents[1]/"reports/exact.json").read_text())
    rows = [r for r in results.values() if "net" in r]
    assert len(rows) == 86
    for r in rows:
        assert r["received"] >= 0 and r["paid"] >= 0
        assert r["received"]-r["paid"] == pytest.approx(r["funding"],abs=1e-7)
        assert r["turnover"]*5 == pytest.approx(r["cost"],abs=1e-7)
        assert r["net"] == pytest.approx(r["gross"]-r["cost"]+r["funding"],abs=1e-7)
        assert r["net"] == r["scenarios"][2]
        assert r["drawdown"] <= min(0,r["total"])
