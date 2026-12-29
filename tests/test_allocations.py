import numpy as np
import pandas as pd
import pytest

from crypto_alpha.calibration import calibrate, START, H
from crypto_alpha.optimization import optimize, risk, inverse
from crypto_alpha.portfolio import ledger


def test_known_optimum():
    mu = np.array([.01, -.01])
    c = np.eye(2)*.01
    w, err = optimize(mu, c, np.zeros(2), cost=.002)
    assert err < 1e-6
    np.testing.assert_allclose(w, [.08, -.08], atol=1e-6)
    for m in [np.zeros(2), np.ones(2), mu]:
        assert not optimize(m, c, np.zeros(2), .1)[0].any()
    assert abs(optimize(mu, c, w, .1)[0][0]-.08) < 1e-6


def test_beta_and_singular():
    beta = np.array([1., 0., 0.])
    w, _ = optimize(beta, np.ones((3,3)), np.zeros(3), beta=beta)
    assert w[0] == pytest.approx(.02, abs=1e-6)
    assert abs(w.sum()) < 1e-7 and abs(w).max() < .201 and abs(w).sum() < 1.000001
    with pytest.raises(ValueError):
        optimize(beta, -np.eye(3), w)


def test_risk():
    x = np.random.default_rng(42).normal(size=(400, 6))
    x[-1,0] = np.nan
    for method in ["sample","diag","long","shrink","ewma"]:
        assert np.linalg.eigvalsh(risk(x, method)).min() > 0
    np.testing.assert_allclose(risk(x,"sample"),np.cov(x[-180:-1].T))
    with pytest.raises(ValueError):
        risk(x[:10])
    w = inverse(np.array([-1]*3+[1]*3), np.diag([0,1,1,1,1,1]))
    assert np.isclose(w.sum(),0) and abs(w).max() <= .2


def test_calibration_clock():
    idx = pd.date_range(START-48*H, periods=420, freq="4h")
    x = pd.DataFrame(np.random.default_rng(42).normal(size=(420,10)),index=idx)
    y = x*.002
    a, _ = calibrate(x,y)
    y.loc[START-4*H:] *= -1
    x.loc[START+31*24*H:] *= -1
    b, _ = calibrate(x,y)
    for name in a:
        pd.testing.assert_frame_equal(a[name].loc["2024-01"],b[name].loc["2024-01"])
        assert abs(a[name].sum(axis=1)).max() < 1e-10


def test_partial_trade():
    idx = pd.date_range(START, periods=2, freq="4h")
    w = pd.DataFrame([[.3,-.3],[.2,-.2]], index=idx)
    book = ledger(w,w*0,0)
    np.testing.assert_allclose(book.turnover,[.6,.6])


def test_pagination(monkeypatch):
    from crypto_alpha import funding
    import json
    from urllib.parse import urlparse, parse_qs

    start = START.value//10**6
    calls = []

    def request(url):
        params = parse_qs(urlparse(url).query)
        calls.append(int(params["startTime"][0]))
        assert int(params["endTime"][0]) == start+1999
        return json.dumps([dict(symbol="BTCUSDT", fundingTime=t, fundingRate=".01",
                                markPrice="100") for t in range(calls[-1],min(start+1001,calls[-1]+1000))])
    monkeypatch.setattr(funding, "fetch", request)
    assert len(funding.settlements("BTCUSDT", START, START+pd.Timedelta(seconds=2))) == 1001
    assert calls == [start, start+1000]


def test_forecast_drift_and_future():
    from crypto_alpha.allocation import allocate
    x = np.array([[.001, -.001]]*5)
    c = np.array([np.eye(2)*.001]*5)
    move = np.zeros_like(x)
    w, _ = allocate(x,c,move,move,x)
    move[3:] = .02
    updated, _ = allocate(x,c,move,move,x)
    np.testing.assert_array_equal(updated[:3],w[:3])
    small, _ = allocate(x+1e-10,c,move,move,x)
    np.testing.assert_allclose(small,updated,atol=1e-6)


def test_mark_price_interval():
    from crypto_alpha.allocation import marked
    entry = pd.DataFrame({"BTCUSDT":[100.,100.]}, index=[START,START+4*H])
    events = pd.DataFrame(dict(symbol="BTCUSDT",rate=[.1,.01],low=98,high=102,open=100),
                          index=[START+H, START+5*H])
    middle, low, high = marked(events,entry)
    np.testing.assert_allclose(middle[:,0],[-.01,0])
    assert high[0,0] < middle[0,0] < low[0,0]


def test_maximum():
    from crypto_alpha.inference import maximum_test
    frame = pd.DataFrame(0., index=pd.date_range(START, periods=80, freq="4h"), columns=["a","b"])
    assert maximum_test(frame)==[0,1,0]


def test_bars_after_cutoff():
    from crypto_alpha.allocation import covariance
    idx = pd.date_range(START-1500*H, periods=1520, freq="h")
    bars = pd.MultiIndex.from_product([idx,list("ABC")], names=["hour","symbol"]).to_frame(index=False)
    bars["close"] = np.random.default_rng(42).uniform(.9,1.1,len(bars))
    before = covariance(bars, pd.DatetimeIndex([START,START+4*H]))[0]
    bars.loc[bars.hour >= START, "close"] = .9
    after = covariance(bars, pd.DatetimeIndex([START,START+4*H]))[0]
    for k in before:
        np.testing.assert_array_equal(before[k][0],after[k][0])
