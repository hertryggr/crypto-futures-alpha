import pandas as pd
import pytest
from crypto_alpha.inference import folds, bootstrap
from crypto_alpha.portfolio import ledger, weights


def test_blocks_and_purging():
    fit = pd.Timestamp("2024-02-01", tz="UTC")
    h = pd.Timedelta(hours=1)
    times = pd.DatetimeIndex([fit-6*h, fit-5*h, fit, fit+8*h])
    _, train, predict = next(folds(times, fit, fit+13*h))
    assert list(train) == [times[0]] and list(predict) == [fit]
    data = pd.DataFrame({"a": [1., 2., 4., 3.]}, index=times)
    data["b"] = data.a+1
    ci = bootstrap(data, 1, 2000, 42)
    assert (ci.loc["b"]-ci.loc["a"]).tolist() == pytest.approx([1, 1])
    pd.testing.assert_frame_equal(ci, bootstrap(data, 1, 2000, 42))


def test_drift():
    times = pd.date_range("2022-01-01", periods=2, freq="4h", tz="UTC")
    w = weights(pd.DataFrame([[1, 2, 3]]*2, index=times))
    assert w.sum(axis=1).eq(0).all() and w.abs().sum(axis=1).eq(1).all()
    y = pd.DataFrame([[0, 0, .2], [0, 0, 0]], index=times)
    result = ledger(w, y, 10)
    assert result.iloc[0].after == pytest.approx(.099)
    assert result.iloc[1].turnover == pytest.approx(1+.1/1.099)
    assert result.iloc[1].after == pytest.approx(-.001*result.iloc[1].turnover)


def test_rank_spread_divergence():
    from crypto_alpha.continuous import metrics
    x = pd.DataFrame([[1, 2, 3, 4, 5, 6]])
    y = pd.DataFrame([[.5, -.01, 0, .01, .02, .03]])
    ic, spread = metrics(x, y)
    assert ic.iloc[0] > 0 and spread.iloc[0] < 0
    assert spread.iloc[0] == pytest.approx(-2200)
    assert (weights(x)*y).sum(axis=1).iloc[0] == pytest.approx(-.11)


def test_funding_boundary_and_sign(monkeypatch):
    from crypto_alpha import funding
    import json
    times = pd.date_range("2022-01-01", periods=3, freq="4h", tz="UTC")
    page = [dict(symbol="BTCUSDT", fundingTime=t.value//10**6,
                 fundingRate=".001", markPrice="100") for t in times]
    monkeypatch.setattr(funding, "fetch", lambda url: json.dumps(page))
    events = funding.settlements("BTCUSDT", times[0], times[-1]+pd.Timedelta(hours=1))
    for q in (-2, 2):
        assert funding.cashflow(events, times, times[0], times[1], q) == pytest.approx(-q*.1)
    with pytest.raises(ValueError):
        funding.cashflow(events.iloc[:1], times, times[0], times[1], 2)


def test_liquidity_tie_and_future():
    from crypto_alpha.features import eligibility
    panel = pd.DataFrame(1., index=range(26), columns=["C", "A", "B"])
    panel.loc[25, "C"] = 100
    active = eligibility(panel, panel, 1, limit=1)
    assert active.loc[24, "A"] and active.loc[25, "C"]
    assert active.sum().sum() == 2
