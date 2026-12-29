import numpy as np
import pandas as pd
from crypto_alpha.models import BASE, buffer, design, predict


def test_future():
    dates = pd.date_range("2023-01-01", periods=30, freq="4h", tz="UTC")
    idx = pd.MultiIndex.from_product([dates, range(10)])
    x = pd.DataFrame(np.random.default_rng(42).normal(size=(300,4)),index=idx,columns=BASE)
    y = x.momentum.copy()
    fit = dates[20]
    def run(a):
        return predict(design(x,"ridge"), y, fit, dates[20:23], "ridge", a)
    p, info = run(.1)
    assert info["last"] == str(dates[18]) and np.isclose(info["effective"],19)
    assert not p.equals(run(1)[0])
    x.loc[dates[24]:] *= -5
    y.iloc[190:] += 30
    q, state = run(.1)
    assert p.equals(q) and state == info
    assert design(x,"no_reversal").shape[1] == 3
    assert np.isclose(design(x,"ridge").iloc[:10].momentum.mean(),.55)


def test_buffer():
    x = pd.DataFrame([range(10), [0,1,3,2,4,5,6,7,8,9]])
    w = buffer(x)
    assert w.iloc[0].equals(w.iloc[1])
    assert np.allclose(w.abs().sum(axis=1),1)


def test_sample_weights_and_missing():
    dates = pd.date_range("2023-01-01", periods=5, freq="4h", tz="UTC")
    idx = pd.MultiIndex.from_product([dates, range(10)])
    x = pd.DataFrame(1., index=idx, columns=BASE).drop(index=(dates[0], 0))
    x.loc[dates[1], "momentum"] = 3
    y = x.momentum.copy()
    _, state = predict(x, y, dates[3], dates[3:], "raw", .1)
    assert np.isclose(state["mean"][0], 2)
    x.iloc[0, 0] = np.nan
    assert pd.isna(design(x, "ridge").iloc[0, 0])


def test_retention_is_causal():
    rng = np.random.default_rng(42)
    scores = pd.DataFrame(rng.normal(size=(50, 10)))
    w = buffer(scores)
    scores.iloc[25:] *= -1
    pd.testing.assert_frame_equal(w.iloc[:25], buffer(scores).iloc[:25])
    assert np.allclose(w.sum(axis=1), 0)
    assert w.ne(0).sum(axis=1).eq(6).all()


def test_matched_validation():
    from pathlib import Path
    import json
    d = json.loads(Path("reports/models.json").read_text())
    assert d.pop("selection")["n"] == 2195
    assert len(d) == 18
    assert all(len(v["monthly"]) == 12 and len(v["profile"]) == 10 for v in d.values())


def test_buffer_eligibility():
    x = pd.DataFrame([range(10)]*6, dtype=float)
    for i, size in enumerate([10, 9, 8, 7, 6, 5]):
        x.iloc[i, size:] = np.nan
    w = buffer(x)
    assert w.ne(0).sum(axis=1).tolist() == [6, 6, 4, 4, 4, 0]
    assert not (w.ne(0) & x.isna()).any().any()
    assert np.allclose(w.sum(axis=1), 0)
    assert np.allclose(w.abs().sum(axis=1)[:-1], 1)


def test_buffer_tie_and_gap():
    x = pd.DataFrame([range(10), [0,1,3,2,4,5,6,7,8,9]],
                     index=pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True))
    assert buffer(x).iloc[1, 2] == 0
    x[:] = 1
    pd.testing.assert_frame_equal(buffer(x), buffer(x[x.columns[::-1]])[x.columns])
