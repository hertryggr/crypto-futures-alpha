"""Искусственные свечи охватывают границу января и февраля."""

import numpy as np
import pandas as pd
import pytest

from crypto_alpha.features import factors
from crypto_alpha.signal import chronological_split, evaluate, targets

T = pd.Timestamp("2024-02-01 04:00", tz="UTC")
H = pd.Timedelta(hours=1)


@pytest.fixture
def bars():
    return pd.DataFrame([
        dict(hour=T + h*H, symbol=s, close=100+(h+25)*i, open=200+(h+25)*i,
             quote_volume=50 if h == -1 else 10)
        for h in range(-25, 40) for i, s in enumerate("ABCDEF")
    ])


def test_exact_windows(bars):
    x = factors(bars, 280)
    assert x["momentum"].at[T, "B"] == pytest.approx(.24)
    assert x["reversal"].at[T, "B"] == pytest.approx(-np.log(124/123))
    expected = np.linalg.norm(np.diff(np.log(np.arange(100, 125))))
    assert x["volatility"].at[T, "B"] == pytest.approx(expected)
    assert x["relative_volume"].at[T, "B"] == 4
    assert x["relative_strength"].at[T, "B"] == pytest.approx(.24-.60)
    assert targets(bars).at[T, "B"] == pytest.approx(230/226-1)
    assert factors(bars, 281)["momentum"].loc[T].isna().all()
    bars.loc[bars.hour == T-25*H, "quote_volume"] = 34
    changed = factors(bars, 280)
    assert changed["relative_volume"].at[T, "B"] == pytest.approx(50/11-1)
    assert changed["momentum"].loc[T].notna().all()


def test_revisions_and_new_listing(bars):
    revised = bars.copy()
    revised.loc[revised.hour >= T, ["close", "quote_volume"]] = [5, 1]
    new = bars[(bars.hour >= T) & (bars.symbol == "F")].assign(symbol="G")
    after = factors(pd.concat([revised, new]), 1)
    for name, old in factors(bars, 1).items():
        pd.testing.assert_frame_equal(old.loc[:T], after[name].loc[:T, old.columns])
        assert after[name].loc[:T, "G"].isna().all()
    assert pd.notna(after["momentum"].at[T+25*H, "G"])


def test_trading_mask(bars):
    flags = pd.DataFrame([[True, True]], index=[T], columns=["A", "B"])
    x = factors(bars, 1, flags)["relative_strength"]
    assert x.at[T, "B"] == pytest.approx(.12)
    assert x.loc[T].count() == 2 and x.loc[T+H].isna().all()


@pytest.mark.parametrize("offset", [1, 5])
def test_missing_fill(bars, offset):
    reduced = bars[~((bars.hour == T+offset*H) & (bars.symbol == "A"))]
    row = evaluate(reduced, 1).set_index("cutoff").loc[T]
    assert row.status == "missing_target" and row.eligible == 6


def test_missing_history(bars):
    reduced = bars[~((bars.hour == T-4*H) & (bars.symbol == "A"))]
    for x in factors(reduced, 1).values():
        assert pd.isna(x.at[T, "A"])


def test_exit_on_boundary():
    times = pd.DatetimeIndex([T-6*H, T-5*H, T])
    assert chronological_split(times, T, T+10*H, T+20*H).tolist() == [
        "train", "purged", "validation"]


def test_summary(bars, tmp_path):
    import json
    from crypto_alpha.study import study

    bars.loc[bars.hour >= T, "quote_volume"] += bars.symbol.map(ord)
    config = dict(start=str(bars.hour.min()), end=str(bars.hour.max()+H),
                  symbols=list("ABCDEF"), min_quote_24h=1)
    manifest = dict(config=config, missing={}, sources=[])
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    bars.to_parquet(tmp_path/"bars.parquet")
    summary = study(tmp_path)
    assert summary["factors"]["momentum"]["ic"] == pytest.approx(1)
    assert summary["factors"]["reversal"]["ic"] == pytest.approx(-1)
    json.dumps(summary, allow_nan=False)
