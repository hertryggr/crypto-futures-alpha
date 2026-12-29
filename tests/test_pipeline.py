"""Все цены и архивы в тестах искусственные."""
import hashlib
import io
import json
import zipfile
from urllib.error import HTTPError

import pandas as pd
import pytest

from crypto_alpha import archive as a
from crypto_alpha.signal import evaluate, scores, targets

START = pd.Timestamp("2024-01-01", tz="UTC")
NAME = "BTCUSDT-1h-2024-01.csv"


def candle(h, p=100):
    t = START.value // 10**6 + h * a.HOUR
    return [t, p, p+1, p-1, p, 10, t+a.HOUR-1, p*10, 4, 1, p, 0]


def pack(rows, name=NAME):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(zipfile.ZipInfo(name), "\n".join(",".join(map(str, r)) for r in [a.FIELDS, *rows]))
    return buf.getvalue()


@pytest.mark.parametrize("hours", [[0, 0], [1, 0], [-1]])
def test_clock(hours):
    with pytest.raises(ValueError):
        a.parse(pack([candle(h) for h in hours]), NAME, START)


@pytest.mark.parametrize("field,value", [(0, 1), (6, 1), (2, 98), (3, 0), (5, -1),
                                         (7, "inf"), (8, 1.5), (9, 20), (4, "nan")])
def test_bad_row(field, value):
    row = candle(0)
    row[field] = value
    with pytest.raises(ValueError):
        a.parse(pack([row]), NAME, START)


def test_archive_to_diagnostics(tmp_path, monkeypatch):
    symbols = [s+"USDT" for s in "ABCDEF"]

    def fake(url):
        symbol = url.split("/")[-3]
        name = NAME.replace("BTCUSDT", symbol)
        blob = pack([candle(h, 100 + h * symbols.index(symbol))
                     for h in range(50) if h != 2], name)
        if url.endswith(".CHECKSUM"):
            return (hashlib.sha256(blob).hexdigest()+"  "+name.replace(".csv", ".zip")).encode()
        return blob

    monkeypatch.setattr(a, "fetch", fake)
    cfg = dict(symbols=symbols, start="2024-01-01T01:00Z", end="2024-01-03T00:00Z")
    bars = a.ingest(cfg, tmp_path)
    assert len(bars) == 46*6 and bars.hour.is_monotonic_increasing
    assert json.loads((tmp_path/"manifest.json").read_text())["missing"]["AUSDT"] == [
        "2024-01-01 02:00:00+00:00"]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path/"bars.parquet"), bars)
    monkeypatch.setattr(a, "fetch", lambda _: pytest.fail("cache miss"))
    again = a.ingest(cfg, tmp_path)
    pd.testing.assert_frame_equal(evaluate(bars, 0), evaluate(again, 0))
    next((tmp_path/"raw").glob("*.zip")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Integrity"):
        a.ingest(cfg, tmp_path)


@pytest.fixture
def panel():
    return pd.DataFrame([
        dict(hour=START+pd.Timedelta(hours=h), symbol=s, open=100+i*h,
             close=101+i*h, quote_volume=100)
        for h in range(60) for i, s in enumerate("ABCDEF")
    ])


T = START + pd.Timedelta(hours=28)


def test_timing_and_ranks(panel):
    assert scores(panel, 2400).at[T, "B"] == pytest.approx(128/104-1)
    assert scores(panel, 2401).loc[T].isna().all()
    assert targets(panel).at[T, "B"] == pytest.approx(133/129-1)
    row = evaluate(panel, 0).set_index("cutoff").loc[T]
    assert row.ic == pytest.approx(1)
    r = [4*i/(100+29*i) for i in range(6)]
    assert row.spread == pytest.approx((r[4]+r[5]-r[0]-r[1])/2)


def test_future_mutation(panel):
    changed = panel.copy()
    changed.loc[changed.hour >= T, ["open", "close", "quote_volume"]] = [5, 2, 0]
    pd.testing.assert_frame_equal(scores(panel, 1).loc[:T], scores(changed, 1).loc[:T])
    assert targets(panel).at[T, "B"] != targets(changed).at[T, "B"]


def test_gap(panel):
    gap = panel[panel.hour != T-pd.Timedelta(hours=6)]
    assert scores(gap, 0).loc[T].isna().all()
    partial = panel[~((panel.hour == T+pd.Timedelta(hours=1)) & (panel.symbol == "A"))]
    row = evaluate(partial, 0).set_index("cutoff").loc[T]
    assert row.eligible == 6 and row.status == "missing_target" and pd.isna(row.ic)


def test_throttle(monkeypatch):
    waits = []
    monkeypatch.setattr(a.time, "sleep", waits.append)
    replies = iter([HTTPError("url", 429, "", {"Retry-After": "9"}, None), io.BytesIO(b"ok")])

    def request(*args, **kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(a, "urlopen", request)
    assert a.fetch("url") == b"ok" and waits == [0.5, 9, 0.5]


def test_purge():
    from crypto_alpha.signal import chronological_split

    times = pd.date_range(START, periods=9, freq="4h")
    split = chronological_split(times, times[3], times[6], times[-1]+pd.Timedelta(hours=5))
    assert split.tolist() == ["train", "train", "purged", "validation", "validation",
                              "purged", "test", "test", "purged"]


def test_month_boundary():
    feb = START + pd.offsets.MonthBegin()
    jan = a.parse(pack([candle(743)]), NAME, START)
    following = a.parse(pack([candle(744)]), NAME, feb)
    assert following.index[0] - jan.index[0] == pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="month"):
        a.parse(pack([candle(744)]), NAME, START)


def test_quote_consistency():
    row = candle(0)
    row[7] = 1050
    with pytest.raises(ValueError, match="quote"):
        a.parse(pack([row]), NAME, START)


def test_quarantine_requires_anomaly():
    row = candle(0)
    with pytest.raises(ValueError):
        a.parse(pack([row]), NAME, START, (row[0],))
    row[7] = 1050
    kept = a.parse(pack([row, candle(1)]), NAME, START, (row[0],))
    assert kept.open_time.tolist() == [candle(1)[0]]
