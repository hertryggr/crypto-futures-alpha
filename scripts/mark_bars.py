"""Проверка свечей маркировочной цены в часы фактических выплат за 2024 год."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import tomllib

import pandas as pd
from crypto_alpha.archive import ROOT, archive, parse


def read(pair):
    symbol, month = pair
    key = month.strftime("%Y-%m")
    path = Path("data/funding") / f"{symbol}-fundingRate-{key}.zip"
    digest, filename = Path(str(path)+".CHECKSUM").read_text().split()
    if filename.lstrip("*") != path.name or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(path.name)
    rates = pd.read_csv(path)
    times = pd.to_datetime(rates.calc_time, unit="ms", utc=True)
    expected = pd.date_range(month, month+pd.offsets.MonthBegin(), freq="8h", inclusive="left")
    if not expected.equals(pd.DatetimeIndex(times.dt.floor("h"))) or rates.isna().any().any():
        raise ValueError(f"{path.name} — пересмотреть расписание выплат")
    raw, record = archive(symbol, key, cache, ROOT.replace("klines", "markPriceKlines"))
    bars = parse(raw, f"{symbol}-1h-{key}.csv", month)
    data = bars.loc[times.dt.floor("h"), ["low", "open", "high"]].copy()
    data.index = times
    return data.assign(symbol=symbol, rate=rates.last_funding_rate.to_numpy(), digest=record["sha256"])


if __name__ == "__main__":
    cache = Path("data/marks")
    cache.mkdir(parents=True, exist_ok=True)
    symbols = tomllib.loads(Path("configs/continuous.toml").read_text())["symbols"]
    months = pd.date_range("2024-01-01", periods=12, freq="MS", tz="UTC")
    try:
        with ThreadPoolExecutor(5) as pool:
            panel = pd.concat(pool.map(read, [(s, m) for s in symbols for m in months]))
        panel.to_parquet(cache/"events.parquet")
        print("::notice::"+json.dumps({"events": len(panel), "archives": panel.digest.nunique()}))
    except Exception as err:
        print(f"::error::{err}")
        raise
