"""Проверяем интервалы выплат без подстановки приблизительных цен."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import io
import json
import tomllib
from urllib.error import HTTPError

import numpy as np
import pandas as pd
from crypto_alpha.archive import fetch

config = tomllib.loads(Path("configs/continuous.toml").read_text())
months = pd.date_range(config["start"], config["end"], freq="MS", inclusive="left")
root = Path("data/funding")
root.mkdir(parents=True, exist_ok=True)


def read(pair):
    symbol, month = pair
    name = f"{symbol}-fundingRate-{month:%Y-%m}.zip"
    url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/{name}"
    path = root/name
    checksum = root/(name+".CHECKSUM")
    try:
        if not checksum.exists():
            checksum.write_bytes(fetch(url+".CHECKSUM"))
        digest, filename = checksum.read_text().split()
        data = path.read_bytes() if path.exists() else fetch(url)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    if filename.lstrip("*") != name or sha256(data).hexdigest() != digest:
        raise ValueError(name)
    if not path.exists():
        path.write_bytes(data)
    df = pd.read_csv(io.BytesIO(data), compression="zip")
    df.index = pd.to_datetime(df.calc_time, unit="ms", utc=True)
    if (not df.index.is_monotonic_increasing or not df.index.is_unique or
            not np.isfinite(df.last_funding_rate).all() or
            not (df.index.strftime("%Y-%m") == month.strftime("%Y-%m")).all()):
        raise ValueError(name)
    return df


report = {}
with ThreadPoolExecutor(6) as pool:
    for s in config["symbols"]:
        parts = list(pool.map(read, [(s, m) for m in months]))
        missing = [str(m.date()) for m, p in zip(months, parts) if p is None]
        if len(missing) == len(parts):
            report[s] = {"missing": missing}
            continue
        df = pd.concat(parts)
        error = df.index.to_series().diff().dt.total_seconds()/3600 - df.funding_interval_hours
        for t in error.index[error.abs() > 1/60]:
            print(f"::notice::{s} {t} interval {df.loc[t, 'funding_interval_hours']} error hours {error[t]}")
        report[s] = dict(events=len(df), missing=missing,
                         intervals=df.funding_interval_hours.value_counts().to_dict(),
                         first=str(df.index.min()), last=str(df.index.max()),
                         mismatch=int((error.abs() > 1/60).sum()),
                         range=[df.last_funding_rate.min(), df.last_funding_rate.max()])
print("::notice::"+json.dumps({"funding":report}))
