"""Месячные архивы Binance. Время в UTC, правая граница исключена."""

import hashlib
import io
import json
import logging
import re
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = "https://data.binance.vision/data/futures/um/monthly/klines"
FIELDS = ("open_time open high low close volume close_time quote_volume count "
          "taker_buy_volume taker_buy_quote_volume ignore").split()
HOUR = 3_600_000


def fetch(url: str) -> bytes:
    """До четырёх попыток с учётом паузы Retry-After в секундах."""
    for attempt in range(4):
        time.sleep(0.5)
        delay = 2 ** attempt
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            retry = exc.headers.get("Retry-After")
            if retry:
                if not retry.isdigit():
                    raise
                delay = max(delay, int(retry))
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
        logging.warning("Retrying %s in %ds", url, delay)
        time.sleep(delay)
    raise RuntimeError("unreachable")


def archive(symbol: str, month: str, cache: Path, root: str = ROOT) -> tuple[bytes, dict]:
    if not re.fullmatch(r"202[234]-[01][0-9](?:-[0-3][0-9])?", month):
        raise ValueError("Разрешены только архивы 2022–2024 годов")
    name = f"{symbol}-1h-{month}.zip"
    url = f"{root}/{symbol}/1h/{name}"
    path = cache / name
    meta = path.with_suffix(".json")
    if meta.exists() and path.exists():
        record = json.loads(meta.read_text())
        data = path.read_bytes()
    else:
        logging.info("Downloading %s", url)
        digest, filename = fetch(url + ".CHECKSUM").decode().split()
        if filename.lstrip("*") != name:
            raise ValueError("Unexpected checksum filename")
        data = fetch(url)
        record = dict(url=url, sha256=digest, retrieved=datetime.now(timezone.utc).isoformat())
    if record["url"] != url or hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Integrity failure for {name}")
    if not (meta.exists() and path.exists()):
        path.write_bytes(data)
        meta.write_text(json.dumps(record))
    return data, record


def parse(data: bytes, name: str, month: pd.Timestamp,
          quarantine: tuple[int, ...] | None = ()) -> pd.DataFrame:
    """Проверяем весь архив до отбора нужных дат."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.namelist() != [name]:
            raise ValueError("Unexpected archive contents")
        rows = z.read(name).decode("utf-8-sig").splitlines()
    if rows and rows[0].split(",") == FIELDS:
        rows.pop(0)
    if not rows or any(row.count(",") != 11 for row in rows):
        raise ValueError("Invalid column count or empty archive")
    raw = pd.DataFrame([row.split(",") for row in rows], columns=FIELDS)
    for field in ("open_time", "close_time", "count"):
        if not raw[field].str.fullmatch("[0-9]+").all():
            raise ValueError(field)
    df = raw.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df).all().all() or (df < 0).any().any():
        raise ValueError("Invalid numeric value")
    t = df.open_time
    if t.duplicated().any() or not t.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered candle")
    if (t % HOUR != 0).any() or (df.close_time != t + HOUR - 1).any():
        raise ValueError("Unexpected candle boundaries")
    df.index = pd.to_datetime(t, unit="ms", utc=True).rename("hour")
    if df.index.min() < month or df.index.max() >= month + pd.offsets.MonthBegin():
        raise ValueError("Wrong archive month")
    if ((df.low <= 0) | (df.low > df[['open', 'close']].min(axis=1))
            | (df.high < df[['open', 'close']].max(axis=1))
            | (df.taker_buy_volume > df.volume)
            | (df.taker_buy_quote_volume > df.quote_volume)).any():
        raise ValueError(f"{name} Invalid OHLCV")
    # Для линейного контракта оборот равен сумме произведений цен на объёмы сделок.
    rejected = pd.Series(False, index=df.index)
    for size, quote in [(df.volume, df.quote_volume),
                        (df.taker_buy_volume, df.taker_buy_quote_volume)]:
        tolerance = 1e-8 + quote * 1e-10
        rejected |= (quote < df.low * size - tolerance) | (quote > df.high * size + tolerance)
    if quarantine is not None and tuple(df.open_time[rejected]) != tuple(quarantine):
        raise ValueError(f"{name} inconsistent quote volume or unexpected vendor revision")
    clean = df.loc[~rejected].drop(columns=["ignore"])
    clean.attrs["quarantine"] = tuple(df.open_time[rejected])
    return clean


def boundary(value: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value).tz_convert("UTC")
    if stamp != stamp.floor("h"):
        raise ValueError("Expected whole UTC hour")
    return stamp


def ingest(config: dict, out: Path) -> pd.DataFrame:
    start, end = map(boundary, (config["start"], config["end"]))
    if start.year < 2022 or end > pd.Timestamp("2025-01-01", tz="UTC"):
        raise ValueError("Период вне исследовательской выборки")
    symbols = config["symbols"]
    if (start >= end or not symbols or len(set(symbols)) != len(symbols)
            or any(not re.fullmatch("[A-Z0-9]+USDT", s) for s in symbols)):
        raise ValueError("Invalid range or symbols")
    cache = out / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    grid = pd.date_range(start, end, freq="h", inclusive="left")
    months = pd.date_range(start.normalize().replace(day=1), grid[-1], freq="MS")
    sources, frames, gaps = [], [], {}
    for symbol in symbols:
        chunks = []
        for month in months:
            key = month.strftime("%Y-%m")
            data, record = archive(symbol, key, cache)
            filename = f"{symbol}-1h-{key}.csv"
            exclusions = config.get("quarantine", {}).get(filename, ())
            chunks.append(parse(data, filename, month, exclusions))
            sources.append(record)
        frame = pd.concat(chunks).loc[lambda x: x.index.isin(grid)]
        gaps[symbol] = list(map(str, grid.difference(frame.index)))
        logging.info("%s: %d observed, %d missing", symbol, len(frame), len(gaps[symbol]))
        frames.append(frame.assign(symbol=symbol))
    panel = pd.concat(frames).reset_index().sort_values(["hour", "symbol"], ignore_index=True)
    if panel.empty:
        raise ValueError("No matching candles")
    panel.to_parquet(out / "bars.parquet", index=False)
    manifest = dict(config=config, sources=sources, missing=gaps, rows=len(panel))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return panel
