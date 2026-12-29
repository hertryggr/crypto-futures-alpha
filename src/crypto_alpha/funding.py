"""Фактические ставки финансирования для расчёта денежных потоков."""
import json
import numpy as np
import pandas as pd

from .archive import fetch


def settlements(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Загружаем страницы за [start, end) и сохраняем пропуски расчётных цен."""
    cursor, stop = start.value//10**6, end.value//10**6
    if cursor >= stop or not symbol.isalnum() or stop > pd.Timestamp("2025-01-01", tz="UTC").value//10**6:
        raise ValueError("Invalid development request")
    rows = []
    while cursor < stop:
        url = ("https://fapi.binance.com/fapi/v1/fundingRate?"
               f"symbol={symbol}&startTime={cursor}&endTime={stop-1}&limit=1000")
        page = json.loads(fetch(url))
        if not isinstance(page, list):
            raise ValueError("Unexpected funding response")
        for record in page:
            t = record["fundingTime"]
            if record["symbol"] != symbol or not cursor <= t < stop:
                raise ValueError("Invalid settlement sequence")
            mark = record.get("markPrice")
            price = np.nan if mark in (None, "") else float(mark)
            if mark not in (None, "") and (not np.isfinite(price) or price <= 0):
                raise ValueError(f"{symbol}, {t}: некорректная расчётная цена")
            rows.append((t, float(record["fundingRate"]), price))
            cursor = t+1
        if len(page) < 1000:
            break
    df = pd.DataFrame(rows, columns=["time", "rate", "mark"])
    if df.empty or not np.isfinite(df.rate).all():
        raise ValueError("Missing or invalid settlement data")
    df.index = pd.to_datetime(df.pop("time"), unit="ms", utc=True)
    return df


def cashflow(events, expected, entry, exit_time, quantity):
    """Сверяем события с независимым расписанием до начисления выплат."""
    inside = lambda t: (t > entry) & (t <= exit_time)
    selected = events.loc[inside(events.index)]
    if not selected.index.equals(expected[inside(expected)]) or selected.isna().any().any():
        raise ValueError("Incomplete funding events")
    return -quantity * (selected.mark * selected.rate).sum()
