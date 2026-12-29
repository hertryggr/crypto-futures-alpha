"""Доступность контрактов и дополнительные признаки на часовой сетке UTC."""

import numpy as np
import pandas as pd

from .features import factors, hourly, eligibility
from .settlement_data import START, YEAR, STOP

H = pd.Timedelta(hours=1)
EXTRA = ["flow", "carry", "amihud", "residual"]


def guard(dates, horizon=0):
    idx = pd.DatetimeIndex(dates)
    if (
        idx.tz is None
        or idx.hasnans
        or idx.empty
        or idx.min() < START
        or idx.max() + horizon * H >= STOP
    ):
        raise ValueError("Нарушена граница исследовательской выборки")


def funding_window(events, index, symbols, lag):
    """Фактические, уже прошедшие события в (t−lag−24ч, t−lag]."""
    guard(events.time)
    return _funding_window(events, index, symbols, lag)


def _funding_window(events, index, symbols, lag):
    if lag < 1 or events.duplicated(["time", "symbol"]).any():
        raise ValueError("Недопустимый лаг или дубликаты")
    result = pd.DataFrame(np.nan, index=index, columns=symbols)
    recent = pd.DataFrame(False, index=index, columns=symbols)
    for symbol, x in events.groupby("symbol"):
        if symbol not in symbols:
            continue
        x = x.sort_values("time")
        time = pd.DatetimeIndex(x.time)
        end = index - lag * H
        left = time.searchsorted(end - 24 * H, side="right")
        right = time.searchsorted(end, side="right")
        valid = (right > 0) & (end - time[right - 1] <= 9 * H)
        recent[symbol] = valid
        # Не складываем неполные сутки после первого события или долгого разрыва.
        breaks = np.r_[0, np.cumsum(np.diff(time.asi8) > 9 * H.value)]
        full = valid & (left > 0) & (breaks[right - 1] == breaks[left - 1])
        sums = np.r_[0.0, x.rate.to_numpy(float).cumsum()]
        result[symbol] = np.where(full, (sums[right] - sums[left]).round(10), np.nan)
    return result, recent


def imbalance(buy, volume):
    if (buy.gt(volume) | buy.lt(0) | volume.lt(0)).any().any():
        raise ValueError("Неверные объёмы сделок")
    return 2 * buy / volume.where(volume > 0) - 1


def residuals(r, eligible):
    """Для каждого имени индекс складывается из других доступных контрактов."""
    values = r.where(eligible)
    other = values.fillna(0)
    count = other.mul(0).add(values.count(axis=1), axis=0) - values.notna().astype(int)
    x = (-other).add(values.sum(axis=1), axis=0) / count.where(count >= 2)
    x = x.where(r.notna())
    y = r.where(x.notna())

    def past(z):
        return z.shift().rolling(168, min_periods=120).mean()

    mx, my = past(x), past(y)
    var = past(x * x) - mx**2
    beta = (past(x * y) - mx * my) / var.where(var > 1e-14)
    return y - my - beta * (x - mx)


def panel(bars, events, limit=None):
    guard(bars.hour)
    guard(events.time)
    return _panel(bars, events, limit, STOP)


def final_panel(bars, events, limit=None):
    """Отдельный режим протокола e3f49f1. Ограничения разработки сохранены."""
    end = pd.Timestamp("2026-01-01", tz="UTC")
    for dates in [bars.hour, events.time]:
        if dates.empty or not dates.between(START, end, inclusive="left").all():
            raise ValueError("Границы итоговой выборки")
    return _panel(bars, events, limit, end)


def _panel(bars, events, limit, end):
    close = hourly(bars, "close").shift()
    volume = hourly(bars, "quote_volume").shift()
    buys = hourly(bars, "taker_buy_quote_volume").shift()
    carry, recent = _funding_window(events, close.index, close.columns, 1)
    slow, _ = _funding_window(events, close.index, close.columns, 8)
    mask = eligibility(close, volume, 1e7, recent, limit)
    features = factors(bars, 1e7)
    features.pop("relative_strength")
    flow = imbalance(buys, volume)
    r = np.log(close / close.shift())
    features.update(
        flow=flow,
        flow4=imbalance(buys.rolling(4).sum(), volume.rolling(4).sum()),
        change=flow.diff(),
        carry=carry,
        slow=slow,
        amihud=(r.abs() / volume.where(volume > 0)).rolling(24, min_periods=20).mean(),
        residual=residuals(r, mask).rolling(24).sum(),
    )
    price = hourly(bars, "open").where(hourly(bars, "quote_volume") > 0)
    # Отсутствие метки не меняет состав, признаки или прогноз.
    grid = close.index[
        (close.index.hour % 4 == 0)
        & (close.index + 5 * H < end)
        & (mask.sum(axis=1) >= 6)
    ]

    features.update(
        adv=volume.rolling(24).sum(),
        entry=price.shift(-1),
        target=price.shift(-5) / price.shift(-1) - 1,
    )
    df = (
        pd.concat(
            {k: v.loc[grid].where(mask.loc[grid]) for k, v in features.items()}, axis=1
        )
        .stack(future_stack=True)
        .dropna(subset=["momentum"])
    )
    df["complete"] = df.target.notna().groupby(level=0).transform("all")
    return df.sort_index()
