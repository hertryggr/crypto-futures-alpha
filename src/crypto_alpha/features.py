"""Индекс соответствует моменту отсечения информации."""

import numpy as np
import pandas as pd


def hourly(bars: pd.DataFrame, field: str) -> pd.DataFrame:
    return bars.pivot(index="hour", columns="symbol", values=field).asfreq("h")


def eligibility(close: pd.DataFrame, quote: pd.DataFrame, minimum: float,
                tradable: pd.DataFrame | None = None, limit: int | None = None) -> pd.DataFrame:
    """Для известных торговых статусов пропуск означает запрет на включение."""
    mask = (close.rolling(25).count().eq(25)
            & quote.rolling(24).sum().ge(minimum) & quote.gt(0))
    if tradable is not None:
        mask &= tradable.reindex_like(mask).eq(True)
    if limit is not None:
        turnover = quote.rolling(24).sum().where(mask).sort_index(axis=1)
        mask &= turnover.rank(axis=1, ascending=False, method="first").le(limit)
    return mask


def factors(bars: pd.DataFrame, minimum: float,
            tradable: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """В строке t должно быть последнее закрытие до t, поскольку свечи помечены временем открытия."""
    close = hourly(bars, "close").shift(1)
    quote = hourly(bars, "quote_volume").shift(1)
    eligible = eligibility(close, quote, minimum, tradable)
    momentum = (close / close.shift(24) - 1).where(eligible)
    returns = np.log(close / close.shift(1))
    prior = quote.shift(1).rolling(24).mean()
    return {
        "momentum": momentum,
        "reversal": (-returns).where(eligible),
        "volatility": returns.pow(2).rolling(24).sum().pow(0.5).where(eligible),
        "relative_volume": (quote / prior.where(prior > 0) - 1).where(eligible),
        "relative_strength": momentum.sub(momentum.mean(axis=1), axis=0),
    }
