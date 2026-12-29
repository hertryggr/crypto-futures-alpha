"""Оценка неопределённости и расширяющиеся окна обучения."""
import numpy as np
import pandas as pd


def bootstrap(values: pd.DataFrame, days: int, reps: int, seed: int) -> pd.DataFrame:
    """Блоки общие для всех рядов. Неполные блоки по краям сохраняются."""
    UTC = values.index.tz_convert("UTC")
    blocks = (UTC - UTC.min().normalize()).days // days
    groups = values.groupby(blocks)
    sums, counts = groups.sum().to_numpy(), groups.count().to_numpy()
    n = len(sums)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), reps)
    means = (weights @ sums) / (weights @ counts)
    return pd.DataFrame(np.quantile(means, [.025, .975], axis=0).T,
                        index=values.columns, columns=["low", "high"])


def folds(times: pd.DatetimeIndex, first: pd.Timestamp, end: pd.Timestamp):
    """Обучаемся в начале месяца. Прогнозы на стыке месяцев сохраняем."""
    if not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("Expected distinct sorted cutoffs")
    exits = times + pd.Timedelta(hours=5)
    for fit in pd.date_range(first, end, inclusive="left", freq="MS"):
        train = times[exits < fit]
        predict = times[(times >= fit) & (times < fit + pd.offsets.MonthBegin())
                        & (exits < end)]
        yield fit, train, predict


def maximum_test(values: pd.DataFrame, reps=2000, seed=42):
    """Односторонняя проверка максимума при нулевом среднем всех правил."""
    if values.isna().any().any():
        raise ValueError("Для сравнения нужен общий календарь")
    t = values.index.tz_convert("UTC")
    blocks = (t-t.min().normalize()).days//7
    centered = (values-values.mean()).groupby(blocks)
    n = len(centered)
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), reps)
    maxima = ((w@centered.sum().values)/(w@centered.count().values)).max(axis=1)
    observed = values.mean().max()
    return [observed, (1+(maxima>=observed).sum())/(1+reps), np.quantile(maxima,.95)]
