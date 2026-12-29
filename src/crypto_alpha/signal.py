"""Сравниваем контракты по регулярной часовой сетке."""

import pandas as pd

from .features import factors, hourly


def scores(bars: pd.DataFrame, minimum: float) -> pd.DataFrame:
    """Индекс задаёт границу данных за пять минут до расчёта сигнала."""
    return factors(bars, minimum)["momentum"]


def targets(bars: pd.DataFrame) -> pd.DataFrame:
    price = hourly(bars, "open")
    return price.shift(-5) / price.shift(-1) - 1


def evaluate(bars: pd.DataFrame, minimum: float) -> pd.DataFrame:
    """При неполной цели пропускаем весь срез, чтобы будущие цены не определяли состав."""
    signal = scores(bars, minimum)
    return diagnostic(signal, targets(bars), signal.notna())


def diagnostic(signal: pd.DataFrame, future: pd.DataFrame,
               eligible: pd.DataFrame) -> pd.DataFrame:
    """Сохраняем состав среза даже при пропуске отдельной оценки."""
    records = []
    for cutoff, row in signal.loc[signal.index.hour % 4 == 0].iterrows():
        x = row[eligible.loc[cutoff]].sort_index()
        y = future.loc[cutoff, x.index]
        record = dict(cutoff=cutoff, eligible=len(x), status="thin", ic=None, spread=None)
        if len(x) >= 6:
            if x.isna().any():
                record.update(status="missing_score")
            elif y.isna().any():
                record.update(status="missing_target")
            elif x.nunique() == 1 or y.nunique() == 1:
                record.update(status="constant")
            else:
                order = x.sort_values(kind="stable").index
                k = len(order) // 3
                spread = y[order[-k:]].mean() - y[order[:k]].mean()
                record.update(status="ok", ic=x.rank().corr(y.rank()), spread=spread)
        records.append(record)
    return pd.DataFrame(records, columns=["cutoff", "eligible", "status", "ic", "spread"])


def chronological_split(cutoffs: pd.DatetimeIndex, validation: pd.Timestamp,
                        test: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Исключаем сделки, которые закрываются на границе периода или позже."""
    if not validation < test < end or not cutoffs.is_monotonic_increasing:
        raise ValueError("Invalid temporal order")
    exit_time = cutoffs + pd.Timedelta(hours=5)
    split = pd.Series("purged", index=cutoffs)
    split.loc[exit_time < validation] = "train"
    split.loc[(cutoffs >= validation) & (exit_time < test)] = "validation"
    split.loc[(cutoffs >= test) & (exit_time < end)] = "test"
    return split
