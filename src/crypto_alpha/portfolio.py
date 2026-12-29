"""Расчёт позиций относительно капитала до сделок."""

import numpy as np
import pandas as pd


def weights(score: pd.DataFrame) -> pd.DataFrame:
    order = score.rank(axis=1, method="first")
    n = score.count(axis=1)
    k = n // 3
    if (k < 1).any():
        raise ValueError("Insufficient breadth")
    long = order.gt(n - k, axis=0)
    short = order.le(k, axis=0)
    return (long.astype(float) - short.astype(float)).div(2 * k, axis=0)


def ledger(
    w: pd.DataFrame,
    returns: pd.DataFrame,
    bp: float,
    payments: pd.DataFrame | None = None,
    *,
    close_last=True,
) -> pd.DataFrame:
    """Учитываем изменение стоимости позиций и закрываем их перед разрывом ряда."""
    y = returns.loc[w.index, w.columns].where(w.ne(0), 0)
    if y.isna().any().any():
        raise ValueError("Missing position return")
    step = pd.Timedelta(hours=4)
    previous = np.zeros(w.shape[1])
    funding = np.zeros(len(w))
    if payments is not None:
        if (
            not w.index.equals(payments.index)
            or list(payments) != ["received", "paid"]
            or not np.isfinite(payments.values).all()
            or (payments.values < 0).any()
        ):
            raise ValueError("Проверьте суммы и даты выплат")
        funding = (payments.received - payments.paid).to_numpy()
    rows = []
    for i, (target, move) in enumerate(zip(w.to_numpy(), y.to_numpy())):
        turnover = np.abs(target - previous).sum()
        gross = target @ move
        exit_value = target * (1 + move)
        last = i + 1 == len(w)
        gap = not last and w.index[i + 1] - w.index[i] != step
        if gap or (last and close_last):
            turnover += np.abs(exit_value).sum()
            exit_value *= 0
        after = gross - turnover * bp / 10000
        net = after + funding[i]
        if net <= -1:
            raise ValueError("Equity exhausted")
        previous = exit_value / (1 + net)
        rows.append((gross, turnover, after))
    book = pd.DataFrame(rows, index=w.index, columns=["gross", "turnover", "after"])

    if payments is not None:
        book = book.join(payments)
        book["cost"] = book.turnover * bp / 10000
        book["funding"] = funding
        book["net"] = book.after + funding
    return book
