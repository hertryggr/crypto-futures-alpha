"""Риск и оптимальные веса на один четырёхчасовой интервал."""

from functools import lru_cache

import clarabel
import numpy as np
from scipy import sparse


def risk(history, method="shrink"):
    """Берём только полные срезы за прошлые сутки выбранного окна."""
    length = 360 if method == "long" else 180
    x = np.asarray(history)[-length:]
    ok = np.isfinite(x).all(axis=1)
    if ok.sum() < 60:
        raise ValueError("Недостаточно полных срезов")
    weights = None
    if method == "ewma":
        weights = np.exp2(np.arange(-len(x), 0)[ok] / 60)
    c = np.cov(x[ok], rowvar=False, aweights=weights)
    diag = np.diag(np.diag(c))
    return {
        "sample": c,
        "long": c,
        "ewma": c,
        "diag": diag,
        "shrink": 0.75 * c + 0.25 * diag,
    }[method]


def inverse(equal, sigma, cap=0.2):
    """Распределяем половину капитала на сторону с отсечением крупных весов."""
    raw = 1 / np.sqrt(np.maximum(np.diag(sigma), 1e-14))
    target = np.zeros_like(raw)
    for sign in (-1, 1):
        ids = np.flatnonzero(equal * sign > 0)
        left = min(0.5, cap * len(ids))
        while len(ids):
            proposal = raw[ids] * left / raw[ids].sum()
            hit = proposal > cap
            target[ids] = sign * np.minimum(proposal, cap)
            if not hit.any():
                break
            left -= hit.sum() * cap
            ids = ids[~hit]
    return target


@lru_cache
def constraints(n):
    # Переменные w, u, v. Векторы u и v ограничивают модули весов и сделок.
    eye = np.eye(n)
    z = np.zeros_like(eye)
    a = np.block(
        [[eye, -eye, z], [-eye, -eye, z], [z, eye, z], [eye, z, -eye], [-eye, z, -eye]]
    )
    return np.vstack([np.repeat([1.0, 0.0, 0.0], n), np.repeat([0.0, 1.0, 0.0], n), a])


def optimize(mu, sigma, previous, cost=0.0005, cap=0.2, beta=None, *, shortcut=True):
    """Решаем квадратичную задачу в базисных пунктах. Ошибки не скрываем."""
    n = len(mu)
    if cost < 0 or cap <= 0 or not np.isfinite([mu, previous]).all():
        raise ValueError("Некорректные входы оптимизации")
    if not np.allclose(sigma, sigma.T) or np.linalg.eigvalsh(sigma).min() < -1e-12:
        raise ValueError("Некорректная ковариация")
    if shortcut and not previous.any() and np.ptp(mu) <= 2 * cost:
        return np.zeros(n), 0.0
    a = constraints(n)
    b = np.r_[0.0, 1.0, np.zeros(2 * n), np.full(n, cap), previous, -previous]
    if beta is not None:
        row = np.r_[beta, np.zeros(2 * n)]
        a = np.vstack([a, row, -row])
        b = np.r_[b, 0.02, 0.02]
    p = np.zeros((3 * n, 3 * n))
    p[:n, :n] = sigma * 1e5
    q = np.r_[-mu, np.zeros(n), np.full(n, cost)] * 1e4
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(
        sparse.csc_matrix(np.triu(p)),
        q,
        sparse.csc_matrix(a),
        b,
        [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(len(b) - 1)],
        settings,
    )
    sol = solver.solve()
    w = np.array(sol.x[:n])
    error = max(
        sol.r_prim,
        sol.r_dual,
        abs(w.sum()),
        abs(w).sum() - 1,
        abs(w).max() - cap,
        abs(beta @ w) - 0.02 if beta is not None else 0.0,
    )
    if str(sol.status) != "Solved" or not np.isfinite(w).all() or error > 1e-6:
        raise ArithmeticError(f"Решатель: {sol.status}, невязка {error}")
    return w, error
