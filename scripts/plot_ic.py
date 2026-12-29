"""Средние дневные значения IC."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

factors = json.loads(Path(sys.argv[1]).read_text())["factors"]
fig, axes = plt.subplots(4, 1, figsize=(9, 6), sharex=True, sharey=True)
for ax, name in zip(axes, ["momentum", "reversal", "volatility", "relative_volume"]):
    series = pd.Series(factors[name]["daily"]).sort_index()
    ax.bar([int(d[-2:]) for d in series.index], series,
           color=["#156765" if r >= 0 else "#b54b26" for r in series])
    ax.axhline(0, color="#263543", linewidth=.7)
    ax.set_title(dict(momentum="Импульс", reversal="Разворот", volatility="Волатильность", relative_volume="Относительный объём")[name], loc="left", fontsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
fig.suptitle("Средний ранговый IC за день", x=.09, ha="left", weight="bold")
axes[-1].set_xlabel("Январь 2024 года, день по UTC")
axes[-1].set_xticks([2, 5, 10, 15, 20, 25, 30])
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=160)
