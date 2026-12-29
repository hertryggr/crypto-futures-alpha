"""Графики по сводке за три года."""
import sys
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path("reports")
source = Path(sys.argv[1]) if len(sys.argv) > 1 else root/"continuous.json"
d = json.loads(source.read_text())
ic = pd.DataFrame(d["ic"]).sort_index()
bp = pd.DataFrame(d["bp"]).sort_index()
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
for ax, data, title in zip(axes, [ic, bp], ["Средний ранговый IC за месяц", "Средний спред за месяц, б. п. за 4 часа"]):
    ax.axhline(0, color="#76818d", lw=.8)
    for name, color in zip(["momentum", "reversal"], ["#ab5529", "#00676d"]):
        ax.plot(np.arange(len(data)), data[name], color=color, label=("Импульс" if name=="momentum" else "Разворот"),
                marker=".", linewidth=1.5)
    ax.axvspan(23.5, 35.5, color="#eef2f6", zorder=-1)
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", alpha=.2)
axes[0].legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(.45,1.25))
axes[1].set_xticks(range(0,36,4), ic.index[::4])
fig.tight_layout()
fig.savefig(root/"history.png", dpi=160)

fig, ax = plt.subplots(figsize=(7, 3.2))
profile = d["reversal"]["profile"]
ax.bar(range(1,11), profile, color=["#ab5529"]*3+["#8595a3"]*4+["#00676d"]*3)
ax.set_xticks(range(1,11))
ax.set_xlabel("Ранг разворота от максимального роста (1) до максимального падения (10)")
ax.set_ylabel("Доходность, б. п.")
ax.set_title("Средняя доходность за четыре часа", loc="left")
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(root/"profile.png", dpi=160)
