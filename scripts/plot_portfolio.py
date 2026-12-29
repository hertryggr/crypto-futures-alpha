"""Два сравнения по опубликованной сводке портфелей."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

root = Path("reports")
d = json.loads((Path(sys.argv[1]) if len(sys.argv)>1 else root/"portfolio.json").read_text())
colors = ["#37658b", "#bb5021", "#127267", "#76609c"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, name, title in zip(axes, ["ridge", "volatility"], ["Ridge", "Волатильность"]):
    for k, label, c in zip(["equal", "buffer", "inverse", "mv"],
                           ["Равные веса", "Удержание", "Обратная волатильность", "Среднее и риск"],
                           colors):
        v = d[name+"_"+k]
        ax.plot([0,1,2,5,10,20], [v["gross"], *v["scenarios"]], ".-", color=c,label=label)
    ax.axhline(0,color="#30343d",ls="--",lw=.8)
    ax.set_xticks([0,2,5,10,15,20])
    ax.set_xlabel("Расходы на сторону, б. п.")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", alpha=.2)
    ax.spines[:].set_visible(False)
axes[0].set_ylabel("За 4 часа после расходов, б. п.")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
fig.tight_layout(rect=(0,0,1,.91))
fig.savefig(root/"costs.png", dpi=150)
fig, axes = plt.subplots(2, 1, figsize=(9,5.5), sharex=True)
for ax, name, title in zip(axes, ["ridge", "rank"], ["Ridge на доходность", "Ridge на ранг"]):
    v = d["cal_"+name]
    ax.bar(range(1,13),v["realized"],color=colors[0],label="Оценка по итогам месяца")
    ax.plot(range(1,13),v["slopes"],".-",color=colors[1],label="Оценка до начала месяца")
    ax.set_title(title,loc="left")
    ax.set_ylabel("Наклон, б. п.")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",alpha=.2)
axes[1].set_xticks(range(1,13))
axes[1].set_xlabel("Месяц 2024 года")
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
fig.tight_layout(rect=(0,0,1,.91))
fig.savefig(root/"calibration.png",dpi=150)
