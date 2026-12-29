"""Сравнение прогнозов на одних и тех же срезах."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

root = Path("reports")
d = json.loads((root/"models.json").read_text())
fig, axes = plt.subplots(2, 1, figsize=(9, 6))
for key, label, color in zip(["ridge", "rank", "trees", "momentum"],
                             ["Ridge", "Ridge по рангам цели", "Бустинг", "Импульс"],
                             ["#136860","#a64823","#704694","#46596d"]):
    for ax, field in zip(axes, ["monthly", "profile"]):
        y = d[key][field]
        ax.plot(range(1, len(y)+1), y, ".-", label=label, color=color)
        ax.set_xticks(range(1, len(y)+1))
for ax, title in zip(axes, ["Средний IC по месяцам 2024 года",
                            "Доходность за 4 часа по рангу прогноза, б. п."]):
    ax.set_title(title, loc="left")
    ax.axhline(0, color="gray", lw=.6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", alpha=.2)
axes[1].set_xlabel("От самого низкого прогноза (1) до самого высокого (10)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
fig.tight_layout(rect=(0,0,1,.93))
fig.savefig(root/"models.png", dpi=150)
