"""Иллюстрации для контрольной десятки. Исходные данные не нужны."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

root = Path("reports")
d = json.loads((root/"net_ten_2025.json").read_text())
assert d["adjusted"] and d["width"]=={"10":2189}
rows = d["1"]["rows"]
names = dict(momentum="Импульс", volatility="Волатильность", reversal="Разворот",
             ridge="Ridge", without="Без волатильности", full="Расширенная Ridge", trees="Бустинг")
colors = dict(zip(names,["#8362a0","#008679","#c36524","#244aa5","#ba3f59","#46768a","#87622a"]))
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,
                     "axes.titleweight":"bold","font.size":11,"text.color":"#19314a",
                     "axes.labelcolor":"#19314a","xtick.color":"#324757","ytick.color":"#324757"})


def save(fig,key):
    for ax in fig.axes:
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if key=="intervals" else "y",alpha=.22)
    fig.savefig(root/f"final_{key}.png",dpi=165,bbox_inches="tight",pad_inches=.23)
    plt.close(fig)


fig,ax = plt.subplots(figsize=(10,4.7))
for k in ["volatility","momentum","ridge","without","full"]:
    ax.plot(np.arange(13),[1]+rows[k]["curve"],marker="o",ms=4,color=colors[k],label=names[k])
ax.axhline(1,color="#243749",ls="--",lw=1,label="Деньги и оптимизатор")
ax.set_xticks(range(13),"Старт Янв Фев Мар Апр Май Июн Июл Авг Сен Окт Ноя Дек".split())
ax.set_title("Капитал на конец месяца  ·  10 контрактов, 2025",loc="left",pad=16)
ax.set_ylabel("Доля начального капитала")
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.1),ncol=3,frameon=False)
save(fig,"equity")

fig,ax=plt.subplots(figsize=(10,4.5))
for k in names:
    ax.plot(range(5),[rows[k]["costs"][str(bp)][1]*100 for bp in (1,2,5,10,20)],
            color=colors[k],marker="o",ms=4,label=names[k])
ax.set_xticks(range(5),[1,2,5,10,20])
ax.set_xlabel("Сценарные расходы на сторону, б. п.")
ax.set_ylabel("Сложная доходность, %")
ax.set_title("Чувствительность к расходам  ·  10 контрактов, 2025",loc="left",pad=16)
ax.legend(loc="center left",bbox_to_anchor=(1,.5),frameon=False)
save(fig,"costs")

fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
for ax,key,title in zip(axes,["ic","bp"],["Средний Rank IC","Чистая доходность, б. п. за 4 ч"]):
    for i,k in enumerate(names):
        x,l,h,_,_ = d["1"]["intervals"][k+"_"+key]
        ax.plot([l,h],[i,i],color=colors[k],lw=2)
        ax.scatter(x,i,color=colors[k],s=45)
    ax.axvline(0,color="#324757",ls="--",lw=1)
    ax.set_title(title,pad=12)
    ax.set_yticks(range(len(names)),list(names.values()))
axes[0].invert_yaxis()
fig.suptitle("10 контрактов, 2025  ·  95% интервалы по недельным блокам",y=1.08,weight="bold")
save(fig,"intervals")
