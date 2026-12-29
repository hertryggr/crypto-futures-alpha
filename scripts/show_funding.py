"""Полная таблица и график на основе одной сводки портфелей."""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

root = Path("reports")
source = Path(sys.argv[1]) if len(sys.argv)>1 else root/"exact.json"
data = json.loads(source.read_text())
rows = sorted(k for k, v in data.items() if "gross" in v)
fields = ["gross","cost","before","received","paid","funding","net","turnover",
          "exposure","vol","sharpe","drawdown","total"]


def number(v, field):
    if v is None:
        return "—"
    if field in ("drawdown","total","vol"):
        return f"{100*v:.2f}".replace(".",",")
    return f"{v:.4f}".replace(".",",")


with (root/"returns.md").open("w",encoding="utf-8") as f:
    f.write("""# Портфели за 2024 год

[Методика и выводы](settlement_study.md) · [Сводка с большей точностью](exact.json)

Первые семь столбцов после названия показывают средние значения за четыре часа
в базисных пунктах. Расходы и списания указаны положительными числами.
«До выплат» получено на отдельной траектории капитала только с торговыми
расходами. Оборот и валовая позиция даны в долях капитала. Волатильность
и коэффициент Шарпа приведены к году. Просадка и сложная доходность относятся
ко всему периоду. Прочерк означает, что показатель не определён.

В названиях equal означает равные веса, buffer — удержание в четвёрке,
inverse — веса обратно пропорционально волатильности, mv — оптимизацию
доходности и риска, cost — ту же задачу со штрафом за оборот. Префикс no
обозначает Ridge без указанного признака. Варианты с delay используют
задержку два часа. Остальные обозначения приведены в [описании моделей](machine_learning.md)
и [протоколе портфелей](portfolio_protocol.md).

| Правило | До расходов | Расходы | До выплат | Получено | Уплачено | Баланс выплат | Чистая | Оборот | Позиция | Волат., % | Шарп | Макс. просадка, % | За период, % |
""")
    print("|---|"+"---:|"*len(fields), file=f)
    for k in rows:
        values = [number(data[k][field],field) for field in fields]
        print("| "+k+" | "+" | ".join(values)+" |",file=f)

labels = {"volatility_equal":"Волатильность", "volatility_buffer":"Волатильность с удержанием",
          "momentum_buffer":"Импульс с удержанием", "ridge_equal":"Ridge",
          "ridge_buffer":"Ridge с удержанием", "no_volatility_buffer":"Без волатильности¹",
          "no_momentum_buffer":"Без импульса¹","ridge_cost":"Ridge со штрафом"}
fig, ax = plt.subplots(figsize=(9,4.7))
y = np.arange(len(labels))
for col, sign, color, label in [("paid",-1,"#b86435","Уплачено"),
                                 ("received",1,"#31716f","Получено")]:
    ax.barh(y,[sign*data[k][col] for k in labels],color=color,height=.57,label=label)
ax.scatter([data[k]["funding"] for k in labels], y, color="#1b2036",s=28,label="Баланс",zorder=3)
ax.axvline(0,color="#333333",linewidth=.65)
ax.set_yticks(y,list(labels.values()))
ax.invert_yaxis()
ax.set_xlabel("Выплаты за четыре часа, б. п. капитала")
ax.spines[:].set_visible(False)
ax.grid(axis="x",alpha=.16)
fig.legend(loc="upper center",ncol=3,frameon=False)
fig.text(.03,.02,"¹ Ridge с удержанием позиций и исключением одного признака.",fontsize=9)
fig.tight_layout(rect=(0,.06,1,.92))
fig.savefig(root/"funding.png",dpi=150)
