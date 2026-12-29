"""Визуализация дополнительных признаков и ограничений на торговлю."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

root=Path("reports")
d=json.loads((root/"information.json").read_text())
e=json.loads((root/"economics.json").read_text())
blue,red,green="#2f5976","#b44932","#177967"
fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
labels={"add_flow":"Поток сделок","add_carry":"Выплаты","add_amihud":"Неликвидность",
        "add_residual":"Остаточный импульс","full":"Все четыре","without":"Без волатильности",
        "trees":"Бустинг"}
for ax,i,title in zip(axes,[0,1],["Разность ранговых IC","Разность чистых доходностей, б. п. за 4 ч"]):
    for tag,offset,c,name in [("ten",-.14,blue,"10 контрактов"),("wide",.14,red,"До 30 контрактов")]:
        x,lo,hi=np.array([d[f"{tag}_{k}_buffer"]["delta7"][i] for k in labels]).T
        ax.errorbar(x,np.arange(len(labels))+offset,xerr=[x-lo,hi-x],fmt="o",ms=5,capsize=3,color=c,label=name)
    ax.axvline(0,color="0.35",lw=.8)
    ax.set_title(title,fontsize=11)
    ax.set_yticks(range(len(labels)),labels.values())
    ax.spines[:].set_visible(False)
    ax.grid(axis="x",alpha=.12)
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
fig.tight_layout(rect=(0,0,1,.91))
fig.savefig(root/"increment.png",dpi=150)
fig,axes=plt.subplots(2,2,figsize=(11,7))
a,b,c,f=axes.flat
a.plot(np.arange(36),d["wide_sample"]["breadth"],color=blue)
a.set_xticks([0,12,24,35],["янв. 22","янв. 23","янв. 24","дек. 24"])
a.set_title("Среднее число доступных имён за месяц")
b.bar(np.arange(0,11.75,.25),e["edge"]["hist"],width=.24,align="edge",color=blue)
b.axvline(10,ls="--",color=red)
b.text(9.7,max(e["edge"]["hist"])*.8,"Порог 10",ha="right",color=red)
b.set_title("Число решений по размаху прогноза, б. п.")
for k,label,color in [("base","Ridge",blue),("without","Без волатильности",green)]:
    c.plot(range(1,13),e["ablation"][k]["omit_month"],"o-",label=label,color=color)
c.set_xticks(range(1,13))
c.axhline(0,color="0.4",lw=.8)
c.set_title("Среднее без указанного месяца, б. п. за 4 ч")
c.legend(frameon=False)
for k,label,color in [("vol_equal","Волатильность",blue),("without","Без волатильности",green),("full","Расширенная",red)]:
    f.plot([4,5,6,7],np.array(e["size_"+k])[:,4]*100,"o-",label=label,color=color)
f.set_xticks([4,5,6,7],["10 тыс.","100 тыс.","1 млн","10 млн"])
f.set_title("Доходность за период, % при капитале в USDT")
f.legend(frameon=False)
for ax in axes.flat:
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",alpha=.16)
    ax.title.set_fontsize(11)
fig.tight_layout(pad=1.6)
fig.savefig(root/"limits.png",dpi=150)

names={"base":"Ridge","without":"Ridge без волатильности","full":"Расширенная Ridge",
       "lag":"Лаг 8 ч","weak":"Штраф 0,1","trees":"Бустинг",
       "momentum":"Импульс","volatility":"Волатильность","relative_volume":"Объём",
       "reversal":"Разворот","flow":"Поток за час","change":"Изменение потока",
       "flow4":"Поток за 4 часа","amihud":"Неликвидность","carry":"Прошлые выплаты",
       "residual":"Остаточный импульс"}
names.update({k:"Ridge + "+v.lower() for k,v in labels.items() if k.startswith("add_")})
with (root/"comparison.md").open("w",encoding="utf-8") as file:
    print("# Сравнение правил на двух рынках\n",file=file)
    print("По [протоколу](information_protocol.md) проверяем восемь моделей на каждом рынке. "
          "Остальные строки показывают отдельные признаки и чувствительность к параметрам. "
          "Все результаты относятся к 2024 году. IC — средняя корреляция Спирмена, оборот — доля капитала. "
          "Ценовая доходность, торговые расходы, баланс выплат и чистый результат даны в базисных пунктах "
          "за четыре часа. Доходность за период учитывает реинвестирование. Просадка измерена по границам сделок. "
          "Годовой Шарп использует множитель √2190 и нулевую безрисковую ставку. "
          "У отдельных признаков пропуск заменяется нейтральным рангом для портфеля. "
          "[Выводы и ограничения](information.md).",file=file)
    for tag,title in [("ten","10 контрактов"),("wide","До 30 контрактов")]:
        for rule,mode in [("buffer","удержание"),("equal","равные веса")]:
            print(f"\n## {title}, {mode}\n",file=file)
            print("| Сигнал | IC | Оборот | Ценовая | Расходы | Выплаты | Чистая | За период, % | Шарп | Просадка, % |",file=file)
            print("|---|"+"---:|"*9,file=file)
            for k,label in names.items():
                m=d[f"{tag}_{k}_{rule}"]
                values=[m[x] for x in ("ic","turnover","gross","cost","funding","result")]
                values.extend([100*m["total"],m["sharpe"],100*m["dd"]])
                print("| "+label+" | "+" | ".join(f"{x:.4f}".replace(".",",") for x in values)+" |",file=file)
