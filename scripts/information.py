"""Запуск парных проверок на двух рынках."""
from pathlib import Path
import json
from hashlib import sha256
import sys
import traceback
import numpy as np
import pandas as pd

from check_rates import official
from replay import verified_events
from crypto_alpha.additional import read_units, units, audit_extra, schedule
from crypto_alpha.comparison import compare, bootstrap
from crypto_alpha.information import panel, YEAR
from crypto_alpha.settlement_data import verify_current

root = Path("data/history")
more = Path("data/extended")


def compact(obj):
    if isinstance(obj,dict):
        return {k:compact(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple,np.ndarray)):
        return [compact(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return float(f"{obj:.8g}") if np.isfinite(obj) else None
    if isinstance(obj,np.integer):
        return int(obj)
    return obj


def study():
    manifest = json.loads(Path("reports/settlements.json").read_text())
    events = verify_current(verified_events(manifest,sys.argv[1] if len(sys.argv)>1 else None),manifest)
    rates = official()[["symbol","rate","time"]]
    bars = pd.read_parquet(root/"bars.parquet")
    ten = panel(bars,rates)
    results, w, control = compare(ten,events,"ten")
    old = json.loads(Path("reports/exact.json").read_text())
    for name in ["volatility","momentum","base","without","reversal"]:
        for mode in ["equal","buffer"]:
            key = name+"_"+mode
            record = results["ten_"+key]
            prior = old[key.replace("base","ridge").replace("without","no_volatility")]
            for k,field in [("gross","gross"),("result","net"),("turnover","turnover"),("total","total")]:
                np.testing.assert_allclose(record[k],prior[field],atol=1e-6,err_msg=key+" "+k)
    print("::notice::Воспроизведены десять контрольных портфелей")
    wide_bars = pd.read_parquet(more/"bars.parquet")
    funding = pd.read_parquet(more/"funding.parquet")
    wide = panel(pd.concat([bars,wide_bars]),pd.concat([rates,funding[rates.columns]]),30)
    meta = json.loads(Path("reports/additional.json").read_text())
    if len(sys.argv)==3:
        df,report=audit_extra(Path(sys.argv[2]))
        if report["groups"]!=meta["groups"] or report["rates"]!=meta["rates"]:
            raise ValueError("Изменились ставки или цены")
        schedule(more,meta)
        extra=units(df)
    else:
        extra=read_units(more,meta)
    cash=pd.concat([units(events),extra],ignore_index=True)
    names=wide.loc[YEAR:].index.unique(level=1)
    if not set(names).issubset(cash.symbol):
        raise ValueError("Нет выплат для части контрактов")
    info, _, big = compare(wide,cash[cash.symbol.isin(names)],"wide")
    results.update(info)
    results["archives"] = {}
    audit = json.loads((more/"manifest.json").read_text())
    results["manifest_sha256"]=sha256((more/"manifest.json").read_bytes()).hexdigest()
    results["lost_symbols"]=[str(t)+" "+s for t,s in wide.loc[wide.target.isna()].index if t>=YEAR]
    for s,record in audit.items():
        dates = wide_bars.loc[wide_bars.symbol==s,"hour"]
        status = {}
        for k in ["bars","funding"]:
            status[k] = [t for t,v in record.items() if v.get(k)=="404" or k+"_error" in v]
        results["archives"][s]=dict(rows=len(dates), first=str(dates.min()),last=str(dates.max()),
            events=int(funding.symbol.eq(s).sum()),missing=status,
            rejected=[x for rec in record.values() for x in rec.get("rejected",[])],
            zero=int((wide_bars.symbol.eq(s)&wide_bars.quote_volume.eq(0)).sum()))
    for k in ["base","full","without"]:
        d = (big[k]-control[k]).dropna()[["ic","before","turnover","ret"]]
        results["matched_"+k] = dict(n=len(d),mean=d.mean().values,
            **{"ci"+str(days):bootstrap(d,days,2000,42).values for days in (7,14)})
    return results


if __name__ == "__main__":
    try:
        (root/"information.json").write_text(json.dumps(compact(study()),allow_nan=False))
    except Exception:
        print("::error::"+traceback.format_exc()[-1200:].replace("\n"," "))
        raise
