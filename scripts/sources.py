"""Разведочная проверка индекса и открытых позиций на исходных контрактах."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
import io
import json
import traceback
import tomllib

import numpy as np
import pandas as pd

from crypto_alpha.archive import ROOT, archive, fetch, parse
from crypto_alpha.information import YEAR,H,STOP
from crypto_alpha.continuous import corr
from crypto_alpha.features import hourly

cache=Path("data/supplement")
cache.mkdir(exist_ok=True,parents=True)
root=Path("data/history")
symbols=tomllib.loads(Path("configs/continuous.toml").read_text())["symbols"]


def read(pair):
    s,t,kind=pair
    try:
        if kind=="index":
            date=t.strftime("%Y-%m")
            raw,record=archive(s,date,cache,ROOT.replace("klines","indexPriceKlines"))
            frame=parse(raw,f"{s}-1h-{date}.csv",t)
            return frame.close.rename(s),record["sha256"]
        name=f"{s}-metrics-{t:%Y-%m-%d}.zip"
        url=ROOT.replace("monthly/klines","daily/metrics")+f"/{s}/{name}"
        path=cache/name
        check=cache/(name+".CHECKSUM")
        if not check.exists():
            check.write_bytes(fetch(url+".CHECKSUM"))
        digest,filename=check.read_text().split()
        raw=path.read_bytes() if path.exists() else fetch(url)
        if sha256(raw).hexdigest()!=digest or filename.lstrip("*")!=name:
            raise ValueError(name)
        if not path.exists():
            path.write_bytes(raw)
        x=pd.read_csv(io.BytesIO(raw),compression="zip")
        x.index=pd.to_datetime(x.create_time,utc=True)
        if (x.empty or not x.symbol.eq(s).all() or not x.index.is_unique or
                x.index.min()<t or x.index.max()>=t+24*H):
            raise ValueError(name)
        return x.sum_open_interest.where(x.sum_open_interest>0).rename(s),digest
    except HTTPError as exc:
        if exc.code!=404:
            raise
        return None,"404"
    except (ValueError,AttributeError,KeyError) as exc:
        return None,str(exc)[:128]


def diagnostic(x,y):
    mask=x.notna()&y.notna()
    keep=mask.sum(axis=1)>=6
    ic=corr(x.where(mask).rank(axis=1),y.where(mask).rank(axis=1))[keep].dropna()
    return [int(mask.sum().sum()),len(ic),float(ic.mean()) if len(ic) else None]


def main():
    bars=pd.read_parquet(root/"bars.parquet")
    hours=pd.date_range(YEAR,STOP,freq="h",inclusive="left")
    close=hourly(bars,"close").reindex(hours)
    price=hourly(bars,"open").reindex(hours)
    y=(price.shift(-5)/price.shift(-1)-1).iloc[::4].dropna(how="all")
    result={}
    for kind,dates in [("index",hours[::24][hours[::24].day==1]),("oi",hours[:24*14:24])]:
        pairs=[(s,t,kind) for s in symbols for t in dates]
        with ThreadPoolExecutor(8) as pool:
            rows=list(pool.map(read,pairs))
        valid=[x for x,_ in rows if x is not None]
        result[kind]=dict(expected=len(rows),observed=len(valid),
            errors=[err for x,err in rows if x is None][:3],
            digest=sha256(json.dumps([v for _,v in rows]).encode()).hexdigest())
        if not valid:
            continue
        matrix=pd.concat([x.rename_axis("hour").reset_index(name="value").assign(symbol=x.name)
                          for x in valid]).pivot(index="hour",columns="symbol",values="value")
        matrix=matrix.reindex(index=hours,columns=close.columns)
        if kind=="index":
            gap=(close/matrix-1).shift().reindex(y.index)
            result[kind]["premium"]=diagnostic(gap,y)
        else:
            change=np.log(matrix/matrix.shift(24)).shift().reindex(y.index)
            returns=np.log(close/close.shift(24)).shift().reindex(y.index)
            result[kind]["contracts"]=diagnostic(change,y)
            result[kind]["interaction"]=diagnostic(change*returns,y)
    return result


if __name__=="__main__":
    try:
        print("::notice::"+json.dumps({"supplement":main()},allow_nan=False))
    except Exception:
        print("::error::"+traceback.format_exc()[-800:].replace("\n"," "))
        raise
