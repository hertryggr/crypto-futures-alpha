"""Проверка второго ZIP и подготовка выплат на единицу длинной позиции."""
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import tomllib
import zipfile

import numpy as np
import pandas as pd

from .settlement_data import YEAR, canonical, load_export, rate_hashes, price_hash


def audit_extra(path):
    names = tomllib.loads(Path("configs/extended.toml").read_text())["extra"]
    with zipfile.ZipFile(path) as z:
        if z.getinfo("coverage.json").file_size > 100000:
            raise ValueError("Размер отчёта")
        info = json.loads(z.read("coverage.json"))
    if set(info)!={n+"USDT" for n in names} or "unavailable" not in info["LUNAUSDT"]:
        raise ValueError("Изменился состав выгрузки")
    names = sorted(set(info)-{"LUNAUSDT"})
    df,files=load_export(path,names,coverage=True)
    for s,x in df.groupby("symbol"):
        if (len(x)!=1098 or x.mark.isna().any() or x.time.min()<YEAR or
                files[s+".csv"]!=info[s]["sha256"] or len(x)!=info[s]["events"] or
                len(x)!=info[s]["marks"]):
            raise ValueError(s)
    groups=[]
    for i in range(0,len(names),10):
        part=df[df.symbol.isin(names[i:i+10])]
        groups.append(dict(names=names[i:i+10],prices=price_hash(part),unit=unit_hash(units(part))))
    return df,dict(sha256=sha256(path.read_bytes()).hexdigest(),rates=rate_hashes(df),
                   coverage=info,groups=groups)


def units(events):
    if events.mark.isna().any() or not (events.mark>0).all():
        raise ValueError("Неполные цены")
    return events[["symbol","time"]].assign(unit=-events.mark*events.rate.astype(float))


def unit_hash(frame):
    return sha256(frame.unit.to_numpy(dtype="<f8").tobytes()).hexdigest()


def schedule(root,manifest):
    # Берём десятичную запись из исходных CSV без промежуточного округления.
    pieces=[]
    for path in sorted((root/"raw").glob("*-fundingRate-2024-*.zip")):
        digest,name=Path(str(path)+".CHECKSUM").read_text().split()
        if sha256(path.read_bytes()).hexdigest()!=digest or name.lstrip("*")!=path.name:
            raise ValueError(path.name)
        x=pd.read_csv(path,dtype=str)
        pieces.append(pd.DataFrame(dict(symbol=path.name.split("-")[0],
            time=pd.to_datetime(x.calc_time.astype("int64"),unit="ms",utc=True),
            rate=x.last_funding_rate.map(Decimal))))
    df=canonical(pd.concat(pieces))
    errors=[s for s,v in rate_hashes(df).items() if v!=manifest["rates"].get(s)]
    if errors or rate_hashes(df)!=manifest["rates"]:
        raise ValueError(f"Расхождения в ставках или времени {errors}")
    return df


def read_units(root,manifest):
    df=schedule(root,manifest)
    result=[]
    for i,group in enumerate(manifest["groups"]):
        part=df[df.symbol.isin(group["names"])][["symbol","time"]]
        raw=(root/f"unit{i}.bin").read_bytes()
        if sha256(raw).hexdigest()!=group["unit"]:
            raise ValueError("Изменились выплаты")
        result.append(part.assign(unit=np.frombuffer(raw,dtype="<f8")))
    return pd.concat(result,ignore_index=True)
