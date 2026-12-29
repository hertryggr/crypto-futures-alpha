"""Два независимых ряда Binance. Пропуски архивов сохраняются в журнале."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import tomllib
from urllib.error import HTTPError

import pandas as pd
from crypto_alpha.archive import ROOT, archive, fetch, parse
from crypto_alpha.settlement_data import START, STOP

root = Path("data/extended")
cache = root/"raw"
cache.mkdir(parents=True,exist_ok=True)
symbols = [s+"USDT" for s in tomllib.loads(Path("configs/extended.toml").read_text())["extra"]]
months = pd.date_range(START, STOP, freq="MS", inclusive="left")


previous = root/"manifest.json"
prior = json.loads(previous.read_text()) if previous.exists() else {}


def load(pair):
    s, t = pair
    date = t.strftime("%Y-%m")
    record = {}
    frames = []
    for kind in ("bars", "funding"):
        if prior.get(s,{}).get(date,{}).get(kind)=="404":
            record[kind]="404"
            frames.append(None)
            continue
        try:
            if kind == "bars":
                raw, meta = archive(s,date,cache)
                record[kind] = meta["sha256"]
                df = parse(raw,f"{s}-1h-{date}.csv",t,quarantine=None)
                record["rejected"]=list(df.attrs["quarantine"])
                df=df.reset_index()
            else:
                name = f"{s}-fundingRate-{date}.zip"
                url = ROOT.replace("klines","fundingRate")+f"/{s}/{name}"
                path = cache/name
                checksum = cache/(name+".CHECKSUM")
                if not checksum.exists():
                    checksum.write_bytes(fetch(url+".CHECKSUM"))
                digest, filename = checksum.read_text().split()
                raw = path.read_bytes() if path.exists() else fetch(url)
                if filename.lstrip("*")!=name or sha256(raw).hexdigest()!=digest:
                    raise ValueError("SHA-256")
                record[kind] = digest
                if not path.exists():
                    path.write_bytes(raw)
                df = pd.read_csv(path)
                df["time"] = pd.to_datetime(df.calc_time,unit="ms",utc=True)
                df["rate"] = df.last_funding_rate
                if (df.empty or not df.rate.abs().lt(1).all() or not df.time.is_unique
                        or not df.time.is_monotonic_increasing or not df.time.dt.strftime("%Y-%m").eq(date).all()):
                    raise ValueError("События")
            expected = prior.get(s,{}).get(date,{}).get(kind)
            if expected and expected!=record[kind]:
                raise RuntimeError(f"Изменилась версия архива {s} {date}")
            frames.append(df.assign(symbol=s))
        except HTTPError as e:
            if e.code != 404:
                raise
            record[kind] = "404"
            frames.append(None)
        except ValueError as e:
            record[kind+"_error"] = str(e)
            frames.append(None)
    return s,date,record,*frames


if __name__ == "__main__":
    with ThreadPoolExecutor(10) as pool:
        results = list(pool.map(load,[(s,t) for s in symbols for t in months]))
    counts = {}
    audit = {}
    for s in symbols:
        rows = [r for r in results if r[0]==s]
        counts[s] = [sum(r[i] is not None for r in rows) for i in [3,4]]
        audit[s] = {date:rec for _,date,rec,_,_ in rows}
    if any(k.endswith("_error") for _,_,rec,_,_ in results for k in rec):
        raise ValueError("Непроверенные архивы")
    (root/"manifest.json").write_text(json.dumps(audit,sort_keys=True))
    for i,kind in [(3,"bars"),(4,"funding")]:
        pd.concat([r[i] for r in results if r[i] is not None],ignore_index=True).to_parquet(root/f"{kind}.parquet")
    print("::notice::"+json.dumps({"counts":counts,"errors":[[s,t,r] for s,t,r,*_ in results
        if any(k.endswith("_error") for k in r)][:6]}))
