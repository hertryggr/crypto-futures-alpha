"""Моментальные котировки перед шестью входами за один день."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tomllib
import zipfile
import pandas as pd
from crypto_alpha.archive import fetch, ROOT


def read(symbol):
    date="2024-01-02"
    name=f"{symbol}-bookTicker-{date}.zip"
    url=ROOT.replace("monthly/klines","daily/bookTicker")+f"/{symbol}/{name}"
    digest,filename=fetch(url+".CHECKSUM").decode().split()
    if filename.lstrip("*")!=name:
        raise ValueError(name)
    path=Path("data/quotes")/name
    if not path.exists():
        path.write_bytes(fetch(url))
    with path.open("rb") as f:
        from hashlib import file_digest
        if file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError(name)
    times = pd.date_range(date,periods=24,freq="h",tz="UTC")[1::4].asi8//10**6
    observations={}
    rows=0
    with zipfile.ZipFile(path) as z:
        if z.namelist()!=[name[:-4]+".csv"]:
            raise ValueError(name)
        with z.open(z.namelist()[0]) as file:
            for chunk in pd.read_csv(file,chunksize=250000):
                fields=["best_bid_price","best_ask_price","event_time"]
                if not set(fields).issubset(chunk):
                    return {"columns":list(chunk)}
                rows+=len(chunk)
                for t in times:
                    ticks=chunk.loc[chunk.event_time.between(t-5000,t-1),fields]
                    if ticks.empty:
                        continue
                    bid,ask,stamp=ticks.sort_values("event_time",kind="stable").iloc[-1]
                    if stamp>=observations.get(t,[0])[0] and 0<bid<=ask:
                        observations[t]=[stamp,(ask-bid)/(ask+bid)*1e4]
    return dict(rows=rows,sha256=digest,half=[round(observations[t][1],5) if t in observations else None for t in times])


if __name__=="__main__":
    Path("data/quotes").mkdir(exist_ok=True,parents=True)
    symbols=tomllib.loads(Path("configs/continuous.toml").read_text())["symbols"]
    with ThreadPoolExecutor(2) as pool:
        jobs={s:pool.submit(read,s) for s in symbols}
        result={}
        for s,job in jobs.items():
            try:
                result[s]=job.result()
            except Exception as exc:
                result[s]={"error":str(exc)[:120]}
        print("::notice::"+json.dumps({"quotes":result}))
