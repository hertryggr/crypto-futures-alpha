"""Сравнение выгрузки API с официальными месячными архивами."""
from pathlib import Path
from decimal import Decimal
import hashlib
import json
import sys
import tomllib
import pandas as pd

from crypto_alpha.settlement_data import audit, canonical, price_hash, rate_hashes, START, YEAR, STOP


def official():
    parts = []
    for symbol in tomllib.loads(Path("configs/continuous.toml").read_text())["symbols"]:
        for month in pd.date_range(START, STOP, freq="MS", inclusive="left"):
            path = Path("data/funding")/f"{symbol}-fundingRate-{month:%Y-%m}.zip"
            hashcode, name = Path(str(path)+".CHECKSUM").read_text().split()
            if name.lstrip("*")!=path.name or hashlib.sha256(path.read_bytes()).hexdigest()!=hashcode:
                raise ValueError(path.name)
            x = pd.read_csv(path, dtype=str)
            x["time"] = pd.to_datetime(x.calc_time.astype("int64"),unit="ms",utc=True)
            x["rate"] = x.last_funding_rate.map(Decimal)
            parts.append(x.assign(symbol=symbol))
    return canonical(pd.concat(parts))


if __name__ == "__main__":
    ref = official()
    if len(sys.argv)>1:
        df, report = audit(Path(sys.argv[1]), rate_hashes(ref))
        keys = ["symbol","time","rate"]
        if not df[keys].equals(ref[keys]):
            raise ValueError("Различаются время, контракт или ставка")
        print(df.groupby(df.time.dt.year).mark.agg(["size","count"]))
        print("Первая цена UTC", df.dropna(subset=["mark"]).groupby("symbol").time.min())
        print("SHA-256 архива", report["zip_sha256"])
        print("SHA-256 цен за 2024 год", report["marks2024"])
        path = Path("data/settlements-audit.json")
        path.write_text(json.dumps(report,indent=2)+"\n")
    else:
        sol = ref[(ref.symbol=="SOLUSDT") & ref.time.between("2022-11-09 16:00","2022-11-10 08:01")]
        print("::notice::"+json.dumps({"reference":rate_hashes(ref), "rows":len(ref),
            "sol":[[str(t),str(r),i] for t,r,i in zip(sol.time, sol.rate, sol.funding_interval_hours)]}))
        marks = pd.read_parquet("data/marks/events.parquet").rename_axis("time").reset_index()
        marks = marks.sort_values(["symbol","time"],ignore_index=True)
        assert marks[["symbol","time"]].equals(ref.loc[ref.time>=YEAR,["symbol","time"]].reset_index(drop=True))
        print("::notice::"+json.dumps({"opening":price_hash(marks.assign(mark=marks.open))}))
