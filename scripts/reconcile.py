"""Восстанавливаем пропуски по суточным файлам."""
import json
from pathlib import Path
from urllib.error import HTTPError

import pandas as pd
from crypto_alpha.archive import ROOT, archive, parse

root = Path("data/history")
meta = json.loads((root/"manifest.json").read_text())
cache = root/"daily"
cache.mkdir(exist_ok=True)
bars = pd.read_parquet(root/"bars.parquet")
additions = []
audit = {}
for symbol, gaps in meta["missing"].items():
    wanted = pd.DatetimeIndex(pd.to_datetime(gaps, utc=True))
    for day in wanted.normalize().unique():
        date = day.strftime("%Y-%m-%d")
        if symbol == "XRPUSDT" and date == "2023-11-14":
            continue  # Сохраняем заранее оговорённое исключение по обороту.
        name = f"{symbol}-1h-{date}"
        try:
            blob, record = archive(symbol, date, cache, ROOT.replace("monthly", "daily"))
        except HTTPError as exc:
            if exc.code != 404:
                raise
            audit[name] = "unavailable"
            continue
        row = parse(blob, name+".csv", day.replace(day=1))
        if not (row.index.normalize() == day).all():
            raise ValueError(name)
        extra = row.loc[row.index.isin(wanted)].assign(symbol=symbol)
        additions.append(extra.reset_index())
        audit[name] = [record["sha256"], len(extra)]
        meta.setdefault("daily", []).append(record)
if additions:
    bars = pd.concat([bars, *additions]).sort_values(["hour","symbol"], ignore_index=True)
    if bars.duplicated(["hour","symbol"]).any():
        raise ValueError("Duplicate daily patch")
    bars.to_parquet(root/"bars.parquet", index=False)
meta["reconciled_rows"] = len(bars)
(root/"manifest.json").write_text(json.dumps(meta, indent=2))
print("::notice::"+json.dumps({"daily": audit}))
