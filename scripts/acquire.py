"""Загружаем месячные файлы до сборки непрерывного ряда."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import time
import tomllib

import pandas as pd
from crypto_alpha.archive import archive, ingest

out = Path("data/history")
config = tomllib.loads(Path("configs/continuous.toml").read_text())
cache = out / "raw"
cache.mkdir(parents=True, exist_ok=True)
months = pd.date_range(config["start"], config["end"], freq="MS", inclusive="left")
assert months[-1].year < 2025
start = time.monotonic()


def download(pair):
    symbol, month = pair
    try:
        archive(symbol, month.strftime("%Y-%m"), cache)
    except Exception as error:
        print(f"::error::{symbol} {month} {error}")
        raise


with ThreadPoolExecutor(6) as pool:
    list(pool.map(download, [(s, m) for s in config["symbols"] for m in months]))
try:
    bars = ingest(config, out)
except Exception as error:
    print(f"::error::{error}")
    raise
manifest = json.loads((out / "manifest.json").read_text())
digests = {x["url"]: x["sha256"] for x in manifest["sources"]}
for pilot in ["pilot", "january_2022", "january_2023"]:
    for old in json.loads(Path(f"reports/{pilot}.json").read_text())["sources"]:
        assert digests[old["url"]] == old["sha256"]
print("::notice::" + json.dumps(dict(rows=len(bars), files=len(digests),
      gaps={k: len(v) for k, v in manifest["missing"].items()},
      seconds=time.monotonic()-start, parquet=(out/"bars.parquet").stat().st_size,
      zipped=sum(f.stat().st_size for f in cache.glob("*.zip")))))
