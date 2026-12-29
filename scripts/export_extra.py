"""Цены выплат за 2024 год для дополнительных контрактов, без ключей API."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from urllib.error import HTTPError
import json
import tomllib

from crypto_alpha.funding import settlements
from crypto_alpha.settlement_data import YEAR, STOP

root = Path("data/additional")
root.mkdir(parents=True,exist_ok=True)
symbols = tomllib.loads(Path("configs/extended.toml").read_text())["extra"]
report = {}
with ZipFile(root/"additional.zip","w",ZIP_DEFLATED) as z:
    for name in symbols:
        symbol = name+"USDT"
        try:
            df = settlements(symbol,YEAR,STOP)
        except (ValueError, HTTPError) as e:
            if isinstance(e, HTTPError) and e.code != 400:
                raise
            if isinstance(e, ValueError) and str(e)!="Missing or invalid settlement data":
                raise
            report[symbol] = {"unavailable":str(e)}
        else:
            raw = df.assign(symbol=symbol).to_csv(index_label="time").encode()
            report[symbol] = dict(events=len(df), marks=int(df.mark.count()),
                                  sha256=sha256(raw).hexdigest())
            z.writestr(symbol+".csv",raw)
        print(symbol,report[symbol])
    z.writestr("coverage.json",json.dumps(report,indent=2))
if not any("events" in r for r in report.values()):
    raise ValueError("Нет данных")
with ZipFile(root/"additional.zip") as z:
    if z.testzip() is not None:
        raise ValueError("Ошибка CRC")
print("Проверено",root/"additional.zip")
