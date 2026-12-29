"""Запуск расчёта в закрытом репозитории. В GitHub передаём только публичные цены."""
import json
from pathlib import Path
import subprocess
import sys

from crypto_alpha.settlement_data import YEAR, audit, pack_prices, unpack_prices, verify_current

repo = "hertryggr/crypto-futures-alpha"
info = subprocess.check_output(["gh","repo","view",repo,"--json","visibility"])
if json.loads(info)["visibility"] != "PRIVATE":
    raise ValueError("Для запуска требуется закрытый репозиторий")
manifest = json.loads(Path("reports/settlements.json").read_text())
df, _ = audit(Path(sys.argv[1]), manifest["rates"])
events = verify_current(df[df.time >= YEAR], manifest)
packed = pack_prices(events)
unpack_prices(events.drop(columns="mark"), packed, manifest["marks2024"])
job = {"economics":"economics.yml","information":"information.yml","exact":"exact.yml"}[sys.argv[2] if len(sys.argv)>2 else "exact"]
subprocess.run(["gh","workflow","run",job,"--repo",repo,"--ref","main","--json"],
               input=json.dumps({"prices":packed}), text=True, check=True)
