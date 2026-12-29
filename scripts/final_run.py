"""Оценка только после проверки месячных архивов."""

import json
from hashlib import sha256
from pathlib import Path
import sys
import traceback
from final_marks import verified, MANIFEST

import pandas as pd

from check_rates import official
from export_2025 import SYMBOLS
from crypto_alpha.final import evaluate, exclusions
from information import compact

root = Path("data/final")
dev = Path("data/history")
extra = Path("data/extended")


def main():
    audit = json.loads((root / "audit.json").read_text())
    reference = Path("reports/audit_2025.json")
    if reference.exists() and audit != json.loads(reference.read_text()):
        raise ValueError("Архивы изменились")
    bars = pd.read_parquet(root / "bars.parquet")
    rates = pd.read_parquet(root / "rates.parquet")[["time", "symbol", "rate"]]
    past = official()[["time", "symbol", "rate"]]
    past["rate"] = past.rate.astype(float)
    ten = pd.read_parquet(dev / "bars.parquet")
    payments = verified(sys.argv[1], rates) if len(sys.argv) > 1 else None
    for market in ("ten", "wide"):
        names = SYMBOLS[:10] if market == "ten" else SYMBOLS
        b = [ten, bars[bars.symbol.isin(names)]]
        r = [past, rates[rates.symbol.isin(names)]]
        if market == "wide":
            b.append(pd.read_parquet(extra / "bars.parquet"))
            r.append(pd.read_parquet(extra / "funding.parquet")[past.columns])
        events = None
        if payments is not None:
            events = payments[payments.symbol.isin(names)]
        market_bars = pd.concat(b, ignore_index=True)
        market_rates = pd.concat(r, ignore_index=True)
        limit = 30 if market == "wide" else None
        result = evaluate(market_bars, market_rates, events, limit)
        result["exclusions"] = exclusions(market_bars, market_rates, limit)
        for symbol, count in result["admission"].items():
            assert result["exclusions"][symbol]["eligible"] == count
        result["protocol"] = "e3f49f1716caa6eec94790e20d01d35942d39763"
        result["audit"] = sha256((root / "audit.json").read_bytes()).hexdigest()
        if events is not None:
            result["marks"] = json.loads(MANIFEST.read_text())["marks"]
            old = json.loads(Path(f"reports/{market}_2025.json").read_text())
            for lag in ("1", "2"):
                for name, row in old[lag]["rows"].items():
                    now = compact(result[lag]["rows"][name])
                    for k in (
                        "ic",
                        "monthly",
                        "pearson",
                        "thirds_bp",
                        "gross_bp",
                        "n",
                        "gap",
                    ):
                        if now.get(k) != row.get(k):
                            raise ValueError(f"Изменилась оценка {market} {name} {k}")
        (dev / f"{market}.json").write_text(
            json.dumps(compact(result), allow_nan=False)
        )
        print("::notice::", market, result["solver"])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("::error::" + traceback.format_exc()[-2500:].replace("\n", "%0A"))
        raise
