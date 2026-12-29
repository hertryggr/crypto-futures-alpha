"""Выгружаем расчётные цены Binance и сверяем число событий с архивом."""
import json
from pathlib import Path
import tomllib

import pandas as pd

from crypto_alpha.funding import settlements


def main():
    cfg = tomllib.loads(Path("configs/continuous.toml").read_text(encoding="utf-8"))
    audit = json.loads(Path("reports/funding.json").read_text(encoding="utf-8"))
    out = Path("data/settlements")
    out.mkdir(parents=True, exist_ok=True)
    panels = {}
    for symbol in cfg["symbols"]:
        events = settlements(symbol, pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["end"]))
        expected = audit[symbol]["events"]
        if len(events) != expected:
            raise ValueError(f"{symbol}: получено {len(events)}, ожидалось {expected}. Проверьте архив.")
        panels[symbol] = events.assign(symbol=symbol)
        print(symbol, len(events), "из них с ценой", events.mark.count())
    for symbol, df in panels.items():
        df.to_csv(out/f"{symbol}.csv", index_label="time")
    print("Сохранено событий:", sum(map(len, panels.values())))


if __name__ == "__main__":
    main()
