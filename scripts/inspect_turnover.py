"""Находим расхождения оборота с диапазоном цен."""
from pathlib import Path
import pandas as pd
from crypto_alpha.archive import FIELDS

for path in sorted(Path("data/history/raw").glob("*.zip")):
    df = pd.read_csv(path, names=FIELDS, header=None, low_memory=False)
    if df.iloc[0, 0] == "open_time":
        df = df.iloc[1:]
    df = df.astype(float)
    for size, quote in [(df.volume, df.quote_volume),
                        (df.taker_buy_volume, df.taker_buy_quote_volume)]:
        tolerance = 1e-8 + quote * 1e-10
        bad = (quote < df.low*size-tolerance) | (quote > df.high*size+tolerance)
        if bad.any():
            print(f"::notice::{path.name} {size.name} {bad.sum()} {df[bad].head(3).values.tolist()}")
