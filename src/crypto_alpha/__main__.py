import argparse
import logging
import tomllib
from pathlib import Path

from .archive import ingest
from .signal import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/pilot"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = tomllib.loads(args.config.read_text())
    bars = ingest(config, args.out)
    if bars.empty:
        raise ValueError("No matching candles")
    result = evaluate(bars, config["min_quote_24h"])
    result.to_csv(args.out / "diagnostics.csv", index=False)
    print(result.status.value_counts())
    valid = result[result.status == "ok"]
    if len(valid):
        print(valid[["ic", "spread"]].mean())


if __name__ == "__main__":
    main()
