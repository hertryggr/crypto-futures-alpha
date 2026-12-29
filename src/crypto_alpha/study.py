"""Сводка по факторам на проверенных январских данных."""

import json
from pathlib import Path
import sys

import pandas as pd

from .features import factors
from .signal import diagnostic, targets


def study(out: Path) -> dict:
    manifest = json.loads((out / "manifest.json").read_text())
    bars = pd.read_parquet(out / "bars.parquet")
    config = manifest["config"]
    grid = pd.date_range(config["start"], config["end"], freq="h", inclusive="left")
    if len(bars) != len(grid)*len(config["symbols"]) or any(manifest["missing"].values()):
        raise ValueError("Incomplete pilot requires a coverage review")
    signals = factors(bars, config["min_quote_24h"])
    eligible = signals["momentum"].notna()
    y = targets(bars)
    results = pd.concat({name: diagnostic(x, y, eligible).set_index("cutoff")
                         for name, x in signals.items()}, names=["factor"])
    results.to_csv(out / "factors.csv")
    report = {
        "rows": bars.groupby("symbol").size().to_dict(),
        "sources": manifest["sources"],
        "breadth": eligible.loc[eligible.index.hour % 4 == 0].sum(axis=1).value_counts().to_dict(),
        "factors": {},
    }
    for name in signals:
        rows = results.loc[name]
        valid = rows[rows.status == "ok"].astype({"ic": float, "spread": float})
        if valid.empty:
            raise ValueError(f"No usable observations for {name}")
        report["factors"][name] = {
            "counts": rows.status.value_counts().to_dict(),
            "ic": valid.ic.mean(), "sd": valid.ic.std(),
            "positive": (valid.ic > 0).mean(), "spread_bp": valid.spread.mean()*10000,
            "halves": valid.ic.groupby(valid.index.day > 15).mean().tolist(),
            "daily": {str(t.date()): round(v, 6)
                      for t, v in valid.ic.groupby(valid.index.normalize()).mean().items()},
        }
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    summary = study(root)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("::notice title=Coverage::" + json.dumps({k: v for k, v in summary.items()
                                                   if k != "factors"}))
    for factor, stats in summary["factors"].items():
        print(f"::notice title={factor}::" + json.dumps({factor: stats}))
