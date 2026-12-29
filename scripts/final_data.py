"""Месячные архивы только за итоговый период. Протокол e3f49f1."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.error import HTTPError

import pandas as pd
from crypto_alpha.archive import ROOT, parse, fetch
from export_2025 import SYMBOLS, API, START, END

ROOT_DIR = Path("data/final")
RAW = ROOT_DIR / "raw"


def sources():
    for s in SYMBOLS:
        for i in range(1, 13):
            m = f"2025-{i:02d}"
            yield s, m, "bars", f"{ROOT}/{s}/1h/{s}-1h-{m}.zip"
            yield s, m, "rates", f"{ROOT[:-6]}fundingRate/{s}/{s}-fundingRate-{m}.zip"


def acquire(job):
    _, _, _, url = job
    name = url.split("/")[-1]
    path = RAW / name
    try:
        digest, filename = fetch(url + ".CHECKSUM").decode().split()
    except HTTPError as e:
        if e.code == 404:
            return name, None
        raise
    raw = path.read_bytes() if path.exists() else fetch(url)
    if filename.lstrip("*") != name or sha256(raw).hexdigest() != digest:
        raise ValueError(name)
    path.write_bytes(raw)
    return name, digest


def audit():
    manifest = json.loads((RAW / "hashes.json").read_text())
    frames = {"bars": [], "rates": []}
    rejected = {}
    for s, m, kind, url in sources():
        name = url.split("/")[-1]
        if manifest[name] is None:
            continue
        path = RAW / name
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != manifest[name]:
            raise ValueError(name)
        if kind == "bars":
            df = parse(raw, path.stem + ".csv", pd.Timestamp(m, tz="UTC"), None)
            if df.attrs["quarantine"]:
                rejected[name] = list(map(int, df.attrs["quarantine"]))
            df = df.reset_index()
        else:
            df = pd.read_csv(path)
            df["time"] = pd.to_datetime(df.calc_time, unit="ms", utc=True)
            df["rate"] = df.last_funding_rate
            if (
                df.empty
                or not df.rate.abs().lt(1).all()
                or not df.time.is_unique
                or not df.time.is_monotonic_increasing
                or not df.time.dt.strftime("%Y-%m").eq(m).all()
            ):
                raise ValueError(name)
        frames[kind].append(df.assign(symbol=s))
    stats = dict(hashes=manifest, rejected=rejected, coverage={})
    for key, parts in frames.items():
        full = pd.concat(parts, ignore_index=True)
        full.to_parquet(ROOT_DIR / f"{key}.parquet")
        for s in SYMBOLS:
            x = full[full.symbol == s]
            t = x.hour if key == "bars" else x.time
            gaps = t.diff() > pd.Timedelta(hours=1 if key == "bars" else 9)
            stats["coverage"].setdefault(s, {})[key] = dict(
                n=len(t),
                first=str(t.min()),
                last=str(t.max()),
                gaps=list(zip(t.shift()[gaps].astype(str), t[gaps].astype(str))),
                zero=int(x.quote_volume.eq(0).sum()) if key == "bars" else None,
            )
    (ROOT_DIR / "audit.json").write_text(json.dumps(stats, sort_keys=True))
    print(
        "::notice::"
        + json.dumps(
            {s: [r[k]["n"] for k in frames] for s, r in stats["coverage"].items()}
        )
    )


if __name__ == "__main__":
    if sys.argv[1] == "acquire":
        RAW.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(10) as pool:
            hashes = dict(pool.map(acquire, sources()))
        (RAW / "hashes.json").write_text(json.dumps(hashes))
        try:
            print(
                "::notice::API",
                len(
                    json.loads(
                        fetch(
                            f"{API}?symbol=BTCUSDT&startTime={START}&endTime={END-1}&limit=1"
                        )
                    )
                ),
            )
        except HTTPError as e:
            print("::notice::API HTTP", e.code)
    elif sys.argv[1] == "audit":
        audit()
