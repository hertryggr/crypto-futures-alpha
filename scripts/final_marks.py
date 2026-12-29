"""Сверка расписания и перенос публичных цен без добавления исходных данных в Git."""

from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys
import zipfile

import pandas as pd
from crypto_alpha.settlement_data import pack_prices, unpack_prices, price_hash, digest
from crypto_alpha.final import FIRST, END
from export_2025 import SYMBOLS

MANIFEST = Path("reports/marks_2025.json")
CACHE = Path("data/final")


def rate_hash(df):
    return digest(
        f"{s},{t.value//10**6},{Decimal(str(r)).normalize():f}"
        for s, t, r in zip(df.symbol, df.time, df.rate)
    )


def read_export(path):
    frames = []
    with zipfile.ZipFile(path) as z:
        names = [s + ".csv" for s in SYMBOLS] + ["coverage.json"]
        if sorted(z.namelist()) != sorted(names):
            raise ValueError("Состав ZIP")
        report = json.loads(z.read("coverage.json"))
        for s in SYMBOLS:
            name = s + ".csv"
            if sha256(z.read(name)).hexdigest() != report[s]["sha256"]:
                raise ValueError(name)
            with z.open(name) as f:
                part = pd.read_csv(f, dtype=str)
            if (
                list(part) != ["time", "symbol", "rate", "mark"]
                or not part.symbol.eq(s).all()
            ):
                raise ValueError(name)
            if not part.empty:
                frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    df.time = pd.to_datetime(df.time.astype("int64"), unit="ms", utc=True)
    if (
        df.duplicated(["symbol", "time"]).any()
        or df.isna().any().any()
        or not df.time.between(FIRST, END, inclusive="left").all()
        or not df.rate.astype(float).abs().lt(1).all()
    ):
        raise ValueError("События API")
    return df.sort_values(["symbol", "time"], ignore_index=True)


def prepare(path):
    df = read_export(path)
    audit = json.loads(Path("reports/audit_2025.json").read_text())
    for s in SYMBOLS:
        if df.symbol.eq(s).sum() != audit["coverage"][s]["rates"]["n"]:
            raise ValueError(s)
    groups, payloads = [], []
    for i in range(0, 36, 9):
        names = SYMBOLS[i : i + 9]
        part = df[df.symbol.isin(names)]
        packed = pack_prices(part)
        assert len(packed) < 65000
        unpack_prices(part.drop(columns="mark"), packed, price_hash(part))
        groups.append(dict(names=names, n=len(part), prices=price_hash(part)))
        payloads.append(packed)
    return (
        dict(
            zip=sha256(path.read_bytes()).hexdigest(),
            rates=rate_hash(df),
            marks=price_hash(df),
            n=len(df),
            groups=groups,
        ),
        payloads,
    )


def verified(path, rates):
    meta = json.loads(MANIFEST.read_text())
    schedule = rates.sort_values(["symbol", "time"], ignore_index=True)
    if rate_hash(schedule) != meta["rates"] or len(schedule) != meta["n"]:
        raise ValueError("Расхождение календаря или ставок с архивом")
    if path == "cached":
        parts = []
        for i, g in enumerate(meta["groups"]):
            sub = schedule[schedule.symbol.isin(g["names"])]
            parts.append(
                unpack_prices(sub, (CACHE / f"group{i}.txt").read_text(), g["prices"])
            )
        events = pd.concat(parts).sort_values(["symbol", "time"], ignore_index=True)
    else:
        events = read_export(Path(path))
    if price_hash(events) != meta["marks"] or rate_hash(events) != meta["rates"]:
        raise ValueError("Изменились ставки или расчётные цены")
    print("::notice::Сверены время, ставки и цены", len(events))
    return events.astype({"rate": float, "mark": float})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        meta, payloads = prepare(Path(sys.argv[1]))
        if meta != json.loads(MANIFEST.read_text()):
            raise ValueError("Другая выгрузка")
        if (
            subprocess.check_output(
                ["gh", "repo", "view", "--json", "visibility", "--jq", ".visibility"]
            ).strip()
            != b"PRIVATE"
        ):
            raise ValueError("Требуется закрытый репозиторий")
        for i, payload in enumerate(payloads):
            subprocess.run(
                ["gh", "workflow", "run", "final.yml", "--ref", "main", "--json"],
                input=json.dumps(dict(mode="stage", batch=str(i), prices=payload)),
                text=True,
                check=True,
            )
    else:
        args = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["inputs"]
        i = int(args["batch"])
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / f"group{i}.txt").write_text(args["prices"])
