"""Сверка публичных ставок с выгрузкой API без округления времени и ставок."""
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import base64
import csv
import io
import lzma
import tomllib
import zipfile

import numpy as np
import pandas as pd

YEAR = pd.Timestamp("2024-01-01", tz="UTC")
STOP = pd.Timestamp("2025-01-01", tz="UTC")
START = pd.Timestamp("2022-01-01", tz="UTC")


def digest(rows):
    return sha256("".join(f"{line}\n" for line in rows).encode()).hexdigest()


def canonical(df):
    """Фиксируем каждую пару время–ставка, включая миллисекунды."""
    if df.duplicated(["symbol", "time"]).any() or df.time.isna().any():
        raise ValueError("Повтор или пропуск времени выплаты")
    if not ((df.time >= START) & (df.time < STOP)).all() or (df.time.dt.nanosecond != 0).any() or (
            df.time.dt.microsecond % 1000 != 0).any():
        raise ValueError("Нарушена точность или границы периода")
    if not all(x.is_finite() and abs(x) < 1 for x in df.rate):
        raise ValueError("Некорректная ставка")
    return df.sort_values(["symbol", "time"], ignore_index=True)


def rate_hashes(frame):
    df = canonical(frame)
    return {symbol: digest(f"{symbol},{t.value//10**6},{format(r.normalize(),'f')}"
                           for t, r in zip(x.time, x.rate))
            for symbol, x in df.groupby("symbol")}


def price_hash(df):
    return digest(f"{s},{t.value//10**6},{format(Decimal(str(m)).normalize(),'f')}"
                  for s, t, m in zip(df.symbol, df.time, df.mark))


def load_export(path, symbols, *, coverage=False):
    """Читаем файлы прямо из ZIP. Только пустое поле означает неизвестную цену."""
    items, hashes = [], {}
    with zipfile.ZipFile(path) as z:
        names = {f"{s}.csv" for s in symbols}
        expected = names | ({"coverage.json"} if coverage else set())
        if set(z.namelist()) != expected or len(z.namelist()) != len(expected):
            raise ValueError("Нужен один CSV на каждый контракт")
        for name in sorted(names):
            if z.getinfo(name).file_size > 5_000_000:
                raise ValueError(name)
            raw = z.read(name)
            hashes[name] = sha256(raw).hexdigest()
            rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
            fields = ["time","rate","mark","symbol"]
            if next(rows, []) != fields:
                raise ValueError(f"{name}: неверный заголовок")
            records = list(rows)
            if not records or any(len(row)!=4 for row in records):
                raise ValueError(f"{name}: неверная ширина строки")
            df = pd.DataFrame(records, columns=fields)
            if not df.symbol.eq(name[:-4]).all() or not df.time.str.contains(r"(?:Z|\+00:00)$").all():
                raise ValueError(f"{name}: контракт или часовой пояс")
            df.time = pd.to_datetime(df.time, format="ISO8601", utc=True)
            df.rate = df.rate.map(Decimal)
            known = df.mark.ne("")
            values = df.loc[known, "mark"].map(Decimal)
            if not all(m.is_finite() and 0 < m < 10**9 and Decimal(str(float(m))) == m for m in values):
                raise ValueError(f"{name}: некорректная цена")
            df.mark = df.mark.replace("", None).astype(float)
            items.append(df)
    return canonical(pd.concat(items)), hashes


def audit(path, reference=None):
    symbols = tomllib.loads(Path("configs/continuous.toml").read_text())["symbols"]
    df, files = load_export(path, symbols)
    hashes = rate_hashes(df)
    if reference is not None and hashes != reference:
        raise ValueError(f"Расхождение событий: {[s for s in symbols if hashes[s]!=reference.get(s)]}")
    coverage = {}
    for symbol, x in df.groupby("symbol"):
        first = x.loc[x.mark.notna(), "time"].min()
        if pd.isna(first) or x.loc[x.time>=first, "mark"].isna().any():
            raise ValueError(f"{symbol}: пропуски после первой цены")
        coverage[symbol] = {"first":str(first), "years":{
            str(y):[len(g),int(g.mark.count())] for y,g in x.groupby(x.time.dt.year)}}
    current = df[df.time>=YEAR]
    if current.mark.isna().any() or len(current)!=10980:
        raise ValueError("Для 2024 года необходимы все цены")
    return df, dict(zip_sha256=sha256(path.read_bytes()).hexdigest(), files=files,
                    rates=hashes, rates2024=rate_hashes(current),
                    marks2024=price_hash(current), coverage=coverage)


def pack_prices(events):
    """Только публичные цены за 2024 год, в порядке сверенного расписания."""
    scale = 10**8
    units = [Decimal(str(m))*scale for m in events.mark]
    if not all(x.is_finite() and 0 < x < 10**17 and x == int(x) for x in units):
        raise ValueError("Цена не представима с точностью до восьми знаков")
    raw = np.array(units, dtype="<i8").tobytes()
    return base64.b64encode(lzma.compress(raw)).decode("ascii")


def unpack_prices(schedule, packed, expected):
    size = 8*len(schedule)
    reader = lzma.LZMADecompressor(memlimit=32*1024**2)
    raw = reader.decompress(base64.b64decode(packed, validate=True), max_length=size+1)
    if len(raw) != size or not reader.eof or reader.unused_data:
        raise ValueError("Нарушена длина ряда цен")
    events = schedule.assign(mark=np.frombuffer(raw, dtype="<i8")/1e8)
    if price_hash(events) != expected:
        raise ValueError("Цены или порядок событий изменились")
    return events

def verify_current(events, manifest):
    """Проверяем полный календарь до отбора событий для конкретной позиции."""
    current = canonical(events)
    if (rate_hashes(current) != manifest["rates2024"]
            or price_hash(current) != manifest["marks2024"]):
        raise ValueError("Неполный или изменённый ряд выплат")
    return current
