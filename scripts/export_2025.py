"""Автономная выгрузка выплат по протоколу 2025 v1. Python 3.12."""
import csv
import hashlib
import io
import json
import math
import time
import zipfile
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

SYMBOLS = [s + "USDT" for s in (
    "BTC ETH BNB XRP ADA SOL DOGE LINK LTC AVAX AAVE ALGO ATOM BCH DOT ETC FIL "
    "NEAR SAND MANA TRX UNI XLM XMR EOS FTT LUNA MATIC AXS APT ARB OP SUI INJ RUNE 1000PEPE"
).split()]
START, END = 1735689600000, 1767225600000
API = "https://fapi.binance.com/fapi/v1/fundingRate"


def request(url):
    for attempt in range(5):
        time.sleep(0.8)
        try:
            with urlopen(url, timeout=40) as response:
                return json.load(response)
        except (URLError, TimeoutError) as error:
            if attempt == 4 or isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                raise
            delay = int(error.headers.get("Retry-After", 60)) if isinstance(error, HTTPError) else 0
            time.sleep(max(delay, 2**attempt))


def download(symbol):
    if symbol not in SYMBOLS:
        raise ValueError(symbol)
    cursor = START
    rows = []
    while cursor < END:
        page = request(f"{API}?symbol={symbol}&startTime={cursor}&endTime={END-1}&limit=1000")
        if not isinstance(page, list):
            raise ValueError("Неверный ответ")
        for item in page:
            t = item["fundingTime"]
            if item["symbol"] != symbol or not cursor <= t < END:
                raise ValueError(f"{symbol} повтор или неверное время {t}")
            rate, mark = item.get("fundingRate"), item.get("markPrice")
            if rate not in (None, "") and not abs(float(rate)) < 1:
                raise ValueError("Ставка")
            if mark not in (None, "") and not 0 < float(mark) < math.inf:
                raise ValueError("Цена")
            rows.append((t, symbol, rate, mark))
            cursor = t + 1
        if len(page) < 1000:
            break
    return rows


def main():
    report = {}
    path = "funding_2025.zip"
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as z:
        for symbol in SYMBOLS:
            try:
                rows = download(symbol)
            except HTTPError as e:
                if e.code != 400:
                    raise
                report[symbol] = {"error": 400}
                print(symbol, "HTTP 400")
                continue
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["time", "symbol", "rate", "mark"])
            writer.writerows(rows)
            raw = buf.getvalue().encode()
            z.writestr(symbol + ".csv", raw)
            times = [r[0] for r in rows]
            report[symbol] = dict(events=len(rows), first=min(times, default=None),
                last=max(times, default=None), missing=sum(not r[2] or not r[3] for r in rows),
                gaps=[[a,b] for a,b in zip(times,times[1:]) if not 3599000 <= b-a <= 28801000],
                sha256=hashlib.sha256(raw).hexdigest())
            print(symbol, len(rows), flush=True)
        z.writestr("coverage.json", json.dumps(report, indent=2))
    with zipfile.ZipFile(path) as z:
        if z.testzip() or not any(r.get("events") for r in report.values()):
            raise ValueError("Нет проверенных данных")
    print("Готово", path, "Требуют сверки", [s for s,r in report.items()
          if not r.get("events") or r["missing"] or r["gaps"]])


if __name__ == "__main__":
    main()
