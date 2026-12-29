"""Проверка доступности источников без выгрузки больших файлов."""
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import json
from crypto_alpha.archive import ROOT

urls = {"catalog":"https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=data/futures/um/monthly/fundingRate/&max-keys=10",
        "listing":"https://www.binance.com/en/support/announcement/list/48",
        "delisting":"https://www.binance.com/en/support/announcement/list/161",
        "rules":"https://www.binance.com/en/futures/trading-rules/perpetual",
        "fees":"https://www.binance.com/en/fee/futureFee",
        "rates":"https://fapi.binance.com/fapi/v1/fundingRate?symbol=APTUSDT&startTime=1704067200000&endTime=1704153599999&limit=1"}
for name, unit, period in [("metrics","","2024-01-02"),("bookTicker","","2024-01-02"),
                           ("indexPriceKlines","1h","2024-01"),("premiumIndexKlines","1h","2024-01")]:
    base = ROOT.replace("klines",name)
    if len(period)>7:
        base = base.replace("monthly","daily")
    urls[name] = base+"/BTCUSDT/"+(unit+"/" if unit else "")+"BTCUSDT-"+(unit+"-" if unit else name+"-")+period+".zip.CHECKSUM"
results = {}
for k,url in urls.items():
    try:
        with urlopen(Request(url), timeout=12) as res:
            raw=res.read(2048)
            results[k]=[res.status,len(raw),res.headers.get_content_type(),
                        raw[:120].decode(errors="replace") if k in ["metrics","bookTicker","indexPriceKlines","premiumIndexKlines","rates","catalog"] else ""]
    except HTTPError as e:
        results[k]=e.code
    except OSError as e:
        results[k]=str(e)
print("::notice::"+json.dumps({"sources":results}))
