"""Проверки оборота, риска и устойчивости на десяти контрактах."""
import traceback
from information import root, compact, verified_events, official, verify_current, panel
from pathlib import Path
import json
import pandas as pd
from crypto_alpha.economics import accounting
from crypto_alpha.comparison import fit_scores, buffer, weights

if __name__=="__main__":
    try:
        manifest=json.loads(Path("reports/settlements.json").read_text())
        events=verify_current(verified_events(manifest),manifest)
        df=panel(pd.read_parquet(root/"bars.parquet"),official())
        scores,_=fit_scores(df)
        w={k:buffer(scores[k].unstack()) for k in ("base","without","full")}
        w["vol_equal"]=weights(scores.volatility.unstack())
        output=accounting(root,df,events,w)
        (root/"economics.json").write_text(json.dumps(compact(output),allow_nan=False))
    except Exception:
        print("::error::"+traceback.format_exc()[-1200:].replace("\n"," "))
        raise
