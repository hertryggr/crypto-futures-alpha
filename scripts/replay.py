"""Сверяем обе стороны расчёта до запуска портфелей."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from check_rates import official
from crypto_alpha.replay import replay
from crypto_alpha.settlement_data import YEAR, audit, rate_hashes, unpack_prices


def verified_events(manifest, path=None):
    reference = official()
    if rate_hashes(reference) != manifest["rates"]:
        raise ValueError("Изменились ставки или расписание в архивах")
    current = reference[reference.time >= YEAR].reset_index(drop=True)
    if path is not None or len(sys.argv) == 2:
        df, report = audit(Path(path or sys.argv[1]), manifest["rates"])
        if report["marks2024"] != manifest["marks2024"]:
            raise ValueError("Цены отличаются от проверенной версии")
        return df[df.time >= YEAR].reset_index(drop=True)
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    return unpack_prices(current, event["inputs"]["prices"], manifest["marks2024"])


def check_previous(results):
    old = json.loads(Path("reports/portfolio.json").read_text())
    model = json.loads(Path("reports/models.json").read_text())
    for key, row in old.items():
        if isinstance(row, dict) and "gross" in row:
            np.testing.assert_allclose([results[key]["gross"],results[key]["before"]],
                                       [row["gross"],row["after"]], atol=1e-5, err_msg=key)
    for name, row in model.items():
        if "buffer" in row:
            for rule, value in [("buffer",row["buffer"][2]),("equal",row["cost"]["5"])]:
                key = name+"_"+rule
                np.testing.assert_allclose(results[key]["before"],value,atol=1e-5,err_msg=key)


if __name__ == "__main__":
    root = Path("data/history")
    try:
        manifest = json.loads(Path("reports/settlements.json").read_text())
        results = replay(root, verified_events(manifest), manifest)
        check_previous(results)
        def compact(x):
            if isinstance(x,dict):
                return {k:compact(v) for k,v in x.items()}
            if isinstance(x,list):
                return [compact(v) for v in x]
            return None if x is None else float(f"{x:.9g}")
        (root/"exact.json").write_text(json.dumps(compact(results), allow_nan=False))
        print("Проверено портфелей:", sum("gross" in x for x in results.values()))
    except Exception as exc:
        print("::error::"+type(exc).__name__+" "+str(exc).replace("\n"," ")[:500])
        raise
