"""Сверка календаря и передача только производных сумм на единицу актива."""
import json
import os
from pathlib import Path
import subprocess
import sys
from crypto_alpha.additional import audit_extra, schedule, units, unit_hash
from crypto_alpha.settlement_data import pack_prices, unpack_prices

root=Path("data/extended")
manifest=json.loads(Path("reports/additional.json").read_text())
repo="hertryggr/crypto-futures-alpha"
if len(sys.argv)==2:
    df,report=audit_extra(Path(sys.argv[1]))
    if report["groups"]!=manifest["groups"] or report["rates"]!=manifest["rates"]:
        raise ValueError("Выгрузка отличается от сверенной")
    if json.loads(subprocess.check_output(["gh","repo","view",repo,"--json","visibility"]))["visibility"]!="PRIVATE":
        raise ValueError("Нужен закрытый репозиторий")
    for i,g in enumerate(report["groups"]):
        packed=pack_prices(df[df.symbol.isin(g["names"])])
        subprocess.run(["gh","workflow","run","stage.yml","--repo",repo,"--ref","main","--json"],
                       input=json.dumps({"prices":packed,"group":str(i)}),text=True,check=True)
else:
    try:
        args=json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["inputs"]
        i=int(args["group"])
        g=manifest["groups"][i]
        df=schedule(root,manifest)
        part=df[df.symbol.isin(g["names"])]
        result=units(unpack_prices(part,args["prices"],g["prices"]))
        if unit_hash(result)!=g["unit"]:
            raise ValueError("Изменились выплаты")
        (root/f"unit{i}.bin").write_bytes(result.unit.to_numpy(dtype="<f8").tobytes())
        print(f"::notice::Проверено {len(df)} ставок, группа {i}, цен {len(result)}")
    except ValueError as exc:
        print("::error::"+str(exc)[:200])
        raise
