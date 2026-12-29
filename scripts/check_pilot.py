"""Сверяем контрольные суммы и результаты с сохранённым расчётом."""
import json
from pathlib import Path
import sys

reference = json.loads(Path("reports/pilot.json").read_text())
current = json.loads(Path(sys.argv[1]).read_text())
for sample in (reference, current):
    for record in sample["sources"]:
        del record["retrieved"]
if reference["sources"] != current["sources"]:
    raise ValueError("Archive revision detected. Review the vendor checksums.")
if reference != current:
    raise ValueError("Pilot diagnostics changed.")
