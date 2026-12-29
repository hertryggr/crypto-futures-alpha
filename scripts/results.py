"""Публикуем небольшие части сводки в журнале проверки."""
import json
from pathlib import Path
import sys

root = Path("data/history")
if sys.argv[1] == "sources":
    sources = json.loads((root/"manifest.json").read_text())["sources"]
    result = {x["url"].split("/")[-1]: x["sha256"] for x in sources}
else:
    result = json.loads((root/"results.json").read_text())
if sys.argv[1] != "sources":
    for key in ["ic", "bp"]:
        series = result.pop(key)
        for i in [0, 3]:
            result[key+str(i)] = dict(list(series.items())[i:i+3])
items = list(result.items())
size = 30 if sys.argv[1] == "sources" else 1
for i in range(int(sys.argv[2]), min(int(sys.argv[2])+size*9, len(items)), size):
    print("::notice::"+json.dumps(dict(items[i:i+size]), separators=(",", ":")))
