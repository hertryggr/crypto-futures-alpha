"""Группируем небольшие сводки в пределах размера уведомления GitHub."""
import json
from pathlib import Path
import sys

name_file = "exact" if sys.argv[2:] == ["exact"] else "allocation"
results = json.loads(Path(f"data/history/{name_file}.json").read_text())
parts = [{}]
for name, value in results.items():
    if len(json.dumps({**parts[-1], name:value})) > 3700:
        parts.append({})
    parts[-1][name] = value
assert len(parts) <= 40
start = int(sys.argv[1])
for part in parts[start:start+8]:
    print("::notice::"+json.dumps({name_file:part}))
