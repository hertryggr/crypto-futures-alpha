"""Выводим сводки по отдельности с учётом ограничения размера сообщения."""
import json
from pathlib import Path
import sys
results = json.loads(Path("data/history/models.json").read_text())
start = int(sys.argv[1])
for k in list(results)[start:start+8]:
    print("::notice::"+json.dumps({k: results[k]}))
