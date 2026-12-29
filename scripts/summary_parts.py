"""Передаём только итоговые оценки через уведомления проверки GitHub."""
import base64
import hashlib
import json
import lzma
from pathlib import Path
import sys


def chunks(raw):
    text = base64.b64encode(lzma.compress(raw)).decode()
    parts = [text[i:i+3200] for i in range(0,len(text),3200)]
    if len(parts)>32:
        raise ValueError("Слишком большая сводка")
    return [dict(part=i,n=len(parts),data=x,sha256=hashlib.sha256(raw).hexdigest())
            for i,x in enumerate(parts)]


def collect(notices):
    parts = [json.loads(a["message"]) for a in notices if a["message"].startswith('{"part":')]
    parts.sort(key=lambda x:x["part"])
    if not parts or [x["part"] for x in parts]!=list(range(parts[0]["n"])):
        raise ValueError("Неполная сводка")
    raw = lzma.decompress(base64.b64decode("".join(x["data"] for x in parts)))
    if hashlib.sha256(raw).hexdigest()!=parts[0]["sha256"]:
        raise ValueError("Нарушена целостность")
    return json.loads(raw)


if __name__=="__main__":
    name=sys.argv[1]
    if sys.argv[2]=="read":
        print(json.dumps(collect(json.load(sys.stdin)),indent=2,ensure_ascii=False))
    else:
        start=int(sys.argv[2])
        for item in chunks(Path(f"data/history/{name}.json").read_bytes())[start:start+8]:
            print("::notice::"+json.dumps(item))
