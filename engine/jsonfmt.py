"""Write JSON that stays readable for humans: short lists/objects on one line."""
import json
from pathlib import Path


def dumps(o, ind=0) -> str:
    flat = json.dumps(o)
    if not isinstance(o, (dict, list)) or len(flat) <= 90 and (ind >= 4 or isinstance(o, list)):
        return flat
    pad = " " * (ind + 2)
    if isinstance(o, dict):
        if not o:
            return "{}"
        body = ",\n".join(f"{pad}{json.dumps(k)}: {dumps(v, ind + 2)}" for k, v in o.items())
        return "{\n" + body + "\n" + " " * ind + "}"
    if not o:
        return "[]"
    return "[\n" + ",\n".join(pad + dumps(v, ind + 2) for v in o) + "\n" + " " * ind + "]"


def save(path: Path, data):
    Path(path).write_text(dumps(data) + "\n", encoding="utf-8")
