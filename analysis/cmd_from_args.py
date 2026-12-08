"""Turns a results.jsonl row's args back into the tm.py command line (every flag explicit)."""
import json, sys
SKIP = {"tag", "out", "dev", "threads", "dumptok"}
def cmd(args, tag, **over):
    a = dict(args); a.update(over)
    parts = ["python3", "tm.py", "--threads", "1", "--tag", tag]
    for k, v in a.items():
        if k in SKIP or v == "" or v is None: continue
        parts += [f"--{k}", str(v)]
    return " ".join(parts)
