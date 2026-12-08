"""Downloads the start of two FineWeb GPT-2 token shards (kjj0/fineweb100B-gpt2 on Hugging Face, about 26 MB)
and writes the word-level data tm.py reads: dataw/train_w4k.npy (12M tokens) and dataw/val_w4k.npy (1M tokens).
Each GPT-2 token in w4k_vocab.txt (3,998 ids, the most common in the first 20M training tokens) becomes its line
number; every other token becomes 3998 (unknown).
usage: python3 testbed/prepare_data.py"""
import os, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://huggingface.co/datasets/kjj0/fineweb100B-gpt2/resolve/main/{}"


def head(name, ntok):
    req = urllib.request.Request(URL.format(name), headers={"Range": f"bytes=0-{1024 + 2 * ntok - 1}"})
    with urllib.request.urlopen(req) as r:
        b = r.read()
    assert len(b) == 1024 + 2 * ntok, f"{name}: got {len(b)} bytes"
    return np.frombuffer(b, dtype=np.uint16, offset=1024).astype(np.int64)


vocab = np.loadtxt(os.path.join(HERE, "w4k_vocab.txt"), dtype=np.int64)
look = np.full(65536, len(vocab), np.int64); look[vocab] = np.arange(len(vocab))
out = os.path.join(HERE, "dataw"); os.makedirs(out, exist_ok=True)
for name, ntok, f in [("fineweb_train_000001.bin", 12_000_000, "train_w4k.npy"), ("fineweb_val_000000.bin", 1_000_000, "val_w4k.npy")]:
    print("downloading", name); np.save(os.path.join(out, f), look[head(name, ntok)].astype(np.uint16))
print("wrote", out)
