"""Download TinyStories from Hugging Face and encode it with our tokenizer.

Produces the same flat uint16 shards as model/data.py so model/train.py can read
it unchanged. Intended for a fresh Colab VM: no local dataset or upload needed.

    python -m model.data_tinystories --max-tokens 100000000 --force
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
from tokenizers import Tokenizer

from model.data import EOS

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "tokenizer" / "artifacts"
OUTPUT = ROOT / "model" / "data"
SOURCE = ROOT / "dataset" / "tinystories"

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
TRAIN_FILE = "TinyStories-train.txt"
VALID_FILE = "TinyStories-valid.txt"
BATCH_STORIES = 512


def download(name):
    SOURCE.mkdir(parents=True, exist_ok=True)
    target = SOURCE / name
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"using cached {name} ({target.stat().st_size / 2**20:.0f} MiB)", flush=True)
        return target
    url = f"{BASE_URL}/{name}"
    print(f"downloading {url} ...", flush=True)
    tmp = target.with_name(name + ".tmp")
    started = time.perf_counter()
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as handle:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            handle.write(block)
    tmp.replace(target)
    print(f"  {target.stat().st_size / 2**20:.0f} MiB in {time.perf_counter() - started:.0f}s",
          flush=True)
    return target


def encode_file(path, tokenizer, max_tokens, max_lines=None, label="train"):
    """Stream stories, append <eos> after each, stop once max_tokens is reached."""
    ids = []
    written = stories = chars = lines = 0
    started = time.perf_counter()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        pending = []
        for line in handle:
            lines += 1
            if max_lines is not None and lines > max_lines:
                break
            text = line.strip()
            if not text:
                continue
            pending.append(text)
            chars += len(text)
            if len(pending) >= BATCH_STORIES:
                for encoding in tokenizer.encode_batch(pending):
                    ids.extend(encoding.ids)
                    ids.append(EOS)
                stories += len(pending)
                pending = []
                if len(ids) >= max_tokens:
                    ids = ids[:max_tokens]
                    break
            if stories and stories % (BATCH_STORIES * 100) == 0:
                rate = len(ids) / (time.perf_counter() - started)
                eta = max(0, max_tokens - len(ids)) / rate / 60 if rate else 0
                print(f"{label}: {len(ids):,} tokens, {stories:,} stories, "
                      f"{rate:,.0f} tok/s, eta {eta:.1f} min", flush=True)
        if pending and len(ids) < max_tokens:
            for encoding in tokenizer.encode_batch(pending):
                ids.extend(encoding.ids)
                ids.append(EOS)
            stories += len(pending)
        ids = ids[:max_tokens]
    return np.array(ids, dtype=np.uint16), stories, chars


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tokens", type=int, default=100_000_000,
                        help="target training tokens (one epoch = max_tokens)")
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--max-lines", type=int, default=None,
                        help="optional cap on source stories read")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    for label in ("train", "val"):
        out = args.out_dir / f"{label}.bin"
        if out.exists() and not args.force:
            raise SystemExit(f"{out} exists; pass --force to overwrite")

    train_src = download(TRAIN_FILE)
    valid_src = download(VALID_FILE)
    tokenizer = Tokenizer.from_file(str(ARTIFACTS / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for label, src, budget, lines in (
        ("train", train_src, args.max_tokens, args.max_lines),
        ("val", valid_src, args.val_tokens, None),
    ):
        started = time.perf_counter()
        array, stories, chars = encode_file(src, tokenizer, budget, lines, label)
        out = args.out_dir / f"{label}.bin"
        array.tofile(out)
        meta = {
            "label": label,
            "source": f"{BASE_URL}/{src.name}",
            "stories": stories,
            "tokens": int(array.size),
            "characters": chars,
            "chars_per_token": chars / max(1, int(array.size)),
            "seconds": round(time.perf_counter() - started, 1),
            "bytes": out.stat().st_size,
            "tokenizer_sha256": hashlib.sha256((ARTIFACTS / "tokenizer.json").read_bytes()).hexdigest(),
        }
        (args.out_dir / f"{label}.meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{label}: wrote {meta['tokens']:,} tokens ({meta['bytes'] / 2**20:.1f} MiB) "
              f"from {stories:,} stories in {meta['seconds'] / 60:.1f} min",
              flush=True)


if __name__ == "__main__":
    main()
