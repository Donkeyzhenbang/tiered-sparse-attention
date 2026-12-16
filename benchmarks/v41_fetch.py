"""Fetch just the text backbone's attention tensors from a fixed V4.1 revision."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time


REV = "314113f8a7dadb388215396ba5fbee2c610a04d6"
BASE = f"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/{REV}"
DEFAULT = Path.home() / ".cache" / "tiered_attn" / REV / "backbone"
MANIFEST = Path(__file__).with_name("v41_sha256.json")
CHUNK = 16 << 20


def read_range(url, lo, hi):
    import requests

    for attempt in range(6):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={lo}-{hi - 1}"},
                stream=True,
                timeout=(12, 100),
            ) as response:
                if response.status_code != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {lo}-{hi - 1}/"):
                    raise RuntimeError(
                        f"invalid range {lo}:{hi}, status {response.status_code}"
                    )
                data = response.content
                if len(data) != hi - lo:
                    raise RuntimeError("short read")
                return data
        except (requests.RequestException, RuntimeError):
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def layer_path(cache, layer):
    return cache / f"layer-{layer:02d}.safetensors"


def fetch_layer(cache, i, expected):
    path = layer_path(cache, i)
    if path.exists() and expected and digest(path) == expected:
        return expected
    url = f"{BASE}/model-{i + 3:05d}-of-00048.safetensors"
    tmp = cache / f"parts-{i}"
    tmp.mkdir(exist_ok=True)

    def piece(a, b):
        file = tmp / f"{a}-{b}.bin"
        if file.exists() and file.stat().st_size == b - a:
            return file.read_bytes()
        data = read_range(url, a, b)
        file.write_bytes(data)
        return data

    raw = piece(0, 1 << 20)
    base = 8 + int.from_bytes(raw[:8], "little")
    if base > len(raw):
        raw = piece(0, base)
    header = json.loads(raw[8:base])
    prefix = f"layers.{i}.attn."
    keys = sorted(
        [k for k in header if k.startswith(prefix)],
        key=lambda k: header[k]["data_offsets"][0],
    )
    if not keys or prefix + "attn_sink" not in keys:
        raise ValueError("unexpected shard map")
    spans = []
    packed = {}
    end = 0
    for k in keys:
        item = header[k]
        a, b = item["data_offsets"]
        packed[k[len(prefix) :]] = {**item, "data_offsets": [end, end + b - a]}
        end += b - a
        if spans and spans[-1][1] == a:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    meta = json.dumps(packed, separators=(",", ":"), sort_keys=True).encode()
    meta += b" " * (-len(meta) % 8)
    dest = path.with_suffix(".part")
    with dest.open("wb") as out:
        out.write(len(meta).to_bytes(8, "little") + meta)
        for lo, hi in spans:
            for start in range(base + lo, base + hi, CHUNK):
                stop = min(start + CHUNK, base + hi)
                out.write(raw[start:stop] if stop <= len(raw) else piece(start, stop))
    actual = digest(dest)
    if expected and actual != expected:
        raise ValueError(f"checksum mismatch in layer {i}")
    dest.replace(path)
    for file in tmp.glob("*.bin"):
        file.unlink()
    tmp.rmdir()
    print("ready", i, path.stat().st_size, actual, flush=True)
    return actual


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=DEFAULT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--generate-manifest", action="store_true")
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    entries = {} if args.generate_manifest else json.loads(MANIFEST.read_text())
    with ThreadPoolExecutor(args.workers) as ex:
        jobs = [
            ex.submit(
                fetch_layer,
                args.cache,
                i,
                entries.get(str(i)) if args.generate_manifest else entries[str(i)],
            )
            for i in range(40)
        ]
        hashes = {str(i): f.result() for i, f in enumerate(jobs)}
    if args.generate_manifest:
        MANIFEST.write_text(json.dumps(hashes, indent=2) + "\n")
