"""Exercise a local OpenAI-compatible vLLM endpoint with fixed decode lengths."""

import argparse
import concurrent.futures as futures
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen


def prompt(i, repeats, shared=False):
    # Vary the leading request ID to distinguish requests in a continuous batch.
    base = f"Document {i}. The access code is {2300 + i}. "
    body = "Each sensor stores a timestamp, temperature and voltage. " * repeats
    if shared:
        base, body = body, base
    return f"User: {base}{body}What is the access code? Answer with the number only.\n\nAssistant:"


def request(args, i, repeats):
    text = prompt(i, repeats, getattr(args, "shared_prefix", False))
    body = dict(
        model=args.model,
        prompt=text,
        temperature=0,
        max_tokens=args.tokens,
        ignore_eos=True,
        stream=True,
        return_token_ids=True,
        seed=17,
    )
    req = Request(
        f"http://127.0.0.1:{args.port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    ids = []
    timestamps = []
    prompt_ids = []
    done = False
    t = time.perf_counter()
    with urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            message = json.loads(data)
            choice = message["choices"][0]
            if choice.get("prompt_token_ids"):
                prompt_ids = choice["prompt_token_ids"]
            delta = choice.get("token_ids") or []
            if delta:
                timestamps.append(time.perf_counter())
                ids.extend(delta)
    if not done or len(ids) != args.tokens or not prompt_ids:
        raise RuntimeError(
            f"incomplete SSE response: {len(ids)} tokens, {len(prompt_ids)} prompt IDs"
        )
    return dict(
        request=i,
        repeats=repeats,
        prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
        input_id_sha256=hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
        prompt_tokens=len(prompt_ids),
        ids=ids,
        chunks=len(timestamps),
        ttft_ms=1000 * (timestamps[0] - t),
        tpot_ms=1000 * (timestamps[-1] - timestamps[0]) / (len(ids) - 1),
        latency_ms=1000 * (timestamps[-1] - t),
    )


def summary(rows, wall):
    data = {}
    for metric in ("ttft_ms", "tpot_ms", "latency_ms"):
        values = sorted(r[metric] for r in rows)
        data[metric] = dict(
            median=statistics.median(values),
            p95=values[math.ceil(len(values) * 0.95) - 1],
        )
    data["generated_tokens_per_second"] = sum(len(r["ids"]) for r in rows) / wall
    return data


def run(args):
    scenarios = []
    for index, concurrency in enumerate(args.concurrency):
        # Do not give later scenarios a cache hit on the entire measured prompt.
        offset = 100 + index * args.requests
        with futures.ThreadPoolExecutor(concurrency) as pool:
            # Capture startup, compilation and warmup outside the timed interval.
            jobs = [
                pool.submit(request, args, i, args.repeats[i % len(args.repeats)])
                for i in range(concurrency)
            ]
            for job in jobs:
                job.result()
            t = time.perf_counter()
            jobs = [
                pool.submit(
                    request, args, offset + i, args.repeats[i % len(args.repeats)]
                )
                for i in range(args.requests)
            ]
            rows = [job.result() for job in jobs]
            wall = time.perf_counter() - t
        scenarios.append(
            dict(
                concurrency=concurrency,
                wall=wall,
                requests=rows,
                summary=summary(rows, wall),
            )
        )
    return dict(
        model=args.model,
        shared_prefix=getattr(args, "shared_prefix", False),
        scenarios=scenarios,
    )


def compare(reference, candidate):
    if reference["model"] != candidate["model"]:
        raise ValueError("model differs")
    reports = []
    for base, test in zip(reference["scenarios"], candidate["scenarios"], strict=True):
        if base["concurrency"] != test["concurrency"]:
            raise ValueError("concurrency differs")
        divergence = []
        for x, y in zip(base["requests"], test["requests"], strict=True):
            if any(
                x[k] != y[k]
                for k in (
                    "request",
                    "prompt_sha256",
                    "input_id_sha256",
                    "prompt_tokens",
                )
            ):
                raise ValueError("unmatched input")
            for j, (u, v) in enumerate(zip(x["ids"], y["ids"], strict=True)):
                if u != v:
                    divergence.append(
                        dict(request=x["request"], first=j, native=u, candidate=v)
                    )
                    break
        reports.append(
            dict(
                concurrency=base["concurrency"],
                requests=len(base["requests"]),
                divergences=divergence,
                native=base["summary"],
                candidate=test["summary"],
            )
        )
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shared-prefix",
        action="store_true",
        help="put unique text after the shared passage",
    )
    parser.add_argument("--port", type=int, default=8106)
    parser.add_argument("--model", default="v2-lite")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeats", nargs="+", type=int, default=[8, 64, 160])
    parser.add_argument("--requests", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if (
        args.tokens < 2
        or min(args.concurrency) < 1
        or args.requests < max(args.concurrency)
    ):
        parser.error("need >=2 tokens, positive concurrency and >=1 batch")
    result = run(args)
    if args.reference:
        result["comparison"] = compare(json.loads(args.reference.read_text()), result)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for scenario in result["scenarios"]:
        print(scenario["concurrency"], scenario["summary"])
    if any(r["divergences"] for r in result.get("comparison", [])):
        raise SystemExit(
            "Token divergence detected. Inspect first mismatches before interpreting timing."
        )
