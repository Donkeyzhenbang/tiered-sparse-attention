"""Run one isolated vLLM server at a time for native, audit and tiered decode."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from benchmarks import check_service, quality_probe, serve_probe


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


@contextmanager
def server(args, mode, log):
    host = "127.0.0.1"
    with socket.socket() as check:
        # Reuse TIME_WAIT sockets after the previous measured server exits.
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind((host, args.port))
        check.listen(1)
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(args.model),
        "--host",
        host,
        "--port",
        str(args.port),
        "--served-model-name",
        "v2-lite",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--attention-backend",
        "TRITON_MLA",
        "--enforce-eager",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "8",
        "--block-size",
        "16",
        "--enable-prefix-caching",
        "--num-gpu-blocks-override",
        "2048",
        "--max-num-batched-tokens",
        "4096",
        "--gpu-memory-utilization",
        "0.68",
    ]
    if args.moe_backend:
        cmd.extend(["--moe-backend", args.moe_backend])
    env = dict(
        os.environ,
        VLLM_PLUGINS="tiered_sparse_attention",
        TSA_VLLM_MODE=mode,
        TSA_BUDGET="128",
        TSA_PERIOD="2",
        VLLM_NO_USAGE_STATS="1",
        VLLM_HOST_IP=host,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    print(time.strftime("%T"), "starting", mode, log.name, flush=True)
    with log.open("x") as stream:
        proc = subprocess.Popen(
            cmd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            for _ in range(args.startup_timeout):
                if proc.poll() is not None:
                    raise RuntimeError(f"vLLM exited early, inspect {log}")
                try:
                    with urlopen(f"http://{host}:{args.port}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise TimeoutError("server startup timed out")
            yield
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=30)


def measure(args, tag):
    mode = tag.split("-")[0]
    log = args.output / (tag + ".log")
    audit = mode == "audit"
    with server(args, mode, log):
        for shared in (False, True):
            name = "shared" if shared else "mixed"
            test = argparse.Namespace(
                model="v2-lite",
                port=args.port,
                repeats=[64] if shared else [8, 64, 160],
                requests=8 if audit else 24,
                tokens=8 if audit else 32,
                concurrency=([1, 4] if not shared else [8])
                if audit
                else ([4, 8] if shared else [1, 4, 8]),
                shared_prefix=shared,
            )
            rows = serve_probe.run(test)
            write(args.output / f"{tag}-{name}.json", rows)
            print(time.strftime("%T"), tag, name, "ok", flush=True)
        if not audit:
            scores = quality_probe.collect(args.port, "v2-lite")
            write(args.output / f"{tag}-quality.json", scores)
            print(
                "exact matches",
                sum(row["correct"] for row in scores),
                "/",
                len(scores),
                flush=True,
            )
    with log.open() as stream:
        if audit:
            evidence = check_service.audit(stream, args.layers, True)
        elif mode == "tiered":
            evidence = check_service.active(stream, args.layers)
        else:
            if any("TSA_ACTIVE " in line or "TSA_AUDIT " in line for line in stream):
                raise ValueError("native control was instrumented")
            evidence = dict(native=True)
    write(args.output / f"{tag}-worker.json", evidence)


def summarize(directory):
    def read(tag, kind):
        return json.loads((directory / f"{tag}-{kind}.json").read_text())

    tags = ["off-1", "tiered-1", "tiered-2", "off-2"]
    out = {"audit": read("audit", "worker"), "runs": {}, "pairs": {}}
    for tag in tags:
        out["runs"][tag] = read(tag, "worker")
    for a, b in [
        ("off-1", "tiered-1"),
        ("off-2", "tiered-2"),
        ("off-1", "off-2"),
        ("tiered-1", "tiered-2"),
    ]:
        key = f"{a}_vs_{b}"
        rec = {
            kind: serve_probe.compare(read(a, kind), read(b, kind))
            for kind in ("mixed", "shared")
        }
        rec["quality"] = quality_probe.compare(read(a, "quality"), read(b, "quality"))
        out["pairs"][key] = rec
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model", type=Path, required=True, help="local V2-Lite-Chat snapshot"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", type=int, default=8106)
    p.add_argument(
        "--moe-backend",
        choices=["triton"],
        help="pin the same expert backend across all servers",
    )
    p.add_argument(
        "--startup-timeout",
        type=int,
        default=900,
        help="maximum startup polls, one per second",
    )
    p.add_argument("--layers", type=int, default=27)
    p.add_argument(
        "--runs",
        nargs="+",
        choices=["audit", "off-1", "tiered-1", "tiered-2", "off-2"],
        default=["audit", "off-1", "tiered-1", "tiered-2", "off-2"],
    )
    args = p.parse_args()
    if (
        json.loads((args.model / "config.json").read_text())["num_hidden_layers"]
        != args.layers
    ):
        p.error("wrong number of decoder layers")
    args.output.mkdir(parents=True, exist_ok=True)
    for tag in args.runs:
        measure(args, tag)
    if all(
        (args.output / f"{tag}-worker.json").exists()
        for tag in ["audit", "off-1", "tiered-1", "tiered-2", "off-2"]
    ):
        write(args.output / "summary.json", summarize(args.output))
        print("Complete. Review generated token differences in summary.json.")
