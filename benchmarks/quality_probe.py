"""Short, labeled greedy generations with top-two margins on each step."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from urllib.request import Request, urlopen

from benchmarks.serve_probe import prompt


def examples():
    for i in range(8):
        yield "retrieval", prompt(700 + i, (8, 64, 160, 300)[i % 4]), str(3000 + i)
    for a, b in [
        (15, 27),
        (34, 93),
        (78, 29),
        (680, 537),
        (334, 66),
        (87, 25),
        (411, 71),
        (345, 73),
    ]:
        question = f"Calculate {a} + {b}. Answer with the number only."
        yield "addition", f"User: {question}\n\nAssistant:", str(a + b)


def collect(port, model):
    rows = []
    for task, text, target in examples():
        body = dict(
            model=model,
            prompt=text,
            temperature=0,
            max_tokens=16,
            return_token_ids=True,
            logprobs=5,
            return_tokens_as_token_ids=True,
            seed=17,
        )
        req = Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=120) as response:
            c = json.load(response)["choices"][0]
        ids = c["token_ids"]
        top = c["logprobs"]["top_logprobs"]
        if not c.get("prompt_token_ids") or not ids or len(ids) != len(top):
            raise RuntimeError("expected complete token and log probability records")
        gaps = []
        for scores in top:
            values = sorted(scores.values(), reverse=True)
            if len(values) < 2 or not all(map(math.isfinite, values[:2])):
                raise ValueError("invalid top two logprobs")
            gaps.append(values[0] - values[1])
        answer = c["text"].strip()
        rows.append(
            dict(
                task=task,
                target=target,
                answer=answer,
                correct=answer == target,
                prompt_hash=hashlib.sha256(
                    json.dumps(c["prompt_token_ids"]).encode()
                ).hexdigest(),
                ids=ids,
                gaps=gaps,
            )
        )
    return rows


def numeric_match(row):
    """Secondary diagnostic. Keep exact format compliance as a separate metric."""
    text = row["answer"].strip()
    if row["task"] == "retrieval":
        m = re.fullmatch(r"(?:The access code is )?([0-9]+)\.?", text)
    else:
        m = re.fullmatch(r"(?:[0-9]+ \+ [0-9]+ = )?([0-9]+)\.?", text)
    return m is not None and m.group(1) == row["target"]


def compare(reference, trial):
    results = {}
    for a, b in zip(reference, trial, strict=True):
        if any(a[k] != b[k] for k in ("task", "target", "prompt_hash")):
            raise ValueError("different examples")
        r = results.setdefault(
            a["task"],
            dict(
                count=0,
                native_correct=0,
                candidate_correct=0,
                native_numeric=0,
                candidate_numeric=0,
                differences=[],
            ),
        )
        r["count"] += 1
        r["native_correct"] += int(a["correct"])
        r["candidate_correct"] += int(b["correct"])
        r["native_numeric"] += int(numeric_match(a))
        r["candidate_numeric"] += int(numeric_match(b))
        if a["ids"] != b["ids"]:
            n = min(len(a["ids"]), len(b["ids"]))
            j = next((i for i in range(n) if a["ids"][i] != b["ids"][i]), n)
            r["differences"].append(
                dict(
                    target=a["target"],
                    step=j,
                    native_gap=a["gaps"][j] if j < n else None,
                    candidate_gap=b["gaps"][j] if j < n else None,
                )
            )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8106)
    p.add_argument("--model", default="v2-lite")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = collect(args.port, args.model)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print("exact matches", sum(row["correct"] for row in rows), "/", len(rows))
