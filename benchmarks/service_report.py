"""Summarize the V2-Lite-Chat experiment, distinguishing text from forced tails."""

import argparse
from collections import Counter
import json
from pathlib import Path

from benchmarks import quality_probe, service_matrix


def answer(ids, eos):
    return ids[: ids.index(eos)] if eos in ids else ids


def report(directory, tokenizer, eos):
    data = service_matrix.summarize(directory)
    result = dict(audit=data["audit"], eos=eos, runs={}, pairs={})
    rows = {}
    for tag, worker in data["runs"].items():
        run = result["runs"][tag] = dict(worker=worker)
        for name in ("mixed", "shared"):
            scenarios = json.loads((directory / f"{tag}-{name}.json").read_text())[
                "scenarios"
            ]
            run[name] = []
            for s in scenarios:
                key = (tag, name, s["concurrency"])
                responses = s["requests"]
                rows[key] = responses
                correct = 0
                for row in responses:
                    ids = answer(row["ids"], eos)
                    text = tokenizer.decode(ids, skip_special_tokens=False).strip()
                    correct += int(
                        quality_probe.numeric_match(
                            dict(
                                answer=text,
                                task="retrieval",
                                target=str(2300 + row["request"]),
                            )
                        )
                    )
                run[name].append(
                    dict(
                        concurrency=s["concurrency"],
                        requests=len(responses),
                        numeric=correct,
                        ended=sum(eos in r["ids"] for r in responses),
                        **s["summary"],
                    )
                )
    for key, pair in data["pairs"].items():
        a, b = key.split("_vs_")
        counts = Counter()
        examples = []
        for name in ("mixed", "shared"):
            for s in pair[name]:
                c = s["concurrency"]
                for x, y in zip(rows[a, name, c], rows[b, name, c], strict=True):
                    counts["requests"] += 1
                    u, v = x["ids"], y["ids"]
                    if u == v:
                        counts["same"] += 1
                    elif answer(u, eos) == answer(v, eos):
                        counts["after_eos_only"] += 1
                    else:
                        counts["before_or_at_eos"] += 1
                        examples.append(
                            dict(
                                scenario=name,
                                concurrency=c,
                                request=x["request"],
                                first=next(
                                    i
                                    for i, (m, n) in enumerate(zip(u, v, strict=True))
                                    if m != n
                                ),
                                a=tokenizer.decode(answer(u, eos)),
                                b=tokenizer.decode(answer(v, eos)),
                            )
                        )
        result["pairs"][key] = dict(
            counts=counts, examples=examples, quality=pair["quality"]
        )
    return result


if __name__ == "__main__":
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--directory", type=Path, required=True)
    args = p.parse_args()
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    eos = json.loads((args.model / "config.json").read_text())["eos_token_id"]
    print(json.dumps(report(args.directory, tokenizer, eos), indent=2))
