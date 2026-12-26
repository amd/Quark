#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Spec-Bench against a running SGLang server: greedy, batch size 1, one request after another.

Sends the 480 Spec-Bench questions (with the second MT-Bench turns, 560 generations) through SGLang's ``/generate``
and reports the throughput and the accepted length (completion tokens per verify round) overall and per category.
The first ``--warmup`` questions are sent once untimed first, so kernel compilation does not count.
"""

import argparse
import collections
import json
import time
import urllib.request
from pathlib import Path

QUESTIONS_URL = "https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
# The MT-Bench questions carry their own eight categories; Spec-Bench reports them as one.
MT_BENCH = {"writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"}


def load_questions(path: str) -> list[dict]:
    if not Path(path).is_file():
        print(f"downloading {QUESTIONS_URL} -> {path}", flush=True)
        urllib.request.urlretrieve(QUESTIONS_URL, path)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(rows: list[dict]) -> dict:
    tokens = sum(r["tokens"] for r in rows)
    seconds = sum(r["latency"] for r in rows)
    verify = [r["verify"] for r in rows]
    return {
        "generations": len(rows),
        "tokens": tokens,
        "seconds": round(seconds, 2),
        "tok_per_s": round(tokens / seconds, 2),
        # A server without speculation reports no verify rounds.
        "accept_length": round(tokens / sum(verify), 3) if all(verify) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--tokenizer", required=True, help="target model directory (for its chat template)")
    parser.add_argument("--questions", default="question.jsonl", help="Spec-Bench question.jsonl, downloaded if absent")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--thinking", action="store_true", help="enable the chat template's thinking mode")
    parser.add_argument("--limit", type=int, default=0, help="first N questions only (0: all)")
    parser.add_argument("--label", default="run")
    parser.add_argument("--out", required=True, help="JSON file for the summary and every generation")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Run the tokenizer code bundled in the target model directory. Default: off. "
        "Only enable it for model directories you fully trust.",
    )
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=args.trust_remote_code)
    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    url = f"http://127.0.0.1:{args.port}/generate"

    def generate(messages: list[dict]) -> tuple[str, dict]:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=args.thinking
        )
        body = {"text": text, "sampling_params": {"temperature": 0, "max_new_tokens": args.max_new_tokens}}
        request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        start = time.time()
        with urllib.request.urlopen(request, timeout=3600) as response:
            reply = json.load(response)
        meta = reply["meta_info"]
        return reply["text"], {
            "tokens": meta["completion_tokens"],
            "latency": time.time() - start,
            "verify": meta.get("spec_verify_ct"),
        }

    for question in questions[: args.warmup]:
        generate([{"role": "user", "content": question["turns"][0]}])

    records = []
    for i, question in enumerate(questions):
        messages: list[dict] = []
        for turn, user in enumerate(question["turns"]):
            messages.append({"role": "user", "content": user})
            text, stats = generate(messages)
            messages.append({"role": "assistant", "content": text.strip()})
            records.append(
                {
                    "question_id": question["question_id"],
                    "category": question["category"],
                    "turn": turn,
                    **stats,
                    "text": text,
                }
            )
        if (i + 1) % 40 == 0:
            print(f"{i + 1}/{len(questions)}", flush=True)

    by_category = collections.defaultdict(list)
    for record in records:
        by_category["mtbench" if record["category"] in MT_BENCH else record["category"]].append(record)
    summary = {
        "label": args.label,
        "thinking": args.thinking,
        "max_new_tokens": args.max_new_tokens,
        "overall": summarize(records),
        "per_category": {name: summarize(rows) for name, rows in sorted(by_category.items())},
    }
    print("SPECBENCH " + json.dumps(summary), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f)


if __name__ == "__main__":
    main()
