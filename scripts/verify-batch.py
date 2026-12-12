#!/usr/bin/env python3
"""Verify grouped completions or per-token scores on Stories260K or Stories15M."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time


KITE = ("Once upon a time, a little girl named Lily found a red kite in the attic. "
        "She asked her brother to help her fly it. They went outside and opened the gate. "
        "The wind was strong. At first they could not get the kite into the air.")
BOAT = ("At the edge of a quiet lake there was a small wooden boat. "
        "One morning Tom took a basket of apples down to the water. "
        "He saw a little duck swimming around the boat and stopped to watch.")
PROMPTS = [KITE + " Then Lily", BOAT + " The duck", KITE, BOAT + " Tom",
           KITE + " Then the wind", BOAT, KITE + " Then Lily", BOAT + " The boat"]


def check_file(path, digest):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Unexpected file hash for {path}")


def run(binary, options, prompts):
    args = [binary, *options]
    for prompt in prompts:
        args.extend(["--prompt", prompt])
    start = time.perf_counter()
    output = subprocess.run(args, capture_output=True, check=True)
    elapsed = time.perf_counter() - start
    rows = [dict(re.findall(rb"(\w+)=(\d+)", line))
            for line in output.stderr.splitlines() if line.startswith(b"stats ")]
    if len(rows) != len(prompts):
        raise SystemExit(f"Expected stats for {len(prompts)} prompts")
    return output.stdout, rows, elapsed


def verify(args, quant):
    options = ["--model", args.model, "--tokenizer", args.tokenizer, "--quant", quant,
               "--threads", "1", "--max-tokens", "8", "--stats"]
    singles = [run(args.binary, options, [prompt]) for prompt in PROMPTS]
    reference = b"".join(output for output, _, _ in singles)
    lengths = [int(rows[0][b"prefill_tokens"]) for _, rows, _ in singles]

    binaries = [args.binary]
    if args.baseline:
        binaries.append(args.baseline)
    for binary in binaries:
        output, rows, _ = run(binary, options, PROMPTS)
        if output != reference:
            raise SystemExit(f"{binary} {quant} output differs from separate runs")
        computed = [int(row[b"prefill_tokens"]) for row in rows]
        reused = [int(row[b"reused_prefix_tokens"]) for row in rows]
        cache = {int(row[b"kv_cache_bytes"]) for row in rows}
        if [a + b for a, b in zip(computed, reused)] != lengths or len(cache) != 1:
            raise SystemExit("Inconsistent token counts or cache allocation")
        if binary == args.binary and (computed[6] != 0 or sum(computed) >= sum(lengths) / 2):
            raise SystemExit("Expected grouped and duplicate prefix reuse")
        print(f"{quant} {binary} computed={sum(computed)}/{sum(lengths)} "
              f"kv_bytes={cache.pop()} output_sha256={hashlib.sha256(output).hexdigest()}")

    def execute(binary):
        output, _, elapsed = run(binary, options, PROMPTS)
        return output, elapsed

    measure(args, quant, binaries, reference, execute)


def measure(args, quant, binaries, reference, execute):
    timings = {binary: [] for binary in binaries}
    for i in range(args.runs):
        for binary in (binaries if i % 2 == 0 else reversed(binaries)):
            output, elapsed = execute(binary)
            if output != reference:
                raise SystemExit("Output changed during timing")
            timings[binary].append(elapsed * 1000)
    for binary, samples in timings.items():
        if samples:
            print(f"{quant} {binary} runs={args.runs} median_ms={statistics.median(samples):.2f}")


def verify_scores(args, quant):
    """Exercise the cached decoder at every position, without sampling."""
    options = ["--model", args.model, "--tokenizer", args.tokenizer, "--quant", quant,
               "--threads", "1", "--score-details", "--prompt", " ".join([KITE, BOAT] * 2)]
    binaries = [args.baseline, args.binary]
    reference = subprocess.check_output([args.baseline, *options])
    result = json.loads(reference)
    count = 384 if args.checkpoint == "260K" else 202
    if result["scored_tokens"] != count or len(result["tokens"]) != count:
        raise SystemExit("Unexpected score length")
    if subprocess.check_output([args.binary, *options]) != reference:
        raise SystemExit(f"{quant} token scores differ from baseline")
    print(f"{quant} scores={count} output_sha256={hashlib.sha256(reference).hexdigest()}")

    def execute(binary):
        start = time.perf_counter()
        output = subprocess.check_output([binary, *options])
        return output, time.perf_counter() - start

    measure(args, quant, binaries, reference, execute)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("tokenizer")
    parser.add_argument("--checkpoint", choices=["260K", "15M"], default="260K")
    parser.add_argument("--baseline", help="Older executable to compare on the same prompts")
    parser.add_argument("--scores", action="store_true",
                        help="Compare long prompt score JSON with a same-toolchain baseline")
    parser.add_argument("--runs", type=int, default=0, help="Timed runs after verification")
    args = parser.parse_args()
    if args.scores and not args.baseline:
        parser.error("--scores needs --baseline")
    if args.runs < 0 or args.binary == args.baseline:
        parser.error("Use a nonnegative run count and distinct executable paths")
    if args.checkpoint == "260K":
        check_file(args.model, "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696")
        check_file(args.tokenizer, "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312")
    else:
        check_file(args.model, "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a")
        check_file(args.tokenizer, "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361")
    for quant in ("fp32", "int8", "int4"):
        if args.scores:
            verify_scores(args, quant)
        else:
            verify(args, quant)


if __name__ == "__main__":
    main()
