#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "usage: $0 NUTLLM_BINARY STORIES260K_BIN TOK512_BIN" >&2
    exit 2
fi

binary=$1
model=$2
tokenizer=$3
test -x "$binary"
printf '%s\n' \
    "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696  $model" \
    "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312  $tokenizer" |
    sha256sum -c -

prompt='Once upon a time, a little girl named Lily found a red kite in the attic. She asked her brother to help her fly it. They went outside and opened the gate. The wind was strong. At first they could not get the kite into the air. Then Lily had an idea. Her brother held the string while Lily ran down the path.'
workdir=$(mktemp -d)
trap 'rm -f -- "$workdir/1.out" "$workdir/1.stats" "$workdir/2.out" "$workdir/2.stats"; rmdir -- "$workdir"' EXIT

for threads in 1 2; do
    "$binary" --model "$model" --tokenizer "$tokenizer" --prompt "$prompt" \
        --max-tokens 32 --threads "$threads" --stats \
        >"$workdir/$threads.out" 2>"$workdir/$threads.stats"
    cat "$workdir/$threads.stats"
    grep -q 'prefill_tokens=139 .*decode_tokens=32 ' "$workdir/$threads.stats"
done

cmp "$workdir/1.out" "$workdir/2.out"
sha256sum < "$workdir/1.out"
echo "Greedy output matches for one and two threads."
