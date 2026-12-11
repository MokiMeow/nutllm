#!/bin/sh
set -eu
export LC_ALL=C

binary=$1
fixture=tests/fixtures
output=$(mktemp)
trap 'rm -f "$output"' EXIT

tiny() {
    "$binary" --model "$fixture/tiny.safetensors" --vocab "$fixture/tiny.vocab" \
        --merges "$fixture/tiny.merges" "$@"
}

reject() {
    message=$1
    shift
    if tiny "$@" >"$output" 2>&1; then
        echo 'score CLI accepted an invalid input' >&2
        exit 1
    fi
    grep -Fq -- "$message" "$output"
}

tiny --prompt Hi --score >"$output"
grep -Eq '^\{"format":"fp32","scored_tokens":1,"mean_nll":[0-9.eE+-]+,"perplexity":[0-9.eE+-]+\}$' "$output"
awk -F'[:,}]' '($6 >= 0 && $6 < 1e-7 && $8 >= 1 && $8 < 1.000001) {ok=1} END {exit !ok}' "$output"
tiny --score --prompt 'H!' >"$output"
awk -F'[:,}]' '($6 > 19.999 && $6 < 20.001) {ok=1} END {exit !ok}' "$output"
test "$(tiny --prompt H --max-tokens 8)" = 'Hi!'
reject 'at least two tokens' --score --prompt H
reject 'exactly one --prompt' --score --prompt H --prompt Hi
reject 'exceeds model context' --score --prompt HHHHHHHHHHHHHHHHH
tiny --score --prompt HHHHHHHHHHHHHHHH | grep -Fq '"scored_tokens":15'
reject 'zero threads' --score --prompt Hi --threads 0
for option in --max-tokens --temperature --top-k --top-p --seed; do
    reject "cannot be combined with $option" --score --prompt Hi "$option" 1
done
reject 'cannot be combined with --stats' --score --prompt Hi --stats
if "$binary" 1 --score >"$output" 2>&1; then
    echo 'matrix benchmark accepted scoring options' >&2
    exit 1
fi
grep -Fq 'usage:' "$output"
"$binary" --help | grep -Fq -- '--score'
tiny --score-details --prompt HiH >"$output"
grep -Fq '"position":1,"expected":1,"predicted":1,"nll":' "$output"
grep -Fq '"position":2,"expected":0,"predicted":2,"nll":19.999' "$output"
grep -Fq '],"correct":1}' "$output"
reject "cannot be combined" --score-details --prompt Hi --stats
echo 'score CLI checks passed'
