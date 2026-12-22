#!/usr/bin/env bash
# The half of parity.sh that runs on the VPS: run.sh RUST_BINARY BLOOD_BINARY
set -u
here=$(cd "$(dirname "$0")" && pwd)
rust=$1 blood=$2
scratch=$(mktemp -d); trap 'rm -rf "$scratch"' EXIT
export SIGHT_DEVICE=cpu SIGHT_THREADS=4
passed=0 failed=0 number=0

# One binary in a fresh directory: the same relative paths for both.
run() {
    local bin=$1 out=$2 line=$3
    rm -rf "$scratch/at"; mkdir -p "$scratch/at" "$out"
    cp -R "$here/fixtures/." "$scratch/at/"
    cp "$HOME"/dev/sight-blood/oracle/web/*.json "$scratch/at/"
    (cd "$scratch/at" && SIGHT_BIN=$bin timeout 120 bash -c 'sight() { "$SIGHT_BIN" "$@"; }'"
$line" >"$scratch/stdout" 2>"$scratch/stderr" </dev/null; echo $? >"$scratch/status")
    # Wall clock times are the one thing two runs may not share.
    sed -i -E 's/"seconds": *\{[^}]*\}/"seconds":{}/g; s/"seconds": *[0-9.e+-]+/"seconds":0/g' "$scratch/stdout"
    mv "$scratch/stdout" "$scratch/stderr" "$scratch/status" "$out/"
    mv "$scratch/at" "$out/files"
}

while IFS= read -r line || [ -n "$line" ]; do
    case $line in '' | '#'*) continue ;; esac
    number=$((number + 1))
    run "$rust" "$scratch/$number/rust" "$line"
    run "$blood" "$scratch/$number/blood" "$line"
    if difference=$(cd "$scratch/$number" && diff -r rust blood 2>&1); then
        passed=$((passed + 1))
    else
        failed=$((failed + 1))
        printf 'FAIL %s\n%s\n' "$line" "$(printf '%s' "$difference" | head -c 1500)"
    fi
done <"$here/cases.txt"
echo "parity: $passed passed, $failed failed"
[ "$failed" -eq 0 ]
