#!/usr/bin/env bash
# The half of parity.sh that runs on the VPS: run.sh RUST_BINARY BLOOD_BINARY
# MODE is compare or time; THREADS and CASES are as parity.sh describes.
set -u
here=$(cd "$(dirname "$0")" && pwd)
rust=$1 blood=$2
scratch=$(mktemp -d); trap 'rm -rf "$scratch"' EXIT
export SIGHT_DEVICE=cpu SIGHT_THREADS=${THREADS:-4}
passed=0 failed=0 number=0

# One binary in a fresh directory: the same relative paths for both. With TIMES set, every `sight`
# call of the line adds its wall and CPU seconds to that file.
run() {
    local bin=$1 out=$2 line=$3
    rm -rf "$scratch/at"; mkdir -p "$scratch/at" "$out"
    cp -R "$here/fixtures/." "$scratch/at/"
    cp "$HOME"/dev/sight-blood/oracle/web/*.json "$scratch/at/"
    (cd "$scratch/at" && SIGHT_BIN=$bin TIMER=${TIMES:+python3 -I $here/timer.py} timeout 120 bash -c 'sight() { $TIMER "$SIGHT_BIN" "$@"; }'"
$line" >"$scratch/stdout" 2>"$scratch/stderr" </dev/null; echo $? >"$scratch/status")
    # Wall clock times are the one thing two runs may not share.
    sed -i -E 's/"seconds": *\{[^}]*\}/"seconds":{}/g; s/"seconds": *[0-9.e+-]+/"seconds":0/g; s/"ms": *[0-9.e+-]+/"ms":0/g' "$scratch/stdout"
    mv "$scratch/stdout" "$scratch/stderr" "$scratch/status" "$out/"
    mv "$scratch/at" "$out/files"
}

compare() {
    run "$rust" "$scratch/$number/rust" "$1"
    run "$blood" "$scratch/$number/blood" "$1"
    if difference=$(cd "$scratch/$number" && diff -r rust blood 2>&1); then
        passed=$((passed + 1))
    else
        failed=$((failed + 1))
        printf 'FAIL %s\n%s\n' "$1" "$(printf '%s' "$difference" | head -c 1500)"
    fi
    rm -rf "$scratch/$number"
}

# Five alternating runs of each; `rows` gets one line a case: the ratios, the best times, the line.
measure() {
    local round side bin
    rm -rf "$scratch/times"; mkdir "$scratch/times"
    for round in 1 2 3 4 5; do
        for side in rust blood; do
            if [ $side = rust ]; then bin=$rust; else bin=$blood; fi
            TIMES=$scratch/times/now run "$bin" "$scratch/out" "$1"
            rm -rf "$scratch/out"
            [ -s "$scratch/times/now" ] || return 0
            awk '{ w += $1; c += $2 } END { print w, c }' "$scratch/times/now" >>"$scratch/times/$side"
            rm "$scratch/times/now"
        done
    done
    awk -v line="${1:0:90}" '
        FNR == 1 { file++ }
        !(file in wall) || $1 < wall[file] { wall[file] = $1 }
        !(file in cpu) || $2 < cpu[file] { cpu[file] = $2 }
        END {
            printf "%.2f\t%.2f\t%.1f\t%.1f\t%.1f\t%.1f\t%s\n", wall[2] / wall[1], cpu[2] / cpu[1],
                1000 * wall[1], 1000 * wall[2], 1000 * cpu[1], 1000 * cpu[2], line
        }' "$scratch/times/rust" "$scratch/times/blood" >>"$scratch/rows"
}

while IFS= read -r line || [ -n "$line" ]; do
    case $line in '' | '#'*) continue ;; esac
    if [ -n "${CASES-}" ] && ! printf '%s' "$line" | grep -qE -- "$CASES"; then continue; fi
    number=$((number + 1))
    if [ "${MODE:-compare}" = time ]; then measure "$line"; else compare "$line"; fi
done <"$here/cases.txt"

if [ "${MODE:-compare}" = time ]; then
    echo "best of 5, $SIGHT_THREADS threads, milliseconds; ratio is Blood / Rust"
    printf 'wall x\tcpu x\trust\tblood\trustCpu\tbloodCpu\tcase\n'
    sort -t "$(printf '\t')" -k1,1gr "$scratch/rows"
    awk -F '\t' '$1 > 1 { w++ } $2 > 1 { c++ } END { printf "%d cases: %d slower in wall, %d in CPU\n", NR, w, c }' "$scratch/rows"
    exit 0
fi
echo "parity: $passed passed, $failed failed"
[ "$failed" -eq 0 ]
