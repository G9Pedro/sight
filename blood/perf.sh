#!/usr/bin/env bash
# Builds the last commit plus the listed files on the dev VPS and benchmarks it against the Rust
# release:  ./perf.sh "[run.py options]" [FILE...]
set -euo pipefail
cd "$(dirname "$0")"
options="$1"; shift
tree=$(mktemp -d); trap 'rm -rf "$tree"' EXIT
git -c core.autocrlf=false archive HEAD . | tar -xf - -C "$tree"
tar -cf - perf "$@" | tar -xf - -C "$tree"

# Blood keeps the CR of a CRLF line inside a multi-line literal; rustc does not.
tar -C "$tree" -cf - . | ssh vps-dev 'set -e
renice -n 15 $$ >/dev/null
. ~/dev/sight-blood/env.sh
work=$HOME/dev/sight-blood/work/perf
mkdir -p $work && cd $work && rm -rf src perf && tar xf -
grep -rlI "$(printf "\r")" src pkg | xargs -r sed -i "s/\r$//"
blood build --release -o sight-blood >build.log 2>&1 || { tail -30 build.log; exit 1; }
data=$HOME/dev/sight-blood/perf-data
[ -f $data/plan.json ] || python3 -I perf/gen.py $data
mkdir -p $HOME/dev/sight-blood/tmp
BENCH_TMP=$HOME/dev/sight-blood/tmp python3 -I perf/run.py $HOME/dev/sight-blood/target-parity/release/sight ./sight-blood $data '"$options"
