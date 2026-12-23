#!/usr/bin/env bash
# On the dev VPS, in the last commit plus the listed files with LF line ends:
#   ./perf.sh "[run.py options]" [FILE...]     build and benchmark against the Rust release
#   ./perf.sh "test FILTER..." [FILE...]       run tests in release and dev
# Blood keeps the CR of a CRLF line inside a multi-line literal and rustc does not, so a CRLF
# checkout would compare different programs.
set -euo pipefail
cd "$(dirname "$0")"
options="$1"; shift
tree=$(mktemp -d); trap 'rm -rf "$tree"' EXIT
git -c core.autocrlf=false archive HEAD . | tar -xf - -C "$tree"
tar -cf - perf "$@" | tar -xf - -C "$tree"
find "$tree" \( -name '*.blood' -o -name '*.py' \) -exec sed -i 's/\r$//' {} +

case $options in
test\ *)
    dir=perf-test
    run="for f in ${options#test }; do blood test \"\$f\" --release 2>&1 | tail -15; blood test \"\$f\" 2>&1 | tail -15; done" ;;
*)
    dir=perf
    run='blood build --release -o sight-blood >build.log 2>&1 || { tail -30 build.log; exit 1; }
data=$HOME/dev/sight-blood/perf-data
[ -f $data/plan.json ] || python3 -I perf/gen.py $data
mkdir -p $HOME/dev/sight-blood/tmp
BENCH_TMP=$HOME/dev/sight-blood/tmp python3 -I perf/run.py $HOME/dev/sight-blood/target-parity/release/sight ./sight-blood $data '"$options" ;;
esac

tar -C "$tree" -cf - . | ssh vps-dev "renice -n 15 \$\$ >/dev/null
. ~/dev/sight-blood/env.sh
mkdir -p ~/dev/sight-blood/work/$dir && cd ~/dev/sight-blood/work/$dir && rm -rf src perf && tar xf - && { $(printf '%s' "$run"); }"
