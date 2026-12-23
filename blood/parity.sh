#!/usr/bin/env bash
# Runs the command lines of parity/cases.txt through the Rust release and the Blood port on the
# dev VPS:
#   ./parity.sh [--time] [FILE...]
# Without --time it compares stdout, stderr, the exit status and every file written. With --time it
# alternates the two binaries, five runs each, and prints the best wall and CPU time of every case
# and their ratio (Blood / Rust), slowest first.
# The Blood build is the last commit, plus the listed files (relative to this directory) when
# another author's unfinished work has to be kept out; with no FILE, the last commit alone.
# Environment: PARITY_NAME a work directory of your own, so two runs do not collide (parity);
# SIGHT_THREADS threads of both binaries (4); CASES a grep -E pattern choosing case lines.
set -euo pipefail
cd "$(dirname "$0")"
mode=compare
if [ "${1-}" = --time ]; then mode=time; shift; fi
tree=$(mktemp -d); trap 'rm -rf "$tree"' EXIT
git -c core.autocrlf=false archive HEAD . | tar -xf - -C "$tree"
tar -cf - parity.sh parity "$@" | tar -xf - -C "$tree"

settings=$(printf 'MODE=%q NAME=%q THREADS=%q CASES=%q' \
    "$mode" "${PARITY_NAME:-parity}" "${SIGHT_THREADS:-4}" "${CASES-}")
tar -C "$tree" -cf - . | ssh vps-dev "export $settings;"'
set -e
renice -n 15 $$ >/dev/null
. ~/dev/sight-blood/env.sh
work=$HOME/dev/sight-blood/work/$NAME
mkdir -p $work && cd $work && rm -rf src parity && tar xf -
blood build --release -o $work/sight-blood >build.log 2>&1 || { tail -30 build.log; exit 1; }
cd $HOME/dev/sight-blood/oracle
cargo build -q --release -j 4 --bin sight --target-dir $HOME/dev/sight-blood/target-parity >$work/rust.log 2>&1 ||
    { tail -30 $work/rust.log; exit 1; }
bash $work/parity/run.sh $HOME/dev/sight-blood/target-parity/release/sight $work/sight-blood'
