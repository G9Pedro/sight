#!/usr/bin/env bash
# Builds the codec benchmark of both trees on the dev VPS and runs it:
#   ./codec_bench.sh [codec_bench.py options] [-- FILE...]
# FILEs are added on top of the last commit, as with sync.sh. The inputs are made once with
# oracle/codec_inputs.py into ~/dev/sight-blood/scratch/codec-media (Pillow comes from a venv).
set -euo pipefail
cd "$(dirname "$0")"
args=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do args+=("$1"); shift; done
[ $# -gt 0 ] && shift
scp -q oracle/codec_bench.rs vps-dev:dev/sight-blood/oracle/examples/oracle_codec_bench.rs
scp -q oracle/codec_inputs.py oracle/codec_bench.py oracle/codec_bench.blood.in vps-dev:dev/sight-blood/scratch/
./sync.sh codecbench '
  set -e
  R=$HOME/dev/sight-blood; M=$R/scratch/codec-media
  [ -f $M/mpeg4-1080p.mp4 ] || {
    [ -x $R/scratch/codec-venv/bin/python ] || python3 -m venv $R/scratch/codec-venv
    $R/scratch/codec-venv/bin/pip install -q pillow
    $R/scratch/codec-venv/bin/python -I $R/scratch/codec_inputs.py $M
  }
  (cd $R/oracle && cargo build -q --release --example oracle_codec_bench)
  cp $R/scratch/codec_bench.blood.in src/codec_bench.blood
  sed -i "s/entry: \"sight.main\"/entry: \"sight.codecbench.main\"/" package.blood
  blood build --release -o $R/scratch/codec-bench-blood >/dev/null
  flock $R/bench.lock python3 -I $R/scratch/codec_bench.py $R/oracle/target/release/examples/oracle_codec_bench \
    $R/scratch/codec-bench-blood $M '"${args[*]-}" codec_bench.sh "$@"
