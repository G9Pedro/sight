#!/usr/bin/env bash
# Runs oracle/NAME.rs against the Rust release on the dev VPS and prints its output:
#   ./oracle.sh NAME [ARGS...]
# The checkout there is 7a8b8e6 with every internal item made public, so a program can call any
# `sight::module::function`. Building shares one target directory, so runs queue.
set -euo pipefail
cd "$(dirname "$0")"
name="$1"; shift
scp -q "oracle/$name.rs" "vps-dev:dev/sight-blood/oracle/examples/oracle_$name.rs"
ssh vps-dev "renice -n 15 \$\$ >/dev/null; . ~/dev/sight-blood/env.sh; cd ~/dev/sight-blood/oracle && cargo run -q --release --example oracle_$name -- $* 2>&1"
