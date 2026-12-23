#!/usr/bin/env bash
# Runs a command on the dev VPS in a copy of this tree:
#   ./sync.sh DIR "blood check"            the working tree as it stands
#   ./sync.sh DIR "blood test" FILE...     the last commit plus only the listed files
# The second form keeps one author's unfinished files out of another's build. FILE is relative to
# this directory, and a directory brings everything under it.
set -euo pipefail
cd "$(dirname "$0")"
dir="dev/sight-blood/work/$1"; run="$2"; shift 2
tree=.
if [ $# -gt 0 ]; then
    tree=$(mktemp -d); trap 'rm -rf "$tree"' EXIT
    git -c core.autocrlf=false archive HEAD . | tar -xf - -C "$tree"
    tar -cf - "$@" | tar -xf - -C "$tree"
fi
tar -C "$tree" --exclude=.blood -cf - . |
    ssh vps-dev "renice -n 15 \$\$ >/dev/null; . ~/dev/sight-blood/env.sh; mkdir -p $dir && cd $dir && rm -rf src && tar xf - && $run"
