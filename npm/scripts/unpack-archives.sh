#!/usr/bin/env bash
# Extracts the binaries from dist's release archives into the layout stage-release.mjs reads.
set -euo pipefail

archives=$1
out=$2
for archive in "$archives"/sight-cli-*-{apple-darwin,linux-gnu}.tar.gz "$archives"/sight-cli-*-windows-msvc.zip; do
  name=$(basename "$archive")
  target=${name#sight-cli-}
  target=${target%.tar.gz}
  target=${target%.zip}
  mkdir -p "$out/bin-$target"
  case "$name" in
    *.zip) unzip -oq "$archive" sight.exe -d "$out/bin-$target" ;;
    *) tar -xzf "$archive" -C "$out/bin-$target" --strip-components=1 "sight-cli-$target/sight" ;;
  esac
done
