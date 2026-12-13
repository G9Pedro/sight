#!/usr/bin/env bash
# Builds and archives every release target on one Linux x64 host.
# Needs cargo-zigbuild, zig, rcodesign and, in XWIN_SDK, the output of `xwin --arch x86_64 splat`.
set -euo pipefail

cd "$(dirname "$0")/.."
: "${XWIN_SDK:?set XWIN_SDK to an xwin splat directory}"
version=$(node -p 'require("./npm/sight/package.json").version')
node npm/scripts/stage-release.mjs --check
rm -rf artifacts release-assets
mkdir -p release-assets

export MACOSX_DEPLOYMENT_TARGET=11.0
export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=rust-lld
export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS="-Ctarget-feature=+crt-static -Lnative=$XWIN_SDK/crt/lib/x86_64 -Lnative=$XWIN_SDK/sdk/lib/um/x86_64 -Lnative=$XWIN_SDK/sdk/lib/ucrt/x86_64"

for target in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu \
  x86_64-apple-darwin aarch64-apple-darwin x86_64-pc-windows-msvc; do
  binary=sight
  case "$target" in
    *-linux-gnu) cargo zigbuild --release --locked --target "$target.2.17" ;;
    *-apple-darwin) cargo zigbuild --release --locked --target "$target" ;;
    *) binary=sight.exe; cargo build --release --locked --target "$target" ;;
  esac
  mkdir -p "artifacts/bin-$target"
  cp "target/$target/release/$binary" "artifacts/bin-$target/$binary"
  case "$target" in
    *-apple-darwin) rcodesign sign --binary-identifier sight "artifacts/bin-$target/$binary" ;;
  esac

  name="sight-v$version-$target"
  stage=$(mktemp -d)
  mkdir "$stage/$name"
  cp "artifacts/bin-$target/$binary" LICENSE README.md "$stage/$name/"
  if [ "$binary" = sight.exe ]; then
    python3 -c 'import shutil, sys; shutil.make_archive(sys.argv[1], "zip", sys.argv[2])' \
      "release-assets/$name" "$stage/$name"
  else
    chmod 0755 "$stage/$name/$binary"
    tar -C "$stage" --owner=0 --group=0 -czf "release-assets/$name.tar.gz" "$name"
  fi
  rm -rf -- "$stage"
done
