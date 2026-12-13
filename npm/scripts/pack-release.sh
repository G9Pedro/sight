#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
node npm/scripts/stage-release.mjs --check
version=$(node -p 'require("./npm/sight/package.json").version')
host=$(node -p 'process.platform + "-" + process.arch')
[ "$host" != win32-x64 ] || host_prefix=g9pedro-
mkdir -p npm/dist
for dir in npm/platforms/* npm/sight; do
  cp LICENSE "$dir/LICENSE"
  archive=$(npm pack "./$dir" --silent --ignore-scripts --pack-destination npm/dist)
  case "$dir" in
    npm/sight) binary=sight.js ;;
    */win32-x64) binary=sight.exe ;;
    *) binary=sight ;;
  esac
  echo "Checking $archive"
  contents=$(tar -tzf "npm/dist/$archive")
  grep -Fxq "package/bin/$binary" <<< "$contents"
  grep -Fxq "package/LICENSE" <<< "$contents"
done

unset SIGHT_BIN NODE_PATH
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
echo '{}' > "$scratch/package.json"
npm install --offline --ignore-scripts --no-audit --no-fund --prefix "$scratch" \
  "./npm/dist/${host_prefix:-}sight-cli-$host-$version.tgz" "./npm/dist/sight-cli-$version.tgz"
actual=$("$scratch/node_modules/.bin/sight" --version)
echo "$actual"
test "${actual%$'\r'}" = "sight $version"
