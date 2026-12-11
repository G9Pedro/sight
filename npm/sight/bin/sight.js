#!/usr/bin/env node
"use strict";

const { spawnSync } = require("node:child_process");

const PLATFORMS = {
  "darwin-arm64": ["@sight-cli/darwin-arm64", "bin/sight"],
  "darwin-x64": ["@sight-cli/darwin-x64", "bin/sight"],
  "linux-x64": ["@sight-cli/linux-x64", "bin/sight"],
  "linux-arm64": ["@sight-cli/linux-arm64", "bin/sight"],
  "win32-x64": ["@sight-cli/win32-x64", "bin/sight.exe"],
};

function resolveBinary() {
  const override = process.env.SIGHT_BIN && process.env.SIGHT_BIN.trim();
  if (override) return override;

  const key = `${process.platform}-${process.arch}`;
  const entry = PLATFORMS[key];
  if (!entry) {
    const supported = Object.keys(PLATFORMS).join(", ");
    console.error(
      `sight: unsupported platform "${key}". Supported prebuilt targets: ${supported}.\n` +
        "Install from source with `cargo install --git https://github.com/sight-cli/sight` or set SIGHT_BIN."
    );
    process.exit(1);
  }

  const [pkg, relBin] = entry;
  try {
    return require.resolve(`${pkg}/${relBin}`);
  } catch {
    console.error(
      `sight: missing platform binary package "${pkg}" for ${key}.\n` +
        "Reinstall without omitting optional dependencies (`npm install -g @sight-cli/sight`) or set SIGHT_BIN."
    );
    process.exit(1);
  }
}

const binPath = resolveBinary();
const result = spawnSync(binPath, process.argv.slice(2), { stdio: "inherit" });

if (result.error) {
  console.error(`sight: failed to launch "${binPath}": ${result.error.message}`);
  process.exit(1);
}

if (result.signal) {
  process.kill(process.pid, result.signal);
}

process.exit(result.status ?? 1);
