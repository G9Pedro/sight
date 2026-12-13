#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(SCRIPT_DIR, "../..");

const TARGETS = [
  {
    platform: "darwin-arm64",
    pkg: "sight-cli-darwin-arm64",
    rustTarget: "aarch64-apple-darwin",
    bin: "sight",
    posix: true,
  },
  {
    platform: "darwin-x64",
    pkg: "sight-cli-darwin-x64",
    rustTarget: "x86_64-apple-darwin",
    bin: "sight",
    posix: true,
  },
  {
    platform: "linux-x64",
    pkg: "sight-cli-linux-x64",
    rustTarget: "x86_64-unknown-linux-gnu",
    bin: "sight",
    posix: true,
  },
  {
    platform: "linux-arm64",
    pkg: "sight-cli-linux-arm64",
    rustTarget: "aarch64-unknown-linux-gnu",
    bin: "sight",
    posix: true,
  },
  {
    platform: "win32-x64",
    pkg: "@g9pedro/sight-cli-win32-x64",
    rustTarget: "x86_64-pc-windows-msvc",
    bin: "sight.exe",
    posix: false,
  },
];

function parseArgs(argv) {
  const opts = {
    check: false,
    npmOnly: false,
    allowPartial: false,
    artifacts: null,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--check") {
      opts.check = true;
    } else if (arg === "--npm-only") {
      opts.npmOnly = true;
    } else if (arg === "--allow-partial") {
      opts.allowPartial = true;
    } else if (arg === "--artifacts") {
      opts.artifacts = argv[++i];
      if (!opts.artifacts) {
        throw new Error("--artifacts requires a directory path");
      }
    } else if (arg.startsWith("--artifacts=")) {
      opts.artifacts = arg.slice("--artifacts=".length);
    } else if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else {
      throw new Error(`unknown argument: ${arg}`);
    }
  }
  return opts;
}

function readCargoVersion() {
  const cargoPath = path.join(ROOT, "Cargo.toml");
  const text = fs.readFileSync(cargoPath, "utf8");
  let inPackage = false;
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.startsWith("[")) {
      inPackage = line === "[package]";
      continue;
    }
    if (inPackage) {
      const m = line.match(/^version\s*=\s*"([^"]+)"/);
      if (m) return m[1];
    }
  }
  throw new Error("Could not find [package].version in Cargo.toml");
}

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, "utf8"));
}

function writeJson(filePath, value) {
  fs.writeFileSync(filePath, `${JSON.stringify(value, null, 2)}\n`, "utf8");
}

function resolveBinaryArtifact(artifactsDir, target) {
  const ext = target.posix ? "" : ".exe";
  const candidates = [
    path.join(artifactsDir, `bin-${target.rustTarget}`, target.bin),
    path.join(artifactsDir, target.rustTarget, target.bin),
    path.join(artifactsDir, target.platform, target.bin),
    path.join(artifactsDir, target.rustTarget, "release", target.bin),
    path.join(artifactsDir, `sight-${target.rustTarget}${ext}`),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      return candidate;
    }
  }
  return { missing: candidates };
}

function runCheck(version, npmOnly) {
  const errors = [];
  const checked = [];
  const repo = fs.readFileSync(path.join(ROOT, "Cargo.toml"), "utf8")
    .match(/^repository\s*=\s*"([^"]+)"/m)?.[1];
  if (!repo) throw new Error("Missing Cargo.toml repository");

  function checkRepository(pkg, file) {
    if (pkg.repository?.url !== `git+${repo}.git`) {
      errors.push(`${file}: repository must match ${repo}`);
    }
  }

  const wrapperPath = path.join(ROOT, "npm", "sight", "package.json");
  const wrapper = readJson(wrapperPath);
  checkRepository(wrapper, "npm/sight/package.json");
  if (wrapper.version !== version) {
    errors.push(
      `npm/sight/package.json: version is "${wrapper.version}", expected "${version}"`
    );
  }
  const optDeps = wrapper.optionalDependencies || {};
  for (const target of TARGETS) {
    if (optDeps[target.pkg] !== version) {
      errors.push(
        `npm/sight/package.json: optionalDependencies["${target.pkg}"] is "${optDeps[target.pkg]}", expected "${version}"`
      );
    }
  }
  for (const depName of Object.keys(optDeps)) {
    if (!TARGETS.some((t) => t.pkg === depName)) {
      errors.push(
        `npm/sight/package.json: unexpected optionalDependency "${depName}"`
      );
    }
  }
  checked.push("npm/sight/package.json");

  for (const target of TARGETS) {
    const relPath = `npm/platforms/${target.platform}/package.json`;
    const pkgPath = path.join(ROOT, relPath);
    const pkg = readJson(pkgPath);
    checkRepository(pkg, relPath);
    if (pkg.name !== target.pkg) {
      errors.push(`${relPath}: name is "${pkg.name}", expected "${target.pkg}"`);
    }
    if (pkg.version !== version) {
      errors.push(
        `${relPath}: version is "${pkg.version}", expected "${version}"`
      );
    }
    checked.push(relPath);
  }

  if (!npmOnly) {
    const formula = fs.readFileSync(path.join(ROOT, "Formula/sight.rb"), "utf8");
    if (formula.match(/^\s*version\s+"([^"]+)"/m)?.[1] !== version) {
      errors.push(`Formula/sight.rb: expected version "${version}"`);
    }
    checked.push("Formula/sight.rb");

    const winget = fs.readFileSync(path.join(ROOT, "packaging/winget/sight.yaml"), "utf8");
    if (winget.match(/^PackageVersion:\s*(\S+)/m)?.[1] !== version) {
      errors.push(`packaging/winget/sight.yaml: expected PackageVersion "${version}"`);
    }
    if (winget.match(/^ReleaseNotesUrl:\s*(\S+)/m)?.[1] !== `${repo}/releases/tag/v${version}`) {
      errors.push("packaging/winget/sight.yaml: incorrect ReleaseNotesUrl");
    }
    checked.push("packaging/winget/sight.yaml");
  }

  if (errors.length > 0) {
    console.error(`Version alignment check FAILED (Cargo.toml = ${version}):`);
    for (const err of errors) {
      console.error(`  - ${err}`);
    }
    process.exit(1);
  }

  console.log(
    `Version alignment OK (${version}) across ${checked.length} manifests:\n  - ${checked.join("\n  - ")}`
  );
}

function runStage(version, artifactsDir, allowPartial) {
  const wrapperPath = path.join(ROOT, "npm", "sight", "package.json");
  const wrapper = readJson(wrapperPath);
  wrapper.version = version;
  wrapper.optionalDependencies = Object.fromEntries(
    TARGETS.map((t) => [t.pkg, version])
  );
  writeJson(wrapperPath, wrapper);
  console.log(`Synced npm/sight/package.json -> ${version}`);

  for (const target of TARGETS) {
    const relPath = `npm/platforms/${target.platform}/package.json`;
    const pkgPath = path.join(ROOT, relPath);
    const pkg = readJson(pkgPath);
    pkg.version = version;
    writeJson(pkgPath, pkg);
    console.log(`Synced ${relPath} -> ${version}`);
  }

  if (!artifactsDir) {
    return;
  }

  const resolvedArtifacts = path.resolve(artifactsDir);
  if (!fs.existsSync(resolvedArtifacts)) {
    throw new Error(`Artifacts directory does not exist: ${resolvedArtifacts}`);
  }

  for (const target of TARGETS) {
    const found = resolveBinaryArtifact(resolvedArtifacts, target);
    if (typeof found !== "string") {
      const msg = `Missing binary for ${target.rustTarget} (${target.platform}). Checked:\n  - ${found.missing.join("\n  - ")}`;
      if (allowPartial) {
        console.warn(`WARN: ${msg}`);
        continue;
      }
      throw new Error(msg);
    }

    const destDir = path.join(ROOT, "npm", "platforms", target.platform, "bin");
    const destPath = path.join(destDir, target.bin);
    fs.mkdirSync(destDir, { recursive: true });
    fs.copyFileSync(found, destPath);
    if (target.posix) {
      fs.chmodSync(destPath, 0o755);
    }
    console.log(
      `Staged ${path.relative(ROOT, destPath)} <- ${found}${target.posix ? " (0755)" : ""}`
    );
  }
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(
      [
        "Usage: node npm/scripts/stage-release.mjs [options]",
        "",
        "Options:",
        "  --check             Verify manifest versions match Cargo.toml without writing",
        "  --npm-only          With --check, check only npm/**/package.json manifests",
        "  --artifacts <dir>   Copy prebuilt target binaries into npm/platforms/*/bin/",
        "  --allow-partial     With --artifacts, warn instead of failing on missing targets",
        "  -h, --help          Show this help text",
      ].join("\n")
    );
    return;
  }

  const version = readCargoVersion();
  if (opts.check) {
    runCheck(version, opts.npmOnly);
  } else {
    runStage(version, opts.artifacts, opts.allowPartial);
  }
}

try {
  main();
} catch (err) {
  console.error(`stage-release: ${err.message}`);
  process.exit(1);
}
