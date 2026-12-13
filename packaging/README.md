# Packaging & Distribution

The release workflow targets macOS, Linux and Windows. Install from a checkout with `cargo install --locked --path .`. The other commands below require published packages or a public repository. Video decoding requires `ffmpeg` on PATH. Install `ffprobe` for duration detection.

## Install

### npm / npx (zero-postinstall prebuilt binary)

```bash
npm install -g sight-cli
# or run directly without global install:
npx sight-cli --version
```

The npm wrapper requires Node.js 18 or later and selects its native binary from platform-specific optional dependencies. It needs no postinstall script. The Windows binary is in the `@g9pedro` scope because npm rejects the unscoped name as spam.

For local development or testing against a custom build, set `SIGHT_BIN`:

```bash
SIGHT_BIN=./target/release/sight node npm/sight/bin/sight.js --version
```

### Homebrew (macOS & Linux)

```bash
brew tap G9Pedro/tap
brew install sight
```

### Winget (Windows)

```powershell
winget install SightCLI.Sight
```

### Cargo (build from source)

```bash
cargo install --git https://github.com/G9Pedro/sight
```

### GitHub Releases (direct archives)

Download the archive for your platform from the [GitHub Releases](https://github.com/G9Pedro/sight/releases) page and verify its digest against `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
```

## Release Targets

| Platform | Rust Target | npm Package | Release Archive |
| --- | --- | --- | --- |
| macOS Apple Silicon | `aarch64-apple-darwin` | `sight-cli-darwin-arm64` | `sight-vX.Y.Z-aarch64-apple-darwin.tar.gz` |
| macOS Intel | `x86_64-apple-darwin` | `sight-cli-darwin-x64` | `sight-vX.Y.Z-x86_64-apple-darwin.tar.gz` |
| Linux x64 (glibc) | `x86_64-unknown-linux-gnu` | `sight-cli-linux-x64` | `sight-vX.Y.Z-x86_64-unknown-linux-gnu.tar.gz` |
| Linux arm64 (glibc) | `aarch64-unknown-linux-gnu` | `sight-cli-linux-arm64` | `sight-vX.Y.Z-aarch64-unknown-linux-gnu.tar.gz` |
| Windows x64 | `x86_64-pc-windows-msvc` | `@g9pedro/sight-cli-win32-x64` | `sight-vX.Y.Z-x86_64-pc-windows-msvc.zip` |

## Release Checklist

1. Bump `version` in `Cargo.toml` and refresh `Cargo.lock` (`cargo check`).
2. Sync all npm manifests to `Cargo.toml`:
   ```bash
   node npm/scripts/stage-release.mjs
   ```
3. Update `version` in `Formula/sight.rb` and `PackageVersion` / release URLs in `packaging/winget/sight.yaml`.
4. Verify every manifest matches `Cargo.toml`:
   ```bash
   node npm/scripts/stage-release.mjs --check
   ```
5. Use the manual workflow with `dry_run` enabled to inspect all artifacts before publishing. For publication, the repository must match `Cargo.toml` and the workflow must run on the matching tag. Commit the version bump, tag `vX.Y.Z` and push.
   ```bash
   git tag vX.Y.Z
   git push origin main vX.Y.Z
   ```
6. `.github/workflows/release.yml` automatically:
   - Verifies the tag matches `Cargo.toml`.
   - Publishes nothing when the tag already has a GitHub Release with `SHA256SUMS.txt`, such as one published from a draft.
   - Runs `cargo test --release --locked` on native targets and builds all 5 release targets.
   - Links Linux binaries against glibc 2.17, the Windows binary against the static C runtime and macOS binaries for macOS 11 and later, packages archives with `LICENSE` and `README.md`, and generates `SHA256SUMS.txt`.
   - Packs all six npm tarballs and checks their binaries and licenses. An offline installation runs the packaged command on Linux x64 without `SIGHT_BIN`. The `npm-packages` artifact contains the tested tarballs, which are also attached to the GitHub Release.
   - Creates the GitHub Release via `softprops/action-gh-release@v2`.
   - Stages and publishes the 5 platform packages followed by `sight-cli` when `secrets.NPM_TOKEN` is configured. Versions already on npm are skipped.
   - Renders `Formula/sight.rb` with exact release checksums (attached as the `release-metadata` artifact) and pushes it to the Homebrew tap when `secrets.HOMEBREW_TAP_TOKEN` is configured.
7. Validate the rendered `sight.yaml` from the `release-metadata` artifact and submit it separately to `microsoft/winget-pkgs`. The workflow does not publish to WinGet or crates.io.

## Build a release without CI

`packaging/cross-build.sh` builds all five targets on one Linux x64 host and writes `artifacts/` and `release-assets/`. It needs the four Rust targets that are not the host, [cargo-zigbuild](https://github.com/rust-cross/cargo-zigbuild) with zig, [rcodesign](https://github.com/indygreg/apple-platform-rs) to sign the macOS binaries ad hoc, and the Windows SDK libraries from [xwin](https://github.com/Jake-Shadle/xwin).

```bash
xwin --accept-license --arch x86_64 splat --output ~/xwin-sdk
XWIN_SDK=~/xwin-sdk bash packaging/cross-build.sh
node npm/scripts/stage-release.mjs --artifacts artifacts
bash npm/scripts/pack-release.sh
cp npm/dist/*.tgz release-assets/
(cd release-assets && sha256sum *.tar.gz *.zip *.tgz | sort -k2 > SHA256SUMS.txt)
python3 packaging/render-release.py
```

Publish the platform tarballs before `sight-cli-X.Y.Z.tgz`, which depends on them.

## Reproduce the packaging checks

With binaries under `artifacts/bin-<rust-target>/` and the archive checksum file in `release-assets/`, run these commands from the repository root in Bash. The checks use npm, tar and Python 3.11 or later.

```bash
node npm/scripts/stage-release.mjs --check
node npm/scripts/stage-release.mjs --artifacts artifacts
bash npm/scripts/pack-release.sh
python3 packaging/render-release.py
```

The install test runs the current host's binary. The renderer verifies archive names and release URLs, then writes Homebrew and WinGet manifests into `rendered/`.

## CI Secrets & Variables

- `NPM_TOKEN` (secret, optional): npm automation token with publish access to `sight-cli`, `sight-cli-*` and `@g9pedro/sight-cli-win32-x64`. When unset, npm staging and dry-run packing still run and publishing is skipped.
- `HOMEBREW_TAP_TOKEN` (secret, optional): GitHub token with write access to the Homebrew tap repository. When unset, the rendered `Formula/sight.rb` is still attached as a workflow artifact.
- `HOMEBREW_TAP_REPO` (repository variable, optional): Override tap repository slug (defaults to `<repository owner>/homebrew-tap`).
