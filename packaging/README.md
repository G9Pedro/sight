# Packaging & Distribution

The release workflow targets macOS, Linux and Windows. Install from a checkout with `cargo install --locked --path .`. The other commands below require published packages or a public repository. Video decoding requires `ffmpeg` on PATH. Install `ffprobe` for duration detection.

## Install

### npm / npx (zero-postinstall prebuilt binary)

```bash
npm install -g @sight-cli/sight
# or run directly without global install:
npx @sight-cli/sight --version
```

The npm wrapper requires Node.js 18 or later and selects its native binary from platform-specific optional dependencies. It needs no postinstall script.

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
| macOS Apple Silicon | `aarch64-apple-darwin` | `@sight-cli/darwin-arm64` | `sight-vX.Y.Z-aarch64-apple-darwin.tar.gz` |
| macOS Intel | `x86_64-apple-darwin` | `@sight-cli/darwin-x64` | `sight-vX.Y.Z-x86_64-apple-darwin.tar.gz` |
| Linux x64 (glibc) | `x86_64-unknown-linux-gnu` | `@sight-cli/linux-x64` | `sight-vX.Y.Z-x86_64-unknown-linux-gnu.tar.gz` |
| Linux arm64 (glibc) | `aarch64-unknown-linux-gnu` | `@sight-cli/linux-arm64` | `sight-vX.Y.Z-aarch64-unknown-linux-gnu.tar.gz` |
| Windows x64 | `x86_64-pc-windows-msvc` | `@sight-cli/win32-x64` | `sight-vX.Y.Z-x86_64-pc-windows-msvc.zip` |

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
   - Runs `cargo test --release --locked` on native targets and builds all 5 release targets.
   - Strips POSIX binaries, packages archives with `LICENSE` and `README.md`, and generates `SHA256SUMS.txt`.
   - Packs all six npm tarballs and checks their binaries and licenses. An offline installation runs the packaged command on Linux x64 without `SIGHT_BIN`. The `npm-packages` artifact contains the tested tarballs.
   - Creates the GitHub Release via `softprops/action-gh-release@v2`.
   - Stages and publishes the 5 `@sight-cli/<os>-<arch>` packages followed by `@sight-cli/sight` when `secrets.NPM_TOKEN` is configured.
   - Renders `Formula/sight.rb` with exact release checksums (attached as the `release-metadata` artifact) and pushes it to the Homebrew tap when `secrets.HOMEBREW_TAP_TOKEN` is configured.
7. Validate the rendered `sight.yaml` from the `release-metadata` artifact and submit it separately to `microsoft/winget-pkgs`. The workflow does not publish to WinGet or crates.io.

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

- `NPM_TOKEN` (secret, optional): npm automation token with publish access to `@sight-cli/*`. When unset, npm staging and dry-run packing still run and publishing is skipped.
- `HOMEBREW_TAP_TOKEN` (secret, optional): GitHub token with write access to the Homebrew tap repository. When unset, the rendered `Formula/sight.rb` is still attached as a workflow artifact.
- `HOMEBREW_TAP_REPO` (repository variable, optional): Override tap repository slug (defaults to `<repository owner>/homebrew-tap`).
