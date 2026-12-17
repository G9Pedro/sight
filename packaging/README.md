# Packaging & Distribution

[cargo-dist](https://github.com/axodotdev/cargo-dist) builds the releases for macOS, Linux and Windows. Install from a checkout with `cargo install --locked --path .`. The other commands below require published packages. Local MP4/MOV input uses the built-in reader. Codec support varies by stream. URL downloads are unsupported.

## Install

### Installer scripts

```bash
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/G9Pedro/sight/releases/latest/download/sight-cli-installer.sh | sh
```

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://github.com/G9Pedro/sight/releases/latest/download/sight-cli-installer.ps1 | iex"
```

Both install `sight` into Cargo's bin directory (`~/.cargo/bin` by default) and add it to PATH.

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
brew install G9Pedro/tap/sight
```

### Winget (Windows)

```powershell
winget install SightCLI.Sight
```

### Cargo

The crate is `sight-cli`, because `sight` on crates.io is another project. The library and the binary are both named `sight`.

```bash
cargo binstall sight-cli          # prebuilt binary from the GitHub Release
cargo install --locked sight-cli  # from source, Rust 1.85 or later
```

### GitHub Releases (direct archives)

Download the archive for your platform from the [GitHub Releases](https://github.com/G9Pedro/sight/releases) page and verify its digest against `sha256.sum`:

```bash
sha256sum -c sha256.sum --ignore-missing
```

## Release Targets

| Platform | Rust Target | npm Package | Release Archive |
| --- | --- | --- | --- |
| macOS Apple Silicon | `aarch64-apple-darwin` | `sight-cli-darwin-arm64` | `sight-cli-aarch64-apple-darwin.tar.gz` |
| macOS Intel | `x86_64-apple-darwin` | `sight-cli-darwin-x64` | `sight-cli-x86_64-apple-darwin.tar.gz` |
| Linux x64 (glibc) | `x86_64-unknown-linux-gnu` | `sight-cli-linux-x64` | `sight-cli-x86_64-unknown-linux-gnu.tar.gz` |
| Linux arm64 (glibc) | `aarch64-unknown-linux-gnu` | `sight-cli-linux-arm64` | `sight-cli-aarch64-unknown-linux-gnu.tar.gz` |
| Windows x64 | `x86_64-pc-windows-msvc` | `@g9pedro/sight-cli-win32-x64` | `sight-cli-x86_64-pc-windows-msvc.zip` |

## Release Checklist

1. Bump `version` in `Cargo.toml` and refresh `Cargo.lock` (`cargo check`).
2. Sync all npm manifests to `Cargo.toml`:
   ```bash
   node npm/scripts/stage-release.mjs
   ```
3. Update `PackageVersion` and the release URLs in `packaging/winget/sight.yaml`.
4. Verify every manifest and the release plan:
   ```bash
   node npm/scripts/stage-release.mjs --check
   cargo publish --dry-run --locked
   dist plan
   ```
5. To rehearse the release, set `pr-run-mode = "upload"` in `dist-workspace.toml`, run `dist generate` and open a pull request. It runs the release tests, builds every archive and installer, and packs npm without publishing anything. Set it back to `"plan"` before merging.
6. Merge, then tag the commit on `main` and publish the crate:
   ```bash
   git tag vX.Y.Z
   git push origin vX.Y.Z
   cargo publish --locked
   ```

The tag starts `.github/workflows/release.yml`. It fails without changing a GitHub Release that already exists for the tag. The workflow

- runs the release tests on each target and builds its archive. `.github/build-setup.yml` links Linux binaries against glibc 2.17 and targets macOS 11. dist links the Windows binary against the static C runtime.
- builds the installer scripts, the Homebrew formula and `sha256.sum`.
- packs the six npm tarballs from those archives, checks their binaries and licenses, and runs the packaged command from an offline install on Linux x64 (`package.yml`). The tarballs are attached to the GitHub Release. The rendered WinGet manifest is the `winget-manifest` workflow artifact.
- creates the GitHub Release.
- pushes the formula to `G9Pedro/homebrew-tap`, and publishes the platform packages followed by `sight-cli` to npm (`publish-npm.yml`). npm versions that already exist are skipped.

Validate the rendered `sight.yaml` and submit it separately to `microsoft/winget-pkgs`. The workflow does not publish to WinGet or crates.io.

`release.yml` is generated. Change `dist-workspace.toml` and run `dist generate` instead of editing it, or the plan step fails.

## Build a release without CI

`packaging/cross-build.sh` builds all five targets on one Linux x64 host and writes `artifacts/` and `release-assets/`. It needs the four Rust targets that are not the host, [cargo-zigbuild](https://github.com/rust-cross/cargo-zigbuild) with zig, [rcodesign](https://github.com/indygreg/apple-platform-rs) to sign the macOS binaries ad hoc, and the Windows SDK libraries from [xwin](https://github.com/Jake-Shadle/xwin).

```bash
xwin --accept-license --arch x86_64 splat --output ~/xwin-sdk
XWIN_SDK=~/xwin-sdk bash packaging/cross-build.sh
node npm/scripts/stage-release.mjs --artifacts artifacts
bash npm/scripts/pack-release.sh
cp npm/dist/*.tgz release-assets/
(cd release-assets && sha256sum *.tar.gz *.zip *.tgz | sort -k2 > sha256.sum)
python3 packaging/render-winget.py
```

It does not build the installer scripts or the Homebrew formula.

Publish the platform tarballs before `sight-cli-X.Y.Z.tgz`, which depends on them.

## Reproduce the packaging checks

With the archives for all five targets in `release-assets/`, run these commands from the repository root in Bash. The checks use npm, tar, unzip and Python 3.11 or later.

```bash
node npm/scripts/stage-release.mjs --check
bash npm/scripts/unpack-archives.sh release-assets artifacts
node npm/scripts/stage-release.mjs --artifacts artifacts
bash npm/scripts/pack-release.sh
python3 packaging/render-winget.py
```

The install test runs the current host's binary. The renderer checks the release URL and writes the WinGet manifest into `rendered/`.

## CI Secrets & Variables

- `NPM_TOKEN` (secret, optional): npm automation token with publish access to `sight-cli`, `sight-cli-*` and `@g9pedro/sight-cli-win32-x64`. When unset, npm staging and dry-run packing still run and publishing is skipped.
- `HOMEBREW_TAP_TOKEN` (secret, required for Homebrew): GitHub token with write access to the contents of `G9Pedro/homebrew-tap`. Without it the Homebrew job fails. The GitHub Release and npm are unaffected, and `sight.rb` is still attached to the release.
