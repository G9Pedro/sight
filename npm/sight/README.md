# sight-cli

Sight is a Rust CLI for reconstructing 3D geometry from overlapping images or video and measuring objects in calibrated views.

```bash
npm install -g sight-cli
sight --help
```

Run it without installing with `npx sight-cli --help`.

The package selects a prebuilt binary for macOS (arm64, x64), Linux with glibc (arm64, x64) or Windows (x64) from its optional dependencies. There is no postinstall script. Set `SIGHT_BIN` to run a different binary.

Local MP4/MOV input uses the built-in reader. Codec support varies by stream. URL downloads are unsupported.

See the [project README](https://github.com/G9Pedro/sight#readme) for usage and accuracy notes.
