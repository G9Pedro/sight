# sight

Standalone pure-Rust spatial geometry and sub-inch 3D reconstruction CLI for agents and developers.

`sight` takes photos, videos, masks, and optional map, scale, or depth priors and builds calibrated 3D camera models, dense geometry, and dimension measurements with propagated uncertainty (`errorM`).

## Install

Global npm CLI:

```bash
npm install -g github:G9Pedro/sight
```

Or from source with Cargo:

```bash
cargo install --git https://github.com/G9Pedro/sight
```

## Quick start

```bash
sight --help
sight priors
sight init scene.json
sight solve scene.json --full
```
