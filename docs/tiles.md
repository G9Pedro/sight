# Streaming tile sets

`sight tile` turns a point cloud into a level-of-detail tile set that a browser can stream.
A viewer loads a coarse version of the whole cloud first, then fetches detail only where the
camera needs it.

```sh
sight tile --input out/dense.ply --out out/tiles
sight auto --input frames --out out --tiles
node web/serve.mjs --data out
```

The second form tiles the reconstruction it just made. The last command serves the demo viewer at
`http://localhost:8080/tiles-demo.html?tiles=/data/tiles/tileset.json`.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--normals` | off | store normals, if the cloud has them |
| `--node-points N` | 65536 | most points in a node before it is split |
| `--grid N` | 128 | sampling grid of a node, a power of two from 16 to 256 |
| `--memory-mb N` | 1024 | points held in memory while building, approximately |
| `--max-file-mb N` | 256 | size at which a new data file is started |
| `--chunk-points N` | 1048576 | points sorted at a time |
| `--result FILE` | beside the cloud | `result.json` to take viewer hints from |

The input is a binary little-endian PLY with `x`, `y` and `z`. Colour and normals are optional.
It is read in blocks, so a cloud larger than memory works. Building needs temporary disk space of
15 bytes a point, or 17 with normals. Points with a non-finite coordinate are dropped and counted
in `droppedNonFinite`.

## Format

A tile set is a folder with `tileset.json`, `top.bin` and `data-000.bin`, `data-001.bin` and so on.

It is an additive octree. Every input point is stored in exactly one node. A node holds an evenly
spread sample of its cube and its descendants hold the rest, so drawing a node together with any
of its descendants is always correct.

`tileset.json` holds:

| Key | Meaning |
| --- | --- |
| `format`, `version` | `"sight-tiles"`, `1` |
| `points` | points in the tile set |
| `bounds` | `min` and `max` of the points |
| `cube` | `min` corner and edge `size` of the root node |
| `spacing` | sample spacing for each level |
| `encoding` | `bytesPerPoint` is 9, or 11 when `normal` is `"oct16"` |
| `files` | `name` and `bytes` of each data file |
| `nodes` | the hierarchy, one array per column |
| `scene` | viewer hints, when the engine wrote any |

`nodes` lists nodes breadth first. Bit `c` of `childMask` says child `c` exists, where bit 0 of `c`
is the upper half in x, bit 1 in y and bit 2 in z. Children follow in the same order, so node
positions come from walking the masks. `file` and `offset` locate a node's data, `points` is its
count and `spacing` is the distance between its points.

A node with `n` points is stored as three runs, little-endian:

1. `n` positions, three `u16` each: `cube.min + q / 65535 * cube.size` for that node's cube.
2. `n` colours, three sRGB bytes each.
3. `n` normals, two bytes each, if `encoding.normal` is `"oct16"`. They are octahedral, with 128 as
   zero and `0, 0` meaning no normal.

Rounding moves a point by at most half a step of its node's cube on each axis, which is
`cube.size / 131070`. The tile set is for viewing. Measure from the original cloud.

## Viewer

`web/sight-tiles.js` is one ES module. It needs three.js r180 or later.

```js
import { SightTiles } from './sight-tiles.js';

const tiles = new SightTiles('/data/tiles/tileset.json', { pointBudget: 4_000_000 });
scene.add(tiles);

function frame() {
  tiles.update(camera, renderer);
  renderer.render(scene, camera);
}
```

Call `update` once a frame. `tiles.ready` resolves when the hierarchy has loaded,
`tiles.pick(raycaster)` returns the point under a ray, and `tiles.dispose()` frees everything.
The server should support HTTP Range requests. Without them every request downloads a whole file.
`serve.mjs` supports them and takes `--latency` and `--no-range` to imitate slower servers.

`web/tools/measure.mjs` drives the demo page in a headless Chromium browser, takes screenshots and
prints load and frame timings.
