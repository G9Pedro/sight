# sight lab

A three.js workbench for what `sight` reconstructs, and the base every further lab is built on.
One viewport, one scene document, and labs that plug into both.

```
cd lab
npm install
npm run dev        # http://127.0.0.1:5177
```

Three labs ship with it:

- **Scan** opens engine runs (point cloud, camera path, mesh), stands them upright from the cameras alone, and starts new
  reconstructions through a local bridge to the `sight` binary.
- **CAD** is a parametric B-rep modeller on OpenCascade (WASM): primitives, sketch → extrude / revolve on any workplane,
  union / cut / intersect, fillet, chamfer, move and rotate, mass properties, STEP import and export, STL export.
  A workplane can sit on a scanned surface, so you can model against a scan.
- **Measure** takes distances and angles snapped to scan points and CAD faces, and sets the real-world scale from one known length.

`?run=<name>#scan` opens a run directly; `?demo=cad#cad` builds the example part.

## The engine bridge

`vite.config.js` adds a few endpoints to the dev server, reachable from this machine only:

| Endpoint | Purpose |
| --- | --- |
| `GET /api/runs` | runs in `lab/runs` (or `SIGHT_RUNS`) |
| `GET /api/runs/<name>/<file>` | a run's file, with Range support |
| `POST /api/reconstruct` | `{ name, input, maxFrames, mesh, cad, tiles }` starts `sight auto` |
| `GET /api/jobs/<name>` | state and log of a started run |

The binary is `SIGHT_BIN`, or `../target/release/sight` (build it with `cargo build --release` in the repo root).
To add an existing run by hand, put its `result.json` and `dense.ply` in `lab/runs/<name>/`.

## Layout

```
src/core/viewport.js   renderer, cameras, edge shading, workplane and grid, picking, tags
src/core/document.js   scene document (nodes, selection) and undo history
src/core/lab.js        the shell: rail, panels, scene tree, inspector, tools, commands, file routing
src/core/io.js         PLY / GLB / STL / OBJ in, STL out
src/core/ui.js         DOM helpers for panels
src/cad/kernel.js      recipes → OpenCascade solids → meshes, STEP
src/labs/*.js          the labs
```

The world is Z-up. A scan is scaled so its camera ring is about 20 units across; real units come from calibration
(`doc.units`). Use `lab.length(v)` to print a length.

## Writing a lab

A lab is one module with a default export, listed in `src/labs/index.js`:

```js
import { section, button } from '../core/ui.js';

export default {
  id: 'volume', title: 'Volume', icon: 'lab',
  mount({ viewport, doc, history, panel, lab, setTool, command, loader, inspector, busy }) {
    panel.append(section('Volume', button('Pick base plane', () => setTool(myTool))));
    command('Volume: pick base plane', () => setTool(myTool));
    return { activate() {}, deactivate() {} };
  },
};
```

What `mount` receives:

- `panel` – the lab's left panel. Build it with the helpers in `core/ui.js`.
- `doc` – the scene document. `doc.add({ name, kind, object, data })` puts a three.js object in the scene and the tree;
  `kind` is `cloud`, `mesh`, `body`, `cameras`, `measure`, or your own. Set `helper: true` for annotations that should
  draw on top. Listen for `change` and `select`.
- `viewport` – `pick(ev)` returns the surface or scan point under the cursor; `pointOnWorkplane(ev)` returns a snapped
  point on the sketch plane; `setTag(id, point, text)` pins a label; `invalidate()` requests a redraw (rendering is on
  demand); `helpers` is the overlay scene.
- `setTool({ name, hint, onClick, onMove, onDoubleClick, onKey, cancel })` – take over clicks in the view until Esc.
- `command(title, run)` – add to the palette (Ctrl+K). `loader(['.ext'], async (file) => …)` – handle opened or dropped files.
- `inspector((node) => element | null)` – contribute to the right panel when a node is selected.
- `history` – call `history.checkpoint()` before a change, and `history.register({ capture, restore })` for state you own.
- `busy(text, promise)` – show progress while work runs.

In the browser console, `lab` is the running shell: `lab.doc.nodes`, `lab.labs.get('cad').api.addBody(...)`.
