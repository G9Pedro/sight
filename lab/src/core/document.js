import * as THREE from 'three';

let nextId = 1;

/**
 * The scene document: a flat list of nodes every lab reads and writes.
 * node = { id, name, kind, object (THREE.Object3D), data, recipe? }
 *   kind 'cloud'   data: { positions: Float32Array (local), count }
 *   kind 'mesh'    imported triangle mesh
 *   kind 'body'    CAD solid; `recipe` is its parametric definition, `data.shape` the evaluated B-rep
 *   kind 'cameras' reconstructed camera rig
 *   kind 'measure' a dimension
 * Events: 'change' (structure or content), 'select'.
 */
export class Document extends EventTarget {
  constructor(viewport) {
    super();
    this.viewport = viewport;
    this.nodes = [];
    this.selection = [];
    this.units = { name: 'units', calibrated: false };
  }

  add(node) {
    node.id ??= `n${nextId++}`;
    node.data ??= {};
    node.object.userData.nodeId = node.id;
    this.nodes.push(node);
    (node.helper ? this.viewport.helpers : this.viewport.scene).add(node.object);
    this.changed();
    return node;
  }

  remove(node) {
    const i = this.nodes.indexOf(node);
    if (i < 0) return;
    this.nodes.splice(i, 1);
    node.object.removeFromParent();
    node.dispose?.();
    node.object.traverse((o) => { o.geometry?.dispose?.(); });
    if (this.selection.includes(node)) this.select(this.selection.filter((n) => n !== node));
    this.changed();
  }

  get(id) { return this.nodes.find((n) => n.id === id); }
  ofKind(kind) { return this.nodes.filter((n) => n.kind === kind); }

  select(nodes, additive = false) {
    const list = Array.isArray(nodes) ? nodes : nodes ? [nodes] : [];
    if (additive) {
      for (const n of list) {
        const i = this.selection.indexOf(n);
        if (i >= 0) this.selection.splice(i, 1); else this.selection.push(n);
      }
    } else this.selection = list;
    this.dispatchEvent(new Event('select'));
    this.viewport.invalidate();
  }

  setVisible(node, visible) { node.object.visible = visible; this.changed(); }

  changed() {
    this.dispatchEvent(new Event('change'));
    this.viewport.invalidate();
  }

  bounds(nodes = this.nodes) {
    const box = new THREE.Box3();
    for (const n of nodes) {
      if (!n.object.visible || n.helper) continue;
      if (n.kind === 'cloud' && n.data.bounds) box.union(n.data.bounds.clone().applyMatrix4(n.object.matrixWorld));
      else box.expandByObject(n.object);
    }
    return box;
  }
}

/** Snapshot undo/redo. A lab registers a `capture()`/`restore(state)` pair for the part of the document it owns. */
export class History extends EventTarget {
  constructor() { super(); this.sources = []; this.undoStack = []; this.redoStack = []; }
  register(source) { this.sources.push(source); }
  snapshot() { return this.sources.map((s) => s.capture()); }
  /** Call before a change. */
  checkpoint(label = '') {
    this.undoStack.push({ label, state: this.snapshot() });
    if (this.undoStack.length > 100) this.undoStack.shift();
    this.redoStack.length = 0;
    this.dispatchEvent(new Event('change'));
  }
  async apply(from, to) {
    const entry = from.pop();
    if (!entry) return;
    to.push({ label: entry.label, state: this.snapshot() });
    for (let i = 0; i < this.sources.length; i++) await this.sources[i].restore(entry.state[i]);
    this.dispatchEvent(new Event('change'));
  }
  undo() { return this.apply(this.undoStack, this.redoStack); }
  redo() { return this.apply(this.redoStack, this.undoStack); }
}
