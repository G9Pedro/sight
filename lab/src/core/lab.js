// The lab shell: one viewport, one document, and a registry of labs that plug into them.
// A lab is `{ id, title, icon, mount(ctx) }`; see README.md for the contract.
import * as THREE from 'three';
import { Viewport } from './viewport.js';
import { Document, History } from './document.js';
import { h, section, button, icon, toast, pickFiles, fmt, kv, textField } from './ui.js';

export class Lab {
  constructor() {
    const $ = (id) => document.getElementById(id);
    this.el = { top: $('topbar'), rail: $('rail'), left: $('left'), right: $('right'), status: $('status'), overlay: $('overlay') };
    this.viewport = new Viewport($('view'), this.el.overlay);
    this.doc = new Document(this.viewport);
    this.history = new History();
    this.labs = new Map();
    this.commands = [];
    this.loaders = [];
    this.inspectors = [];
    this.active = null;
    this.tool = null;
    this.busyCount = 0;

    this.hintEl = h('div', { class: 'hint' });
    this.busyEl = h('div', { class: 'busy', style: { display: 'none' } });
    this.el.overlay.append(this.hintEl, this.busyEl);
    this.selBox = new THREE.Box3Helper(new THREE.Box3(), 0xffb454);
    this.selBox.visible = false;
    this.viewport.helpers.add(this.selBox);

    this.buildTopbar();
    this.buildStatus();
    this.doc.addEventListener('change', () => { this.renderTree(); this.updateSelectionBox(); });
    this.doc.addEventListener('select', () => { this.renderTree(); this.updateSelectionBox(); this.renderStatus(); });
    this.history.addEventListener('change', () => this.renderHistoryButtons());
    this.viewport.pickables = () => this.doc.nodes.filter((n) => !n.helper);
    this.viewport.onClick = (ev) => (this.tool?.onClick ? this.tool.onClick(ev) : this.clickSelect(ev));
    this.viewport.onMove = (ev) => this.trackCursor(ev);
    this.bindKeys();
    this.bindDrop();
    this.renderTree();

    this.command('Open files…', () => this.openFiles(), 'Ctrl+O');
    this.command('Frame all', () => this.frame(), 'F');
    this.command('Undo', () => this.history.undo(), 'Ctrl+Z');
    this.command('Redo', () => this.history.redo(), 'Ctrl+Y');
    for (const v of ['iso', 'top', 'front', 'right']) this.command(`View: ${v}`, () => this.viewport.setView(v));
    this.command('Delete selection', () => this.deleteSelection(), 'Del');
    this.command('Save screenshot', () => this.screenshot());
  }

  /** What every lab receives in mount(). */
  context() {
    const lab = this;
    return {
      lab, viewport: this.viewport, doc: this.doc, history: this.history,
      setTool: (tool) => this.setTool(tool),
      command: (...a) => this.command(...a),
      loader: (exts, fn) => this.loaders.push({ exts, fn }),
      inspector: (fn) => this.inspectors.push(fn),
      busy: (text, promise) => this.busy(text, promise),
      status: (text) => { this.statusMsg.textContent = text; },
      refreshInspector: () => this.renderTree(),
    };
  }

  define(def) {
    const entry = { ...def, panel: h('div'), api: null };
    this.labs.set(def.id, entry);
    const btn = h('button', { title: def.title, onClick: () => this.activate(def.id) }, icon(def.icon), def.short || def.title);
    entry.button = btn;
    this.el.rail.append(btn);
    entry.api = def.mount({ ...this.context(), panel: entry.panel }) || {};
    this.command(`Lab: ${def.title}`, () => this.activate(def.id));
    return entry;
  }

  activate(id) {
    const next = this.labs.get(id);
    if (!next || next === this.active) return;
    this.setTool(null);
    this.active?.api.deactivate?.();
    this.active?.button.classList.remove('on');
    this.active = next;
    next.button.classList.add('on');
    this.el.left.replaceChildren(next.panel);
    this.labTitle.textContent = next.title;
    next.api.activate?.();
    this.viewport.invalidate();
    history.replaceState(null, '', `#${id}`);
  }

  command(title, run, keys = '') { this.commands.push({ title, run, keys }); }

  // ---- tools ----
  setTool(tool) {
    if (this.tool === tool) return;
    this.tool?.cancel?.();
    this.tool = tool || null;
    this.viewport.tool = this.tool;
    this.hintEl.textContent = tool?.hint || '';
    this.viewport.canvas.style.cursor = tool ? 'crosshair' : '';
    this.active?.api.toolChanged?.(this.tool);
    this.viewport.invalidate();
  }

  async busy(text, promise) {
    this.busyCount++;
    this.busyEl.textContent = text;
    this.busyEl.style.display = '';
    try { return await promise; } finally {
      if (--this.busyCount === 0) this.busyEl.style.display = 'none';
    }
  }

  // ---- chrome ----
  buildTopbar() {
    const v = this.viewport;
    this.labTitle = h('span', { style: { color: 'var(--dim)' } });
    this.projBtn = button('Perspective', () => {
      const ortho = v.camera === v.persp;
      v.setProjection(ortho ? 'ortho' : 'persp');
      this.projBtn.textContent = ortho ? 'Orthographic' : 'Perspective';
    }, { title: 'Switch projection' });
    this.undoBtn = button('Undo', () => this.history.undo(), { title: 'Ctrl+Z' });
    this.redoBtn = button('Redo', () => this.history.redo(), { title: 'Ctrl+Y' });
    this.el.top.append(
      h('span', { class: 'brand' }, 'sight ', h('b', {}, 'lab')), this.labTitle, h('span', { class: 'sep' }),
      button('Open', () => this.openFiles(), { title: 'Open scans, meshes or CAD files (Ctrl+O). You can also drop files on the view.' }),
      this.undoBtn, this.redoBtn, h('span', { class: 'sep' }),
      ...['iso', 'top', 'front', 'right'].map((n) => button(n[0].toUpperCase() + n.slice(1), () => v.setView(n), { class: 'ghost' })),
      this.projBtn, button('Frame', () => this.frame(), { title: 'Fit the view to the selection, or to everything (F)' }),
      h('span', { class: 'grow' }),
      button(['Commands ', h('kbd', {}, 'Ctrl K')], () => this.openPalette(), { class: 'ghost' }),
    );
    this.renderHistoryButtons();
  }

  renderHistoryButtons() {
    this.undoBtn.disabled = !this.history.undoStack.length;
    this.redoBtn.disabled = !this.history.redoStack.length;
  }

  buildStatus() {
    this.statusMsg = h('span', {}, 'Ready');
    this.statusSel = h('span');
    this.statusCursor = h('span');
    this.statusUnits = h('span');
    this.el.status.append(this.statusMsg, h('span', { class: 'grow' }), this.statusSel, this.statusCursor, this.statusUnits);
    this.renderStatus();
  }

  renderStatus() {
    const s = this.doc.selection;
    this.statusSel.textContent = s.length ? `${s.length} selected` : '';
    const u = this.doc.units;
    this.statusUnits.textContent = u.calibrated ? `1 unit = ${fmt(u.scale, 5)} ${u.name}` : 'uncalibrated scale';
  }

  /** A length in view units, written in calibrated units when the scale is known. */
  length(v) {
    const u = this.doc.units;
    return u.calibrated ? `${fmt(v * u.scale, 3)} ${u.name}` : fmt(v, 3);
  }

  trackCursor(ev) {
    const now = performance.now();
    if (now - (this.lastTrack || 0) < 60) return;
    this.lastTrack = now;
    const p = this.viewport.pointOnWorkplane(ev, false);
    this.statusCursor.textContent = p ? `u ${fmt(p.u, 2)}  v ${fmt(p.v, 2)}` : '';
  }

  // ---- scene tree and inspector ----
  renderTree() {
    const doc = this.doc;
    const rows = doc.nodes.map((n) => h('li', {
      class: `${doc.selection.includes(n) ? 'sel' : ''} ${n.object.visible ? '' : 'off'}`,
      onClick: (e) => doc.select(n, e.shiftKey || e.ctrlKey),
      onDblclick: () => this.frame([n]),
    },
      h('span', { class: 'kind' }, n.kind), h('span', { class: 'name', title: n.name }, n.name),
      button(n.object.visible ? '●' : '○', (e) => { e.stopPropagation(); doc.setVisible(n, !n.object.visible); }, { class: 'ghost', title: 'Show or hide' }),
      button('×', (e) => { e.stopPropagation(); this.deleteNodes([n]); }, { class: 'ghost', title: 'Delete' }),
    ));
    const tree = section('Scene', rows.length ? h('ul', { class: 'tree' }, rows) : h('p', { class: 'note' }, 'Nothing here yet. Load a scan, or add a body in the CAD lab.'));
    const sel = doc.selection;
    let inspector = null;
    if (sel.length === 1) {
      const node = sel[0];
      const custom = this.inspectors.map((fn) => fn(node)).filter(Boolean);
      inspector = [section('Selected', textField('Name', node.name, (v) => { node.name = v || node.name; doc.changed(); })), ...custom];
      if (!custom.length) inspector.push(section('Details', this.genericDetails(node)));
    } else if (sel.length > 1) {
      inspector = section('Selected', h('p', { class: 'note' }, `${sel.length} items. Shift-click to add or remove.`));
    }
    // keep focus and scroll stable when a field edit re-renders the panel
    const top = this.el.right.scrollTop;
    this.el.right.replaceChildren(tree, ...[inspector].flat(Infinity).filter(Boolean));
    this.el.right.scrollTop = top;
  }

  genericDetails(node) {
    const box = this.doc.bounds([node]), size = box.isEmpty() ? null : box.getSize(new THREE.Vector3());
    return kv([
      node.kind === 'cloud' && ['Points', node.data.count.toLocaleString()],
      node.data.triangles && ['Triangles', node.data.triangles.toLocaleString()],
      size && ['Size', `${this.length(size.x)} × ${this.length(size.y)} × ${this.length(size.z)}`],
    ]);
  }

  updateSelectionBox() {
    // scans span the whole landscape, so a box round one says nothing; the tree row shows the selection instead
    const nodes = this.doc.selection.filter((n) => !n.helper && n.object.visible && n.kind !== 'cloud' && n.kind !== 'cameras');
    const box = nodes.length ? this.doc.bounds(nodes) : null;
    this.selBox.visible = !!box && !box.isEmpty();
    if (this.selBox.visible) this.selBox.box.copy(box);
    this.viewport.invalidate();
  }

  clickSelect(ev) {
    const hit = this.viewport.pick(ev);
    this.doc.select(hit ? hit.node : [], ev.shiftKey && !!hit);
  }

  deleteSelection() { this.deleteNodes([...this.doc.selection]); }
  deleteNodes(nodes) {
    if (!nodes.length) return;
    if (nodes.some((n) => n.kind === 'body')) this.history.checkpoint('delete');
    for (const n of nodes) this.doc.remove(n);
  }

  frame(nodes) {
    const list = nodes || (this.doc.selection.length ? this.doc.selection : this.doc.nodes);
    this.viewport.frame(this.doc.bounds(list));
  }

  // ---- files ----
  async openFiles() {
    const exts = this.loaders.flatMap((l) => l.exts).join(',');
    this.loadFiles(await pickFiles(exts));
  }

  async loadFiles(files) {
    for (const file of files) {
      const ext = `.${file.name.split('.').pop().toLowerCase()}`;
      const loader = this.loaders.find((l) => l.exts.includes(ext));
      if (!loader) { toast(`No lab can open ${ext} files`, 'bad'); continue; }
      try {
        await this.busy(`Loading ${file.name}…`, loader.fn(file));
      } catch (e) {
        console.error(e);
        toast(`${file.name}: ${e.message}`, 'bad');
      }
    }
  }

  bindDrop() {
    const stage = this.viewport.canvas.parentElement;
    stage.addEventListener('dragover', (e) => e.preventDefault());
    stage.addEventListener('drop', (e) => { e.preventDefault(); this.loadFiles([...e.dataTransfer.files]); });
  }

  screenshot() {
    this.viewport.tick();
    this.viewport.canvas.toBlob((blob) => {
      const a = h('a', { href: URL.createObjectURL(blob), download: 'sight-lab.png' });
      a.click();
    });
  }

  // ---- keyboard and palette ----
  bindKeys() {
    window.addEventListener('keydown', (e) => {
      const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName);
      const mod = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
      if (mod && k === 'k') { e.preventDefault(); return this.openPalette(); }
      if (typing || this.paletteEl) return;
      if (mod && k === 'z') { e.preventDefault(); return e.shiftKey ? this.history.redo() : this.history.undo(); }
      if (mod && k === 'y') { e.preventDefault(); return this.history.redo(); }
      if (mod && k === 'o') { e.preventDefault(); return this.openFiles(); }
      if (this.tool?.onKey?.(e)) return;
      if (k === 'escape') { if (this.tool) this.setTool(null); else this.doc.select([]); return; }
      if (k === 'delete' || k === 'backspace') return this.deleteSelection();
      if (k === 'f') return this.frame();
      this.active?.api.onKey?.(e);
    });
  }

  openPalette() {
    if (this.paletteEl) return;
    let index = 0, shown = [];
    const input = h('input', { type: 'text', placeholder: 'Type a command…' });
    const list = h('ul');
    const close = () => { this.paletteEl?.remove(); this.paletteEl = null; };
    const run = (c) => { close(); if (c) Promise.resolve(c.run()).catch((e) => toast(e.message, 'bad')); };
    const render = () => {
      const q = input.value.toLowerCase().split(/\s+/).filter(Boolean);
      shown = this.commands.filter((c) => q.every((w) => c.title.toLowerCase().includes(w)));
      index = Math.min(index, Math.max(0, shown.length - 1));
      list.replaceChildren(...shown.map((c, i) => h('li', { class: i === index ? 'on' : '', onClick: () => run(c) }, c.title, h('small', {}, c.keys))));
      list.children[index]?.scrollIntoView({ block: 'nearest' });
    };
    input.addEventListener('input', () => { index = 0; render(); });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown') { index = Math.min(index + 1, shown.length - 1); render(); e.preventDefault(); }
      else if (e.key === 'ArrowUp') { index = Math.max(index - 1, 0); render(); e.preventDefault(); }
      else if (e.key === 'Enter') run(shown[index]);
      else if (e.key === 'Escape') close();
    });
    this.paletteEl = h('div', { id: 'palette', onPointerdown: (e) => { if (e.target === this.paletteEl) close(); } }, h('div', { class: 'box' }, input, list));
    document.body.append(this.paletteEl);
    render();
    input.focus();
  }
}
