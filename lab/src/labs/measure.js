// Measure lab: distances and angles snapped to scan points and CAD faces, and calibration of the scan's scale.
import * as THREE from 'three';
import { h, section, button, numberField, textField, kv, toast, fmt } from '../core/ui.js';

const LINE = new THREE.LineBasicMaterial({ color: 0xffb454, depthTest: false });
const DOT = new THREE.PointsMaterial({ color: 0xffb454, size: 7, sizeAttenuation: false, depthTest: false });

export default {
  id: 'measure', title: 'Measure', icon: 'measure',
  mount(ctx) {
    const { viewport, doc, panel, lab } = ctx;
    const state = { known: 1, unit: 'm', counter: 0 };
    const preview = new THREE.Line(new THREE.BufferGeometry(), LINE);
    preview.frustumCulled = false;
    preview.visible = false;
    viewport.helpers.add(preview);

    /** Surface or scan point under the cursor; the workplane when there is nothing there. */
    function snap(ev) {
      const hit = viewport.pick(ev, doc.nodes.filter((n) => !n.helper && n.kind !== 'cameras'));
      return hit ? hit.point : viewport.pointOnWorkplane(ev, true)?.point || null;
    }

    function text(node) {
      const p = node.data.points;
      if (node.data.type === 'distance') return lab.length(p[0].distanceTo(p[1]));
      const a = p[0].clone().sub(p[1]), b = p[2].clone().sub(p[1]);
      return `${fmt(THREE.MathUtils.radToDeg(a.angleTo(b)), 2)}°`;
    }
    function place(node) {
      const p = node.data.points;
      const at = node.data.type === 'distance' ? p[0].clone().lerp(p[1], 0.5) : p[1];
      viewport.setTag(node.id, at, text(node));
    }
    function refresh() { for (const n of doc.ofKind('measure')) { if (n.object.visible) place(n); else viewport.removeTag(n.id); } }

    function add(type, points) {
      const geo = new THREE.BufferGeometry().setFromPoints(points);
      const object = new THREE.Group();
      const line = new THREE.Line(geo, LINE), dots = new THREE.Points(geo, DOT);
      line.frustumCulled = dots.frustumCulled = false;
      line.renderOrder = dots.renderOrder = 4;
      object.add(line, dots);
      const node = doc.add({ name: `${type} ${++state.counter}`, kind: 'measure', helper: true, object, data: { type, points }, dispose() { viewport.removeTag(this.id); } });
      place(node);
      doc.select(node);
      return node;
    }

    function tool(type, need, hint) {
      const pts = [];
      return {
        name: type, hint,
        onClick(ev) {
          const p = snap(ev);
          if (!p) return;
          pts.push(p);
          if (pts.length === need) { add(type, pts.splice(0)); preview.visible = false; }
        },
        onMove(ev) {
          const now = performance.now();
          if (!pts.length || now - (this.last || 0) < 50) return; // picking a multi-million point cloud is not free
          this.last = now;
          const p = snap(ev);
          if (!p) return;
          preview.geometry.dispose();
          preview.geometry = new THREE.BufferGeometry().setFromPoints([...pts, p]);
          preview.visible = true;
          viewport.invalidate();
        },
        cancel() { preview.visible = false; viewport.invalidate(); },
      };
    }
    const distanceTool = () => tool('distance', 2, 'Distance: click two points. Points snap to scan points and faces. Esc stops.');
    const angleTool = () => tool('angle', 3, 'Angle: click a point on one arm, the corner, then a point on the other arm. Esc stops.');

    function calibrate() {
      const node = doc.selection.find((n) => n.kind === 'measure' && n.data.type === 'distance');
      if (!node) return toast('Select a distance you know the real length of');
      if (!(state.known > 0)) return toast('Enter the real length');
      const d = node.data.points[0].distanceTo(node.data.points[1]);
      Object.assign(doc.units, { calibrated: true, scale: state.known / d, name: state.unit || 'units' });
      doc.changed();
      doc.select(doc.selection);
      toast(`Scale set: 1 unit = ${fmt(doc.units.scale, 5)} ${doc.units.name}`);
    }
    function clearScale() { Object.assign(doc.units, { calibrated: false, scale: 1, name: 'units' }); doc.changed(); doc.select(doc.selection); }

    doc.addEventListener('change', refresh);

    ctx.inspector((node) => {
      if (node.kind !== 'measure') return null;
      const p = node.data.points;
      return section('Measurement', kv([
        [node.data.type === 'distance' ? 'Length' : 'Angle', text(node)],
        node.data.type === 'distance' && ['Rise (Z)', lab.length(Math.abs(p[1].z - p[0].z))],
        node.data.type === 'distance' && ['Run (XY)', lab.length(Math.hypot(p[1].x - p[0].x, p[1].y - p[0].y))],
      ]));
    });

    function render() {
      const t = lab.tool?.name, u = doc.units;
      panel.replaceChildren(
        section('Tools', h('div', { class: 'tools two' },
          button('Distance', () => lab.setTool(t === 'distance' ? null : distanceTool()), { class: t === 'distance' ? 'on' : '' }),
          button('Angle', () => lab.setTool(t === 'angle' ? null : angleTool()), { class: t === 'angle' ? 'on' : '' }))),
        section('Scale',
          h('p', { class: 'note', style: { margin: '0 0 8px' } }, u.calibrated ? `1 view unit = ${fmt(u.scale, 5)} ${u.name}.` : 'A photo reconstruction has no real-world scale until you give it one. Measure something whose length you know, select it, and enter that length.'),
          numberField('Real length', state.known, (v) => { state.known = v; }, { min: 0 }),
          textField('Unit', state.unit, (v) => { state.unit = v.trim(); }),
          h('div', { class: 'tools two', style: { marginTop: '8px' } }, button('Calibrate', calibrate, { class: 'primary' }), button('Clear', clearScale, { disabled: !u.calibrated })),
        ),
      );
    }
    ctx.command('Measure: distance', () => { lab.activate('measure'); lab.setTool(distanceTool()); });
    ctx.command('Measure: angle', () => { lab.activate('measure'); lab.setTool(angleTool()); });
    doc.addEventListener('select', () => { if (lab.active?.id === 'measure') render(); });

    render();
    return { activate: render, toolChanged: render, add, calibrate, state };
  },
};
