import { Lab } from './core/lab.js';
import { toast } from './core/ui.js';
import labs from './labs/index.js';

const lab = new Lab();
for (const def of labs) lab.define(def);
const wanted = location.hash.slice(1);
lab.activate(lab.labs.has(wanted) ? wanted : labs[0].id);
window.lab = lab; // open the console and script the lab: lab.doc, lab.viewport, lab.labs.get('cad').api
window.addEventListener('unhandledrejection', (e) => { console.error(e.reason); toast(e.reason?.message || String(e.reason), 'bad'); });

// ?demo=cad builds the example part on load (also in the command palette)
if (new URLSearchParams(location.search).get('demo') === 'cad') {
  lab.labs.get('cad').api.example().then(async (made) => {
    // self-check used by the smoke test: STEP export must produce a real file
    const step = await lab.labs.get('cad').api.kernel.exportSTEP([made.bracket.data.shape]);
    const count = () => lab.doc.ofKind('body').length, history = [count()];
    await lab.history.undo(); history.push(count());
    await lab.history.redo(); history.push(count());
    document.documentElement.dataset.check = JSON.stringify({ undoRedo: history,bodies: lab.doc.ofKind('body').map((n) => ({ name: n.name, ...n.data.props, triangles: n.data.triangles })), stepBytes: step.size, stepHead: (await step.text()).slice(0, 20) });
  }).catch((e) => { document.documentElement.dataset.check = `FAILED ${e?.message || e}`; });
}
