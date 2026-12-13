#!/usr/bin/env node
// Measures the tile renderer in headless Microsoft Edge (or any Chromium) over the DevTools
// protocol, and takes screenshots. No dependencies: Node 22+ has WebSocket built in.
//
//   node web/serve.mjs --data <dir>        (in another terminal)
//   node web/tools/measure.mjs --page "http://localhost:8080/tiles-demo.html?tiles=/data/x/tileset.json" \
//        --out <dir for screenshots> [--label x] [--swiftshader] [--width 1600 --height 900] [--seconds 8]
//
// Prints one JSON object: the WebGL renderer the numbers came from, load timings, and frame
// statistics for an orbit. --swiftshader forces software WebGL.

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf('--' + name);
  return i >= 0 && args[i + 1] !== undefined ? args[i + 1] : fallback;
};
const page = flag('page');
if (!page) {
  console.error('give --page <url>');
  process.exit(2);
}
const out = path.resolve(flag('out', '.'));
const label = flag('label', 'tiles');
const width = Number(flag('width', 1600));
const height = Number(flag('height', 900));
const seconds = Number(flag('seconds', 8));
const timeoutMs = Number(flag('timeout', 180)) * 1000;
const browser = flag('browser', 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe');
const port = 9300 + Math.floor(Math.random() * 500);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'sight-measure-'));
fs.mkdirSync(out, { recursive: true });

const flags = ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, `--window-size=${width},${height}`, '--no-first-run', '--no-default-browser-check', '--disable-gpu-vsync', '--disable-frame-rate-limit', '--hide-scrollbars', '--force-device-scale-factor=1'];
if (args.includes('--swiftshader')) flags.push('--enable-unsafe-swiftshader', '--use-angle=swiftshader');
else flags.push('--ignore-gpu-blocklist', '--enable-gpu');
const child = spawn(browser, [...flags, 'about:blank'], { stdio: 'ignore' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const verbose = args.includes('--verbose');
async function target() {
  for (let i = 0; i < 100; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const t = list.find((x) => x.type === 'page');
      if (t) return t.webSocketDebuggerUrl;
    } catch {}
    await sleep(100);
  }
  throw new Error('browser did not start');
}

let ws;
let nextId = 0;
const waiting = new Map();
const consoleLines = [];
function send(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++nextId;
    waiting.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
}
async function evaluate(expression) {
  if (verbose) console.error('> ' + expression.slice(0, 100));
  const r = await Promise.race([
    send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }),
    sleep(timeoutMs + seconds * 1000).then(() => {
      throw new Error('the page did not answer: ' + expression.slice(0, 100) + '\n' + consoleLines.join('\n'));
    }),
  ]);
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
async function until(expression, what) {
  const t = Date.now();
  for (;;) {
    if (await evaluate(expression)) return Date.now() - t;
    if (Date.now() - t > timeoutMs) throw new Error('timed out waiting for ' + what + '\n' + consoleLines.join('\n'));
    await sleep(50);
  }
}
async function shot(name) {
  await evaluate('new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))');
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  const file = path.join(out, `${label}-${name}.png`);
  fs.writeFileSync(file, Buffer.from(data, 'base64'));
  return file;
}
const settle = (what) => until('(() => { const s = window.__sight; return s && s.tiles && s.tiles.isReady && s.tiles.stats.settled && s.tiles.stats.visiblePoints > 0; })()', what);
const stats = () => evaluate('(() => { const s = window.__sight.tiles.stats; return { visibleNodes: s.visibleNodes, visiblePoints: s.visiblePoints, maxLevel: s.maxLevel, loadedNodes: s.loadedNodes, loadedMB: Math.round(s.loadedBytes / 1048576), downloadedMB: Math.round(s.downloadedBytes / 1048576), updateMs: +s.updateMs.toFixed(3) }; })()');

const result = { label, page, viewport: [width, height] };
try {
  ws = new WebSocket(await target());
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = reject;
  });
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.id && waiting.has(msg.id)) {
      const w = waiting.get(msg.id);
      waiting.delete(msg.id);
      msg.error ? w.reject(new Error(msg.error.message)) : w.resolve(msg.result);
    } else if (msg.method === 'Runtime.consoleAPICalled') {
      consoleLines.push(msg.params.args.map((a) => a.value ?? a.description ?? '').join(' '));
    } else if (msg.method === 'Runtime.exceptionThrown') {
      consoleLines.push('EXCEPTION ' + (msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text));
    }
  };
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url: page });
  const raw = new URL(page).searchParams.has('raw');
  if (raw) {
    await until('window.__sight && window.__sight.timings.firstPointsMs > 0', 'the raw cloud');
    result.renderer = await evaluate('window.__sight.gpu');
    result.timings = await evaluate('window.__sight.timings');
    result.points = await evaluate('window.__sight.raw.points');
    result.screenshots = [await shot('raw')];
    result.orbit = await evaluate(`window.__sight.orbitBench({ seconds: ${seconds} })`);
  } else {
    await settle('the first view');
    result.renderer = await evaluate('window.__sight.gpu');
    result.timings = await evaluate('window.__sight.timings');
    result.cloud = await evaluate('(() => { const s = window.__sight.tiles.stats; return { points: s.points, nodes: s.nodes, budget: window.__sight.tiles.pointBudget }; })()');
    result.views = {};
    result.screenshots = [];
    const view = async (name, setup) => {
      await evaluate(setup);
      const ms = await settle(name);
      result.screenshots.push(await shot(name));
      result.views[name] = { settleMs: ms, ...(await stats()) };
    };
    await view('overview', 'void 0');
    // the same view from the root node alone, then from the first two levels: the coarse end
    const budget = result.cloud.budget;
    await view('coarse-root', 'window.__sight.tiles.pointBudget = 1');
    await view('coarse-200k', 'window.__sight.tiles.pointBudget = 200000');
    await view('overview-again', `window.__sight.tiles.pointBudget = ${budget}`);
    await view('mid', 'window.__sight.setView(40, 20, 0.9)');
    await view('close', 'window.__sight.setView(40, 12, 0.3)');
    await view('closer', 'window.__sight.setView(130, 8, 0.12)');
    await view('far', 'window.__sight.setView(200, 35, 6)');
    await evaluate('window.__sight.setView(0, 25, 2.4)');
    await settle('the orbit start');
    // warm: everything the orbit needs is fetched on the first lap
    result.orbitFirstLap = await evaluate(`window.__sight.orbitBench({ seconds: ${seconds} })`);
    result.orbit = await evaluate(`window.__sight.orbitBench({ seconds: ${seconds} })`);
    result.orbitNoFinish = await evaluate(`window.__sight.orbitBench({ seconds: ${seconds}, finish: false })`);
    result.orbitClose = await evaluate(`window.__sight.orbitBench({ seconds: ${seconds}, distance: 0.6, elevation: 15 })`);
    result.after = await stats();
    // picking: a ray through the middle of the screen
    result.pick = await evaluate(`(() => { const s = window.__sight; s.setView(40, 20, 0.9); s.drawOnce(); const rc = new s.THREE.Raycaster(); rc.setFromCamera(new s.THREE.Vector2(0, 0), s.camera); const t = performance.now(); const hit = s.tiles.pick(rc); return { ms: +(performance.now() - t).toFixed(2), hit: hit && { point: hit.point.toArray(), distance: hit.distance, distanceToRay: hit.distanceToRay, color: hit.color } }; })()`);
  }
  if (consoleLines.length) result.console = consoleLines.slice(0, 20);
} catch (e) {
  result.error = String(e.message || e);
} finally {
  try {
    if (ws && ws.readyState === 1) await Promise.race([send('Browser.close'), sleep(2000)]);
  } catch {}
  child.kill();
  await sleep(300);
  try {
    fs.rmSync(profile, { recursive: true, force: true });
  } catch {}
}
console.log(JSON.stringify(result, null, 2));
process.exit(result.error ? 1 : 0);
