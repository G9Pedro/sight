// Dev server plus a small local bridge to the `sight` engine:
//   GET  /api/runs                 -> [{ name, files, registered, points, seconds }]
//   GET  /api/runs/<name>/<file>   -> a run's output file (supports Range)
//   POST /api/reconstruct          -> { name, input, maxFrames, mesh, cad } starts `sight auto`; GET /api/jobs/<name> follows it
// Runs live in lab/runs (or SIGHT_RUNS). The engine binary is SIGHT_BIN or ../target/release/sight(.exe).
import { defineConfig } from 'vite';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const RUNS = path.resolve(process.env.SIGHT_RUNS || path.join(here, 'runs'));
const BIN = process.env.SIGHT_BIN || path.join(here, '..', 'target', 'release', process.platform === 'win32' ? 'sight.exe' : 'sight');
const NAME = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
const FILE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/;
const MIME = { '.json': 'application/json', '.ply': 'application/octet-stream', '.glb': 'model/gltf-binary', '.step': 'model/step', '.dxf': 'image/vnd.dxf', '.bin': 'application/octet-stream' };
const jobs = new Map(); // name -> { state, log, started }

function json(res, code, body) {
  res.statusCode = code;
  res.setHeader('content-type', 'application/json');
  res.end(JSON.stringify(body));
}

function listRuns() {
  if (!fs.existsSync(RUNS)) return [];
  return fs.readdirSync(RUNS, { withFileTypes: true }).filter((d) => d.isDirectory() && NAME.test(d.name)).map((d) => {
    const dir = path.join(RUNS, d.name);
    const files = fs.readdirSync(dir, { withFileTypes: true }).filter((f) => f.isFile() || f.isDirectory()).map((f) => (f.isDirectory() ? `${f.name}/` : f.name));
    const out = { name: d.name, files, job: jobs.get(d.name)?.state };
    try {
      const r = JSON.parse(fs.readFileSync(path.join(dir, 'result.json'), 'utf8'));
      Object.assign(out, { registered: r.runtime?.registered, frames: r.runtime?.frames, points: r.runtime?.geometryPoints, seconds: r.cost?.wallSeconds });
    } catch { /* still running, or failed */ }
    return out;
  });
}

function sendFile(req, res, file) {
  let stat;
  try { stat = fs.statSync(file); } catch { return json(res, 404, { error: 'not found' }); }
  if (!stat.isFile()) return json(res, 404, { error: 'not found' });
  res.setHeader('content-type', MIME[path.extname(file).toLowerCase()] || 'application/octet-stream');
  res.setHeader('accept-ranges', 'bytes');
  res.setHeader('cache-control', 'no-cache');
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || '');
  if (m && (m[1] || m[2])) {
    const start = m[1] ? Number(m[1]) : Math.max(0, stat.size - Number(m[2]));
    const end = m[1] && m[2] ? Math.min(Number(m[2]), stat.size - 1) : stat.size - 1;
    if (start > end || start >= stat.size) { res.statusCode = 416; res.setHeader('content-range', `bytes */${stat.size}`); return res.end(); }
    res.statusCode = 206;
    res.setHeader('content-range', `bytes ${start}-${end}/${stat.size}`);
    res.setHeader('content-length', end - start + 1);
    return fs.createReadStream(file, { start, end }).pipe(res);
  }
  res.setHeader('content-length', stat.size);
  fs.createReadStream(file).pipe(res);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let data = '';
    req.on('data', (c) => { data += c; if (data.length > 1e5) reject(new Error('body too large')); });
    req.on('end', () => { try { resolve(JSON.parse(data || '{}')); } catch (e) { reject(e); } });
    req.on('error', reject);
  });
}

async function reconstruct(req, res) {
  const body = await readBody(req);
  const name = String(body.name || '');
  const input = String(body.input || '').trim();
  if (!NAME.test(name)) return json(res, 400, { error: 'name: letters, digits, - and _ only' });
  if (!input) return json(res, 400, { error: 'input: a folder of photos, a video file, or a video URL' });
  if (jobs.get(name)?.state === 'running') return json(res, 409, { error: 'that run is already in progress' });
  if (!fs.existsSync(BIN)) return json(res, 500, { error: `engine binary not found at ${BIN}; run "cargo build --release" in the repo root or set SIGHT_BIN` });
  const isUrl = /^https?:\/\//i.test(input);
  let isDir = false;
  if (!isUrl) {
    try { isDir = fs.statSync(input).isDirectory(); } catch { return json(res, 400, { error: `no such file or folder: ${input}` }); }
  }
  const out = path.join(RUNS, name);
  fs.mkdirSync(out, { recursive: true });
  const args = ['auto', isDir ? '--input' : '--video', input, '--out', out, '--pretty'];
  const frames = Number(body.maxFrames);
  if (Number.isInteger(frames) && frames >= 3 && frames <= 2000) args.push('--max-frames', String(frames));
  for (const flag of ['mesh', 'cad', 'tiles']) if (body[flag] === true) args.push(`--${flag}`);
  const job = { state: 'running', log: `sight ${args.join(' ')}\n`, started: Date.now() };
  jobs.set(name, job);
  const child = spawn(BIN, args, { shell: false, windowsHide: true });
  const add = (chunk) => { job.log = (job.log + chunk.toString()).slice(-20000); };
  child.stdout.on('data', add);
  child.stderr.on('data', add);
  child.on('error', (e) => { job.state = 'failed'; add(`\n${e.message}`); });
  child.on('close', (code) => { job.state = code === 0 ? 'done' : 'failed'; add(`\nexit ${code} after ${((Date.now() - job.started) / 1000).toFixed(1)} s`); });
  json(res, 202, { name });
}

function bridge() {
  return {
    name: 'sight-bridge',
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url, 'http://localhost');
        if (!url.pathname.startsWith('/api/')) return next();
        // only this machine may drive the engine or read runs
        const origin = req.headers.origin;
        if (origin && !/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(origin)) return json(res, 403, { error: 'forbidden' });
        try {
          const parts = url.pathname.split('/').slice(2).map(decodeURIComponent);
          if (req.method === 'GET' && parts[0] === 'runs' && parts.length === 1) return json(res, 200, listRuns());
          if (req.method === 'GET' && parts[0] === 'runs' && parts.length >= 3 && NAME.test(parts[1]) && parts.slice(2).every((p) => FILE.test(p) && !p.includes('..'))) {
            return sendFile(req, res, path.join(RUNS, parts[1], ...parts.slice(2)));
          }
          if (req.method === 'GET' && parts[0] === 'jobs' && NAME.test(parts[1] || '')) {
            const job = jobs.get(parts[1]);
            return job ? json(res, 200, { state: job.state, log: job.log }) : json(res, 404, { error: 'no such job' });
          }
          if (req.method === 'POST' && parts[0] === 'reconstruct') return await reconstruct(req, res);
          json(res, 404, { error: 'unknown endpoint' });
        } catch (e) {
          json(res, 500, { error: e.message });
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [bridge()],
  server: { host: '127.0.0.1', port: 5177, strictPort: false },
  optimizeDeps: { exclude: ['replicad-opencascadejs'] },
  build: { target: 'es2022', chunkSizeWarningLimit: 4000 },
});
