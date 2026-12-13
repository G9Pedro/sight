#!/usr/bin/env node
// Static file server with HTTP Range support, for trying tile sets locally. No dependencies.
//
//   node web/serve.mjs [--port 8080] [--data <dir>] [--latency <ms>] [--no-range]
//
// Serves this folder at / and --data (default: the current directory) at /data/, so
//   node web/serve.mjs --data C:\scans
//   http://localhost:8080/tiles-demo.html?tiles=/data/corfe/tiles/tileset.json
// --latency delays every /data/ response, to see loading as it is over a network.
// --no-range ignores Range headers, to see how the renderer copes with a server that does.

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf('--' + name);
  return i >= 0 && args[i + 1] !== undefined ? args[i + 1] : fallback;
};
const port = Number(flag('port', 8080));
const latency = Number(flag('latency', 0));
const noRange = args.includes('--no-range');
const webRoot = path.dirname(fileURLToPath(import.meta.url));
const dataRoot = path.resolve(flag('data', process.cwd()));

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.json': 'application/json', '.css': 'text/css', '.png': 'image/png', '.jpg': 'image/jpeg', '.bin': 'application/octet-stream', '.ply': 'application/octet-stream' };

function resolve(urlPath) {
  const clean = decodeURIComponent(urlPath.split('?')[0]);
  const [root, rel] = clean.startsWith('/data/') ? [dataRoot, clean.slice(6)] : [webRoot, clean === '/' ? 'tiles-demo.html' : clean.slice(1)];
  const file = path.resolve(root, rel);
  return file === root || file.startsWith(root + path.sep) ? file : null;
}

const server = http.createServer((req, res) => {
  const file = resolve(req.url);
  const headers = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range', 'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges', 'Cache-Control': 'no-cache' };
  if (req.method === 'OPTIONS') return res.writeHead(204, headers).end();
  let stat;
  try {
    stat = file && fs.statSync(file);
  } catch {}
  if (!stat || !stat.isFile()) return res.writeHead(404, headers).end('not found');
  headers['Content-Type'] = TYPES[path.extname(file).toLowerCase()] || 'application/octet-stream';
  headers['Accept-Ranges'] = noRange ? 'none' : 'bytes';
  let start = 0;
  let end = stat.size - 1;
  let status = 200;
  const m = !noRange && /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || '');
  if (m && (m[1] || m[2])) {
    if (m[1]) {
      start = Number(m[1]);
      if (m[2]) end = Math.min(Number(m[2]), end);
    } else {
      start = Math.max(stat.size - Number(m[2]), 0);
    }
    if (start > end || start >= stat.size) return res.writeHead(416, { ...headers, 'Content-Range': `bytes */${stat.size}` }).end();
    status = 206;
    headers['Content-Range'] = `bytes ${start}-${end}/${stat.size}`;
  }
  headers['Content-Length'] = stat.size === 0 ? 0 : end - start + 1;
  const send = () => {
    res.writeHead(status, headers);
    if (req.method === 'HEAD' || stat.size === 0) return res.end();
    fs.createReadStream(file, { start, end }).on('error', () => res.destroy()).pipe(res);
  };
  if (latency > 0 && req.url.startsWith('/data/')) setTimeout(send, latency);
  else send();
});

server.listen(port, () => {
  console.log(`sight tiles server: http://localhost:${port}/tiles-demo.html?tiles=/data/<path to>/tileset.json`);
  console.log(`  /       ${webRoot}`);
  console.log(`  /data/  ${dataRoot}${latency ? `  (+${latency} ms per response)` : ''}${noRange ? '  (Range ignored)' : ''}`);
});
