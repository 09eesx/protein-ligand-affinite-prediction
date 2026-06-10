import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const mime = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.mp4': 'video/mp4',
};

const host = '127.0.0.1';
const basePort = Number.parseInt(process.env.PORT || process.argv[2] || '5500', 10);
const maxPortAttempts = 20;

function normalizeRequestPath(urlPath) {
  if (urlPath === '/' || urlPath === '/index.html') {
    return 'web/index.html';
  }

  if (urlPath === '/web/index.html') {
    return 'web/index.html';
  }

  if (urlPath === '/stypes.css') {
    return 'web/src/styles.css';
  }

  if (urlPath === '/src/app.js') {
    return 'web/src/app.js';
  }

  if (urlPath === '/src/styles.css') {
    return 'web/src/styles.css';
  }

  if (urlPath === '/viewer-studio/molecular') {
    return 'web/public/viewer-studio/molecular.html';
  }

  if (urlPath === '/viewer-studio/model-selector') {
    return 'web/public/viewer-studio/model-selector.html';
  }

  if (urlPath.startsWith('/viewer-studio/')) {
    return `web/public${urlPath}`;
  }

  if (urlPath.startsWith('/metrics/')) {
    return `web/public${urlPath}`;
  }

  if (urlPath.startsWith('/analysis/')) {
    return `web/public${urlPath}`;
  }

  if (urlPath.startsWith('/structures/')) {
    return `datasets/raw/PDBbind_v2020_refined/${urlPath.replace(/^\/structures\//, '')}`;
  }

  return urlPath.replace(/^\//, '');
}

const server = http.createServer((req, res) => {
  const reqPath = decodeURIComponent((req.url || '/').split('?')[0]);
  let filePath = path.resolve(root, normalizeRequestPath(reqPath));

  if (!filePath.startsWith(path.resolve(root))) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  fs.stat(filePath, (err, stat) => {
    if (!err && stat.isDirectory()) {
      filePath = path.join(filePath, 'index.html');
    }

    fs.readFile(filePath, (readError, data) => {
      if (readError) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end(`Not Found: ${reqPath}`);
        return;
      }

      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, { 'Content-Type': mime[ext] || 'application/octet-stream' });
      res.end(data);
    });
  });
});

function startServer(port, attempt = 0) {
  server.listen(port, host, () => {
    console.log(`NEO-DOCK web server listening on http://${host}:${port}`);
  });

  server.once('error', (error) => {
    if (error.code === 'EADDRINUSE' && attempt < maxPortAttempts) {
      const nextPort = port + 1;
      console.warn(`Port ${port} is already in use. Retrying on ${nextPort}...`);
      setImmediate(() => startServer(nextPort, attempt + 1));
      return;
    }

    throw error;
  });
}

startServer(basePort);
