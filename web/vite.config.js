import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";

const repoRoot = path.resolve(__dirname, "..");
const structuresRoot = path.resolve(
  repoRoot,
  "datasets",
  "raw",
  "PDBbind_v2020_refined",
);

function structuresRoutePlugin() {
  const serveStructures = (req, res, next) => {
    const reqUrl = req.url ? req.url.split("?")[0] : "/";
    if (!reqUrl.startsWith("/structures/")) {
      next();
      return;
    }

    const relativePath = decodeURIComponent(
      reqUrl.replace(/^\/structures\//, ""),
    );
    const targetPath = path.resolve(structuresRoot, relativePath);
    if (!targetPath.startsWith(structuresRoot)) {
      res.statusCode = 403;
      res.end("Forbidden");
      return;
    }

    fs.readFile(targetPath, (error, data) => {
      if (error) {
        res.statusCode = 404;
        res.end(`Not Found: ${reqUrl}`);
        return;
      }

      const ext = path.extname(targetPath).toLowerCase();
      const mime =
        ext === ".pdb" ? "chemical/x-pdb" :
        ext === ".sdf" ? "chemical/x-mdl-sdfile" :
        ext === ".mol2" ? "chemical/x-mol2" :
        "application/octet-stream";

      res.setHeader("Content-Type", mime);
      res.end(data);
    });
  };

  return {
    name: "neo-dock-structures-route",
    configureServer(server) {
      server.middlewares.use(serveStructures);
    },
    configurePreviewServer(server) {
      server.middlewares.use(serveStructures);
    },
  };
}

export default defineConfig({
  root: "web",
  plugins: [structuresRoutePlugin()],
  server: {
    host: "127.0.0.1",
    port: 4173,
  },
  build: {
    outDir: "../dist",
    emptyOutDir: true,
  },
});
