import { defineConfig, type Plugin } from "vite";
import { fileURLToPath } from "node:url";
import { createReadStream, readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

const modelsDir = fileURLToPath(new URL("../models", import.meta.url));

/** Serve ../models at /models/ in dev and emit it as models/* in the build (one copy, no duplication in git). */
function models(): Plugin {
  return {
    name: "piano-listener-models",
    configureServer(server) {
      server.middlewares.use("/models", (req, res, next) => {
        const name = decodeURIComponent((req.url ?? "/").split("?")[0]).replace(/^\/+/, "");
        const path = join(modelsDir, name);
        if (!name || name.includes("..") || !statSync(path, { throwIfNoEntry: false })?.isFile()) return next();
        res.setHeader("Content-Length", statSync(path).size);
        res.setHeader("Content-Type", "application/octet-stream");
        createReadStream(path).pipe(res);
      });
    },
    generateBundle() {
      for (const name of readdirSync(modelsDir)) {
        this.emitFile({ type: "asset", fileName: `models/${name}`, source: readFileSync(join(modelsDir, name)) });
      }
    },
  };
}

// Dev/preview servers send the cross-origin isolation headers directly; on GitHub Pages,
// public/coi-serviceworker.js adds them (Pages cannot set response headers).
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  root: fileURLToPath(new URL(".", import.meta.url)),
  base: "./", // works under https://<user>.github.io/<repo>/
  plugins: [models()],
  resolve: {
    // The site only uses the WASM execution provider: the wasm-only build is a 14.8 MB binary
    // instead of 29.5 MB for the default build that also carries WebGPU (JSEP).
    alias: [{ find: /^onnxruntime-web$/, replacement: "onnxruntime-web/wasm" }],
  },
  server: { headers: isolation },
  preview: { headers: isolation },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  worker: { format: "es" },
  build: {
    outDir: fileURLToPath(new URL("../site-dist", import.meta.url)),
    emptyOutDir: true,
    target: "es2022",
  },
});
