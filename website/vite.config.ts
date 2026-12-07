import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, 'src/data');

function staticDataPlugin(): Plugin {
  return {
    name: 'tinyarch-lab-static-data',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const cleanUrl = (req.url || '').split('?')[0];
        if (!cleanUrl.startsWith('/data/') || !cleanUrl.endsWith('.json')) {
          return next();
        }
        const filename = path.basename(cleanUrl);
        if (filename === 'benchmark_data.json') {
          return next();
        }
        const filePath = path.join(DATA_DIR, filename);
        if (!fs.existsSync(filePath)) {
          return next();
        }
        res.setHeader('Content-Type', 'application/json; charset=utf-8');
        res.setHeader('Cache-Control', 'no-cache');
        fs.createReadStream(filePath).pipe(res);
      });
    },
    generateBundle() {
      if (!fs.existsSync(DATA_DIR)) return;
      for (const entry of fs.readdirSync(DATA_DIR)) {
        if (!entry.endsWith('.json')) continue;
        // Skip unsplit legacy bundle when serving/building Observatory V2 split payloads
        if (entry === 'benchmark_data.json') continue;
        const fullPath = path.join(DATA_DIR, entry);
        this.emitFile({
          type: 'asset',
          fileName: `data/${entry}`,
          source: fs.readFileSync(fullPath, 'utf-8'),
        });
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), staticDataPlugin()],
  base: './',
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    chunkSizeWarningLimit: 600,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules')) {
            return 'vendor';
          }
          return undefined;
        },
      },
    },
  },
});
