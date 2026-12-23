import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import path from "node:path";

// https://vite.dev/config/
//
// Build output goes to site/dist, which wrangler.jsonc serves as the Worker's
// static-assets directory ("assets": { "directory": "./site/dist" }). Changing
// outDir here means changing that block too.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "src"),
    },
  },
});
