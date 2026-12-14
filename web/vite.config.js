import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

export default defineConfig({
  plugins: [solid()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8710",
      "/examples": "http://127.0.0.1:8710",
    },
  },
  build: { target: "es2020", outDir: "dist", emptyOutDir: true },
});
