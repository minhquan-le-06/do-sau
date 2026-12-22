// Puts the version that needs no server into dist/: the same page, plus the library that runs the model in the browser.
import { cpSync, mkdirSync, rmSync } from "node:fs";

rmSync("dist", { recursive: true, force: true });
cpSync("do_sau/static", "dist", { recursive: true });
mkdirSync("dist/ort");
for (const file of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  cpSync(`node_modules/onnxruntime-web/dist/${file}`, `dist/ort/${file}`);
}
