// Builds dist/: mntts.js (engine + text normalizer + onnxruntime-web), ort/ (WASM runtime),
// and copies the model files exported by tts/export_onnx.py (MODEL_DIR, default ../../models/tts-web).
import { build } from "esbuild";
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync, existsSync } from "node:fs";
import { gzipSync } from "node:zlib";

const model = process.env.MODEL_DIR || "../../models/tts-web";
rmSync("dist", { recursive: true, force: true });
mkdirSync("dist/ort", { recursive: true });
import { statSync } from "node:fs";
const sizes = { model: statSync(`${model}/model.int8.onnx`).size, wasm: statSync("node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm").size };
const worker = await build({ entryPoints: ["worker.js"], bundle: true, minify: true, format: "esm", target: ["es2022", "safari15.4", "chrome100"], write: false, logLevel: "warning" });
await build({ define: { __SIZES__: JSON.stringify(sizes), __WORKER_SRC__: JSON.stringify(worker.outputFiles[0].text) }, entryPoints: ["engine.js"], bundle: true, minify: true, format: "esm", target: ["es2022", "safari15.4", "chrome100"],
  outfile: "dist/mntts.js", legalComments: "eof", logLevel: "warning" });
const ort = "node_modules/onnxruntime-web/dist/";
for (const f of ["ort-wasm-simd-threaded.wasm"]) cpSync(ort + f, "dist/ort/" + f);
for (const f of ["model.int8.onnx", "tokens.json", "en_mn.json"]) {
  if (!existsSync(`${model}/${f}`)) throw new Error(`missing ${model}/${f}: run tts/export_onnx.py first`);
  cpSync(`${model}/${f}`, "dist/" + f);
}
cpSync("demo.html", "dist/demo.html");
// precompressed copies for text-like files (the server sends them with Content-Encoding: gzip)
for (const f of ["mntts.js", "tokens.json", "en_mn.json", "ort/ort-wasm-simd-threaded.wasm"])
  writeFileSync(`dist/${f}.gz`, gzipSync(readFileSync(`dist/${f}`), { level: 9 }));
for (const f of readdirSync("dist", { recursive: true })) console.log(f);
