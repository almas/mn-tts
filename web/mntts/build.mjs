// Builds dist/ for the recorder's /tts/ (REC_TTS_DIR):
//   mntts.js            loader (served no-cache): export * from "./e/mntts-<hash>.js"
//   e/mntts-<hash>.js   engine + text normalizer + worker (immutable)
//   v1/                 model.int8.onnx, tokens.json, en_mn.json, ort/*.wasm (immutable; new model = v2/)
//   v1/mntts.js         same loader, for pages built before the loader existed
// Model files come from tts/export_onnx.py (MODEL_DIR, default ../../models/tts-web).
import { build } from "esbuild";
import { cpSync, mkdirSync as mkdir, mkdirSync, readFileSync, rmSync, statSync, writeFileSync, existsSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { createHash } from "node:crypto";

const model = process.env.MODEL_DIR || "../../models/tts-web";
const ver = "v1";
rmSync("dist", { recursive: true, force: true });
mkdirSync(`dist/${ver}/ort`, { recursive: true }); mkdirSync("dist/e", { recursive: true });
const target = ["es2022", "safari15.4", "chrome100"];
const sizes = { model: statSync(`${model}/model.int8.onnx`).size, wasm: statSync("node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm").size };
const worker = await build({ entryPoints: ["worker.js"], bundle: true, minify: true, format: "esm", target, write: false, logLevel: "warning" });
const eng = await build({ define: { __SIZES__: JSON.stringify(sizes), __WORKER_SRC__: JSON.stringify(worker.outputFiles[0].text) },
  entryPoints: ["engine.js"], bundle: true, minify: true, format: "esm", target, write: false, legalComments: "eof", logLevel: "warning" });
const code = eng.outputFiles[0].contents, name = `mntts-${createHash("sha256").update(code).digest("hex").slice(0, 10)}.js`;
const gz = (f) => writeFileSync(f + ".gz", gzipSync(readFileSync(f), { level: 9 }));
writeFileSync(`dist/e/${name}`, code); gz(`dist/e/${name}`);
writeFileSync("dist/mntts.js", `export * from "./e/${name}";\n`);
writeFileSync(`dist/${ver}/mntts.js`, `export * from "../e/${name}";\n`);
cpSync("node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm", `dist/${ver}/ort/ort-wasm-simd-threaded.wasm`); gz(`dist/${ver}/ort/ort-wasm-simd-threaded.wasm`);
for (const f of ["model.int8.onnx", "tokens.json", "en_mn.json"]) {
  if (!existsSync(`${model}/${f}`)) throw new Error(`missing ${model}/${f}: run tts/export_onnx.py first`);
  cpSync(`${model}/${f}`, `dist/${ver}/${f}`);
  if (f.endsWith(".json")) gz(`dist/${ver}/${f}`);
}
cpSync("demo.html", "dist/demo.html");
// device speed test (CPU vs WebGPU), not used by the engine: gputest/index.html
mkdir("dist/gputest", { recursive: true });
for (const f of ["gputest/index.html", "mn-text.js"]) cpSync(f, "dist/gputest/" + f.split("/").pop());
for (const f of ["ort.webgpu.bundle.min.mjs", "ort-wasm-simd-threaded.asyncify.wasm"]) { cpSync("node_modules/onnxruntime-web/dist/" + f, "dist/gputest/" + f); gz("dist/gputest/" + f); }
console.log(name, code.length, "bytes");
