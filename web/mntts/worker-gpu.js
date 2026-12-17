// The WebGPU worker: one ONNX Runtime session on the GPU (fp32 compute, weights stored as fp16).
// Same messages as worker.js. Runs go one at a time: a GPU session is not shared between runs.
import * as ort from "onnxruntime-web/webgpu";

let session, queue = Promise.resolve();
self.onmessage = ({ data: m }) => { queue = queue.then(() => handle(m)); };
async function handle(m) {
  try {
    if (m.init) {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmBinary = m.wasm;
      session = await ort.InferenceSession.create(m.model, { executionProviders: ["webgpu"], graphOptimizationLevel: "all" });
      self.postMessage({ id: m.id, ok: true });
      return;
    }
    const n = m.ids.length, t = performance.now();
    const out = await session.run({
      input: new ort.Tensor("int64", BigInt64Array.from(m.ids, BigInt), [1, n]),
      input_lengths: new ort.Tensor("int64", BigInt64Array.of(BigInt(n)), [1]),
      scales: new ort.Tensor("float32", Float32Array.from(m.scales), [3]),
      sid: new ort.Tensor("int64", BigInt64Array.of(BigInt(m.sid)), [1]),
    });
    const wav = new Float32Array(out.output.data);
    self.postMessage({ id: m.id, wav, ms: performance.now() - t }, [wav.buffer]); // ms: run time, without the queue
  } catch (e) {
    self.postMessage({ id: m.id, error: String(e?.message || e) });
  }
}
