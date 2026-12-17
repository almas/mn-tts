// One single-threaded ONNX Runtime session per worker; the engine runs several in parallel
// (multi-threaded WASM would need cross-origin isolation, which a blog page cannot turn on).
import * as ort from "onnxruntime-web/wasm";

let session;
self.onmessage = async ({ data: m }) => {
  try {
    if (m.init) {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmBinary = m.wasm;
      session = await ort.InferenceSession.create(m.model, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      self.postMessage({ id: m.id, ok: true });
      return;
    }
    const n = m.ids.length;
    const out = await session.run({
      input: new ort.Tensor("int64", BigInt64Array.from(m.ids, BigInt), [1, n]),
      input_lengths: new ort.Tensor("int64", BigInt64Array.of(BigInt(n)), [1]),
      scales: new ort.Tensor("float32", Float32Array.from(m.scales), [3]),
      sid: new ort.Tensor("int64", BigInt64Array.of(BigInt(m.sid)), [1]),
    });
    const wav = new Float32Array(out.output.data);
    self.postMessage({ id: m.id, wav }, [wav.buffer]);
  } catch (e) {
    self.postMessage({ id: m.id, error: String(e?.message || e) });
  }
};
