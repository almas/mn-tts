// Mongolian text-to-speech in the browser: VITS (ONNX, onnxruntime-web WASM) + text normalization.
// Everything runs on the visitor's device; the text never leaves it. The model (~40 MB) is downloaded
// on first use, with a progress popup, and kept in Cache Storage.
//
//   const tts = await import("https://www.blogmn.net/voice/tts/mntts.js");  // a tiny loader, never cached long
//   tts.toggle(button, () => text, { url, onAudio });  // play / pause; see toggle()
//
// Weights: Apache-2.0 (fine-tune of Bokhbat/mongolian-vits-tts on Common Voice, CC0). Code: MIT.
import { normalize, shortSentences, splitSentences, toIds } from "./mn-text.js";

// this file is served as e/mntts-<hash>.js; the model files stay in v1/ across engine updates
const BASE = new URL("../v1/", import.meta.url).href;
const MODEL = BASE + "model.int8.onnx", META = BASE + "tokens.json", LEX = BASE + "en_mn.json";
const CACHE = "mntts-v1";
const WASM = BASE + "ort/ort-wasm-simd-threaded.wasm";
// The GPU path (WebGPU): fp32 compute, weights stored as fp16 (int8 is slow on GPUs). On a phone GPU it
// was 3x faster than all CPU workers together (RTF 0.6 against 1.7).
const GPU_MODEL = BASE + "model.f16w.onnx", GPU_WASM = BASE + "ort/ort-wasm-simd-threaded.asyncify.wasm";
const GPU_WORKER = new URL(typeof __GPU_WORKER__ === "string" ? __GPU_WORKER__ : "gpuworker.js", import.meta.url).href;
// true (uncompressed) sizes, written by build.mjs: progress must not trust Content-Length of gzip responses
// and transfer sizes (net*: the .wasm comes gzipped, so the popup shows what really goes over the network)
const SIZES = typeof __SIZES__ === "object" ? __SIZES__ : { model: 40071592, wasm: 14848852, gpuModel: 61366492, gpuWasm: 28747738, netWasm: 3792479, gpuNetWasm: 7101248 };
const GPU_KEY = "mntts-gpu-v1"; // "no": WebGPU failed or was slow here, use the CPU

// Parallel synthesis: phones get 2 workers, computers 3 (each holds its own copy of the model).
const MOBILE = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && screen.width < 900);
const IOS = /iPhone|iPad|iPod/i.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
const WORKERS = Math.max(1, Math.min(MOBILE ? 2 : 3, Math.floor((navigator.hardwareConcurrency || 2) / 2)));

// ---------- downloads (Cache Storage, with progress) ----------
async function cached(url) {
  try { const c = await caches.open(CACHE); return await c.match(url); } catch { return undefined; }
}
async function fetchCached(url, onProgress) {
  const hit = await cached(url);
  if (hit) { onProgress?.(Infinity, Infinity); return hit.arrayBuffer(); } // already here: all of it
  const r = await fetch(url, { mode: "cors" });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const total = +r.headers.get("content-length") || 0, parts = [];
  let got = 0;
  const reader = r.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onProgress?.(got, total || got);
  }
  const buf = await new Blob(parts).arrayBuffer();
  try {
    const c = await caches.open(CACHE);
    await c.put(url, new Response(buf, { headers: { "content-type": r.headers.get("content-type") || "application/octet-stream" } }));
  } catch { /* private mode or quota: works, just not kept */ }
  return buf;
}
// Which way this device makes speech: the GPU when it has WebGPU (and it worked before), else CPU workers.
let picking = null;
function pick() {
  picking ??= (async () => {
    let gpu = false;
    try {
      gpu = localStorage.getItem(GPU_KEY) !== "no" && !!navigator.gpu && !!(await navigator.gpu.requestAdapter());
    } catch { gpu = false; }
    return gpu ? { gpu, model: GPU_MODEL, wasm: GPU_WASM, sizes: { model: SIZES.gpuModel, wasm: SIZES.gpuWasm }, net: { model: SIZES.gpuModel, wasm: SIZES.gpuNetWasm } }
               : { gpu, model: MODEL, wasm: WASM, sizes: { model: SIZES.model, wasm: SIZES.wasm }, net: { model: SIZES.model, wasm: SIZES.netWasm } };
  })();
  return picking;
}
function gpuFailed(why) {
  console.warn("mntts: WebGPU off for this browser:", why);
  try { localStorage.setItem(GPU_KEY, "no"); } catch {}
}
export async function isDownloaded() { const b = await pick(); return !!(await cached(b.model)) && !!(await cached(b.wasm)); }
async function downloadMB() { const b = await pick(); return Math.round((b.net.model + b.net.wasm) / 1e6); }

// ---------- model ----------
let loading = null, lexLoading = null;
function load(onProgress) {
  loading ??= (async () => {
    const b = await pick();
    // progress in transfer bytes: each file's share done (counted unpacked) times its transfer size
    const got = { model: 0, wasm: 0 }, total = b.net.model + b.net.wasm;
    const prog = k => (g) => { got[k] = Math.min(1, g / b.sizes[k]) * b.net[k]; onProgress?.(got.model + got.wasm, total); };
    const [meta, model, wasm] = await Promise.all([
      fetchCached(META).then(b => JSON.parse(new TextDecoder().decode(b))),
      fetchCached(b.model, prog("model")),
      fetchCached(b.wasm, prog("wasm")),
    ]);
    if (b.gpu) {
      try {
        const src = await (await fetch(GPU_WORKER, { mode: "cors" })).text();
        const w = new Pool(URL.createObjectURL(new Blob([src], { type: "text/javascript" })));
        w.gpu = true;
        await w.call({ init: true, model, wasm });
        return { meta, pool: [w] };
      } catch (e) {
        gpuFailed(e?.message || e); picking = null; loading = null;
        return load(onProgress); // the CPU files next
      }
    }
    // the worker code is bundled into this file (a worker must be same-origin; a blob URL is)
    const url = URL.createObjectURL(new Blob([__WORKER_SRC__], { type: "text/javascript" }));
    const pool = [];
    for (let i = 0; i < WORKERS; i++) pool.push(new Pool(url));
    // Start reading as soon as the first worker is ready; the others join when they are (they are a
    // bonus: memory may run out on small phones, then they are dropped).
    const ready = [];
    await new Promise((resolve, reject) => {
      let left = pool.length;
      for (const w of pool) w.call({ init: true, model, wasm }).then(
        () => { ready.push(w); resolve(); },
        (e) => { w.kill(); if (--left === 0 && !ready.length) reject(e); });
    });
    return { meta, pool: ready };
  })();
  loading.catch(() => { loading = null; });
  return loading;
}
function lexicon() {
  lexLoading ??= fetchCached(LEX).then(b => JSON.parse(new TextDecoder().decode(b))).catch(() => (lexLoading = null, null));
  return lexLoading;
}

class Pool {
  constructor(url) { this.w = new Worker(url, { type: "module" }); this.n = 0; this.wait = new Map(); this.busy = 0;
    this.w.onmessage = ({ data }) => { const p = this.wait.get(data.id); this.wait.delete(data.id); this.busy--;
      if (data.ms && data.wav) { this.lat = (this.lat || 0) + data.ms / 1000; this.aud = (this.aud || 0) + data.wav.length / 22050; }
      data.error ? p.reject(new Error(data.error)) : p.resolve(data.wav); };
    this.w.onerror = (e) => { for (const p of this.wait.values()) p.reject(new Error(e.message || "worker")); this.wait.clear(); }; }
  call(msg) { const id = ++this.n; this.busy++;
    return new Promise((resolve, reject) => { this.wait.set(id, { resolve, reject }); this.w.postMessage({ ...msg, id }); }); }
  kill() { this.w.terminate(); }
}
// Letters per second of sound (pauses left out), at PACE. The model's usual band; outside it a sentence is remade.
const RATE_LO = 11, RATE_HI = 17, RATE_TO_LO = 12, RATE_TO_HI = 15.5;
function lettersPerSec(wav, sr, letters) {
  const f = Math.round(sr * 0.02), n = Math.floor(wav.length / f), e = new Float32Array(n);
  let max = 0;
  for (let i = 0; i < n; i++) { let q = 0; for (let j = i * f; j < (i + 1) * f; j++) q += wav[j] * wav[j]; e[i] = Math.sqrt(q / f); if (e[i] > max) max = e[i]; }
  let v = 0; for (let i = 0; i < n; i++) if (e[i] > max * 0.018) v++;
  return v ? letters / (v * 0.02) : 0;
}
// Hand a sentence to the least busy worker.
async function synth(sentence, { speaker, speed = 1 } = {}) {
  const { meta, pool } = await load();
  const ids = toIds(sentence, meta);
  if (ids.length < 3) return new Float32Array(0);
  const sid = meta.speakers[speaker] ?? meta.speakers[meta.default_speaker];
  // noiseW (random tempo) would be drawn anew for each sentence: at the model's 0.3 the same sentence varied by
  // up to 25%. Without it a sentence is always read alike, and tempoFix below can correct it exactly.
  const [noise] = meta.scales, noiseW = Math.min(meta.scales[2], NOISE_W);
  const w = pool.reduce((a, b) => (b.busy < a.busy ? b : a));
  const slow = +(globalThis.localStorage?.getItem("mntts-slow") || 0), t0 = performance.now(); // testing: act like a slower device
  let k = 1, out = await w.call({ ids, sid, scales: [noise, 1 / (speed * PACE), noiseW] });
  // The model reads some sentences up to twice as fast (or much slower) as the rest: heard as sudden jumps in
  // speed. Such a sentence is made again at a tempo that brings it into the band (recorder/tts_cpu.py alike).
  const letters = (sentence.match(/\p{L}/gu) || []).length, sr = meta.sample_rate;
  for (let t = 0; t < 2 && letters >= 8; t++) { // the tempo does not follow the length scale exactly: a 2nd try
    const r = lettersPerSec(out, sr, letters);
    if (!r || (r >= RATE_LO && r <= RATE_HI)) break;
    const k2 = Math.min(2.5, Math.max(0.75, k * r / (r > RATE_HI ? RATE_TO_HI : RATE_TO_LO)));
    if (Math.abs(k2 - k) < 0.03) break;
    k = k2; out = await w.call({ ids, sid, scales: [noise, k / (speed * PACE), noiseW] });
  }
  if (slow > 1) await new Promise(r => setTimeout(r, (performance.now() - t0) * (slow - 1)));
  // a weak GPU can be slower than the CPU workers: then this browser uses the CPU next time
  if (w.gpu && w.aud > 20 && w.lat / w.aud > 1.4 && !w.judged) { w.judged = true; gpuFailed(`slow: RTF ${(w.lat / w.aud).toFixed(2)}`); }
  return out;
}

/** Text as it will be read: no code, formulas or traditional script; paragraphs become breaks. */
export function textOf(el) {
  const c = el.cloneNode(true);
  c.querySelectorAll("pre, code, script, style, .katex, .mongol, figure img, [aria-hidden=true], .no-tts").forEach(n => n.remove());
  c.querySelectorAll("p, li, h1, h2, h3, h4, h5, h6, blockquote, div, br, tr").forEach(n => n.append("\n"));
  return c.textContent.replace(/[᠀-᢯ ]+/g, " ").replace(/[ \t]+/g, " ").replace(/\n\s*\n+/g, "\n").trim();
}

// ---------- text → pieces ----------
async function pieces(text) {
  const lex = /[A-Za-z]/.test(text) ? await lexicon() : null;
  // long lines are cut first: the model squeezes a sentence much longer than ~220 letters and the sound is rushed
  return splitSentences(shortSentences(normalize(text, lex), 220)); // whole sentences: no pause inside one
}
const GAP = 0.25; // seconds between pieces
function leveled(wav) { // the model's loudness varies: bring each piece to the same peak
  let peak = 0; for (const v of wav) peak = Math.max(peak, Math.abs(v));
  const g = peak > 0 ? 0.9 / peak : 1, out = new Float32Array(wav.length);
  for (let i = 0; i < wav.length; i++) out[i] = wav[i] * g;
  return out;
}
// Pieces wait as 16-bit samples: half the memory of float (a long post is many minutes of audio)
const toI16 = (f) => { const o = new Int16Array(f.length); for (let i = 0; i < f.length; i++) o[i] = Math.max(-1, Math.min(1, f[i])) * 32767; return o; };
const toF32 = (a) => { const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] / 32767; return o; };
// How far synthesis may run ahead of what is heard, once playing: making the whole post at full speed
// heated phones until they stopped, blanked the screen or closed the browser.
const LEAD = 60;
function wavBlob(chunks, sr) { // 16-bit mono PCM
  const gap = Math.round(sr * GAP), n = chunks.reduce((s, c) => s + c.length + gap, 0);
  const buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, n * 2, true);
  let o = 44;
  for (const c of chunks) {
    if (c instanceof Int16Array) { new Int16Array(buf, o, c.length).set(c); o += c.length * 2; }
    else for (const x of c) { v.setInt16(o, Math.max(-1, Math.min(1, x)) * 32767, true); o += 2; }
    o += gap * 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

/** The whole text as one WAV (all workers in parallel). onProgress(done, total) per piece. */
export async function render(text, { onProgress, ...opts } = {}) {
  const { meta } = await load();
  const parts = await pieces(text);
  let done = 0;
  onProgress?.(0, parts.length);
  const wavs = await Promise.all(parts.map(s => synth(s, opts).then(w => { onProgress?.(++done, parts.length); return w; })));
  return wavBlob(wavs.filter(w => w.length).map(leveled), meta.sample_rate);
}

// ---------- reading speed (kept per browser) ----------
// The model speaks fast; readers liked 0.75 of it best, so that is the normal pace (1×). The voice is made at
// this pace (natural pitch). Changing it changes the recordings: keep the blog's ttsVoice in step (tts.go).
const PACE = 0.75, NOISE_W = 0;
const RATES = [0.75, 0.85, 1, 1.15, 1.3];
function rate() { const r = +(localStorage.getItem("mntts-rate2") || 1); return RATES.includes(r) ? r : 1; }

// ---------- players ----------
/** Reads while it synthesizes (fast devices). Keeps the pieces, so the whole recording can be saved. */
/** For tests: the last reading's wait before it started and its stops (count, seconds). */
export const stats = { wait: 0, stalls: 0, stalled: 0 };
class StreamPlayer {
  constructor(text, opts, onState) {
    this.opts = opts; this.onState = onState; this.state = "loading";
    this.ctx = new (self.AudioContext || self.webkitAudioContext)(); // made inside the click: phones allow its sound
    this.text = text; this.sources = [];
    // Android stops Web Audio when the screen locks, but not an <audio> element: so the sound goes through
    // one (and the phone shows its lock-screen controls). iOS keeps Web Audio going and plays such a stream
    // badly, so there it goes straight out.
    this.out = this.ctx.destination;
    if (!IOS && this.ctx.createMediaStreamDestination) {
      try {
        this.dest = this.ctx.createMediaStreamDestination();
        this.el = new Audio(); this.el.srcObject = this.dest.stream;
        this.elOk = Promise.race([this.el.play().then(() => true, () => false), new Promise(r => setTimeout(() => r(false), 1500))]);
      } catch { this.dest = null; }
    }
  }
  /**
   * Plays while it synthesizes. Synthesis runs ahead on its own, so the whole recording is finished (and can be
   * stored) even when the reader stops early. On a device slower than speech, playback waits until enough is
   * ready that it will never catch up with the synthesis; onWait(fraction) reports that wait (for a popup).
   */
  async start() {
    this.sents = await pieces(this.text);
    const { meta, pool } = await load();
    if (this.dest && (await this.elOk)) this.out = this.dest; else this.el = null;
    this.sr = meta.sample_rate; Object.assign(stats, { wait: 0, stalls: 0, stalled: 0 });
    const ready = [], waiters = [], n = this.sents.length;
    const wake = () => waiters.splice(0).forEach(f => f());
    const next = () => new Promise(r => waiters.push(r));
    let doneChars = 0, doneSec = 0, lat = 0, aud = 0, first = null; const t0 = performance.now();
    const synthAll = (async () => {
      const ahead = pool.length + 1, jobs = [];
      const job = i => (jobs[i] ??= (async () => { // each piece's own time: the speed of one worker
        const t = performance.now(), w = await synth(this.sents[i], this.opts);
        lat += (performance.now() - t) / 1000; aud += w.length / this.sr; return w;
      })());
      const missing = (from) => { for (let k = from; k < n; k++) if (!(k in ready)) return k; return -1; };
      for (;;) {
        // stopped: stop working (the recording is stored only when one is read to the end)
        if (this.state === "stopped") return false;
        let i = missing(this.started ? this.next : 0);
        if (i < 0) i = missing(0); // pieces skipped by a seek forward
        if (i < 0) break;
        // playing (or paused): stay at most LEAD seconds ahead of the listener
        if (this.started && i >= this.next && this.lead(ready, i) > LEAD) { await this.tick(3000); continue; }
        for (let j = i, c = 0; j < n && c < ahead; j++) if (!(j in ready)) { job(j); c++; }
        const raw = await jobs[i]; jobs[i] = null;
        ready[i] = raw.length ? toI16(leveled(raw)) : null;
        doneChars += this.sents[i].length; doneSec += raw.length / this.sr + GAP; stats.made = doneSec;
        wake();
      }
      return true;
    })();
    synthAll.then(() => { stats.real = doneSec / ((performance.now() - t0) / 1000); });
    synthAll.then(ok => { if (ok) this.opts.onAudio?.(wavBlob(ready.filter(Boolean), this.sr)); }, e => { this.err = e; }).finally(wake);
    this.ready = ready; this.wake = wake;
    const total = this.sents.reduce((s, x) => s + x.length, 0);
    // wait until playing cannot overtake synthesis: buffered >= rest * (1/speed - 1), with a margin
    for (;;) {
      if (this.state === "stopped") return;
      if (this.err) throw this.err;
      if (ready.length >= n) break;
      if (doneSec > 0) {
        const now = performance.now(), wall = (now - t0) / 1000;
        first ??= { t: now, sec: doneSec };
        // seconds of speech made per second. One GPU worker: what it made since the first sentence (that one
        // includes warming up; a sentence's own time would include its wait in the queue, about halving it).
        // CPU workers: all together (they never share perfectly), with room for phones slowing when warm.
        const since = (now - first.t) / 1000;
        const g = pool.length === 1
          ? (since >= 1.5 ? ((doneSec - first.sec) / since) * 0.85 : 0)
          : Math.max(doneSec / wall, (aud / lat) * pool.length * 0.8) * 0.68;
        const rest = (total - doneChars) * (doneSec / doneChars);
        const need = Math.min(rest * Math.max(0, 1 / g - 1) + 3, doneSec + rest); stats.g = g;
        if (doneSec >= need) break;
        if (wall > 2.5) this.onWait?.(doneSec / need);
      }
      await Promise.race([next(), new Promise(r => setTimeout(r, 1000))]); // also re-check each second
    }
    this.onWait?.(1);
    stats.wait = (performance.now() - t0) / 1000;
    this.when = this.ctx.currentTime + 0.05;
    this.started = true; this.next = 0; this.seeks = 0;
    this.set("playing");
    for (;;) {
      if (this.state === "stopped") return;
      const i = this.next, seeks = this.seeks;
      if (i >= n) { // all queued: done when heard, unless a seek moves back
        if (this.when - this.ctx.currentTime <= 0) break;
        await Promise.race([next(), new Promise(r => setTimeout(r, 200))]); continue;
      }
      if (!(i in ready)) { if (this.err) throw this.err; this.waiting = true; await next(); continue; } // after a seek forward
      this.next = i + 1; this.waiting = false;
      const wav = ready[i];
      if (!wav) continue;
      const buf = this.ctx.createBuffer(1, wav.length, this.sr); buf.getChannelData(0).set(toF32(wav));
      const src = this.ctx.createBufferSource(); src.buffer = buf; src.connect(this.out);
      const r = rate(); src.playbackRate.value = r;
      const late = this.ctx.currentTime + 0.02 - this.when; // > 0: the reading stopped and waited
      if (late > 0 && i > 0 && !this.jumped) { stats.stalls++; stats.stalled += late; }
      this.jumped = false;
      this.when = Math.max(this.when, this.ctx.currentTime + 0.02);
      Object.assign(src, { k: i, at: this.when, r });
      src.start(this.when); this.when += (buf.duration + GAP) / r;
      this.sources = this.sources.filter(x => x.ended !== true).concat(src); src.onended = () => { src.ended = true; this.wakeTick?.(); };
      // Queue only a little while the page is visible, so a new speed is heard soon. With the screen off,
      // timers barely run: then queue all that is ready, so the reading does not stop.
      while (this.state !== "stopped" && this.seeks === seeks && !document.hidden && this.when - this.ctx.currentTime > 3) await new Promise(r => setTimeout(r, 200));
    }
    if (this.state !== "stopped") this.stop();
  }
  // seconds of the recording: the pieces made, and a guess for the others (letters as in those made)
  len(k) {
    const w = this.ready?.[k];
    if (w !== undefined) return w ? w.length / this.sr + GAP : 0;
    let sec = 0, ch = 0;
    this.ready?.forEach((x, j) => { if (x !== undefined) { sec += x ? x.length / this.sr + GAP : 0; ch += this.sents[j].length; } });
    return this.sents[k].length * (ch ? sec / ch : 1 / 13);
  }
  progress() {
    if (!this.sents) return { pos: 0, dur: 1, approx: true };
    let dur = 0, approx = false; const starts = [];
    for (let k = 0; k < this.sents.length; k++) { starts.push(dur); dur += this.len(k); if (!(k in (this.ready || []))) approx = true; }
    const now = this.ctx.currentTime;
    const src = this.sources.filter(x => !x.ended && x.at <= now).pop(); // the piece being heard
    const pos = src ? starts[src.k] + (now - src.at) * src.r : starts[Math.min(this.next, starts.length - 1)] || 0;
    return { pos: Math.min(pos, dur), dur, approx, starts };
  }
  seek(dt) { this.seekTo(this.progress().pos + dt); }
  // to the sentence at t seconds: what is queued is dropped; a part not made yet is made first
  seekTo(t) {
    if (!this.started || this.state === "stopped") return;
    const { starts } = this.progress();
    let k = 0; while (k + 1 < starts.length && starts[k + 1] <= t) k++;
    this.sources.forEach(s => { s.onended = null; s.ended = true; try { s.stop(); } catch {} });
    this.sources = []; this.next = k; this.seeks++; this.jumped = true;
    this.when = this.ctx.currentTime + 0.05;
    this.wake?.(); this.wakeTick?.();
  }
  // seconds made but not heard yet: queued in the audio context, plus pieces ready but not queued
  lead(ready, upto) {
    let s = Math.max(0, this.when - this.ctx.currentTime);
    for (let k = this.next; k < upto; k++) if (ready[k]) s += ready[k].length / this.sr + GAP;
    return s;
  }
  tick(ms) { return new Promise(r => { const t = setTimeout(r, ms); this.wakeTick = () => { clearTimeout(t); r(); }; }); }
  set(s) { this.state = s; this.onState?.(s); this.wakeTick?.(); }
  pause() { if (this.state === "playing") { this.ctx.suspend(); this.set("paused"); } }
  resume() { if (this.state === "paused") { this.ctx.resume(); this.set("playing"); } }
  stop() { if (this.state === "stopped") return; this.set("stopped"); this.sources.forEach(s => { try { s.stop(); } catch {} }); this.ctx.close();
    if (this.el) { this.el.pause(); this.el.srcObject = null; } }
  setRate() {} // applies from the next piece (the voice gets a little higher or lower until the recording is ready)
}

/** Plays a finished recording: the server's file, or one just prepared on this device. A recording the server
 *  is still making plays through this too (its address grows as it is made), so a phone keeps reading it with
 *  the screen locked; when that stream drops the player waits and goes on from the same place. */
class FilePlayer {
  constructor(onState) { this.onState = onState; this.state = "loading"; this.audio = new Audio(); this.audio.preload = "auto"; }
  unlock() { // inside the click, so that phones let it play later; an empty element would keep an error
    this.audio.src = this.url = URL.createObjectURL(wavBlob([new Float32Array(441)], 22050));
    this.audio.play().then(() => this.audio.pause(), () => {});
  }
  async start(src) {
    if (this.state === "stopped") return;
    if (this.url) URL.revokeObjectURL(this.url);
    this.url = typeof src === "string" ? null : URL.createObjectURL(src);
    this.audio.src = this.src = this.url || src;
    this.base = 0; // a live recording started from a later point (seek): the seconds before it
    this.live = typeof src === "string" && /\/tts\/live\?/.test(src);
    const a = this.audio;
    // a live stream that ends or breaks is not the end of the reading: the sound is still being made
    a.onended = () => { if (this.live) this.recover("end"); else this.stop(); };
    a.onerror = () => { if (this.live) this.recover("error"); else if (this.state !== "stopped") { this.stop(); this.failed?.(); } };
    a.onwaiting = () => { this.waiting = true; }; a.onplaying = () => { this.waiting = false; };
    a.onloadedmetadata = () => {
      if (!isFinite(a.duration)) return; // a recording still being made has no length
      if (this.at != null) { a.currentTime = Math.min(this.at, Math.max(0, a.duration - 0.1)); this.at = null; this.base = 0; }
      this.live = this.live && this.base > 0; // the live address answered with the finished file: a whole recording
    };
    a.preservesPitch = true; a.playbackRate = a.defaultPlaybackRate = rate();
    this.watch();
    await a.play();
    if (this.state !== "stopped") this.set("playing");
  }
  set(s) { this.state = s; this.onState?.(s); }
  pause() { if (this.state === "playing") { this.audio.pause(); this.set("paused"); } }
  resume() {
    if (this.state === "paused") { this.audio.play(); this.set("playing"); }
    else if (this.state === "waiting") this.kick?.(); // the reader asked: look for the sound again right now
  }
  setRate(r) { this.audio.playbackRate = this.audio.defaultPlaybackRate = r; }
  // where the reading is and how long it is (seconds of the recording); approx: the length is a guess
  progress() {
    const a = this.audio, pos = this.base + (a.currentTime || 0);
    if (isFinite(a.duration) && a.duration > 0) return { pos, dur: this.base + a.duration, approx: false };
    return { pos, dur: Math.max(this.est || 0, pos + 1), approx: true }; // a live recording, still being made
  }
  seek(dt) { this.seekTo(this.progress().pos + dt); }
  seekTo(t) {
    const a = this.audio, { dur, approx } = this.progress();
    t = Math.max(0, approx ? t : Math.min(dur - 0.1, t));
    if (!this.live || (this.base === 0 && isFinite(a.duration))) { a.currentTime = t; return; } // a whole file
    // a recording being made has no length to seek in: ask the server for it from that point, at most to
    // where it is made (further would be silent until then)
    const go = (t) => { this.base = t; a.src = this.src + "&at=" + Math.round(t * 4000); if (this.state === "playing") a.play().catch(() => {}); };
    fetch(this.src + "&made=1").then(r => r.json()).then(m => go(m.done ? Math.min(t, m.sec) : Math.min(t, Math.max(0, m.sec - 2))), () => go(t));
  }
  /** A recording the server is still making: its stream can drop (the phone's network went away, a proxy cut
   *  the connection, the voice service paused). That does not end the reading: the player waits, asks how far
   *  the recording got and starts again from where the reader had heard it. Only when there is nothing left to
   *  listen to does it stop, and it never starts the post over from its beginning. */
  async recover(why) {
    if (this.state === "stopped" || this.back || !this.live) return;
    this.back = true;
    try {
      const a = this.audio;
      this.set("waiting"); // the player stays, its button still works, the fab says "бэлдэж байна"
      let lastSec = -1;
      const t0 = Date.now();
      for (let n = 0; n < 60 && Date.now() - t0 < 30 * 60 * 1000; n++) {
        if (this.state === "stopped") return;
        await new Promise((r) => { const t = setTimeout(r, Math.min(8000, 1000 << Math.min(n, 3))); this.kick = () => { clearTimeout(t); r(); }; });
        if (this.state === "stopped") return;
        // the byte offset is an estimate (the MP3 is 32 kbit/s): take up a little of what was already heard
        const t = Math.max(0, this.base + (a.currentTime || 0) - 1.5);
        let m = null;
        try {
          const r = await fetch(this.src + "&made=1", { cache: "no-store" });
          if (r.ok) m = await r.json();
          else if ((r.status === 404 || r.status === 410) && this.remake) m = { url: await this.remake(() => this.state === "stopped") };
        } catch { /* the way to the server is still out: wait and ask again */ }
        if (this.state === "stopped") return;
        if (m) {
          if (m.url === null) return this.giveUp(); // nothing is being made, and a new one would not start
          if (typeof m.url === "string") { this.src = m.url; this.live = /\/tts\/live\?/.test(m.url); } // finished, or begun again
          else {
            const sec = +m.sec || 0;
            this.est = Math.max(this.est || 0, sec); // the seek bar's end is nearer the truth now
            if (m.done && t >= sec - 0.5) return this.stop(); // heard to the end: the reading is over
            if (sec > lastSec + 0.5) n = -1; // more of it is being made: waiting for that is not a failure
            lastSec = sec;
          }
        }
        this.again(t);
        if (await this.goesOn(5000)) { this.set("playing"); return; }
      }
      return this.giveUp();
    } finally { this.back = false; this.kick = null; }
  }
  // play again from t seconds of the recording: the live address is asked for that byte, a whole file seeks
  again(t) {
    const a = this.audio;
    a.pause();
    if (this.live) { this.base = t; a.src = this.src + "&at=" + Math.round(t * 4000); }
    else { this.base = 0; this.at = t; a.src = this.src; } // loadedmetadata seeks once the length is known
    a.play().catch(() => {});
    this.waiting = false;
  }
  // did the sound really start again (its clock moved) within ms?
  goesOn(ms) {
    const a = this.audio, from = this.base + (a.currentTime || 0), t0 = Date.now();
    return new Promise((done) => {
      const poll = () => {
        if (this.state === "stopped") return done(false);
        if (this.base + (a.currentTime || 0) > from + 0.05) return done(true);
        if (Date.now() - t0 > ms) return done(false);
        setTimeout(poll, 250);
      };
      poll();
    });
  }
  // a dropped stream says nothing at all sometimes: if nothing was heard for half a minute, look into it
  watch() {
    if (this.timer) clearInterval(this.timer);
    let last = -1, quiet = 0;
    this.timer = setInterval(() => {
      if (this.state === "stopped") { clearInterval(this.timer); this.timer = 0; return; }
      if (!this.live || this.back || this.state === "paused") { last = -1; quiet = 0; return; }
      const pos = this.base + (this.audio.currentTime || 0);
      quiet = pos > last + 0.4 ? 0 : quiet + 1;
      last = pos;
      if (quiet >= 15) this.recover("quiet");
    }, 2000);
  }
  giveUp() {
    if (this.state === "stopped") return;
    this.stop();
    alert("Уучлаарай, дууны холбоо тасарч, үргэлжлүүлж чадсангүй. Дахин «Сонсох» дарна уу.");
  }
  stop() {
    if (this.state === "stopped") return;
    this.set("stopped"); this.audio.pause(); this.audio.removeAttribute("src"); this.audio.load();
    if (this.url) URL.revokeObjectURL(this.url);
    if (this.timer) { clearInterval(this.timer); this.timer = 0; }
    this.kick?.(); // let the waiting loop notice it went away
  }
}

// ---------- popup (download / prepare) ----------
const INVITE = `🎙️ Таны дуу хоолой хэрэгтэй! <a href="https://www.blogmn.net/voice/" target="_blank" rel="noopener">blogmn.net/voice</a> хаягаар хэдэн өгүүлбэр уншиж, монгол дуу хоолойг илүү сайхан болгоход туслаарай.`;
const TIPS = [
  "Энэ дуу хоолой таны төхөөрөмж дээр ажилладаг. Бэлдсэн дууг хадгалж, дараагийн уншигчид шууд сонсоно.",
  "Нэг удаа татсаны дараа дахин татахгүй.",
  "Монгол бичгийг дээрээс доош, мөрийг зүүнээс баруун тийш бичдэг.",
  "Англи үг холилдсон ч уншина: Facebook → фэйсбүүк.",
  "Тоо, огноо, цагийг үгээр уншина: 10:30 → арван цаг гучин минут.",
];
const CSS = `.mntts-dlg{position:fixed;z-index:70;left:50%;top:50%;transform:translate(-50%,-50%);margin:0;border:0;border-radius:16px;padding:22px 20px;width:min(92vw,380px);box-sizing:border-box;background:var(--bg,#fff);color:var(--fg,#222);box-shadow:0 10px 40px #0005,0 0 0 1px #0001;font:16px/1.5 system-ui,sans-serif;cursor:grab;touch-action:none;user-select:none;-webkit-user-select:none}
.mntts-dlg.drag{cursor:grabbing}.mntts-dlg h3{margin:0 0 6px;font-size:19px;display:flex;align-items:center;gap:10px}
.mntts-sec{margin-left:auto;white-space:nowrap;font-size:14px;font-weight:600;color:var(--soft,#666);font-variant-numeric:tabular-nums}.mntts-dlg p{margin:6px 0;color:var(--soft,#666);font-size:14.5px}
.mntts-bar{height:10px;border-radius:5px;background:color-mix(in srgb,var(--fg,#222) 12%,transparent);overflow:hidden;margin:14px 0 6px}
.mntts-bar i{display:block;height:100%;width:0;background:var(--ac,#2a7);border-radius:5px;transition:width .3s}
.mntts-num{font-size:13px;color:var(--soft,#666);display:flex;justify-content:space-between}
.mntts-tip{min-height:66px;margin-top:14px!important;padding:10px 12px;border-radius:10px;background:color-mix(in srgb,var(--ac,#2a7) 10%,transparent);color:var(--fg,#222)!important;transition:opacity .4s}
.mntts-tip a{color:var(--ac,#2a7);font-weight:600}
.mntts-spin{flex:none;width:22px;height:22px;border-radius:50%;border:3px solid color-mix(in srgb,var(--ac,#2a7) 25%,transparent);border-top-color:var(--ac,#2a7);animation:mntts-r .9s linear infinite}
@keyframes mntts-r{to{transform:rotate(360deg)}}
.mntts-dlg button{margin-top:14px;padding:10px 18px;border-radius:10px;border:1px solid color-mix(in srgb,var(--fg,#222) 25%,transparent);background:none;color:inherit;font:inherit;cursor:pointer}`;

const TEXT = {
  download: (mb) => ["Уншигчийг бэлдэж байна", `Анх удаа ашиглаж байгаа тул дуу хоолойн загварыг (≈${mb} МБ) татаж байна. Wi-Fi ашиглавал хурдан.`],
  prepare: () => ["Уншихад бэлдэж байна", "Таны төхөөрөмж дээр дуу хоолойг бэлдэж байна. Тасралтгүй уншихад хангалттай болмогц эхэлнэ."],
  server: () => ["Уншихад бэлдэж байна", "Сервер энэ бичлэгийн дууг бэлдэж байна. Бэлэн болмогц эхэлнэ. Энэ цонхыг хажуу тийш чирээд уншиж байж болно."],
  publish: () => ["Бичлэгийн дууг бэлдэж байна", "Уншигчид таны бичлэгийг шууд сонсох боломжтой болно. Хэсэг хүлээнэ үү."],
};

// The popup does not block the page: it can be dragged aside, the page stays usable. The button that opened it
// is hidden meanwhile (the popup stands for it).
function popup(kind, btn) {
  if (!document.getElementById("mntts-css")) {
    const s = document.createElement("style"); s.id = "mntts-css"; s.textContent = CSS; document.head.append(s);
  }
  const [title, lead] = TEXT[kind](dlMB);
  const d = document.createElement("dialog"); d.className = "mntts-dlg";
  d.innerHTML = `<h3><span class="mntts-spin"></span><span class="mntts-t"></span><span class="mntts-sec">0 с</span></h3><p class="mntts-lead"></p>
<div class="mntts-bar"><i></i></div><div class="mntts-num"><span class="mntts-mb"></span><span class="mntts-pc">0%</span></div>
<p class="mntts-tip"></p><button type="button">Цуцлах</button>`;
  d.querySelector(".mntts-t").textContent = title;
  d.querySelector(".mntts-lead").textContent = lead;
  if (kind === "server") d.querySelectorAll(".mntts-bar, .mntts-num").forEach(n => n.remove()); // no measure of it: the seconds only
  document.body.append(d); d.show();
  if (btn) btn.style.visibility = "hidden";
  const sec = d.querySelector(".mntts-sec"), t0 = Date.now(); // seconds since it opened
  const clock = setInterval(() => { const t = Math.floor((Date.now() - t0) / 1000);
    sec.textContent = t < 60 ? `${t} с` : `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; }, 1000);
  drag(d);
  // the volunteer invitation first; the other tips only when it takes a while
  const tip = d.querySelector(".mntts-tip"); tip.innerHTML = INVITE;
  let k = 0, timer = setTimeout(function next() {
    tip.style.opacity = 0;
    setTimeout(() => { tip.innerHTML = k % (TIPS.length + 1) === TIPS.length ? INVITE : "💡 " + TIPS[k % (TIPS.length + 1)]; k++; tip.style.opacity = 1; }, 400);
    timer = setTimeout(next, 7000);
  }, 14000);
  let cancelled = false, shown = 0;
  d.querySelector("button").onclick = () => { cancelled = true; close(); api.onCancel?.(); };
  d.addEventListener("cancel", () => { cancelled = true; clearTimeout(timer); api.onCancel?.(); });
  function close() { clearTimeout(timer); clearInterval(clock); if (d.open) d.close(); d.remove(); if (btn) btn.style.visibility = ""; }
  const api = {
    progress(got, total, mb = true) {
      if (!d.querySelector(".mntts-bar")) return;
      // never backwards: estimates change as the speed is measured
      const f = shown = Math.max(shown, total ? Math.min(1, got / total) : 0);
      d.querySelector(".mntts-bar i").style.width = (f * 100).toFixed(1) + "%";
      d.querySelector(".mntts-mb").textContent = mb ? `${(f * total / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(0)} МБ` : "";
      d.querySelector(".mntts-pc").textContent = Math.floor(f * 100) + "%";
    },
    get cancelled() { return cancelled; },
    close,
  };
  return api;
}

// Drag a popup anywhere by any part but its buttons and links; it stays on screen.
function drag(d) {
  d.addEventListener("pointerdown", (e) => {
    if (e.button || e.target.closest("button, a")) return;
    const r = d.getBoundingClientRect(), dx = e.clientX - r.left, dy = e.clientY - r.top;
    d.setPointerCapture(e.pointerId); d.classList.add("drag");
    const move = (m) => {
      const x = Math.max(0, Math.min(innerWidth - r.width, m.clientX - dx)), y = Math.max(0, Math.min(innerHeight - r.height, m.clientY - dy));
      Object.assign(d.style, { left: x + "px", top: y + "px", transform: "none" });
    };
    const up = () => { d.classList.remove("drag"); d.removeEventListener("pointermove", move); d.removeEventListener("pointerup", up); d.removeEventListener("pointercancel", up); };
    d.addEventListener("pointermove", move); d.addEventListener("pointerup", up); d.addEventListener("pointercancel", up);
  });
}

// The model, with the download popup the first time. false when the reader cancelled.
let dlMB = 55;
async function ready(btn) {
  if (await isDownloaded()) { await load(); return true; }
  dlMB = await downloadMB();
  const pop = popup("download", btn);
  try { await load((g, t) => pop.progress(g, t)); return !pop.cancelled; } finally { pop.close(); }
}

/** Prepare a recording of the text behind a popup (e.g. right after a post is published). null when cancelled. */
export async function prepare(text, kind = "publish") {
  if (!(await ready())) return null;
  const pop = popup(kind);
  try {
    const blob = await render(text, { onProgress: (a, b) => pop.progress(a, b, false) });
    return pop.cancelled ? null : blob;
  } finally { pop.close(); }
}

// ---------- the button ----------
// ---------- floating mini player while a voice plays (drag it anywhere; the place is kept) ----------
const BAR_CSS = `.mntts-bar2{position:fixed;z-index:60;display:flex;align-items:center;gap:4px;padding:5px 6px 5px 4px;border-radius:30px;
background:var(--ac,#2a7);color:#fff;box-shadow:0 6px 22px #0005,0 0 0 3px color-mix(in srgb,var(--ac,#2a7) 30%,transparent);
font:600 14px/1 system-ui,sans-serif;touch-action:none;user-select:none;-webkit-user-select:none;animation:mntts-in .25s ease-out;
opacity:.75;transition:opacity .2s}.mntts-bar2:hover,.mntts-bar2:active,.mntts-bar2:has(:focus-visible),.mntts-bar2.drag{opacity:1}
@keyframes mntts-in{from{transform:translateY(16px);opacity:0}}
.mntts-bar2 .grip{width:16px;height:30px;display:flex;align-items:center;justify-content:center;cursor:grab;opacity:.75}
.mntts-bar2 .grip svg{width:10px;height:18px}
.mntts-bar2 .who{display:flex;align-items:center;gap:6px;padding:0 6px 0 2px;cursor:grab;white-space:nowrap}
.mntts-bar2 .who svg{width:24px;height:24px}
.mntts-bar2[data-tts=playing] .who .w1{animation:mntts-wv 1.2s ease-in-out infinite}.mntts-bar2[data-tts=playing] .who .w2{animation:mntts-wv 1.2s ease-in-out .3s infinite}
@keyframes mntts-wv{0%,100%{opacity:.25}50%{opacity:1}}
.mntts-bar2 button{width:38px;height:38px;border-radius:50%;border:0;background:#fff3;color:#fff;cursor:pointer;display:flex;align-items:center;justify-content:center;padding:0;font:inherit}
.mntts-bar2 button:hover{background:#fff5}.mntts-bar2 button svg{width:20px;height:20px}
.mntts-bar2 .spd{width:auto;min-width:46px;padding:0 9px;border-radius:19px;gap:4px;font-size:13.5px}
.mntts-bar2 .spd svg{width:16px;height:16px}
.mntts-bar2.drag{cursor:grabbing}
.mntts-bar2{flex-wrap:wrap;border-radius:24px;max-width:calc(100vw - 16px)}
.mntts-bar2 .line{flex:1 0 100%;display:flex;align-items:center;gap:7px;padding:2px 6px 3px 10px;font:600 12px/1 system-ui,sans-serif;font-variant-numeric:tabular-nums}
.mntts-bar2 .line input{flex:1;min-width:0;height:22px;margin:0;accent-color:#fff;cursor:pointer;touch-action:none}
.mntts-bar2 .line span{opacity:.9;white-space:nowrap}
.mntts-set{position:fixed;z-index:61;margin:0;border:0;border-radius:14px;padding:14px 14px 10px;
width:min(300px,calc(100vw - 20px));background:var(--bg,#fff);color:var(--fg,#222);box-shadow:0 8px 30px #0005;font:15px/1.4 system-ui,sans-serif}
.mntts-set b{display:flex;align-items:center;gap:6px;font-size:13px;color:var(--soft,#666);font-weight:600;margin:2px 0 8px}
.mntts-row{display:flex;gap:6px;margin-bottom:12px}.mntts-row button{flex:1;padding:9px 0;border-radius:10px;border:1px solid color-mix(in srgb,var(--fg,#222) 20%,transparent);background:none;color:inherit;font:inherit;cursor:pointer}
.mntts-row button[aria-pressed=true]{background:var(--ac,#2a7);border-color:var(--ac,#2a7);color:#fff;font-weight:600}
.mntts-set small{display:block;color:var(--soft,#666);font-size:12.5px;margin-top:-4px}`;
const svg = (body, extra = "") => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"${extra}>${body}</svg>`;
const IC = {
  speaker: svg(`<path d="M4 9h4l5-4v14l-5-4H4z" fill="currentColor"/><path class="w1" d="M16.5 9a4 4 0 0 1 0 6"/><path class="w2" d="M19 6.5a7.5 7.5 0 0 1 0 11"/>`),
  pause: svg(`<rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none"/><rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none"/>`),
  play: svg(`<path d="M7 4.5v15l12.5-7.5z" fill="currentColor" stroke="none"/>`),
  stop: svg(`<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/>`),
  gauge: svg(`<path d="M4.5 18a9 9 0 1 1 15 0"/><path d="M12 13.5l4-5"/>`),
  grip: `<svg viewBox="0 0 10 18" aria-hidden="true" fill="currentColor"><circle cx="3" cy="3" r="1.5"/><circle cx="7" cy="3" r="1.5"/><circle cx="3" cy="9" r="1.5"/><circle cx="7" cy="9" r="1.5"/><circle cx="3" cy="15" r="1.5"/><circle cx="7" cy="15" r="1.5"/></svg>`,
  back: svg(`<path d="M11 6L5 12l6 6"/><path d="M19 6l-6 6 6 6"/>`),
};
let bar = null;
if (typeof addEventListener === "function") addEventListener("resize", () => { if (bar) { const r = bar.getBoundingClientRect(); place(r.left, r.top); } });
const POS_KEY = "mntts-bar-pos";
function place(x, y) { // keep it on screen
  const r = bar.getBoundingClientRect(), m = 8;
  x = Math.max(m, Math.min(innerWidth - r.width - m, x)); y = Math.max(m, Math.min(innerHeight - r.height - m, y));
  bar.style.left = x + "px"; bar.style.top = y + "px"; bar.style.right = bar.style.bottom = "auto";
  return [x, y];
}
function settings(state) {
  // "waiting" is a live recording whose stream dropped: the player stays where it is, the reader can still stop it
  const on = state === "playing" || state === "paused" || state === "waiting";
  if (!on) { bar?.remove(); bar = null; document.querySelector(".mntts-set")?.remove(); return; }
  if (!document.getElementById("mntts-bar-css")) {
    const s = document.createElement("style"); s.id = "mntts-bar-css"; s.textContent = BAR_CSS; document.head.append(s);
  }
  if (!bar) {
    bar = document.createElement("div"); bar.className = "mntts-bar2"; bar.setAttribute("role", "toolbar"); bar.ariaLabel = "Чанга уншигч";
    bar.innerHTML = `<span class="grip" title="Чирж зөөх">${IC.grip}</span><span class="who" title="Чанга уншигч">${IC.speaker}<span>Уншиж байна</span></span>
<button type="button" class="pp"></button><button type="button" class="spd" title="Унших хурд">${IC.gauge}<span></span></button><button type="button" class="st" title="Зогсоох" aria-label="Зогсоох">${IC.stop}</button>
<div class="line"><span class="t0">0:00</span><input type="range" class="sk" min="0" max="1000" value="0" step="1" aria-label="Хаанаас унших"><span class="t1"></span></div>`;
    document.body.append(bar);
    bar.querySelector(".pp").onclick = () => current?.state === "playing" ? current.pause() : current?.resume();
    bar.querySelector(".st").onclick = () => current?.stop();
    line(bar);
    bar.querySelector(".spd").onclick = (e) => { e.stopPropagation(); panel(); };
    let saved = null; try { saved = JSON.parse(localStorage.getItem(POS_KEY) || "null"); } catch {}
    if (saved) place(saved[0] * innerWidth, saved[1] * innerHeight);
    else { const r = bar.getBoundingClientRect(); place(14, innerHeight - r.height - 84); } // where the page's speaker button is
    // drag by any part that is not a button
    bar.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button,input")) return;
      e.preventDefault(); bar.setPointerCapture(e.pointerId); bar.classList.add("drag");
      document.querySelector(".mntts-set")?.remove();
      const r = bar.getBoundingClientRect(), dx = e.clientX - r.left, dy = e.clientY - r.top;
      const move = (ev) => place(ev.clientX - dx, ev.clientY - dy);
      const up = () => {
        bar.classList.remove("drag"); bar.removeEventListener("pointermove", move);
        const q = bar.getBoundingClientRect();
        try { localStorage.setItem(POS_KEY, JSON.stringify([q.left / innerWidth, q.top / innerHeight])); } catch {}
      };
      bar.addEventListener("pointermove", move); bar.addEventListener("pointerup", up, { once: true }); bar.addEventListener("pointercancel", up, { once: true });
    });
  }
  bar.dataset.tts = state;
  const pp = bar.querySelector(".pp");
  pp.innerHTML = state === "playing" ? IC.pause : IC.play;
  pp.title = pp.ariaLabel = state === "playing" ? "Түр зогсоох" : state === "waiting" ? "Одоо дахин оролдох" : "Үргэлжлүүлэх";
  bar.querySelector(".who span").textContent = state === "playing" ? "Уншиж байна" : state === "waiting" ? "Холбоо тасарлаа" : "Түр зогссон";
  bar.querySelector(".spd span").textContent = rate() + "×";
}
// the seek line: where the reading is; slide it to read from anywhere
const clock = (t) => { t = Math.max(0, Math.round(t)); return Math.floor(t / 60) + ":" + String(t % 60).padStart(2, "0"); };
function line(b) {
  const sk = b.querySelector(".sk"), t0 = b.querySelector(".t0"), t1 = b.querySelector(".t1");
  let held = false;
  const at = () => { const p = current?.progress?.(); return p ? (+sk.value / 1000) * p.dur : 0; };
  sk.addEventListener("input", () => { held = true; t0.textContent = clock(at()); });
  sk.addEventListener("change", () => { const t = at(); held = false; current?.seekTo?.(t); });
  sk.addEventListener("pointerdown", (e) => e.stopPropagation());
  const tick = () => {
    if (!b.isConnected) return;
    const p = current?.progress?.();
    if (p && !held) {
      sk.value = String(Math.round((p.pos / p.dur) * 1000));
      t0.textContent = clock(p.pos); t1.textContent = (p.approx ? "≈" : "") + clock(p.dur);
    }
    const who = b.querySelector(".who span"), w = current?.state === "waiting" ? "Холбоо тасарч, дахин залгаж байна…" : current?.waiting && current.state === "playing" ? "Бэлдэж байна…" : current?.state === "paused" ? "Түр зогссон" : "Уншиж байна";
    if (who.textContent !== w) who.textContent = w;
    setTimeout(tick, 250);
  };
  tick();
}
function panel() {
  const old = document.querySelector(".mntts-set");
  if (old) return old.remove();
  const d = document.createElement("div"); d.className = "mntts-set"; d.setAttribute("role", "dialog"); d.ariaLabel = "Уншлагын тохиргоо";
  const p = current, file = !!p?.seek;
  d.innerHTML = `<b>${IC.gauge.replace("<svg", '<svg width="16" height="16"')} Унших хурд</b><div class="mntts-row mntts-rates"></div>` +
    (file ? `<b>${IC.back.replace("<svg", '<svg width="16" height="16"')} Гүйлгэх</b><div class="mntts-row"><button type="button" data-seek="-10">« 10 сек</button><button type="button" data-seek="10">10 сек »</button></div>` : "") +
    `<small>${p instanceof FilePlayer ? "Хурд таны төхөөрөмжид хадгалагдана." : "Дуу бэлэн болтол хурд өөрчлөхөд хоолой бага зэрэг өндөр, нам болно."}</small>`;
  const row = d.querySelector(".mntts-rates");
  const mark = () => {
    row.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.rate === rate())));
    if (bar) bar.querySelector(".spd span").textContent = rate() + "×";
  };
  for (const r of RATES) {
    const b = document.createElement("button"); b.type = "button"; b.dataset.rate = r; b.textContent = r + "×"; if (r === 1) b.title = "Энгийн хурд";
    b.onclick = () => { try { localStorage.setItem("mntts-rate2", String(r)); } catch {} current?.setRate?.(r); mark(); };
    row.append(b);
  }
  mark();
  d.querySelectorAll("[data-seek]").forEach(b => b.onclick = () => current?.seek?.(+b.dataset.seek));
  d.onclick = (e) => e.stopPropagation();
  document.body.append(d);
  // next to the bar: above it when there is room, else below
  const br = bar.getBoundingClientRect(), dr = d.getBoundingClientRect();
  const x = Math.max(10, Math.min(innerWidth - dr.width - 10, br.left + br.width / 2 - dr.width / 2));
  const y = br.top - dr.height - 10 >= 10 ? br.top - dr.height - 10 : Math.min(innerHeight - dr.height - 10, br.bottom + 10);
  d.style.left = x + "px"; d.style.top = y + "px";
  setTimeout(() => document.addEventListener("click", function off() { d.remove(); document.removeEventListener("click", off); }), 0);
}

const players = new WeakMap();
let current = null; // one voice at a time
/** Stop whatever is being read (e.g. when the page changes). */
export function stopAll() { current?.stop(); current = null; }
const LABEL = { idle: "Сонсох", loading: "Бэлдэж байна…", playing: "Түр зогсоох", paused: "Үргэлжлүүлэх", waiting: "Бэлдэж байна…" };
const ICON = { idle: "🔊", loading: "⏳", playing: "⏸", paused: "▶", waiting: "⏳" };
function show(btn, state) {
  btn.dataset.tts = state;
  if (players.get(btn) === current || state === "idle") settings(current && current.state !== "stopped" ? state : "idle");
  const ic = btn.querySelector(".mntts-ic"), tx = btn.querySelector(".mntts-tx");
  if (ic) ic.textContent = ICON[state];
  if (tx) tx.textContent = LABEL[state]; else if (!ic) btn.textContent = ICON[state] + " " + LABEL[state];
  btn.setAttribute("aria-pressed", state === "playing" ? "true" : "false");
  const stop = btn.nextElementSibling?.classList.contains("mntts-stop") ? btn.nextElementSibling : null;
  if ((state === "playing" || state === "paused") && !btn.hasAttribute("data-no-stop")) { // the mini player has one too
    if (!stop) {
      const s = document.createElement("button"); s.type = "button"; s.className = btn.className + " mntts-stop";
      s.title = s.ariaLabel = "Зогсоох"; s.textContent = "⏹"; s.onclick = () => players.get(btn)?.stop();
      btn.after(s);
    }
  } else stop?.remove();
}

// Lock-screen / notification controls (Media Session): title, pause, play, stop, ±10 s for a recording.
function session(state) {
  const ms = navigator.mediaSession; if (!ms) return;
  try {
    if (state === "stopped") { ms.playbackState = "none"; ms.metadata = null; return; }
    ms.playbackState = state === "paused" ? "paused" : "playing";
    if (state !== "playing" || ms.metadata) return;
    const t = (document.querySelector("h1")?.textContent || document.title || "").trim();
    ms.metadata = new MediaMetadata({ title: t || "Сонсох", artist: location.hostname });
    const act = (a, f) => { try { ms.setActionHandler(a, f); } catch {} };
    act("pause", () => current?.pause()); act("play", () => current?.resume()); act("stop", () => current?.stop());
    act("seekbackward", () => current?.seek?.(-10)); act("seekforward", () => current?.seek?.(10));
    act("seekto", (d) => current?.seekTo?.(d.seekTime));
  } catch {}
}
/**
 * Play / pause / resume the text behind a button.
 * opts.url: a finished recording (played directly). Otherwise the voice runs here: the first use
 * downloads the model with a popup; a fast device reads while it synthesizes, a slow one prepares
 * the whole recording first (popup with a spinner) so it never stops midway.
 * opts.onAudio(blob): the complete recording as WAV, when one was made here (to store it).
 * opts.make(cancelled): instead of making the voice here, waits for the server to make it; resolves to the
 * recording's URL (null: failed). cancelled() tells when the reader gave up.
 */
export async function toggle(btn, getText, opts = {}) {
  const p = players.get(btn);
  if (p && p.state === "playing") return p.pause();
  if (p && p.state === "paused") return p.resume();
  if (p && p.state === "loading") return;
  if (p && p.state === "waiting") return p.resume(); // a live recording whose stream dropped: look again now
  stopAll();
  const onState = s => { show(btn, s === "stopped" ? "idle" : s); session(s); };
  const set = pl => { players.set(btn, pl); current = pl; show(btn, "loading"); return pl; };
  try {
    if (opts.make) { // the server makes the recording (phones: no voice on the device, it drains the battery)
      const fp = set(new FilePlayer(onState));
      fp.unlock(); // inside the click: the phone then lets it play once the file is ready
      try { const t = (typeof getText === "function" ? getText() : getText) || ""; fp.est = (t.match(/\p{L}/gu) || []).length / 13 + (t.match(/[.!?…\n]+/g) || []).length * GAP; } catch {}
      fp.remake = (cancelled) => opts.make(cancelled); // the server stopped making it: a reader may ask for it again
      const pop = popup("server", btn);
      pop.onCancel = () => fp.stop();
      try { // the popup stays until the sound starts (a live recording: its first sentence)
        const url = await opts.make(() => fp.state === "stopped");
        if (fp.state === "stopped") return;
        if (!url) { fp.stop(); alert("Уучлаарай, одоогоор бэлдэж чадсангүй. Дараа дахин оролдоно уу."); return; }
        await fp.start(url).catch(e => { if (fp.state !== "stopped") throw e; }); // cancelled: not an error
      } finally { pop.close(); }
      return;
    }
    if (opts.url) {
      const fp = set(new FilePlayer(onState));
      fp.failed = () => { delete opts.url; toggle(btn, getText, opts); }; // a missing file: make it here
      await fp.start(opts.url);
      return;
    }
    const text = typeof getText === "function" ? getText() : getText;
    if (!text?.trim()) return;
    const sp = set(new StreamPlayer(text, opts, onState));
    sp.ctx.resume(); // inside the click
    // the popup at once (loading the voice and the first sentences take a few seconds), unless the model
    // must be downloaded first: that has its own popup
    let pop = null;
    const open = () => { if (!pop && sp.state !== "stopped") { pop = popup("prepare", btn); pop.onCancel = () => sp.stop(); } };
    if (await isDownloaded()) open();
    try {
      if (!(await ready(btn))) { sp.stop(); return; }
      open();
      sp.onWait = (f) => { // f = 1: reading starts (start() itself returns at the end of the reading)
        if (f >= 1 || sp.state === "stopped") { pop?.close(); pop = null; } else pop?.progress(f, 1, false);
      };
      await sp.start();
    } finally { pop?.close(); }
  } catch (e) {
    console.error("mntts", e); current?.stop();
    alert("Уучлаарай, уншигчийг ачаалж чадсангүй. Дараа дахин оролдоно уу.");
  }
}

/** Synthesize text to one Float32Array (tests and other uses). */
export async function speak(text, opts = {}) {
  const { meta } = await load(opts.onProgress);
  const wavs = await Promise.all((await pieces(text)).map(s => synth(s, opts)));
  const gap = new Float32Array(Math.round(meta.sample_rate * GAP)), parts = wavs.flatMap(w => [w, gap]);
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return { wav: out, sampleRate: meta.sample_rate };
}
