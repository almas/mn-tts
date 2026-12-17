// Mongolian text-to-speech in the browser: VITS (ONNX, onnxruntime-web WASM) + text normalization.
// Everything runs on the visitor's device; the text never leaves it. The model (~40 MB) is downloaded
// on first use, with a progress popup, and kept in Cache Storage.
//
//   const tts = await import("https://www.blogmn.net/voice/tts/mntts.js");  // a tiny loader, never cached long
//   tts.toggle(button, () => text, { url, onAudio });  // play / pause; see toggle()
//
// Weights: Apache-2.0 (fine-tune of Bokhbat/mongolian-vits-tts on Common Voice, CC0). Code: MIT.
import { normalize, splitSentences, toIds } from "./mn-text.js";

// this file is served as e/mntts-<hash>.js; the model files stay in v1/ across engine updates
const BASE = new URL("../v1/", import.meta.url).href;
const MODEL = BASE + "model.int8.onnx", META = BASE + "tokens.json", LEX = BASE + "en_mn.json";
const CACHE = "mntts-v1";
const WASM = BASE + "ort/ort-wasm-simd-threaded.wasm";
// true (uncompressed) sizes, written by build.mjs: progress must not trust Content-Length of gzip responses
const SIZES = typeof __SIZES__ === "object" ? __SIZES__ : { model: 40071592, wasm: 14848852 };
const MODEL_MB = Math.round((SIZES.model + SIZES.wasm) / 1e6);

// Parallel synthesis: phones get 2 workers, computers 3 (each holds its own copy of the model).
const MOBILE = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && screen.width < 900);
const WORKERS = Math.max(1, Math.min(MOBILE ? 2 : 3, Math.floor((navigator.hardwareConcurrency || 2) / 2)));
const CHUNK = 140; // shorter pieces start sooner and spread better over the workers

// ---------- downloads (Cache Storage, with progress) ----------
async function cached(url) {
  try { const c = await caches.open(CACHE); return await c.match(url); } catch { return undefined; }
}
async function fetchCached(url, onProgress) {
  const hit = await cached(url);
  if (hit) { onProgress?.(1, 1); return hit.arrayBuffer(); }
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
export async function isDownloaded() { return !!(await cached(MODEL)) && !!(await cached(WASM)); }

// ---------- model ----------
let loading = null, lexLoading = null;
function load(onProgress) {
  loading ??= (async () => {
    const got = { model: 0, wasm: 0 }, total = SIZES.model + SIZES.wasm;
    const prog = k => (g) => { got[k] = Math.min(g, SIZES[k]); onProgress?.(got.model + got.wasm, total); };
    const [meta, model, wasm] = await Promise.all([
      fetchCached(META).then(b => JSON.parse(new TextDecoder().decode(b))),
      fetchCached(MODEL, prog("model")),
      fetchCached(WASM, prog("wasm")),
    ]);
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
      data.error ? p.reject(new Error(data.error)) : p.resolve(data.wav); };
    this.w.onerror = (e) => { for (const p of this.wait.values()) p.reject(new Error(e.message || "worker")); this.wait.clear(); }; }
  call(msg) { const id = ++this.n; this.busy++;
    return new Promise((resolve, reject) => { this.wait.set(id, { resolve, reject }); this.w.postMessage({ ...msg, id }); }); }
  kill() { this.w.terminate(); }
}
// Hand a sentence to the least busy worker.
async function synth(sentence, { speaker, speed = 1 } = {}) {
  const { meta, pool } = await load();
  const ids = toIds(sentence, meta);
  if (ids.length < 3) return new Float32Array(0);
  const sid = meta.speakers[speaker] ?? meta.speakers[meta.default_speaker];
  const [noise, , noiseW] = meta.scales;
  const w = pool.reduce((a, b) => (b.busy < a.busy ? b : a));
  return w.call({ ids, sid, scales: [noise, 1 / speed, noiseW] });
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
  const out = splitSentences(normalize(text, lex), CHUNK);
  // a short first piece: the first sound comes sooner
  if (out.length && out[0].length > 70) {
    const s = out[0], cut = Math.max(s.lastIndexOf(",", 60), s.lastIndexOf(" ", 60));
    if (cut > 25) out.splice(0, 1, s.slice(0, cut + 1).trim(), s.slice(cut + 1).trim());
  }
  return out;
}
const GAP = 0.25; // seconds between pieces
function leveled(wav) { // the model's loudness varies: bring each piece to the same peak
  let peak = 0; for (const v of wav) peak = Math.max(peak, Math.abs(v));
  const g = peak > 0 ? 0.9 / peak : 1, out = new Float32Array(wav.length);
  for (let i = 0; i < wav.length; i++) out[i] = wav[i] * g;
  return out;
}
function wavBlob(chunks, sr) { // 16-bit mono PCM
  const gap = Math.round(sr * GAP), n = chunks.reduce((s, c) => s + c.length + gap, 0);
  const buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, n * 2, true);
  let o = 44;
  for (const c of chunks) {
    for (const x of c) { v.setInt16(o, Math.max(-1, Math.min(1, x)) * 32767, true); o += 2; }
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

// ---------- how fast is this device? ----------
const SPEED_KEY = "mntts-speed-v1";
/** Seconds of work per second of speech with all workers (below 1 = faster than speaking). Measured once a week. */
export async function speed() {
  try {
    const s = JSON.parse(localStorage.getItem(SPEED_KEY) || "null");
    if (s && Date.now() - s.at < 7 * 864e5) return s.rtf;
  } catch { /* private mode */ }
  const { meta, pool } = await load();
  const t0 = performance.now();
  const w = await synth("сайн байна уу, энэ бол хурдны туршилт юм.", {});
  const rtf1 = (performance.now() - t0) / 1000 / (w.length / meta.sample_rate);
  const rtf = rtf1 / pool.length * 1.15; // workers never share perfectly
  try { localStorage.setItem(SPEED_KEY, JSON.stringify({ rtf, rtf1, workers: pool.length, at: Date.now() })); } catch {}
  return rtf;
}

// ---------- reading speed (kept per browser) ----------
const RATES = [0.75, 0.85, 1, 1.15, 1.3];
function rate() { const r = +(localStorage.getItem("mntts-rate") || 1); return RATES.includes(r) ? r : 1; }

// ---------- players ----------
/** Reads while it synthesizes (fast devices). Keeps the pieces, so the whole recording can be saved. */
class StreamPlayer {
  constructor(text, opts, onState) {
    this.opts = opts; this.onState = onState; this.state = "loading";
    this.ctx = new (self.AudioContext || self.webkitAudioContext)();
    this.text = text; this.sources = [];
  }
  async start() {
    this.sents = await pieces(this.text);
    const { meta, pool } = await load();
    this.sr = meta.sample_rate; this.when = this.ctx.currentTime + 0.05;
    this.set("playing");
    // Synthesis runs ahead on its own (it does not wait for playback), so the whole recording is
    // finished, and can be stored, even when the reader pauses or stops listening early.
    const ready = [], waiters = [];
    const wake = () => waiters.splice(0).forEach(f => f());
    const synthAll = (async () => {
      const ahead = pool.length + 1, jobs = [];
      const job = i => (jobs[i] ??= synth(this.sents[i], this.opts));
      for (let i = 0; i < this.sents.length; i++) {
        if (this.state === "stopped" && i > 0 && !this.opts.onAudio) return false;
        for (let j = i; j < Math.min(this.sents.length, i + ahead); j++) job(j);
        const raw = await jobs[i]; jobs[i] = null;
        ready[i] = raw.length ? leveled(raw) : null; wake();
      }
      return true;
    })();
    synthAll.then(ok => { if (ok) this.opts.onAudio?.(wavBlob(ready.filter(Boolean), this.sr)); }).catch(() => {});
    for (let i = 0; i < this.sents.length && this.state !== "stopped"; i++) {
      while (!(i in ready)) await new Promise(r => waiters.push(r));
      if (this.state === "stopped") break;
      const wav = ready[i];
      if (!wav) continue;
      const buf = this.ctx.createBuffer(1, wav.length, this.sr); buf.getChannelData(0).set(wav);
      const src = this.ctx.createBufferSource(); src.buffer = buf; src.connect(this.ctx.destination);
      const r = rate(); src.playbackRate.value = r;
      this.when = Math.max(this.when, this.ctx.currentTime + 0.02);
      src.start(this.when); this.when += (buf.duration + GAP) / r;
      this.sources = this.sources.filter(x => x.ended !== true).concat(src); src.onended = () => (src.ended = true);
      // the rest is already synthesized: queue only a little, so a new speed is heard soon
      while (this.state !== "stopped" && this.when - this.ctx.currentTime > 3) await new Promise(r => setTimeout(r, 200));
    }
    if (this.state === "stopped") return;
    const left = this.when - this.ctx.currentTime;
    setTimeout(() => { if (this.state !== "stopped") this.stop(); }, Math.max(0, left * 1000));
  }
  set(s) { this.state = s; this.onState?.(s); }
  pause() { if (this.state === "playing") { this.ctx.suspend(); this.set("paused"); } }
  resume() { if (this.state === "paused") { this.ctx.resume(); this.set("playing"); } }
  stop() { if (this.state === "stopped") return; this.set("stopped"); this.sources.forEach(s => { try { s.stop(); } catch {} }); this.ctx.close(); }
  setRate() {} // applies from the next piece (the voice gets a little higher or lower until the recording is ready)
}

/** Plays a finished recording: the server's file, or one just prepared on this device. */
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
    this.audio.src = this.url || src;
    this.audio.onended = () => this.stop();
    this.audio.preservesPitch = true; this.audio.playbackRate = rate();
    this.audio.onerror = () => { if (this.state !== "stopped") { this.stop(); this.failed?.(); } };
    await this.audio.play();
    if (this.state !== "stopped") this.set("playing");
  }
  set(s) { this.state = s; this.onState?.(s); }
  pause() { if (this.state === "playing") { this.audio.pause(); this.set("paused"); } }
  resume() { if (this.state === "paused") { this.audio.play(); this.set("playing"); } }
  setRate(r) { this.audio.playbackRate = r; }
  seek(dt) { const a = this.audio; if (isFinite(a.duration)) a.currentTime = Math.max(0, Math.min(a.duration - 0.1, a.currentTime + dt)); }
  stop() {
    if (this.state === "stopped") return;
    this.set("stopped"); this.audio.pause(); this.audio.removeAttribute("src"); this.audio.load();
    if (this.url) URL.revokeObjectURL(this.url);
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
const CSS = `.mntts-dlg{border:0;border-radius:16px;padding:22px 20px;max-width:min(92vw,380px);background:var(--bg,#fff);color:var(--fg,#222);box-shadow:0 10px 40px #0004;font:16px/1.5 system-ui,sans-serif}
.mntts-dlg::backdrop{background:#0006}.mntts-dlg h3{margin:0 0 6px;font-size:19px;display:flex;align-items:center;gap:10px}.mntts-dlg p{margin:6px 0;color:var(--soft,#666);font-size:14.5px}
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
  prepare: () => ["Дуут хувилбарыг бэлдэж байна", "Бүх бичвэрийг таны төхөөрөмж дээр уншуулж байна. Бэлэн болмогц тоглуулна."],
  publish: () => ["Бичлэгийн дууг бэлдэж байна", "Уншигчид таны бичлэгийг шууд сонсох боломжтой болно. Хэсэг хүлээнэ үү."],
};

function popup(kind) {
  if (!document.getElementById("mntts-css")) {
    const s = document.createElement("style"); s.id = "mntts-css"; s.textContent = CSS; document.head.append(s);
  }
  const [title, lead] = TEXT[kind](Math.round((SIZES.model + SIZES.wasm) / 1e6));
  const d = document.createElement("dialog"); d.className = "mntts-dlg";
  d.innerHTML = `<h3><span class="mntts-spin"></span><span></span></h3><p class="mntts-lead"></p>
<div class="mntts-bar"><i></i></div><div class="mntts-num"><span class="mntts-mb"></span><span class="mntts-pc">0%</span></div>
<p class="mntts-tip"></p><button type="button">Цуцлах</button>`;
  d.querySelector("h3 span:last-child").textContent = title;
  d.querySelector(".mntts-lead").textContent = lead;
  document.body.append(d); d.showModal();
  // the volunteer invitation first; the other tips only when it takes a while
  const tip = d.querySelector(".mntts-tip"); tip.innerHTML = INVITE;
  let k = 0, timer = setTimeout(function next() {
    tip.style.opacity = 0;
    setTimeout(() => { tip.innerHTML = k % (TIPS.length + 1) === TIPS.length ? INVITE : "💡 " + TIPS[k % (TIPS.length + 1)]; k++; tip.style.opacity = 1; }, 400);
    timer = setTimeout(next, 7000);
  }, 14000);
  let cancelled = false;
  d.querySelector("button").onclick = () => { cancelled = true; close(); };
  d.addEventListener("cancel", () => { cancelled = true; clearTimeout(timer); });
  function close() { clearTimeout(timer); d.close(); d.remove(); }
  return {
    progress(got, total, mb = true) {
      const f = total ? Math.min(1, got / total) : 0;
      d.querySelector(".mntts-bar i").style.width = (f * 100).toFixed(1) + "%";
      d.querySelector(".mntts-mb").textContent = mb ? `${(got / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(0)} МБ` : "";
      d.querySelector(".mntts-pc").textContent = Math.floor(f * 100) + "%";
    },
    get cancelled() { return cancelled; },
    close,
  };
}

// The model, with the download popup the first time. false when the reader cancelled.
async function ready() {
  if (await isDownloaded()) { await load(); return true; }
  const pop = popup("download");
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
// ---------- floating settings button while a voice plays ----------
const GEAR_CSS = `.mntts-gear{position:fixed;left:14px;bottom:calc(84px + env(safe-area-inset-bottom));z-index:60;width:46px;height:46px;border-radius:50%;border:0;
background:var(--ac,#2a7);color:#fff;box-shadow:0 4px 16px #0004;font-size:22px;line-height:46px;cursor:pointer;padding:0;display:flex;align-items:center;justify-content:center}
.mntts-gear svg{width:24px;height:24px}.mntts-gear[data-tts=playing] svg{animation:mntts-r 6s linear infinite}
.mntts-set{position:fixed;left:14px;bottom:calc(140px + env(safe-area-inset-bottom));z-index:61;margin:0;border:0;border-radius:14px;padding:14px 14px 10px;
width:min(300px,calc(100vw - 28px));background:var(--bg,#fff);color:var(--fg,#222);box-shadow:0 8px 30px #0005;font:15px/1.4 system-ui,sans-serif}
.mntts-set b{display:block;font-size:13px;color:var(--soft,#666);font-weight:600;margin:2px 0 8px}
.mntts-row{display:flex;gap:6px;margin-bottom:12px}.mntts-row button{flex:1;padding:9px 0;border-radius:10px;border:1px solid color-mix(in srgb,var(--fg,#222) 20%,transparent);background:none;color:inherit;font:inherit;cursor:pointer}
.mntts-row button[aria-pressed=true]{background:var(--ac,#2a7);border-color:var(--ac,#2a7);color:#fff;font-weight:600}
.mntts-set small{display:block;color:var(--soft,#666);font-size:12.5px;margin-top:-4px}`;
const GEAR_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/></svg>`;
let gear = null;
function settings(state) {
  const on = state === "playing" || state === "paused";
  if (!on) { gear?.remove(); gear = null; document.querySelector(".mntts-set")?.remove(); return; }
  if (!document.getElementById("mntts-gear-css")) {
    const s = document.createElement("style"); s.id = "mntts-gear-css"; s.textContent = CSS.match(/@keyframes mntts-r[^}]*}}/)[0] + GEAR_CSS; document.head.append(s);
  }
  if (!gear) {
    gear = document.createElement("button"); gear.type = "button"; gear.className = "mntts-gear";
    gear.title = gear.ariaLabel = "Уншлагын тохиргоо"; gear.innerHTML = GEAR_SVG;
    gear.onclick = (e) => { e.stopPropagation(); panel(); };
    document.body.append(gear);
  }
  gear.dataset.tts = state;
}
function panel() {
  const old = document.querySelector(".mntts-set");
  if (old) return old.remove();
  const d = document.createElement("div"); d.className = "mntts-set"; d.setAttribute("role", "dialog"); d.ariaLabel = "Уншлагын тохиргоо";
  const p = current, file = p instanceof FilePlayer;
  d.innerHTML = `<b>Унших хурд</b><div class="mntts-row mntts-rates"></div>` +
    (file ? `<b>Гүйлгэх</b><div class="mntts-row"><button type="button" data-seek="-10">« 10 сек</button><button type="button" data-seek="10">10 сек »</button></div>` : "") +
    `<small>${file ? "Хурд таны төхөөрөмжид хадгалагдана." : "Дуу бэлэн болтол хурд өөрчлөхөд хоолой бага зэрэг өндөр, нам болно."}</small>`;
  const row = d.querySelector(".mntts-rates");
  const mark = () => row.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.rate === rate())));
  for (const r of RATES) {
    const b = document.createElement("button"); b.type = "button"; b.dataset.rate = r; b.textContent = r + "×"; if (r === 1) b.title = "Энгийн хурд";
    b.onclick = () => { try { localStorage.setItem("mntts-rate", String(r)); } catch {} current?.setRate?.(r); mark(); };
    row.append(b);
  }
  mark();
  d.querySelectorAll("[data-seek]").forEach(b => b.onclick = () => current?.seek?.(+b.dataset.seek));
  d.onclick = (e) => e.stopPropagation();
  document.body.append(d);
  setTimeout(() => document.addEventListener("click", function off() { d.remove(); document.removeEventListener("click", off); }), 0);
}

const players = new WeakMap();
let current = null; // one voice at a time
/** Stop whatever is being read (e.g. when the page changes). */
export function stopAll() { current?.stop(); current = null; }
const LABEL = { idle: "Сонсох", loading: "Бэлдэж байна…", playing: "Түр зогсоох", paused: "Үргэлжлүүлэх" };
const ICON = { idle: "🔊", loading: "⏳", playing: "⏸", paused: "▶" };
function show(btn, state) {
  btn.dataset.tts = state;
  if (players.get(btn) === current || state === "idle") settings(current && current.state !== "stopped" ? state : "idle");
  const ic = btn.querySelector(".mntts-ic"), tx = btn.querySelector(".mntts-tx");
  if (ic) ic.textContent = ICON[state];
  if (tx) tx.textContent = LABEL[state]; else if (!ic) btn.textContent = ICON[state] + " " + LABEL[state];
  btn.setAttribute("aria-pressed", state === "playing" ? "true" : "false");
  const stop = btn.nextElementSibling?.classList.contains("mntts-stop") ? btn.nextElementSibling : null;
  if (state === "playing" || state === "paused") {
    if (!stop) {
      const s = document.createElement("button"); s.type = "button"; s.className = btn.className + " mntts-stop";
      s.title = s.ariaLabel = "Зогсоох"; s.textContent = "⏹"; s.onclick = () => players.get(btn)?.stop();
      btn.after(s);
    }
  } else stop?.remove();
}

/**
 * Play / pause / resume the text behind a button.
 * opts.url: a finished recording (played directly). Otherwise the voice runs here: the first use
 * downloads the model with a popup; a fast device reads while it synthesizes, a slow one prepares
 * the whole recording first (popup with a spinner) so it never stops midway.
 * opts.onAudio(blob): the complete recording as WAV, when one was made here (to store it).
 */
export async function toggle(btn, getText, opts = {}) {
  const p = players.get(btn);
  if (p && p.state === "playing") return p.pause();
  if (p && p.state === "paused") return p.resume();
  if (p && p.state === "loading") return;
  stopAll();
  const onState = s => show(btn, s === "stopped" ? "idle" : s);
  const set = pl => { players.set(btn, pl); current = pl; show(btn, "loading"); return pl; };
  try {
    if (opts.url) {
      const fp = set(new FilePlayer(onState));
      fp.failed = () => { delete opts.url; toggle(btn, getText, opts); }; // a missing file: make it here
      await fp.start(opts.url);
      return;
    }
    const text = typeof getText === "function" ? getText() : getText;
    if (!text?.trim()) return;
    const fp = set(new FilePlayer(onState));
    fp.unlock();
    const ctx = new (self.AudioContext || self.webkitAudioContext)(); ctx.resume(); // unlock audio inside the click
    if (!(await ready())) { fp.stop(); ctx.close(); return; }
    if ((await speed()) > 0.8) { // slow device: prepare everything, then play without stops
      ctx.close();
      const pop = popup("prepare");
      let blob;
      try { blob = await render(text, { ...opts, onProgress: (a, b) => pop.progress(a, b, false) }); }
      finally { var cancelled = pop.cancelled; pop.close(); }
      if (cancelled || fp.state === "stopped") { fp.stop(); return; }
      opts.onAudio?.(blob);
      await fp.start(blob);
    } else {
      ctx.close(); fp.stop();
      const sp = set(new StreamPlayer(text, opts, onState));
      sp.ctx.resume();
      await sp.start();
    }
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
