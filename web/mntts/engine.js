// Mongolian text-to-speech in the browser: VITS (ONNX, onnxruntime-web WASM) + text normalization.
// Everything runs on the visitor's device; the text never leaves it. The model (~40 MB) is downloaded
// on first use, with a progress popup, and kept in Cache Storage.
//
//   const tts = await import("https://www.blogmn.net/voice/tts/v1/mntts.js");
//   tts.toggle(button, () => text);   // play / pause; the first click downloads the model
//
// Weights: Apache-2.0 (fine-tune of Bokhbat/mongolian-vits-tts on Common Voice, CC0). Code: MIT.
import { normalize, splitSentences, toIds } from "./mn-text.js";

const BASE = new URL(".", import.meta.url).href;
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

// ---------- player: synthesizes the next sentence while the current one plays ----------
class Player {
  constructor(text, opts, onState) {
    this.opts = opts; this.onState = onState; this.state = "loading";
    this.ctx = new (self.AudioContext || self.webkitAudioContext)();
    this.text = text; this.at = 0; this.sources = [];
  }
  async start() {
    const lex = /[A-Za-z]/.test(this.text) ? await lexicon() : null;
    this.sents = splitSentences(normalize(this.text, lex), CHUNK);
    const { meta, pool } = await load();
    this.sr = meta.sample_rate; this.when = this.ctx.currentTime + 0.05;
    this.set("playing");
    const ahead = pool.length + 1, jobs = [];
    const job = i => (jobs[i] ??= synth(this.sents[i], this.opts));
    for (let i = 0; i < this.sents.length && this.state !== "stopped"; i++) {
      for (let j = i; j < Math.min(this.sents.length, i + ahead); j++) job(j);
      const wav = await jobs[i]; jobs[i] = null;
      if (this.state === "stopped") break;
      if (!wav.length) continue;
      // normalize loudness per sentence (the model's level varies)
      let peak = 0; for (const v of wav) peak = Math.max(peak, Math.abs(v));
      const g = peak > 0 ? 0.9 / peak : 1, buf = this.ctx.createBuffer(1, wav.length, this.sr), ch = buf.getChannelData(0);
      for (let j = 0; j < wav.length; j++) ch[j] = wav[j] * g;
      const src = this.ctx.createBufferSource(); src.buffer = buf; src.connect(this.ctx.destination);
      this.when = Math.max(this.when, this.ctx.currentTime + 0.02);
      src.start(this.when); this.when += buf.duration + 0.25;
      this.sources.push(src);
      // keep at most ~2 sentences queued ahead
      while (this.state !== "stopped" && this.when - this.ctx.currentTime > 20) await new Promise(r => setTimeout(r, 300));
    }
    if (this.state === "stopped") return;
    const left = this.when - this.ctx.currentTime;
    setTimeout(() => { if (this.state !== "stopped") this.stop(); }, Math.max(0, left * 1000));
  }
  set(s) { this.state = s; this.onState?.(s); }
  pause() { if (this.state === "playing") { this.ctx.suspend(); this.set("paused"); } }
  resume() { if (this.state === "paused") { this.ctx.resume(); this.set("playing"); } }
  stop() { if (this.state === "stopped") return; this.set("stopped"); this.sources.forEach(s => { try { s.stop(); } catch {} }); this.ctx.close(); }
}

// ---------- first-use download popup ----------
const TIPS = [
  "Энэ дуу хоолой таны төхөөрөмж дээр ажилладаг тул бичвэр тань хаашаа ч илгээгдэхгүй.",
  "Нэг удаа татсаны дараа дахин татахгүй, шууд уншина.",
  "Монгол бичгийг дээрээс доош, мөрийг зүүнээс баруун тийш бичдэг.",
  "Сайн дурынхны бичсэн дуу хоолойгоор загвар улам сайжирна. blogmn.net/voice/ хаягаар туслаарай!",
  "Англи үг холилдсон ч уншина: Facebook → фэйсбүүк.",
  "Тоо, огноо, цагийг үгээр уншина: 10:30 → арван цаг гучин минут.",
];
const CSS = `.mntts-dlg{border:0;border-radius:16px;padding:22px 20px;max-width:min(92vw,380px);background:var(--bg,#fff);color:var(--fg,#222);box-shadow:0 10px 40px #0004;font:16px/1.5 system-ui,sans-serif}
.mntts-dlg::backdrop{background:#0006}.mntts-dlg h3{margin:0 0 6px;font-size:19px}.mntts-dlg p{margin:6px 0;color:var(--soft,#666);font-size:14.5px}
.mntts-bar{height:10px;border-radius:5px;background:color-mix(in srgb,var(--fg,#222) 12%,transparent);overflow:hidden;margin:14px 0 6px}
.mntts-bar i{display:block;height:100%;width:0;background:var(--ac,#2a7);border-radius:5px;transition:width .2s}
.mntts-num{font-size:13px;color:var(--soft,#666);display:flex;justify-content:space-between}
.mntts-tip{min-height:66px;margin-top:14px!important;padding:10px 12px;border-radius:10px;background:color-mix(in srgb,var(--ac,#2a7) 10%,transparent);color:var(--fg,#222)!important;transition:opacity .4s}
.mntts-wave{display:inline-flex;gap:3px;vertical-align:middle;margin-right:8px}.mntts-wave b{width:4px;height:16px;background:var(--ac,#2a7);border-radius:2px;animation:mntts-w 1s ease-in-out infinite}
.mntts-wave b:nth-child(2){animation-delay:.15s}.mntts-wave b:nth-child(3){animation-delay:.3s}.mntts-wave b:nth-child(4){animation-delay:.45s}
@keyframes mntts-w{0%,100%{transform:scaleY(.35)}50%{transform:scaleY(1)}}
.mntts-dlg button{margin-top:14px;padding:10px 18px;border-radius:10px;border:1px solid color-mix(in srgb,var(--fg,#222) 25%,transparent);background:none;color:inherit;font:inherit;cursor:pointer}`;

function popup() {
  if (!document.getElementById("mntts-css")) {
    const s = document.createElement("style"); s.id = "mntts-css"; s.textContent = CSS; document.head.append(s);
  }
  const d = document.createElement("dialog"); d.className = "mntts-dlg";
  d.innerHTML = `<h3><span class="mntts-wave"><b></b><b></b><b></b><b></b></span>Уншигчийг бэлдэж байна</h3>
<p>Анх удаа ашиглаж байгаа тул дуу хоолойн загварыг (≈${MODEL_MB} МБ) татаж байна. Wi-Fi ашиглавал хурдан.</p>
<div class="mntts-bar"><i></i></div><div class="mntts-num"><span class="mntts-mb">0 МБ</span><span class="mntts-pc">0%</span></div>
<p class="mntts-tip"></p><button type="button">Цуцлах</button>`;
  document.body.append(d); d.showModal();
  const tip = d.querySelector(".mntts-tip"); let k = Math.floor(Math.random() * TIPS.length);
  const next = () => { tip.style.opacity = 0; setTimeout(() => { tip.textContent = "💡 " + TIPS[k++ % TIPS.length]; tip.style.opacity = 1; }, 400); };
  tip.textContent = "💡 " + TIPS[k++ % TIPS.length];
  const timer = setInterval(next, 5000);
  let cancelled = false;
  d.querySelector("button").onclick = () => { cancelled = true; close(); };
  d.addEventListener("cancel", () => { cancelled = true; clearInterval(timer); });
  function close() { clearInterval(timer); d.close(); d.remove(); }
  return {
    progress(got, total) {
      const f = total ? got / total : 0;
      d.querySelector(".mntts-bar i").style.width = (f * 100).toFixed(1) + "%";
      d.querySelector(".mntts-mb").textContent = `${(got / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(0)} МБ`;
      d.querySelector(".mntts-pc").textContent = Math.floor(f * 100) + "%";
    },
    get cancelled() { return cancelled; },
    close,
  };
}

// ---------- the button ----------
const players = new WeakMap();
let current = null; // one voice at a time
/** Stop whatever is being read (e.g. when the page changes). */
export function stopAll() { current?.stop(); current = null; }
const LABEL = { idle: "Сонсох", loading: "Бэлдэж байна…", playing: "Түр зогсоох", paused: "Үргэлжлүүлэх" };
const ICON = { idle: "🔊", loading: "⏳", playing: "⏸", paused: "▶" };
function show(btn, state) {
  btn.dataset.tts = state;
  const ic = btn.querySelector(".mntts-ic"), tx = btn.querySelector(".mntts-tx");
  if (ic) ic.textContent = ICON[state]; if (tx) tx.textContent = LABEL[state]; else btn.textContent = ICON[state] + " " + LABEL[state];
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

/** Play / pause / resume the text behind a button. The first use downloads the model with a popup. */
export async function toggle(btn, getText, opts = {}) {
  const p = players.get(btn);
  if (p && p.state === "playing") return p.pause();
  if (p && p.state === "paused") return p.resume();
  if (p && p.state === "loading") return;
  const text = typeof getText === "function" ? getText() : getText;
  if (!text?.trim()) return;
  stopAll();
  const player = new Player(text, opts, s => show(btn, s === "stopped" ? "idle" : s));
  players.set(btn, player); current = player; show(btn, "loading");
  player.ctx.resume(); // unlock audio inside the click
  try {
    if (!(await isDownloaded())) {
      const pop = popup();
      try { await load((g, t) => pop.progress(g, t)); } finally { const c = pop.cancelled; pop.close(); if (c) { player.stop(); return; } }
    }
    await player.start();
  } catch (e) {
    console.error("mntts", e); player.stop();
    alert("Уучлаарай, уншигчийг ачаалж чадсангүй. Дараа дахин оролдоно уу.");
  }
}

/** Synthesize text to one Float32Array (for tests and other uses). */
export async function speak(text, opts = {}) {
  const lex = /[A-Za-z]/.test(text) ? await lexicon() : null;
  const { meta } = await load(opts.onProgress);
  const parts = [];
  const wavs = await Promise.all(splitSentences(normalize(text, lex), CHUNK).map(s => synth(s, opts)));
  for (const w of wavs) parts.push(w, new Float32Array(Math.round(meta.sample_rate * 0.25)));
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return { wav: out, sampleRate: meta.sample_rate };
}
