"""Make blog post recordings ahead of time, for upload to the blog's recordings folder (uploads/_tts).

Phones do not make the voice themselves, and the blog server makes it slower than it is read, so the posts
people read are made here ahead of time. Only public endpoints are used: the recording key (GET
/api/v2/entry/{id}/tts), the blog address (.../peek) and the post page. The text is what the reader's
browser reads (engine.js textOf + listen.ts: title, then the post without code, formulas or traditional
script); the voice as the blog server makes it (recorder/tts_cpu.py: pace, even tempo, peaks, gaps), with
the full model. Output: OUT/{id}-{key}.mp3, 32 kbps mono, named as the blog looks for it.

  TTS_THREADS=4 python3 tools/premake_tts.py ids.txt OUT [--part 0/3] [--all]
  PREMAKE_GPU=1 CUDA_VISIBLE_DEVICES=2 .venv-ortgpu/bin/python tools/premake_tts.py ids.txt OUT  # CUDA, fails loudly

The default is CPU with a bounded thread pool (TTS_THREADS, default 2) and spin-waiting off, which is
what the 24 parallel CPU workers used. PREMAKE_GPU=1 requires a CUDA-capable onnxruntime and refuses to
fall back to CPU silently (it checks get_providers()); CUDA uses the heuristic cuDNN search so a new
sentence length does not rerun a convolution benchmark each time.

ids.txt: one post id per line, most wanted first. Skipped: posts with a recording, not public, under 300
letters, or mostly Latin script. Done and skipped ids go to OUT/done.{part}.txt (also reads an older
OUT/done.txt), so a run can be resumed. With --all, posts skipped only by the old short/Latin filter and
transient fetch errors are retried; already-made and has-or-private ids stay done.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TTS_MODEL", str(ROOT / "models/tts-web/model.onnx"))
os.environ["TTS_HELPERS_ONLY"] = "1"  # tts_cpu lends its text/render helpers; we open one session ourselves
sys.path.insert(0, str(ROOT / "recorder"))
ort.preload_dlls()
ort.set_default_logger_severity(2)
import tts_cpu as T  # noqa: E402

API = os.environ.get("PREMAKE_API", "https://www.blogmn.net/api/v2")
UA = "blogmn-tts-premake/1"
MIN_LETTERS = 300
ALL = False


def session() -> ort.InferenceSession:
    threads = max(1, int(os.environ.get("TTS_THREADS", "2")))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Many workers share the machine: idle thread-pool threads should sleep, not spin and steal cores.
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    gpu = os.environ.get("PREMAKE_GPU", "0") == "1"
    available = sorted(ort.get_available_providers())
    if gpu:
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError("PREMAKE_GPU=1 but CUDAExecutionProvider is unavailable (have %s); use an onnxruntime-gpu Python" % available)
        providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(os.environ["TTS_MODEL"], sess_options=opts, providers=providers)
    active = sess.get_providers()
    if gpu and "CUDAExecutionProvider" not in active:
        raise RuntimeError("CUDAExecutionProvider failed to initialize (active: %s)" % active)
    print("premake: providers=%s threads=%d" % (active, threads), file=sys.stderr, flush=True)
    return sess


def get(url: str) -> bytes:
    for t in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                raise
            time.sleep(5 * (t + 1))
        except Exception:
            time.sleep(5 * (t + 1))
    raise RuntimeError("fetch failed: " + url)


def text_of(body) -> str:  # = engine.js textOf
    for el in body.select("pre, code, script, style, .katex, .mongol, figure img, [aria-hidden=true], .no-tts"):
        el.decompose()
    for el in body.select("p, li, h1, h2, h3, h4, h5, h6, blockquote, div, br, tr"):
        el.append("\n")
    t = body.get_text("")
    t = re.sub("[᠀-᢯ ]+", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n", t).strip()


def page_text(html: bytes) -> str | None:  # = listen.ts: the title first, unless it is the placeholder
    soup = BeautifulSoup(html, "lxml")
    post = soup.select_one(".post[data-entry]")
    body = post and post.select_one(".body")
    if not body:
        return None
    h1 = post.select_one("h1")
    title = re.sub(r"\s+", " ", h1.get_text()).strip() if h1 else ""
    return (title + ".\n" if title and title != "Гарчиггүй" else "") + text_of(body)


def wanted(text: str) -> bool:
    cyr = len(re.findall(r"[А-Яа-яӨөҮүЁё]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    if ALL:
        return cyr + lat > 0
    return cyr >= MIN_LETTERS and cyr >= 0.7 * (cyr + lat)


def render(text: str) -> np.ndarray:  # = tts_cpu.render, as float samples
    gap = np.zeros(int(T.SR * T.GAP), np.float32)
    parts = []
    for s in T.split_sentences(T.short_sentences(T.normalize(text))):
        w = T.synth(s)
        if len(w):
            peak = float(np.abs(w).max())
            parts += [w * (T.PEAK / peak) if peak > 0 else w, gap]
    return np.clip(np.concatenate(parts), -1, 1) if parts else np.zeros(0, np.float32)


def main():
    global ALL, MIN_LETTERS
    ap = argparse.ArgumentParser(description="Make TTS recordings for blog posts ahead of time.")
    ap.add_argument("ids_file", help="one post id per line")
    ap.add_argument("out", help="output folder for {id}-{key}.mp3 and done files")
    ap.add_argument("--part", default="0/1", metavar="K/N", help="make the K-th of N equal parts")
    ap.add_argument("--all", action="store_true", help="also make short/Latin posts and retry skip errors")
    args = ap.parse_args()
    try:
        part, parts = map(int, args.part.split("/"))
        if not (parts > 0 and 0 <= part < parts):
            raise ValueError
    except ValueError:
        ap.error("--part wants K/N with 0 <= K < N")
    ALL, MIN_LETTERS = args.all, 0 if args.all else 300
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done_file = out / f"done.{part}.txt"
    done = set()
    for f in sorted(out.glob("done*.txt")):
        for line in f.read_text(errors="replace").replace("\x00", "").split("\n"):
            p = line.split()
            if not p:
                continue
            if ALL and len(p) > 2 and p[1] == "skip" and p[2] in ("short-or-latin", "error"):
                continue  # let --all retry only-filter/transient skips; made and has-or-private stay done
            done.add(p[0])
    ids = [l.split()[0] for l in Path(args.ids_file).read_text().split("\n") if l.strip()]
    ids = [i for k, i in enumerate(ids) if k % parts == part and i not in done]
    T.sess = session()
    print(f"[{part}/{parts}] {len(ids)} posts to make", flush=True)
    made_sec = 0.0
    t_start = time.time()
    with open(done_file, "a", encoding="utf-8") as log:
        for n, eid in enumerate(ids):
            try:
                info = json.loads(get(f"{API}/entry/{eid}/tts"))
                if info.get("url") or not info.get("store") or not info.get("key"):
                    log.write(f"{eid} skip has-or-private\n")
                    log.flush()
                    continue
                peek = json.loads(get(f"{API}/entry/{eid}/peek"))
                text = page_text(get(peek["blogUrl"].rstrip("/") + f"/{eid}/"))
                if not text or not wanted(text):
                    log.write(f"{eid} skip short-or-latin\n")
                    log.flush()
                    continue
                wav = render(text)
                path = out / f"{eid}-{info['key']}.mp3"
                sf.write(str(path) + ".part", wav, T.SR, format="MP3", subtype="MPEG_LAYER_III",
                         compression_level=0.85, bitrate_mode="CONSTANT")  # 32 kbps
                os.replace(str(path) + ".part", path)
                made_sec += len(wav) / T.SR
                log.write(f"{eid} made {len(wav) / T.SR:.0f}s {path.name}\n")
                log.flush()
            except Exception as e:  # noqa: BLE001
                log.write(f"{eid} skip error {type(e).__name__}: {str(e)[:80]}\n")
                log.flush()
            if n % 20 == 19:
                dt = time.time() - t_start
                print(f"[{part}/{parts}] {n + 1}/{len(ids)} posts, {made_sec / 3600:.1f} h audio in {dt / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
