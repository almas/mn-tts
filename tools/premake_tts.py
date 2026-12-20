"""Make blog post recordings on this PC's GPU, for upload to the blog's recordings folder (uploads/_tts).

Phones do not make the voice themselves, and the blog server makes it slower than it is read, so the posts
people read are made here ahead of time. Only public endpoints are used: the recording key (GET
/api/v2/entry/{id}/tts), the blog address (.../peek) and the post page. The text is what the reader's
browser reads (engine.js textOf + listen.ts: title, then the post without code, formulas or traditional
script); the voice as the blog server makes it (recorder/tts_cpu.py: pace, even tempo, peaks, gaps), with
the full model. Output: OUT/{id}-{key}.mp3, 32 kbps mono, named as the blog looks for it.

  CUDA_VISIBLE_DEVICES=2 .venv-ortgpu/bin/python tools/premake_tts.py ids.txt OUT [--part 0/3]

ids.txt: one post id per line, most wanted first. Skipped: posts with a recording, not public, under 300
letters, or mostly Latin script. Done and skipped ids go to OUT/done.txt, so a run can be resumed.
"""
import json, os, re, sys, time, urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TTS_MODEL", str(ROOT / "models/tts-web/model.onnx"))
sys.path.insert(0, str(ROOT / "recorder"))
ort.preload_dlls()
ort.set_default_logger_severity(3)
import tts_cpu as T  # noqa: E402

_opts = ort.SessionOptions()
if int(os.environ.get("TTS_THREADS", "0")):
    _opts.intra_op_num_threads = int(os.environ["TTS_THREADS"])
T.sess = ort.InferenceSession(os.environ["TTS_MODEL"], sess_options=_opts,
                              providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
API = os.environ.get("PREMAKE_API", "https://www.blogmn.net/api/v2")
UA = "blogmn-tts-premake/1"
MIN_LETTERS = 300
ALL = "--all" in sys.argv  # regenerate every stored post, including short or mostly Latin ones
if ALL:
    MIN_LETTERS = 0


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
    ids_file, out = sys.argv[1], Path(sys.argv[2])
    part, parts = 0, 1
    if "--part" in sys.argv:
        part, parts = map(int, sys.argv[sys.argv.index("--part") + 1].split("/"))
    out.mkdir(parents=True, exist_ok=True)
    done_file = out / f"done.{part}.txt"
    done = set()
    for f in out.glob("done.*.txt"):
        done |= {l.split()[0] for l in f.read_text().split("\n") if l.strip()}
    ids = [l.split()[0] for l in Path(ids_file).read_text().split("\n") if l.strip()]
    ids = [i for k, i in enumerate(ids) if k % parts == part and i not in done]
    log = open(done_file, "a")
    made_sec = t_start = 0.0
    t_start = time.time()
    for n, eid in enumerate(ids):
        try:
            info = json.loads(get(f"{API}/entry/{eid}/tts"))
            if info.get("url") or not info.get("store") or not info.get("key"):
                log.write(f"{eid} skip has-or-private\n"); log.flush(); continue
            peek = json.loads(get(f"{API}/entry/{eid}/peek"))
            text = page_text(get(peek["blogUrl"].rstrip("/") + f"/{eid}/"))
            if not text or not wanted(text):
                log.write(f"{eid} skip short-or-latin\n"); log.flush(); continue
            wav = render(text)
            path = out / f"{eid}-{info['key']}.mp3"
            sf.write(str(path) + ".part", wav, T.SR, format="MP3", subtype="MPEG_LAYER_III",
                     compression_level=0.85, bitrate_mode="CONSTANT")  # 32 kbps
            os.replace(str(path) + ".part", path)
            made_sec += len(wav) / T.SR
            log.write(f"{eid} made {len(wav) / T.SR:.0f}s {path.name}\n"); log.flush()
        except Exception as e:  # noqa: BLE001
            log.write(f"{eid} skip error {type(e).__name__}: {str(e)[:80]}\n"); log.flush()
        if n % 20 == 19:
            dt = time.time() - t_start
            print(f"[{part}/{parts}] {n + 1}/{len(ids)} posts, {made_sec / 3600:.1f} h audio in {dt / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
