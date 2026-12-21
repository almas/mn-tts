"""CPU TTS service for the blog (runs on the blog server, no GPU): POST /synth {"text"} -> 16-bit mono WAV.

For readers whose devices are too slow to make a post's audio themselves. The audio is made the way the
browser engine (web/mntts/engine.js) makes it, with the same ONNX model and tokens.json, the same text
normalizer (tts/textnorm.py, kept equal to mn-text.js by tools/test_web_text.*), whole sentences, pace 0.75,
each sentence at peak 0.9 and 0.25 s between sentences. The blog stores the result, so each post version is
made once. TTS_WORKERS readers at a time (more wait in line); POST /synth?stream=1 sends each sentence as it
is made, in HTTP/1.1 chunks, the last empty one meaning "that is all of it". GET /health: {"workers", "busy"}.
The unit runs it at low CPU priority.

A streaming request may also carry {"save": url}: the address the blog will take the finished recording at.
When the stream breaks (the blog restarted, its ffmpeg died, its reader hung up and its copy was not usable)
the sentence that was asked for is still made, the whole WAV is finished on disk and posted there, so a post
gets its recording without a browser waiting for one. Only hosts in TTS_SAVE_HOSTS are posted to.

  TTS_MODEL=/opt/mnvoice/tts/v1/model.int8.onnx TTS_THREADS=4 python3 tts_cpu.py   (127.0.0.1:7864)
  python3 tts_cpu.py --bench "text"   speed check
"""
import http.client, io, json, os, queue, struct, sys, tempfile, threading, time, urllib.parse, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
for p in (HERE / "tts", HERE.parent / "tts"):  # deployed next to it, or in the repo
    if (p / "textnorm.py").exists():
        sys.path.insert(0, str(p))
from textnorm import normalize, short_sentences, split_sentences

PACE, GAP, PEAK = 0.75, 0.25, 0.9  # keep in step with engine.js
MODEL = os.environ.get("TTS_MODEL", str(HERE.parent / "models/tts-web/model.int8.onnx"))
META = json.load(open(os.environ.get("TTS_META", str(Path(MODEL).with_name("tokens.json"))), encoding="utf-8"))
opt = ort.SessionOptions()
opt.intra_op_num_threads = int(os.environ.get("TTS_THREADS", "4"))
opt.inter_op_num_threads = 1
opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
# A tool that only imports the text helpers (premake_tts.py) opens its own session and sets T.sess itself;
# opening one here too would load the model twice per process and waste memory.
HELPERS_ONLY = os.environ.get("TTS_HELPERS_ONLY") == "1"
sess = None if HELPERS_ONLY else ort.InferenceSession(MODEL, opt, providers=["CPUExecutionProvider"])
# Readers at the same time: one model session each (TTS_WORKERS); more wait in line for a free one.
WORKERS = max(1, int(os.environ.get("TTS_WORKERS", "1")))
free: "queue.Queue[ort.InferenceSession]" = queue.Queue()
if not HELPERS_ONLY:
    for _s in [sess] + [ort.InferenceSession(MODEL, opt, providers=["CPUExecutionProvider"]) for _ in range(WORKERS - 1)]:
        free.put(_s)
SID = META["speakers"][META["default_speaker"]]
NOISE, _, NOISE_W = META["scales"]
NOISE_W = 0.0  # no random tempo: at the model's 0.3 the same sentence varied by up to 25% (engine.js NOISE_W)
SR = META["sample_rate"]
lock = threading.Lock()


def to_ids(sentence: str) -> list[int]:  # = toIds in mn-text.js
    s = " ".join(sentence.lower().split())
    ids = [META["blank_id"]]
    for c in s:
        i = META["vocab"].get(c)
        if i is not None and not c.startswith("<"):
            ids += [i, META["blank_id"]]
    return ids


# The model reads some sentences far faster (or slower) than the rest: up to twice the usual letters per second.
# Such a sentence is made again at a tempo that brings it back into the band (engine.js tempoFix).
RATE_LO, RATE_HI, RATE_TO_LO, RATE_TO_HI = 11.0, 17.0, 12.0, 15.5  # letters per second of sound, at PACE


def letters_per_sec(wav: np.ndarray, letters: int) -> float:
    f = int(SR * 0.02); n = len(wav) // f
    if n == 0 or letters == 0:
        return 0.0
    e = np.sqrt((wav[:n * f].reshape(n, f) ** 2).mean(1))
    voiced = (e > e.max() * 0.018).sum() * 0.02
    return letters / voiced if voiced else 0.0


def run(ids: list[int], length: float, s=None) -> np.ndarray:
    out = (s or sess).run(None, {"input": np.array([ids], np.int64), "input_lengths": np.array([len(ids)], np.int64),
                          "scales": np.array([NOISE, length, NOISE_W], np.float32), "sid": np.array([SID], np.int64)})
    return out[0].reshape(-1).astype(np.float32)


def synth(sentence: str, s=None) -> np.ndarray:
    ids = to_ids(sentence)
    if len(ids) < 3:
        return np.zeros(0, np.float32)
    k, letters = 1.0, sum(c.isalpha() for c in sentence)
    wav = run(ids, 1 / PACE, s)
    for _ in range(2):  # the tempo does not follow the length scale exactly: a second try if needed
        r = letters_per_sec(wav, letters)
        if letters < 8 or not r or RATE_LO <= r <= RATE_HI:
            break
        k2 = min(2.5, max(0.75, k * r / (RATE_TO_HI if r > RATE_HI else RATE_TO_LO)))
        if abs(k2 - k) < 0.03:
            break
        k = k2
        wav = run(ids, k / PACE, s)
    return wav


def pieces(text: str, s=None):
    """16-bit PCM, sentence by sentence (each followed by its gap)."""
    gap = np.zeros(int(SR * GAP), np.float32)
    for sentence in split_sentences(short_sentences(normalize(text))):
        w = synth(sentence, s)
        if len(w):
            peak = float(np.abs(w).max())
            w = np.concatenate([w * (PEAK / peak) if peak > 0 else w, gap])
            yield (np.clip(w, -1, 1) * 32767).astype("<i2").tobytes()


def render(text: str, s=None) -> bytes:
    pcm = b"".join(pieces(text, s))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR); f.writeframes(pcm)
    return buf.getvalue()


busy = 0

# Where a finished recording may be handed back (the blog gives an address with the job): its own sites only,
# whatever a caller asks for.
SAVE_HOSTS = {h.strip().lower() for h in os.environ.get("TTS_SAVE_HOSTS", "blogmn.net,www.blogmn.net").split(",") if h.strip()}
UA = "mn-tts-recorder/1"
TMP = Path(tempfile.mkdtemp(prefix="mntts-spool-"))


def log(fmt, *a):
    sys.stderr.write("tts " + (fmt % a) + "\n")


def wav_header(nbytes: "int | None") -> bytes:  # None: still being made, its length is not known yet
    size = 0xFFFFFFFF if nbytes is None else nbytes
    return (b"RIFF" + struct.pack("<I", size if nbytes is None else 36 + nbytes) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, 1, SR, SR * 2, 2, 16) + b"data" + struct.pack("<I", size))


class Spool:
    """The WAV as it is written to disk, sentence by sentence: when the last one is in, its header is patched,
    so a whole recording is ready to hand over even when its reader went away half way through it."""

    def __init__(self):
        self.f = tempfile.NamedTemporaryFile("w+b", suffix=".wav", dir=TMP, delete=False)
        self.f.write(wav_header(None)); self.n = 0

    def add(self, pcm: bytes):
        self.f.write(pcm); self.n += len(pcm)

    def complete(self) -> Path:
        self.f.seek(0); self.f.write(wav_header(self.n)); self.f.close()
        return Path(self.f.name)

    def discard(self):
        try:
            self.f.close()
        except Exception:
            pass
        try:
            os.unlink(self.f.name)
        except Exception:
            pass


def save_url(u) -> "str | None":  # the address the blog will take this job's recording at, if it gave one
    if not isinstance(u, str) or len(u) > 2000:
        return None
    p = urllib.parse.urlsplit(u)
    if p.scheme not in ("http", "https") or (p.hostname or "").lower() not in SAVE_HOSTS:
        return None
    return u


def post_back(url: str, path: Path, tries: int = 5) -> bool:
    """Hand the whole recording to that address (its token is good for this job only), so the post gets its
    audio although its reader stopped listening. The blog checks its length against the post before keeping it."""
    p = urllib.parse.urlsplit(url)
    total = path.stat().st_size
    for t in range(tries):
        conn = None
        try:
            conn = (http.client.HTTPSConnection if p.scheme == "https" else http.client.HTTPConnection)(p.netloc, timeout=600)
            conn.putrequest("POST", p.path + (("?%s" % p.query) if p.query else ""))
            conn.putheader("Content-Type", "audio/wav")
            conn.putheader("Content-Length", str(total))
            conn.putheader("User-Agent", UA)
            conn.endheaders()
            with path.open("rb") as f:
                for part in iter(lambda: f.read(1 << 20), b""):
                    conn.send(part)
            r = conn.getresponse(); why = r.read(300).decode("utf-8", "replace")
            if r.status // 100 == 2:
                log("handed the blog its recording: %.0f s of sound (%s)", (total - 44) / 2 / SR, r.status)
                return True
            log("the blog refused the recording: %s %s", r.status, why)
        except Exception as e:
            log("handing the blog its recording: %s", e)
        finally:
            if conn:
                conn.close()
        if t + 1 < tries:
            time.sleep(10 * (t + 1))
    return False


def deliver(spool: Spool, url: str):
    path = spool.complete()
    try:
        post_back(url, path)
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # chunks: a sound that stopped early is then an error, not the end of it

    def do_GET(self):  # /health: {"workers", "busy"} (busy above workers: readers waiting in line)
        if self.path != "/health":
            return self.send_error(404)
        body = json.dumps({"workers": WORKERS, "busy": busy}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        global busy
        path, _, query = self.path.partition("?")
        if path != "/synth":
            return self.send_error(404)
        n = int(self.headers.get("Content-Length") or 0)
        save = None
        try:
            req = json.loads(self.rfile.read(min(n, 2 << 20)))
            text = req["text"]
            save = save_url(req.get("save"))
            assert isinstance(text, str) and text.strip() and len(text) <= 200_000
        except Exception:
            return self.send_error(400)
        with lock:
            busy += 1
        s = free.get()
        try:
            if "stream=1" in query.split("&"):
                # sound as it is made: a WAV header of unknown length, then each sentence, each in its own
                # HTTP/1.1 chunk, and the empty chunk that says the whole thing arrived. Everything is spooled
                # to disk as well: if the reader went away half way (the blog restarted, its ffmpeg died, its
                # reader hung up before the recording was usable) the sentences are still made, and the whole
                # WAV is taken to the address that came with the job.
                self.send_response(200); self.send_header("Content-Type", "audio/wav")
                self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
                sp, broke = Spool(), None

                def send(data: bytes):
                    nonlocal broke
                    if broke is not None:  # the reader is gone: keep making the sound, do not write to it
                        return
                    try:
                        self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n"); self.wfile.flush()
                    except OSError as e:
                        broke = e
                        self.close_connection = True

                try:
                    send(wav_header(None))
                    for pcm in pieces(text, s):
                        sp.add(pcm)
                        send(pcm)
                    send(b"")
                    if broke is not None:
                        log("reader left after %.0f s of sound%s", sp.n / 2 / SR,
                            ": finishing it for the blog" if save else "")
                finally:
                    if broke is not None and save:
                        deliver(sp, save)
                        sp = None
                    if sp is not None:
                        sp.discard()
                return
            body = render(text, s)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav"); self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            free.put(s)
            with lock:
                busy -= 1

    def log_message(self, fmt, *a):
        sys.stderr.write("tts %s\n" % (fmt % a))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--bench":
        t = time.time(); wav = render(sys.argv[2]); dt = time.time() - t
        sec = (len(wav) - 44) / 2 / SR
        print(f"{sec:.1f} s audio in {dt:.1f} s: RTF {dt / sec:.2f} (threads {opt.intra_op_num_threads}, {Path(MODEL).name})")
        sys.exit()
    # each session's first sentence is slow (setting up): done now, so no reader waits for it
    for _s in list(free.queue):
        render("Сайн байна уу. Энэ бол туршилт.", _s)
    for f in TMP.glob("*.wav"):  # what a service that was killed left behind
        f.unlink()
    ThreadingHTTPServer((os.environ.get("TTS_HOST", "127.0.0.1"), int(os.environ.get("TTS_PORT", "7864"))), H).serve_forever()
