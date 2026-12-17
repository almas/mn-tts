"""Voices for the blog's mascots: each fixed line they say, read in the mascot's own voice (one speaker each).

The lines come from the blog's client/src/pal_lines.ts, dumped as JSON [{"voice", "text"}] (voice: nahia, uneg,
shuvuu, muujgai, arga, bilig). Each becomes OUT/{voice}-{hash}.mp3 (32 kbit/s) and OUT/index.json lists the
names made. hash = FNV-1a 32 of voice + "\\n" + text over UTF-16 code units: the same as palVoiceKey in the
blog's mascots.ts, so the page finds a line's file from its text. Lines not in the index keep the chirp.

  CUDA_VISIBLE_DEVICES=0 .venv-ortgpu/bin/python tools/mascot_voices.py pal_lines.json OUT
"""
import json, os, re, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "recorder"))
os.environ.setdefault("TTS_MODEL", str(ROOT / "models/tts-web/model.onnx"))
ort.set_default_logger_severity(3)
ort.preload_dlls()  # cuDNN from the venv's nvidia packages
import tts_cpu as T  # noqa: E402

T.sess = ort.InferenceSession(os.environ["TTS_MODEL"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

# chosen by pitch (male ~100-120 Hz, female ~190-235 Hz) and a brisk, even reading of the same test sentence
SPEAKERS = {"nahia": "spk_0105", "uneg": "spk_0101", "shuvuu": "spk_0282", "muujgai": "spk_0116",
            "arga": "spk_0128", "bilig": "spk_0217"}


def key(voice: str, text: str) -> str:
    h = 0x811C9DC5
    s = (voice + "\n" + text).encode("utf-16-le")
    for i in range(0, len(s), 2):
        h ^= s[i] | (s[i + 1] << 8)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def spoken(text: str) -> str:  # emoji and signs are for the eye only
    t = re.sub(r"[^\w\s.,!?;:'\"«»()…—–\-/%+№]", " ", text)
    return re.sub(r"[ \t]+", " ", t).strip()


def main():
    lines, out = json.load(open(sys.argv[1], encoding="utf-8")), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for n, x in enumerate(lines):
        name = f"{x['voice']}-{key(x['voice'], x['text'])}.mp3"
        path = out / name
        if not path.exists():
            T.SID = T.META["speakers"][SPEAKERS[x["voice"]]]
            pcm = b"".join(T.pieces(spoken(x["text"])))
            if not pcm:
                continue
            wav = np.frombuffer(pcm, "<i2").astype(np.float32) / 32767
            sf.write(str(path) + ".part", wav, T.SR, format="MP3", subtype="MPEG_LAYER_III",
                     compression_level=0.85, bitrate_mode="CONSTANT")
            os.replace(str(path) + ".part", path)
        made.append(name[:-4])
        if n % 50 == 0:
            print(n, name, flush=True)
    (out / "index.json").write_text(json.dumps(sorted(made)), encoding="utf-8")
    print("made", len(made))


if __name__ == "__main__":
    main()
