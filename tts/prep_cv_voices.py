"""Build a commercial-safe TTS fine-tuning set from Common Voice (CC0) speakers.

Each chosen CV speaker is mapped onto an existing speaker slot of the Apache-2.0
VITS model, so its embedding table can be reused for fine-tuning.
out: data/tts_cv/wavs/*.wav (22.05 kHz) + data/tts_cv/metadata.csv (file|speaker|text)
"""
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tts")); sys.path.insert(0, str(ROOT))
CV = ROOT / "data/cv24/cv-corpus-24.0-2025-12-05/mn"
OUT = ROOT / "data/tts_cv"
SR = 22050
# CV client_id prefix -> VITS speaker slot (chosen by lowest noise floor, see data/cv_speakers.json)
VOICES = {"8fe2a2ed7609": "spk_0115", "4556f67928cd": "spk_0282", "96ce6a86930b": "spk_0121"}
EXCLUDE = {"df90dd9b3ae8"}  # STT CER 20% on a sample: misreads or wrong transcripts


def process(args):
    path, out = args
    import librosa, soundfile as sf
    from stt.mnstt import load_audio  # ffmpeg decode at 16 kHz is too low; decode directly
    import subprocess
    from stt.mnstt import ffmpeg_exe
    raw = subprocess.run([ffmpeg_exe(), "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                          "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.float32).copy()
    y, _ = librosa.effects.trim(y, top_db=35)
    pad = np.zeros(int(0.1 * SR), np.float32)
    y = np.concatenate([pad, y, pad])
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    y = y * (10 ** (-20 / 20) / rms)  # -20 dBFS RMS
    peak = np.abs(y).max()
    if peak > 0.98:
        y *= 0.98 / peak
    dur = len(y) / SR
    if not (1.0 <= dur <= 14.0):
        return None
    sf.write(out, y, SR, subtype="PCM_16")
    return dur


def main():
    import argparse, collections, json, torch
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-clips", type=int, default=0, help="also add every CV speaker with this many clips")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    OUT = Path(a.out)
    from textnorm import normalize
    (OUT / "wavs").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(CV / "validated.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE))
    if a.min_clips:
        counts = collections.Counter(r["client_id"][:12] for r in rows)
        free = [s for s in sorted(torch.load(ROOT / "models/Bokhbat__mongolian-vits-tts/speakers.pth", weights_only=False))
                if s not in VOICES.values()]
        for cid, n in counts.most_common():
            if n >= a.min_clips and cid not in VOICES and cid not in EXCLUDE:
                VOICES[cid] = free.pop(0)
        (OUT / "slots.json").write_text(json.dumps(VOICES, indent=1))
    jobs, meta = [], []
    for r in rows:
        slot = VOICES.get(r["client_id"][:12])
        if not slot:
            continue
        name = r["path"].replace(".mp3", "")
        jobs.append((str(CV / "clips" / r["path"]), str(OUT / "wavs" / f"{name}.wav")))
        meta.append((name, slot, normalize(r["sentence"])))
    with ProcessPoolExecutor(48) as ex:
        durs = list(ex.map(process, jobs, chunksize=16))
    kept = [(m, d) for m, d in zip(meta, durs) if d]
    with open(OUT / "metadata.csv", "w") as f:
        for (name, slot, text), _ in kept:
            f.write(f"{name}|{slot}|{text}\n")
    by = {}
    for (_, slot, _), d in kept:
        by[slot] = by.get(slot, 0) + d
    print(len(kept), "clips;", {k: f"{v/3600:.2f} h" for k, v in by.items()})


if __name__ == "__main__":
    main()
