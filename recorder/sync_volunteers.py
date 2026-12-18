"""Pull volunteer recordings from the recorder server and build a TTS training set.

  python recorder/sync_volunteers.py                  # rsync + check + build
  python recorder/sync_volunteers.py --no-pull        # rebuild from the local copy

Steps
  1. rsync <host>:/var/lib/mnvoice/speakers -> data/volunteers/raw (contact.json excluded:
     e-mail/phone never leaves the server).
  2. keep speakers whose consent.json accepted the CC0 consent version.
  3. re-transcribe every clip with the STT model; keep CER <= --max-cer.
  4. write data/tts_vol/wavs/*.wav (22.05 kHz, trimmed, -20 dBFS) + metadata.csv
     (file|speaker_slot|text) for tts/finetune_vits.py, and report.json per speaker.
Each volunteer gets a stable, unused VITS speaker slot (data/tts_vol/slots.json).
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tts"))
sys.path.insert(0, os.environ.get("MN_STT_DIR", str(ROOT.parent / "mn-stt")))  # stt.mnstt: https://github.com/almas/mn-stt
RAW, OUT = ROOT / "data/volunteers/raw", ROOT / "data/tts_vol"
SR = 22050
RESERVED = {"spk_0115", "spk_0282", "spk_0121"}  # used by the Common Voice voices

ap = argparse.ArgumentParser()
ap.add_argument("--host", default=os.environ.get("REC_SYNC_HOST"), required=not os.environ.get("REC_SYNC_HOST"),
                help="ssh host of the recorder server (or env REC_SYNC_HOST)")
ap.add_argument("--remote", default="/var/lib/mnvoice/speakers/")
ap.add_argument("--no-pull", action="store_true")
ap.add_argument("--consent", default="cc0-v1")
ap.add_argument("--max-cer", type=float, default=0.15)
ap.add_argument("--raw", default=str(RAW))
ap.add_argument("--out", default=str(OUT))
ap.add_argument("--min-minutes", type=float, default=10.0, help="skip speakers with less audio")
a = ap.parse_args()
RAW, OUT = Path(a.raw), Path(a.out)


def pull():
    RAW.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["ssh", "-o", "BatchMode=yes", a.host, "test", "-d", a.remote]).returncode:
        print("no recordings on the server yet"); return
    subprocess.run(["rsync", "-a", "--delete", "--exclude", "contact.json",
                    f"{a.host}:{a.remote}", str(RAW) + "/"], check=True)


def clean(y):
    import librosa
    y, _ = librosa.effects.trim(y, top_db=35)
    pad = np.zeros(int(0.1 * SR), np.float32)
    y = np.concatenate([pad, y, pad])
    y = y * (0.1 / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    return y * min(1.0, 0.98 / (np.abs(y).max() + 1e-9))


def main():
    if not a.no_pull:
        pull()
    import librosa, soundfile as sf, jiwer
    from stt.mnstt import Transcriber, normalize_for_eval
    from textnorm import normalize
    import torch
    slots_f = OUT / "slots.json"
    (OUT / "wavs").mkdir(parents=True, exist_ok=True)
    slots = json.loads(slots_f.read_text()) if slots_f.exists() else {}
    all_slots = sorted(torch.load(ROOT / "models/Bokhbat__mongolian-vits-tts/speakers.pth", weights_only=False))
    free = [s for s in all_slots if s not in RESERVED and s not in slots.values()]
    stt = Transcriber("ct2", device="cuda")
    meta, report = [], {}
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        sid = d.name
        try:
            consent = json.loads((d / "consent.json").read_text())
        except Exception:
            continue
        if consent.get("consent_version") != a.consent:
            report[sid] = {"skipped": "no_consent"}; continue
        texts = {}
        if (d / "metadata.csv").exists():
            for line in (d / "metadata.csv").read_text(encoding="utf-8").splitlines():
                if "|" in line:
                    k, t = line.split("|", 1); texts[k] = t
        wavs = sorted((d / "wavs").glob("*.wav"))
        total = sum(sf.info(str(w)).duration for w in wavs) / 60
        if total < a.min_minutes:
            report[sid] = {"skipped": "too_little_audio", "minutes": round(total, 1)}; continue
        if sid not in slots:
            slots[sid] = free.pop(0)
        kept = dropped = 0; kept_sec = 0.0
        for w in wavs:
            text = texts.get(w.stem)
            if not text:
                continue
            y, sr = sf.read(str(w), dtype="float32")
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
            hyp = stt.transcribe(y16)["text"]
            cer = jiwer.cer(normalize_for_eval(text), normalize_for_eval(hyp)) if normalize_for_eval(text) else 1
            if cer > a.max_cer:
                dropped += 1; continue
            y22 = clean(librosa.resample(y, orig_sr=sr, target_sr=SR))
            name = f"vol_{sid}_{w.stem}"
            sf.write(OUT / "wavs" / f"{name}.wav", y22, SR, subtype="PCM_16")
            meta.append(f"{name}|{slots[sid]}|{normalize(text)}")
            kept += 1; kept_sec += len(y22) / SR
        report[sid] = {"slot": slots[sid], "kept": kept, "dropped_mismatch": dropped,
                       "minutes": round(kept_sec / 60, 1)}
        print(sid, report[sid], flush=True)
    (OUT / "metadata.csv").write_text("\n".join(meta) + ("\n" if meta else ""), encoding="utf-8")
    slots_f.write_text(json.dumps(slots, indent=1))
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"{len(meta)} clips -> {OUT}/metadata.csv")


if __name__ == "__main__":
    main()
