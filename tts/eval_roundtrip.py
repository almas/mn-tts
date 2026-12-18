"""Score TTS intelligibility: synthesize sentences, transcribe them back with
the STT model, report CER per backend/speaker (lower = clearer speech).

usage: python tts/eval_roundtrip.py --backend vits --speakers all --n 6
"""
import argparse, csv, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, os.environ.get("MN_STT_DIR", str(ROOT.parent / "mn-stt")))  # stt.mnstt: https://github.com/almas/mn-stt
import jiwer, librosa
from stt.mnstt import Transcriber, normalize_for_eval
from tts.mntts import TTS

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="vits")
ap.add_argument("--speakers", default="all", help="all | comma list")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--offset", type=int, default=0)
ap.add_argument("--out", default="")
a = ap.parse_args()

sents, seen = [], set()
for r in csv.reader(open(ROOT / "data/fleurs_mn_test.tsv"), delimiter="\t"):
    if r[2] not in seen and 40 < len(r[2]) < 200 and not any(c.isdigit() for c in r[2]):
        seen.add(r[2]); sents.append(r[2])
sents = sents[a.offset:a.offset + a.n]
dev = "cpu" if os.environ.get("CPU") else "cuda"
tts, stt = TTS(a.backend, device=dev), Transcriber("ct2", device=dev)
spks = tts.speakers if a.speakers == "all" else a.speakers.split(",")
res = {}
for spk in spks:
    refs, hyps = [], []
    for s in sents:
        wav = tts.synth(s, speaker=spk)
        hyp = stt.transcribe(librosa.resample(wav, orig_sr=tts.sr, target_sr=16000))["text"]
        refs.append(normalize_for_eval(s)); hyps.append(normalize_for_eval(hyp))
    res[spk] = round(jiwer.cer(refs, hyps) * 100, 2)
    print(f"{spk}\tCER={res[spk]}", flush=True)
rank = sorted(res.items(), key=lambda kv: kv[1])
print("best:", rank[:10])
if a.out:
    json.dump(rank, open(a.out, "w"), indent=0)
