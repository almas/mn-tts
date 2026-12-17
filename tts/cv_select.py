"""Rank Common Voice speakers for TTS: STT CER (clarity / text match) and noise floor."""
import csv, collections, json, random, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jiwer
from stt.mnstt import Transcriber, load_audio, normalize_for_eval
CV = ROOT / "data/cv24/cv-corpus-24.0-2025-12-05/mn"
rows = list(csv.DictReader(open(CV / "validated.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE))
by = collections.defaultdict(list)
for r in rows: by[r["client_id"]].append(r)
top = sorted(by, key=lambda k: -len(by[k]))[:15]
stt = Transcriber("ct2"); random.seed(0); res = []
for k in top:
    clips = random.sample(by[k], 40); refs, hyps, noise, dur = [], [], [], 0
    for r in clips:
        a = load_audio(str(CV / "clips" / r["path"])); dur += len(a) / 16000
        fr = np.sqrt(np.mean(a[: len(a) // 800 * 800].reshape(-1, 800) ** 2, 1) + 1e-12)
        noise.append(20 * np.log10(np.percentile(fr, 10)))
        refs.append(normalize_for_eval(r["sentence"])); hyps.append(normalize_for_eval(stt.transcribe(a)["text"]))
    g = collections.Counter(r["gender"] for r in by[k]).most_common(1)[0][0]
    res.append({"id": k[:12], "client_id": k, "clips": len(by[k]), "gender": g, "cer": round(jiwer.cer(refs, hyps) * 100, 1),
                "noise_db": round(float(np.median(noise)), 1), "avg_s": round(dur / 40, 1)})
    print(res[-1], flush=True)
json.dump(res, open(ROOT / "data/cv_speakers.json", "w"), indent=1)
