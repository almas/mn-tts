"""Export the default VITS voice to ONNX for in-browser TTS (onnxruntime-web).

usage: python tts/export_onnx.py --out web/tts-model
Writes model.onnx (fp32), model.int8.onnx (dynamic int8 quantization) and tokens.json
(vocabulary, blank id, speaker ids, sample rate, default noise/length scales).
"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mntts

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="web/tts-model")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

tts = mntts.TTS("vits", device="cpu")
m = tts.syn.tts_model
m.inference_noise_scale = float(os.environ.get("VITS_NOISE", 0.3))
m.inference_noise_scale_dp = float(os.environ.get("VITS_NOISE_W", 0.3))
m.length_scale = 1.0
m.export_onnx(str(out / "model.onnx"), verbose=False)

tok = m.tokenizer
meta = {
    "sample_rate": tts.sr,
    "vocab": {c: tok.characters.char_to_id(c) for c in tok.characters.vocab},
    "add_blank": bool(tok.add_blank), "blank_id": tok.characters.blank_id,
    "use_eos_bos": bool(tok.use_eos_bos),
    "speakers": {s: i for i, s in enumerate(tts.speakers)},
    "default_speaker": mntts.DEFAULT_SPEAKER,
    "scales": [m.inference_noise_scale, m.length_scale, m.inference_noise_scale_dp],
    "license": "Apache-2.0 (fine-tune of Bokhbat/mongolian-vits-tts on Common Voice 24, CC0)",
}
(out / "tokens.json").write_text(json.dumps(meta, ensure_ascii=False))

from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(str(out / "model.onnx"), str(out / "model.int8.onnx"), weight_type=QuantType.QUInt8)
for f in sorted(out.iterdir()):
    print(f.name, round(f.stat().st_size / 1e6, 1), "MB")

# English lexicon for the browser: CMUdict word -> Mongolian Cyrillic (same mapping as english.py)
import re as _re
import english
lex = {w: english._from_phones(p, w) for w, p in english._cmu().items() if _re.fullmatch(r"[a-z]+(-[a-z]+)?", w)}
(out / "en_mn.json").write_text(json.dumps(lex, ensure_ascii=False, separators=(",", ":")))
print("en_mn.json", len(lex), "words")
