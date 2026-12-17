#!/usr/bin/env bash
# Download models and fonts into ./models and ./third_party (none are stored in git).
# usage: bash scripts/setup.sh            # STT + commercial-safe TTS + OCR fonts
#        WITH_MMS=1 bash scripts/setup.sh # also MMS-TTS (CC-BY-NC: non-commercial only)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models third_party/fonts

# STT: BuzzASR/mongolian (MIT) -> CTranslate2, then fix its special-token ids
if [ ! -f models/buzzasr-mn-ct2/model.bin ]; then
  hf download BuzzASR/mongolian --local-dir models/BuzzASR__mongolian
  ct2-transformers-converter --model models/BuzzASR__mongolian --output_dir models/buzzasr-mn-ct2 \
    --quantization float16 --copy_files tokenizer_config.json preprocessor_config.json
  python stt/fix_ct2_vocab.py models/BuzzASR__mongolian models/buzzasr-mn-ct2
fi

# TTS: Mongolian VITS (Apache-2.0); its config points at the author's paths, so write a local copy
if [ ! -f models/Bokhbat__mongolian-vits-tts/best_model.pth ]; then
  hf download Bokhbat/mongolian-vits-tts --local-dir models/Bokhbat__mongolian-vits-tts
fi
python - <<'PY'
import json, pathlib
d = pathlib.Path("models/Bokhbat__mongolian-vits-tts").resolve()
c = json.loads((d / "config.json").read_text())
c["output_path"] = "out"
c["speakers_file"] = c["model_args"]["speakers_file"] = str(d / "speakers.pth")
(d / "config.local.json").write_text(json.dumps(c, indent=4, ensure_ascii=False))
PY

# TTS: fine-tuned weights on Common Voice 24 (Apache-2.0, derivative of the above); round-trip CER 16.1%
if [ ! -f models/vits_round2_best.pth ]; then
  curl -fL -o models/vits_round2_best.pth.part \
    https://github.com/almas/mn-voice-ocr/releases/download/tts-vits-round2/mn_vits_cv24_round2.pth
  echo "3c56b107b0358967cdd18f95920a1073f3bca51b9b90212acf5dce9270c5098d  models/vits_round2_best.pth.part" | sha256sum -c - \
    && mv models/vits_round2_best.pth.part models/vits_round2_best.pth
fi

if [ "${WITH_MMS:-0}" = 1 ] && [ ! -d models/facebook__mms-tts-mon ]; then
  hf download facebook/mms-tts-mon --local-dir models/facebook__mms-tts-mon
fi

# OCR fonts (OFL-1.1); Noto Sans Mongolian comes from the OS (apt install fonts-noto-core)
[ -d third_party/fonts/Mongolian-Hudum-Fonts-Archive ] || \
  git clone --depth 1 https://github.com/Open-Typography-Foundation/Mongolian-Hudum-Fonts-Archive \
    third_party/fonts/Mongolian-Hudum-Fonts-Archive
echo "setup done"
