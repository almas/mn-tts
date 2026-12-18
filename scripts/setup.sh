#!/usr/bin/env bash
# Download the TTS models into ./models (none are stored in git).
# usage: bash scripts/setup.sh            # commercial-safe TTS (VITS, fine-tuned weights)
#        WITH_MMS=1 bash scripts/setup.sh # also MMS-TTS (CC-BY-NC: non-commercial only)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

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

echo "setup done"
