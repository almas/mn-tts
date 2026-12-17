"""Mongolian text-to-speech.

Backends
  vits : Bokhbat/mongolian-vits-tts — multi-speaker VITS, Apache-2.0 (default)
  mms  : facebook/mms-tts-mon — VITS, CC-BY-NC-4.0 (non-commercial only)
"""
from __future__ import annotations

import os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textnorm import normalize, split_sentences

ROOT = Path(__file__).resolve().parent.parent
BASE_VITS = ROOT / "models/Bokhbat__mongolian-vits-tts"
VITS_DIR = Path(os.environ.get("MN_TTS_VITS", BASE_VITS))
FT_CKPT = ROOT / "models/vits_round2_best.pth"  # CV-24 fine-tune (CER 16.1% vs base 41%)
VITS_CKPT = Path(os.environ.get("MN_TTS_VITS_CKPT") or (FT_CKPT if FT_CKPT.exists() and "MN_TTS_VITS" not in os.environ else VITS_DIR / "best_model.pth"))
MMS_DIR = ROOT / "models/facebook__mms-tts-mon"
DEFAULT_SPEAKER = os.environ.get("MN_TTS_SPEAKER", "spk_0115")  # clearest by round-trip CER


class TTS:
    def __init__(self, backend: str = "vits", device: str = "cuda"):
        self.backend, self.device = backend, device
        if backend == "vits":
            from TTS.utils.synthesizer import Synthesizer
            self.syn = Synthesizer(tts_checkpoint=str(VITS_CKPT),
                                   tts_config_path=str(BASE_VITS / "config.local.json"),
                                   tts_speakers_file=str(BASE_VITS / "speakers.pth"),
                                   use_cuda=device == "cuda")
            self.sr = self.syn.output_sample_rate
            self.speakers = list(self.syn.tts_model.speaker_manager.speaker_names)
            m = self.syn.tts_model  # lower sampling noise = clearer speech (round-trip CER 29.5% -> 19.3%)
            m.inference_noise_scale = float(os.environ.get("VITS_NOISE", 0.3))
            m.inference_noise_scale_dp = float(os.environ.get("VITS_NOISE_W", 0.3))
            chars = self.syn.tts_config.characters
            self.allowed = set(chars.characters) | set(chars.punctuations)
        elif backend == "mms":
            import torch
            from transformers import VitsModel, AutoTokenizer
            self.torch = torch
            self.model = VitsModel.from_pretrained(str(MMS_DIR)).to(device).eval()
            self.tok = AutoTokenizer.from_pretrained(str(MMS_DIR))
            self.sr = self.model.config.sampling_rate
            self.speakers = ["default"]
            self.allowed = None
            # lower sampling noise = steadier pronunciation (tuned by round-trip CER)
            self.model.noise_scale = float(os.environ.get("MMS_NOISE", 0.4))
            self.model.noise_scale_duration = float(os.environ.get("MMS_NOISE_W", 0.5))
        else:
            raise ValueError(backend)

    def _clean(self, s: str) -> str:
        if self.allowed is None:
            return s
        return "".join(c for c in s if c in self.allowed)

    def synth_sentence(self, text: str, speaker: str | None = None, speed: float = 1.0) -> np.ndarray:
        text = self._clean(text)
        if not text.strip():
            return np.zeros(0, np.float32)
        if self.backend == "vits":
            spk = speaker or DEFAULT_SPEAKER or self.speakers[0]
            self.syn.tts_model.length_scale = 1.0 / speed
            wav = self.syn.tts(text, speaker_name=spk, split_sentences=False)
            return np.asarray(wav, np.float32)
        with self.torch.inference_mode():
            self.model.speaking_rate = speed
            ids = self.tok(text.lower(), return_tensors="pt").to(self.device)
            return self.model(**ids).waveform[0].cpu().numpy().astype(np.float32)

    def synth(self, text: str, speaker: str | None = None, speed: float = 1.0,
              pause: float = 0.25, norm: bool = True) -> np.ndarray:
        text = normalize(text) if norm else text
        gap = np.zeros(int(self.sr * pause), np.float32)
        out = []
        for s in split_sentences(text):
            w = self.synth_sentence(s, speaker, speed)
            if len(w):
                out += [w, gap]
        if not out:
            return np.zeros(0, np.float32)
        wav = np.concatenate(out)
        peak = np.abs(wav).max()
        return wav / peak * 0.95 if peak > 0 else wav

    def save(self, wav: np.ndarray, path: str):
        import soundfile as sf
        sf.write(path, wav, self.sr)
