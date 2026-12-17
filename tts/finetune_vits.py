"""Fine-tune the Apache-2.0 Mongolian VITS on commercial-safe data.

--light: keep the trained text encoder, duration predictor, posterior encoder and flow frozen,
and train a new, small waveform decoder (HiFi-GAN V2 size: 128 channels, ~16x less compute)
for faster synthesis in the browser.

usage: CUDA_VISIBLE_DEVICES=0 python tts/finetune_vits.py --data data/tts_cv --out models/vits_ft_cv
metadata.csv lines: file_stem|speaker_slot|text   (wavs/<file_stem>.wav, 22.05 kHz)
"""
import argparse
from pathlib import Path

from trainer import Trainer, TrainerArgs
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.vits import Vits
import soundfile as sf, torch
import TTS.tts.models.vits as _vits


def _load_audio(path):  # soundfile instead of torchaudio/torchcodec (no system FFmpeg needed)
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(x.T.copy()), sr


_vits.load_audio = _load_audio

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "models/Bokhbat__mongolian-vits-tts"

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", default=[str(ROOT / "data/tts_cv")])
ap.add_argument("--out", default=str(ROOT / "models/vits_ft_cv"))
ap.add_argument("--epochs", type=int, default=120)
ap.add_argument("--bs", type=int, default=24)
ap.add_argument("--init", default=str(BASE / "best_model.pth"), help="checkpoint to start from")
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--light", action="store_true", help="train a small decoder, freeze everything else")
ap.add_argument("--save-step", type=int, default=2000)
a = ap.parse_args()


def formatter(root_path, meta_file, **kwargs):
    items = []
    for line in open(Path(root_path) / meta_file, encoding="utf-8"):
        stem, spk, text = line.rstrip("\n").split("|", 2)
        items.append({"text": text, "audio_file": str(Path(root_path) / "wavs" / f"{stem}.wav"),
                      "speaker_name": spk, "root_path": root_path, "audio_unique_name": f"{spk}#{stem}"})
    return items


config = VitsConfig()
config.load_json(str(BASE / "config.local.json"))
config.output_path = a.out
config.run_name = "vits_mn_ft"
config.batch_size, config.eval_batch_size = a.bs, 8
config.lr_gen = config.lr_disc = a.lr
config.epochs = a.epochs
config.num_loader_workers, config.num_eval_loader_workers = 8, 2
config.print_step, config.save_step, config.save_n_checkpoints = 100, a.save_step, 3
config.run_eval_steps = 1000
config.cudnn_benchmark = False  # variable-length batches: autotuning every new shape made steps ~6 s
config.test_sentences = [["Сайн байна уу? Өнөөдөр цаг агаар сайхан байна.", "spk_0115", None, None],
                         ["Монгол хэлний яриа үүсгэгчийг нээлттэй эхээр бүтээж байна.", "spk_0282", None, None],
                         ["Маргааш өглөө арван цагт уулзъя.", "spk_0121", None, None]]
config.model_args.speakers_file = str(BASE / "speakers.pth")

if a.light:
    m = config.model_args
    m.upsample_initial_channel_decoder = 128
    m.freeze_encoder = m.freeze_DP = m.freeze_PE = m.freeze_flow_decoder = True
    config.run_name = "vits_mn_light"
# build the model first: with datasets set, coqui would size the speaker table from them
model = Vits.init_from_config(config)  # 78 speaker slots from speakers.pth
if a.light:  # new decoder: load everything else, the decoder starts from scratch
    sd = torch.load(a.init, map_location="cpu", weights_only=False)["model"]
    sd = {k: v for k, v in sd.items() if not k.startswith("waveform_decoder.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    for p in model.emb_g.parameters():  # speaker table stays as trained
        p.requires_grad = False
    print("light decoder: new params", sum(p.numel() for p in model.waveform_decoder.parameters()) / 1e6, "M;",
          "missing", len(missing), "unexpected", len(unexpected))
else:
    model.load_checkpoint(config, a.init, strict=False)
config.datasets = [BaseDatasetConfig(formatter="ljspeech", path=d, meta_file_train="metadata.csv") for d in a.data]
train, evals = load_tts_samples(config, eval_split=True, eval_split_size=0.02, formatter=formatter)
trainer = Trainer(TrainerArgs(), config, a.out, model=model, train_samples=train, eval_samples=evals)
trainer.fit()
