from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import argparse
import json


def cmd_tts(args):
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text == "-":
        text = sys.stdin.read()
    elif args.text:
        text = args.text
    else:
        raise SystemExit("Provide TEXT, '-' for stdin, or --file")

    from tts.mntts import TTS

    t = TTS(backend=args.backend, device="cpu" if args.cpu else "cuda")

    speaker = args.speaker
    if args.backend == "mms" and speaker in (None, "", "default"):
        speaker = None
    elif speaker in (None, ""):
        speaker = None

    wav = t.synth(text, speaker=speaker, speed=args.speed)
    t.save(wav, args.output)


def cmd_speakers(args):
    import torch
    from tts.mntts import TTS

    device = "cpu" if not torch.cuda.is_available() else "cuda"
    t = TTS(backend=args.backend, device=device)

    for speaker in t.speakers:
        print(speaker)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    tts = sub.add_parser("tts")
    tts.add_argument("text", nargs="?", default=None)
    tts.add_argument("-o", "--output", required=True)
    tts.add_argument("--backend", default="vits", choices=["mms", "vits"])
    tts.add_argument("--speaker", default=None)
    tts.add_argument("--speed", type=float, default=1.0)
    tts.add_argument("--file", default=None)
    tts.add_argument("--cpu", action="store_true")
    tts.set_defaults(func=cmd_tts)

    speakers = sub.add_parser("speakers")
    speakers.add_argument("--backend", default="vits", choices=["mms", "vits"])
    speakers.set_defaults(func=cmd_speakers)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
