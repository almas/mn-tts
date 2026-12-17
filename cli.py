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


def cmd_stt(args):
    from stt.mnstt import Transcriber, to_srt

    s = Transcriber(backend="ct2", device="cpu" if args.cpu else "cuda")
    multi = len(args.audio) > 1

    for path in args.audio:
        if multi:
            print(f"# {path}")

        r = s.transcribe(path)

        if args.json:
            print(json.dumps(r, ensure_ascii=False))
        elif args.srt:
            print(to_srt(r["segments"]))
        else:
            print(r["text"])


def cmd_ocr(args):
    from ocr.mnocr import OCR

    o = OCR(device="cpu" if args.cpu else None)
    multi = len(args.image) > 1

    for path in args.image:
        if multi:
            print(f"# {path}")

        r = o.read(path, layout=args.layout)

        if args.json:
            print(json.dumps(r, ensure_ascii=False))
        else:
            print(r["text"])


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

    stt = sub.add_parser("stt")
    stt.add_argument("audio", nargs="+")
    stt.add_argument("--srt", action="store_true")
    stt.add_argument("--json", action="store_true")
    stt.add_argument("--cpu", action="store_true")
    stt.set_defaults(func=cmd_stt)

    ocr = sub.add_parser("ocr")
    ocr.add_argument("image", nargs="+")
    ocr.add_argument("--layout", default="page", choices=["page", "column", "line"])
    ocr.add_argument("--json", action="store_true")
    ocr.add_argument("--cpu", action="store_true")
    ocr.set_defaults(func=cmd_ocr)

    speakers = sub.add_parser("speakers")
    speakers.add_argument("--backend", default="vits", choices=["mms", "vits"])
    speakers.set_defaults(func=cmd_speakers)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
