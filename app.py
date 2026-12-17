from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import os
import tempfile

import numpy as np
import torch
import cv2
import gradio as gr

_MODELS = {}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_tts(backend):
    key = ("tts", backend)
    if key not in _MODELS:
        from tts.mntts import TTS

        _MODELS[key] = TTS(backend=backend, device=_device())
    return _MODELS[key]


def _get_stt():
    key = ("stt", "ct2")
    if key not in _MODELS:
        from stt.mnstt import Transcriber

        _MODELS[key] = Transcriber(backend="ct2", device=_device())
    return _MODELS[key]


def _get_ocr():
    key = ("ocr", "default")
    if key not in _MODELS:
        from ocr.mnocr import OCR

        dev = _device()
        _MODELS[key] = OCR(device="cpu" if dev == "cpu" else None)
    return _MODELS[key]


def update_speakers(backend):
    if backend == "mms":
        return gr.Dropdown.update(choices=["default"], value="default")

    t = _get_tts(backend)
    choices = list(t.speakers)
    if not choices:
        choices = ["default"]

    return gr.Dropdown.update(choices=choices, value=choices[0])


def tts_generate(text, backend, speaker, speed):
    if not text:
        return (16000, np.zeros(1, dtype=np.float32))

    t = _get_tts(backend)

    sp = speaker
    if backend == "mms" and sp in (None, "", "default"):
        sp = None
    elif sp in (None, ""):
        sp = None

    wav = t.synth(text, speaker=sp, speed=speed)
    return (t.sr, wav)


def stt_transcribe(audio_path):
    if not audio_path:
        return "", None

    from stt.mnstt import to_srt

    s = _get_stt()
    r = s.transcribe(audio_path)

    text = r.get("text") or ""
    srt = to_srt(r.get("segments") or [])

    tmp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".srt",
        mode="w",
        encoding="utf-8",
    )
    tmp.write(srt)
    tmp.close()

    return text, tmp.name


def _to_rgb_bgr(image):
    image = np.asarray(image)

    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 1:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        rgb = np.ascontiguousarray(image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    return rgb, bgr


def ocr_read(image, layout):
    if image is None:
        return "", None

    rgb, bgr = _to_rgb_bgr(image)

    o = _get_ocr()
    r = o.read(bgr, layout=layout)

    text = r.get("text") or ""
    annotated = rgb.copy()

    for col in r.get("columns") or []:
        box = col.get("box")
        if box and len(box) == 4:
            x0, y0, x1, y1 = map(int, box)
            cv2.rectangle(annotated, (x0, y0), (x1, y1), (255, 0, 0), 2)

    return text, annotated


css = """
.mongol textarea {writing-mode: vertical-lr; font-family: "Noto Sans Mongolian", sans-serif; font-size: 22px; height: 420px;}
"""

with gr.Blocks(
    title="Монгол хэлний хэрэгслүүд / Mongolian speech & script tools",
    css=css,
) as demo:
    gr.Markdown("# Монгол хэлний хэрэгслүүд / Mongolian speech & script tools")

    with gr.Tab("Яриа үүсгэх (TTS)"):
        tts_text = gr.Textbox(label="Text", lines=6)
        tts_backend = gr.Dropdown(choices=["mms", "vits"], value="vits", label="Backend")
        tts_speaker = gr.Dropdown(choices=["default"], value="default", label="Speaker")
        tts_speed = gr.Slider(
            minimum=0.5,
            maximum=2.0,
            value=1.0,
            step=0.05,
            label="Speed",
        )
        tts_btn = gr.Button("Synthesize")
        tts_out = gr.Audio(label="Audio", type="numpy")

        tts_backend.change(
            fn=update_speakers,
            inputs=tts_backend,
            outputs=tts_speaker,
        )
        tts_btn.click(
            fn=tts_generate,
            inputs=[tts_text, tts_backend, tts_speaker, tts_speed],
            outputs=tts_out,
        )

    with gr.Tab("Яриа таних (STT)"):
        stt_audio = gr.Audio(
            sources=["upload", "microphone"],
            type="filepath",
            label="Audio",
        )
        stt_btn = gr.Button("Transcribe")
        stt_text = gr.Textbox(label="Text", lines=6)
        stt_srt = gr.File(label="SRT")

        stt_btn.click(
            fn=stt_transcribe,
            inputs=stt_audio,
            outputs=[stt_text, stt_srt],
        )

    with gr.Tab("Монгол бичиг OCR"):
        ocr_image = gr.Image(type="numpy", label="Image")
        ocr_layout = gr.Radio(
            choices=["page", "column", "line"],
            value="page",
            label="Layout",
        )
        ocr_btn = gr.Button("Read")
        ocr_text = gr.Textbox(label="Text", lines=12, elem_classes=["mongol"])
        ocr_out = gr.Image(label="Boxes", type="numpy")

        ocr_btn.click(
            fn=ocr_read,
            inputs=[ocr_image, ocr_layout],
            outputs=[ocr_text, ocr_out],
        )


if __name__ == "__main__":
    host = os.environ.get("MN_HOST", "127.0.0.1")
    port = int(os.environ.get("MN_PORT", "7860"))
    demo.launch(server_name=host, server_port=port)
