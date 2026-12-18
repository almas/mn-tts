from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import os
import tempfile

import numpy as np
import torch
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


with gr.Blocks(
    title="Монгол яриа үүсгэх / Mongolian TTS",
) as demo:
    gr.Markdown("# Монгол яриа үүсгэх / Mongolian TTS")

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

if __name__ == "__main__":
    host = os.environ.get("MN_HOST", "127.0.0.1")
    port = int(os.environ.get("MN_PORT", "7860"))
    demo.launch(server_name=host, server_port=port)
