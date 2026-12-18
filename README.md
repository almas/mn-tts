# mn-tts: Mongolian text to speech, and a volunteer voice recorder

Cyrillic text → speech, light enough to run on a server CPU or in the visitor's browser, plus a
phone-first web recorder that collects CC0 voice recordings from volunteers to train it further.

Part of a set of small Mongolian voice tools:

- **mn-tts** (this repo): text to speech and the volunteer voice recorder
- [mn-stt](https://github.com/almas/mn-stt): speech recognition (the recorder's upload check and the TTS round-trip test use it)
- [mn-voice-ocr](https://github.com/almas/mn-voice-ocr): traditional-script OCR (the original repo these were split from, with the full shared history)

| What it does | Engine | Measured |
|---|---|---|
| Cyrillic text → speech; numbers, dates, times, %, ₮, acronyms and English words normalized | Mongolian VITS (Apache-2.0, default), fine-tuned on CC0 Common Voice; MMS-TTS optional (non-commercial) | Round-trip intelligibility (TTS → STT CER): base VITS ~41% → **16.1%** after fine-tuning (round 2) |

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup.sh                 # downloads the models (WITH_MMS=1 adds the non-commercial MMS voice)
python cli.py tts "Сайн байна уу? 2026 оны 12-р сарын 17." -o out.wav
python app.py                         # web UI on http://127.0.0.1:7860 (MN_HOST / MN_PORT)
```

Add `--cpu` to run without a GPU.

Two scripts also need [mn-stt](https://github.com/almas/mn-stt): `tts/eval_roundtrip.py` and
`recorder/sync_volunteers.py`. Check it out next to this repo (`../mn-stt`) or set `MN_STT_DIR`
to its folder.

## How it works

`tts/textnorm.py` expands numbers with correct attributive forms
(2026 онд → хоёр мянга хорин зургаан онд, 8-нд → найманд, 3-р → гуравдугаар),
decimals, %, ₮, $, times (10:30 цагт → арван цаг гучин минутад), dates,
abbreviations, acronyms (УИХ → у и хэ) and Latin words. Long text is split
into sentences. English words are read through CMUdict mapped to Cyrillic
(Facebook → фэйсбүүк, ChatGPT → чат жи пи ти). Sampling noise is lowered
(VITS: `VITS_NOISE`/`VITS_NOISE_W` 0.3/0.3, CER 29.5% → 19.3%; MMS: `MMS_NOISE`/`MMS_NOISE_W`
0.4/0.5, 15.3% → 11.6%). The VITS weights are fine-tuned on Common Voice 24 (CC0,
23 speakers, ~25 h): round-trip CER over 4 voices × 60 sentences is 16.1%
(round 1, 3 voices: 20.7%; base model: ~41%). The weights are a
[GitHub release](https://github.com/almas/mn-voice-ocr/releases/tag/tts-vits-round2)
(Apache-2.0, as a derivative of the base model), downloaded by `scripts/setup.sh`
to `models/vits_round2_best.pth`; `MN_TTS_VITS_CKPT` selects another checkpoint.

```bash
python tts/eval_roundtrip.py --n 25   # TTS → STT round trip (needs mn-stt, see above)
```

## TTS in the browser (`web/mntts/`)

The default VITS voice also runs entirely on the visitor's device (onnxruntime-web, WASM).

```bash
python tts/export_onnx.py --out models/tts-web   # model.onnx, model.int8.onnx (40 MB), tokens.json, en_mn.json
(cd web/mntts && npm install && npm run build)    # dist/: mntts.js, ort/*.wasm, model files, demo.html
```

- **Text normalizer:** `mn-text.js` ports `tts/textnorm.py` and `tts/english.py`. `tools/test_web_text.py` and `tools/test_web_text.mjs` check that the port gives the same output as the Python (1,366 cases).
- **English words:** pronunciations are precomputed from CMUdict into `en_mn.json`. It is loaded only when a text contains Latin letters.
- **Quality:** the round-trip CER of the int8 model is 16.0%, against 15.1% for fp32.
- **Speed:** blog pages cannot be cross-origin isolated, so WASM runs single-threaded. The engine therefore runs 2–3 workers in parallel, one per sentence. The real-time factor on a busy server CPU is 0.67 with 3 workers, against 1.4 with 1 worker.
- **API:** `toggle(button, () => text)` plays, pauses and resumes. The first call downloads the model (about 55 MB with the runtime) behind a progress popup, then keeps it in Cache Storage. `textOf(el)` skips code, formulas and traditional script.
- **Serving:** the recorder serves `dist/` under `/tts/` (env `REC_TTS_DIR`, versioned folders such as `v1/`). It sends CORS headers for `*.blogmn.net`, gzipped copies, and immutable cache headers. blogmn.net loads it from `https://www.blogmn.net/voice/tts/v1/mntts.js`.


## Server-side TTS (`recorder/tts_cpu.py`)

Phones that cannot make the voice quickly enough ask the server instead: `recorder/tts_cpu.py`
reads with the same browser model on CPU (same pace, tempo and gaps as `engine.js`), and
`recorder/mnvoice-ttsd.service` runs it as a low-priority systemd unit.
`tools/premake_tts.py` and `tools/mascot_voices.py` use it to make stored recordings ahead of time.

## Volunteer voice recorder (`recorder/`)

A phone-first web wizard for collecting CC0 voice recordings, so the TTS can be
trained on voices that are free for any use.

- `recorder/main.go`: Go server, standard library only, one static binary.
  Volunteers get a private resume link (`?t=token`, no passwords). Each upload is
  checked for length, clipping, loudness and noise, and optionally re-transcribed
  by the STT service from [mn-stt](https://github.com/almas/mn-stt) (`REC_STT_URL`) so misread sentences are caught at once.
- `recorder/static/index.html`: the wizard. Screens are intro, CC0 consent (18+),
  profile, mic check, then read and record. Audio is captured as lossless 16-bit WAV
  in the browser. Keyboard: Space records, arrow keys move.
- `recording/script.tsv`: 4,834 sentences from Common Voice (CC0), ordered so
  the first ~600 cover all common sound units, plus 40 loanword/number sentences.
- The STT endpoint for the upload check is `server/stt_service.py` in [mn-stt](https://github.com/almas/mn-stt).
- `recorder/sync_volunteers.py`: rsyncs recordings home (contact details stay on
  the server), keeps consenting speakers, drops clips whose STT reading differs
  (CER > 15%), and writes a `tts/finetune_vits.py` training set.

```bash
cd recorder && CGO_ENABLED=0 go build -o mnvoice-recorder .
REC_ADDR=127.0.0.1:7862 REC_DATA=/var/lib/mnvoice REC_SCRIPT=../recording/script.tsv \
REC_STATIC=static REC_ADMIN_KEY=... REC_TRUST_PROXY=1 ./mnvoice-recorder
```

Storage, per speaker in `REC_DATA/speakers/<id>/`: `wavs/<sentence>.wav`,
`metadata.csv` (`id|text as read`), `profile.json`, `consent.json`,
`contact.json` (optional, never synced), `checks.jsonl`, `skips.jsonl`.
`recorder/mnvoice-recorder.service` is a sandboxed systemd unit for it.

### Open issue: noisy recordings on some phones

Recordings made on an Android phone (Chrome) play back with noise and sound odd, while other recording apps on
the same phone record cleanly. What is known so far:

- The server keeps the audio as sent (16-bit PCM WAV, silence trimmed only), so the noise is in the capture.
- The page's capture path (getUserMedia → AudioWorklet → WAV) is clean in desktop Chrome: a test tone fed as a
  fake microphone comes back at 81 dB purity and silence stays at digital zero.
- On the affected phone the track is mono, 48 kHz, with `noiseSuppression`, `echoCancellation` and
  `autoGainControl` all off (the page asks for raw audio). The upload log line `upload <id> capture: ...`
  shows this per recording. Keeping the clearest of several channels (`pickChannel`) did not help.
- An earlier affected recording had weak 1–3 kHz speech, a strong tone near 1.6 kHz and a high noise floor.

Most likely cause (not yet confirmed on the phone): with `echoCancellation` off, Chrome on Android asks the phone
for its "voice recognition" microphone input. On some phones that input is an unprocessed or far-from-the-mouth
microphone, which fits weak 1–3 kHz speech, a steady tone and a high noise floor. With `echoCancellation` on, Chrome
uses the call path instead (the mouth microphone with the phone's own noise reduction), which is what most recording
apps sound like. `noiseSuppression` and `autoGainControl` are only the browser's software processing on top.

To compare on an affected phone, open `static/mictest.html` (for example `/voice/static/mictest.html`), read the same
sentence in each mode (raw, call mic, browser noise suppression, all processing on, and `MediaRecorder` with browser
defaults), and play them back. Each recording shows its background level, speech level, the gap between them and any
steady tone in the background; recordings stay on the phone. "Use in recorder" stores that mode for the recorder on
the phone, and a link with `?mic=raw|call|ns|all` sets it too. The upload log line now starts with `mode=...`. Once one
mode is clearly cleaner, set `MIC_DEFAULT` in `static/index.html` to it.

## Licenses — read before using commercially

| Component | License | Commercial use |
|---|---|---|
| This repo's code (see LICENSE) | MIT | yes |
| Bokhbat/mongolian-vits-tts (base TTS model) | Apache-2.0 | yes |
| Fine-tuned TTS weights (`tts-vits-round2` release, default) | Apache-2.0 | yes |
| MMS-TTS mon (`--backend mms`, optional, not downloaded by default) | **CC-BY-NC 4.0** | **no** |
| Common Voice Mongolian (fine-tuning data, `recording/script.tsv` sentences) | CC0 | yes |
| CMUdict (`third_party/cmudict`, English words) | BSD-2-Clause | yes |
| coqui-tts (VITS runtime) | MPL-2.0 | yes |
| FLEURS (evaluation only) | CC-BY 4.0 | — |

Rejected on license grounds: OronTTS (labelled MIT, but fine-tuned from F5-TTS v1 Base, whose
weights are CC-BY-NC). No permissively licensed Mongolian TTS of good quality existed, so this
repo fine-tunes the Apache VITS on CC0 speech (`tts/prep_cv_voices.py`, `tts/finetune_vits.py`)
and collects more with the volunteer recorder.

## Known limits

The commercial-safe voice is still being trained; MMS is clearer but non-commercial.
