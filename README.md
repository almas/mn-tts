# mn-voice-ocr — Mongolian TTS, speech recognition, and traditional-script OCR

Three local tools, one Python env, one CLI, one web UI.

| Tool | What it does | Engine | Measured |
|---|---|---|---|
| **STT** `stt/mnstt.py` | Mongolian speech → Cyrillic text, any length, SRT timestamps | BuzzASR/mongolian (Whisper-large-v3 fine-tune) on CTranslate2 int8, Silero VAD chunking | FLEURS test, 300 distinct sentences: **CER 8.6%, WER 22.9%**, 30× faster than real time on one RTX 3090; 7.8-min long-form file: CER 10.3% |
| **TTS** `tts/mntts.py` | Cyrillic text → speech; numbers, dates, times, %, ₮, acronyms and English words normalized | Mongolian VITS (Apache-2.0, default), being fine-tuned on CC0 Common Voice; MMS-TTS optional (non-commercial) | Round-trip intelligibility (TTS → STT CER, 25 FLEURS sentences): VITS base 41% → **19%** after a first CC0 fine-tune and lower sampling noise; MMS 11.6% |
| **OCR** `ocr/mnocr.py` | Image of vertical traditional script → Unicode text; page → columns → lines | CRNN-CTC trained here on synthetic renders of 304k real lines + 207k-word lexicon correction | *training; final numbers below when done* |

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup.sh                 # downloads models + fonts (WITH_MMS=1 adds the NC voice)
python cli.py tts "Сайн байна уу? 2026 оны 12-р сарын 17." -o out.wav
python cli.py stt recording.mp3 --srt > recording.srt
python cli.py ocr page.png            # --layout column|line, --json for boxes
python app.py                         # web UI on http://127.0.0.1:7860 (MN_HOST / MN_PORT)
```

Add `--cpu` to run without a GPU (STT on CPU is slower but works). Any audio/video
format is accepted (ffmpeg, bundled through imageio-ffmpeg if none is installed).

## Licenses — read before using commercially

| Component | License | Commercial use |
|---|---|---|
| This repo's code (MIT, see LICENSE) | MIT | yes |
| BuzzASR/mongolian (STT) | MIT (base Whisper: MIT) | yes |
| Silero VAD, CTranslate2 | MIT | yes |
| MMS-TTS mon (`--backend mms`, optional, not downloaded by default) | **CC-BY-NC 4.0** | **no** |
| Bokhbat/mongolian-vits-tts (base TTS model) | Apache-2.0 | yes |
| Fine-tuned TTS weights (`tts-vits-round2` release, default) | Apache-2.0 | yes |
| Common Voice Mongolian (TTS fine-tuning data, `recording/script.tsv` sentences) | CC0 | yes |
| CMUdict (`third_party/cmudict`, English words in TTS) | BSD-2-Clause | yes |
| coqui-tts (VITS runtime) | MPL-2.0 | yes |
| OCR training text: FineWeb-2 `und_Mong` | ODC-By 1.0 | yes (attribution); text is not redistributed |
| OCR fonts: Noto Sans Mongolian, Mongol Qagan/Tolbo/Sudar | OFL-1.1 | yes |
| gege-converter (Cyrillic → script, used for extra text) | MIT | yes |
| FLEURS (evaluation only) | CC-BY 4.0 | — |

Rejected on license grounds: OronTTS (labelled MIT, but fine-tuned from F5-TTS v1
Base, whose weights are CC-BY-NC). No permissively licensed Mongolian TTS of
good quality existed, so this repo fine-tunes the Apache VITS on CC0 speech
(`tts/prep_cv_voices.py`, `tts/finetune_vits.py`) and collects more with the
volunteer recorder below. Trained weights are attached to GitHub releases.

## How each tool works

**STT.** Audio is decoded to 16 kHz mono. Files longer than 28 s are cut at
pauses (Silero VAD) into ≤28 s chunks, batched through Whisper. BuzzASR replaced
Whisper's tokenizer, so its special-token ids differ from stock Whisper;
`stt/fix_ct2_vocab.py` patches the CTranslate2 conversion accordingly
(re-run it after any re-conversion).

**TTS.** `tts/textnorm.py` expands numbers with correct attributive forms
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

**OCR.** A vertical column rotated 90° counter-clockwise reads left-to-right,
exactly as the font shapes text horizontally, so the recognizer is a horizontal
line model (height 48). `ocr/render.py` renders real text (FineWeb-2 web text in
Unicode script, song lyrics, novel prose converted with gege-converter) in 4
fonts with heavy augmentation: stroke weight, skew, wobble, paper texture,
neighbouring-column bleed, blur, noise, JPEG, low resolution, inversion. Pages
are binarized, columns found from the vertical ink profile (touching columns
split at profile minima, blocks split at large gaps), then read left to right.
Finally `ocr/lexicon.py` fixes letters that print identically in some positions
(o/u, ö/ü, t/d, medial a/e, …) by choosing the most frequent real word with the
same visual skeleton. Each column in `--json` output keeps the `raw` reading too.

## Evaluation scripts

```bash
python stt/eval_fleurs.py --n 300                 # STT CER/WER on FLEURS
python tts/eval_roundtrip.py --backend mms --n 25 # TTS → STT round trip
python ocr/make_pages.py --n 40                   # synthetic vertical pages + ground truth
python ocr/eval_pages.py models/ocr/best.pt       # end-to-end page CER
```

## Retraining the OCR

```bash
python ocr/corpus.py            # lines + charset from data/fineweb2 (hf download HuggingFaceFW/fineweb-2 --repo-type dataset --include "data/und_Mong/*")
python ocr/lexicon.py build
CUDA_VISIBLE_DEVICES=2 python ocr/train.py --steps 60000 --workers 72
```

## Known limits

- **OCR** has only been measured on synthetic pages. Real scans (old books,
  handwriting, decorative fonts, Menksoft-era print) will score worse; two font
  families give limited style variety. More OFL fonts or a few hundred
  hand-checked real lines would help most.
- **TTS**: the commercial-safe voice is still being trained; MMS is clearer but non-commercial.
- **STT** outputs digits for numbers and follows FLEURS spelling conventions;
  abbreviations are sometimes spelled out (АНУ → Америкийн Нэгдсэн Улс).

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

## Volunteer voice recorder (`recorder/`)

A phone-first web wizard for collecting CC0 voice recordings, so the TTS can be
trained on voices that are free for any use.

- `recorder/main.go`: Go server, standard library only, one static binary.
  Volunteers get a private resume link (`?t=token`, no passwords). Each upload is
  checked for length, clipping, loudness and noise, and optionally re-transcribed
  by the STT service (`REC_STT_URL`) so misread sentences are caught at once.
- `recorder/static/index.html`: the wizard. Screens are intro, CC0 consent (18+),
  profile, mic check, then read and record. Audio is captured as lossless 16-bit WAV
  in the browser. Keyboard: Space records, arrow keys move.
- `recording/script.tsv`: 4,834 sentences from Common Voice (CC0), ordered so
  the first ~600 cover all common sound units, plus 40 loanword/number sentences.
- `recorder/stt_service.py`: tiny FastAPI STT endpoint for the upload check.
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

Next things to try: record with the browser's processing on (`noiseSuppression`/`autoGainControl`, as most apps
do) and compare; compare with `MediaRecorder` output; add a small test page that records the same sentence under
several constraint sets and plays them back side by side.
