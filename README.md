# mn-tts: Mongolian text to speech, and a volunteer voice recorder

Cyrillic text → speech, light enough to run on a server CPU or in the visitor's browser, plus a
phone-first web recorder that collects CC0 voice recordings from volunteers to train it further.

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

Two scripts also need [mn-stt](https://github.com/almas/mn-stt), the Mongolian speech recognition:
`tts/eval_roundtrip.py` and `recorder/sync_volunteers.py`. Check it out next to this repo (`../mn-stt`)
or set `MN_STT_DIR` to its folder.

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
[release of this repo](https://github.com/almas/mn-tts/releases/tag/tts-vits-round2)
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
- **Serving:** the recorder serves `dist/` under `/tts/` (env `REC_TTS_DIR`, versioned folders such as `v1/`, and mn-stt's browser bundle as `stt/`). It sends CORS headers for `*.blogmn.net` and gzipped copies; engines and models are immutable, the loaders (`mntts.js`, `stt/mnstt.js`) and pages are `no-cache`. blogmn.net loads it from `https://www.blogmn.net/voice/tts/v1/mntts.js`.


## Server-side TTS (`recorder/tts_cpu.py`)

Phones that cannot make the voice quickly enough ask the server instead: `recorder/tts_cpu.py`
reads with the same browser model on CPU (same pace, tempo and gaps as `engine.js`), and
`recorder/mnvoice-ttsd.service` runs it as a low-priority systemd unit.
`tools/premake_tts.py` and `tools/mascot_voices.py` use it to make stored recordings ahead of time.

The blog asks for the sound as it is made (`POST /synth?stream=1`): it arrives in HTTP/1.1 chunks,
closed by the empty chunk that says all of it arrived, so a stream that broke in the middle is an
error on the blog's side and never becomes a half recording. Such a request may carry
`{"save": url}` — an address that job may post its finished recording to. Every streamed rendering
is spooled to disk as it goes; if the blog's side of the stream breaks (its ffmpeg died, it
restarted, its reader hung up before the audio was usable), the rest of the sentences are made
anyway and the complete WAV is sent there, so a post gets its recording without a browser waiting
for one. Only hosts listed in `TTS_SAVE_HOSTS` (default `blogmn.net,www.blogmn.net`) are posted to;
the address carries a token the blog gave for that job only.

## Volunteer voice recorder (`recorder/`)

A phone-first web wizard for collecting CC0 voice recordings, so the TTS can be
trained on voices that are free for any use.

- `recorder/main.go`: Go server, standard library only, one static binary.
  Volunteers get a private resume link (`?t=token`, no passwords). Each upload is
  checked for length, clipping, loudness and noise, and optionally re-transcribed
  by the STT service from [mn-stt](https://github.com/almas/mn-stt) (`REC_STT_URL`) so misread sentences are caught at once.
- `recorder/static/index.html`: the wizard. Screens are intro, CC0 consent (18+),
  profile, the resume link, mic test 1 (room noise + one-sentence level calibration),
  mic test 2 (capture modes), then read and record.
  Audio is captured as lossless 16-bit WAV
  in the browser. Keyboard: Space records, arrow keys move.
- `recording/script.tsv`: 4,834 sentences from Common Voice (CC0), ordered so
  the first ~600 cover all common sound units, plus 40 loanword/number sentences.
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

### Noisy recordings on some phones (handled by the mic test steps)

Recordings made on an Android phone (Chrome) play back with noise and sound odd, while other recording apps on
the same phone record cleanly. What is known so far:

- The server keeps the audio as sent (16-bit PCM WAV, silence trimmed only), so the noise is in the capture.
- The page's capture path (getUserMedia → AudioWorklet → WAV) is clean in desktop Chrome: a test tone fed as a
  fake microphone comes back at 81 dB purity and silence stays at digital zero.
- On the affected phone the track is mono, 48 kHz, with `noiseSuppression`, `echoCancellation` and
  `autoGainControl` all off (the page asks for raw audio). The upload log line `upload <id> capture: ...`
  shows this per recording. Keeping the clearest of several channels (`pickChannel`) did not help.
- An earlier affected recording had weak 1–3 kHz speech, a strong tone near 1.6 kHz and a high noise floor.

Cause: with `echoCancellation` off, Chrome on Android asks the phone for its "voice recognition" microphone input.
On some phones that input is an unprocessed or far-from-the-mouth microphone, which fits weak 1–3 kHz speech, a
steady tone and a high noise floor. With `echoCancellation` on, Chrome uses the call path instead (the mouth
microphone with the phone's own noise reduction). `noiseSuppression` and `autoGainControl` are only the browser's
software processing on top. On the affected phone the raw mode was noisy and the other modes recorded cleanly.

Fix: after the profile, the recorder goes one screen at a time: the private link to come back later, mic test 1
(the room noise check, 5 seconds of silence, then one calibration sentence whose level is fixed for the whole
session), then mic test 2, where the volunteer reads one
sentence in each capture mode (`raw`, `call`, `ns`, `all`, `mr`), plays them back one after another and picks the
cleanest by radio; "Үргэлжлүүлэх ▶" starts the recording with that mode. `mr` (Горим 5) asks for no constraints
at all — the phone's default audio chain, the way most apps record — but it is still captured through the same
lossless pipeline, so the upload stays an uncompressed WAV. Each take shows its background level, speech level,
the gap between them, any steady tone and the peak level.
The choice is kept in the browser (`localStorage` `mnvoice_mic`), a link with `?mic=raw|call|ns|all|mr` sets it
too, and returning volunteers go through both mic test steps again each time they continue. `MIC_DEFAULT`
(`call`) is used only before a choice is made. The upload log line starts with `mode=...`.
On the room/mic/record screens a fixed bar at the top always shows the level meter and the sentence being read.

Level: the capture gain (`localStorage` `mnvoice_gain`, 0.2-4×, a WebAudio gain node in front of the capture) is
set once, in the room check: after the 5 s of silence the volunteer reads one calibration sentence, and the gain
that brings its speech (p95 of frame levels, raw) to `AUTO_TARGET_DB` (-18 dBFS) is used, capped so the boosted
room floor stays at or below `AUTO_NOISE_CAP_DB` (-45 dBFS) and the predicted peak below `AUTO_PEAK_DB`
(-2 dBFS). Every later take — mic test 2 and the real recordings — uses that same fixed gain and nothing touches
the level mid-session; a manual level screen and per-take automatic adjusting were both tried and rejected on
real phones, so being too loud/quiet is corrected by the volunteer (distance, voice). The gain is baked into the
WAV, sent to the server as `gain` and undone before the noise gate.

A take stops by itself once it goes quiet, instead of waiting for the volunteer to press stop: after at least one
frame above `SILENCE_DB` (-42 dBFS, which is above any room that passes the room check and below normal speech),
1.5 s without such a frame ends the recording (`SILENCE_MS`, the same rule for mic test 2 takes and real
recordings). If nothing is said at all for 4 s (`SILENCE_START_MS`), the take stops too.

Two checkboxes on the record screen drive the hands-free loop: "Хадгалсны дараа шууд дараагийн өгүүлбэр рүү
шилжих" advances after a saved take, and "Автоматаар бичиж эхлэх" starts the next take by itself after a
preparation delay of 2-15 s (number field, default 4; `localStorage` `mnvoice_autorec`, `mnvoice_autorec_n`).
It is armed only for sentences that are not recorded yet, and any manual press, navigation or unchecking
cancels the countdown.

Noise is checked strictly because a noisy take is useless for TTS. The room check runs before every session (also for
returning volunteers) and only lets the volunteer continue when the median 50 ms level of 5 s of silence is below
`REC_ROOM_MAX_DB` (default -55 dBFS). An upload whose quietest 10% of 50 ms frames is above `REC_MAX_NOISE_DB`
(default -50 dBFS) is not saved, and "save anyway" is not offered for it. Both are environment settings of the
recorder service. `static/mictest.html` is the same comparison as a standalone page that
also includes `MediaRecorder` with browser defaults.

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
