# luna-wakeword

[![CI](https://github.com/IIIzaninIII/luna-wakeword/actions/workflows/ci.yml/badge.svg)](https://github.com/IIIzaninIII/luna-wakeword/actions/workflows/ci.yml)

Voice trigger for **"ei luna"** ("hey Luna" in Brazilian Portuguese), for a local assistant that listens
24 hours a day on Windows. The model is built on [livekit-wakeword](https://github.com/livekit/livekit-wakeword)
and was trained on three sources:
- synthetic voices;
- local pt-BR TTS;
- real recordings of the author.

It runs on a custom Rust engine (`luna_engine`), which uses about 13 MB of RAM and less than 0.1% of the CPU.

## Results of the model in use (`models/ei_luna_r2.onnx`, threshold 0.45)

| test | result | goal |
|---|---|---|
| False alarms over 16.4 h of Portuguese speech (MLS pt) | **0.06 per hour** | ≤ 0.1 |
| "ei luna" near the microphone | **20/20** | ≥ 19/20 |
| "ei luna" with the TV on | **17/20** | ≥ 17/20 |
| Confusables ("ei lua", "ei lona", "ei lula", "aluna"…) | **0/19** | 0 |
| Held-out real recordings, never used in training | **98%** (126/129) | ≥ 95% |

For comparison, sherpa-onnx's off-the-shelf keyword spotter (English, no training) catches at best 10/20 near the microphone and 0/20 with the TV on, with 0.12 false alarms per hour; see `train/sherpa_baseline/RESULTS.md`.

Measured with a headset (Astro A50). A very quiet voice still fails. The full history of the models (v1,
v2_tts, r1, r2 and micro) is in the `RESULTS.md` of each folder under `train/`.

## Layout

| folder | contents |
|---|---|
| `engine/` | Rust engine, with WASAPI capture and a 1-thread ONNX Runtime. Modes: microphone, WAV file and stdin/JSON protocol. It also has the micro → standard cascade and trigger mining. See `engine/REPORT.md`. |
| `models/` | `ei_luna_r2.onnx`: the streaming model in use (7.4 MB). `ei_luna_r2_micro_audio.onnx`: micro model for the cascade, takes audio. `ei_luna_r2_micro.onnx`: the same micro model in livekit's format, takes log-mels. |
| `train/` | `train_standard.py`: standard model, from the Parquet datasets. `train_micro.py`: distills the micro model from the standard one. `export_micro_audio.py`: exports the micro model with the log-mel built in. Evaluations and reports for each version. `compare_sherpa.py`: baseline against sherpa-onnx keyword spotting. |
| `collect/` | `record.py`: guided recording, with an on-screen prompt every 4 s. `cut.py`: cuts the utterances and builds the training Parquet dataset. |
| `tts/` | Synthetic pt-BR speech generation (Piper, Kokoro, XTTS-v2 and F5-TTS) and Parquet building. |
| `verifier/` | Second-stage experiment: owner's voice (CAM++) and text check (Whisper). Not put into use. See `verifier/RESULTS.md`. |
| `mining/` | `label.py`: labels the triggers saved by `luna_engine --mine` as correct or false. |

## Quick start

**Ready to run:** download the zip from the [releases page](https://github.com/IIIzaninIII/luna-wakeword/releases),
unzip it and run `luna_engine.exe --list`, then `luna_engine.exe --mic`. It already has `onnxruntime.dll`
and the models next to the exe.

**From source:** you need Rust (stable) and an `onnxruntime.dll` (the Python `onnxruntime` package ships one).

```powershell
cd engine
cargo build --release
.\target\release\luna_engine.exe --list
.\target\release\luna_engine.exe --mic --threshold 0.45 --ort C:\path\to\onnxruntime.dll
```

By default the engine loads `models/ei_luna_r2.onnx` from next to the exe or from this repository. It looks
for `onnxruntime.dll` in `--ort`, then `ORT_DYLIB_PATH`, then the exe folder, then a `livekit-wakeword`
venv next to this repository.

Other options:
- `--wav file.wav` analyzes a file offline;
- `--micro ..\models\ei_luna_r2_micro_audio.onnx` turns on the cascade (see `train/ei_luna_r2_micro/RESULTS.md`);
- `--comando` cuts the spoken command after each detection with Silero VAD + Smart Turn v3.2, from
  [luna-vad](https://github.com/IIIzaninIII/luna-vad) (JSON lines and a WAV per command in `comandos\`;
  the models are found in a `luna-vad` checkout next to this repository, or with `--vad-model`/`--turn-model`); `--cascata` keeps Silero always on in front of the wake-word model
  (see "Command cutting" in `engine/REPORT.md`);
- `--help` shows them all.

## How `luna_engine` relates to livekit-wakeword

`luna_engine` runs the same computation as livekit-wakeword's Python runtime, so it gives the same scores.
Only the part around the model was rewritten in Rust:

| part | livekit-wakeword (Python) | `luna_engine` (Rust) |
|---|---|---|
| The math (mel spectrogram, embedding, classifier) | ONNX Runtime | the same ONNX Runtime: it loads the same `onnxruntime.dll` |
| The model | a `.onnx` file | the same file: `ei_luna_r2.onnx` was trained and exported with livekit-wakeword |
| The streaming loop (`_Stream` in `model.py`) | Python | ported to Rust: 1280-sample (80 ms) blocks, `int16 / 32768`, state fed back through `<name>_out`, starts from zeros warmed up with 2 s of silence |
| Trigger rule | threshold + 2 s minimum interval | the same |
| Around it | none | microphone capture (WASAPI) and 48→16 kHz resampling, reconnection when the microphone drops, low priority and EcoQoS, the micro → standard cascade, trigger mining (`--mine`), the stdin/JSON protocol |

Measured on the four old T4 recordings, the per-frame difference from livekit in Python is at most 2.9e-8,
and the detections are identical at 10 thresholds from 0.1 to 0.95 (`engine/REPORT.md`). From the microphone at 48 kHz,
the engine converts the resampled audio to int16, and Python keeps it as float. That gives a per-frame difference of up to 0.02,
with the same detections.

What changes is the cost of listening all day, because there is no Python interpreter and none of its
libraries (same audio fed in real time for 60 s, same model):

| | working set | private memory | CPU (% of one core) | threads |
|---|---|---|---|---|
| livekit-wakeword in Python (economical ONNX settings) | 79.7 MB | 536 MB | 2.97% | 20 |
| `luna_engine --protocol` | 12.6 MB | 27.2 MB | 0.57% | 3 |

So livekit-wakeword is the tool used to **train and evaluate** models, and `luna_engine` is what **runs**
them. Other livekit-wakeword `.onnx` models run with `--model` too, as long as livekit keeps the same model
format; a new format would need the engine updated.

## Training your own

The scripts in `train/` repeat `livekit-wakeword train` with extra datasets. To use them:
1. install livekit-wakeword 2.2 (`uv`);
2. generate the synthetic dataset with `livekit-wakeword setup`;
3. record and cut your own utterances with `collect/`.

On Windows, pass the Parquet datasets by **relative** path. With an absolute path, livekit's `load_clipsets`
writes its cache over the folder and deletes the Parquet.

The scripts expect this repository to sit next to the engines' folders (`livekit-wakeword/`, and the earlier
`treino/` runs and `fontes/` test recordings); those are not part of this repository. Spoken phrases,
recording session ids (`perto`, `baixo`, `tv_alta`, …) and those external file names stay in Portuguese.

## Privacy

No audio goes into this repository: no recordings, no clips, no voice enrollment, no mined clips.
The models only hold the trained weights.

## License

Apache 2.0 (see `LICENSE` and `NOTICE`). The pre-trained encoders come from livekit-wakeword, also
Apache 2.0. Part of the synthetic training speech came from XTTS-v2, whose license (Coqui Public Model
License) only allows non-commercial use. Keep that in mind before using the models commercially.
