# luna-wakeword

[![CI](https://github.com/IIIzaninIII/luna-wakeword/actions/workflows/ci.yml/badge.svg)](https://github.com/IIIzaninIII/luna-wakeword/actions/workflows/ci.yml)

Voice trigger for **"ei luna"** ("hey Luna" in Brazilian Portuguese), for a local assistant that listens
24 hours a day on Windows. The model is built on [livekit-wakeword](https://github.com/livekit/livekit-wakeword)
and was trained on three sources:
- synthetic voices;
- local pt-BR TTS;
- real recordings of the author.

It runs on a custom Rust engine ([`luna_engine`](https://github.com/IIIzaninIII/luna)), which uses about 13 MB of RAM and less than 0.1% of the CPU.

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
| `models/` | `ei_luna_r2.onnx`: the streaming model in use (7.4 MB). `ei_luna_r2_micro_audio.onnx`: micro model for the cascade, takes audio. `ei_luna_r2_micro.onnx`: the same micro model in livekit's format, takes log-mels. |
| `train/` | `train_standard.py`: standard model, from the Parquet datasets. `train_micro.py`: distills the micro model from the standard one. `export_micro_audio.py`: exports the micro model with the log-mel built in. Evaluations and reports for each version. `compare_sherpa.py`: baseline against sherpa-onnx keyword spotting. |
| `collect/` | `record.py`: guided recording, with an on-screen prompt every 4 s. `cut.py`: cuts the utterances and builds the training Parquet dataset. |
| `tts/` | Synthetic pt-BR speech generation (Piper, Kokoro, XTTS-v2 and F5-TTS) and Parquet building. |
| `verifier/` | Second-stage experiment: owner's voice (CAM++) and text check (Whisper). Not put into use. See `verifier/RESULTS.md`. |
| `mining/` | `label.py`: labels the triggers saved by `luna_engine --mine` (in `luna`) as correct or false. |

## Quick start

The program that runs this model, `luna_engine`, lives in [luna](https://github.com/IIIzaninIII/luna) since
2026-12-21, with its history, together with the command cutting and the speech to text. To use "ei luna", install it
from there: `install.ps1` downloads the model from this repository. For the wake word alone, run
`luna_engine.exe --mic`.

The zips on the [releases page](https://github.com/IIIzaninIII/luna-wakeword/releases) (up to v0.1.1) are the engine
as it was before, ready to run with the model.

Models trained here run with `luna_engine --model X.onnx`, and so do other livekit-wakeword `.onnx` models. The
engine gives the same scores as livekit-wakeword's Python runtime; the comparison is in luna's
[`engine/REPORT.md`](https://github.com/IIIzaninIII/luna/blob/main/engine/REPORT.md). In the reports of this
repository, the paths that start with `engine\` are there too.

## Training your own

The scripts in `train/` repeat `livekit-wakeword train` with extra datasets. To use them:
1. install livekit-wakeword 2.2 (`uv`);
2. generate the synthetic dataset with `livekit-wakeword setup`;
3. record and cut your own utterances with `collect/`.

On Windows, pass the Parquet datasets by **relative** path. With an absolute path, livekit's `load_clipsets`
writes its cache over the folder and deletes the Parquet.

The scripts expect this repository to sit next to the engines' folders (`livekit-wakeword/`, `luna/`, and the earlier
`treino/` runs and `fontes/` test recordings); those are not part of this repository. Spoken phrases,
recording session ids (`perto`, `baixo`, `tv_alta`, …) and those external file names stay in Portuguese.

## Privacy

No audio goes into this repository: no recordings, no clips, no voice enrollment, no mined clips.
The models only hold the trained weights.

## License

Apache 2.0 (see `LICENSE` and `NOTICE`). The pre-trained encoders come from livekit-wakeword, also
Apache 2.0. Part of the synthetic training speech came from XTTS-v2, whose license (Coqui Public Model
License) only allows non-commercial use. Keep that in mind before using the models commercially.
