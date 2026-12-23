# stt_bench

Which speech-to-text model should hear Luna's commands? This compares candidates on what the assistant
really gets: short pt-BR commands with hesitations, cut by luna-vad, with and without household noise.
Results: [RESULTS.md](RESULTS.md).

## What it says (2026-12-21, Ryzen 7 7800X3D, RTX 4070 Ti 12 GB)

- **Cohere Transcribe 2 (2B)** makes half the errors of the next one: 2.7% WER, 86% of the commands exact,
  and it loses the least in noise.
- **It does not need the GPU.** After a pause, as between real commands, it takes about 340 ms on the GPU and
  470 ms on the CPU. The GPU costs 4 GB of VRAM, and while the LLM is writing it goes up to 1.2 s; the CPU does
  not change, and costs 4 GB of RAM.
- **Cohere Transcribe 2 Nano** is the fast one: about 140 ms on the CPU, 1.1 GB of RAM, 5.7% WER.
- **Whisper large-v3 and turbo** are no better than the Nano here and wrote something in all 100 clips without
  speech. They are the only ones that always got "Djavan" right.
- **Parakeet v3** cannot be told the language: 15 of the 540 clips came out in Cyrillic. The pt-BR fine-tuning
  is not better than the original here.
- **Nemotron 3.5** almost never invents text in noise (1 of 100 clips), but misses far more words. Only its
  fp32 export was tried.
- **luna-stt**, the library in [`stt/`](..), is Cohere on the CPU plus the two things below: 2.2% WER with the
  2B and 5.1% with the Nano. `luna-stt` and `luna-stt-nano` use the names in `names.txt`.
- **What Cohere alone leaves to solve**: it writes something in 15 (2B) or 22 (Nano) of 100 clips without speech, and
  writes "Javan" for "Djavan". Clean and verbatim modes gave practically the same text.

## Candidates

The names ending in `-gpu` run on CUDA. All but Whisper go through
[parakeet-rs](https://github.com/altunenes/parakeet-rs) 0.5.0 and the same `ort` version as luna-vad, so they
can share its ONNX Runtime; Whisper goes through faster-whisper (int8_float16, beam 5). `download.py` pins the
revision of each one.

| candidate | model | weights | license of the weights |
|---|---|---|---|
| `cohere-2b-cpu`, `cohere-2b-gpu` | Cohere Transcribe 2 | int8, 3.1 GB | Apache-2.0 |
| `cohere-nano-clean`, `cohere-nano-verbatim`, `cohere-nano-gpu` | Cohere Transcribe 2 Nano, without / with fillers | int8, 0.7 GB | Apache-2.0 |
| `whisper-large-v3-gpu`, `whisper-turbo-gpu` | OpenAI Whisper large-v3 and its turbo version | fp16, 3.1 and 1.6 GB | MIT |
| `parakeet-v3` | NVIDIA Parakeet TDT 0.6B v3 | int8, 0.7 GB | CC BY 4.0 |
| `parakeet-ptbr` | the same, fine-tuned for pt-BR (TAGARELA) | int8, 0.7 GB | CC BY 4.0 |
| `nemotron-3.5` | NVIDIA Nemotron 3.5 ASR Streaming 0.6B, 560 ms chunks | fp32, 2.6 GB | OpenMDW-1.1 |

`luna-stt` and `luna-stt-nano` use the two Cohere weights above, through `../../target/release/luna_stt.exe`.

## How luna-stt's limits were chosen

Both on these recordings, so they are optimistic.
- **Names** (6 nats): "Djavan" costs 2.3 to 4.8 nats against "Javan", over the 18 clips and both models. Among 134
  clips and a list full of lookalikes, the nearest wrong name cost 7.5 ("Sara" for "sala", with voices behind) and
  the next one 13.
- **Confidence** (0.7): of the 15 noise clips the 2B wrote something for, 4 stay above it (Nano: 5 of 22). Below it
  are 1 of the 540 commands with the 2B and 3 with the Nano, all of them already wrong.

## Running it

Needs [uv](https://docs.astral.sh/uv/), Rust and release builds of [`vad/`](../../vad), which cuts the clips, and of
[`stt/`](..), for the `luna-stt` candidates (`cargo build --release --workspace` in the root).

```
cd stt_bench
uv sync
cargo build --release --manifest-path runner/Cargo.toml
uv run python download.py            # 12.6 GB into ../../models/
copy paths.example.toml paths.toml   # then fill in where the recordings and noises are
uv run python prepare.py             # clips into data/
uv run python run.py accuracy
uv run python run.py latency         # leave the computer alone meanwhile
uv sync --project gpu_ort            # from here on, only for the GPU: CUDA libraries, 4 GB
uv sync --project gpu_whisper
uv run python run.py accuracy gpu
uv run python run.py latency gpu
uv run python run.py llm gpu         # needs Ollama and the model named in run.py
uv run python score.py               # tables, and RESULTS.md
uv run pytest                        # needs none of the above but uv sync: no recordings, no models
```

`prepare.py` checks that it has everything before it starts, and builds the clips in `data.new/`, which takes the
place of `data/` only when it is whole: if it stops halfway, the old clips are still there. The lists (`data/*.jsonl`)
name each clip relative to `data/`, so the folder can be moved. The lists made before that have full paths; `run.py`
looks for their clips in `data/` too.

## How it measures

- **Commands**: 60 recordings (30 sentences, 2 takes, one speaker, headset). luna-vad cuts the clean
  recording (300 ms before the speech, 100 ms after); that cut is used clean and mixed with home noise
  (DEMAND), music and noise (MUSAN) and restaurant voices (WHAM) at 10 and 5 dB. The level of the speech
  ignores its pauses. The noise of each clip is fixed by a seed.
- **WER**: word errors over words, after `normalize.py`: case, punctuation, digits against spelled numbers,
  hours, `%`, a few spelling variants ("TV"/"tevê", "pra"/"para"). Accents count; a column shows WER without
  them. A hesitation may be written, dropped, or dropped with its restart ("da é da rua", "da da rua",
  "da rua"): the fairest one counts, for every candidate.
- **What was said**: people do not read a prompt word for word. Where Cohere, Parakeet v3 and Nemotron all
  heard the same other wording in the clean recording ("uns 5 minutos" for
  "5 minutos", say), that wording is accepted too. It touches 10 of the 60 recordings, and not names: "Javan" for "Djavan" stays an error.
- **Exact**: commands with no error at all.
- **95% interval**: bootstrap over the sentences, since takes and noises of one sentence are not independent.
  An interval of the difference that contains 0 means this set cannot tell the two apart.
- **No speech**: noise only; every word is invented.
- **Common Voice, MLS**: other speakers, read speech. Some candidates trained on them, so they are a sanity
  check and do not decide.
- **Speed**: from samples in memory to text; 20 clean commands, each the median of 3 runs, after a warm-up.
  "After a pause" is the closest to real use: one run, 8 s after the previous one, when the GPU has lowered its
  clocks and has not seen a clip of that length. Nemotron is timed over the whole clip, though in the assistant it would work while the person speaks.

- **VRAM**: the highest use of the whole GPU minus what the desktop used before; Windows does not tell it per
  process, so take it as approximate.
- **Next to the LLM**: the LLM is loaded first, then the STT. Its tokens per second are those of the answers it
  wrote while the STT loaded and transcribed without rest, which is worse than real use.

What it does not show: other speakers and microphones with real commands, far-field audio, and commands full
of names and English terms, which these 30 sentences barely have.
