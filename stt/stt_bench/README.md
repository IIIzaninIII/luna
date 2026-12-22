# stt_bench

Which speech-to-text model should hear Luna's commands? This compares candidates on what the assistant
really gets: short pt-BR commands with hesitations, cut by luna-vad, with and without household noise.
Results: [RESULTS.md](RESULTS.md).

## What the first round says (2026-12-21, Ryzen 7 7800X3D)

- **Cohere Transcribe 2 Nano** makes the fewest errors (5.7% WER, 2.6% clean) and loses the least in noise.
  Four threads are enough: about 140 ms per command and 1.1 GB of RAM.
- **Parakeet v3** is a little faster (116 ms) and close in clean audio (3.4%), but it cannot be told the
  language: 15 of the 540 clips came out in Cyrillic.
- **Parakeet pt-BR** is not better than the original here.
- **Nemotron 3.5** almost never invents text in noise (1 of 100 clips), but misses three times as many words
  as the Nano. Only its fp32 export was tried.
- **Left to solve with the Nano**: it writes something in 22 of 100 clips without speech, and no candidate
  reliably gets "Djavan" right. Its clean and verbatim modes gave practically the same text.

## Candidates

All run on the CPU, through [parakeet-rs](https://github.com/altunenes/parakeet-rs) 0.5.0 and the same `ort`
version as luna-vad, so they can share its ONNX Runtime. `download.py` pins the revision of each one.

| candidate | model | weights | license of the weights |
|---|---|---|---|
| `cohere-nano-clean`, `cohere-nano-verbatim` | Cohere Transcribe 2 Nano, without / with fillers | int8, 0.7 GB | Apache-2.0 |
| `parakeet-v3` | NVIDIA Parakeet TDT 0.6B v3 | int8, 0.7 GB | CC BY 4.0 |
| `parakeet-ptbr` | the same, fine-tuned for pt-BR (TAGARELA) | int8, 0.7 GB | CC BY 4.0 |
| `nemotron-3.5` | NVIDIA Nemotron 3.5 ASR Streaming 0.6B, 560 ms chunks | fp32, 2.6 GB | OpenMDW-1.1 |

## Running it

Needs [uv](https://docs.astral.sh/uv/), Rust and a release build of luna-vad.

```
cd stt_bench
uv sync
cargo build --release --manifest-path runner/Cargo.toml
uv run python download.py            # 4.7 GB into models/
copy paths.example.toml paths.toml   # then fill in where the recordings and noises are
uv run python prepare.py             # clips into data/
uv run python run.py accuracy
uv run python run.py latency         # leave the computer alone meanwhile
uv run python score.py               # tables, and RESULTS.md
uv run pytest
```

## How it measures

- **Commands**: 60 recordings (30 sentences, 2 takes, one speaker, headset). luna-vad cuts the clean
  recording (300 ms before the speech, 100 ms after); that cut is used clean and mixed with home noise
  (DEMAND), music and noise (MUSAN) and restaurant voices (WHAM) at 10 and 5 dB. The level of the speech
  ignores its pauses. The noise of each clip is fixed by a seed.
- **WER**: word errors over words, after `normalize.py`: case, punctuation, digits against spelled numbers,
  hours, `%`, a few spelling variants ("TV"/"tevê", "pra"/"para"). Accents count; a column shows WER without
  them. A hesitation may be written, dropped, or dropped with its restart ("do é do quarto", "do do quarto",
  "do quarto"): the fairest one counts, for every candidate.
- **What was said**: people do not read a prompt word for word. Where Cohere, Parakeet v3 and Nemotron all
  heard the same other wording in the clean recording ("em uns 23 graus"), that wording is accepted too.
  It touches 10 of the 60 recordings, and not names: "Javan" for "Djavan" stays an error.
- **Exact**: commands with no error at all.
- **95% interval**: bootstrap over the sentences, since takes and noises of one sentence are not independent.
  An interval of the difference that contains 0 means this set cannot tell the two apart.
- **No speech**: noise only; every word is invented.
- **Common Voice, MLS**: other speakers, read speech. Some candidates trained on them, so they are a sanity
  check and do not decide.
- **Speed**: from samples in memory to text; 20 clean commands, each the median of 3 runs, after a warm-up.
  Nemotron is timed over the whole clip, though in the assistant it would work while the person speaks.

What it does not show: other speakers and microphones with real commands, far-field audio, and commands full
of names and English terms, which these 30 sentences barely have.
