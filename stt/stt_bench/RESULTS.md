# Results

Written by `score.py`; how it was measured is in README.md.

## Commands (540 clips: 60 recordings of 30 sentences, 9 conditions)

| candidate | WER | 95% interval | difference to luna-stt | WER clean | exact | exact clean | WER without accents | CER |
|---|---|---|---|---|---|---|---|---|
| luna-stt | 2.2% | 1.2–3.2 | — | 1.0% | 89% | 93% | 2.2% | 1.0% |
| cohere-2b-cpu | 2.7% | 1.3–4.4 | -0.1 to +1.6 | 1.6% | 86% | 90% | 2.7% | 1.1% |
| cohere-2b-gpu | 2.7% | 1.3–4.4 | -0.1 to +1.6 | 1.6% | 86% | 90% | 2.7% | 1.1% |
| luna-stt-nano | 5.1% | 3.2–7.4 | +1.2 to +4.9 | 2.1% | 77% | 88% | 5.1% | 2.2% |
| cohere-nano-gpu | 5.5% | 3.3–8.0 | +1.4 to +5.5 | 2.1% | 76% | 88% | 5.4% | 2.2% |
| cohere-nano-clean | 5.7% | 3.5–8.3 | +1.5 to +5.9 | 2.6% | 75% | 87% | 5.6% | 2.3% |
| cohere-nano-verbatim | 5.8% | 3.5–8.4 | +1.6 to +6.0 | 2.6% | 75% | 87% | 5.7% | 2.3% |
| whisper-large-v3-gpu | 6.5% | 4.4–9.0 | +2.5 to +6.7 | 2.9% | 74% | 85% | 6.4% | 3.2% |
| whisper-turbo-gpu | 6.6% | 3.9–10.1 | +1.9 to +7.7 | 2.9% | 74% | 85% | 6.6% | 2.9% |
| parakeet-v3 | 8.0% | 4.9–11.7 | +3.0 to +9.2 | 3.4% | 71% | 85% | 8.0% | 4.3% |
| parakeet-ptbr | 10.3% | 6.2–15.0 | +4.2 to +12.6 | 5.5% | 66% | 72% | 10.0% | 4.9% |
| nemotron-3.5 | 17.1% | 12.5–22.1 | +10.5 to +19.8 | 11.6% | 49% | 58% | 16.6% | 8.6% |

### WER by condition

| candidate | clean | home_10 | home_5 | music_10 | music_5 | noise_10 | noise_5 | voices_10 | voices_5 |
|---|---|---|---|---|---|---|---|---|---|
| luna-stt | 1.0 | 1.0 | 1.6 | 1.3 | 2.4 | 1.0 | 3.4 | 2.4 | 5.5 |
| cohere-2b-cpu | 1.6 | 1.6 | 2.4 | 1.8 | 2.9 | 1.6 | 3.7 | 2.9 | 6.1 |
| cohere-2b-gpu | 1.6 | 1.6 | 2.4 | 1.8 | 2.9 | 1.6 | 3.7 | 2.9 | 6.1 |
| luna-stt-nano | 2.1 | 3.4 | 3.9 | 4.2 | 7.8 | 4.9 | 6.0 | 4.7 | 8.9 |
| cohere-nano-gpu | 2.1 | 3.7 | 4.5 | 5.2 | 8.4 | 5.5 | 6.3 | 5.2 | 8.9 |
| cohere-nano-clean | 2.6 | 3.7 | 4.5 | 5.2 | 8.4 | 5.5 | 7.1 | 5.8 | 8.9 |
| cohere-nano-verbatim | 2.6 | 3.7 | 4.5 | 5.2 | 8.4 | 5.5 | 7.1 | 5.8 | 9.4 |
| whisper-large-v3-gpu | 2.9 | 3.7 | 4.5 | 4.3 | 8.9 | 8.8 | 7.2 | 6.4 | 12.1 |
| whisper-turbo-gpu | 2.9 | 4.0 | 4.8 | 6.4 | 8.6 | 6.9 | 6.1 | 6.9 | 13.3 |
| parakeet-v3 | 3.4 | 4.4 | 9.1 | 6.1 | 10.0 | 8.1 | 10.8 | 6.6 | 14.1 |
| parakeet-ptbr | 5.5 | 6.2 | 9.8 | 7.3 | 16.4 | 8.6 | 10.9 | 8.2 | 19.9 |
| nemotron-3.5 | 11.6 | 12.7 | 14.1 | 17.5 | 18.8 | 14.1 | 20.1 | 17.7 | 27.2 |

### WER by kind of command (pausa: silent pause; preenchida: "é…", "hã…"; alongada: stretched vowel; duas_pausas: two pauses; fluente: no hesitation)

| candidate | pausa | preenchida | alongada | duas_pausas | fluente |
|---|---|---|---|---|---|
| luna-stt | 3.4 | 0.6 | 4.1 | 1.9 | 1.1 |
| cohere-2b-cpu | 3.5 | 2.2 | 4.1 | 1.9 | 0.7 |
| cohere-2b-gpu | 3.5 | 2.2 | 4.1 | 1.9 | 0.7 |
| luna-stt-nano | 4.0 | 5.2 | 9.2 | 2.4 | 8.1 |
| cohere-nano-gpu | 4.0 | 6.5 | 8.9 | 2.4 | 8.1 |
| cohere-nano-clean | 4.1 | 6.8 | 9.2 | 2.4 | 8.1 |
| cohere-nano-verbatim | 4.1 | 7.0 | 9.2 | 2.4 | 8.1 |
| whisper-large-v3-gpu | 7.3 | 7.4 | 7.2 | 3.2 | 4.4 |
| whisper-turbo-gpu | 7.6 | 7.4 | 5.3 | 3.4 | 7.0 |
| parakeet-v3 | 9.1 | 7.5 | 9.4 | 3.0 | 12.6 |
| parakeet-ptbr | 8.5 | 13.9 | 15.5 | 3.8 | 5.8 |
| nemotron-3.5 | 17.6 | 16.9 | 20.8 | 12.0 | 18.5 |

## No speech (100 noise clips of 1–3 s; any text is invented)

| candidate | clips with text | words invented |
|---|---|---|
| luna-stt | 15 | 52 |
| cohere-2b-cpu | 15 | 54 |
| cohere-2b-gpu | 15 | 52 |
| luna-stt-nano | 22 | 85 |
| cohere-nano-gpu | 22 | 88 |
| cohere-nano-clean | 22 | 86 |
| cohere-nano-verbatim | 22 | 84 |
| whisper-large-v3-gpu | 100 | 170 |
| whisper-turbo-gpu | 100 | 191 |
| parakeet-v3 | 36 | 84 |
| parakeet-ptbr | 35 | 54 |
| nemotron-3.5 | 1 | 1 |

## Public sets (sanity only: some candidates trained on them)

| candidate | common_voice WER (200) | mls WER (60) |
|---|---|---|
| luna-stt | 2.1% | 3.4% |
| cohere-2b-cpu | 2.1% | 3.4% |
| cohere-2b-gpu | 2.1% | 3.4% |
| luna-stt-nano | 3.5% | 4.5% |
| cohere-nano-gpu | 3.5% | 4.6% |
| cohere-nano-clean | 3.3% | 4.6% |
| cohere-nano-verbatim | 3.3% | 4.6% |
| whisper-large-v3-gpu | 4.8% | 5.8% |
| whisper-turbo-gpu | 4.5% | 5.3% |
| parakeet-v3 | 6.1% | 6.6% |
| parakeet-ptbr | 5.5% | 8.1% |
| nemotron-3.5 | 7.3% | 8.0% |

## Speed and memory (one model at a time, nothing else running from the bench)

"new length": first run on a clip of that length. "after a pause": 8 s of rest before each command, one run.
VRAM is what the GPU used above the desktop, at the peak.

| candidate | threads | median ms | p90 ms | max ms | new length ms | after a pause ms | 15 s clip ms | load ms | CPU s per audio s | peak RAM MB | VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cohere-nano-clean | 2 | 225 | 317 | 344 | 223 | — | 1213 | 1463 | 0.14 | 1139 | — |
| cohere-nano-clean | 4 | 137 | 185 | 211 | 137 | 144 | 743 | 1435 | 0.19 | 1140 | — |
| cohere-nano-clean | 8 | 127 | 168 | 174 | 124 | — | 525 | 1517 | 0.32 | 1141 | — |
| cohere-nano-verbatim | 2 | 232 | 300 | 393 | — | — | 1268 | 1491 | 0.14 | 1139 | — |
| cohere-nano-verbatim | 4 | 137 | 186 | 215 | — | — | 664 | 1548 | 0.19 | 1139 | — |
| cohere-nano-verbatim | 8 | 123 | 176 | 187 | — | — | 552 | 1509 | 0.32 | 1141 | — |
| parakeet-v3 | 2 | 209 | 290 | 357 | — | — | 933 | 904 | 0.12 | 1241 | — |
| parakeet-v3 | 4 | 116 | 167 | 193 | — | — | 659 | 931 | 0.16 | 1242 | — |
| parakeet-v3 | 8 | 96 | 121 | 137 | — | — | 419 | 921 | 0.24 | 1242 | — |
| parakeet-ptbr | 2 | 290 | 369 | 425 | — | — | 1555 | 2598 | 0.17 | 1229 | — |
| parakeet-ptbr | 4 | 178 | 237 | 258 | — | — | 908 | 2638 | 0.21 | 1230 | — |
| parakeet-ptbr | 8 | 135 | 170 | 187 | — | — | 592 | 2693 | 0.32 | 1232 | — |
| nemotron-3.5 | 2 | 1728 | 2088 | 2581 | — | — | 4845 | 2825 | 0.84 | 2679 | — |
| nemotron-3.5 | 4 | 781 | 1069 | 1145 | — | — | 3782 | 2239 | 1.06 | 2679 | — |
| nemotron-3.5 | 8 | 838 | 1116 | 1142 | — | — | 3720 | 2038 | 2.28 | 2681 | — |
| cohere-2b-gpu | 4 | 122 | 171 | 197 | 210 | 344 | 737 | 2849 | 0.05 | 1116 | 4000 |
| cohere-nano-gpu | 4 | 74 | 101 | 134 | 147 | 209 | 349 | 1887 | 0.03 | 973 | 1747 |
| whisper-turbo-gpu | 4 | 119 | 144 | 152 | 115 | 292 | 241 | 3156 | 0.04 | 2093 | 1322 |
| whisper-large-v3-gpu | 4 | 274 | 336 | 357 | 267 | 469 | 1146 | 5865 | 0.10 | 3553 | 2096 |
| cohere-2b-cpu | 2 | 1017 | 1402 | 1558 | 1008 | — | 5616 | 4193 | 0.59 | 4016 | — |
| cohere-2b-cpu | 4 | 490 | 603 | 697 | 483 | 471 | 2531 | 4188 | 0.56 | 4017 | — |
| cohere-2b-cpu | 8 | 393 | 517 | 540 | 376 | — | 1916 | 3235 | 0.89 | 4018 | — |

## Next to the LLM (qwen2.5:7b-instruct in Ollama, on the same GPU)

| candidate | STT ms, LLM idle | STT ms, LLM writing | LLM tokens/s alone | LLM tokens/s while transcribing | LLM kept on the GPU |
|---|---|---|---|---|---|
| cohere-2b-gpu | 140 | 1238 | 91 | 84 | 100% |
| cohere-nano-gpu | 63 | 438 | 91 | 75 | 100% |
| whisper-turbo-gpu | 111 | 310 | 91 | 55 | 100% |
| whisper-large-v3-gpu | 231 | 907 | 91 | 66 | 100% |
| cohere-nano-clean | 117 | 129 | 91 | 94 | 100% |
| cohere-2b-cpu | 528 | 492 | 91 | 95 | 100% |
