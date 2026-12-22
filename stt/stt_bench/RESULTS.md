# Results

Written by `score.py`; how it was measured is in README.md.

## Commands (540 clips: 60 recordings of 30 sentences, 9 conditions)

| candidate | WER | 95% interval | difference to cohere-nano-clean | WER clean | exact | exact clean | WER without accents | CER |
|---|---|---|---|---|---|---|---|---|
| cohere-nano-clean | 5.7% | 3.5–8.3 | — | 2.6% | 75% | 87% | 5.6% | 2.3% |
| cohere-nano-verbatim | 5.8% | 3.5–8.4 | +0.0 to +0.2 | 2.6% | 75% | 87% | 5.7% | 2.3% |
| parakeet-v3 | 8.0% | 4.9–11.7 | +0.1 to +5.1 | 3.4% | 71% | 85% | 8.0% | 4.3% |
| parakeet-ptbr | 10.3% | 6.2–15.0 | +1.5 to +7.9 | 5.5% | 66% | 72% | 10.0% | 4.9% |
| nemotron-3.5 | 17.1% | 12.5–22.1 | +7.8 to +15.1 | 11.6% | 49% | 58% | 16.6% | 8.6% |

### WER by condition

| candidate | clean | home_10 | home_5 | music_10 | music_5 | noise_10 | noise_5 | voices_10 | voices_5 |
|---|---|---|---|---|---|---|---|---|---|
| cohere-nano-clean | 2.6 | 3.7 | 4.5 | 5.2 | 8.4 | 5.5 | 7.1 | 5.8 | 8.9 |
| cohere-nano-verbatim | 2.6 | 3.7 | 4.5 | 5.2 | 8.4 | 5.5 | 7.1 | 5.8 | 9.4 |
| parakeet-v3 | 3.4 | 4.4 | 9.1 | 6.1 | 10.0 | 8.1 | 10.8 | 6.6 | 14.1 |
| parakeet-ptbr | 5.5 | 6.2 | 9.8 | 7.3 | 16.4 | 8.6 | 10.9 | 8.2 | 19.9 |
| nemotron-3.5 | 11.6 | 12.7 | 14.1 | 17.5 | 18.8 | 14.1 | 20.1 | 17.7 | 27.2 |

### WER by kind of command (pausa: silent pause; preenchida: "é…", "hã…"; alongada: stretched vowel; duas_pausas: two pauses; fluente: no hesitation)

| candidate | pausa | preenchida | alongada | duas_pausas | fluente |
|---|---|---|---|---|---|
| cohere-nano-clean | 4.1 | 6.8 | 9.2 | 2.4 | 8.1 |
| cohere-nano-verbatim | 4.1 | 7.0 | 9.2 | 2.4 | 8.1 |
| parakeet-v3 | 9.1 | 7.5 | 9.4 | 3.0 | 12.6 |
| parakeet-ptbr | 8.5 | 13.9 | 15.5 | 3.8 | 5.8 |
| nemotron-3.5 | 17.6 | 16.9 | 20.8 | 12.0 | 18.5 |

## No speech (100 noise clips of 1–3 s; any text is invented)

| candidate | clips with text | words invented |
|---|---|---|
| cohere-nano-clean | 22 | 86 |
| cohere-nano-verbatim | 22 | 84 |
| parakeet-v3 | 36 | 84 |
| parakeet-ptbr | 35 | 54 |
| nemotron-3.5 | 1 | 1 |

## Public sets (sanity only: some candidates trained on them)

| candidate | common_voice WER (200) | mls WER (60) |
|---|---|---|
| cohere-nano-clean | 3.3% | 4.6% |
| cohere-nano-verbatim | 3.3% | 4.6% |
| parakeet-v3 | 6.1% | 6.6% |
| parakeet-ptbr | 5.5% | 8.1% |
| nemotron-3.5 | 7.3% | 8.0% |

## Speed and memory (CPU, one model at a time, nothing else running from the bench)

| candidate | threads | median ms | p90 ms | max ms | 15 s clip ms | load ms | CPU s per audio s | peak RAM MB |
|---|---|---|---|---|---|---|---|---|
| cohere-nano-clean | 2 | 233 | 298 | 339 | 1185 | 1535 | 0.14 | 1139 |
| cohere-nano-clean | 4 | 139 | 188 | 209 | 766 | 1576 | 0.19 | 1139 |
| cohere-nano-clean | 8 | 141 | 164 | 201 | 554 | 1517 | 0.33 | 1141 |
| cohere-nano-verbatim | 2 | 232 | 300 | 393 | 1268 | 1491 | 0.14 | 1139 |
| cohere-nano-verbatim | 4 | 137 | 186 | 215 | 664 | 1548 | 0.19 | 1139 |
| cohere-nano-verbatim | 8 | 123 | 176 | 187 | 552 | 1509 | 0.32 | 1141 |
| parakeet-v3 | 2 | 209 | 290 | 357 | 933 | 904 | 0.12 | 1241 |
| parakeet-v3 | 4 | 116 | 167 | 193 | 659 | 931 | 0.16 | 1242 |
| parakeet-v3 | 8 | 96 | 121 | 137 | 419 | 921 | 0.24 | 1242 |
| parakeet-ptbr | 2 | 290 | 369 | 425 | 1555 | 2598 | 0.17 | 1229 |
| parakeet-ptbr | 4 | 178 | 237 | 258 | 908 | 2638 | 0.21 | 1230 |
| parakeet-ptbr | 8 | 135 | 170 | 187 | 592 | 2693 | 0.32 | 1232 |
| nemotron-3.5 | 2 | 1728 | 2088 | 2581 | 4845 | 2825 | 0.84 | 2679 |
| nemotron-3.5 | 4 | 781 | 1069 | 1145 | 3782 | 2239 | 1.06 | 2679 |
| nemotron-3.5 | 8 | 838 | 1116 | 1142 | 3720 | 2038 | 2.28 | 2681 |
