# ei_luna_r2: r1 + sessions with very loud TV (2026-12-19, evening)

## What changed from r1
- **Three new sessions** recorded with `collect\record.py` (A50 headset), with the background sound 4 to 5 times louder than in the old T4 with TV (RMS 47):

| session | content | background noise (RMS) |
|---|---|---|
| `tv_alta` (loud TV) | 50 "ei luna" + 20 confusables | 265 |
| `tv_alta2` | the same with other content | 200 |
| `ambiente_tv` (TV ambient) | 8 min of loud TV only | 198 |

- **Cutting** (`collect\cut.py --repeat 3`), in unique training clips, each repeated 3 times:
  - positives: 285 + 285 spliced + 44 run-on sentences;
  - confusables: 171;
  - ambient: 422.
  - 22 of the 140 loud-TV utterances were left out, because the speech did not stand out from the TV by energy.
  - Checked with Whisper large-v3-turbo on the held-out TV clips: the marked end of "luna" is about 0.1 s from the end Whisper points to. In about 3 of 17, the TV speech right after stretches the end by more than 0.5 s.
- **Training:** same recipe as r1 (`train\train_standard.py ei_luna_r2`), 10k steps in about 10 min. Calibration gave logit 5.07 (r1: 5.60). The script now creates the output folder and has `--export-only`, because the 1st export failed for lack of the folder.
- **Held-out:** the set gained the new sessions. It now has 129 positives (17 with loud TV), 53 confusables and 144 ambient chunks (30 with loud TV). r1 was measured again on this set.

## Results (compared at the same false-alarm level on T3)

| | r1 @0.4 (in use) | **r2 @0.45** | r2 @0.47 | r2 @0.4 |
|---|---|---|---|---|
| T3, 16.4 h of Portuguese: FA/h | 0.06 | **0.06** (max 0.469) | 0.00 | 0.18 |
| Old T4: near (20) | 19 | **20** | 19 | 20 |
| Old T4: TV (20) | 14 | **17** | 16 | 18 |
| Old T4: confusables that fire (19) | 0 | **0** | 0 | 0 |
| Held-out: all positives (129) | 121 (94%) | **126 (98%)** | 125 (97%) | 128 (99%) |
| Held-out: TV, normal + loud (34) | 26 | **31** | 30 | 33 |
| Held-out: loud TV (17) | 12 | **16** | 15 | 17 |
| Held-out: confusables that fire (53) | 1 (ei duna 0.42) | 1 (ei lona 0.47) | **0** | 1 |
| Held-out: ambient, 144 × 4 s | 0 | 0 | 0 | 0 |
| Live, 2 recordings of the script (21) | 21 | **21** | — | 21 |
| v1 synthetic bench: score / recall @0.5 / confusables accepted @0.5 | 0.768 / 0.650 / 2.6% | 0.732 / 0.712 / 3.0% | | |
| CPU in the harness's scoring script | 11.3 ms/s | 11.2 ms/s | | |

## Reading
- **The plan's detection goals, all met by r2 at 0.45:**
  - T3 ≤ 0.1 FA/h: 0.06;
  - T4 near ≥ 19/20: 20;
  - T4 TV ≥ 17/20: 17;
  - no confusable firing on T4;
  - recall ≥ 95% on the held-out set: 98%.
  - The engine's RAM and CPU goal was already met and does not change, because the model has the same size.
- **The gain came from TV:**
  - old T4, recorded on another day: from 14 to 17 at the same false-alarm level;
  - held-out loud TV: from 12 to 16.
  - Outside TV, it ties or improves: near 20/20, quiet and run-on sentences the same.
- **Costs:**
  - r2's scores over the 16 h of MLS go up a little (max 0.469 against 0.408), which is why the equivalent threshold is 0.45 and not 0.4;
  - "ei lona" reached 0.47 on one held-out clip. At 0.47 r2 has zero false alarms and confusables, but loses 1 on the T4 TV.
  - The synthetic bench dropped a little in score (0.732 against 0.768), but the recall at 0.5 went up.
- **Caveat:**
  - the held-out clips are from the same day and the same sessions as training;
  - the old T4 is the independent test, and there TV went from 14 to 17;
  - the held-out ambient with TV is only 2 min (30 chunks of 4 s), too little to measure false alarms with the TV on for hours. That was left to mining (phase C).

## In use
Since the evening of 2026-12-19, at the user's request, it is the engine's default model with threshold **0.45** (`DEFAULT_MODEL`/`DEFAULT_THRESHOLD` in `engine\src\options.rs`). Checked with the rebuilt engine: 21/21 on both live script recordings, 20/20 on the old T4's `perto.wav` and 17/20 on its `tv.wav` and, among the confusables, only utterance 1 (the "ei luna" said by mistake).
