# "ei luna" r1: v2_tts + real recordings (2026-12-19)

Model: `models\ei_luna_r1.onnx` (kept locally, not published), with the same architecture and cost as v2_tts (11.3 ms per second of audio on T3).

## How it was trained
- The v2_tts recipe: the v2 dataset (LiveKit TTS), local TTS and 10,000 steps (`train\train_standard.py`, 11 min on the GPU).
- Added: `collect\parquet_real`, built by `collect\cut.py` from about 1h10 of recordings on the A50. Each clip goes in 3 times:
  - 217 isolated "ei luna";
  - the same 217 with another utterance of yours spliced right after;
  - 44 run-on sentences ("Ei Luna, liga a luz…");
  - 148 similar phrases;
  - 333 ambient chunks of 4 s.
- The cutter dropped 16 of the 596 utterances, whose detected duration was inconsistent.
- **Held-out test set:** 25% of the utterances of each session, plus the last quarter of each ambient session, never go into training (`collect\clips\test`).
- **Much stricter calibration than v2_tts** (logit 5.60 against 3.31). r1's scores are compressed between 0.4 and 0.8. That is why it was compared at a threshold that gives the same false-alarm level, not at the same threshold.

## Operating point: same false-alarm level

| | v1 @0.5 | v2_tts @0.7 (in use) | **r1 @0.45** | r1 @0.4 |
|---|---|---|---|---|
| T3, 16.4 h of Portuguese: FA/h | 0.06 | 0.00 (max 0.673) | **0.00** (max 0.408) | 0.06 |
| Held-out: all positives (112) | 85% | 91% | **96%** | 97% |
| Held-out: run-on sentence (36) | 26 | 33 | **36** | 36 |
| Held-out: TV (17) | 13 | 14 | 13 | 14 |
| Held-out: quiet voice (11) | 10 | 11 | 11 | 11 |
| Held-out: confusables that fire (43) | 1 (ei lona) | 1 (ei lona 0.71) | **0** | 1 |
| Held-out: ambient, 114 × 4 s | 0 | 0 | 0 | 0 |
| Old T4: near (20) | 15 | 17 | **19** | 19 |
| Old T4: TV (20) | 11 | 9 | 8 | 14 |
| Old T4: confusables that fire (19, without "ei lua") | 2 (ei lona, ei lula) | **0** | **0** | 0 |
| Live, 2 recordings of the script: "ei luna" with score ≥ threshold | — | ~19/21 | ~20/21 | 21/21 |
| Live: similar phrases and conversation, max score | 0.01 | 0.02 | 0.03 | 0.03 |
| v1 synthetic bench: score / confusables accepted @0.5 | 0.756 / 5.2% | 0.778 / 8.4% | 0.768 / **2.6%** | |

Caveats:
- The held-out utterances are from the same day, the same microphone and the same sessions as the training ones. So the gain measured on them is optimistic. The old T4, recorded on a different day, is the independent test.
- In the live test, the utterances were split by energy (−50 dBFS), without transcription.

## Reading
- **Gained:**
  - run-on sentences (36/36);
  - "ei luna" near the microphone (19/20 on the old T4);
  - confusables on the synthetic bench (2.6% against 8.4%).
- **Tied:** false alarms on T3 (zero) and the old T4 confusables (zero, also for v2_tts at 0.7). r1 does not fire on any of the 19 confusables even at threshold 0.3; v2_tts fires on "ei lona" below 0.7.
- **Did not improve with TV:** 8/20 on the old T4 at 0.45, against v2_tts's 9/20. The scores with TV sit right between 0.4 and 0.5, so the result depends a lot on the threshold: 14/20 at 0.4, 3/20 at 0.5.
- By the plan's goal, confusables 0/20 is already met; TV ≥ 17/20 is not yet. The natural path is the second-stage verification (phase D), which allows a lower detector threshold, and more examples with TV.

## In use
From 2026-12-19 (late afternoon), at the user's request, it was the engine's default model with threshold **0.45**
(`DEFAULT_MODEL`/`DEFAULT_THRESHOLD` in `engine\src\options.rs`). Checked with the rebuilt engine:
- `live_2.wav`: 10 detections, the same 9 as v2_tts at 0.7 plus sentence 9 (82.8 s);
- `live_3_v2_tts.wav`: 10 detections, the same as v2_tts; the first "ei luna" alone (22.1 s, score 0.43) stays below the threshold;
- no firing outside the utterances with "ei luna". Scores in `engine\results\live_*_scores_r1.json`.

## Correction (2026-12-19)
The "ei lua" utterance of the old T4 confusables (the 1st one, prompt at 4.96 s of `<project>\fontes\testes\dados\t4_ei_luna\confusas.wav`) was said as "ei luna" by mistake, according to the user. It does not count as a confusable. The models that fired on it were right; the tables above already exclude it.

## Threshold 0.4 (2026-12-19, evening)
At the user's request, after phase D (`verifier\RESULTS.md`), the engine's default threshold went from 0.45 to **0.4**. Checked with the rebuilt engine: 21/21 on both live script recordings (now also the first "ei luna" of `live_3`, score 0.43), 14/20 on the old T4's `tv.wav` and, among the confusables, only utterance 1 (the "ei luna" said by mistake). On T3, r1 at 0.4 has 0.06 FA/h (goal: ≤ 0.1).
