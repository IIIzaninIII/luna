# Baseline: sherpa-onnx keyword spotting with no training (2026-12-19)

How does r2 compare with an off-the-shelf detector that needs no training? sherpa-onnx's keyword spotter
(`sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01`, English) detects any phrase written with its BPE
tokens, so "ei luna" was written with English spellings and run through the same tests as r2.
Script: `train/compare_sherpa.py`; raw triggers and per-threshold summaries: `sherpa_ei_luna.json`.

## Choosing the spelling (training clips only)
Thirteen spellings were tried on the 500 training clips of `collect/parquet_real` (329 "ei luna", 171
confusables and ambient chunks), never on the test sets. Share of "ei luna" caught / negatives that fired:

| spelling | @0.05 | @0.3 | @0.5 | @0.7 |
|---|---|---|---|---|
| LUNA | 76% / 42 | 71% / 38 | 41% / 14 | 12% / 6 |
| A LUNA | 57% / 16 | 55% / 15 | 28% / 1 | 3% / 0 |
| ELUNA | 28% / 2 | 18% / 1 | 5% / 0 | 0% / 0 |
| THE LUNA | 5% / 2 | 5% / 2 | 2% / 1 | 1% / 1 |
| HEY LUNA, AY LUNA | 1–3% / 0 | | | |
| HAY LUNA, EH LUNA, EI LUNA, HEY LOONA, ILUNA, OH LUNA | 0% / 0 | | | |

"A LUNA" + "ELUNA" together were used for the tests: "LUNA" alone fires on too many confusables.

## Results (same tests as r2)

| test | **r2 @0.45** | sherpa @0.05 (most hits) | sherpa @0.4 | sherpa @0.6 (no false alarm) |
|---|---|---|---|---|
| T3, 16.4 h of Portuguese: FA/h | **0.06** | 0.12 | 0.12 | 0.00 |
| Old T4: near (20) | **20** | 10 | 8 | 1 |
| Old T4: TV (20) | **17** | 0 | 0 | 0 |
| Old T4: quiet (20) | 0 | 0 | 0 | 0 |
| Old T4: confusables that fire (19) | **0** | 2 (aluna, ei lona) | 2 | 1 (ei lona) |
| Held-out: all positives (129) | **126 (98%)** | 91 (71%) | 70 (54%) | 23 (18%) |
| Held-out: TV, normal + loud (34) | **31** | 12 | 6 | 1 |
| Held-out: run-on sentence (36) | **36** | 24 | 21 | 6 |
| Held-out: confusables that fire (53) | 1 (ei lona) | 4 (ei lona ×2, ei lua, aluna) | 1 (aluna) | 0 |
| Held-out: ambient, 144 × 4 s | 0 | 0 | 0 | 0 |
| CPU in Python, 1 thread | **11.2 ms/s** | 24.5 ms/s | 24.3 ms/s | 24.3 ms/s |

(r2's numbers are from `train/ei_luna_r2/RESULTS.md`; run-on and TV hits from `train/test_real.json`.
The engine runs r2 at 7.9 ms/s.)

## Reading
- **r2 wins on every test.** At its best, sherpa catches half of the "ei luna" near the microphone and none
  with the TV on, with twice r2's false alarms.
- **There is no threshold where sherpa matches r2's false-alarm level and still detects.** Up to 0.5 it
  gives 0.12 FA/h (2 in 16.4 h); from 0.6 on it barely fires at all.
- **Why:** the model is English. The best spellings only really match "luna"; the "ei" barely counts, so
  "aluna" and "ei lona" fire.
- **The comparison slightly favors sherpa:** on the held-out clips it gets 1 s of silence after each clip
  (it needs it to finish decoding); r2's `test_real.py` gets nothing after the clip.
- Training a wake word for the target language is what makes the difference: without it, an open-vocabulary
  English detector is not usable for "ei luna".
