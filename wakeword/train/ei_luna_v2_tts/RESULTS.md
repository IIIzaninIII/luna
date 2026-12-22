# "ei luna" v2_tts: v2 + local TTS speech (2026-12-19)

Model: `ei_luna_v2_tts.onnx` (livekit-wakeword standard, calibrated for 0.5 FA/h at threshold 0.5; kept locally, not published).

## How it was trained

- Same recipe as v2 (`<project>\treino\ei_luna_v2\ei_luna_v2.yaml`): 10,000 steps, same augmentation, calibration and export as `livekit-wakeword train --type standard` (`train_v2.py` repeats the pipeline's `run_train`).
- Data: the v2 dataset (3000 positives, 600 confusables and 150 sentences, LiveKit TTS) **plus** `tts\output` (1685 positives and 2122 confusables from Kokoro, Piper, XTTS-v2 and F5, covering the 20 confusables).
- 11 min on the RTX 4070 Ti. No new speech generated and no TTS quota used.

## Your voice (T4, headset) and false alarms over 16.4 h of Portuguese (T3)

| model @ threshold | near | TV on | confusables that fired | FA/h (T3) |
|---|---|---|---|---|
| v1 @ 0.5 (in use) | 15/20 | 11/20 | 3/20: ei lua, ei lona, ei lula | 0.06 |
| v2 @ 0.5 | 17/20 | 18/20 | 2/20: ei lua, ei lona | 0.31 |
| **v2_tts @ 0.5** | **19/20** | **18/20** | 2/20: ei lua, ei lona | 0.31 |
| **v2_tts @ 0.6** | 18/20 | 16/20 | 2/20: ei lua, ei lona | 0.18 |
| **v2_tts @ 0.7** | 17/20 | 9/20 | 1/20: ei lua | **0.00** |

"Quiet voice" gave 0/20 for every model (re-recording that condition is still pending). There are 20 utterances per condition: differences of 1 or 2 utterances are not significant.

v2_tts's max score over all of T3 was **0.673**, against v1's 0.834 and v2's 0.914. In other words, its false alarms have low scores, and a threshold between 0.6 and 0.7 removes them.

## "ei luna" in the middle of a run-on sentence (live recording `engine\results\live_2.wav`)

v1 only fires with a pause after the word: LiveKit's training loop has no positives with speech right after them. The local dataset has 535 training positives of the "ei luna, <command>" kind. On the same recording (100 s):

| model | firings @0.5 | @0.7 | max score |
|---|---|---|---|
| v1 | 7 (58.8 … 72.6, 85.5 s) | 7 | 0.909 |
| v2_tts | **10**: the same 7 + **75.8, 78.9 and 82.6 s** | 9 | 0.935 |

The three new firings land exactly where v1 only reached ~0.1 (76.1, 79.3 and 82.9 s), which matches the run-on sentences ("ei luna liga a luz…") that v1 missed. The recording has no content labels, so this is strong evidence, not proof. A run-on sentence test with annotation is worth recording.

## Live test with a script (2026-12-19, 12:43; `live_v2tts.wav`, `LIVE_SCRIPT.md`)

The test ran on `luna_engine --mic A50 --model ei_luna_v2_tts.onnx --threshold 0.7`. Then v1 was run (`--wav`) over the same recording. The utterances were split by energy, and the table shows the max score of each one:

| utterance | v1 | v2_tts |
|---|---|---|
| A. "ei luna" alone (5×) | 0.79–0.91 | 0.86–0.92 |
| B. ei luna liga a luz da sala | 0.89 | 0.93 |
| B. ei luna que horas são | **0.61** | 0.84 |
| B. ei luna toca uma música | 0.89 | 0.90 |
| B. ei luna desliga a televisão | 0.75 | 0.88 |
| B. ei luna qual a previsão do tempo | 0.85 | 0.87 |
| C. ei luna, abre o navegador | 0.75 | 0.92 |
| C. olha, ei luna, me lembra… | 0.90 | 0.92 |
| D. ei lua | 0.00 | 0.00 |
| D. ei lona | **0.51** (fires at 0.5) | 0.25 |
| D. ei lula / ei luma / a aluna chegou / luna | ≤ 0.01 | ≤ 0.08 |
| E. normal conversation (3 sentences) | 0.00 | 0.00 |

- v2_tts went above 0.84 on the 12 utterances with "ei luna" and stayed at 0.25 at most on the similar phrases and the conversation. In other words, it separates the two well at threshold 0.7.
- v1 would have missed "que horas são" at 0.7 and fired on "ei lona" at 0.5, the threshold in use.
- This time v1 also caught the run-on sentences (unlike the 12:11 test, when it stayed at ≤ 0.15), but with lower and more scattered scores.
- The engine printed 11 firings for 12 utterances. The 4th "ei luna" alone (score 0.92) came 1.5 s after the 3rd and fell inside the 2 s minimum interval between firings, so it was the engine that dropped it, not the model.

## Bench (`evaluate.py`, `evaluation.json`)

| set | model | score | recall @0.5 | FA/h @0.5 | confusables accepted |
|---|---|---|---|---|---|
| v1's test set (LiveKit TTS, ~1 h of negatives) | v1 | 0.756 | 0.838 | 1.98 | 5.2% |
| | v2 | 0.760 | 0.894 | 5.95 | 9.8% |
| | v2_tts | **0.778** | 0.850 | 4.96 | 8.4% |
| local TTS test (`tts\output_test`, 10 unseen voices) | v1 | — | 0.920 | — | 3.4% |
| | v2 | — | 0.938 | — | 4.0% |
| | v2_tts | — | **0.996** | — | **0.3%** |

The local test uses the same TTS engines as training (with different voices), so the 0.996/0.3% is optimistic. What decides is T4 (your voice).

## Reading

- At threshold 0.5, v2_tts has the best recall on your voice (19/20 near, 18/20 with TV, against v1's 15 and 11) and stops firing on "ei lula", but it has the same false alarms as the discarded v2 (0.31 FA/h, ~5 times v1).
- At threshold 0.7, it gets zero false alarms on T3 and only "ei lua" still fires, with recall near 17/20 (v1: 15/20). With the TV on, however, it drops to 9/20 (v1: 11/20).
- The middle ground 0.6 gets 18/20 near, 16/20 with TV and 0.18 FA/h (3 in 16 h, against v1's 1).
- "ei lua" and "ei lona" are still the hard confusables in your voice.

## Files

- `train_v2.py`, `train.log`: training. The checkpoint is in `~\.cache\livekit-wakeword\runs\ei_luna_v2_tts\standard.pt`.
- `evaluate.py`, `evaluation.json`, `evaluation.log`: bench.
- `summary_t3_t4.txt`: T3/T4 at the standard thresholds. The raw outputs are in `<project>\fontes\testes\resultados\t3_ei_luna_v2tts_{a,b}.json` and `t4_ei_luna_v2tts_livekit.json`.

## Trainer bug on Windows (important)

`livekit/wakeword_train/data.py`, `load_clipsets`: `cdir = CACHE / "clipsets" / str(dataset).strip("/").replace("/", "_")`. On Windows the path comes with `\` and a drive letter, and `CACHE / "C:\\..."` becomes the absolute path itself. The `.npy` cache is then written **over the dataset folder**: `shutil.rmtree(cdir)` deletes the Parquet. This already happened to `~\.cache\livekit-wakeword\datasets\ei_luna\natural` and `ei_luna_v2\natural`, where only the `.npy` files are left. Training still works from them, but `livekit-wakeword train` starts saying "missing" and a new `setup` would try to regenerate the speech (TTS quota).

Workaround used here: the v2 datasets go in through the `.npy` folder, and the local dataset goes in by relative path with `/` (the cache goes to `clipsets\acionador_tts_output`). `train\train_standard.py` makes a backup copy of each extra dataset (`<folder>_copy`, e.g. `tts\output_copy`) before training, if there is none yet. The real fix, in `data.py`, would be something like `Path(dataset).resolve().as_posix().replace(":", "").strip("/").replace("/", "_")`.

## Correction (2026-12-19)
The "ei lua" utterance of the old T4 confusables (the 1st one, prompt at 4.96 s of `<project>\fontes\testes\dados\t4_ei_luna\confusas.wav`) was said as "ei luna" by mistake, according to the user. It does not count as a confusable. Without it: v1 at 0.5 fires on 2/19 (ei lona, ei lula); v2 and v2_tts at 0.5 and 0.6 on 1/19 (ei lona); v2_tts at 0.7 on 0/19.
