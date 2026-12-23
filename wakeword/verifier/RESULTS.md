# Phase D: second-stage verification (2026-12-19)

## What was done
- **Downloaded models** (authorized by the user, from `github.com/k2-fsa/sherpa-onnx/releases`), in `models\` (not in the repository):
  - voice: 3D-Speaker's CAM++ (`3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`, 27 MB) and WeSpeaker's ResNet34 (`wespeaker_en_voxceleb_resnet34_LM.onnx`, 25 MB);
  - text: Whisper tiny (111 MB) and base (198 MB), sherpa-onnx int8 versions.
- **Reference without a download:** Whisper large-v3-turbo, already downloaded in the TTS phase (faster-whisper, GPU).
- **Voice enrollment:** 217 isolated "ei luna" from the training recordings; embedding centroid in `data\enrollment_<voice>.npy`.
- **Events** (`prepare.py`): r1 at threshold 0.3. Each event is the audio from 2 s before to 0.25 s after the trigger, as the engine would hand it to the verifier. Sources:
  - held-out: 113 events;
  - old T4: 39;
  - live: 21;
  - T3: 3 triggers in 16.4 h;
  - impostors with no detector: 34 MLS chunks and 114 ambient ones;
  - train: 262, only for checking.
- **Measurement** (`evaluate.py`, `evaluate_large.py`) and policy comparison (`summarize.py`, which writes `data\policies.json`).

## What each piece measures

**Voice.** CAM++ separates better than ResNet34 and is faster (28 ms against 76 ms per event, 1 thread).

| set | similarity to the enrollment (CAM++) |
|---|---|
| the user's "ei luna" without TV | 0.46 to 0.89 |
| MLS and the 3 T3 triggers | ≤ 0.24 |
| "ei luna" with the TV on, held-out | 0.50 to 0.80 |
| "ei luna" with loud TV, old T4 | 0.02 to 0.66, median 0.25 |

With loud TV, the user's voice becomes unrecognizable to the model and mixes with strangers'.

**Text.** The rule is to accept if "luna" shows up, even glued on, as in "Iluna" or "Aeluna".

| Whisper | held-out "ei luna" without TV | with TV, old T4 | the user's "ei lona" | time |
|---|---|---|---|---|
| tiny | 16 of 95 (hallucinates "Ele não é") | — | — | 118 ms |
| base | 59 of 95 | 0 of 18 | accepts 1 of 3 | 175 ms |
| large-v3-turbo, GPU | 93 of 95 | 8 of 18 | writes "Luna" in 4 of 4 | 115 ms |

Text does not help:
- the small Whispers do not recognize "ei luna";
- the large one hears "ei lona" as "Luna", so it does not separate the confusables;
- none of them transcribes well with loud TV.

## Policies compared

| policy | held-out: positives (112) | held-out: TV (17) | held-out: confusables (43) | T4 near (20) | T4 TV (20) | T4 confusables (19) | live (21) | T3 FA/h |
|---|---|---|---|---|---|---|---|---|
| r1 @0.45 (in use) | 107 | 13 | 0 | 19 | 8 | 0 | 20 | 0.0 |
| r1 @0.4 | 109 | 14 | 1 | 19 | 14 | 0 | 21 | 0.06 |
| r1 @0.3 | 111 | 16 | 2 | **20** | **18** | 0 | 21 | 0.18 |
| @0.3; below 0.45 only with voice ≥ 0.25 | 111 | 16 | 2 | 20 | 11 | 0 | 21 | **0.0** |
| **@0.3; below 0.4 only with voice ≥ 0.25** | 111 | 16 | 2 | 20 | 15 | 0 | 21 | 0.06 |
| @0.3; voice ≥ 0.3 always | 111 | 16 | 2 | 20 | 7 | 0 | 21 | 0.0 |
| @0.3; below 0.45 with voice ≥ 0.25 or large Whisper "luna" | 111 | 16 | 2 | 20 | 15 | 0 | 21 | 0.0 |
| @0.3; below 0.45 with voice ≥ 0.25 and base Whisper "luna" | 107 | 13 | 1 | 20 | 8 | 0 | 21 | 0.0 |

(T4 confusables out of 19: the 1st utterance, "ei lua", was "ei luna" said by mistake.)

## Reading
- **The detector alone at 0.3 already meets almost every goal.**
  - Meets: T4 near 20/20, TV 18/20, no confusable and 99% on the held-out set.
  - Fails on T3 false alarms: 0.18 per hour, for a goal of at most 0.1.
  - And it fires on 2 of the 43 held-out confusables, both recorded with TV ("ei lona" 0.31, "ei duna" 0.42).
- **The voice verifier cuts the T3 false alarms, but it also knocks down "ei luna" with loud TV.** In the old T4, "ei luna" with loud TV looks like another person. That is why always checking the voice drops TV to 7/20.
- **The policy chosen in the code** (`verify.py`):
  - detector at 0.3;
  - peak score ≥ 0.4 accepted directly;
  - between 0.3 and 0.4, accepted only with voice ≥ 0.25.
  - Result: TV 15/20, 99% on the held-out set, T3 0.06 FA/h. It gains little over r1 @0.4 without a verifier (14/20, 97%) and fires on one more held-out confusable.
- **Caveat:** the 0.25 voice cut-off was chosen by looking at these same data, and the highest T3 trigger had 0.24. The margin is small and the result is optimistic.
- **Conclusion:** second-stage verification, as planned (voice + text), does not take TV to 17/20. The bottleneck is the user's voice covered by the TV, and that hurts both the detector and the verifiers.
- **Remaining paths:**
  - clean the audio first, with a speech separator or denoiser (sherpa-onnx has GTCRN, which is small);
  - more examples with loud TV in training (r2);
  - measure the real false-alarm rate with the TV on for hours (phase C, mining).

Usage: `..\..\..\sherpa-onnx\.venv\Scripts\python.exe -X utf8 verify.py enroll`, then `Verifier().confirm(audio, score)`.
It is not in the engine yet. There, CAM++ needs an 80-band fbank before the ONNX: in Rust that is done by hand or through the sherpa-onnx C API.
