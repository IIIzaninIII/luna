# Phase F: micro model and micro → r2 cascade (2026-12-19, evening)

## What was done
- **Training** (`train\train_micro.py`): livekit's micro model (BC-ResNet, the version made for microcontrollers),
  distilled from r2. It used the same datasets as r2: v2 TTS, local TTS and real recordings. 5000 steps
  with distillation weight 2, p_party 0.6 and calibration with temperature 4 (logit 6.60). Training took
  11 min on the GPU. Output: `models\ei_luna_r2_micro.onnx` (821 kB, against r2's 7.4 MB), which takes log-mels.
- **Export for the engine** (`train\export_micro_audio.py`): the same micro model with the log-mel computed
  inside the ONNX. It takes audio (`chunk` + `a` + states), like the standard model, and the engine's `Livekit`
  loads it unchanged. Output: `models\ei_luna_r2_micro_audio.onnx` (1.9 MB, because the STFT basis goes
  with it). The scores match livekit's `MicroRuntime`: the max difference is 1.6e-5.
- **Cascade in the engine:**
  - `--micro X_micro_audio.onnx [--suspect 0.1]` turns on the `Cascade` that already existed. The micro model
    is always on. When it goes above the suspicion threshold, the standard model restarts from the warmed-up
    state, gets the last 2 s and stays awake until 2 s after the last suspicion.
  - Fix: the engine now creates a single ORT environment per process, because ORT refuses a second one.
  - `--wav` mode goes through the cascade and reports how long the standard model stayed awake.
- **Evaluation** (`train\evaluate_cascade.py`, output in `evaluation.json`): runs the engine itself on T3
  (16.38 h), on T4 and on the held-out set. The held-out clips go into a single WAV, with 3 s of silence
  between clips, which is why r2 gets 125 positives here, against 126 in `test_real.py`.

## Result at the operating threshold (0.45)

| configuration | T3 FA/h | near | TV | confusables (T4) | held-out | loud TV | held-out confusables | standard awake on T3 |
|---|---|---|---|---|---|---|---|---|
| r2 alone | 0.06 | 20/20 | 17/20 | 0/19 | 125/129 | 15/17 | 2/53 | 100% |
| micro alone | 0.31 | 18/20 | 10/20 | 6/19 | 110/129 | 11/17 | 5/53 | — |
| cascade, suspect 0.05 | 0 | 20/20 | 17/20 | 0/19 | 125/129 | 15/17 | 2/53 | 12.5% (158 wakes/h) |
| cascade, suspect 0.1 | 0 | 20/20 | 16/20 | 0/19 | 125/129 | 15/17 | 2/53 | 3.2% (45/h) |
| cascade, suspect 0.2 | 0 | 20/20 | 16/20 | 0/19 | 125/129 | 15/17 | 2/53 | 0.7% (9/h) |

At 0.4, the cascade with suspect 0.05 gives:
- T3: 0 FA/h;
- T4: near 20 and TV 17;
- held-out: 128/129 positives and loud TV 17/17.

r2 alone at 0.4 gives 0.18 FA/h and TV 18. The old T4's quiet voice stays at 0/20 in every configuration.

**Cost**, measured in the engine with 1 thread, with nothing running in parallel:

| configuration | ms per s of audio |
|---|---|
| r2 alone | 7.9 |
| micro alone | 6.3 |
| cascade, suspect 0.05 | 7.9 to 8.2 |
| cascade, suspect 0.2 | 6.5 |

Measured in Python's ORT, per 80 ms step:
- r2: 0.66 ms;
- micro with log-mel input: 0.45 ms;
- micro with the log-mel built in: 0.55 ms.

**Memory** (`--protocol` mode, after 30 s):
- r2: working set of 12.5 MB and private memory of 28.5 MB;
- cascade: working set of 6.2 MB and private memory of 35.6 MB.

## Reading
- **The phase's goal, spending less CPU, was not met on the PC.** The micro model is 9 times smaller on disk,
  but on x86 ONNX Runtime it costs 70 to 80% of r2. The network has many small convolutions and 15 state
  tensors, so the fixed cost of each operation weighs more than the math itself. It was made for int8 on a
  microcontroller. The cascade saves at most about 1.4 ms per second of audio, the equivalent of 0.01% of
  the whole CPU. With a low suspicion threshold, it ties r2 or does worse, because each wake reprocesses 2 s.
- **The hits stayed the same as r2's.** With suspect 0.05, the cascade ties r2 on every test at 0.45, so the
  micro model does not let through calls that r2 would catch.
- **The cascade gave fewer false alarms**, because the standard model restarts at each wake and does not
  build up long context from continuous speech. On T3 that means 0 alarms against r2's 1 at 0.45, and 0
  against 3 at 0.4. The sample is too small to conclude anything. The improvement on the held-out set at 0.4
  also comes from that restart: r2 with a fresh model per clip already gave 126.
- **Recommendation: keep r2 alone as the default.** The cascade stays available with `--micro`, to use if the
  real false-alarm rate ever becomes annoying or if the trigger moves to a microcontroller.

**User's decision (2026-12-19):** "Keep r2". The engine's default stays r2 alone, at 0.45.
