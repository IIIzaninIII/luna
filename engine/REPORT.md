# luna_engine: 24/7 runtime for the "ei luna" wake word, in Rust

(Named `motor_rs` while it was being built; renamed when the repository was translated to English.)

Date: 2026-12-19. Machine: Ryzen 7 7800X3D (16 threads), 32 GB, Windows 11. Microphone: Astro A50
(shared WASAPI: 48 kHz, 2 channels, F32).

## Summary

| | goal | result |
|---|---|---|
| `cargo build --release` | passes | passes, no warnings |
| `--wav` × Python parity (`perto.wav`) | ≤ 1e-3 per frame, same detections | max diff **2.9e-8**, same 15 detections @0.5 (and identical at all 10 thresholds) |
| Idle RAM (working set) | < 50 MB | **14.4 MB** on average (max 15.2 MB) over 10 min of microphone, with v2_tts (v1: 14.6 MB) |
| Idle CPU | minimal | **1.46% of one core** (0.09% of the machine) with v2_tts (v1: 1.67%) |
| Binary | small | **488 KB** (+ the 18.4 MB `onnxruntime.dll` already in the venv) |

## Usage

```
luna_engine --list
luna_engine --mic [N | part of the name]      live; prints the detections (e.g. --mic A50)
luna_engine --wav file.wav [--json out.json]  offline: detections and max score (+ per-frame scores)
luna_engine --protocol                        the comparison harness's worker protocol (stdin int16, JSON)
options: --model X.onnx  --threshold 0.45  --ort onnxruntime.dll  --no-eco  --verbose
         --mine DIR [--collect 0.3]   (phase C; with --mic or --wav)
         --micro X_micro_audio.onnx [--suspect 0.1]   (phase F cascade)
```

- **Mining (phase C, `src\mining.rs`):** with `--mine DIR`, every time the score goes above `--collect` (default 0.3)
  the engine writes 3 s before and 1 s after to `DIR\<session>_<n>.wav` and a line to `DIR\events.jsonl` (max score,
  whether it fired at the threshold). Every 5 min a status line is added with the audio time heard, to compute FA/h.
  The clips are labeled with `mining\label.py` (plays each one and asks correct/false).

- The model is an argument (`--model`, default `models\ei_luna_r2.onnx` with `--threshold` 0.45
  since the evening of 2026-12-19 (before that r1, at 0.4 and 0.45; see `train\ei_luna_r2\RESULTS.md`); before
  it v2_tts, `models\ei_luna_v2_tts.onnx`, at 0.7, and before that v1, `<project>\treino\ei_luna\ei_luna.onnx`,
  at 0.5): the later phases only swap the file. See `train\ei_luna_r1\RESULTS.md` and
  `train\ei_luna_v2_tts\RESULTS.md`. The parity, protocol and live tests below were done with v1; RAM and CPU
  were measured with both.
- The default model is looked up next to the exe and then in the repository (`engine\target\release\..\..\..`).
- ONNX Runtime is loaded dynamically (crate `ort` 2.0.0-rc.15 with `load-dynamic`, no
  `download-binaries`). DLL search order: `--ort`, `ORT_DYLIB_PATH`, the exe folder, and finally
  `livekit-wakeword\.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll` next to this repository
  (ORT 1.31.1, the version `ort` rc.15 was built for). Nothing was downloaded besides the crates.
- `--mic A50` is more robust than `--mic 0`: the A50 is wireless and, if it turns off, the
  indices change. Either way, after the first opening the engine reopens by device **ID** (not by
  index). A non-existent index at startup is an error; a missing microphone later (headset off) is
  waited for in a loop, every 5 s.
- `--protocol` accepts `--model` and `--threshold`; it does not take positional `ENGINE THRESHOLD`
  arguments like the harness's `trabalhador.py`. Its JSON keys (`pronto`, `det`, `nota`, `ms_por_s`) are
  the harness's protocol and stay in Portuguese.

Files: `src\detector.rs` (trait `Detector`, model port, `Cascade`, `Verifier`, `Gate`,
`Trigger`), `src\capture.rs` (cpal), `src\resample.rs` (resampler), `src\process.rs`
(priority/EcoQoS), `src\wav.rs`, `src\mining.rs`, `src\main.rs` (modes). Scripts: `parity.py`, `measure.py`.

## Parity with Python (criterion 2)

Reference: the harness's scoring script `pontuar.py "livekit@...ei_luna.onnx"` run in `<project>\fontes\testes`
(outputs in `results\score_*.json`). Rust: `luna_engine --wav <file> --json results\rs_<file>.json`. Python
per-frame scores: `parity.py` (WakeWordModel with 1 thread and no spinning, blocks of 1280, like
`pontuar.py`).

| file | frames | max diff per frame | mean diff | max (ref = rs) | t_max | detections @0.5 |
|---|---|---|---|---|---|---|
| perto.wav | 1324 | 2.94e-08 | 8.7e-10 | 0.9026 | 96.72 s | 15 = 15 |
| baixo.wav | 1324 | 2.27e-09 | 7.2e-11 | 0.0836 | 31.76 s | 0 = 0 |
| confusas.wav | 1324 | 2.52e-08 | 1.9e-10 | 0.8567 | 7.92 s | 3 = 3 |
| tv.wav | 1324 | 2.93e-08 | 1.0e-09 | 0.8423 | 46.64 s | 11 = 11 |

(The T4 files are `perto` = near, `baixo` = quiet, `confusas` = confusables, `tv` = with TV.)
In all of them, the detection lists are identical at the 10 thresholds of `pontuar.py` (0.1 to 0.95).
Detections in `perto.wav` @0.5 (s): 6.56 11.36 16.16 21.2 26.56 36.16 41.28 46.16 51.12 56.32 61.36
66.32 76.32 96.32 101.2.

Reproduce (in the `engine` folder):

```
target\release\luna_engine.exe --wav ..\..\fontes\testes\dados\t4_ei_luna\perto.wav --json rs.json --model ..\..\treino\ei_luna\ei_luna.onnx --threshold 0.5
..\..\livekit-wakeword\.venv\Scripts\python.exe -W ignore -I parity.py ..\..\treino\ei_luna\ei_luna.onnx ..\..\fontes\testes\dados\t4_ei_luna\perto.wav rs.json results\score_perto.json
```

**Protocol.** Raw `perto.wav` on the stdin of `luna_engine --protocol` and of the harness worker's own
`main()` (`comparar\trabalhador.py`, imported unchanged, only with the model swapped for `ei_luna.onnx`:
`results\worker_ei_luna.py`): the `pronto` and `det` lines are byte-for-byte identical (15 detections,
same `pos` and `nota`); only `ms_por_s` varies (`results\protocol_*_perto.txt`).

**Microphone path (48 kHz).** `perto.wav` converted to 48 kHz and passed through the same
resampler + int16 conversion as live mode: same max (0.9037) and same 15 detections as Python with
`WakeWordModel(sample_rate=48000)`. The per-frame difference (max 2e-2, mean 5e-4) comes only from the
int16 conversion required by the task (Python keeps float): with the same conversion in Python, it drops
to max 1.1e-4, mean 1.2e-6.

## Size

- The exe: 499,200 bytes (488 KB), release with LTO, `codegen-units = 1`, `panic = "abort"`,
  `strip`. Dependencies: `ort` (+ `libloading`), `cpal` (+ `windows`), `windows-sys`.
- At run time it uses the venv's `onnxruntime.dll` (19,288,376 bytes) and the model
  (`ei_luna.onnx`, 7.4 MB). To stop depending on the venv, copy the DLL to the exe folder.

## RAM and CPU over 10 min with the microphone on (criterion 3)

`measure.py 600 ... -- luna_engine.exe --mic A50 --verbose`: samples every 5 s with psutil, starting
5 s after startup. Environment: the room as it was (no speech directed at the microphone; the max score
per 10 s window stayed low; 0.004 in the last windows, and no detection).

| metric | v1 (`ei_luna.onnx`, 0.5), 11:25 | v2_tts (`ei_luna_v2_tts.onnx`, 0.7), 12:58 |
|---|---|---|
| mean / max working set | **14.6 / 15.5 MB** | **14.4 / 15.2 MB** |
| mean private memory (commit) | 27.8 MB | 27.9 MB |
| CPU (CPU time / wall time) | **1.67% of one core** = 0.10% of the machine | **1.46% of one core** = 0.09% of the machine |
| context switches | 119 /s | 114 /s |
| threads | 4 | 4 |
| detections / audio glitches | 0 / 0 | 0 / 0 |

Both model versions have the same architecture and size (7.4 MB), so the cost is the same: the CPU
difference (1.67 × 1.46%) is within run-to-run variation. Data in `results\measure_10min_v1.json` and
`results\measure_10min_v2_tts.json`. An earlier run with v1 (almost the same binary, before reopening
by ID) gave: working set 14.5 MB (max 15.2), private 28.0 MB, 1.77% of one core, 129 switches/s,
4 threads, 0 glitches (`results\measure_10min_round1_v1.json`).

**Comparison with Python** (same protocol as `trabalhador.py`, same audio fed in real time for 60 s,
whole process tree summed; `results\side_by_side.py`):

| | working set | private memory | CPU (% of one core) | threads | detections |
|---|---|---|---|---|---|
| Python (`trabalhador.py` + livekit, economical ONNX settings) | 79.7 MB | 536 MB | 2.97% | 20 | 10 |
| `luna_engine --protocol` | 12.6 MB | 27.2 MB | 0.57% | 3 | 10 |

(The protocol has no resampling; live, the engine spends more because of the 48→16 kHz FIR.)

## Decisions and findings

- **Model port.** Same as `_Stream` in `model.py`: zeroed state with each input's shape
  (float32/int64), 25 frames of warm-up silence, warmed-up state saved for `reset`,
  score = first output, each state fed back through `<name>_out` (matched by name, like the JS
  client). int16 audio → `s / 32768`.
- **Economical ONNX Runtime:** `intra_threads = 1`, `inter_threads = 1`, spinning off (intra and
  inter), `mlas.disable_kleidiai = 1` (like livekit) and the **CPU memory arena off**
  (−2 MB of private memory, no measured speed cost; turning prepacking off increased private memory and
  made it slower, so it stayed on).
- **Trigger rule:** threshold 0.5 and a 2 s minimum (`Gate`). In `--protocol` it is the worker's
  `pos - last > INTERVAL`; in `--wav` and live, `>=` like `pontuar.py` and livekit's `DetectionGate`.
- **Wake-ups.** In shared WASAPI, cpal wakes the capture thread at the device period
  (~10 ms, ~100×/s) and does not let us change it. The callback only averages the channels and gathers
  80 ms; the model thread wakes 12.5×/s (every 80 ms). Hence the ~119 context switches/s. Going lower would
  need our own WASAPI in polling mode (no event), reading every 80 ms: a possible improvement, outside cpal.
- **Process:** `BELOW_NORMAL` priority + EcoQoS (`SetProcessInformation(ProcessPowerThrottling)`
  with `EXECUTION_SPEED` and `IGNORE_TIMER_RESOLUTION`); no `timeBeginPeriod`. `--no-eco` turns it off.
- **EcoQoS caused audio loss.** With the whole process in EcoQoS, WASAPI flagged discontinuities
  (`DATA_DISCONTINUITY`, lost samples) 2–3 times per minute; without EcoQoS, none. Fix: the cpal capture
  thread leaves EcoQoS (`SetThreadInformation` in the first callback) and the WASAPI buffer went up to
  200 ms. After that: 0 glitches in 3 min and in 10 min. The model thread stays in EcoQoS. Glitches are now
  only counted and reported (at most 1 line per minute); before, they were treated as errors and reopened
  the microphone.
- **Trimmed memory.** 2 s after opening the microphone the engine calls
  `SetProcessWorkingSetSize(-1, -1)` once: the pages used only while loading (model read, ORT,
  WASAPI) go back to Windows. The working set drops from ~46 MB to ~12 MB and stays stable (max 15.5 MB in
  10 min). The pages inference uses come back on their own; nothing is lost. `--no-eco` also turns this off.
- **Resampling:** port of livekit's `_resample.py` (polyphase FIR, Kaiser, ~90 dB). After resampling it
  converts to int16 (as the task asks and as it arrives through the protocol) and back to float.
- **Extension points (later phases):**
  - `Cascade::standard_only(standard).with_light(micro, suspect_threshold)`: the micro model always runs;
    when it suspects, the standard model restarts from the warmed-up state, gets the last 2 s (the context
    of the word) and stays on for 2 more seconds after the last suspicion. With no micro model, everything
    goes to the standard model. (Used in phase F, see below.)
  - `Trigger::with_verifier(v, seconds)`: after every trigger it calls
    `Verifier::confirm(&[i16] of the last seconds, score)`; if it refuses, there is no detection.
    It compiles but has not been exercised (the phase D verifier stayed in Python).

## Live test with a script (2026-12-19, 12:11)

`luna_engine --mic A50 --record results\live_2.wav`, 13 utterances read from a script (5× "ei
luna" alone, 5 sentences with "ei luna", 3 similar sentences without the word). `--wav` over the recording
reproduces exactly the 7 live detections (`results\live_2_scores_v1.json`).

- "ei luna" alone: **5 out of 5**, score ~0.9 each.
- Inside a sentence: it fired only when there was a pause right after the word ("Olha, ei Luna, ..." 0.89;
  one more sentence at 85.5 s, 0.82). Run-on sentences stayed at **≤ 0.15**.
- Similar sentences without the word: no firing (max 0.01).
- The A50 has a noise gate: 61% of the samples are digital zeros (gated silence).

Likely cause (in training, not in the runtime): in `livekit-wakeword\client\python\src\livekit\wakeword_train\loop.py`
each positive is only the clip of the word ending 0–0.6 s before the end of the 2.56 s window, with no
speech after it; speech right after the word only shows up in the negatives (confusables and sentences).
The model learned "ei luna followed by silence". Fix for the recording/retraining phase: positives with a
continuation ("ei luna" + the rest of a sentence, in the same voice).

The utterance → recording segment mapping was done by energy (no speech recognizer was installed),
so the attribution of sentences 7 to 13 has some uncertainty; the conclusion (run-on sentences fail)
does not depend on it.

## Live script: v1 × v2_tts (2026-12-19, 13:15)

Same 13-utterance script, now recorded with v2_tts live (`--threshold 0.7`,
`results\live_3_v2_tts.wav`). Then both models were run with `--wav` on both recordings
(`results\live_*_scores_v1.json` and `_scores_v2.json`); v2_tts's live detections (10) are exactly the
`--wav` ones. Utterances split by energy (absolute threshold of −50 dBFS, because of the A50's noise gate);
max score of each utterance, `*` = fired (v1 at 0.5, v2_tts at 0.7). The sentences are the Portuguese ones
that were read:

| utterance | live_2: v1 | live_2: v2_tts | live_3: v1 | live_3: v2_tts |
|---|---|---|---|---|
| "ei luna" alone | 5× 0.90–0.91* | 5× 0.90–0.93* | 6× 0.83–0.90* | 0.62, then 5× 0.89–0.93* |
| 6. Olha, ei Luna, que horas são? | 0.89* | 0.90* | 0.81* | 0.93* |
| 7. Eu estava pensando, ei Luna, liga a luz da sala. | 0.14 | 0.88* | 0.69* | 0.90* |
| 8. Bom dia ei Luna, tudo bem com você? | 0.15 | 0.91* | 0.03 | 0.90* |
| 9. Então ei Luna me lembra de comprar pão amanhã. | 0.10 | 0.67 | 0.62* | 0.92* |
| 10. Ei Luna toca uma música. | 0.82* | 0.90* | 0.21 | 0.81* |
| 11–13. similar sentences without the word | ≤ 0.01 | ≤ 0.02 | 0.00 | ≤ 0.01 |

(In the second recording there are 6 short segments before sentence 6, probably one extra repetition;
the segment → sentence matching is by order and duration, with no speech recognizer.)

Adding both recordings:

| | "ei luna" alone | inside a sentence | similar sentences |
|---|---|---|---|
| v1 @ 0.5 | 11/11 | **5/10** | 0/6 |
| v2_tts @ 0.7 | 10/11 | **9/10** | 0/6 |

- v2_tts solves the run-on sentence problem; v1 swings from one recording to the other (fails 7 and 8
  in one, 8 and 10 in the other).
- v2_tts's two misses were between 0.6 and 0.7 (0.62 and 0.67). Lowering the threshold to 0.6 is not
  free: according to `train\ei_luna_v2_tts\RESULTS.md`, its max score on the T3 negatives was 0.673,
  right in that range.

## Open items

- I did not test turning the A50 off with the engine running; reopening by ID and the 5 s loop are
  implemented, but without a real disconnection test.
- ~~The comparison harness does not call the engine yet~~: done on 2026-12-19 (see below).

## In the comparison harness (2026-12-19, evening)
`comparar\comparar.py` (outside this repository) now runs the engine as a 5th engine (`--protocol`, with the same
`hey_jarvis.onnx` as livekit, threshold 0.5). Run with `comparar.py --arquivo teste_sintetico.wav` (45 s, CPU of
all of them ≈ 0.1–0.2%):

| engine | detected (out of 6 "hey jarvis") | 1st place | mean delay | RAM | inference |
|---|---|---|---|---|---|
| openWakeWord | 6 | 1 | 1140 ms | 184 MB | 26.7 ms/s |
| livekit (Python) | 5 | 0 | 916 ms | 80 MB | 13.0 ms/s |
| ViolaWake | 9 (includes false ones on the 3 ordinary sentences) | 7 | 42 ms | 77 MB | 19.4 ms/s |
| sherpa-onnx | 3 | 2 | 500 ms | 139 MB | 18.8 ms/s |
| **luna_engine** | 5 | 1 | 916 ms | **13 MB** | 12.0 ms/s |

The engine detects the same utterances as livekit in Python, with the same mean delay (same model), using
1/6 of the RAM.

Later on 2026-12-19, ViolaWake was removed from the comparison at the user's request. Its line in the
harness's engine list was commented out. In the new run with 4 engines, openWakeWord detected 6 utterances,
livekit 5, sherpa-onnx 3 and this engine 5. This engine had the same delay as livekit (240 ms after the
fastest) and used 13 MB of RAM against 79 MB.

## Micro → standard cascade (phase F, 2026-12-19, evening)
- `--micro X_micro_audio.onnx [--suspect 0.1]` turns on the `Cascade`. The always-on micro model wakes the
  standard one, which restarts warmed up with the last 2 s. The micro model is exported with the log-mel
  inside the ONNX by `train\export_micro_audio.py`, so the engine loads it with the same `Livekit` code as
  the standard one.
- The engine now creates a single ORT environment per process, because ORT refuses a second one. In `--wav`
  it shows how long the standard model stayed awake.
- **Result:** the hits were the same as r2 at 0.45, but the micro model costs 6.3 ms/s against r2's 7.9.
  The cascade saves at most about 1.4 ms/s. The default stays r2 alone. Details in
  `train\ei_luna_r2_micro\RESULTS.md`.

## Vectorized resampler (2026-12-20)

`src\resample.rs` took 3.6 ms per second of 48 kHz audio, almost half of what r2 costs (7.5 ms/s). Its
filter is the same, but the dot product now runs over contiguous slices in 8 independent lanes, which the
compiler turns into SIMD (plain SSE2, no `unsafe`). Benchmark of the filter alone, 80 ms blocks:

| resampler | ms per second of 48 kHz audio | filter |
|---|---|---|
| before (one accumulator) | 3.56 | livekit's `_resample.py` (343 taps at 48 kHz, ~94–100 dB at 8.2–8.5 kHz) |
| **now (8 lanes, SSE2)** | **0.53** | the same (outputs within 8e-7) |
| 8 lanes with AVX2+FMA | 0.40 | the same; not used: needs `unsafe` and CPU detection |
| `resampler` 0.4 crate (used by livekit's official Rust crate) | 0.21 | 128 taps; only 26–46 dB at 8.2–8.5 kHz, which folds into the model's band |

- **Scores:** the four old T4 files upsampled to 48 kHz give the same detections at all 10 thresholds
  with the old and the new exe. The per-frame difference is at most 3.7e-4, from rounding to int16 after
  resampling. A new unit test checks the output against the one-accumulator loop at 48, 44.1 and 22.05 kHz.
- **Live, A50 headset at 48 kHz, 5 min:** both exes listened at the same time, with r2 and default
  settings. CPU went from **2.13% to 1.95% of one core**, about −8.5%. The working set stayed the same
  (13.7 against 13.6 MB). The gain is smaller than the benchmark suggests (−1.8 ms/s instead of −3).
  This is one 5-minute run.
