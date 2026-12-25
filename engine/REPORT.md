# luna_engine: 24/7 runtime for the "ei luna" wake word, in Rust

(Paths below that start with `train\`, `collect\`, `mining\` or `verifier\` are in [`wakeword/`](../wakeword), where
the engine lived until 2026-12-21.)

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
luna_engine --help | --version | --list
luna_engine --mic [N | part of the name]      live; prints the detections (e.g. --mic "A50 Mic")
luna_engine --wav file.wav [--json out.json]  offline: detections and max score (+ per-frame scores)
luna_engine --protocol                        the comparison harness's worker protocol (stdin int16, JSON)
options: --model X.onnx  --threshold 0.45  --ort onnxruntime.dll  --no-eco
         --verbose  --record FILE.wav   (with --mic: the max score every 10 s; the 16 kHz audio the model hears)
         --mine DIR [--collect 0.3]   (phase C; with --mic or --wav)
         --micro X_micro_audio.onnx [--suspect 0.1]   (phase F cascade)
         --command [--out DIR | --no-wav] [--keep 50] [--turn-threshold 0.95 ...]   (command cutting; see below)
           with --wav: [--no-trigger] [--tail-s 3] [--trim-end-ms MS]
         --text [--stt-model M] [--names FILE]   (--command, and what was said in each command; see ../stt)
         --cascade   (Silero VAD always on in front of the wake-word model; off by default)
```

The `--help` has all the options, with the defaults. `--text` needs a speech model, which `install.ps1` downloads.

- **Mining (phase C, `src\mining.rs`):** with `--mine DIR`, every time the score goes above `--collect` (default 0.3)
  the engine writes 3 s before and 1 s after to `DIR\<date_time>_<n>.wav` and a line to `DIR\events.jsonl` (max score,
  whether it fired at the threshold). Every 5 min a status line is added with the audio time heard, to compute FA/h.
  The clips are labeled with `mining\label.py` (plays each one and asks correct/false). Several runs may share the
  folder: a clip never replaces another, and each run counts its audio in a `session` of its own.
- **A file that cannot be written does not stop `--mic`.** The engine says so on stderr and keeps listening: `--record`
  ends there, and `--mine` loses that clip only (its WAV is whole or deleted, and gets a line after that). If the mining
  folder is deleted, it is created again, and the audio heard counts from then on. At the start, these errors still end
  the program, and so does a `--record` file that is already there: it is never replaced. Before 4 GB, after some 35 h,
  a recording goes on in `<name>_2.wav`, `_3`...

- **Options that do nothing** in the mode chosen get a warning on stderr. `--record`, `--mine` and `--json`, which should
  leave a file, are an error then, except in `--protocol`, which accepts all that it did.
- **One assistant at a time.** A second `--mic --command` (or `--text`) ends with an error, because both would hear and
  do every command. `--mic` without them, as in mining, may run next to it, and so may `--protocol` and `--wav`.
- **Audio that does not get to the engine (`--mic`).** The capture holds 5 s of audio while the engine cannot take it: a
  processor with no time for it, or text selected in the old console window, which stops the program. What comes after
  that is dropped, and stderr says how much.
- **A microphone on mute (`--mic`)** gives zeros instead of an error. After 10 min of nothing but zeros stderr says so,
  once until sound comes back. It may be nothing: the A50 also gives exact zeros while nobody speaks.

- The model is an argument (`--model`, default `models\ei_luna_r2.onnx` with `--threshold` 0.45
  since the evening of 2026-12-19 (before that r1, at 0.4 and 0.45; see `train\ei_luna_r2\RESULTS.md`); before
  it v2_tts, `models\ei_luna_v2_tts.onnx`, at 0.7, and before that v1, `<project>\treino\ei_luna\ei_luna.onnx`,
  at 0.5): the later phases only swap the file. See `train\ei_luna_r1\RESULTS.md` and
  `train\ei_luna_v2_tts\RESULTS.md`. The parity, protocol and live tests below were done with v1; RAM and CPU
  were measured with both.
- The default model is looked up next to the exe, then in `wakeword\` in the repository
  (`target\release\..\..`).
- ONNX Runtime is loaded dynamically (crate `ort` 2.0.0-rc.15 with `load-dynamic`, no
  `download-binaries`). DLL search order: `--ort`, `ORT_DYLIB_PATH`, the exe folder, and this repository (where `install.ps1` puts it);
  never the older one that Windows has in System32 (ORT 1.31.1, the version `ort` rc.15 was built for). Nothing was downloaded besides the crates.
- A name is more robust than a number in `--mic`: the A50 is wireless and, if it turns off, the
  indices change. Prefer `--mic "A50 Mic"` to `--mic A50`, which is also in the name of its other input, "A50 Stream
  Out". With several, the engine takes the only one that does not look like an output, or else the first, and
  lists them on stderr. Either way, after the first opening the engine reopens by device **ID** (not by
  index), or by the exact full name if no device has that ID anymore, as after a new driver. A non-existent index at startup is an error; any other failure, such as a microphone that is busy
  or missing (headset off), is tried again every 5 s.
- `--protocol` accepts `--model` and `--threshold`; it does not take positional `ENGINE THRESHOLD`
  arguments like the harness's `trabalhador.py`. Its JSON keys (`ready`, `det`, `score`, `ms_per_s`) were
  the harness's own, in Portuguese (`pronto`, `det`, `nota`, `ms_por_s`), until 2026-12-24: it has to read the new ones.

### How `luna_engine` relates to livekit-wakeword

`luna_engine` runs the same computation as livekit-wakeword's Python runtime, so it gives the same scores.
Only the part around the model was rewritten in Rust:

| part | livekit-wakeword (Python) | `luna_engine` (Rust) |
|---|---|---|
| The math (mel spectrogram, embedding, classifier) | ONNX Runtime | the same ONNX Runtime: it loads the same `onnxruntime.dll` |
| The model | a `.onnx` file | the same file: `ei_luna_r2.onnx` was trained and exported with livekit-wakeword |
| The streaming loop (`_Stream` in `model.py`) | Python | ported to Rust: 1280-sample (80 ms) blocks, `int16 / 32768`, state fed back through `<name>_out`, starts from zeros warmed up with 2 s of silence |
| Trigger rule | threshold + 2 s minimum interval | the same |
| Around it | none | microphone capture (WASAPI) and 48→16 kHz resampling, reconnection when the microphone drops, EcoQoS, the micro → standard cascade, trigger mining (`--mine`), the stdin/JSON protocol |

Measured on the four old T4 recordings, the per-frame difference from livekit in Python is at most 2.9e-8,
and the detections are identical at 10 thresholds from 0.1 to 0.95 (below). From the microphone at 48 kHz,
the engine converts the resampled audio to int16, and Python keeps it as float. That gives a per-frame difference of up to 0.02,
with the same detections.

What changes is the cost of listening all day, because there is no Python interpreter and none of its
libraries (same audio fed in real time for 60 s, same model):

| | working set | private memory | CPU (% of one core) | threads |
|---|---|---|---|---|
| livekit-wakeword in Python (economical ONNX settings) | 79.7 MB | 536 MB | 2.97% | 20 |
| `luna_engine --protocol` | 12.6 MB | 27.2 MB | 0.57% | 3 |

So livekit-wakeword is the tool used to **train and evaluate** models, and `luna_engine` is what **runs**
them. Other livekit-wakeword `.onnx` models run with `--model` too, as long as livekit keeps the same model
format; a new format would need the engine updated.

### Files

`src\options.rs` (the command line), `src\modes\` (`--mic`, `--wav` and `--protocol`, one file each), `src\models.rs`
(opens the models), `src\detector.rs` (trait `Detector`, model port, `Cascade`, `Gate`, `Trigger`), `src\capture.rs`
(cpal), `src\output.rs` (lines and WAVs), `src\text.rs` (`--text`), `src\process.rs` (priority/EcoQoS),
`src\mining.rs`. Silero VAD, the Whisper log-mel, Smart Turn, the command state machine, the resampler and the WAV files
are the `luna_vad` crate ([`vad/`](../vad)); what the three programs share is `luna_common` ([`common/`](../common)).
Scripts: `parity.py`, `measure.py`.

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
..\target\release\luna_engine.exe --wav ..\..\fontes\testes\dados\t4_ei_luna\perto.wav --json rs.json --model ..\..\treino\ei_luna\ei_luna.onnx --threshold 0.5
..\..\livekit-wakeword\.venv\Scripts\python.exe -W ignore -I parity.py ..\..\treino\ei_luna\ei_luna.onnx ..\..\fontes\testes\dados\t4_ei_luna\perto.wav rs.json results\score_perto.json
```

**Protocol.** Raw `perto.wav` on the stdin of `luna_engine --protocol` and of the harness worker's own
`main()` (`comparar\trabalhador.py`, imported unchanged, only with the model swapped for `ei_luna.onnx`:
`results\worker_ei_luna.py`): the `pronto` and `det` lines (their names then) were byte-for-byte identical (15 detections,
same `pos` and `nota`); only `ms_por_s` varied (`results\protocol_*_perto.txt`).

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
- **Process:** normal priority + EcoQoS (`SetProcessInformation(ProcessPowerThrottling)`
  with `EXECUTION_SPEED` and `IGNORE_TIMER_RESOLUTION`); no `timeBeginPeriod`. `--no-eco` turns it off.
  Windows 10 has no `IGNORE_TIMER_RESOLUTION` and refuses the whole request because of it: the engine then asks for
  `EXECUTION_SPEED` alone, and a failure is only a warning (simulated, not tested on a real Windows 10).
  The priority was `BELOW_NORMAL`, and other programs using every core left the engine deaf: tied to 1, 2 and 4 cores
  that other processes kept at 100%, it got less than 0.1 s of CPU in half a minute and heard 0 of 8 "ei luna".
  At normal priority it heard all 8, and the commands came out 0.1 to 1.3 s after they were decided. It asks for the
  normal priority because a process inherits a low one from whatever starts it, and Task Scheduler's is `BELOW_NORMAL`.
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
- **Extension point (later phases):**
  - `Cascade::standard_only(standard).with_light(micro, suspect_threshold)`: the micro model always runs;
    when it suspects, the standard model restarts from the warmed-up state, gets the last 2 s (the context
    of the word) and stays on for 2 more seconds after the last suspicion. With no micro model, everything
    goes to the standard model. (Used in phase F, see below.)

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

The resampler (now `vad\src\resample.rs`) took 3.6 ms per second of 48 kHz audio, almost half of what r2 costs
(7.5 ms/s). Its filter is the same, but the dot product now runs over contiguous slices in 8 independent lanes, which the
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

## Two copies of the model 40 ms apart (2026-12-23: measured, not added)

The score of a word depends on where it falls in the model's 80 ms frames. With the TV on, that decides some detections:
the same recording, delayed by 0 to 70 ms, gives from 15 to 17 of its 20 "ei luna". A second copy of the model, 40 ms
behind the first, with the higher of the two scores, gives 17 or 18. But a lower `--threshold` gives as much, for free:

| r2, mean of the delays | "ei luna" of the old T4 with TV (20) | the same, + 3 sessions with TV (180) | their confusables that fire (80) | false alarms in the 16.4 h of T3 |
|---|---|---|---|---|
| one copy at 0.45 (in use) | 15.9 | 159.6 | 1.9 | 1.0 |
| two copies at 0.45 | 17.8 | 167.8 | 3.2 | 2.0 |
| one copy at 0.40 | 17.5 | 166.5 | 2.8 | 1.75 |
| one copy at 0.35 | 18.0 | 170.5 | 4.0 | 2.0 |
| two copies at 0.50 | 14.0 | 155.5 | 2.0 | 0.5 |

- One copy was delayed by 0 to 70 ms in steps of 10, and two by 0 to 30; in T3, by 0, 20, 40 and 60, and by 0 and 20.
- Two copies cost 16.0 ms/s against 7.9, and 21 MB of working set against 12. For that they only move along the same
  trade between hits and false alarms as the threshold, so there is no option for them.
- r2 was trained with most of the 3 sessions, so their numbers are optimistic; the old T4 is the independent test. The
  false alarms are few, and 1 against 2 may be chance.

## Command cutting: VAD + end of turn (`--command`, 2026-12-21)

After a detection, `--command` cuts the spoken command out of the stream with two more models. The
choice comes from the benchmark in `<project>\vad_bench\RESULTADOS.md`, and the reference
implementation is the Python prototype in `<project>\ouvido\`.

| model | file | license | sha256 |
|---|---|---|---|
| Silero VAD v6.3 (16 kHz, opset 15) | `vad\models\silero_vad_16k_op15.onnx` (1.25 MB) | MIT | `59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b` |
| Smart Turn v3.2 CPU (int8) | `vad\models\smart-turn-v3.2-cpu.onnx` (8.7 MB) | BSD-2-Clause | `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f` |

The code and both models live in [`vad/`](../vad). The models are looked for next to the exe, then there; `--vad-model` and
`--turn-model` override that.

**How it works** (`luna_vad::Cutter`, all values are options):

- **Start.** On a detection, Silero runs from 300 ms before it, to warm up. If the "ei luna" is still being
  said, the command starts after 100 ms of silence. If speech goes on for more than 300 ms after the
  trigger, the sentence is run-on and the command starts at the trigger. If it stops between 200 and 300 ms, it was a
  word said right after "ei luna", kept aside like any short command (below). Otherwise the command starts at
  the first 100 ms of speech, with 300 ms of margin in the WAV (100 ms in what Smart Turn sees). After 4 s with no speech the engine gives up
  (`no_speech`).
- **Speech state.** The VAD enters speech at 0.5 and leaves below 0.35 (VADIterator hysteresis). A
  512-sample block that is all zeros (the A50's noise gate) counts as 0 without running the model.
- **End.** After 250 ms of silence, Smart Turn looks at the last 8 s. At ≥ 0.95 the command ends
  (`turn`). If not, it asks once more at 500 ms of silence, because its output moves ±0.05 with the exact
  cut point. With no confirmation, the command ends after 2 s of silence (`silence`). There is no length limit by default
  (`--max-s` sets one, `max`): long speech comes in pieces (below).
- **Stories (since 2026-12-21).** In a story every sentence ends complete, so Smart Turn would end it at
  any pause after a full stop (in a live test it gave 0.976 and 0.986 at pauses of 250–380 ms). Past 6 s
  of speech (`--story-after-s`), Smart Turn is asked only at 1 s of silence and again at 1.5 s
  (`--story-pause-ms`, `--story-reask-ms`), and with no confirmation the command ends at 3 s
  (`--story-silence-ms`). The 60 hesitation commands have at most 5.3 s of speech, so they do not change
  (0 cut, 866 ms), nor does the noise comparison (T6). The cost is about 1 s more to notice the end of a
  long speech.
- **Pieces (since 2026-12-21).** Once a piece is 15 s long (`--piece-s`), the next pause of 250 ms or more
  (`--pause-ms`) cuts it in the middle of the pause, when 450 ms of speech (`--min-command-ms`) have followed
  it. With no such pause by 25 s (`--piece-max-s`), it is cut at the quietest block since 15 s; if a silence
  is going on, the cut waits up to 5 s for it to end, or for the end of the command. Each piece is a
  `{"partial": true, "part": n, ..}` line with its own WAV, and the next one starts at the exact sample
  where it ended. The end of the command is the usual `command` line, carrying the last piece. Smart Turn
  still sees the last 8 s, across pieces. Memory holds only the current piece, so speech can go on for hours.
  Tested on 60 s of the user's continuous
  speech: the pieces put together are the original audio, sample for sample.
  Until 2026-12-22 the gap between two words was enough to cut a piece, a click in the last pause became one, and
  speech that stopped just before the 25 s left an empty one. In 200 dictations of 15 to 60 s, the cuts in gaps of
  up to 128 ms went from 59 of 361 to 2 of 328. With a household sound in the last pause of each, the last piece
  was that sound alone in 8 of the 200, and is now in none.
- **TV in the background (since 2026-12-23).** The people on TV are speech to the VAD too, and kept the command
  open for as long as they talked. The command's own voice is known by how loud it gets in its first 3 s (the
  loudest block with speech). After 5 s (`--far-s`) with no speech within 12 dB of that (`--far-db`; 0 in either turns
  the rule off), the command ends (`background`), with the audio up to 2 s after that voice was last heard. A short command
  kept aside keeps its own voice, and a new command starts over. Silence counts in the 5 s too: a longer
  `--story-silence-ms` needs a longer `--far-s`. A piece is only cut with that voice after the cut and in the last
  second, so a TV 12 dB weaker is never a piece by itself, and a piece can get to 35 s waiting for the voice.

  | 24 real commands over a real recording of the house, still open 62 s later | before | now |
  |---|---|---|
  | TV on, as loud as it was | 18 | 6 |
  | the same TV, 10 dB lower | 12 | 0 (all closed within 5 s) |
  | no TV | 1 | 0 |

  With the TV as loud as it was, the 13 commands that end this way still take some of it along: 10 s or more in half
  of them, and words of it at the end of the text in 10. With the TV 10 dB lower it is 2 s, and words in 1 of 13.

  What it costs, against the same program without it:
  - The 60 hesitation commands end exactly where they did, in 8 alignments with the blocks of the VAD. So do 299
    of their 300 versions with noise (the other one never ended).
  - A voice that stays more than 12 dB below its own start for 5 s is taken for the TV, and from 2 s on it is lost.
    That cut 2 of 240 dictations of 15 to 60 s (4 of 200 with Smart Turn off, when nothing ends them sooner), 1 of 85
    other long speeches and none of 1080 short commands (but 8 of them, with the voice made to fall by 15 or 20 dB,
    lost their last 0.4 to 1.6 s).
  - The same goes for what follows a shout or a bang in the first 3 s. Of 40 sentences of 7 to 13 s, with Smart Turn
    off, 16 lost their end to a bang 12 dB above the voice, and 31 at 15 dB; 14 to a first word 9 dB above the rest,
    and 25 at 12 dB; 8 when the voice fell 10 dB along the sentence. No sound of the house was that loud in 38 min of
    recordings, nor were 60 clicks of a key.
  - It does little when the TV is as loud as the voice, as with a microphone far away: with the voice 6 dB lower, 35
    of 40 commands stayed open before, and 33 now.
- **Noise defaults (on since 2026-12-21; `vad_bench\RESULTADOS.md`, T6).** With noise at 10 and 5 dB they
  take the commands cut from 17 to 11 of 300 (none closed before the user speaks) and the WAVs missing the
  start of speech from 12 to 1. Clean audio is unchanged.
  - `--min-command-ms 450` (0 turns it off): a "command" with less speech than this is kept aside instead of being delivered
    (`{"short_waiting": true, ..}`). Speech that follows joins it, since it was the first piece of the
    command. With nothing more for `--long-silence-ms`, it is delivered as it is. This stops bursts of
    music of 320–420 ms, which both the VAD and Smart Turn accept, from closing a command before the
    user speaks. A truly short command arrives about 1.8 s later.
  - `--pre-pad-ms 300` (was 100): margin before the speech in the WAV. With loud noise the VAD sees the onset of
    speech 150–290 ms late. What Smart Turn sees keeps its own margin (`--turn-pre-ms`, 100), because
    300 ms there changes its answers.
  - `--min-speech-ms` (100) sets the speech that opens a command. Raising it to 150–200 ms changed nothing.
- **"ei luna" in the middle of a command.** It never starts over: it is a part of the command, which goes on with all that
  was said before it, with a pause or not (`{"trigger_in_command": true, "t"}`). The text keeps the "ei luna". A pause right
  after it lasts up to `--wait-s` (4 s), as after the first one, and Smart Turn is not asked there, because "ei luna"
  sounds like an end. So a command that ends in "ei luna" takes 4 s to come. The detector does not fire twice in 2 s, but
  it still tells the command of a wake word in that time, so this line may come with no `det` before it; if the command
  had just ended, another one starts. If little more
  than the wake word was said before, or it is said again and again, the command waits as if it had just been triggered.
  Only a trigger with nothing said after it starts over (`new_trigger`). Another command has to wait for the end of
  the one in progress, or comes in the same text.
  Until 2026-12-23 any detection in the middle of a command dropped what was said before. Measured with "ei luna" put
  inside 24 recorded commands, with 0 to 1.5 s before it and 0.06 to 1 s after it: nothing was dropped, and 286 of 288
  came out as one command.
- **Follow-ups (since 2026-12-25).** With `--mic`, the line `follow_up S` on stdin opens a command with no "ei luna", for S
  seconds (`{"follow_up_open": true, "t"}`). `luna_brain` sends it after each answer. How it differs from other commands is in
  [`vad/README.md`](../vad/README.md); its lines have `"follow_up": true`, or `"called_later": true` if "ei luna" came in the
  middle. In the middle of a command the order does nothing.
  - Without it nothing changes: on 558 recordings (12 of 5 to 12 min with commands, TV or the house, and 546 commands),
    the 727 commands and all the other lines are the same as before, apart from the timings.
  - From one command to the next, in four recordings of 15 to 79 commands, the voice fell 6 dB at most (in a fifth, made to
    vary, 15 dB). Of 32 commands said after another one with no "ei luna", all were heard with their volume 6 dB lower,
    27 at 9 dB and 4 at 12 dB.
  - With the TV on after a recorded command, some 30 times in each volume: 20 dB below the voice, it never started a
    command; at 16 dB, the median of the TV in the recording at its usual volume, once; at 11 dB, 14 times, and 9 of them
    gave a text. With a single block of 32 ms at that volume, instead of 128 ms, they were 4 and 20, and the voice was
    heard 31 times at 9 dB.
  - The TV as loud as the voice is the worst case. In 8 min of it, with an order each 6 s and nothing to compare the voice
    with, 171 follow-ups opened: 149 were given up after 10 s, 1 text was `doubtful` and 20 were not. It is for
    `luna_brain` to tell that those are not for Luna. `--wav --follow-up-at` repeats this.
- **End of the audio.** If the audio ends in the middle of a command, it is delivered with what was said until then
  (`end`). The same goes for a microphone that drops or a computer that sleeps (`microphone`), because the audio has a
  gap there. Before any speech, the line has no WAV, like `no_speech`.
- **Output.** Only JSON lines on stdout, in the three modes; the messages for people go to stderr. In a pipe or a file,
  accents come as `\u00e9`, the same text to any reader of JSON, because Windows PowerShell 5.1 spoils them. After the detection's
  `{"det": true, "pos", "score"}` (`--mic` without `--command` writes that one as text) come
  `{"speech_start": true, "t": ..}`, `{"partial": true, "part", "start_s", "end_s", "dur_s", "trigger_s", "wav"}` and `{"command": true, "part",
  "start_s", "end_s", "dur_s", "decision_s", "reason", "smart_turn", "trigger_s", "wav"}` (`start_s` and the WAV are
  those of the last piece). The WAV is 16 kHz PCM16 in `--out` (default `commands`), which keeps the newest 50 commands,
  up to 500 MB. A command is kept or deleted whole: its later pieces have the name of the first one and `_2`, `_3`...
  Files with any other kind of name are never deleted. With `--wav`, the names come from the file: another file with the
  same name gets `-2`, and the same one again replaces its commands. If a WAV cannot
  be written, the line has `"wav": null` and `error`, and the engine goes on.
- **Log-mel.** This is `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)` in f64, with
  `rustfft`. The `ort` session settings are the same economical ones as the wake-word model.

**Results:**

- **Natural hesitation** (60 commands, `ouvido\teste_ouvido.py`, same policy as the prototype): no
  command was cut. The mean time from the end of speech to the decision is 866 ms (median 256 ms), and
  Smart Turn ended 65% of the commands. With asks at 250, 500 and 1000 ms the mean drops to 688 ms, but one
  command is cut; that is why only 500 ms is on by default.
- **Parity with the prototype** (`ouvido\paridade_rust.py`):
  - VAD probabilities: identical (difference 0);
  - log-mel: at most 4e-6 apart (1.7e-5 with f32, hence f64);
  - events: 64 of 65 files give the same commands within 32 ms; with noise (music 10 dB, voices 5 dB,
    music 5 dB, 180 files) 178 of 180, and both keep the same 7 short pieces aside.

  The one difference is a Smart Turn probability right at 0.95. The int8 model turns noise of 1e-6 in its
  features into 0.917–0.957 at the output (dynamic quantization), so exact parity is not possible. Given
  the same features, Python's ONNX Runtime and the engine give the same number.
- **Cost:**
  - Silero: 0.1 ms per 512-sample block, which is 3.1–3.2 ms per second of non-silent audio and
    1.8 ms/s in a real A50 recording (`live_2`, 41% of the blocks skipped as zeros). It runs only during a
    command.
  - The Silero "sequence" ONNX, with several windows per call, gives 2.1 ms/s at 4 windows (128 ms of
    delay) and 1.6 ms/s at 32. Not adopted: the network itself is the cost, not the call overhead.
  - Smart Turn: 44 ms per ask (the Python prototype takes 50).
  - Memory: `--protocol --command` holds 44.8 MB private / 27.8 MB working set, against 27.2 / 12.1 MB
    without it (+18 / +16 MB).

### Text (`--text`, 2026-12-21)

`--text` is `--command` plus the text of each piece, from the `luna_stt`
crate in [`stt/`](../stt) (Cohere Transcribe 2, int8, 4 threads on the CPU; accuracy and limits are measured there).

- **Output.** The `--command` lines do not change. The text comes in a line of its own when it is ready:
  `{"transcript": true, "final", "part", "start_s", "trigger_s", "text", "confidence", "stt_ms"}`, with
  `doubtful` (probably noise, or a loop), `names` (what the list changed) and `error` when they apply. `final` is
  false for the pieces of a speech that is still going on; the last one brings `full_text`. There, `doubtful`
  means that no piece was clear, and `failed_parts` counts the ones lost to an error or cut in a loop.
- **The engine keeps listening.** Transcription runs on its own thread, fed from memory (no WAV is needed).
  EcoQoS is off only while it works: with it on, and the low priority of that time, the same model took 520 ms
  instead of 455.
- **Memory is not trimmed** after the model loads: Windows would move its 3 GB out, and the next command would
  wait for them (656 ms instead of 454 in a test).
- **Something said twice is not a loop (since 2026-12-23).** The decoder used to stop when 8 tokens came twice in
  a row, so a command said twice and followed by another lost the other, with a confidence of 0.93 or more: in 4
  of 60 recordings put together that way with the Nano, and in 4 of 13, picked around those, with the 2B. Now only
  a text that reaches the limit of tokens (12 per second of audio) is cut, and it is `doubtful`; none of those
  recordings loses anything. A real loop runs to the limit: with 30 s of audio it takes 5.2 to 6.6 s on the 2B,
  against 3.6 to 5.2 s for speech of that length.

Test: 8 real "ei luna", each followed by a real command (both recorded before, put together in one file). All 8
were detected, cut and written, with one word wrong ("Abra" for "Abre") and one "hã" kept as "hum". In real time through `--protocol`, with 3 of them:

| | |
|---|---|
| end of the command decided → text | 382, 457 and 697 ms (the last one checks a name) |
| delay of the detection line | 2 ms, also with "ei luna" said right after a command |
| memory | 3.8 GB working set, 2.7 GB private |
| CPU with no audio coming in | 0% |
| load | 5 s |

Without `--text` nothing changes: on `live_2` and on that file, alone, with `--command` and with `--command
--cascade`, and through `--protocol`, the output is the same as before, apart from the timings. The exe went from 1.4 to
4.2 MB (the tokenizer).

Live, with the microphone: the owner tried `--mic --text` and it worked (2026-12-21; nothing was measured).

### VAD → wake-word cascade (`--cascade`)

Silero is always on and the wake-word model only runs while there is speech: it wakes with the last
second and stays awake for 300 ms after the last speech block (the vad_bench T5 settings). The audio
replayed on waking now starts on the stream's 80 ms frame grid. Before that, the frames were shifted
from the ones the model would have seen awake, and with TV it missed 2 of 17 detections. The fix applies
to the `--micro` cascade too.

| file | r2 alone (ms/s, detections) | `--cascade` (ms/s, detections) | model awake |
|---|---|---|---|
| T4 perto | 9.7, 20 | 6.6, 19 | 18% |
| T4 tv | 9.5, 17 | 12.9, 17 | 99% |
| T4 baixo | 9.5, 0 | 3.3, 0 | 0.5% |
| T4 confusas (false alarms) | 10.1, 1 | 6.8, 1 | 20% |
| live_2 (real A50) | 9.1, 10 | 5.6, 10 | 27% |
| live_3_v2_tts (real A50) | 9.6, 11 | 7.6, 10 | 34% |

- **What it costs:** the detection lost in `perto` and in `live_3` was borderline in both (0.47 and
  0.46 with r2 alone). Waking restarts the model from the warmed-up state, which moves a score that sits
  right at the threshold.
- **What it saves:** in a quiet house with the A50, the gate's zeros make Silero free and r2 sleeps, so
  it would save most of the 7.7 ms/s. That 24/7 saving has not been measured. With TV it costs ~35% more.
- **Default:** off.

