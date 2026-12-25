# vad

The "ear" that runs after the wake word of a local voice assistant: it hears where the spoken command
starts and ends, and hands it over as JSON and a WAV. It joins two open models:
- **Silero VAD v6.3** (MIT) says where there is speech;
- **Smart Turn v3.2** (BSD-2) is asked at every pause whether the sentence is finished, so a hesitation
  ("liga a luz da… é… da cozinha") does not cut the command.

It is the `luna_vad` library, with a small program around it. [`engine/`](../engine) runs the same code as
`--command`. On the same audio both give identical output.

## How it decides

After the trigger it waits up to 4 s for speech (else `no_speech`). Once speech starts:
- VAD with hysteresis (enters at 0.5, leaves at 0.35); 128 ms of speech opens the command (the VAD hears blocks
  of 32 ms, so `--min-speech-ms 100` takes four; the pauses below round up to a block too);
- at 250 ms and 500 ms of silence it asks Smart Turn; ≥ 0.95 ends the command (`turn`);
- with no confirmation, 2 s of silence ends it (`silence`);
- a command under 450 ms of speech waits (`short_waiting`): more speech joins it, or it comes out 2 s later;
- past 6 s of speech (a story) the pauses are longer: Smart Turn at 1 s and 1.5 s, the end at 3 s;
- there is no length limit: long speech comes in contiguous pieces (`partial`). After 15 s, a pause of 250 ms
  or more ends the piece in its middle, once 450 ms of speech have followed it. With no such pause by 25 s, the
  quietest moment does; if that is in a silence, it waits up to 5 s for the speech to come back;
- people on TV are speech to the VAD too. After 5 s with no voice within 12 dB of the command's own (its loudest
  moment in the first 3 s), the command ends (`background`), and its WAV goes up to 2 s after that voice;
- the WAV keeps 300 ms before the speech and 100 ms after it.

With no trigger, after an answer (`Cutter::follow_up`, which `luna_engine --mic` calls when stdin asks), it waits as long as it
is told, and everything above is the same, but for this:
- it is still the voice of the last command: speech opens it only with 128 ms within 12 dB of that voice;
- speech that began up to 1 s before is heard from its start, but not from before the end of the last command;
- after 10 s of speech with no end it is given up (`max`, with no WAV): people on TV, or talking to each other;
- a trigger in the middle makes it a command, with all that was said, marked `called_later`. Without one it is `follow_up`.

Nearly every value is an option (`luna_vad --help`).

## Use

```
cargo build --release
..\target\release\luna_vad.exe --wav command.wav
..\target\release\luna_vad.exe --stdin --continuous     (raw 16 kHz mono int16 on stdin)
```

Output, one JSON line per event:
```
{"speech_start": true, "t": 1.024}
{"command": true, "part": 1, "start_s": 0.724, "end_s": 3.3, "dur_s": 2.576, "decision_s": 3.55, "reason": "turn", "smart_turn": 0.97, "trigger_s": 0.0, "wav": "commands\\command_0000724ms.wav"}
```
`reason` is `turn`, `silence`, `background`, `max`, `no_speech`, `new_trigger` or `end` (the audio ended, and this is
what was said until then). Long speech also sends `{"partial": true, ...}` for each piece before the last one, and a
short command that waits sends `{"short_waiting": true, "start_s": ..., "end_s": ...}` (a `command` still comes
after it). If a WAV cannot be written, the line has `"wav": null` and `error`. In a pipe or a file, accents come as
`\u00e9`, the same text to any reader of JSON.

It needs `onnxruntime.dll` (1.31 or newer), which it looks for in `--ort`, `ORT_DYLIB_PATH`, the exe folder and the
folder of this repository, and never in the folders of Windows. As a library: `luna_vad::Cutter`
(feed blocks of any length with `feed`, start with `trigger`).

## Results

60 commands with hesitations (pt-BR, real recordings of the author), clean and mixed with home noise,
other voices and music at 10 and 5 dB (300 noisy runs). A cut is a decision before the end of speech.

| | luna-vad | Silero + Smart Turn | LiveKit default (VAD + EOT) | Silero, 1 s silence | LiveKit VAD, 0.7 s |
|---|---|---|---|---|---|
| cuts, clean (of 60) | **0** | 0 | 9 | 8 | 14 |
| cuts, noisy (of 300) | **11** | 44 | 43 | 50 | 76 |
| … before any speech | 0 | 36 | 0 | 3 | 2 |
| never ended, noisy | 1 | 5 | 0 | 3 | 0 |
| mean latency, clean | 910 ms | 960 ms | 774 ms | 1024 ms | 723 ms |
| mean latency, noisy | 651 ms | 711 ms | 1018 ms | 1104 ms | 853 ms |
| CPU while listening | 25 ms/s | 12 ms/s | 22 ms/s | 3 ms/s | 0.5 ms/s |

With a real recording of a TV under 24 real commands, 18 closed within a minute, and all 24 within 5 s with the TV
10 dB lower (6 and 12 without the rule for it). A TV as loud as the voice still holds the command.

A Smart Turn ask takes ~44 ms. After 0.5 s of all-zero blocks (a headset's noise gate) the Silero VAD stops
running, until there is sound. It costs nothing at rest: it only runs after the trigger.

## Models

| file | sha256 |
|---|---|
| `models/silero_vad_16k_op15.onnx` | `59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b` |
| `models/smart-turn-v3.2-cpu.onnx` | `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f` |

## License

Apache 2.0 (see `../LICENSE` and `NOTICE`). The models keep their own licenses (`LICENSES/`).
