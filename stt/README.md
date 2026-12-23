# stt

What was said: the speech-to-text of the Luna assistant, after the wake word
([`wakeword/`](../wakeword)) and the command cut
([`vad/`](../vad)). Brazilian Portuguese first, local, on Windows, in Rust.

It runs [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (int8) on the CPU, so the
GPU stays with the LLM. The model was chosen in [`stt_bench/`](stt_bench), against six others, on real commands
with hesitations and household noise. On top of the model it adds:
- **confidence**: the model writes ordinary sentences even for noise; how sure it was tells most of them apart
  (`duvidoso`);
- **names**: a list of names it cannot spell. Where the text has something similar ("Javan"), the model scores the
  sentence with the name ("Djavan") on the same audio, and the name only stays if it fits.

## Use

```
cargo build --release
powershell -ExecutionPolicy Bypass -File ..\install.ps1      (the model, 3.1 GB, and onnxruntime.dll)
target\release\luna_stt.exe --wav command.wav
luna_vad --stdin --continuo | target\release\luna_stt.exe --events
```

A file that fails gets a line with `erro`; the others go on, and the exit code is 1.

`--events` reads the JSON lines of `luna_vad` (or `luna_engine --comando`) and writes them again, with the text in
each one that has a `wav`:
```
{"comando":true,"parte":1,"dur_s":5.392,"motivo":"silencio","wav":"...","texto":"Quero ouvir um samba... não, um disco da Gal Costa.","confianca":0.952,"nomes":[{"de":"Gau","para":"Gal","ganho":-4.1}],"stt_ms":849.0}
```
`duvidoso` marks what is probably not a command, or a text that the model, in a loop, never finished. The text
still comes, and who receives it decides. Less than 0.2 s of audio, or only zeros, does not go to the model and has
no text. The last piece of a long speech also brings `texto_completo`, with all of them. There, `texto` and
`confianca` are of the last piece alone, `duvidoso` means that no piece was clear, and `partes_com_erro` says how
many are missing or were cut in a loop.

Windows PowerShell 5.1 changes the encoding of what goes from one program to another. So in a pipe or a file `luna_stt`
writes accents as `\u00e9`, which is the same text to any reader of JSON. What it reads needs the encoding set first, or
an accent in the folder of the WAVs (`--out`) is lost on the way and the file is not found:
```
[Console]::OutputEncoding = $OutputEncoding = [Text.UTF8Encoding]::new($false)
```

Names go in `nomes.txt`, one per line, saved as UTF-8, next to the exe or in the root of the repository (git ignores it),
or wherever `--names` says.
`--model cohere-nano-int8` is the light option. Every option: `luna_stt --help`.

As a library: `Stt::open(&environment, folder, Options::default())`, then `transcribe(&samples)`. It uses the same
`ort` version as `luna_vad`, so both share one ONNX Runtime in the process.

## Results

540 clips of 60 real commands, clean and with noise; Ryzen 7 7800X3D, 4 threads. How it was measured, and what it
does not show (one speaker, 30 sentences), is in [stt_bench](stt_bench/README.md).

| | Cohere 2B (default) | Cohere Nano |
|---|---|---|
| word errors | 2.2% | 5.1% |
| commands with no error | 89% | 77% |
| "Djavan" right, with it in the list (of 18) | 18 | 18 |
| wrong names written, with 18 lookalikes in the list | 0 | 0 (1 in 260 clips of read speech) |
| noise clips that come out with text and no `duvidoso` (of 100) | 4 | 5 |
| right commands marked `duvidoso` | 0 | 0 |
| time per command (median) | 0.5 s | 0.15 s |
| RAM | 3.8 GB | 0.9 GB |
| CPU between commands | 0% | 0% |

luna_vad already stops 93 of those 100 noise clips; with both, 2 get through.

The limits for names and confidence were chosen on these same recordings, with a single name that is really said in
them: expect somewhat less elsewhere.

## License

Apache 2.0 (see `../LICENSE` and `NOTICE`). Audio, transcripts and model weights are never in this repository; the
one exception is the public-domain speech that the CI runs on (see `../NOTICE`).
