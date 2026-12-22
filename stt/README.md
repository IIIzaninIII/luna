# luna-stt

What was said: the speech-to-text of the Luna assistant, after the wake word
([luna-wakeword](https://github.com/IIIzaninIII/luna-wakeword)) and the command cut
([luna-vad](https://github.com/IIIzaninIII/luna-vad)). Brazilian Portuguese first, local, on Windows, in Rust.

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
cd stt_bench && uv sync && uv run python download.py cohere-2b-int8 && cd ..      (3.1 GB, and onnxruntime.dll)
target\release\luna_stt.exe --wav command.wav
luna_vad --stdin --continuo | target\release\luna_stt.exe --events
```

`--events` reads the JSON lines of `luna_vad` (or `luna_engine --comando`) and writes them again, with the text in
each one that has a `wav`:
```
{"comando":true,"parte":1,"dur_s":5.392,"motivo":"silencio","wav":"...","texto":"Toca aquela música do... Como que é o nome? Do Djavan.","confianca":0.952,"nomes":[{"de":"Javan","para":"Djavan","ganho":-4.1}],"stt_ms":849.0}
```
`duvidoso` marks what is probably not a command; the text still comes, and who receives it decides. The last piece
of a long speech also brings `texto_completo`.

Names go in `nomes.txt`, one per line, in this folder (git ignores it) or wherever `--names` says.
`--model cohere-nano-int8` is the light option. Every option: `luna_stt --help`.

As a library: `Stt::open(&environment, folder, Options::default())`, then `transcribe(&samples)`. It uses the same
`ort` version as luna-vad, so both share one ONNX Runtime in the process.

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

luna-vad already stops 93 of those 100 noise clips; with both, 2 get through.

The limits for names and confidence were chosen on these same recordings, with a single name that is really said in
them: expect somewhat less elsewhere.

## License

Apache 2.0 (see `LICENSE` and `NOTICE`). Audio, transcripts and model weights are never in this repository.
