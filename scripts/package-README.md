# Luna

A local voice assistant in Brazilian Portuguese, for Windows. **For now, Luna listens and writes**: say "ei luna" and a
command, and it comes out as text. Nothing leaves the computer.

This is the package with the program ready to run. The code, the measurements and the limits are in
https://github.com/IIIzaninIII/luna.

## Install

You need Windows 10 or 11 (x64) and the [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)
(x64, 14.44 or newer; most computers already have it, and the script warns if not). In PowerShell, in this folder:

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

It downloads the speech model (3.1 GB, and 3.8 GB of memory in use) and checks it. With `-Model cohere-nano-int8` it is
0.7 GB (0.9 GB of memory), with about twice the errors.

## Use

```powershell
.\luna_engine.exe --list                                          # the microphones
.\luna_engine.exe --mic --text                                    # the default one; --mic A50 picks by name
.\luna_engine.exe --mic --text --stt-model cohere-nano-int8       # if you installed only the light model
```

Say "ei luna" and a command. The text comes in the line with `"transcript": true`. Ctrl+C ends it, and `--help` shows
everything.

- The names the model cannot spell go in `names.txt`, in this folder, one per line, saved as UTF-8.
- The 50 newest commands are kept as WAV in `commands\`, in the folder you run it from; `--no-wav` keeps none.

## Settings

`.\luna_config.exe` opens a window to change the microphone, the speech model, the pauses and the rest. It saves
`settings.json`, in this folder, and `luna_engine --mic` reads it when it opens: close Luna and open it again after a
change. What you give on the command line wins, and `--no-settings` ignores the file.

## Licenses

Apache 2.0 (`LICENSE`). `NOTICE` lists the models and what they came from; the notices it mentions, and those of the
libraries inside the programs, are in `licenses\`. The "ei luna" model was trained partly with synthetic voices whose
licenses do not allow commercial use.
