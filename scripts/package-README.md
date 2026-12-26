# Luna

A local voice assistant in Brazilian Portuguese, for Windows. **For now, Luna does little**: say "ei luna" and ask for the
time, the date, another volume ("volume em 30"), a program ("abre a calculadora", "fecha a calculadora"), a timer ("timer
de 10 minutos") or music ("pausa", "próxima", "toca Gal Costa"), and the answer appears in writing. Everything else only
comes out as text: the language model that will answer it is not in this package yet. Nothing leaves the computer, but for
the name of what you ask to play, if you connect Spotify in the Settings tab: it takes a Premium account.

This is the package with the program ready to run. The code, the measurements and the limits are in
https://github.com/IIIzaninIII/luna.

## Use

You need Windows 10 or 11 (x64). Unzip the whole package in a folder of yours, and open `Luna.exe`.

1. The first time, choose the speech model and press Download: the complete one (3.1 GB, and 3.8 GB of memory in use) or the
   light one (0.7 GB, 0.9 GB of memory, about twice the errors). An interrupted download goes on from where it was.
2. Press Start, and say "ei luna" and a command. The text and the answer appear in the window. Closing it ends
   Luna.

Windows may warn of an unknown publisher the first time, because the programs are not signed. If the Visual C++
Redistributable is missing, the window says so and opens Microsoft's page.

The window is in Portuguese if Windows is, and in English otherwise. In the Settings tab are the microphone, the pauses, the
names that the model cannot spell and the rest. The 50 newest commands are kept as WAV in `commands\`, in this folder; the
settings can change that or keep none.

`luna_brain.exe` is what answers, and `luna_engine.exe`, which it opens, is what listens. Both work with no window too:
`.\luna_engine.exe --help`.

## Licenses

Apache 2.0 (`LICENSE`). `NOTICE` lists the models and what they came from; the notices it mentions, and those of the
libraries inside the programs, are in `licenses\`. The "ei luna" model was trained partly with synthetic voices whose
licenses do not allow commercial use.
