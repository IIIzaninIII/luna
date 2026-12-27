# Luna

A local voice assistant in Brazilian Portuguese, for Windows. Say "ei luna" and talk to her, or ask for the time, the date,
another volume, a program, a timer, a reminder or music: the answer appears in writing. Nothing leaves the computer, but for
the name of what you ask to play, if you connect Spotify in the Settings tab: it takes a Premium account.

This is the package with the program ready to run. The code, the measurements and the limits are in
https://github.com/IIIzaninIII/luna.

## Use

You need Windows 10 or 11 (x64). Unzip the whole package in a folder of yours, and open `Luna.exe`.

1. The first time, choose the models and press Download. An interrupted download goes on from where it was.
   - **Speech**, which Luna does not work without: the complete one (3.1 GB, and 3.8 GB of memory in use) or the light one
     (0.7 GB, 0.9 GB of memory, about twice the errors).
   - **Language**, to talk and to understand any way of asking: Qwen4 35B (30.9 GB, for a card of 12 GB and 32 GB of memory) or
     Gemma 4 12B (7 GB, for a card of 8 GB). The window marks the one for your computer. They need an NVIDIA card with a
     recent driver, and llama.cpp, which comes along (0.7 GB). Without one, Luna only does whole sentences like "que horas
     são?", "volume em 30", "abre a calculadora" and "timer de 10 minutos".
2. Press Start, and say "ei luna" and a command. The text and the answer appear in the window. Closing it ends
   Luna.

Luna remembers what you ask her to ("ei luna, lembra que...") and, when the conversation stops, what matters in what you told
her. It is in plain text in `memory\`, in this folder. The Memory tab shows all of it, to correct, delete or turn off.

Windows may warn of an unknown publisher the first time, because the programs are not signed. If the Visual C++
Redistributable is missing, the window says so and opens Microsoft's page.

The window is in Portuguese if Windows is, and in English otherwise. In the Settings tab are the microphone, the personality, the
language model, the pauses, the names that the model cannot spell and the rest. The 50 newest commands are kept as WAV in `commands\`, in this folder; the
settings can change that or keep none.

`luna_brain.exe` is what answers, and `luna_engine.exe`, which it opens, is what listens. Both work with no window too:
`.\luna_engine.exe --help`.

## Licenses

Apache 2.0 (`LICENSE`). `NOTICE` lists the models and what they came from; the notices it mentions, and those of the
libraries inside the programs, are in `licenses\`. The "ei luna" model was trained partly with synthetic voices whose
licenses do not allow commercial use.
