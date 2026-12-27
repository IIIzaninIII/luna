# Luna

[![CI](https://github.com/IIIzaninIII/luna/actions/workflows/ci.yml/badge.svg)](https://github.com/IIIzaninIII/luna/actions/workflows/ci.yml)

A local voice assistant in Brazilian Portuguese, for Windows. Say "ei luna" and talk to her, or ask for the time, the
date, another volume, a program, a timer, a reminder or music: the answer appears in writing.

Nothing leaves the computer: the microphone, the models and the text all stay on it. The only exception is Spotify, off
until you connect it: the name of what you ask to play goes to its search. Only the language model uses the GPU, and it
leaves it to games.

## How it works

One program, `luna_engine` (Rust), listens 24 hours a day:

| step | what does it | made and measured in |
|---|---|---|
| 1. "ei luna" | a wake-word model of our own, trained with livekit-wakeword | [`wakeword/`](wakeword) |
| 2. where the command starts and ends | Silero VAD + Smart Turn v3.2, which waits through hesitations | [`vad/`](vad) |
| 3. what was said | Cohere Transcribe 2 on the CPU, with a confidence and a list of names | [`stt/`](stt) |

Another program, `luna_brain`, opens it, does what was said and answers ([`brain/`](brain)). It does whole sentences like
"que horas são?", "volume em 30", "abre a calculadora" and "timer de 10 minutos" by itself, at once. Everything else goes to
a language model in this computer, Qwen4 35B in llama.cpp, which also talks and remembers the last minutes.

- **Programs**: it opens those of the Start menu, and closes them as their own button does. What has something to save
  still asks.
- **Timers and reminders** ("me avisa em 20 minutos", "me lembra amanhã às nove de ligar pro dentista"): a notification of
  Windows and a sound, until "para", "ei luna" or the button in the window. They outlive a restart, and what was missed
  with Luna closed is told when she opens; while she is closed, nothing rings.
- **Memory**: "ei luna, lembra que a minha irmã se chama Lia" is kept until you say otherwise, and "o que você sabe sobre
  mim?", "esquece isso" and "esquece tudo" are what they seem. Only with "ei luna", for the TV may also say "lembra que".
  See [What she remembers](#what-she-remembers).
- **Volume**: of the computer, or of one program that has its sound open ("abaixa o Chrome", "muta o Discord"). "Diminui
  em 80%" takes 80% of what there is, so 50 becomes 10, and "diminui para 80%" leaves it at 80%.
  Spotify has a volume of its own, and "no Windows" is for the one of the mixer: "abaixa o Spotify no Windows".
- **Music**: "pausa", "próxima" and "que música é essa?" work with whatever plays, as the keys of the keyboard do. "Toca
  Gal Costa", "põe essa na fila", "curte essa música" and "toca minhas curtidas" are with Spotify: see
  [Spotify](#spotify).
- **What cannot be undone** (closing programs, erasing all the reminders or all the memory, turning the computer off, restarting it or
  putting it to sleep) waits for its own word, "pode fechar" or "pode desligar", in the next 30 seconds. "Sim" is not
  enough, and neither is a text that Luna is not sure of. The model can only ask for it: in the code, what does it needs a
  value that only that word makes.

After each answer Luna listens for 5 seconds more with no "ei luna": "volume em 30", and then "mais um pouco". Only a voice
about as loud as the last command counts, a speech of more than 10 seconds with no end is given up, and what is noise or
is not for Luna gets no answer, so that the TV does not start anything. "Ei luna" always works in the meantime.

The language model takes almost all of a GPU of 12 GB and 8 GB of RAM, so it is not always open. It closes when a program
is in full screen, or after 15 minutes with nobody calling (the settings change that), and opens again at the next "ei luna", in 8 to 16 seconds; the
whole sentences above still work. With less than 12 GB of RAM free, a smaller one opens, Gemma 4 12B, if it is here. If
the model or `luna_engine` falls, `luna_brain` opens it again.

## Install

You need Windows 10 or 11 (x64), [Rust](https://rustup.rs) with the Visual C++ build tools it asks for, and the
[Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) (x64, 14.44 or newer).
Most computers already have the last one; the script below looks for it, and warns if it is missing or old.

```powershell
git clone https://github.com/IIIzaninIII/luna
cd luna
powershell -ExecutionPolicy Bypass -File install.ps1
```

The script downloads the speech model and ONNX Runtime into this folder (3.2 GB), checks each file, and builds the engine.
With `-Model cohere-nano-int8` it is 0.8 GB, and with `-Model none` there is no text, only the cut command.
Run it again after a `git pull`: it checks what is already here and downloads only what is missing or wrong.

The language model is not in the script: `Luna.exe` downloads it, with llama.cpp. Without one, Luna knows only the whole
sentences. They need an NVIDIA card, of 8 GB or more, with a driver of version 580 or newer: other cards are not supported yet.

| | download | card | RAM in use | cases right | to decide |
|---|---|---|---|---|---|
| Qwen4 35B, the best | 30.9 GB | 12 GB | 8 GB | 99% | 0.6 s |
| Gemma 4 12B, for less memory | 7.0 GB | 8 GB | 0.8 GB | 98% | 1.9 s |

llama.cpp is 0.7 GB more. The window marks the one for your computer, and with both, Luna uses the smaller one when there is
little memory free. Under "Experimental" are the other 12 that were compared, with what each one got right: only the two above
are tested again in each version, and three of them have licenses of their own, with limits for companies. All were measured
on an RTX 4070 Ti of 12 GB with 32 GB of RAM: on other computers, the time and the memory may be others.

A model that you already have, in a `.gguf` file, can be added in the same tab ("Add a model from this computer"). It is used from
where it is, has to know how to call tools, and was not measured with Luna.

## Use

Open `Luna.exe` and press Start (after `install.ps1`, it is in `target\release`). Say "ei luna" and a command: the text
and the answer appear in the window. If a model is not here yet, the window offers to download it, and an interrupted download
goes on from where it was. Closing the window ends Luna.
It is in Portuguese if Windows is, and in English otherwise (`--lang en` or `--lang pt` chooses).

### With no window

`Luna.exe` only opens `luna_brain.exe`, which works alone too: it writes the lines of `luna_engine.exe`, and after them its
own, `{"answer": true, "text": "Volume em 30%."}`. What is said with no "ei luna" after an answer has `"follow_up": true`. For
the text alone, with no answers, there is `luna_engine.exe`:

```powershell
.\target\release\luna_engine.exe --list              # the microphones
.\target\release\luna_engine.exe --mic --text        # the default one; --mic "A50 Mic" picks by name
.\target\release\luna_engine.exe --mic --text --stt-model cohere-nano-int8   # with only the light model installed
```

Say "ei luna" and a command. The text is in the `transcript` line:

```
{"command": true, "part": 1, "dur_s": 5.392, "reason": "silence", "wav": "commands\\...", ...}
{"transcript": true, "final": true, "part": 1, "text": "Quero ouvir um samba... não, um disco da Gal Costa.", "confidence": 0.94, "names": [{"from": "Gau", "to": "Gal", "gain": -3.5}], "stt_ms": 716, ...}
```

- `"doubtful": true` marks what is probably noise, or a text that the model, in a loop, never finished. The text still
  comes, and who receives it decides.
- Long speech comes in pieces (`"final": false`), and the last line has all of it in `full_text`. In that line
  `text` and `confidence` are of the last piece alone, `doubtful` means that no piece was clear, and
  `failed_parts` says how many are missing or were cut in a loop.
- **Names** the model cannot spell go in `names.txt`, in this folder, one per line, saved as UTF-8. Git ignores the file.
- The 50 newest commands (500 MB at most) are kept as WAV in `commands\`, in the folder you run it from; `--no-wav`
  keeps none. Files with other names in that folder are never deleted.
- `--protocol` takes the audio on stdin (16 kHz int16) instead, for another program to use the engine.
  `--help` shows everything.

### Settings

The Settings tab has the microphone, the speech model, how easily "ei luna" wakes it, the pauses, the TV, the recordings
and the names. Of the brain, it has the personality (warm, good-humored, only the essential or formal), the language model, how
much memory it may use, after how long with nobody calling it leaves the GPU, and a limit for the speed of the downloads. The
rest is under Advanced. Saving opens Luna again with them.

### Spotify

To play by the name, and for the queue, the order, the time, the volume of Spotify alone, the other devices, what you like,
your playlists and podcasts, Luna uses the Web API of Spotify with an app that you create, and it takes a Premium account. The
Settings tab has the steps: create the app in the [panel](https://developer.spotify.com/dashboard) with the Redirect URI
`http://127.0.0.1:8817/callback`, paste its Client ID (never the Client Secret) and log in in the browser. Spotify asks for
the login again every 180 days.

- The access is in the Credential Manager of Windows, and in no file. "Disconnect" erases it.
- What Spotify answers is only shown to you. The language model does not read it, as their terms ask, so it does not know
  the name of what is playing. The same goes for "que música é essa?", with any program.
- **Their [policy](https://developer.spotify.com/policy) does not allow voice control**, so they may cut the access of your
  app. Pausing and skipping do not depend on it.

### What she remembers

She keeps what you ask for ("ei luna, lembra que...") and, when a conversation stops, what matters in what you told her: who
you are, people, tastes, routine, projects. The model reads the conversation once more, some 8 seconds after the last answer,
and "ei luna" stops that at once. What was kept appears in the Luna tab, with a button to undo it. What was said with
no "ei luna", which may be the TV, what was not well heard and what was asked of a tool, music included, are not looked at. But
the answer to her "se você me disser, eu guardo" is kept with no "ei luna". A trip or an exam has a last day,
and leaves the memory after it. With a program in full screen the model is closed, and nothing is kept that way.
`"memory-alone": false` turns only this off.

The Memory tab has all of it, to correct, delete and undo, and what she may keep. A change there counts from the next request.
What a fact corrected stays with it, to go back to, until the fact is deleted. What is deleted leaves the disk at once, and can
only be undone while the window is open.

It is in `memory/`, in this folder (git ignores it): one text file for each subject, with one fact in each line, that you may
also read and change in any editor. Nothing of it leaves this computer, and whole conversations are never there. It is plain
text: any program that you run can read it.

What may be kept is decided by the program, and not by the model, for each kind of thing. In `settings.json`, `never`, `ask`,
`mark` (as sensitive: only told when you ask about it) or `keep`:

| setting | what | default |
|---|---|---|
| `memory-password` | passwords and codes | `never` |
| `memory-document` | CPF, RG and others | `never` |
| `memory-bank` | cards and accounts | `never` |
| `memory-health`, `memory-money`, `memory-address` | health, money, address and telephone | `mark` |
| `memory-others` | of other people | `mark` |

`memory-blocked` has words of yours, with `|` between them: what has one of them is never kept. `"memory": false` turns all of
it off. The numbers of a CPF or a card are known by their sum, and a password by a word like "senha" in what you said; for
the rest, the model says which kind it is, and it may be wrong.

### The file

The other settings go to `settings.json`, in this folder (git ignores it, as it does `reminders.json`, where the reminders are), with
only what is not the default. `luna_engine --mic` reads the file when it opens. With that file:

- `--mic` alone is enough: the text comes unless you turned it off.
- What you give on the command line wins, and `--no-settings` ignores the file.
- `--wav` and `--protocol` never read it, so a measurement does not change with your settings.

### Keep it running

Nothing here starts Luna with Windows. For that, run this once, in PowerShell, in this folder. It creates a task in
Task Scheduler, without the defaults that do not suit a program for 24 hours a day (closed after 72 h, low priority,
off on battery):

```powershell
$exe = ".\target\release\luna_engine.exe"     # in the release package: .\luna_engine.exe
New-Item -ItemType Directory -Force commands | Out-Null
$task = @{
    TaskName  = "Luna"
    Action    = New-ScheduledTaskAction -Execute cmd.exe -WorkingDirectory "$PWD" -Argument (
        # with only the light model installed: --text --stt-model cohere-nano-int8
        "/c $exe --mic --text >> commands\luna.jsonl 2>> commands\luna.log")
    # every minute: if it is already open nothing happens, and if it ended, for whatever reason, it opens again
    Trigger   = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 1)
    Settings  = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit 0 -Priority 5 `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    # only while you are logged on: without that there is no microphone
    Principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive
}
Register-ScheduledTask @task
```

Run the same command by hand first, and see that it writes your commands: a task that fails opens again every minute, and
the reason is only in `commands\luna.log`. It opens within a minute, in a window that stays empty. The text goes to `commands\luna.jsonl`, which keeps **everything
that was said to Luna** and grows until you delete it, and the messages go to `commands\luna.log`. In a file, accents come as `\u00e9`; to read it:
`Get-Content commands\luna.jsonl | ConvertFrom-Json | Where-Object transcript | ForEach-Object text`. To stop it, run
`Disable-ScheduledTask Luna` and close the window (`Enable-ScheduledTask Luna` brings it back); to remove the task,
`Unregister-ScheduledTask Luna`. Do that before `install.ps1` too: it cannot replace a program that is open.

## Results

On a Ryzen 7 7800X3D with a headset (Astro A50), one speaker. How each was measured, and its limits, is in the
folder of each step and in [`engine/REPORT.md`](engine/REPORT.md).

| | |
|---|---|
| "ei luna" detected, near the microphone / with the TV on | 20 of 20 / 15 to 17 of 20 (it changes when the same audio starts up to 70 ms later) |
| false alarms in 16.4 h of Portuguese speech | 0.06 per hour |
| commands with hesitations cut in the middle | 0 of 60; 5 of 480 (1%) with the same 60 started at 8 different points |
| end of speech → command closed | median 0.26 s, mean 0.91 s |
| command closed within a minute with a TV talking, as loud as it was / 10 dB lower (some of the TV may come along) | 18 of 24 / 24 of 24 |
| command closed → text | 0.4 to 0.7 s |
| words wrong, over 540 clips clean and with noise | 2.2% |
| commands with no error, in the same clips | 89% |
| memory | 3.8 GB (0.9 GB with `cohere-nano-int8`, which gets 5.1% of the words wrong) |

These come from recordings. The whole chain was tested on 8 commands put together from recordings: all 8 were
detected, cut and written, one of them with a wrong word. It also worked live, with the microphone (not measured). A very quiet voice still fails to wake it.

## Roadmap

What is planned until 1.0. The order may change, there are no dates, and each version comes out when it reaches its goals in
tests and in daily use.

| version | what comes | ready when |
|---|---|---|
| 0.1 to 0.3 (done) | she listens, understands, does, answers in writing and remembers | |
| **0.4: she speaks** | a voice in Brazilian Portuguese that runs in this computer; "ei luna" interrupts it, and it can be turned off | she does not wake or answer herself, and speaking leaves the GPU to the language model |
| **0.5: she looks things up** | search on the internet and the weather, for what a local model does not know or gets wrong. Off until you turn it on | an answer from the internet says where it came from, and nothing of the memory goes along |
| **0.6: she is always there** | she opens with Windows, stays by the clock, and hears a quiet voice, or one with the TV on, better | days with nobody opening her again, and more than the 15 to 17 of 20 "ei luna" of today with the TV on |
| **0.7: help from the cloud** | a larger model of OpenAI or Anthropic, with a key of your own, only when you ask for it. Off until you turn it on | she asks before anything sensitive is sent, and everything else works without it |
| **0.8: more tools** | tools made by others, with MCP | what comes from outside waits for a confirmation until you trust it |
| **0.9: for other computers** | an installer, updates from the window, and tests on cards and microphones other than the ones of today | somebody who never saw the project installs and uses her with no help |
| **1.0** | nothing new: only corrections | see below |

1.0 comes out when:

- everything in [Results](#results) was measured again, with more than one speaker, and is at least as good;
- nothing that cannot be undone was ever done without its own word;
- she was used every day for a month without losing a reminder or a memory;
- settings and memory of an older version open in the new one.

Everything that needs the internet stays optional: listening, understanding, answering and remembering are to work without it.

## Layout

| | |
|---|---|
| `engine/` | `luna_engine.exe`, which listens. [`REPORT.md`](engine/REPORT.md) has how it works inside, every measurement and the options in detail |
| `wakeword/` | the "ei luna" model, how it was trained and tested |
| `brain/` | `luna_brain.exe`, which understands, does and answers, and `brain_bench/`, which compared the language models |
| `app/` | `Luna.exe`, the window: the download of the models, Start and Stop, what was said and answered, the memory and the settings |
| `vad/` | where the command starts and ends: library, small program and the two models |
| `common/` | what the programs share: finding their files, the settings, the memory, ONNX Runtime, JSON lines, opening each other |
| `stt/` | speech to text: library, small program and `stt_bench/`, which compared the models |
| `install.ps1` | downloads and builds |
| `scripts/` | what the release package needs: the license notices of the crates and its README |

Until 2026-12-22 `wakeword/`, `vad/` and `stt/` were repositories of their own (luna-wakeword, luna-vad and luna-stt); their history
came along.

## License

Apache 2.0 (see `LICENSE` and `NOTICE`, which lists the models, the speech that the CI runs on and what is downloaded,
with their licenses). The "ei luna" model was trained partly with synthetic voices from XTTS-v2 and F5-TTS, whose
licenses do not allow commercial use. No recording, name or transcript of the owner is in this repository: the examples
are invented, and the sentences of the tests come from scripts written to be read aloud.
