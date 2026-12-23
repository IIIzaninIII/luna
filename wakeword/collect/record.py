r"""Guided recording of real speech for training the "ei luna" wake word (phase 1).

Run (in PowerShell, from the collect folder):
    ..\..\..\openwakeword\.venv\Scripts\python.exe -I -X utf8 record.py            (every session not yet recorded)
    ..\..\..\openwakeword\.venv\Scripts\python.exe -I -X utf8 record.py normal     (only that session; redoes it if it exists)
Options: --list (microphones), --mic N (default: the Windows default, i.e. the headset).

Each session records one continuous WAV (16 kHz mono) and a JSON with the time and text of every prompt,
in recordings\<session>.wav/.json. Every 4 s the screen shows what to say: sometimes "ei luna", sometimes a
similar-sounding phrase (those are NOT the wake word; say exactly what is shown). Made a mistake or coughed?
Just keep going.
The phrases themselves are Portuguese on purpose: they are the training content.
"""
import json
import random
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

RATE = 16000
PERIOD = 4.0      # seconds between prompts
PROMPT = 2.6      # seconds the text stays on screen
AMBIENT = 5.0     # initial silence (measures the background noise)
OUT = Path(__file__).resolve().parent / "recordings"
PHRASE = "ei luna"
# the 16 confusables from the v2 training + 4 that were never trained on
CONFUSABLES = ["ei lua", "ei luma", "ei duna", "ei lina", "ei lona", "luna", "ei lula", "e a lua", "a lua",
               "ei, Lu", "aluna", "Luana", "ei luan", "ei, uma", "lunar", "ei lúcia",
               "ei, luz", "ei, Bruna", "ei, nunca", "ei, juma"]

# "ei luna" run into a request with no pause (the v1 model does not fire on run-on speech: livekit's
# training only has the wake word followed by silence or English sentences,
# `livekit_wakeword_bench/text.py:11-24`)
COMMANDS = ["que horas são?", "liga a luz da sala", "toca uma música", "como está o tempo hoje?",
            "abre o navegador", "desliga o computador", "qual é a minha agenda?", "aumenta o volume",
            "me lembra de beber água", "pausa a música", "que dia é hoje?", "manda uma mensagem",
            "pesquisa receita de bolo", "fecha essa janela", "tudo bem?", "anota uma coisa",
            "liga o ventilador", "próxima música", "quanto é dois mais dois?", "desliga a luz"]
# with something before the wake word: the onset of "ei luna" cannot be found from energy, so test only
PREFIXES = ["Bom dia,", "Olha,", "Então,", "Eu estava pensando,", "Escuta,"]
PERIODS = {"comando": 6.0}

# Session ids are kept in Portuguese: they name the recorded files (recordings\<id>.wav) and the
# held-out clips (<id>_NNN.wav). comando = command, baixo = quiet, ritmo = pace, variado = varied,
# ambiente = ambient, tv_alta = loud TV.
# session: (instruction, [(style, how many "ei luna")], repetitions per confusable, ambient minutes)
SESSIONS = {
    "normal": ("Normal voice, the way you would call the assistant.",
               [("", 60)], 2, 0),
    "comando": ("Say the whole sentence in one go, like a real request, with NO pause after \"ei luna\".",
                [], 0, 0),
    "baixo": ("QUIET voice, as if someone were asleep in the next room (quiet, but not a whisper).",
              [("", 50)], 1, 0),
    "ritmo": ("Change the pace as shown on screen: fast or slow.",
             [("fast", 30), ("slow", 30)], 1, 0),
    "tv": ("Turn on the TV, a video or music at normal room volume and speak with a normal voice.",
           [("", 60)], 2, 0),
    "variado": ("Use the manner shown on screen (tired, asking, calling out, in passing).",
               [("tired", 18), ("asking", 18), ("calling out loud", 17), ("in passing, no pause", 17)], 4, 0),
    "ambiente1": ("Do NOT say \"ei luna\". Spend 10 min doing your usual things near the microphone: talking, "
                 "watching videos, listening to music, typing. Talking normally helps.", [], 0, 10),
    "ambiente2": ("Do NOT say \"ei luna\". Another 10 min of everyday sound, ideally different from the last one "
                 "(TV/video with speech, a call, music with vocals).", [], 0, 10),
    "ambiente3": ("Do NOT say \"ei luna\". Last 10 min: room silence, fan, keyboard, or whatever is usual "
                 "while the assistant is waiting.", [], 0, 10),
    # r2: very loud TV (r1 only gets 14/20 on the old T4 with TV; see verifier\RESULTS.md)
    "tv_alta": ("TV or video WITH PEOPLE TALKING (soap opera, news, podcast) VERY LOUD, louder than a conversation. "
                "Speak with your normal voice, the way you would really call the assistant with the TV like that.",
                [("", 50)], 1, 0),
    "tv_alta2": ("Very loud TV again, but with OTHER content (another channel, a movie, music with vocals, a match). "
                 "Normal voice; moving around the room is even better.", [("", 50)], 1, 0),
    "ambiente_tv": ("Do NOT say \"ei luna\". 8 min of very loud TV only (switch channel or video halfway). "
                   "You may talk normally over it, just do not say the wake word.", [], 0, 8),
}
# minimum RMS of the background measured in the first 5 s (old T4 with TV: 47; "tv" session: 38)
TARGET_RMS = {"tv_alta": 80, "tv_alta2": 80, "ambiente_tv": 80}


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def script(name):
    _, styles, n_conf, _ = SESSIONS[name]
    if name == "comando":  # 60 "ei luna, <request>" (train and test) + 20 with something before (test only)
        rng = random.Random("collect:command:prefix")
        utts = [{"text": f"Ei Luna, {c}", "style": "", "label": 1, "run_on": True, "test_only": False}
                for c in COMMANDS * 3]
        utts += [{"text": f"{rng.choice(PREFIXES)} ei Luna, {c}", "style": "", "label": 1, "run_on": True,
                  "test_only": True} for c in COMMANDS]
        random.Random("collect:command").shuffle(utts)
        return utts
    utts = [{"text": PHRASE, "style": s, "label": 1} for s, n in styles for _ in range(n)]
    utts += [{"text": c, "style": "", "label": 0} for c in CONFUSABLES for _ in range(n_conf)]
    random.Random(f"collect:{name}").shuffle(utts)
    return utts


def record(name, mic):
    instruction, _, _, minutes = SESSIONS[name]
    utts = script(name)
    period = PERIODS.get(name, PERIOD)
    prompt = period - (PERIOD - PROMPT)
    duration = minutes * 60 if minutes else len(utts) * period
    print("\n" + "=" * 64)
    print(f"Session: {name.upper()}  (~{duration / 60 + 0.2:.0f} min)")
    print(instruction)
    input("When you are ready, press Enter and stay silent for 5 s... ")

    blocks, lock = [], threading.Lock()

    def cb(data, frames, t, status):
        with lock:
            blocks.append(bytes(data))

    def samples():
        with lock:
            return sum(len(b) for b in blocks) // 2

    with sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=1280,
                           device=mic, callback=cb):
        print("(recording background sound...)")
        time.sleep(AMBIENT)
        if name in TARGET_RMS:
            with lock:
                start = np.frombuffer(b"".join(blocks), dtype=np.int16).astype(np.float64)
            rms = float(np.sqrt(np.mean(start ** 2))) if len(start) else 0.0
            if rms < TARGET_RMS[name]:
                print(f"   WARNING: the background is at {rms:.0f} (target: {TARGET_RMS[name]} or more). "
                      "Turn the TV up now; the recording goes on.")
            else:
                print(f"   background at {rms:.0f}: good volume.")
        if minutes:
            end = time.perf_counter() + minutes * 60
            while (left := end - time.perf_counter()) > 0:
                print(f"\r   recording ambient sound... {left / 60:4.1f} min left   ", end="", flush=True)
                time.sleep(min(5.0, left))
        else:
            t0 = time.perf_counter()
            for i, u in enumerate(utts):
                time.sleep(max(0.0, t0 + i * period - time.perf_counter()))
                u["prompt_s"] = round(samples() / RATE, 3)
                manner = f" ({u['style']})" if u["style"] else ""
                print(f'\r   >>> say "{u["text"]}"{manner}  [{i + 1}/{len(utts)}] <<<                ',
                      end="", flush=True)
                time.sleep(prompt)
                print(f"\r   ... [{i + 1}/{len(utts)}]" + " " * 60, end="", flush=True)
            time.sleep(period - prompt + 1.0)
    print()

    audio = np.frombuffer(b"".join(blocks), dtype=np.int16)
    OUT.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUT / f"{name}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(audio.tobytes())
    amb = audio[: int(AMBIENT * RATE)].astype(np.float64)
    meta = {"session": name, "phrase": PHRASE, "instruction": instruction, "period_s": period, "prompt_duration_s": prompt,
            "ambient_s": AMBIENT, "ambient_rms": round(float(np.sqrt(np.mean(amb ** 2))), 1),
            "microphone": sd.query_devices(mic, "input")["name"],
            "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"), "utterances": [] if minutes else utts}
    (OUT / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved: {name}.wav ({len(audio) / RATE / 60:.1f} min, background RMS {meta['ambient_rms']})")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--list" in sys.argv:
        print(sd.query_devices())
        return
    mic = option("--mic")
    mic = int(mic) if mic is not None else None
    asked = [a for a in sys.argv[1:] if a in SESSIONS]
    queue = asked or [s for s in SESSIONS if not (OUT / f"{s}.json").exists()]
    if not queue:
        print("Every session has been recorded. To redo one: record.py <name>")
        return
    print(f"Microphone: {sd.query_devices(mic, 'input')['name']}")
    print("Sessions this round: " + ", ".join(queue) + ". You can stop between them (Ctrl+C) and resume later.")
    for s in queue:
        record(s, mic)
    print("\nDone.")


if __name__ == "__main__":
    main()
