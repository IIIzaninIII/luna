"""Junta os WAVs gerados + transcrições do ASR num conjunto Parquet no formato do wakeword-bench.

Rodar com o intérprete do livekit-wakeword (não instala nada nele):
  <project>\\livekit-wakeword\\.venv\\Scripts\\python.exe -I -X utf8 montar_parquet.py

Saídas: saida/data/train-*.parquet, saida_teste/data/test-*.parquet (vozes separadas), amostras/*.wav e
saida_wav/resumo.json (contagens e motivos de descarte, para o RELATORIO.md).

Marcas de tempo (energia em quadros de 10 ms, limiar = pico - 30 dB):
- onset_s/offset_s: começo/fim da fala inteira (o treino usa offset_s como fim das confusáveis);
- phrase_onset_s/phrase_offset_s: a palavra-chave. Nas formas isoladas = fala inteira. Em "ei luna, <comando>"
  o fim é o começo da primeira pausa (>= 50 ms) depois de 0,3 s, aceito só se bater com o fim de "luna" dado
  pelo Whisper (±0,25 s); nas positivas que não batem, a fala é descartada (o treino rotula pelo fim da palavra).
"""
from __future__ import annotations

import difflib
import json
import math
import random
import re
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from livekit_wakeword_bench.dataset import SCHEMA, ShardWriter

AQUI = Path(__file__).resolve().parent
WAVS = AQUI / "saida_wav"
SR = 16000
QUADRO = 160  # 10 ms
WAKE = "ei luna"

# 10% das vozes vão para o teste (vozes nunca vistas no treino). Kokoro pm_santa não entra em nenhuma
# mistura e Piper jeff é um locutor próprio; as do XTTS são sorteadas entre as que passaram no controle.
TESTE_FIXAS = {("kokoro", "pm_santa"), ("piper", "pt_BR-jeff-medium")}
N_TESTE_XTTS = 5
# voz inteira sai se menos desta fração das positivas dela passar no ASR (TTS que não sabe dizer "luna")
MIN_ACERTO_VOZ = 0.25
PROVIDER = {"kokoro": "kokoro-local", "piper": "piper-local", "xtts": "xtts-local", "f5": "f5-local"}


def origem(chave: tuple[str, str]) -> tuple[str, str]:
    """Clone F5 de um locutor XTTS conta como esse locutor na hora de separar treino/teste."""
    p, v = chave
    return ("xtts", v[3:]) if p == "f5" and v.startswith("f5:") else chave


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


RE_EI_LUNA = re.compile(r"\b(ei|hey|hei|e|i|oi|ai|ey)\s*luna\b")  # Whisper às vezes junta: "Eluna"
RE_LUNA = re.compile(r"\b(e|ei|i|hei)?luna\b")
RE_SEM_EI = re.compile(r"^luna\b|\b(olha|a|o|da|na)\s+luna\b")


def db(x: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(x, 1e-6))


def energia(a: np.ndarray) -> np.ndarray:
    n = len(a) // QUADRO
    q = a[: n * QUADRO].reshape(n, QUADRO).astype(np.float64)
    return db(np.sqrt((q ** 2).mean(axis=1)))


def extremos(e: np.ndarray) -> tuple[int, int, float]:
    thr = e.max() - 30
    acima = np.flatnonzero(e > thr)
    return int(acima[0]), int(acima[-1]) + 1, thr


def primeira_pausa(e: np.ndarray, ini: int, fim: int, thr: float, depois_s: float = 0.3, min_q: int = 5) -> int | None:
    """Índice do quadro onde começa a primeira pausa de >= min_q quadros depois de ini + depois_s."""
    abaixo = e < thr + 6  # pausa de vírgula no TTS raramente é silêncio digital
    k = ini + int(depois_s * 100)
    run = 0
    for i in range(k, fim):
        run = run + 1 if abaixo[i] else 0
        if run >= min_q:
            return i - run + 1
    return None


def pausa_antes(e: np.ndarray, ini: int, ate: int, thr: float, min_q: int = 5) -> int | None:
    """Fim da última pausa (>= min_q quadros) antes do quadro `ate`."""
    abaixo = e < thr + 6
    run, ult = 0, None
    for i in range(ini, min(ate, len(e))):
        run = run + 1 if abaixo[i] else 0
        if run >= min_q and (i + 1 >= len(e) or not abaixo[i + 1]):
            ult = i + 1
    return ult


def fim_palavra_asr(palavras: list, alvo: str, primeira: bool = True) -> tuple[float, float] | None:
    alvo = norm(alvo)
    achadas = [(s, e) for w, s, e, _ in palavras
               if alvo in norm(w).split() or (alvo == "luna" and RE_LUNA.search(norm(w)))]
    if not achadas:
        return None
    return achadas[0] if primeira else achadas[-1]


def carregar() -> tuple[list[dict], dict]:
    regs = []
    for arq in sorted(WAVS.glob("*.jsonl")):
        if arq.stem in ("asr", "tempos"):
            continue
        regs += [json.loads(l) for l in arq.read_text(encoding="utf-8").splitlines() if l.strip()]
    asr = {}
    if (WAVS / "asr.jsonl").exists():
        for l in (WAVS / "asr.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                asr[r["id"]] = r
    return regs, asr


def avaliar(r: dict, a: np.ndarray, asr: dict | None) -> tuple[dict | None, str]:
    """Devolve (marcas de tempo, "") ou (None, motivo do descarte)."""
    if len(a) < SR * 0.2 or not np.isfinite(a).all() or np.abs(a).max() < 1e-3:
        return None, "áudio vazio/curto"
    e = energia(a)
    ini, fim, thr = extremos(e)
    dur = (fim - ini) / 100
    if dur < 0.25:
        return None, "fala curta demais"
    lim = 1.2 + 0.09 * len(r["text"]) / r["speed"]
    if dur > lim:
        return None, "fala longa demais (alucinação)"
    if asr is None:
        return None, "sem transcrição"
    ht, tt = norm(asr["texto"]), norm(r["text"])
    sim = difflib.SequenceMatcher(None, ht, tt).ratio()
    pos = r["label"] == 1
    if not ht:
        return None, "ASR não ouviu nada"
    if pos:
        if not RE_LUNA.search(ht):
            return None, "ASR não ouviu 'luna'"
        if RE_SEM_EI.search(ht):  # o TTS engoliu o "ei": isso é a confusável "luna", não a palavra
            return None, "ASR ouviu 'luna' sem 'ei'"
        if sim < 0.5:
            return None, "texto ouvido difere"
    else:
        if RE_EI_LUNA.search(ht) and not RE_EI_LUNA.search(tt):
            return None, "ASR ouviu 'ei luna' numa confusável"
        if sim < 0.3:
            return None, "texto ouvido difere"
    m = {"onset": ini / 100, "offset": fim / 100, "p_on": ini / 100, "p_off": fim / 100, "sim": round(sim, 3)}
    forma = r["text_form"]
    if forma == "carrier_suffix":
        ultimo = r["phrase"].split()[-1]
        w = fim_palavra_asr(asr["palavras"], ultimo, primeira=True)
        # a pausa procurada é a que vem depois de "luna" (em "Ei, Luna, ..." há outra depois de "Ei,")
        apos = max(0.3, (w[0] + 0.1) - ini / 100) if w else 0.3
        g = primeira_pausa(e, ini, fim, thr, depois_s=apos)
        if g is not None and w is not None and abs(g / 100 - w[1]) <= 0.25:
            m["p_off"] = g / 100
        elif pos:
            return None, "fim de 'luna' incerto na frase"
        else:
            m["p_off"] = g / 100 if g is not None else (w[1] if w else math.nan)
    elif forma == "carrier_prefix":
        w = fim_palavra_asr(asr["palavras"], "ei", primeira=False) or fim_palavra_asr(asr["palavras"], "luna")
        if w is None:
            return None, "começo de 'ei luna' incerto"
        k = pausa_antes(e, ini, int(w[0] * 100) + 10, thr)
        m["p_on"] = k / 100 if k is not None else w[0]
    return m, ""


def preparar(a: np.ndarray, m: dict, rng: random.Random) -> tuple[np.ndarray, dict, float]:
    """Corta silêncios das pontas (deixa 0,15-0,35 s), sorteia o nível e reajusta as marcas."""
    pre, pos = rng.uniform(0.15, 0.35), rng.uniform(0.15, 0.35)
    i0 = int(m["onset"] * SR)
    i1 = int(m["offset"] * SR)
    fala = a[i0:i1]
    out = np.concatenate([np.zeros(int(pre * SR), np.float32), fala, np.zeros(int(pos * SR), np.float32)])
    alvo = rng.uniform(-28, -18)
    rms = math.sqrt(float((fala.astype(np.float64) ** 2).mean()))
    out = out * (10 ** (alvo / 20) / max(rms, 1e-6))
    pico = float(np.abs(out).max())
    if pico > 0.98:
        out *= 0.98 / pico
    nivel = 20 * math.log10(math.sqrt(float((out[int(pre * SR): int(pre * SR) + len(fala)].astype(np.float64) ** 2).mean())))
    d = pre - m["onset"]
    novo = {k: (m[k] + d if isinstance(m[k], float) and not math.isnan(m[k]) else m[k])
            for k in ("onset", "offset", "p_on", "p_off")}
    novo["offset"] = min(novo["offset"], len(out) / SR)
    return out.astype(np.float32), novo, round(nivel, 2)


def main() -> None:
    regs, asr = carregar()
    fon = json.loads((WAVS / "fonemas.json").read_text(encoding="utf-8"))
    dist = {c: v["distancia"] for c, v in fon["confusaveis"].items()}
    print(f"{len(regs)} falas geradas, {len(asr)} transcritas")

    aval, motivos = {}, defaultdict(Counter)
    por_voz = defaultdict(lambda: [0, 0])  # positivas: [aceitas, total]
    for r in regs:
        a, sr = sf.read(AQUI / r["wav"], dtype="float32")
        m, mot = avaliar(r, a, asr.get(r["id"]))
        chave = (r["provider"], r["voice_id"])
        if r["label"] == 1:
            por_voz[chave][1] += 1
            por_voz[chave][0] += m is not None
        if m is None:
            motivos[r["provider"]][mot] += 1
        else:
            aval[r["id"]] = m
    ruins = {k for k, (ok, n) in por_voz.items() if n and ok / n < MIN_ACERTO_VOZ}

    vozes_xtts = sorted({r["voice_id"] for r in regs if r["provider"] == "xtts"} - {v for p, v in ruins})
    teste = set(TESTE_FIXAS) | {("xtts", v) for v in random.Random(13).sample(vozes_xtts, min(N_TESTE_XTTS, len(vozes_xtts)))}

    for d in (AQUI / "saida" / "data", AQUI / "saida_teste" / "data"):
        if d.exists():
            shutil.rmtree(d)
    w_tr = ShardWriter(AQUI / "saida", "train", SR)
    w_te = ShardWriter(AQUI / "saida_teste", "test", SR)
    cont = defaultdict(Counter)
    amostras = []
    for r in regs:
        chave = (r["provider"], r["voice_id"])
        if r["id"] not in aval:
            continue
        if chave in ruins:
            motivos[r["provider"]]["voz descartada (poucas positivas ok)"] += 1
            continue
        no_teste = origem(chave) in teste
        rng = random.Random(r["seed"])
        a, _ = sf.read(AQUI / r["wav"], dtype="float32")
        out, m, nivel = preparar(a, aval[r["id"]], rng)
        neg = r["label"] == 0
        meta = {
            "id": r["id"], "label": r["label"], "category": r["category"], "wake_word": WAKE,
            "text": r["text"], "text_form": r["text_form"], "phrase": r["phrase"],
            "adversarial_distance": dist.get(r["phrase"], -1) if neg else 0,
            "provider": PROVIDER[r["provider"]], "model": r.get("model", ""), "voice_id": r["voice_id"],
            "voice_name": r.get("voice_name", r["voice_id"]), "gender": r.get("gender", ""), "accent": "pt-BR",
            "held_out_voice": no_teste, "speed": float(r["speed"]), "level_dbfs": nivel,
            "onset_s": round(m["onset"], 3), "offset_s": round(m["offset"], 3),
            "phrase_onset_s": round(m["p_on"], 3) if not math.isnan(m["p_on"]) else math.nan,
            "phrase_offset_s": round(m["p_off"], 3) if not math.isnan(m["p_off"]) else math.nan,
            "tts_key": r.get("tts_key", ""), "tts_input": r.get("tts_input", r["text"]),
        }
        assert set(meta) <= set(SCHEMA), set(meta) - set(SCHEMA)
        (w_te if no_teste else w_tr).add(out, meta)
        lado = "teste" if no_teste else "treino"
        cont[lado][f"{r['category']}"] += 1
        cont[lado + ":provedor"][f"{r['provider']}/{r['category']}"] += 1
        if neg:
            cont[lado + ":confusavel"][r["phrase"]] += 1
        else:
            cont[lado + ":forma"][r["text_form"]] += 1
        amostras.append((r, out, m))
    w_tr.flush()
    w_te.flush()

    # ~12 amostras para ouvir: positivas de vozes variadas e as confusáveis que mais disparam hoje
    am_dir = AQUI / "amostras"
    if am_dir.exists():
        shutil.rmtree(am_dir)
    am_dir.mkdir()
    rng = random.Random(5)
    escolhas, vistos = [], set()
    pedidos = ([("positive", "isolated", p) for p in ("kokoro", "piper", "xtts", "xtts")] +
               [("positive", "carrier_suffix", p) for p in ("piper", "xtts")] +
               [("positive", "carrier_prefix", "kokoro")] +
               [("adversarial", c, None) for c in ("ei lua", "ei lona", "ei lula", "ei luma", "aluna")])
    for cat, forma_ou_frase, prov in pedidos:
        cand = [x for x in amostras if x[0]["category"] == cat and x[0]["voice_id"] not in vistos
                and (x[0]["text_form"] == forma_ou_frase if cat == "positive" else x[0]["phrase"] == forma_ou_frase)
                and (prov is None or x[0]["provider"] == prov)]
        if cand:
            r, out, m = rng.choice(cand)
            vistos.add(r["voice_id"])
            nome = f"{len(escolhas) + 1:02d}_{'pos' if r['label'] else 'neg'}_{r['provider']}_{re.sub(r'[^A-Za-z0-9]+', '-', r['voice_id'])}_{re.sub(r'[^a-z0-9]+', '-', norm(r['text']))}.wav"
            sf.write(am_dir / nome, out, SR, subtype="PCM_16")
            escolhas.append({"arquivo": nome, "texto": r["text"], "voz": r["voice_id"], "provedor": r["provider"],
                             "fim_da_palavra_s": round(m["p_off"], 2)})

    resumo = {
        "geradas": dict(Counter(f"{r['provider']}/{r['category']}" for r in regs)),
        "descartes": {p: dict(c) for p, c in motivos.items()},
        "acerto_positivas_por_voz": {f"{p}/{v}": [ok, n] for (p, v), (ok, n) in sorted(por_voz.items())},
        "vozes_descartadas": sorted(f"{p}/{v}" for p, v in ruins),
        "vozes_teste": sorted(f"{p}/{v}" for p, v in teste),
        "contagens": {k: dict(c) for k, c in cont.items()},
        "treino": {"linhas": w_tr.n_rows, "segundos": round(w_tr.seconds, 1)},
        "teste": {"linhas": w_te.n_rows, "segundos": round(w_te.seconds, 1)},
        "amostras": escolhas,
    }
    (WAVS / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: resumo[k] for k in ("treino", "teste", "vozes_descartadas", "vozes_teste", "descartes")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
