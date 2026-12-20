r"""Corta as gravações da coleta em clipes e grava a pasta Parquet no formato do bench do livekit.

uso: <python do venv do livekit> -I -X utf8 cortar.py [--entrada gravacoes] [--saida .] [--repetir 3]

Para cada aviso, procura a fala por energia na janela [aviso, aviso + período) e recorta do aviso
(no máximo 2,4 s antes do fim da palavra) até 0,6 s depois. O treino usa janelas de 2,56 s que terminam
0–0,6 s depois do fim da palavra e lê esse fim em `phrase_offset_s` (`wakeword_train/loop.py:1-6,108-118`,
`data.py:111-125`); clipes curtos são encaixados numa janela de zeros.
- "ei luna" isolado: category "positive", label 1.
- "ei luna, <pedido>" (sessão comando): positivo com fala emendada; o fim de "ei luna" é estimado como
  início da fala + duração mediana do seu "ei luna" isolado (a energia não separa as palavras).
  As frases com algo antes de "ei luna" vão só para o teste.
- emendas: cada positiva isolada de treino ganha uma cópia com outra fala sua colada logo depois
  (30–150 ms), para o modelo aprender a disparar sem esperar silêncio.
- frases parecidas: category "adversarial", label 0.
- sessões de ambiente: pedaços de 4 s, category "speech", label 0.
25% das falas de cada sessão (sorteio fixo) e o último quarto de cada ambiente ficam reservados para
teste em cortes\teste\ (WAV + teste.json); nunca entram no Parquet de treino.
As linhas de treino são repetidas `--repetir` vezes (o treino aumenta cada cópia de um jeito).
"""
import json
import random
import sys
import wave
from pathlib import Path

import numpy as np
from livekit_wakeword_bench.dataset import ShardWriter

TAXA = 16000
QUADRO = 320  # 20 ms
AQUI = Path(__file__).resolve().parent


def opcao(nome, padrao):
    return sys.argv[sys.argv.index(nome) + 1] if nome in sys.argv else padrao


def ler_wav(caminho):
    with wave.open(str(caminho), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def nivel_pausa(audio):
    """Nível das pausas na sessão inteira (o headset fecha a porta de ruído e fica em RMS ~0–1)."""
    q = audio[: len(audio) // QUADRO * QUADRO].astype(np.float64).reshape(-1, QUADRO)
    return float(np.percentile(np.sqrt((q ** 2).mean(axis=1)), 20))


def achar_fala(audio, ini, fim, pausa):
    """(início, fim) da fala em segundos dentro de [ini, fim), por energia; None se não houver."""
    a = audio[int(ini * TAXA): int(fim * TAXA)].astype(np.float64)
    q = a[: len(a) // QUADRO * QUADRO].reshape(-1, QUADRO)
    if not len(q):
        return None
    rms = np.sqrt((q ** 2).mean(axis=1))
    if pausa > 3:  # fundo ruidoso (TV): a sua voz no headset fica bem acima; pega só o trecho em volta do pico
        limiar = max(3 * pausa, 0.2 * rms.max(), 6.0)
        acima = np.flatnonzero(rms > limiar)
        pico = int(rms.argmax())
        grupos = np.split(acima, np.flatnonzero(np.diff(acima) > 15) + 1)  # junta buracos de até 300 ms ("ei" … "luna")
        acima = next(g for g in grupos if g[0] <= pico <= g[-1])
    else:
        limiar = max(3 * pausa, 0.12 * np.percentile(rms, 95), 6.0)
        acima = np.flatnonzero(rms > limiar)
    if len(acima) < 5:  # < 100 ms de fala
        return None
    return ini + acima[0] * QUADRO / TAXA, ini + (acima[-1] + 1) * QUADRO / TAXA


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    entrada = Path(opcao("--entrada", AQUI / "gravacoes"))
    saida = Path(opcao("--saida", AQUI))
    repetir = int(opcao("--repetir", 3))
    rng = random.Random("cortar")

    # 1ª passada: acha as falas, separa teste e treino, mede a duração do "ei luna" isolado
    sessoes, itens, perdidas = [], [], []
    for js in sorted(entrada.glob("*.json")):
        meta = json.loads(js.read_text(encoding="utf-8"))
        audio = ler_wav(js.with_suffix(".wav"))
        sessoes.append((meta, audio))
        if not meta["falas"]:
            continue
        pausa = nivel_pausa(audio)
        reserva = set(random.Random(f"teste:{meta['sessao']}").sample(range(len(meta["falas"])),
                                                                      k=len(meta["falas"]) // 4))
        for i, f in enumerate(meta["falas"]):
            fala = achar_fala(audio, f["aviso_s"] + 0.15, f["aviso_s"] + meta["periodo_s"] - 0.1, pausa)
            if fala is None:
                perdidas.append(f"{meta['sessao']} #{i + 1} {f['texto']!r}")
                continue
            itens.append({"meta": meta, "audio": audio, "i": i, "f": f, "on": fala[0], "fim": fala[1],
                          "teste": i in reserva or f.get("so_teste", False)})
    isoladas = [it["fim"] - it["on"] for it in itens if it["f"]["label"] == 1 and not it["f"].get("corrida")]
    dur_luna = float(np.median(isoladas)) if isoladas else 0.75
    # fala isolada longa demais = a energia pegou ruído (TV, música) junto, e o fim ficaria errado:
    # melhor descartar do que ensinar um fim de palavra no lugar errado
    teto = max(2.2 * dur_luna, 1.6)
    longas = [it for it in itens if not it["f"].get("corrida") and not 0.3 <= it["fim"] - it["on"] <= teto]
    perdidas += [f"{it['meta']['sessao']} #{it['i'] + 1} {it['f']['texto']!r} ({it['fim'] - it['on']:.2f} s)"
                 for it in longas]
    itens = [it for it in itens if it not in longas]
    # trechos de fala sua (frases parecidas de treino) para emendar depois das positivas isoladas
    falas_emenda = [it["audio"][int(it["on"] * TAXA): int(it["fim"] * TAXA)] for it in itens
                    if it["f"]["label"] == 0 and not it["teste"]]

    # 2ª passada: escreve
    treino = ShardWriter(saida / "parquet_reais", "train", TAXA)
    dir_teste = saida / "cortes" / "teste"
    dir_teste.mkdir(parents=True, exist_ok=True)
    teste, contagem = [], {}

    def conta(cat):
        contagem[cat] = contagem.get(cat, 0) + 1

    def escrever_teste(nome, clipe, info):
        with wave.open(str(dir_teste / f"{nome}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(TAXA)
            w.writeframes(clipe.tobytes())
        teste.append({"arquivo": f"{nome}.wav", **info})

    def linha(id_, clipe, label, cat, texto, on, off):
        base = {"id": id_, "label": label, "category": cat, "wake_word": "ei luna", "text": texto,
                "phrase": texto, "text_form": "isolated", "provider": "real", "voice_id": "usuario",
                "onset_s": round(on, 4), "offset_s": round(off, 4)}
        if cat == "positive":
            base.update(phrase_onset_s=round(on, 4), phrase_offset_s=round(off, 4))
        for r in range(repetir):
            treino.add(clipe.astype(np.float32) / 32768, {**base, "id": f"{id_}-r{r}"})

    for it in itens:
        meta, audio, f, i = it["meta"], it["audio"], it["f"], it["i"]
        av, sessao = f["aviso_s"], meta["sessao"]
        corrida = bool(f.get("corrida"))
        cat = "positive" if f["label"] == 1 else "adversarial"
        # fim da palavra: o da energia; em frase corrida, estimado pela duração do "ei luna" isolado
        off = it["on"] + dur_luna if corrida else it["fim"]
        c_ini = max(off - 2.4, av - 0.2, 0.0)  # não volta antes do aviso: a fala anterior pode ser "ei luna"
        c_fim = min((it["fim"] if corrida else off) + 0.6, av + meta["periodo_s"], len(audio) / TAXA)
        clipe = audio[int(c_ini * TAXA): int(c_fim * TAXA)]
        nome = f"{sessao}_{i:03d}"
        if it["teste"]:
            escrever_teste(nome, clipe, {
                "sessao": sessao, "label": f["label"], "categoria": cat, "texto": f["texto"],
                "estilo": f["estilo"], "corrida": corrida, "fim_fala_s": round(off - c_ini, 4)})
            continue
        linha(f"real-{nome}", clipe, f["label"], cat, f["texto"], it["on"] - c_ini, off - c_ini)
        conta("positive (corrida)" if corrida else cat)
        if cat == "positive" and not corrida and falas_emenda:  # cópia com fala emendada logo depois
            ate = clipe[: int((off - c_ini) * TAXA)]
            pausa = np.zeros(int(rng.uniform(0.03, 0.15) * TAXA), np.int16)
            resto = np.concatenate([falas_emenda[rng.randrange(len(falas_emenda))] for _ in range(2)])
            emenda = np.concatenate([ate, pausa, resto[: int(1.2 * TAXA)]])
            linha(f"real-{nome}-emenda", emenda, 1, "positive", "ei luna (emendado)", it["on"] - c_ini,
                  off - c_ini)
            conta("positive (emenda)")

    for meta, audio in sessoes:  # ambiente: pedaços de 4 s, último quarto para teste
        if meta["falas"]:
            continue
        sessao, ini, n = meta["sessao"], int(meta["ambiente_s"] * TAXA), 4 * TAXA
        pedacos = [audio[k: k + n] for k in range(ini, len(audio) - n + 1, n)]
        corte = int(len(pedacos) * 0.75)
        for k, p in enumerate(pedacos):
            if k >= corte:
                escrever_teste(f"{sessao}_{k:04d}", p, {"sessao": sessao, "label": 0, "categoria": "speech",
                                                        "texto": "", "estilo": "ambiente", "corrida": False})
                continue
            linha(f"real-{sessao}-{k:04d}", p, 0, "speech", "", 0.0, len(p) / TAXA)
            conta("speech")

    treino.flush()
    (dir_teste / "teste.json").write_text(json.dumps(teste, ensure_ascii=False, indent=1), encoding="utf-8")
    n_teste = {}
    for t in teste:
        k = t["categoria"] + (" (corrida)" if t.get("corrida") else "")
        n_teste[k] = n_teste.get(k, 0) + 1
    print(f"duração mediana do 'ei luna' isolado: {dur_luna:.2f} s")
    print(f"treino (clipes únicos, cada um ×{repetir}): {contagem}")
    print(f"teste reservado: {n_teste}")
    print(f"sem fala detectada ({len(perdidas)}): " + "; ".join(perdidas))


if __name__ == "__main__":
    main()
