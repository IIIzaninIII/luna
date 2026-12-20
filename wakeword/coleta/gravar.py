r"""Coleta guiada de gravações reais para o treino do acionador "ei luna" (fase 1).

Rodar (no PowerShell, na pasta acionador\coleta):
    ..\..\openwakeword\.venv\Scripts\python.exe -I -X utf8 gravar.py            (todas as sessões que faltam)
    ..\..\openwakeword\.venv\Scripts\python.exe -I -X utf8 gravar.py normal     (só essa sessão; refaz se já existir)
Opções: --listar (microfones), --microfone N (padrão: o do Windows, o headset).

Cada sessão grava um WAV contínuo (16 kHz mono) e um JSON com o instante e o texto de cada aviso,
em gravacoes\<sessao>.wav/.json. A cada 4 s aparece o que dizer: às vezes "ei luna", às vezes uma frase
parecida (essas NÃO são a palavra; diga exatamente o que aparece). Errou ou tossiu? Siga em frente.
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

TAXA = 16000
PERIODO = 4.0     # segundos entre avisos
AVISO = 2.6       # segundos que o texto fica na tela
AMBIENTE = 5.0    # silêncio inicial (mede o ruído de fundo)
SAIDA = Path(__file__).resolve().parent / "gravacoes"
FRASE = "ei luna"
# as 16 confusáveis do treino da v2 + 4 que nunca entraram no treino
CONFUSAS = ["ei lua", "ei luma", "ei duna", "ei lina", "ei lona", "luna", "ei lula", "e a lua", "a lua",
            "ei, Lu", "aluna", "Luana", "ei luan", "ei, uma", "lunar", "ei lúcia",
            "ei, luz", "ei, Bruna", "ei, nunca", "ei, juma"]

# "ei luna" emendado num pedido, sem pausa (o modelo v1 não dispara em frase corrida: o treino do livekit
# só tem a palavra seguida de silêncio ou de frases em inglês, `livekit_wakeword_bench/text.py:11-24`)
COMANDOS = ["que horas são?", "liga a luz da sala", "toca uma música", "como está o tempo hoje?",
            "abre o navegador", "desliga o computador", "qual é a minha agenda?", "aumenta o volume",
            "me lembra de beber água", "pausa a música", "que dia é hoje?", "manda uma mensagem",
            "pesquisa receita de bolo", "fecha essa janela", "tudo bem?", "anota uma coisa",
            "liga o ventilador", "próxima música", "quanto é dois mais dois?", "desliga a luz"]
# com algo antes da palavra: o início de "ei luna" não sai da energia, então essas só servem de teste
PREFIXOS = ["Bom dia,", "Olha,", "Então,", "Eu estava pensando,", "Escuta,"]
PERIODOS = {"comando": 6.0}

# sessão: (instrução, [(estilo, quantas "ei luna")], confusáveis por frase, minutos de ambiente)
SESSOES = {
    "normal": ("Voz normal, do jeito que você chamaria o assistente.",
               [("", 60)], 2, 0),
    "comando": ("Diga a frase inteira de uma vez, como um pedido de verdade, SEM pausa depois de \"ei luna\".",
                [], 0, 0),
    "baixo": ("Voz BAIXA, como se alguém dormisse no quarto ao lado (baixa, mas não sussurro).",
              [("", 50)], 1, 0),
    "ritmo": ("Varie o ritmo conforme pedido na tela: rápido ou devagar.",
              [("rápido", 30), ("devagar", 30)], 1, 0),
    "tv": ("Ligue TV, vídeo ou música num volume normal de sala e fale com voz normal.",
           [("", 60)], 2, 0),
    "variado": ("Siga o jeito pedido na tela (cansado, perguntando, chamando, de passagem).",
                [("cansado", 18), ("perguntando", 18), ("chamando alto", 17), ("de passagem, sem pausa", 17)], 4, 0),
    "ambiente1": ("NÃO diga \"ei luna\". Fique 10 min fazendo o de sempre perto do microfone: conversar, "
                  "ver vídeo, ouvir música, digitar. Falar normalmente ajuda.", [], 0, 10),
    "ambiente2": ("NÃO diga \"ei luna\". Mais 10 min de som do dia a dia, de preferência diferente do anterior "
                  "(TV/vídeo com fala, ligação, música com voz).", [], 0, 10),
    "ambiente3": ("NÃO diga \"ei luna\". Últimos 10 min: silêncio do quarto, ventilador, teclado, ou o que "
                  "for comum quando o assistente fica esperando.", [], 0, 10),
    # r2: TV bem alta (o r1 acerta só 14/20 no T4 antigo com TV; ver acionador\verificador\RESULTADO.md)
    "tv_alta": ("TV ou vídeo COM GENTE FALANDO (novela, jornal, podcast) BEM ALTO, mais alto que uma conversa. "
                "Fale com sua voz normal, do jeito que chamaria o assistente de verdade com a TV assim.",
                [("", 50)], 1, 0),
    "tv_alta2": ("De novo TV bem alta, mas com OUTRO conteúdo (outro canal, filme, música com voz, futebol). "
                 "Voz normal; se mudar de lugar no cômodo, melhor ainda.", [("", 50)], 1, 0),
    "ambiente_tv": ("NÃO diga \"ei luna\". 8 min só de TV bem alta (troque de canal ou de vídeo no meio). "
                    "Pode conversar normalmente por cima, só não diga a palavra.", [], 0, 8),
}
# RMS mínimo do som de fundo medido nos 5 s iniciais (T4 antigo com TV: 47; sessão "tv": 38)
ALVO_RMS = {"tv_alta": 80, "tv_alta2": 80, "ambiente_tv": 80}


def opcao(nome, padrao=None):
    return sys.argv[sys.argv.index(nome) + 1] if nome in sys.argv else padrao


def roteiro(nome):
    _, estilos, n_conf, _ = SESSOES[nome]
    if nome == "comando":  # 60 "ei luna, <pedido>" (treino e teste) + 20 com algo antes (só teste)
        rng = random.Random("coleta:comando:prefixo")
        falas = [{"texto": f"Ei Luna, {c}", "estilo": "", "label": 1, "corrida": True, "so_teste": False}
                 for c in COMANDOS * 3]
        falas += [{"texto": f"{rng.choice(PREFIXOS)} ei Luna, {c}", "estilo": "", "label": 1, "corrida": True,
                   "so_teste": True} for c in COMANDOS]
        random.Random("coleta:comando").shuffle(falas)
        return falas
    falas = [{"texto": FRASE, "estilo": e, "label": 1} for e, n in estilos for _ in range(n)]
    falas += [{"texto": c, "estilo": "", "label": 0} for c in CONFUSAS for _ in range(n_conf)]
    random.Random(f"coleta:{nome}").shuffle(falas)
    return falas


def gravar(nome, microfone):
    instrucao, _, _, minutos = SESSOES[nome]
    falas = roteiro(nome)
    periodo = PERIODOS.get(nome, PERIODO)
    aviso = periodo - (PERIODO - AVISO)
    duracao = minutos * 60 if minutos else len(falas) * periodo
    print("\n" + "=" * 64)
    print(f"Sessão: {nome.upper()}  (~{duracao / 60 + 0.2:.0f} min)")
    print(instrucao)
    input("Quando estiver pronto, aperte Enter e fique em silêncio por 5 s... ")

    blocos, lock = [], threading.Lock()

    def cb(dados, frames, tempo, status):
        with lock:
            blocos.append(bytes(dados))

    def amostras():
        with lock:
            return sum(len(b) for b in blocos) // 2

    with sd.RawInputStream(samplerate=TAXA, channels=1, dtype="int16", blocksize=1280,
                           device=microfone, callback=cb):
        print("(gravando som ambiente...)")
        time.sleep(AMBIENTE)
        if nome in ALVO_RMS:
            with lock:
                ini = np.frombuffer(b"".join(blocos), dtype=np.int16).astype(np.float64)
            rms = float(np.sqrt(np.mean(ini ** 2))) if len(ini) else 0.0
            if rms < ALVO_RMS[nome]:
                print(f"   ATENÇÃO: o som de fundo está em {rms:.0f} (alvo: {ALVO_RMS[nome]} ou mais). "
                      "Aumente o volume da TV agora; a gravação continua.")
            else:
                print(f"   som de fundo em {rms:.0f}: volume bom.")
        if minutos:
            fim = time.perf_counter() + minutos * 60
            while (resta := fim - time.perf_counter()) > 0:
                print(f"\r   gravando ambiente... faltam {resta / 60:4.1f} min   ", end="", flush=True)
                time.sleep(min(5.0, resta))
        else:
            inicio = time.perf_counter()
            for i, f in enumerate(falas):
                time.sleep(max(0.0, inicio + i * periodo - time.perf_counter()))
                f["aviso_s"] = round(amostras() / TAXA, 3)
                jeito = f" ({f['estilo']})" if f["estilo"] else ""
                print(f'\r   >>> diga "{f["texto"]}"{jeito}  [{i + 1}/{len(falas)}] <<<                ',
                      end="", flush=True)
                time.sleep(aviso)
                print(f"\r   ... [{i + 1}/{len(falas)}]" + " " * 60, end="", flush=True)
            time.sleep(periodo - aviso + 1.0)
    print()

    audio = np.frombuffer(b"".join(blocos), dtype=np.int16)
    SAIDA.mkdir(parents=True, exist_ok=True)
    with wave.open(str(SAIDA / f"{nome}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TAXA)
        w.writeframes(audio.tobytes())
    amb = audio[: int(AMBIENTE * TAXA)].astype(np.float64)
    meta = {"sessao": nome, "frase": FRASE, "instrucao": instrucao, "periodo_s": periodo, "aviso_s": aviso,
            "ambiente_s": AMBIENTE, "rms_ambiente": round(float(np.sqrt(np.mean(amb ** 2))), 1),
            "microfone": sd.query_devices(microfone, "input")["name"],
            "gravado_em": time.strftime("%Y-%m-%d %H:%M:%S"), "falas": [] if minutos else falas}
    (SAIDA / f"{nome}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Salvo: {nome}.wav ({len(audio) / TAXA / 60:.1f} min, ruído de fundo RMS {meta['rms_ambiente']})")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--listar" in sys.argv:
        print(sd.query_devices())
        return
    mic = opcao("--microfone")
    mic = int(mic) if mic is not None else None
    pedidas = [a for a in sys.argv[1:] if a in SESSOES]
    fila = pedidas or [s for s in SESSOES if not (SAIDA / f"{s}.json").exists()]
    if not fila:
        print("Todas as sessões já foram gravadas. Para refazer uma: gravar.py <nome>")
        return
    print(f"Microfone: {sd.query_devices(mic, 'input')['name']}")
    print("Sessões nesta rodada: " + ", ".join(fila) + ". Dá para parar entre elas (Ctrl+C) e continuar depois.")
    for s in fila:
        gravar(s, mic)
    print("\nPronto. Avise o Claude que terminou.")


if __name__ == "__main__":
    main()
