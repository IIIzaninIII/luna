# motor_rs: runtime 24/7 do acionador "ei luna" em Rust

Data: 19/12/2026. Máquina: Ryzen 7 7800X3D (16 threads), 32 GB, Windows 11. Microfone: Astro A50
(WASAPI compartilhado: 48 kHz, 2 canais, F32).

## Resumo

| | meta | resultado |
|---|---|---|
| `cargo build --release` | passa | passa, sem avisos |
| Paridade `--wav` × Python (`perto.wav`) | ≤ 1e-3 por quadro, mesmas detecções | dif. máx. **2,9e-8**, mesmas 15 detecções @0,5 (e iguais nos 10 limiares) |
| RAM em repouso (working set) | < 50 MB | **14,4 MB** em média (máx. 15,2 MB) em 10 min de microfone, com a v2_tts (v1: 14,6 MB) |
| CPU em repouso | mínima | **1,46 % de um núcleo** (0,09 % da máquina) com a v2_tts (v1: 1,67 %) |
| Binário | pequeno | **488 KB** (+ `onnxruntime.dll` de 18,4 MB que já existia no venv) |

## Como usar

```
motor_rs --listar
motor_rs --microfone [N | parte do nome]   ao vivo; imprime as detecções (ex.: --microfone A50)
motor_rs --wav arq.wav [--json saida.json] offline: detecções e nota máxima (+ notas por quadro)
motor_rs --protocolo                        protocolo do comparar\trabalhador.py (stdin int16, JSON)
opções: --modelo X.onnx  --limiar 0.45  --ort onnxruntime.dll  --sem-eco  --verboso
        --minerar PASTA [--coleta 0.3]   (fase C; com --microfone ou --wav)
```

- **Mineração (fase C, `src\minerar.rs`):** com `--minerar PASTA`, cada vez que a nota passa de `--coleta` (padrão 0,3)
  o motor grava 3 s antes e 1 s depois em `PASTA\<sessão>_<n>.wav` e uma linha em `PASTA\eventos.jsonl` (nota máxima,
  se disparou no limiar). A cada 5 min entra uma linha de status com o tempo de áudio ouvido, para calcular FA/h.
  Os trechos são marcados com `acionador\mineracao\rotular.py` (toca cada um e pergunta certo/falso).

- O modelo é argumento (`--modelo`, padrão `acionador\modelos\ei_luna_r2.onnx` com `--limiar` 0,45
  desde a noite de 19/12/2026 (antes o r1, a 0,4 e a 0,45; ver `acionador\treino\ei_luna_r2\RESULTADO.md`); antes a v2_tts, `acionador\modelos\ei_luna_v2_tts.onnx`, com 0,7, e antes dela a v1,
  `treino\ei_luna\ei_luna.onnx`, com 0,5): as fases seguintes só trocam o arquivo. Ver
  `acionador\treino\ei_luna_r1\RESULTADO.md` e `acionador\treino\ei_luna_v2_tts\RESULTADO.md`. A paridade, o protocolo e o teste ao vivo abaixo foram feitos com a v1; RAM e CPU foram medidas com as duas.
- O ONNX Runtime é carregado dinamicamente (crate `ort` 2.0.0-rc.15 com `load-dynamic`, sem
  `download-binaries`). Ordem de busca do DLL: `--ort`, `ORT_DYLIB_PATH`, pasta do exe, e por fim
  `livekit-wakeword\.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll` (ORT 1.31.1, a mesma
  versão para a qual o `ort` rc.15 foi feito). Nada foi baixado além dos crates.
- `--microfone A50` é mais robusto que `--microfone 0`: o A50 é sem fio e, se ele desligar, os
  índices mudam. De qualquer forma, depois da primeira abertura o motor reabre pelo **ID** do
  dispositivo (não pelo índice). Índice inexistente na partida é erro; microfone ausente depois
  (headset desligado) é esperado em laço, a cada 5 s.
- `--protocolo` aceita `--modelo` e `--limiar`; não recebe `MOTOR LIMIAR` posicionais como o
  `trabalhador.py` (a adaptação do `comparar.py` fica para a sessão principal).

Arquivos: `src\detector.rs` (trait `Detector`, porte do modelo, `Cascata`, `Verificador`, `Portao`,
`Acionador`), `src\captura.rs` (cpal), `src\reamostra.rs` (reamostrador), `src\processo.rs`
(prioridade/EcoQoS), `src\wav.rs`, `src\main.rs` (modos). Scripts: `paridade.py`, `medir.py`.

## Paridade com o Python (critério 2)

Referência: `pontuar.py "livekit@...ei_luna.onnx"` rodado em `fontes\testes` (saídas em
`resultados\pontuar_*.json`). Rust: `motor_rs --wav <arq> --json resultados\rs_<arq>.json`. Notas por
quadro do Python: `paridade.py` (WakeWordModel com 1 thread e sem spinning, blocos de 1280, como o
`pontuar.py`).

| arquivo | quadros | dif. máx. por quadro | dif. média | máx. (ref = rs) | t_max | detecções @0,5 |
|---|---|---|---|---|---|---|
| perto.wav | 1324 | 2,94e-08 | 8,7e-10 | 0,9026 | 96,72 s | 15 = 15 |
| baixo.wav | 1324 | 2,27e-09 | 7,2e-11 | 0,0836 | 31,76 s | 0 = 0 |
| confusas.wav | 1324 | 2,52e-08 | 1,9e-10 | 0,8567 | 7,92 s | 3 = 3 |
| tv.wav | 1324 | 2,93e-08 | 1,0e-09 | 0,8423 | 46,64 s | 11 = 11 |

Em todos, as listas de detecções são idênticas nos 10 limiares do `pontuar.py` (0,1 a 0,95).
Detecções de `perto.wav` @0,5 (s): 6,56 11,36 16,16 21,2 26,56 36,16 41,28 46,16 51,12 56,32 61,36
66,32 76,32 96,32 101,2.

Reproduzir (na pasta `motor_rs`):

```
target\release\motor_rs.exe --wav ..\..\fontes\testes\dados\t4_ei_luna\perto.wav --json rs.json
..\..\livekit-wakeword\.venv\Scripts\python.exe -W ignore -I paridade.py ..\..\treino\ei_luna\ei_luna.onnx ..\..\fontes\testes\dados\t4_ei_luna\perto.wav rs.json resultados\pontuar_perto.json
```

**Protocolo.** `perto.wav` cru no stdin do `motor_rs --protocolo` e do próprio `main()` do
`comparar\trabalhador.py` (importado sem alteração, só com o modelo trocado para `ei_luna.onnx`:
`resultados\trab_ei_luna.py`): as linhas `pronto` e `det` são idênticas byte a byte (15 detecções,
mesmos `pos` e `nota`); só `ms_por_s` varia (`resultados\protocolo_*_perto.txt`).

**Caminho do microfone (48 kHz).** `perto.wav` convertido para 48 kHz e passado pelo mesmo
reamostrador + conversão para int16 do modo ao vivo: mesmo máximo (0,9037) e mesmas 15 detecções
que o Python com `WakeWordModel(sample_rate=48000)`. A diferença por quadro (máx. 2e-2, média 5e-4)
vem só da conversão para int16 pedida na tarefa (o Python mantém float): com a mesma conversão no
Python, cai para máx. 1,1e-4, média 1,2e-6.

## Tamanho

- `motor_rs.exe`: 499.200 bytes (488 KB), release com LTO, `codegen-units = 1`, `panic = "abort"`,
  `strip`. Dependências: `ort` (+ `libloading`), `cpal` (+ `windows`), `windows-sys`.
- Em tempo de execução usa o `onnxruntime.dll` do venv (19.288.376 bytes) e o modelo
  (`ei_luna.onnx`, 7,4 MB). Para não depender do venv, basta copiar o DLL para a pasta do exe.

## RAM e CPU em 10 min de microfone ligado (critério 3)

`medir.py 600 ... -- motor_rs.exe --microfone A50 --verboso`: amostra a cada 5 s com psutil, a
partir de 5 s depois da partida. Ambiente: quarto como estava (sem fala dirigida ao microfone; a nota
máxima por janela de 10 s ficou em valores baixos; 0,004 nas últimas janelas, e nenhuma detecção).

| métrica | v1 (`ei_luna.onnx`, 0,5), 11:25 | v2_tts (`ei_luna_v2_tts.onnx`, 0,7), 12:58 |
|---|---|---|
| working set médio / máximo | **14,6 / 15,5 MB** | **14,4 / 15,2 MB** |
| memória privada (commit) média | 27,8 MB | 27,9 MB |
| CPU (tempo de CPU / tempo de parede) | **1,67 % de um núcleo** = 0,10 % da máquina | **1,46 % de um núcleo** = 0,09 % da máquina |
| trocas de contexto | 119 /s | 114 /s |
| threads | 4 | 4 |
| detecções / soluços de áudio | 0 / 0 | 0 / 0 |

As duas versões do modelo têm a mesma arquitetura e o mesmo tamanho (7,4 MB), então o custo é o
mesmo: a diferença de CPU (1,67 × 1,46 %) está dentro da variação entre rodadas. Dados em
`resultados\medida_10min_v1.json` e `resultados\medida_10min_v2_tts.json`. Uma rodada anterior
com a v1 (binário quase igual, antes da reabertura por ID) deu: working set 14,5 MB (máx. 15,2),
privada 28,0 MB, 1,77 % de um núcleo, 129 trocas/s, 4 threads, 0 soluços
(`resultados\medida_10min_rodada1_v1.json`).

**Comparação com o Python** (mesmo protocolo do `trabalhador.py`, mesmo áudio alimentado em tempo
real por 60 s, árvore de processos somada; `resultados\lado_a_lado.py`):

| | working set | memória privada | CPU (% de um núcleo) | threads | detecções |
|---|---|---|---|---|---|
| Python (`trabalhador.py` + livekit, `onnx_economico`) | 79,7 MB | 536 MB | 2,97 % | 20 | 10 |
| `motor_rs --protocolo` | 12,6 MB | 27,2 MB | 0,57 % | 3 | 10 |

(No protocolo não há reamostragem; ao vivo o motor_rs gasta mais por causa do FIR 48→16 kHz.)

## Decisões e achados

- **Porte do modelo.** Igual ao `_Stream` do `model.py`: estado zerado com a forma de cada entrada
  (float32/int64), 25 quadros de silêncio de aquecimento, estado aquecido guardado para `reiniciar`,
  nota = primeira saída, cada estado realimentado por `<nome>_out` (casado por nome, como o cliente
  JS). Áudio int16 → `s / 32768`.
- **ONNX Runtime econômico:** `intra_threads = 1`, `inter_threads = 1`, spinning desligado (intra e
  inter), `mlas.disable_kleidiai = 1` (como o livekit) e **arena de memória da CPU desligada**
  (−2 MB de memória privada, sem custo medido de velocidade; prepacking desligado aumentou a memória
  privada e deixou mais lento, então ficou ligado).
- **Regra de disparo:** limiar 0,5 e 2 s mínimos (`Portao`). No `--protocolo` vale o
  `pos - ultimo > INTERVALO` do `trabalhador.py`; no `--wav` e ao vivo, `>=` como o `pontuar.py` e o
  `DetectionGate` do livekit.
- **Despertares.** No WASAPI compartilhado o cpal acorda a thread de captura no período do
  dispositivo (~10 ms, ~100×/s) e não deixa mudar isso. A callback só faz a média dos canais e junta
  80 ms; a thread do modelo acorda 12,5×/s (a cada 80 ms). Daí as ~119 trocas de contexto/s. Para
  baixar mais seria preciso WASAPI próprio em modo de sondagem (sem evento), lendo a cada 80 ms: fica
  como possível melhoria, fora do cpal.
- **Processo:** prioridade `BELOW_NORMAL` + EcoQoS (`SetProcessInformation(ProcessPowerThrottling)`
  com `EXECUTION_SPEED` e `IGNORE_TIMER_RESOLUTION`); sem `timeBeginPeriod`. `--sem-eco` desliga.
- **EcoQoS causava perda de áudio.** Com o processo inteiro em EcoQoS, o WASAPI marcou
  descontinuidades (`DATA_DISCONTINUITY`, amostras perdidas) 2–3 vezes por minuto; sem EcoQoS,
  nenhuma. Correção: a thread de captura do cpal sai do EcoQoS (`SetThreadInformation` na primeira
  callback) e o buffer do WASAPI passou a 200 ms. Depois disso: 0 soluços em 3 min e em 10 min. A
  thread do modelo continua em EcoQoS. Soluços agora são só contados e avisados (no máximo 1 linha por
  minuto); antes eram tratados como erro e reabriam o microfone.
- **Memória aparada.** 2 s depois de abrir o microfone o motor chama
  `SetProcessWorkingSetSize(-1, -1)` uma vez: as páginas usadas só na carga (leitura do modelo, ORT,
  WASAPI) voltam ao Windows. O working set cai de ~46 MB para ~12 MB e fica estável (máx. 15,5 MB em 10 min). As
  páginas que a inferência usa voltam sozinhas; nada é perdido. `--sem-eco` também desliga isso.
- **Reamostragem:** porte do `_resample.py` do livekit (FIR polifásico, Kaiser, ~90 dB). Depois de
  reamostrar, converte para int16 (como pede a tarefa e como chega pelo protocolo) e volta a float.
- **Pontos de extensão (fases seguintes):**
  - `Cascata::so_standard(standard).com_leve(micro, limiar_suspeita)`: o micro roda sempre; quando
    suspeita, o standard recomeça do estado aquecido, recebe os últimos 2 s (contexto da palavra) e fica
    ligado mais 2 s depois da última suspeita. Sem micro, repassa tudo ao standard (como hoje).
  - `Acionador::com_verificador(v, segundos)`: depois de cada disparo chama
    `Verificador::confirmar(&[i16] dos últimos segundos, nota)`; se recusar, não há detecção.
  Ambos compilam mas ainda não foram exercitados (não há modelo micro nem verificador).

## Teste ao vivo com roteiro (19/12/2026, 12:11)

`motor_rs --microfone A50 --gravar resultados\ao_vivo_2.wav`, 13 falas lidas de um roteiro (5× "ei
luna" sozinho, 5 frases com "ei luna", 3 frases parecidas sem a palavra). O `--wav` sobre a gravação
reproduz exatamente as 7 detecções ao vivo (`resultados\ao_vivo_2_notas_v1.json`).

- "ei luna" sozinho: **5 de 5**, nota ~0,9 cada.
- Dentro de frase: disparou só quando havia pausa logo depois da palavra ("Olha, ei Luna, ..." 0,89;
  mais uma frase em 85,5 s, 0,82). Frases corridas ficaram em **≤ 0,15**.
- Frases parecidas sem a palavra: nenhum disparo (máx. 0,01).
- O A50 tem noise gate: 61% das amostras são zeros digitais (silêncio cortado).

Causa provável (no treino, não no runtime): em `livekit-wakeword\client\python\src\livekit\wakeword_train\loop.py`
cada positivo é só o clipe da palavra terminando 0–0,6 s antes do fim da janela de 2,56 s, sem fala
depois; fala logo após a palavra só aparece nos negativos (confusáveis e frases). O modelo aprendeu
"ei luna seguido de silêncio". Correção para a fase de gravações/retreino: positivos com continuação
("ei luna" + resto de frase, na mesma voz).

O mapeamento fala → trecho da gravação foi feito pela energia (não há reconhecedor de fala instalado),
então a atribuição das frases 7 a 13 tem alguma incerteza; a conclusão (frases corridas falham) não
depende dela.

## Roteiro ao vivo: v1 × v2_tts (19/12/2026, 13:15)

Mesmo roteiro de 13 falas, agora gravado com a v2_tts ao vivo (`--limiar 0.7`,
`resultados\ao_vivo_3_v2_tts.wav`). Depois os dois modelos foram rodados com `--wav` nas duas
gravações (`resultados\ao_vivo_*_notas_v1.json` e `_notas_v2.json`); as detecções ao vivo da v2_tts
(10) são exatamente as do `--wav`. Falas separadas por energia (limiar absoluto de −50 dBFS, por
causa do noise gate do A50); nota máxima de cada fala, `*` = disparou (v1 a 0,5, v2_tts a 0,7):

| fala | ao_vivo_2: v1 | ao_vivo_2: v2_tts | ao_vivo_3: v1 | ao_vivo_3: v2_tts |
|---|---|---|---|---|
| "ei luna" sozinho | 5× 0,90–0,91* | 5× 0,90–0,93* | 6× 0,83–0,90* | 0,62, depois 5× 0,89–0,93* |
| 6. Olha, ei Luna, que horas são? | 0,89* | 0,90* | 0,81* | 0,93* |
| 7. Eu estava pensando, ei Luna, liga a luz da sala. | 0,14 | 0,88* | 0,69* | 0,90* |
| 8. Bom dia ei Luna, tudo bem com você? | 0,15 | 0,91* | 0,03 | 0,90* |
| 9. Então ei Luna me lembra de comprar pão amanhã. | 0,10 | 0,67 | 0,62* | 0,92* |
| 10. Ei Luna toca uma música. | 0,82* | 0,90* | 0,21 | 0,81* |
| 11–13. frases parecidas sem a palavra | ≤ 0,01 | ≤ 0,02 | 0,00 | ≤ 0,01 |

(Na segunda gravação há 6 trechos curtos antes da frase 6, provavelmente uma repetição a mais;
a correspondência trecho → frase é por ordem e duração, sem reconhecedor de fala.)

Somando as duas gravações:

| | "ei luna" sozinho | dentro de frase | frases parecidas |
|---|---|---|---|
| v1 @ 0,5 | 11/11 | **5/10** | 0/6 |
| v2_tts @ 0,7 | 10/11 | **9/10** | 0/6 |

- A v2_tts resolve o problema de frase corrida; a v1 oscila de uma gravação para outra (falha 7 e 8
  numa, 8 e 10 na outra).
- As duas falhas da v2_tts ficaram entre 0,6 e 0,7 (0,62 e 0,67). Baixar o limiar para 0,6 não é
  grátis: segundo `acionador\treino\ei_luna_v2_tts\RESULTADO.md`, a nota máxima dela nos negativos do
  T3 foi 0,673, exatamente nessa faixa.

## Pendências

- Não testei desligar o A50 com o motor rodando; a reabertura por ID e o laço de 5 s estão
  implementados, mas sem teste real de desconexão.
- ~~O `comparar.py` ainda não chama o motor_rs~~: feito em 19/12/2026 (ver abaixo).

## No comparar.py (19/12/2026, noite)
`comparar\comparar.py` agora roda o motor_rs como 5º motor (`--protocolo`, com o mesmo `hey_jarvis.onnx` do livekit, limiar 0,5;
constantes `MODELO_RS`/`EXE_RS`). Rodada com `comparar.py --arquivo teste_sintetico.wav` (45 s, CPU de todos ≈ 0,1–0,2%):

| motor | detectou (de 6 "hey jarvis") | 1º lugar | atraso médio | RAM | inferência |
|---|---|---|---|---|---|
| openWakeWord | 6 | 1 | 1140 ms | 184 MB | 26,7 ms/s |
| livekit (Python) | 5 | 0 | 916 ms | 80 MB | 13,0 ms/s |
| ViolaWake | 9 (inclui falsos nas 3 frases comuns) | 7 | 42 ms | 77 MB | 19,4 ms/s |
| sherpa-onnx | 3 | 2 | 500 ms | 139 MB | 18,8 ms/s |
| **motor_rs** | 5 | 1 | 916 ms | **13 MB** | 12,0 ms/s |

O motor_rs detecta as mesmas falas do livekit em Python, com o mesmo atraso médio (mesmo modelo), usando 1/6 da RAM.

Ainda em 19/12/2026, o ViolaWake saiu da comparação a pedido do usuário. A linha dele em `MOTORES` ficou comentada, e o código no `trabalhador.py` continua lá. Na nova rodada com 4 motores, o openWakeWord detectou 6 falas, o livekit 5, o sherpa-onnx 3 e o motor_rs 5. O motor_rs teve o mesmo atraso do livekit (240 ms depois do mais rápido) e usou 13 MB de RAM contra 79 MB.

## Cascata micro → standard (fase F, 19/12/2026, noite)
- `--micro X_micro_audio.onnx [--suspeita 0.1]` liga a `Cascata`. O micro sempre ligado acorda o standard, que recomeça aquecido com os últimos 2 s. O micro é exportado com o log-mel dentro do ONNX por `treino\exportar_micro_audio.py`, então o motor o carrega com o mesmo `Livekit` do standard.
- O motor agora cria um ambiente ORT só por processo, porque o ORT recusa o segundo. No `--wav`, ele mostra quanto tempo o standard ficou acordado.
- **Resultado:** os acertos ficaram iguais aos do r2 a 0,45, mas o micro custa 6,3 ms/s contra 7,9 do r2. A cascata economiza no máximo cerca de 1,4 ms/s. O padrão continua sendo o r2 sozinho. Detalhes em `acionador\treino\ei_luna_r2_micro\RESULTADO.md`.
