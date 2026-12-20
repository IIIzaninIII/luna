# "ei luna" v2_tts: v2 + falas TTS locais (19/12/2026)

Modelo: `ei_luna_v2_tts.onnx` (livekit-wakeword standard, calibrado para 0,5 FA/h no limiar 0,5).

## Como foi treinado

- Mesma receita da v2 (`treino\ei_luna_v2\ei_luna_v2.yaml`): 10 000 passos, mesma augmentação, calibração e exportação do `livekit-wakeword train --type standard` (`treinar.py` repete o `run_train` do pipeline).
- Dados: o conjunto da v2 (3000 positivas, 600 confusáveis e 150 frases, TTS da LiveKit) **mais** `acionador\tts_local\saida` (1685 positivas e 2122 confusáveis de Kokoro, Piper, XTTS-v2 e F5, cobrindo as 20 confusáveis).
- 11 min na RTX 4070 Ti. Nenhuma fala nova gerada e nenhuma cota de TTS usada.

## Sua voz (T4, headset) e falsos alarmes em 16,4 h de português (T3)

| modelo @ limiar | perto | TV ligada | confusas que dispararam | FA/h (T3) |
|---|---|---|---|---|
| v1 @ 0,5 (em uso) | 15/20 | 11/20 | 3/20: ei lua, ei lona, ei lula | 0,06 |
| v2 @ 0,5 | 17/20 | 18/20 | 2/20: ei lua, ei lona | 0,31 |
| **v2_tts @ 0,5** | **19/20** | **18/20** | 2/20: ei lua, ei lona | 0,31 |
| **v2_tts @ 0,6** | 18/20 | 16/20 | 2/20: ei lua, ei lona | 0,18 |
| **v2_tts @ 0,7** | 17/20 | 9/20 | 1/20: ei lua | **0,00** |

"Voz baixa" deu 0/20 em todos os modelos (a regravação dessa condição continua pendente). São 20 falas por condição: diferenças de 1 ou 2 falas não são significativas.

A nota máxima da v2_tts em todo o T3 foi **0,673**, contra 0,834 da v1 e 0,914 da v2. Ou seja, os falsos alarmes dela são de nota baixa, e um limiar entre 0,6 e 0,7 os elimina.

## "ei luna" no meio de frase corrida (gravação ao vivo `motor_rs\resultados\ao_vivo_2.wav`)

A v1 só dispara com pausa depois da palavra: o laço de treino da LiveKit não tem positivas com fala logo em seguida. O conjunto local tem 535 positivas de treino do tipo "ei luna, <comando>". Na mesma gravação (100 s):

| modelo | disparos @0,5 | @0,7 | nota máx. |
|---|---|---|---|
| v1 | 7 (58,8 … 72,6, 85,5 s) | 7 | 0,909 |
| v2_tts | **10**: os mesmos 7 + **75,8, 78,9 e 82,6 s** | 9 | 0,935 |

Os três disparos novos caem exatamente onde a v1 só chegou a ~0,1 (76,1, 79,3 e 82,9 s), o que bate com as frases corridas ("ei luna liga a luz…") que a v1 perdia. A gravação não tem marcação de conteúdo, então isso é forte indício, não prova. Vale regravar um teste de frases corridas com anotação.

## Teste ao vivo com roteiro (19/12/2026, 12:43; `ao_vivo_v2tts.wav`, `ROTEIRO_AO_VIVO.md`)

O teste rodou no `motor_rs --microfone A50 --modelo ei_luna_v2_tts.onnx --limiar 0.7`. Depois a v1 foi rodada (`--wav`) sobre a mesma gravação. As falas foram separadas pela energia, e a tabela mostra a nota máxima de cada uma:

| fala | v1 | v2_tts |
|---|---|---|
| A. "ei luna" sozinho (5×) | 0,79–0,91 | 0,86–0,92 |
| B. ei luna liga a luz da sala | 0,89 | 0,93 |
| B. ei luna que horas são | **0,61** | 0,84 |
| B. ei luna toca uma música | 0,89 | 0,90 |
| B. ei luna desliga a televisão | 0,75 | 0,88 |
| B. ei luna qual a previsão do tempo | 0,85 | 0,87 |
| C. ei luna, abre o navegador | 0,75 | 0,92 |
| C. olha, ei luna, me lembra… | 0,90 | 0,92 |
| D. ei lua | 0,00 | 0,00 |
| D. ei lona | **0,51** (dispara a 0,5) | 0,25 |
| D. ei lula / ei luma / a aluna chegou / luna | ≤ 0,01 | ≤ 0,08 |
| E. conversa normal (3 frases) | 0,00 | 0,00 |

- A v2_tts passou de 0,84 nas 12 falas com "ei luna" e ficou em no máximo 0,25 nas parecidas e na conversa. Ou seja, separa bem as duas coisas no limiar 0,7.
- A v1 teria perdido "que horas são" a 0,7 e disparado com "ei lona" a 0,5, o limiar em uso.
- Desta vez a v1 também pegou as frases corridas (diferente do teste das 12:11, quando ficou em ≤ 0,15), mas com notas mais baixas e mais espalhadas.
- O motor imprimiu 11 disparos para 12 falas. A 4ª "ei luna" sozinha (nota 0,92) veio 1,5 s depois da 3ª e caiu no intervalo mínimo de 2 s entre disparos, então quem a descartou foi o motor, não o modelo.

## Bench (`avaliar.py`, `avaliacao.json`)

| conjunto | modelo | score | recall @0,5 | FA/h @0,5 | confusáveis aceitas |
|---|---|---|---|---|---|
| teste da v1 (TTS LiveKit, ~1 h de negativos) | v1 | 0,756 | 0,838 | 1,98 | 5,2% |
| | v2 | 0,760 | 0,894 | 5,95 | 9,8% |
| | v2_tts | **0,778** | 0,850 | 4,96 | 8,4% |
| tts_local_teste (10 vozes nunca vistas) | v1 | — | 0,920 | — | 3,4% |
| | v2 | — | 0,938 | — | 4,0% |
| | v2_tts | — | **0,996** | — | **0,3%** |

O teste local usa os mesmos motores de TTS do treino (com vozes diferentes), então o 0,996/0,3% é otimista. O que decide é o T4 (sua voz).

## Leitura

- No limiar 0,5, a v2_tts tem o melhor recall na sua voz (19/20 perto, 18/20 com TV, contra 15 e 11 da v1) e para de disparar com "ei lula", mas tem os mesmos falsos alarmes da v2 descartada (0,31 FA/h, ~5 vezes a v1).
- No limiar 0,7, ela zera os falsos alarmes no T3 e só "ei lua" ainda dispara, com recall perto de 17/20 (v1: 15/20). Com a TV ligada, porém, cai para 9/20 (v1: 11/20).
- O meio-termo 0,6 fica com 18/20 perto, 16/20 com TV e 0,18 FA/h (3 em 16 h, contra 1 da v1).
- "ei lua" e "ei lona" continuam sendo os confusáveis difíceis na sua voz.

## Arquivos

- `treinar.py`, `treino.log`: treino. O checkpoint está em `~\.cache\livekit-wakeword\runs\ei_luna_v2_tts\standard.pt`.
- `avaliar.py`, `avaliacao.json`, `avaliacao.log`: bench.
- `resumo_t3_t4.txt`: T3/T4 nos limiares padrão. Os brutos estão em `fontes\testes\resultados\t3_ei_luna_v2tts_{a,b}.json` e `t4_ei_luna_v2tts_livekit.json`.

## Bug do treinador no Windows (importante)

`livekit/wakeword_train/data.py`, `load_clipsets`: `cdir = CACHE / "clipsets" / str(dataset).strip("/").replace("/", "_")`. No Windows o caminho vem com `\` e drive, e `CACHE / "C:\\..."` vira o próprio caminho absoluto. O cache `.npy` é então gravado **por cima da pasta do conjunto**: `shutil.rmtree(cdir)` apaga o Parquet. Isso já aconteceu com `~\.cache\livekit-wakeword\datasets\ei_luna\natural` e `ei_luna_v2\natural`, onde só restam os `.npy`. O treino ainda funciona a partir deles, mas o `livekit-wakeword train` passa a dizer "missing" e um novo `setup` tentaria regerar a fala (cota de TTS).

Contorno usado aqui: os conjuntos da v2 entram pela pasta de `.npy`, e o conjunto local entra por caminho relativo com `/` (o cache vai para `clipsets\acionador_tts_local_saida`). Há uma cópia de segurança em `acionador\tts_local\saida_copia`. A correção de verdade, no `data.py`, seria algo como `Path(dataset).resolve().as_posix().replace(":", "").strip("/").replace("/", "_")`.

## Correção (19/12/2026)
A fala "ei lua" das confusas do T4 antigo (a 1ª, aviso em 4,96 s de `fontes\testes\dados\t4_ei_luna\confusas.wav`) foi dita como "ei luna" por engano, segundo o usuário. Ela não conta como confusa. Sem ela: v1 a 0,5 dispara em 2/19 (ei lona, ei lula); v2 e v2_tts a 0,5 e 0,6 em 1/19 (ei lona); v2_tts a 0,7 em 0/19.
