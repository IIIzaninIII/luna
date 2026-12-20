# Falas sintéticas locais em pt-BR para o acionador "ei luna"

Gerado em 19/12/2026. Nenhum modelo foi treinado nesta etapa.

## Resultado

| conjunto | pasta | linhas | positivas | confusáveis | vozes | horas |
|---|---|---|---|---|---|---|
| treino | `saida/data/train-0000{0..3}.parquet` | 3807 | 1685 | 2122 | 78 | 1,65 |
| teste (vozes nunca vistas) | `saida_teste/data/test-00000.parquet` | 603 | 226 | 377 | 10 | 0,26 |

- Formato: `ShardWriter`/`SCHEMA` de `livekit_wakeword_bench.dataset`, 16 kHz mono em FLAC. O split do teste se chama `test` e o do treino `train`, como espera o `load_bench`.
- Validado com o intérprete do livekit-wakeword: `load_bench` lê os dois conjuntos, `WakeWordData(..., split="train")` decodifica, nenhuma linha tem marcas de tempo inconsistentes e nenhuma positiva ficou sem `phrase_offset_s`.
- Campos preenchidos: `label`/`category` (1/"positive", 0/"adversarial"), `text`, `text_form` (isolated, carrier_suffix, carrier_prefix), `phrase`, `adversarial_distance` (distância de edição de fonemas do espeak-ng pt-br), `provider` (`kokoro-local`, `piper-local`, `xtts-local`, `f5-local`), `model`, `voice_id`, `gender` (só no Kokoro, onde se sabe), `accent`="pt-BR", `held_out_voice`, `speed`, `level_dbfs`, `onset_s`/`offset_s`, `phrase_onset_s`/`phrase_offset_s`, `tts_input` e `tts_key` (parâmetros de síntese).
- Velocidades sorteadas entre 0,8 e 1,25. Nível sorteado entre -28 e -18 dBFS. Silêncio das pontas aparado para 0,15 a 0,35 s. Sem ruído nem reverberação: o treino já faz essa augmentação.

### Por provedor (treino / teste)

| provedor | positivas | confusáveis |
|---|---|---|
| XTTS-v2 | 798 / 61 | 965 / 99 |
| Kokoro | 339 / 55 | 465 / 84 |
| F5-TTS pt-BR | 331 / 61 | 420 / 73 |
| Piper | 217 / 49 | 272 / 121 |

Positivas de treino por forma: 979 isoladas ("Ei Luna", "ei, luna", "ei luna!", "ei luna?", "Ei luna..."…), 535 seguidas de comando ("ei luna, que horas são?", "Ei Luna, acende a luz da sala."…) e 171 precedidas de fala ("Olha, ei luna!", "Bom dia, ei luna.").

Confusáveis de treino (93 a 116 cada; 11 a 26 cada no teste): ei lua 110, ei luma 110, ei duna 109, ei lina 99, ei lona 105, luna 103, ei lula 102, e a lua 110, a lua 116, ei lu 109, aluna 93, luana 108, ei luan 101, ei uma 105, lunar 112, ei lúcia 107, ei luz 111, ei Bruna 103, ei nunca 102, ei juma 107. Cerca de 30% de cada uma vem dentro de frase ("ei lona, que dia é hoje?").

### Separação de teste (10% das vozes)

Kokoro `pm_santa`, Piper `jeff-medium` e os locutores XTTS Claribel Dervla, Daisy Studious, Sofia Hellen, Viktor Eka e Wulf Carlevaro (sorteados com semente fixa), mais os clones F5 desses mesmos locutores. Nenhum timbre do teste aparece no treino: `pm_santa` não entra em nenhuma mistura do Kokoro, e um clone F5 vai sempre para o mesmo lado do locutor XTTS de origem.

## Vozes e licenças

| motor | vozes | licença | origem |
|---|---|---|---|
| Kokoro v1.0 (ONNX, `kokoro-onnx` 0.6.1) | `pf_dora`, `pm_alex`, `pm_santa` + 4 misturas 60/40 com vozes latinas (`pf_dora+if_sara`, `pf_dora+ff_siwis`, `pm_alex+em_alex`, `pm_alex+im_nicola`) | Apache-2.0 | `mikkoph/kokoro-onnx` (já estava no cache do HF) |
| Piper (`piper-tts` 1.9.2, GPL-3.0; a licença vale para o programa, não para o áudio) | `pt_BR-cadu-medium`, `pt_BR-faber-medium`, `pt_BR-jeff-medium` (CC0); `pt_BR-edresson-low` (CC-BY-4.0, **descartada**) | CC0 / CC-BY-4.0 | `rhasspy/piper-voices` |
| XTTS-v2 (`coqui-tts` 0.29, fork idiap) | os 58 locutores embutidos falando `pt` | Coqui Public Model License: **não comercial** | `coqui/XTTS-v2` |
| F5-TTS (`f5-tts`, código MIT) + checkpoint pt-BR | 20 clones de locutores XTTS (referência de ~5 s gerada pelo XTTS) | checkpoint **CC-BY-NC-4.0 (não comercial)** | `firstpixel/F5-TTS-pt-br` (`pt-br/model_last.safetensors`) |
| Whisper large-v3-turbo (`faster-whisper`), só controle de qualidade | — | MIT | `deepdml/faster-whisper-large-v3-turbo-ct2` |

As partes XTTS e F5 herdam a restrição não comercial. Para uso pessoal não há problema; se o projeto virar produto, filtre por `provider` in (`kokoro-local`, `piper-local`).

## Controle de qualidade (Whisper)

Cada fala foi transcrita (pt, beam 5, timestamps por palavra). Regras do `montar_parquet.py`:

- **Positiva** só fica se o Whisper ouviu "luna" precedido de "ei" (aceita "Eluna", "em luna", "azei luna"; recusa "Luna, …" e "olha luna", quando o TTS engoliu o "ei") e se o texto ouvido parece o pedido.
- **Confusável** só sai se o Whisper ouviu "ei luna", se não ouviu nada ou se ouviu outra coisa. Se o TTS errou a palavra, a fala continua sendo uma negativa válida.
- Fora: fala com menos de 0,25 s ou longa demais para o texto (alucinação do XTTS: 36 falas).
- Voz inteira sai se menos de 25% das positivas dela passam: só a `edresson-low` (19 de 116).

Positivas aproveitadas: Kokoro 85%, XTTS 83%, F5 78% e Piper 56% (cadu 90%, faber 76%, jeff 38%). Só **1 confusável em 2700** foi ouvida como "ei luna" (Piper). Ou seja, os TTS distinguem bem as confusáveis; o problema real é o contrário: muitas vozes Piper dizem "ei luna" de um jeito que o Whisper entende como "lona", "dona" ou "boa", e essas falas foram descartadas como positivas.

### Problemas encontrados e tratados

- **Kokoro acrescenta uma fricativa (~5 kHz, 30 a 200 ms) no fim da fala**, e o Whisper ouvia "Ei, lunas!" em ~75% das falas. Nenhuma variação de entrada evitou isso (pontuação, `trim=False`, fonemas). `comum.cortar_chiado` corta a cauda com fade de 15 ms, exceto quando a última palavra termina em s/z/x/r ("ei luz", "lunar"). Com isso, o aproveitamento das positivas do Kokoro subiu de ~50% para 85%. O Kokoro também fonemiza "Luna" como `lˈunæ`, mas o resultado soa bem.
- **Fim de "luna" dentro de frases**: é o começo da primeira pausa (>= 50 ms, energia abaixo de pico - 24 dB) depois do início de "luna" dado pelo Whisper. A marca só é aceita se bater com o fim da palavra no Whisper (±0,25 s). Nas positivas em que não bate, a fala sai (o treino rotula pelo fim da palavra): 109 casos, a maioria do F5, que às vezes ignora a vírgula ("Eiluna aumenta o volume"). Nas confusáveis, a marca é informativa (o treino usa `offset_s`); 32 ficaram com `phrase_offset_s` = NaN.
- Duração medida de "ei luna": média de 0,72 s isolado e 0,59 s em frase (mínimo 0,32 s, falas rápidas do F5 a 1,1-1,2×).

## Tempo de geração (RTX 4070 Ti, Ryzen 7 7800X3D)

| etapa | falas | tempo de parede | observação |
|---|---|---|---|
| Kokoro (CPU, ONNX) | 1015 | 297 s | ~0,3 s/fala |
| Piper (CPU) | 1069 | 42 s | ~0,04 s/fala |
| XTTS-v2 (GPU) | 2116 | 1483 s | dividiu CPU/GPU com outros jobs; sozinho, ~0,3 s/fala |
| F5-TTS (GPU, 32 passos) | 1000 | ~1650 s (~1220 s + 429 s, em duas partes) | ~1,1 a 1,7 s/fala, com o ASR rodando junto |
| Whisper (GPU) | 5200 | ~1210 s | ~0,2 s/fala |
| montagem do Parquet | 4410 | ~1 min | |

Total: 5200 falas geradas (2,0 h de áudio bruto). Somando as etapas em paralelo, foi cerca de 1 h de processamento, fora a interrupção da sessão no meio do F5 (retomado de onde parou).

## Amostras para ouvir (`amostras/`)

Já processadas como estão no Parquet (aparadas, nível ajustado). "fim" é o `phrase_offset_s`.

| arquivo | texto | voz | fim (s) |
|---|---|---|---|
| `01_pos_kokoro_pf-dora_ei-luna.wav` | ei, luna! | Kokoro pf_dora | 1,04 |
| `02_pos_piper_pt-BR-faber-medium_ei-luna.wav` | Ei, Luna? | Piper faber | 0,87 |
| `03_pos_xtts_Sofia-Hellen_ei-luna.wav` | ei luna | XTTS Sofia Hellen (teste) | 0,90 |
| `04_pos_xtts_Uta-Obando_ei-luna.wav` | ei luna | XTTS Uta Obando | 0,88 |
| `05_pos_piper_pt-BR-jeff-medium_ei-luna-abre-o-navegador.wav` | Ei Luna, abre o navegador. | Piper jeff (teste) | 0,82 |
| `06_pos_xtts_Ana-Florence_ei-luna-aumenta-o-volume.wav` | ei luna, aumenta o volume. | XTTS Ana Florence | 0,85 |
| `07_pos_kokoro_pm-alex-im-nicola_o-ei-luna.wav` | Ô, ei, Luna! | Kokoro pm_alex+im_nicola | 1,51 |
| `08_neg_kokoro_pm-santa_ei-lua.wav` | Ei, Lua! | Kokoro pm_santa (teste) | 0,81 |
| `09_neg_xtts_Szofi-Granger_ei-lona-que-dia-e-hoje.wav` | Ei Lona, que dia é hoje? | XTTS Szofi Granger | 0,92 |
| `10_neg_f5_f5-Kumar-Dahl_ei-lula.wav` | Ei, Lula | F5 (clone Kumar Dahl) | 0,94 |
| `11_neg_f5_f5-Nova-Hogarth_ei-luma.wav` | Ei, Luma. | F5 (clone Nova Hogarth) | 0,98 |
| `12_neg_f5_f5-Badr-Odhiambo_aluna-desliga-a-televisao.wav` | Aluna, desliga a televisão. | F5 (clone Badr Odhiambo) | 0,62 |

## Para o treino (sessão principal)

- O `train()` aceita lista de conjuntos: `train(det, ["<conjunto atual>", r"<project>\acionador\tts_local\saida"], cfg)`. O `load_clipsets` usa `phrase_onset_s/phrase_offset_s` nas positivas e `onset_s/offset_s` nas confusáveis, e as duas coisas estão preenchidas.
- `saida_teste` serve para medir recall e falsos disparos em vozes novas: `load_bench(r"...\tts_local\saida_teste", split="test")`. Lembre que são vozes sintéticas; a medida que importa continua sendo a da sua voz no headset.
- Ainda é tudo TTS: os 58 locutores do XTTS são vozes genéricas do modelo multilíngue, não locutores brasileiros, e o sotaque em português varia (o que ajuda a generalizar). Nenhuma voz é a sua. A clonagem da sua voz (XTTS ou F5, já instalados) fica para quando as gravações existirem: basta uma referência de 5 a 10 s por voz.
- Pontos fracos: as positivas do Piper ficaram poucas (217) depois do filtro, e o filtro favorece pronúncias bem claras. Se o modelo continuar perdendo chamadas suas, vale gerar mais positivas com o XTTS em velocidades mais altas e com fala mais "comida".

## Como reproduzir

Tudo em `acionador\tts_local\`, venvs em `.venv\{leve,xtts,f5}` (ignorados pelo git), modelos no cache do Hugging Face (`~\.cache\huggingface\hub`).

```powershell
.venv\leve\Scripts\python.exe -X utf8 gerar_leve.py            # Kokoro + Piper
.venv\leve\Scripts\python.exe -X utf8 fonemas.py               # distâncias fonêmicas
.venv\xtts\Scripts\python.exe -X utf8 gerar_xtts.py            # XTTS-v2
.venv\xtts\Scripts\python.exe -X utf8 gerar_xtts.py refs       # referências para o F5
.venv\f5\Scripts\python.exe -X utf8 gerar_f5.py                # F5-TTS pt-BR
.venv\xtts\Scripts\python.exe -X utf8 verificar_asr.py         # Whisper (QA)
..\..\livekit-wakeword\.venv\Scripts\python.exe -I -X utf8 montar_parquet.py
```

Todos os geradores e o ASR são retomáveis (pulam o que já está no manifesto `saida_wav\*.jsonl`). O plano de falas (`textos.py`) usa semente fixa. WAVs intermediários e transcrições ficam em `saida_wav\`; contagens e motivos de descarte, em `saida_wav\resumo.json`.

Ajustes de instalação no Windows: o `coqui-tts` com torch 2.11 exige o pacote `torchcodec` (instalado sem dependências, não é usado); o F5 lê a referência com `soundfile` em vez de `torchaudio.load` (sem FFmpeg); e o `faster-whisper` recebe o áudio já decodificado (o PyAV 19 quebrou `av.open(metadata_errors=…)`) e usa as DLLs CUDA do PyTorch.
