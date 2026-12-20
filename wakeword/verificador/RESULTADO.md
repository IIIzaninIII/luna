# Fase D: verificação em segunda etapa (19/12/2026)

## O que foi feito
- **Modelos baixados** (autorizados pelo usuário, de `github.com/k2-fsa/sherpa-onnx/releases`), em `modelos\`:
  - voz: CAM++ do 3D-Speaker (`3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`, 27 MB) e ResNet34 do WeSpeaker (`wespeaker_en_voxceleb_resnet34_LM.onnx`, 25 MB);
  - texto: Whisper tiny (111 MB) e base (198 MB), versões int8 do sherpa-onnx.
- **Referência sem download:** Whisper large-v3-turbo já baixado na fase do TTS (faster-whisper, placa de vídeo).
- **Cadastro da voz:** 217 "ei luna" isolados das gravações de treino; centróide dos embeddings em `dados\cadastro_<voz>.npy`.
- **Eventos** (`preparar.py`): r1 com limiar 0,3. Cada evento é o áudio de 2 s antes a 0,25 s depois do disparo, como o motor entregaria ao verificador. Fontes:
  - reservadas: 113 eventos;
  - T4 antigo: 39;
  - ao vivo: 21;
  - T3: 3 disparos em 16,4 h;
  - impostores sem detector: 34 trechos de MLS e 114 de ambiente;
  - treino: 262, só para conferir.
- **Medição** (`avaliar.py`, `avaliar_grande.py`) e comparação de políticas (`resumir.py`, que grava `dados\politicas.json`).

## O que cada peça mede

**Voz.** O CAM++ separa melhor que o ResNet34 e é mais rápido (28 ms contra 76 ms por evento, 1 thread).

| conjunto | similaridade com o cadastro (CAM++) |
|---|---|
| "ei luna" do usuário sem TV | de 0,46 a 0,89 |
| MLS e os 3 disparos do T3 | ≤ 0,24 |
| "ei luna" com TV ligada nas reservadas | de 0,50 a 0,80 |
| "ei luna" com TV alta no T4 antigo | de 0,02 a 0,66, mediana 0,25 |

Com TV alta, a voz do usuário fica irreconhecível para o modelo e se mistura com a de estranhos.

**Texto.** A regra é aceitar se aparecer "luna", inclusive grudado, como em "Iluna" ou "Aeluna".

| Whisper | "ei luna" reservadas sem TV | com TV, T4 antigo | "ei lona" do usuário | tempo |
|---|---|---|---|---|
| tiny | 16 de 95 (alucina "Ele não é") | — | — | 118 ms |
| base | 59 de 95 | 0 de 18 | aceita 1 de 3 | 175 ms |
| large-v3-turbo, GPU | 93 de 95 | 8 de 18 | escreve "Luna" em 4 de 4 | 115 ms |

O texto não ajuda:
- os Whisper pequenos não reconhecem "ei luna";
- o grande ouve "ei lona" como "Luna", então não separa as confusáveis;
- ninguém transcreve bem com TV alta.

## Políticas comparadas

| política | reservadas: positivas (112) | reservadas: TV (17) | reservadas: confusáveis (43) | T4 perto (20) | T4 TV (20) | T4 confusas (19) | ao vivo (21) | T3 FA/h |
|---|---|---|---|---|---|---|---|---|
| r1 @0,45 (em uso) | 107 | 13 | 0 | 19 | 8 | 0 | 20 | 0,0 |
| r1 @0,4 | 109 | 14 | 1 | 19 | 14 | 0 | 21 | 0,06 |
| r1 @0,3 | 111 | 16 | 2 | **20** | **18** | 0 | 21 | 0,18 |
| @0,3; abaixo de 0,45 só com voz ≥ 0,25 | 111 | 16 | 2 | 20 | 11 | 0 | 21 | **0,0** |
| **@0,3; abaixo de 0,4 só com voz ≥ 0,25** | 111 | 16 | 2 | 20 | 15 | 0 | 21 | 0,06 |
| @0,3; voz ≥ 0,3 sempre | 111 | 16 | 2 | 20 | 7 | 0 | 21 | 0,0 |
| @0,3; abaixo de 0,45 com voz ≥ 0,25 ou Whisper grande "luna" | 111 | 16 | 2 | 20 | 15 | 0 | 21 | 0,0 |
| @0,3; abaixo de 0,45 com voz ≥ 0,25 e Whisper base "luna" | 107 | 13 | 1 | 20 | 8 | 0 | 21 | 0,0 |

(T4 confusas sobre 19: a 1ª fala, "ei lua", era "ei luna" dita por engano.)

## Leitura
- **O detector sozinho a 0,3 já bate quase todas as metas.**
  - Bate: T4 perto 20/20, TV 18/20, nenhuma confusa e 99% nas reservadas.
  - Falha em alarmes falsos no T3: 0,18 por hora, para uma meta de até 0,1.
  - E dispara em 2 das 43 confusáveis reservadas, as duas gravadas com TV ("ei lona" 0,31, "ei duna" 0,42).
- **O verificador de voz corta os alarmes falsos do T3, mas também derruba o "ei luna" com TV alta.** No T4 antigo, o "ei luna" com TV alta parece outra pessoa. Por isso, conferir a voz sempre derruba a TV para 7/20.
- **A política escolhida no código** (`verificar.py`):
  - detector a 0,3;
  - nota de pico ≥ 0,4 aceita direto;
  - entre 0,3 e 0,4, só aceita com voz ≥ 0,25.
  - Resultado: TV 15/20, 99% nas reservadas, T3 0,06 FA/h. Ganha pouco do r1 @0,4 sem verificador (14/20, 97%) e passa a disparar em mais uma confusável reservada.
- **Ressalva:** o corte de voz 0,25 foi escolhido olhando estes mesmos dados, e o maior disparo do T3 teve 0,24. A margem é pequena e o resultado é otimista.
- **Conclusão:** a verificação em segunda etapa, como planejada (voz + texto), não leva a TV a 17/20. O gargalo é a voz do usuário encoberta pela TV, e isso atrapalha tanto o detector quanto os verificadores.
- **Caminhos que sobram:**
  - limpar o áudio antes, com um separador ou redutor de ruído de fala (o sherpa-onnx tem o GTCRN, pequeno);
  - mais exemplos com TV alta no treino (r2);
  - medir o alarme falso real com TV ligada por horas (fase C, mineração).

Uso: `..\..\sherpa-onnx\.venv\Scripts\python.exe -X utf8 verificar.py cadastrar`, depois `Verificador().confirmar(audio, nota)`.
Ainda não está no `motor_rs`. Lá, o CAM++ precisa de fbank de 80 bandas antes do ONNX: em Rust isso é feito à mão ou pela API C do sherpa-onnx.
