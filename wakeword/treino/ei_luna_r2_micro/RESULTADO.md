# Fase F: modelo micro e cascata micro → r2 (19/12/2026, noite)

## O que foi feito
- **Treino** (`treino\treinar_micro.py`): micro do livekit (BC-ResNet, a versão feita para microcontrolador),
  destilado do r2. Usou os mesmos conjuntos do r2: TTS v2, TTS local e gravações reais. Foram 5000 passos
  com destilação de peso 2, p_party 0,6 e calibração com temperatura 4 (logit 6,60). O treino levou 11 min
  na GPU. Saída: `modelos\ei_luna_r2_micro.onnx` (821 kB, contra 7,4 MB do r2), que recebe log-mels.
- **Exportação para o motor** (`treino\exportar_micro_audio.py`): o mesmo micro com o log-mel calculado
  dentro do ONNX. Ele recebe áudio (`chunk` + `a` + estados), igual ao standard, e o `Livekit` do motor_rs
  carrega sem mudança. Saída: `modelos\ei_luna_r2_micro_audio.onnx` (1,9 MB, porque a base da STFT vai
  junto). As notas batem com o `MicroRuntime` do livekit: a diferença máxima é de 1,6e-5.
- **Cascata no motor_rs:**
  - `--micro X_micro_audio.onnx [--suspeita 0.1]` liga a `Cascata` que já existia. O micro fica sempre
    ligado. Quando ele passa da suspeita, o standard recomeça do estado aquecido, recebe os últimos 2 s e
    fica acordado até 2 s depois da última suspeita.
  - Correção: o motor passou a criar um ambiente ORT só por processo, porque o ORT recusa o segundo.
  - O modo `--wav` passa pela cascata e informa quanto tempo o standard ficou acordado.
- **Avaliação** (`treino\avaliar_cascata.py`, saída em `avaliacao.json`): roda o próprio motor_rs no T3
  (16,38 h), no T4 e nas reservadas. As reservadas vão num WAV só, com 3 s de silêncio entre os clipes,
  por isso o r2 dá 125 positivas aqui, contra 126 no `testar_reais.py`.

## Resultado no limiar de uso (0,45)

| configuração | T3 FA/h | perto | TV | confusas | reservadas | tv_alta | confusáveis | standard acordado no T3 |
|---|---|---|---|---|---|---|---|---|
| r2 sozinho | 0,06 | 20/20 | 17/20 | 0/19 | 125/129 | 15/17 | 2/53 | 100% |
| micro sozinho | 0,31 | 18/20 | 10/20 | 6/19 | 110/129 | 11/17 | 5/53 | — |
| cascata, suspeita 0,05 | 0 | 20/20 | 17/20 | 0/19 | 125/129 | 15/17 | 2/53 | 12,5% (158 despertares/h) |
| cascata, suspeita 0,1 | 0 | 20/20 | 16/20 | 0/19 | 125/129 | 15/17 | 2/53 | 3,2% (45/h) |
| cascata, suspeita 0,2 | 0 | 20/20 | 16/20 | 0/19 | 125/129 | 15/17 | 2/53 | 0,7% (9/h) |

A 0,4, a cascata com suspeita 0,05 dá:
- T3: 0 FA/h;
- T4: perto 20 e TV 17;
- reservadas: 128/129 positivas e tv_alta 17/17.

O r2 sozinho a 0,4 dá 0,18 FA/h e TV 18. A voz baixa do T4 antigo continua em 0/20 em todas as configurações.

**Custo**, medido no motor_rs com 1 thread, sem nada rodando em paralelo:

| configuração | ms por s de áudio |
|---|---|
| r2 sozinho | 7,9 |
| micro sozinho | 6,3 |
| cascata, suspeita 0,05 | 7,9 a 8,2 |
| cascata, suspeita 0,2 | 6,5 |

Medido no ORT do Python, por passo de 80 ms:
- r2: 0,66 ms;
- micro com entrada de log-mel: 0,45 ms;
- micro com o log-mel embutido: 0,55 ms.

**Memória** (modo `--protocolo`, depois de 30 s):
- r2: working set de 12,5 MB e memória privada de 28,5 MB;
- cascata: working set de 6,2 MB e memória privada de 35,6 MB.

## Leitura
- **O objetivo da fase, gastar menos CPU, não se cumpriu no PC.** O micro é 9 vezes menor em disco, mas no
  ONNX Runtime de x86 custa 70 a 80% do r2. A rede tem muitas convoluções pequenas e 15 tensores de estado,
  então o custo fixo de cada operação pesa mais que a conta em si. Ela foi feita para int8 num
  microcontrolador. A cascata economiza no máximo cerca de 1,4 ms por segundo de áudio, o equivalente a
  0,01% da CPU inteira. Com suspeita baixa, ela fica igual ao r2 ou pior, porque cada despertar reprocessa
  2 s.
- **Os acertos ficaram iguais aos do r2.** Com suspeita 0,05, a cascata empata com o r2 em todos os testes
  a 0,45, então o micro não deixa passar chamadas que o r2 pegaria.
- **A cascata deu menos alarme falso**, porque o standard recomeça a cada despertar e não acumula contexto
  longo de fala contínua. No T3 isso significa 0 alarmes contra 1 do r2 a 0,45, e 0 contra 3 a 0,4. A
  amostra é pequena demais para concluir. A melhora nas reservadas a 0,4 também vem desse recomeço: o r2
  num modelo novo a cada clipe já dava 126.
- **Recomendação: manter o r2 sozinho como padrão.** A cascata fica disponível com `--micro`, para usar se
  um dia o alarme falso real incomodar ou se o acionador for para um microcontrolador.

**Decisão do usuário (19/12/2026):** "Manter o r2". O padrão do motor_rs continua sendo o r2 sozinho, a 0,45.
