# "ei luna" r1: v2_tts + gravações reais (19/12/2026)

Modelo: `acionador\modelos\ei_luna_r1.onnx`, com a mesma arquitetura e o mesmo custo da v2_tts (11,3 ms por segundo de áudio no T3).

## Como foi treinado
- Receita da v2_tts: conjunto da v2 (TTS LiveKit), TTS local e 10.000 passos (`acionador\treino\treinar.py`, 11 min na GPU).
- Acréscimo: `acionador\coleta\parquet_reais`, feito pelo `coleta\cortar.py` a partir de cerca de 1h10 de gravação no A50. Cada clipe entra 3 vezes:
  - 217 "ei luna" isolados;
  - as mesmas 217 com outra fala sua emendada logo depois;
  - 44 frases corridas ("Ei Luna, liga a luz…");
  - 148 frases parecidas;
  - 333 trechos de ambiente de 4 s.
- O cortador descartou 16 das 596 falas, cuja duração detectada era incoerente.
- **Reserva de teste:** 25% das falas de cada sessão, mais o último quarto de cada ambiente, nunca entram no treino (`coleta\cortes\teste`).
- **Calibração muito mais rígida que a da v2_tts** (logit 5,60 contra 3,31). As notas do r1 ficam comprimidas entre 0,4 e 0,8. Por isso ele foi comparado num limiar que dá o mesmo nível de alarmes falsos, não no mesmo limiar.

## Ponto de operação: mesmo nível de alarmes falsos

| | v1 @0,5 | v2_tts @0,7 (em uso) | **r1 @0,45** | r1 @0,4 |
|---|---|---|---|---|
| T3, 16,4 h de português: FA/h | 0,06 | 0,00 (máx. 0,673) | **0,00** (máx. 0,408) | 0,06 |
| Reservadas: todas as positivas (112) | 85% | 91% | **96%** | 97% |
| Reservadas: frase corrida (36) | 26 | 33 | **36** | 36 |
| Reservadas: TV (17) | 13 | 14 | 13 | 14 |
| Reservadas: voz baixa (11) | 10 | 11 | 11 | 11 |
| Reservadas: confusáveis que disparam (43) | 1 (ei lona) | 1 (ei lona 0,71) | **0** | 1 |
| Reservadas: ambiente, 114 × 4 s | 0 | 0 | 0 | 0 |
| T4 antigo: perto (20) | 15 | 17 | **19** | 19 |
| T4 antigo: TV (20) | 11 | 9 | 8 | 14 |
| T4 antigo: confusas que disparam (19, sem a "ei lua") | 2 (ei lona, ei lula) | **0** | **0** | 0 |
| Ao vivo, 2 gravações do roteiro: "ei luna" com nota ≥ limiar | — | ~19/21 | ~20/21 | 21/21 |
| Ao vivo: parecidas e conversa, nota máxima | 0,01 | 0,02 | 0,03 | 0,03 |
| Bench sintético da v1: score / confusáveis aceitas @0,5 | 0,756 / 5,2% | 0,778 / 8,4% | 0,768 / **2,6%** | |

Ressalvas:
- As falas reservadas são do mesmo dia, do mesmo microfone e das mesmas sessões que as de treino. Por isso o ganho medido nelas é otimista. O T4 antigo, gravado num dia diferente, é o teste independente.
- No teste ao vivo, as falas foram separadas pela energia (−50 dBFS), sem transcrição.

## Leitura
- **Ganhou:**
  - frase corrida (36/36);
  - "ei luna" perto do microfone (19/20 no T4 antigo);
  - confusáveis no bench sintético (2,6% contra 8,4%).
- **Empatou:** alarmes falsos no T3 (zero) e confusas do T4 antigo (zero, também para a v2_tts a 0,7). O r1 não dispara em nenhuma das 19 confusas nem com limiar 0,3; a v2_tts dispara com "ei lona" abaixo de 0,7.
- **Não melhorou com TV:** 8/20 no T4 antigo a 0,45, contra 9/20 da v2_tts. As notas com TV ficam justamente entre 0,4 e 0,5, então o resultado depende muito do limiar: 14/20 a 0,4, 3/20 a 0,5.
- Pela meta do plano, confusas 0/20 já está cumprida; TV ≥ 17/20 ainda não. O caminho natural é a verificação em segunda etapa (fase D), que permite baixar o limiar do detector, e mais exemplos com TV.

## Em uso
Desde 19/12/2026 (fim da tarde), a pedido do usuário, é o modelo padrão do `motor_rs` com limiar **0,45**
(`MODELO_PADRAO`/`LIMIAR_PADRAO` em `acionador\motor_rs\src\main.rs`). Conferido com o motor recompilado:
- `ao_vivo_2.wav`: 10 detecções, as mesmas 9 da v2_tts a 0,7 mais a frase 9 (82,8 s);
- `ao_vivo_3_v2_tts.wav`: 10 detecções, as mesmas da v2_tts; o primeiro "ei luna" sozinho (22,1 s, nota 0,43) fica abaixo do limiar;
- nenhum disparo fora das falas com "ei luna". Notas em `acionador\motor_rs\resultados\ao_vivo_*_notas_r1.json`.

## Correção (19/12/2026)
A fala "ei lua" das confusas do T4 antigo (a 1ª, aviso em 4,96 s de `fontes\testes\dados\t4_ei_luna\confusas.wav`) foi dita como "ei luna" por engano, segundo o usuário. Ela não conta como confusa. Os modelos que disparavam nela estavam certos; as tabelas acima já a excluem.

## Limiar 0,4 (19/12/2026, noite)
A pedido do usuário, depois da fase D (`acionador\verificador\RESULTADO.md`), o limiar padrão do `motor_rs` passou de 0,45 para **0,4**. Conferido com o motor recompilado: 21/21 nas duas gravações do roteiro ao vivo (agora também o primeiro "ei luna" de `ao_vivo_3`, nota 0,43), 14/20 no `tv.wav` do T4 antigo e, nas confusas, só a fala 1 (o "ei luna" dito por engano). No T3, o r1 a 0,4 tem 0,06 FA/h (meta: ≤ 0,1).
