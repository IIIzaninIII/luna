# ei_luna_r2: r1 + sessões com TV bem alta (19/12/2026, noite)

## O que mudou em relação ao r1
- **Três sessões novas** gravadas com `coleta\gravar.py` (headset A50), com o som de fundo entre 4 e 5 vezes mais alto que o do T4 antigo com TV (RMS 47):

| sessão | conteúdo | ruído de fundo (RMS) |
|---|---|---|
| `tv_alta` | 50 "ei luna" + 20 confusáveis | 265 |
| `tv_alta2` | o mesmo com outro conteúdo | 200 |
| `ambiente_tv` | 8 min só de TV alta | 198 |

- **Corte** (`coleta\cortar.py --repetir 3`), em clipes únicos de treino, cada um repetido 3 vezes:
  - positivas: 285 + 285 emendadas + 44 de frase corrida;
  - confusáveis: 171;
  - ambiente: 422.
  - 22 das 140 falas de TV alta ficaram de fora, porque a fala não se destacou da TV pela energia.
  - Conferido com o Whisper large-v3-turbo nas reservadas de TV: o fim marcado de "luna" fica a cerca de 0,1 s do fim que o Whisper aponta. Em cerca de 3 de 17, a fala da TV logo depois estica o fim em mais de 0,5 s.
- **Treino:** mesma receita do r1 (`treino\treinar.py ei_luna_r2`), 10 mil passos em cerca de 10 min. A calibração deu logit 5,07 (r1: 5,60). O script agora cria a pasta de saída e tem `--so-exportar`, porque a 1ª exportação falhou por falta da pasta.
- **Reservadas:** o conjunto ganhou as sessões novas. Agora são 129 positivas (17 de TV alta), 53 confusáveis e 144 trechos de ambiente (30 de TV alta). O r1 foi medido de novo nesse conjunto.

## Resultados (comparação com o mesmo nível de alarme falso no T3)

| | r1 @0,4 (em uso) | **r2 @0,45** | r2 @0,47 | r2 @0,4 |
|---|---|---|---|---|
| T3, 16,4 h de português: FA/h | 0,06 | **0,06** (máx. 0,469) | 0,00 | 0,18 |
| T4 antigo: perto (20) | 19 | **20** | 19 | 20 |
| T4 antigo: TV (20) | 14 | **17** | 16 | 18 |
| T4 antigo: confusas que disparam (19) | 0 | **0** | 0 | 0 |
| Reservadas: todas as positivas (129) | 121 (94%) | **126 (98%)** | 125 (97%) | 128 (99%) |
| Reservadas: TV, normal + alta (34) | 26 | **31** | 30 | 33 |
| Reservadas: TV alta (17) | 12 | **16** | 15 | 17 |
| Reservadas: confusáveis que disparam (53) | 1 (ei duna 0,42) | 1 (ei lona 0,47) | **0** | 1 |
| Reservadas: ambiente, 144 × 4 s | 0 | 0 | 0 | 0 |
| Ao vivo, 2 gravações do roteiro (21) | 21 | **21** | — | 21 |
| Bench sintético da v1: score / recall @0,5 / confusáveis aceitas @0,5 | 0,768 / 0,650 / 2,6% | 0,732 / 0,712 / 3,0% | | |
| CPU no `pontuar.py` | 11,3 ms/s | 11,2 ms/s | | |

## Leitura
- **Metas de detecção do plano, todas atingidas pelo r2 a 0,45:**
  - T3 ≤ 0,1 FA/h: 0,06;
  - T4 perto ≥ 19/20: 20;
  - T4 TV ≥ 17/20: 17;
  - nenhuma confusa disparando no T4;
  - recall ≥ 95% nas reservadas: 98%.
  - A meta de RAM e CPU do motor já era atendida e não muda, porque o modelo tem o mesmo tamanho.
- **O ganho veio da TV:**
  - T4 antigo, gravado em outro dia: de 14 para 17 com o mesmo alarme falso;
  - TV alta reservada: de 12 para 16.
  - Fora da TV, empata ou melhora: perto 20/20, baixo e frase corrida iguais.
- **Custos:**
  - as notas do r2 nas 16 h de MLS sobem um pouco (máx. 0,469 contra 0,408), por isso o limiar equivalente é 0,45 e não 0,4;
  - "ei lona" chegou a 0,47 numa reservada. A 0,47 o r2 zera alarmes falsos e confusáveis, mas perde 1 na TV do T4.
  - O bench sintético caiu um pouco no score (0,732 contra 0,768), mas o recall a 0,5 subiu.
- **Ressalva:**
  - as reservadas são do mesmo dia e das mesmas sessões que o treino;
  - o T4 antigo é o teste independente, e nele a TV foi de 14 para 17;
  - o ambiente com TV reservado tem só 2 min (30 trechos de 4 s), pouco para medir alarme falso com TV ligada por horas. Isso fica para a mineração (fase C).

## Em uso
Desde a noite de 19/12/2026, a pedido do usuário, é o modelo padrão do `motor_rs` com limiar **0,45** (`MODELO_PADRAO`/`LIMIAR_PADRAO` em `acionador\motor_rs\src\main.rs`). Conferido com o motor recompilado: 21/21 nas duas gravações do roteiro ao vivo, 20/20 no `perto.wav` e 17/20 no `tv.wav` do T4 antigo e, nas confusas, só a fala 1 (o "ei luna" dito por engano).
