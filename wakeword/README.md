# luna-wakeword

Acionador por voz **"ei luna"** em português, para um assistente local que fica ouvindo 24 horas no Windows.
O modelo usa como base o [livekit-wakeword](https://github.com/livekit/livekit-wakeword) e foi treinado com
três fontes:
- vozes sintéticas;
- TTS local em pt-BR;
- gravações reais do autor.

Ele roda num motor próprio em Rust (`motor_rs`), que gasta cerca de 13 MB de RAM e menos de 0,1% da CPU.

## Resultados do modelo em uso (`modelos/ei_luna_r2.onnx`, limiar 0,45)

| teste | resultado | meta |
|---|---|---|
| Alarmes falsos em 16,4 h de fala em português (MLS pt) | **0,06 por hora** | ≤ 0,1 |
| "ei luna" perto do microfone | **20/20** | ≥ 19/20 |
| "ei luna" com a TV ligada | **17/20** | ≥ 17/20 |
| Confusáveis ("ei lua", "ei lona", "ei lula", "aluna"…) | **0/19** | 0 |
| Gravações reais reservadas, nunca usadas no treino | **98%** (126/129) | ≥ 95% |

Medido com headset (Astro A50). Voz bem baixa ainda falha. O histórico completo dos modelos (v1, v2_tts, r1,
r2 e micro) está nos `RESULTADO.md` de cada pasta em `treino/`.

## Estrutura

| pasta | o que tem |
|---|---|
| `motor_rs/` | Motor em Rust, com captura WASAPI e ONNX Runtime de 1 thread. Modos: microfone, arquivo WAV e protocolo stdin/JSON. Também traz a cascata micro → standard e a mineração de disparos. Ver `motor_rs/RELATORIO.md`. |
| `modelos/` | `ei_luna_r2.onnx`: modelo de streaming em uso (7,4 MB). `ei_luna_r2_micro_audio.onnx`: micro para a cascata, recebe áudio. `ei_luna_r2_micro.onnx`: o mesmo micro no formato livekit, recebe log-mel. |
| `treino/` | `treinar.py`: modelo standard, a partir dos conjuntos Parquet. `treinar_micro.py`: destila o micro do standard. `exportar_micro_audio.py`: exporta o micro com o log-mel embutido. Avaliações e relatórios de cada versão. |
| `coleta/` | `gravar.py`: gravação guiada, com aviso na tela a cada 5 s. `cortar.py`: corta as falas e monta o conjunto Parquet de treino. |
| `tts_local/` | Geração de falas sintéticas em pt-BR (Piper, Kokoro, XTTS-v2 e F5-TTS) e montagem do Parquet. |
| `verificador/` | Experimento de segunda etapa: voz do dono (CAM++) e conferência do texto (Whisper). Não entrou em uso. Ver `verificador/RESULTADO.md`. |
| `mineracao/` | `rotular.py`: marca como certo ou falso os disparos guardados pelo `motor_rs --minerar`. |

## Uso rápido

Precisa do Rust (stable) e de uma `onnxruntime.dll` (o pacote `onnxruntime` do Python já traz uma).

```powershell
cd motor_rs
cargo build --release
.\target\release\motor_rs.exe --listar
.\target\release\motor_rs.exe --microfone --modelo ..\modelos\ei_luna_r2.onnx --limiar 0.45 --ort C:\caminho\onnxruntime.dll
```

Os caminhos padrão em `motor_rs/src/main.rs` (`MODELO_PADRAO` e `ORT_VENV`) apontam para a máquina do autor.
Passe `--modelo` e `--ort`, ou defina a variável `ORT_DYLIB_PATH`.

Outras opções:
- `--wav arquivo.wav` analisa um arquivo offline;
- `--micro ..\modelos\ei_luna_r2_micro_audio.onnx` liga a cascata (ver `treino/ei_luna_r2_micro/RESULTADO.md`);
- `--ajuda` mostra todas.

## Treinar o seu

Os scripts de `treino/` repetem o `livekit-wakeword train` com conjuntos extras. Para usá-los:
1. instale o livekit-wakeword 2.2 (`uv`);
2. gere o conjunto sintético com `livekit-wakeword setup`;
3. grave e corte as suas falas com `coleta/`.

No Windows, passe os conjuntos Parquet por caminho **relativo**. Com caminho absoluto, o `load_clipsets` do
livekit grava o cache por cima da pasta e apaga o Parquet.

## Privacidade

Nenhum áudio vai para o repositório: nem gravações, nem cortes, nem cadastro de voz, nem trechos minerados.
Os modelos guardam só os pesos treinados.

## Licença

Apache 2.0 (ver `LICENSE` e `NOTICE`). Os codificadores pré-treinados vêm do livekit-wakeword, também
Apache 2.0. Parte das falas sintéticas do treino veio do XTTS-v2, cuja licença (Coqui Public Model License)
só permite uso não comercial. Leve isso em conta antes de usar os modelos comercialmente.
