//! motor_rs — runtime 24/7 do acionador "ei luna" (modelo de streaming do livekit-wakeword).
//!
//! Modos:
//!   motor_rs --listar
//!   motor_rs --microfone [N | nome]     ao vivo; imprime as detecções (ex.: --microfone A50)
//!   motor_rs --wav arquivo.wav          offline; detecções e nota máxima (--json grava as notas)
//!   motor_rs --protocolo                int16 cru no stdin, linhas JSON no stdout
//!                                       (mesmo protocolo de comparar/trabalhador.py)
//! Opções: --modelo X.onnx  --limiar 0.45 --ort onnxruntime.dll  --json saida.json  --gravar a.wav
//!         --sem-eco (não baixa prioridade, não liga EcoQoS, não apara a memória)  --verboso
//!         --minerar PASTA [--coleta 0.3]  (fase C: guarda áudio e nota de cada quase disparo; ver minerar.rs)
//!         --micro X_micro_audio.onnx [--suspeita 0.1]  (fase F: cascata micro sempre ligado → standard)

mod captura;
mod detector;
mod minerar;
mod processo;
mod reamostra;
mod wav;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

use ort::session::Session;

use detector::{Acionador, Cascata, Detector, Livekit, Portao, QUADRO, TAXA};

/// Modelo e limiar em uso desde 19/12/2026 (noite): r2 a 0,45, treinado com gravações reais e TV alta
/// (ver acionador\treino\ei_luna_r2\RESULTADO.md).
/// Antes: r1 a 0,4 e a 0,45; modelos\ei_luna_v2_tts.onnx com 0,7; e antes dele treino\ei_luna\ei_luna.onnx (v1) com 0,5.
const MODELO_PADRAO: &str = r"<project>\acionador\modelos\ei_luna_r2.onnx";
const LIMIAR_PADRAO: f32 = 0.45;
const ORT_VENV: &str =
    r"<project>\livekit-wakeword\.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll";
/// Intervalo mínimo entre detecções.
const INTERVALO: u64 = 2 * TAXA as u64;
/// Limiares em que o modo --wav lista detecções no JSON (os mesmos do pontuar.py).
const LIMIARES: [f64; 10] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];

enum Modo {
    Listar,
    Microfone(Option<captura::Seletor>),
    Wav(PathBuf),
    Protocolo,
}

struct Opcoes {
    modo: Modo,
    modelo: PathBuf,
    ort: Option<PathBuf>,
    limiar: f32,
    json: Option<PathBuf>,
    gravar: Option<PathBuf>,
    eco: bool,
    verboso: bool,
    minerar: Option<PathBuf>,
    coleta: f32,
    micro: Option<PathBuf>,
    suspeita: f32,
}

const AJUDA: &str = "\
uso: motor_rs (--listar | --microfone [N | parte do nome] | --wav ARQ.wav | --protocolo) [opções]
  --modelo X.onnx   modelo de streaming do livekit-wakeword (padrão: acionador\\modelos\\ei_luna_r2.onnx)
  --limiar L        limiar de disparo (padrão 0.45); intervalo mínimo de 2 s entre disparos
  --ort DLL         onnxruntime.dll (padrão: --ort, ORT_DYLIB_PATH, pasta do exe, venv do livekit)
  --json SAIDA      (--wav) grava resumo e notas por quadro
  --gravar ARQ.wav  (--microfone) grava o áudio de 16 kHz que o modelo ouve (para analisar com --wav)
  --sem-eco         não baixa a prioridade, não liga o EcoQoS e não apara a memória
  --verboso         (--microfone) imprime a nota máxima a cada 10 s
  --minerar PASTA   (--microfone, --wav) guarda 3 s antes + 1 s depois de cada nota >= --coleta
                    em PASTA\\*.wav e PASTA\\eventos.jsonl (fase C, mineração de falsos alarmes)
  --coleta L        nota mínima para guardar na mineração (padrão 0.3)
  --micro X.onnx    cascata (fase F): o modelo micro (exportar_micro_audio.py) fica sempre ligado e só
                    acorda o standard quando passa de --suspeita (padrão 0.1)";

fn ler_opcoes() -> Result<Opcoes, String> {
    let mut a = std::env::args().skip(1).peekable();
    let mut modo = None;
    let mut o = Opcoes {
        modo: Modo::Listar,
        modelo: PathBuf::from(MODELO_PADRAO),
        ort: None,
        limiar: LIMIAR_PADRAO,
        json: None,
        gravar: None,
        eco: true,
        verboso: false,
        minerar: None,
        coleta: 0.3,
        micro: None,
        suspeita: 0.1,
    };
    let valor = |a: &mut std::iter::Peekable<std::iter::Skip<std::env::Args>>, op: &str| {
        a.next().ok_or_else(|| format!("{op} precisa de um valor"))
    };
    while let Some(arg) = a.next() {
        match arg.as_str() {
            "--listar" => modo = Some(Modo::Listar),
            "--microfone" => {
                let sel = match a.peek() {
                    Some(s) if !s.starts_with("--") => {
                        let s = a.next().unwrap();
                        Some(match s.parse() {
                            Ok(n) => captura::Seletor::Indice(n),
                            Err(_) => captura::Seletor::Nome(s),
                        })
                    }
                    _ => None,
                };
                modo = Some(Modo::Microfone(sel));
            }
            "--wav" => modo = Some(Modo::Wav(valor(&mut a, "--wav")?.into())),
            "--protocolo" => modo = Some(Modo::Protocolo),
            "--modelo" => o.modelo = valor(&mut a, "--modelo")?.into(),
            "--ort" => o.ort = Some(valor(&mut a, "--ort")?.into()),
            "--limiar" => {
                o.limiar = valor(&mut a, "--limiar")?.parse().map_err(|_| "--limiar deve ser um número")?
            }
            "--json" => o.json = Some(valor(&mut a, "--json")?.into()),
            "--gravar" => o.gravar = Some(valor(&mut a, "--gravar")?.into()),
            "--micro" => o.micro = Some(valor(&mut a, "--micro")?.into()),
            "--suspeita" => {
                o.suspeita = valor(&mut a, "--suspeita")?.parse().map_err(|_| "--suspeita deve ser um número")?
            }
            "--minerar" => o.minerar = Some(valor(&mut a, "--minerar")?.into()),
            "--coleta" => {
                o.coleta = valor(&mut a, "--coleta")?.parse().map_err(|_| "--coleta deve ser um número")?
            }
            "--sem-eco" => o.eco = false,
            "--verboso" => o.verboso = true,
            "-h" | "--help" | "--ajuda" => {
                println!("{AJUDA}");
                std::process::exit(0);
            }
            outro => return Err(format!("argumento desconhecido: {outro}\n{AJUDA}")),
        }
    }
    o.modo = modo.ok_or_else(|| AJUDA.to_string())?;
    Ok(o)
}

fn caminho_ort(o: &Opcoes) -> PathBuf {
    if let Some(p) = &o.ort {
        return p.clone();
    }
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        return p.into();
    }
    if let Some(p) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("onnxruntime.dll"))) {
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(ORT_VENV)
}

/// ONNX Runtime com 1 thread e sem "girar em vazio" (igual ao `onnx_economico()` do
/// comparar/trabalhador.py), e o modelo de streaming aquecido.
fn ambiente_ort(o: &Opcoes) -> Result<ort::environment::Environment, String> {
    let dll = caminho_ort(o);
    ort::init_from(&dll)
        .map_err(|e| format!("carregar {}: {e}", dll.display()))?
        .with_name("motor_rs")
        .build()
        .map_err(|e| format!("criar ambiente ORT: {e}"))
}

fn abrir_detector(env: &ort::environment::Environment, modelo: &Path) -> Result<Livekit, String> {
    if !modelo.exists() {
        return Err(format!("modelo não encontrado: {}", modelo.display()));
    }
    let f = |e: ort::Error<ort::session::builder::SessionBuilder>| format!("opções da sessão: {e}");
    let mut sessao = Session::builder(env)
        .map_err(|e| format!("criar sessão: {e}"))?
        .with_intra_threads(1)
        .map_err(f)?
        .with_inter_threads(1)
        .map_err(f)?
        .with_intra_op_spinning(false)
        .map_err(f)?
        .with_inter_op_spinning(false)
        .map_err(f)?
        // igual ao session_options() do livekit (só afeta arm64)
        .with_config_entry("mlas.disable_kleidiai", "1")
        .map_err(f)?
        // sem arena de memória: ~2 MB a menos de memória privada, mesma velocidade
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(f)?;
    let sessao: Session = sessao
        .commit_from_file(modelo)
        .map_err(|e| format!("abrir {}: {e}", modelo.display()))?;
    Livekit::abrir(sessao, modelo)
}

/// O standard sozinho ou, com --micro, a cascata micro → standard (fase F).
fn novo_detector(o: &Opcoes) -> Result<Cascata, String> {
    // um ambiente só por processo (o ORT recusa o segundo)
    let env = ambiente_ort(o)?;
    let standard = Cascata::so_standard(Box::new(abrir_detector(&env, &o.modelo)?));
    Ok(match &o.micro {
        Some(m) => standard.com_leve(Box::new(abrir_detector(&env, m)?), o.suspeita),
        None => standard,
    })
}

fn novo_acionador(o: &Opcoes, estrito: bool) -> Result<Acionador, String> {
    // Ponto de extensão: Acionador::com_verificador(...) (verificador em Rust, não planejado).
    Ok(Acionador::new(Box::new(novo_detector(o)?), Portao::new(o.limiar, INTERVALO, estrito)))
}

/// Arredonda como o `round(x, n)` do Python (para valores comuns).
fn arred(x: f64, casas: i32) -> f64 {
    let m = 10f64.powi(casas);
    (x * m).round() / m
}

fn json_texto(s: &str) -> String {
    let mut r = String::with_capacity(s.len() + 2);
    r.push('"');
    for c in s.chars() {
        match c {
            '"' => r.push_str("\\\""),
            '\\' => r.push_str("\\\\"),
            c if (c as u32) < 0x20 => r.push_str(&format!("\\u{:04x}", c as u32)),
            c => r.push(c),
        }
    }
    r.push('"');
    r
}

// ---------------------------------------------------------------- --wav

/// Detecções no estilo do pontuar.py: nota >= limiar e >= 2 s desde a última.
fn deteccoes(tempos: &[f64], notas: &[f32], limiar: f64) -> Vec<f64> {
    let (mut out, mut ultimo) = (Vec::new(), -1e9f64);
    for (t, &n) in tempos.iter().zip(notas) {
        if n as f64 >= limiar && t - ultimo >= 2.0 {
            out.push(arred(*t, 2));
            ultimo = *t;
        }
    }
    out
}

fn percentil(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let (i, frac) = (pos.floor() as usize, pos - pos.floor());
    if i + 1 < s.len() { s[i] + (s[i + 1] - s[i]) * frac } else { s[i] }
}

fn modo_wav(o: &Opcoes, arquivo: &Path) -> Result<(), String> {
    let (mut audio, taxa) = wav::ler(arquivo)?;
    if taxa as usize != TAXA {
        // mesmo caminho do microfone: float, reamostrador em blocos de 80 ms, volta a int16
        let mut r = reamostra::Reamostrador::new(taxa);
        let x: Vec<f32> = audio.iter().map(|&s| s as f32 / 32768.0).collect();
        let mut y = Vec::with_capacity(audio.len() * TAXA / taxa as usize + QUADRO);
        for bloco in x.chunks((taxa as usize * 80 / 1000).max(1)) {
            r.processar(bloco, &mut y);
        }
        audio = y.into_iter().map(reamostra::para_i16).collect();
        eprintln!("(reamostrado de {taxa} Hz para 16 kHz)");
    }
    let mut det = novo_detector(o)?;
    let mut minerador = match &o.minerar {
        Some(p) => Some(minerar::Minerador::new(p, o.coleta, o.limiar, &o.modelo)?),
        None => None,
    };
    let mut quadro = vec![0f32; QUADRO];
    let (mut notas, mut tempos) = (Vec::new(), Vec::new());
    let mut gasto = Duration::ZERO;
    let mut i = 0;
    while i + QUADRO <= audio.len() {
        for (d, &s) in quadro.iter_mut().zip(&audio[i..i + QUADRO]) {
            *d = s as f32 / 32768.0;
        }
        let t0 = Instant::now();
        let nota = det.alimentar(&quadro)?;
        notas.push(nota);
        gasto += t0.elapsed();
        if let Some(m) = minerador.as_mut() {
            m.alimentar(&audio[i..i + QUADRO], nota)?;
        }
        tempos.push((i + QUADRO) as f64 / TAXA as f64);
        i += QUADRO;
    }
    if notas.is_empty() {
        return Err("áudio mais curto que 80 ms".into());
    }
    if let Some(m) = &minerador {
        m.status()?;
    }
    let dur = audio.len() as f64 / TAXA as f64;
    let ms_por_s = arred(1000.0 * gasto.as_secs_f64() / dur, 2);
    let v: Vec<f64> = notas.iter().map(|&n| n as f64).collect();
    let (mut imax, mut max) = (0, f64::MIN);
    for (k, &x) in v.iter().enumerate() {
        if x > max {
            (imax, max) = (k, x);
        }
    }
    let media = v.iter().sum::<f64>() / v.len() as f64;
    let p99 = percentil(&v, 99.0);
    let nome = arquivo.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let dets = deteccoes(&tempos, &notas, o.limiar as f64);
    println!(
        "motor_rs {nome}: max={:.4} em {:.2} s; {} detecção(ões) @{}: {:?} ({ms_por_s} ms/s)",
        max, tempos[imax], dets.len(), o.limiar, dets
    );
    if let Some((f, n)) = det.uso_standard() {
        println!("  cascata: standard acordado {:.1}% do tempo, {n} despertar(es)", 100.0 * f);
    }

    if let Some(saida) = &o.json {
        let mut j = String::new();
        j.push_str(&format!(
            "{{\"motor\": \"motor_rs\", \"modelo\": {}, \"resultados\": [{{\"arquivo\": {}, \"duracao_s\": {:?}, \"ms_por_s\": {:?}, \"nota\": {{\"max\": {:?}, \"media\": {:?}, \"p99\": {:?}, \"t_max\": {:?}, \"deteccoes\": {{",
            json_texto(&o.modelo.to_string_lossy()),
            json_texto(&nome),
            arred(dur, 1),
            ms_por_s,
            arred(max, 4),
            arred(media, 4),
            arred(p99, 4),
            arred(tempos[imax], 2)
        ));
        let partes: Vec<String> = LIMIARES
            .iter()
            .map(|&l| format!("\"{l:?}\": {:?}", deteccoes(&tempos, &notas, l)))
            .collect();
        j.push_str(&partes.join(", "));
        j.push_str("}}, \"notas\": [");
        let ns: Vec<String> = notas.iter().map(|n| format!("{n:?}")).collect();
        j.push_str(&ns.join(", "));
        j.push_str("]}]}\n");
        std::fs::write(saida, j).map_err(|e| format!("gravar {}: {e}", saida.display()))?;
    }
    Ok(())
}

// ---------------------------------------------------------------- --protocolo

fn modo_protocolo(o: &Opcoes) -> Result<(), String> {
    const BLOCO: usize = 320; // 20 ms, como o trabalhador.py
    if o.eco {
        processo::economizar()?;
    }
    let mut acionador = novo_acionador(o, true)?;
    if o.eco {
        processo::aparar_memoria();
    }
    let saida = std::io::stdout();
    let mut saida = saida.lock();
    let mut enviar = |linha: String| -> Result<(), String> {
        saida.write_all(linha.as_bytes()).and_then(|_| saida.write_all(b"\n")).and_then(|_| saida.flush())
            .map_err(|e| format!("stdout: {e}"))
    };
    enviar("{\"pronto\": true}".into())?;
    let mut entrada = std::io::stdin().lock();
    let mut bytes = [0u8; BLOCO * 2];
    let mut bloco = [0i16; BLOCO];
    let (mut pos, mut gasto) = (0u64, Duration::ZERO);
    let mut proximo_status = 10 * TAXA as u64;
    loop {
        if entrada.read_exact(&mut bytes).is_err() {
            break; // fim da entrada (ou bloco incompleto)
        }
        for (s, b) in bloco.iter_mut().zip(bytes.chunks_exact(2)) {
            *s = i16::from_le_bytes([b[0], b[1]]);
        }
        pos += BLOCO as u64;
        let t0 = Instant::now();
        let (_, det) = acionador.processar(&bloco)?;
        gasto += t0.elapsed();
        if let Some(d) = det {
            enviar(format!("{{\"det\": true, \"pos\": {}, \"nota\": {:?}}}", d.pos, arred(d.nota as f64, 2)))?;
        }
        if pos >= proximo_status {
            proximo_status += 10 * TAXA as u64;
            let ms = 1000.0 * gasto.as_secs_f64() / (pos as f64 / TAXA as f64);
            enviar(format!("{{\"status\": true, \"ms_por_s\": {:?}}}", arred(ms, 2)))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- --microfone

fn modo_microfone(o: &Opcoes, seletor: Option<captura::Seletor>) -> Result<(), String> {
    if o.eco {
        if let Err(e) = processo::economizar() {
            eprintln!("aviso: {e}");
        }
    }
    let mut acionador = novo_acionador(o, false)?;
    eprintln!("{} modelo {} carregado; limiar {}", processo::agora(), o.modelo.display(), o.limiar);
    let mut audio16 = Vec::with_capacity(2 * QUADRO);
    let mut bloco: Vec<i16> = Vec::with_capacity(2 * QUADRO);
    let (mut solucos, mut ultimo_aviso) = (0u64, None);
    let mut seletor = seletor.unwrap_or(captura::Seletor::Padrao);
    let mut gravador = match &o.gravar {
        Some(c) => Some(wav::Gravador::criar(c)?),
        None => None,
    };
    let mut minerador = match &o.minerar {
        Some(p) => {
            eprintln!("{} mineração em {} (guarda notas >= {})", processo::agora(), p.display(), o.coleta);
            Some(minerar::Minerador::new(p, o.coleta, o.limiar, &o.modelo)?)
        }
        None => None,
    };
    loop {
        let cap = match captura::abrir(&seletor) {
            Ok(c) => c,
            // índice que não existe na partida: provável erro de digitação
            Err(e) if matches!(seletor, captura::Seletor::Indice(_)) => return Err(e),
            Err(e) => {
                eprintln!("{} microfone indisponível: {e}; nova tentativa em 5 s", processo::agora());
                std::thread::sleep(Duration::from_secs(5));
                continue;
            }
        };
        eprintln!("{} ouvindo: {} ({} Hz, {} canal(is))", processo::agora(), cap.nome, cap.taxa, cap.canais);
        if let (captura::Seletor::Indice(_) | captura::Seletor::Nome(_), Some(id)) = (&seletor, &cap.id) {
            seletor = captura::Seletor::Id(id.clone(), cap.nome.clone());
        }
        let mut ream = (cap.taxa as usize != TAXA).then(|| reamostra::Reamostrador::new(cap.taxa));
        acionador.reiniciar();
        let (mut max_janela, mut amostras_janela) = (0f32, 0usize);
        let mut amostras_abertura = 0usize;
        loop {
            match cap.rx.recv_timeout(Duration::from_secs(5)) {
                Ok(captura::Mensagem::Audio(x)) => {
                    audio16.clear();
                    match ream.as_mut() {
                        Some(r) => r.processar(&x, &mut audio16),
                        None => audio16.extend_from_slice(&x),
                    }
                    bloco.clear();
                    bloco.extend(audio16.iter().map(|&v| reamostra::para_i16(v)));
                    let (nota, det) = acionador.processar(&bloco)?;
                    if let Some(g) = gravador.as_mut() {
                        g.escrever(&bloco)?;
                    }
                    if let Some(m) = minerador.as_mut() {
                        m.alimentar(&bloco, nota)?;
                    }
                    // 2 s depois de abrir o microfone, devolve as páginas usadas só na carga
                    // (modelo, ORT, WASAPI): o working set cai de ~46 para ~19 MB e fica lá
                    if amostras_abertura < 2 * TAXA {
                        amostras_abertura += bloco.len();
                        if amostras_abertura >= 2 * TAXA && o.eco {
                            processo::aparar_memoria();
                        }
                    }
                    if let Some(d) = det {
                        println!("{} detecção nota={:.2} (t={:.2} s)", processo::agora(), d.nota, d.pos as f64 / TAXA as f64);
                    }
                    if o.verboso {
                        max_janela = max_janela.max(nota);
                        amostras_janela += bloco.len();
                        if amostras_janela >= 10 * TAXA {
                            eprintln!("{} nota máx. 10 s: {:.3} (soluços: {solucos})", processo::agora(), max_janela);
                            (max_janela, amostras_janela) = (0.0, 0);
                        }
                    }
                }
                Ok(captura::Mensagem::Soluco) => {
                    solucos += 1;
                    if ultimo_aviso.is_none_or(|t: Instant| t.elapsed() >= Duration::from_secs(60)) {
                        eprintln!("{} soluço no áudio (descontinuidade do WASAPI); total: {solucos}", processo::agora());
                        ultimo_aviso = Some(Instant::now());
                    }
                }
                Ok(captura::Mensagem::Erro(e)) => {
                    eprintln!("{} erro na captura: {e}; reabrindo", processo::agora());
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    eprintln!("{} sem áudio há 5 s; reabrindo", processo::agora());
                    break;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        drop(cap);
        std::thread::sleep(Duration::from_secs(2));
    }
}

fn main() {
    let r = ler_opcoes().and_then(|mut o| match std::mem::replace(&mut o.modo, Modo::Listar) {
        Modo::Listar => captura::listar(),
        Modo::Microfone(sel) => modo_microfone(&o, sel),
        Modo::Wav(arq) => modo_wav(&o, &arq),
        Modo::Protocolo => modo_protocolo(&o),
    });
    if let Err(e) = r {
        eprintln!("erro: {e}");
        std::process::exit(1);
    }
}
