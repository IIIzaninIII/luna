//! Mineração de disparos (fase C): guarda o áudio e a nota de cada "quase disparo".
//!
//! Sempre que a nota passa de `coleta` (padrão 0,3, abaixo do limiar de disparo), grava 3 s antes e
//! 1 s depois em `<pasta>\<data_hora>_<n>.wav` e acrescenta uma linha em `<pasta>\eventos.jsonl`:
//!   {"arquivo": ..., "hora": ..., "audio_s": ..., "nota_max": ..., "disparou": true|false}
//! `disparou` = a nota máxima do evento passou do limiar do motor. A cada 5 min entra uma linha
//! {"status": true, "hora": ..., "audio_s": ...} com o tempo total de áudio ouvido, para calcular
//! alarmes falsos por hora mesmo se o processo for fechado sem aviso. O áudio fica só no disco local.

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::detector::TAXA;
use crate::processo;
use crate::wav;

const ANTES: usize = 3 * TAXA;
const DEPOIS: usize = TAXA;
const INTERVALO: u64 = 2 * TAXA as u64;
const STATUS: u64 = 300 * TAXA as u64;

struct Evento {
    audio: Vec<i16>,
    faltam: usize,
    nota_max: f32,
    hora: String,
    inicio: u64,
}

pub struct Minerador {
    pasta: PathBuf,
    coleta: f32,
    limiar: f32,
    anel: VecDeque<i16>,
    evento: Option<Evento>,
    ultimo: Option<u64>,
    total: u64,
    proximo_status: u64,
    n: u64,
    sessao: String,
}

fn linha(pasta: &Path, texto: &str) -> Result<(), String> {
    let caminho = pasta.join("eventos.jsonl");
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&caminho)
        .map_err(|e| format!("{}: {e}", caminho.display()))?;
    writeln!(f, "{texto}").map_err(|e| format!("{}: {e}", caminho.display()))
}

impl Minerador {
    pub fn new(pasta: &Path, coleta: f32, limiar: f32, modelo: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(pasta).map_err(|e| format!("{}: {e}", pasta.display()))?;
        let hora = processo::agora();
        linha(
            pasta,
            &format!(
                "{{\"inicio\": true, \"hora\": \"{hora}\", \"modelo\": {}, \"limiar\": {limiar:?}, \"coleta\": {coleta:?}}}",
                crate::json_texto(&modelo.to_string_lossy())
            ),
        )?;
        Ok(Minerador {
            pasta: pasta.to_path_buf(),
            coleta,
            limiar,
            anel: VecDeque::with_capacity(ANTES + 4096),
            evento: None,
            ultimo: None,
            total: 0,
            proximo_status: STATUS,
            n: 0,
            sessao: hora.replace(['-', ':'], "").replace(' ', "_"),
        })
    }

    /// Recebe cada bloco de 16 kHz e a nota que o detector deu a ele.
    pub fn alimentar(&mut self, bloco: &[i16], nota: f32) -> Result<(), String> {
        self.total += bloco.len() as u64;
        if let Some(ev) = self.evento.as_mut() {
            let k = bloco.len().min(ev.faltam);
            ev.audio.extend_from_slice(&bloco[..k]);
            ev.faltam -= k;
            ev.nota_max = ev.nota_max.max(nota);
            if ev.faltam == 0 {
                let ev = self.evento.take().unwrap();
                self.gravar(ev)?;
            }
        } else if nota >= self.coleta && self.ultimo.is_none_or(|u| self.total - u >= INTERVALO) {
            let mut audio: Vec<i16> = self.anel.iter().copied().collect();
            audio.extend_from_slice(bloco);
            self.evento = Some(Evento { audio, faltam: DEPOIS, nota_max: nota, hora: processo::agora(), inicio: self.total });
            self.ultimo = Some(self.total);
        }
        self.anel.extend(bloco.iter().copied());
        while self.anel.len() > ANTES {
            self.anel.pop_front();
        }
        if self.total >= self.proximo_status {
            self.proximo_status += STATUS;
            self.status()?;
        }
        Ok(())
    }

    /// Linha de status (também chamada ao fechar normalmente).
    pub fn status(&self) -> Result<(), String> {
        linha(
            &self.pasta,
            &format!(
                "{{\"status\": true, \"hora\": \"{}\", \"sessao\": \"{}\", \"audio_s\": {:.1}}}",
                processo::agora(),
                self.sessao,
                self.total as f64 / TAXA as f64
            ),
        )
    }

    fn gravar(&mut self, ev: Evento) -> Result<(), String> {
        self.n += 1;
        let nome = format!("{}_{:04}.wav", self.sessao, self.n);
        let mut g = wav::Gravador::criar(&self.pasta.join(&nome))?;
        g.escrever(&ev.audio)?;
        let disparou = ev.nota_max >= self.limiar;
        linha(
            &self.pasta,
            &format!(
                "{{\"arquivo\": \"{nome}\", \"hora\": \"{}\", \"sessao\": \"{}\", \"audio_s\": {:.2}, \"nota_max\": {:.4}, \"disparou\": {disparou}}}",
                ev.hora,
                self.sessao,
                ev.inicio as f64 / TAXA as f64,
                ev.nota_max
            ),
        )?;
        eprintln!(
            "{} mineração: {nome} nota {:.2}{}",
            processo::agora(),
            ev.nota_max,
            if disparou { " (disparou)" } else { "" }
        );
        Ok(())
    }
}
