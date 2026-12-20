//! Leitor mínimo de WAV PCM mono int16. O pontuar.py exige 16 kHz; aqui outras taxas também são
//! aceitas (quem chama reamostra, pelo mesmo caminho do microfone).

use std::path::Path;

/// Devolve (amostras, taxa).
pub fn ler(caminho: &Path) -> Result<(Vec<i16>, u32), String> {
    let bytes = std::fs::read(caminho).map_err(|e| format!("{}: {e}", caminho.display()))?;
    let ruim = |m: &str| format!("{}: {m}", caminho.display());
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(ruim("não é um WAV (RIFF/WAVE)"));
    }
    let mut pos = 12;
    let mut formato: Option<(u16, u16, u32, u16)> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let tam = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let corpo = pos + 8;
        let fim = (corpo + tam).min(bytes.len());
        match id {
            b"fmt " if tam >= 16 => {
                let c = &bytes[corpo..fim];
                let u16_ = |i: usize| u16::from_le_bytes([c[i], c[i + 1]]);
                let u32_ = |i: usize| u32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
                formato = Some((u16_(0), u16_(2), u32_(4), u16_(14)));
            }
            b"data" => {
                let (tag, canais, taxa, bits) = formato.ok_or_else(|| ruim("chunk data antes de fmt"))?;
                // 1 = PCM; 0xFFFE = WAVE_FORMAT_EXTENSIBLE (aceito se o resto bate)
                if !(tag == 1 || tag == 0xFFFE) || canais != 1 || taxa == 0 || bits != 16 {
                    return Err(ruim(&format!(
                        "use WAV mono int16, de preferência 16 kHz (achei formato {tag}, {canais} canal(is), {taxa} Hz, {bits} bits)"
                    )));
                }
                let amostras = bytes[corpo..fim]
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]))
                    .collect();
                return Ok((amostras, taxa));
            }
            _ => {}
        }
        pos = corpo + tam + (tam & 1);
    }
    Err(ruim("sem chunk data"))
}

/// Grava WAV 16 kHz mono int16 aos poucos. O cabeçalho é atualizado a cada bloco, então o arquivo
/// fica válido mesmo se o processo for interrompido com Ctrl+C.
pub struct Gravador {
    arquivo: std::fs::File,
    bytes: u32,
}

impl Gravador {
    pub fn criar(caminho: &Path) -> Result<Self, String> {
        let mut g = Gravador {
            arquivo: std::fs::File::create(caminho).map_err(|e| format!("{}: {e}", caminho.display()))?,
            bytes: 0,
        };
        g.cabecalho().map_err(|e| format!("{}: {e}", caminho.display()))?;
        Ok(g)
    }

    fn cabecalho(&mut self) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        let taxa = crate::detector::TAXA as u32;
        let mut h = Vec::with_capacity(44);
        h.extend_from_slice(b"RIFF");
        h.extend_from_slice(&(36 + self.bytes).to_le_bytes());
        h.extend_from_slice(b"WAVEfmt ");
        h.extend_from_slice(&16u32.to_le_bytes());
        h.extend_from_slice(&1u16.to_le_bytes()); // PCM
        h.extend_from_slice(&1u16.to_le_bytes()); // mono
        h.extend_from_slice(&taxa.to_le_bytes());
        h.extend_from_slice(&(taxa * 2).to_le_bytes());
        h.extend_from_slice(&2u16.to_le_bytes());
        h.extend_from_slice(&16u16.to_le_bytes());
        h.extend_from_slice(b"data");
        h.extend_from_slice(&self.bytes.to_le_bytes());
        self.arquivo.seek(SeekFrom::Start(0))?;
        self.arquivo.write_all(&h)?;
        self.arquivo.seek(SeekFrom::End(0))?;
        Ok(())
    }

    pub fn escrever(&mut self, amostras: &[i16]) -> Result<(), String> {
        use std::io::Write;
        let dados: Vec<u8> = amostras.iter().flat_map(|s| s.to_le_bytes()).collect();
        self.arquivo.write_all(&dados).map_err(|e| format!("gravar wav: {e}"))?;
        self.bytes += dados.len() as u32;
        self.cabecalho().map_err(|e| format!("gravar wav: {e}"))
    }
}
