//! Minimal reader for mono int16 PCM WAV. Other sample rates are accepted too (the caller resamples
//! them, through the same path as the microphone).

use std::path::Path;

/// Returns (samples, rate).
pub fn read(path: &Path) -> Result<(Vec<i16>, u32), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |m: &str| format!("{}: {m}", path.display());
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("not a WAV (RIFF/WAVE)"));
    }
    let mut pos = 12;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = pos + 8;
        let end = (body + size).min(bytes.len());
        match id {
            b"fmt " if size >= 16 => {
                let c = &bytes[body..end];
                let u16_ = |i: usize| u16::from_le_bytes([c[i], c[i + 1]]);
                let u32_ = |i: usize| u32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
                format = Some((u16_(0), u16_(2), u32_(4), u16_(14)));
            }
            b"data" => {
                let (tag, channels, rate, bits) = format.ok_or_else(|| bad("data chunk before fmt"))?;
                // 1 = PCM; 0xFFFE = WAVE_FORMAT_EXTENSIBLE (accepted if the rest matches)
                if !(tag == 1 || tag == 0xFFFE) || channels != 1 || rate == 0 || bits != 16 {
                    return Err(bad(&format!(
                        "use mono int16 WAV, preferably 16 kHz (found format {tag}, {channels} channel(s), {rate} Hz, {bits} bits)"
                    )));
                }
                let samples = bytes[body..end]
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]))
                    .collect();
                return Ok((samples, rate));
            }
            _ => {}
        }
        pos = body + size + (size & 1);
    }
    Err(bad("no data chunk"))
}

/// Writes a 16 kHz mono int16 WAV incrementally. The header is updated after every block, so the
/// file stays valid even if the process is interrupted with Ctrl+C.
pub struct Recorder {
    file: std::fs::File,
    bytes: u32,
}

impl Recorder {
    pub fn create(path: &Path) -> Result<Self, String> {
        let mut g = Recorder {
            file: std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?,
            bytes: 0,
        };
        g.header().map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(g)
    }

    fn header(&mut self) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        let rate = crate::detector::RATE as u32;
        let mut h = Vec::with_capacity(44);
        h.extend_from_slice(b"RIFF");
        h.extend_from_slice(&(36 + self.bytes).to_le_bytes());
        h.extend_from_slice(b"WAVEfmt ");
        h.extend_from_slice(&16u32.to_le_bytes());
        h.extend_from_slice(&1u16.to_le_bytes()); // PCM
        h.extend_from_slice(&1u16.to_le_bytes()); // mono
        h.extend_from_slice(&rate.to_le_bytes());
        h.extend_from_slice(&(rate * 2).to_le_bytes());
        h.extend_from_slice(&2u16.to_le_bytes());
        h.extend_from_slice(&16u16.to_le_bytes());
        h.extend_from_slice(b"data");
        h.extend_from_slice(&self.bytes.to_le_bytes());
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&h)?;
        self.file.seek(SeekFrom::End(0))?;
        Ok(())
    }

    pub fn write(&mut self, samples: &[i16]) -> Result<(), String> {
        use std::io::Write;
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        self.file.write_all(&data).map_err(|e| format!("write wav: {e}"))?;
        self.bytes += data.len() as u32;
        self.header().map_err(|e| format!("write wav: {e}"))
    }
}
